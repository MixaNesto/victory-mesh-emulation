//! Mesh emulation (`mesh_emu`): a console mesh program translated as a mesh
//! shader and in its compute form, both drawn with the same pixel shader,
//! must give the same image. Self-contained: the programs are GFX10 words
//! (checked against the disassembler), so no console compiler is needed.
//!
//! On WARP (which runs mesh shaders) the two forms are compared texel for
//! texel; on a hardware device the compute form (which is what a card
//! without mesh shaders, such as Pascal, draws) is compared with WARP's mesh
//! form. `VICTORY_WARP=1` makes the "hardware" device WARP as well.

use crate::ShaderError;
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, MeshIo, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use crate::{io, ir, resource, structure};

use super::container::{self, SigElement};
use super::host::{Draw, EmuPass, Host, Root};
use super::{HostShader, emit, mesh_emu_vs, validator, with_mesh_emulation};

/// Wave32, 32 lanes, 4 vertices and 2 triangles per group: a quad a
/// quarter of the target wide, at column `group`. Vertex n is at
/// x = (n & 1 + group) / 2 - 1, y = (n >> 1) * 2 - 1, and its TEXCOORD0 is
/// (x, y, group, n). Lane 0 draws (0, 1, 2), lane 1 (1, 3, 2), the other
/// lanes cull theirs.
const MESH: &[u32] = &[
    0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0x7E04_0505, // v_readfirstlane_b32 s2, v5
    0x9002_8502, // s_lshr_b32 s2, s2, 5
    0x3604_0281, // v_and_b32 v2, 1, v1
    0x4A04_0402, // v_add_nc_u32 v2, s2, v2
    0x7E06_0D02, // v_cvt_f32_u32 v3, v2
    0xD54B_0003, 0x03CD_E103, // v_fma_f32 v3, v3, 0.5, -1.0
    0x2C08_0281, // v_lshrrev_b32 v4, 1, v1
    0x7E08_0D04, // v_cvt_f32_u32 v4, v4
    0xD54B_0004, 0x03CD_E904, // v_fma_f32 v4, v4, 2.0, -1.0
    0x7E0C_02F0, // v_mov_b32 v6, 0.5
    0x7E0E_02F2, // v_mov_b32 v7, 1.0
    0x7E10_0C02, // v_cvt_f32_u32 v8, s2
    0x7E12_0D01, // v_cvt_f32_u32 v9, v1
    0x7E16_02FF, 0x8000_0000, // v_mov_b32 v11, 0x80000000 (culled)
    0x7E18_02FF, 0x0020_0400, // v_mov_b32 v12, (0, 1, 2)
    0x7E1A_02FF, 0x0020_0C01, // v_mov_b32 v13, (1, 3, 2)
    0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
    0x0214_190B, // v_cndmask_b32 v10, v11, v12, vcc
    0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
    0x0214_1B0A, // v_cndmask_b32 v10, v10, v13, vcc
    0xF800_0941, 0x0000_000A, // exp prim v10 done
    0xF800_08CF, 0x0706_0403, // exp pos0 v3, v4, v6, v7 done
    0xF800_020F, 0x0908_0403, // exp param0 v3, v4, v8, v9
    0xBF81_0000, // s_endpgm
];

/// The pixel program: TEXCOORD0 (attr 0) interpolated, as the target.
fn pixel_words() -> Vec<u32> {
    let mut w = Vec::new();
    for c in 0..4u32 {
        let dst = 2 + c;
        w.push(0xC800_0000 | dst << 18 | c << 8); // v_interp_p1_f32 v<dst>, v0, attr0.c
        w.push(0xC801_0001 | dst << 18 | c << 8); // v_interp_p2_f32 v<dst>, v1, attr0.c
    }
    w.extend([0xF800_180F, 0x0504_0302]); // exp mrt0 v2, v3, v4, v5 done vm
    w.push(0xBF81_0000);
    w
}

fn element(name: &str, kind: u8, row: u32) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

/// The mesh and pixel stages' shared rows: SV_Position (row 0), TEXCOORD0
/// (row 1).
fn varyings() -> Vec<SigElement> {
    vec![element("SV_Position", 3, 0), element("TEXCOORD", 0, 1)]
}

fn translate_words(
    native: &NativeProgram,
    parts: &[(FourCC, &[u8])],
) -> Result<HostShader, ShaderError> {
    let bytes = crate::dxbc::build(parts);
    let c = Container::parse(&bytes)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let res = resource::track(&p, &native.layout, native.stage, None)?;
    let io = io::raise(&p, native)?;
    let st = structure::structure(&p)?;
    emit(&c, native, &p, &st, &io, &res)
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn mesh_native() -> NativeProgram {
    NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
            clip_cntl: 0,
            threads: 32,
            max_vertices: 4,
            max_primitives: 2,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words(MESH),
    }
}

/// The mesh form, or with `emulated` the compute form; `prims` gives the
/// container a per-primitive row (`PSG1`).
fn mesh(emulated: bool, prims: bool) -> Result<HostShader, ShaderError> {
    let osg1 = container::signature(&varyings(), false);
    let psg1 = container::signature(&[element("PRIMDATA", 0, 0)], false);
    let mut parts = vec![(FourCC::OSG1, &osg1[..])];
    if prims {
        parts.push((FourCC::PSG1, &psg1[..]));
    }
    let native = mesh_native();
    if emulated {
        with_mesh_emulation(|| translate_words(&native, &parts))
    } else {
        translate_words(&native, &parts)
    }
}

fn pixel() -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 1,
                mask: 0b1111,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 1 << 1, // PERSP_CENTER
            db_shader_control: 0,
            patches: vec![],
        },
        code: words(&pixel_words()),
    };
    let mut target = element("SV_Target", 16, 0);
    target.usage = 15;
    let isg1 = container::signature(&varyings(), true);
    let osg1 = container::signature(&[target], false);
    translate_words(&native, &[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]).unwrap()
}

/// The program kind of a container's `DXIL` part (1 vertex, 5 compute,
/// 13 mesh...).
fn kind(dxil: &[u8]) -> u32 {
    let c = Container::parse(dxil).unwrap();
    let d = c.part(FourCC::DXIL).unwrap().data;
    u32::from_le_bytes(d[..4].try_into().unwrap()) >> 16
}

fn validate(name: &str, dxil: &[u8]) -> bool {
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => {
            v.validate(&mut dxil.to_vec())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            true
        }
        Err(e) => {
            eprintln!("no dxil.dll ({e}); {name} not validated");
            false
        }
    }
}

#[test]
fn the_programs_are_what_they_say() {
    let text = |w: &[u32]| -> Vec<String> {
        crate::gfx10::decode(&words(w))
            .unwrap()
            .iter()
            .map(|i| i.text(false))
            .collect()
    };
    let mesh = text(MESH);
    let expected = [
        "v_mbcnt_lo_u32_b32 v1, -1, 0",
        "v_readfirstlane_b32 s2, v5",
        "s_lshr_b32 s2, s2, 5",
        "v_and_b32 v2, 1, v1",
        "v_add_nc_u32 v2, s2, v2",
        "v_cvt_f32_u32 v3, v2",
        "v_fma_f32 v3, v3, 0.5, -1.0",
        "v_lshrrev_b32 v4, 1, v1",
        "v_cvt_f32_u32 v4, v4",
        "v_fma_f32 v4, v4, 2.0, -1.0",
        "v_mov_b32 v6, 0.5",
        "v_mov_b32 v7, 1.0",
        "v_cvt_f32_u32 v8, s2",
        "v_cvt_f32_u32 v9, v1",
    ];
    assert_eq!(mesh[..expected.len()], expected, "{mesh:#?}");
    assert!(mesh.iter().any(|t| t.starts_with("exp prim")), "{mesh:#?}");
    assert!(mesh.iter().any(|t| t.starts_with("exp pos0")), "{mesh:#?}");
    assert!(mesh.iter().any(|t| t.starts_with("exp param0")), "{mesh:#?}");
    assert_eq!(mesh.last().map(String::as_str), Some("s_endpgm"));
    let ps = text(&pixel_words());
    assert!(ps[0].starts_with("v_interp_p1_f32 v2, v0, attr0.x"), "{ps:#?}");
    assert!(ps[7].starts_with("v_interp_p2_f32 v5, v1, attr0.w"), "{ps:#?}");
}

#[test]
fn the_compute_form_and_its_vertex_shader_validate() {
    let ms = mesh(false, false).unwrap();
    let cs = mesh(true, false).unwrap();
    assert_eq!(kind(&ms.dxil), 13, "the mesh form is ms_6_6");
    assert_eq!(kind(&cs.dxil), 5, "the compute form is cs_6_6");
    assert!(ms.mesh_emu.is_none());
    let emu = cs.mesh_emu.clone().expect("the compute form describes its slots");
    assert_eq!(
        (emu.threads, emu.vertices, emu.primitives, emu.vertex_dwords),
        (32, 4, 2, 8)
    );
    let vs = mesh_emu_vs(&emu).unwrap();
    assert_eq!(kind(&vs), 1, "the emulation's vertex shader is vs_6_6");
    // The vertex shader's outputs are the mesh form's: it links with the
    // same pixel shader.
    let rows = |dxil: &[u8], part| {
        let c = Container::parse(dxil).unwrap();
        super::signature(c.part(part).unwrap().data)
            .unwrap()
            .iter()
            .map(|e| (e.name.clone(), e.kind, e.row, e.col, e.cols, e.comp))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&vs, FourCC::OSG1), rows(&ms.dxil, FourCC::OSG1));
    // No outputs, no per-primitive part in the compute form.
    let c = Container::parse(&cs.dxil).unwrap();
    assert!(c.part(FourCC::PSG1).is_none());
    assert!(!cs.has_primitive_outputs());
    let ps = pixel();
    for (name, dxil) in [("ms", &ms.dxil), ("cs", &cs.dxil), ("vs", &vs), ("ps", &ps.dxil)] {
        validate(name, dxil);
    }
}

#[test]
fn per_primitive_outputs_are_refused_and_counted() {
    let ms = mesh(false, true).unwrap();
    assert!(ms.has_primitive_outputs(), "PSG1 is seen (telemetry)");
    match mesh(true, true) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert!(what.contains("per-primitive"), "{what}");
        }
        other => panic!("not refused: {other:?}"),
    }
    let ps = pixel();
    assert_eq!(ps.features() & super::feature::BARYCENTRICS, 0);
    assert_eq!(ps.features() & super::feature::ATOMIC_TYPED64, 0);
}

/// Worst difference of two images: (absolute, index, ours, theirs), and
/// how many texels hold anything.
fn compare(ours: &[[f32; 4]], theirs: &[[f32; 4]]) -> ((f32, usize, f32, f32), usize) {
    assert_eq!(ours.len(), theirs.len());
    let worst = ours
        .iter()
        .flatten()
        .zip(theirs.iter().flatten())
        .enumerate()
        .map(|(i, (a, b))| ((a - b).abs(), i, *a, *b))
        .max_by(|x, y| x.0.total_cmp(&y.0))
        .unwrap();
    let drawn = theirs.iter().filter(|t| t.iter().any(|&c| c != 0.0)).count();
    (worst, drawn)
}

#[test]
fn the_compute_form_draws_as_the_mesh_form() {
    let Ok(warp) = Host::new(true) else {
        eprintln!("no WARP device with SM 6.6; skipped");
        return;
    };
    let ms = mesh(false, false).unwrap();
    let cs = mesh(true, false).unwrap();
    let emu = cs.mesh_emu.clone().unwrap();
    let vs = mesh_emu_vs(&emu).unwrap();
    let ps = pixel();
    let size = (32, 32);
    let draw = |mesh_groups| Draw {
        roots: vec![(0, Root::Constants(vec![0])), (1, Root::Constants(vec![0]))],
        textures: &[],
        samplers: &[],
        vertices: &[],
        stride: 0,
        size,
        mesh_groups,
    };
    // The mesh form, 4 groups.
    let (root, pso) = warp.mesh_pipeline(&ms, &ps).unwrap();
    let native = warp.draw(&root, &pso, &draw(4)).unwrap();
    let (worst, drawn) = compare(&native, &native);
    assert_eq!(worst.0, 0.0);
    assert!(drawn > size.0 as usize * size.1 as usize / 2, "the mesh form drew {drawn} texels");

    // The compute form: 5 groups dispatched in parts of 2 (group_base 0, 2,
    // 4), slots for 4: the fifth group's would land on the index slots
    // without the bounds check.
    let emulated_in = |host: &Host, max_groups| -> Result<Vec<[f32; 4]>, String> {
        let p = host.mesh_emu_pipelines(&cs, &vs, &ps)?;
        let pass = EmuPass {
            emu: &emu,
            cs_root: &p.cs_root,
            cs: &p.cs_pso,
            cs_param: p.cs_param,
            gfx_param: p.gfx_param,
            max_groups,
            part: 2,
        };
        host.draw_with(&p.gfx_root, &p.gfx_pso, &draw(5), Some(&pass))
    };
    let emulated = |host: &Host| emulated_in(host, 4);
    // Slots for 3 groups: groups 3 and 4 write nothing (without the bounds
    // check group 4 would write over the index slots), the first three
    // columns are the mesh form's.
    let three = emulated_in(&warp, 3).unwrap();
    let (w, h) = (size.0 as usize, size.1 as usize);
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (three[y * w + x], native[y * w + x]);
            if x < w * 3 / 4 {
                assert_eq!(a, b, "slots for 3 groups: texel ({x}, {y})");
            } else {
                assert_eq!(a, [0.0; 4], "slots for 3 groups: group 3 drawn at ({x}, {y})");
            }
        }
    }
    let ours = emulated(&warp).unwrap();
    let (worst, drawn) = compare(&ours, &native);
    eprintln!(
        "WARP: compute form vs mesh form, {drawn} texels drawn, worst absolute difference {:.3e} (at {}: {} vs {})",
        worst.0, worst.1, worst.2, worst.3
    );
    assert!(worst.0 == 0.0, "WARP: the forms differ: {worst:?}");

    // A hardware device (one without mesh shaders draws only this form).
    match Host::new(false) {
        Ok(hw) => {
            let ours = emulated(&hw).unwrap();
            let (worst, drawn) = compare(&ours, &native);
            eprintln!(
                "hardware: compute form vs WARP's mesh form, {drawn} texels drawn, worst absolute difference {:.3e} (at {}: {} vs {})",
                worst.0, worst.1, worst.2, worst.3
            );
            // Interpolation on another rasterizer: within one 8-bit step
            // of a unit value.
            assert!(worst.0 <= 1.0 / 255.0, "hardware: {worst:?}");
        }
        Err(e) => eprintln!("no hardware device ({e}); hardware comparison skipped"),
    }
}
