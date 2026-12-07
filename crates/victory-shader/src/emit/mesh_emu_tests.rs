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

use super::host::{Draw, EmuPass, Host, Root};
use super::mesh_emu_sample::{MESH, Title, Variant, mesh, mesh_of, pixel, pixel_words, variant, words};
use super::{mesh_emu_vs, validator};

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
fn the_variants_are_what_they_say() {
    let text = |w: &[u32]| -> Vec<String> {
        crate::gfx10::decode(&words(w))
            .unwrap()
            .iter()
            .map(|i| i.text(false))
            .collect()
    };
    let lane0 = text(&variant(Variant {
        edges: true,
        alloc: Some(3 | 1 << 12),
        lane0: true,
        ..Default::default()
    }));
    let expected = [
        "v_mbcnt_lo_u32_b32 v1, -1, 0",
        "v_cmp_eq_u32 vcc_lo, 0, v1",
        "s_and_saveexec_b32 s4, vcc_lo",
        "s_cbranch_execz label_0020",
        "s_mov_b32 m0, lit(0x00001003)",
        "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ, GS_OP_NOP, 0)",
        "s_or_b32 exec_lo, exec_lo, s4",
    ];
    assert_eq!(lane0[..expected.len()], expected, "{lane0:#?}");
    assert!(lane0.iter().any(|t| t.contains("0x20280600")), "{lane0:#?}");
    assert!(lane0.iter().any(|t| t.contains("0x20280e01")), "{lane0:#?}");
    let one = text(&variant(Variant { one: true, ..Default::default() }));
    assert!(!one.iter().any(|t| t.contains("0x00200c01")), "{one:#?}");
    assert!(one.iter().any(|t| t.contains("0x00200400")), "{one:#?}");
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
            dirty: None,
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

/// The draw of `groups` mesh groups into a 32 x 32 target.
fn groups_draw(groups: u32) -> Draw<'static> {
    Draw {
        roots: vec![(0, Root::Constants(vec![0])), (1, Root::Constants(vec![0]))],
        textures: &[],
        samplers: &[],
        vertices: &[],
        stride: 0,
        size: (32, 32),
        mesh_groups: groups,
    }
}

/// The image of `code`'s mesh form on `warp`, four groups.
fn mesh_image(warp: &Host, code: &[u32]) -> Vec<[f32; 4]> {
    let ms = mesh_of(code, false, false).unwrap();
    let (root, pso) = warp.mesh_pipeline(&ms, &pixel()).unwrap();
    warp.draw(&root, &pso, &groups_draw(4)).unwrap()
}

/// The image of `code`'s compute form on `host`, four groups in parts of
/// two, the slot buffer starting with `dirty` in every dword.
fn emulated_image(host: &Host, code: &[u32], dirty: Option<u32>) -> Vec<[f32; 4]> {
    let cs = mesh_of(code, true, false).unwrap();
    let emu = cs.mesh_emu.clone().unwrap();
    let vs = mesh_emu_vs(&emu).unwrap();
    let p = host.mesh_emu_pipelines(&cs, &vs, &pixel()).unwrap();
    let pass = EmuPass {
        emu: &emu,
        cs_root: &p.cs_root,
        cs: &p.cs_pso,
        cs_param: p.cs_param,
        gfx_param: p.gfx_param,
        max_groups: 4,
        part: 2,
        dirty,
    };
    host.draw_with(&p.gfx_root, &p.gfx_pso, &groups_draw(4), Some(&pass)).unwrap()
}

/// `ours` against `theirs` on WARP (texel for texel) and on a hardware
/// device (within one 8-bit step: another rasterizer), if there is one.
fn same_image(what: &str, ours: impl Fn(&Host) -> Vec<[f32; 4]>, warp: &Host, theirs: &[[f32; 4]]) {
    let (worst, _) = compare(&ours(warp), theirs);
    assert!(worst.0 == 0.0, "{what}, WARP: {worst:?}");
    match Host::new(false) {
        Ok(hw) => {
            let (worst, _) = compare(&ours(&hw), theirs);
            assert!(worst.0 <= 1.0 / 255.0, "{what}, hardware: {worst:?}");
        }
        Err(e) => eprintln!("no hardware device ({e}); {what}: hardware comparison skipped"),
    }
}

/// A dword that, read as a vertex, is the point (1, 1, 1, 1): on the
/// target, so a triangle naming a slot nothing wrote shows.
const DIRTY: u32 = 0x3F80_0000;

#[test]
fn edge_flags_are_not_indices() {
    // Bits 9, 19 and 29 of `exp prim` are edge flags: with a 10-bit mask
    // the indices read 512 and more, and both triangles were culled.
    let edges = variant(Variant {
        edges: true,
        ..Default::default()
    });
    let cs = mesh_of(&edges, true, false).unwrap();
    validate("cs (edge flags)", &cs.dxil);
    let Ok(warp) = Host::new(true) else {
        eprintln!("no WARP device with SM 6.6; skipped");
        return;
    };
    let plain = mesh_image(&warp, MESH);
    let (_, drawn) = compare(&plain, &plain);
    assert!(drawn > 32 * 32 / 2, "the mesh form drew {drawn} texels");
    assert_eq!(mesh_image(&warp, &edges), plain, "the mesh form with edge flags");
    same_image("the compute form with edge flags", |h| emulated_image(h, &edges, Some(DIRTY)), &warp, &plain);
}

#[test]
fn the_allocation_request_sets_the_counts() {
    use super::EmuCounts;
    let alloc = |m0: u32, lane0: bool| {
        variant(Variant {
            alloc: Some(m0),
            lane0,
            ..Default::default()
        })
    };
    let counts = |code: &[u32]| mesh_of(code, true, false).unwrap().mesh_emu.unwrap().counts;
    assert_eq!(counts(MESH), EmuCounts::Declared);
    for lane0 in [false, true] {
        let code = alloc(4 | 1 << 12, lane0);
        assert_eq!(counts(&code), EmuCounts::Runtime, "lane0 {lane0}");
        validate("cs (allocation request)", &mesh_of(&code, true, false).unwrap().dxil);
    }
    // Two requests: the slot counts.
    let mut twice = alloc(4 | 2 << 12, false);
    twice.splice(0..0, [0xBEFC_03FF, 4 | 2 << 12, 0xBF90_0009]);
    assert_eq!(counts(&twice), EmuCounts::Fallback(0));
    // The mesh form keeps its declared counts.
    assert!(mesh_of(&alloc(4 | 1 << 12, true), false, false).unwrap().mesh_emu.is_none());
}

#[test]
fn the_allocation_request_counts_cut_the_draw() {
    let Ok(warp) = Host::new(true) else {
        eprintln!("no WARP device with SM 6.6; skipped");
        return;
    };
    let full = mesh_image(&warp, MESH);
    let one = mesh_image(&warp, &variant(Variant { one: true, ..Default::default() }));
    let none = vec![[0.0; 4]; full.len()];
    assert_ne!(full, one);
    assert_ne!(one, none);
    // (M0, sent by lane 0 alone, the image), each on a slot buffer of
    // DIRTY dwords: a vertex slot or a triangle past the counts would show.
    let cases: [(Option<u32>, bool, &[[f32; 4]]); 7] = [
        (None, false, &full),
        // 1 triangle: lane 1's is past the count.
        (Some(4 | 1 << 12), false, &one),
        (Some(4 | 1 << 12), true, &one),
        // 3 vertices: lane 1's triangle names vertex 3.
        (Some(3 | 2 << 12), true, &one),
        // 2 vertices: both triangles name vertex 2 or 3.
        (Some(2 | 2 << 12), true, &none),
        (Some(4 | 2 << 12), true, &full),
        // Past the slot counts: clamped to them.
        (Some(0xFFF | 0xFFF << 12), false, &full),
    ];
    for (m0, lane0, expected) in cases {
        let code = match m0 {
            Some(m0) => variant(Variant {
                alloc: Some(m0),
                lane0,
                ..Default::default()
            }),
            None => MESH.to_vec(),
        };
        let what = format!("M0 {m0:x?}, lane 0 alone {lane0}");
        same_image(&what, |h| emulated_image(h, &code, Some(DIRTY)), &warp, expected);
    }
}

/// [`MESH`] with the request `m0` placed as the title's compiler places it.
fn title(m0: u32, t: Title) -> Vec<u32> {
    variant(Variant {
        alloc: Some(m0),
        title: Some(t),
        ..Default::default()
    })
}

#[test]
fn the_title_shaped_variants_are_what_they_say() {
    let text: Vec<String> = crate::gfx10::decode(&words(&title(
        0,
        Title {
            loop_branch: true,
            end_when_empty: true,
            ..Default::default()
        },
    )))
    .unwrap()
    .iter()
    .map(|i| i.text(false))
    .collect();
    let expected = [
        "s_mov_b32 s8, 0",
        "s_add_u32 s8, s8, 1",
        "s_cmp_lt_u32 s8, 3",
        "s_cbranch_scc1 label_0004",
        "v_mbcnt_lo_u32_b32 v1, -1, 0",
        "s_mov_b32 s5, exec_lo",
        "s_mov_b32 s6, lit(0x00000000)",
        "v_cmpx_eq_u32 exec_lo, 0, v1",
        "s_cbranch_execz label_0060",
        "s_mov_b32 m0, s6",
        "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ, GS_OP_NOP, 0)",
        "s_and_b32 s7, s6, lit(0x00000fff)",
        "s_cmp_eq_u32 s7, 0",
        "s_cbranch_scc0 label_0060",
        "s_barrier",
        "v_mov_b32 v14, lit(0x80000000)",
        "exp pos0, off, off, off, off done",
        "exp prim, v14, off, off, off done",
        "s_mov_b32 exec_lo, s5",
        "s_barrier",
        "s_and_b32 s9, s6, lit(0x00000fff)",
        "s_cmp_eq_u32 s9, 0",
    ];
    assert_eq!(text[..expected.len()], expected, "{text:#?}");
    // The early end goes to the program's last word.
    let end = &text[expected.len()];
    let last = words(&title(0, Title { loop_branch: true, end_when_empty: true, ..Default::default() })).len() - 4;
    assert_eq!(*end, format!("s_cbranch_scc1 label_{last:04X}"), "{text:#?}");
    assert_eq!(text.last().map(String::as_str), Some("s_endpgm"));
    let jump: Vec<String> = crate::gfx10::decode(&words(&title(0, Title { loop_jump: true, leave: true, ..Default::default() })))
        .unwrap()
        .iter()
        .map(|i| i.text(false))
        .collect();
    let expected = [
        "s_mov_b32 s8, 0",
        "s_add_u32 s8, s8, 1",
        "s_cmp_ge_u32 s8, 3",
        "s_cbranch_scc1 label_0014",
        "s_branch label_0004",
    ];
    assert_eq!(jump[..expected.len()], expected, "{jump:#?}");
    assert!(jump.windows(2).any(|w| w[0] == "s_barrier" && w[1] == "s_endpgm"), "{jump:#?}");
    let skips: Vec<String> =
        crate::gfx10::decode(&words(&title(0, Title { loop_jump: true, loop_skips_exit: true, ..Default::default() })))
            .unwrap()
            .iter()
            .map(|i| i.text(false))
            .collect();
    let expected = [
        "s_mov_b32 s8, 0",
        "s_add_u32 s8, s8, 1",
        "s_cmp_lt_u32 s8, 2",
        "s_cbranch_scc1 label_0018",
        "s_cmp_ge_u32 s8, 3",
        "s_cbranch_scc1 label_001C",
        "s_branch label_0004",
    ];
    assert_eq!(skips[..expected.len()], expected, "{skips:#?}");
}

#[test]
fn title_shaped_requests_set_the_counts() {
    use super::EmuCounts;
    let counts = |t: Title| mesh_of(&title(4 | 1 << 12, t), true, false).unwrap().mesh_emu.unwrap().counts;
    let plain = Title::default();
    let looped = Title { loop_branch: true, ..plain };
    let ends = Title { end_when_empty: true, ..plain };
    // Lane 0's own exports in the empty branch come after its request; the
    // merge is the meeting.
    for t in [plain, looped, ends, Title { loop_branch: true, end_when_empty: true, ..plain }] {
        assert_eq!(counts(t), EmuCounts::Runtime, "{t:?}");
        validate(&format!("cs ({t:?})"), &mesh_of(&title(4 | 1 << 12, t), true, false).unwrap().dxil);
    }
    // A loop closed by a plain jump before the merge, whose exit every turn
    // passes: at the iteration limit a lane leaves by that exit and meets.
    let jumped = Title { loop_jump: true, ..plain };
    assert_eq!(counts(jumped), EmuCounts::Runtime);
    validate("cs (a loop closed by a plain jump)", &mesh_of(&title(4 | 1 << 12, jumped), true, false).unwrap().dxil);
    // Without such an exit a lane cut out at the limit leaves the program,
    // so no meeting is safe.
    assert_eq!(counts(Title { loop_jump: true, loop_skips_exit: true, ..plain }), EmuCounts::Fallback(1));
    // Lane 0 leaves in the empty branch: no block every thread reaches.
    assert_eq!(counts(Title { leave: true, ..plain }), EmuCounts::Fallback(3));
}

#[test]
fn title_shaped_request_counts_cut_the_draw() {
    let Ok(warp) = Host::new(true) else {
        eprintln!("no WARP device with SM 6.6; skipped");
        return;
    };
    let full = mesh_image(&warp, MESH);
    let one = mesh_image(&warp, &variant(Variant { one: true, ..Default::default() }));
    let none = vec![[0.0; 4]; full.len()];
    let plain = Title::default();
    let looped = Title { loop_branch: true, ..plain };
    let ends = Title { end_when_empty: true, ..plain };
    // Each on a slot buffer of DIRTY dwords: a vertex slot or a triangle
    // past the counts would show.
    let cases: [(u32, Title, &[[f32; 4]]); 11] = [
        (4 | 2 << 12, plain, &full),
        (4 | 1 << 12, plain, &one),
        (3 | 2 << 12, plain, &one),
        // No vertices: lane 0 sends a null triangle, nothing is drawn.
        (0, plain, &none),
        (4 | 1 << 12, looped, &one),
        (4 | 2 << 12, looped, &full),
        (0, ends, &none),
        (4 | 1 << 12, ends, &one),
        // A loop closed by a plain jump with an exit every turn passes.
        (4 | 1 << 12, Title { loop_jump: true, ..plain }, &one),
        (0, Title { loop_jump: true, end_when_empty: true, ..plain }, &none),
        // The slot counts (a plain-jump loop without one: the fallback)
        // draw it all.
        (4 | 1 << 12, Title { loop_jump: true, loop_skips_exit: true, ..plain }, &full),
    ];
    for (m0, t, expected) in cases {
        let code = title(m0, t);
        let what = format!("title-shaped M0 {m0:#x}, {t:?}");
        same_image(&what, |h| emulated_image(h, &code, Some(DIRTY)), &warp, expected);
    }
}

#[test]
fn a_runaway_plain_jump_loop_leaves_at_the_limit_and_meets() {
    use super::EmuCounts;
    // The loop's way out tests a count it never reaches: every lane runs it
    // to the iteration limit (256 turns, a bounded loop, no hang) and leaves
    // by that way out, then meets the group and draws with the request's
    // counts. WARP only: it checks the limit's way out, not a card.
    let runaway = Title { loop_jump: true, loop_runaway: true, ..Default::default() };
    let code = title(4 | 1 << 12, runaway);
    let cs = mesh_of(&code, true, false).unwrap();
    assert_eq!(cs.mesh_emu.as_ref().unwrap().counts, EmuCounts::Runtime);
    validate("cs (a runaway plain-jump loop)", &cs.dxil);
    let Ok(warp) = Host::new(true) else {
        eprintln!("no WARP device with SM 6.6; skipped");
        return;
    };
    let one = mesh_image(&warp, &variant(Variant { one: true, ..Default::default() }));
    let (worst, _) = compare(&emulated_image(&warp, &code, Some(DIRTY)), &one);
    assert!(worst.0 == 0.0, "a runaway plain-jump loop, WARP: {worst:?}");
}
