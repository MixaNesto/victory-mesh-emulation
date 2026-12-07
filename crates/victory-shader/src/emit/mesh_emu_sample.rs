//! A console mesh program and a pixel program for it, as GFX10 words (checked
//! against the disassembler by `mesh_emu_tests`), translated without a
//! console compiler: for the mesh emulation's tests here and in the host
//! crate, which draws them through its own runtime. Not part of the API.

use crate::ShaderError;
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, MeshIo, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use crate::{io, ir, resource, structure};

use super::container::{self, SigElement};
use super::{HostShader, emit, with_mesh_emulation};

/// Wave32, 32 lanes, 4 vertices and 2 triangles per group: a quad a
/// quarter of the target wide, at column `group`. Vertex n is at
/// x = (n & 1 + group) / 2 - 1, y = (n >> 1) * 2 - 1, and its TEXCOORD0 is
/// (x, y, group, n). Lane 0 draws (0, 1, 2), lane 1 (1, 3, 2), the other
/// lanes cull theirs.
pub const MESH: &[u32] = &[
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

/// How [`variant`] changes [`MESH`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Variant {
    /// Both triangles carry their three edge flags (bits 9, 19, 29).
    pub edges: bool,
    /// Lane 1 culls its triangle (bit 31): the image of one triangle per
    /// group.
    pub one: bool,
    /// An allocation request (`s_sendmsg` GS_ALLOC_REQ) with this M0
    /// (vertices | triangles << 12) first: sent by every lane, or with
    /// `lane0` by lane 0 alone (an `s_and_saveexec` / `s_cbranch_execz`
    /// region, the others waiting at its end).
    pub alloc: Option<u32>,
    pub lane0: bool,
    /// With `alloc`, the request as the title's compiler places it instead
    /// (`lane0` aside): see [`Title`].
    pub title: Option<Title>,
}

/// The request as the title's mesh programs send it: lane 0 of the group
/// (`v_cmpx_eq_u32` on its index, `s_cbranch_execz` past it) sends it and,
/// when the vertex count is 0, exports an off position and a null primitive
/// in a branch of its own, behind a barrier; the group merges (EXEC back, a
/// barrier) and the program goes on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Title {
    /// A loop before it all, closed by a branch on its count (three turns).
    pub loop_branch: bool,
    /// A loop before it all, closed by a plain jump and left by a branch
    /// that every turn passes.
    pub loop_jump: bool,
    /// With `loop_jump`, the turns before the second skip the branch that
    /// leaves (it does not dominate the jump back): the loop has no exit
    /// every turn passes.
    pub loop_skips_exit: bool,
    /// With `loop_jump`, the branch out tests a count the loop never
    /// reaches (`s8 == 0`): it runs to the iteration limit and leaves there.
    pub loop_runaway: bool,
    /// Lane 0 ends the program in the empty branch (`s_endpgm`) instead of
    /// exporting: it never reaches the merge.
    pub leave: bool,
    /// After the merge, the whole group ends the program when the vertex
    /// count is 0.
    pub end_when_empty: bool,
}

/// Words with branches to labels: `branch(op, label)` is patched to
/// `label`'s word once every label is placed.
#[derive(Default)]
struct Code {
    w: Vec<u32>,
    labels: Vec<usize>,
    fix: Vec<(usize, usize)>,
}

impl Code {
    fn label(&mut self) -> usize {
        self.labels.push(usize::MAX);
        self.labels.len() - 1
    }
    fn place(&mut self, l: usize) {
        self.labels[l] = self.w.len();
    }
    fn branch(&mut self, sopp: u32, l: usize) {
        self.fix.push((self.w.len(), l));
        self.w.push(sopp);
    }
    fn done(mut self) -> Vec<u32> {
        for (at, l) in self.fix {
            let to = self.labels[l] as i64 - (at as i64 + 1);
            self.w[at] |= (to as u32) & 0xFFFF;
        }
        self.w
    }
}

/// The words before [`MESH`] for request `m0` placed as `t` says, and the
/// label of the end (for a branch to the program's last word).
fn title_request(m0: u32, t: Title) -> Code {
    let mut c = Code::default();
    if t.loop_branch || t.loop_jump {
        let top = c.label();
        let out = c.label();
        c.w.push(0xBE88_0380); // s_mov_b32 s8, 0
        c.place(top);
        c.w.push(0x8008_8108); // s_add_u32 s8, s8, 1
        if t.loop_jump {
            let latch = c.label();
            if t.loop_skips_exit {
                c.w.push(0xBF0A_8208); // s_cmp_lt_u32 s8, 2
                c.branch(0xBF85_0000, latch); // s_cbranch_scc1 latch
            }
            c.w.push(if t.loop_runaway {
                0xBF06_8008 // s_cmp_eq_u32 s8, 0
            } else {
                0xBF09_8308 // s_cmp_ge_u32 s8, 3
            });
            c.branch(0xBF85_0000, out); // s_cbranch_scc1 out
            c.place(latch);
            c.branch(0xBF82_0000, top); // s_branch top
        } else {
            c.w.push(0xBF0A_8308); // s_cmp_lt_u32 s8, 3
            c.branch(0xBF85_0000, top); // s_cbranch_scc1 top
        }
        c.place(out);
    }
    let merge = c.label();
    c.w.extend([
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xBE85_037E, // s_mov_b32 s5, exec_lo
        0xBE86_03FF, m0, // s_mov_b32 s6, <m0>
        0x7DA4_0280, // v_cmpx_eq_u32 exec_lo, 0, v1
    ]);
    c.branch(0xBF88_0000, merge); // s_cbranch_execz merge
    c.w.extend([
        0xBEFC_0306, // s_mov_b32 m0, s6
        0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0x8707_FF06, 0x0000_0FFF, // s_and_b32 s7, s6, 0xfff
        0xBF06_8007, // s_cmp_eq_u32 s7, 0
    ]);
    c.branch(0xBF84_0000, merge); // s_cbranch_scc0 merge
    c.w.push(0xBF8A_0000); // s_barrier
    if t.leave {
        c.w.push(0xBF81_0000); // s_endpgm
    } else {
        c.w.extend([
            0x7E1C_02FF, 0x8000_0000, // v_mov_b32 v14, 0x80000000
            0xF800_08C0, 0x0000_0000, // exp pos0 off, off, off, off done
            0xF800_0941, 0x0000_000E, // exp prim v14 done
        ]);
    }
    c.place(merge);
    c.w.extend([
        0xBEFE_0305, // s_mov_b32 exec_lo, s5
        0xBF8A_0000, // s_barrier
    ]);
    c
}

/// [`MESH`] changed as `v` says.
pub fn variant(v: Variant) -> Vec<u32> {
    let mut w = MESH.to_vec();
    let edges = (1 << 9) | (1 << 19) | (1 << 29);
    for x in w.iter_mut() {
        match *x {
            0x0020_0400 | 0x0020_0C01 if v.edges => *x |= edges,
            _ => {}
        }
    }
    if v.one {
        let at = w.iter().position(|&x| x & !edges == 0x0020_0C01).expect("lane 1's triangle");
        w[at] = 0x8000_0000;
    }
    if let (Some(m0), Some(t)) = (v.alloc, v.title) {
        let mut c = title_request(m0, t);
        if t.end_when_empty {
            let end = c.label();
            c.w.extend([
                0x8709_FF06, 0x0000_0FFF, // s_and_b32 s9, s6, 0xfff
                0xBF06_8009, // s_cmp_eq_u32 s9, 0
            ]);
            c.branch(0xBF85_0000, end); // s_cbranch_scc1 end (the last word)
            let at = c.w.len() + w.len() - 1;
            c.labels[end] = at;
        }
        c.w.extend(w);
        return c.done();
    }
    if let Some(m0) = v.alloc {
        let request = [
            0xBEFC_03FF, m0, // s_mov_b32 m0, <m0>
            0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        ];
        let first: Vec<u32> = if v.lane0 {
            let mut r = vec![
                0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
                0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
                0xBE84_3C6A, // s_and_saveexec_b32 s4, vcc_lo
                0xBF88_0003, // s_cbranch_execz (past the request)
            ];
            r.extend(request);
            r.push(0x887E_047E); // s_or_b32 exec_lo, exec_lo, s4
            r
        } else {
            request.to_vec()
        };
        w.splice(0..0, first);
    }
    w
}

/// The pixel program: TEXCOORD0 (attr 0) interpolated, as the target.
pub fn pixel_words() -> Vec<u32> {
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

pub fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn mesh_native(code: &[u32]) -> NativeProgram {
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
        code: words(code),
    }
}

/// The mesh form, or with `emulated` the compute form; `prims` gives the
/// container a per-primitive row (`PSG1`).
pub fn mesh(emulated: bool, prims: bool) -> Result<HostShader, ShaderError> {
    mesh_of(MESH, emulated, prims)
}

/// As [`mesh`], of the program `code` (a [`variant`] of [`MESH`]).
pub fn mesh_of(code: &[u32], emulated: bool, prims: bool) -> Result<HostShader, ShaderError> {
    let osg1 = container::signature(&varyings(), false);
    let psg1 = container::signature(&[element("PRIMDATA", 0, 0)], false);
    let mut parts = vec![(FourCC::OSG1, &osg1[..])];
    if prims {
        parts.push((FourCC::PSG1, &psg1[..]));
    }
    let native = mesh_native(code);
    if emulated {
        with_mesh_emulation(|| translate_words(&native, &parts))
    } else {
        translate_words(&native, &parts)
    }
}

pub fn pixel() -> HostShader {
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
