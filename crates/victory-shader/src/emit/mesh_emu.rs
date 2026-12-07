//! Mesh shaders on hosts without them (`VICTORY_MESH_EMULATION`): a console
//! mesh program translated as a compute shader that writes its vertices and
//! triangles into slots of a buffer, then drawn by an indexed draw through a
//! vertex shader of ours ([`mesh_emu_vs`]) that reads the slots back, with the
//! title's pixel shader unchanged.
//!
//! **The compute form** ([`translate_mesh_emulated`], `cs_6_6`) is the mesh
//! translation (same lowering, same thread-group size, same group input) with
//! the mesh outputs written to memory instead:
//!
//! * group `g = group_base + SV_GroupID.x` (the console's group number, and the
//!   slot the group writes); a group at or past `max_groups` writes nothing (a
//!   bounds check of the whole group, before anything else);
//! * vertex `n` of group `g` is slot `g * vertices + n`: [`MeshEmu::vertex_dwords`]
//!   dwords at byte `vertex_base + 4 * (slot * vertex_dwords)`, the dword of row
//!   `r` and column `c` of the output signature at `4 * r + c` (32-bit values;
//!   the console's 16-bit outputs arrive converted to 32-bit floats, as the
//!   mesh form declares them);
//! * triangle `t` of group `g` is three 32-bit indices at byte
//!   `index_base + 12 * (g * primitives + t)`, each `g * vertices + local`. A
//!   triangle the program culls (or never writes, or one naming a vertex past
//!   those written) is `(g * vertices) x 3`: all three on the group's first
//!   slot, no area. Every triangle slot is written by its lane first as such,
//!   so one `DrawIndexedInstanced(groups * primitives * 3)` draws exactly the
//!   triangles the mesh form draws, in group and primitive order.
//!
//! `vertices` and `primitives` are the program's maxima, cut to the lane count
//! (lane n writes vertex n and primitive n alone, so slots past the lanes are
//! never written). The D3D12 limit on mesh outputs (32 KiB) does not apply.
//!
//! **Bindings**, all in [`MESH_EMU_SPACE`](super::MESH_EMU_SPACE), beside the mesh form's own (user
//! data, root views, directly indexed heaps):
//!
//! * `b0`: four 32-bit root constants, [`EMU_VERTEX_BASE`], [`EMU_INDEX_BASE`],
//!   [`EMU_MAX_GROUPS`], [`EMU_GROUP_BASE`];
//! * `u0` (compute) / `t0` (vertex): one raw view of the whole slot buffer (a
//!   ring the host keeps). Bound as a one-descriptor table at a slot the host
//!   reserves once in its view heap: no descriptor is made per draw, and the
//!   view's size bounds every access (a root descriptor would not).
//!
//! The vertex shader reads `vertex_base` from the same constants and the slot
//! of `SV_VertexID`; it has the mesh form's output signature, so it links with
//! the pixel shader the mesh form linked with.
//!
//! Not yet: per-primitive outputs (`PSG1`) are refused.

use super::bitcode::{Attr, Bin, Term};
use super::container::{self, SigElement};
use super::shader::Shader;
use super::{HostShader, signature};
use crate::ShaderError;

/// Root constant `b0` dword in [`MESH_EMU_SPACE`](super::MESH_EMU_SPACE): the byte offset in the slot
/// buffer of this draw's vertex slots.
pub const EMU_VERTEX_BASE: u32 = 0;
/// The byte offset of this draw's index slots.
pub const EMU_INDEX_BASE: u32 = 1;
/// Groups the draw's slots hold: a group number at or past it writes nothing.
pub const EMU_MAX_GROUPS: u32 = 2;
/// Added to `SV_GroupID.x`: the group number (and slot) of the dispatch's first
/// group (a dispatch run in parts).
pub const EMU_GROUP_BASE: u32 = 3;
/// Root constants in `b0` of [`MESH_EMU_SPACE`].
pub const EMU_CONSTANTS: u32 = 4;
/// The root constants [`mesh_emu_vs`] reads: [`EMU_VERTEX_BASE`] only.
pub const EMU_VS_CONSTANTS: u32 = 1;

/// What the compute form of a mesh program writes, for the host's buffers and
/// draws and for [`mesh_emu_vs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshEmu {
    /// Thread-group size (x; y and z are 1).
    pub threads: u32,
    /// Vertex slots per group.
    pub vertices: u32,
    /// Triangle slots per group.
    pub primitives: u32,
    /// Dwords per vertex slot (four per output row).
    pub vertex_dwords: u32,
    /// The output signature (an `OSG1` part's bytes): the vertex shader's
    /// outputs, the mesh form's.
    pub outputs: Vec<u8>,
    /// Where the vertex and triangle counts come from.
    pub counts: EmuCounts,
}

/// Where the compute form's vertex and triangle counts come from: past them
/// a lane writes no vertex, and a triangle is culled (as is one naming a
/// vertex past them).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EmuCounts {
    /// The slot counts (the declared maxima cut to the lanes): the program
    /// sends no allocation request.
    #[default]
    Declared,
    /// The program's own, from its allocation request (`s_sendmsg`
    /// GS_ALLOC_REQ), clamped to the slot counts.
    Runtime,
    /// The slot counts, though the program sends a request:
    /// [`EMU_COUNT_FALLBACKS`]`[n]` says why.
    Fallback(u8),
}

/// Why a compute form keeps the slot counts though its program sends an
/// allocation request ([`EmuCounts::Fallback`]).
pub const EMU_COUNT_FALLBACKS: [&str; 5] = [
    "several allocation requests",
    "a loop before the meeting that a lane can leave the program from (closed by a plain jump: cut out at the iteration limit), around the request, or with no way out",
    "an indirect exit",
    "no point every thread reaches between the allocation request and the exports",
    "an allocation request whose M0 is not known",
];

impl EmuCounts {
    /// As a number (the shader cache's): 0 declared, 1 runtime, 2 + n
    /// fallback n.
    pub fn code(self) -> u32 {
        match self {
            Self::Declared => 0,
            Self::Runtime => 1,
            Self::Fallback(n) => 2 + u32::from(n),
        }
    }

    /// From [`EmuCounts::code`]; None for a number it does not give.
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Declared),
            1 => Some(Self::Runtime),
            n if ((n - 2) as usize) < EMU_COUNT_FALLBACKS.len() => Some(Self::Fallback((n - 2) as u8)),
            _ => None,
        }
    }

    /// Why the counts fell back, if they did.
    pub fn fallback(self) -> Option<&'static str> {
        match self {
            Self::Fallback(n) => EMU_COUNT_FALLBACKS.get(usize::from(n)).copied(),
            _ => None,
        }
    }
}

impl MeshEmu {
    /// Bytes of the vertex slots of `groups` groups.
    pub fn vertex_bytes(&self, groups: u32) -> u64 {
        u64::from(groups) * u64::from(self.vertices) * u64::from(self.vertex_dwords) * 4
    }

    /// Bytes of the index slots of `groups` groups.
    pub fn index_bytes(&self, groups: u32) -> u64 {
        u64::from(groups) * u64::from(self.primitives) * 12
    }

    /// Indices the draw of `groups` groups reads.
    pub fn index_count(&self, groups: u32) -> u64 {
        u64::from(groups) * u64::from(self.primitives) * 3
    }
}

thread_local! {
    static EMULATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether mesh programs are being translated in their compute form on this
/// thread ([`translate_mesh_emulated`]).
pub(crate) fn emulating() -> bool {
    EMULATE.get()
}

/// `f` with mesh programs translated in their compute form on this thread.
pub fn with_mesh_emulation<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            EMULATE.set(self.0);
        }
    }
    let _reset = Reset(EMULATE.replace(true));
    f()
}

/// The compute form of the mesh program of a console shader container.
pub fn translate_mesh_emulated(container: &[u8]) -> Result<HostShader, ShaderError> {
    let shader = with_mesh_emulation(|| super::translate(container))?;
    if shader.mesh_emu.is_none() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a mesh program (mesh emulation)",
        });
    }
    Ok(shader)
}

/// The vertex shader (a DXIL container, `vs_6_6`) that draws what the compute
/// form `emu` wrote: it reads the slot of `SV_VertexID` and has the mesh form's
/// output signature.
pub fn mesh_emu_vs(emu: &MeshEmu) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let mut outputs = signature(&emu.outputs)?;
    if outputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported("an emulated mesh output without a register"));
    }
    if !outputs.iter().any(|e| e.kind == 3) {
        return Err(unsupported("an emulated mesh shader without a position"));
    }
    let rows = outputs.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
    if rows * 4 > emu.vertex_dwords {
        return Err(unsupported("emulated mesh outputs past the vertex slot"));
    }
    for e in &mut outputs {
        // As `emit_program` declares a vertex shader's outputs.
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    let mut s = Shader::new(false);
    s.inputs = vec![SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }];
    s.outputs = outputs;
    let b = s.entry;
    let (i32t, void) = (s.t.i32, s.t.void);
    let undef = s.m.undef(i32t);
    let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), undef];
    let id = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args);
    let constants = s.emu_constants_first(EMU_VS_CONSTANTS);
    let row0 = s.m.i32(0);
    let cb = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[constants, row0]);
    let base = s.m.extract(b, cb, EMU_VERTEX_BASE);
    let stride = s.m.i32(emu.vertex_dwords * 4);
    let at = s.m.bin(b, Bin::Mul, id, stride);
    let at = s.m.bin(b, Bin::Add, base, at);
    let ring = s.emu_ring_srv();
    let mut loaded = std::collections::HashMap::new();
    for id in 0..s.outputs.len() {
        let e = s.outputs[id].clone();
        let row = e.row.expect("checked");
        let r = match loaded.get(&row) {
            Some(&r) => r,
            None => {
                let k = s.m.i32(16 * row);
                let off = s.m.bin(b, Bin::Add, at, k);
                let (mask, align) = (s.m.i8(15), s.m.i32(4));
                let r = s.op(
                    b,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    s.t.res_ret,
                    139,
                    &[ring, off, undef, mask, align],
                );
                loaded.insert(row, r);
                r
            }
        };
        for col in 0..e.cols {
            let x = s.m.extract(b, r, u32::from(e.col + col));
            let (name, x) = if e.comp == 9 {
                ("storeOutput.f32", x)
            } else {
                let i = s.m.cast(b, super::bitcode::Cast::Bitcast, x, i32t);
                ("storeOutput.i32", i)
            };
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), x];
            s.op(b, name, Attr::NoUnwind, void, 5, &args);
        }
    }
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

/// The `OSG1` bytes of `outputs` (for [`MeshEmu::outputs`]).
pub(crate) fn outputs_part(outputs: &[SigElement]) -> Vec<u8> {
    container::signature(outputs, false)
}
