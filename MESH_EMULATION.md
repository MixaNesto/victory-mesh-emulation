# Mesh shader emulation for D3D12 feature level 12_1 GPUs

This branch adds a **compute-based mesh shader emulation backend** to the runtime's D3D12 renderer,
for GPUs that have D3D12 feature level 12_1 and Shader Model 6.6 but no hardware mesh shaders
(no `D3D12_MESH_SHADER_TIER_1`), such as NVIDIA Pascal (GTX 10xx) and AMD RDNA1 (RX 5000).

Console mesh programs (GFX10 NGG / primitive shaders) are normally translated to DXIL mesh shaders.
With emulation on, each mesh program is translated a second time as a DXIL **compute** shader that
writes its vertices and triangles into a GPU buffer (the *slot ring*); an ordinary indexed draw
then reads them back through a small generated vertex shader, with the title's pixel shader
unchanged. Direct (`DispatchMesh`) and indirect (`ExecuteIndirect`) mesh dispatches are both
supported.

The native mesh-shader path is unchanged: in `auto` mode a GPU with mesh shaders keeps using it.

Requirements: Windows 10/11 with a D3D12 GPU at feature level 12_1 and Shader Model 6.6 (current
drivers), the Rust toolchain pinned in `rust-toolchain.toml` to build.

## Architecture

### 1. The compute form (`crates/victory-shader/src/emit/mesh_emu.rs`)

`translate_mesh_emulated` lowers the console program with the same lowering as the mesh form:
- the same thread-group size;
- the same group input;
- the same resource bindings.

Its mesh outputs are writes to memory instead:

- Group `g = group_base + SV_GroupID.x` writes vertex slot `g * vertices + n` for its lane `n`.
  - A slot is `vertex_dwords` dwords, four per output row of the mesh form's output signature.
  - 16-bit outputs are widened to 32-bit floats.
- Triangle `t` of group `g` is three 32-bit indices at `index_base + 12 * (g * primitives + t)`.
  - A culled triangle (bit 31 of the `exp prim` word) is written as a zero-area triangle on the
    group's first slot.
  - So is a triangle that is never written, and one that names a vertex past the group's count.
  - Every triangle slot is written. One `DrawIndexedInstanced(groups * primitives * 3)` therefore
    draws exactly what the mesh form draws, in order.
- `exp prim` holds three 9-bit vertex indices at bits 0, 10 and 20. Bits 9, 19 and 29 are edge
  flags, and bit 31 marks a null primitive.
- A group at or past `max_groups` writes nothing.

The bindings live in a register space of their own (`MESH_EMU_SPACE`):
- `b0`: four root constants (vertex base, index base, max groups, group base);
- `u0`: one raw UAV of the whole slot buffer.

### 2. The vertex shader (`mesh_emu_vs`)

It reads the slot of `SV_VertexID` from the same buffer, as a raw SRV `t0`. Its output signature is
the mesh form's, so it links with the pixel shader the title paired with the mesh shader.

### 3. Vertex and triangle counts: `GS_ALLOC_REQ`

A console mesh program announces its real vertex and triangle counts with
`s_sendmsg GS_ALLOC_REQ`, where `m0 = vertices | triangles << 12`. The counts cannot exceed the
declared maxima. Exports past the counts must not be drawn.

The compute form keeps the counts in group-shared memory:
- every thread first stores the declared maxima;
- the requesting lane then stores the counts it sent, clamped to the maxima.

Triangles whose index or vertex is past the counts are culled, and vertex exports past the vertex
count are skipped.

The counts reach every thread through one group barrier, the *count meeting*
(`count_meeting` in `emit/lower.rs`). It is placed only where it is provably safe. The analysis
runs on the per-lane control-flow graph that the host program branches by.

The meeting block must:
- post-dominate the entry, so no thread can leave the program before it;
- lie on no cycle, so every thread reaches it exactly once;
- post-dominate the request's block.

Every export must either follow the meeting (the meeting dominates it), or run in the lane that sent
the request, after the request. In the second case that lane reads its own store.

In practice the meeting is the merge right after the `if (thread == 0) { request; ... }` region
that the console compiler emits.

Loops get special care. Every translated loop has an iteration limit, so a runaway loop cannot hang
the GPU:
- A loop closed by a conditional branch leaves through its exit at the limit.
- A loop closed by a plain jump leaves at the limit through its own exit branch, when that branch
  dominates the latch: every turn passes it (`limit_exits`). This applies in the compute form only.
- Any other such loop would make the lane leave the program at the limit. That program keeps the
  declared maxima as its counts (`EmuCounts::Fallback`) and gets no meeting.

A barrier is never placed in divergent control flow or inside a loop.

### 4. The slot ring (`crates/victory-gpu/src/meshemu.rs`)

The runtime keeps one device-local buffer, the ring, made on first use and cut into 2 MiB blocks:
- A command list takes one block with its first emulated draw and gives it back when its submissions
  have run.
- A list's draws reuse the block from its start (a *wrap*). Between draws a resource barrier puts the
  slots back in the common state.
- A direct `DispatchMesh` is cut into parts of at most one block.
- A draw that cannot get a block is dropped and counted. Nothing is ever written past the ring.

### 5. Indirect mesh dispatches

The CPU does not know an indirect dispatch's group count. So a list takes a *span* of consecutive
blocks for all its indirect mesh dispatches.

A small compute pass rewrites each `ExecuteIndirect` record into a dispatch of the compute form and
an indexed draw. The group count is clamped to what the span holds, and records cut that way are
counted (`indirect_clamped`).

### 6. What is counted

Once a second, while the numbers change, the runtime logs a `mesh emulation so far` line. It
counts:
- translated mesh shaders and those with per-primitive outputs;
- pixel shaders reading barycentrics;
- compute forms made and refused, and where their counts come from (the request or the fallback);
- draws, parts, groups and wraps;
- indirect records and clamped records;
- dropped draws;
- the ring blocks held (with the peak).

## Limitations

- **Per-primitive outputs (`PSG1`)** are refused. The compute form has no slot for them yet.
- **`SV_Barycentrics`**: a pixel shader that reads raw barycentrics needs the host feature
  (`D3D12_FEATURE_DATA_D3D12_OPTIONS3::BarycentricsSupported`). Pascal does not have it, and such
  pipelines are refused.
  - Emulating it needs unshared vertices per triangle: a non-indexed draw that reads the triangle's
    index slot per corner, plus a per-corner weight interpolated in place of `SV_Barycentrics`.
  - Plain vertex-shader draws that read barycentrics would need the same.
  - Not implemented yet.
- **Wave size**:
  - **Pascal** runs 32-lane waves (`WaveLaneCountMax = 32`) and refuses `WaveSize(64)`.
    - Console wave64 compute programs whose cross-lane work stays within 32-lane halves are
      translated for 32-lane waves.
    - Programs that need a real 64-lane wave are refused on such hosts.
  - **RDNA1** reports `WaveLaneCountMax = 64` and takes `WaveSize(64)`.
- **Iteration limit**: translated loops stop after a fixed number of turns (256 in mesh and vertex
  programs). A legitimate longer loop is cut short.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `VICTORY_MESH_EMULATION` | `off` | `auto` (or `1`/`on`): emulate when the host has no mesh shaders. `force` (or `2`): always emulate, also on a host with mesh shaders (to compare). `off`: never. |
| `VICTORY_MESH_EMU_MB` | `768` | Size of the slot ring in MiB, 8 to 2048, in whole 2 MiB blocks. |
| `VICTORY_MESH_EMU_INDIRECT_MB` | `8` | Span for a list's indirect mesh dispatches in MiB, 2 to 512, at most half the ring. |
| `VICTORY_MESH_EMU_POISON` | off | `1`: fill slots with a float NaN before each part writes them. A triangle that reads a slot its part did not write is then not drawn. Diagnostics. |
| `VICTORY_MESH_TEST` | none | Diagnostics for mesh draws. `skip`: issue none. `scissor`: rasterise one pixel each. `keep:<hex>[:<hex>]`: only draws whose mesh shader hash ends in the given digits. |
| `VICTORY_MESH_EMU_COUNTS` | off | With `victory translate`: print each mesh program's count source (request or fallback, with the reason). With `--validate`, also validate its compute form. |
| `VICTORY_HOST_MAX_WAVE` | from the device | With `victory translate`: translate as for a host whose widest wave is this many lanes, for example `32` for Pascal or `64` for RDNA1. |
| `VICTORY_D3D12_DEBUG` | off | `1`: the D3D12 debug layer. |
| `VICTORY_D3D12_GBV` | off | `1`: GPU-based validation, together with `VICTORY_D3D12_DEBUG`. |
| `VICTORY_D3D12_WARP` | off | Builds with `--features diagnostics` only: run the runtime on WARP, the software adapter. |
| `VICTORY_WARP` | off | Shader tests: make the "hardware" device WARP as well. |
| `VICTORY_ADAPTER` | default adapter | Part of an adapter's name, to pick the host GPU. |

## Building

```powershell
cargo build --release -p victory
```

## Tests

The emulation tests are self-contained. The console programs are GFX10 machine words, checked
against the disassembler, so no console compiler and no game data are needed.

```powershell
# Shader translation; the drawing tests run on WARP and, if present, the hardware GPU
cargo test -p victory-shader

# Runtime (ring, parts, indirect path), on the hardware GPU and then on WARP,
# with the debug layer and GPU-based validation
$env:VICTORY_D3D12_DEBUG = "1"; $env:VICTORY_D3D12_GBV = "1"
cargo test -p victory-gpu --features diagnostics -- --test-threads=1
$env:VICTORY_D3D12_WARP = "1"
cargo test -p victory-gpu --features diagnostics -- --test-threads=1
```

Mesh emulation tests:
- In `crates/victory-shader/src/emit/mesh_emu_tests.rs`, programs shaped like the ones the console
  compiler emits are drawn onto a slot buffer filled with junk. Each image is compared with the
  mesh form's image on WARP. The shapes:
  - a request from one lane with a null-primitive branch and a merge;
  - loops before the request;
  - a group-wide early end.
- `crates/victory-gpu/src/draw_mesh_emu_tests.rs` runs them through the runtime, including the
  indirect path, with junk-filled and NaN-poisoned rings.
