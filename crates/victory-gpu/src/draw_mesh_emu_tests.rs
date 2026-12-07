//! The mesh emulation through the runtime (`crate::meshemu`): the direct
//! mesh dispatch path of [`State`] on the process's host device, with the
//! compute form and its draw made by `HostPipeline::new` as for a title
//! pipeline. The programs are `victory_shader`'s GFX10 sample: group `g`
//! draws a quad a quarter of the target wide at column `g` (groups 4 and
//! on fall off the right edge), its TEXCOORD0 (x, y, group, vertex) the
//! pixel shader's colour.
//!
//! On a host with mesh shaders (WARP among them) the emulated draw is
//! compared texel for texel with the mesh shader's (`off` and `force` on
//! the same device); on any host it is checked against what the quads must
//! give. With a diagnostics build and `VICTORY_D3D12_DEBUG` (and
//! `VICTORY_D3D12_GBV`) every frame must leave no debug layer error:
//!
//! ```text
//! VICTORY_D3D12_WARP=1 VICTORY_D3D12_DEBUG=1 VICTORY_D3D12_GBV=1 \
//!   cargo test -p victory-gpu --features diagnostics emulated_mesh
//! ```

use std::sync::Arc;

use victory_shader::emit::{HostShader, mesh_emu_sample};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{State, TEST_PIPELINE};
use crate::host::{Host, HostList, transition};
use crate::meshemu::{self, BLOCK, Mode, RingUse};
use crate::object::This;
use crate::pipeline::host::{HostPipeline, test_graphics};

const SIZE: u32 = 32;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R32G32B32A32_FLOAT;
/// The title's topologies (D3D numbering).
const TRIANGLE_LIST: u32 = 4;
const TRIANGLE_STRIP: u32 = 5;

type Image = Vec<[f32; 4]>;

/// A render target and the buffer it is read back through.
struct Target {
    texture: ID3D12Resource,
    readback: ID3D12Resource,
}

fn target(host: &Host) -> Target {
    let texture_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIZE),
        Height: SIZE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(SIZE * SIZE * 16),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let (mut texture, mut readback) = (None::<ID3D12Resource>, None::<ID3D12Resource>);
    // SAFETY: plain resource creation with live descriptions.
    unsafe {
        host.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &texture_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut texture,
            )
            .expect("render target");
        host.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .expect("read-back buffer");
    }
    Target {
        texture: texture.expect("render target"),
        readback: readback.expect("read-back buffer"),
    }
}

/// One host list: the target cleared and bound with a full viewport and
/// scissor, `record`, then the target read back after the list ran.
fn frame(host: &Host, t: &Target, record: impl FnOnce(&HostList)) -> Image {
    let list = host.new_list().expect("a host list");
    let l = &list.list;
    let rtv = host.rtv(Some(&t.texture), None);
    // SAFETY: an open list; the target lives until the list has run.
    unsafe {
        l.OMSetRenderTargets(1, Some(&rtv), false, None);
        l.ClearRenderTargetView(rtv, &[0.0; 4], None);
        l.RSSetViewports(&[D3D12_VIEWPORT {
            Width: SIZE as f32,
            Height: SIZE as f32,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        l.RSSetScissorRects(&[full()]);
    }
    record(&list);
    // SAFETY: as above; the footprint matches the target (rows of 512 bytes).
    unsafe {
        l.ResourceBarrier(&[transition(
            &t.texture,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&t.readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: FORMAT,
                        Width: SIZE,
                        Height: SIZE,
                        Depth: 1,
                        RowPitch: SIZE * 16,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&t.texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        l.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        l.ResourceBarrier(&[transition(
            &t.texture,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )]);
    }
    list.close();
    host.execute(&[&list]);
    // It has run: what the argument clamp counted is taken.
    list.reset();
    let mut image = vec![[0f32; 4]; (SIZE * SIZE) as usize];
    // SAFETY: a read-back buffer the list has finished writing, as large as
    // the image.
    unsafe {
        let mut data = std::ptr::null_mut();
        t.readback.Map(0, None, Some(&mut data)).expect("mapped");
        std::ptr::copy_nonoverlapping(data.cast::<[f32; 4]>(), image.as_mut_ptr(), image.len());
        t.readback.Unmap(0, None);
    }
    image
}

fn full() -> windows::Win32::Foundation::RECT {
    windows::Win32::Foundation::RECT {
        left: 0,
        top: 0,
        right: SIZE as i32,
        bottom: SIZE as i32,
    }
}

/// Columns `from..to` (of the four quads) only.
fn columns(list: &HostList, from: u32, to: u32) {
    let quarter = (SIZE / 4) as i32;
    let rect = windows::Win32::Foundation::RECT {
        left: quarter * from as i32,
        top: 0,
        right: quarter * to as i32,
        bottom: SIZE as i32,
    };
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(&[rect]) };
}

/// A fresh title list state with `heaps` (views, samplers) bound and
/// `pipeline` found by every draw.
fn state(heaps: [This; 2], pipeline: &'static HostPipeline) -> State {
    TEST_PIPELINE.set(Some(pipeline));
    let mut state = State::default();
    state.set_heaps(&heaps);
    state
}

/// The debug layer's messages since the last frame: none at error level
/// or worse; the warnings, for the report.
fn no_errors(host: &Host, what: &str, warnings: &mut Vec<String>) {
    let Some(messages) = host.take_messages() else {
        return;
    };
    let errors: Vec<_> = messages
        .iter()
        .filter(|m| m.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0)
        .collect();
    assert!(errors.is_empty(), "{what}: debug layer errors: {errors:#?}");
    warnings.extend(
        messages
            .into_iter()
            .filter(|m| m.0 == D3D12_MESSAGE_SEVERITY_WARNING.0)
            .map(|m| format!("{what}: [{}] {}", m.1, m.2)),
    );
}

/// What the sample's four quads must give: TEXCOORD0 (x, y, column, ...),
/// x and y the texel centre's place in clip space, at every texel.
fn check_quads(image: &Image, what: &str, cols: std::ops::Range<u32>) {
    let n = SIZE as usize;
    for y in 0..n {
        for x in 0..n {
            let texel = image[y * n + x];
            let col = (x * 4 / n) as u32;
            if !cols.contains(&col) {
                continue;
            }
            let cx = (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let cy = 1.0 - (y as f32 + 0.5) / SIZE as f32 * 2.0;
            assert!(
                (texel[0] - cx).abs() < 1e-3 && (texel[1] - cy).abs() < 1e-3 && texel[2] == col as f32,
                "{what}: texel ({x}, {y}) is {texel:?}, not ({cx}, {cy}, {col}, ..)"
            );
        }
    }
}

/// The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's).
fn dxc() -> Option<std::path::PathBuf> {
    let dxc = match std::env::var_os("VICTORY_PC_DXC") {
        Some(p) => std::path::PathBuf::from(p),
        None => victory_shader::emit::validator::Validator::default_path()?.with_file_name("dxc.exe"),
    };
    dxc.exists().then_some(dxc)
}

/// An ordinary vertex shader with no bindings: a triangle strip of four
/// vertices covering the target, TEXCOORD0 (1, 2, 3, 4).
fn plain_vs(dxc: &std::path::Path) -> HostShader {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (hlsl, out) = (dir.path().join("vs.hlsl"), dir.path().join("vs.dxil"));
    std::fs::write(
        &hlsl,
        "struct O { float4 p : SV_Position; float4 t : TEXCOORD0; };
         O main(uint id : SV_VertexID) {
             O o;
             float2 uv = float2(id & 1, id >> 1);
             o.p = float4(uv * 2 - 1, 0.5, 1);
             o.t = float4(1, 2, 3, 4);
             return o;
         }",
    )
    .expect("written");
    let status = std::process::Command::new(dxc)
        .args(["-nologo", "-T", "vs_6_6", "-E", "main", "-Fo"])
        .arg(&out)
        .arg(&hlsl)
        .status()
        .expect("dxc runs");
    assert!(status.success(), "dxc failed for the plain vertex shader");
    HostShader {
        stage: victory_shader::HwStage::Vs,
        dxil: std::fs::read(out).expect("compiled"),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        mesh_emu: None,
    }
}

fn leak(p: HostPipeline) -> &'static HostPipeline {
    Box::leak(Box::new(p))
}

/// The tests here one at a time: each fills the whole ring once, and they
/// count draws in the same counters.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The direct emulated mesh path, whole: the image against the mesh
/// shader's and the quads', draws one after another in a list, a dispatch
/// in parts that wraps in the list's ring block, a draw dropped (and
/// counted) when no ring block is free, and ordinary vertex shader draws
/// after emulated ones in the same list (pipeline, root signatures and the
/// title's topology set again). No debug layer error throughout.
#[test]
fn emulated_mesh_draws_run_through_the_runtime() {
    let Some(host) = crate::host::host() else {
        eprintln!("no host device; skipped");
        return;
    };
    let _serial = serial();
    let debug = host.take_messages().is_some();
    let native_host = host.mesh_shaders();
    eprintln!("host: mesh shaders {native_host}, debug layer {debug}");
    let mut warnings = Vec::new();

    let ms = mesh_emu_sample::mesh(false, false).expect("the mesh form");
    let cs = mesh_emu_sample::mesh(true, false).expect("the compute form");
    let ps = mesh_emu_sample::pixel();
    let shaders: Vec<Arc<crate::pipeline::Shader>> = vec![
        crate::pipeline::test_shader("mesh", ms, Some(cs)),
        crate::pipeline::test_shader("pixel", ps.clone(), None),
    ];
    let g = test_graphics(FORMAT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    let emulated = leak(
        meshemu::with_mode(Mode::Force, || HostPipeline::new(&shaders, Some(&g))).expect("the emulated pipeline"),
    );
    let e = emulated.emu.as_deref().expect("drawn through the emulation");
    eprintln!(
        "root signature dwords: compute pass {}, draw {} (of {})",
        e.dwords[0],
        e.dwords[1],
        crate::pipeline::host::ROOT_DWORDS
    );
    assert!(e.dwords.iter().all(|&d| d <= crate::pipeline::host::ROOT_DWORDS));
    // The draw's vertex shader reads one constant and one table, its own.
    assert_eq!(e.dwords[1], 2, "the sample's pixel shader has no bindings");
    let native = native_host.then(|| {
        leak(meshemu::with_mode(Mode::Off, || HostPipeline::new(&shaders, Some(&g))).expect("the mesh pipeline"))
    });
    if let Some(n) = native {
        assert!(n.emu.is_none(), "off: the mesh shader draws");
    }
    no_errors(host, "pipelines", &mut warnings);

    // Both heaps, as titles bind them: host root signatures index both
    // directly.
    let heap = [
        crate::descriptor::test_heap(false, 64),
        crate::descriptor::test_heap(true, 16),
    ];
    let t = target(host);
    let ring = meshemu::ring().expect("the slot ring");
    let blocks = (ring.bytes / BLOCK) as usize;
    let counts = meshemu::draw_counts;

    // 1. The mesh shader's image (off), and the emulation's (force).
    let reference = native.map(|n| {
        let image = frame(host, &t, |list| state(heap, n).dispatch_mesh(list, 4));
        no_errors(host, "mesh shader draw", &mut warnings);
        image
    });
    let before = counts();
    let one = frame(host, &t, |list| state(heap, emulated).dispatch_mesh(list, 4));
    no_errors(host, "emulated draw", &mut warnings);
    let after = counts();
    assert_eq!((after[0] - before[0], after[1] - before[1], after[2] - before[2]), (1, 1, 4));
    check_quads(&one, "emulated draw", 0..4);
    if let Some(reference) = &reference {
        assert_eq!(&one, reference, "off and force differ");
    }
    assert_eq!(ring.free_blocks(), blocks, "the list's block came back when it was dropped");

    // 2. Draws one after another in one list: left half, right half, then
    // the first column again (each its own part of the list's block).
    let before = counts();
    let several = frame(host, &t, |list| {
        let mut s = state(heap, emulated);
        columns(list, 0, 2);
        s.dispatch_mesh(list, 4);
        columns(list, 2, 4);
        s.dispatch_mesh(list, 4);
        columns(list, 0, 1);
        s.dispatch_mesh(list, 1);
    });
    no_errors(host, "consecutive emulated draws", &mut warnings);
    let after = counts();
    assert_eq!(after[0] - before[0], 3);
    assert_eq!(after[3] - before[3], 0, "three small draws fit the block");
    assert_eq!(several, one, "consecutive draws");

    // 3. A dispatch larger than a block: parts, each after the first
    // starting the block over (the groups past the fourth fall off the
    // target; the first four must still be there).
    let per_group = 4 * 8 * 4 + 2 * 12;
    let most = ((BLOCK - 512) / per_group) as u32;
    let x = 2 * most + 5;
    let before = counts();
    let parts = frame(host, &t, |list| state(heap, emulated).dispatch_mesh(list, x));
    no_errors(host, "emulated draw in parts", &mut warnings);
    let after = counts();
    eprintln!("{x} groups: {} parts, {} wraps", after[1] - before[1], after[3] - before[3]);
    assert_eq!((after[1] - before[1], after[2] - before[2]), (3, u64::from(x)));
    assert_eq!(after[3] - before[3], 2, "parts 2 and 3 start the block over");
    assert_eq!(parts, one, "a draw in parts");

    // 4. No free block: the draw is dropped whole and counted, nothing is
    // written; once blocks are back, the next list draws.
    let mut held: Vec<RingUse> = Vec::new();
    while ring.free_blocks() > 0 {
        let mut u = RingUse::default();
        u.take(ring, BLOCK).expect("a free block");
        held.push(u);
    }
    let before = counts();
    let dropped = frame(host, &t, |list| state(heap, emulated).dispatch_mesh(list, 4));
    no_errors(host, "emulated draw with the ring full", &mut warnings);
    let after = counts();
    assert_eq!((after[0] - before[0], after[4] - before[4]), (0, 1), "dropped and counted");
    assert!(dropped.iter().all(|t| *t == [0.0; 4]), "a dropped draw writes nothing");
    drop(held);
    assert_eq!(ring.free_blocks(), blocks);
    let again = frame(host, &t, |list| state(heap, emulated).dispatch_mesh(list, 4));
    no_errors(host, "emulated draw after the ring emptied", &mut warnings);
    assert_eq!(again, one);

    // 5. Ordinary vertex shader draws among emulated ones in one list: the
    // title's triangle strip must hold for the vertex shader after the
    // emulated draw set a triangle list (else its four vertices are one
    // triangle, half the columns), and every pipeline and root signature
    // must be set again.
    match dxc() {
        Some(dxc) => {
            let vs = crate::pipeline::test_shader("vertex", plain_vs(&dxc), None);
            let plain_shaders = vec![vs, shaders[1].clone()];
            let plain = leak(
                meshemu::with_mode(Mode::Force, || HostPipeline::new(&plain_shaders, Some(&g)))
                    .expect("the plain pipeline"),
            );
            assert!(plain.emu.is_none() && !plain.mesh);
            let mixed = frame(host, &t, |list| {
                let mut s = state(heap, emulated);
                s.set_topology(list, TRIANGLE_STRIP);
                columns(list, 0, 4);
                s.dispatch_mesh(list, 2);
                TEST_PIPELINE.set(Some(plain));
                columns(list, 2, 4);
                s.draw(list, 4, 1, 0, 0);
                TEST_PIPELINE.set(Some(emulated));
                columns(list, 0, 1);
                s.dispatch_mesh(list, 1);
                TEST_PIPELINE.set(Some(plain));
                columns(list, 3, 4);
                s.draw(list, 4, 1, 0, 0);
            });
            no_errors(host, "vertex shader draws among emulated ones", &mut warnings);
            check_quads(&mixed, "mixed: the emulated columns", 0..2);
            let n = SIZE as usize;
            for y in 0..n {
                for x in n / 2..n {
                    assert_eq!(mixed[y * n + x], [1.0, 2.0, 3.0, 4.0], "mixed: the vertex shader's texel ({x}, {y})");
                }
            }
            // And the title's triangle list after an emulated draw.
            let list_topology = frame(host, &t, |list| {
                let mut s = state(heap, emulated);
                s.set_topology(list, TRIANGLE_LIST);
                s.dispatch_mesh(list, 4);
                TEST_PIPELINE.set(Some(plain));
                s.draw(list, 3, 1, 0, 0);
            });
            no_errors(host, "a vertex shader triangle list after an emulated draw", &mut warnings);
            // Its one triangle covers the lower left half: the left middle
            // texel is the vertex shader's, the top right one keeps the
            // emulated draw's colour.
            assert_eq!(list_topology[n / 2 * n], [1.0, 2.0, 3.0, 4.0]);
            assert_eq!(list_topology[n - 1], one[n - 1]);
        }
        None => eprintln!("no PC dxc.exe: the vertex shader draws were skipped"),
    }
    TEST_PIPELINE.set(None);
    eprintln!("debug layer warnings: {}", warnings.len());
    for w in warnings.iter().take(20) {
        eprintln!("  {w}");
    }
}

/// Title memory for indirect arguments: a title buffer of the process's
/// own memory, registered as titles' are, whose host copy every
/// submission brings up to date.
struct TitleBuffer {
    at: u64,
    len: u64,
}

impl TitleBuffer {
    const RESOURCE: usize = 0x7e57_4d45;

    fn new(len: u64) -> TitleBuffer {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: new memory, the test's own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0, "title memory");
        crate::shadow::register(Self::RESOURCE, at, len);
        TitleBuffer { at, len }
    }

    /// `words` at byte `offset`.
    fn write(&self, offset: u64, words: &[u32]) {
        assert!(offset + 4 * words.len() as u64 <= self.len);
        // SAFETY: inside the buffer's committed memory.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), (self.at + offset) as *mut u32, words.len());
        }
    }
}

impl Drop for TitleBuffer {
    fn drop(&mut self) {
        crate::shadow::unregister(Self::RESOURCE, self.at);
        // The host copy may outlive it (lists keep theirs): the memory stays.
    }
}

/// Columns `cols` (of the four quads) must be empty.
fn empty_columns(image: &Image, what: &str, cols: std::ops::Range<u32>) {
    let n = SIZE as usize;
    for y in 0..n {
        for x in 0..n {
            if cols.contains(&((x * 4 / n) as u32)) {
                assert_eq!(image[y * n + x], [0.0; 4], "{what}: texel ({x}, {y}) is drawn");
            }
        }
    }
}

/// The emulated indirect mesh path through `State::execute_indirect`
/// (kind 10): one record without a count buffer (a plain dispatch), several
/// records with and without a count buffer (each record's groups numbered
/// from 0, as natively, in its own slots), a count of 0, records cut to a
/// small span (counted, nothing past the span), records with y past 1
/// (cut and counted), several indirect and direct draws in one list (the
/// span filled again), and a dispatch dropped when no span is free. The
/// mesh shader's image (off) where the host has mesh shaders; no debug
/// layer error throughout.
#[test]
fn emulated_indirect_mesh_draws_run_through_the_runtime() {
    let Some(host) = crate::host::host() else {
        eprintln!("no host device; skipped");
        return;
    };
    let _serial = serial();
    let debug = host.take_messages().is_some();
    let native_host = host.mesh_shaders();
    eprintln!("host: mesh shaders {native_host}, debug layer {debug}");
    let mut warnings = Vec::new();

    let ms = mesh_emu_sample::mesh(false, false).expect("the mesh form");
    let cs = mesh_emu_sample::mesh(true, false).expect("the compute form");
    let shaders: Vec<Arc<crate::pipeline::Shader>> = vec![
        crate::pipeline::test_shader("mesh", ms, Some(cs)),
        crate::pipeline::test_shader("pixel", mesh_emu_sample::pixel(), None),
    ];
    let g = test_graphics(FORMAT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    let emulated = leak(
        meshemu::with_mode(Mode::Force, || HostPipeline::new(&shaders, Some(&g))).expect("the emulated pipeline"),
    );
    assert!(emulated.emu.is_some());
    let native = native_host.then(|| {
        leak(meshemu::with_mode(Mode::Off, || HostPipeline::new(&shaders, Some(&g))).expect("the mesh pipeline"))
    });
    no_errors(host, "pipelines", &mut warnings);
    let heap = [
        crate::descriptor::test_heap(false, 64),
        crate::descriptor::test_heap(true, 16),
    ];
    let t = target(host);
    let ring = meshemu::ring().expect("the slot ring");
    let blocks = (ring.bytes / BLOCK) as usize;

    // The arguments: records 16 bytes apart, their fourth word garbage the
    // clamp must not read as anything.
    const KIND: u32 = 10;
    const STRIDE: u32 = 16;
    let title = TitleBuffer::new(64 << 10);
    let records = |at: u64, list: &[[u32; 3]]| {
        let words: Vec<u32> = list.iter().flat_map(|r| [r[0], r[1], r[2], 0xdead_beef]).collect();
        title.write(at, &words);
    };
    let (single, several, counter, big, bigs, zero) = (0u64, 256, 1024, 2048, 2304, 2560);
    records(single, &[[4, 1, 1]]);
    // Record 1 asks for two groups in y: cut to one row (and counted), as
    // the native clamp cuts it.
    records(several, &[[1, 1, 1], [3, 2, 1], [0, 1, 1], [4, 1, 1]]);
    title.write(counter, &[3]);
    title.write(zero, &[0]);
    // Past what a span of one block holds (13,793 groups of the sample).
    records(big, &[[65_535, 1, 1]]);
    records(bigs, &[[13_000, 1, 1], [4_000, 1, 1]]);
    let at = |offset: u64| title.at + offset;

    let run = |p: &'static HostPipeline, (max, args, count): (u32, u64, Option<u64>)| {
        move |list: &HostList| {
            let ran = state(heap, p).execute_indirect(list, (KIND, STRIDE, max), at(args), count.map(at));
            assert!(ran, "the indirect mesh dispatch ran");
        }
    };
    let counts = meshemu::indirect_counts;
    // Each case: the emulated image, the counters' change (draws, records,
    // records cut), and the mesh shader's image where there is one.
    let mut case = |what: &str, call: (u32, u64, Option<u64>), span: Option<u32>, reference: bool| {
        let before = counts();
        let image = match span {
            Some(blocks) => meshemu::with_span(blocks, || frame(host, &t, run(emulated, call))),
            None => frame(host, &t, run(emulated, call)),
        };
        no_errors(host, what, &mut warnings);
        let after = counts();
        assert_eq!(ring.free_blocks(), blocks, "{what}: the list's span came back");
        if let Some(n) = native.filter(|_| reference) {
            let mesh = frame(host, &t, run(n, call));
            no_errors(host, &format!("{what} (mesh shader)"), &mut warnings);
            assert_eq!(image, mesh, "{what}: off and force differ");
        }
        (image, std::array::from_fn::<u64, 3, _>(|i| after[i] - before[i]))
    };

    // 1. One record, no count buffer: a plain dispatch of (4, 1, 1).
    let (one, d) = case("one record", (1, single, None), None, true);
    check_quads(&one, "one record", 0..4);
    assert_eq!(d, [1, 1, 0]);

    // 2. Four records, three by the count buffer: columns 0 (record 0) and
    // 0 to 2 (record 1, its groups numbered from 0); record 2 is empty and
    // record 3 is past the count.
    let (counted, d) = case("records by a count buffer", (4, several, Some(counter)), None, true);
    check_quads(&counted, "records by a count buffer", 0..3);
    empty_columns(&counted, "records by a count buffer", 3..4);
    assert_eq!(d, [1, 4, 1], "record 1's rows cut");

    // The same two with the span cleared to NaN first
    // (`VICTORY_MESH_EMU_POISON`): no draw reads a slot it did not write.
    for (what, call, expected) in [
        ("one record, span poisoned", (1, single, None), &one),
        ("records by a count buffer, span poisoned", (4, several, Some(counter)), &counted),
    ] {
        let (image, _) = meshemu::with_poison(Some(meshemu::POISON), || case(what, call, None, false));
        assert_eq!(&image, expected, "{what}");
    }

    // 3. Two records, no count buffer: the same columns.
    let (two, d) = case("two records", (2, several, None), None, true);
    assert_eq!(two, counted);
    assert_eq!(d, [1, 2, 1]);

    // 4. A count of 0: nothing.
    let (none, d) = case("a count of 0", (4, several, Some(zero)), None, true);
    assert!(none.iter().all(|t| *t == [0.0; 4]), "a count of 0 draws nothing");
    assert_eq!(d, [1, 4, 0]);

    // 5. Past the span (one block, 13,793 groups): one record cut from
    // 65,535 groups, and of two records the second cut from 4,000 to 793.
    // Groups 0 to 3 are drawn either way, what is past the span is not
    // written (the views end with the ring; GBV checks the bounds).
    let (cut, d) = case("one record past the span", (1, big, None), Some(1), false);
    assert_eq!(cut, one);
    assert_eq!(d, [1, 1, 1], "cut and counted");
    let (cut, d) = case("two records past the span", (2, bigs, None), Some(1), false);
    assert_eq!(cut, one);
    assert_eq!(d, [1, 2, 1], "the second cut and counted");

    // 6. Indirect and direct draws in one list: the span filled again by
    // each indirect one, the direct ones in the list's block.
    let before = counts();
    let mixed = frame(host, &t, |list| {
        let mut s = state(heap, emulated);
        columns(list, 0, 1);
        assert!(s.execute_indirect(list, (KIND, STRIDE, 1), at(single), None));
        columns(list, 1, 2);
        s.dispatch_mesh(list, 4);
        columns(list, 2, 4);
        assert!(s.execute_indirect(list, (KIND, STRIDE, 4), at(several), Some(at(counter))));
        columns(list, 0, 1);
        assert!(s.execute_indirect(list, (KIND, STRIDE, 1), at(single), None));
    });
    no_errors(host, "indirect and direct draws in one list", &mut warnings);
    let after = counts();
    assert_eq!(after[0] - before[0], 3);
    check_quads(&mixed, "indirect and direct draws in one list", 0..3);
    empty_columns(&mixed, "indirect and direct draws in one list", 3..4);
    assert_eq!(ring.free_blocks(), blocks);

    // 7. No free span: dropped and counted, nothing drawn.
    let mut held: Vec<RingUse> = Vec::new();
    while ring.free_blocks() > 0 {
        let mut u = RingUse::default();
        u.take(ring, BLOCK).expect("a free block");
        held.push(u);
    }
    let (before, dropped) = (meshemu::draw_counts(), counts());
    let image = frame(host, &t, |list| {
        assert!(!state(heap, emulated).execute_indirect(list, (KIND, STRIDE, 1), at(single), None));
    });
    no_errors(host, "an indirect draw with the ring full", &mut warnings);
    assert_eq!(meshemu::draw_counts()[4] - before[4], 1, "dropped for want of room, counted");
    assert_eq!(counts()[0], dropped[0], "not drawn");
    assert!(image.iter().all(|t| *t == [0.0; 4]));
    drop(held);
    assert_eq!(ring.free_blocks(), blocks);

    TEST_PIPELINE.set(None);
    drop(title);
    eprintln!("debug layer warnings: {}", warnings.len());
    for w in warnings.iter().take(20) {
        eprintln!("  {w}");
    }
}

/// The compute form's counts from the program's allocation request
/// (`s_sendmsg` GS_ALLOC_REQ, sent by every lane or by lane 0 alone) and
/// its edge flags, through the runtime, the list's ring block first
/// cleared (`VICTORY_MESH_EMU_POISON`'s clear) to dwords that read as the
/// on-target point (1, 1, 1, 1): a triangle past the program's count, or
/// one naming a vertex past it, would draw from that. Then the same with
/// the NaN poison, which a correct draw never reads. No debug layer error.
#[test]
fn emulated_mesh_counts_come_from_the_allocation_request() {
    use mesh_emu_sample::{Title, Variant, mesh_of, variant};
    let Some(host) = crate::host::host() else {
        eprintln!("no host device; skipped");
        return;
    };
    let _serial = serial();
    let debug = host.take_messages().is_some();
    eprintln!("host: mesh shaders {}, debug layer {debug}", host.mesh_shaders());
    let mut warnings = Vec::new();
    let g = test_graphics(FORMAT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    let pipeline = |code: &[u32]| {
        let shaders: Vec<Arc<crate::pipeline::Shader>> = vec![
            crate::pipeline::test_shader(
                "mesh",
                mesh_of(code, false, false).expect("the mesh form"),
                Some(mesh_of(code, true, false).expect("the compute form")),
            ),
            crate::pipeline::test_shader("pixel", mesh_emu_sample::pixel(), None),
        ];
        leak(meshemu::with_mode(Mode::Force, || HostPipeline::new(&shaders, Some(&g))).expect("the emulated pipeline"))
    };
    let heap = [
        crate::descriptor::test_heap(false, 64),
        crate::descriptor::test_heap(true, 16),
    ];
    let t = target(host);
    let draw = |p: &'static HostPipeline, poison: Option<u32>| {
        meshemu::with_poison(poison, || frame(host, &t, |list| state(heap, p).dispatch_mesh(list, 4)))
    };
    const DIRTY: u32 = 0x3F80_0000;

    let full = draw(pipeline(mesh_emu_sample::MESH), None);
    no_errors(host, "the sample", &mut warnings);
    check_quads(&full, "the sample", 0..4);
    let one = draw(pipeline(&variant(Variant { one: true, ..Default::default() })), None);
    no_errors(host, "one triangle per group", &mut warnings);
    assert_ne!(one, full);
    let none = vec![[0.0f32; 4]; full.len()];

    let cases: [(&str, Variant, &Image); 6] = [
        ("no request", Variant::default(), &full),
        ("edge flags", Variant { edges: true, ..Default::default() }, &full),
        ("1 triangle", Variant { alloc: Some(4 | 1 << 12), ..Default::default() }, &one),
        ("3 vertices, lane 0", Variant { alloc: Some(3 | 2 << 12), lane0: true, ..Default::default() }, &one),
        ("2 vertices, lane 0, edge flags", Variant { alloc: Some(2 | 2 << 12), lane0: true, edges: true, ..Default::default() }, &none),
        ("past the slots, lane 0", Variant { alloc: Some(0xFFF | 0xFFF << 12), lane0: true, ..Default::default() }, &full),
    ];
    // As the title's compiler places the request (lane 0 of the group, an
    // empty branch of its own, a merge with barriers), with a loop before it.
    let title = |m0: u32, t: Title| Variant { alloc: Some(m0), title: Some(t), ..Default::default() };
    let looped = Title { loop_branch: true, ..Default::default() };
    let jumped = Title { loop_jump: true, ..Default::default() };
    let titled: [(&str, Variant, &Image); 5] = [
        ("title-shaped after a loop closed by a plain jump, 1 triangle", title(4 | 1 << 12, jumped), &one),
        ("title-shaped, 1 triangle", title(4 | 1 << 12, Title::default()), &one),
        ("title-shaped, no vertices", title(0, Title::default()), &none),
        ("title-shaped after a loop, 3 vertices", title(3 | 2 << 12, looped), &one),
        ("title-shaped, the group ends when empty", title(0, Title { end_when_empty: true, ..Default::default() }), &none),
    ];
    for (what, v, expected) in cases.into_iter().chain(titled) {
        let p = pipeline(&variant(v));
        let expect_counts = if v.alloc.is_some() {
            victory_shader::emit::EmuCounts::Runtime
        } else {
            victory_shader::emit::EmuCounts::Declared
        };
        assert_eq!(p.emu.as_deref().expect("emulated").emu.counts, expect_counts, "{what}");
        for (poison, name) in [(DIRTY, "dirty"), (meshemu::POISON, "NaN")] {
            let image = draw(p, Some(poison));
            no_errors(host, &format!("{what}, {name} slots"), &mut warnings);
            assert!(&image == expected, "{what}, {name} slots: not the expected image");
        }
    }
    TEST_PIPELINE.set(None);
    eprintln!("debug layer warnings: {}", warnings.len());
    for w in warnings.iter().take(20) {
        eprintln!("  {w}");
    }
}
