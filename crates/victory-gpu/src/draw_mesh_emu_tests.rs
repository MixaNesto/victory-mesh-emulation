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
