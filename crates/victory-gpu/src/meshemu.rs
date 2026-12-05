//! Mesh shaders on hosts without them (GTX 10 series and other cards at
//! feature level 12_1 with no mesh shader tier): the switch and, Phase 0,
//! the counts of what stands in the way.
//!
//! `VICTORY_MESH_EMULATION`:
//! - unset or `off`: as before, a mesh pipeline on such a host gets no host
//!   pipeline (its draws are dropped);
//! - `auto`: on such a host each mesh shader is translated in its compute
//!   form (`victory_shader::emit::translate_mesh_emulated`, cached on disk
//!   beside the mesh form) and its pipeline is two host pipelines: the
//!   compute form, which writes vertex and triangle slots into the slot
//!   ring ([`Ring`]), and `mesh_emu_vs` with the title's pixel shader and
//!   graphics state, which draws them as an indexed triangle list
//!   (`draw.rs`, `State::emulated_mesh`). Direct mesh dispatches only:
//!   indirect ones are dropped and counted (Phase 3);
//! - `force`: the same on any host, including one with mesh shaders, which
//!   then draws through the emulation too (to compare it with `off` on the
//!   same device, WARP included).
//!
//! `VICTORY_MESH_EMU_MB` (default [`DEFAULT_MB`], 8 to 2048): the slot
//! ring's size. A host list takes one [`BLOCK`] of it with its first
//! emulated draw and gives it back when every submission of the list has
//! run (its reset; or when it is dropped), as it does its scratch chunks:
//! a block is never written while a list in flight may still read it. Each
//! emulated draw ends with its slots back in the common state, so the
//! list's next one may reuse its block from the start (a wrap). With no
//! free block, or a group larger than a block, the draw is dropped and
//! counted: nothing is written past the ring, whose views end with it.
//!
//! The counts, logged once a second while they change (and at the first
//! frame after they do): translated mesh shaders and those with
//! per-primitive outputs (`PSG1`, which the compute form refuses until
//! Phase 4 pulls them from a buffer: no geometry shader, as Pascal runs
//! them slowly and they would see the culled slots), pixel shaders that
//! read `SV_Barycentrics` (which Pascal lacks), shaders that need 64-bit
//! typed atomics, and compute forms made and refused.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use victory_shader::HwStage;
use victory_shader::emit::{HostShader, feature};

/// What `VICTORY_MESH_EMULATION` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Auto,
    Force,
}

/// `VICTORY_MESH_EMULATION`'s value, read once; an unknown value is `off`
/// (logged).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_EMULATION").ok();
        let mode = parse(value.as_deref());
        if mode == Mode::Off && value.as_deref().is_some_and(|v| !v.trim().eq_ignore_ascii_case("off")) {
            tracing::warn!(?value, "VICTORY_MESH_EMULATION: off, auto or force; taken as off");
        } else {
            tracing::info!(?mode, "mesh emulation");
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: the mode this thread's pipelines are made under.
    static FORCED: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// Tests: `f` with this thread's pipelines made under `mode`, whatever
/// `VICTORY_MESH_EMULATION` says.
#[cfg(test)]
pub(crate) fn with_mode<T>(mode: Mode, f: impl FnOnce() -> T) -> T {
    let before = FORCED.replace(Some(mode));
    let out = f();
    FORCED.set(before);
    out
}

fn current() -> Mode {
    #[cfg(test)]
    if let Some(mode) = FORCED.get() {
        return mode;
    }
    mode()
}

/// Pure, for testing.
fn parse(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("auto" | "1" | "on") => Mode::Auto,
        Some("force" | "2") => Mode::Force,
        _ => Mode::Off,
    }
}

/// Whether mesh shaders are translated in their compute form, on a host
/// that does (`native`) or does not run mesh shaders.
pub(crate) fn wanted(native: bool) -> bool {
    match current() {
        Mode::Off => false,
        Mode::Auto => !native,
        Mode::Force => true,
    }
}

/// The counters: mesh shaders translated, with `PSG1`; pixel shaders
/// translated, reading barycentrics; shaders needing 64-bit typed atomics;
/// compute forms made, refused; then the draws ([`Draws`]).
static COUNTS: [AtomicU64; COUNTED] = [const { AtomicU64::new(0) }; COUNTED];
const COUNTED: usize = 15;
const MESH: usize = 0;
const MESH_PSG1: usize = 1;
const PIXEL: usize = 2;
const PIXEL_BARYCENTRICS: usize = 3;
const ATOMIC_TYPED64: usize = 4;
const EMULATED: usize = 5;
const EMULATION_REFUSED: usize = 6;
const PIPELINES: usize = 7;
const PIPELINES_REFUSED: usize = 8;
const DRAWS: usize = 9;
const PARTS: usize = 10;
const GROUPS: usize = 11;
const WRAPS: usize = 12;
const DROPPED_FULL: usize = 13;
const DROPPED_OTHER: usize = 14;

/// What happened to an emulated draw, for [`count`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Draws {
    /// An emulated pipeline made (its two host pipelines), or refused.
    Pipeline,
    PipelineRefused,
    /// A direct mesh dispatch drawn: with `n` dispatch-and-draw parts and
    /// `groups` groups.
    Drawn { parts: u64, groups: u64 },
    /// A list started over in its ring block.
    Wrap,
    /// Dropped: no free ring block for its list (all held by lists in
    /// flight), or a group larger than a block.
    DroppedFull,
    /// Dropped otherwise: an indirect mesh dispatch (Phase 3), no view heap
    /// bound for the ring's views, no ring.
    DroppedOther,
}

/// Counts what happened to an emulated pipeline or draw.
pub(crate) fn count(what: Draws) {
    let at = match what {
        Draws::Pipeline => PIPELINES,
        Draws::PipelineRefused => PIPELINES_REFUSED,
        Draws::Drawn { parts, groups } => {
            COUNTS[PARTS].fetch_add(parts, Relaxed);
            COUNTS[GROUPS].fetch_add(groups, Relaxed);
            DRAWS
        }
        Draws::Wrap => WRAPS,
        Draws::DroppedFull => DROPPED_FULL,
        Draws::DroppedOther => DROPPED_OTHER,
    };
    COUNTS[at].fetch_add(1, Relaxed);
}

/// The draw counters, for tests: draws, parts, groups, wraps, dropped for
/// want of room, dropped otherwise.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn draw_counts() -> [u64; 6] {
    [DRAWS, PARTS, GROUPS, WRAPS, DROPPED_FULL, DROPPED_OTHER].map(|i| COUNTS[i].load(Relaxed))
}

/// Counts a translated shader (once per container).
pub(crate) fn translated(host: &HostShader) {
    let features = host.features();
    match host.stage {
        HwStage::Ms => {
            COUNTS[MESH].fetch_add(1, Relaxed);
            if host.has_primitive_outputs() {
                COUNTS[MESH_PSG1].fetch_add(1, Relaxed);
            }
        }
        HwStage::Ps => {
            COUNTS[PIXEL].fetch_add(1, Relaxed);
            if features & feature::BARYCENTRICS != 0 {
                COUNTS[PIXEL_BARYCENTRICS].fetch_add(1, Relaxed);
            }
        }
        _ => {}
    }
    if features & feature::ATOMIC_TYPED64 != 0 {
        COUNTS[ATOMIC_TYPED64].fetch_add(1, Relaxed);
    }
}

/// Counts a compute form made (`Ok`) or refused, and logs a refusal's
/// reason once per reason.
pub(crate) fn emulated(shader: &str, result: &Result<HostShader, String>) {
    match result {
        Ok(_) => {
            COUNTS[EMULATED].fetch_add(1, Relaxed);
        }
        Err(e) => {
            COUNTS[EMULATION_REFUSED].fetch_add(1, Relaxed);
            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(e) {
                seen.push(e.clone());
                tracing::warn!(shader, error = %e, "mesh shader has no compute form (logged once per reason)");
            }
        }
    }
}

fn snapshot() -> [u64; COUNTED] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

/// The counts as a log line, if they changed since the last one.
pub(crate) fn changed_line() -> Option<String> {
    static LAST: Mutex<[u64; COUNTED]> = Mutex::new([0; COUNTED]);
    let now = snapshot();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == now {
        return None;
    }
    *last = now;
    Some(line(now))
}

fn line(c: [u64; COUNTED]) -> String {
    let (held, peak) = blocks_held();
    format!(
        "mesh emulation so far: {} mesh shaders translated, {} with per-primitive outputs (PSG1); \
         {} pixel shaders, {} reading barycentrics; {} shaders needing 64-bit typed atomics; \
         compute forms made {}, refused {}; emulated pipelines made {}, refused {}; \
         draws {} in {} parts of {} groups, {} wraps; dropped {} for want of ring room, {} otherwise; \
         ring blocks held {held} (most {peak}) of {} (VICTORY_MESH_EMULATION={:?})",
        c[MESH],
        c[MESH_PSG1],
        c[PIXEL],
        c[PIXEL_BARYCENTRICS],
        c[ATOMIC_TYPED64],
        c[EMULATED],
        c[EMULATION_REFUSED],
        c[PIPELINES],
        c[PIPELINES_REFUSED],
        c[DRAWS],
        c[PARTS],
        c[GROUPS],
        c[WRAPS],
        c[DROPPED_FULL],
        c[DROPPED_OTHER],
        ring_bytes() / BLOCK,
        mode(),
    )
}

/// The slot ring's default size in MiB.
pub(crate) const DEFAULT_MB: u64 = 128;

/// Bytes of the ring a list holds: one block. Its largest group (256
/// vertices of 32 rows and 256 triangles) is 131 KiB.
pub(crate) const BLOCK: u64 = 2 << 20;

/// `VICTORY_MESH_EMU_MB`, read once: the ring's bytes.
pub(crate) fn ring_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_EMU_MB").ok();
        let bytes = parse_mb(value.as_deref());
        if value.is_some() {
            tracing::info!(?value, mib = bytes >> 20, "VICTORY_MESH_EMU_MB");
        }
        bytes
    })
}

/// Pure, for testing: MiB, clamped to 8..=2048 (byte offsets in the ring
/// are 32-bit in the shaders) and rounded down to whole blocks.
fn parse_mb(value: Option<&str>) -> u64 {
    let mb = value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MB)
        .clamp(8, 2048);
    (mb << 20) / BLOCK * BLOCK
}

/// The slot ring: one device-local buffer that compute forms write slots
/// into (through a raw UAV of all of it) and their draws read (a raw SRV
/// and index buffer views), and its blocks no list holds.
pub(crate) struct Ring {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) bytes: u64,
    free: Mutex<Vec<u32>>,
}

/// Blocks held now, and the most held at once.
static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn blocks_held() -> (u64, u64) {
    (HELD[0].load(Relaxed), HELD[1].load(Relaxed))
}

/// The ring, made on first use (`None` if the host refuses the buffer).
pub(crate) fn ring() -> Option<&'static Ring> {
    static RING: OnceLock<Option<Ring>> = OnceLock::new();
    RING.get_or_init(|| {
        let bytes = ring_bytes();
        let buffer = crate::host::host()?.uav_buffer(bytes)?;
        crate::host::name(&buffer, || format!("mesh emulation slot ring {} MiB", bytes >> 20));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let blocks = (bytes / BLOCK) as u32;
        tracing::info!(mib = bytes >> 20, blocks, "mesh emulation slot ring");
        Some(Ring {
            buffer,
            gpu,
            bytes,
            // Taken from the end: the first block first.
            free: Mutex::new((0..blocks).rev().collect()),
        })
    })
    .as_ref()
}

impl Ring {
    fn take(&self) -> Option<u32> {
        let block = self.free.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
        let held = HELD[0].fetch_add(1, Relaxed) + 1;
        HELD[1].fetch_max(held, Relaxed);
        Some(block)
    }

    fn give(&self, block: u32) {
        HELD[0].fetch_sub(1, Relaxed);
        self.free.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    }

    /// Blocks no list holds (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn free_blocks(&self) -> usize {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// A host list's block of the ring and the bytes it used of it since it
/// last started over.
#[derive(Default)]
pub(crate) struct RingUse {
    block: Option<u32>,
    used: u64,
}

impl RingUse {
    /// `bytes` (a multiple of 256) of the list's block for one part of an
    /// emulated draw: their byte offset in the ring. The list takes its
    /// block with its first part; a part that no longer fits starts the
    /// block over, which is safe because every part before it in the list
    /// ended with its slots back in the common state (that barrier waits
    /// for the draw that read them). `None`: no block free, or more bytes
    /// than a block.
    pub(crate) fn take(&mut self, ring: &Ring, bytes: u64) -> Option<u64> {
        if bytes > BLOCK {
            return None;
        }
        let block = match self.block {
            Some(block) => block,
            None => {
                let block = ring.take()?;
                self.block = Some(block);
                self.used = 0;
                block
            }
        };
        if self.used + bytes > BLOCK {
            self.used = 0;
            count(Draws::Wrap);
        }
        let at = u64::from(block) * BLOCK + self.used;
        self.used += bytes;
        Some(at)
    }

    /// Every submission of the list has run (or it is dropped): its block
    /// goes back to the ring.
    pub(crate) fn give_back(&mut self) {
        if let (Some(block), Some(ring)) = (self.block.take(), ring()) {
            ring.give(block);
        }
        self.used = 0;
    }
}

impl Drop for RingUse {
    fn drop(&mut self) {
        self.give_back();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_values() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("off")), Mode::Off);
        assert_eq!(parse(Some(" Auto ")), Mode::Auto);
        assert_eq!(parse(Some("1")), Mode::Auto);
        assert_eq!(parse(Some("FORCE")), Mode::Force);
        assert_eq!(parse(Some("sometimes")), Mode::Off);
    }

    #[test]
    fn the_ring_size_reads_its_values() {
        assert_eq!(parse_mb(None), DEFAULT_MB << 20);
        assert_eq!(parse_mb(Some("64")), 64 << 20);
        assert_eq!(parse_mb(Some(" 1 ")), 8 << 20, "at least 8 MiB");
        assert_eq!(parse_mb(Some("99999")), 2048 << 20, "byte offsets are 32-bit");
        assert_eq!(parse_mb(Some("13")), 12 << 20, "whole blocks");
        assert_eq!(parse_mb(Some("lots")), DEFAULT_MB << 20);
    }
}
