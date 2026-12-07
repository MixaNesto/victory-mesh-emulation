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
//!   (`draw.rs`, `State::emulated_mesh`, and for indirect mesh dispatches
//!   `State::emulated_indirect`);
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
//! `VICTORY_MESH_EMU_INDIRECT_MB` (default [`DEFAULT_INDIRECT_MB`], 2 to
//! 512, at most half the ring): the span an indirect mesh dispatch writes
//! its slots into. The CPU does not know an indirect dispatch's group
//! count, so it cannot cut it into parts of a block: a list takes one span
//! of that many consecutive blocks (from the ring's end; single blocks are
//! taken from its start) with its first emulated indirect dispatch, and
//! every such dispatch of the list fills it from its start, as many groups
//! as it holds. The argument clamp cuts the groups to that; each record it
//! cuts (the span is full, more than 65,535 groups, or a group count in y
//! or z past one) is counted (`indirect_clamped` in the line), read from
//! the list's budget buffer when the list is reset.
//!
//! `VICTORY_MESH_EMU_POISON=1` (diagnostics, default off): before the
//! compute form writes a part's slots (in a list's block, after a wrap too)
//! or an indirect dispatch's span, they are set to `0x7FC00000` (a float
//! NaN) in every dword (a copy, [`record_poison`]), so a triangle that reads a slot this part
//! did not write (a stale one) has a NaN corner and is not drawn: if the
//! stretched triangles go away with it, they read stale slots.
//!
//! The counts, logged once a second while they change (and at the first
//! frame after they do): translated mesh shaders and those with
//! per-primitive outputs (`PSG1`, which the compute form refuses until
//! Phase 4 pulls them from a buffer: no geometry shader, as Pascal runs
//! them slowly and they would see the culled slots), pixel shaders that
//! read `SV_Barycentrics` (which Pascal lacks), shaders that need 64-bit
//! typed atomics, and compute forms made and refused, and of those made,
//! where their vertex and triangle counts come from (`EmuCounts`: the
//! program's allocation request, or the slot counts, as a fallback when
//! the request's counts cannot safely reach every thread).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use victory_shader::HwStage;
use victory_shader::emit::{EmuCounts, HostShader, feature};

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
const COUNTED: usize = 20;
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
const INDIRECT: usize = 15;
const INDIRECT_RECORDS: usize = 16;
const INDIRECT_CLAMPED: usize = 17;
const COUNTS_RUNTIME: usize = 18;
const COUNTS_FALLBACK: usize = 19;

/// What happened to an emulated draw, for [`count`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Draws {
    /// An emulated pipeline made (its two host pipelines), or refused.
    Pipeline,
    PipelineRefused,
    /// A direct mesh dispatch drawn: with `n` dispatch-and-draw parts and
    /// `groups` groups.
    Drawn { parts: u64, groups: u64 },
    /// An indirect mesh dispatch drawn, of at most `records` records.
    Indirect { records: u64 },
    /// Records the argument clamp of indirect mesh dispatches cut (read
    /// back from the GPU).
    Clamped(u64),
    /// A list started over in its ring block.
    Wrap,
    /// Dropped: no free ring block for its list (all held by lists in
    /// flight), or a group larger than a block.
    DroppedFull,
    /// Dropped otherwise: no view heap bound for the ring's views, no ring,
    /// no argument clamp.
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
        Draws::Indirect { records } => {
            COUNTS[INDIRECT_RECORDS].fetch_add(records, Relaxed);
            INDIRECT
        }
        Draws::Clamped(records) => {
            COUNTS[INDIRECT_CLAMPED].fetch_add(records, Relaxed);
            return;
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

/// The indirect counters, for tests: dispatches drawn, their records,
/// records clamped.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn indirect_counts() -> [u64; 3] {
    [INDIRECT, INDIRECT_RECORDS, INDIRECT_CLAMPED].map(|i| COUNTS[i].load(Relaxed))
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
        Ok(host) => {
            COUNTS[EMULATED].fetch_add(1, Relaxed);
            let counts = host.mesh_emu.as_ref().map(|e| e.counts).unwrap_or_default();
            match counts {
                EmuCounts::Runtime => {
                    COUNTS[COUNTS_RUNTIME].fetch_add(1, Relaxed);
                }
                EmuCounts::Fallback(_) => {
                    COUNTS[COUNTS_FALLBACK].fetch_add(1, Relaxed);
                    let why = counts.fallback().unwrap_or("?");
                    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    if !seen.contains(&why) {
                        seen.push(why);
                        tracing::warn!(
                            shader,
                            why,
                            "mesh emulation: the compute form keeps the slot counts though the program sends its own (logged once per reason)"
                        );
                    }
                }
                EmuCounts::Declared => {}
            }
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
         compute forms made {}, refused {} (counts from the allocation request {}, slot counts as a fallback {}); \
         emulated pipelines made {}, refused {}; \
         draws {} in {} parts of {} groups, {} wraps; indirect draws {} of {} records, \
         indirect_clamped {}; dropped {} for want of ring room, {} otherwise; \
         ring blocks held {held} (most {peak}) of {}, indirect spans of {} (VICTORY_MESH_EMULATION={:?})",
        c[MESH],
        c[MESH_PSG1],
        c[PIXEL],
        c[PIXEL_BARYCENTRICS],
        c[ATOMIC_TYPED64],
        c[EMULATED],
        c[EMULATION_REFUSED],
        c[COUNTS_RUNTIME],
        c[COUNTS_FALLBACK],
        c[PIPELINES],
        c[PIPELINES_REFUSED],
        c[DRAWS],
        c[PARTS],
        c[GROUPS],
        c[WRAPS],
        c[INDIRECT],
        c[INDIRECT_RECORDS],
        c[INDIRECT_CLAMPED],
        c[DROPPED_FULL],
        c[DROPPED_OTHER],
        ring_bytes() / BLOCK,
        span_blocks(),
        mode(),
    )
}

/// What `VICTORY_MESH_EMU_POISON` clears slots to: a float NaN.
pub(crate) const POISON: u32 = 0x7FC0_0000;

/// `VICTORY_MESH_EMU_POISON=1`, read once: the value slots are cleared to
/// before the compute form writes them, or `None` (the default). Tests set
/// their own ([`with_poison`]).
pub(crate) fn poison() -> Option<u32> {
    if let Some(forced) = POISON_FORCED.get() {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_MESH_EMU_POISON").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_MESH_EMU_POISON=1: the slots of every emulated mesh draw are cleared to NaN before it writes them");
        }
        on
    });
    on.then_some(POISON)
}

thread_local! {
    static POISON_FORCED: std::cell::Cell<Option<Option<u32>>> = const { std::cell::Cell::new(None) };
}

/// `f` with slots cleared to `value` (or not, `None`) on this thread,
/// whatever `VICTORY_MESH_EMU_POISON` says.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn with_poison<T>(value: Option<u32>, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<Option<u32>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            POISON_FORCED.set(self.0);
        }
    }
    let _reset = Reset(POISON_FORCED.replace(Some(value)));
    f()
}

/// Records `bytes` of the ring from byte `at` set to `value` in every
/// dword, the ring going from the common state to the unordered access
/// state (which the compute form's pass wants next): COMMON → COPY_DEST,
/// copies from an upload buffer of [`BLOCK`] bytes of `value` (made once
/// per value), COPY_DEST → UNORDERED_ACCESS, which orders the copies before
/// the compute form's writes. (A copy, not `ClearUnorderedAccessViewUint`:
/// the debug layer refused the clear's handles in the runtime's heaps.)
pub(crate) fn record_poison(list: &crate::host::HostList, ring: &Ring, (at, bytes): (u64, u64), value: u32) {
    static SOURCES: Mutex<Vec<(u32, ID3D12Resource)>> = Mutex::new(Vec::new());
    let l = &list.list;
    let source = {
        let mut sources = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
        match sources.iter().find(|s| s.0 == value) {
            Some((_, b)) => Some(b.clone()),
            None => crate::host::host().and_then(|h| h.upload_buffer(BLOCK)).map(|(b, data)| {
                // SAFETY: the buffer's whole mapping, BLOCK bytes.
                unsafe { std::slice::from_raw_parts_mut(data.cast::<u32>(), (BLOCK / 4) as usize).fill(value) };
                crate::host::name(&b, || format!("mesh emulation poison {value:#x}"));
                sources.push((value, b.clone()));
                b
            }),
        }
    };
    let barrier = |before, after| crate::host::transition(&ring.buffer, before, after);
    // SAFETY: an open list; the ring and the source live as long as the
    // process; the range lies inside the ring.
    unsafe {
        match source {
            Some(source) => {
                l.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                let mut done = 0;
                while done < bytes {
                    let n = (bytes - done).min(BLOCK);
                    l.CopyBufferRegion(&ring.buffer, at + done, &source, 0, n);
                    done += n;
                }
                l.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            }
            None => l.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]),
        }
    }
}

/// The slot ring's default size in MiB: 384 blocks. A long session of
/// gameplay (2026-12-07, run 5) held at most 264 blocks (528 MiB, single
/// blocks and 4-block indirect spans together) with 0 draws dropped for want
/// of ring room; this leaves about 45% above that, and is under a tenth of
/// an 8 GiB card.
pub(crate) const DEFAULT_MB: u64 = 768;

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

/// The indirect span's default size in MiB: 4 blocks, what run 5 ran with
/// (685 of 10.3 million indirect records cut by the clamp, none of them
/// dropped). A list holds its span until it is reset, so a larger one
/// costs ring room in every list that draws indirectly.
pub(crate) const DEFAULT_INDIRECT_MB: u64 = 8;

/// `VICTORY_MESH_EMU_INDIRECT_MB`, read once: the blocks of a list's span
/// for indirect mesh dispatches.
pub(crate) fn span_blocks() -> u32 {
    #[cfg(test)]
    if let Some(blocks) = SPAN.get() {
        return blocks;
    }
    static BLOCKS: OnceLock<u32> = OnceLock::new();
    *BLOCKS.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_EMU_INDIRECT_MB").ok();
        let blocks = parse_span(value.as_deref(), ring_bytes());
        if value.is_some() {
            tracing::info!(?value, mib = u64::from(blocks) * (BLOCK >> 20), "VICTORY_MESH_EMU_INDIRECT_MB");
        }
        blocks
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: the span's blocks for lists that take theirs on this thread.
    static SPAN: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Tests: `f` with the spans lists take on this thread `blocks` long.
#[cfg(test)]
pub(crate) fn with_span<T>(blocks: u32, f: impl FnOnce() -> T) -> T {
    let before = SPAN.replace(Some(blocks));
    let out = f();
    SPAN.set(before);
    out
}

/// Pure, for testing: MiB, clamped to 2..=512 and to half of a ring of
/// `ring` bytes, in whole blocks.
fn parse_span(value: Option<&str>, ring: u64) -> u32 {
    let mb = value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_INDIRECT_MB)
        .clamp(2, 512);
    let most = (ring / BLOCK / 2).max(1);
    ((mb << 20) / BLOCK).clamp(1, most) as u32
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
/// and index buffer views), and which of its blocks no list holds.
pub(crate) struct Ring {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) bytes: u64,
    free: Mutex<Vec<bool>>,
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
            free: Mutex::new(vec![true; blocks as usize]),
        })
    })
    .as_ref()
}

impl Ring {
    /// The first free block.
    fn take(&self) -> Option<u32> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let block = free.iter().position(|&f| f)?;
        free[block] = false;
        held(1);
        Some(block as u32)
    }

    /// The last `n` consecutive free blocks: their first. Spans come from
    /// the end and single blocks from the start, so that single blocks
    /// held by lists in flight do not cut every run of free blocks.
    fn take_span(&self, n: u32) -> Option<u32> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let first = take_run(&mut free, n as usize)?;
        held(u64::from(n));
        Some(first as u32)
    }

    /// `n` blocks from `first` on are free again.
    fn give(&self, first: u32, n: u32) {
        HELD[0].fetch_sub(u64::from(n), Relaxed);
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        for f in &mut free[first as usize..(first + n) as usize] {
            debug_assert!(!*f, "a ring block given back twice");
            *f = true;
        }
    }

    /// Blocks no list holds (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn free_blocks(&self) -> usize {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|&&f| f).count()
    }
}

fn held(n: u64) {
    let now = HELD[0].fetch_add(n, Relaxed) + n;
    HELD[1].fetch_max(now, Relaxed);
}

/// Pure, for testing: marks the last run of `n` free blocks taken and
/// returns its first.
fn take_run(free: &mut [bool], n: usize) -> Option<usize> {
    if n == 0 || n > free.len() {
        return None;
    }
    let mut run = 0;
    for end in (0..free.len()).rev() {
        run = if free[end] { run + 1 } else { 0 };
        if run == n {
            free[end..end + n].fill(false);
            return Some(end);
        }
    }
    None
}

/// A host list's block of the ring and the bytes it used of it since it
/// last started over, and its span for indirect dispatches.
#[derive(Default)]
pub(crate) struct RingUse {
    block: Option<u32>,
    used: u64,
    span: Option<(u32, u32)>,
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

    /// The list's span for an indirect mesh dispatch (taken with its
    /// first): its byte offset in the ring and its bytes. Every indirect
    /// dispatch of the list fills it from the start, which is safe for the
    /// reason a wrap is ([`RingUse::take`]). `None`: no run of free blocks
    /// that long.
    pub(crate) fn span(&mut self, ring: &Ring) -> Option<(u64, u64)> {
        let (first, n) = match self.span {
            Some(span) => span,
            None => {
                let n = span_blocks();
                let span = (ring.take_span(n)?, n);
                self.span = Some(span);
                span
            }
        };
        Some((u64::from(first) * BLOCK, u64::from(n) * BLOCK))
    }

    /// Every submission of the list has run (or it is dropped): its block
    /// and span go back to the ring.
    pub(crate) fn give_back(&mut self) {
        if let Some(ring) = ring() {
            if let Some(block) = self.block.take() {
                ring.give(block, 1);
            }
            if let Some((first, n)) = self.span.take() {
                ring.give(first, n);
            }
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

    #[test]
    fn the_span_size_reads_its_values() {
        assert_eq!(parse_span(None, DEFAULT_MB << 20), (DEFAULT_INDIRECT_MB << 20) as u32 / BLOCK as u32);
        assert_eq!((DEFAULT_MB, DEFAULT_INDIRECT_MB), (768, 8), "the defaults run 5 measured");
        let ring = 256 << 20;
        assert_eq!(parse_span(Some("16"), ring), 8);
        assert_eq!(parse_span(Some("1"), ring), 1, "at least a block");
        assert_eq!(parse_span(Some("5"), ring), 2, "whole blocks");
        assert_eq!(parse_span(Some("512"), ring), 64, "at most half the ring");
        assert_eq!(parse_span(Some("512"), 8 << 20), 2);
    }

    #[test]
    fn spans_are_the_last_free_runs() {
        let mut free = vec![true; 8];
        assert_eq!(take_run(&mut free, 3), Some(5));
        assert_eq!(take_run(&mut free, 3), Some(2));
        assert_eq!(take_run(&mut free, 3), None, "two left");
        free[6] = true;
        assert_eq!(take_run(&mut free, 2), Some(0), "a run cut by a held block is skipped");
        assert_eq!(free, [false, false, false, false, false, false, true, false]);
        assert_eq!(take_run(&mut free, 1), Some(6));
        assert_eq!(take_run(&mut free, 0), None);
        assert_eq!(take_run(&mut free, 9), None);
    }
}
