//! Mesh shaders on hosts without them (GTX 10 series and other cards at
//! feature level 12_1 with no mesh shader tier): the switch and, Phase 0,
//! the counts of what stands in the way.
//!
//! `VICTORY_MESH_EMULATION`:
//! - unset or `off`: as before, a mesh pipeline on such a host gets no host
//!   pipeline (its draws are dropped);
//! - `auto`: on such a host each mesh shader is also translated in its
//!   compute form (`victory_shader::emit::translate_mesh_emulated`, cached
//!   on disk beside the mesh form) and counted. Phase 0: its draws are still
//!   dropped; the draw path (a compute pass into a slot ring, then an
//!   indexed draw through `mesh_emu_vs`) is Phase 2-3;
//! - `force`: the same on any host, including one with mesh shaders (which
//!   meanwhile keeps drawing with them), to compare the forms.
//!
//! The counts, logged once a second while they change (and at the first
//! frame after they do): translated mesh shaders and those with
//! per-primitive outputs (`PSG1`, which the compute form refuses until
//! Phase 4 pulls them from a buffer: no geometry shader, as Pascal runs
//! them slowly and they would see the culled slots), pixel shaders that
//! read `SV_Barycentrics` (which Pascal lacks), shaders that need 64-bit
//! typed atomics, and compute forms made and refused.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
    match mode() {
        Mode::Off => false,
        Mode::Auto => !native,
        Mode::Force => true,
    }
}

/// The counters: mesh shaders translated, with `PSG1`; pixel shaders
/// translated, reading barycentrics; shaders needing 64-bit typed atomics;
/// compute forms made, refused.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const MESH: usize = 0;
const MESH_PSG1: usize = 1;
const PIXEL: usize = 2;
const PIXEL_BARYCENTRICS: usize = 3;
const ATOMIC_TYPED64: usize = 4;
const EMULATED: usize = 5;
const EMULATION_REFUSED: usize = 6;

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

fn snapshot() -> [u64; 7] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

/// The counts as a log line, if they changed since the last one.
pub(crate) fn changed_line() -> Option<String> {
    static LAST: std::sync::Mutex<[u64; 7]> = std::sync::Mutex::new([0; 7]);
    let now = snapshot();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == now {
        return None;
    }
    *last = now;
    Some(line(now))
}

fn line(c: [u64; 7]) -> String {
    format!(
        "mesh emulation blockers so far: {} mesh shaders translated, {} with per-primitive outputs (PSG1); \
         {} pixel shaders, {} reading barycentrics; {} shaders needing 64-bit typed atomics; \
         compute forms made {}, refused {} (VICTORY_MESH_EMULATION={:?})",
        c[MESH],
        c[MESH_PSG1],
        c[PIXEL],
        c[PIXEL_BARYCENTRICS],
        c[ATOMIC_TYPED64],
        c[EMULATED],
        c[EMULATION_REFUSED],
        mode(),
    )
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
}
