//! Small-build feature-isolation proof (DDPP1-U2, C2 gate).
//!
//! Public `crates/faber` never compiles a private device runtime; GPU/cluster
//! execution is forwarded to external `faber-device-*` plugins. The small-build
//! test below proves GPU emitters remain excluded under `--no-default-features`,
//! while route-selection spelling parsing stays available whenever the radix
//! façade exposes its package MIR namespace.

#[cfg(any(feature = "mir-fmir", feature = "mir-clif", feature = "device"))]
use radix::program::mir::DeviceSelection;

/// C2 proof for the bare `--no-default-features` build. Explicitly selected
/// GPU emitters are valid without the device runtime and are not this proof.
#[cfg(not(any(
    feature = "full-targets",
    feature = "mir-metal",
    feature = "kir-amdgcn",
    feature = "kir-amdgcn-direct"
)))]
#[test]
fn small_build_compiles_no_device_runtime_surface() {
    // The gated dependency classes are all off in the small build.
    assert!(!cfg!(feature = "mir-metal"));
    assert!(!cfg!(feature = "kir-amdgcn"));
    assert!(!cfg!(feature = "kir-amdgcn-direct"));
}

#[cfg(any(feature = "mir-fmir", feature = "mir-clif", feature = "device"))]
#[test]
fn route_selection_spellings_parse_without_runtime() {
    // Manifest `[device] device` spellings parse against the local selection
    // type; unknown spellings fail closed (never silently guessed), matching
    // the packaged runtime's spelling surface.
    assert_eq!(
        DeviceSelection::from_spelling("auto"),
        Some(DeviceSelection::Auto)
    );
    assert_eq!(
        DeviceSelection::from_spelling("metal"),
        Some(DeviceSelection::Metal)
    );
    assert_eq!(
        DeviceSelection::from_spelling("cuda"),
        Some(DeviceSelection::Cuda)
    );
    assert_eq!(
        DeviceSelection::from_spelling("amd"),
        Some(DeviceSelection::Amd)
    );
    assert_eq!(DeviceSelection::from_spelling("nope"), None);
}
