//! Choose an AMD GPU architecture spelling and preserve it in the packaged target identity.
//!
//! The AMD counterpart of `ptx`. Both helpers are pure: no device discovery, compiler
//! invocation, or architecture validation occurs here. A caller-supplied architecture is used
//! verbatim; `None` chooses the offline default `gfx942` (Instinct MI300X, CDNA3).
//!
//! The selected spelling must be used for both AMDGPU code-object compilation and artifact
//! metadata. FMIR compatibility checking interprets the returned `DeviceTargetId` when
//! selecting an artifact.

use radix_mir_fmir::DeviceTargetId;

/// Borrow the supplied architecture spelling, or return the static default `gfx942`.
///
/// `Some`, including an empty or unsupported spelling, is returned unchanged: the caller or
/// downstream compiler must establish validity. No allocation, discovery, normalization, or
/// fallback after compiler rejection occurs.
#[allow(dead_code)]
pub fn amd_target_for(host_arch: Option<&str>) -> &str {
    host_arch.unwrap_or("gfx942")
}

/// Own the target identity for an AMD code object already compiled for `compiled_arch`.
///
/// The ID is a copy of that spelling. The required features are the AMDGPU family feature
/// `amdgpu`, the ISA family `cdna3` when `compiled_arch` is `gfx942`, and the concrete
/// architecture itself: the same spelling pattern as the `amd` FMIR compatibility row.
/// An architecture without a known family gets only `amdgpu` and itself. This function
/// neither validates the spelling against FMIR's table nor proves a host admits the artifact.
#[allow(dead_code)]
pub fn amd_device_target_id(compiled_arch: &str) -> DeviceTargetId {
    let mut required_features = vec!["amdgpu".to_owned()];
    if compiled_arch == "gfx942" {
        required_features.push("cdna3".to_owned());
    }
    required_features.push(compiled_arch.to_owned());
    DeviceTargetId {
        id: compiled_arch.to_owned(),
        required_features,
    }
}

#[cfg(test)]
#[path = "amd_test.rs"]
mod tests;
