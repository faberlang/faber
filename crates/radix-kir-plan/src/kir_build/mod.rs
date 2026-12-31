//! Compile-only device program construction from package MIR.

use crate::device_program::{
    DeviceProgramBuildOptions, ResidentTransposePolicy, SharedInputGemvGridLimit,
};
use radix_diagnostics::{Diagnostic, DiagnosticId};
use radix_kir::{Target, TargetKind};

pub mod program;
pub mod training;
mod training_provenance;

/// Stable fail-closed diagnostic for a device-program construction failure.
#[must_use]
pub fn device_diag(context: &str, message: impl Into<String>) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        DiagnosticId::DeviceDescriptorInvalid,
        format!("device program {context}: {}", message.into()),
    )
}

/// Target-specific shared-input GEMV fold limit, or `None` when the target
/// does not fold shared-input GEMVs (or cannot host a GEMV workgroup). Every
/// built-in profile's single-device image admits the fold within its grid and
/// binding limits (`device::image`; WGSL has no execution image and its dump
/// profile follows the same fold), so emitted KIR, PTX, and dumps show the
/// launches that profile really makes.
#[must_use]
pub fn shared_gemv_limit(target: &Target) -> Option<SharedInputGemvGridLimit> {
    if !matches!(
        target.kind,
        TargetKind::Metal
            | TargetKind::Cranelift
            | TargetKind::Nvptx
            | TargetKind::Amdgcn(_)
            | TargetKind::Wgsl
    ) {
        return None;
    }
    SharedInputGemvGridLimit::for_target(target)
}

/// Resident right-transpose policy of a profile's single-device image.
///
/// CPU, Metal, CUDA and AMD fold an ordinary resident transpose into the
/// product. WGSL has no execution image and keeps the permute-swap-only
/// policy, so an ordinary transpose stays its own recipe.
#[must_use]
pub fn resident_transpose_policy(target: &Target) -> ResidentTransposePolicy {
    match target.kind {
        TargetKind::Metal | TargetKind::Cranelift | TargetKind::Nvptx | TargetKind::Amdgcn(_) => {
            ResidentTransposePolicy::Fold
        }
        TargetKind::Wgsl => ResidentTransposePolicy::PermuteSwapOnly,
    }
}

/// The document's build options for one fold group: a product or row operation
/// launches bare (the KIR recipes), matching the launches of an execution image.
#[must_use]
pub fn group_options(
    shared_gemv: Option<SharedInputGemvGridLimit>,
    resident_transposes: ResidentTransposePolicy,
) -> DeviceProgramBuildOptions {
    DeviceProgramBuildOptions {
        split_recipes: true,
        shared_input_gemv: shared_gemv.is_some(),
        shared_input_gemv_grid_limit: shared_gemv,
        resident_transposes,
        ..DeviceProgramBuildOptions::default()
    }
}
