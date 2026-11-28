//! Non-native bit-packed integer width (`u1`–`u63`, `i2`–`i63` excluding `{8, 16, 32}`)
//! target admission gate.
//!
//! Phase 1 admitted `Target::HirFaber` (Faber re-emission / formatting) and
//! `Target::HirFhir` (analyzed HIR artifact). Phase 2 adds `Target::HirRust`
//! (native-register scalar carriers plus bit-packed `tensor<uK|iK>` storage in
//! the Rust runtime) and the executable MIR surface (#2666): `Target::MirStepper`
//! (the interpreter, whose scalar carriers, packed tensor storage, and
//! conversions that wave lowered) and the FMIR package images, which serialize
//! the same MIR. Every other target refuses by name
//! (`non_native_int_width_target_unsupported`) until its own lowering lands.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::TypeTable;

const ISSUE: &str = "non_native_int_width_target_unsupported";

/// Target identities exempt from the non-native integer width rejection, named
/// once and shared: the two Phase 1 artifact targets, the Rust emitter, and the
/// executable MIR / FMIR targets.
const NON_NATIVE_INT_ADMITS: &[Target] = &[
    Target::HirFaber,
    Target::HirFhir,
    Target::HirRust,
    Target::MirStepper,
    Target::MirFmir,
    Target::MirFmirBinary,
];

/// Target identities exempt from the non-native integer width rejection.
fn target_admits_non_native_int(target: Target) -> bool {
    NON_NATIVE_INT_ADMITS.contains(&target)
}

/// Reject an authored non-native bit-packed integer width (`u1`–`u63`, `i2`–`i63`)
/// on a target outside the admission list.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `non_native_int_width_target_unsupported`,
/// the width marker, and the target's debug spelling when refused.
pub fn reject_non_native_int_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_non_native_int(target) {
        return Ok(());
    }
    let Some(width) = types.first_authored_non_native_int() else {
        return Ok(());
    };
    let marker = width.faber_marker().to_owned();
    Err(CodegenError::not_yet(
        format!("the non-native integer width `{marker}` has no carrier on the {target:?} target"),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", marker),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    ))
}

#[cfg(test)]
#[path = "non_native_int_gate_test.rs"]
mod tests;
