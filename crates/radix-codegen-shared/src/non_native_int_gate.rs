//! Non-native bit-packed integer width (`u1`–`u63`, `i2`–`i63` excluding `{8, 16, 32}`)
//! target admission gate.
//!
//! Phase 1 admits `Target::HirFaber` (Faber re-emission / formatting) and
//! `Target::HirFhir` (analyzed HIR artifact); every other target refuses by name
//! (`non_native_int_width_target_unsupported`) until MIR/CLIF/KIR/Rust lowering lands.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::TypeTable;

const ISSUE: &str = "non_native_int_width_target_unsupported";

/// Target identities exempt from the non-native integer width rejection in Phase 1.
fn target_admits_non_native_int(target: Target) -> bool {
    matches!(target, Target::HirFaber | Target::HirFhir)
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
