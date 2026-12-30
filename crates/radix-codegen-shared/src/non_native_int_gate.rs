//! Non-native bit-packed integer width (`u1`–`u63`, `i2`–`i63` excluding `{8, 16, 32}`)
//! target admission gate.
//!
//! Phase 1 admitted `Target::HirFaber` (Faber re-emission / formatting) and
//! `Target::HirFhir` (analyzed HIR artifact). Phase 2 adds `Target::HirRust`
//! (native-register scalar carriers plus bit-packed `tensor<uK|iK>` storage in
//! the Rust runtime) and the executable MIR surface: `Target::MirStepper`
//! (the interpreter, whose scalar carriers, packed tensor storage, and
//! conversions that wave lowered), `Target::MirClif` (whose Cranelift lowering
//! carries packed scalars, packed tensors, and conversions), and the FMIR
//! package images, which serialize the same MIR. Metal admits packed widths
//! for device lowering. Every other target refuses by name
//! (`non_native_int_width_target_unsupported`) until its own lowering lands.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::{IntWidthAdmission, Target};
use radix_types::TypeTable;

const ISSUE: &str = "non_native_int_width_target_unsupported";
const WIDE_INT_ISSUE: &str = "wide_int_width_target_unsupported_not_yet";

/// Reject a wide static integer width (`65..=65535`) on a target that lacks a carrier.
///
/// Artifact targets (`HirFaber`, `HirFhir`) and the host MIR backends (`MirStepper`,
/// `MirClif`) admit all widths up to 65535. `HirRust`
/// admits authored widths up to 128 bits and inferred wider intermediates,
/// which must pass Rust's use-site precision checks. Checked-carrier text emitters admit inferred wide
/// arithmetic intermediates (the lowering traps in its native carrier) and refuse an
/// authored wide slot by name. Fortran, COBOL and Pascal also refuse inferred
/// widths above 128 bits when retained in the type table. Every other target
/// refuses widths above 64 bits,
/// inferred intermediates included.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `wide_int_width_target_unsupported_not_yet`,
/// the width marker, and the target's canonical CLI spelling when refused.
pub fn reject_wide_int_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    let width = match target.int_width_admission() {
        IntWidthAdmission::All | IntWidthAdmission::NativeAndWide => return Ok(()),
        IntWidthAdmission::UpTo128AndInferredWide => types.first_authored_over_128_int(),
        IntWidthAdmission::NativeAndInferredWide => types.first_authored_wide_int(),
        IntWidthAdmission::NativeAndExactInferred128 => types
            .first_authored_wide_int()
            .or_else(|| types.first_over_128_int())
            .or_else(|| types.first_unsupported_exact_int()),
        IntWidthAdmission::NativeOnly | IntWidthAdmission::PackedAndNative => types
            .first_authored_wide_int()
            .or_else(|| types.first_wide_int()),
    };
    let Some(width) = width else {
        return Ok(());
    };
    let marker = width.faber_marker().into_owned();
    Err(CodegenError::not_yet(
        format!("the wide integer width `{marker}` has no carrier on the {target} target"),
        vec![
            DiagnosticArg::new("issue", WIDE_INT_ISSUE),
            DiagnosticArg::new("type", marker),
            DiagnosticArg::new("target", target.as_str()),
        ],
    ))
}

/// Reject an authored non-native bit-packed integer width (`u1`–`u63`, `i2`–`i63`)
/// or unsupported wide integer width (`> 64`) on a target outside the admission list.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `non_native_int_width_target_unsupported_not_yet` or
/// `wide_int_width_target_unsupported_not_yet`, the width marker, and the target's canonical CLI
/// spelling when refused.
pub fn reject_non_native_int_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if matches!(
        target.int_width_admission(),
        IntWidthAdmission::NativeAndWide
            | IntWidthAdmission::NativeAndInferredWide
            | IntWidthAdmission::NativeAndExactInferred128
            | IntWidthAdmission::NativeOnly
    ) && let Some(width) = types.first_authored_non_native_int()
    {
        let marker = width.faber_marker().into_owned();
        return Err(CodegenError::not_yet(
            format!(
                "the non-native integer width `{marker}` has no carrier on the {target} target"
            ),
            vec![
                DiagnosticArg::new("issue", ISSUE),
                DiagnosticArg::new("type", marker),
                DiagnosticArg::new("target", target.as_str()),
            ],
        ));
    }
    reject_wide_int_type(types, target)
}

#[cfg(test)]
#[path = "non_native_int_gate_test.rs"]
mod tests;

/// Name an operation that has no exact implementation for an admitted width.
#[must_use]
pub fn unsupported_exact_int_operation(
    target: &str,
    width: radix_types::NumericWidth,
    operation: &str,
) -> CodegenError {
    let marker = width.faber_marker();
    CodegenError::not_yet(
        format!("operation `{operation}` on `{marker}` is not supported on {target}"),
        vec![
            DiagnosticArg::new("issue", "wide_int_operation_target_unsupported_not_yet"),
            DiagnosticArg::new("type", marker.into_owned()),
            DiagnosticArg::new("target", target),
            DiagnosticArg::new("construct", operation),
        ],
    )
}

/// A single operation over native integers can fuse with its trapping native
/// destination. The operation's only possible overflow is a destination
/// failure; neither an operand nor an observable intermediate is narrowed.
#[must_use]
pub fn can_fuse_trapping_int_store(types: &TypeTable, expr: &radix_hir::HirExpression) -> bool {
    use radix_hir::{HirBinOp, HirExpressionKind, HirUnOp};
    let native = |operand: &radix_hir::HirExpression| {
        operand
            .ty
            .and_then(|ty| radix_types::numeric_width::numerus_integer_width(types, ty))
            .is_some_and(|w| {
                w.is_fixed_int() && !w.is_wide_int() && w != radix_types::NumericWidth::U64
            })
    };
    match &expr.kind {
        HirExpressionKind::Binary(
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div,
            l,
            r,
        ) => native(l) && native(r),
        HirExpressionKind::Unary(HirUnOp::Neg, value) => native(value),
        _ => false,
    }
}
