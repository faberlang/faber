//! HIR error and Rust type-support validation helpers.
//!
//! Rejects codegen for HIR containing error expressions and for types the Rust
//! target cannot represent. Boundary enforcement shared with the `radix` package
//! via copy.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Guarded known-range casts.
#![allow(clippy::cast_possible_truncation)]
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_types::{NumericWidth, Type, TypeId, TypeTable};

/// # Errors
pub fn reject_rust_unsupported_types(types: &TypeTable) -> Result<(), CodegenError> {
    for index in 0..types.type_count() {
        let ty = TypeId(index as u32);
        // A policy float cell must preserve its declared storage-width rounding
        // boundary. Bare f16/bf16 values are represented by an exact f32 carrier
        // and are used by the bit-pattern conversion helpers below.
        if let Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } = types.get(ty)
            && matches!(width, NumericWidth::F16 | NumericWidth::BF16)
        {
            let issue = match width {
                NumericWidth::F16 => "rust_target_fractus_f16_unsupported",
                _ => "rust_target_fractus_bf16_unsupported",
            };
            return Err(CodegenError::not_yet(
                format!(
                    "Rust target does not support {} until a half-float runtime representation exists",
                    width.faber_marker()
                ),
                vec![DiagnosticArg::new("issue", issue)],
            ));
        }
    }
    Ok(())
}

// find_error_expr_in_program consolidated into radix_codegen_shared (PRP-024 Stage 2)
