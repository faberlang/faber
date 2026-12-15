//! Complex floating-point (`complex<T>`, `cf32`, `cf64`) target admission gate.
//!
//! Scalar complex values require paired real/imaginary representation, Baudin–Smith-scaled division,
//! elementary complex math, and format-aware component rounding: `Target::HirFaber` (re-emission),
//! `Target::HirFhir` (analyzed HIR artifact), `Target::MirClif` (JIT/AOT runtime),
//! `Target::MirStepper` (MIR interpreter) admit them. Every other target refuses with
//! `complex_type_target_unsupported_not_yet` instead of silently widening or dropping imaginary parts.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

const ISSUE: &str = "complex_type_target_unsupported";

const COMPLEX_ADMITS: &[Target] = &[
    Target::HirFaber,
    Target::HirFhir,
    Target::MirClif,
    Target::MirStepper,
];

fn target_admits_complex(target: Target) -> bool {
    COMPLEX_ADMITS.contains(&target)
}

fn complex_spelling(types: &TypeTable, elem: radix_types::TypeId) -> String {
    let mut current = elem;
    let mut depth = 0usize;
    while depth < 16 {
        match types.get(current) {
            Type::Alias(_, inner) => {
                current = *inner;
                depth += 1;
            }
            _ => break,
        }
    }
    match types.get(current) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => "cf64".to_owned(),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => "cf32".to_owned(),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => "complex<f16>".to_owned(),
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => "complex<bf16>".to_owned(),
        Type::SizedNumeric(Primitive::Float, NumericWidth::FloatBits(format)) => {
            format!("complex<{}>", format.format_spelling("float"))
        }
        Type::SymbolicFloat { .. } => "complex<float[S, E, M]>".to_owned(),
        Type::SymbolicSigned { .. } => "complex<signed[W]>".to_owned(),
        Type::SymbolicUnsigned { .. } => "complex<unsigned[W]>".to_owned(),
        _ => "complex<T>".to_owned(),
    }
}

fn first_complex_spelling(types: &TypeTable) -> Option<String> {
    (0..types.type_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        match types.get(ty) {
            Type::Complex(elem) => Some(complex_spelling(types, *elem)),
            _ => None,
        }
    })
}

/// Reject a complex floating-point type (`complex<T>`, `cf32`, `cf64`) on targets without
/// native complex lowering.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `complex_type_target_unsupported_not_yet`, the type
/// spelling, and the target's canonical CLI spelling when refused.
pub fn reject_complex_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_complex(target) {
        return Ok(());
    }
    let Some(spelling) = first_complex_spelling(types) else {
        return Ok(());
    };
    Err(CodegenError::not_yet(
        format!("the complex type `{spelling}` has no lowering on the {target} target yet"),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", spelling),
            DiagnosticArg::new("target", target.as_str()),
        ],
    ))
}

#[cfg(test)]
#[path = "complex_gate_test.rs"]
mod tests;
