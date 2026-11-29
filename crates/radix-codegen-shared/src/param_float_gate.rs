//! Parameterized binary floating-point (`float[E, M]` / `float[S, E, M]`) target admission gate.
//!
//! Built-in canonical widths (`f16 = float[5, 10]`, `bf16 = float[8, 7]`, `f32 = float[8, 23]`,
//! `f64 = float[11, 52]`) canonicalize before this gate and continue through each backend's normal
//! float paths. Non-standard parameterized widths (`NumericWidth::FloatBits(_)`) and unspecialized
//! `Type::SymbolicFloat` require format-aware rounding, bitcasts, and packed storage: only
//! `Target::HirFaber` (re-emission), `Target::HirFhir` (analyzed HIR artifact), `Target::MirClif`
//! (JIT/AOT runtime), `Target::MirStepper` (MIR interpreter), and `Target::MirFmir` /
//! `Target::MirFmirBinary` (FMIR images) admit them. Every other target refuses with
//! `param_float_width_target_unsupported_not_yet` instead of silently lowering to `f64`/`float64`.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

const ISSUE: &str = "param_float_width_target_unsupported";

const PARAM_FLOAT_ADMITS: &[Target] = &[
    Target::HirFaber,
    Target::HirFhir,
    Target::MirClif,
    Target::MirStepper,
    Target::MirFmir,
    Target::MirFmirBinary,
];

fn target_admits_param_float(target: Target) -> bool {
    PARAM_FLOAT_ADMITS.contains(&target)
}

fn first_param_float_spelling(types: &TypeTable) -> Option<String> {
    (0..types.type_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        match types.get(ty) {
            Type::SizedNumeric(Primitive::Fractus, NumericWidth::FloatBits(format))
            | Type::PolicyFloat(_, NumericWidth::FloatBits(format))
            | Type::RangedFloat {
                width: NumericWidth::FloatBits(format),
                ..
            } => Some(format.format_spelling("float")),
            Type::SymbolicFloat { .. } => Some("float[S, E, M]".to_owned()),
            _ => None,
        }
    })
}

/// Reject a non-standard parameterized binary float (`float[S, E, M]`) on targets without
/// format-aware rounding and storage lowering.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `param_float_width_target_unsupported_not_yet`, the
/// format spelling, and the target's debug spelling when refused.
pub fn reject_param_float_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_param_float(target) {
        return Ok(());
    }
    let Some(spelling) = first_param_float_spelling(types) else {
        return Ok(());
    };
    Err(CodegenError::not_yet(
        format!(
            "the parameterized float width `{spelling}` has no format-aware lowering on the \
             {target:?} target yet"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", spelling),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    ))
}

#[cfg(test)]
#[path = "param_float_gate_test.rs"]
mod tests;
