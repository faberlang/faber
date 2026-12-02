//! Parameterized fixed-point decimal (`decimal[S]` / `decimal[W, S]`) target admission gate.
//!
//! Built-in canonical `d64` (`decimal[64, 8]` / `decimal[8]`) and bare `decimal` canonicalize
//! before this gate and continue through each backend's normal decimal paths. Non-standard
//! parameterized decimal widths (`NumericWidth::DecimalBits(_)`) and unspecialized
//! `Type::SymbolicDecimal` require width/scale-aware store bounds, literals, and bitcasts: only
//! `Target::HirFaber` (re-emission), `Target::HirFhir` (analyzed HIR artifact), `Target::MirClif`
//! (JIT/AOT runtime), `Target::MirStepper` (MIR interpreter), and `Target::MirFmir` /
//! `Target::MirFmirBinary` (FMIR images) admit them. Every other target refuses with
//! `param_decimal_width_target_unsupported_not_yet` instead of silently widening to `d64`.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

const ISSUE: &str = "param_decimal_width_target_unsupported";

const PARAM_DECIMAL_ADMITS: &[Target] = &[
    Target::HirFaber,
    Target::HirFhir,
    Target::MirClif,
    Target::MirStepper,
    Target::MirFmir,
    Target::MirFmirBinary,
];

fn target_admits_param_decimal(target: Target) -> bool {
    PARAM_DECIMAL_ADMITS.contains(&target)
}

fn first_param_decimal_spelling(types: &TypeTable) -> Option<String> {
    (0..types.type_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        match types.get(ty) {
            Type::SizedNumeric(Primitive::Int, NumericWidth::DecimalBits(format)) => {
                Some(format.format_spelling("decimal"))
            }
            Type::SymbolicDecimal { .. } => Some("decimal[W, S]".to_owned()),
            _ => None,
        }
    })
}

/// Reject a non-standard parameterized decimal (`decimal[S]` / `decimal[W, S]`) on targets
/// without width/scale-aware lowering.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `param_decimal_width_target_unsupported_not_yet`, the
/// format spelling, and the target's debug spelling when refused.
pub fn reject_param_decimal_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_param_decimal(target) {
        return Ok(());
    }
    let Some(spelling) = first_param_decimal_spelling(types) else {
        return Ok(());
    };
    Err(CodegenError::not_yet(
        format!(
            "the parameterized decimal width `{spelling}` has no width/scale-aware lowering on \
             the {target:?} target yet"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", spelling),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    ))
}

#[cfg(test)]
#[path = "param_decimal_gate_test.rs"]
mod tests;
