//! Type checking of additional sources in a tensor reduction head.

use super::{SemanticErrorKind, TypeChecker};
use radix_hir::HirReductionLockstep;
use radix_types::{IndexId, Type, TypeId};

/// Check sources in the enclosing scope and compare each shape with the first.
pub(super) fn check_sources(
    checker: &mut TypeChecker<'_>,
    first_shape: IndexId,
    sources: &mut [HirReductionLockstep],
) -> Vec<(radix_types::DefId, TypeId)> {
    let mut bindings = Vec::with_capacity(sources.len());
    for extra in sources {
        let ty = checker.check_expr_as_direct_walk_source(&mut extra.source);
        if matches!(
            extra.source.kind,
            radix_hir::HirExpressionKind::Range { .. }
        ) && let Some(bound) = checker.intervallum_bound_type(ty)
        {
            let element = checker.constant_range_loop_type(&extra.source, bound);
            bindings.push((extra.binding.0, element));
            continue;
        }
        let ty = checker
            .types
            .peel_access_marker(checker.resolve_inferred_type(ty))
            .1;
        let (element, shape) = match checker.types.get(ty) {
            Type::Tensor(element, shape) | Type::Matrix(element, shape) => (*element, *shape),
            _ => {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable,
                    extra.source.span,
                );
                continue;
            }
        };
        checker.types.array(element);
        if let Err(failure) = super::lockstep_shape::prove_equal_shapes(checker, first_shape, shape)
        {
            checker.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven,
                extra.source.span,
                &[("reason", failure.reason().to_owned())],
            );
        }
        bindings.push((extra.binding.0, checker.resolve_inferred_type(element)));
    }
    bindings
}
