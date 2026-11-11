//! Typecheck aligned list iteration represented by HIR `IteraLockstep`.
//!
//! `lower/stmt.rs` produces name binders and normally at least two sources;
//! `expr.rs` dispatches here with the mutable source expressions and body.
//! Definition IDs, types, and symbols must belong to the checker's current HIR,
//! arena, and interner. Sources are checked before the binder scope is installed.
//! Tensor sources receive an evidence-only equal-shape preflight; they still
//! retain the carrier refusal until storage and lowering obligations are met.
//!
//! Admission requires one binder per source, at most one shared coordinate, and
//! list carriers after access-marker peeling. Lockstep lists are admitted only
//! when exact lengths agree, or when every source is the same immutable binding.
//! Exact evidence comes from expression-only array literals and immutable paths
//! with a recorded initializer length; bounded capacity is only an upper bound.
//! Tensor shapes receive a separate evidence-only equal-shape preflight, but
//! tensors still receive the list-carrier refusal.
//!
//! Diagnostics accumulate while source and body checking continue, and the
//! expression returns `vacuum` even on error. Scope and coordinate range facts
//! are removed on normal return; source/body typing, inference changes, and
//! diagnostics remain. `lockstep_shape.rs` owns the tensor evidence comparison;
//! `loop_shape.rs` protects named iterated collections in the body. Neither
//! successful type recovery nor equal tensor shapes authorize emission of a
//! program with errors.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;

use super::expr::{
    ISSUE_ITERA_LOCKSTEP_AT_COORDINATE_CARDINALITY, ISSUE_ITERA_LOCKSTEP_LENGTH_MISMATCH,
    ISSUE_ITERA_LOCKSTEP_SOURCE_BINDER_ARITY_MISMATCH, ISSUE_ITERA_LOCKSTEP_SOURCE_REQUIRES_LIST,
};

const ISSUE_ITERA_LOCKSTEP_MAP_OR_SET_UNSUPPORTED: &str = "itera_lockstep_map_or_set_unsupported";
const ISSUE_ITERA_LOCKSTEP_LENGTH_UNPROVEN: &str = "itera_lockstep_length_unproven";

/// Check source/binder alignment, type loop-local names, and check the body.
///
/// The caller supplies lowered name bindings with distinct definition identities
/// and a nonempty source list (normally two or more); this function does not
/// enforce the minimum source count. Coordinates are `numerus`, and paired value
/// binders receive source element types. No expected type is imposed on sources.
///
/// Arity, coordinate, carrier, and known-length failures append type diagnostics
/// without stopping traversal. On a binder-count error only zipped source/binder
/// pairs are installed for recovery, never a valid partial walk. Returns the
/// arena's `vacuum` type, not a success token; callers must retain diagnostics.
/// A temporary scope and loop-shape context are restored before returning.
/// Excess coordinates are all installed for body recovery after their diagnostic;
/// neither binder recovery nor the body's tail expression changes the unit result.
pub(super) fn check_lockstep_expr(
    checker: &mut TypeChecker<'_>,
    sources: &mut [HirExpression],
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    body: &mut HirBlock,
    span: Span,
) -> TypeId {
    // A mismatched walk cannot be admitted. Continue checking its children
    // to collect independent errors, rather than treating zip's truncation as
    // a valid interpretation of the source.
    if sources.len() != bindings.len() {
        checker.errors.push(
            SemanticError::structured(SemanticErrorKind::TypeMismatch, span)
                .with_arg("issue", ISSUE_ITERA_LOCKSTEP_SOURCE_BINDER_ARITY_MISMATCH)
                .with_arg("expected", sources.len().to_string())
                .with_arg("actual", bindings.len().to_string()),
        );
    }

    // Shared `apud` cardinality: one coordinate names the shared index; more
    // than one never grows with the series.
    if coordinates.len() > 1 {
        checker.error_issue(
            SemanticErrorKind::TypeMismatch,
            ISSUE_ITERA_LOCKSTEP_AT_COORDINATE_CARDINALITY,
            span,
        );
    }

    let number = checker.number_type();
    let mut element_tys = Vec::with_capacity(bindings.len());
    let mut lengths = Vec::with_capacity(sources.len());
    let mut tensor_shapes = Vec::new();
    let mut all_length_sources = true;
    // Source expressions see only the surrounding scope, never the binders
    // introduced by this head. Keep all element types, including error sentinels,
    // so a refused carrier does not prevent checking its corresponding binder.
    for source in sources.iter_mut() {
        let source_ty = checker.check_expr(source);
        let dispatch_ty = checker
            .types
            .peel_access_marker(checker.resolve_inferred_type(source_ty))
            .1;
        let source_kind = checker.types.get(dispatch_ty).clone();
        let (element, length) = match source_kind {
            Type::Array(inner) => (inner, source_length(checker, source)),
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                (element, source_length(checker, source))
            }
            Type::Tensor(_, shape) => {
                tensor_shapes.push((shape, source.span));
                // Shape evidence alone cannot admit tensor walks. Keep the
                // carrier refusal until storage independence and tensor
                // lockstep lowering are available together. Concrete tensor
                // extents also contribute an element-count witness to the
                // independent equal-length check below.
                checker.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_ITERA_LOCKSTEP_SOURCE_REQUIRES_LIST,
                    source.span,
                );
                (checker.error_type, tensor_static_length(checker, shape))
            }
            Type::Map(..) | Type::Ledger(..) | Type::Set(_) => {
                all_length_sources = false;
                checker.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_ITERA_LOCKSTEP_MAP_OR_SET_UNSUPPORTED,
                    source.span,
                );
                (checker.error_type, None)
            }
            Type::Error => {
                all_length_sources = false;
                (checker.error_type, None)
            }
            _ => {
                // Preserve the ordinary not-iterable/cursor diagnostic for
                // sources with no iteration surface. Other iterable carriers
                // receive the lockstep-specific list requirement.
                let errors_before = checker.errors.len();
                checker.itera_element_type(dispatch_ty, radix_hir::HirIteraMode::Ex, source.span);
                if checker.errors.len() == errors_before {
                    checker.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_ITERA_LOCKSTEP_SOURCE_REQUIRES_LIST,
                        source.span,
                    );
                }
                (checker.error_type, None)
            }
        };
        element_tys.push(element);
        lengths.push(length);
    }

    // Non-tensor sources have their own carrier diagnostics; only tensor terms
    // participate in shape comparison, even when the head mixes carrier kinds.
    super::lockstep_shape::check_tensor_shapes(checker, &tensor_shapes);

    // Equality is a checker admission law, not a runtime truncation/zip guard.
    // A mismatch among exact witnesses is more informative than an unrelated
    // unknown source length, so report it once and do not add `unproven` too.
    if all_length_sources && sources.len() > 1 {
        let expected_length = lengths.iter().flatten().copied().next();
        if let Some(expected) = expected_length
            && let Some(actual) = lengths.iter().flatten().find(|actual| **actual != expected)
        {
            checker.errors.push(
                SemanticError::structured(SemanticErrorKind::TypeMismatch, span)
                    .with_arg("issue", ISSUE_ITERA_LOCKSTEP_LENGTH_MISMATCH)
                    .with_arg("expected", expected.to_string())
                    .with_arg("actual", actual.to_string()),
            );
        } else if lengths.iter().any(Option::is_none) && !all_same_immutable_path(checker, sources)
        {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_ITERA_LOCKSTEP_LENGTH_UNPROVEN,
                span,
            );
        }
    }

    checker.push_scope();
    for (def_id, _) in coordinates {
        checker.insert_binding(*def_id, number);
    }
    for ((def_id, _), element) in bindings.iter().zip(element_tys.iter()) {
        checker.insert_binding_with_scalar(*def_id, *element, false, mutable);
    }
    // Equality was established above by static evidence or immutable identity;
    // the range producer still decides which carriers and sources provide a bound.
    if let Some(first) = sources.first()
        && let Some(first_ty) = first.ty
    {
        checker.seed_coordinates(first_ty, Some(first), coordinates);
    }
    checker.check_loop_block_over(sources.iter(), body);
    checker.release_range_binders(coordinates.iter().map(|(def_id, _)| *def_id));
    checker.pop_scope();
    checker.vacuum_type()
}

/// Exact length evidence for a list source, including immutable local snapshots.
///
/// A capacity annotation is deliberately absent: it proves an upper bound, not
/// the current number of elements. Mutable paths cannot reuse their initializer
/// snapshot because later stores or calls may have changed the live length.
fn source_length(checker: &TypeChecker<'_>, source: &HirExpression) -> Option<u64> {
    match &source.kind {
        HirExpressionKind::Array(elements)
            if elements
                .iter()
                .all(|entry| matches!(entry, HirArrayElement::Expr(_))) =>
        {
            u64::try_from(elements.len()).ok()
        }
        HirExpressionKind::Path(def_id) if !checker.path_binding_is_mutable(source) => {
            checker.static_collection_lengths.get(def_id).copied()
        }
        _ => None,
    }
}

/// Exact element count evidence for a tensor with concrete extents.
///
/// This count participates only in the equal-length diagnostic. Tensor sources
/// still receive `itera_lockstep_source_requires_lista` and can never be
/// admitted by this proof.
fn tensor_static_length(checker: &mut TypeChecker<'_>, shape: IndexId) -> Option<u64> {
    let shape = checker.canonicalize_index(shape);
    let extents = match checker.types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions.clone(),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
        _ => vec![shape],
    };
    extents.into_iter().try_fold(1_u64, |length, extent| {
        let extent = checker.resolve_index(extent);
        let extent = radix_types::evaluate_index_dimension(extent, checker.types).ok()??;
        length.checked_mul(extent)
    })
}

/// Whether every source is the same visible immutable binding.
///
/// Identity proves pairwise equality even when no exact numerical length is
/// available. The rule intentionally excludes mutable bindings and arbitrary
/// equivalent-looking expressions.
fn all_same_immutable_path(checker: &TypeChecker<'_>, sources: &[HirExpression]) -> bool {
    let Some(HirExpression {
        kind: HirExpressionKind::Path(first),
        ..
    }) = sources.first()
    else {
        return false;
    };
    sources.iter().all(|source| {
        matches!(source.kind, HirExpressionKind::Path(def_id) if def_id == *first)
            && !checker.path_binding_is_mutable(source)
    })
}
