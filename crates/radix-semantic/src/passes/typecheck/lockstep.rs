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
//! list carriers after access-marker peeling. Only non-spread array literals in
//! bounded/ranged carriers provide exact static lengths here: a declared capacity
//! is an upper bound, not a length witness. Known lengths must agree. Dynamic
//! equality is guarded by `lower_itera_lockstep_expr` in MIR lowering's
//! `lower/control.rs`; this checker neither proves it nor truncates the walk.
//!
//! Diagnostics accumulate while source and body checking continue, and the
//! expression returns `vacuum` even on error. Scope and coordinate range facts
//! are removed on normal return; source/body typing, inference changes, and
//! diagnostics remain. `lockstep_shape.rs` owns the tensor evidence comparison;
//! `loop_shape.rs` protects named iterated collections in the body. Neither
//! successful type recovery nor equal tensor shapes authorize emission of a
//! program with errors. There is no I/O.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;

use super::expr::{
    ISSUE_ITERA_LOCKSTEP_AT_COORDINATE_CARDINALITY, ISSUE_ITERA_LOCKSTEP_LENGTH_MISMATCH,
    ISSUE_ITERA_LOCKSTEP_SOURCE_BINDER_ARITY_MISMATCH, ISSUE_ITERA_LOCKSTEP_SOURCE_REQUIRES_LISTA,
};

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

    let numerus = checker.numerus_type();
    let mut element_tys = Vec::with_capacity(bindings.len());
    let mut literal_lengths: Vec<Option<u64>> = Vec::with_capacity(sources.len());
    let mut tensor_shapes = Vec::new();
    // Source expressions see only the surrounding scope, never the binders
    // introduced by this head. Keep all element types, including error sentinels,
    // so a refused carrier does not prevent checking its corresponding binder.
    for source in sources.iter_mut() {
        let source_ty = checker.check_expr(source);
        let dispatch_ty = checker
            .types
            .peel_access_marker(checker.resolve_inferred_type(source_ty))
            .1;
        let (element, literal_length) = match checker.types.get(dispatch_ty) {
            Type::Array(inner) => (*inner, None),
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                // Exact static length only when the expression is an array
                // literal: unannotated literals are exact witnesses of their
                // element count, while a `lista<T, magnitudo N>` binding keeps a
                // runtime `len <= N` carrier. Spread entries cannot witness an
                // exact element count without evaluating their sources.
                let literal = match &source.kind {
                    HirExpressionKind::Array(elements)
                        if elements
                            .iter()
                            .all(|entry| matches!(entry, HirArrayElement::Expr(_))) =>
                    {
                        Some(elements.len() as u64)
                    }
                    _ => None,
                };
                (*element, literal)
            }
            Type::Tensor(_, shape) => {
                tensor_shapes.push((*shape, source.span));
                // Shape evidence alone cannot admit tensor walks. Keep the
                // carrier refusal until storage independence and tensor
                // lockstep lowering are available together.
                checker.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_ITERA_LOCKSTEP_SOURCE_REQUIRES_LISTA,
                    source.span,
                );
                (checker.error_type, None)
            }
            _ => {
                checker.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_ITERA_LOCKSTEP_SOURCE_REQUIRES_LISTA,
                    source.span,
                );
                (checker.error_type, None)
            }
        };
        element_tys.push(element);
        literal_lengths.push(literal_length);
    }

    // Non-tensor sources have their own carrier diagnostics; only tensor terms
    // participate in shape comparison, even when the head mixes carrier kinds.
    super::lockstep_shape::check_tensor_shapes(checker, &tensor_shapes);

    // Compare known witnesses even when an earlier source has unknown length.
    // Unknown lengths defer to the MIR admission guard; bounded capacities alone
    // cannot replace that guard.
    let expected_length = literal_lengths.iter().flatten().copied().next();
    if let Some(expected) = expected_length {
        for length in literal_lengths.iter().flatten() {
            if *length != expected {
                checker.errors.push(
                    SemanticError::structured(SemanticErrorKind::TypeMismatch, span)
                        .with_arg("issue", ISSUE_ITERA_LOCKSTEP_LENGTH_MISMATCH)
                        .with_arg("expected", expected.to_string())
                        .with_arg("actual", length.to_string()),
                );
                break;
            }
        }
    }

    checker.push_scope();
    for (def_id, _) in coordinates {
        checker.insert_binding(*def_id, numerus);
    }
    for ((def_id, _), element) in bindings.iter().zip(element_tys.iter()) {
        checker.insert_binding(*def_id, *element);
    }
    // The MIR guard admits only equal lengths, so one source can anchor the
    // shared coordinate's range. The range producer decides which carriers and
    // source expressions can actually contribute a bound.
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
