//! Source-family dispatch and selector-result typing for HIR sort expressions.
//!
//! `expr.rs` supplies the mutable source and optional selector binding/body produced by HIR
//! lowering. They must belong to the checker's module and use its type table. Lowering supplies
//! the binding and body together; this checker uses a selector only when both are present.
//! Lists (including bounded/ranged lists) and sets supply elements; maps and ledgers supply
//! values or keys according to `HirSortSource`. Tensor, matrix, and sparsa sources receive a
//! dedicated refusal; other unsupported types, including vectors, use the non-collection error.
//!
//! A selector's explicit `redde` statements infer its key type; a block tail alone is not a
//! key. Without a selector, the ordered term is the key. Selector keys use the local
//! numeric/text/bool predicate recursively through nonempty tuples; unkeyed terms use only the
//! scalar predicate. Neither consults general ordering-contract conformance. Direction does
//! not affect typing and remains on the enclosing HIR node for consumers.
//!
//! Success returns an interned unbounded list of terms, never a list of selector keys. The
//! source and body are typed in place, and selector checking restores the enclosing return
//! inference state and lexical scopes. Result/key lists and the selector signature are interned
//! before MIR lowering in `radix-mir-lower/src/lower/collection_higher_order.rs`, which borrows
//! the table read-only. Rejections append named diagnostics and return `error_type`; an already
//! erroneous source is not diagnosed again. No sorting, file I/O, or process execution occurs.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirSortSource;
use radix_lexer::Span;

/// The admitted source families, with the element type each one orders.
enum SortSource {
    /// A list (bounded or ranged included): orders its elements.
    Array(TypeId),
    /// A set: orders its elements.
    Set(TypeId),
    /// A map or ledger: `from` orders its values, `ref` its keys.
    Map(TypeId, TypeId),
    /// A tensor, matrix or sparsa: refused by name.
    Tensor,
    /// Anything else: refused as not a collection.
    Other,
}

/// Type one sort expression and produce its `list<term>` result type.
///
/// `binding` and `body` must be paired by lowering; when either is absent the no-selector
/// path is used. The binding's definition ID is scoped to this selector, while its symbol is
/// not needed for typing. The caller records the returned type on the enclosing sort node.
///
/// Refused source families, key mode off a map/ledger, unordered terms/keys, or a selector
/// without `redde` append diagnostics and return `error_type`. An erroneous selector key is
/// exempt from the orderability refusal: a result list can still be returned after its own
/// diagnostic, so a non-error return is not a certificate of error-free checking.
pub(super) fn check_sort_expr(
    checker: &mut TypeChecker<'_>,
    source_mode: HirSortSource,
    source: &mut HirExpression,
    binding: Option<(DefId, Symbol)>,
    body: Option<&mut HirBlock>,
    span: Span,
) -> TypeId {
    let source_ty = checker.check_expr(source);
    let dispatch = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(source_ty))
        .1;
    // An already-errored source has reported its own diagnostic; sorting it
    // would only stack a second one on the same expression.
    if dispatch == checker.error_type {
        return checker.error_type;
    }
    let kind = match checker.types.get(dispatch) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => SortSource::Array(*element),
        Type::Set(element) => SortSource::Set(*element),
        Type::Map(key, value) | Type::Ledger(key, value) => SortSource::Map(*key, *value),
        Type::Tensor(..) | Type::Matrix(..) | Type::Sparse(..) => SortSource::Tensor,
        _ => SortSource::Other,
    };
    let element = match (kind, source_mode) {
        (SortSource::Tensor, _) => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortTensorUnsupported,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Other, _) => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortSourceNotCollection,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Array(_) | SortSource::Set(_), HirSortSource::Keys) => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortRefRequiresMap,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Array(element) | SortSource::Set(element), HirSortSource::Values) => element,
        (SortSource::Map(_, value), HirSortSource::Values) => value,
        (SortSource::Map(key, _), HirSortSource::Keys) => key,
    };
    let element = checker.resolve_inferred_type(element);
    let key_ty = if let (Some(binding), Some(body)) = (binding, body) {
        // `redde` belongs to the selector rather than the enclosing function. Save only
        // return-inference state here; this is not a full function-context switch (for
        // example, the current alternate-exit sink and await permission remain active).
        // The outer scope holds the term binder; check_block opens the body's inner scope.
        checker.push_scope();
        checker.insert_binding(binding.0, element);
        checker
            .control_stack
            .push(super::expr::ControlFrame::Boundary);
        let ((), inferred) = checker.with_inferred_return(|tc| {
            tc.check_block(body, None);
        });
        checker.control_stack.pop();
        checker.pop_scope();
        let Some(key) = inferred else {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortBodyRequiresReturn,
                body.span,
            );
            return checker.error_type;
        };
        let key = checker.resolve_inferred_type(key);
        // The error type is exempt: the body's own diagnostic already
        // explains the key, and repeating it as "unordered" would mislead.
        if key != checker.error_type && !is_sort_key_orderable(checker, key) {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortKeyUnordered,
                span,
            );
            return checker.error_type;
        }
        Some(key)
    } else {
        // No body: the terms themselves are the keys, so they must be
        // orderable. The error type is exempt for the same reason as above.
        if element != checker.error_type && !is_sort_orderable(checker, element) {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortSourceUnordered,
                span,
            );
            return checker.error_type;
        }
        None
    };
    // MIR lowering reads these carriers from a read-only type table, so
    // intern the element list, the key list and the key selector's function
    // type here where the form is admitted.
    let result = checker.types.array(element);
    if let Some(key) = key_ty {
        checker.types.array(key);
        let selector = FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: element,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: key,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: true,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        checker.types.function(selector);
    }
    result
}

/// The unkeyed sort-term predicate: numeric, text, or boolean by the checker's helpers.
///
/// This predicate does not consult the general `Orderable` contract, unwrap optional keys,
/// or synthesize a comparison function. Composite and user-defined keys do not pass merely
/// because another ordering operation can compare them.
pub(super) fn is_sort_orderable(checker: &TypeChecker<'_>, ty: TypeId) -> bool {
    checker.is_numeric(ty) || checker.is_text(ty) || checker.is_bool(ty)
}

/// The selector-key predicate: a nonempty tuple of recursively orderable keys, or one
/// scalar accepted by [`is_sort_orderable`].
///
/// An empty tuple and a tuple with a struct, array, or other unsupported member are not
/// orderable keys, so they keep the `SortKeyUnordered` refusal. Unkeyed sort terms stay on
/// the scalar predicate.
fn is_sort_key_orderable(checker: &TypeChecker<'_>, ty: TypeId) -> bool {
    let ty = checker.resolve_inferred_type(ty);
    let (_, payload) = checker.types.peel_access_marker(ty);
    match checker.types.get(payload) {
        Type::Tuple(elements) if !elements.is_empty() => elements
            .iter()
            .all(|element| is_sort_key_orderable(checker, *element)),
        _ => is_sort_orderable(checker, ty),
    }
}

/// Predicate for postfix triangle sort keys (#4979, #5237): reuses selector-sort
/// orderability (`is_sort_key_orderable`: scalars and nonempty orderable tuples),
/// optionally wrapped in a single nullable (`T?`) since triangle glyphs explicitly
/// specify missing-value placement.
fn is_triangle_sort_key_orderable(checker: &TypeChecker<'_>, ty: TypeId) -> bool {
    let ty = checker.resolve_inferred_type(ty);
    let (_, payload) = checker.types.peel_access_marker(ty);
    let inner = match checker.types.get(payload) {
        Type::Alias(_, target) | Type::Ref(_, target) => {
            return is_triangle_sort_key_orderable(checker, *target);
        }
        Type::Option(inner) => checker.resolve_inferred_type(*inner),
        _ => payload,
    };
    is_sort_key_orderable(checker, inner)
}

/// Check whether `ty` peels through inference vars, access markers, aliases,
/// and references to a `Type::Union`.
fn element_peels_to_union(checker: &mut TypeChecker<'_>, ty: TypeId) -> bool {
    let mut cur = checker.resolve_inferred_type(ty);
    for _ in 0..64 {
        cur = checker.types.peel_access_marker(cur).1;
        match checker.types.get(cur) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => {
                cur = checker.resolve_inferred_type(*inner);
            }
            Type::Union(_) => return true,
            _ => return false,
        }
    }
    false
}

/// Check a keyed sort expression (`sort from|ref <source> by [<key> <triangle>, ...] [range|exclusive|inclusive <expr>]`).
///
/// Reuses #4945 `lookup_named_projection` for every key on the resolved element type,
/// records each resolved projection type on `HirSortKey::ty`, and validates any trailing
/// observation range expression without changing ordinary collection sort or indexing rules.
pub(super) fn check_sort_keys_expr(
    checker: &mut TypeChecker<'_>,
    source_mode: HirSortSource,
    source: &mut HirExpression,
    keys: &mut [radix_hir::HirSortKey],
    range: Option<&mut radix_hir::HirSortRange>,
) -> TypeId {
    let source_ty = checker.check_expr(source);
    let dispatch = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(source_ty))
        .1;
    if dispatch == checker.error_type {
        if let Some(range) = range {
            checker.check_expr(&mut range.expr);
        }
        return checker.error_type;
    }
    let kind = match checker.types.get(dispatch) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => SortSource::Array(*element),
        Type::Set(element) => SortSource::Set(*element),
        Type::Map(key, value) | Type::Ledger(key, value) => SortSource::Map(*key, *value),
        Type::Tensor(..) | Type::Matrix(..) | Type::Sparse(..) => SortSource::Tensor,
        _ => SortSource::Other,
    };
    let element = match (kind, source_mode) {
        (SortSource::Tensor, _) => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortTensorUnsupported,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Other, _) => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortSourceNotCollection,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Array(_) | SortSource::Set(_), HirSortSource::Keys) => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortRefRequiresMap,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Array(element) | SortSource::Set(element), HirSortSource::Values) => element,
        (SortSource::Map(_, value), HirSortSource::Values) => value,
        (SortSource::Map(key, _), HirSortSource::Keys) => key,
    };
    let element = checker.resolve_inferred_type(element);
    let is_union_element = element_peels_to_union(checker, element);
    let mut failed = false;
    for key in keys {
        let key_name = checker
            .interner
            .as_ref()
            .map_or("", |interner| interner.resolve(key.name))
            .to_owned();
        match checker.lookup_named_projection(element, key.name) {
            super::projection_lookup::ProjectionLookup::Resolved(proj) => {
                // `radix-mir-lower` has no structural-record union dispatch and
                // `clif-lower` erases anonymous record shapes to one tagless
                // `MemberTest::Record` predicate, so refuse union sort keys
                // here rather than emitting an invalid `MirProjection::Field`
                // on a `Type::Union` (#5236).
                if is_union_element {
                    checker.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SortKeyAmbiguous,
                        key.span,
                        &[("key", key_name)],
                    );
                    failed = true;
                    continue;
                }
                let effective_ty = checker.effective_projection_read_type(element, &proj);
                let value_ty = checker.resolve_inferred_type(effective_ty);
                key.ty = Some(value_ty);
                if value_ty != checker.error_type
                    && !is_triangle_sort_key_orderable(checker, value_ty)
                {
                    checker.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SortKeyUnordered,
                        key.span,
                    );
                    failed = true;
                }
            }
            super::projection_lookup::ProjectionLookup::Absent => {
                checker.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SortKeyUnknown,
                    key.span,
                    &[("key", key_name)],
                );
                failed = true;
            }
            super::projection_lookup::ProjectionLookup::Ambiguous(_) => {
                checker.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SortKeyAmbiguous,
                    key.span,
                    &[("key", key_name)],
                );
                failed = true;
            }
        }
    }
    if let Some(range) = range {
        let range_ty = checker.check_expr(&mut range.expr);
        // Observation bounds and counts represent sequence positions, so decimal
        // widths (`d64`, `decimal[...]`) are rejected alongside non-integers.
        let is_whole_integer = |ty| {
            let resolved = checker.resolve_inferred_type(ty);
            resolved == checker.error_type || checker.is_integer_step_carrier(resolved)
        };
        let valid = match range.mode {
            radix_hir::HirSortRangeMode::Range => match &range.expr.kind {
                HirExpressionKind::Range {
                    start, end, step, ..
                } => {
                    let start_ok = start.ty.is_some_and(is_whole_integer);
                    let end_ok = end.ty.is_some_and(is_whole_integer);
                    // Positional observation ranges restrict a contiguous slice of the
                    // sorted sequence; stepped ranges are rejected explicitly.
                    start_ok && end_ok && step.is_none()
                }
                _ => false,
            },
            radix_hir::HirSortRangeMode::Exclusive | radix_hir::HirSortRangeMode::Inclusive => {
                !matches!(range.expr.kind, HirExpressionKind::Range { .. })
                    && is_whole_integer(range_ty)
            }
        };
        if !valid && range_ty != checker.error_type {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortRangeInvalid,
                range.span,
            );
            failed = true;
        }
    }
    if failed {
        return checker.error_type;
    }
    checker.types.array(element)
}
