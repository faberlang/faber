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
//! key. Without a selector, the ordered term is the key. Keys use the local numeric/text/bool
//! predicate, not general ordering-contract conformance. Direction does not affect typing and
//! remains on the enclosing HIR node for consumers.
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

/// `ref` (key ordering) on a source that has no keys (list or set).
const ISSUE_SORT_REF_REQUIRES_MAP: &str = "sort_ref_requires_map";
/// A tensor, matrix or sparsa source: refused by name, never implicitly
/// flattened.
const ISSUE_SORT_TENSOR_UNSUPPORTED: &str = "sort_tensor_unsupported";
/// Without a body, the ordered terms themselves must be orderable.
pub(super) const ISSUE_SORT_SOURCE_UNORDERED: &str = "sort_source_unordered";
/// With a body, the key it returns must be orderable.
const ISSUE_SORT_KEY_UNORDERED: &str = "sort_key_unordered";
/// The source is not one of the admitted collections.
const ISSUE_SORT_SOURCE_NOT_COLLECTION: &str = "sort_source_not_collection";
/// The selector contributed no `redde` type; a tail expression alone supplies no key.
const ISSUE_SORT_BODY_REQUIRES_REDDE: &str = "sort_body_requires_redde";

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
        Type::Tensor(..) | Type::Matrix(..) | Type::Sparsa(..) => SortSource::Tensor,
        _ => SortSource::Other,
    };
    let element = match (kind, source_mode) {
        (SortSource::Tensor, _) => {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SORT_TENSOR_UNSUPPORTED,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Other, _) => {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SORT_SOURCE_NOT_COLLECTION,
                source.span,
            );
            return checker.error_type;
        }
        (SortSource::Array(_) | SortSource::Set(_), HirSortSource::Keys) => {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SORT_REF_REQUIRES_MAP,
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
        let prev_return = checker.current_return.take();
        let prev_inferred = checker.inferred_return.take();
        let prev_allow = checker.allow_inferred_return;
        checker.allow_inferred_return = true;
        checker.check_block(body, None);
        let inferred = checker.inferred_return;
        checker.current_return = prev_return;
        checker.inferred_return = prev_inferred;
        checker.allow_inferred_return = prev_allow;
        checker.pop_scope();
        let Some(key) = inferred else {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SORT_BODY_REQUIRES_REDDE,
                body.span,
            );
            return checker.error_type;
        };
        let key = checker.resolve_inferred_type(key);
        // The error type is exempt: the body's own diagnostic already
        // explains the key, and repeating it as "unordered" would mislead.
        if key != checker.error_type && !is_sort_orderable(checker, key) {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SORT_KEY_UNORDERED,
                span,
            );
            return checker.error_type;
        }
        Some(key)
    } else {
        // No body: the terms themselves are the keys, so they must be
        // orderable. The error type is exempt for the same reason as above.
        if element != checker.error_type && !is_sort_orderable(checker, element) {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SORT_SOURCE_UNORDERED,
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
            is_free: false,
            is_pure: false,
        };
        checker.types.function(selector);
    }
    result
}

/// The sort-expression key predicate: numeric, text, or boolean by the checker's helpers.
///
/// This predicate does not consult the general `Orderable` contract, unwrap optional keys,
/// or synthesize a comparison function. Composite and user-defined keys do not pass merely
/// because another ordering operation can compare them.
pub(super) fn is_sort_orderable(checker: &TypeChecker<'_>, ty: TypeId) -> bool {
    checker.is_numeric(ty) || checker.is_text(ty) || checker.is_bool(ty)
}
