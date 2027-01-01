//! Annotation-label extraction for position-keyed `iuncta` member access.
//!
//! Labels never enter `crate::Type::Tuple` identity. These helpers read syntax annotations
//! and optionally record a position-aligned label vector in the resolver's binding table;
//! `lower::expr` and `lower::stmt` use that vector to lower named access to a constant index.
//! Expression lowering separately retains authored labels in the HIR presentation sidecar,
//! because the resulting index alone cannot distinguish labeled access from numeric access.
//! This file does not own either table or validate tuple arity, element types, or uniqueness.
//!
//! Annotation symbols and queried labels must share their interner, and recorded `DefId`s
//! must belong to that resolver run. Recognition uses the canonical `iuncta` spelling, not
//! alias resolution. Nonmatching annotations return `None` or leave the table unchanged;
//! no diagnostics, file access, or processes are produced here. A missing resolver row and
//! a recorded vector of unlabeled positions are distinct: member lowering falls back to
//! ordinary fields for the former, but reports an unknown tuple label for the latter.

use crate::Resolver;
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use radix_syntax::{Expr, ExprKind, GenericArgExpr, TypeExpr, TypeExprKind, VarDecl};

/// Extract per-position labels from an `iuncta<…>` type annotation.
///
/// Returns `None` unless the annotation is directly a named type spelled `iuncta` in
/// `interner`. Returns `Some` even when every slot is unlabeled or there are no arguments.
/// The vector preserves generic-argument order: type arguments contribute their optional
/// `iuncta_label`, while size/name/range arguments contribute `None` without validation.
/// Symbols must come from `interner`; labels are not normalized or deduplicated here.
/// Only the annotation's direct `Named` form is inspected; a qualified name or alias spelling
/// is not resolved even if it would denote a tuple. The separate type-mode field is ignored.
/// Nested tuple annotations contribute only their outer `iuncta_label`: their internal labels
/// are not flattened into the containing tuple. Returned symbols are copied handles, not owned
/// label strings, so the original interner is still required to recover their spellings.
///
/// # Panics
/// Panics if the directly named annotation's name symbol is out of range for `interner`.
#[must_use]
pub fn from_type_expr(ty: &TypeExpr, _interner: &Interner) -> Option<Vec<Option<Symbol>>> {
    let TypeExprKind::Named(_, params) = &ty.kind else {
        return None;
    };
    if ty.builtin_head != Some(radix_syntax::SyntaxBuiltinTypeHead::Tuple) {
        return None;
    }
    Some(
        params
            .iter()
            .map(|param| match param {
                GenericArgExpr::Type(ty) => ty.iuncta_label.as_ref().map(|ident| ident.name),
                GenericArgExpr::Size(_)
                | GenericArgExpr::Name(_)
                | GenericArgExpr::Range(_)
                | GenericArgExpr::Policy { .. }
                | GenericArgExpr::PolicyInfer { .. } => None,
            })
            .collect(),
    )
}

/// Extract per-position labels from a direct `iuncta<…>` constructor expression.
///
/// Transparent enclosing parentheses are peeled recursively. Returns `None` for any
/// other expression shape or a synthetic tuple constructor with no type arguments.
/// Returns `Some` even when every slot is unlabeled so callers can distinguish an
/// unlabeled tuple from a binding with no tuple-label metadata. Only outer `type_args`
/// labels are read; nested tuple constructors are not flattened.
#[must_use]
pub fn from_tuple_expr(expr: &Expr) -> Option<Vec<Option<Symbol>>> {
    match &expr.kind {
        ExprKind::Paren(inner) => from_tuple_expr(inner),
        ExprKind::Tuple(tuple) if !tuple.type_args.is_empty() => Some(
            tuple
                .type_args
                .iter()
                .map(|ty| ty.iuncta_label.as_ref().map(|ident| ident.name))
                .collect(),
        ),
        _ => None,
    }
}

/// Extract per-position labels for a variable declaration.
///
/// Explicit binding annotations remain authoritative. Only an unmoded, non-nullable
/// whole-type hole (`_`) recovers outer position-aligned labels from a direct
/// `iuncta<…>` constructor initializer (peeling transparent parentheses).
#[must_use]
pub fn from_var_decl(decl: &VarDecl, interner: &Interner) -> Option<Vec<Option<Symbol>>> {
    let ty = decl.ty.as_ref()?;
    if matches!(ty.kind, TypeExprKind::Infer) && ty.mode.is_none() && !ty.nullable {
        return decl.init.as_deref().and_then(from_tuple_expr);
    }
    from_type_expr(ty, interner)
}

/// Replace `def_id`'s resolver label row when `ty` directly names `iuncta`.
///
/// A matching annotation records even an empty or all-unlabeled vector. A nonmatching one
/// is a no-op: it does not remove a previous row. The caller must supply the binding's
/// definition identity and annotation symbols from the same resolver/interner context.
/// Inner `None` slots mean unlabeled positions, not absent analysis for the whole binding.
/// Because nonmatching annotations do not clear old rows, callers that reuse a definition
/// identity for a replacement annotation must manage stale metadata themselves; this helper
/// is not a general-purpose annotation-update operation.
///
/// # Panics
/// Panics under the same invalid-name-symbol condition as `from_type_expr`.
pub fn record_from_type_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    def_id: DefId,
    ty: &TypeExpr,
) {
    if let Some(labels) = from_type_expr(ty, interner) {
        resolver.record_tuple_element_labels(def_id, labels);
    }
}

/// Replace `def_id`'s resolver label row from `decl`'s annotation or whole-hole constructor.
///
/// Behaves like [`record_from_type_expr`] when `decl` has an explicit annotation, and like
/// recording [`from_tuple_expr`] when `decl`'s annotation is an unmoded, non-nullable `_`.
/// A nonmatching declaration is a no-op and does not remove any previous row.
///
/// # Panics
/// Panics under the same invalid-name-symbol condition as `from_type_expr`.
pub fn record_from_var_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    def_id: DefId,
    decl: &VarDecl,
) {
    if let Some(labels) = from_var_decl(decl, interner) {
        resolver.record_tuple_element_labels(def_id, labels);
    }
}

/// Return the first zero-based position equal to `label`, or `None` if absent.
///
/// Duplicate labels are not rejected here; the first match wins. Symbols are compared by
/// identity, so `label` and the optional slots must belong to the same interner. An empty
/// slice or a slice of only `None` entries has no match, even if the caller's type is a tuple.
#[must_use]
pub fn position_of(labels: &[Option<Symbol>], label: Symbol) -> Option<usize> {
    labels.iter().position(|slot| *slot == Some(label))
}
