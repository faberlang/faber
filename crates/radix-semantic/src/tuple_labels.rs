//! Annotation-label extraction for position-keyed `iuncta` member access.
//!
//! Labels never enter `crate::Type::Tuple` identity. These helpers read syntax annotations
//! and optionally record a position-aligned label vector in the resolver's binding table;
//! `lower::expr` and `lower::stmt` use that vector to lower named access to a constant index.
//! This file does not own the table or validate tuple arity, element types, or label uniqueness.
//!
//! Annotation symbols and queried labels must share their interner, and recorded `DefId`s
//! must belong to that resolver run. Recognition uses the canonical `iuncta` spelling, not
//! alias resolution. Nonmatching annotations return `None` or leave the table unchanged;
//! no diagnostics, file access, or processes are produced here.

use crate::Resolver;
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use radix_syntax::{GenericArgExpr, TypeExpr, TypeExprKind};

/// Extract per-position labels from an `iuncta<…>` type annotation.
///
/// Returns `None` unless the annotation is directly a named type spelled `iuncta` in
/// `interner`. Returns `Some` even when every slot is unlabeled or there are no arguments.
/// The vector preserves generic-argument order: type arguments contribute their optional
/// `iuncta_label`, while size/name/range arguments contribute `None` without validation.
/// Symbols must come from `interner`; labels are not normalized or deduplicated here.
#[must_use]
pub fn from_type_expr(ty: &TypeExpr, interner: &Interner) -> Option<Vec<Option<Symbol>>> {
    let TypeExprKind::Named(name, params) = &ty.kind else {
        return None;
    };
    if interner.resolve(name.name) != "iuncta" {
        return None;
    }
    Some(
        params
            .iter()
            .map(|param| match param {
                GenericArgExpr::Type(ty) => ty.iuncta_label.as_ref().map(|ident| ident.name),
                GenericArgExpr::Size(_) | GenericArgExpr::Name(_) | GenericArgExpr::Range(_) => {
                    None
                }
            })
            .collect(),
    )
}

/// Replace `def_id`'s resolver label row when `ty` directly names `iuncta`.
///
/// A matching annotation records even an empty or all-unlabeled vector. A nonmatching one
/// is a no-op: it does not remove a previous row. The caller must supply the binding's
/// definition identity and annotation symbols from the same resolver/interner context.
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

/// Return the first zero-based position equal to `label`, or `None` if absent.
///
/// Duplicate labels are not rejected here; the first match wins. Symbols are compared by
/// identity, so `label` and the optional slots must belong to the same interner.
#[must_use]
pub fn position_of(labels: &[Option<Symbol>], label: Symbol) -> Option<usize> {
    labels.iter().position(|slot| *slot == Some(label))
}
