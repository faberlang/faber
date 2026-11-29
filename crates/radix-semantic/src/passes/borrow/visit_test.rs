//! Companion unit tests for `borrow/visit.rs`: iterable element inference and
//! one-shot return-position consumption during expression visits.

use super::BorrowChecker;
use super::state::CheckPolicy;
use super::visit::iterable_element_type;
use crate::{Primitive, Resolver, Type, TypeTable};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId};
use radix_lexer::{Interner, Span};

#[test]
fn iterable_element_type_unwraps_aliases_and_collections() {
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Numerus));
    let arr_ty = types.intern(Type::Array(int_ty));
    let alias_ty = types.intern(Type::Alias(DefId(7), arr_ty));

    assert_eq!(iterable_element_type(arr_ty, &types), Some(int_ty));
    assert_eq!(iterable_element_type(alias_ty, &types), Some(int_ty));
    assert_eq!(iterable_element_type(int_ty, &types), None);
}

#[test]
fn visit_expr_consumes_return_position_flag_once() {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(5)),
        ty: None,
        span: Span::new(0, 1),
    };
    checker.check_return_expr(&expr);
    assert!(!checker.body.control.take_return());
}
