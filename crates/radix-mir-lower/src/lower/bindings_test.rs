//! A `ref` view over a bounded buffer binds zero-copy: the `ref` local stores
//! the peeled payload and no `Duplicate` ever targets its local. Part 2 of the
//! ref-bounded-view ruling (read-only view, zero-copy across targets): only a
//! `copy` bind may duplicate, and a `ref` bind is not one.

use super::*;
use radix_hir::{HirArrayElement, HirId, HirLiteral};
use radix_lexer::Symbol;
use radix_mir::MirPlaceBase;
use radix_types::{AccessMarker, IndexExpr, NumericWidth, TypeTable};

#[test]
fn ref_bound_bounded_list_never_duplicates_into_the_ref_local() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let capacity = types.intern_index(IndexExpr::Literal(4));
    let bounded = types.bounded_array(int_ty, capacity);
    let ref_view = types.access_marker(AccessMarker::Ref, bounded);
    let span = Span::default();

    let element = |id: u32, value: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(int_ty),
        span,
    };
    let a_def = DefId(31);
    let a = HirLocal {
        def_id: a_def,
        name: Symbol(61),
        ty: Some(bounded),
        init: Some(HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Array(vec![
                HirArrayElement::Expr(element(11, 1)),
                HirArrayElement::Expr(element(12, 2)),
                HirArrayElement::Expr(element(13, 3)),
                HirArrayElement::Expr(element(14, 4)),
            ]),
            ty: Some(bounded),
            span,
        }),
        mutable: true,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    let b_def = DefId(32);
    let b = HirLocal {
        def_id: b_def,
        name: Symbol(62),
        ty: Some(ref_view),
        init: Some(HirExpression { id: HirId(2), kind: HirExpressionKind::Path(a_def), ty: Some(ref_view), span }),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };

    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder.lower_local(&a, span).expect("the source lowers");
    builder.lower_local(&b, span).expect("the ref view lowers");

    // A read through the view composes projections onto the payload local; it
    // must never duplicate either side.
    let read = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Index(
            Box::new(HirExpression { id: HirId(4), kind: HirExpressionKind::Path(b_def), ty: Some(ref_view), span }),
            Box::new(element(5, 0)),
        ),
        ty: Some(int_ty),
        span,
    };
    builder
        .lower_expr_value(&read)
        .expect("a read through the view lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);

    let b_local = builder
        .bindings
        .get(&b_def)
        .expect("the view is bound")
        .local;
    let duplicates_to_b = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, destination }
                    if matches!(call.intrinsic, MirIntrinsic::Duplicate)
                        && destination
                            .as_ref()
                            .is_some_and(|place| place.base == MirPlaceBase::Local(b_local))
            )
        });
    assert!(
        !duplicates_to_b,
        "a ref view binds zero-copy: no Duplicate may target the view's local"
    );
}
