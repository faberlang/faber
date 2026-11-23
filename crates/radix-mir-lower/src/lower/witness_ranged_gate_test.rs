use super::*;
use radix_types::{IndexExpr, IntPolicy, NumericWidth};

fn witness_type(types: &mut TypeTable) -> TypeId {
    let zero = types.intern_index(IndexExpr::Literal(0));
    let n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, n)
}

fn module(entry: Option<HirBlock>) -> radix_hir::HirModule {
    radix_hir::HirModule {
        items: Vec::new(),
        entry,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn a_witness_ended_store_declines_before_lowering() {
    let mut types = TypeTable::new();
    let witness = witness_type(&mut types);
    let store = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Conversio {
            source: Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: Some(types.primitive(Primitive::Numerus)),
                span: Span::default(),
            }),
            target: HirConversioTarget::Type(witness),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(witness),
        span: Span::default(),
    };
    let hir = module(Some(HirBlock::simple(
        vec![HirStatement { id: HirId(3), kind: HirStatementKind::Expr(store), span: Span::default() }],
        None,
        Span::default(),
    )));
    let errors = reject_witness_ranged_stores(&types, &hir).expect_err("witness store declines");
    assert_eq!(errors[0].issue, "ranged_witness_store_not_built");
}

#[test]
fn a_witness_ended_read_without_a_store_lowers() {
    let mut types = TypeTable::new();
    witness_type(&mut types);
    reject_witness_ranged_stores(&types, &module(None)).expect("a read-only witness type is not a store");
}
