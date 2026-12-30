//! Radix hints and recoveries survive conversion assignment emission.
use crate::SwiftCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, NumericWidth, Primitive, TypeId, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::default(),
    }
}

#[test]
fn conversion_initializers_and_assignments_preserve_radix_and_recovery() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let span = Span::default();
    let mut statements = Vec::new();
    for (index, (hint, value, recovery)) in [
        (Some("hex"), "ff", 0),
        (Some("bin"), "101", 0),
        (Some("oct"), "17", 0),
        (Some("hex"), "zz", 42),
        (None, "17", 0),
    ]
    .into_iter()
    .enumerate()
    {
        let id = (index as u32) * 10 + 1;
        let def = DefId(id);
        let name = interner.intern(&format!("value{index}"));
        let value = interner.intern(value);
        let params = hint.map(|h| vec![interner.intern(h)]).unwrap_or_default();
        let convert = || {
            expr(
                id + 1,
                HirExpressionKind::ConversionAssign {
                    target: Box::new(expr(id + 2, HirExpressionKind::Path(def), int)),
                    source: Box::new(expr(
                        id + 3,
                        HirExpressionKind::Literal(HirLiteral::String(value)),
                        text,
                    )),
                    recovery: Some(Box::new(expr(
                        id + 4,
                        HirExpressionKind::Literal(HirLiteral::Int(recovery)),
                        int,
                    ))),
                    params: params.clone(),
                },
                int,
            )
        };
        statements.push(HirStatement {
            id: HirId(id + 5),
            kind: HirStatementKind::Local(HirLocal {
                def_id: def,
                name,
                ty: Some(int),
                init: Some(convert()),
                mutable: true,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span,
        });
        statements.push(HirStatement {
            id: HirId(id + 6),
            kind: HirStatementKind::Expr(convert()),
            span,
        });
    }
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(statements, None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    for (index, expected) in [
        "Int32(\"ff\", radix: 16) ?? 0",
        "Int32(\"101\", radix: 2) ?? 0",
        "Int32(\"17\", radix: 8) ?? 0",
        "Int32(\"zz\", radix: 16) ?? 42",
        "Int32(String(describing: \"17\")) ?? 0",
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            code.contains(&format!("var l_value{index}: Int32 = {expected}")),
            "{code}"
        );
        assert!(
            code.contains(&format!("l_value{index} = {expected};")),
            "{code}"
        );
    }
}
