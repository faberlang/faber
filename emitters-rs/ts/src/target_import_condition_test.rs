//! Target-native import conditions observe arbitrary TypeScript `unknown` values.

use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn emit_si_condition(primitive: Primitive) -> String {
    let interner = Interner::new();
    let types = TypeTable::new();
    let condition_ty = types.primitive(primitive);
    let condition = expr(
        2,
        HirExpressionKind::Path(radix_hir::DefId(42)),
        Some(condition_ty),
    );
    let si = expr(
        1,
        HirExpressionKind::If {
            cond: Box::new(condition),
            then_block: HirBlock::simple(Vec::new(), None, span()),
            then_catch: None,
            else_block: None,
        },
        None,
    );
    let statement = HirStatement {
        id: HirId(3),
        kind: HirStatementKind::Expr(si),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::module::TsCodegen::new(&hir, &types, &interner);
    let mut writer = radix_codegen_shared::CodeWriter::new();
    crate::stmt::generate_stmt(&codegen, &statement, &mut writer).expect("si condition emits");
    writer.finish()
}

#[test]
fn si_condition_on_ignotum_emits_boolean() {
    let code = emit_si_condition(Primitive::Unknown);
    assert!(code.contains("if (Boolean("), "{code}");
}
