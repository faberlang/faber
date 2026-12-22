//! caca80ca rule 1: an `ignotum` value (a foreign value whose type the
//! checker could not name) crossing into a scalar cell at the implicit store
//! node emits the boundary coercion of the target: `int(...)`, `float(...)`,
//! `str(...)`, `bool(...)`.

use super::*;
use radix_hir::{
    HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    HirStatement, HirStatementKind, HirStoreKind, HirStoreSite,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn emit(hir: &HirModule, types: &TypeTable, interner: &Interner) -> String {
    PythonCodegen::new(hir, types, interner)
        .generate(hir, types, interner)
        .map(|output| output.code)
        .expect("an ignotum store emits")
}

/// The declaration `let <target> u ← <source>`: an implicit store of an
/// `ignotum`-typed source into a scalar cell of `target`.
fn unknown_store_probe(source: HirExpressionKind, target: Type) -> String {
    let mut interner = Interner::new();
    let slot = interner.intern("u");
    let mut types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let target = types.intern(target);
    let source = expr(1, source, Some(ignotum));
    let store = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(HirStoreSite {
                kind: HirStoreKind::Declaration,
                slot: Some(slot),
                inferred_from: None,
                inferred_text: None,
            }),
        },
        Some(target),
    );
    emit(
        &HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(3),
                    kind: HirStatementKind::Expr(store),
                    span: span(),
                }],
                None,
                span(),
            )),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        &types,
        &interner,
    )
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

#[test]
fn unknown_into_integer_cell_emits_int_coercion() {
    let code = unknown_store_probe(
        HirExpressionKind::Literal(HirLiteral::Int(2)),
        Type::Primitive(Primitive::Int),
    );
    assert!(code.contains("int("), "{code}");
}

#[test]
fn unknown_into_text_cell_emits_str_coercion() {
    let code = unknown_store_probe(
        HirExpressionKind::Literal(HirLiteral::Float(2.0)),
        Type::Primitive(Primitive::String),
    );
    assert!(code.contains("str("), "{code}");
}

#[test]
fn unknown_into_bivalens_cell_emits_bool_coercion() {
    let code = unknown_store_probe(
        HirExpressionKind::Literal(HirLiteral::Bool(true)),
        Type::Primitive(Primitive::Bool),
    );
    assert!(code.contains("bool("), "{code}");
}
