//! Valor carrier proofs: boxing, display, tag tests and typed reads, each
//! run through the real Python interpreter where the emitted module has an observable
//! effect (the corpus files pin the same rows end to end).

use super::*;
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirStatement,
    HirStatementKind,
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

fn stmt(id: u32, kind: HirStatementKind) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind,
        span: span(),
    }
}

fn local(
    def_id: DefId,
    name: radix_lexer::Symbol,
    ty: Option<radix_types::TypeId>,
    init: Option<HirExpression>,
) -> HirLocal {
    HirLocal {
        def_id,
        name,
        ty,
        init,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    }
}

fn emit(
    hir: &radix_hir::HirModule,
    table: &TypeTable,
    interner: &Interner,
) -> Result<String, CodegenError> {
    PythonCodegen::new(hir, table, interner)
        .generate(hir, table, interner)
        .map(|output| output.code)
}

fn entry(statements: Vec<HirStatement>) -> radix_hir::HirModule {
    radix_hir::HirModule {
        items: Vec::new(),
        entry: Some(radix_hir::HirBlock::simple(statements, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn conversion(
    id: u32,
    source: HirExpression,
    target: radix_types::TypeId,
    recovery: Option<HirExpression>,
) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: radix_hir::HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: recovery.map(Box::new),
            route: None,
            implicit: None,
        },
        Some(target),
    )
}

fn path(id: u32, def_id: DefId, ty: radix_types::TypeId) -> HirExpression {
    expr(id, HirExpressionKind::Path(def_id), Some(ty))
}

/// A read with no carrier here refuses by name instead of guessing.
#[test]
fn dynamic_value_read_without_carrier_refuses_by_name() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let valor = types.primitive(Primitive::Value);
    let regex = types.primitive(Primitive::Regex);
    let v = interner.intern("v");
    let read = conversion(2, path(3, DefId(20), valor), regex, None);
    let module = entry(vec![stmt(
        1,
        HirStatementKind::Local(local(
            DefId(20),
            v,
            Some(valor),
            Some(expr(
                4,
                HirExpressionKind::Literal(HirLiteral::Nil),
                Some(valor),
            )),
        )),
    )]);
    let mut module = module;
    module.entry = Some(radix_hir::HirBlock::simple(
        vec![
            stmt(
                1,
                HirStatementKind::Local(local(
                    DefId(20),
                    v,
                    Some(valor),
                    Some(conversion(
                        5,
                        expr(6, HirExpressionKind::Literal(HirLiteral::Nil), Some(valor)),
                        valor,
                        None,
                    )),
                )),
            ),
            stmt(
                7,
                HirStatementKind::Local(local(
                    DefId(22),
                    interner.intern("t"),
                    Some(regex),
                    Some(read),
                )),
            ),
        ],
        None,
        span(),
    ));
    let err = emit(&module, &types, &interner).expect_err("the regex read refuses");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "valor"),
        "the refusal names the valor construct: {err:?}"
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "python_target_unsupported_not_yet"),
        "the refusal carries the unsupported issue: {err:?}"
    );
}

/// A value read with no carrier names the target in English, not the Latin
/// type spelling.
#[test]
fn dynamic_value_read_names_the_missing_carrier_in_english() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let valor = types.primitive(Primitive::Value);
    let target = types.intern(radix_types::Type::Enum(DefId(30)));
    let v = interner.intern("v");
    let read = conversion(3, path(2, DefId(20), valor), target, None);
    let module = entry(vec![
        stmt(
            1,
            HirStatementKind::Local(local(
                DefId(20),
                v,
                Some(valor),
                Some(expr(
                    4,
                    HirExpressionKind::Literal(HirLiteral::Nil),
                    Some(valor),
                )),
            )),
        ),
        stmt(
            5,
            HirStatementKind::Local(local(
                DefId(22),
                interner.intern("t"),
                Some(target),
                Some(read),
            )),
        ),
    ]);
    let err = emit(&module, &types, &interner).expect_err("the union read refuses");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "carrier" && arg.value == "union"),
        "the refusal names the union carrier in English: {err:?}"
    );
}
