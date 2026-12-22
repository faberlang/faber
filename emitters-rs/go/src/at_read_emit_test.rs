//! Go emission pins for the `at` read (la `apud`, need 65f5bb07): a failable
//! positional read over a list, a map and a text. The carrier is a Go
//! `(T, error)` closure whose error is the runner's report text
//! (`at: index out of range or key missing`); a receiver the closure cannot
//! express is refused by name (`go_at_read_unsupported`), never printed as a
//! method call Go rejects.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirModule,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, Primitive, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn int(value: u64, id: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: span(),
    }
}

/// `y ← <receiver>.apud(5)` with the result typed `result`.
fn emit_at_read(
    build_receiver: impl FnOnce(&mut TypeTable, &mut Interner) -> HirExpression,
    result: impl FnOnce(&mut TypeTable) -> TypeId,
) -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let receiver = build_receiver(&mut types, &mut interner);
    let result_ty = result(&mut types);
    let call = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern("apud"),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: int(5, 11, number),
                span: span(),
            }],
            None,
        ),
        ty: Some(result_ty),
        span: span(),
    };
    let local = HirStatement {
        id: HirId(12),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(1),
            name: interner.intern("y"),
            ty: Some(result_ty),
            init: Some(call),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|out| out.code)
}

#[test]
fn at_read_over_an_unsupported_receiver_is_refused_by_name() {
    let error = emit_at_read(
        |types, _| {
            let bytes = types.primitive(Primitive::Bytes);
            HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: Some(bytes),
                span: span(),
            }
        },
        |types| types.primitive(Primitive::Int),
    )
    .expect_err("an at read over octeti is refused");
    assert!(
        error
            .args
            .iter()
            .any(|arg| format!("{arg:?}").contains("go_at_read_unsupported_not_yet")),
        "{error:?}"
    );
}
