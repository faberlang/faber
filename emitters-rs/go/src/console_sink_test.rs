//! Imported `norma:console` sink constants lower to raw writes.
//!
//! A whole-module `norma:console` import carries no Go namespace binding for
//! its `out`/`err` constants, so `console.out ⇇ item` must never spell the
//! two-segment receiver. Both the stdout and stderr sink are covered, and the
//! raw write (no appended newline) is what the console body itself makes.

use crate::ConsoleSink;
use crate::GoCodegen;
use handroll::FxHashMap;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: span(),
    }
}

fn stmt(id: u32, expr: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr),
        span: span(),
    }
}

fn block(statements: Vec<HirStatement>) -> HirBlock {
    HirBlock::simple(statements, None, span())
}

/// `console.<member> ⇇ "<text>"` as a statement.
fn sink_into(
    id: u32,
    module: DefId,
    member: radix_lexer::Symbol,
    text: radix_lexer::Symbol,
) -> HirStatement {
    let sink = expr(
        id + 1,
        HirExpressionKind::Field(Box::new(expr(id, HirExpressionKind::Path(module))), member),
    );
    let item = expr(id + 2, HirExpressionKind::Literal(HirLiteral::String(text)));
    stmt(
        id + 3,
        expr(
            id + 4,
            HirExpressionKind::SinkInto {
                sink: Box::new(sink),
                item: Box::new(item),
            },
        ),
    )
}

#[test]
fn imported_console_sinks_write_raw_to_stdout_and_stderr() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let module = DefId(40);
    let out = interner.intern("out");
    let err = interner.intern("err");
    let stdout_item = interner.intern("42\n");
    let stderr_item = interner.intern("cave\n");

    let hir = HirModule {
        items: Vec::new(),
        entry: Some(block(vec![
            sink_into(10, module, out, stdout_item),
            sink_into(20, module, err, stderr_item),
        ])),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.set_console_sinks(FxHashMap::from_iter([
        ((module, out), ConsoleSink::Out),
        ((module, err), ConsoleSink::Err),
    ]));
    let code = codegen
        .generate(&hir, &types, &interner)
        .expect("emit imported console sink writes")
        .code;

    assert!(
        code.contains("if _, err := fmt.Print(\"42\\n\"); err != nil {"),
        "{code}"
    );
    assert!(
        code.contains("if _, err := fmt.Fprint(os.Stderr, \"cave\\n\"); err != nil {"),
        "{code}"
    );
    // The raw write appends no newline of its own.
    assert!(!code.contains("fmt.Println(\"42"), "{code}");
    // The undeclared namespace receiver is never spelled.
    assert!(!code.contains("console.out"), "{code}");
    assert!(!code.contains("console.err"), "{code}");
    assert!(code.contains("\"fmt\""), "{code}");
    assert!(code.contains("\"os\""), "{code}");
}
