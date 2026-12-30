//! Equivalence regression: `norma:console` and `faber:console` lower identically in C.

use crate::CCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirImport, HirImportItem, HirItem,
    HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{Primitive, TypeTable};

fn emit_console_program(import_path: &str) -> String {
    let mut names = Interner::new();
    let types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let console_def = DefId(1);
    let path = names.intern(import_path);
    let console = names.intern("console");
    let out_sym = names.intern("out");
    let msg = names.intern("salve\n");

    let import_item = HirItem {
        id: HirId(1),
        def_id: console_def,
        annotations: Vec::new(),
        kind: HirItemKind::Import(HirImport {
            path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: console_def,
                name: console,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: Span::default(),
    };
    let sink = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(console_def),
                ty: None,
                span: Span::default(),
            }),
            out_sym,
        ),
        ty: None,
        span: Span::default(),
    };
    let item = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Literal(HirLiteral::String(msg)),
        ty: Some(str_ty),
        span: Span::default(),
    };
    let stmt = HirStatement {
        id: HirId(5),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(6),
            kind: HirExpressionKind::SinkInto {
                sink: Box::new(sink),
                item: Box::new(item),
            },
            ty: None,
            span: Span::default(),
        }),
        span: Span::default(),
    };
    let hir = HirModule {
        items: vec![import_item],
        entry: Some(HirBlock::simple(vec![stmt], None, Span::default())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = CCodegen::new(&hir, &names);
    codegen
        .generate(&hir, &types, &names)
        .expect("console import emits C")
        .code
}

#[test]
fn norma_and_faber_console_imports_lower_identically() {
    let norma_output = emit_console_program("norma:console");
    let faber_output = emit_console_program("faber:console");
    assert_eq!(norma_output, faber_output);
    assert!(
        faber_output.contains("stdout"),
        "expected console sink output in emitted C:\n{faber_output}"
    );
}
