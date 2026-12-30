//! Equivalence regressions: `norma:console` and `faber:console` lower identically in TypeScript.

use crate::TsCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirImport, HirImportItem,
    HirItem, HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{Primitive, TypeTable};

fn try_emit_whole_module_console(
    import_path: &str,
    alias: Option<&str>,
) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let console_def = DefId(10);
    let path = interner.intern(import_path);
    let console = interner.intern("console");
    let alias_sym = alias.map(|name| interner.intern(name));
    let out = interner.intern("out");
    let msg = interner.intern("salve\n");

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
                alias: alias_sym,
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
            out,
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
    let codegen = TsCodegen::new(&hir, &types, &interner);
    codegen
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

fn emit_whole_module_console(import_path: &str, alias: Option<&str>) -> String {
    try_emit_whole_module_console(import_path, alias)
        .expect("whole-module console import emits TypeScript")
}

fn emit_selective_console(import_path: &str, alias: Option<&str>) -> String {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let import_def = DefId(1);
    let print_def = DefId(20);
    let path = interner.intern(import_path);
    let print = interner.intern("print");
    let alias_sym = alias.map(|name| interner.intern(name));
    let msg = interner.intern("salve");

    let import_item = HirItem {
        id: HirId(1),
        def_id: import_def,
        annotations: Vec::new(),
        kind: HirItemKind::Import(HirImport {
            path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: print_def,
                name: print,
                alias: alias_sym,
            }],
            selective: true,
            target: None,
        }),
        span: Span::default(),
    };
    let call = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(4),
                    kind: HirExpressionKind::Path(print_def),
                    ty: None,
                    span: Span::default(),
                }),
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: HirExpression {
                        id: HirId(5),
                        kind: HirExpressionKind::Literal(HirLiteral::String(msg)),
                        ty: Some(str_ty),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                None,
            ),
            ty: None,
            span: Span::default(),
        }),
        span: Span::default(),
    };
    let hir = HirModule {
        items: vec![import_item],
        entry: Some(HirBlock::simple(vec![call], None, Span::default())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&hir, &types, &interner);
    codegen
        .generate(&hir, &types, &interner)
        .expect("selective console import emits TypeScript")
        .code
}

#[test]
fn norma_and_faber_console_imports_lower_identically() {
    let norma_whole = emit_whole_module_console("norma:console", None);
    let faber_whole = emit_whole_module_console("faber:console", None);
    assert_eq!(norma_whole, faber_whole);
    assert!(
        faber_whole.contains("from \"@faber/runtime\""),
        "{faber_whole}"
    );
    assert!(
        faber_whole.contains("writePartial"),
        "expected console sink lowering:\n{faber_whole}"
    );

    let norma_io = emit_whole_module_console("norma:console", Some("io"));
    let faber_io = emit_whole_module_console("faber:console", Some("io"));
    let faber_tty = emit_whole_module_console("faber:console", Some("tty"));
    assert_eq!(norma_io, faber_io);
    assert_ne!(faber_io, faber_tty);
    assert!(faber_io.contains("namespace io {"), "{faber_io}");
    assert!(faber_tty.contains("namespace tty {"), "{faber_tty}");

    let norma_selective = emit_selective_console("norma:console", None);
    let faber_selective = emit_selective_console("faber:console", None);
    assert_eq!(norma_selective, faber_selective);
    assert!(
        faber_selective.contains("from \"@faber/runtime\""),
        "{faber_selective}"
    );
    assert!(
        faber_selective.contains("writeLine"),
        "expected selective print lowering:\n{faber_selective}"
    );

    let norma_say = emit_selective_console("norma:console", Some("say"));
    let faber_say = emit_selective_console("faber:console", Some("say"));
    let faber_shout = emit_selective_console("faber:console", Some("shout"));
    assert_eq!(norma_say, faber_say);
    assert_ne!(faber_say, faber_shout);
    assert!(faber_say.contains("say"), "{faber_say}");
    assert!(faber_shout.contains("shout"), "{faber_shout}");

    for module in ["console", "fault", "time", "json"] {
        assert_eq!(
            crate::package::is_inline_runtime_provider(&format!("norma:{module}")),
            crate::package::is_inline_runtime_provider(&format!("faber:{module}")),
            "inline provider mismatch for {module}"
        );
        assert!(crate::package::is_inline_runtime_provider(&format!(
            "faber:{module}"
        )));
    }
}

#[test]
fn nested_and_lookalike_console_providers_stay_distinct() {
    for spec in [
        "norma:console/sub",
        "faber:console/sub",
        "norma:console2",
        "faber:console2",
        "norma:console:extra",
        "my-norma:console",
        "other:console",
        "norma:",
        "faber:",
    ] {
        assert!(
            !crate::package::is_inline_runtime_provider(spec),
            "unexpected inline provider match for `{spec}`"
        );
        let whole = try_emit_whole_module_console(spec, None);
        let err = whole.expect_err(&format!(
            "expected nested/lookalike whole-module `{spec}` not to match console sink"
        ));
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "ts_sink_into_receiver_unsupported_not_yet"),
            "unexpected error for `{spec}`: {err:?}"
        );
        let selective = emit_selective_console(spec, None);
        assert!(
            !selective.contains("from \"@faber/runtime\""),
            "unexpected runtime console inline for selective `{spec}`:\n{selective}"
        );
    }
}
