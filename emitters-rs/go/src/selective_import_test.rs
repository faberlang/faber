//! Unit tests for selective function imports on the Go backend.

use crate::{GoCodegen, ImportedSelectiveBinding};
use handroll::FxHashMap;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirImport, HirImportItem,
    HirItem, HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{Primitive, TypeTable};

fn call_stmt(hir_id: u32, def_id: DefId, arg: HirLiteral) -> HirStatement {
    HirStatement {
        id: HirId(hir_id),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(hir_id + 1),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(hir_id + 2),
                    kind: HirExpressionKind::Path(def_id),
                    ty: None,
                    span: Span::default(),
                }),
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: HirExpression {
                        id: HirId(hir_id + 3),
                        kind: HirExpressionKind::Literal(arg),
                        ty: None,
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
    }
}

#[test]
fn selective_package_norma_and_aliased_functions_resolve_to_provider_symbols() {
    let mut interner = Interner::new();
    let lib_path = interner.intern("./lib");
    let norma_path = interner.intern("norma:text");
    let twice = interner.intern("twice");
    let double = interner.intern("double");
    let reverse = interner.intern("reverse");
    let box_ty = interner.intern("Box");
    let text_arg = interner.intern("24");

    let types = TypeTable::new();
    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Import(HirImport {
                    path: lib_path,
                    visibility: Visibility::Private,
                    selective: true,
                    target: None,
                    items: vec![
                        HirImportItem {
                            def_id: DefId(10),
                            name: twice,
                            alias: None,
                        },
                        HirImportItem {
                            def_id: DefId(11),
                            name: twice,
                            alias: Some(double),
                        },
                        HirImportItem {
                            def_id: DefId(12),
                            name: box_ty,
                            alias: None,
                        },
                    ],
                }),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Import(HirImport {
                    path: norma_path,
                    visibility: Visibility::Private,
                    selective: true,
                    target: None,
                    items: vec![HirImportItem {
                        def_id: DefId(20),
                        name: reverse,
                        alias: None,
                    }],
                }),
                annotations: Vec::new(),
                span: Span::default(),
            },
        ],
        entry: Some(HirBlock::simple(
            vec![
                call_stmt(100, DefId(10), HirLiteral::Int(21)),
                call_stmt(110, DefId(11), HirLiteral::Int(21)),
                call_stmt(120, DefId(20), HirLiteral::String(text_arg)),
            ],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.set_imported_selective_bindings(FxHashMap::from_iter([
        (
            DefId(10),
            ImportedSelectiveBinding::Function {
                symbol: "twice".to_owned(),
                sig: None,
            },
        ),
        (
            DefId(11),
            ImportedSelectiveBinding::Function {
                symbol: "twice".to_owned(),
                sig: None,
            },
        ),
        (DefId(12), ImportedSelectiveBinding::TypeMember),
        (
            DefId(20),
            ImportedSelectiveBinding::Function {
                symbol: "norma_text__reverse".to_owned(),
                sig: None,
            },
        ),
    ]));

    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("selective function bindings must emit Go");
    assert!(output.code.contains("twice(21)"), "{}", output.code);
    assert!(
        output.code.contains("norma_text__reverse(\"24\")"),
        "{}",
        output.code
    );
    assert!(
        !output.code.contains("var twice") && !output.code.contains("var double"),
        "provider functions must not emit duplicate bindings:\n{}",
        output.code
    );
    assert!(
        !output.code.contains("double("),
        "aliased function must call canonical provider symbol:\n{}",
        output.code
    );
}

#[test]
fn unbound_selective_member_keeps_e1741_refusal() {
    let mut interner = Interner::new();
    let lib_path = interner.intern("./lib");
    let twice = interner.intern("twice");
    let types = TypeTable::new();
    let _int = types.primitive(Primitive::Int);
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: lib_path,
                visibility: Visibility::Private,
                selective: true,
                target: None,
                items: vec![HirImportItem {
                    def_id: DefId(10),
                    name: twice,
                    alias: None,
                }],
            }),
            annotations: Vec::new(),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = GoCodegen::new(&hir, &types, &interner);
    let err = codegen
        .generate(&hir, &types, &interner)
        .expect_err("unbound selective member must stay refused");
    assert!(
        err.args.iter().any(
            |arg| arg.name == "issue" && arg.value == "go_selective_import_unsupported_not_yet"
        ),
        "unexpected error: {err:?}"
    );
}
