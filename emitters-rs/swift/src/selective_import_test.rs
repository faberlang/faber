//! Unit tests for selective function imports on the Swift backend.

use crate::{OutputMode, SelectiveBinding, SwiftCodegen};
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirImport, HirImportItem,
    HirItem, HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::TypeTable;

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
fn selective_package_norma_and_aliased_functions_emit_namespace_members() {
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

    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_output_mode(OutputMode::Application, None);
    codegen.set_selective_bindings([
        (
            DefId(10),
            SelectiveBinding::NamespaceMember {
                namespace: "Lib".to_owned(),
                member: "twice".to_owned(),
            },
        ),
        (
            DefId(11),
            SelectiveBinding::NamespaceMember {
                namespace: "Lib".to_owned(),
                member: "twice".to_owned(),
            },
        ),
        (DefId(12), SelectiveBinding::TypeMember),
        (
            DefId(20),
            SelectiveBinding::NamespaceMember {
                namespace: "Norma_text".to_owned(),
                member: "reverse".to_owned(),
            },
        ),
    ]);

    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("selective imports must emit Swift");
    assert!(output.code.contains("Lib.twice(21)"), "{}", output.code);
    assert!(
        output.code.contains("Norma_text.reverse(\"24\")"),
        "{}",
        output.code
    );
    assert!(
        !output.code.contains("double("),
        "aliased member must resolve to provider namespace member:\n{}",
        output.code
    );
}

#[test]
fn unbound_and_target_native_selective_imports_keep_e1741_refusal() {
    let mut interner = Interner::new();
    let lib_path = interner.intern("./lib");
    let twice = interner.intern("twice");
    let swift_target = interner.intern("swift");
    let types = TypeTable::new();

    for target in [None, Some(swift_target)] {
        let hir = HirModule {
            items: vec![HirItem {
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Import(HirImport {
                    path: lib_path,
                    visibility: Visibility::Private,
                    selective: true,
                    target,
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

        let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
        codegen.set_output_mode(OutputMode::Application, None);
        if target.is_some() {
            codegen.set_selective_bindings([(
                DefId(10),
                SelectiveBinding::NamespaceMember {
                    namespace: "Lib".to_owned(),
                    member: "twice".to_owned(),
                },
            )]);
        }
        let err = codegen
            .generate(&hir, &types, &interner)
            .expect_err("unbound or target-native selective import must stay refused");
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "swift_import_unsupported_not_yet"),
            "unexpected error for target={target:?}: {err:?}"
        );
    }
}
