//! Equivalence regressions: `norma:console` and `faber:console` lower identically in Go.

use std::collections::BTreeMap;

use crate::loaded_adapter::{EmitOptions, emit_loaded_unit};
use radix_hir::{
    DefId, FailableFacts, HirBlock, HirCallArg, HirDeprecationTable, HirExpression,
    HirExpressionKind, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral,
    HirModule, HirPresentation, HirStatement, HirStatementKind, LibraryRegistry,
    TensorEdgePolicyTable, shape_obligations::ShapeObligationTable,
};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, FileExportSnapshot, FileInterfaceSnapshot, FunctionFactTableWire,
    FunctionProvenanceTableWire, InterfaceLibraryIdentityWire, KernelEligibilityWire,
    KernelRequirementsWire, ResolverSnapshot, SourceIdentity,
};
use radix_hir_fhir::loaded::{
    LoadedProvider, LoadedProviderEntry, LoadedUnit, ProviderMetadata, UnitMetadata,
};
use radix_lexer::{Interner, Span};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_syntax::Visibility;
use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, TypeTable};

fn empty_resolver() -> ResolverSnapshot {
    ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    }
}

fn empty_provider() -> LoadedProviderEntry {
    LoadedProviderEntry::Unit(Box::new(LoadedProvider {
        artifact: ProviderMetadata {
            conversation_constructor: None,
            hir: HirModule {
                items: Vec::new(),
                entry: None,
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            },
            resolver: empty_resolver(),
        },
        types: TypeTable::new(),
        interner: Interner::new(),
        tensor_edge_policies: TensorEdgePolicyTable::default(),
        shape_obligations: ShapeObligationTable::default(),
        radix_lanes: Vec::new(),
        kernel_eligibility: KernelEligibilityWire::default(),
        nested: BTreeMap::new(),
        local_constant_facts: Vec::new(),
    }))
}

fn build_console_unit(import_path: &str, selective: bool, alias: Option<&str>) -> LoadedUnit {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let void_ty = types.primitive(Primitive::Void);

    let path_sym = interner.intern(import_path);
    let console_sym = interner.intern("console");
    let alias_sym = alias.map(|name| interner.intern(name));
    let out_sym = interner.intern("out");
    let print_sym = interner.intern("print");
    let msg_sym = interner.intern("salve\n");
    let line_sym = interner.intern("salve");

    let console_def = DefId(10);
    let print_def = DefId(20);

    let print_sig = FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: str_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: void_ty,
        err: Some(str_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let iface = FileInterfaceSnapshot {
        eligibility_contracts: Vec::new(),
        device_contracts: Vec::new(),
        exports: vec![(print_sym, FileExportSnapshot::Function(print_sig))],
        unavailable: Vec::new(),
        const_values: Vec::new(),
        const_members: vec![out_sym],
        canonical_exports: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        field_walk_templates: Vec::new(),
        air_callables: Vec::new(),
        identity: Some(InterfaceLibraryIdentityWire {
            provider: "norma".to_owned(),
            package: None,
            module_path: vec!["console".to_owned()],
        }),
        shader_contract_roles: Vec::new(),
        module_deprecation: None,
        deprecated: Vec::new(),
        deprecated_members: Vec::new(),
    };

    let (import_item, statements, mut resolver) = if selective {
        let import_item = HirItem {
            id: HirId(1),
            def_id: DefId(1),
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path: path_sym,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: print_def,
                    name: print_sym,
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
                            kind: HirExpressionKind::Literal(HirLiteral::String(line_sym)),
                            ty: Some(str_ty),
                            span: Span::default(),
                        },
                        span: Span::default(),
                    }],
                    None,
                ),
                ty: Some(void_ty),
                span: Span::default(),
            }),
            span: Span::default(),
        };
        let mut resolver = empty_resolver();
        resolver.file_interfaces.push((path_sym, iface));
        (import_item, vec![call], resolver)
    } else {
        let import_item = HirItem {
            id: HirId(1),
            def_id: console_def,
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path: path_sym,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: console_def,
                    name: console_sym,
                    alias: alias_sym,
                }],
                selective: false,
                target: None,
            }),
            span: Span::default(),
        };
        let sink_stmt = HirStatement {
            id: HirId(2),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::SinkInto {
                    sink: Box::new(HirExpression {
                        id: HirId(4),
                        kind: HirExpressionKind::Field(
                            Box::new(HirExpression {
                                id: HirId(5),
                                kind: HirExpressionKind::Path(console_def),
                                ty: None,
                                span: Span::default(),
                            }),
                            out_sym,
                        ),
                        ty: None,
                        span: Span::default(),
                    }),
                    item: Box::new(HirExpression {
                        id: HirId(6),
                        kind: HirExpressionKind::Literal(HirLiteral::String(msg_sym)),
                        ty: Some(str_ty),
                        span: Span::default(),
                    }),
                },
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        };
        let print_stmt = HirStatement {
            id: HirId(7),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::MethodCall(
                    Box::new(HirExpression {
                        id: HirId(9),
                        kind: HirExpressionKind::Path(console_def),
                        ty: None,
                        span: Span::default(),
                    }),
                    print_sym,
                    Vec::new(),
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: None,
                        expr: HirExpression {
                            id: HirId(10),
                            kind: HirExpressionKind::Literal(HirLiteral::String(line_sym)),
                            ty: Some(str_ty),
                            span: Span::default(),
                        },
                        span: Span::default(),
                    }],
                    None,
                ),
                ty: Some(void_ty),
                span: Span::default(),
            }),
            span: Span::default(),
        };
        let mut resolver = empty_resolver();
        resolver.module_bindings.push((console_def, console_sym));
        resolver.file_interfaces.push((console_sym, iface));
        (import_item, vec![sink_stmt, print_stmt], resolver)
    };

    let mut provider_units = BTreeMap::new();
    provider_units.insert(import_path.to_owned(), empty_provider());
    let _ = &mut resolver;

    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: radix_hir_fhir::SCHEMA_VERSION,
            shape_hash: 0,
            source_identity: SourceIdentity {
                content_hash: String::new(),
                relative_path: "main.fab".to_owned(),
            },
            hir: HirModule {
                items: vec![import_item],
                entry: Some(HirBlock::simple(statements, None, Span::default())),
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            },
            presentation: HirPresentation::empty(),
            local_constant_facts: Vec::new(),
            cli_program: None,
            radix_lanes: Vec::new(),
            resolver,
            libraries: LibraryRegistry::default(),
            function_facts: FunctionFactTableWire {
                entries: Vec::new(),
                entry: None,
            },
            callable_discipline: Vec::new(),
            resolved_uses: Vec::new(),
            analysis_stamp: 0,
            gpu_builtins: Vec::new(),
            capability_provenance: FunctionProvenanceTableWire::default(),
            kernel_requirements: KernelRequirementsWire::default(),
            kernel_eligibility: KernelEligibilityWire::default(),
            display_tokens: DisplayTokensWire {
                true_: "true".to_owned(),
                false_: "false".to_owned(),
                none: "none".to_owned(),
                tuple: "tuple".to_owned(),
            },
            conversation_constructor: None,
            discard_binding_exprs: Vec::new(),
            deprecations: HirDeprecationTable::default(),
        },
        types,
        interner,
        tensor_edge_policies: TensorEdgePolicyTable::default(),
        shape_obligations: ShapeObligationTable::default(),
        provider_units,
        failable_facts: FailableFacts::default(),
        cli_program: None,
        display_tokens: DisplayTokens::latin(),
    }
}

#[test]
fn norma_and_faber_console_imports_lower_identically() {
    let norma_whole = emit_loaded_unit(
        &build_console_unit("norma:console", false, None),
        &EmitOptions::default(),
    )
    .expect("whole-module norma:console emits Go")
    .code;
    let faber_whole = emit_loaded_unit(
        &build_console_unit("faber:console", false, None),
        &EmitOptions::default(),
    )
    .expect("whole-module faber:console emits Go")
    .code;
    assert_eq!(norma_whole, faber_whole);
    assert!(
        faber_whole.contains("fmt.Print(\"salve\\n\")"),
        "{faber_whole}"
    );
    assert!(faber_whole.contains("fmt.Println(msg)"), "{faber_whole}");

    let norma_selective = emit_loaded_unit(
        &build_console_unit("norma:console", true, None),
        &EmitOptions::default(),
    )
    .expect("selective norma:console emits Go")
    .code;
    let faber_selective = emit_loaded_unit(
        &build_console_unit("faber:console", true, None),
        &EmitOptions::default(),
    )
    .expect("selective faber:console emits Go")
    .code;
    assert_eq!(norma_selective, faber_selective);
    assert!(
        faber_selective.contains("fmt.Println(msg)"),
        "{faber_selective}"
    );

    let norma_say = emit_loaded_unit(
        &build_console_unit("norma:console", true, Some("say")),
        &EmitOptions::default(),
    )
    .expect("aliased selective norma:console emits Go")
    .code;
    let faber_say = emit_loaded_unit(
        &build_console_unit("faber:console", true, Some("say")),
        &EmitOptions::default(),
    )
    .expect("aliased selective faber:console emits Go")
    .code;
    let faber_shout = emit_loaded_unit(
        &build_console_unit("faber:console", true, Some("shout")),
        &EmitOptions::default(),
    )
    .expect("distinct aliased selective faber:console emits Go")
    .code;
    assert_eq!(norma_say, faber_say);
    assert_ne!(faber_say, faber_shout);
    assert!(faber_say.contains("func say("), "{faber_say}");
    assert!(faber_shout.contains("func shout("), "{faber_shout}");
}

#[test]
fn nested_and_lookalike_console_providers_are_rejected() {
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
            emit_loaded_unit(
                &build_console_unit(spec, false, None),
                &EmitOptions::default(),
            )
            .is_err(),
            "expected whole-module `{spec}` to be rejected in Go"
        );
        assert!(
            emit_loaded_unit(
                &build_console_unit(spec, true, None),
                &EmitOptions::default(),
            )
            .is_err(),
            "expected selective `{spec}` to be rejected in Go"
        );
    }
}
