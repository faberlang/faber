use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirFunction, HirId, HirImport, HirImportItem, HirItem, HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::FuncSig;

struct Lookup {
    path: Symbol,
    name: Symbol,
    variant: Symbol,
}
impl NamespaceImportLookup for Lookup {
    fn imported_file_structs_for_namespace(
        &self,
        _: Symbol,
    ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
        vec![]
    }
    fn imported_file_type_exports(&self, ns: Symbol) -> Vec<ImportedTypeExport> {
        if ns == self.path {
            vec![ImportedTypeExport {
                member: self.name,
                def_id: DefId(42),
            }]
        } else {
            vec![]
        }
    }
    fn imported_file_enum_variants(&self, ns: Symbol) -> Vec<ImportedEnumVariantExport> {
        if ns == self.path {
            vec![ImportedEnumVariantExport {
                enum_def: DefId(42),
                variant_def: DefId(43),
                name: self.variant,
                fields: vec![],
                commune_fields: vec![],
            }]
        } else {
            vec![]
        }
    }
    fn namespace_has_file_interface(&self, ns: Symbol) -> bool {
        ns == self.path
    }
    fn namespace_file_export_names(&self, _: Symbol) -> Vec<Symbol> {
        vec![self.name]
    }
    fn namespace_file_function_exports(&self, _: Symbol) -> Vec<(Symbol, FuncSig)> {
        vec![]
    }
}

#[test]
fn selective_provider_enum_variant_resolves_during_emission() {
    let mut names = Interner::new();
    let path = names.intern("norma:isa/ir");
    let name = names.intern("Instruction");
    let variant = names.intern("Return");
    let function = names.intern("lower");
    let span = radix_diagnostics::Span::default();
    let types = TypeTable::new();
    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: DefId(1),
                annotations: vec![],
                span,
                kind: HirItemKind::Import(HirImport {
                    path,
                    visibility: radix_syntax::Visibility::Private,
                    selective: true,
                    target: None,
                    items: vec![HirImportItem {
                        def_id: DefId(2),
                        name,
                        alias: None,
                    }],
                }),
            },
            HirItem {
                id: HirId(3),
                def_id: DefId(3),
                annotations: vec![],
                span,
                kind: HirItemKind::Function(Box::new(HirFunction {
                    name: function,
                    type_params: vec![],
                    params: vec![],
                    cli_args: None,
                    ret_ty: None,
                    err_ty: None,
                    body: Some(HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(4),
                            span,
                            kind: HirStatementKind::Expr(HirExpression {
                                id: HirId(5),
                                span,
                                ty: None,
                                kind: HirExpressionKind::Path(DefId(43)),
                            }),
                        }],
                        None,
                        span,
                    )),
                    posture: Default::default(),
                    is_async: false,
                    is_generator: false,
                    is_kernel: false,
                    is_arena: false,
                    test: None,
                    field_walk_template: false,
                    field_walk_instance: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                })),
            },
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let info = build_file_import_namespaces(
        &hir,
        &names,
        &Lookup {
            path,
            name,
            variant,
        },
    );
    assert!(info.modules.is_empty());
    let mut codegen = RustCodegen::new(&hir, &names);
    codegen.set_imported_namespace_info(info);
    let output = codegen
        .generate(&hir, &types, &names)
        .expect("imported variant must resolve");
    assert!(output.code.contains("Return"), "{}", output.code);
    assert!(codegen.take_deferred_errors().is_empty());
}
