use super::*;
use radix_hir::{
    HirBlock, HirCallArg, HirFunction, HirImport, HirImportItem, HirItem, HirParam, LibraryRegistry,
};
use radix_lexer::Interner;
use radix_types::Primitive;

#[test]
fn namespace_forwarding_package_emission_and_owned_uses() {
    let mut names = Interner::new();
    let mut types = TypeTable::new();
    let tree = types.intern(Type::Struct(DefId(50)));
    let integer = types.primitive(Primitive::Int);
    let span = radix_diagnostics::Span::default();
    let path = |id, def, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(def)),
        ty,
        span,
    };
    let arg = |expr| HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span,
    };
    let call = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::MethodCall(
            Box::new(path(11, 2, None)),
            names.intern("arity"),
            vec![],
            vec![arg(path(12, 3, Some(tree)))],
            None,
        ),
        ty: Some(integer),
        span,
    };
    let func = HirFunction {
        name: names.intern("helper"),
        type_params: vec![],
        params: vec![HirParam {
            def_id: DefId(3),
            name: names.intern("tree"),
            ty: tree,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        cli_args: None,
        ret_ty: Some(integer),
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(13),
                kind: HirStatementKind::Return(Some(call)),
                span,
            }],
            None,
            span,
        )),
        posture: radix_syntax::CallablePosture::SyncFinite,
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
    };
    let mut hir = HirModule {
        items: vec![
            HirItem {
                annotations: vec![],
                id: HirId(1),
                def_id: DefId(2),
                kind: HirItemKind::Import(HirImport {
                    path: names.intern("./wire"),
                    visibility: radix_syntax::Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: DefId(2),
                        name: names.intern("wire"),
                        alias: None,
                    }],
                    selective: false,
                    target: None,
                }),
                span,
            },
            HirItem {
                annotations: vec![],
                id: HirId(2),
                def_id: DefId(4),
                kind: HirItemKind::Function(Box::new(func)),
                span,
            },
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &names, &types);
    for bootstrap in [false, true] {
        assert!(
            infer_package_borrowed_params(&codegen, &hir, &types, bootstrap)
                .borrowed
                .contains(&(DefId(3), tree))
        );
    }
    let plan = codegen.infer_package_borrow_plan(&types);
    let mut info = crate::ImportedNamespaceInfo {
        specialized_nominals: Default::default(),
        modules: Default::default(),
        function_params: Default::default(),
        word_policy_params: Default::default(),
        function_effects: Default::default(),
        exports: Default::default(),
        type_paths: Default::default(),
        canonical_members: Default::default(),
        struct_fields: Default::default(),
        struct_field_defaults: Default::default(),
        imported_nominals: Default::default(),
        struct_methods: Default::default(),
        failable_method_defs: Default::default(),
        async_method_defs: Default::default(),
        mut_self_method_defs: Default::default(),
        method_return_types: Default::default(),
        method_err_types: Default::default(),
        method_params: Default::default(),
        interface_methods: Default::default(),
        enum_variants: Default::default(),
    };
    info.modules.insert(DefId(2), vec!["wire".into()]);
    info.exports
        .insert(DefId(2), ["arity".to_owned()].into_iter().collect());
    info.type_paths.insert(DefId(50), "sexp::Tree".into());
    info.function_params.insert(
        (DefId(2), "arity".into()),
        vec![crate::module::FunctionParamInfo {
            def_id: DefId(60),
            ty: tree,
            mode: radix_hir::HirParamMode::Owned,
            inferred_borrow: Some(true),
            optional: false,
            default: None,
            default_literal: None,
            default_uncarried: false,
            generics: Default::default(),
        }],
    );
    let libraries = LibraryRegistry::default();
    let output = crate::generate_with_library_registry_test_selection_and_imports(
        crate::ModuleGenerationRequest {
            hir: &hir,
            types: &types,
            interner: &names,
            libraries: &libraries,
            test_selection: None,
            host_worker_count: None,
            function_facts: None,
            returned_borrow_origins: None,
            shape_obligations: None,
            tensor_edge_policies: None,
            tensor_edge_policy_provider_impls_to_emit: None,
            tensor_edge_policy_callback_identities: &[],
            module_mode: true,
            package_borrow_plan: Some(&plan),
            cli_program: None,
            imported_function_params: None,
            imported_namespace_info: Some(info),
            gpu_builtins: &[],
            field_name_policy: crate::RustFieldNamePolicy::Preserve,
            static_route_table: None,
            display_tokens: None,
            console_sinks: Default::default(),
        },
    )
    .unwrap()
    .code;
    assert!(output.contains("&sexp::Tree"), "{output}");
    assert!(!output.contains("(*p_tree).clone()"), "{output}");
    assert!(output.contains("wire::arity(&(*p_tree))"), "{output}");
    for kind in [
        HirStatementKind::Return(Some(path(20, 3, Some(tree)))),
        HirStatementKind::Expr(HirExpression {
            id: HirId(25),
            kind: HirExpressionKind::Closure(vec![], None, None, Box::new(path(26, 3, Some(tree)))),
            ty: None,
            span,
        }),
        HirStatementKind::Expr(HirExpression {
            id: HirId(21),
            kind: HirExpressionKind::Assign(
                Box::new(path(22, 3, Some(tree))),
                Box::new(path(23, 3, Some(tree))),
            ),
            ty: None,
            span,
        }),
    ] {
        let HirItemKind::Function(func) = &mut hir.items[1].kind else {
            unreachable!()
        };
        func.body = Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(24),
                kind,
                span,
            }],
            None,
            span,
        ));
        let codegen = RustCodegen::new_with_types(&hir, &names, &types);
        assert!(
            !infer_package_borrowed_params(&codegen, &hir, &types, false)
                .borrowed
                .contains(&(DefId(3), tree))
        );
    }
}
