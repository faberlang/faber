use super::*;
use crate::import_params::ImportedNamespaceInfo;
use radix_hir::{HirFunction, HirId, HirItem, HirItemKind, HirStatement};
use radix_types::{Primitive, Type, TypeTable};

#[test]
fn imported_mut_self_marks_only_its_receiver() {
    let mut interner = Interner::new();
    let read = interner.intern("read");
    let inspect = interner.intern("inspect");
    let name = interner.intern("main");
    let mut types = TypeTable::new();
    let reader_ty = types.intern(Type::Struct(DefId(10)));
    let unit = types.primitive(Primitive::Void);
    let span = radix_diagnostics::Span::default();
    let call = |id, receiver, method| HirStatement {
        id: HirId(id),
        span,
        kind: radix_hir::HirStatementKind::Expr(HirExpression {
            id: HirId(id + 1),
            span,
            ty: Some(unit),
            kind: HirExpressionKind::MethodCall(
                Box::new(HirExpression {
                    id: HirId(id + 2),
                    span,
                    ty: Some(reader_ty),
                    kind: HirExpressionKind::Path(DefId(receiver)),
                }),
                method,
                Vec::new(),
                Vec::new(),
                None,
            ),
        }),
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(2),
            annotations: Vec::new(),
            span,
            kind: HirItemKind::Function(Box::new(HirFunction {
                name,
                type_params: Vec::new(),
                params: Vec::new(),
                cli_args: None,
                ret_ty: Some(unit),
                err_ty: None,
                body: Some(radix_hir::HirBlock::simple(
                    vec![call(20, 30, read), call(40, 50, inspect)],
                    None,
                    span,
                )),
                posture: Default::default(),
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
            })),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut info = ImportedNamespaceInfo {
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
    info.mut_self_method_defs.insert((DefId(10), "read".into()));
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_imported_namespace_info(info);
    let (mutable, ..) = collect_mutable_borrowed_locals(&codegen, &hir, &interner);
    assert!(mutable.contains(&DefId(30)));
    assert!(!mutable.contains(&DefId(50)));
}
