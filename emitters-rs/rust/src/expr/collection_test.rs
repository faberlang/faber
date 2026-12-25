use super::*;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{AppliedArg, Primitive, TypeTable};

#[test]
fn imported_generic_string_field_uses_instantiated_type() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let parameter = interner.intern("T");
    let field_name = interner.intern("value");
    let struct_def = DefId(901);
    let string_ty = types.primitive(Primitive::String);
    let parameter_ty = types.intern(Type::Param(parameter));
    let struct_base = types.intern(Type::Struct(struct_def));
    let applied_ty = types.intern(Type::Applied(
        struct_base,
        vec![AppliedArg::Type(string_ty)],
    ));
    let literal_symbol = interner.intern("text");
    let literal = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::String(literal_symbol)),
        ty: Some(string_ty),
        span: Span::default(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_imported_namespace_info(crate::import_params::ImportedNamespaceInfo {
        specialized_nominals: Default::default(),
        word_policy_params: Default::default(),
        modules: handroll::FxHashMap::default(),
        function_params: handroll::FxHashMap::default(),
        function_effects: handroll::FxHashMap::default(),
        exports: handroll::FxHashMap::default(),
        type_paths: handroll::FxHashMap::default(),
        canonical_members: handroll::FxHashMap::default(),
        struct_fields: [(
            struct_def,
            vec![crate::import_params::ImportedStructFieldInfo {
                name: field_name,
                ty: parameter_ty,
                optional: false,
                type_params: vec![parameter],
                init: None,
            }],
        )]
        .into_iter()
        .collect(),
        struct_field_defaults: handroll::FxHashMap::default(),
        imported_nominals: handroll::FxHashMap::default(),
        struct_methods: handroll::FxHashMap::default(),
        failable_method_defs: handroll::FxHashSet::default(),
        async_method_defs: handroll::FxHashSet::default(),
        mut_self_method_defs: handroll::FxHashSet::default(),
        method_return_types: handroll::FxHashMap::default(),
        method_err_types: handroll::FxHashMap::default(),
        method_params: handroll::FxHashMap::default(),
        interface_methods: handroll::FxHashMap::default(),
        enum_variants: handroll::FxHashMap::default(),
    });

    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        super::super::ExprEmitPolicy::new(false, false, false),
    );
    assert!(
        write_struct_value_expr(
            &mut emitter,
            struct_def,
            field_name,
            &literal,
            Some(applied_ty),
        )
        .is_ok(),
        "imported generic field value emits"
    );
    let code = writer.finish();
    assert_eq!(code, "\"text\".to_string()");
}

#[test]
fn imported_text_constant_is_owned_in_struct_field() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let field = interner.intern("kind");
    let member = interner.intern("UNIT_KIND_MODULE");
    let literal = interner.intern("module");
    let namespace = DefId(900);
    let owner = DefId(901);
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_imported_namespace_info(crate::import_params::ImportedNamespaceInfo {
        specialized_nominals: Default::default(),
        word_policy_params: Default::default(),
        modules: [(namespace, vec!["test_plan".to_owned()])]
            .into_iter()
            .collect(),
        function_params: Default::default(),
        function_effects: Default::default(),
        exports: Default::default(),
        type_paths: Default::default(),
        canonical_members: Default::default(),
        struct_fields: [(
            owner,
            vec![crate::import_params::ImportedStructFieldInfo {
                name: field,
                ty: text,
                optional: false,
                type_params: Vec::new(),
                init: None,
            }],
        )]
        .into_iter()
        .collect(),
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
    });
    let value = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(namespace),
                ty: None,
                span: Span::default(),
            }),
            member,
        ),
        ty: Some(text),
        span: Span::default(),
    };
    let literal_value = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Literal(HirLiteral::String(literal)),
        ty: Some(text),
        span: Span::default(),
    };
    for in_const_item in [false, true] {
        for (source, expected) in [
            (&value, "crate::test_plan::UNIT_KIND_MODULE.to_string()"),
            (&literal_value, "\"module\".to_string()"),
        ] {
            let mut writer = CodeWriter::new();
            let policy = super::super::ExprEmitPolicy::new(false, false, false)
                .with_const_item(in_const_item);
            let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
            write_struct_value_expr(&mut emitter, owner, field, source, None)
                .expect("text field emits");
            assert_eq!(writer.finish(), expected, "in_const_item={in_const_item}");
        }
    }
}
