use crate::TsCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirEnum, HirExpression, HirExpressionKind, HirId, HirImport,
    HirImportItem, HirInterface, HirItem, HirItemKind, HirLiteral, HirLocal, HirMatchArm,
    HirModule, HirPattern, HirStatement, HirStatementKind, HirTypeAlias, HirVariant,
    HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn variant(
    interner: &mut Interner,
    def_id: u32,
    name: &str,
    fields: &[(&str, TypeId)],
) -> HirVariant {
    HirVariant {
        def_id: DefId(def_id),
        name: interner.intern(name),
        fields: fields
            .iter()
            .map(|(field_name, ty)| HirVariantField {
                name: interner.intern(field_name),
                ty: *ty,
                span: span(),
            })
            .collect(),
        span: span(),
    }
}

fn enum_decl(
    interner: &mut Interner,
    def_id: u32,
    name: &str,
    variants: Vec<HirVariant>,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(def_id),
        def_id: DefId(def_id),
        kind: HirItemKind::Enum(HirEnum {
            name: interner.intern(name),
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants,
        }),
        span: span(),
    }
}

fn alias_decl(interner: &mut Interner, def_id: u32, name: &str, ty: TypeId) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(def_id),
        def_id: DefId(def_id),
        kind: HirItemKind::TypeAlias(HirTypeAlias {
            name: interner.intern(name),
            type_params: Vec::new(),
            ty,
        }),
        span: span(),
    }
}

fn interface_decl(interner: &mut Interner, def_id: u32, name: &str) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(def_id),
        def_id: DefId(def_id),
        kind: HirItemKind::Interface(HirInterface {
            name: interner.intern(name),
            type_params: Vec::new(),
            sizes: Vec::new(),
            methods: Vec::new(),
        }),
        span: span(),
    }
}

fn local_stmt(
    id: u32,
    def_id: DefId,
    name: radix_lexer::Symbol,
    ty: Option<TypeId>,
    init: Option<HirExpression>,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty,
            init,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    }
}

fn build_traits_module(interner: &mut Interner, types: &TypeTable) -> HirModule {
    let string_ty = types.primitive(Primitive::String);
    let action_variants = vec![
        variant(interner, 2, "Set", &[]),
        variant(interner, 3, "Reset", &[]),
    ];
    let action = enum_decl(interner, 1, "Action", action_variants);
    let string_op_variants = vec![
        variant(interner, 5, "Set", &[("value", string_ty)]),
        variant(interner, 6, "Reset", &[]),
    ];
    let string_op = enum_decl(interner, 4, "StringOp", string_op_variants);
    let unique_variants = vec![variant(interner, 8, "OnlyHere", &[])];
    let unique = enum_decl(interner, 7, "Unique", unique_variants);
    let alias = alias_decl(interner, 9, "MyAlias", string_ty);
    let iface = interface_decl(interner, 10, "Showable");

    HirModule {
        items: vec![action, string_op, unique, alias, iface],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn same_module_colliding_enum_variants_emit_qualified_namespaces_without_duplicate_exports() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let hir = build_traits_module(&mut interner, &types);
    let ns = interner.intern("traits");
    let code = TsCodegen::new_module(&hir, &types, &interner, ns)
        .generate(&hir, &types, &interner)
        .expect("traits module emits")
        .code;

    assert!(
        code.contains("const Action = { Set, Reset };"),
        "Action namespace must map its variants: {code}"
    );
    assert!(
        code.contains("const StringOp = { Set: Set_2, Reset: Reset_2 };"),
        "StringOp namespace must map disambiguated local bindings: {code}"
    );
    assert!(
        code.contains("const Unique = { OnlyHere };"),
        "Unique namespace must map its variant: {code}"
    );
    assert!(
        code.contains("export { Action, StringOp, Unique, OnlyHere };"),
        "value exports must omit colliding bare variants and type-only items: {code}"
    );
    assert!(
        code.contains("export type { MyAlias, Showable };"),
        "type-only items must use `export type`: {code}"
    );
    assert!(
        code.contains("export const traits = { Action, StringOp, Unique, OnlyHere };"),
        "namespace aggregate must contain value exports without duplicate keys: {code}"
    );
    assert!(
        !code.contains("Set_2 as Set") && !code.contains("Reset_2 as Reset"),
        "colliding bare variant aliases must not be exported: {code}"
    );
}

#[test]
fn type_only_module_emits_export_type_and_empty_namespace() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);
    let hir = HirModule {
        items: vec![
            alias_decl(&mut interner, 1, "MyAlias", string_ty),
            interface_decl(&mut interner, 2, "Showable"),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let ns = interner.intern("types_only");
    let code = TsCodegen::new_module(&hir, &types, &interner, ns)
        .generate(&hir, &types, &interner)
        .expect("type-only module emits")
        .code;

    assert!(
        code.contains("export type { MyAlias, Showable };"),
        "type-only module must emit export type: {code}"
    );
    assert!(
        !code.contains("export { MyAlias") && !code.contains("export { Showable"),
        "type-only items must never appear in value export: {code}"
    );
    assert!(
        code.contains("export const types_only = {};"),
        "type-only module namespace aggregate must be empty: {code}"
    );
}

#[test]
fn enum_variant_sharing_enum_name_is_disambiguated_in_module_mode() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let variants = vec![
        variant(&mut interner, 2, "Action", &[]),
        variant(&mut interner, 3, "Reset", &[]),
    ];
    let action = enum_decl(&mut interner, 1, "Action", variants);
    let hir = HirModule {
        items: vec![action],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let ns = interner.intern("mod_a");
    let code = TsCodegen::new_module(&hir, &types, &interner, ns)
        .generate(&hir, &types, &interner)
        .expect("enum sharing name with variant emits")
        .code;

    assert!(
        code.contains("const Action_2: Action = "),
        "variant sharing enum name must be disambiguated: {code}"
    );
    assert!(
        code.contains("const Action = { Action: Action_2, Reset };"),
        "enum namespace must preserve source property key: {code}"
    );
    assert!(
        code.contains("export { Action, Reset };"),
        "variant colliding with enum name must not be exported as duplicate bare name: {code}"
    );
}

#[test]
fn cross_module_variant_construction_and_matching_qualify_through_enum_namespace() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);
    let void_ty = types.primitive(Primitive::Void);

    let traits_ns = interner.intern("traits");
    let action_name = interner.intern("Action");
    let string_op_name = interner.intern("StringOp");
    let set_name = interner.intern("Set");
    let reset_name = interner.intern("Reset");
    let value_field = interner.intern("value");

    let traits_def = DefId(100);
    let action_def = DefId(101);
    let action_set_def = DefId(102);
    let action_reset_def = DefId(103);
    let string_op_def = DefId(104);
    let string_op_set_def = DefId(105);
    let string_op_reset_def = DefId(106);

    let action_ty = types.intern(Type::Enum(action_def));
    let string_op_ty = types.intern(Type::Enum(string_op_def));

    let import_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Import(HirImport {
            path: interner.intern("./traits"),
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: traits_def,
                name: traits_ns,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };

    let local_a_def = DefId(201);
    let local_b_def = DefId(202);
    let pat_v_def = DefId(203);

    let a_name = interner.intern("a");
    let stmt_a = local_stmt(
        10,
        local_a_def,
        a_name,
        Some(action_ty),
        Some(HirExpression {
            id: HirId(11),
            kind: HirExpressionKind::Path(action_set_def),
            ty: Some(action_ty),
            span: span(),
        }),
    );
    let b_name = interner.intern("b");
    let x_lit = interner.intern("x");
    let stmt_b = local_stmt(
        12,
        local_b_def,
        b_name,
        Some(string_op_ty),
        Some(HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(14),
                    kind: HirExpressionKind::Path(string_op_set_def),
                    ty: None,
                    span: span(),
                }),
                Vec::new(),
                vec![HirCallArg {
                    name: Some(value_field),
                    marker: None,
                    spread: false,
                    span: span(),
                    expr: HirExpression {
                        id: HirId(15),
                        kind: HirExpressionKind::Literal(HirLiteral::String(x_lit)),
                        ty: Some(string_ty),
                        span: span(),
                    },
                }],
                None,
            ),
            ty: Some(string_op_ty),
            span: span(),
        }),
    );

    let pat_v_name = interner.intern("v");
    let reset_lit = interner.intern("reset");
    let match_b = HirStatement {
        id: HirId(20),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(21),
            kind: HirExpressionKind::Match {
                scrutinees: vec![HirExpression {
                    id: HirId(22),
                    kind: HirExpressionKind::Path(local_b_def),
                    ty: Some(string_op_ty),
                    span: span(),
                }],
                arms: vec![
                    HirMatchArm {
                        patterns: vec![HirPattern::Variant(
                            string_op_set_def,
                            vec![HirPattern::Binding(pat_v_def, pat_v_name)],
                        )],
                        body: HirExpression {
                            id: HirId(23),
                            kind: HirExpressionKind::Block(HirBlock::simple(
                                Vec::new(),
                                Some(Box::new(HirExpression {
                                    id: HirId(24),
                                    kind: HirExpressionKind::Path(pat_v_def),
                                    ty: Some(string_ty),
                                    span: span(),
                                })),
                                span(),
                            )),
                            ty: Some(string_ty),
                            span: span(),
                        },
                        span: span(),
                    },
                    HirMatchArm {
                        patterns: vec![HirPattern::Variant(string_op_reset_def, Vec::new())],
                        body: HirExpression {
                            id: HirId(25),
                            kind: HirExpressionKind::Literal(HirLiteral::String(reset_lit)),
                            ty: Some(string_ty),
                            span: span(),
                        },
                        span: span(),
                    },
                ],
                exhaustive: true,
            },
            ty: Some(void_ty),
            span: span(),
        }),
        span: span(),
    };

    let consumer_hir = HirModule {
        items: vec![import_item],
        entry: Some(HirBlock::simple(
            vec![stmt_a, stmt_b, match_b],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut codegen = TsCodegen::new(&consumer_hir, &types, &interner);
    codegen.register_external_def(action_def, action_name, traits_ns);
    codegen.register_external_variant(
        action_def,
        None,
        action_set_def,
        set_name,
        Vec::new(),
        Some(traits_ns),
    );
    codegen.register_external_variant(
        action_def,
        None,
        action_reset_def,
        reset_name,
        Vec::new(),
        Some(traits_ns),
    );
    codegen.register_external_def(string_op_def, string_op_name, traits_ns);
    codegen.register_external_variant(
        string_op_def,
        None,
        string_op_set_def,
        set_name,
        vec![value_field],
        Some(traits_ns),
    );
    codegen.register_external_variant(
        string_op_def,
        None,
        string_op_reset_def,
        reset_name,
        Vec::new(),
        Some(traits_ns),
    );

    let code = codegen
        .generate(&consumer_hir, &types, &interner)
        .expect("consumer emits")
        .code;

    assert!(
        code.contains("import * as traits from \"./traits.js\";"),
        "expected namespace import: {code}"
    );
    assert!(
        code.contains("const l_a: traits.Action = traits.Action.Set;"),
        "unit variant construction must qualify through traits.Action: {code}"
    );
    assert!(
        code.contains("const l_b: traits.StringOp = traits.StringOp.Set(\"x\");"),
        "payload variant construction must qualify through traits.StringOp: {code}"
    );
    assert!(
        !code.contains("traits.Set(") && !code.contains("traits.Set;"),
        "must not emit unqualified traits.Set: {code}"
    );
    assert!(
        code.contains(".tag === \"Set\""),
        "match arm must test variant tag: {code}"
    );
}

#[test]
fn selective_import_marks_type_only_items_and_qualifies_enum_variants() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);

    let unique_def = DefId(10);
    let unique_only_here_def = DefId(11);
    let alias_def = DefId(12);
    let unique_name = interner.intern("Unique");
    let only_here_name = interner.intern("OnlyHere");
    let alias_name = interner.intern("MyAlias");
    let unique_ty = types.intern(Type::Enum(unique_def));

    let import_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Import(HirImport {
            path: interner.intern("./traits"),
            visibility: Visibility::Private,
            items: vec![
                HirImportItem {
                    def_id: unique_def,
                    name: unique_name,
                    alias: None,
                },
                HirImportItem {
                    def_id: alias_def,
                    name: alias_name,
                    alias: None,
                },
            ],
            selective: true,
            target: None,
        }),
        span: span(),
    };

    let u_name = interner.intern("u");
    let stmt_u = local_stmt(
        10,
        DefId(20),
        u_name,
        Some(unique_ty),
        Some(HirExpression {
            id: HirId(11),
            kind: HirExpressionKind::Path(unique_only_here_def),
            ty: Some(unique_ty),
            span: span(),
        }),
    );
    let s_name = interner.intern("s");
    let hi_lit = interner.intern("hi");
    let stmt_s = local_stmt(
        12,
        DefId(21),
        s_name,
        Some(types.intern(Type::Alias(alias_def, string_ty))),
        Some(HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::Literal(HirLiteral::String(hi_lit)),
            ty: Some(string_ty),
            span: span(),
        }),
    );

    let hir = HirModule {
        items: vec![import_item],
        entry: Some(HirBlock::simple(vec![stmt_u, stmt_s], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut codegen = TsCodegen::new(&hir, &types, &interner);
    codegen.register_named_def(unique_def, unique_name);
    codegen.register_selective_enum_binding(unique_def, unique_name);
    codegen.register_type_only_import(alias_def);
    codegen.register_external_variant(
        unique_def,
        Some("traits"),
        unique_only_here_def,
        only_here_name,
        Vec::new(),
        None,
    );

    let code = codegen
        .generate(&hir, &types, &interner)
        .expect("selective consumer emits")
        .code;

    assert!(
        code.contains("import { Unique, type MyAlias } from \"./traits.js\";"),
        "selective type-only import must carry `type` modifier: {code}"
    );
    assert!(
        code.contains("const l_u: Unique = Unique.OnlyHere;"),
        "selective enum variant must qualify through imported enum binding: {code}"
    );
}
