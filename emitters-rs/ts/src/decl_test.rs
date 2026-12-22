use super::*;
use radix_hir::{
    HirId, HirItem, HirItemKind, HirModule, HirTypeParam, HirTypeParamConstraint, HirVariantField,
};
use radix_lexer::Span;
use radix_syntax::GenericParamKind;
use radix_types::TypeTable;

/// Builds one enum variant (`(def_id, name, [(field_name, field_ty), …])`).
fn variant_item(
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
                span: Span::new(0, 1),
            })
            .collect(),
        span: Span::new(0, 1),
    }
}

/// Builds a single-enum HIR program item with the given variants.
fn enum_item(interner: &mut Interner, name: &str, variants: Vec<HirVariant>) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Enum(HirEnum {
            name: interner.intern(name),
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants,
        }),
        span: Span::new(0, 1),
    }
}

fn hir_with_items(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn text(table: &TypeTable) -> TypeId {
    table.primitive(Primitive::String)
}

// A variant field named `tag` renames the whole enum's discriminant
// (`__tag`) so the union stays consistently keyed for narrowing.
#[test]
fn enum_discriminant_falls_back_off_tag_when_any_variant_field_collides() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let v = variant_item(&mut interner, 2, "V", &[("tag", text(&types))]);
    let w = variant_item(&mut interner, 3, "W", &[("valor", text(&types))]);
    let item = enum_item(&mut interner, "U", vec![v, w]);
    let codegen = TsCodegen::new(&hir_with_items(vec![item]), &types, &interner);

    assert_eq!(codegen.enum_discriminant_name(DefId(1)), "__tag");
    // the colliding variant itself and every sibling use the fallback, so
    // `write_pattern_condition` reads match the emitted union type.
    assert_eq!(codegen.enum_discriminant_name(DefId(2)), "__tag");
    assert_eq!(codegen.enum_discriminant_name(DefId(3)), "__tag");
}

// Collision-free union emit: the union is valid TS (no TS2300/TS2717),
// the `tag` payload field name is preserved, and constructors use the
// same discriminant as the union type.
#[test]
fn generate_enum_emits_collision_free_union_preserving_tag_field() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let v = variant_item(&mut interner, 2, "V", &[("tag", text(&types))]);
    let w = variant_item(&mut interner, 3, "W", &[("valor", text(&types))]);
    let item = enum_item(&mut interner, "U", vec![v, w]);
    let hir = hir_with_items(vec![item]);
    let codegen = TsCodegen::new(&hir, &types, &interner);
    let HirItemKind::Enum(enum_item) = &hir.items[0].kind else {
        panic!("test item must be an enum");
    };

    let mut writer = CodeWriter::new();
    generate_enum(&codegen, DefId(1), enum_item, &mut writer).expect("colliding enum emits");
    let output = writer.finish();

    assert_eq!(
        output,
        "type U = { __tag: \"V\", tag: string } | { __tag: \"W\", valor: string };\n\
         function V(p_tag: string): U { return variant.value<U>({ __tag: \"V\", tag: p_tag }, () => \"U.V { tag = \" + JSON.stringify(p_tag) + \" }\", \"U\"); }\n\
         function W(p_valor: string): U { return variant.value<U>({ __tag: \"W\", valor: p_valor }, () => \"U.W { valor = \" + JSON.stringify(p_valor) + \" }\", \"U\"); }\n"
    );
    assert!(
        output.contains("tag: string }"),
        "the `tag` payload field name must survive the discriminant rename: {output}"
    );
}

fn commune_field(interner: &mut Interner, name: &str, ty: TypeId) -> HirVariantField {
    HirVariantField {
        name: interner.intern(name),
        ty,
        span: Span::new(0, 1),
    }
}

fn enum_item_with_commune(
    interner: &mut Interner,
    name: &str,
    commune: Vec<HirVariantField>,
    variants: Vec<HirVariant>,
) -> HirItem {
    let mut item = enum_item(interner, name, variants);
    let HirItemKind::Enum(enum_item) = &mut item.kind else {
        panic!("enum_item must produce an enum");
    };
    enum_item.commune_fields = commune;
    item
}

#[test]
fn commune_field_named_tag_falls_back_to_discriminant() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let v = variant_item(&mut interner, 2, "V", &[]);
    let tag = commune_field(&mut interner, "tag", text(&types));
    let item = enum_item_with_commune(&mut interner, "U", vec![tag], vec![v]);
    let hir = hir_with_items(vec![item]);
    let codegen = TsCodegen::new(&hir, &types, &interner);
    assert_eq!(codegen.enum_discriminant_name(DefId(1)), "__tag");
    assert_eq!(codegen.enum_discriminant_name(DefId(2)), "__tag");
}

/// Build a `type <name><params> = <body>` HIR alias item.
fn alias_item(
    interner: &mut Interner,
    def_id: u32,
    name: &str,
    params: &[&str],
    ty: TypeId,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(def_id),
        def_id: DefId(def_id),
        kind: HirItemKind::TypeAlias(HirTypeAlias {
            name: interner.intern(name),
            type_params: params
                .iter()
                .enumerate()
                .map(|(idx, param)| HirTypeParam {
                    domain: None,
                    def_id: DefId(
                        def_id * 100
                            + u32::try_from(idx).expect("type-param index fits in u32")
                            + 1,
                    ),
                    kind: GenericParamKind::Type,
                    name: interner.intern(param),
                    span: Span::new(0, 1),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                })
                .collect(),
            ty,
        }),
        span: Span::new(0, 1),
    }
}

// A generic type alias serializes its `<T, …>` params on the declaration,
// and an applied use emits the applied spelling `X<number>` (no TS2304 /
// TS2315).
#[test]
fn generic_type_alias_serializes_type_params_and_applied_use() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let t_param = interner.intern("T");
    let param_ty = types.intern(Type::Param(t_param));
    let number = types.primitive(Primitive::Int);

    let item = alias_item(&mut interner, 1, "X", &["T"], param_ty);
    let hir = hir_with_items(vec![item]);
    let alias_ref = types.intern(Type::Alias(DefId(1), param_ty));
    let applied = types.intern(Type::Applied(
        alias_ref,
        vec![radix_types::AppliedArg::Type(number)],
    ));
    let codegen = TsCodegen::new(&hir, &types, &interner);
    let HirItemKind::TypeAlias(alias) = &hir.items[0].kind else {
        panic!("test item must be a type alias");
    };

    let mut writer = CodeWriter::new();
    generate_type_alias(&codegen, alias, &mut writer).expect("alias emits");
    let output = writer.finish();
    assert!(
        output.contains("type X<T> = T;"),
        "generic alias must serialize its type params: {output}"
    );

    // Applied use `X<int>` → `X<number>`.
    assert_eq!(
        type_to_ts(&codegen, applied).unwrap(),
        "X<number | bigint>",
        "generic alias use must render the applied spelling"
    );
}

#[test]
fn other_import_specifiers_are_copied_unchanged() {
    assert_eq!(module_specifier("node:fs"), "node:fs");
    assert_eq!(module_specifier("@faber/runtime"), "@faber/runtime");
}

#[test]
fn same_named_variant_type_checks_require_owning_enum_marker() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let alpha_shared = variant_item(&mut interner, 2, "Shared", &[]);
    let beta_shared = variant_item(&mut interner, 4, "Shared", &[]);
    let mut alpha = enum_item(&mut interner, "Alpha", vec![alpha_shared]);
    alpha.id = HirId(1);
    alpha.def_id = DefId(1);
    let mut beta = enum_item(&mut interner, "Beta", vec![beta_shared]);
    beta.id = HirId(3);
    beta.def_id = DefId(3);

    let alpha_ty = types.intern(Type::Enum(DefId(1)));
    let alpha_shared_ty = types.intern(Type::Struct(DefId(2)));
    let beta_shared_ty = types.intern(Type::Struct(DefId(4)));
    let b_ty = types.primitive(Primitive::Bool);

    let mut hir = hir_with_items(vec![alpha, beta]);
    let subject_def = DefId(10);
    let subject_name = interner.intern("value");
    let make_check = |target_ty| radix_hir::HirExpression {
        id: HirId(20),
        kind: radix_hir::HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(radix_hir::HirExpression {
                id: HirId(21),
                kind: radix_hir::HirExpressionKind::Path(subject_def),
                ty: Some(alpha_ty),
                span: Span::new(0, 1),
            }),
            ty: target_ty,
        },
        ty: Some(b_ty),
        span: Span::new(0, 1),
    };
    let mut codegen = TsCodegen::new(&hir, &types, &interner);
    codegen.register_named_def(subject_def, subject_name);

    let mut alpha_writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &make_check(alpha_shared_ty), &mut alpha_writer)
        .expect("Alpha.Shared check emits");
    let alpha_out = alpha_writer.finish();
    assert!(
        alpha_out.contains(
            "value.tag === \"Shared\" && value[Symbol.for(\"faber.variant.enum\")] === \"Alpha\""
        ),
        "Alpha.Shared check must verify symbol enum marker: {alpha_out}"
    );

    let mut beta_writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &make_check(beta_shared_ty), &mut beta_writer)
        .expect("Beta.Shared check emits");
    let beta_out = beta_writer.finish();
    assert!(
        beta_out.contains(
            "value.tag === \"Shared\" && value[Symbol.for(\"faber.variant.enum\")] === \"Beta\""
        ),
        "Beta.Shared check must verify symbol enum marker: {beta_out}"
    );
    let _ = &mut hir;
}

#[test]
fn cross_module_same_named_enums_and_variants_use_module_qualified_markers() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let shared = variant_item(&mut interner, 2, "Shared", &[]);
    let alpha = enum_item(&mut interner, "Alpha", vec![shared]);
    let hir = hir_with_items(vec![alpha]);
    let HirItemKind::Enum(enum_item) = &hir.items[0].kind else {
        panic!("test item must be an enum");
    };

    let mod_a_ns = interner.intern("mod_a");
    let mod_b_ns = interner.intern("mod_b");
    let mut writer_a = CodeWriter::new();
    generate_enum(
        &TsCodegen::new_module(&hir, &types, &interner, mod_a_ns),
        DefId(1),
        enum_item,
        &mut writer_a,
    )
    .expect("mod_a enum emits");
    let out_a = writer_a.finish();
    assert!(
        out_a.contains("\"mod_a.Alpha\""),
        "mod_a variant must carry module-qualified marker: {out_a}"
    );

    let mut writer_b = CodeWriter::new();
    generate_enum(
        &TsCodegen::new_module(&hir, &types, &interner, mod_b_ns),
        DefId(1),
        enum_item,
        &mut writer_b,
    )
    .expect("mod_b enum emits");
    let out_b = writer_b.finish();
    assert!(
        out_b.contains("\"mod_b.Alpha\""),
        "mod_b variant must carry module-qualified marker: {out_b}"
    );

    let mut consumer_types = TypeTable::new();
    let a_shared_ty = consumer_types.intern(Type::Struct(DefId(102)));
    let b_shared_ty = consumer_types.intern(Type::Struct(DefId(202)));
    let b_ty = consumer_types.primitive(Primitive::Bool);
    let empty_hir = hir_with_items(Vec::new());
    let alpha_name = interner.intern("Alpha");
    let shared_name = interner.intern("Shared");
    let alias_a = interner.intern("a");
    let alias_b = interner.intern("b");
    let subject_def = DefId(300);
    let subject_name = interner.intern("value");

    let mut consumer = TsCodegen::new(&empty_hir, &consumer_types, &interner);
    consumer.register_named_def(subject_def, subject_name);
    consumer.register_external_def(DefId(101), alpha_name, alias_a);
    consumer.register_external_variant(
        DefId(101),
        Some("mod_a"),
        DefId(102),
        shared_name,
        Vec::new(),
        Some(alias_a),
    );
    consumer.register_external_def(DefId(201), alpha_name, alias_b);
    consumer.register_external_variant(
        DefId(201),
        Some("mod_b"),
        DefId(202),
        shared_name,
        Vec::new(),
        Some(alias_b),
    );

    let make_check = |target_ty| radix_hir::HirExpression {
        id: HirId(20),
        kind: radix_hir::HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(radix_hir::HirExpression {
                id: HirId(21),
                kind: radix_hir::HirExpressionKind::Path(subject_def),
                ty: None,
                span: Span::new(0, 1),
            }),
            ty: target_ty,
        },
        ty: Some(b_ty),
        span: Span::new(0, 1),
    };

    let mut check_a = CodeWriter::new();
    crate::expr::generate_expr(&consumer, &make_check(a_shared_ty), &mut check_a)
        .expect("a.Alpha.Shared check emits");
    let check_a_out = check_a.finish();
    assert!(
        check_a_out.contains("value[Symbol.for(\"faber.variant.enum\")] === \"mod_a.Alpha\""),
        "consumer check for mod_a.Alpha must match producer marker: {check_a_out}"
    );

    let mut check_b = CodeWriter::new();
    crate::expr::generate_expr(&consumer, &make_check(b_shared_ty), &mut check_b)
        .expect("b.Alpha.Shared check emits");
    let check_b_out = check_b.finish();
    assert!(
        check_b_out.contains("value[Symbol.for(\"faber.variant.enum\")] === \"mod_b.Alpha\""),
        "consumer check for mod_b.Alpha must match producer marker: {check_b_out}"
    );
}

#[test]
fn variant_with_faber_enum_field_preserves_symbol_marker_check() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let v = variant_item(&mut interner, 2, "Shared", &[("__faberEnum", text(&types))]);
    let item = enum_item(&mut interner, "Alpha", vec![v]);
    let hir = hir_with_items(vec![item]);
    let shared_ty = types.intern(Type::Struct(DefId(2)));
    let b_ty = types.primitive(Primitive::Bool);
    let subject_def = DefId(10);
    let subject_name = interner.intern("value");

    let mut codegen = TsCodegen::new(&hir, &types, &interner);
    codegen.register_named_def(subject_def, subject_name);
    let HirItemKind::Enum(enum_item) = &hir.items[0].kind else {
        panic!("test item must be an enum");
    };
    let mut decl_writer = CodeWriter::new();
    generate_enum(&codegen, DefId(1), enum_item, &mut decl_writer).expect("enum emits");
    let decl_out = decl_writer.finish();
    assert!(
        decl_out.contains("__faberEnum: string"),
        "authored __faberEnum field must remain in the TS type: {decl_out}"
    );

    let check = radix_hir::HirExpression {
        id: HirId(20),
        kind: radix_hir::HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(radix_hir::HirExpression {
                id: HirId(21),
                kind: radix_hir::HirExpressionKind::Path(subject_def),
                ty: None,
                span: Span::new(0, 1),
            }),
            ty: shared_ty,
        },
        ty: Some(b_ty),
        span: Span::new(0, 1),
    };
    let mut check_writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &check, &mut check_writer).expect("check emits");
    let check_out = check_writer.finish();
    assert!(
        check_out.contains("value[Symbol.for(\"faber.variant.enum\")] === \"Alpha\""),
        "check must read symbol marker rather than __faberEnum field: {check_out}"
    );
}
