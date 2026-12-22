use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirConversionTarget, HirField, HirId, HirItem, HirStatement, HirStatementKind,
    HirStruct,
};
use radix_lexer::Span;
use radix_types::TypeTable;

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty,
        span: span(),
    }
}

fn entry_program(statement_expr: HirExpression) -> HirModule {
    let stmt = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Expr(statement_expr),
        span: span(),
    };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![stmt], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// A struct conversion target without instans fields never spells
/// `rt.InstansParse`.
#[test]
fn struct_conversion_without_instans_field_skips_instans_parse() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let value = types.primitive(Primitive::Value);
    let struct_ty = types.intern(Type::Struct(DefId(1)));

    let struct_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("Momentum"),
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: DefId(2),
                name: interner.intern("titulus"),
                ty: text,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    let source = expr(HirExpressionKind::Path(DefId(5)), Some(value));
    let conversion = expr(
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source),
            target: HirConversionTarget::Type(struct_ty),
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        Some(struct_ty),
    );
    let stmt = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Expr(conversion),
        span: span(),
    };
    let hir = HirModule {
        items: vec![struct_item],
        entry: Some(HirBlock::simple(vec![stmt], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("struct conversio program emits")
        .code;
    assert!(code.contains("rt.ValorStruct("), "{code}");
    assert!(
        !code.contains("InstansParse"),
        "textus-only struct targets decode without rt.InstansParse: {code}"
    );
}

#[test]
fn text_method_records_strings_not_math() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let receiver = expr(HirExpressionKind::Path(DefId(7)), Some(text));
    let call = expr(
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern("recide"),
            Vec::new(),
            Vec::new(),
            None,
        ),
        Some(text),
    );
    let notation = expr(
        HirExpressionKind::FormatCall(interner.intern("§"), vec![call]),
        None,
    );

    let hir = entry_program(notation);
    let needs = collect_go_needs(&GoCodegen::new(&hir, &types, &interner), &hir);

    assert!(needs.imports().contains("strings"), "{:?}", needs.imports());
    assert!(needs.imports().contains("fmt"), "{:?}", needs.imports());
    assert!(!needs.imports().contains("math"), "{:?}", needs.imports());
}

#[test]
fn production_does_not_scan_body_for_imports() {
    // Import policy lives in this collector and the declaration,
    // expression, statement, and type emitters. Inspect those production
    // modules directly so moving the barrel cannot make this guard pass
    // while a backend leaf starts scanning rendered body text again.
    let production_sources = [
        (
            "go_needs.rs",
            include_str!("go_needs.rs")
                .split("#[cfg(test)]")
                .next()
                .unwrap_or_default(),
        ),
        ("decl.rs", include_str!("decl.rs")),
        ("expr/mod.rs", include_str!("expr/mod.rs")),
        ("stmt.rs", include_str!("stmt.rs")),
        ("types.rs", include_str!("types.rs")),
    ];

    for (module, source) in production_sources {
        assert!(
            !source.contains("collect_imports_from_body_markers"),
            "{module} must not scan rendered body markers"
        );
        assert!(
            !source.contains("code.contains(\"fmt.\")"),
            "{module} must not infer imports from rendered text"
        );
        assert!(
            !source.contains("needs.imports.insert"),
            "{module} must centralize import policy in GoNeeds"
        );
    }
}

#[test]
fn glyph_rounding_float_method_needs_math() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let receiver = expr(HirExpressionKind::Path(DefId(7)), Some(float));
    let call = expr(
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern("__faber_glyph_round:round"),
            Vec::new(),
            Vec::new(),
            None,
        ),
        Some(integer),
    );
    let hir = entry_program(call);
    let needs = collect_go_needs(&GoCodegen::new(&hir, &types, &interner), &hir);
    assert!(needs.imports().contains("math"), "{needs:?}");
    assert!(
        !needs.imports().contains("errors"),
        "glyph rounding stays non-failable: {needs:?}"
    );
}

#[test]
fn scalar_sigmoid_needs_math_but_the_tensor_lift_does_not() {
    // The scalar lowering spells `math.Tanh`; the tensor form is a runtime
    // carrier method that imports nothing. A guard that keyed on the method name
    // alone would demand `math` for both.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = types.intern(radix_types::Type::Tensor(float, extent));
    let sigmoid = interner.intern("sigmoid");
    for (ty, needs_math) in [(float, true), (tensor, false)] {
        let receiver = expr(HirExpressionKind::Path(DefId(7)), Some(ty));
        let call = expr(
            HirExpressionKind::MethodCall(
                Box::new(receiver),
                sigmoid,
                Vec::new(),
                Vec::new(),
                None,
            ),
            Some(ty),
        );
        let hir = entry_program(call);
        let needs = collect_go_needs(&GoCodegen::new(&hir, &types, &interner), &hir);
        assert_eq!(
            needs.imports().contains("math"),
            needs_math,
            "{ty:?}: {needs:?}"
        );
    }
}

#[test]
fn ordinary_float_rounding_stays_failable() {
    // The failable table is exactly the catalog's four rounding identities; a
    // neighbouring float method (`abs`) reaches `math` but never `errors`.
    for (name, failable, needs_math) in [
        ("floor", true, true),
        ("round", true, true),
        ("ceiling", true, true),
        ("truncate", true, true),
        ("abs", false, true),
        ("not_a_method", false, false),
    ] {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let float = types.primitive(Primitive::Float);
        let integer = types.primitive(Primitive::Int);
        let receiver = expr(HirExpressionKind::Path(DefId(7)), Some(float));
        let call = expr(
            HirExpressionKind::MethodCall(
                Box::new(receiver),
                interner.intern(name),
                Vec::new(),
                Vec::new(),
                None,
            ),
            Some(integer),
        );
        let hir = entry_program(call);
        let needs = collect_go_needs(&GoCodegen::new(&hir, &types, &interner), &hir);
        assert_eq!(
            needs.imports().contains("errors"),
            failable,
            "{name}: {needs:?}"
        );
        assert_eq!(
            needs.imports().contains("math"),
            needs_math,
            "{name}: {needs:?}"
        );
    }
}

/// Emit needs for a `sourceTy ↦ targetTy` conversion. The builder interns
/// both types into the same table the collector sees.
fn typed_conversion_needs(
    build_targets: impl FnOnce(&mut TypeTable) -> (TypeId, TypeId),
) -> GoNeeds {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let (source_ty, target_ty) = build_targets(&mut types);
    let source = expr(HirExpressionKind::Path(DefId(9)), Some(source_ty));
    let conversion = expr(
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source),
            target: HirConversionTarget::Type(target_ty),
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        Some(target_ty),
    );
    let hir = entry_program(conversion);
    collect_go_needs(&GoCodegen::new(&hir, &types, &interner), &hir)
}

/// A decimal-typed value demands only `math/big` (the body builds an integer
/// operand's carrier with `new(big.Int)`). The exact decimal carrier lives in
/// `faber/rt` (T1-G3): the per-file decimal block used to import `math` and
/// `strings` for every decimal program and no longer does.
#[test]
fn decimal_carrier_demands_only_the_big_import() {
    let needs = typed_conversion_needs(|types| {
        let text = types.primitive(Primitive::String);
        let d64 = types.intern(Type::SizedNumeric(
            Primitive::Int,
            radix_types::NumericWidth::D64,
        ));
        (text, d64)
    });
    assert!(needs.imports().contains("math/big"), "{needs:?}");
    for import in ["math", "strings"] {
        assert!(!needs.imports().contains(import), "unexpected {import}");
    }
}

/// The `faber/rt` import is not a needs-pass demand: it is the set of runtime
/// namespaces the emission spelled, so a needs pass over a program nothing has
/// emitted yet records none. The value renderer is module-owned: its
/// reflection/format std surface is never demanded in the emitted file.
#[test]
fn value_display_demands_no_std_imports_and_no_demand_flag_for_the_runtime() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let value = types.primitive(Primitive::Value);
    let argument = expr(HirExpressionKind::Path(DefId(1)), Some(value));
    let notation = expr(
        HirExpressionKind::FormatCall(interner.intern("§"), vec![argument]),
        None,
    );
    let hir = entry_program(notation);
    let needs = collect_go_needs(&GoCodegen::new(&hir, &types, &interner), &hir);

    assert!(
        !needs.imports().contains(go_imports_path()),
        "the runtime import comes from emitted spellings, not a demand: {needs:?}"
    );
    for import in ["reflect", "sort", "strconv", "strings", "time"] {
        assert!(
            !needs.imports().contains(import),
            "valor display must not demand the module-owned {import} import: {needs:?}"
        );
    }
}

fn go_imports_path() -> &'static str {
    radix_codegen_shared::runtime_api::GO_RUNTIME_IMPORT
}

/// Typed collection→collection conversion is identity on the Go slice and
/// must not import fmt/strconv.
#[test]
fn typed_list_to_copia_needs_no_parse_imports() {
    let needs = typed_conversion_needs(|types| {
        let number = types.primitive(Primitive::Int);
        (types.array(number), types.set(number))
    });
    assert!(
        !needs.imports().contains("fmt") && !needs.imports().contains("strconv"),
        "typed lista→copia is an identity dedupe and needs no parse imports: {needs:?}"
    );
}

/// A selectively imported float const whose folded value prints as a `math`
/// expression (NaN, ±infinity, `-0.0`) demands the `math` import the emitted
/// literal references; a finite value demands nothing.
#[test]
fn selective_const_float_needs_math_only_for_non_finite_values() {
    let interner = Interner::new();
    let types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let needs_of = |value: f64| {
        let mut codegen = GoCodegen::new(&hir, &types, &interner);
        codegen.set_imported_selective_bindings(FxHashMap::from_iter([(
            DefId(1),
            ImportedSelectiveBinding::Const {
                value: crate::ImportedConst::Float(value),
                ty: float,
            },
        )]));
        collect_go_needs(&codegen, &hir)
    };
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0] {
        let needs = needs_of(value);
        assert!(
            needs.imports().contains("math"),
            "a const literal spelling math for {value:?} must import math: {:?}",
            needs.imports()
        );
    }
    let finite = needs_of(2.5);
    assert!(
        !finite.imports().contains("math"),
        "a finite float const spells no math call: {:?}",
        finite.imports()
    );
}

/// A provider-declared const emits no declaration in this file, so it demands
/// no import here: the provider's own file carries the literal and its needs.
#[test]
fn selective_provider_const_needs_no_import() {
    let interner = Interner::new();
    let types = TypeTable::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.set_imported_selective_bindings(FxHashMap::from_iter([(
        DefId(1),
        ImportedSelectiveBinding::ProviderConst,
    )]));
    let needs = collect_go_needs(&codegen, &hir);
    assert!(
        needs.imports().is_empty(),
        "a provider-declared const demands nothing in this file: {:?}",
        needs.imports()
    );
}
