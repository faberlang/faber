use super::*;
use radix_types::{IndexExpr, NumericWidth};

#[test]
fn validate_param_int_indices_concrete_and_symbolic() {
    let mut types = TypeTable::new();
    for (bits, signed, expected) in [
        (2, true, NumericWidth::SignedBits(2)),
        (1, false, NumericWidth::UnsignedBits(1)),
        (64, true, NumericWidth::I64),
        (64, false, NumericWidth::U64),
    ] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        let ty = validate_param_int_indices(index, signed, &mut types)
            .unwrap()
            .unwrap();
        assert_eq!(types.get(ty), &Type::SizedNumeric(Primitive::Int, expected));
        assert_eq!(ty, types.sized_numeric(Primitive::Int, expected));
    }
    for (bits, signed) in [(1, true), (0, false), (65, false), (u64::MAX, true)] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        assert_eq!(
            validate_param_int_indices(index, signed, &mut types),
            Err("param_int_invalid_width")
        );
    }
    let base = types.intern_index(IndexExpr::Literal(32));
    let sixty_four = types.intern_index(IndexExpr::Affine { base, offset: 32 });
    let ty = validate_param_int_indices(sixty_four, false, &mut types)
        .unwrap()
        .unwrap();
    assert_eq!(
        types.get(ty),
        &Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
    );
    let non_integral = types.intern_index(IndexExpr::Divide {
        numerator: base,
        divisor: 3,
    });
    assert_eq!(
        validate_param_int_indices(non_integral, false, &mut types),
        Err("param_int_invalid_width")
    );
    let param = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(10)));
    let affine = types.intern_index(IndexExpr::Affine {
        base: param,
        offset: 1,
    });
    assert_eq!(
        validate_param_int_indices(affine, false, &mut types),
        Ok(None)
    );
    let runtime = types.intern_index(IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarParameter { parameter: 0 },
    ));
    let nested_runtime = types.intern_index(IndexExpr::Affine {
        base: runtime,
        offset: 1,
    });
    assert_eq!(
        validate_param_int_indices(nested_runtime, true, &mut types),
        Err("param_int_extent_not_static")
    );
}

#[test]
fn lower_param_int_extent_building_block() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    for (bits, signed, expected) in [
        (2, true, NumericWidth::SignedBits(2)),
        (1, false, NumericWidth::UnsignedBits(1)),
        (64, true, NumericWidth::I64),
        (64, false, NumericWidth::U64),
    ] {
        let ty =
            lower_param_int_type_expr(&ShapeExpr::Literal(bits), signed, &resolver, &mut types)
                .ok()
                .flatten()
                .expect("concrete integer type");
        assert_eq!(types.get(ty), &Type::SizedNumeric(Primitive::Int, expected));
    }
    for (bits, signed) in [(1, true), (65, false)] {
        assert!(matches!(
            lower_param_int_type_expr(&ShapeExpr::Literal(bits), signed, &resolver, &mut types),
            Err(TypeLowerError::Issue("param_int_invalid_width"))
        ));
    }
    assert!(matches!(
        lower_param_int_type_expr(&ShapeExpr::Infer, false, &resolver, &mut types),
        Err(TypeLowerError::Issue("param_int_extent_not_static"))
    ));
    let arithmetic = ShapeExpr::Add(Box::new(ShapeExpr::Literal(32)), 32);
    let ty = lower_param_int_type_expr(&arithmetic, false, &resolver, &mut types)
        .ok()
        .flatten()
        .expect("folded integer type");
    assert_eq!(
        types.get(ty),
        &Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
    );
}

#[test]
fn lower_param_int_declaration_types() {
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let expr = |signed, bits| TypeExpr {
        nullable: false,
        mode: None,
        kind: TypeExprKind::ParamInt {
            signed,
            width: Box::new(ShapeExpr::Literal(bits)),
        },
        builtin_head: None,
        span: radix_lexer::Span::new(0, 1),
        form: radix_syntax::TypeFormLevel::LONG,
        iuncta_label: None,
    };
    for (signed, bits, expected) in [
        (true, 8, NumericWidth::I8),
        (false, 4, NumericWidth::UnsignedBits(4)),
    ] {
        let ty = lower_type_expr(&expr(signed, bits), &resolver, &interner, &mut types)
            .ok()
            .expect("concrete declaration type");
        assert_eq!(types.get(ty), &Type::SizedNumeric(Primitive::Int, expected));
    }
    for (signed, bits) in [(true, 1), (false, 65)] {
        assert!(matches!(
            lower_type_expr(&expr(signed, bits), &resolver, &interner, &mut types),
            Err(TypeLowerError::Issue("param_int_invalid_width"))
        ));
    }
}

#[test]
fn param_int_declarations_remain_refused_by_pipeline() {
    for source in [
        "type Small = signed[8]",
        "type Small = unsigned[4]",
        "fn use_width(signed[8] value) {}",
        "fn use_width(unsigned[4] value) {}",
        "class Box<T = signed[8]> { mut T value }",
        "class Box<T = unsigned[4]> { mut T value }",
        "type Box<T = signed[8]> = T",
        "union Box<T = unsigned[4]> { First { T value } }",
        "interface Box<T = signed[8]> { fn get() → T }",
        "schema S { column signed[8] id }",
        "schema S { column unsigned[4] id }",
    ] {
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("English locale pack"),
        );
        let result = crate::test_support::analyze_source_with_config(source, config);
        assert!(!result.success());
        assert!(
            result.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM002"
                    && diagnostic.issue() == Some("unknown_type")
            }),
            "expected SEM002:unknown_type for {source}"
        );
    }
}

#[test]
fn param_int_refused_in_latin_generic_defaults_and_schema_columns() {
    for source in [
        "genus Box<T = signatus[8]> { varia T value }",
        "schema S { columna signatus[8] id }",
    ] {
        let result =
            crate::test_support::analyze_source_with_config_la(source, crate::PassConfig::base());
        assert!(
            result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM002"
                    && diagnostic.issue() == Some("unknown_type")
            }),
            "expected SEM002:unknown_type for {source}"
        );
    }
}
