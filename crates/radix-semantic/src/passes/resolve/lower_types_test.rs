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
        (128, true, NumericWidth::SignedBits(128)),
        (256, false, NumericWidth::UnsignedBits(256)),
        (65535, true, NumericWidth::SignedBits(65535)),
    ] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        let ty = validate_param_int_indices(index, signed, &mut types)
            .unwrap()
            .unwrap();
        assert_eq!(types.get(ty), &Type::SizedNumeric(Primitive::Int, expected));
        assert_eq!(ty, types.sized_numeric(Primitive::Int, expected));
    }
    for (bits, signed) in [(1, true), (0, false), (65536, false), (u64::MAX, true)] {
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
                .expect("concrete integer type");
        assert_eq!(types.get(ty), &Type::SizedNumeric(Primitive::Int, expected));
    }
    for (bits, signed) in [(1, true), (65536, false)] {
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
    for (signed, bits) in [(true, 1), (false, 65536)] {
        assert!(matches!(
            lower_type_expr(&expr(signed, bits), &resolver, &interner, &mut types),
            Err(TypeLowerError::Issue("param_int_invalid_width"))
        ));
    }
}

#[test]
fn lower_symbolic_param_int_declaration_types() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let name = interner.intern("W");
    let def_id = resolver.fresh_def_id();
    resolver
        .define(crate::Symbol {
            def_id,
            name,
            kind: SymbolKind::IndexParam,
            ty: None,
            mutable: false,
            span: radix_lexer::Span::default(),
        })
        .unwrap();
    let mut types = TypeTable::new();
    for signed in [true, false] {
        let expr = TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::ParamInt {
                signed,
                width: Box::new(ShapeExpr::Add(
                    Box::new(ShapeExpr::Var(radix_syntax::Ident {
                        name,
                        span: radix_lexer::Span::default(),
                    })),
                    1,
                )),
            },
            builtin_head: None,
            span: radix_lexer::Span::default(),
            form: radix_syntax::TypeFormLevel::LONG,
            iuncta_label: None,
        };
        let ty = lower_type_expr(&expr, &resolver, &interner, &mut types)
            .ok()
            .expect("symbolic declaration type");
        let width = match types.get(ty) {
            Type::SymbolicSigned { width } if signed => *width,
            Type::SymbolicUnsigned { width } if !signed => *width,
            other => panic!("unexpected type: {other:?}"),
        };
        let IndexExpr::Affine { base, offset: 1 } = types.get_index(width) else {
            panic!("expected affine width");
        };
        assert_eq!(types.get_index(*base), &IndexExpr::Param(name));
    }
}

#[test]
fn lower_bare_param_int_heads_and_refuse_arguments() {
    let resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    for (name, head, primitive) in [
        (
            "signatus",
            radix_syntax::SyntaxBuiltinTypeHead::Signed,
            Primitive::Signed,
        ),
        (
            "insignatus",
            radix_syntax::SyntaxBuiltinTypeHead::Unsigned,
            Primitive::Unsigned,
        ),
    ] {
        let name = radix_syntax::Ident {
            name: interner.intern(name),
            span: radix_lexer::Span::default(),
        };
        let expr = |args| TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(name.clone(), args),
            builtin_head: Some(head),
            span: radix_lexer::Span::default(),
            form: radix_syntax::TypeFormLevel::LONG,
            iuncta_label: None,
        };
        let ty = lower_type_expr(&expr(vec![]), &resolver, &interner, &mut types)
            .ok()
            .expect("primitive");
        assert_eq!(types.get(ty), &Type::Primitive(primitive));
        assert!(matches!(
            lower_type_expr(
                &expr(vec![radix_syntax::GenericArgExpr::Size(
                    ShapeExpr::Literal(4)
                )]),
                &resolver,
                &interner,
                &mut types
            ),
            Err(TypeLowerError::Issue(
                "generic_size_argument_in_type_position"
            ))
        ));
        let arg = TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Infer,
            builtin_head: None,
            span: radix_lexer::Span::default(),
            form: radix_syntax::TypeFormLevel::LONG,
            iuncta_label: None,
        };
        assert!(matches!(
            lower_type_expr(
                &expr(vec![radix_syntax::GenericArgExpr::Type(arg)]),
                &resolver,
                &interner,
                &mut types
            ),
            Err(TypeLowerError::Issue("primitive_params"))
        ));
    }
}

#[test]
fn param_int_declarations_are_admitted_by_pipeline() {
    for source in [
        "type Small = signed[8]",
        "type Small = unsigned[4]",
        "fn use_width(signed[8] value) {}",
        "fn use_width(unsigned[4] value) {}",
        "fn use_width(signed value) {}",
        "fn use_width(unsigned value) {}",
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
        assert!(
            result.success(),
            "{source}: {:?}",
            result.result.diagnostics
        );
    }
}

#[test]
fn signed_param_corpus_case_analyzes_clean_at_mir_clif() {
    let corpus =
        include_str!("../../../../../corpus/reference/concept/signed-param/signed-param.fab");
    let source = corpus
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("\n+++ text stdout")
        .expect("declared stdout block")
        .0;
    let mut config = crate::PassConfig::for_target(crate::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    assert!(
        corpus.contains("\n+++ text stdout\n-3\n9000000000\n-300\n5"),
        "declared stdout block (-3, 9000000000, -300, 5) must stay pinned"
    );
}

#[test]
fn signed_param_generic_default_unknown_name_still_refused() {
    let mut config = crate::PassConfig::for_target(crate::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let fixture = crate::test_support::analyze_source_with_config(
        "fn f<signed I = Missing>(I value) → I {\n    return value\n}",
        config,
    );
    let refused = fixture.result.diagnostics.iter().any(|d| {
        crate::semantic_spec(d.kind).code == "SEM002"
            && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownType)
    });
    assert!(
        refused,
        "expected SEM002 unknown_type: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn param_int_admitted_in_latin_generic_defaults_and_schema_columns() {
    for source in [
        "genus Box<T = signatus[8]> { varia T value }",
        "schema S { columna signatus[8] id }",
    ] {
        let result =
            crate::test_support::analyze_source_with_config_la(source, crate::PassConfig::base());
        assert!(result.is_ok(), "{source}: {:?}", result.diagnostics);
    }
}

#[test]
fn param_int_pipeline_preserves_concrete_and_bare_types() {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let fixture = crate::test_support::analyze_source_with_config(
        "fn f(signed[8] a, unsigned b, signed c, unsigned[4] d) {}",
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("HIR");
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .expect("function");
    let expected = [
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
        Type::Primitive(Primitive::Unsigned),
        Type::Primitive(Primitive::Signed),
        Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(4)),
    ];
    for (param, ty) in function.params.iter().zip(expected) {
        assert_eq!(fixture.result.types.get(param.ty), &ty);
    }
    assert_eq!(function.params.len(), 4);
}

#[test]
fn bare_signed_and_int_interoperate_in_pipeline() {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let fixture = crate::test_support::analyze_source_with_config(
        "fn to_signed(signed x) → signed { return x }\nfn to_int(signed x) → signed { return x }",
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
}

#[test]
fn bare_integer_defaults_interoperate_with_64_bit_aliases_in_pipeline() {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let fixture = crate::test_support::analyze_source_with_config(
        "fn signed_default(i64 x) → signed { return x }\nfn signed_alias(signed x) → i64 { return x }\nfn unsigned_default(u64 x) → unsigned { return x }\nfn unsigned_alias(unsigned x) → u64 { return x }",
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
}

#[test]
fn param_int_width_names_still_require_resolution() {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result =
        crate::test_support::analyze_source_with_config("fn f(signed[Missing] x) {}", config);
    assert!(!result.success());
    assert!(
        result.result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn param_int_symbolic_widths_flow_through_pipeline() {
    let fixture = crate::test_support::analyze_source_la(
        "functio f<magnitudo W>(signatus[W] a, insignatus[W] b) {}",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let function = fixture
        .hir
        .as_ref()
        .expect("HIR")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .expect("function");
    assert!(matches!(
        fixture.types.get(function.params[0].ty),
        Type::SymbolicSigned { .. }
    ));
    assert!(matches!(
        fixture.types.get(function.params[1].ty),
        Type::SymbolicUnsigned { .. }
    ));
}

#[test]
fn rational_capability_declaration_lowering_rejects_all_shaped_elements() {
    use radix_syntax::{Ident, TypeFormLevel};
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let name = interner.intern("R");
    let rational = types.rational();
    let def_id = resolver.fresh_def_id();
    resolver
        .define(crate::Symbol {
            def_id,
            name,
            kind: SymbolKind::TypeAlias,
            ty: Some(rational),
            mutable: false,
            span: radix_lexer::Span::default(),
        })
        .unwrap();
    let expr = |kind| TypeExpr {
        nullable: false,
        mode: None,
        kind,
        builtin_head: None,
        span: radix_lexer::Span::default(),
        form: TypeFormLevel::LONG,
        iuncta_label: None,
    };
    for family in 0..4 {
        let element = Box::new(expr(TypeExprKind::Named(
            Ident {
                name,
                span: radix_lexer::Span::default(),
            },
            vec![],
        )));
        let shape = ShapeExpr::Literal(2);
        let kind = match family {
            0 => TypeExprKind::Tensor(element, shape),
            1 => TypeExprKind::Vector(element, shape),
            2 => TypeExprKind::Matrix(element, shape),
            _ => TypeExprKind::Sparse(element, shape),
        };
        assert!(
            matches!(
                lower_type_expr(&expr(kind), &resolver, &interner, &mut types),
                Err(TypeLowerError::Issue("tensor_element_rational"))
            ),
            "family {family}"
        );
    }
}
#[test]
fn field_element_admission_peels_aliases_and_limits_bits() {
    let mut types = crate::TypeTable::new();
    let boolean = types.primitive(crate::Primitive::Bool);
    let alias = types.intern(crate::Type::Alias(radix_hir::DefId(123), boolean));
    let bits64 = types.intern(crate::Type::Bits(radix_types::BitsWidth::B64));
    let bits128 = types.intern(crate::Type::Bits(radix_types::BitsWidth::Width(128)));
    let text = types.primitive(crate::Primitive::String);
    let policy = types.intern(crate::Type::ModularWord(radix_types::NumericWidth::U16));
    let unsupported_policy = types.intern(crate::Type::ModularWord(
        radix_types::NumericWidth::UnsignedBits(7),
    ));
    assert!(super::field_element_supported(&types, alias));
    assert!(super::field_element_supported(&types, bits64));
    assert!(!super::field_element_supported(&types, bits128));
    assert!(super::field_element_supported(&types, text));
    assert!(super::field_element_supported(&types, policy));
    assert!(!super::field_element_supported(&types, unsupported_policy));
    let i64_ty = types.primitive(crate::Primitive::Int);
    let list_f32 = types.array(types.primitive(crate::Primitive::Float));
    let none_ty = types.primitive(crate::Primitive::None);
    let opt_i64 = types.option(i64_ty);
    let opt_text = types.option(text);
    let opt_list = types.option(list_f32);
    let opt_none = types.option(none_ty);
    assert!(super::field_element_supported(&types, opt_i64));
    assert!(super::field_element_supported(&types, opt_text));
    assert!(!super::field_element_supported(&types, opt_list));
    assert!(!super::field_element_supported(&types, opt_none));
}
