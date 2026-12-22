use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze(source: &str, locale: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
            locale,
        ))
        .unwrap(),
    );
    analyze_source_with_config(source, config)
}

#[test]
fn width_constant_concrete_and_generic_admission() {
    for (locale, source) in [
        (
            "en",
            "fn signed_max<signed I>(I x) → I { return I.MAX }\nfn max() → i32 { return i32.MAX }\nmain {}",
        ),
        (
            "la",
            "functio signed_max<signatus I>(I x) → I { redde I.MAX }\nfunctio max() → i32 { redde i32.MAX }\nincipit {}",
        ),
    ] {
        let fixture = analyze(source, locale);
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
    }
}

#[test]
fn width_constant_narrow_members_bilingual() {
    for (locale, source) in [
        (
            "en",
            "const signed[7] lo = i7.MIN\nconst unsigned[5] hi = u5.MAX\nmain {}",
        ),
        (
            "la",
            "fixum signatus[7] lo = i7.MIN\nfixum insignatus[5] hi = u5.MAX\nincipit {}",
        ),
    ] {
        let fixture = analyze(source, locale);
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
        let mut values = Vec::new();
        for item in &fixture.hir.as_ref().unwrap().items {
            if let radix_hir::HirItemKind::Constant(konst) = &item.kind {
                let value = crate::passes::statics::export_value(
                    &konst.value,
                    konst.ty,
                    &fixture.types,
                    &fixture.interner,
                );
                values.push(value);
            }
        }
        assert!(
            matches!(
                values.as_slice(),
                [
                    Some(crate::file_interface::InterfaceConstValue::Int(-64)),
                    Some(crate::file_interface::InterfaceConstValue::Int(31))
                ]
            ),
            "{values:?}"
        );
    }
}

#[test]
fn width_constant_all_float_members_typecheck() {
    for width in ["f16", "bf16", "f32", "f64"] {
        for member in ["MIN", "MAX", "INFINITY", "NEG_INFINITY", "NAN"] {
            let source = format!("fn value() → {width} {{ return {width}.{member} }}\nmain {{}}");
            let fixture = analyze(&source, "en");
            assert!(
                fixture.success(),
                "{width}.{member}: {:?}",
                fixture.diagnostics
            );
        }
    }
}

#[test]
fn width_constant_value_shadow_does_not_become_a_type() {
    for source in [
        "fn bad(signed i32) → signed { return i32.MAX }\nmain {}",
        "fn bad(signed i7) → signed { return i7.MAX }\nmain {}",
    ] {
        let fixture = analyze(source, "en");
        assert!(fixture.is_err());
        assert!(
            fixture
                .diagnostics
                .iter()
                .all(|e| e.diagnostic_id != Some(DiagnosticId::WidthConstantUnknown)),
            "{:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn width_constant_invalid_member_diagnostic() {
    for (locale, source) in [
        ("en", "fn bad() → i32 { return i32.NAN }\nmain {}"),
        ("en", "fn bad() → signed[7] { return i7.NAN }\nmain {}"),
        (
            "en",
            "fn bad() → unsigned[5] { return u5.NEG_INFINITY }\nmain {}",
        ),
        ("en", "fn bad() → u8 { return u8.NEG_INFINITY }\nmain {}"),
        (
            "en",
            "fn bad<unsigned U>(U x) → U { return U.NEG_INFINITY }\nmain {}",
        ),
        ("en", "fn bad<T>(T x) → T { return T.MAX }\nmain {}"),
        ("la", "functio bad() → i32 { redde i32.NAN }\nincipit {}"),
        (
            "la",
            "functio bad() → signatus[7] { redde i7.NAN }\nincipit {}",
        ),
        (
            "la",
            "functio bad() → insignatus[5] { redde u5.NEG_INFINITY }\nincipit {}",
        ),
        (
            "la",
            "functio bad() → u8 { redde u8.NEG_INFINITY }\nincipit {}",
        ),
        (
            "la",
            "functio bad<insignatus U>(U x) → U { redde U.NEG_INFINITY }\nincipit {}",
        ),
        ("la", "functio bad<T>(T x) → T { redde T.MAX }\nincipit {}"),
    ] {
        let member = source
            .split('.')
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap();
        let fixture = analyze(source, locale);
        let error = fixture
            .diagnostics
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::WidthConstantUnknown))
            .unwrap_or_else(|| panic!("{source}: {:?}", fixture.diagnostics));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            member
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "member" && a.value == member)
        );
    }
}

#[test]
fn width_constant_nonfinite_constants_and_copies() {
    for (locale, source) in [
        (
            "en",
            "const f32 a = f32.NAN\nconst f32 b = a\nconst f32 c = f32.INFINITY\nconst f32 d = c\nconst f32 e = f32.NEG_INFINITY\nconst f32 f = e\nmain {}",
        ),
        (
            "la",
            "fixum f32 a = f32.NAN\nfixum f32 b = a\nfixum f32 c = f32.INFINITY\nfixum f32 d = c\nfixum f32 e = f32.NEG_INFINITY\nfixum f32 f = e\nincipit {}",
        ),
    ] {
        let fixture = analyze(source, locale);
        assert!(fixture.success(), "{:?}", fixture.diagnostics);
        for item in &fixture.hir.as_ref().unwrap().items {
            if let radix_hir::HirItemKind::Constant(konst) = &item.kind {
                let expected = match fixture.interner.resolve(konst.name) {
                    "a" | "b" => f64::NAN.to_bits(),
                    "c" | "d" => f64::INFINITY.to_bits(),
                    "e" | "f" => f64::NEG_INFINITY.to_bits(),
                    _ => continue,
                };
                let Some(crate::file_interface::InterfaceConstValue::Float(value)) =
                    crate::passes::statics::export_value(
                        &konst.value,
                        konst.ty,
                        &fixture.types,
                        &fixture.interner,
                    )
                else {
                    panic!("missing exported float")
                };
                assert_eq!(value.to_bits(), expected, "{locale}");
            }
        }
    }
}

#[test]
fn width_constant_nonfinite_arithmetic_is_not_admitted() {
    let fixture = analyze(
        "const f32 a = f32.INFINITY\nconst f32 b = a + a\nmain {}",
        "en",
    );
    assert!(
        fixture.is_err(),
        "non-finite arithmetic must not bypass the finite guard"
    );
}

#[test]
fn width_constant_generic_local_specializes() {
    for (locale, source) in [
        (
            "en",
            "fn limit<signed I>(I x) → I { const I n = I.MAX\n const I copy = n\n return copy }\nfn value() → i32 { return limit<i32>(0) }\nmain {}",
        ),
        (
            "la",
            "functio limit<signatus I>(I x) → I { fixum I n = I.MAX\n fixum I copy = n\n redde copy }\nfunctio value() → i32 { redde limit<i32>(0) }\nincipit {}",
        ),
    ] {
        let mut fixture = analyze(source, locale);
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
        let mut hir = fixture.hir.take().unwrap();
        let mut lanes = fixture.radix_lanes.clone();
        let mut types = fixture.types.clone();
        let mut interner = fixture.interner.clone();
        let report = crate::passes::numeric_specialize::specialize(
            &mut hir,
            &fixture.resolver,
            &mut lanes,
            &mut types,
            &mut interner,
            &fixture.local_constant_facts,
        )
        .unwrap();
        let instance = report
            .instance_defs
            .first()
            .expect("specialized function")
            .1;
        let item = hir
            .items
            .iter()
            .find(|item| item.def_id == instance)
            .unwrap();
        let radix_hir::HirItemKind::Function(function) = &item.kind else {
            panic!("function")
        };
        let radix_hir::HirStatementKind::Local(local) =
            &function.body.as_ref().unwrap().statements[0].kind
        else {
            panic!("local")
        };
        assert!(matches!(
            local.init.as_ref().unwrap().kind,
            radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(2_147_483_647))
        ));
    }
}

#[test]
fn width_constant_generic_local_does_not_admit_runtime_values() {
    let fixture = analyze(
        "fn bad<signed I>(I x) → I { const I n = I.MAX + x\n return n }\nmain {}",
        "en",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::ConstantInitializerNotConstant)),
        "{:?}",
        fixture.diagnostics
    );
}

/// A deferred left operand must not hide a runtime read on the right: admission
/// evaluates both operands, and the runtime read keeps its own fault and span.
#[test]
fn width_constant_deferred_left_operand_does_not_hide_runtime_read() {
    for (locale, source) in [
        (
            "en",
            "fn bad<signed I>(I x) → I { const I n = I.MAX - I.MAX\n const I m = n + x\n return m }\nmain {}",
        ),
        (
            "la",
            "functio bad<signatus I>(I x) → I { fixum I n = I.MAX - I.MAX\n fixum I m = n + x\n redde m }\nincipit {}",
        ),
    ] {
        let fixture = analyze(source, locale);
        let error = fixture
            .diagnostics
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ConstantInitializerNotConstant))
            .unwrap_or_else(|| panic!("{locale}: {:#?}", fixture.diagnostics));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "x",
            "{locale}: the runtime operand is named"
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "name" && a.value == "m"),
            "{locale}: the reading local is named: {:?}",
            error.args
        );
    }
}

#[test]
fn width_constant_generic_float_local_specialized_values() {
    for locale in ["en", "la"] {
        for (width, marker) in [
            ("f16", radix_types::NumericWidth::F16),
            ("bf16", radix_types::NumericWidth::BF16),
            ("f32", radix_types::NumericWidth::F32),
            ("f64", radix_types::NumericWidth::F64),
        ] {
            for member in ["MIN", "MAX", "INFINITY", "NEG_INFINITY", "NAN"] {
                let source = if locale == "en" {
                    format!(
                        "fn limit<float F>(F x) → F {{ const F n = F.{member}\n return n }}\nfn value() → {width} {{ return limit<{width}>(0) }}\nmain {{}}"
                    )
                } else {
                    format!(
                        "functio limit<fractus F>(F x) → F {{ fixum F n = F.{member}\n redde n }}\nfunctio value() → {width} {{ redde limit<{width}>(0) }}\nincipit {{}}"
                    )
                };
                let mut fixture = analyze(&source, locale);
                assert!(
                    fixture.success(),
                    "{locale} {width}.{member}: {:?}",
                    fixture.diagnostics
                );
                let mut hir = fixture.hir.take().unwrap();
                let mut lanes = fixture.radix_lanes.clone();
                let mut types = fixture.types.clone();
                let mut interner = fixture.interner.clone();
                let report = crate::passes::numeric_specialize::specialize(
                    &mut hir,
                    &fixture.resolver,
                    &mut lanes,
                    &mut types,
                    &mut interner,
                    &fixture.local_constant_facts,
                )
                .unwrap();
                let instance = report
                    .instance_defs
                    .first()
                    .expect("specialized function")
                    .1;
                let item = hir
                    .items
                    .iter()
                    .find(|item| item.def_id == instance)
                    .unwrap();
                let radix_hir::HirItemKind::Function(function) = &item.kind else {
                    panic!("function")
                };
                let radix_hir::HirStatementKind::Local(local) =
                    &function.body.as_ref().unwrap().statements[0].kind
                else {
                    panic!("local")
                };
                let init = local.init.as_ref().unwrap();
                let radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Float(value)) =
                    &init.kind
                else {
                    panic!("{locale} {width}.{member}: {:?}", init.kind)
                };
                let Some(radix_types::numeric_width::WidthConstant::FloatBits(expected)) =
                    radix_types::numeric_width::width_constant(marker, member)
                else {
                    unreachable!()
                };
                assert_eq!(value.to_bits(), expected, "{locale} {width}.{member}");
                assert_eq!(init.ty, local.ty);
            }
        }
    }
}

#[test]
fn width_constant_generic_unsigned_local_specialized_values() {
    for (locale, function, main) in [("en", "fn", "main"), ("la", "functio", "incipit")] {
        let (constraint, konst, ret) = if locale == "en" {
            ("unsigned", "const", "return")
        } else {
            ("insignatus", "fixum", "redde")
        };
        let narrow = if locale == "en" {
            "unsigned[5]"
        } else {
            "insignatus[5]"
        };
        for (width, expected) in [(narrow, 31), ("u64", u64::MAX)] {
            let source = format!(
                "{function} limit<{constraint} U>(U x) → U {{ {konst} U n = U.MAX\n {ret} n }}\n{function} value() → {width} {{ {ret} limit<{width}>(0) }}\n{main} {{}}"
            );
            let mut fixture = analyze(&source, locale);
            assert!(
                fixture.success(),
                "{locale} {width}: {:?}",
                fixture.diagnostics
            );
            let mut hir = fixture.hir.take().unwrap();
            let mut lanes = fixture.radix_lanes.clone();
            let mut types = fixture.types.clone();
            let mut interner = fixture.interner.clone();
            let report = crate::passes::numeric_specialize::specialize(
                &mut hir,
                &fixture.resolver,
                &mut lanes,
                &mut types,
                &mut interner,
                &fixture.local_constant_facts,
            )
            .unwrap();
            let instance = report.instance_defs.first().unwrap().1;
            let item = hir
                .items
                .iter()
                .find(|item| item.def_id == instance)
                .unwrap();
            let radix_hir::HirItemKind::Function(function) = &item.kind else {
                panic!("function")
            };
            let radix_hir::HirStatementKind::Local(local) =
                &function.body.as_ref().unwrap().statements[0].kind
            else {
                panic!("local")
            };
            let init = local.init.as_ref().unwrap();
            assert!(
                matches!(init.kind, radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) if value == expected),
                "{locale} {width}: {:?}",
                init.kind
            );
            assert_eq!(init.ty, local.ty);
        }
    }
}

#[test]
fn width_constant_nonfinite_checked_store_is_not_admitted() {
    for source in [
        "const trapping<f32> a = f32.INFINITY\nmain {}",
        "const saturating<f32> a = f32.NAN\nmain {}",
    ] {
        let fixture = analyze(source, "en");
        assert!(fixture.is_err(), "checked store accepted: {source}");
    }
}

#[test]
fn width_constant_alias_endpoints_export_bilingual() {
    use crate::file_interface::InterfaceConstValue;
    for (locale, source) in [
        (
            "en",
            "const signed low = signed.MIN\nconst float high = float.MAX\nmain {}",
        ),
        (
            "la",
            "fixum signatus low = signatus.MIN\nfixum fractus high = fractus.MAX\nincipit {}",
        ),
    ] {
        let fixture = analyze(source, locale);
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
        let values: Vec<_> = fixture
            .hir
            .as_ref()
            .unwrap()
            .items
            .iter()
            .filter_map(|item| {
                let radix_hir::HirItemKind::Constant(constant) = &item.kind else {
                    return None;
                };
                Some((
                    constant
                        .ty
                        .and_then(|ty| radix_types::effective_width(&fixture.types, ty))
                        .unwrap(),
                    crate::passes::statics::export_value(
                        &constant.value,
                        constant.ty,
                        &fixture.types,
                        &fixture.interner,
                    )
                    .unwrap(),
                ))
            })
            .collect();
        assert_eq!(
            values,
            [
                (
                    radix_types::NumericWidth::I64,
                    InterfaceConstValue::Int(i128::from(i64::MIN))
                ),
                (
                    radix_types::NumericWidth::F64,
                    InterfaceConstValue::Float(f64::MAX)
                ),
            ]
        );
    }
}
