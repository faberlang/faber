#![cfg(feature = "private-tests")]
//! Witness-time evaluation of width-dependent local constants: admission
//! defers them quietly, and specialization re-evaluates them with the concrete
//! width before an instance is published.

use crate::passes::numeric_specialize::specialize_with_options_and_locale;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::HirVisitor;
use radix_hir::{HirExpressionKind, HirItemKind, HirLiteral};
use radix_target::Target;

fn config(locale: &str) -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
            locale,
        ))
        .unwrap(),
    );
    config
}

/// Admit the fixture's marked locals, then specialize with those facts.
fn specialize(fixture: &AnalyzedFixture) -> Result<usize, Vec<crate::SemanticError>> {
    let mut hir = fixture.result.hir.clone().unwrap();
    let mut interner = fixture.interner.clone();
    let facts = &fixture.result.local_constant_facts;
    let deferred = facts.iter().filter(|fact| fact.deferred).count();
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types.clone();
    specialize_with_options_and_locale(
        &mut hir,
        &fixture.result.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
        false,
        false,
        false,
        None,
        facts,
    )?;
    Ok(deferred)
}

#[test]
fn width_constant_deferred_local_arithmetic_specializes() {
    for (locale, source, max) in [
        (
            "en",
            "fn limit<signed I>(I x) → I { const I n = I.MAX\n const I m = n - n\n return m }\nfn value() → i32 { return limit<i32>(0) }\nmain {}",
            2_147_483_647_i128,
        ),
        (
            "la",
            "functio limit<signatus I>(I x) → I { fixum I n = I.MAX\n fixum I m = n - n\n redde m }\nfunctio value() → i32 { redde limit<i32>(0) }\nincipit {}",
            2_147_483_647_i128,
        ),
    ] {
        let fixture = analyze_source_with_config(source, config(locale));
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
        let deferred = specialize(&fixture).unwrap_or_else(|errors| panic!("{locale}: {errors:?}"));
        assert_eq!(
            deferred, 2,
            "{locale}: the member and arithmetic need a witness"
        );
        let literals = instance_local_literals(&fixture, "limit__");
        assert_eq!(
            literals,
            vec![max, 0],
            "{locale}: folded member then arithmetic"
        );
    }
}

/// Literals of the instance's locals in source order, read from a fresh copy
/// of the module after the same specialization the driver runs.
fn instance_local_literals(fixture: &AnalyzedFixture, template: &str) -> Vec<i128> {
    // The specialization under test publishes into a copy of the module; the
    // instance is named by the template's name plus its width suffix.
    let mut hir = fixture.result.hir.clone().unwrap();
    let mut interner = fixture.interner.clone();
    let facts = &fixture.result.local_constant_facts;
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types.clone();
    specialize_with_options_and_locale(
        &mut hir,
        &fixture.result.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
        false,
        false,
        false,
        None,
        facts,
    )
    .unwrap();
    let item = hir
        .items
        .iter()
        .find(|item| matches!(&item.kind, HirItemKind::Function(f) if interner.resolve(f.name).starts_with(template)))
        .expect("instance");
    let HirItemKind::Function(function) = &item.kind else {
        panic!("function")
    };
    struct Locals<'a> {
        ids: &'a radix_lexer::Interner,
        found: Vec<(String, i128)>,
    }
    impl HirVisitor for Locals<'_> {
        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if let Some(init) = &local.init
                && let HirExpressionKind::Literal(HirLiteral::Int(v)) = &init.kind
            {
                self.found
                    .push((self.ids.resolve(local.name).to_owned(), i128::from(*v)));
            }
            radix_hir::visit::walk_local(self, local);
        }
    }
    let mut locals = Locals {
        ids: &interner,
        found: Vec::new(),
    };
    locals.visit_function(function);
    locals.found.into_iter().map(|(_, v)| v).collect()
}

#[test]
fn width_constant_local_chain_without_member_node_folds() {
    for (locale, source) in [
        (
            "en",
            "fn chain<signed I>(I x) → I { const I n = I.MAX\n const I m = n - n\n const I p = m + 1\n const I r = p - 1\n return r }\nfn value() → i64 { return chain<i64>(0) }\nmain {}",
        ),
        (
            "la",
            "functio chain<signatus I>(I x) → I { fixum I n = I.MAX\n fixum I m = n - n\n fixum I p = m + 1\n fixum I r = p - 1\n redde r }\nfunctio value() → i64 { redde chain<i64>(0) }\nincipit {}",
        ),
    ] {
        let fixture = analyze_source_with_config(source, config(locale));
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
        let deferred = specialize(&fixture).unwrap_or_else(|errors| panic!("{locale}: {errors:?}"));
        assert_eq!(deferred, 4, "{locale}: the whole chain needs a witness");
        let literals = instance_local_literals(&fixture, "chain__");
        assert_eq!(
            literals,
            vec![i128::from(i64::MAX), 0, 1, 0],
            "{locale}: the whole chain folds from the witness"
        );
    }
}

#[test]
fn width_constant_witness_time_faults_keep_their_diagnostics() {
    // `I.MAX + 1` overflows the `i32` slot: the instance store gate names the
    // slot, the local evaluator names the arithmetic; either semantic fault
    // with the initializer's span is the preserved witness-time refusal.
    let overflow = [
        DiagnosticId::ConstantArithmeticOverflow,
        DiagnosticId::StoreConstantOutOfRange,
    ];
    for (locale, source, body, issues) in [
        (
            "en",
            "fn bad<signed I>(I x) → I { const I n = I.MAX + 1\n return n }\nfn value() → i32 { return bad<i32>(0) }\nmain {}",
            "I.MAX + 1",
            &overflow[..],
        ),
        (
            "la",
            "functio bad<signatus I>(I x) → I { fixum I n = I.MAX + 1\n redde n }\nfunctio value() → i32 { redde bad<i32>(0) }\nincipit {}",
            "I.MAX + 1",
            &overflow[..],
        ),
        (
            "en",
            "fn bad<signed I>(I x) → I { const I z = I.MAX - I.MAX\n const I n = I.MAX / z\n return n }\nfn value() → i32 { return bad<i32>(0) }\nmain {}",
            "I.MAX / z",
            &[DiagnosticId::ConstantDivisionByZero][..],
        ),
    ] {
        let fixture = analyze_source_with_config(&source, config(locale));
        assert!(
            fixture.success(),
            "{locale}: admission defers `{body}`: {:?}",
            fixture.diagnostics
        );
        let Err(errors) = specialize(&fixture) else {
            panic!("{locale}: `{body}` must fail with the witness")
        };
        let error = errors
            .iter()
            .find(|e| e.diagnostic_id.is_some_and(|id| issues.contains(&id)))
            .unwrap_or_else(|| panic!("{locale}: {issues:?} in {errors:?}"));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            body,
            "{locale}: the fault names the initializer's span"
        );
        if error.diagnostic_id == Some(DiagnosticId::ConstantDivisionByZero) {
            assert!(
                error
                    .args
                    .iter()
                    .any(|a| a.name == "name" && a.value == "n"),
                "{locale}: the local is named: {:?}",
                error.args
            );
        }
    }
}

#[test]
fn width_constant_every_specialize_entry_point_requires_the_owning_facts() {
    // `I.MAX + 1` overflows the `i32` slot. The plain wrappers must run the same
    // witness gate as the driver route, so a caller cannot publish the instance
    // without handing in the owning unit's admission facts.
    let source = "fn bad<signed I>(I x) → I { const I n = I.MAX + 1\n return n }\nfn value() → i32 { return bad<i32>(0) }\nmain {}";
    let fixture = analyze_source_with_config(source, config("en"));
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let facts = &fixture.result.local_constant_facts;
    assert_eq!(
        facts.iter().filter(|fact| fact.deferred).count(),
        1,
        "the arithmetic local waits for its witness"
    );
    let overflow = [
        DiagnosticId::ConstantArithmeticOverflow,
        DiagnosticId::StoreConstantOutOfRange,
    ];
    let mut routes: Vec<(
        &str,
        Box<dyn Fn() -> Result<usize, Vec<crate::SemanticError>>>,
    )> = Vec::new();
    routes.push((
        "specialize",
        Box::new(|| {
            let mut hir = fixture.result.hir.clone().unwrap();
            crate::passes::numeric_specialize::specialize(
                &mut hir,
                &fixture.result.resolver,
                &mut fixture.result.radix_lanes.clone(),
                &mut fixture.result.types.clone(),
                &mut fixture.interner.clone(),
                facts,
            )?;
            Ok(hir.items.len())
        }),
    ));
    routes.push((
        "specialize_with_kernels",
        Box::new(|| {
            let mut hir = fixture.result.hir.clone().unwrap();
            crate::passes::numeric_specialize::specialize_with_kernels(
                &mut hir,
                &fixture.result.resolver,
                &mut fixture.result.radix_lanes.clone(),
                &mut fixture.result.types.clone(),
                &mut fixture.interner.clone(),
                false,
                facts,
            )?;
            Ok(hir.items.len())
        }),
    ));
    routes.push((
        "specialize_with_options",
        Box::new(|| {
            let mut hir = fixture.result.hir.clone().unwrap();
            crate::passes::numeric_specialize::specialize_with_options(
                &mut hir,
                &fixture.result.resolver,
                &mut fixture.result.radix_lanes.clone(),
                &mut fixture.result.types.clone(),
                &mut fixture.interner.clone(),
                false,
                true,
                true,
                facts,
            )?;
            Ok(hir.items.len())
        }),
    ));
    routes.push((
        "specialize_with_options_and_locale",
        Box::new(|| {
            let mut hir = fixture.result.hir.clone().unwrap();
            crate::passes::numeric_specialize::specialize_with_options_and_locale(
                &mut hir,
                &fixture.result.resolver,
                &mut fixture.result.radix_lanes.clone(),
                &mut fixture.result.types.clone(),
                &mut fixture.interner.clone(),
                false,
                true,
                true,
                None,
                facts,
            )?;
            Ok(hir.items.len())
        }),
    ));
    assert_eq!(routes.len(), 4);
    for (route, run) in routes {
        let Err(errors) = run() else {
            panic!("{route}: must refuse the witness-time overflow")
        };
        let error = errors
            .iter()
            .find(|e| e.diagnostic_id.is_some_and(|id| overflow.contains(&id)))
            .unwrap_or_else(|| panic!("{route}: {errors:?}"));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "I.MAX + 1",
            "{route}: the fault names the initializer's span"
        );
    }
}

#[test]
fn width_constant_corpus_cases_reject_witness_fault() {
    for (locale, case) in [
        (
            "en",
            include_str!(
                "../../../../corpus/behavior/width-constant/en-reject-witness-divide/main.fab"
            ),
        ),
        (
            "la",
            include_str!(
                "../../../../corpus/behavior/width-constant/la-reject-witness-divide/main.fab"
            ),
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let fixture = analyze_source_with_config(source, config(locale));
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
        let errors = specialize(&fixture).expect_err("the witness exposes division by zero");
        let error = errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ConstantDivisionByZero))
            .unwrap_or_else(|| panic!("{locale}: {errors:?}"));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "I.MAX / zero"
        );
    }
}

#[test]
fn width_constant_known_zero_divisor_is_rejected_at_admission() {
    let source = "fn bad<signed I>(I x) → I { const I zero = 0\n const I n = I.MAX / zero\n return n }\nmain {}";
    let fixture = analyze_source_with_config(source, config("en"));
    let error = fixture
        .diagnostics
        .iter()
        .find(|e| e.diagnostic_id == Some(DiagnosticId::ConstantDivisionByZero))
        .unwrap_or_else(|| panic!("{:?}", fixture.diagnostics));
    assert_eq!(
        &source[error.span.start as usize..error.span.end as usize],
        "I.MAX / zero"
    );
}

#[test]
fn width_constant_two_instances_have_unique_literal_child_ids() {
    let fixture = analyze_source_with_config(
        r#"
fn delta<signed I>(I x) → I {
    const I maximum = I.MAX
    const I negative = maximum - maximum - 1
    return negative
}
fn small() → i32 { return delta<i32>(0) }
fn large() → i64 { return delta<i64>(0) }
main {}
"#,
        config("en"),
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let mut hir = fixture.result.hir.clone().unwrap();
    let report = specialize_with_options_and_locale(
        &mut hir,
        &fixture.result.resolver,
        &mut fixture.result.radix_lanes.clone(),
        &mut fixture.result.types.clone(),
        &mut fixture.interner.clone(),
        false,
        false,
        false,
        None,
        &fixture.result.local_constant_facts,
    )
    .unwrap();
    assert_eq!(report.instance_defs.len(), 2);
    #[derive(Default)]
    struct NodeIds(handroll::FxHashSet<radix_hir::HirId>);
    impl HirVisitor for NodeIds {
        fn visit_item(&mut self, item: &radix_hir::HirItem) {
            assert!(self.0.insert(item.id), "duplicate item ID {:?}", item.id);
            radix_hir::visit::walk_item(self, item);
        }
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            assert!(
                self.0.insert(stmt.id),
                "duplicate statement ID {:?}",
                stmt.id
            );
            radix_hir::visit::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            assert!(
                self.0.insert(expr.id),
                "duplicate expression ID {:?}",
                expr.id
            );
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ids = NodeIds::default();
    // Each instance has a folded negative literal (a new positive child).
    for (_, instance) in &report.instance_defs {
        let item = hir
            .items
            .iter()
            .find(|item| item.def_id == *instance)
            .unwrap();
        let HirItemKind::Function(function) = &item.kind else {
            panic!("function")
        };
        let stmt = &function.body.as_ref().unwrap().statements[1];
        let radix_hir::HirStatementKind::Local(local) = &stmt.kind else {
            panic!("local")
        };
        let init = local.init.as_ref().unwrap();
        let HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) = &init.kind else {
            panic!("{:?}", init.kind)
        };
        assert!(matches!(
            inner.kind,
            HirExpressionKind::Literal(HirLiteral::Int(1))
        ));
        assert_eq!(init.ty, local.ty);
        ids.visit_item(item);
    }
}

#[test]
fn width_constant_witness_float_arithmetic_cannot_make_infinity() {
    for width in ["f16", "bf16", "f32", "f64"] {
        let source = format!(
            "fn bad<float F>(F x) → F {{ const F n = F.MAX + F.MAX\n return n }}\nfn call({width} x) → {width} {{ return bad(x) }}\nmain {{}}"
        );
        let fixture = analyze_source_with_config(&source, config("en"));
        assert!(fixture.success(), "{width}: {:?}", fixture.diagnostics);
        let errors = specialize(&fixture).expect_err("the float witness overflows");
        let error = errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ConstantArithmeticOverflow))
            .unwrap_or_else(|| panic!("{width}: {errors:?}"));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "F.MAX + F.MAX"
        );
    }
}

#[test]
fn width_constant_semantic_air_gate_checks_before_unroll() {
    let mut passes = config("en");
    passes.target = Target::MirClif;
    let source = r#"
@ radix lane "air"
fn limit<signed I>(I x) → I {
    const I zero = I.MAX - I.MAX
    const I value = I.MAX / zero
    return value
}
main { print limit<i32>(0) }
"#;
    let fixture = analyze_source_with_config(source, passes);
    let errors = &fixture.diagnostics;
    let error = errors
        .iter()
        .find(|error| error.diagnostic_id == Some(DiagnosticId::ConstantDivisionByZero))
        .unwrap_or_else(|| panic!("{errors:?}"));
    assert_eq!(
        &source[error.span.start as usize..error.span.end as usize],
        "I.MAX / zero"
    );
}
