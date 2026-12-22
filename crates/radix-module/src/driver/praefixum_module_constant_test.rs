//! A top-level `fixum T X = praefixum { … }` is evaluated at build time (st1
//! R1/R2).
//!
//! Contract: the body runs on the MIR runner, the literal replaces the
//! initializer, constants that read it fold after it, and a `_` type slot
//! takes its type from the body's `redde`.
#![cfg(feature = "mir-clif")]

use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use crate::hir::visit::HirVisitor;
use crate::hir::{HirExpression, HirExpressionKind, HirItemKind, HirLiteral};

fn analyze_ok(source: &str) -> AnalyzedModule {
    let session = Session::new(Config::default().with_latin_locale().with_dev_locale_root());
    analyze_source(&session, "module_constant.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"))
}

fn int_of(unit: &AnalyzedModule, name: &str) -> u64 {
    unit.hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if unit.interner.resolve(konst.name) == name => match &konst.value.kind {
                HirExpressionKind::Literal(HirLiteral::Int(v)) => Some(*v),
                other => panic!("expected signed literal for {name}, got {other:?}"),
            },
            _ => None,
        })
        .unwrap_or_else(|| panic!("constant {name} not found"))
}

const HELPER: &str = "functio septem() → signatus {\n    redde 7\n}\n";

fn analyze_english_ok(source: &str) -> AnalyzedModule {
    let session = Session::new(Config::default().with_dev_locale_root());
    analyze_source(&session, "module_constant.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"))
}

fn assert_fhir_loads(unit: &AnalyzedModule) {
    let artifact = crate::hir::serialize::from_analyzed(unit, "test", "module_constant.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("encode HIR artifact");
    crate::hir::artifact::load_hir_sexp(&bytes).expect("FHIR validation and load");
}

#[test]
fn folded_module_constant_retains_implied_range_node_for_authored_body_and_loads_in_fhir() {
    let unit = analyze_english_ok(
        "const signed TOTAL = comptime {\n    mut signed total ← 0\n    for exclusive 5 let i {\n        total ← total + i\n    }\n    return total\n}\nmain {\n    print TOTAL\n}\n",
    );
    assert_eq!(int_of(&unit, "TOTAL"), 10);
    let authored = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(constant) if unit.interner.resolve(constant.name) == "TOTAL" => {
                constant.statica.as_ref()?.authored.as_deref()
            }
            _ => None,
        })
        .expect("retained authored body");
    struct FindImpliedRange {
        found: bool,
    }
    impl HirVisitor for FindImpliedRange {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Range { implied_start: true, .. }) {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut range = FindImpliedRange { found: false };
    range.visit_expr(authored);
    assert!(range.found, "authored range retains its implied-start node flag");
    assert_fhir_loads(&unit);
    // End to end: re-emitting the folded unit must print the retained authored
    // body's implied-range loop head (`for exclusive 5` in the en surface),
    // never the folded literal's would-be explicit zero-start range (`0 ‥ 5`).
    #[cfg(feature = "hir-faber")]
    {
        let pack = crate::driver::default_code_pack(&Config::default().with_dev_locale_root())
            .expect("default en reader pack loads");
        let surface = crate::locale::KeywordSurface::new(&pack);
        let crate::Output::Faber(output) =
            crate::codegen::generate_from_analyzed(crate::codegen::Target::HirFaber, &unit, &surface)
                .expect("folded unit re-emits as Faber source")
        else {
            panic!("expected Faber output");
        };
        assert!(
            output.code.contains("for exclusive 5"),
            "folded module constant re-emits the authored implied-range loop head, got:\n{}",
            output.code
        );
        assert!(
            !output.code.contains("‥ 5"),
            "implied range must not degrade to an explicit zero-start range, got:\n{}",
            output.code
        );
    }
}

#[test]
fn folded_ranges_preserve_implied_and_explicit_zero_origins() {
    let unit = analyze_english_ok(
        "const signed TOTAL = comptime {\n    mut signed total ← 0\n    for exclusive -3 let i {\n        total ← total + 100\n    }\n    for range 0 ‥ -3 let i {\n        total ← total + 1\n    }\n    return total\n}\nmain {\n    print TOTAL\n}\n",
    );
    assert_eq!(int_of(&unit, "TOTAL"), 3);
    let authored = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(constant) if unit.interner.resolve(constant.name) == "TOTAL" => {
                constant.statica.as_ref()?.authored.as_deref()
            }
            _ => None,
        })
        .expect("retained authored body");
    #[derive(Default)]
    struct Ranges(Vec<bool>);
    impl HirVisitor for Ranges {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Range { implied_start, .. } = &expr.kind {
                self.0.push(*implied_start);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ranges = Ranges::default();
    ranges.visit_expr(authored);
    assert_eq!(ranges.0, [true, false]);
    assert_fhir_loads(&unit);
    #[cfg(feature = "hir-faber")]
    {
        let pack = crate::driver::default_code_pack(&Config::default().with_dev_locale_root())
            .expect("default en reader pack loads");
        let surface = crate::locale::KeywordSurface::new(&pack);
        let crate::Output::Faber(output) =
            crate::codegen::generate_from_analyzed(crate::codegen::Target::HirFaber, &unit, &surface)
                .expect("folded unit re-emits as Faber source")
        else {
            panic!("expected Faber output");
        };
        assert!(output.code.contains("for exclusive -3"), "{}", output.code);
        assert!(output.code.contains("for range 0 ‥ -3"), "{}", output.code);
    }
}

#[test]
fn folded_implied_reductions_keep_authored_origins() {
    let unit = analyze_english_ok(
        "const signed TOTAL = comptime {\n    let signed absent ← reduce via sum inclusive -3\n    let signed zero ← reduce via sum inclusive 0 let i {\n        return i + 1\n    }\n    return absent + zero\n}\nmain {\n    print TOTAL\n}\n",
    );
    assert_eq!(int_of(&unit, "TOTAL"), 1);
    let authored = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(constant) if unit.interner.resolve(constant.name) == "TOTAL" => {
                constant.statica.as_ref()?.authored.as_deref()
            }
            _ => None,
        })
        .expect("retained authored body");
    #[derive(Default)]
    struct Ranges(Vec<bool>);
    impl HirVisitor for Ranges {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Range { implied_start, .. } = &expr.kind {
                self.0.push(*implied_start);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ranges = Ranges::default();
    ranges.visit_expr(authored);
    assert_eq!(ranges.0, [true, true]);
    assert_fhir_loads(&unit);
    // End to end: the reduction heads' authored implied bounds (`inclusive N`)
    // survive re-emission of the folded unit instead of degrading to explicit
    // `0 ‥ N` ranges.
    #[cfg(feature = "hir-faber")]
    {
        let pack = crate::driver::default_code_pack(&Config::default().with_dev_locale_root())
            .expect("default en reader pack loads");
        let surface = crate::locale::KeywordSurface::new(&pack);
        let crate::Output::Faber(output) =
            crate::codegen::generate_from_analyzed(crate::codegen::Target::HirFaber, &unit, &surface)
                .expect("folded unit re-emits as Faber source")
        else {
            panic!("expected Faber output");
        };
        assert!(
            output.code.contains("inclusive (-3)") && output.code.contains("inclusive 0"),
            "folded module constant re-emits the authored implied reduction bounds, got:\n{}",
            output.code
        );
        assert!(
            !output.code.contains("‥"),
            "implied reduction bounds must not degrade to explicit ranges, got:\n{}",
            output.code
        );
    }
}

#[test]
fn const_comptime_evaluates_at_build_time() {
    let unit = analyze_ok(&format!(
        "{HELPER}fixum signatus Z = praefixum {{\n    redde septem() + 1\n}}\nincipit {{\n    nota Z\n}}\n"
    ));
    assert_eq!(int_of(&unit, "Z"), 8);
}

#[test]
fn underscore_takes_its_type_from_the_body() {
    let unit = analyze_ok(&format!(
        "{HELPER}fixum _ Z = praefixum {{\n    redde septem() + 1\n}}\nincipit {{\n    nota Z\n}}\n"
    ));
    assert_eq!(int_of(&unit, "Z"), 8);
}

#[test]
fn dependent_constants_fold_after_the_evaluated_constant() {
    let unit = analyze_ok(&format!(
        "{HELPER}fixum signatus Z = praefixum {{\n    redde septem()\n}}\nfixum signatus D = Z * 2\nfixum signatus E = D + Z\nincipit {{\n    nota E\n}}\n"
    ));
    assert_eq!(int_of(&unit, "D"), 14);
    assert_eq!(int_of(&unit, "E"), 21);
}

#[test]
fn praefixum_policy_float_materializes_module_values() {
    let unit = analyze_english_ok(
        "const saturating<f32> HIGH = comptime { return 1.0 }\nconst saturating<f64, 0.0 … 1.0> RANGED = comptime { return 1.0 }\nconst f64 POS = comptime { return ∞ }\nconst f64 NEG = comptime { return -∞ }\nmain {}\n",
    );
    for (name, expected) in [("HIGH", 1.0), ("RANGED", 1.0)] {
        let value = unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Constant(c) if unit.interner.resolve(c.name) == name => Some(&c.value),
                _ => None,
            })
            .expect(name);
        assert!(
            matches!(value.kind, HirExpressionKind::Literal(HirLiteral::Float(v)) if v == expected),
            "{name}: {value:?}"
        );
    }
    for (name, negative) in [("POS", false), ("NEG", true)] {
        let value = unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Constant(c) if unit.interner.resolve(c.name) == name => Some(&c.value),
                _ => None,
            })
            .expect(name);
        if negative {
            assert!(
                matches!(&value.kind, HirExpressionKind::Unary(crate::hir::HirUnOp::Neg, inner) if matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Infinity))),
                "{value:?}"
            );
        } else {
            assert!(
                matches!(value.kind, HirExpressionKind::Literal(HirLiteral::Infinity)),
                "{value:?}"
            );
        }
    }
}
