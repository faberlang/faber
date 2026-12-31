//! A block-level `fixum T x = praefixum { … }` is evaluated at build time
//! (st1 R6/R7).
//!
//! Contract: the body runs on the Cranelift JIT, the literal replaces the local's
//! initializer wherever the local sits (function, method, entry, inside a
//! callee reached by another constant), nested sites run innermost first, a
//! failing body is SEM064 `praefixum_failed` naming the local, and Faber
//! re-emission keeps the authored body.
#![cfg(feature = "mir-clif")]

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use crate::hir::visit::HirVisitor;
use crate::hir::{HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirLocal};
use radix_diagnostics::{Diagnostic, DiagnosticId};

fn analyze_with(config: Config, source: &str) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let session = Session::new(config.with_dev_locale_root());
    analyze_source(
        &session,
        "praefixum_local.fab",
        source,
        AnalyzeRequest::default(),
    )
}

fn analyze_ok(source: &str) -> AnalyzedModule {
    analyze_with(Config::default().with_latin_locale(), source)
        .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"))
}

/// Every block-level local with an initializer, by name.
fn local_inits(unit: &AnalyzedModule) -> Vec<(String, HirExpression)> {
    struct Collect<'a> {
        unit: &'a AnalyzedModule,
        found: Vec<(String, HirExpression)>,
    }
    impl HirVisitor for Collect<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            if let Some(init) = &local.init {
                self.found.push((
                    self.unit.interner.resolve(local.name).to_owned(),
                    init.clone(),
                ));
            }
            radix_hir::visit::walk_local(self, local);
        }
    }
    let mut collect = Collect {
        unit,
        found: Vec::new(),
    };
    collect.visit_program(&unit.hir);
    collect.found
}

fn local_int(unit: &AnalyzedModule, name: &str) -> u64 {
    let inits = local_inits(unit);
    let (_, init) = inits
        .iter()
        .find(|(found, _)| found == name)
        .unwrap_or_else(|| panic!("local {name} not found"));
    match &init.kind {
        HirExpressionKind::Literal(HirLiteral::Int(v)) => *v,
        other => panic!("expected signed literal for {name}, got {other:?}"),
    }
}

fn rejection(source: &str, id: DiagnosticId) -> Diagnostic {
    let diagnostics = match analyze_with(Config::default().with_latin_locale(), source) {
        Ok(unit) => panic!(
            "expected {id:?}, analysis succeeded: {:?}",
            unit.diagnostics
        ),
        Err(diagnostics) => diagnostics,
    };
    diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(id))
        .cloned()
        .unwrap_or_else(|| panic!("expected {id:?} ({}), got {diagnostics:?}", id.code()))
}

const HELPER: &str = "functio septem() → signatus {\n    redde 7\n}\n";

fn analyze_english_ok(source: &str) -> AnalyzedModule {
    let session = Session::new(Config::default().with_dev_locale_root());
    analyze_source(
        &session,
        "praefixum_local.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"))
}

fn assert_fhir_loads(unit: &AnalyzedModule) {
    let artifact = crate::hir::serialize::from_analyzed(unit, "test", "praefixum_local.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("encode HIR artifact");
    crate::hir::artifact::load_hir_sexp(&bytes).expect("FHIR validation and load");
}

#[test]
fn folded_local_prunes_implied_range_from_live_hir_and_loads_in_fhir() {
    let unit = analyze_english_ok(
        "main {\n    const signed result = comptime {\n        mut signed total ← 0\n        for exclusive 5 let i {\n            total ← total + i\n        }\n        return total\n    }\n    assert result ≡ 10\n}\n",
    );
    assert_eq!(local_int(&unit, "result"), 10);
    struct ImpliedRanges(usize);
    impl radix_hir::visit::HirVisitor for ImpliedRanges {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                &expr.kind,
                HirExpressionKind::Range {
                    implied_start: true,
                    ..
                }
            ) {
                self.0 += 1;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ranges = ImpliedRanges(0);
    ranges.visit_program(&unit.hir);
    assert_eq!(ranges.0, 0);
    assert_fhir_loads(&unit);
}

#[test]
fn entry_local_evaluates_through_a_callee() {
    let unit = analyze_ok(&format!(
        "{HELPER}incipit {{\n    fixum signatus x = praefixum {{\n        redde septem()\n    }}\n    nota x\n}}\n"
    ));
    assert_eq!(local_int(&unit, "x"), 7);
}

#[test]
fn underscore_local_takes_its_type_from_the_body() {
    let unit = analyze_ok(&format!(
        "{HELPER}incipit {{\n    fixum _ x = praefixum {{\n        redde septem() + 1\n    }}\n    nota x\n}}\n"
    ));
    assert_eq!(local_int(&unit, "x"), 8);
}

#[test]
fn local_reads_a_module_constant_evaluated_before_it() {
    let unit = analyze_ok(
        "fixum signatus LIMES = praefixum {\n    redde 6\n}\n\
         incipit {\n    fixum signatus a = praefixum {\n        redde LIMES * 2\n    }\n    nota a\n}\n",
    );
    assert_eq!(local_int(&unit, "a"), 12);
}

#[test]
fn nested_sites_run_innermost_first() {
    let unit = analyze_ok(
        "incipit {\n    fixum signatus a = praefixum {\n        fixum signatus b = praefixum {\n            redde 2\n        }\n        redde b + 1\n    }\n    nota a\n}\n",
    );
    assert_eq!(local_int(&unit, "a"), 3);
}

#[test]
fn method_local_is_evaluated_and_does_not_block_other_sites() {
    let unit = analyze_ok(
        "genus Cista {\n    varia signatus n\n    functio ter() → signatus {\n        fixum signatus t = praefixum {\n            redde 3\n        }\n        redde ego.n * t\n    }\n}\n\
         fixum signatus Z = praefixum {\n    redde 4\n}\n\
         incipit {\n    nota Z\n}\n",
    );
    assert_eq!(local_int(&unit, "t"), 3);
}

#[test]
fn constant_that_calls_a_function_holding_a_local_site_sees_it_evaluated() {
    let unit = analyze_ok(
        "fixum signatus SUMMA = praefixum {\n    redde ima()\n}\n\
         functio ima() → signatus {\n    fixum signatus k = praefixum {\n        redde 4\n    }\n    redde k * 2\n}\n\
         incipit {\n    nota SUMMA\n}\n",
    );
    assert_eq!(local_int(&unit, "k"), 4);
    let value = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if unit.interner.resolve(konst.name) == "SUMMA" => {
                Some(konst.value.clone())
            }
            _ => None,
        })
        .expect("SUMMA");
    assert!(matches!(
        value.kind,
        HirExpressionKind::Literal(HirLiteral::Int(8))
    ));
}

#[test]
fn compile_time_local_may_read_an_evaluated_local_through_a_plain_constant() {
    let unit = analyze_ok(
        "incipit {\n    fixum signatus a = praefixum {\n        redde 2\n    }\n    fixum signatus b = a + 1\n    nota b\n}\n",
    );
    assert_eq!(local_int(&unit, "a"), 2);
}

#[test]
fn panic_in_a_local_body_is_a_build_error_naming_the_local() {
    let diagnostic = rejection(
        "incipit {\n    fixum signatus z = praefixum {\n        mori \"limes excessus\"\n    }\n    nota z\n}\n",
        DiagnosticId::ComptimeFailed,
    );
    let arg = |name: &str| {
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str())
    };
    assert_eq!(arg("message"), Some("limes excessus"));
    assert_eq!(arg("name"), Some("z"));
}

#[test]
fn faber_reemission_keeps_the_authored_local_body() {
    let unit = analyze_with(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFaber),
        "incipit {\n    fixum signatus n = praefixum {\n        redde 2 + 2\n    }\n    nota n\n}\n",
    )
    .expect("analysis");
    let inits = local_inits(&unit);
    let (_, init) = inits.iter().find(|(name, _)| name == "n").expect("local n");
    assert!(matches!(init.kind, HirExpressionKind::Comptime(_)));
}

#[test]
fn reemit_keeps_the_local_body_even_under_a_default_target_session() {
    // The roundtrip lane (and any other caller) hands `reemit_faber` a default
    // session; the evaluating targets would print the literal in the body's
    // place, because a block-level constant keeps no authored copy.
    let session = Session::new(Config::default().with_latin_locale().with_dev_locale_root());
    let result = crate::reemit_faber(
        &session,
        &crate::locale::latin_locale_pack(),
        "praefixum_local.fab",
        "incipit {\n    fixum signatus n = praefixum {\n        redde 2 + 2\n    }\n    nota n\n}\n",
    );
    let code = result.output.expect("re-emission").code;
    assert!(code.contains("praefixum {"), "{code}");
    assert!(!code.contains("fixum signatus n = 4"), "{code}");
}

#[test]
fn reemit_comptime_preserves_implied_and_explicit_range_origins() {
    let session = Session::new(Config::default().with_latin_locale().with_dev_locale_root());
    let result = crate::reemit_faber(
        &session,
        &crate::locale::latin_locale_pack(),
        "praefixum_local.fab",
        "incipit {\n    fixum signatus n = praefixum {\n        varia signatus total ← 0\n        itera ante 3 sit i {\n            total ← total + i\n        }\n        itera ab 0 ‥ 3 sit i {\n            total ← total + i\n        }\n        redde total\n    }\n    nota n\n}\n",
    );
    let code = result.output.expect("re-emission").code;
    assert!(code.contains("itera ante 3"), "{code}");
    assert!(code.contains("itera ab 0 ‥ 3"), "{code}");
}

#[test]
fn praefixum_policy_float_local_and_rejections() {
    let unit = analyze_english_ok(
        "main {\n    const saturating<f32> inside = comptime { return -1.0 }\n    const saturating<f64, 0.0 … 1.0> bound = comptime { return 1.0 }\n}\n",
    );
    let inits = local_inits(&unit);
    let inside = &inits.iter().find(|(name, _)| name == "inside").unwrap().1;
    assert!(
        matches!(&inside.kind, HirExpressionKind::Unary(crate::hir::HirUnOp::Neg, inner) if matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Float(v)) if v == 1.0)),
        "{inside:?}"
    );
    let bound = &inits.iter().find(|(name, _)| name == "bound").unwrap().1;
    assert!(
        matches!(bound.kind, HirExpressionKind::Literal(HirLiteral::Float(v)) if v == 1.0),
        "{bound:?}"
    );
    for source in [
        "const saturating<f64, 0.0 … 1.0> BAD = comptime { return 2.0 }\nmain {}",
        "const saturating<f64, 0.0 … 1.0> BAD = comptime { let f64 x ← 2.0 return x }\nmain {}",
        "const f64 BAD = comptime { return ∞ }\nmain { let trapping<f32> bad ← BAD }",
    ] {
        let errors = match analyze_with(Config::default(), source) {
            Ok(_) => panic!("invalid store must fail"),
            Err(errors) => errors,
        };
        assert!(
            errors
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::StoreConstantOutOfRange)),
            "{errors:?}"
        );
    }
}
