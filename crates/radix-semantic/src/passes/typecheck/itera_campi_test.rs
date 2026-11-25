//! Concrete field walk over a record or genus: unrolling, order, refusals.
//!
//! Assertions read the analyzed HIR and structured diagnostics; they never
//! assert rendered prose.

use crate::test_support::{self, AnalyzedFixture};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpressionKind, HirModule};

/// One field walk's step spellings, in the producer's order.
fn field_walks(result: &AnalyzedFixture) -> Vec<Vec<String>> {
    struct Walks<'a> {
        interner: &'a radix_lexer::Interner,
        found: Vec<Vec<String>>,
    }
    impl HirVisitor for Walks<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let HirExpressionKind::IteraCampi { steps, .. } = &expr.kind {
                self.found.push(
                    steps
                        .iter()
                        .map(|step| self.interner.resolve(step.name).to_owned())
                        .collect(),
                );
            }
            walk_expr(self, expr);
        }
    }
    let hir: &HirModule = result.result.hir.as_ref().expect("hir");
    let mut walks = Walks {
        interner: &result.interner,
        found: Vec::new(),
    };
    walks.visit_program(hir);
    walks.found
}

fn find_issue(result: &AnalyzedFixture, issue: &str) -> bool {
    result
        .diagnostics
        .iter()
        .any(|err| err.is_error() && err.issue() == Some(issue))
}

#[test]
fn genus_walk_unrolls_in_source_order_skipping_static_fields() {
    let result = test_support::analyze_source_la(
        r#"
genus Persona {
    sit textus nomen
    sit numerus aetas
    fixum numerus SPECIES = 3
}

functio mostra(Persona p) → vacuum {
    itera ex p apud [clavis] sit valor {
        nota clavis, valor
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    assert_eq!(
        field_walks(&result),
        vec![vec!["nomen".to_owned(), "aetas".to_owned()]],
        "declaration order, static field skipped"
    );
}

#[test]
fn record_walk_unrolls_sorted_by_spelling() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(ratio<nomen: textus, aetas: numerus> r) → vacuum {
    itera ex r apud [clavis] sit valor {
        nota clavis, valor
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    assert_eq!(
        field_walks(&result),
        vec![vec!["aetas".to_owned(), "nomen".to_owned()]],
        "record order is sorted by spelling"
    );
}

#[test]
fn varia_field_walk_binder_is_refused_by_name() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(ratio<aetas: numerus> r) → vacuum {
    itera ex r apud [clavis] varia valor {
        tacet
    }
}
"#,
    );
    assert!(
        find_issue(&result, "itera_campi_binder_requires_let"),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn two_apud_names_over_a_record_are_refused_by_name() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(ratio<aetas: numerus> r) → vacuum {
    itera ex r apud [primus, secundus] sit valor {
        tacet
    }
}
"#,
    );
    assert!(
        find_issue(&result, "itera_campi_requires_single_apud"),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn heterogeneous_genus_fields_keep_their_types_with_user_chosen_binders() {
    use radix_hir::visit::walk_local;

    struct Steps {
        found: Vec<(radix_hir::DefId, Vec<radix_hir::HirFieldStep>)>,
    }
    impl HirVisitor for Steps {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let HirExpressionKind::IteraCampi {
                value_binding,
                steps,
                ..
            } = &expr.kind
            {
                self.found.push((*value_binding, steps.clone()));
            }
            walk_expr(self, expr);
        }
    }

    struct BodyFacts<'a> {
        value_binding: radix_hir::DefId,
        interner: &'a radix_lexer::Interner,
        read_types: Vec<crate::TypeId>,
        w_defs: Vec<radix_hir::DefId>,
    }
    impl HirVisitor for BodyFacts<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Path(def) if *def == self.value_binding) {
                if let Some(ty) = expr.ty {
                    self.read_types.push(ty);
                }
            }
            walk_expr(self, expr);
        }

        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if self.interner.resolve(local.name) == "w" {
                self.w_defs.push(local.def_id);
            }
            walk_local(self, local);
        }
    }

    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus nomen
    sit numerus quantitas
    sit bivalens activum
}

functio mostra(Mixtura p) → vacuum {
    itera ex p apud [k] sit v {
        sit numerus w ← 1
        nota k, v, w
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    let mut finder = Steps { found: Vec::new() };
    finder.visit_program(hir);
    assert_eq!(finder.found.len(), 1);
    let (value_binding, steps) = &finder.found[0];
    assert_eq!(steps.len(), 3);
    let mut field_types = Vec::new();
    let mut local_defs = Vec::new();
    for step in steps {
        let mut facts = BodyFacts {
            value_binding: *value_binding,
            interner: &result.interner,
            read_types: Vec::new(),
            w_defs: Vec::new(),
        };
        facts.visit_block(&step.body);
        assert_eq!(
            facts.read_types.len(),
            1,
            "each step reads its value binder once"
        );
        field_types.push(facts.read_types[0]);
        assert_eq!(facts.w_defs.len(), 1, "each step has its freshened w local");
        local_defs.push(facts.w_defs[0]);
    }
    assert_ne!(field_types[0], field_types[1]);
    assert_ne!(field_types[0], field_types[2]);
    assert_ne!(field_types[1], field_types[2]);
    assert!(matches!(
        result.result.types.get(field_types[0]),
        radix_types::Type::Primitive(radix_types::Primitive::Textus)
    ));
    assert!(matches!(
        result.result.types.get(field_types[1]),
        radix_types::Type::Primitive(radix_types::Primitive::Numerus)
    ));
    assert!(matches!(
        result.result.types.get(field_types[2]),
        radix_types::Type::Primitive(radix_types::Primitive::Bivalens)
    ));
    assert_ne!(local_defs[0], local_defs[1]);
    assert_ne!(local_defs[0], local_defs[2]);
    assert_ne!(local_defs[1], local_defs[2]);
}

#[test]
fn nested_explicit_field_walk_unrolls_each_inner_walk() {
    let result = test_support::analyze_source_la(
        r#"
genus A {
    sit numerus first
    sit numerus second
}
genus B {
    sit numerus one
    sit numerus two
    sit numerus three
}
functio f(A a, B b) → vacuum {
    itera ex a apud [k] sit v {
        itera ex b apud [j] sit w {
            nota k, j
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let walks = field_walks(&result);
    assert_eq!(
        walks.len(),
        3,
        "one outer walk plus one inner walk per A field"
    );
    assert_eq!(walks[0].len(), 2, "the outer walk has |A| steps");
    assert!(
        walks[1..].iter().all(|steps| steps.len() == 3),
        "each inner walk has |B| steps"
    );
}

#[test]
fn lockstep_field_walk_is_refused_by_name() {
    let result = test_support::analyze_source_la(
        r#"
functio f(ratio<left: numerus> a, ratio<right: numerus> b) → vacuum {
    itera ex a et b sit x et y {
        tacet
    }
}
"#,
    );
    assert!(
        find_issue(&result, "itera_campi_lockstep_unsupported"),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn non_indexed_non_record_field_walk_falls_back_to_indexed_refusal() {
    let result = test_support::analyze_source_la(
        r#"
functio f(copia<numerus> s) → vacuum {
    itera ex s apud [k] sit x {
        tacet
    }
}
"#,
    );
    assert!(
        find_issue(&result, "itera_apud_requires_indexed_iterable"),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn private_genus_field_walk_is_read_checked() {
    let outside = test_support::analyze_source_la(
        r#"
genus Arca {
    @ privata
    sit numerus secretum
    sit numerus apertum
}

functio mostra(Arca a) → vacuum {
    itera ex a apud [clavis] sit valor {
        nota clavis
    }
}
"#,
    );
    assert!(
        find_issue(&outside, "member_private_read"),
        "diagnostics: {:?}",
        outside.result.diagnostics
    );

    let inside = test_support::analyze_source_la(
        r#"
genus Arca {
    @ privata
    sit numerus secretum
    sit numerus apertum

    functio mostra() → vacuum {
        itera ex ego apud [clavis] sit valor {
            nota clavis
        }
    }
}
"#,
    );
    assert!(
        inside.is_ok(),
        "the genus's own method may walk its private fields: {:?}",
        inside.result.diagnostics
    );
}

#[test]
fn unmatched_field_in_field_walk_match_emits_structured_diagnostic() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus nomen
    sit numerus quantitas
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus ut s { nota s }
        }
    }
}
"#,
    );
    let err = result
        .diagnostics
        .iter()
        .find(|diag| diag.is_error() && diag.issue() == Some("itera_campi_field_unmatched"))
        .unwrap_or_else(|| {
            panic!(
                "expected itera_campi_field_unmatched, got: {:?}",
                result.result.diagnostics
            )
        });
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM010");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "field" && arg.value == "quantitas"),
        "expected field=quantitas arg, got: {:?}",
        err.args
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "numerus"),
        "expected type=numerus arg, got: {:?}",
        err.args
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diag| crate::semantic_spec(diag.kind).code == "SEM040"),
        "unmatched field should not also emit SEM040: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn remaining_arms_after_field_walk_pruning_run_sem040_exhaustiveness() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus ∪ numerus val
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus ut s { nota s }
            casu bivalens ut b { nota b }
        }
    }
}
"#,
    );
    let err = result
        .diagnostics
        .iter()
        .find(|diag| crate::semantic_spec(diag.kind).code == "SEM040")
        .unwrap_or_else(|| {
            panic!(
                "expected SEM040 on remaining arms, got: {:?}",
                result.result.diagnostics
            )
        });
    assert_eq!(err.issue(), Some("missing_union_members"));
    assert!(
        !find_issue(&result, "discerne_pattern_not_in_closed_set"),
        "impossible bivalens arm should have been skipped: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn impossible_arm_outside_field_walk_still_reports_closed_set_error() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(numerus n) → vacuum {
    discerne n {
        casu textus { tacet }
        casu _ { tacet }
    }
}
"#,
    );
    assert!(
        find_issue(&result, "discerne_pattern_not_in_closed_set"),
        "expected discerne_pattern_not_in_closed_set outside field walk: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn heterogeneous_field_walk_with_type_switching_match_succeeds() {
    let result = test_support::analyze_source_la(
        r#"
discretio Color { Ruber, Caeruleus }

genus Mixtura {
    sit textus nomen
    sit numerus quantitas
    sit Color color
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus ut s { nota k, s }
            casu numerus ut n { nota k, n + 1 }
            casu Ruber { nota k, "ruber" }
            casu Caeruleus { nota k, "caeruleus" }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected heterogeneous field walk match to succeed: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn family_pattern_on_non_union_record_and_tensor_fields_succeeds() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit ratio<x: numerus> r
    sit tensor<f32, [2]> t
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu ratio ut rec { nota k, rec.x }
            casu tensor ut ten { nota k, ten.rank() }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected non-union record and tensor family arms to succeed: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn non_matching_family_arm_is_pruned_in_field_walk() {
    let result = test_support::analyze_source_la(
        r#"
genus ScalarOnly {
    sit numerus n
}

functio mostra(ScalarOnly s) → vacuum {
    itera ex s apud [k] sit v {
        discerne v {
            casu ratio ut rec { nota k, rec.x }
            casu numerus ut x { nota k, x }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected non-matching family arm to be pruned cleanly: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn partial_pruning_of_or_alternatives_in_field_walk() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus nomen
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus aut numerus { nota k }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected Or pattern with one matching alternative to succeed: {:?}",
        result.result.diagnostics
    );
}
