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
