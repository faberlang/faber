//! Source-level coverage tests for design note: `bivalens` is the closed set
//! `{verum, falsum}`, and multi-scrutinee `discerne` gets product coverage.
//!
//! These run the full driver (parse → lower → typecheck → exhaustive →
//! `return_path`) and assert on diagnostic kind, `issue`, and the `missing`
//! witness argument — never on rendered prose.

use crate::SemanticError;
use crate::SemanticErrorKind;
use crate::WarningKind;
use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;

fn arg<'a>(diag: &'a SemanticError, name: &str) -> Option<&'a str> {
    diag.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn non_exhaustive(source: &str) -> Vec<SemanticError> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|diag| diag.kind == SemanticErrorKind::NonExhaustiveMatch)
        .cloned()
        .collect()
}

fn assert_clean(source: &str) {
    let result = analyze_source_la(source);
    let facts: Vec<_> = result
        .diagnostics
        .iter()
        .map(|diag| (diag.kind, diag.diagnostic_id))
        .collect();
    assert!(result.is_ok(), "expected clean analysis, got {facts:?}");
    assert!(
        !result.diagnostics.iter().any(|diag| matches!(
            diag.kind,
            SemanticErrorKind::Warning(WarningKind::CoverageUnchecked)
        )),
        "expected coverage to be computed, got {facts:?}"
    );
}

/// A literal arm in `discerne` is refused: `discerne` matches closed sets only.
fn assert_literal_arm_refused(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.kind == SemanticErrorKind::TypeMismatch
                && diag.diagnostic_id == Some(DiagnosticId::MatchLiteralArmNotInClosedSet)
        }),
        "expected MatchLiteralArmNotInClosedSet, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.kind, diag.diagnostic_id))
            .collect::<Vec<_>>()
    );
}

fn assert_missing(source: &str, expected: DiagnosticId, missing: &str) {
    let errors = non_exhaustive(source);
    assert!(
        errors
            .iter()
            .any(|diag| diag.diagnostic_id == Some(expected)
                && arg(diag, "missing") == Some(missing)),
        "expected SEM040 {expected:?} missing {missing:?}, got {:?}",
        errors
            .iter()
            .map(|diag| (diag.diagnostic_id, arg(diag, "missing")))
            .collect::<Vec<_>>()
    );
}

// ── probe 1: a bool match covering verum and falsum definitely returns ──────

#[test]
fn bool_match_covering_both_values_definitely_returns() {
    assert_clean(
        "functio f(bivalens b) → signatus {
            discerne b {
                casu verum { redde 1 }
                casu falsum { redde 0 }
            }
        }",
    );
}

// ── probe 2: two bool scrutinees with all four combinations ─────────────────

#[test]
fn two_bool_scrutinees_with_all_four_combinations_definitely_return() {
    assert_clean(
        "functio g(bivalens a, bivalens b) → signatus {
            discerne a cum b {
                casu verum cum verum { redde 3 }
                casu verum cum falsum { redde 2 }
                casu falsum cum verum { redde 1 }
                casu falsum cum falsum { redde 0 }
            }
        }",
    );
}

#[test]
fn two_bool_scrutinees_with_wildcard_rows_definitely_return() {
    assert_clean(
        "functio g(bivalens a, bivalens b) → signatus {
            discerne a cum b {
                casu verum cum _ { redde 1 }
                casu _ cum verum { redde 2 }
                casu falsum cum falsum { redde 0 }
            }
        }",
    );
}

// ── probe 3: a statement-level bool match missing falsum ────────────────────

#[test]
fn statement_bool_match_missing_false_is_rejected() {
    assert_missing(
        "incipit {
            sit bivalens b ← verum
            discerne b {
                casu verum { nota \"sic\" }
            }
        }",
        DiagnosticId::MissingCases,
        "falsum",
    );
}

#[test]
fn two_bool_scrutinees_missing_one_combination_names_it() {
    assert_missing(
        "functio g(bivalens a, bivalens b) → signatus {
            discerne a cum b {
                casu verum cum verum { redde 3 }
                casu verum cum falsum { redde 2 }
                casu falsum cum verum { redde 1 }
            }
            redde 0
        }",
        DiagnosticId::MissingCases,
        "(falsum, falsum)",
    );
}

#[test]
fn enum_by_bool_product_missing_combination_names_it() {
    assert_missing(
        "discretio Lumen { Rubeum, Viride }
        functio h(Lumen l, bivalens b) → signatus {
            discerne l cum b {
                casu Rubeum cum _ { redde 1 }
                casu Viride cum verum { redde 2 }
            }
            redde 0
        }",
        DiagnosticId::MissingCases,
        "(Viride, falsum)",
    );
}

#[test]
fn enum_by_bool_product_fully_covered_definitely_returns() {
    assert_clean(
        "discretio Lumen { Rubeum, Viride }
        functio h(Lumen l, bivalens b) → signatus {
            discerne l cum b {
                casu Rubeum cum _ { redde 1 }
                casu Viride cum verum { redde 2 }
                casu Viride cum falsum { redde 3 }
            }
        }",
    );
}

#[test]
fn two_enum_subjects_with_every_cell_covered_definitely_return() {
    assert_clean(
        "discretio Lumen { Rubeum, Viride }
        discretio Forma { Circulus, Quadratum }
        functio h(Lumen l, Forma f) → signatus {
            discerne l cum f {
                casu Rubeum cum Circulus { redde 1 }
                casu Rubeum cum Quadratum { redde 2 }
                casu Viride cum _ { redde 3 }
            }
        }",
    );
}

#[test]
fn two_enum_subjects_missing_one_cell_names_it() {
    assert_missing(
        "discretio Lumen { Rubeum, Viride }
        discretio Forma { Circulus, Quadratum }
        functio h(Lumen l, Forma f) → signatus {
            discerne l cum f {
                casu Rubeum cum Circulus { redde 1 }
                casu Rubeum cum Quadratum { redde 2 }
                casu Viride cum Circulus { redde 3 }
            }
            redde 0
        }",
        DiagnosticId::MissingCases,
        "(Viride, Quadratum)",
    );
}

#[test]
fn single_enum_missing_variant_names_it() {
    assert_missing(
        "discretio Lumen { Rubeum, Viride, Caeruleum }
        functio h(Lumen l) → signatus {
            discerne l {
                casu Rubeum { redde 1 }
                casu Caeruleum { redde 3 }
            }
            redde 0
        }",
        DiagnosticId::MissingVariants,
        "Viride",
    );
}

#[test]
fn literal_match_over_open_domain_without_catchall_is_rejected() {
    assert_literal_arm_refused(
        "functio k(signatus n) → signatus {
            discerne n {
                casu 1 { redde 10 }
                casu 2 { redde 20 }
            }
            redde 0
        }",
    );
}

#[test]
fn multi_scrutinee_literal_rows_with_else_definitely_return() {
    assert_clean(
        "functio k(bivalens a, bivalens b) → signatus {
            discerne a cum b {
                casu verum cum verum { redde 10 }
                ceterum { redde 0 }
            }
        }",
    );
}

#[test]
fn multi_scrutinee_missing_row_is_no_longer_silent() {
    // Before design note a multi-scrutinee statement match was skipped outright.
    assert_missing(
        "incipit {
            sit bivalens a ← verum
            sit bivalens b ← verum
            discerne a cum b {
                casu verum cum verum { nota \"unum\" }
                casu _ cum falsum { nota \"falsum\" }
            }
        }",
        DiagnosticId::MissingCases,
        "(falsum, verum)",
    );
}

// ── elige: implicit no-op default over open spaces only ─────────────────────

#[test]
fn match_over_open_space_without_else_keeps_switch_default() {
    assert_clean(
        "incipit {
            sit signatus n ← 1
            elige n {
                casu 1 { nota \"unum\" }
                casu 2 { nota \"duo\" }
            }
        }",
    );
}

#[test]
fn match_over_boolean_missing_false_is_rejected() {
    assert_missing(
        "incipit {
            sit bivalens b ← verum
            elige b {
                casu verum { nota \"sic\" }
            }
        }",
        DiagnosticId::MissingCases,
        "falsum",
    );
}

#[test]
fn negated_literal_rows_are_open_space_values() {
    assert_literal_arm_refused(
        "functio s(signatus n) → signatus {
            discerne n {
                casu -1 { redde 1 }
                casu 0 { redde 0 }
            }
            redde 2
        }",
    );
}
