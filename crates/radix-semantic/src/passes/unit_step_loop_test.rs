use crate::locale::LocalePack;
use crate::test_support::{analyze_source_la, analyze_source_with_config, has_arg};
use crate::{PassConfig, SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze_en(source: &str) -> Vec<SemanticError> {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(pack);
    analyze_source_with_config(source, config)
        .diagnostics
        .clone()
}

fn findings(diagnostics: &[SemanticError]) -> Vec<&SemanticError> {
    diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::UnitStepUnboundedLoop))
        .collect()
}

/// Assert exactly one W0072 per expected `(counter, suggestion)` pair, in order.
fn assert_suggestions(diagnostics: &[SemanticError], expected: &[(&str, &str)]) {
    let found = findings(diagnostics);
    assert_eq!(found.len(), expected.len(), "{diagnostics:?}");
    for (diag, (counter, suggestion)) in found.iter().zip(expected) {
        assert_eq!(
            diag.kind,
            SemanticErrorKind::Warning(WarningKind::UnitStepUnboundedLoop)
        );
        assert!(!diag.is_error());
        assert!(has_arg(diag, "counter", counter), "{:?}", diag.args);
        assert!(has_arg(diag, "suggestion", suggestion), "{:?}", diag.args);
    }
}

fn assert_silent(source: &str) {
    let diagnostics = analyze_en(source);
    assert!(findings(&diagnostics).is_empty(), "{diagnostics:?}");
}

#[test]
fn unit_step_counter_walks_suggest_bounded_ranges() {
    let source = r"
fn keep(int i, int end) → int {
    mut int total ← 0
    mut int j ← i
    for ∞ while j ≺ end {
        total ← total + j
        j ↑
    }
    return total
}

fn upto(int n) → int {
    mut int total ← 0
    mut int k ← 1
    for ∞ while k ≼ n {
        total ← total + k
        k ← k + 1
    }
    return total
}

fn from_zero(int n) → int {
    mut int total ← 0
    mut int m ← 0
    for ∞ while m ≺ n {
        total ← total + m
        m ↑
    }
    return total
}

fn from_zero_inclusive(int n) → int {
    mut int total ← 0
    mut int p ← 0
    for ∞ until p ≻ n {
        total ← total + p
        p ↑
    }
    return total
}

fn mirrored(int lo, int n) → int {
    mut int total ← 0
    mut int q ← lo + 1
    for ∞ while n - 1 ≻ q {
        total ← total + q
        q ↑
    }
    return total
}
";
    assert_suggestions(
        &analyze_en(source),
        &[
            ("j", "for range i ‥ end let j"),
            ("k", "for range 1 … n let k"),
            ("m", "for exclusive n let m"),
            ("p", "for inclusive n let p"),
            ("q", "for range lo + 1 ‥ n - 1 let q"),
        ],
    );
}

#[test]
fn latin_reader_gets_latin_loop_head() {
    let source = r"
functio summa(numerus n) → numerus {
    varia numerus totum ← 0
    varia numerus i ← 2
    itera ∞ dum i ≺ n {
        totum ← totum + i
        i ↑
    }
    redde totum
}
";
    assert_suggestions(
        &analyze_source_la(source).diagnostics,
        &[("i", "itera ab 2 ‥ n sit i")],
    );
}

#[test]
fn variable_stride_walk_is_silent() {
    assert_silent(
        r"
fn widths(int n) → int {
    mut int i ← 0
    mut int count ← 0
    for ∞ while i ≺ n {
        let int step ← 1 + i % 3
        count ↑
        i ← i + step
    }
    return count
}
",
    );
}

#[test]
fn counter_written_elsewhere_in_body_is_silent() {
    assert_silent(
        r"
fn skip(int n) → int {
    mut int i ← 0
    mut int count ← 0
    for ∞ while i ≺ n {
        if i ≡ 3 {
            i ← i + 2
        }
        count ↑
        i ↑
    }
    return count
}
",
    );
}

#[test]
fn continue_that_skips_the_step_is_silent() {
    assert_silent(
        r"
fn odd(int n) → int {
    mut int i ← 0
    mut int count ← 0
    for ∞ while i ≺ n {
        if i ≡ 3 {
            continue
        }
        count ↑
        i ↑
    }
    return count
}
",
    );
}

#[test]
fn end_written_in_body_is_silent() {
    assert_silent(
        r"
fn shrink(int n) → int {
    mut int end ← n
    mut int i ← 0
    for ∞ while i ≺ end {
        end ← end - 1
        i ↑
    }
    return i
}
",
    );
}

#[test]
fn non_unit_and_decrement_steps_are_silent() {
    assert_silent(
        r"
fn evens(int n) → int {
    mut int i ← 0
    mut int count ← 0
    for ∞ while i ≺ n {
        count ↑
        i ← i + 2
    }
    return count
}

fn down(int n) → int {
    mut int i ← n
    mut int count ← 0
    for ∞ while i ≻ 0 {
        count ↑
        i ↓
    }
    return count
}
",
    );
}

#[test]
fn compound_guard_and_unknown_start_are_silent() {
    assert_silent(
        r"
fn first_zero(list<int> xs) → int {
    mut int i ← 0
    for ∞ while i ≺ 10 and xs[i] ≢ 0 {
        i ↑
    }
    return i
}

fn from_len(list<int> xs, int n) → int {
    mut int total ← 0
    mut int i ← xs.length()
    for ∞ while i ≺ n {
        total ← total + i
        i ↑
    }
    return total
}
",
    );
}

#[test]
fn start_name_rewritten_before_loop_is_silent() {
    assert_silent(
        r"
fn shifted(int n) → int {
    mut int lo ← 1
    mut int i ← lo
    lo ← 5
    mut int total ← lo
    for ∞ while i ≺ n {
        total ← total + i
        i ↑
    }
    return total
}
",
    );
}

#[test]
fn counter_from_outer_scope_or_float_counter_is_silent() {
    assert_silent(
        r"
fn outer(int n) → int {
    mut int i ← 0
    mut int total ← 0
    if n ≻ 0 {
        for ∞ while i ≺ n {
            total ← total + i
            i ↑
        }
    }
    return total
}

fn floats(f64 n) → f64 {
    mut f64 x ← 0.0
    mut f64 total ← 0.0
    for ∞ while x ≺ n {
        total ← total + x
        x ← x + 1.0
    }
    return total
}
",
    );
}
