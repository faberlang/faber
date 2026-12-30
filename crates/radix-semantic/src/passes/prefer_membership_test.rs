//! Semantic tests for `W0073` (`DiagnosticId::PreferMembership`).
//!
//! Asserts structured diagnostic identity (`DiagnosticId::PreferMembership`,
//! `WarningKind::PreferMembership`), named arguments (`operator`, `suggestion`),
//! spans, and `MachineApplicable` fixes — never localized prose. Every positive
//! case also applies its suggested replacement and verifies the rewritten
//! program type-checks cleanly and no longer emits `W0073`.

use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_la, analyze_source_with_config};
use crate::{PassConfig, SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::{DiagnosticId, FixApplicability, apply_edits};
use radix_target::Target;

fn english_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack")
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    analyze_en_with_config(source, PassConfig::for_checking())
}

fn analyze_en_for_target(source: &str, target: Target) -> AnalyzedFixture {
    analyze_en_with_config(source, PassConfig::for_target(target))
}

fn analyze_en_with_config(source: &str, mut config: PassConfig) -> AnalyzedFixture {
    config.locale_pack = Some(english_pack());
    analyze_source_with_config(source, config)
}

fn membership_warnings(fixture: &AnalyzedFixture) -> Vec<&SemanticError> {
    fixture
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::PreferMembership))
        .collect()
}

fn arg<'a>(diag: &'a SemanticError, name: &str) -> Option<&'a str> {
    diag.args
        .iter()
        .find(|entry| entry.name == name)
        .map(|entry| entry.value.as_str())
}

fn apply_all_machine_fixes(source: &str, warnings: &[&SemanticError]) -> String {
    let mut edits = Vec::new();
    for warning in warnings {
        assert_eq!(
            warning.kind,
            SemanticErrorKind::Warning(WarningKind::PreferMembership)
        );
        let fix = warning
            .fixes
            .first()
            .expect("expected machine-applicable fix on eligible chain");
        assert_eq!(fix.applicability, FixApplicability::MachineApplicable);
        edits.extend(fix.edits.iter().cloned());
    }
    apply_edits(source, &edits).expect("machine-applicable edits apply cleanly")
}

fn assert_rewritten_checks_and_is_quiet_en(rewritten: &str) {
    let rechecked = analyze_en(rewritten);
    assert!(
        rechecked.success(),
        "suggested rewrite must type-check without errors:\n{rewritten}\ndiagnostics: {:?}",
        rechecked.diagnostics
    );
    assert!(
        membership_warnings(&rechecked).is_empty(),
        "suggested rewrite must not emit W0073:\n{rewritten}\ndiagnostics: {:?}",
        rechecked.diagnostics
    );
}

#[test]
fn prefer_membership_positive_two_term_string_chain() {
    let source = r#"fn parse_flag(string s) → signed {
    if s ≡ "true" or s ≡ "1" {
        return 1
    }
    return 0
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");

    let w = warnings[0];
    assert_eq!(DiagnosticId::PreferMembership.code(), "W0073");
    assert_eq!(arg(w, "operator"), Some("∈"));
    assert_eq!(arg(w, "suggestion"), Some(r#"s ∈ ["true", "1"]"#));
    assert_eq!(
        &source[w.span.start as usize..w.span.end as usize],
        r#"s ≡ "true" or s ≡ "1""#
    );

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert!(
        rewritten.contains(r#"if s ∈ ["true", "1"] {"#),
        "rewritten:\n{rewritten}"
    );
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_negative_three_term_string_chain() {
    let source = r#"fn is_terminal(string stage) → bool {
    if stage ≢ "ready" and stage ≢ "claimed" and stage ≢ "review" {
        return false
    }
    return true
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");

    let w = warnings[0];
    assert_eq!(arg(w, "operator"), Some("∉"));
    assert_eq!(
        arg(w, "suggestion"),
        Some(r#"stage ∉ ["ready", "claimed", "review"]"#)
    );
    assert_eq!(
        &source[w.span.start as usize..w.span.end as usize],
        r#"stage ≢ "ready" and stage ≢ "claimed" and stage ≢ "review""#
    );

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert!(
        rewritten.contains(r#"if stage ∉ ["ready", "claimed", "review"] {"#),
        "rewritten:\n{rewritten}"
    );
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_nested_parenthesized_chain_preserves_surrounding_condition() {
    let source = r#"fn should_check(bool enabled, string kind) → bool {
    if enabled and (kind ≡ "review" or kind ≡ "audit") {
        return true
    }
    return false
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");

    let w = warnings[0];
    assert_eq!(arg(w, "operator"), Some("∈"));
    assert_eq!(arg(w, "suggestion"), Some(r#"kind ∈ ["review", "audit"]"#));
    assert_eq!(
        &source[w.span.start as usize..w.span.end as usize],
        r#"(kind ≡ "review" or kind ≡ "audit")"#
    );

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert!(
        rewritten.contains(r#"if enabled and kind ∈ ["review", "audit"] {"#),
        "rewritten:\n{rewritten}"
    );
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_preserves_parens_under_unary_not_and_grouped_subchains() {
    let source = r#"fn guarded(bool enabled, string kind) → bool {
    let bool negated ← ¬(kind ≡ "review" or kind ≡ "audit")
    let bool grouped ← (enabled or kind ≡ "review" or kind ≡ "audit") or kind ≡ "ship"
    return negated or grouped
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 2, "warnings: {warnings:?}");
    assert_eq!(
        arg(warnings[0], "suggestion"),
        Some(r#"kind ∈ ["review", "audit"]"#)
    );
    assert_eq!(
        arg(warnings[1], "suggestion"),
        Some(r#"kind ∈ ["review", "audit"]"#)
    );

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert!(
        rewritten.contains(r#"let bool negated ← ¬(kind ∈ ["review", "audit"])"#),
        "unary negation must retain parentheses:\n{rewritten}"
    );
    assert!(
        rewritten.contains(
            r#"let bool grouped ← (enabled or kind ∈ ["review", "audit"]) or kind ≡ "ship""#
        ),
        "grouped subchain must keep outer parentheses:\n{rewritten}"
    );
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_unparenthesized_subchain_inside_larger_disjunction() {
    let source = r#"fn allow(bool enabled, string kind) → bool {
    return enabled or kind ≡ "review" or kind ≡ "audit"
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");
    assert_eq!(
        &source[warnings[0].span.start as usize..warnings[0].span.end as usize],
        r#"kind ≡ "review" or kind ≡ "audit""#
    );

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert!(
        rewritten.contains(r#"return enabled or kind ∈ ["review", "audit"]"#),
        "rewritten:\n{rewritten}"
    );
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_suppresses_duplicate_warnings_on_long_and_grouped_chains() {
    let source = r#"fn classify(signed n) → bool {
    let bool a ← n ≡ 1 or n ≡ 2 or n ≡ 3 or n ≡ 4
    let bool b ← (n ≡ 5 or n ≡ 6) or n ≡ 7
    let bool c ← n ≡ 8 or (n ≡ 9 or n ≡ 10)
    return a or b or c
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 3, "warnings: {warnings:?}");
    assert_eq!(arg(warnings[0], "suggestion"), Some("n ∈ [1, 2, 3, 4]"));
    assert_eq!(arg(warnings[1], "suggestion"), Some("n ∈ [5, 6, 7]"));
    assert_eq!(arg(warnings[2], "suggestion"), Some("n ∈ [8, 9, 10]"));

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_handles_two_adjacent_distinct_subject_runs() {
    let source = r#"fn either_pair(signed a, signed b) → bool {
    return a ≡ 1 or a ≡ 2 or b ≡ 3 or b ≡ 4
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 2, "warnings: {warnings:?}");
    assert_eq!(arg(warnings[0], "suggestion"), Some("a ∈ [1, 2]"));
    assert_eq!(arg(warnings[1], "suggestion"), Some("b ∈ [3, 4]"));

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert!(
        rewritten.contains("return a ∈ [1, 2] or b ∈ [3, 4]"),
        "rewritten:\n{rewritten}"
    );
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_accepts_constants_enum_variants_negated_ints_and_reversed_order() {
    let source = r#"const signed LOW = 10
const signed HIGH = 20
const i32 CODE_A = 1
const i32 CODE_B = 2

enum Color {
    red,
    green,
    blue
}

fn check_all(signed n, i32 code, Color c, string s) → bool {
    const signed LOCAL_CAP = 30
    let bool r1 ← n ≡ LOW or n ≡ HIGH or n ≡ LOCAL_CAP
    let bool r2 ← code ≡ CODE_A or code ≡ CODE_B
    let bool r3 ← c ≡ Color.red or c ≡ Color.green
    let bool r4 ← n ≡ -1 or n ≡ 0 or n ≡ 1
    let bool r5 ← "yes" ≡ s or s ≡ "1"
    return r1 and r2 and r3 and r4 and r5
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 5, "warnings: {warnings:?}");
    assert_eq!(
        arg(warnings[0], "suggestion"),
        Some("n ∈ [LOW, HIGH, LOCAL_CAP]")
    );
    assert_eq!(
        arg(warnings[1], "suggestion"),
        Some("code ∈ [CODE_A, CODE_B]")
    );
    assert_eq!(
        arg(warnings[2], "suggestion"),
        Some("c ∈ [Color.red, Color.green]")
    );
    assert_eq!(arg(warnings[3], "suggestion"), Some("n ∈ [-1, 0, 1]"));
    assert_eq!(arg(warnings[4], "suggestion"), Some(r#"s ∈ ["yes", "1"]"#));

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_latin_locale_preserves_authored_spellings() {
    let source = r#"functio proba(textus s, bivalens b) → bivalens {
    sit bivalens p ← s ≡ "ita" aut s ≡ "1"
    sit bivalens q ← b ≢ verum et b ≢ falsum
    redde p et q
}
"#;
    let fixture = analyze_source_la(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 2, "warnings: {warnings:?}");
    assert_eq!(arg(warnings[0], "operator"), Some("∈"));
    assert_eq!(arg(warnings[0], "suggestion"), Some(r#"s ∈ ["ita", "1"]"#));
    assert_eq!(arg(warnings[1], "operator"), Some("∉"));
    assert_eq!(arg(warnings[1], "suggestion"), Some("b ∉ [verum, falsum]"));

    let rewritten = apply_all_machine_fixes(source, &warnings);
    let rechecked = analyze_source_la(&rewritten);
    assert!(
        rechecked.success(),
        "rewritten Latin fixture failed:\n{rewritten}\ndiagnostics: {:?}",
        rechecked.diagnostics
    );
    assert!(membership_warnings(&rechecked).is_empty());
}

#[test]
fn prefer_membership_skips_unsafe_evaluation_order_and_short_circuit_cases() {
    let source = r#"fn next() → signed {
    return 1
}

fn compute() → signed {
    return 2
}

fn unsafe_cases(signed x, signed a, signed b) → bool {
    let bool c1 ← next() ≡ 1 or next() ≡ 2
    let bool c2 ← x ≡ a or x ≡ compute()
    let bool c3 ← x ≢ a and x ≢ compute()
    let bool c4 ← x ≡ 1 or x ≡ compute()
    let bool c5 ← x ≢ 1 and x ≢ compute()
    let bool c6 ← x ≡ a or x ≡ b
    return c1 or c2 or c3 or c4 or c5 or c6
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert!(
        warnings.is_empty(),
        "unsafe evaluation chains must stay silent, got: {warnings:?}"
    );
}

#[test]
fn prefer_membership_preserves_trailing_short_circuit_call_after_pure_prefix() {
    let source = r#"fn compute() → signed {
    return 3
}

fn mixed_prefix(signed x) → bool {
    return x ≡ 1 or x ≡ 2 or x ≡ compute()
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");
    assert_eq!(arg(warnings[0], "suggestion"), Some("x ∈ [1, 2]"));

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert!(
        rewritten.contains("return x ∈ [1, 2] or x ≡ compute()"),
        "rewritten:\n{rewritten}"
    );
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_skips_mismatched_ops_operands_types_and_paren_boundaries() {
    let source = r#"fn negative_cases(
    bool enabled,
    string s,
    string other,
    signed n,
    u64 big,
    f32 narrow_f,
    float f,
    signed ∪ none maybe
) → bool {
    let bool eq_with_and ← s ≡ "a" and s ≡ "b"
    let bool neq_with_or ← s ≢ "a" or s ≢ "b"
    let bool mixed_cmp ← s ≡ "a" or s ≢ "b"
    let bool mixed_ord ← n ≡ 1 or n ≺ 2
    let bool approx ← n ≅ 1 or n ≅ 2
    let bool diff_operands ← s ≡ "a" or other ≡ "b"
    let bool non_contiguous ← s ≡ "a" or other ≡ "b" or s ≡ "c"
    let bool u64_literals ← big ≡ 1 or big ≡ 2
    let bool f32_literals ← narrow_f ≡ 1.0 or narrow_f ≡ 2.0
    let bool nan_literal ← f ≡ NaN or f ≡ 1.0
    let bool optional_nil ← maybe ≡ null or maybe ≡ 1
    let bool paren_split ← (enabled or s ≡ "a") or s ≡ "b"
    return eq_with_and
        or neq_with_or
        or mixed_cmp
        or mixed_ord
        or approx
        or diff_operands
        or non_contiguous
        or u64_literals
        or f32_literals
        or nan_literal
        or optional_nil
        or paren_split
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert!(
        warnings.is_empty(),
        "negative cases must not emit W0073, got: {warnings:?}"
    );
}

#[test]
fn prefer_membership_omits_one_scalar_string_slash_backslash_chain() {
    // `"\\"` decodes to one scalar, so both literals would infer
    // `list<string[1]>` in an unannotated list and `string ∈ list<string[1]>`
    // fails with E0962; W0073 must stay silent in either operand orientation.
    let source = r#"fn is_separator(string third) → bool {
    if third ≡ "/" or third ≡ "\\" {
        return true
    }
    return false
}

fn is_reversed_separator(string third) → bool {
    return "/" ≡ third or "\\" ≡ third
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert!(
        warnings.is_empty(),
        "one-scalar string chain must not emit W0073, got: {warnings:?}"
    );
}

#[test]
fn prefer_membership_omits_one_scalar_string_negative_chain() {
    let source = r#"fn not_separator(string third) → bool {
    return third ≢ "/" and third ≢ "\\"
}

fn not_reversed_separator(string third) → bool {
    return "/" ≢ third and "\\" ≢ third
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert!(
        warnings.is_empty(),
        "one-scalar negative string chain must not emit W0073, got: {warnings:?}"
    );
}

#[test]
fn prefer_membership_omits_one_byte_ascii_chain() {
    // `'\\'` decodes to one byte, so the list would infer `list<ascii[1]>`
    // and fail against an unbounded `ascii` subject with E0962.
    let source = r#"fn is_letter(ascii value) → bool {
    return value ≡ 'a' or value ≡ '\\'
}

fn is_not_letter(ascii value) → bool {
    return value ≢ 'a' and value ≢ '\\'
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert!(
        warnings.is_empty(),
        "one-byte ascii chain must not emit W0073, got: {warnings:?}"
    );
}

#[test]
fn prefer_membership_keeps_one_scalar_string_chain_with_widening_constant() {
    // An unbounded `string` constant widens the joined list element type to
    // `string`, so the membership rewrite type-checks and must still fire.
    let source = r#"const string SEPARATOR = "--"

fn is_separator_or_dashdash(string third) → bool {
    return third ≡ "/" or third ≡ SEPARATOR
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let warnings = membership_warnings(&fixture);
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");
    assert_eq!(
        arg(warnings[0], "suggestion"),
        Some(r#"third ∈ ["/", SEPARATOR]"#)
    );

    let rewritten = apply_all_machine_fixes(source, &warnings);
    assert_rewritten_checks_and_is_quiet_en(&rewritten);
}

#[test]
fn prefer_membership_omits_machine_fix_without_source_text() {
    let source = r#"fn without_source(string s) → bool {
    return s ≡ "aa" or s ≡ "bb"
}
"#;
    let fixture = analyze_en(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().expect("hir");
    let warnings = super::check(
        hir,
        &fixture.presentation,
        &fixture.resolver,
        &fixture.types,
        &fixture.interner,
        Some(&english_pack()),
        None,
        Target::HirFaber,
    );
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");
    assert_eq!(arg(&warnings[0], "suggestion"), Some(r#"s ∈ ["aa", "bb"]"#));
    assert!(
        warnings[0].fixes.is_empty(),
        "without source text, no machine-applicable edit may be attached"
    );
}

#[test]
fn prefer_membership_respects_target_restrictions_and_kernel_bodies() {
    let host_source = r#"fn flag(string s) → bool {
    return s ≡ "true" or s ≡ "1"
}
"#;
    assert!(
        membership_warnings(&analyze_en_for_target(host_source, Target::MirWasm)).is_empty(),
        "Wasm (#216) must suppress W0073"
    );
    assert!(
        membership_warnings(&analyze_en_for_target(host_source, Target::HirC)).is_empty(),
        "C (E1765) must suppress W0073"
    );
    assert_eq!(
        membership_warnings(&analyze_en_for_target(host_source, Target::MirClif)).len(),
        1,
        "CLIF supports collection membership and must warn"
    );
    assert_eq!(
        membership_warnings(&analyze_en_for_target(host_source, Target::HirRust)).len(),
        1,
        "Rust supports collection membership and must warn"
    );

    let kernel_source = r#"kernel fn k(i32 x) → i32 {
    const i32 A = 1
    const i32 B = 2
    if x ≡ A or x ≡ B {
        return 1
    }
    return 0
}
"#;
    let kernel_fixture = analyze_en_for_target(kernel_source, Target::MirClif);
    assert!(
        membership_warnings(&kernel_fixture).is_empty(),
        "kernel bodies must suppress W0073"
    );
}

#[test]
fn prefer_membership_respects_import_target_aliases() {
    for (word, target, suppressed) in [
        ("rs", Target::HirRust, false),
        ("typescript", Target::HirTypeScript, false),
        ("c", Target::HirC, true),
    ] {
        let source = format!(
            "import {word} \"example\" example\nfn flag(string s) → bool {{\n    return s ≡ \"true\" or s ≡ \"1\"\n}}\n"
        );
        let fixture = analyze_en(&source);
        assert_eq!(Target::from_import_word(word), Some(target));
        let hir = fixture.hir.as_ref().expect("import should lower to HIR");
        assert!(
            hir.items.iter().any(|item| matches!(
                &item.kind,
                radix_hir::HirItemKind::Import(import)
                    if import.target.is_some_and(|sym| fixture.interner.resolve(sym) == word)
            )),
            "authored import target {word} must be retained"
        );
        assert_eq!(
            membership_warnings(&fixture).len(),
            usize::from(!suppressed)
        );
        assert_eq!(
            super::module_imports_unsupported_target(hir, &fixture.interner),
            suppressed,
            "import target {word}"
        );
    }
}

#[test]
fn prefer_membership_is_independent_of_complexity_budget_w0046() {
    let source = r#"fn small(string s) → bool {
    mut bool out ← false
    if s ≡ "true" or s ≡ "1" {
        out ← true
    }
    return out
}
"#;
    let mut high_budget = PassConfig::for_checking();
    high_budget.complexity_budget = Some(1000);
    let high_fixture = analyze_en_with_config(source, high_budget);
    assert_eq!(membership_warnings(&high_fixture).len(), 1);
    assert!(
        !high_fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ComplexityBudgetExceeded))
    );

    let mut low_budget = PassConfig::for_checking();
    low_budget.complexity_budget = Some(1);
    let low_fixture = analyze_en_with_config(source, low_budget);
    assert_eq!(membership_warnings(&low_fixture).len(), 1);
    assert!(
        low_fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ComplexityBudgetExceeded))
    );
}
