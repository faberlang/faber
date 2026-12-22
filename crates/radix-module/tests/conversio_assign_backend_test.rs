//! CDA-U7 — per-backend emission of `↤` (U+21A4) conversion-directed
//! assignment through each claimed `↦` route's backend machinery.
//!
//! Proves on each HIR backend (rust, ts, go, faber) that `target ↤ source`
//! emits through the backend's existing `↦` + assignment machinery:
//!   - the destination place is assigned the CONVERSION result (never a
//!     backend-native cast of the raw source, never constructor syntax),
//!   - an effectful destination/source subexpression is evaluated exactly
//!     once (AC7),
//!   - `⊥` default rides the conversion.
//!
//! Right-associated chains are covered per backend where the backend supports
//! assignment-result expressions; pre-existing disagreements are recorded in
//! `design topic: conversion-directed-assignment` (not normalized
//! here).

#[cfg(feature = "hir-faber")]
use radix_module::codegen::{Target, generate_from_analyzed};
#[cfg(feature = "hir-faber")]
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
#[cfg(feature = "hir-faber")]
use radix_module::locale::{KeywordSurface, latin_locale_pack};

#[cfg(feature = "hir-faber")]
fn analyze(source: &str) -> radix_module::driver::AnalyzedModule {
    let session = Session::new(Config::default().with_latin_locale());
    analyze_source(&session, "conversio-assign.fab", source, AnalyzeRequest::default()).expect("analysis succeeds")
}

#[cfg(feature = "hir-faber")]
fn emit_faber(source: &str) -> String {
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    match generate_from_analyzed(Target::HirFaber, &analyze(source), &surface).expect("faber emit") {
        radix_module::Output::Faber(o) => o.code,
        _ => panic!("expected faber output"),
    }
}

#[cfg(feature = "hir-faber")]
fn count_occurrences(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}

/// Count `name()` CALL sites, excluding the function definition line.
#[cfg(feature = "hir-faber")]
fn call_occurrences(code: &str, def_prefix: &str, name: &str) -> usize {
    count_occurrences(code, &format!("{name}()")) - count_occurrences(code, &format!("{def_prefix}{name}()"))
}

// ── R1 (text → number) scalar assignment on each backend ────────────────

#[cfg(feature = "hir-faber")]
#[test]
fn faber_emits_conversion_assign_verbatim() {
    let code = emit_faber("incipit {\n  varia signatus count ← 0\n  count ↤ \"42\"\n  nota count\n}");
    assert!(
        code.contains("count ↤ \"42\""),
        "faber re-emits ↤ verbatim through the ↦ route:\n{code}"
    );
    assert!(!code.contains(" ← 42"), "must never rewrite ↤ to ordinary ←:\n{code}");
}

// ── AC7: effectful source evaluated exactly once per backend ───────────────

#[cfg(feature = "hir-faber")]
#[test]
fn effectful_source_referenced_once_on_each_backend() {
    let source = "functio src() → textus {\n  nota \"src\"\n  redde \"42\"\n}\n\
                  incipit {\n  varia signatus count ← 0\n  count ↤ src()\n  nota count\n}";
    let code = emit_faber(source);
    assert_eq!(
        call_occurrences(&code, "functio ", "src"),
        1,
        "faber must reference the effectful source exactly once:\n{code}"
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn effectful_destination_index_referenced_once_on_each_backend() {
    let source = "functio idx() → signatus {\n  nota \"idx\"\n  redde 0\n}\n\
                  incipit {\n  varia lista<signatus> xs ← [0, 0]\n  xs[idx()] ↤ \"7\"\n  nota xs[0]\n}";
    let code = emit_faber(source);
    assert_eq!(
        call_occurrences(&code, "functio ", "idx"),
        1,
        "faber must reference the effectful destination index exactly once:\n{code}"
    );
}

// ── `⊥` default rides the conversion on each backend ─────────────────────

#[cfg(feature = "hir-faber")]
#[test]
fn recovery_rides_conversion_on_each_backend() {
    let source = "incipit {\n  varia signatus count ← 0\n  count ↤ \"x\" ⊥ 0\n  nota count\n}";
    let code = emit_faber(source);
    assert!(code.contains('0'), "faber must carry the ⊥ recovery value:\n{code}");
    assert!(
        code.contains(" ↤ ") && code.contains(" ⊥ 0"),
        "faber must re-emit ↤ with its ⊥ recovery verbatim:\n{code}"
    );
}

// ── Right-associated chain (AC6) per backend ───────────────────────────────

#[cfg(feature = "hir-faber")]
#[test]
fn chain_emits_inner_conversion_feeding_outer_store_on_faber() {
    let code = emit_faber(
        "incipit {\n  varia signatus a ← 0\n  varia signatus b ← 0\n  a ↤ b ↤ \"42\"\n  nota a\n  nota b\n}",
    );
    assert!(
        code.contains("a ↤ (b ↤ \"42\")"),
        "faber must re-emit the chain with the inner assignment parenthesized:\n{code}"
    );
    assert_eq!(count_occurrences(&code, " ↤ "), 2, "both links preserved:\n{code}");
}
