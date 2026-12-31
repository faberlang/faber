//! `faber convert` target-locale keyword collisions emit the dedicated
//! E1921 diagnostic naming the proven offender, never a presence-only guess.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, Session};
use crate::locale::LocalePack;
use crate::reemit_faber;

fn load_pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("failed to load pack for {locale}: {err}"))
}

fn convert_en_to_la(en_source: &str) -> crate::FaberReemitResult {
    let session = Session::new(Config::default().with_target(Target::HirFaber));
    let emit = load_pack("la");
    let source = format!("+++\nlocale = \"en\"\n+++\n{en_source}");
    reemit_faber(&session, &emit, "collision.fab", &source)
}

fn arg<'a>(result: &'a crate::FaberReemitResult, diag: DiagnosticId, name: &str) -> Option<String> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(diag))
        .find_map(|d| {
            d.args
                .iter()
                .find(|a| a.name == name)
                .map(|a| a.value.clone())
        })
}

#[test]
fn statement_head_si_collision_reports_e1921() {
    let result = convert_en_to_la(
        "fn si() → signed {\n return 1\n}\nfn g() → signed {\n si()\n return 2\n}\n",
    );
    assert!(
        !result.success(),
        "si collision must fail conversion: {:?} out={:?}",
        result.diagnostics,
        result.output
    );
    assert_eq!(
        arg(
            &result,
            DiagnosticId::ConvertTargetLocaleKeywordCollision,
            "identifier"
        )
        .as_deref(),
        Some("si")
    );
    assert_eq!(
        arg(
            &result,
            DiagnosticId::ConvertTargetLocaleKeywordCollision,
            "locale"
        )
        .as_deref(),
        Some("la")
    );
}

#[test]
fn harmless_keyword_named_identifier_converts() {
    // `ratio` is a target (la) keyword spelling but a harmless contextual
    // identifier here: conversion succeeds and no E1921 is emitted.
    let result =
        convert_en_to_la("fn f() → signed {\n let signed ratio ← 1\n return ratio + 1\n}\n");
    assert!(
        result.success(),
        "harmless ratio must convert: {:?}",
        result.diagnostics
    );
    assert!(
        arg(
            &result,
            DiagnosticId::ConvertTargetLocaleKeywordCollision,
            "identifier"
        )
        .is_none()
    );
}

#[test]
fn mixed_harmless_and_colliding_reports_colliding_only() {
    let src = "fn si() → signed {
 return 1
}
fn g() → signed {
 let signed ratio ← 1
 si()
 return ratio + 2
}
";
    let result = convert_en_to_la(src);
    assert!(
        !result.success(),
        "si collision must fail: {:?}",
        result.diagnostics
    );
    assert_eq!(
        arg(
            &result,
            DiagnosticId::ConvertTargetLocaleKeywordCollision,
            "identifier"
        )
        .as_deref(),
        Some("si")
    );
}

fn has_diag(result: &crate::FaberReemitResult, diag: DiagnosticId) -> bool {
    result
        .diagnostics
        .iter()
        .any(|d| d.diagnostic_id == Some(diag))
}

fn assert_si_collision_e1921_without_e0049(result: &crate::FaberReemitResult) {
    assert!(
        !result.success(),
        "si collision must fail conversion: {:?} out={:?}",
        result.diagnostics,
        result.output
    );
    assert_eq!(
        arg(
            result,
            DiagnosticId::ConvertTargetLocaleKeywordCollision,
            "identifier"
        )
        .as_deref(),
        Some("si")
    );
    assert_eq!(
        arg(
            result,
            DiagnosticId::ConvertTargetLocaleKeywordCollision,
            "locale"
        )
        .as_deref(),
        Some("la")
    );
    assert!(
        !has_diag(result, DiagnosticId::VariantPathSpellingReanalysisFailed),
        "expected E1921 without E0049, got {:?}",
        result.diagnostics
    );
}

#[test]
fn occupied_default_probe_name_still_reports_e1921() {
    let src = "\
fn si() → signed { return 1 }
fn g() → signed {
    si()
    return 2
}
fn faberCollisionProbe0() → signed { return 3 }
";
    let result = convert_en_to_la(src);
    assert_si_collision_e1921_without_e0049(&result);
}

#[test]
fn multiple_occupied_probe_suffixes_still_reports_e1921() {
    let src = "\
fn si() → signed { return 1 }
fn g() → signed {
    let signed ratio ← 1
    si()
    return ratio + 2
}
fn faberCollisionProbe0() → signed { return 3 }
fn faberCollisionProbe1() → signed { return 4 }
";
    let result = convert_en_to_la(src);
    assert_si_collision_e1921_without_e0049(&result);
}

#[test]
fn renamed_source_allocates_distinct_consistent_probes_skipping_occupied_names() {
    let session = Session::new(Config::default().with_target(Target::HirFaber));
    let en = load_pack("en");
    let la = load_pack("la");
    let source = "\
+++
locale = \"en\"
+++
fn si() → signed { return 1 }
fn g() → signed {
    let signed ratio ← 1
    si()
    return ratio + si()
}
fn faberCollisionProbe0() → signed { return 3 }
fn faberCollisionProbe1() → signed { return 4 }
";
    let renamed = crate::collision::renamed_source(
        &session,
        "collision.fab",
        source,
        &la,
        &["si".to_owned(), "ratio".to_owned()],
    );
    // Existing declarations remain untouched.
    assert!(renamed.contains("fn faberCollisionProbe0()"));
    assert!(renamed.contains("fn faberCollisionProbe1()"));
    // Candidates receive distinct fresh suffixes consistent across all occurrences.
    assert!(renamed.contains("fn faberCollisionProbe2()"));
    assert_eq!(renamed.matches("faberCollisionProbe2").count(), 3);
    assert_eq!(renamed.matches("faberCollisionProbe3").count(), 2);
    assert!(!crate::collision::is_reserved_surface(
        Some(&en),
        &la,
        "faberCollisionProbe2"
    ));
    assert!(!crate::collision::is_reserved_surface(
        Some(&en),
        &la,
        "faberCollisionProbe3"
    ));
    assert!(crate::collision::is_reserved_surface(Some(&en), &la, "if"));
    assert!(crate::collision::is_reserved_surface(Some(&en), &la, "int"));
    assert!(crate::collision::is_reserved_surface(Some(&en), &la, "si"));
}

#[test]
fn causal_attribute_rejects_unrelated_failure() {
    // Probe that never succeeds: renaming candidates does not fix the
    // failure, so no offender is attributed.
    let session = Session::new(Config::default().with_target(Target::HirFaber));
    let emit = load_pack("la");
    let source =
        "+++\nlocale = \"en\"\n+++\nfn f() → signed { let signed ratio ← 1; return ratio }\n";
    let got = crate::collision::attribute(
        &session,
        "x.fab",
        source,
        &emit,
        &["ratio".to_owned()],
        |_| false,
    );
    assert_eq!(got, None);
}
