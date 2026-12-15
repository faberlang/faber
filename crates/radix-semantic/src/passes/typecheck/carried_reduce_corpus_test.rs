//! The carried-reduction reject corpus fixtures emit the diagnostics they declare.
//!
//! Each case is read from `corpus/reference/reject`, split from its TOML header,
//! and analyzed through the production semantic pipeline with its own locale
//! pack. This keeps the fixture header (the nightly's expectation) tied to the
//! diagnostics the checker actually appends.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;
use std::path::PathBuf;

const CASES: &[(&str, &str, DiagnosticId)] = &[
    (
        "reducta-carry-lockstep-mismatch-en",
        "en",
        DiagnosticId::ForLoopLockstepLengthMismatch,
    ),
    (
        "reducta-carry-lockstep-mismatch-la",
        "la",
        DiagnosticId::ForLoopLockstepLengthMismatch,
    ),
    (
        "reducta-carry-lockstep-unproven-en",
        "en",
        DiagnosticId::ForLoopLockstepLengthUnproven,
    ),
    (
        "reducta-carry-lockstep-unproven-la",
        "la",
        DiagnosticId::ForLoopLockstepLengthUnproven,
    ),
    (
        "reducta-carry-next-type-en",
        "en",
        DiagnosticId::ReductionCarryNextType,
    ),
    (
        "reducta-carry-next-type-la",
        "la",
        DiagnosticId::ReductionCarryNextType,
    ),
    (
        "reducta-carry-stop-in-closure-en",
        "en",
        DiagnosticId::ReductionStopInClosure,
    ),
    (
        "reducta-carry-stop-in-closure-la",
        "la",
        DiagnosticId::ReductionStopInClosure,
    ),
];

fn sections(case: &str) -> (String, String) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/reject")
        .join(case)
        .join(format!("{case}.fab"));
    let text = std::fs::read_to_string(&path).expect("read the carried reduction reject case");
    let (header, source) = text
        .split_once("+++ faber")
        .expect("the case carries a Faber section");
    (header.to_string(), source.trim_start().to_string())
}

fn declared(header: &str) -> Vec<DiagnosticId> {
    header
        .lines()
        .find_map(|line| line.trim().strip_prefix("diagnostics ="))
        .map(|rest| {
            rest.trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .filter_map(|code| DiagnosticId::from_code(code.trim().trim_matches('"')))
                .collect()
        })
        .expect("the case declares diagnostic codes")
}

#[test]
fn carried_reduce_reject_cases_emit_their_declared_diagnostics() {
    for &(case, locale, expected) in CASES {
        let (header, source) = sections(case);
        assert!(
            declared(&header).contains(&expected),
            "{case} must declare {expected:?}"
        );
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
                .expect("installed locale pack"),
        );
        let fixture = analyze_source_with_config(&source, config);
        let ids: Vec<_> = fixture
            .diagnostics
            .iter()
            .filter_map(|diagnostic| diagnostic.diagnostic_id)
            .collect();
        assert!(
            ids.contains(&expected),
            "{case} must emit {expected:?}: {ids:?}"
        );
    }
}

#[test]
fn reducta_range_optional_en_analysis_is_target_independent() {
    let case = include_str!(
        "../../../../../corpus/reference/concept/reducta-range-optional-en/reducta-range-optional-en.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++")
        .next()
        .unwrap();
    let codes = |target| {
        let mut config = PassConfig::for_target(target);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let mut codes: Vec<_> = result
            .diagnostics
            .iter()
            .filter_map(|d| d.diagnostic_id.map(|id| id.code()))
            .collect();
        codes.sort_unstable();
        codes
    };
    let baseline = codes(Target::MirClif);
    assert!(
        !baseline.iter().any(|code| *code == "E0877"),
        "{baseline:?}"
    );
    for target in [
        Target::HirPython,
        Target::HirSwift,
        Target::HirFaber,
        Target::HirRust,
        Target::HirGo,
        Target::HirC,
        Target::HirTypeScript,
    ] {
        assert_eq!(codes(target), baseline, "{target:?}");
    }
}

#[test]
fn carried_dynamic_range_proof_is_target_specific() {
    let case = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-carried-aligned-length.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout\n")
        .unwrap()
        .0;
    let analyze = |source: &str, target| {
        let mut config = PassConfig::for_target(target);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        analyze_source_with_config(source, config)
    };
    let mir = analyze(source, Target::MirClif);
    assert!(mir.success(), "{:?}", mir.diagnostics);
    let swift = analyze(source, Target::HirSwift);
    assert!(swift.success(), "{:?}", swift.diagnostics);
    let go = analyze(source, Target::HirGo);
    assert!(go.success(), "{:?}", go.diagnostics);
    let c = analyze(source, Target::HirC);
    assert!(
        c.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthUnproven))
    );
    let mismatch = source
        .replace("bound(9) step 2", "9 step 2")
        .replace("bound(2) carry", "2 carry");
    let swift = analyze(&mismatch, Target::HirSwift);
    assert!(
        swift
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
    );
    let go = analyze(&mismatch, Target::HirGo);
    assert!(
        go.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
    );
    let mir = analyze(&mismatch, Target::MirClif);
    assert!(
        mir.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
    );
}
