//! Unit and real-fixture tests for `native_roundtrip::outcome`.
//!
//! Covers real `corpus/reference` replay (singular `diagnostic`, plural `diagnostics`, and positive
//! case with unrelated `[case.targets.c]` refusal) plus pure struct unit tests for every outcome
//! classification branch, phase-family discipline, multiset multiplicity matching, post-source /
//! normalization failures, and separate warning tracking.

use super::{
    DiagnosticKey, NormalizationOutcomeInput, NormalizationStatus, OUTCOME_SCHEMA_VERSION,
    OutcomeKind, PhaseFamily, TokenMatchStatus, compare_diagnostic_multisets,
    expected_phase_families, expected_phase_family, is_volatile_diagnostic_arg, judge_case_outcome,
    judge_case_outcome_with_phases, resolve_source_expectations, summarize_diagnostics,
};
use crate::native_roundtrip::inventory::{InventoryEntry, TargetOverrideSummary, run_inventory};
use crate::native_roundtrip::reference::{
    RecordedDiagnostic, RecordedDiagnosticArg, RecordedSpan, ReferenceEntry, ReferenceStage,
    ReferenceStatus, run_reference,
};
use radix::module::diagnostics::DiagnosticId;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn replay_fixture(case_path: &str) -> Result<(InventoryEntry, ReferenceEntry), String> {
    let suite = repo_root().join("corpus/reference");
    let inv_out = run_inventory(&suite, Some(Path::new(case_path)))?;
    let inv = inv_out
        .entries
        .first()
        .cloned()
        .ok_or_else(|| format!("missing inventory row for {case_path}"))?;
    let ref_out = run_reference(&suite, Some(Path::new(case_path)), None)?;
    let reference = ref_out
        .entries
        .first()
        .cloned()
        .ok_or_else(|| format!("missing reference row for {case_path}"))?;
    Ok((inv, reference))
}

fn base_inventory(reject_tokens: Vec<String>) -> InventoryEntry {
    InventoryEntry {
        schema: 1,
        path: "corpus/reference/synthetic.fab".to_owned(),
        case_id: "synthetic.fab".to_owned(),
        input_sha256: "a".repeat(64),
        locale: "en".to_owned(),
        sections: vec!["toml".to_owned(), "faber".to_owned()],
        has_program: true,
        has_test_section: false,
        test_only: false,
        declared_diagnostic: reject_tokens.first().cloned(),
        declared_diagnostics: reject_tokens.clone(),
        reject_tokens,
        bound_target: None,
        target_overrides: BTreeMap::new(),
        category: None,
        domain: None,
        check_only: true,
        no_expected: None,
    }
}

fn base_reference(status: ReferenceStatus, stage: ReferenceStage) -> ReferenceEntry {
    let emitted = status == ReferenceStatus::Emitted;
    let source_sha = "b".repeat(64);
    let raw_sha = "c".repeat(64);
    ReferenceEntry {
        schema: 1,
        path: "corpus/reference/synthetic.fab".to_owned(),
        case_id: "synthetic.fab".to_owned(),
        input_sha256: "a".repeat(64),
        locale: "en".to_owned(),
        has_program: true,
        has_test_section: false,
        test_only: false,
        status,
        stage,
        analysis_ran: true,
        generator_invoked: emitted,
        generator_substituted: false,
        reanalysis_ran: emitted,
        reanalysis_passed: emitted,
        source_body_sha256: Some(source_sha),
        raw_program_sha256: emitted.then_some(raw_sha.clone()),
        raw_program_bytes: emitted.then_some(12),
        raw_program_blob: emitted.then(|| format!("blobs/sha256/cc/{raw_sha}.fab")),
        body_changed_from_source: emitted.then_some(true),
        source_diagnostics: Vec::new(),
        post_source_diagnostics: Vec::new(),
        reanalysis_diagnostics: Vec::new(),
    }
}

fn diag(
    severity: &str,
    phase: &str,
    code: Option<&str>,
    id: Option<DiagnosticId>,
    issue: Option<&str>,
) -> RecordedDiagnostic {
    RecordedDiagnostic {
        severity: severity.to_owned(),
        phase: phase.to_owned(),
        code: code.map(str::to_owned),
        diagnostic_id: id.map(|value| value.code().to_owned()),
        issue: issue.map(str::to_owned),
        args: Vec::new(),
        span: Some(RecordedSpan { start: 0, end: 4 }),
        line: Some(1),
    }
}

#[test]
fn replays_real_singular_plural_and_unrelated_backend_target_fixtures() -> Result<(), String> {
    // 1. Singular `diagnostic` reject -> ExpectedReject
    let (singular_inv, singular_ref) =
        replay_fixture("corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab")?;
    let singular_judged = judge_case_outcome(&singular_inv, &singular_ref, None);
    assert_eq!(singular_judged.schema, OUTCOME_SCHEMA_VERSION);
    assert_eq!(singular_judged.outcome, OutcomeKind::ExpectedReject);
    assert_eq!(singular_judged.refusal_class.as_deref(), Some("designed"));
    assert_eq!(singular_judged.expected_reject_tokens, vec!["E1145"]);
    assert_eq!(singular_judged.reject_checks.len(), 1);
    assert_eq!(
        singular_judged.reject_checks[0].status,
        TokenMatchStatus::Matched
    );

    // 2. Plural `diagnostics` reject -> ExpectedReject
    let (plural_inv, plural_ref) =
        replay_fixture("corpus/reference/reject/conversion-via-value-value-la/main.fab")?;
    let plural_judged = judge_case_outcome(&plural_inv, &plural_ref, None);
    assert_eq!(plural_judged.outcome, OutcomeKind::ExpectedReject);
    assert_eq!(plural_judged.refusal_class.as_deref(), Some("designed"));
    assert_eq!(plural_judged.expected_reject_tokens, vec!["E1362"]);
    assert_eq!(
        plural_judged.reject_checks[0].status,
        TokenMatchStatus::Matched
    );

    // 3. Positive with unrelated `[case.targets.c] diagnostics = ["E1765"]` -> Emitted
    let (smoke_inv, smoke_ref) =
        replay_fixture("corpus/reference/smoke/sparsa/sparsa-codegen-smoke.fab")?;
    assert!(smoke_inv.target_overrides.contains_key("c"));
    let smoke_judged = judge_case_outcome(&smoke_inv, &smoke_ref, None);
    assert!(smoke_judged.expected_reject_tokens.is_empty());
    assert!(smoke_judged.ignored_target_overrides.contains_key("c"));
    assert_eq!(smoke_judged.outcome, OutcomeKind::Emitted);

    Ok(())
}

#[test]
fn bound_target_does_not_suppress_source_expectations() -> Result<(), String> {
    let mut inv = base_inventory(vec!["E1145".to_owned()]);
    inv.bound_target = Some("rust".to_owned());
    inv.target_overrides.insert(
        "c".to_owned(),
        TargetOverrideSummary {
            accepts: false,
            rejects: true,
            diagnostics: vec!["E1765".to_owned()],
            has_expect: false,
        },
    );
    let resolved = resolve_source_expectations(&inv)?;
    assert_eq!(resolved.bound_target.as_deref(), Some("rust"));
    assert_eq!(resolved.expected_reject_tokens, vec!["E1145"]);
    assert!(resolved.ignored_target_overrides.contains_key("c"));
    Ok(())
}

#[test]
fn missing_reject_token_yields_unexpected_reject() {
    let inv = base_inventory(vec!["E1145".to_owned(), "E1362".to_owned()]);
    let mut reference = base_reference(ReferenceStatus::Failed, ReferenceStage::SourceAnalysis);
    reference.source_diagnostics.push(diag(
        "error",
        "analysis",
        Some("E1145"),
        Some(DiagnosticId::FormatTypeUnsupported),
        None,
    ));

    let judged = judge_case_outcome(&inv, &reference, None);
    assert_eq!(judged.outcome, OutcomeKind::UnexpectedReject);
    assert_eq!(judged.reject_checks[0].status, TokenMatchStatus::Matched);
    assert_eq!(judged.reject_checks[1].status, TokenMatchStatus::Missing);
}

#[test]
fn wrong_phase_error_cannot_satisfy_expected_semantic_diagnostic() {
    // Flat semantic code E1145 reported in `parse` phase must fail.
    let inv_flat = base_inventory(vec!["E1145".to_owned()]);
    let mut ref_flat = base_reference(ReferenceStatus::Failed, ReferenceStage::SourceAnalysis);
    ref_flat.source_diagnostics.push(diag(
        "error",
        "parse",
        Some("E1145"),
        Some(DiagnosticId::FormatTypeUnsupported),
        None,
    ));
    let judged_flat = judge_case_outcome(&inv_flat, &ref_flat, None);
    assert_eq!(judged_flat.outcome, OutcomeKind::UnexpectedReject);
    assert_eq!(
        judged_flat.reject_checks[0].status,
        TokenMatchStatus::WrongPhase
    );
    assert_eq!(
        judged_flat.reject_checks[0].expected_phase,
        Some(PhaseFamily::Semantic)
    );

    // Legacy SEM010:type_mismatch reported in `parse` phase must fail.
    let inv_legacy = base_inventory(vec!["SEM010:type_mismatch".to_owned()]);
    let mut ref_legacy = base_reference(ReferenceStatus::Failed, ReferenceStage::SourceAnalysis);
    ref_legacy.source_diagnostics.push(diag(
        "error",
        "parse",
        Some("SEM010"),
        None,
        Some("type_mismatch"),
    ));
    let judged_legacy = judge_case_outcome(&inv_legacy, &ref_legacy, None);
    assert_eq!(judged_legacy.outcome, OutcomeKind::UnexpectedReject);
    assert_eq!(
        judged_legacy.reject_checks[0].status,
        TokenMatchStatus::WrongPhase
    );
    assert_eq!(
        expected_phase_family("PARSE001:expected"),
        Some(PhaseFamily::Parse)
    );
    assert_eq!(
        expected_phase_family("LEX001:unterminated"),
        Some(PhaseFamily::Lex)
    );
    assert_eq!(
        expected_phase_family("CODEGEN001:unsupported"),
        Some(PhaseFamily::Codegen)
    );

    // Caller-supplied phase map enforces exact phase for any unmapped flat code too.
    let mut phases = BTreeMap::new();
    phases.insert("E1145".to_owned(), PhaseFamily::Semantic);
    let judged_hinted = judge_case_outcome_with_phases(&inv_flat, &ref_flat, None, Some(&phases));
    assert_eq!(judged_hinted.outcome, OutcomeKind::UnexpectedReject);
    assert_eq!(
        judged_hinted.reject_checks[0].status,
        TokenMatchStatus::WrongPhase
    );
}

#[test]
fn multiset_comparison_detects_duplicate_and_multiplicity_mismatches() {
    let mut first = diag(
        "error",
        "analysis",
        Some("E1145"),
        Some(DiagnosticId::FormatTypeUnsupported),
        None,
    );
    first.args.push(RecordedDiagnosticArg {
        name: "b".to_owned(),
        value: "2".to_owned(),
    });
    first.args.push(RecordedDiagnosticArg {
        name: "a".to_owned(),
        value: "1".to_owned(),
    });

    let mut reordered = first.clone();
    reordered.span = Some(RecordedSpan { start: 20, end: 25 });
    reordered.line = Some(9);
    reordered.args.reverse();

    let key_a = DiagnosticKey::from_recorded(&first);
    let key_b = DiagnosticKey::from_recorded(&reordered);
    assert_eq!(key_a, key_b);

    let summary = summarize_diagnostics(&[first, reordered]);
    assert_eq!(summary.len(), 1);
    assert_eq!(summary[0].multiplicity, 2);
    assert_eq!(summary[0].locations.len(), 2);

    let diff_mismatch = compare_diagnostic_multisets(&[key_a.clone()], &[key_a.clone(), key_b]);
    assert!(!diff_mismatch.matches);
    assert!(diff_mismatch.missing.is_empty());
    assert!(diff_mismatch.extra.is_empty());
    assert_eq!(diff_mismatch.count_mismatches.len(), 1);
    assert_eq!(diff_mismatch.count_mismatches[0].expected_count, 1);
    assert_eq!(diff_mismatch.count_mismatches[0].observed_count, 2);

    let other_key = DiagnosticKey::from_recorded(&diag(
        "error",
        "analysis",
        Some("E1362"),
        Some(DiagnosticId::ConversionViaUnknownHint),
        None,
    ));
    let diff_missing_extra = compare_diagnostic_multisets(&[key_a], &[other_key]);
    assert!(!diff_missing_extra.matches);
    assert_eq!(diff_missing_extra.missing.len(), 1);
    assert_eq!(diff_missing_extra.extra.len(), 1);
}

#[test]
fn unexpected_error_and_unexpected_accept_are_distinguished() {
    let pos_inv = base_inventory(Vec::new());
    let mut pos_ref = base_reference(ReferenceStatus::Failed, ReferenceStage::SourceAnalysis);
    pos_ref.source_diagnostics.push(diag(
        "error",
        "analysis",
        Some("E1145"),
        Some(DiagnosticId::FormatTypeUnsupported),
        None,
    ));
    assert_eq!(
        judge_case_outcome(&pos_inv, &pos_ref, None).outcome,
        OutcomeKind::UnexpectedReject
    );

    let rej_inv = base_inventory(vec!["E1145".to_owned()]);
    let rej_ref = base_reference(ReferenceStatus::Emitted, ReferenceStage::Complete);
    assert_eq!(
        judge_case_outcome(&rej_inv, &rej_ref, None).outcome,
        OutcomeKind::UnexpectedAccept
    );
}

#[test]
fn post_source_and_normalization_failures_are_never_expected_reject() {
    let rej_inv = base_inventory(vec!["E1145".to_owned()]);

    // Post-source emitter failure on a reject case -> InfrastructureFailure
    let mut emit_fail = base_reference(ReferenceStatus::Failed, ReferenceStage::Emit);
    emit_fail.post_source_diagnostics.push(diag(
        "error",
        "codegen",
        Some("E1145"),
        Some(DiagnosticId::FormatTypeUnsupported),
        None,
    ));
    let emit_judged = judge_case_outcome(&rej_inv, &emit_fail, None);
    assert_eq!(emit_judged.outcome, OutcomeKind::InfrastructureFailure);
    assert_eq!(emit_judged.post_source_errors.len(), 1);

    // Post-source revalidation failure -> InfrastructureFailure
    let revalidate_fail = base_reference(ReferenceStatus::Failed, ReferenceStage::Revalidate);
    assert_eq!(
        judge_case_outcome(&rej_inv, &revalidate_fail, None).outcome,
        OutcomeKind::InfrastructureFailure
    );

    // Normalization failure on previously accepted input -> InfrastructureFailure (even on reject)
    let emitted_ref = base_reference(ReferenceStatus::Emitted, ReferenceStage::Complete);
    let norm_fail = NormalizationOutcomeInput {
        status: NormalizationStatus::Failed,
        stage: "format".to_owned(),
        reason: Some("formatter rejected accepted program".to_owned()),
        diagnostics: vec![diag(
            "error",
            "tool",
            Some("E0002"),
            Some(DiagnosticId::CodegenSourceReemissionFailed),
            None,
        )],
    };
    let norm_judged = judge_case_outcome(&rej_inv, &emitted_ref, Some(&norm_fail));
    assert_eq!(norm_judged.outcome, OutcomeKind::InfrastructureFailure);
    assert_eq!(norm_judged.normalization_errors.len(), 1);

    // Source reject where expected token appears only in post_source_diagnostics -> UnexpectedReject
    let mut post_only_ref = base_reference(ReferenceStatus::Failed, ReferenceStage::SourceAnalysis);
    post_only_ref.source_diagnostics.push(diag(
        "error",
        "analysis",
        Some("E0877"),
        Some(DiagnosticId::ExpressionTypeMismatch),
        None,
    ));
    post_only_ref.post_source_diagnostics.push(diag(
        "error",
        "analysis",
        Some("E1145"),
        Some(DiagnosticId::FormatTypeUnsupported),
        None,
    ));
    let post_only_judged = judge_case_outcome(&rej_inv, &post_only_ref, None);
    assert_eq!(post_only_judged.outcome, OutcomeKind::UnexpectedReject);
    assert_eq!(
        post_only_judged.reject_checks[0].status,
        TokenMatchStatus::PostSourceOnly
    );
}

#[test]
fn classifies_capability_refusal_missing_context_and_unsupported_document() {
    let pos_inv = base_inventory(Vec::new());

    // Capability refusal (NotYet)
    let mut cap_ref = base_reference(ReferenceStatus::Failed, ReferenceStage::SourceAnalysis);
    cap_ref.source_diagnostics.push(diag(
        "error",
        "codegen",
        Some("E1765"),
        Some(DiagnosticId::CodegenUnsupportedNotYet),
        None,
    ));
    let cap_judged = judge_case_outcome(&pos_inv, &cap_ref, None);
    assert_eq!(cap_judged.outcome, OutcomeKind::CapabilityRefusal);
    assert_eq!(cap_judged.refusal_class.as_deref(), Some("not-yet"));

    // Missing context (LibraryLocalePackLoadFailed)
    let mut ctx_ref = base_reference(ReferenceStatus::Failed, ReferenceStage::Prepare);
    ctx_ref.source_diagnostics.push(diag(
        "error",
        "io",
        Some("E0086"),
        Some(DiagnosticId::LibraryLocalePackLoadFailed),
        None,
    ));
    assert_eq!(
        judge_case_outcome(&pos_inv, &ctx_ref, None).outcome,
        OutcomeKind::MissingContext
    );

    // Missing context (Io stage)
    let io_ref = base_reference(ReferenceStatus::Failed, ReferenceStage::Io);
    assert_eq!(
        judge_case_outcome(&pos_inv, &io_ref, None).outcome,
        OutcomeKind::MissingContext
    );

    // Unsupported document (SignedDocumentImmutable)
    let mut signed_ref = base_reference(ReferenceStatus::Failed, ReferenceStage::Prepare);
    signed_ref.source_diagnostics.push(diag(
        "error",
        "tool",
        Some("E1978"),
        Some(DiagnosticId::SignedDocumentImmutable),
        None,
    ));
    assert_eq!(
        judge_case_outcome(&pos_inv, &signed_ref, None).outcome,
        OutcomeKind::UnsupportedDocument
    );

    // Unsupported document (HeaderOnly normalization)
    let emitted_ref = base_reference(ReferenceStatus::Emitted, ReferenceStage::Complete);
    let header_only = NormalizationOutcomeInput {
        status: NormalizationStatus::HeaderOnly,
        stage: "format".to_owned(),
        reason: Some("header-only".to_owned()),
        diagnostics: Vec::new(),
    };
    assert_eq!(
        judge_case_outcome(&pos_inv, &emitted_ref, Some(&header_only)).outcome,
        OutcomeKind::UnsupportedDocument
    );

    // Unsupported document (test_only_deferred without normalization)
    let mut test_only_ref =
        base_reference(ReferenceStatus::TestOnlyDeferred, ReferenceStage::TestOnly);
    test_only_ref.test_only = true;
    test_only_ref.has_program = false;
    test_only_ref.has_test_section = true;
    assert_eq!(
        judge_case_outcome(&pos_inv, &test_only_ref, None).outcome,
        OutcomeKind::UnsupportedDocument
    );
}

#[test]
fn warnings_are_recorded_separately_and_never_cause_false_failure() {
    let inv = base_inventory(Vec::new());
    let mut reference = base_reference(ReferenceStatus::Emitted, ReferenceStage::Complete);
    reference.source_diagnostics.push(diag(
        "warning",
        "tool",
        Some("W0001"),
        Some(DiagnosticId::LocaleKeywordSuggestion),
        None,
    ));
    reference.post_source_diagnostics.push(diag(
        "info",
        "tool",
        Some("I0008"),
        Some(DiagnosticId::LocaleSpellingDeprecated),
        None,
    ));
    let norm = NormalizationOutcomeInput {
        status: NormalizationStatus::Succeeded,
        stage: "format".to_owned(),
        reason: None,
        diagnostics: vec![diag(
            "warning",
            "tool",
            Some("W0003"),
            Some(DiagnosticId::MixedScriptIdentifier),
            None,
        )],
    };

    let judged = judge_case_outcome(&inv, &reference, Some(&norm));
    assert_eq!(judged.outcome, OutcomeKind::Emitted);
    assert!(judged.source_errors.is_empty());
    assert!(judged.post_source_errors.is_empty());
    assert!(judged.normalization_errors.is_empty());
    assert_eq!(judged.warnings.len(), 3);
}

#[test]
fn all_corpus_reference_reject_tokens_resolve_to_authoritative_phases() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let inv_out = run_inventory(&suite, None)?;
    let mut missing = Vec::new();
    let mut seen_tokens = 0usize;

    for entry in &inv_out.entries {
        for token in &entry.reject_tokens {
            seen_tokens += 1;
            if expected_phase_family(token).is_none() || expected_phase_families(token).is_none() {
                missing.push(format!("{}: {token}", entry.path));
            }
        }
    }

    assert!(seen_tokens > 0, "expected corpus/reference reject tokens");
    assert!(
        missing.is_empty(),
        "unmapped corpus/reference reject token(s): {}",
        missing.join(", ")
    );

    // Explicitly verify previously misclassified and multi-phase codes.
    assert_eq!(expected_phase_family("E0350"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("E0194"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("E0392"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("E0400"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("E0406"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("E0410"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("E1439"), Some(PhaseFamily::Semantic));
    assert_eq!(expected_phase_family("E0897"), Some(PhaseFamily::Semantic));
    assert_eq!(expected_phase_family("E1438"), Some(PhaseFamily::Semantic));
    assert_eq!(expected_phase_family("E0085"), Some(PhaseFamily::Lex));
    assert_eq!(expected_phase_family("E0396"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("E0404"), Some(PhaseFamily::Parse));
    assert_eq!(
        expected_phase_families("E0324"),
        Some(&[PhaseFamily::Parse, PhaseFamily::Semantic][..])
    );
    assert_eq!(
        expected_phase_families("E1765"),
        Some(&[PhaseFamily::Codegen, PhaseFamily::Semantic][..])
    );
    assert_eq!(expected_phase_family("LEX001"), Some(PhaseFamily::Lex));
    assert_eq!(expected_phase_family("PARSE001"), Some(PhaseFamily::Parse));
    assert_eq!(expected_phase_family("SEM010"), Some(PhaseFamily::Semantic));
    assert_eq!(
        expected_phase_family("WARN001"),
        Some(PhaseFamily::Semantic)
    );
    Ok(())
}

#[test]
fn forged_e0897_parse_phase_and_unmapped_tokens_fail_closed() -> Result<(), String> {
    let (inv, reference) = replay_fixture(
        "corpus/reference/concept/go-import-conversion-required/go-import-conversion-required.fab",
    )?;
    let honest = judge_case_outcome(&inv, &reference, None);
    assert_eq!(honest.outcome, OutcomeKind::ExpectedReject);
    assert_eq!(honest.reject_checks[0].status, TokenMatchStatus::Matched);
    assert_eq!(
        honest.reject_checks[0].expected_phase,
        Some(PhaseFamily::Semantic)
    );

    let mut forged = reference;
    let mut changed = false;
    for diagnostic in &mut forged.source_diagnostics {
        if diagnostic.code.as_deref() == Some("E0897")
            || diagnostic.diagnostic_id.as_deref() == Some("E0897")
        {
            diagnostic.phase = "parse".to_owned();
            changed = true;
        }
    }
    assert!(changed, "expected E0897 diagnostic in replayed fixture");

    let rejected = judge_case_outcome(&inv, &forged, None);
    assert_eq!(rejected.outcome, OutcomeKind::UnexpectedReject);
    assert_eq!(
        rejected.reject_checks[0].status,
        TokenMatchStatus::WrongPhase
    );
    assert_eq!(
        rejected.reject_checks[0].expected_phase,
        Some(PhaseFamily::Semantic)
    );

    // Unmapped/unknown token without a caller phase hint must fail closed even if present in
    // source analysis diagnostics.
    let unmapped_inv = base_inventory(vec!["E9999".to_owned()]);
    let mut unmapped_ref = base_reference(ReferenceStatus::Failed, ReferenceStage::SourceAnalysis);
    unmapped_ref
        .source_diagnostics
        .push(diag("error", "analysis", Some("E9999"), None, None));
    let unmapped_judged = judge_case_outcome(&unmapped_inv, &unmapped_ref, None);
    assert_eq!(unmapped_judged.outcome, OutcomeKind::UnexpectedReject);
    assert_eq!(
        unmapped_judged.reject_checks[0].status,
        TokenMatchStatus::UnmappedPhase
    );
    assert_eq!(unmapped_judged.reject_checks[0].expected_phase, None);
    Ok(())
}

#[test]
fn volatile_binding_offsets_and_e1792_reason_are_excluded_from_diagnostic_key() -> Result<(), String>
{
    assert!(is_volatile_diagnostic_arg(Some("E0504"), "binding_start"));
    assert!(is_volatile_diagnostic_arg(Some("E0507"), "binding_end"));
    assert!(is_volatile_diagnostic_arg(Some("E1792"), "reason"));
    assert!(is_volatile_diagnostic_arg(Some("E0457"), "reason"));
    assert!(is_volatile_diagnostic_arg(Some("E0088"), "detail"));
    assert!(!is_volatile_diagnostic_arg(Some("E1439"), "reason"));
    assert!(!is_volatile_diagnostic_arg(Some("E1439"), "detail"));

    // 1. E0504 real fixture: binding_start / binding_end excluded from key, kept in volatile_args.
    let (e0504_inv, e0504_ref) =
        replay_fixture("corpus/reference/reject/math-word/function-prefix.fab")?;
    let e0504_judged = judge_case_outcome(&e0504_inv, &e0504_ref, None);
    assert_eq!(e0504_judged.outcome, OutcomeKind::ExpectedReject);
    let e0504_diag = e0504_ref
        .source_diagnostics
        .iter()
        .find(|d| d.code.as_deref() == Some("E0504") || d.diagnostic_id.as_deref() == Some("E0504"))
        .ok_or_else(|| "missing E0504 diagnostic".to_owned())?;
    let mut e0504_shifted = e0504_diag.clone();
    for arg in &mut e0504_shifted.args {
        if arg.name == "binding_start" {
            arg.value = "999".to_owned();
        } else if arg.name == "binding_end" {
            arg.value = "1003".to_owned();
        }
    }
    let e0504_key = DiagnosticKey::from_recorded(e0504_diag);
    let e0504_shifted_key = DiagnosticKey::from_recorded(&e0504_shifted);
    assert_eq!(e0504_key, e0504_shifted_key);
    assert!(
        e0504_key
            .args
            .iter()
            .all(|arg| arg.name != "binding_start" && arg.name != "binding_end")
    );
    let e0504_summary = summarize_diagnostics(std::slice::from_ref(e0504_diag));
    assert!(
        e0504_summary[0]
            .volatile_args
            .iter()
            .any(|arg| arg.name == "binding_start")
    );
    assert!(
        e0504_summary[0]
            .volatile_args
            .iter()
            .any(|arg| arg.name == "binding_end")
    );
    assert!(compare_diagnostic_multisets(&[e0504_key], &[e0504_shifted_key]).matches);

    // 2. E0507 real fixture: binding_start / binding_end excluded from key, kept in volatile_args.
    let (e0507_inv, e0507_ref) =
        replay_fixture("corpus/reference/reject/keyword-as-ident/print-stmt-local.fab")?;
    let e0507_judged = judge_case_outcome(&e0507_inv, &e0507_ref, None);
    assert_eq!(e0507_judged.outcome, OutcomeKind::ExpectedReject);
    let e0507_diag = e0507_ref
        .source_diagnostics
        .iter()
        .find(|d| d.code.as_deref() == Some("E0507") || d.diagnostic_id.as_deref() == Some("E0507"))
        .ok_or_else(|| "missing E0507 diagnostic".to_owned())?;
    let mut e0507_shifted = e0507_diag.clone();
    for arg in &mut e0507_shifted.args {
        if arg.name == "binding_start" || arg.name == "binding_end" {
            arg.value = "4242".to_owned();
        }
    }
    let e0507_key = DiagnosticKey::from_recorded(e0507_diag);
    let e0507_shifted_key = DiagnosticKey::from_recorded(&e0507_shifted);
    assert_eq!(e0507_key, e0507_shifted_key);
    assert!(
        e0507_key
            .args
            .iter()
            .all(|arg| arg.name != "binding_start" && arg.name != "binding_end")
    );
    let e0507_summary = summarize_diagnostics(std::slice::from_ref(e0507_diag));
    assert!(
        e0507_summary[0]
            .volatile_args
            .iter()
            .any(|arg| arg.name == "binding_start")
    );
    assert!(compare_diagnostic_multisets(&[e0507_key], &[e0507_shifted_key]).matches);

    // 3. E1792 real fixture: rendered prose `reason` excluded from key, kept in volatile_args.
    let (e1792_inv, e1792_ref) =
        replay_fixture("corpus/reference/reject/nucleum/faber-kernel-empty-suffix-reject.fab")?;
    let e1792_judged = judge_case_outcome(&e1792_inv, &e1792_ref, None);
    assert_eq!(e1792_judged.outcome, OutcomeKind::ExpectedReject);
    let e1792_diag = e1792_ref
        .source_diagnostics
        .iter()
        .find(|d| d.code.as_deref() == Some("E1792") || d.diagnostic_id.as_deref() == Some("E1792"))
        .ok_or_else(|| "missing E1792 diagnostic".to_owned())?;
    let mut e1792_reworded = e1792_diag.clone();
    for arg in &mut e1792_reworded.args {
        if arg.name == "reason" {
            arg.value = "reworded English prose sentence".to_owned();
        }
    }
    let e1792_key = DiagnosticKey::from_recorded(e1792_diag);
    let e1792_reworded_key = DiagnosticKey::from_recorded(&e1792_reworded);
    assert_eq!(e1792_key, e1792_reworded_key);
    assert!(e1792_key.args.iter().all(|arg| arg.name != "reason"));
    let e1792_summary = summarize_diagnostics(std::slice::from_ref(e1792_diag));
    assert!(
        e1792_summary[0]
            .volatile_args
            .iter()
            .any(|arg| arg.name == "reason")
    );
    assert!(compare_diagnostic_multisets(&[e1792_key], &[e1792_reworded_key]).matches);

    // 4. Non-E1792 `reason` remains part of key identity.
    let mut non_e1792_a = diag(
        "error",
        "analysis",
        Some("E1439"),
        Some(DiagnosticId::NondumFunctionForTarget),
        None,
    );
    non_e1792_a.args.push(RecordedDiagnosticArg {
        name: "reason".to_owned(),
        value: "slug_a".to_owned(),
    });
    let mut non_e1792_b = non_e1792_a.clone();
    non_e1792_b.args[0].value = "slug_b".to_owned();
    assert_ne!(
        DiagnosticKey::from_recorded(&non_e1792_a),
        DiagnosticKey::from_recorded(&non_e1792_b)
    );
    Ok(())
}

#[test]
fn target_faber_accepts_overrides_shared_reject_for_real_fixtures() -> Result<(), String> {
    for path in [
        "corpus/reference/reject/const-store-policy/post-eval-assignment.fab",
        "corpus/reference/reject/typed-handled-conversion-refusal/main.fab",
    ] {
        let (inv, reference) = replay_fixture(path)?;
        assert!(
            inv.target_overrides
                .get("faber")
                .is_some_and(|summary| summary.accepts),
            "{path}: expected [case.targets.faber] accepts = true"
        );
        let resolved = resolve_source_expectations(&inv)?;
        assert!(
            resolved.expected_reject_tokens.is_empty(),
            "{path}: faber accepts must clear expected_reject_tokens"
        );
        let judged = judge_case_outcome(&inv, &reference, None);
        assert!(
            judged.expected_reject_tokens.is_empty(),
            "{path}: judged expected_reject_tokens must be empty"
        );
        assert_eq!(
            judged.outcome,
            OutcomeKind::Emitted,
            "{path}: expected Emitted, got {:?} ({:?})",
            judged.outcome,
            judged.reason
        );
    }
    Ok(())
}

#[test]
fn go_import_conversion_required_keeps_e0897_expected_reject() -> Result<(), String> {
    let (inv, reference) = replay_fixture(
        "corpus/reference/concept/go-import-conversion-required/go-import-conversion-required.fab",
    )?;
    assert_eq!(inv.bound_target.as_deref(), Some("go"));
    assert!(!inv.target_overrides.contains_key("faber"));
    let resolved = resolve_source_expectations(&inv)?;
    assert_eq!(resolved.expected_reject_tokens, vec!["E0897"]);
    let judged = judge_case_outcome(&inv, &reference, None);
    assert_eq!(judged.outcome, OutcomeKind::ExpectedReject);
    Ok(())
}

#[test]
fn unrelated_target_accepts_does_not_suppress_faber_reject() -> Result<(), String> {
    let mut inv = base_inventory(vec!["E1069".to_owned()]);
    inv.target_overrides.insert(
        "c".to_owned(),
        TargetOverrideSummary {
            accepts: true,
            rejects: false,
            diagnostics: Vec::new(),
            has_expect: false,
        },
    );
    let resolved = resolve_source_expectations(&inv)?;
    assert_eq!(resolved.expected_reject_tokens, vec!["E1069"]);
    assert!(
        resolved
            .ignored_target_overrides
            .get("c")
            .is_some_and(|summary| summary.accepts)
    );
    Ok(())
}

#[test]
fn target_accepts_conflicts_with_diagnostics_fails_closed() {
    let mut inv = base_inventory(Vec::new());
    inv.target_overrides.insert(
        "faber".to_owned(),
        TargetOverrideSummary {
            accepts: true,
            rejects: true,
            diagnostics: vec!["E1069".to_owned()],
            has_expect: false,
        },
    );
    let error = resolve_source_expectations(&inv)
        .err()
        .expect("accepts + diagnostics on the same target must fail");
    assert!(
        error.contains("accepts conflicts with diagnostics"),
        "{error}"
    );
}
