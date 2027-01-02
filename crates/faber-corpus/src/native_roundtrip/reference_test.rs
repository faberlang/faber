//! Real-fixture and integrity tests for `native_roundtrip::reference`.
//!
//! Uses real `corpus/reference` fixtures (English positive, Latin positive, shape-changing
//! positive, reject, and test-only) and structural unit tests for anti-cheat invariants.

use super::{
    REFERENCE_SCHEMA_VERSION, RecordedDiagnostic, ReferenceEntry, ReferenceStage, ReferenceStatus,
    run_reference, run_reference_with_mode, verify_reference_row_integrity,
    write_reference_outputs,
};
use faber_cli_core::commands::format::prepare_format_session;
use faber_cli_core::library::reconfigure_library_home_for_input_with_override;
use radix::module::driver::faber_format::{ReemitGeneratorMode, reemit_faber_staged_with_mode};
use radix::module::driver::peel_raw_source;
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn single_row(
    suite: &Path,
    case_path: &str,
) -> Result<(super::ReferenceOutput, ReferenceEntry), String> {
    let output = run_reference(suite, Some(Path::new(case_path)), None)?;
    assert_eq!(output.entries.len(), 1);
    let row = output
        .entries
        .first()
        .cloned()
        .ok_or_else(|| format!("missing reference row for {case_path}"))?;
    Ok((output, row))
}

#[test]
fn captures_english_latin_reject_and_test_only_fixtures() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let out_dir = tempfile::tempdir().map_err(|error| error.to_string())?;

    // English positive
    let (en_out, en_row) = single_row(
        &suite,
        "corpus/reference/case/sections/program-and-tests.fab",
    )?;
    write_reference_outputs(out_dir.path(), &en_out)?;
    assert_eq!(en_row.locale, "en");
    assert_eq!(en_row.status, ReferenceStatus::Emitted);
    assert_eq!(en_row.stage, ReferenceStage::Complete);
    assert!(en_row.analysis_ran);
    assert!(en_row.generator_invoked);
    assert!(!en_row.generator_substituted);
    assert!(en_row.reanalysis_ran);
    assert!(en_row.reanalysis_passed);
    assert!(en_row.raw_program_sha256.is_some());
    assert!(en_row.raw_program_blob.is_some());
    assert!(en_row.post_source_diagnostics.is_empty());
    verify_reference_row_integrity(&en_row, out_dir.path())?;

    // Latin positive
    let (la_out, la_row) = single_row(&suite, "corpus/reference/case/sections/latin-sections.fab")?;
    write_reference_outputs(out_dir.path(), &la_out)?;
    assert_eq!(la_row.locale, "la");
    assert_eq!(la_row.status, ReferenceStatus::Emitted);
    assert_eq!(la_row.stage, ReferenceStage::Complete);
    assert!(la_row.analysis_ran);
    assert!(la_row.generator_invoked);
    assert!(la_row.reanalysis_ran);
    assert!(la_row.reanalysis_passed);
    assert!(la_row.raw_program_sha256.is_some());
    assert!(la_row.raw_program_blob.is_some());
    assert!(la_row.post_source_diagnostics.is_empty());
    verify_reference_row_integrity(&la_row, out_dir.path())?;

    // Shape-changing positive (emitted raw body genuinely differs from original peeled body)
    let (changed_out, changed_row) = single_row(
        &suite,
        "corpus/reference/type/intervallum/range-inclusion.fab",
    )?;
    write_reference_outputs(out_dir.path(), &changed_out)?;
    assert_eq!(changed_row.locale, "en");
    assert_eq!(changed_row.status, ReferenceStatus::Emitted);
    assert_eq!(changed_row.stage, ReferenceStage::Complete);
    assert!(changed_row.analysis_ran);
    assert!(changed_row.generator_invoked);
    assert!(changed_row.reanalysis_ran);
    assert!(changed_row.reanalysis_passed);
    assert_eq!(changed_row.body_changed_from_source, Some(true));
    assert_ne!(
        changed_row.raw_program_sha256,
        changed_row.source_body_sha256
    );
    assert_eq!(changed_out.summary.body_changed_count, 1);
    verify_reference_row_integrity(&changed_row, out_dir.path())?;

    // Reject fixture (fails at source_analysis, no success payload, structured diagnostics)
    let (rej_out, rej_row) = single_row(
        &suite,
        "corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab",
    )?;
    write_reference_outputs(out_dir.path(), &rej_out)?;
    assert_eq!(rej_row.status, ReferenceStatus::Failed);
    assert_eq!(rej_row.stage, ReferenceStage::SourceAnalysis);
    assert!(rej_row.analysis_ran);
    assert!(!rej_row.generator_invoked);
    assert!(!rej_row.reanalysis_ran);
    assert!(!rej_row.reanalysis_passed);
    assert!(rej_row.raw_program_sha256.is_none());
    assert!(rej_row.raw_program_bytes.is_none());
    assert!(rej_row.raw_program_blob.is_none());
    assert!(rej_row.body_changed_from_source.is_none());
    assert!(!rej_row.source_diagnostics.is_empty());
    assert!(rej_row.post_source_diagnostics.is_empty());
    verify_reference_row_integrity(&rej_row, out_dir.path())?;

    // Test-only fixture (explicitly deferred, no fake empty program)
    let (test_out, test_row) =
        single_row(&suite, "corpus/reference/case/sections/test-only-file.fab")?;
    write_reference_outputs(out_dir.path(), &test_out)?;
    assert!(test_row.test_only);
    assert_eq!(test_row.status, ReferenceStatus::TestOnlyDeferred);
    assert_eq!(test_row.stage, ReferenceStage::TestOnly);
    assert!(!test_row.analysis_ran);
    assert!(!test_row.generator_invoked);
    assert!(!test_row.reanalysis_ran);
    assert!(!test_row.reanalysis_passed);
    assert!(test_row.raw_program_sha256.is_none());
    assert!(test_row.raw_program_bytes.is_none());
    assert!(test_row.raw_program_blob.is_none());
    assert!(test_row.body_changed_from_source.is_none());
    verify_reference_row_integrity(&test_row, out_dir.path())?;

    Ok(())
}

#[test]
fn disabled_generator_and_sentinel_injection_fail_closed() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let case = Path::new("corpus/reference/case/sections/program-and-tests.fab");

    let disabled =
        run_reference_with_mode(&suite, Some(case), None, &ReemitGeneratorMode::Disabled)?;
    let disabled_row = disabled
        .entries
        .first()
        .ok_or_else(|| "missing disabled-generator row".to_owned())?;
    assert_eq!(disabled_row.status, ReferenceStatus::Failed);
    assert_eq!(disabled_row.stage, ReferenceStage::Emit);
    assert!(disabled_row.analysis_ran);
    assert!(!disabled_row.generator_invoked);
    assert!(!disabled_row.reanalysis_ran);
    assert!(!disabled_row.reanalysis_passed);
    assert!(disabled_row.raw_program_sha256.is_none());
    assert!(disabled_row.raw_program_blob.is_none());
    assert!(!disabled_row.post_source_diagnostics.is_empty());

    let sentinel = run_reference_with_mode(
        &suite,
        Some(case),
        None,
        &ReemitGeneratorMode::InjectSentinel("# SENTINEL_CHEAT_BODY\n".to_owned()),
    )?;
    let sentinel_row = sentinel
        .entries
        .first()
        .ok_or_else(|| "missing sentinel row".to_owned())?;
    assert_eq!(sentinel_row.status, ReferenceStatus::Failed);
    assert_eq!(sentinel_row.stage, ReferenceStage::Revalidate);
    assert!(sentinel_row.analysis_ran);
    assert!(!sentinel_row.generator_invoked);
    assert!(sentinel_row.generator_substituted);
    assert!(sentinel_row.reanalysis_ran);
    assert!(!sentinel_row.reanalysis_passed);
    assert!(sentinel_row.raw_program_sha256.is_none());
    assert!(sentinel_row.raw_program_blob.is_none());
    assert!(!sentinel_row.post_source_diagnostics.is_empty());

    // Exact peeled body substitution still fails closed because FaberCodegen did not execute.
    let range_rel = Path::new("corpus/reference/type/intervallum/range-inclusion.fab");
    let range_abs = repo_root().join(range_rel);
    let range_src = fs::read_to_string(&range_abs).map_err(|error| error.to_string())?;
    let peeled_body = peel_raw_source(&range_abs.display().to_string(), &range_src)
        .map_err(|error| error.to_string())?
        .body
        .to_owned();
    let exact_sub = run_reference_with_mode(
        &suite,
        Some(range_rel),
        None,
        &ReemitGeneratorMode::InjectSentinel(peeled_body),
    )?;
    let exact_row = exact_sub
        .entries
        .first()
        .ok_or_else(|| "missing exact-body sentinel row".to_owned())?;
    assert!(!exact_row.generator_invoked);
    assert!(exact_row.generator_substituted);
    assert_eq!(exact_row.status, ReferenceStatus::Failed);
    assert_eq!(exact_row.stage, ReferenceStage::Emit);
    assert!(exact_row.raw_program_sha256.is_none());
    assert!(exact_row.raw_program_blob.is_none());

    // Truncated real fixture body triggers E0049 and retains both failed_generated_body and
    // underlying structured reanalysis diagnostics (never placed in `output`).
    let case_abs = repo_root().join(case);
    let case_src = fs::read_to_string(&case_abs).map_err(|error| error.to_string())?;
    let case_body = peel_raw_source(&case_abs.display().to_string(), &case_src)
        .map_err(|error| error.to_string())?
        .body
        .to_owned();
    let (truncated_body, _) = case_body
        .rsplit_once('}')
        .ok_or_else(|| "expected closing brace in program-and-tests.fab".to_owned())?;
    let broken_body = truncated_body.to_owned();
    let lib_home = repo_root().join("native");
    reconfigure_library_home_for_input_with_override(Some(&lib_home), &case_abs, true);
    let prepared = prepare_format_session(&case_abs, &case_src)
        .map_err(|diag| format!("prepare_format_session failed: {}", diag.message))?;
    let emit_pack = prepared
        .session
        .config
        .locale_pack
        .clone()
        .ok_or_else(|| "missing locale pack".to_owned())?;
    let staged_broken = reemit_faber_staged_with_mode(
        &prepared.session,
        &emit_pack,
        &prepared.context_path.display().to_string(),
        &case_src,
        &ReemitGeneratorMode::InjectSentinel(broken_body.clone()),
    );
    assert!(staged_broken.output.is_none());
    assert!(!staged_broken.generator_invoked);
    assert!(staged_broken.generator_substituted);
    assert_eq!(
        staged_broken.failed_generated_body.as_deref(),
        Some(broken_body.as_str())
    );
    assert!(
        staged_broken
            .post_source_diagnostics
            .iter()
            .any(|diag| diag.code == Some("E0049"))
    );
    assert!(!staged_broken.reanalysis_diagnostics.is_empty());

    let broken_ref = run_reference_with_mode(
        &suite,
        Some(case),
        None,
        &ReemitGeneratorMode::InjectSentinel(broken_body),
    )?;
    let broken_row = broken_ref
        .entries
        .first()
        .ok_or_else(|| "missing broken-body sentinel row".to_owned())?;
    assert_eq!(broken_row.status, ReferenceStatus::Failed);
    assert_eq!(broken_row.stage, ReferenceStage::Revalidate);
    assert!(!broken_row.generator_invoked);
    assert!(broken_row.generator_substituted);
    assert!(!broken_row.reanalysis_diagnostics.is_empty());

    Ok(())
}

#[test]
fn integrity_guard_rejects_tampered_rows_and_blobs() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let out_dir = tempfile::tempdir().map_err(|error| error.to_string())?;
    let (en_out, valid_row) = single_row(
        &suite,
        "corpus/reference/case/sections/program-and-tests.fab",
    )?;
    write_reference_outputs(out_dir.path(), &en_out)?;
    verify_reference_row_integrity(&valid_row, out_dir.path())?;

    // Missing generator_invoked
    let mut no_gen = valid_row.clone();
    no_gen.generator_invoked = false;
    assert!(verify_reference_row_integrity(&no_gen, out_dir.path()).is_err());

    // Generator output marked substituted on emitted row
    let mut substituted = valid_row.clone();
    substituted.generator_substituted = true;
    assert!(verify_reference_row_integrity(&substituted, out_dir.path()).is_err());

    // Missing reanalysis_passed
    let mut no_reval = valid_row.clone();
    no_reval.reanalysis_passed = false;
    assert!(verify_reference_row_integrity(&no_reval, out_dir.path()).is_err());

    // Missing blob path
    let mut no_blob = valid_row.clone();
    no_blob.raw_program_blob = None;
    assert!(verify_reference_row_integrity(&no_blob, out_dir.path()).is_err());

    // Error diagnostic smuggled onto emitted row
    let mut with_err = valid_row.clone();
    with_err.source_diagnostics.push(RecordedDiagnostic {
        severity: "error".to_owned(),
        phase: "typecheck".to_owned(),
        code: Some("E0001".to_owned()),
        diagnostic_id: None,
        issue: None,
        args: Vec::new(),
        span: None,
        line: None,
    });
    assert!(verify_reference_row_integrity(&with_err, out_dir.path()).is_err());

    // Failed row carrying success payload
    let mut fake_fail = valid_row.clone();
    fake_fail.status = ReferenceStatus::Failed;
    fake_fail.stage = ReferenceStage::SourceAnalysis;
    assert!(verify_reference_row_integrity(&fake_fail, out_dir.path()).is_err());

    // Test-only row carrying success payload
    let fake_test_only = ReferenceEntry {
        schema: REFERENCE_SCHEMA_VERSION,
        test_only: true,
        status: ReferenceStatus::TestOnlyDeferred,
        stage: ReferenceStage::TestOnly,
        analysis_ran: false,
        generator_invoked: false,
        reanalysis_ran: false,
        reanalysis_passed: false,
        ..valid_row.clone()
    };
    assert!(verify_reference_row_integrity(&fake_test_only, out_dir.path()).is_err());

    // Tampered blob bytes on disk
    let blob_rel = valid_row
        .raw_program_blob
        .as_deref()
        .ok_or_else(|| "missing blob path".to_owned())?;
    let blob_path = out_dir.path().join(blob_rel);
    fs::write(&blob_path, "sentinel tamper").map_err(|error| error.to_string())?;
    assert!(verify_reference_row_integrity(&valid_row, out_dir.path()).is_err());

    Ok(())
}
