//! Real-fixture, parity, fail-closed, and integrity tests for `native_roundtrip::normalize`.
//!
//! Uses real `corpus/reference` fixtures only (no embedded Faber source strings).

use super::{
    NORMALIZE_SCHEMA_VERSION, NormalizeEntry, NormalizeOutput, NormalizeStage, NormalizeStatus,
    canonicalize_document, emit_reference_sections_and_reconstruct, run_normalize,
    verify_normalize_row_integrity, write_normalize_outputs,
};
use crate::native_roundtrip::reference::RecordedDiagnostic;
use faber_cli_core::commands::format::{
    BatchReconstructError, BatchSingleDocProbe, prepare_format_session, probe_single_doc_canonical,
    reconstruct_document_for_batch,
};
use radix::module::driver::faber_format::reemit_faber_test_section_staged;
use radix::module::driver::{FormatStyle, split_frontmatter};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn library_home() -> PathBuf {
    repo_root().join("native")
}

fn single_row(suite: &Path, case_path: &str) -> Result<(NormalizeOutput, NormalizeEntry), String> {
    let output = run_normalize(suite, Some(Path::new(case_path)), None)?;
    assert_eq!(output.entries.len(), 1);
    let row = output
        .entries
        .first()
        .cloned()
        .ok_or_else(|| format!("missing normalize row for {case_path}"))?;
    Ok((output, row))
}

fn read_blob_text(out_dir: &Path, rel: &str) -> Result<String, String> {
    fs::read_to_string(out_dir.join(rel)).map_err(|error| error.to_string())
}

#[test]
fn test_only_english_and_latin_fixtures_emit_reconstruct_and_canonicalize() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let lib = library_home();
    let out_dir = tempfile::tempdir().map_err(|error| error.to_string())?;

    for (case_path, expected_locale) in [
        ("corpus/reference/case/sections/test-only-file.fab", "en"),
        ("corpus/reference/case/tensor/host-tensor-test.fab", "la"),
    ] {
        let (output, row) = single_row(&suite, case_path)?;
        write_normalize_outputs(out_dir.path(), &output)?;
        assert!(row.test_only, "{case_path}: expected test_only");
        assert!(!row.has_program, "{case_path}: expected no program");
        assert!(row.has_test_section, "{case_path}: expected test section");
        assert_eq!(row.locale, expected_locale);
        assert_eq!(row.status, NormalizeStatus::Normalized);
        assert_eq!(row.stage, NormalizeStage::Complete);
        assert!(row.program_flags.is_none());
        let test_flags = row
            .test_flags
            .ok_or_else(|| format!("{case_path}: missing test_flags"))?;
        assert!(test_flags.all_passed());
        assert!(row.raw_program.is_none());
        assert!(row.raw_test.is_some());
        assert!(row.reconstructed.is_some());
        assert!(row.canonical.is_some());
        assert!(!row.canonical_program_reemitted);
        assert!(row.canonical_test_reemitted);
        assert_eq!(output.summary.test_only_normalized_count, 1);
        verify_normalize_row_integrity(&row, out_dir.path())?;

        // Idempotency: canonical(canonical(R)) == canonical(R)
        let canon_rel = row
            .canonical
            .as_ref()
            .map(|r| r.blob.as_str())
            .ok_or_else(|| format!("{case_path}: missing canonical blob"))?;
        let canon_text = read_blob_text(out_dir.path(), canon_rel)?;
        let abs_path = repo_root().join(case_path);
        let second = canonicalize_document(&abs_path, &canon_text, &lib)
            .map_err(|err| format!("{case_path}: second canonicalize failed: {err:?}"))?;
        assert_eq!(second.document, canon_text, "{case_path}: not idempotent");
        assert!(!second.program_reemitted);
        assert!(second.test_reemitted);
    }

    Ok(())
}

#[test]
fn mixed_and_non_faber_sections_preserved_in_canonical_order() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let out_dir = tempfile::tempdir().map_err(|error| error.to_string())?;

    // Mixed program + test + expected stream
    let (mixed_out, mixed_row) = single_row(
        &suite,
        "corpus/reference/case/sections/program-and-tests.fab",
    )?;
    write_normalize_outputs(out_dir.path(), &mixed_out)?;
    assert_eq!(mixed_row.status, NormalizeStatus::Normalized);
    assert_eq!(mixed_row.stage, NormalizeStage::Complete);
    assert!(mixed_row.has_program && mixed_row.has_test_section && !mixed_row.test_only);
    assert!(mixed_row.program_flags.is_some_and(|f| f.all_passed()));
    assert!(mixed_row.test_flags.is_some_and(|f| f.all_passed()));
    assert!(mixed_row.canonical_program_reemitted);
    assert!(mixed_row.canonical_test_reemitted);
    assert_eq!(mixed_out.summary.mixed_test_normalized_count, 1);
    let mixed_canon = read_blob_text(
        out_dir.path(),
        &mixed_row
            .canonical
            .as_ref()
            .ok_or_else(|| "missing mixed canonical blob".to_owned())?
            .blob,
    )?;
    assert!(mixed_canon.contains("+++ faber\n"));
    assert!(mixed_canon.contains("+++ faber test\n"));
    assert!(mixed_canon.contains("+++ text stdout\n42"));
    verify_normalize_row_integrity(&mixed_row, out_dir.path())?;

    // Mixed module + @ public sibling contract + multiple tests
    let (mod_out, mod_row) = single_row(
        &suite,
        "corpus/reference/case/sections/module-with-tests.fab",
    )?;
    write_normalize_outputs(out_dir.path(), &mod_out)?;
    assert_eq!(mod_row.status, NormalizeStatus::Normalized);
    assert_eq!(mod_row.stage, NormalizeStage::Complete);
    assert!(mod_row.canonical_program_reemitted && mod_row.canonical_test_reemitted);
    let mod_canon = read_blob_text(
        out_dir.path(),
        &mod_row
            .canonical
            .as_ref()
            .ok_or_else(|| "missing module canonical blob".to_owned())?
            .blob,
    )?;
    assert!(mod_canon.contains("+++ faber test\n"));
    assert!(mod_canon.contains("clamp(5, 0, 10)"));
    verify_normalize_row_integrity(&mod_row, out_dir.path())?;

    // License sections preserved verbatim
    let (lic_out, lic_row) = single_row(
        &suite,
        "corpus/reference/case/sections/license-sections.fab",
    )?;
    write_normalize_outputs(out_dir.path(), &lic_out)?;
    assert_eq!(lic_row.status, NormalizeStatus::Normalized);
    let lic_canon = read_blob_text(
        out_dir.path(),
        &lic_row
            .canonical
            .as_ref()
            .ok_or_else(|| "missing license canonical blob".to_owned())?
            .blob,
    )?;
    assert!(lic_canon.contains("+++ license mit\nSPDX-License-Identifier: MIT"));
    assert!(lic_canon.contains("+++ license apache-2.0\nSPDX-License-Identifier: Apache-2.0"));
    assert!(lic_canon.contains("+++ text stdout\n42"));
    verify_normalize_row_integrity(&lic_row, out_dir.path())?;

    // Lean sections preserved verbatim
    let (lean_out, lean_row) =
        single_row(&suite, "corpus/reference/case/sections/lean-sections.fab")?;
    write_normalize_outputs(out_dir.path(), &lean_out)?;
    assert_eq!(lean_row.status, NormalizeStatus::Normalized);
    let lean_canon = read_blob_text(
        out_dir.path(),
        &lean_row
            .canonical
            .as_ref()
            .ok_or_else(|| "missing lean canonical blob".to_owned())?
            .blob,
    )?;
    assert!(lean_canon.contains("+++ text stdout\n42"));
    assert!(lean_canon.contains("+++ lean model\ndef double (n : Int) : Int :="));
    assert!(lean_canon.contains("+++ lean proof\ntheorem double_eq_two_mul"));
    verify_normalize_row_integrity(&lean_row, out_dir.path())?;

    Ok(())
}

#[test]
fn canonical_matches_format_single_doc_with_style_byte_for_byte() -> Result<(), String> {
    let lib = library_home();

    // Program-only documents must match `format_single_doc_with_style(Canonical)` byte-for-byte
    // on the EXACT same input (`&reconstructed.reconstructed`).
    for rel in [
        "corpus/reference/case/sections/license-sections.fab",
        "corpus/reference/case/sections/lean-sections.fab",
        "corpus/reference/case/sections/latin-sections.fab",
        "corpus/reference/type/intervallum/range-inclusion.fab",
    ] {
        let abs = repo_root().join(rel);
        let source = fs::read_to_string(&abs).map_err(|error| error.to_string())?;
        let reconstructed = emit_reference_sections_and_reconstruct(&abs, &source, &lib)
            .map_err(|err| format!("{rel}: reconstruct failed: {err:?}"))?;
        assert!(
            reconstructed.raw_test.is_none(),
            "{rel}: expected program-only fixture"
        );
        let canon = canonicalize_document(&abs, &reconstructed.reconstructed, &lib)
            .map_err(|err| format!("{rel}: canonicalize failed: {err:?}"))?;
        let probed = probe_single_doc_canonical(&abs, &reconstructed.reconstructed)
            .map_err(|status| format!("{rel}: probe_single_doc_canonical failed with {status}"))?;
        match probed {
            BatchSingleDocProbe::Full(expected) => {
                assert_eq!(
                    canon.document, expected,
                    "{rel}: canonicalize_document drifted from format_single_doc_with_style(Canonical)"
                );
            }
            BatchSingleDocProbe::HeaderOnly { reason, .. } => {
                return Err(format!(
                    "{rel}: expected Full from probe, got HeaderOnly: {reason}"
                ));
            }
        }

        // Also assert idempotency of `canonicalize_document`
        let again = canonicalize_document(&abs, &canon.document, &lib)
            .map_err(|err| format!("{rel}: idempotent canonicalize failed: {err:?}"))?;
        assert_eq!(again.document, canon.document, "{rel}: not idempotent");
    }

    Ok(())
}

#[test]
fn test_bearing_full_section_canonical_contract_same_input() -> Result<(), String> {
    let lib = library_home();

    for (rel, expects_cli_diff_in_test_section) in [
        (
            "corpus/reference/case/sections/program-and-tests.fab",
            false,
        ),
        (
            "corpus/reference/case/sections/module-with-tests.fab",
            false,
        ),
        ("corpus/reference/keyword/genus/privata.fab", false),
        ("corpus/reference/case/sections/test-only-file.fab", false),
        ("corpus/reference/case/tensor/host-tensor-test.fab", true),
        (
            "corpus/reference/operator-group/store-rule/store-overflow-trap.fab",
            true,
        ),
        (
            "corpus/reference/operator-group/store-rule/store-rule-narrow-trap.fab",
            true,
        ),
    ] {
        let abs = repo_root().join(rel);
        let source = fs::read_to_string(&abs).map_err(|error| error.to_string())?;
        let reconstructed = emit_reference_sections_and_reconstruct(&abs, &source, &lib)
            .map_err(|err| format!("{rel}: reconstruct failed: {err:?}"))?;
        assert!(
            reconstructed.raw_test.is_some(),
            "{rel}: expected test-bearing fixture"
        );

        let same_input = &reconstructed.reconstructed;
        let canon = canonicalize_document(&abs, same_input, &lib)
            .map_err(|err| format!("{rel}: canonicalize failed: {err:?}"))?;
        let probed = probe_single_doc_canonical(&abs, same_input)
            .map_err(|status| format!("{rel}: probe_single_doc_canonical failed with {status}"))?;
        let expected = match probed {
            BatchSingleDocProbe::Full(expected) => expected,
            BatchSingleDocProbe::HeaderOnly { reason, .. } => {
                return Err(format!(
                    "{rel}: expected Full from probe, got HeaderOnly: {reason}"
                ));
            }
        };

        // Idempotency on all 7 test-bearing fixtures.
        let again = canonicalize_document(&abs, &canon.document, &lib)
            .map_err(|err| format!("{rel}: idempotent canonicalize failed: {err:?}"))?;
        assert_eq!(again.document, canon.document, "{rel}: not idempotent");

        if expects_cli_diff_in_test_section {
            // CLI preserves raw `+++ faber test` whereas full-section canonicalizer formats it.
            assert_ne!(
                canon.document, expected,
                "{rel}: expected full-section canonicalizer to differ from CLI inside `+++ faber test`"
            );

            let canon_split = split_frontmatter(&canon.document)
                .map_err(|error| format!("{rel}: split canonical failed: {error}"))?;
            let probe_split = split_frontmatter(&expected)
                .map_err(|error| format!("{rel}: split probed failed: {error}"))?;
            let canon_test = canon_split
                .test
                .ok_or_else(|| format!("{rel}: missing test section in canonical doc"))?;
            let probe_test = probe_split
                .test
                .ok_or_else(|| format!("{rel}: missing test section in probed doc"))?;

            let canon_before = &canon.document[..canon_test.byte_offset as usize];
            let canon_after =
                &canon.document[canon_test.byte_offset as usize + canon_test.content.len()..];
            let probe_before = &expected[..probe_test.byte_offset as usize];
            let probe_after =
                &expected[probe_test.byte_offset as usize + probe_test.content.len()..];
            assert_eq!(
                canon_before, probe_before,
                "{rel}: non-test prefix drifted from CLI"
            );
            assert_eq!(
                canon_after, probe_after,
                "{rel}: non-test suffix drifted from CLI"
            );

            // Verify `+++ faber test` matches `reemit_faber_test_section_staged(Canonical)`.
            let mut prepared = prepare_format_session(&abs, same_input).map_err(|diag| {
                format!("{rel}: prepare_format_session failed: {}", diag.message)
            })?;
            prepared.session.config.format_style = FormatStyle::Canonical;
            prepared.session.config.format_width = None;
            let emit_pack = prepared
                .session
                .config
                .locale_pack
                .clone()
                .ok_or_else(|| format!("{rel}: missing locale pack"))?;
            let staged_test = reemit_faber_test_section_staged(
                &prepared.session,
                &emit_pack,
                &prepared.context_path.display().to_string(),
                same_input,
            )
            .ok_or_else(|| format!("{rel}: missing staged test re-emission"))?;
            assert!(
                staged_test.success(),
                "{rel}: staged test re-emission failed"
            );
            let emitted_test = staged_test
                .output
                .ok_or_else(|| format!("{rel}: missing staged test output"))?
                .code;
            let trimmed = emitted_test.trim_end_matches('\n');
            let normalized_test = if trimmed.is_empty() {
                String::new()
            } else {
                format!("{trimmed}\n")
            };
            assert_eq!(
                canon_test.content, normalized_test,
                "{rel}: canonical `+++ faber test` body drifted from staged canonical re-emission"
            );
        } else {
            assert_eq!(
                canon.document, expected,
                "{rel}: already-canonical test-bearing fixture drifted from CLI on identical input"
            );
        }
    }

    Ok(())
}

#[test]
fn omitted_emitted_body_fails_closed_in_reconstruct() -> Result<(), String> {
    let mixed_path = repo_root().join("corpus/reference/case/sections/program-and-tests.fab");
    let mixed_src = fs::read_to_string(&mixed_path).map_err(|error| error.to_string())?;
    assert!(matches!(
        reconstruct_document_for_batch(&mixed_path, &mixed_src, None, None),
        Err(BatchReconstructError::MissingEmittedBody {
            section: "faber",
            ..
        })
    ));
    assert!(matches!(
        reconstruct_document_for_batch(&mixed_path, &mixed_src, Some(""), None),
        Err(BatchReconstructError::MissingEmittedBody {
            section: "faber test",
            ..
        })
    ));
    assert!(matches!(
        reconstruct_document_for_batch(&mixed_path, &mixed_src, None, Some("")),
        Err(BatchReconstructError::MissingEmittedBody {
            section: "faber",
            ..
        })
    ));

    let test_only_path = repo_root().join("corpus/reference/case/sections/test-only-file.fab");
    let test_only_src = fs::read_to_string(&test_only_path).map_err(|error| error.to_string())?;
    assert!(matches!(
        reconstruct_document_for_batch(&test_only_path, &test_only_src, None, None),
        Err(BatchReconstructError::MissingEmittedBody {
            section: "faber test",
            ..
        })
    ));

    let prog_only_path = repo_root().join("corpus/reference/case/sections/license-sections.fab");
    let prog_only_src = fs::read_to_string(&prog_only_path).map_err(|error| error.to_string())?;
    assert!(matches!(
        reconstruct_document_for_batch(&prog_only_path, &prog_only_src, None, None),
        Err(BatchReconstructError::MissingEmittedBody {
            section: "faber",
            ..
        })
    ));

    Ok(())
}

#[test]
fn header_only_and_reject_fixtures_fail_closed() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let lib = library_home();
    let out_dir = tempfile::tempdir().map_err(|error| error.to_string())?;

    // Real reject fixture: CLI helper falls back to HeaderOnly, batch canonicalizer fails closed.
    let reject_rel = "corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab";
    let reject_abs = repo_root().join(reject_rel);
    let reject_source = fs::read_to_string(&reject_abs).map_err(|error| error.to_string())?;
    let probed = probe_single_doc_canonical(&reject_abs, &reject_source)
        .map_err(|status| format!("expected HeaderOnly probe, got exit status {status}"))?;
    assert!(
        matches!(probed, BatchSingleDocProbe::HeaderOnly { .. }),
        "expected FormatDoc::HeaderOnly from format_single_doc_with_style on reject fixture"
    );

    let canon_err = match canonicalize_document(&reject_abs, &reject_source, &lib) {
        Ok(doc) => {
            return Err(format!(
                "canonicalize_document unexpectedly accepted reject fixture: {}",
                doc.document.len()
            ));
        }
        Err(err) => err,
    };
    assert_eq!(canon_err.status, NormalizeStatus::Failed);
    assert_eq!(canon_err.stage, NormalizeStage::SourceAnalysis);
    assert!(!canon_err.source_diagnostics.is_empty());

    let (rej_out, rej_row) = single_row(&suite, reject_rel)?;
    write_normalize_outputs(out_dir.path(), &rej_out)?;
    assert_eq!(rej_row.status, NormalizeStatus::Failed);
    assert_eq!(rej_row.stage, NormalizeStage::SourceAnalysis);
    assert!(rej_row.reconstructed.is_none());
    assert!(rej_row.canonical.is_none());
    assert!(!rej_row.canonical_program_reemitted);
    assert!(!rej_row.canonical_test_reemitted);
    verify_normalize_row_integrity(&rej_row, out_dir.path())?;

    // Real IR-only document derived from `sexp-ir-sections.fab` by dropping its `+++ faber` block.
    let ir_fixture =
        fs::read_to_string(repo_root().join("corpus/reference/case/sections/sexp-ir-sections.fab"))
            .map_err(|error| error.to_string())?;
    let (before_faber, after_faber) = ir_fixture
        .split_once("+++ faber\n")
        .ok_or_else(|| "expected `+++ faber` section in sexp-ir-sections.fab".to_owned())?;
    let (_, after_stdout) = after_faber
        .split_once("+++ sexp hir\n")
        .ok_or_else(|| "expected `+++ sexp hir` section in sexp-ir-sections.fab".to_owned())?;
    let ir_only_doc = format!("{before_faber}+++ sexp hir\n{after_stdout}");
    let ir_path = out_dir.path().join("ir-only.fab");
    fs::write(&ir_path, &ir_only_doc).map_err(|error| error.to_string())?;

    let ir_probe = probe_single_doc_canonical(&ir_path, &ir_only_doc)
        .map_err(|status| format!("expected HeaderOnly on IR-only doc, got {status}"))?;
    assert!(matches!(ir_probe, BatchSingleDocProbe::HeaderOnly { .. }));

    let ir_err = match canonicalize_document(&ir_path, &ir_only_doc, &lib) {
        Ok(doc) => {
            return Err(format!(
                "canonicalize_document unexpectedly accepted IR-only doc: {}",
                doc.document.len()
            ));
        }
        Err(err) => err,
    };
    assert_eq!(ir_err.status, NormalizeStatus::HeaderOnlyRefused);
    assert_eq!(ir_err.stage, NormalizeStage::Canonicalize);

    Ok(())
}

#[test]
fn recovery_missing_sections_and_crlf_line_endings() -> Result<(), String> {
    let lib = library_home();
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;

    // Duplicate `+++ faber test` section -> RecoveryRefused (never layout-recovered silently).
    let mixed_path = repo_root().join("corpus/reference/case/sections/program-and-tests.fab");
    let mixed_source = fs::read_to_string(&mixed_path).map_err(|error| error.to_string())?;
    let (_, test_part) = mixed_source
        .split_once("+++ faber test\n")
        .ok_or_else(|| "expected `+++ faber test` in program-and-tests.fab".to_owned())?;
    let dup_doc = format!("{mixed_source}\n+++ faber test\n{test_part}");
    let dup_path = temp.path().join("dup.fab");
    fs::write(&dup_path, &dup_doc).map_err(|error| error.to_string())?;
    let dup_err = match canonicalize_document(&dup_path, &dup_doc, &lib) {
        Ok(_) => return Err("expected RecoveryRefused on duplicate section".to_owned()),
        Err(err) => err,
    };
    assert_eq!(dup_err.status, NormalizeStatus::RecoveryRefused);
    assert_eq!(dup_err.stage, NormalizeStage::Canonicalize);

    // Missing section errors in `reconstruct_document_for_batch`.
    let test_only_path = repo_root().join("corpus/reference/case/sections/test-only-file.fab");
    let test_only_src = fs::read_to_string(&test_only_path).map_err(|error| error.to_string())?;
    let missing_prog =
        reconstruct_document_for_batch(&test_only_path, &test_only_src, Some(""), None);
    assert!(matches!(
        missing_prog,
        Err(BatchReconstructError::MissingSection {
            section: "faber",
            ..
        })
    ));

    let lic_path = repo_root().join("corpus/reference/case/sections/license-sections.fab");
    let lic_src = fs::read_to_string(&lic_path).map_err(|error| error.to_string())?;
    let missing_test = reconstruct_document_for_batch(&lic_path, &lic_src, None, Some(""));
    assert!(matches!(
        missing_test,
        Err(BatchReconstructError::MissingSection {
            section: "faber test",
            ..
        })
    ));

    // Exact CRLF preservation: canonicalize_document matches probe_single_doc_canonical byte-for-byte.
    let crlf_source = lic_src.replace('\n', "\r\n");
    let crlf_path = temp.path().join("license-crlf.fab");
    fs::write(&crlf_path, &crlf_source).map_err(|error| error.to_string())?;
    let crlf_canon = canonicalize_document(&crlf_path, &crlf_source, &lib)
        .map_err(|err| format!("CRLF canonicalize failed: {err:?}"))?;
    let crlf_probe = probe_single_doc_canonical(&crlf_path, &crlf_source)
        .map_err(|status| format!("CRLF probe failed with {status}"))?;
    match crlf_probe {
        BatchSingleDocProbe::Full(expected) => {
            assert_eq!(crlf_canon.document, expected);
        }
        BatchSingleDocProbe::HeaderOnly { reason, .. } => {
            return Err(format!(
                "expected Full CRLF probe, got HeaderOnly: {reason}"
            ));
        }
    }
    assert!(crlf_canon.document.contains("+++ toml\r\n"));
    assert!(crlf_canon.document.contains("+++ license mit\r\n"));
    assert!(crlf_canon.document.contains("+++ text stdout\r\n42"));

    Ok(())
}

#[test]
fn integrity_guard_rejects_tampered_normalize_rows() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let out_dir = tempfile::tempdir().map_err(|error| error.to_string())?;
    let (mixed_out, valid_row) = single_row(
        &suite,
        "corpus/reference/case/sections/program-and-tests.fab",
    )?;
    write_normalize_outputs(out_dir.path(), &mixed_out)?;
    verify_normalize_row_integrity(&valid_row, out_dir.path())?;

    // Wrong schema version
    let mut bad_schema = valid_row.clone();
    bad_schema.schema = NORMALIZE_SCHEMA_VERSION + 1;
    assert!(verify_normalize_row_integrity(&bad_schema, out_dir.path()).is_err());

    // Missing canonical_test_reemitted
    let mut no_test_reemit = valid_row.clone();
    no_test_reemit.canonical_test_reemitted = false;
    assert!(verify_normalize_row_integrity(&no_test_reemit, out_dir.path()).is_err());

    // Incomplete program_flags
    let mut bad_flags = valid_row.clone();
    if let Some(flags) = bad_flags.program_flags.as_mut() {
        flags.generator_invoked = false;
    }
    assert!(verify_normalize_row_integrity(&bad_flags, out_dir.path()).is_err());

    // Smuggled error diagnostic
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
    assert!(verify_normalize_row_integrity(&with_err, out_dir.path()).is_err());

    // Non-normalized row carrying canonical blob
    let mut fake_fail = valid_row.clone();
    fake_fail.status = NormalizeStatus::Failed;
    fake_fail.stage = NormalizeStage::Canonicalize;
    assert!(verify_normalize_row_integrity(&fake_fail, out_dir.path()).is_err());

    // Tampered canonical blob on disk
    let canon_rel = valid_row
        .canonical
        .as_ref()
        .map(|r| r.blob.as_str())
        .ok_or_else(|| "missing canonical blob".to_owned())?;
    fs::write(out_dir.path().join(canon_rel), "tampered").map_err(|error| error.to_string())?;
    assert!(verify_normalize_row_integrity(&valid_row, out_dir.path()).is_err());

    Ok(())
}
