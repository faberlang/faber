use super::{
    FileOracle, RawExpected, compare_file_oracles, validate_file_arguments, validate_file_oracles,
};
use std::fs;
use std::path::PathBuf;

fn file_oracle(contents: &[u8]) -> FileOracle {
    FileOracle {
        path: PathBuf::from("output.bin"),
        sha256: handroll::sha256_hex(contents),
    }
}

#[test]
fn expect_files_schema_parses_path_and_sha256_and_requires_its_argument() {
    let digest = handroll::sha256_hex(b"image bytes");
    let manifest = format!("files = [{{ path = \"output.pnm\", sha256 = \"{digest}\" }}]\n");
    let expected: RawExpected = toml::from_str(&manifest).expect("file expectation parses");
    let mut files = expected.files.expect("file list is present");
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].path, PathBuf::from("output.pnm"));
    assert_eq!(files[0].sha256, digest);
    validate_file_oracles("case", &mut files).expect("path and digest are valid");
    validate_file_arguments("case", &["{file:output.pnm}".to_owned()], &files)
        .expect("the case names its output path in args");

    let error = validate_file_arguments("case", &[], &files).expect_err("argument is required");
    assert!(error.contains("output.pnm"), "{error}");
}

#[test]
fn file_oracle_sha256_passes_when_the_named_file_matches() {
    let directory = tempfile::tempdir().expect("output directory");
    let expected = file_oracle(b"exact output bytes");
    fs::write(directory.path().join(&expected.path), b"exact output bytes")
        .expect("write expected output");

    assert_eq!(compare_file_oracles(&[expected], directory.path()), None);
}

#[test]
fn file_oracle_sha256_mismatch_names_the_path_and_both_digests() {
    let directory = tempfile::tempdir().expect("output directory");
    let expected = file_oracle(b"expected");
    fs::write(directory.path().join(&expected.path), b"different").expect("write different output");
    let actual = handroll::sha256_hex(b"different");

    let reason = compare_file_oracles(&[expected.clone()], directory.path())
        .expect("different bytes must fail");
    assert!(reason.contains("output.bin"), "{reason}");
    assert!(reason.contains(&expected.sha256), "{reason}");
    assert!(reason.contains(&actual), "{reason}");
}

#[test]
fn file_oracle_missing_output_names_the_path_and_expected_digest() {
    let directory = tempfile::tempdir().expect("output directory");
    let expected = file_oracle(b"expected");

    let reason = compare_file_oracles(&[expected.clone()], directory.path())
        .expect("missing output must fail");
    assert!(reason.contains("output.bin"), "{reason}");
    assert!(reason.contains(&expected.sha256), "{reason}");
    assert!(reason.contains("<missing>"), "{reason}");
}

#[test]
fn file_oracle_schema_rejects_unsafe_paths_and_malformed_digests() {
    let mut unsafe_path = vec![FileOracle {
        path: PathBuf::from("../outside.bin"),
        sha256: handroll::sha256_hex(b"x"),
    }];
    assert!(validate_file_oracles("case", &mut unsafe_path).is_err());

    let mut malformed_digest = vec![FileOracle {
        path: PathBuf::from("output.bin"),
        sha256: "not-a-digest".to_owned(),
    }];
    assert!(validate_file_oracles("case", &mut malformed_digest).is_err());
}

#[test]
fn corpus_diagnostic_oracle_accepts_and_matches_flat_codes_on_word_boundaries() {
    let table: toml::Table = toml::from_str(
        r#"
diagnostics = ["E0001", "W0001", "SEM010:type_mismatch"]
"#,
    )
    .expect("header parses");
    let tokens = super::header_diagnostics(&table).expect("flat and legacy tokens accepted");
    assert_eq!(tokens, vec!["E0001", "W0001", "SEM010:type_mismatch"]);

    // Reject zero-numbered flat code and malformed bare prefix.
    let bad_zero: toml::Table = toml::from_str(r#"diagnostics = ["E0000"]"#).expect("toml");
    assert!(super::header_diagnostics(&bad_zero).is_err());
    let bad_legacy_bare: toml::Table = toml::from_str(r#"diagnostics = ["SEM010"]"#).expect("toml");
    assert!(super::header_diagnostics(&bad_legacy_bare).is_err());

    // Exact match succeeds; longer code E00010 must not false-match E0001.
    let flat_only = vec!["E0001".to_owned()];
    let matched =
        super::judge_reject_diagnostic_tokens(&flat_only, false, "error[E0001]: main.fab:1")
            .expect("verdict");
    assert_eq!(matched.0, "refused");

    let non_boundary =
        super::judge_reject_diagnostic_tokens(&flat_only, false, "error[E00010]: main.fab:1")
            .expect("verdict");
    assert_eq!(non_boundary.0, "fail");
}
