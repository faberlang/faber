use super::{
    RequiredFeature, check_required_features, check_schema, schema_mismatch_diagnostic,
    schema_mismatch_error, valid_feature_tag, verb,
};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn old_rust_hir_schema_mismatch_reports_upgrade_guidance() {
    let single = schema_mismatch_error("rust", "hir", 158, 161, false);
    assert!(
        single.contains(
            "plugin expects hir schema version 158, this faber emits 161 on the single-input route"
        ),
        "{single}"
    );
    assert!(single.contains("upgrade `faber-emit-rust`"), "{single}");
    assert!(single.contains("HIR schema 161"), "{single}");
    assert!(
        single.contains("faber library update faber-emit-rust"),
        "{single}"
    );

    let package = schema_mismatch_error("rust", "hir", 158, 161, true);
    assert!(package.contains("on the package route"), "{package}");
    assert!(
        package.contains("faber library update faber-emit-rust"),
        "{package}"
    );

    // Newer plugin schema or non-rust/non-hir tier refuses without telling the user to upgrade rust.
    let newer = schema_mismatch_error("rust", "hir", 162, 161, false);
    assert!(
        newer.contains("plugin expects hir schema version 162, this faber emits 161"),
        "{newer}"
    );
    assert!(!newer.contains("upgrade `faber-emit-rust`"), "{newer}");

    let other = schema_mismatch_error("cuda", "kir", 1, 2, false);
    assert_eq!(
        other,
        "plugin expects kir schema version 1, this faber emits 2 on the single-input route"
    );
}

#[cfg(unix)]
#[test]
fn negotiated_operation_preserves_document_and_distinguishes_artifacts() {
    for (build, opt_in, expected) in [
        (false, false, "source"),
        (false, true, "source"),
        (true, false, "source"),
        (true, true, "artifact"),
    ] {
        let mut child = Command::new("/bin/sh")
            .args(["-c", "cat >&2; case \"$1\" in emit) printf source;; build) printf artifact;; *) exit 2;; esac", "mock-emitter", verb(build, opt_in)])
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"+++ sexp hir\n(hir)\n")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, expected.as_bytes());
        assert_eq!(output.stderr, b"+++ sexp hir\n(hir)\n");
    }
}

#[test]
fn schema_skew_is_coded_and_never_passes() {
    use radix_diagnostics::{DiagnosticId, parse_arg_value};
    let diagnostic =
        check_schema("rust", "hir", 158, 162, false).expect_err("a skewed plugin must not pass");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::EmitterSchemaMismatch)
    );
    assert_eq!(
        parse_arg_value(&diagnostic.args, "plugin_schema").as_deref(),
        Some("158")
    );
    assert_eq!(
        parse_arg_value(&diagnostic.args, "host_schema").as_deref(),
        Some("162")
    );
    assert_eq!(diagnostic.code, Some("E1933"));
    assert!(check_schema("rust", "hir", 162, 162, false).is_ok());
}

#[test]
fn feature_tag_grammar_accepts_valid_and_rejects_invalid() {
    for valid in [
        "rational-v1",
        "targeted-break-v1",
        "partial-output-v1",
        "i128-arith-v2",
        "simd-128-v10",
        "a-v1",
        "nested-v1-v2",
    ] {
        assert!(valid_feature_tag(valid), "expected valid tag: {valid}");
    }
    for invalid in [
        "",
        "rational",
        "rational-v",
        "rational-v0",
        "rational-v01",
        "rational-v-1",
        "rational-v1a",
        "1foo-v1",
        "-foo-v1",
        "-v1",
        "Rational-v1",
        "rational_v1",
        "rational_a-v1",
        "rátional-v1",
        "rational-V1",
    ] {
        assert!(
            !valid_feature_tag(invalid),
            "expected invalid tag: {invalid}"
        );
    }
}

#[test]
fn check_required_features_reports_sorted_missing_tags_and_provenance() {
    use radix_diagnostics::{DiagnosticId, Span, parse_arg_value};
    let supported = vec!["partial-output-v1".to_owned()];

    assert!(check_required_features("example", "hir", "canonical", 1, &[], &supported).is_ok());
    assert!(
        check_required_features(
            "example",
            "hir",
            "canonical",
            1,
            &[RequiredFeature::new("partial-output-v1")],
            &supported,
        )
        .is_ok()
    );

    let required = vec![
        RequiredFeature::new("targeted-break-v1")
            .with_location(Some("src/calc.fab"), Some(Span::new(100, 112))),
        RequiredFeature::new("rational-v1"),
        RequiredFeature::new("rational-v1")
            .with_location(Some("src/calc.fab"), Some(Span::new(20, 29))),
        RequiredFeature::new("partial-output-v1"),
    ];
    let diag = check_required_features("example", "hir", "canonical", 1, &required, &supported)
        .expect_err("missing features must refuse");
    assert_eq!(
        diag.diagnostic_id,
        Some(DiagnosticId::EmitterMissingFeatures)
    );
    assert_eq!(diag.code, Some("E1979"));
    assert_eq!(
        parse_arg_value(&diag.args, "target").as_deref(),
        Some("example")
    );
    assert_eq!(parse_arg_value(&diag.args, "tier").as_deref(), Some("hir"));
    assert_eq!(
        parse_arg_value(&diag.args, "family").as_deref(),
        Some("canonical")
    );
    assert_eq!(parse_arg_value(&diag.args, "version").as_deref(), Some("1"));
    assert_eq!(
        parse_arg_value(&diag.args, "missing").as_deref(),
        Some("rational-v1,targeted-break-v1")
    );
    assert_eq!(
        parse_arg_value(&diag.args, "provenance").as_deref(),
        Some("rational-v1@src/calc.fab:20:29,targeted-break-v1@src/calc.fab:100:112")
    );
    assert_eq!(diag.file, "src/calc.fab");
    assert_eq!(diag.span, Some(Span::new(20, 29)));
}

#[test]
fn schema_mismatch_diagnostic_fires_even_when_numeric_versions_equal() {
    use radix_diagnostics::{DiagnosticId, parse_arg_value};
    let diag = schema_mismatch_diagnostic("example", "air", 1, 1, false);
    assert_eq!(
        diag.diagnostic_id,
        Some(DiagnosticId::EmitterSchemaMismatch)
    );
    assert_eq!(diag.code, Some("E1933"));
    assert_eq!(
        parse_arg_value(&diag.args, "plugin_schema").as_deref(),
        Some("1")
    );
    assert_eq!(
        parse_arg_value(&diag.args, "host_schema").as_deref(),
        Some("1")
    );
}
