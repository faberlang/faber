use super::{check_schema, schema_mismatch_error, verb};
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
