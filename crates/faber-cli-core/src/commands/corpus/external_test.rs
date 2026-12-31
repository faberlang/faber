use super::judge_run_output;
use crate::commands::corpus::fixture::Fixture;
use crate::commands::corpus::judge_reject_tokens;
use crate::commands::corpus::summary_status;
use crate::commands::corpus::{
    CASE_TIMEOUT_SECS, Case, Expected, Outcome, TargetExpectation, load_suite,
};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{ExitStatus, Output};
use std::time::Duration;

fn case(outcome: Outcome, phase: Option<&str>) -> Case {
    Case {
        needs_device_only: false,
        implicit_library: false,
        id: "case".to_owned(),
        category: None,
        domain: None,
        dir: PathBuf::new(),
        input: PathBuf::new(),
        args: Vec::new(),
        file_oracles: Vec::new(),
        stdin: None,
        expect: None,
        target: TargetExpectation {
            outcome,
            group_declared_noop: false,
            phase: phase.map(str::to_owned),
            args: None,
            device_mode: None,
            engine: None,
            threads: None,
            reason: None,
            timeout_secs: None,
            rejects: false,
            reject_tokens: Vec::new(),
            expect: None,
        },
        timeout: Duration::from_secs(CASE_TIMEOUT_SECS),
        has_tests: false,
        test_only: false,
    }
}

fn exited(code: i32, stderr: &str) -> Output {
    Output {
        status: ExitStatus::from_raw(code << 8),
        stdout: Vec::new(),
        stderr: stderr.as_bytes().to_vec(),
    }
}

fn run_output(code: i32, stdout: &str, stderr: &str) -> Output {
    Output {
        status: ExitStatus::from_raw(code << 8),
        stdout: stdout.as_bytes().to_vec(),
        stderr: stderr.as_bytes().to_vec(),
    }
}

#[test]
fn roundtrip_all_not_applicable_cases_are_reported_without_claiming_a_pass() {
    assert_eq!(summary_status(0, 0, 0), "no-applicable-cases");
}

#[test]
fn group_noop_expectations_are_restricted_to_roundtrip() {
    let suite = tempfile::tempdir().expect("suite");
    fs::write(suite.path().join("main.fab"), "main {}\n").expect("case");
    fs::write(suite.path().join("corpus.toml"), "version = 1\ncases_dir = '.'\n[expectations.product.interpreter]\noutcome = 'not-applicable'\nreason = 'product input'\n").expect("manifest");
    let error = load_suite(suite.path(), "go")
        .err()
        .expect("group no-op is roundtrip-specific");
    assert_eq!(error.status, 78);
}

#[test]
fn roundtrip_empty_or_failing_selections_do_not_pass_as_noops() {
    assert_eq!(summary_status(0, 0, 0), "no-applicable-cases");
    assert_eq!(summary_status(0, 0, 1), "fail");
    assert_eq!(summary_status(1, 0, 0), "pass");
    assert_eq!(summary_status(0, 1, 0), "pass");
}

#[test]
fn header_diagnostics_without_a_known_result_row_rejects_external_and_rust() {
    let suite = tempfile::tempdir().expect("suite directory");
    let cases = suite.path().join("cases");
    fs::create_dir_all(&cases).expect("case directory");
    fs::write(
        suite.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .expect("suite manifest");
    fs::write(
        cases.join("refused.fab"),
        "+++ toml\nlocale = \"en\"\ndiagnostics = [\"SEM001:unknown_identifier\"]\n+++ faber\n\
         main {\n    print missing\n}\n",
    )
    .expect("single-file source");

    let external = load_suite(suite.path(), "go")
        .unwrap_or_else(|error| panic!("external target case: {error}"));
    let rust = load_suite(suite.path(), "rust")
        .unwrap_or_else(|error| panic!("rust target case: {error}"));
    for case in [&external.cases[0], &rust.cases[0]] {
        assert!(case.target.rejects, "header oracle supplies the reject pin");
        assert_eq!(case.target.reject_tokens, ["SEM001:unknown_identifier"]);
    }

    let refusal = exited(65, "error[SEM001:unknown_identifier] unknown identifier\n");
    assert_eq!(
        super::judge_api_emit_failure(&external.cases[0], "error[SEM001:unknown_identifier]"),
        (
            "refused",
            Some("SEM001:unknown_identifier".to_owned()),
            Some(super::super::RefusalClass::Designed)
        ),
        "the external API judge honors the resolved header oracle"
    );
    assert_eq!(
        judge_reject_tokens(&rust.cases[0], &refusal),
        Some((
            "refused",
            Some("SEM001:unknown_identifier".to_owned()),
            Some(super::super::RefusalClass::Designed)
        )),
        "the rust emit judge honors the same header oracle"
    );
}

#[test]
fn external_timeout_pin_holds_for_a_loop_and_becomes_stale_when_it_finishes() {
    use super::{Paths, RecipeCommandError, record_run_error, result, run_command_with_error};
    use std::time::Instant;

    let temp = tempfile::tempdir().expect("temporary command directory");
    let root = temp.path();
    let source = root.join("source");
    let artifact = root.join("artifact");
    let paths = Paths {
        suite: root,
        workspace: root,
        runtime: None,
        case_dir: root,
        source: &source,
        artifact: &artifact,
    };
    let mut pinned = case(Outcome::Rejects, Some("run"));
    pinned.target.timeout_secs = Some(1);
    pinned.timeout = Duration::from_secs(1);

    let run = run_command_with_error(
        &[
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "while :; do :; done".to_owned(),
        ],
        &paths,
        root,
        None,
        pinned.timeout,
    );
    let error = run.expect_err("the loop exceeds the pinned run bound");
    assert!(error.timed_out);
    let mut row = result(&pinned, "test", "fail", "run", None, None, Instant::now());
    record_run_error(&pinned, error, &mut row);
    assert_eq!(row["status"], "fail");
    assert!(row["reason"].as_str().expect("timeout").contains("timeout"));

    let (_, output) = run_command_with_error(
        &["/bin/sh".to_owned(), "-c".to_owned(), "exit 0".to_owned()],
        &paths,
        root,
        None,
        pinned.timeout,
    )
    .expect("completed child");
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: true,
    });
    assert_eq!(
        super::judge_phase(&pinned, "run", &output),
        ("pass", None, None)
    );

    let no_timeout = RecipeCommandError {
        reason: "timeout: test did not finish within 1s".to_owned(),
        timed_out: true,
    };
    let unpinned = case(Outcome::Pass, Some("run"));
    let mut failure = result(&unpinned, "test", "fail", "run", None, None, Instant::now());
    record_run_error(&unpinned, no_timeout, &mut failure);
    assert_eq!(failure["status"], "fail");
}

#[test]
fn known_exit_mismatch_pins_require_observed_exit_and_diagnostic() {
    let mut case = case(Outcome::Pass, None);
    case.expect = Some(Expected {
        exit: 66,
        exit_nonzero: false,
        stdout: Some(Fixture::text("before\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["error: unhandled error".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_run_output(
            &case,
            &run_output(66, "before\n", "error: unhandled error\n")
        ),
        ("pass", None)
    );
    for exit in [0, 1, 2] {
        let (status, reason) = super::judge_run_output(
            &case,
            &run_output(exit, "before\n", "error: unhandled error\n"),
        );
        assert_eq!(status, "fail");
        assert!(reason.expect("exit").contains("exit mismatch"));
    }
    assert_eq!(
        super::judge_run_output(&case, &run_output(66, "before\n", "different trap\n")),
        ("fail", Some("stderr diagnostic mismatch".to_owned()))
    );
}

#[test]
fn sanitizer_stderr_never_holds_known_run_pin() {
    let mut case = case(Outcome::Pass, None);
    case.expect = Some(Expected {
        exit: 66,
        exit_nonzero: false,
        stdout: Some(Fixture::text("before\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["error: unhandled error".to_owned()],
        check_only: false,
    });
    for marker in [
        "runtime error: signed integer overflow",
        "ERROR: AddressSanitizer: heap-use-after-free",
        "AddressSanitizer:DEADLYSIGNAL",
    ] {
        let stderr = format!("error: unhandled error\n{marker}\n");
        assert_eq!(
            super::judge_run_output(&case, &run_output(66, "before\n", &stderr)),
            ("fail", Some("sanitizer report on stderr".to_owned())),
            "{marker}"
        );
    }
}

#[test]
fn emit_and_build_modes_do_not_claim_to_judge_runtime_output() {
    let mut case = case(Outcome::Pass, None);
    case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("right\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    for phase in ["emit", "build"] {
        assert_eq!(
            super::judge_phase(
                &case,
                phase,
                &run_output(0, "source, not runtime output", "")
            ),
            ("pass", None, None)
        );
    }
    assert_eq!(
        super::judge_phase(&case, "run", &run_output(0, "wrong\n", "")),
        ("fail", Some("stdout mismatch".to_owned()), None)
    );
}

#[test]
fn build_phase_judges_a_named_target_refusal_as_refused() {
    let diagnostics =
        "error[PKG001:target_not_in_this_build]: target `ts` is not compiled into this faber build";
    assert_eq!(
        super::judge_phase(
            &case(Outcome::Pass, None),
            "build",
            &run_output(1, "", diagnostics)
        ),
        (
            "refused",
            Some(format!(
                "build failed: PKG001:target_not_in_this_build: {diagnostics}"
            )),
            Some(super::super::RefusalClass::Never)
        )
    );
    assert_eq!(
        super::judge_phase(
            &case(Outcome::Pass, None),
            "build",
            &run_output(1, "", "plain tool failure")
        ),
        (
            "fail",
            Some("build failed: plain tool failure".to_owned()),
            None
        )
    );
    let mut rejects = case(Outcome::Rejects, None);
    rejects.target.rejects = true;
    rejects.target.reject_tokens = vec!["SEM011:tensor_scalar_index_rank".to_owned()];
    assert_eq!(
        super::judge_phase(&rejects, "build", &run_output(1, "", diagnostics)),
        (
            "refused",
            Some(format!(
                "build failed: PKG001:target_not_in_this_build: {diagnostics}"
            )),
            Some(super::super::RefusalClass::Never)
        ),
        "a target absent from the build stopped the case before its expected rejection"
    );
}

#[test]
fn stale_build_pin_reports_the_run_phase_outcome() {
    let mut case = case(Outcome::Pass, None);
    assert_eq!(
        judge_run_output(&case, &run_output(0, "right\n", "")).0,
        "fail",
        "a missing oracle cannot pass"
    );
    case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("right\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    assert_eq!(
        judge_run_output(&case, &run_output(0, "right\n", "")),
        ("pass", None)
    );
    assert_eq!(
        judge_run_output(&case, &run_output(0, "wrong\n", "")),
        ("fail", Some("stdout mismatch".to_owned()))
    );
    assert_eq!(
        judge_run_output(&case, &run_output(1, "right\n", "")).0,
        "fail"
    );
}

#[test]
fn stale_emit_pin_requires_a_matching_run_oracle() {
    let mut case = case(Outcome::Pass, None);
    assert_eq!(
        judge_run_output(&case, &run_output(0, "right\n", "")).0,
        "fail",
        "a missing oracle cannot pass"
    );
    case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("right\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    assert_eq!(
        judge_run_output(&case, &run_output(0, "right\n", "")),
        ("pass", None)
    );
    assert_eq!(
        judge_run_output(&case, &run_output(0, "wrong\n", "")),
        ("fail", Some("stdout mismatch".to_owned()))
    );
    assert_eq!(
        judge_run_output(&case, &run_output(1, "right\n", "")).0,
        "fail"
    );
}

#[test]
fn run_output_compares_both_streams_under_the_section_whitespace_rule() {
    let mut golden_case = case(Outcome::Pass, None);
    golden_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("line\n")),
        stderr: Some(Fixture::text("warning\n")),
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });

    let matching = Output {
        status: ExitStatus::from_raw(0),
        stdout: b"line\r\n\n".to_vec(),
        stderr: b"warning\n".to_vec(),
    };
    let (status, reason) = judge_run_output(&golden_case, &matching);
    assert_eq!(status, "pass");
    assert_eq!(reason, None);

    let mismatched = Output {
        status: ExitStatus::from_raw(0),
        stdout: b"line\r\n\n".to_vec(),
        stderr: b"different\n".to_vec(),
    };
    let (status, reason) = judge_run_output(&golden_case, &mismatched);
    assert_eq!(status, "fail");
    assert_eq!(reason.as_deref(), Some("stderr mismatch"));
}

#[test]
fn nonzero_run_pins_use_target_stderr_fragment_not_runner_golden() {
    let mut trap_case = case(Outcome::Pass, None);
    trap_case.expect = Some(Expected {
        exit: 2,
        exit_nonzero: false,
        stdout: Some(Fixture::text("before\n")),
        stderr: Some(Fixture::text("error: runner trap\n")),
        stdout_contains: None,
        stderr_contains: vec!["decimal conversion out of range".to_owned()],
        check_only: false,
    });

    let (status, reason) = judge_run_output(
        &trap_case,
        &run_output(2, "before\n", "panic: decimal conversion out of range\n"),
    );
    assert_eq!(status, "pass");
    assert_eq!(reason, None);

    let (status, reason) = judge_run_output(
        &trap_case,
        &run_output(2, "before\n", "panic: another trap\n"),
    );
    assert_eq!(status, "fail");
    assert_eq!(reason.as_deref(), Some("stderr diagnostic mismatch"));

    // An `exit_nonzero` oracle is the same failure pin, so the runner's reference wording stays
    // unjudged and the declared fragment decides.
    let mut any_failure = case(Outcome::Pass, None);
    any_failure.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: Some(Fixture::text("before\n")),
        stderr: Some(Fixture::text("error: runner trap\n")),
        stdout_contains: None,
        stderr_contains: vec!["decimal conversion out of range".to_owned()],
        check_only: false,
    });
    assert_eq!(
        judge_run_output(
            &any_failure,
            &run_output(2, "before\n", "panic: decimal conversion out of range\n")
        ),
        ("pass", None)
    );
    let (status, reason) = judge_run_output(
        &any_failure,
        &run_output(2, "before\n", "panic: another trap\n"),
    );
    assert_eq!(status, "fail");
    assert_eq!(reason.as_deref(), Some("stderr diagnostic mismatch"));
}

#[test]
fn setup_timeout_is_not_consumed_by_a_one_second_run_bound() {
    let mut short = case(Outcome::Pass, None);
    short.timeout = Duration::from_secs(1);
    assert_eq!(short.timeout, Duration::from_secs(1));
    assert_eq!(
        short.setup_timeout(),
        Duration::from_secs(CASE_TIMEOUT_SECS)
    );

    let mut long = case(Outcome::Pass, None);
    long.timeout = Duration::from_secs(300);
    assert_eq!(long.setup_timeout(), Duration::from_secs(300));
}

#[test]
fn external_target_maps_recipe_names_and_rejects_unknown() {
    use radix::module::Target;

    for (name, expected) in [
        ("go", Target::HirGo),
        ("ts", Target::HirTypeScript),
        ("swift", Target::HirSwift),
        ("clif", Target::MirClif),
        ("c", Target::HirC),
    ] {
        assert_eq!(super::external_target(name), Some(expected), "{name}");
    }
    assert_eq!(super::external_target("wasm"), None);
    assert_eq!(super::external_target("oracle"), None);
}

#[test]
fn api_emit_failure_judges_a_rejects_row_on_diagnostic_identity() {
    use radix::module::diagnostics::DiagnosticId;
    let message = "unknown library module `norma:nonexistent`";
    let id = DiagnosticId::UnknownLibraryModule;
    let diagnostic = radix::Diagnostic::from_id(id, message);
    let lookup_key = diagnostic.lookup_key().expect("diagnostic lookup key");
    assert_eq!(lookup_key, id.code());
    let summary = super::emit_diagnostic_summary(&diagnostic);
    assert_eq!(summary, format!("{lookup_key}: {message}"));
    let mut rejects = case(Outcome::Rejects, Some("emit"));
    rejects.target.rejects = true;
    rejects.target.reject_tokens = vec![lookup_key.clone()];
    let (status, reason, refusal) = super::judge_api_emit_failure(&rejects, &summary);
    assert_eq!(
        (status, reason.as_deref(), refusal),
        (
            "refused",
            Some(lookup_key.as_str()),
            Some(super::super::RefusalClass::Designed)
        )
    );
    let mut unpinned = case(Outcome::Rejects, Some("emit"));
    unpinned.target.rejects = true;
    assert_eq!(super::judge_api_emit_failure(&unpinned, &summary).0, "fail");
    assert_eq!(
        super::emit_diagnostic_summary(&radix::Diagnostic::error("plain message")),
        "plain message"
    );
    for (id, class) in [
        (
            DiagnosticId::GoSizeValueUnbound,
            super::super::RefusalClass::Never,
        ),
        (
            DiagnosticId::DeviceUnsupportedNotYet,
            super::super::RefusalClass::NotYet,
        ),
    ] {
        let summary = super::emit_diagnostic_summary(&radix::Diagnostic::from_id(id, "declined"));
        assert_eq!(
            super::super::named_capability_refusal(&summary),
            Some((id.code().to_owned(), class))
        );
        let (status, _, refusal) =
            super::judge_api_emit_failure(&case(Outcome::Pass, None), &summary);
        assert_eq!((status, refusal), ("refused", Some(class)));
    }
    let wrong = radix::Diagnostic::from_id(DiagnosticId::TestOnlySource, "other");
    assert_eq!(
        super::judge_api_emit_failure(
            &case(Outcome::Pass, None),
            &super::emit_diagnostic_summary(&wrong)
        )
        .0,
        "fail"
    );
    for (code, issue) in [
        ("CODEGEN001", "leaf_unsupported_on_target"),
        ("CODEGEN001", "go_bare_conversio_in_failable_context"),
        ("CODEGEN001", "go_size_value_unbound"),
        ("SEM017", "import_target_bound"),
        ("SEM017", "nondum_function_for_target"),
        ("PKG001", "E_DEVICE_UNSUPPORTED"),
        ("PKG001", "target_not_in_this_build"),
        ("CODEGEN001", "target_unavailable"),
        ("TARGETLANE001", "lane_requires_mir_backed_target"),
        ("CODEGEN001", "ts_genus_collection_key_unsupported"),
        ("PKG001", "leaf_unsupported_on_target"),
        ("PKG001", "clif-subset"),
        ("CODEGEN001", "clif-subset"),
        ("CODEGEN001", "clif-policy"),
        ("CODEGEN001", "swift_type_unsupported_not_yet"),
        ("CODEGEN001", "swift_expr_not_implemented_not_yet"),
        ("CODEGEN001", "emitted_kernel_parallel_lowering_unavailable"),
    ] {
        let key = format!("{code}:{issue}");
        assert_eq!(
            super::super::named_capability_refusal(&key).map(|(name, _)| name),
            Some(key.clone()),
            "{key}"
        );
        assert_eq!(
            super::judge_api_emit_failure(&case(Outcome::Pass, None), &key).0,
            "refused",
            "{key}"
        );
    }
    assert_eq!(
        super::super::named_capability_refusal("CODEGEN002:go_size_value_unbound"),
        None
    );
    assert_eq!(
        super::super::named_capability_refusal("CODEGEN001:unsupported_mir_shape"),
        None
    );
    for key in [
        "CODEGEN001:go_bare_conversio_in_failable_context",
        "CODEGEN001:go_size_value_unbound",
    ] {
        let class = super::super::RefusalClass::Never;
        assert_eq!(
            super::super::named_capability_refusal(key),
            Some((key.to_owned(), class))
        );
        let (status, _, refusal) = super::judge_api_emit_failure(&case(Outcome::Pass, None), key);
        assert_eq!((status, refusal), ("refused", Some(class)), "{key}");
    }
    let legacy_not_yet = "PKG001:E_DEVICE_UNSUPPORTED_not_yet";
    assert_eq!(
        super::super::named_capability_refusal(legacy_not_yet),
        Some((
            legacy_not_yet.to_owned(),
            super::super::RefusalClass::NotYet
        ))
    );
    let (status, _, refusal) =
        super::judge_api_emit_failure(&case(Outcome::Pass, None), legacy_not_yet);
    assert_eq!(
        (status, refusal),
        ("refused", Some(super::super::RefusalClass::NotYet))
    );
}

#[test]
fn python_sibling_emit_refusal_is_classified() {
    let type_check = "Python sibling emit failed for print-call.fab: error[E1765]: \
         python target does not support type_check: est target is not a valor var";
    let stdio = "Python sibling emit failed for cli.fab: error[E1765]: \
         the stdio leaf is not supported on the python target (route consolum:stdout)";
    let case = case(Outcome::Pass, None);
    for text in [type_check, stdio] {
        let (status, _, refusal) = super::judge_python_sibling_failure(&case, text)
            .expect("sibling E1765 is a classified refusal");
        assert_eq!(
            (status, refusal),
            ("refused", Some(super::super::RefusalClass::NotYet)),
            "{text}"
        );
    }
    assert!(
        super::judge_python_sibling_failure(
            &case,
            "Python module `other` resolves to both a.fab and b.fab"
        )
        .is_none(),
        "a path collision is still a setup failure"
    );
    python_sibling_staging_errors_cannot_match_rejection_oracle();
}

fn python_sibling_staging_errors_cannot_match_rejection_oracle() {
    use std::os::unix::fs::PermissionsExt;
    use std::time::Instant;

    let dir = tempfile::tempdir().expect("temporary directory");
    let entry = dir.path().join("main.fab");
    let source = "import from \"./helper\"\n";
    fs::write(&entry, source).unwrap();
    let python = "import helper as helper\n";
    let mut case = case(Outcome::Pass, None);
    case.expect = Some(Expected {
        exit: 1,
        exit_nonzero: true,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["does not exist".to_owned()],
        check_only: false,
    });
    let compiler = dir.path().join("compiler");
    let stage = || {
        super::super::sibling::stage_python_modules(
            None,
            &compiler,
            &entry,
            source,
            python,
            dir.path(),
            Duration::from_secs(5),
            false,
        )
    };
    let error = stage().expect_err("missing imported source");
    let row = super::python_sibling_failure_result(&case, "python", error, Instant::now());
    assert_eq!(row["status"], "fail");
    assert_eq!(row["phase"], "setup");
    assert!(row["reason"].as_str().unwrap().contains("does not exist"));

    fs::write(dir.path().join("helper.fab"), "").unwrap();
    let error = stage().expect_err("compiler cannot launch");
    let row = super::python_sibling_failure_result(&case, "python", error, Instant::now());
    assert_eq!(row["status"], "fail");
    assert_eq!(row["phase"], "setup");

    // Exercise the subprocess staging path with an E1765 refusal diagnostic
    // returned by the external emitter subprocess.
    case.expect.as_mut().unwrap().stderr_contains = vec!["E1765".to_owned()];
    fs::write(dir.path().join("diagnostic.txt"), "error[E1765] codegen\n").unwrap();
    fs::write(&compiler, "#!/bin/sh\ncat diagnostic.txt >&2\nexit 1\n").unwrap();
    fs::set_permissions(&compiler, fs::Permissions::from_mode(0o755)).unwrap();
    let error = stage().expect_err("compiler rejects sibling");
    let row = super::python_sibling_failure_result(&case, "python", error, Instant::now());
    assert_eq!(row["status"], "pass");
    assert_eq!(row["phase"], "emit");

    fs::write(dir.path().join("diagnostic.txt"), "syntax error").unwrap();
    case.expect.as_mut().unwrap().stderr_contains = vec!["helper.fab".to_owned()];
    let error = stage().expect_err("compiler rejects sibling again");
    let row = super::python_sibling_failure_result(&case, "python", error, Instant::now());
    assert_eq!(row["status"], "fail");
    assert_eq!(row["phase"], "setup");
    assert!(row["reason"].as_str().unwrap().contains("helper.fab"));
}

#[test]
fn emitted_reason_starts_with_later_codegen_error_after_warning() {
    use radix::module::diagnostics::DiagnosticId;
    let warning_id = DiagnosticId::WarnUnusedVariable;
    let refusal_id = DiagnosticId::DeviceUnsupportedNotYet;
    let warning = radix::Diagnostic::from_id(warning_id, "advisory")
        .with_severity(radix::module::diagnostics::Severity::Warning);
    let refusal = radix::Diagnostic::from_id(refusal_id, "target refusal");
    let reason = super::emit_diagnostic_summaries(&[warning, refusal]);
    assert_eq!(
        reason,
        format!(
            "{}: target refusal | {}: advisory",
            refusal_id.code(),
            warning_id.code()
        )
    );
}

#[test]
fn emit_diagnostic_summary_reports_flat_code() {
    use radix::module::diagnostics::DiagnosticId;
    let id = DiagnosticId::UnknownLibraryModule;
    let coded = radix::Diagnostic::from_id(id, "unknown module");
    assert_eq!(coded.lookup_key().as_deref(), Some(id.code()));
    assert_eq!(
        super::emit_diagnostic_summary(&coded),
        format!("{}: unknown module", id.code())
    );
    let explicit = radix::Diagnostic::error("message")
        .with_code("E0470")
        .with_arg("issue", "legacy");
    assert_eq!(super::emit_diagnostic_summary(&explicit), "E0470: message");
    let bare = radix::Diagnostic::error("plain message");
    assert_eq!(super::emit_diagnostic_summary(&bare), "plain message");
}

#[test]
fn package_product_is_classified_against_the_recipe_extension() {
    use super::{PackageProduct, classify_package_product};

    let dir = tempfile::tempdir().expect("temporary package output");
    let source = dir.path().join("main.ts");
    let binary = dir.path().join("program");
    std::fs::write(&source, "").expect("write source");
    std::fs::write(&binary, "").expect("write binary");
    assert_eq!(
        classify_package_product(source.clone(), "ts"),
        PackageProduct::Source(source)
    );
    assert_eq!(
        classify_package_product(binary.clone(), "ts"),
        PackageProduct::Linked(binary)
    );

    let modules = dir.path().join("wasm");
    std::fs::create_dir(&modules).expect("module directory");
    assert_eq!(
        classify_package_product(modules.clone(), "wat"),
        PackageProduct::Missing
    );
    std::fs::write(modules.join("001-b.wat"), "").expect("write module");
    std::fs::write(modules.join("000-a.wat"), "").expect("write module");
    std::fs::write(modules.join("notes.txt"), "").expect("write other file");
    assert_eq!(
        classify_package_product(modules.clone(), "wat"),
        PackageProduct::Modules(vec![modules.join("000-a.wat"), modules.join("001-b.wat")])
    );
}

/// A product lane builds through the product command: a `product = true`
/// recipe parses, and carries the product build as its one emit-and-link step
/// (no `prepare`, no hand-written `build`).
#[test]
fn product_recipe_parses_and_names_the_product_target() {
    let recipe: crate::commands::corpus::SuiteTarget = toml::from_str(
        "emit = \"clif\"\nextension = \"o\"\nproduct = true\nrun = [\"{artifact}\"]\n",
    )
    .expect("product recipe parses");
    assert!(recipe.product);
    assert_eq!(recipe.emit.as_deref(), Some("clif"));
    assert!(recipe.prepare.is_empty() && recipe.build.is_empty());

    let plain: crate::commands::corpus::SuiteTarget =
        toml::from_str("emit = \"go\"\nextension = \"go\"\nrun = [\"{artifact}\"]\n")
            .expect("plain recipe parses");
    assert!(
        !plain.product,
        "a recipe is not a product lane unless it says so"
    );
}

fn external_recipe() -> crate::commands::corpus::SuiteTarget {
    toml::from_str("emit = \"sample\"\nextension = \"src\"\n").expect("external recipe")
}

#[test]
fn check_only_library_detour_handles_failures_and_target_scoped_passes() {
    fn run_case_with_failure(
        emit_failure: bool,
        build_failure: bool,
        has_entry: bool,
        rejects: bool,
    ) -> (serde_json::Value, Vec<String>) {
        let dir = tempfile::tempdir().expect("temporary external target");
        let input = dir.path().join("input.fab");
        std::fs::write(&input, "fn library() → signed { return 1 }\n").expect("write input");
        let fake_faber = dir.path().join("fake-faber");
        let script = format!(
            r#"#!/bin/sh
printf '%s\n' "$1" >> "$PWD/probe.log"
case "$1" in
  emit)
    if [ "{emit_failure}" = "true" ]; then echo 'emit failed' >&2; exit 1; fi
    echo source; exit 0;;
  run)
    if [ "{has_entry}" = "false" ]; then printf '%s\n' '{no_entry}' >&2; exit 1; fi
    exit 0;;
  check) exit 0;;
  *) exit 2;;
esac
"#,
            no_entry = radix_mir::names::NO_ENTRY_FUNCTION,
        );
        std::fs::write(&fake_faber, script).expect("write stand-in faber");
        std::fs::set_permissions(
            &fake_faber,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .expect("mark stand-in faber executable");

        let mut test_case = case(Outcome::Pass, None);
        test_case.timeout = Duration::from_secs(30);
        test_case.dir = dir.path().to_path_buf();
        test_case.input = input;
        test_case.expect = Some(Expected {
            exit: 0,
            exit_nonzero: false,
            stdout: None,
            stderr: None,
            stdout_contains: None,
            stderr_contains: Vec::new(),
            check_only: true,
        });
        test_case.target.rejects = rejects;

        let mut recipe = external_recipe();
        recipe.build = if build_failure {
            vec!["false".to_owned()]
        } else {
            Vec::new()
        };
        recipe.run = vec!["true".to_owned()];
        let workspace = dir.path().join("target/corpus/custom");
        let mut build_ms = 0.0;
        let row = super::run_case(
            &test_case,
            0,
            "custom",
            "external",
            &recipe,
            &fake_faber,
            dir.path(),
            &workspace,
            std::time::Instant::now(),
            &mut build_ms,
            None,
        );
        let log = std::fs::read_to_string(dir.path().join("probe.log"))
            .expect("read fake compiler command log")
            .lines()
            .map(str::to_owned)
            .collect();
        (row, log)
    }

    for build_failure in [false, true] {
        let (row, _) = run_case_with_failure(!build_failure, build_failure, false, false);
        assert_eq!(row["status"], "pass", "{row}");
        assert_eq!(row["phase"], "lower", "{row}");
        assert_eq!(row["lower_command"]["argv"][1], "check", "{row}");
        assert_eq!(row["lower_command"]["argv"][2], "--lower", "{row}");
        assert_eq!(row["lower_exit"], 0, "{row}");
    }

    let (run_row, run_log) = run_case_with_failure(false, false, false, false);
    assert_eq!(run_row["status"], "pass", "{run_row}");
    assert_eq!(run_row["phase"], "lower", "{run_row}");
    assert_eq!(run_row["lower_command"]["argv"][1], "check", "{run_row}");
    assert_eq!(run_row["lower_command"]["argv"][2], "--lower", "{run_row}");
    assert_eq!(run_row["lower_exit"], 0, "{run_row}");
    assert_eq!(run_log, ["emit", "run", "check"]);

    let (entry_pass_row, entry_pass_log) = run_case_with_failure(false, false, true, false);
    assert_eq!(entry_pass_row["status"], "pass", "{entry_pass_row}");
    assert_eq!(entry_pass_row["phase"], "run", "{entry_pass_row}");
    assert!(
        entry_pass_row.get("lower_command").is_none(),
        "{entry_pass_row}"
    );
    assert_eq!(entry_pass_log, ["emit", "run"]);

    let (entry_row, entry_log) = run_case_with_failure(true, false, true, false);
    assert_eq!(entry_row["status"], "fail", "{entry_row}");
    assert_eq!(entry_row["phase"], "emit", "{entry_row}");
    assert!(entry_row.get("lower_command").is_none(), "{entry_row}");
    assert_eq!(entry_log, ["emit", "run"]);

    let (reject_row, reject_log) = run_case_with_failure(true, false, false, true);
    assert_eq!(reject_row["status"], "fail", "{reject_row}");
    assert_eq!(reject_row["phase"], "emit", "{reject_row}");
    assert!(reject_row.get("lower_command").is_none(), "{reject_row}");
    assert_eq!(reject_log, ["emit"]);
}

#[test]
fn c_check_only_library_cases_get_an_empty_corpus_entry() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("temporary C corpus case");
    let input = dir.path().join("input.fab");
    fs::write(&input, r#"test "future" todo "later" {}"#).expect("write input");
    let fake_faber = dir.path().join("fake-faber");
    fs::write(
        &fake_faber,
        format!(
            "#!/bin/sh\nprintf '%s\\n' '{}' >&2\nexit 1\n",
            radix_mir::names::NO_ENTRY_FUNCTION
        ),
    )
    .expect("write stand-in faber");
    fs::set_permissions(&fake_faber, fs::Permissions::from_mode(0o755))
        .expect("make stand-in executable");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input;
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: true,
    });
    let c = r#"signed main(void) {
    faber_trap_class("no entry function in MIR program", 70);
}
"#;
    assert_eq!(
        super::c_check_only_library_entry(&test_case, &fake_faber, c, None),
        "signed main(void) {\n    return 0;\n}\n"
    );

    test_case.expect.as_mut().expect("expectation").check_only = false;
    assert_eq!(
        super::c_check_only_library_entry(&test_case, &fake_faber, c, None),
        c
    );
}

#[test]
fn command_expansion_sorts_globs_and_feeds_a_stdin_section() {
    let dir = tempfile::tempdir().expect("temporary command directory");
    std::fs::write(dir.path().join("z.wat"), "").expect("write glob match");
    std::fs::write(dir.path().join("a.wat"), "").expect("write glob match");
    let stdin = dir.path().join("stdin");
    std::fs::write(&stdin, b"unused").expect("write a source stand-in");
    let paths = super::Paths {
        suite: dir.path(),
        workspace: dir.path(),
        runtime: None,
        case_dir: dir.path(),
        source: &stdin,
        artifact: &stdin,
    };
    let (argv, output) = super::run_command(
        &[
            "printf".into(),
            "%s\\n".into(),
            format!("{}/*.wat", dir.path().display()),
        ],
        &paths,
        dir.path(),
        None,
        Duration::from_secs(2),
    )
    .expect("wildcard command succeeds");
    assert_eq!(argv[2], dir.path().join("a.wat").display().to_string());
    assert_eq!(argv[3], dir.path().join("z.wat").display().to_string());
    assert_eq!(
        output.stdout,
        format!("{}\n{}\n", argv[2], argv[3]).as_bytes()
    );

    let (_, output) = super::run_command(
        &["cat".into()],
        &paths,
        dir.path(),
        Some(&Fixture::text("fixture input")),
        Duration::from_secs(2),
    )
    .expect("stdin command succeeds");
    assert_eq!(output.stdout, b"fixture input\n");
    assert!(super::run_command(&[], &paths, dir.path(), None, Duration::from_secs(1)).is_err());
    assert!(
        super::run_command(
            &["echo".into(), format!("{}/*.missing", dir.path().display())],
            &paths,
            dir.path(),
            None,
            Duration::from_secs(1),
        )
        .is_err()
    );
}

#[test]
fn staged_files_expand_templates_and_create_runtime_links_idempotently() {
    let dir = tempfile::tempdir().expect("temporary staging directory");
    let runtime = dir.path().join("runtime");
    std::fs::create_dir(&runtime).expect("create runtime directory");
    let library = runtime.join("library");
    std::fs::write(&library, b"runtime").expect("write runtime fixture");
    let case_dir = dir.path().join("case");
    std::fs::create_dir(&case_dir).expect("create case directory");
    let source = case_dir.join("main.src");
    let artifact = case_dir.join("program");
    let paths = super::Paths {
        suite: dir.path(),
        workspace: dir.path(),
        runtime: Some(&runtime),
        case_dir: &case_dir,
        source: &source,
        artifact: &artifact,
    };
    let mut recipe = external_recipe();
    recipe.files.insert(
        "nested/config".into(),
        "{suite}|{workspace}|{runtime}|{case_dir}|{source}|{artifact}".into(),
    );
    recipe
        .links
        .insert("nested/library".into(), "{runtime}/library".into());

    for _ in 0..2 {
        super::prepare_files(&recipe, &paths, b"emitted").expect("stage files");
    }
    assert_eq!(
        std::fs::read(&source).expect("read emitted source"),
        b"emitted"
    );
    assert_eq!(
        std::fs::read_to_string(case_dir.join("nested/config")).expect("read config"),
        format!(
            "{}|{}|{}|{}|{}|{}",
            dir.path().display(),
            dir.path().display(),
            runtime.display(),
            case_dir.display(),
            source.display(),
            artifact.display()
        )
    );
    assert_eq!(
        std::fs::read_link(case_dir.join("nested/library")).expect("read link"),
        library
    );

    recipe.files.insert("../outside".into(), "refused".into());
    assert!(super::prepare_files(&recipe, &paths, b"emitted").is_err());
    assert!(!dir.path().join("outside").exists());
}

#[test]
fn stdout_line_replacements_preserve_unmapped_lines_and_invalid_bytes() {
    let mut output = exited(0, "");
    output.stdout = b"raw\nkeep\nraw".to_vec();
    let replacements = BTreeMap::from([("raw".to_owned(), "stable".to_owned())]);
    super::normalize_stdout_lines(&mut output, &replacements);
    assert_eq!(output.stdout, b"stable\nkeep\nstable");

    let invalid = vec![0xff, b'\n'];
    output.stdout = invalid.clone();
    super::normalize_stdout_lines(&mut output, &replacements);
    assert_eq!(output.stdout, invalid);
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn ordinary_oracles_control_child_and_product_recipe_phases() {
    use std::os::unix::fs::PermissionsExt;

    for (route, mode, rejects) in [
        ("child", "external", false),
        ("source", "external", false),
        ("linked", "external", false),
        ("child", "emit", false),
        ("child", "external", true),
    ] {
        for (emit_ok, build_ok, run, phase, reason) in [
            (true, true, "printf 'right\\n'", "run", ""),
            (
                true,
                true,
                "printf 'wrong\\n'",
                "run",
                "stdout diagnostic mismatch",
            ),
            (true, true, "exit 3", "run", "exit mismatch"),
            (true, false, "printf 'right\\n'", "build", "build failed"),
            (false, true, "printf 'right\\n'", "emit", ""),
        ] {
            if route == "linked" && !build_ok {
                continue; // A linked product skips the recipe build.
            }
            let dir = tempfile::tempdir().expect("temporary external target");
            let faber = dir.path().join("fake-faber");
            let script = if !emit_ok {
                "#!/bin/sh\nprintf fragment >&2\nexit 1\n".to_owned()
            } else if route == "linked" {
                format!(
                    "#!/bin/sh\ncat > program <<'PROGRAM'\n#!/bin/sh\n{run}\nPROGRAM\nchmod +x program\nprintf '%s/program\\n' \"$PWD\"\n"
                )
            } else if route == "source" {
                // A product build may emit source instead of a linked artifact.
                "#!/bin/sh\nprintf emit > main.src\nprintf '%s/main.src\\n' \"$PWD\"\n".to_owned()
            } else {
                "#!/bin/sh\nprintf emit\n".to_owned()
            };
            std::fs::write(&faber, script).expect("write stand-in faber");
            std::fs::set_permissions(&faber, std::fs::Permissions::from_mode(0o755))
                .expect("mark stand-in faber executable");
            let mut pinned = case(Outcome::Rejects, Some("emit"));
            pinned.target.rejects = rejects;
            if rejects {
                pinned.target.reject_tokens = vec!["TST001:expected".to_owned()];
            }
            pinned.dir = dir.path().to_path_buf();
            pinned.input = dir.path().join("input.fab");
            pinned.expect = Some(Expected {
                exit: 0,
                exit_nonzero: false,
                stdout: None,
                stderr: None,
                stdout_contains: Some("right".to_owned()),
                stderr_contains: Vec::new(),
                check_only: false,
            });
            let mut recipe = external_recipe();
            recipe.product = route != "child";
            recipe.build = vec![
                "sh".to_owned(),
                "-c".to_owned(),
                if build_ok {
                    "true"
                } else {
                    "echo broken >&2; exit 1"
                }
                .to_owned(),
            ];
            recipe.run = if route == "linked" {
                vec!["{artifact}".to_owned()]
            } else {
                vec!["sh".to_owned(), "-c".to_owned(), run.to_owned()]
            };
            let mut build_ms = 0.0;
            let row = super::run_case(
                &pinned,
                0,
                "custom",
                mode,
                &recipe,
                &faber,
                dir.path(),
                &dir.path().join("workspace"),
                std::time::Instant::now(),
                &mut build_ms,
                None,
            );
            if emit_ok && (mode == "emit" || rejects) {
                assert_eq!(
                    row["phase"],
                    if rejects && route != "child" {
                        "build"
                    } else {
                        "emit"
                    },
                    "{row}"
                );
                assert_eq!(
                    row["status"],
                    if rejects { "fail" } else { "pass" },
                    "{row}"
                );
                assert!(
                    row.get("build_command").is_none(),
                    "build must not start: {row}"
                );
                continue;
            }
            assert_eq!(
                row["phase"],
                if !emit_ok && route != "child" {
                    "build"
                } else {
                    phase
                },
                "{row}"
            );
            if !emit_ok {
                assert_eq!(row["status"], "fail", "{row}");
                assert!(
                    row["reason"]
                        .as_str()
                        .expect("compile failure")
                        .contains(if rejects {
                            "TST001:expected"
                        } else {
                            "fragment"
                        }),
                    "{row}"
                );
            } else {
                assert_eq!(
                    row["status"],
                    if reason.is_empty() { "pass" } else { "fail" },
                    "{row}"
                );
                if !reason.is_empty() {
                    assert!(
                        row["reason"]
                            .as_str()
                            .expect("failure reason")
                            .contains(reason),
                        "{row}"
                    );
                }
                if phase == "build" {
                    assert!(
                        row["reason"]
                            .as_str()
                            .expect("build failure")
                            .contains("broken"),
                        "{row}"
                    );
                    assert!(row["command"].is_null(), "run must not start: {row}");
                } else {
                    assert!(row["command"]["argv"].is_array(), "run must start: {row}");
                }
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn external_cpu_thread_sweep_emits_and_builds_each_count_without_run_argv_threads() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("external case");
    let input = dir.path().join("input.fab");
    std::fs::write(&input, "main {}\n").expect("write source");
    // The stand-in logs every invocation so the test can tell the per-count
    // emits and builds apart: `emit` receives `--threads N` as its fifth
    // argument and bakes it into the emitted source, while the runner
    // reference (`run --device cpu --threads N`) keeps the flag in its argv.
    let probe = dir.path().join("probe.log");
    let faber = dir.path().join("fake-faber");
    std::fs::write(
        &faber,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nif [ \"$1\" = run ]; then printf '%s\\n' \"$5\"; else printf 'threads %s\\n' \"$5\"; fi\n",
            probe.display()
        ),
    )
    .expect("write emitter stand-in");
    std::fs::set_permissions(&faber, std::fs::Permissions::from_mode(0o755))
        .expect("make emitter executable");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input;
    test_case.target.threads = Some(vec![1, 2]);
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: Some("1".to_owned()),
        stderr_contains: Vec::new(),
        check_only: false,
    });
    // The recipe flag, not the emit target's spelling, puts the sweep on the
    // emit-time route: an unmapped target still emits and builds once per
    // count because the recipe says its artifact bakes the worker count. The
    // build copies the fresh emit into the file the run command reads, so a
    // stale build cannot pass.
    let mut recipe = external_recipe();
    recipe.emit = Some("custom".to_owned());
    recipe.extension = Some("src".to_owned());
    recipe.emit_threads = true;
    recipe.build = vec![
        "/bin/sh".to_owned(),
        "-c".to_owned(),
        format!(
            "printf 'build %s\\n' \"$(grep -o '[0-9][0-9]*' main.src)\" >> '{}'\ncp main.src built.src",
            probe.display()
        ),
    ];
    recipe.run = vec![
        "/bin/sh".to_owned(),
        "-c".to_owned(),
        "grep -o '[0-9][0-9]*' \"$1\"".to_owned(),
        "unused".to_owned(),
        "built.src".to_owned(),
    ];
    let suite = dir.path();
    let mut build_ms = 0.0;
    let row = super::run_case(
        &test_case,
        0,
        "custom",
        "external",
        &recipe,
        &faber,
        suite,
        &suite.join("workspace"),
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["thread_counts"], serde_json::json!([1, 2]));
    assert_eq!(row["thread_count"], 2);
    assert!(
        row["reason"].as_str().unwrap().contains("thread count 2"),
        "{row}"
    );
    let probe_lines = probe_invocations(&probe);
    let emits: Vec<_> = probe_lines
        .iter()
        .filter(|line| line.starts_with("emit "))
        .collect();
    assert_eq!(emits.len(), 2, "{probe_lines:?}");
    assert!(emits[0].contains("--threads 1"), "{}", emits[0]);
    assert!(emits[1].contains("--threads 2"), "{}", emits[1]);
    let builds: Vec<_> = probe_lines
        .iter()
        .filter(|line| line.starts_with("build "))
        .collect();
    assert_eq!(builds, ["build 1", "build 2"], "{probe_lines:?}");
    let argv = row["command"]["argv"].as_array().expect("run argv");
    assert!(
        !argv.iter().any(|argument| argument == "--threads"),
        "{argv:?}"
    );
    assert!(
        argv.iter().any(|argument| argument == "built.src"),
        "{argv:?}"
    );
    let emit_argv = row["emit_command"]["argv"].as_array().expect("emit argv");
    assert!(
        emit_argv.iter().any(|argument| argument == "--threads"),
        "{emit_argv:?}"
    );
    assert!(
        emit_argv.iter().any(|argument| argument == "2"),
        "{emit_argv:?}"
    );

    std::fs::remove_file(&probe).expect("clear probe log");
    recipe.run = vec!["printf".to_owned(), "wrong".to_owned()];
    let runner_disagreement = super::run_case(
        &test_case,
        0,
        "custom",
        "external",
        &recipe,
        &faber,
        suite,
        &suite.join("workspace"),
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(
        runner_disagreement["status"], "fail",
        "{runner_disagreement}"
    );
    assert_eq!(runner_disagreement["thread_count"], 1);
    assert!(
        runner_disagreement["reason"]
            .as_str()
            .unwrap()
            .contains("thread count 1 disagrees with runner"),
        "{runner_disagreement}"
    );
    let probe_lines = probe_invocations(&probe);
    let emits: Vec<_> = probe_lines
        .iter()
        .filter(|line| line.starts_with("emit "))
        .collect();
    assert_eq!(emits.len(), 1, "{probe_lines:?}");
    assert!(emits[0].contains("--threads 1"), "{}", emits[0]);
    // The runner reference keeps `--threads` in its own argv.
    let runner_runs: Vec<_> = probe_lines
        .iter()
        .filter(|line| line.starts_with("run "))
        .collect();
    assert_eq!(runner_runs.len(), 1, "{probe_lines:?}");
    assert!(runner_runs[0].contains("--threads 1"), "{}", runner_runs[0]);
    let argv = runner_disagreement["command"]["argv"]
        .as_array()
        .expect("run argv");
    assert!(
        !argv.iter().any(|argument| argument == "--threads"),
        "{argv:?}"
    );
}

#[cfg(unix)]
#[test]
fn external_package_thread_sweep_builds_once_per_count_without_run_argv_threads() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("external case");
    let package = dir.path().join("package");
    std::fs::create_dir(&package).expect("package dir");
    std::fs::write(package.join("main.fab"), "main {}\n").expect("write source");
    // The stand-in answers the package build once per count: it bakes the
    // `--threads N` it received into the emitted source it prints, and logs
    // every invocation. The runner reference keeps `--threads` in its argv.
    let probe = dir.path().join("probe.log");
    let faber = dir.path().join("fake-faber");
    std::fs::write(
        &faber,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nif [ \"$1\" = build ]; then threads=0; prev=; for arg in \"$@\"; do if [ \"$prev\" = --threads ]; then threads=$arg; fi; prev=$arg; done; printf 'threads %s\\n' \"$threads\" > program.src; printf '%s/program.src\\n' \"$PWD\"; elif [ \"$1\" = run ]; then printf '%s\\n' \"$5\"; fi\n",
            probe.display()
        ),
    )
    .expect("write emitter stand-in");
    std::fs::set_permissions(&faber, std::fs::Permissions::from_mode(0o755))
        .expect("make emitter executable");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = package;
    test_case.target.threads = Some(vec![1, 2]);
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: Some("1".to_owned()),
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let mut recipe = external_recipe();
    recipe.emit = Some("go".to_owned());
    recipe.extension = Some("src".to_owned());
    recipe.emit_threads = true;
    recipe.build = vec![
        "/bin/sh".to_owned(),
        "-c".to_owned(),
        format!(
            "printf 'build %s\\n' \"$(grep -o '[0-9][0-9]*' main.src)\" >> '{}'\ncp main.src built.src",
            probe.display()
        ),
    ];
    recipe.run = vec![
        "/bin/sh".to_owned(),
        "-c".to_owned(),
        "grep -o '[0-9][0-9]*' \"$1\"".to_owned(),
        "unused".to_owned(),
        "built.src".to_owned(),
    ];
    let suite = dir.path();
    let mut build_ms = 0.0;
    let home = dir.path().join("home");
    let row = super::run_case(
        &test_case,
        0,
        "custom",
        "external",
        &recipe,
        &faber,
        suite,
        &suite.join("workspace"),
        std::time::Instant::now(),
        &mut build_ms,
        Some(&home),
    );
    // The run prints the count its own build baked, so only count 1 meets the
    // `stdout_contains` oracle; the sweep stops naming count 2 as the failure.
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["thread_count"], 2, "{row}");
    assert!(
        row["reason"].as_str().unwrap().contains("thread count 2"),
        "{row}"
    );
    let probe_lines = probe_invocations(&probe);
    for line in probe_lines.iter().filter(|line| {
        line.starts_with("run ") || (line.starts_with("build ") && line.contains("--out-dir"))
    }) {
        assert!(
            line.contains(&format!("--library-home {}", home.display())),
            "{line}"
        );
    }
    let builds: Vec<_> = probe_lines
        .iter()
        .filter(|line| line.starts_with("build ") && line.contains("--out-dir"))
        .collect();
    assert_eq!(builds.len(), 2, "{probe_lines:?}");
    assert!(builds[0].contains("--threads 1"), "{}", builds[0]);
    assert!(builds[1].contains("--threads 2"), "{}", builds[1]);
    let recipe_builds: Vec<_> = probe_lines
        .iter()
        .filter(|line| line.starts_with("build ") && !line.contains("--out-dir"))
        .collect();
    assert_eq!(recipe_builds, ["build 1", "build 2"], "{probe_lines:?}");
    let argv = row["command"]["argv"].as_array().expect("run argv");
    assert!(
        !argv.iter().any(|argument| argument == "--threads"),
        "{argv:?}"
    );
    assert!(
        argv.iter().any(|argument| argument == "built.src"),
        "{argv:?}"
    );
}

#[cfg(unix)]
#[test]
fn external_cpu_thread_sweep_build_failure_keeps_the_failing_count_on_the_row() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("external case");
    let input = dir.path().join("input.fab");
    std::fs::write(&input, "main {}\n").expect("write source");
    // The stand-in only has to answer the sweep's per-count emit; the build
    // is what fails, so the row must still say which count died.
    let faber = dir.path().join("fake-faber");
    std::fs::write(&faber, "#!/bin/sh\nprintf 'threads %s\\n' \"$5\"\n")
        .expect("write emitter stand-in");
    std::fs::set_permissions(&faber, std::fs::Permissions::from_mode(0o755))
        .expect("make emitter executable");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input;
    test_case.target.threads = Some(vec![1, 2]);
    // The recipe's emit-time flag keeps the sweep on the emitted-host lane; the
    // build fails before any run, so the failure row carries the sweep fields
    // the success paths stamp: the failing count and the full sweep.
    let mut recipe = external_recipe();
    recipe.emit = Some("go".to_owned());
    recipe.extension = Some("src".to_owned());
    recipe.emit_threads = true;
    recipe.build = vec!["/bin/sh".to_owned(), "-c".to_owned(), "exit 7".to_owned()];
    let suite = dir.path();
    let mut build_ms = 0.0;
    let row = super::run_case(
        &test_case,
        0,
        "custom",
        "external",
        &recipe,
        &faber,
        suite,
        &suite.join("workspace"),
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["phase"], "build", "{row}");
    assert_eq!(row["thread_count"], 1, "{row}");
    assert_eq!(row["thread_counts"], serde_json::json!([1, 2]), "{row}");
    assert!(
        row["reason"].as_str().unwrap().contains("build failed"),
        "{row}"
    );
}

#[cfg(unix)]
fn probe_invocations(probe: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(probe)
        .expect("probe log")
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
fn external_case_runs_emitted_source_and_applies_stdout_normalization() {
    let dir = tempfile::tempdir().expect("temporary external target");
    // WHY: a stand-in for the `faber` binary whose `emit` prints fixed source on every
    // platform; BSD printf rejects the extra operands of `printf emit -t ...`.
    let faber = dir.path().join("fake-faber");
    std::fs::write(&faber, "#!/bin/sh\nprintf emit\n").expect("write stand-in faber");
    std::fs::set_permissions(&faber, std::os::unix::fs::PermissionsExt::from_mode(0o755))
        .expect("mark stand-in faber executable");
    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = dir.path().join("input.fab");
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: Some("stable".to_owned()),
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let mut recipe = external_recipe();
    recipe.build = vec!["true".to_owned()];
    recipe.run = vec!["printf".to_owned(), "raw\\n".to_owned()];
    recipe
        .stdout_lines
        .insert("raw".to_owned(), "stable".to_owned());
    let suite = dir.path();
    let workspace = suite.join("target/corpus/sample");
    let mut build_ms = 0.0;
    let row = super::run_case(
        &test_case,
        0,
        "custom",
        "external",
        &recipe,
        &faber,
        suite,
        &workspace,
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(row["status"], "pass");
    assert_eq!(
        std::fs::read(workspace.join("case_0000/main.src")).expect("read staged source"),
        b"emit"
    );
}

/// Exercise the tracked reference recipe through discovery, product execution and failures.
#[cfg(unix)]
#[test]
fn reference_c_product_reports_cases_and_plugin_failures() {
    use std::os::unix::fs::PermissionsExt;
    let suite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let loaded = load_suite(&suite, "c")
        .unwrap_or_else(|error| panic!("reference C recipe and discovery: {error}"));
    let recipe = loaded.recipe.expect("C recipe");
    let mut cases = loaded.cases;
    let index = cases
        .iter()
        .position(|case| case.id == "feature/functio/inline-comment-statement.fab")
        .expect("reference check-only case");
    let mut test_case = cases.swap_remove(index);
    // Make this discovered case executable for the product-path probe.
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: Some("reference-c-ok".to_owned()),
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let dir = tempfile::tempdir().unwrap();
    let faber = dir.path().join("faber");
    fs::write(&faber, "#!/bin/sh\nprintf '#!/bin/sh\\nprintf reference-c-ok\\\\n\\n' > program\nchmod +x program\nprintf '%s/program\\n' \"$PWD\"\n").unwrap();
    fs::set_permissions(&faber, fs::Permissions::from_mode(0o755)).unwrap();
    let run = |case: &Case| {
        super::run_case_row(
            case,
            0,
            "c",
            "external",
            &recipe,
            &faber,
            &suite,
            &dir.path().join("workspace"),
            None,
            None,
        )
        .0
    };
    let row = run(&test_case);
    assert_eq!(row["type"], "case", "{row}");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["phase"], "run", "{row}");

    // A check-only library would otherwise replace build failure with a lower-only pass.
    test_case.expect.as_mut().unwrap().check_only = true;
    for (reason, status) in [
        ("install faber-emit-c", 69),
        ("C runtime missing: install plugin runtime", 78),
        ("plugin build failed: C runtime missing", 70),
        ("plugin reports missing runtime as data error", 65),
    ] {
        fs::write(&faber, format!("#!/bin/sh\ncase \"$1\" in\n  build) echo '{reason}' >&2; exit {status};;\n  run) echo 'no entry function in MIR program' >&2; exit 1;;\n  check) exit 0;;\nesac\n")).unwrap();
        let row = run(&test_case);
        assert_eq!(row["status"], "fail", "{row}");
        assert_eq!(row["phase"], "build", "{row}");
        assert!(row["reason"].as_str().unwrap().contains(reason), "{row}");
    }
}

/// A `release = true` recipe builds the optimized profile: its product build
/// passes `--release` to `faber build`, and a recipe without it does not.
#[test]
fn release_recipe_passes_release_to_the_product_build() {
    use std::os::unix::fs::PermissionsExt;

    for release in [false, true] {
        let dir = tempfile::tempdir().expect("temporary external target");
        let faber = dir.path().join("fake-faber");
        let recorded = dir.path().join("build-args.txt");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nprintf '#!/bin/sh\\nprintf right\\\\n\\n' > program\nchmod +x program\nprintf '%s/program\\n' \"$PWD\"\n",
            recorded.display()
        );
        std::fs::write(&faber, script).expect("write stand-in faber");
        std::fs::set_permissions(&faber, std::fs::Permissions::from_mode(0o755))
            .expect("mark stand-in faber executable");
        let mut built = case(Outcome::Pass, None);
        built.dir = dir.path().to_path_buf();
        built.input = dir.path().join("input.fab");
        built.expect = Some(Expected {
            exit: 0,
            exit_nonzero: false,
            stdout: None,
            stderr: None,
            stdout_contains: Some("right".to_owned()),
            stderr_contains: Vec::new(),
            check_only: false,
        });
        let recipe: crate::commands::corpus::SuiteTarget = toml::from_str(&format!(
            "emit = \"sample\"\nextension = \"src\"\nproduct = true\nrelease = {release}\nrun = [\"{{artifact}}\"]\n"
        ))
        .expect("release recipe parses");
        let mut build_ms = 0.0;
        let row = super::run_case(
            &built,
            0,
            "custom",
            "external",
            &recipe,
            &faber,
            dir.path(),
            &dir.path().join("workspace"),
            std::time::Instant::now(),
            &mut build_ms,
            None,
        );
        assert_eq!(row["status"], "pass", "{row}");
        let args = std::fs::read_to_string(&recorded).expect("read recorded build args");
        let args: Vec<&str> = args.lines().collect();
        assert_eq!(args[..3], ["build", "-t", "sample"], "{args:?}");
        assert_eq!(args.contains(&"--release"), release, "{args:?}");
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn in_process_emit_resolves_frontmatter_locale_without_a_dev_root() {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("locale.fab");
    fs::write(
        &input,
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    print 1\n}\n",
    )
    .expect("write source");
    let mut case = case(Outcome::Pass, None);
    case.input = input;
    // Model a release binary whose build checkout is gone: the configured
    // root holds no pack, so only the product's embedded reader packs can
    // serve the source's declared locale.
    let base = super::corpus_locale_base().with_locale_root(dir.path().join("absent-locale-root"));
    let results = [
        super::compile_api_emit(&case, radix::module::Target::MirClif, &base),
        super::compile_api_emit_with_host_workers(
            &case,
            radix::module::Target::MirClif,
            &base,
            radix::module::driver::HostWorkerCount::Fixed(std::num::NonZeroU32::new(2).expect("2")),
        ),
    ];
    for result in results {
        assert!(
            result.success(),
            "frontmatter locale must resolve through the product packs: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn source_policy_external_child_and_library_detour_forward_home() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().expect("temporary directory");
    let compiler = dir.path().join("compiler");
    let log = dir.path().join("log");
    fs::write(&compiler, format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\ncase \"$1\" in\n emit) exit 1;;\n run) echo '{}' >&2; exit 1;;\n check) exit 0;;\nesac\n", log.display(), radix_mir::names::NO_ENTRY_FUNCTION)).expect("script");
    fs::set_permissions(&compiler, fs::Permissions::from_mode(0o755)).expect("chmod");
    let mut pinned = case(Outcome::Pass, None);
    pinned.dir = dir.path().to_path_buf();
    pinned.input = dir.path().join("input.fab");
    fs::write(&pinned.input, "main {}\n").expect("input");
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: true,
    });
    let mut recipe = external_recipe();
    recipe.run = vec!["true".to_owned()];
    let home = dir.path().join("chosen-home");
    for selected in [Some(home.as_path()), None] {
        let _ = fs::remove_file(&log);
        let mut build_ms = 0.0;
        let row = super::run_case(
            &pinned,
            0,
            "custom",
            "external",
            &recipe,
            &compiler,
            dir.path(),
            &dir.path().join("workspace"),
            std::time::Instant::now(),
            &mut build_ms,
            selected,
        );
        assert_eq!(row["phase"], "lower", "{row}");
        let log = fs::read_to_string(&log).expect("child log");
        let lines: Vec<_> = log.lines().collect();
        assert_eq!(lines.len(), 3, "{log}");
        for line in lines {
            assert_eq!(
                line.contains(&format!("--library-home {}", home.display())),
                selected.is_some(),
                "{line}"
            );
        }
    }
}

#[test]
fn source_policy_child_override_precedes_program_arguments() {
    let home = std::path::Path::new("/chosen");
    let mut args = vec!["run", "main.fab", "--", "--library-home", "program-value"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    super::super::append_library_home_args(&mut args, Some(home));
    assert_eq!(
        args,
        [
            "run",
            "main.fab",
            "--library-home",
            "/chosen",
            "--",
            "--library-home",
            "program-value"
        ]
    );
    let mut without_home = vec!["run".to_owned(), "--".to_owned(), "argument".to_owned()];
    super::super::append_library_home_args(&mut without_home, None);
    assert_eq!(without_home, ["run", "--", "argument"]);
}

#[cfg(unix)]
#[test]
fn source_policy_corpus_mir_forwards_only_explicit_home() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("calls");
    let faber = dir.path().join("fake-faber");
    fs::write(
        &faber,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nprintf mir\n",
            log.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&faber, fs::Permissions::from_mode(0o755)).unwrap();
    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = dir.path().join("main.fab");
    let recipe = external_recipe();
    let home = dir.path().join("home");
    for override_home in [Some(home.as_path()), None] {
        let mut build_ms = 0.0;
        super::run_case(
            &test_case,
            0,
            "custom",
            "mir",
            &recipe,
            &faber,
            dir.path(),
            &dir.path().join("workspace"),
            std::time::Instant::now(),
            &mut build_ms,
            override_home,
        );
    }
    let calls = probe_invocations(&log);
    let mir: Vec<_> = calls
        .iter()
        .filter(|line| line.starts_with("debug mir "))
        .collect();
    assert_eq!(mir.len(), 2, "{calls:?}");
    assert!(mir[0].contains(&format!("--library-home {}", home.display())));
    assert!(!mir[1].contains("--library-home"));
}

#[cfg(unix)]
#[test]
fn sibling_importing_c_corpus_case_routes_through_package_build() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("temporary c corpus directory");
    let numeri = dir.path().join("numeri.fab");
    let entry = dir.path().join("cross-module.fab");
    fs::write(
        &numeri,
        "@ public\nconst signed BASE = 5\n\n@ public\nfn septem() → signed {\n    return 7\n}\n",
    )
    .expect("write numeri.fab");
    fs::write(
        &entry,
        "import from \"./numeri\"\n\nconst signed A = comptime {\n    return numeri.BASE + 1\n}\n\nconst signed B = comptime {\n    return numeri.septem()\n}\n\nmain {\n    print A\n    print B\n}\n",
    )
    .expect("write cross-module.fab");

    let recorded = dir.path().join("build-args.txt");
    let faber = dir.path().join("fake-faber");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nprintf '#!/bin/sh\\nprintf \"6\\\\n7\\\\n\"\\n' > program\nchmod +x program\nprintf '%s/program\\n' \"$PWD\"\n",
        recorded.display()
    );
    fs::write(&faber, script).expect("write stand-in faber");
    fs::set_permissions(&faber, fs::Permissions::from_mode(0o755)).expect("chmod stand-in faber");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = entry.clone();
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("6\n7\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let mut recipe = external_recipe();
    recipe.emit = Some("c".to_owned());
    recipe.run = vec!["{artifact}".to_owned()];

    let workspace = dir.path().join("workspace");
    let mut build_ms = 0.0;
    let row = super::run_case(
        &test_case,
        0,
        "c",
        "external",
        &recipe,
        &faber,
        dir.path(),
        &workspace,
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(row["status"], "pass", "{row}");

    let args: Vec<String> = fs::read_to_string(&recorded)
        .expect("read recorded build args")
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        args.get(0..4),
        Some(
            ["build", "-t", "c", &entry.display().to_string()]
                .map(str::to_owned)
                .as_slice()
        ),
        "sibling-importing C corpus case must route through `faber build -t c`: {args:?}"
    );
}

#[test]
fn select_emit_route_detects_package_directory_input() {
    let dir = tempfile::tempdir().expect("temporary package");
    let mut test_case = case(Outcome::Pass, None);
    test_case.input = dir.path().to_path_buf();
    let route = super::select_emit_route(&test_case, "go", "external", &external_recipe());
    assert!(route.package_build);
    assert_eq!(route.api_target, None);
    assert!(!route.thread_sweep);
}

#[cfg(unix)]
#[test]
fn linked_package_runs_with_package_and_sibling_fixtures() {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().expect("temporary suite");
    let package = root.path().join("package");
    let sibling = root.path().join("fixtures");
    fs::create_dir_all(&package).expect("package directory");
    fs::create_dir_all(&sibling).expect("fixture directory");
    fs::write(package.join("faber.toml"), "[package]\n").expect("package manifest");
    fs::write(sibling.join("sample.kir"), "fixture").expect("sibling fixture");

    let faber = root.path().join("fake-faber");
    fs::write(
        &faber,
        r#"#!/bin/sh
cat > program <<'EOF'
#!/bin/sh
test -f faber.toml && test "$(cat ../fixtures/sample.kir)" = fixture || exit 1
echo ready
EOF
chmod +x program
printf '%s/program\n' "$PWD"
"#,
    )
    .expect("stand-in builder");
    fs::set_permissions(&faber, fs::Permissions::from_mode(0o755)).expect("executable builder");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = package.clone();
    test_case.input = package.clone();
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("ready\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let mut recipe = external_recipe();
    recipe.run = vec!["{artifact}".to_owned()];
    let workspace = root.path().join("workspace");
    let mut build_ms = 0.0;
    let row = super::run_case(
        &test_case,
        0,
        "rust",
        "external",
        &recipe,
        &faber,
        root.path(),
        &workspace,
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["command"]["cwd"], serde_json::json!(package));
    assert!(workspace.join("case_0000/program").is_file());
    assert!(!package.join("program").exists());
}

#[test]
fn go_import_reference_cases_route_through_package_build() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/importa");
    for name in [
        "alias.fab",
        "default-minimal.fab",
        "importa.fab",
        "imported-constant-projection.fab",
        "imported-failable-record-call.fab",
        "imported-record-return.fab",
        "wildcard.fab",
    ] {
        let mut test_case = case(Outcome::Pass, None);
        test_case.input = root.join(name);
        let route = super::select_emit_route(&test_case, "go", "external", &external_recipe());
        assert!(route.package_build, "{name}");
        let emit = super::select_emit_route(&test_case, "go", "emit", &external_recipe());
        assert!(!emit.package_build, "{name}: emit stays single-file");
    }
}

#[test]
fn select_emit_route_detects_product_recipe() {
    let dir = tempfile::tempdir().expect("temporary case");
    let input = dir.path().join("main.fab");
    std::fs::write(&input, "main {}\n").expect("write input");
    let mut test_case = case(Outcome::Pass, None);
    test_case.input = input;
    let mut recipe = external_recipe();
    recipe.product = true;
    let route = super::select_emit_route(&test_case, "go", "build", &recipe);
    assert!(route.package_build);
    assert!(!route.thread_sweep);
}

#[test]
fn select_emit_route_maps_file_input_to_api_target() {
    let dir = tempfile::tempdir().expect("temporary case");
    let input = dir.path().join("main.fab");
    std::fs::write(&input, "main {}\n").expect("write input");
    let mut test_case = case(Outcome::Pass, None);
    test_case.input = input;
    let route = super::select_emit_route(&test_case, "go", "external", &external_recipe());
    assert_eq!(route.api_target, Some(radix::module::Target::HirGo));
    assert!(!route.package_build);
}

#[test]
fn select_emit_route_keeps_mir_off_the_api_route() {
    let dir = tempfile::tempdir().expect("temporary case");
    let input = dir.path().join("main.fab");
    std::fs::write(&input, "main {}\n").expect("write input");
    let mut test_case = case(Outcome::Pass, None);
    test_case.input = input;
    let route = super::select_emit_route(&test_case, "go", "mir", &external_recipe());
    assert_eq!(route.api_target, None);
}

#[test]
fn select_emit_route_sweeps_threads_only_when_the_recipe_bakes_them() {
    let dir = tempfile::tempdir().expect("temporary case");
    let input = dir.path().join("main.fab");
    std::fs::write(&input, "main {}\n").expect("write input");
    let mut test_case = case(Outcome::Pass, None);
    test_case.input = input;
    test_case.target.threads = Some(vec![1, 2]);
    let mut recipe = external_recipe();
    recipe.emit_threads = true;
    let route = super::select_emit_route(&test_case, "go", "external", &recipe);
    assert!(route.thread_sweep);
    let route = super::select_emit_route(&test_case, "go", "build", &recipe);
    assert!(!route.thread_sweep);
    recipe.emit_threads = false;
    let route = super::select_emit_route(&test_case, "go", "external", &recipe);
    assert!(!route.thread_sweep);
}

#[cfg(unix)]
#[test]
fn wasm_single_file_emit_routes_through_recording_child() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("wasm emit case");
    let input = dir.path().join("main.fab");
    std::fs::write(&input, "main {}\n").expect("write source");
    let probe = dir.path().join("probe.log");
    let faber = dir.path().join("fake-faber");
    std::fs::write(
        &faber,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nprintf '(module)\\n'\n",
            probe.display()
        ),
    )
    .expect("write recording child");
    std::fs::set_permissions(&faber, std::fs::Permissions::from_mode(0o755))
        .expect("make recording child executable");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input.clone();
    let recipe: crate::commands::corpus::SuiteTarget =
        toml::from_str("mode = \"emit\"\nemit = \"wasm\"\n").expect("wasm emit recipe");

    let route = super::select_emit_route(&test_case, "wasm", "emit", &recipe);
    assert_eq!(route.api_target, None);
    assert!(!route.package_build);
    assert!(!route.thread_sweep);

    // Package directory inputs and product recipes still take the package build route.
    let mut pkg_case = case(Outcome::Pass, None);
    pkg_case.input = dir.path().to_path_buf();
    let pkg_route = super::select_emit_route(&pkg_case, "wasm", "build", &external_recipe());
    assert!(pkg_route.package_build);
    assert_eq!(pkg_route.api_target, None);
    let mut product_recipe = external_recipe();
    product_recipe.emit = Some("wasm".to_owned());
    product_recipe.product = true;
    let product_route = super::select_emit_route(&test_case, "wasm", "build", &product_recipe);
    assert!(product_route.package_build);
    assert_eq!(product_route.api_target, None);

    let suite = dir.path();
    let mut build_ms = 0.0;
    let row = super::run_case(
        &test_case,
        0,
        "wasm",
        "emit",
        &recipe,
        &faber,
        suite,
        &suite.join("workspace"),
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["phase"], "emit", "{row}");
    assert_eq!(row["exit"], 0, "{row}");
    assert!(row["emit"].is_null(), "{row}");
    assert_eq!(
        row["command"]["argv"],
        serde_json::json!([
            faber.display().to_string(),
            "emit",
            "-t",
            "wasm",
            input.display().to_string(),
        ]),
        "{row}"
    );
    assert_eq!(
        probe_invocations(&probe),
        vec![format!("emit -t wasm {}", input.display())]
    );
}

#[cfg(unix)]
#[test]
fn wasm_single_file_emit_threads_routes_through_recording_child() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("wasm emit_threads case");
    let input = dir.path().join("main.fab");
    std::fs::write(&input, "main {}\n").expect("write source");
    let probe = dir.path().join("probe.log");
    let faber = dir.path().join("fake-faber");
    std::fs::write(
        &faber,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nprintf '(module)\\n'\n",
            probe.display()
        ),
    )
    .expect("write recording child");
    std::fs::set_permissions(&faber, std::fs::Permissions::from_mode(0o755))
        .expect("make recording child executable");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input.clone();
    test_case.target.threads = Some(vec![1, 2]);
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("(module)\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });

    let mut recipe = external_recipe();
    recipe.emit = Some("wasm".to_owned());
    recipe.extension = Some("wat".to_owned());
    recipe.emit_threads = true;
    recipe.run = vec!["cat".to_owned(), "main.wat".to_owned()];

    let route = super::select_emit_route(&test_case, "wasm", "external", &recipe);
    assert_eq!(route.api_target, None);
    assert!(!route.package_build);
    assert!(route.thread_sweep);

    let suite = dir.path();
    let mut build_ms = 0.0;
    let row = super::run_case(
        &test_case,
        0,
        "wasm",
        "external",
        &recipe,
        &faber,
        suite,
        &suite.join("workspace"),
        std::time::Instant::now(),
        &mut build_ms,
        None,
    );
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["thread_counts"], serde_json::json!([1, 2]), "{row}");
    let probe_lines = probe_invocations(&probe);
    let emits: Vec<_> = probe_lines
        .iter()
        .filter(|line| line.starts_with("emit "))
        .collect();
    assert_eq!(
        emits,
        vec![
            &format!("emit -t wasm --threads 1 {}", input.display()),
            &format!("emit -t wasm --threads 2 {}", input.display()),
        ],
        "{probe_lines:?}"
    );
    assert_eq!(
        row["emit_command"]["argv"],
        serde_json::json!([
            faber.display().to_string(),
            "emit",
            "-t",
            "wasm",
            "--threads",
            "2",
            input.display().to_string(),
        ]),
        "{row}"
    );
}

#[test]
fn a_pinned_c_refusal_passes_the_api_emit_route_an_unpinned_one_is_refused() {
    // A single-file case on the `c` lane is compiled in-process and its diagnostic summaries are
    // judged by `judge_api_emit_failure`. A case whose own `[case.targets.c.expect]` pins the
    // refusal (a nonzero exit and the flat code it must carry) passes on that refusal instead of
    // resurfacing as a refusal on the C cadence; the same refusal without the pin stays a named
    // not-yet refusal.
    let suite = tempfile::tempdir().expect("suite directory");
    let cases = suite.path().join("cases");
    fs::create_dir_all(&cases).expect("case directory");
    fs::write(
        suite.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .expect("suite manifest");
    fs::write(
        cases.join("pinned.fab"),
        "+++ toml\nlocale = \"en\"\n[case.targets.c.expect]\nexit_nonzero = true\n\
         stderr_contains = [\"E1765\"]\n+++ faber\nmain {\n    print \"a\"\n}\n",
    )
    .expect("pinned case");
    fs::write(
        cases.join("unpinned.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    print \"a\"\n}\n",
    )
    .expect("unpinned case");
    let loaded =
        load_suite(suite.path(), "c").unwrap_or_else(|error| panic!("c lane cases: {error}"));
    let named = |file: &str| {
        loaded
            .cases
            .iter()
            .find(|case| case.input.file_name().is_some_and(|name| name == file))
            .unwrap_or_else(|| panic!("{file} is a c lane case"))
    };
    let pinned = named("pinned.fab");
    let unpinned = named("unpinned.fab");
    let pin = pinned.expected().expect("the c pin loads");
    assert!(pin.exit_nonzero, "the pin expects a nonzero exit");
    assert_eq!(pin.stderr_contains, ["E1765"]);
    assert!(!unpinned.expected().expect("defaults").exit_nonzero);

    let code = radix::module::diagnostics::DiagnosticId::CodegenUnsupportedNotYet;
    assert_eq!(
        code.code(),
        "E1765",
        "the pin names this refusal's flat code"
    );
    let summary = super::emit_diagnostic_summary(&radix::Diagnostic::from_id(
        code,
        "code generation failed: import (library modules) is not supported on the c target yet",
    ));
    assert_eq!(
        super::judge_api_emit_failure(pinned, &summary),
        (
            "pass",
            Some("compile-time rejection matched the case oracle: E1765".to_owned()),
            None
        )
    );
    let (status, _, refusal) = super::judge_api_emit_failure(unpinned, &summary);
    assert_eq!(
        (status, refusal),
        ("refused", Some(super::super::RefusalClass::NotYet))
    );
}

#[test]
fn narrow_integer_widening_suite_loads_with_plugin_product_swift_recipe() {
    let suite =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/narrow-integer-widening");
    let loaded = load_suite(&suite, "clif")
        .unwrap_or_else(|error| panic!("narrow-integer-widening suite must load cleanly: {error}"));
    assert_eq!(loaded.cases.len(), 1);
    let swift = load_suite(&suite, "swift")
        .unwrap_or_else(|error| panic!("swift must load as a plugin product recipe: {error}"));
    let recipe = swift.recipe.expect("swift recipe");
    assert!(recipe.product);
    assert!(recipe.runtime.is_none());
    assert_eq!(recipe.emit.as_deref(), Some("swift"));
    assert_eq!(recipe.run, ["{artifact}"]);
}

#[test]
fn build_phase_classifies_plugin_not_yet_refusals_and_keeps_build_failures() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::Output;

    let output_with_stderr = |stderr: &str| Output {
        status: std::process::ExitStatus::from_raw(70 << 8),
        stdout: Vec::new(),
        stderr: stderr.as_bytes().to_vec(),
    };

    let normal = case(Outcome::Pass, None);
    let not_yet = output_with_stderr(
        "error: : [not_yet] Tensor is not supported in the Swift backend [swift_type_unsupported_not_yet]\n\
         error: `faber-emit-swift build` failed with exit status: 2 (plugin refusal)\n",
    );
    let (status, reason, class) = super::judge_phase(&normal, "build", &not_yet);
    assert_eq!(status, "refused");
    assert_eq!(class, Some(super::super::RefusalClass::NotYet));
    assert!(
        reason
            .as_deref()
            .is_some_and(|r| r.contains("swift_type_unsupported_not_yet")),
        "{reason:?}"
    );

    let build_err = output_with_stderr(
        "error: : [build] main.swift:10: error: cannot find 'foo' in scope\n\
         error: `faber-emit-swift build` failed with exit status: 1 (plugin refusal)\n",
    );
    let (status, _, class) = super::judge_phase(&normal, "build", &build_err);
    assert_eq!(status, "fail");
    assert_eq!(class, None);

    // A case whose own reject oracle explicitly pins the plugin refusal shape still scores Designed.
    let mut pinned = case(Outcome::Pass, None);
    pinned.target.reject_tokens = vec!["swift_type_unsupported_not_yet".to_owned()];
    let (status, _, class) = super::judge_phase(&pinned, "build", &not_yet);
    assert_eq!(status, "refused");
    assert_eq!(class, Some(super::super::RefusalClass::Designed));
}

#[test]
fn external_plugin_capability_refusals_classify_by_category_and_keep_build_errors_as_failures() {
    use super::super::{RefusalClass, named_capability_refusal};

    // Protocol-1 `not_yet` refusal with warnings preceding it (as emitted by `faber build -t swift`).
    let swift_not_yet = concat!(
        "warning[W0014]: jobs.fab:13\n",
        "  | fn run() args args -> void {\n",
        "error: : [not_yet] Swift CLI surface is not supported yet: swift_cli_mounted_command_unsupported [swift_cli_mounted_command_unsupported_not_yet]\n",
        "error: `<emitters>/faber-emit-swift build` failed with exit status: 2 (plugin refusal)\n",
    );
    assert_eq!(
        named_capability_refusal(swift_not_yet),
        Some((
            "swift_cli_mounted_command_unsupported_not_yet".to_owned(),
            RefusalClass::NotYet
        ))
    );

    // File-located refusal with trailing text span and no separate `[shape]` identifier.
    let located_not_yet = "error: src/main.fab:12: [not_yet] unsupported operand (line 12)\n";
    assert_eq!(
        named_capability_refusal(located_not_yet),
        Some(("not_yet".to_owned(), RefusalClass::NotYet))
    );

    // Refusal whose prose contains brackets before the trailing `[shape]`.
    let bracketed_prose = "error: : [not_yet] lowering for Scan { statements: [a, b] } not implemented [swift_expr_not_implemented_not_yet]\n";
    assert_eq!(
        named_capability_refusal(bracketed_prose),
        Some((
            "swift_expr_not_implemented_not_yet".to_owned(),
            RefusalClass::NotYet
        ))
    );

    // `target_refusal` with `_deferred` shape classifies as NotYet; without `_not_yet`/`_deferred`, Never.
    assert_eq!(
        named_capability_refusal(
            "error: : [target_refusal] Rust target-native import `python` from `math` is deferred [rust_target_import_deferred]\n"
        ),
        Some((
            "rust_target_import_deferred".to_owned(),
            RefusalClass::NotYet
        ))
    );
    assert_eq!(
        named_capability_refusal(
            "error: : [never] target forbids dynamic eval [target_eval_forbidden]\n"
        ),
        Some(("target_eval_forbidden".to_owned(), RefusalClass::Never))
    );
    assert_eq!(
        named_capability_refusal(
            "error: : [unsupported] recursion is unsupported on basic [mir_basic_unsupported]\n"
        ),
        Some(("mir_basic_unsupported".to_owned(), RefusalClass::Never))
    );

    // Real plugin failures (`[build]`, `[hir_codec]`, source snippets) must NEVER be treated as refusals.
    assert_eq!(
        named_capability_refusal(
            "error: : [build] cannot locate the `faber` Rust runtime crate [runtime]\n"
        ),
        None
    );
    assert_eq!(
        named_capability_refusal(
            "error: : [hir_codec] malformed sexp snapshot: unknown node variant [hir]\n"
        ),
        None
    );
    assert_eq!(
        named_capability_refusal(
            "error: : [build] main.swift:1: error: : [not_yet] nested text inside build error\n"
        ),
        None
    );
    assert_eq!(
        named_capability_refusal("warning[W0010]: main.fab:1\n  | print \": [not_yet] literal\"\n"),
        None
    );

    // Structured MIR -> LIR lowering refusals and E1979 missing feature refusals classify as NotYet
    // with exact feature identifiers; LIR validation failures remain real failures.
    assert_eq!(
        named_capability_refusal("error: unsupported MIR feature `runtime-call-format` in main\n"),
        Some(("lir:runtime-call-format".to_owned(), RefusalClass::NotYet))
    );
    assert_eq!(
        named_capability_refusal(
            "error[E1979] target=isa tier=lir family=canonical version=1 missing=i128-arith-v1: plugin `isa` does not support required lir feature(s)\n"
        ),
        Some(("missing:i128-arith-v1".to_owned(), RefusalClass::NotYet))
    );
    assert_eq!(
        named_capability_refusal(
            "error: lowered LIR failed validation (1 error(s): undefined value)\n"
        ),
        None
    );
    assert_eq!(
        named_capability_refusal(
            "warning[W0010]: main.fab:1\n  | print \"unsupported MIR feature `fake` in main\"\n"
        ),
        None
    );

    // Structured external emit/build `--threads` refusals classify as NotYet.
    assert_eq!(
        named_capability_refusal(
            "error: : [not_yet] external emit target `python` cannot honor `--threads`; the plugin defines its own output [external_emit_threads_not_yet]\n"
        ),
        Some((
            "external_emit_threads_not_yet".to_owned(),
            RefusalClass::NotYet
        ))
    );
    assert_eq!(
        named_capability_refusal(
            "error: : [not_yet] external build target `python` cannot honor `--threads`; the plugin defines its own output [external_build_threads_not_yet]\n"
        ),
        Some((
            "external_build_threads_not_yet".to_owned(),
            RefusalClass::NotYet
        ))
    );
}

#[test]
fn implicit_library_accepts_no_entry_runtime_exit_on_external_targets() {
    let mut case = case(Outcome::Pass, None);
    case.implicit_library = true;
    case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    assert_eq!(
        super::judge_run_output(
            &case,
            &run_output(
                faber_cli::exit_status::SOFTWARE,
                "",
                &format!("error: {}\n", radix_mir::names::NO_ENTRY_FUNCTION),
            )
        ),
        ("pass", None)
    );
    case.implicit_library = false;
    assert_eq!(
        super::judge_run_output(
            &case,
            &run_output(
                faber_cli::exit_status::SOFTWARE,
                "",
                &format!("error: {}\n", radix_mir::names::NO_ENTRY_FUNCTION),
            )
        )
        .0,
        "fail"
    );
}

#[test]
fn emit_stderr_satisfies_stderr_contains_without_polluting_exact_golden() {
    let mut warning_only = case(Outcome::Pass, None);
    warning_only.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("sink\nprint\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["W0066".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_run_output_with_emit_stderr(
            &warning_only,
            &run_output(0, "sink\nprint\n", ""),
            b"warning[W0066]: main.fab:5: this statement has no effect; its value is discarded\n",
        ),
        ("pass", None)
    );
    assert_eq!(
        super::judge_run_output_with_emit_stderr(
            &warning_only,
            &run_output(0, "sink\nprint\n", ""),
            b"",
        ),
        ("fail", Some("stderr diagnostic mismatch".to_owned()))
    );

    let mut split = case(Outcome::Pass, None);
    split.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["W0064".to_owned(), "62 91\n".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_run_output_with_emit_stderr(
            &split,
            &run_output(0, "", "62 91\n"),
            b"warning[W0064]: main.fab:2: this I/O form is deprecated\n",
        ),
        ("pass", None)
    );
    assert_eq!(
        super::judge_run_output_with_emit_stderr(
            &split,
            &run_output(0, "", "wrong\n"),
            b"warning[W0064]: main.fab:2: this I/O form is deprecated\n",
        ),
        ("fail", Some("stderr diagnostic mismatch".to_owned()))
    );

    // Exact stderr goldens continue to match only the program's runtime stderr.
    let mut golden = case(Outcome::Pass, None);
    golden.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("answer 42\n")),
        stderr: Some(Fixture::text("careful\n")),
        stdout_contains: None,
        stderr_contains: vec!["W0064".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_run_output_with_emit_stderr(
            &golden,
            &run_output(0, "answer 42\n", "careful\n"),
            b"warning[W0064]: main.fab:2: this I/O form is deprecated\n",
        ),
        ("pass", None)
    );
    assert_eq!(
        super::judge_run_output_with_emit_stderr(
            &golden,
            &run_output(0, "answer 42\n", "other\n"),
            b"warning[W0064]: main.fab:2: this I/O form is deprecated\n",
        ),
        ("fail", Some("stderr mismatch".to_owned()))
    );

    // Fragments must match within a single stream rather than across the seam.
    let mut seam = case(Outcome::Pass, None);
    seam.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["warn-end\nrun-start".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_run_output_with_emit_stderr(
            &seam,
            &run_output(0, "", "run-start\n"),
            b"warn-end\n",
        ),
        ("fail", Some("stderr diagnostic mismatch".to_owned()))
    );
}

#[test]
fn format_api_emit_stderr_renders_warning_code_and_localized_help() {
    let dir = tempfile::tempdir().expect("tempdir");
    let input = dir.path().join("main.fab");
    fs::write(&input, "main {}\n").expect("write source");
    let mut warning_case = case(Outcome::Pass, None);
    warning_case.input = input;

    let diagnostic = radix::Diagnostic::from_id(
        radix::module::diagnostics::DiagnosticId::UnitStepUnboundedLoop,
        "unit-step loop warning",
    )
    .with_arg("counter", "j")
    .with_arg("suggestion", "for range i ‥ end let j");

    let rendered = String::from_utf8(super::format_api_emit_stderr(&warning_case, &[diagnostic]))
        .expect("utf-8 diagnostic stderr");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: format_api_emit_stderr is the diagnostic renderer under test.
    assert!(rendered.contains("W0072"), "missing code in {rendered:?}");
    assert!(
        rendered.contains("for range i ‥ end let j"),
        "missing localized suggestion in {rendered:?}"
    );
}

#[test]
fn package_build_phase_matches_compile_reject_expectation() {
    let mut reject_case = case(Outcome::Pass, None);
    reject_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["E1115".to_owned()],
        check_only: false,
    });
    let matched = super::judge_package_build_phase(
        &reject_case,
        &run_output(1, "", "error[E1115]: main.fab:14\n"),
    );
    assert_eq!(matched.0, "pass");
    assert_eq!(matched.2, None);
    assert!(
        matched.1.as_deref().is_some_and(|r| r
            .contains("compile-time rejection matched the case oracle")
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: judge_package_build_phase returns rendered reason text with code.
            && r.contains("E1115")),
        "{matched:?}"
    );

    let wrong_code = super::judge_package_build_phase(
        &reject_case,
        &run_output(1, "", "error[E0999]: main.fab:14\n"),
    );
    assert_eq!(
        wrong_code,
        (
            "fail",
            Some("build failed: error[E0999]: main.fab:14\n".to_owned()),
            None
        )
    );

    let normal = case(Outcome::Pass, None);
    let unexpected = super::judge_package_build_phase(
        &normal,
        &run_output(1, "", "error[E1115]: main.fab:14\n"),
    );
    assert_eq!(
        unexpected,
        (
            "fail",
            Some("build failed: error[E1115]: main.fab:14\n".to_owned()),
            None
        )
    );

    // Downstream recipe.build failures must not falsely satisfy a runtime trap oracle.
    let mut trap_case = case(Outcome::Pass, None);
    trap_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["integer overflow".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_phase(
            &trap_case,
            "build",
            &run_output(1, "", "error: integer overflow")
        ),
        (
            "fail",
            Some("build failed: error: integer overflow".to_owned()),
            None
        )
    );

    // Named capability refusals keep their refused classification.
    let refusal = "error[PKG001:target_not_in_this_build]: target `isa` is not compiled in";
    let mut refusal_expect = case(Outcome::Pass, None);
    refusal_expect.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["PKG001".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_package_build_phase(&refusal_expect, &run_output(1, "", refusal)),
        (
            "refused",
            Some(format!(
                "build failed: PKG001:target_not_in_this_build: {refusal}"
            )),
            Some(super::super::RefusalClass::Never)
        )
    );
}

#[test]
fn package_build_reject_tokens_take_precedence_over_expect_oracle() {
    let mut case = case(Outcome::Rejects, None);
    case.target.rejects = true;
    case.target.reject_tokens = vec!["E0498".to_owned()];
    case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["error".to_owned()],
        check_only: false,
    });
    assert_eq!(
        super::judge_package_build_phase(&case, &run_output(1, "", "error[E0999]: wrong")),
        (
            "fail",
            Some("reject diagnostic token(s) missing: E0498".to_owned()),
            None
        )
    );
}

#[test]
fn needs_device_only_skips_cpu_external_target_without_running_prepare_or_child() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut device_case = case(Outcome::Pass, None);
    device_case.needs_device_only = true;
    let recipe: crate::commands::corpus::SuiteTarget = toml::from_str(
        "mode = \"external\"\nemit = \"isa\"\nextension = \"o\"\nproduct = true\nrun = [\"{artifact}\"]\n",
    )
    .expect("isa recipe parses");
    let failed_prepare = Err("prepare failed".to_owned());
    let (row, build_ms) = super::run_case_row(
        &device_case,
        0,
        "isa",
        "external",
        &recipe,
        dir.path(),
        dir.path(),
        dir.path(),
        Some(&failed_prepare),
        None,
    );
    assert_eq!(row["status"], "not-applicable");
    assert_eq!(row["reason"], "no_expected = needs-device on cpu");
    assert_eq!(build_ms, 0.0);

    let mut excluded = case(Outcome::NotApplicable, None);
    excluded.needs_device_only = true;
    excluded.target.reason = Some("target excluded".to_owned());
    let (excluded_row, _) = super::run_case_row(
        &excluded,
        0,
        "isa",
        "external",
        &recipe,
        dir.path(),
        dir.path(),
        dir.path(),
        Some(&failed_prepare),
        None,
    );
    assert_eq!(excluded_row["status"], "not-applicable");
    assert_eq!(excluded_row["reason"], "target excluded");

    assert_eq!(
        super::not_applicable_reason_on_cpu(&case(Outcome::Pass, None)),
        None
    );
}
