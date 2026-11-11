use super::super::selected_cases_inherit_group_noop;
use super::{
    judge_run_output, judge_stale_build_pin, judge_unexecuted_pin, roundtrip_summary_status,
};
use crate::commands::corpus::fixture::Fixture;
use crate::commands::corpus::selection::{Selectors, select};
use crate::commands::corpus::{
    CASE_TIMEOUT_SECS, Case, Expected, Outcome, RawExpected, TargetExpectation,
    judge_reject_tokens, load_suite,
};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{ExitStatus, Output};
use std::time::Duration;

fn case(outcome: Outcome, phase: Option<&str>) -> Case {
    Case {
        id: "case".to_owned(),
        category: None,
        domain: None,
        inherits_suite_group_not_applicable: false,
        dir: PathBuf::new(),
        input: PathBuf::new(),
        args: Vec::new(),
        file_oracles: Vec::new(),
        stdin: None,
        expect: None,
        target: TargetExpectation {
            outcome,
            phase: phase.map(str::to_owned),
            failure_kind: None,
            observed_exit: None,
            args: None,
            device_mode: None,
            diagnostic_contains: Some("fragment".to_owned()),
            reason: None,
            expect: None,
            timeout_secs: None,
            known_fail_why: None,
            rejects: false,
            reject_tokens: Vec::new(),
        },
        timeout: Duration::from_secs(1),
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
fn roundtrip_all_not_applicable_product_cases_are_a_successful_noop() {
    assert_eq!(roundtrip_summary_status(3, 0, 0, 3, 0, true), "pass");
}

#[test]
fn roundtrip_group_noop_does_not_authorize_selected_individual_not_applicable_pins() {
    let suite = tempfile::tempdir().expect("suite directory");
    let cases = suite.path().join("cases");
    let inherited = cases.join("inherited");
    let overridden = cases.join("overridden");
    fs::create_dir_all(&inherited).expect("inherited case directory");
    fs::create_dir_all(&overridden).expect("overridden case directory");
    fs::write(
        suite.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\ngroup = \"product\"\n\
         [targets.roundtrip]\nmode = \"roundtrip\"\n\
         [expectations.product.roundtrip]\noutcome = \"not-applicable\"\nreason = \"product input\"\n",
    )
    .expect("suite manifest");
    fs::write(inherited.join("main.fab"), "main {}\n").expect("inherited source");
    fs::write(
        overridden.join("case.toml"),
        "version = 1\ngroup = \"other\"\ninput = \"main.fab\"\
         \n[targets.roundtrip]\noutcome = \"not-applicable\"\nreason = \"case pin\"\n",
    )
    .expect("overridden case manifest");
    fs::write(overridden.join("main.fab"), "main {}\n").expect("overridden source");

    let loaded = load_suite(suite.path(), "roundtrip")
        .unwrap_or_else(|error| panic!("suite loads: {}", error.message));
    assert!(
        loaded
            .cases
            .iter()
            .find(|case| case.id == "inherited/main.fab")
            .is_some_and(|case| case.inherits_suite_group_not_applicable)
    );
    assert!(
        loaded
            .cases
            .iter()
            .find(|case| case.id == "overridden")
            .is_some_and(|case| !case.inherits_suite_group_not_applicable)
    );
    let selected = select(
        loaded.cases,
        loaded.domains.as_ref(),
        &Selectors {
            cases: vec!["overridden".to_owned()],
            ..Selectors::default()
        },
    )
    .unwrap_or_else(|error| match error {
        super::super::selection::SelectionError::Usage(message)
        | super::super::selection::SelectionError::Empty(message) => {
            panic!("overridden case selection: {message}")
        }
    });
    assert_eq!(selected.len(), 1);
    assert!(matches!(selected[0].target.outcome, Outcome::NotApplicable));
    let authorized =
        selected_cases_inherit_group_noop(loaded.group_target_not_applicable, &selected);
    assert_eq!(
        roundtrip_summary_status(1, 0, 0, 1, 0, authorized),
        "no-applicable-cases",
        "the suite default group must not authorize a case that overrides it and supplies its own N/A pin"
    );
}

#[test]
fn roundtrip_empty_or_failing_selections_do_not_pass_as_noops() {
    assert_eq!(
        roundtrip_summary_status(1, 0, 0, 1, 0, false),
        "no-applicable-cases"
    );
    assert_eq!(
        roundtrip_summary_status(0, 0, 0, 0, 0, true),
        "no-applicable-cases"
    );
    assert_eq!(roundtrip_summary_status(2, 0, 0, 1, 1, true), "fail");
    assert_eq!(roundtrip_summary_status(2, 1, 0, 1, 0, true), "pass");
}

#[cfg(all(feature = "hir-go", feature = "hir-rust"))]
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
        ("rejected", None),
        "the external API judge honors the resolved header oracle"
    );
    assert_eq!(
        judge_reject_tokens(&rust.cases[0], &refusal),
        Some(("rejected", None)),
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
    let mut pinned = case(Outcome::KnownFail, Some("run"));
    pinned.target.failure_kind = Some("timeout".to_owned());
    pinned.target.diagnostic_contains = None;
    pinned.target.timeout_secs = Some(1);
    pinned.target.known_fail_why = Some("map updates are slow in the runtime".to_owned());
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
    assert_eq!(row["status"], "expected-fail");
    assert_eq!(row["reason"], "map updates are slow in the runtime");

    let (_, output) = run_command_with_error(
        &["/bin/sh".to_owned(), "-c".to_owned(), "exit 0".to_owned()],
        &paths,
        root,
        None,
        pinned.timeout,
    )
    .expect("the program completes within the pin's run bound");
    let (status, reason) = super::judge_phase(&pinned, "run", &output);
    assert_eq!(status, "fail");
    assert_eq!(
        reason.as_deref(),
        Some("unexpected pass; update target expectation")
    );

    let no_timeout = RecipeCommandError {
        reason: "timeout: test did not finish within 1s".to_owned(),
        timed_out: true,
    };
    let mut unpinned = case(Outcome::Pass, Some("run"));
    unpinned.target.diagnostic_contains = None;
    let mut failure = result(&unpinned, "test", "fail", "run", None, None, Instant::now());
    record_run_error(&unpinned, no_timeout, &mut failure);
    assert_eq!(failure["status"], "fail");
}

#[test]
fn known_exit_mismatch_pins_require_observed_exit_and_diagnostic() {
    let mut pinned = case(Outcome::KnownFail, Some("run"));
    pinned.target.failure_kind = Some("exit-mismatch".to_owned());
    pinned.target.observed_exit = Some(1);
    pinned.expect = Some(Expected {
        exit: 66,
        exit_nonzero: false,
        stdout: Some(Fixture::text("before\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Some("error: unhandled error".to_owned()),
        check_only: false,
    });

    assert_eq!(
        super::super::judge_known_run_kind(
            &pinned,
            &run_output(1, "before\n", "error: unhandled error\n")
        ),
        Some(("expected-fail", None))
    );

    let (status, reason) = super::super::judge_known_run_kind(
        &pinned,
        &run_output(2, "before\n", "error: unhandled error\n"),
    )
    .expect("exit-mismatch pin is judged");
    assert_eq!(status, "fail");
    assert!(
        reason
            .expect("reason")
            .contains("known observed exit changed")
    );

    let (status, reason) =
        super::super::judge_known_run_kind(&pinned, &run_output(1, "before\n", "different trap\n"))
            .expect("exit-mismatch pin is judged");
    assert_eq!(status, "fail");
    assert_eq!(reason.as_deref(), Some("stderr diagnostic mismatch"));
}

#[test]
fn sanitizer_stderr_never_holds_known_run_pin() {
    let mut pinned = case(Outcome::KnownFail, Some("run"));
    pinned.target.failure_kind = Some("exit-mismatch".to_owned());
    pinned.target.observed_exit = Some(1);
    pinned.expect = Some(Expected {
        exit: 66,
        exit_nonzero: false,
        stdout: Some(Fixture::text("before\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Some("error: unhandled error".to_owned()),
        check_only: false,
    });

    for marker in [
        "runtime error: signed integer overflow",
        "ERROR: AddressSanitizer: heap-use-after-free",
        "AddressSanitizer:DEADLYSIGNAL",
    ] {
        let stderr = format!("error: unhandled error\n{marker}\n");
        let (status, reason) =
            super::super::judge_known_run_kind(&pinned, &run_output(1, "before\n", &stderr))
                .expect("exit-mismatch pin is judged");
        assert_eq!(status, "fail", "{marker}");
        assert_eq!(reason.as_deref(), Some("sanitizer report on stderr"));
    }

    let mut diagnostic_pin = case(Outcome::KnownFail, Some("run"));
    diagnostic_pin.target.diagnostic_contains = Some("expected trap".to_owned());
    let (status, reason) = super::super::judge_known_run_kind(
        &diagnostic_pin,
        &run_output(1, "", "expected trap\nruntime error: UB\n"),
    )
    .expect("diagnostic run pin rejects sanitizer output too");
    assert_eq!(status, "fail");
    assert_eq!(reason.as_deref(), Some("sanitizer report on stderr"));
}

#[test]
fn known_fail_pinned_past_the_executed_phase_stays_a_known_fail() {
    let run_pin = case(Outcome::KnownFail, Some("run"));
    let (status, reason) = judge_unexecuted_pin(&run_pin, "build").expect("run pin is unexecuted");
    assert_eq!(status, "expected-fail");
    assert!(reason.contains("run phase") && reason.contains("build"));
    assert!(judge_unexecuted_pin(&run_pin, "emit").is_some());
    assert!(judge_unexecuted_pin(&run_pin, "run").is_none());
    assert!(judge_unexecuted_pin(&case(Outcome::KnownFail, Some("build")), "emit").is_some());
    assert!(judge_unexecuted_pin(&case(Outcome::KnownFail, Some("build")), "build").is_none());
    assert!(judge_unexecuted_pin(&case(Outcome::KnownFail, Some("emit")), "emit").is_none());
    assert!(judge_unexecuted_pin(&case(Outcome::Pass, Some("run")), "emit").is_none());
    assert!(judge_unexecuted_pin(&case(Outcome::KnownFail, None), "emit").is_none());
}

#[test]
fn stale_build_pin_reports_the_run_phase_outcome() {
    let pinned = case(Outcome::KnownFail, Some("build"));
    let (status, reason) = judge_stale_build_pin(&pinned, &exited(1, "boom"));
    assert_eq!(status, "fail");
    let reason = reason.expect("reason");
    assert!(reason.contains("build pin is stale") && reason.contains("run phase failed"));
    assert!(reason.contains("boom"));
    assert!(!reason.contains("unexpected pass"));

    let (status, reason) = judge_stale_build_pin(&pinned, &exited(0, ""));
    assert_eq!(status, "fail");
    assert_eq!(
        reason.as_deref(),
        Some("unexpected pass; update target expectation")
    );
}

#[test]
fn stale_emit_pin_requires_a_matching_run_oracle() {
    let mut pinned = case(Outcome::KnownFail, Some("emit"));
    let (_, reason) = super::judge_stale_emit_pin(&pinned, &run_output(0, "", ""));
    assert!(
        reason
            .expect("missing oracle fails")
            .contains("run phase failed")
    );
    pinned.expect = Some(Expected {
        exit: 7,
        exit_nonzero: false,
        stdout: Some(Fixture::text("right\n")),
        stderr: Some(Fixture::text("warning\n")),
        stdout_contains: Some("right".to_owned()),
        stderr_contains: Some("warning".to_owned()),
        check_only: false,
    });
    for output in [
        run_output(0, "right\n", "warning\n"),
        run_output(7, "wrong\n", "warning\n"),
        run_output(7, "right\n", "different\n"),
    ] {
        let (status, reason) = super::judge_stale_emit_pin(&pinned, &output);
        assert_eq!(status, "fail");
        let reason = reason.expect("mismatch has a reason");
        assert!(reason.contains("emit pin is stale") && reason.contains("run phase failed"));
        assert!(!reason.starts_with("unexpected pass"));
    }
    assert_eq!(
        super::judge_stale_emit_pin(&pinned, &run_output(7, "right\r\n\n", "warning\n")),
        (
            "fail",
            Some("unexpected pass; update target expectation".to_owned())
        )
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
        stderr_contains: None,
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
        stderr_contains: Some("decimal conversion out of range".to_owned()),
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
}

#[test]
fn setup_timeout_is_not_consumed_by_a_one_second_run_bound() {
    let short = case(Outcome::Pass, None);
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
        ("wasm", Target::MirWasm),
        ("llvm", Target::MirLlvm),
        ("clif", Target::MirClif),
        ("sexp", Target::MirSexp),
        ("c", Target::HirC),
    ] {
        assert_eq!(super::external_target(name), Some(expected), "{name}");
    }
    assert_eq!(super::external_target("oracle"), None);
}

#[test]
fn api_emit_failure_judges_a_rejects_row_on_diagnostic_identity() {
    let message = "unknown library module `norma:nonexistent`";
    let diagnostic = radix::Diagnostic::error(message)
        .with_code("PKG001")
        .with_arg("issue", "unknown_library_module");
    assert_eq!(diagnostic.code, Some("PKG001"));
    assert_eq!(diagnostic.issue(), Some("unknown_library_module"));
    let summary = super::emit_diagnostic_summary(&diagnostic);
    let lookup_key = diagnostic.lookup_key().expect("diagnostic lookup key");
    assert_eq!(lookup_key, "PKG001:unknown_library_module");
    let expected_summary = format!("{lookup_key}: {message}");
    assert_eq!(summary, expected_summary);

    // `load_case` rewrites Rejects to KnownFail and sets the flag.
    let mut rejects = case(Outcome::KnownFail, Some("emit"));
    rejects.target.rejects = true;
    rejects.target.diagnostic_contains = Some("PKG001:unknown_library_module".to_owned());
    let (status, reason) = super::judge_api_emit_failure(&rejects, &summary);
    assert_eq!(status, "expected-fail");
    assert_eq!(reason, None);
    assert_eq!(rejects.relabel_expected_fail(status), "rejected");

    let mut unpinned = case(Outcome::KnownFail, Some("emit"));
    unpinned.target.rejects = true;
    unpinned.target.diagnostic_contains = Some("some_other_issue".to_owned());
    assert_eq!(super::judge_api_emit_failure(&unpinned, &summary).0, "fail");

    let uncoded = radix::Diagnostic::error("plain message");
    assert_eq!(super::emit_diagnostic_summary(&uncoded), "plain message");
}

#[test]
fn emitted_reason_starts_with_later_codegen_error_after_warning() {
    let warning = radix::Diagnostic::error("advisory")
        .with_code("WARN013")
        .with_arg("issue", "unnecessary_varia")
        .with_severity(radix::module::diagnostics::Severity::Warning);
    let refusal = radix::Diagnostic::error("target refusal")
        .with_code("CODEGEN001")
        .with_arg("issue", "mir_wasm_unsupported");

    let reason = super::emit_diagnostic_summaries(&[warning, refusal]);

    assert_eq!(
        reason,
        "CODEGEN001:mir_wasm_unsupported: target refusal | WARN013:unnecessary_varia: advisory"
    );
}

#[test]
fn emit_diagnostic_summary_reports_code_and_issue() {
    let message = "unknown library module `norma:nonexistent`";
    let coded = radix::Diagnostic::error(message)
        .with_code("PKG001")
        .with_arg("issue", "unknown_library_module");
    assert_eq!(coded.code, Some("PKG001"));
    assert_eq!(coded.issue(), Some("unknown_library_module"));
    let summary = super::emit_diagnostic_summary(&coded);
    let lookup_key = coded.lookup_key().expect("diagnostic lookup key");
    assert_eq!(lookup_key, "PKG001:unknown_library_module");
    let expected_summary = format!("{lookup_key}: {message}");
    assert_eq!(summary, expected_summary);

    let code_only = radix::Diagnostic::error("message").with_code("TYP001");
    assert_eq!(
        super::emit_diagnostic_summary(&code_only),
        "TYP001: message"
    );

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

/// The `llvm` lane builds through the product command: a `product = true`
/// recipe parses, and carries the product build as its one emit-and-link step
/// (no `prepare`, no hand-written `build`).
#[test]
fn product_recipe_parses_and_names_the_product_target() {
    let recipe: crate::commands::corpus::SuiteTarget = toml::from_str(
        "emit = \"llvm-host\"\nextension = \"ll\"\nproduct = true\nrun = [\"{artifact}\"]\n",
    )
    .expect("product recipe parses");
    assert!(recipe.product);
    assert_eq!(recipe.emit.as_deref(), Some("llvm-host"));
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
        std::fs::write(&input, "fn library() → int { return 1 }\n").expect("write input");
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
            stderr_contains: None,
            check_only: true,
        });
        test_case.target.rejects = rejects;
        test_case.target.expect = Some(RawExpected {
            check_only: Some(true),
            ..RawExpected::default()
        });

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
        stderr_contains: None,
        check_only: true,
    });
    let c = r#"int main(void) {
    faber_trap_class("no entry function in MIR program", 70);
}
"#;
    assert_eq!(
        super::c_check_only_library_entry(&test_case, &fake_faber, c),
        "int main(void) {\n    return 0;\n}\n"
    );

    test_case.expect.as_mut().expect("expectation").check_only = false;
    assert_eq!(
        super::c_check_only_library_entry(&test_case, &fake_faber, c),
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
fn stale_emit_pin_runs_remaining_phases_on_child_and_product_routes() {
    use std::os::unix::fs::PermissionsExt;

    for (route, mode, rejects) in [
        ("child", "external", false),
        ("source", "external", false),
        ("linked", "external", false),
        ("child", "emit", false),
        ("child", "external", true),
    ] {
        for (emit_ok, build_ok, run, phase, reason) in [
            (true, true, "printf 'right\\n'", "run", "unexpected pass"),
            (
                true,
                true,
                "printf 'wrong\\n'",
                "run",
                "stdout diagnostic mismatch",
            ),
            (true, true, "exit 3", "run", "exit mismatch"),
            (
                true,
                false,
                "printf 'right\\n'",
                "build",
                "build phase failed",
            ),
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
            let mut pinned = case(Outcome::KnownFail, Some("emit"));
            pinned.target.rejects = rejects;
            pinned.dir = dir.path().to_path_buf();
            pinned.input = dir.path().join("input.fab");
            pinned.expect = Some(Expected {
                exit: 0,
                exit_nonzero: false,
                stdout: None,
                stderr: None,
                stdout_contains: Some("right".to_owned()),
                stderr_contains: None,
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
            );
            if emit_ok && (mode == "emit" || rejects) {
                assert_eq!(row["phase"], "emit", "{row}");
                assert_eq!(row["status"], "fail", "{row}");
                assert_eq!(row["reason"], "unexpected pass; update target expectation");
                assert!(
                    row.get("build_command").is_none(),
                    "build must not start: {row}"
                );
                continue;
            }
            assert_eq!(row["phase"], phase, "{row}");
            if !emit_ok {
                assert_eq!(row["status"], "expected-fail", "{row}");
                assert!(row["reason"].is_null(), "{row}");
            } else {
                assert_eq!(row["status"], "fail", "{row}");
                let actual_reason = row["reason"].as_str().expect("failure reason");
                assert!(actual_reason.contains(reason), "{row}");
                assert_eq!(
                    actual_reason.starts_with("unexpected pass"),
                    reason == "unexpected pass"
                );
                if phase == "build" {
                    assert!(actual_reason.contains("broken"), "{row}");
                    assert!(row["command"].is_null(), "run must not start: {row}");
                } else {
                    assert!(row["command"]["argv"].is_array(), "run must start: {row}");
                }
            }
        }
    }
}

#[cfg(feature = "hir-go")]
#[test]
fn stale_emit_pin_runs_after_api_emission() {
    let dir = tempfile::tempdir().expect("temporary API target");
    let mut pinned = case(Outcome::KnownFail, Some("emit"));
    pinned.dir = dir.path().to_path_buf();
    pinned.input = dir.path().join("input.fab");
    std::fs::write(&pinned.input, "main { print 1 }").expect("write source fixture");
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: Some("right".to_owned()),
        stderr_contains: None,
        check_only: false,
    });
    // Only emission uses the compiler here; the recipe isolates control flow from Go tools.
    let mut recipe = external_recipe();
    recipe.run = vec!["printf".to_owned(), "right".to_owned()];
    let mut build_ms = 0.0;
    let row = super::run_case(
        &pinned,
        0,
        "go",
        "external",
        &recipe,
        &dir.path().join("unused-faber"),
        dir.path(),
        &dir.path().join("workspace"),
        std::time::Instant::now(),
        &mut build_ms,
    );
    assert_eq!(row["phase"], "run", "{row}");
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["reason"], "unexpected pass; update target expectation");
    assert_eq!(row["emit_command"]["api_target"], "go");
    assert!(row["command"]["argv"].is_array(), "{row}");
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
        stderr_contains: None,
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
    );
    assert_eq!(row["status"], "pass");
    assert_eq!(
        std::fs::read(workspace.join("case_0000/main.src")).expect("read staged source"),
        b"emit"
    );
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
        built.target.diagnostic_contains = None;
        built.dir = dir.path().to_path_buf();
        built.input = dir.path().join("input.fab");
        built.expect = Some(Expected {
            exit: 0,
            exit_nonzero: false,
            stdout: None,
            stderr: None,
            stdout_contains: Some("right".to_owned()),
            stderr_contains: None,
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
        );
        assert_eq!(row["status"], "pass", "{row}");
        let args = std::fs::read_to_string(&recorded).expect("read recorded build args");
        let args: Vec<&str> = args.lines().collect();
        assert_eq!(args[..3], ["build", "-t", "sample"], "{args:?}");
        assert_eq!(args.contains(&"--release"), release, "{args:?}");
    }
}
