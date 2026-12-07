use super::judge_run_output;
use crate::commands::corpus::fixture::Fixture;
#[cfg(all(feature = "hir-go", feature = "hir-rust"))]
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
        ("wasm", Target::MirWasm),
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
    let c = r#"int main(void) {
    faber_trap_class("no entry function in MIR program", 70);
}
"#;
    assert_eq!(
        super::c_check_only_library_entry(&test_case, &fake_faber, c, None),
        "int main(void) {\n    return 0;\n}\n"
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

#[cfg(feature = "hir-go")]
#[test]
fn successful_api_emission_proceeds_to_the_runtime_oracle() {
    let dir = tempfile::tempdir().expect("temporary API target");
    let mut pinned = case(Outcome::Rejects, Some("emit"));
    pinned.dir = dir.path().to_path_buf();
    pinned.input = dir.path().join("input.fab");
    std::fs::write(&pinned.input, "main { print 1 }").expect("write source fixture");
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: Some("right".to_owned()),
        stderr_contains: Vec::new(),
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
        None,
    );
    assert_eq!(row["phase"], "run", "{row}");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["emit_command"]["api_target"], "go");
    assert!(row["command"]["argv"].is_array(), "{row}");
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

#[cfg(feature = "hir-go")]
#[test]
fn emit_worker_flag_bakes_a_fixed_host_worker_count_into_go() {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("workers.fab");
    std::fs::write(&input, "main { print 1 }").expect("write source");

    let with_count = radix::services::compile_cli_input_with_host_workers(
        &[input.display().to_string()],
        false,
        radix::module::Target::HirGo,
        None,
        radix::module::codegen::OutputMode::Application,
        None,
        None,
        radix::module::driver::HostWorkerCount::Fixed(std::num::NonZeroU32::new(3).expect("3")),
    );
    assert!(
        with_count.success(),
        "the fixed-count emit compiles: {:?}",
        with_count.diagnostics
    );
    let code = radix::services::output_code(with_count.output.expect("go emit"));
    assert!(
        code.contains("var faberGeneratedWorkerCount = 3"),
        "the fixed count must bake into the emitted Go program:\n{code}"
    );
    assert!(
        !code.contains("runtime.NumCPU()"),
        "a fixed count must not keep the runtime policy:\n{code}"
    );

    // Without the flag the emitted program keeps its existing worker policy:
    // no worker-count line is appended at all.
    let without_flag = radix::services::compile_cli_input_with_locale_pack(
        &[input.display().to_string()],
        false,
        radix::module::Target::HirGo,
        None,
        radix::module::codegen::OutputMode::Application,
        None,
        None,
    );
    assert!(
        without_flag.success(),
        "the plain emit compiles: {:?}",
        without_flag.diagnostics
    );
    let code = radix::services::output_code(without_flag.output.expect("go emit"));
    assert!(
        !code.contains("faberGeneratedWorkerCount"),
        "the no-flag emit must keep the existing worker policy:\n{code}"
    );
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
        "@ public\nconst int BASE = 5\n\n@ public\nfn septem() → int {\n    return 7\n}\n",
    )
    .expect("write numeri.fab");
    fs::write(
        &entry,
        "import from \"./numeri\"\n\nconst int A = comptime {\n    return numeri.BASE + 1\n}\n\nconst int B = comptime {\n    return numeri.septem()\n}\n\nmain {\n    print A\n    print B\n}\n",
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

#[cfg(feature = "hir-c")]
#[test]
fn c_in_process_emit_resolves_norma_with_embedded_fallback() {
    crate::commands::configure_embedded_library_fallback_if_needed(true);
    assert!(
        radix::program::norma_fallback_library_home_setting().is_some(),
        "corpus embedded fallback must install the Norma fallback home"
    );

    let dir = tempfile::tempdir().expect("temp dir");
    let empty_home = dir.path().join("empty-home");
    fs::create_dir_all(&empty_home).expect("create empty library home");
    let input = dir.path().join("norma_json.fab");
    fs::write(
        &input,
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"norma:json\"\n\nmain {\n    let string wire ← json.stringify({ \"ok\": true })\n    print wire\n}\n",
    )
    .expect("write source");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input;

    let base = super::corpus_locale_base_with_home(Some(&empty_home));
    assert_eq!(
        base.library_home.as_deref(),
        Some(empty_home.as_path()),
        "corpus_locale_base_with_home must forward explicit library_home"
    );

    use radix::module::diagnostics::{DiagnosticArg, DiagnosticId, DiagnosticPhase};

    let result = super::compile_api_emit(&test_case, radix::module::Target::HirC, &base);
    assert_eq!(
        result
            .diagnostics
            .iter()
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![
            Some(DiagnosticId::IoFormDeprecated),
            Some(DiagnosticId::CodegenUnsupportedNotYet),
        ],
        "norma:json import must resolve cleanly and hit only the C codegen refusal, got {:?}",
        result.diagnostics
    );
    assert_eq!(
        result.diagnostics[1].phase,
        DiagnosticPhase::Codegen,
        "expected C codegen refusal phase, got {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics[1]
            .args
            .contains(&DiagnosticArg::new("target", "c")),
        "expected C codegen refusal after resolving norma:json, got {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-c")]
#[test]
fn c_in_process_emit_resolves_module_from_forwarded_library_home() {
    use radix::module::diagnostics::{DiagnosticArg, DiagnosticId, DiagnosticPhase};

    let dir = tempfile::tempdir().expect("temp dir");
    let custom_home = dir.path().join("custom-home");
    let custom_src = custom_home.join("customlib").join("src");
    fs::create_dir_all(&custom_src).expect("create custom provider src");
    fs::write(
        custom_src.join("answer.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn answer() → int {\n    return 42\n}\n",
    )
    .expect("write custom library module");

    let input = dir.path().join("custom_import.fab");
    fs::write(
        &input,
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"customlib:answer\"\n\nmain {\n    print answer.answer()\n}\n",
    )
    .expect("write source");

    let mut test_case = case(Outcome::Pass, None);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input;

    let without_home = super::compile_api_emit(
        &test_case,
        radix::module::Target::HirC,
        &super::corpus_locale_base_with_home(None),
    );
    assert!(
        without_home
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownLibraryModule)),
        "customlib:answer must fail with UnknownLibraryModule when library_home is absent: {:?}",
        without_home.diagnostics
    );

    let with_home = super::compile_api_emit(
        &test_case,
        radix::module::Target::HirC,
        &super::corpus_locale_base_with_home(Some(&custom_home)),
    );
    assert_eq!(
        with_home
            .diagnostics
            .iter()
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![
            Some(DiagnosticId::IoFormDeprecated),
            Some(DiagnosticId::CodegenUnsupportedNotYet),
        ],
        "customlib:answer must resolve through forwarded library_home and hit only the C codegen refusal, got {:?}",
        with_home.diagnostics
    );
    assert_eq!(
        with_home.diagnostics[1].phase,
        DiagnosticPhase::Codegen,
        "expected C codegen refusal phase, got {:?}",
        with_home.diagnostics
    );
    assert!(
        with_home.diagnostics[1]
            .args
            .contains(&DiagnosticArg::new("target", "c")),
        "expected C codegen refusal after resolving customlib:answer, got {:?}",
        with_home.diagnostics
    );
}

#[cfg(feature = "hir-c")]
#[test]
fn c_run_case_forwards_library_home_to_the_emit_session() {
    let dir = tempfile::tempdir().expect("temp dir");
    let custom_home = dir.path().join("custom-home");
    let custom_src = custom_home.join("customlib").join("src");
    fs::create_dir_all(&custom_src).expect("create custom provider src");
    fs::write(
        custom_src.join("answer.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn answer() → int {\n    return 42\n}\n",
    )
    .expect("write custom library module");

    let input = dir.path().join("custom_import.fab");
    fs::write(
        &input,
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"customlib:answer\"\n\nmain {\n    print answer.answer()\n}\n",
    )
    .expect("write source");

    let mut test_case = case(Outcome::Pass, None);
    test_case.id = "custom-import".to_owned();
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input;

    let recipe: crate::commands::corpus::SuiteTarget =
        toml::from_str("emit = \"c\"\nextension = \"c\"\n").expect("c emit recipe");
    let workspace = dir.path().join("workspace");
    let faber = dir.path().join("faber");
    let run = |home: Option<&std::path::Path>| {
        let mut build_ms = 0.0;
        super::run_case(
            &test_case,
            0,
            "c",
            "emit",
            &recipe,
            &faber,
            dir.path(),
            &workspace,
            std::time::Instant::now(),
            &mut build_ms,
            home,
        )
    };

    use radix::module::diagnostics::DiagnosticId;

    let refused = run(Some(&custom_home));
    assert_eq!(refused["status"], "refused", "{refused}");
    assert_eq!(refused["refusal"], "not-yet", "{refused}");
    assert_eq!(refused["phase"], "emit", "{refused}");
    let refused_reason = refused["reason"].as_str().unwrap_or("");
    let codegen_not_yet = DiagnosticId::CodegenUnsupportedNotYet.code();
    assert!(
        refused_reason.starts_with(codegen_not_yet),
        "forwarded library home must resolve customlib:answer before C codegen refuses with {codegen_not_yet}: {refused}"
    );
    let unknown_module = DiagnosticId::UnknownLibraryModule.code();
    let package_failed = DiagnosticId::PackageBuildFailed.code();
    assert!(
        !refused_reason.contains(unknown_module) && !refused_reason.contains(package_failed),
        "forwarded library home must not leave the import unresolved: {refused}"
    );

    let absent = run(None);
    assert_eq!(absent["status"], "fail", "{absent}");
    assert_eq!(absent["phase"], "emit", "{absent}");
    let absent_reason = absent["reason"].as_str().unwrap_or("");
    assert!(
        absent_reason.starts_with(unknown_module),
        "an absent library home must still refuse customlib:answer with {unknown_module}: {absent}"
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

#[cfg(feature = "hir-go")]
#[test]
fn go_corpus_retries_imported_comptime_with_package_analysis() {
    let mut test_case = case(Outcome::Pass, None);
    test_case.input = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/praefixum/cross-module.fab");
    let base = super::corpus_locale_base();
    let single = radix::services::compile_cli_input_with_locale_pack(
        &[test_case.input.display().to_string()],
        false,
        radix::module::Target::HirGo,
        None,
        radix::module::codegen::OutputMode::Application,
        None,
        Some(&base),
    );
    assert!(single.output.is_none());
    assert!(
        single.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id()
                == Some(radix::module::diagnostics::DiagnosticId::ComptimeImportUnavailable)
        }),
        "{:?}",
        single.diagnostics
    );
    crate::commands::emit::reset_package_analysis_entries();
    let workers = radix::module::driver::HostWorkerCount::Fixed(
        std::num::NonZeroU32::new(3).expect("workers"),
    );
    let results = [
        super::compile_api_emit(&test_case, radix::module::Target::HirGo, &base),
        super::compile_api_emit_with_host_workers(
            &test_case,
            radix::module::Target::HirGo,
            &base,
            workers,
        ),
    ];
    assert_eq!(crate::commands::emit::package_analysis_entries(), 2);
    for (index, result) in results.into_iter().enumerate() {
        assert!(result.success(), "{:?}", result.diagnostics);
        let code = radix::services::output_code(result.output.expect("Go output"));
        let dir = tempfile::tempdir().expect("Go workspace");
        let runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../runtime/go")
            .canonicalize()
            .expect("runtime");
        fs::write(dir.path().join("main.go"), &code).expect("Go source");
        fs::write(dir.path().join("go.mod"), format!(
            "module corpusretry\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        )).expect("go.mod");
        let output = std::process::Command::new("go")
            .args(["run", "."])
            .current_dir(dir.path())
            .output()
            .expect("go run");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"6\n7\n");
        if index == 1 {
            assert!(code.contains("var faberGeneratedWorkerCount = 3"), "{code}");
        }
    }
}
