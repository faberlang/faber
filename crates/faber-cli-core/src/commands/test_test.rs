//! Companion tests for `faber test` (the JIT case runner).
//!
//! WHY: the hygiene ratchet bans inline `#[cfg(test)] mod tests` in production
//! sources; tests live in dedicated `*_test.rs` files.

#![cfg(feature = "run")]

use radix::module::driver::{Config, Session};
use std::fs;
use std::path::PathBuf;

fn scratch_dir() -> PathBuf {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-runner-faber");
    let _ = fs::create_dir_all(&base);
    base
}

#[test]
fn runner_runner_passes_simple_latin_assertion_fixture() {
    let dir = scratch_dir();
    let path = dir.join("pass.fab");
    fs::write(
        &path,
        r#"
proba "pass case" {
    adfirma 1 ≡ 1
}
"#,
    )
    .expect("write");
    let session = Session::new(Config::default().with_latin_locale());
    let source = fs::read_to_string(&path).expect("read");
    let (report, _metadata) = super::run_source_with_options(
        &session,
        &path.to_string_lossy(),
        &source,
        &super::TestRunOptions::default(),
        false,
        false,
    )
    .expect("run");
    assert!(report.success(), "{report:?}");
    assert_eq!(report.passed(), 1);
}

#[test]
fn runner_runner_fails_named_case() {
    let dir = scratch_dir();
    let path = dir.join("fail.fab");
    fs::write(
        &path,
        r#"
proba "the broken one" {
    adfirma 1 ≡ 2
}
"#,
    )
    .expect("write");
    let session = Session::new(Config::default().with_latin_locale());
    let source = fs::read_to_string(&path).expect("read");
    let (report, _metadata) = super::run_source_with_options(
        &session,
        &path.to_string_lossy(),
        &source,
        &super::TestRunOptions::default(),
        false,
        false,
    )
    .expect("run");
    assert!(!report.success());
    assert_eq!(report.results[0].name, "the broken one");
}

#[test]
fn cmd_test_source_has_no_cargo_or_rust_executor() {
    // Guard: reintroducing Cargo / Target::HirRust as the test executor must fail CI.
    // Inspect only production code (exclude any test module, which names banned APIs).
    let host_source = include_str!("test.rs")
        .split("\n#[cfg(test)]\n#[path")
        .next()
        .expect("host production source");
    let device_source = include_str!("../../../faber-device-cli/src/test_cmd.rs")
        .split("\n#[cfg(test)]\n#[path")
        .next()
        .expect("device production source");
    let command_source = include_str!("../test_command.rs");
    for (label, source) in [
        ("commands/test.rs", host_source),
        ("device_cli/test_cmd.rs", device_source),
        ("test_command.rs", command_source),
    ] {
        assert!(
            !source.contains("invoke_cargo_test"),
            "{label} must not call invoke_cargo_test"
        );
        assert!(
            !source.contains("Target::HirRust"),
            "{label} must not select Target::HirRust for execution"
        );
        assert!(
            !source.contains("emit_generated_crate"),
            "{label} must not emit a generated test crate"
        );
    }
    assert!(
        command_source.contains("backend.run_package_test_unit"),
        "test_command.rs must delegate package test units through TestBackend::run_package_test_unit"
    );
    assert!(
        host_source.contains("run_shared_package_test_unit")
            && host_source.contains("run_test_case"),
        "commands/test.rs must delegate case execution to test_execution and the JIT case runner"
    );
    assert!(
        device_source.contains("run_shared_package_test_unit")
            && device_source.contains("run_test_case"),
        "device_cli/test_cmd.rs must delegate case execution to test_execution and the JIT case runner"
    );
    let execution_source = include_str!("../test_execution.rs");
    assert!(
        execution_source.contains("run_proba_cases"),
        "test_execution must run each case through proba"
    );
}

#[test]
fn package_analysis_failures_render_file_line_and_message() {
    use radix::module::diagnostics::{Diagnostic, DiagnosticId, Span};

    let error = Diagnostic::error("unknown identifier")
        .with_id(DiagnosticId::UnknownIdentifier)
        .with_file("src/gradus.fab")
        .with_span(Span::new(42, 50))
        .with_source_line("    nomen missing");
    let check_line = radix::module::diagnostics::render_plain(&error);
    let rendered = super::render_package_analysis_diagnostics(
        std::slice::from_ref(&error),
        radix::services::DiagnosticMode::Normal,
        None,
    );

    assert_eq!(rendered, check_line);
    assert!(
        rendered.contains("src/gradus.fab"),
        "analysis errors must name the file the way faber check does:\n{rendered}"
    );
    assert!(
        rendered.contains("42"),
        "analysis errors must carry the source span:\n{rendered}"
    );
    assert!(
        rendered.contains("nomen missing"),
        "analysis errors must quote the source line:\n{rendered}"
    );
}

#[test]
fn package_analysis_repeated_warning_codes_collapse_to_a_count() {
    use radix::module::diagnostics::{Diagnostic, DiagnosticId, Span};

    let error = Diagnostic::error("undefined name")
        .with_id(DiagnosticId::UndefinedName)
        .with_file("src/lib.fab")
        .with_span(Span::new(12, 20))
        .with_source_line("    nomen x");
    let unique = Diagnostic::warning("one-off locale hint")
        .with_id(DiagnosticId::LibraryLocalePackLoadFailed)
        .with_file("src/unique.fab")
        .with_span(Span::new(1, 4));
    let diagnostics = vec![
        Diagnostic::warning("spelling")
            .with_id(DiagnosticId::LocaleKeywordSuggestion)
            .with_file("src/a.fab"),
        Diagnostic::warning("spelling")
            .with_id(DiagnosticId::LocaleKeywordSuggestion)
            .with_file("src/b.fab"),
        Diagnostic::warning("spelling")
            .with_id(DiagnosticId::LocaleKeywordSuggestion)
            .with_file("src/c.fab"),
        unique.clone(),
        error.clone(),
    ];
    let rendered = super::render_package_analysis_diagnostics(
        &diagnostics,
        radix::services::DiagnosticMode::Normal,
        None,
    );

    assert!(
        rendered.contains(&radix::module::diagnostics::render_plain(&error)),
        "errors must keep the faber-check plain renderer:\n{rendered}"
    );
    assert!(
        rendered.contains(&radix::module::diagnostics::render_plain(&unique)),
        "a unique warning still renders in full:\n{rendered}"
    );
    assert!(
        rendered.contains("3 occurrences"),
        "repeated warning codes collapse to a counted summary:\n{rendered}"
    );
    assert_eq!(
        rendered
            .matches(DiagnosticId::LocaleKeywordSuggestion.code())
            .count(),
        1,
        "do not dump every raw W0001 line:\n{rendered}"
    );
    assert!(
        !rendered.contains("src/a.fab") && !rendered.contains("src/b.fab"),
        "collapsed warnings must not keep per-file lines:\n{rendered}"
    );
}

#[test]
fn cmd_test_routes_through_package_discovery() {
    let source = include_str!("../test_command.rs");
    assert!(
        source.contains("test_input_route"),
        "cmd_test must select the package vs single-file route via discovery"
    );
    assert!(
        source.contains("MANIFEST_LESS_TEST_MESSAGE"),
        "cmd_test must emit the guiding no-faber.toml diagnostic"
    );
    assert!(
        source.contains("no_package"),
        "cmd_test must honor --no-package as the bare-file escape"
    );
}

#[test]
fn empty_run_is_nonzero_without_allow_no_tests() {
    assert_eq!(super::empty_run_exit_code(false), 1);
    assert_eq!(super::empty_run_exit_code(true), 0);
}

#[test]
fn empty_run_messages_name_the_filter_vs_discovery_case() {
    assert_eq!(
        super::empty_run_detail(true, None, None),
        "--include matched no *.proba sources"
    );
    assert_eq!(
        super::empty_run_detail(false, None, None),
        "no test cases discovered\n  hint: write test \"name\" { assert ... }\n  hint: test files are discovered in src/*.proba"
    );
    let pack = radix::module::locale::LocalePack::from_toml_path(
        radix::module::locale::workspace_locale_pack_path("la"),
    )
    .expect("Latin pack");
    assert!(
        super::empty_run_detail(false, Some(&pack), Some(&pack))
            .contains("nullae probationes proba inventae sunt\n  consilium: scribe proba \"nomen\" { adfirma ... }")
    );
}

#[test]
fn unmatched_include_is_error_when_only_inline_fab_units_are_present() {
    let units = [PathBuf::from("src/main.fab")];
    assert!(super::unmatched_include_filter(
        &["zzz-no-such-file".to_owned()],
        &units
    ));
}

#[test]
fn include_that_loaded_a_test_file_unit_is_not_unmatched() {
    let units = [
        PathBuf::from("src/main.fab"),
        PathBuf::from("src/math.proba"),
    ];
    assert!(!super::unmatched_include_filter(
        &["math".to_owned()],
        &units
    ));
}

#[test]
fn empty_include_is_never_an_unmatched_include() {
    let units = [PathBuf::from("src/main.fab")];
    assert!(!super::unmatched_include_filter(&[], &units));
}

#[test]
fn cli_parses_allow_no_tests() {
    use clap::Parser;
    let cli = crate::cli::Cli::try_parse_from(["faber", "test", ".", "--allow-no-tests"])
        .expect("parse --allow-no-tests");
    let Some(crate::cli::Command::Test(args)) = cli.command else {
        panic!("expected test subcommand");
    };
    assert!(args.allow_no_tests);
}

#[test]
fn cli_parses_focused_flag() {
    use clap::Parser;
    let cli = crate::cli::Cli::try_parse_from(["faber", "test", ".", "--focused"])
        .expect("parse --focused");
    let Some(crate::cli::Command::Test(args)) = cli.command else {
        panic!("expected test subcommand");
    };
    assert!(args.focused);
}

#[test]
fn package_single_test_focus_applies_to_every_test_unit() {
    let root = scratch_dir().join("u8-package-wide-solum");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("src")).expect("fixture src");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "u8_package_wide_solum"
version = "0.1.0"
edition = "balbus"

[library]
provider = "u8_package_wide_solum"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("fixture manifest");
    fs::write(
        root.join("src/a.proba"),
        "test \"focused\" only {\n    assert 1 ≡ 1\n}\n",
    )
    .expect("focused unit");
    fs::write(
        root.join("src/b.proba"),
        "test \"plain\" {\n    assert 1 ≡ 2\n}\n",
    )
    .expect("plain unit");

    let (report, unmatched_include, _metadata) = super::run_package_with_options(
        &Config::default(),
        &root,
        &super::TestRunOptions::default(),
        None,
        false,
        false,
    )
    .expect("package analysis succeeds");

    assert!(!unmatched_include);
    assert_eq!(
        report.results.len(),
        1,
        "only focused case should run: {report:?}"
    );
    assert_eq!(report.passed(), 1, "focused case should pass: {report:?}");
    assert_eq!(report.failed(), 0, "plain unit must not run: {report:?}");
    assert_eq!(report.blocked(), 0, "plain unit must not link: {report:?}");
    assert_eq!(report.results[0].name, "focused");
}

#[test]
fn package_analysis_failure_returns_err_instead_of_exiting() {
    let root = scratch_dir().join("sb442-analysis-failure");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("src")).expect("fixture src");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "sb442_analysis_failure"
version = "0.1.0"
edition = "balbus"

[library]
provider = "sb442_analysis_failure"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("fixture manifest");
    fs::write(
        root.join("src/broken.proba"),
        "test \"broken\" {\n    assert undefined_name ≡ 1\n}\n",
    )
    .expect("analysis-failing unit");

    let result = super::run_package_with_options(
        &Config::default(),
        &root,
        &super::TestRunOptions::default(),
        None,
        false,
        false,
    );

    let message = result.expect_err("analysis failure must be an Err, not a process exit");
    assert!(
        message.rendered.ends_with("error: package analysis failed"),
        "summary line closes the message: {message}"
    );
}

#[test]
fn package_test_degrades_per_unit_when_one_unit_cannot_lower() {
    let root = scratch_dir().join("e10-two-unit");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("src")).expect("fixture src");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "e10_two_unit"
version = "0.1.0"
edition = "balbus"

[library]
provider = "e10_two_unit"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("fixture manifest");
    fs::write(
        root.join("src/good.proba"),
        "test \"green\" {\n    assert 1 ≡ 1\n}\n",
    )
    .expect("green unit");
    fs::write(
        root.join("src/bad.proba"),
        "fn unsupported(matrix<f32, [2, 3]> m) → any {\n    return m.invert()\n}\n\ntest \"blocked\" {\n    assert 1 ≡ 1\n}\n",
    )
    .expect("unsupported unit");

    let (report, unmatched_include, _metadata) = super::run_package_with_options(
        &Config::default(),
        &root,
        &super::TestRunOptions::default(),
        None,
        false,
        false,
    )
    .expect("package analysis succeeds");

    assert!(!unmatched_include);
    assert_eq!(
        report.passed(),
        1,
        "green unit must still execute: {report:?}"
    );
    assert_eq!(
        report.failed(),
        0,
        "link degradation is not a test failure: {report:?}"
    );
    assert_eq!(
        report.blocked(),
        1,
        "only the unsupported unit is blocked: {report:?}"
    );
    assert!(report.results.iter().any(|result| {
        result.name == "green" && matches!(result.outcome, proba::CaseOutcome::Passed)
    }));
    assert!(report.results.iter().any(|result| {
        result.name == "blocked" && matches!(result.outcome, proba::CaseOutcome::Blocked { .. })
    }));
    let blocked = report
        .results
        .iter()
        .find(|result| result.name == "blocked")
        .expect("blocked case");
    let proba::CaseOutcome::Blocked { reason } = &blocked.outcome else {
        panic!("expected blocked outcome: {blocked:?}");
    };
    let gap = super::blocking_gap(reason);
    assert_ne!(
        gap, "unit failed to link/lower",
        "unit-link block must name the MIR gap, not the generic fallback: {reason}"
    );
    let json = super::json_report_value(&report, &super::RunMetadata::default(), false);
    assert_eq!(json["census"]["blocked"].as_array().unwrap().len(), 1);
    assert_eq!(json["census"]["blocked"][0]["name"], "blocked");
    assert_eq!(json["census"]["blocked"][0]["gap"], gap);
    assert_ne!(
        json["census"]["gaps"].as_array().unwrap(),
        &[] as &[serde_json::Value]
    );
}

#[test]
fn cmd_test_applies_empty_run_law_and_does_not_widen_unmatched_include() {
    let source = include_str!("../test_command.rs");
    assert!(
        source.contains("allow_no_tests"),
        "cmd_test must honor --allow-no-tests"
    );
    assert!(
        source.contains("unmatched_include_filter"),
        "cmd_test must detect a no-match --include before running leftover .fab cases"
    );
    assert!(
        source.contains("empty_run_detail"),
        "cmd_test must emit a distinct empty-run message"
    );
    assert!(
        source.contains("report.results.is_empty()"),
        "cmd_test must fail closed on zero selected cases"
    );
}

#[test]
fn cmd_test_json_report_emits_blocked_census() {
    let command_source = include_str!("../test_command.rs");
    assert!(
        command_source.contains("print_report"),
        "cmd_test must delegate reporting to the shared test_report renderer"
    );
    let report_source = include_str!("../test_report.rs");
    assert!(
        report_source.contains("json_census_value"),
        "JSON report must include a blocked census worklist"
    );
    assert!(
        report_source.contains("blocking_gap"),
        "JSON blocked cases must name the blocking MIR gap"
    );
}

#[test]
fn empty_selection_json_is_not_success_without_changing_exit_policy() {
    let (report, _metadata) = super::run_source_with_options(
        &Session::new(Config::default().with_latin_locale()),
        "empty_selection.fab",
        r#"proba "one equals one" { adfirma 1 ≡ 1 }"#,
        &super::TestRunOptions {
            name: Some("not selected".to_owned()),
            ..super::TestRunOptions::default()
        },
        false,
        false,
    )
    .expect("analyze and run fixture");
    let json = super::json_report_value(&report, &super::RunMetadata::default(), false);
    println!("empty selection JSON: {json}");
    println!(
        "empty exit policy: default={} allow_no_tests={}",
        super::empty_run_exit_code(false),
        super::empty_run_exit_code(true)
    );
    assert_eq!(report.results, [] as [proba::CaseResult; 0]);
    assert_eq!(json["success"], false);
    assert_eq!(super::empty_run_exit_code(false), 1);
    assert_eq!(super::empty_run_exit_code(true), 0);
}

fn run_english(source: &str, options: &super::TestRunOptions) -> proba::ProbaReport {
    // A named file gives the analysis its import contract, so library imports resolve.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = scratch_dir().join(format!(
        "jit-case-{}.fab",
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    fs::write(&path, source).expect("write fixture");
    super::run_source_with_options(
        &Session::new(Config::default()),
        &path.to_string_lossy(),
        source,
        options,
        false,
        false,
    )
    .expect("fixture analyzes and lowers")
    .0
}

#[test]
fn a_failed_case_reports_its_message_and_keeps_the_output_it_printed() {
    let report = run_english(
        "test \"prints then fails\" {\n    print \"before\"\n    assert 1 ≡ 2\n}\n",
        &super::TestRunOptions::default(),
    );
    assert_eq!(report.failed(), 1, "{report:?}");
    let row = &report.results[0];
    assert_eq!(row.stdout, ["before"], "{row:?}");
    assert!(
        matches!(&row.outcome, proba::CaseOutcome::Failed { message } if !message.is_empty()),
        "{row:?}"
    );
}

#[test]
fn an_overrunning_case_is_killed_and_fails_without_ending_the_run() {
    let report = run_english(
        "test \"spins\" timeout 1 {\n    mut signed i ← 0\n    for ∞ while true { i ← i + 1 }\n}\n\ntest \"after\" {\n    assert 1 ≡ 1\n}\n",
        &super::TestRunOptions::default(),
    );
    assert_eq!(report.failed(), 1, "{report:?}");
    assert_eq!(
        report.passed(),
        1,
        "the run continues past the killed case: {report:?}"
    );
    assert!(
        matches!(&report.results[0].outcome, proba::CaseOutcome::Failed { message } if message.contains("timeout")),
        "{report:?}"
    );
}

#[test]
fn a_call_the_jit_does_not_serve_blocks_only_the_case_that_reaches_it() {
    crate::commands::configure_embedded_library_fallback_if_needed(true);
    let report = run_english(
        "import from \"norma:random\" random\n\ntest \"draws\" {\n    random.seed(7)\n    let signed drawn ← random.random_int(1, 9)\n    assert drawn ≽ 1\n}\n\ntest \"plain\" {\n    assert 1 ≡ 1\n}\n",
        &super::TestRunOptions::default(),
    );
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.blocked(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
    let blocked = report
        .results
        .iter()
        .find(|row| row.name == "draws")
        .expect("draws case");
    assert!(
        matches!(&blocked.outcome, proba::CaseOutcome::Blocked { reason } if reason.contains("random")),
        "{blocked:?}"
    );
}

fn standalone_temp_dir(label: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("faber-{label}-"))
        .tempdir()
        .expect("create temp dir")
}

/// Write a two-hop local import chain beside a standalone entry.
fn write_standalone_chain(dir: &std::path::Path) {
    fs::write(
        dir.join("inner.fab"),
        "@ public\nfn seven() → signed {\n    return 7\n}\n",
    )
    .expect("inner.fab");
    fs::write(
        dir.join("helper.fab"),
        "import from \"./inner\" inner\n\n@ public\nfn seven() → signed {\n    return inner.seven()\n}\n",
    )
    .expect("helper.fab");
}

#[cfg(unix)]
fn write_unrelated_broken_symlink(dir: &std::path::Path) {
    fs::create_dir_all(dir.join("unrelated")).expect("unrelated dir");
    std::os::unix::fs::symlink(
        dir.join("unrelated/missing-target"),
        dir.join("unrelated/broken"),
    )
    .expect("broken symlink");
}

/// Drive the `faber test` package runner, not compiler analysis alone.
fn run_standalone_package(input: &std::path::Path) -> proba::ProbaReport {
    let (report, unmatched, _) = super::run_package_with_options(
        &Config::default(),
        input,
        &super::TestRunOptions::default(),
        None,
        false,
        false,
    )
    .unwrap_or_else(|failure| {
        panic!(
            "standalone package run failed for {}: {failure}",
            input.display()
        )
    });
    assert!(
        !unmatched,
        "standalone run must not be an unmatched include"
    );
    report
}

#[cfg(unix)]
#[test]
fn standalone_fab_test_runs_through_the_package_runner_despite_broken_symlink() {
    let dir = standalone_temp_dir("standalone-runner-fab");
    write_standalone_chain(dir.path());
    write_unrelated_broken_symlink(dir.path());
    let input = dir.path().join("hello.fab");
    fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
import from "./helper" helper

@ public
fn value() → signed {
    return helper.seven()
}

+++ faber test
test "standalone fab imports transitively" {
    assert value() ≡ 7
}
"#,
    )
    .expect("hello.fab");

    let report = run_standalone_package(&input);
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
}

#[cfg(unix)]
#[test]
fn standalone_shebang_script_runs_through_the_package_runner_despite_broken_symlink() {
    let dir = standalone_temp_dir("standalone-runner-script");
    write_standalone_chain(dir.path());
    write_unrelated_broken_symlink(dir.path());
    let input = dir.path().join("flow");
    fs::write(
        &input,
        r#"#!/usr/bin/env fsh
+++ toml
locale = "en"

+++ faber
import from "./helper" helper

@ public
fn value() → signed {
    return helper.seven()
}

+++ faber test
test "standalone shebang script imports transitively" {
    assert value() ≡ 7
}
"#,
    )
    .expect("flow");

    let report = run_standalone_package(&input);
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
}

/// Restore a path's permissions when dropped so temporary-directory cleanup can proceed.
#[cfg(unix)]
struct RestorePermissions {
    path: PathBuf,
    permissions: fs::Permissions,
}

#[cfg(unix)]
impl Drop for RestorePermissions {
    fn drop(&mut self) {
        let _ = fs::set_permissions(&self.path, self.permissions.clone());
    }
}

/// Deny read on `path` only when the process actually loses access; otherwise return `None`.
#[cfg(unix)]
fn deny_directory_read(path: &std::path::Path) -> Option<RestorePermissions> {
    use std::os::unix::fs::PermissionsExt;
    let original = fs::metadata(path).ok()?.permissions();
    let mut denied = original.clone();
    denied.set_mode(0o000);
    fs::set_permissions(path, denied).ok()?;
    if fs::read_dir(path).is_ok() {
        let _ = fs::set_permissions(path, original);
        return None;
    }
    Some(RestorePermissions {
        path: path.to_path_buf(),
        permissions: original,
    })
}

#[cfg(unix)]
#[test]
fn standalone_fab_test_runs_despite_unreadable_unrelated_directory() {
    let dir = standalone_temp_dir("standalone-runner-unreadable");
    write_standalone_chain(dir.path());
    let blocked = dir.path().join("unrelated/blocked");
    fs::create_dir_all(&blocked).expect("blocked dir");
    let Some(guard) = deny_directory_read(&blocked) else {
        eprintln!("skipping: this process can still read a 0o000 directory");
        return;
    };
    let input = dir.path().join("hello.fab");
    fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn value() → signed {
    return 1
}

+++ faber test
test "standalone fab ignores unreadable sibling" {
    assert value() ≡ 1
}
"#,
    )
    .expect("hello.fab");

    let report = run_standalone_package(&input);
    assert_eq!(report.passed(), 1, "{report:?}");
    drop(guard);
}

#[test]
fn initialized_package_discovers_and_runs_starter_test() {
    let dir = tempfile::tempdir().expect("temp directory");
    crate::commands::init::scaffold(dir.path(), "demo").expect("scaffold");
    faber_cli::library::configure_embedded_library_home_if_unset();
    let target = faber_cli::package::executed_lane_analysis_target(
        &faber_cli::package::product_locale_base(),
        dir.path(),
    )
    .expect("target");
    let (config, _) =
        faber_cli::package::config_with_locale(target, dir.path(), None, None).expect("locale");
    let (report, unmatched, _) = super::run_package_with_options(
        &config,
        dir.path(),
        &super::TestRunOptions::default(),
        None,
        false,
        false,
    )
    .expect("test package");
    assert!(!unmatched);
    assert_eq!(report.passed(), 1, "{report:?}");
    assert!(report.success(), "{report:?}");
}

#[test]
fn exact_filters_skip_unselected_test_lowering_but_keep_type_checks() {
    let options = super::TestRunOptions {
        filters: vec!["first".to_owned(), "second".to_owned()],
        exact: true,
        ..super::TestRunOptions::default()
    };
    let source = r#"
test "first" { assert 1 ≡ 1 }
test "second" { assert 2 ≡ 2 }
test "unselected" {
    let matrix<f32, [2, 3]> m ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ matrix<f32, [2, 3]>
    let any x ← m.invert()
}
"#;
    let report = run_english(source, &options);
    assert_eq!(report.passed(), 2, "{report:?}");
    let invalid = r#"
test "first" { assert 1 ≡ 1 }
test "second" { assert 2 ≡ 2 }
test "unselected" { assert unknown_value ≡ 3 }
"#;
    let result = super::run_source_with_options(
        &Session::new(Config::default()),
        "invalid.fab",
        invalid,
        &options,
        false,
        false,
    );
    assert!(matches!(result, Err(super::SourceRunError::Frontend(_))));
}

fn no_package_test_config() -> Config {
    let (config, _) = faber_cli::package::no_package_config_with_locale(
        radix::module::codegen::Target::MirClif,
        None,
        None,
    )
    .expect("no-package config");
    config
}

#[test]
fn no_package_co_located_test_section_lists_runs_fails_filters_and_ignores_manifest() {
    let dir = standalone_temp_dir("no-package-test-section");
    // Place an invalid faber.toml right beside the standalone files to prove --no-package never reads it.
    fs::write(dir.path().join("faber.toml"), "invalid = [[[\n").expect("broken manifest");
    // Also place a broken sibling file to prove --no-package never walks siblings.
    fs::write(dir.path().join("sibling_broken.fab"), "fn broken( {\n").expect("broken sibling");

    let smoke = dir.path().join("smoke.fab");
    fs::write(
        &smoke,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn twice(i32 n) → i32 {
    return n + n
}

+++ faber test
test "doubled" {
    assert twice(3) ≡ 6
}
"#,
    )
    .expect("smoke.fab");

    let config = no_package_test_config();
    let list_opts = super::TestRunOptions {
        list: true,
        jobs: 1,
        ..super::TestRunOptions::default()
    };
    let (listed, _) =
        super::run_no_package_file_with_options(&config, &smoke, &list_opts, false, false)
            .expect("no-package --list succeeds");
    assert_eq!(listed.results.len(), 1, "{listed:?}");
    assert_eq!(listed.results[0].name, "doubled");
    assert_eq!(
        listed.results[0].unit_path,
        dir.path().join("smoke.fab::test")
    );

    let run_opts = super::TestRunOptions {
        jobs: 1,
        ..super::TestRunOptions::default()
    };
    let (passed, _) =
        super::run_no_package_file_with_options(&config, &smoke, &run_opts, false, false)
            .expect("no-package run succeeds");
    assert_eq!(passed.passed(), 1, "{passed:?}");
    assert_eq!(passed.failed(), 0, "{passed:?}");
    assert_eq!(
        passed.results[0].unit_path,
        dir.path().join("smoke.fab::test")
    );

    // Filtered-out case preserves empty-run semantics.
    let filter_opts = super::TestRunOptions {
        filters: vec!["nomatch".to_owned()],
        jobs: 1,
        ..super::TestRunOptions::default()
    };
    let (filtered, _) =
        super::run_no_package_file_with_options(&config, &smoke, &filter_opts, false, false)
            .expect("no-package filtered run succeeds");
    assert!(filtered.results.is_empty(), "{filtered:?}");

    // Failing assertion variant reports an actual failure on the test-section unit.
    let failing_smoke = dir.path().join("smoke_fail.fab");
    fs::write(
        &failing_smoke,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn twice(i32 n) → i32 {
    return n + n
}

+++ faber test
test "doubled" {
    assert twice(3) ≡ 7
}
"#,
    )
    .expect("smoke_fail.fab");
    let (failed, _) =
        super::run_no_package_file_with_options(&config, &failing_smoke, &run_opts, false, false)
            .expect("no-package failing run returns report");
    assert_eq!(failed.passed(), 0, "{failed:?}");
    assert_eq!(failed.failed(), 1, "{failed:?}");
    assert_eq!(
        failed.results[0].unit_path,
        dir.path().join("smoke_fail.fab::test")
    );
    assert!(
        matches!(
            &failed.results[0].outcome,
            proba::CaseOutcome::Failed { message } if message.contains("assertion failed")
        ),
        "{failed:?}"
    );

    // Compile-time error in +++ faber test preserves the physical line in the .fab file.
    let bad_section = dir.path().join("bad_section.fab");
    fs::write(
        &bad_section,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn twice(i32 n) → i32 {\n    return n + n\n}\n\n+++ faber test\ntest \"bad\" {\n    let i32 x ←\n}\n",
    )
    .expect("bad_section.fab");
    let err =
        super::run_no_package_file_with_options(&config, &bad_section, &list_opts, false, false)
            .expect_err("syntax error in test section must fail closed");
    assert!(err.rendered.contains("bad_section.fab"), "{}", err.rendered);
    assert!(
        err.rendered.contains(":13"),
        "expected physical line 13: {}",
        err.rendered
    );

    // Testless standalone .fab keeps empty-run semantics.
    let testless = dir.path().join("testless.fab");
    fs::write(
        &testless,
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn f() → i32 { return 1 }\n",
    )
    .expect("testless.fab");
    let (empty, _) =
        super::run_no_package_file_with_options(&config, &testless, &run_opts, false, false)
            .expect("testless run returns empty report");
    assert!(empty.results.is_empty(), "{empty:?}");

    // Ordinary standalone .proba continues to list and run under --no-package.
    let proba = dir.path().join("plain.proba");
    fs::write(
        &proba,
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"ordinary\" { assert 1 ≡ 1 }\n",
    )
    .expect("plain.proba");
    let (proba_listed, _) =
        super::run_no_package_file_with_options(&config, &proba, &list_opts, false, false)
            .expect("proba --list succeeds");
    assert_eq!(proba_listed.results.len(), 1, "{proba_listed:?}");
    let (proba_run, _) =
        super::run_no_package_file_with_options(&config, &proba, &run_opts, false, false)
            .expect("proba run succeeds");
    assert_eq!(proba_run.passed(), 1, "{proba_run:?}");
}

#[test]
fn in_memory_run_source_supports_co_located_test_section() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn twice(i32 n) → i32 {
    return n + n
}

+++ faber test
test "doubled" {
    assert twice(3) ≡ 6
}
"#;
    let session = Session::new(Config::default());
    let (listed, _) = super::run_source_with_options(
        &session,
        "memory_smoke.fab",
        source,
        &super::TestRunOptions {
            list: true,
            ..super::TestRunOptions::default()
        },
        false,
        false,
    )
    .expect("in-memory --list");
    assert_eq!(listed.results.len(), 1, "{listed:?}");
    assert_eq!(listed.results[0].name, "doubled");

    let (ran, _) = super::run_source_with_options(
        &session,
        "memory_smoke.fab",
        source,
        &super::TestRunOptions {
            jobs: 1,
            ..super::TestRunOptions::default()
        },
        false,
        false,
    )
    .expect("in-memory execute");
    assert_eq!(ran.passed(), 1, "{ran:?}");
}

#[cfg(feature = "hir-fhir")]
#[test]
fn install_test_ir_cache_bypass_fires_preflight_once_without_creating_store() {
    use clap::Parser;
    use radix::program::ir_cache::CacheControlMode;

    struct ResetHook;
    impl Drop for ResetHook {
        fn drop(&mut self) {
            faber_cli::package::set_test_preflight_hook(|_config, _input, _filter, analyze| {
                analyze()
            });
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"bypass_hook_probe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[library]\nprovider = \"bypass_hook_probe\"\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n[paths]\nsource = \"src\"\n",
    )
    .expect("manifest");
    fs::write(
        dir.path().join("src/sample.proba"),
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"ok\" { assert 1 ≡ 1 }\n",
    )
    .expect("sample.proba");

    let pkg_arg = dir.path().to_string_lossy().into_owned();
    let cli = crate::cli::Cli::try_parse_from(["faber", "test", &pkg_arg, "--no-ir-cache"])
        .expect("parse args");
    let Some(crate::cli::Command::Test(args)) = cli.command else {
        panic!("expected test command");
    };
    let _guard = ResetHook;
    let (result, stats) = crate::commands::phase_counts::capture("test", "clif", || {
        super::install_test_ir_cache(&args, Some(CacheControlMode::Bypass));
        super::run_package_with_options(
            &Config::default(),
            dir.path(),
            &super::TestRunOptions {
                jobs: 1,
                ..super::TestRunOptions::default()
            },
            None,
            false,
            false,
        )
    });
    let (report, unmatched, _) = result.expect("cache bypass run succeeds");
    assert!(!unmatched);
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(stats.preflight.analyses, 1);
    assert_eq!(stats.ir_cache.exact_hits, 0);
    assert_eq!(stats.ir_cache.exact_misses, 1);
    assert_eq!(stats.ir_cache.last_miss_reason.as_deref(), Some("bypassed"));
    assert!(
        !dir.path().join("target/faber/ir/v2").exists(),
        "cache bypass must not create a v2 cache store"
    );
}
