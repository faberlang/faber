//! Focused tests for shared `faber test` command routing, validation, empty selection,
//! explicit CPU detection, cache bypass, and preflight-hook invocation counts.

use crate::cli::Cli;
use crate::cli::Command;
use crate::cli_surface::TestArgs;
use crate::exit_status;
use crate::package::{self, TestInputRoute};
use crate::test_command::*;
use crate::test_execution::UnitFailure;
use crate::test_report::RunMetadata;
use crate::test_selection::TestRunOptions;
use clap::Parser;
use proba::{CaseOutcome, CaseResult, ProbaReport};
use radix::module::driver::{Config, Session};
use radix::module::lexer::Interner;
use radix::module::mir::LoweredMirUnit;
use radix::program::analyze::{AnalyzedProgram, TestDiscoveryScope};
use radix::program::mir::DeviceSelection;
use std::cell::Cell;
use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::rc::Rc;

fn parse_test_args(argv: &[&str]) -> TestArgs {
    let mut full = vec!["faber", "test"];
    full.extend_from_slice(argv);
    let cli = Cli::try_parse_from(full).expect("parse test args");
    let Some(Command::Test(args)) = cli.command else {
        panic!("expected test command");
    };
    args
}

#[derive(Default)]
struct RecordingBackend {
    forward_calls: Cell<usize>,
    unit_calls: Cell<usize>,
}

impl TestBackend for RecordingBackend {
    type DeviceSession = (bool, Option<NonZeroU32>, Option<NonZeroU32>);

    fn maybe_forward_device_plugin(&self, args: &TestArgs, input_path: &Path) {
        if is_explicit_cpu_request(args, input_path) {
            self.forward_calls.set(self.forward_calls.get() + 1);
        }
    }

    fn resolve_device_session(
        &self,
        selection: DeviceSelection,
        cpu_workers: Option<NonZeroU32>,
        cpu_partitions: Option<NonZeroU32>,
        _jobs: usize,
        _available_cpus: usize,
    ) -> Self::DeviceSession {
        (
            selection == DeviceSelection::Cpu,
            cpu_workers,
            cpu_partitions,
        )
    }

    fn run_package_test_unit(
        &self,
        _config: &Config,
        _input: &Path,
        _analyzed: &AnalyzedProgram,
        unit_path: &Path,
        _options: &TestRunOptions,
        _device: Self::DeviceSession,
        _include_ignored: bool,
        _focused: bool,
        _metadata: &mut RunMetadata,
    ) -> Result<ProbaReport, UnitFailure> {
        self.unit_calls.set(self.unit_calls.get() + 1);
        Ok(ProbaReport {
            results: vec![CaseResult::reported(
                unit_path.to_path_buf(),
                "stub".to_owned(),
                String::new(),
                CaseOutcome::Passed,
            )],
        })
    }

    fn run_lowered_source_cases(
        &self,
        _session: &Session,
        _name: &str,
        _lowered: &LoweredMirUnit<'_>,
        _interner: &Interner,
        _cases: &[proba::TestCase],
        _options: &TestRunOptions,
        _device: Self::DeviceSession,
        _include_ignored: bool,
        _metadata: &mut RunMetadata,
    ) -> ProbaReport {
        ProbaReport::default()
    }
}

fn write_minimal_package(root: &Path, manifest_extra: &str) {
    fs::create_dir_all(root.join("src")).expect("mkdir src");
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"cmd_route_probe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[library]\nprovider = \"cmd_route_probe\"\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n[paths]\nsource = \"src\"\n{manifest_extra}"
        ),
    )
    .expect("manifest");
    fs::write(
        root.join("src/sample.proba"),
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"ok\" { assert 1 ≡ 1 }\n",
    )
    .expect("sample.proba");
}

struct ClearPreflightHook;

impl Drop for ClearPreflightHook {
    fn drop(&mut self) {
        // Clear any test-installed thread-local hook so parallel tests sharing this worker thread
        // start clean.
        package::set_test_preflight_hook(|config, input, proba_filter, analyze| {
            let _ = (config, input, proba_filter);
            analyze()
        });
    }
}

#[test]
fn invalid_flag_combinations_fail_with_usage_status() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_minimal_package(dir.path(), "");
    let pkg = dir.path().to_string_lossy().into_owned();
    let single_file = dir.path().join("src/sample.proba");
    let single = single_file.to_string_lossy().into_owned();
    let manifest = dir.path().join("faber.toml");
    let manifest_str = manifest.to_string_lossy().into_owned();
    let non_source = dir.path().join("notes.txt");
    fs::write(&non_source, "not faber").expect("notes.txt");
    let non_source_str = non_source.to_string_lossy().into_owned();

    let backend = RecordingBackend::default();
    let cases: &[(&str, Vec<&str>)] = &[
        ("locale without package", vec![&single, "--locale", "la"]),
        ("device metal", vec![&pkg, "--device", "metal"]),
        ("device cuda", vec![&pkg, "--device", "cuda"]),
        ("device amd", vec![&pkg, "--device", "amd"]),
        ("device interpreter", vec![&pkg, "--device", "interpreter"]),
        ("no-package on directory", vec![&pkg, "--no-package"]),
        (
            "no-package on faber.toml",
            vec![&manifest_str, "--no-package"],
        ),
        (
            "no-package on non-source file",
            vec![&non_source_str, "--no-package"],
        ),
    ];
    for (label, argv) in cases {
        let args = parse_test_args(&argv);
        let err = resolve_test_invocation(&args, &backend)
            .err()
            .unwrap_or_else(|| panic!("{label} must be refused"));
        assert_eq!(err.status(), exit_status::USAGE, "{label}: {err:?}");
    }

    // Unknown diagnostic selector is refused with USAGE.
    let bad_diag = parse_test_args(&[&pkg, "--deny", "NOT_A_REAL_CODE"]);
    let err = validate_diagnostic_args(&bad_diag.diagnostics)
        .expect_err("unknown diagnostic selector must fail");
    assert_eq!(err.status(), exit_status::USAGE);

    // Non-CPU partition/device selections are refused with matched messages.
    assert!(partition_selection_refusal(Some(2), DeviceSelection::Metal).is_some());
    assert!(partition_selection_refusal(Some(2), DeviceSelection::Cpu).is_none());
    assert!(device_selection_refusal(DeviceSelection::Auto).is_some());
    assert!(device_selection_refusal(DeviceSelection::Cpu).is_none());

    // Manifestless directory routes to ManifestLessDirectory.
    let empty_dir = tempfile::tempdir().expect("empty tempdir");
    let empty_str = empty_dir.path().to_string_lossy().into_owned();
    let args = parse_test_args(&[&empty_str]);
    let resolved = resolve_test_invocation(&args, &backend).expect("resolves route");
    assert_eq!(resolved.input_route, TestInputRoute::ManifestLessDirectory);
}

#[test]
fn finalize_test_report_matches_empty_and_outcome_exit_codes() {
    let config = Config::default();
    let options = TestRunOptions::default();
    let metadata = RunMetadata::default();
    let empty = ProbaReport::default();

    let strict_args = parse_test_args(&["."]);
    assert_eq!(
        finalize_test_report(&empty, false, &options, &config, &strict_args, &metadata),
        1
    );
    assert_eq!(
        finalize_test_report(&empty, true, &options, &config, &strict_args, &metadata),
        1
    );

    let allow_args = parse_test_args(&[".", "--allow-no-tests"]);
    assert_eq!(
        finalize_test_report(&empty, false, &options, &config, &allow_args, &metadata),
        0
    );
    assert_eq!(
        finalize_test_report(&empty, true, &options, &config, &allow_args, &metadata),
        0
    );

    let passed = ProbaReport {
        results: vec![CaseResult::reported(
            PathBuf::from("src/a.proba"),
            "ok".to_owned(),
            String::new(),
            CaseOutcome::Passed,
        )],
    };
    assert_eq!(
        finalize_test_report(&passed, false, &options, &config, &strict_args, &metadata),
        0
    );

    let failed = ProbaReport {
        results: vec![CaseResult::reported(
            PathBuf::from("src/a.proba"),
            "bad".to_owned(),
            String::new(),
            CaseOutcome::Failed {
                message: "nope".to_owned(),
            },
        )],
    };
    assert_eq!(
        finalize_test_report(&failed, false, &options, &config, &strict_args, &metadata),
        1
    );
}

#[test]
fn ordinary_package_single_file_and_explicit_cpu_resolve_and_forward_consistently() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_minimal_package(dir.path(), "");
    let pkg = dir.path().to_string_lossy().into_owned();
    let file_path = dir.path().join("src/sample.proba");
    let file = file_path.to_string_lossy().into_owned();

    // Ordinary package: no explicit CPU request.
    let backend = RecordingBackend::default();
    let pkg_args = parse_test_args(&[&pkg]);
    let pkg_resolved = resolve_test_invocation(&pkg_args, &backend).expect("ordinary package");
    assert_eq!(pkg_resolved.input_route, TestInputRoute::Package);
    assert_eq!(pkg_resolved.device, (true, None, None));
    assert_eq!(backend.forward_calls.get(), 0);
    assert!(!is_explicit_cpu_request(
        &pkg_args,
        &pkg_resolved.input_path
    ));

    // Explicit --device cpu with --threads and --partitions.
    let cpu_args = parse_test_args(&[
        &pkg,
        "--device",
        "cpu",
        "--threads",
        "2",
        "--partitions",
        "3",
    ]);
    let cpu_resolved = resolve_test_invocation(&cpu_args, &backend).expect("explicit cpu");
    assert_eq!(cpu_resolved.input_route, TestInputRoute::Package);
    assert_eq!(
        cpu_resolved.device,
        (true, NonZeroU32::new(2), NonZeroU32::new(3))
    );
    assert_eq!(backend.forward_calls.get(), 1);
    assert!(is_explicit_cpu_request(&cpu_args, &cpu_resolved.input_path));

    // Standalone --no-package file ignores nearby manifest `[device] device = "cpu"`.
    let manifest_cpu_dir = tempfile::tempdir().expect("manifest cpu tempdir");
    write_minimal_package(manifest_cpu_dir.path(), "[device]\ndevice = \"cpu\"\n");
    let manifest_pkg = manifest_cpu_dir.path().to_string_lossy().into_owned();
    let manifest_file = manifest_cpu_dir
        .path()
        .join("src/sample.proba")
        .to_string_lossy()
        .into_owned();
    let manifest_pkg_args = parse_test_args(&[&manifest_pkg]);
    let manifest_pkg_resolved =
        resolve_test_invocation(&manifest_pkg_args, &backend).expect("manifest cpu pkg");
    assert!(is_explicit_cpu_request(
        &manifest_pkg_args,
        &manifest_pkg_resolved.input_path
    ));
    assert_eq!(backend.forward_calls.get(), 2);

    let no_pkg_args = parse_test_args(&[&manifest_file, "--no-package"]);
    let no_pkg_resolved = resolve_test_invocation(&no_pkg_args, &backend).expect("no-package file");
    assert_eq!(no_pkg_resolved.input_route, TestInputRoute::SingleFile);
    assert!(!is_explicit_cpu_request(
        &no_pkg_args,
        &no_pkg_resolved.input_path
    ));
    assert_eq!(backend.forward_calls.get(), 2);

    // Ordinary in-package single file keeps TestInputRoute::Package with SingleFile scope.
    let single_args = parse_test_args(&[&file]);
    let single_resolved = resolve_test_invocation(&single_args, &backend).expect("single file");
    assert_eq!(single_resolved.input_route, TestInputRoute::Package);
    assert_eq!(
        crate::test_discovery::effective_test_scope(
            &single_resolved.input_path,
            single_resolved.options.package_wide
        ),
        TestDiscoveryScope::SingleFile
    );
}

#[test]
fn preflight_hook_and_cache_bypass_fire_once_per_package_invocation() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_minimal_package(dir.path(), "");
    let pkg_path = dir.path().to_path_buf();
    let file_path = dir.path().join("src/sample.proba");
    let backend = RecordingBackend::default();

    let hook_calls = Rc::new(Cell::new(0usize));
    let hook_calls_cb = Rc::clone(&hook_calls);
    let _guard = ClearPreflightHook;
    package::set_test_preflight_hook(move |_config, _input, _proba_filter, analyze| {
        hook_calls_cb.set(hook_calls_cb.get() + 1);
        analyze()
    });

    let pkg_args = parse_test_args(&[&pkg_path.to_string_lossy()]);
    let pkg_resolved = resolve_test_invocation(&pkg_args, &backend).expect("resolve package");
    let (report, unmatched, _) = run_package_with_options(
        &pkg_resolved.config,
        &pkg_resolved.input_path,
        &pkg_resolved.options,
        pkg_resolved.device,
        pkg_resolved.proba_filter.as_ref(),
        false,
        false,
        &backend,
    )
    .expect("package run succeeds");
    assert!(!unmatched);
    assert_eq!(report.passed(), 1);
    assert_eq!(hook_calls.get(), 1, "package run must invoke hook once");
    assert_eq!(backend.unit_calls.get(), 1);

    // `--list` must bypass the preflight hook completely.
    let list_args = parse_test_args(&[&pkg_path.to_string_lossy(), "--list"]);
    let list_resolved = resolve_test_invocation(&list_args, &backend).expect("resolve list");
    let (listed, _, _) = run_package_with_options(
        &list_resolved.config,
        &list_resolved.input_path,
        &list_resolved.options,
        list_resolved.device,
        list_resolved.proba_filter.as_ref(),
        false,
        false,
        &backend,
    )
    .expect("list succeeds");
    assert_eq!(listed.results.len(), 1);
    assert_eq!(hook_calls.get(), 1, "--list must not invoke preflight hook");

    // Single-file in-package run uses SingleFile scope and bypasses the package preflight hook.
    let file_args = parse_test_args(&[&file_path.to_string_lossy()]);
    let file_resolved = resolve_test_invocation(&file_args, &backend).expect("resolve file");
    let (file_report, _, _) = run_package_with_options(
        &file_resolved.config,
        &file_resolved.input_path,
        &file_resolved.options,
        file_resolved.device,
        file_resolved.proba_filter.as_ref(),
        false,
        false,
        &backend,
    )
    .expect("single-file run succeeds");
    assert_eq!(file_report.passed(), 1);
    assert_eq!(
        hook_calls.get(),
        1,
        "single-file scope must not invoke package preflight hook"
    );
}
