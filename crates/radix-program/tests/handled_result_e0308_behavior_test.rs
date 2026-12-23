#![cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
//! End-to-end deterministic behavioral regression coverage for representative handled-result,
//! error propagation/handling, and loop/function control-flow cases from the 56 `corpus/reference/`
//! cases observed failing with Rust `E0308` at `7f90118509`.
//!
//! Each case executes on the in-tree CPU Cranelift JIT pipeline and is verified against its
//! recorded `+++ text stdout` golden and `+++ toml` exit/stderr contract.

use radix_module::codegen::Target;
use radix_module::driver::LocalePackLoader;
use radix_module::locale::LocalePack;
use radix_module::services::DiagnosticMode;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

const REPRESENTATIVE_CASES: &[&str] = &[
    "keyword/custodi/guard-in-loop.fab",
    "keyword/rumpe/nested-continue.fab",
    "keyword/itera/while-guard-en.fab",
    "keyword/elige/ergo-redde.fab",
    "keyword/exit-arrow/error-payload-types.fab",
    "keyword/fac/fac-cape.fab",
    "keyword/perge/perge-through-fac.fab",
    "keyword/fac/fac-omnia-dum-continue.fab",
    "keyword/functio/failable-call-main-panic.fab",
    "keyword/functio/failable-call-nested.fab",
    "keyword/functio/functio-fallibilis.fab",
    "keyword/functio/functio-propagans.fab",
    "keyword/functio/handled-return-fallthrough.fab",
];

const CHILD_ENV: &str = "FABER_HANDLED_E0308_BEHAVIOR_CASE";
const STDOUT_SENTINEL: &str = "--- faber-handled-e0308-behavior-stdout ---\n";

#[derive(Default)]
struct CaseExpect {
    exit: Option<i32>,
    exit_nonzero: bool,
    stderr_contains: Option<String>,
    stdout: Option<String>,
}

fn corpus_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference")
}

fn workspace_library_home() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native")
}

fn extract_section<'a>(document: &'a str, header: &str) -> Option<&'a str> {
    let start = document
        .match_indices(header)
        .map(|(offset, _)| offset)
        .find(|&offset| offset == 0 || document[..offset].ends_with('\n'))?;
    let rest = &document[start + header.len()..];
    let after_header = rest.strip_prefix('\n')?;
    let end = after_header.find("\n+++ ").unwrap_or(after_header.len());
    Some(&after_header[..end])
}

fn parse_case_expect(case: &str, source: &str) -> CaseExpect {
    let mut expect = CaseExpect::default();
    if let Some(toml_section) = extract_section(source, "+++ toml") {
        let parsed: toml::Value = toml::from_str(toml_section)
            .unwrap_or_else(|error| panic!("{case}: invalid `+++ toml` section: {error}"));
        if let Some(table) = parsed
            .get("case")
            .and_then(|case| case.get("expect"))
            .and_then(toml::Value::as_table)
        {
            expect.exit = table
                .get("exit")
                .and_then(toml::Value::as_integer)
                .map(|code| i32::try_from(code).expect("exit code fits i32"));
            expect.exit_nonzero = table
                .get("exit_nonzero")
                .and_then(toml::Value::as_bool)
                .unwrap_or(false);
            expect.stderr_contains = table
                .get("stderr_contains")
                .and_then(toml::Value::as_str)
                .map(str::to_owned);
        }
    }
    expect.stdout = extract_section(source, "+++ text stdout").map(str::to_owned);
    expect
}

fn run_single_case_in_child(case: &str) {
    let path = corpus_root().join(case);
    let (base_config, diag_pack) =
        faber_cli::package::config_with_locale(Target::MirClif, &path, None, None)
            .expect("locale config");
    let config = base_config
        .with_locale_pack_loader(LocalePackLoader::new(|locale_id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(locale_id))
                .map_err(|error| error.to_string())
        }))
        .with_library_home(workspace_library_home());
    print!("{STDOUT_SENTINEL}");
    std::io::stdout().flush().expect("flush sentinel");
    faber_cli::package::cmd_run_clif_jit(
        &path,
        None,
        None,
        faber_cli::package::KernelPolicy::default(),
        Some((config, diag_pack)),
        radix_program::mir::DeviceSelection::Cpu,
        faber_cli::package::mir::CpuDeviceShape::default(),
        false,
        faber_cli::package::HostRunRouting::default(),
        &[],
        None,
        DiagnosticMode::Normal,
    );
    panic!("{case}: cmd_run_clif_jit returned without exiting");
}

fn verify_case_once(case: &str, expect: &CaseExpect) -> String {
    let output = Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "representative_handled_result_cases_preserve_expected_behavior",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD_ENV, case)
        .output()
        .unwrap_or_else(|error| panic!("{case}: spawn child JIT runner: {error}"));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let program_stdout = stdout
        .split_once(STDOUT_SENTINEL)
        .map(|(_, body)| body)
        .unwrap_or_else(|| {
            panic!("{case}: missing stdout sentinel\nstdout:\n{stdout}\nstderr:\n{stderr}")
        });

    if let Some(expected_exit) = expect.exit {
        assert_eq!(
            output.status.code(),
            Some(expected_exit),
            "{case}: expected exit {expected_exit}, got {:?}\nstdout:\n{program_stdout}\nstderr:\n{stderr}",
            output.status.code()
        );
    } else if expect.exit_nonzero {
        assert!(
            !output.status.success(),
            "{case}: expected non-zero exit, got success\nstdout:\n{program_stdout}\nstderr:\n{stderr}"
        );
    } else {
        assert!(
            output.status.success(),
            "{case}: expected exit 0, got {:?}\nstdout:\n{program_stdout}\nstderr:\n{stderr}",
            output.status.code()
        );
    }

    if let Some(expected_stderr) = expect.stderr_contains.as_deref() {
        assert!(
            stderr.contains(expected_stderr),
            "{case}: stderr missing {expected_stderr:?}\nstderr:\n{stderr}"
        );
    }

    if let Some(expected_stdout) = expect.stdout.as_deref() {
        assert_eq!(
            program_stdout.trim_end_matches('\n'),
            expected_stdout.trim_end_matches('\n'),
            "{case}: stdout mismatch\nstderr:\n{stderr}"
        );
    }
    program_stdout.to_owned()
}

#[test]
fn representative_handled_result_cases_preserve_expected_behavior() {
    if let Ok(child_case) = std::env::var(CHILD_ENV) {
        run_single_case_in_child(&child_case);
        return;
    }

    for case in REPRESENTATIVE_CASES {
        let path = corpus_root().join(case);
        let source =
            fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
        let expect = parse_case_expect(case, &source);
        let first = verify_case_once(case, &expect);
        let second = verify_case_once(case, &expect);
        assert_eq!(
            first, second,
            "{case}: output must be deterministic across runs"
        );
    }
}
