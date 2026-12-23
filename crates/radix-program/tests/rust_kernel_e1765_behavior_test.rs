#![cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
//! End-to-end deterministic behavioral regression coverage for the two `corpus/reference/kernel/`
//! cases observed failing with Rust `E1765` at `898992279c`:
//! - `reference/kernel/bits-generic-kernel/bits-generic-kernel.fab`
//! - `reference/kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab`
//!
//! `rust_kernel_e1765_reference_regressions_test` verifies that both cases prepare cleanly through
//! `+++ sexp hir` and decode via `radix_hir_fhir::loaded::load_sexp` with their bits-generic and
//! size-generic axis-reduction facts intact. This integration test executes both cases repeatedly
//! on the in-tree CPU Cranelift JIT pipeline and verifies deterministic stdout matches against
//! each case's recorded `+++ text stdout` golden without requiring an external toolchain.

use radix_module::codegen::Target;
use radix_module::driver::LocalePackLoader;
use radix_module::locale::LocalePack;
use radix_module::services::DiagnosticMode;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

const BITS_GENERIC_KERNEL_CASE: &str = "kernel/bits-generic-kernel/bits-generic-kernel.fab";
const SIZE_GENERIC_AXIS_REDUCTION_CASE: &str =
    "kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab";

const CHILD_ENV: &str = "FABER_KERNEL_E1765_BEHAVIOR_CASE";
const STDOUT_SENTINEL: &str = "--- faber-kernel-e1765-behavior-stdout ---\n";
const REPEAT_RUNS: usize = 3;

fn corpus_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference")
}

fn workspace_library_home() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native")
}

fn extract_stdout_golden(case: &str) -> String {
    let path = corpus_root().join(case);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    let header = "+++ text stdout";
    let start = source
        .match_indices(header)
        .map(|(offset, _)| offset)
        .find(|&offset| offset == 0 || source[..offset].ends_with('\n'))
        .unwrap_or_else(|| panic!("{case}: missing `{header}` section"));
    let rest = &source[start + header.len()..];
    let after_header = rest
        .strip_prefix('\n')
        .unwrap_or_else(|| panic!("{case}: missing newline after `{header}`"));
    let end = after_header.find("\n+++ ").unwrap_or(after_header.len());
    after_header[..end].to_owned()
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

fn execute_case_once(case: &str, test_name: &str) -> String {
    let output = Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", test_name, "--nocapture", "--quiet"])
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
    assert!(
        output.status.success(),
        "{case}: expected exit 0, got {:?}\nstdout:\n{program_stdout}\nstderr:\n{stderr}",
        output.status.code()
    );
    program_stdout.to_owned()
}

fn assert_case_deterministic_against_golden(case: &str, test_name: &str) {
    if let Ok(child_case) = std::env::var(CHILD_ENV) {
        assert_eq!(child_case, case);
        run_single_case_in_child(&child_case);
        return;
    }

    let expected = extract_stdout_golden(case);
    assert!(
        !expected.trim().is_empty(),
        "{case}: expected stdout golden must be non-empty"
    );

    let mut observed_runs = Vec::with_capacity(REPEAT_RUNS);
    for run in 0..REPEAT_RUNS {
        let actual = execute_case_once(case, test_name);
        assert_eq!(
            actual.trim_end_matches('\n'),
            expected.trim_end_matches('\n'),
            "{case}: stdout mismatch on run {run}"
        );
        observed_runs.push(actual);
    }
    for run in 1..REPEAT_RUNS {
        assert_eq!(
            observed_runs[0], observed_runs[run],
            "{case}: output drifted between run 0 and run {run}"
        );
    }
}

#[test]
fn bits_generic_kernel_executes_deterministically_matching_golden() {
    assert_case_deterministic_against_golden(
        BITS_GENERIC_KERNEL_CASE,
        "bits_generic_kernel_executes_deterministically_matching_golden",
    );
}

#[test]
fn size_generic_axis_reduction_executes_deterministically_matching_golden() {
    assert_case_deterministic_against_golden(
        SIZE_GENERIC_AXIS_REDUCTION_CASE,
        "size_generic_axis_reduction_executes_deterministically_matching_golden",
    );
}
