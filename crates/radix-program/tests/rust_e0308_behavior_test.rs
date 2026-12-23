#![cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
//! Behavioral regression coverage for all 56 `corpus/reference/` cases observed failing with
//! Rust `E0308` at `898992279c`.
//!
//! `rust_e0308_reference_regressions_test` verifies that all 56 cases prepare cleanly through
//! `+++ sexp hir` and decode via `radix_hir_fhir::loaded::load_sexp` with zero `Type::Error`
//! expressions. This integration test proves their intended runtime semantics end-to-end on the
//! real compiler and CPU Cranelift JIT pipeline: all 55 runnable cases execute and match their
//! recorded `+++ text stdout` golden and expected exit/stderr contract, and the 1 declaration-only
//! case (`kernel/host-helper-effect.fab`) preserves its transitive host-effect function chain.

use radix_hir::HirItemKind;
use radix_module::codegen::Target;
use radix_module::driver::{Config, LocalePackLoader};
use radix_module::locale::LocalePack;
use radix_module::services::{DiagnosticMode, emit_portable_hir_document_with_host_float_widen};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const E0308_OBSERVED_CASES: &[&str] = &[
    "conversio/d64-short-circuit-conversion/short-circuit-conversio.fab",
    "conversio/d64/conversio-edges.fab",
    "conversio/d64/conversio_channel.fab",
    "conversio/finite/finite-nan.fab",
    "conversio/instans/instans-valor-carrier.fab",
    "conversio/instans/instans.fab",
    "conversio/json/genus-decode-float-tag.fab",
    "conversio/json/genus-decode-missing-nested.fab",
    "feature/name-hole/name-hole.fab",
    "feature/name-hole/variant-payload.fab",
    "feature/recursive-types/expressio-arbor.fab",
    "identifier/latin-keyword-name.fab",
    "kernel/bracket-range-slice-lane-read.fab",
    "kernel/concrete-class-field-kernel-call.fab",
    "kernel/device-legal-helper.fab",
    "kernel/f64-cpu/f64-cpu.fab",
    "kernel/float-generic-kernel/float-generic-kernel.fab",
    "kernel/float-to-int-floor/float-to-int-floor.fab",
    "kernel/floor-to-float/floor-to-float.fab",
    "kernel/host-helper-effect.fab",
    "kernel/lane-local-tensor/lane-local-tensor.fab",
    "kernel/middle-dot/glyph-gemv-bf16-proof.fab",
    "kernel/middle-dot/glyph-matmul-bf16-proof.fab",
    "kernel/mixed-numeric-generic-kernel/mixed-numeric-generic-kernel.fab",
    "kernel/mixed-width-join.fab",
    "kernel/multi-statement-reduction-mse/main.fab",
    "kernel/multi-statement-reduction-mse/multi-statement-reduction-mse.fab",
    "kernel/offset-row-write.fab",
    "kernel/optional-tensor-generic-class.fab",
    "kernel/optional-tensor-generic-param.fab",
    "kernel/ranged-apud-proven-index.fab",
    "kernel/ranged-stencil-halo.fab",
    "kernel/signed-generic-kernel/signed-generic-kernel.fab",
    "kernel/size-generic-class-field-kernel-call.fab",
    "kernel/size-generic-reduction/size-generic-reduction.fab",
    "kernel/stepped-size-generics/stepped-size-generics.fab",
    "kernel/transfer/copy-whole-tensor.fab",
    "kernel/transpose/elementwise-edge.fab",
    "kernel/transpose/fused-edge.fab",
    "kernel/transpose/product-followed.fab",
    "kernel/transpose/scalar-edge.fab",
    "kernel/transpose/shared-inputs.fab",
    "kernel/transpose/tile-boundaries.fab",
    "kernel/unsigned-generic-kernel/unsigned-generic-kernel.fab",
    "kernel/wrapping-u32-lane-hash.fab",
    "keyword/ab/ab.fab",
    "keyword/adfirma/adfirma-abort.fab",
    "keyword/ante/ante.fab",
    "keyword/ante/range-words.fab",
    "keyword/ante/range-words.la.fab",
    "keyword/apud/lockstep-at-index.fab",
    "keyword/bivalens/primitiva.fab",
    "keyword/cape/cape.fab",
    "keyword/cape/panic-in-do.fab",
    "keyword/cape/receptio.fab",
    "keyword/cape/repro.fab",
];

const CHILD_ENV: &str = "FABER_E0308_BEHAVIOR_CASE";
const STDOUT_SENTINEL: &str = "--- faber-e0308-behavior-stdout ---\n";

#[derive(Default)]
struct CaseExpect {
    check_only: bool,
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
            expect.check_only = table
                .get("check_only")
                .and_then(toml::Value::as_bool)
                .unwrap_or(false);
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

fn sexp_hir_section(document: &str) -> &str {
    let start = document
        .match_indices("+++ sexp hir")
        .map(|(offset, _)| offset)
        .find(|&offset| offset == 0 || document[..offset].ends_with('\n'))
        .unwrap_or_else(|| panic!("no `+++ sexp hir` section in:\n{document}"));
    let rest = &document[start..];
    let body = rest
        .strip_prefix("+++ sexp hir")
        .and_then(|after| after.find('\n').map(|newline| &after[newline + 1..]))
        .unwrap_or_else(|| panic!("no body under `+++ sexp hir` in:\n{rest}"));
    let end = body.find("\n+++ ").unwrap_or(body.len());
    &body[..end]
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

fn verify_check_only_case(case: &str, source: &str) {
    let path = corpus_root().join(case);
    let config = Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack_loader(LocalePackLoader::new(|locale_id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(locale_id))
                .map_err(|error| error.to_string())
        }))
        .with_library_home(workspace_library_home());
    let output = emit_portable_hir_document_with_host_float_widen(
        &config.without_locale_root(),
        &path.display().to_string(),
        source,
        false,
    )
    .unwrap_or_else(|diagnostics| panic!("{case}: check-only case must emit: {diagnostics:?}"));
    assert!(
        !output.diagnostics.iter().any(|diag| diag.is_error()),
        "{case}: unexpected errors: {:?}",
        output.diagnostics
    );
    let unit = radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text))
        .unwrap_or_else(|error| panic!("{case}: load_sexp failed: {error:?}"));
    let fn_names: Vec<&str> = unit
        .artifact
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(func) => Some(unit.interner.resolve(func.name)),
            _ => None,
        })
        .collect();
    assert_eq!(
        fn_names,
        vec!["noisy", "wrapper", "host"],
        "{case}: host-effect helper chain must remain intact"
    );
}

fn verify_runnable_case(case: &str, expect: &CaseExpect) {
    let output = Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "all_56_e0308_cases_preserve_intended_behavior",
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
            "{case}: stderr must contain {expected_stderr:?}, got:\n{stderr}"
        );
    }

    let expected_stdout = expect
        .stdout
        .as_deref()
        .unwrap_or_else(|| panic!("{case}: runnable case must carry `+++ text stdout`"));
    assert!(
        !expected_stdout.trim().is_empty(),
        "{case}: expected stdout golden must be non-empty"
    );
    assert_eq!(
        program_stdout.trim_end_matches('\n'),
        expected_stdout.trim_end_matches('\n'),
        "{case}: stdout mismatch\nstderr:\n{stderr}"
    );
}

/// Every one of the 56 `898992279c` cases preserves its intended runtime or check-only semantics:
/// all 55 runnable cases execute on CPU Cranelift JIT and match their recorded `+++ text stdout`
/// and exit/stderr expectations, and `kernel/host-helper-effect.fab` preserves its declaration
/// chain cleanly.
#[test]
fn all_56_e0308_cases_preserve_intended_behavior() {
    if let Ok(case) = std::env::var(CHILD_ENV) {
        run_single_case_in_child(&case);
        return;
    }

    assert_eq!(E0308_OBSERVED_CASES.len(), 56);
    let mut runnable = Vec::new();
    let mut check_only_count = 0usize;
    let mut abort_count = 0usize;
    for &case in E0308_OBSERVED_CASES {
        let path = corpus_root().join(case);
        let source =
            fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
        let expect = parse_case_expect(case, &source);
        if expect.check_only {
            verify_check_only_case(case, &source);
            check_only_count += 1;
        } else {
            if expect.exit.is_some() || expect.exit_nonzero {
                abort_count += 1;
            }
            runnable.push((case, expect));
        }
    }
    assert_eq!(check_only_count, 1);
    assert_eq!(abort_count, 2);
    assert_eq!(runnable.len(), 55);

    let next = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                let runnable = &runnable;
                let next = &next;
                let completed = &completed;
                scope.spawn(move || {
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= runnable.len() {
                            break;
                        }
                        let (case, expect) = &runnable[idx];
                        verify_runnable_case(case, expect);
                        completed.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("case worker panicked");
        }
    });
    assert_eq!(completed.load(Ordering::Relaxed), 55);
}
