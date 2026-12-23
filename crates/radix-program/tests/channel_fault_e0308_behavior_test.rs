#![cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
//! Behavioral and portable-HIR regression coverage for:
//! 1. All 6 `corpus/behavior/sermo-fault/` cases covering failable conversion rows whose success
//!    or error values propagate on the fault edge, plus channel-failure conversion and trapping.
//! 2. All 60 `corpus/reference/` cases observed failing with Rust `E0308` at `c7d8db62c4`.
//!
//! Each case is checked at the `+++ sexp hir` boundary decoded by `radix_hir_fhir::loaded::load_sexp`
//! (the exact input consumed by the external `faber-emit-rust` plugin) with zero error diagnostics
//! and zero `Type::Error` expressions, and executed end-to-end on the real CPU Cranelift JIT
//! pipeline against its recorded `+++ text stdout` and exit/stderr contract.

use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{HirExpression, HirExpressionKind, HirStatement, HirStatementKind};
use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{Config, LocalePackLoader};
use radix_module::locale::LocalePack;
use radix_module::services::{DiagnosticMode, emit_portable_hir_document_with_host_float_widen};
use radix_types::{Primitive, Type, TypeTable};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const CHANNEL_FAULT_CASES: &[(&str, bool)] = &[
    (
        "behavior/sermo-fault/channel-failure-is-converted-to-the-declared-fault/main.fab",
        true,
    ),
    (
        "behavior/sermo-fault/channel-failure-without-a-failable-channel-traps/main.fab",
        false,
    ),
    (
        "behavior/sermo-fault/failable-row-error-is-the-propagated-fault/main.fab",
        true,
    ),
    (
        "behavior/sermo-fault/failable-row-success-value-is-the-propagated-fault/main.fab",
        true,
    ),
    (
        "behavior/sermo-fault/generic-channel-failure-is-converted-to-the-declared-fault/main.fab",
        true,
    ),
    (
        "behavior/sermo-fault/generic-channel-success-returns-the-value-through-the-failable-channel/main.fab",
        true,
    ),
];

const E0308_C7D8_CASES: &[&str] = &[
    "reference/conversio/json/genus-decode-primitive-kinds.fab",
    "reference/conversio/json/genus-decode-wrong-kind.fab",
    "reference/conversio/json/genus-decode.fab",
    "reference/conversio/ordo-conversio/ordo-conversio.fab",
    "reference/conversio/regex/regex-carrier.fab",
    "reference/conversio/regex/regex-compile.fab",
    "reference/conversio/u64-parse/u64-parse.fab",
    "reference/conversio/valor-collection-defaults/valor-genus-collections.fab",
    "reference/conversio/valor/valor-boxing.fab",
    "reference/conversio/valor/valor-composita-tags.fab",
    "reference/conversio/valor/valor-composita.fab",
    "reference/conversio/valor/valor-genus.fab",
    "reference/conversio/valor/valor-numerus-width.fab",
    "reference/conversio/valor/valor-scalaria.fab",
    "reference/conversio/valor/valor-tensor.fab",
    "reference/conversio/via/via-hint.fab",
    "reference/display/bits/bits-display-la.fab",
    "reference/display/bits/bits-display-optional-la.fab",
    "reference/display/bits/bits-display-optional.fab",
    "reference/display/bits/bits-display.fab",
    "reference/endpoint/ad/sermo-recovery-region.fab",
    "reference/exemplum/matrix/copy-on-assign.fab",
    "reference/exemplum/placement-execution-v1/placement-execution-v1.fab",
    "reference/exemplum/vector/copy-on-assign.fab",
    "reference/exemplum/vector/lanes-main.fab",
    "reference/exemplum/vector/swizzle-main.fab",
    "reference/existing-home/argumenta/argumenta-raw-la.fab",
    "reference/existing-home/argumenta/argumenta-raw.fab",
    "reference/existing-home/ascii/ascii.fab",
    "reference/existing-home/block-string/block-string.fab",
    "reference/existing-home/copia/filter-map.fab",
    "reference/existing-home/iuncta/optional-tuple.fab",
    "reference/existing-home/iuncta/tuple-record-sized-literal.fab",
    "reference/existing-home/lista/elementwise-comparison-la.fab",
    "reference/existing-home/lista/elementwise-comparison.fab",
    "reference/existing-home/lista/elementwise-operators.fab",
    "reference/existing-home/lista/literal-reuse.fab",
    "reference/existing-home/lista/optional-literal.fab",
    "reference/existing-home/lista/range-index.fab",
    "reference/existing-home/lista/reads-three-ways-la.fab",
    "reference/existing-home/lista/reads-three-ways.fab",
    "reference/existing-home/metior/methodi-accessus.fab",
    "reference/existing-home/named-holes/named-holes.fab",
    "reference/existing-home/ordina/ordina-clavis.fab",
    "reference/existing-home/scriptum/template-float-holes.fab",
    "reference/existing-home/scriptum/template-mixed-holes.fab",
    "reference/existing-home/scriptum/template-repeated-hole.fab",
    "reference/existing-home/string/textus.fab",
    "reference/existing-home/sum-empty-float/sum-empty-float.fab",
    "reference/existing-home/summa/methodi-functionales.fab",
    "reference/existing-home/tabula/reads-map.fab",
    "reference/existing-home/valor/literal.fab",
    "reference/feature/await-name-hole/await-name-hole.fab",
    "reference/feature/discerne-multi-subject/multi-subject.fab",
    "reference/feature/discerne-or-pattern/or-pattern.fab",
    "reference/feature/discerne-type-patterns/type-patterns.fab",
    "reference/feature/discerne/payload-alias.fab",
    "reference/feature/discerne/variant-alias.fab",
    "reference/feature/elige-negative-patterns/negative-patterns.fab",
    "reference/feature/float-param/scale-roundtrip.fab",
];

const CHILD_ENV: &str = "FABER_CHANNEL_FAULT_E0308_CASE";
const STDOUT_SENTINEL: &str = "--- faber-channel-fault-e0308-stdout ---\n";

#[derive(Default)]
struct CaseExpect {
    args: Vec<String>,
    exit: Option<i32>,
    exit_nonzero: bool,
    stderr_contains: Option<String>,
    stdout: Option<String>,
}

fn corpus_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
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
        if let Some(case_table) = parsed.get("case").and_then(toml::Value::as_table) {
            if let Some(args) = case_table.get("args").and_then(toml::Value::as_array) {
                expect.args = args
                    .iter()
                    .map(|val| {
                        val.as_str()
                            .unwrap_or_else(|| panic!("{case}: case.args entries must be strings"))
                            .to_owned()
                    })
                    .collect();
            }
            if let Some(table) = case_table.get("expect").and_then(toml::Value::as_table) {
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
    }
    expect.stdout = extract_section(source, "+++ text stdout").map(str::to_owned);
    expect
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

fn emit_and_load(case: &str, source: &str) -> radix_hir_fhir::loaded::LoadedUnit {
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
    .unwrap_or_else(|diagnostics| panic!("{case}: portable HIR emit failed: {diagnostics:?}"));
    assert!(
        !output.diagnostics.iter().any(Diagnostic::is_error),
        "{case}: unexpected error diagnostics: {:?}",
        output.diagnostics
    );
    radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text))
        .unwrap_or_else(|error| panic!("{case}: load_sexp failed: {error:?}"))
}

struct BodyReturnValueFinder<'a> {
    types: &'a TypeTable,
    found_value_return: bool,
}

impl HirVisitor for BodyReturnValueFinder<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Return(Some(expr)) = &stmt.kind
            && let Some(ty) = expr.ty
            && !matches!(
                self.types.get(ty),
                Type::Error | Type::Primitive(Primitive::Never | Primitive::Void)
            )
        {
            self.found_value_return = true;
        }
        walk_stmt(self, stmt);
    }
}

struct HirHealthVisitor<'a> {
    types: &'a TypeTable,
    error_typed: usize,
    never_handled_with_value_return: usize,
}

impl HirVisitor for HirHealthVisitor<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            if matches!(self.types.get(ty), Type::Error) {
                self.error_typed += 1;
            }
            if let HirExpressionKind::Handled { body, .. } = &expr.kind
                && matches!(self.types.get(ty), Type::Primitive(Primitive::Never))
            {
                let mut finder = BodyReturnValueFinder {
                    types: self.types,
                    found_value_return: false,
                };
                walk_block(&mut finder, body);
                if finder.found_value_return {
                    self.never_handled_with_value_return += 1;
                }
            }
        }
        walk_expr(self, expr);
    }
}

fn verify_portable_hir(case: &str, source: &str) -> usize {
    let unit = emit_and_load(case, source);
    let mut visitor = HirHealthVisitor {
        types: &unit.types,
        error_typed: 0,
        never_handled_with_value_return: 0,
    };
    visitor.visit_program(&unit.artifact.hir);
    assert_eq!(
        visitor.error_typed, 0,
        "{case}: decoded portable HIR must contain zero Type::Error expressions"
    );
    visitor.never_handled_with_value_return
}

fn run_single_case_in_child(case: &str) {
    let path = corpus_root().join(case);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    let expect = parse_case_expect(case, &source);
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
        &expect.args,
        None,
        DiagnosticMode::Normal,
    );
    panic!("{case}: cmd_run_clif_jit returned without exiting");
}

fn verify_runnable_case(test_name: &str, case: &str, expect: &CaseExpect) {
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

/// Every `corpus/behavior/sermo-fault/` case emits clean portable HIR (preserving `Never`-typed
/// `Handled` returning-both-arms value shapes for the conversion rows) and executes on CPU
/// Cranelift JIT matching its recorded `+++ text stdout` and exit contract.
#[test]
fn channel_fault_behavior_cases_execute_and_emit_clean_hir() {
    if let Ok(case) = std::env::var(CHILD_ENV) {
        run_single_case_in_child(&case);
        return;
    }

    assert_eq!(CHANNEL_FAULT_CASES.len(), 6);
    for &(case, expects_value_returning_handled) in CHANNEL_FAULT_CASES {
        let path = corpus_root().join(case);
        let source =
            fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
        let handled_count = verify_portable_hir(case, &source);
        if expects_value_returning_handled {
            assert!(
                handled_count >= 1,
                "{case}: expected at least one Never-typed Handled expression returning a value, got {handled_count}"
            );
        }
        let expect = parse_case_expect(case, &source);
        verify_runnable_case(
            "channel_fault_behavior_cases_execute_and_emit_clean_hir",
            case,
            &expect,
        );
    }
}

/// All 60 `corpus/reference/` cases observed failing with Rust `E0308` at `c7d8db62c4` prepare
/// cleanly through `+++ sexp hir` / `load_sexp` with zero `Type::Error` expressions and execute
/// on CPU Cranelift JIT matching their recorded `+++ text stdout`, args, and exit/stderr contracts.
#[test]
fn all_60_c7d8db62c4_e0308_cases_emit_clean_hir_and_preserve_behavior() {
    if let Ok(case) = std::env::var(CHILD_ENV) {
        run_single_case_in_child(&case);
        return;
    }

    assert_eq!(E0308_C7D8_CASES.len(), 60);
    let next = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                let next = &next;
                let completed = &completed;
                scope.spawn(move || {
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= E0308_C7D8_CASES.len() {
                            break;
                        }
                        let case = E0308_C7D8_CASES[idx];
                        let path = corpus_root().join(case);
                        let source = fs::read_to_string(&path)
                            .unwrap_or_else(|error| panic!("read {path:?}: {error}"));
                        verify_portable_hir(case, &source);
                        let expect = parse_case_expect(case, &source);
                        verify_runnable_case(
                            "all_60_c7d8db62c4_e0308_cases_emit_clean_hir_and_preserve_behavior",
                            case,
                            &expect,
                        );
                        completed.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("case worker panicked");
        }
    });
    assert_eq!(completed.load(Ordering::Relaxed), 60);
}
