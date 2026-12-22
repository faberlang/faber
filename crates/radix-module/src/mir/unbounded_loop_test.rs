#![cfg(feature = "private-tests")]
//! End-to-end MIR/CLIF JIT, reject-corpus, Faber roundtrip, and target-gate
//! verification for host unbounded loops (`for ∞`, `for range start ‥ ∞`).

use crate::Output;
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};

fn strip_stdout_section(fixture: &str) -> (String, String) {
    let (head, rest) = fixture
        .split_once("+++ faber\n")
        .expect("fixture has faber section");
    let (body, expected) = match rest.split_once("+++ text stdout\n") {
        Some((body, expected)) => (body, expected.trim().to_owned()),
        None => (rest, String::new()),
    };
    (format!("{head}+++ faber\n{body}"), expected)
}

#[cfg(feature = "mir-clif")]
fn run_clif_jit(source: &str) -> (i32, Vec<String>, Vec<String>) {
    use std::ffi::c_void;
    use std::sync::Mutex;

    static LOCK: Mutex<()> = Mutex::new(());
    static TRAPS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static UNSUPPORTED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let _guard = LOCK.lock().unwrap();

    extern "C" fn boundary(_: *const c_void) {}
    extern "C" fn tokens(
        _: *const c_void,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
    ) {
    }
    unsafe extern "C" fn trap(suffix: *const u8, length: i64) {
        // SAFETY: the runtime hands a live suffix slice; the test records its text.
        let text = unsafe { std::slice::from_raw_parts(suffix, length.max(0) as usize) };
        TRAPS
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(text).into_owned());
    }
    unsafe extern "C" fn print_int(arena: *mut Vec<String>, _: i32, value: i64) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(value.to_string());
    }
    unsafe extern "C" fn unsupported() {
        UNSUPPORTED.lock().unwrap().push("runtime symbol");
    }

    TRAPS.lock().unwrap().clear();
    UNSUPPORTED.lock().unwrap().clear();
    let symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| {
            (
                symbol.name,
                match symbol.name {
                    "__faber_clif_v1_call_enter" | "__faber_clif_v1_call_leave" => boundary as *const u8,
                    "__faber_clif_v1_set_display_tokens" => tokens as *const u8,
                    "__faber_clif_v1_print_i64" => print_int as *const u8,
                    "__faber_clif_v1_trap" => trap as *const u8,
                    _ => unsupported as *const u8,
                },
            )
        })
        .collect();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let result = compile(&session, "unbounded-loop.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "clif compile failed: {:?}", result.diagnostics);
    let Some(Output::ClifJit(output)) = result.output else {
        panic!("expected ClifJit output");
    };
    let mut printed = Vec::<String>::new();
    // SAFETY: the JIT image stays alive and callbacks write into this live vector.
    let status = unsafe { (output.program.incipit())((&raw mut printed).cast()) };
    assert!(
        UNSUPPORTED.lock().unwrap().is_empty(),
        "unexpected runtime symbol calls: {:?}",
        UNSUPPORTED.lock().unwrap()
    );
    let traps = TRAPS.lock().unwrap().clone();
    (status, printed, traps)
}

#[cfg(feature = "mir-clif")]
#[test]
fn unbounded_loop_corpus_executes_under_clif_jit() {
    let path = format!(
        "{}/../../corpus/reference/concept/unbounded-loop-en/unbounded-loop-en.fab",
        env!("CARGO_MANIFEST_DIR")
    );
    let fixture = std::fs::read_to_string(&path).expect("unbounded-loop-en.fab unreadable");
    let (source, expected) = strip_stdout_section(&fixture);
    let (status, printed, traps) = run_clif_jit(&source);
    assert_eq!(status, 0);
    assert!(traps.is_empty(), "unexpected traps: {traps:?}");
    assert_eq!(printed.join("\n"), expected);
}

#[test]
fn unbounded_loop_dynamic_step_lowers_positive_step_trap_in_mir() {
    let source = r#"+++ toml
locale = "en"
+++ faber
fn bad_step() → signed {
    return 0
}
main {
    for ∞ step bad_step() let i {
        print i
        break
    }
}
"#;
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let unit = crate::driver::analyze_source(
        &session,
        "unbounded-step-trap.fab",
        source,
        crate::driver::AnalyzeRequest::default(),
    )
    .expect("source analyzes");
    let lowered = crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
        .expect("MIR lowers");
    let dumped = crate::mir::dump_program(lowered.validated.program());
    assert!(
        dumped.contains("runtime panic(") && dumped.contains("unreachable"),
        "expected positive step panic guard in MIR:\n{dumped}"
    );
    let has_step_message = lowered.validated.program().functions.iter().any(|func| {
        func.blocks.iter().any(|block| {
            block.statements.iter().any(|stmt| {
                matches!(
                    &stmt.kind,
                    radix_mir::MirStatementKind::RuntimeCall { call, .. }
                        if call.args.iter().any(|arg| {
                            matches!(
                                arg,
                                radix_mir::MirOperand::Constant(radix_mir::MirConstant::String(sym))
                                    if lowered.interner.resolve(*sym) == "range step must be positive"
                            )
                        })
                )
            })
        })
    });
    assert!(
        has_step_message,
        "expected 'range step must be positive' panic operand in MIR:\n{dumped}"
    );
}

#[test]
fn unbounded_loop_reject_corpus_emits_expected_diagnostics() {
    let cases = [
        ("reject/unbounded-loop/kernel-reject.fab", DiagnosticId::KernelUnboundedLoop),
        (
            "reject/unbounded-loop/outside-loop-reject.fab",
            DiagnosticId::UnboundedRangeOutsideLoop,
        ),
        (
            "reject/unbounded-loop/inclusive-reject.fab",
            DiagnosticId::UnboundedRangeInclusiveRefused,
        ),
        (
            "reject/unbounded-loop/implied-infinity-reject.fab",
            DiagnosticId::ImpliedRangeInfinityRefused,
        ),
        (
            "reject/unbounded-loop/descending-end-reject.fab",
            DiagnosticId::UnboundedRangeDescendingEndRetired,
        ),
    ];
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    for (rel, expected_id) in cases {
        let path = format!("{}/../../corpus/reference/{rel}", env!("CARGO_MANIFEST_DIR"));
        let source = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{rel} unreadable"));
        let result = compile(&session, rel, &source, ModuleCompileRequest::default());
        assert!(!result.success(), "{rel} should fail compilation");
        if expected_id == DiagnosticId::UnboundedRangeDescendingEndRetired {
            assert_eq!(
                result
                    .diagnostics
                    .iter()
                    .filter(|d| d.diagnostic_id == Some(expected_id))
                    .count(),
                2,
                "both default and explicit steps must be rejected"
            );
        }
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected_id)),
            "{rel}: expected {expected_id:?}, got {:?}",
            result
                .diagnostics
                .iter()
                .map(|d| d.diagnostic_id)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn unbounded_loop_roundtrips_faber_and_refuses_secondary_targets() {
    let path = format!(
        "{}/../../corpus/reference/concept/unbounded-loop-en/unbounded-loop-en.fab",
        env!("CARGO_MANIFEST_DIR")
    );
    let fixture = std::fs::read_to_string(&path).expect("unbounded-loop-en.fab unreadable");
    let (source, _) = strip_stdout_section(&fixture);

    let faber_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let faber_res = compile(
        &faber_session,
        "unbounded-loop-en.fab",
        &source,
        ModuleCompileRequest::default(),
    );
    assert!(faber_res.success(), "faber emit failed: {:?}", faber_res.diagnostics);
    let Some(Output::Faber(out)) = faber_res.output else {
        panic!("expected Faber output");
    };
    assert!(out.code.contains("itera ∞ {"), "{}", out.code);
    assert!(out.code.contains("itera ∞ sit i {"), "{}", out.code);
    assert!(out.code.contains("itera ∞ per 2 sit i {"), "{}", out.code);
    assert!(out.code.contains("itera ab 5 ‥ ∞ sit i {"), "{}", out.code);

    let ts_session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let ts_source = "+++ toml\nlocale = \"en\"\n+++ faber\nmain { for ∞ { break } }\n";
    let ts_res = compile(
        &ts_session,
        "unbounded-loop-gate.fab",
        ts_source,
        ModuleCompileRequest::default(),
    );
    assert!(!ts_res.success(), "TypeScript target should refuse unbounded loops");
    assert!(
        ts_res
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnboundedRangeLoopTargetUnsupportedNotYet)),
        "expected UnboundedRangeLoopTargetUnsupportedNotYet, got {:?}",
        ts_res
            .diagnostics
            .iter()
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn unbounded_loop_retirement_preserves_infinite_type_bounds() {
    let path = format!(
        "{}/../../corpus/reference/operator-group/range/ranged-sugar-inf.fab",
        env!("CARGO_MANIFEST_DIR")
    );
    let source = std::fs::read_to_string(path).expect("ranged-sugar-inf.fab unreadable");
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let result = compile(&session, "ranged-sugar-inf.fab", &source, ModuleCompileRequest::default());
    assert!(
        result.success(),
        "infinite type bounds must remain valid: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn mixed_carrier_minmax_store_executes_clif_jit() {
    let fixture = include_str!("../../../../corpus/behavior/clamp/mixed-carrier-minmax-store/main.fab");
    let (source, expected) = strip_stdout_section(fixture);
    let (status, printed, traps) = run_clif_jit(&source);
    assert_eq!(status, 0);
    assert!(traps.is_empty(), "unexpected traps: {traps:?}");
    assert_eq!(printed.join("\n"), expected);
}

#[cfg(feature = "mir-clif")]
#[test]
fn unsigned_minmax_executes_clif_jit() {
    let fixture = include_str!("../../../../corpus/behavior/saturating-word-methods/u64-min-max-order/main.fab");
    let (source, expected) = strip_stdout_section(fixture);
    let (status, printed, traps) = run_clif_jit(&source);
    assert_eq!(status, 0);
    assert!(traps.is_empty(), "unexpected traps: {traps:?}");
    assert_eq!(printed.join("\n"), expected);
}

#[cfg(feature = "mir-clif")]
#[test]
fn word_unsigned_call_flow_executes_clif_jit() {
    let fixture = include_str!("../../../../corpus/behavior/conversio-matrix/word-unsigned-call-flow/main.fab");
    let (source, expected) = strip_stdout_section(fixture);
    let (status, printed, traps) = run_clif_jit(&source);
    assert_eq!(status, 0);
    assert!(traps.is_empty(), "unexpected traps: {traps:?}");
    assert_eq!(printed.join("\n"), expected);
}

#[cfg(feature = "mir-clif")]
#[test]
fn fused_extrema_integer_stores_execute_clif_jit() {
    use std::ffi::c_void;
    use std::sync::Mutex;
    static PRINTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    unsafe extern "C" fn print_int(_: *const c_void, _: i32, value: i64) {
        PRINTED.lock().unwrap().push(value.to_string());
    }
    let fixture = include_str!("../../../../corpus/behavior/clamp/fused-extrema-integer-stores/main.fab");
    let (source, expected) = strip_stdout_section(fixture);
    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    for (name, address) in &mut symbols {
        if *name == "__faber_clif_v1_print_i64" {
            *address = print_int as *const u8;
        }
    }
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let result = compile(&session, "extrema.fab", &source, ModuleCompileRequest::default());
    assert!(result.success(), "compile failed: {:?}", result.diagnostics);
    let Some(Output::ClifJit(output)) = result.output else {
        panic!("no JIT image")
    };
    PRINTED.lock().unwrap().clear();
    let mut status = None;
    // SAFETY: the registered runtime provides a live arena for the JIT invocation.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((output.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
    assert_eq!(PRINTED.lock().unwrap().join("\n"), expected);
}

#[cfg(feature = "mir-clif")]
#[test]
fn fused_extrema_integer_store_traps_clif_jit() {
    const CHILD: &str = "RADIX_FUSED_EXTREMA_TRAP_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let fixture = match std::env::var(CHILD).as_deref() {
            Ok("narrow-high") => {
                include_str!("../../../../corpus/behavior/clamp/fused-narrow-extrema-store-traps/main.fab")
            }
            Ok("narrow-low") => {
                include_str!("../../../../corpus/behavior/clamp/fused-narrow-extrema-store-traps-low/main.fab")
            }
            Ok("unsigned") => {
                include_str!("../../../../corpus/behavior/clamp/fused-unsigned-extrema-store-traps/main.fab")
            }
            Ok("division") => {
                include_str!("../../../../corpus/behavior/range-loop/fused-division-store-traps/main.fab")
            }
            _ => include_str!("../../../../corpus/behavior/clamp/fused-extrema-integer-store-traps/main.fab"),
        };
        let (source, _) = strip_stdout_section(fixture);
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "extrema-trap.fab", &source, ModuleCompileRequest::default());
        assert!(result.success(), "compile failed: {:?}", result.diagnostics);
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    for (case, printed, error) in [
        (
            "wide",
            "20",
            "9223372036854775808 does not fit in `i64` (declaration of `result`)",
        ),
        ("narrow-high", "127", "128 does not fit in `i8` (declaration of `result`)"),
        ("narrow-low", "-128", "-129 does not fit in `i8` (declaration of `result`)"),
        ("unsigned", "1", "-1 does not fit in `u64` (declaration of `result`)"),
        ("division", "-4", "integer division failed"),
    ] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "mir::unbounded_loop_test::fused_extrema_integer_store_traps_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, case);
        let output = child.output().unwrap();
        assert_eq!(output.status.code(), Some(70), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .any(|line| line == printed),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(error),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
