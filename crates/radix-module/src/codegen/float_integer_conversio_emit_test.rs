//! D1.11 / D11.8 emission pins: `fractus ↦ numerus<W>` truncates toward zero
//! and fails (never saturates or wraps natively) on NaN, ±Inf, or a truncation
//! outside `W`; `⊥` supplies the recovery. Every HIR backend that lowers the
//! row carries the runner's failure text.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

const MESSAGE: &str = "float to integer conversion out of range";

const SOURCE: &str = "
incipit {
    sit fractus d ← 300.0
    sit u8 r ← d ↦ u8 via trunc ⊥ 7
    nota r
    sit u8 t ← d ↦ u8 via trunc
    nota t
}
";

fn emit(target: Target) -> String {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "float-int.fab", SOURCE, ModuleCompileRequest::default());
    assert!(result.success(), "{target} compilation failed: {:?}", result.diagnostics);
    match result.output.expect("output") {
        crate::Output::Rust(out) => out.code,
        crate::Output::Go(out) => out.code,
        crate::Output::TypeScript(out) => out.code,
        crate::Output::Swift(out) => out.code,
        crate::Output::Python(out) => out.code,
        _ => panic!("unexpected output for {target}"),
    }
}

#[test]
fn rust_checks_float_truncation_and_honors_recovery() {
    let code = emit(Target::HirRust);
    assert!(code.contains("x0.is_finite()"), "{code}");
    assert!(code.contains("<u8 as TryFrom<i128>>::try_from(x0.trunc() as i128)"), "{code}");
    assert!(code.contains(".unwrap_or(7"), "{code}");
    assert!(
        code.contains("faber::trap::some(") && code.contains("faber::Trap::OutOfRange(\"float\", \"integer\")"),
        "{code}"
    );
    assert!(!code.contains("l_d as u8"), "no saturating `as` cast: {code}");
}

#[test]
fn go_checks_float_truncation_and_honors_recovery() {
    let code = emit(Target::HirGo);
    assert!(code.contains("math.Trunc(float64(l_d))"), "{code}");
    assert!(
        code.contains("math.IsNaN(v) || math.IsInf(v, 0) || v < 0.0 || v >= 256.0"),
        "{code}"
    );
    assert!(code.contains("{ return uint8(7) }; return uint8(v) }()"), "{code}");
    assert!(code.contains(&format!("panic(\"{MESSAGE}\")")), "{code}");
    assert!(code.contains("\"math\""), "{code}");
}

#[test]
fn ts_checks_float_truncation_and_honors_recovery() {
    let code = emit(Target::HirTypeScript);
    assert!(
        code.contains("!Number.isFinite(__v) || __v < 0 || __v >= 256) ? 7 : __v)(Math.trunc(l_d))"),
        "{code}"
    );
    // Every Faber-raised throw spells the `__faberRaise` helper and its class.
    assert!(code.contains(&format!("throw __faberRaise(\"{MESSAGE}\",70,false);")), "{code}");
}

#[test]
fn swift_checks_float_truncation_and_honors_recovery() {
    let code = emit(Target::HirSwift);
    assert!(
        code.contains("let t = v.rounded(.towardZero); guard t.isFinite, t >= 0.0, t < 256.0"),
        "{code}"
    );
    assert!(code.contains("else { return 7 }; return UInt8(t) })(l_d)"), "{code}");
    // The unrecovered failure is the runner's conversion fault: its wording
    // through `faberFail`, exit class 65 (a value could not be converted).
    assert!(code.contains(&format!("faberFail(\"{MESSAGE}\", 65)")), "{code}");
    assert!(!code.contains("fatalError("), "{code}");
    assert!(!code.contains("UInt8(l_d)"), "no trapping native initializer: {code}");
}

#[test]
fn python_checks_float_truncation_and_honors_recovery() {
    let code = emit(Target::HirPython);
    assert!(
        code.contains(
            "def _faber_float_int(value, lo, hi, recover, mode=None, _inf=float(\"inf\"), _ninf=float(\"-inf\")):"
        ),
        "{code}"
    );
    assert!(
        code.contains(
            "def _faber_float_int_trap(value, lo, hi, mode=None, _inf=float(\"inf\"), _ninf=float(\"-inf\")):"
        ),
        "{code}"
    );
    assert!(code.contains("_faber_float_int(l_d, 0, 255, lambda: 7, \"trunc\")"), "{code}");
    assert!(code.contains("_faber_float_int_trap(l_d, 0, 255, \"trunc\")"), "{code}");
    assert!(code.contains(&format!("raise FaberError(\"{MESSAGE}\")")), "{code}");
    assert!(code.contains("class FaberError(Exception):"), "{code}");
}

#[test]
#[ignore = "toolchain test: spawns python3"]
fn python_float_truncation_recovery_and_trap_run() {
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(emit(Target::HirPython))
        .output()
        .expect("python3");
    assert_eq!(output.status.code(), Some(65));
    assert_eq!(String::from_utf8_lossy(&output.stdout), "7\n");
    assert!(String::from_utf8_lossy(&output.stderr).contains(MESSAGE));
}
