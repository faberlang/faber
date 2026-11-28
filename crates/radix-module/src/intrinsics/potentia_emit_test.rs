//! F9 ruling 28 and unit pot2: float `potentia` is IEEE `pow` on every source
//! backend, and integer `potentia` traps on a negative exponent.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

const FLOAT_POW: &str = r"incipit {
    sit fractus b ← -8.0
    sit fractus r ← b.power(0.5)
    nota r
    nota 2.0.power(3.0)
}";

const FLOAT_LITERAL_POW: &str = r"incipit {
    sit fractus r ← 2.0.power(3.0)
    nota r
}";

fn compile(target: Target, source: &str) -> crate::Output {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default());
    assert!(result.success(), "compilation failed: {:?}", result.diagnostics);
    result.output.expect("output")
}

/// The `issue` diagnostic args a compile reports, for compile-reject pins.
fn issues(source: &str, target: Target) -> Vec<String> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default());
    result
        .diagnostics
        .iter()
        .flat_map(|diagnostic| {
            diagnostic
                .args
                .iter()
                .filter(|arg| arg.name == "issue")
                .map(|arg| arg.value.clone())
        })
        .collect()
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_float_power_is_foundation_pow() {
    let crate::Output::Swift(out) = compile(Target::HirSwift, FLOAT_POW) else {
        panic!("expected Swift output");
    };
    assert!(out.code.contains("pow(l_b, 0.5)"), "{}", out.code);
    assert!(out.code.contains("pow(2.0, 3.0)"), "{}", out.code);
    assert!(!out.code.contains(".power("), "{}", out.code);
    assert!(out.code.contains("import Foundation"), "pow needs Foundation:\n{}", out.code);
}

#[cfg(feature = "hir-python")]
#[test]
fn python_float_power_is_the_ieee_pow_helper() {
    let crate::Output::Python(out) = compile(Target::HirPython, FLOAT_POW) else {
        panic!("expected Python output");
    };
    assert!(out.code.contains("_faber_fpow(l_b, 0.5)"), "{}", out.code);
    assert!(!out.code.contains(".power("), "{}", out.code);
}

#[cfg(feature = "hir-go")]
#[test]
fn go_float_display_never_suffixes_a_non_finite_value() {
    let crate::Output::Go(out) = compile(Target::HirGo, FLOAT_POW) else {
        panic!("expected Go output");
    };
    let nan = out.code.find("s == \"NaN\"").expect("NaN guard");
    let suffix = out
        .code
        .find("if !strings.Contains(s, \".\")")
        .expect("whole-float branch");
    assert!(nan < suffix, "the guard precedes the whole-float suffix:\n{}", out.code);
    assert!(out.code.contains("s == \"+Inf\"") && out.code.contains("s == \"-Inf\""));
}

const INTEGER_POW: &str = r"functio minus() → numerus {
    redde -1
}

incipit {
    sit numerus base ← 2
    nota base.power(minus())
}";

#[cfg(feature = "hir-rust")]
#[test]
fn rust_integer_power_keeps_the_exact_trapping_helper() {
    let crate::Output::Rust(out) = compile(Target::HirRust, INTEGER_POW) else {
        panic!("expected Rust output");
    };
    // The integer policy: exact `i128` power through the runtime helper,
    // whose negative exponent traps (`integer power failed: negative
    // exponent`, runtime/rust/src/exact.rs) and whose result refits `i64`.
    assert!(
        out.code
            .contains("faber::exact::fit::<i64>(faber::exact::pow(l_base as i128, minus() as i128))"),
        "{}",
        out.code
    );
    assert!(!out.code.contains(".power("), "{}", out.code);
}

/// The float-power exemption (ruling 28) is float-receiver-only: integer,
/// ranged, saturating and modular receivers keep the failable-scalar-arith
/// refusal. Swift pins all four receiver policies at one emitter.
#[cfg(feature = "hir-swift")]
#[test]
fn swift_power_still_refuses_non_float_receivers() {
    for decl in [
        "sit numerus base ← 2",
        "sit u8 base ← 2",
        "sit saturatus<u8> base ← 2",
        "sit modulus<u8> base ← 2",
    ] {
        let source = format!("incipit {{\n    {decl}\n    sit numerus k ← 3\n    nota base.power(k)\n}}");
        let found = issues(&source, Target::HirSwift);
        assert!(
            found
                .iter()
                .any(|issue| issue == "swift_failable_scalar_arith_unsupported_not_yet"),
            "{decl}: {found:?}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_float_power_is_the_ieee_powf_helper() {
    let crate::Output::Rust(out) = compile(Target::HirRust, FLOAT_POW) else {
        panic!("expected Rust output");
    };
    // The float policy (ruling 28): IEEE `powf`, infallible, so no trap
    // channel wraps the call — only the plain `Ok` carrier of a fallible
    // expression position.
    assert!(out.code.contains("Ok::<_, String>(t0.powf(t1))"), "{}", out.code);
    assert!(out.code.contains("Ok::<_, String>(t2.powf(t3))"), "{}", out.code);
    assert!(!out.code.contains(".power("), "{}", out.code);
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_integer_power_traps_through_the_panic_intrinsic() {
    let crate::Output::Sexp(out) = compile(Target::MirSexp, INTEGER_POW) else {
        panic!("expected sexp output");
    };
    assert!(
        out.code.contains("integer power failed: negative exponent"),
        "the negative-exponent trap carries its message:\n{}",
        out.code
    );
}

#[cfg(feature = "mir-llvm")]
#[test]
fn llvm_integer_power_carries_the_trap_message() {
    let crate::Output::LlvmText(out) = compile(Target::MirLlvm, INTEGER_POW) else {
        panic!("expected LLVM output");
    };
    assert!(out.code.contains("integer power failed: negative exponent"), "{}", out.code);
}

#[cfg(feature = "mir-wasm")]
#[test]
fn wasm_integer_power_carries_the_trap_message() {
    let crate::Output::WasmText(out) = compile(Target::MirWasm, INTEGER_POW) else {
        panic!("expected wasm output");
    };
    assert!(out.code.contains("integer power failed: negative exponent"), "{}", out.code);
}

#[cfg(feature = "hir-ts")]
#[test]
fn ts_float_literal_receiver_is_parenthesized() {
    let crate::Output::TypeScript(out) = compile(Target::HirTypeScript, FLOAT_LITERAL_POW) else {
        panic!("expected TypeScript output");
    };
    assert!(
        !out.code.contains("2.power(") && !out.code.contains("2.0.power("),
        "a numeric literal receiver needs parentheses:\n{}",
        out.code
    );
}
