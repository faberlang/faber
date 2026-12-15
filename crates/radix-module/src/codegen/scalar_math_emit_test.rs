//! A2-LIFT G01: the built-in math functions as scalar float methods lower on
//! the MIR runner, Rust, TypeScript, Go, LLVM, S-expression, Swift and Python.
//! The Haskell leaf has no scalar math lowering and fails closed with a named
//! diagnostic, never an emitted `x.sqrt()` method call on a number. Python
//! maps each function onto the IEEE-safe `_faber_math` helper (NaN on a domain
//! miss, infinity on overflow, `-inf` for `ln(0)`/`log10(0)`). Swift maps each
//! function onto Foundation's free function. Rust maps every function onto the
//! std `f64` function (IEEE: NaN on a domain miss, infinity on overflow),
//! computing `f32` through `f64` as the runner does.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::test_support::diagnostic_arg_eq;
use crate::{Compiler, Config, Output};

fn source(function: &str, ty: &str) -> String {
    format!("functio lifted({ty} x) → {ty} {{\n    redde x.{function}()\n}}\nincipit {{\n}}\n")
}

fn compile(target: Target, source: &str) -> crate::CompileResult {
    Compiler::new(Config::default().with_latin_locale().with_target(target)).compile_str("scalar_math.fab", source)
}

fn has_codegen_not_yet(diagnostics: &[crate::Diagnostic], gap: &str) -> bool {
    diagnostics
        .iter()
        .any(|d| d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet) && diagnostic_arg_eq(d, "issue", gap))
}

/// The Rust backend's std `f64` method spelling: std has no `expm1`/`log1p`
/// method, so the emitter calls `exp_m1`/`ln_1p` (`intrinsics.rs`), matching
/// how the MIR runner computes the family in `f64`.
pub(crate) fn rust_name(function: radix_types::MirMathFunction) -> &'static str {
    match function {
        radix_types::MirMathFunction::Expm1 => "exp_m1",
        radix_types::MirMathFunction::Log1p => "ln_1p",
        radix_types::MirMathFunction::Sign => "signum",
        radix_types::MirMathFunction::Ceiling => "ceil",
        radix_types::MirMathFunction::Round => "round_ties_even",
        radix_types::MirMathFunction::Truncate => "trunc",
        other => other.name(),
    }
}

#[test]
fn typescript_lowers_lerp_scalar() {
    for (ty, body) in [
        ("f32", "Math.fround(__a + Math.fround(Math.fround(__b - __a) * __t))"),
        ("f64", "__a + (__b - __a) * __t"),
    ] {
        let source =
            format!("functio interp({ty} a, {ty} b, {ty} t) → {ty} {{\n    redde a.lerp(b, t)\n}}\nincipit {{\n}}\n");
        let result = compile(Target::HirTypeScript, &source);
        let Some(Output::TypeScript(out)) = result.output else {
            panic!("{ty}: {:?}", result.diagnostics);
        };
        assert!(out.code.contains(body), "{}", out.code);
        assert!(out.code.contains(")(p_a, p_b, p_t)"), "{}", out.code);
    }
}

#[test]
fn rust_emits_fused_fma_while_python_and_ts_fail_closed() {
    for ty in ["f64", "f32"] {
        let source =
            format!("functio fused({ty} a, {ty} b, {ty} c) → {ty} {{\n    redde a.fma(b, c)\n}}\nincipit {{\n}}\n");
        let rust = compile(Target::HirRust, &source);
        let Some(Output::Rust(rust_out)) = rust.output else {
            panic!("Rust {ty}: {:?}", rust.diagnostics);
        };
        assert!(rust_out.code.contains(".mul_add(p_b, p_c)"), "{}", rust_out.code);

        let py = compile(Target::HirPython, &source);
        assert!(py.output.is_none(), "Python must fail closed on {ty} fma");
        assert!(
            has_codegen_not_yet(&py.diagnostics, "python_fma_unsupported_not_yet"),
            "expected python_fma_unsupported_not_yet diagnostic, got {:?}",
            py.diagnostics
        );

        let ts = compile(Target::HirTypeScript, &source);
        assert!(ts.output.is_none(), "TypeScript must fail closed on {ty} fma");
        assert!(
            has_codegen_not_yet(&ts.diagnostics, "ts_fma_unsupported_not_yet"),
            "expected ts_fma_unsupported_not_yet diagnostic, got {:?}",
            ts.diagnostics
        );
    }
}

#[test]
fn typescript_lifts_equal_shape_tensor_lerp() {
    let source =
        "functio interp(tf64[3] a, tf64[3] b, tf64[3] t) → tf64[3] {\n    redde a.lerp(b, t)\n}\nincipit {\n}\n";
    let result = compile(Target::HirTypeScript, source);
    let Some(Output::TypeScript(out)) = result.output else {
        panic!("TS tensor lerp: {:?}", result.diagnostics);
    };
    assert!(out.code.contains("(__a0: any, __b0: any, __t0: any)"), "{}", out.code);
    assert!(out.code.contains(")(p_a, p_b, p_t)"), "{}", out.code);
}
