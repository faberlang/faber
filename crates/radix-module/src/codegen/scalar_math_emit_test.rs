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

#[cfg(any(feature = "hir-swift", feature = "hir-haskell"))]
fn failure_diagnostics(target: Target, source: &str) -> Vec<crate::Diagnostic> {
    let result = compile(target, source);
    assert!(result.output.is_none(), "expected fail-closed for {target:?}");
    result.diagnostics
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

#[cfg(feature = "hir-python")]
#[test]
fn python_lowers_every_function_through_the_ieee_helper() {
    for function in radix_types::MirMathFunction::SCALAR {
        for ty in ["f32", "f64"] {
            let result = compile(Target::HirPython, &source(function.latin_name(), ty));
            let Some(Output::Python(out)) = result.output else {
                panic!("python output for {}: {:?}", function.name(), result.diagnostics);
            };
            assert!(
                out.code
                    .contains(&format!("_faber_math(\"{}\", p_x)", function.name())),
                "{} {ty}:\n{}",
                function.name(),
                out.code
            );
        }
    }
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_lowers_every_function_to_the_foundation_free_function() {
    for function in radix_types::MirMathFunction::SCALAR {
        for ty in ["f32", "f64"] {
            // Foundation has no `expm1`/`log1p`; the backend refuses those two
            // by name rather than substituting `exp(x) - 1` or `log(1 + x)`.
            if matches!(
                function,
                radix_types::MirMathFunction::Expm1
                    | radix_types::MirMathFunction::Log1p
                    | radix_types::MirMathFunction::Rsqrt
            ) {
                let diagnostics = failure_diagnostics(Target::HirSwift, &source(function.latin_name(), ty));
                assert!(
                    has_codegen_not_yet(&diagnostics, "swift_scalar_math_unsupported_not_yet"),
                    "swift {ty} {}: {diagnostics:?}",
                    function.name()
                );
                continue;
            }
            let result = compile(Target::HirSwift, &source(function.latin_name(), ty));
            let Some(Output::Swift(out)) = result.output else {
                panic!("swift output for {}: {:?}", function.name(), result.diagnostics);
            };
            let expected = match function {
                radix_types::MirMathFunction::Ln => "log",
                other => other.name(),
            };
            assert!(
                out.code.contains(&format!("Foundation.{expected}(p_x)")),
                "{} {ty}:\n{}",
                function.name(),
                out.code
            );
            assert!(out.code.contains("import Foundation"), "{}", out.code);
        }
    }
}

#[cfg(feature = "hir-haskell")]
#[test]
fn haskell_fails_closed_for_every_function() {
    for function in radix_types::MirMathFunction::SCALAR {
        // Bare `float` so the Haskell leaf reaches the call: it rejects a sized
        // numeric in the signature before any body.
        let diagnostics = failure_diagnostics(Target::HirHaskell, &source(function.latin_name(), "fractus"));
        assert!(
            has_codegen_not_yet(&diagnostics, "haskell_target_scalar_math_unsupported_not_yet"),
            "Haskell {}: {diagnostics:?}",
            function.name()
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_f64_calls_the_std_function_directly() {
    for function in radix_types::MirMathFunction::SCALAR {
        let result = compile(Target::HirRust, &source(function.latin_name(), "f64"));
        let Some(Output::Rust(out)) = result.output else {
            panic!("rust output for {}: {:?}", function.name(), result.diagnostics);
        };
        let expected = if function == radix_types::MirMathFunction::Rsqrt {
            "(1.0 / (p_x.sqrt()))".to_owned()
        } else {
            format!("x.{}()", rust_name(function))
        };
        assert!(out.code.contains(&expected), "{}:\n{}", function.name(), out.code);
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_f32_computes_in_f64_and_rounds_back() {
    for function in radix_types::MirMathFunction::SCALAR {
        let result = compile(Target::HirRust, &source(function.latin_name(), "f32"));
        let Some(Output::Rust(out)) = result.output else {
            panic!("rust output for {}: {:?}", function.name(), result.diagnostics);
        };
        let expected = if function == radix_types::MirMathFunction::Rsqrt {
            "((1.0f64 / ((p_x as f64).sqrt())) as f32)".to_owned()
        } else {
            format!("((p_x as f64).{}() as f32)", rust_name(function))
        };
        assert!(out.code.contains(&expected), "{}:\n{}", function.name(), out.code);
        // The lifted math family's canonical keys are the standard math names
        // (operator ruling 2026-11-25), so the retired Latin spellings must
        // not reach the emitted code: a clean break, no alias.
        const RETIRED_LATIN_SPELLINGS: [&str; 6] = [
            "radix",
            "radix_cubica",
            "exponentia",
            "logarithmus",
            "logarithmus_decimalis",
            "absolutum",
        ];
        for retired in RETIRED_LATIN_SPELLINGS {
            assert!(!out.code.contains(&format!(".{retired}(")), "{retired}: {}", out.code);
        }
    }
}

/// `sigmoid` is not a `MirMathFunction`; each HIR emitter that lowers `silu`
/// expands the same stable `0.5 * (1 + tanh(x / 2))` identity, so no target
/// emits a carrier-level `.sigmoid()` on a number.
#[cfg(feature = "hir-rust")]
#[test]
fn rust_lowers_sigmoid_as_the_stable_tanh_identity() {
    for ty in ["f32", "f64"] {
        let result = compile(Target::HirRust, &source("sigmoid", ty));
        let Some(Output::Rust(out)) = result.output else {
            panic!("rust output for {ty}: {:?}", result.diagnostics);
        };
        assert!(out.code.contains(".tanh()"), "{ty}:\n{}", out.code);
        assert!(out.code.contains("0.5"), "{ty}:\n{}", out.code);
        assert!(!out.code.contains(".sigmoid("), "{ty}:\n{}", out.code);
    }
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_lowers_sigmoid_as_the_stable_tanh_identity() {
    for ty in ["f32", "f64"] {
        let result = compile(Target::HirTypeScript, &source("sigmoid", ty));
        let Some(Output::TypeScript(out)) = result.output else {
            panic!("typescript output for {ty}: {:?}", result.diagnostics);
        };
        assert!(out.code.contains("Math.tanh("), "{ty}:\n{}", out.code);
        assert!(out.code.contains("0.5"), "{ty}:\n{}", out.code);
        assert!(!out.code.contains(".sigmoid("), "{ty}:\n{}", out.code);
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_lowers_scalar_gelu_and_silu() {
    for (method, expected_fn) in [("gelu", ".tanh()"), ("silu", ".exp()")] {
        for ty in ["f32", "f64"] {
            let result = compile(Target::HirRust, &source(method, ty));
            let Some(Output::Rust(out)) = result.output else {
                panic!("rust output for {method}/{ty}: {:?}", result.diagnostics);
            };
            assert!(out.code.contains(expected_fn), "{method}/{ty}:\n{}", out.code);
            assert!(!out.code.contains(&format!(".{method}(")), "{method}/{ty}:\n{}", out.code);
            if ty == "f32" {
                assert!(out.code.contains("as f64"), "{method}/f32:\n{}", out.code);
                assert!(out.code.contains("as f32"), "{method}/f32:\n{}", out.code);
            }
        }
    }
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_lowers_scalar_gelu_and_silu() {
    for (method, expected_fn) in [("gelu", "Math.tanh("), ("silu", "Math.exp(")] {
        for ty in ["f32", "f64"] {
            let result = compile(Target::HirTypeScript, &source(method, ty));
            let Some(Output::TypeScript(out)) = result.output else {
                panic!("typescript output for {method}/{ty}: {:?}", result.diagnostics);
            };
            assert!(out.code.contains(expected_fn), "{method}/{ty}:\n{}", out.code);
            assert!(!out.code.contains(&format!(".{method}(")), "{method}/{ty}:\n{}", out.code);
            if ty == "f32" {
                assert!(out.code.contains("Math.fround("), "{method}/f32:\n{}", out.code);
            }
        }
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
