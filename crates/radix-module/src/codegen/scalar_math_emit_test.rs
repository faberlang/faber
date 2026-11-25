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
use crate::{Compiler, Config, Output};

fn source(function: &str, ty: &str) -> String {
    format!("functio lifted({ty} x) → {ty} {{\n    redde x.{function}()\n}}\nincipit {{\n}}\n")
}

fn compile(target: Target, source: &str) -> crate::CompileResult {
    Compiler::new(Config::default().with_latin_locale().with_target(target)).compile_str("scalar_math.fab", source)
}

fn failure_diagnostics(target: Target, source: &str) -> Vec<crate::Diagnostic> {
    let result = compile(target, source);
    assert!(result.output.is_none(), "expected fail-closed for {target:?}");
    result.diagnostics
}

fn has_args(diagnostics: &[crate::Diagnostic], expected: &[(&str, &str)]) -> bool {
    diagnostics.iter().any(|d| {
        expected.iter().all(|(name, value)| {
            d.args
                .iter()
                .any(|arg| arg.name == *name && arg.value == *value)
        })
    })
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
            has_args(&diagnostics, &[("issue", "haskell_target_scalar_math_unsupported_not_yet")]),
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
        assert!(
            out.code.contains(&format!("x.{}()", function.name())),
            "{}:\n{}",
            function.name(),
            out.code
        );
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
        assert!(
            out.code
                .contains(&format!("((p_x as f64).{}() as f32)", function.name())),
            "{}:\n{}",
            function.name(),
            out.code
        );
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
