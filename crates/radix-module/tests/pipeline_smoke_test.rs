//! End-to-end cross-crate integration tests.
//!
//! These tests validate that a Faber source program passes through the full
//! compilation pipeline (parse → analyze → MIR lower → backend emit) and
//! produces correct output for each backend.
//!
//! Backend toolchain checks (e.g. `llvm-as`, `naga`) are handled by the
//! `backend_smoke` module's smoke helpers; these tests assert structural
//! properties of the emitted output that do not require external tools.

#[cfg(feature = "mir-sexp")]
use radix_module::SexpOutput;
#[cfg(feature = "mir-wasm")]
use radix_module::WasmTextOutput;
#[cfg(any(feature = "mir-metal", feature = "mir-wasm", feature = "mir-sexp"))]
use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
#[cfg(any(feature = "mir-metal", feature = "mir-wasm", feature = "mir-sexp"))]
use radix_module::{Output, Target};

/// Simple Faber program: a function that adds two integers.
#[cfg(any(feature = "mir-wasm", feature = "mir-sexp"))]
const ADD_SOURCE: &str = r"
functio adde(i32 a, i32 b) → i32 {
    redde a + b
}
";

/// The native-only backends refuse the inferred i128 intermediate of numerus addition.
#[cfg(any(feature = "mir-wasm", feature = "mir-sexp"))]
const WIDE_ADD_SOURCE: &str = r"
functio adde(numerus a, numerus b) → numerus {
    redde a + b
}
";

#[cfg(any(feature = "mir-wasm", feature = "mir-sexp"))]
fn assert_wide_add_refused(target: Target, target_name: &str) {
    let session = Session::new(Config::default().with_target(target).with_latin_locale());
    let result = compile(&session, "smoke.fab", WIDE_ADD_SOURCE, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result.diagnostics.iter().any(|d| {
            d.code.as_deref() == Some("E1765")
                && [
                    ("issue", "wide_int_width_target_unsupported_not_yet"),
                    ("type", "i128"),
                    ("target", target_name),
                ]
                .iter()
                .all(|(name, value)| d.args.iter().any(|a| a.name == *name && a.value == *value))
        }),
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "mir-wasm")]
#[test]
fn wasm_wide_add_refuses_without_a_carrier() {
    assert_wide_add_refused(Target::MirWasm, "MirWasm");
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_wide_add_refuses_without_a_carrier() {
    assert_wide_add_refused(Target::MirSexp, "MirSexp");
}

// ── Wasm backend (lane: mir-wasm) ────────────────────────────────────────

#[cfg(feature = "mir-wasm")]
#[test]
fn wasm_text_emits_nonempty_output() {
    let session = Session::new(
        Config::default()
            .with_target(Target::MirWasm)
            .with_latin_locale(),
    );
    let result = compile(&session, "smoke.fab", ADD_SOURCE, ModuleCompileRequest::default());
    assert!(result.success(), "compile failed: {:?}", result.diagnostics);

    let Output::WasmText(WasmTextOutput { code }) = result.output.expect("WasmText output missing") else {
        panic!("expected WasmText output");
    };
    assert!(!code.is_empty(), "Wasm text output is empty");
}

#[cfg(feature = "mir-wasm")]
#[test]
fn wasm_text_contains_module() {
    let session = Session::new(
        Config::default()
            .with_target(Target::MirWasm)
            .with_latin_locale(),
    );
    let result = compile(&session, "smoke.fab", ADD_SOURCE, ModuleCompileRequest::default());
    assert!(result.success(), "compile failed: {:?}", result.diagnostics);

    let Output::WasmText(WasmTextOutput { code }) = result.output.expect("WasmText output missing") else {
        panic!("expected WasmText output");
    };
    assert!(
        code.contains("(module"),
        "Wasm text output should contain a module declaration:\n{code}"
    );
}

// ── S-expression backend (lane: mir-sexp) ─────────────────────────────────

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_text_emits_nonempty_output() {
    let session = Session::new(
        Config::default()
            .with_target(Target::MirSexp)
            .with_latin_locale(),
    );
    let result = compile(&session, "smoke.fab", ADD_SOURCE, ModuleCompileRequest::default());
    assert!(result.success(), "compile failed: {:?}", result.diagnostics);

    let Output::Sexp(SexpOutput { code }) = result.output.expect("Sexp output missing") else {
        panic!("expected Sexp output");
    };
    assert!(!code.is_empty(), "S-expression output is empty");
    assert!(
        code.contains("#lang racket"),
        "S-expression output should contain a Racket language declaration:\n{code}"
    );
}
