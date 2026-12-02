//! A2-LIFT (gap G01): the built-in math functions are methods on a scalar
//! float, the same set and Latin names the tensor lift (K5) applies per
//! element. `absolutum` was already a numeric method; the other seven
//! (`radix`, `exponentia`, `logarithmus`, `logarithmus_decimalis`, `sin`,
//! `cos`, `tan`) are float-only rows, so an integer receiver has no
//! such method.

use radix_diagnostics::DiagnosticId;
use radix_types::MirMathFunction;

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}\n{source}",
        result.diagnostics
    );
}

fn error_ids(source: &str) -> Vec<DiagnosticId> {
    crate::test_support::analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect()
}

#[test]
fn every_scalar_function_keeps_a_float_receiver_type() {
    for function in MirMathFunction::SCALAR {
        let name = function.latin_name();
        for ty in ["f32", "f64"] {
            accepts(&format!(
                "functio lifted({ty} x) → {ty} {{\n    redde x.{name}()\n}}"
            ));
        }
    }
}

#[test]
fn the_result_is_the_receiver_width_and_narrows_at_the_store() {
    // The operation retains its receiver width; the return store may narrow it.
    for function in MirMathFunction::SCALAR {
        let name = function.latin_name();
        accepts(&format!(
            "functio narrow(f64 x) → f32 {{\n    redde x.{name}()\n}}"
        ));
        accepts(&format!(
            "functio widen(f32 x) → f64 {{\n    redde x.{name}()\n}}"
        ));
    }
}

#[test]
fn an_integer_receiver_has_no_float_only_math_method() {
    for function in MirMathFunction::SCALAR {
        let name = function.latin_name();
        for ty in ["i32", "u8", "numerus"] {
            let ids = error_ids(&format!(
                "functio lifted({ty} x) → f64 {{\n    redde x.{name}()\n}}"
            ));
            assert!(
                ids.contains(&DiagnosticId::UnknownMethod),
                "{ty}.{name}: {ids:?}"
            );
        }
    }
}

#[test]
fn scalar_activations_accept_floats_and_reject_integers() {
    for method in ["gelu", "silu"] {
        for ty in [
            "f32",
            "f64",
            "f16",
            "bf16",
            "fractus",
            "exactus<f32>",
            "exactus<f64>",
            "saturatus<f32>",
            "fractus[5, 2]",
        ] {
            accepts(&format!(
                "functio act({ty} x) → {ty} {{\n    redde x.{method}()\n}}"
            ));
        }
        for ty in ["i32", "u8", "numerus"] {
            let ids = error_ids(&format!(
                "functio act({ty} x) → f64 {{\n    redde x.{method}()\n}}"
            ));
            assert!(
                ids.contains(&DiagnosticId::UnknownMethod),
                "{ty}.{method}: {ids:?}"
            );
        }
    }
}
