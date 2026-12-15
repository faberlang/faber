//! The store's float width reaches an unsized float literal receiver of a
//! float method, the way it reaches the operands of `2.0 * 3.0`: math has no
//! width until the store, and the store's type decides.

use crate::test_support;
use radix_types::MirMathFunction;

#[test]
fn every_scalar_function_of_a_literal_stores_into_f32_and_f64() {
    for function in MirMathFunction::SCALAR {
        let name = function.latin_name();
        for ty in ["f32", "f64"] {
            test_support::assert_accepts_la(&format!(
                "functio lit() → {ty} {{\n    sit {ty} y ← (8.0).{name}()\n    redde y\n}}"
            ));
        }
    }
}

#[test]
fn glyph_radicals_of_a_literal_store_into_f32() {
    for glyph in ["√", "∛", "∜"] {
        test_support::assert_accepts_la(&format!(
            "functio lit() → f32 {{\n    sit f32 y ← {glyph} 81.0\n    redde y\n}}"
        ));
    }
}

#[test]
fn a_typed_receiver_rounds_at_the_f32_store_without_being_reshaped() {
    // The receiver keeps its f64 width; the store rounds the f64 result into f32.
    test_support::assert_accepts_la(
        "functio lit(f64 x) → f32 {\n    sit f32 y ← x.cbrt()\n    redde y\n}",
    );
    test_support::assert_accepts_la(
        "functio lit() → f32 {\n    sit f64 x ← 8.0\n    sit f32 y ← x.cbrt()\n    redde y\n}",
    );
}

#[test]
fn a_typed_receiver_does_not_store_into_an_integer_cell() {
    test_support::assert_rejects_with_id_la(
        "functio lit(f64 x) → f32 {\n    sit i32 y ← x.cbrt()\n    redde y\n}",
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
}
