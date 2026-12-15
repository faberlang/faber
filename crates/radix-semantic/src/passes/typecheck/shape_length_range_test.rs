//! Bounded length facts in tensor shape slots and their implicit assignability.

use crate::test_support::{analyze_source_la, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;

fn assert_id(source: &str, expected: DiagnosticId) {
    assert_rejects_with_id_la(source, expected);
}

#[test]
fn bounded_length_shape_signatures_are_carried() {
    let fixture = analyze_source_la(
        "functio shapes<magnitudo R>(tensor<f32, [R, 1 … ∞]> a, tensor<f32, [_, 1 … ∞]> b, tensor<f32, [_, _]> c) → vacuum {}",
    );
    assert!(fixture.result.is_ok(), "{:?}", fixture.result.diagnostics);
}

#[test]
fn literal_extent_inside_tensor_length_range_fits_implicitly() {
    let fixture = analyze_source_la(
        "functio consume(tensor<f32, [_, 1 … ∞]> value) → vacuum {}\n\
         functio caller(tensor<f32, [3, 4]> value) → vacuum { consume(value) }",
    );
    assert!(fixture.result.is_ok(), "{:?}", fixture.result.diagnostics);
}

#[test]
fn bounded_shape_flows_to_inferred_destination_slots() {
    let fixture = analyze_source_la(
        "functio wildcard(tensor<f32, [_, _]> destination) → vacuum {}\n\
         functio forward(tensor<f32, [_, 1 … ∞]> bounded) → vacuum { wildcard(bounded) }",
    );
    assert!(fixture.result.is_ok(), "{:?}", fixture.result.diagnostics);
}

#[test]
fn unproven_or_out_of_range_extents_do_not_fit() {
    for (generic, source_shape) in [("", "[3, 0]"), ("", "[_, _]"), ("<magnitudo N>", "[3, N]")] {
        let source = format!(
            "functio consume(tensor<f32, [_, 1 … ∞]> value) → vacuum {{}}\n\
             functio caller{generic}(tensor<f32, {source_shape}> value) → vacuum {{ consume(value) }}"
        );
        let fixture = analyze_source_la(&source);
        assert!(
            !fixture.result.is_ok(),
            "unexpectedly accepted {source_shape}"
        );
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                matches!(
                    diagnostic.diagnostic_id,
                    Some(DiagnosticId::TensorShapeMismatch | DiagnosticId::IncompatibleTensorIndex)
                )
            }),
            "expected tensor-shape mismatch for {source_shape}, got {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn bounded_dimension_is_a_source_for_runtime_extent_slots_only() {
    let mut types = crate::TypeTable::new();
    let bounded = types.intern_index(crate::IndexExpr::LengthRange {
        min: 1,
        max: None,
        inclusive: true,
    });
    let runtime = types.intern_index(crate::IndexExpr::Runtime(
        crate::RuntimeExtentId::ScalarBinding(crate::DefId(1)),
    ));
    let mut substitutions = handroll::FxHashMap::default();
    let mut unifier = crate::index_unify::IndexUnifier::new(&mut types, &mut substitutions);
    assert!(unifier.unify(bounded, runtime).is_ok());
    assert!(unifier.unify(runtime, bounded).is_err());
}

#[test]
fn tensor_length_range_uses_list_range_bound_diagnostics() {
    for (range, id) in [
        ("R … ∞", DiagnosticId::RangedListBoundNotConstant),
        ("-1 … ∞", DiagnosticId::RangedListBoundNegative),
        ("4 ‥ 4", DiagnosticId::RangedListRangeEmpty),
    ] {
        let source = format!("functio bad(tensor<f32, [1, {range}]> value) → vacuum {{}}");
        assert_id(&source, id);
    }
}
