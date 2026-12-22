//! Semantic typing, shape inference, bounds checking, and diagnostics tests for Tensor `.topk`.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::{
    analyze_ok_la, analyze_source_la, analyze_source_with_config, assert_rejects_with_id_la,
};
use radix_diagnostics::DiagnosticId;

#[test]
fn tensor_topk_accepts_ruled_shape_table_and_directions() {
    // 1. [5] + size 3 (omitted axis -> axis 0, default desc) -> iuncta<tensor<f32, [3]>, tensor<u32, [3]>>
    let _ = analyze_ok_la(
        "functio f(tensor<f32, [5]> x) → iuncta<tensor<f32, [3]>, tensor<u32, [3]>> {
            redde x.topk<magnitudo 3>()
        }",
    );

    // 2. [2, 5, 3] + size 2, via ascendens, axis 1 -> iuncta<tensor<f32, [2, 2, 3]>, tensor<u32, [2, 2, 3]>>
    let _ = analyze_ok_la(
        "functio f(tensor<f32, [2, 5, 3]> x) → iuncta<tensor<f32, [2, 2, 3]>, tensor<u32, [2, 2, 3]>> {
            redde x.topk<magnitudo 2, via ascendens>(axis 1)
        }",
    );

    // 3. Explicit via descendens, full extent K = N, leading/trailing axes, const size K
    let _ = analyze_ok_la(
        "fixum magnitudo K = 5
        functio f(tensor<i64, [2, 5]> x) → iuncta<tensor<i64, [2, 5]>, tensor<u32, [2, 5]>> {
            redde x.topk<magnitudo K, via descendens>(axis 1)
        }",
    );

    // 4. [0] + size 0 -> empty pair
    let _ = analyze_ok_la(
        "functio f(tensor<f32, [0]> x) → iuncta<tensor<f32, [0]>, tensor<u32, [0]>> {
            redde x.topk<magnitudo 0>()
        }",
    );

    // 5. [0, 5] + size 2, axis 1 -> zero unselected extent accepted when K <= selected extent
    let _ = analyze_ok_la(
        "functio f(tensor<f32, [0, 5]> x) → iuncta<tensor<f32, [0, 2]>, tensor<u32, [0, 2]>> {
            redde x.topk<magnitudo 2>(axis 1)
        }",
    );

    // 6. [M, 5] + size 2, axis 1 -> symbolic unselected extent M preserved
    let _ = analyze_ok_la(
        "functio f<magnitudo M>(tensor<f32, [M, 5]> x) → iuncta<tensor<f32, [M, 2]>, tensor<u32, [M, 2]>> {
            redde x.topk<magnitudo 2>(axis 1)
        }",
    );

    // 7. [M, 5] + size 0, axis 0 -> K = 0 does not require static selected extent
    let _ = analyze_ok_la(
        "functio f<magnitudo M>(tensor<f32, [M, 5]> x) → iuncta<tensor<f32, [0, 5]>, tensor<u32, [0, 5]>> {
            redde x.topk<magnitudo 0>(axis 0)
        }",
    );

    // 8. u32 coordinate boundary: extent 2^32 has largest coordinate u32::MAX -> valid!
    let _ = analyze_ok_la(
        "functio f(tensor<f32, [4294967296]> x) → iuncta<tensor<f32, [1]>, tensor<u32, [1]>> {
            redde x.topk<magnitudo 1>()
        }",
    );

    // 9. K = 0 skips u32 coordinate limit on oversized selected extent
    let _ = analyze_ok_la(
        "functio f(tensor<f32, [4294967297]> x) → iuncta<tensor<f32, [0]>, tensor<u32, [0]>> {
            redde x.topk<magnitudo 0>()
        }",
    );

    // 10. Destructuring [vals, idxs] preserves values-first tuple order and exact u32 index type
    let _ = analyze_ok_la(
        "functio f(tensor<u64, [4]> x) → tensor<u32, [2]> {
            sit [vals, idxs] ← x.topk<magnitudo 2>()
            sit tensor<u64, [2]> check_v ← vals
            sit tensor<u32, [2]> check_i ← idxs
            redde check_i
        }",
    );
}

#[test]
fn tensor_topk_rejects_invalid_generics_and_runtime_counts() {
    // Missing <size K>
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk() }",
        DiagnosticId::TensorTopkSizeRequired,
    );
    // List-style runtime count
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk(3) }",
        DiagnosticId::TensorTopkSizeRequired,
    );
    // Only policy generic without size K
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<via ascendens>() }",
        DiagnosticId::TensorTopkSizeRequired,
    );
    // Reordered <via ..., size K>
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<via ascendens, magnitudo 2>() }",
        DiagnosticId::TensorTopkGenericOrder,
    );
    // Excess / duplicated generics
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<magnitudo 2, via ascendens, via descendens>() }",
        DiagnosticId::TensorTopkGenericArity,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<magnitudo 2, magnitudo 3>() }",
        DiagnosticId::TensorTopkGenericArity,
    );
    // Non-size / non-scalar / unresolved runtime size
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<signatus>() }",
        DiagnosticId::TensorTopkSizeInvalid,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<magnitudo [2, 3]>() }",
        DiagnosticId::TensorTopkSizeInvalid,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x, signatus n) { sit _ p ← x.topk<magnitudo n>() }",
        DiagnosticId::GenericCallSizeShapeUnsupported,
    );
    // Unknown direction policy word
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<magnitudo 2, via bogus>() }",
        DiagnosticId::OrdinaPolicyInvalid,
    );
    // Swapped tuple return order [indices, values] fails typecheck
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) → iuncta<tensor<u32, [3]>, tensor<f32, [3]>> {
            redde x.topk<magnitudo 3>()
        }",
        DiagnosticId::ReturnTypeMismatch,
    );
}

#[test]
fn tensor_topk_rejects_invalid_axes_bounds_symbolic_extents_u32_overflow_and_elements() {
    // Omitted axis on higher-rank tensor
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [2, 5]> x) { sit _ p ← x.topk<magnitudo 2>() }",
        DiagnosticId::TensorTopkAxisRequired,
    );
    // Multiple axes
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [2, 5]> x) { sit _ p ← x.topk<magnitudo 2>(axis 0, axis 1) }",
        DiagnosticId::TensorTopkValueArity,
    );
    // Unmarked axis
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [2, 5]> x) { sit _ p ← x.topk<magnitudo 2>(1) }",
        DiagnosticId::AxisMarkerRequired,
    );
    // Dynamic axis
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [2, 5]> x, signatus a) { sit _ p ← x.topk<magnitudo 2>(axis a) }",
        DiagnosticId::IndexedAxisNotConstant,
    );
    // Negative and out-of-range axes
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [2, 5]> x) { sit _ p ← x.topk<magnitudo 2>(axis -1) }",
        DiagnosticId::AxisReductionOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [2, 5]> x) { sit _ p ← x.topk<magnitudo 2>(axis 2) }",
        DiagnosticId::AxisReductionOutOfRange,
    );
    // K > selected extent (including zero selected extent & zero unselected extent)
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ p ← x.topk<magnitudo 6>() }",
        DiagnosticId::TensorTopkCountExceedsExtent,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [0]> x) { sit _ p ← x.topk<magnitudo 1>() }",
        DiagnosticId::TensorTopkCountExceedsExtent,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [0, 5]> x) { sit _ p ← x.topk<magnitudo 6>(axis 1) }",
        DiagnosticId::TensorTopkCountExceedsExtent,
    );
    // Symbolic selected extent with positive K
    assert_rejects_with_id_la(
        "functio f<magnitudo M>(tensor<f32, [M, 5]> x) { sit _ p ← x.topk<magnitudo 2>(axis 0) }",
        DiagnosticId::TensorTopkExtentNotStatic,
    );
    // Selected extent > 2^32 (largest coordinate > u32::MAX)
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [4294967297]> x) { sit _ p ← x.topk<magnitudo 1>() }",
        DiagnosticId::TensorTopkIndexOverflow,
    );
    // Non-ordered element types
    assert_rejects_with_id_la(
        "functio f(tensor<bivalens, [4]> x) { sit _ p ← x.topk<magnitudo 2>() }",
        DiagnosticId::TensorTopkElementUnsupported,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<cf32, [4]> x) { sit _ p ← x.topk<magnitudo 2>() }",
        DiagnosticId::TensorTopkElementUnsupported,
    );
}

#[test]
fn tensor_topk_reject_corpus_cases_emit_expected_diagnostics() {
    let en_pack = LocalePack::from_toml_str(include_str!("../../../../../locale/en/pack.toml"))
        .expect("en locale pack loads");
    let en_case =
        include_str!("../../../../../corpus/behavior/tensor-topk-reject-bounds-en/main.fab")
            .split_once("+++ faber\n")
            .map(|(_, body)| body)
            .expect("en reject case has faber section");
    let mut en_cfg = PassConfig::for_checking();
    en_cfg.locale_pack = Some(en_pack);
    let en_unit = analyze_source_with_config(en_case, en_cfg);
    let en_errors: Vec<DiagnosticId> = en_unit
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect();
    assert_eq!(
        en_errors,
        vec![DiagnosticId::TensorTopkCountExceedsExtent],
        "got diagnostics: {:?}",
        en_unit.result.diagnostics
    );

    let la_case =
        include_str!("../../../../../corpus/behavior/tensor-topk-reject-order-la/main.fab")
            .split_once("+++ faber\n")
            .map(|(_, body)| body)
            .expect("la reject case has faber section");
    let la_unit = analyze_source_la(la_case);
    let la_errors: Vec<DiagnosticId> = la_unit
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect();
    assert_eq!(
        la_errors,
        vec![DiagnosticId::TensorTopkGenericOrder],
        "got diagnostics: {:?}",
        la_unit.result.diagnostics
    );
}

#[test]
fn tensor_argsort_shapes_directions_and_axis_validation() {
    for source in [
        "functio f(tensor<f32, [5]> x) → tensor<u32, [5]> { redde x.argsort() }",
        "functio f(tensor<i64, [2, 5, 3]> x) → tensor<u32, [2, 5, 3]> { redde x.argsort<via descendens>(axis 1) }",
        "functio f(tensor<f32, [0]> x) → tensor<u32, [0]> { redde x.argsort() }",
        "functio f<magnitudo M>(tensor<f32, [M, 5]> x) → tensor<u32, [M, 5]> { redde x.argsort(axis 1) }",
        "functio f<magnitudo M>(tensor<f32, [M]> x) → tensor<u32, [M]> { redde x.argsort() }",
        "functio f<magnitudo M, magnitudo N, magnitudo P>(tensor<f32, [M, N, P]> x) → tensor<u32, [M, N, P]> { redde x.argsort<via descendens>(axis 1) }",
    ] {
        let _ = analyze_ok_la(source);
    }
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [2, 5]> x) { sit _ y ← x.argsort(axis 2) }",
        DiagnosticId::AxisReductionOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f(tensor<f32, [5]> x) { sit _ y ← x.argsort<via bogus>() }",
        DiagnosticId::OrdinaPolicyInvalid,
    );
    for (source, diagnostic) in [
        (
            "functio f(tensor<f32, [2, 5]> x) { sit _ y ← x.argsort() }",
            DiagnosticId::TensorTopkAxisRequired,
        ),
        (
            "functio f(tensor<f32, [2, 5]> x) { sit _ y ← x.argsort(1) }",
            DiagnosticId::AxisMarkerRequired,
        ),
        (
            "functio f(tensor<f32, [2, 5]> x, signatus a) { sit _ y ← x.argsort(axis a) }",
            DiagnosticId::IndexedAxisNotConstant,
        ),
        (
            "functio f(tensor<f32, [2, 5]> x) { sit _ y ← x.argsort(axis -1) }",
            DiagnosticId::AxisReductionOutOfRange,
        ),
        (
            "functio f(tensor<f32, [4294967297]> x) { sit _ y ← x.argsort() }",
            DiagnosticId::TensorTopkIndexOverflow,
        ),
        (
            "functio f(tensor<bivalens, [4]> x) { sit _ y ← x.argsort() }",
            DiagnosticId::TensorTopkElementUnsupported,
        ),
    ] {
        assert_rejects_with_id_la(source, diagnostic);
    }
}
