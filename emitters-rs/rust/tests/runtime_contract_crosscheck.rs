//! Cross-checks: the runtime contract's error constants and shape math equal the
//! copies the Rust backend emits (moved here from radix-runtime-contract so the
//! public contract crate does not depend on a private backend; Faber 2 A7).

/// All `ERR_*` constants match the `radix-hir-rust` third copy.
#[test]
fn err_shape_constants_match_codegen_copy() {
    assert_eq!(
        radix_runtime_contract::tensor::ERR_NEGATIVE_DIM,
        faber_emit_rust::runtime_contract_tensor::ERR_NEGATIVE_DIM
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_NEGATIVE_INDEX,
        faber_emit_rust::runtime_contract_tensor::ERR_NEGATIVE_INDEX
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_NEGATIVE_SLICE,
        faber_emit_rust::runtime_contract_tensor::ERR_NEGATIVE_SLICE
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_INVALID_SLICE_RANGE,
        faber_emit_rust::runtime_contract_tensor::ERR_INVALID_SLICE_RANGE
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_INDEX_OUT_OF_BOUNDS,
        faber_emit_rust::runtime_contract_tensor::ERR_INDEX_OUT_OF_BOUNDS
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_ELEMENT_COUNT_OVERFLOW,
        faber_emit_rust::runtime_contract_tensor::ERR_ELEMENT_COUNT_OVERFLOW
    );
}

#[test]
fn err_forma_constants_match_codegen_copy() {
    assert_eq!(
        radix_runtime_contract::tensor::ERR_FORMA_RESHAPE_COUNT,
        faber_emit_rust::runtime_contract_tensor::ERR_FORMA_RESHAPE_COUNT
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_FORMA_ELEMENT_COUNT,
        faber_emit_rust::runtime_contract_tensor::ERR_FORMA_ELEMENT_COUNT
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX,
        faber_emit_rust::runtime_contract_tensor::ERR_ACCIPE_INVALID_INDEX
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_PONDE_INVALID_INDEX,
        faber_emit_rust::runtime_contract_tensor::ERR_PONDE_INVALID_INDEX
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_CREA_INVALID_SHAPE,
        faber_emit_rust::runtime_contract_tensor::ERR_CREA_INVALID_SHAPE
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_SECTIO_INVALID_SLICE_BOUNDS,
        faber_emit_rust::runtime_contract_tensor::ERR_SECTIO_INVALID_SLICE_BOUNDS
    );
}

#[test]
fn err_broadcast_and_matmul_constants_match_codegen_copy() {
    assert_eq!(
        radix_runtime_contract::tensor::ERR_BROADCAST_SHAPE,
        faber_emit_rust::runtime_contract_tensor::ERR_BROADCAST_SHAPE
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_MATMUL_RECEIVER_RANK,
        faber_emit_rust::runtime_contract_tensor::ERR_MATMUL_RECEIVER_RANK
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_MATMUL_ARGUMENT_RANK,
        faber_emit_rust::runtime_contract_tensor::ERR_MATMUL_ARGUMENT_RANK
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_MATMUL_INNER_DIMENSION,
        faber_emit_rust::runtime_contract_tensor::ERR_MATMUL_INNER_DIMENSION
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_MATMUL_BATCH_DIMENSION,
        faber_emit_rust::runtime_contract_tensor::ERR_MATMUL_BATCH_DIMENSION
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TRANSPOSE_RANK,
        faber_emit_rust::runtime_contract_tensor::ERR_TRANSPOSE_RANK
    );
}

#[test]
fn err_tensor_edge_constants_match_codegen_copy() {
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_EDGE_NOT_SHIFTED,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_EDGE_NOT_SHIFTED
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_MATERIALIZE_UNRESOLVED,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_MATERIALIZE_UNRESOLVED
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_EDGE_POLICY_INVALID,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_EDGE_POLICY_INVALID
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_EDGE_RANK_MISMATCH,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_EDGE_RANK_MISMATCH
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_EDGE_READ_ONLY,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_EDGE_READ_ONLY
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL,
        faber_emit_rust::runtime_contract_tensor::ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL
    );
}

#[test]
fn err_permute_constants_match_codegen_copy() {
    assert_eq!(
        radix_runtime_contract::tensor::ERR_PERMUTE_RANK,
        faber_emit_rust::runtime_contract_tensor::ERR_PERMUTE_RANK
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_PERMUTE_NEGATIVE_AXIS,
        faber_emit_rust::runtime_contract_tensor::ERR_PERMUTE_NEGATIVE_AXIS
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_PERMUTE_AXIS_OUT_OF_RANGE,
        faber_emit_rust::runtime_contract_tensor::ERR_PERMUTE_AXIS_OUT_OF_RANGE
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_PERMUTE_DUPLICATE_AXIS,
        faber_emit_rust::runtime_contract_tensor::ERR_PERMUTE_DUPLICATE_AXIS
    );
}

#[test]
fn err_divide_constants_match_codegen_copy() {
    assert_eq!(
        radix_runtime_contract::tensor::ERR_DIVIDE_NON_FINITE_INPUT,
        faber_emit_rust::runtime_contract_tensor::ERR_DIVIDE_NON_FINITE_INPUT
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_DIVIDE_ZERO_DENOMINATOR,
        faber_emit_rust::runtime_contract_tensor::ERR_DIVIDE_ZERO_DENOMINATOR
    );
    assert_eq!(
        radix_runtime_contract::tensor::ERR_DIVIDE_NON_FINITE_RESULT,
        faber_emit_rust::runtime_contract_tensor::ERR_DIVIDE_NON_FINITE_RESULT
    );
}

/// Shape-math functions produce identical results across copies.
#[test]
fn shape_math_functions_match_codegen_copy() {
    let shapes: &[&[i64]] = &[&[2, 3], &[1], &[5, 4, 3], &[0], &[1, 0, 1]];
    for shape in shapes {
        let a = radix_runtime_contract::tensor::tensor_shape_element_count(shape);
        let b = faber_emit_rust::runtime_contract_tensor::tensor_shape_element_count(shape);
        assert_eq!(
            a, b,
            "tensor_shape_element_count mismatch for shape {shape:?}"
        );
    }
}

#[test]
fn flat_offset_matches_codegen_copy() {
    let cases: &[(&[i64], &[i64])] = &[
        (&[2, 3], &[0, 0]),
        (&[2, 3], &[1, 2]),
        (&[5], &[3]),
        (&[2, 3, 4], &[1, 1, 1]),
    ];
    for (shape, index) in cases {
        let a = radix_runtime_contract::tensor::tensor_flat_offset(shape, index);
        let b = faber_emit_rust::runtime_contract_tensor::tensor_flat_offset(shape, index);
        assert_eq!(
            a, b,
            "tensor_flat_offset mismatch for shape {shape:?}, index {index:?}"
        );
    }
}

#[test]
fn flat_offset_none_cases_match_codegen_copy() {
    assert_eq!(
        radix_runtime_contract::tensor::tensor_flat_offset(&[2, 3], &[0]),
        faber_emit_rust::runtime_contract_tensor::tensor_flat_offset(&[2, 3], &[0])
    );
    assert_eq!(
        radix_runtime_contract::tensor::tensor_flat_offset(&[-1, 3], &[0, 0]),
        faber_emit_rust::runtime_contract_tensor::tensor_flat_offset(&[-1, 3], &[0, 0])
    );
    assert_eq!(
        radix_runtime_contract::tensor::tensor_flat_offset(&[2, 3], &[2, 0]),
        faber_emit_rust::runtime_contract_tensor::tensor_flat_offset(&[2, 3], &[2, 0])
    );
}

/// Identity helper, pinned so the hir-rust copy cannot drift.
#[test]
fn dim_non_negative_matches_codegen_copy() {
    for value in [-1, 0, 1, 42] {
        assert_eq!(
            radix_runtime_contract::tensor::tensor_dim_non_negative(value),
            faber_emit_rust::runtime_contract_tensor::tensor_dim_non_negative(value),
            "tensor_dim_non_negative mismatch for {value}"
        );
    }
}

/// All `ERR_*` constants match the `radix-hir-rust` third copy.
#[test]
fn err_constants_match_codegen_copy() {
    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_NEGATIVE_DIM;
    assert_eq!(radix_runtime_contract::sparsa::ERR_NEGATIVE_DIM, codegen);

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_NEGATIVE_INDEX;
    assert_eq!(radix_runtime_contract::sparsa::ERR_NEGATIVE_INDEX, codegen);

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_INDEX_OUT_OF_BOUNDS;
    assert_eq!(
        radix_runtime_contract::sparsa::ERR_INDEX_OUT_OF_BOUNDS,
        codegen
    );

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_RANK_MISMATCH;
    assert_eq!(radix_runtime_contract::sparsa::ERR_RANK_MISMATCH, codegen);

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_NON_NULL_COUNT_OVERFLOW;
    assert_eq!(
        radix_runtime_contract::sparsa::ERR_NONNIHIL_COUNT_OVERFLOW,
        codegen
    );

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_ELEMENT_COUNT_OVERFLOW;
    assert_eq!(
        radix_runtime_contract::sparsa::ERR_ELEMENT_COUNT_OVERFLOW,
        codegen
    );

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_CONVERSION_RANK_MISMATCH;
    assert_eq!(
        radix_runtime_contract::sparsa::ERR_CONVERSIO_RANK_MISMATCH,
        codegen
    );

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_ACCIPE_INVALID_INDEX;
    assert_eq!(
        radix_runtime_contract::sparsa::ERR_ACCIPE_INVALID_INDEX,
        codegen
    );

    let codegen = faber_emit_rust::runtime_contract_sparsa::ERR_PONDE_INVALID_INDEX;
    assert_eq!(
        radix_runtime_contract::sparsa::ERR_PONDE_INVALID_INDEX,
        codegen
    );
}
