use super::*;

#[test]
fn tensor_shape_helpers_cover_valid_and_invalid_shapes() {
    assert!(tensor_dim_non_negative(0));
    assert!(!tensor_dim_non_negative(-1));

    assert_eq!(tensor_shape_element_count(&[]), Some(1));
    assert_eq!(tensor_shape_element_count(&[2, 0, 3]), Some(0));
    assert_eq!(tensor_shape_element_count(&[2, 3, 4]), Some(24));
    assert_eq!(tensor_shape_element_count(&[-1, 4]), None);
    assert_eq!(tensor_shape_element_count(&[i64::MAX, i64::MAX]), None);
}

#[test]
fn tensor_window_offset_checks_bounds_and_overflow() {
    assert_eq!(tensor_window_offset(&[4, 2, 3], 1, 2), Some(6));
    assert_eq!(tensor_window_offset(&[4, 2, 3], 4, 0), Some(24));
    assert_eq!(tensor_window_offset(&[4, 0, 3], 3, 1), Some(0));
    assert_eq!(tensor_window_offset(&[], 0, 0), None);
    assert_eq!(tensor_window_offset(&[4, 2], -1, 1), None);
    assert_eq!(tensor_window_offset(&[4, 2], 0, -1), None);
    assert_eq!(tensor_window_offset(&[4, 2], 3, 2), None);
    assert_eq!(tensor_window_offset(&[4, 2], i64::MAX, i64::MAX), None);
    assert_eq!(tensor_window_offset(&[4, -1], 0, 1), None);
    assert_eq!(tensor_window_offset(&[i64::MAX, i64::MAX], 0, 1), None);
}

#[test]
fn tensor_window_capacity_is_extent_times_row_stride() {
    // One row of a [4, 2] base: the window holds two cells even though six
    // cells of base remain behind it.
    assert_eq!(
        tensor_window_offset_and_capacity(&[4, 2], 1, 1),
        Some((2, 2))
    );
    // Two rows of a [4, 2, 3] base: twelve cells of a twenty-four-cell base.
    assert_eq!(
        tensor_window_offset_and_capacity(&[4, 2, 3], 1, 2),
        Some((6, 12))
    );
    // A rank-1 window's stride is one.
    assert_eq!(tensor_window_offset_and_capacity(&[4], 2, 2), Some((2, 2)));
    // An empty window at the end of the axis has no room for a source.
    assert_eq!(
        tensor_window_offset_and_capacity(&[4, 2], 4, 0),
        Some((8, 0))
    );
    // The whole axis is a valid window.
    assert_eq!(
        tensor_window_offset_and_capacity(&[4, 2], 0, 4),
        Some((0, 8))
    );
    // The invalid-window cases stay invalid.
    assert_eq!(tensor_window_offset_and_capacity(&[], 0, 0), None);
    assert_eq!(tensor_window_offset_and_capacity(&[4, 2], 3, 2), None);
    assert_eq!(tensor_window_offset_and_capacity(&[4, 2], -1, 1), None);
    assert_eq!(
        tensor_window_offset_and_capacity(&[i64::MAX, i64::MAX], 0, 1),
        None
    );
}

#[test]
fn tensor_flat_offset_checks_rank_bounds_and_row_major_order() {
    assert_eq!(tensor_flat_offset(&[], &[]), Some(0));
    assert_eq!(tensor_flat_offset(&[2, 3], &[1, 2]), Some(5));
    assert_eq!(tensor_flat_offset(&[2, 3], &[2, 0]), None);
    assert_eq!(tensor_flat_offset(&[2, 3], &[0]), None);
    assert_eq!(tensor_flat_offset(&[2, 3], &[-1, 0]), None);
    assert_eq!(tensor_flat_offset(&[2, 0], &[0, 0]), None);
    assert_eq!(tensor_flat_offset(&[i64::MAX, i64::MAX], &[0, 0]), None);
}

#[test]
fn err_shape_constants_have_correct_text() {
    assert_eq!(
        ERR_NEGATIVE_DIM,
        "tensor shape dimension must be non-negative"
    );
    assert_eq!(ERR_NEGATIVE_INDEX, "tensor index must be non-negative");
    assert_eq!(
        ERR_NEGATIVE_SLICE,
        "tensor slice bounds must be non-negative"
    );
    assert_eq!(
        ERR_INVALID_SLICE_RANGE,
        "tensor slice end must be at least start"
    );
    assert_eq!(ERR_INDEX_OUT_OF_BOUNDS, "tensor index out of bounds");
    assert_eq!(ERR_ELEMENT_COUNT_OVERFLOW, "tensor element count overflow");
}

#[test]
fn lista_to_tensor_count_mismatch_uses_conversion_text() {
    assert_eq!(
        tensor_conversion_count_mismatch(4, 3),
        "tensor conversion expected 4 elements, got 3"
    );
}

#[test]
fn edge_resolution_error_is_method_neutral() {
    assert_eq!(
        ERR_TENSOR_EDGE_NOT_SHIFTED,
        "tensor edge resolution requires an unresolved shifted view"
    );
    assert!(!ERR_TENSOR_EDGE_NOT_SHIFTED.contains("limes"));
}

#[test]
fn err_forma_constants_have_correct_text() {
    assert_eq!(
        ERR_FORMA_RESHAPE_COUNT,
        "tensor reshape element count mismatch"
    );
    assert_eq!(
        ERR_FORMA_ELEMENT_COUNT,
        "tensor reshape element count mismatch"
    );
    assert_eq!(ERR_ACCIPE_INVALID_INDEX, "tensor get invalid index");
    assert_eq!(ERR_PONDE_INVALID_INDEX, "tensor set invalid index");
    assert_eq!(ERR_CREA_INVALID_SHAPE, "tensor create invalid shape");
    assert_eq!(
        ERR_SECTIO_INVALID_SLICE_BOUNDS,
        "tensor slice invalid bounds"
    );
}

#[test]
fn err_broadcast_and_matmul_constants_have_correct_text() {
    assert_eq!(ERR_BROADCAST_SHAPE, "tensor broadcast shape mismatch");
    assert_eq!(
        ERR_MATMUL_RECEIVER_RANK,
        "tensor matmul requires rank-2 tensor receiver"
    );
    assert_eq!(
        ERR_MATMUL_ARGUMENT_RANK,
        "tensor matmul requires rank-2 tensor argument"
    );
    assert_eq!(
        ERR_MATMUL_INNER_DIMENSION,
        "tensor matmul inner dimension mismatch"
    );
    assert_eq!(
        ERR_TRANSPOSE_RANK,
        "tensor transpose requires rank-2 tensor"
    );
}

#[test]
fn err_permute_constants_have_correct_text() {
    assert_eq!(
        ERR_PERMUTE_RANK,
        "tensor permute axis count must equal tensor rank"
    );
    assert_eq!(
        ERR_PERMUTE_NEGATIVE_AXIS,
        "tensor permute axis must be non-negative"
    );
    assert_eq!(
        ERR_PERMUTE_AXIS_OUT_OF_RANGE,
        "tensor permute axis out of range"
    );
    assert_eq!(
        ERR_PERMUTE_DUPLICATE_AXIS,
        "tensor permute axis must appear exactly once"
    );
}

#[test]
fn err_divide_constants_have_correct_text() {
    assert_eq!(
        ERR_DIVIDE_NON_FINITE_INPUT,
        "tensor division input must be finite"
    );
    assert_eq!(
        ERR_DIVIDE_ZERO_DENOMINATOR,
        "tensor division denominator must be non-zero"
    );
    assert_eq!(
        ERR_DIVIDE_NON_FINITE_RESULT,
        "tensor division result must be finite"
    );
}
