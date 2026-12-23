use super::{
    ERR_BROADCAST_SHAPE, ERR_CRUX_ENTROPIA_EMPTY_TENSOR, ERR_CRUX_ENTROPIA_NON_FINITE_INPUT,
    ERR_CRUX_ENTROPIA_RANK, ERR_CRUX_ENTROPIA_SHAPE_MISMATCH, ERR_CRUX_ENTROPIA_TARGET_NON_FINITE,
    ERR_CRUX_ENTROPIA_TARGET_RANGE, ERR_DIVIDE_NON_FINITE_INPUT, ERR_DIVIDE_NON_FINITE_RESULT,
    ERR_DIVIDE_ZERO_DENOMINATOR, ERR_ELEMENT_COUNT_OVERFLOW, ERR_EXP_NON_FINITE_INPUT,
    ERR_EXP_OVERFLOW, ERR_FORMA_LAYOUT_NOT_VIEWABLE, ERR_GATHER_ID_RANGE, ERR_GATHER_RECEIVER_RANK,
    ERR_GELU_NON_FINITE_INPUT, ERR_INDEX_OUT_OF_BOUNDS, ERR_INVALID_SLICE_RANGE,
    ERR_LAYERNORM_AXIS_OUT_OF_RANGE, ERR_LAYERNORM_BETA_NON_FINITE,
    ERR_LAYERNORM_BETA_SHAPE_MISMATCH, ERR_LAYERNORM_EMPTY_TENSOR, ERR_LAYERNORM_EPSILON_INVALID,
    ERR_LAYERNORM_GAMMA_NON_FINITE, ERR_LAYERNORM_GAMMA_SHAPE_MISMATCH,
    ERR_LAYERNORM_NON_FINITE_INPUT, ERR_LAYERNORM_RANK_TOO_HIGH, ERR_LOG_NON_FINITE_INPUT,
    ERR_LOG_NON_POSITIVE_INPUT, ERR_MATMUL_ARGUMENT_RANK, ERR_MATMUL_BATCH_DIMENSION,
    ERR_MATMUL_INNER_DIMENSION, ERR_MATMUL_RECEIVER_RANK, ERR_NEGATIVE_INDEX, ERR_NEGATIVE_SLICE,
    ERR_PERMUTE_AXIS_OUT_OF_RANGE, ERR_PERMUTE_DUPLICATE_AXIS, ERR_PERMUTE_NEGATIVE_AXIS,
    ERR_PERMUTE_RANK, ERR_RELU_NON_FINITE_INPUT, ERR_SECTIO_INVALID_SLICE_BOUNDS,
    ERR_SOFTMAX_EMPTY_TENSOR, ERR_SOFTMAX_NON_FINITE_INPUT, ERR_SOFTMAX_RANK,
    ERR_SQRT_NEGATIVE_INPUT, ERR_SQRT_NON_FINITE_INPUT, ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL,
    ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH, ERR_TENSOR_EDGE_POLICY_INVALID,
    ERR_TENSOR_EDGE_RANK_MISMATCH, ERR_TENSOR_EDGE_READ_ONLY, ERR_TENSOR_EDGE_UNRESOLVED_READ,
    ERR_TENSOR_MATERIALIZE_UNRESOLVED, ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED, ERR_TRANSPOSE_RANK,
    MatmulElement, SummaCarrier, Tensor, TensorEdgePolicy, admits_row_major_strides, flat_offset,
    flat_offset_checked, matmul_dense_float, matmul_float_pool_capacity,
    matmul_float_pool_threads_started, matmul_parallel_dense,
    matmul_parallel_product_is_large_enough, matmul_parallel_rows, matmul_parallel_rows_float,
    matmul_parallel_rows_pool_chunks_on_workers, matmul_parallel_worker_count, matmul_rows,
    matmul_rows_f32, matmul_rows_f64, planata_calls_on_this_thread,
    reset_planata_calls_on_this_thread, row_major_strides, tensor_flat_offset,
    tensor_shape_element_count, tensor_shape_has_element_count,
};
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

#[test]
fn rope_runtime_rotates_consecutive_and_half_split_pairs() {
    let input = Tensor::structa(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 6]).expect("input tensor");
    let table =
        Tensor::structa(vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &[1, 2, 3]).expect("rope table");

    let norm = input.rope(7, 4, &table).expect("norm RoPE");
    assert_eq!(
        norm.planata().expect("norm values"),
        [-2.0, 1.0, -4.0, 3.0, 5.0, 6.0]
    );

    let half = input.rope_half(7, 4, &table).expect("half RoPE");
    assert_eq!(
        half.planata().expect("half values"),
        [-3.0, -4.0, 1.0, 2.0, 5.0, 6.0]
    );
}

#[test]
fn rope_runtime_rejects_invalid_dimension_and_table_shape() {
    let input = Tensor::structa(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]).expect("input tensor");
    let table = Tensor::structa(vec![0.0, 0.0, 1.0], &[1, 1, 3]).expect("rope table");
    let mismatched_table = Tensor::structa(vec![0.0; 6], &[1, 2, 3]).expect("mismatched table");
    assert!(input.rope(0, 0, &table).is_err());
    assert!(input.rope(0, 3, &table).is_err());
    assert!(input.rope(0, 2, &mismatched_table).is_err());
}

#[test]
fn vacua_has_rank_zero() {
    let tensor: Tensor<f32> = Tensor::vacua();
    assert_eq!(tensor.rank(), 0);
    assert_eq!(tensor.longitudo(), 1);
    assert_eq!(tensor.element_count(), 1);
}

#[test]
fn crea_rejects_negative_shape_dimension() {
    let err = Tensor::<f32>::crea(&[-1, 0], 0.0).unwrap_err();
    assert_eq!(err, "tensor shape dimension must be non-negative");
}

#[test]
fn crea_rejects_overflowing_shape_product() {
    let err = Tensor::<f32>::crea(&[i64::MAX, 2], 0.0).unwrap_err();
    assert_eq!(err, ERR_ELEMENT_COUNT_OVERFLOW);
}

#[test]
fn tensor_shape_element_count_returns_some_for_valid_shape() {
    assert_eq!(tensor_shape_element_count(&[2, 3, 4]), Some(24));
}

#[test]
fn tensor_shape_element_count_rejects_negative_dimension() {
    assert_eq!(tensor_shape_element_count(&[-1, 4]), None);
}

#[test]
fn tensor_shape_element_count_rejects_overflow() {
    assert_eq!(tensor_shape_element_count(&[i64::MAX, i64::MAX]), None);
}

#[test]
fn tensor_shape_has_element_count_matches() {
    assert!(tensor_shape_has_element_count(&[2, 3], 6));
    assert!(!tensor_shape_has_element_count(&[2, 3], 5));
}

#[test]
fn error_element_count_overflow_string() {
    assert_eq!(ERR_ELEMENT_COUNT_OVERFLOW, "tensor element count overflow");
}

#[test]
fn tensor_flat_offset_checks_rank_bounds_and_overflow() {
    assert_eq!(tensor_flat_offset(&[2, 3], &[1, 2]), Some(5));
    assert_eq!(tensor_flat_offset(&[2, 3], &[2, 0]), None);
    assert_eq!(tensor_flat_offset(&[2, 3], &[0]), None);
    assert_eq!(tensor_flat_offset(&[2, 3], &[-1, 0]), None);
}

#[test]
fn ponde_writes_value_at_valid_index() {
    let mut tensor = Tensor::crea(&[2, 2], 0.0f32).expect("valid shape");
    assert!(tensor.ponde(&[0, 0], 1.0).is_ok());
    assert_eq!(tensor.accipe(&[0, 0]).expect("valid index"), Some(1.0));
}

#[test]
fn ponde_rejects_out_of_bounds_index() {
    let mut tensor = Tensor::crea(&[2, 2], 0.0f32).expect("valid shape");
    assert_eq!(
        tensor.ponde(&[9, 9], 9.0),
        Err("tensor index out of bounds")
    );
}

#[test]
fn ponde_rejects_negative_index() {
    let mut tensor = Tensor::crea(&[2, 2], 0.0f32).expect("valid shape");
    assert_eq!(
        tensor.ponde(&[-1, 0], 9.0),
        Err("tensor index must be non-negative")
    );
}

#[test]
fn accipe_rejects_negative_index() {
    let tensor = Tensor::crea(&[2, 2], 0.0f32).expect("valid shape");
    assert_eq!(
        tensor.accipe(&[-1, 0]),
        Err("tensor index must be non-negative")
    );
    assert_eq!(tensor.accipe(&[9, 9]).expect("in-range type"), None);
}

#[test]
fn accipe_keeps_bounds_for_dense_strided_expanded_and_logical_views() {
    let dense = Tensor::structa(vec![10, 20, 30, 40], &[2, 2]).unwrap();
    assert_eq!(dense.accipe(&[1, 1]).unwrap(), Some(40));
    assert_eq!(dense.accipe(&[2, 0]).unwrap(), None);
    assert_eq!(dense.accipe(&[1]).unwrap(), None);

    let strided = Tensor::structa(vec![10, 20, 30, 40, 50], &[5])
        .unwrap()
        .sectio_strided(0, 5, 2)
        .unwrap();
    assert_eq!(strided.accipe(&[1]).unwrap(), Some(30));
    assert_eq!(strided.accipe(&[3]).unwrap(), None);
    assert_eq!(strided.accipe(&[]).unwrap(), None);

    let expanded = Tensor::structa(vec![10, 20], &[2])
        .unwrap()
        .expanded(&[2, 2])
        .unwrap();
    assert_eq!(expanded.accipe(&[1, 1]).unwrap(), Some(20));
    assert_eq!(expanded.accipe(&[2, 0]).unwrap(), None);
    assert_eq!(expanded.accipe(&[1]).unwrap(), None);

    let shifted = Tensor::structa(vec![10, 20, 30], &[3])
        .unwrap()
        .shift(&[1])
        .unwrap();
    assert_eq!(shifted.accipe(&[0]).unwrap(), Some(20));
    assert_eq!(shifted.accipe(&[2]).unwrap(), None);
    assert_eq!(shifted.accipe(&[3]).unwrap(), None);
    assert_eq!(shifted.accipe(&[]).unwrap(), None);
    assert_eq!(shifted.accipe(&[-1]).unwrap_err(), ERR_NEGATIVE_INDEX);
}

#[test]
fn structa_and_planata_round_trip() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape matches data");
    assert_eq!(tensor.magnitudines(), vec![2, 2]);
    assert_eq!(tensor.planata().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn planata_flattens_a_standard_layout_and_strided_views_identically() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
        .expect("shape matches data");
    assert_eq!(
        tensor.planata().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );

    // [[1, 2, 3], [4, 5, 6]] transposed is [[1, 4], [2, 5], [3, 6]].
    let transposed = tensor.transpose_rank2().expect("rank-2 transpose");
    assert_eq!(
        transposed.planata().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    // A strides-only view with a nonzero base offset.
    let tail = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[4])
        .expect("shape matches data")
        .sectio(1, 4)
        .expect("valid slice");
    assert_eq!(tail.planata().unwrap(), vec![2.0, 3.0, 4.0]);
}

#[test]
fn deep_copy_allocates_independent_storage_and_preserves_shape() {
    let source = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape matches data");
    let mut copied = source.deep_copy();

    assert_eq!(copied.magnitudines(), vec![2, 2]);
    assert!(!Arc::ptr_eq(&source.data, &copied.data));
    copied.ponde(&[0, 0], 9.0).expect("valid index");
    assert_eq!(copied.planata().unwrap(), vec![9.0, 2.0, 3.0, 4.0]);
    assert_eq!(source.planata().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn reple_fills_a_standard_layout_in_place_and_through_view_strides() {
    let mut dense = Tensor::crea(&[2, 2], 1.0f32).expect("valid shape");
    let alias = dense.clone();
    dense.reple(7.5).expect("dense fill");
    assert_eq!(dense.planata().unwrap(), vec![7.5, 7.5, 7.5, 7.5]);
    // The fill stays in the shared storage: every handle observes it.
    assert_eq!(alias.planata().unwrap(), vec![7.5, 7.5, 7.5, 7.5]);

    // The view covers ordinals 0, 2, 4 of the parent; odd slots stay put.
    let mut parent =
        Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]).expect("shape matches data");
    let mut strided = parent.sectio_strided(0, 6, 2).expect("valid slice");
    strided.reple(0.0).expect("strided fill");
    assert_eq!(
        parent.planata().unwrap(),
        vec![0.0, 2.0, 0.0, 4.0, 0.0, 6.0]
    );
}

#[test]
fn reple_on_a_truncated_slice_view_writes_only_the_view() {
    let mut parent =
        Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[4]).expect("shape matches data");
    // Row-major from zero, yet only the first half of the shared buffer.
    let mut slice = parent.sectio(0, 2).expect("valid slice");
    slice.reple(9.0).expect("slice fill");
    assert_eq!(parent.planata().unwrap(), vec![9.0, 9.0, 3.0, 4.0]);
}

#[test]
fn structa_rejects_negative_shape_dimension() {
    let err = Tensor::structa(vec![1.0f32], &[-1]).unwrap_err();
    assert_eq!(err, "tensor shape dimension must be non-negative");
}

#[test]
fn structa_and_forma_infer_one_exact_shape_hole() {
    let tensor = Tensor::structa_with_holes(vec![0, 1, 2, 3, 4, 5], &[Some(2), None])
        .expect("element count determines the missing extent");
    assert_eq!(tensor.magnitudines(), vec![2, 3]);
    assert_eq!(tensor.planata().unwrap(), vec![0, 1, 2, 3, 4, 5]);

    let reshaped = tensor
        .forma_with_holes(&[None, Some(2)])
        .expect("reshape count determines the missing extent");
    assert_eq!(reshaped.magnitudines(), vec![3, 2]);
    assert_eq!(reshaped.planata().unwrap(), vec![0, 1, 2, 3, 4, 5]);
    assert!(Arc::ptr_eq(&tensor.data, &reshaped.data));
}

#[test]
fn shape_holes_reject_ambiguous_inexact_and_authored_negative_dimensions() {
    assert_eq!(
        Tensor::<i32>::structa_with_holes(vec![1, 2, 3, 4], &[None, None]).unwrap_err(),
        ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED
    );
    assert_eq!(
        Tensor::<i32>::structa_with_holes(Vec::new(), &[Some(0), None]).unwrap_err(),
        ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED
    );
    assert_eq!(
        Tensor::<i32>::structa_with_holes(vec![1, 2, 3, 4, 5, 6], &[Some(4), None]).unwrap_err(),
        "tensor element count does not match shape"
    );
    assert_eq!(
        Tensor::<i32>::structa_with_holes(vec![1, 2], &[Some(-1), None]).unwrap_err(),
        "tensor shape dimension must be non-negative"
    );
    let tensor = Tensor::structa(vec![1, 2, 3, 4], &[2, 2]).unwrap();
    assert_eq!(
        tensor.forma_with_holes(&[Some(-1), None]).unwrap_err(),
        "tensor shape dimension must be non-negative"
    );
}

#[test]
fn convert_elements_preserves_shape_and_maps_values() {
    let tensor = Tensor::structa(vec![1i64, 2, 3, 4], &[2, 2]).expect("shape matches data");
    let converted = tensor
        .convert_elements(|value| {
            // SAFETY: test values are small integers.
            #[allow(clippy::cast_precision_loss)]
            let value = value as f64;
            value
        })
        .expect("valid source values");
    assert_eq!(converted.magnitudines(), vec![2, 2]);
    assert_eq!(converted.planata().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn convert_elements_empty_tensor() {
    let tensor: Tensor<i64> = Tensor::structa(Vec::new(), &[0, 5]).expect("zero-extent shape");
    let converted: Tensor<f64> = tensor
        .convert_elements(|_| -> f64 {
            unreachable!("conversion closure is not called for an empty tensor")
        })
        .expect("empty source converts");
    assert_eq!(converted.magnitudines(), vec![0, 5]);
    assert_eq!(converted.planata().unwrap(), Vec::<f64>::new());
}

#[test]
fn sectio_slices_axis_zero() {
    let tensor = Tensor::crea(&[3, 2], 1.0f32).expect("valid shape");
    let slice = tensor.sectio(1, 3).expect("valid slice");
    assert_eq!(slice.rank(), 2);
    assert_eq!(slice.longitudo(), 4);
    assert_eq!(slice.magnitudines(), vec![2, 2]);
}

#[test]
fn sectio_returns_axis_zero_view() {
    let mut tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2])
        .expect("shape matches data");
    let mut slice = tensor.sectio(1, 3).expect("valid slice");

    tensor.ponde(&[1, 0], 30.0).expect("parent write succeeds");
    assert_eq!(
        slice.accipe(&[0, 0]).expect("slice read succeeds"),
        Some(30.0)
    );

    slice.ponde(&[1, 1], 60.0).expect("slice write succeeds");
    assert_eq!(
        tensor.accipe(&[2, 1]).expect("parent read succeeds"),
        Some(60.0)
    );
}

#[test]
fn sectio_strided_returns_axis_zero_view() {
    let mut tensor = Tensor::structa(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10], &[5, 2]).unwrap();
    let mut slice = tensor.sectio_strided(1, 5, 2).unwrap();

    assert_eq!(slice.magnitudines(), vec![2, 2]);
    assert_eq!(slice.planata().unwrap(), vec![3, 4, 7, 8]);
    assert!(Arc::ptr_eq(&tensor.data, &slice.data));

    tensor.ponde(&[3, 1], 80).unwrap();
    assert_eq!(slice.accipe(&[1, 1]).unwrap(), Some(80));
    slice.ponde(&[0, 0], 30).unwrap();
    assert_eq!(tensor.accipe(&[1, 0]).unwrap(), Some(30));
}

#[test]
fn sectio_strided_rejects_nonpositive_steps_and_invalid_bounds() {
    let tensor = Tensor::structa(vec![1, 2, 3], &[3]).unwrap();

    assert_eq!(
        tensor.sectio_strided(0, 3, 0).unwrap_err(),
        ERR_SECTIO_INVALID_SLICE_BOUNDS
    );
    assert_eq!(
        tensor.sectio_strided(0, 3, -1).unwrap_err(),
        ERR_SECTIO_INVALID_SLICE_BOUNDS
    );
    assert_eq!(
        tensor.sectio_strided(0, 4, 1).unwrap_err(),
        "tensor index out of bounds"
    );
}

#[test]
fn sectio_nd_strided_views_several_axes_at_once() {
    // [4, 3] = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]].
    let mut tensor = Tensor::structa(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], &[4, 3]).unwrap();

    // Rows 1..3, columns 0..3 step 2: [[4, 6], [7, 9]].
    let mut view = tensor
        .sectio_nd_strided(&[1, 0], &[3, 3], &[1, 2], &[true, true], &[false, false])
        .expect("valid multi-axis slice");
    assert_eq!(view.magnitudines(), vec![2, 2]);
    assert_eq!(view.planata().unwrap(), vec![4, 6, 7, 9]);
    assert!(Arc::ptr_eq(&tensor.data, &view.data));

    // A rank-2 slice that keeps every axis matches the axis-0 method.
    let axis_zero = tensor.sectio_strided(1, 3, 1).expect("axis-0 slice");
    let all_axes = tensor
        .sectio_nd_strided(&[1, 0], &[3, 3], &[1, 1], &[true, true], &[false, false])
        .expect("valid multi-axis slice");
    assert_eq!(all_axes.magnitudines(), axis_zero.magnitudines());
    assert_eq!(all_axes.planata().unwrap(), axis_zero.planata().unwrap());

    // The view is an alias in both directions, like `sectio`.
    tensor.ponde(&[2, 2], 90).unwrap();
    assert_eq!(view.accipe(&[1, 1]).unwrap(), Some(90));
    view.ponde(&[0, 0], 40).unwrap();
    assert_eq!(tensor.accipe(&[1, 0]).unwrap(), Some(40));
}

#[test]
fn sectio_nd_strided_honours_inclusive_ends_and_dropped_axes() {
    let tensor = Tensor::structa(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], &[4, 3]).unwrap();

    // Inclusive rows 1..=2 with an exclusive step-2 column slice: [[4, 6], [7, 9]].
    let inclusive = tensor
        .sectio_nd_strided(&[1, 0], &[2, 3], &[1, 2], &[true, true], &[true, false])
        .expect("inclusive slice");
    assert_eq!(inclusive.magnitudines(), vec![2, 2]);
    assert_eq!(inclusive.planata().unwrap(), vec![4, 6, 7, 9]);

    // Dropping the last axis keeps column 1 only, on every other row.
    let dropped = tensor
        .sectio_nd_strided(&[0, 1], &[4, 2], &[2, 1], &[true, false], &[false, false])
        .expect("axis-dropping slice");
    assert_eq!(dropped.magnitudines(), vec![2]);
    assert_eq!(dropped.planata().unwrap(), vec![2, 8]);
}

#[test]
fn sectio_nd_strided_rejects_mismatched_lists_steps_and_bounds() {
    let tensor = Tensor::structa(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();

    // The five lists must agree with each other and with the rank.
    assert_eq!(
        tensor
            .sectio_nd_strided(&[0, 0], &[2, 3], &[1, 1], &[true, true], &[false])
            .unwrap_err(),
        ERR_SECTIO_INVALID_SLICE_BOUNDS
    );
    assert_eq!(
        tensor
            .sectio_nd_strided(&[0], &[2], &[1], &[true], &[false])
            .unwrap_err(),
        ERR_SECTIO_INVALID_SLICE_BOUNDS
    );
    assert_eq!(
        tensor
            .sectio_nd_strided(&[0, 0], &[2, 3], &[0, 1], &[true, true], &[false, false])
            .unwrap_err(),
        ERR_SECTIO_INVALID_SLICE_BOUNDS
    );

    // Bounds: negative start, reversed range, past the axis, dropped-axis start.
    assert_eq!(
        tensor
            .sectio_nd_strided(&[-1, 0], &[2, 3], &[1, 1], &[true, true], &[false, false])
            .unwrap_err(),
        ERR_NEGATIVE_SLICE
    );
    assert_eq!(
        tensor
            .sectio_nd_strided(&[1, 0], &[0, 3], &[1, 1], &[true, true], &[false, false])
            .unwrap_err(),
        ERR_INVALID_SLICE_RANGE
    );
    assert_eq!(
        tensor
            .sectio_nd_strided(&[0, 0], &[3, 3], &[1, 1], &[true, true], &[false, false])
            .unwrap_err(),
        ERR_INDEX_OUT_OF_BOUNDS
    );
    assert_eq!(
        tensor
            .sectio_nd_strided(&[0, 3], &[2, 3], &[1, 1], &[true, false], &[false, false])
            .unwrap_err(),
        ERR_INDEX_OUT_OF_BOUNDS
    );
}

#[test]
#[should_panic]
fn index_slice_nd_panics_on_out_of_range_bounds() {
    let tensor = Tensor::structa(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let _ = tensor.index_slice_nd(&[0, 0], &[3, 3], &[1, 1], &[true, true], &[false, false]);
}

#[test]
#[should_panic]
fn index_slice_nd_panics_on_reversed_bounds() {
    let tensor = Tensor::structa(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let _ = tensor.index_slice_nd(&[2, 0], &[1, 3], &[1, 1], &[true, true], &[false, false]);
}

#[test]
fn expanded_inserts_an_axis_and_uses_a_zero_stride_view() {
    let mut tensor = Tensor::structa(vec![7, 9], &[2]).unwrap();
    let expanded = tensor.expanded(&[2, 2]).unwrap();

    assert_eq!(expanded.magnitudines(), vec![2, 2]);
    assert_eq!(expanded.planata().unwrap(), vec![7, 9, 7, 9]);
    assert!(Arc::ptr_eq(&tensor.data, &expanded.data));
    tensor.ponde(&[1], 90).unwrap();
    assert_eq!(expanded.accipe(&[1, 1]).unwrap(), Some(90));

    let copy = expanded
        .materialize()
        .expect("ordinary expanded view copies");
    assert!(!Arc::ptr_eq(&expanded.data, &copy.data));
    tensor.ponde(&[0], 70).unwrap();
    assert_eq!(copy.accipe(&[0, 0]).unwrap(), Some(7));
}

#[test]
fn expanded_stretches_a_singleton_axis_without_copying() {
    let tensor = Tensor::structa(vec![10, 20, 30], &[3, 1]).unwrap();

    let expanded = tensor.expanded(&[3, 4]).unwrap();

    assert_eq!(
        expanded.planata().unwrap(),
        vec![10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30]
    );
    assert!(Arc::ptr_eq(&tensor.data, &expanded.data));
}

#[test]
fn expanded_maps_a_one_dimensional_row_to_the_rightmost_axis() {
    let tensor = Tensor::structa(vec![2, 4, 6], &[3]).unwrap();

    let expanded = tensor.expanded(&[2, 3]).unwrap();

    assert_eq!(expanded.planata().unwrap(), vec![2, 4, 6, 2, 4, 6]);
    assert!(Arc::ptr_eq(&tensor.data, &expanded.data));
}

#[test]
fn expanded_rejects_incompatible_or_negative_target_shapes() {
    let tensor = Tensor::structa(vec![1, 2, 3], &[3]).unwrap();

    assert_eq!(tensor.expanded(&[2, 2]).unwrap_err(), ERR_BROADCAST_SHAPE);
    assert_eq!(
        tensor.expanded(&[-1, 3]).unwrap_err(),
        "tensor shape dimension must be non-negative"
    );
}

#[test]
fn expanded_fills_holes_only_from_the_exact_shape_witness() {
    let tensor = Tensor::structa((0..64).collect::<Vec<i32>>(), &[64]).unwrap();
    let expanded = tensor
        .expanded_with_witness(&[None, Some(64)], &[3, 64])
        .expect("compiler-resolved batch extent fills the hole");

    assert_eq!(expanded.magnitudines(), vec![3, 64]);
    assert!(Arc::ptr_eq(&tensor.data, &expanded.data));
    let values = expanded.planata().unwrap();
    assert_eq!(&values[..64], &(0..64).collect::<Vec<i32>>());
    assert_eq!(&values[64..128], &(0..64).collect::<Vec<i32>>());
    assert_eq!(&values[128..], &(0..64).collect::<Vec<i32>>());

    let singleton_row = Tensor::structa((0..64).collect::<Vec<i32>>(), &[1, 64]).unwrap();
    let stretched = singleton_row
        .expanded_with_witness(&[None, Some(64)], &[3, 64])
        .expect("singleton source batch axis can stretch");
    assert!(Arc::ptr_eq(&singleton_row.data, &stretched.data));
    assert_eq!(stretched.planata().unwrap(), values);
    assert_eq!(
        singleton_row
            .expanded_with_witness(&[None, Some(64)], &[3, 63])
            .unwrap_err(),
        ERR_BROADCAST_SHAPE
    );
    assert_eq!(
        singleton_row
            .expanded_with_witness(&[Some(-1), Some(64)], &[3, 64])
            .unwrap_err(),
        "tensor shape dimension must be non-negative"
    );
}

#[test]
fn shift_is_a_shared_optional_view_and_unresolved_reads_stay_fallible() {
    let tensor = Tensor::structa(vec![10, 20, 30], &[3]).unwrap();
    let shifted = tensor.shift(&[1]).unwrap();

    assert!(Arc::ptr_eq(&tensor.data, &shifted.data));
    assert_eq!(shifted.accipe(&[0]).unwrap(), Some(20));
    assert_eq!(shifted.accipe(&[2]).unwrap(), None);
    assert_eq!(shifted.planata(), Err(ERR_TENSOR_EDGE_UNRESOLVED_READ));
    assert_eq!(
        shifted.materialize().unwrap_err(),
        ERR_TENSOR_MATERIALIZE_UNRESOLVED
    );
    let coalesced = shifted.coalesce(-1).unwrap();
    assert!(!Arc::ptr_eq(&tensor.data, &coalesced.data));
    assert_eq!(coalesced.planata().unwrap(), vec![20, 30, -1]);
    assert_eq!(
        tensor.coalesce(-1).unwrap_err(),
        ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL
    );
    assert_eq!(
        tensor.shift(&[]).unwrap_err(),
        ERR_TENSOR_EDGE_RANK_MISMATCH
    );
    let missing_edge = tensor.limes(TensorEdgePolicy::Wrap).unwrap_err();
    assert_eq!(
        missing_edge,
        "tensor edge resolution requires an unresolved shifted view"
    );
    assert!(!missing_edge.contains("limes"));
}

#[test]
fn planata_rejects_unresolved_edge_before_reserving_large_result() {
    let extent = i64::try_from(usize::MAX).unwrap_or(i64::MAX);
    let tensor = Tensor::structa(vec![7_i32], &[1])
        .unwrap()
        .expanded(&[extent])
        .unwrap()
        .shift(&[1])
        .unwrap();

    assert_eq!(tensor.planata(), Err(ERR_TENSOR_EDGE_UNRESOLVED_READ));
}

#[test]
fn limes_builtin_policies_keep_views_and_resolve_boundaries() {
    let tensor = Tensor::structa(vec![10, 20, 30], &[3]).unwrap();
    let wrapped = tensor
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    let clamped = tensor
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Clamp)
        .unwrap();
    let reflected = tensor
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Reflect)
        .unwrap();

    assert!(Arc::ptr_eq(&tensor.data, &wrapped.data));
    assert!(Arc::ptr_eq(&tensor.data, &clamped.data));
    assert!(Arc::ptr_eq(&tensor.data, &reflected.data));
    assert_eq!(wrapped.planata().unwrap(), vec![20, 30, 10]);
    assert_eq!(clamped.planata().unwrap(), vec![20, 30, 30]);
    assert_eq!(reflected.planata().unwrap(), vec![20, 30, 20]);

    let copy = wrapped.materialize().unwrap();
    assert!(!Arc::ptr_eq(&wrapped.data, &copy.data));
    assert_eq!(copy.planata().unwrap(), vec![20, 30, 10]);
}

#[test]
fn custom_limes_maps_and_transforms_only_displaced_boundary_values() {
    let tensor = Tensor::structa(vec![10, 20, 30], &[3]).unwrap();
    let custom = tensor
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Custom {
            remap: |_| vec![0],
            transform: Some(|coordinate, value| {
                value + i32::try_from(coordinate[0]).expect("small shifted coordinate")
            }),
        })
        .unwrap();

    assert_eq!(custom.planata().unwrap(), vec![20, 30, 13]);
    assert!(Arc::ptr_eq(&tensor.data, &custom.data));

    let invalid = tensor
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Custom {
            remap: |_| vec![99],
            transform: None,
        })
        .unwrap();
    assert_eq!(invalid.accipe(&[2]), Err(ERR_TENSOR_EDGE_POLICY_INVALID));
    assert_eq!(invalid.accipe(&[3]), Ok(None));
    assert_eq!(invalid.planata(), Err(ERR_TENSOR_EDGE_POLICY_INVALID));
    assert_eq!(
        invalid.materialize().unwrap_err(),
        ERR_TENSOR_EDGE_POLICY_INVALID
    );
    assert_eq!(invalid.summa(), Err(ERR_TENSOR_EDGE_POLICY_INVALID));
    assert_eq!(
        invalid.convert_elements(|value| value).unwrap_err(),
        ERR_TENSOR_EDGE_POLICY_INVALID
    );
    assert_eq!(
        invalid
            .addita(&Tensor::structa(vec![0, 0, 0], &[3]).unwrap())
            .unwrap_err(),
        ERR_TENSOR_EDGE_POLICY_INVALID
    );
    let mut invalid_write = invalid.clone();
    assert_eq!(invalid_write.ponde(&[0], 5), Err(ERR_TENSOR_EDGE_READ_ONLY));
    assert_eq!(invalid_write.reple(5), Err(ERR_TENSOR_EDGE_READ_ONLY));
}

#[test]
fn shifted_edge_metadata_composes_through_reshape_transpose_slice_and_expand() {
    let tensor = Tensor::structa(vec![1, 2, 3, 4], &[2, 2]).unwrap();
    let wrapped = tensor
        .shift(&[1, 0])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    let reshaped = wrapped.forma(&[4]).unwrap();
    let expanded = reshaped.expanded(&[2, 4]).unwrap();

    assert!(Arc::ptr_eq(&tensor.data, &expanded.data));
    assert_eq!(expanded.planata().unwrap(), vec![3, 4, 1, 2, 3, 4, 1, 2]);

    let matrix = Tensor::structa(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let sliced = matrix
        .shift(&[1, 0])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap()
        .transpose_rank2()
        .unwrap()
        .sectio(1, 3)
        .unwrap();
    assert!(Arc::ptr_eq(&matrix.data, &sliced.data));
    assert_eq!(sliced.planata().unwrap(), vec![5, 2, 6, 3]);
}

#[test]
fn forma_reshapes_as_a_shared_view_and_rejects_unrepresentable_order() {
    let mut tensor = Tensor::structa(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let mut reshaped = tensor.forma(&[3, 2]).unwrap();

    assert_eq!(reshaped.planata().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert!(Arc::ptr_eq(&tensor.data, &reshaped.data));
    tensor.ponde(&[1, 0], 40).unwrap();
    assert_eq!(reshaped.accipe(&[1, 1]).unwrap(), Some(40));
    reshaped.ponde(&[2, 1], 60).unwrap();
    assert_eq!(tensor.accipe(&[1, 2]).unwrap(), Some(60));

    let transposed = tensor.transpose_rank2().unwrap();
    assert_eq!(
        transposed.forma(&[6]).unwrap_err(),
        ERR_FORMA_LAYOUT_NOT_VIEWABLE
    );
}

#[test]
fn materialize_breaks_sectio_alias() {
    let mut tensor =
        Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape matches data");
    let mut materialized = tensor
        .sectio(0, 1)
        .expect("valid slice")
        .materialize()
        .expect("ordinary slice copies");
    assert!(!Arc::ptr_eq(&tensor.data, &materialized.data));

    tensor.ponde(&[0, 0], 10.0).expect("parent write succeeds");
    assert_eq!(
        materialized
            .accipe(&[0, 0])
            .expect("materialized read succeeds"),
        Some(1.0)
    );

    materialized
        .ponde(&[0, 1], 20.0)
        .expect("materialized write succeeds");
    assert_eq!(
        tensor.accipe(&[0, 1]).expect("parent read succeeds"),
        Some(2.0)
    );
}

#[test]
fn tensor_is_send_sync_when_elements_are() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Tensor<f32>>();
}

#[test]
fn sectio_rejects_negative_bounds() {
    let tensor = Tensor::crea(&[3, 2], 1.0f32).expect("valid shape");
    assert_eq!(
        tensor.sectio(-1, 2).unwrap_err(),
        "tensor slice bounds must be non-negative"
    );
    assert_eq!(
        tensor.sectio(2, 1).unwrap_err(),
        "tensor slice end must be at least start"
    );
}

#[test]
fn sectio_rejects_out_of_bounds_start() {
    let tensor = Tensor::crea(&[3, 2], 1.0f32).expect("valid shape");
    assert_eq!(
        tensor.sectio(3, 4).unwrap_err(),
        "tensor index out of bounds"
    );
    assert_eq!(
        tensor.sectio(10, 15).unwrap_err(),
        "tensor index out of bounds"
    );
}

#[test]
fn addita_sums_elementwise() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let b = Tensor::structa(vec![10.0f32, 20.0, 30.0], &[3]).unwrap();
    let c = a.addita(&b).expect("broadcast-compatible shape");
    assert_eq!(c.magnitudines(), vec![3]);
    assert_eq!(c.planata().unwrap(), vec![11.0, 22.0, 33.0]);
}

#[test]
fn addita_broadcasts_size_one_dimension() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Tensor::structa(vec![10.0f32, 20.0], &[2, 1]).unwrap();
    let c = a.addita(&b).expect("broadcast-compatible shape");
    assert_eq!(c.magnitudines(), vec![2, 2]);
    // a = [[1,2],[3,4]]; b = [[10],[20]] broadcasts to [[10,10],[20,20]].
    assert_eq!(c.planata().unwrap(), vec![11.0, 12.0, 23.0, 24.0]);
}

#[test]
fn addita_rejects_broadcast_shape_mismatch() {
    let a = Tensor::structa(vec![1.0f32, 2.0], &[2]).unwrap();
    let b = Tensor::structa(vec![10.0f32, 20.0, 30.0], &[3]).unwrap();
    assert_eq!(a.addita(&b).unwrap_err(), ERR_BROADCAST_SHAPE);
}

#[test]
fn addita_broadcasts_zero_extent_with_size_one_axis_to_empty_result() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[0, 3]).unwrap();
    let row = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[1, 3]).unwrap();

    let result = empty
        .addita(&row)
        .expect("zero/one broadcast is compatible");

    assert_eq!(result.magnitudines(), vec![0, 3]);
    assert_eq!(result.planata().unwrap(), Vec::<f32>::new());
}

#[test]
fn subtrahe_broadcasts_zero_extent_with_size_one_axis_to_empty_result() {
    let row = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[1, 3]).unwrap();
    let empty = Tensor::<f32>::structa(Vec::new(), &[0, 3]).unwrap();

    let result = row
        .subtrahe(&empty)
        .expect("one/zero broadcast is compatible");

    assert_eq!(result.magnitudines(), vec![0, 3]);
    assert_eq!(result.planata().unwrap(), Vec::<f32>::new());
}

#[test]
fn multiplica_broadcasts_zero_extent_with_size_one_axis_to_empty_result() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[2, 0, 3]).unwrap();
    let lane = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[1, 1, 3]).unwrap();

    let result = empty
        .multiplica(&lane)
        .expect("zero/one broadcast is compatible");

    assert_eq!(result.magnitudines(), vec![2, 0, 3]);
    assert_eq!(result.planata().unwrap(), Vec::<f32>::new());
}

#[test]
fn zero_extent_addita_rejects_non_one_mismatch() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[0, 3]).unwrap();
    let rows = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

    assert_eq!(empty.addita(&rows).unwrap_err(), ERR_BROADCAST_SHAPE);
}

#[test]
fn zero_extent_subtrahe_rejects_non_one_mismatch() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[0, 3]).unwrap();
    let rows = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

    assert_eq!(empty.subtrahe(&rows).unwrap_err(), ERR_BROADCAST_SHAPE);
}

#[test]
fn zero_extent_multiplica_rejects_non_one_mismatch() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[0, 3]).unwrap();
    let rows = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

    assert_eq!(empty.multiplica(&rows).unwrap_err(), ERR_BROADCAST_SHAPE);
}

#[test]
fn subtrahe_is_elementwise() {
    let a = Tensor::structa(vec![10.0f32, 20.0, 30.0], &[3]).unwrap();
    let b = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    assert_eq!(
        a.subtrahe(&b)
            .expect("broadcast-compatible shape")
            .planata()
            .unwrap(),
        vec![9.0, 18.0, 27.0]
    );
}

#[test]
fn multiplica_is_elementwise() {
    let a = Tensor::structa(vec![10.0f32, 20.0, 30.0], &[3]).unwrap();
    let b = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    assert_eq!(
        a.multiplica(&b)
            .expect("broadcast-compatible shape")
            .planata()
            .unwrap(),
        vec![10.0, 40.0, 90.0]
    );
}

#[test]
fn addita_integer_tensors_sum_without_widening() {
    let a = Tensor::structa(vec![1i64, 2, 3], &[3]).unwrap();
    let b = Tensor::structa(vec![4i64, 5, 6], &[3]).unwrap();
    assert_eq!(
        a.addita(&b)
            .expect("broadcast-compatible shape")
            .planata()
            .unwrap(),
        vec![5, 7, 9]
    );
}

#[test]
#[allow(clippy::float_cmp)]
fn summa_folds_all_elements_to_element_type() {
    let grid = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(grid.summa().unwrap(), 10.0);
    let ints = Tensor::structa(vec![1i64, 2, 3, 4], &[4]).unwrap();
    assert_eq!(ints.summa().unwrap(), 10);
}

#[test]
fn summa_f32_widens_before_rounding_at_large_extent() {
    // A sequential f32 fold of ones stalls at 2^24. At this extent its
    // exactly-rounded result is 2^25, while the naive fold remains at 2^24.
    const ELEMENT_COUNT: u32 = (1 << 25) + 1;
    let count = usize::try_from(ELEMENT_COUNT).unwrap();
    let tensor = Tensor::structa(vec![1.0_f32; count], &[i64::from(ELEMENT_COUNT)]).unwrap();
    let got = tensor.summa().unwrap();

    // The integer total is exactly representable in f64, so this is the
    // correctly rounded f32 result (the same result as math.fsum then f32).
    #[allow(clippy::cast_possible_truncation)]
    let expected = f64::from(ELEMENT_COUNT) as f32;
    assert_eq!(got.to_bits(), expected.to_bits());
    assert_eq!(got, 33_554_432.0);
}

#[test]
fn summa_exacta_i64_partials_exact_in_ether() {
    let cancelling = Tensor::structa(vec![i64::MAX, i64::MAX, -i64::MAX], &[3]).unwrap();
    assert_eq!(
        cancelling.summa_exacta().unwrap(),
        9_223_372_036_854_775_807_i128
    );

    let beyond_i64 = Tensor::structa(vec![i64::MAX, i64::MAX], &[2]).unwrap();
    assert_eq!(
        beyond_i64.summa_exacta().unwrap(),
        18_446_744_073_709_551_614_i128
    );

    let empty = Tensor::<i64>::structa(Vec::new(), &[0]).unwrap();
    assert_eq!(empty.summa_exacta().unwrap(), 0);
}

#[test]
fn matmul_exacta_folds_cells_in_the_ether() {
    let exact_intermediate = [100_i128, 100]
        .into_iter()
        .zip([1_i128, 1])
        .fold(0_i128, |cell, (left, right)| {
            crate::exact::add(cell, crate::exact::mul(left, right))
        });
    assert_eq!(exact_intermediate, 200);

    let too_wide = Tensor::structa(vec![100_i8, 100], &[1, 2]).unwrap();
    let ones = Tensor::structa(vec![1_i8, 1], &[2, 1]).unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        too_wide.matmul_exacta(&ones)
    }))
    .expect_err("the final i8 cell store must trap");
    let panic_text = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .expect("store panic has a string payload");
    assert_eq!(panic_text, "200 does not fit in `i8` (collection element)");

    let cancelling = Tensor::structa(vec![100_i8, 100, -100, 0], &[1, 4]).unwrap();
    let ones = Tensor::structa(vec![1_i8, 1, 1, 1], &[4, 1]).unwrap();
    assert_eq!(
        cancelling.matmul_exacta(&ones).unwrap().planata().unwrap(),
        vec![100]
    );

    let vector_product = Tensor::structa(vec![100_i8, -100], &[1, 2]).unwrap();
    let vector = Tensor::structa(vec![1_i8, 1], &[2]).unwrap();
    assert_eq!(
        vector_product
            .matmul_exacta(&vector)
            .unwrap()
            .planata()
            .unwrap(),
        vec![0]
    );
}

#[test]
#[should_panic(expected = "integer overflow")]
fn summa_exacta_leaving_ether_panics() {
    let signed = Tensor::structa(vec![i64::MAX; 3], &[3]).unwrap();
    let _ = signed.summa_exacta();
}

#[test]
#[should_panic(expected = "integer overflow")]
fn summa_exacta_unsigned_beyond_ether_panics() {
    let unsigned = Tensor::structa(vec![u64::MAX, u64::MAX], &[2]).unwrap();
    let _ = unsigned.summa_exacta();
}

#[test]
#[allow(clippy::float_cmp)]
fn summa_empty_tensor_returns_default() {
    let empty_f32 = Tensor::<f32>::structa(Vec::new(), &[0]).unwrap();
    assert_eq!(empty_f32.summa().unwrap(), 0.0);

    let empty_ints = Tensor::<i64>::structa(Vec::new(), &[0, 0]).unwrap();
    assert_eq!(empty_ints.summa().unwrap(), 0);
}

#[test]
fn neg_negates_f32_elements_and_preserves_shape() {
    let tensor = Tensor::structa(vec![1.0f32, -2.0, 0.0, 4.5], &[2, 2]).unwrap();

    let negated = tensor.neg().unwrap();

    assert_eq!(negated.magnitudines(), vec![2, 2]);
    assert_eq!(negated.planata().unwrap(), vec![-1.0, 2.0, -0.0, -4.5]);
}

#[test]
fn neg_empty_tensor_preserves_shape() {
    let tensor = Tensor::<f32>::structa(Vec::new(), &[0, 3]).unwrap();

    let negated = tensor.neg().unwrap();

    assert_eq!(negated.magnitudines(), vec![0, 3]);
    assert_eq!(negated.planata().unwrap(), Vec::<f32>::new());
}

#[test]
fn scala_scales_f32_elements_and_preserves_shape() {
    let tensor = Tensor::structa(vec![1.0f32, -2.0, 3.5, 4.0], &[2, 2]).unwrap();

    let scaled = tensor.scala(0.5).unwrap();

    assert_eq!(scaled.magnitudines(), vec![2, 2]);
    assert_eq!(scaled.planata().unwrap(), vec![0.5, -1.0, 1.75, 2.0]);
}

#[test]
fn scala_empty_tensor_preserves_shape() {
    let tensor = Tensor::<f32>::structa(Vec::new(), &[0, 2]).unwrap();

    let scaled = tensor.scala(2.0).unwrap();

    assert_eq!(scaled.magnitudines(), vec![0, 2]);
    assert_eq!(scaled.planata().unwrap(), Vec::<f32>::new());
}

#[test]
fn divide_broadcasts_finite_f32_tensors() {
    let lhs = Tensor::structa(vec![8.0f32, 18.0, -24.0, 40.0], &[2, 2]).unwrap();
    let rhs = Tensor::structa(vec![2.0f32, -4.0], &[2, 1]).unwrap();

    let divided = lhs.divide(&rhs).expect("finite broadcast division");

    assert_eq!(divided.magnitudines(), vec![2, 2]);
    assert_eq!(divided.planata().unwrap(), vec![4.0, 9.0, 6.0, -10.0]);
}

#[test]
fn reciproca_preserves_shape_and_values() {
    let tensor = Tensor::structa(vec![2.0f32, -4.0, 0.25, 8.0], &[2, 2]).unwrap();

    let reciprocal = tensor.reciproca().expect("finite reciprocal");

    assert_eq!(reciprocal.magnitudines(), vec![2, 2]);
    assert_eq!(reciprocal.planata().unwrap(), vec![0.5, -0.25, 4.0, 0.125]);
}

#[test]
fn reciproca_rejects_zero_denominator() {
    let zero = Tensor::structa(vec![1.0f32, 0.0], &[2]).unwrap();
    assert_eq!(zero.reciproca().unwrap_err(), ERR_DIVIDE_ZERO_DENOMINATOR);
}

#[test]
fn divide_rejects_zero_denominator_without_materializing_infinity() {
    let lhs = Tensor::structa(vec![1.0f32, -2.0], &[2]).unwrap();
    let rhs = Tensor::structa(vec![1.0f32, -0.0], &[2]).unwrap();

    assert_eq!(lhs.divide(&rhs).unwrap_err(), ERR_DIVIDE_ZERO_DENOMINATOR);
}

#[test]
fn divide_rejects_non_finite_inputs_before_dividing() {
    let lhs = Tensor::structa(vec![1.0f32, f32::INFINITY], &[2]).unwrap();
    let rhs = Tensor::structa(vec![1.0f32, 2.0], &[2]).unwrap();
    assert_eq!(lhs.divide(&rhs).unwrap_err(), ERR_DIVIDE_NON_FINITE_INPUT);

    let lhs = Tensor::structa(vec![1.0f32], &[]).unwrap();
    let rhs = Tensor::structa(vec![f32::NAN], &[]).unwrap();
    assert_eq!(lhs.divide(&rhs).unwrap_err(), ERR_DIVIDE_NON_FINITE_INPUT);
}

#[test]
fn divide_rejects_non_finite_results() {
    let lhs = Tensor::structa(vec![f32::MAX], &[]).unwrap();
    let rhs = Tensor::structa(vec![f32::MIN_POSITIVE], &[]).unwrap();

    assert_eq!(lhs.divide(&rhs).unwrap_err(), ERR_DIVIDE_NON_FINITE_RESULT);
}

#[test]
fn divide_rejects_broadcast_shape_mismatch() {
    let lhs = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let rhs = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();

    assert_eq!(lhs.divide(&rhs).unwrap_err(), ERR_BROADCAST_SHAPE);
}

#[test]
fn addita_zips_same_shape_standard_layouts() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape matches data");
    let b = Tensor::structa(vec![10.0f32, 20.0, 30.0, 40.0], &[2, 2]).expect("shape matches data");
    let c = a.addita(&b).expect("same shape");
    assert_eq!(c.planata().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn addita_of_a_tensor_with_itself_reads_the_shared_buffer_under_one_guard() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape matches data");
    let c = a.addita(&a).expect("same tensor");
    assert_eq!(c.planata().unwrap(), vec![2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn addita_walks_a_strided_view_against_a_broadcast_operand() {
    // lhs = [[1, 4], [2, 5], [3, 6]]; [100, 10] broadcasts over the columns.
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
        .expect("shape matches data");
    let lhs = a.transpose_rank2().expect("rank-2 transpose");
    let b = Tensor::structa(vec![100.0f32, 10.0], &[2]).expect("shape matches data");
    let c = lhs.addita(&b).expect("broadcast-compatible shape");
    assert_eq!(c.magnitudines(), vec![3, 2]);
    assert_eq!(
        c.planata().unwrap(),
        vec![101.0, 14.0, 102.0, 15.0, 103.0, 16.0]
    );
}

#[test]
fn divide_divides_same_shape_standard_layouts() {
    let a = Tensor::structa(vec![8.0f32, 6.0, 4.0, 2.0], &[2, 2]).expect("shape matches data");
    let b = Tensor::structa(vec![2.0f32, 3.0, 4.0, 4.0], &[2, 2]).expect("shape matches data");
    let c = a.divide(&b).expect("same shape");
    assert_eq!(c.planata().unwrap(), vec![4.0, 2.0, 1.0, 0.5]);
}

#[test]
fn divide_walks_a_strided_view_and_keeps_the_first_row_major_fault() {
    // lhs = [[1, 3], [2, 4]]; [2, 4] broadcasts over the columns.
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape matches data");
    let lhs = a.transpose_rank2().expect("rank-2 transpose");
    let b = Tensor::structa(vec![2.0f32, 4.0], &[2]).expect("shape matches data");
    let c = lhs.divide(&b).expect("broadcast-compatible shape");
    assert_eq!(c.planata().unwrap(), vec![0.5, 0.75, 1.0, 1.0]);

    // [[1, 0], [2, 0]] transposed is [[1, 2], [0, 0]]: the first zero
    // denominator sits at row-major ordinal 2 and wins by name.
    let faults = Tensor::structa(vec![1.0f32, 0.0, 2.0, 0.0], &[2, 2]).expect("shape matches data");
    let denominators = faults.transpose_rank2().expect("rank-2 transpose");
    let numerator = Tensor::crea(&[2, 2], 4.0f32).expect("valid shape");
    assert_eq!(
        numerator.divide(&denominators).unwrap_err(),
        ERR_DIVIDE_ZERO_DENOMINATOR
    );
}

#[test]
#[allow(clippy::float_cmp)]
fn media_averages_f32_elements() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

    assert_eq!(tensor.media().unwrap(), 2.5);
}

#[test]
fn media_of_empty_tensor_is_nan() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[0]).unwrap();

    assert!(empty.media().unwrap().is_nan());
}

#[test]
fn transpose_rank2_materializes_rows_as_columns() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

    let transposed = tensor.transpose_rank2().expect("rank-2 transpose");

    assert_eq!(transposed.magnitudines(), vec![3, 2]);
    assert_eq!(
        transposed.planata().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn transpose_rank2_returns_a_shared_view() {
    let mut tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
    let view = tensor.sectio(1, 3).expect("axis-0 view");
    let transposed = view.transpose_rank2().expect("rank-2 view transpose");

    assert!(Arc::ptr_eq(&tensor.data, &transposed.data));
    tensor.ponde(&[1, 0], 99.0).unwrap();

    assert_eq!(transposed.magnitudines(), vec![2, 2]);
    assert_eq!(transposed.planata().unwrap(), vec![99.0, 5.0, 4.0, 6.0]);
}

#[test]
fn transpose_rank2_swaps_only_the_trailing_axes_of_batched_tensors() {
    let tensor = Tensor::structa((0..12).collect::<Vec<i32>>(), &[2, 2, 3]).unwrap();

    let transposed = tensor.transpose_rank2().unwrap();

    assert_eq!(transposed.magnitudines(), vec![2, 3, 2]);
    assert_eq!(
        transposed.planata().unwrap(),
        vec![0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]
    );
    assert!(Arc::ptr_eq(&tensor.data, &transposed.data));
}

#[test]
fn transpose_rank2_preserves_the_rank_at_least_two_static_contract() {
    let tensor = Tensor::structa((0..12).collect::<Vec<i32>>(), &[1, 1, 2, 2, 3]).unwrap();

    let transposed = tensor.transpose_rank2().unwrap();

    assert_eq!(transposed.magnitudines(), vec![1, 1, 2, 3, 2]);
    assert_eq!(
        transposed.planata().unwrap(),
        vec![0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]
    );
    assert!(Arc::ptr_eq(&tensor.data, &transposed.data));
}

#[test]
fn transpose_rank2_rejects_rank_below_two() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();

    assert_eq!(tensor.transpose_rank2().unwrap_err(), ERR_TRANSPOSE_RANK);
}

#[test]
fn permute_materializes_general_axis_order() {
    let tensor = Tensor::structa((0..24).collect::<Vec<i32>>(), &[2, 3, 4]).unwrap();

    let permuted = tensor.permute(&[2, 0, 1]).expect("valid axis order");

    assert_eq!(permuted.magnitudines(), vec![4, 2, 3]);
    assert_eq!(
        permuted.planata().unwrap(),
        vec![
            0, 4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22, 3, 7, 11, 15, 19, 23
        ]
    );
}

#[test]
fn permute_materializes_views_without_aliasing() {
    let mut tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
    let view = tensor.sectio(1, 3).expect("axis-0 view");
    let permuted = view.permute(&[1, 0]).expect("rank-2 view permute");

    tensor.ponde(&[1, 0], 99.0).unwrap();

    assert_eq!(permuted.magnitudines(), vec![2, 2]);
    assert_eq!(permuted.planata().unwrap(), vec![3.0, 5.0, 4.0, 6.0]);
}

#[test]
fn permute_accepts_rank_zero_empty_axis_list() {
    let tensor = Tensor::structa(vec![42_i32], &[]).unwrap();

    let permuted = tensor.permute(&[]).expect("rank-0 identity permute");

    assert_eq!(permuted.magnitudines(), Vec::<i64>::new());
    assert_eq!(permuted.planata().unwrap(), vec![42]);
}

#[test]
fn permute_rejects_rank_mismatch_and_missing_axis() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

    assert_eq!(tensor.permute(&[0]).unwrap_err(), ERR_PERMUTE_RANK);
}

#[test]
fn permute_rejects_negative_axis() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

    assert_eq!(
        tensor.permute(&[0, -1]).unwrap_err(),
        ERR_PERMUTE_NEGATIVE_AXIS
    );
}

#[test]
fn permute_rejects_axis_out_of_range() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

    assert_eq!(
        tensor.permute(&[0, 2]).unwrap_err(),
        ERR_PERMUTE_AXIS_OUT_OF_RANGE
    );
}

#[test]
fn permute_rejects_duplicate_axis() {
    let tensor = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

    assert_eq!(
        tensor.permute(&[0, 0]).unwrap_err(),
        ERR_PERMUTE_DUPLICATE_AXIS
    );
}

#[test]
fn permute_rejects_rank_zero_non_empty_axis_list() {
    let tensor = Tensor::structa(vec![42_i32], &[]).unwrap();

    assert_eq!(tensor.permute(&[0]).unwrap_err(), ERR_PERMUTE_RANK);
}

#[test]
fn matmul_square_identity() {
    // I₃ × A = A
    let eye = Tensor::structa(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[3, 3]).unwrap();
    let a = Tensor::structa(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3]).unwrap();
    let result = eye.matmul(&a).expect("valid matmul");
    assert_eq!(result.magnitudines(), vec![3, 3]);
    assert_eq!(
        result.planata().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    );
}

#[test]
fn matmul_rectangular() {
    // [2,3] × [3,4] → [2,4]
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = Tensor::structa(
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &[3, 4],
    )
    .unwrap();
    let result = a.matmul(&b).expect("valid matmul");
    assert_eq!(result.magnitudines(), vec![2, 4]);
    // Row 0: [1*1+2*5+3*9, 1*2+2*6+3*10, 1*3+2*7+3*11, 1*4+2*8+3*12]
    //       = [38, 44, 50, 56]
    // Row 1: [4*1+5*5+6*9, 4*2+5*6+6*10, 4*3+5*7+6*11, 4*4+5*8+6*12]
    //       = [83, 98, 113, 128]
    assert_eq!(
        result.planata().unwrap(),
        vec![38.0, 44.0, 50.0, 56.0, 83.0, 98.0, 113.0, 128.0]
    );
}

#[test]
fn matmul_rank_two_accepts_a_vector_argument() {
    let matrix = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let vector = Tensor::structa(vec![2.0f32, 3.0, 4.0], &[3]).unwrap();

    let result = matrix.matmul(&vector).unwrap();

    assert_eq!(result.magnitudines(), vec![2]);
    assert_eq!(result.planata().unwrap(), vec![20.0, 47.0]);
}

#[test]
fn matmul_rank_three_batches_a_rank_two_rhs_across_all_batches() {
    let lhs = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]).unwrap();
    let rhs = Tensor::structa(vec![10.0f32, 20.0], &[2, 1]).unwrap();

    let result = lhs.matmul(&rhs).unwrap();

    assert_eq!(result.magnitudines(), vec![2, 2, 1]);
    assert_eq!(result.planata().unwrap(), vec![50.0, 110.0, 170.0, 230.0]);
}

#[test]
fn matmul_rank_three_accepts_matching_rank_three_rhs_batches() {
    let lhs = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]).unwrap();
    let rhs = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2, 1]).unwrap();

    let result = lhs.matmul(&rhs).unwrap();

    assert_eq!(result.magnitudines(), vec![2, 2, 1]);
    assert_eq!(result.planata().unwrap(), vec![5.0, 11.0, 39.0, 53.0]);
}

#[test]
fn matmul_rank_four_accepts_rhs_batch_prefix() {
    let lhs = Tensor::structa(vec![1.0f32; 12], &[2, 3, 1, 2]).unwrap();
    let rhs = Tensor::structa(vec![1.0f32, 2.0, 10.0, 20.0], &[2, 2, 1]).unwrap();

    let result = lhs.matmul(&rhs).unwrap();

    assert_eq!(result.magnitudines(), vec![2, 3, 1, 1]);
    assert_eq!(
        result.planata().unwrap(),
        vec![3.0, 3.0, 3.0, 30.0, 30.0, 30.0]
    );
}

/// Values spread over twelve decades, so any change in accumulation order
/// changes the f32 bits.
fn order_sensitive(count: usize, salt: u32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let hash = (index as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt)
                >> 8;
            let magnitude = [1.0e6_f32, 1.0, 1.0e-3, 1.0e-6][(hash % 4) as usize];
            ((hash % 20_011) as f32 - 10_005.0) * magnitude
        })
        .collect()
}

/// The contraction as the language defines it: for every output element, a
/// left fold of products in ascending `k` starting from zero, accumulated in
/// `f64` and rounded once, which is the round-once contract.
fn sequential_matmul(lhs: &[f32], rhs: &[f32], rows: usize, inner: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let mut acc = 0.0_f64;
            for k in 0..inner {
                acc += f64::from(lhs[row * inner + k]) * f64::from(rhs[k * cols + col]);
            }
            // The f32 store is the fold's one rounding.
            #[allow(clippy::cast_possible_truncation)]
            let rounded = acc as f32;
            out.push(rounded);
        }
    }
    out
}

fn sequential_matmul_f64(
    lhs: &[f64],
    rhs: &[f64],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let mut acc = 0.0_f64;
            for k in 0..inner {
                acc += lhs[row * inner + k] * rhs[k * cols + col];
            }
            out.push(acc);
        }
    }
    out
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn order_sensitive_f64(count: usize, salt: u64) -> Vec<f64> {
    (0..count)
        .map(|index| {
            let hash = u64::try_from(index)
                .unwrap()
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt)
                >> 8;
            let magnitudes = [1.0e12_f64, 1.0, 1.0e-3, 1.0e-6];
            let magnitude = magnitudes[usize::try_from(hash % 4).unwrap()];
            (f64::from(u32::try_from(hash % 20_011).unwrap()) - 10_005.0) * magnitude
        })
        .collect()
}

fn shape_i64(shape: &[usize]) -> Vec<i64> {
    shape
        .iter()
        .map(|&dimension| i64::try_from(dimension).unwrap())
        .collect()
}

fn bits_f64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn matmul_f32_rounds_once_after_the_complete_dot_product() {
    // 16777216.0 + 1.0 − 16777216.0 is exactly 1.0 in f64 and collapses to 0.0
    // when each partial sum rounds to f32 (`runtime/c` asserts the same cell).
    let lhs = Tensor::structa(vec![16_777_216.0_f32, 1.0, -16_777_216.0], &[1, 3]).unwrap();
    let rhs = Tensor::structa(vec![1.0_f32; 3], &[3, 1]).unwrap();
    let expected = 1.0_f32.to_bits();

    // Dense generic contraction.
    let dense = lhs.matmul(&rhs).unwrap().planata().unwrap();
    assert_eq!(dense[0].to_bits(), expected);

    // Dense float kernels, which the emitted Rust contraction calls.
    let kernel = lhs.matmul_float(&rhs).unwrap().planata().unwrap();
    assert_eq!(kernel[0].to_bits(), expected);
    let parallel = lhs.matmul_parallel_float(&rhs).unwrap().planata().unwrap();
    assert_eq!(parallel[0].to_bits(), expected);

    // Rank-1 argument: the same dot product with `columns == 1`.
    let vector = Tensor::structa(vec![1.0_f32; 3], &[3]).unwrap();
    let vector_product = lhs.matmul(&vector).unwrap().planata().unwrap();
    assert_eq!(vector_product[0].to_bits(), expected);

    // Strided operand: a 1×3 row of ones read as its 3×1 transpose.
    let row = Tensor::structa(vec![1.0_f32; 3], &[1, 3]).unwrap();
    let transposed = row.transpose_rank2().unwrap();
    let strided = lhs.matmul(&transposed).unwrap().planata().unwrap();
    assert_eq!(strided[0].to_bits(), expected);
}

#[test]
fn matmul_dense_is_bit_identical_to_the_sequential_contraction() {
    let (rows, inner, cols) = (7, 33, 5);
    let lhs = order_sensitive(rows * inner, 1);
    let rhs = order_sensitive(inner * cols, 2);
    let a = Tensor::structa(lhs.clone(), &[rows as i64, inner as i64]).unwrap();
    let b = Tensor::structa(rhs.clone(), &[inner as i64, cols as i64]).unwrap();

    let result = a.matmul(&b).unwrap();

    assert_eq!(
        bits(&result.planata().unwrap()),
        bits(&sequential_matmul(&lhs, &rhs, rows, inner, cols))
    );
}

#[test]
fn matmul_parallel_rank_four_batch_broadcast_fallback_preserves_order() {
    let (outer_batches, repeated_batches, rows, inner, cols) = (2, 2, 17, 48, 259);
    let batches = outer_batches * repeated_batches;
    let mut lhs = Vec::new();
    for batch in 0..batches {
        lhs.extend(order_sensitive(
            rows * inner,
            10 + u32::try_from(batch).unwrap(),
        ));
    }
    let mut rhs = Vec::new();
    for batch in 0..outer_batches {
        rhs.extend(order_sensitive(
            inner * cols,
            20 + u32::try_from(batch).unwrap(),
        ));
    }

    let lhs_shape = shape_i64(&[outer_batches, repeated_batches, rows, inner]);
    let a = Tensor::structa(lhs.clone(), &lhs_shape).unwrap();
    let b = Tensor::structa(rhs.clone(), &shape_i64(&[outer_batches, inner, cols])).unwrap();
    let result = a.matmul_parallel(&b).unwrap();

    let mut expected = Vec::new();
    for batch in 0..batches {
        let lhs_matrix = &lhs[batch * rows * inner..][..rows * inner];
        let rhs_matrix = &rhs[(batch / repeated_batches) * inner * cols..][..inner * cols];
        expected.extend(sequential_matmul(lhs_matrix, rhs_matrix, rows, inner, cols));
    }
    assert_eq!(
        result.magnitudines(),
        shape_i64(&[outer_batches, repeated_batches, rows, cols])
    );
    assert_eq!(bits(&result.planata().unwrap()), bits(&expected));
}

#[test]
fn matmul_parallel_small_f64_preserves_order() {
    let (rows, inner, cols) = (17, 48, 259);
    let lhs = order_sensitive_f64(rows * inner, 11);
    let rhs = order_sensitive_f64(inner * cols, 12);
    let a = Tensor::structa(lhs.clone(), &shape_i64(&[rows, inner])).unwrap();
    let b = Tensor::structa(rhs.clone(), &shape_i64(&[inner, cols])).unwrap();

    let result = a.matmul_parallel(&b).unwrap();

    assert_eq!(
        bits_f64(&result.planata().unwrap()),
        bits_f64(&sequential_matmul_f64(&lhs, &rhs, rows, inner, cols))
    );
}

#[test]
fn matmul_parallel_f32_matches_the_order_sensitive_scalar_reference() {
    let (rows, inner, cols) = (7, 31, 11);
    let lhs = order_sensitive(rows * inner, 41);
    let rhs = order_sensitive(inner * cols, 42);
    let a = Tensor::structa(lhs.clone(), &shape_i64(&[rows, inner])).unwrap();
    let b = Tensor::structa(rhs.clone(), &shape_i64(&[inner, cols])).unwrap();

    let result = a.matmul_parallel(&b).unwrap();

    assert_eq!(
        bits(&result.planata().unwrap()),
        bits(&sequential_matmul(&lhs, &rhs, rows, inner, cols))
    );
}

#[test]
fn matmul_float_repeated_calls_reuse_workers_and_preserve_bits() {
    let (rows, inner, columns) = (9, 31, 11);
    let lhs32 = order_sensitive(rows * inner, 71);
    let rhs32 = order_sensitive(inner * columns, 72);
    let expected32 = sequential_matmul(&lhs32, &rhs32, rows, inner, columns);
    let lhs64 = order_sensitive_f64(rows * inner, 73);
    let rhs64 = order_sensitive_f64(inner * columns, 74);
    let expected64 = sequential_matmul_f64(&lhs64, &rhs64, rows, inner, columns);

    for workers in [1, 2, 3] {
        let mut actual32 = vec![0.0; rows * columns];
        let mut actual64 = vec![0.0; rows * columns];
        for _ in 0..4 {
            matmul_parallel_rows_float(
                &lhs32,
                &rhs32,
                &mut actual32,
                rows,
                inner,
                columns,
                workers,
                matmul_rows_f32,
            );
            matmul_parallel_rows_float(
                &lhs64,
                &rhs64,
                &mut actual64,
                rows,
                inner,
                columns,
                workers,
                matmul_rows_f64,
            );
            assert_eq!(bits(&actual32), bits(&expected32));
            assert_eq!(bits_f64(&actual64), bits_f64(&expected64));
        }
    }

    let warm_threads = matmul_float_pool_threads_started();
    for _ in 0..8 {
        let mut actual = vec![0.0_f32; rows * columns];
        matmul_parallel_rows_float(
            &lhs32,
            &rhs32,
            &mut actual,
            rows,
            inner,
            columns,
            3,
            matmul_rows_f32,
        );
        assert_eq!(bits(&actual), bits(&expected32));
    }
    assert_eq!(matmul_float_pool_threads_started(), warm_threads);
}

fn panicking_float_matmul_kernel(
    _: &[f32],
    _: &[f32],
    _: &mut [f32],
    _: usize,
    _: usize,
    _: usize,
) {
    panic!("injected matmul worker failure");
}

#[test]
fn matmul_float_dense_same_buffer_is_bitwise_correct_with_reused_workers() {
    let n = 9;
    let data = order_sensitive(n * n, 75);
    let expected = sequential_matmul(&data, &data, n, n, n);
    let tensor = Tensor::structa(data, &shape_i64(&[n, n])).unwrap();
    let result = matmul_dense_float(&tensor, &tensor, n, n, n, 3, matmul_rows_f32).unwrap();
    assert_eq!(bits(&result), bits(&expected));
}

#[test]
fn matmul_float_dense_empty_dimensions_keep_zero_results() {
    for workers in [1, 3] {
        let mut empty_inner = vec![7.0_f32; 6];
        matmul_parallel_rows_float(
            &[],
            &[],
            &mut empty_inner,
            2,
            0,
            3,
            workers,
            matmul_rows_f32,
        );
        assert_eq!(empty_inner, vec![0.0; 6]);

        let mut empty_rows = Vec::new();
        matmul_parallel_rows_float(&[], &[], &mut empty_rows, 0, 3, 5, workers, matmul_rows_f32);
        assert!(empty_rows.is_empty());

        let mut empty_columns = Vec::new();
        matmul_parallel_rows_float(
            &[1.0; 6],
            &[],
            &mut empty_columns,
            2,
            3,
            0,
            workers,
            matmul_rows_f32,
        );
        assert!(empty_columns.is_empty());
    }
}

#[test]
fn matmul_float_concurrent_calls_share_the_bounded_executor() {
    let (rows, inner, columns) = (7, 13, 9);
    let lhs = order_sensitive(rows * inner, 77);
    let rhs = order_sensitive(inner * columns, 78);
    let expected = sequential_matmul(&lhs, &rhs, rows, inner, columns);

    std::thread::scope(|scope| {
        let mut calls = Vec::new();
        for _ in 0..4 {
            let lhs = &lhs;
            let rhs = &rhs;
            let expected = &expected;
            calls.push(scope.spawn(move || {
                let mut output = vec![0.0; rows * columns];
                for _ in 0..3 {
                    matmul_parallel_rows_float(
                        lhs,
                        rhs,
                        &mut output,
                        rows,
                        inner,
                        columns,
                        3,
                        matmul_rows_f32,
                    );
                    assert_eq!(bits(&output), bits(expected));
                }
            }));
        }
        for call in calls {
            call.join().unwrap();
        }
    });
}

#[test]
fn matmul_float_worker_panic_joins_borrows_and_pool_remains_usable() {
    let lhs = vec![1.0_f32; 7 * 3];
    let rhs = vec![2.0_f32; 3 * 5];
    let mut output = vec![0.0_f32; 7 * 5];
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        matmul_parallel_rows_float(
            &lhs,
            &rhs,
            &mut output,
            7,
            3,
            5,
            3,
            panicking_float_matmul_kernel,
        );
    }));
    assert!(panic.is_err());

    let expected = sequential_matmul(&lhs, &rhs, 7, 3, 5);
    matmul_parallel_rows_float(&lhs, &rhs, &mut output, 7, 3, 5, 3, matmul_rows_f32);
    assert_eq!(bits(&output), bits(&expected));
}

#[test]
#[ignore = "manual repeated worker-management benchmark; run optimized with --ignored --nocapture --test-threads=1"]
fn matmul_float_repeated_worker_overhead() {
    use std::hint::black_box;
    use std::time::Instant;

    fn scoped_spawn(
        lhs: &[f32],
        rhs: &[f32],
        output: &mut [f32],
        rows: usize,
        inner: usize,
        columns: usize,
        workers: usize,
    ) {
        let rows_per_chunk = rows.div_ceil(workers);
        let chunk_size = rows_per_chunk * columns;
        std::thread::scope(|scope| {
            for (index, output_chunk) in output.chunks_mut(chunk_size).enumerate() {
                let start_row = index * rows_per_chunk;
                let chunk_rows = output_chunk.len() / columns;
                let lhs_chunk = &lhs[start_row * inner..][..chunk_rows * inner];
                scope.spawn(move || {
                    matmul_rows_f32(lhs_chunk, rhs, output_chunk, chunk_rows, inner, columns);
                });
            }
        });
    }

    let (rows, inner, columns, workers) = (9, 31, 11, 3);
    let lhs = order_sensitive(rows * inner, 81);
    let rhs = order_sensitive(inner * columns, 82);
    let expected = sequential_matmul(&lhs, &rhs, rows, inner, columns);
    let mut reused_output = vec![0.0; rows * columns];
    let initialization_start = Instant::now();
    matmul_parallel_rows_float(
        &lhs,
        &rhs,
        &mut reused_output,
        rows,
        inner,
        columns,
        workers,
        matmul_rows_f32,
    );
    let initialization_ns = initialization_start.elapsed().as_nanos();
    assert_eq!(bits(&reused_output), bits(&expected));
    println!(
        "pool initialization plus first call: {initialization_ns} ns; capacity {}",
        matmul_float_pool_capacity()
    );

    let iterations = 250;
    for pair in 0..3 {
        let mut scoped_output = vec![0.0; rows * columns];
        let mut reused_output = vec![0.0; rows * columns];
        let measure = |reuse: bool, output: &mut [f32]| {
            let start = Instant::now();
            for _ in 0..iterations {
                black_box((&lhs, &rhs));
                if reuse {
                    matmul_parallel_rows_float(
                        &lhs,
                        &rhs,
                        output,
                        rows,
                        inner,
                        columns,
                        workers,
                        matmul_rows_f32,
                    );
                } else {
                    scoped_spawn(&lhs, &rhs, output, rows, inner, columns, workers);
                }
                black_box(&*output);
            }
            start.elapsed().as_nanos() / iterations
        };
        let (scoped_ns, reused_ns) = if pair % 2 == 0 {
            (
                measure(false, &mut scoped_output),
                measure(true, &mut reused_output),
            )
        } else {
            let reused = measure(true, &mut reused_output);
            let scoped = measure(false, &mut scoped_output);
            (scoped, reused)
        };
        assert_eq!(bits(&scoped_output), bits(&expected));
        assert_eq!(bits(&reused_output), bits(&expected));
        println!(
            "pair {pair}: scoped-spawn {scoped_ns} ns/call, reused-pool {reused_ns} ns/call, ratio {:.3}x",
            scoped_ns as f64 / reused_ns as f64
        );
    }
}

#[test]
fn float_register_tile_f32_is_bitwise_ascending_k_with_row_and_column_tails() {
    let (rows, inner, columns) = (9, 31, 11);
    let lhs = order_sensitive(rows * inner, 41);
    let rhs = order_sensitive(inner * columns, 42);
    let expected = sequential_matmul(&lhs, &rhs, rows, inner, columns);
    let a = Tensor::structa(lhs.clone(), &shape_i64(&[rows, inner])).unwrap();
    let b = Tensor::structa(rhs.clone(), &shape_i64(&[inner, columns])).unwrap();

    assert_eq!(
        bits(&a.matmul_float(&b).unwrap().planata().unwrap()),
        bits(&expected)
    );
    assert_eq!(
        bits(&a.matmul_parallel_float(&b).unwrap().planata().unwrap()),
        bits(&expected)
    );
    for workers in [2, 3] {
        let mut actual = vec![0.0_f32; rows * columns];
        matmul_parallel_rows_float(
            &lhs,
            &rhs,
            &mut actual,
            rows,
            inner,
            columns,
            workers,
            matmul_rows_f32,
        );
        assert_eq!(bits(&actual), bits(&expected));
    }
}

#[test]
fn float_register_tile_f64_is_bitwise_ascending_k_with_row_and_column_tails() {
    let (rows, inner, columns) = (9, 31, 11);
    let lhs = order_sensitive_f64(rows * inner, 41);
    let rhs = order_sensitive_f64(inner * columns, 42);
    let expected = sequential_matmul_f64(&lhs, &rhs, rows, inner, columns);
    let a = Tensor::structa(lhs.clone(), &shape_i64(&[rows, inner])).unwrap();
    let b = Tensor::structa(rhs.clone(), &shape_i64(&[inner, columns])).unwrap();

    assert_eq!(
        bits_f64(&a.matmul_float(&b).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );
    assert_eq!(
        bits_f64(&a.matmul_parallel_float(&b).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );
    for workers in [2, 3] {
        let mut actual = vec![0.0_f64; rows * columns];
        matmul_parallel_rows_float(
            &lhs,
            &rhs,
            &mut actual,
            rows,
            inner,
            columns,
            workers,
            matmul_rows_f64,
        );
        assert_eq!(bits_f64(&actual), bits_f64(&expected));
    }
}

/// View operands never take the float kernels: a non-standard-layout receiver
/// or argument sends `matmul_float` and `matmul_parallel_float` back to the
/// general contraction, whose per-element ascending-k fold matches the
/// sequential reference bitwise. Transposes and slices both carry view
/// layers, so every case here exercises the per-element path.
#[test]
fn matmul_float_view_operands_fall_back_and_preserve_bits_f32() {
    let (rows, inner, cols) = (6, 11, 4);

    // A transposed receiver: stored as [inner, rows], viewed as [rows, inner].
    let stored = order_sensitive(inner * rows, 83);
    let rhs = order_sensitive(inner * cols, 84);
    let mut lhs = vec![0.0_f32; rows * inner];
    for row in 0..rows {
        for k in 0..inner {
            lhs[row * inner + k] = stored[k * rows + row];
        }
    }
    let expected = sequential_matmul(&lhs, &rhs, rows, inner, cols);
    let transposed = Tensor::structa(stored, &shape_i64(&[inner, rows]))
        .unwrap()
        .transpose_rank2()
        .unwrap();
    let b = Tensor::structa(rhs, &shape_i64(&[inner, cols])).unwrap();
    assert_eq!(
        bits(&transposed.matmul_float(&b).unwrap().planata().unwrap()),
        bits(&expected)
    );
    assert_eq!(
        bits(
            &transposed
                .matmul_parallel_float(&b)
                .unwrap()
                .planata()
                .unwrap(),
        ),
        bits(&expected)
    );

    // A transposed argument: stored as [cols, inner], viewed as [inner, cols].
    let lhs = order_sensitive(rows * inner, 85);
    let stored = order_sensitive(cols * inner, 86);
    let mut rhs = vec![0.0_f32; inner * cols];
    for k in 0..inner {
        for col in 0..cols {
            rhs[k * cols + col] = stored[col * inner + k];
        }
    }
    let expected = sequential_matmul(&lhs, &rhs, rows, inner, cols);
    let a = Tensor::structa(lhs, &shape_i64(&[rows, inner])).unwrap();
    let transposed = Tensor::structa(stored, &shape_i64(&[cols, inner]))
        .unwrap()
        .transpose_rank2()
        .unwrap();
    assert_eq!(
        bits(&a.matmul_float(&transposed).unwrap().planata().unwrap()),
        bits(&expected)
    );
    assert_eq!(
        bits(
            &a.matmul_parallel_float(&transposed)
                .unwrap()
                .planata()
                .unwrap(),
        ),
        bits(&expected)
    );

    // A step-2 row slice of the receiver keeps its view layer: logical row r
    // is parent row 2r + 1 of an eight-row parent.
    let sliced_rows = 3;
    let parent_rows = sliced_rows * 2 + 2;
    let parent = order_sensitive(parent_rows * inner, 87);
    let mut lhs = Vec::with_capacity(sliced_rows * inner);
    for row in 0..sliced_rows {
        lhs.extend_from_slice(&parent[(2 * row + 1) * inner..][..inner]);
    }
    let rhs = order_sensitive(inner * cols, 88);
    let expected = sequential_matmul(&lhs, &rhs, sliced_rows, inner, cols);
    let sliced = Tensor::structa(parent, &shape_i64(&[parent_rows, inner]))
        .unwrap()
        .sectio_strided(1, (2 * sliced_rows + 1) as i64, 2)
        .unwrap();
    let b = Tensor::structa(rhs, &shape_i64(&[inner, cols])).unwrap();
    assert_eq!(
        bits(&sliced.matmul_float(&b).unwrap().planata().unwrap()),
        bits(&expected)
    );
    assert_eq!(
        bits(&sliced.matmul_parallel_float(&b).unwrap().planata().unwrap()),
        bits(&expected)
    );

    // A step-2 row slice of the argument walks the contraction axis:
    // logical row k is parent row 2k of a [2 * inner, cols] parent.
    let (rows, cols) = (5, 3);
    let lhs = order_sensitive(rows * inner, 89);
    let parent = order_sensitive(inner * 2 * cols, 90);
    let rhs: Vec<f32> = (0..inner)
        .flat_map(|k| parent[2 * k * cols..][..cols].to_vec())
        .collect();
    let expected = sequential_matmul(&lhs, &rhs, rows, inner, cols);
    let a = Tensor::structa(lhs, &shape_i64(&[rows, inner])).unwrap();
    let sliced = Tensor::structa(parent, &shape_i64(&[inner * 2, cols]))
        .unwrap()
        .sectio_strided(0, (inner * 2) as i64, 2)
        .unwrap();
    assert_eq!(
        bits(&a.matmul_float(&sliced).unwrap().planata().unwrap()),
        bits(&expected)
    );
    assert_eq!(
        bits(&a.matmul_parallel_float(&sliced).unwrap().planata().unwrap()),
        bits(&expected)
    );
}

#[test]
fn matmul_float_view_operands_fall_back_and_preserve_bits_f64() {
    let (rows, inner, cols) = (6, 11, 4);

    // A transposed receiver: stored as [inner, rows], viewed as [rows, inner].
    let stored = order_sensitive_f64(inner * rows, 83);
    let rhs = order_sensitive_f64(inner * cols, 84);
    let mut lhs = vec![0.0_f64; rows * inner];
    for row in 0..rows {
        for k in 0..inner {
            lhs[row * inner + k] = stored[k * rows + row];
        }
    }
    let expected = sequential_matmul_f64(&lhs, &rhs, rows, inner, cols);
    let transposed = Tensor::structa(stored, &shape_i64(&[inner, rows]))
        .unwrap()
        .transpose_rank2()
        .unwrap();
    let b = Tensor::structa(rhs, &shape_i64(&[inner, cols])).unwrap();
    assert_eq!(
        bits_f64(&transposed.matmul_float(&b).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );
    assert_eq!(
        bits_f64(
            &transposed
                .matmul_parallel_float(&b)
                .unwrap()
                .planata()
                .unwrap(),
        ),
        bits_f64(&expected)
    );

    // A transposed argument: stored as [cols, inner], viewed as [inner, cols].
    let lhs = order_sensitive_f64(rows * inner, 85);
    let stored = order_sensitive_f64(cols * inner, 86);
    let mut rhs = vec![0.0_f64; inner * cols];
    for k in 0..inner {
        for col in 0..cols {
            rhs[k * cols + col] = stored[col * inner + k];
        }
    }
    let expected = sequential_matmul_f64(&lhs, &rhs, rows, inner, cols);
    let a = Tensor::structa(lhs, &shape_i64(&[rows, inner])).unwrap();
    let transposed = Tensor::structa(stored, &shape_i64(&[cols, inner]))
        .unwrap()
        .transpose_rank2()
        .unwrap();
    assert_eq!(
        bits_f64(&a.matmul_float(&transposed).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );
    assert_eq!(
        bits_f64(
            &a.matmul_parallel_float(&transposed)
                .unwrap()
                .planata()
                .unwrap(),
        ),
        bits_f64(&expected)
    );

    // A step-2 row slice of the receiver keeps its view layer: logical row r
    // is parent row 2r + 1 of an eight-row parent.
    let sliced_rows = 3;
    let parent_rows = sliced_rows * 2 + 2;
    let parent = order_sensitive_f64(parent_rows * inner, 87);
    let mut lhs = Vec::with_capacity(sliced_rows * inner);
    for row in 0..sliced_rows {
        lhs.extend_from_slice(&parent[(2 * row + 1) * inner..][..inner]);
    }
    let rhs = order_sensitive_f64(inner * cols, 88);
    let expected = sequential_matmul_f64(&lhs, &rhs, sliced_rows, inner, cols);
    let sliced = Tensor::structa(parent, &shape_i64(&[parent_rows, inner]))
        .unwrap()
        .sectio_strided(1, (2 * sliced_rows + 1) as i64, 2)
        .unwrap();
    let b = Tensor::structa(rhs, &shape_i64(&[inner, cols])).unwrap();
    assert_eq!(
        bits_f64(&sliced.matmul_float(&b).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );
    assert_eq!(
        bits_f64(&sliced.matmul_parallel_float(&b).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );

    // A step-2 row slice of the argument walks the contraction axis:
    // logical row k is parent row 2k of a [2 * inner, cols] parent.
    let (rows, cols) = (5, 3);
    let lhs = order_sensitive_f64(rows * inner, 89);
    let parent = order_sensitive_f64(inner * 2 * cols, 90);
    let rhs: Vec<f64> = (0..inner)
        .flat_map(|k| parent[2 * k * cols..][..cols].to_vec())
        .collect();
    let expected = sequential_matmul_f64(&lhs, &rhs, rows, inner, cols);
    let a = Tensor::structa(lhs, &shape_i64(&[rows, inner])).unwrap();
    let sliced = Tensor::structa(parent, &shape_i64(&[inner * 2, cols]))
        .unwrap()
        .sectio_strided(0, (inner * 2) as i64, 2)
        .unwrap();
    assert_eq!(
        bits_f64(&a.matmul_float(&sliced).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );
    assert_eq!(
        bits_f64(&a.matmul_parallel_float(&sliced).unwrap().planata().unwrap()),
        bits_f64(&expected)
    );
}

/// Shape fallbacks through the float entry points: a rank-3 receiver, a
/// rank-1 argument and an empty inner dimension keep the general
/// contraction's bits, and dimension or rank mismatches keep its errors.
#[test]
fn matmul_float_shape_fallbacks_preserve_bits_and_errors_f32() {
    // A rank-3 receiver broadcasts one argument matrix over both batches.
    let (batches, rows, inner, cols) = (2, 3, 5, 4);
    let lhs = order_sensitive(batches * rows * inner, 91);
    let rhs = order_sensitive(inner * cols, 92);
    let mut expected = Vec::new();
    for batch in 0..batches {
        expected.extend(sequential_matmul(
            &lhs[batch * rows * inner..][..rows * inner],
            &rhs,
            rows,
            inner,
            cols,
        ));
    }
    let a = Tensor::structa(lhs, &shape_i64(&[batches, rows, inner])).unwrap();
    let b = Tensor::structa(rhs, &shape_i64(&[inner, cols])).unwrap();
    for result in [
        a.matmul_float(&b).unwrap(),
        a.matmul_parallel_float(&b).unwrap(),
    ] {
        assert_eq!(result.magnitudines(), shape_i64(&[batches, rows, cols]));
        assert_eq!(bits(&result.planata().unwrap()), bits(&expected));
    }

    // A rank-1 argument contracts to a vector.
    let lhs = order_sensitive(rows * inner, 93);
    let rhs = order_sensitive(inner, 94);
    let expected = sequential_matmul(&lhs, &rhs, rows, inner, 1);
    let a = Tensor::structa(lhs, &shape_i64(&[rows, inner])).unwrap();
    let v = Tensor::structa(rhs, &shape_i64(&[inner])).unwrap();
    for result in [
        a.matmul_float(&v).unwrap(),
        a.matmul_parallel_float(&v).unwrap(),
    ] {
        assert_eq!(result.magnitudines(), shape_i64(&[rows]));
        assert_eq!(bits(&result.planata().unwrap()), bits(&expected));
    }

    // An empty inner dimension keeps the zeroed dense output.
    let empty_lhs = Tensor::<f32>::structa(Vec::new(), &[2, 0]).unwrap();
    let empty_rhs = Tensor::<f32>::structa(Vec::new(), &[0, 3]).unwrap();
    for result in [
        empty_lhs.matmul_float(&empty_rhs).unwrap(),
        empty_lhs.matmul_parallel_float(&empty_rhs).unwrap(),
    ] {
        assert_eq!(result.magnitudines(), vec![2, 3]);
        assert_eq!(result.planata().unwrap(), vec![0.0_f32; 6]);
    }

    // Mismatched shapes and ranks keep the general contraction's errors.
    let a = Tensor::<f32>::structa(vec![1.0; 6], &[2, 3]).unwrap();
    let wide = Tensor::<f32>::structa(vec![1.0; 8], &[4, 2]).unwrap();
    assert_eq!(
        a.matmul_float(&wide).unwrap_err(),
        ERR_MATMUL_INNER_DIMENSION
    );
    assert_eq!(
        a.matmul_parallel_float(&wide).unwrap_err(),
        ERR_MATMUL_INNER_DIMENSION
    );
    let vector = Tensor::<f32>::structa(vec![1.0; 3], &[3]).unwrap();
    assert_eq!(
        vector.matmul_float(&a).unwrap_err(),
        ERR_MATMUL_RECEIVER_RANK
    );
    assert_eq!(
        vector.matmul_parallel_float(&a).unwrap_err(),
        ERR_MATMUL_RECEIVER_RANK
    );
    assert_eq!(
        a.matmul_float(&Tensor::<f32>::vacua()).unwrap_err(),
        ERR_MATMUL_ARGUMENT_RANK
    );
}

#[test]
fn matmul_float_shape_fallbacks_preserve_bits_and_errors_f64() {
    // A rank-3 receiver broadcasts one argument matrix over both batches.
    let (batches, rows, inner, cols) = (2, 3, 5, 4);
    let lhs = order_sensitive_f64(batches * rows * inner, 91);
    let rhs = order_sensitive_f64(inner * cols, 92);
    let mut expected = Vec::new();
    for batch in 0..batches {
        expected.extend(sequential_matmul_f64(
            &lhs[batch * rows * inner..][..rows * inner],
            &rhs,
            rows,
            inner,
            cols,
        ));
    }
    let a = Tensor::structa(lhs, &shape_i64(&[batches, rows, inner])).unwrap();
    let b = Tensor::structa(rhs, &shape_i64(&[inner, cols])).unwrap();
    for result in [
        a.matmul_float(&b).unwrap(),
        a.matmul_parallel_float(&b).unwrap(),
    ] {
        assert_eq!(result.magnitudines(), shape_i64(&[batches, rows, cols]));
        assert_eq!(bits_f64(&result.planata().unwrap()), bits_f64(&expected));
    }

    // A rank-1 argument contracts to a vector.
    let lhs = order_sensitive_f64(rows * inner, 93);
    let rhs = order_sensitive_f64(inner, 94);
    let expected = sequential_matmul_f64(&lhs, &rhs, rows, inner, 1);
    let a = Tensor::structa(lhs, &shape_i64(&[rows, inner])).unwrap();
    let v = Tensor::structa(rhs, &shape_i64(&[inner])).unwrap();
    for result in [
        a.matmul_float(&v).unwrap(),
        a.matmul_parallel_float(&v).unwrap(),
    ] {
        assert_eq!(result.magnitudines(), shape_i64(&[rows]));
        assert_eq!(bits_f64(&result.planata().unwrap()), bits_f64(&expected));
    }

    // An empty inner dimension keeps the zeroed dense output.
    let empty_lhs = Tensor::<f64>::structa(Vec::new(), &[2, 0]).unwrap();
    let empty_rhs = Tensor::<f64>::structa(Vec::new(), &[0, 3]).unwrap();
    for result in [
        empty_lhs.matmul_float(&empty_rhs).unwrap(),
        empty_lhs.matmul_parallel_float(&empty_rhs).unwrap(),
    ] {
        assert_eq!(result.magnitudines(), vec![2, 3]);
        assert_eq!(result.planata().unwrap(), vec![0.0_f64; 6]);
    }

    // Mismatched shapes and ranks keep the general contraction's errors.
    let a = Tensor::<f64>::structa(vec![1.0; 6], &[2, 3]).unwrap();
    let wide = Tensor::<f64>::structa(vec![1.0; 8], &[4, 2]).unwrap();
    assert_eq!(
        a.matmul_float(&wide).unwrap_err(),
        ERR_MATMUL_INNER_DIMENSION
    );
    assert_eq!(
        a.matmul_parallel_float(&wide).unwrap_err(),
        ERR_MATMUL_INNER_DIMENSION
    );
    let vector = Tensor::<f64>::structa(vec![1.0; 3], &[3]).unwrap();
    assert_eq!(
        vector.matmul_float(&a).unwrap_err(),
        ERR_MATMUL_RECEIVER_RANK
    );
    assert_eq!(
        vector.matmul_parallel_float(&a).unwrap_err(),
        ERR_MATMUL_RECEIVER_RANK
    );
    assert_eq!(
        a.matmul_float(&Tensor::<f64>::vacua()).unwrap_err(),
        ERR_MATMUL_ARGUMENT_RANK
    );
}

#[test]
fn float_register_tile_keeps_view_batch_and_error_fallbacks() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
    let transposed = base.transpose_rank2().unwrap();
    let rhs = Tensor::structa(vec![2.0_f32, 1.0, 0.0, 3.0, 2.0, 1.0], &[3, 2]).unwrap();
    let result = transposed.matmul_float(&rhs).unwrap();
    assert_eq!(result.magnitudines(), vec![2, 2]);
    assert_eq!(result.planata().unwrap(), vec![12.0, 15.0, 16.0, 20.0]);

    let batched = Tensor::structa(vec![1.0_f32; 2 * 2 * 3], &[2, 2, 3]).unwrap();
    let batch_rhs = Tensor::structa(vec![2.0_f32; 3 * 2], &[3, 2]).unwrap();
    assert_eq!(
        batched
            .matmul_parallel_float(&batch_rhs)
            .unwrap()
            .planata()
            .unwrap(),
        vec![6.0_f32; 2 * 2 * 2]
    );

    let mismatched = Tensor::structa(vec![1.0_f32; 4], &[2, 2]).unwrap();
    assert_eq!(
        mismatched.matmul_float(&rhs).unwrap_err(),
        ERR_MATMUL_INNER_DIMENSION
    );
}

#[test]
fn matmul_parallel_rows_f32_preserves_order_with_two_and_three_worker_row_chunks() {
    let (rows, cols) = (7, 11);
    for inner in [0, 1, 63, 64, 65, 130] {
        let lhs = order_sensitive(rows * inner, 41);
        let rhs = order_sensitive(inner * cols, 42);
        let expected = sequential_matmul(&lhs, &rhs, rows, inner, cols);

        for workers in [2, 3] {
            let mut result = vec![0.0_f32; rows * cols];
            matmul_parallel_rows(&lhs, &rhs, &mut result, rows, inner, cols, workers);
            assert_eq!(bits(&result), bits(&expected));
        }
    }
}

#[test]
fn matmul_parallel_rows_f64_preserves_order_with_two_and_three_worker_row_chunks() {
    let (rows, cols) = (7, 11);
    for inner in [0, 1, 63, 64, 65, 130] {
        let lhs = order_sensitive_f64(rows * inner, 41);
        let rhs = order_sensitive_f64(inner * cols, 42);
        let expected = sequential_matmul_f64(&lhs, &rhs, rows, inner, cols);

        for workers in [2, 3] {
            let mut result = vec![0.0_f64; rows * cols];
            matmul_parallel_rows(&lhs, &rhs, &mut result, rows, inner, cols, workers);
            assert_eq!(bits_f64(&result), bits_f64(&expected));
        }
    }
}

#[test]
fn matmul_rows_preserves_empty_product_results() {
    let mut empty_inner = vec![7_i64; 6];
    matmul_rows(&[], &[], &mut empty_inner, 2, 0, 3);
    assert_eq!(empty_inner, vec![7; 6]);

    let mut empty_columns = Vec::new();
    matmul_rows(&[1_i64, 2, 3, 4, 5, 6], &[], &mut empty_columns, 2, 3, 0);
    assert_eq!(empty_columns, Vec::<i64>::new());
}

/// The unblocked reference for the generic contraction: every output element
/// is a left fold of products in ascending `k` starting from `Default`.
fn sequential_matmul_generic<T>(
    lhs: &[T],
    rhs: &[T],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<T>
where
    T: MatmulElement,
{
    let mut out = vec![T::default(); rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut acc = T::Accumulator::default();
            for k in 0..inner {
                acc = acc
                    + T::Accumulator::from(lhs[row * inner + k])
                        * T::Accumulator::from(rhs[k * cols + col]);
            }
            out[row * cols + col] = T::round_cell(acc);
        }
    }
    out
}

#[test]
fn matmul_rows_k_blocks_stay_bit_identical_to_the_unblocked_contraction() {
    let (rows, cols) = (5, 7);
    for inner in [0, 1, 63, 64, 65, 130] {
        let int_lhs: Vec<i64> = (0..rows * inner)
            .map(|index| (index % 13) as i64 - 6)
            .collect();
        let int_rhs: Vec<i64> = (0..inner * cols)
            .map(|index| (index % 11) as i64 - 5)
            .collect();
        let mut int_out = vec![0_i64; rows * cols];
        matmul_rows(&int_lhs, &int_rhs, &mut int_out, rows, inner, cols);
        assert_eq!(
            int_out,
            sequential_matmul_generic(&int_lhs, &int_rhs, rows, inner, cols)
        );

        let f32_lhs = order_sensitive(rows * inner, 71);
        let f32_rhs = order_sensitive(inner * cols, 72);
        let mut f32_out = vec![0.0_f32; rows * cols];
        matmul_rows(&f32_lhs, &f32_rhs, &mut f32_out, rows, inner, cols);
        assert_eq!(
            bits(&f32_out),
            bits(&sequential_matmul_generic(
                &f32_lhs, &f32_rhs, rows, inner, cols
            ))
        );

        let f64_lhs = order_sensitive_f64(rows * inner, 73);
        let f64_rhs = order_sensitive_f64(inner * cols, 74);
        let mut f64_out = vec![0.0_f64; rows * cols];
        matmul_rows(&f64_lhs, &f64_rhs, &mut f64_out, rows, inner, cols);
        assert_eq!(
            bits_f64(&f64_out),
            bits_f64(&sequential_matmul_generic(
                &f64_lhs, &f64_rhs, rows, inner, cols
            ))
        );
    }
}

#[test]
fn matmul_parallel_rows_runs_integer_chunks_on_pool_workers() {
    let (rows, inner, cols) = (64, 64, 64);
    let lhs: Vec<i64> = (0..rows * inner)
        .map(|index| (index % 17) as i64 - 8)
        .collect();
    let rhs: Vec<i64> = (0..inner * cols)
        .map(|index| (index % 13) as i64 - 6)
        .collect();
    let mut out = vec![0_i64; rows * cols];
    matmul_parallel_rows(&lhs, &rhs, &mut out, rows, inner, cols, 4);
    assert_eq!(
        out,
        sequential_matmul_generic(&lhs, &rhs, rows, inner, cols)
    );
    assert!(
        matmul_parallel_rows_pool_chunks_on_workers() > 0,
        "matmul_parallel_rows chunks must run on matmul_float_pool workers"
    );
}

#[test]
fn matmul_parallel_rows_integer_products_reuse_the_warmed_pool_threads() {
    let (rows, inner, cols) = (64, 64, 64);
    let lhs: Vec<i64> = (0..rows * inner)
        .map(|index| (index % 17) as i64 - 8)
        .collect();
    let rhs: Vec<i64> = (0..inner * cols)
        .map(|index| (index % 13) as i64 - 6)
        .collect();
    let mut warm_up = vec![0_i64; rows * cols];
    matmul_parallel_rows(&lhs, &rhs, &mut warm_up, rows, inner, cols, 4);
    let warm_threads = matmul_float_pool_threads_started();
    assert!(warm_threads > 0);

    for _ in 0..8 {
        let mut out = vec![0_i64; rows * cols];
        matmul_parallel_rows(&lhs, &rhs, &mut out, rows, inner, cols, 4);
        assert_eq!(
            out,
            sequential_matmul_generic(&lhs, &rhs, rows, inner, cols)
        );
    }
    assert_eq!(matmul_float_pool_threads_started(), warm_threads);
}

#[test]
fn matmul_parallel_dense_same_buffer_locks_once_with_two_workers() {
    let n = 7;
    let data = order_sensitive(n * n, 61);
    let a = Tensor::structa(data.clone(), &shape_i64(&[n, n])).unwrap();
    let result = matmul_parallel_dense(&a, &a, n, n, n, 2).unwrap();

    assert_eq!(
        bits(&result),
        bits(&sequential_matmul(&data, &data, n, n, n))
    );
}

#[test]
#[ignore = "manual crossover measurement; run optimized with --ignored --nocapture"]
fn matmul_parallel_float_crossover_measurement() {
    fn measure<T>(
        name: &str,
        rows: usize,
        inner: usize,
        columns: usize,
        lhs: Vec<T>,
        rhs: Vec<T>,
        kernel: fn(&[T], &[T], &mut [T], usize, usize, usize),
        bits: fn(&[T]) -> Vec<u64>,
    ) where
        T: Copy + Default + Send + Sync + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
    {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        let lhs = Tensor::from_contiguous(lhs, vec![rows, inner]);
        let rhs = Tensor::from_contiguous(rhs, vec![inner, columns]);
        let workers = matmul_parallel_worker_count(rows);
        let run = |count| {
            matmul_dense_float(&lhs, &rhs, rows, inner, columns, count, kernel)
                .expect("dense crossover shape")
        };
        let serial = run(1);
        let parallel = run(workers);
        assert_eq!(
            bits(&serial),
            bits(&parallel),
            "{name} changed output order"
        );
        let mut serial_times = Vec::with_capacity(7);
        let mut parallel_times = Vec::with_capacity(7);
        for sample in 0..7 {
            let (first, second) = if sample % 2 == 0 {
                (1, workers)
            } else {
                (workers, 1)
            };
            let started = Instant::now();
            black_box(run(first));
            let first_time = started.elapsed();
            let started = Instant::now();
            black_box(run(second));
            let second_time = started.elapsed();
            if first == 1 {
                serial_times.push(first_time);
                parallel_times.push(second_time);
            } else {
                parallel_times.push(first_time);
                serial_times.push(second_time);
            }
        }
        serial_times.sort_unstable();
        parallel_times.sort_unstable();
        let serial_median = serial_times[3];
        let parallel_median = parallel_times[3];
        println!(
            "{name} {rows}x{inner}x{columns} products={} workers={workers}: serial={:?} parallel={:?} speedup={:.3}x",
            rows * inner * columns,
            serial_median,
            parallel_median,
            serial_median.as_secs_f64() / parallel_median.as_secs_f64(),
        );
        assert!(serial_median > Duration::ZERO && parallel_median > Duration::ZERO);
    }

    // Generic dense workloads around the candidate boundary, including shapes
    // where row counts and matrix aspect ratios differ. The timings are medians
    // of alternating, allocation-inclusive samples; no scenario code is used.
    let shapes = [
        (32, 64, 32),
        (64, 64, 64),
        (96, 96, 96),
        (128, 128, 128),
        (192, 192, 192),
        (256, 256, 256),
        (16, 256, 256),
        (64, 128, 256),
        (256, 64, 128),
    ];
    for (rows, inner, columns) in shapes {
        let lhs_f32 = (0..rows * inner)
            .map(|index| (i32::try_from(index % 31).unwrap() - 15) as f32 / 16.0)
            .collect::<Vec<_>>();
        let rhs_f32 = (0..inner * columns)
            .map(|index| (i32::try_from(index % 29).unwrap() - 14) as f32 / 16.0)
            .collect::<Vec<_>>();
        measure(
            "f32",
            rows,
            inner,
            columns,
            lhs_f32,
            rhs_f32,
            matmul_rows_f32,
            |values| {
                values
                    .iter()
                    .map(|value| u64::from(value.to_bits()))
                    .collect()
            },
        );

        let lhs_f64 = (0..rows * inner)
            .map(|index| (i32::try_from(index % 31).unwrap() - 15) as f64 / 16.0)
            .collect::<Vec<_>>();
        let rhs_f64 = (0..inner * columns)
            .map(|index| (i32::try_from(index % 29).unwrap() - 14) as f64 / 16.0)
            .collect::<Vec<_>>();
        measure(
            "f64",
            rows,
            inner,
            columns,
            lhs_f64,
            rhs_f64,
            matmul_rows_f64,
            |values| values.iter().map(|value| value.to_bits()).collect(),
        );
    }
}

#[test]
fn parallel_matmul_product_crossover_keeps_subthreshold_shapes_serial() {
    assert!(!matmul_parallel_product_is_large_enough(64, 64, 64));
    assert!(!matmul_parallel_product_is_large_enough(192, 192, 192));
    assert!(matmul_parallel_product_is_large_enough(250, 250, 256));
    assert!(matmul_parallel_product_is_large_enough(256, 256, 256));
}

#[test]
fn matmul_dense_matrix_vector_is_bit_identical_to_the_sequential_contraction() {
    let (rows, inner) = (9, 40);
    let lhs = order_sensitive(rows * inner, 3);
    let rhs = order_sensitive(inner, 4);
    let a = Tensor::structa(lhs.clone(), &[rows as i64, inner as i64]).unwrap();
    let v = Tensor::structa(rhs.clone(), &[inner as i64]).unwrap();

    let result = a.matmul(&v).unwrap();

    assert_eq!(result.magnitudines(), vec![rows as i64]);
    assert_eq!(
        bits(&result.planata().unwrap()),
        bits(&sequential_matmul(&lhs, &rhs, rows, inner, 1))
    );
}

/// `std::sync::Mutex` is not reentrant: an operand sharing its buffer with the
/// receiver (`a·a`, or a clone) must lock it once.
#[test]
fn matmul_of_a_tensor_with_itself_locks_the_shared_buffer_once() {
    let n = 12;
    let data = order_sensitive(n * n, 5);
    let a = Tensor::structa(data.clone(), &[n as i64, n as i64]).unwrap();
    let alias = a.clone();
    let expected = sequential_matmul(&data, &data, n, n, n);

    assert_eq!(
        bits(&a.matmul(&a).unwrap().planata().unwrap()),
        bits(&expected)
    );
    assert_eq!(
        bits(&a.matmul(&alias).unwrap().planata().unwrap()),
        bits(&expected)
    );
}

#[test]
fn matmul_broadcasts_trailing_batches_over_one_rhs_matrix() {
    // Receiver batches [2, 3]; the argument has one batch axis [2], so each
    // argument matrix serves three receiver batches.
    let (outer, trailing, rows, inner, cols) = (2, 3, 4, 6, 5);
    let lhs = order_sensitive(outer * trailing * rows * inner, 6);
    let rhs = order_sensitive(outer * inner * cols, 7);
    let a = Tensor::structa(
        lhs.clone(),
        &[outer as i64, trailing as i64, rows as i64, inner as i64],
    )
    .unwrap();
    let b = Tensor::structa(rhs.clone(), &[outer as i64, inner as i64, cols as i64]).unwrap();

    let result = a.matmul(&b).unwrap();

    let mut expected = Vec::new();
    for batch in 0..outer * trailing {
        let lhs_matrix = &lhs[batch * rows * inner..][..rows * inner];
        let rhs_matrix = &rhs[(batch / trailing) * inner * cols..][..inner * cols];
        expected.extend(sequential_matmul(lhs_matrix, rhs_matrix, rows, inner, cols));
    }
    assert_eq!(
        result.magnitudines(),
        vec![outer as i64, trailing as i64, rows as i64, cols as i64]
    );
    assert_eq!(bits(&result.planata().unwrap()), bits(&expected));
}

/// A transposed operand is a strides-only view, not a standard layout: it
/// takes the strided path and must still match the sequential contraction.
#[test]
fn matmul_with_a_transposed_receiver_matches_the_sequential_contraction() {
    let (rows, inner, cols) = (6, 11, 4);
    let stored = order_sensitive(inner * rows, 8); // stored as [inner, rows]
    let rhs = order_sensitive(inner * cols, 9);
    let transposed = Tensor::structa(stored.clone(), &[inner as i64, rows as i64])
        .unwrap()
        .transpose_rank2()
        .unwrap();
    let b = Tensor::structa(rhs.clone(), &[inner as i64, cols as i64]).unwrap();

    let result = transposed.matmul(&b).unwrap();

    let mut lhs = vec![0.0_f32; rows * inner];
    for row in 0..rows {
        for k in 0..inner {
            lhs[row * inner + k] = stored[k * rows + row];
        }
    }
    assert_eq!(
        bits(&result.planata().unwrap()),
        bits(&sequential_matmul(&lhs, &rhs, rows, inner, cols))
    );
}

#[test]
fn matmul_with_a_transposed_argument_matches_the_sequential_contraction() {
    let (rows, inner, cols) = (5, 13, 7);
    let lhs = order_sensitive(rows * inner, 10);
    let stored = order_sensitive(cols * inner, 11); // stored as [cols, inner]
    let a = Tensor::structa(lhs.clone(), &[rows as i64, inner as i64]).unwrap();
    let transposed = Tensor::structa(stored.clone(), &[cols as i64, inner as i64])
        .unwrap()
        .transpose_rank2()
        .unwrap();

    let result = a.matmul(&transposed).unwrap();

    let mut rhs = vec![0.0_f32; inner * cols];
    for k in 0..inner {
        for col in 0..cols {
            rhs[k * cols + col] = stored[col * inner + k];
        }
    }
    assert_eq!(
        bits(&result.planata().unwrap()),
        bits(&sequential_matmul(&lhs, &rhs, rows, inner, cols))
    );
}

#[test]
fn matmul_with_a_strided_vector_argument_matches_the_sequential_contraction() {
    let (rows, inner) = (4, 5);
    let lhs = order_sensitive(rows * inner, 12);
    let wide = order_sensitive(inner * 2, 13);
    let a = Tensor::structa(lhs.clone(), &[rows as i64, inner as i64]).unwrap();
    // Every other element of a ten-element buffer: a rank-1 view of length 5.
    let strided = Tensor::structa(wide.clone(), &[(inner * 2) as i64])
        .unwrap()
        .sectio_strided(0, (inner * 2) as i64, 2)
        .unwrap();

    let result = a.matmul(&strided).unwrap();

    let vector: Vec<f32> = wide.iter().step_by(2).copied().collect();
    assert_eq!(
        bits(&result.planata().unwrap()),
        bits(&sequential_matmul(&lhs, &vector, rows, inner, 1))
    );
}

#[test]
fn matmul_over_an_empty_inner_dimension_yields_zeros() {
    let a: Tensor<f32> = Tensor::structa(Vec::new(), &[2, 0]).unwrap();
    let b: Tensor<f32> = Tensor::structa(Vec::new(), &[0, 3]).unwrap();

    let result = a.matmul(&b).unwrap();

    assert_eq!(result.magnitudines(), vec![2, 3]);
    assert_eq!(result.planata().unwrap(), vec![0.0; 6]);
}

#[test]
fn matmul_dense_works_for_non_copy_free_integer_elements() {
    // The bound is `Clone + Default + Add + Mul`, not `Copy` or float: the
    // fast path must hold for any such element type.
    let a = Tensor::structa(vec![1_i64, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let b = Tensor::structa(vec![7_i64, 8, 9, 10, 11, 12], &[3, 2]).unwrap();

    assert_eq!(
        a.matmul(&b).unwrap().planata().unwrap(),
        vec![58, 64, 139, 154]
    );
}

#[test]
fn matmul_rejects_nonmatching_batch_prefix() {
    let lhs = Tensor::structa(vec![1.0f32; 8], &[2, 2, 2]).unwrap();
    let rhs = Tensor::structa(vec![1.0f32; 6], &[3, 2, 1]).unwrap();

    assert_eq!(lhs.matmul(&rhs).unwrap_err(), ERR_MATMUL_BATCH_DIMENSION);
}

#[test]
fn matmul_receiver_rank_rejects_with_error() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let b = Tensor::structa(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    assert_eq!(a.matmul(&b).unwrap_err(), ERR_MATMUL_RECEIVER_RANK);
}

#[test]
fn matmul_argument_rank_rejects_with_error() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = Tensor::<f32>::vacua();
    assert_eq!(a.matmul(&b).unwrap_err(), ERR_MATMUL_ARGUMENT_RANK);
}

#[test]
fn matmul_inner_mismatch_rejects_with_error() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = Tensor::structa(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2]).unwrap();
    assert_eq!(a.matmul(&b).unwrap_err(), ERR_MATMUL_INNER_DIMENSION);
}

#[test]
fn matmul_rejects_overflowing_result_shape_before_allocation() {
    let a = Tensor::<f32>::crea(&[i64::MAX, 0], 0.0).expect("zero-element huge receiver");
    let b = Tensor::<f32>::crea(&[0, 2], 0.0).expect("zero-element argument");

    assert_eq!(a.matmul(&b).unwrap_err(), ERR_ELEMENT_COUNT_OVERFLOW);
}

#[test]
fn layernorm_borrows_distinct_standard_operands() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let gamma = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let beta = Tensor::structa(vec![0.0f32, 0.5, 1.0], &[3]).unwrap();
    input.data.lock().unwrap().push(99.0);
    {
        let single = input.logical_read().unwrap();
        assert!(matches!(&single, super::LogicalRead::Borrowed { .. }));
        assert_eq!(single.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    let reads = super::acquire_layernorm_reads(&input, Some(&gamma), Some(&beta)).unwrap();

    assert_eq!(reads.guards.len(), 3);
    assert!(reads.owned.iter().all(Option::is_none));
    assert_eq!(reads.get(0), Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]));
    assert_eq!(reads.get(1), Some(&[1.0, 2.0, 3.0][..]));
    assert_eq!(reads.get(2), Some(&[0.0, 0.5, 1.0][..]));
    assert!(reads.guards.windows(2).all(|pair| pair[0].0 < pair[1].0));
}

#[test]
fn layernorm_snapshots_later_standard_alias_of_a_view() {
    let base = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]).unwrap();
    let input = base.sectio_strided(0, 6, 2).unwrap();
    let standard_alias = Tensor {
        data: Arc::clone(&base.data),
        shape: vec![3],
        strides: vec![1],
        offset: 0,
        logical_view: None,
    };

    let reads = super::acquire_layernorm_reads(&input, Some(&standard_alias), None).unwrap();

    assert_eq!(reads.owned[0].as_deref(), Some(&[1.0, 3.0, 5.0][..]));
    assert_eq!(reads.owned[1].as_deref(), Some(&[1.0, 2.0, 3.0][..]));
    assert!(reads.guards.is_empty());
}

#[test]
fn layernorm_reads_strided_input_view() {
    let base = Tensor::structa(vec![1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0], &[3, 2]).unwrap();
    let input = base.transpose_rank2().unwrap();
    let reads = super::acquire_layernorm_reads(&input, None, None).unwrap();
    assert!(reads.owned[0].is_some());
    assert!(reads.guards.is_empty());

    let result = input.layernorm(1, 1e-5, None, None).unwrap();

    let values = result.planata().unwrap();
    let expected = [
        -1.224_744_9_f32,
        0.0,
        1.224_744_9,
        -1.224_744_9,
        0.0,
        1.224_744_9,
    ];
    for (actual, expected) in values.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-4);
    }
}

#[test]
fn layernorm_section_and_shifted_edge_values_and_affine_errors() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2]).unwrap();
    let section = base.sectio(0, 2).unwrap();
    let shifted = section
        .shift(&[0, 1])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    let gamma = Tensor::structa(vec![2.0_f32, 3.0], &[2]).unwrap();
    let beta = Tensor::structa(vec![1.0_f32, 2.0], &[2]).unwrap();
    let k = 0.5_f32 / (0.25_f32 + 1e-5).sqrt();
    for (input, expected) in [
        (&section, [1.0 - 2.0 * k, 2.0 + 3.0 * k]),
        (&shifted, [1.0 + 2.0 * k, 2.0 - 3.0 * k]),
    ] {
        let values = input
            .layernorm(1, 1e-5, Some(&gamma), Some(&beta))
            .unwrap()
            .planata()
            .unwrap();
        for row in values.chunks_exact(2) {
            assert!((row[0] - expected[0]).abs() < 1e-5);
            assert!((row[1] - expected[1]).abs() < 1e-5);
        }
    }
    let unresolved = gamma.shift(&[1]).unwrap();
    assert_eq!(
        section
            .layernorm(1, 1e-5, Some(&unresolved), Some(&beta))
            .unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(
        shifted
            .layernorm(1, 1e-5, Some(&gamma), Some(&unresolved))
            .unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
}

#[test]
fn layernorm_rejects_unresolved_view_read() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3])
        .unwrap()
        .shift(&[1])
        .unwrap();

    assert_eq!(
        input.layernorm(0, 1e-5, None, None).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
}

#[test]
fn layernorm_preserves_competing_validation_error_order() {
    let non_finite_input = Tensor::structa(vec![f32::NAN, 2.0], &[2]).unwrap();
    let wrong_gamma_shape = Tensor::structa(vec![1.0], &[1]).unwrap();
    assert_eq!(
        non_finite_input
            .layernorm(0, 1e-5, Some(&wrong_gamma_shape), None)
            .unwrap_err(),
        ERR_LAYERNORM_NON_FINITE_INPUT
    );

    let input = Tensor::structa(vec![1.0f32, 2.0], &[2]).unwrap();
    let non_finite_gamma = Tensor::structa(vec![f32::NAN, 1.0], &[2]).unwrap();
    let wrong_beta_shape = Tensor::structa(vec![0.0], &[1]).unwrap();
    assert_eq!(
        input
            .layernorm(0, 1e-5, Some(&non_finite_gamma), Some(&wrong_beta_shape))
            .unwrap_err(),
        ERR_LAYERNORM_GAMMA_NON_FINITE
    );
}

#[test]
fn layernorm_handles_all_operands_aliasing_one_storage() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let gamma = input.clone();
    let beta = input.clone();

    let result = input.layernorm(0, 1e-5, Some(&gamma), Some(&beta)).unwrap();

    let values = result.planata().unwrap();
    let expected = [-0.224_744_9_f32, 2.0, 6.674_234_4];
    for (actual, expected) in values.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-4);
    }
}

#[test]
fn layernorm_matches_reference_rank2_axis1_no_affine() {
    // 2×3 input, axis=1 (normalize each row)
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let result = input.layernorm(1, 1e-5, None, None).unwrap();

    assert_eq!(result.magnitudines(), vec![2, 3]);

    // Row 0: mean=2.0, var=(1+0+1)/3=0.6667, inv_std≈1.22474
    // Expected row 0: [-1.2247, 0.0, 1.2247]
    // Row 1: mean=5.0, var=0.6667, same inv_std
    // Expected row 1: [-1.2247, 0.0, 1.2247]
    let result_data = result.planata().unwrap();
    let expected: Vec<f32> = vec![
        -1.224_744_9,
        0.0,
        1.224_744_9,
        -1.224_744_9,
        0.0,
        1.224_744_9,
    ];
    for (a, e) in result_data.iter().zip(expected.iter()) {
        assert!(
            (a - e).abs() < 1e-4,
            "layernorm output {a} differs from expected {e}"
        );
    }
}

#[test]
fn layernorm_matches_reference_rank2_axis1_with_affine() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let gamma = Tensor::structa(vec![1.0f32, 2.0, 0.5], &[3]).unwrap();
    let beta = Tensor::structa(vec![0.0f32, 0.1, -0.2], &[3]).unwrap();

    let result = input.layernorm(1, 1e-5, Some(&gamma), Some(&beta)).unwrap();
    assert_eq!(result.magnitudines(), vec![2, 3]);

    let result_data = result.planata().unwrap();
    let row0: Vec<f32> = vec![
        (-1.224_744_9 * 1.0) + 0.0,
        0.0 * 2.0 + 0.1,
        1.224_744_9 * 0.5 + (-0.2),
    ];
    let row1: Vec<f32> = vec![
        (-1.224_744_9 * 1.0) + 0.0,
        0.0 * 2.0 + 0.1,
        1.224_744_9 * 0.5 + (-0.2),
    ];

    for (a, e) in result_data.iter().zip(row0.iter().chain(row1.iter())) {
        assert!(
            (a - e).abs() < 1e-4,
            "affine layernorm output {a} differs from expected {e}"
        );
    }
}

#[test]
fn layernorm_rank1_no_affine() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let result = input.layernorm(0, 1e-5, None, None).unwrap();

    assert_eq!(result.magnitudines(), vec![3]);
    // mean=2.0, var=(1+0+1)/3=0.6667, inv_std≈1.2247
    let expected = [-1.224_744_9_f32, 0.0, 1.224_744_9];
    for (a, e) in result.planata().unwrap().iter().zip(expected.iter()) {
        assert!(
            (a - e).abs() < 1e-4,
            "rank-1 layernorm output {a} differs from expected {e}"
        );
    }
}

#[test]
fn layernorm_equal_max_finite_values_remain_finite() {
    let input = Tensor::structa(vec![f32::MAX, f32::MAX], &[2]).unwrap();

    let result = input.layernorm(0, 1e-5, None, None).unwrap();

    assert_eq!(result.planata().unwrap(), vec![0.0, 0.0]);
}

#[test]
fn layernorm_rank2_axis0_no_affine() {
    // 2×3 input, axis=0 (normalize each column independently)
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let result = input.layernorm(0, 1e-5, None, None).unwrap();

    assert_eq!(result.magnitudines(), vec![2, 3]);
    let result_data = result.planata().unwrap();

    // Col 0: [1, 4], mean=2.5, centered=[-1.5, 1.5], var=(2.25+2.25)/2=2.25, inv_std≈0.66667
    // Expected col 0: [-1.0/√(0.444...), 1.0/√(0.444...)] = [-1.0, 1.0]
    // Col 1: [2, 5], mean=3.5, centered=[-1.5, 1.5], var=2.25, inv_std≈0.66667
    // Expected col 1: [-1.0, 1.0]
    // Col 2: [3, 6], mean=4.5, same pattern
    // Expected: [-1, -1, -1, 1, 1, 1]
    let expected = [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0];
    for (a, e) in result_data.iter().zip(expected.iter()) {
        assert!(
            (a - e).abs() < 1e-4,
            "axis-0 layernorm output {a} differs from expected {e}"
        );
    }
}

#[test]
fn layernorm_rank2_axis0_with_affine() {
    // Regression test: (Some(g), Some(b)) arm indexed gamma/beta at
    // flattened (r*cols+c) instead of row (r), causing panic for cols>1.
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let gamma = Tensor::structa(vec![2.0f32, 0.5], &[2]).unwrap();
    let beta = Tensor::structa(vec![0.1f32, -0.1], &[2]).unwrap();
    let result = input.layernorm(0, 1e-5, Some(&gamma), Some(&beta)).unwrap();

    assert_eq!(result.magnitudines(), vec![2, 3]);
    let result_data = result.planata().unwrap();

    // axis=0 normalizes each column independently.
    // Pre-affine normalized y = [-1,-1,-1, 1,1,1] (same as no-affine test).
    // gamma = [2.0, 0.5], beta = [0.1, -0.1]
    // Row 0 (r=0): -1 * 2.0 + 0.1 = -1.9
    // Row 1 (r=1):  1 * 0.5 + (-0.1) = 0.4
    let expected = [-1.9f32, -1.9, -1.9, 0.4, 0.4, 0.4];
    for (a, e) in result_data.iter().zip(expected.iter()) {
        assert!(
            (a - e).abs() < 1e-4,
            "axis-0 affine layernorm output {a} differs from expected {e}"
        );
    }
}

#[test]
fn layernorm_rejects_non_finite_input() {
    let input = Tensor::structa(vec![1.0f32, f32::NAN, 3.0], &[3]).unwrap();
    assert_eq!(
        input.layernorm(0, 1e-5, None, None).unwrap_err(),
        ERR_LAYERNORM_NON_FINITE_INPUT
    );
}

#[test]
fn layernorm_rejects_empty_tensor() {
    let input = Tensor::structa(vec![], &[0]).unwrap();
    assert_eq!(
        input.layernorm(0, 1e-5, None, None).unwrap_err(),
        ERR_LAYERNORM_EMPTY_TENSOR
    );
}

#[test]
fn layernorm_rejects_rank_too_high() {
    let input = Tensor::structa(vec![1.0f32; 8], &[2, 2, 2]).unwrap();
    assert_eq!(
        input.layernorm(0, 1e-5, None, None).unwrap_err(),
        ERR_LAYERNORM_RANK_TOO_HIGH
    );
}

#[test]
fn layernorm_rejects_axis_out_of_range() {
    let input = Tensor::structa(vec![1.0f32, 2.0], &[2]).unwrap();
    assert_eq!(
        input.layernorm(1, 1e-5, None, None).unwrap_err(),
        ERR_LAYERNORM_AXIS_OUT_OF_RANGE
    );
}

#[test]
fn layernorm_rejects_gamma_shape_mismatch() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let gamma = Tensor::structa(vec![1.0f32], &[1]).unwrap();
    assert_eq!(
        input.layernorm(1, 1e-5, Some(&gamma), None).unwrap_err(),
        ERR_LAYERNORM_GAMMA_SHAPE_MISMATCH
    );
}

#[test]
fn layernorm_rejects_beta_shape_mismatch() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let beta = Tensor::structa(vec![1.0f32], &[1]).unwrap();
    assert_eq!(
        input.layernorm(1, 1e-5, None, Some(&beta)).unwrap_err(),
        ERR_LAYERNORM_BETA_SHAPE_MISMATCH
    );
}

#[test]
fn layernorm_rejects_non_finite_gamma() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let gamma = Tensor::structa(vec![f32::NAN, 1.0], &[2]).unwrap();
    assert_eq!(
        input.layernorm(1, 1e-5, Some(&gamma), None).unwrap_err(),
        ERR_LAYERNORM_GAMMA_NON_FINITE
    );
}

#[test]
fn layernorm_rejects_non_finite_beta() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let beta = Tensor::structa(vec![f32::INFINITY, 0.0], &[2]).unwrap();
    assert_eq!(
        input.layernorm(1, 1e-5, None, Some(&beta)).unwrap_err(),
        ERR_LAYERNORM_BETA_NON_FINITE
    );
}

#[test]
fn layernorm_rejects_zero_epsilon() {
    let input = Tensor::structa(vec![1.0f32, 2.0], &[2]).unwrap();
    assert_eq!(
        input.layernorm(0, 0.0, None, None).unwrap_err(),
        ERR_LAYERNORM_EPSILON_INVALID
    );
}

#[test]
fn layernorm_rejects_negative_epsilon() {
    let input = Tensor::structa(vec![1.0f32, 2.0], &[2]).unwrap();
    assert_eq!(
        input.layernorm(0, -1.0, None, None).unwrap_err(),
        ERR_LAYERNORM_EPSILON_INVALID
    );
}

#[test]
fn layernorm_rejects_nan_epsilon() {
    let input = Tensor::structa(vec![1.0f32, 2.0], &[2]).unwrap();
    assert_eq!(
        input.layernorm(0, f32::NAN, None, None).unwrap_err(),
        ERR_LAYERNORM_EPSILON_INVALID
    );
}

// ---------------------------------------------------------------------------
// Softmax forward tests
// ---------------------------------------------------------------------------

#[test]
fn softmax_rejects_empty_tensor() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[0]).unwrap();
    assert_eq!(empty.softmax().unwrap_err(), ERR_SOFTMAX_EMPTY_TENSOR);
}

#[test]
fn softmax_rejects_rank0_tensor() {
    let scalar = Tensor::structa(vec![2.0f32], &[]).unwrap();
    assert_eq!(scalar.softmax().unwrap_err(), ERR_SOFTMAX_RANK);
}

#[test]
fn softmax_rejects_non_finite_input() {
    let input = Tensor::structa(vec![1.0f32, f32::NAN, 3.0], &[3]).unwrap();
    assert_eq!(input.softmax().unwrap_err(), ERR_SOFTMAX_NON_FINITE_INPUT);

    let input = Tensor::structa(vec![1.0f32, f32::INFINITY, 3.0], &[3]).unwrap();
    assert_eq!(input.softmax().unwrap_err(), ERR_SOFTMAX_NON_FINITE_INPUT);
}

#[test]
fn softmax_rank1_sums_to_one() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let output = input.softmax().unwrap();
    let data = output.planata().unwrap();
    let sum: f32 = data.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "sum must be 1.0, got {sum}");
}

#[test]
fn softmax_rank2_sums_to_one_per_row() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 1.0, 2.0, 3.0], &[2, 3]).unwrap();
    let output = input.softmax().unwrap();
    let data = output.planata().unwrap();
    let row0_sum: f32 = data[0..3].iter().sum();
    let row1_sum: f32 = data[3..6].iter().sum();
    assert!(
        (row0_sum - 1.0).abs() < 1e-6,
        "row 0 sum must be 1.0, got {row0_sum}"
    );
    assert!(
        (row1_sum - 1.0).abs() < 1e-6,
        "row 1 sum must be 1.0, got {row1_sum}"
    );
}

#[test]
fn softmax_rank1_correct_values() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let output = input.softmax().unwrap();
    let data = output.planata().unwrap();
    // softmax([1, 2, 3]) ≈ [0.09003057, 0.24472847, 0.66524096]
    let expected = [0.090_030_57, 0.244_728_47, 0.665_240_96];
    for i in 0..3 {
        assert!(
            (data[i] - expected[i]).abs() < 1e-6,
            "item {i}: got {}, expected {}",
            data[i],
            expected[i]
        );
    }
}

#[test]
fn softmax_rank2_identical_rows() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 1.0, 2.0, 3.0], &[2, 3]).unwrap();
    let output = input.softmax().unwrap();
    let data = output.planata().unwrap();
    // Both rows are identical since inputs are identical.
    for i in 0..3 {
        assert!(
            (data[i] - data[i + 3]).abs() < 1e-10,
            "rows must be identical; item {i}"
        );
    }
}

#[test]
fn softmax_rank2_correct_values() {
    // Different inputs per row: [1,2,3] and [7,8,9] as 2×3
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 7.0, 8.0, 9.0], &[2, 3]).unwrap();
    let output = input.softmax().unwrap();
    let data = output.planata().unwrap();
    // softmax([1,2,3]) ≈ [0.09003057, 0.24472847, 0.66524096]
    // softmax([7,8,9]) ≈ [0.09003057, 0.24472847, 0.66524096] (same because shift-invariant)
    let expected_row = [0.090_030_57, 0.244_728_47, 0.665_240_96];
    for i in 0..3 {
        assert!(
            (data[i] - expected_row[i]).abs() < 1e-6,
            "row 0 item {i}: got {}, expected {}",
            data[i],
            expected_row[i]
        );
    }
    for i in 0..3 {
        assert!(
            (data[i + 3] - expected_row[i]).abs() < 1e-6,
            "row 1 item {i}: got {}, expected {}",
            data[i + 3],
            expected_row[i]
        );
    }
}

#[test]
fn softmax_preserves_shape() {
    let input = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let output = input.softmax().unwrap();
    assert_eq!(output.rank(), 2);
    assert_eq!(output.longitudo(), 6);
    assert_eq!(output.element_count(), 6);
}

// ---------------------------------------------------------------------------
// Cross-entropy forward tests
// ---------------------------------------------------------------------------

#[test]
fn crux_entropia_rank2_correct_loss() {
    let logits = Tensor::structa(vec![2.0_f32, 1.0, 0.0, 1.0, 2.0, 1.0], &[2, 3]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3]).unwrap();
    let loss = logits.crux_entropia(&targets).unwrap();
    // softmax row0 = [0.6652, 0.2447, 0.0900], row1 = [0.2119, 0.5761, 0.2119]
    // CE: row0 = -log(0.6652) ≈ 0.4076, row1 = -log(0.5761) ≈ 0.5514
    // Loss = (0.4076 + 0.5514) / 2 batch rows ≈ 0.4795 (ruling XENTDIV: mean
    // over batch rows, not over the 3 classes)
    let expected = 0.4795_f32;
    assert!(
        (loss - expected).abs() < 1e-4,
        "expected ~{expected}, got {loss}"
    );
}

#[test]
fn crux_entropia_rank1_is_single_row_loss() {
    let logits = Tensor::structa(vec![2.0_f32, 1.0, 0.0], &[3]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, 0.0, 0.0], &[3]).unwrap();
    let loss = logits.crux_entropia(&targets).unwrap();
    // softmax = [0.6652, 0.2447, 0.0900]; batch = 1, so the loss is
    // -ln(0.6652) ≈ 0.4076 (not divided by the 3 classes)
    let expected = 0.4076_f32;
    assert!(
        (loss - expected).abs() < 1e-4,
        "expected ~{expected}, got {loss}"
    );
}

#[test]
fn crux_entropia_extreme_and_masked_rows() {
    let logits = Tensor::structa(vec![1000.0_f32, -1000.0, -1000.0, 1000.0], &[2, 2]).unwrap();
    let targets = Tensor::structa(vec![0.0_f32, 1.0, 0.0, 0.0], &[2, 2]).unwrap();
    assert_eq!(logits.crux_entropia(&targets).unwrap(), 1000.0);
    let correct = Tensor::structa(vec![1.0_f32, 0.0], &[2]).unwrap();
    let single = Tensor::structa(vec![1000.0_f32, -1000.0], &[2]).unwrap();
    assert_eq!(single.crux_entropia(&correct).unwrap(), 0.0);
}

#[test]
fn crux_entropia_preserves_confident_row_tail() {
    let logits = Tensor::structa(vec![0.0_f32, -20.0], &[2]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, 0.0], &[2]).unwrap();
    let loss = logits.crux_entropia(&targets).unwrap();
    let expected = (-20.0_f32).exp().ln_1p();
    assert_eq!(loss, expected);
    assert!(loss > 0.0);

    // Only one of equal maxima is omitted from the exponential sum.
    let tied = Tensor::structa(vec![0.0_f32, 0.0], &[2]).unwrap();
    assert_eq!(tied.crux_entropia(&targets).unwrap(), 2.0_f32.ln());
}

#[test]
fn crux_entropia_combines_tails_below_f32_range() {
    // Each exp(-104) rounds to zero in f32, but their sum does not.
    let logits = Tensor::structa(vec![0.0_f32, -104.0, -104.0], &[3]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, 0.0, 0.0], &[3]).unwrap();
    let expected = (2.0 * (-104.0_f64).exp()).ln_1p() as f32;
    assert_eq!(expected.to_bits(), 1);
    assert_eq!(logits.crux_entropia(&targets).unwrap(), expected);

    // A masked row contributes nothing, but remains in the batch divisor.
    let logits = Tensor::structa(
        vec![0.0_f32, -104.0, -104.0, -104.0, -104.0].repeat(2),
        &[2, 5],
    )
    .unwrap();
    let targets = Tensor::structa(
        vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &[2, 5],
    )
    .unwrap();
    let expected = ((4.0 * (-104.0_f64).exp()).ln_1p() / 2.0) as f32;
    assert_eq!(expected.to_bits(), 1);
    assert_eq!(logits.crux_entropia(&targets).unwrap(), expected);
}

#[test]
fn crux_entropia_fractional_target_on_f32_limit_stays_finite() {
    // A finite f32 difference overflows to -infinity, but a fractional
    // target keeps the scaled product representable: the loss must be the
    // representable f32::MAX, not infinity.
    let logits = Tensor::structa(vec![f32::MAX, -f32::MAX, f32::MAX], &[3]).unwrap();
    let targets = Tensor::structa(vec![0.5_f32, 0.5, 0.0], &[3]).unwrap();
    assert_eq!(logits.crux_entropia(&targets).unwrap(), f32::MAX);
    // A one-hot target on the same row overflows for real: 2 * f32::MAX is
    // not representable, so infinity is the honest f32 answer.
    let one_hot = Tensor::structa(vec![0.0_f32, 1.0, 0.0], &[3]).unwrap();
    assert_eq!(logits.crux_entropia(&one_hot).unwrap(), f32::INFINITY);
}

#[test]
fn crux_entropia_batch_mean_avoids_overflow() {
    let logits = Tensor::structa(
        vec![f32::MAX, -f32::MAX, f32::MAX, f32::MAX, -f32::MAX, f32::MAX],
        &[2, 3],
    )
    .unwrap();
    for targets in [
        vec![0.5, 0.5, 0.0, 0.5, 0.5, 0.0],
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    ] {
        let targets = Tensor::structa(targets, &[2, 3]).unwrap();
        assert_eq!(logits.crux_entropia(&targets).unwrap(), f32::MAX);
    }
}

#[test]
fn crux_entropia_batch_mean_preserves_subnormal_contributions() {
    let logits = Tensor::structa(vec![100.0_f32, 0.0].repeat(256), &[256, 2]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, f32::from_bits(1)].repeat(256), &[256, 2]).unwrap();
    let loss = logits.crux_entropia(&targets).unwrap();
    // The confident-class tail is exp(-100), rounded to 27 subnormal units;
    // the second class contributes another 100 units.
    assert_eq!(loss.to_bits(), 127);
}

#[test]
fn crux_entropia_rejects_empty_tensor() {
    let empty = Tensor::<f32>::structa(Vec::new(), &[0]).unwrap();
    let targets = Tensor::<f32>::structa(Vec::new(), &[0]).unwrap();
    assert_eq!(
        empty.crux_entropia(&targets).unwrap_err(),
        ERR_CRUX_ENTROPIA_EMPTY_TENSOR
    );
}

#[test]
fn crux_entropia_rejects_non_finite_logits() {
    let logits = Tensor::structa(vec![1.0_f32, f32::NAN, 3.0], &[3]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, 0.0, 0.0], &[3]).unwrap();
    assert_eq!(
        logits.crux_entropia(&targets).unwrap_err(),
        ERR_CRUX_ENTROPIA_NON_FINITE_INPUT
    );
}

#[test]
fn crux_entropia_rejects_non_finite_targets() {
    let logits = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, f32::INFINITY, 0.0], &[3]).unwrap();
    assert_eq!(
        logits.crux_entropia(&targets).unwrap_err(),
        ERR_CRUX_ENTROPIA_TARGET_NON_FINITE
    );
}

#[test]
fn crux_entropia_rejects_target_out_of_range() {
    let logits = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    let targets = Tensor::structa(vec![1.5_f32, 0.0, 0.0], &[3]).unwrap();
    assert_eq!(
        logits.crux_entropia(&targets).unwrap_err(),
        ERR_CRUX_ENTROPIA_TARGET_RANGE
    );
}

#[test]
fn crux_entropia_rejects_shape_mismatch() {
    let logits = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let targets = Tensor::structa(vec![1.0_f32, 0.0, 0.0], &[3]).unwrap();
    assert_eq!(
        logits.crux_entropia(&targets).unwrap_err(),
        ERR_CRUX_ENTROPIA_SHAPE_MISMATCH
    );
}

// ── permute / scalar access: allocation-free paths ─────────────────────────

/// Reference permutation by explicit coordinates.
fn permuted_by_coordinates(values: &[f32], shape: &[usize], axes: &[usize]) -> Vec<f32> {
    let out_shape: Vec<usize> = axes.iter().map(|&axis| shape[axis]).collect();
    let count: usize = out_shape.iter().product();
    let in_strides: Vec<usize> = (0..shape.len())
        .map(|axis| shape[axis + 1..].iter().product())
        .collect();
    (0..count)
        .map(|ordinal| {
            let mut rest = ordinal;
            let mut offset = 0;
            for (position, &axis) in axes.iter().enumerate().rev() {
                let extent = out_shape[position];
                offset += (rest % extent) * in_strides[axis];
                rest /= extent;
            }
            values[offset]
        })
        .collect()
}

#[test]
fn permute_reads_a_standard_layout_through_permuted_strides() {
    let shape = [2_usize, 3, 4];
    let values: Vec<f32> = (0..24).map(|index| index as f32).collect();
    let tensor = Tensor::structa(values.clone(), &[2, 3, 4]).unwrap();
    for axes in [[0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0], [0, 2, 1]] {
        let result = tensor.permute(&axes.map(|axis| axis as i64)).unwrap();
        assert_eq!(
            result.planata().unwrap(),
            permuted_by_coordinates(&values, &shape, &axes),
            "axes {axes:?}"
        );
    }
}

#[test]
fn permute_of_a_strides_only_view_composes_with_its_strides() {
    // A transposed view carries swapped strides over the same buffer.
    let values: Vec<f32> = (0..12).map(|index| index as f32).collect();
    let tensor = Tensor::structa(values.clone(), &[3, 4]).unwrap();
    let transposed = tensor.transpose_rank2().unwrap(); // logical [4, 3]
    let result = transposed.permute(&[1, 0]).unwrap(); // back to [3, 4]
    assert_eq!(result.magnitudines(), vec![3, 4]);
    assert_eq!(result.planata().unwrap(), values);
}

#[test]
fn permute_of_a_sliced_view_honors_its_offset() {
    let values: Vec<f32> = (0..12).map(|index| index as f32).collect();
    let rows = Tensor::structa(values, &[6, 2])
        .unwrap()
        .sectio(2, 5)
        .unwrap();
    let result = rows.permute(&[1, 0]).unwrap();
    assert_eq!(result.magnitudines(), vec![2, 3]);
    assert_eq!(
        result.planata().unwrap(),
        vec![4.0, 6.0, 8.0, 5.0, 7.0, 9.0]
    );
}

#[test]
fn accipe_and_ponde_agree_with_each_other_at_every_rank_including_high_ranks() {
    // Ranks up to eight index without allocating; nine takes the `Vec` path.
    for rank in [1_usize, 2, 4, 8, 9] {
        let shape = vec![2_i64; rank];
        let count = 1_usize << rank;
        let mut tensor = Tensor::structa(vec![0.0_f32; count], &shape).unwrap();
        let last = vec![1_i64; rank];
        tensor.ponde(&last, 7.0).unwrap();
        assert_eq!(tensor.accipe(&last).unwrap(), Some(7.0), "rank {rank}");
        assert_eq!(tensor.accipe(&vec![0_i64; rank]).unwrap(), Some(0.0));
        assert_eq!(
            tensor
                .planata()
                .unwrap()
                .iter()
                .filter(|v| **v == 7.0)
                .count(),
            1
        );
    }
}

#[test]
fn accipe_and_ponde_reject_negative_indices_before_looking_at_bounds() {
    let mut tensor = Tensor::structa(vec![1.0_f32, 2.0], &[2]).unwrap();
    assert_eq!(tensor.accipe(&[-1]).unwrap_err(), ERR_NEGATIVE_INDEX);
    assert_eq!(tensor.ponde(&[-1], 0.0).unwrap_err(), ERR_NEGATIVE_INDEX);
    // A parseable but out-of-bounds index is a different error.
    assert_eq!(
        tensor.ponde(&[2], 0.0).unwrap_err(),
        ERR_INDEX_OUT_OF_BOUNDS
    );
    assert_eq!(tensor.accipe(&[2]).unwrap(), None);
    // A negative index anywhere in the list wins over an out-of-bounds one.
    let mut matrix = Tensor::structa(vec![0.0_f32; 4], &[2, 2]).unwrap();
    assert_eq!(matrix.ponde(&[9, -1], 0.0).unwrap_err(), ERR_NEGATIVE_INDEX);
}

// ── write_values (`target ⇇ source`) ───────────────────────────────────────

#[test]
fn write_values_copies_every_value_into_the_destination() {
    let mut dest = Tensor::structa(vec![0.0_f32; 4], &[2, 2]).unwrap();
    let source = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    dest.write_values(&source).unwrap();
    assert_eq!(dest.planata().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(source.planata().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn write_values_preserves_storage_identity_for_every_handle() {
    let mut dest = Tensor::structa(vec![0.0_f32; 3], &[3]).unwrap();
    let other_handle = dest.clone();
    let source = Tensor::structa(vec![7.0_f32, 8.0, 9.0], &[3]).unwrap();
    dest.write_values(&source).unwrap();
    assert_eq!(other_handle.planata().unwrap(), vec![7.0, 8.0, 9.0]);
}

#[test]
fn write_values_through_a_mut_borrow_is_visible_to_the_caller() {
    // The shape the Rust emitter produces for a `mut` tensor parameter.
    fn store(source: &Tensor<f32>, out: &mut Tensor<f32>) {
        (*out).write_values(source).unwrap();
    }
    let mut out = Tensor::structa(vec![0.0_f32; 2], &[2]).unwrap();
    let source = Tensor::structa(vec![5.0_f32, 6.0], &[2]).unwrap();
    store(&source, &mut out);
    assert_eq!(out.planata().unwrap(), vec![5.0, 6.0]);
}

#[test]
fn write_values_writes_through_the_destination_strides() {
    let backing = Tensor::structa(vec![0.0_f32; 6], &[3, 2]).unwrap();
    let mut transposed = backing.transpose_rank2().unwrap();
    let source = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    transposed.write_values(&source).unwrap();
    // The view reads back what was written; the backing storage holds the
    // transposed layout.
    assert_eq!(
        transposed.planata().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(
        backing.planata().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    let flat = Tensor::structa(vec![0.0_f32; 6], &[6]).unwrap();
    let mut every_other = flat.sectio_strided(0, 6, 2).unwrap();
    let three = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    every_other.write_values(&three).unwrap();
    assert_eq!(flat.planata().unwrap(), vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0]);
}

#[test]
fn write_values_into_a_dense_prefix_view_leaves_the_rest_of_the_buffer_alone() {
    // `sectio(0, 3)` is a standard-layout view of a longer buffer: the slice
    // move must touch exactly its three elements.
    let flat = Tensor::structa(vec![9.0_f32; 6], &[6]).unwrap();
    let mut prefix = flat.sectio(0, 3).unwrap();
    let source = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    prefix.write_values(&source).unwrap();
    assert_eq!(flat.planata().unwrap(), vec![1.0, 2.0, 3.0, 9.0, 9.0, 9.0]);

    // An offset slice is strided, not standard layout, and writes in place.
    let mut middle = flat.sectio(2, 5).unwrap();
    middle.write_values(&source).unwrap();
    assert_eq!(flat.planata().unwrap(), vec![1.0, 2.0, 1.0, 2.0, 3.0, 9.0]);
}

#[test]
fn write_values_moves_a_large_dense_tensor() {
    let count = 100_000;
    let values: Vec<f32> = (0..count).map(|index| index as f32 * 0.5).collect();
    let source = Tensor::structa(values.clone(), &[count as i64]).unwrap();
    let mut dest = Tensor::structa(vec![0.0_f32; count], &[count as i64]).unwrap();
    dest.write_values(&source).unwrap();
    assert_eq!(dest.planata().unwrap(), values);
}

#[test]
fn write_values_reads_an_overlapping_source_in_full_first() {
    let mut dest = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let transposed_self = dest.transpose_rank2().unwrap();
    dest.write_values(&transposed_self).unwrap();
    // A write-as-you-read copy would give [1, 3, 3, 4].
    assert_eq!(dest.planata().unwrap(), vec![1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn write_values_rejects_a_shape_mismatch_without_writing() {
    let mut dest = Tensor::structa(vec![0.0_f32; 4], &[2, 2]).unwrap();
    let wrong = Tensor::structa(vec![1.0_f32; 4], &[4]).unwrap();
    assert_eq!(
        dest.write_values(&wrong).unwrap_err(),
        ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH
    );
    assert_eq!(dest.planata().unwrap(), vec![0.0; 4]);
    let wrong_extent = Tensor::structa(vec![1.0_f32; 6], &[2, 3]).unwrap();
    assert_eq!(
        dest.write_values(&wrong_extent).unwrap_err(),
        ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH
    );
}

#[test]
fn write_values_rejects_an_edge_view_destination() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    let mut shifted = base.shift(&[1]).unwrap();
    let source = Tensor::structa(vec![0.0_f32; 3], &[3]).unwrap();
    assert_eq!(
        shifted.write_values(&source).unwrap_err(),
        ERR_TENSOR_EDGE_READ_ONLY
    );
    assert_eq!(base.planata().unwrap(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn write_values_rejects_an_unresolved_optional_source() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    let shifted = base.shift(&[1]).unwrap();
    let mut dest = Tensor::structa(vec![0.0_f32; 3], &[3]).unwrap();
    assert_eq!(
        dest.write_values(&shifted).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(dest.planata().unwrap(), vec![0.0; 3]);
}

#[test]
fn write_values_accepts_a_resolved_edge_view_source() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    let wrapped = base
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    let mut dest = Tensor::structa(vec![0.0_f32; 3], &[3]).unwrap();
    dest.write_values(&wrapped).unwrap();
    assert_eq!(dest.planata().unwrap(), wrapped.planata().unwrap());
}

#[test]
fn index_form_reads_and_stores_in_range() {
    let mut tensor = Tensor::<f32>::crea(&[3], 0.0).unwrap();
    tensor.index_set(&[1], 7.5);
    assert_eq!(tensor.index_get(&[1]), 7.5);
}

#[test]
#[should_panic(expected = "tensor set invalid index")]
fn index_form_store_out_of_range_is_fatal() {
    let mut tensor = Tensor::<f32>::crea(&[3], 0.0).unwrap();
    tensor.index_set(&[3], 1.0);
}

#[test]
#[should_panic(expected = "tensor get invalid index")]
fn index_form_read_out_of_range_is_fatal() {
    let tensor = Tensor::<f32>::crea(&[3], 0.0).unwrap();
    let _ = tensor.index_get(&[3]);
}

#[test]
fn snapshot_flat_reads_match_index_get_for_every_position() {
    let tensor = Tensor::<i32>::structa((0..6).collect(), &[2, 3]).unwrap();
    let flat = tensor.snapshot_flat().expect("standard layout snapshots");
    for i in 0..2_i64 {
        for j in 0..3_i64 {
            let offset = flat_offset_checked(&[i, j], &[2, 3], &[true, true]);
            assert_eq!(
                flat[usize::try_from(offset).unwrap()],
                tensor.index_get(&[i, j])
            );
        }
    }
}

#[test]
fn flat_offset_checked_without_flags_is_the_unchecked_offset() {
    assert_eq!(flat_offset_checked(&[1, 2], &[2, 3], &[false, false]), 5);
    assert_eq!(flat_offset(&[1, 2], &[2, 3]), 5);
}

#[test]
#[should_panic(expected = "tensor get invalid index")]
fn flat_offset_checked_rejects_a_column_past_its_own_dimension() {
    // `t[0, 3]` on a [2, 3] tensor is the flat offset of `t[1, 0]`: the
    // combined offset is in range, the axis is not.
    let _ = flat_offset_checked(&[0, 3], &[2, 3], &[false, true]);
}

#[test]
#[should_panic(expected = "tensor get invalid index")]
fn flat_offset_checked_rejects_a_negative_axis_that_lands_in_range() {
    // `t[1, -1]` on a [2, 3] tensor is the flat offset of `t[0, 2]`.
    let _ = flat_offset_checked(&[1, -1], &[2, 3], &[false, true]);
}

#[test]
#[should_panic(expected = "tensor get invalid index")]
fn flat_offset_checked_rejects_the_first_axis_past_its_dimension() {
    let _ = flat_offset_checked(&[2, 0], &[2, 3], &[true, false]);
}

#[test]
fn flat_offset_checked_leaves_a_licensed_axis_unchecked() {
    // The caller's proof owns a licensed axis: the helper must not second-guess
    // it, so an unflagged out-of-range axis keeps the plain combined offset.
    assert_eq!(flat_offset_checked(&[0, 3], &[2, 3], &[true, false]), 3);
}

#[test]
fn shares_storage_with_distinguishes_clones_from_copies() {
    let tensor = Tensor::<i32>::structa(vec![1, 2, 3], &[3]).unwrap();
    let handle = tensor.clone();
    let copy = Tensor::<i32>::structa(vec![1, 2, 3], &[3]).unwrap();
    assert!(tensor.shares_storage_with(&handle));
    assert!(!tensor.shares_storage_with(&copy));
}

#[test]
fn accipe_checked_reads_in_range_and_reports_the_text_error_otherwise() {
    let mut tensor = Tensor::<f32>::crea(&[3], 0.0).unwrap();
    tensor.index_set(&[1], 7.5);
    assert_eq!(tensor.accipe_checked(&[1]), Ok(Some(7.5)));
    assert_eq!(tensor.accipe_checked(&[3]), Err("tensor get invalid index"));
    assert_eq!(
        tensor.accipe_checked(&[-1]),
        Err("tensor get invalid index")
    );
}

#[test]
fn aequalis_compares_shape_then_elements_and_nan_is_never_equal() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[4]).expect("shape");
    let same = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[4]).expect("shape");
    let other = Tensor::structa(vec![1.0f32, 2.0, 3.0, 5.0], &[4]).expect("shape");
    let square = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape");
    let nan = Tensor::structa(vec![f32::NAN, 1.0], &[2]).expect("shape");
    assert!(a.aequalis(&same));
    assert!(!a.aequalis(&other));
    assert!(!a.aequalis(&square));
    assert!(!nan.aequalis(&nan));
}

#[test]
fn lift_with_pairs_elements_and_rejects_a_shape_mismatch() {
    let a = Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).expect("shape");
    let b = Tensor::structa(vec![4.0f32, 3.0, 2.0, 1.0], &[2, 2]).expect("shape");
    let gt = a.lift_with(&b, |x, y| x > y).expect("same shape");
    assert_eq!(gt.planata().expect("flat"), [false, false, true, true]);
    assert_eq!(gt.magnitudines(), [2, 2]);
    let picked = gt
        .lift_with3(&a, &b, |m, x, y| if m { x } else { y })
        .expect("same shape");
    assert_eq!(picked.planata().expect("flat"), [4.0, 3.0, 3.0, 4.0]);
    let flat = Tensor::structa(vec![1.0f32; 4], &[4]).expect("shape");
    assert_eq!(
        a.lift_with(&flat, |x, _| x).err(),
        Some(ERR_BROADCAST_SHAPE)
    );
}

// ── dense_sum_exact ─────────────────────────────────────────────────────────
// PERF: identity integer `sum` reductions fold through `Tensor::dense_sum_exact`
// (one storage walk, no `planata` staging copy). These pins hold it to the
// `planata` fold the emitted loop performs: same element order on every layout,
// the same read-error identity, and the same ruling-17 `exact::add` window
// check on every partial.

/// The fold the emitted exact loop performs: `planata`'s values folded left
/// through `exact::add`. Panics (traps) exactly where that loop traps.
fn planata_exact_fold<T>(tensor: &Tensor<T>) -> i128
where
    T: Copy + crate::tensor::SummaExacta,
{
    tensor
        .planata()
        .expect("read succeeds")
        .into_iter()
        .fold(0_i128, |acc, value| crate::exact::add(acc, value.in_i128()))
}

/// The text of the panic a call raises (`None` when it returns).
fn trap_text<R>(call: impl FnOnce() -> R) -> Option<String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
        .err()
        .map(|payload| {
            payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|text| (*text).to_owned())
                })
                .unwrap_or_default()
        })
}

#[test]
fn dense_sum_exact_folds_standard_layouts_across_integer_widths() {
    let i8s = Tensor::structa(vec![100_i8, 100, -7, 3], &[4]).expect("shape matches");
    let i32s =
        Tensor::structa(vec![i32::MIN, -1, 0, 1, i32::MAX, 5], &[2, 3]).expect("shape matches");
    let i64s = Tensor::structa(vec![i64::MIN, i64::MAX, -1, 2], &[4]).expect("shape matches");
    // The last partial is exactly `u64::MAX`, the window's top edge.
    let u64s = Tensor::structa(vec![0_u64, 1, u64::MAX - 1], &[3]).expect("shape matches");

    assert_eq!(i8s.dense_sum_exact(), Ok(196));
    assert_eq!(i8s.dense_sum_exact(), Ok(planata_exact_fold(&i8s)));
    assert_eq!(i32s.dense_sum_exact(), Ok(4));
    assert_eq!(i32s.dense_sum_exact(), Ok(planata_exact_fold(&i32s)));
    assert_eq!(i64s.dense_sum_exact(), Ok(0));
    assert_eq!(i64s.dense_sum_exact(), Ok(planata_exact_fold(&i64s)));
    assert_eq!(u64s.dense_sum_exact(), Ok(i128::from(u64::MAX)));
    assert_eq!(u64s.dense_sum_exact(), Ok(planata_exact_fold(&u64s)));
}

#[test]
fn dense_sum_exact_walks_strided_and_layered_views_in_the_planata_order() {
    let tensor = Tensor::structa(vec![1_i64, 2, 3, 4, 5, 6], &[2, 3]).expect("shape matches");
    let flat = Tensor::structa(vec![1_i64, 2, 3, 4, 5, 6], &[6]).expect("shape matches");
    let transposed = tensor.transpose_rank2().expect("rank-2 transpose");
    let strided = flat.sectio_strided(0, 6, 2).expect("valid slice");
    // [[1, 2, 3], [4, 5, 6]] rows 0..2, columns 1..3 step 2: [[2], [5]].
    let nd_strided = tensor
        .sectio_nd_strided(&[0, 1], &[2, 3], &[1, 2], &[true, true], &[false, false])
        .expect("valid nd slice");
    let expanded = Tensor::structa(vec![7_i64, 9], &[2])
        .expect("shape matches")
        .expanded(&[2, 2])
        .expect("compatible expand");
    let wrapped = Tensor::structa(vec![10_i64, 20, 30], &[3])
        .expect("shape matches")
        .shift(&[1])
        .expect("valid shift")
        .limes(TensorEdgePolicy::Wrap)
        .expect("wrap resolves the edge");

    for (name, tensor) in [
        ("standard", &tensor),
        ("transposed", &transposed),
        ("strided", &strided),
        ("nd_strided", &nd_strided),
        ("expanded", &expanded),
        ("shifted+wrapped", &wrapped),
    ] {
        assert_eq!(
            tensor.dense_sum_exact(),
            Ok(planata_exact_fold(tensor)),
            "{name}: dense fold equals the emitted planata fold"
        );
    }
    // Spot-check the walk values themselves, so order equality is not only
    // order-insensitive coincidence on these fixtures.
    assert_eq!(tensor.dense_sum_exact(), Ok(21));
    assert_eq!(transposed.dense_sum_exact(), Ok(21));
    assert_eq!(strided.dense_sum_exact(), Ok(9));
    assert_eq!(nd_strided.dense_sum_exact(), Ok(7));
    assert_eq!(expanded.dense_sum_exact(), Ok(32));
    assert_eq!(wrapped.dense_sum_exact(), Ok(60));
}

#[test]
fn dense_sum_exact_folds_logical_elements_not_buffer_cells() {
    // PERF/order pin: one buffer cell expanded to three logical elements. A
    // fold over buffer cells would see one `u64::MAX` and stay in the window;
    // the logical walk sees three partials and the third leaves it.
    let triple = Tensor::structa(vec![u64::MAX], &[1])
        .expect("shape matches")
        .expanded(&[3])
        .expect("compatible expand");
    assert_eq!(
        trap_text(|| triple.dense_sum_exact()).as_deref(),
        Some("integer overflow")
    );
}

#[test]
fn dense_sum_exact_keeps_planatas_read_error_identity() {
    let tensor = Tensor::structa(vec![10_i64, 20, 30], &[3]).expect("shape matches");
    let unresolved = tensor.shift(&[1]).expect("valid shift");
    assert_eq!(unresolved.planata(), Err(ERR_TENSOR_EDGE_UNRESOLVED_READ));
    assert_eq!(
        unresolved.dense_sum_exact(),
        Err(ERR_TENSOR_EDGE_UNRESOLVED_READ)
    );

    let invalid = tensor
        .shift(&[1])
        .expect("valid shift")
        .limes(TensorEdgePolicy::Custom {
            remap: |_| vec![99],
            transform: None,
        })
        .expect("custom policy builds");
    assert_eq!(invalid.planata(), Err(ERR_TENSOR_EDGE_POLICY_INVALID));
    assert_eq!(
        invalid.dense_sum_exact(),
        Err(ERR_TENSOR_EDGE_POLICY_INVALID)
    );
}

#[test]
fn dense_sum_exact_traps_the_same_window_as_the_emitted_fold() {
    // `u64::MAX + 1 = 2^64` and `i64::MIN + i64::MIN = -2^64` both leave the
    // ruling-17 ether window; the emitted loop traps `integer overflow` at
    // exactly these partials, and so must the runtime fold.
    let above = Tensor::structa(vec![u64::MAX, 1_u64], &[2]).expect("shape matches");
    let below = Tensor::structa(vec![i64::MIN, i64::MIN], &[2]).expect("shape matches");
    assert_eq!(
        trap_text(|| above.dense_sum_exact()).as_deref(),
        Some("integer overflow"),
        "above: same trap identity as the emitted fold"
    );
    assert_eq!(
        trap_text(|| below.dense_sum_exact()).as_deref(),
        Some("integer overflow"),
        "below: same trap identity as the emitted fold"
    );
    // A partial past `i64::MAX` but inside the window keeps folding: the
    // element width applies at the store, never mid-fold.
    let top = Tensor::structa(vec![i64::MAX, i64::MAX], &[2]).expect("shape matches");
    assert_eq!(top.dense_sum_exact(), Ok(2 * i128::from(i64::MAX)));
}

// ── p3-c: allocation-free dense-admission stride check ─────────────────────
//
// WHY: `admits_dense_loop_side` used to compare `tensor.strides ==
// row_major_strides(&tensor.shape)` — one Vec allocation, memcmp, and
// deallocation per admission, twice per `advance` call. The replacement
// (`admits_row_major_strides`) must decide EXACTLY like that equality for
// every shape and stride vector, so these tests pin the equivalence against
// the builder itself, including its saturating overflow and zero-extent
// behavior, and pin the admission predicate's accept/decline rows.

/// A raw-struct fixture with arbitrary strides, offset, and no view layers:
/// isolates the admission's stride comparison from every constructor's own
/// layout guarantees (no public constructor can build short or long stride
/// vectors). The buffer is never read by the admission predicates.
fn tensor_with_strides(shape: &[usize], strides: &[usize], offset: usize) -> Tensor<i64> {
    Tensor {
        data: Arc::new(Mutex::new(vec![0_i64; 8])),
        shape: shape.to_vec(),
        strides: strides.to_vec(),
        offset,
        logical_view: None,
    }
}

#[test]
fn admits_row_major_strides_decides_exactly_like_the_row_major_strides_equality() {
    let shapes: [&[usize]; 13] = [
        &[],                    // rank zero: the builder produces an empty stride vector
        &[1],                   // singleton
        &[7],                   // rank one
        &[1, 1],                // all singleton axes (equal neighbor strides)
        &[2, 3],                // ordinary rank two
        &[3, 2],                // the transpose shape
        &[4, 5, 6],             // rank three
        &[2, 2, 2, 2, 2],       // rank five
        &[0],                   // zero extent at the last axis (stride stays 1)
        &[1, 0],                // zero extent zeroes an earlier stride
        &[2, 0, 3],             // zero extent mid-shape: builder gives [0, 3, 1]
        &[usize::MAX, 3, 5],    // no overflow on this product
        &[3, 4, usize::MAX, 7], // saturating overflow in the trailing product
    ];
    for shape in shapes {
        let expected = row_major_strides(shape);
        assert!(
            admits_row_major_strides(&expected, shape),
            "shape {shape:?}: the builder's own strides {expected:?} must admit"
        );

        // Every candidate in the sweep — the builder's result, permuted,
        // bumped, zeroed, short, and long stride vectors — must decide
        // identically to the `strides == row_major_strides(&shape)`
        // comparison the allocation-free check replaces.
        let mut candidates = vec![expected.clone(), Vec::new()];
        candidates.push(expected.iter().copied().chain([1]).collect());
        for axis in 0..expected.len() {
            if axis + 1 < expected.len() && expected[axis] != expected[axis + 1] {
                let mut swapped = expected.clone();
                swapped.swap(axis, axis + 1);
                candidates.push(swapped);
            }
            if let Some(bumped) = expected[axis].checked_add(1) {
                let mut one_off = expected.clone();
                one_off[axis] = bumped;
                candidates.push(one_off);
            }
            let mut zeroed = expected.clone();
            zeroed[axis] = 0;
            candidates.push(zeroed);
        }
        for candidate in &candidates {
            assert_eq!(
                admits_row_major_strides(candidate, shape),
                *candidate == expected,
                "shape {shape:?}, candidate {candidate:?}: the allocation-free \
                 check must decide exactly like the Vec equality it replaces"
            );
        }
    }
}

#[test]
fn admits_row_major_strides_pins_the_builder_semantics() {
    // Empty shape: the builder produces an empty stride vector; a stride
    // entry beyond or short of the shape's rank declines.
    assert!(admits_row_major_strides(&[], &[]));
    assert!(!admits_row_major_strides(&[1], &[]));
    assert!(!admits_row_major_strides(&[], &[2]));

    // Rank one: the trailing stride is the identity 1, never the extent.
    assert!(admits_row_major_strides(&[1], &[5]));
    assert!(admits_row_major_strides(&[1], &[4]));
    assert!(!admits_row_major_strides(&[4], &[4]));
    assert!(!admits_row_major_strides(&[2], &[4]));

    // Saturating overflow: [3, 4, MAX, 7] builds [MAX, MAX, 7, 1] — the
    // trailing 7 * MAX saturates, and every further factor stays saturated.
    assert_eq!(
        row_major_strides(&[3, 4, usize::MAX, 7]),
        vec![usize::MAX, usize::MAX, 7, 1]
    );
    assert!(admits_row_major_strides(
        &[usize::MAX, usize::MAX, 7, 1],
        &[3, 4, usize::MAX, 7]
    ));
    assert!(!admits_row_major_strides(
        &[usize::MAX - 1, usize::MAX, 7, 1],
        &[3, 4, usize::MAX, 7]
    ));

    // A zero extent zeroes only the strides outer to it: [2, 0, 3] builds
    // [0, 3, 1] (the trailing 3 stays, later axes are already fixed). The
    // strides comparison itself admits that layout; the separate
    // no-zero-stride clause of the admission declines it.
    assert_eq!(row_major_strides(&[2, 0, 3]), vec![0, 3, 1]);
    assert!(admits_row_major_strides(&[0, 3, 1], &[2, 0, 3]));
}

#[test]
fn admits_dense_loop_side_admits_row_major_and_declines_other_strides() {
    // Fresh contiguous roots admit, across ranks and via the real
    // constructor path (not just raw fixtures).
    for (data_len, shape) in [
        (1_usize, Vec::new()),
        (4, vec![4]),
        (6, vec![2, 3]),
        (24, vec![2, 3, 4]),
    ] {
        let tensor = Tensor::from_contiguous(vec![0_i64; data_len], shape.clone());
        assert!(
            Tensor::admits_dense_loop_side(&tensor),
            "shape {shape:?}: a fresh row-major root must admit"
        );
    }

    // The builder's own strides admit for every swept shape.
    for shape in [
        &[1_usize][..],
        &[7][..],
        &[2, 3][..],
        &[3, 2][..],
        &[4, 5, 6][..],
    ] {
        let tensor = tensor_with_strides(shape, &row_major_strides(shape), 0);
        assert!(
            Tensor::admits_dense_loop_side(&tensor),
            "shape {shape:?}: row-major strides must admit"
        );
    }

    // Permuted strides decline (the transpose layout of [2, 3] is
    // shape [3, 2] with strides [1, 3]).
    assert!(!Tensor::admits_dense_loop_side(&tensor_with_strides(
        &[3, 2],
        &[1, 3],
        0
    )));
    assert!(!Tensor::admits_dense_loop_side(&tensor_with_strides(
        &[2, 3],
        &[1, 3],
        0
    )));

    // Zero strides decline, including the zero-extent shape whose row-major
    // layout itself carries a zero ([2, 0, 3] builds [0, 3, 1]).
    assert!(!Tensor::admits_dense_loop_side(&tensor_with_strides(
        &[2, 3],
        &[0, 1],
        0
    )));
    assert!(!Tensor::admits_dense_loop_side(&tensor_with_strides(
        &[2, 0, 3],
        &[0, 3, 1],
        0
    )));

    // Short and long stride vectors decline.
    assert!(!Tensor::admits_dense_loop_side(&tensor_with_strides(
        &[2, 3],
        &[3],
        0
    )));
    assert!(!Tensor::admits_dense_loop_side(&tensor_with_strides(
        &[2, 3],
        &[3, 1, 1],
        0
    )));

    // An offset root declines even with perfect row-major strides.
    assert!(!Tensor::admits_dense_loop_side(&tensor_with_strides(
        &[2, 3],
        &[3, 1],
        1
    )));
}

/// The exact (`i128`) reading of a view of resolved built-in `shift` layers,
/// written independently of the runtime's allocation-free paths: the logical
/// coordinate runs through each layer, outermost first, then lands on the
/// row-major base data.
fn expected_builtin_shift_view(
    data: &[i32],
    shape: &[usize],
    layers: &[(crate::tensor_edge::BuiltinEdgePolicy, Vec<i128>)],
) -> Vec<i32> {
    let count: usize = shape.iter().product();
    let mut values = Vec::with_capacity(count);
    for ordinal in 0..count {
        let mut coordinate = vec![0_i128; shape.len()];
        let mut rest = ordinal;
        for axis in (0..shape.len()).rev() {
            coordinate[axis] = i128::try_from(rest % shape[axis]).unwrap();
            rest /= shape[axis];
        }
        let mut mapped: Vec<usize> = Vec::new();
        for (policy, shift) in layers.iter().rev() {
            mapped = crate::tensor_edge::resolve_builtin(*policy, &coordinate, shift, shape)
                .expect("every axis is non-empty");
            coordinate = mapped
                .iter()
                .map(|&axis| i128::try_from(axis).unwrap())
                .collect();
        }
        let flat = mapped
            .iter()
            .zip(shape)
            .fold(0, |flat, (&at, &extent)| flat * extent + at);
        values.push(data[flat]);
    }
    values
}

fn edge_policy_of(policy: crate::tensor_edge::BuiltinEdgePolicy) -> TensorEdgePolicy<i32> {
    match policy {
        crate::tensor_edge::BuiltinEdgePolicy::Clamp => TensorEdgePolicy::Clamp,
        crate::tensor_edge::BuiltinEdgePolicy::Reflect => TensorEdgePolicy::Reflect,
        crate::tensor_edge::BuiltinEdgePolicy::Wrap => TensorEdgePolicy::Wrap,
    }
}

#[test]
fn builtin_shift_views_walk_and_read_like_the_exact_mapping() {
    use crate::tensor_edge::BuiltinEdgePolicy::{Clamp, Reflect, Wrap};

    let shapes: [&[usize]; 5] = [&[7], &[1], &[3, 5], &[4, 1, 3], &[2, 3, 2, 3]];
    let layer_stacks: Vec<Vec<(crate::tensor_edge::BuiltinEdgePolicy, i64)>> = vec![
        vec![(Wrap, 1)],
        vec![(Wrap, -1)],
        vec![(Clamp, 2)],
        vec![(Reflect, -3)],
        vec![(Wrap, 100), (Clamp, -2)],
        vec![(Reflect, 1), (Wrap, 1), (Clamp, 1)],
    ];
    for shape in shapes {
        let count: usize = shape.iter().product();
        let data: Vec<i32> = (0..count)
            .map(|value| i32::try_from(value).unwrap() * 3 + 1)
            .collect();
        let tensor = Tensor::structa(
            data.clone(),
            &shape
                .iter()
                .map(|&dim| i64::try_from(dim).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        for stack in &layer_stacks {
            // Each layer shifts one axis, rotating through the axes so every
            // axis is displaced somewhere in the stack.
            let mut view = tensor.clone();
            let mut layers = Vec::new();
            for (position, &(policy, amount)) in stack.iter().enumerate() {
                let mut offsets = vec![0_i64; shape.len()];
                offsets[position % shape.len()] = amount;
                offsets[(position + 1) % shape.len()] += amount / 2;
                view = view
                    .shift(&offsets)
                    .unwrap()
                    .limes(edge_policy_of(policy))
                    .unwrap();
                layers.push((
                    policy,
                    offsets.iter().map(|&offset| i128::from(offset)).collect(),
                ));
            }
            let expected = expected_builtin_shift_view(&data, shape, &layers);
            assert_eq!(
                view.planata().unwrap(),
                expected,
                "planata {shape:?} {stack:?}"
            );
            // The exact-sum fold reads through the element walk, not the
            // slice-copy flatten.
            assert_eq!(
                view.summa_exacta().unwrap(),
                expected
                    .iter()
                    .map(|&value| i128::from(value))
                    .sum::<i128>(),
                "walk {shape:?} {stack:?}"
            );
            assert_eq!(
                view.materialize().unwrap().planata().unwrap(),
                expected,
                "materialize {shape:?} {stack:?}"
            );
            for (ordinal, want) in expected.iter().enumerate() {
                let mut index = vec![0_i64; shape.len()];
                let mut rest = ordinal;
                for axis in (0..shape.len()).rev() {
                    index[axis] = i64::try_from(rest % shape[axis]).unwrap();
                    rest /= shape[axis];
                }
                assert_eq!(
                    view.accipe(&index).unwrap(),
                    Some(*want),
                    "read {shape:?} {stack:?} {index:?}"
                );
            }
        }
    }
}

#[test]
fn builtin_shift_view_over_a_strided_base_reads_the_base_layout() {
    // A transposed base has non-row-major strides; the shift view captures
    // them, so its logical image is the transpose's, edge-resolved.
    let matrix = Tensor::structa(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let wrapped = matrix
        .transpose_rank2()
        .unwrap()
        .shift(&[1, 0])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    // transpose = [[1,4],[2,5],[3,6]]; one row down with wrap.
    assert_eq!(wrapped.planata().unwrap(), vec![2, 5, 3, 6, 1, 4]);
    assert_eq!(wrapped.accipe(&[2, 1]).unwrap(), Some(4));
    assert_eq!(
        wrapped.materialize().unwrap().planata().unwrap(),
        vec![2, 5, 3, 6, 1, 4]
    );
}

#[test]
fn builtin_shift_view_of_an_empty_axis_has_no_elements() {
    let empty = Tensor::<i32>::crea(&[0, 3], 0).unwrap();
    let view = empty
        .shift(&[1, 0])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    assert_eq!(view.planata().unwrap(), Vec::<i32>::new());
    assert_eq!(view.accipe(&[0, 0]).unwrap(), None);
}

#[test]
fn builtin_shift_view_sees_writes_to_the_shared_base() {
    let mut base = Tensor::structa(vec![1, 2, 3], &[3]).unwrap();
    let view = base
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    assert_eq!(view.planata().unwrap(), vec![2, 3, 1]);
    base.ponde(&[0], 10).unwrap();
    assert_eq!(view.planata().unwrap(), vec![2, 3, 10]);
    assert_eq!(view.accipe(&[2]).unwrap(), Some(10));
}

// ── alias-safe logical reads (gather, write_values, lifts, conversion) ─────

#[test]
fn gather_of_a_standard_table_skips_the_staging_copy() {
    let table = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
    reset_planata_calls_on_this_thread();
    let picked = table.gather(&[2, 0, 2]).unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert_eq!(
        picked.planata().unwrap(),
        vec![5.0, 6.0, 1.0, 2.0, 5.0, 6.0]
    );
}

#[test]
fn gather_of_a_strided_table_snapshots_and_keeps_row_semantics() {
    let backing = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
    let table = backing.transpose_rank2().unwrap();
    let picked = table.gather(&[1, 0]).unwrap();
    assert_eq!(
        picked.planata().unwrap(),
        vec![2.0, 4.0, 6.0, 1.0, 3.0, 5.0]
    );
}

#[test]
fn gather_error_identity_matches_the_flat_copy_contract() {
    let table = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(table.gather(&[-1]).unwrap_err(), ERR_GATHER_ID_RANGE);
    assert_eq!(table.gather(&[2]).unwrap_err(), ERR_GATHER_ID_RANGE);
    assert_eq!(
        Tensor::<f32>::structa(vec![1.0], &[1])
            .unwrap()
            .gather(&[0])
            .unwrap_err(),
        ERR_GATHER_RECEIVER_RANK
    );
    // The read errors before any id is inspected: an unresolved table keeps
    // the read error even alongside an out-of-range id.
    let shifted = Tensor::structa(vec![1.0_f32, 2.0], &[1, 2])
        .unwrap()
        .shift(&[0, 1])
        .unwrap();
    assert_eq!(
        shifted.gather(&[5]).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
}

#[test]
fn write_values_from_a_standard_alias_keeps_the_snapshot_contract() {
    // A same-shape clone shares the destination's storage with a standard
    // layout: the aliased source must snapshot before the first write instead
    // of guarding both (a guard pair on one mutex would deadlock), and the
    // copy is the no-op the shared values dictate.
    let mut dest = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[4]).unwrap();
    let aliased = dest.clone();
    dest.write_values(&aliased).unwrap();
    assert_eq!(dest.planata().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn write_values_from_an_overlapping_transpose_snapshots_before_writing() {
    let mut destination = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let source = destination.transpose_rank2().unwrap();
    destination.write_values(&source).unwrap();
    assert_eq!(destination.planata().unwrap(), [1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn write_values_into_a_strided_destination_from_a_view_source() {
    // Snapshot path (strided view source) into a strided destination: offsets
    // are validated before the first write and the backing holds the strides.
    let source_backing =
        Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8]).unwrap();
    let source = source_backing.sectio_strided(0, 8, 2).unwrap();
    let dest_backing = Tensor::structa(vec![0.0_f32; 8], &[8]).unwrap();
    let mut dest = dest_backing.sectio_strided(0, 8, 2).unwrap();
    dest.write_values(&source).unwrap();
    assert_eq!(dest.planata().unwrap(), vec![1.0, 3.0, 5.0, 7.0]);
    assert_eq!(
        dest_backing.planata().unwrap(),
        vec![1.0, 0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0]
    );
}

#[test]
fn write_values_ordered_locks_survive_opposite_direction_copies() {
    // Two concurrent copies in opposite directions: unordered guard
    // acquisition could take one storage and wait on the other while the
    // companion thread holds it and waits back. The storage-address order
    // makes one acquisition win both locks; a deadlock here hangs the join.
    let a = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[4]).unwrap();
    let b = Tensor::structa(vec![5.0_f32, 6.0, 7.0, 8.0], &[4]).unwrap();
    let start = std::sync::Arc::new(std::sync::Barrier::new(2));
    let (finished_tx, finished_rx) = std::sync::mpsc::channel();
    let left = a.clone();
    let right = b.clone();
    let handle = {
        let start = std::sync::Arc::clone(&start);
        std::thread::spawn(move || {
            start.wait();
            let mut right = right;
            let _ = right.write_values(&left);
            finished_tx.send(()).expect("receiver alive");
        })
    };
    start.wait();
    let mut a = a;
    let _ = a.write_values(&b);
    handle.join().expect("copy thread did not panic");
    finished_rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("the opposite-direction copy completed");
}

#[test]
fn write_values_from_a_distinct_standard_source_skips_the_staging_copy() {
    // The non-aliasing standard-source fast path borrows both storages and
    // moves the values between the guards: no staging snapshot runs.
    let mut dest = Tensor::structa(vec![0.0_f32; 4], &[2, 2]).unwrap();
    let source = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    reset_planata_calls_on_this_thread();
    dest.write_values(&source).unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert_eq!(dest.planata().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    // The same borrowed branch serves a strided destination from a standard
    // source: offsets validated, values placed at their strides, no snapshot.
    let flat = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[4]).unwrap();
    let dest_backing = Tensor::structa(vec![0.0_f32; 8], &[8]).unwrap();
    let mut strided = dest_backing.sectio_strided(0, 8, 2).unwrap();
    reset_planata_calls_on_this_thread();
    strided.write_values(&flat).unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert_eq!(strided.planata().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        dest_backing.planata().unwrap(),
        [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]
    );
}

#[test]
fn lift_with_of_standard_operands_skips_the_staging_copies() {
    let a = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Tensor::structa(vec![4.0_f32, 3.0, 2.0, 1.0], &[2, 2]).unwrap();
    reset_planata_calls_on_this_thread();
    let gt = a.lift_with(&b, |x, y| x > y).unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert_eq!(gt.planata().unwrap(), [false, false, true, true]);
}

#[test]
fn lift_with_snapshots_an_operand_aliased_to_itself() {
    let input = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let result = input.lift_with(&input, |a, b| a + b * 10.0).unwrap();
    assert_eq!(result.planata().unwrap(), [11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn lift_with_snapshots_a_strided_operand_and_keeps_the_pairing() {
    let backing = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let transposed = backing.transpose_rank2().unwrap();
    let other = Tensor::structa(vec![10.0_f32, 20.0, 30.0, 40.0], &[2, 2]).unwrap();
    let lifted = transposed.lift_with(&other, |x, y| x * 100.0 + y).unwrap();
    assert_eq!(lifted.planata().unwrap(), [110.0, 320.0, 230.0, 440.0]);
}

#[test]
fn lift_with3_borrows_three_distinct_standard_operands() {
    let a = Tensor::structa(vec![1.0_f32, 2.0], &[2]).unwrap();
    let b = Tensor::structa(vec![10.0_f32, 20.0], &[2]).unwrap();
    let c = Tensor::structa(vec![100.0_f32, 200.0], &[2]).unwrap();
    reset_planata_calls_on_this_thread();
    let mixed = a.lift_with3(&b, &c, |x, y, z| x + y + z).unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert_eq!(mixed.planata().unwrap(), [111.0, 222.0]);
}

#[test]
fn lift_with3_snapshots_the_first_operand_when_repeated_last() {
    let x = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    let y = Tensor::structa(vec![10.0_f32, 20.0, 30.0], &[3]).unwrap();
    let result = x.lift_with3(&y, &x, |a, b, c| a + b + 100.0 * c).unwrap();
    assert_eq!(result.planata().unwrap(), [111.0, 222.0, 333.0]);
}

#[test]
fn lift_with3_snapshots_repeated_and_strided_operands() {
    // All three operands share one storage: the first (standard) is guarded,
    // the strided view and the later alias snapshot before the guard exists.
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let view = base.transpose_rank2().unwrap();
    let alias = base.clone();
    let mixed = base
        .lift_with3(&view, &alias, |a, b, c| a + b * 10.0 + c * 100.0)
        .unwrap();
    assert_eq!(mixed.planata().unwrap(), [111.0, 232.0, 323.0, 444.0]);
}

#[test]
fn lift_with_and_convert_elements_keep_the_unresolved_edge_error() {
    let base = Tensor::structa(vec![1.0_f32, 2.0], &[2]).unwrap();
    let shifted = base.shift(&[1]).unwrap();
    let other = Tensor::structa(vec![1.0_f32, 2.0], &[2]).unwrap();
    assert_eq!(
        shifted.lift_with(&other, |x, y| x + y).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(
        other.lift_with(&shifted, |x, y| x + y).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(
        shifted.convert_elements(|value| value).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
}

#[test]
fn convert_elements_of_a_standard_source_skips_the_staging_copy() {
    let source = Tensor::structa(vec![1.0_f32, 2.0, 3.0], &[3]).unwrap();
    reset_planata_calls_on_this_thread();
    let converted = source
        .convert_elements(|value| f64::from(value) * 2.0)
        .unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert_eq!(converted.planata().unwrap(), [2.0, 4.0, 6.0]);
}

// ── migrated logical reads: summa, unary and ML ops ──

/// The operand layouts every migrated read must agree on: all views of one
/// shared base, plus the unresolved shifted edge that must error.
const READ_VIEWS: [&str; 4] = ["standard", "transpose", "section", "shifted-edge"];

fn read_view_operand(base: &Tensor<f32>, name: &str) -> Tensor<f32> {
    match name {
        "standard" => base.clone(),
        "transpose" => base.transpose_rank2().unwrap(),
        // Truncated section: the first half of axis zero, an offset view.
        "section" => base
            .sectio(0, i64::try_from(base.shape[0]).expect("rows") / 2)
            .unwrap(),
        "shifted-edge" => base
            .shift(&[0, 1])
            .unwrap()
            .limes(TensorEdgePolicy::Wrap)
            .unwrap(),
        other => panic!("unknown view {other}"),
    }
}

#[test]
fn gather_write_and_lifts_agree_on_logical_view_values() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    for (view, expected) in [
        ("standard", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("transpose", vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
        ("section", vec![1.0, 2.0, 3.0]),
        ("shifted-edge", vec![2.0, 3.0, 1.0, 5.0, 6.0, 4.0]),
    ] {
        let source = read_view_operand(&base, view);
        let shape = source.magnitudines();
        let other = Tensor::structa(vec![10.0_f32; expected.len()], &shape).unwrap();
        let mut dest = Tensor::structa(vec![0.0_f32; expected.len()], &shape).unwrap();
        dest.write_values(&source).unwrap();
        assert_eq!(dest.planata().unwrap(), expected, "write {view}");
        let converted = source
            .convert_elements(f64::from)
            .unwrap()
            .planata()
            .unwrap();
        assert_eq!(
            converted,
            expected.iter().copied().map(f64::from).collect::<Vec<_>>(),
            "convert {view}"
        );
        for result in [
            source.lift_with(&other, |a, b| a + b),
            other.lift_with(&source, |a, b| a + b),
        ] {
            assert_eq!(
                result.unwrap().planata().unwrap(),
                expected.iter().map(|v| v + 10.0).collect::<Vec<_>>(),
                "lift {view}"
            );
        }
        for result in [
            source.lift_with3(&other, &other, |a, b, c| a + b + c),
            other.lift_with3(&source, &other, |a, b, c| a + b + c),
            other.lift_with3(&other, &source, |a, b, c| a + b + c),
        ] {
            assert_eq!(
                result.unwrap().planata().unwrap(),
                expected.iter().map(|v| v + 20.0).collect::<Vec<_>>(),
                "lift3 {view}"
            );
        }
        let width = usize::try_from(shape[1]).unwrap();
        let rows = usize::try_from(shape[0]).unwrap();
        let picked = source
            .gather(&[i64::try_from(rows - 1).unwrap(), 0])
            .unwrap();
        assert_eq!(
            picked.planata().unwrap(),
            [
                expected[(rows - 1) * width..].to_vec(),
                expected[..width].to_vec()
            ]
            .concat(),
            "gather {view}"
        );
        assert_eq!(
            source.gather(&[i64::try_from(rows).unwrap()]).unwrap_err(),
            ERR_GATHER_ID_RANGE
        );
    }
}

#[test]
fn logical_view_operations_reject_unresolved_edges_in_each_operand() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let unresolved = base.shift(&[0, 1]).unwrap();
    let other = Tensor::structa(vec![10.0_f32; 6], &[2, 3]).unwrap();
    let mut destination = Tensor::structa(vec![0.0_f32; 6], &[2, 3]).unwrap();
    assert_eq!(
        destination.write_values(&unresolved).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(destination.planata().unwrap(), vec![0.0; 6]);
    assert_eq!(
        unresolved.gather(&[0]).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(
        unresolved.convert_elements(f64::from).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    for result in [
        unresolved.lift_with(&other, |a, b| a + b),
        other.lift_with(&unresolved, |a, b| a + b),
    ] {
        assert_eq!(result.unwrap_err(), ERR_TENSOR_EDGE_UNRESOLVED_READ);
    }
    for result in [
        unresolved.lift_with3(&other, &other, |a, b, c| a + b + c),
        other.lift_with3(&unresolved, &other, |a, b, c| a + b + c),
        other.lift_with3(&other, &unresolved, |a, b, c| a + b + c),
    ] {
        assert_eq!(result.unwrap_err(), ERR_TENSOR_EDGE_UNRESOLVED_READ);
    }
    let wrong_shape = Tensor::structa(vec![0.0_f32; 3], &[1, 3]).unwrap();
    assert_eq!(
        unresolved
            .lift_with(&wrong_shape, |a, b| a + b)
            .unwrap_err(),
        ERR_BROADCAST_SHAPE
    );
    assert_eq!(
        unresolved
            .lift_with3(&other, &wrong_shape, |a, b, c| a + b + c)
            .unwrap_err(),
        ERR_BROADCAST_SHAPE
    );
}

fn softmax_reference(values: &[f32], width: usize) -> Vec<f32> {
    values
        .chunks(width)
        .map(|row| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|value| (value - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.into_iter().map(|exp| exp / sum).collect::<Vec<f32>>()
        })
        .collect::<Vec<Vec<f32>>>()
        .concat()
}

fn crux_reference(logits: &[f32], targets: &[f32], width: usize, batch: usize) -> f32 {
    let mut sum = 0.0_f32;
    for (row, targets) in logits.chunks_exact(width).zip(targets.chunks_exact(width)) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum = row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
        for (&x, &t) in row.iter().zip(targets) {
            if t != 0.0 {
                sum -= t * ((x - max) - log_sum);
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let batch = batch as f32;
    sum / batch
}

fn rope_reference(
    input: &[f32],
    table: &[f32],
    rows: usize,
    width: usize,
    dim: usize,
    rotate_half: bool,
) -> Vec<f32> {
    let half = dim / 2;
    let mut output = input.to_vec();
    for row in 0..rows {
        for pair in 0..half {
            let table_base = (row * half + pair) * 3;
            let cosine = table[table_base + 1];
            let sine = table[table_base + 2];
            let (left, right) = if rotate_half {
                (pair, pair + half)
            } else {
                (2 * pair, 2 * pair + 1)
            };
            let x0 = output[row * width + left];
            let x1 = output[row * width + right];
            output[row * width + left] = x0 * cosine - x1 * sine;
            output[row * width + right] = x0 * sine + x1 * cosine;
        }
    }
    output
}

fn gelu_formula(value: f32) -> f32 {
    // The host activation is composed in binary64 and narrowed once, like the
    // corpus reference: `gelu(-1)` narrows to `-0.15880801`, not the `f32`
    // step-by-step `-0.15880802`.
    let value = f64::from(value);
    let alpha = 0.797_884_560_802_865_4_f64;
    let cube = value * value * value;
    (0.5 * value * (1.0 + (alpha * (value + 0.044_715 * cube)).tanh())) as f32
}

#[test]
fn migrated_unary_reads_match_their_formulas_across_all_operand_layouts() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let cases: Vec<(
        &str,
        &dyn Fn(&Tensor<f32>) -> Result<Tensor<f32>, &'static str>,
        &dyn Fn(f32) -> f32,
    )> = vec![
        ("neg", &|t: &Tensor<f32>| t.neg(), &|v: f32| -v),
        ("relu", &|t: &Tensor<f32>| t.relu(), &|v: f32| v.max(0.0)),
        ("sqrt", &|t: &Tensor<f32>| t.sqrt(), &f32::sqrt),
        (
            "gelu",
            &|t: &Tensor<f32>| t.gelu(),
            &gelu_formula as &dyn Fn(f32) -> f32,
        ),
        ("exp", &|t: &Tensor<f32>| t.exp(), &f32::exp),
        ("log", &|t: &Tensor<f32>| t.log(), &f32::ln),
        ("scala", &|t: &Tensor<f32>| t.scala(3.0), &|v: f32| v * 3.0),
        ("reciproca", &|t: &Tensor<f32>| t.reciproca(), &|v: f32| {
            1.0 / v
        }),
    ];
    for (name, op, formula) in cases {
        for view in READ_VIEWS {
            let operand = read_view_operand(&base, view);
            let expected: Vec<f32> = operand
                .planata()
                .unwrap()
                .iter()
                .copied()
                .map(formula)
                .collect();
            let got = op(&operand).unwrap();
            assert_eq!(
                got.magnitudines(),
                operand.magnitudines(),
                "{name} shape on {view}"
            );
            assert_eq!(got.planata().unwrap(), expected, "{name} result on {view}");
        }
        let unresolved = base.shift(&[0, 1]).unwrap();
        assert_eq!(
            op(&unresolved).unwrap_err(),
            ERR_TENSOR_EDGE_UNRESOLVED_READ,
            "{name} unresolved edge"
        );
    }
}

#[test]
fn migrated_unary_reads_skip_the_staging_copy_on_standard_layout() {
    // Standard-layout operands borrow their storage: the whole unary family
    // reads through the shared logical read with zero staging copies.
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let cases: Vec<(
        &str,
        &dyn Fn(&Tensor<f32>) -> Result<Tensor<f32>, &'static str>,
        &dyn Fn(f32) -> f32,
    )> = vec![
        ("neg", &|t: &Tensor<f32>| t.neg(), &|v: f32| -v),
        ("relu", &|t: &Tensor<f32>| t.relu(), &|v: f32| v.max(0.0)),
        ("sqrt", &|t: &Tensor<f32>| t.sqrt(), &f32::sqrt),
        (
            "gelu",
            &|t: &Tensor<f32>| t.gelu(),
            &gelu_formula as &dyn Fn(f32) -> f32,
        ),
        ("exp", &|t: &Tensor<f32>| t.exp(), &f32::exp),
        ("log", &|t: &Tensor<f32>| t.log(), &f32::ln),
        ("scala", &|t: &Tensor<f32>| t.scala(3.0), &|v: f32| v * 3.0),
        ("reciproca", &|t: &Tensor<f32>| t.reciproca(), &|v: f32| {
            1.0 / v
        }),
    ];
    for (name, op, formula) in cases {
        reset_planata_calls_on_this_thread();
        let got = op(&base).unwrap();
        assert_eq!(planata_calls_on_this_thread(), 0, "{name} staged a copy");
        let expected: Vec<f32> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .copied()
            .map(formula)
            .collect();
        assert_eq!(got.planata().unwrap(), expected, "{name} values");
    }
}

#[test]
fn migrated_unary_domain_error_identities_survive_view_reads() {
    // A transposed operand carrying each domain violation still reports the
    // operation's own error, in the identity the staging copy produced.
    let nan = Tensor::structa(vec![f32::NAN, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
        .unwrap()
        .transpose_rank2()
        .unwrap();
    assert_eq!(nan.relu().unwrap_err(), ERR_RELU_NON_FINITE_INPUT);
    assert_eq!(nan.gelu().unwrap_err(), ERR_GELU_NON_FINITE_INPUT);
    assert_eq!(nan.exp().unwrap_err(), ERR_EXP_NON_FINITE_INPUT);
    assert_eq!(nan.log().unwrap_err(), ERR_LOG_NON_FINITE_INPUT);
    assert_eq!(nan.softmax().unwrap_err(), ERR_SOFTMAX_NON_FINITE_INPUT);
    let negative = Tensor::structa(vec![1.0_f32, -1.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
        .unwrap()
        .transpose_rank2()
        .unwrap();
    assert_eq!(negative.sqrt().unwrap_err(), ERR_SQRT_NEGATIVE_INPUT);
    // Exp overflow survives a shifted-edge view, log's non-positive input a
    // truncated section.
    let big = Tensor::structa(vec![89.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0], &[2, 3])
        .unwrap()
        .shift(&[0, 1])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    assert_eq!(big.exp().unwrap_err(), ERR_EXP_OVERFLOW);
    let zero = Tensor::structa(vec![0.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0], &[2, 3])
        .unwrap()
        .sectio(0, 1)
        .unwrap();
    assert_eq!(zero.log().unwrap_err(), ERR_LOG_NON_POSITIVE_INPUT);
}

#[test]
fn migrated_domain_errors_cover_each_read_view() {
    type Unary = fn(&Tensor<f32>) -> Result<Tensor<f32>, &'static str>;
    let cases: &[(Unary, f32, &str)] = &[
        (Tensor::relu, f32::NAN, ERR_RELU_NON_FINITE_INPUT),
        (Tensor::sqrt, f32::NAN, ERR_SQRT_NON_FINITE_INPUT),
        (Tensor::sqrt, -1.0, ERR_SQRT_NEGATIVE_INPUT),
        (Tensor::gelu, f32::INFINITY, ERR_GELU_NON_FINITE_INPUT),
        (Tensor::exp, f32::NAN, ERR_EXP_NON_FINITE_INPUT),
        (Tensor::exp, 89.0, ERR_EXP_OVERFLOW),
        (Tensor::log, f32::NAN, ERR_LOG_NON_FINITE_INPUT),
        (Tensor::log, 0.0, ERR_LOG_NON_POSITIVE_INPUT),
        (Tensor::softmax, f32::INFINITY, ERR_SOFTMAX_NON_FINITE_INPUT),
        (Tensor::reciproca, f32::NAN, ERR_DIVIDE_NON_FINITE_INPUT),
        (Tensor::reciproca, 0.0, ERR_DIVIDE_ZERO_DENOMINATOR),
        (
            Tensor::reciproca,
            f32::MIN_POSITIVE / 4.0,
            ERR_DIVIDE_NON_FINITE_RESULT,
        ),
    ];
    for &(op, bad, expected) in cases {
        let base = Tensor::structa(vec![bad, 1.0, 1.0, 1.0, 1.0, 1.0], &[2, 3]).unwrap();
        for view in READ_VIEWS {
            let operand = read_view_operand(&base, view);
            assert_eq!(op(&operand).unwrap_err(), expected, "{view}, input {bad}");
        }
        let unresolved = base.shift(&[0, 1]).unwrap();
        assert_eq!(
            op(&unresolved).unwrap_err(),
            ERR_TENSOR_EDGE_UNRESOLVED_READ
        );
    }
}

#[test]
fn migrated_error_precedence_survives_view_reads() {
    let mixed = Tensor::structa(vec![89.0_f32, f32::NAN, 1.0, 1.0, 1.0, 1.0], &[2, 3]).unwrap();
    let targets = Tensor::structa(vec![0.5_f32; 6], &[2, 3]).unwrap();
    for view in READ_VIEWS {
        let operand = read_view_operand(&mixed, view);
        assert_eq!(
            operand.exp().unwrap_err(),
            ERR_EXP_NON_FINITE_INPUT,
            "{view}"
        );
        let unresolved_targets = targets.shift(&[0, 1]).unwrap();
        // Both reads precede value validation, even when logits contain NaN.
        assert_eq!(
            operand.crux_entropia(&unresolved_targets).unwrap_err(),
            ERR_TENSOR_EDGE_UNRESOLVED_READ,
            "{view}"
        );
    }
}

#[test]
fn crux_entropia_domain_errors_cover_each_read_view() {
    let valid = Tensor::structa(vec![0.5_f32; 6], &[2, 3]).unwrap();
    for view in READ_VIEWS {
        let good = read_view_operand(&valid, view);
        let wrong_shape = Tensor::structa(vec![0.5_f32; 2], &[2]).unwrap();
        assert_eq!(
            good.crux_entropia(&wrong_shape).unwrap_err(),
            ERR_CRUX_ENTROPIA_SHAPE_MISMATCH,
            "{view}"
        );
        for (bad, expected, bad_logits) in [
            (f32::NAN, ERR_CRUX_ENTROPIA_NON_FINITE_INPUT, true),
            (f32::INFINITY, ERR_CRUX_ENTROPIA_TARGET_NON_FINITE, false),
            (1.5, ERR_CRUX_ENTROPIA_TARGET_RANGE, false),
        ] {
            let base = Tensor::structa(vec![bad, 0.5, 0.5, 0.5, 0.5, 0.5], &[2, 3]).unwrap();
            let operand = read_view_operand(&base, view);
            let error = if bad_logits {
                operand.crux_entropia(&good)
            } else {
                good.crux_entropia(&operand)
            };
            assert_eq!(error.unwrap_err(), expected, "{view}, input {bad}");
        }
    }
}

#[test]
fn softmax_reads_standard_layout_without_the_staging_copy() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    reset_planata_calls_on_this_thread();
    let flat = base.softmax().unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert_eq!(
        flat.planata().unwrap(),
        softmax_reference(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3)
    );
    for view in ["transpose", "section", "shifted-edge"] {
        let operand = read_view_operand(&base, view);
        let width =
            usize::try_from(*operand.magnitudines().last().expect("rank checked")).expect("width");
        let image = operand.planata().unwrap();
        let got = operand.softmax().unwrap();
        assert_eq!(
            got.planata().unwrap(),
            softmax_reference(&image, width),
            "softmax on {view}"
        );
    }
    let unresolved = base.shift(&[0, 1]).unwrap();
    assert_eq!(
        unresolved.softmax().unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
}

#[test]
fn summa_and_media_read_standard_layouts_without_the_staging_copy() {
    let base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    reset_planata_calls_on_this_thread();
    assert_eq!(base.summa().unwrap(), 21.0);
    assert_eq!(base.media().unwrap(), 3.5);
    assert_eq!(planata_calls_on_this_thread(), 0);
    // Every view folds its own logical image, so the reduction keeps the
    // image's sum and mean through the snapshot path.
    for view in ["transpose", "section", "shifted-edge"] {
        let operand = read_view_operand(&base, view);
        let image = operand.planata().unwrap();
        let wide: f64 = image.iter().copied().map(f64::from).sum();
        #[allow(clippy::cast_possible_truncation)]
        let expected_sum = wide as f32;
        assert_eq!(operand.summa().unwrap(), expected_sum, "summa on {view}");
        #[allow(clippy::cast_precision_loss)]
        let count = image.len() as f64;
        #[allow(clippy::cast_possible_truncation)]
        let expected_mean = (wide / count) as f32;
        assert_eq!(operand.media().unwrap(), expected_mean, "media on {view}");
    }
    let unresolved = base.shift(&[0, 1]).unwrap();
    assert_eq!(
        unresolved.summa().unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    assert_eq!(
        unresolved.media().unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    // Integer standard summa borrows under the same guarded fold.
    let ints = Tensor::structa(vec![1_i32, 2, 3, 4], &[4]).unwrap();
    reset_planata_calls_on_this_thread();
    assert_eq!(ints.summa().unwrap(), 10);
    assert_eq!(planata_calls_on_this_thread(), 0);
    let int_view = Tensor::structa(vec![1_i32, 2, 3, 4], &[2, 2])
        .unwrap()
        .transpose_rank2()
        .unwrap();
    assert_eq!(int_view.summa().unwrap(), 10);
}

#[test]
fn crux_entropia_reads_both_operands_without_competing_guards() {
    let logits_base = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 1.0, 1.0, 3.0], &[2, 3]).unwrap();
    let targets_base = Tensor::structa(vec![1.0_f32, 0.0, 0.0, 0.0, 0.5, 0.5], &[2, 3]).unwrap();
    let logits_image = [1.0_f32, 2.0, 3.0, 1.0, 1.0, 3.0];
    let targets_image = [1.0_f32, 0.0, 0.0, 0.0, 0.5, 0.5];
    let expected = crux_reference(&logits_image, &targets_image, 3, 2);

    // Standard operands: zero staging copies — the internal softmax, the
    // softmax-output read and the fold's target read are all migrated.
    reset_planata_calls_on_this_thread();
    let loss = logits_base.crux_entropia(&targets_base).unwrap();
    assert_eq!(planata_calls_on_this_thread(), 0);
    assert!((loss - expected).abs() < 1e-5);

    // View pairs keep the result identity: both operands take the same view
    // shape, and the expectation follows their logical images.
    for view in ["transpose", "section", "shifted-edge"] {
        let logits = read_view_operand(&logits_base, view);
        let targets = read_view_operand(&targets_base, view);
        let width =
            usize::try_from(*logits.magnitudines().last().expect("rank checked")).expect("width");
        let batch = logits.element_count() / width;
        let expected_view = crux_reference(
            &logits.planata().unwrap(),
            &targets.planata().unwrap(),
            width,
            batch,
        );
        let got = logits.crux_entropia(&targets).unwrap();
        assert!(
            (got - expected_view).abs() < 1e-5,
            "crux_entropia on {view} logits and targets"
        );
    }

    // An aliased target (shared storage with the logits) snapshots ahead of
    // the guard instead of locking the same mutex twice.
    let in_range = Tensor::structa(vec![0.9_f32, 0.8, 0.7, 0.6, 0.5, 0.4], &[2, 3]).unwrap();
    let aliased = in_range.clone();
    let alias_loss = in_range.crux_entropia(&aliased).unwrap();
    let alias_expected = crux_reference(
        &[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        &[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        3,
        2,
    );
    assert!((alias_loss - alias_expected).abs() < 1e-5);

    // Read errors surface in operand order: unresolved logits beat
    // everything, unresolved targets error after the logits read.
    let unresolved_logits = logits_base.shift(&[0, 1]).unwrap();
    assert_eq!(
        unresolved_logits.crux_entropia(&targets_base).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    let unresolved_targets = targets_base.shift(&[0, 1]).unwrap();
    assert_eq!(
        logits_base.crux_entropia(&unresolved_targets).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    // Value validations keep their order on view operands: logits finiteness,
    // then targets finiteness, then the targets range, then shape, then rank.
    let nan_logits = read_view_operand(
        &Tensor::structa(vec![f32::NAN, 2.0, 3.0, 1.0, 1.0, 3.0], &[2, 3]).unwrap(),
        "transpose",
    );
    assert_eq!(
        nan_logits.crux_entropia(&targets_base).unwrap_err(),
        ERR_CRUX_ENTROPIA_NON_FINITE_INPUT
    );
    let out_of_range = read_view_operand(
        &Tensor::structa(vec![1.0_f32, 1.5, 0.0, 0.0, 0.5, 0.5], &[2, 3]).unwrap(),
        "section",
    );
    assert_eq!(
        logits_base.crux_entropia(&out_of_range).unwrap_err(),
        ERR_CRUX_ENTROPIA_TARGET_RANGE
    );
    assert_eq!(
        logits_base
            .crux_entropia(&Tensor::structa(vec![1.0_f32, 0.0], &[2]).unwrap())
            .unwrap_err(),
        ERR_CRUX_ENTROPIA_SHAPE_MISMATCH
    );
    let rank3_values = vec![
        1.0_f32, 2.0, 3.0, 1.0, 1.0, 3.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0,
    ];
    let rank3_logits = Tensor::structa(rank3_values, &[2, 2, 3]).unwrap();
    let rank3_targets = Tensor::structa(vec![0.5_f32; 12], &[2, 2, 3]).unwrap();
    assert_eq!(
        rank3_logits.crux_entropia(&rank3_targets).unwrap_err(),
        ERR_CRUX_ENTROPIA_RANK
    );
}

#[test]
fn rope_reads_the_table_through_the_shared_logical_read() {
    let input = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 6]).unwrap();
    let table = Tensor::structa(vec![0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0], &[1, 2, 3]).unwrap();
    let expected = rope_reference(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        1,
        6,
        4,
        false,
    );
    assert_eq!(expected, [-2.0, 1.0, -4.0, 3.0, 5.0, 6.0]);

    // Standard table: the one planata call is the owned rope output copy;
    // the table read borrows its storage.
    reset_planata_calls_on_this_thread();
    let norm = input.rope(7, 4, &table).unwrap();
    assert_eq!(planata_calls_on_this_thread(), 1);
    assert_eq!(norm.planata().unwrap(), expected);

    // A transposed table snapshots through the shared read and keeps the
    // result identical.
    let transposed_backing =
        Tensor::structa(vec![0.0_f32, 0.0, 0.0, 0.0, 1.0, 1.0], &[1, 3, 2]).unwrap();
    let table_transposed = transposed_backing.transpose_rank2().unwrap();
    assert_eq!(table_transposed.magnitudines(), vec![1, 2, 3]);
    assert_eq!(
        input
            .rope(7, 4, &table_transposed)
            .unwrap()
            .planata()
            .unwrap(),
        expected
    );

    // A truncated section table is a view of the same rows.
    let table_backing = Tensor::structa(
        vec![
            0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0,
        ],
        &[2, 2, 3],
    )
    .unwrap();
    let table_section = table_backing.sectio(0, 1).unwrap();
    assert_eq!(table_section.magnitudines(), vec![1, 2, 3]);
    assert_eq!(
        input.rope(7, 4, &table_section).unwrap().planata().unwrap(),
        expected
    );

    // A shifted-edge table follows the rotated table values.
    let table_shifted = table
        .shift(&[0, 0, 1])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    let shifted_image = table_shifted.planata().unwrap();
    let shifted_expected = rope_reference(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &shifted_image,
        1,
        6,
        4,
        false,
    );
    assert_eq!(
        input.rope(7, 4, &table_shifted).unwrap().planata().unwrap(),
        shifted_expected
    );

    // Read errors: an unresolved table, or an unresolved input whose owned
    // output copy keeps its read error.
    let unresolved_table = table.shift(&[0, 0, 1]).unwrap();
    assert_eq!(
        input.rope(7, 4, &unresolved_table).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
    let unresolved_input = input.shift(&[0, 1]).unwrap();
    assert_eq!(
        unresolved_input.rope(7, 4, &table).unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
}

// An extensible carrier implemented outside the crate's standard set: its
// `summa_values` re-enters tensor storage by locking the summed tensor's own
// backing store, which is only legal while no summa guard is held.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ReentrantSum(f32);

impl std::ops::Add for ReentrantSum {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

thread_local! {
    static REENTRANT_STORAGE: RefCell<Option<Arc<Mutex<Vec<ReentrantSum>>>>> =
        const { RefCell::new(None) };
}

impl SummaCarrier for ReentrantSum {
    fn summa_values(values: impl Iterator<Item = Self>) -> Self {
        let storage = REENTRANT_STORAGE
            .with(|slot| slot.borrow().clone())
            .expect("re-entry storage registered");
        let guard = storage
            .try_lock()
            .expect("summa must not hold a tensor guard across the SummaCarrier callback");
        assert_eq!(guard.len(), 2, "the fold sees the snapshotted storage");
        drop(guard);
        Self(values.fold(0.0_f32, |total, value| total + value.0))
    }
}

#[test]
fn extensible_carrier_summa_keeps_the_snapshot_path_and_stays_re_entry_safe() {
    let tensor = Tensor::structa(vec![ReentrantSum(1.0), ReentrantSum(2.0)], &[2]).unwrap();
    REENTRANT_STORAGE.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&tensor.data)));
    let total = tensor.summa().unwrap();
    REENTRANT_STORAGE.with(|slot| *slot.borrow_mut() = None);
    assert_eq!(total, ReentrantSum(3.0));

    // A view of the same storage takes the snapshot path as well.
    let view = Tensor::structa(vec![1.0_f32, 2.0, 3.0, 4.0], &[2, 2])
        .unwrap()
        .transpose_rank2()
        .unwrap();
    assert_eq!(view.summa().unwrap(), 10.0);
}

thread_local! {
    static CRUX_MUTATION: RefCell<Option<(Arc<Mutex<Vec<f32>>>, f32)>> = const { RefCell::new(None) };
}

fn mutate_logits_from_target(_: &[i64], value: f32) -> f32 {
    CRUX_MUTATION.with(|slot| {
        let slot = slot.borrow();
        let (storage, replacement) = slot.as_ref().unwrap();
        storage
            .try_lock()
            .expect("logits guard held across target callback")[0] = *replacement;
    });
    value
}

#[test]
fn crux_entropia_snapshots_logits_before_target_callback() {
    let logits = Tensor::structa(vec![f32::NAN, 1.0], &[2]).unwrap();
    let targets = Tensor::structa(vec![0.0_f32, 1.0], &[2])
        .unwrap()
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Custom {
            remap: |_| vec![0],
            transform: Some(mutate_logits_from_target),
        })
        .unwrap();
    CRUX_MUTATION.with(|slot| *slot.borrow_mut() = Some((Arc::clone(&logits.data), 0.0)));
    let result = logits.crux_entropia(&targets);
    CRUX_MUTATION.with(|slot| *slot.borrow_mut() = None);
    assert_eq!(result.unwrap_err(), ERR_CRUX_ENTROPIA_NON_FINITE_INPUT);
}

#[test]
fn crux_entropia_target_callback_mutation_preserves_error_order_with_alias() {
    let logits = Tensor::structa(vec![0.0_f32, 1.0], &[2]).unwrap();
    let targets = logits
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Custom {
            remap: |_| vec![0],
            transform: Some(mutate_logits_from_target),
        })
        .unwrap();
    CRUX_MUTATION.with(|slot| *slot.borrow_mut() = Some((Arc::clone(&logits.data), f32::NAN)));
    let result = logits.crux_entropia(&targets);
    CRUX_MUTATION.with(|slot| *slot.borrow_mut() = None);
    // The original logits and targets validate; the subsequent softmax sees
    // the mutation, as it did when both operands were staged separately.
    assert_eq!(result.unwrap_err(), ERR_SOFTMAX_NON_FINITE_INPUT);
}

#[test]
fn crux_entropia_target_read_error_precedes_logits_validation() {
    fn invalid_remap(index: &[i64]) -> Vec<i64> {
        mutate_logits_from_target(index, 0.0);
        vec![99]
    }
    let logits = Tensor::structa(vec![f32::NAN, 1.0], &[2]).unwrap();
    let targets = Tensor::structa(vec![0.0_f32, 1.0], &[2])
        .unwrap()
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Custom {
            remap: invalid_remap,
            transform: None,
        })
        .unwrap();
    CRUX_MUTATION.with(|slot| *slot.borrow_mut() = Some((Arc::clone(&logits.data), 0.0)));
    let result = logits.crux_entropia(&targets);
    CRUX_MUTATION.with(|slot| *slot.borrow_mut() = None);
    assert_eq!(result.unwrap_err(), ERR_TENSOR_EDGE_POLICY_INVALID);
}

#[test]
fn crux_entropia_uses_validated_stateful_target_snapshot() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    fn transform(_: &[i64], _: f32) -> f32 {
        if CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
            1.0
        } else {
            f32::NAN
        }
    }
    CALLS.store(0, Ordering::SeqCst);
    let logits = Tensor::structa(vec![0.0_f32, 1.0], &[2]).unwrap();
    let targets = Tensor::structa(vec![0.0_f32, 0.0], &[2])
        .unwrap()
        .shift(&[1])
        .unwrap()
        .limes(TensorEdgePolicy::Custom {
            remap: |_| vec![0],
            transform: Some(transform),
        })
        .unwrap();
    let loss = logits.crux_entropia(&targets).unwrap();
    assert!((loss - crux_reference(&[0.0, 1.0], &[0.0, 1.0], 2, 1)).abs() < 1e-6);
    assert_eq!(CALLS.load(Ordering::SeqCst), 1);
}

#[test]
fn summa_accepts_borrowed_carriers_on_standard_and_view_layouts() {
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Borrowed<'a>(&'a str);
    impl<'a> std::ops::Add for Borrowed<'a> {
        type Output = Self;
        fn add(self, other: Self) -> Self {
            if other.0.is_empty() { self } else { other }
        }
    }
    impl SummaCarrier for Borrowed<'_> {
        fn summa_values(values: impl Iterator<Item = Self>) -> Self {
            values.fold(Self::default(), |a, b| a + b)
        }
    }
    let text = String::from("borrowed");
    let tensor = Tensor::structa(vec![Borrowed(&text), Borrowed("")], &[1, 2]).unwrap();
    assert_eq!(tensor.summa().unwrap(), Borrowed(&text));
    assert_eq!(
        tensor.transpose_rank2().unwrap().summa().unwrap(),
        Borrowed(&text)
    );
}

#[test]
fn try_convert_elements_succeeds_and_short_circuits_on_err() {
    let source = Tensor::structa(vec![1_i16, 200, 3], &[3]).unwrap();
    let err = source
        .try_convert_elements(|v| i8::try_from(v).map_err(|_| format!("{v} does not fit")))
        .unwrap_err();
    assert_eq!(err, "200 does not fit");

    let fitting = Tensor::structa(vec![1_i16, 2, 3], &[3]).unwrap();
    let ok = fitting
        .try_convert_elements(|v| i8::try_from(v).map_err(|_| format!("{v} does not fit")))
        .unwrap();
    assert_eq!(ok.planata().unwrap(), [1_i8, 2, 3]);
}

#[test]
fn silu_matches_composition_and_view_errors() {
    let input = Tensor::structa(
        vec![-88.0_f32, -1.0, -0.0, 0.0, 1.0, 88.0, 100.0, 2.0],
        &[2, 4],
    )
    .unwrap();
    for tensor in [input.clone(), input.transpose_rank2().unwrap()] {
        // The composed host activation runs in binary64 and narrows once, so
        // `silu(2)` is `1.7615942`, not the `f32` step-by-step `1.761594`.
        let expected: Vec<f32> = tensor
            .planata()
            .unwrap()
            .iter()
            .map(|v| (f64::from(*v) / (1.0 + (-f64::from(*v)).exp())) as f32)
            .collect();
        let actual = tensor.silu().unwrap().planata().unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    for (values, error) in [
        (vec![-100.0, f32::NAN], ERR_EXP_NON_FINITE_INPUT),
        (vec![-89.0], ERR_EXP_OVERFLOW),
        (vec![-100.0], ERR_EXP_OVERFLOW),
        (vec![-1.0e30], ERR_EXP_OVERFLOW),
        (vec![100.0, f32::INFINITY], ERR_EXP_NON_FINITE_INPUT),
    ] {
        let n = values.len() as i64;
        let tensor = Tensor::structa(values, &[n]).unwrap();
        assert_eq!(tensor.neg().unwrap().exp().unwrap_err(), error);
        assert_eq!(tensor.silu().unwrap_err(), error);
    }
    let unresolved = input.shift(&[0, 1]).unwrap();
    assert_eq!(
        unresolved.silu().unwrap_err(),
        ERR_TENSOR_EDGE_UNRESOLVED_READ
    );
}

#[test]
fn softmax_causal_masks_rows_and_resets_batches() {
    let input =
        Tensor::structa(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]).unwrap();
    let data = input.softmax_causal().unwrap().planata().unwrap();
    assert_eq!(data[0], 1.0);
    assert_eq!(data[1], 0.0);
    assert!((data[2] - 0.26894143).abs() < 1e-6);
    assert!((data[3] - 0.7310586).abs() < 1e-6);
    assert_eq!(data[4], 1.0);
    assert_eq!(data[5], 0.0);
    assert!((data[6] - 0.26894143).abs() < 1e-6);
    assert!((data[7] - 0.7310586).abs() < 1e-6);
}

#[test]
fn softmax_causal_rectangular_rank4_and_stable() {
    let input = Tensor::structa(
        vec![1000.0f32, 999.0, 1000.0, 999.0, 1000.0, 999.0],
        &[1, 1, 3, 2],
    )
    .unwrap();
    let data = input.softmax_causal().unwrap().planata().unwrap();
    assert_eq!(&data[..2], &[1.0, 0.0]);
    for row in data[2..].chunks_exact(2) {
        assert!((row[0] - 0.7310586).abs() < 1e-6);
        assert!((row[1] - 0.26894143).abs() < 1e-6);
    }
}

#[test]
fn softmax_causal_rejects_invalid_inputs() {
    assert_eq!(
        Tensor::structa(vec![1.0f32], &[1])
            .unwrap()
            .softmax_causal()
            .unwrap_err(),
        crate::tensor::ERR_SOFTMAX_CAUSAL_RANK
    );
    assert_eq!(
        Tensor::structa(vec![1.0f32], &[1, 1, 1, 1, 1])
            .unwrap()
            .softmax_causal()
            .unwrap_err(),
        crate::tensor::ERR_SOFTMAX_CAUSAL_RANK
    );
    assert_eq!(
        Tensor::<f32>::structa(vec![], &[0, 2])
            .unwrap()
            .softmax_causal()
            .unwrap_err(),
        crate::tensor::ERR_SOFTMAX_CAUSAL_EMPTY
    );
    assert_eq!(
        Tensor::structa(vec![1.0f32, f32::NAN], &[1, 2])
            .unwrap()
            .softmax_causal()
            .unwrap_err(),
        ERR_SOFTMAX_NON_FINITE_INPUT
    );
}
