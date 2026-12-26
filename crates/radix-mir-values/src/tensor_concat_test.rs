//! `axis_concat`: checked host concatenation along an axis and its per-input slice.

use crate::dense::{DenseKind, DenseStorage};
use crate::tensor_concat::{AxisConcatError, concat_axis, slice_axis};
use crate::value::{TensorValue, Value};
use std::sync::Arc;

fn ints(shape: &[i64], base: i64) -> TensorValue {
    let len: usize = shape.iter().product::<i64>() as usize;
    TensorValue::try_contiguous(
        (0..len).map(|i| Value::Int(base + i as i64)).collect(),
        shape.to_vec(),
    )
    .unwrap()
}

fn logical(tensor: &TensorValue) -> Vec<i64> {
    tensor
        .logical_values()
        .unwrap()
        .into_iter()
        .map(|v| match v {
            Value::Int(i) => i,
            other => panic!("expected int, found {other:?}"),
        })
        .collect()
}

#[test]
fn axis_concat_interior_axis_keeps_operand_order_within_each_slab() {
    let a = ints(&[2, 2, 2], 0);
    let b = ints(&[2, 3, 2], 100);
    let c = ints(&[2, 1, 2], 200);
    let out = concat_axis(&[&a, &b, &c], 1).unwrap();
    assert_eq!(out.shape, [2, 6, 2]);
    assert!(out.is_dense_row_major());
    assert!(!Arc::ptr_eq(&out.data, &a.data));
    let peers = [&a, &b, &c];
    let mut expected = Vec::new();
    for o in 0..2 {
        for p in peers {
            let w = p.shape[1] as usize;
            for r in 0..w {
                for c in 0..2 {
                    let Value::Int(i) = p.value_at((o * w + r) * 2 + c).unwrap() else {
                        panic!("expected int")
                    };
                    expected.push(i);
                }
            }
        }
    }
    assert_eq!(logical(&out), expected);
    assert_eq!(out.logical_values().unwrap().len(), 24);
    // A whole-flattened append would have been wrong: slab 1 of `a` starts at 4.
    assert_eq!(&logical(&out)[12..14], &[4, 5]);
}

#[test]
fn axis_concat_reads_a_strided_operand_logically() {
    let base = ints(&[2, 4], 0);
    let view = base.sliced_axis_zero(1, 2, 1).unwrap();
    let other = ints(&[1, 4], 10);
    let out = concat_axis(&[&view, &other], 0).unwrap();
    assert_eq!(out.shape, [2, 4]);
    assert_eq!(logical(&out), vec![4, 5, 6, 7, 10, 11, 12, 13]);
    assert!(out.is_dense_row_major());
}

#[test]
fn axis_concat_accepts_zero_width_peers_and_preserves_typed_storage() {
    let empty =
        TensorValue::try_contiguous_typed(DenseStorage::F64(vec![]), vec![2, 0, 2]).unwrap();
    let full = TensorValue::try_contiguous_typed(
        DenseStorage::F64(vec![1.0, 2.0, 3.0, 4.0]),
        vec![2, 1, 2],
    )
    .unwrap();
    let out = concat_axis(&[&full, &empty], 1).unwrap();
    assert_eq!(out.shape, [2, 1, 2]);
    assert_eq!(out.data.kind(), full.data.kind());
    assert_eq!(out.float_prefix(4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    let out = concat_axis(&[&empty, &full], 1).unwrap();
    assert_eq!(out.shape, [2, 1, 2]);
    assert_eq!(out.float_prefix(4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(concat_axis(&[&empty, &empty], 1).unwrap().shape, [2, 0, 2]);
}

#[test]
fn axis_concat_rejects_invalid_peers_before_allocating() {
    let a = ints(&[2, 2], 0);
    assert_eq!(concat_axis(&[&a], 0), Err(AxisConcatError::TooFewPeers));
    assert_eq!(
        concat_axis(&[&a, &ints(&[4], 0)], 0),
        Err(AxisConcatError::Rank {
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        concat_axis(&[&a, &a], 2),
        Err(AxisConcatError::Axis { axis: 2, rank: 2 })
    );
    let f = TensorValue::try_contiguous_typed(DenseStorage::F64(vec![0.0; 4]), vec![2, 2]).unwrap();
    assert_eq!(concat_axis(&[&a, &f], 0), Err(AxisConcatError::ElementType));
    // Runtime non-axis mismatch, also behind a peer that matches.
    assert_eq!(
        concat_axis(&[&a, &ints(&[2, 2], 9), &ints(&[2, 3], 0)], 0),
        Err(AxisConcatError::Extent {
            axis: 1,
            expected: 2,
            found: 3
        })
    );
    assert_eq!(
        concat_axis(&[&a, &ints(&[2, 2], 9), &ints(&[3, 2], 0)], 1),
        Err(AxisConcatError::Extent {
            axis: 0,
            expected: 2,
            found: 3
        })
    );
    let wide = TensorValue::try_contiguous(vec![Value::Int(0); 1], vec![i64::MAX, 1]).unwrap();
    assert_eq!(
        concat_axis(&[&wide, &wide], 0),
        Err(AxisConcatError::Overflow)
    );
}

#[test]
fn axis_concat_slice_copies_the_half_open_window_for_each_input() {
    let a = ints(&[2, 2], 0);
    let b = ints(&[2, 3], 100);
    let c = ints(&[2, 1], 200);
    let dy = concat_axis(&[&a, &b, &c], 1).unwrap();
    let witnesses = [&a, &b, &c];
    for (index, peer) in witnesses.iter().enumerate() {
        let grad = slice_axis(&dy, &witnesses, 1, index).unwrap();
        assert_eq!(grad.shape, peer.shape);
        assert!(grad.is_dense_row_major());
        assert_eq!(logical(&grad), logical(peer));
    }
    assert_eq!(
        slice_axis(&dy, &witnesses, 1, 3),
        Err(AxisConcatError::SliceIndex {
            index: 3,
            witnesses: 3
        })
    );
    assert_eq!(
        slice_axis(&dy, &witnesses, 2, 0),
        Err(AxisConcatError::Axis { axis: 2, rank: 2 })
    );
    assert_eq!(
        slice_axis(&dy, &[&ints(&[2, 2], 0), &ints(&[2, 3], 0)], 1, 1),
        Err(AxisConcatError::Extent {
            axis: 1,
            expected: 6,
            found: 5
        })
    );
    assert_eq!(
        slice_axis(&dy, &[&ints(&[3, 2], 0)], 1, 0),
        Err(AxisConcatError::Extent {
            axis: 0,
            expected: 2,
            found: 3
        })
    );
}

#[test]
fn axis_concat_mixed_f32_and_boxed_floats() {
    let dense =
        TensorValue::try_contiguous_typed(DenseStorage::F32(vec![1.0, 2.0]), vec![2]).unwrap();
    let boxed = TensorValue::try_contiguous_typed(
        DenseStorage::Values(vec![Value::Float(1.1), Value::Float(2.2)]),
        vec![2],
    )
    .unwrap();
    for (peers, expected) in [
        ([&dense, &boxed], vec![1.0, 2.0, 1.1, 2.2]),
        ([&boxed, &dense], vec![1.1, 2.2, 1.0, 2.0]),
    ] {
        let out = concat_axis(&peers, 0).unwrap();
        assert_eq!(out.shape, [4]);
        assert_eq!(
            out.logical_values().unwrap(),
            expected.into_iter().map(Value::Float).collect::<Vec<_>>()
        );
        assert_eq!(out.data.kind(), None);
    }
    // Only logical cells in a view need be float-compatible.
    let backing = TensorValue::try_contiguous_typed(
        DenseStorage::Values(vec![Value::Int(7), Value::Float(1.1), Value::Float(2.2)]),
        vec![3],
    )
    .unwrap();
    let view = backing.sliced_axis_zero(1, 3, 1).unwrap();
    let out = concat_axis(&[&view, &boxed, &dense], 0).unwrap();
    assert_eq!(
        out.logical_values().unwrap(),
        vec![
            Value::Float(1.1),
            Value::Float(2.2),
            Value::Float(1.1),
            Value::Float(2.2),
            Value::Float(1.0),
            Value::Float(2.0)
        ]
    );
    let f64_peer =
        TensorValue::try_contiguous_typed(DenseStorage::F64(vec![1.0, 2.0]), vec![2]).unwrap();
    assert_eq!(
        concat_axis(&[&boxed, &dense, &f64_peer], 0),
        Err(AxisConcatError::ElementType)
    );
    let bad = TensorValue::try_contiguous_typed(
        DenseStorage::Values(vec![Value::Int(1), Value::Float(2.2)]),
        vec![2],
    )
    .unwrap();
    assert_eq!(
        concat_axis(&[&dense, &bad], 0),
        Err(AxisConcatError::ElementType)
    );
    assert_eq!(
        concat_axis(&[&bad, &dense], 0),
        Err(AxisConcatError::ElementType)
    );
}

fn deferred_zeros_tensor(kind: DenseKind, shape: &[i64]) -> TensorValue {
    let len = usize::try_from(shape.iter().product::<i64>()).unwrap();
    let storage = DenseStorage::filled_exact(&Value::Float(0.0), kind, len).unwrap();
    assert!(storage.is_deferred_zeros());
    TensorValue::try_contiguous_typed(storage, shape.to_vec()).unwrap()
}

fn dense_floats(kind: DenseKind, shape: &[i64], values: &[f64]) -> TensorValue {
    let storage = DenseStorage::from_values(
        values.iter().copied().map(Value::Float).collect(),
        Some(kind),
    );
    assert!(!storage.is_deferred_zeros());
    TensorValue::try_contiguous_typed(storage, shape.to_vec()).unwrap()
}

fn float_values(tensor: &TensorValue) -> Vec<f64> {
    tensor
        .logical_values()
        .unwrap()
        .into_iter()
        .map(|value| match value {
            Value::Float(x) => x,
            other => panic!("expected float, found {other:?}"),
        })
        .collect()
}

#[test]
fn axis_concat_and_slice_admit_deferred_zeros_for_half_and_f32() {
    for kind in [DenseKind::F16, DenseKind::BF16, DenseKind::F32] {
        // All-deferred-zeros concat along an interior axis keeps input cells deferred.
        let zero_a = deferred_zeros_tensor(kind, &[2, 2, 2]);
        let zero_b = deferred_zeros_tensor(kind, &[2, 1, 2]);
        let all_zeros = concat_axis(&[&zero_a, &zero_b], 1).unwrap();
        assert_eq!(all_zeros.shape, [2, 3, 2]);
        assert_eq!(all_zeros.data.kind(), Some(kind));
        assert!(all_zeros.is_dense_row_major());
        assert_eq!(float_values(&all_zeros), vec![0.0; 12]);
        assert!(zero_a.data.is_deferred_zeros());
        assert!(zero_b.data.is_deferred_zeros());

        // Mixed deferred-zero + materialized concat in both operand orders.
        let nonzero = dense_floats(kind, &[2, 1, 2], &[1.5, -2.0, 3.25, 4.5]);
        let zero_first = concat_axis(&[&zero_a, &nonzero], 1).unwrap();
        assert_eq!(zero_first.shape, [2, 3, 2]);
        assert_eq!(zero_first.data.kind(), Some(kind));
        assert!(zero_first.is_dense_row_major());
        assert_eq!(
            float_values(&zero_first),
            vec![0.0, 0.0, 0.0, 0.0, 1.5, -2.0, 0.0, 0.0, 0.0, 0.0, 3.25, 4.5]
        );
        assert!(zero_a.data.is_deferred_zeros());

        let nonzero_first = concat_axis(&[&nonzero, &zero_a], 1).unwrap();
        assert_eq!(nonzero_first.shape, [2, 3, 2]);
        assert_eq!(nonzero_first.data.kind(), Some(kind));
        assert_eq!(
            float_values(&nonzero_first),
            vec![1.5, -2.0, 0.0, 0.0, 0.0, 0.0, 3.25, 4.5, 0.0, 0.0, 0.0, 0.0]
        );

        // Slice a deferred-zero source directly and slice a mixed output with a deferred witness.
        let zero_source = deferred_zeros_tensor(kind, &[2, 3, 2]);
        let sliced_from_zeros = slice_axis(&zero_source, &[&zero_a, &nonzero], 1, 1).unwrap();
        assert_eq!(sliced_from_zeros.shape, nonzero.shape);
        assert_eq!(sliced_from_zeros.data.kind(), Some(kind));
        assert!(sliced_from_zeros.is_dense_row_major());
        assert_eq!(float_values(&sliced_from_zeros), vec![0.0; 4]);
        assert!(zero_source.data.is_deferred_zeros());

        let sliced_zero_witness = slice_axis(&zero_first, &[&zero_a, &nonzero], 1, 0).unwrap();
        assert_eq!(sliced_zero_witness.shape, zero_a.shape);
        assert_eq!(sliced_zero_witness.data.kind(), Some(kind));
        assert_eq!(float_values(&sliced_zero_witness), vec![0.0; 8]);

        let sliced_nonzero_witness = slice_axis(&zero_first, &[&zero_a, &nonzero], 1, 1).unwrap();
        assert_eq!(sliced_nonzero_witness.shape, nonzero.shape);
        assert_eq!(sliced_nonzero_witness.data.kind(), Some(kind));
        assert_eq!(
            float_values(&sliced_nonzero_witness),
            vec![1.5, -2.0, 3.25, 4.5]
        );

        // Zero-width deferred-zero peer and strided view over deferred zeros.
        let zero_empty = deferred_zeros_tensor(kind, &[2, 0, 2]);
        let with_empty = concat_axis(&[&zero_empty, &nonzero], 1).unwrap();
        assert_eq!(with_empty.shape, nonzero.shape);
        assert_eq!(with_empty.data.kind(), Some(kind));
        assert_eq!(float_values(&with_empty), vec![1.5, -2.0, 3.25, 4.5]);

        let strided_base = deferred_zeros_tensor(kind, &[2, 2]);
        let strided_view = strided_base.sliced_axis_zero(1, 2, 1).unwrap();
        let row = dense_floats(kind, &[1, 2], &[2.5, -1.0]);
        let strided_out = concat_axis(&[&strided_view, &row], 0).unwrap();
        assert_eq!(strided_out.shape, [2, 2]);
        assert_eq!(strided_out.data.kind(), Some(kind));
        assert_eq!(float_values(&strided_out), vec![0.0, 0.0, 2.5, -1.0]);
    }
}

#[test]
fn axis_concat_deferred_zeros_preserves_type_and_storage_validation() {
    let f16_zeros = deferred_zeros_tensor(DenseKind::F16, &[2, 2]);
    let bf16_zeros = deferred_zeros_tensor(DenseKind::BF16, &[2, 2]);
    let f32_zeros = deferred_zeros_tensor(DenseKind::F32, &[2, 2]);
    let f64_zeros = deferred_zeros_tensor(DenseKind::F64, &[2, 2]);
    let f32_dense = dense_floats(DenseKind::F32, &[2, 2], &[1.0, 2.0, 3.0, 4.0]);

    assert_eq!(
        concat_axis(&[&f16_zeros, &bf16_zeros], 0),
        Err(AxisConcatError::ElementType)
    );
    assert_eq!(
        concat_axis(&[&f16_zeros, &f32_dense], 0),
        Err(AxisConcatError::ElementType)
    );
    assert_eq!(
        concat_axis(&[&f32_zeros, &f64_zeros], 0),
        Err(AxisConcatError::ElementType)
    );

    let boxed_floats = TensorValue::try_contiguous_typed(
        DenseStorage::Values(vec![Value::Float(1.1), Value::Float(2.2)]),
        vec![2],
    )
    .unwrap();
    let f16_vec = deferred_zeros_tensor(DenseKind::F16, &[2]);
    assert_eq!(
        concat_axis(&[&f16_vec, &boxed_floats], 0),
        Err(AxisConcatError::ElementType)
    );

    let f32_vec = deferred_zeros_tensor(DenseKind::F32, &[2]);
    let mixed = concat_axis(&[&f32_vec, &boxed_floats], 0).unwrap();
    assert_eq!(mixed.shape, [4]);
    assert_eq!(float_values(&mixed), vec![0.0, 0.0, 1.1, 2.2]);

    let bad_boxed = TensorValue::try_contiguous_typed(
        DenseStorage::Values(vec![Value::Int(1), Value::Float(2.2)]),
        vec![2],
    )
    .unwrap();
    assert_eq!(
        concat_axis(&[&f32_vec, &bad_boxed], 0),
        Err(AxisConcatError::ElementType)
    );

    let deferred_vec = TensorValue::try_contiguous_typed(
        DenseStorage::fresh_zeros_vector(DenseKind::F32, 2, 2),
        vec![2],
    )
    .unwrap();
    assert_eq!(
        concat_axis(&[&deferred_vec, &deferred_vec], 0),
        Err(AxisConcatError::UnsupportedStorage)
    );
    assert_eq!(
        slice_axis(&deferred_vec, &[&deferred_vec], 0, 0),
        Err(AxisConcatError::UnsupportedStorage)
    );
}
