//! `axis_concat`: checked host concatenation along an axis and its per-input slice.

use crate::dense::DenseStorage;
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
