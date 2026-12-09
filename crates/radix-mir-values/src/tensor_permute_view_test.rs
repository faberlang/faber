//! Internal checks for shared, composable permutation views.

use super::{TensorInverseMap, TensorValue, Value, inverse_view_coordinate};
use crate::tensor_edge::{BuiltinEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

fn tensor() -> TensorValue {
    TensorValue::try_contiguous((0..24).map(Value::Int).collect(), vec![2, 3, 4]).unwrap()
}

#[test]
fn tensor_permute_view_axis_swap_and_materialized_copy() {
    let source = tensor();
    let view = source
        .sliced_axis_zero(1, 2, 1)
        .unwrap()
        .swapped_axes_view(0, 2)
        .unwrap();
    assert!(Arc::ptr_eq(&source.data, &view.data));
    assert_eq!(view.shape, [4, 3, 1]);
    assert!(source.swapped_axes_view(3, 3).is_none());
    assert!(source.swapped_axes_view(0, 3).is_none());
    assert_eq!(
        source.swapped_axes_view(1, 1).unwrap().logical_values(),
        source.logical_values()
    );
    let copied = Value::Tensor(Rc::new(RefCell::new(view))).deep_copy();
    let Value::Tensor(copied) = copied else {
        panic!("expected tensor")
    };
    let copied = copied.borrow();
    assert!(!Arc::ptr_eq(&source.data, &copied.data));
    assert_eq!(copied.shape, [4, 3, 1]);
    assert_eq!(
        copied.logical_values().unwrap(),
        (0..4)
            .flat_map(|c| (0..3).map(move |b| Value::Int(12 + b * 4 + c)))
            .collect::<Vec<_>>()
    );
}

#[test]
fn tensor_permute_view_swap_composes_with_lazy_edges_and_transpose() {
    let mut source = tensor();
    source.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1, 0, 0]));
    assert!(source.resolve_edge_shift(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap)));
    let swapped = source.swapped_axes_view(0, 2).unwrap();
    let composed = swapped.transposed_view().unwrap();
    assert!(Arc::ptr_eq(&source.data, &composed.data));
    assert_eq!(composed.shape, [4, 2, 3]);
    let expected = (0..4)
        .flat_map(|c| {
            (0..2)
                .flat_map(move |a| (0..3).map(move |b| Value::Int(((a + 1) % 2) * 12 + b * 4 + c)))
        })
        .collect::<Vec<_>>();
    assert_eq!(composed.logical_values().unwrap(), expected);
    assert!(
        source
            .swapped_axes_view(1, 1)
            .unwrap()
            .logical_values()
            .is_some()
    );
}

#[test]
fn tensor_permute_view_aliases_and_reads_logical_order() {
    let source = tensor();
    let view = source.permuted_view(&[1, 2, 0]).unwrap();
    assert!(Arc::ptr_eq(&source.data, &view.data));
    assert_eq!(view.shape, [3, 4, 2]);
    let expected: Vec<_> = (0..3)
        .flat_map(|b| (0..4).flat_map(move |c| (0..2).map(move |a| Value::Int(a * 12 + b * 4 + c))))
        .collect();
    let materialized: Vec<_> = (0..24).map(|i| view.value_at(i).unwrap()).collect();
    assert_eq!(materialized, expected);
    let swap = source.permuted_view(&[0, 2, 1]).unwrap();
    assert!(Arc::ptr_eq(&source.data, &swap.data));
    assert_eq!(swap.value_at_coordinates(&[1, 3, 2]), Some(Value::Int(23)));
    assert_eq!(
        source.permuted_view(&[0, 1, 2]).unwrap().value_at(5),
        Some(Value::Int(5))
    );
}

#[test]
fn tensor_permute_view_composes_with_lazy_slice_and_expand() {
    let mut source = tensor();
    source.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1, 0, 0]));
    assert!(source.resolve_edge_shift(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap)));
    let slice = source.sliced_axis_zero(0, 1, 1).unwrap();
    let view = slice
        .permuted_view(&[2, 0, 1])
        .unwrap()
        .expanded_view(vec![2, 4, 1, 3])
        .unwrap();
    assert!(Arc::ptr_eq(&source.data, &view.data));
    let expected: Vec<_> = (0..2)
        .flat_map(|_| (0..4).flat_map(|c| (0..3).map(move |b| Value::Int(12 + b * 4 + c))))
        .collect();
    assert_eq!(
        (0..24)
            .map(|i| view.value_at(i).unwrap())
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn tensor_permute_view_rejects_bad_maps_and_packed_moves() {
    let source = tensor();
    for order in [&[0, 1][..], &[0, 0, 2], &[0, 1, 3]] {
        assert!(source.permuted_view(order).is_none());
    }
    let packed = TensorValue::packed_zeros(6, false, &[2, 8]).unwrap();
    assert!(packed.permuted_view(&[1, 0]).is_none());
    assert!(Arc::ptr_eq(
        &packed.data,
        &packed.permuted_view(&[0, 1]).unwrap().data
    ));
    for order in [vec![0, 0], vec![0, 2], vec![1, 0]] {
        let inverse = TensorInverseMap::Permute {
            output_to_input: order,
        };
        assert!(inverse_view_coordinate(&[0, 0], &[2, 3], &[2, 3], &inverse).is_none());
    }
}

#[test]
fn tensor_permute_view_composes_offset_and_non_self_inverse_orders() {
    let source = tensor();
    let slice = source.sliced_axis_zero(1, 2, 1).unwrap();
    let first = slice.permuted_view(&[1, 2, 0]).unwrap();
    let second = first.permuted_view(&[2, 0, 1]).unwrap();
    assert!(Arc::ptr_eq(&source.data, &second.data));
    assert_eq!(second.shape, [1, 3, 4]);
    assert_eq!(
        (0..12)
            .map(|i| second.value_at(i).unwrap())
            .collect::<Vec<_>>(),
        (12..24).map(Value::Int).collect::<Vec<_>>()
    );
    assert_eq!(first.value_at_coordinates(&[2, 1, 0]), Some(Value::Int(21)));
    assert_eq!(first.value_at_coordinates(&[3, 0, 0]), None);
}

/// The interpreter's materialize/flatten copies a non-custom-edge tensor through
/// `TensorValue::logical_values`; a permuted view is not dense row-major, so that copy
/// must walk ordinals through the recorded permutation and land in logical order.
#[test]
fn tensor_permute_view_logical_values_copy_logical_order() {
    let source = tensor();
    let permuted = source.permuted_view(&[1, 2, 0]).unwrap();
    let expected: Vec<_> = (0..3)
        .flat_map(|b| (0..4).flat_map(move |c| (0..2).map(move |a| Value::Int(a * 12 + b * 4 + c))))
        .collect();
    assert_eq!(permuted.logical_values().unwrap(), expected);
    let swapped = source.permuted_view(&[0, 2, 1]).unwrap();
    let swapped_expected: Vec<_> = (0..2)
        .flat_map(|a| (0..4).flat_map(move |c| (0..3).map(move |b| Value::Int(a * 12 + b * 4 + c))))
        .collect();
    assert_eq!(swapped.logical_values().unwrap(), swapped_expected);
    let identity = source.permuted_view(&[0, 1, 2]).unwrap();
    assert_eq!(
        identity.logical_values().unwrap(),
        (0..24).map(Value::Int).collect::<Vec<_>>()
    );
}

#[test]
fn tensor_permute_view_logical_values_copy_composed_views() {
    let mut source = tensor();
    source.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1, 0, 0]));
    assert!(source.resolve_edge_shift(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap)));
    let composed = source
        .sliced_axis_zero(0, 1, 1)
        .unwrap()
        .permuted_view(&[2, 0, 1])
        .unwrap()
        .expanded_view(vec![2, 4, 1, 3])
        .unwrap();
    let expected: Vec<_> = (0..2)
        .flat_map(|_| (0..4).flat_map(|c| (0..3).map(move |b| Value::Int(12 + b * 4 + c))))
        .collect();
    assert_eq!(composed.logical_values().unwrap(), expected);
    let sliced = tensor().sliced_axis_zero(1, 2, 1).unwrap();
    let twice = sliced
        .permuted_view(&[1, 2, 0])
        .unwrap()
        .permuted_view(&[2, 0, 1])
        .unwrap();
    assert_eq!(
        twice.logical_values().unwrap(),
        (12..24).map(Value::Int).collect::<Vec<_>>()
    );
}

#[test]
fn set_value_at_proven_handles_contiguous_and_transposed_views() {
    let base = TensorValue::try_contiguous(
        (0..6).map(|i| Value::Int((i + 1) * 10)).collect(),
        vec![2, 3],
    )
    .unwrap();
    assert_eq!(base.set_value_at_proven(4, Value::Int(55)), Some(()));
    assert_eq!(base.value_at_proven(4), Some(Value::Int(55)));

    let transposed = base.transposed_view().unwrap();
    // Shape [3, 2]: logical index 1 addresses base [1, 0] == flat index 3.
    assert_eq!(transposed.value_at_proven(1), Some(Value::Int(40)));
    assert_eq!(transposed.set_value_at_proven(1, Value::Int(444)), Some(()));
    assert_eq!(base.value_at_proven(3), Some(Value::Int(444)));
}
