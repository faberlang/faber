use super::slice_tensor_view;
use radix_mir_values::dense::DenseStorage;
use radix_mir_values::value::{TensorValue, Value};

#[test]
fn packed_slice_refuses_inner_axis_changes() {
    let tensor =
        TensorValue::packed_from_values(6, false, &[3, 4], (0..12).map(Value::Int).collect())
            .expect("packed fixture");
    let message = Some("tensor slice view crosses packed row padding");
    assert_eq!(
        slice_tensor_view(
            &tensor,
            &[0, 0],
            &[3, 2],
            &[1, 1],
            &[true, true],
            &[false, false]
        )
        .err(),
        message
    );
    assert_eq!(
        slice_tensor_view(
            &tensor,
            &[0, 0],
            &[3, 4],
            &[1, 2],
            &[true, true],
            &[false, false]
        )
        .err(),
        message
    );
    assert_eq!(
        slice_tensor_view(
            &tensor,
            &[0, 0],
            &[3, 1],
            &[1, 1],
            &[true, false],
            &[false, false]
        )
        .err(),
        message
    );
    assert!(
        slice_tensor_view(
            &tensor,
            &[1, 0],
            &[3, 3],
            &[1, 1],
            &[true, true],
            &[false, true]
        )
        .is_ok()
    );
    assert_eq!(
        slice_tensor_view(
            &tensor,
            &[0, 0],
            &[3, i64::MAX],
            &[1, 1],
            &[true, true],
            &[false, true]
        )
        .err(),
        Some("tensor slice-nd shape overflow")
    );

    let dense = TensorValue::try_contiguous_typed(DenseStorage::I64((0..12).collect()), vec![3, 4])
        .expect("dense fixture");
    assert!(
        slice_tensor_view(
            &dense,
            &[0, 0],
            &[3, 2],
            &[1, 1],
            &[true, true],
            &[false, false]
        )
        .is_ok()
    );
}

#[test]
fn duplicate_edge_view_deep_copies_nested_values_with_shared_aliases() {
    use radix_mir_values::tensor_edge::{
        BuiltinEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution,
    };
    use std::{cell::RefCell, rc::Rc};

    let nested = Rc::new(RefCell::new(vec![Value::Int(7)]));
    let mut source = TensorValue::try_contiguous(
        vec![Value::Array(nested.clone()), Value::Array(nested.clone())],
        vec![2],
    )
    .expect("tensor");
    source.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1]));
    assert!(source.resolve_edge_shift(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap)));
    let Value::Tensor(result) = super::duplicate_tensor_value(&source).expect("duplicate") else {
        panic!("tensor expected")
    };
    let values = result.borrow().logical_values().expect("values");
    let (Value::Array(first), Value::Array(second)) = (&values[0], &values[1]) else {
        panic!("arrays expected")
    };
    assert!(Rc::ptr_eq(first, second), "copy preserves internal aliases");
    assert!(!Rc::ptr_eq(first, &nested), "copy must not alias source");
    first.borrow_mut()[0] = Value::Int(9);
    assert_eq!(nested.borrow()[0], Value::Int(7));
    assert_eq!(second.borrow()[0], Value::Int(9));
}
