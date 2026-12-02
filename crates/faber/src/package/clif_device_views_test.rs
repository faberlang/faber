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
