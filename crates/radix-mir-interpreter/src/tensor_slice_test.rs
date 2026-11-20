//! Runner tests for strict tensor axis-zero slices and their structured failures.

use super::*;
use crate::lib_test::evaluate_collection_call;
use crate::value::TensorValue;
use radix_mir::{MirIntrinsic, MirRuntimeCall};
use radix_types::TypeId;
use std::sync::Arc;

fn tensor_value(data: Vec<Value>, shape: Vec<i64>) -> Value {
    Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(data, shape))))
}

#[test]
fn tensor_slice_rejects_bad_windows_with_requested_bounds_and_axis_length() {
    let tensor = tensor_value(vec![Value::Int(10), Value::Int(20)], vec![2]);
    let slice = |start, end| {
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
            args: vec![
                MirOperand::Value(MirValueId(0)),
                MirOperand::Value(MirValueId(1)),
                MirOperand::Value(MirValueId(2)),
            ],
            return_ty: MirType::semantic(TypeId(0)),
        };
        evaluate_collection_call(
            &call,
            vec![
                (MirValueId(0), tensor.clone()),
                (MirValueId(1), Value::Int(start)),
                (MirValueId(2), Value::Int(end)),
            ],
        )
    };

    let error = match slice(0, 5) {
        Err(error) => error,
        Ok(_) => panic!("a slice past axis zero must not be clamped"),
    };
    assert_eq!(error.issue, "runner_tensor_accipe_invalid_index");
    assert_eq!(
        error.args,
        vec![
            ("start".to_owned(), "0".to_owned()),
            ("end".to_owned(), "5".to_owned()),
            ("len".to_owned(), "2".to_owned()),
        ]
    );
    for (start, end) in [(2, 1), (-1, 2), (0, -1), (3, 3), (i64::MAX, i64::MAX)] {
        let error = slice(start, end).expect_err("an invalid window must fail");
        assert_eq!(error.issue, "runner_tensor_accipe_invalid_index");
        assert_eq!(error.arg("start"), Some(start.to_string().as_str()));
        assert_eq!(error.arg("end"), Some(end.to_string().as_str()));
        assert_eq!(error.arg("len"), Some("2"));
    }
    for (start, end) in [(0, 0), (2, 2), (0, 2)] {
        let value = slice(start, end).expect("legal empty and full windows must succeed");
        let Value::Tensor(view) = value else {
            panic!("expected tensor view");
        };
        assert_eq!(view.borrow().shape, vec![end - start]);
        let Value::Tensor(base) = &tensor else {
            panic!("expected base tensor");
        };
        assert!(Arc::ptr_eq(&view.borrow().data, &base.borrow().data));
    }

    let in_range = match slice(1, 2) {
        Ok(Value::Tensor(in_range)) => in_range,
        Ok(other) => panic!("expected tensor view, got {other:?}"),
        Err(error) => panic!("in-range window failed: {error:?}"),
    };
    assert_eq!(in_range.borrow().shape, vec![1]);
    let values = in_range.borrow().logical_values();
    assert_eq!(values, Some(vec![Value::Int(20)]));
}
