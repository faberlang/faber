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

#[test]
fn shape_wide_decode_errors_preserve_scalar_order_and_optional_skips() {
    use radix_mir::MirShapeExpr;
    use radix_runtime_contract::trap::text::{
        TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE, TENSOR_SHAPE_SCALAR_NOT_INTEGER,
    };
    let wide = MirShapeExpr::ScalarArgument { argument: 1 };
    let arguments = [Value::Float(1.0), Value::Nil];
    let errors = [None, Some(TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE)];
    assert_eq!(
        super::shape_error_message(&wide, &arguments, &errors, TENSOR_SHAPE_SCALAR_NOT_INTEGER),
        TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE
    );
    let earlier_invalid = MirShapeExpr::Product(vec![
        MirShapeExpr::ScalarArgument { argument: 0 },
        wide.clone(),
    ]);
    assert_eq!(
        super::shape_error_message(
            &earlier_invalid,
            &arguments,
            &errors,
            TENSOR_SHAPE_SCALAR_NOT_INTEGER
        ),
        TENSOR_SHAPE_SCALAR_NOT_INTEGER
    );
    let optional = MirShapeExpr::Product(vec![
        MirShapeExpr::TensorAxis {
            argument: 0,
            axis: 0,
        },
        wide,
    ]);
    assert!(radix_mir_values::shape_expr_uses_nil_carrier(
        &optional,
        &[Value::Nil, Value::Nil]
    ));
}

#[test]
fn wide_shape_check_reports_errors_and_skips_absent_optional_relations() {
    use super::super::{BRIDGE, FailureRendering, install_host_tensors, read_text_cell};
    use radix_runtime_contract::trap::text::{
        TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE, TENSOR_SHAPE_SCALAR_NEGATIVE,
    };

    // SAFETY: all handles are created and consumed within this live runtime arena.
    unsafe {
        faber_rt_clif::with_run_arena(Vec::new(), |pointer| {
            let arena = &*pointer.cast::<faber_rt_clif::Arena>();
            let arena_ptr = arena as *const faber_rt_clif::Arena;
            install_host_tensors(
                Vec::new(),
                std::path::PathBuf::from("wide-shape-test"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let mut check = Vec::new();
            check.extend_from_slice(&0_u32.to_le_bytes());
            check.extend_from_slice(&1_u32.to_le_bytes());
            check.extend_from_slice(&0_u32.to_le_bytes());
            check.push(1);
            check.extend_from_slice(&0_u32.to_le_bytes());

            for (text, signed, expected) in [
                ("4", 0, None),
                ("-1", 1, Some(TENSOR_SHAPE_SCALAR_NEGATIVE)),
                (
                    "18446744073709551616",
                    0,
                    Some(TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE),
                ),
            ] {
                let mut wide = [0_u64; 3];
                faber_rt_clif::__faber_clif_v1_wide_limbs_from_dec(
                    arena_ptr,
                    wide.as_mut_ptr().cast(),
                    text.as_ptr(),
                    text.len() as i64,
                    128,
                    signed,
                    0,
                );
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena_ptr);
                faber_rt_clif::__faber_clif_v1_list_push_wide(
                    arena_ptr,
                    list,
                    radix_mir_clif::abi::TAG_WIDE_INT as i32,
                    wide.as_ptr().cast(),
                    128,
                );
                let error =
                    super::tensor_shape_check(arena_ptr, check.as_ptr(), check.len() as i64, list);
                match expected {
                    None => assert_eq!(error, 0),
                    Some(message) => {
                        assert_ne!(error, 0);
                        assert_eq!(read_text_cell(error), message);
                    }
                }
            }

            let mut relation = Vec::new();
            relation.extend_from_slice(&1_u32.to_le_bytes());
            relation.extend_from_slice(&0_u32.to_le_bytes());
            relation.push(2);
            relation.extend_from_slice(&0_u32.to_le_bytes());
            relation.extend_from_slice(&0_u32.to_le_bytes());
            relation.push(1);
            relation.extend_from_slice(&1_u32.to_le_bytes());
            let mut overflow = [0_u64; 3];
            let text = "18446744073709551616";
            faber_rt_clif::__faber_clif_v1_wide_limbs_from_dec(
                arena_ptr,
                overflow.as_mut_ptr().cast(),
                text.as_ptr(),
                text.len() as i64,
                128,
                0,
                0,
            );
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena_ptr);
            faber_rt_clif::__faber_clif_v1_list_push(
                arena_ptr,
                list,
                radix_mir_clif::abi::TAG_OPT as i32,
                0,
            );
            faber_rt_clif::__faber_clif_v1_list_push_wide(
                arena_ptr,
                list,
                radix_mir_clif::abi::TAG_WIDE_INT as i32,
                overflow.as_ptr().cast(),
                128,
            );
            assert_eq!(
                super::tensor_shape_check(
                    arena_ptr,
                    relation.as_ptr(),
                    relation.len() as i64,
                    list
                ),
                0
            );
            BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        });
    }
}
