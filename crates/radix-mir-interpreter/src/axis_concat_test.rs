//! `axis_concat`: interpreter execution of the allocating concat and slice-axis intrinsics.

use crate::Value;
use crate::host::BufferHost;
use crate::value::TensorValue;
use radix_lexer::{Interner, Span};
use radix_mir::MirValidationContext;
use radix_mir::{
    MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirOperand,
    MirProgram, MirRuntimeCall, MirType, MirValueId,
};
use radix_types::{TypeId, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

fn make_function() -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn ints(shape: &[i64], base: i64) -> Value {
    let len: usize = shape.iter().product::<i64>() as usize;
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(
            (0..len).map(|i| Value::Int(base + i as i64)).collect(),
            shape.to_vec(),
        )
        .unwrap(),
    )))
}

fn run(call: MirRuntimeCall, values: Vec<Value>) -> Result<Value, crate::RunnerError> {
    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    for (index, value) in values.into_iter().enumerate() {
        runner
            .frames
            .last_mut()
            .unwrap()
            .values
            .insert(MirValueId(index as u32), value);
    }
    runner.eval_runtime_call(&call, Span::default())
}

fn const_int(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

fn tensor(value: MirValueId) -> MirOperand {
    MirOperand::Value(value)
}

fn ints_of(value: &Value) -> Vec<i64> {
    let Value::Tensor(tensor) = value else {
        panic!("expected tensor, found {value:?}")
    };
    tensor
        .borrow()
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
fn axis_concat_interior_axis_allocates_fresh_output_in_operand_order() {
    let a = ints(&[2, 2, 2], 0);
    let b = ints(&[2, 3, 2], 100);
    let c = ints(&[2, 1, 2], 200);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorConcat),
        args: vec![
            const_int(1),
            tensor(MirValueId(0)),
            tensor(MirValueId(1)),
            tensor(MirValueId(2)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let out = run(call, vec![a.clone(), b.clone(), c.clone()]).expect("concat succeeds");
    assert_eq!(
        ints_of(&out),
        vec![
            0, 1, 2, 3, 100, 101, 102, 103, 104, 105, 200, 201, 4, 5, 6, 7, 106, 107, 108, 109,
            110, 111, 202, 203,
        ]
    );
    let Value::Tensor(out_cell) = &out else {
        panic!("tensor")
    };
    let Value::Tensor(a_cell) = &a else {
        panic!("tensor")
    };
    assert!(!std::sync::Arc::ptr_eq(
        &out_cell.borrow().data,
        &a_cell.borrow().data
    ));
    assert_eq!(out_cell.borrow().shape, vec![2, 6, 2]);

    // The companion slice hands each input back its own window.
    for (index, peer) in [&a, &b, &c].iter().enumerate() {
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSliceAxis),
            args: vec![
                const_int(1),
                const_int(index as i64),
                tensor(MirValueId(3)),
                tensor(MirValueId(0)),
                tensor(MirValueId(1)),
                tensor(MirValueId(2)),
            ],
            return_ty: MirType::semantic(TypeId(0)),
        };
        let grad =
            run(call, vec![a.clone(), b.clone(), c.clone(), out.clone()]).expect("slice succeeds");
        assert_eq!(ints_of(&grad), ints_of(peer));
    }
}

#[test]
fn axis_concat_runtime_rejects_non_axis_mismatch_and_bad_leading_constants() {
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorConcat),
        args: vec![
            const_int(0),
            tensor(MirValueId(0)),
            tensor(MirValueId(1)),
            tensor(MirValueId(2)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    // The mismatch hides behind a matching peer: [2,2] ++ [2,2] ++ [2,3] on axis 0.
    let error = run(
        call,
        vec![ints(&[2, 2], 0), ints(&[2, 2], 9), ints(&[2, 3], 0)],
    )
    .expect_err("runtime shape failure");
    assert!(format!("{error:?}").contains("extent mismatch on axis 1"));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorConcat),
        args: vec![
            tensor(MirValueId(1)),
            tensor(MirValueId(0)),
            tensor(MirValueId(0)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let error =
        run(call, vec![ints(&[2, 2], 0), Value::Float(1.0)]).expect_err("axis must be a constant");
    assert!(format!("{error:?}").contains("non-negative integer"));
}
