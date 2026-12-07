//! CPU reference meaning for grid and nested `FilumReduce` nodes.

use super::*;
use crate::host::BufferHost;
use crate::store::RUNNER_ISSUE_IMPLICIT_STORE_TRAP;
use crate::value::TensorValue;
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirFilumCoordinate, MirFilumForm, MirFilumGroupKey, MirFilumGroupOp,
    MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirReduceOp, MirRuntimeCall,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValueId,
};
use radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

fn tensor_type(types: &mut TypeTable, element: radix_types::TypeId, extent: u64) -> MirType {
    let axis = types.intern_index(IndexExpr::Literal(extent));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis]));
    MirType::semantic(types.tensor_with_shape(element, shape))
}

fn parameter(local: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn function(
    id: u32,
    params: Vec<MirParam>,
    return_ty: MirType,
    returned: MirOperand,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params,
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(returned)),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn run_grouped(
    op: MirReduceOp,
    source_values: Vec<Value>,
    key_values: Vec<Value>,
) -> Result<Value, RunnerError> {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let bool_ty = types.primitive(Primitive::Bool);
    let source_element = if op == MirReduceOp::Count {
        bool_ty
    } else {
        f32_ty
    };
    let result_element = if op == MirReduceOp::Count {
        i32_ty
    } else {
        f32_ty
    };
    let _source_tensor_ty = tensor_type(&mut types, source_element, 5);
    let key_tensor_ty = tensor_type(&mut types, i32_ty, 5);
    let result_tensor_ty = tensor_type(&mut types, result_element, 4);
    let source_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        source_values,
        vec![5],
    ))));
    let key_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        key_values,
        vec![5],
    ))));
    let coordinate_ty = MirType::semantic(i32_ty);

    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: Vec::new(),
        return_ty: result_tensor_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let has_term_function = op == MirReduceOp::Sum;
    let term_function_id = MirFunctionId(1);
    let key_function_id = MirFunctionId(if has_term_function { 2 } else { 1 });
    if has_term_function {
        program.functions.push(function(
            term_function_id.0,
            vec![
                parameter(0, coordinate_ty),
                parameter(1, MirType::semantic(f32_ty)),
            ],
            MirType::semantic(f32_ty),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ));
    }
    program.functions.push(function(
        key_function_id.0,
        vec![parameter(0, key_tensor_ty), parameter(1, coordinate_ty)],
        coordinate_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))],
        }),
    ));

    let term_ty = if op == MirReduceOp::Count {
        MirType::semantic(bool_ty)
    } else {
        MirType::semantic(f32_ty)
    };
    let filum = MirFilumReduceOp {
        ordered: false,
        op,
        form: MirFilumForm::Grid,
        filum_binder: None,
        term_binder: MirLocalId(1),
        term_binder_name: None,
        coordinates: vec![MirFilumCoordinate {
            local: MirLocalId(0),
            name: None,
        }],
        lane_width: radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP,
        term_body: Vec::new(),
        term_captures: has_term_function.then_some(0),
        term_result: MirLocalId(1),
        term_ty,
        group: Some(MirFilumGroupOp {
            dimensions: vec![4],
            result_element_ty: MirType::semantic(result_element),
            keys: vec![MirFilumGroupKey {
                captures: 1,
                key_ty: coordinate_ty,
            }],
        }),
    };
    let mut args = vec![
        MirOperand::Value(MirValueId(0)),
        MirOperand::Constant(radix_mir::MirConstant::Int(5)),
    ];
    if has_term_function {
        args.push(MirOperand::Constant(radix_mir::MirConstant::Function(
            term_function_id,
        )));
    }
    args.push(MirOperand::Value(MirValueId(1)));
    args.push(MirOperand::Constant(radix_mir::MirConstant::Function(
        key_function_id,
    )));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::ThreadReduce(filum),
        args,
        return_ty: result_tensor_ty,
    };

    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let frame = runner.frames.last_mut().expect("grouped reducer frame");
    frame.values.insert(MirValueId(0), source_tensor);
    frame.values.insert(MirValueId(1), key_tensor);
    runner.eval_runtime_call(&call, Span::default())
}

fn run_ungrouped(
    form: MirFilumForm,
    width: NumericWidth,
    source_values: Vec<Value>,
    store_result: bool,
) -> Result<Value, RunnerError> {
    run_ungrouped_with_op(MirReduceOp::Sum, form, width, source_values, store_result)
}

fn run_ungrouped_with_op(
    op: MirReduceOp,
    form: MirFilumForm,
    width: NumericWidth,
    source_values: Vec<Value>,
    store_result: bool,
) -> Result<Value, RunnerError> {
    let mut types = TypeTable::new();
    let primitive = if width.is_float() {
        Primitive::Float
    } else {
        Primitive::Int
    };
    let element = types.sized_numeric(primitive, width);
    let extent = i64::try_from(source_values.len()).expect("test source extent");
    let _source_ty = tensor_type(
        &mut types,
        element,
        u64::try_from(extent).expect("nonnegative test extent"),
    );
    let result_ty = MirType::semantic(element);
    let source = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        source_values,
        vec![extent],
    ))));
    let flat_nested = form == MirFilumForm::Nested;
    let coordinates = if flat_nested {
        Vec::new()
    } else {
        vec![MirFilumCoordinate {
            local: MirLocalId(0),
            name: None,
        }]
    };
    let filum = MirFilumReduceOp {
        ordered: false,
        op,
        form,
        filum_binder: None,
        term_binder: MirLocalId(1),
        term_binder_name: None,
        coordinates,
        lane_width: radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP,
        term_body: Vec::new(),
        term_captures: None,
        term_result: MirLocalId(1),
        term_ty: result_ty,
        group: None,
    };
    let mut args = vec![MirOperand::Value(MirValueId(0))];
    if !flat_nested {
        args.push(MirOperand::Constant(radix_mir::MirConstant::Int(extent)));
    }
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::ThreadReduce(filum),
        args,
        return_ty: result_ty,
    };
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: Vec::new(),
        return_ty: result_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .expect("scalar reducer frame")
        .values
        .insert(MirValueId(0), source);
    let result = runner.eval_runtime_call(&call, Span::default())?;
    if store_result {
        let site = HirStoreSite {
            kind: HirStoreKind::Declaration,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        runner
            .eval_implicit_store(&site, element, &result, Span::default())
            .expect("numeric result store policy")
    } else {
        Ok(result)
    }
}

#[test]
fn float_grid_sum_uses_canonical_fixed_block_order() {
    let f64_values = std::iter::once(1.0e16)
        .chain(std::iter::repeat_n(1.0, 2046))
        .chain(std::iter::once(-1.0e16))
        .collect::<Vec<_>>();
    let mut f64_left = 0.0_f64;
    for value in &f64_values {
        f64_left += value;
    }
    let f64_result = run_ungrouped_with_op(
        MirReduceOp::Sum,
        MirFilumForm::Grid,
        NumericWidth::F64,
        f64_values.into_iter().map(Value::Float).collect(),
        false,
    )
    .expect("f64 grid sum");
    let Value::Float(f64_result) = f64_result else {
        panic!("f64 grid sum returned a non-float");
    };
    assert_eq!(f64_result.to_bits(), 1024.0_f64.to_bits());
    assert_ne!(f64_result.to_bits(), f64_left.to_bits());
    assert_eq!(f64_left.to_bits(), 0.0_f64.to_bits());

    let f32_values = std::iter::once(100_000_000.0_f32)
        .chain(std::iter::repeat_n(1.0_f32, 2046))
        .chain(std::iter::once(-100_000_000.0_f32))
        .collect::<Vec<_>>();
    let mut f32_left = 0.0_f32;
    for value in &f32_values {
        f32_left += value;
    }
    let f32_result = run_ungrouped_with_op(
        MirReduceOp::Sum,
        MirFilumForm::Grid,
        NumericWidth::F32,
        f32_values
            .into_iter()
            .map(|value| Value::Float(f64::from(value)))
            .collect(),
        false,
    )
    .expect("f32 grid sum");
    let Value::Float(f32_result) = f32_result else {
        panic!("f32 grid sum returned a non-float");
    };
    let expected_f32 = f64::from(1024.0_f32);
    assert_eq!(f32_result.to_bits(), expected_f32.to_bits());
    assert_ne!(f32_result.to_bits(), f64::from(f32_left).to_bits());
    assert_eq!(f32_left.to_bits(), 0.0_f32.to_bits());
}

#[test]
fn float_thread_sum_uses_block_order_for_grid_and_exact_host_order_for_nested() {
    let square_values = (0..1_048_576_usize)
        .map(|index| {
            let value = f32::from(u8::try_from(index % 97).expect("remainder fits in u8"));
            Value::Float(f64::from(value * value))
        })
        .collect::<Vec<_>>();
    let cancellation_values = (0..1_048_576_usize)
        .map(|index| match index % 3 {
            0 => Value::Float(100_000_000.0),
            1 => Value::Float(1.0),
            _ => Value::Float(-100_000_000.0),
        })
        .collect::<Vec<_>>();
    let expected_squares = 3_237_986_560.0_f32;
    let expected_cancellation = 100_000_000.0_f32;

    for form in [MirFilumForm::Grid, MirFilumForm::Nested] {
        let result = run_ungrouped(form, NumericWidth::F32, square_values.clone(), false)
            .expect("float reduction produces a declared-width result");
        let expected_squares = if form == MirFilumForm::Grid {
            f64::from(expected_squares)
        } else {
            f64::from(3_237_984_300.0_f32)
        };
        assert_eq!(
            result,
            Value::Float(expected_squares),
            "square sum in {form:?} form"
        );
        let result = run_ungrouped(form, NumericWidth::F32, cancellation_values.clone(), false)
            .expect("float reduction produces a declared-width result");
        let expected_cancellation = if form == MirFilumForm::Grid {
            f64::from(expected_cancellation)
        } else {
            f64::from(100_349_525.0_f32)
        };
        assert_eq!(
            result,
            Value::Float(expected_cancellation),
            "cancellation sum in {form:?} form"
        );
    }
}

#[test]
fn flat_nested_host_sum_invokes_the_term_helper_and_accumulates_exactly() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let _source_ty = tensor_type(&mut types, f32_ty, 3);
    let source = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![
            Value::Float(100_000_000.0),
            Value::Float(1.0),
            Value::Float(-100_000_000.0),
        ],
        vec![3],
    ))));
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: Vec::new(),
        return_ty: MirType::semantic(f32_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    program.functions.push(function(
        1,
        vec![parameter(0, MirType::semantic(f32_ty))],
        MirType::semantic(f32_ty),
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
    ));
    let filum = MirFilumReduceOp {
        ordered: false,
        op: MirReduceOp::Sum,
        form: MirFilumForm::Nested,
        filum_binder: None,
        term_binder: MirLocalId(1),
        term_binder_name: None,
        coordinates: Vec::new(),
        lane_width: radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP,
        term_body: Vec::new(),
        term_captures: Some(0),
        term_result: MirLocalId(1),
        term_ty: MirType::semantic(f32_ty),
        group: None,
    };
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::ThreadReduce(filum),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Constant(radix_mir::MirConstant::Function(MirFunctionId(1))),
        ],
        return_ty: MirType::semantic(f32_ty),
    };
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .expect("flat nested reducer frame")
        .values
        .insert(MirValueId(0), source);
    assert_eq!(
        runner
            .eval_runtime_call(&call, Span::default())
            .expect("flat nested sum with term helper"),
        Value::Float(1.0)
    );
}

#[test]
fn float_thread_sum_distinguishes_qk1_grid_order_from_exact_nested_order() {
    for (width, values) in [
        (
            NumericWidth::F16,
            vec![
                Value::Float(65_504.0),
                Value::Float(1.0),
                Value::Float(-65_504.0),
            ],
        ),
        (
            NumericWidth::BF16,
            vec![Value::Float(256.0), Value::Float(1.0), Value::Float(-256.0)],
        ),
        (
            NumericWidth::F64,
            vec![
                Value::Float(1.0e16),
                Value::Float(1.0),
                Value::Float(-1.0e16),
            ],
        ),
    ] {
        for form in [MirFilumForm::Grid, MirFilumForm::Nested] {
            let result = run_ungrouped(form, width, values.clone(), false)
                .expect("float reduction supports exact finite accumulation");
            let expected = if form == MirFilumForm::Grid && width == NumericWidth::F64 {
                0.0
            } else {
                1.0
            };
            assert_eq!(result, Value::Float(expected), "{width:?} in {form:?} form");
        }
    }
}

#[test]
fn grouped_float_sum_keeps_each_bucket_exact_until_its_result_rounding() {
    let result = run_grouped(
        MirReduceOp::Sum,
        vec![
            Value::Float(100_000_000.0),
            Value::Float(1.0),
            Value::Float(-100_000_000.0),
            Value::Float(256.0),
            Value::Float(1.0),
        ],
        vec![
            Value::Int(0),
            Value::Int(0),
            Value::Int(0),
            Value::Int(1),
            Value::Int(1),
        ],
    )
    .expect("grouped float sum");
    let Value::Tensor(result) = result else {
        panic!("grouped float sum returned a non-tensor");
    };
    assert_eq!(
        result.borrow().data.to_values(),
        vec![
            Value::Float(1.0),
            Value::Float(257.0),
            Value::Float(0.0),
            Value::Float(0.0),
        ]
    );
}

#[test]
fn nested_thread_reduce_executes_as_a_row_major_reference_fold() {
    let result = run_ungrouped(
        MirFilumForm::Nested,
        NumericWidth::F32,
        [1.0, 4.0, 2.0].into_iter().map(Value::Float).collect(),
        false,
    )
    .expect("nested reduction");
    assert!(matches!(result, Value::Float(value) if value.to_bits() == 7.0_f64.to_bits()));
}

#[test]
fn d64_grid_reduce_cancellation() {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for form in [MirFilumForm::Grid, MirFilumForm::Nested] {
        for (carriers, expected) in [
            ([i64::MAX, 1, -i64::MAX], 1),
            ([i64::MIN, -1, i64::MAX], -2),
            ([i64::MAX, i64::MAX, -i64::MAX], i64::MAX),
            ([-i64::MAX, -i64::MAX, i64::MAX], -i64::MAX),
        ] {
            for order in orders {
                let result = run_ungrouped(
                    form,
                    NumericWidth::D64,
                    order.into_iter().map(|i| Value::Int(carriers[i])).collect(),
                    true,
                )
                .expect("wide partials cancel before the d64 store");
                assert_eq!(
                    result,
                    Value::Int(expected),
                    "{form:?}: {carriers:?}, {order:?}"
                );
            }
        }
    }
}

#[test]
fn d64_grid_reduce_preserves_fractional_carriers_across_many_terms() {
    let values = [i64::MAX, 1, -i64::MAX, 125_000_001, -25_000_000]
        .into_iter()
        .cycle()
        .take(5 * 1025)
        .map(Value::Int)
        .collect();
    let result = run_ungrouped(MirFilumForm::Grid, NumericWidth::D64, values, true)
        .expect("exact fractional sum");
    assert_eq!(result, Value::Int(1025 * 100_000_002));
}

#[test]
fn d64_grid_reduce_final_overflow_traps_only_at_the_store() {
    for (carriers, expected, text) in [
        (
            [i64::MAX, 1],
            i128::from(i64::MAX) + 1,
            "92233720368.54775808",
        ),
        (
            [i64::MIN, -1],
            i128::from(i64::MIN) - 1,
            "-92233720368.54775809",
        ),
    ] {
        let values = || carriers.into_iter().map(Value::Int).collect();
        let result = run_ungrouped(MirFilumForm::Grid, NumericWidth::D64, values(), false)
            .expect("out-of-slot-range reduction is still an exact intermediate");
        assert_eq!(result, Value::Dec(expected, 8));

        let error = run_ungrouped(MirFilumForm::Grid, NumericWidth::D64, values(), true)
            .expect_err("the final d64 slot rejects overflow");
        assert_eq!(error.code, crate::RUNNER_CODE_INTERNAL);
        assert_eq!(error.issue, RUNNER_ISSUE_IMPLICIT_STORE_TRAP);
        assert_eq!(error.arg("type"), Some("d64"));
        assert_eq!(error.arg("value"), Some(text));
    }
}

#[test]
fn d64_grid_reduce_dispatch_does_not_widen_integer_sums() {
    let error = run_ungrouped(
        MirFilumForm::Grid,
        NumericWidth::I64,
        [i64::MAX, 1, -i64::MAX]
            .into_iter()
            .map(Value::Int)
            .collect(),
        false,
    )
    .expect_err("ordinary integer collective behavior is unchanged");
    assert_eq!(error.code, crate::RUNNER_CODE_UNSUPPORTED);
    assert_eq!(
        error.issue,
        "runner_faberscript_unsupported_intrinsic_filumreduce_grid_sum_not_yet"
    );
    assert_eq!(
        error.arg("feature"),
        Some("intrinsic FilumReduce(grid, sum)")
    );
}

fn tensor_values(value: Value) -> Vec<Value> {
    let Value::Tensor(tensor) = value else {
        panic!("grouped reduction result is not a tensor");
    };
    let count = tensor.borrow().logical_len().expect("tensor length");
    (0..count)
        .map(|index| tensor.borrow().value_at(index).expect("tensor cell"))
        .collect()
}

#[test]
fn grouped_sum_returns_typed_buckets_and_keeps_empty_bucket_identity() {
    let result = run_grouped(
        MirReduceOp::Sum,
        [2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .map(Value::Float)
            .collect(),
        [1, 0, 1, 2, 1].into_iter().map(Value::Int).collect(),
    )
    .expect("grouped sum");
    assert_eq!(
        tensor_values(result),
        [3.0, 12.0, 5.0, 0.0]
            .into_iter()
            .map(Value::Float)
            .collect::<Vec<_>>()
    );
}

#[test]
fn grouped_count_returns_bucket_counts_and_empty_identities() {
    let result = run_grouped(
        MirReduceOp::Count,
        [false, true, true, true, false]
            .into_iter()
            .map(Value::Bool)
            .collect(),
        [1, 0, 1, 2, 1].into_iter().map(Value::Int).collect(),
    )
    .expect("grouped count");
    assert_eq!(
        tensor_values(result),
        [1, 1, 1, 0].into_iter().map(Value::Int).collect::<Vec<_>>()
    );
}

#[test]
fn grouped_key_out_of_range_uses_the_fatal_tensor_index_error() {
    let error = run_grouped(
        MirReduceOp::Sum,
        [2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .map(Value::Float)
            .collect(),
        [1, 4, 1, 2, 1].into_iter().map(Value::Int).collect(),
    )
    .expect_err("group key 4 is outside [0,4)");
    assert_eq!(error.code, crate::RUNNER_CODE_INTERNAL);
    assert_eq!(error.issue, crate::runner_issue(ERR_ACCIPE_INVALID_INDEX));
}
