//! K5 (gpu-reset rule 15): the lifted built-in math functions on the runner,
//! the correctness oracle. Each element is the scalar function, IEEE 754 per
//! element: a domain miss is NaN, an overflow is infinity, and the result is
//! stored at the result element width.
// Test fixtures: exact float expectations and small, known-in-range numeric casts.
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use super::*;

use radix_mir::{MirCollectionOp, MirIntrinsic, MirRuntimeCall, MirType};
use radix_types::{MirMathFunction, NumericWidth, Primitive, Type, TypeId};

fn function() -> MirFunction {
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

fn tensor_value(data: Vec<Value>, shape: Vec<i64>) -> Value {
    use crate::value::TensorValue;
    Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(data, shape))))
}

fn int_element(width: NumericWidth) -> Type {
    Type::SizedNumeric(Primitive::Int, width)
}

/// Run `function` over `input` (given shape) with `element` as the result
/// element type.
fn run(
    function_under_test: MirMathFunction,
    element: Type,
    shape: &[i64],
    input: Vec<Value>,
) -> Result<Value, RunnerError> {
    run_op(
        MirCollectionOp::TensorMath(function_under_test),
        element,
        shape,
        input,
    )
}

fn run_op(
    op: MirCollectionOp,
    element: Type,
    shape: &[i64],
    input: Vec<Value>,
) -> Result<Value, RunnerError> {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    let mut host = BufferHost::default();
    let mut types = TypeTable::default();
    let element = types.intern(element);
    let rank_shape = types.rank0_shape();
    let tensor = types.tensor_with_shape(element, rank_shape);
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let mut program = MirProgram::new();
    program.functions.push(function());
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), tensor_value(input, shape.to_vec()));
    runner.eval_runtime_call(
        &MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(op),
            args: vec![MirOperand::Value(MirValueId(0))],
            return_ty: MirType::semantic(tensor),
        },
        Span::default(),
    )
}

fn ints(values: &[i64]) -> Vec<Value> {
    values.iter().copied().map(Value::Int).collect()
}

#[test]
fn integer_elements_are_rejected_by_float_only_functions() {
    for function in MirMathFunction::ALL.into_iter().filter(|f| f.float_only()) {
        let err = run(function, int_element(NumericWidth::I32), &[1], ints(&[4]))
            .expect_err("float-only function on integers");
        assert_eq!(
            err.issue,
            format!("runner_tensor_{}_element_type_mismatch", function.name())
        );
    }
}

fn run_scalar_decimal_sqrt(receiver_ty: Type, input: Value) -> Result<Value, RunnerError> {
    let mut types = TypeTable::new();
    let ty = types.intern(receiver_ty);
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), input);
    runner.eval_runtime_call(
        &MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::ScalarMath(MirMathFunction::Sqrt)),
            args: vec![MirOperand::Value(MirValueId(0))],
            return_ty: MirType::semantic(ty),
        },
        Span::default(),
    )
}

#[test]
fn scalar_math_sqrt_dispatches_decimal_receivers_with_high_scale_and_negative_fault() {
    let d64 = Type::SizedNumeric(Primitive::Int, NumericWidth::D64);
    let bare_decimal = Type::Primitive(Primitive::Decimal);

    for receiver_ty in [d64.clone(), bare_decimal] {
        // 2.0 (carrier 200_000_000) -> 1.41421356 (carrier 141_421_356)
        assert_eq!(
            run_scalar_decimal_sqrt(receiver_ty.clone(), Value::Int(200_000_000)),
            Ok(Value::Int(141_421_356))
        );
        // 4.0 -> 2.0
        assert_eq!(
            run_scalar_decimal_sqrt(receiver_ty.clone(), Value::Int(400_000_000)),
            Ok(Value::Int(200_000_000))
        );
        // High-scale intermediate (3e-8)^6 = 729e-48 -> 27e-24
        assert_eq!(
            run_scalar_decimal_sqrt(receiver_ty.clone(), Value::Dec(729, 48)),
            Ok(Value::Dec(27, 24))
        );
        // High-scale non-perfect square 730e-48
        assert_eq!(
            run_scalar_decimal_sqrt(receiver_ty.clone(), Value::Dec(730, 48)),
            Ok(Value::Dec(27_018_512_172_212_592_061_746_834, 48))
        );
        // High-scale irrational root exceeding i128: (2e-8)^11 = 2048e-88 -> 46-digit DecWide
        let wide_root = run_scalar_decimal_sqrt(receiver_ty.clone(), Value::Dec(2048, 88))
            .expect("2048e-88 sqrt must preserve DecWide");
        assert_eq!(
            crate::decimal::format_value(&wide_root).as_deref(),
            Some(
                "0.0000000000000000000000000000000000000000004525483399593904156165403917471033851422950001"
            )
        );
        // Negative decimal takes the fatal sqrt fault
        let err = run_scalar_decimal_sqrt(receiver_ty, Value::Int(-100_000_000))
            .expect_err("negative d64 sqrt must fault");
        assert_eq!(err.issue, "runner_sqrt_of_negative_float");
    }
}
