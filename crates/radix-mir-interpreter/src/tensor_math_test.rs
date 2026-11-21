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
    Type::SizedNumeric(Primitive::Numerus, width)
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
