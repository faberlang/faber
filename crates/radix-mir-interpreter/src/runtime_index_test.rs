//! Runner pins for map reads selected by the MIR operation's static result type, and for the
//! bounded-list `est` tag check.

use super::*;
use handroll::FxHashMap;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirRuntimeCall, MirType,
    MirTypeCheckOp, MirValidationContext, MirValueId,
};
use radix_types::{IndexExpr, Primitive, TypeTable};

/// Index an empty `map<textus, element>` with `read` deciding the MIR call's declared result
/// type from the element type.
fn eval_missing_tabula_key_typed(
    element: Primitive,
    read: impl FnOnce(&mut TypeTable, TypeId) -> TypeId,
) -> Result<Value, RunnerError> {
    let mut type_table = TypeTable::new();
    let key = type_table.primitive(Primitive::String);
    let element = type_table.primitive(element);
    let return_ty = read(&mut type_table, element);
    let _declared = type_table.map(key, element);
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(return_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let frame = runner.frames.last_mut().unwrap();
    frame.values.insert(
        MirValueId(0),
        Value::Map(Rc::new(RefCell::new(FxHashMap::default()))),
    );
    frame
        .values
        .insert(MirValueId(1), Value::Str("missing".into()));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(return_ty),
    };
    runner.eval_runtime_call(&call, Span::default())
}

fn eval_missing_tabula_key(optional: bool) -> Result<Value, RunnerError> {
    eval_missing_tabula_key_typed(Primitive::Int, |table, element| {
        if optional {
            table.option(element)
        } else {
            element
        }
    })
}

#[test]
fn non_optional_tabula_missing_key_is_a_hard_runner_error() {
    let error = eval_missing_tabula_key(false)
        .expect_err("tabula<textus, numerus> missing key must fail hard, not return nihil");
    assert_eq!(error.code, "runner_internal");
    assert_eq!(error.issue, "runner_tabula_missing_key");
    assert_eq!(error.arg("detail").as_deref(), Some("map missing key"));
    assert_eq!(error.arg("fault_family").as_deref(), Some("MapFault"));
    assert_eq!(error.arg("fault_variant").as_deref(), Some("MissingKey"));
}

#[test]
fn optional_tabula_missing_key_returns_none() {
    let value = eval_missing_tabula_key(true)
        .expect("tabula<textus, numerus union nihil> missing key must stay legal");
    assert_eq!(value, Value::Nil);
}

#[test]
fn value_tabula_missing_key_returns_nil() {
    let value = eval_missing_tabula_key_typed(Primitive::Value, |_, element| element)
        .expect("tabula<textus, value> missing key must yield nihil, not a hard runner error");
    assert_eq!(value, Value::Nil);
}

/// Evaluate `value est lista<numerus, magnitudo 8>` (or `non est`) against one runner value.
fn eval_bounded_list_type_check(value: Value, positive: bool) -> Value {
    let mut type_table = TypeTable::new();
    let numerus = type_table.primitive(Primitive::Int);
    let bool_ty = type_table.primitive(Primitive::Bool);
    let capacity = type_table.intern_index(IndexExpr::Literal(8));
    let bounded = type_table.bounded_array(numerus, capacity);
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(bool_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), value);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
            positive,
            ty: MirType::semantic(bounded),
        }),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(bool_ty),
    };
    runner
        .eval_runtime_call(&call, Span::default())
        .expect("bounded lista type check evaluates")
}

#[test]
fn a_boxed_list_is_a_bounded_list() {
    let list = Value::Array(Rc::new(RefCell::new(vec![Value::Int(1), Value::Int(2)])));
    assert_eq!(
        eval_bounded_list_type_check(list.clone(), true),
        Value::Bool(true)
    );
    assert_eq!(
        eval_bounded_list_type_check(list, false),
        Value::Bool(false)
    );
}

#[test]
fn a_non_list_is_not_a_bounded_list() {
    assert_eq!(
        eval_bounded_list_type_check(Value::Int(1), true),
        Value::Bool(false)
    );
}

#[test]
fn fault_code_for_display_name_reads_the_registry() {
    assert_eq!(
        fault_code_for_display_name("IoFault.NotFound"),
        Some("ERR001")
    );
    assert_eq!(
        fault_code_for_display_name("IoFault.Permission"),
        Some("ERR002")
    );
}

#[test]
fn fault_code_for_display_name_rejects_unregistered_shapes() {
    assert_eq!(fault_code_for_display_name("IoFault.NoSuch"), None);
    assert_eq!(fault_code_for_display_name("NotFound"), None);
    assert_eq!(fault_code_for_display_name("Other.NotFound"), None);
}

/// `∛` is the real cube root, so it is defined for negatives (`∛ -8.0` is `-2.0`) and keeps
/// the sign of a negative zero.
#[test]
fn cbrt_is_the_real_cube_root() {
    assert_eq!(apply_math_function(MirMathFunction::Cbrt, -8.0), -2.0);
    assert_eq!(apply_math_function(MirMathFunction::Cbrt, 8.0), 2.0);
    assert!(
        apply_math_function(MirMathFunction::Cbrt, -0.0).is_sign_negative(),
        "cbrt(-0.0) must keep the negative sign"
    );
}

/// A tensor bracket store outside the shape is the fatal write trap, carrying the declared
/// `IndexFault.TensorStoreOutOfBounds` identity instead of a bare internal detail.
#[test]
fn tensor_store_out_of_range_carries_the_declared_trap_identity() {
    use crate::value::TensorValue;

    let type_table = TypeTable::new();
    let vacuum = type_table.primitive(Primitive::Void);
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(vacuum),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let frame = runner.frames.last_mut().unwrap();
    frame.values.insert(
        MirValueId(0),
        Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
            vec![Value::Float(0.0)],
            vec![1],
        )))),
    );
    frame.values.insert(
        MirValueId(1),
        Value::Array(Rc::new(RefCell::new(vec![Value::Int(3)]))),
    );
    frame.values.insert(MirValueId(2), Value::Float(9.0));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
            MirOperand::Value(MirValueId(2)),
        ],
        return_ty: MirType::semantic(vacuum),
    };
    let error = runner
        .eval_runtime_call(&call, Span::default())
        .expect_err("an out-of-range tensor store must fail");
    assert_eq!(error.issue, "runner_tensor_ponde_invalid_index");
    assert_eq!(error.arg("fault_family").as_deref(), Some("IndexFault"));
    assert_eq!(
        error.arg("fault_variant").as_deref(),
        Some("TensorStoreOutOfBounds")
    );
}

/// A list bracket store outside the live length is the fatal write trap, carrying the same
/// declared `IndexFault.ListIndexOutOfBounds` identity as the bracket read.
#[test]
fn list_store_out_of_range_carries_the_read_trap_identity() {
    let mut type_table = TypeTable::new();
    let numerus = type_table.primitive(Primitive::Int);
    let list = type_table.array(numerus);
    let vacuum = type_table.primitive(Primitive::Void);
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(list),
            mutable: true,
            span: Span::default(),
        }],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(vacuum),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let frame = runner.frames.last_mut().unwrap();
    frame.locals[0] = Some(Value::Array(Rc::new(RefCell::new(vec![
        Value::Int(1),
        Value::Int(2),
    ]))));
    frame.values.insert(MirValueId(0), Value::Int(2));
    let place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Value(MirValueId(0)))],
    };
    let error = runner
        .write_place(&place, Value::Int(9), Span::default())
        .expect_err("an out-of-range list store must fail");
    assert_eq!(
        error.arg("detail").as_deref(),
        Some("array index out of bounds")
    );
    assert_eq!(error.arg("fault_family").as_deref(), Some("IndexFault"));
    assert_eq!(
        error.arg("fault_variant").as_deref(),
        Some("ListIndexOutOfBounds")
    );
}

#[test]
fn complex_list_matches_list_type_check() {
    let cell = crate::dense::ComplexListCell::from_values(
        radix_types::FloatFormat::F32,
        vec![Value::Complex(1.0, 2.0)],
    )
    .unwrap();
    let value = Value::ComplexList(Rc::new(RefCell::new(cell)));
    assert_eq!(eval_bounded_list_type_check(value, true), Value::Bool(true));
}

#[test]
fn complex_list_lift_refuses_even_with_empty_boxed_operand() {
    use radix_mir::MirLiftOp;
    let mut types = TypeTable::new();
    let component = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let element = types.complex(component);
    let list = types.array(element);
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
        return_ty: MirType::semantic(list),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let packed = crate::dense::ComplexListCell::from_values(
        radix_types::FloatFormat::F32,
        vec![Value::Complex(1.0, 2.0)],
    )
    .unwrap();
    let frame = runner.frames.last_mut().unwrap();
    frame.values.insert(
        MirValueId(0),
        Value::ComplexList(Rc::new(RefCell::new(packed))),
    );
    frame
        .values
        .insert(MirValueId(1), Value::Array(Rc::new(RefCell::new(vec![]))));
    let args = [
        MirOperand::Value(MirValueId(0)),
        MirOperand::Value(MirValueId(1)),
    ];
    let error = runner
        .array_lift(
            &args,
            Span::default(),
            MirLiftOp::Add,
            MirType::semantic(list),
        )
        .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(error.issue, "runner_complex_list_elementwise_unsupported");
}

#[test]
fn complex_list_contains_refuses_by_name() {
    let cell = crate::dense::ComplexListCell::from_values(
        radix_types::FloatFormat::F32,
        vec![Value::Complex(1.0, 2.0)],
    )
    .unwrap();
    let error = crate::Runner::<crate::host::BufferHost>::collection_contains(
        Value::ComplexList(Rc::new(RefCell::new(cell))),
        Value::Complex(1.0, 2.0),
        Span::default(),
    )
    .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(error.issue, "runner_complex_list_contains_unsupported");
    assert!(
        crate::Runner::<crate::host::BufferHost>::collection_contains(
            Value::Array(Rc::new(RefCell::new(vec![Value::Complex(1.0, 2.0)]))),
            Value::Complex(1.0, 2.0),
            Span::default(),
        )
        .unwrap()
    );
}

#[test]
fn complex_list_tensor_input_refuses_by_name() {
    let mut types = TypeTable::new();
    let component = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let element = types.complex(component);
    let list = types.array(element);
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
        return_ty: MirType::semantic(list),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let packed = crate::dense::ComplexListCell::from_values(
        radix_types::FloatFormat::F32,
        vec![Value::Complex(1.0, 2.0)],
    )
    .unwrap();
    let frame = runner.frames.last_mut().unwrap();
    frame.values.insert(
        MirValueId(0),
        Value::ComplexList(Rc::new(RefCell::new(packed))),
    );
    frame.values.insert(
        MirValueId(1),
        Value::Array(Rc::new(RefCell::new(vec![Value::Int(3)]))),
    );
    let error = runner
        .array_arg(&MirOperand::Value(MirValueId(0)), Span::default())
        .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(
        error.issue,
        "runner_complex_list_tensor_construction_unsupported"
    );
    assert_eq!(
        runner
            .array_arg(&MirOperand::Value(MirValueId(1)), Span::default())
            .unwrap(),
        vec![Value::Int(3)]
    );
}

#[test]
fn complex_list_collection_operations_refuse_by_name() {
    let mut types = TypeTable::new();
    let component = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let element = types.complex(component);
    let list = types.array(element);
    let capacity = types.intern_index(IndexExpr::Literal(1));
    let tensor = types.tensor_with_shape(element, capacity);
    let cursor = types.cursor(element);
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
        return_ty: MirType::semantic(list),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let packed = crate::dense::ComplexListCell::from_values(
        radix_types::FloatFormat::F32,
        vec![Value::Complex(1.0, 2.0)],
    )
    .unwrap();
    let frame = runner.frames.last_mut().unwrap();
    frame.values.insert(
        MirValueId(0),
        Value::ComplexList(Rc::new(RefCell::new(packed))),
    );
    frame.values.insert(MirValueId(1), Value::Complex(3.0, 4.0));
    for (op, issue, binary) in [
        (
            MirCollectionOp::Append,
            "runner_complex_list_append_unsupported",
            true,
        ),
        (
            MirCollectionOp::AppendImmutable,
            "runner_complex_list_append_immutable_unsupported",
            true,
        ),
        (
            MirCollectionOp::First,
            "runner_complex_list_first_last_unsupported",
            false,
        ),
        (
            MirCollectionOp::Last,
            "runner_complex_list_first_last_unsupported",
            false,
        ),
        (
            MirCollectionOp::RemoveFirst,
            "runner_complex_list_remove_first_unsupported",
            false,
        ),
        (
            MirCollectionOp::RemoveLast,
            "runner_complex_list_remove_last_unsupported",
            false,
        ),
        (
            MirCollectionOp::Reverse,
            "runner_complex_list_reverse_unsupported",
            false,
        ),
        (
            MirCollectionOp::ReverseInPlace,
            "runner_complex_list_reverse_in_place_unsupported",
            false,
        ),
        (
            MirCollectionOp::Sort,
            "runner_complex_list_sort_unsupported",
            false,
        ),
        (
            MirCollectionOp::Sum,
            "runner_complex_list_sum_unsupported",
            false,
        ),
        (
            MirCollectionOp::ArgMax,
            "runner_complex_list_arg_extremum_unsupported",
            false,
        ),
        (
            MirCollectionOp::ArgMin,
            "runner_complex_list_arg_extremum_unsupported",
            false,
        ),
        (
            MirCollectionOp::SortByKeys,
            "runner_complex_list_sort_by_keys_unsupported",
            true,
        ),
    ] {
        let mut args = vec![MirOperand::Value(MirValueId(0))];
        if binary {
            args.push(MirOperand::Value(MirValueId(1)));
        }
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(op),
            args,
            return_ty: MirType::semantic(list),
        };
        let error = runner
            .eval_runtime_call(&call, Span::default())
            .unwrap_err();
        assert_eq!(error.code, "runner_internal");
        assert_eq!(error.issue, issue);
    }
    let packed = runner.frames.last().unwrap().values[&MirValueId(0)].clone();
    let mut object = FxHashMap::default();
    object.insert(crate::value::MapKey::Str("items".into()), packed);
    let error = runner
        .convert_to_json(
            Value::Map(Rc::new(RefCell::new(object))),
            None,
            Span::default(),
        )
        .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(
        error.issue,
        "runner_complex_list_json_conversion_unsupported"
    );
    let mut object = FxHashMap::default();
    object.insert(
        crate::value::MapKey::Str("items".into()),
        Value::Array(Rc::new(RefCell::new(vec![Value::Int(1)]))),
    );
    assert!(
        runner
            .convert_to_json(
                Value::Map(Rc::new(RefCell::new(object))),
                None,
                Span::default()
            )
            .is_ok()
    );

    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(2), Value::Int(0));
    for (op, issue, args) in [
        (
            MirCollectionOp::Slice,
            "runner_complex_list_slice_unsupported",
            vec![
                MirOperand::Value(MirValueId(0)),
                MirOperand::Value(MirValueId(2)),
                MirOperand::Value(MirValueId(2)),
            ],
        ),
        (
            MirCollectionOp::Take,
            "runner_complex_list_copy_view_unsupported",
            vec![
                MirOperand::Value(MirValueId(0)),
                MirOperand::Value(MirValueId(2)),
            ],
        ),
        (
            MirCollectionOp::TakeLast,
            "runner_complex_list_copy_view_unsupported",
            vec![
                MirOperand::Value(MirValueId(0)),
                MirOperand::Value(MirValueId(2)),
            ],
        ),
        (
            MirCollectionOp::DropFirst,
            "runner_complex_list_copy_view_unsupported",
            vec![
                MirOperand::Value(MirValueId(0)),
                MirOperand::Value(MirValueId(2)),
            ],
        ),
    ] {
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(op),
            args,
            return_ty: MirType::semantic(list),
        };
        let error = runner
            .eval_runtime_call(&call, Span::default())
            .unwrap_err();
        assert_eq!(error.code, "runner_internal");
        assert_eq!(error.issue, issue);
    }
    let error = runner
        .convert_to_array(
            runner
                .frames
                .last()
                .unwrap()
                .values
                .get(&MirValueId(0))
                .unwrap()
                .clone(),
            list,
            element,
            None,
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_eq!(error.issue, "runner_complex_list_conversion_unsupported");
    let packed = runner
        .frames
        .last()
        .unwrap()
        .values
        .get(&MirValueId(0))
        .unwrap()
        .clone();
    let error = runner
        .convert_to_set(packed.clone(), Span::default())
        .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(
        error.issue,
        "runner_complex_list_set_conversion_unsupported"
    );
    let error = runner
        .convert_to_queue_stack(packed.clone(), list, element, &[], Span::default())
        .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(
        error.issue,
        "runner_complex_list_queue_stack_conversion_unsupported"
    );
    for (target, issue) in [
        (tensor, "runner_complex_list_tensor_conversion_unsupported"),
        (cursor, "runner_complex_list_cursor_conversion_unsupported"),
    ] {
        let error = runner
            .convert_to_eager_sequence(packed.clone(), list, target, &[], None, Span::default())
            .unwrap_err();
        assert_eq!(error.code, "runner_internal");
        assert_eq!(error.issue, issue);
    }
    let boxed_ints = Value::Array(Rc::new(RefCell::new(vec![Value::Int(7)])));
    assert!(matches!(
        runner
            .convert_to_set(boxed_ints.clone(), Span::default())
            .unwrap(),
        Value::Set(_)
    ));
    let boxed_complex = Value::Array(Rc::new(RefCell::new(vec![Value::Complex(1.0, 2.0)])));
    let cursor_copy = runner
        .convert_to_eager_sequence(
            boxed_complex.clone(),
            list,
            cursor,
            &[],
            None,
            Span::default(),
        )
        .unwrap();
    assert!(
        matches!(cursor_copy, Value::Array(cell) if *cell.borrow() == vec![Value::Complex(1.0, 2.0)])
    );
    let copied = runner
        .convert_to_queue_stack(boxed_complex, list, element, &[], Span::default())
        .unwrap();
    assert!(
        matches!(copied, Value::Array(cell) if *cell.borrow() == vec![Value::Complex(1.0, 2.0)])
    );
    let error = runner
        .convert_to_bounded_array(
            packed.clone(),
            list,
            element,
            capacity,
            None,
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_eq!(error.issue, "runner_complex_list_conversion_unsupported");
    let error = runner
        .convert_to_ranged_array(
            packed,
            list,
            element,
            0,
            Some(1),
            None,
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_eq!(error.issue, "runner_complex_list_conversion_unsupported");
    let packed = runner
        .frames
        .last()
        .unwrap()
        .values
        .get(&MirValueId(0))
        .unwrap()
        .clone();
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), packed);
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(0),
        Value::Array(Rc::new(RefCell::new(vec![Value::Int(1)]))),
    );
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::SortByKeys),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(list),
    };
    let error = runner
        .eval_runtime_call(&call, Span::default())
        .unwrap_err();
    assert_eq!(error.issue, "runner_complex_list_sort_by_keys_unsupported");
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), Value::Complex(3.0, 4.0));
    let boxed = Rc::new(RefCell::new(vec![Value::Complex(1.0, 2.0)]));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), Value::Array(boxed.clone()));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(list),
    };
    runner.eval_runtime_call(&call, Span::default()).unwrap();
    assert_eq!(
        *boxed.borrow(),
        vec![Value::Complex(1.0, 2.0), Value::Complex(3.0, 4.0)]
    );
}

#[test]
fn complex_list_nested_conversion_refusal_survives_recovery() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64);
    let c32 = types.complex(f32_ty);
    let c64 = types.complex(f64_ty);
    let list32 = types.array(c32);
    let list64 = types.array(c64);
    let outer32 = types.array(list32);
    let context = MirValidationContext::new(&types);
    let program = MirProgram::new();
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    let packed = Value::ComplexList(Rc::new(RefCell::new(
        crate::dense::ComplexListCell::from_values(
            radix_types::FloatFormat::F32,
            vec![Value::Complex(1.0, 2.0)],
        )
        .unwrap(),
    )));
    let recovery = MirOperand::Value(MirValueId(999));
    let error = runner
        .convert_to_array(
            Value::Array(Rc::new(RefCell::new(vec![packed]))),
            outer32,
            list64,
            Some(&recovery),
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(error.issue, "runner_complex_list_conversion_unsupported");
}

#[test]
fn complex_list_dynamic_extraction_refuses_by_name() {
    let mut types = TypeTable::new();
    let component = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let element = types.complex(component);
    let list = types.array(element);
    let dynamic = types.primitive(Primitive::Value);
    let dynamic_list = types.array(dynamic);
    let extent = types.intern_index(IndexExpr::Literal(0));
    let tensor = types.tensor_with_shape(element, extent);
    let context = MirValidationContext::new(&types);
    let program = MirProgram::new();
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    for target in [list, tensor] {
        let cell = crate::dense::ComplexListCell::from_values(
            radix_types::FloatFormat::F32,
            vec![Value::Complex(1.0, 2.0)],
        )
        .unwrap();
        let error = runner
            .extract_dynamic_value_for_type(
                Value::ComplexList(Rc::new(RefCell::new(cell))),
                target,
                &[],
                Span::default(),
                crate::conversio::MissingFieldPolicy::Valor,
            )
            .unwrap_err();
        assert_eq!(error.code, "runner_internal");
        assert_eq!(
            error.issue,
            "runner_complex_list_dynamic_extraction_unsupported"
        );
    }
    let packed = Value::ComplexList(Rc::new(RefCell::new(
        crate::dense::ComplexListCell::from_values(
            radix_types::FloatFormat::F32,
            vec![Value::Complex(1.0, 2.0)],
        )
        .unwrap(),
    )));
    // A recovery operand must not mask an unsupported packed extraction.
    let recovery = MirOperand::Value(MirValueId(999));
    let error = runner
        .convert_to_array(
            Value::Array(Rc::new(RefCell::new(vec![packed]))),
            dynamic_list,
            list,
            Some(&recovery),
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_eq!(error.code, "runner_internal");
    assert_eq!(
        error.issue,
        "runner_complex_list_dynamic_extraction_unsupported"
    );
    // Bounded and ranged wrappers must not turn the same refusal into recovery.
    for ranged in [false, true] {
        let packed = Value::ComplexList(Rc::new(RefCell::new(
            crate::dense::ComplexListCell::from_values(
                radix_types::FloatFormat::F32,
                vec![Value::Complex(1.0, 2.0)],
            )
            .unwrap(),
        )));
        let input = Value::Array(Rc::new(RefCell::new(vec![packed])));
        let result = if ranged {
            runner.convert_to_ranged_array(
                input,
                dynamic_list,
                list,
                0,
                Some(1),
                Some(&recovery),
                &[],
                Span::default(),
            )
        } else {
            runner.convert_to_bounded_array(
                input,
                dynamic_list,
                list,
                extent,
                Some(&recovery),
                &[],
                Span::default(),
            )
        };
        let error = result.unwrap_err();
        assert_eq!(error.code, "runner_internal");
        assert_eq!(
            error.issue,
            "runner_complex_list_dynamic_extraction_unsupported"
        );
    }
    let boxed = Value::Array(Rc::new(RefCell::new(vec![Value::Int(1)])));
    let error = runner
        .convert_to_bounded_array(
            boxed,
            dynamic_list,
            dynamic,
            extent,
            None,
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_ne!(error.code, "runner_internal");
    // Ordinary invalid dynamic values retain the conversion-failure boundary.
    let error = runner
        .convert_to_array(
            Value::Array(Rc::new(RefCell::new(vec![Value::Bool(true)]))),
            dynamic_list,
            list,
            None,
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_ne!(error.code, "runner_internal");
    let result = runner
        .extract_dynamic_value_for_type(
            Value::Array(Rc::new(RefCell::new(vec![]))),
            list,
            &[],
            Span::default(),
            crate::conversio::MissingFieldPolicy::Valor,
        )
        .unwrap();
    assert!(matches!(result, Value::Array(cell) if cell.borrow().is_empty()));
}
