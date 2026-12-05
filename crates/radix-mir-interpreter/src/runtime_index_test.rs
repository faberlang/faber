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
fn complex_list_lift_handles_length_mismatch_and_eq() {
    use radix_mir::MirLiftOp;
    let mut types = TypeTable::new();
    let component = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let element = types.complex(component);
    let list = types.array(element);
    let bool_ty = types.primitive(Primitive::Bool);
    let bool_list = types.array(bool_ty);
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
    assert_eq!(error.issue, crate::RUNNER_LISTA_LENGTH_MISMATCH);

    let same = crate::dense::ComplexListCell::from_values(
        radix_types::FloatFormat::F32,
        vec![Value::Complex(1.0, 2.0)],
    )
    .unwrap();
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        Value::ComplexList(Rc::new(RefCell::new(same))),
    );
    let mask = runner
        .array_lift(
            &args,
            Span::default(),
            MirLiftOp::Eq,
            MirType::semantic(bool_list),
        )
        .unwrap();
    assert!(matches!(mask, Value::Array(cell) if *cell.borrow() == vec![Value::Bool(true)]));
}

#[test]
fn complex_list_contains_matches_packed_and_boxed() {
    let cell = crate::dense::ComplexListCell::from_values(
        radix_types::FloatFormat::F32,
        vec![Value::Complex(1.0, 2.0), Value::Complex(-3.0, 4.0)],
    )
    .unwrap();
    let packed = Value::ComplexList(Rc::new(RefCell::new(cell)));
    assert!(
        crate::Runner::<crate::host::BufferHost>::collection_contains(
            packed.clone(),
            Value::Complex(-3.0, 4.0),
            Span::default(),
        )
        .unwrap()
    );
    assert!(
        !crate::Runner::<crate::host::BufferHost>::collection_contains(
            packed,
            Value::Complex(9.0, 9.0),
            Span::default(),
        )
        .unwrap()
    );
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
fn complex_list_tensor_input_unpacks_packed_elements() {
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
        vec![Value::Complex(1.0, 2.0), Value::Complex(3.0, -4.0)],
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
    assert_eq!(
        runner
            .array_arg(&MirOperand::Value(MirValueId(0)), Span::default())
            .unwrap(),
        vec![Value::Complex(1.0, 2.0), Value::Complex(3.0, -4.0)]
    );
    assert_eq!(
        runner
            .array_arg(&MirOperand::Value(MirValueId(1)), Span::default())
            .unwrap(),
        vec![Value::Int(3)]
    );
}

#[test]
fn complex_list_collection_ops_and_conversions_preserve_packed_carrier() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64);
    let element = types.complex(f32_ty);
    let element64 = types.complex(f64_ty);
    let list = types.array(element);
    let list64 = types.array(element64);
    let capacity2 = types.intern_index(IndexExpr::Literal(2));
    let tensor2 = types.tensor_with_shape(element, capacity2);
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

    let packed_cell = Rc::new(RefCell::new(
        crate::dense::ComplexListCell::from_values(
            radix_types::FloatFormat::F32,
            vec![Value::Complex(1.0, 2.0)],
        )
        .unwrap(),
    ));
    let frame = runner.frames.last_mut().unwrap();
    frame
        .values
        .insert(MirValueId(0), Value::ComplexList(packed_cell.clone()));
    frame
        .values
        .insert(MirValueId(1), Value::Complex(3.0, -4.0));
    frame
        .values
        .insert(MirValueId(2), Value::Complex(-5.0, 6.0));

    // Append mutates packed storage in place.
    let append = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
    };
    runner.eval_runtime_call(&append, Span::default()).unwrap();
    assert_eq!(
        packed_cell.borrow().to_values(),
        vec![Value::Complex(1.0, 2.0), Value::Complex(3.0, -4.0)]
    );

    // AppendImmutable returns a fresh packed ComplexList without mutating the source.
    let append_imm = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::AppendImmutable),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(2)),
        ],
        return_ty: MirType::semantic(list),
    };
    let Value::ComplexList(appended) = runner
        .eval_runtime_call(&append_imm, Span::default())
        .unwrap()
    else {
        panic!("expected packed complex list from append_immutable");
    };
    assert_eq!(packed_cell.borrow().len(), 2);
    assert_eq!(
        appended.borrow().to_values(),
        vec![
            Value::Complex(1.0, 2.0),
            Value::Complex(3.0, -4.0),
            Value::Complex(-5.0, 6.0),
        ]
    );

    // First / Last.
    let first_call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::First),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(element),
    };
    let last_call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Last),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(element),
    };
    assert_eq!(
        runner
            .eval_runtime_call(&first_call, Span::default())
            .unwrap(),
        Value::Complex(1.0, 2.0)
    );
    assert_eq!(
        runner
            .eval_runtime_call(&last_call, Span::default())
            .unwrap(),
        Value::Complex(3.0, -4.0)
    );

    // Reverse (copy) and ReverseInPlace preserve packed carrier.
    let rev_call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Reverse),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(list),
    };
    let Value::ComplexList(reversed) = runner
        .eval_runtime_call(&rev_call, Span::default())
        .unwrap()
    else {
        panic!("expected packed complex list from reverse");
    };
    assert_eq!(
        reversed.borrow().to_values(),
        vec![Value::Complex(3.0, -4.0), Value::Complex(1.0, 2.0)]
    );
    let rev_in_place = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::ReverseInPlace),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
    };
    runner
        .eval_runtime_call(&rev_in_place, Span::default())
        .unwrap();
    assert_eq!(
        packed_cell.borrow().to_values(),
        vec![Value::Complex(3.0, -4.0), Value::Complex(1.0, 2.0)]
    );

    // Slice, Take, TakeLast, DropFirst return packed sub-images.
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(3), Value::ComplexList(appended));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(4), Value::Int(1));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(5), Value::Int(3));
    let slice_call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Slice),
        args: vec![
            MirOperand::Value(MirValueId(3)),
            MirOperand::Value(MirValueId(4)),
            MirOperand::Value(MirValueId(5)),
        ],
        return_ty: MirType::semantic(list),
    };
    let Value::ComplexList(sliced) = runner
        .eval_runtime_call(&slice_call, Span::default())
        .unwrap()
    else {
        panic!("expected packed complex list from slice");
    };
    assert_eq!(
        sliced.borrow().to_values(),
        vec![Value::Complex(3.0, -4.0), Value::Complex(-5.0, 6.0)]
    );

    for (op, expected) in [
        (MirCollectionOp::Take, vec![Value::Complex(1.0, 2.0)]),
        (MirCollectionOp::TakeLast, vec![Value::Complex(-5.0, 6.0)]),
        (
            MirCollectionOp::DropFirst,
            vec![Value::Complex(3.0, -4.0), Value::Complex(-5.0, 6.0)],
        ),
    ] {
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(op),
            args: vec![
                MirOperand::Value(MirValueId(3)),
                MirOperand::Value(MirValueId(4)),
            ],
            return_ty: MirType::semantic(list),
        };
        let Value::ComplexList(window) = runner.eval_runtime_call(&call, Span::default()).unwrap()
        else {
            panic!("expected packed complex list from {op:?}");
        };
        assert_eq!(window.borrow().to_values(), expected);
    }

    // SortByKeys permutes packed complex list by ordered keys.
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(6),
        Value::Array(Rc::new(RefCell::new(vec![
            Value::Float(10.0),
            Value::Float(1.0),
            Value::Float(5.0),
        ]))),
    );
    let sort_keys = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::SortByKeys),
        args: vec![
            MirOperand::Value(MirValueId(3)),
            MirOperand::Value(MirValueId(6)),
        ],
        return_ty: MirType::semantic(list),
    };
    let Value::ComplexList(sorted) = runner
        .eval_runtime_call(&sort_keys, Span::default())
        .unwrap()
    else {
        panic!("expected packed complex list from sort_by_keys");
    };
    assert_eq!(
        sorted.borrow().to_values(),
        vec![
            Value::Complex(3.0, -4.0),
            Value::Complex(-5.0, 6.0),
            Value::Complex(1.0, 2.0),
        ]
    );

    // Direct Sort keeps refusing complex lists (no ordering).
    let sort_call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sort),
        args: vec![MirOperand::Value(MirValueId(3))],
        return_ty: MirType::semantic(list),
    };
    assert!(
        runner
            .eval_runtime_call(&sort_call, Span::default())
            .is_err()
    );

    // Sum on complex list sums components at target precision.
    let sum_call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
        args: vec![MirOperand::Value(MirValueId(3))],
        return_ty: MirType::semantic(element),
    };
    assert_eq!(
        runner
            .eval_runtime_call(&sum_call, Span::default())
            .unwrap(),
        Value::Complex(-1.0, 4.0)
    );

    // RemoveFirst and RemoveLast mutate packed storage in place.
    let rem_first = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::RemoveFirst),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(element),
    };
    let rem_last = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::RemoveLast),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(element),
    };
    assert_eq!(
        runner
            .eval_runtime_call(&rem_first, Span::default())
            .unwrap(),
        Value::Complex(3.0, -4.0)
    );
    assert_eq!(
        runner
            .eval_runtime_call(&rem_last, Span::default())
            .unwrap(),
        Value::Complex(1.0, 2.0)
    );
    assert_eq!(
        runner
            .eval_runtime_call(&rem_last, Span::default())
            .unwrap(),
        Value::Nil
    );

    // lista<cf32> <-> tensor<cf32, [2]> roundtrip preserves packed storage both ways.
    let packed_two = Value::ComplexList(Rc::new(RefCell::new(
        crate::dense::ComplexListCell::from_values(
            radix_types::FloatFormat::F32,
            vec![Value::Complex(1.0, 2.0), Value::Complex(-3.0, 4.0)],
        )
        .unwrap(),
    )));
    let tensor_val = runner
        .convert_to_eager_sequence(
            packed_two.clone(),
            list,
            tensor2,
            &[],
            None,
            Span::default(),
        )
        .unwrap();
    let Value::Tensor(tensor_cell) = &tensor_val else {
        panic!("expected tensor");
    };
    assert_eq!(
        tensor_cell.borrow().data.as_le_bytes(0..2).unwrap(),
        vec![
            0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0xc0, 0, 0, 0x80, 0x40
        ]
    );
    let back_list = runner
        .convert_to_array(tensor_val, tensor2, element, None, &[], Span::default())
        .unwrap();
    let Value::ComplexList(back_cell) = back_list else {
        panic!("expected packed complex list from tensor -> list conversion");
    };
    assert_eq!(
        back_cell.borrow().to_values(),
        vec![Value::Complex(1.0, 2.0), Value::Complex(-3.0, 4.0)]
    );

    // lista<cf32> -> lista<cf64> converts elements and packs as F64.
    let widened = runner
        .convert_to_array(
            packed_two.clone(),
            list,
            element64,
            None,
            &[],
            Span::default(),
        )
        .unwrap();
    let Value::ComplexList(widened_cell) = widened else {
        panic!("expected packed complex<f64> list");
    };
    assert_eq!(
        widened_cell.borrow().format(),
        Some(radix_types::FloatFormat::F64)
    );
    assert_eq!(
        widened_cell.borrow().to_values(),
        vec![Value::Complex(1.0, 2.0), Value::Complex(-3.0, 4.0)]
    );

    // Bounded and ranged list conversions keep packed storage.
    let bounded = runner
        .convert_to_bounded_array(
            packed_two.clone(),
            list,
            element,
            capacity2,
            None,
            &[],
            Span::default(),
        )
        .unwrap();
    assert!(matches!(bounded, Value::ComplexList(_)));
    let ranged = runner
        .convert_to_ranged_array(
            packed_two.clone(),
            list,
            element,
            1,
            Some(2),
            None,
            &[],
            Span::default(),
        )
        .unwrap();
    assert!(matches!(ranged, Value::ComplexList(_)));

    // Cursor conversion keeps packed storage; queue/stack conversion copies values; set rejects unhashable complex.
    let cursor_copy = runner
        .convert_to_eager_sequence(packed_two.clone(), list, cursor, &[], None, Span::default())
        .unwrap();
    assert!(matches!(cursor_copy, Value::ComplexList(_)));
    let queued = runner
        .convert_to_queue_stack(packed_two.clone(), list, element, &[], Span::default())
        .unwrap();
    assert!(matches!(
        queued,
        Value::Array(cell) if *cell.borrow() == vec![Value::Complex(1.0, 2.0), Value::Complex(-3.0, 4.0)]
    ));
    assert!(
        runner
            .convert_to_set(packed_two.clone(), Span::default())
            .is_err()
    );

    // Boxed-collection regression checks: boxed integer lists convert to sets, and boxed complex
    // lists copy to cursors and queues.
    let boxed_ints = Value::Array(Rc::new(RefCell::new(vec![Value::Int(7)])));
    assert!(matches!(
        runner.convert_to_set(boxed_ints, Span::default()).unwrap(),
        Value::Set(_)
    ));
    let boxed_complex = Value::Array(Rc::new(RefCell::new(vec![Value::Complex(1.0, 2.0)])));
    let boxed_cursor = runner
        .convert_to_eager_sequence(
            boxed_complex.clone(),
            list,
            cursor,
            &[],
            None,
            Span::default(),
        )
        .unwrap();
    assert!(matches!(
        boxed_cursor,
        Value::ComplexList(cell) if cell.borrow().to_values() == vec![Value::Complex(1.0, 2.0)]
    ));
    let boxed_queued = runner
        .convert_to_queue_stack(boxed_complex, list, element, &[], Span::default())
        .unwrap();
    assert!(matches!(
        boxed_queued,
        Value::Array(cell) if *cell.borrow() == vec![Value::Complex(1.0, 2.0)]
    ));

    // Non-empty complex list in JSON rejects cleanly (same as boxed Value::Complex).
    let mut object = FxHashMap::default();
    object.insert(crate::value::MapKey::Str("items".into()), packed_two);
    assert!(
        runner
            .convert_to_json(
                Value::Map(Rc::new(RefCell::new(object))),
                None,
                Span::default(),
            )
            .is_err()
    );
    let _ = list64;
}

#[test]
fn complex_list_nested_conversion_and_dynamic_extraction_pack_results() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64);
    let c32 = types.complex(f32_ty);
    let c64 = types.complex(f64_ty);
    let list32 = types.array(c32);
    let list64 = types.array(c64);
    let outer32 = types.array(list32);
    let dynamic = types.primitive(Primitive::Value);
    let dynamic_list = types.array(dynamic);
    let extent1 = types.intern_index(IndexExpr::Literal(1));
    let tensor1 = types.tensor_with_shape(c32, extent1);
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

    // Nested list<list<cf32>> -> list<list<cf64>> succeeds and keeps inner list packed.
    let nested = runner
        .convert_to_array(
            Value::Array(Rc::new(RefCell::new(vec![packed.clone()]))),
            outer32,
            list64,
            None,
            &[],
            Span::default(),
        )
        .unwrap();
    let Value::Array(outer_cell) = nested else {
        panic!("expected outer array");
    };
    assert!(matches!(
        &outer_cell.borrow()[0],
        Value::ComplexList(inner) if inner.borrow().format() == Some(radix_types::FloatFormat::F64)
    ));

    // Dynamic extraction produces packed ComplexList for list<cf32> and packed Tensor for tensor<cf32, [1]>.
    let extracted_list = runner
        .extract_dynamic_value_for_type(
            packed.clone(),
            list32,
            &[],
            Span::default(),
            crate::conversio::MissingFieldPolicy::Valor,
        )
        .unwrap();
    assert!(matches!(extracted_list, Value::ComplexList(_)));

    let extracted_tensor = runner
        .extract_dynamic_value_for_type(
            packed,
            tensor1,
            &[],
            Span::default(),
            crate::conversio::MissingFieldPolicy::Valor,
        )
        .unwrap();
    assert!(matches!(
        extracted_tensor,
        Value::Tensor(cell) if cell.borrow().data.complex_layout().is_some()
    ));

    let empty_extracted = runner
        .extract_dynamic_value_for_type(
            Value::Array(Rc::new(RefCell::new(vec![]))),
            list32,
            &[],
            Span::default(),
            crate::conversio::MissingFieldPolicy::Valor,
        )
        .unwrap();
    assert!(matches!(empty_extracted, Value::ComplexList(cell) if cell.borrow().is_empty()));

    // Ordinary invalid dynamic values retain the conversion-failure boundary.
    let error = runner
        .convert_to_array(
            Value::Array(Rc::new(RefCell::new(vec![Value::Bool(true)]))),
            dynamic_list,
            list32,
            None,
            &[],
            Span::default(),
        )
        .unwrap_err();
    assert_ne!(error.code, "runner_internal");
}
