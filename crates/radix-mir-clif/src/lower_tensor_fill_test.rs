use super::*;

/// Exercise JIT call selection and copy flags independently of the device bridge.
#[test]
fn tensor_fill_row_broadcast_jit_dispatches_row_and_scalar_calls() {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicI64, Ordering};

    static CALLS: Mutex<Vec<(i64, i64, i32)>> = Mutex::new(Vec::new());
    static NEXT: AtomicI64 = AtomicI64::new(17);
    thread_local! { static FRAME: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) }; }
    unsafe extern "C" fn frame_enter(_: *const c_void, count: i64) -> *mut i64 {
        FRAME.with(|frame| {
            let mut frame = frame.borrow_mut();
            frame.resize(count as usize, 0);
            frame.as_mut_ptr()
        })
    }
    unsafe extern "C" fn frame_leave(_: *const c_void, _: *mut i64) {}
    unsafe extern "C" fn boundary(_: *const c_void) {}
    unsafe extern "C" fn empty(_: *const c_void) -> i64 {
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
    unsafe extern "C" fn row(_: *const c_void, receiver: i64, fill: i64, copy: i32) -> i64 {
        CALLS.lock().unwrap().push((receiver, fill, copy));
        receiver
    }
    unsafe extern "C" fn scalar(
        _: *const c_void,
        receiver: i64,
        tag: i32,
        bits: i64,
        copy: i32,
    ) -> i64 {
        CALLS.lock().unwrap().push((i64::from(tag), bits, copy));
        receiver
    }
    unsafe extern "C" fn set_tokens(
        _: *const c_void,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
    ) {
    }
    unsafe extern "C" fn trap(_: *const c_void, _: *const u8, _: i64) {}

    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Fractus);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, extent)));
    let vacuum = ty(&types, Primitive::Vacuum);
    let place = |id| MirPlace::local(MirLocalId(id));
    let construct = |id| MirStatement {
        kind: MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Tensor,
                ty: tensor,
                fields: MirAggregateFields::Ordered(vec![]),
            },
        },
        span: sample_span(),
    };
    let fill = |operand, destination| {
        runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![MirOperand::Place(place(0)), operand],
            destination,
            tensor,
        )
    };
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![
            local(0, tensor),
            local(1, tensor),
            local(2, tensor),
            local(3, MirType::semantic(float)),
        ],
        temps: vec![],
        statements: vec![
            construct(0),
            construct(1),
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: place(3),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(7.5))),
                        ty: MirType::semantic(float),
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            fill(MirOperand::Place(place(1)), Some(place(2))),
            fill(MirOperand::Place(place(1)), None),
            fill(MirOperand::Place(place(3)), Some(place(2))),
            fill(MirOperand::Place(place(3)), None),
            fill(
                MirOperand::Constant(MirConstant::Float(3.25)),
                Some(place(2)),
            ),
            fill(MirOperand::Constant(MirConstant::Int(4)), None),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let runtime = [
        (crate::abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap as *const u8),
        (
            crate::abi::device::FRAME_ENTER.name,
            frame_enter as *const u8,
        ),
        (
            crate::abi::device::FRAME_LEAVE.name,
            frame_leave as *const u8,
        ),
        (
            crate::abi::device::DEVICE_FINISH.name,
            boundary as *const u8,
        ),
        (crate::abi::device::TENSOR_EMPTY.name, empty as *const u8),
        (crate::abi::device::TENSOR_FILL_ROW.name, row as *const u8),
        (crate::abi::device::TENSOR_FILL.name, scalar as *const u8),
    ];
    CALLS.lock().unwrap().clear();
    NEXT.store(17, Ordering::Relaxed);
    let jit = crate::lower::lower_program_jit(&input, &runtime).expect("fill MIR lowers");
    // SAFETY: the stubs have the runtime ABI and only record arguments.
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    let calls = CALLS.lock().unwrap();
    assert_eq!(&calls[..2], &[(17, 18, 1), (17, 18, 0)]);
    assert_eq!(
        (calls[2].0, calls[3].0),
        (crate::abi::TAG_FLOAT, crate::abi::TAG_FLOAT)
    );
    assert_eq!(calls[2].1, 7.5_f64.to_bits() as i64);
    assert_eq!(calls[3].1, 7.5_f64.to_bits() as i64);
    assert_eq!((calls[2].2, calls[3].2), (1, 0));
    assert_eq!(
        calls[4],
        (crate::abi::TAG_FLOAT, 3.25_f64.to_bits() as i64, 1)
    );
    assert_eq!(
        calls[5],
        (crate::abi::TAG_FLOAT, 4.0_f64.to_bits() as i64, 0)
    );
}

#[test]
fn tensor_fill_row_broadcast_rejects_mismatched_element_types() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Fractus);
    let integer = types.primitive(Primitive::Numerus);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let receiver = MirType::semantic(types.intern(Type::Tensor(float, extent)));
    let fill = MirType::semantic(types.intern(Type::Tensor(integer, extent)));
    let vacuum = ty(&types, Primitive::Vacuum);
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, receiver), local(1, fill), local(2, receiver)],
        temps: vec![],
        statements: vec![runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            Some(MirPlace::local(MirLocalId(2))),
            receiver,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let error = lower_program(&input).expect_err("different tensor cell types must decline");
    assert_eq!(error.shape, "tensor fill broadcast element");
}

/// A literal fill operand carries no storage-slot type, so it takes the scalar cell
/// path typed by the receiver's element: a matching float constant lowers to the
/// scalar fill symbol, a constant of a foreign element kind declines before the
/// bridge, and a vector-typed fill operand keeps its named refusal.
#[test]
fn tensor_fill_row_broadcast_scalar_constants_keep_element_guards() {
    fn fill_program(
        types: &mut TypeTable,
        fill: MirOperand,
        fill_slot: Option<MirType>,
    ) -> MirProgram {
        let float = types.primitive(Primitive::Fractus);
        let extent = types.intern_index(IndexExpr::Literal(2));
        let tensor = MirType::semantic(types.intern(Type::Tensor(float, extent)));
        let vacuum = ty(types, Primitive::Vacuum);
        let mut locals = vec![local(0, tensor.clone())];
        if let Some(slot) = fill_slot {
            locals.push(local(1, slot));
        }
        single_function(FunctionShape {
            params: vec![],
            locals,
            temps: vec![],
            statements: vec![runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorFill),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0))), fill],
                None,
                tensor,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    }
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let mut types = TypeTable::new();
    let program = fill_program(
        &mut types,
        MirOperand::Constant(MirConstant::Float(7.5)),
        None,
    );
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let object = lower_program(&input).expect("float constant fill lowers");
    assert!(names(&object, crate::abi::device::TENSOR_FILL.name));

    let mut types = TypeTable::new();
    let program = fill_program(
        &mut types,
        MirOperand::Constant(MirConstant::Bool(true)),
        None,
    );
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let error = lower_program(&input).expect_err("foreign-kind constant fill must decline");
    assert_eq!(error.slug, None);

    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Fractus);
    let width = types.intern_index(IndexExpr::Literal(2));
    let vector = MirType::semantic(types.intern(Type::Vector(float, width)));
    let program = fill_program(
        &mut types,
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
        Some(vector),
    );
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let error = lower_program(&input).expect_err("vector fill operand keeps its refusal");
    assert_eq!(error.slug, Some("clif_tensor_fill_vector_element_not_yet"));
}
