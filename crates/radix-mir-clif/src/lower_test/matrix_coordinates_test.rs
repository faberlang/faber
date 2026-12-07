//! Matrix dynamic coordinates must be lists before any list runtime helper is used.

use super::*;

#[test]
fn matrix_coordinates_reject_scalar_carriers_for_reads_and_writes() {
    for op in [MirCollectionOp::TensorGet, MirCollectionOp::TensorSet] {
        let (mut program, types) = matrix_access_fixture(1, 1);
        let number = ty(&types, Primitive::Int);
        let mut arguments = vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(0)),
        ];
        if op == MirCollectionOp::TensorSet {
            arguments.push(MirOperand::Constant(MirConstant::Int(7)));
        }
        let destination =
            (op == MirCollectionOp::TensorGet).then(|| MirPlace::local(MirLocalId(1)));
        program.functions[0].blocks[0].statements.push(runtime_call(
            MirIntrinsic::Collection(op),
            arguments,
            destination,
            number,
        ));
        let error = emit_program(
            &program,
            &types,
            &Interner::new(),
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect_err("scalar coordinate must not reach a list helper");
        assert!(format!("{error:?}").contains("matrix coordinate list representation"));
    }
}

#[test]
fn matrix_coordinates_accept_list_carriers_for_reads_and_writes() {
    let (mut program, mut types) = matrix_access_fixture(1, 1);
    let number = ty(&types, Primitive::Int);
    let index = MirType::semantic(types.array(number.semantic_id()));
    program.functions[0].locals.push(local(2, index));
    let place = |id| MirPlace::local(MirLocalId(id));
    let operand = |id| MirOperand::Place(place(id));
    let statements = &mut program.functions[0].blocks[0].statements;
    statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: place(2),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: index,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                ]),
            },
        },
        span: sample_span(),
    });
    statements.push(runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        vec![operand(0), operand(2)],
        Some(place(1)),
        number,
    ));
    statements.push(runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![operand(0), operand(2), operand(1)],
        None,
        ty(&types, Primitive::Void),
    ));
    emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("coordinate lists remain supported");
}

#[test]
fn matrix_conversion_copies_register_cells_individually() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let axis = types.intern_index(IndexExpr::Literal(2));
    let vector = types.intern(Type::Vector(number, axis));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
    let inner_matrix = types.intern(Type::Matrix(number, shape));
    for element in [vector, inner_matrix] {
        let matrix = MirType::semantic(types.intern(Type::Matrix(element, shape)));
        let flat = types.array(element);
        let nested = types.array(flat);
        for source in [flat, nested] {
            let source = MirType::semantic(source);
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, source), local(1, matrix)],
                temps: Vec::new(),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: source,
                                fields: MirAggregateFields::Ordered(Vec::new()),
                            },
                        },
                        span: sample_span(),
                    },
                    runtime_call(
                        MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: source,
                            target_ty: matrix,
                            params: Vec::new(),
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: Vec::new(),
                        }),
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        Some(MirPlace::local(MirLocalId(1))),
                        matrix,
                    ),
                ],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            let object = emit_program(
                &program,
                &types,
                &Interner::new(),
                Some(MirFunctionId(0)),
                ["true", "false", "none", "tuple"].map(str::to_owned),
                &StructMeta::default(),
            )
            .expect("matrix conversion lowers");
            assert!(names(&object.bytes, crate::abi::DUPLICATE.name));
            assert!(!names(&object.bytes, crate::abi::LIST_EXTEND.name));
        }
    }
}

#[test]
fn matrix_conversion_validates_all_rows_before_allocating() {
    use std::ffi::c_void;
    use std::sync::Mutex;
    static LENGTHS: Mutex<Vec<i64>> = Mutex::new(Vec::new());
    static ALLOCATIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! { static FRAME: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) }; }
    extern "C" fn frame_enter(_: *const c_void, count: i64) -> *mut i64 {
        FRAME.with(|frame| {
            let mut f = frame.borrow_mut();
            f.resize(count as usize, 0);
            f.as_mut_ptr()
        })
    }
    extern "C" fn frame_leave(_: *const c_void, _: *mut i64) {}
    extern "C" fn boundary(_: *const c_void) {}
    extern "C" fn tokens(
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
    extern "C" fn new(_: *const c_void) -> i64 {
        ALLOCATIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        1
    }
    extern "C" fn len(_: *const c_void, _: i64) -> i64 {
        LENGTHS.lock().unwrap().remove(0)
    }
    extern "C" fn get(_: *const c_void, _: i64, _: i64) -> i64 {
        1
    }
    extern "C" fn extend(_: *const c_void, _: i64, _: i64) {}
    let runtime = [
        (crate::abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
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
        (crate::abi::LIST_NEW.name, new as *const u8),
        (crate::abi::LIST_LEN.name, len as *const u8),
        (crate::abi::LIST_GET.name, get as *const u8),
        (crate::abi::LIST_EXTEND.name, extend as *const u8),
    ];
    for nested in [false, true] {
        let mut types = TypeTable::new();
        let number = types.primitive(Primitive::Int);
        let row = types.array(number);
        let source = MirType::semantic(if nested { types.array(row) } else { row });
        let axis = types.intern_index(IndexExpr::Literal(2));
        let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
        let matrix = MirType::semantic(types.intern(Type::Matrix(number, shape)));
        let place = |id| MirPlace::local(MirLocalId(id));
        let program = single_function(FunctionShape {
            params: vec![],
            locals: vec![local(0, source), local(1, matrix), local(2, matrix)],
            temps: vec![],
            statements: vec![runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: source,
                    target_ty: matrix,
                    params: vec![],
                    recovery: Some(MirOperand::Place(place(1))),
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                vec![MirOperand::Place(place(0))],
                Some(place(2)),
                matrix,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &Interner::new(),
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit =
            crate::lower::lower_program_jit(&input, &runtime).expect("matrix conversion lowers");
        let cases = if nested {
            vec![(vec![1], 0), (vec![2, 2, 1], 0), (vec![2, 2, 2], 1)]
        } else {
            vec![(vec![3], 0), (vec![4], 1)]
        };
        for (lengths, expected) in cases {
            *LENGTHS.lock().unwrap() = lengths;
            ALLOCATIONS.store(0, std::sync::atomic::Ordering::SeqCst);
            // SAFETY: all generated calls use the probes above; the probes do not dereference handles.
            assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
            assert_eq!(
                ALLOCATIONS.load(std::sync::atomic::Ordering::SeqCst),
                expected
            );
            assert!(LENGTHS.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn matrix_length_lowering_does_not_use_list_length() {
    for (rows, columns) in [(2, 3), (0, 255), (255, 0), (5, 4)] {
        let (mut program, types) = matrix_access_fixture(rows, columns);
        program.functions[0].blocks[0].statements.truncate(1);
        program.functions[0].blocks[0].statements.push(runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            ty(&types, Primitive::Int),
        ));
        let object = emit_program(
            &program,
            &types,
            &Interner::new(),
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("matrix length lowers");
        assert!(!names(&object.bytes, crate::abi::LIST_LEN.name));
    }
}

#[test]
fn matrix_length_on_borrowed_matrix_uses_literal_shape() {
    for mutability in [
        radix_types::SemanticMutability::Immutable,
        radix_types::SemanticMutability::Mutable,
    ] {
        let (mut program, mut types) = matrix_access_fixture(2, 3);
        let matrix = program.functions[0].locals[0].ty;
        let reference = types.reference(mutability, matrix.semantic_id());
        program.functions[0].locals[0].ty = MirType::semantic(reference);
        program.functions[0].blocks[0].statements = vec![runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            ty(&types, Primitive::Int),
        )];
        let object = emit_program(
            &program,
            &types,
            &Interner::new(),
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("borrowed matrix length lowers");
        assert!(!names(&object.bytes, crate::abi::LIST_LEN.name));
    }
}

#[test]
fn device_call_and_try_call_keep_v1_abi_and_reject_matrix_arguments() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let text = ty(&types, Primitive::String);
    let unit = ty(&types, Primitive::Void);
    let axis = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(number.semantic_id(), shape)));
    let mut route = crate::capability::DeviceRoute::default();
    route.dispatch_targets.insert(MirFunctionId(0));
    for (fallible, argument) in [
        (false, number),
        (true, number),
        (false, matrix),
        (true, matrix),
    ] {
        let mut program = device_call_program(&types, unit, unit);
        program.functions[0].params = vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: argument,
            mode: MirParamMode::Owned,
            span: sample_span(),
        }];
        program.functions[0].locals = vec![local(0, argument)];
        program.functions[0].error_ty = fallible.then_some(text);
        let entry = &mut program.functions[1];
        entry.locals = vec![local(0, argument), local(1, text)];
        let arg = MirOperand::Place(MirPlace::local(MirLocalId(0)));
        if fallible {
            entry.blocks[0].statements.clear();
            entry.blocks[0].terminator.kind = MirTerminatorKind::TryCall {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(0)),
                args: vec![arg],
                ok_block: MirBlockId(1),
                error_place: MirPlace::local(MirLocalId(1)),
                error_block: MirBlockId(2),
            };
            for id in [1, 2] {
                entry.blocks.push(MirBlock {
                    id: MirBlockId(id),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: sample_span(),
                    },
                    span: sample_span(),
                });
            }
        } else {
            entry.blocks[0].statements[0].kind = MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(0)),
                args: vec![arg],
            };
        }
        let result = lower_device_call(&program, &types, &route);
        if argument == matrix {
            let error = result.expect_err("host matrices must not enter either device ABI");
            assert_eq!(error.shape, "device call argument representation");
        } else {
            let object = result.expect("scalar argument is accepted by the device ABI");
            let (present, absent) = if fallible {
                (
                    crate::abi::device::DEVICE_TRY_CALL.name,
                    crate::abi::device::DEVICE_CALL.name,
                )
            } else {
                (
                    crate::abi::device::DEVICE_CALL.name,
                    crate::abi::device::DEVICE_TRY_CALL.name,
                )
            };
            assert!(names(&object, present));
            assert!(!names(&object, absent));
        }
    }
}
