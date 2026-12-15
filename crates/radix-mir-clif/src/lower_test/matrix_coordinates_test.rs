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
    extern "C" fn matrix_new(_: *const c_void, _: i64, _: i64, _: i32) -> i64 {
        static mut CELLS: [i64; 16] = [0; 16];
        static mut HEADER: radix_runtime_contract::clif_shapes::FaberClifMatrixHeader =
            radix_runtime_contract::clif_shapes::FaberClifMatrixHeader {
                element_tag: 0,
                rows: 0,
                columns: 0,
                _pad: 0,
                cells: std::ptr::addr_of_mut!(CELLS).cast(),
                len: 0,
                capacity: 16,
            };
        ALLOCATIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::ptr::addr_of_mut!(HEADER) as i64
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
        (crate::abi::MATRIX_NEW.name, matrix_new as *const u8),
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

/// The v1 device-call marshalling is frozen: one fresh argument list, one `LIST_PUSH` per
/// declared cell, the launch with the function id and mutable mask, then `LIST_GET` per
/// mutable write-back in declaration order before the return cell. No matrix carrier, copy or
/// capacity symbol may appear on that path, on either the plain or the failable call.
#[test]
fn device_call_v1_marshalling_and_write_back_codegen_is_unchanged() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let real = ty(&types, Primitive::Float);
    let flag = ty(&types, Primitive::Bool);
    let text = ty(&types, Primitive::String);
    let unit = ty(&types, Primitive::Void);
    let axis = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(number.semantic_id(), shape)));
    let vector = MirType::semantic(types.intern(Type::Vector(number.semantic_id(), axis)));
    let mut route = crate::capability::DeviceRoute::default();
    route.dispatch_targets.insert(MirFunctionId(0));

    let admitted = [
        (number, MirParamMode::Owned),
        (real, MirParamMode::MutRef),
        (flag, MirParamMode::MutRef),
    ];
    for fallible in [false, true] {
        let mut program = device_call_program(&types, number, number);
        program.functions[0].params = admitted
            .iter()
            .enumerate()
            .map(|(index, (ty, mode))| MirParam {
                local: MirLocalId(index as u32),
                name: None,
                ty: *ty,
                mode: *mode,
                span: sample_span(),
            })
            .collect();
        program.functions[0].error_ty = fallible.then_some(text);
        let entry = &mut program.functions[1];
        entry.locals = admitted
            .iter()
            .chain(std::iter::once(&(number, MirParamMode::Owned)))
            .enumerate()
            .map(|(index, (ty, _))| local(index as u32, *ty))
            .collect();
        let args = (0..admitted.len())
            .map(|index| MirOperand::Place(MirPlace::local(MirLocalId(index as u32))))
            .collect();
        if fallible {
            entry.blocks[0].statements.clear();
            entry.blocks[0].terminator.kind = MirTerminatorKind::TryCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                callee: MirCallee::Function(MirFunctionId(0)),
                args,
                ok_block: MirBlockId(1),
                error_place: MirPlace::local(MirLocalId(4)),
                error_block: MirBlockId(2),
            };
            entry.locals.push(local(4, text));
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
                destination: Some(MirPlace::local(MirLocalId(3))),
                callee: MirCallee::Function(MirFunctionId(0)),
                args,
            };
        }
        let object = lower_device_call(&program, &types, &route)
            .expect("scalar and mutable scalar arguments keep the v1 device ABI");
        let bytes = &object;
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
        for symbol in [
            present,
            crate::abi::LIST_NEW.name,
            crate::abi::LIST_PUSH.name,
            crate::abi::LIST_GET.name,
        ] {
            assert!(
                names(bytes, symbol),
                "{symbol} belongs to the v1 {present} path"
            );
        }
        for symbol in [
            absent,
            crate::abi::MATRIX_NEW.name,
            crate::abi::MATRIX_EQ.name,
            crate::abi::MATRIX_COMPARE.name,
            crate::abi::DUPLICATE.name,
            crate::abi::LIST_EXTEND.name,
            crate::abi::LIST_WITH_CAPACITY.name,
        ] {
            assert!(
                !names(bytes, symbol),
                "{symbol} must not enter the v1 {present} path"
            );
        }
    }

    // A host matrix is refused in either parameter mode on both calls, before any list is built.
    for (argument, mode, shape) in [
        (
            matrix,
            MirParamMode::Owned,
            "device call argument representation",
        ),
        (
            matrix,
            MirParamMode::MutRef,
            "device call argument representation",
        ),
        (
            vector,
            MirParamMode::MutRef,
            "device call mutable vector argument",
        ),
    ] {
        let mut program = device_call_program(&types, unit, unit);
        program.functions[0].params = vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: argument,
            mode,
            span: sample_span(),
        }];
        program.functions[0].error_ty = (mode != MirParamMode::Owned).then_some(text);
        let entry = &mut program.functions[1];
        entry.locals = vec![local(0, argument), local(1, text)];
        let arg = MirOperand::Place(MirPlace::local(MirLocalId(0)));
        if mode == MirParamMode::Owned {
            entry.blocks[0].statements[0].kind = MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(0)),
                args: vec![arg],
            };
        } else {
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
        }
        let error = lower_device_call(&program, &types, &route)
            .expect_err("a host matrix or mutable vector must not enter the v1 device ABI");
        assert_eq!(error.shape, shape, "{argument:?} {mode:?}");
    }
}

/// Every literal shape in `0..=255` on both axes is admitted — rectangular, either axis zero,
/// and more than sixteen cells — while a shape that is not two literal axes keeps the named
/// `matrix_non_literal_shape` refusal instead of being folded or truncated.
#[test]
fn matrix_shape_admits_every_literal_axis_and_refuses_non_literal_shapes() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let unit = ty(&types, Primitive::Void);
    let literal = |types: &mut TypeTable, value: u64| types.intern_index(IndexExpr::Literal(value));
    let shape_of = |types: &mut TypeTable, rows, columns| {
        types.intern_index(IndexExpr::Tuple(vec![rows, columns]))
    };
    let matrix_of = |types: &mut TypeTable, shape| {
        MirType::semantic(types.intern(Type::Matrix(number.semantic_id(), shape)))
    };
    let one = literal(&mut types, 1);
    let sum = types.intern_index(IndexExpr::Add { lhs: one, rhs: one });
    let two = literal(&mut types, 2);
    let arithmetic_shape = shape_of(&mut types, sum, two);
    let beyond = literal(&mut types, 256);
    let beyond_shape = shape_of(&mut types, beyond, two);
    let triple_shape = types.intern_index(IndexExpr::Tuple(vec![two, two, two]));
    let refused = [
        (
            "known arithmetic axis",
            matrix_of(&mut types, arithmetic_shape),
        ),
        ("axis beyond u8", matrix_of(&mut types, beyond_shape)),
        ("single axis", matrix_of(&mut types, two)),
        ("three axes", matrix_of(&mut types, triple_shape)),
    ];
    for (label, matrix) in refused {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, matrix)],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: unit,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let verdict = crate::capability::classify_with_types(&program, &types);
        let gap = verdict
            .first_gap()
            .unwrap_or_else(|| panic!("{label} must be refused"));
        assert_eq!(
            gap.slug(),
            "clif_matrix_non_literal_shape_not_yet",
            "{label}"
        );
    }

    for (rows, columns) in [(0u64, 3u64), (3, 0), (0, 0), (1, 255), (255, 1), (5, 4)] {
        let row_axis = literal(&mut types, rows);
        let column_axis = literal(&mut types, columns);
        let shape = shape_of(&mut types, row_axis, column_axis);
        let matrix = matrix_of(&mut types, shape);
        let count = usize::try_from(rows * columns).expect("cell count fits");
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, matrix)],
            temps: Vec::new(),
            statements: vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Matrix,
                        ty: matrix,
                        fields: MirAggregateFields::Ordered(
                            (0..count)
                                .map(|_| {
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(1),
                                    ))
                                })
                                .collect(),
                        ),
                    },
                },
                span: sample_span(),
            }],
            terminator: MirTerminatorKind::Return(None),
            return_ty: unit,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let verdict = crate::capability::classify_with_types(&program, &types);
        assert!(verdict.is_capable(), "{rows}x{columns}: {verdict:?}");
        emit_program(
            &program,
            &types,
            &Interner::new(),
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .unwrap_or_else(|error| panic!("{rows}x{columns} literal matrix lowers: {error:?}"));
    }
}
