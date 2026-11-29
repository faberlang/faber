//! The bridge's packed element kinds: construction builds the runner's packed word backing,
//! cell reads and writes cross the same symbols generated code calls, and the widened
//! carriers agree with the interpreter's own packed codec.

use super::*;

/// One packed-kind cell exercise over the bridge symbols: construction, boundary widths,
/// signed sign-extension, zero extents, and the K-bit write refusal.
#[test]
fn packed_tensor_cells_build_packed_storage_and_agree_with_the_packed_codec() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("packed-tensor-cell-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        // SAFETY: fresh arena-owned lists and tensors belong to this run's registry.
        unsafe {
            // Sparse codes stay untouched: a packed code never collides with one, and the
            // decode refuses the encoding gap (width 0) and every sparse code.
            for sparse in 0..=device::TENSOR_KIND_F16 {
                assert_eq!(device::packed_kind_of(sparse), None);
            }
            assert_eq!(device::packed_kind_of(device::PACKED_KIND_BASE), None);
            assert_eq!(device::packed_kind_of(device::PACKED_KIND_BASE + 1), None);
            assert_eq!(device::packed_kind_code(1, true), None);
            assert_eq!(device::packed_kind_code(0, false), None);
            assert_eq!(device::packed_kind_code(64, false), None);
            for (bits, signed) in [
                (1_u8, false),
                (2, true),
                (12, true),
                (63, false),
                (63, true),
            ] {
                let code = device::packed_kind_code(bits, signed).expect("admitted width");
                assert!(code > device::TENSOR_KIND_F16, "above every sparse code");
                assert_eq!(device::packed_kind_of(code), Some((bits, signed)));
            }

            let shape = |dims: &[i64]| {
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for dim in dims {
                    push_cell(arena, list, abi::TAG_INT as i32, *dim);
                }
                list
            };
            let index = |coords: &[i64]| {
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for coordinate in coords {
                    push_cell(arena, list, abi::TAG_INT as i32, *coordinate);
                }
                list
            };
            let create = |dims: &[i64], kind: i64| {
                tensor_create(arena, abi::TAG_INT as i32, 0, shape(dims), kind)
            };
            let u4 = device::packed_kind_code(4, false).expect("u4");
            let i12 = device::packed_kind_code(12, true).expect("i12");

            // Boundary widths at the signed and unsigned extremes: the carriers the bridge
            // reads back equal the interpreter codec's widened values for the same cells.
            let u63 = device::packed_kind_code(63, false).expect("u63");
            let i63 = device::packed_kind_code(63, true).expect("i63");
            let wide = create(&[2], u63);
            let i_wide = create(&[2], i63);
            let top = 9_223_372_036_854_775_807_i64;
            let i63_min = -4_611_686_018_427_387_904_i64;
            tensor_set(arena, wide, index(&[0]), abi::TAG_INT as i32, top);
            tensor_set(arena, i_wide, index(&[0]), abi::TAG_INT as i32, i63_min);
            let codec = |bits: u8, signed: bool, dims: &[i64], writes: &[(usize, i64)]| {
                let u64_dims: Vec<u64> = dims.iter().map(|dim| *dim as u64).collect();
                let storage = DenseStorage::packed_zeros(bits, signed, &u64_dims).expect("packed");
                let mut tensor =
                    TensorValue::try_contiguous_typed(storage, dims.to_vec()).expect("typed");
                for (at, value) in writes {
                    tensor.set_value_at(*at, Value::Int(*value)).expect("store");
                }
                (0..dims.iter().product::<i64>() as usize)
                    .map(|at| tensor.value_at(at))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                [
                    tensor_get(arena, wide, index(&[0])),
                    tensor_get(arena, wide, index(&[1]))
                ],
                [top, 0],
                "u63 boundary cell and unwritten zero, as the codec widens them"
            );
            assert_eq!(
                codec(63, false, &[2], &[(0, top)]),
                [Some(Value::Int(top)), Some(Value::Int(0))],
            );
            assert_eq!(
                [
                    tensor_get(arena, i_wide, index(&[0])),
                    tensor_get(arena, i_wide, index(&[1]))
                ],
                [i63_min, 0],
                "i63 boundary cell and unwritten zero, as the codec sign-extends them"
            );
            assert_eq!(
                codec(63, true, &[2], &[(0, i63_min)]),
                [Some(Value::Int(i63_min)), Some(Value::Int(0))],
            );

            // Signed sign-extension, rank-two coordinate reads and the linear ordinal read.
            let signed = create(&[2, 2], i12);
            tensor_set(arena, signed, index(&[0, 1]), abi::TAG_INT as i32, -2048);
            tensor_set(arena, signed, index(&[1, 1]), abi::TAG_INT as i32, 2047);
            assert_eq!(tensor_get(arena, signed, index(&[0, 1])), -2048);
            assert_eq!(tensor_get(arena, signed, index(&[1, 1])), 2047);
            assert_eq!(
                tensor_get(arena, signed, index(&[0, 0])),
                0,
                "a packed zero construct reads zero before any write"
            );
            assert_eq!(tensor_index(arena, signed, 1), -2048, "row-major ordinal");

            // A rank-one projection without a coordinate list on a rank-one tensor.
            let narrow = create(&[3], u4);
            tensor_set(arena, narrow, index(&[1]), abi::TAG_INT as i32, 15);
            assert_eq!(tensor_get_rank1(arena, narrow, 1), 15);
            assert_eq!(tensor_get_rank1(arena, narrow, 0), 0);

            // A zero extent builds a real handle with zero cells.
            let empty = create(&[0, 8], u4);
            assert_ne!(empty, 0, "a zero-extent packed tensor is a real handle");
            assert_eq!(tensor_length(arena, empty), 0);

            // The K-bit write refusal: the bridge storage refuses an out-of-range carrier
            // and keeps the cell unchanged, exactly as the interpreter's checked store does
            // (the run-level trap is the interpreter's TensorStoreOutOfBounds identity).
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, narrow);
                assert_eq!(tensor.borrow().set_value_at(2, Value::Int(16)), None);
                assert_eq!(tensor.borrow().set_value_at(2, Value::Int(-1)), None);
                assert_eq!(tensor.borrow().value_at(2), Some(Value::Int(0)));
                assert_eq!(tensor.borrow().set_value_at(2, Value::Int(15)), Some(()));
                assert_eq!(tensor.borrow().value_at(2), Some(Value::Int(15)));
            });
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Real-bridge runs of validated packed MIR against the internal interpreter: the same
/// `ValidatedMir` is JIT-emitted with the runtime and bridge symbols (only upstream target
/// admission bypassed, `DeviceRoute::default()`) and interpreted with `run_entry_with_stats`,
/// and each entry's integer assertion result must agree across both engines and the explicit
/// expectation. The test runtime table replaces only `TENSOR_CREATE` with an ABI-identical
/// forward that records and pins the fresh handle before another collection can run, so the
/// JIT-created packed storage and shape can be resolved before the bridge is cleared.
#[cfg(all(feature = "interpreter", test))]
mod packed_tensor_jit_real_bridge {
    use std::cell::RefCell;

    use radix::module::lexer::{Interner, Span};
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
        MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirInterner,
        MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProgram,
        MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
        MirTerminatorKind, MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
    };
    use radix_mir_interpreter::run_entry_with_stats;
    use radix_mir_values::BufferHost;
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    use super::*;

    /// One validated packed entry: the MIR the fixture builds and what every engine must show.
    struct PackedBridgeCase {
        /// Bridge log path for the run, unique per case.
        name: &'static str,
        /// Packed element width in bits and its signedness.
        bits: u8,
        signed: bool,
        /// Tensor extents; packed storage keeps at least one axis.
        dims: Vec<i64>,
        /// Coordinate writes: coordinates and the value stored.
        writes: Vec<(Vec<i64>, i64)>,
        /// Coordinate reads: coordinates and the widened value each must return.
        reads: Vec<(Vec<i64>, i64)>,
        /// Linear ordinal reads: the ordinal and the widened value it must return.
        ordinals: Vec<(i64, i64)>,
        /// Weighted raw reads build the assertion result when set; weighted
        /// read-minus-expectation sums (zero when every read matches) otherwise.
        raw: bool,
        /// The entry's explicit assertion result.
        expected: i64,
    }

    /// An armed real-bridge run: the JIT image to enter, the storage expectation, and the
    /// image's own status after `run_program` returns.
    struct ArmedRun {
        incipit: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
        expected_shape: Vec<i64>,
        expected_values: Vec<Value>,
        jit_status: Option<i32>,
    }

    thread_local! {
        /// Handles the recorded `TENSOR_CREATE` forward produced, in construction order.
        static CREATED_HANDLES: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
        /// The armed run the generic C entry callback serves.
        static ARMED: RefCell<Option<ArmedRun>> = const { RefCell::new(None) };
    }

    /// ABI-identical forward to the bridge's own `tensor_create` that records the returned
    /// handle and pins it in the registry before another collection can run.
    ///
    /// # Safety
    ///
    /// The JIT image calls this with the run's live arena pointer and a live shape list.
    unsafe extern "C" fn recorded_tensor_create(
        arena: *const Arena,
        fill_tag: i32,
        fill_bits: i64,
        shape: *mut List,
        kind: i64,
    ) -> i64 {
        // SAFETY: the image supplies this run's live arena and shape list.
        let handle = unsafe { tensor_create(arena, fill_tag, fill_bits, shape, kind) };
        // SAFETY: the live arena pointer of the call in progress.
        let arena = unsafe { &*arena };
        with_bridge(arena, |state| {
            assert!(state.tensors.pin(handle), "recorded handle pins");
        });
        CREATED_HANDLES.with(|handles| handles.borrow_mut().push(handle));
        handle
    }
    /// Enter the armed JIT image on the runtime's own arena, resolve every recorded handle
    /// against the codec expectation while the bridge is still installed, then clear the
    /// bridge and hand the image's status back to `run_program`.
    ///
    /// # Safety
    ///
    /// Obeys the runtime's C entry ABI and retains no arena pointer.
    unsafe extern "C" fn packed_bridge_entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("packed-tensor-jit-real-bridge"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let (incipit, expected_shape, expected_values) = ARMED.with(|armed| {
            let armed = armed.borrow();
            let armed = armed.as_ref().expect("armed packed bridge run");
            (
                armed.incipit,
                armed.expected_shape.clone(),
                armed.expected_values.clone(),
            )
        });
        // SAFETY: the image and its registered runtime symbols outlive the call, and the
        // pointer is the live root arena run_program supplied.
        let status = unsafe { incipit(pointer) };
        let handles = CREATED_HANDLES.with(|handles| handles.borrow().clone());
        assert_eq!(
            handles.len(),
            1,
            "one recorded packed construction per entry"
        );
        with_bridge(arena, |state| {
            let tensor = lookup_tensor(arena, state, handles[0]);
            let tensor = tensor.borrow();
            assert_eq!(tensor.shape, expected_shape, "JIT-created packed shape");
            let facts = tensor.data.packed_facts().expect("packed word storage");
            assert_eq!(
                facts.inner_cols,
                u64::try_from(expected_shape.last().copied().unwrap_or(0)).expect("inner extent")
            );
            assert_eq!(
                tensor.data.read_packed_values().expect("packed cells"),
                expected_values,
                "JIT-created packed cells equal the interpreter codec",
            );
        });
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        CREATED_HANDLES.with(|handles| handles.borrow_mut().clear());
        ARMED.with(|armed| {
            if let Some(armed) = armed.borrow_mut().as_mut() {
                armed.jit_status = Some(status);
            }
        });
        status
    }

    /// Build the validated single-entry program for `case`: construct the packed tensor,
    /// write the case's cells, read them back by coordinates and linear ordinals, and return
    /// one integer assertion result assembled from the widened carriers.
    fn packed_bridge_program(case: &PackedBridgeCase, types: &mut TypeTable) -> MirProgram {
        let width = if case.signed {
            NumericWidth::SignedBits(case.bits)
        } else {
            NumericWidth::UnsignedBits(case.bits)
        };
        let element = types.sized_numeric(Primitive::Numerus, width);
        let element_ty = radix_mir::MirType::semantic(element);
        let integer = types.primitive(Primitive::Numerus);
        let number = radix_mir::MirType::semantic(integer);
        let vacuum = types.primitive(Primitive::Vacuum);
        let rank = types.intern_index(IndexExpr::Literal(
            u64::try_from(case.dims.len()).expect("rank"),
        ));
        let tensor_ty = radix_mir::MirType::semantic(types.intern(Type::Tensor(element, rank)));
        let list_ty = radix_mir::MirType::semantic(types.array(integer));
        let span = Span::default();
        let mut locals = vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: list_ty,
                mutable: false,
                span,
            },
        ];
        let mut statements: Vec<MirStatement> = Vec::new();
        let mut values = 0_u32;
        let mut next_local = 3_u32;
        // Local allocation, constant list construction, and value assignment as free
        // helpers over the builder state: closures would fight the interleaved borrows.
        fn fresh_local(
            locals: &mut Vec<MirLocal>,
            next: &mut u32,
            ty: radix_mir::MirType,
            span: Span,
        ) -> MirLocalId {
            let id = MirLocalId(*next);
            *next += 1;
            locals.push(MirLocal {
                id,
                name: None,
                ty,
                mutable: false,
                span,
            });
            id
        }
        fn constant_list(
            locals: &mut Vec<MirLocal>,
            statements: &mut Vec<MirStatement>,
            next: &mut u32,
            cells: &[i64],
            list_ty: radix_mir::MirType,
            span: Span,
        ) -> MirLocalId {
            let id = fresh_local(locals, next, list_ty, span);
            statements.push(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(id),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_ty,
                        fields: MirAggregateFields::Ordered(
                            cells
                                .iter()
                                .map(|cell| {
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(*cell),
                                    ))
                                })
                                .collect(),
                        ),
                    },
                },
                span,
            });
            id
        }
        fn assign_value(
            statements: &mut Vec<MirStatement>,
            values: &mut u32,
            destination: MirLocalId,
            kind: MirValueKind,
            ty: radix_mir::MirType,
            span: Span,
        ) {
            let id = MirValueId(*values);
            *values += 1;
            statements.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(destination),
                    value: MirValue { id, kind, ty, span },
                },
                span,
            });
        }

        // Shape list, then the packed construction: a zero fill packs itself exactly as the
        // interpreter's construction does.
        let shape = constant_list(
            &mut locals,
            &mut statements,
            &mut next_local,
            &case.dims,
            list_ty,
            span,
        );
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(0)),
                        MirOperand::Place(MirPlace::local(shape)),
                    ],
                    return_ty: tensor_ty,
                },
            },
            span,
        });
        for (coordinates, value) in &case.writes {
            let index = constant_list(
                &mut locals,
                &mut statements,
                &mut next_local,
                coordinates,
                list_ty,
                span,
            );
            statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(index)),
                            MirOperand::Constant(MirConstant::Int(*value)),
                        ],
                        return_ty: radix_mir::MirType::semantic(vacuum),
                    },
                },
                span,
            });
        }

        // Coordinate reads into element-typed locals, then linear ordinal reads through an
        // index projection: the widened integer carrier is the element's own read value.
        let mut read_locals = Vec::new();
        for (coordinates, _) in &case.reads {
            let index = constant_list(
                &mut locals,
                &mut statements,
                &mut next_local,
                coordinates,
                list_ty,
                span,
            );
            let read = fresh_local(&mut locals, &mut next_local, element_ty, span);
            statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(read)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(index)),
                        ],
                        return_ty: element_ty,
                    },
                },
                span,
            });
            read_locals.push(read);
        }
        for (ordinal, _) in &case.ordinals {
            let read = fresh_local(&mut locals, &mut next_local, element_ty, span);
            assign_value(
                &mut statements,
                &mut values,
                read,
                MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(1)),
                    projections: vec![MirProjection::Index(MirOperand::Constant(
                        MirConstant::Int(*ordinal),
                    ))],
                })),
                element_ty,
                span,
            );
            read_locals.push(read);
        }

        // The assertion result: weighted raw reads, or weighted read-minus-expectation sums
        // whose zero is the pass mark when a widened carrier would not fit a weight product.
        let mut terms = Vec::new();
        let mut expected_reads = case
            .reads
            .iter()
            .map(|(_, expected)| expected)
            .chain(case.ordinals.iter().map(|(_, expected)| expected));
        for (position, (read, expected)) in
            read_locals.into_iter().zip(&mut expected_reads).enumerate()
        {
            let weight = 8_i64
                .checked_pow(u32::try_from(position).expect("term index"))
                .expect("assertion weight");
            let term = fresh_local(&mut locals, &mut next_local, number, span);
            if case.raw {
                assign_value(
                    &mut statements,
                    &mut values,
                    term,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(read)),
                        rhs: MirOperand::Constant(MirConstant::Int(weight)),
                    },
                    number,
                    span,
                );
            } else {
                let difference = fresh_local(&mut locals, &mut next_local, number, span);
                assign_value(
                    &mut statements,
                    &mut values,
                    difference,
                    MirValueKind::Binary {
                        op: MirBinOp::Sub,
                        lhs: MirOperand::Place(MirPlace::local(read)),
                        rhs: MirOperand::Constant(MirConstant::Int(*expected)),
                    },
                    number,
                    span,
                );
                assign_value(
                    &mut statements,
                    &mut values,
                    term,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(difference)),
                        rhs: MirOperand::Constant(MirConstant::Int(weight)),
                    },
                    number,
                    span,
                );
            }
            terms.push(term);
        }
        let result = if terms.is_empty() {
            None
        } else {
            let mut running = terms[0];
            for term in &terms[1..] {
                let sum = fresh_local(&mut locals, &mut next_local, number, span);
                assign_value(
                    &mut statements,
                    &mut values,
                    sum,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(running)),
                        rhs: MirOperand::Place(MirPlace::local(*term)),
                    },
                    number,
                    span,
                );
                running = sum;
            }
            Some(running)
        };
        let terminator = MirTerminator {
            kind: MirTerminatorKind::Return(Some(match result {
                Some(local) => MirOperand::Place(MirPlace::local(local)),
                None => MirOperand::Constant(MirConstant::Int(0)),
            })),
            span,
        };
        MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals,
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements,
                    terminator,
                    span,
                }],
                return_ty: number,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            }],
        }
    }

    /// The interpreter codec's widened cells for a packed shape with the case's writes.
    fn codec_values(case: &PackedBridgeCase) -> Vec<Value> {
        let dims: Vec<u64> = case.dims.iter().map(|dim| *dim as u64).collect();
        let storage = DenseStorage::packed_zeros(case.bits, case.signed, &dims)
            .expect("packed codec storage");
        let tensor =
            TensorValue::try_contiguous_typed(storage, case.dims.clone()).expect("codec tensor");
        let row: usize = usize::try_from(*case.dims.last().expect("rank")).expect("extent");
        for (coordinates, value) in &case.writes {
            let mut ordinal = 0_usize;
            for coordinate in coordinates {
                ordinal = ordinal * row + usize::try_from(*coordinate).expect("coordinate");
            }
            tensor
                .set_value_at(ordinal, Value::Int(*value))
                .expect("codec store");
        }
        let count = case.dims.iter().product::<i64>() as usize;
        (0..count)
            .map(|at| tensor.value_at(at).expect("codec cell"))
            .collect()
    }

    /// Emit, run, and interpret one packed entry; return the JIT status and the interpreter's
    /// own outcome for the same validated MIR.
    fn run_packed_bridge_case(
        case: &PackedBridgeCase,
    ) -> (
        i32,
        Option<Value>,
        Result<(), Vec<radix_mir_interpreter::RunnerError>>,
    ) {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = packed_bridge_program(case, &mut types);
        let mut context = MirValidationContext::new(&types);
        context.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(program, context).expect("valid packed entry MIR");
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .expect("interner context");
        // Duplicate names resolve to the last supplied address (the emit_jit contract), so
        // the wrapper must replace the row inside `bridge_symbols()`: appended after the
        // runtime table, it is the entry the JIT image actually resolves.
        let mut bridge = bridge_symbols();
        let create = bridge
            .iter_mut()
            .find(|(name, _)| *name == device::TENSOR_CREATE.name)
            .expect("bridge tensor create symbol");
        create.1 = recorded_tensor_create as *const u8;
        let mut symbols = faber_rt_clif::runtime_symbols();
        symbols.extend(bridge);
        CREATED_HANDLES.with(|handles| handles.borrow_mut().clear());
        let jit = radix_mir_clif::emit_jit_with_device(
            &validated,
            interner,
            &symbols,
            &radix_mir_clif::capability::DeviceRoute::default(),
        )
        .expect("packed entry JIT emission");
        ARMED.with(|armed| {
            *armed.borrow_mut() = Some(ArmedRun {
                incipit: jit.incipit(),
                expected_shape: case.dims.clone(),
                expected_values: codec_values(case),
                jit_status: None,
            });
        });
        // SAFETY: the C entry obeys the runtime's ABI and retains no arena pointer.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), packed_bridge_entry) };
        let jit_status = ARMED
            .with(|armed| armed.borrow_mut().take())
            .and_then(|armed| armed.jit_status);
        assert_eq!(
            Some(status),
            jit_status,
            "the entry reported the image status"
        );
        let mut host = BufferHost::default();
        let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreted entry");
        (status, outcome.return_value, outcome.result)
    }

    /// Valid writes, unwritten zeros, coordinate and linear reads over `u1` and `i2`, and
    /// the signed/unsigned 63-bit extrema: JIT status, interpreter return value and result,
    /// and the explicit expectations agree per entry.
    #[test]
    fn packed_tensor_jit_real_bridge_agrees_with_the_interpreter_per_entry() {
        let top = 9_223_372_036_854_775_807_i64;
        let i63_max = 4_611_686_018_427_387_903_i64;
        let i63_min = -4_611_686_018_427_387_904_i64;
        let cases = [
            PackedBridgeCase {
                name: "packed-u1-writes",
                bits: 1,
                signed: false,
                dims: vec![2, 3],
                writes: vec![(vec![0, 0], 1), (vec![1, 2], 1)],
                reads: vec![(vec![0, 0], 1), (vec![1, 2], 1), (vec![0, 1], 0)],
                ordinals: vec![(3, 0)],
                raw: true,
                expected: 1 + 8,
            },
            PackedBridgeCase {
                name: "packed-i2-sign-extension",
                bits: 2,
                signed: true,
                dims: vec![3],
                writes: vec![(vec![0], -2), (vec![2], 1)],
                reads: vec![(vec![0], -2), (vec![1], 0), (vec![2], 1)],
                ordinals: vec![(2, 1)],
                // Raw weighted reads would sum to 574, outside the 0..=255 `main exit`
                // range the entry shim and the interpreter both enforce; the
                // read-minus-expectation sum keeps the same per-read guarantee (a wrong
                // widened carrier moves the sum off zero) with a zero pass mark.
                raw: false,
                expected: 0,
            },
            PackedBridgeCase {
                name: "packed-u63-extremum",
                bits: 63,
                signed: false,
                dims: vec![2],
                writes: vec![(vec![0], top)],
                reads: vec![(vec![0], top), (vec![1], 0)],
                ordinals: vec![],
                raw: false,
                expected: 0,
            },
            PackedBridgeCase {
                name: "packed-i63-signed-extrema",
                bits: 63,
                signed: true,
                dims: vec![2],
                writes: vec![(vec![0], i63_min), (vec![1], i63_max)],
                reads: vec![(vec![0], i63_min), (vec![1], i63_max)],
                ordinals: vec![],
                raw: false,
                expected: 0,
            },
        ];
        for case in &cases {
            let (status, return_value, result) = run_packed_bridge_case(case);
            assert!(result.is_ok(), "interpreter outcome for {}", case.name);
            assert_eq!(
                return_value,
                Some(Value::Int(case.expected)),
                "interpreter assertion result for {}",
                case.name
            );
            assert_eq!(
                status,
                i32::try_from(case.expected).expect("assertion fits a status"),
                "JIT status for {}",
                case.name
            );
            assert_eq!(
                return_value,
                Some(Value::Int(i64::from(status))),
                "JIT and interpreter assertion result for {}",
                case.name
            );
        }
    }

    /// A zero-extent packed construction is a real JIT-created handle: its storage and shape
    /// are inspected before the bridge clears, and the entry still asserts through a return.
    #[test]
    fn packed_tensor_jit_real_bridge_inspects_zero_extent_storage() {
        let case = PackedBridgeCase {
            name: "packed-zero-extent",
            bits: 4,
            signed: false,
            dims: vec![0, 8],
            writes: vec![],
            reads: vec![],
            ordinals: vec![],
            raw: false,
            expected: 0,
        };
        let (status, return_value, result) = run_packed_bridge_case(&case);
        assert!(result.is_ok(), "interpreter outcome");
        assert_eq!(return_value, Some(Value::Int(0)));
        assert_eq!(status, 0);
        assert_eq!(return_value, Some(Value::Int(i64::from(status))));
    }
}
