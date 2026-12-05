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
    pub(super) struct PackedBridgeCase {
        /// Bridge log path for the run, unique per case.
        pub(super) name: &'static str,
        /// Packed element width in bits and its signedness.
        pub(super) bits: u8,
        pub(super) signed: bool,
        /// Tensor extents; packed storage keeps at least one axis.
        pub(super) dims: Vec<i64>,
        /// Coordinate writes: coordinates and the value stored.
        pub(super) writes: Vec<(Vec<i64>, i64)>,
        /// Coordinate reads: coordinates and the widened value each must return.
        pub(super) reads: Vec<(Vec<i64>, i64)>,
        /// Linear ordinal reads: the ordinal and the widened value it must return.
        pub(super) ordinals: Vec<(i64, i64)>,
    }

    /// An armed real-bridge run: the JIT image to enter, the storage expectation, and the
    /// image's own status after `run_program` returns.
    pub(super) struct ArmedRun {
        pub(super) jit: radix_mir_clif::JitProgram,
        pub(super) expected_shape: Vec<i64>,
        pub(super) expected_values: Vec<Value>,
        pub(super) jit_status: Option<i32>,
    }

    thread_local! {
        /// Handles the recorded `TENSOR_CREATE` forward produced, in construction order.
        pub(super) static CREATED_HANDLES: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
        /// The armed run the generic C entry callback serves.
        pub(super) static ARMED: RefCell<Option<ArmedRun>> = const { RefCell::new(None) };
    }

    /// ABI-identical forward to the bridge's own `tensor_create` that records the returned
    /// handle and pins it in the registry before another collection can run.
    ///
    /// # Safety
    ///
    /// The JIT image calls this with the run's live arena pointer and a live shape list.
    pub(super) unsafe extern "C" fn recorded_tensor_create(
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
    pub(super) unsafe extern "C" fn packed_bridge_entry(pointer: *const std::ffi::c_void) -> i32 {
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
                armed.jit.incipit(),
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
    pub(super) fn packed_bridge_program(
        case: &PackedBridgeCase,
        types: &mut TypeTable,
    ) -> MirProgram {
        let width = if case.signed {
            NumericWidth::SignedBits(case.bits.into())
        } else {
            NumericWidth::UnsignedBits(case.bits.into())
        };
        let element = types.sized_numeric(Primitive::Int, width);
        let element_ty = radix_mir::MirType::semantic(element);
        let integer = types.primitive(Primitive::Int);
        let number = radix_mir::MirType::semantic(integer);
        let boolean = radix_mir::MirType::semantic(types.primitive(Primitive::Bool));
        let vacuum = types.primitive(Primitive::Void);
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

        // Every equality must hold; no arithmetic on cell values can overflow or cancel.
        let expected_reads = case
            .reads
            .iter()
            .map(|(_, expected)| expected)
            .chain(case.ordinals.iter().map(|(_, expected)| expected));
        let mut all = None;
        for (read, expected) in read_locals.into_iter().zip(expected_reads) {
            let equal = fresh_local(&mut locals, &mut next_local, boolean, span);
            assign_value(
                &mut statements,
                &mut values,
                equal,
                MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: MirOperand::Place(MirPlace::local(read)),
                    rhs: MirOperand::Constant(MirConstant::Int(*expected)),
                },
                boolean,
                span,
            );
            all = Some(if let Some(previous) = all {
                let both = fresh_local(&mut locals, &mut next_local, boolean, span);
                assign_value(
                    &mut statements,
                    &mut values,
                    both,
                    MirValueKind::Binary {
                        op: MirBinOp::And,
                        lhs: MirOperand::Place(MirPlace::local(previous)),
                        rhs: MirOperand::Place(MirPlace::local(equal)),
                    },
                    boolean,
                    span,
                );
                both
            } else {
                equal
            });
        }
        let terminator = MirTerminator {
            kind: MirTerminatorKind::Branch {
                condition: all.map_or(MirOperand::Constant(MirConstant::Bool(true)), |local| {
                    MirOperand::Place(MirPlace::local(local))
                }),
                then_block: MirBlockId(1),
                else_block: MirBlockId(2),
            },
            span,
        };
        let result_block = |id, result| MirBlock {
            id: MirBlockId(id),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                    result,
                )))),
                span,
            },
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
                blocks: vec![
                    MirBlock {
                        id: MirBlockId(0),
                        statements,
                        terminator,
                        span,
                    },
                    result_block(1, 0),
                    result_block(2, 1),
                ],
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
        for (coordinates, value) in &case.writes {
            let mut ordinal = 0_usize;
            for (coordinate, extent) in coordinates.iter().zip(&case.dims) {
                ordinal = ordinal * usize::try_from(*extent).expect("extent")
                    + usize::try_from(*coordinate).expect("coordinate");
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

    /// Emit `case`'s validated MIR with the real runtime and bridge symbols (only upstream
    /// target admission bypassed, `DeviceRoute::default()`), replace the bridge's own
    /// `TENSOR_CREATE` row with the recording forward, and arm `packed_bridge_entry` with
    /// the storage expectation. Duplicate names resolve to the last supplied address (the
    /// emit_jit contract), so the wrapper must replace the row inside `bridge_symbols()`:
    /// appended after the runtime table, it is the entry the JIT image actually resolves.
    /// A trapping write ends the process inside the image, so a caller expecting a trap
    /// hands an empty `expected_values`.
    pub(super) fn arm_packed_bridge_image<'a>(
        case: &PackedBridgeCase,
        expected_values: Vec<Value>,
        types: &'a mut TypeTable,
        interner: &'a Interner,
    ) -> ValidatedMir<'a> {
        let program = packed_bridge_program(case, types);
        let mut context = MirValidationContext::new(types);
        context.interner = MirInterner::Borrowed(interner);
        let validated = ValidatedMir::new(program, context).expect("valid packed entry MIR");
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .expect("interner context");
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
                jit,
                expected_shape: case.dims.clone(),
                expected_values,
                jit_status: None,
            });
        });
        validated
    }

    /// Run and interpret one packed entry; return the JIT status and the interpreter's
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
        let validated = arm_packed_bridge_image(case, codec_values(case), &mut types, &interner);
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
            },
            PackedBridgeCase {
                name: "packed-u1-rank-three",
                bits: 1,
                signed: false,
                dims: vec![2, 3, 4],
                writes: vec![(vec![1, 1, 2], 1)],
                reads: vec![(vec![1, 1, 2], 1), (vec![0, 0, 0], 0)],
                ordinals: vec![(18, 1), (22, 0)],
            },
            PackedBridgeCase {
                name: "packed-i2-sign-extension",
                bits: 2,
                signed: true,
                dims: vec![3],
                writes: vec![(vec![0], -2), (vec![2], 1)],
                reads: vec![(vec![0], -2), (vec![1], 0), (vec![2], 1)],
                ordinals: vec![(2, 1)],
            },
            PackedBridgeCase {
                name: "packed-u63-extremum",
                bits: 63,
                signed: false,
                dims: vec![2],
                writes: vec![(vec![0], top)],
                reads: vec![(vec![0], top), (vec![1], 0)],
                ordinals: vec![],
            },
            PackedBridgeCase {
                name: "packed-i63-signed-extrema",
                bits: 63,
                signed: true,
                dims: vec![2],
                writes: vec![(vec![0], i63_min), (vec![1], i63_max)],
                reads: vec![(vec![0], i63_min), (vec![1], i63_max)],
                ordinals: vec![],
            },
        ];
        for case in &cases {
            let (status, return_value, result) = run_packed_bridge_case(case);
            assert!(result.is_ok(), "interpreter outcome for {}", case.name);
            assert_eq!(
                return_value,
                Some(Value::Int(0)),
                "interpreter assertion result for {}",
                case.name
            );
            assert_eq!(status, 0, "JIT status for {}", case.name);
            assert_eq!(
                return_value,
                Some(Value::Int(i64::from(status))),
                "JIT and interpreter assertion result for {}",
                case.name
            );
        }
    }

    #[test]
    fn packed_tensor_jit_real_bridge_rejects_incorrect_read_expectations() {
        // The first two differences are 8 and -1: the former weighted sum was zero.
        for (reads, ordinals) in [
            (vec![(vec![0], 0), (vec![1], 1)], vec![]),
            (vec![(vec![0], 8)], vec![(1, 1)]),
            (vec![(vec![0], 7)], vec![]),
        ] {
            let case = PackedBridgeCase {
                name: "incorrect-expectations",
                bits: 63,
                signed: true,
                dims: vec![2],
                writes: vec![(vec![0], 8)],
                reads,
                ordinals,
            };
            let (status, return_value, result) = run_packed_bridge_case(&case);
            assert!(result.is_ok());
            assert_eq!(status, 1);
            assert_eq!(return_value, Some(Value::Int(1)));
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
        };
        let (status, return_value, result) = run_packed_bridge_case(&case);
        assert!(result.is_ok(), "interpreter outcome");
        assert_eq!(return_value, Some(Value::Int(0)));
        assert_eq!(status, 0);
        assert_eq!(return_value, Some(Value::Int(i64::from(status))));
    }
}

/// Invoked packed-cell checked-write failures: a write at a valid coordinate whose value
/// does not fit the packed cell's width traps on both engines. The interpreter records the
/// structured `TensorStoreOutOfBounds` identity (the declared `runtime/faults.fab` pair)
/// in `run_entry_with_stats`'s outcome; the JIT image ends its own process through the
/// runtime trap with the same text and the program-logic sysexits class, so every JIT case
/// runs in a subprocess of this test executable and the parent asserts the exit class and
/// the trap line against the contract, never against a fabricated identity.
#[cfg(all(feature = "interpreter", test))]
mod packed_tensor_jit_write_traps {
    use std::process::Command;

    use radix::module::lexer::{Interner, Span};
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
        MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirInterner, MirIntrinsic,
        MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
        MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
        ValidatedMir,
    };
    use radix_mir_interpreter::{RunnerError, run_entry_with_stats};
    use radix_mir_values::BufferHost;
    use radix_runtime_contract::trap::{Trap, TrapKind, exit_class, trap_line};
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    use super::bridge_symbols;
    use super::*;

    use super::packed_tensor_jit_real_bridge::{
        PackedBridgeCase, arm_packed_bridge_image, packed_bridge_entry, packed_bridge_program,
    };

    /// Re-exec selector: the parent test spawns this test executable again with the env
    /// var set to the case index; the selected child runs the trapping image and never
    /// returns, so the parent sees the runtime trap as the child's exit status.
    const TRAP_CASE: &str = "FABER_PACKED_WRITE_TRAP_CASE";

    /// The flat-import trap's own selector, beside [`TRAP_CASE`]: the child branch
    /// arms and runs a flat `lista<numerus> ↦ tensor<uK, [N]>` whose cells do not fit.
    const FLAT_IMPORT_TRAP_CASE: &str = "FABER_PACKED_FLAT_IMPORT_TRAP_CASE";

    /// Unsigned overflow and signed underflow: one boundary class per polarity.
    struct FlatImportTrap {
        /// Case name for failure messages.
        name: &'static str,
        /// Packed element width in bits and its signedness.
        bits: u8,
        signed: bool,
        /// The flat cells; the last one is out of range.
        cells: &'static [i64],
    }

    /// Unsigned overflow and signed underflow: one boundary class per polarity.
    const FLAT_IMPORT_TRAPS: [FlatImportTrap; 2] = [
        FlatImportTrap {
            name: "flat-import-u3-rejects-overflow",
            bits: 3,
            signed: false,
            cells: &[1, 2, 3, 8],
        },
        FlatImportTrap {
            name: "flat-import-i3-rejects-underflow",
            bits: 3,
            signed: true,
            cells: &[1, -2, 3, -5],
        },
    ];

    /// One checked-write failure: a valid coordinate whose value does not fit the cell.
    struct WriteTrap {
        /// Case name for failure messages.
        name: &'static str,
        /// Packed element width in bits and its signedness.
        bits: u8,
        signed: bool,
        /// The out-of-range value stored at the valid coordinate.
        value: i64,
    }

    /// Unsigned negative and overflow, signed underflow and overflow: every boundary
    /// class a checked packed write must refuse.
    const WRITE_TRAPS: [WriteTrap; 8] = [
        WriteTrap {
            name: "u1-rejects-negative",
            bits: 1,
            signed: false,
            value: -1,
        },
        WriteTrap {
            name: "u1-rejects-overflow",
            bits: 1,
            signed: false,
            value: 2,
        },
        WriteTrap {
            name: "i63-rejects-underflow",
            bits: 63,
            signed: true,
            value: -(1_i64 << 62) - 1,
        },
        WriteTrap {
            name: "i63-rejects-overflow",
            bits: 63,
            signed: true,
            value: 1_i64 << 62,
        },
        WriteTrap {
            name: "u4-rejects-negative",
            bits: 4,
            signed: false,
            value: -1,
        },
        WriteTrap {
            name: "u4-rejects-overflow",
            bits: 4,
            signed: false,
            value: 16,
        },
        WriteTrap {
            name: "i2-rejects-underflow",
            bits: 2,
            signed: true,
            value: -3,
        },
        WriteTrap {
            name: "i2-rejects-overflow",
            bits: 2,
            signed: true,
            value: 2,
        },
    ];

    /// The part-1 fixture's entry shape for a trap: construct one packed tensor, write
    /// the out-of-range value at a valid coordinate, and return a constant. No reads: a
    /// trapping write ends the entry before any read could run.
    fn trapping_case(trap: &WriteTrap) -> PackedBridgeCase {
        PackedBridgeCase {
            name: trap.name,
            bits: trap.bits,
            signed: trap.signed,
            dims: vec![4],
            writes: vec![(vec![1], trap.value)],
            reads: vec![],
            ordinals: vec![],
        }
    }

    /// Interpret one trapping entry and return its single recorded failure.
    fn interpreted_write_failure(case: &PackedBridgeCase) -> RunnerError {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = packed_bridge_program(case, &mut types);
        let mut context = MirValidationContext::new(&types);
        context.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(program, context).expect("trapping packed entry MIR");
        let mut host = BufferHost::default();
        let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreted entry");
        let Err(mut errors) = outcome.result else {
            panic!(
                "{}: a checked store outside the cell width must fail",
                case.name
            );
        };
        assert_eq!(errors.len(), 1, "{}: one recorded failure", case.name);
        errors.remove(0)
    }

    /// Child branch: emit and run one trapping entry through the real bridge. The checked
    /// write ends the process inside the image, so nothing after `run_program` runs.
    fn run_trapping_image(selection: usize) {
        let case = trapping_case(&WRITE_TRAPS[selection]);
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let _validated = arm_packed_bridge_image(&case, Vec::new(), &mut types, &interner);
        // SAFETY: the C entry obeys the runtime's ABI and retains no arena pointer.
        unsafe { faber_rt_clif::run_program(Vec::new(), packed_bridge_entry) };
        panic!(
            "{}: a trapping packed write must end the process",
            case.name
        );
    }

    /// The `uK`/`iK` marker the shared out-of-range detail text names.
    fn flat_trap_marker(trap: &FlatImportTrap) -> String {
        format!("{}{}", if trap.signed { 'i' } else { 'u' }, trap.bits)
    }

    /// The detail text both engines must show for `trap`.
    fn flat_trap_detail(trap: &FlatImportTrap) -> String {
        format!(
            "packed tensor element out of range for `{}`",
            flat_trap_marker(trap)
        )
    }

    /// Build the single-entry flat-import program for `trap`: one constant
    /// `lista<numerus>` whose cells do not fit the packed element, its literal
    /// shape, one `TensorFromFlat` collection call without a fill, and a constant
    /// return. The flat route packs the cells exactly as a store does, so the
    /// out-of-range cell ends the entry before the return. A generic `Convert`
    /// cannot carry this pair: MIR validation requires the eligible
    /// `lista ↦ tensor` conversion to lower to the flat collection route.
    fn flat_import_trap_program(trap: &FlatImportTrap, types: &mut TypeTable) -> MirProgram {
        let width = if trap.signed {
            NumericWidth::SignedBits(u16::from(trap.bits))
        } else {
            NumericWidth::UnsignedBits(u16::from(trap.bits))
        };
        let element = types.sized_numeric(Primitive::Int, width);
        let integer = types.primitive(Primitive::Int);
        let list_ty = MirType::semantic(types.array(integer));
        let shape_ty = list_ty;
        let rank = types.intern_index(IndexExpr::Literal(
            u64::try_from(trap.cells.len()).expect("cell count"),
        ));
        let shape = types.intern_index(IndexExpr::Tuple(vec![rank]));
        let tensor_ty = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        let span = Span::default();
        let locals = vec![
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
                ty: list_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: shape_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
        ];
        let constant_list = |cells: &[i64], ty, id| MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(id)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty,
                    fields: MirAggregateFields::Ordered(
                        cells
                            .iter()
                            .map(|cell| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    *cell,
                                )))
                            })
                            .collect(),
                    ),
                },
            },
            span,
        };
        let statements = vec![
            constant_list(trap.cells, list_ty, 1),
            constant_list(
                &[i64::try_from(trap.cells.len()).expect("cell count")],
                shape_ty,
                2,
            ),
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        ],
                        return_ty: tensor_ty,
                    },
                },
                span,
            },
        ];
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
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))),
                        span,
                    },
                    span,
                }],
                return_ty: MirType::semantic(integer),
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            }],
        }
    }

    /// Interpret one flat-import entry and return its single recorded failure.
    fn interpreted_flat_import_failure(trap: &FlatImportTrap) -> RunnerError {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = flat_import_trap_program(trap, &mut types);
        let mut context = MirValidationContext::new(&types);
        context.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(program, context).expect("flat import trap MIR");
        let mut host = BufferHost::default();
        let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreted entry");
        let Err(mut errors) = outcome.result else {
            panic!("{}: an out-of-range flat import cell must fail", trap.name);
        };
        assert_eq!(errors.len(), 1, "{}: one recorded failure", trap.name);
        errors.remove(0)
    }

    /// Child branch: emit and run one trapping flat import through the real bridge.
    /// The out-of-range cell ends the process inside the image, so nothing after
    /// `run_program` runs.
    fn run_flat_trapping_image(selection: usize) {
        let trap = &FLAT_IMPORT_TRAPS[selection];
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = flat_import_trap_program(trap, &mut types);
        let mut context = MirValidationContext::new(&types);
        context.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(program, context).expect("flat import trap MIR");
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .expect("interner context");
        let mut symbols = faber_rt_clif::runtime_symbols();
        symbols.extend(bridge_symbols());
        let jit = radix_mir_clif::emit_jit_with_device(
            &validated,
            interner,
            &symbols,
            &radix_mir_clif::capability::DeviceRoute::default(),
        )
        .expect("flat import trap JIT emission");
        super::packed_tensor_jit_bytes::ARMED_IMAGE.with(|armed| *armed.borrow_mut() = Some(jit));
        // SAFETY: the C entry obeys the runtime's ABI and retains no arena pointer.
        unsafe {
            faber_rt_clif::run_program(
                Vec::new(),
                super::packed_tensor_jit_bytes::packed_bytes_entry,
            )
        };
        panic!("{}: a trapping flat import must end the process", trap.name);
    }

    /// The flat pair's out-of-range import cell: the JIT image ends with the
    /// program-logic exit class and the shared detail line, and the interpreter
    /// records the same detail for the same validated MIR.
    #[test]
    fn packed_tensor_jit_words_parity_flat_import_traps_agree_on_exit_and_detail() {
        if let Ok(selection) = std::env::var(FLAT_IMPORT_TRAP_CASE) {
            run_flat_trapping_image(selection.parse::<usize>().expect("flat trap case index"));
        }
        for (index, trap) in FLAT_IMPORT_TRAPS.iter().enumerate() {
            let detail = flat_trap_detail(trap);
            let error = interpreted_flat_import_failure(trap);
            assert_eq!(error.arg("detail"), Some(detail.as_str()), "{}", trap.name);
            // The exact filter is this module's full path plus the test name, with
            // the harness crate's first segment stripped, as the write-trap cases do.
            let child_name = format!(
                "{}::packed_tensor_jit_words_parity_flat_import_traps_agree_on_exit_and_detail",
                module_path!()
                    .split_once("::")
                    .expect("harness crate prefix")
                    .1
            );
            let output = Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", &child_name, "--nocapture"])
                .env(FLAT_IMPORT_TRAP_CASE, index.to_string())
                .output()
                .expect("run JIT flat import trap child");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.code(),
                Some(i32::from(exit_class(TrapKind::ProgramLogic))),
                "{}: exit {}, stderr {stderr:?}",
                trap.name,
                output.status
            );
            assert!(
                stderr.contains(trap_line(&detail).as_str()),
                "{}: {stderr:?}",
                trap.name
            );
        }
    }

    #[test]
    fn packed_tensor_jit_write_traps_agree_on_exit_and_identity() {
        if let Ok(selection) = std::env::var(TRAP_CASE) {
            run_trapping_image(selection.parse::<usize>().expect("trap case index"));
        }
        // The identity every comparison reads from: the contract's own
        // TensorStoreOutOfBounds trap, never a spelled-out failure string.
        let declared = Trap::TensorStoreOutOfBounds;
        let Some((family, variant)) = declared.fault_identity() else {
            panic!("TensorStoreOutOfBounds declares an IndexFault identity");
        };
        let expected_line = trap_line(&declared.text());
        for (index, trap) in WRITE_TRAPS.iter().enumerate() {
            // The interpreter records the declared identity for the same validated MIR.
            let error = interpreted_write_failure(&trapping_case(trap));
            assert_eq!(
                error.arg("detail"),
                Some(declared.text().as_str()),
                "{}",
                trap.name
            );
            assert_eq!(error.arg("fault_family"), Some(family), "{}", trap.name);
            assert_eq!(error.arg("fault_variant"), Some(variant), "{}", trap.name);
            // The JIT image, run in a subprocess over the same validated MIR, ends with
            // the program-logic exit class and the same trap line on stderr. The exact
            // filter is this module's full path plus the test name: a child harness that
            // matches nothing would exit 0 and read as a missing trap.
            // The JIT image, run in a subprocess over the same validated MIR, ends with
            // the program-logic exit class and the same trap line on stderr. The exact
            // filter is the harness's test name: `module_path!()` prefixes the harness
            // crate (`faber_cli`) that the listed test names never carry, so the first
            // segment is stripped; a filter matching nothing would exit 0 and read as a
            // missing trap.
            let child_name = format!(
                "{}::packed_tensor_jit_write_traps_agree_on_exit_and_identity",
                module_path!()
                    .split_once("::")
                    .expect("harness crate prefix")
                    .1
            );
            let output = Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", &child_name, "--nocapture"])
                .env(TRAP_CASE, index.to_string())
                .output()
                .expect("run JIT trap child");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.code(),
                Some(i32::from(exit_class(TrapKind::ProgramLogic))),
                "{}: exit {}, stderr {stderr:?}",
                trap.name,
                output.status
            );
            assert!(stderr.contains(&expected_line), "{}: {stderr:?}", trap.name);
        }
    }
}

/// Packed byte-image conversions over the real bridge: `MirIntrinsic::Convert` statements
/// with `le`/`be` params lower to the packed byte bridge symbols, and the same validated
/// MIR is JIT-emitted with the runtime and bridge symbols (only upstream target admission
/// bypassed, `DeviceRoute::default()`) and interpreted with `run_entry_with_stats`. Each
/// entry's integer assertion result must agree across both engines and the reference
/// codec's own byte images: exported bytes and byte counts in both orders, round-tripped
/// cells across multi-row padding and zero extents, a wrong-count import's eager recovery,
/// and the missing byte-order hint's emission decline.
#[cfg(all(feature = "interpreter", test))]
mod packed_tensor_jit_bytes {
    use std::cell::RefCell;

    use radix::module::lexer::{Interner, Span, Symbol};
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
        MirBlockId, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
        MirFunctionId, MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace,
        MirPlaceBase, MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind,
        MirTerminator, MirTerminatorKind, MirValidationContext, MirValue, MirValueId, MirValueKind,
        ValidatedMir,
    };
    use radix_mir_interpreter::{RunnerError, run_entry_with_stats};
    use radix_mir_values::BufferHost;
    use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

    use super::*;

    /// Which byte order a conversion's `via le|be` param selects.
    #[derive(Clone, Copy)]
    enum Endian {
        /// Little-endian words.
        Le,
        /// Big-endian words.
        Be,
    }

    /// One export/import leg over a single byte order.
    struct BytesLeg {
        /// The leg's `via` byte order.
        endian: Endian,
        /// The reference codec's expected byte image of the export, read byte by byte.
        image: Vec<u8>,
        /// Cells read from the re-imported tensor: coordinates and the widened value.
        reads: Vec<(Vec<i64>, i64)>,
        /// Linear ordinal reads of the re-imported tensor: ordinal and widened value.
        ordinals: Vec<(i64, i64)>,
    }

    /// A wrong-count import whose eager recovery must select the constructed tensor.
    struct MismatchLeg {
        /// Extents of a smaller packed tensor whose export supplies too few bytes.
        short_dims: Vec<i64>,
        /// The byte order both of the leg's conversions use.
        endian: Endian,
        /// Cells read from the recovered tensor: coordinates and the widened value.
        reads: Vec<(Vec<i64>, i64)>,
    }

    /// One validated packed byte-image entry: the MIR the fixture builds and what every
    /// engine must show.
    struct PackedBytesCase {
        /// Case name for failure messages.
        name: &'static str,
        /// Packed element width in bits and its signedness.
        bits: u8,
        signed: bool,
        /// Tensor extents; packed storage keeps at least one axis.
        dims: Vec<i64>,
        /// Coordinate writes before export: coordinates and the value stored.
        writes: Vec<(Vec<i64>, i64)>,
        /// One export/import leg per byte order.
        legs: Vec<BytesLeg>,
        /// The wrong-count import with eager recovery, when present.
        mismatch: Option<MismatchLeg>,
    }

    /// The entry's statement builder: fresh locals and values, the emitted statements, and
    /// the aggregate assertion result. Free methods over the shared state; closures would
    /// fight the interleaved borrows.
    struct EntryBuilder {
        locals: Vec<MirLocal>,
        statements: Vec<MirStatement>,
        values: u32,
        next_local: u32,
        all: Option<MirLocalId>,
    }

    impl EntryBuilder {
        /// Allocate one fresh local of `ty`.
        fn fresh_local(&mut self, ty: radix_mir::MirType, span: Span) -> MirLocalId {
            let id = MirLocalId(self.next_local);
            self.next_local += 1;
            self.locals.push(MirLocal {
                id,
                name: None,
                ty,
                mutable: false,
                span,
            });
            id
        }

        /// Build one constant integer list in a fresh local.
        fn constant_list(
            &mut self,
            cells: &[i64],
            list_ty: radix_mir::MirType,
            span: Span,
        ) -> MirLocalId {
            let id = self.fresh_local(list_ty, span);
            self.statements.push(MirStatement {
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

        /// Assign one value of `kind` to the destination local.
        fn assign_value(
            &mut self,
            destination: MirLocalId,
            kind: MirValueKind,
            ty: radix_mir::MirType,
            span: Span,
        ) {
            let id = MirValueId(self.values);
            self.values += 1;
            self.statements.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(destination),
                    value: MirValue { id, kind, ty, span },
                },
                span,
            });
        }

        /// Push one runtime call statement.
        fn runtime_call(
            &mut self,
            destination: Option<MirLocalId>,
            intrinsic: MirIntrinsic,
            args: Vec<MirOperand>,
            return_ty: radix_mir::MirType,
            span: Span,
        ) {
            self.statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: destination.map(MirPlace::local),
                    call: MirRuntimeCall {
                        intrinsic,
                        args,
                        return_ty,
                    },
                },
                span,
            });
        }

        /// Push one runtime `Convert` call of `argument` into `destination`.
        fn convert_call(
            &mut self,
            destination: MirLocalId,
            conversion: MirConversion,
            argument: MirLocalId,
            return_ty: radix_mir::MirType,
            span: Span,
        ) {
            let args = vec![MirOperand::Place(MirPlace::local(argument))];
            self.runtime_call(
                Some(destination),
                MirIntrinsic::Convert(conversion),
                args,
                return_ty,
                span,
            );
        }

        /// Assert `lhs == rhs`, conjoining the boolean into the entry's aggregate result.
        fn equal(&mut self, lhs: MirOperand, rhs: i64, boolean: radix_mir::MirType, span: Span) {
            let equals = self.fresh_local(boolean, span);
            self.assign_value(
                equals,
                MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs,
                    rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                },
                boolean,
                span,
            );
            self.all = Some(match self.all {
                Some(previous) => {
                    let both = self.fresh_local(boolean, span);
                    self.assign_value(
                        both,
                        MirValueKind::Binary {
                            op: MirBinOp::And,
                            lhs: MirOperand::Place(MirPlace::local(previous)),
                            rhs: MirOperand::Place(MirPlace::local(equals)),
                        },
                        boolean,
                        span,
                    );
                    both
                }
                None => equals,
            });
        }

        /// Read one indexed cell of `base` into a fresh local of `ty`.
        fn read_at(
            &mut self,
            base: MirLocalId,
            ordinal: i64,
            ty: radix_mir::MirType,
            span: Span,
        ) -> MirLocalId {
            let read = self.fresh_local(ty, span);
            self.assign_value(
                read,
                MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(base),
                    projections: vec![MirProjection::Index(MirOperand::Constant(
                        MirConstant::Int(ordinal),
                    ))],
                })),
                ty,
                span,
            );
            read
        }

        /// Assemble the finished function: the built block branches on the aggregate
        /// assertion and the two result blocks return the status codes.
        fn finish(self, number: radix_mir::MirType, span: Span) -> MirProgram {
            let terminator = MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: self
                        .all
                        .map_or(MirOperand::Constant(MirConstant::Bool(true)), |local| {
                            MirOperand::Place(MirPlace::local(local))
                        }),
                    then_block: MirBlockId(1),
                    else_block: MirBlockId(2),
                },
                span,
            };
            let result_block = |id, result| MirBlock {
                id: MirBlockId(id),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        result,
                    )))),
                    span,
                },
                span,
            };
            let Self {
                locals,
                statements,
                all: _,
                values: _,
                next_local: _,
            } = self;
            MirProgram {
                functions: vec![MirFunction {
                    id: MirFunctionId(0),
                    source: None,
                    name: None,
                    params: vec![],
                    locals,
                    temps: vec![],
                    blocks: vec![
                        MirBlock {
                            id: MirBlockId(0),
                            statements,
                            terminator,
                            span,
                        },
                        result_block(1, 0),
                        result_block(2, 1),
                    ],
                    return_ty: number,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    shader_stage: None,
                    span,
                }],
            }
        }
    }

    /// Intern one tensor type with literal dimensions `dims`.
    fn tensor_type(types: &mut TypeTable, element: TypeId, dims: &[i64]) -> radix_mir::MirType {
        let axes = dims
            .iter()
            .map(|dim| types.intern_index(IndexExpr::Literal(u64::try_from(*dim).expect("extent"))))
            .collect::<Vec<_>>();
        let shape = types.intern_index(IndexExpr::Tuple(axes));
        radix_mir::MirType::semantic(types.intern(Type::Tensor(element, shape)))
    }

    /// The shared MIR skeleton every entry needs: element, list, and tensor types plus the
    /// `numerus` return type and the boolean assertion type.
    struct CaseTypes {
        element: TypeId,
        element_ty: radix_mir::MirType,
        tensor_ty: radix_mir::MirType,
        bytes_list_ty: radix_mir::MirType,
        int_list_ty: radix_mir::MirType,
        byte_ty: radix_mir::MirType,
        word_ty: radix_mir::MirType,
        boolean: radix_mir::MirType,
        vacuum: radix_mir::MirType,
        number: radix_mir::MirType,
    }

    /// Intern the case's element, byte, list, boolean, vacuum, number, and tensor types.
    fn case_types(types: &mut TypeTable, bits: u8, signed: bool, dims: &[i64]) -> CaseTypes {
        let width = if signed {
            NumericWidth::SignedBits(u16::from(bits))
        } else {
            NumericWidth::UnsignedBits(u16::from(bits))
        };
        let element = types.sized_numeric(Primitive::Int, width);
        let integer = types.primitive(Primitive::Int);
        let boolean = radix_mir::MirType::semantic(types.primitive(Primitive::Bool));
        let vacuum = radix_mir::MirType::semantic(types.primitive(Primitive::Void));
        let number = radix_mir::MirType::semantic(integer);
        let byte = types.bits(BitsWidth::B8);
        let byte_ty = radix_mir::MirType::semantic(byte);
        let word_ty = radix_mir::MirType::semantic(types.bits(BitsWidth::B32));
        let bytes_list_ty = radix_mir::MirType::semantic(types.array(byte));
        let int_list_ty = radix_mir::MirType::semantic(types.array(integer));
        let tensor_ty = tensor_type(types, element, dims);
        CaseTypes {
            element,
            element_ty: radix_mir::MirType::semantic(element),
            tensor_ty,
            bytes_list_ty,
            int_list_ty,
            byte_ty,
            word_ty,
            boolean,
            vacuum,
            number,
        }
    }

    /// Push the packed construction with a zero fill into `destination`, then the cell
    /// writes. `seed` is the ignored construction seed operand.
    fn construct_packed_tensor(
        builder: &mut EntryBuilder,
        case: &CaseTypes,
        dims: &[i64],
        writes: &[(Vec<i64>, i64)],
        seed: MirLocalId,
        destination: MirLocalId,
        span: Span,
    ) {
        let shape = builder.constant_list(dims, case.int_list_ty, span);
        builder.runtime_call(
            Some(destination),
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![
                MirOperand::Place(MirPlace::local(seed)),
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Place(MirPlace::local(shape)),
            ],
            case.tensor_ty,
            span,
        );
        for (coordinates, value) in writes {
            let index = builder.constant_list(coordinates, case.int_list_ty, span);
            builder.runtime_call(
                None,
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    MirOperand::Place(MirPlace::local(destination)),
                    MirOperand::Place(MirPlace::local(index)),
                    MirOperand::Constant(MirConstant::Int(*value)),
                ],
                case.vacuum,
                span,
            );
        }
    }

    thread_local! {
        /// The armed JIT image the generic entry callback serves.
        pub(super) static ARMED_IMAGE: RefCell<Option<radix_mir_clif::JitProgram>> =
            const { RefCell::new(None) };
    }

    /// Install the host bridge, enter the armed image on the runtime's own arena, clear the
    /// bridge, and hand the image's status back to `run_program`. Every assertion this run
    /// makes is inside the MIR itself, so no handle leaves the image.
    ///
    /// # Safety
    ///
    /// Obeys the runtime's C entry ABI and retains no arena pointer.
    pub(super) unsafe extern "C" fn packed_bytes_entry(pointer: *const std::ffi::c_void) -> i32 {
        install_host_tensors(
            Vec::new(),
            PathBuf::from("packed-tensor-jit-bytes-parity"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let incipit =
            ARMED_IMAGE.with(|armed| armed.borrow().as_ref().expect("armed image").incipit());
        // SAFETY: the image and its registered runtime symbols outlive the call, and the
        // pointer is the live root arena run_program supplied.
        let status = unsafe { incipit(pointer) };
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        status
    }

    /// Build the single-entry program for `case`: construct the packed tensor and write its
    /// cells; per leg export the byte image through `Convert` with the leg's byte-order
    /// param, assert every exported byte and the byte count against the reference codec's
    /// constants, re-import the image through `Convert`, and assert the round-tripped
    /// cells, their linear ordinals, and the tensor's element count. A mismatch leg
    /// exports a smaller tensor's image and imports it into the case's tensor type with an
    /// eager recovery operand naming the constructed tensor, asserting the recovered cells.
    /// One integer assertion result aggregates every check.
    fn packed_bytes_program(
        case: &PackedBytesCase,
        types: &mut TypeTable,
        le: Symbol,
        be: Symbol,
    ) -> MirProgram {
        let shared = case_types(types, case.bits, case.signed, &case.dims);
        let CaseTypes {
            element,
            element_ty,
            tensor_ty,
            bytes_list_ty,
            int_list_ty,
            byte_ty,
            word_ty: _,
            boolean,
            vacuum: _,
            number,
        } = shared;
        let span = Span::default();
        // Local 0 is the ignored construction seed; local 1 holds the constructed tensor.
        let mut builder = EntryBuilder {
            locals: vec![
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
            ],
            statements: Vec::new(),
            values: 0,
            next_local: 2,
            all: None,
        };
        construct_packed_tensor(
            &mut builder,
            &shared,
            &case.dims,
            &case.writes,
            MirLocalId(0),
            MirLocalId(1),
            span,
        );
        for leg in &case.legs {
            let endian = match leg.endian {
                Endian::Le => le,
                Endian::Be => be,
            };
            let bytes = builder.fresh_local(bytes_list_ty, span);
            builder.convert_call(
                bytes,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: tensor_ty,
                    target_ty: bytes_list_ty,
                    params: vec![endian],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                MirLocalId(1),
                bytes_list_ty,
                span,
            );
            for (at, expected) in leg.image.iter().enumerate() {
                let read = builder.read_at(
                    bytes,
                    i64::try_from(at).expect("byte ordinal"),
                    byte_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    i64::from(*expected),
                    boolean,
                    span,
                );
            }
            let length = builder.fresh_local(number, span);
            builder.runtime_call(
                Some(length),
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(MirPlace::local(bytes))],
                number,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(length)),
                i64::try_from(leg.image.len()).expect("byte count"),
                boolean,
                span,
            );
            let round = builder.fresh_local(tensor_ty, span);
            builder.convert_call(
                round,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: bytes_list_ty,
                    target_ty: tensor_ty,
                    params: vec![endian],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                bytes,
                tensor_ty,
                span,
            );
            for (coordinates, expected) in &leg.reads {
                let index = builder.constant_list(coordinates, int_list_ty, span);
                let read = builder.fresh_local(element_ty, span);
                builder.runtime_call(
                    Some(read),
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![
                        MirOperand::Place(MirPlace::local(round)),
                        MirOperand::Place(MirPlace::local(index)),
                    ],
                    element_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    *expected,
                    boolean,
                    span,
                );
            }
            for (ordinal, expected) in &leg.ordinals {
                let read = builder.read_at(round, *ordinal, element_ty, span);
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    *expected,
                    boolean,
                    span,
                );
            }
            let count = builder.fresh_local(number, span);
            builder.runtime_call(
                Some(count),
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(MirPlace::local(round))],
                number,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(count)),
                case.dims.iter().product::<i64>(),
                boolean,
                span,
            );
        }
        if let Some(mismatch) = &case.mismatch {
            let endian = match mismatch.endian {
                Endian::Le => le,
                Endian::Be => be,
            };
            let short_ty = tensor_type(types, element, &mismatch.short_dims);
            let short = builder.fresh_local(short_ty, span);
            let short_shape = builder.constant_list(&mismatch.short_dims, int_list_ty, span);
            builder.runtime_call(
                Some(short),
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Place(MirPlace::local(short_shape)),
                ],
                short_ty,
                span,
            );
            let short_bytes = builder.fresh_local(bytes_list_ty, span);
            builder.convert_call(
                short_bytes,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: short_ty,
                    target_ty: bytes_list_ty,
                    params: vec![endian],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                short,
                bytes_list_ty,
                span,
            );
            let recovered = builder.fresh_local(tensor_ty, span);
            builder.convert_call(
                recovered,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: bytes_list_ty,
                    target_ty: tensor_ty,
                    params: vec![endian],
                    recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                short_bytes,
                tensor_ty,
                span,
            );
            for (coordinates, expected) in &mismatch.reads {
                let index = builder.constant_list(coordinates, int_list_ty, span);
                let read = builder.fresh_local(element_ty, span);
                builder.runtime_call(
                    Some(read),
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![
                        MirOperand::Place(MirPlace::local(recovered)),
                        MirOperand::Place(MirPlace::local(index)),
                    ],
                    element_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    *expected,
                    boolean,
                    span,
                );
            }
        }
        builder.finish(number, span)
    }

    /// A minimal entry whose packed byte conversions carry no `le|be` param: the
    /// export-only form refuses at the tensor-to-bytes site; the import form lowers a
    /// hinted export first and refuses at the bytes-to-tensor site.
    fn hintless_program(decline_at_import: bool, types: &mut TypeTable, le: Symbol) -> MirProgram {
        let case = case_types(types, 6, false, &[2, 4]);
        let span = Span::default();
        let mut builder = EntryBuilder {
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: case.tensor_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: case.tensor_ty,
                    mutable: false,
                    span,
                },
            ],
            statements: Vec::new(),
            values: 0,
            next_local: 2,
            all: None,
        };
        construct_packed_tensor(
            &mut builder,
            &case,
            &[2, 4],
            &[],
            MirLocalId(0),
            MirLocalId(1),
            span,
        );
        let bytes = builder.fresh_local(case.bytes_list_ty, span);
        builder.convert_call(
            bytes,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: case.tensor_ty,
                target_ty: case.bytes_list_ty,
                params: if decline_at_import {
                    vec![le]
                } else {
                    Vec::new()
                },
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            MirLocalId(1),
            case.bytes_list_ty,
            span,
        );
        if decline_at_import {
            let round = builder.fresh_local(case.tensor_ty, span);
            builder.convert_call(
                round,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: case.bytes_list_ty,
                    target_ty: case.tensor_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                bytes,
                case.tensor_ty,
                span,
            );
        }
        builder.finish(case.number, span)
    }

    /// Emit `case`'s validated MIR with the real runtime and bridge symbols (only upstream
    /// target admission bypassed, `DeviceRoute::default()`) and arm `packed_bytes_entry`
    /// with the image.
    fn arm_packed_bytes_image<'a>(
        case: &PackedBytesCase,
        types: &'a mut TypeTable,
        interner: &'a Interner,
        le: Symbol,
        be: Symbol,
    ) -> ValidatedMir<'a> {
        let program = packed_bytes_program(case, types, le, be);
        let mut context = MirValidationContext::new(types);
        context.interner = MirInterner::Borrowed(interner);
        let validated = ValidatedMir::new(program, context).expect("valid packed bytes entry MIR");
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .expect("interner context");
        let mut symbols = faber_rt_clif::runtime_symbols();
        symbols.extend(bridge_symbols());
        let jit = radix_mir_clif::emit_jit_with_device(
            &validated,
            interner,
            &symbols,
            &radix_mir_clif::capability::DeviceRoute::default(),
        )
        .expect("packed bytes entry JIT emission");
        ARMED_IMAGE.with(|armed| *armed.borrow_mut() = Some(jit));
        validated
    }

    /// Run and interpret one packed byte-image entry; return the JIT status and the
    /// interpreter's own outcome for the same validated MIR.
    fn run_packed_bytes_case(
        case: &PackedBytesCase,
    ) -> (i32, Option<Value>, Result<(), Vec<RunnerError>>) {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let le = interner.intern("le");
        let be = interner.intern("be");
        let validated = arm_packed_bytes_image(case, &mut types, &interner, le, be);
        // SAFETY: the C entry obeys the runtime's ABI and retains no arena pointer.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), packed_bytes_entry) };
        ARMED_IMAGE.with(|armed| armed.borrow_mut().take());
        let mut host = BufferHost::default();
        let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreted entry");
        (status, outcome.return_value, outcome.result)
    }

    /// Validate and emit a hintless entry; the emission must decline, and the returned
    /// error names the packed byte conversion's missing byte-order shape.
    fn hintless_decline(
        program: MirProgram,
        types: &mut TypeTable,
        interner: &Interner,
    ) -> radix_mir_clif::ClifError {
        let mut context = MirValidationContext::new(types);
        context.interner = MirInterner::Borrowed(interner);
        let validated = ValidatedMir::new(program, context).expect("valid hintless entry MIR");
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .expect("interner context");
        let mut symbols = faber_rt_clif::runtime_symbols();
        symbols.extend(bridge_symbols());
        match radix_mir_clif::emit_jit_with_device(
            &validated,
            interner,
            &symbols,
            &radix_mir_clif::capability::DeviceRoute::default(),
        ) {
            Ok(_) => panic!("a packed byte conversion without a byte order declines"),
            Err(error) => error,
        }
    }

    /// The reference codec's little- and big-endian byte images for one packed shape and
    /// its coordinate writes: the storage both engines' exports must reproduce.
    fn codec_images(
        bits: u8,
        signed: bool,
        dims: &[i64],
        writes: &[(Vec<i64>, i64)],
    ) -> (Vec<u8>, Vec<u8>) {
        let u64_dims: Vec<u64> = dims
            .iter()
            .map(|dim| u64::try_from(*dim).expect("extent"))
            .collect();
        let storage =
            DenseStorage::packed_zeros(bits, signed, &u64_dims).expect("packed codec storage");
        let tensor =
            TensorValue::try_contiguous_typed(storage, dims.to_vec()).expect("codec tensor");
        for (coordinates, value) in writes {
            let mut ordinal = 0_usize;
            for (coordinate, extent) in coordinates.iter().zip(dims) {
                ordinal = ordinal * usize::try_from(*extent).expect("extent")
                    + usize::try_from(*coordinate).expect("coordinate");
            }
            tensor
                .set_value_at(ordinal, Value::Int(*value))
                .expect("codec store");
        }
        (
            tensor.data.to_bytes_le_be(false).expect("codec le bytes"),
            tensor.data.to_bytes_le_be(true).expect("codec be bytes"),
        )
    }

    /// Packed byte export/import round-trips with JIT/interpreter parity for both byte
    /// orders, multi-row padding, and zero extents; a wrong-count import recovers through
    /// its eager recovery operand; a conversion without a byte-order hint declines at
    /// emission; and a deliberately wrong expectation fails on both engines.
    #[test]
    fn packed_tensor_jit_bytes_parity() {
        let u6_writes = vec![
            (vec![0, 0], 1_i64),
            (vec![0, 3], 63),
            (vec![1, 0], 2),
            (vec![1, 3], 42),
        ];
        let (u6_le, u6_be) = codec_images(6, false, &[2, 4], &u6_writes);
        let u6_reads = vec![
            (vec![0, 0], 1_i64),
            (vec![0, 1], 0),
            (vec![0, 3], 63),
            (vec![1, 0], 2),
            (vec![1, 3], 42),
        ];
        let u6_ordinals = vec![(3_i64, 63_i64), (7, 42)];
        let u3_writes = vec![
            (vec![0, 0], 5_i64),
            (vec![0, 10], 7),
            (vec![1, 0], 2),
            (vec![1, 10], 4),
        ];
        let (u3_le, u3_be) = codec_images(3, false, &[2, 11], &u3_writes);
        let i4_writes = vec![(vec![0, 0], -8_i64), (vec![0, 2], 7), (vec![1, 1], -1)];
        let (i4_le, i4_be) = codec_images(4, true, &[2, 3], &i4_writes);
        let cases = [
            PackedBytesCase {
                name: "packed-u6-both-orders-and-recovery",
                bits: 6,
                signed: false,
                dims: vec![2, 4],
                writes: u6_writes.clone(),
                legs: vec![
                    BytesLeg {
                        endian: Endian::Le,
                        image: u6_le.clone(),
                        reads: u6_reads.clone(),
                        ordinals: u6_ordinals.clone(),
                    },
                    BytesLeg {
                        endian: Endian::Be,
                        image: u6_be.clone(),
                        reads: u6_reads,
                        ordinals: u6_ordinals,
                    },
                ],
                mismatch: Some(MismatchLeg {
                    short_dims: vec![1, 4],
                    endian: Endian::Le,
                    reads: vec![(vec![0, 0], 1), (vec![1, 3], 42)],
                }),
            },
            PackedBytesCase {
                name: "packed-u3-multi-row-padding",
                bits: 3,
                signed: false,
                dims: vec![2, 11],
                writes: u3_writes,
                legs: vec![
                    BytesLeg {
                        endian: Endian::Le,
                        image: u3_le,
                        reads: vec![
                            (vec![0, 0], 5),
                            (vec![0, 1], 0),
                            (vec![0, 10], 7),
                            (vec![1, 0], 2),
                            (vec![1, 10], 4),
                        ],
                        ordinals: vec![(10, 7), (21, 4)],
                    },
                    BytesLeg {
                        endian: Endian::Be,
                        image: u3_be,
                        reads: vec![(vec![0, 0], 5), (vec![0, 10], 7), (vec![1, 10], 4)],
                        ordinals: vec![(10, 7)],
                    },
                ],
                mismatch: None,
            },
            PackedBytesCase {
                name: "packed-i4-signed",
                bits: 4,
                signed: true,
                dims: vec![2, 3],
                writes: i4_writes,
                legs: vec![
                    BytesLeg {
                        endian: Endian::Le,
                        image: i4_le,
                        reads: vec![
                            (vec![0, 0], -8),
                            (vec![0, 1], 0),
                            (vec![0, 2], 7),
                            (vec![1, 1], -1),
                        ],
                        ordinals: vec![(2, 7), (4, -1)],
                    },
                    BytesLeg {
                        endian: Endian::Be,
                        image: i4_be,
                        reads: vec![(vec![0, 2], 7), (vec![1, 1], -1)],
                        ordinals: vec![],
                    },
                ],
                mismatch: None,
            },
            PackedBytesCase {
                name: "packed-u3-zero-extents",
                bits: 3,
                signed: false,
                dims: vec![0, 8],
                writes: Vec::new(),
                legs: vec![
                    BytesLeg {
                        endian: Endian::Le,
                        image: Vec::new(),
                        reads: Vec::new(),
                        ordinals: Vec::new(),
                    },
                    BytesLeg {
                        endian: Endian::Be,
                        image: Vec::new(),
                        reads: Vec::new(),
                        ordinals: Vec::new(),
                    },
                ],
                mismatch: None,
            },
        ];
        for case in &cases {
            let (status, return_value, result) = run_packed_bytes_case(case);
            assert!(result.is_ok(), "interpreter outcome for {}", case.name);
            assert_eq!(
                return_value,
                Some(Value::Int(0)),
                "interpreter assertion result for {}",
                case.name
            );
            assert_eq!(status, 0, "JIT status for {}", case.name);
            assert_eq!(
                return_value,
                Some(Value::Int(i64::from(status))),
                "JIT and interpreter assertion result for {}",
                case.name
            );
        }

        // A deliberately wrong expectation fails on both engines: the byte constants and
        // the round-trip reads are live assertions, not tautologies.
        let mut wrong_image = u6_le;
        wrong_image[0] ^= 0x80;
        let wrong = PackedBytesCase {
            name: "packed-u6-wrong-expectations",
            bits: 6,
            signed: false,
            dims: vec![2, 4],
            writes: u6_writes,
            legs: vec![BytesLeg {
                endian: Endian::Le,
                image: wrong_image,
                reads: vec![(vec![0, 0], 2)],
                ordinals: Vec::new(),
            }],
            mismatch: None,
        };
        let (status, return_value, result) = run_packed_bytes_case(&wrong);
        assert!(result.is_ok(), "interpreter outcome for wrong expectations");
        assert_eq!(status, 1, "JIT rejects the wrong byte expectation");
        assert_eq!(
            return_value,
            Some(Value::Int(1)),
            "interpreter rejects the wrong byte expectation"
        );

        // A packed byte conversion without an explicit `le|be` param declines at emission.
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let le = interner.intern("le");
        let export_decline = hintless_decline(
            hintless_program(false, &mut types, le),
            &mut types,
            &interner,
        );
        assert_eq!(
            export_decline.shape,
            "tensor byte conversion without a byte order"
        );
        let import_decline = hintless_decline(
            hintless_program(true, &mut types, le),
            &mut types,
            &interner,
        );
        assert_eq!(
            import_decline.shape,
            "tensor from bytes without a byte order"
        );
    }

    /// The reference codec's row-padded word image for one packed shape and its
    /// coordinate writes: the storage both engines' exports must reproduce.
    fn codec_words(bits: u8, signed: bool, dims: &[i64], writes: &[(Vec<i64>, i64)]) -> Vec<u32> {
        let u64_dims: Vec<u64> = dims
            .iter()
            .map(|dim| u64::try_from(*dim).expect("extent"))
            .collect();
        let storage =
            DenseStorage::packed_zeros(bits, signed, &u64_dims).expect("packed codec storage");
        let tensor =
            TensorValue::try_contiguous_typed(storage, dims.to_vec()).expect("codec tensor");
        for (coordinates, value) in writes {
            let mut ordinal = 0_usize;
            for (coordinate, extent) in coordinates.iter().zip(dims) {
                ordinal = ordinal * usize::try_from(*extent).expect("extent")
                    + usize::try_from(*coordinate).expect("coordinate");
            }
            tensor
                .set_value_at(ordinal, Value::Int(*value))
                .expect("codec store");
        }
        tensor
            .data
            .with_words_b32(|words| words.to_vec())
            .expect("codec words")
    }

    /// The widened row-major cells a packed tensor of `dims` holds after `writes`:
    /// the element-typed flatten both engines must agree on.
    fn packed_expected_cells(dims: &[i64], writes: &[(Vec<i64>, i64)]) -> Vec<i64> {
        let count = dims.iter().product::<i64>();
        let mut cells = vec![0; usize::try_from(count).expect("cell count")];
        for (coordinates, value) in writes {
            let mut ordinal = 0_i64;
            for (coordinate, extent) in coordinates.iter().zip(dims) {
                ordinal = ordinal * extent + coordinate;
            }
            cells[usize::try_from(ordinal).expect("ordinal")] = *value;
        }
        cells
    }

    /// One export/import leg over the whole-word image. Words carry no byte order:
    /// a word is a word on every engine.
    struct WordsLeg {
        /// The reference codec's expected word image of the export.
        image: Vec<u32>,
        /// Padding bits to set before import, one mask per word.
        dirty_masks: Option<Vec<u32>>,
        /// Cells read from the re-imported tensor: coordinates and the widened value.
        reads: Vec<(Vec<i64>, i64)>,
        /// Linear ordinal reads of the re-imported tensor: ordinal and widened value.
        ordinals: Vec<(i64, i64)>,
    }

    /// A wrong-count word import whose eager recovery must select the constructed tensor.
    struct WordsMismatch {
        /// Extents of a smaller packed tensor whose export supplies too few words.
        short_dims: Vec<i64>,
        /// Cells read from the recovered tensor: coordinates and the widened value.
        reads: Vec<(Vec<i64>, i64)>,
    }

    /// One validated packed word-image entry: the MIR the fixture builds and what
    /// every engine must show. Every leg also rides the element-typed flatten and
    /// the flat-import pair over the same tensor.
    struct PackedWordsCase {
        /// Case name for failure messages.
        name: &'static str,
        /// Packed element width in bits and its signedness.
        bits: u8,
        signed: bool,
        /// Tensor extents; packed storage keeps at least one axis.
        dims: Vec<i64>,
        /// Coordinate writes before export: coordinates and the value stored.
        writes: Vec<(Vec<i64>, i64)>,
        /// The word export/import legs.
        legs: Vec<WordsLeg>,
        /// The wrong-count import with eager recovery, when present.
        mismatch: Option<WordsMismatch>,
    }

    /// Build the single-entry program for `case`: construct the packed tensor and
    /// write its cells; per leg export the word image through `Convert`, assert
    /// every word and the word count against the reference codec's constants,
    /// re-import the image through `Convert`, and assert the round-tripped cells,
    /// their ordinals, and the element count; then flatten the tensor to its
    /// element list and rebuild it through the `TensorFromFlat` collection route,
    /// asserting every widened cell. A mismatch leg exports a smaller tensor's
    /// words and imports them into the case's tensor type with an eager recovery
    /// operand naming the constructed tensor, asserting the recovered cells. One
    /// integer assertion result aggregates every check.
    fn packed_words_program(case: &PackedWordsCase, types: &mut TypeTable) -> MirProgram {
        let shared = case_types(types, case.bits, case.signed, &case.dims);
        let CaseTypes {
            element,
            element_ty,
            tensor_ty,
            int_list_ty,
            word_ty,
            boolean,
            number,
            ..
        } = shared;
        let words_list_ty = word_list_ty(types);
        let span = Span::default();
        // Local 0 is the ignored construction seed; local 1 holds the constructed tensor.
        let mut builder = EntryBuilder {
            locals: vec![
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
            ],
            statements: Vec::new(),
            values: 0,
            next_local: 2,
            all: None,
        };
        construct_packed_tensor(
            &mut builder,
            &shared,
            &case.dims,
            &case.writes,
            MirLocalId(0),
            MirLocalId(1),
            span,
        );
        let cells = packed_expected_cells(&case.dims, &case.writes);
        let shape = builder.constant_list(&case.dims, int_list_ty, span);
        for leg in &case.legs {
            let words = builder.fresh_local(words_list_ty, span);
            builder.convert_call(
                words,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: tensor_ty,
                    target_ty: words_list_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                MirLocalId(1),
                words_list_ty,
                span,
            );
            for (at, expected) in leg.image.iter().enumerate() {
                let read = builder.read_at(
                    words,
                    i64::try_from(at).expect("word ordinal"),
                    word_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    i64::from(*expected),
                    boolean,
                    span,
                );
            }
            let length = builder.fresh_local(number, span);
            builder.runtime_call(
                Some(length),
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(MirPlace::local(words))],
                number,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(length)),
                i64::try_from(leg.image.len()).expect("word count"),
                boolean,
                span,
            );
            let import_words = if let Some(masks) = &leg.dirty_masks {
                assert_eq!(masks.len(), leg.image.len());
                let mut items = Vec::new();
                for (at, mask) in masks.iter().enumerate() {
                    let word =
                        builder.read_at(words, i64::try_from(at).expect("ordinal"), word_ty, span);
                    let dirty = builder.fresh_local(word_ty, span);
                    builder.assign_value(
                        dirty,
                        MirValueKind::Binary {
                            op: MirBinOp::BitOr,
                            lhs: MirOperand::Place(MirPlace::local(word)),
                            rhs: MirOperand::Constant(MirConstant::Int(i64::from(*mask))),
                        },
                        word_ty,
                        span,
                    );
                    builder.equal(
                        MirOperand::Place(MirPlace::local(dirty)),
                        i64::from(leg.image[at] | mask),
                        boolean,
                        span,
                    );
                    items.push(MirAggregateItem::Operand(MirOperand::Place(
                        MirPlace::local(dirty),
                    )));
                }
                let list = builder.fresh_local(words_list_ty, span);
                builder.statements.push(MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(list),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: words_list_ty,
                            fields: MirAggregateFields::Ordered(items),
                        },
                    },
                    span,
                });
                list
            } else {
                words
            };
            let round = builder.fresh_local(tensor_ty, span);
            builder.convert_call(
                round,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: words_list_ty,
                    target_ty: tensor_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                import_words,
                tensor_ty,
                span,
            );
            if leg.dirty_masks.is_some() {
                let normalized = builder.fresh_local(words_list_ty, span);
                builder.convert_call(
                    normalized,
                    MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: tensor_ty,
                        target_ty: words_list_ty,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    },
                    round,
                    words_list_ty,
                    span,
                );
                for (at, expected) in leg.image.iter().enumerate() {
                    let read = builder.read_at(
                        normalized,
                        i64::try_from(at).expect("ordinal"),
                        word_ty,
                        span,
                    );
                    builder.equal(
                        MirOperand::Place(MirPlace::local(read)),
                        i64::from(*expected),
                        boolean,
                        span,
                    );
                }
            }
            for (coordinates, expected) in &leg.reads {
                let index = builder.constant_list(coordinates, int_list_ty, span);
                let read = builder.fresh_local(element_ty, span);
                builder.runtime_call(
                    Some(read),
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![
                        MirOperand::Place(MirPlace::local(round)),
                        MirOperand::Place(MirPlace::local(index)),
                    ],
                    element_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    *expected,
                    boolean,
                    span,
                );
            }
            for (ordinal, expected) in &leg.ordinals {
                let read = builder.read_at(round, *ordinal, element_ty, span);
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    *expected,
                    boolean,
                    span,
                );
            }
            let count = builder.fresh_local(number, span);
            builder.runtime_call(
                Some(count),
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(MirPlace::local(round))],
                number,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(count)),
                case.dims.iter().product::<i64>(),
                boolean,
                span,
            );
            assert_eq!(
                leg.reads.len(),
                cells.len(),
                "{}: every widened cell is asserted by coordinate on the re-import",
                case.name
            );
            assert_eq!(
                leg.ordinals.len(),
                cells.len(),
                "{}: every widened cell is asserted by ordinal on the re-import",
                case.name
            );
        }
        // The element-typed flatten and its flat-import pair: the same tensor crosses
        // both directions cell by cell while the word image crosses it word by word.
        let flat = builder.fresh_local(element_list_ty(types, element), span);
        builder.convert_call(
            flat,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: tensor_ty,
                target_ty: element_list_ty(types, element),
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            MirLocalId(1),
            element_list_ty(types, element),
            span,
        );
        for (ordinal, expected) in cells.iter().enumerate() {
            let read = builder.read_at(
                flat,
                i64::try_from(ordinal).expect("cell ordinal"),
                element_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
        let rebuilt = builder.fresh_local(tensor_ty, span);
        builder.runtime_call(
            Some(rebuilt),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(flat)),
                MirOperand::Place(MirPlace::local(shape)),
            ],
            tensor_ty,
            span,
        );
        for (ordinal, expected) in cells.iter().enumerate() {
            let read = builder.read_at(
                rebuilt,
                i64::try_from(ordinal).expect("cell ordinal"),
                element_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
        let count = builder.fresh_local(number, span);
        builder.runtime_call(
            Some(count),
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(rebuilt))],
            number,
            span,
        );
        builder.equal(
            MirOperand::Place(MirPlace::local(count)),
            case.dims.iter().product::<i64>(),
            boolean,
            span,
        );
        if let Some(mismatch) = &case.mismatch {
            let short_ty = tensor_type(types, element, &mismatch.short_dims);
            let short = builder.fresh_local(short_ty, span);
            let short_shape = builder.constant_list(&mismatch.short_dims, int_list_ty, span);
            builder.runtime_call(
                Some(short),
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Place(MirPlace::local(short_shape)),
                ],
                short_ty,
                span,
            );
            let short_words = builder.fresh_local(words_list_ty, span);
            builder.convert_call(
                short_words,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: short_ty,
                    target_ty: words_list_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                short,
                words_list_ty,
                span,
            );
            let recovered = builder.fresh_local(tensor_ty, span);
            builder.convert_call(
                recovered,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: words_list_ty,
                    target_ty: tensor_ty,
                    params: Vec::new(),
                    recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                short_words,
                tensor_ty,
                span,
            );
            for (coordinates, expected) in &mismatch.reads {
                let index = builder.constant_list(coordinates, int_list_ty, span);
                let read = builder.fresh_local(element_ty, span);
                builder.runtime_call(
                    Some(read),
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![
                        MirOperand::Place(MirPlace::local(recovered)),
                        MirOperand::Place(MirPlace::local(index)),
                    ],
                    element_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    *expected,
                    boolean,
                    span,
                );
            }
        }
        builder.finish(number, span)
    }

    /// Intern one `lista<b32>` type: the whole-word image element.
    fn word_list_ty(types: &mut TypeTable) -> radix_mir::MirType {
        let word = types.bits(BitsWidth::B32);
        radix_mir::MirType::semantic(types.array(word))
    }

    /// Intern one `lista<element>` type: the element-typed flatten target.
    fn element_list_ty(types: &mut TypeTable, element: TypeId) -> radix_mir::MirType {
        radix_mir::MirType::semantic(types.array(element))
    }

    /// Validate, JIT-emit with the real runtime and bridge symbols (only upstream
    /// target admission bypassed, `DeviceRoute::default()`), and arm the image for
    /// the generic `packed_bytes_entry`.
    fn arm_packed_words_image<'a>(
        program: MirProgram,
        types: &'a mut TypeTable,
        interner: &'a Interner,
    ) -> ValidatedMir<'a> {
        let mut context = MirValidationContext::new(types);
        context.interner = MirInterner::Borrowed(interner);
        let validated = ValidatedMir::new(program, context).expect("valid packed words entry MIR");
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .expect("interner context");
        let mut symbols = faber_rt_clif::runtime_symbols();
        symbols.extend(bridge_symbols());
        let jit = radix_mir_clif::emit_jit_with_device(
            &validated,
            interner,
            &symbols,
            &radix_mir_clif::capability::DeviceRoute::default(),
        )
        .expect("packed words entry JIT emission");
        ARMED_IMAGE.with(|armed| *armed.borrow_mut() = Some(jit));
        validated
    }

    /// Run and interpret one packed word-image entry; return the JIT status and the
    /// interpreter's own outcome for the same validated MIR.
    fn run_packed_words_case(
        case: &PackedWordsCase,
    ) -> (i32, Option<Value>, Result<(), Vec<RunnerError>>) {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = packed_words_program(case, &mut types);
        let validated = arm_packed_words_image(program, &mut types, &interner);
        // SAFETY: the C entry obeys the runtime's ABI and retains no arena pointer.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), packed_bytes_entry) };
        ARMED_IMAGE.with(|armed| armed.borrow_mut().take());
        let mut host = BufferHost::default();
        let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreted entry");
        (status, outcome.return_value, outcome.result)
    }

    /// Packed word export/import round-trips with JIT/interpreter parity: the u3
    /// and i63 crossings, multi-row padding, zero extents, a wrong-count import's
    /// eager recovery, and the element-typed flatten and flat-import pair. A
    /// deliberately wrong expectation fails on both engines: the word constants
    /// and the round-trip reads are live assertions, not tautologies.
    #[test]
    fn packed_tensor_jit_words_parity() {
        let u3_writes = vec![
            (vec![0, 0], 5_i64),
            (vec![0, 10], 7),
            (vec![1, 0], 2),
            (vec![1, 10], 4),
        ];
        let u3_words = codec_words(3, false, &[2, 11], &u3_writes);
        let u3_cells = packed_expected_cells(&[2, 11], &u3_writes);
        let i63_writes = vec![
            (vec![0, 0], -(1_i64 << 62)),
            (vec![0, 2], 7),
            (vec![1, 1], (1_i64 << 62) - 1),
        ];
        let i63_words = codec_words(63, true, &[2, 3], &i63_writes);
        let i63_cells = packed_expected_cells(&[2, 3], &i63_writes);
        assert_eq!(u3_words, [0xc000_0005, 1, 2, 1]);
        assert_eq!(
            i63_words,
            [
                0,
                0x4000_0000,
                0,
                0xc000_0000,
                1,
                0,
                0,
                0x8000_0000,
                0xffff_ffff,
                0x1fff_ffff,
                0,
                0
            ]
        );
        let u6_writes = vec![(vec![0, 0], 1_i64), (vec![1, 3], 42)];
        let u6_words = codec_words(6, false, &[2, 4], &u6_writes);
        let u6_cells = packed_expected_cells(&[2, 4], &u6_writes);
        assert_eq!(u3_words.len(), 4, "[2,11] at 3 bits pads two words per row");
        assert_eq!(
            i63_words.len(),
            12,
            "[2,3] at 63 bits pads six words per row"
        );
        let zero_words = codec_words(3, false, &[0, 8], &[]);
        assert!(zero_words.is_empty(), "zero extents hold no words");
        let ordinal_reads = |cells: &[i64]| -> Vec<(i64, i64)> {
            cells
                .iter()
                .enumerate()
                .map(|(ordinal, value)| (i64::try_from(ordinal).expect("ordinal"), *value))
                .collect()
        };
        let coordinate_reads = |cells: &[i64], inner: i64| -> Vec<(Vec<i64>, i64)> {
            cells
                .iter()
                .enumerate()
                .map(|(ordinal, value)| {
                    let ordinal = i64::try_from(ordinal).expect("ordinal");
                    (vec![ordinal / inner, ordinal % inner], *value)
                })
                .collect()
        };
        let cases = [
            PackedWordsCase {
                name: "packed-u3-words-multi-row-padding",
                bits: 3,
                signed: false,
                dims: vec![2, 11],
                writes: u3_writes.clone(),
                legs: vec![WordsLeg {
                    image: u3_words,
                    dirty_masks: Some(vec![0, 0xffff_fffe, 0, 0xffff_fffe]),
                    reads: coordinate_reads(&u3_cells, 11),
                    ordinals: ordinal_reads(&u3_cells),
                }],
                mismatch: None,
            },
            PackedWordsCase {
                name: "packed-i63-words-crossing",
                bits: 63,
                signed: true,
                dims: vec![2, 3],
                writes: i63_writes.clone(),
                legs: vec![WordsLeg {
                    image: i63_words,
                    dirty_masks: None,
                    reads: coordinate_reads(&i63_cells, 3),
                    ordinals: ordinal_reads(&i63_cells),
                }],
                mismatch: None,
            },
            PackedWordsCase {
                name: "packed-u3-words-zero-extents",
                bits: 3,
                signed: false,
                dims: vec![0, 8],
                writes: Vec::new(),
                legs: vec![WordsLeg {
                    image: Vec::new(),
                    dirty_masks: None,
                    reads: Vec::new(),
                    ordinals: Vec::new(),
                }],
                mismatch: None,
            },
            PackedWordsCase {
                name: "packed-u6-words-recovery",
                bits: 6,
                signed: false,
                dims: vec![2, 4],
                writes: u6_writes.clone(),
                legs: vec![WordsLeg {
                    image: u6_words.clone(),
                    dirty_masks: None,
                    reads: coordinate_reads(&u6_cells, 4),
                    ordinals: ordinal_reads(&u6_cells),
                }],
                mismatch: Some(WordsMismatch {
                    short_dims: vec![1, 4],
                    reads: vec![(vec![0, 0], 1), (vec![1, 3], 42)],
                }),
            },
        ];
        for case in &cases {
            let (status, return_value, result) = run_packed_words_case(case);
            assert!(result.is_ok(), "interpreter outcome for {}", case.name);
            assert_eq!(
                return_value,
                Some(Value::Int(0)),
                "interpreter assertion result for {}",
                case.name
            );
            assert_eq!(status, 0, "JIT status for {}", case.name);
            assert_eq!(
                return_value,
                Some(Value::Int(i64::from(status))),
                "JIT and interpreter assertion result for {}",
                case.name
            );
        }

        // A deliberately wrong expectation fails on both engines: flipping one word
        // of the export image must reject the entry on the JIT and the interpreter.
        let mut wrong_words = u6_words;
        wrong_words[0] ^= 1;
        let wrong = PackedWordsCase {
            name: "packed-u6-words-wrong-expectations",
            bits: 6,
            signed: false,
            dims: vec![2, 4],
            writes: u6_writes,
            legs: vec![WordsLeg {
                image: wrong_words,
                dirty_masks: None,
                reads: coordinate_reads(&u6_cells, 4),
                ordinals: ordinal_reads(&u6_cells),
            }],
            mismatch: None,
        };
        let (status, return_value, result) = run_packed_words_case(&wrong);
        assert!(result.is_ok(), "interpreter outcome for wrong expectations");
        assert_eq!(status, 1, "JIT rejects the wrong word expectation");
        assert_eq!(
            return_value,
            Some(Value::Int(1)),
            "interpreter rejects the wrong word expectation"
        );
    }
}

/// The bridge's packed word and byte images: exports carry the snapshot's row-padded words in
/// both byte orders, imports build the same shared storage the codec does (zeroing multi-row
/// padding), zero extents cross as empty lists, and a word, byte or dim mismatch returns the
/// zero handle.
#[test]
fn packed_tensor_bridge_image_round_trips_the_shared_codec() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("packed-tensor-bridge-image-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        // SAFETY: fresh arena-owned lists and tensors belong to this run's registry.
        unsafe {
            let shape = |dims: &[i64]| {
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for dim in dims {
                    push_cell(arena, list, abi::TAG_INT as i32, *dim);
                }
                list
            };
            let word_list = |words: &[u32]| {
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for word in words {
                    push_cell(
                        arena,
                        list,
                        i32::try_from(abi::TAG_BITS + 2).expect("b32 tag"),
                        i64::from(*word),
                    );
                }
                list
            };
            let byte_list = |bytes: &[u8]| {
                let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for byte in bytes {
                    push_cell(
                        arena,
                        list,
                        i32::try_from(abi::TAG_BITS).expect("b8 tag"),
                        i64::from(*byte),
                    );
                }
                list
            };
            let words_of = |list: *mut List| {
                list_cells(arena, list)
                    .into_iter()
                    .map(|(tag, bits)| {
                        assert_eq!(
                            tag,
                            i32::try_from(abi::TAG_BITS + 2).expect("b32 tag"),
                            "a word export carries list<b32> cells"
                        );
                        u32::try_from(bits).expect("word payload")
                    })
                    .collect::<Vec<_>>()
            };
            let bytes_of = |list: *mut List| {
                list_cells(arena, list)
                    .into_iter()
                    .map(|(tag, bits)| {
                        assert_eq!(
                            tag,
                            i32::try_from(abi::TAG_BITS).expect("b8 tag"),
                            "a byte export carries list<b8> cells"
                        );
                        u8::try_from(bits).expect("byte payload")
                    })
                    .collect::<Vec<_>>()
            };
            // The shared codec's expected images for one shape and its row-major writes.
            let codec = |bits: u8, signed: bool, dims: &[i64], writes: &[(usize, i64)]| {
                let u64_dims: Vec<u64> = dims.iter().map(|dim| *dim as u64).collect();
                let storage = DenseStorage::packed_zeros(bits, signed, &u64_dims)
                    .expect("packed codec storage");
                let tensor = TensorValue::try_contiguous_typed(storage, dims.to_vec())
                    .expect("codec tensor");
                for (at, value) in writes {
                    tensor
                        .set_value_at(*at, Value::Int(*value))
                        .expect("codec store");
                }
                (
                    tensor
                        .data
                        .with_words_b32(|words| words.to_vec())
                        .expect("codec words"),
                    tensor
                        .data
                        .to_bytes_le_be(false)
                        .expect("codec little-endian bytes"),
                    tensor
                        .data
                        .to_bytes_le_be(true)
                        .expect("codec big-endian bytes"),
                )
            };
            let created = |dims: &[i64], bits: u8, signed: bool| {
                let code = device::packed_kind_code(bits, signed).expect("packed kind");
                let handle = tensor_create(arena, abi::TAG_INT as i32, 0, shape(dims), code);
                assert_ne!(handle, 0);
                handle
            };
            let stored = |dims: &[i64], handle: i64, at: usize, value: i64| {
                let mut remaining = at;
                let mut coordinates = vec![0_i64; dims.len()];
                for (coordinate, dim) in coordinates.iter_mut().zip(dims).rev() {
                    let extent = usize::try_from(*dim).expect("positive extent");
                    *coordinate = i64::try_from(remaining % extent).expect("coordinate");
                    remaining /= extent;
                }
                assert_eq!(remaining, 0, "ordinal inside the shape");
                let index = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for coordinate in coordinates {
                    push_cell(arena, index, abi::TAG_INT as i32, coordinate);
                }
                tensor_set(arena, handle, index, abi::TAG_INT as i32, value);
            };
            let storage_of = |handle: i64| {
                with_bridge(arena, |state| {
                    let tensor = lookup_tensor(arena, state, handle);
                    let tensor = tensor.borrow();
                    (
                        tensor.shape.clone(),
                        tensor
                            .data
                            .with_words_b32(|words| words.to_vec())
                            .expect("packed words"),
                    )
                })
            };

            // `u3` over two rows of 11 elements: each inner row is two words with 31 trailing
            // padding bits, so an import's normalization is visible in the exported image.
            let u3_dims = [2_i64, 11];
            let u3_writes = [(0_usize, 5_i64), (10, 7), (11, 2), (21, 4)];
            let u3 = created(&u3_dims, 3, false);
            for (at, value) in u3_writes {
                stored(&u3_dims, u3, at, value);
            }
            let (u3_words, u3_le, u3_be) = codec(3, false, &u3_dims, &u3_writes);
            assert_eq!(u3_words.len(), 4, "two padded rows of two words");
            assert_eq!(words_of(packed_tensor_to_words(arena, u3)), u3_words);
            assert_eq!(bytes_of(packed_tensor_to_bytes(arena, u3, 0)), u3_le);
            assert_eq!(bytes_of(packed_tensor_to_bytes(arena, u3, 1)), u3_be);
            // A dirty word image with every padding bit set imports to the codec's image.
            let mut dirty_words = u3_words.clone();
            for row in dirty_words.chunks_exact_mut(2) {
                row[1] |= !1_u32;
            }
            let u3_from_words =
                packed_tensor_from_words(arena, word_list(&dirty_words), shape(&u3_dims), 3, 0);
            assert_ne!(u3_from_words, 0);
            assert_eq!(
                storage_of(u3_from_words),
                (u3_dims.to_vec(), u3_words.clone())
            );
            assert_eq!(
                words_of(packed_tensor_to_words(arena, u3_from_words)),
                u3_words,
                "import zeroes the row padding"
            );
            // A dirty little-endian byte image imports to the same zeroed words.
            let dirty_le: Vec<u8> = dirty_words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            let u3_from_bytes =
                packed_tensor_from_bytes(arena, byte_list(&dirty_le), shape(&u3_dims), 3, 0, 0);
            assert_ne!(u3_from_bytes, 0);
            assert_eq!(
                storage_of(u3_from_bytes),
                (u3_dims.to_vec(), u3_words.clone())
            );
            assert_eq!(
                bytes_of(packed_tensor_to_bytes(arena, u3_from_bytes, 0)),
                u3_le,
                "import zeroes the row padding"
            );
            // The big-endian decoder reads the same words in the hinted order.
            let u3_from_be =
                packed_tensor_from_bytes(arena, byte_list(&u3_be), shape(&u3_dims), 3, 0, 1);
            assert_ne!(u3_from_be, 0);
            assert_eq!(storage_of(u3_from_be), (u3_dims.to_vec(), u3_words.clone()));
            assert_eq!(
                bytes_of(packed_tensor_to_bytes(arena, u3_from_be, 1)),
                u3_be
            );

            // `i63` over three rows of two elements: signed extrema survive both images.
            let i63_dims = [3_i64, 2];
            let i63_min = -4_611_686_018_427_387_904_i64;
            let i63_max = 4_611_686_018_427_387_903_i64;
            let i63_writes = [(0_usize, i63_min), (1, 0), (3, 1), (5, i63_max)];
            let i63 = created(&i63_dims, 63, true);
            for (at, value) in i63_writes {
                stored(&i63_dims, i63, at, value);
            }
            let (i63_words, i63_le, i63_be) = codec(63, true, &i63_dims, &i63_writes);
            assert_eq!(words_of(packed_tensor_to_words(arena, i63)), i63_words);
            assert_eq!(bytes_of(packed_tensor_to_bytes(arena, i63, 0)), i63_le);
            assert_eq!(bytes_of(packed_tensor_to_bytes(arena, i63, 1)), i63_be);
            let i63_round =
                packed_tensor_from_words(arena, word_list(&i63_words), shape(&i63_dims), 63, 1);
            assert_eq!(
                storage_of(i63_round),
                (i63_dims.to_vec(), i63_words.clone())
            );
            for (image, endian) in [(&i63_le, 0), (&i63_be, 1)] {
                let handle = packed_tensor_from_bytes(
                    arena,
                    byte_list(image),
                    shape(&i63_dims),
                    63,
                    1,
                    endian,
                );
                assert_ne!(handle, 0);
                assert_eq!(storage_of(handle), (i63_dims.to_vec(), i63_words.clone()));
            }

            // Zero extents export empty lists and import back to a real empty handle.
            let empty_dims = [0_i64, 8];
            let empty = created(&empty_dims, 3, false);
            let empty_words = packed_tensor_to_words(arena, empty);
            assert_eq!(words_of(empty_words), Vec::<u32>::new());
            assert_eq!(
                bytes_of(packed_tensor_to_bytes(arena, empty, 0)),
                Vec::<u8>::new()
            );
            let empty_round =
                packed_tensor_from_words(arena, empty_words, shape(&empty_dims), 3, 0);
            assert_ne!(empty_round, 0);
            assert_eq!(storage_of(empty_round), (empty_dims.to_vec(), Vec::new()));
            let empty_bytes_round =
                packed_tensor_from_bytes(arena, byte_list(&[]), shape(&empty_dims), 3, 0, 1);
            assert_ne!(empty_bytes_round, 0);
            assert_eq!(
                storage_of(empty_bytes_round),
                (empty_dims.to_vec(), Vec::new())
            );

            // A word, byte or dim mismatch returns the zero handle; nothing traps.
            assert_eq!(
                packed_tensor_from_words(arena, word_list(&u3_words[..3]), shape(&u3_dims), 3, 0),
                0
            );
            assert_eq!(
                packed_tensor_from_words(arena, word_list(&[0_u32; 5]), shape(&u3_dims), 3, 0),
                0
            );
            assert_eq!(
                packed_tensor_from_bytes(arena, byte_list(&u3_le[..15]), shape(&u3_dims), 3, 0, 0),
                0
            );
            assert_eq!(
                packed_tensor_from_words(arena, word_list(&u3_words), shape(&[2_i64, 10]), 3, 0),
                0,
                "a dim mismatch against the word count is recoverable"
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// The packed image imports end the run on a bad carrier and on a shape with no representable
/// packed layout, instead of returning the recoverable zero handle. Each case runs in a
/// subprocess of this test executable and the parent asserts the program-logic exit class and
/// the trap line.
#[test]
fn packed_tensor_bridge_image_traps_bad_carrier_and_unrepresentable_dim() {
    /// Re-exec selector: the parent spawns this test with the env var naming the case index.
    const TRAP_CASE: &str = "FABER_PACKED_IMAGE_TRAP_CASE";

    fn run_trap_case(selection: usize) {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            // SAFETY: run_program supplies its live arena to this entry.
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_host_tensors(
                Vec::new(),
                PathBuf::from("packed-tensor-image-trap-test"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let selection: usize = std::env::var(TRAP_CASE)
                .expect("trap case selector")
                .parse()
                .expect("trap case index");
            // SAFETY: fresh arena-owned lists belong to this run's registry.
            unsafe {
                let list = |cells: &[(i64, i64)]| {
                    let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    for (tag, bits) in cells {
                        push_cell(arena, list, i32::try_from(*tag).expect("cell tag"), *bits);
                    }
                    list
                };
                let shape = |dims: &[i64]| {
                    let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    for dim in dims {
                        push_cell(arena, list, abi::TAG_INT as i32, *dim);
                    }
                    list
                };
                match selection {
                    // One expected word, carried as an integer cell: a non-list<b32> word image.
                    0 => {
                        let words = list(&[(abi::TAG_INT, 0)]);
                        packed_tensor_from_words(arena, words, shape(&[1]), 3, 0);
                    }
                    // Four expected bytes, carried as integer cells: a non-list<b8> byte image.
                    1 => {
                        let bytes = list(&[
                            (abi::TAG_INT, 0),
                            (abi::TAG_INT, 0),
                            (abi::TAG_INT, 0),
                            (abi::TAG_INT, 0),
                        ]);
                        packed_tensor_from_bytes(arena, bytes, shape(&[1]), 3, 0, 0);
                    }
                    // Wrong count must not hide an invalid tag or payload.
                    2 => {
                        let words = list(&[(abi::TAG_INT, 0), (abi::TAG_BITS + 2, 0)]);
                        packed_tensor_from_words(arena, words, shape(&[1]), 3, 0);
                    }
                    3 => {
                        let bytes = list(&[(abi::TAG_INT, 0)]);
                        packed_tensor_from_bytes(arena, bytes, shape(&[1]), 3, 0, 0);
                    }
                    4 => {
                        let words = list(&[(abi::TAG_BITS + 2, -1), (abi::TAG_BITS + 2, 0)]);
                        packed_tensor_from_words(arena, words, shape(&[1]), 3, 0);
                    }
                    5 => {
                        let bytes = list(&[(abi::TAG_BITS, 256)]);
                        packed_tensor_from_bytes(arena, bytes, shape(&[1]), 3, 0, 0);
                    }
                    6 => {
                        let words = list(&[]);
                        packed_tensor_from_words(arena, words, shape(&[-1]), 3, 0);
                    }
                    7 => {
                        let bytes = list(&[]);
                        packed_tensor_from_bytes(
                            arena,
                            bytes,
                            list(&[(abi::TAG_BITS, 1)]),
                            3,
                            0,
                            0,
                        );
                    }
                    // A shape whose padded word count no u64 can hold: no packed layout exists.
                    _ => {
                        let words = list(&[]);
                        packed_tensor_from_words(arena, words, shape(&[i64::MAX, i64::MAX]), 3, 0);
                    }
                }
            }
            BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            0
        }
        // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("packed image case {selection} must trap, not return {status}");
    }

    if let Ok(selection) = std::env::var(TRAP_CASE) {
        run_trap_case(selection.parse::<usize>().expect("trap case index"));
    }
    let child_name = format!(
        "{}::packed_tensor_bridge_image_traps_bad_carrier_and_unrepresentable_dim",
        module_path!()
            .split_once("::")
            .expect("harness crate prefix")
            .1
    );
    let expected = [
        radix_runtime_contract::trap::trap_line("list<b32> element is not a word"),
        radix_runtime_contract::trap::trap_line("list<b8> element is not a byte"),
        radix_runtime_contract::trap::trap_line("list<b32> element is not a word"),
        radix_runtime_contract::trap::trap_line("list<b8> element is not a byte"),
        radix_runtime_contract::trap::trap_line("list<b32> element is not a word"),
        radix_runtime_contract::trap::trap_line("list<b8> element is not a byte"),
        radix_runtime_contract::trap::trap_line("size lift must be non-negative: -1"),
        radix_runtime_contract::trap::trap_line("tensor shape element is not integer"),
        radix_runtime_contract::trap::trap_line(ERR_ELEMENT_COUNT_OVERFLOW),
    ];
    for (index, expected_line) in expected.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", &child_name, "--nocapture"])
            .env(TRAP_CASE, index.to_string())
            .output()
            .expect("run packed image trap child");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(i32::from(radix_runtime_contract::trap::exit_class(
                radix_runtime_contract::trap::TrapKind::ProgramLogic
            ))),
            "case {index}: exit {}, stderr {stderr:?}",
            output.status
        );
        assert!(
            stderr.contains(expected_line),
            "case {index}: expected {expected_line:?}, stderr {stderr:?}"
        );
    }
}

#[test]
fn packed_tensor_bridge_image_symbols_shadow_runtime() {
    let bridge = bridge_symbols();
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge.iter().copied());
    for (name, expected) in [
        (
            device::PACKED_TENSOR_TO_WORDS.name,
            packed_tensor_to_words as *const u8,
        ),
        (
            device::PACKED_TENSOR_FROM_WORDS.name,
            packed_tensor_from_words as *const u8,
        ),
        (
            device::PACKED_TENSOR_TO_BYTES.name,
            packed_tensor_to_bytes as *const u8,
        ),
        (
            device::PACKED_TENSOR_FROM_BYTES.name,
            packed_tensor_from_bytes as *const u8,
        ),
        (device::TENSOR_FLATTEN.name, tensor_flatten as *const u8),
    ] {
        assert_eq!(
            bridge.iter().filter(|(key, _)| *key == name).count(),
            1,
            "{name}"
        );
        assert_eq!(
            symbols
                .iter()
                .rev()
                .find(|(key, _)| *key == name)
                .map(|(_, address)| *address),
            Some(expected),
            "{name}"
        );
    }
}
