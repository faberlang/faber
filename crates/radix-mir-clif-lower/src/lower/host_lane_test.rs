//! Host lane launch lowering: sequential lane execution, capture snapshots, and object emission.

use super::*;
use radix_mir::{MirProvider, MirProviderKind};

/// One body for the host lane fixtures: it reads its lane parameter, updates the mutable
/// capture with `capture * 10 + lane + 1`, and returns vacuum, so the entry's capture spells
/// out the lane order it saw.
fn host_lane_body(integer: MirType, void: MirType, failable: bool) -> MirFunction {
    let binary = |id: u32, op, lhs: MirOperand, rhs: MirOperand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: integer,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: integer,
                mode: MirParamMode::MutRef,
                span: Span::default(),
            },
        ],
        locals: vec![integer_local(0, integer), integer_local(1, integer)],
        temps: (0..3)
            .map(|id| MirTemp {
                id: MirTempId(id),
                ty: integer,
                span: Span::default(),
            })
            .collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                binary(
                    0,
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Constant(MirConstant::Int(10)),
                ),
                binary(
                    1,
                    MirBinOp::Add,
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ),
                binary(
                    2,
                    MirBinOp::Add,
                    MirOperand::Temp(MirTempId(1)),
                    MirOperand::Constant(MirConstant::Int(1)),
                ),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(2))),
                            ty: integer,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: void,
        error_ty: failable.then_some(integer),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn host_lane_program(
    integer: MirType,
    void: MirType,
    extent: i64,
    capture: MirOperand,
) -> MirProgram {
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![integer_local(0, integer)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            ty: integer,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                                body: MirFunctionId(1),
                                captures: vec![MirHostLaneCaptureMode::MutRef],
                                min_parallel_lanes: 2,
                            }),
                            args: vec![MirOperand::Constant(MirConstant::Int(extent)), capture],
                            return_ty: void,
                        },
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    MirProgram {
        functions: vec![entry, host_lane_body(integer, void, false)],
    }
}

/// A program whose extent comes from the host argument list at run time: the entry reads
/// `processus::argv`, takes its length, and passes that local to the launch, so no constant
/// carries the extent.
fn host_lane_runtime_extent_program(
    integer: MirType,
    void: MirType,
    list: MirType,
    argv: radix_lexer::Symbol,
    processus: radix_lexer::Symbol,
    capture: MirOperand,
) -> MirProgram {
    let local = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            integer_local(0, integer),
            integer_local(1, list),
            integer_local(2, integer),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Provider(MirProvider {
                                kind: MirProviderKind::Kernel(radix_mir::KernelModule::Process),
                                module: vec![processus],
                                name: argv,
                            }),
                            args: Vec::new(),
                            return_ty: list,
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                            args: vec![local(1)],
                            return_ty: integer,
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                                body: MirFunctionId(1),
                                captures: vec![MirHostLaneCaptureMode::MutRef],
                                min_parallel_lanes: 2,
                            }),
                            args: vec![local(2), capture],
                            return_ty: void,
                        },
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(local(0))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    MirProgram {
        functions: vec![entry, host_lane_body(integer, void, false)],
    }
}

static RUNTIME_EXTENT: AtomicI64 = AtomicI64::new(0);

unsafe extern "C" fn runtime_extent_args(_arena: *const std::ffi::c_void) -> *mut std::ffi::c_void {
    // A non-null handle; the length stub below ignores its contents.
    1_usize as *mut std::ffi::c_void
}

unsafe extern "C" fn runtime_extent_len(
    _arena: *const std::ffi::c_void,
    _list: *mut std::ffi::c_void,
) -> i64 {
    RUNTIME_EXTENT.load(Ordering::Relaxed)
}

fn run_host_lane_runtime_image(extent: i64) -> [i64; 2] {
    let mut types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let list = MirType::semantic(types.array(integer.semantic_id()));
    let mut interner = Interner::new();
    let argv = interner.intern("argv");
    let processus = interner.intern("processus");
    let program = host_lane_runtime_extent_program(
        integer,
        void,
        list,
        argv,
        processus,
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
    );
    let structs = crate::StructMeta::default();
    let input = host_lane_input(&program, &types, &interner, &structs);
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (
            crate::abi::ENTRY_ARGS.name,
            runtime_extent_args as *const u8,
        ),
        (crate::abi::LIST_LEN.name, runtime_extent_len as *const u8),
    ];
    let jit = lower_program_jit_value(&input, &symbols).expect("runtime-extent image emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    RUNTIME_EXTENT.store(extent, Ordering::Relaxed);
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the value shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

fn host_lane_input<'a>(
    program: &'a MirProgram,
    types: &'a TypeTable,
    interner: &'a Interner,
    structs: &'a crate::StructMeta,
) -> ProgramInput<'a> {
    ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    }
}

fn run_host_lane_image(extent: i64) -> [i64; 2] {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let program = host_lane_program(
        integer,
        void,
        extent,
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
    );
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = host_lane_input(&program, &types, &interner, &structs);
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let jit = lower_program_jit_value(&input, &symbols).expect("host lane image emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the value shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

#[test]
fn host_lane_launch_runs_in_ascending_order_from_a_runtime_extent() {
    // Negative and zero extents run no lane; one lane leaves the first update.
    assert_eq!(run_host_lane_image(-4), [crate::abi::TAG_INT, 0]);
    assert_eq!(run_host_lane_image(0), [crate::abi::TAG_INT, 0]);
    assert_eq!(run_host_lane_image(1), [crate::abi::TAG_INT, 1]);
    // Three lanes accumulate 0 → 1 → 12 → 123, visible to the caller after the launch.
    assert_eq!(run_host_lane_image(3), [crate::abi::TAG_INT, 123]);
}

#[test]
fn host_lane_launch_emits_an_object_with_its_body() {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let program = host_lane_program(
        integer,
        void,
        3,
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
    );
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = host_lane_input(&program, &types, &interner, &structs);
    let bytes = lower_program(&input).expect("host lane object emits without declining");
    let symbol = b"faber_clif_fn_1";
    assert!(
        bytes.windows(symbol.len()).any(|window| window == symbol),
        "host lane body symbol absent from the object"
    );
}

#[test]
fn host_lane_launch_declines_a_projected_reference_capture() {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let projected = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    });
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let program = host_lane_program(integer, void, 3, projected);
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = host_lane_input(&program, &types, &interner, &structs);
    let decline = lower_program(&input).expect_err("projected capture must decline");
    assert_eq!(
        decline.slug,
        Some("clif_host_lane_projected_capture_not_yet")
    );
}

#[test]
fn host_lane_launch_declines_a_failable_body_by_name() {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let mut program = host_lane_program(
        integer,
        void,
        3,
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
    );
    program.functions[1] = host_lane_body(integer, void, true);
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = host_lane_input(&program, &types, &interner, &structs);
    let decline = lower_program(&input).expect_err("failable body must decline");
    assert_eq!(decline.slug, Some("clif_host_lane_failable_body_not_yet"));
}

#[test]
fn host_lane_launch_snapshots_an_owned_capture_before_the_first_lane() {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let local = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let body = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            owned_param(1, integer),
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: integer,
                mode: MirParamMode::MutRef,
                span: Span::default(),
            },
        ],
        locals: (0..3).map(|id| integer_local(id, integer)).collect(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: local(2),
                                rhs: local(1),
                            },
                            ty: integer,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            ty: integer,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![integer_local(0, integer)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                            ty: integer,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                                body: MirFunctionId(1),
                                captures: vec![
                                    MirHostLaneCaptureMode::Owned,
                                    MirHostLaneCaptureMode::MutRef,
                                ],
                                min_parallel_lanes: 2,
                            }),
                            args: vec![
                                MirOperand::Constant(MirConstant::Int(3)),
                                local(0),
                                local(0),
                            ],
                            return_ty: void,
                        },
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(local(0))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, body],
    };
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = host_lane_input(&program, &types, &interner, &structs);
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let jit = lower_program_jit_value(&input, &symbols).expect("owned capture image emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the value shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    // The owned capture stays 5 for every lane: 5→10→15→20. Re-reading it would give 40.
    assert_eq!(cell, [crate::abi::TAG_INT, 20]);
}
#[test]
fn host_lane_launch_reads_a_runtime_extent() {
    // The extent arrives through the runtime argv length, not a constant operand.
    assert_eq!(run_host_lane_runtime_image(-4), [crate::abi::TAG_INT, 0]);
    assert_eq!(run_host_lane_runtime_image(0), [crate::abi::TAG_INT, 0]);
    assert_eq!(run_host_lane_runtime_image(1), [crate::abi::TAG_INT, 1]);
    assert_eq!(run_host_lane_runtime_image(3), [crate::abi::TAG_INT, 123]);
}
