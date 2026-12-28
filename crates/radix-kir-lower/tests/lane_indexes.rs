//! Vector lane indexes and run-time shaped parameters in a lane kernel: an
//! index outside a vector's lanes is a bounds fault whatever its integer
//! width, and a parameter whose shape is a symbolic one-dimensional term still
//! lowers (a single-lane kernel needs no domain at all). The kernels are
//! hand-built MIR, lowered by the product's lane lowering.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::capability::{Feature, required};
use radix_kir::{Determinism, KernelTier, Stmt};
use radix_kir::{FAULT_FATAL_BOUNDS, ScalarType, Target};
use radix_kir_oracle::{Buffer, FaultKind, Memory, run};
use radix_mir::{
    MirBinOp, MirConstant, MirFunction, MirInterner, MirKernelBuiltin, MirKernelBuiltinInput,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind, MirWorkgroupSize, abi::RUNTIME_SHAPED_ELEMENT_COUNT,
};
use radix_types::{IndexExpr, Type as HostType};

fn has_bounds_fault(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Fault(record) => record.code == FAULT_FATAL_BOUNDS,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => has_bounds_fault(then_block) || has_bounds_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => has_bounds_fault(body),
        _ => false,
    })
}

const WIDTH: u64 = 4;

/// `out[0] = in[0][lane]`, the lane a constant operand.
fn read_lane(lane: MirOperand) -> radix_kir::Program {
    read_lane_on(lane, &Target::cranelift(), KernelTier::Default)
}

fn read_lane_on(lane: MirOperand, target: &Target, tier: KernelTier) -> radix_kir::Program {
    let mut types = Types::new();
    let int = types.int();
    let width = types.table.intern_index(IndexExpr::Literal(WIDTH));
    let vector = types.table.intern(HostType::Vector(int, width));
    let mut body = Body::new();
    let place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(INPUT)),
        projections: vec![
            MirProjection::Index(int_operand(0)),
            MirProjection::Index(lane),
        ],
    };
    body.copy(cell(OUTPUT, 0), int, MirOperand::Place(place));
    let in_tensor = types.tensor(vector);
    lower_kernel_on_tier(
        &mut types, in_tensor, CELLS, vector, int, body, target, tier,
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

#[test]
fn a_bounds_checked_vector_cell_index_needs_no_wide_carrier() {
    // `out[0] = in[t][0]` with `t` read from memory: the checker cannot bound
    // `t`, so the body bounds-checks the cell against the tensor's count. The
    // lane's scalar index `t * 4 + lane` is then exact in the signed word, and
    // a target without a wide carrier takes it.
    let mut types = Types::new();
    let int = types.int();
    let width = types.table.intern_index(IndexExpr::Literal(WIDTH));
    let vector = types.table.intern(HostType::Vector(int, width));
    let mut body = Body::new();
    let row = body.local(int);
    body.copy(
        MirPlace::local(MirLocalId(row)),
        int,
        cell_operand(OUTPUT, 0),
    );
    body.copy(
        cell(OUTPUT, 0),
        int,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(INPUT)),
            projections: vec![
                MirProjection::Index(MirOperand::Place(MirPlace::local(MirLocalId(row)))),
                MirProjection::Index(int_operand(0)),
            ],
        }),
    );
    let in_tensor = types.tensor(vector);
    let program = lower_kernel_on_tier(
        &mut types,
        in_tensor,
        CELLS,
        vector,
        int,
        body,
        &Target::metal(),
        KernelTier::Default,
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"));
    assert!(
        has_bounds_fault(&program.stages[0].kernel().unwrap().body),
        "the run-time row keeps its bounds check"
    );
    assert!(
        required(&program)
            .iter()
            .all(|requirement| requirement.feature != Feature::WideIntegerCarrier),
        "a bounds-checked vector cell index must fit the signed carrier: {:?}",
        required(&program)
    );
}

#[test]
fn a_runtime_rank_two_bounds_check_uses_the_dispatch_index_domain() {
    let mut types = Types::new();
    let int = types.int();
    let dim_a = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("rows")));
    let dim_b = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("cols")));
    let rank_two = types
        .table
        .intern_index(IndexExpr::Tuple(vec![dim_a, dim_b]));
    let rank_one = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("indices")));
    let input_tensor = types.table.tensor_with_shape(int, rank_two);
    let indices_tensor = types.table.tensor_with_shape(int, rank_one);
    let output_tensor = types.tensor(int);
    let mir_type = |ty| MirType::semantic(ty);
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir_type(ty),
        mode: MirParamMode::Owned,
        span: Default::default(),
    };
    let index_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::Index(int_operand(0))],
    };
    let input_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Place(index_place))],
    };
    let output_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(2)),
        projections: vec![MirProjection::Index(int_operand(0))],
    };
    let function = MirFunction {
        id: radix_mir::MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(0, input_tensor),
            param(1, indices_tensor),
            param(2, output_tensor),
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![radix_mir::MirBlock {
            id: radix_mir::MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: output_place,
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(input_place)),
                        ty: mir_type(int),
                        span: Default::default(),
                    },
                },
                span: Default::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty: mir_type(types.table.primitive(radix_types::Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    };
    let resource = |binding, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: radix_mir::MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir_type(int),
        element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
        ),
        extra_inputs: vec![resource(
            1,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            1,
        )],
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            2,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let checked_sites = radix_mir::checked_sites(&function, &types.table);
    let checked_slots: Vec<u32> = (0..u32::try_from(checked_sites.len()).unwrap())
        .map(|index| 100 + index)
        .collect();
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: "runtime_rank_two_index",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &checked_slots,
    };
    let program = radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect("the bounds-checked lane kernel lowers");
    assert!(has_bounds_fault(&program.stages[0].kernel().unwrap().body));
    let relaxed = radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Relaxed,
        Determinism::default(),
    )
    .expect("the relaxed GPU kernel lowers");
    assert!(has_bounds_fault(&relaxed.stages[0].kernel().unwrap().body));
    assert_eq!(
        program.stages, relaxed.stages,
        "non-unsafe tiers emit identical stages for this index-only body"
    );
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
    ] {
        let unchecked = radix_kir_lower::lane::lower_lane_kernel(
            &kernel,
            &target,
            KernelTier::Unsafe,
            Determinism::default(),
        )
        .unwrap_or_else(|error| panic!("unsafe lowering on {}: {error:?}", target.id.0));
        assert!(
            !unchecked
                .stages
                .iter()
                .filter_map(|stage| stage.kernel())
                .any(|kernel| has_bounds_fault(&kernel.body)),
            "unsafe GPU lowering omits fatal bounds checks for {:?}",
            target.kind
        );
    }
    let unchecked = radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Unsafe,
        Determinism::default(),
    )
    .expect("the unsafe GPU kernel lowers");
    let cpu_unsafe = radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Unsafe,
        Determinism::default(),
    )
    .expect("the unsafe CPU kernel lowers");
    let valid_memory = || {
        Memory::new()
            .with_buffer("b0", Buffer::zeroed(ScalarType::I64, 4))
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::I64, 0_i64.to_le_bytes().to_vec()),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::I64, CELLS as usize))
            .with_extent("b0", 0, 2)
            .with_extent("b0", 1, 2)
            .with_extent("b1", 0, 1)
    };
    let mut default_memory = valid_memory();
    let default_run = run(&program, &mut default_memory).expect("in-range default run");
    let default_output = default_memory.buffer("b2").unwrap().bytes().to_vec();
    let mut unsafe_memory = valid_memory();
    let unsafe_run = run(&unchecked, &mut unsafe_memory).expect("in-range unsafe run");
    let unsafe_output = unsafe_memory.buffer("b2").unwrap().bytes().to_vec();
    assert!(default_run.fault.is_none() && unsafe_run.fault.is_none());
    assert_eq!(default_output, unsafe_output);

    let cpu_execution = run(
        &cpu_unsafe,
        &mut Memory::new()
            .with_buffer("b0", Buffer::zeroed(ScalarType::I64, 4))
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::I64, 4_i64.to_le_bytes().to_vec()),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::I64, CELLS as usize))
            .with_extent("b0", 0, 2)
            .with_extent("b0", 1, 2)
            .with_extent("b1", 0, 1),
    );
    assert!(
        matches!(
            &cpu_execution,
            Err(radix_kir_oracle::OracleError::OutOfBounds {
                buffer,
                index: 4,
                len: 4,
            }) if buffer == "b0"
        ),
        "CPU/reference still detects the out-of-range access under unsafe: {cpu_execution:?}"
    );
    let execution = run(
        &program,
        &mut Memory::new()
            .with_buffer("b0", Buffer::zeroed(ScalarType::I64, 4))
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::I64, 4_i64.to_le_bytes().to_vec()),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::I64, CELLS as usize))
            .with_extent("b0", 0, 2)
            .with_extent("b0", 1, 2)
            .with_extent("b1", 0, 1),
    )
    .expect("the oracle runs the lowered bounds check");
    assert!(
        matches!(
            execution.fault.as_ref().map(|fault| &fault.kind),
            Some(FaultKind::Explicit { code, .. }) if *code == FAULT_FATAL_BOUNDS
        ),
        "the unproven index is still bounds-checked: {:?}",
        execution.fault
    );
    assert!(
        required(&program)
            .iter()
            .all(|requirement| requirement.feature != Feature::WideIntegerCarrier),
        "dispatch-checked extent product must fit the signed carrier: {:?}",
        required(&program)
    );
}

fn neighbour_row_lane_program(target: &Target) -> radix_kir::Program {
    let mut types = Types::new();
    let int = types.int();
    let rows = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("rows")));
    let cols = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("cols")));
    let shape = types.table.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let matrix = types.table.tensor_with_shape(int, shape);
    let mir_type = |ty| MirType::semantic(ty);
    let params = [0, 1].map(|local| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir_type(matrix),
        mode: MirParamMode::Owned,
        span: Default::default(),
    });
    let lane_param = MirParam {
        local: MirLocalId(2),
        name: None,
        ty: mir_type(int),
        mode: MirParamMode::Owned,
        span: Default::default(),
    };
    let local = |id| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty: mir_type(int),
        mutable: true,
        span: Default::default(),
    };
    let assign = |id, destination, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(destination)),
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty: mir_type(int),
                span: Default::default(),
            },
        },
        span: Default::default(),
    };
    let binary = |op, lhs, rhs| MirValueKind::Binary { op, lhs, rhs };
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(2)));
    let width = MirOperand::Place(MirPlace::local(MirLocalId(3)));
    let row = MirOperand::Place(MirPlace::local(MirLocalId(4)));
    let column = MirOperand::Place(MirPlace::local(MirLocalId(5)));
    let next_row = MirOperand::Place(MirPlace::local(MirLocalId(6)));
    let scaled_row = MirOperand::Place(MirPlace::local(MirLocalId(7)));
    let flat = MirOperand::Place(MirPlace::local(MirLocalId(8)));
    let statements = vec![
        assign(
            0,
            3,
            MirValueKind::TensorExtent {
                tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                axis: 1,
            },
        ),
        assign(1, 4, binary(MirBinOp::Div, lane.clone(), width.clone())),
        assign(2, 5, binary(MirBinOp::Mod, lane.clone(), width.clone())),
        assign(3, 6, binary(MirBinOp::Add, row, int_operand(1))),
        assign(4, 7, binary(MirBinOp::Mul, next_row, width)),
        assign(5, 8, binary(MirBinOp::Add, scaled_row, column)),
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(1)),
                    projections: vec![MirProjection::ProvenIndex(lane)],
                },
                value: MirValue {
                    id: MirValueId(6),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::Index(flat)],
                    })),
                    ty: mir_type(int),
                    span: Default::default(),
                },
            },
            span: Default::default(),
        },
    ];
    let function = MirFunction {
        id: radix_mir::MirFunctionId(0),
        source: None,
        name: None,
        params: vec![params[0].clone(), params[1].clone(), lane_param],
        locals: (3..=8).map(local).collect(),
        temps: Vec::new(),
        blocks: vec![radix_mir::MirBlock {
            id: radix_mir::MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty: mir_type(types.table.primitive(radix_types::Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    };
    let resource = |binding, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir_type(int),
        element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            1,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(2),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir_type(int),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: "neighbour_row_lane_index",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        target,
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_or_else(|error| panic!("neighbour-row kernel does not lower: {error:?}"))
}

#[test]
fn a_neighbour_row_lane_index_needs_no_wide_carrier() {
    // The `(lane / cols + 1) * cols + lane % cols` index is rebuilt by lane
    // simplification as `lane + cols`; the kernel stays admissible on both
    // device targets, neither of which supplies a wide integer carrier.
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = neighbour_row_lane_program(&target);
        assert!(
            required(&program)
                .iter()
                .all(|requirement| requirement.feature != Feature::WideIntegerCarrier),
            "neighbour-row index on {:?}: {:?}",
            target.kind,
            required(&program)
        );
    }
}

fn int_operand(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

fn fault_of(program: &radix_kir::Program) -> Option<FaultKind> {
    let cells = usize::try_from(CELLS * WIDTH).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::zeroed(ScalarType::I64, cells))
        .with_buffer(
            "b1",
            Buffer::zeroed(ScalarType::I64, usize::try_from(CELLS).unwrap()),
        );
    run(program, &mut memory)
        .expect("the oracle runs")
        .fault
        .map(|report| report.kind)
}

fn is_bounds(fault: &Option<FaultKind>) -> bool {
    matches!(
        fault,
        Some(FaultKind::Explicit { code, .. }) if *code == FAULT_FATAL_BOUNDS
    )
}

fn flattened_index_read(proven: bool, temp_index: bool) -> radix_kir::Program {
    let mut types = Types::new();
    let int = types.int();
    let data_shape = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("data")));
    let index_shape = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("indices")));
    let data_ty = types.table.tensor_with_shape(int, data_shape);
    let index_ty = types.table.tensor_with_shape(int, index_shape);
    let output_ty = types.tensor(int);
    let mir_type = |ty| MirType::semantic(ty);
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir_type(ty),
        mode: MirParamMode::Owned,
        span: Default::default(),
    };
    let index_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::Index(int_operand(0))],
    };
    let index = if temp_index {
        MirOperand::Temp(radix_mir::MirTempId(2))
    } else {
        MirOperand::Value(MirValueId(1))
    };
    let data_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![if proven {
            MirProjection::ProvenIndex(index)
        } else {
            MirProjection::Index(index)
        }],
    };
    let local = |id| radix_mir::MirLocal {
        id: MirLocalId(id),
        name: None,
        ty: mir_type(int),
        mutable: true,
        span: Default::default(),
    };
    let (locals, temps, statements) = if temp_index {
        let assign = |id, place, kind| MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(id),
                    kind,
                    ty: mir_type(int),
                    span: Default::default(),
                },
            },
            span: Default::default(),
        };
        (
            Vec::new(),
            (0..3)
                .map(|id| radix_mir::MirTemp {
                    id: radix_mir::MirTempId(id),
                    ty: mir_type(int),
                    span: Default::default(),
                })
                .collect(),
            vec![
                assign(
                    0,
                    MirPlace::temp(radix_mir::MirTempId(0)),
                    MirValueKind::Operand(MirOperand::Place(index_place.clone())),
                ),
                assign(
                    1,
                    MirPlace::temp(radix_mir::MirTempId(1)),
                    MirValueKind::Binary {
                        op: radix_mir::MirBinOp::Mul,
                        lhs: MirOperand::Temp(radix_mir::MirTempId(0)),
                        rhs: int_operand(2),
                    },
                ),
                assign(
                    2,
                    MirPlace::temp(radix_mir::MirTempId(2)),
                    MirValueKind::Binary {
                        op: radix_mir::MirBinOp::Add,
                        lhs: MirOperand::Temp(radix_mir::MirTempId(1)),
                        rhs: int_operand(1),
                    },
                ),
                assign(
                    3,
                    cell(2, 0),
                    MirValueKind::Operand(MirOperand::Place(data_place)),
                ),
            ],
        )
    } else {
        (
            vec![local(3), local(4)],
            Vec::new(),
            vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(3)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: radix_mir::MirBinOp::Mul,
                                lhs: MirOperand::Place(index_place),
                                rhs: int_operand(2),
                            },
                            ty: mir_type(int),
                            span: Default::default(),
                        },
                    },
                    span: Default::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(4)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: radix_mir::MirBinOp::Add,
                                lhs: MirOperand::Value(MirValueId(0)),
                                rhs: int_operand(1),
                            },
                            ty: mir_type(int),
                            span: Default::default(),
                        },
                    },
                    span: Default::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: cell(2, 0),
                        value: MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Operand(MirOperand::Place(data_place)),
                            ty: mir_type(int),
                            span: Default::default(),
                        },
                    },
                    span: Default::default(),
                },
            ],
        )
    };
    let function = MirFunction {
        id: radix_mir::MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, data_ty), param(1, index_ty), param(2, output_ty)],
        locals,
        temps,
        blocks: vec![radix_mir::MirBlock {
            id: radix_mir::MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty: mir_type(types.table.primitive(radix_types::Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    };
    let resource = |binding, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: radix_mir::MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir_type(int),
        element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
        ),
        extra_inputs: vec![resource(
            1,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            1,
        )],
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            2,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let checked_sites = radix_mir::checked_sites(&function, &types.table);
    let checked_slots = (0..u32::try_from(checked_sites.len()).unwrap())
        .map(|index| 100 + index)
        .collect::<Vec<_>>();
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: "checked_flattened_index_read",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &checked_slots,
    };
    radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect("the checked flattened lane kernel lowers")
}

fn symbolic_grid_proven_flattened_index_read() -> radix_kir::Program {
    let mut types = Types::new();
    let int = types.int();
    let data_shape = types
        .table
        .intern_index(IndexExpr::Param(types.interner.intern("data")));
    let data_ty = types.table.tensor_with_shape(int, data_shape);
    let output_ty = types.tensor(int);
    let mir_type = |ty| MirType::semantic(ty);
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir_type(ty),
        mode: MirParamMode::Owned,
        span: Default::default(),
    };
    let assign = |id, place, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty: mir_type(int),
                span: Default::default(),
            },
        },
        span: Default::default(),
    };
    let function = MirFunction {
        id: radix_mir::MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, data_ty), param(1, output_ty), param(2, int)],
        locals: Vec::new(),
        temps: (0..4)
            .map(|id| radix_mir::MirTemp {
                id: radix_mir::MirTempId(id),
                ty: mir_type(int),
                span: Default::default(),
            })
            .collect(),
        blocks: vec![radix_mir::MirBlock {
            id: radix_mir::MirBlockId(0),
            statements: vec![
                assign(
                    0,
                    MirPlace::temp(radix_mir::MirTempId(0)),
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                ),
                assign(
                    1,
                    MirPlace::temp(radix_mir::MirTempId(1)),
                    MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        axis: 0,
                    },
                ),
                assign(
                    2,
                    MirPlace::temp(radix_mir::MirTempId(2)),
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Temp(radix_mir::MirTempId(0)),
                        rhs: MirOperand::Temp(radix_mir::MirTempId(1)),
                    },
                ),
                assign(
                    3,
                    MirPlace::temp(radix_mir::MirTempId(3)),
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Temp(radix_mir::MirTempId(2)),
                        rhs: int_operand(1),
                    },
                ),
                assign(
                    4,
                    cell(1, 0),
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::ProvenIndex(MirOperand::Temp(
                            radix_mir::MirTempId(3),
                        ))],
                    })),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty: mir_type(types.table.primitive(radix_types::Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    };
    let resource = |binding, role, access, local, count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir_type(int),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
            RUNTIME_SHAPED_ELEMENT_COUNT,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            1,
            CELLS,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(2),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir_type(int),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let checked_sites = radix_mir::checked_sites(&function, &types.table);
    let checked_slots = (0..u32::try_from(checked_sites.len()).unwrap())
        .map(|index| 100 + index)
        .collect::<Vec<_>>();
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: "symbolic_grid_proven_flattened_index",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &checked_slots,
    };
    radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect("the symbolic-grid proven flattened-index kernel lowers")
}

#[test]
fn symbolic_grid_proven_flattened_temp_chain_wraps_pure_atom_products() {
    let program = symbolic_grid_proven_flattened_index_read();
    let body = &program.stages[0].kernel().unwrap().body;
    assert!(
        format!("{body:#?}").contains("WrapMul"),
        "the pure-atom product in the proven temp chain is wrapped: {body:#?}"
    );
    assert!(
        required(&program)
            .iter()
            .all(|requirement| requirement.feature != Feature::WideIntegerCarrier),
        "symbolic-grid proven indexing needs no wide carrier: {:?}; {body:#?}",
        required(&program)
    );
}

#[test]
fn checked_flattened_rank_two_offset_admits_safe_signed_products_and_faults_overflow() {
    // Lane lowering currently refuses a MIR read through multiple tensor
    // projections, so exercise its already-flattened `i * cols + k` offset.
    let program = flattened_index_read(false, false);
    let body = &program.stages[0].kernel().unwrap().body;
    assert!(
        has_bounds_fault(body),
        "the read retains its bounds checks: {body:#?}"
    );
    assert!(
        required(&program)
            .iter()
            .all(|requirement| requirement.feature != Feature::WideIntegerCarrier),
        "the checked rank-two offset is admitted: {:?}; {body:#?}",
        required(&program)
    );

    let data_bytes = [10_i64, 20, 30, 40]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect::<Vec<_>>();
    let mut valid_memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(ScalarType::I64, data_bytes.clone()),
        )
        .with_buffer(
            "b1",
            Buffer::from_bytes(ScalarType::I64, 1_i64.to_le_bytes().to_vec()),
        )
        .with_buffer("b2", Buffer::zeroed(ScalarType::I64, CELLS as usize))
        .with_extent("b0", 0, 4)
        .with_extent("b1", 0, 1);
    let valid = run(&program, &mut valid_memory).expect("in-range flattened read runs");
    assert!(
        valid.fault.is_none(),
        "in-range read faulted: {:?}",
        valid.fault
    );
    assert_eq!(
        i64::from_le_bytes(
            valid_memory.buffer("b2").unwrap().bytes()[..8]
                .try_into()
                .unwrap()
        ),
        40
    );

    let mut overflow_memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::I64, data_bytes))
        .with_buffer(
            "b1",
            Buffer::from_bytes(ScalarType::I64, i64::MAX.to_le_bytes().to_vec()),
        )
        .with_buffer("b2", Buffer::zeroed(ScalarType::I64, CELLS as usize))
        .with_extent("b0", 0, 4)
        .with_extent("b1", 0, 1);
    let overflow = run(&program, &mut overflow_memory).expect("overflow index run completes");
    assert!(
        matches!(
            overflow.fault.as_ref().map(|fault| &fault.kind),
            Some(FaultKind::Explicit { code, .. }) if *code == FAULT_FATAL_BOUNDS
        ),
        "the exact out-of-range flat index takes the bounds fault: {:?}",
        overflow.fault
    );
}

#[test]
fn proven_variable_index_keeps_its_existing_kir_and_output() {
    let checked = flattened_index_read(false, false);
    let proven = flattened_index_read(true, false);
    let checked_body = &checked.stages[0].kernel().unwrap().body;
    let proven_body = &proven.stages[0].kernel().unwrap().body;
    let let_ids = |body: &[Stmt]| {
        body.iter()
            .filter_map(|stmt| match stmt {
                Stmt::Let { var, .. } => Some(*var),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(let_ids(checked_body), let_ids(proven_body));
    assert!(
        !format!("{proven_body:#?}").contains("WrapMul"),
        "a Var index does not enter placeholder lowering"
    );

    let make_memory = || {
        Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(
                    ScalarType::I64,
                    [10_i64, 20, 30, 40]
                        .into_iter()
                        .flat_map(i64::to_le_bytes)
                        .collect(),
                ),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::I64, 1_i64.to_le_bytes().to_vec()),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::I64, CELLS as usize))
            .with_extent("b0", 0, 4)
            .with_extent("b1", 0, 1)
    };
    let mut checked_memory = make_memory();
    let checked_output = run(&checked, &mut checked_memory).expect("checked variant runs");
    let mut proven_memory = make_memory();
    let proven_output = run(&proven, &mut proven_memory).expect("proven variant runs");
    assert_eq!(checked_output.fault, proven_output.fault);
    assert_eq!(
        checked_memory.buffer("b2").unwrap().bytes(),
        proven_memory.buffer("b2").unwrap().bytes(),
        "the proven lowering preserves the reference result"
    );
}

#[test]
fn proven_temp_chain_lowers_and_preserves_the_flattened_read() {
    let program = flattened_index_read(true, true);
    let body = &program.stages[0].kernel().unwrap().body;
    assert!(
        required(&program)
            .iter()
            .all(|requirement| requirement.feature != Feature::WideIntegerCarrier),
        "the checker-proven temp chain is admitted: {:?}; {body:#?}",
        required(&program)
    );
    assert!(format!("{body:#?}").contains("WrapMul"));
    assert!(format!("{body:#?}").contains("WrapAdd"));

    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                ScalarType::I64,
                [10_i64, 20, 30, 40]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            ),
        )
        .with_buffer(
            "b1",
            Buffer::from_bytes(ScalarType::I64, 1_i64.to_le_bytes().to_vec()),
        )
        .with_buffer("b2", Buffer::zeroed(ScalarType::I64, CELLS as usize))
        .with_extent("b0", 0, 4)
        .with_extent("b1", 0, 1);
    let output = run(&program, &mut memory).expect("temp-backed index runs on the oracle");
    assert!(
        output.fault.is_none(),
        "unexpected bounds fault: {:?}",
        output.fault
    );
    assert_eq!(
        i64::from_le_bytes(
            memory.buffer("b2").unwrap().bytes()[..8]
                .try_into()
                .unwrap()
        ),
        40
    );
}

#[test]
fn unsafe_gpu_lowering_drops_dynamic_vector_lane_checks_but_cpu_keeps_them() {
    let dynamic_lane = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(INPUT)),
        projections: vec![
            MirProjection::Index(int_operand(0)),
            MirProjection::Index(int_operand(1)),
        ],
    });
    let metal = Target::metal();
    let default = read_lane_on(dynamic_lane.clone(), &metal, KernelTier::Default);
    assert!(has_bounds_fault(&default.stages[0].kernel().unwrap().body));
    let unsafe_gpu = read_lane_on(dynamic_lane.clone(), &metal, KernelTier::Unsafe);
    assert!(!has_bounds_fault(
        &unsafe_gpu.stages[0].kernel().unwrap().body
    ));
    let unsafe_cpu = read_lane_on(dynamic_lane, &Target::cranelift(), KernelTier::Unsafe);
    assert!(has_bounds_fault(
        &unsafe_cpu.stages[0].kernel().unwrap().body
    ));
}

#[test]
fn a_lane_in_range_reads_clean() {
    assert_eq!(fault_of(&read_lane(int_operand(3))), None);
}

#[test]
fn a_negative_or_large_signed_lane_is_a_bounds_fault() {
    for lane in [-1, 4, i64::MAX] {
        let fault = fault_of(&read_lane(int_operand(lane)));
        assert!(is_bounds(&fault), "lane {lane}: {fault:?}");
    }
}

#[test]
fn an_unsigned_lane_past_the_signed_range_is_a_bounds_fault() {
    for lane in [1u64 << 63, u64::MAX] {
        let fault = fault_of(&read_lane(MirOperand::Constant(MirConstant::UInt(lane))));
        assert!(is_bounds(&fault), "lane {lane}: {fault:?}");
    }
}

/// `out[0] = in[0]` over an input whose shape is the symbolic one-dimensional
/// term `n`: its element count is known only at the call.
fn copy_first(target: &Target, shape: impl FnOnce(&mut Types) -> IndexExpr) -> radix_kir::Program {
    let mut types = Types::new();
    let int = types.int();
    let shape = shape(&mut types);
    let shape = types.table.intern_index(shape);
    let in_tensor = types.table.tensor_with_shape(int, shape);
    let mut body = Body::new();
    body.copy(cell(OUTPUT, 0), int, cell_operand(INPUT, 0));
    lower_kernel_on(
        &mut types,
        in_tensor,
        RUNTIME_SHAPED_ELEMENT_COUNT,
        int,
        int,
        body,
        target,
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

#[test]
fn a_single_lane_kernel_ignores_the_domain_of_a_symbolic_shape() {
    let shapes: [fn(&mut Types) -> IndexExpr; 2] = [
        |types| IndexExpr::Param(types.interner.intern("n")),
        |_| IndexExpr::LengthRange {
            min: 1,
            max: None,
            inclusive: true,
        },
    ];
    for target in [Target::cranelift(), Target::metal()] {
        for shape in shapes {
            copy_first(&target, shape);
        }
    }
}

/// The reported routed-MoE gather shape: a table cell converted into a bounded
/// saturating ranged integer feeds a dynamic tensor gather. The local clamps
/// into `0 ‥= 7` at its store, so every input lands on a real cell, and the
/// program validates and prints for Metal without hardware.
#[test]
fn a_ranged_saturating_index_gathers_in_range_and_validates_for_metal() {
    use radix_kir::validate;
    use radix_types::{IntPolicy, NumericWidth::I32};

    let mut types = Types::new();
    let int = types.int();
    let ranged = types.table.intern(HostType::RangedInt {
        policy: IntPolicy::Saturating,
        width: I32,
        lo: 0,
        hi: 7,
    });
    let mut body = Body::new();
    let e = body.local(ranged);
    body.store_convert(
        MirPlace::local(MirLocalId(e)),
        cell_operand(INPUT, 0),
        int,
        ranged,
    );
    body.copy(
        cell(OUTPUT, 0),
        int,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(INPUT)),
            projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
                MirLocalId(e),
            )))],
        }),
    );

    let in_tensor = types.tensor(int);
    let program = lower_kernel_on(
        &mut types,
        in_tensor,
        CELLS,
        int,
        int,
        body,
        &Target::metal(),
    )
    .expect("lowering a ranged saturating dynamic gather");
    // The gather is `INPUT[clamp(INPUT[0])]`, so cell 0 carries the index and
    // the expected output is the cell at the clamped position.
    for index in [-5, 0, 3, 7, 100] {
        let mut input = [40i64, 41, 42, 43, 44, 45, 46, 47];
        input[0] = index;
        let clamped = index.clamp(0, 7);
        let want = input[usize::try_from(clamped).unwrap()];
        let outcome = run_program(&program, ScalarType::I64, &input, ScalarType::I64);
        assert_eq!(outcome.fault, None, "index {index}");
        assert_eq!(outcome.out[0], want, "index {index}");
    }

    validate(&program, &Target::metal())
        .unwrap_or_else(|error| panic!("Metal validation: {error:?}"));
}

/// The broader trapping form of the routed-MoE gather: the table cell stored
/// into a trapping ranged cell feeds the dynamic gather. The store's range
/// guard faults when the loaded id leaves `0 ‥= 7`, so the gather only ever
/// runs on a proven lane instead of clamping. Both the CPU host and Metal
/// lower the guard, and the program validates and prints for Metal without
/// hardware.
#[test]
fn a_ranged_trapping_index_gathers_in_range_and_faults_outside() {
    use radix_kir::validate;
    use radix_types::{IntPolicy, NumericWidth::I32};

    for target in [Target::cranelift(), Target::metal()] {
        let mut types = Types::new();
        let int = types.int();
        let ranged = types.table.intern(HostType::RangedInt {
            policy: IntPolicy::Trapping,
            width: I32,
            lo: 0,
            hi: 7,
        });
        let mut body = Body::new();
        let e = body.local(ranged);
        body.store_convert(
            MirPlace::local(MirLocalId(e)),
            cell_operand(INPUT, 0),
            int,
            ranged,
        );
        body.copy(
            cell(OUTPUT, 0),
            int,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(INPUT)),
                projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
                    MirLocalId(e),
                )))],
            }),
        );

        let in_tensor = types.tensor(int);
        let program = lower_kernel_on(&mut types, in_tensor, CELLS, int, int, body, &target)
            .unwrap_or_else(|error| panic!("lowering a ranged trapping dynamic gather: {error:?}"));
        // The gather is `INPUT[INPUT[0]]`: cell 0 carries the index, an
        // in-range index reads that cell, and one outside the declared range
        // faults at the store's guard before the gather runs.
        for index in [0, 3, 7] {
            let mut input = [40i64, 41, 42, 43, 44, 45, 46, 47];
            input[0] = index;
            let outcome = run_program(&program, ScalarType::I64, &input, ScalarType::I64);
            assert_eq!(outcome.fault, None, "{target:?} index {index}");
            assert_eq!(
                outcome.out[0],
                input[usize::try_from(index).unwrap()],
                "{target:?} index {index}"
            );
        }
        for index in [-5, 8, 100] {
            let mut input = [40i64, 41, 42, 43, 44, 45, 46, 47];
            input[0] = index;
            let outcome = run_program(&program, ScalarType::I64, &input, ScalarType::I64);
            assert!(
                outcome.fault.is_some(),
                "{target:?} index {index}: {outcome:?}"
            );
        }

        if target == Target::metal() {
            validate(&program, &target)
                .unwrap_or_else(|error| panic!("Metal validation: {error:?}"));
        }
    }
}
