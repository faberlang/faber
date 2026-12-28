//! A spanned lane grid over partition-local storage. The oracle holds only the
//! lane window's cells of each buffer, so a slab origin bound to a word other
//! than the partition's first global cell fails the run instead of reading
//! another partition's cells. Two and three partitions together write every
//! cell the unspanned launch writes, and the bytes agree.
//!
//! The kernel is hand-built MIR (one lane per cell of a 64-cell domain) lowered
//! by the product's own lane lowering; the oracle is the reference.

use radix_kir::{Determinism, KernelTier, Program, ScalarType, StageSpan, Target, WriteTarget};
use radix_kir_lower::lane::{
    LANE_WINDOW, LaneKernel, lower_lane_kernel, lower_spanned_lane_kernel,
};
use radix_kir_oracle::{Buffer, Memory, OracleError, Value, run};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirInterner,
    MirKernelBuiltin, MirKernelBuiltinInput, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, Primitive, TypeTable};

/// One lane per cell, and exactly one workgroup: the unspanned launch is the
/// domain itself, so no invocation lands outside it.
const CELLS: u64 = 64;

/// The input and output tensor parameters, and the lane builtin's parameter.
const INPUT: u32 = 0;
const OUTPUT: u32 = 1;
const LANE: u32 = 2;

/// `b1[lane] = b0[lane] * 3` over a `CELLS`-cell domain tensor: every cell is
/// written by its own lane, so the validator proves the lane stripe and the
/// stage splits its lanes over the partitions.
fn lower(spanned: bool) -> Program {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = types.primitive(Primitive::Int);
    let mir = MirType::semantic(int);
    let shape = types.intern_index(IndexExpr::Literal(CELLS));
    let tensor = types.tensor_with_shape(int, shape);
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let cell = |param| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(param)),
        projections: vec![MirProjection::ProvenIndex(lane.clone())],
    };
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: MirType::semantic(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(INPUT, tensor),
            param(OUTPUT, tensor),
            param(LANE, int),
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: cell(OUTPUT),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(cell(INPUT)),
                            rhs: MirOperand::Constant(MirConstant::Int(3)),
                        },
                        ty: mir,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local: u32, count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir,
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
            INPUT,
            CELLS,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            CELLS,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(LANE),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir,
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: CELLS,
            y: 1,
            z: 1,
        },
    };
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let kernel = LaneKernel {
        name: "k",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let lower = if spanned {
        lower_spanned_lane_kernel
    } else {
        lower_lane_kernel
    };
    lower(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

/// The whole input tensor: distinct cells so a mixed-up partition shows.
fn input() -> Vec<i64> {
    (0..CELLS).map(|cell| cell as i64 * 5 + 1).collect()
}

fn cells_of(buffer: &Buffer) -> Vec<i64> {
    (0..buffer.len())
        .map(|cell| match buffer.read(cell as i128).expect("a cell") {
            Value::Int(value) => i64::try_from(value).expect("an i64 cell"),
            other => panic!("an i64 cell, got {}", other.kind()),
        })
        .collect()
}

/// `lanes` split into `count` contiguous windows, the first ones one lane larger.
fn shares(lanes: u64, count: u64) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut start = 0u64;
    for index in 0..count {
        let share = lanes / count + u64::from(index < lanes % count);
        out.push((
            u32::try_from(start).expect("a small lane"),
            u32::try_from(start + share).expect("a small lane"),
        ));
        start += share;
    }
    out
}

/// Run one partition: its window, a whole input buffer and output storage holding only the
/// window's cells, with origins bound for both locally addressed buffers (the read-only input
/// addresses its whole buffer from cell 0, the written-only output its window's first cell).
fn run_window(
    program: &Program,
    values: &[i64],
    (first, end): (u32, u32),
    origin: u32,
) -> Result<Memory, OracleError> {
    let len = usize::try_from(end - first).expect("a small window");
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut memory = Memory::new()
        .with_range(LANE_WINDOW, first, end)
        .with_buffer("b0", Buffer::from_bytes(ScalarType::I64, bytes))
        .with_buffer("b1", Buffer::zeroed(ScalarType::I64, len))
        .with_slab_origin("b0", 0, 0)
        .with_slab_origin("b1", u64::from(origin), 0);
    let execution = run(program, &mut memory)?;
    assert_eq!(
        execution.fault, None,
        "window [{first}, {end}) faults: {:?}",
        execution.fault
    );
    Ok(memory)
}

/// Run `partitions` windows over local storage and reassemble both buffers by
/// each window's own first global cell.
fn run_partitions(
    program: &Program,
    values: &[i64],
    partitions: u64,
) -> Result<(Vec<i64>, Vec<i64>), OracleError> {
    let mut input = vec![0i64; CELLS as usize];
    let mut output = vec![0i64; CELLS as usize];
    for window in shares(CELLS, partitions) {
        let first = usize::try_from(window.0).expect("a small start");
        let memory = run_window(program, values, window, window.0)?;
        let local_in = cells_of(memory.buffer("b0").expect("the whole input"));
        let local_out = cells_of(memory.buffer("b1").expect("the output slab"));
        input.copy_from_slice(&local_in);
        output[first..first + local_out.len()].copy_from_slice(&local_out);
    }
    Ok((input, output))
}

#[test]
fn a_spanned_lane_grid_over_partition_local_storage_matches_the_unspanned_run() {
    let plain = lower(false);
    let spanned = lower(true);
    let params = spanned.stages[0].params();
    let blocks: Vec<_> = params
        .iter()
        .filter_map(|param| match param {
            radix_kir::Param::Constants { slots, .. } => Some(slots),
            _ => None,
        })
        .collect();
    assert_eq!(blocks.len(), 1);
    // A spanned grid binds an origin for every locally addressed buffer: the
    // read-only input as well as the written-only output (landed by "Reflect
    // read-only slab origins in spanned lane grids", PR 5589, which updated
    // the faber placement pins but missed this file).
    assert_eq!(
        blocks[0],
        &[
            radix_kir::param::ConstantSlot::Window(LANE_WINDOW.to_owned()),
            radix_kir::param::ConstantSlot::SlabOrigin {
                buffer: "b0".to_owned(),
            },
            radix_kir::param::ConstantSlot::SlabOrigin {
                buffer: "b1".to_owned(),
            },
        ]
    );
    assert!(!params.iter().any(|param| matches!(
        param,
        radix_kir::Param::Range { .. } | radix_kir::Param::SlabOrigin { .. }
    )));
    let StageSpan::SplitLanes {
        range,
        lanes,
        owned,
        reads,
    } = &spanned.stages[0].span
    else {
        panic!(
            "the spanned launch splits its lanes, got {:?}",
            spanned.stages[0].span
        );
    };
    assert_eq!(range, LANE_WINDOW);
    assert!(
        reads
            .iter()
            .any(|read| matches!(&read.target, WriteTarget::Buffer(_)) && read.relative.is_some()),
        "{reads:#?}"
    );
    assert_eq!(lanes.eval(&radix_kir::NamedExtents::new()), Ok(CELLS));
    // The output is the one owned slab the partitions write.
    let owned: Vec<&String> = owned
        .iter()
        .map(|write| match &write.target {
            WriteTarget::Buffer(name) => name,
            other => panic!("a buffer slab, got {other:?}"),
        })
        .collect();
    assert_eq!(owned, vec!["b1"]);

    let values = input();
    let mut whole = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                ScalarType::I64,
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ),
        )
        .with_buffer("b1", Buffer::zeroed(ScalarType::I64, CELLS as usize));
    let execution = run(&plain, &mut whole).expect("the oracle runs the unspanned launch");
    assert_eq!(execution.fault, None);
    let reference_in = cells_of(whole.buffer("b0").expect("the input"));
    let reference_out = cells_of(whole.buffer("b1").expect("the output"));
    assert_eq!(reference_in, values);
    let expected: Vec<i64> = values.iter().map(|value| value * 3).collect();
    assert_eq!(reference_out, expected);

    for partitions in [2u64, 3] {
        let (input, output) =
            run_partitions(&spanned, &values, partitions).expect("the oracle runs the partitions");
        assert_eq!(input, reference_in, "partitions = {partitions}: b0");
        assert_eq!(output, reference_out, "partitions = {partitions}: b1");
    }
}

#[test]
fn a_slab_origin_that_is_not_the_partitions_first_cell_is_refused() {
    let spanned = lower(true);
    let values = input();
    for (window, origin) in [((32, 64), 0), ((0, 32), 16)] {
        let error = run_window(&spanned, &values, window, origin)
            .expect_err("a local buffer refuses an index outside it");
        assert!(
            matches!(&error, OracleError::OutOfBounds { buffer, .. } if buffer == "b1"),
            "window {window:?} with origin {origin}: {error:?}"
        );
    }
}
