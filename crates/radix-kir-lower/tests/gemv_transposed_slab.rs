//! A one-row product over a resident-transposed `[N, K]` weight, run per
//! workgroup share over partition-local storage: each partition's output
//! columns equal the unsplit run's columns bit for bit at one, two and four
//! partitions, and every partition states the split with the weight's row
//! slab as its read window.
//!
//! The emission is the shape a resident transpose leaves: the weight parameter
//! is transposed into a temp and the product reads that temp, so
//! [`product_operands`] resolves the right operand to the weight's own binding
//! as [`RightLayout::OutIn`]; the plan is one row by `K` times a transposed
//! `[N, K]`, the product class the GEMV lowering takes
//! (`product::build_classes` over the recipe). The product's output
//! column block is the transposed weight's row slab, so the split needs no new
//! slab axis; `M = 1` is what makes an output column block contiguous over the
//! output's own axis 0 (the whole output), which is why a larger `M` stays
//! whole (`First`).
//!
//! The inputs are integer-valued, so every partial sum is an exact integer
//! below 2^24 and the bits cannot depend on a fold order.

use radix_kir::{Determinism, KernelTier, Program, ScalarType, StageSpan, Target};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::KernelEmission;
use radix_kir_lower::kernel_plan::{
    MatMulDims, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy, SharedMemoryLayout,
};
use radix_kir_lower::product::RightLayout;
use radix_kir_lower::product_recipe::{ProductOperands, lower_product_kernel, product_operands};
use radix_kir_oracle::{Buffer, Memory, OracleError, run};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand, MirPlace, MirRuntimeCall,
    MirScalarLayout, MirStatement, MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind,
    MirType, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use std::collections::BTreeMap;

/// The row window parameter the split rewrites per partition.
const ROW_WINDOW: &str = "rows";

/// Rows per workgroup on [`Target::nvptx_sm80`]: the workgroup's 128 lanes
/// over the warp's 32-lane subgroups.
const ROWS_PER_GROUP: u64 = 4;

/// The output columns (the transposed weight's rows): 16 workgroups, which
/// divide evenly at two and four partitions.
const COLUMNS: u64 = 64;

/// The contracted width.
const WIDTH: u64 = 64;

/// The left operand (`x`), the transposed weight (`w`) and the output (`y`)
/// bindings, in signature order.
const X: u32 = 0;
const W: u32 = 1;
const Y: u32 = 2;

fn shared(name: &str) -> SharedMemoryLayout {
    SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 16,
        buffer_name: name.to_owned(),
    }
}

/// The plan a literal one-row product over a transposed weight carries.
fn transposed_plan(m: u64, transposed: bool) -> CollectionKernelPlan {
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: MatMulDims::Literal {
            m,
            k: WIDTH,
            n: COLUMNS,
        },
        m: 0,
        k: 0,
        n: 0,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: 16,
        workgroup_x: 16,
        workgroup_y: 16,
        shared_memory: MatMulSharedMemory {
            shared_a: shared("a"),
            shared_b: shared("b"),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: transposed,
        right_view: None,
    })
}

fn resource(
    binding: u32,
    local: MirLocalId,
    name: &str,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    element_count: u64,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: MirType::semantic(radix_types::TypeId(0)),
        element_count,
        source_local: Some(local),
        source_name: Some(name.to_owned()),
        reduced_projection: None,
        class_origin: None,
    }
}

/// `y ⇇ x ⋅ w.transpose()`: the resident transpose folded into the product's
/// group, exactly as the decomposition emits it. `m` rows of the left operand
/// and of the output, `COLUMNS` rows of the transposed weight.
fn emission(m: u64, transposed: bool) -> KernelEmission {
    let span = Default::default();
    let ty = MirType::semantic(radix_types::TypeId(0));
    let call = |destination: MirTempId, op: MirCollectionOp, args: Vec<MirOperand>| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty: ty,
            },
        },
        span,
    };
    let local = |id: u32| MirOperand::Place(MirPlace::local(MirLocalId(id.into())));
    // A resident transpose is a call into a temp; a plain right operand is the
    // bound resource itself.
    let (mut statements, right) = if transposed {
        (
            vec![call(
                MirTempId(0),
                MirCollectionOp::TensorTranspose,
                vec![local(W)],
            )],
            MirOperand::Temp(MirTempId(0)),
        )
    } else {
        (Vec::new(), local(W))
    };
    statements.push(call(
        MirTempId(1),
        MirCollectionOp::TensorMatMul,
        vec![local(X), right],
    ));
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(Y.into())),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                ty,
                span,
            },
        },
        span,
    });
    KernelEmission {
        function: MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        },
        signature: signature(m),
        types: None,
    }
}

fn signature(m: u64) -> MirKernelSignature {
    MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            X,
            MirLocalId(X.into()),
            "x",
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            m * WIDTH,
        ),
        extra_inputs: vec![resource(
            W,
            MirLocalId(W.into()),
            "w",
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            COLUMNS * WIDTH,
        )],
        output: resource(
            Y,
            MirLocalId(Y.into()),
            "y",
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            m * COLUMNS,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 16, y: 16, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    }
}

fn elems() -> BTreeMap<u32, ScalarType> {
    BTreeMap::from([
        (X, ScalarType::F32),
        (W, ScalarType::F32),
        (Y, ScalarType::F32),
    ])
}

/// The operands the recipe reads out of the emission and the plan.
fn operands(m: u64, transposed: bool) -> (ProductOperands, CollectionKernelPlan) {
    let plan = transposed_plan(m, transposed);
    let operands = product_operands(&emission(m, transposed), &plan)
        .expect("a one-row product over a transposed weight is a product recipe");
    assert_eq!(operands.left, X);
    assert_eq!(operands.right, W, "the transpose resolves to the weight");
    assert_eq!(operands.output, Y);
    assert_eq!(
        operands.layout,
        if transposed {
            RightLayout::OutIn
        } else {
            RightLayout::RowMajor
        },
        "a resident transpose is read out-major"
    );
    (operands, plan)
}

/// Build the class programs of the transposed one-row product, through the
/// recipe the CUDA image path takes.
fn transposed_programs() -> Vec<Program> {
    let (operands, plan) = operands(1, true);
    lower_product_kernel(
        "gemv_transposed",
        &plan,
        operands,
        None,
        &elems(),
        &Target::nvptx_sm80(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the one-row class lowers")
}

/// The one-row class states the split over the transposed weight's rows, with
/// the weight and the output as partition-local slabs.
#[test]
fn a_transposed_one_row_product_splits_over_the_weight_rows() {
    let programs = transposed_programs();
    let [program] = programs.as_slice() else {
        panic!("the one-row product is one class, got {}", programs.len());
    };
    let StageSpan::SplitWorkgroups {
        range,
        workgroups_per_unit,
        owned,
        reads,
    } = &program.stages[0].span
    else {
        panic!("the split span: {:?}", program.stages[0].span);
    };
    assert_eq!(range, ROW_WINDOW);
    assert_eq!(*workgroups_per_unit, 1);
    let [write] = owned.as_slice() else {
        panic!("one owned write, got {owned:?}");
    };
    assert_eq!(
        write.target,
        radix_kir::WriteTarget::Buffer("b2".to_owned())
    );
    // One unit owns one workgroup's four output columns.
    assert_eq!(
        write.bytes_per_unit.literal(),
        Ok(Some(ROWS_PER_GROUP * 4)),
        "four f32 output columns per workgroup"
    );
    assert_eq!(
        write.total_bytes.literal(),
        Ok(Some(COLUMNS * 4)),
        "the whole output column range"
    );
    let [read] = reads.as_slice() else {
        panic!("one read window, got {reads:?}");
    };
    assert_eq!(read.target, radix_kir::WriteTarget::Buffer("b1".to_owned()));
    let relative = read
        .relative
        .as_ref()
        .expect("the weight states a per-unit read window");
    // A unit reads its own four transposed weight rows: four rows of K f32.
    assert_eq!(
        relative.bytes_per_unit.literal(),
        Ok(Some(ROWS_PER_GROUP * WIDTH * 4))
    );
    assert_eq!(relative.before_bytes.literal(), Ok(Some(0)));
    assert_eq!(relative.after_bytes.literal(), Ok(Some(0)));
    // Both slabs reflect their origin words.
    let origins: Vec<&str> = program.stages[0]
        .params()
        .iter()
        .filter_map(|param| match param {
            radix_kir::Param::SlabOrigin { buffer } => Some(buffer.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        origins.contains(&"b1"),
        "the weight slab's origin: {origins:?}"
    );
    assert!(
        origins.contains(&"b2"),
        "the output slab's origin: {origins:?}"
    );
}

/// The negative: a one-row product over a plain `[K, N]` right operand keeps
/// `First` (the column body, not the row split).
#[test]
fn a_plain_one_row_product_keeps_first() {
    let (operands, plan) = operands(1, false);
    assert_eq!(operands.layout, RightLayout::RowMajor);
    let programs = lower_product_kernel(
        "gemv_plain",
        &plan,
        operands,
        None,
        &elems(),
        &Target::nvptx_sm80(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the plain one-row product lowers");
    for program in &programs {
        assert!(
            matches!(program.stages[0].span, StageSpan::First { .. }),
            "a non-transposed one-row product takes no split: {:?}",
            program.stages[0].span
        );
    }
}

/// The `M = 1` restriction: a multi-row product over the same transposed
/// weight takes the tile classes, which state no slab origin and stay whole.
#[test]
fn a_multi_row_transposed_product_stays_whole() {
    let (operands, plan) = operands(2, true);
    assert_eq!(operands.layout, RightLayout::OutIn);
    let programs = lower_product_kernel(
        "gemv_transposed_two_rows",
        &plan,
        operands,
        None,
        &elems(),
        &Target::nvptx_sm80(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the tile classes build");
    assert!(!programs.is_empty());
    for program in &programs {
        assert!(
            matches!(program.stages[0].span, StageSpan::First { .. }),
            "a multi-row product stays whole: {:?}",
            program.stages[0].span
        );
    }
}

// ---------------------------------------------------------------------------
// The executing oracle
// ---------------------------------------------------------------------------

/// Integer-valued f32 patterns: the weight stays in `[-5, 5]`, the vector in
/// `[-3, 3]`, so a row's sum stays below `64 * 15` and every partial is exact.
fn weight_of(row: u64, column: u64) -> f32 {
    (((row * 7 + column * 3) % 11) as i64 - 5) as f32
}

fn vector_of(column: u64) -> f32 {
    ((column % 7) as i64 - 3) as f32
}

fn weight_buffer(first_row: u64, rows: u64) -> Buffer {
    let mut values = Vec::with_capacity(usize::try_from(rows * WIDTH).expect("a small share"));
    for row in first_row..first_row + rows {
        for column in 0..WIDTH {
            values.push(weight_of(row, column));
        }
    }
    Buffer::from_f32(&values)
}

fn vector_buffer() -> Buffer {
    Buffer::from_f32(&(0..WIDTH).map(vector_of).collect::<Vec<_>>())
}

fn words(buffer: &Buffer) -> Vec<u32> {
    buffer
        .bytes()
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// The unsplit run: whole buffers, the origins unbound, the whole workgroup
/// range. Its output words are the reference.
fn unsplit(program: &Program) -> Result<Vec<u32>, OracleError> {
    let mut memory = Memory::new()
        .with_buffer("b0", vector_buffer())
        .with_buffer("b1", weight_buffer(0, COLUMNS))
        .with_buffer(
            "b2",
            Buffer::zeroed(
                ScalarType::F32,
                usize::try_from(COLUMNS).expect("a small width"),
            ),
        )
        .with_range(ROW_WINDOW, 0, u32::MAX);
    let execution = run(program, &mut memory)?;
    assert_eq!(execution.fault, None, "the whole run faults: {execution:?}");
    Ok(words(memory.buffer("b2").expect("the output")))
}

/// Run one partition: its workgroup window over the transposed weight's rows,
/// the whole vector, a weight slab holding only its own rows, an output slab
/// holding only its own columns, and the `[origin, stride]` words of both
/// slabs in elements.
fn run_share(
    program: &Program,
    (first_group, end_group): (u64, u64),
) -> Result<Vec<u32>, OracleError> {
    let first_row = first_group * ROWS_PER_GROUP;
    let owned = (end_group - first_group) * ROWS_PER_GROUP;
    let mut memory = Memory::new()
        .with_buffer("b0", vector_buffer())
        .with_buffer("b1", weight_buffer(first_row, owned))
        .with_buffer(
            "b2",
            Buffer::zeroed(
                ScalarType::F32,
                usize::try_from(owned).expect("a small share"),
            ),
        )
        .with_range(
            ROW_WINDOW,
            u32::try_from(first_group).expect("a small group"),
            u32::try_from(end_group).expect("a small group"),
        )
        .with_slab_origin("b1", first_row * WIDTH, 0)
        .with_slab_origin("b2", first_row, 0);
    let execution = run(program, &mut memory)?;
    assert_eq!(
        execution.fault, None,
        "share [{first_group}, {end_group}) faults: {:?}",
        execution.fault
    );
    Ok(words(memory.buffer("b2").expect("the output slab")))
}

/// `groups` split into `count` contiguous workgroup windows; `count` divides
/// `groups`, so every share owns whole rows.
fn shares(groups: u64, count: u64) -> Vec<(u64, u64)> {
    let share = groups / count;
    (0..count)
        .map(|index| (index * share, (index + 1) * share))
        .collect()
}

/// Run `partitions` workgroup shares over local storage and reassemble the
/// output by each share's own first column.
fn run_partitioned(program: &Program, partitions: u64) -> Result<Vec<u32>, OracleError> {
    let mut output = vec![0u32; usize::try_from(COLUMNS).expect("a small width")];
    for window in shares(COLUMNS / ROWS_PER_GROUP, partitions) {
        let share = run_share(program, window)?;
        let first = usize::try_from(window.0 * ROWS_PER_GROUP).expect("a small column");
        output[first..first + share.len()].copy_from_slice(&share);
    }
    Ok(output)
}

#[test]
fn a_transposed_product_per_workgroup_share_matches_the_unsplit_run_bit_for_bit() {
    let programs = transposed_programs();
    for program in &programs {
        let reference = unsplit(program).expect("the unsplit run");
        assert_eq!(
            reference.len(),
            usize::try_from(COLUMNS).expect("a small width")
        );
        assert!(
            reference.iter().any(|word| *word != 0),
            "the reference is not all zeroes: {reference:?}"
        );
        for partitions in [1u64, 2, 4] {
            let actual = run_partitioned(program, partitions).expect("the partitioned run");
            assert_eq!(
                actual, reference,
                "partitions={partitions}: the shares' columns differ from the unsplit run"
            );
        }
    }
}

/// The replica origin `[0, 0]` — what a partition that owns everything is
/// given — reproduces the unsplit run's bits exactly.
#[test]
fn the_replica_origin_reproduces_the_unsplit_bits() {
    let programs = transposed_programs();
    for program in &programs {
        let reference = unsplit(program).expect("the unsplit run");
        let mut memory = Memory::new()
            .with_buffer("b0", vector_buffer())
            .with_buffer("b1", weight_buffer(0, COLUMNS))
            .with_buffer(
                "b2",
                Buffer::zeroed(
                    ScalarType::F32,
                    usize::try_from(COLUMNS).expect("a small width"),
                ),
            )
            .with_range(ROW_WINDOW, 0, u32::MAX)
            .with_slab_origin("b1", 0, 0)
            .with_slab_origin("b2", 0, 0);
        let execution = run(program, &mut memory).expect("the replica-origin run");
        assert_eq!(execution.fault, None, "{execution:?}");
        let replica = words(memory.buffer("b2").expect("the output"));
        assert_eq!(replica, reference, "the [0, 0] origin changed the bits");
    }
}

/// A partition whose weight slab is shorter than the rows its window owns
/// reads past its own storage: the run names that partition's out-of-bounds
/// read rather than writing a wrong column, and a clean earlier partition is
/// unaffected.
#[test]
fn a_truncated_partition_slab_is_named_not_silently_wrong() {
    let programs = transposed_programs();
    let program = &programs[0];
    for (window, owned) in [((2u64, 4u64), 1u64), ((0, 1), 1)] {
        let first_row = window.0 * ROWS_PER_GROUP;
        let mut memory = Memory::new()
            .with_buffer("b0", vector_buffer())
            .with_buffer("b1", weight_buffer(first_row, owned))
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 64))
            .with_range(
                ROW_WINDOW,
                u32::try_from(window.0).expect("a small group"),
                u32::try_from(window.1).expect("a small group"),
            )
            .with_slab_origin("b1", first_row * WIDTH, 0)
            .with_slab_origin("b2", first_row, 0);
        let error =
            run(program, &mut memory).expect_err("a slab shorter than its window cannot be read");
        assert!(
            matches!(&error, OracleError::OutOfBounds { buffer, .. } if buffer == "b1"),
            "window {window:?}: the weight slab's read is named: {error:?}"
        );
    }
    // A clean partition over the same program still runs and writes its own
    // columns.
    let reference = unsplit(program).expect("the unsplit run");
    let share = run_share(program, (1, 2)).expect("the first share runs");
    assert_eq!(
        &share[..],
        &reference[4..8],
        "a clean share writes its own four columns"
    );
}
