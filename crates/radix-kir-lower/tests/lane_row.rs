//! A lane that writes all six columns of its own row in straight-line code, in
//! no particular arrangement, is one disjoint stripe per lane: the spanned
//! lowering states a [`StageSpan::SplitLanes`] over the domain's lanes with the
//! stripe's bytes per lane, so the dispatcher splits the lanes instead of
//! running them all on the first partition. A seventh store past the row is not
//! that stripe, so the same body falls back to the first partition.
//!
//! The kernel is hand-built MIR (one lane per row of a 64-row domain) lowered by
//! the product's own lane lowering.

mod common;

use common::mir_kernel::{Body, Types, cell_operand, int, mir, temp};
use radix_kir::{Determinism, KernelTier, Program, Size, StageSpan, Target, WriteTarget};
use radix_kir_lower::lane::{
    LANE_WINDOW, LaneKernel, lower_lane_kernel, lower_spanned_lane_kernel,
};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirFunction, MirFunctionId, MirInterner, MirKernelBuiltin,
    MirKernelBuiltinInput, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand,
    MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirTempId, MirTerminator,
    MirTerminatorKind, MirValidationContext, MirWorkgroupSize,
};
use radix_types::{IndexExpr, Primitive};

/// One lane per row.
const ROWS: u64 = 64;

/// The columns of a lane's own row.
const COLUMNS: i64 = 6;

/// The element width of the `i64` cells: one column is eight bytes.
const COLUMN_BYTES: u64 = 8;

const INPUT: u32 = 0;
const OUTPUT: u32 = 1;
const LANE: u32 = 2;

fn temp_place(id: u32) -> MirPlace {
    MirPlace::temp(MirTempId(id))
}

/// Cell `index` of the output row, an index the body has already proven in
/// range: the lane's own row, at a constant column.
fn out_cell(index: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
        projections: vec![MirProjection::ProvenIndex(temp(index))],
    }
}

/// Lower a lane grid writing `stores` columns of its own six-column row, in
/// straight-line code. `spanned` selects the spanned lowering.
fn lower(spanned: bool, stores: i64, tiled: bool) -> Program {
    let mut types = Types::new();
    let int_ty = types.int();
    let input_axis =
        types
            .table
            .intern_index(IndexExpr::Literal(if tiled { ROWS * 16 } else { ROWS }));
    let output_axis = types
        .table
        .intern_index(IndexExpr::Literal(ROWS * u64::try_from(COLUMNS).unwrap()));
    let input_tensor = types.table.tensor_with_shape(int_ty, input_axis);
    let output_tensor = types.table.tensor_with_shape(int_ty, output_axis);
    let row = {
        let mut body = Body::new();
        let row = body.temp(int_ty);
        body.binary(
            temp_place(row),
            int_ty,
            MirBinOp::Mul,
            MirOperand::Place(MirPlace::local(MirLocalId(LANE))),
            int(COLUMNS),
        );
        let input_index = if tiled {
            let tile = body.temp(int_ty);
            body.binary(
                temp_place(tile),
                int_ty,
                MirBinOp::Div,
                MirOperand::Place(MirPlace::local(MirLocalId(LANE))),
                int(32),
            );
            let base = body.temp(int_ty);
            body.binary(
                temp_place(base),
                int_ty,
                MirBinOp::Mul,
                temp(tile),
                int(512),
            );
            let lid = body.temp(int_ty);
            body.binary(
                temp_place(lid),
                int_ty,
                MirBinOp::BitAnd,
                MirOperand::Place(MirPlace::local(MirLocalId(LANE))),
                int(31),
            );
            let index = body.temp(int_ty);
            body.binary(
                temp_place(index),
                int_ty,
                MirBinOp::Add,
                temp(base),
                temp(lid),
            );
            Some(index)
        } else {
            None
        };
        for column in 0..stores {
            let cell = body.temp(int_ty);
            body.binary(
                temp_place(cell),
                int_ty,
                MirBinOp::Add,
                temp(row),
                int(column),
            );
            let source = input_index.map_or_else(
                || cell_operand(INPUT, column),
                |index| {
                    MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(INPUT)),
                        projections: vec![MirProjection::ProvenIndex(temp(index))],
                    })
                },
            );
            body.copy(out_cell(cell), int_ty, source);
        }
        body
    };
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(INPUT, input_tensor),
            param(OUTPUT, output_tensor),
            param(LANE, int_ty),
        ],
        locals: row.locals,
        temps: row.temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: row.statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: mir(types.table.primitive(Primitive::Void)),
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
        element_ty: mir(int_ty),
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
            if tiled { ROWS * 16 } else { ROWS },
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            ROWS * u64::try_from(COLUMNS).unwrap(),
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(LANE),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(int_ty),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: ROWS,
            y: 1,
            z: 1,
        },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let kernel = LaneKernel {
        name: "row",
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

/// Six straight-line stores, one per column of the lane's own row, prove one
/// six-column stripe, so the spanned lowering splits the lanes and each lane
/// owns its row's bytes.
#[test]
fn a_lane_writing_its_own_six_component_row_splits_over_the_partitions() {
    let plain = lower(false, COLUMNS, false);
    assert!(
        !matches!(plain.stages[0].span, StageSpan::SplitLanes { .. }),
        "the unspanned launch states no split, got {:?}",
        plain.stages[0].span
    );

    let spanned = lower(true, COLUMNS, false);
    let StageSpan::SplitLanes {
        range,
        lanes,
        owned,
        ..
    } = &spanned.stages[0].span
    else {
        panic!(
            "the spanned launch splits its lanes, got {:?}",
            spanned.stages[0].span
        );
    };
    assert_eq!(range, LANE_WINDOW);
    assert_eq!(lanes.eval(&radix_kir::NamedExtents::new()), Ok(ROWS));
    let stripe: Vec<(&WriteTarget, Size)> = owned
        .iter()
        .map(|write| (&write.target, write.bytes_per_unit.clone()))
        .collect();
    let stride = u64::try_from(COLUMNS).unwrap() * COLUMN_BYTES;
    assert_eq!(
        stripe,
        vec![(&WriteTarget::Buffer("b1".into()), Size::lit(stride))],
        "each lane owns its six-column row"
    );
    assert_eq!(
        owned[0].total_bytes.eval(&radix_kir::NamedExtents::new()),
        Ok(ROWS * stride),
        "the owned bytes are every lane's row"
    );
}

/// A seventh store past the row is not part of the stripe: the same body runs
/// on the first partition rather than splitting the lanes.
#[test]
fn a_lane_writing_past_its_own_row_does_not_split() {
    let spanned = lower(true, COLUMNS + 1, false);
    assert!(
        matches!(
            spanned.stages[0].span,
            StageSpan::First {
                reason: radix_kir::SpanReason::WritesNotLaneLocal
            }
        ),
        "a store past the row is not a lane stripe, got {:?}",
        spanned.stages[0].span
    );
}

#[test]
fn spanned_lane_lowering_stamps_tiled_read_alignment() {
    let program = lower(true, COLUMNS, true);
    let StageSpan::SplitLanes { reads, .. } = &program.stages[0].span else {
        panic!("expected lane split")
    };
    let read = reads
        .iter()
        .find(|r| r.target == WriteTarget::Buffer("b0".into()))
        .unwrap();
    let window = read
        .relative
        .as_ref()
        .unwrap_or_else(|| panic!("tiled read window: {:#?}", program.stages[0]));
    assert_eq!(window.align_rows, 32);
    assert_eq!(window.bytes_per_unit, Size::lit(16 * 8));
    assert_eq!(window.before_bytes, Size::lit(0));
    assert_eq!(window.after_bytes, Size::lit(0));
    radix_kir::validate(&program, &Target::cranelift()).expect("lowered stage validates");
}
