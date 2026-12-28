//! End-to-end integration of a tiled lane-row lowering read window with the
//! production placement policy (`span_plan::PlacementPlan`).

use crate::mir_kernel::{Body, Types, int, mir, temp};
use crate::span_plan::{
    self, ChosenLayout, PlacementKernel, PlacementLimits, PlacementPlan, StaticSpan, Verdict,
};
use radix_device_core::runtime::InlineWord;
use radix_kir::{Determinism, KernelTier, Program, Size, StageSpan, Target, WriteTarget};
use radix_kir_lower::lane::{LaneKernel, lower_spanned_lane_kernel};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirFunction, MirFunctionId, MirInterner, MirKernelBuiltin,
    MirKernelBuiltinInput, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand,
    MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirTempId, MirTerminator,
    MirTerminatorKind, MirValidationContext, MirWorkgroupSize,
};
use radix_types::{IndexExpr, Primitive};

const ROWS: u64 = 64;
const COLUMNS: i64 = 6;
const INPUT: u32 = 0;
const OUTPUT: u32 = 1;
const LANE: u32 = 2;

fn temp_place(id: u32) -> MirPlace {
    MirPlace::temp(MirTempId(id))
}

fn out_cell(index: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
        projections: vec![MirProjection::ProvenIndex(temp(index))],
    }
}

fn lower_tiled_lane_row() -> Program {
    let mut types = Types::new();
    let int_ty = types.int();
    let input_axis = types.table.intern_index(IndexExpr::Literal(ROWS * 16));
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
        let input_index = body.temp(int_ty);
        body.binary(
            temp_place(input_index),
            int_ty,
            MirBinOp::Add,
            temp(base),
            temp(lid),
        );
        for column in 0..COLUMNS {
            let cell = body.temp(int_ty);
            body.binary(
                temp_place(cell),
                int_ty,
                MirBinOp::Add,
                temp(row),
                int(column),
            );
            let source = MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(INPUT)),
                projections: vec![MirProjection::ProvenIndex(temp(input_index))],
            });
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
            ROWS * 16,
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
    lower_spanned_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

#[test]
fn spanned_lane_lowering_tiled_read_alignment_drives_placement_policy() {
    let program = lower_tiled_lane_row();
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

    // Pass the real lowering's read window into the production placement policy.
    let unit = span_plan::tests::lane_read_unit(MirKernelResourceAccess::Read, "tiled");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let windows = [(0, read.clone())];
    let kernel = PlacementKernel {
        name: "tiled",
        unit: &unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&windows),
    };
    let plan = PlacementPlan::build(
        &[kernel],
        &[],
        |_| true,
        PlacementLimits {
            partitions: 2,
            min_budget: Some(1),
        },
    );
    let placement = plan
        .buffer(unit.resources[0].buffer.id)
        .expect("input placement");
    assert_eq!(
        placement.verdict,
        Verdict::Slab {
            align_rows: 32,
            halo_bytes: 0
        }
    );
    assert_eq!(
        plan.chosen_layout(placement, 64, 8192, 0, true),
        ChosenLayout::Slab
    );
    assert!(matches!(
        plan.chosen_layout(placement, 63, 8064, 0, true),
        ChosenLayout::Replica { .. }
    ));
}
