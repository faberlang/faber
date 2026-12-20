//! The gather recipe: the builder's literal and run-time specs, and the MIR
//! operand reader lowered through KIR and run in the oracle (multi-row,
//! repeated and out-of-order ids, run-time extents, bf16 bits, an out-of-range
//! fault, and an element type it refuses by name).

use crate::CollectionKernelPlan;
use crate::gather::{GatherParam, GatherSpec, build};
use crate::kernel_plan::{GatherPlan, PlanDim};
use crate::recipes::{GatherOperands, gather_operands, gather_spec, lower_gather_kernel};
use crate::{KernelEmission, LowerError};
use radix_kir::{
    Determinism, FAULT_FATAL_GATHER_BOUNDS, FAULT_FATAL_GATHER_SIGNED_BOUNDS, KernelTier,
    ScalarType, Size, Target, validate,
};
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value, run};
use radix_lexer::Span;
use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// The builder's spec, without a MIR body.
// ---------------------------------------------------------------------------

fn literal_spec() -> GatherSpec {
    GatherSpec {
        name: "gather_test".into(),
        outer: Size::lit(1),
        table_rows: Size::lit(5),
        table_cols: Size::lit(3),
        id_count: Size::lit(5),
        params: vec![
            GatherParam::Table("table".into(), ScalarType::F32),
            GatherParam::Ids("ids".into()),
            GatherParam::Output("out".into(), ScalarType::F32),
        ],
        elem: ScalarType::F32,
        determinism: Determinism::Bounded,
    }
}

fn runtime_spec() -> GatherSpec {
    let mut spec = literal_spec();
    spec.table_rows = Size::extent("table", 0);
    spec.table_cols = Size::extent("table", 1);
    spec.id_count = Size::extent("ids", 0);
    spec.params.extend([
        GatherParam::Extent {
            buffer: "table".into(),
            axis: 0,
        },
        GatherParam::Extent {
            buffer: "table".into(),
            axis: 1,
        },
        GatherParam::Extent {
            buffer: "ids".into(),
            axis: 0,
        },
    ]);
    spec
}

fn builds_and_validates(spec: &GatherSpec) {
    for target in [Target::cranelift(), Target::metal()] {
        let programs = build(spec, &target, KernelTier::Default)
            .unwrap_or_else(|error| panic!("{}: {error}", spec.name));
        assert_eq!(programs.len(), 1, "{}", spec.name);
        assert_eq!(programs[0].stages.len(), 1, "{}", spec.name);
        assert_eq!(programs[0].name, spec.name.clone() + ".gather");
        for program in &programs {
            validate(program, &target)
                .unwrap_or_else(|errors| panic!("{} on {target:?}: {errors:?}", spec.name));
        }
    }
}

#[test]
fn a_literal_gather_builds_and_validates() {
    builds_and_validates(&literal_spec());
}

#[test]
fn a_run_time_gather_builds_and_validates() {
    builds_and_validates(&runtime_spec());
}

#[test]
fn a_gather_of_a_non_float_table_refuses_by_shape() {
    let mut spec = literal_spec();
    spec.elem = ScalarType::U32;
    let error = build(&spec, &Target::cranelift(), KernelTier::Default)
        .expect_err("a u32 table is not a gather element type");
    assert!(matches!(
        error,
        LowerError::Shape {
            class: crate::RefusalClass::Impossible,
            ..
        }
    ));
}

#[test]
fn a_gather_without_its_output_refuses_by_shape() {
    let mut spec = literal_spec();
    spec.params
        .retain(|param| !matches!(param, GatherParam::Output(..)));
    let error = build(&spec, &Target::cranelift(), KernelTier::Default)
        .expect_err("a gather needs an output");
    assert!(matches!(error, LowerError::Shape { .. }));
}

// ---------------------------------------------------------------------------
// A MIR gather body to an emission, plan and element types.
// ---------------------------------------------------------------------------

/// The element type a fixture's table and output carry as a MIR scalar.
fn element(types: &mut TypeTable, elem: ScalarType) -> TypeId {
    match elem {
        ScalarType::Bf16 => types.sized_numeric(Primitive::Float, NumericWidth::BF16),
        ScalarType::I32 => types.sized_numeric(Primitive::Int, NumericWidth::I32),
        _ => types.sized_numeric(Primitive::Float, NumericWidth::F32),
    }
}

fn tensor(types: &mut TypeTable, element: TypeId, dims: &[IndexExpr]) -> MirType {
    let dims: Vec<_> = dims
        .iter()
        .map(|dim| types.intern_index(dim.clone()))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    MirType::semantic(types.intern(Type::Tensor(element, shape)))
}

fn resource(
    binding: u32,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    local: u32,
    element_ty: MirType,
    count: u64,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty,
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

/// The launch-bound extent of `tensor_binding`'s `axis`, as a signature states
/// a run-time shape.
fn extent_resource(binding: u32, tensor_binding: u32, axis: u32) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::TensorAxisExtent {
            tensor_binding,
            axis,
        },
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: MirType::semantic(radix_types::TypeId(0)),
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

/// A one-block gather body: `output ← gather(table, ids)` and return, with
/// the signature and plan a fixture states.
struct Fixture {
    emission: KernelEmission,
    plan: CollectionKernelPlan,
    elems: BTreeMap<u32, ScalarType>,
    rows: u64,
    cols: u64,
    count: u64,
    runtime: bool,
}

fn fixture(elem: ScalarType, rows: u64, cols: u64, count: u64, runtime: bool) -> Fixture {
    fixture_with_ids(elem, rows, cols, count, runtime, NumericWidth::U32)
}

fn fixture_with_ids(
    elem: ScalarType,
    rows: u64,
    cols: u64,
    count: u64,
    runtime: bool,
    ids_width: NumericWidth,
) -> Fixture {
    let mut types = TypeTable::new();
    let elem_ty = element(&mut types, elem);
    let scalar = MirType::semantic(elem_ty);
    let ids_scalar = MirType::semantic(types.sized_numeric(Primitive::Int, ids_width));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let dim = |literal: u64| {
        if runtime {
            IndexExpr::Unspecified
        } else {
            IndexExpr::Literal(literal)
        }
    };
    let table = tensor(&mut types, elem_ty, &[dim(rows), dim(cols)]);
    let ids_ty = types.sized_numeric(Primitive::Int, ids_width);
    let ids = tensor(&mut types, ids_ty, &[dim(count)]);
    let output = tensor(&mut types, elem_ty, &[dim(count), dim(cols)]);
    let span = Span::default();
    let param = |local: u32, ty: MirType| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    let params = vec![param(0, table), param(1, ids), param(2, output)];
    let locals = params
        .iter()
        .map(|param| MirLocal {
            id: param.local,
            name: None,
            ty: param.ty,
            mutable: false,
            span,
        })
        .collect();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGather),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: output,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let count_of = |elements: u64| {
        if runtime {
            RUNTIME_SHAPED_ELEMENT_COUNT
        } else {
            elements
        }
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
            scalar.clone(),
            count_of(rows * cols),
        ),
        extra_inputs: {
            let mut inputs = vec![resource(
                1,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                1,
                ids_scalar,
                count_of(count),
            )];
            if runtime {
                inputs.push(extent_resource(3, 0, 0));
                inputs.push(extent_resource(4, 0, 1));
                inputs.push(extent_resource(5, 1, 0));
            }
            inputs
        },
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            2,
            scalar,
            count_of(count * cols),
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let plan = CollectionKernelPlan::Gather(GatherPlan {
        outer: 1,
        axis: 0,
        table_rows: if runtime {
            PlanDim::Runtime
        } else {
            PlanDim::Literal(rows)
        },
        table_cols: if runtime {
            PlanDim::Runtime
        } else {
            PlanDim::Literal(cols)
        },
        id_count: if runtime {
            PlanDim::Runtime
        } else {
            PlanDim::Literal(count)
        },
    });
    let ids_elem = if ids_width == NumericWidth::I32 {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let elems = BTreeMap::from([(0, elem), (1, ids_elem), (2, elem)]);
    Fixture {
        emission: KernelEmission {
            function,
            signature,
            types: None,
        },
        plan,
        elems,
        rows,
        cols,
        count,
        runtime,
    }
}

/// The operands the body and signature state, and the fixture's element map.
fn operands(case: &Fixture) -> GatherOperands {
    gather_operands(&case.emission, &case.plan).expect("a gather body reads its operands")
}

/// Lower the fixture for `target` and validate every program.
fn programs(case: &Fixture, target: &Target) -> Vec<radix_kir::Program> {
    let operands = operands(case);
    let programs = lower_gather_kernel(
        "gather",
        &case.plan,
        &operands,
        &case.elems,
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("{target:?}: {error}"));
    for program in &programs {
        validate(program, target).unwrap_or_else(|errors| panic!("{target:?}: {errors:?}"));
    }
    programs
}

/// Run a gather over `table` and `ids`, with the fixture's extents when they
/// are launch-bound.
fn run_case(case: &Fixture, table: Buffer, ids: &[u32]) -> (Memory, radix_kir_oracle::Execution) {
    run_case_with_ids(case, table, Buffer::from_u32(ids))
}

fn run_case_with_ids(
    case: &Fixture,
    table: Buffer,
    ids: Buffer,
) -> (Memory, radix_kir_oracle::Execution) {
    let target = Target::cranelift();
    let program = &programs(case, &target)[0];
    let mut memory = Memory::new()
        .with_buffer("b0", table)
        .with_buffer("b1", ids)
        .with_buffer(
            "b2",
            Buffer::zeroed(
                case.elems[&2],
                usize::try_from(case.count * case.cols).unwrap(),
            ),
        );
    if case.runtime {
        memory = memory
            .with_extent("b0", 0, case.rows)
            .with_extent("b0", 1, case.cols)
            .with_extent("b1", 0, case.count);
    }
    let execution = run(program, &mut memory).expect("the oracle runs the gather");
    (memory, execution)
}

fn f32_table(values: &[f32]) -> Buffer {
    Buffer::from_f32(values)
}

fn bf16_table(values: &[u16]) -> Buffer {
    Buffer::from_bytes(
        ScalarType::Bf16,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

fn gathered_f32(table: &[f32], cols: usize, ids: &[u32]) -> Vec<f32> {
    ids.iter()
        .flat_map(|id| {
            let row = usize::try_from(*id).unwrap();
            table[row * cols..(row + 1) * cols].iter().copied()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Oracle-backed lowering tests.
// ---------------------------------------------------------------------------

#[test]
fn a_literal_multi_row_gather_copies_the_selected_rows() {
    let case = fixture(ScalarType::F32, 5, 3, 3, false);
    let table: Vec<f32> = (0..15).map(|value| value as f32 + 0.5).collect();
    let ids = [0_u32, 2, 4];
    let (memory, execution) = run_case(&case, f32_table(&table), &ids);
    assert_eq!(execution.fault, None);
    assert_eq!(
        memory.buffer("b2").unwrap().f32s(),
        gathered_f32(&table, 3, &ids)
    );
}

#[test]
fn signed_ids_gather_and_negative_ids_fault_without_wrapping() {
    let case = fixture_with_ids(ScalarType::F32, 3, 2, 2, false, NumericWidth::I32);
    let table: Vec<f32> = (0..6).map(|value| value as f32 + 0.5).collect();
    let (memory, execution) =
        run_case_with_ids(&case, f32_table(&table), Buffer::from_i32(&[2, 0]));
    assert_eq!(execution.fault, None);
    assert_eq!(
        memory.buffer("b2").unwrap().f32s(),
        vec![4.5, 5.5, 0.5, 1.5]
    );

    let case = fixture_with_ids(ScalarType::F32, 3, 2, 1, false, NumericWidth::I32);
    let (_, execution) = run_case_with_ids(&case, f32_table(&table), Buffer::from_i32(&[-1]));
    assert_eq!(
        execution.fault,
        Some(radix_kir_oracle::FaultReport {
            lane: 0,
            kind: FaultKind::Explicit {
                code: FAULT_FATAL_GATHER_SIGNED_BOUNDS,
                detail: Some(Value::Int((4_i128 << 32) | 4_294_967_295_i128)),
            },
        })
    );
}

#[test]
fn a_single_id_writes_a_one_row_result() {
    let case = fixture(ScalarType::F32, 6, 4, 1, false);
    let table: Vec<f32> = (0..24).map(|value| value as f32 * 1.25).collect();
    let ids = [3_u32];
    let (memory, execution) = run_case(&case, f32_table(&table), &ids);
    assert_eq!(execution.fault, None);
    assert_eq!(
        memory.buffer("b2").unwrap().f32s(),
        gathered_f32(&table, 4, &ids)
    );
}

#[test]
fn repeated_and_out_of_order_ids_copy_their_rows_in_order() {
    let case = fixture(ScalarType::F32, 4, 2, 4, false);
    let table: Vec<f32> = (0..8).map(|value| value as f32 + 0.25).collect();
    let ids = [2_u32, 0, 2, 1];
    let (memory, execution) = run_case(&case, f32_table(&table), &ids);
    assert_eq!(execution.fault, None);
    assert_eq!(
        memory.buffer("b2").unwrap().f32s(),
        gathered_f32(&table, 2, &ids)
    );
}

#[test]
fn run_time_extents_bind_the_table_and_id_count() {
    let case = fixture(ScalarType::F32, 5, 3, 2, true);
    let table: Vec<f32> = (0..15).map(|value| value as f32 * 2.0).collect();
    let ids = [4_u32, 1];
    let (memory, execution) = run_case(&case, f32_table(&table), &ids);
    assert_eq!(execution.fault, None);
    assert_eq!(
        memory.buffer("b2").unwrap().f32s(),
        gathered_f32(&table, 3, &ids)
    );
}

#[test]
fn bf16_rows_are_copied_bit_for_bit() {
    let case = fixture(ScalarType::Bf16, 3, 2, 2, false);
    let table: [u16; 6] = [0x3f80, 0xbf80, 0x4048, 0xc248, 0x0000, 0x8000];
    let ids = [2_u32, 0];
    let (memory, execution) = run_case(&case, bf16_table(&table), &ids);
    assert_eq!(execution.fault, None);
    let expected: Vec<u8> = [table[4], table[5], table[0], table[1]]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(memory.buffer("b2").unwrap().bytes(), expected.as_slice());
}

#[test]
fn an_id_equal_to_the_table_rows_faults_at_its_lane() {
    let case = fixture(ScalarType::F32, 5, 3, 2, false);
    let table: Vec<f32> = (0..15).map(|value| value as f32).collect();
    // The second id is `V` itself: the row starts at element 1 * 3 = 3. The
    // detail packs the facts the fault names: the row extent biased by one
    // in the high half and the offending id in the low half.
    let (_, execution) = run_case(&case, f32_table(&table), &[1_u32, 5]);
    assert_eq!(
        execution.fault,
        Some(radix_kir_oracle::FaultReport {
            lane: 3,
            kind: FaultKind::Explicit {
                code: FAULT_FATAL_GATHER_BOUNDS,
                detail: Some(Value::Int((6_i128 << 32) | 5)),
            },
        })
    );
}

#[test]
fn an_id_past_the_table_rows_faults_with_its_extent_in_the_detail() {
    let case = fixture(ScalarType::F32, 12, 3, 2, false);
    let table: Vec<f32> = (0..36).map(|value| value as f32).collect();
    // The second id 99 is past the 12-row extent: the faulting lane is the
    // row's first element 1 * 3 = 3, and the detail names rows 12 and id 99.
    let (_, execution) = run_case(&case, f32_table(&table), &[0_u32, 99]);
    assert_eq!(
        execution.fault,
        Some(radix_kir_oracle::FaultReport {
            lane: 3,
            kind: FaultKind::Explicit {
                code: FAULT_FATAL_GATHER_BOUNDS,
                detail: Some(Value::Int((13_i128 << 32) | 99)),
            },
        })
    );
}

#[test]
fn an_i32_table_is_refused_by_name() {
    let case = fixture(ScalarType::I32, 4, 2, 1, false);
    let operands = operands(&case);
    assert_eq!((operands.table, operands.ids, operands.output), (0, 1, 2));
    let error = lower_gather_kernel(
        "gather",
        &case.plan,
        &operands,
        &case.elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("an i32 table is not a gather element type");
    assert!(
        matches!(error, LowerError::NotYet { recipe } if recipe.contains("not f32 or bf16")),
        "{error:?}"
    );
}

#[test]
fn a_gather_plan_binds_literal_and_run_time_extents() {
    let literal = fixture(ScalarType::F32, 5, 3, 2, false);
    let literal_operands = operands(&literal);
    let spec = gather_spec(
        "gather",
        &literal.plan,
        &literal_operands,
        &literal.elems,
        Determinism::Bounded,
    )
    .expect("a literal gather spec");
    assert_eq!(spec.table_rows, Size::lit(5));
    assert_eq!(spec.table_cols, Size::lit(3));
    assert_eq!(spec.id_count, Size::lit(2));
    assert_eq!(
        spec.params,
        vec![
            GatherParam::Table("b0".into(), ScalarType::F32),
            GatherParam::Ids("b1".into()),
            GatherParam::Output("b2".into(), ScalarType::F32),
        ]
    );

    let runtime = fixture(ScalarType::F32, 5, 3, 2, true);
    let runtime_operands = operands(&runtime);
    let spec = gather_spec(
        "gather",
        &runtime.plan,
        &runtime_operands,
        &runtime.elems,
        Determinism::Bounded,
    )
    .expect("a run-time gather spec");
    assert_eq!(spec.table_rows, Size::extent("b0", 0));
    assert_eq!(spec.table_cols, Size::extent("b0", 1));
    assert_eq!(spec.id_count, Size::extent("b1", 0));
    assert_eq!(
        spec.params,
        vec![
            GatherParam::Table("b0".into(), ScalarType::F32),
            GatherParam::Ids("b1".into()),
            GatherParam::Output("b2".into(), ScalarType::F32),
            GatherParam::Extent {
                buffer: "b0".into(),
                axis: 0,
            },
            GatherParam::Extent {
                buffer: "b0".into(),
                axis: 1,
            },
            GatherParam::Extent {
                buffer: "b1".into(),
                axis: 0,
            },
        ]
    );
}

#[test]
fn gather_programs_validate_for_devices() {
    let case = fixture(ScalarType::F32, 5, 3, 2, false);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let target_programs = programs(&case, &target);
        radix_kir::validate(&target_programs[0], &target)
            .unwrap_or_else(|error| panic!("{target:?}: {error:?}"));
    }
}

#[test]
fn a_gather_inside_a_larger_body_is_refused_by_name() {
    let mut case = fixture(ScalarType::F32, 5, 3, 2, false);
    // A second statement whose value the gather does not produce.
    let extra = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(0),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                ))),
                ty: case.emission.function.params[2].ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    case.emission.function.blocks[0].statements.push(extra);
    let error = gather_operands(&case.emission, &case.plan).expect_err("a fused body is refused");
    assert!(
        matches!(error, LowerError::NotYet { recipe } if recipe == "a gather inside a larger kernel body"),
        "{error:?}"
    );
}

#[test]
fn gather_result_move_must_follow_the_call() {
    let mut case = fixture(ScalarType::F32, 5, 3, 2, false);
    let block = &mut case.emission.function.blocks[0];
    let MirStatementKind::RuntimeCall { destination, .. } = &mut block.statements[0].kind else {
        unreachable!();
    };
    *destination = Some(MirPlace::local(MirLocalId(3)));
    let result_move = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(0),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                ))),
                ty: case.emission.function.params[2].ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    block.statements.push(result_move);
    assert!(gather_operands(&case.emission, &case.plan).is_ok());
    case.emission.function.blocks[0].statements.swap(0, 1);
    assert!(matches!(
        gather_operands(&case.emission, &case.plan),
        Err(LowerError::NotYet { .. })
    ));
}

#[test]
fn empty_gather_ids_produce_empty_output() {
    let case = fixture(ScalarType::F32, 3, 2, 0, false);
    case.plan.validate().unwrap();
    let (memory, execution) = run_case(&case, f32_table(&[1., 2., 3., 4., 5., 6.]), &[]);
    assert_eq!(execution.fault, None);
    assert!(memory.buffer("b2").unwrap().f32s().is_empty());
}
