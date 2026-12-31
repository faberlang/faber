//! KIR builder, recipe, and oracle tests for ordered scatter-add.

use crate::kernel_plan::{PlanDim, ScatterAddPlan};
use crate::recipes::{
    ScatterAddOperands, lower_scatter_add_kernel, scatter_add_operands, scatter_add_spec,
};
use crate::scatter_add::{SCATTER_ADD_LANES, ScatterAddParam, ScatterAddSpec, build};
use crate::{KernelEmission, LowerError};
use radix_kir::{
    Determinism, FAULT_FATAL_GATHER_BOUNDS, FAULT_FATAL_GATHER_SIGNED_BOUNDS, KernelTier,
    ScalarType, Size, Target, validate,
};
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value, evaluate_scatter_add_rows_f32, run};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand, MirPlace, MirRuntimeCall,
    MirScalarLayout, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirWorkgroupSize,
};
use std::collections::BTreeMap;

fn literal_plan(
    id_count: u64,
    result_rows: u64,
    result_cols: u64,
    ids_layout: MirScalarLayout,
    element_layout: MirScalarLayout,
) -> ScatterAddPlan {
    ScatterAddPlan {
        id_count: PlanDim::Literal(id_count),
        update_rows: PlanDim::Literal(id_count),
        update_cols: PlanDim::Literal(result_cols),
        result_rows: PlanDim::Literal(result_rows),
        result_cols: PlanDim::Literal(result_cols),
        ids_layout,
        element_layout,
    }
}

fn runtime_plan(ids_layout: MirScalarLayout, element_layout: MirScalarLayout) -> ScatterAddPlan {
    ScatterAddPlan {
        id_count: PlanDim::Runtime,
        update_rows: PlanDim::Runtime,
        update_cols: PlanDim::Runtime,
        result_rows: PlanDim::Runtime,
        result_cols: PlanDim::Runtime,
        ids_layout,
        element_layout,
    }
}

fn operands() -> ScatterAddOperands {
    ScatterAddOperands {
        ids: 0,
        updates: 1,
        output: 2,
    }
}

fn elems(ids: ScalarType, elem: ScalarType) -> BTreeMap<u32, ScalarType> {
    BTreeMap::from([(0, ids), (1, elem), (2, elem)])
}

fn make_f32_memory(
    ids_buf: Buffer,
    id_count: usize,
    updates: &[f32],
    result_rows: usize,
    result_cols: usize,
    bind_extents: bool,
) -> Memory {
    // Pre-fill output with NaN sentinel to prove untouched rows and empty updates write exact 0.0.
    let sentinel = vec![f32::NAN; result_rows * result_cols];
    let mut mem = Memory::new()
        .with_buffer("b0", ids_buf)
        .with_buffer("b1", Buffer::from_f32(updates))
        .with_buffer("b2", Buffer::from_f32(&sentinel));
    if bind_extents {
        mem = mem
            .with_extent("b0", 0, id_count as u64)
            .with_extent("b2", 0, result_rows as u64)
            .with_extent("b2", 1, result_cols as u64);
    }
    mem
}

/// Order-sensitive repeated-ID `f32` accumulation must match the AIR `f32`
/// reference oracle bit-for-bit on both Cranelift and Metal (not `f64`
/// accumulation and not unordered atomics), while untouched rows stay exact `0.0`.
#[test]
fn ordered_repeated_id_f32_accumulation_matches_air_f32_oracle_and_zeroes_untouched_rows() {
    // Row 0 receives: 16_777_216.0, 1.0, 1.0, -16_777_216.0
    //   In f32 source order: ((16777216 + 1) + 1) - 16777216 == 0.0 (f32 rounding loses +1 twice).
    //   In f64 accumulation: 2.0 — so this distinguishes f32 from f64!
    // Row 2 receives: 1.0, 1.0, 16_777_216.0, -16_777_216.0
    //   In f32 source order: ((1 + 1) + 16777216) - 16777216 == 2.0 (same multiset, different order!).
    // Row 1 and Row 3 are untouched -> exact 0.0.
    let ids_u32 = [0_u32, 2, 0, 2, 0, 2, 0, 2];
    let ids_i64: Vec<i64> = ids_u32.iter().map(|&id| i64::from(id)).collect();
    let updates: Vec<f32> = vec![
        16_777_216.0,
        -0.25, // t=0 -> row 0
        1.0,
        0.5, // t=1 -> row 2
        1.0,
        1.5, // t=2 -> row 0
        1.0,
        -0.5, // t=3 -> row 2
        1.0,
        2.0, // t=4 -> row 0
        16_777_216.0,
        3.25, // t=5 -> row 2
        -16_777_216.0,
        -1.0, // t=6 -> row 0
        -16_777_216.0,
        0.75, // t=7 -> row 2
    ];
    let rows = 4usize;
    let cols = 2usize;
    let expected =
        evaluate_scatter_add_rows_f32(&ids_i64, &updates, rows, cols).expect("AIR F32 oracle");
    assert_eq!(expected[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(expected[4].to_bits(), 2.0_f32.to_bits());
    assert_eq!(expected[2].to_bits(), 0.0_f32.to_bits());
    assert_eq!(expected[6].to_bits(), 0.0_f32.to_bits());

    let plan = literal_plan(
        ids_u32.len() as u64,
        rows as u64,
        cols as u64,
        MirScalarLayout::U32,
        MirScalarLayout::F32,
    );
    for target in [Target::cranelift(), Target::metal()] {
        let programs = lower_scatter_add_kernel(
            "ordered",
            &plan,
            &operands(),
            &elems(ScalarType::U32, ScalarType::F32),
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .expect("scatter-add lowers");
        assert_eq!(programs.len(), 1);
        let program = &programs[0];
        assert_eq!(
            program.stages.len(),
            2,
            "scatter-add emits independent validate_ids + accumulate stages"
        );
        validate(program, &target).expect("scatter-add KIR validates");
        let mut memory = make_f32_memory(
            Buffer::from_u32(&ids_u32),
            ids_u32.len(),
            &updates,
            rows,
            cols,
            false,
        );
        let exec = run(program, &mut memory).expect("oracle runs scatter-add");
        assert_eq!(exec.fault, None);
        let actual = memory.buffer("b2").expect("output buffer").f32s();
        for (idx, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "mismatch at cell {idx} on {:?}: got {a}, expected {e}",
                target.kind
            );
        }
    }
}

/// Signed `i32` and unsigned `u32` invalid IDs trigger the named bounds fault
/// with packed `(rows + 1) << 32 | (id & 0xffff_ffff)` detail, including when
/// output width `D == 0` at run time.
#[test]
fn signed_and_unsigned_invalid_ids_fault_including_zero_width_output() {
    let plan = runtime_plan(MirScalarLayout::I32, MirScalarLayout::F32);
    let target = Target::cranelift();
    let programs = lower_scatter_add_kernel(
        "signed_bounds",
        &plan,
        &operands(),
        &elems(ScalarType::I32, ScalarType::F32),
        &target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("runtime signed scatter-add lowers");
    let program = &programs[0];
    validate(program, &target).expect("runtime signed scatter-add validates");

    // 1. Negative ID with normal output width -> FAULT_FATAL_GATHER_SIGNED_BOUNDS.
    let mut mem_neg = make_f32_memory(
        Buffer::from_i32(&[0, -1]),
        2,
        &[1.0, 2.0, 3.0, 4.0],
        3,
        2,
        true,
    );
    let exec_neg = run(program, &mut mem_neg).expect("oracle executes fault");
    assert_eq!(
        exec_neg.fault.map(|f| f.kind),
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_GATHER_SIGNED_BOUNDS,
            detail: Some(Value::Int((4_i128 << 32) | 4_294_967_295_i128)),
        })
    );

    // 2. Out-of-bounds ID with ZERO output width (D = 0): independent validation step 1
    //    must still fault even though validation step 2 has 0 output elements!
    let mut mem_zero_width = make_f32_memory(Buffer::from_i32(&[0, 3]), 2, &[], 3, 0, true);
    let exec_zw = run(program, &mut mem_zero_width).expect("oracle executes zero-width fault");
    assert_eq!(
        exec_zw.fault.map(|f| f.kind),
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_GATHER_SIGNED_BOUNDS,
            detail: Some(Value::Int((4_i128 << 32) | 3_i128)),
        })
    );

    // 3. Unsigned out-of-bounds ID with ZERO output width -> FAULT_FATAL_GATHER_BOUNDS.
    let u_plan = runtime_plan(MirScalarLayout::U32, MirScalarLayout::F32);
    let u_prog = &lower_scatter_add_kernel(
        "unsigned_bounds",
        &u_plan,
        &operands(),
        &elems(ScalarType::U32, ScalarType::F32),
        &target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("runtime unsigned scatter-add lowers")[0];
    validate(u_prog, &target).expect("runtime unsigned scatter-add validates");
    let mut mem_u_zw = make_f32_memory(Buffer::from_u32(&[1, 5]), 2, &[], 4, 0, true);
    let exec_u_zw = run(u_prog, &mut mem_u_zw).expect("oracle executes unsigned zero-width fault");
    assert_eq!(
        exec_u_zw.fault.map(|f| f.kind),
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_GATHER_BOUNDS,
            detail: Some(Value::Int((5_i128 << 32) | 5_i128)),
        })
    );
}

/// Runtime extents, empty update input (`T == 0`), and valid zero-width output
/// (`D == 0` with valid IDs) all execute cleanly with no faults.
#[test]
fn runtime_and_empty_extents_execute_cleanly() {
    let target = Target::cranelift();

    // Literal empty updates (T = 0, V = 3, D = 2): zeroes all 6 output elements.
    let empty_plan = literal_plan(0, 3, 2, MirScalarLayout::U32, MirScalarLayout::F32);
    let empty_prog = &lower_scatter_add_kernel(
        "empty_updates",
        &empty_plan,
        &operands(),
        &elems(ScalarType::U32, ScalarType::F32),
        &target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("empty literal scatter-add lowers")[0];
    validate(empty_prog, &target).expect("empty literal scatter-add validates");
    let mut mem_empty = make_f32_memory(Buffer::from_u32(&[]), 0, &[], 3, 2, false);
    let exec_empty = run(empty_prog, &mut mem_empty).expect("empty updates execute");
    assert_eq!(exec_empty.fault, None);
    assert_eq!(
        mem_empty.buffer("b2").expect("output").f32s(),
        vec![0.0_f32; 6]
    );

    // Runtime extents: normal multi-row run + valid zero-width output.
    let rt_plan = runtime_plan(MirScalarLayout::I32, MirScalarLayout::F32);
    let rt_prog = &lower_scatter_add_kernel(
        "runtime_scatter",
        &rt_plan,
        &operands(),
        &elems(ScalarType::I32, ScalarType::F32),
        &target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("runtime scatter-add lowers")[0];
    validate(rt_prog, &target).expect("runtime scatter-add validates");

    let ids = [2_i32, 0, 2];
    let updates = [1.25_f32, -2.5, 3.0, 4.0, 0.75, 1.5];
    let expected =
        evaluate_scatter_add_rows_f32(&[2, 0, 2], &updates, 4, 2).expect("AIR F32 oracle");
    let mut mem_rt = make_f32_memory(Buffer::from_i32(&ids), ids.len(), &updates, 4, 2, true);
    let exec_rt = run(rt_prog, &mut mem_rt).expect("runtime scatter-add executes");
    assert_eq!(exec_rt.fault, None);
    assert_eq!(mem_rt.buffer("b2").expect("output").f32s(), expected);

    // Valid IDs with runtime D = 0: no division-by-zero, no fault.
    let mut mem_zw_ok = make_f32_memory(Buffer::from_i32(&[0, 1, 2]), 3, &[], 3, 0, true);
    let exec_zw_ok = run(rt_prog, &mut mem_zw_ok).expect("valid zero-width executes");
    assert_eq!(exec_zw_ok.fault, None);
}

/// F64 (Cranelift), Bf16, and F16 (Cranelift + Metal) scatter-add programs build and validate.
#[test]
fn supports_f64_bf16_and_f16_carriers() {
    for (layout, scalar, targets) in [
        (
            MirScalarLayout::F64,
            ScalarType::F64,
            vec![Target::cranelift()],
        ),
        (
            MirScalarLayout::Bf16,
            ScalarType::Bf16,
            vec![Target::cranelift(), Target::metal()],
        ),
        (
            MirScalarLayout::F16,
            ScalarType::F16,
            vec![Target::cranelift(), Target::metal()],
        ),
    ] {
        let plan = literal_plan(2, 3, 2, MirScalarLayout::U32, layout);
        for target in targets {
            let programs = lower_scatter_add_kernel(
                "typed",
                &plan,
                &operands(),
                &elems(ScalarType::U32, scalar),
                &target,
                KernelTier::Default,
                Determinism::Deterministic,
            )
            .unwrap_or_else(|e| panic!("{scalar:?} on {:?} failed: {e}", target.kind));
            validate(&programs[0], &target)
                .unwrap_or_else(|e| panic!("{scalar:?} on {:?} invalid: {e:?}", target.kind));
        }
    }
}

/// Invalid plans, mismatched element types, non-float operands, oversized
/// workgroups, and fused/malformed MIR bodies are all refused explicitly.
#[test]
fn refuses_invalid_and_unsupported_inputs() {
    // 1. Mismatched paired dims in ScatterAddPlan.
    let bad_plan = ScatterAddPlan {
        id_count: PlanDim::Literal(2),
        update_rows: PlanDim::Literal(3),
        update_cols: PlanDim::Literal(4),
        result_rows: PlanDim::Literal(5),
        result_cols: PlanDim::Literal(4),
        ids_layout: MirScalarLayout::U32,
        element_layout: MirScalarLayout::F32,
    };
    assert!(matches!(
        scatter_add_spec(
            "bad",
            &bad_plan,
            &operands(),
            &elems(ScalarType::U32, ScalarType::F32),
            Determinism::Deterministic,
        ),
        Err(LowerError::Shape { .. })
    ));

    // 2. Non-float element type in direct builder.
    let bad_spec = ScatterAddSpec {
        name: "non_float".into(),
        result_rows: Size::lit(4),
        result_cols: Size::lit(2),
        id_count: Size::lit(2),
        params: vec![
            ScatterAddParam::Ids("b0".into()),
            ScatterAddParam::Updates("b1".into(), ScalarType::I32),
            ScatterAddParam::Output("b2".into(), ScalarType::I32),
        ],
        elem: ScalarType::I32,
        determinism: Determinism::Deterministic,
    };
    assert!(matches!(
        build(&bad_spec, &Target::cranelift(), KernelTier::Default),
        Err(LowerError::Shape { .. })
    ));

    // 3. Mismatched updates vs output element type.
    let ok_plan = literal_plan(2, 4, 2, MirScalarLayout::U32, MirScalarLayout::F32);
    let mismatched_elems = BTreeMap::from([
        (0, ScalarType::U32),
        (1, ScalarType::F32),
        (2, ScalarType::F64),
    ]);
    assert!(matches!(
        scatter_add_spec(
            "mismatch",
            &ok_plan,
            &operands(),
            &mismatched_elems,
            Determinism::Deterministic,
        ),
        Err(LowerError::Shape { .. })
    ));

    // 4. Narrow max_workgroup clamps to target capacity; zero max_workgroup refuses as Impossible.
    let mut narrow_target = Target::cranelift();
    narrow_target.max_workgroup = SCATTER_ADD_LANES / 2;
    let narrow_prog = &lower_scatter_add_kernel(
        "narrow",
        &ok_plan,
        &operands(),
        &elems(ScalarType::U32, ScalarType::F32),
        &narrow_target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("narrow max_workgroup clamps cleanly")[0];
    validate(narrow_prog, &narrow_target).expect("clamped scatter-add validates");
    let narrow_ids = [1_u32, 0];
    let narrow_updates = [1.5_f32, -0.5, 2.0, 3.0];
    let expected_narrow =
        evaluate_scatter_add_rows_f32(&[1, 0], &narrow_updates, 4, 2).expect("AIR F32 oracle");
    let mut mem_narrow = make_f32_memory(
        Buffer::from_u32(&narrow_ids),
        narrow_ids.len(),
        &narrow_updates,
        4,
        2,
        false,
    );
    let exec_narrow = run(narrow_prog, &mut mem_narrow).expect("clamped scatter-add executes");
    assert_eq!(exec_narrow.fault, None);
    assert_eq!(
        mem_narrow.buffer("b2").expect("output").f32s(),
        expected_narrow
    );

    let mut zero_wg_target = Target::cranelift();
    zero_wg_target.max_workgroup = 0;
    assert!(matches!(
        lower_scatter_add_kernel(
            "zero_wg",
            &ok_plan,
            &operands(),
            &elems(ScalarType::U32, ScalarType::F32),
            &zero_wg_target,
            KernelTier::Default,
            Determinism::Deterministic,
        ),
        Err(LowerError::Shape {
            class: crate::RefusalClass::Impossible,
            ..
        })
    ));

    // 5. Operand extraction: isolated call succeeds; missing runtime extent fails; fused body refuses.
    let ty = MirType::semantic(radix_types::TypeId(0));
    let resource = |binding, kind, role, access, source_local| MirKernelResource {
        group: 0,
        binding,
        kind,
        role,
        access,
        element_ty: ty,
        element_count: 1,
        source_local,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let make_emission =
        |statements: Vec<MirStatement>, extra_inputs: Vec<MirKernelResource>| KernelEmission {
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
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(2),
                        )))),
                        span: Default::default(),
                    },
                    span: Default::default(),
                }],
                return_ty: ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Default::default(),
            },
            signature: MirKernelSignature {
                function: MirFunctionId(0),
                input: resource(
                    0,
                    MirKernelResourceKind::StorageBuffer,
                    MirKernelResourceRole::Input,
                    MirKernelResourceAccess::Read,
                    Some(MirLocalId(0)),
                ),
                extra_inputs,
                output: resource(
                    2,
                    MirKernelResourceKind::StorageBuffer,
                    MirKernelResourceRole::Output,
                    MirKernelResourceAccess::Write,
                    Some(MirLocalId(2)),
                ),
                extra_outputs: Vec::new(),
                accumulation_buffers: Vec::new(),
                builtin_inputs: Vec::new(),
                called_builtins: Vec::new(),
                workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
                dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            },
            types: None,
        };
    let scatter_stmt = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                return_ty: ty,
            },
        },
        span: Default::default(),
    };
    let updates_res = resource(
        1,
        MirKernelResourceKind::StorageBuffer,
        MirKernelResourceRole::Input,
        MirKernelResourceAccess::Read,
        Some(MirLocalId(1)),
    );
    let isolated = make_emission(vec![scatter_stmt.clone()], vec![updates_res.clone()]);
    assert_eq!(
        scatter_add_operands(&isolated, &ok_plan).expect("isolated scatter-add extracts"),
        operands()
    );

    // Runtime plan without TensorAxisExtent resources fails.
    let rt_plan = runtime_plan(MirScalarLayout::U32, MirScalarLayout::F32);
    assert!(matches!(
        scatter_add_operands(&isolated, &rt_plan),
        Err(LowerError::Shape { .. })
    ));

    // Fused body (two calls) is refused as NotYet.
    let fused = make_emission(vec![scatter_stmt.clone(), scatter_stmt], vec![updates_res]);
    assert!(matches!(
        scatter_add_operands(&fused, &ok_plan),
        Err(LowerError::NotYet { .. })
    ));
}
