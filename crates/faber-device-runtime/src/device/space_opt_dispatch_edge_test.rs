//! Edge-case tests for staged device space-optimization dispatch (`#3105`):
//! tight scratch accounting, single-program CPU KIR parity, coalesce fallback,
//! narrow `I32` intermediate overflow across tiles, and dynamic membership guards.

use super::clif_stage::{alloc_program_scratches, compile_program_stages, run_clif_stage};
use super::executor::{CompiledCpuKirSpaceOpt, SpaceOptInvokeInputs};
use super::plan::{SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute, plan_device_space_opt_route};
use super::program::{build_bounded_single_program, build_staged_bundle};
use super::space_opt_dispatch_test::{
    decode_i64s, decode_u32, encode_i64s, expected_output_vec, extended_dials_plan, host_oracle,
    make_spec, multi_prefix_plan, p_factor, slice, u_factor,
};
use super::{SpaceOptDispatchError, SpaceOptDispatchSpec};
use radix_kir::build::expr::{and, eq, le, lit_int, lit_u64, load};
use radix_kir::ir::{Place, StorePolicy, VarId};
use radix_kir::{Expr, Program, ScalarType, Target};
use radix_kir_lower::grid_reduce::{ArgCoords, TermCapture};
use radix_kir_lower::space_opt_dense::SpaceOptDenseMembership;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowResidual,
};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorTerm, MirDeviceIntRange, MirDeviceIntWidth,
    MirDeviceMembership, MirDeviceOutputBinding, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirFactorCaptureId, MirLocalId,
};
use std::collections::BTreeMap;

fn program_scratch_bytes(program: &Program) -> u64 {
    program
        .scratch
        .iter()
        .map(|s| {
            let len = s
                .len
                .literal()
                .expect("literal len")
                .expect("known scratch len");
            len * u64::from(s.elem.size_bytes())
        })
        .sum()
}

fn execute_single_program(
    spec: &SpaceOptDispatchSpec,
    program: &Program,
    inputs: &SpaceOptInvokeInputs<'_>,
    output_buf: &mut [u8],
    presence_buf: &mut [u8],
) {
    let clif = Target::cranelift();
    let mut scratches = BTreeMap::new();
    alloc_program_scratches(program, &mut scratches).expect("alloc scratches");
    let stages = compile_program_stages(program, &clif).expect("compile stages");
    let empty_scalars = BTreeMap::new();
    let mut empty_bufs = BTreeMap::new();
    for stage_run in &stages {
        run_clif_stage(
            stage_run,
            spec,
            inputs,
            output_buf,
            presence_buf,
            &mut scratches,
            &empty_scalars,
            &mut empty_bufs,
        )
        .expect("single-program stage succeeds");
    }
}

fn decode_i32_le(bytes: &[u8]) -> i32 {
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[test]
fn space_opt_6_7_tight_budget_matches_actual_allocations_and_single_program_parity() {
    let clif = Target::cranelift();
    let plan = multi_prefix_plan(MirDeviceSpaceExtremumOp::ArgMin);
    let expected = expected_output_vec(
        MirDeviceSpaceExtremumOp::ArgMin,
        ArgCoords::Flat,
        host_oracle(&plan, [4, 1]),
    );
    let spec = make_spec(
        "tight_budget",
        SpaceOptPrepSource::FromMirPlan {
            plan: plan.clone(),
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );

    for enable_work_counters in [false, true] {
        let initial_budget = SpaceOptDeviceBudgetConfig {
            max_tile_len_cap: 4,
            enable_work_counters,
            ..Default::default()
        };
        let initial_route =
            plan_device_space_opt_route(&spec, &clif, &initial_budget).expect("initial route");
        let SpaceOptDeviceRoute::BoundedTiled(initial_plan) = initial_route else {
            panic!("expected BoundedTiled");
        };

        let tight_budget = SpaceOptDeviceBudgetConfig {
            max_scratch_bytes: initial_plan.peak_scratch_bytes,
            max_tile_len_cap: 4,
            enable_work_counters,
            ..Default::default()
        };
        let tight_route =
            plan_device_space_opt_route(&spec, &clif, &tight_budget).expect("tight route");
        let SpaceOptDeviceRoute::BoundedTiled(tight_plan) = &tight_route else {
            panic!("expected BoundedTiled on exact peak budget, got {tight_route:?}");
        };
        assert!(tight_plan.peak_scratch_bytes <= tight_budget.max_scratch_bytes);
        assert_eq!(tight_plan.tile_len, initial_plan.tile_len);

        let single = build_bounded_single_program(&spec, tight_plan, &clif, &tight_budget)
            .expect("single program");
        let single_scratch = program_scratch_bytes(&single);
        assert!(
            single_scratch <= tight_plan.peak_scratch_bytes,
            "single_scratch={single_scratch} > peak={}",
            tight_plan.peak_scratch_bytes
        );

        let mut single_out = vec![0u8; 8];
        let mut single_pres = vec![0u8; 4];
        execute_single_program(
            &spec,
            &single,
            &SpaceOptInvokeInputs::default(),
            &mut single_out,
            &mut single_pres,
        );
        assert_eq!(decode_u32(&single_pres), 1);
        assert_eq!(decode_i64s(&single_out), expected);

        let bundle =
            build_staged_bundle(&spec, &tight_route, &tight_budget, &clif).expect("bundle");
        let mut exec = CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("compile");
        let exec_bytes = exec.allocated_device_bytes();
        assert!(
            exec_bytes <= tight_plan.peak_scratch_bytes
                && tight_plan.peak_scratch_bytes <= tight_budget.max_scratch_bytes,
            "exec_bytes={exec_bytes}, peak={}, budget={}",
            tight_plan.peak_scratch_bytes,
            tight_budget.max_scratch_bytes
        );

        let mut out_buf = vec![0u8; 8];
        let mut pres_buf = vec![0u8; 4];
        let receipt = exec
            .invoke(
                &SpaceOptInvokeInputs::default(),
                &mut out_buf,
                &mut pres_buf,
            )
            .expect("invoke");
        assert_eq!(decode_u32(&pres_buf), 1);
        assert_eq!(decode_i64s(&out_buf), expected);
        assert!(receipt.peak_scratch_bytes <= receipt.budget_bytes);
    }
}

#[test]
fn space_opt_6_7_coalesce_and_narrow_i32_intermediate_overflow_bounded() {
    let clif = Target::cranelift();

    // 1. Coalesce (`has_fallback = true`, no presence buffer) with multiple bounded tiles.
    let mut coal_plan = extended_dials_plan(MirDeviceSpaceExtremumOp::Min);
    coal_plan.output_binding = MirDeviceOutputBinding::ScalarScore {
        output_width: MirDeviceIntWidth::I64,
        has_fallback: true,
    };
    let coal_oracle = host_oracle(&coal_plan, [4, 1]).0;
    let mut coal_spec = SpaceOptDispatchSpec::new(
        "coalesce_bounded",
        SpaceOptPrepSource::FromMirPlan {
            plan: coal_plan,
            capture_names: Vec::new(),
        },
        "out",
        ScalarType::I64,
    );
    coal_spec.fallback = Some(-999);
    let coal_budget = SpaceOptDeviceBudgetConfig {
        max_tile_len_cap: 2,
        ..Default::default()
    };
    let coal_route = plan_device_space_opt_route(&coal_spec, &clif, &coal_budget).expect("route");
    let SpaceOptDeviceRoute::BoundedTiled(coal_tile_plan) = &coal_route else {
        panic!("expected BoundedTiled for coalesce, got {coal_route:?}");
    };
    assert!(coal_tile_plan.num_bounded_tiles >= 2);

    let coal_single = build_bounded_single_program(&coal_spec, coal_tile_plan, &clif, &coal_budget)
        .expect("single coalesce program");
    let mut single_out = vec![0u8; 8];
    execute_single_program(
        &coal_spec,
        &coal_single,
        &SpaceOptInvokeInputs::default(),
        &mut single_out,
        &mut [],
    );
    assert_eq!(decode_i64s(&single_out), vec![coal_oracle]);

    let coal_bundle =
        build_staged_bundle(&coal_spec, &coal_route, &coal_budget, &clif).expect("bundle");
    let mut coal_exec = CompiledCpuKirSpaceOpt::compile(coal_bundle, &clif).expect("compile");
    let mut bundle_out = vec![0u8; 8];
    coal_exec
        .invoke(&SpaceOptInvokeInputs::default(), &mut bundle_out, &mut [])
        .expect("invoke coalesce");
    assert_eq!(decode_i64s(&bundle_out), vec![coal_oracle]);

    // 2. Narrow I32 output + I64 accumulator Min where tile 0 & tile 1 winners exceed i32::MAX
    //    (a = 60000 -> 3_600_000_004, a = 70000 -> 4_900_000_004) while tile 2 fits i32 (a = 1 -> 5).
    let narrow_plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::Min,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: MirDeviceIntWidth::I32,
            has_fallback: false,
        },
        ordered_extents: vec![3, 2, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![60_000, 70_000, 1]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange {
            lo: 5,
            hi: 4_900_000_006,
        },
        proven_intermediate_hull: MirDeviceIntRange {
            lo: 0,
            hi: 4_900_000_010,
        },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: 4 }],
            proven_range: MirDeviceIntRange { lo: 4, hi: 4 },
        },
        unary: vec![
            u_factor(
                0,
                3,
                1,
                vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 1 }],
                1,
                4_900_000_000,
            ),
            u_factor(
                1,
                2,
                4,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: 1 }],
                0,
                1,
            ),
            u_factor(
                2,
                2,
                6,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 2, coeff: 1 }],
                0,
                1,
            ),
        ],
        pairs: vec![
            p_factor(0, 1, 3, 2, 8, 0, 0, 0),
            p_factor(0, 2, 3, 2, 14, 0, 0, 0),
            p_factor(1, 2, 2, 2, 20, 0, 0, 0),
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 24,
            padded_total_bytes: 24 * 8,
        },
    };
    let mut trap_spec = SpaceOptDispatchSpec::new(
        "narrow_trap",
        SpaceOptPrepSource::FromMirPlan {
            plan: narrow_plan.clone(),
            capture_names: Vec::new(),
        },
        "out",
        ScalarType::I32,
    );
    trap_spec.output_policy = StorePolicy::Trapping;
    trap_spec.result_presence_name = Some("present".to_owned());

    let one_tile_budget = SpaceOptDeviceBudgetConfig {
        max_tile_len_cap: 1,
        ..Default::default()
    };
    let trap_route =
        plan_device_space_opt_route(&trap_spec, &clif, &one_tile_budget).expect("trap route");
    let SpaceOptDeviceRoute::BoundedTiled(trap_tile_plan) = &trap_route else {
        panic!("expected BoundedTiled");
    };
    assert_eq!(trap_tile_plan.num_bounded_tiles, 2);

    let trap_single =
        build_bounded_single_program(&trap_spec, trap_tile_plan, &clif, &one_tile_budget)
            .expect("trap single");
    let mut trap_single_out = vec![0u8; 4];
    let mut trap_single_pres = vec![0u8; 4];
    execute_single_program(
        &trap_spec,
        &trap_single,
        &SpaceOptInvokeInputs::default(),
        &mut trap_single_out,
        &mut trap_single_pres,
    );
    assert_eq!(decode_u32(&trap_single_pres), 1);
    assert_eq!(decode_i32_le(&trap_single_out), 5);

    let trap_bundle =
        build_staged_bundle(&trap_spec, &trap_route, &one_tile_budget, &clif).expect("bundle");
    let mut trap_exec = CompiledCpuKirSpaceOpt::compile(trap_bundle, &clif).expect("compile");
    let mut trap_out = vec![0u8; 4];
    let mut trap_pres = vec![0u8; 4];
    trap_exec
        .invoke(
            &SpaceOptInvokeInputs::default(),
            &mut trap_out,
            &mut trap_pres,
        )
        .expect("narrow Trapping succeeds");
    assert_eq!(decode_u32(&trap_pres), 1);
    assert_eq!(decode_i32_le(&trap_out), 5);

    // Also test Plain StorePolicy with RowResiduals (`narrow_ovf` check suppressed on non-final tiles).
    let mut rr_plan = narrow_plan;
    rr_plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 1,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![1],
        },
    }];
    let mut axes = BTreeMap::new();
    axes.insert(0, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    let rr_source = SpaceOptPrepSource::RowResiduals {
        plan: rr_plan,
        capture_names: vec!["targets".to_owned()],
        row_extent: 1,
        scalar_constant: 4,
        residuals: vec![SpaceOptRowResidual {
            weight: None,
            constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
                capture: MirFactorCaptureId(0),
                row_dim: 0,
                coeff: -1,
            }],
            axis_atoms: axes,
        }],
    };
    let mut plain_spec =
        SpaceOptDispatchSpec::new("narrow_plain", rr_source, "out", ScalarType::I32);
    plain_spec.output_policy = StorePolicy::Plain;
    plain_spec.result_presence_name = Some("present".to_owned());
    let plain_route =
        plan_device_space_opt_route(&plain_spec, &clif, &one_tile_budget).expect("plain route");
    let plain_bundle =
        build_staged_bundle(&plain_spec, &plain_route, &one_tile_budget, &clif).expect("bundle");
    let mut plain_exec = CompiledCpuKirSpaceOpt::compile(plain_bundle, &clif).expect("compile");
    let mut plain_out = vec![0u8; 4];
    let mut plain_pres = vec![0u8; 4];
    plain_exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("targets", &encode_i64s(&[0])),
            &mut plain_out,
            &mut plain_pres,
        )
        .expect("narrow Plain succeeds");
    assert_eq!(decode_u32(&plain_pres), 1);
    assert_eq!(decode_i32_le(&plain_out), 5);
}

#[test]
fn space_opt_6_7_dynamic_membership_resource_guard_rejects_short_or_missing_extent() {
    let clif = Target::cranelift();
    let mut plan = extended_dials_plan(MirDeviceSpaceExtremumOp::Min);
    plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 1,
    };
    let c0 = VarId(0);
    let c1 = VarId(1);
    let c2 = VarId(2);
    let ok = and(
        eq(
            load(Place::Buffer {
                param: "limits".to_owned(),
                index: Box::new(lit_u64(0)),
            }),
            lit_int(ScalarType::I64, 0),
        ),
        le(Expr::Var(c0), lit_u64(2)),
    );
    let mut spec = make_spec(
        "dyn_mem_guard",
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    spec.allow_masked_dense_table_reads = true;
    spec.membership = Some(SpaceOptDenseMembership {
        coords: vec![c0, c1, c2],
        block: Vec::new(),
        value: ok,
        captures: vec![TermCapture::Tensor {
            name: "limits".to_owned(),
            elem: ScalarType::I64,
            static_count: None,
            axes: vec![0],
            static_extents: None,
        }],
    });

    let budget = SpaceOptDeviceBudgetConfig::default();
    let route = plan_device_space_opt_route(&spec, &clif, &budget).expect("route");
    let bundle = build_staged_bundle(&spec, &route, &budget, &clif).expect("bundle");
    let mut exec = CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("compile");
    let mut out = vec![0u8; 8];
    let mut pres = vec![0u8; 4];

    // Missing extent -> ResourceGuard with dispatch_count == 0.
    let err_missing_ext = exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("limits", &encode_i64s(&[0])),
            &mut out,
            &mut pres,
        )
        .expect_err("missing extent rejected");
    assert!(matches!(
        err_missing_ext,
        SpaceOptDispatchError::ResourceGuard { ref receipt, .. } if receipt.dispatch_count == 0
    ));

    // Extent = 2 (requires 16 bytes) but buffer only has 8 bytes -> ResourceGuard with dispatch_count == 0.
    let limits_bytes = encode_i64s(&[0]);
    let mut inputs = SpaceOptInvokeInputs::default().with_buffer("limits", &limits_bytes);
    inputs.extents.insert(("limits".to_owned(), 0), 2);
    let err_short = exec
        .invoke(&inputs, &mut out, &mut pres)
        .expect_err("short dynamic tensor rejected");
    assert!(matches!(
        err_short,
        SpaceOptDispatchError::ResourceGuard { ref receipt, .. } if receipt.dispatch_count == 0
    ));
}
