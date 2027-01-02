//! End-to-end verification for Space Optimization 6.8 (`#3106`).
//!
//! Exercises:
//! 1. On-disk corpus package `corpus/device/space-opt-6-8` lowered through
//!    `with_lowered_package_mir` and `kir_grid_units_with_space_opt_budget`
//!    under default and tight (16-byte) memory budgets.
//! 2. `CompiledCpuKirSpaceOpt` parity across Direct host oracle,
//!    `DenseFactored` (`ForceDense`), and `BoundedTiled` (`Auto`,
//!    `enable_work_counters = true`) on Extended Dials `[4, 3, 2]`, weak-bound
//!    all-equal `[4, 3, 2]`, and uneven `[13, 5, 3]` with repeated runtime
//!    target changes and constrained budgets.
//! 3. Always-on Metal MSL emission inspection (`faber_emit_metal`) for both
//!    `BoundedTiled` and `DenseFactored` on `[4, 3, 2]` and `[13, 5, 3]`,
//!    explicitly separated from optional physical Metal hardware execution.

#[path = "space_opt_metal_check.rs"]
mod space_opt_metal_check;

use crate::package::device::{
    device_program_with_emissions, kir_grid_units_with_space_opt_budget, space_opt_dispatch::*,
};
use faber_cli::package::with_interpreted_lowered_package_mir;
use faber_device_runtime::radix_device_core::backend::DeviceClass;
use faber_device_runtime::radix_device_core::discovery::{
    ComputeCapability, DeviceCapabilities, DtypeSurface,
};
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix_kir::{ScalarType, Target};
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowResidual,
};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceScratchLimits, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirDeviceTieBreak,
    MirDeviceUnaryFactor, MirFactorCaptureId, MirLocalId, kernel_entry_name,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(super) fn space_opt_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/space-opt-6-8")
}

fn cpu_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 0,
        collective_width: 1,
        unified_memory: false,
    }
}

fn slice_i64(offset_cells: u64, len_cells: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * 8,
        len_bytes: len_cells * 8,
    }
}

fn u_factor(
    axis: u32,
    extent: u64,
    off: u64,
    sq: i64,
    lin: i64,
    lo: i64,
    hi: i64,
) -> MirDeviceUnaryFactor {
    MirDeviceUnaryFactor {
        axis,
        extent,
        slice: slice_i64(off, extent),
        terms: vec![
            MirDeviceFactorTerm::AxisSquare { axis, coeff: sq },
            MirDeviceFactorTerm::AxisLinear { axis, coeff: lin },
        ],
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

fn p_factor(
    l: u32,
    r: u32,
    le: u64,
    re: u64,
    off: u64,
    coeff: i64,
    lo: i64,
    hi: i64,
) -> MirDevicePairFactor {
    MirDevicePairFactor {
        left_axis: l,
        right_axis: r,
        left_extent: le,
        right_extent: re,
        slice: slice_i64(off, le * re),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis: l,
            right_axis: r,
            coeff,
        }],
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

fn output_binding_for(op: MirDeviceSpaceExtremumOp, rank: u8) -> MirDeviceOutputBinding {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: MirDeviceIntWidth::I64,
                has_fallback: false,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank }
        }
    }
}

fn base_plan(
    op: MirDeviceSpaceExtremumOp,
    ordered_extents: Vec<u64>,
    axis_domains: Vec<MirDeviceAxisDomain>,
    hull: (i64, i64),
    const_val: i64,
    unary: Vec<MirDeviceUnaryFactor>,
    pairs: Vec<MirDevicePairFactor>,
    logical_cell_count: u64,
) -> MirDeviceSpaceFactorPlan {
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: output_binding_for(op, 3),
        ordered_extents,
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains,
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange {
            lo: hull.0,
            hi: hull.1,
        },
        proven_intermediate_hull: MirDeviceIntRange {
            lo: hull.0 - 50,
            hi: hull.1 + 50,
        },
        constant: MirDeviceConstantFactor {
            slice: slice_i64(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: const_val }],
            proven_range: MirDeviceIntRange {
                lo: const_val,
                hi: const_val,
            },
        },
        unary,
        pairs,
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count,
            padded_total_bytes: logical_cell_count * 8,
        },
    }
}

fn dials_domains() -> Vec<MirDeviceAxisDomain> {
    vec![
        MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 2, 9]),
        MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
        MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
    ]
}

pub(super) fn extended_dials_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    base_plan(
        op,
        vec![4, 3, 2],
        dials_domains(),
        (-300, 800),
        17,
        vec![
            u_factor(0, 4, 1, 5, -12, -108, 405),
            u_factor(1, 3, 5, 2, -6, -18, 18),
            u_factor(2, 2, 8, 5, -12, -24, 20),
        ],
        vec![
            p_factor(0, 1, 4, 3, 10, -2, -54, 0),
            p_factor(0, 2, 4, 2, 22, 10, 0, 180),
            p_factor(1, 2, 3, 2, 30, -2, -12, 0),
        ],
        36,
    )
}

fn weak_bound_dials_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    base_plan(
        op,
        vec![4, 3, 2],
        dials_domains(),
        (7, 7),
        7,
        Vec::new(),
        Vec::new(),
        1,
    )
}

fn range_axis(len: u64) -> MirDeviceAxisDomain {
    MirDeviceAxisDomain::Range {
        start: 0,
        step: 1,
        len,
    }
}

/// Uneven `[13, 5, 3]` (195 points) plan for both static quadratic and runtime `RowResiduals`.
pub(super) fn uneven_195_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    let (e0, e1, e2) = (13u64, 5u64, 3u64);
    let (u0, u1, u2) = (1u64, 1 + e0, 1 + e0 + e1);
    let (p01, p02, p12) = (u2 + e2, u2 + e2 + e0 * e1, u2 + e2 + e0 * e1 + e0 * e2);
    base_plan(
        op,
        vec![e0, e1, e2],
        vec![range_axis(e0), range_axis(e1), range_axis(e2)],
        (-400, 2500),
        21,
        vec![
            u_factor(0, e0, u0, 2, -8, -100, 300),
            u_factor(1, e1, u1, 2, -4, -20, 40),
            u_factor(2, e2, u2, 1, -2, -10, 10),
        ],
        vec![
            p_factor(0, 1, e0, e1, p01, -2, -120, 10),
            p_factor(0, 2, e0, e2, p02, 2, -10, 60),
            p_factor(1, 2, e1, e2, p12, -4, -40, 10),
        ],
        p12 + e1 * e2,
    )
}

fn make_row_residual(c0: i64, c1: i64, c2: i64) -> SpaceOptRowResidual {
    let axis_atoms = BTreeMap::from([
        (0, vec![SpaceOptRowAtom::AxisValue { coeff: c0 }]),
        (1, vec![SpaceOptRowAtom::AxisValue { coeff: c1 }]),
        (2, vec![SpaceOptRowAtom::AxisValue { coeff: c2 }]),
    ]);
    SpaceOptRowResidual {
        weight: None,
        constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
            capture: MirFactorCaptureId(0),
            row_dim: 0,
            coeff: -1,
        }],
        axis_atoms,
    }
}

fn uneven_shifted_row_residuals_source(op: MirDeviceSpaceExtremumOp) -> SpaceOptPrepSource {
    let mut plan = uneven_195_plan(op);
    plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 1,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![2],
        },
    }];
    SpaceOptPrepSource::RowResiduals {
        plan,
        capture_names: vec!["targets".to_owned()],
        row_extent: 2,
        scalar_constant: 0,
        residuals: vec![make_row_residual(1, 1, 1), make_row_residual(1, -2, 1)],
    }
}

fn domain_vals(plan: &MirDeviceSpaceFactorPlan, axis: usize) -> Vec<i64> {
    match &plan.axis_domains[axis] {
        MirDeviceAxisDomain::ExplicitValues(v) => v.clone(),
        MirDeviceAxisDomain::Range { start, step, len } => {
            (0..*len).map(|i| start + (i as i64) * step).collect()
        }
    }
}

fn host_oracle(
    plan: &MirDeviceSpaceFactorPlan,
    eval: impl Fn(i64, i64, i64) -> i64,
) -> (i64, u64, [u64; 3]) {
    let av = domain_vals(plan, 0);
    let bv = domain_vals(plan, 1);
    let cv = domain_vals(plan, 2);
    let (e0, e1, e2) = (av.len() as u64, bv.len() as u64, cv.len() as u64);

    let mut best: Option<(i64, u64, [u64; 3])> = None;
    for ia in 0..e0 {
        for ib in 0..e1 {
            for ic in 0..e2 {
                let ord = ia * (e1 * e2) + ib * e2 + ic;
                let score = eval(av[ia as usize], bv[ib as usize], cv[ic as usize]);
                let better = match best {
                    None => true,
                    Some((bs, bo, _)) => match plan.op {
                        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => {
                            score < bs || (score == bs && ord < bo)
                        }
                        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => {
                            score > bs || (score == bs && ord < bo)
                        }
                    },
                };
                if better {
                    best = Some((score, ord, [ia, ib, ic]));
                }
            }
        }
    }
    best.expect("non-empty space")
}

fn dials_oracle(plan: &MirDeviceSpaceFactorPlan) -> (i64, u64, [u64; 3]) {
    host_oracle(plan, |a, b, c| {
        let r1 = a + b + c - 4;
        let r2 = 2 * a - b + 2 * c - 1;
        r1 * r1 + r2 * r2
    })
}

fn uneven_shifted_oracle(
    plan: &MirDeviceSpaceFactorPlan,
    targets: [i64; 2],
) -> (i64, u64, [u64; 3]) {
    host_oracle(plan, |a, b, c| {
        targets
            .iter()
            .map(|&t| {
                let r1 = a + b + c - t;
                let r2 = a - 2 * b + c - t;
                r1 * r1 + r2 * r2
            })
            .sum()
    })
}

fn expected_output_vec(
    op: MirDeviceSpaceExtremumOp,
    arg_coords: ArgCoords,
    oracle: (i64, u64, [u64; 3]),
) -> Vec<i64> {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => vec![oracle.0],
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => match arg_coords {
            ArgCoords::Flat => vec![oracle.1 as i64],
            ArgCoords::RowMajor { .. } => {
                vec![oracle.2[0] as i64, oracle.2[1] as i64, oracle.2[2] as i64]
            }
        },
    }
}

pub(super) fn make_spec(
    name: &str,
    source: SpaceOptPrepSource,
    arg_coords: ArgCoords,
) -> SpaceOptDispatchSpec {
    let mut spec = SpaceOptDispatchSpec::new(name, source, "out", ScalarType::I64);
    spec.arg_coords = arg_coords;
    spec.result_presence_name = Some("present".to_owned());
    spec
}

fn decode_i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn decode_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

fn encode_i64s(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn run_and_record(
    rows: &mut Vec<String>,
    label: &str,
    exec: &mut CompiledCpuKirSpaceOpt,
    inputs: &SpaceOptInvokeInputs<'_>,
    expected: &[i64],
) -> SpaceOptDispatchReceipt {
    let mut out_buf = vec![0u8; expected.len() * 8];
    let mut pres_buf = vec![0u8; 4];
    let receipt = exec
        .invoke(inputs, &mut out_buf, &mut pres_buf)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    assert!(
        receipt.succeeded && decode_u32(&pres_buf) == 1,
        "{label}: {receipt:?}"
    );
    let got = decode_i64s(&out_buf);
    assert_eq!(got, expected, "{label}: result mismatch");
    assert!(
        receipt.peak_scratch_bytes <= receipt.budget_bytes,
        "{label}: scratch > budget"
    );
    let visited = receipt
        .scored_members
        .map_or_else(|| "all".to_owned(), |v| v.to_string());
    let admit = receipt.active_prefixes.map_or_else(
        || "-".to_owned(),
        |v| (v + receipt.seed_prefixes).to_string(),
    );
    let skip = receipt
        .skipped_prefixes
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    let tile = receipt
        .tile_len
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    rows.push(format!(
        "{label:<28} {:<10} {:<13} {visited:<8} {admit:<8} {skip:<8} {tile:<6} {:<8} {:<5} {:<5} {:<5} {got:?}",
        receipt.target_id, format!("{:?}", receipt.route), receipt.peak_scratch_bytes,
        receipt.dispatch_count, receipt.sync_count, receipt.readback_count,
    ));
    receipt
}

fn verify_corpus_kir_budget_lowering(pkg: &Path) {
    let config = Config::default().with_target(CodegenTarget::MirClif);
    with_interpreted_lowered_package_mir(&config, pkg, |lowered| {
        let (program, _, _, emissions) = device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let emissions: BTreeMap<String, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(u, e)| (u.entry.clone(), e))
            .collect();
        let entry_name = |fid| {
            let func = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == fid)
                .expect("kernel MIR fn");
            kernel_entry_name(func, &lowered.interner)
        };
        let has_stage_containing =
            |units: &crate::package::device::KirRowUnits, kname: &str, pat: &str| {
                units
                    .units
                    .values()
                    .find(|p| entry_name(p.function) == kname)
                    .expect("kernel in KirRowUnits")
                    .classes[0]
                    .0
                    .stages
                    .iter()
                    .any(|s| s.entry.contains(pat))
            };
        let has_prep = |units: &crate::package::device::KirRowUnits, kname: &str| {
            units
                .units
                .values()
                .find(|p| entry_name(p.function) == kname)
                .expect("kernel in KirRowUnits")
                .classes[0]
                .0
                .stages
                .iter()
                .any(|s| s.entry.ends_with("_prep") || s.entry.ends_with(".prep"))
        };
        let run_units = |budget: &SpaceOptDeviceBudgetConfig| {
            let mut sink = crate::package::device::ModuleSink::cpu(Vec::new());
            let units = kir_grid_units_with_space_opt_budget(
                &program.kernels,
                &emissions,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                lowered.validated.validation().types.as_table(),
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                (DeviceClass::Cpu, cpu_caps()),
                None,
                &mut sink,
                budget,
            )
            .expect("kir_grid_units");
            assert!(
                units.refused.is_empty() && units.not_yet.is_empty(),
                "{:?} {:?}",
                units.refused,
                units.not_yet
            );
            units
        };

        let default_units = run_units(&SpaceOptDeviceBudgetConfig::default());
        for admitted in [
            "dials_min",
            "dials_max",
            "dials_argmin",
            "dials_argmax",
            "ext_dials_min",
            "ext_dials_argmin",
            "weak_bound_min",
            "weak_bound_argmin",
            "uneven_min",
            "uneven_max",
            "uneven_argmin",
            "uneven_argmax",
            "hole_min",
            "hole_argmin",
        ] {
            assert!(
                has_prep(&default_units, admitted),
                "expected `{admitted}` to lower to space-opt KIR"
            );
        }
        assert!(
            !has_prep(&default_units, "uneven_shifted_min"),
            "runtime tensor capture stays ordinary"
        );
        for bounded_kernel in ["ext_dials_min", "uneven_min"] {
            assert!(
                has_stage_containing(&default_units, bounded_kernel, "prefix_bounds")
                    && has_stage_containing(&default_units, bounded_kernel, "suffix_partials"),
                "expected `{bounded_kernel}` to lower to BoundedTiled stages under default budget"
            );
        }

        let tight_units = run_units(&SpaceOptDeviceBudgetConfig {
            max_scratch_bytes: 16,
            ..Default::default()
        });
        for name in [
            "dials_min",
            "ext_dials_min",
            "uneven_min",
            "hole_min",
            "uneven_shifted_min",
        ] {
            assert!(
                !has_prep(&tight_units, name),
                "16B budget must fall back to ordinary grid_reduce for `{name}`"
            );
        }
    })
    .expect("corpus/device/space-opt-6-8 lowers cleanly");
}

fn compile_cpu_exec(
    spec: &SpaceOptDispatchSpec,
    budget: &SpaceOptDeviceBudgetConfig,
) -> CompiledCpuKirSpaceOpt {
    let clif = Target::cranelift();
    let route = plan_device_space_opt_route(spec, &clif, budget).expect("route");
    let bundle = build_staged_bundle(spec, &route, budget, &clif).expect("bundle");
    CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("compile")
}

#[test]
fn space_opt_6_8_cpu_kir_direct_ordinary_dense_and_bounded_parity_and_evidence() {
    verify_corpus_kir_budget_lowering(&space_opt_package());

    let clif = Target::cranelift();
    let mut evidence = Vec::new();

    // 1. Extended Dials [4, 3, 2]: strong bound prunes a=9 (scored_members == 18, skipped >= 1).
    for (op, arg_coords, label) in [
        (
            MirDeviceSpaceExtremumOp::Min,
            ArgCoords::Flat,
            "ext_dials_min",
        ),
        (
            MirDeviceSpaceExtremumOp::ArgMin,
            ArgCoords::RowMajor { rank: 3 },
            "ext_dials_argmin",
        ),
    ] {
        let plan = extended_dials_plan(op);
        let expected = expected_output_vec(op, arg_coords, dials_oracle(&plan));
        let spec = make_spec(
            label,
            SpaceOptPrepSource::FromMirPlan {
                plan,
                capture_names: Vec::new(),
            },
            arg_coords,
        );
        for (pref, tag) in [
            (SpaceOptDeviceRoutePreference::ForceDense, "dense"),
            (SpaceOptDeviceRoutePreference::Auto, "bounded"),
        ] {
            let budget = SpaceOptDeviceBudgetConfig {
                route_preference: pref,
                enable_work_counters: true,
                ..Default::default()
            };
            let mut exec = compile_cpu_exec(&spec, &budget);
            let receipt = run_and_record(
                &mut evidence,
                &format!("{label}/{tag}"),
                &mut exec,
                &SpaceOptInvokeInputs::default(),
                &expected,
            );
            if pref == SpaceOptDeviceRoutePreference::Auto {
                assert_eq!(receipt.route, SpaceOptExecutedRouteKind::BoundedTiled);
                assert!(receipt.skipped_prefixes.expect("skipped") >= 1);
                assert_eq!(receipt.scored_members, Some(18));
            } else {
                assert_eq!(receipt.route, SpaceOptExecutedRouteKind::DenseFactored);
            }
        }
    }

    // 2. Weak-bound all-equal [4, 3, 2]: skipped_prefixes == 0, earliest (0, 0, 0) wins.
    let weak_spec = make_spec(
        "weak_bound_argmin",
        SpaceOptPrepSource::FromMirPlan {
            plan: weak_bound_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let weak_budget = SpaceOptDeviceBudgetConfig {
        enable_work_counters: true,
        ..Default::default()
    };
    let mut weak_exec = compile_cpu_exec(&weak_spec, &weak_budget);
    let weak_receipt = run_and_record(
        &mut evidence,
        "weak_bound_argmin/bounded",
        &mut weak_exec,
        &SpaceOptInvokeInputs::default(),
        &[0, 0, 0],
    );
    assert_eq!(
        (weak_receipt.skipped_prefixes, weak_receipt.scored_members),
        (Some(0), Some(24))
    );

    // 3. Uneven [13, 5, 3] (195 points) with repeated runtime targets and constrained budget.
    let rr_source = uneven_shifted_row_residuals_source(MirDeviceSpaceExtremumOp::ArgMin);
    let rr_plan = rr_source.plan().clone();
    let rr_spec = make_spec("uneven_shifted", rr_source, ArgCoords::RowMajor { rank: 3 });

    let default_budget = SpaceOptDeviceBudgetConfig {
        enable_work_counters: true,
        ..Default::default()
    };
    let SpaceOptDeviceRoute::BoundedTiled(default_tile_plan) =
        plan_device_space_opt_route(&rr_spec, &clif, &default_budget).expect("default")
    else {
        panic!("expected BoundedTiled");
    };
    let tight_tile_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: default_tile_plan.peak_scratch_bytes.saturating_sub(32),
        enable_work_counters: true,
        ..Default::default()
    };
    let SpaceOptDeviceRoute::BoundedTiled(tight_tile_plan) =
        plan_device_space_opt_route(&rr_spec, &clif, &tight_tile_budget).expect("tight")
    else {
        panic!("expected constrained BoundedTiled");
    };
    assert!(tight_tile_plan.tile_len < default_tile_plan.tile_len);
    let dense_budget = SpaceOptDeviceBudgetConfig {
        route_preference: SpaceOptDeviceRoutePreference::ForceDense,
        ..Default::default()
    };

    for (tag, budget) in [
        ("bounded_default", default_budget),
        ("bounded_tight", tight_tile_budget),
        ("dense", dense_budget),
    ] {
        let mut exec = compile_cpu_exec(&rr_spec, &budget);
        for (tname, targets) in [("t1", [4i64, 2i64]), ("t2", [10i64, 1i64])] {
            let exp = expected_output_vec(
                MirDeviceSpaceExtremumOp::ArgMin,
                ArgCoords::RowMajor { rank: 3 },
                uneven_shifted_oracle(&rr_plan, targets),
            );
            let t_bytes = encode_i64s(&targets);
            let r = run_and_record(
                &mut evidence,
                &format!("uneven_195_{tname}/{tag}"),
                &mut exec,
                &SpaceOptInvokeInputs::default().with_buffer("targets", &t_bytes),
                &exp,
            );
            if tag != "dense" {
                assert_eq!(
                    r.active_prefixes.unwrap() + r.skipped_prefixes.unwrap() + r.seed_prefixes,
                    13
                );
            }
        }
    }

    println!(
        "{:<28} {:<10} {:<13} {:<8} {:<8} {:<8} {:<6} {:<8} {:<5} {:<5} {:<5} {}",
        "case",
        "device",
        "route",
        "visited",
        "admit",
        "skip",
        "tile",
        "scratch",
        "disp",
        "sync",
        "read",
        "result"
    );
    for line in &evidence {
        println!("{line}");
    }
    println!("cpu_kir_executed = PASS ({} runs verified)", evidence.len());
}

#[test]
fn space_opt_6_8_metal_msl_inspection_and_optional_hardware_parity() {
    space_opt_metal_check::run_metal_msl_and_hardware_suite();
}
