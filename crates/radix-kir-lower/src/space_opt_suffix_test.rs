//! Focused execution tests for `space_opt_suffix` (`#3104`) on BOTH
//! KIR Oracle and Cranelift CPU KIR. Zero embedded Faber source.

use crate::grid_reduce::ArgCoords;
use crate::space_opt_bounds::{
    SpaceOptPrefixBoundsConfig, build_row_extrema_and_prefix_bounds_stages,
};
use crate::space_opt_compact::{SpaceOptCompactConfig, build_survivor_compaction_stages};
use crate::space_opt_dense::{
    SpaceOptDenseConfig, SpaceOptDenseMembership, build_dense_space_fold,
};
use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom,
    SpaceOptRowResidual, build_factor_prep_stage,
};
use crate::space_opt_suffix::{
    SpaceOptIncumbentBuffers, SpaceOptIncumbentSource, SpaceOptSuffixConfig,
    build_suffix_fold_program, build_suffix_fold_stages,
};
use radix_kir::build::ProgramBuilder;
use radix_kir::build::expr::{and, eq, lit_u64, not};
use radix_kir::ir::VarId;
use radix_kir::printer::BindingSource;
use radix_kir::{Program, ScalarType, Target};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::compile_lane_stage;
use radix_kir_oracle::{Buffer, Memory, Value, run as run_oracle};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceScratchLimits, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirDeviceTieBreak,
    MirDeviceUnaryFactor, MirFactorCaptureId, MirLocalId,
};
use std::collections::{BTreeMap, HashMap};

fn slice(offset_cells: u64, len_cells: u64, cb: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * cb,
        len_bytes: len_cells * cb,
    }
}

fn u_factor(
    axis: u32,
    extent: u64,
    off: u64,
    terms: Vec<MirDeviceFactorTerm>,
    lo: i64,
    hi: i64,
) -> MirDeviceUnaryFactor {
    MirDeviceUnaryFactor {
        axis,
        extent,
        slice: slice(off, extent, 8),
        terms,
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
        slice: slice(off, le * re, 8),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis: l,
            right_axis: r,
            coeff,
        }],
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

fn dials_plan(
    op: MirDeviceSpaceExtremumOp,
    extents: Vec<u64>,
    a_vals: Vec<i64>,
    has_fallback: bool,
) -> MirDeviceSpaceFactorPlan {
    let (e0, e1, e2) = (extents[0], extents[1], extents[2]);
    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: MirDeviceIntWidth::I64,
                has_fallback,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank: 3 }
        }
    };
    let (u0, u1, u2) = (1u64, 1 + e0, 1 + e0 + e1);
    let (p01, p02, p12) = (u2 + e2, u2 + e2 + e0 * e1, u2 + e2 + e0 * e1 + e0 * e2);
    let total_cells = p12 + e1 * e2;
    let sq = |axis, coeff| MirDeviceFactorTerm::AxisSquare { axis, coeff };
    let lin = |axis, coeff| MirDeviceFactorTerm::AxisLinear { axis, coeff };

    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding,
        ordered_extents: extents,
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(a_vals),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -300, hi: 700 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -350, hi: 750 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 8),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            u_factor(0, e0, u0, vec![sq(0, 5), lin(0, -12)], -120, 420),
            u_factor(1, e1, u1, vec![sq(1, 2), lin(1, -6)], -20, 20),
            u_factor(2, e2, u2, vec![sq(2, 5), lin(2, -12)], -24, 20),
        ],
        pairs: vec![
            p_factor(0, 1, e0, e1, p01, -2, -60, 12),
            p_factor(0, 2, e0, e2, p02, 10, 0, 180),
            p_factor(1, 2, e1, e2, p12, -2, -12, 6),
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: total_cells,
            padded_total_bytes: total_cells * 8,
        },
    }
}

fn rank4_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: MirDeviceIntWidth::I64,
                has_fallback: false,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank: 4 }
        }
    };
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding,
        ordered_extents: vec![3, 2, 2, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2), MirLocalId(3)],
        term_binder: MirLocalId(4),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![2, -1, 1]),
            MirDeviceAxisDomain::ExplicitValues(vec![1, -1]),
            MirDeviceAxisDomain::ExplicitValues(vec![3, 0]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -100, hi: 200 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 200 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 8),
            terms: vec![MirDeviceFactorTerm::Constant { value: 4 }],
            proven_range: MirDeviceIntRange { lo: 4, hi: 4 },
        },
        unary: vec![
            u_factor(
                0,
                3,
                1,
                vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 3 }],
                0,
                12,
            ),
            u_factor(
                1,
                2,
                4,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -2 }],
                -2,
                2,
            ),
            u_factor(
                2,
                2,
                6,
                vec![MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 1 }],
                0,
                9,
            ),
            u_factor(
                3,
                2,
                8,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 3, coeff: 5 }],
                0,
                10,
            ),
        ],
        pairs: vec![p_factor(0, 3, 3, 2, 10, -1, -4, 2)],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 16,
            padded_total_bytes: 16 * 8,
        },
    }
}

fn encode_u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn encode_u64s(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn encode_i64s(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn encode_ids(vals: &[u64], id_scalar: ScalarType) -> Vec<u8> {
    if id_scalar == ScalarType::U32 {
        encode_u32s(&vals.iter().map(|&v| v as u32).collect::<Vec<_>>())
    } else {
        encode_u64s(vals)
    }
}
fn decode_u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn decode_i64s(b: &[u8]) -> Vec<i64> {
    b.chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}
fn decode_u64s(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn run_clif_stages(
    program: &Program,
    target: &Target,
    buffers: &mut HashMap<String, Vec<u8>>,
    scalars: &HashMap<String, Vec<u8>>,
) {
    let mut scratches: HashMap<String, Vec<u8>> = program
        .scratch
        .iter()
        .map(|s| {
            let len = s.len.literal().expect("lit").expect("len") as usize;
            (
                s.name.clone(),
                vec![0xAAu8; len * s.elem.size_bytes() as usize],
            )
        })
        .collect();

    for (stage_idx, stage) in program.stages.iter().enumerate() {
        let compiled = compile_lane_stage(program, target, stage_idx).expect("compile clif stage");
        let grid_x = stage
            .launch
            .grid
            .get(0)
            .and_then(|s| s.literal().ok().flatten())
            .expect("grid_x");
        let constants: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .filter_map(|b| match &b.source {
                BindingSource::Constants(block) => {
                    let mut bytes = vec![0u8; block.size as usize];
                    for entry in &block.entries {
                        let radix_kir::ConstantValue::Scalar { name, .. } = &entry.value else {
                            panic!()
                        };
                        let val = scalars.get(name).expect("scalar");
                        bytes[entry.offset as usize..entry.offset as usize + val.len()]
                            .copy_from_slice(val);
                    }
                    Some(bytes)
                }
                _ => None,
            })
            .collect();

        let mut const_idx = 0usize;
        let rows: Vec<PackedArgRepr> = compiled
            .stage
            .bindings
            .iter()
            .map(|b| match &b.source {
                BindingSource::Param(radix_kir::param::BoundParam::Buffer { name, .. }) => {
                    let buf = buffers.get_mut(name).expect("buffer");
                    PackedArgRepr {
                        read: buf.as_ptr(),
                        scratch: buf.as_mut_ptr(),
                        len: buf.len(),
                        element: 0,
                    }
                }
                BindingSource::Scratch(name) => {
                    let buf = scratches.get_mut(name).expect("scratch");
                    PackedArgRepr {
                        read: buf.as_ptr(),
                        scratch: buf.as_mut_ptr(),
                        len: buf.len(),
                        element: 1,
                    }
                }
                BindingSource::Constants(_) => {
                    let bytes = &constants[const_idx];
                    const_idx += 1;
                    PackedArgRepr {
                        read: bytes.as_ptr(),
                        scratch: std::ptr::null_mut(),
                        len: bytes.len(),
                        element: 0,
                    }
                }
                other => panic!("unexpected binding: {other:?}"),
            })
            .collect();

        let mut status = [u32::MAX; 4];
        unsafe { (compiled.entry())(0, grid_x, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        assert_eq!(
            status[abi::STATUS_KIND],
            abi::STATUS_OK,
            "stage {stage_idx} faulted: {status:?}"
        );
    }
}

fn run_dense_reference(
    plan: MirDeviceSpaceFactorPlan,
    arg_coords: ArgCoords,
    membership: Option<SpaceOptDenseMembership>,
    target: &Target,
) -> (u32, Vec<i64>) {
    let mut cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("dense_ref", 4096),
        "out",
        ScalarType::I64,
        16384,
    );
    cfg.arg_coords = arg_coords;
    cfg.result_presence_name = Some("present".to_owned());
    cfg.membership = membership;

    let (prog, _) = build_dense_space_fold(&cfg, target).expect("dense ref");
    let out_len = match arg_coords {
        ArgCoords::Flat => 1,
        ArgCoords::RowMajor { rank } => usize::from(rank),
    };
    let mut mem = Memory::new()
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, out_len))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    let exec = run_oracle(&prog, &mut mem).expect("dense oracle");
    assert_eq!(exec.fault, None);
    (
        mem.buffers["present"].u32s()[0],
        decode_i64s(mem.buffers["out"].bytes()),
    )
}

#[test]
fn space_opt_6_6_reversed_survivors_ties_seeded_incumbent_and_dense_parity() {
    let clif = Target::cranelift();
    let metal = Target::metal();

    let make_mem = |surv: &[u64],
                    id_scalar: ScalarType,
                    count_scalar: ScalarType,
                    out_len: usize| {
        Memory::new()
            .with_buffer(
                "survivor_ids",
                Buffer::from_bytes(id_scalar, encode_ids(surv, id_scalar)),
            )
            .with_buffer(
                "active_count",
                Buffer::from_bytes(count_scalar, encode_ids(&[surv.len() as u64], count_scalar)),
            )
            .with_buffer("out", Buffer::zeroed(ScalarType::I64, out_len))
            .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1))
            .with_buffer("scored_count", Buffer::zeroed(ScalarType::U64, 1))
    };

    // 1. Dense parity across all 4 ops, W in {1, 2, 4, 8}, reversed survivor order, and rank-3 / rank-4 grids.
    for op in [
        MirDeviceSpaceExtremumOp::Min,
        MirDeviceSpaceExtremumOp::Max,
        MirDeviceSpaceExtremumOp::ArgMin,
        MirDeviceSpaceExtremumOp::ArgMax,
    ] {
        for (plan, split_depth, survivors, arg_coords) in [
            (
                dials_plan(op, vec![3, 3, 2], vec![0, 2, 1], false),
                1usize,
                vec![2u64, 1, 0],
                ArgCoords::Flat,
            ),
            (
                dials_plan(op, vec![3, 3, 2], vec![0, 2, 1], false),
                1usize,
                vec![2u64, 1, 0],
                ArgCoords::RowMajor { rank: 3 },
            ),
            (
                rank4_plan(op),
                2usize,
                vec![5u64, 4, 3, 2, 1, 0],
                ArgCoords::RowMajor { rank: 4 },
            ),
        ] {
            if matches!(
                op,
                MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max
            ) && arg_coords != ArgCoords::Flat
            {
                continue;
            }
            let (exp_present, exp_out) = run_dense_reference(plan.clone(), arg_coords, None, &clif);
            let out_len = exp_out.len();

            for max_wg in [1u32, 2, 4, 8] {
                for (count_scalar, id_scalar) in [
                    (ScalarType::U32, ScalarType::U64),
                    (ScalarType::U64, ScalarType::U32),
                ] {
                    let mut cfg = SpaceOptSuffixConfig::new(
                        SpaceOptPrepSource::FromMirPlan {
                            plan: plan.clone(),
                            capture_names: Vec::new(),
                        },
                        SpaceOptPrepConfig::new("suffix_parity", 4096),
                        split_depth,
                        survivors.len() as u64,
                        "out",
                        ScalarType::I64,
                        16384,
                    );
                    cfg.count_scalar = count_scalar;
                    cfg.id_scalar = id_scalar;
                    cfg.arg_coords = arg_coords;
                    cfg.result_presence_name = Some("present".to_owned());
                    cfg.scored_count_output_name = Some("scored_count".to_owned());
                    cfg.max_workgroups = max_wg;

                    let (clif_prog, clif_layout) =
                        build_suffix_fold_program(&cfg, &clif).expect("clif suffix fold");
                    let mut metal_cfg = cfg.clone();
                    metal_cfg.workgroup_x_override = Some(8);
                    let (metal_prog, metal_layout) =
                        build_suffix_fold_program(&metal_cfg, &metal).expect("metal suffix fold");
                    assert_eq!(clif_layout.workgroup_x, 1);
                    assert_eq!(metal_layout.workgroup_x, 8);

                    for (prog, tag) in [(&clif_prog, "clif-oracle"), (&metal_prog, "metal-oracle")]
                    {
                        let mut mem = make_mem(&survivors, id_scalar, count_scalar, out_len);
                        let exec = run_oracle(prog, &mut mem).expect("oracle run");
                        assert_eq!(exec.fault, None, "{tag} faulted");
                        assert_eq!(mem.buffers["present"].u32s(), &[exp_present], "{tag}");
                        assert_eq!(decode_i64s(mem.buffers["out"].bytes()), exp_out, "{tag}");
                        assert_eq!(
                            decode_u64s(mem.buffers["scored_count"].bytes()),
                            vec![clif_layout.domain_capacity],
                            "{tag}"
                        );
                    }

                    let mut bufs = HashMap::from([
                        ("survivor_ids".to_owned(), encode_ids(&survivors, id_scalar)),
                        (
                            "active_count".to_owned(),
                            encode_ids(&[survivors.len() as u64], count_scalar),
                        ),
                        ("out".to_owned(), vec![0u8; out_len * 8]),
                        ("present".to_owned(), vec![0u8; 4]),
                        ("scored_count".to_owned(), vec![0u8; 8]),
                    ]);
                    run_clif_stages(&clif_prog, &clif, &mut bufs, &HashMap::new());
                    assert_eq!(decode_u32s(&bufs["present"]), vec![exp_present]);
                    assert_eq!(decode_i64s(&bufs["out"]), exp_out);
                    assert_eq!(
                        decode_u64s(&bufs["scored_count"]),
                        vec![clif_layout.domain_capacity]
                    );
                }
            }
        }
    }

    // 2. Reversed subset [2, 0] on Dials [3,3,2] and seeded incumbent tie-breaking.
    let tie_plan = dials_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        vec![3, 3, 2],
        vec![0, 1, 2],
        false,
    );
    let mut tie_cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: tie_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("tie_incumbent", 4096),
        1,
        4,
        "out",
        ScalarType::I64,
        16384,
    );
    tie_cfg.arg_coords = ArgCoords::RowMajor { rank: 3 };
    tie_cfg.result_presence_name = Some("present".to_owned());
    tie_cfg.scored_count_output_name = Some("scored_count".to_owned());
    tie_cfg.incumbent = SpaceOptIncumbentSource::ScalarParams {
        valid_param: "inc_valid".to_owned(),
        score_param: "inc_score".to_owned(),
        ordinal_param: "inc_ord".to_owned(),
    };
    tie_cfg.max_workgroups = 4;

    let (tie_clif, _) = build_suffix_fold_program(&tie_cfg, &clif).expect("clif tie");
    let mut tie_metal_cfg = tie_cfg.clone();
    tie_metal_cfg.workgroup_x_override = Some(8);
    let (tie_metal, _) = build_suffix_fold_program(&tie_metal_cfg, &metal).expect("metal tie");

    for (surv, inc_v, inc_s, inc_o, exp_coords, exp_scored) in [
        (vec![2u64, 0], 0u32, 0i64, 0u64, vec![0i64, 2, 1], 12u64),
        (vec![0u64], 1u32, 1i64, 16u64, vec![0i64, 2, 1], 6u64),
        (vec![2u64], 1u32, 1i64, 5u64, vec![0i64, 2, 1], 6u64),
    ] {
        for prog in [&tie_clif, &tie_metal] {
            let mut mem = make_mem(&surv, ScalarType::U64, ScalarType::U32, 3)
                .with_scalar("inc_valid", Value::Int(i128::from(inc_v)))
                .with_scalar("inc_score", Value::Int(i128::from(inc_s)))
                .with_scalar("inc_ord", Value::Int(i128::from(inc_o)));
            let exec = run_oracle(prog, &mut mem).expect("oracle tie");
            assert_eq!(exec.fault, None);
            assert_eq!(mem.buffers["present"].u32s(), &[1]);
            assert_eq!(decode_i64s(mem.buffers["out"].bytes()), exp_coords);
            assert_eq!(
                decode_u64s(mem.buffers["scored_count"].bytes()),
                vec![exp_scored]
            );
        }

        let mut bufs = HashMap::from([
            ("survivor_ids".to_owned(), encode_u64s(&surv)),
            ("active_count".to_owned(), encode_u32s(&[surv.len() as u32])),
            ("out".to_owned(), vec![0u8; 24]),
            ("present".to_owned(), vec![0u8; 4]),
            ("scored_count".to_owned(), vec![0u8; 8]),
        ]);
        let scalars = HashMap::from([
            ("inc_valid".to_owned(), inc_v.to_le_bytes().to_vec()),
            ("inc_score".to_owned(), inc_s.to_le_bytes().to_vec()),
            ("inc_ord".to_owned(), inc_o.to_le_bytes().to_vec()),
        ]);
        run_clif_stages(&tie_clif, &clif, &mut bufs, &scalars);
        assert_eq!(decode_u32s(&bufs["present"]), vec![1]);
        assert_eq!(decode_i64s(&bufs["out"]), exp_coords);
        assert_eq!(decode_u64s(&bufs["scored_count"]), vec![exp_scored]);
    }
}

#[test]
fn space_opt_6_6_empty_tile_empty_domain_single_last_survivor_and_coverage() {
    let clif = Target::cranelift();
    let metal = Target::metal();

    // 1. Empty tile (active_count = 0, poisoned survivor_ids = [999999]) preserves valid incumbent,
    // and absent incumbent (or all-masked surviving suffixes) returns present = 0 / fallback!
    let base_plan = dials_plan(
        MirDeviceSpaceExtremumOp::Min,
        vec![4, 3, 2],
        vec![0, 2, 1, 9],
        true,
    );
    let mut fb_cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: base_plan.clone(),
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("empty_tile", 4096),
        1,
        4,
        "out",
        ScalarType::I64,
        16384,
    );
    fb_cfg.fallback = Some(-77);
    fb_cfg.result_presence_name = Some("present".to_owned());
    fb_cfg.scored_count_output_name = Some("scored_count".to_owned());
    fb_cfg.incumbent = SpaceOptIncumbentSource::Buffers {
        valid_buf: "inc_v".to_owned(),
        score_buf: "inc_s".to_owned(),
        ordinal_buf: "inc_o".to_owned(),
    };
    fb_cfg.incumbent_out = Some(SpaceOptIncumbentBuffers {
        valid_buf: "next_v".to_owned(),
        score_buf: "next_s".to_owned(),
        ordinal_buf: "next_o".to_owned(),
    });
    fb_cfg.max_workgroups = 4;

    let (fb_clif, _) = build_suffix_fold_program(&fb_cfg, &clif).expect("clif empty tile");
    let mut fb_metal_cfg = fb_cfg.clone();
    fb_metal_cfg.workgroup_x_override = Some(8);
    let (fb_metal, _) = build_suffix_fold_program(&fb_metal_cfg, &metal).expect("metal empty tile");

    let empty_tile_mem = |surv: &[u64], active: u32, inc_v: u32, inc_s: i64, inc_o: u64| {
        let mut m = Memory::new();
        for (n, t, b) in [
            ("survivor_ids", ScalarType::U64, encode_u64s(surv)),
            ("active_count", ScalarType::U32, encode_u32s(&[active])),
            ("inc_v", ScalarType::U32, encode_u32s(&[inc_v])),
            ("inc_s", ScalarType::I64, encode_i64s(&[inc_s])),
            ("inc_o", ScalarType::U64, encode_u64s(&[inc_o])),
        ] {
            m = m.with_buffer(n, Buffer::from_bytes(t, b));
        }
        for (n, t) in [
            ("out", ScalarType::I64),
            ("present", ScalarType::U32),
            ("next_v", ScalarType::U32),
            ("next_s", ScalarType::I64),
            ("next_o", ScalarType::U64),
            ("scored_count", ScalarType::U64),
        ] {
            m = m.with_buffer(n, Buffer::zeroed(t, 1));
        }
        m
    };

    for (inc_v, inc_s, inc_o, exp_p, exp_out) in [
        (1u32, 42i64, 5u64, 1u32, 42i64),
        (0u32, 999i64, 999u64, 0u32, -77i64),
    ] {
        for prog in [&fb_clif, &fb_metal] {
            let mut mem = empty_tile_mem(
                &[999_999, 888_888, 777_777, 666_666],
                0,
                inc_v,
                inc_s,
                inc_o,
            );
            let exec = run_oracle(prog, &mut mem).expect("empty tile oracle");
            assert_eq!(exec.fault, None);
            assert_eq!(mem.buffers["present"].u32s(), &[exp_p]);
            assert_eq!(decode_i64s(mem.buffers["out"].bytes()), vec![exp_out]);
            assert_eq!(mem.buffers["next_v"].u32s(), &[exp_p]);
            assert_eq!(decode_u64s(mem.buffers["scored_count"].bytes()), vec![0]);
        }
    }

    // 2. Single survivor in last slot (active_count = 1, survivor_ids = [3]) on [4,3,2] -> scored_count == 6.
    // 3. Surviving prefix masked completely by hole -> empty result (present = 0, fallback = -77, scored_count = 0).
    let (p0, p1, p2) = (VarId(0), VarId(1), VarId(2));
    let mut masked_plan = base_plan.clone();
    masked_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut masked_cfg = fb_cfg.clone();
    masked_cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
        plan: masked_plan,
        capture_names: Vec::new(),
    };
    masked_cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: not(eq(radix_kir::Expr::Var(p0), lit_u64(3))),
        captures: Vec::new(),
    });
    let (masked_prog, _) = build_suffix_fold_program(&masked_cfg, &clif).expect("masked all");
    let mut mem_masked = empty_tile_mem(&[3, 999_999], 1, 0, 0, 0);
    let exec_m = run_oracle(&masked_prog, &mut mem_masked).expect("masked all oracle");
    assert_eq!(exec_m.fault, None);
    assert_eq!(mem_masked.buffers["present"].u32s(), &[0]);
    assert_eq!(decode_i64s(mem_masked.buffers["out"].bytes()), vec![-77]);
    assert_eq!(
        decode_u64s(mem_masked.buffers["scored_count"].bytes()),
        vec![0]
    );

    // Single survivor [3] without mask: exact 6 points scored.
    let mut single_bufs = HashMap::from([
        ("survivor_ids".to_owned(), encode_u64s(&[3, 999_999, 0, 0])),
        ("active_count".to_owned(), encode_u32s(&[1])),
        ("inc_v".to_owned(), encode_u32s(&[0])),
        ("inc_s".to_owned(), encode_i64s(&[0])),
        ("inc_o".to_owned(), encode_u64s(&[0])),
        ("out".to_owned(), vec![0u8; 8]),
        ("present".to_owned(), vec![0u8; 4]),
        ("next_v".to_owned(), vec![0u8; 4]),
        ("next_s".to_owned(), vec![0u8; 8]),
        ("next_o".to_owned(), vec![0u8; 8]),
        ("scored_count".to_owned(), vec![0u8; 8]),
    ]);
    run_clif_stages(&fb_clif, &clif, &mut single_bufs, &HashMap::new());
    assert_eq!(decode_u32s(&single_bufs["present"]), vec![1]);
    assert_eq!(decode_u64s(&single_bufs["scored_count"]), vec![6]);

    // 4. Full 6-stage pipeline composition (prep -> row_extrema -> prefix_bounds -> compact -> suffix_partials -> combine)
    // on extended Dials [4,3,2] (24 points, a=9 eliminated with incumbent=1): active_count==3, scored_count==18, 18+6==24;
    // then repeat with a static hole in a=0..2: scored_count==17, 17+1+6==24!
    for hole_in_survivor in [false, true] {
        let mut ext_plan = dials_plan(
            MirDeviceSpaceExtremumOp::ArgMin,
            vec![4, 3, 2],
            vec![0, 2, 1, 9],
            false,
        );
        if hole_in_survivor {
            ext_plan.membership = MirDeviceMembership::PredicateHelper {
                predicate_captures: 0,
            };
        }
        let prep_source = SpaceOptPrepSource::FromMirPlan {
            plan: ext_plan,
            capture_names: Vec::new(),
        };
        let prep_cfg = SpaceOptPrepConfig::new("pipe6", 4096);
        let (factor_scratch, prep_stage, prep_layout) =
            build_factor_prep_stage(&prep_source, &prep_cfg, &metal).expect("prep");

        let mut bounds_cfg =
            SpaceOptPrefixBoundsConfig::new(prep_source.clone(), prep_cfg.clone(), 1, 4, 16384);
        bounds_cfg.allow_masked_dense_table_reads = hole_in_survivor;
        let (re_scratch, re_stage, pb_stage, _) =
            build_row_extrema_and_prefix_bounds_stages(&bounds_cfg, &prep_layout, &metal)
                .expect("bounds");

        let compact_cfg = SpaceOptCompactConfig::new("pipe6", 4, 16384);
        let compact_stages =
            build_survivor_compaction_stages(&compact_cfg, &metal).expect("compact");

        let mut suffix_cfg = SpaceOptSuffixConfig::new(
            prep_source,
            prep_cfg.clone(),
            1,
            4,
            "out",
            ScalarType::I64,
            16384,
        );
        suffix_cfg.arg_coords = ArgCoords::RowMajor { rank: 3 };
        suffix_cfg.result_presence_name = Some("present".to_owned());
        suffix_cfg.scored_count_output_name = Some("scored_count".to_owned());
        suffix_cfg.max_workgroups = 4;
        if hole_in_survivor {
            // Hole at (0, 2, 1) -> winner shifts to (1, 2, 0) i.e. coords [1, 2, 0] with score 1!
            suffix_cfg.membership = Some(SpaceOptDenseMembership {
                coords: vec![p0, p1, p2],
                block: Vec::new(),
                value: not(and(
                    eq(radix_kir::Expr::Var(p0), lit_u64(0)),
                    and(
                        eq(radix_kir::Expr::Var(p1), lit_u64(2)),
                        eq(radix_kir::Expr::Var(p2), lit_u64(1)),
                    ),
                )),
                captures: Vec::new(),
            });
        }
        let suffix_stages =
            build_suffix_fold_stages(&suffix_cfg, &prep_layout, &metal).expect("suffix stages");

        let mut pb = ProgramBuilder::new("pipe6", &metal, prep_cfg.tier);
        pb.determinism(prep_cfg.determinism);
        pb.scratch(
            &factor_scratch.name,
            factor_scratch.elem,
            factor_scratch.len,
            factor_scratch.init,
        );
        if let Some(re) = re_scratch {
            pb.scratch(&re.name, re.elem, re.len, re.init);
        }
        for cs in [
            &compact_stages.local_offsets_scratch,
            &compact_stages.group_counts_scratch,
            &compact_stages.group_offsets_scratch,
        ] {
            pb.scratch(&cs.name, cs.elem.clone(), cs.len.clone(), cs.init);
        }
        suffix_stages.declare_scratches_on(&mut pb);

        let mut prog = pb.build();
        prog.stages.push(prep_stage);
        if let Some(re) = re_stage {
            prog.stages.push(re);
        }
        prog.stages.push(pb_stage);
        prog.stages.push(compact_stages.local_scan_stage);
        prog.stages.push(compact_stages.group_offsets_stage);
        prog.stages.push(compact_stages.scatter_stage);
        prog.stages.push(suffix_stages.suffix_partials_stage);
        prog.stages.push(suffix_stages.combine_stage);
        radix_kir::validate(&prog, &metal).expect("composed 6-stage program validates");

        let mut mem = Memory::new()
            .with_buffer("survivor_flags", Buffer::zeroed(ScalarType::U32, 4))
            .with_buffer("survivor_ids", Buffer::zeroed(ScalarType::U64, 4))
            .with_buffer("active_count", Buffer::zeroed(ScalarType::U32, 1))
            .with_buffer("out", Buffer::zeroed(ScalarType::I64, 3))
            .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1))
            .with_buffer("scored_count", Buffer::zeroed(ScalarType::U64, 1))
            .with_scalar("prefix_offset", Value::Int(0))
            .with_scalar("tile_len", Value::Int(4))
            .with_scalar("incumbent_valid", Value::Int(1))
            .with_scalar("incumbent_score", Value::Int(1));
        let exec = run_oracle(&prog, &mut mem).expect("6-stage oracle");
        assert_eq!(exec.fault, None);
        assert_eq!(mem.buffers["present"].u32s(), &[1]);
        assert_eq!(mem.buffers["active_count"].u32s(), &[3]);
        let expected_coords = if hole_in_survivor {
            vec![1i64, 2, 0]
        } else {
            vec![0i64, 2, 1]
        };
        let expected_scored = if hole_in_survivor { 17u64 } else { 18u64 };
        assert_eq!(decode_i64s(mem.buffers["out"].bytes()), expected_coords);
        assert_eq!(
            decode_u64s(mem.buffers["scored_count"].bytes()),
            vec![expected_scored]
        );
    }

    // 5. Multi-tile device chaining (tile 0 -> tile 1 via Buffers + incumbent_out) & RowResiduals checked arithmetic.
    let mut row_plan = dials_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        vec![4, 3, 2],
        vec![0, 2, 1, 9],
        false,
    );
    row_plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 1,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![1],
        },
    }];
    let mut axis_atoms = BTreeMap::new();
    axis_atoms.insert(0, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    axis_atoms.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    axis_atoms.insert(2, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    let row_source = SpaceOptPrepSource::RowResiduals {
        plan: row_plan.clone(),
        capture_names: vec!["target".to_owned()],
        row_extent: 1,
        scalar_constant: 0,
        residuals: vec![SpaceOptRowResidual {
            weight: None,
            constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
                capture: MirFactorCaptureId(0),
                row_dim: 0,
                coeff: -1,
            }],
            axis_atoms,
        }],
    };
    let mut dense_row_cfg = SpaceOptDenseConfig::new(
        row_source.clone(),
        SpaceOptPrepConfig::new("row_dense", 4096),
        "out",
        ScalarType::I64,
        16384,
    );
    dense_row_cfg.arg_coords = ArgCoords::Flat;
    dense_row_cfg.result_presence_name = Some("present".to_owned());
    let (dense_row_prog, _) = build_dense_space_fold(&dense_row_cfg, &clif).expect("dense row");
    let mut dense_mem = Memory::new()
        .with_buffer(
            "target",
            Buffer::from_bytes(ScalarType::I64, encode_i64s(&[4])),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    run_oracle(&dense_row_prog, &mut dense_mem).expect("dense row oracle");
    let exp_row_ord = decode_i64s(dense_mem.buffers["out"].bytes());

    // Tile 0 runs [2, 3], writes incumbent_out (chaining_v/s/o); Tile 1 consumes chaining_v/s/o on [1, 0].
    let mut tile0_cfg = SpaceOptSuffixConfig::new(
        row_source.clone(),
        SpaceOptPrepConfig::new("tile0", 4096),
        1,
        2,
        "out0",
        ScalarType::I64,
        16384,
    );
    tile0_cfg.result_presence_name = Some("pres0".to_owned());
    tile0_cfg.incumbent_out = Some(SpaceOptIncumbentBuffers {
        valid_buf: "chain_v".to_owned(),
        score_buf: "chain_s".to_owned(),
        ordinal_buf: "chain_o".to_owned(),
    });
    let mut tile1_cfg = SpaceOptSuffixConfig::new(
        row_source,
        SpaceOptPrepConfig::new("tile1", 4096),
        1,
        2,
        "out1",
        ScalarType::I64,
        16384,
    );
    tile1_cfg.result_presence_name = Some("pres1".to_owned());
    tile1_cfg.incumbent = SpaceOptIncumbentSource::Buffers {
        valid_buf: "chain_v".to_owned(),
        score_buf: "chain_s".to_owned(),
        ordinal_buf: "chain_o".to_owned(),
    };

    let (t0_prog, _) = build_suffix_fold_program(&tile0_cfg, &clif).expect("tile0");
    let (t1_prog, _) = build_suffix_fold_program(&tile1_cfg, &clif).expect("tile1");

    let mut chain_bufs = HashMap::new();
    for (n, v) in [
        ("target", encode_i64s(&[4])),
        ("survivor_ids", encode_u64s(&[2, 3])),
        ("active_count", encode_u32s(&[2])),
        ("out0", vec![0u8; 8]),
        ("pres0", vec![0u8; 4]),
        ("chain_v", vec![0u8; 4]),
        ("chain_s", vec![0u8; 8]),
        ("chain_o", vec![0u8; 8]),
    ] {
        chain_bufs.insert(n.to_owned(), v);
    }
    run_clif_stages(&t0_prog, &clif, &mut chain_bufs, &HashMap::new());

    chain_bufs.insert("survivor_ids".to_owned(), encode_u64s(&[1, 0]));
    chain_bufs.insert("out1".to_owned(), vec![0u8; 8]);
    chain_bufs.insert("pres1".to_owned(), vec![0u8; 4]);
    run_clif_stages(&t1_prog, &clif, &mut chain_bufs, &HashMap::new());
    assert_eq!(decode_u32s(&chain_bufs["pres1"]), vec![1]);
    assert_eq!(decode_i64s(&chain_bufs["out1"]), exp_row_ord);
}
