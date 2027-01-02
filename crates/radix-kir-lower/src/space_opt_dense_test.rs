//! Focused unit tests for `space_opt_dense` (`#3101`). Zero embedded Faber source.

use crate::grid_reduce::ArgCoords;
use crate::space_opt_dense::{
    SpaceOptDenseConfig, SpaceOptDenseError, SpaceOptDenseMembership, SpaceOptDenseSummary,
    build_dense_space_fold,
};
use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom,
    SpaceOptRowResidual,
};
use radix_kir::build::expr::{and, div, eq, ge, lit_bool, lit_u64, not};
use radix_kir::ir::{StorePolicy, VarId};
use radix_kir::printer::BindingSource;
use radix_kir::{Program, ScalarType, Target};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::{KirLaneStage, compile_lane_stage};
use radix_kir_oracle::{Buffer, Memory, run as run_oracle};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceRowAxisIndexMode, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor, MirFactorCaptureId,
    MirLocalId,
};
use std::collections::{BTreeMap, HashMap};

fn slice(offset_cells: u64, len_cells: u64, cell_bytes: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * cell_bytes,
        len_bytes: len_cells * cell_bytes,
    }
}

fn dials_plan(
    op: MirDeviceSpaceExtremumOp,
    cell_width: MirDeviceIntWidth,
    has_fallback: bool,
) -> MirDeviceSpaceFactorPlan {
    let cb = cell_width.bytes();
    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: cell_width,
                has_fallback,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank: 3 }
        }
    };
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding,
        ordered_extents: vec![3, 3, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: cell_width,
        accumulator_width: cell_width,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -73, hi: 200 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 300 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: 3,
                slice: slice(1, 3, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 0,
                        coeff: -12,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -24, hi: 20 },
            },
            MirDeviceUnaryFactor {
                axis: 1,
                extent: 3,
                slice: slice(4, 3, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                proven_range: MirDeviceIntRange { lo: -18, hi: 18 },
            },
            MirDeviceUnaryFactor {
                axis: 2,
                extent: 2,
                slice: slice(7, 2, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 2,
                        coeff: -12,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -24, hi: 20 },
            },
        ],
        pairs: vec![
            MirDevicePairFactor {
                left_axis: 0,
                right_axis: 1,
                left_extent: 3,
                right_extent: 3,
                slice: slice(9, 9, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 1,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -12, hi: 6 },
            },
            MirDevicePairFactor {
                left_axis: 0,
                right_axis: 2,
                left_extent: 3,
                right_extent: 2,
                slice: slice(18, 6, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 2,
                    coeff: 10,
                }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 40 },
            },
            MirDevicePairFactor {
                left_axis: 1,
                right_axis: 2,
                left_extent: 3,
                right_extent: 2,
                slice: slice(24, 6, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 1,
                    right_axis: 2,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -12, hi: 6 },
            },
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 30,
            padded_total_bytes: 30 * cb,
        },
    }
}

fn compile_all_clif_stages(program: &Program, target: &Target) -> Vec<KirLaneStage> {
    (0..program.stages.len())
        .map(|idx| compile_lane_stage(program, target, idx).expect("compile clif stage"))
        .collect()
}

fn run_clif_program(
    program: &Program,
    stages: &[KirLaneStage],
    summary: &SpaceOptDenseSummary,
    buffers: &mut HashMap<String, Vec<u8>>,
) {
    let mut scratches: HashMap<String, Vec<u8>> = program
        .scratch
        .iter()
        .map(|s| {
            let len = s.len.literal().expect("literal scratch len").expect("len") as usize;
            let bytes = len * s.elem.size_bytes() as usize;
            (s.name.clone(), vec![0xAAu8; bytes])
        })
        .collect();

    let lane_ends = [
        summary.prep_layout.logical_cell_count,
        u64::from(summary.workgroups),
        1u64,
    ];

    for (stage_idx, compiled) in stages.iter().enumerate() {
        enum RowRef {
            Buffer(String),
            Scratch(String),
        }
        let mut refs = Vec::with_capacity(compiled.stage.bindings.len());
        for binding in &compiled.stage.bindings {
            match &binding.source {
                BindingSource::Param(radix_kir::param::BoundParam::Buffer { name, .. }) => {
                    refs.push(RowRef::Buffer(name.clone()));
                }
                BindingSource::Scratch(name) => {
                    refs.push(RowRef::Scratch(name.clone()));
                }
                other => panic!("unexpected binding source in dense clif runner: {other:?}"),
            }
        }

        let mut rows = Vec::with_capacity(refs.len());
        for r in &refs {
            match r {
                RowRef::Buffer(name) => {
                    let buf = buffers.get_mut(name).expect("buffer exists");
                    rows.push(PackedArgRepr {
                        read: buf.as_ptr(),
                        scratch: buf.as_mut_ptr(),
                        len: buf.len(),
                        element: 0,
                    });
                }
                RowRef::Scratch(name) => {
                    let buf = scratches.get_mut(name).expect("scratch exists");
                    rows.push(PackedArgRepr {
                        read: buf.as_ptr(),
                        scratch: buf.as_mut_ptr(),
                        len: buf.len(),
                        element: 1,
                    });
                }
            }
        }

        let mut status = [u32::MAX; 4];
        unsafe {
            (compiled.entry())(
                0,
                lane_ends[stage_idx],
                rows.as_ptr(),
                rows.len(),
                status.as_mut_ptr(),
            );
        }
        assert_eq!(
            status[abi::STATUS_KIND],
            abi::STATUS_OK,
            "stage {stage_idx} clif kernel faulted: {status:?}"
        );
    }
}

fn read_i64_slice(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

fn read_i32_slice(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect()
}

fn read_u32_slice(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect()
}

fn exhaustive_dials_oracle(
    op: MirDeviceSpaceExtremumOp,
    exclude_first_min: bool,
) -> (i64, u64, [u64; 3]) {
    let a_vals = [0i64, 2, 1];
    let b_vals = [0i64, 1, 3];
    let c_vals = [0i64, 2];
    let mut best: Option<(i64, u64, [u64; 3])> = None;
    for ia in 0..3u64 {
        for ib in 0..3u64 {
            for ic in 0..2u64 {
                if exclude_first_min && (ia, ib, ic) == (0, 2, 1) {
                    continue;
                }
                let ord = ia * 6 + ib * 2 + ic;
                let a = a_vals[ia as usize];
                let b = b_vals[ib as usize];
                let c = c_vals[ic as usize];
                let r1 = a + b + c - 4;
                let r2 = 2 * a - b + 2 * c - 1;
                let score = r1 * r1 + r2 * r2;
                let better = match best {
                    None => true,
                    Some((bs, bo, _)) => match op {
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
    best.expect("at least one valid dials point")
}

#[test]
fn space_opt_6_3_dials_18_point_and_one_hole_all_four_ops_match_host_oracle() {
    let clif = Target::cranelift();
    let metal = Target::metal();

    let cases = [
        (MirDeviceSpaceExtremumOp::Min, ArgCoords::Flat, 1usize),
        (MirDeviceSpaceExtremumOp::Max, ArgCoords::Flat, 1usize),
        (MirDeviceSpaceExtremumOp::ArgMin, ArgCoords::Flat, 1usize),
        (
            MirDeviceSpaceExtremumOp::ArgMin,
            ArgCoords::RowMajor { rank: 3 },
            3usize,
        ),
        (
            MirDeviceSpaceExtremumOp::ArgMax,
            ArgCoords::RowMajor { rank: 3 },
            3usize,
        ),
    ];

    for exclude_hole in [false, true] {
        let membership = exclude_hole.then(|| {
            let p0 = VarId(0);
            let p1 = VarId(1);
            let p2 = VarId(2);
            SpaceOptDenseMembership {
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
            }
        });

        for (op, arg_coords, out_len) in cases {
            let (exp_score, exp_ord, exp_coords) = exhaustive_dials_oracle(op, exclude_hole);
            if !exclude_hole
                && matches!(
                    op,
                    MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin
                )
            {
                assert_eq!((exp_score, exp_ord, exp_coords), (1, 5, [0, 2, 1]));
            } else if exclude_hole
                && matches!(
                    op,
                    MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin
                )
            {
                assert_eq!((exp_score, exp_ord, exp_coords), (1, 10, [1, 2, 0]));
            } else if matches!(
                op,
                MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax
            ) {
                assert_eq!((exp_score, exp_ord, exp_coords), (49, 7, [1, 0, 1]));
            }

            let mut plan = dials_plan(op, MirDeviceIntWidth::I64, false);
            if exclude_hole {
                plan.membership = MirDeviceMembership::PredicateHelper {
                    predicate_captures: 0,
                };
            }
            let prep_source = SpaceOptPrepSource::FromMirPlan {
                plan,
                capture_names: Vec::new(),
            };
            let prep_cfg = SpaceOptPrepConfig::new("dials_dense", 4096);
            let mut cfg =
                SpaceOptDenseConfig::new(prep_source, prep_cfg, "out", ScalarType::I64, 8192);
            cfg.arg_coords = arg_coords;
            cfg.result_presence_name = Some("present".to_owned());
            cfg.membership = membership.clone();

            let (clif_prog, clif_sum) =
                build_dense_space_fold(&cfg, &clif).expect("clif dense fold");
            let (metal_prog, _metal_sum) =
                build_dense_space_fold(&cfg, &metal).expect("metal dense fold");
            assert_eq!(clif_sum.stage_count, 3);
            assert_eq!(clif_sum.capacity, 18);

            // Execute on Oracle (Metal + Cranelift) and compiled Cranelift CPU KIR.
            for (prog, tgt) in [(&clif_prog, "clif-oracle"), (&metal_prog, "metal-oracle")] {
                let mut mem = Memory::new()
                    .with_buffer("out", Buffer::zeroed(ScalarType::I64, out_len))
                    .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
                let exec = run_oracle(prog, &mut mem).expect("oracle run");
                assert_eq!(exec.fault, None, "{tgt} faulted");
                assert_eq!(mem.buffers["present"].u32s(), &[1], "{tgt} presence");
                let got_out = read_i64_slice(mem.buffers["out"].bytes());
                match (op, arg_coords) {
                    (MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max, _) => {
                        assert_eq!(got_out, &[exp_score], "{tgt} score");
                    }
                    (_, ArgCoords::Flat) => {
                        assert_eq!(got_out, &[exp_ord as i64], "{tgt} flat ord");
                    }
                    (_, ArgCoords::RowMajor { .. }) => {
                        assert_eq!(
                            got_out,
                            &[
                                exp_coords[0] as i64,
                                exp_coords[1] as i64,
                                exp_coords[2] as i64
                            ],
                            "{tgt} row-major coords"
                        );
                    }
                }
            }

            let compiled = compile_all_clif_stages(&clif_prog, &clif);
            let mut bufs = HashMap::new();
            bufs.insert("out".to_owned(), vec![0u8; out_len * 8]);
            bufs.insert("present".to_owned(), vec![0u8; 4]);
            run_clif_program(&clif_prog, &compiled, &clif_sum, &mut bufs);
            assert_eq!(read_u32_slice(&bufs["present"]), vec![1]);
            let got_clif = read_i64_slice(&bufs["out"]);
            match (op, arg_coords) {
                (MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max, _) => {
                    assert_eq!(got_clif, vec![exp_score]);
                }
                (_, ArgCoords::Flat) => {
                    assert_eq!(got_clif, vec![exp_ord as i64]);
                }
                (_, ArgCoords::RowMajor { .. }) => {
                    assert_eq!(
                        got_clif,
                        vec![
                            exp_coords[0] as i64,
                            exp_coords[1] as i64,
                            exp_coords[2] as i64
                        ]
                    );
                }
            }
        }
    }

    // Two-row runtime-target variant with changed targets on reused compiled stages.
    let mut two_row_plan = dials_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        MirDeviceIntWidth::I64,
        false,
    );
    two_row_plan.captures = vec![
        MirDeviceFactorCapture {
            id: MirFactorCaptureId(0),
            term_capture_index: 0,
            param_local: MirLocalId(10),
            kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 1,
                elem_width: MirDeviceIntWidth::I64,
                shape: vec![2],
            },
        },
        MirDeviceFactorCapture {
            id: MirFactorCaptureId(1),
            term_capture_index: 1,
            param_local: MirLocalId(11),
            kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 2,
                elem_width: MirDeviceIntWidth::I64,
                shape: vec![2, 3],
            },
        },
    ];
    let mut axis_atoms = BTreeMap::new();
    axis_atoms.insert(
        0,
        vec![SpaceOptRowAtom::AxisTensorRead {
            capture: MirFactorCaptureId(1),
            row_dim: 0,
            axis_dim: 1,
            mode: MirDeviceRowAxisIndexMode::CoordinatePosition,
            coeff: 1,
        }],
    );
    axis_atoms.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    axis_atoms.insert(2, vec![SpaceOptRowAtom::AxisValue { coeff: -1 }]);

    let two_row_source = SpaceOptPrepSource::RowResiduals {
        plan: two_row_plan,
        capture_names: vec!["targets".to_owned(), "w_a".to_owned()],
        row_extent: 2,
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
    let mut two_row_cfg = SpaceOptDenseConfig::new(
        two_row_source,
        SpaceOptPrepConfig::new("two_row_dense", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    two_row_cfg.arg_coords = ArgCoords::RowMajor { rank: 3 };
    two_row_cfg.result_presence_name = Some("present".to_owned());

    let (two_prog, two_sum) =
        build_dense_space_fold(&two_row_cfg, &clif).expect("two-row dense fold");
    let compiled_two = compile_all_clif_stages(&two_prog, &clif);

    let w_a = [[1i64, -2, 5], [3, 0, -4]];
    let w_a_bytes: Vec<u8> = w_a.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let b_vals = [0i64, 1, 3];
    let c_vals = [0i64, 2];

    let run_and_check_targets = |targets: [i64; 2]| {
        let mut best: Option<(i64, [i64; 3])> = None;
        for ia in 0..3 {
            for (ib, &b) in b_vals.iter().enumerate() {
                for (ic, &c) in c_vals.iter().enumerate() {
                    let mut score = 0i64;
                    for r in 0..2 {
                        let d = w_a[r][ia] + b - c - targets[r];
                        score += d * d;
                    }
                    if best.is_none_or(|(bs, _)| score < bs) {
                        best = Some((score, [ia as i64, ib as i64, ic as i64]));
                    }
                }
            }
        }
        let (_, exp_coords) = best.expect("best");

        let targets_bytes: Vec<u8> = targets.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut bufs = HashMap::new();
        bufs.insert("targets".to_owned(), targets_bytes);
        bufs.insert("w_a".to_owned(), w_a_bytes.clone());
        bufs.insert("out".to_owned(), vec![0x77u8; 24]);
        bufs.insert("present".to_owned(), vec![0u8; 4]);
        run_clif_program(&two_prog, &compiled_two, &two_sum, &mut bufs);
        assert_eq!(read_u32_slice(&bufs["present"]), vec![1]);
        assert_eq!(read_i64_slice(&bufs["out"]), exp_coords.to_vec());
        exp_coords
    };

    let c1 = run_and_check_targets([4, 7]);
    let c2 = run_and_check_targets([-3, 11]);
    assert_ne!(c1, c2, "changed targets must shift optimal coordinates");
}

fn multi_wg_tie_plan(
    extents: Vec<u64>,
    op: MirDeviceSpaceExtremumOp,
    cell_width: MirDeviceIntWidth,
) -> MirDeviceSpaceFactorPlan {
    let cb = cell_width.bytes();
    let e0 = extents[0];
    let e1 = extents[1];
    let e2 = extents[2];
    let sign = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => 1i64,
        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => -1i64,
    };

    // Distinct explicit values with (+/-1)^2 == 1 at:
    // Axis 0 indices {2, 6}; Axis 1 indices {1, 3}; Axis 2 indices {2, 3}.
    // Score = sign * (x0^2 + x1^2 + x2^2) so all 8 ties hit exact 3 * sign
    // spanning multiple workgroups; earliest ordinal is always (p0=2, p1=1, p2=2)!
    let a0_base = [5i64, 2, -1, 3, 4, 7, 1, 9, -2, 6, 8, 10, 11];
    let a1_base = [3i64, -1, 2, 1, 4, 5, 6, 7];
    let a2_base = [4i64, 2, -1, 1, 3, 5];

    let a0: Vec<i64> = a0_base[..e0 as usize].to_vec();
    let a1: Vec<i64> = a1_base[..e1 as usize].to_vec();
    let a2: Vec<i64> = a2_base[..e2 as usize].to_vec();

    let c_len = 1u64;
    let u0_off = c_len;
    let u1_off = u0_off + e0;
    let u2_off = u1_off + e1;
    let total_cells = u2_off + e2;

    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: cell_width,
                has_fallback: false,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank: 3 }
        }
    };

    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding,
        ordered_extents: extents,
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(a0),
            MirDeviceAxisDomain::ExplicitValues(a1),
            MirDeviceAxisDomain::ExplicitValues(a2),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: cell_width,
        accumulator_width: cell_width,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -500, hi: 500 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -500, hi: 500 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: 0 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 0 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: e0,
                slice: slice(u0_off, e0, cb),
                terms: vec![MirDeviceFactorTerm::AxisSquare {
                    axis: 0,
                    coeff: sign,
                }],
                proven_range: MirDeviceIntRange { lo: -200, hi: 200 },
            },
            MirDeviceUnaryFactor {
                axis: 1,
                extent: e1,
                slice: slice(u1_off, e1, cb),
                terms: vec![MirDeviceFactorTerm::AxisSquare {
                    axis: 1,
                    coeff: sign,
                }],
                proven_range: MirDeviceIntRange { lo: -100, hi: 100 },
            },
            MirDeviceUnaryFactor {
                axis: 2,
                extent: e2,
                slice: slice(u2_off, e2, cb),
                terms: vec![MirDeviceFactorTerm::AxisSquare {
                    axis: 2,
                    coeff: sign,
                }],
                proven_range: MirDeviceIntRange { lo: -100, hi: 100 },
            },
        ],
        pairs: Vec::new(),
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: total_cells,
            padded_total_bytes: total_cells * cb,
        },
    }
}

#[test]
fn space_opt_6_3_multi_workgroup_ties_select_earliest_original_ordinal() {
    let clif = Target::cranelift();
    let metal = Target::metal();

    for (extents, expected_ord) in [(vec![12, 8, 6], 104u64), (vec![13, 7, 5], 77u64)] {
        let capacity: u64 = extents.iter().product();
        for op in [
            MirDeviceSpaceExtremumOp::ArgMin,
            MirDeviceSpaceExtremumOp::ArgMax,
        ] {
            for max_wg in [1u32, 2, 4, 8] {
                let plan = multi_wg_tie_plan(extents.clone(), op, MirDeviceIntWidth::I64);
                let prep_source = SpaceOptPrepSource::FromMirPlan {
                    plan,
                    capture_names: Vec::new(),
                };
                let prep_cfg = SpaceOptPrepConfig::new("tie_dense", 4096);
                let mut cfg =
                    SpaceOptDenseConfig::new(prep_source, prep_cfg, "out", ScalarType::I64, 16384);
                cfg.arg_coords = ArgCoords::Flat;
                cfg.result_presence_name = Some("present".to_owned());
                cfg.max_workgroups = max_wg;

                // Metal target (wg = 64, W = max_wg) via Oracle.
                let mut metal_cfg = cfg.clone();
                metal_cfg.workgroup_x_override = Some(64);
                let (metal_prog, metal_sum) =
                    build_dense_space_fold(&metal_cfg, &metal).expect("metal tie fold");
                assert_eq!(metal_sum.workgroup_x, 64);
                assert_eq!(metal_sum.workgroups, max_wg);
                assert_eq!(metal_sum.capacity, capacity);
                assert_eq!(
                    metal_sum.partials_scratch_bytes,
                    u64::from(max_wg) * (4 + 8 + 8)
                );
                assert!(
                    metal_sum.total_scratch_bytes < capacity * 8,
                    "scratch must remain O(factors + W), never O(capacity)"
                );
                assert!(
                    metal_prog
                        .scratch
                        .iter()
                        .all(|s| s.len.literal() != Ok(Some(capacity))),
                    "must not allocate full candidate-score buffer"
                );

                let mut mem = Memory::new()
                    .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
                    .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
                let exec = run_oracle(&metal_prog, &mut mem).expect("metal oracle");
                assert_eq!(exec.fault, None);
                assert_eq!(mem.buffers["present"].u32s(), &[1]);
                assert_eq!(
                    read_i64_slice(mem.buffers["out"].bytes()),
                    vec![expected_ord as i64],
                    "metal W={max_wg} extents={extents:?} op={op:?} must select earliest ordinal"
                );

                // Cranelift target (wg = 1, W = max_wg) via Oracle + compiled CPU KIR.
                let (clif_prog, clif_sum) =
                    build_dense_space_fold(&cfg, &clif).expect("clif tie fold");
                assert_eq!(clif_sum.workgroup_x, 1);
                assert_eq!(clif_sum.workgroups, max_wg);
                let compiled = compile_all_clif_stages(&clif_prog, &clif);
                let mut bufs = HashMap::new();
                bufs.insert("out".to_owned(), vec![0u8; 8]);
                bufs.insert("present".to_owned(), vec![0u8; 4]);
                run_clif_program(&clif_prog, &compiled, &clif_sum, &mut bufs);
                assert_eq!(read_u32_slice(&bufs["present"]), vec![1]);
                assert_eq!(
                    read_i64_slice(&bufs["out"]),
                    vec![expected_ord as i64],
                    "clif W={max_wg} extents={extents:?} op={op:?} must select earliest ordinal"
                );
            }
        }
    }
}

#[test]
fn space_opt_6_3_masked_first_group_and_empty_domain_never_pick_invalid_or_padded() {
    let clif = Target::cranelift();
    let metal = Target::metal();
    let p0 = VarId(0);
    let p1 = VarId(1);
    let p2 = VarId(2);

    // 1. Mask out entire first workgroup (chunk = 72 for [12,8,6], W = 8 -> pos_0 >= 2 skips 0..96).
    // Note: in multi_wg_tie_plan, pos_0 = 2 has score 0 at (2,1,2) -> ord = 104!
    let mut plan = multi_wg_tie_plan(
        vec![12, 8, 6],
        MirDeviceSpaceExtremumOp::ArgMin,
        MirDeviceIntWidth::I64,
    );
    plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("masked_fg", 4096),
        "out",
        ScalarType::I64,
        16384,
    );
    cfg.arg_coords = ArgCoords::Flat;
    cfg.result_presence_name = Some("present".to_owned());
    cfg.max_workgroups = 8;
    cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        // Mask out pos_0 < 3 (0..144) so BOTH workgroup 0 AND part of workgroup 1 are excluded;
        // earliest valid winner is at pos_0 = 6 -> (6, 1, 2) => ord = 6*48 + 1*6 + 2 = 296.
        value: ge(radix_kir::Expr::Var(p0), lit_u64(3)),
        captures: Vec::new(),
    });

    let mut metal_cfg = cfg.clone();
    metal_cfg.workgroup_x_override = Some(64);
    let (metal_prog, _) = build_dense_space_fold(&metal_cfg, &metal).expect("metal masked fg");
    let mut metal_mem = Memory::new()
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    run_oracle(&metal_prog, &mut metal_mem).expect("metal masked fg oracle");
    assert_eq!(metal_mem.buffers["present"].u32s(), &[1]);
    assert_eq!(read_i64_slice(metal_mem.buffers["out"].bytes()), vec![296]);

    let (clif_prog, clif_sum) = build_dense_space_fold(&cfg, &clif).expect("clif masked fg");
    let compiled = compile_all_clif_stages(&clif_prog, &clif);
    let mut bufs = HashMap::new();
    bufs.insert("out".to_owned(), vec![0u8; 8]);
    bufs.insert("present".to_owned(), vec![0u8; 4]);
    run_clif_program(&clif_prog, &compiled, &clif_sum, &mut bufs);
    assert_eq!(read_u32_slice(&bufs["present"]), vec![1]);
    assert_eq!(read_i64_slice(&bufs["out"]), vec![296]);

    // 2. Mask out ENTIRE domain (no fallback) -> present[0] == 0, out untouched!
    let sentinel: i64 = 0x1234_5678_9ABC_DEF0;
    let mut empty_cfg = cfg.clone();
    empty_cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: lit_bool(false),
        captures: Vec::new(),
    });
    let mut empty_metal_cfg = empty_cfg.clone();
    empty_metal_cfg.workgroup_x_override = Some(64);
    let (empty_metal_prog, _) =
        build_dense_space_fold(&empty_metal_cfg, &metal).expect("metal empty");
    let mut empty_mem = Memory::new()
        .with_buffer(
            "out",
            Buffer::from_bytes(ScalarType::I64, sentinel.to_le_bytes().to_vec()),
        )
        .with_buffer("present", Buffer::from_u32(&[99]));
    run_oracle(&empty_metal_prog, &mut empty_mem).expect("metal empty oracle");
    assert_eq!(empty_mem.buffers["present"].u32s(), &[0]);
    assert_eq!(
        read_i64_slice(empty_mem.buffers["out"].bytes()),
        vec![sentinel]
    );

    let (empty_clif_prog, empty_clif_sum) =
        build_dense_space_fold(&empty_cfg, &clif).expect("clif empty");
    let empty_compiled = compile_all_clif_stages(&empty_clif_prog, &clif);
    let mut empty_bufs = HashMap::new();
    empty_bufs.insert("out".to_owned(), sentinel.to_le_bytes().to_vec());
    empty_bufs.insert("present".to_owned(), 99u32.to_le_bytes().to_vec());
    run_clif_program(
        &empty_clif_prog,
        &empty_compiled,
        &empty_clif_sum,
        &mut empty_bufs,
    );
    assert_eq!(read_u32_slice(&empty_bufs["present"]), vec![0]);
    assert_eq!(read_i64_slice(&empty_bufs["out"]), vec![sentinel]);

    // 3. Mask out ENTIRE domain WITH fallback -> present[0] == 0, out[0] == fallback (-42).
    let mut fb_plan = dials_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64, true);
    fb_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut fb_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: fb_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("empty_fb", 4096),
        "out",
        ScalarType::I64,
        16384,
    );
    fb_cfg.result_presence_name = Some("present".to_owned());
    fb_cfg.fallback = Some(-42);
    fb_cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: lit_bool(false),
        captures: Vec::new(),
    });
    let (fb_prog, fb_sum) = build_dense_space_fold(&fb_cfg, &clif).expect("clif fallback");
    let fb_compiled = compile_all_clif_stages(&fb_prog, &clif);
    let mut fb_bufs = HashMap::new();
    fb_bufs.insert("out".to_owned(), sentinel.to_le_bytes().to_vec());
    fb_bufs.insert("present".to_owned(), 99u32.to_le_bytes().to_vec());
    run_clif_program(&fb_prog, &fb_compiled, &fb_sum, &mut fb_bufs);
    assert_eq!(read_u32_slice(&fb_bufs["present"]), vec![0]);
    assert_eq!(read_i64_slice(&fb_bufs["out"]), vec![-42]);

    // 4. Scratch budget rejection + I32 signed width execution.
    let mut too_tight = fb_cfg.clone();
    too_tight.max_scratch_bytes = fb_sum.total_scratch_bytes - 1;
    let err = build_dense_space_fold(&too_tight, &clif).expect_err("must reject tight budget");
    assert!(matches!(
        err,
        SpaceOptDenseError::ScratchBudgetExceeded { .. }
    ));

    let mut i32_plan = multi_wg_tie_plan(
        vec![12, 8, 6],
        MirDeviceSpaceExtremumOp::Max,
        MirDeviceIntWidth::I32,
    );
    i32_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut i32_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: i32_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("i32_signed", 4096),
        "out",
        ScalarType::I32,
        16384,
    );
    i32_cfg.result_presence_name = Some("present".to_owned());
    i32_cfg.max_workgroups = 4;
    // Mask out all zero-score points so max score is strictly negative (-1 or -4)!
    i32_cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: eq(radix_kir::Expr::Var(p0), lit_u64(1)),
        captures: Vec::new(),
    });
    // At p0=1, a0=2 -> -(2^2 + (-1)^2 + (-1)^2) = -6!
    let (i32_prog, i32_sum) = build_dense_space_fold(&i32_cfg, &clif).expect("i32 dense");
    let i32_compiled = compile_all_clif_stages(&i32_prog, &clif);
    let mut i32_bufs = HashMap::new();
    i32_bufs.insert("out".to_owned(), vec![0u8; 4]);
    i32_bufs.insert("present".to_owned(), vec![0u8; 4]);
    run_clif_program(&i32_prog, &i32_compiled, &i32_sum, &mut i32_bufs);
    assert_eq!(read_u32_slice(&i32_bufs["present"]), vec![1]);
    assert_eq!(read_i32_slice(&i32_bufs["out"]), vec![-6]);
}

fn run_clif_expect_fault(
    program: &Program,
    stages: &[KirLaneStage],
    summary: &SpaceOptDenseSummary,
    buffers: &mut HashMap<String, Vec<u8>>,
) -> u32 {
    let mut scratches: HashMap<String, Vec<u8>> = program
        .scratch
        .iter()
        .map(|s| {
            let len = s.len.literal().expect("literal scratch len").expect("len") as usize;
            let bytes = len * s.elem.size_bytes() as usize;
            (s.name.clone(), vec![0xAAu8; bytes])
        })
        .collect();
    let lane_ends = [
        summary.prep_layout.logical_cell_count,
        u64::from(summary.workgroups),
        1u64,
    ];
    for (stage_idx, compiled) in stages.iter().enumerate() {
        enum RowRef {
            Buffer(String),
            Scratch(String),
        }
        let mut refs = Vec::with_capacity(compiled.stage.bindings.len());
        for binding in &compiled.stage.bindings {
            match &binding.source {
                BindingSource::Param(radix_kir::param::BoundParam::Buffer { name, .. }) => {
                    refs.push(RowRef::Buffer(name.clone()));
                }
                BindingSource::Scratch(name) => refs.push(RowRef::Scratch(name.clone())),
                other => panic!("unexpected binding source: {other:?}"),
            }
        }
        let mut rows = Vec::with_capacity(refs.len());
        for r in &refs {
            match r {
                RowRef::Buffer(name) => {
                    let buf = buffers.get_mut(name).expect("buffer exists");
                    rows.push(PackedArgRepr {
                        read: buf.as_ptr(),
                        scratch: buf.as_mut_ptr(),
                        len: buf.len(),
                        element: 0,
                    });
                }
                RowRef::Scratch(name) => {
                    let buf = scratches.get_mut(name).expect("scratch exists");
                    rows.push(PackedArgRepr {
                        read: buf.as_ptr(),
                        scratch: buf.as_mut_ptr(),
                        len: buf.len(),
                        element: 1,
                    });
                }
            }
        }
        let mut status = [u32::MAX; 4];
        unsafe {
            (compiled.entry())(
                0,
                lane_ends[stage_idx],
                rows.as_ptr(),
                rows.len(),
                status.as_mut_ptr(),
            );
        }
        if status[abi::STATUS_KIND] != abi::STATUS_OK {
            return status[abi::STATUS_KIND];
        }
    }
    abi::STATUS_OK
}

#[test]
fn space_opt_6_3_membership_validation_rejects_mismatches_unbound_vars_and_faulting_ops() {
    let clif = Target::cranelift();
    let metal = Target::metal();
    let p0 = VarId(0);
    let p1 = VarId(1);
    let p2 = VarId(2);

    // 1. Unconstrained plan with Some(membership) -> InvalidMembership.
    let mut cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: dials_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64, false),
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("mem_mismatch_1", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    cfg.result_presence_name = Some("present".to_owned());
    cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: lit_bool(true),
        captures: Vec::new(),
    });
    assert!(matches!(
        build_dense_space_fold(&cfg, &clif),
        Err(SpaceOptDenseError::InvalidMembership(_))
    ));

    // 2. PredicateHelper plan with None membership -> InvalidMembership.
    let mut pred_plan = dials_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64, false);
    pred_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut cfg2 = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: pred_plan.clone(),
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("mem_mismatch_2", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    cfg2.result_presence_name = Some("present".to_owned());
    assert!(matches!(
        build_dense_space_fold(&cfg2, &clif),
        Err(SpaceOptDenseError::InvalidMembership(_))
    ));

    // 3. predicate_captures count mismatch -> InvalidMembership.
    let mut cap_plan = pred_plan.clone();
    cap_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 1,
    };
    let mut cfg3 = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: cap_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("mem_mismatch_3", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    cfg3.result_presence_name = Some("present".to_owned());
    cfg3.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: lit_bool(true),
        captures: Vec::new(),
    });
    assert!(matches!(
        build_dense_space_fold(&cfg3, &clif),
        Err(SpaceOptDenseError::InvalidMembership(_))
    ));

    // 4. Unbound VarId read or assignment -> InvalidMembership.
    let unbound = VarId(99);
    let mut cfg4 = cfg2.clone();
    cfg4.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: eq(radix_kir::Expr::Var(unbound), lit_u64(0)),
        captures: Vec::new(),
    });
    assert!(matches!(
        build_dense_space_fold(&cfg4, &clif),
        Err(SpaceOptDenseError::InvalidMembership(_))
    ));

    let mut cfg4b = cfg2.clone();
    cfg4b.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: vec![radix_kir::ir::Stmt::Assign {
            var: p0,
            value: lit_u64(1),
        }],
        value: lit_bool(true),
        captures: Vec::new(),
    });
    assert!(matches!(
        build_dense_space_fold(&cfg4b, &clif),
        Err(SpaceOptDenseError::InvalidMembership(_))
    ));

    // 5. Potentially faulting Div or Trapping conversion inside membership -> InvalidMembership.
    let mut cfg5 = cfg2.clone();
    cfg5.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: eq(
            div(radix_kir::Expr::Var(p0), radix_kir::Expr::Var(p1)),
            lit_u64(0),
        ),
        captures: Vec::new(),
    });
    assert!(matches!(
        build_dense_space_fold(&cfg5, &metal),
        Err(SpaceOptDenseError::InvalidMembership(_))
    ));

    let mut cfg5b = cfg2;
    cfg5b.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: eq(
            radix_kir::build::expr::convert_with(
                radix_kir::Expr::Var(p0),
                ScalarType::I32,
                StorePolicy::Trapping,
                radix_kir::ir::Rounding::NearestEven,
            ),
            radix_kir::build::expr::lit_i32(0),
        ),
        captures: Vec::new(),
    });
    assert!(matches!(
        build_dense_space_fold(&cfg5b, &metal),
        Err(SpaceOptDenseError::InvalidMembership(_))
    ));
}

#[test]
fn space_opt_6_3_runtime_overflow_faults_and_mixed_widths_and_trailing_empty_groups() {
    let clif = Target::cranelift();
    let metal = Target::metal();

    // 1. RowResiduals with I32 cell/acc width is rejected fail-closed.
    let mut i32_rr_plan = dials_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I32, false);
    i32_rr_plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 1,
            elem_width: MirDeviceIntWidth::I32,
            shape: vec![1],
        },
    }];
    let i32_rr_cfg = SpaceOptDenseConfig {
        result_presence_name: Some("present".to_owned()),
        ..SpaceOptDenseConfig::new(
            SpaceOptPrepSource::RowResiduals {
                plan: i32_rr_plan,
                capture_names: vec!["targets".to_owned()],
                row_extent: 1,
                scalar_constant: 0,
                residuals: vec![SpaceOptRowResidual {
                    weight: None,
                    constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
                        capture: MirFactorCaptureId(0),
                        row_dim: 0,
                        coeff: 1,
                    }],
                    axis_atoms: BTreeMap::new(),
                }],
            },
            SpaceOptPrepConfig::new("rr_i32_reject", 4096),
            "out",
            ScalarType::I32,
            8192,
        )
    };
    assert!(matches!(
        build_dense_space_fold(&i32_rr_cfg, &clif),
        Err(SpaceOptDenseError::InvalidPlan(_))
    ));

    // 2. RowResiduals whose cells fit I64 (~5e18) but whose sum (5e18 + 5e18 = 1e19) overflows I64:
    // must fault cleanly (FAULT_FATAL_ARITHMETIC) rather than wrapping silently to a negative score!
    let mut ovf_plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::Min,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: MirDeviceIntWidth::I64,
            has_fallback: false,
        },
        ordered_extents: vec![2],
        coordinate_locals: vec![MirLocalId(0)],
        term_binder: MirLocalId(1),
        axis_domains: vec![MirDeviceAxisDomain::Range {
            start: 0,
            step: 1,
            len: 2,
        }],
        membership: MirDeviceMembership::Unconstrained,
        captures: vec![
            MirDeviceFactorCapture {
                id: MirFactorCaptureId(0),
                term_capture_index: 0,
                param_local: MirLocalId(10),
                kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                    rank: 1,
                    elem_width: MirDeviceIntWidth::I64,
                    shape: vec![1],
                },
            },
            MirDeviceFactorCapture {
                id: MirFactorCaptureId(1),
                term_capture_index: 1,
                param_local: MirLocalId(11),
                kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                    rank: 2,
                    elem_width: MirDeviceIntWidth::I64,
                    shape: vec![1, 2],
                },
            },
        ],
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange {
            lo: i64::MIN,
            hi: i64::MAX,
        },
        proven_intermediate_hull: MirDeviceIntRange {
            lo: i64::MIN,
            hi: i64::MAX,
        },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 8),
            terms: Vec::new(),
            proven_range: MirDeviceIntRange { lo: 0, hi: 0 },
        },
        unary: vec![MirDeviceUnaryFactor {
            axis: 0,
            extent: 2,
            slice: slice(1, 2, 8),
            terms: Vec::new(),
            proven_range: MirDeviceIntRange { lo: 0, hi: 0 },
        }],
        pairs: Vec::new(),
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 4096,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 3,
            padded_total_bytes: 24,
        },
    };
    ovf_plan.captures.clear();
    // Use FromMirPlan with ScalarCapture so Stage 0 sets const = 5_000_000_000_000_000_000
    // and unary[0] = 5_000_000_000_000_000_000, both fitting I64, whose Stage 1 sum wraps > i64::MAX!
    ovf_plan.captures.push(MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::Scalar {
            width: MirDeviceIntWidth::I64,
        },
    });
    ovf_plan.constant.terms = vec![MirDeviceFactorTerm::ScalarCapture {
        capture: MirFactorCaptureId(0),
        coeff: 1,
    }];
    ovf_plan.unary[0].terms = vec![MirDeviceFactorTerm::ScalarCapture {
        capture: MirFactorCaptureId(0),
        coeff: 1,
    }];

    let mut ovf_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: ovf_plan,
            capture_names: vec!["big".to_owned()],
        },
        SpaceOptPrepConfig::new("ovf_capture", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    ovf_cfg.result_presence_name = Some("present".to_owned());

    let (ovf_prog, ovf_sum) = build_dense_space_fold(&ovf_cfg, &clif).expect("build ovf capture");
    assert!(ovf_sum.partial_layout.overflow_name.is_some());
    let (_, _) = build_dense_space_fold(&ovf_cfg, &metal).expect("metal ovf capture");

    let big_val = 5_000_000_000_000_000_000i64;
    let sentinel = 777i64;
    let mut ovf_mem = Memory::new()
        .with_scalar("big", radix_kir_oracle::Value::Int(i128::from(big_val)))
        .with_buffer(
            "out",
            Buffer::from_bytes(ScalarType::I64, sentinel.to_le_bytes().to_vec()),
        )
        .with_buffer("present", Buffer::from_u32(&[99]));
    let exec = run_oracle(&ovf_prog, &mut ovf_mem).expect("oracle runs");
    assert!(
        exec.fault.is_some(),
        "overflowing runtime factored sum must fault instead of silently wrapping"
    );
    assert_eq!(
        read_i64_slice(ovf_mem.buffers["out"].bytes()),
        vec![sentinel]
    );

    // Also test RowResiduals with runtime overflow in Stage 1 on Cranelift CPU KIR + Oracle!
    let mut rr_ovf_plan = dials_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64, false);
    rr_ovf_plan.ordered_extents = vec![2];
    rr_ovf_plan.coordinate_locals = vec![MirLocalId(0)];
    rr_ovf_plan.axis_domains = vec![MirDeviceAxisDomain::Range {
        start: 0,
        step: 1,
        len: 2,
    }];
    rr_ovf_plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 1,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![1],
        },
    }];
    rr_ovf_plan.proven_score_range = MirDeviceIntRange {
        lo: i64::MIN,
        hi: i64::MAX,
    };
    rr_ovf_plan.proven_intermediate_hull = MirDeviceIntRange {
        lo: i64::MIN,
        hi: i64::MAX,
    };
    rr_ovf_plan.constant.slice = slice(0, 1, 8);
    rr_ovf_plan.unary = vec![MirDeviceUnaryFactor {
        axis: 0,
        extent: 2,
        slice: slice(1, 2, 8),
        terms: Vec::new(),
        proven_range: MirDeviceIntRange { lo: 0, hi: 0 },
    }];
    rr_ovf_plan.pairs.clear();
    rr_ovf_plan.scratch.logical_cell_count = 3;
    rr_ovf_plan.scratch.padded_total_bytes = 24;

    let mut rr_axis = BTreeMap::new();
    rr_axis.insert(
        0,
        vec![SpaceOptRowAtom::AxisValue {
            coeff: 1_000_000_000,
        }],
    );
    let mut rr_ovf_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::RowResiduals {
            plan: rr_ovf_plan,
            capture_names: vec!["c".to_owned()],
            row_extent: 1,
            scalar_constant: 4_000_000_000_000_000_000,
            residuals: vec![SpaceOptRowResidual {
                weight: None,
                constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
                    capture: MirFactorCaptureId(0),
                    row_dim: 0,
                    coeff: 1,
                }],
                axis_atoms: rr_axis,
            }],
        },
        SpaceOptPrepConfig::new("rr_ovf", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    rr_ovf_cfg.result_presence_name = Some("present".to_owned());
    let (rr_prog, rr_sum) = build_dense_space_fold(&rr_ovf_cfg, &clif).expect("build rr ovf");
    let rr_compiled = compile_all_clif_stages(&rr_prog, &clif);
    let c_val = 2_000_000_000i64;
    // c_val^2 = 4e18 fits I64, u0(x=1) = (1e9)^2 + 2*(2e9)*(1e9) = 5e18 fits I64;
    // Stage 0 constant = 4e18 + 4e18 = 8e18 fits I64; Stage 1 sum = 8e18 + 5e18 = 1.3e19 > i64::MAX!
    let mut rr_bufs = HashMap::new();
    rr_bufs.insert("c".to_owned(), c_val.to_le_bytes().to_vec());
    rr_bufs.insert("out".to_owned(), sentinel.to_le_bytes().to_vec());
    rr_bufs.insert("present".to_owned(), 99u32.to_le_bytes().to_vec());
    let status = run_clif_expect_fault(&rr_prog, &rr_compiled, &rr_sum, &mut rr_bufs);
    assert_eq!(status, abi::FATAL_ARITHMETIC);
    assert_eq!(read_i64_slice(&rr_bufs["out"]), vec![sentinel]);

    // 3. Mixed table_cell_width = I32 with accumulator_width = I64 (2e9 + 2e9 = 4e9 > i32::MAX).
    let mixed_plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::Max,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: MirDeviceIntWidth::I64,
            has_fallback: false,
        },
        ordered_extents: vec![2],
        coordinate_locals: vec![MirLocalId(0)],
        term_binder: MirLocalId(1),
        axis_domains: vec![MirDeviceAxisDomain::Range {
            start: 0,
            step: 1,
            len: 2,
        }],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I32,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange {
            lo: 2_000_000_000,
            hi: 4_000_000_000,
        },
        proven_intermediate_hull: MirDeviceIntRange {
            lo: 2_000_000_000,
            hi: 4_000_000_000,
        },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 4),
            terms: vec![MirDeviceFactorTerm::Constant {
                value: 2_000_000_000,
            }],
            proven_range: MirDeviceIntRange {
                lo: 2_000_000_000,
                hi: 2_000_000_000,
            },
        },
        unary: vec![MirDeviceUnaryFactor {
            axis: 0,
            extent: 2,
            slice: slice(1, 2, 4),
            terms: vec![MirDeviceFactorTerm::AxisLinear {
                axis: 0,
                coeff: 2_000_000_000,
            }],
            proven_range: MirDeviceIntRange {
                lo: 0,
                hi: 2_000_000_000,
            },
        }],
        pairs: Vec::new(),
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 4,
            alignment_bytes: 4,
            max_scratch_bytes: 4096,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 3,
            padded_total_bytes: 12,
        },
    };
    let mut mixed_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: mixed_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("mixed_i32_i64", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    mixed_cfg.result_presence_name = Some("present".to_owned());
    let (mixed_prog, mixed_sum) = build_dense_space_fold(&mixed_cfg, &clif).expect("mixed widths");
    assert_eq!(mixed_sum.prep_layout.cell_scalar, ScalarType::I32);
    assert_eq!(mixed_sum.prep_layout.acc_scalar, ScalarType::I64);
    let mixed_compiled = compile_all_clif_stages(&mixed_prog, &clif);
    let mut mixed_bufs = HashMap::new();
    mixed_bufs.insert("out".to_owned(), vec![0u8; 8]);
    mixed_bufs.insert("present".to_owned(), vec![0u8; 4]);
    run_clif_program(&mixed_prog, &mixed_compiled, &mixed_sum, &mut mixed_bufs);
    assert_eq!(read_u32_slice(&mixed_bufs["present"]), vec![1]);
    assert_eq!(read_i64_slice(&mixed_bufs["out"]), vec![4_000_000_000]);

    // 4. Trailing empty workgroups (capacity = 5, wg_x = 1, max_workgroups = 4 -> chunk = 2, group 3 starts at 6 >= 5).
    let mut trailing_plan = dials_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        MirDeviceIntWidth::I64,
        false,
    );
    trailing_plan.ordered_extents = vec![5];
    trailing_plan.coordinate_locals = vec![MirLocalId(0)];
    trailing_plan.axis_domains = vec![MirDeviceAxisDomain::Range {
        start: -2,
        step: 1,
        len: 5,
    }];
    trailing_plan.constant.slice = slice(0, 1, 8);
    trailing_plan.constant.terms = vec![MirDeviceFactorTerm::Constant { value: 0 }];
    trailing_plan.constant.proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    trailing_plan.unary = vec![MirDeviceUnaryFactor {
        axis: 0,
        extent: 5,
        slice: slice(1, 5, 8),
        terms: vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 1 }],
        proven_range: MirDeviceIntRange { lo: 0, hi: 4 },
    }];
    trailing_plan.pairs.clear();
    trailing_plan.scratch.logical_cell_count = 6;
    trailing_plan.scratch.padded_total_bytes = 48;
    trailing_plan.output_binding = MirDeviceOutputBinding::ArgPointCoordinates { rank: 1 };
    let mut trailing_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: trailing_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("trailing_empty", 4096),
        "out",
        ScalarType::I64,
        8192,
    );
    trailing_cfg.result_presence_name = Some("present".to_owned());
    trailing_cfg.max_workgroups = 4;
    let (trailing_prog, trailing_sum) =
        build_dense_space_fold(&trailing_cfg, &clif).expect("trailing empty");
    assert_eq!(trailing_sum.workgroups, 4);
    let trailing_compiled = compile_all_clif_stages(&trailing_prog, &clif);
    let mut trailing_bufs = HashMap::new();
    trailing_bufs.insert("out".to_owned(), vec![0u8; 8]);
    trailing_bufs.insert("present".to_owned(), vec![0u8; 4]);
    run_clif_program(
        &trailing_prog,
        &trailing_compiled,
        &trailing_sum,
        &mut trailing_bufs,
    );
    assert_eq!(read_u32_slice(&trailing_bufs["present"]), vec![1]);
    // x = -2 + pos = 0 at pos = 2!
    assert_eq!(read_i64_slice(&trailing_bufs["out"]), vec![2]);

    // 5. Defensive build_combine_stage checks for downstream callers (#3104).
    let bad_combine = crate::space_opt_dense::SpaceOptDenseCombineSpec {
        program_name: "bad_combine",
        op: MirDeviceSpaceExtremumOp::ArgMin,
        ordered_extents: &[3, 3, 2],
        partial_layout: &trailing_sum.partial_layout,
        output_name: "out",
        output_elem: ScalarType::I64,
        output_policy: StorePolicy::Plain,
        arg_coords: ArgCoords::RowMajor { rank: 2 },
        result_presence_name: Some("present"),
        fallback: None,
        combine_wg: 1,
        incumbent_out: None,
        scored_count_out: None,
    };
    assert!(matches!(
        crate::space_opt_dense::build_combine_stage(&bad_combine),
        Err(SpaceOptDenseError::InvalidOutputBinding(_))
    ));
    let bad_combine_fb = crate::space_opt_dense::SpaceOptDenseCombineSpec {
        arg_coords: ArgCoords::Flat,
        fallback: Some(0),
        ..bad_combine
    };
    assert!(matches!(
        crate::space_opt_dense::build_combine_stage(&bad_combine_fb),
        Err(SpaceOptDenseError::InvalidOutputBinding(_))
    ));
}
