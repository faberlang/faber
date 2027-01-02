//! Metal MSL emission inspection tests for `space_opt_prep` (`#3100`).

use crate::document::emit_metal_programs_with_taken;
use radix_kir::Target;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom,
    SpaceOptRowResidual, build_factor_prep_program,
};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceRowAxisIndexMode, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor, MirFactorCaptureId,
    MirLocalId,
};
use std::collections::BTreeMap;

fn slice(offset_cells: u64, len_cells: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * 8,
        len_bytes: len_cells * 8,
    }
}

fn dials_metal_plan(with_captures: bool) -> MirDeviceSpaceFactorPlan {
    let captures = if with_captures {
        vec![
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
        ]
    } else {
        Vec::new()
    };

    MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::Min,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: MirDeviceIntWidth::I64,
            has_fallback: false,
        },
        ordered_extents: vec![3, 3, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures,
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -73, hi: 200 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 300 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: 3,
                slice: slice(1, 3),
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
                slice: slice(4, 3),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                proven_range: MirDeviceIntRange { lo: -18, hi: 18 },
            },
            MirDeviceUnaryFactor {
                axis: 2,
                extent: 2,
                slice: slice(7, 2),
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
                slice: slice(9, 9),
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
                slice: slice(18, 6),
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
                slice: slice(24, 6),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 1,
                    right_axis: 2,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -12, hi: 6 },
            },
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 30,
            padded_total_bytes: 240,
        },
    }
}

#[test]
fn space_opt_6_2_metal_emits_bounded_single_writer_prep_stage() {
    let metal = Target::metal();

    // 1. Dials 30-cell scalar plan
    let scalar_source = SpaceOptPrepSource::FromMirPlan {
        plan: dials_metal_plan(false),
        capture_names: Vec::new(),
    };
    let scalar_cfg = SpaceOptPrepConfig::new("dials_metal_prep", 4096);
    let (scalar_prog, _) =
        build_factor_prep_program(&scalar_source, &scalar_cfg, &metal).expect("scalar prep");

    // 2. Two-row runtime-target plan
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
        plan: dials_metal_plan(true),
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
    let two_row_cfg = SpaceOptPrepConfig::new("two_row_metal_prep", 4096);
    let (two_row_prog, _) =
        build_factor_prep_program(&two_row_source, &two_row_cfg, &metal).expect("two-row prep");

    let emitted =
        emit_metal_programs_with_taken(&[(scalar_prog, metal.clone()), (two_row_prog, metal)], &[])
            .expect("Metal MSL emission must succeed");
    assert_eq!(emitted.len(), 2);

    for (idx, prog) in emitted.iter().enumerate() {
        assert_eq!(
            prog.entries.len(),
            1,
            "program {idx} must emit a single prep stage kernel"
        );
        assert_eq!(
            prog.msl.matches("kernel void ").count(),
            1,
            "program {idx} must emit only 1 kernel entry:\n{}",
            prog.msl
        );
        assert!(
            prog.msl.contains("< 30ul") || prog.msl.contains("< 30u"),
            "program {idx} missing bounded lane guard against 30:\n{}",
            prog.msl
        );
        assert!(
            prog.msl.contains("device long* x_factor_table"),
            "program {idx} missing signed 64-bit factor_table scratch:\n{}",
            prog.msl
        );
        assert_eq!(
            prog.msl.matches("x_factor_table[").count(),
            1,
            "program {idx} must have a single writer per logical cell into factor_table:\n{}",
            prog.msl
        );
        // Guard must precede any x_factor_table store or input buffer load.
        let guard_pos = prog
            .msl
            .find("< 30ul")
            .or_else(|| prog.msl.find("< 30u"))
            .expect("guard present");
        let write_pos = prog.msl.find("x_factor_table[").expect("write present");
        assert!(
            guard_pos < write_pos,
            "guard must precede factor_table write"
        );
    }

    // Two-row variant checks: bounded row loop over 2 rows, signed 64-bit arithmetic, read-only input buffers.
    let two_row_msl = &emitted[1].msl;
    assert!(
        two_row_msl.contains("device const long* b_targets")
            && two_row_msl.contains("device const long* b_w_a"),
        "missing read-only 64-bit input buffers:\n{two_row_msl}"
    );
    assert!(
        two_row_msl.contains("for (ulong ") && two_row_msl.contains("< 2ul"),
        "missing bounded row loop over 0..2:\n{two_row_msl}"
    );
    let guard_pos = two_row_msl.find("< 30ul").expect("guard present");
    let targets_load_pos = two_row_msl
        .find("b_targets[")
        .expect("two-row MSL must read b_targets");
    assert!(
        guard_pos < targets_load_pos,
        "lane guard must precede b_targets buffer read:\n{two_row_msl}"
    );
    let wa_load_pos = two_row_msl
        .find("b_w_a[")
        .expect("two-row MSL must read b_w_a");
    assert!(
        guard_pos < wa_load_pos,
        "lane guard must precede b_w_a buffer read:\n{two_row_msl}"
    );
}
