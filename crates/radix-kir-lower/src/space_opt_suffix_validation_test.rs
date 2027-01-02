//! Fail-closed validation and runtime contract-breach fault tests for
//! `space_opt_suffix` (`#3104`). Zero embedded Faber source.

use crate::grid_reduce::TermCapture;
use crate::space_opt_dense::SpaceOptDenseMembership;
use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowResidual,
    build_factor_prep_stage,
};
use crate::space_opt_suffix::{
    SpaceOptIncumbentBuffers, SpaceOptIncumbentSource, SpaceOptSuffixConfig, SpaceOptSuffixError,
    build_suffix_fold_program, build_suffix_fold_stages,
};
use radix_kir::build::expr::{add, lit_bool, lit_u64};
use radix_kir::ir::VarId;
use radix_kir::printer::BindingSource;
use radix_kir::{FAULT_FATAL_ARITHMETIC, Program, ScalarType, Target};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::compile_lane_stage;
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value, run as run_oracle};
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

fn simple_plan(op: MirDeviceSpaceExtremumOp, width: MirDeviceIntWidth) -> MirDeviceSpaceFactorPlan {
    let cb = width.bytes();
    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: width,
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
        ordered_extents: vec![4, 3, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 4,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 3,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 2,
            },
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: width,
        accumulator_width: width,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: 0, hi: 20 },
        proven_intermediate_hull: MirDeviceIntRange { lo: 0, hi: 20 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: 1 }],
            proven_range: MirDeviceIntRange { lo: 1, hi: 1 },
        },
        unary: vec![MirDeviceUnaryFactor {
            axis: 0,
            extent: 4,
            slice: slice(1, 4, cb),
            terms: vec![MirDeviceFactorTerm::AxisLinear { axis: 0, coeff: 1 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 3 },
        }],
        pairs: Vec::new(),
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 5,
            padded_total_bytes: 5 * cb,
        },
    }
}

fn base_config() -> SpaceOptSuffixConfig {
    let mut cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64),
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("val_suffix", 4096),
        1,
        4,
        "out",
        ScalarType::I64,
        16384,
    );
    cfg.result_presence_name = Some("present".to_owned());
    cfg
}

fn run_clif_expect_fault(
    program: &Program,
    target: &Target,
    buffers: &mut HashMap<String, Vec<u8>>,
    scalars: &HashMap<String, Vec<u8>>,
) -> u32 {
    let mut scratches: HashMap<String, Vec<u8>> = program
        .scratch
        .iter()
        .map(|s| {
            let len = s.len.literal().expect("literal").expect("len") as usize;
            (
                s.name.clone(),
                vec![0u8; len * s.elem.size_bytes() as usize],
            )
        })
        .collect();

    for (stage_idx, stage) in program.stages.iter().enumerate() {
        let compiled = compile_lane_stage(program, target, stage_idx).expect("compile clif");
        let grid_x = stage
            .launch
            .grid
            .get(0)
            .and_then(|s| s.literal().ok().flatten())
            .expect("grid_x");
        let consts: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .filter_map(|b| match &b.source {
                BindingSource::Constants(block) => {
                    let mut bytes = vec![0u8; block.size as usize];
                    for entry in &block.entries {
                        let radix_kir::ConstantValue::Scalar { name, .. } = &entry.value else {
                            panic!("unexpected const");
                        };
                        let val = scalars.get(name).expect("scalar");
                        let start = entry.offset as usize;
                        bytes[start..start + val.len()].copy_from_slice(val);
                    }
                    Some(bytes)
                }
                _ => None,
            })
            .collect();
        let mut cidx = 0usize;
        enum Kind {
            Buf(String),
            Scr(String),
            Con(usize),
        }
        let kinds: Vec<Kind> = compiled
            .stage
            .bindings
            .iter()
            .map(|b| match &b.source {
                BindingSource::Param(radix_kir::param::BoundParam::Buffer { name, .. }) => {
                    Kind::Buf(name.clone())
                }
                BindingSource::Scratch(name) => Kind::Scr(name.clone()),
                BindingSource::Constants(_) => {
                    let i = cidx;
                    cidx += 1;
                    Kind::Con(i)
                }
                other => panic!("unexpected binding {other:?}"),
            })
            .collect();
        let mut rows = Vec::new();
        for kind in &kinds {
            match kind {
                Kind::Buf(name) => {
                    let b = buffers.get_mut(name).expect("buf");
                    rows.push(PackedArgRepr {
                        read: b.as_ptr(),
                        scratch: b.as_mut_ptr(),
                        len: b.len(),
                        element: 0,
                    });
                }
                Kind::Scr(name) => {
                    let b = scratches.get_mut(name).expect("scr");
                    rows.push(PackedArgRepr {
                        read: b.as_ptr(),
                        scratch: b.as_mut_ptr(),
                        len: b.len(),
                        element: 1,
                    });
                }
                Kind::Con(i) => {
                    let b = &consts[*i];
                    rows.push(PackedArgRepr {
                        read: b.as_ptr(),
                        scratch: std::ptr::null_mut(),
                        len: b.len(),
                        element: 0,
                    });
                }
            }
        }
        let mut status = [u32::MAX; 4];
        unsafe {
            (compiled.entry())(0, grid_x, rows.as_ptr(), rows.len(), status.as_mut_ptr());
        }
        if status[abi::STATUS_KIND] != abi::STATUS_OK {
            return status[abi::STATUS_KIND];
        }
    }
    abi::STATUS_OK
}

#[test]
fn space_opt_6_6_validation_rejects_invalid_geometry_overflows_tampered_prep_and_collisions() {
    let clif = Target::cranelift();
    let metal = Target::metal();

    // 1. Invalid split_depth (0, == rank, > rank).
    for bad_depth in [0usize, 3, 4] {
        let mut cfg = base_config();
        cfg.split_depth = bad_depth;
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::InvalidSplitDepth { .. })
        ));
    }

    // 2. Invalid max_tile_len (0, > u32::MAX).
    for bad_tile in [0u64, u64::from(u32::MAX) + 1] {
        let mut cfg = base_config();
        cfg.max_tile_len = bad_tile;
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::InvalidMaxTileLen { .. })
        ));
    }

    // 3. Checked product overflows (prefix_count, suffix_size, domain_capacity, max_tile_len * suffix_size).
    {
        let mut cfg = base_config();
        let mut plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        plan.ordered_extents = vec![1 << 40, 1 << 40, 2];
        cfg.split_depth = 2;
        cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        };
        assert!(build_suffix_fold_program(&cfg, &clif).is_err());
    }
    {
        let mut cfg = base_config();
        let mut plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        plan.ordered_extents = vec![2, 1 << 40, 1 << 40];
        cfg.split_depth = 1;
        cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        };
        assert!(build_suffix_fold_program(&cfg, &clif).is_err());
    }
    {
        let mut cfg = base_config();
        let mut plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        plan.ordered_extents = vec![1 << 35, 1 << 30, 1];
        plan.axis_domains = vec![
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 1 << 35,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 1 << 30,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 1,
            },
        ];
        plan.unary.clear();
        plan.scratch.logical_cell_count = 1;
        plan.scratch.padded_total_bytes = 8;
        cfg.split_depth = 1;
        cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::CapacityOverflow)
        ));
    }
    {
        let mut cfg = base_config();
        let mut plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        // domain_capacity = 2 * 2^62 = 2^63 (fits u64), but max_tile_len=8 * 2^62 overflows u64!
        plan.ordered_extents = vec![2, 1 << 31, 1 << 31];
        plan.axis_domains = vec![
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 2,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 1 << 31,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 1 << 31,
            },
        ];
        plan.unary.clear();
        plan.scratch.logical_cell_count = 1;
        plan.scratch.padded_total_bytes = 8;
        cfg.split_depth = 1;
        cfg.max_tile_len = 8;
        cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::CapacityOverflow)
        ));
    }

    // 4. Invalid count_scalar / id_scalar.
    for bad_scalar in [ScalarType::I32, ScalarType::I64, ScalarType::F32] {
        let mut cfg = base_config();
        cfg.count_scalar = bad_scalar;
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::UnsupportedScalarType {
                role: "count_scalar",
                ..
            })
        ));
        let mut cfg2 = base_config();
        cfg2.id_scalar = bad_scalar;
        assert!(matches!(
            build_suffix_fold_program(&cfg2, &clif),
            Err(SpaceOptSuffixError::UnsupportedScalarType {
                role: "id_scalar",
                ..
            })
        ));
    }

    // 5. Mismatched plan.membership vs config.membership & impure membership.
    {
        let mut cfg = base_config();
        cfg.membership = Some(SpaceOptDenseMembership {
            coords: vec![VarId(0), VarId(1), VarId(2)],
            block: Vec::new(),
            value: lit_bool(true),
            captures: Vec::new(),
        });
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::InvalidMembership(_))
        ));
    }
    {
        let mut cfg = base_config();
        let mut plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        plan.membership = MirDeviceMembership::PredicateHelper {
            predicate_captures: 0,
        };
        cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::InvalidMembership(_))
        ));
        // Faulting `add` in membership rejected.
        cfg.membership = Some(SpaceOptDenseMembership {
            coords: vec![VarId(0), VarId(1), VarId(2)],
            block: Vec::new(),
            value: radix_kir::build::expr::eq(
                add(radix_kir::Expr::Var(VarId(0)), lit_u64(1)),
                lit_u64(1),
            ),
            captures: Vec::new(),
        });
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::InvalidMembership(_))
        ));
    }

    // 6. Tampered external prep_layout in direct build_suffix_fold_stages.
    {
        let cfg = base_config();
        let (_, _, prep_layout) =
            build_factor_prep_stage(&cfg.prep_source, &cfg.prep_config, &metal).expect("prep");
        let mut tampered_name = prep_layout.clone();
        tampered_name.scratch_name = "wrong_scratch".to_owned();
        assert!(matches!(
            build_suffix_fold_stages(&cfg, &tampered_name, &metal),
            Err(SpaceOptSuffixError::NameCollision(_))
        ));

        let mut tampered_cells = prep_layout.clone();
        tampered_cells.logical_cell_count += 1;
        assert!(build_suffix_fold_stages(&cfg, &tampered_cells, &metal).is_err());

        let mut tampered_slice = prep_layout.clone();
        tampered_slice.unary_slices[0].offset_cells += 1;
        assert!(build_suffix_fold_stages(&cfg, &tampered_slice, &metal).is_err());

        // Plan width / device_max_bits / cell_size_bytes invariants on external prep_layout.
        let synthetic_layout = |cell_scalar: ScalarType, acc_scalar: ScalarType| {
            let mut l = prep_layout.clone();
            l.cell_scalar = cell_scalar;
            l.acc_scalar = acc_scalar;
            l.alignment_bytes = u64::from(cell_scalar.size_bytes());
            l.padded_total_bytes = l.logical_cell_count * u64::from(cell_scalar.size_bytes());
            l
        };

        // 6a. table_cell_width (I64) > accumulator_width (I32).
        let mut cell_gt_acc = cfg.clone();
        let mut p_cell_gt_acc = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        p_cell_gt_acc.accumulator_width = MirDeviceIntWidth::I32;
        p_cell_gt_acc.output_binding = MirDeviceOutputBinding::ScalarScore {
            output_width: MirDeviceIntWidth::I32,
            has_fallback: false,
        };
        cell_gt_acc.output_elem = ScalarType::I32;
        cell_gt_acc.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan: p_cell_gt_acc,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_stages(
                &cell_gt_acc,
                &synthetic_layout(ScalarType::I64, ScalarType::I32),
                &metal
            ),
            Err(SpaceOptSuffixError::InvalidPlan(_))
        ));

        // 6b. Invalid device_max_bits (16).
        let mut bad_max_bits = cfg.clone();
        let mut p_bad_bits = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        p_bad_bits.device_max_bits = 16;
        bad_max_bits.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan: p_bad_bits,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_stages(&bad_max_bits, &prep_layout, &metal),
            Err(SpaceOptSuffixError::InvalidPlan(_))
        ));

        // 6c. accumulator_width.bits() (64) > device_max_bits (32).
        let mut acc_gt_max = cfg.clone();
        let mut p_acc_gt = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        p_acc_gt.device_max_bits = 32;
        acc_gt_max.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan: p_acc_gt,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_stages(&acc_gt_max, &prep_layout, &metal),
            Err(SpaceOptSuffixError::InvalidPlan(_))
        ));

        // 6d. Mismatched scratch.cell_size_bytes (4 when table_cell_width = I64).
        let mut bad_cell_sz = cfg.clone();
        let mut p_bad_csz = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        p_bad_csz.scratch.cell_size_bytes = 4;
        bad_cell_sz.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan: p_bad_csz,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_stages(&bad_cell_sz, &prep_layout, &metal),
            Err(SpaceOptSuffixError::Prep(_))
        ));
    }

    // 6e. id_scalar = U32 rejects prefix_count > u32::MAX + 1.
    {
        let mut cfg = base_config();
        let mut plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        plan.ordered_extents = vec![u64::from(u32::MAX) + 2, 2];
        plan.axis_domains = vec![
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: u64::from(u32::MAX) + 2,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 2,
            },
        ];
        plan.unary.clear();
        plan.scratch.logical_cell_count = 1;
        plan.scratch.padded_total_bytes = 8;
        cfg.id_scalar = ScalarType::U32;
        cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::UnsupportedScalarType {
                role: "id_scalar",
                scalar: ScalarType::U32,
            })
        ));
    }

    // 7. Tight max_scratch_bytes (including when scored_count_output_name adds W * 8 bytes).
    {
        let mut cfg = base_config();
        cfg.max_workgroups = 4;
        // prep = 5*8=40; partial_layout = 4*(4+8+8+4)=96 -> 136 bytes.
        cfg.max_scratch_bytes = 136;
        assert!(build_suffix_fold_program(&cfg, &clif).is_ok());

        cfg.scored_count_output_name = Some("scored".to_owned());
        // Now needs 136 + 4*8 = 168 bytes!
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::ScratchBudgetExceeded {
                required_bytes: 168,
                budget_bytes: 136
            })
        ));
    }

    // 8. Address limit exceeded on survivor_ids or partial scratch.
    {
        let mut cfg = base_config();
        cfg.max_tile_len = (u64::from(u32::MAX) / 8) + 1;
        cfg.id_scalar = ScalarType::U64;
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::AddressLimitExceeded { .. })
        ));
    }

    // 9. Colliding names across incumbent, incumbent_out, scored_count, presence, output, captures.
    {
        let mut cfg = base_config();
        cfg.incumbent = SpaceOptIncumbentSource::Buffers {
            valid_buf: "inc_v".to_owned(),
            score_buf: "inc_s".to_owned(),
            ordinal_buf: "inc_o".to_owned(),
        };
        cfg.incumbent_out = Some(SpaceOptIncumbentBuffers {
            valid_buf: "inc_v".to_owned(),
            score_buf: "out_s".to_owned(),
            ordinal_buf: "out_o".to_owned(),
        });
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::NameCollision(_))
        ));
    }
    {
        let mut cfg = base_config();
        cfg.scored_count_output_name = Some("out".to_owned());
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::NameCollision(_))
        ));
    }
    {
        let mut cfg = base_config();
        cfg.membership = Some(SpaceOptDenseMembership {
            coords: vec![VarId(0), VarId(1), VarId(2)],
            block: Vec::new(),
            value: lit_bool(true),
            captures: vec![TermCapture::Scalar {
                name: "survivor_ids".to_owned(),
                ty: ScalarType::I64,
            }],
        });
        let mut plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
        plan.membership = MirDeviceMembership::PredicateHelper {
            predicate_captures: 1,
        };
        cfg.prep_source = SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        };
        assert!(matches!(
            build_suffix_fold_program(&cfg, &clif),
            Err(SpaceOptSuffixError::NameCollision(_))
        ));
    }
}

#[test]
fn space_opt_6_6_runtime_contract_breaches_and_overflows_fault_cleanly() {
    let clif = Target::cranelift();
    let metal = Target::metal();

    // 1. active_count > max_tile_len, orig_prefix_id >= prefix_count, incumbent_ordinal >= domain_capacity.
    let mut cfg = base_config();
    cfg.incumbent = SpaceOptIncumbentSource::ScalarParams {
        valid_param: "inc_v".to_owned(),
        score_param: "inc_s".to_owned(),
        ordinal_param: "inc_o".to_owned(),
    };
    cfg.max_workgroups = 4;
    let (clif_prog, _) = build_suffix_fold_program(&cfg, &clif).expect("clif fault prog");
    let mut metal_cfg = cfg.clone();
    metal_cfg.workgroup_x_override = Some(8);
    let (metal_prog, _) = build_suffix_fold_program(&metal_cfg, &metal).expect("metal fault prog");

    let domain_cap = 24u64;
    for (label, surv, active_cnt, inc_v, inc_o) in [
        ("active_oob", vec![0u64, 1, 2, 3], 5u32, 0u32, 0u64),
        ("prefix_oob", vec![0u64, 4, 2, 3], 2u32, 0u32, 0u64),
        ("incumbent_oob", vec![0u64], 1u32, 1u32, domain_cap),
    ] {
        let surv_bytes: Vec<u8> = surv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let active_bytes = active_cnt.to_le_bytes().to_vec();
        for prog in [&clif_prog, &metal_prog] {
            let mut mem = Memory::new()
                .with_buffer(
                    "survivor_ids",
                    Buffer::from_bytes(ScalarType::U64, surv_bytes.clone()),
                )
                .with_buffer(
                    "active_count",
                    Buffer::from_bytes(ScalarType::U32, active_bytes.clone()),
                )
                .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
                .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1))
                .with_scalar("inc_v", Value::Int(i128::from(inc_v)))
                .with_scalar("inc_s", Value::Int(0))
                .with_scalar("inc_o", Value::Int(i128::from(inc_o)));
            let exec = run_oracle(prog, &mut mem).expect("oracle run");
            assert_eq!(
                exec.fault.map(|f| f.kind),
                Some(FaultKind::Explicit {
                    code: FAULT_FATAL_ARITHMETIC,
                    detail: None,
                }),
                "{label} must fault cleanly on oracle"
            );
        }

        let mut bufs = HashMap::new();
        bufs.insert("survivor_ids".to_owned(), surv_bytes);
        bufs.insert("active_count".to_owned(), active_bytes);
        bufs.insert("out".to_owned(), vec![0u8; 8]);
        bufs.insert("present".to_owned(), vec![0u8; 4]);
        let mut scalars = HashMap::new();
        scalars.insert("inc_v".to_owned(), inc_v.to_le_bytes().to_vec());
        scalars.insert("inc_s".to_owned(), 0i64.to_le_bytes().to_vec());
        scalars.insert("inc_o".to_owned(), inc_o.to_le_bytes().to_vec());
        let st = run_clif_expect_fault(&clif_prog, &clif, &mut bufs, &scalars);
        assert_eq!(st, abi::STATUS_FATAL, "{label} must fault on clif");
    }

    // 2. RowResiduals score overflow (Stage 0 cells fit i64; Stage 1 sum overflows i64 -> combine faults).
    let mut row_plan = simple_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
    row_plan.axis_domains[0] = MirDeviceAxisDomain::ExplicitValues(vec![0, 1_000_000_000, 1, 2]);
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
    let row_source = SpaceOptPrepSource::RowResiduals {
        plan: row_plan,
        capture_names: vec!["c".to_owned()],
        row_extent: 1,
        scalar_constant: 0,
        residuals: vec![SpaceOptRowResidual {
            weight: None,
            constant_atoms: vec![crate::space_opt_prep::SpaceOptRowConstAtom::RowTensorRead {
                capture: MirFactorCaptureId(0),
                row_dim: 0,
                coeff: 1,
            }],
            axis_atoms,
        }],
    };
    let mut ovf_cfg = SpaceOptSuffixConfig::new(
        row_source,
        SpaceOptPrepConfig::new("row_ovf", 4096),
        1,
        2,
        "out",
        ScalarType::I64,
        16384,
    );
    ovf_cfg.result_presence_name = Some("present".to_owned());
    let (ovf_prog, _) = build_suffix_fold_program(&ovf_cfg, &clif).expect("row ovf prog");
    // c_0 = 2.5e9 -> constant = 6.25e18 (fits i64); at a_0 = 1e9 (prefix 1), unary[0] = 2*2.5e9*1e9 + 1e18 = 6e18 (fits i64).
    // Sum in Stage 1 = 1.225e19 > i64::MAX -> lane_overflow = 1 -> combine faults cleanly!
    let c_bytes = 2_500_000_000i64.to_le_bytes().to_vec();
    let mut mem_ovf = Memory::new()
        .with_buffer("c", Buffer::from_bytes(ScalarType::I64, c_bytes))
        .with_buffer(
            "survivor_ids",
            Buffer::from_bytes(ScalarType::U64, 1u64.to_le_bytes().to_vec()),
        )
        .with_buffer(
            "active_count",
            Buffer::from_bytes(ScalarType::U32, 1u32.to_le_bytes().to_vec()),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    let exec_ovf = run_oracle(&ovf_prog, &mut mem_ovf).expect("oracle row ovf");
    assert_eq!(
        exec_ovf.fault.map(|f| f.kind),
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        })
    );
}

#[test]
fn space_opt_6_6_metal_rank2_pair_and_unit_suffix_prove_bounds_without_prebarrier_fault() {
    let metal = Target::metal();

    // 1. Rank-2 [4, 3] (split_depth = 1) with pair(0, 1) on Metal (wg_x = 8 > 1).
    let rank2_plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::ArgMin,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ArgPointCoordinates { rank: 2 },
        ordered_extents: vec![4, 3],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1)],
        term_binder: MirLocalId(2),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![1, 2, 3, 4]),
            MirDeviceAxisDomain::ExplicitValues(vec![5, 2, 4]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -100, hi: 100 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 100 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 8),
            terms: vec![MirDeviceFactorTerm::Constant { value: 10 }],
            proven_range: MirDeviceIntRange { lo: 10, hi: 10 },
        },
        unary: Vec::new(),
        pairs: vec![MirDevicePairFactor {
            left_axis: 0,
            right_axis: 1,
            left_extent: 4,
            right_extent: 3,
            slice: slice(1, 12, 8),
            terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                left_axis: 0,
                right_axis: 1,
                coeff: -2,
            }],
            proven_range: MirDeviceIntRange { lo: -40, hi: 0 },
        }],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 13,
            padded_total_bytes: 104,
        },
    };
    let mut rank2_cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: rank2_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("rank2_pair", 4096),
        1,
        3,
        "out",
        ScalarType::I64,
        16384,
    );
    rank2_cfg.result_presence_name = Some("present".to_owned());
    rank2_cfg.workgroup_x_override = Some(8);
    let (rank2_prog, rank2_layout) =
        build_suffix_fold_program(&rank2_cfg, &metal).expect("rank2 pair metal builds");
    assert_eq!(rank2_layout.workgroup_x, 8);
    let mut mem_r2 = Memory::new()
        .with_buffer(
            "survivor_ids",
            Buffer::from_bytes(
                ScalarType::U64,
                [3u64, 1u64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        )
        .with_buffer(
            "active_count",
            Buffer::from_bytes(ScalarType::U32, 2u32.to_le_bytes().to_vec()),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    let exec_r2 = run_oracle(&rank2_prog, &mut mem_r2).expect("rank2 oracle");
    assert_eq!(exec_r2.fault, None);
    assert_eq!(mem_r2.buffers["present"].u32s(), &[1]);
    // Prefix 3 (a=4), suffix 0 (b=5): score = 10 - 2*4*5 = -30, source_ord = 3*3 + 0 = 9.
    assert_eq!(
        i64::from_le_bytes(mem_r2.buffers["out"].bytes().try_into().expect("8")),
        9
    );

    // 2. Unit-suffix [4, 1] (split_depth = 1) with unary[0] on Metal (wg_x = 8 > 1).
    let unit_plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::ArgMin,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ArgPointCoordinates { rank: 2 },
        ordered_extents: vec![4, 1],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1)],
        term_binder: MirLocalId(2),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![5, -3, 2, -4]),
            MirDeviceAxisDomain::ExplicitValues(vec![0]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -20, hi: 20 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -20, hi: 20 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 8),
            terms: vec![MirDeviceFactorTerm::Constant { value: 0 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 0 },
        },
        unary: vec![MirDeviceUnaryFactor {
            axis: 0,
            extent: 4,
            slice: slice(1, 4, 8),
            terms: vec![MirDeviceFactorTerm::AxisLinear { axis: 0, coeff: 1 }],
            proven_range: MirDeviceIntRange { lo: -4, hi: 5 },
        }],
        pairs: Vec::new(),
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 5,
            padded_total_bytes: 40,
        },
    };
    let mut unit_cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: unit_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("unit_suffix", 4096),
        1,
        4,
        "out",
        ScalarType::I64,
        16384,
    );
    unit_cfg.result_presence_name = Some("present".to_owned());
    unit_cfg.workgroup_x_override = Some(8);
    let (unit_prog, unit_layout) =
        build_suffix_fold_program(&unit_cfg, &metal).expect("unit suffix metal builds");
    assert_eq!(unit_layout.workgroup_x, 8);
    let mut mem_u = Memory::new()
        .with_buffer(
            "survivor_ids",
            Buffer::from_bytes(
                ScalarType::U64,
                [3u64, 1u64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        )
        .with_buffer(
            "active_count",
            Buffer::from_bytes(ScalarType::U32, 2u32.to_le_bytes().to_vec()),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    let exec_u = run_oracle(&unit_prog, &mut mem_u).expect("unit suffix oracle");
    assert_eq!(exec_u.fault, None);
    assert_eq!(mem_u.buffers["present"].u32s(), &[1]);
    // Prefix 3 (a=-4), suffix 0 -> score = -4, source_ord = 3*1 + 0 = 3.
    assert_eq!(
        i64::from_le_bytes(mem_u.buffers["out"].bytes().try_into().expect("8")),
        3
    );
}
