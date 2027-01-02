//! Focused unit tests for `space_opt_bounds` (`#3102`). Zero embedded Faber source.

use crate::space_opt_bounds::{
    SpaceOptBoundsLayout, SpaceOptPrefixBoundsConfig, build_prefix_bounds_program,
};
use crate::space_opt_prep::{SpaceOptPrepConfig, SpaceOptPrepSource};
use radix_kir::{Program, ScalarType, Target};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::compile_lane_stage;
use radix_kir_oracle::{Buffer, Memory, Value, run as run_oracle};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorSlice, MirDeviceFactorTerm,
    MirDeviceIntRange, MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding,
    MirDevicePairFactor, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor, MirLocalId,
};

fn slice(offset_cells: u64, len_cells: u64, cell_bytes: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * cell_bytes,
        len_bytes: len_cells * cell_bytes,
    }
}

fn unary_factor(
    axis: u32,
    extent: u64,
    off: u64,
    cb: u64,
    terms: Vec<MirDeviceFactorTerm>,
    lo: i64,
    hi: i64,
) -> MirDeviceUnaryFactor {
    MirDeviceUnaryFactor {
        axis,
        extent,
        slice: slice(off, extent, cb),
        terms,
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

fn pair_factor(
    left_axis: u32,
    right_axis: u32,
    left_extent: u64,
    right_extent: u64,
    off: u64,
    cb: u64,
    coeff: i64,
    lo: i64,
    hi: i64,
) -> MirDevicePairFactor {
    MirDevicePairFactor {
        left_axis,
        right_axis,
        left_extent,
        right_extent,
        slice: slice(off, left_extent * right_extent, cb),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis,
            right_axis,
            coeff,
        }],
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

#[allow(clippy::too_many_arguments)]
fn scalar_plan(
    op: MirDeviceSpaceExtremumOp,
    width: MirDeviceIntWidth,
    extents: Vec<u64>,
    domains: Vec<MirDeviceAxisDomain>,
    const_val: i64,
    unary: Vec<MirDeviceUnaryFactor>,
    pairs: Vec<MirDevicePairFactor>,
    score_range: (i64, i64),
    hull: (i64, i64),
    logical_cells: u64,
) -> MirDeviceSpaceFactorPlan {
    let cb = width.bytes();
    let rank = extents.len();
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: width,
            has_fallback: false,
        },
        ordered_extents: extents,
        coordinate_locals: (0..rank).map(|i| MirLocalId(i as u32)).collect(),
        term_binder: MirLocalId(rank as u32),
        axis_domains: domains,
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: width,
        accumulator_width: width,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange {
            lo: score_range.0,
            hi: score_range.1,
        },
        proven_intermediate_hull: MirDeviceIntRange {
            lo: hull.0,
            hi: hull.1,
        },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: const_val }],
            proven_range: MirDeviceIntRange {
                lo: const_val,
                hi: const_val,
            },
        },
        unary,
        pairs,
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: logical_cells,
            padded_total_bytes: logical_cells * cb,
        },
    }
}

/// Extended Dials `[4, 3, 2]` plan (`a in [0, 2, 1, 9]`, `b in [0, 1, 3]`, `c in [0, 2]`):
/// `(a + b + c - 4)^2 + (2a - b + 2c - 1)^2` -> 36 cells.
fn extended_dials_plan(cell_width: MirDeviceIntWidth) -> MirDeviceSpaceFactorPlan {
    let cb = cell_width.bytes();
    scalar_plan(
        MirDeviceSpaceExtremumOp::Min,
        cell_width,
        vec![4, 3, 2],
        vec![
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1, 9]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        17,
        vec![
            unary_factor(
                0,
                4,
                1,
                cb,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 0,
                        coeff: -12,
                    },
                ],
                -108,
                405,
            ),
            unary_factor(
                1,
                3,
                5,
                cb,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                -18,
                18,
            ),
            unary_factor(
                2,
                2,
                8,
                cb,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 2,
                        coeff: -12,
                    },
                ],
                -24,
                20,
            ),
        ],
        vec![
            pair_factor(0, 1, 4, 3, 10, cb, -2, -54, 0),
            pair_factor(0, 2, 4, 2, 22, cb, 10, 0, 180),
            pair_factor(1, 2, 3, 2, 30, cb, -2, -12, 0),
        ],
        (-200, 650),
        (-250, 700),
        36,
    )
}

fn host_phase_4_2_bounds_and_flags(
    plan: &MirDeviceSpaceFactorPlan,
    split_depth: usize,
    prefix_offset: u64,
    tile_len: u64,
    incumbent_valid: u32,
    incumbent_score: i128,
) -> (Vec<Option<i128>>, Vec<u32>) {
    let mut cells = vec![0i128; plan.scratch.logical_cell_count as usize];
    let axis_val = |axis: usize, pos: usize| match &plan.axis_domains[axis] {
        MirDeviceAxisDomain::Range { start, step, .. } => {
            i128::from(*start) + i128::from(pos as i64) * i128::from(*step)
        }
        MirDeviceAxisDomain::ExplicitValues(vals) => i128::from(vals[pos]),
    };
    let eval_terms = |terms: &[MirDeviceFactorTerm], coords: &[(u32, usize)]| -> i128 {
        let lookup = |axis: u32| {
            let pos = coords.iter().find(|(a, _)| *a == axis).expect("axis").1;
            axis_val(axis as usize, pos)
        };
        terms
            .iter()
            .map(|&t| match t {
                MirDeviceFactorTerm::Constant { value } => i128::from(value),
                MirDeviceFactorTerm::AxisLinear { axis, coeff } => i128::from(coeff) * lookup(axis),
                MirDeviceFactorTerm::AxisSquare { axis, coeff } => {
                    let x = lookup(axis);
                    i128::from(coeff) * x * x
                }
                MirDeviceFactorTerm::AxisPairProduct {
                    left_axis,
                    right_axis,
                    coeff,
                } => i128::from(coeff) * lookup(left_axis) * lookup(right_axis),
                other => panic!("unexpected term: {other:?}"),
            })
            .sum()
    };
    cells[plan.constant.slice.offset_cells as usize] = eval_terms(&plan.constant.terms, &[]);
    for u in &plan.unary {
        for pos in 0..(u.extent as usize) {
            cells[u.slice.offset_cells as usize + pos] = eval_terms(&u.terms, &[(u.axis, pos)]);
        }
    }
    for p in &plan.pairs {
        for pl in 0..(p.left_extent as usize) {
            for pr in 0..(p.right_extent as usize) {
                cells[p.slice.offset_cells as usize + pl * (p.right_extent as usize) + pr] =
                    eval_terms(&p.terms, &[(p.left_axis, pl), (p.right_axis, pr)]);
            }
        }
    }

    let rank = plan.ordered_extents.len();
    let total_prefixes: u64 = plan.ordered_extents[..split_depth].iter().product();
    let is_min = matches!(
        plan.op,
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin
    );
    let pick = |a: i128, b: i128| if is_min { a.min(b) } else { a.max(b) };
    let unary_map: std::collections::BTreeMap<usize, usize> = plan
        .unary
        .iter()
        .map(|u| (u.axis as usize, u.slice.offset_cells as usize))
        .collect();
    let pair_map: std::collections::BTreeMap<(usize, usize), (usize, usize)> = plan
        .pairs
        .iter()
        .map(|p| {
            (
                (p.left_axis as usize, p.right_axis as usize),
                (p.slice.offset_cells as usize, p.right_extent as usize),
            )
        })
        .collect();
    let row_extrema: std::collections::BTreeMap<(usize, usize), Vec<i128>> = pair_map
        .iter()
        .filter(|&(&(l, _), _)| l >= split_depth)
        .map(|(&(l, r), &(off, r_ext))| {
            let l_ext = plan.ordered_extents[l] as usize;
            let exts = (0..l_ext)
                .map(|x| {
                    let base = off + x * r_ext;
                    cells[base..(base + r_ext)]
                        .iter()
                        .copied()
                        .fold(cells[base], pick)
                })
                .collect();
            ((l, r), exts)
        })
        .collect();

    let mut bounds = Vec::with_capacity(tile_len as usize);
    let mut flags = Vec::with_capacity(tile_len as usize);
    for slot in 0..tile_len {
        let Some(gp) = prefix_offset
            .checked_add(slot)
            .filter(|&g| g < total_prefixes)
        else {
            bounds.push(None);
            flags.push(0);
            continue;
        };
        let mut coords = vec![0usize; split_depth];
        let mut rem = gp as usize;
        for p in (0..split_depth).rev() {
            let ext = plan.ordered_extents[p] as usize;
            coords[p] = rem % ext;
            rem /= ext;
        }
        let mut total = cells[plan.constant.slice.offset_cells as usize];
        for p in 0..split_depth {
            if let Some(&u_off) = unary_map.get(&p) {
                total += cells[u_off + coords[p]];
            }
            for q in (p + 1)..split_depth {
                if let Some(&(p_off, r_ext)) = pair_map.get(&(p, q)) {
                    total += cells[p_off + coords[p] * r_ext + coords[q]];
                }
            }
        }
        for i in split_depth..rank {
            let ext_i = plan.ordered_extents[i] as usize;
            let axis_best = (0..ext_i)
                .map(|x| {
                    let mut val = unary_map.get(&i).map_or(0, |&u_off| cells[u_off + x]);
                    for (p, &cp) in coords.iter().enumerate() {
                        if let Some(&(p_off, _)) = pair_map.get(&(p, i)) {
                            val += cells[p_off + cp * ext_i + x];
                        }
                    }
                    for j in (i + 1)..rank {
                        if let Some(re) = row_extrema.get(&(i, j)) {
                            val += re[x];
                        }
                    }
                    val
                })
                .reduce(pick)
                .expect("non-empty extent");
            total += axis_best;
        }
        let keep = incumbent_valid == 0
            || if is_min {
                total <= incumbent_score
            } else {
                total >= incumbent_score
            };
        bounds.push(Some(total));
        flags.push(u32::from(keep));
    }
    (bounds, flags)
}

fn invoke_clif_stage(
    stage: &radix_kir_clif::kir::KirLaneStage,
    buffers: &mut [(&str, Vec<u8>)],
    scalars: &[(&str, Vec<u8>)],
    scratches: &mut [(&str, Vec<u8>)],
    lane_end: u64,
) {
    use radix_kir::param::BoundParam;
    use radix_kir::printer::BindingSource;

    let mut constants_storage: Vec<Vec<u8>> = stage
        .stage
        .bindings
        .iter()
        .filter_map(|b| match &b.source {
            BindingSource::Constants(block) => {
                let mut bytes = vec![0u8; block.size as usize];
                for entry in &block.entries {
                    let radix_kir::ConstantValue::Scalar { name, .. } = &entry.value else {
                        panic!("unexpected constant entry: {:?}", entry.value);
                    };
                    let (_, val) = scalars
                        .iter()
                        .find(|(s, _)| s == name)
                        .expect("bound scalar");
                    let start = entry.offset as usize;
                    bytes[start..start + val.len()].copy_from_slice(val);
                }
                Some(bytes)
            }
            _ => None,
        })
        .collect();

    let mut const_idx = 0usize;
    let rows: Vec<PackedArgRepr> = stage
        .stage
        .bindings
        .iter()
        .map(|b| match &b.source {
            BindingSource::Param(BoundParam::Buffer { name, .. }) => {
                let (_, bytes) = buffers
                    .iter_mut()
                    .find(|(n, _)| n == name)
                    .expect("bound buffer");
                PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: bytes.as_mut_ptr(),
                    len: bytes.len(),
                    element: 0,
                }
            }
            BindingSource::Scratch(name) => {
                let (_, bytes) = scratches
                    .iter_mut()
                    .find(|(n, _)| n == name)
                    .expect("bound scratch");
                PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: bytes.as_mut_ptr(),
                    len: bytes.len(),
                    element: 1,
                }
            }
            BindingSource::Constants(_) => {
                let bytes = &mut constants_storage[const_idx];
                const_idx += 1;
                PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 0,
                }
            }
            other => panic!("unexpected binding source: {other:?}"),
        })
        .collect();

    let mut status = [u32::MAX; 4];
    unsafe {
        (stage.entry())(0, lane_end, rows.as_ptr(), rows.len(), status.as_mut_ptr());
    }
    assert_eq!(
        status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "clif kernel faulted: {status:?}"
    );
}

fn run_both_oracle_and_clif(
    program: &Program,
    layout: &SpaceOptBoundsLayout,
    target: &Target,
    prefix_offset: u64,
    incumbent_valid: u32,
    incumbent_score: i64,
    alloc_slots: usize,
) -> (Vec<u32>, Vec<i64>, Vec<u32>, Vec<i64>) {
    const FLAG_SENTINEL: u32 = 0xCAFE_BABE;
    const BOUND_SENTINEL: i64 = -777_777_777;

    let init_flags_bytes: Vec<u8> = std::iter::repeat_n(FLAG_SENTINEL, alloc_slots)
        .flat_map(u32::to_le_bytes)
        .collect();
    let init_bounds_bytes: Vec<u8> = std::iter::repeat_n(BOUND_SENTINEL, alloc_slots)
        .flat_map(|v| match layout.acc_scalar {
            ScalarType::I32 => (v as i32).to_le_bytes().to_vec(),
            ScalarType::I64 => v.to_le_bytes().to_vec(),
            other => panic!("unexpected acc_scalar {other:?}"),
        })
        .collect();

    // 1. Oracle run
    let mut mem = Memory::new()
        .with_buffer(
            &layout.flags_output_name,
            Buffer::from_bytes(ScalarType::U32, init_flags_bytes.clone()),
        )
        .with_scalar("prefix_offset", Value::Int(i128::from(prefix_offset)))
        .with_scalar("incumbent_valid", Value::Int(i128::from(incumbent_valid)))
        .with_scalar("incumbent_score", Value::Int(i128::from(incumbent_score)));
    if let Some(bounds_name) = &layout.bounds_output_name {
        mem = mem.with_buffer(
            bounds_name,
            Buffer::from_bytes(layout.acc_scalar, init_bounds_bytes.clone()),
        );
    }
    let exec = run_oracle(program, &mut mem).expect("oracle execution must succeed");
    assert_eq!(exec.fault, None, "oracle execution must not fault");

    let oracle_flags: Vec<u32> = mem.buffers[&layout.flags_output_name]
        .bytes()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect();
    let oracle_bounds: Vec<i64> = match &layout.bounds_output_name {
        Some(bounds_name) => decode_acc_bytes(mem.buffers[bounds_name].bytes(), layout.acc_scalar),
        None => Vec::new(),
    };

    // 2. Cranelift compiled CPU KIR run (all stages compiled and chained)
    let factor_bytes = vec![0xAAu8; layout.prep_layout.padded_total_bytes as usize];
    let row_extrema_bytes = vec![0xBBu8; layout.row_extrema_bytes as usize];
    let mut scratches: Vec<(&str, Vec<u8>)> = vec![
        (&layout.prep_layout.scratch_name, factor_bytes),
        (&layout.row_extrema_scratch_name, row_extrema_bytes),
    ];

    let mut buffers: Vec<(&str, Vec<u8>)> = vec![(&layout.flags_output_name, init_flags_bytes)];
    if let Some(bounds_name) = &layout.bounds_output_name {
        buffers.push((bounds_name, init_bounds_bytes));
    }

    let prefix_offset_bytes = match layout.index_scalar {
        ScalarType::U64 => prefix_offset.to_le_bytes().to_vec(),
        ScalarType::U32 => (prefix_offset as u32).to_le_bytes().to_vec(),
        other => panic!("unexpected index_scalar {other:?}"),
    };
    let inc_score_bytes = match layout.acc_scalar {
        ScalarType::I64 => incumbent_score.to_le_bytes().to_vec(),
        ScalarType::I32 => (incumbent_score as i32).to_le_bytes().to_vec(),
        other => panic!("unexpected acc_scalar {other:?}"),
    };
    let scalars = [
        ("prefix_offset", prefix_offset_bytes),
        ("incumbent_valid", incumbent_valid.to_le_bytes().to_vec()),
        ("incumbent_score", inc_score_bytes),
    ];

    // Stage 0: prep
    let stage0 = compile_lane_stage(program, target, 0).expect("compile prep stage");
    let prep_lanes = layout.prep_layout.grid_x * u64::from(layout.prep_layout.workgroup_x);
    invoke_clif_stage(&stage0, &mut [], &[], &mut scratches, prep_lanes);

    // Stage 1 (optional): row_extrema
    let bounds_stage_idx = if let (Some(re_wg), Some(re_grid)) =
        (layout.row_extrema_workgroup_x, layout.row_extrema_grid_x)
    {
        let stage1 = compile_lane_stage(program, target, 1).expect("compile row_extrema stage");
        invoke_clif_stage(
            &stage1,
            &mut [],
            &[],
            &mut scratches,
            re_grid * u64::from(re_wg),
        );
        2
    } else {
        1
    };

    // Final stage: prefix_bounds (launch across alloc_slots to exercise workgroup padding lanes!)
    let bounds_stage =
        compile_lane_stage(program, target, bounds_stage_idx).expect("compile prefix_bounds stage");
    let pb_lanes = (alloc_slots as u64)
        .max(layout.prefix_bounds_grid_x * u64::from(layout.prefix_bounds_workgroup_x));
    invoke_clif_stage(
        &bounds_stage,
        &mut buffers,
        &scalars,
        &mut scratches,
        pb_lanes,
    );

    let clif_flags: Vec<u32> = buffers[0]
        .1
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect();
    let clif_bounds = if buffers.len() > 1 {
        decode_acc_bytes(&buffers[1].1, layout.acc_scalar)
    } else {
        Vec::new()
    };

    (oracle_flags, oracle_bounds, clif_flags, clif_bounds)
}

fn decode_acc_bytes(bytes: &[u8], acc_scalar: ScalarType) -> Vec<i64> {
    match acc_scalar {
        ScalarType::I32 => bytes
            .chunks_exact(4)
            .map(|c| i64::from(i32::from_le_bytes(c.try_into().expect("4 bytes"))))
            .collect(),
        ScalarType::I64 => bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
            .collect(),
        other => panic!("unexpected acc_scalar {other:?}"),
    }
}

fn assert_matches_reference(
    plan: &MirDeviceSpaceFactorPlan,
    program: &Program,
    layout: &SpaceOptBoundsLayout,
    target: &Target,
    prefix_offset: u64,
    incumbent_valid: u32,
    incumbent_score: i64,
) -> Vec<i64> {
    let tile_len = layout.tile_len as usize;
    let (o_f, o_b, c_f, c_b) = run_both_oracle_and_clif(
        program,
        layout,
        target,
        prefix_offset,
        incumbent_valid,
        incumbent_score,
        tile_len,
    );
    let (ref_b, ref_f) = host_phase_4_2_bounds_and_flags(
        plan,
        layout.split_depth,
        prefix_offset,
        layout.tile_len,
        incumbent_valid,
        i128::from(incumbent_score),
    );
    assert_eq!(o_f, ref_f);
    assert_eq!(c_f, ref_f);
    let exp_b: Vec<i64> = ref_b
        .into_iter()
        .map(|b| b.expect("active") as i64)
        .collect();
    if layout.bounds_output_name.is_some() {
        assert_eq!(o_b, exp_b);
        assert_eq!(c_b, exp_b);
    }
    exp_b
}

fn bounds_cfg(
    name: &str,
    plan: MirDeviceSpaceFactorPlan,
    split_depth: usize,
    tile_len: u64,
    with_bounds_out: bool,
) -> SpaceOptPrefixBoundsConfig {
    let mut cfg = SpaceOptPrefixBoundsConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new(name, 4096),
        split_depth,
        tile_len,
        4096,
    );
    if with_bounds_out {
        cfg.bounds_output_name = Some("prefix_bounds".to_owned());
    }
    cfg
}

#[test]
fn space_opt_6_4_extended_dials_a9_lower_bound_248_eliminates_and_equality_retains() {
    let plan = extended_dials_plan(MirDeviceIntWidth::I64);
    let cfg = bounds_cfg("dials_bounds", plan.clone(), 1, 4, true);

    let clif_target = Target::cranelift();
    let (program, layout) = build_prefix_bounds_program(&cfg, &clif_target).expect("builds");
    assert_eq!(layout.total_prefixes, 4);
    assert_eq!(layout.suffix_size, 6);
    assert_eq!(layout.row_extrema_cells, 3);
    assert_eq!(program.stages.len(), 3);

    let exp = assert_matches_reference(&plan, &program, &layout, &clif_target, 0, 1, 1);
    assert_eq!(exp, vec![1, -11, -8, 248]);
    assert_matches_reference(&plan, &program, &layout, &clif_target, 0, 1, 248);
}

fn rank3_max_plan() -> MirDeviceSpaceFactorPlan {
    let cb = 8u64;
    scalar_plan(
        MirDeviceSpaceExtremumOp::Max,
        MirDeviceIntWidth::I64,
        vec![5, 3, 4],
        vec![
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 5,
            },
            MirDeviceAxisDomain::ExplicitValues(vec![-2, 0, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![1, -1, 2, 4]),
        ],
        10,
        vec![
            unary_factor(
                0,
                5,
                1,
                cb,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: -1 },
                    MirDeviceFactorTerm::AxisLinear { axis: 0, coeff: 3 },
                ],
                -16,
                12,
            ),
            unary_factor(
                1,
                3,
                6,
                cb,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: 2 }],
                -4,
                6,
            ),
            unary_factor(
                2,
                4,
                9,
                cb,
                vec![MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: -1 }],
                -16,
                0,
            ),
        ],
        vec![
            pair_factor(0, 1, 5, 3, 13, cb, -2, -24, 16),
            pair_factor(0, 2, 5, 4, 28, cb, 5, -20, 80),
            pair_factor(1, 2, 3, 4, 48, cb, -3, -36, 24),
        ],
        (-200, 200),
        (-300, 300),
        60,
    )
}

fn rank4_inconsistent_plan() -> MirDeviceSpaceFactorPlan {
    let cb = 8u64;
    scalar_plan(
        MirDeviceSpaceExtremumOp::Min,
        MirDeviceIntWidth::I64,
        vec![3, 2, 3, 2],
        vec![
            MirDeviceAxisDomain::Range {
                start: 1,
                step: 1,
                len: 3,
            },
            MirDeviceAxisDomain::ExplicitValues(vec![-1, 2]),
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 2,
                len: 3,
            },
            MirDeviceAxisDomain::ExplicitValues(vec![-3, 1]),
        ],
        5,
        vec![
            unary_factor(
                1,
                2,
                1,
                cb,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -2 }],
                -4,
                2,
            ),
            unary_factor(
                3,
                2,
                3,
                cb,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 3, coeff: 3 }],
                -9,
                3,
            ),
        ],
        vec![
            pair_factor(0, 1, 3, 2, 5, cb, -4, -24, 12),
            pair_factor(1, 2, 2, 3, 11, cb, -5, -40, 20),
            pair_factor(2, 3, 3, 2, 17, cb, -3, -12, 36),
        ],
        (-100, 100),
        (-120, 120),
        23,
    )
}

#[test]
fn space_opt_6_4_max_direction_negative_coeffs_uneven_extents_and_nonzero_offset_tail() {
    let clif_target = Target::cranelift();

    // 1. Rank-3 [5, 3, 4], Max direction, nonzero prefix_offset = 3, tile_len = 4, workgroup_x = 8
    let max_plan = rank3_max_plan();
    let mut max_cfg = bounds_cfg("rank3_max", max_plan.clone(), 1, 4, true);
    max_cfg.workgroup_x_override = Some(8);
    let (max_prog, max_layout) = build_prefix_bounds_program(&max_cfg, &clif_target).expect("max");
    assert_eq!(max_layout.total_prefixes, 5);
    assert_eq!(max_layout.prefix_bounds_workgroup_x, 8);
    assert_eq!(max_layout.prefix_bounds_grid_x, 1);

    let (ref_bounds_all, _) = host_phase_4_2_bounds_and_flags(&max_plan, 1, 0, 5, 0, 0);
    let b3 = ref_bounds_all[3].expect("prefix 3") as i64;
    let b4 = ref_bounds_all[4].expect("prefix 4") as i64;
    let threshold = b3.max(b4);
    assert!(b3.min(b4) < threshold);

    let (o_flags, o_bounds, c_flags, c_bounds) =
        run_both_oracle_and_clif(&max_prog, &max_layout, &clif_target, 3, 1, threshold, 8);
    let (ref_tile_bounds, ref_tile_flags) =
        host_phase_4_2_bounds_and_flags(&max_plan, 1, 3, 4, 1, i128::from(threshold));

    for slot in 0..4 {
        assert_eq!(o_flags[slot], ref_tile_flags[slot]);
        assert_eq!(c_flags[slot], ref_tile_flags[slot]);
        if let Some(exp_b) = ref_tile_bounds[slot] {
            assert_eq!(o_bounds[slot], exp_b as i64);
            assert_eq!(c_bounds[slot], exp_b as i64);
        } else {
            assert_eq!(o_flags[slot], 0);
            assert_eq!(c_flags[slot], 0);
            assert_eq!(o_bounds[slot], -777_777_777);
            assert_eq!(c_bounds[slot], -777_777_777);
        }
    }
    assert!(c_flags[4..8].iter().all(|&f| f == 0xCAFE_BABE));
    assert!(c_bounds[4..8].iter().all(|&b| b == -777_777_777));

    // 2. Rank-4 [3, 2, 3, 2], split_depth = 2, Min direction, nonzero prefix_offset = 2, tile_len = 4
    let r4_plan = rank4_inconsistent_plan();
    let r4_cfg = bounds_cfg("rank4_min", r4_plan.clone(), 2, 4, true);
    let (r4_prog, r4_layout) = build_prefix_bounds_program(&r4_cfg, &clif_target).expect("rank4");
    assert_eq!(r4_layout.total_prefixes, 6);
    assert_eq!(r4_layout.suffix_size, 6);
    assert_matches_reference(&r4_plan, &r4_prog, &r4_layout, &clif_target, 2, 1, -10);
}

fn i32_bounds_plan(
    op: MirDeviceSpaceExtremumOp,
    cell_width: MirDeviceIntWidth,
    acc_width: MirDeviceIntWidth,
    device_max_bits: u16,
    with_free_free_pair: bool,
) -> MirDeviceSpaceFactorPlan {
    let cb = cell_width.bytes();
    let mut pairs = vec![pair_factor(0, 1, 2, 3, 8, cb, -2, -16, 8)];
    let mut logical_cells = 14u64;
    if with_free_free_pair {
        pairs.push(pair_factor(1, 2, 3, 2, 14, cb, -1, -6, 3));
        logical_cells = 20;
    }
    let mut plan = scalar_plan(
        op,
        cell_width,
        vec![2, 3, 2],
        vec![
            MirDeviceAxisDomain::ExplicitValues(vec![1, 4]),
            MirDeviceAxisDomain::ExplicitValues(vec![-1, 0, 2]),
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 3,
                len: 2,
            },
        ],
        7,
        vec![
            unary_factor(
                0,
                2,
                1,
                cb,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 0, coeff: 2 }],
                2,
                8,
            ),
            unary_factor(
                1,
                3,
                3,
                cb,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 1 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -3 },
                ],
                -6,
                7,
            ),
            unary_factor(
                2,
                2,
                6,
                cb,
                vec![MirDeviceFactorTerm::AxisLinear { axis: 2, coeff: -1 }],
                -3,
                0,
            ),
        ],
        pairs,
        (-40, 40),
        (-60, 60),
        logical_cells,
    );
    plan.accumulator_width = acc_width;
    plan.device_max_bits = device_max_bits;
    plan
}

#[test]
fn space_opt_6_4_unavailable_seed_keeps_live_and_handles_u64_max_offset() {
    let clif_target = Target::cranelift();
    let cfg = bounds_cfg(
        "unseeded",
        extended_dials_plan(MirDeviceIntWidth::I64),
        1,
        4,
        false,
    );
    let (program, layout) = build_prefix_bounds_program(&cfg, &clif_target).expect("unseeded");

    let (o_flags, _, c_flags, _) =
        run_both_oracle_and_clif(&program, &layout, &clif_target, 2, 0, -999_999, 4);
    assert_eq!(o_flags, vec![1, 1, 0, 0]);
    assert_eq!(c_flags, vec![1, 1, 0, 0]);

    for offset in [4u64, u64::MAX] {
        let (o_tail, _, c_tail, _) =
            run_both_oracle_and_clif(&program, &layout, &clif_target, offset, 0, 0, 4);
        assert_eq!(o_tail, vec![0, 0, 0, 0]);
        assert_eq!(c_tail, vec![0, 0, 0, 0]);
    }
}

#[test]
fn space_opt_6_4_i32_cells_widening_zero_free_pairs_argmin_and_wgsl() {
    let clif_target = Target::cranelift();
    let wgsl_target = Target::wgsl();

    let i32_plan = i32_bounds_plan(
        MirDeviceSpaceExtremumOp::Min,
        MirDeviceIntWidth::I32,
        MirDeviceIntWidth::I32,
        32,
        true,
    );
    let i32_cfg = bounds_cfg("i32_bounds", i32_plan.clone(), 1, 2, true);
    let (i32_prog, i32_layout) = build_prefix_bounds_program(&i32_cfg, &clif_target).expect("i32");
    assert_eq!(i32_layout.cell_scalar, ScalarType::I32);
    assert_eq!(i32_layout.acc_scalar, ScalarType::I32);
    let (wgsl_prog, wgsl_layout) =
        build_prefix_bounds_program(&i32_cfg, &wgsl_target).expect("wgsl i32");
    assert_eq!(wgsl_layout.index_scalar, ScalarType::U32);
    assert_eq!(wgsl_prog.stages.len(), 3);
    assert_matches_reference(&i32_plan, &i32_prog, &i32_layout, &clif_target, 0, 1, 0);

    let widen_plan = i32_bounds_plan(
        MirDeviceSpaceExtremumOp::Min,
        MirDeviceIntWidth::I32,
        MirDeviceIntWidth::I64,
        64,
        true,
    );
    let widen_cfg = bounds_cfg("widen_bounds", widen_plan.clone(), 1, 2, true);
    let (widen_prog, widen_layout) =
        build_prefix_bounds_program(&widen_cfg, &clif_target).expect("widen");
    assert_eq!(widen_layout.cell_scalar, ScalarType::I32);
    assert_eq!(widen_layout.acc_scalar, ScalarType::I64);
    assert_matches_reference(
        &widen_plan,
        &widen_prog,
        &widen_layout,
        &clif_target,
        0,
        1,
        0,
    );

    let no_ff_plan = i32_bounds_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        MirDeviceIntWidth::I64,
        MirDeviceIntWidth::I64,
        64,
        false,
    );
    let no_ff_cfg = bounds_cfg("no_free_free", no_ff_plan.clone(), 1, 2, true);
    let (no_ff_prog, no_ff_layout) =
        build_prefix_bounds_program(&no_ff_cfg, &clif_target).expect("zero free-free");
    assert_eq!(no_ff_layout.row_extrema_cells, 0);
    assert_eq!(no_ff_layout.row_extrema_grid_x, None);
    assert_eq!(no_ff_prog.stages.len(), 2);
    assert_matches_reference(
        &no_ff_plan,
        &no_ff_prog,
        &no_ff_layout,
        &clif_target,
        0,
        1,
        10,
    );
}
