//! Independent host exhaustive oracle and bounded-tile bound simulator for
//! route reconciliation (`#3108`).

use super::harness::SpaceOptReconcileError;
use crate::device::space_opt_dispatch::SpaceOptInvokeInputs;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowWeight,
};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceFactorCaptureKind, MirDeviceFactorTerm, MirDeviceIntWidth,
    MirDeviceRowAxisIndexMode, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan,
    MirFactorCaptureId,
};

pub(super) struct DirectOracleOutcome {
    pub winner_valid: bool,
    pub winner_score: Option<i64>,
    pub winner_ordinal: Option<u64>,
    pub scored_positions: Vec<u64>,
}

pub(super) fn wrap_acc(val: i64, width: MirDeviceIntWidth) -> i64 {
    match width {
        MirDeviceIntWidth::I32 => i64::from(val as i32),
        MirDeviceIntWidth::I64 => val,
    }
}

pub(super) fn acc_add(a: i64, b: i64, width: MirDeviceIntWidth) -> i64 {
    wrap_acc(a.wrapping_add(b), width)
}

pub(super) fn acc_mul(a: i64, b: i64, width: MirDeviceIntWidth) -> i64 {
    wrap_acc(a.wrapping_mul(b), width)
}

pub(super) fn is_better(
    op: MirDeviceSpaceExtremumOp,
    score: i64,
    ord: u64,
    bs: i64,
    bo: u64,
) -> bool {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => {
            score < bs || (score == bs && ord < bo)
        }
        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => {
            score > bs || (score == bs && ord < bo)
        }
    }
}

pub(super) fn bound_keeps(op: MirDeviceSpaceExtremumOp, bound: i64, incumbent: i64) -> bool {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => bound <= incumbent,
        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => bound >= incumbent,
    }
}

pub(super) fn extremum_better(op: MirDeviceSpaceExtremumOp, cand: i64, best: i64) -> bool {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => cand < best,
        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => cand > best,
    }
}

pub(super) fn axis_values(plan: &MirDeviceSpaceFactorPlan, axis: usize) -> Vec<i64> {
    match &plan.axis_domains[axis] {
        MirDeviceAxisDomain::ExplicitValues(v) => v.clone(),
        MirDeviceAxisDomain::Range { start, step, len } => {
            (0..*len).map(|i| start + (i as i64) * step).collect()
        }
    }
}

fn decode_scalar_capture(
    plan: &MirDeviceSpaceFactorPlan,
    capture_names: &[String],
    inputs: &SpaceOptInvokeInputs<'_>,
    id: MirFactorCaptureId,
) -> Result<i64, SpaceOptReconcileError> {
    let idx = id.0 as usize;
    let cap = plan.captures.get(idx).ok_or_else(|| {
        SpaceOptReconcileError::InvalidSpec("missing capture metadata".to_owned())
    })?;
    let name = capture_names
        .get(idx)
        .ok_or_else(|| SpaceOptReconcileError::InvalidSpec("missing capture name".to_owned()))?;
    let MirDeviceFactorCaptureKind::Scalar { width } = cap.kind else {
        return Err(SpaceOptReconcileError::InvalidSpec(
            "expected scalar capture".to_owned(),
        ));
    };
    let raw = inputs.scalars.get(name).ok_or_else(|| {
        SpaceOptReconcileError::InvalidSpec(format!("missing scalar capture `{name}`"))
    })?;
    Ok(match width {
        MirDeviceIntWidth::I32 => i64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        MirDeviceIntWidth::I64 => i64::from_le_bytes(*raw),
    })
}

pub(super) fn decode_tensor_capture(
    plan: &MirDeviceSpaceFactorPlan,
    capture_names: &[String],
    inputs: &SpaceOptInvokeInputs<'_>,
    id: MirFactorCaptureId,
    r: u64,
    row_dim: u8,
    axis_spec: Option<(u8, u64, i64, MirDeviceRowAxisIndexMode)>,
) -> Result<i64, SpaceOptReconcileError> {
    let idx = id.0 as usize;
    let cap = plan.captures.get(idx).ok_or_else(|| {
        SpaceOptReconcileError::InvalidSpec("missing capture metadata".to_owned())
    })?;
    let name = capture_names
        .get(idx)
        .ok_or_else(|| SpaceOptReconcileError::InvalidSpec("missing capture name".to_owned()))?;
    let MirDeviceFactorCaptureKind::ReadOnlyTensor {
        elem_width, shape, ..
    } = &cap.kind
    else {
        return Err(SpaceOptReconcileError::InvalidSpec(
            "expected tensor capture".to_owned(),
        ));
    };
    let bytes = inputs.buffers.get(name).ok_or_else(|| {
        SpaceOptReconcileError::InvalidSpec(format!("missing tensor capture `{name}`"))
    })?;
    let flat_idx = match axis_spec {
        None => r,
        Some((_, pos, x_val, mode)) => {
            let axis_idx = match mode {
                MirDeviceRowAxisIndexMode::CoordinatePosition => pos,
                MirDeviceRowAxisIndexMode::AxisValue => u64::try_from(x_val).map_err(|_| {
                    SpaceOptReconcileError::InvalidSpec("negative AxisValue index".to_owned())
                })?,
            };
            let (i0, i1) = if row_dim == 0 {
                (r, axis_idx)
            } else {
                (axis_idx, r)
            };
            i0 * shape[1] + i1
        }
    };
    let elem_bytes = elem_width.bytes() as usize;
    let start = usize::try_from(flat_idx)
        .ok()
        .and_then(|i| i.checked_mul(elem_bytes))
        .ok_or_else(|| SpaceOptReconcileError::InvalidSpec("tensor index overflow".to_owned()))?;
    let slice = bytes.get(start..start + elem_bytes).ok_or_else(|| {
        SpaceOptReconcileError::InvalidSpec(format!("tensor `{name}` read out of bounds"))
    })?;
    Ok(match elem_width {
        MirDeviceIntWidth::I32 => {
            i64::from(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        }
        MirDeviceIntWidth::I64 => i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]),
    })
}

pub(super) fn eval_mir_terms_host(
    plan: &MirDeviceSpaceFactorPlan,
    capture_names: &[String],
    inputs: &SpaceOptInvokeInputs<'_>,
    terms: &[MirDeviceFactorTerm],
    axes: &[(u32, u64, i64)],
    width: MirDeviceIntWidth,
) -> Result<i64, SpaceOptReconcileError> {
    let find_axis = |axis: u32| -> Option<(u64, i64)> {
        axes.iter()
            .find(|(a, _, _)| *a == axis)
            .map(|(_, p, x)| (*p, *x))
    };
    let mut acc = 0i64;
    for &term in terms {
        let contrib = match term {
            MirDeviceFactorTerm::Constant { value } => wrap_acc(value, width),
            MirDeviceFactorTerm::AxisLinear { axis, coeff } => {
                if let Some((_, x)) = find_axis(axis) {
                    acc_mul(x, coeff, width)
                } else {
                    0
                }
            }
            MirDeviceFactorTerm::AxisSquare { axis, coeff } => {
                if let Some((_, x)) = find_axis(axis) {
                    let sq = acc_mul(x, x, width);
                    acc_mul(sq, coeff, width)
                } else {
                    0
                }
            }
            MirDeviceFactorTerm::AxisPairProduct {
                left_axis,
                right_axis,
                coeff,
            } => {
                if let (Some((_, xl)), Some((_, xr))) =
                    (find_axis(left_axis), find_axis(right_axis))
                {
                    let prod = acc_mul(xl, xr, width);
                    acc_mul(prod, coeff, width)
                } else {
                    0
                }
            }
            MirDeviceFactorTerm::ScalarCapture { capture, coeff } => {
                let cap = decode_scalar_capture(plan, capture_names, inputs, capture)?;
                acc_mul(cap, coeff, width)
            }
            MirDeviceFactorTerm::AxisByScalarCapture {
                axis,
                capture,
                coeff,
            } => {
                if let Some((_, x)) = find_axis(axis) {
                    let cap = decode_scalar_capture(plan, capture_names, inputs, capture)?;
                    let prod = acc_mul(x, cap, width);
                    acc_mul(prod, coeff, width)
                } else {
                    0
                }
            }
            MirDeviceFactorTerm::RowSumTerm {
                row_extent,
                row_tensor_capture,
                row_dim,
                axis_dim,
                coeff,
            } => {
                let mut sum = 0i64;
                if coeff != 0 {
                    let axis_spec = axis_dim.and_then(|(dim, axis, mode)| {
                        find_axis(axis).map(|(p, x)| (dim, p, x, mode))
                    });
                    for r in 0..row_extent {
                        let loaded = decode_tensor_capture(
                            plan,
                            capture_names,
                            inputs,
                            row_tensor_capture,
                            r,
                            row_dim,
                            axis_spec,
                        )?;
                        sum = acc_add(sum, acc_mul(loaded, coeff, width), width);
                    }
                }
                sum
            }
        };
        acc = acc_add(acc, contrib, width);
    }
    Ok(acc)
}

pub(super) fn decode_coords_row_major(extents: &[u64], mut ord: u64) -> Vec<u64> {
    let mut coords = vec![0u64; extents.len()];
    for i in (0..extents.len()).rev() {
        let ext = extents[i];
        coords[i] = ord % ext;
        ord /= ext;
    }
    coords
}

pub(super) fn evaluate_point_direct(
    source: &SpaceOptPrepSource,
    inputs: &SpaceOptInvokeInputs<'_>,
    coords: &[u64],
) -> Result<i64, SpaceOptReconcileError> {
    let plan = source.plan();
    let width = plan.accumulator_width;
    let domain_vals: Vec<Vec<i64>> = (0..plan.ordered_extents.len())
        .map(|a| axis_values(plan, a))
        .collect();
    let axis_ctx: Vec<(u32, u64, i64)> = coords
        .iter()
        .enumerate()
        .map(|(a, &pos)| (a as u32, pos, domain_vals[a][pos as usize]))
        .collect();

    match source {
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names,
        } => {
            let mut total = eval_mir_terms_host(
                plan,
                capture_names,
                inputs,
                &plan.constant.terms,
                &[],
                width,
            )?;
            for u in &plan.unary {
                let a = u.axis as usize;
                let single = [axis_ctx[a]];
                let val =
                    eval_mir_terms_host(plan, capture_names, inputs, &u.terms, &single, width)?;
                total = acc_add(total, val, width);
            }
            for p in &plan.pairs {
                let l = p.left_axis as usize;
                let r = p.right_axis as usize;
                let pair = [axis_ctx[l], axis_ctx[r]];
                let val = eval_mir_terms_host(plan, capture_names, inputs, &p.terms, &pair, width)?;
                total = acc_add(total, val, width);
            }
            Ok(total)
        }
        SpaceOptPrepSource::RowResiduals {
            plan,
            capture_names,
            row_extent,
            scalar_constant,
            residuals,
        } => {
            let mut total = wrap_acc(*scalar_constant, width);
            for res in residuals {
                for r in 0..*row_extent {
                    let mut lin = 0i64;
                    for &atom in &res.constant_atoms {
                        let v = match atom {
                            SpaceOptRowConstAtom::Constant(c) => wrap_acc(c, width),
                            SpaceOptRowConstAtom::RowTensorRead {
                                capture,
                                row_dim,
                                coeff,
                            } => {
                                let loaded = decode_tensor_capture(
                                    plan,
                                    capture_names,
                                    inputs,
                                    capture,
                                    r,
                                    row_dim,
                                    None,
                                )?;
                                acc_mul(loaded, coeff, width)
                            }
                        };
                        lin = acc_add(lin, v, width);
                    }
                    for (&axis, atoms) in &res.axis_atoms {
                        let (_, pos, x_val) = axis_ctx[axis as usize];
                        for &atom in atoms {
                            let v = match atom {
                                SpaceOptRowAtom::AxisValue { coeff } => {
                                    acc_mul(x_val, coeff, width)
                                }
                                SpaceOptRowAtom::AxisTensorRead {
                                    capture,
                                    row_dim,
                                    axis_dim,
                                    mode,
                                    coeff,
                                } => {
                                    let loaded = decode_tensor_capture(
                                        plan,
                                        capture_names,
                                        inputs,
                                        capture,
                                        r,
                                        row_dim,
                                        Some((axis_dim, pos, x_val, mode)),
                                    )?;
                                    acc_mul(loaded, coeff, width)
                                }
                            };
                            lin = acc_add(lin, v, width);
                        }
                    }
                    let sq = acc_mul(lin, lin, width);
                    let weighted = match res.weight {
                        None | Some(SpaceOptRowWeight::Constant(1)) => sq,
                        Some(SpaceOptRowWeight::Constant(w)) => acc_mul(sq, w, width),
                        Some(SpaceOptRowWeight::RowTensorRead { capture, row_dim }) => {
                            let w = decode_tensor_capture(
                                plan,
                                capture_names,
                                inputs,
                                capture,
                                r,
                                row_dim,
                                None,
                            )?;
                            acc_mul(sq, w, width)
                        }
                    };
                    total = acc_add(total, weighted, width);
                }
            }
            Ok(total)
        }
    }
}

pub(super) fn run_direct_host_oracle(
    source: &SpaceOptPrepSource,
    inputs: &SpaceOptInvokeInputs<'_>,
    domain_capacity: u64,
    fallback: Option<i64>,
    mut is_legal: Option<&mut dyn FnMut(u64) -> bool>,
    collect_positions: bool,
) -> Result<DirectOracleOutcome, SpaceOptReconcileError> {
    let plan = source.plan();
    let mut best: Option<(i64, u64)> = None;
    let mut scored_positions = if collect_positions {
        Vec::with_capacity(domain_capacity as usize)
    } else {
        Vec::new()
    };

    for ord in 0..domain_capacity {
        let legal = match is_legal.as_deref_mut() {
            Some(f) => f(ord),
            None => true,
        };
        if !legal {
            continue;
        }
        if collect_positions {
            scored_positions.push(ord);
        }
        let coords = decode_coords_row_major(&plan.ordered_extents, ord);
        let score = evaluate_point_direct(source, inputs, &coords)?;
        let replace = match best {
            None => true,
            Some((bs, bo)) => is_better(plan.op, score, ord, bs, bo),
        };
        if replace {
            best = Some((score, ord));
        }
    }

    let winner_valid = best.is_some();
    let winner_score = match best {
        Some((s, _)) => Some(s),
        None if matches!(
            plan.op,
            MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max
        ) =>
        {
            fallback
        }
        None => None,
    };

    Ok(DirectOracleOutcome {
        winner_valid,
        winner_score,
        winner_ordinal: best.map(|(_, o)| o),
        scored_positions,
    })
}
