//! Strict fail-closed pre-emission validation for device space factor preparation.

use super::{
    SpaceOptCaptureBinding, SpaceOptPrepConfig, SpaceOptPrepError, SpaceOptPrepPairSlice,
    SpaceOptPrepUnarySlice, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowResidual,
    SpaceOptRowWeight,
};
use radix_kir::capability::Feature;
use radix_kir::{Target, TargetKind};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm,
    MirDeviceIntRange, MirDeviceIntWidth, MirDeviceRowAxisIndexMode, MirDeviceSpaceFactorPlan,
    MirFactorCaptureId,
};
use std::collections::BTreeSet;

fn check_fits_width(val: i128, width: MirDeviceIntWidth) -> Result<(), SpaceOptPrepError> {
    if width.fits_i128(val, val) {
        Ok(())
    } else {
        Err(SpaceOptPrepError::ArithmeticOverflow)
    }
}

fn check_iv_fits_width(
    iv: (i128, i128),
    width: MirDeviceIntWidth,
    detail: &'static str,
) -> Result<(), SpaceOptPrepError> {
    if width.fits_i128(iv.0, iv.1) {
        Ok(())
    } else {
        Err(SpaceOptPrepError::UnsupportedWidth { detail })
    }
}

fn checked_iv_add(a: (i128, i128), b: (i128, i128)) -> Result<(i128, i128), SpaceOptPrepError> {
    let lo =
        a.0.checked_add(b.0)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
    let hi =
        a.1.checked_add(b.1)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
    Ok((lo, hi))
}

fn checked_iv_mul(a: (i128, i128), b: (i128, i128)) -> Result<(i128, i128), SpaceOptPrepError> {
    let corners = [
        a.0.checked_mul(b.0),
        a.0.checked_mul(b.1),
        a.1.checked_mul(b.0),
        a.1.checked_mul(b.1),
    ];
    let mut lo = i128::MAX;
    let mut hi = i128::MIN;
    for corner in corners {
        let v = corner.ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        lo = lo.min(v);
        hi = hi.max(v);
    }
    Ok((lo, hi))
}

fn checked_iv_square(a: (i128, i128)) -> Result<(i128, i128), SpaceOptPrepError> {
    let sq0 =
        a.0.checked_mul(a.0)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
    let sq1 =
        a.1.checked_mul(a.1)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
    let hi = sq0.max(sq1);
    let lo = if a.0 <= 0 && a.1 >= 0 {
        0
    } else {
        sq0.min(sq1)
    };
    Ok((lo, hi))
}

pub(super) fn validate_axis_domains(
    plan: &MirDeviceSpaceFactorPlan,
    acc_width: MirDeviceIntWidth,
) -> Result<Vec<(i128, i128)>, SpaceOptPrepError> {
    if plan.ordered_extents.is_empty() {
        return Err(SpaceOptPrepError::EmptyExtents);
    }
    let rank = plan.ordered_extents.len();
    for (axis, &extent) in plan.ordered_extents.iter().enumerate() {
        if extent == 0 || i64::try_from(extent).is_err() {
            return Err(SpaceOptPrepError::InvalidExtent { axis, extent });
        }
    }
    if plan.axis_domains.len() != rank {
        return Err(SpaceOptPrepError::InvalidFactorAxis(
            "axis domain count does not match ordered_extents rank",
        ));
    }

    let mut bounds = Vec::with_capacity(rank);
    for (axis, (domain, &extent)) in plan
        .axis_domains
        .iter()
        .zip(&plan.ordered_extents)
        .enumerate()
    {
        match domain {
            MirDeviceAxisDomain::Range { start, step, len } => {
                if *len != extent {
                    return Err(SpaceOptPrepError::InvalidExtent { axis, extent: *len });
                }
                if *step == 0 {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "range axis domain step cannot be zero",
                    ));
                }
                let len_minus_1 = i128::from(*len - 1);
                let step_i128 = i128::from(*step);
                let span = len_minus_1
                    .checked_mul(step_i128)
                    .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
                let start_i128 = i128::from(*start);
                let end = start_i128
                    .checked_add(span)
                    .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;

                check_fits_width(len_minus_1, acc_width)?;
                check_fits_width(step_i128, acc_width)?;
                check_fits_width(span, acc_width)?;
                check_fits_width(start_i128, MirDeviceIntWidth::I64)?;
                check_fits_width(end, MirDeviceIntWidth::I64)?;
                check_fits_width(start_i128, acc_width)?;
                check_fits_width(end, acc_width)?;
                bounds.push((start_i128.min(end), start_i128.max(end)));
            }
            MirDeviceAxisDomain::ExplicitValues(values) => {
                if u64::try_from(values.len()).ok() != Some(extent) {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "explicit axis domain length does not match ordered_extents",
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut lo = i128::MAX;
                let mut hi = i128::MIN;
                for &v in values {
                    if !seen.insert(v) {
                        return Err(SpaceOptPrepError::InvalidFactorAxis(
                            "explicit axis domain contains duplicate values",
                        ));
                    }
                    let v128 = i128::from(v);
                    check_fits_width(v128, acc_width)?;
                    lo = lo.min(v128);
                    hi = hi.max(v128);
                }
                bounds.push((lo, hi));
            }
        }
    }
    Ok(bounds)
}

pub(super) fn validate_widths_and_ranges(
    plan: &MirDeviceSpaceFactorPlan,
    target: &Target,
) -> Result<(), SpaceOptPrepError> {
    if !matches!(plan.device_max_bits, 32 | 64) {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "device_max_bits must be 32 or 64",
        });
    }
    if plan.table_cell_width > plan.accumulator_width {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "table_cell_width exceeds accumulator_width",
        });
    }
    if plan.accumulator_width.bits() > plan.device_max_bits {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "accumulator_width exceeds device_max_bits",
        });
    }
    if (plan.table_cell_width == MirDeviceIntWidth::I64
        || plan.accumulator_width == MirDeviceIntWidth::I64
        || plan.device_max_bits > 32)
        && !target.supports(Feature::Int64)
    {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "target does not support 64-bit integer arithmetic",
        });
    }

    if !plan.proven_score_range.is_valid()
        || !plan.proven_intermediate_hull.is_valid()
        || !plan.constant.proven_range.is_valid()
        || plan.unary.iter().any(|u| !u.proven_range.is_valid())
        || plan.pairs.iter().any(|p| !p.proven_range.is_valid())
    {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "inverted proven integer range (lo > hi)",
        });
    }

    if !plan.table_cell_width.fits_range(plan.constant.proven_range)
        || plan
            .unary
            .iter()
            .any(|u| !plan.table_cell_width.fits_range(u.proven_range))
        || plan
            .pairs
            .iter()
            .any(|p| !plan.table_cell_width.fits_range(p.proven_range))
    {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "factor slice proven_range exceeds table_cell_width",
        });
    }

    let hull_lo = i128::from(plan.proven_intermediate_hull.lo);
    let hull_hi = i128::from(plan.proven_intermediate_hull.hi);
    let score_lo = i128::from(plan.proven_score_range.lo);
    let score_hi = i128::from(plan.proven_score_range.hi);

    if !plan
        .accumulator_width
        .fits_range(plan.proven_intermediate_hull)
        || !plan.accumulator_width.fits_range(plan.proven_score_range)
        || score_lo < hull_lo
        || score_hi > hull_hi
    {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "score or intermediate hull exceeds accumulator_width or hull enclosure",
        });
    }

    let mut acc_lo = i128::from(plan.constant.proven_range.lo);
    let mut acc_hi = i128::from(plan.constant.proven_range.hi);
    let check_prefix = |lo: i128, hi: i128| -> Result<(), SpaceOptPrepError> {
        if !plan.accumulator_width.fits_i128(lo, hi) || lo < hull_lo || hi > hull_hi {
            return Err(SpaceOptPrepError::UnsupportedWidth {
                detail: "re-summed factor bounds exceed accumulator_width or proven_intermediate_hull",
            });
        }
        Ok(())
    };
    check_prefix(acc_lo, acc_hi)?;

    for unary in &plan.unary {
        acc_lo = acc_lo
            .checked_add(i128::from(unary.proven_range.lo))
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        acc_hi = acc_hi
            .checked_add(i128::from(unary.proven_range.hi))
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        check_prefix(acc_lo, acc_hi)?;
    }
    for pair in &plan.pairs {
        acc_lo = acc_lo
            .checked_add(i128::from(pair.proven_range.lo))
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        acc_hi = acc_hi
            .checked_add(i128::from(pair.proven_range.hi))
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        check_prefix(acc_lo, acc_hi)?;
    }
    if acc_lo < score_lo || acc_hi > score_hi {
        return Err(SpaceOptPrepError::UnsupportedWidth {
            detail: "final re-summed factor bounds exceed proven_score_range",
        });
    }

    Ok(())
}

pub(super) fn validate_captures(
    plan: &MirDeviceSpaceFactorPlan,
    capture_names: &[String],
    scratch_name: &str,
    target: &Target,
) -> Result<Vec<SpaceOptCaptureBinding>, SpaceOptPrepError> {
    if capture_names.len() != plan.captures.len() {
        return Err(SpaceOptPrepError::InvalidCapture(
            "capture_names length does not match plan.captures length",
        ));
    }
    let mut used_names = BTreeSet::new();
    let mut bindings = Vec::with_capacity(plan.captures.len());
    for (idx, (cap, name)) in plan.captures.iter().zip(capture_names).enumerate() {
        if usize::try_from(cap.id.0).ok() != Some(idx) {
            return Err(SpaceOptPrepError::InvalidCapture(
                "capture IDs must be dense 0..captures.len()",
            ));
        }
        if name.is_empty() {
            return Err(SpaceOptPrepError::InvalidCapture(
                "capture name cannot be empty",
            ));
        }
        if name == scratch_name {
            return Err(SpaceOptPrepError::InvalidCapture(
                "capture name collides with scratch_name",
            ));
        }
        if !used_names.insert(name.as_str()) {
            return Err(SpaceOptPrepError::InvalidCapture(
                "duplicate capture parameter name",
            ));
        }
        match &cap.kind {
            MirDeviceFactorCaptureKind::Scalar { width } => {
                if *width == MirDeviceIntWidth::I64 && !target.supports(Feature::Int64) {
                    return Err(SpaceOptPrepError::UnsupportedWidth {
                        detail: "64-bit scalar capture unsupported on target",
                    });
                }
                if *width > plan.accumulator_width {
                    return Err(SpaceOptPrepError::UnsupportedWidth {
                        detail: "scalar capture width exceeds accumulator_width",
                    });
                }
            }
            MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank,
                elem_width,
                shape,
            } => {
                if *rank == 0 || shape.len() != usize::from(*rank) {
                    return Err(SpaceOptPrepError::InvalidCapture(
                        "tensor capture rank must be positive and match shape.len()",
                    ));
                }
                if *elem_width == MirDeviceIntWidth::I64 && !target.supports(Feature::Int64) {
                    return Err(SpaceOptPrepError::UnsupportedWidth {
                        detail: "64-bit tensor capture unsupported on target",
                    });
                }
                if *elem_width > plan.accumulator_width {
                    return Err(SpaceOptPrepError::UnsupportedWidth {
                        detail: "tensor capture element width exceeds accumulator_width",
                    });
                }
                let total_elems = shape
                    .iter()
                    .try_fold(
                        1u64,
                        |acc, &dim| {
                            if dim == 0 { None } else { acc.checked_mul(dim) }
                        },
                    )
                    .ok_or(SpaceOptPrepError::InvalidCapture(
                        "tensor capture shape has zero extent or overflows u64",
                    ))?;
                let total_bytes = total_elems
                    .checked_mul(elem_width.bytes())
                    .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
                if total_bytes > u64::from(u32::MAX) {
                    return Err(SpaceOptPrepError::AddressLimitExceeded {
                        required_bytes: total_bytes,
                        limit_bytes: u64::from(u32::MAX),
                    });
                }
            }
        }
        bindings.push(SpaceOptCaptureBinding::from_mir_capture(name.clone(), cap));
    }
    Ok(bindings)
}

#[derive(Clone, Copy)]
pub(super) enum SliceScope {
    Constant,
    Unary(u32),
    Pair(u32, u32),
}

impl SliceScope {
    const fn allows_axis(self, axis: u32) -> bool {
        match self {
            Self::Constant => false,
            Self::Unary(u) => axis == u,
            Self::Pair(l, r) => axis == l || axis == r,
        }
    }
}

fn validate_tensor_row_access(
    plan: &MirDeviceSpaceFactorPlan,
    captures: &[SpaceOptCaptureBinding],
    axis_bounds: &[(i128, i128)],
    row_extent: u64,
    capture_id: MirFactorCaptureId,
    row_dim: u8,
    axis_dim: Option<(u8, u32, MirDeviceRowAxisIndexMode)>,
    target: &Target,
) -> Result<(), SpaceOptPrepError> {
    if row_extent == 0 || i64::try_from(row_extent).is_err() {
        return Err(SpaceOptPrepError::InvalidRowSum(
            "row_extent must be positive and fit i64",
        ));
    }
    if !target.supports(Feature::Int64) && u32::try_from(row_extent).is_err() {
        return Err(SpaceOptPrepError::InvalidRowSum(
            "row_extent exceeds 32-bit target index width",
        ));
    }
    let idx = usize::try_from(capture_id.0)
        .map_err(|_| SpaceOptPrepError::InvalidCapture("capture ID out of range"))?;
    let Some(SpaceOptCaptureBinding::ReadOnlyTensor { shape, .. }) = captures.get(idx) else {
        return Err(SpaceOptPrepError::InvalidRowSum(
            "row-sum capture must be a valid ReadOnlyTensor",
        ));
    };
    let expected_rank = 1 + usize::from(axis_dim.is_some());
    if shape.len() != expected_rank {
        return Err(SpaceOptPrepError::InvalidRowSum(
            "row-sum tensor rank does not match row/axis indexing",
        ));
    }
    let row_len =
        shape
            .get(usize::from(row_dim))
            .copied()
            .ok_or(SpaceOptPrepError::InvalidRowSum(
                "row_dim exceeds tensor rank",
            ))?;
    if row_extent > row_len {
        return Err(SpaceOptPrepError::InvalidRowSum(
            "row_extent exceeds tensor shape[row_dim]",
        ));
    }
    if let Some((dim, axis, mode)) = axis_dim {
        if dim == row_dim {
            return Err(SpaceOptPrepError::InvalidRowSum(
                "axis_dim collides with row_dim",
            ));
        }
        let axis_len =
            shape
                .get(usize::from(dim))
                .copied()
                .ok_or(SpaceOptPrepError::InvalidRowSum(
                    "axis_dim exceeds tensor rank",
                ))?;
        let axis_idx = usize::try_from(axis)
            .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("axis index overflow"))?;
        let extent = plan.ordered_extents.get(axis_idx).copied().ok_or(
            SpaceOptPrepError::InvalidFactorAxis("row-sum axis index out of range"),
        )?;
        match mode {
            MirDeviceRowAxisIndexMode::CoordinatePosition => {
                if extent > axis_len {
                    return Err(SpaceOptPrepError::InvalidRowSum(
                        "axis extent exceeds tensor shape[axis_dim]",
                    ));
                }
            }
            MirDeviceRowAxisIndexMode::AxisValue => {
                let (lo, hi) = axis_bounds[axis_idx];
                if lo < 0 || u64::try_from(hi).ok().is_none_or(|v| v >= axis_len) {
                    return Err(SpaceOptPrepError::InvalidRowSum(
                        "axis value range exceeds tensor shape[axis_dim]",
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn validate_mir_terms(
    plan: &MirDeviceSpaceFactorPlan,
    captures: &[SpaceOptCaptureBinding],
    axis_bounds: &[(i128, i128)],
    terms: &[MirDeviceFactorTerm],
    proven_range: MirDeviceIntRange,
    scope: SliceScope,
    target: &Target,
) -> Result<(), SpaceOptPrepError> {
    let mut scalar_only = true;
    let mut poly_iv = (0i128, 0i128);
    let acc_w = plan.accumulator_width;

    for &term in terms {
        match term {
            MirDeviceFactorTerm::Constant { value } => {
                let iv = (i128::from(value), i128::from(value));
                check_iv_fits_width(iv, acc_w, "constant term exceeds accumulator_width")?;
                poly_iv = checked_iv_add(poly_iv, iv)?;
                check_iv_fits_width(
                    poly_iv,
                    acc_w,
                    "running polynomial sum exceeds accumulator_width",
                )?;
            }
            MirDeviceFactorTerm::AxisLinear { axis, coeff } => {
                if !scope.allows_axis(axis) {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "unary axis term references axis outside slice scope",
                    ));
                }
                check_fits_width(i128::from(coeff), acc_w)?;
                let axis_idx = usize::try_from(axis)
                    .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("axis index overflow"))?;
                let x_iv = axis_bounds[axis_idx];
                check_iv_fits_width(x_iv, acc_w, "axis value exceeds accumulator_width")?;
                let term_iv = checked_iv_mul(x_iv, (i128::from(coeff), i128::from(coeff)))?;
                check_iv_fits_width(term_iv, acc_w, "linear term exceeds accumulator_width")?;
                poly_iv = checked_iv_add(poly_iv, term_iv)?;
                check_iv_fits_width(
                    poly_iv,
                    acc_w,
                    "running polynomial sum exceeds accumulator_width",
                )?;
            }
            MirDeviceFactorTerm::AxisSquare { axis, coeff } => {
                if !scope.allows_axis(axis) {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "unary axis term references axis outside slice scope",
                    ));
                }
                check_fits_width(i128::from(coeff), acc_w)?;
                let axis_idx = usize::try_from(axis)
                    .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("axis index overflow"))?;
                let x_iv = axis_bounds[axis_idx];
                check_iv_fits_width(x_iv, acc_w, "axis value exceeds accumulator_width")?;
                let sq_iv = checked_iv_square(x_iv)?;
                check_iv_fits_width(sq_iv, acc_w, "axis square exceeds accumulator_width")?;
                let term_iv = checked_iv_mul(sq_iv, (i128::from(coeff), i128::from(coeff)))?;
                check_iv_fits_width(term_iv, acc_w, "square term exceeds accumulator_width")?;
                poly_iv = checked_iv_add(poly_iv, term_iv)?;
                check_iv_fits_width(
                    poly_iv,
                    acc_w,
                    "running polynomial sum exceeds accumulator_width",
                )?;
            }
            MirDeviceFactorTerm::AxisPairProduct {
                left_axis,
                right_axis,
                coeff,
            } => {
                if !matches!(scope, SliceScope::Pair(l, r) if l == left_axis && r == right_axis) {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "pair product term mismatches pair slice axes",
                    ));
                }
                check_fits_width(i128::from(coeff), acc_w)?;
                let l_idx = usize::try_from(left_axis)
                    .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("left axis overflow"))?;
                let r_idx = usize::try_from(right_axis)
                    .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("right axis overflow"))?;
                let lx = axis_bounds[l_idx];
                let rx = axis_bounds[r_idx];
                check_iv_fits_width(lx, acc_w, "left axis value exceeds accumulator_width")?;
                check_iv_fits_width(rx, acc_w, "right axis value exceeds accumulator_width")?;
                let prod_iv = checked_iv_mul(lx, rx)?;
                check_iv_fits_width(prod_iv, acc_w, "pair product exceeds accumulator_width")?;
                let term_iv = checked_iv_mul(prod_iv, (i128::from(coeff), i128::from(coeff)))?;
                check_iv_fits_width(term_iv, acc_w, "pair term exceeds accumulator_width")?;
                poly_iv = checked_iv_add(poly_iv, term_iv)?;
                check_iv_fits_width(
                    poly_iv,
                    acc_w,
                    "running polynomial sum exceeds accumulator_width",
                )?;
            }
            MirDeviceFactorTerm::ScalarCapture { capture, coeff } => {
                scalar_only = false;
                let idx = usize::try_from(capture.0)
                    .map_err(|_| SpaceOptPrepError::InvalidCapture("capture ID out of range"))?;
                if !matches!(
                    captures.get(idx),
                    Some(SpaceOptCaptureBinding::Scalar { .. })
                ) {
                    return Err(SpaceOptPrepError::InvalidCapture(
                        "ScalarCapture must reference a Scalar capture",
                    ));
                }
                check_fits_width(i128::from(coeff), acc_w)?;
            }
            MirDeviceFactorTerm::AxisByScalarCapture {
                axis,
                capture,
                coeff,
            } => {
                scalar_only = false;
                if !scope.allows_axis(axis) {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "AxisByScalarCapture references axis outside slice scope",
                    ));
                }
                let idx = usize::try_from(capture.0)
                    .map_err(|_| SpaceOptPrepError::InvalidCapture("capture ID out of range"))?;
                if !matches!(
                    captures.get(idx),
                    Some(SpaceOptCaptureBinding::Scalar { .. })
                ) {
                    return Err(SpaceOptPrepError::InvalidCapture(
                        "AxisByScalarCapture must reference a Scalar capture",
                    ));
                }
                check_fits_width(i128::from(coeff), acc_w)?;
            }
            MirDeviceFactorTerm::RowSumTerm {
                row_extent,
                row_tensor_capture,
                row_dim,
                axis_dim,
                coeff,
            } => {
                scalar_only = false;
                if let Some((_, axis, _)) = axis_dim
                    && !scope.allows_axis(axis)
                {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "RowSumTerm axis references axis outside slice scope",
                    ));
                }
                check_fits_width(i128::from(coeff), acc_w)?;
                validate_tensor_row_access(
                    plan,
                    captures,
                    axis_bounds,
                    row_extent,
                    row_tensor_capture,
                    row_dim,
                    axis_dim,
                    target,
                )?;
            }
        }
    }

    if scalar_only {
        check_iv_fits_width(
            poly_iv,
            plan.table_cell_width,
            "scalar-only polynomial exceeds table_cell_width",
        )?;
        if poly_iv.0 < i128::from(proven_range.lo) || poly_iv.1 > i128::from(proven_range.hi) {
            return Err(SpaceOptPrepError::UnsupportedWidth {
                detail: "scalar-only polynomial range exceeds factor proven_range",
            });
        }
    }
    Ok(())
}

pub(super) fn validate_row_residuals(
    plan: &MirDeviceSpaceFactorPlan,
    captures: &[SpaceOptCaptureBinding],
    axis_bounds: &[(i128, i128)],
    row_extent: u64,
    scalar_constant: i64,
    residuals: &[SpaceOptRowResidual],
    target: &Target,
) -> Result<(), SpaceOptPrepError> {
    if row_extent == 0 || i64::try_from(row_extent).is_err() {
        return Err(SpaceOptPrepError::InvalidRowSum(
            "row_extent must be positive and fit i64",
        ));
    }
    if !target.supports(Feature::Int64) && u32::try_from(row_extent).is_err() {
        return Err(SpaceOptPrepError::InvalidRowSum(
            "row_extent exceeds 32-bit target index width",
        ));
    }
    check_fits_width(i128::from(scalar_constant), plan.accumulator_width)?;

    let unary_axes: BTreeSet<u32> = plan.unary.iter().map(|u| u.axis).collect();
    let pair_axes: BTreeSet<(u32, u32)> = plan
        .pairs
        .iter()
        .map(|p| (p.left_axis, p.right_axis))
        .collect();

    for res in residuals {
        if let Some(weight) = res.weight {
            match weight {
                SpaceOptRowWeight::Constant(w) => {
                    check_fits_width(i128::from(w), plan.accumulator_width)?;
                }
                SpaceOptRowWeight::RowTensorRead { capture, row_dim } => {
                    validate_tensor_row_access(
                        plan,
                        captures,
                        axis_bounds,
                        row_extent,
                        capture,
                        row_dim,
                        None,
                        target,
                    )?;
                }
            }
        }
        for atom in &res.constant_atoms {
            match *atom {
                SpaceOptRowConstAtom::Constant(v) => {
                    check_fits_width(i128::from(v), plan.accumulator_width)?;
                }
                SpaceOptRowConstAtom::RowTensorRead {
                    capture,
                    row_dim,
                    coeff,
                } => {
                    check_fits_width(i128::from(coeff), plan.accumulator_width)?;
                    validate_tensor_row_access(
                        plan,
                        captures,
                        axis_bounds,
                        row_extent,
                        capture,
                        row_dim,
                        None,
                        target,
                    )?;
                }
            }
        }
        let res_axes: Vec<u32> = res.axis_atoms.keys().copied().collect();
        for &axis in &res_axes {
            let axis_idx = usize::try_from(axis)
                .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("axis index overflow"))?;
            if axis_idx >= plan.ordered_extents.len() {
                return Err(SpaceOptPrepError::InvalidFactorAxis(
                    "residual axis out of range",
                ));
            }
            if !unary_axes.contains(&axis) {
                return Err(SpaceOptPrepError::InvalidFactorAxis(
                    "residual axis missing corresponding unary slice in plan",
                ));
            }
        }
        for i in 0..res_axes.len() {
            for j in (i + 1)..res_axes.len() {
                if !pair_axes.contains(&(res_axes[i], res_axes[j])) {
                    return Err(SpaceOptPrepError::InvalidFactorAxis(
                        "residual axis pair missing corresponding pair slice in plan",
                    ));
                }
            }
        }
        for (&axis, atoms) in &res.axis_atoms {
            for atom in atoms {
                match *atom {
                    SpaceOptRowAtom::AxisValue { coeff } => {
                        check_fits_width(i128::from(coeff), plan.accumulator_width)?;
                    }
                    SpaceOptRowAtom::AxisTensorRead {
                        capture,
                        row_dim,
                        axis_dim,
                        mode,
                        coeff,
                    } => {
                        check_fits_width(i128::from(coeff), plan.accumulator_width)?;
                        validate_tensor_row_access(
                            plan,
                            captures,
                            axis_bounds,
                            row_extent,
                            capture,
                            row_dim,
                            Some((axis_dim, axis, mode)),
                            target,
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) fn validate_slices_and_scratch(
    plan: &MirDeviceSpaceFactorPlan,
    config: &SpaceOptPrepConfig,
) -> Result<(Vec<SpaceOptPrepUnarySlice>, Vec<SpaceOptPrepPairSlice>), SpaceOptPrepError> {
    if config.program_name.is_empty() || config.scratch_name.is_empty() {
        return Err(SpaceOptPrepError::InvalidSliceLayout(
            "program_name and scratch_name must be non-empty",
        ));
    }
    if config.max_scratch_bytes == 0 {
        return Err(SpaceOptPrepError::ScratchBudgetExceeded {
            required_bytes: plan.scratch.padded_total_bytes,
            budget_bytes: 0,
        });
    }

    let limits = &plan.scratch;
    if limits.cell_size_bytes != plan.table_cell_width.bytes() {
        return Err(SpaceOptPrepError::InvalidSliceLayout(
            "cell_size_bytes does not match table_cell_width",
        ));
    }
    if !limits.alignment_bytes.is_power_of_two() || limits.alignment_bytes != limits.cell_size_bytes
    {
        return Err(SpaceOptPrepError::InvalidAlignment(limits.alignment_bytes));
    }
    if limits.max_address_bytes > u64::from(u32::MAX) {
        return Err(SpaceOptPrepError::AddressLimitExceeded {
            required_bytes: limits.max_address_bytes,
            limit_bytes: u64::from(u32::MAX),
        });
    }

    if plan.constant.slice.len_cells != 1 {
        return Err(SpaceOptPrepError::InvalidSliceLayout(
            "constant slice must have len_cells == 1",
        ));
    }

    let rank = plan.ordered_extents.len();
    let mut prev_unary: Option<u32> = None;
    for u in &plan.unary {
        if prev_unary.is_some_and(|prev| prev >= u.axis) {
            return Err(SpaceOptPrepError::InvalidFactorAxis(
                "unary slices must be strictly ascending and unique",
            ));
        }
        prev_unary = Some(u.axis);
        let idx = usize::try_from(u.axis)
            .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("unary axis overflow"))?;
        if idx >= rank || plan.ordered_extents[idx] != u.extent || u.slice.len_cells != u.extent {
            return Err(SpaceOptPrepError::InvalidFactorAxis(
                "unary slice axis or extent mismatches ordered_extents",
            ));
        }
    }

    let mut prev_pair: Option<(u32, u32)> = None;
    for p in &plan.pairs {
        let key = (p.left_axis, p.right_axis);
        if prev_pair.is_some_and(|prev| prev >= key) {
            return Err(SpaceOptPrepError::InvalidFactorAxis(
                "pair slices must be strictly ascending and unique",
            ));
        }
        prev_pair = Some(key);
        let l_idx = usize::try_from(p.left_axis)
            .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("pair left_axis overflow"))?;
        let r_idx = usize::try_from(p.right_axis)
            .map_err(|_| SpaceOptPrepError::InvalidFactorAxis("pair right_axis overflow"))?;
        if p.left_axis >= p.right_axis
            || r_idx >= rank
            || plan.ordered_extents[l_idx] != p.left_extent
            || plan.ordered_extents[r_idx] != p.right_extent
            || p.left_extent.checked_mul(p.right_extent) != Some(p.slice.len_cells)
        {
            return Err(SpaceOptPrepError::InvalidFactorAxis(
                "pair slice axes, extents, or cell count are invalid",
            ));
        }
    }

    let mask = limits.alignment_bytes - 1;
    let mut cell_cursor = 0u64;
    let mut byte_cursor = 0u64;

    let mut check_slice = |slice: &MirDeviceFactorSlice| -> Result<(), SpaceOptPrepError> {
        let expected_len_bytes = slice
            .len_cells
            .checked_mul(limits.cell_size_bytes)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        let expected_offset_bytes = byte_cursor
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        if slice.offset_cells != cell_cursor
            || slice.offset_bytes != expected_offset_bytes
            || slice.len_bytes != expected_len_bytes
        {
            return Err(SpaceOptPrepError::InvalidSliceLayout(
                "slices are non-contiguous, misaligned, or have wrong cell/byte offsets",
            ));
        }
        cell_cursor = cell_cursor
            .checked_add(slice.len_cells)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        byte_cursor = slice
            .offset_bytes
            .checked_add(slice.len_bytes)
            .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
        Ok(())
    };

    check_slice(&plan.constant.slice)?;
    let mut unary_slices = Vec::with_capacity(plan.unary.len());
    for u in &plan.unary {
        check_slice(&u.slice)?;
        unary_slices.push(SpaceOptPrepUnarySlice {
            axis: u.axis,
            extent: u.extent,
            offset_cells: u.slice.offset_cells,
            len_cells: u.slice.len_cells,
            offset_bytes: u.slice.offset_bytes,
            len_bytes: u.slice.len_bytes,
        });
    }
    let mut pair_slices = Vec::with_capacity(plan.pairs.len());
    for p in &plan.pairs {
        check_slice(&p.slice)?;
        pair_slices.push(SpaceOptPrepPairSlice {
            left_axis: p.left_axis,
            right_axis: p.right_axis,
            left_extent: p.left_extent,
            right_extent: p.right_extent,
            offset_cells: p.slice.offset_cells,
            len_cells: p.slice.len_cells,
            offset_bytes: p.slice.offset_bytes,
            len_bytes: p.slice.len_bytes,
        });
    }

    let padded_total = byte_cursor
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(SpaceOptPrepError::ArithmeticOverflow)?;
    if cell_cursor == 0
        || cell_cursor != limits.logical_cell_count
        || padded_total != limits.padded_total_bytes
    {
        return Err(SpaceOptPrepError::InvalidSliceLayout(
            "slice totals mismatch logical_cell_count or padded_total_bytes",
        ));
    }
    if padded_total > limits.max_scratch_bytes {
        return Err(SpaceOptPrepError::ScratchBudgetExceeded {
            required_bytes: padded_total,
            budget_bytes: limits.max_scratch_bytes,
        });
    }
    if padded_total > config.max_scratch_bytes {
        return Err(SpaceOptPrepError::ScratchBudgetExceeded {
            required_bytes: padded_total,
            budget_bytes: config.max_scratch_bytes,
        });
    }
    if padded_total > limits.max_address_bytes {
        return Err(SpaceOptPrepError::AddressLimitExceeded {
            required_bytes: padded_total,
            limit_bytes: limits.max_address_bytes,
        });
    }
    if padded_total > u64::from(u32::MAX) {
        return Err(SpaceOptPrepError::AddressLimitExceeded {
            required_bytes: padded_total,
            limit_bytes: u64::from(u32::MAX),
        });
    }

    Ok((unary_slices, pair_slices))
}

pub(super) fn select_workgroup_x(
    config: &SpaceOptPrepConfig,
    target: &Target,
) -> Result<u32, SpaceOptPrepError> {
    let wg_x = match config.workgroup_x_override {
        Some(wg) => wg,
        None => match target.kind {
            TargetKind::Cranelift => 1,
            _ => 64.min(target.max_workgroup),
        },
    };
    if wg_x == 0 || !wg_x.is_power_of_two() || wg_x > target.max_workgroup {
        return Err(SpaceOptPrepError::KirValidation(format!(
            "invalid workgroup_x {wg_x} for target max_workgroup {}",
            target.max_workgroup
        )));
    }
    Ok(wg_x)
}
