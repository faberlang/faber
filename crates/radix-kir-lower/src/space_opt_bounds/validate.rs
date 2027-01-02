//! Fail-closed pre-emission validation for device prefix bounds and survivor flags.

use super::{
    SpaceOptBoundsError, SpaceOptBoundsIncumbentSource, SpaceOptPrefixBoundsConfig,
    SpaceOptRowExtremaSlice, width_to_scalar,
};
use crate::space_opt_prep::{
    SpaceOptCaptureBinding, SpaceOptPrepError, SpaceOptPrepLayout, SpaceOptPrepSource,
};
use radix_kir::capability::Feature;
use radix_kir::{Target, TargetKind};
use radix_mir::{
    MirDeviceFactorTerm, MirDeviceIntWidth, MirDeviceMembership, MirDeviceSpaceFactorPlan,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct ValidatedBoundsPlan {
    pub total_prefixes: u64,
    pub suffix_size: u64,
    pub row_extrema_cells: u64,
    pub row_extrema_bytes: u64,
    pub row_extrema_slices: Vec<SpaceOptRowExtremaSlice>,
    pub flags_bytes: u64,
    pub bounds_bytes: u64,
    pub total_scratch_bytes: u64,
}

fn check_iv_fits(
    iv: (i128, i128),
    width: MirDeviceIntWidth,
    detail: &'static str,
) -> Result<(), SpaceOptBoundsError> {
    if width.fits_i128(iv.0, iv.1) {
        Ok(())
    } else {
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { detail })
    }
}

fn checked_iv_add_acc(
    acc: (i128, i128),
    term: (i128, i128),
    acc_width: MirDeviceIntWidth,
    detail: &'static str,
) -> Result<(i128, i128), SpaceOptBoundsError> {
    check_iv_fits(term, acc_width, detail)?;
    let lo = acc
        .0
        .checked_add(term.0)
        .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "i128 overflow summing prefix-bound lower interval",
        })?;
    let hi = acc
        .1
        .checked_add(term.1)
        .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "i128 overflow summing prefix-bound upper interval",
        })?;
    let sum = (lo, hi);
    check_iv_fits(sum, acc_width, detail)?;
    Ok(sum)
}

fn plan_has_runtime_capture_terms(plan: &MirDeviceSpaceFactorPlan) -> bool {
    let has_runtime = |terms: &[MirDeviceFactorTerm]| {
        terms.iter().any(|t| {
            matches!(
                t,
                MirDeviceFactorTerm::ScalarCapture { .. }
                    | MirDeviceFactorTerm::AxisByScalarCapture { .. }
                    | MirDeviceFactorTerm::RowSumTerm { .. }
            )
        })
    };
    has_runtime(&plan.constant.terms)
        || plan.unary.iter().any(|u| has_runtime(&u.terms))
        || plan.pairs.iter().any(|p| has_runtime(&p.terms))
}

/// Early fail-closed checks on width, membership, split depth, and tile length
/// prior to calling factor-table preparation.
pub(super) fn validate_prep_for_bounds(
    config: &SpaceOptPrefixBoundsConfig,
    plan: &MirDeviceSpaceFactorPlan,
    target: &Target,
) -> Result<(), SpaceOptBoundsError> {
    let rank = plan.ordered_extents.len();
    if rank == 0 {
        return Err(SpaceOptBoundsError::InvalidSplitDepth {
            split_depth: config.split_depth,
            rank,
        });
    }
    if config.split_depth == 0 || config.split_depth >= rank {
        return Err(SpaceOptBoundsError::InvalidSplitDepth {
            split_depth: config.split_depth,
            rank,
        });
    }
    if config.tile_len == 0 || config.tile_len > u64::from(u32::MAX) {
        return Err(SpaceOptBoundsError::InvalidTileLen {
            tile_len: config.tile_len,
        });
    }
    if plan.membership != MirDeviceMembership::Unconstrained
        && !config.allow_masked_dense_table_reads
    {
        return Err(SpaceOptBoundsError::MaskedReadRequiresGuard);
    }
    if !matches!(plan.device_max_bits, 32 | 64) {
        return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "device_max_bits must be 32 or 64",
        });
    }
    if plan.table_cell_width > plan.accumulator_width
        || plan.accumulator_width.bits() > plan.device_max_bits
    {
        return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "factor table or accumulator width exceeds device_max_bits",
        });
    }
    if (plan.accumulator_width == MirDeviceIntWidth::I64 || plan.device_max_bits > 32)
        && !target.supports(Feature::Int64)
    {
        return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "target lacks 64-bit integer support",
        });
    }
    if (plan.accumulator_width == MirDeviceIntWidth::I32
        || plan.table_cell_width == MirDeviceIntWidth::I32)
        && (matches!(config.prep_source, SpaceOptPrepSource::RowResiduals { .. })
            || plan_has_runtime_capture_terms(plan))
    {
        return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "I32 plans with RowResiduals or runtime capture terms are not statically range-proven for prefix bounds",
        });
    }
    Ok(())
}

fn validate_prep_layout_against_plan(
    config: &SpaceOptPrefixBoundsConfig,
    plan: &MirDeviceSpaceFactorPlan,
    prep_layout: &SpaceOptPrepLayout,
    target: &Target,
) -> Result<u64, SpaceOptBoundsError> {
    if config.prep_config.program_name.is_empty() {
        return Err(SpaceOptBoundsError::InvalidParameterName(
            "prep_config.program_name cannot be empty",
        ));
    }
    if prep_layout.scratch_name != config.prep_config.scratch_name {
        return Err(SpaceOptBoundsError::InvalidParameterName(
            "prep_layout.scratch_name mismatches prep_config.scratch_name",
        ));
    }
    if prep_layout.cell_scalar != width_to_scalar(plan.table_cell_width)
        || prep_layout.acc_scalar != width_to_scalar(plan.accumulator_width)
    {
        return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "prep_layout scalar widths mismatch plan widths",
        });
    }

    let rank = plan.ordered_extents.len();
    for (axis, &ext) in plan.ordered_extents.iter().enumerate() {
        if ext == 0 || i64::try_from(ext).is_err() {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidExtent { axis, extent: ext },
            ));
        }
        if !target.supports(Feature::Int64) && u32::try_from(ext).is_err() {
            return Err(SpaceOptBoundsError::AddressLimitExceeded {
                required_bytes: ext,
                limit_bytes: u64::from(u32::MAX),
            });
        }
    }

    let logical_cells = prep_layout.logical_cell_count;
    if logical_cells == 0 || logical_cells != plan.scratch.logical_cell_count {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout logical_cell_count mismatches plan.scratch",
            ),
        ));
    }
    if !target.supports(Feature::Int64) && u32::try_from(logical_cells).is_err() {
        return Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: logical_cells,
            limit_bytes: u64::from(u32::MAX),
        });
    }
    let cell_bytes = plan.table_cell_width.bytes();
    if !plan.scratch.alignment_bytes.is_power_of_two() || plan.scratch.alignment_bytes != cell_bytes
    {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidAlignment(plan.scratch.alignment_bytes),
        ));
    }
    let min_bytes = logical_cells.checked_mul(cell_bytes).ok_or(
        SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "logical scratch byte size overflows u64",
        },
    )?;
    if plan.scratch.padded_total_bytes < min_bytes {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "plan.scratch.padded_total_bytes is smaller than logical_cell_count * cell_size",
            ),
        ));
    }
    if prep_layout.padded_total_bytes != plan.scratch.padded_total_bytes
        || prep_layout.alignment_bytes != plan.scratch.alignment_bytes
    {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout byte geometry mismatches plan.scratch",
            ),
        ));
    }
    if prep_layout.padded_total_bytes > plan.scratch.max_scratch_bytes {
        return Err(SpaceOptBoundsError::ScratchBudgetExceeded {
            required_bytes: prep_layout.padded_total_bytes,
            budget_bytes: plan.scratch.max_scratch_bytes,
        });
    }
    if plan.scratch.max_address_bytes == 0 {
        return Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: prep_layout.padded_total_bytes,
            limit_bytes: 0,
        });
    }
    let address_limit = plan.scratch.max_address_bytes.min(u64::from(u32::MAX));
    if prep_layout.padded_total_bytes > address_limit {
        return Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: prep_layout.padded_total_bytes,
            limit_bytes: address_limit,
        });
    }

    if plan.constant.slice.len_cells != 1
        || prep_layout.constant_offset != plan.constant.slice.offset_cells
        || prep_layout.constant_offset >= logical_cells
    {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "constant slice mismatches prep_layout or exceeds logical_cell_count",
            ),
        ));
    }

    if plan.unary.len() != prep_layout.unary_slices.len() {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout.unary_slices count mismatches plan.unary",
            ),
        ));
    }
    let mut prev_unary: Option<u32> = None;
    for (u, prep_u) in plan.unary.iter().zip(&prep_layout.unary_slices) {
        if prev_unary.is_some_and(|prev| prev >= u.axis) {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "unary slices must be strictly ascending and unique",
                ),
            ));
        }
        prev_unary = Some(u.axis);
        let idx = usize::try_from(u.axis).map_err(|_| {
            SpaceOptBoundsError::Prep(SpaceOptPrepError::InvalidFactorAxis("unary axis overflow"))
        })?;
        if idx >= rank || plan.ordered_extents[idx] != u.extent || u.slice.len_cells != u.extent {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "unary slice axis or extent mismatches ordered_extents",
                ),
            ));
        }
        let end = u.slice.offset_cells.checked_add(u.slice.len_cells).ok_or(
            SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "unary slice end overflows u64",
            },
        )?;
        if end > logical_cells
            || prep_u.axis != u.axis
            || prep_u.extent != u.extent
            || prep_u.offset_cells != u.slice.offset_cells
            || prep_u.len_cells != u.slice.len_cells
        {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidSliceLayout(
                    "prep_layout.unary_slices mismatches plan.unary or exceeds logical_cell_count",
                ),
            ));
        }
    }

    if plan.pairs.len() != prep_layout.pair_slices.len() {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout.pair_slices count mismatches plan.pairs",
            ),
        ));
    }
    let mut prev_pair: Option<(u32, u32)> = None;
    for (p, prep_p) in plan.pairs.iter().zip(&prep_layout.pair_slices) {
        let key = (p.left_axis, p.right_axis);
        if prev_pair.is_some_and(|prev| prev >= key) {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "pair slices must be strictly ascending and unique",
                ),
            ));
        }
        prev_pair = Some(key);
        let l_idx = usize::try_from(p.left_axis).map_err(|_| {
            SpaceOptBoundsError::Prep(SpaceOptPrepError::InvalidFactorAxis(
                "pair left_axis overflow",
            ))
        })?;
        let r_idx = usize::try_from(p.right_axis).map_err(|_| {
            SpaceOptBoundsError::Prep(SpaceOptPrepError::InvalidFactorAxis(
                "pair right_axis overflow",
            ))
        })?;
        if p.left_axis >= p.right_axis
            || r_idx >= rank
            || plan.ordered_extents[l_idx] != p.left_extent
            || plan.ordered_extents[r_idx] != p.right_extent
            || p.left_extent.checked_mul(p.right_extent) != Some(p.slice.len_cells)
        {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "pair slice axes, extents, or cell count are invalid",
                ),
            ));
        }
        let end = p.slice.offset_cells.checked_add(p.slice.len_cells).ok_or(
            SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "pair slice end overflows u64",
            },
        )?;
        if end > logical_cells
            || prep_p.left_axis != p.left_axis
            || prep_p.right_axis != p.right_axis
            || prep_p.left_extent != p.left_extent
            || prep_p.right_extent != p.right_extent
            || prep_p.offset_cells != p.slice.offset_cells
            || prep_p.len_cells != p.slice.len_cells
        {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidSliceLayout(
                    "prep_layout.pair_slices mismatches plan.pairs or exceeds logical_cell_count",
                ),
            ));
        }
    }

    let cap_names = config.prep_source.capture_names();
    if cap_names.len() != plan.captures.len() || prep_layout.captures.len() != plan.captures.len() {
        return Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidCapture(
                "prep_layout.captures or capture_names length mismatches plan.captures",
            ),
        ));
    }
    for (mir_cap, (name, bound)) in plan
        .captures
        .iter()
        .zip(cap_names.iter().zip(&prep_layout.captures))
    {
        if SpaceOptCaptureBinding::from_mir_capture(name.clone(), mir_cap) != *bound {
            return Err(SpaceOptBoundsError::Prep(
                SpaceOptPrepError::InvalidCapture(
                    "prep_layout.captures binding mismatches plan.captures or capture_names",
                ),
            ));
        }
    }

    Ok(address_limit)
}

pub(super) fn validate_prefix_bounds_names(
    config: &SpaceOptPrefixBoundsConfig,
    prep_layout: &SpaceOptPrepLayout,
) -> Result<(), SpaceOptBoundsError> {
    let mut names = BTreeSet::new();
    let mut insert_unique = |name: &str, msg: &'static str| -> Result<(), SpaceOptBoundsError> {
        if name.is_empty() {
            return Err(SpaceOptBoundsError::InvalidParameterName(msg));
        }
        if !names.insert(name.to_owned()) {
            return Err(SpaceOptBoundsError::InvalidParameterName(
                "duplicate scratch, buffer, or scalar parameter name",
            ));
        }
        Ok(())
    };

    insert_unique(&prep_layout.scratch_name, "factor scratch_name is empty")?;
    insert_unique(
        &config.row_extrema_scratch_name,
        "row_extrema_scratch_name is empty",
    )?;
    insert_unique(&config.flags_output_name, "flags_output_name is empty")?;
    if let Some(bounds_name) = &config.bounds_output_name {
        insert_unique(bounds_name, "bounds_output_name cannot be empty")?;
    }
    insert_unique(&config.prefix_offset_param, "prefix_offset_param is empty")?;
    match config.incumbent_source() {
        SpaceOptBoundsIncumbentSource::ScalarParams {
            valid_param,
            score_param,
        } => {
            insert_unique(&valid_param, "incumbent_valid_param is empty")?;
            insert_unique(&score_param, "incumbent_score_param is empty")?;
        }
        SpaceOptBoundsIncumbentSource::Buffers {
            valid_buf,
            score_buf,
        } => {
            insert_unique(&valid_buf, "incumbent valid_buf is empty")?;
            insert_unique(&score_buf, "incumbent score_buf is empty")?;
        }
    }
    for cap in &prep_layout.captures {
        insert_unique(cap.name(), "prep capture name is empty")?;
    }
    Ok(())
}

pub(super) fn validate_bounds_plan(
    config: &SpaceOptPrefixBoundsConfig,
    plan: &MirDeviceSpaceFactorPlan,
    prep_layout: &SpaceOptPrepLayout,
    target: &Target,
) -> Result<ValidatedBoundsPlan, SpaceOptBoundsError> {
    validate_prep_for_bounds(config, plan, target)?;
    let address_limit = validate_prep_layout_against_plan(config, plan, prep_layout, target)?;

    let rank = plan.ordered_extents.len();
    let split_depth = config.split_depth;

    let total_prefixes = plan.ordered_extents[..split_depth]
        .iter()
        .try_fold(1u64, |acc, &ext| acc.checked_mul(ext))
        .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "total_prefixes overflows u64",
        })?;
    if total_prefixes == 0 {
        return Err(SpaceOptBoundsError::InvalidSplitDepth { split_depth, rank });
    }
    if !target.supports(Feature::Int64) && total_prefixes > u64::from(u32::MAX) {
        return Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: total_prefixes,
            limit_bytes: u64::from(u32::MAX),
        });
    }

    let suffix_size = plan.ordered_extents[split_depth..]
        .iter()
        .try_fold(1u64, |acc, &ext| acc.checked_mul(ext))
        .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "suffix_size overflows u64",
        })?;
    if suffix_size == 0 {
        return Err(SpaceOptBoundsError::EmptySuffix { split_depth, rank });
    }

    prove_prefix_bound_intermediates(plan, split_depth)?;

    let mut row_extrema_slices = Vec::new();
    let mut row_extrema_cells = 0u64;
    for pair in &prep_layout.pair_slices {
        let left = usize::try_from(pair.left_axis).map_err(|_| {
            SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "pair left_axis overflows usize",
            }
        })?;
        if left >= split_depth {
            row_extrema_slices.push(SpaceOptRowExtremaSlice {
                left_axis: pair.left_axis,
                right_axis: pair.right_axis,
                left_extent: pair.left_extent,
                right_extent: pair.right_extent,
                pair_offset_cells: pair.offset_cells,
                row_extrema_offset_cells: row_extrema_cells,
            });
            row_extrema_cells = row_extrema_cells.checked_add(pair.left_extent).ok_or(
                SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                    detail: "row_extrema_cells overflows u64",
                },
            )?;
        }
    }

    if !target.supports(Feature::Int64) && row_extrema_cells > u64::from(u32::MAX) {
        return Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: row_extrema_cells,
            limit_bytes: u64::from(u32::MAX),
        });
    }

    let row_extrema_bytes = row_extrema_cells
        .checked_mul(plan.table_cell_width.bytes())
        .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "row_extrema_bytes overflows u64",
        })?;
    if row_extrema_bytes > address_limit {
        return Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: row_extrema_bytes,
            limit_bytes: address_limit,
        });
    }

    let flags_bytes =
        config
            .tile_len
            .checked_mul(4)
            .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "flags_bytes overflows u64",
            })?;
    let bounds_bytes = if config.bounds_output_name.is_some() {
        config
            .tile_len
            .checked_mul(plan.accumulator_width.bytes())
            .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "bounds_bytes overflows u64",
            })?
    } else {
        0
    };

    let total_scratch_bytes = prep_layout
        .padded_total_bytes
        .checked_add(row_extrema_bytes)
        .and_then(|v| v.checked_add(flags_bytes))
        .and_then(|v| v.checked_add(bounds_bytes))
        .ok_or(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "total workspace byte size overflows u64",
        })?;

    if total_scratch_bytes > config.max_scratch_bytes {
        return Err(SpaceOptBoundsError::ScratchBudgetExceeded {
            required_bytes: total_scratch_bytes,
            budget_bytes: config.max_scratch_bytes,
        });
    }
    if total_scratch_bytes > address_limit {
        return Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: total_scratch_bytes,
            limit_bytes: address_limit,
        });
    }

    Ok(ValidatedBoundsPlan {
        total_prefixes,
        suffix_size,
        row_extrema_cells,
        row_extrema_bytes,
        row_extrema_slices,
        flags_bytes,
        bounds_bytes,
        total_scratch_bytes,
    })
}

/// Conservative `i128` interval proof mirroring Phase 4.2 `prefix_bounds.rs`:
/// proves every intermediate step in fixed cost, per-free-axis candidate value,
/// and total prefix bound (including independent inconsistent free-axis choices)
/// fits `accumulator_width` and `table_cell_width`.
fn prove_prefix_bound_intermediates(
    plan: &MirDeviceSpaceFactorPlan,
    split_depth: usize,
) -> Result<(), SpaceOptBoundsError> {
    let acc_w = plan.accumulator_width;
    let cell_w = plan.table_cell_width;
    let rank = plan.ordered_extents.len();

    if !plan.constant.proven_range.is_valid() {
        return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
            detail: "constant proven_range is inverted",
        });
    }
    let const_iv = (
        i128::from(plan.constant.proven_range.lo),
        i128::from(plan.constant.proven_range.hi),
    );
    check_iv_fits(
        const_iv,
        cell_w,
        "constant proven_range exceeds table_cell_width",
    )?;
    check_iv_fits(
        const_iv,
        acc_w,
        "constant proven_range exceeds accumulator_width",
    )?;

    let mut unary_ranges = BTreeMap::new();
    for u in &plan.unary {
        if !u.proven_range.is_valid() {
            return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "unary proven_range is inverted",
            });
        }
        let axis = usize::try_from(u.axis).map_err(|_| {
            SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "unary axis overflows usize",
            }
        })?;
        let iv = (i128::from(u.proven_range.lo), i128::from(u.proven_range.hi));
        check_iv_fits(iv, cell_w, "unary proven_range exceeds table_cell_width")?;
        check_iv_fits(iv, acc_w, "unary proven_range exceeds accumulator_width")?;
        unary_ranges.insert(axis, iv);
    }

    let mut pair_ranges = BTreeMap::new();
    for p in &plan.pairs {
        if !p.proven_range.is_valid() {
            return Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "pair proven_range is inverted",
            });
        }
        let left = usize::try_from(p.left_axis).map_err(|_| {
            SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "pair left_axis overflows usize",
            }
        })?;
        let right = usize::try_from(p.right_axis).map_err(|_| {
            SpaceOptBoundsError::UnsupportedWidthOrOverflow {
                detail: "pair right_axis overflows usize",
            }
        })?;
        let iv = (i128::from(p.proven_range.lo), i128::from(p.proven_range.hi));
        check_iv_fits(iv, cell_w, "pair proven_range exceeds table_cell_width")?;
        check_iv_fits(iv, acc_w, "pair proven_range exceeds accumulator_width")?;
        pair_ranges.insert((left, right), iv);
    }

    // 1. Fixed prefix contribution: const + sum_{p < k} U_p + sum_{p < q < k} V_{p,q}
    let mut fixed_acc = const_iv;
    for p in 0..split_depth {
        if let Some(&u_iv) = unary_ranges.get(&p) {
            fixed_acc = checked_iv_add_acc(
                fixed_acc,
                u_iv,
                acc_w,
                "fixed prefix unary sum overflows accumulator_width",
            )?;
        }
        for q in (p + 1)..split_depth {
            if let Some(&p_iv) = pair_ranges.get(&(p, q)) {
                fixed_acc = checked_iv_add_acc(
                    fixed_acc,
                    p_iv,
                    acc_w,
                    "fixed prefix pair sum overflows accumulator_width",
                )?;
            }
        }
    }

    // 2. Per-free-axis contribution and total conservative prefix bound
    let mut total_acc = fixed_acc;
    for i in split_depth..rank {
        let mut contrib_acc = if let Some(&u_iv) = unary_ranges.get(&i) {
            check_iv_fits(
                u_iv,
                acc_w,
                "free axis unary term exceeds accumulator_width",
            )?;
            u_iv
        } else {
            (0, 0)
        };

        for p in 0..split_depth {
            if let Some(&p_iv) = pair_ranges.get(&(p, i)) {
                contrib_acc = checked_iv_add_acc(
                    contrib_acc,
                    p_iv,
                    acc_w,
                    "free axis cross-pair sum overflows accumulator_width",
                )?;
            }
        }
        for j in (i + 1)..rank {
            if let Some(&p_iv) = pair_ranges.get(&(i, j)) {
                // Every row extremum lies within the pair's proven value range.
                contrib_acc = checked_iv_add_acc(
                    contrib_acc,
                    p_iv,
                    acc_w,
                    "free axis row-extremum sum overflows accumulator_width",
                )?;
            }
        }
        total_acc = checked_iv_add_acc(
            total_acc,
            contrib_acc,
            acc_w,
            "conservative prefix bound total sum overflows accumulator_width",
        )?;
    }

    Ok(())
}

pub(super) fn select_workgroup_x(
    config: &SpaceOptPrefixBoundsConfig,
    target: &Target,
) -> Result<u32, SpaceOptBoundsError> {
    let wg_x = match config.workgroup_x_override {
        Some(wg) => wg,
        None => match target.kind {
            TargetKind::Cranelift => 1,
            _ => 64.min(target.max_workgroup),
        },
    };
    if wg_x == 0 || !wg_x.is_power_of_two() || wg_x > target.max_workgroup {
        return Err(SpaceOptBoundsError::KirValidation(format!(
            "invalid workgroup_x {wg_x} for target max_workgroup {}",
            target.max_workgroup
        )));
    }
    Ok(wg_x)
}
