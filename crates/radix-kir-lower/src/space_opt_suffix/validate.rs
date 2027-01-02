//! Fail-closed pre-emission and post-emission validation for compacted suffix folds.

use super::{
    DEFAULT_PARTIAL_ORDINAL_NAME, DEFAULT_PARTIAL_OVERFLOW_NAME, DEFAULT_PARTIAL_SCORE_NAME,
    DEFAULT_PARTIAL_SCORED_NAME, DEFAULT_PARTIAL_VALID_NAME, SpaceOptIncumbentSource,
    SpaceOptSuffixConfig, SpaceOptSuffixError,
};
use crate::grid_reduce::TermCapture;
use crate::space_opt_dense::{
    has_fault_before_barrier, is_statically_proven_overflow_free, validate_membership,
    validate_output_contract_fields, validate_workgroup_geometry_params, width_to_scalar,
};
use crate::space_opt_prep::{
    SpaceOptCaptureBinding, SpaceOptPrepError, SpaceOptPrepLayout, SpaceOptPrepSource,
};
use radix_kir::capability::Feature;
use radix_kir::{Program, ScalarType, StageWork, Target};
use radix_mir::{
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceSpaceFactorPlan, MirDeviceTieBreak,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct ValidatedSuffixPlan {
    pub prefix_count: u64,
    pub suffix_size: u64,
    pub domain_capacity: u64,
    pub workgroup_x: u32,
    pub workgroups: u32,
    pub combine_wg: u32,
    pub partials_scratch_bytes: u64,
    pub total_scratch_bytes: u64,
    pub track_score_overflow: bool,
}

const fn unsigned_scalar_max(scalar: ScalarType) -> Option<u64> {
    match scalar {
        ScalarType::U32 => Some(u32::MAX as u64),
        ScalarType::U64 => Some(u64::MAX),
        _ => None,
    }
}

fn validate_prep_layout_against_plan(
    config: &SpaceOptSuffixConfig,
    plan: &MirDeviceSpaceFactorPlan,
    prep_layout: &SpaceOptPrepLayout,
) -> Result<u64, SpaceOptSuffixError> {
    if config.prep_config.program_name.is_empty() {
        return Err(SpaceOptSuffixError::NameCollision(
            "prep_config.program_name cannot be empty",
        ));
    }
    if prep_layout.scratch_name != config.prep_config.scratch_name {
        return Err(SpaceOptSuffixError::NameCollision(
            "prep_layout.scratch_name mismatches prep_config.scratch_name",
        ));
    }
    if !matches!(plan.device_max_bits, 32 | 64) {
        return Err(SpaceOptSuffixError::InvalidPlan(
            "device_max_bits must be 32 or 64",
        ));
    }
    if plan.table_cell_width > plan.accumulator_width
        || plan.accumulator_width.bits() > plan.device_max_bits
    {
        return Err(SpaceOptSuffixError::InvalidPlan(
            "table_cell_width or accumulator_width exceeds accumulator/device_max_bits",
        ));
    }
    if prep_layout.cell_scalar != width_to_scalar(plan.table_cell_width)
        || prep_layout.acc_scalar != width_to_scalar(plan.accumulator_width)
    {
        return Err(SpaceOptSuffixError::InvalidPlan(
            "prep_layout scalar widths mismatch plan widths",
        ));
    }

    let rank = plan.ordered_extents.len();
    for (axis, &ext) in plan.ordered_extents.iter().enumerate() {
        if ext == 0 || i64::try_from(ext).is_err() {
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidExtent { axis, extent: ext },
            ));
        }
    }

    let logical_cells = prep_layout.logical_cell_count;
    if logical_cells == 0 || logical_cells != plan.scratch.logical_cell_count {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout logical_cell_count mismatches plan.scratch",
            ),
        ));
    }
    let cell_bytes = plan.table_cell_width.bytes();
    if plan.scratch.cell_size_bytes != cell_bytes {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "plan.scratch.cell_size_bytes mismatches table_cell_width.bytes()",
            ),
        ));
    }
    if !plan.scratch.alignment_bytes.is_power_of_two() || plan.scratch.alignment_bytes != cell_bytes
    {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidAlignment(plan.scratch.alignment_bytes),
        ));
    }
    let min_bytes = logical_cells
        .checked_mul(cell_bytes)
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
    if plan.scratch.padded_total_bytes < min_bytes {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "plan.scratch.padded_total_bytes is smaller than logical_cell_count * cell_size",
            ),
        ));
    }
    if prep_layout.padded_total_bytes != plan.scratch.padded_total_bytes
        || prep_layout.alignment_bytes != plan.scratch.alignment_bytes
    {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout byte geometry mismatches plan.scratch",
            ),
        ));
    }
    if prep_layout.padded_total_bytes > plan.scratch.max_scratch_bytes {
        return Err(SpaceOptSuffixError::ScratchBudgetExceeded {
            required_bytes: prep_layout.padded_total_bytes,
            budget_bytes: plan.scratch.max_scratch_bytes,
        });
    }
    if plan.scratch.max_address_bytes == 0 {
        return Err(SpaceOptSuffixError::AddressLimitExceeded {
            required_bytes: prep_layout.padded_total_bytes,
            limit_bytes: 0,
        });
    }
    let address_limit = plan.scratch.max_address_bytes.min(u64::from(u32::MAX));
    if prep_layout.padded_total_bytes > address_limit {
        return Err(SpaceOptSuffixError::AddressLimitExceeded {
            required_bytes: prep_layout.padded_total_bytes,
            limit_bytes: address_limit,
        });
    }

    if plan.constant.slice.len_cells != 1
        || prep_layout.constant_offset != plan.constant.slice.offset_cells
        || prep_layout.constant_offset >= logical_cells
    {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "constant slice mismatches prep_layout or exceeds logical_cell_count",
            ),
        ));
    }

    if plan.unary.len() != prep_layout.unary_slices.len() {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout.unary_slices count mismatches plan.unary",
            ),
        ));
    }
    let mut prev_unary: Option<u32> = None;
    for (u, prep_u) in plan.unary.iter().zip(&prep_layout.unary_slices) {
        if prev_unary.is_some_and(|prev| prev >= u.axis) {
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "unary slices must be strictly ascending and unique",
                ),
            ));
        }
        prev_unary = Some(u.axis);
        let idx = usize::try_from(u.axis).map_err(|_| {
            SpaceOptSuffixError::Prep(SpaceOptPrepError::InvalidFactorAxis("unary axis overflow"))
        })?;
        if idx >= rank || plan.ordered_extents[idx] != u.extent || u.slice.len_cells != u.extent {
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "unary slice axis or extent mismatches ordered_extents",
                ),
            ));
        }
        let end = u
            .slice
            .offset_cells
            .checked_add(u.slice.len_cells)
            .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
        if end > logical_cells
            || prep_u.axis != u.axis
            || prep_u.extent != u.extent
            || prep_u.offset_cells != u.slice.offset_cells
            || prep_u.len_cells != u.slice.len_cells
        {
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidSliceLayout(
                    "prep_layout.unary_slices mismatches plan.unary or exceeds logical_cell_count",
                ),
            ));
        }
    }

    if plan.pairs.len() != prep_layout.pair_slices.len() {
        return Err(SpaceOptSuffixError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(
                "prep_layout.pair_slices count mismatches plan.pairs",
            ),
        ));
    }
    let mut prev_pair: Option<(u32, u32)> = None;
    for (p, prep_p) in plan.pairs.iter().zip(&prep_layout.pair_slices) {
        let key = (p.left_axis, p.right_axis);
        if prev_pair.is_some_and(|prev| prev >= key) {
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "pair slices must be strictly ascending and unique",
                ),
            ));
        }
        prev_pair = Some(key);
        let l_idx = usize::try_from(p.left_axis).map_err(|_| {
            SpaceOptSuffixError::Prep(SpaceOptPrepError::InvalidFactorAxis(
                "pair left_axis overflow",
            ))
        })?;
        let r_idx = usize::try_from(p.right_axis).map_err(|_| {
            SpaceOptSuffixError::Prep(SpaceOptPrepError::InvalidFactorAxis(
                "pair right_axis overflow",
            ))
        })?;
        if p.left_axis >= p.right_axis
            || r_idx >= rank
            || plan.ordered_extents[l_idx] != p.left_extent
            || plan.ordered_extents[r_idx] != p.right_extent
            || p.left_extent.checked_mul(p.right_extent) != Some(p.slice.len_cells)
        {
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidFactorAxis(
                    "pair slice axes, extents, or cell count are invalid",
                ),
            ));
        }
        let end = p
            .slice
            .offset_cells
            .checked_add(p.slice.len_cells)
            .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
        if end > logical_cells
            || prep_p.left_axis != p.left_axis
            || prep_p.right_axis != p.right_axis
            || prep_p.left_extent != p.left_extent
            || prep_p.right_extent != p.right_extent
            || prep_p.offset_cells != p.slice.offset_cells
            || prep_p.len_cells != p.slice.len_cells
        {
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidSliceLayout(
                    "prep_layout.pair_slices mismatches plan.pairs or exceeds logical_cell_count",
                ),
            ));
        }
    }

    let cap_names = config.prep_source.capture_names();
    if cap_names.len() != plan.captures.len() || prep_layout.captures.len() != plan.captures.len() {
        return Err(SpaceOptSuffixError::Prep(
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
            return Err(SpaceOptSuffixError::Prep(
                SpaceOptPrepError::InvalidCapture(
                    "prep_layout.captures binding mismatches plan.captures or capture_names",
                ),
            ));
        }
    }

    Ok(address_limit)
}

fn validate_names_and_captures(
    config: &SpaceOptSuffixConfig,
    prep_layout: &SpaceOptPrepLayout,
) -> Result<BTreeSet<String>, SpaceOptSuffixError> {
    let mut non_prep_names = BTreeSet::new();
    let mut scratch_names = BTreeSet::new();

    let insert_unique =
        |set: &mut BTreeSet<String>, name: &str| -> Result<(), SpaceOptSuffixError> {
            if name.is_empty() {
                return Err(SpaceOptSuffixError::NameCollision(
                    "buffer, scratch, or scalar parameter name cannot be empty",
                ));
            }
            if !set.insert(name.to_owned()) {
                return Err(SpaceOptSuffixError::NameCollision(
                    "duplicate buffer, scratch, or scalar parameter name",
                ));
            }
            Ok(())
        };

    for s_name in [
        prep_layout.scratch_name.as_str(),
        DEFAULT_PARTIAL_VALID_NAME,
        DEFAULT_PARTIAL_SCORE_NAME,
        DEFAULT_PARTIAL_ORDINAL_NAME,
        DEFAULT_PARTIAL_OVERFLOW_NAME,
    ] {
        insert_unique(&mut scratch_names, s_name)?;
        insert_unique(&mut non_prep_names, s_name)?;
    }
    if config.scored_count_output_name.is_some() {
        insert_unique(&mut scratch_names, DEFAULT_PARTIAL_SCORED_NAME)?;
        insert_unique(&mut non_prep_names, DEFAULT_PARTIAL_SCORED_NAME)?;
    }

    insert_unique(&mut non_prep_names, &config.survivor_ids_input_name)?;
    insert_unique(&mut non_prep_names, &config.active_count_input_name)?;
    insert_unique(&mut non_prep_names, &config.output_name)?;
    if let Some(presence) = &config.result_presence_name {
        insert_unique(&mut non_prep_names, presence)?;
    }
    if let Some(scored_out) = &config.scored_count_output_name {
        insert_unique(&mut non_prep_names, scored_out)?;
    }
    match &config.incumbent {
        SpaceOptIncumbentSource::None => {}
        SpaceOptIncumbentSource::ScalarParams {
            valid_param,
            score_param,
            ordinal_param,
        } => {
            insert_unique(&mut non_prep_names, valid_param)?;
            insert_unique(&mut non_prep_names, score_param)?;
            insert_unique(&mut non_prep_names, ordinal_param)?;
        }
        SpaceOptIncumbentSource::Buffers {
            valid_buf,
            score_buf,
            ordinal_buf,
        } => {
            insert_unique(&mut non_prep_names, valid_buf)?;
            insert_unique(&mut non_prep_names, score_buf)?;
            insert_unique(&mut non_prep_names, ordinal_buf)?;
        }
    }
    if let Some(inc_out) = &config.incumbent_out {
        insert_unique(&mut non_prep_names, &inc_out.valid_buf)?;
        insert_unique(&mut non_prep_names, &inc_out.score_buf)?;
        insert_unique(&mut non_prep_names, &inc_out.ordinal_buf)?;
    }

    let mut prep_capture_names = BTreeMap::new();
    for cap in &prep_layout.captures {
        let name = cap.name();
        if name.is_empty() || non_prep_names.contains(name) {
            return Err(SpaceOptSuffixError::NameCollision(
                "prep capture name is empty or collides with suffix fold parameter/scratch",
            ));
        }
        if prep_capture_names.insert(name, cap).is_some() {
            return Err(SpaceOptSuffixError::NameCollision(
                "duplicate prep capture parameter name",
            ));
        }
    }

    if let Some(membership) = &config.membership {
        let mut seen_mem_caps = BTreeSet::new();
        for cap in &membership.captures {
            let name = match cap {
                TermCapture::Tensor { name, .. }
                | TermCapture::Scalar { name, .. }
                | TermCapture::Record { name, .. } => name.as_str(),
            };
            if name.is_empty() {
                return Err(SpaceOptSuffixError::InvalidMembership(
                    "membership capture name cannot be empty",
                ));
            }
            if non_prep_names.contains(name) {
                return Err(SpaceOptSuffixError::NameCollision(
                    "membership capture name collides with suffix fold parameter or scratch",
                ));
            }
            if !seen_mem_caps.insert(name) {
                return Err(SpaceOptSuffixError::InvalidMembership(
                    "duplicate membership capture parameter name",
                ));
            }
            if let Some(prep_cap) = prep_capture_names.get(name) {
                let compatible = match (prep_cap, cap) {
                    (
                        SpaceOptCaptureBinding::Scalar { width, .. },
                        TermCapture::Scalar { ty, .. },
                    ) => width_to_scalar(*width) == *ty,
                    (
                        SpaceOptCaptureBinding::ReadOnlyTensor { elem_width, .. },
                        TermCapture::Tensor { elem, .. },
                    ) => width_to_scalar(*elem_width) == *elem,
                    _ => false,
                };
                if !compatible {
                    return Err(SpaceOptSuffixError::NameCollision(
                        "membership capture type conflicts with prep capture of same name",
                    ));
                }
            }
        }
    }

    Ok(scratch_names)
}

pub(super) fn validate_suffix_plan(
    config: &SpaceOptSuffixConfig,
    prep_layout: &SpaceOptPrepLayout,
    target: &Target,
) -> Result<ValidatedSuffixPlan, SpaceOptSuffixError> {
    if !target.supports(Feature::Int64) {
        return Err(SpaceOptSuffixError::UnsupportedTarget(
            "suffix fold requires Feature::Int64",
        ));
    }

    let plan = config.prep_source.plan();
    if plan.tie_break != MirDeviceTieBreak::FirstDeclarationOrdinal {
        return Err(SpaceOptSuffixError::InvalidOutputBinding(
            "unsupported tie-break policy",
        ));
    }

    let proven_overflow_free = is_statically_proven_overflow_free(&config.prep_source);
    if !proven_overflow_free {
        if matches!(config.prep_source, SpaceOptPrepSource::RowResiduals { .. })
            && (plan.table_cell_width == MirDeviceIntWidth::I32
                || plan.accumulator_width == MirDeviceIntWidth::I32)
        {
            return Err(SpaceOptSuffixError::InvalidPlan(
                "RowResiduals with I32 cell or accumulator width wraps Stage 0 intermediates",
            ));
        }
        if plan.accumulator_width == MirDeviceIntWidth::I32 {
            return Err(SpaceOptSuffixError::InvalidPlan(
                "runtime-captured factor plan requires I64 accumulator_width for checked arithmetic",
            ));
        }
    }

    let address_limit = validate_prep_layout_against_plan(config, plan, prep_layout)?;

    let rank = plan.ordered_extents.len();
    if config.split_depth == 0 || config.split_depth >= rank {
        return Err(SpaceOptSuffixError::InvalidSplitDepth {
            split_depth: config.split_depth,
            rank,
        });
    }

    let prefix_count = plan.ordered_extents[..config.split_depth]
        .iter()
        .try_fold(1u64, |acc, &ext| acc.checked_mul(ext))
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
    let suffix_size = plan.ordered_extents[config.split_depth..]
        .iter()
        .try_fold(1u64, |acc, &ext| acc.checked_mul(ext))
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
    if prefix_count == 0 || suffix_size == 0 {
        return Err(SpaceOptSuffixError::EmptyCapacity);
    }
    let domain_capacity = prefix_count
        .checked_mul(suffix_size)
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;

    let Some(count_max) = unsigned_scalar_max(config.count_scalar) else {
        return Err(SpaceOptSuffixError::UnsupportedScalarType {
            role: "count_scalar",
            scalar: config.count_scalar,
        });
    };
    let Some(id_max) = unsigned_scalar_max(config.id_scalar) else {
        return Err(SpaceOptSuffixError::UnsupportedScalarType {
            role: "id_scalar",
            scalar: config.id_scalar,
        });
    };
    if prefix_count - 1 > id_max {
        return Err(SpaceOptSuffixError::UnsupportedScalarType {
            role: "id_scalar",
            scalar: config.id_scalar,
        });
    }

    if config.max_tile_len == 0
        || config.max_tile_len > u64::from(u32::MAX)
        || config.max_tile_len > count_max
        || config.max_tile_len > id_max
    {
        return Err(SpaceOptSuffixError::InvalidMaxTileLen {
            max_tile_len: config.max_tile_len,
        });
    }

    let survivor_ids_max_bytes = config
        .max_tile_len
        .checked_mul(u64::from(config.id_scalar.size_bytes()))
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
    if survivor_ids_max_bytes > address_limit {
        return Err(SpaceOptSuffixError::AddressLimitExceeded {
            required_bytes: survivor_ids_max_bytes,
            limit_bytes: address_limit,
        });
    }

    let max_total_work = config
        .max_tile_len
        .checked_mul(suffix_size)
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;

    let extra_shared = if config.scored_count_output_name.is_some() {
        8
    } else {
        0
    };
    let (workgroup_x, workgroups, combine_wg) = validate_workgroup_geometry_params(
        config.workgroup_x_override,
        config.max_workgroups,
        max_total_work,
        prep_layout.acc_scalar,
        true,
        extra_shared,
        target,
    )?;

    let w_u64 = u64::from(workgroups);
    let max_chunk_num = max_total_work
        .checked_add(w_u64 - 1)
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
    let max_chunk = max_chunk_num / w_u64;
    if w_u64
        .checked_mul(max_chunk)
        .and_then(|end| end.checked_add(u64::from(workgroup_x)))
        .is_none()
    {
        return Err(SpaceOptSuffixError::CapacityOverflow);
    }

    validate_output_contract_fields(
        &config.output_name,
        config.output_elem,
        config.output_policy,
        config.arg_coords,
        config.result_presence_name.as_deref(),
        config.fallback,
        domain_capacity,
        &plan.ordered_extents,
        plan.op,
        plan.output_binding,
        plan.proven_score_range,
        proven_overflow_free,
    )?;

    let scratch_names = validate_names_and_captures(config, prep_layout)?;
    let scratch_refs: BTreeSet<&str> = scratch_names.iter().map(String::as_str).collect();

    match (plan.membership, &config.membership) {
        (MirDeviceMembership::Unconstrained, None) => {}
        (MirDeviceMembership::Unconstrained, Some(_)) => {
            return Err(SpaceOptSuffixError::InvalidMembership(
                "unconstrained plan cannot carry a membership predicate",
            ));
        }
        (MirDeviceMembership::PredicateHelper { .. }, None) => {
            return Err(SpaceOptSuffixError::InvalidMembership(
                "predicate-guarded plan requires a membership predicate",
            ));
        }
        (MirDeviceMembership::PredicateHelper { predicate_captures }, Some(m)) => {
            let expected = usize::try_from(predicate_captures).map_err(|_| {
                SpaceOptSuffixError::InvalidMembership("predicate_captures overflow")
            })?;
            if m.captures.len() != expected {
                return Err(SpaceOptSuffixError::InvalidMembership(
                    "membership capture count does not match plan predicate_captures",
                ));
            }
            validate_membership(m, rank, &scratch_refs)?;
        }
    }

    let valid_bytes = w_u64 * 4;
    let score_bytes = w_u64 * u64::from(prep_layout.acc_scalar.size_bytes());
    let ordinal_bytes = w_u64 * 8;
    let overflow_bytes = w_u64 * 4;
    let scored_bytes = if config.scored_count_output_name.is_some() {
        w_u64 * 8
    } else {
        0
    };
    for bytes in [
        valid_bytes,
        score_bytes,
        ordinal_bytes,
        overflow_bytes,
        scored_bytes,
    ] {
        if bytes > address_limit {
            return Err(SpaceOptSuffixError::AddressLimitExceeded {
                required_bytes: bytes,
                limit_bytes: address_limit,
            });
        }
    }
    let partials_scratch_bytes = valid_bytes
        .checked_add(score_bytes)
        .and_then(|v| v.checked_add(ordinal_bytes))
        .and_then(|v| v.checked_add(overflow_bytes))
        .and_then(|v| v.checked_add(scored_bytes))
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;
    let total_scratch_bytes = prep_layout
        .padded_total_bytes
        .checked_add(partials_scratch_bytes)
        .ok_or(SpaceOptSuffixError::CapacityOverflow)?;

    if total_scratch_bytes > address_limit {
        return Err(SpaceOptSuffixError::AddressLimitExceeded {
            required_bytes: total_scratch_bytes,
            limit_bytes: address_limit,
        });
    }
    if total_scratch_bytes > config.max_scratch_bytes {
        return Err(SpaceOptSuffixError::ScratchBudgetExceeded {
            required_bytes: total_scratch_bytes,
            budget_bytes: config.max_scratch_bytes,
        });
    }

    Ok(ValidatedSuffixPlan {
        prefix_count,
        suffix_size,
        domain_capacity,
        workgroup_x,
        workgroups,
        combine_wg,
        partials_scratch_bytes,
        total_scratch_bytes,
        track_score_overflow: !proven_overflow_free,
    })
}

pub(super) fn attach_identity_extents(program: &mut Program) {
    for stage in &program.stages {
        if let Some(kernel) = stage.kernel() {
            for param in &kernel.params {
                if let radix_kir::param::Param::Extent { buffer, axis } = param
                    && program.extent_map.binding(buffer, *axis).is_none()
                {
                    program.extent_map =
                        std::mem::take(&mut program.extent_map).identity(buffer, *axis);
                }
            }
        }
    }
}

pub(super) fn validate_and_legalize_probe(
    program: &Program,
    target: &Target,
    wg_x: u32,
    combine_wg: u32,
    partials_stage_idx: usize,
    combine_stage_idx: usize,
) -> Result<(), SpaceOptSuffixError> {
    if let Err(errors) = radix_kir::validate(program, target) {
        let summary = errors
            .into_iter()
            .map(|err| err.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(SpaceOptSuffixError::KirValidation(summary));
    }

    let legal = radix_kir::legalize(program, target).map_err(|err| {
        SpaceOptSuffixError::KirValidation(format!("legalization failed: {err:?}"))
    })?;

    if wg_x > 1
        && let Some(StageWork::Kernel(partials_kernel)) = legal
            .program()
            .stages
            .get(partials_stage_idx)
            .map(|s| &s.work)
        && has_fault_before_barrier(&partials_kernel.body)
    {
        return Err(SpaceOptSuffixError::KirValidation(
            "legalized suffix_partials stage contains a fault before a workgroup barrier"
                .to_owned(),
        ));
    }
    if combine_wg > 1
        && let Some(StageWork::Kernel(combine_kernel)) = legal
            .program()
            .stages
            .get(combine_stage_idx)
            .map(|s| &s.work)
        && has_fault_before_barrier(&combine_kernel.body)
    {
        return Err(SpaceOptSuffixError::KirValidation(
            "legalized combine stage contains a fault before a workgroup barrier".to_owned(),
        ));
    }

    Ok(())
}
