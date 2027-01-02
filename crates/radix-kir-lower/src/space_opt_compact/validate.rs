//! Fail-closed validation, layout accounting, legalization checks, and
//! pre-barrier fault verification for survivor compaction.

use super::{SpaceOptCompactConfig, SpaceOptCompactError, SpaceOptCompactLayout};
use radix_kir::capability::Feature;
use radix_kir::{Program, ScalarType, Stmt, Target};
use std::collections::BTreeSet;

fn scalar_max(scalar: ScalarType) -> Option<u64> {
    match scalar {
        ScalarType::U32 => Some(u64::from(u32::MAX)),
        ScalarType::U64 => Some(u64::MAX),
        _ => None,
    }
}

fn validate_names(config: &SpaceOptCompactConfig) -> Result<(), SpaceOptCompactError> {
    if config.program_name.is_empty() {
        return Err(SpaceOptCompactError::InvalidParameterName(
            "program_name cannot be empty",
        ));
    }
    let mut names = BTreeSet::new();
    let entries = [
        (
            config.flags_input_name.as_str(),
            "flags_input_name is empty",
        ),
        (
            config.survivor_ids_output_name.as_str(),
            "survivor_ids_output_name is empty",
        ),
        (
            config.active_count_output_name.as_str(),
            "active_count_output_name is empty",
        ),
        (
            config.local_offsets_scratch_name.as_str(),
            "local_offsets_scratch_name is empty",
        ),
        (
            config.group_counts_scratch_name.as_str(),
            "group_counts_scratch_name is empty",
        ),
        (
            config.group_offsets_scratch_name.as_str(),
            "group_offsets_scratch_name is empty",
        ),
        (config.tile_len_param.as_str(), "tile_len_param is empty"),
        (
            config.prefix_offset_param.as_str(),
            "prefix_offset_param is empty",
        ),
    ];
    for (name, empty_msg) in entries {
        if name.is_empty() {
            return Err(SpaceOptCompactError::InvalidParameterName(empty_msg));
        }
        if !names.insert(name) {
            return Err(SpaceOptCompactError::InvalidParameterName(
                "duplicate buffer, scratch, or scalar parameter name",
            ));
        }
    }
    Ok(())
}

fn validate_scalars(
    config: &SpaceOptCompactConfig,
    target: &Target,
) -> Result<(), SpaceOptCompactError> {
    if scalar_max(config.count_scalar).is_none() {
        return Err(SpaceOptCompactError::UnsupportedScalarType {
            role: "count_scalar",
            scalar: config.count_scalar,
        });
    }
    if scalar_max(config.id_scalar).is_none() {
        return Err(SpaceOptCompactError::UnsupportedScalarType {
            role: "id_scalar",
            scalar: config.id_scalar,
        });
    }
    if config.count_scalar == ScalarType::U64 && !target.supports(Feature::Int64) {
        return Err(SpaceOptCompactError::UnsupportedScalarType {
            role: "count_scalar",
            scalar: config.count_scalar,
        });
    }
    if config.id_scalar == ScalarType::U64 && !target.supports(Feature::Int64) {
        return Err(SpaceOptCompactError::UnsupportedScalarType {
            role: "id_scalar",
            scalar: config.id_scalar,
        });
    }
    Ok(())
}

fn select_workgroup_x(
    config: &SpaceOptCompactConfig,
    target: &Target,
    count_bytes: u64,
) -> Result<u32, SpaceOptCompactError> {
    let wg_x = match config.workgroup_x_override {
        Some(wg) => wg,
        None if !target.supports(Feature::WorkgroupBarrier) => 1,
        None => {
            let cap = 256u32.min(target.max_workgroup);
            let mut wg = 1u32;
            while wg <= cap / 2
                && u64::from(wg * 2)
                    .checked_mul(count_bytes)
                    .is_some_and(|b| b <= target.shared_bytes)
            {
                wg *= 2;
            }
            wg
        }
    };
    if wg_x == 0 || !wg_x.is_power_of_two() || wg_x > target.max_workgroup {
        return Err(SpaceOptCompactError::InvalidWorkgroupOrGrid {
            detail: format!(
                "workgroup_x {wg_x} must be a power of two in 1..={}",
                target.max_workgroup
            ),
        });
    }
    let shared_bytes = u64::from(wg_x).checked_mul(count_bytes).ok_or_else(|| {
        SpaceOptCompactError::InvalidWorkgroupOrGrid {
            detail: "shared memory byte size overflow".to_owned(),
        }
    })?;
    if shared_bytes > target.shared_bytes {
        return Err(SpaceOptCompactError::InvalidWorkgroupOrGrid {
            detail: format!(
                "workgroup_x {wg_x} requires {shared_bytes} bytes of shared memory, exceeding target limit {}",
                target.shared_bytes
            ),
        });
    }
    Ok(wg_x)
}

pub(super) fn validate_config_and_layout(
    config: &SpaceOptCompactConfig,
    target: &Target,
) -> Result<SpaceOptCompactLayout, SpaceOptCompactError> {
    validate_names(config)?;
    validate_scalars(config, target)?;

    if config.max_tile_len == 0 {
        return Err(SpaceOptCompactError::InvalidMaxTileLen {
            max_tile_len: config.max_tile_len,
        });
    }

    let address_limit = u64::from(u32::MAX);
    let count_max = scalar_max(config.count_scalar).unwrap_or(0);
    let id_max = scalar_max(config.id_scalar).unwrap_or(0);

    if config.max_tile_len > count_max {
        return Err(SpaceOptCompactError::CounterLimitExceeded {
            max_tile_len: config.max_tile_len,
            limit: count_max,
        });
    }
    if config.max_tile_len > id_max {
        return Err(SpaceOptCompactError::CounterLimitExceeded {
            max_tile_len: config.max_tile_len,
            limit: id_max,
        });
    }
    if let Some(limit) = config.counter_limit
        && (limit == 0 || config.max_tile_len > limit)
    {
        return Err(SpaceOptCompactError::CounterLimitExceeded {
            max_tile_len: config.max_tile_len,
            limit,
        });
    }
    if config.max_tile_len > address_limit {
        return Err(SpaceOptCompactError::AddressLimitExceeded {
            required_bytes: config.max_tile_len,
            limit_bytes: address_limit,
        });
    }

    let count_bytes = u64::from(config.count_scalar.size_bytes());
    let id_bytes = u64::from(config.id_scalar.size_bytes());
    let wg_x = select_workgroup_x(config, target, count_bytes)?;
    let num_groups = config.max_tile_len.div_ceil(u64::from(wg_x));
    if num_groups == 0 || num_groups > target.max_grid[0] {
        return Err(SpaceOptCompactError::InvalidWorkgroupOrGrid {
            detail: format!(
                "num_groups {num_groups} exceeds target max_grid[0] {}",
                target.max_grid[0]
            ),
        });
    }
    if num_groups > u64::from(u32::MAX) {
        return Err(SpaceOptCompactError::AddressLimitExceeded {
            required_bytes: num_groups,
            limit_bytes: address_limit,
        });
    }

    let local_offsets_cells = config.max_tile_len;
    let group_counts_cells = num_groups;
    let group_offsets_cells = num_groups;

    let checked_bytes = |cells: u64, elem_bytes: u64| -> Result<u64, SpaceOptCompactError> {
        let bytes =
            cells
                .checked_mul(elem_bytes)
                .ok_or(SpaceOptCompactError::AddressLimitExceeded {
                    required_bytes: u64::MAX,
                    limit_bytes: address_limit,
                })?;
        if bytes > address_limit {
            return Err(SpaceOptCompactError::AddressLimitExceeded {
                required_bytes: bytes,
                limit_bytes: address_limit,
            });
        }
        Ok(bytes)
    };

    let local_offsets_bytes = checked_bytes(local_offsets_cells, count_bytes)?;
    let group_counts_bytes = checked_bytes(group_counts_cells, count_bytes)?;
    let group_offsets_bytes = checked_bytes(group_offsets_cells, count_bytes)?;
    let survivor_ids_max_bytes = checked_bytes(config.max_tile_len, id_bytes)?;
    let active_count_bytes = count_bytes;

    let total_scratch_bytes = local_offsets_bytes
        .checked_add(group_counts_bytes)
        .and_then(|v| v.checked_add(group_offsets_bytes))
        .ok_or(SpaceOptCompactError::AddressLimitExceeded {
            required_bytes: u64::MAX,
            limit_bytes: address_limit,
        })?;
    if total_scratch_bytes > address_limit {
        return Err(SpaceOptCompactError::AddressLimitExceeded {
            required_bytes: total_scratch_bytes,
            limit_bytes: address_limit,
        });
    }
    if total_scratch_bytes > config.max_scratch_bytes {
        return Err(SpaceOptCompactError::ScratchBudgetExceeded {
            required_bytes: total_scratch_bytes,
            budget_bytes: config.max_scratch_bytes,
        });
    }

    let shared_memory_bytes = if wg_x > 1 && target.supports(Feature::WorkgroupBarrier) {
        u64::from(wg_x) * count_bytes
    } else {
        0
    };

    Ok(SpaceOptCompactLayout {
        max_tile_len: config.max_tile_len,
        count_scalar: config.count_scalar,
        id_scalar: config.id_scalar,
        workgroup_x: wg_x,
        num_groups,
        alignment_bytes: count_bytes,
        flags_input_name: config.flags_input_name.clone(),
        survivor_ids_output_name: config.survivor_ids_output_name.clone(),
        active_count_output_name: config.active_count_output_name.clone(),
        local_offsets_scratch_name: config.local_offsets_scratch_name.clone(),
        group_counts_scratch_name: config.group_counts_scratch_name.clone(),
        group_offsets_scratch_name: config.group_offsets_scratch_name.clone(),
        tile_len_param: config.tile_len_param.clone(),
        prefix_offset_param: config.prefix_offset_param.clone(),
        local_offsets_cells,
        local_offsets_bytes,
        group_counts_cells,
        group_counts_bytes,
        group_offsets_cells,
        group_offsets_bytes,
        total_scratch_bytes,
        survivor_ids_max_bytes,
        active_count_bytes,
        shared_memory_bytes,
    })
}

fn block_contains_barrier(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Barrier => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_contains_barrier(then_block) || block_contains_barrier(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_contains_barrier(body),
        _ => false,
    })
}

fn block_contains_fault(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_contains_fault(then_block) || block_contains_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_contains_fault(body),
        _ => false,
    })
}

fn has_fault_before_barrier(block: &[Stmt]) -> bool {
    let Some(last_barrier_idx) = block.iter().rposition(|stmt| match stmt {
        Stmt::Barrier => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_contains_barrier(then_block) || block_contains_barrier(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_contains_barrier(body),
        _ => false,
    }) else {
        return false;
    };

    for (idx, stmt) in block.iter().enumerate() {
        if idx > last_barrier_idx {
            break;
        }
        match stmt {
            Stmt::Barrier => {}
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if idx < last_barrier_idx {
                    if block_contains_fault(then_block) || block_contains_fault(else_block) {
                        return true;
                    }
                } else if has_fault_before_barrier(then_block)
                    || has_fault_before_barrier(else_block)
                {
                    return true;
                }
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                if block_contains_barrier(body) {
                    if block_contains_fault(body) {
                        return true;
                    }
                } else if block_contains_fault(body) {
                    return true;
                }
            }
            Stmt::Fault(_) => return true,
            _ => {}
        }
    }
    false
}

pub(super) fn validate_and_legalize_program(
    program: &Program,
    target: &Target,
    workgroup_x: u32,
) -> Result<(), SpaceOptCompactError> {
    if let Err(errors) = radix_kir::validate(program, target) {
        let summary = errors
            .into_iter()
            .map(|err| err.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(SpaceOptCompactError::KirValidation(summary));
    }
    let legal = radix_kir::legalize(program, target)
        .map_err(|err| SpaceOptCompactError::KirValidation(format!("legalize failed: {err:?}")))?;

    if workgroup_x > 1
        && target.supports(Feature::WorkgroupBarrier)
        && let Some(local_scan) = legal.program().stages.first().and_then(|s| s.kernel())
        && (!block_contains_barrier(&local_scan.body) || has_fault_before_barrier(&local_scan.body))
    {
        return Err(SpaceOptCompactError::PreBarrierFault {
            stage: local_scan.name.clone(),
        });
    }
    Ok(())
}
