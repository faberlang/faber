//! Validated, reusable, bounded integer-only KIR survivor-compaction stages
//! (`#3103`).
//!
//! Converts a tile of `u32` live survivor flags (for example `survivor_flags`
//! produced by [`crate::space_opt_bounds`]) into a compacted list of original
//! global prefix IDs (`survivor_ids`) and an exact active count
//! (`active_count`), completely independent of any scoring function:
//! 1. `<program_name>.local_scan` — cooperative per-workgroup exclusive integer
//!    prefix scan over bounded `eff_tile_len = min(tile_len, max_tile_len)`,
//!    writing `compact_local_offsets[idx]` and `compact_group_counts[gx]`.
//! 2. `<program_name>.group_offsets` — barrier-free ascending integer scan over
//!    `0..num_groups`, writing `compact_group_offsets[g]` and `active_count[0]`.
//! 3. `<program_name>.scatter` — barrier-free scatter of active lanes (`flags[idx] != 0`)
//!    with checked overflow-safe `prefix_offset + idx` into
//!    `survivor_ids[group_offsets[gx] + local_offsets[idx]]`.

mod emit;
mod validate;

use emit::{emit_group_offsets_stage, emit_local_scan_stage, emit_scatter_stage};
use radix_kir::build::ProgramBuilder;
use radix_kir::{
    Determinism, KernelTier, Program, ScalarType, Scratch, ScratchInit, Size, Stage, Target,
};
use std::fmt;
use validate::{validate_and_legalize_program, validate_config_and_layout};

/// Structured fail-closed error returned when validating or lowering survivor
/// compaction stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptCompactError {
    /// `max_tile_len` is zero.
    InvalidMaxTileLen { max_tile_len: u64 },
    /// Counter or ID scalar type is non-integer, narrow, or unsupported on target.
    UnsupportedScalarType {
        role: &'static str,
        scalar: ScalarType,
    },
    /// `max_tile_len` exceeds configured `counter_limit` or scalar integer range.
    CounterLimitExceeded { max_tile_len: u64, limit: u64 },
    /// Required compaction scratch bytes exceed `max_scratch_bytes`.
    ScratchBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
    /// Scratch or destination buffer size exceeds the addressable byte limit.
    AddressLimitExceeded {
        required_bytes: u64,
        limit_bytes: u64,
    },
    /// Workgroup X width is not a power of two, exceeds target workgroup/shared
    /// memory limits, or yields an out-of-range grid dimension.
    InvalidWorkgroupOrGrid { detail: String },
    /// Program, buffer, scratch, or scalar parameter name is empty or collides.
    InvalidParameterName(&'static str),
    /// Legalized `local_scan` contains a `Stmt::Fault` prior to a `Stmt::Barrier`.
    PreBarrierFault { stage: String },
    /// KIR validation or legalization rejected the constructed stage or program.
    KirValidation(String),
}

impl fmt::Display for SpaceOptCompactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaxTileLen { max_tile_len } => {
                write!(f, "invalid max_tile_len {max_tile_len} (must be >= 1)")
            }
            Self::UnsupportedScalarType { role, scalar } => {
                write!(
                    f,
                    "unsupported {role} scalar type {scalar:?} (must be U32 or target-supported U64)"
                )
            }
            Self::CounterLimitExceeded {
                max_tile_len,
                limit,
            } => {
                write!(
                    f,
                    "max_tile_len {max_tile_len} exceeds counter/ID limit {limit}"
                )
            }
            Self::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "compaction scratch requires {required_bytes} bytes, exceeding budget {budget_bytes} bytes"
            ),
            Self::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "compaction buffer/scratch requires {required_bytes} bytes, exceeding address limit {limit_bytes} bytes"
            ),
            Self::InvalidWorkgroupOrGrid { detail } => {
                write!(f, "invalid compaction launch geometry: {detail}")
            }
            Self::InvalidParameterName(msg) => {
                write!(f, "invalid compaction parameter name: {msg}")
            }
            Self::PreBarrierFault { stage } => {
                write!(
                    f,
                    "legalized stage `{stage}` emits a fault before a workgroup barrier"
                )
            }
            Self::KirValidation(msg) => write!(f, "KIR validation failed: {msg}"),
        }
    }
}

impl std::error::Error for SpaceOptCompactError {}

/// Configuration for building bounded integer-only survivor-compaction stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptCompactConfig {
    /// Logical KIR program name (stages are `<program_name>.local_scan`, etc.).
    pub program_name: String,
    /// Worst-case admitted tile length sizing scratch and output buffers (`>= 1`).
    pub max_tile_len: u64,
    /// Integer counter scalar type (`U32` or `U64`).
    pub count_scalar: ScalarType,
    /// Integer global ID scalar type (`U32` or `U64`).
    pub id_scalar: ScalarType,
    /// Maximum byte budget for `local_offsets + group_counts + group_offsets` scratch.
    pub max_scratch_bytes: u64,
    /// Read-only `u32` input buffer name (`len >= max_tile_len`).
    pub flags_input_name: String,
    /// Writable `id_scalar` output buffer name (`len >= max_tile_len`).
    pub survivor_ids_output_name: String,
    /// Writable `count_scalar` 1-element output buffer receiving exact active count.
    pub active_count_output_name: String,
    /// Program-owned scratch name for per-lane exclusive local offsets (`max_tile_len` cells).
    pub local_offsets_scratch_name: String,
    /// Program-owned scratch name for per-workgroup active counts (`num_groups` cells).
    pub group_counts_scratch_name: String,
    /// Program-owned scratch name for per-workgroup exclusive base offsets (`num_groups` cells).
    pub group_offsets_scratch_name: String,
    /// Runtime scalar parameter name (`count_scalar`) for logical tile length (`0..=max_tile_len`).
    pub tile_len_param: String,
    /// Runtime scalar parameter name (`id_scalar`) for global starting prefix ID of this tile.
    pub prefix_offset_param: String,
    /// Optional power-of-two workgroup X width override.
    pub workgroup_x_override: Option<u32>,
    /// Optional explicit upper bound on `max_tile_len` counter capacity.
    pub counter_limit: Option<u64>,
    /// Kernel numeric tier.
    pub tier: KernelTier,
    /// Program determinism guarantee.
    pub determinism: Determinism,
}

impl SpaceOptCompactConfig {
    /// Construct a configuration with standard parameter and scratch names
    /// (`U32` counters and `U64` global prefix IDs).
    #[must_use]
    pub fn new(program_name: impl Into<String>, max_tile_len: u64, max_scratch_bytes: u64) -> Self {
        Self {
            program_name: program_name.into(),
            max_tile_len,
            count_scalar: ScalarType::U32,
            id_scalar: ScalarType::U64,
            max_scratch_bytes,
            flags_input_name: "survivor_flags".to_owned(),
            survivor_ids_output_name: "survivor_ids".to_owned(),
            active_count_output_name: "active_count".to_owned(),
            local_offsets_scratch_name: "compact_local_offsets".to_owned(),
            group_counts_scratch_name: "compact_group_counts".to_owned(),
            group_offsets_scratch_name: "compact_group_offsets".to_owned(),
            tile_len_param: "tile_len".to_owned(),
            prefix_offset_param: "prefix_offset".to_owned(),
            workgroup_x_override: None,
            counter_limit: None,
            tier: KernelTier::Default,
            determinism: Determinism::Deterministic,
        }
    }
}

/// Validated scratch geometry, launch configuration, and byte accounting for
/// survivor compaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptCompactLayout {
    pub max_tile_len: u64,
    pub count_scalar: ScalarType,
    pub id_scalar: ScalarType,
    pub workgroup_x: u32,
    pub num_groups: u64,
    pub alignment_bytes: u64,
    pub flags_input_name: String,
    pub survivor_ids_output_name: String,
    pub active_count_output_name: String,
    pub local_offsets_scratch_name: String,
    pub group_counts_scratch_name: String,
    pub group_offsets_scratch_name: String,
    pub tile_len_param: String,
    pub prefix_offset_param: String,
    pub local_offsets_cells: u64,
    pub local_offsets_bytes: u64,
    pub group_counts_cells: u64,
    pub group_counts_bytes: u64,
    pub group_offsets_cells: u64,
    pub group_offsets_bytes: u64,
    pub total_scratch_bytes: u64,
    pub survivor_ids_max_bytes: u64,
    pub active_count_bytes: u64,
    pub shared_memory_bytes: u64,
}

/// Reusable KIR stages and scratch declarations for survivor compaction.
#[derive(Debug, Clone)]
pub struct SpaceOptCompactStages {
    pub local_offsets_scratch: Scratch,
    pub group_counts_scratch: Scratch,
    pub group_offsets_scratch: Scratch,
    pub local_scan_stage: Stage,
    pub group_offsets_stage: Stage,
    pub scatter_stage: Stage,
    pub layout: SpaceOptCompactLayout,
}

impl SpaceOptCompactStages {
    /// Assemble, validate, legalize, and verify a standalone [`Program`]
    /// executing `local_scan`, `group_offsets`, and `scatter`.
    ///
    /// # Errors
    ///
    /// Returns [`SpaceOptCompactError`] if KIR validation, legalization, or
    /// pre-barrier fault verification fails.
    pub fn into_program(
        self,
        config: &SpaceOptCompactConfig,
        target: &Target,
    ) -> Result<(Program, SpaceOptCompactLayout), SpaceOptCompactError> {
        let mut builder = ProgramBuilder::new(&config.program_name, target, config.tier);
        builder.determinism(config.determinism);
        for scratch in [
            self.local_offsets_scratch,
            self.group_counts_scratch,
            self.group_offsets_scratch,
        ] {
            builder.scratch(&scratch.name, scratch.elem, scratch.len, scratch.init);
        }
        let mut program = builder.build();
        program.stages.push(self.local_scan_stage);
        program.stages.push(self.group_offsets_stage);
        program.stages.push(self.scatter_stage);
        validate_and_legalize_program(&program, target, self.layout.workgroup_x)?;
        Ok((program, self.layout))
    }
}

/// Build and validate the three reusable KIR compaction stages and their
/// bounded integer scratch declarations.
///
/// # Errors
///
/// Returns [`SpaceOptCompactError`] when tile bounds, scalar widths, budgets,
/// launch geometry, names, KIR validation, legalization, or pre-barrier fault
/// checks fail.
pub fn build_survivor_compaction_stages(
    config: &SpaceOptCompactConfig,
    target: &Target,
) -> Result<SpaceOptCompactStages, SpaceOptCompactError> {
    let layout = validate_config_and_layout(config, target)?;

    let count_ty = radix_kir::Type::Scalar(layout.count_scalar);
    let local_offsets_scratch = Scratch {
        name: layout.local_offsets_scratch_name.clone(),
        elem: count_ty.clone(),
        len: Size::lit(layout.local_offsets_cells),
        init: ScratchInit::Undefined,
    };
    let group_counts_scratch = Scratch {
        name: layout.group_counts_scratch_name.clone(),
        elem: count_ty.clone(),
        len: Size::lit(layout.group_counts_cells),
        init: ScratchInit::Undefined,
    };
    let group_offsets_scratch = Scratch {
        name: layout.group_offsets_scratch_name.clone(),
        elem: count_ty,
        len: Size::lit(layout.group_offsets_cells),
        init: ScratchInit::Undefined,
    };

    let local_scan_stage = emit_local_scan_stage(config, &layout, target);
    let group_offsets_stage = emit_group_offsets_stage(config, &layout);
    let scatter_stage = emit_scatter_stage(config, &layout);

    let mut probe_builder = ProgramBuilder::new(&config.program_name, target, config.tier);
    probe_builder.determinism(config.determinism);
    for scratch in [
        &local_offsets_scratch,
        &group_counts_scratch,
        &group_offsets_scratch,
    ] {
        probe_builder.scratch(
            &scratch.name,
            scratch.elem.clone(),
            scratch.len.clone(),
            scratch.init,
        );
    }
    let mut probe_program = probe_builder.build();
    probe_program.stages.push(local_scan_stage.clone());
    probe_program.stages.push(group_offsets_stage.clone());
    probe_program.stages.push(scatter_stage.clone());
    validate_and_legalize_program(&probe_program, target, layout.workgroup_x)?;

    Ok(SpaceOptCompactStages {
        local_offsets_scratch,
        group_counts_scratch,
        group_offsets_scratch,
        local_scan_stage,
        group_offsets_stage,
        scatter_stage,
        layout,
    })
}

/// Build and validate a complete standalone [`Program`] executing
/// `local_scan`, `group_offsets`, and `scatter`.
///
/// # Errors
///
/// Returns [`SpaceOptCompactError`] when validation, legalization, or emission
/// checks fail.
pub fn build_survivor_compaction_program(
    config: &SpaceOptCompactConfig,
    target: &Target,
) -> Result<(Program, SpaceOptCompactLayout), SpaceOptCompactError> {
    let stages = build_survivor_compaction_stages(config, target)?;
    stages.into_program(config, target)
}
