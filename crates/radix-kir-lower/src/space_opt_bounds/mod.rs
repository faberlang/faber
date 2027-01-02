//! Validated, reusable KIR stages for conservative Phase 4.2 integer prefix
//! bounds and survivor flags on device (`#3102`).
//!
//! Composes with [`crate::space_opt_prep`] to:
//! 1. Prepare the factor table (`<name>.prep`).
//! 2. Precompute directional row extrema for present free-free pairs `(i, j)`
//!    with `split_depth <= i < j < rank` (`<name>.row_extrema`), when present.
//! 3. Evaluate conservative prefix bounds over a bounded tile of `tile_len`
//!    prefixes starting at `prefix_offset`, setting `survivor_flags[slot]` to
//!    `1` when the prefix is retained (or `incumbent_valid == 0`) and `0` when
//!    strictly eliminated or in the out-of-domain tail (`<name>.prefix_bounds`).

mod emit;
mod validate;

use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepError, SpaceOptPrepLayout, SpaceOptPrepSource,
    build_factor_prep_stage,
};
use emit::{emit_prefix_bounds_stage, emit_row_extrema_stage};
use radix_kir::build::ProgramBuilder;
use radix_kir::capability::Feature;
use radix_kir::{Program, ScalarType, Scratch, ScratchInit, Size, Stage, Target};
use radix_mir::MirDeviceIntWidth;
use std::fmt;
use validate::{
    ValidatedBoundsPlan, select_workgroup_x, validate_bounds_plan, validate_prefix_bounds_names,
    validate_prep_for_bounds,
};

/// Structured fail-closed error returned when validating or lowering
/// device prefix-bound stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptBoundsError {
    /// Underlying factor-table preparation validation or emission failed.
    Prep(SpaceOptPrepError),
    /// `split_depth` violates `1 <= split_depth < rank`.
    InvalidSplitDepth { split_depth: usize, rank: usize },
    /// `tile_len` is zero or exceeds the 32-bit device tile limit.
    InvalidTileLen { tile_len: u64 },
    /// Suffix `ordered_extents[split_depth..]` is empty or overflows.
    EmptySuffix { split_depth: usize, rank: usize },
    /// Masked/hole space dense reads require explicit `allow_masked_dense_table_reads`.
    MaskedReadRequiresGuard,
    /// Integer width, `device_max_bits`, or conservative `i128` prefix-bound
    /// intermediate interval arithmetic overflows or exceeds bounds.
    UnsupportedWidthOrOverflow { detail: &'static str },
    /// Combined `factor_table + row_extrema + flags + bounds` bytes exceed budget.
    ScratchBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
    /// Buffer or scratch address space exceeds the addressable limit.
    AddressLimitExceeded {
        required_bytes: u64,
        limit_bytes: u64,
    },
    /// Output or scalar parameter name is empty or collides.
    InvalidParameterName(&'static str),
    /// KIR validation rejected the constructed stage or program.
    KirValidation(String),
}

impl fmt::Display for SpaceOptBoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prep(err) => write!(f, "factor prep validation failed: {err}"),
            Self::InvalidSplitDepth { split_depth, rank } => {
                write!(f, "invalid split_depth {split_depth} for rank {rank}")
            }
            Self::InvalidTileLen { tile_len } => {
                write!(f, "invalid tile_len {tile_len} (must be in 1..=u32::MAX)")
            }
            Self::EmptySuffix { split_depth, rank } => {
                write!(f, "empty suffix for split_depth {split_depth} of rank {rank}")
            }
            Self::MaskedReadRequiresGuard => f.write_str(
                "masked/predicate-filtered space cannot read dense factor tables without allow_masked_dense_table_reads",
            ),
            Self::UnsupportedWidthOrOverflow { detail } => {
                write!(f, "unsupported width or prefix-bound overflow: {detail}")
            }
            Self::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "prefix-bounds workspace requires {required_bytes} bytes, exceeding budget {budget_bytes} bytes"
            ),
            Self::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "prefix-bounds workspace requires {required_bytes} bytes, exceeding address limit {limit_bytes} bytes"
            ),
            Self::InvalidParameterName(msg) => {
                write!(f, "invalid prefix-bounds parameter name: {msg}")
            }
            Self::KirValidation(msg) => write!(f, "KIR validation failed: {msg}"),
        }
    }
}

impl std::error::Error for SpaceOptBoundsError {}

impl From<SpaceOptPrepError> for SpaceOptBoundsError {
    fn from(value: SpaceOptPrepError) -> Self {
        match value {
            SpaceOptPrepError::UnsupportedWidth { detail } => {
                Self::UnsupportedWidthOrOverflow { detail }
            }
            SpaceOptPrepError::ArithmeticOverflow => Self::UnsupportedWidthOrOverflow {
                detail: "arithmetic overflow in factor plan",
            },
            SpaceOptPrepError::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => Self::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            },
            SpaceOptPrepError::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            } => Self::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            },
            other => Self::Prep(other),
        }
    }
}

/// Source of the optional feasible incumbent `(valid, score)` checked against
/// conservative prefix bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptBoundsIncumbentSource {
    /// Scalar kernel parameters (`U32`, `acc_scalar`).
    ScalarParams {
        valid_param: String,
        score_param: String,
    },
    /// 1-element read-only device buffers (`U32`, `acc_scalar`).
    Buffers {
        valid_buf: String,
        score_buf: String,
    },
}

/// Configuration for building device prefix-bound and survivor-flag stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptPrefixBoundsConfig {
    /// Factor-table preparation source recipe.
    pub prep_source: SpaceOptPrepSource,
    /// Factor-table preparation stage configuration.
    pub prep_config: SpaceOptPrepConfig,
    /// Number of fixed prefix axes (`1 <= split_depth < rank`).
    pub split_depth: usize,
    /// Bounded number of prefixes evaluated per tile launch (`1..=u32::MAX`).
    pub tile_len: u64,
    /// Combined workspace budget covering `factor_table + row_extrema + flags + optional bounds`.
    pub max_scratch_bytes: u64,
    /// Program-owned scratch buffer name for precomputed free-free row extrema.
    pub row_extrema_scratch_name: String,
    /// Writable `u32` buffer name of length `tile_len` receiving `1` (keep) or `0` (prune/tail).
    pub flags_output_name: String,
    /// Optional writable `acc_scalar` buffer name of length `tile_len` recording exact bounds.
    pub bounds_output_name: Option<String>,
    /// Scalar parameter name (`u64` or `u32`) holding the starting global prefix ID of the tile.
    pub prefix_offset_param: String,
    /// Scalar parameter name (`u32`) indicating seed availability (`0` = absent, `1` = valid).
    pub incumbent_valid_param: String,
    /// Scalar parameter name (`acc_scalar`) holding the feasible incumbent score.
    pub incumbent_score_param: String,
    /// Optional 1-element read-only device buffers `(valid_buf, score_buf)` replacing scalar params.
    pub incumbent_buffers: Option<(String, String)>,
    /// Explicit authorization when reading dense factor tables for masked/hole spaces.
    pub allow_masked_dense_table_reads: bool,
    /// Optional power-of-two workgroup X width override for row-extrema and prefix-bounds stages.
    pub workgroup_x_override: Option<u32>,
}

impl SpaceOptPrefixBoundsConfig {
    /// Construct a configuration with standard parameter and scratch names.
    #[must_use]
    pub fn new(
        prep_source: SpaceOptPrepSource,
        prep_config: SpaceOptPrepConfig,
        split_depth: usize,
        tile_len: u64,
        max_scratch_bytes: u64,
    ) -> Self {
        Self {
            prep_source,
            prep_config,
            split_depth,
            tile_len,
            max_scratch_bytes,
            row_extrema_scratch_name: "row_extrema".to_owned(),
            flags_output_name: "survivor_flags".to_owned(),
            bounds_output_name: None,
            prefix_offset_param: "prefix_offset".to_owned(),
            incumbent_valid_param: "incumbent_valid".to_owned(),
            incumbent_score_param: "incumbent_score".to_owned(),
            incumbent_buffers: None,
            allow_masked_dense_table_reads: false,
            workgroup_x_override: None,
        }
    }

    /// Resolve the active incumbent source (`Buffers` when `incumbent_buffers` is `Some`,
    /// otherwise `ScalarParams`).
    #[must_use]
    pub fn incumbent_source(&self) -> SpaceOptBoundsIncumbentSource {
        match &self.incumbent_buffers {
            Some((valid_buf, score_buf)) => SpaceOptBoundsIncumbentSource::Buffers {
                valid_buf: valid_buf.clone(),
                score_buf: score_buf.clone(),
            },
            None => SpaceOptBoundsIncumbentSource::ScalarParams {
                valid_param: self.incumbent_valid_param.clone(),
                score_param: self.incumbent_score_param.clone(),
            },
        }
    }
}

/// Scratch geometry for one precomputed free-free pair `(left_axis, right_axis)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptRowExtremaSlice {
    pub left_axis: u32,
    pub right_axis: u32,
    pub left_extent: u64,
    pub right_extent: u64,
    pub pair_offset_cells: u64,
    pub row_extrema_offset_cells: u64,
}

/// Validated layout, launch geometry, and byte accounting for prefix-bound stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptBoundsLayout {
    pub prep_layout: SpaceOptPrepLayout,
    pub split_depth: usize,
    pub total_prefixes: u64,
    pub suffix_size: u64,
    pub tile_len: u64,
    pub cell_scalar: ScalarType,
    pub acc_scalar: ScalarType,
    pub index_scalar: ScalarType,
    pub row_extrema_scratch_name: String,
    pub row_extrema_cells: u64,
    pub row_extrema_bytes: u64,
    pub row_extrema_slices: Vec<SpaceOptRowExtremaSlice>,
    pub flags_output_name: String,
    pub flags_bytes: u64,
    pub bounds_output_name: Option<String>,
    pub bounds_bytes: u64,
    pub total_scratch_bytes: u64,
    pub row_extrema_workgroup_x: Option<u32>,
    pub row_extrema_grid_x: Option<u64>,
    pub prefix_bounds_workgroup_x: u32,
    pub prefix_bounds_grid_x: u64,
}

/// Reusable KIR stages and scratch declarations for multi-stage composition.
#[derive(Debug, Clone)]
pub struct SpaceOptBoundsStages {
    pub factor_scratch: Scratch,
    pub prep_stage: Stage,
    pub row_extrema_scratch: Option<Scratch>,
    pub row_extrema_stage: Option<Stage>,
    pub prefix_bounds_stage: Stage,
    pub layout: SpaceOptBoundsLayout,
}

impl SpaceOptBoundsStages {
    /// Assemble and validate a standalone [`Program`] running `prep`, optional
    /// `row_extrema`, and `prefix_bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`SpaceOptBoundsError::KirValidation`] if target validation rejects
    /// the assembled program.
    pub fn into_program(
        self,
        config: &SpaceOptPrefixBoundsConfig,
        target: &Target,
    ) -> Result<(Program, SpaceOptBoundsLayout), SpaceOptBoundsError> {
        let mut builder = ProgramBuilder::new(
            &config.prep_config.program_name,
            target,
            config.prep_config.tier,
        );
        builder.determinism(config.prep_config.determinism);
        builder.scratch(
            &self.factor_scratch.name,
            self.factor_scratch.elem,
            self.factor_scratch.len,
            self.factor_scratch.init,
        );
        if let Some(re_scratch) = self.row_extrema_scratch {
            builder.scratch(
                &re_scratch.name,
                re_scratch.elem,
                re_scratch.len,
                re_scratch.init,
            );
        }
        let mut program = builder.build();
        program.stages.push(self.prep_stage);
        if let Some(re_stage) = self.row_extrema_stage {
            program.stages.push(re_stage);
        }
        program.stages.push(self.prefix_bounds_stage);
        validate_program(&program, target)?;
        Ok((program, self.layout))
    }
}

pub(super) const fn width_to_scalar(width: MirDeviceIntWidth) -> ScalarType {
    match width {
        MirDeviceIntWidth::I32 => ScalarType::I32,
        MirDeviceIntWidth::I64 => ScalarType::I64,
    }
}

fn validate_program(program: &Program, target: &Target) -> Result<(), SpaceOptBoundsError> {
    if let Err(errors) = radix_kir::validate(program, target) {
        let summary = errors
            .into_iter()
            .map(|err| err.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(SpaceOptBoundsError::KirValidation(summary));
    }
    Ok(())
}

/// Build and validate only the downstream `row_extrema` (when free-free pairs exist)
/// and `prefix_bounds` stages against a pre-validated [`SpaceOptPrepLayout`].
///
/// Intended for multi-stage composition in downstream search/prune pipelines
/// that already constructed the factor preparation stage.
///
/// # Errors
///
/// Returns [`SpaceOptBoundsError`] when split depth, masked-read safety,
/// intermediate overflow proof, parameter naming, scratch budget, or KIR
/// validation fails.
pub fn build_row_extrema_and_prefix_bounds_stages(
    config: &SpaceOptPrefixBoundsConfig,
    prep_layout: &SpaceOptPrepLayout,
    target: &Target,
) -> Result<(Option<Scratch>, Option<Stage>, Stage, SpaceOptBoundsLayout), SpaceOptBoundsError> {
    let plan = config.prep_source.plan();
    validate_prefix_bounds_names(config, prep_layout)?;
    let validated = validate_bounds_plan(config, plan, prep_layout, target)?;

    let wg_x = select_workgroup_x(config, target)?;
    let index_scalar = if target.supports(Feature::Int64) {
        ScalarType::U64
    } else {
        ScalarType::U32
    };
    let cell_scalar = prep_layout.cell_scalar;
    let acc_scalar = prep_layout.acc_scalar;

    let (row_extrema_scratch, row_extrema_stage, row_extrema_grid_x) =
        if validated.row_extrema_slices.is_empty() {
            (None, None, None)
        } else {
            let re_grid_x = validated.row_extrema_cells.div_ceil(u64::from(wg_x));
            if re_grid_x == 0 || re_grid_x > target.max_grid[0] {
                return Err(SpaceOptBoundsError::KirValidation(format!(
                    "row_extrema grid_x {re_grid_x} exceeds target max_grid[0] {}",
                    target.max_grid[0]
                )));
            }
            let scratch = Scratch {
                name: config.row_extrema_scratch_name.clone(),
                elem: radix_kir::Type::Scalar(cell_scalar),
                len: Size::lit(validated.row_extrema_cells),
                init: ScratchInit::Undefined,
            };
            let stage = emit_row_extrema_stage(
                config,
                plan,
                prep_layout,
                &validated,
                cell_scalar,
                index_scalar,
                wg_x,
                re_grid_x,
            );
            (Some(scratch), Some(stage), Some(re_grid_x))
        };

    let prefix_bounds_grid_x = config.tile_len.div_ceil(u64::from(wg_x));
    if prefix_bounds_grid_x == 0 || prefix_bounds_grid_x > target.max_grid[0] {
        return Err(SpaceOptBoundsError::KirValidation(format!(
            "prefix_bounds grid_x {prefix_bounds_grid_x} exceeds target max_grid[0] {}",
            target.max_grid[0]
        )));
    }

    let prefix_bounds_stage = emit_prefix_bounds_stage(
        config,
        plan,
        prep_layout,
        &validated,
        cell_scalar,
        acc_scalar,
        index_scalar,
        wg_x,
        prefix_bounds_grid_x,
    );

    let layout = build_layout(
        config,
        prep_layout,
        &validated,
        index_scalar,
        wg_x,
        row_extrema_grid_x,
        prefix_bounds_grid_x,
    );

    let mut probe = ProgramBuilder::new(
        &config.prep_config.program_name,
        target,
        config.prep_config.tier,
    );
    probe.determinism(config.prep_config.determinism);
    probe.scratch(
        &prep_layout.scratch_name,
        radix_kir::Type::Scalar(cell_scalar),
        Size::lit(prep_layout.logical_cell_count),
        ScratchInit::Undefined,
    );
    if let Some(re_scratch) = &row_extrema_scratch {
        probe.scratch(
            &re_scratch.name,
            re_scratch.elem.clone(),
            re_scratch.len.clone(),
            re_scratch.init,
        );
    }
    let mut probe_program = probe.build();
    if let Some(re_stage) = &row_extrema_stage {
        probe_program.stages.push(re_stage.clone());
    }
    probe_program.stages.push(prefix_bounds_stage.clone());
    validate_program(&probe_program, target)?;

    Ok((
        row_extrema_scratch,
        row_extrema_stage,
        prefix_bounds_stage,
        layout,
    ))
}

fn build_layout(
    config: &SpaceOptPrefixBoundsConfig,
    prep_layout: &SpaceOptPrepLayout,
    validated: &ValidatedBoundsPlan,
    index_scalar: ScalarType,
    wg_x: u32,
    row_extrema_grid_x: Option<u64>,
    prefix_bounds_grid_x: u64,
) -> SpaceOptBoundsLayout {
    SpaceOptBoundsLayout {
        prep_layout: prep_layout.clone(),
        split_depth: config.split_depth,
        total_prefixes: validated.total_prefixes,
        suffix_size: validated.suffix_size,
        tile_len: config.tile_len,
        cell_scalar: prep_layout.cell_scalar,
        acc_scalar: prep_layout.acc_scalar,
        index_scalar,
        row_extrema_scratch_name: config.row_extrema_scratch_name.clone(),
        row_extrema_cells: validated.row_extrema_cells,
        row_extrema_bytes: validated.row_extrema_bytes,
        row_extrema_slices: validated.row_extrema_slices.clone(),
        flags_output_name: config.flags_output_name.clone(),
        flags_bytes: validated.flags_bytes,
        bounds_output_name: config.bounds_output_name.clone(),
        bounds_bytes: validated.bounds_bytes,
        total_scratch_bytes: validated.total_scratch_bytes,
        row_extrema_workgroup_x: row_extrema_grid_x.map(|_| wg_x),
        row_extrema_grid_x,
        prefix_bounds_workgroup_x: wg_x,
        prefix_bounds_grid_x,
    }
}

/// Build and validate all reusable KIR stages (`prep`, optional `row_extrema`,
/// and `prefix_bounds`) together with their scratch declarations.
///
/// # Errors
///
/// Returns [`SpaceOptBoundsError`] when any prep, bounds, width, mask, budget,
/// or KIR validation check fails.
pub fn build_prefix_bounds_stages(
    config: &SpaceOptPrefixBoundsConfig,
    target: &Target,
) -> Result<SpaceOptBoundsStages, SpaceOptBoundsError> {
    let plan = config.prep_source.plan();
    validate_prep_for_bounds(config, plan, target)?;

    let (factor_scratch, prep_stage, prep_layout) =
        build_factor_prep_stage(&config.prep_source, &config.prep_config, target)?;

    let (row_extrema_scratch, row_extrema_stage, prefix_bounds_stage, layout) =
        build_row_extrema_and_prefix_bounds_stages(config, &prep_layout, target)?;

    let mut probe = ProgramBuilder::new(
        &config.prep_config.program_name,
        target,
        config.prep_config.tier,
    );
    probe.determinism(config.prep_config.determinism);
    probe.scratch(
        &factor_scratch.name,
        factor_scratch.elem.clone(),
        factor_scratch.len.clone(),
        factor_scratch.init,
    );
    if let Some(re_scratch) = &row_extrema_scratch {
        probe.scratch(
            &re_scratch.name,
            re_scratch.elem.clone(),
            re_scratch.len.clone(),
            re_scratch.init,
        );
    }
    let mut probe_program = probe.build();
    probe_program.stages.push(prep_stage.clone());
    if let Some(re_stage) = &row_extrema_stage {
        probe_program.stages.push(re_stage.clone());
    }
    probe_program.stages.push(prefix_bounds_stage.clone());
    validate_program(&probe_program, target)?;

    Ok(SpaceOptBoundsStages {
        factor_scratch,
        prep_stage,
        row_extrema_scratch,
        row_extrema_stage,
        prefix_bounds_stage,
        layout,
    })
}

/// Build and validate a complete standalone [`Program`] executing `prep`,
/// optional `row_extrema`, and `prefix_bounds`.
///
/// # Errors
///
/// Returns [`SpaceOptBoundsError`] when any prep, bounds, width, mask, budget,
/// or KIR validation check fails.
pub fn build_prefix_bounds_program(
    config: &SpaceOptPrefixBoundsConfig,
    target: &Target,
) -> Result<(Program, SpaceOptBoundsLayout), SpaceOptBoundsError> {
    let stages = build_prefix_bounds_stages(config, target)?;
    stages.into_program(config, target)
}
