//! Validated, reusable KIR stages for folding compacted surviving prefix
//! suffixes and merging with an optional feasible incumbent (`#3104`).
//!
//! Consumes compacted survivor prefix IDs (`survivor_ids[0..active_count]`) and
//! `active_count[0]` (matching [`crate::space_opt_compact`], `#3103`), visits
//! each surviving prefix's legal suffixes exactly once, bypasses inactive
//! prefixes completely, and merges partial winners with an optional feasible
//! incumbent while strictly preserving original source ordinals.

mod emit;
mod validate;

use crate::grid_reduce::ArgCoords;
use crate::space_opt_dense::{
    SpaceOptDenseCombineSpec, SpaceOptDenseError, SpaceOptDenseMembership,
    SpaceOptPartialScratchLayout, build_combine_stage,
};
use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepError, SpaceOptPrepLayout, SpaceOptPrepSource,
    build_factor_prep_stage,
};
use emit::emit_suffix_partials_stage;
use radix_kir::build::ProgramBuilder;
use radix_kir::ir::StorePolicy;
use radix_kir::{Program, ScalarType, Scratch, ScratchInit, Size, Stage, Target, Type};
use std::fmt;
use validate::{
    ValidatedSuffixPlan, attach_identity_extents, validate_and_legalize_probe, validate_suffix_plan,
};

const DEFAULT_PARTIAL_VALID_NAME: &str = "partial_valid";
const DEFAULT_PARTIAL_SCORE_NAME: &str = "partial_score";
const DEFAULT_PARTIAL_ORDINAL_NAME: &str = "partial_ordinal";
const DEFAULT_PARTIAL_OVERFLOW_NAME: &str = "partial_overflow";
const DEFAULT_PARTIAL_SCORED_NAME: &str = "partial_scored";

/// Structured fail-closed error returned when validating or lowering a
/// compacted suffix fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptSuffixError {
    /// Factor-table preparation validation or lowering failed.
    Prep(SpaceOptPrepError),
    /// Plan configuration violates suffix-fold invariants.
    InvalidPlan(&'static str),
    /// `split_depth` violates `1 <= split_depth < rank`.
    InvalidSplitDepth { split_depth: usize, rank: usize },
    /// `max_tile_len` is zero or exceeds supported tile/scalar limits.
    InvalidMaxTileLen { max_tile_len: u64 },
    /// Counter or ID scalar type is unsupported.
    UnsupportedScalarType {
        role: &'static str,
        scalar: ScalarType,
    },
    /// Domain capacity or prefix/suffix extent is zero.
    EmptyCapacity,
    /// Capacity, tile work, or byte arithmetic overflowed `u64`.
    CapacityOverflow,
    /// Total scratch bytes exceed `max_scratch_bytes`.
    ScratchBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
    /// Buffer or scratch byte size exceeds the 32-bit addressable limit.
    AddressLimitExceeded {
        required_bytes: u64,
        limit_bytes: u64,
    },
    /// Workgroup size or partition count is invalid for the target.
    InvalidWorkgroups(&'static str),
    /// Output element type, coordinates, presence, or fallback violates plan contract.
    InvalidOutputBinding(&'static str),
    /// Membership predicate shape, purity, scoping, or captures are invalid.
    InvalidMembership(&'static str),
    /// Buffer, scratch, or scalar parameter names collide or are empty.
    NameCollision(&'static str),
    /// Target lacks a required capability.
    UnsupportedTarget(&'static str),
    /// KIR validation, legalization, or barrier-safety check failed.
    KirValidation(String),
}

impl From<SpaceOptPrepError> for SpaceOptSuffixError {
    fn from(err: SpaceOptPrepError) -> Self {
        Self::Prep(err)
    }
}

impl From<SpaceOptDenseError> for SpaceOptSuffixError {
    fn from(err: SpaceOptDenseError) -> Self {
        match err {
            SpaceOptDenseError::Prep(p) => Self::Prep(p),
            SpaceOptDenseError::InvalidPlan(m) => Self::InvalidPlan(m),
            SpaceOptDenseError::EmptyCapacity => Self::EmptyCapacity,
            SpaceOptDenseError::CapacityOverflow => Self::CapacityOverflow,
            SpaceOptDenseError::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => Self::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            },
            SpaceOptDenseError::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            } => Self::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            },
            SpaceOptDenseError::InvalidWorkgroups(m) => Self::InvalidWorkgroups(m),
            SpaceOptDenseError::InvalidOutputBinding(m) => Self::InvalidOutputBinding(m),
            SpaceOptDenseError::InvalidMembership(m) => Self::InvalidMembership(m),
            SpaceOptDenseError::NameCollision(m) => Self::NameCollision(m),
            SpaceOptDenseError::UnsupportedTarget(m) => Self::UnsupportedTarget(m),
            SpaceOptDenseError::KirValidation(m) => Self::KirValidation(m),
        }
    }
}

impl fmt::Display for SpaceOptSuffixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prep(err) => write!(f, "factor prep error: {err}"),
            Self::InvalidPlan(msg) => write!(f, "invalid suffix fold plan: {msg}"),
            Self::InvalidSplitDepth { split_depth, rank } => {
                write!(f, "invalid split_depth {split_depth} for rank {rank}")
            }
            Self::InvalidMaxTileLen { max_tile_len } => {
                write!(f, "invalid max_tile_len {max_tile_len}")
            }
            Self::UnsupportedScalarType { role, scalar } => {
                write!(f, "unsupported {role} scalar type {scalar:?}")
            }
            Self::EmptyCapacity => f.write_str("domain capacity cannot be zero"),
            Self::CapacityOverflow => f.write_str("suffix fold capacity arithmetic overflowed"),
            Self::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "suffix fold scratch requires {required_bytes} bytes, exceeding budget {budget_bytes} bytes"
            ),
            Self::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "suffix fold buffer/scratch requires {required_bytes} bytes, exceeding address limit {limit_bytes} bytes"
            ),
            Self::InvalidWorkgroups(msg) => write!(f, "invalid workgroup geometry: {msg}"),
            Self::InvalidOutputBinding(msg) => write!(f, "invalid output binding: {msg}"),
            Self::InvalidMembership(msg) => write!(f, "invalid membership predicate: {msg}"),
            Self::NameCollision(msg) => write!(f, "buffer or scratch name collision: {msg}"),
            Self::UnsupportedTarget(msg) => write!(f, "unsupported target capability: {msg}"),
            Self::KirValidation(msg) => write!(f, "KIR validation failed: {msg}"),
        }
    }
}

impl std::error::Error for SpaceOptSuffixError {}

/// Source of an optional incoming feasible incumbent `(valid, score, ordinal)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SpaceOptIncumbentSource {
    /// No incoming incumbent is merged.
    #[default]
    None,
    /// Scalar kernel parameters (`U32`, `acc_scalar`, `U64`).
    ScalarParams {
        valid_param: String,
        score_param: String,
        ordinal_param: String,
    },
    /// 1-element read-only device buffers (`U32`, `acc_scalar`, `U64`).
    Buffers {
        valid_buf: String,
        score_buf: String,
        ordinal_buf: String,
    },
}

/// 1-element writable output buffers `(valid: u32, score: acc_scalar, ordinal: u64)`
/// emitted by `combine` for device-side multi-tile incumbent chaining.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptIncumbentBuffers {
    pub valid_buf: String,
    pub score_buf: String,
    pub ordinal_buf: String,
}

/// Configuration for building compacted suffix-fold KIR stages.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceOptSuffixConfig {
    /// Source recipe for Stage 0 (`factor_table` preparation).
    pub prep_source: SpaceOptPrepSource,
    /// Configuration for Stage 0 (`factor_table` preparation).
    pub prep_config: SpaceOptPrepConfig,
    /// Number of fixed prefix axes (`1 <= split_depth < rank`).
    pub split_depth: usize,
    /// Maximum compacted tile length (`1..=u32::MAX`).
    pub max_tile_len: u64,
    /// Integer scalar type for `active_count` (`U32` or `U64`).
    pub count_scalar: ScalarType,
    /// Integer scalar type for `survivor_ids` elements (`U32` or `U64`).
    pub id_scalar: ScalarType,
    /// Read-only `id_scalar` input buffer name holding compacted original prefix IDs.
    pub survivor_ids_input_name: String,
    /// Read-only `count_scalar` 1-element input buffer holding active survivor count.
    pub active_count_input_name: String,
    /// Destination buffer parameter name.
    pub output_name: String,
    /// Destination buffer scalar element type.
    pub output_elem: ScalarType,
    /// Destination store policy (`Plain`, `Trapping`, `Wrapping`, `Saturating`).
    pub output_policy: StorePolicy,
    /// Arg-extremum coordinate output layout (`Flat` or `RowMajor { rank }`).
    pub arg_coords: ArgCoords,
    /// Optional writable `u32` 1-cell result-presence buffer.
    pub result_presence_name: Option<String>,
    /// Optional coalesce fallback value for scalar `Min`/`Max` when empty.
    pub fallback: Option<i64>,
    /// Optional pure coordinate membership predicate.
    pub membership: Option<SpaceOptDenseMembership>,
    /// Optional incoming feasible incumbent to merge before suffix traversal.
    pub incumbent: SpaceOptIncumbentSource,
    /// Optional writable 1-element incumbent buffers written in `combine`.
    pub incumbent_out: Option<SpaceOptIncumbentBuffers>,
    /// Optional writable `u64` 1-element buffer recording legal members scored.
    pub scored_count_output_name: Option<String>,
    /// Optional power-of-two workgroup X width override.
    pub workgroup_x_override: Option<u32>,
    /// Maximum workgroup partition count `W` (`>= 1`).
    pub max_workgroups: u32,
    /// Total scratch budget covering `factor_table + partial_*` buffers.
    pub max_scratch_bytes: u64,
}

impl SpaceOptSuffixConfig {
    /// Construct a default configuration for a compacted suffix fold.
    #[must_use]
    pub fn new(
        prep_source: SpaceOptPrepSource,
        prep_config: SpaceOptPrepConfig,
        split_depth: usize,
        max_tile_len: u64,
        output_name: impl Into<String>,
        output_elem: ScalarType,
        max_scratch_bytes: u64,
    ) -> Self {
        Self {
            prep_source,
            prep_config,
            split_depth,
            max_tile_len,
            count_scalar: ScalarType::U32,
            id_scalar: ScalarType::U64,
            survivor_ids_input_name: "survivor_ids".to_owned(),
            active_count_input_name: "active_count".to_owned(),
            output_name: output_name.into(),
            output_elem,
            output_policy: StorePolicy::Plain,
            arg_coords: ArgCoords::Flat,
            result_presence_name: None,
            fallback: None,
            membership: None,
            incumbent: SpaceOptIncumbentSource::None,
            incumbent_out: None,
            scored_count_output_name: None,
            workgroup_x_override: None,
            max_workgroups: 1024,
            max_scratch_bytes,
        }
    }
}

/// Validated launch geometry and scratch byte accounting for a suffix fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptSuffixLayout {
    pub prep_layout: SpaceOptPrepLayout,
    pub split_depth: usize,
    pub prefix_count: u64,
    pub suffix_size: u64,
    pub domain_capacity: u64,
    pub max_tile_len: u64,
    pub count_scalar: ScalarType,
    pub id_scalar: ScalarType,
    pub workgroup_x: u32,
    pub workgroups: u32,
    pub combine_wg: u32,
    pub partial_layout: SpaceOptPartialScratchLayout,
    pub partial_scored_scratch_name: Option<String>,
    pub partials_scratch_bytes: u64,
    pub total_scratch_bytes: u64,
}

/// Reusable KIR stages (`suffix_partials` and `combine`) and partial scratch
/// declarations for multi-stage composition against an external `prep_layout`.
#[derive(Debug, Clone)]
pub struct SpaceOptSuffixStages {
    pub partial_layout: SpaceOptPartialScratchLayout,
    pub partial_scored_scratch: Option<Scratch>,
    pub suffix_partials_stage: Stage,
    pub combine_stage: Stage,
    pub layout: SpaceOptSuffixLayout,
}

impl SpaceOptSuffixStages {
    /// Declare all suffix-fold partial scratch buffers onto `builder`.
    pub fn declare_scratches_on(&self, builder: &mut ProgramBuilder) {
        self.partial_layout.declare_on(builder);
        if let Some(scored) = &self.partial_scored_scratch {
            builder.scratch(
                &scored.name,
                scored.elem.clone(),
                scored.len.clone(),
                scored.init,
            );
        }
    }
}

/// Build and validate reusable `suffix_partials` and `combine` KIR stages
/// against a pre-validated external [`SpaceOptPrepLayout`].
///
/// # Errors
///
/// Returns [`SpaceOptSuffixError`] when `prep_layout`, geometry, checked
/// arithmetic, output contract, membership, scratch budget, or KIR validation
/// / legalization / barrier-safety checks fail.
pub fn build_suffix_fold_stages(
    config: &SpaceOptSuffixConfig,
    prep_layout: &SpaceOptPrepLayout,
    target: &Target,
) -> Result<SpaceOptSuffixStages, SpaceOptSuffixError> {
    let validated: ValidatedSuffixPlan = validate_suffix_plan(config, prep_layout, target)?;
    let plan = config.prep_source.plan();

    let partial_layout = SpaceOptPartialScratchLayout::new(
        DEFAULT_PARTIAL_VALID_NAME,
        DEFAULT_PARTIAL_SCORE_NAME,
        DEFAULT_PARTIAL_ORDINAL_NAME,
        prep_layout.acc_scalar,
        validated.workgroups,
    )?
    .with_overflow(DEFAULT_PARTIAL_OVERFLOW_NAME)?;

    let partial_scored_scratch = config.scored_count_output_name.as_ref().map(|_| Scratch {
        name: DEFAULT_PARTIAL_SCORED_NAME.to_owned(),
        elem: Type::Scalar(ScalarType::U64),
        len: Size::lit(u64::from(validated.workgroups)),
        init: ScratchInit::Undefined,
    });

    let suffix_partials_stage =
        emit_suffix_partials_stage(config, plan, prep_layout, &partial_layout, &validated)?;

    let incumbent_out_tuple = config.incumbent_out.as_ref().map(|b| {
        (
            b.valid_buf.as_str(),
            b.score_buf.as_str(),
            b.ordinal_buf.as_str(),
        )
    });
    let scored_count_out_tuple = config
        .scored_count_output_name
        .as_deref()
        .map(|out| (DEFAULT_PARTIAL_SCORED_NAME, out));

    let combine_spec = SpaceOptDenseCombineSpec {
        program_name: &config.prep_config.program_name,
        op: plan.op,
        ordered_extents: &plan.ordered_extents,
        partial_layout: &partial_layout,
        output_name: &config.output_name,
        output_elem: config.output_elem,
        output_policy: config.output_policy,
        arg_coords: config.arg_coords,
        result_presence_name: config.result_presence_name.as_deref(),
        fallback: config.fallback,
        combine_wg: validated.combine_wg,
        incumbent_out: incumbent_out_tuple,
        scored_count_out: scored_count_out_tuple,
    };
    let combine_stage = build_combine_stage(&combine_spec)?;

    let mut probe = ProgramBuilder::new(
        &config.prep_config.program_name,
        target,
        config.prep_config.tier,
    );
    probe.determinism(config.prep_config.determinism);
    probe.scratch(
        &prep_layout.scratch_name,
        Type::Scalar(prep_layout.cell_scalar),
        Size::lit(prep_layout.logical_cell_count),
        ScratchInit::Undefined,
    );
    partial_layout.declare_on(&mut probe);
    if let Some(scored) = &partial_scored_scratch {
        probe.scratch(
            &scored.name,
            scored.elem.clone(),
            scored.len.clone(),
            scored.init,
        );
    }
    let mut probe_program = probe.build();
    probe_program.stages.push(suffix_partials_stage.clone());
    probe_program.stages.push(combine_stage.clone());
    attach_identity_extents(&mut probe_program);
    validate_and_legalize_probe(
        &probe_program,
        target,
        validated.workgroup_x,
        validated.combine_wg,
        0,
        1,
    )?;

    let layout = SpaceOptSuffixLayout {
        prep_layout: prep_layout.clone(),
        split_depth: config.split_depth,
        prefix_count: validated.prefix_count,
        suffix_size: validated.suffix_size,
        domain_capacity: validated.domain_capacity,
        max_tile_len: config.max_tile_len,
        count_scalar: config.count_scalar,
        id_scalar: config.id_scalar,
        workgroup_x: validated.workgroup_x,
        workgroups: validated.workgroups,
        combine_wg: validated.combine_wg,
        partial_layout: partial_layout.clone(),
        partial_scored_scratch_name: partial_scored_scratch.as_ref().map(|s| s.name.clone()),
        partials_scratch_bytes: validated.partials_scratch_bytes,
        total_scratch_bytes: validated.total_scratch_bytes,
    };

    Ok(SpaceOptSuffixStages {
        partial_layout,
        partial_scored_scratch,
        suffix_partials_stage,
        combine_stage,
        layout,
    })
}

/// Build and validate a standalone three-stage KIR [`Program`] executing
/// `prep`, `suffix_partials`, and `combine`.
///
/// # Errors
///
/// Returns [`SpaceOptSuffixError`] when factor-table preparation, suffix fold
/// validation, or KIR validation/legalization fails.
pub fn build_suffix_fold_program(
    config: &SpaceOptSuffixConfig,
    target: &Target,
) -> Result<(Program, SpaceOptSuffixLayout), SpaceOptSuffixError> {
    let (prep_scratch, prep_stage, prep_layout) =
        build_factor_prep_stage(&config.prep_source, &config.prep_config, target)?;
    let stages = build_suffix_fold_stages(config, &prep_layout, target)?;

    let mut builder = ProgramBuilder::new(
        &config.prep_config.program_name,
        target,
        config.prep_config.tier,
    );
    builder.determinism(config.prep_config.determinism);
    builder.scratch(
        &prep_scratch.name,
        prep_scratch.elem,
        prep_scratch.len,
        prep_scratch.init,
    );
    stages.declare_scratches_on(&mut builder);

    let mut program = builder.build();
    program.stages.push(prep_stage);
    program.stages.push(stages.suffix_partials_stage);
    program.stages.push(stages.combine_stage);
    attach_identity_extents(&mut program);
    validate_and_legalize_probe(
        &program,
        target,
        stages.layout.workgroup_x,
        stages.layout.combine_wg,
        1,
        2,
    )?;

    Ok((program, stages.layout))
}
