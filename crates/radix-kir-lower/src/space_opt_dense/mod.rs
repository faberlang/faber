//! Validated, reusable dense device virtual-grid factored reduction (`#3101`).
//!
//! Composes a three-stage KIR [`Program`] over prepared factor-table scratch
//! (`space_opt_prep`, `#3100`) without materializing any full-grid candidate-score
//! buffer:
//! - **Stage 0 (`<name>.prep`):** Built verbatim via
//!   [`crate::space_opt_prep::build_factor_prep_stage`].
//! - **Stage 1 (`<name>.partials`):** Partitions `0..capacity` across `W`
//!   workgroups of `wg` lanes, evaluates optional pure coordinate membership,
//!   gathers constant + unary + pairwise factor terms in canonical order, and
//!   reduces `(valid, score, source_ordinal)` (plus sticky `overflow` when not
//!   statically proven overflow-free) with uniform workgroup barriers into
//!   bounded `W`-length partial scratch buffers.
//! - **Stage 2 (`<name>.combine`):** Reduces the `W` partial tuples with the
//!   exact same comparator, emits `FAULT_FATAL_ARITHMETIC` on lane `0` after
//!   all barriers if overflow occurred, and writes the scalar extremum, flat
//!   index, or row-major coordinates (plus optional `result_presence` and
//!   coalesce fallback).

mod emit;
mod validate;

pub use emit::{
    SpaceOptDenseCombineSpec, build_combine_stage, decode_row_major_coords, is_better_candidate,
};
pub(crate) use emit::{
    bind_membership_captures, emit_workgroup_reduce_with_scored, eval_membership,
    gather_factored_score,
};
pub(crate) use validate::validate_membership;
pub use validate::{
    has_fault_before_barrier, is_statically_proven_overflow_free, validate_output_contract_fields,
    validate_workgroup_geometry_params,
};

use emit::emit_partials_stage;
use radix_kir::build::ProgramBuilder;
use radix_kir::capability::Feature;
use radix_kir::ir::{Block, Expr, StorePolicy, VarId};
use radix_kir::{Program, ScalarType, ScratchInit, Size, StageWork, Target, Type};
use radix_mir::{MirDeviceIntWidth, MirDeviceMembership, MirDeviceTieBreak};
use std::collections::BTreeSet;
use std::fmt;
use validate::{
    validate_capacity, validate_names_and_captures, validate_output_contract,
    validate_workgroup_geometry,
};

use crate::grid_reduce::{ArgCoords, TermCapture};
use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepError, SpaceOptPrepLayout, SpaceOptPrepSource,
    build_factor_prep_stage,
};

const DEFAULT_PARTIAL_VALID_NAME: &str = "partial_valid";
const DEFAULT_PARTIAL_SCORE_NAME: &str = "partial_score";
const DEFAULT_PARTIAL_ORDINAL_NAME: &str = "partial_ordinal";
const DEFAULT_PARTIAL_OVERFLOW_NAME: &str = "partial_overflow";

/// Structured fail-closed error returned when validating or lowering a dense
/// virtual-grid factored reduction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptDenseError {
    /// Factor-table preparation validation or lowering failed.
    Prep(SpaceOptPrepError),
    /// Plan configuration violates dense execution invariants.
    InvalidPlan(&'static str),
    /// Bounding domain capacity is zero.
    EmptyCapacity,
    /// Capacity or stride arithmetic overflowed `u64`.
    CapacityOverflow,
    /// Total or individual scratch size exceeds the configured budget.
    ScratchBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
    /// Scratch buffer byte size exceeds the 32-bit addressable limit.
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
    /// Buffer or scratch parameter names collide or are empty.
    NameCollision(&'static str),
    /// Target lacks a required capability (such as 64-bit integers or barriers).
    UnsupportedTarget(&'static str),
    /// KIR validation or legalization rejected the assembled multi-stage program.
    KirValidation(String),
}

impl From<SpaceOptPrepError> for SpaceOptDenseError {
    fn from(err: SpaceOptPrepError) -> Self {
        Self::Prep(err)
    }
}

impl fmt::Display for SpaceOptDenseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prep(err) => write!(f, "factor prep error: {err}"),
            Self::InvalidPlan(msg) => write!(f, "invalid dense space plan: {msg}"),
            Self::EmptyCapacity => f.write_str("dense space domain capacity cannot be zero"),
            Self::CapacityOverflow => f.write_str("dense space capacity arithmetic overflowed"),
            Self::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "dense space fold scratch requires {required_bytes} bytes, exceeding budget {budget_bytes} bytes"
            ),
            Self::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "dense space fold scratch buffer requires {required_bytes} bytes, exceeding address limit {limit_bytes} bytes"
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

impl std::error::Error for SpaceOptDenseError {}

/// Optional pure KIR membership predicate evaluated over decoded row-major
/// coordinate position variables `pos_0 .. pos_{rank - 1}`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceOptDenseMembership {
    /// One `u64` coordinate position variable per axis `0..rank`, bound in
    /// declaration order before evaluating `block` and `value`.
    pub coords: Vec<VarId>,
    /// Pure statements executed in the coordinate scope before `value`.
    pub block: Block,
    /// Pure boolean (`ScalarType::Bool`) predicate expression.
    pub value: Expr,
    /// Read-only captures referenced by `block` or `value`.
    pub captures: Vec<TermCapture>,
}

/// Reusable descriptor for the `W`-element partial scratch buffers
/// (`partial_valid`, `partial_score`, `partial_ordinal`, and optional `partial_overflow`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptPartialScratchLayout {
    pub valid_name: String,
    pub score_name: String,
    pub ordinal_name: String,
    pub overflow_name: Option<String>,
    pub acc_scalar: ScalarType,
    pub workgroups: u32,
    pub total_bytes: u64,
}

impl SpaceOptPartialScratchLayout {
    /// Construct and validate a partial scratch layout for `workgroups` partitions.
    ///
    /// # Errors
    ///
    /// Returns [`SpaceOptDenseError`] if `workgroups == 0`, names are empty or
    /// collide, `acc_scalar` is not `I32`/`I64`, or any buffer exceeds `u32::MAX` bytes.
    pub fn new(
        valid_name: impl Into<String>,
        score_name: impl Into<String>,
        ordinal_name: impl Into<String>,
        acc_scalar: ScalarType,
        workgroups: u32,
    ) -> Result<Self, SpaceOptDenseError> {
        let valid_name = valid_name.into();
        let score_name = score_name.into();
        let ordinal_name = ordinal_name.into();
        if workgroups == 0 {
            return Err(SpaceOptDenseError::InvalidWorkgroups(
                "partial scratch workgroups must be >= 1",
            ));
        }
        if valid_name.is_empty() || score_name.is_empty() || ordinal_name.is_empty() {
            return Err(SpaceOptDenseError::NameCollision(
                "partial scratch buffer names cannot be empty",
            ));
        }
        if valid_name == score_name || valid_name == ordinal_name || score_name == ordinal_name {
            return Err(SpaceOptDenseError::NameCollision(
                "partial scratch buffer names must be distinct",
            ));
        }
        if !matches!(acc_scalar, ScalarType::I32 | ScalarType::I64) {
            return Err(SpaceOptDenseError::InvalidOutputBinding(
                "partial scratch acc_scalar must be I32 or I64",
            ));
        }
        let w = u64::from(workgroups);
        let valid_bytes = w * 4;
        let score_bytes = w * u64::from(acc_scalar.size_bytes());
        let ordinal_bytes = w * 8;
        let limit = u64::from(u32::MAX);
        for bytes in [valid_bytes, score_bytes, ordinal_bytes] {
            if bytes > limit {
                return Err(SpaceOptDenseError::AddressLimitExceeded {
                    required_bytes: bytes,
                    limit_bytes: limit,
                });
            }
        }
        let total_bytes = valid_bytes
            .checked_add(score_bytes)
            .and_then(|v| v.checked_add(ordinal_bytes))
            .ok_or(SpaceOptDenseError::CapacityOverflow)?;

        Ok(Self {
            valid_name,
            score_name,
            ordinal_name,
            overflow_name: None,
            acc_scalar,
            workgroups,
            total_bytes,
        })
    }

    /// Enable the `W`-element `u32` overflow-tracking scratch buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SpaceOptDenseError`] if `overflow_name` is empty, collides
    /// with existing partial scratch names, or exceeds `u32::MAX` bytes.
    pub fn with_overflow(
        mut self,
        overflow_name: impl Into<String>,
    ) -> Result<Self, SpaceOptDenseError> {
        let name = overflow_name.into();
        if name.is_empty() {
            return Err(SpaceOptDenseError::NameCollision(
                "partial overflow buffer name cannot be empty",
            ));
        }
        if name == self.valid_name || name == self.score_name || name == self.ordinal_name {
            return Err(SpaceOptDenseError::NameCollision(
                "partial overflow buffer name collides with partial scratch name",
            ));
        }
        let ovf_bytes = u64::from(self.workgroups) * 4;
        if ovf_bytes > u64::from(u32::MAX) {
            return Err(SpaceOptDenseError::AddressLimitExceeded {
                required_bytes: ovf_bytes,
                limit_bytes: u64::from(u32::MAX),
            });
        }
        self.total_bytes = self
            .total_bytes
            .checked_add(ovf_bytes)
            .ok_or(SpaceOptDenseError::CapacityOverflow)?;
        self.overflow_name = Some(name);
        Ok(self)
    }

    /// Declare all partial scratch buffers on `builder`.
    pub fn declare_on(&self, builder: &mut ProgramBuilder) {
        let len = Size::lit(u64::from(self.workgroups));
        builder.scratch(
            &self.valid_name,
            Type::Scalar(ScalarType::U32),
            len.clone(),
            ScratchInit::Undefined,
        );
        builder.scratch(
            &self.score_name,
            Type::Scalar(self.acc_scalar),
            len.clone(),
            ScratchInit::Undefined,
        );
        builder.scratch(
            &self.ordinal_name,
            Type::Scalar(ScalarType::U64),
            len.clone(),
            ScratchInit::Undefined,
        );
        if let Some(ovf_name) = &self.overflow_name {
            builder.scratch(
                ovf_name,
                Type::Scalar(ScalarType::U32),
                len,
                ScratchInit::Undefined,
            );
        }
    }
}

/// Configuration for building a three-stage dense virtual-grid factored reduction.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceOptDenseConfig {
    /// Source recipe for Stage 0 (`factor_table` preparation).
    pub prep_source: SpaceOptPrepSource,
    /// Configuration for Stage 0 (`factor_table` preparation).
    pub prep_config: SpaceOptPrepConfig,
    /// Destination buffer parameter name (e.g. `"out"`).
    pub output_name: String,
    /// Destination buffer scalar element type.
    pub output_elem: ScalarType,
    /// Destination store policy (`Plain`, `Trapping`, `Wrapping`, `Saturating`).
    pub output_policy: StorePolicy,
    /// Arg-extremum coordinate output layout (`Flat` or `RowMajor { rank }`).
    pub arg_coords: ArgCoords,
    /// Optional writable `u32` 1-cell result-presence buffer (`1` = valid winner,
    /// `0` = empty/all-masked). Required unless `fallback` is provided for scalar `Min`/`Max`.
    pub result_presence_name: Option<String>,
    /// Optional coalesce fallback value for scalar `Min`/`Max` when all points are masked.
    pub fallback: Option<i64>,
    /// Optional pure coordinate membership predicate.
    pub membership: Option<SpaceOptDenseMembership>,
    /// Optional power-of-two workgroup X width override for Stages 1 and 2.
    pub workgroup_x_override: Option<u32>,
    /// Maximum workgroup partition count `W` (`>= 1`).
    pub max_workgroups: u32,
    /// Total scratch budget in bytes covering `factor_table` + `partial_*` buffers.
    pub max_scratch_bytes: u64,
}

impl SpaceOptDenseConfig {
    /// Construct a default configuration for a scalar or arg dense space fold.
    #[must_use]
    pub fn new(
        prep_source: SpaceOptPrepSource,
        prep_config: SpaceOptPrepConfig,
        output_name: impl Into<String>,
        output_elem: ScalarType,
        max_scratch_bytes: u64,
    ) -> Self {
        Self {
            prep_source,
            prep_config,
            output_name: output_name.into(),
            output_elem,
            output_policy: StorePolicy::Plain,
            arg_coords: ArgCoords::Flat,
            result_presence_name: None,
            fallback: None,
            membership: None,
            workgroup_x_override: None,
            max_workgroups: 1024,
            max_scratch_bytes,
        }
    }
}

/// Validated launch and scratch summary returned alongside the compiled KIR [`Program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptDenseSummary {
    /// Layout returned by Stage 0 factor-table preparation.
    pub prep_layout: SpaceOptPrepLayout,
    /// Dense bounding-box capacity (`prod(ordered_extents)`).
    pub capacity: u64,
    /// Workgroup X width used by Stage 1 (`partials`).
    pub workgroup_x: u32,
    /// Workgroup partition count `W`.
    pub workgroups: u32,
    /// Exact sum of `factor_table` and partial scratch buffer bytes.
    pub total_scratch_bytes: u64,
    /// Exact sum of partial scratch buffer bytes (`valid`, `score`, `ordinal`, and optional `overflow`).
    pub partials_scratch_bytes: u64,
    /// Total KIR stage count (`3`: `prep`, `partials`, `combine`).
    pub stage_count: usize,
    /// Reusable descriptor for the `W`-element partial scratch buffers.
    pub partial_layout: SpaceOptPartialScratchLayout,
}

pub(crate) const fn width_to_scalar(width: MirDeviceIntWidth) -> ScalarType {
    match width {
        MirDeviceIntWidth::I32 => ScalarType::I32,
        MirDeviceIntWidth::I64 => ScalarType::I64,
    }
}

/// Build and validate a three-stage dense device virtual-grid factored
/// reduction [`Program`] over prepared factor-table scratch.
///
/// # Errors
///
/// Returns [`SpaceOptDenseError`] if preparation validation, domain capacity,
/// output contract, membership predicate, workgroup geometry, scratch budget,
/// KIR validation, or KIR legalization/barrier-safety checks fail.
pub fn build_dense_space_fold(
    config: &SpaceOptDenseConfig,
    target: &Target,
) -> Result<(Program, SpaceOptDenseSummary), SpaceOptDenseError> {
    if !target.supports(Feature::Int64) {
        return Err(SpaceOptDenseError::UnsupportedTarget(
            "dense space fold requires Feature::Int64",
        ));
    }

    let plan = config.prep_source.plan();
    if plan.tie_break != MirDeviceTieBreak::FirstDeclarationOrdinal {
        return Err(SpaceOptDenseError::InvalidOutputBinding(
            "unsupported tie-break policy",
        ));
    }

    let proven_overflow_free = is_statically_proven_overflow_free(&config.prep_source);
    if !proven_overflow_free {
        if matches!(config.prep_source, SpaceOptPrepSource::RowResiduals { .. })
            && (plan.table_cell_width == MirDeviceIntWidth::I32
                || plan.accumulator_width == MirDeviceIntWidth::I32)
        {
            return Err(SpaceOptDenseError::InvalidPlan(
                "RowResiduals with I32 cell or accumulator width wraps Stage 0 intermediates",
            ));
        }
        if plan.accumulator_width == MirDeviceIntWidth::I32 {
            return Err(SpaceOptDenseError::InvalidPlan(
                "runtime-captured factor plan requires I64 accumulator_width for checked arithmetic",
            ));
        }
    }
    let track_overflow = !proven_overflow_free;

    let (prep_scratch, prep_stage, prep_layout) =
        build_factor_prep_stage(&config.prep_source, &config.prep_config, target)?;

    let capacity = validate_capacity(&plan.ordered_extents)?;
    let (wg_x, workgroups, combine_wg) = validate_workgroup_geometry(
        config,
        capacity,
        prep_layout.acc_scalar,
        track_overflow,
        target,
    )?;
    validate_output_contract(
        config,
        capacity,
        &plan.ordered_extents,
        plan.op,
        plan.output_binding,
        plan.proven_score_range,
        proven_overflow_free,
    )?;
    validate_names_and_captures(config, &prep_layout, track_overflow)?;

    let mut scratch_names: BTreeSet<&str> = [
        prep_layout.scratch_name.as_str(),
        DEFAULT_PARTIAL_VALID_NAME,
        DEFAULT_PARTIAL_SCORE_NAME,
        DEFAULT_PARTIAL_ORDINAL_NAME,
    ]
    .into_iter()
    .collect();
    if track_overflow {
        scratch_names.insert(DEFAULT_PARTIAL_OVERFLOW_NAME);
    }

    match (plan.membership, &config.membership) {
        (MirDeviceMembership::Unconstrained, None) => {}
        (MirDeviceMembership::Unconstrained, Some(_)) => {
            return Err(SpaceOptDenseError::InvalidMembership(
                "unconstrained plan cannot carry a membership predicate",
            ));
        }
        (MirDeviceMembership::PredicateHelper { .. }, None) => {
            return Err(SpaceOptDenseError::InvalidMembership(
                "predicate-guarded plan requires a membership predicate",
            ));
        }
        (MirDeviceMembership::PredicateHelper { predicate_captures }, Some(m)) => {
            let expected = usize::try_from(predicate_captures).map_err(|_| {
                SpaceOptDenseError::InvalidMembership("predicate_captures overflow")
            })?;
            if m.captures.len() != expected {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership capture count does not match plan predicate_captures",
                ));
            }
            validate_membership(m, plan.ordered_extents.len(), &scratch_names)?;
        }
    }

    let mut partial_layout = SpaceOptPartialScratchLayout::new(
        DEFAULT_PARTIAL_VALID_NAME,
        DEFAULT_PARTIAL_SCORE_NAME,
        DEFAULT_PARTIAL_ORDINAL_NAME,
        prep_layout.acc_scalar,
        workgroups,
    )?;
    if track_overflow {
        partial_layout = partial_layout.with_overflow(DEFAULT_PARTIAL_OVERFLOW_NAME)?;
    }

    let partials_scratch_bytes = partial_layout.total_bytes;
    let total_scratch_bytes = prep_layout
        .padded_total_bytes
        .checked_add(partials_scratch_bytes)
        .ok_or(SpaceOptDenseError::CapacityOverflow)?;
    if total_scratch_bytes > config.max_scratch_bytes {
        return Err(SpaceOptDenseError::ScratchBudgetExceeded {
            required_bytes: total_scratch_bytes,
            budget_bytes: config.max_scratch_bytes,
        });
    }

    let partials_stage = emit_partials_stage(
        &config.prep_config.program_name,
        plan.op,
        &plan.ordered_extents,
        &prep_layout,
        &partial_layout,
        capacity,
        wg_x,
        config.membership.as_ref(),
    )?;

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
        combine_wg,
        incumbent_out: None,
        scored_count_out: None,
    };
    let combine_stage = build_combine_stage(&combine_spec)?;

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
    partial_layout.declare_on(&mut builder);

    let mut program = builder.build();
    program.stages.push(prep_stage);
    program.stages.push(partials_stage);
    program.stages.push(combine_stage);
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

    if let Err(errors) = radix_kir::validate(&program, target) {
        let summary = errors
            .into_iter()
            .map(|err| err.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(SpaceOptDenseError::KirValidation(summary));
    }

    let legal = radix_kir::legalize(&program, target).map_err(|err| {
        SpaceOptDenseError::KirValidation(format!("legalization failed: {err:?}"))
    })?;
    if wg_x > 1
        && let Some(StageWork::Kernel(partials_kernel)) =
            legal.program().stages.get(1).map(|s| &s.work)
        && has_fault_before_barrier(&partials_kernel.body)
    {
        return Err(SpaceOptDenseError::KirValidation(
            "legalized partials stage contains a fault before a workgroup barrier".to_owned(),
        ));
    }

    let summary = SpaceOptDenseSummary {
        prep_layout,
        capacity,
        workgroup_x: wg_x,
        workgroups,
        total_scratch_bytes,
        partials_scratch_bytes,
        stage_count: program.stages.len(),
        partial_layout,
    };

    Ok((program, summary))
}
