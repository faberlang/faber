//! Validated KIR preparation stage for device space-optimization factor tables (`#3100`).
//!
//! Computes constant, unary, and pairwise integer factor table cells into a
//! program-owned KIR scratch buffer once per invocation from read-only device
//! inputs:
//! - Bounded top-level lane guard (`gid < logical_cell_count`) before any input
//!   read, axis decode, row loop, or scratch write — padded lanes in an uneven
//!   workgroup do zero reads and zero writes.
//! - Single writer per logical cell (`factor_table[gid]`) proven by KIR
//!   `StoreOwnership` over linear `gid = group_x * group_size_x + thread_x`.
//! - Supports both direct [`MirDeviceSpaceFactorPlan`] algebraic/row-sum recipes
//!   and Phase 2.2 squared row-residual forms (`RowResiduals`) accumulated over
//!   finite row loops without host readback.

mod emit;
mod validate;

use emit::{BoundCapture, SliceTarget, emit_slice_chain};
use radix_kir::build::KernelBuilder;
use radix_kir::build::ProgramBuilder;
use radix_kir::build::expr::{add, convert, group_size_x, group_x, lit_int, lt, mul, thread_x};
use radix_kir::capability::Feature;
use radix_kir::ir::StorePolicy;
use radix_kir::{
    Access, Determinism, KernelTier, Launch, Program, ScalarType, Scratch, ScratchInit, Size,
    SpanReason, Stage, StageSpan, Target, Type,
};
use radix_mir::{
    MirDeviceFactorCapture, MirDeviceFactorCaptureKind, MirDeviceIntWidth,
    MirDeviceRowAxisIndexMode, MirDeviceSpaceFactorPlan, MirFactorCaptureId,
};
use std::collections::BTreeMap;
use std::fmt;
use validate::{
    SliceScope, select_workgroup_x, validate_axis_domains, validate_captures, validate_mir_terms,
    validate_row_residuals, validate_slices_and_scratch, validate_widths_and_ranges,
};

/// Structured fail-closed error returned when validating or lowering a factor-table prep stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptPrepError {
    /// Bounding axis extents cannot be empty.
    EmptyExtents,
    /// An axis extent is zero or overflows index arithmetic.
    InvalidExtent { axis: usize, extent: u64 },
    /// Factor table or accumulator width violates target or carrier rules.
    UnsupportedWidth { detail: &'static str },
    /// Padded scratch size exceeds configured or plan scratch budget.
    ScratchBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
    /// Scratch address space exceeds the addressable limit.
    AddressLimitExceeded {
        required_bytes: u64,
        limit_bytes: u64,
    },
    /// Scratch alignment is invalid (not a power of two or does not match cell size).
    InvalidAlignment(u64),
    /// Slice layout is non-contiguous, misaligned, out of order, or mismatched.
    InvalidSliceLayout(&'static str),
    /// A unary or pair factor references invalid, unsorted, or out-of-range axes.
    InvalidFactorAxis(&'static str),
    /// Capture binding metadata or naming is invalid.
    InvalidCapture(&'static str),
    /// Row-sum or row-residual specification is invalid or out of bounds.
    InvalidRowSum(&'static str),
    /// Static arithmetic bounds or byte-size calculation overflowed.
    ArithmeticOverflow,
    /// KIR validation rejected the constructed stage or program.
    KirValidation(String),
}

impl fmt::Display for SpaceOptPrepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyExtents => f.write_str("space factor plan has empty extents"),
            Self::InvalidExtent { axis, extent } => {
                write!(f, "invalid extent {extent} for axis {axis}")
            }
            Self::UnsupportedWidth { detail } => {
                write!(f, "unsupported integer width: {detail}")
            }
            Self::ScratchBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "factor scratch requires {required_bytes} bytes, exceeding budget {budget_bytes} bytes"
            ),
            Self::AddressLimitExceeded {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "factor scratch requires {required_bytes} bytes, exceeding address limit {limit_bytes} bytes"
            ),
            Self::InvalidAlignment(align) => write!(f, "invalid scratch alignment {align}"),
            Self::InvalidSliceLayout(msg) => write!(f, "invalid factor slice layout: {msg}"),
            Self::InvalidFactorAxis(msg) => write!(f, "invalid factor axis: {msg}"),
            Self::InvalidCapture(msg) => write!(f, "invalid factor capture: {msg}"),
            Self::InvalidRowSum(msg) => write!(f, "invalid row-sum specification: {msg}"),
            Self::ArithmeticOverflow => f.write_str("arithmetic overflow validating factor plan"),
            Self::KirValidation(msg) => write!(f, "KIR validation failed: {msg}"),
        }
    }
}

impl std::error::Error for SpaceOptPrepError {}

/// Maps a plan capture ID to a read-only KIR parameter name and scalar/tensor metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptCaptureBinding {
    /// Read-only scalar parameter.
    Scalar {
        name: String,
        width: MirDeviceIntWidth,
    },
    /// Read-only integer tensor buffer parameter.
    ReadOnlyTensor {
        name: String,
        elem_width: MirDeviceIntWidth,
        shape: Vec<u64>,
    },
}

impl SpaceOptCaptureBinding {
    /// Parameter name bound in the KIR kernel.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Scalar { name, .. } | Self::ReadOnlyTensor { name, .. } => name,
        }
    }

    /// Construct a binding from a MIR capture descriptor and explicit parameter name.
    #[must_use]
    pub fn from_mir_capture(name: String, capture: &MirDeviceFactorCapture) -> Self {
        match &capture.kind {
            MirDeviceFactorCaptureKind::Scalar { width } => Self::Scalar {
                name,
                width: *width,
            },
            MirDeviceFactorCaptureKind::ReadOnlyTensor {
                elem_width, shape, ..
            } => Self::ReadOnlyTensor {
                name,
                elem_width: *elem_width,
                shape: shape.clone(),
            },
        }
    }
}

/// Optional per-row weight `w(r)` in a squared row-residual term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptRowWeight {
    /// Constant integer row weight.
    Constant(i64),
    /// Per-row weight read from a 1D read-only tensor capture at index `r`.
    RowTensorRead {
        capture: MirFactorCaptureId,
        row_dim: u8,
    },
}

/// Constant-across-space atom inside a row residual `c(r)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptRowConstAtom {
    /// Constant integer value.
    Constant(i64),
    /// Per-row value `coeff * tensor[r]` read from a 1D read-only tensor capture.
    RowTensorRead {
        capture: MirFactorCaptureId,
        row_dim: u8,
        coeff: i64,
    },
}

/// Per-axis atom inside a row residual `u_i(r, pos_i)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptRowAtom {
    /// Linear axis term `coeff * x_axis`.
    AxisValue { coeff: i64 },
    /// 2D row-by-axis tensor read `coeff * tensor[r, idx]` (or `[idx, r]`).
    AxisTensorRead {
        capture: MirFactorCaptureId,
        row_dim: u8,
        axis_dim: u8,
        mode: MirDeviceRowAxisIndexMode,
        coeff: i64,
    },
}

/// One squared residual term `[w(r) *] (c(r) + sum_i u_i(r, pos_i))^2` summed over `r in 0..row_extent`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpaceOptRowResidual {
    /// Optional row weight `w(r)` (defaults to `1` when `None`).
    pub weight: Option<SpaceOptRowWeight>,
    /// Constant-across-space terms forming `c(r)`.
    pub constant_atoms: Vec<SpaceOptRowConstAtom>,
    /// Per-axis terms `i -> u_i(r, pos_i)`.
    pub axis_atoms: BTreeMap<u32, Vec<SpaceOptRowAtom>>,
}

/// Compatibility alias for [`SpaceOptRowResidual`].
pub type SpaceOptRowResidualSpec = SpaceOptRowResidual;

/// Source recipe used to build the factor-table preparation stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptPrepSource {
    /// Directly lower a validated [`MirDeviceSpaceFactorPlan`].
    FromMirPlan {
        plan: MirDeviceSpaceFactorPlan,
        capture_names: Vec<String>,
    },
    /// Lower Phase 2.2 squared row residuals into the plan's factor table slices.
    RowResiduals {
        plan: MirDeviceSpaceFactorPlan,
        capture_names: Vec<String>,
        row_extent: u64,
        scalar_constant: i64,
        residuals: Vec<SpaceOptRowResidual>,
    },
}

impl SpaceOptPrepSource {
    /// Borrow the underlying device space factor plan.
    #[must_use]
    pub const fn plan(&self) -> &MirDeviceSpaceFactorPlan {
        match self {
            Self::FromMirPlan { plan, .. } | Self::RowResiduals { plan, .. } => plan,
        }
    }

    /// Borrow the ordered KIR parameter names corresponding to `plan.captures`.
    #[must_use]
    pub fn capture_names(&self) -> &[String] {
        match self {
            Self::FromMirPlan { capture_names, .. } | Self::RowResiduals { capture_names, .. } => {
                capture_names
            }
        }
    }
}

/// Configuration for building a factor-table preparation stage or program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptPrepConfig {
    /// Logical KIR program name (the stage kernel is named `<program_name>.prep`).
    pub program_name: String,
    /// Program-owned KIR scratch buffer name (default `"factor_table"`).
    pub scratch_name: String,
    /// Maximum allowed scratch size in bytes.
    pub max_scratch_bytes: u64,
    /// Kernel numeric tier.
    pub tier: KernelTier,
    /// Program determinism guarantee.
    pub determinism: Determinism,
    /// Optional power-of-two workgroup X width override (capped by `target.max_workgroup`).
    pub workgroup_x_override: Option<u32>,
}

impl SpaceOptPrepConfig {
    /// Default configuration for `program_name` and `max_scratch_bytes`.
    #[must_use]
    pub fn new(program_name: impl Into<String>, max_scratch_bytes: u64) -> Self {
        Self {
            program_name: program_name.into(),
            scratch_name: "factor_table".to_owned(),
            max_scratch_bytes,
            tier: KernelTier::Default,
            determinism: Determinism::Deterministic,
            workgroup_x_override: None,
        }
    }
}

/// Validated unary factor slice metadata in the prepared scratch layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptPrepUnarySlice {
    pub axis: u32,
    pub extent: u64,
    pub offset_cells: u64,
    pub len_cells: u64,
    pub offset_bytes: u64,
    pub len_bytes: u64,
}

/// Validated pair factor slice metadata in the prepared scratch layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptPrepPairSlice {
    pub left_axis: u32,
    pub right_axis: u32,
    pub left_extent: u64,
    pub right_extent: u64,
    pub offset_cells: u64,
    pub len_cells: u64,
    pub offset_bytes: u64,
    pub len_bytes: u64,
}

/// Validated scratch layout and launch summary returned alongside the KIR stage/program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptPrepLayout {
    pub scratch_name: String,
    pub cell_scalar: ScalarType,
    pub acc_scalar: ScalarType,
    pub logical_cell_count: u64,
    pub padded_total_bytes: u64,
    pub alignment_bytes: u64,
    pub constant_offset: u64,
    pub unary_slices: Vec<SpaceOptPrepUnarySlice>,
    pub pair_slices: Vec<SpaceOptPrepPairSlice>,
    pub captures: Vec<SpaceOptCaptureBinding>,
    pub workgroup_x: u32,
    pub grid_x: u64,
}

pub(super) const fn width_to_scalar(width: MirDeviceIntWidth) -> ScalarType {
    match width {
        MirDeviceIntWidth::I32 => ScalarType::I32,
        MirDeviceIntWidth::I64 => ScalarType::I64,
    }
}

/// Build and validate a reusable KIR factor-table preparation [`Stage`] and [`Scratch`]
/// declaration for multi-stage space-optimization composition.
///
/// # Errors
///
/// Returns [`SpaceOptPrepError`] when any shape, domain, width, capture, row-sum,
/// scratch-budget, alignment, or KIR validation check fails.
pub fn build_factor_prep_stage(
    source: &SpaceOptPrepSource,
    config: &SpaceOptPrepConfig,
    target: &Target,
) -> Result<(Scratch, Stage, SpaceOptPrepLayout), SpaceOptPrepError> {
    let plan = source.plan();
    let capture_names = source.capture_names();

    validate_widths_and_ranges(plan, target)?;
    let axis_bounds = validate_axis_domains(plan, plan.accumulator_width)?;
    let (unary_slices, pair_slices) = validate_slices_and_scratch(plan, config)?;
    let capture_bindings = validate_captures(plan, capture_names, &config.scratch_name, target)?;

    match source {
        SpaceOptPrepSource::FromMirPlan { plan, .. } => {
            validate_mir_terms(
                plan,
                &capture_bindings,
                &axis_bounds,
                &plan.constant.terms,
                plan.constant.proven_range,
                SliceScope::Constant,
                target,
            )?;
            for u in &plan.unary {
                validate_mir_terms(
                    plan,
                    &capture_bindings,
                    &axis_bounds,
                    &u.terms,
                    u.proven_range,
                    SliceScope::Unary(u.axis),
                    target,
                )?;
            }
            for p in &plan.pairs {
                validate_mir_terms(
                    plan,
                    &capture_bindings,
                    &axis_bounds,
                    &p.terms,
                    p.proven_range,
                    SliceScope::Pair(p.left_axis, p.right_axis),
                    target,
                )?;
            }
        }
        SpaceOptPrepSource::RowResiduals {
            plan,
            row_extent,
            scalar_constant,
            residuals,
            ..
        } => {
            validate_row_residuals(
                plan,
                &capture_bindings,
                &axis_bounds,
                *row_extent,
                *scalar_constant,
                residuals,
                target,
            )?;
        }
    }

    let wg_x = select_workgroup_x(config, target)?;
    let logical_cell_count = plan.scratch.logical_cell_count;
    let grid_x = logical_cell_count.div_ceil(u64::from(wg_x));
    if grid_x == 0 || grid_x > target.max_grid[0] {
        return Err(SpaceOptPrepError::KirValidation(format!(
            "launch grid_x {grid_x} exceeds target max_grid[0] {}",
            target.max_grid[0]
        )));
    }

    let cell_scalar = width_to_scalar(plan.table_cell_width);
    let acc_scalar = width_to_scalar(plan.accumulator_width);
    let index_scalar = if target.supports(Feature::Int64) {
        ScalarType::U64
    } else {
        ScalarType::U32
    };

    let scratch = Scratch {
        name: config.scratch_name.clone(),
        elem: Type::Scalar(cell_scalar),
        len: Size::lit(logical_cell_count),
        init: ScratchInit::Undefined,
    };

    let mut k = KernelBuilder::new(&format!("{}.prep", config.program_name));
    k.lane_domain();

    let mut bound_captures = Vec::with_capacity(capture_bindings.len());
    for binding in &capture_bindings {
        match binding {
            SpaceOptCaptureBinding::Scalar { name, width } => {
                let expr = k.scalar(name, width_to_scalar(*width));
                bound_captures.push(BoundCapture::Scalar {
                    expr,
                    width: *width,
                });
            }
            SpaceOptCaptureBinding::ReadOnlyTensor {
                name,
                elem_width,
                shape,
            } => {
                let buf = k.buffer(name, width_to_scalar(*elem_width), Access::Read);
                bound_captures.push(BoundCapture::Tensor {
                    buf,
                    elem_width: *elem_width,
                    shape: shape.clone(),
                });
            }
        }
    }

    let gid = if index_scalar == ScalarType::U64 {
        k.bind(add(
            mul(
                convert(group_x(), ScalarType::U64),
                convert(group_size_x(), ScalarType::U64),
            ),
            convert(thread_x(), ScalarType::U64),
        ))
    } else {
        k.bind(add(mul(group_x(), group_size_x()), thread_x()))
    };

    let limit_expr = lit_int(index_scalar, i128::from(logical_cell_count));

    let mut slices = Vec::with_capacity(1 + plan.unary.len() + plan.pairs.len());
    slices.push(SliceTarget::Constant);
    for u in &plan.unary {
        slices.push(SliceTarget::Unary(u));
    }
    for p in &plan.pairs {
        slices.push(SliceTarget::Pair(p));
    }

    k.if_then(lt(gid.clone(), limit_expr), |guarded| {
        let acc = guarded.var(acc_scalar, lit_int(acc_scalar, 0));
        emit_slice_chain(
            guarded,
            plan,
            &bound_captures,
            acc_scalar,
            index_scalar,
            source,
            &slices,
            &gid,
            acc,
        );
        let policy = if acc_scalar == cell_scalar {
            StorePolicy::Plain
        } else {
            StorePolicy::Trapping
        };
        guarded.store_with(
            radix_kir::build::expr::scratch_at(&config.scratch_name, gid.clone()),
            acc.get(),
            radix_kir::types::AccessWidth::W1,
            policy,
        );
    });

    let stage = Stage {
        work: radix_kir::StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(wg_x)), Size::lit(grid_x)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    };

    let mut probe = ProgramBuilder::new(&config.program_name, target, config.tier);
    probe.determinism(config.determinism);
    probe.scratch(
        &scratch.name,
        scratch.elem.clone(),
        scratch.len.clone(),
        scratch.init,
    );
    let mut probe_program = probe.build();
    probe_program.stages.push(stage.clone());
    if let Err(errors) = radix_kir::validate(&probe_program, target) {
        let summary = errors
            .into_iter()
            .map(|err| err.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(SpaceOptPrepError::KirValidation(summary));
    }

    let layout = SpaceOptPrepLayout {
        scratch_name: config.scratch_name.clone(),
        cell_scalar,
        acc_scalar,
        logical_cell_count,
        padded_total_bytes: plan.scratch.padded_total_bytes,
        alignment_bytes: plan.scratch.alignment_bytes,
        constant_offset: plan.constant.slice.offset_cells,
        unary_slices,
        pair_slices,
        captures: capture_bindings,
        workgroup_x: wg_x,
        grid_x,
    };

    Ok((scratch, stage, layout))
}

/// Build and validate a standalone single-stage KIR [`Program`] preparing the
/// factor-table scratch buffer.
///
/// # Errors
///
/// Returns [`SpaceOptPrepError`] when any shape, domain, width, capture, row-sum,
/// scratch-budget, alignment, or KIR validation check fails.
pub fn build_factor_prep_program(
    source: &SpaceOptPrepSource,
    config: &SpaceOptPrepConfig,
    target: &Target,
) -> Result<(Program, SpaceOptPrepLayout), SpaceOptPrepError> {
    let (scratch, stage, layout) = build_factor_prep_stage(source, config, target)?;
    let mut builder = ProgramBuilder::new(&config.program_name, target, config.tier);
    builder.determinism(config.determinism);
    builder.scratch(&scratch.name, scratch.elem, scratch.len, scratch.init);
    let mut program = builder.build();
    program.stages.push(stage);
    if let Err(errors) = radix_kir::validate(&program, target) {
        let summary = errors
            .into_iter()
            .map(|err| err.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(SpaceOptPrepError::KirValidation(summary));
    }
    Ok((program, layout))
}
