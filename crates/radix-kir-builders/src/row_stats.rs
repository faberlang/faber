//! Row statistics through KIR: softmax (with an optional additive mask),
//! causal softmax, RMS norm and layer norm over the last axis.
//!
//! # Classes and the body
//!
//! A row operation compiles to an ordered list of shape classes
//! ([`build_classes`]), all computing every statistic as a
//! [`Fold`](radix_kir::Fold) in one order:
//! [`FoldOrder::defined`]`(`[`ROW_FOLD_PARTIALS`]`)`, the order the old Metal
//! bodies already computed (partial `p` folds columns `p, p + 128, ...`
//! ascending, then a halving tree). The printer chooses how lanes realize
//! that order, so a row's bits are the same in every class of one target
//! (a different target differs where its transcendentals do).
//!
//! * **Narrow** ([`RowClass::Narrow`], widths below [`NARROW_MAX_WIDTH`]):
//!   one subgroup per row, `128 / subgroup width` rows per workgroup, a
//!   subgroup-scope fold. A subgroup with no row folds row 0 and writes
//!   nothing, so control flow around the fold stays uniform.
//! * **Standard** ([`RowClass::Standard`], every other width): one
//!   128-lane workgroup per row, a workgroup-scope fold.
//!
//! * **Cpu** ([`RowClass::Cpu`], the Cranelift target's only class): one row
//!   per lane (a workgroup of one lane), each fold `Serial` in the same
//!   defined order, so a row folds in the GPU classes' order; `exp` and the other
//!   transcendentals are target-defined, so the bits can differ in the last place.
//!
//! A **very-wide** class ([`crate::row_wide`], widths of
//! [`crate::row_wide::WIDE_MIN_WIDTH`] and up, on the GPU targets) runs
//! several workgroups per row through the fold's grid stage, in the same
//! order: a row's bits do not depend on the class.
//!
//! The rows split across partitions in workgroup units through the `rows`
//! window ([`ROW_WINDOW`], the runtime's `[first, end)` words): unit `u =
//! first + group` owns rows `u * R .. u * R + R` and does nothing at or past
//! `min(end, units)`. Every stride keeps its whole value, so a split run
//! computes exactly what a whole run computes. Each class launches exactly
//! `ceil(rows / R)` workgroups.
//!
//! Formulas (`x` the row, `W` its width, `eps` the epsilon):
//!
//! * softmax: `m = max x`, `s = sum exp(x - m)`, `y = exp(x - m) / s`; with a
//!   mask operand every `x[k]` is `x[k] + mask[k mod count]`;
//! * causal softmax: row `r` is query `q = r mod R` of its `[R, W]` matrix;
//!   columns `j > q` are masked: they enter the max as `-inf` and the sum as
//!   `0` (both exact no-ops on the defined order's partials). The write visits
//!   only columns through `min(W, q + 1)` and zero-fills the rest without
//!   loading them or evaluating `exp`;
//! * RMS norm: `scale = 1 / sqrt(sum(x * x) / W + eps)`, `y = x * scale *
//!   gamma[j]`;
//! * layer norm: `mean = sum(x) / W`, `var = sum((x - mean) * (x - mean)) /
//!   W`, `scale = 1 / sqrt(var + eps)`, `y = (x - mean) * scale`, times
//!   `gamma[j]` and plus `beta[j]` when present.
//!
//! These are the old Metal bodies' formulas, with five differences the
//! 2026-11-05 ruling allows (the previous body is not the reference; the f64
//! oracle is):
//!
//! * the maximum follows the ordered combine law (a number beats NaN, ties
//!   go to the first column), where the old bodies seeded every partial with
//!   column 0 and used MSL `max`; rows holding NaN can differ;
//! * the old per-element layer-norm body fused `norm * gamma + beta` with an
//!   explicit `fma`; here it is a multiply and an add, which a bounded
//!   program's backend may contract;
//! * under `relaxed` the old bodies used an approximate divide; here `/` is
//!   the tier's division as the printer lowers it;
//! * the additive mask is an operand here; the old bodies saw it only as a
//!   fused elementwise load;
//! * softmax multiplies by a shared reciprocal of the sum instead of dividing
//!   each element, which can change rounding.
//!
//! The formulas are checked against a closed form written independently of
//! KIR (`tests/row_stats.rs`).
//!
//! # Types
//!
//! Each operand keeps its own element type ([`RowParam`]). Every statistic is
//! computed in one compute type: the widest of the operands' value types,
//! where `bf16` (storage only) loads as `f32`, `f32` stays `f32` and `f64`
//! stays `f64`. An operand narrower than the compute type converts to it
//! exactly when loaded; a literal epsilon converts exactly; nothing narrows
//! until the store, where the output's type applies. A non-float operand is
//! refused by name.
//!
//! Row, lane and unit positions are `u32`, as the runtime's window and grid
//! are; flat element offsets (`row * width + column`, the mask's modulus) are
//! `u64`, so a tensor of more than `2^32` elements indexes exactly.
//!
//! # Launch
//!
//! Each class states its own launch, selection predicate and split as data;
//! the dispatcher launches exactly that (launch ownership, design unit 5).
//! The class threshold is provisional and is set by measurement when the
//! product's row calls move to these programs.

use crate::LowerError;
use radix_kir::build::expr::{
    add, convert, div, group_x, index, le, lit_f32, lit_f64, lit_u32, lit_u64, lt, math1, mul, rem,
    select, sub, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, CompareOp, Constant, MathFn};
use radix_kir::{
    Access, ClassPredicate, Determinism, Expr, FoldOp, FoldOrder, FoldScope, KernelTier, Launch,
    OwnedWrite, Program, ScalarType, Size, StageSpan, Target, TargetKind, WriteTarget,
};

/// The partial count of every row statistic's defined fold order.
pub const ROW_FOLD_PARTIALS: u32 = 128;

/// Lanes of a workgroup in either class.
pub const GROUP_LANES: u32 = 128;

/// Widths below this take the narrow class. Measured on Metal (15 rows, one
/// softmax per launch, paired against the old bodies): one subgroup per row
/// loses to one workgroup per row from about 384 columns up (width 512 ran
/// 1.30 times the old body narrow, 1.02 standard; width 1023, 2.2 against
/// 1.09). Narrow stays below 256, where the two tie within noise.
pub const NARROW_MAX_WIDTH: u64 = 256;

/// The name of the rows window, the `Range` parameter every class reads.
pub const ROW_WINDOW: &str = "rows";

/// A shape class of a row program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowClass {
    /// One subgroup per row, several rows per workgroup.
    Narrow,
    /// One workgroup per row.
    Standard,
    /// One row per lane, every fold serial: the CPU device's class.
    Cpu,
}

impl RowClass {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Narrow => "narrow",
            Self::Standard => "standard",
            Self::Cpu => "cpu",
        }
    }
}

/// Which row operation a program computes.
#[derive(Debug, Clone, PartialEq)]
pub enum RowKind {
    /// Stable softmax; `mask` is the additive mask operand's element count
    /// (read at `k mod count`).
    Softmax {
        mask: Option<u64>,
    },
    /// Causal softmax over `[R, W]` matrices; `matrix_rows` is `R`.
    CausalSoftmax {
        matrix_rows: Size,
    },
    RmsNorm,
    LayerNorm {
        gamma: bool,
        beta: bool,
    },
}

impl RowKind {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Softmax { .. } => "row softmax",
            Self::CausalSoftmax { .. } => "causal masked softmax",
            Self::RmsNorm => "rms normalization",
            Self::LayerNorm { .. } => "layer normalization",
        }
    }
}

/// The epsilon of a normalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Epsilon {
    /// A literal as the call states it (an `f64`): an `f32` program rounds it
    /// to `f32` once, an `f64` program keeps it.
    Literal(f64),
    /// A by-value scalar parameter (the `Scalar` parameter in
    /// [`RowParam::Epsilon`]).
    Dynamic,
}

/// One kernel parameter, in binding order, with its element type. The rows
/// window is appended after them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowParam {
    Input(String, ScalarType),
    Output(String, ScalarType),
    Gamma(String, ScalarType),
    Beta(String, ScalarType),
    Mask(String, ScalarType),
    /// The dynamic epsilon scalar.
    Epsilon(String, ScalarType),
    /// Second input operand of a fused residual addition (`input + rhs`).
    ResidualRhs(String, ScalarType),
    /// Output buffer receiving the fused residual sum (`input + rhs`).
    ResidualOutput(String, ScalarType),
    /// A logical extent the dispatcher binds.
    Extent {
        buffer: String,
        axis: u8,
    },
}

/// Everything a row-statistics program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct RowStatSpec {
    pub name: String,
    pub kind: RowKind,
    /// Parameters in binding order.
    pub params: Vec<RowParam>,
    /// The row count (product of the leading axes).
    pub rows: Size,
    /// The row width (the last axis).
    pub width: Size,
    /// The epsilon, for the normalizations.
    pub epsilon: Option<Epsilon>,
    /// The fused input scale of a softmax: the load computes
    /// `input[k] * scale` before the mask add; `None` loads as-is. Kept
    /// as the literal the plan carries, rounded once to the compute type.
    pub scale: Option<f64>,
    pub determinism: Determinism,
}

/// The value type an operand of element type `elem` loads as: `bf16` widens
/// to `f32`; a non-float has no row statistic.
#[doc(hidden)]
pub fn loaded(elem: ScalarType) -> Result<ScalarType, LowerError> {
    match elem {
        ScalarType::Bf16 | ScalarType::F32 => Ok(ScalarType::F32),
        ScalarType::F64 => Ok(ScalarType::F64),
        _ => Err(LowerError::Shape {
            reason: "a row operand that is not a float",
            class: crate::RefusalClass::Impossible,
        }),
    }
}

/// A float literal of the compute type `ty`, exact in it.
pub(crate) fn literal(value: f32, ty: ScalarType) -> Expr {
    if ty == ScalarType::F64 {
        lit_f64(f64::from(value))
    } else {
        lit_f32(value)
    }
}

/// The epsilon `value` in the compute type `ty`: kept in `f64`, rounded once
/// to `f32`.
pub(crate) fn epsilon_literal(value: f64, ty: ScalarType) -> Expr {
    if ty == ScalarType::F64 {
        lit_f64(value)
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "an f32 program computes with the epsilon rounded to f32"
        )]
        lit_f32(value as f32)
    }
}

/// `value` of value type `from` in the compute type `to`: unchanged, or
/// widened exactly.
#[doc(hidden)]
pub fn computed(value: Expr, from: ScalarType, to: ScalarType) -> Expr {
    if from == to {
        value
    } else {
        convert(value, to)
    }
}

/// A `Size` as a `u32` expression over the kernel's extents. Extents are
/// `u32` words by the dispatcher's ABI, so a literal above `2^32 - 1` has no
/// such word and is refused by name.
#[doc(hidden)]
pub fn size_expr(kernel: &mut KernelBuilder, size: &Size) -> Result<Expr, LowerError> {
    Ok(match size {
        Size::Literal(value) => lit_u32(u32::try_from(*value).map_err(|_| LowerError::Shape {
            reason: "a row extent above 2^32 - 1",
            class: crate::RefusalClass::Impossible,
        })?),
        Size::Extent { buffer, axis } => kernel.extent(buffer, *axis),
        Size::Mul(a, b) => index(mul(size_expr(kernel, a)?, size_expr(kernel, b)?)),
        Size::Add(a, b) => index(add(size_expr(kernel, a)?, size_expr(kernel, b)?)),
        _ => {
            return Err(LowerError::Shape {
                reason: "a row extent that is not a product of literals and extents",
                class: crate::RefusalClass::Impossible,
            });
        }
    })
}

/// A divisor that cannot be zero: `R`, or `1` when `R` is zero. A zero `R`
/// means no rows, so the guard is never what a run reads; it only keeps the
/// division total, so no fault lowering is needed.
pub(crate) fn nonzero(value: Expr) -> Expr {
    match value {
        Expr::Const(Constant::Int { value: 0, .. }) => lit_u32(1),
        Expr::Const(_) => value,
        other => select(
            radix_kir::build::expr::eq(other.clone(), lit_u32(0)),
            lit_u32(1),
            other,
        ),
    }
}

#[doc(hidden)]
pub fn min(a: Expr, b: Expr) -> Expr {
    select(lt(a.clone(), b.clone()), a, b)
}

/// The ordered class list of `spec` on `target`: narrow, very wide where
/// the target admits it, then standard (always); on the Cranelift target the
/// one CPU class (always), because a CPU lane has no subgroup to share a row
/// with. Every class keeps one fold order.
///
/// # Errors
///
/// As [`build`].
pub fn build_classes(
    spec: &RowStatSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    if target.kind == TargetKind::Cranelift {
        return Ok(vec![build(spec, target, tier, RowClass::Cpu)?]);
    }
    let mut classes = vec![build(spec, target, tier, RowClass::Narrow)?];
    // The very-wide class, for a target whose subgroup width gives a row
    // at least two slots.
    if crate::row_wide::slots_per_row(target).is_ok() {
        classes.push(crate::row_wide::build(spec, target, tier)?);
    }
    classes.push(build(spec, target, tier, RowClass::Standard)?);
    Ok(classes)
}

/// Build one class of `spec` for `target` at `tier`.
///
/// # Errors
///
/// [`LowerError::Shape`] for a parameter list that does not fit the kind,
/// for extents the body cannot express, and for a target whose subgroup
/// width does not divide a workgroup (narrow class).
#[allow(
    clippy::too_many_lines,
    reason = "one body per row operation, written once"
)]
pub fn build(
    spec: &RowStatSpec,
    target: &Target,
    tier: KernelTier,
    class: RowClass,
) -> Result<Program, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let impossible = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let mut input = None;
    let mut output = None;
    let mut residual_rhs = None;
    let mut residual_output = None;
    let mut gamma = None;
    let mut beta = None;
    let mut mask = None;
    let mut epsilon_scalar = None;
    let scale = match spec.kind {
        RowKind::Softmax { .. } => spec.scale,
        // The scale is the mask idiom's, and the idiom belongs to softmax alone.
        _ if spec.scale.is_some() => {
            return Err(shape("a fused input scale outside the softmax mask idiom"));
        }
        _ => None,
    };
    // The compute type: the widest operand value type.
    let mut compute = ScalarType::F32;
    let mut widen = |elem: ScalarType| -> Result<ScalarType, LowerError> {
        let ty = loaded(elem)?;
        if ty == ScalarType::F64 {
            compute = ScalarType::F64;
        }
        Ok(ty)
    };
    let name = format!("{}.{}", spec.name, class.name());
    let mut kernel = KernelBuilder::new(&name);
    for param in &spec.params {
        match param {
            RowParam::Input(name, elem) => {
                input = Some((kernel.buffer(name, *elem, Access::Read), widen(*elem)?));
            }
            RowParam::Output(name, elem) => {
                loaded(*elem)?;
                output = Some((
                    kernel.buffer(name, *elem, Access::Write),
                    name.clone(),
                    *elem,
                ));
            }
            RowParam::Gamma(name, elem) => {
                gamma = Some((kernel.buffer(name, *elem, Access::Read), widen(*elem)?));
            }
            RowParam::Beta(name, elem) => {
                beta = Some((kernel.buffer(name, *elem, Access::Read), widen(*elem)?));
            }
            RowParam::Mask(name, elem) => {
                mask = Some((kernel.buffer(name, *elem, Access::Read), widen(*elem)?));
            }
            RowParam::Epsilon(name, elem) => {
                // A scalar is a value: bf16 is storage only.
                if *elem == ScalarType::Bf16 {
                    return Err(impossible("a bf16 epsilon scalar (bf16 is storage only)"));
                }
                epsilon_scalar = Some((kernel.scalar(name, *elem), widen(*elem)?));
            }
            RowParam::ResidualRhs(name, elem) => {
                if residual_rhs.is_some() {
                    return Err(shape("duplicate residual rhs parameter"));
                }
                residual_rhs = Some((kernel.buffer(name, *elem, Access::Read), widen(*elem)?));
            }
            RowParam::ResidualOutput(name, elem) => {
                if residual_output.is_some() {
                    return Err(shape("duplicate residual output parameter"));
                }
                loaded(*elem)?;
                residual_output = Some((
                    kernel.buffer(name, *elem, Access::Write),
                    name.clone(),
                    *elem,
                ));
            }
            RowParam::Extent { buffer, axis } => {
                kernel.extent(buffer, *axis);
            }
        }
    }
    let input = input.ok_or(shape("no input parameter"))?;
    let (output, output_name, output_elem) = output.ok_or(shape("no output parameter"))?;
    if residual_rhs.is_some() != residual_output.is_some() {
        return Err(shape("residual add requires both rhs and residual output"));
    }
    if residual_rhs.is_some() && !matches!(spec.kind, RowKind::RmsNorm | RowKind::LayerNorm { .. })
    {
        return Err(shape("residual add is only supported for normalizations"));
    }
    let epsilon = match (&spec.kind, spec.epsilon, epsilon_scalar) {
        (RowKind::RmsNorm | RowKind::LayerNorm { .. }, Some(Epsilon::Literal(value)), None) => {
            Some(epsilon_literal(value, compute))
        }
        (
            RowKind::RmsNorm | RowKind::LayerNorm { .. },
            Some(Epsilon::Dynamic),
            Some((scalar, ty)),
        ) => Some(computed(scalar, ty, compute)),
        (RowKind::Softmax { .. } | RowKind::CausalSoftmax { .. }, None, None) => None,
        _ => return Err(shape("the epsilon does not match the operation")),
    };
    match &spec.kind {
        RowKind::Softmax { mask: count } if count.is_some() != mask.is_some() => {
            return Err(shape("the mask operand does not match the plan"));
        }
        RowKind::Softmax { mask: Some(0) } => {
            return Err(impossible("a softmax mask of no elements"));
        }
        RowKind::RmsNorm if gamma.is_none() || beta.is_some() => {
            return Err(shape("RMS norm takes gamma and no beta"));
        }
        RowKind::LayerNorm {
            gamma: has_gamma,
            beta: has_beta,
        } if *has_gamma != gamma.is_some() || *has_beta != beta.is_some() => {
            return Err(shape("the affine operands do not match the plan"));
        }
        RowKind::Softmax { .. } | RowKind::CausalSoftmax { .. }
            if gamma.is_some() || beta.is_some() =>
        {
            return Err(shape("softmax takes no affine operands"));
        }
        _ => {}
    }

    // Lanes per row and rows per workgroup.
    let (row_lanes, rows_per_group, scope) = match class {
        RowClass::Narrow => {
            let width = target.subgroup_width;
            if width == 0 || !GROUP_LANES.is_multiple_of(width) {
                return Err(impossible(
                    "a subgroup width that does not divide the workgroup",
                ));
            }
            (width, GROUP_LANES / width, FoldScope::Subgroup)
        }
        RowClass::Standard => (GROUP_LANES, 1, FoldScope::Workgroup),
        RowClass::Cpu => (1, 1, FoldScope::Serial),
    };
    let window = kernel.range(ROW_WINDOW);
    let rows = size_expr(&mut kernel, &spec.rows)?;
    let width = size_expr(&mut kernel, &spec.width)?;
    let matrix_rows = match &spec.kind {
        RowKind::CausalSoftmax { matrix_rows } => {
            Some(nonzero(size_expr(&mut kernel, matrix_rows)?))
        }
        _ => None,
    };
    let units_size = if rows_per_group == 1 {
        spec.rows.clone()
    } else {
        Size::DivCeil(
            Box::new(spec.rows.clone()),
            Box::new(Size::lit(u64::from(rows_per_group))),
        )
    };
    let window_lane = |lane| Expr::Extract {
        vector: Box::new(window.clone()),
        lane,
    };
    let units = kernel.bind(if rows_per_group == 1 {
        rows.clone()
    } else {
        div(
            index(add(rows.clone(), lit_u32(rows_per_group - 1))),
            lit_u32(rows_per_group),
        )
    });
    let unit = kernel.bind(index(add(window_lane(0), group_x())));
    let end = kernel.bind(min(window_lane(1), units));
    let (row, lane) = if rows_per_group == 1 {
        (unit.clone(), thread_x())
    } else {
        let sub_group = div(thread_x(), lit_u32(row_lanes));
        let lane = kernel.bind(rem(thread_x(), lit_u32(row_lanes)));
        // The product binds alone, and multiplies in the ring word: `unit`
        // may exceed `units = ceil(rows / R)` in padded dead workgroups and
        // is only compared against `end` in live ones, where `unit * R + sg`
        // names a row inside the source's index domain, below 2^32, so the
        // ring word is exact — and the capability gate asks no wide carrier
        // for it.
        let scaled = kernel.bind(Expr::arith(
            ArithOp::WrapMul,
            unit.clone(),
            lit_u32(rows_per_group),
        ));
        (kernel.bind(index(add(scaled, sub_group))), lane)
    };
    let live = kernel.bind(radix_kir::build::expr::and(
        lt(unit, end),
        lt(row.clone(), rows),
    ));
    // A subgroup with no row folds row 0 and writes nothing, so the fold is
    // reached under uniform control in every class.
    let row = kernel.bind(select(live.clone(), row, lit_u32(0)));
    // The row's first element as a flat u64 offset.
    let base = kernel.bind(mul(
        convert(row.clone(), ScalarType::U64),
        convert(width.clone(), ScalarType::U64),
    ));
    // A fold element is one expression and cannot host a fault, so its flat
    // index adds in the ring word: `base` is the checked product bound above,
    // `j` runs below the row width, and `base + j` names an element of the
    // row, inside the source's index domain, so the sum stays below 2^63 and
    // the ring word is exact. The stores share it, because the same index
    // names the same element in both positions.
    let flat = |j: Expr| Expr::arith(ArithOp::WrapAdd, base.clone(), convert(j, ScalarType::U64));
    let width_f = convert(width.clone(), compute);
    let count = spec.width.clone();
    let kind = spec.kind.clone();
    let lit = |value: f32| literal(value, compute);
    let (input, input_ty) = input;
    // The fused scale rounds once to the compute type, exactly as a staged
    // elementwise form rounds the constant at its multiply.
    let scaled = scale.map(|value| epsilon_literal(value, compute));

    let value = |j: Expr| -> Expr {
        let at = flat(j);
        let x = computed(input.load(at.clone()), input_ty, compute);
        let x = match &residual_rhs {
            Some((rhs, rhs_ty)) => add(x, computed(rhs.load(at.clone()), *rhs_ty, compute)),
            None => x,
        };
        let x = match &scaled {
            Some(factor) => mul(x, factor.clone()),
            None => x,
        };
        match (&kind, &mask) {
            (RowKind::Softmax { mask: Some(count) }, Some((mask, mask_ty))) => add(
                x,
                computed(mask.load(rem(at, lit_u64(*count))), *mask_ty, compute),
            ),
            _ => x,
        }
    };
    let affine = |operand: &Option<(radix_kir::build::BufferRef, ScalarType)>, j: Expr| {
        operand
            .as_ref()
            .map(|(buffer, ty)| computed(buffer.load(j), *ty, compute))
    };
    let write = |k: &mut KernelBuilder, to: Expr, f: &dyn Fn(Expr) -> Expr| {
        k.if_then(live.clone(), |k| {
            k.for_range(lane.clone(), to, Size::lit(u64::from(row_lanes)), |k, j| {
                let y = f(j.clone());
                // The output's type applies at the store.
                k.store(output.at(flat(j)), y);
            });
        });
    };
    let fold = |k: &mut KernelBuilder, op, elem: &dyn Fn(Expr) -> Expr| {
        k.fold(
            op,
            compute,
            scope,
            FoldOrder::defined(ROW_FOLD_PARTIALS),
            count.clone(),
            elem,
        )
    };
    // Rows of no columns have nothing to fold or write; the width is an
    // extent, so the guard keeps every fold under uniform control.
    kernel.if_then(lt(lit_u32(0), width.clone()), |k| match &kind {
        RowKind::Softmax { .. } => {
            let m = fold(k, FoldOp::Max, &value);
            let shifted = |j: Expr| math1(MathFn::Exp, sub(value(j), m.clone()));
            let s = fold(k, FoldOp::Sum, &shifted);
            let inv_s = k.bind(div(lit(1.0), s));
            write(k, width.clone(), &|j| mul(shifted(j), inv_s.clone()));
        }
        RowKind::CausalSoftmax { .. } => {
            let q = k.bind(rem(
                row.clone(),
                matrix_rows.clone().unwrap_or_else(|| lit_u32(1)),
            ));
            let open = |j: Expr| le(j, q.clone());
            let m = fold(k, FoldOp::Max, &|i| {
                select(open(i.clone()), value(i), lit(f32::NEG_INFINITY))
            });
            let shifted = |j: Expr| math1(MathFn::Exp, sub(value(j), m.clone()));
            let s = fold(k, FoldOp::Sum, &|i| {
                select(open(i.clone()), shifted(i), lit(0.0))
            });
            let open_end = k.bind(min(
                width.clone(),
                index(Expr::arith(ArithOp::WrapAdd, q.clone(), lit_u32(1))),
            ));
            let inv_s = k.bind(div(lit(1.0), s));
            write(k, open_end.clone(), &|j| mul(shifted(j), inv_s.clone()));
            k.if_then(live.clone(), |k| {
                let remainder = rem(open_end.clone(), lit_u32(row_lanes));
                let offset = rem(
                    Expr::arith(
                        ArithOp::WrapAdd,
                        lane.clone(),
                        Expr::arith(ArithOp::WrapSub, lit_u32(row_lanes), remainder),
                    ),
                    lit_u32(row_lanes),
                );
                // The rounded start can exceed `width`; clamp in u64 before
                // narrowing so an empty zero-fill loop stays representable.
                let start = index(min(
                    Expr::arith(
                        ArithOp::WrapAdd,
                        convert(open_end.clone(), ScalarType::U64),
                        convert(offset, ScalarType::U64),
                    ),
                    convert(width.clone(), ScalarType::U64),
                ));
                k.for_range(
                    start,
                    width.clone(),
                    Size::lit(u64::from(row_lanes)),
                    |k, j| k.store(output.at(flat(j)), lit(0.0)),
                );
            });
        }
        RowKind::RmsNorm => {
            let sumsq = fold(k, FoldOp::Sum, &|i| mul(value(i.clone()), value(i)));
            let mean = k.bind(div(sumsq, width_f.clone()));
            let eps = epsilon.clone().unwrap_or_else(|| lit(0.0));
            let scale = k.bind(div(lit(1.0), math1(MathFn::Sqrt, add(mean, eps))));
            if let Some((res, _, _)) = &residual_output {
                k.if_then(live.clone(), |k| {
                    k.for_range(
                        lane.clone(),
                        width.clone(),
                        Size::lit(u64::from(row_lanes)),
                        |k, j| {
                            let x = value(j.clone());
                            k.store(res.at(flat(j.clone())), x.clone());
                            let g = affine(&gamma, j.clone()).unwrap_or_else(|| lit(1.0));
                            k.store(output.at(flat(j)), mul(mul(x, scale.clone()), g));
                        },
                    );
                });
            } else {
                write(k, width.clone(), &|j| {
                    let g = affine(&gamma, j.clone()).unwrap_or_else(|| lit(1.0));
                    mul(mul(value(j), scale.clone()), g)
                });
            }
        }
        RowKind::LayerNorm { .. } => {
            let total = fold(k, FoldOp::Sum, &value);
            let mean = k.bind(div(total, width_f.clone()));
            let deviation = |j: Expr| sub(value(j), mean.clone());
            let spread = fold(k, FoldOp::Sum, &|i| mul(deviation(i.clone()), deviation(i)));
            let var = k.bind(div(spread, width_f.clone()));
            let eps = epsilon.clone().unwrap_or_else(|| lit(0.0));
            let scale = k.bind(div(lit(1.0), math1(MathFn::Sqrt, add(var, eps))));
            if let Some((res, _, _)) = &residual_output {
                k.if_then(live.clone(), |k| {
                    k.for_range(
                        lane.clone(),
                        width.clone(),
                        Size::lit(u64::from(row_lanes)),
                        |k, j| {
                            let x = value(j.clone());
                            k.store(res.at(flat(j.clone())), x.clone());
                            let mut y = mul(sub(x, mean.clone()), scale.clone());
                            if let Some(g) = affine(&gamma, j.clone()) {
                                y = mul(y, g);
                            }
                            if let Some(b) = affine(&beta, j.clone()) {
                                y = add(y, b);
                            }
                            k.store(output.at(flat(j)), y);
                        },
                    );
                });
            } else {
                write(k, width.clone(), &|j| {
                    let mut y = mul(deviation(j.clone()), scale.clone());
                    if let Some(g) = affine(&gamma, j.clone()) {
                        y = mul(y, g);
                    }
                    if let Some(b) = affine(&beta, j.clone()) {
                        y = add(y, b);
                    }
                    y
                });
            }
        }
    });

    let owned_write = |name: String, elem: ScalarType| {
        let bytes = u64::from(elem.size_bytes());
        OwnedWrite {
            target: WriteTarget::Buffer(name),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::Mul(
                Box::new(Size::lit(u64::from(rows_per_group) * bytes)),
                Box::new(spec.width.clone()),
            ),
            total_bytes: Size::Mul(
                Box::new(Size::Mul(
                    Box::new(Size::lit(bytes)),
                    Box::new(spec.rows.clone()),
                )),
                Box::new(spec.width.clone()),
            ),
        }
    };
    let mut owned = vec![owned_write(output_name, output_elem)];
    if let Some((_, res_name, res_elem)) = residual_output {
        owned.push(owned_write(res_name, res_elem));
    }
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    if class == RowClass::Narrow {
        // The class holds the row count in 32 bits (`rows` is a product of
        // extents) and launches `ceil(rows / R)` workgroups, so its grid can
        // stay below 2^32 while the product wraps. A call with 2^32 rows or
        // more goes to the Standard class, whose launch is `rows` workgroups
        // and so is refused by name above 2^32 - 1.
        program.select(ClassPredicate::All(vec![
            ClassPredicate::Compare {
                lhs: spec.width.clone(),
                op: CompareOp::Lt,
                rhs: Size::lit(NARROW_MAX_WIDTH),
            },
            ClassPredicate::Compare {
                lhs: spec.rows.clone(),
                op: CompareOp::Lt,
                rhs: Size::lit(1 << 32),
            },
        ]));
    }
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(row_lanes * rows_per_group)), units_size),
    );
    program.span(StageSpan::SplitWorkgroups {
        range: ROW_WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned,
        reads: Vec::new(),
    });
    Ok(program.build())
}
