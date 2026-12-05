//! A standalone KIR program for cross-entropy: stable max-subtracted
//! softmax row losses in scratch, then a cross-row mean routed to a
//! one-element output. The emission-based recipe dispatcher binds this program
//! to the actual logits, targets and scalar-output resources.

use crate::LowerError;
use crate::kernel_plan::PlanEpsilon;
use radix_kir::build::expr::{
    add, convert, div, eq, fma, group_x, lit_f32, lit_u32, lit_u64, lt, math1, mul, neg, select,
    sub, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, MathFn};
use radix_kir::{
    Access, Determinism, Expr, FoldOp, FoldOrder, FoldScope, KernelTier, Launch, Program,
    ScalarType, ScratchInit, Size, SpanReason, StageSpan, Target, TargetKind,
};

/// Everything a cross-entropy program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct CruxRowsSpec {
    /// The program name; the stage kernels are `<name>.rows` and `<name>.mean`.
    pub name: String,
    /// The logits buffer, `[rows, width]`, read.
    pub logits: String,
    /// The target distribution, the same shape as `logits`, read.
    pub targets: String,
    /// The per-row partial-loss scratch, `rows` long.
    pub scratch: String,
    /// The one-element output the mean row loss is written to, write.
    pub output: String,
    /// Legacy plan epsilon, validated by [`build`] for compatibility; it is
    /// not used in the log-softmax computation.
    pub epsilon: PlanEpsilon,
    /// The program determinism.
    pub determinism: Determinism,
    /// The kernel tier.
    pub tier: KernelTier,
}

/// An f64 plan epsilon in the program's `f32`, rounded once.
#[allow(
    clippy::cast_possible_truncation,
    reason = "an f32 program computes with the epsilon rounded once to f32"
)]
fn epsilon_f32(bits: u64) -> f32 {
    f64::from_bits(bits) as f32
}

/// Build the program: stage `.rows` computes one stable log-softmax f32
/// loss contribution per row, with tiny contributions accumulated separately at
/// a larger scale, and stage `.mean` combines them into `output[0]`.
///
/// # Errors
///
/// [`LowerError::Shape`] for empty rows or width, a row count beyond the
/// target grid, an element count beyond the index domain, a workgroup larger
/// than the target maximum, and an epsilon that is dynamic or not finite and
/// positive; [`LowerError::NotYet`] on WGSL.
pub fn build(
    spec: &CruxRowsSpec,
    rows: u32,
    width: u32,
    target: &Target,
) -> Result<Program, LowerError> {
    if rows == 0 || width == 0 {
        return Err(LowerError::Shape {
            reason: "empty cross-entropy rows or width",
            class: crate::RefusalClass::Impossible,
        });
    }
    if u64::from(rows) > target.max_grid[0] {
        return Err(LowerError::Shape {
            reason: "cross-entropy row count exceeds the target grid limit",
            class: crate::RefusalClass::Impossible,
        });
    }
    if u64::from(rows) * u64::from(width) > i64::MAX as u64 {
        return Err(LowerError::Shape {
            reason: "cross-entropy element count exceeds the index domain",
            class: crate::RefusalClass::Impossible,
        });
    }
    if target.kind == TargetKind::Wgsl {
        return Err(LowerError::NotYet {
            recipe: "cross-entropy row partials on WGSL",
        });
    }
    let cpu = target.kind == TargetKind::Cranelift;
    let lanes = if cpu { 1 } else { 128 };
    if target.max_workgroup < lanes {
        return Err(LowerError::Shape {
            reason: "a workgroup larger than the target maximum",
            class: crate::RefusalClass::Impossible,
        });
    }
    let scope = if cpu {
        FoldScope::Serial
    } else {
        FoldScope::Workgroup
    };
    // Validate the legacy plan field, retaining existing refusals: a literal (the recipe has no
    // dynamic-epsilon form), finite and positive, rounded once to the
    // program's `f32`.
    let epsilon = match spec.epsilon {
        PlanEpsilon::Dynamic => {
            return Err(LowerError::Shape {
                reason: "a dynamic cross-entropy epsilon (the recipe has none)",
                class: crate::RefusalClass::Impossible,
            });
        }
        PlanEpsilon::F32(bits) => f32::from_bits(bits),
        PlanEpsilon::F64(bits) => epsilon_f32(bits),
    };
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(LowerError::Shape {
            reason: "a cross-entropy epsilon that is not finite and positive",
            class: crate::RefusalClass::Impossible,
        });
    }

    let mut p = ProgramBuilder::new(&spec.name, target, spec.tier);
    p.determinism(spec.determinism);
    let partials = p.scratch(
        &spec.scratch,
        ScalarType::F32,
        Size::lit(u64::from(rows)),
        ScratchInit::Undefined,
    );

    let tiny_partials = p.scratch(
        &format!("{}.tiny", spec.scratch),
        ScalarType::F32,
        Size::lit(u64::from(rows)),
        ScratchInit::Undefined,
    );

    // Stage: one stable, max-subtracted log-softmax loss per row.
    let mut k = KernelBuilder::new(&format!("{}.rows", spec.name));
    let logits = k.buffer(&spec.logits, ScalarType::F32, Access::Read);
    let targets = k.buffer(&spec.targets, ScalarType::F32, Access::Read);
    let row = group_x();
    let base = k.bind(mul(
        convert(row.clone(), ScalarType::U64),
        lit_u64(u64::from(width)),
    ));
    let flat = |j| Expr::arith(ArithOp::WrapAdd, base.clone(), convert(j, ScalarType::U64));
    let value = |j| logits.load(flat(j));
    let count = Size::lit(u64::from(width));
    let max = k.fold(
        FoldOp::Max,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        count.clone(),
        &value,
    );
    let exp = |j| math1(MathFn::Exp, sub(value(j), max.clone()));
    // The winning index leaves one maximum out of the exponential sum, so a
    // confident row keeps its small tail instead of rounding `1 + tail` back
    // to one before the logarithm (the host runtimes' `ln_1p` counterpart).
    let winner = k.fold(
        FoldOp::ArgMax,
        ScalarType::U32,
        scope,
        FoldOrder::defined(128),
        count.clone(),
        &value,
    );
    let tail = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        count.clone(),
        &|j: Expr| select(eq(j.clone(), winner.clone()), lit_f32(0.0), exp(j)),
    );
    // `ln(1 + tail)`: the plain logarithm rounds a small tail away (`1 + tail`
    // rounds to `1`), so below a quarter use the atanh series with
    // `u = tail / (2 + tail)`. Factor the leading term as
    // `tail * (2 / (2 + tail))` to preserve subnormal tails.
    let log_sum = {
        let denominator = add(lit_f32(2.0), tail.clone());
        let ratio = div(tail.clone(), denominator.clone());
        let square = mul(ratio.clone(), ratio);
        let series = mul(
            mul(tail.clone(), div(lit_f32(2.0), denominator)),
            add(
                lit_f32(1.0),
                mul(
                    square.clone(),
                    add(
                        lit_f32(1.0_f32 / 3.0),
                        mul(
                            square.clone(),
                            add(lit_f32(0.2), mul(square, lit_f32(1.0_f32 / 7.0))),
                        ),
                    ),
                ),
            ),
        );
        k.bind(select(
            lt(tail.clone(), lit_f32(0.25)),
            series,
            math1(MathFn::Log, add(lit_f32(1.0), tail.clone())),
        ))
    };
    let contribution = |j: Expr, tiny: bool| {
        let target = targets.load(flat(j.clone()));
        let difference = sub(value(j.clone()), max.clone());
        let product = |target: Expr| {
            select(
                lt(difference.clone(), lit_f32(-f32::MAX)),
                sub(
                    fma(
                        target.clone(),
                        value(j.clone()),
                        neg(mul(target.clone(), max.clone())),
                    ),
                    mul(target.clone(), log_sum.clone()),
                ),
                mul(target, sub(difference.clone(), log_sum.clone())),
            )
        };
        let unscaled = product(target.clone());
        let batch = convert(lit_u32(rows), ScalarType::F32);
        // Values below 2^-64 can be scaled by 2^64 without overflow.
        // Dividing only after scaling keeps their batch means representable.
        let is_tiny = lt(
            math1(MathFn::Abs, unscaled.clone()),
            lit_f32(2.0_f32.powi(-64)),
        );
        let scaled = if tiny {
            select(
                is_tiny,
                div(mul(unscaled, lit_f32(2.0_f32.powi(64))), batch),
                lit_f32(0.0),
            )
        } else {
            select(
                is_tiny,
                lit_f32(0.0),
                select(
                    lt(unscaled.clone(), lit_f32(-f32::MAX)),
                    product(div(target.clone(), batch.clone())),
                    div(unscaled, batch),
                ),
            )
        };
        select(eq(target, lit_f32(0.0)), lit_f32(0.0), scaled)
    };
    let loss = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        count,
        &|j| contribution(j, false),
    );
    let tiny_loss = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        Size::lit(u64::from(width)),
        &|j| contribution(j, true),
    );
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(partials.at(row.clone()), sub(lit_f32(0.0), loss));
        k.store(tiny_partials.at(row), sub(lit_f32(0.0), tiny_loss))
    });
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), Size::lit(u64::from(rows))),
    );
    p.span(StageSpan::First {
        reason: SpanReason::Staged,
    });

    // Stage: the cross-row mean, routed to the one-element output.
    let mut k = KernelBuilder::new(&format!("{}.mean", spec.name));
    let out = k.buffer(&spec.output, ScalarType::F32, Access::Write);
    let total = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        Size::lit(u64::from(rows)),
        &|j| partials.load(j),
    );
    let tiny_total = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        Size::lit(u64::from(rows)),
        &|j| tiny_partials.load(j),
    );
    let mean = k.bind(add(total, mul(tiny_total, lit_f32(2.0_f32.powi(-64)))));
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(out.at(lit_u32(0)), mean)
    });
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), Size::lit(1)),
    );
    p.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(p.build())
}
