//! A standalone KIR program for cross-entropy: stable max-subtracted
//! softmax row losses in scratch, then a cross-row mean routed to a
//! one-element output. The emission-based recipe dispatcher binds this program
//! to the actual logits, targets and scalar-output resources.

use crate::LowerError;
use crate::kernel_plan::PlanEpsilon;
use radix_kir::build::expr::{
    add, bitcast, convert, div, eq, fma, ge, group_x, gt, le, lit_f32, lit_u32, lit_u64, lt, math1,
    mul, ne, neg, select, sub, thread_x,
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

const LN2_64: f64 = 64.0 * std::f64::consts::LN_2;
#[allow(
    clippy::cast_possible_truncation,
    reason = "intentional hi/lo f32 split of 64 * ln(2)"
)]
const LN2_64_HI: f32 = LN2_64 as f32;
#[allow(
    clippy::cast_possible_truncation,
    reason = "intentional hi/lo f32 split of 64 * ln(2)"
)]
const LN2_64_LO: f32 = (LN2_64 - LN2_64_HI as f64) as f32;
const EXP_SCALE_BITS: u32 = 64u32 << 23;
const F32_MIN_NORMAL_BITS: u32 = 0x0080_0000;
const F32_ONE_BITS: u32 = 0x3f80_0000;
const TWO_POW_NEG_64_BITS: u32 = 0x1f80_0000;
const TWO_POW_NEG_64: f32 = f32::from_bits(TWO_POW_NEG_64_BITS);
const TWO_POW_NEG_85: f32 = f32::from_bits((127u32 - 85) << 23);
// exp(-80) ~= 1.80e-35 = 2^-115.4, comfortably above f32::MIN_POSITIVE (2^-126)
// so non-tiny terms stay normal on Apple Metal GPUs where f32 subnormals FTZ.
const TINY_EXP_CUTOFF: f32 = -80.0;

fn bitand(a: Expr, b: Expr) -> Expr {
    Expr::arith(ArithOp::BitAnd, a, b)
}

fn bitor(a: Expr, b: Expr) -> Expr {
    Expr::arith(ArithOp::BitOr, a, b)
}

fn u32_add(a: Expr, b: Expr) -> Expr {
    // Convert back to U32 because legalization widens exact integer add/sub to I64.
    convert(Expr::arith(ArithOp::Add, a, b), ScalarType::U32)
}

fn u32_sub(a: Expr, b: Expr) -> Expr {
    // Convert back to U32 because legalization widens exact integer add/sub to I64.
    convert(Expr::arith(ArithOp::Sub, a, b), ScalarType::U32)
}

fn u32_shr(a: Expr, b: Expr) -> Expr {
    Expr::arith(ArithOp::Shr, a, b)
}

fn f32_mag(x: Expr) -> Expr {
    bitand(bitcast(x, ScalarType::U32), lit_u32(0x7fff_ffff))
}

fn f32_is_zero(x: Expr) -> Expr {
    eq(f32_mag(x), lit_u32(0))
}

fn u32_shl(a: Expr, b: Expr) -> Expr {
    // Convert WrapShl back to U32 because the Metal printer widens WrapShl on U32 to I64.
    convert(Expr::arith(ArithOp::WrapShl, a, b), ScalarType::U32)
}

/// Exact `x * 2^64` for `|x| < 1.0` without emitting subnormal f32 arithmetic.
fn scale_up_64(x: Expr) -> Expr {
    let bits = bitcast(x, ScalarType::U32);
    let sign = bitand(bits.clone(), lit_u32(0x8000_0000));
    let mag = bitand(bits.clone(), lit_u32(0x7fff_ffff));
    let subnormal_mag = mul(
        convert(mag.clone(), ScalarType::F32),
        lit_f32(TWO_POW_NEG_85),
    );
    let subnormal = select(
        ne(sign, lit_u32(0)),
        neg(subnormal_mag.clone()),
        subnormal_mag,
    );
    let safe_bits = select(lt(mag.clone(), lit_u32(F32_ONE_BITS)), bits, lit_u32(0));
    let normal = bitcast(u32_add(safe_bits, lit_u32(EXP_SCALE_BITS)), ScalarType::F32);
    select(lt(mag, lit_u32(F32_MIN_NORMAL_BITS)), subnormal, normal)
}

/// Exact `x * 2^-64` when the result is guaranteed normal (`exp(x) > 64`).
fn scale_down_64_normal(x: Expr) -> Expr {
    let bits = bitcast(x, ScalarType::U32);
    let sign = bitand(bits.clone(), lit_u32(0x8000_0000));
    let mag = bitand(bits, lit_u32(0x7fff_ffff));
    let safe_mag = select(
        gt(mag.clone(), lit_u32(EXP_SCALE_BITS)),
        mag,
        lit_u32(EXP_SCALE_BITS),
    );
    bitcast(
        bitor(sign, u32_sub(safe_mag, lit_u32(EXP_SCALE_BITS))),
        ScalarType::F32,
    )
}

/// Exact IEEE-754 `x * 2^-64` with round-to-nearest-even via integer bit ops.
/// Preserves subnormals, signed zero, infinities, and NaN without subnormal f32 arithmetic.
fn scale_down_64_rne(k: &mut KernelBuilder, x: Expr) -> Expr {
    let bits = k.bind(bitcast(x.clone(), ScalarType::U32));
    let sign = k.bind(bitand(bits.clone(), lit_u32(0x8000_0000)));
    let mag = k.bind(bitand(bits, lit_u32(0x7fff_ffff)));
    let exp = k.bind(u32_shr(mag.clone(), lit_u32(23)));
    let frac = k.bind(bitand(mag.clone(), lit_u32(0x007f_ffff)));

    let is_special = eq(exp.clone(), lit_u32(255));
    let is_normal = gt(exp.clone(), lit_u32(64));
    let is_subnormal = Expr::arith(
        ArithOp::And,
        ge(exp.clone(), lit_u32(41)),
        le(exp.clone(), lit_u32(64)),
    );

    let safe_normal_mag = select(is_normal.clone(), mag, lit_u32(EXP_SCALE_BITS));
    let normal = bitcast(
        bitor(
            sign.clone(),
            u32_sub(safe_normal_mag, lit_u32(EXP_SCALE_BITS)),
        ),
        ScalarType::F32,
    );

    // Clamp exponent to [41, 64] so shift is strictly in 1..=24 on every target.
    let clamped_exp = select(
        lt(exp.clone(), lit_u32(41)),
        lit_u32(41),
        select(gt(exp.clone(), lit_u32(64)), lit_u32(64), exp),
    );
    let shift = k.bind(u32_sub(lit_u32(65), clamped_exp));
    let sig = k.bind(bitor(frac, lit_u32(F32_MIN_NORMAL_BITS)));
    let q = k.bind(u32_shr(sig.clone(), shift.clone()));
    let mask = u32_sub(u32_shl(lit_u32(1), shift.clone()), lit_u32(1));
    let rem = k.bind(bitand(sig, mask));
    let half = k.bind(u32_shl(lit_u32(1), u32_sub(shift, lit_u32(1))));
    let round_up = Expr::arith(
        ArithOp::Or,
        gt(rem.clone(), half.clone()),
        Expr::arith(
            ArithOp::And,
            eq(rem, half),
            ne(bitand(q.clone(), lit_u32(1)), lit_u32(0)),
        ),
    );
    let rounded = u32_add(q, select(round_up, lit_u32(1), lit_u32(0)));
    let subnormal = bitcast(bitor(sign.clone(), rounded), ScalarType::F32);
    let signed_zero = bitcast(sign, ScalarType::F32);

    k.bind(select(
        is_special,
        x,
        select(
            is_normal,
            normal,
            select(is_subnormal, subnormal, signed_zero),
        ),
    ))
}

fn log1p_expr(tail: Expr) -> Expr {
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
    select(
        lt(tail.clone(), lit_f32(0.25)),
        series,
        math1(MathFn::Log, add(lit_f32(1.0), tail)),
    )
}

fn row_product(target: Expr, value: Expr, max: Expr, difference: Expr, log_sum: Expr) -> Expr {
    select(
        lt(difference.clone(), lit_f32(-f32::MAX)),
        sub(
            fma(target.clone(), value, neg(mul(target.clone(), max))),
            mul(target.clone(), log_sum.clone()),
        ),
        mul(target, sub(difference, log_sum)),
    )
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
    let metal_ftz = target.kind == TargetKind::Metal;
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
    let (log_sum, log_sum_tiny) = if metal_ftz {
        // Partition `j != winner` at `d = -80` so no `exp(d)` flushes to zero on Metal.
        let tail = k.fold(
            FoldOp::Sum,
            ScalarType::F32,
            scope,
            FoldOrder::defined(128),
            count.clone(),
            &|j: Expr| {
                let d = sub(value(j.clone()), max.clone());
                let term = select(
                    lt(d, lit_f32(TINY_EXP_CUTOFF)),
                    lit_f32(0.0),
                    exp(j.clone()),
                );
                select(eq(j, winner.clone()), lit_f32(0.0), term)
            },
        );
        let tiny_tail = k.fold(
            FoldOp::Sum,
            ScalarType::F32,
            scope,
            FoldOrder::defined(128),
            count.clone(),
            &|j: Expr| {
                let d = sub(value(j.clone()), max.clone());
                let shifted = add(add(d.clone(), lit_f32(LN2_64_HI)), lit_f32(LN2_64_LO));
                let term = select(
                    lt(d, lit_f32(TINY_EXP_CUTOFF)),
                    math1(MathFn::Exp, shifted),
                    lit_f32(0.0),
                );
                select(eq(j, winner.clone()), lit_f32(0.0), term)
            },
        );
        let tail_zero = f32_is_zero(tail.clone());
        let tail_small = lt(tail.clone(), lit_f32(TWO_POW_NEG_64));
        let combined_small =
            scale_down_64_normal(add(scale_up_64(tail.clone()), tiny_tail.clone()));
        let normal = k.bind(select(
            tail_zero.clone(),
            lit_f32(0.0),
            select(tail_small, combined_small, log1p_expr(tail)),
        ));
        let tiny = k.bind(select(tail_zero, tiny_tail, lit_f32(0.0)));
        (normal, Some(tiny))
    } else {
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
        (k.bind(log1p_expr(tail)), None)
    };
    let batch = convert(lit_u32(rows), ScalarType::F32);
    let contribution = |j: Expr, tiny: bool| {
        let target = targets.load(flat(j.clone()));
        let v = value(j);
        let difference = sub(v.clone(), max.clone());
        let product = |target: Expr| {
            row_product(
                target,
                v.clone(),
                max.clone(),
                difference.clone(),
                log_sum.clone(),
            )
        };
        if let Some(log_sum_tiny) = log_sum_tiny.clone() {
            // Metal FTZ-safe routing: whenever `target_exp + term_exp <= 190`
            // (so `|target * term| < 2^-62`), scale the smaller operand up by
            // `2^64` before multiplying so neither operand overflows nor flushes
            // a representable subnormal product to zero.
            let target_mag = f32_mag(target.clone());
            let target_exp = u32_shr(target_mag.clone(), lit_u32(23));
            let is_tiny_log_term = Expr::arith(
                ArithOp::And,
                eq(difference.clone(), lit_f32(0.0)),
                ne(log_sum_tiny.clone(), lit_f32(0.0)),
            );
            let u_scaled_from_log = neg(mul(target.clone(), log_sum_tiny));
            let tiny_log_fits = lt(math1(MathFn::Abs, u_scaled_from_log.clone()), lit_f32(1.0));
            let from_log = if tiny {
                select(
                    tiny_log_fits,
                    div(u_scaled_from_log, batch.clone()),
                    lit_f32(0.0),
                )
            } else {
                select(
                    tiny_log_fits,
                    lit_f32(0.0),
                    scale_down_64_normal(div(u_scaled_from_log, batch.clone())),
                )
            };

            let term = sub(difference.clone(), log_sum.clone());
            let term_exp = u32_shr(f32_mag(term.clone()), lit_u32(23));
            let product_needs_scale = Expr::arith(
                ArithOp::Or,
                le(u32_add(target_exp.clone(), term_exp.clone()), lit_u32(190)),
                Expr::arith(
                    ArithOp::Or,
                    eq(target_exp.clone(), lit_u32(0)),
                    eq(term_exp.clone(), lit_u32(0)),
                ),
            );
            let scale_target = le(target_exp.clone(), term_exp);
            let scaled_a = select(
                scale_target.clone(),
                scale_up_64(target.clone()),
                target.clone(),
            );
            let scaled_b = select(scale_target, term.clone(), scale_up_64(term.clone()));
            let u_scaled = mul(scaled_a, scaled_b);
            let tiny_fits = lt(math1(MathFn::Abs, u_scaled.clone()), lit_f32(1.0));

            let unscaled = mul(target.clone(), term);
            let normal_finite = select(
                gt(math1(MathFn::Abs, unscaled.clone()), lit_f32(f32::MAX)),
                product(div(target.clone(), batch.clone())),
                div(unscaled, batch.clone()),
            );
            let extreme_diff = if tiny {
                lit_f32(0.0)
            } else {
                let scaled_extreme = scale_down_64_normal(row_product(
                    div(scale_up_64(target.clone()), batch.clone()),
                    v.clone(),
                    max.clone(),
                    difference.clone(),
                    log_sum.clone(),
                ));
                let unscaled_extreme = product(div(target.clone(), batch.clone()));
                select(
                    Expr::arith(
                        ArithOp::And,
                        eq(lit_u32(rows), lit_u32(1)),
                        ne(target_exp.clone(), lit_u32(0)),
                    ),
                    product(target.clone()),
                    select(
                        lt(target_exp, lit_u32(63)),
                        scaled_extreme,
                        unscaled_extreme,
                    ),
                )
            };

            let from_product = if tiny {
                select(
                    Expr::arith(ArithOp::And, product_needs_scale, tiny_fits),
                    div(u_scaled, batch.clone()),
                    lit_f32(0.0),
                )
            } else {
                let scaled_normal = select(
                    tiny_fits,
                    lit_f32(0.0),
                    scale_down_64_normal(div(u_scaled, batch.clone())),
                );
                select(product_needs_scale, scaled_normal, normal_finite)
            };

            let from_diff = select(
                lt(difference, lit_f32(-f32::MAX)),
                extreme_diff,
                from_product,
            );
            let routed = select(is_tiny_log_term, from_log, from_diff);
            // Compare integer magnitude bits: Apple Metal DAZ treats subnormal floats as 0.0f.
            return select(eq(target_mag, lit_u32(0)), lit_f32(0.0), routed);
        }
        let unscaled = product(target.clone());
        // Values below 2^-64 can be scaled by 2^64 without overflow.
        // Dividing only after scaling keeps their batch means representable.
        let is_tiny = lt(
            math1(MathFn::Abs, unscaled.clone()),
            lit_f32(TWO_POW_NEG_64),
        );
        let scaled = if tiny {
            select(
                is_tiny,
                div(mul(unscaled, lit_f32(2.0_f32.powi(64))), batch.clone()),
                lit_f32(0.0),
            )
        } else {
            select(
                is_tiny,
                lit_f32(0.0),
                select(
                    lt(unscaled.clone(), lit_f32(-f32::MAX)),
                    product(div(target.clone(), batch.clone())),
                    div(unscaled, batch.clone()),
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
    let mean = if metal_ftz {
        let tiny_zero = f32_is_zero(tiny_total.clone());
        let total_zero = f32_is_zero(total.clone());
        let total_small = lt(math1(MathFn::Abs, total.clone()), lit_f32(TWO_POW_NEG_64));
        let combined_small =
            scale_down_64_rne(&mut k, add(scale_up_64(total.clone()), tiny_total.clone()));
        let scaled_tiny = scale_down_64_rne(&mut k, tiny_total);
        k.bind(select(
            tiny_zero,
            total.clone(),
            select(
                total_zero,
                scaled_tiny.clone(),
                select(total_small, combined_small, add(total, scaled_tiny)),
            ),
        ))
    } else {
        k.bind(add(total, mul(tiny_total, lit_f32(2.0_f32.powi(-64)))))
    };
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
