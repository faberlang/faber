//! Integer to `f32` conversions without binary64, for targets that have none.
//!
//! The lane lowering converts an integer into an `f32` in one rounding, as the
//! reference runner does. An explicit conversion to binary64 under one to `f32`
//! still reaches the printer as `convert<f32>(convert<f64>(x))`, and a target
//! without `f64` (Metal) cannot print the intermediate. When the integer is
//! proven to lie in `[-2^53, 2^53]` every such integer is exact in binary64, so
//! the first rounding changes nothing and the conversion is the one rounding of
//! an integer to `f32`: the same bits. This pass rewrites exactly those
//! conversions. An integer it cannot bound keeps the binary64 step, and the
//! target's capability check refuses the kernel by name as before.
//!
//! The bound comes from [`radix_kir::range`], the one interval analysis over
//! the KIR body: literals, the lane builtins, extents, lane-window words,
//! narrow cells and scalars, arithmetic (including the floored remainder,
//! which is bounded by its divisor alone), selects and clamps, range-checked
//! variables, counted loops and guarded counters. No proof of its own lives
//! here.

use radix_kir::ir::{Constant, Place, StorePolicy};
use radix_kir::param::Param;
use radix_kir::range::Facts;
use radix_kir::{Block, Expr, ScalarType, Stmt};

/// The largest magnitude that binary64 holds exactly for every integer.
const EXACT: u128 = 1 << 53;

/// Rewrite every integer to `f32` conversion of `body` whose operand is proven
/// within binary64's exact integers to the one rounding.
#[cfg(test)]
pub(super) fn exact_int_to_f32(body: &mut Block, params: &[Param]) {
    exact_int_to_f32_with_assumptions(body, params, &[]);
}

pub(super) fn exact_int_to_f32_with_assumptions(
    body: &mut Block,
    params: &[Param],
    assumptions: &[Expr],
) {
    let mut facts = Facts::analyze_with_assumptions(body, params, None, assumptions);
    rewrite_block(body, &mut facts);
}

fn rewrite_block(block: &mut Block, facts: &mut Facts) {
    let mut marks = Vec::new();
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                rewrite(value, facts);
                facts.pin_let(*var, value);
            }
            Stmt::Assign { var, value } => {
                rewrite(value, facts);
                facts.invalidate_flow_var(*var);
            }
            Stmt::Store { target, value, .. } => {
                rewrite_place(target, facts);
                rewrite(value, facts);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                rewrite(cond, facts);
                let pre_flow = facts.snapshot_flow();
                let then_mark = facts.push_flow_guard(cond, true);
                rewrite_block(then_block, facts);
                facts.pop_guards(then_mark);
                facts.restore_flow(pre_flow);

                let pre_flow = facts.snapshot_flow();
                let else_mark = facts.push_flow_guard(cond, false);
                rewrite_block(else_block, facts);
                facts.pop_guards(else_mark);
                facts.restore_flow(pre_flow);

                if radix_kir::range::block_exits_arm(then_block)
                    && !radix_kir::range::block_exits_arm(else_block)
                {
                    marks.push(facts.push_flow_guard(cond, false));
                    facts.invalidate_assigned_in(else_block);
                } else if radix_kir::range::block_exits_arm(else_block)
                    && !radix_kir::range::block_exits_arm(then_block)
                {
                    marks.push(facts.push_flow_guard(cond, true));
                    facts.invalidate_assigned_in(then_block);
                } else {
                    facts.invalidate_assigned_in(then_block);
                    facts.invalidate_assigned_in(else_block);
                }
            }
            Stmt::For {
                var,
                from,
                to,
                body,
                ..
            } => {
                rewrite(from, facts);
                rewrite(to, facts);
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(body);
                let loop_mark = facts.push_for_guard(*var, from, to);
                rewrite_block(body, facts);
                facts.pop_guards(loop_mark);
                facts.restore_flow(pre_flow);
                facts.invalidate_assigned_in(body);
                facts.invalidate_flow_var(*var);
            }
            Stmt::Loop { body } => {
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(body);
                rewrite_block(body, facts);
                facts.restore_flow(pre_flow);
                facts.invalidate_assigned_in(body);
            }
            Stmt::Atomic {
                target,
                value,
                expected,
                result,
                ..
            } => {
                rewrite_place(target, facts);
                rewrite(value, facts);
                if let Some(expected) = expected {
                    rewrite(expected, facts);
                }
                if let Some(var) = result {
                    facts.invalidate_flow_var(*var);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &mut record.detail {
                    rewrite(detail, facts);
                }
            }
            _ => {}
        }
    }
    for mark in marks.into_iter().rev() {
        facts.pop_guards(mark);
    }
}

fn rewrite_place(place: &mut Place, facts: &mut Facts) {
    match place {
        Place::Buffer { index, .. }
        | Place::Shared { index, .. }
        | Place::Private { index, .. }
        | Place::Scratch { index, .. } => rewrite(index, facts),
    }
}

fn rewrite(expr: &mut Expr, facts: &mut Facts) {
    match expr {
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => {}
        Expr::Unary(_, a)
        | Expr::Convert { value: a, .. }
        | Expr::Bitcast { value: a, .. }
        | Expr::FloatFromBits { bits: a, .. }
        | Expr::FloatToBits { value: a, .. }
        | Expr::Extract { vector: a, .. } => rewrite(a, facts),
        Expr::Arith(_, a, b)
        | Expr::Compare(_, a, b)
        | Expr::Dot { a, b, .. }
        | Expr::MulHi(a, b)
        | Expr::Word {
            op: _,
            carrier: _,
            a,
            b,
        }
        | Expr::Overflows {
            op: _,
            carrier: _,
            a,
            b,
        }
        | Expr::SubgroupBroadcast { value: a, lane: b }
        | Expr::SubgroupShuffle {
            value: a,
            src_lane: b,
        } => {
            rewrite(a, facts);
            rewrite(b, facts);
        }
        Expr::WorkgroupBroadcast { value } => rewrite(value, facts),
        Expr::IntDot { a, b, acc, .. } => {
            rewrite(a, facts);
            rewrite(b, facts);
            rewrite(acc, facts);
        }
        Expr::Fma(a, b, c)
        | Expr::Select {
            cond: a,
            then: b,
            otherwise: c,
        } => {
            rewrite(a, facts);
            rewrite(b, facts);
            rewrite(c, facts);
        }
        Expr::Math { args, .. } | Expr::Decimal { args, .. } => {
            for arg in args {
                rewrite(arg, facts);
            }
        }
        Expr::Pack { lanes } => {
            for lane in lanes {
                rewrite(lane, facts);
            }
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => rewrite_place(from, facts),
    }
    // `convert<f32>(convert<f64>(x))` of an integer `x` within binary64's
    // exact range is `convert<f32>(x)`.
    if let Expr::Convert {
        value,
        to: ScalarType::F32,
        policy: StorePolicy::Plain,
        ..
    } = expr
        && let Expr::Convert {
            value: inner,
            to: ScalarType::F64,
            policy: StorePolicy::Plain,
            ..
        } = value.as_mut()
        && facts
            .bound(inner.as_ref())
            .is_some_and(|bound| bound <= EXACT)
    {
        let inner = std::mem::replace(inner.as_mut(), Expr::Const(Constant::Bool(false)));
        **value = inner;
    }
}

#[cfg(test)]
#[path = "exact_f32_test.rs"]
mod tests;
