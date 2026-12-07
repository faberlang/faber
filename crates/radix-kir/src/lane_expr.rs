//! Shared recognisers for lane expressions used by ownership and read-window proofs.
use crate::ir::{ArithOp, Axis, Constant, Expr, StorePolicy};
use crate::program::Stage;
use crate::types::ScalarType;
use std::collections::HashMap;

pub fn resolve<'a>(e: &'a Expr, aliases: &'a HashMap<crate::ir::VarId, Expr>) -> &'a Expr {
    let mut e = e;
    for _ in 0..=aliases.len().saturating_mul(2) {
        if let Expr::Var(v) = e
            && let Some(value) = aliases.get(v)
        {
            e = value;
        } else if let Expr::Convert {
            value,
            to: ScalarType::I64,
            policy: StorePolicy::Plain,
            ..
        } = e
        {
            e = value;
        } else if let Expr::Convert {
            value,
            to: ScalarType::U64,
            policy: StorePolicy::Plain,
            ..
        } = e
            && unsigned_word(value, aliases)
        {
            e = value;
        } else {
            break;
        }
    }
    e
}

fn unsigned_word(e: &Expr, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
    matches!(
        resolve(e, aliases),
        Expr::ThreadId(_) | Expr::GroupId(_) | Expr::GroupSize(_)
    ) || matches!(resolve(e, aliases), Expr::Extract { vector, .. }
            if matches!(resolve(vector, aliases), Expr::RangeOf(_) | Expr::SlabOriginOf(_)))
}

pub(crate) fn literal(e: &Expr, aliases: &HashMap<crate::ir::VarId, Expr>) -> Option<u64> {
    match resolve(e, aliases) {
        Expr::Const(Constant::Int { value, .. }) => u64::try_from(*value).ok(),
        _ => None,
    }
}

fn thread(e: &Expr, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
    matches!(resolve(e, aliases), Expr::ThreadId(Axis::X))
}
fn group_offset(e: &Expr, stage: &Stage, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
    if let Expr::Arith(ArithOp::Mul, a, b) = resolve(e, aliases) {
        let group = |e| matches!(resolve(e, aliases), Expr::GroupId(Axis::X));
        let size = |e| {
            matches!(resolve(e, aliases), Expr::GroupSize(Axis::X))
                || literal(e, aliases)
                    .is_some_and(|n| stage.launch.workgroup[0].literal() == Ok(Some(n)))
        };
        (group(a) && size(b)) || (group(b) && size(a))
    } else {
        false
    }
}
fn position(e: &Expr, stage: &Stage, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
    // A wide stage carries the same `group * group_size + thread` form in a
    // `u64` carrier: each word widened first, so no product wraps.
    let e = match resolve(e, aliases) {
        Expr::Convert {
            value,
            to: ScalarType::U64,
            policy: StorePolicy::Plain,
            ..
        } => value,
        e => e,
    };
    if thread(e, aliases) && stage.launch.grid[0].literal() == Ok(Some(1)) {
        return true;
    }
    if let Expr::Arith(ArithOp::Add, a, b) = resolve(e, aliases) {
        return (thread(a, aliases) && group_offset(b, stage, aliases))
            || (thread(b, aliases) && group_offset(a, stage, aliases));
    }
    false
}

pub fn lane(
    e: &Expr,
    shared: bool,
    stage: &Stage,
    window: Option<&str>,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> bool {
    if shared {
        return thread(e, aliases);
    }
    if window.is_none() {
        return position(e, stage, aliases);
    }
    let first = |e: &Expr| {
        let Some(window) = window else {
            return false;
        };
        matches!(resolve(e, aliases), Expr::Extract { vector, lane: 0 }
            if matches!(resolve(vector, aliases), Expr::RangeOf(name) if name == window))
    };
    if let Expr::Arith(ArithOp::Add, a, b) = resolve(e, aliases) {
        return (first(a) && position(b, stage, aliases))
            || (first(b) && position(a, stage, aliases));
    }
    false
}

pub(crate) fn slab_origin(
    e: &Expr,
    buffer: &str,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> bool {
    matches!(resolve(e, aliases), Expr::Extract { vector, lane: 0 }
        if matches!(resolve(vector, aliases), Expr::SlabOriginOf(name) if name == buffer))
}

/// Signed compile-time integer literal, including a unary minus.
pub(crate) fn signed_literal(e: &Expr, aliases: &HashMap<crate::ir::VarId, Expr>) -> Option<i128> {
    match resolve(e, aliases) {
        Expr::Const(Constant::Int { value, .. }) => Some(*value),
        Expr::Unary(crate::ir::UnaryOp::Neg, value) => {
            signed_literal(value, aliases)?.checked_neg()
        }
        _ => None,
    }
}

pub(crate) fn arith<'a>(
    e: &'a Expr,
    op: ArithOp,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
) -> Option<(&'a Expr, &'a Expr)> {
    match resolve(e, aliases) {
        Expr::Arith(found, a, b) if *found == op => Some((a, b)),
        _ => None,
    }
}

/// Recognize the exact expansion inside a pointwise-extremum identity marker.
/// The operands must be variables or literals, so replacing repeated reads with one cannot
/// change memory observations. Both the general and proven-finite forms occur.
pub fn pointwise_extremum(expr: &Expr) -> Option<(&Expr, &Expr, bool, bool)> {
    use crate::build::expr as e;
    use crate::ir::CompareOp;
    let ordered = if let Expr::Select {
        cond,
        then: a,
        otherwise,
    } = expr
        && let Expr::Compare(CompareOp::Ne, x, y) = cond.as_ref()
        && x == y
        && x == a
        && let Expr::Select {
            cond,
            then: b,
            otherwise: ordered,
        } = otherwise.as_ref()
        && let Expr::Compare(CompareOp::Ne, x, y) = cond.as_ref()
        && x == y
        && x == b
    {
        (ordered.as_ref(), Some((a.as_ref(), b.as_ref())))
    } else {
        (expr, None)
    };
    let Expr::Select {
        cond,
        then: b,
        otherwise: _,
    } = ordered.0
    else {
        return None;
    };
    let Expr::Compare(op @ (CompareOp::Gt | CompareOp::Lt), x, a) = cond.as_ref() else {
        return None;
    };
    let stable = |e: &Expr| matches!(e, Expr::Var(_) | Expr::Const(Constant::Float { .. }));
    if x != b || !stable(a) || !stable(b) {
        return None;
    }
    let (a, b) = (a.as_ref(), b.as_ref());
    if ordered.1.is_some_and(|pair| pair != (a, b)) {
        return None;
    }
    let greater = *op == CompareOp::Gt;
    let zeros = if greater {
        e::add(a.clone(), b.clone())
    } else {
        e::neg(e::add(e::neg(a.clone()), e::neg(b.clone())))
    };
    for zero in [e::lit_f32(0.0), e::lit_f64(0.0)] {
        let tie = e::select(e::eq(a.clone(), zero), zeros.clone(), a.clone());
        let expected = e::select(
            Expr::compare(*op, b.clone(), a.clone()),
            b.clone(),
            e::select(Expr::compare(*op, a.clone(), b.clone()), a.clone(), tie),
        );
        if *ordered.0 == expected {
            return Some((a, b, greater, ordered.1.is_some()));
        }
    }
    None
}
