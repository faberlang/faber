//! Fail-closed proof of the packed intersection reduction.
//!
//! The caller supplies a decoded KIR program and must bind buffers of the
//! required size without aliasing. Entry and exit recognition establishes the
//! launch, scalar admission, initial state and packed store. The loop proof
//! checks the complete effects and dataflow, matches both population counts,
//! and bounds the addresses and accumulation. Code generation and dispatch
//! remain responsible for honoring the resulting plan and its buffer contract.
#[path = "ends.rs"]
mod ends;
#[path = "intersection.rs"]
mod intersection;
#[path = "popcount.rs"]
mod popcount;
#[path = "resolve.rs"]
mod resolve;
use radix_kir::ir::{ArithOp, CompareOp, Constant, Rounding, StorePolicy};
use radix_kir::{Expr, ScalarType, Stmt, VarId};
use resolve::{Env, expand};
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct Plan {
    pub width: u32,
    pub rows: u32,
    pub words: u32,
    pub stride: u32,
    pub offsets: [u32; 5],
    pub optional_count: u32,
    pub pack: u32,
    pub max_base: u32,
}

fn i(n: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value: n,
    })
}
fn u(n: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::U64,
        value: n,
    })
}
fn ar(op: ArithOp, a: Expr, b: Expr) -> Expr {
    Expr::Arith(op, Box::new(a), Box::new(b))
}
fn cmp(op: CompareOp, a: Expr, b: Expr) -> Expr {
    Expr::Compare(op, Box::new(a), Box::new(b))
}
fn cv(to: ScalarType, e: Expr) -> Expr {
    Expr::Convert {
        value: Box::new(e),
        to,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    }
}
fn var(v: VarId) -> Expr {
    Expr::Var(v)
}
fn fault_only(t: &[Stmt], e: &[Stmt]) -> bool {
    matches!(t, [Stmt::Fault(_)]) && e.is_empty()
}
fn binding(stmt: &Stmt, ends: &ends::Ends<'_>, used: &mut HashSet<VarId>) -> bool {
    match stmt {
        Stmt::Let { var, .. } => !ends.declarations.contains_key(var) && used.insert(*var),
        Stmt::Assign { var, .. } => matches!(
            ends.declarations.get(var),
            Some(radix_kir::Type::Scalar(ScalarType::I64 | ScalarType::U64))
        ),
        _ => false,
    }
}
fn expression_type(expr: &Expr, ends: &ends::Ends<'_>) -> Option<ScalarType> {
    match expr {
        Expr::Var(v) => match ends.declarations.get(v)? {
            radix_kir::Type::Scalar(t) => Some(*t),
            _ => None,
        },
        Expr::Const(Constant::Int { ty, .. }) => Some(*ty),
        Expr::Const(Constant::Bool(_)) => Some(ScalarType::Bool),
        Expr::ScalarOf(name) if name == &ends.start || name == &ends.selector => {
            Some(ScalarType::I32)
        }
        Expr::Convert { value, to, .. } => {
            expression_type(value, ends)?;
            Some(*to)
        }
        Expr::Arith(_, a, b) => {
            let ty = expression_type(a, ends)?;
            (expression_type(b, ends)? == ty).then_some(ty)
        }
        Expr::Compare(_, a, b) => {
            let ty = expression_type(a, ends)?;
            (expression_type(b, ends)? == ty).then_some(ScalarType::Bool)
        }
        Expr::Load {
            from: radix_kir::Place::Buffer { param, index },
            ..
        } if param == &ends.input || param == &ends.event => {
            expression_type(index, ends)?;
            Some(ScalarType::U32)
        }
        _ => None,
    }
}
fn assignment_type(stmt: &Stmt, expr: &Expr, ends: &ends::Ends<'_>) -> bool {
    match stmt {
        Stmt::Assign { var, .. } => {
            expression_type(expr, ends)
                .map(radix_kir::Type::Scalar)
                .as_ref()
                == ends.declarations.get(var)
        }
        _ => expression_type(expr, ends).is_some(),
    }
}
fn contains(root: &Expr, needle: &Expr) -> bool {
    if root == needle {
        return true;
    }
    match root {
        Expr::Unary(_, a) | Expr::Convert { value: a, .. } => contains(a, needle),
        Expr::Arith(_, a, b) | Expr::Compare(_, a, b) => contains(a, needle) || contains(b, needle),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => contains(cond, needle) || contains(then, needle) || contains(otherwise, needle),
        Expr::Load {
            from: radix_kir::Place::Buffer { index, .. },
            ..
        } => contains(index, needle),
        _ => false,
    }
}
fn word_count(e: &Expr, input: &Expr) -> bool {
    let Some(mask) = popcount::match_native_popcount(e) else {
        return false;
    };
    *mask
        == ar(
            ArithOp::BitAnd,
            cv(ScalarType::U64, input.clone()),
            u(4294967295),
        )
}
fn event_input(e: &Expr, inter: VarId, event: &str, counter: VarId) -> bool {
    let Expr::Arith(ArithOp::BitAnd, a, b) = e else {
        return false;
    };
    if **a != var(inter) {
        return false;
    }
    let Expr::Convert {
        value,
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    } = &**b
    else {
        return false;
    };
    matches!(
        &**value,
        Expr::Load {
            from: radix_kir::Place::Buffer { param, index },
            width: radix_kir::types::AccessWidth::W1,
            ..
        } if param == event && **index == var(counter)
    )
}

pub fn recognize(program: &radix_kir::Program, width: u32, rows: u32) -> Result<Plan, String> {
    let ends = ends::verify_ends(program, width, rows)?;
    let fail = || "unrecognized reduction loop".to_owned();
    let (last, header) = ends.loop_body.split_last().ok_or_else(fail)?;
    let mut env = Env::new();
    let mut used = ends.bound_lets.clone();
    let mut leaves = vec![ends.counter, ends.accumulators[0], ends.accumulators[1]];
    leaves.extend(ends.coords);
    for s in header {
        match s {
            Stmt::Let { var, value } => {
                if !binding(s, &ends, &mut used) {
                    return Err(fail());
                }
                let e = expand(value, &env, &leaves).ok_or_else(fail)?;
                if !assignment_type(s, &e, &ends) {
                    return Err(fail());
                }
                env.insert(*var, e);
            }
            _ => return Err(fail()),
        }
    }
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = last
    else {
        return Err(fail());
    };
    if !matches!(else_block.as_slice(), [Stmt::Break]) {
        return Err(fail());
    }
    let Expr::Compare(CompareOp::Lt, a, b) = expand(cond, &env, &leaves).ok_or_else(fail)? else {
        return Err(fail());
    };
    if *a != var(ends.counter) {
        return Err(fail());
    }
    let Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    }) = *b
    else {
        return Err(fail());
    };
    let words = u32::try_from(value).map_err(|_| fail())?;
    if words == 0 {
        return Err(fail());
    }
    let header_condition = cmp(CompareOp::Lt, var(ends.counter), i(value));
    if env.values().any(|e| !contains(&header_condition, e)) {
        return Err("loop header has unproved computations".into());
    }
    let mut values: Vec<Expr> = Vec::new();
    let mut outside_values: Vec<Expr> = Vec::new();
    let mut optional_load: Option<Expr> = None;
    let mut anchors: Vec<Expr> = Vec::new();
    let mut inter = None;
    let mut layout = None;
    let mut opt = None;
    let mut sums: [Option<Expr>; 2] = [None, None];
    let mut guard_inputs = Vec::new();
    let mut guard_sums = Vec::new();
    let mut increment = false;
    for (position, s) in then_block.iter().enumerate() {
        match s {
            Stmt::Let { var: v, value } | Stmt::Assign { var: v, value } => {
                if !binding(s, &ends, &mut used) {
                    return Err(fail());
                }
                let e = expand(value, &env, &leaves).ok_or_else(fail)?;
                if !assignment_type(s, &e, &ends) {
                    return Err(fail());
                }
                if ends.coords.contains(v) {
                    return Err(fail());
                }
                if inter == Some(*v) {
                    return Err("intersection changed after selector branch".into());
                }
                if *v == ends.counter {
                    if increment
                        || position + 1 != then_block.len()
                        || sums.iter().any(Option::is_none)
                        || e != ar(ArithOp::Add, var(*v), i(1))
                    {
                        return Err(fail());
                    }
                    increment = true;
                    anchors.push(e.clone());
                } else if let Some(idx) = ends.accumulators.iter().position(|a| a == v) {
                    if sums[idx].is_some() {
                        return Err(fail());
                    }
                    let Expr::Arith(ArithOp::Add, a, b) = &e else {
                        return Err(fail());
                    };
                    if **a != var(*v) {
                        return Err(fail());
                    }
                    let iv = inter.ok_or_else(fail)?;
                    let Some(mask) = popcount::match_native_popcount(b) else {
                        return Err(fail());
                    };
                    let Expr::Arith(ArithOp::BitAnd, input, constant) = mask else {
                        return Err(fail());
                    };
                    if **constant != u(4294967295) {
                        return Err(fail());
                    }
                    let Expr::Convert {
                        value: input,
                        to: ScalarType::U64,
                        policy: StorePolicy::Plain,
                        rounding: Rounding::NearestEven,
                    } = &**input
                    else {
                        return Err(fail());
                    };
                    if (idx == 0 && **input != var(iv))
                        || (idx == 1 && !event_input(input, iv, &ends.event, ends.counter))
                        || !word_count(b, input)
                    {
                        return Err(fail());
                    }
                    sums[idx] = Some(e.clone());
                    anchors.push(e.clone());
                } else if let Some((pitch, offsets)) =
                    intersection::mandatory(&e, &ends.input, ends.counter, ends.coords, &ends.start)
                {
                    if layout.is_none() {
                        layout = Some((pitch, offsets));
                    }
                }
                values.push(e.clone());
                outside_values.push(e.clone());
                env.insert(*v, e);
            }
            Stmt::If {
                cond,
                then_block: tb,
                else_block: eb,
            } if !fault_only(tb, eb) => {
                if inter.is_some() || !eb.is_empty() {
                    return Err(fail());
                }
                let Stmt::Assign { var: iv, .. } = tb.last().ok_or_else(fail)? else {
                    return Err(fail());
                };
                if ends.coords.contains(iv) || ends.accumulators.contains(iv) || *iv == ends.counter
                {
                    return Err(fail());
                }
                let (pitch, offsets) = layout.ok_or_else(fail)?;
                let base = env.get(iv).ok_or_else(fail)?.clone();
                if intersection::mandatory(
                    &base,
                    &ends.input,
                    ends.counter,
                    ends.coords,
                    &ends.start,
                ) != Some((pitch, offsets))
                {
                    return Err(fail());
                }
                let want = cmp(
                    CompareOp::Ge,
                    cv(ScalarType::I64, Expr::ScalarOf(ends.selector.clone())),
                    i(0),
                );
                if expand(cond, &env, &leaves).as_ref() != Some(&want) {
                    return Err(fail());
                }
                anchors.push(base);
                anchors.push(want);
                leaves.push(*iv);
                inter = Some(*iv);
                let mut branch_env = env.clone();
                for (branch_position, x) in tb.iter().enumerate() {
                    match x {
                        Stmt::Let { var: v, value } | Stmt::Assign { var: v, value } => {
                            if !binding(x, &ends, &mut used) {
                                return Err(fail());
                            }
                            if branch_position + 1 == tb.len() {
                                if !matches!(x, Stmt::Assign { .. }) || *v != *iv {
                                    return Err(fail());
                                }
                            } else if !matches!(x, Stmt::Let { .. }) {
                                return Err(fail());
                            }
                            if ends.coords.contains(v)
                                || ends.accumulators.contains(v)
                                || *v == ends.counter
                            {
                                return Err(fail());
                            }
                            let e = expand(value, &branch_env, &leaves).ok_or_else(fail)?;
                            if !assignment_type(x, &e, &ends) {
                                return Err(fail());
                            }
                            if *v == *iv {
                                if opt.is_some() {
                                    return Err(fail());
                                }
                                opt = intersection::optional(
                                    &e,
                                    *iv,
                                    &ends.input,
                                    ends.counter,
                                    &ends.selector,
                                    pitch,
                                );
                                if opt.is_none() {
                                    return Err(fail());
                                }
                                let Expr::Arith(ArithOp::BitAnd, _, term) = &e else {
                                    return Err(fail());
                                };
                                let Expr::Convert { value: load, .. } = &**term else {
                                    return Err(fail());
                                };
                                optional_load = Some((**load).clone());
                                anchors.push(e.clone());
                            }
                            values.push(e.clone());
                            branch_env.insert(*v, e);
                        }
                        _ => return Err(fail()),
                    }
                }
            }
            Stmt::If {
                cond,
                then_block: tb,
                else_block: eb,
            } => {
                if !fault_only(tb, eb) {
                    return Err(fail());
                }
                let e = expand(cond, &env, &leaves).ok_or_else(fail)?;
                if let Expr::Compare(CompareOp::Ge, a, b) = &e {
                    if **b != u(4294967296) {
                        return Err(fail());
                    }
                    guard_inputs.push((**a).clone());
                } else if let Expr::Arith(ArithOp::Or, a, b) = &e {
                    let Expr::Compare(CompareOp::Lt, x, lo) = &**a else {
                        return Err(fail());
                    };
                    let Expr::Compare(CompareOp::Gt, y, hi) = &**b else {
                        return Err(fail());
                    };
                    if x != y || **lo != i(0) || **hi != i(4294967295) {
                        return Err(fail());
                    }
                    let Expr::Arith(ArithOp::Add, acc, _) = &**x else {
                        return Err(fail());
                    };
                    let Expr::Var(acc) = &**acc else {
                        return Err(fail());
                    };
                    let Some(index) = ends.accumulators.iter().position(|v| v == acc) else {
                        return Err(fail());
                    };
                    if sums[index].is_some() {
                        return Err("range guard follows accumulator update".into());
                    }
                    guard_sums.push((**x).clone());
                } else {
                    return Err(fail());
                }
                anchors.push(e);
            }
            _ => return Err(fail()),
        }
    }
    let iv = inter.ok_or_else(fail)?;
    let (stride, offs) = layout.ok_or_else(fail)?;
    let (s0, s1) = (
        sums[0].as_ref().ok_or_else(fail)?,
        sums[1].as_ref().ok_or_else(fail)?,
    );
    if !increment
        || guard_inputs.len() != 2
        || guard_sums.len() != 2
        || !guard_sums.contains(s0)
        || !guard_sums.contains(s1)
    {
        return Err(fail());
    }
    let has_intersection_guard = guard_inputs
        .iter()
        .any(|e| *e == cv(ScalarType::U64, var(iv)));
    let has_event_guard = guard_inputs.iter().any(|e| {
        matches!(
            e,
            Expr::Convert {
                value,
                to: ScalarType::U64,
                policy: StorePolicy::Plain,
                rounding: Rounding::NearestEven,
            } if event_input(value, iv, &ends.event, ends.counter)
        )
    });
    if !has_intersection_guard || !has_event_guard {
        return Err(fail());
    }
    if values
        .iter()
        .any(|v| !anchors.iter().any(|a| contains(a, v)))
    {
        return Err("loop has unproved computations".into());
    }
    let optional_load = optional_load.ok_or_else(fail)?;
    if outside_values.iter().any(|v| contains(v, &optional_load)) {
        return Err("optional input accessed outside selector branch".into());
    }
    let pack = u32::try_from(ends.pack_multiplier).map_err(|_| fail())?;
    let count = u64::from(words) * 32;
    if count >= u64::from(pack)
        || count
            .checked_mul(u64::from(pack) + 1)
            .is_none_or(|n| n > u64::from(u32::MAX))
    {
        return Err("reduction bounds exceed packed score".into());
    }
    let optional_count = ends.optional_count;
    let offsets = [offs[0], offs[1], offs[2], offs[3], opt.ok_or_else(fail)?];
    if offsets.iter().enumerate().any(|(j, o)| {
        u64::from(*o) + u64::from(if j == 4 { optional_count } else { width }) > u64::from(stride)
    }) || u64::from(words) * u64::from(stride) > u64::from(u32::MAX)
    {
        return Err("input addressing exceeds bounds".into());
    }
    Ok(Plan {
        width,
        rows,
        words,
        stride,
        offsets,
        optional_count,
        pack,
        max_base: width - rows,
    })
}
