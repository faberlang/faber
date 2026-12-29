//! Structural recognition only. The caller must separately prove bounds,
//! non-aliasing, termination, all intermediate arithmetic and fault behavior
//! before using an alternative schedule.
use radix_kir::ir::{ArithOp, CompareOp, Constant};
use radix_kir::program::Kernel;
use radix_kir::{Block, Expr, Place, Stmt, VarId};
use std::collections::{HashMap, HashSet};

pub struct Reduction {
    pub counter: VarId,
    pub extent: u32,
    pub alternatives: Vec<Vec<Expr>>,
}

type Env = HashMap<VarId, Expr>;

/// Prove that the selected entry domain reaches the recognized producer and
/// its output store. This is not a load-bounds or arithmetic proof.
pub fn verify_entry(kernel: &Kernel, max_start: u32) -> Result<(), String> {
    recognize(kernel)?;
    verify_entry_recognized(kernel, max_start)
}

pub(super) fn verify_entry_recognized(kernel: &Kernel, max_start: u32) -> Result<(), String> {
    use radix_kir::param::Param;
    use radix_kir::{ScalarType, Type};
    let starts: Vec<_> = kernel
        .params
        .iter()
        .filter_map(|p| match p {
            Param::Scalar {
                name,
                ty: Type::Scalar(ScalarType::I32),
            } => Some(name.as_str()),
            Param::Scalar { .. } => Some(""),
            _ => None,
        })
        .collect();
    if starts.len() != 1 || starts[0].is_empty() {
        return Err("expected one i32 start scalar".into());
    }
    let accumulator = store_accumulator(&kernel.body).ok_or("missing accumulator store")?;
    let mut state = EntryState {
        start: starts[0],
        max_start,
        values: HashMap::new(),
        loops: 0,
        stores: 0,
        output_index: None,
        accumulator,
    };
    entry_block(&kernel.body, &mut state)?;
    if state.loops != 1 || state.stores != 1 {
        return Err("entry path bypasses producer or output".into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum EntryValue {
    Int(i128, i128),
    Bool(bool),
}

struct EntryState<'a> {
    start: &'a str,
    max_start: u32,
    values: HashMap<VarId, EntryValue>,
    loops: usize,
    stores: usize,
    output_index: Option<VarId>,
    accumulator: VarId,
}

fn entry_value(expr: &Expr, state: &EntryState<'_>) -> Option<EntryValue> {
    match expr {
        Expr::Var(var) => state.values.get(var).copied(),
        Expr::ScalarOf(name) if name == state.start => {
            Some(EntryValue::Int(0, i128::from(state.max_start)))
        }
        Expr::Const(Constant::Int { value, .. }) => Some(EntryValue::Int(*value, *value)),
        Expr::Const(Constant::Bool(value)) => Some(EntryValue::Bool(*value)),
        Expr::Convert {
            value,
            to: radix_kir::ScalarType::I64,
            policy: radix_kir::ir::StorePolicy::Plain,
            ..
        } => entry_value(value, state),
        Expr::Compare(op, a, b) => {
            let (EntryValue::Int(al, ah), EntryValue::Int(bl, bh)) =
                (entry_value(a, state)?, entry_value(b, state)?)
            else {
                return None;
            };
            let result = match op {
                CompareOp::Lt if ah < bl => true,
                CompareOp::Lt if al >= bh => false,
                CompareOp::Gt if al > bh => true,
                CompareOp::Gt if ah <= bl => false,
                CompareOp::Le if ah <= bl => true,
                CompareOp::Le if al > bh => false,
                CompareOp::Ge if al >= bh => true,
                CompareOp::Ge if ah < bl => false,
                CompareOp::Eq if al == ah && al == bl && bl == bh => true,
                CompareOp::Eq if ah < bl || al > bh => false,
                CompareOp::Ne if al == ah && al == bl && bl == bh => false,
                CompareOp::Ne if ah < bl || al > bh => true,
                _ => return None,
            };
            Some(EntryValue::Bool(result))
        }
        _ => None,
    }
}

fn entry_block(block: &Block, state: &mut EntryState<'_>) -> Result<(), String> {
    for stmt in block {
        match stmt {
            Stmt::Var { .. } if state.loops == 0 => {}
            Stmt::Let { var, value } | Stmt::Assign { var, value } if state.loops == 0 => {
                if let Some(value) = entry_value(value, state) {
                    state.values.insert(*var, value);
                } else {
                    state.values.remove(var);
                }
            }
            Stmt::Let { var, value } | Stmt::Assign { var, value }
                if state.loops == 1 && state.stores == 0 =>
            {
                if state.output_index.is_some() || !flat_lane(value) {
                    return Err("unexpected post-loop computation".into());
                }
                state.output_index = Some(*var);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } if matches!(then_block.as_slice(), [Stmt::Fault(_)])
                && else_block.is_empty()
                && narrow_guard(cond) =>
            {
                if state.loops > 0 && guard_var(cond) != Some(state.accumulator) {
                    return Err("unexpected post-loop guard".into());
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } if state.loops == 0 => {
                let Some(EntryValue::Bool(take_then)) = entry_value(cond, state) else {
                    return Err("entry branch is not constant over start domain".into());
                };
                entry_block(if take_then { then_block } else { else_block }, state)?;
            }
            Stmt::Loop { .. } if state.loops == 0 && state.stores == 0 => state.loops += 1,
            Stmt::Store {
                target: Place::Buffer { index, .. },
                value,
                ..
            } if state.loops == 1 && state.stores == 0 => {
                if **index != Expr::Var(state.output_index.ok_or("missing output index")?)
                    || *value != Expr::Var(state.accumulator)
                {
                    return Err("unexpected output store".into());
                }
                state.stores += 1;
            }
            Stmt::Return if state.loops == 1 && state.stores == 1 => return Ok(()),
            _ => return Err("unexpected entry-path statement".into()),
        }
    }
    Ok(())
}

fn store_accumulator(block: &Block) -> Option<VarId> {
    for stmt in block {
        match stmt {
            Stmt::Store {
                value: Expr::Var(var),
                ..
            } => return Some(*var),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(var) =
                    store_accumulator(then_block).or_else(|| store_accumulator(else_block))
                {
                    return Some(var);
                }
            }
            _ => {}
        }
    }
    None
}

fn effects_safe(block: &Block, in_loop: bool) -> bool {
    block.iter().all(|stmt| match stmt {
        Stmt::Var { .. } | Stmt::Let { .. } | Stmt::Assign { .. } | Stmt::Store { .. } => true,
        Stmt::Return => !in_loop,
        Stmt::Break => in_loop,
        Stmt::Loop { body } if !in_loop => effects_safe(body, true),
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            if let [Stmt::Fault(fault)] = then_block.as_slice() {
                else_block.is_empty() && fault.detail.is_none() && narrow_guard(cond)
            } else {
                effects_safe(then_block, in_loop) && effects_safe(else_block, in_loop)
            }
        }
        _ => false,
    })
}

fn valid_store(block: &Block, accumulator: VarId) -> bool {
    // The common direct binding needs no expansion of the hundreds of
    // unrelated definitions preceding the loop. Count every store first;
    // anything more complex still goes through the general analysis below.
    fn direct(block: &Block, accumulator: VarId, stores: &mut usize, good: &mut bool) {
        for (i, stmt) in block.iter().enumerate() {
            match stmt {
                Stmt::Store {
                    target: Place::Buffer { index, .. },
                    value,
                    width,
                    ..
                } => {
                    *stores += 1;
                    if let (
                        Expr::Var(index),
                        Some(Stmt::Let {
                            var,
                            value: address,
                        }),
                    ) = (&**index, i.checked_sub(1).and_then(|n| block.get(n)))
                    {
                        *good = *index == *var
                            && *value == Expr::Var(accumulator)
                            && width.lanes() == 1
                            && flat_lane(address);
                    }
                }
                Stmt::Store { .. } => *stores += 1,
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    direct(then_block, accumulator, stores, good);
                    direct(else_block, accumulator, stores, good);
                }
                Stmt::Loop { body } | Stmt::For { body, .. } => {
                    direct(body, accumulator, stores, good)
                }
                _ => {}
            }
        }
    }
    let mut stores = 0;
    let mut good = false;
    direct(block, accumulator, &mut stores, &mut good);
    if stores == 1 && good {
        return true;
    }
    fn walk(block: &Block, env: &mut Env, acc: VarId, stores: &mut Vec<bool>) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                    if let Some(value) = expand(value, env, None) {
                        env.insert(*var, value);
                    } else {
                        env.remove(var);
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk(then_block, &mut env.clone(), acc, stores);
                    walk(else_block, &mut env.clone(), acc, stores);
                    for var in writes(then_block).into_iter().chain(writes(else_block)) {
                        env.remove(&var);
                    }
                }
                Stmt::Loop { body } => {
                    for var in writes(body) {
                        env.remove(&var);
                    }
                }
                Stmt::Store {
                    target: Place::Buffer { index, .. },
                    value,
                    width,
                    ..
                } => {
                    stores.push(
                        *value == Expr::Var(acc)
                            && width.lanes() == 1
                            && expand(index, env, None).is_some_and(|e| flat_lane(&e)),
                    );
                }
                Stmt::Store { .. } => stores.push(false),
                _ => {}
            }
        }
    }
    let mut stores = Vec::new();
    walk(block, &mut Env::new(), accumulator, &mut stores);
    stores == [true]
}

fn flat_lane(expr: &Expr) -> bool {
    use radix_kir::ScalarType;
    use radix_kir::ir::Axis;
    use radix_kir::ir::StorePolicy;
    fn u64_builtin(expr: &Expr, expected: Expr) -> bool {
        matches!(expr, Expr::Convert { value, to: ScalarType::U64, policy: StorePolicy::Plain, .. } if **value == expected)
    }
    match expr {
        Expr::Convert {
            value,
            to: ScalarType::I64,
            policy: StorePolicy::Plain,
            ..
        } => flat_lane(value),
        Expr::Arith(ArithOp::Add, a, b) => matches!((&**a, &**b),
            (Expr::Arith(ArithOp::Mul, group, size), thread)
                if u64_builtin(group, Expr::GroupId(Axis::X))
                && u64_builtin(size, Expr::GroupSize(Axis::X))
                && u64_builtin(thread, Expr::ThreadId(Axis::X))),
        _ => false,
    }
}

/// Recognize a single counter loop whose body updates one integer minimum.
/// This does not certify that moving or speculating any load is safe.
pub fn recognize(kernel: &Kernel) -> Result<Reduction, String> {
    let mut found = Vec::new();
    if !effects_safe(&kernel.body, false) {
        return Err("unsupported effect or fault".into());
    }
    find(&kernel.body, &mut Env::new(), &mut Vec::new(), &mut found);
    if found.len() != 1 {
        return Err(format!(
            "expected one recognized loop, found {}",
            found.len()
        ));
    }
    let (reduction, accumulator) = found.pop().unwrap();
    if !valid_store(&kernel.body, accumulator) {
        return Err("unexpected output store".into());
    }
    Ok(reduction)
}

fn find(
    block: &Block,
    env: &mut Env,
    guards: &mut Vec<Vec<Expr>>,
    found: &mut Vec<(Reduction, VarId)>,
) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                if let Some(value) = expand(value, env, None) {
                    env.insert(*var, value);
                } else {
                    env.remove(var);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                if matches!(then_block.as_slice(), [Stmt::Fault(_)]) && else_block.is_empty() {
                    let Some(var) = guard_var(cond) else { continue };
                    let mut terms = Vec::new();
                    if let Some(value) = env.get(&var) {
                        if flatten(value.clone(), VarId(u32::MAX), &mut terms).is_some() {
                            guards.push(terms);
                        } else {
                            guards.push(Vec::new());
                        }
                    } else {
                        guards.push(Vec::new());
                    }
                    continue;
                }
                let mut a = env.clone();
                let mut b = env.clone();
                find(then_block, &mut a, &mut guards.clone(), found);
                find(else_block, &mut b, &mut guards.clone(), found);
                // A branch that writes a local destroys the unconditional fact.
                for var in writes(then_block).into_iter().chain(writes(else_block)) {
                    env.remove(&var);
                }
            }
            Stmt::Loop { body } => {
                if let Some((result, acc, inner_guards)) = loop_reduction(body, env) {
                    if guards
                        .iter()
                        .chain(&inner_guards)
                        .all(|terms| subset_of_candidate(terms, &result.alternatives))
                    {
                        found.push((result, acc));
                    }
                }
                for var in writes(body) {
                    env.remove(&var);
                }
            }
            _ => {}
        }
    }
}

fn writes(block: &Block) -> HashSet<VarId> {
    let mut out = HashSet::new();
    for stmt in block {
        match stmt {
            Stmt::Assign { var, .. } => {
                out.insert(*var);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                out.extend(writes(then_block));
                out.extend(writes(else_block));
            }
            Stmt::Loop { body } | Stmt::For { body, .. } => out.extend(writes(body)),
            _ => {}
        }
    }
    out
}

fn loop_reduction(body: &Block, outer: &Env) -> Option<(Reduction, VarId, Vec<Vec<Expr>>)> {
    // Resolve only the header's aliases, leaving mutable counter variables
    // symbolic. The expected loop has a single conditional break at its tail.
    let (header, tail) = body.split_last()?;
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = header
    else {
        return None;
    };
    if !matches!(else_block.as_slice(), [Stmt::Break]) {
        return None;
    }
    let mut header_env = Env::new();
    for stmt in tail {
        if let Stmt::Let { var, value } = stmt {
            header_env.insert(*var, expand(value, &header_env, None)?);
        } else {
            return None;
        }
    }
    let Expr::Compare(CompareOp::Lt, left, right) = expand(cond, &header_env, None)? else {
        return None;
    };
    let Expr::Var(counter) = *left else {
        return None;
    };
    let Expr::Const(Constant::Int { value, .. }) = *right else {
        return None;
    };
    let extent = u32::try_from(value).ok().filter(|v| *v > 0)?;
    if !matches!(
        outer.get(&counter),
        Some(Expr::Const(Constant::Int { value: 0, .. }))
    ) {
        return None;
    }
    let mut acc = None;
    for stmt in then_block {
        if let Stmt::Let {
            value:
                Expr::Select {
                    cond,
                    then,
                    otherwise,
                },
            ..
        } = stmt
        {
            if let (Expr::Compare(CompareOp::Lt, a, b), Expr::Var(v)) = (&**cond, &**otherwise) {
                if **a == **then && **b == **otherwise {
                    if acc.is_some_and(|old| old != *v) {
                        return None;
                    }
                    acc = Some(*v);
                }
            }
        }
    }
    let acc = acc?;
    if !matches!(outer.get(&acc), Some(Expr::Const(Constant::Int { value, .. })) if *value == i128::from(i32::MAX))
    {
        return None;
    }
    let mut env = outer.clone();
    env.remove(&counter);
    env.remove(&acc);
    let mut alternatives = Vec::new();
    let mut min_aliases = HashSet::new();
    let mut updates = 0;
    let mut increments = 0;
    let mut guards = Vec::new();
    for stmt in then_block {
        // The counter must advance only after every candidate and guard.
        if increments != 0 {
            return None;
        }
        match stmt {
            Stmt::Let {
                var,
                value:
                    Expr::Select {
                        cond,
                        then,
                        otherwise,
                    },
            } => {
                if !min_aliases.is_empty() {
                    return None;
                }
                let Expr::Compare(CompareOp::Lt, a, b) = &**cond else {
                    return None;
                };
                if **a != **then || **b != **otherwise || **otherwise != Expr::Var(acc) {
                    return None;
                }
                let candidate = expand(then, &env, Some(counter))?;
                let mut terms = Vec::new();
                flatten(candidate, counter, &mut terms)?;
                alternatives.push(terms);
                min_aliases.insert(*var);
                env.remove(var);
            }
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                if *var == acc {
                    if !matches!(value, Expr::Var(v) if min_aliases.contains(v)) {
                        return None;
                    }
                    updates += 1;
                    min_aliases.clear();
                } else if *var == counter {
                    let value = expand(value, &env, Some(counter))?;
                    if !matches!(value, Expr::Arith(ArithOp::Add, a, b) if *a == Expr::Var(counter) && matches!(*b, Expr::Const(Constant::Int { value: 1, .. })))
                    {
                        return None;
                    }
                    increments += 1;
                } else if matches!(value, Expr::Var(v) if min_aliases.contains(v)) {
                    min_aliases.insert(*var);
                    env.remove(var);
                } else if let Some(value) = expand(value, &env, Some(counter)) {
                    min_aliases.remove(var);
                    env.insert(*var, value);
                } else {
                    min_aliases.remove(var);
                    env.remove(var);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } if matches!(then_block.as_slice(), [Stmt::Fault(_)])
                && else_block.is_empty()
                && narrow_guard(cond) =>
            {
                let var = guard_var(cond)?;
                if !min_aliases.contains(&var) {
                    let mut terms = Vec::new();
                    flatten(env.get(&var)?.clone(), counter, &mut terms)?;
                    guards.push(terms);
                }
            }
            _ => return None,
        }
    }
    if alternatives.is_empty()
        || updates != alternatives.len()
        || increments != 1
        || !min_aliases.is_empty()
    {
        return None;
    }
    Some((
        Reduction {
            counter,
            extent,
            alternatives,
        },
        acc,
        guards,
    ))
}

fn guard_var(expr: &Expr) -> Option<VarId> {
    if !narrow_guard(expr) {
        return None;
    }
    let Expr::Arith(_, low, _) = expr else {
        return None;
    };
    let Expr::Compare(_, value, _) = &**low else {
        return None;
    };
    let Expr::Var(var) = &**value else {
        return None;
    };
    Some(*var)
}

fn subset_of_candidate(terms: &[Expr], alternatives: &[Vec<Expr>]) -> bool {
    !terms.is_empty()
        && alternatives.iter().any(|candidate| {
            let mut rest = candidate.iter();
            terms
                .iter()
                .all(|term| rest.by_ref().any(|value| value == term))
        })
}

fn narrow_guard(expr: &Expr) -> bool {
    let Expr::Arith(ArithOp::Or, low, high) = expr else {
        return false;
    };
    let (Expr::Compare(CompareOp::Lt, lv, lo), Expr::Compare(CompareOp::Gt, hv, hi)) =
        (&**low, &**high)
    else {
        return false;
    };
    lv == hv
        && matches!(**lv, Expr::Var(_))
        && matches!(**lo, Expr::Const(Constant::Int { value, .. }) if value == i128::from(i32::MIN))
        && matches!(**hi, Expr::Const(Constant::Int { value, .. }) if value == i128::from(i32::MAX))
}

fn flatten(expr: Expr, counter: VarId, out: &mut Vec<Expr>) -> Option<()> {
    match expr {
        Expr::Arith(ArithOp::Add, a, b) => {
            flatten(*a, counter, out)?;
            flatten(*b, counter, out)
        }
        Expr::Convert {
            value,
            to: radix_kir::ScalarType::I64,
            policy: radix_kir::ir::StorePolicy::Plain,
            ..
        } if matches!(*value, Expr::Load { .. }) => flatten(*value, counter, out),
        Expr::Load { width, .. } if width.lanes() == 1 => {
            if contains_unknown_var(&expr, counter) {
                return None;
            }
            out.push(expr);
            Some(())
        }
        _ => None,
    }
}

fn contains_unknown_var(expr: &Expr, counter: VarId) -> bool {
    matches!(expr, Expr::Var(var) if *var != counter)
        || expr
            .children()
            .into_iter()
            .any(|e| contains_unknown_var(e, counter))
}

// Resolve definitions at their original statement, so later mutations cannot
// change an already-computed value. The counter remains a symbolic leaf.
fn expand(expr: &Expr, env: &Env, counter: Option<VarId>) -> Option<Expr> {
    if !within_budget(expr) {
        return None;
    }
    let expanded = match expr {
        Expr::Var(v) if Some(*v) == counter => expr.clone(),
        Expr::Var(v) => env.get(v).cloned().unwrap_or_else(|| expr.clone()),
        Expr::Const(_)
        | Expr::ScalarOf(_)
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_) => expr.clone(),
        Expr::Arith(op, a, b) => Expr::Arith(
            *op,
            Box::new(expand(a, env, counter)?),
            Box::new(expand(b, env, counter)?),
        ),
        Expr::Compare(op, a, b) => Expr::Compare(
            *op,
            Box::new(expand(a, env, counter)?),
            Box::new(expand(b, env, counter)?),
        ),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => Expr::Select {
            cond: Box::new(expand(cond, env, counter)?),
            then: Box::new(expand(then, env, counter)?),
            otherwise: Box::new(expand(otherwise, env, counter)?),
        },
        Expr::Convert {
            value,
            to,
            policy,
            rounding,
        } => Expr::Convert {
            value: Box::new(expand(value, env, counter)?),
            to: *to,
            policy: *policy,
            rounding: *rounding,
        },
        Expr::Load {
            from: Place::Buffer { param, index },
            width,
            align,
        } => Expr::Load {
            from: Place::Buffer {
                param: param.clone(),
                index: Box::new(expand(index, env, counter)?),
            },
            width: *width,
            align: *align,
        },
        _ => return None,
    };
    within_budget(&expanded).then_some(expanded)
}

fn within_budget(expr: &Expr) -> bool {
    let mut pending = vec![(expr, 0_usize)];
    let mut count = 0;
    while let Some((expr, depth)) = pending.pop() {
        count += 1;
        if count > 8192 || depth > 128 {
            return false;
        }
        pending.extend(expr.children().into_iter().map(|child| (child, depth + 1)));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use radix_kir::param::AlignFact;
    use radix_kir::types::AccessWidth;

    fn load(index: Expr) -> Expr {
        Expr::Load {
            from: Place::Buffer {
                param: "input".into(),
                index: Box::new(index),
            },
            width: AccessWidth::W1,
            align: AlignFact::Element,
        }
    }

    #[test]
    fn expands_aliases_at_definition_and_keeps_counter() {
        let counter = VarId(1);
        let mut env = Env::new();
        env.insert(VarId(2), Expr::u32(3));
        let captured = expand(&load(Expr::var(VarId(2))), &env, Some(counter)).unwrap();
        env.insert(VarId(2), Expr::u32(4));
        let indexed = expand(&load(Expr::var(counter)), &env, Some(counter)).unwrap();
        let sum = Expr::arith(ArithOp::Add, captured.clone(), indexed.clone());
        let mut terms = Vec::new();
        flatten(sum, counter, &mut terms).unwrap();
        assert_eq!(terms, vec![captured, indexed]);
        assert_ne!(terms[0], load(Expr::u32(4)));
    }

    #[test]
    fn rejects_unknown_index_variables_and_nonload_terms() {
        let mut terms = Vec::new();
        assert!(flatten(load(Expr::var(VarId(3))), VarId(1), &mut terms).is_none());
        assert!(flatten(Expr::u32(7), VarId(1), &mut terms).is_none());
    }

    #[test]
    fn part_lookup_checks_equality_after_hash_collision() {
        let one = Expr::u32(1);
        let two = Expr::u32(2);
        assert_eq!(fingerprint(&one), fingerprint(&two));
        let mut parts = Parts::default();
        parts.gather(&one);
        assert!(parts.contains(&one));
        assert!(!parts.contains(&two));
    }

    #[test]
    fn entry_interval_rejects_a_mixed_branch() {
        let state = EntryState {
            start: "start",
            max_start: 10,
            values: HashMap::new(),
            loops: 0,
            stores: 0,
            output_index: None,
            accumulator: VarId(0),
        };
        let test = |limit| {
            Expr::compare(
                CompareOp::Gt,
                Expr::ScalarOf("start".into()),
                Expr::u32(limit),
            )
        };
        assert!(matches!(
            entry_value(&test(10), &state),
            Some(EntryValue::Bool(false))
        ));
        assert!(entry_value(&test(9), &state).is_none());
    }
}

/// Refuse discarded computations unless they are part of the certified index
/// trees, a bounded candidate partial sum, or harmless control plumbing.
pub(super) fn audit_computations(
    kernel: &Kernel,
    reduction: &Reduction,
    max_start: u32,
) -> Result<(), String> {
    use radix_kir::param::Param;
    let start = kernel
        .params
        .iter()
        .find_map(|p| match p {
            Param::Scalar { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .ok_or("missing scalar")?;
    let accumulator = store_accumulator(&kernel.body).ok_or("missing accumulator")?;
    let mut parts = Parts::default();
    for candidate in &reduction.alternatives {
        for term in candidate {
            parts.gather(term);
        }
    }
    let mut state = EntryState {
        start,
        max_start,
        values: HashMap::new(),
        loops: 0,
        stores: 0,
        output_index: None,
        accumulator,
    };
    audit_block(
        &kernel.body,
        &mut Env::new(),
        &mut state,
        reduction,
        &parts,
        false,
    )
}

#[derive(Default)]
struct Parts<'a>(HashMap<u64, Vec<&'a Expr>>);

impl<'a> Parts<'a> {
    fn gather(&mut self, expr: &'a Expr) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::mem::discriminant(expr).hash(&mut hasher);
        for child in expr.children() {
            self.gather(child).hash(&mut hasher);
        }
        let hash = hasher.finish();
        let bucket = self.0.entry(hash).or_default();
        if !bucket.contains(&expr) {
            bucket.push(expr);
        }
        hash
    }

    fn contains(&self, expr: &Expr) -> bool {
        self.0
            .get(&fingerprint(expr))
            .is_some_and(|bucket| bucket.iter().any(|part| *part == expr))
    }
}

fn fingerprint(expr: &Expr) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::mem::discriminant(expr).hash(&mut hasher);
    for child in expr.children() {
        fingerprint(child).hash(&mut hasher);
    }
    hasher.finish()
}

fn audit_expr(expr: &Expr, reduction: &Reduction, parts: &Parts<'_>, accumulator: VarId) -> bool {
    if parts.contains(expr) {
        return true;
    }
    let mut terms = Vec::new();
    if flatten(expr.clone(), reduction.counter, &mut terms).is_some()
        && subset_of_candidate(&terms, &reduction.alternatives)
    {
        return true;
    }
    match expr {
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_) => true,
        Expr::Compare(_, a, b) | Expr::Arith(ArithOp::And | ArithOp::Or, a, b) => {
            audit_expr(a, reduction, parts, accumulator)
                && audit_expr(b, reduction, parts, accumulator)
        }
        Expr::Convert {
            value,
            to: radix_kir::ScalarType::I64,
            policy: radix_kir::ir::StorePolicy::Plain,
            ..
        } if matches!(&**value, Expr::ScalarOf(_)) || parts.contains(value) => {
            audit_expr(value, reduction, parts, accumulator)
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            audit_expr(cond, reduction, parts, accumulator)
                && audit_expr(then, reduction, parts, accumulator)
                && audit_expr(otherwise, reduction, parts, accumulator)
        }
        Expr::Arith(ArithOp::Add, a, b)
            if **a == Expr::Var(reduction.counter)
                && matches!(**b, Expr::Const(Constant::Int { value: 1, .. })) =>
        {
            true
        }
        _ => false,
    }
}

fn audit_block(
    block: &Block,
    env: &mut Env,
    state: &mut EntryState<'_>,
    reduction: &Reduction,
    parts: &Parts<'_>,
    inside_loop: bool,
) -> Result<(), String> {
    for stmt in block {
        match stmt {
            Stmt::Var { .. } | Stmt::Break | Stmt::Return => {}
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                let expanded =
                    expand(value, env, Some(reduction.counter)).ok_or("unsupported expression")?;
                if !audit_expr(&expanded, reduction, parts, state.accumulator) {
                    return Err(format!("unaccounted computation {expanded:?}"));
                }
                if let Some(v) = entry_value(value, state) {
                    state.values.insert(*var, v);
                } else {
                    state.values.remove(var);
                }
                if *var != state.accumulator && *var != reduction.counter {
                    env.insert(*var, expanded);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } if matches!(then_block.as_slice(), [Stmt::Fault(_)])
                && else_block.is_empty()
                && narrow_guard(cond) => {}
            Stmt::If {
                cond,
                then_block,
                else_block,
            } if !inside_loop => {
                let Some(EntryValue::Bool(take_then)) = entry_value(cond, state) else {
                    return Err("unknown entry condition".into());
                };
                audit_block(
                    if take_then { then_block } else { else_block },
                    env,
                    state,
                    reduction,
                    parts,
                    false,
                )?;
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } if inside_loop && matches!(else_block.as_slice(), [Stmt::Break]) => {
                let expanded =
                    expand(cond, env, Some(reduction.counter)).ok_or("unknown loop condition")?;
                if !audit_expr(&expanded, reduction, parts, state.accumulator) {
                    return Err("unsupported loop condition".into());
                }
                audit_block(then_block, env, state, reduction, parts, true)?;
            }
            Stmt::Loop { body } if !inside_loop => {
                audit_block(body, &mut env.clone(), state, reduction, parts, true)?;
                // Post-loop output is separately proven by verify_entry.
                return Ok(());
            }
            Stmt::Store { .. } => {}
            _ => return Err("unsupported audited statement".into()),
        }
    }
    Ok(())
}
