//! Decide where the signed-word arithmetic currently used by device printers
//! is a faithful carrier. Ruling 17 permits exact integers in
//! [`crate::semantics::INTEGER_ENVELOPE`]; until a target has a wider carrier,
//! an unproven intermediate outside `i64` must be refused unless it lands
//! directly in a Plain/Trapping `i64`-or-narrower destination or a checked
//! index whose immediate bounds guards make the signed overflow trap faithful.
//! This is the shared KIR admission point for that gap.
use crate::ir::{ArithOp, Block, CompareOp, Constant, Expr, Place, Stmt, StorePolicy, VarId};
use crate::param::Param;
use crate::program::{INDEX_LIMIT, Scratch, Stage};
use crate::range::Facts;
use crate::semantics::integer_range;
use crate::types::{ElemType, Type};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Signed-word arithmetic sites that need a carrier wider than `i64` before
/// their eventual landing. Sites whose interval is proven to stay in `i64`
/// are omitted. The strings are stable capability-report details.
pub(crate) fn wide_carrier_sites(stage: &Stage, scratch: &[Scratch]) -> Vec<&'static str> {
    let Some(kernel) = stage.kernel() else {
        return Vec::new();
    };
    let sites = crate::typing::signed_word_sites(kernel, scratch);
    if sites.is_empty() {
        return Vec::new();
    }
    let mut facts = Facts::analyze_kernel(kernel, Some(&stage.launch));
    let single_defs = single_definitions(&kernel.body);
    let checked_indices = checked_index_lets(&kernel.body, &single_defs);
    let mut vars = HashMap::new();
    let mut lets: HashMap<VarId, &Expr> = HashMap::new();
    let mut uses: HashMap<VarId, Vec<UseKind>> = HashMap::new();
    collect_declarations_and_uses(
        &kernel.body,
        kernel,
        scratch,
        &single_defs,
        &mut vars,
        &mut lets,
        &mut uses,
    );
    let eligible = eligible_lets(&lets, &uses);
    let eligible_indices = eligible_index_lets(&lets, &uses, &checked_indices);
    let mut landed = HashSet::new();
    let entry_flow = facts.snapshot_flow();
    inspect_landings(
        &kernel.body,
        kernel,
        scratch,
        &vars,
        &lets,
        &eligible,
        &eligible_indices,
        &checked_indices,
        &sites,
        &mut facts,
        &mut landed,
    );
    facts.restore_flow(entry_flow);
    let mut missing = Vec::new();
    collect_unproven_sites(&kernel.body, &sites, &landed, &mut facts, &mut missing);
    missing.sort_unstable();
    missing.dedup();
    missing
}

#[derive(Clone, Copy)]
enum UseKind {
    Landing,
    Index,
    IndexCheck,
    CheckedIndexInput(VarId),
    IndexBranch(usize),
    IndexGuard(usize),
    IndexGuardInput(VarId),
    IndexPredicate(usize),
    IndexPredicateInput(VarId),
    LetInput(VarId),
    IndexLetInput(VarId),
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundsCheck {
    Negative,
    Upper,
}

fn bounds_check(stmt: &Stmt) -> Option<(VarId, BoundsCheck)> {
    let Stmt::If {
        cond: Expr::Compare(op, left, right),
        then_block,
        else_block,
    } = stmt
    else {
        return None;
    };
    let Expr::Var(var) = left.as_ref() else {
        return None;
    };
    let fault_matches = matches!(
        then_block.as_slice(),
        [Stmt::Fault(record)]
            if record.code == crate::ir::FAULT_FATAL_BOUNDS
                && matches!(record.detail.as_ref(), Some(Expr::Var(detail)) if detail == var)
    );
    if !fault_matches || !else_block.is_empty() {
        return None;
    }
    match (*op, right.as_ref()) {
        (CompareOp::Lt, Expr::Const(Constant::Int { value: 0, .. })) => {
            Some((*var, BoundsCheck::Negative))
        }
        (CompareOp::Ge, _) => Some((*var, BoundsCheck::Upper)),
        _ => None,
    }
}

fn single_definitions(block: &Block) -> HashSet<VarId> {
    let mut counts = HashMap::new();
    count_definitions(block, &mut counts);
    counts
        .into_iter()
        .filter_map(|(var, count)| (count == 1).then_some(var))
        .collect()
}

fn count_definitions(block: &Block, counts: &mut HashMap<VarId, usize>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, .. } | Stmt::Assign { var, .. } => {
                *counts.entry(*var).or_default() += 1;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                count_definitions(then_block, counts);
                count_definitions(else_block, counts);
            }
            Stmt::For { var, body, .. } => {
                *counts.entry(*var).or_default() += 1;
                count_definitions(body, counts);
            }
            Stmt::Fold(fold) => {
                *counts.entry(fold.result).or_default() += 1;
            }
            Stmt::Loop { body } => count_definitions(body, counts),
            Stmt::Atomic {
                result: Some(var), ..
            } => {
                *counts.entry(*var).or_default() += 1;
            }
            _ => {}
        }
    }
}

/// The bounds checks that follow a single-assignment index binding, allowing
/// contiguous bounds checks for other index bindings in between.
/// Nested blocks are scanned separately because dominance is block-local.
fn checked_index_lets(block: &Block, single_defs: &HashSet<VarId>) -> HashMap<VarId, bool> {
    let mut checked = HashMap::new();
    for (at, stmt) in block.iter().enumerate() {
        let var = match stmt {
            Stmt::Let { var, .. } => Some(*var),
            Stmt::Assign { var, .. } if single_defs.contains(var) => Some(*var),
            _ => None,
        };
        if let Some(var) = var {
            let mut checks = Vec::new();
            let mut next = at + 1;
            while checks.len() < 3
                && let Some((checked_var, check)) = block.get(next).and_then(bounds_check)
            {
                if checked_var == var {
                    checks.push(check);
                }
                next += 1;
            }
            let has_lt = match checks.as_slice() {
                [BoundsCheck::Upper] => Some(false),
                [BoundsCheck::Negative, BoundsCheck::Upper]
                | [BoundsCheck::Upper, BoundsCheck::Negative] => Some(true),
                _ => None,
            };
            if let Some(has_lt) = has_lt {
                checked.insert(var, has_lt);
            }
        }
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                checked.extend(checked_index_lets(then_block, single_defs));
                checked.extend(checked_index_lets(else_block, single_defs));
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                checked.extend(checked_index_lets(body, single_defs));
            }
            _ => {}
        }
    }
    checked
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum IndexSelect {
    Let(VarId),
    Expr(usize),
}

fn narrow_integer(ty: &Type) -> bool {
    matches!(ty, Type::Scalar(s) if integer_range(*s).is_some_and(|(lo, hi)| lo >= i64::MIN as i128 && hi <= i64::MAX as i128))
}

fn valid_landing(ty: &Type, policy: StorePolicy) -> bool {
    matches!(policy, StorePolicy::Plain | StorePolicy::Trapping) && narrow_integer(ty)
}

fn record_uses(expr: &Expr, kind: UseKind, uses: &mut HashMap<VarId, Vec<UseKind>>) {
    match expr {
        Expr::Var(var) => uses.entry(*var).or_default().push(kind),
        Expr::Convert {
            value, to, policy, ..
        } => {
            let landing = valid_landing(&Type::Scalar(*to), *policy);
            let input = match kind {
                UseKind::Index => UseKind::Index,
                UseKind::IndexBranch(site) => UseKind::IndexBranch(site),
                UseKind::IndexGuard(site) => UseKind::IndexGuard(site),
                UseKind::IndexGuardInput(consumer) => UseKind::IndexGuardInput(consumer),
                UseKind::IndexPredicate(site) => UseKind::IndexPredicate(site),
                UseKind::IndexPredicateInput(consumer) => UseKind::IndexPredicateInput(consumer),
                UseKind::LetInput(consumer) => UseKind::LetInput(consumer),
                UseKind::IndexLetInput(_) if landing => UseKind::Landing,
                UseKind::IndexLetInput(consumer)
                    if matches!(
                        *to,
                        crate::types::ScalarType::I32 | crate::types::ScalarType::U32
                    ) && matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping) =>
                {
                    UseKind::IndexLetInput(consumer)
                }
                UseKind::IndexLetInput(_) => UseKind::Other,
                UseKind::IndexCheck | UseKind::CheckedIndexInput(_) => UseKind::Other,
                UseKind::Landing | UseKind::Other if landing => UseKind::Landing,
                UseKind::Landing | UseKind::Other => UseKind::Other,
            };
            record_uses(value, input, uses);
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => {
            record_uses(from.index(), UseKind::Index, uses);
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => match kind {
            UseKind::Index | UseKind::IndexBranch(_) => {
                let site = std::ptr::from_ref(expr) as usize;
                record_uses(cond, UseKind::IndexGuard(site), uses);
                record_uses(then, UseKind::IndexBranch(site), uses);
                record_uses(otherwise, UseKind::IndexBranch(site), uses);
            }
            UseKind::IndexLetInput(consumer) => {
                record_uses(cond, UseKind::IndexGuardInput(consumer), uses);
                record_uses(then, UseKind::IndexLetInput(consumer), uses);
                record_uses(otherwise, UseKind::IndexLetInput(consumer), uses);
            }
            _ => {
                let child_kind = match kind {
                    UseKind::LetInput(consumer) => UseKind::LetInput(consumer),
                    UseKind::IndexPredicate(site) => UseKind::IndexPredicate(site),
                    UseKind::IndexPredicateInput(consumer) => {
                        UseKind::IndexPredicateInput(consumer)
                    }
                    _ => UseKind::Other,
                };
                for child in expr.children() {
                    record_uses(child, child_kind, uses);
                }
            }
        },
        Expr::Compare(_, left, right)
            if matches!(
                kind,
                UseKind::IndexGuard(_) | UseKind::IndexGuardInput(_) | UseKind::IndexLetInput(_)
            ) =>
        {
            let predicate = match kind {
                UseKind::IndexGuard(site) => UseKind::IndexPredicate(site),
                UseKind::IndexGuardInput(consumer) | UseKind::IndexLetInput(consumer) => {
                    UseKind::IndexPredicateInput(consumer)
                }
                _ => UseKind::Other,
            };
            record_uses(left, predicate, uses);
            record_uses(right, predicate, uses);
        }
        Expr::Arith(crate::ir::ArithOp::And | crate::ir::ArithOp::Or, _, _)
        | Expr::Unary(crate::ir::UnaryOp::Not, _)
            if matches!(kind, UseKind::IndexGuard(_) | UseKind::IndexGuardInput(_)) =>
        {
            for child in expr.children() {
                record_uses(child, kind, uses);
            }
        }
        _ => {
            let child_kind = match kind {
                UseKind::Index => UseKind::Index,
                UseKind::IndexBranch(site)
                    if matches!(
                        expr,
                        Expr::Arith(
                            crate::ir::ArithOp::Add
                                | crate::ir::ArithOp::Sub
                                | crate::ir::ArithOp::Mul,
                            _,
                            _
                        )
                    ) =>
                {
                    UseKind::IndexBranch(site)
                }
                UseKind::IndexGuard(_) | UseKind::IndexGuardInput(_) => UseKind::Other,
                UseKind::IndexPredicate(site) => UseKind::IndexPredicate(site),
                UseKind::IndexPredicateInput(consumer) => UseKind::IndexPredicateInput(consumer),
                UseKind::LetInput(consumer) => UseKind::LetInput(consumer),
                UseKind::IndexLetInput(consumer)
                    if matches!(
                        expr,
                        Expr::Arith(
                            crate::ir::ArithOp::Add
                                | crate::ir::ArithOp::Sub
                                | crate::ir::ArithOp::Mul,
                            _,
                            _
                        )
                    ) =>
                {
                    UseKind::IndexLetInput(consumer)
                }
                UseKind::IndexLetInput(_)
                | UseKind::IndexCheck
                | UseKind::CheckedIndexInput(_)
                | UseKind::IndexBranch(_)
                | UseKind::Landing
                | UseKind::Other => UseKind::Other,
            };
            for child in expr.children() {
                record_uses(child, child_kind, uses);
            }
        }
    }
}

fn record_checked_index_inputs(
    expr: &Expr,
    consumer: VarId,
    uses: &mut HashMap<VarId, Vec<UseKind>>,
) {
    if let Expr::Var(var) = expr {
        uses.entry(*var)
            .or_default()
            .push(UseKind::CheckedIndexInput(consumer));
    } else {
        for child in expr.children() {
            record_checked_index_inputs(child, consumer, uses);
        }
    }
}

fn record_value_uses(expr: &Expr, landing: bool, uses: &mut HashMap<VarId, Vec<UseKind>>) {
    if let Expr::Var(var) = expr {
        uses.entry(*var).or_default().push(if landing {
            UseKind::Landing
        } else {
            UseKind::Other
        });
    } else {
        record_uses(expr, UseKind::Other, uses);
    }
}

fn collect_declarations_and_uses<'a>(
    block: &'a Block,
    kernel: &crate::program::Kernel,
    scratch: &[Scratch],
    single_defs: &HashSet<VarId>,
    vars: &mut HashMap<VarId, Type>,
    lets: &mut HashMap<VarId, &'a Expr>,
    uses: &mut HashMap<VarId, Vec<UseKind>>,
) {
    let checked = checked_index_lets(block, single_defs);
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                lets.insert(*var, value);
                if checked.contains_key(var) {
                    record_checked_index_inputs(value, *var, uses);
                } else if let Expr::Var(source) = value {
                    uses.entry(*source)
                        .or_default()
                        .push(UseKind::LetInput(*var));
                } else {
                    // Keep index dependencies linked without treating an
                    // intermediate arithmetic result as a landing value.
                    record_uses(value, UseKind::IndexLetInput(*var), uses);
                }
            }
            Stmt::Var { var, ty } => {
                vars.insert(*var, ty.clone());
            }
            Stmt::Assign { var, value } => {
                if checked.contains_key(var) {
                    lets.insert(*var, value);
                    record_checked_index_inputs(value, *var, uses);
                } else {
                    let landing = vars.get(var).is_some_and(narrow_integer);
                    record_value_uses(value, landing, uses);
                }
            }
            Stmt::Store {
                target,
                value,
                policy,
                ..
            } => {
                record_uses(target.index(), UseKind::Index, uses);
                let landing = store_type_for(kernel, scratch, target)
                    .is_some_and(|ty| valid_landing(&ty, *policy));
                record_value_uses(value, landing, uses);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                if let Some((var, _)) = bounds_check(stmt)
                    && checked.contains_key(&var)
                {
                    uses.entry(var).or_default().push(UseKind::IndexCheck);
                } else {
                    record_uses(cond, UseKind::Other, uses);
                    collect_declarations_and_uses(
                        then_block,
                        kernel,
                        scratch,
                        single_defs,
                        vars,
                        lets,
                        uses,
                    );
                    collect_declarations_and_uses(
                        else_block,
                        kernel,
                        scratch,
                        single_defs,
                        vars,
                        lets,
                        uses,
                    );
                }
            }
            Stmt::For { from, to, body, .. } => {
                record_uses(from, UseKind::Other, uses);
                record_uses(to, UseKind::Other, uses);
                collect_declarations_and_uses(body, kernel, scratch, single_defs, vars, lets, uses);
            }
            Stmt::Loop { body } => {
                collect_declarations_and_uses(body, kernel, scratch, single_defs, vars, lets, uses);
            }
            Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::TileMma { .. } => {}
            Stmt::Atomic {
                target,
                value,
                expected,
                ..
            } => {
                record_uses(target.index(), UseKind::Index, uses);
                record_uses(value, UseKind::Other, uses);
                if let Some(expected) = expected {
                    record_uses(expected, UseKind::Other, uses);
                }
            }
            Stmt::Fold(fold) => record_uses(&fold.domain.elem, UseKind::Other, uses),
            Stmt::Scan(scan) => {
                record_uses(&scan.domain.elem, UseKind::Other, uses);
                record_uses(scan.output.index(), UseKind::Index, uses);
            }
            Stmt::FragFill { value, .. } => record_uses(value, UseKind::Other, uses),
            Stmt::FragLoad { from, pitch, .. } => {
                record_uses(from.index(), UseKind::Index, uses);
                record_uses(pitch, UseKind::Other, uses);
            }
            Stmt::FragStore { to, pitch, .. } => {
                record_uses(to.index(), UseKind::Index, uses);
                record_uses(pitch, UseKind::Other, uses);
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    record_uses(detail, UseKind::Other, uses);
                }
            }
        }
    }
}

fn store_type_for(
    kernel: &crate::program::Kernel,
    scratch: &[Scratch],
    place: &Place,
) -> Option<Type> {
    match place {
        Place::Buffer { param, .. } => kernel.params.iter().find_map(|p| match p {
            Param::Buffer {
                name,
                elem: ElemType::Value(ty),
                ..
            } if name == param => Some(ty.clone()),
            _ => None,
        }),
        Place::Shared { array, .. } => kernel
            .shared
            .iter()
            .find(|a| a.name == *array)
            .map(|a| a.elem.clone()),
        Place::Private { array, .. } => kernel
            .private
            .iter()
            .find(|a| a.name == *array)
            .map(|a| a.elem.clone()),
        Place::Scratch { name, .. } => scratch
            .iter()
            .find(|a| a.name == *name)
            .map(|a| a.elem.clone()),
    }
}

fn eligible_lets(
    lets: &HashMap<VarId, &Expr>,
    uses: &HashMap<VarId, Vec<UseKind>>,
) -> HashSet<VarId> {
    let mut eligible = HashSet::new();
    loop {
        let before = eligible.len();
        for var in lets.keys() {
            let Some(var_uses) = uses.get(var) else {
                continue;
            };
            if !var_uses.is_empty()
                && var_uses.iter().all(|usage| match usage {
                    UseKind::Landing => true,
                    UseKind::LetInput(consumer) => eligible.contains(consumer),
                    UseKind::Index
                    | UseKind::IndexCheck
                    | UseKind::CheckedIndexInput(_)
                    | UseKind::IndexBranch(_)
                    | UseKind::IndexGuard(_)
                    | UseKind::IndexGuardInput(_)
                    | UseKind::IndexPredicate(_)
                    | UseKind::IndexPredicateInput(_)
                    | UseKind::IndexLetInput(_)
                    | UseKind::Other => false,
                })
            {
                eligible.insert(*var);
            }
        }
        if eligible.len() == before {
            break;
        }
    }
    eligible
}

fn eligible_index_lets(
    lets: &HashMap<VarId, &Expr>,
    uses: &HashMap<VarId, Vec<UseKind>>,
    checked: &HashMap<VarId, bool>,
) -> HashSet<VarId> {
    let mut eligible = HashSet::new();
    loop {
        let before = eligible.len();
        for var in lets.keys() {
            let Some(var_uses) = uses.get(var) else {
                continue;
            };
            let feeds_checked_index = var_uses
                .iter()
                .any(|usage| matches!(usage, UseKind::CheckedIndexInput(_)));
            if !var_uses.is_empty()
                && var_uses.iter().all(|usage| {
                    if feeds_checked_index {
                        return match usage {
                            UseKind::CheckedIndexInput(consumer) => eligible.contains(consumer),
                            _ => false,
                        };
                    }
                    match usage {
                        UseKind::Index | UseKind::IndexBranch(_) | UseKind::IndexGuard(_) => true,
                        UseKind::IndexCheck => checked.contains_key(var),
                        UseKind::IndexPredicate(site) => var_uses.iter().any(
                            |usage| matches!(usage, UseKind::IndexBranch(branch) if branch == site),
                        ),
                        UseKind::IndexPredicateInput(consumer) => {
                            index_predicate_is_index_use(*var, *consumer, uses, &eligible)
                        }
                        UseKind::LetInput(consumer) | UseKind::IndexGuardInput(consumer) => {
                            eligible.contains(consumer)
                        }
                        UseKind::IndexLetInput(consumer) => eligible.contains(consumer),
                        UseKind::Landing | UseKind::CheckedIndexInput(_) | UseKind::Other => false,
                    }
                })
            {
                eligible.insert(*var);
            }
        }
        if eligible.len() == before {
            break;
        }
    }
    eligible
}

/// A predicate operand is part of an index only when each guarding select also
/// carries it as an index branch; a comparison alone must keep exact arithmetic.
fn index_predicate_is_index_use(
    value: VarId,
    condition: VarId,
    uses: &HashMap<VarId, Vec<UseKind>>,
    eligible: &HashSet<VarId>,
) -> bool {
    if !eligible.contains(&condition) {
        return false;
    }
    if index_value_reaches_select(
        value,
        IndexSelect::Let(condition),
        uses,
        &mut HashSet::new(),
    ) {
        return true;
    }
    let mut selects = HashSet::new();
    collect_guarded_selects(condition, uses, &mut HashSet::new(), &mut selects);
    !selects.is_empty()
        && selects.into_iter().all(|select| {
            match select {
                IndexSelect::Let(consumer) if eligible.contains(&consumer) => {}
                IndexSelect::Expr(_) => {}
                _ => return false,
            }
            index_value_reaches_select(value, select, uses, &mut HashSet::new())
        })
}

fn index_value_reaches_select(
    value: VarId,
    select: IndexSelect,
    uses: &HashMap<VarId, Vec<UseKind>>,
    visited: &mut HashSet<VarId>,
) -> bool {
    if !visited.insert(value) {
        return false;
    }
    uses.get(&value).is_some_and(|value_uses| {
        value_uses.iter().any(|usage| match (usage, select) {
            (UseKind::IndexLetInput(consumer), IndexSelect::Let(select)) => *consumer == select,
            (UseKind::IndexBranch(site), IndexSelect::Expr(select)) => *site == select,
            (UseKind::LetInput(alias), _) => {
                index_value_reaches_select(*alias, select, uses, visited)
            }
            _ => false,
        })
    })
}

fn collect_guarded_selects(
    condition: VarId,
    uses: &HashMap<VarId, Vec<UseKind>>,
    visited: &mut HashSet<VarId>,
    selects: &mut HashSet<IndexSelect>,
) {
    if !visited.insert(condition) {
        return;
    }
    if let Some(condition_uses) = uses.get(&condition) {
        for usage in condition_uses {
            match usage {
                UseKind::IndexGuard(site) => {
                    selects.insert(IndexSelect::Expr(*site));
                }
                UseKind::IndexGuardInput(select) => {
                    selects.insert(IndexSelect::Let(*select));
                }
                UseKind::LetInput(alias) => {
                    collect_guarded_selects(*alias, uses, visited, selects);
                }
                _ => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn inspect_landings<'a>(
    block: &'a Block,
    stage_kernel: &crate::program::Kernel,
    scratch: &[Scratch],
    vars: &HashMap<VarId, Type>,
    lets: &HashMap<VarId, &'a Expr>,
    eligible: &HashSet<VarId>,
    eligible_indices: &HashSet<VarId>,
    checked_indices: &HashMap<VarId, bool>,
    sites: &BTreeMap<usize, &'static str>,
    facts: &mut Facts,
    landed: &mut HashSet<usize>,
) {
    let mut marks = Vec::new();
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } if eligible.contains(var) => {
                inspect_expr(value, true, lets, eligible, sites, landed);
                facts.pin_let(*var, value);
            }
            Stmt::Let { var, value } if eligible_indices.contains(var) => {
                inspect_index_expr(value, lets, eligible_indices, sites, landed);
                if let Some(has_lt) = checked_indices.get(var) {
                    inspect_checked_index(
                        value,
                        facts,
                        *has_lt,
                        lets,
                        eligible_indices,
                        sites,
                        landed,
                    );
                }
                facts.pin_let(*var, value);
            }
            Stmt::Let { var, value } => {
                inspect_expr(value, false, lets, eligible, sites, landed);
                facts.pin_let(*var, value);
            }
            Stmt::Var { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::TileMma { .. } => {}
            Stmt::Assign { var, value } => {
                if eligible_indices.contains(var)
                    && let Some(has_lt) = checked_indices.get(var)
                {
                    inspect_index_expr(value, lets, eligible_indices, sites, landed);
                    inspect_checked_index(
                        value,
                        facts,
                        *has_lt,
                        lets,
                        eligible_indices,
                        sites,
                        landed,
                    );
                } else {
                    let landing = vars.get(var).is_some_and(narrow_integer);
                    inspect_expr(value, landing, lets, eligible, sites, landed);
                }
                facts.record_flow_assign(*var, value);
            }
            Stmt::Store {
                target,
                value,
                policy,
                ..
            } => {
                let landing = store_type_for(stage_kernel, scratch, target)
                    .is_some_and(|ty| valid_landing(&ty, *policy));
                inspect_expr(value, landing, lets, eligible, sites, landed);
                inspect_index_expr(target.index(), lets, eligible_indices, sites, landed);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                inspect_expr(cond, false, lets, eligible, sites, landed);
                let assigned = Facts::assigned_in_arms(then_block, else_block);
                let pre_flow = facts.snapshot_flow();
                let then_mark = facts.push_flow_guard(cond, true);
                inspect_landings(
                    then_block,
                    stage_kernel,
                    scratch,
                    vars,
                    lets,
                    eligible,
                    eligible_indices,
                    checked_indices,
                    sites,
                    facts,
                    landed,
                );
                let then_intervals = facts.assigned_intervals(&assigned);
                facts.pop_guards(then_mark);
                facts.restore_flow(pre_flow);

                let pre_flow = facts.snapshot_flow();
                let else_mark = facts.push_flow_guard(cond, false);
                inspect_landings(
                    else_block,
                    stage_kernel,
                    scratch,
                    vars,
                    lets,
                    eligible,
                    eligible_indices,
                    checked_indices,
                    sites,
                    facts,
                    landed,
                );
                let else_intervals = facts.assigned_intervals(&assigned);
                facts.pop_guards(else_mark);
                facts.restore_flow(pre_flow);

                let then_exits = crate::range::block_exits_arm(then_block);
                let else_exits = crate::range::block_exits_arm(else_block);
                if then_exits && !else_exits {
                    marks.push(facts.push_flow_guard(cond, false));
                } else if else_exits && !then_exits {
                    marks.push(facts.push_flow_guard(cond, true));
                }
                facts.join_assigned_intervals(
                    &assigned,
                    (!then_exits).then_some(then_intervals.as_slice()),
                    (!else_exits).then_some(else_intervals.as_slice()),
                );
            }
            Stmt::For {
                var,
                from,
                to,
                body,
                ..
            } => {
                inspect_expr(from, false, lets, eligible, sites, landed);
                inspect_expr(to, false, lets, eligible, sites, landed);
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(body);
                let loop_mark = facts.push_for_guard(*var, from, to);
                inspect_landings(
                    body,
                    stage_kernel,
                    scratch,
                    vars,
                    lets,
                    eligible,
                    eligible_indices,
                    checked_indices,
                    sites,
                    facts,
                    landed,
                );
                facts.pop_guards(loop_mark);
                facts.restore_flow(pre_flow);
                facts.invalidate_assigned_in(body);
                facts.invalidate_flow_var(*var);
            }
            Stmt::Loop { body } => {
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(body);
                inspect_landings(
                    body,
                    stage_kernel,
                    scratch,
                    vars,
                    lets,
                    eligible,
                    eligible_indices,
                    checked_indices,
                    sites,
                    facts,
                    landed,
                );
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
                inspect_index_expr(target.index(), lets, eligible_indices, sites, landed);
                inspect_expr(value, false, lets, eligible, sites, landed);
                if let Some(expected) = expected {
                    inspect_expr(expected, false, lets, eligible, sites, landed);
                }
                if let Some(var) = result {
                    facts.invalidate_flow_var(*var);
                }
            }
            Stmt::Fold(fold) => {
                inspect_expr(&fold.domain.elem, false, lets, eligible, sites, landed);
            }
            Stmt::Scan(scan) => {
                inspect_expr(&scan.domain.elem, false, lets, eligible, sites, landed);
                inspect_index_expr(scan.output.index(), lets, eligible_indices, sites, landed);
            }
            Stmt::FragFill { value, .. } => {
                inspect_expr(value, false, lets, eligible, sites, landed);
            }
            Stmt::FragLoad { from, pitch, .. } => {
                inspect_index_expr(from.index(), lets, eligible_indices, sites, landed);
                inspect_expr(pitch, false, lets, eligible, sites, landed);
            }
            Stmt::FragStore { to, pitch, .. } => {
                inspect_index_expr(to.index(), lets, eligible_indices, sites, landed);
                inspect_expr(pitch, false, lets, eligible, sites, landed);
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    inspect_expr(detail, false, lets, eligible, sites, landed);
                }
            }
        }
    }
    for mark in marks.into_iter().rev() {
        facts.pop_guards(mark);
    }
}

fn inspect_expr<'a>(
    expr: &'a Expr,
    landing: bool,
    lets: &HashMap<VarId, &'a Expr>,
    eligible: &HashSet<VarId>,
    sites: &BTreeMap<usize, &'static str>,
    landed: &mut HashSet<usize>,
) {
    match expr {
        Expr::Var(var) if landing && eligible.contains(var) => {
            if let Some(value) = lets.get(var) {
                inspect_expr(value, true, lets, eligible, sites, landed);
            }
        }
        Expr::Var(_) => {}
        Expr::Arith(_, a, b) => {
            if landing {
                let ptr = std::ptr::from_ref(expr) as usize;
                if sites.contains_key(&ptr) {
                    landed.insert(ptr);
                }
            }
            inspect_expr(a, false, lets, eligible, sites, landed);
            inspect_expr(b, false, lets, eligible, sites, landed);
        }
        Expr::Convert {
            value, to, policy, ..
        } => {
            let dest = Type::Scalar(*to);
            let landing = valid_landing(&dest, *policy);
            inspect_expr(value, landing, lets, eligible, sites, landed);
            // A conversion that narrows to a scale below the signed word keeps
            // only the low destination bits, so an exact `u32` product inside
            // the converted expression is carried by the printers' checked
            // index-address path rather than the wider signed-word carrier.
            if landing && *to != crate::types::ScalarType::I64 {
                inspect_index_expr(value, lets, eligible, sites, landed);
            }
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => {
            inspect_index_expr(from.index(), lets, eligible, sites, landed);
        }
        Expr::Const(_)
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
        Expr::Unary(_, _)
        | Expr::Fma(_, _, _)
        | Expr::Compare(_, _, _)
        | Expr::Select { .. }
        | Expr::Math { .. }
        | Expr::IntDot { .. }
        | Expr::Bitcast { .. }
        | Expr::FloatFromBits { .. }
        | Expr::FloatToBits { .. }
        | Expr::Extract { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(_, _)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::WorkgroupBroadcast { .. } => {
            // Every non-root operand position resets the landing context.
            for child in expr.children() {
                inspect_expr(child, false, lets, eligible, sites, landed);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum CheckedPathStep {
    Add {
        low: i128,
        high: i128,
    },
    Sub {
        low: i128,
        high: i128,
    },
    Mul,
    /// A non-negative term of a sum whose parent is proven in range: the term
    /// is at most the parent, so the parent's bounds carry to it unchanged.
    Prefix,
}

#[allow(clippy::too_many_arguments)]
fn inspect_checked_index(
    expr: &Expr,
    facts: &mut Facts,
    has_lt: bool,
    lets: &HashMap<VarId, &Expr>,
    eligible_indices: &HashSet<VarId>,
    sites: &BTreeMap<usize, &'static str>,
    landed: &mut HashSet<usize>,
) {
    let mut context = CheckedPathContext {
        facts,
        path: Vec::new(),
        has_lt,
        lets,
        eligible_indices,
        resolving: HashSet::new(),
        sites,
        landed,
    };
    inspect_checked_path(expr, &mut context);
}

struct CheckedPathContext<'a> {
    facts: &'a mut Facts,
    path: Vec<CheckedPathStep>,
    has_lt: bool,
    lets: &'a HashMap<VarId, &'a Expr>,
    eligible_indices: &'a HashSet<VarId>,
    resolving: HashSet<VarId>,
    sites: &'a BTreeMap<usize, &'static str>,
    landed: &'a mut HashSet<usize>,
}

fn inspect_checked_path(expr: &Expr, context: &mut CheckedPathContext<'_>) {
    let ptr = std::ptr::from_ref(expr) as usize;
    if context
        .sites
        .get(&ptr)
        .is_some_and(|site| *site != "u32 mul")
        && checked_index_site_is_admitted(expr, context.facts, &context.path, context.has_lt)
    {
        context.landed.insert(ptr);
    }
    match expr {
        Expr::Var(var)
            if context.eligible_indices.contains(var) && context.resolving.insert(*var) =>
        {
            if let Some(value) = context.lets.get(var) {
                inspect_checked_path(value, context);
            }
            context.resolving.remove(var);
        }
        Expr::Arith(ArithOp::Add, left, right) => {
            if let Some((low, high)) = bounded_range(context.facts, right) {
                context.path.push(CheckedPathStep::Add { low, high });
                inspect_checked_path(left, context);
                context.path.truncate(context.path.len() - 1);
            }
            if let Some((low, high)) = bounded_range(context.facts, left) {
                context.path.push(CheckedPathStep::Add { low, high });
                inspect_checked_path(right, context);
                context.path.truncate(context.path.len() - 1);
            }
            if non_negative_term(context.facts, left, right) {
                context.path.push(CheckedPathStep::Prefix);
                inspect_checked_path(left, context);
                context.path.truncate(context.path.len() - 1);
            }
            if non_negative_term(context.facts, right, left) {
                context.path.push(CheckedPathStep::Prefix);
                inspect_checked_path(right, context);
                context.path.truncate(context.path.len() - 1);
            }
        }
        Expr::Arith(ArithOp::Sub, left, right) => {
            if let Some((low, high)) = bounded_range(context.facts, right) {
                context.path.push(CheckedPathStep::Sub { low, high });
                inspect_checked_path(left, context);
                context.path.truncate(context.path.len() - 1);
            }
        }
        Expr::Arith(ArithOp::Mul, left, right) => {
            if bounded_range(context.facts, right).is_some_and(|(low, _)| low >= 1) {
                context.path.push(CheckedPathStep::Mul);
                inspect_checked_path(left, context);
                context.path.truncate(context.path.len() - 1);
            }
            if bounded_range(context.facts, left).is_some_and(|(low, _)| low >= 1) {
                context.path.push(CheckedPathStep::Mul);
                inspect_checked_path(right, context);
                context.path.truncate(context.path.len() - 1);
            }
        }
        Expr::Convert {
            value,
            to: crate::types::ScalarType::I64,
            policy: StorePolicy::Plain,
            ..
        } => inspect_checked_path(value, context),
        _ => {}
    }
}

/// Child paths to arithmetic sites whose overflow is made observable by a
/// proven in-bounds index. The index's checker proof is the `has_lt` guard;
/// every path step describes how a child contributes to its parent.
///
/// Every admitted site is returned, ancestors included: an ancestor of a
/// proven index is a non-negative prefix of it (a row-major offset grows with
/// each axis term), so it also fits the index extent and its wrap is exact for
/// every valid execution. Keeping an ancestor exact only because a descendant
/// is wrapped would leave the ancestor refused by admission, which is why a
/// three-axis `[E, R, K]` offset (`(e * R + r) * K + j`) needs the root, the
/// `* K`, and the inner `+ r` all wrapped.
///
/// A row-major offset can also be written as a sum of scaled axis terms
/// (`e * R * K + r * K + j`). There the sibling of a term has an unknown
/// magnitude, so the threshold walk above cannot reach it. Both terms of such
/// a sum are non-negative, so the term is at most its in-range parent and the
/// [`CheckedPathStep::Prefix`] step carries the parent's bounds to it.
pub fn proven_index_wrap_sites(index: &Expr, facts: &mut Facts) -> Vec<Vec<usize>> {
    let mut sites = Vec::new();
    proven_index_path(index, facts, &mut Vec::new(), &mut Vec::new(), &mut sites);
    let mut seen = HashSet::new();
    sites.retain(|path| seen.insert(path.clone()));
    sites
}

fn proven_index_path(
    expr: &Expr,
    facts: &mut Facts,
    path: &mut Vec<CheckedPathStep>,
    children: &mut Vec<usize>,
    sites: &mut Vec<Vec<usize>>,
) {
    if matches!(
        expr,
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, ..)
    ) && checked_index_site_is_admitted(expr, facts, path, true)
        && !facts.proven_in(expr, i64::MIN as i128, i64::MAX as i128)
    {
        sites.push(children.clone());
    }

    match expr {
        Expr::Arith(ArithOp::Add, left, right) => {
            if let Some((low, high)) = bounded_range(facts, right) {
                path.push(CheckedPathStep::Add { low, high });
                children.push(0);
                proven_index_path(left, facts, path, children, sites);
                children.pop();
                path.pop();
            }
            if let Some((low, high)) = bounded_range(facts, left) {
                path.push(CheckedPathStep::Add { low, high });
                children.push(1);
                proven_index_path(right, facts, path, children, sites);
                children.pop();
                path.pop();
            }
            if non_negative_term(facts, left, right) {
                path.push(CheckedPathStep::Prefix);
                children.push(0);
                proven_index_path(left, facts, path, children, sites);
                children.pop();
                path.pop();
            }
            if non_negative_term(facts, right, left) {
                path.push(CheckedPathStep::Prefix);
                children.push(1);
                proven_index_path(right, facts, path, children, sites);
                children.pop();
                path.pop();
            }
        }
        Expr::Arith(ArithOp::Sub, left, right) => {
            if let Some((low, high)) = bounded_range(facts, right) {
                path.push(CheckedPathStep::Sub { low, high });
                children.push(0);
                proven_index_path(left, facts, path, children, sites);
                children.pop();
                path.pop();
            }
        }
        Expr::Arith(ArithOp::Mul, left, right) => {
            if bounded_range(facts, right).is_some_and(|(low, _)| low >= 1) {
                path.push(CheckedPathStep::Mul);
                children.push(0);
                proven_index_path(left, facts, path, children, sites);
                children.pop();
                path.pop();
            }
            if bounded_range(facts, left).is_some_and(|(low, _)| low >= 1) {
                path.push(CheckedPathStep::Mul);
                children.push(1);
                proven_index_path(right, facts, path, children, sites);
                children.pop();
                path.pop();
            }
        }
        // The checked-index rule operates on the signed expression after the
        // conversion. A conversion changes its carrier and is not crossed.
        _ => {}
    }
}

fn checked_index_site_is_admitted(
    expr: &Expr,
    facts: &mut Facts,
    path: &[CheckedPathStep],
    has_lt: bool,
) -> bool {
    let mut hi = i64::MAX as i128;
    let mut lo = i64::MIN as i128;
    for step in path.iter().rev() {
        let thresholds = match step {
            CheckedPathStep::Add { low, high } => (hi.checked_add(*low), lo.checked_add(*high)),
            CheckedPathStep::Sub { low, high } => (hi.checked_sub(*high), lo.checked_sub(*low)),
            CheckedPathStep::Mul | CheckedPathStep::Prefix if hi >= 0 && lo <= 0 => {
                (Some(hi), Some(lo))
            }
            CheckedPathStep::Mul | CheckedPathStep::Prefix => return false,
        };
        let (Some(next_hi), Some(next_lo)) = thresholds else {
            return false;
        };
        hi = next_hi;
        lo = next_lo;
    }
    hi >= i128::from(INDEX_LIMIT)
        && if has_lt {
            lo <= -1
        } else {
            facts
                .range(expr)
                .0
                .is_some_and(|minimum| minimum >= i64::MIN as i128)
        }
}

/// Whether `child` is provably a non-negative term no larger than its parent
/// `child + sibling`, whose value is proven in range: both terms must be
/// non-negative, so the child cannot exceed the parent.
fn non_negative_term(facts: &mut Facts, child: &Expr, sibling: &Expr) -> bool {
    facts.range(sibling).0.is_some_and(|low| low >= 0)
        && facts.range(child).0.is_some_and(|low| low >= 0)
}

fn bounded_range(facts: &mut Facts, expr: &Expr) -> Option<(i128, i128)> {
    let (Some(low), Some(high)) = facts.range(expr) else {
        return None;
    };
    Some((low, high))
}

fn inspect_index_expr<'a>(
    expr: &'a Expr,
    lets: &HashMap<VarId, &'a Expr>,
    eligible: &HashSet<VarId>,
    sites: &BTreeMap<usize, &'static str>,
    landed: &mut HashSet<usize>,
) {
    if let Expr::Var(var) = expr {
        if eligible.contains(var)
            && let Some(value) = lets.get(var)
        {
            inspect_index_expr(value, lets, eligible, sites, landed);
        }
        return;
    }
    if matches!(expr, Expr::Arith(_, _, _)) {
        let ptr = std::ptr::from_ref(expr) as usize;
        // Unsigned 32-bit products used directly as KIR indexes are handled by
        // the printers' checked index-address path, not the signed-word carrier.
        if sites.get(&ptr) == Some(&"u32 mul") {
            landed.insert(ptr);
        }
    }
    if let Expr::Select {
        cond,
        then,
        otherwise,
    } = expr
    {
        let mut branch_vars = HashSet::new();
        collect_index_vars(then, &mut branch_vars);
        collect_index_vars(otherwise, &mut branch_vars);
        inspect_index_expr(then, lets, eligible, sites, landed);
        inspect_index_expr(otherwise, lets, eligible, sites, landed);
        inspect_index_guard(cond, &branch_vars, lets, eligible, sites, landed);
        return;
    }
    // A predicate can mention arithmetic without making it part of the index;
    // `Select` above inspects only predicate values also used by an index branch.
    if matches!(
        expr,
        Expr::Compare(_, _, _)
            | Expr::Arith(crate::ir::ArithOp::And | crate::ir::ArithOp::Or, _, _)
            | Expr::Unary(crate::ir::UnaryOp::Not, _)
    ) {
        return;
    }
    for child in expr.children() {
        inspect_index_expr(child, lets, eligible, sites, landed);
    }
}

fn collect_index_vars(expr: &Expr, vars: &mut HashSet<VarId>) {
    if let Expr::Var(var) = expr {
        vars.insert(*var);
    }
    for child in expr.children() {
        collect_index_vars(child, vars);
    }
}

fn inspect_index_guard<'a>(
    expr: &'a Expr,
    branch_vars: &HashSet<VarId>,
    lets: &HashMap<VarId, &'a Expr>,
    eligible: &HashSet<VarId>,
    sites: &BTreeMap<usize, &'static str>,
    landed: &mut HashSet<usize>,
) {
    match expr {
        Expr::Var(var) if eligible.contains(var) => {
            if let Some(value) = lets.get(var) {
                inspect_index_guard(value, branch_vars, lets, eligible, sites, landed);
            }
        }
        Expr::Compare(_, left, right) => {
            inspect_index_guard_operand(left, branch_vars, lets, eligible, sites, landed);
            inspect_index_guard_operand(right, branch_vars, lets, eligible, sites, landed);
        }
        Expr::Arith(crate::ir::ArithOp::And | crate::ir::ArithOp::Or, _, _)
        | Expr::Unary(crate::ir::UnaryOp::Not, _) => {
            for child in expr.children() {
                inspect_index_guard(child, branch_vars, lets, eligible, sites, landed);
            }
        }
        _ => {}
    }
}

fn inspect_index_guard_operand<'a>(
    expr: &'a Expr,
    branch_vars: &HashSet<VarId>,
    lets: &HashMap<VarId, &'a Expr>,
    eligible: &HashSet<VarId>,
    sites: &BTreeMap<usize, &'static str>,
    landed: &mut HashSet<usize>,
) {
    if let Expr::Var(var) = expr {
        if branch_vars.contains(var) {
            inspect_index_expr(expr, lets, eligible, sites, landed);
        }
        return;
    }
    for child in expr.children() {
        inspect_index_guard_operand(child, branch_vars, lets, eligible, sites, landed);
    }
}

fn collect_unproven_sites(
    block: &Block,
    sites: &BTreeMap<usize, &'static str>,
    landed: &HashSet<usize>,
    facts: &mut Facts,
    missing: &mut Vec<&'static str>,
) {
    let mut marks = Vec::new();
    for stmt in block {
        for expr in crate::walk::exprs_of_stmt(stmt) {
            check_expr_sites(expr, sites, landed, facts, missing);
        }
        match stmt {
            Stmt::Let { var, value } => {
                facts.pin_let(*var, value);
            }
            Stmt::Assign { var, value } => {
                facts.record_flow_assign(*var, value);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let assigned = Facts::assigned_in_arms(then_block, else_block);
                let pre_flow = facts.snapshot_flow();
                let then_mark = facts.push_flow_guard(cond, true);
                collect_unproven_sites(then_block, sites, landed, facts, missing);
                let then_intervals = facts.assigned_intervals(&assigned);
                facts.pop_guards(then_mark);
                facts.restore_flow(pre_flow);

                let pre_flow = facts.snapshot_flow();
                let else_mark = facts.push_flow_guard(cond, false);
                collect_unproven_sites(else_block, sites, landed, facts, missing);
                let else_intervals = facts.assigned_intervals(&assigned);
                facts.pop_guards(else_mark);
                facts.restore_flow(pre_flow);

                let then_exits = crate::range::block_exits_arm(then_block);
                let else_exits = crate::range::block_exits_arm(else_block);
                if then_exits && !else_exits {
                    marks.push(facts.push_flow_guard(cond, false));
                } else if else_exits && !then_exits {
                    marks.push(facts.push_flow_guard(cond, true));
                }
                facts.join_assigned_intervals(
                    &assigned,
                    (!then_exits).then_some(then_intervals.as_slice()),
                    (!else_exits).then_some(else_intervals.as_slice()),
                );
            }
            Stmt::For {
                var,
                from,
                to,
                body,
                ..
            } => {
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(body);
                let loop_mark = facts.push_for_guard(*var, from, to);
                collect_unproven_sites(body, sites, landed, facts, missing);
                facts.pop_guards(loop_mark);
                facts.restore_flow(pre_flow);
                facts.invalidate_assigned_in(body);
                facts.invalidate_flow_var(*var);
            }
            Stmt::Loop { body } => {
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(body);
                collect_unproven_sites(body, sites, landed, facts, missing);
                facts.restore_flow(pre_flow);
                facts.invalidate_assigned_in(body);
            }
            _ => {}
        }
    }
    for mark in marks.into_iter().rev() {
        facts.pop_guards(mark);
    }
}

fn check_expr_sites(
    expr: &Expr,
    sites: &BTreeMap<usize, &'static str>,
    landed: &HashSet<usize>,
    facts: &mut Facts,
    missing: &mut Vec<&'static str>,
) {
    let ptr = std::ptr::from_ref(expr) as usize;
    if let Some(detail) = sites.get(&ptr)
        && !landed.contains(&ptr)
        && !facts.proven_in(expr, i64::MIN as i128, i64::MAX as i128)
    {
        missing.push(detail);
    }
    for child in expr.children() {
        check_expr_sites(child, sites, landed, facts, missing);
    }
}

#[cfg(test)]
#[path = "carrier_test.rs"]
mod tests;
