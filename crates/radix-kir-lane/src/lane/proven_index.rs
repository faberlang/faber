//! Apply checker-proven index facts to tree placeholders and MIR-temp arithmetic
//! definitions before simplification, then again afterward when KIR facts can
//! inspect the complete simplified body for additional indexable definitions.

use radix_kir::ir::{ArithOp, Expr, Place, Stmt};
use radix_kir::range::Facts;
use radix_kir::{Block, Launch, Param, VarId, proven_index_wrap_sites};
use std::collections::{BTreeMap, HashMap, HashSet};

#[cfg(test)]
pub(super) fn resolve_proven_indexes(
    body: Block,
    indexes: Vec<(VarId, Expr)>,
    params: &[Param],
    launch: Option<&Launch>,
) -> Block {
    resolve_proven_indexes_with_assumptions(body, indexes, params, launch, &[])
}

pub(super) fn resolve_proven_indexes_with_assumptions(
    mut body: Block,
    indexes: Vec<(VarId, Expr)>,
    params: &[Param],
    launch: Option<&Launch>,
    assumptions: &[Expr],
) -> Block {
    if indexes.is_empty() {
        return body;
    }
    let originals: HashMap<_, _> = indexes.into_iter().collect();
    let mut replacements = HashMap::with_capacity(originals.len());
    let mut facts = Facts::analyze_with_assumptions(&body, params, launch, assumptions);
    for (placeholder, original) in &originals {
        let mut index = original.clone();
        substitute_expr(&mut index, &originals, &mut HashSet::new());
        let sites = proven_index_wrap_sites(&index, &mut facts);
        wrap_sites(&mut index, &sites);
        replacements.insert(*placeholder, index);
    }
    rewrite_block(&mut body, &replacements);
    debug_assert!(!block_has_placeholder(&body, &originals));
    body
}

/// Wrap admitted arithmetic in single-assignment temporary definitions whose
/// checker-proven reads are used only as memory indices. Matching the surviving
/// index-read count to the captured proof count rejects an unproven alias use.
/// MIR temps can keep each arithmetic operator in a separate definition; follow
/// only MIR-temp links and rewrite the owning KIR `Let`, never a source local.
#[cfg(test)]
pub(super) fn wrap_proven_index_definitions(
    body: Block,
    vars: &[VarId],
    temp_results: &HashMap<VarId, VarId>,
    params: &[Param],
    launch: Option<&Launch>,
) -> Block {
    wrap_proven_index_definitions_with_assumptions(body, vars, temp_results, params, launch, &[])
}

pub(super) fn wrap_proven_index_definitions_with_assumptions(
    mut body: Block,
    vars: &[VarId],
    temp_results: &HashMap<VarId, VarId>,
    params: &[Param],
    launch: Option<&Launch>,
    assumptions: &[Expr],
) -> Block {
    if vars.is_empty() {
        return body;
    }
    let mut definitions = HashMap::new();
    count_definitions(&body, &mut definitions);
    let mut reads = HashMap::new();
    record_block_reads(&body, &mut reads);
    let mut let_values = HashMap::new();
    collect_lets(&body, &mut let_values);
    let mut proven_uses = BTreeMap::new();
    for var in vars {
        *proven_uses.entry(*var).or_insert(0_usize) += 1;
    }
    let mut facts = Facts::analyze_with_assumptions(&body, params, launch, assumptions);
    for (var, proven_count) in proven_uses {
        if definitions.get(&var) != Some(&1)
            || reads.get(&var).is_none_or(|(count, outside_index)| {
                *count == 0 || *outside_index || *count != proven_count
            })
        {
            continue;
        }
        if temp_results.contains_key(&var) {
            wrap_proven_temp_chain(
                &mut body,
                var,
                TempChainProof {
                    temp_results,
                    let_values: &let_values,
                    definitions: &definitions,
                    reads: &reads,
                    facts: &mut facts,
                },
            );
        } else {
            // Test-built KIR and older term paths can name the full expression
            // directly on the slot definition.
            wrap_definition(&mut body, var, &mut facts);
        }
    }
    body
}

fn collect_lets(block: &Block, values: &mut HashMap<VarId, Expr>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                values.insert(*var, value.clone());
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_lets(then_block, values);
                collect_lets(else_block, values);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => collect_lets(body, values),
            _ => {}
        }
    }
}

struct TempChainProof<'a> {
    temp_results: &'a HashMap<VarId, VarId>,
    let_values: &'a HashMap<VarId, Expr>,
    definitions: &'a HashMap<VarId, usize>,
    reads: &'a HashMap<VarId, (usize, bool)>,
    facts: &'a mut Facts,
}

fn wrap_proven_temp_chain(body: &mut Block, var: VarId, proof: TempChainProof<'_>) {
    let mut owners = HashMap::new();
    let mut temp_uses = HashMap::new();
    let Some(index) = expand_temp_definition(
        var,
        proof.temp_results,
        proof.let_values,
        &mut HashSet::new(),
        &mut Vec::new(),
        &mut owners,
        &mut temp_uses,
    ) else {
        return;
    };
    let mut sites = proven_index_wrap_sites(&index, proof.facts);
    // The checker proof applies to the whole flattened index, not only the
    // intermediate arithmetic site selected above. Preserve that proof at the
    // temp-chain root too: the final index is within its extent, so wrapping
    // this root operation is exact for every valid execution. This matters
    // when a safe inner site is wrapped but the otherwise-proven root Add/Sub
    // would still be seen as an unbounded signed-word operation by admission.
    if !sites.is_empty()
        && matches!(
            &index,
            Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, ..)
        )
        && !sites.iter().any(Vec::is_empty)
    {
        sites.push(Vec::new());
    }
    if sites.is_empty() {
        return;
    }
    let mut selected: HashMap<VarId, Vec<Vec<usize>>> = HashMap::new();
    for path in sites {
        let Some((owner, local_path)) = owners.get(&path) else {
            return;
        };
        selected.entry(*owner).or_default().push(local_path.clone());
    }
    for (temp, count) in temp_uses {
        if proof.definitions.get(&temp) != Some(&1)
            || proof
                .reads
                .get(&temp)
                .is_none_or(|(reads, _)| *reads != count)
        {
            return;
        }
    }
    for owner in selected.keys() {
        let Some(result) = proof.temp_results.get(owner) else {
            return;
        };
        if proof.definitions.get(result) != Some(&1)
            || !proof.let_values.contains_key(result)
            || proof.reads.get(result).is_none_or(|(count, _)| *count != 1)
        {
            return;
        }
    }
    for (owner, paths) in selected {
        if let Some(result) = proof.temp_results.get(&owner) {
            wrap_let_definition(body, *result, &paths);
        }
    }
}

fn expand_temp_definition(
    slot: VarId,
    temp_results: &HashMap<VarId, VarId>,
    let_values: &HashMap<VarId, Expr>,
    open: &mut HashSet<VarId>,
    path: &mut Vec<usize>,
    owners: &mut HashMap<Vec<usize>, (VarId, Vec<usize>)>,
    temp_uses: &mut HashMap<VarId, usize>,
) -> Option<Expr> {
    if !open.insert(slot) {
        return None;
    }
    let result = *temp_results.get(&slot)?;
    let expanded = if let Some(value) = let_values.get(&result) {
        let mut context = TempExpansion {
            path,
            temp_results,
            let_values,
            open,
            owners,
            temp_uses,
        };
        Some(expand_temp_expr(value, slot, &mut Vec::new(), &mut context))
    } else if temp_results.contains_key(&result) {
        *temp_uses.entry(result).or_default() += 1;
        expand_temp_definition(
            result,
            temp_results,
            let_values,
            open,
            path,
            owners,
            temp_uses,
        )
    } else {
        None
    };
    open.remove(&slot);
    expanded
}

struct TempExpansion<'a> {
    path: &'a mut Vec<usize>,
    temp_results: &'a HashMap<VarId, VarId>,
    let_values: &'a HashMap<VarId, Expr>,
    open: &'a mut HashSet<VarId>,
    owners: &'a mut HashMap<Vec<usize>, (VarId, Vec<usize>)>,
    temp_uses: &'a mut HashMap<VarId, usize>,
}

fn expand_temp_expr(
    expr: &Expr,
    owner: VarId,
    local_path: &mut Vec<usize>,
    context: &mut TempExpansion<'_>,
) -> Expr {
    let Expr::Arith(op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul), left, right) = expr else {
        return expr.clone();
    };
    context
        .owners
        .insert(context.path.clone(), (owner, local_path.clone()));
    let left = expand_temp_child(left, 0, owner, local_path, context);
    let right = expand_temp_child(right, 1, owner, local_path, context);
    Expr::arith(*op, left, right)
}

fn expand_temp_child(
    child: &Expr,
    index: usize,
    owner: VarId,
    local_path: &mut Vec<usize>,
    context: &mut TempExpansion<'_>,
) -> Expr {
    local_path.push(index);
    context.path.push(index);
    let expanded = if let Expr::Var(temp) = child
        && context.temp_results.contains_key(temp)
    {
        *context.temp_uses.entry(*temp).or_default() += 1;
        expand_temp_definition(
            *temp,
            context.temp_results,
            context.let_values,
            context.open,
            context.path,
            context.owners,
            context.temp_uses,
        )
        .unwrap_or_else(|| child.clone())
    } else {
        expand_temp_expr(child, owner, local_path, context)
    };
    context.path.pop();
    local_path.pop();
    expanded
}

fn wrap_let_definition(block: &mut Block, var: VarId, paths: &[Vec<usize>]) -> bool {
    for stmt in block {
        match stmt {
            Stmt::Let {
                var: defined,
                value,
            } if *defined == var => {
                wrap_sites(value, paths);
                return true;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if wrap_let_definition(then_block, var, paths)
                    || wrap_let_definition(else_block, var, paths)
                {
                    return true;
                }
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                if wrap_let_definition(body, var, paths) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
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
            Stmt::Loop { body } => count_definitions(body, counts),
            Stmt::Fold(fold) => {
                *counts.entry(fold.result).or_default() += 1;
            }
            Stmt::Atomic {
                result: Some(var), ..
            } => {
                *counts.entry(*var).or_default() += 1;
            }
            _ => {}
        }
    }
}

fn wrap_definition(block: &mut Block, var: VarId, facts: &mut Facts) -> bool {
    for stmt in block {
        match stmt {
            Stmt::Let {
                var: defined,
                value,
            }
            | Stmt::Assign {
                var: defined,
                value,
            } if *defined == var => {
                let sites = proven_index_wrap_sites(value, facts);
                wrap_sites(value, &sites);
                return true;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if wrap_definition(then_block, var, facts)
                    || wrap_definition(else_block, var, facts)
                {
                    return true;
                }
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                if wrap_definition(body, var, facts) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn record_block_reads(block: &Block, reads: &mut HashMap<VarId, (usize, bool)>) {
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
                record_expr_reads(value, false, reads);
            }
            Stmt::Store { target, value, .. } => {
                record_place_reads(target, reads);
                record_expr_reads(value, false, reads);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                record_expr_reads(cond, false, reads);
                record_block_reads(then_block, reads);
                record_block_reads(else_block, reads);
            }
            Stmt::For { from, to, body, .. } => {
                record_expr_reads(from, false, reads);
                record_expr_reads(to, false, reads);
                record_block_reads(body, reads);
            }
            Stmt::Loop { body } => record_block_reads(body, reads),
            Stmt::Atomic {
                target,
                value,
                expected,
                ..
            } => {
                record_place_reads(target, reads);
                record_expr_reads(value, false, reads);
                if let Some(expected) = expected {
                    record_expr_reads(expected, false, reads);
                }
            }
            Stmt::Fold(fold) => record_expr_reads(&fold.domain.elem, false, reads),
            Stmt::Scan(scan) => {
                record_expr_reads(&scan.domain.elem, false, reads);
                record_place_reads(&scan.output, reads);
            }
            Stmt::FragFill { value, .. } => record_expr_reads(value, false, reads),
            Stmt::FragLoad { from, pitch, .. } => {
                record_place_reads(from, reads);
                record_expr_reads(pitch, false, reads);
            }
            Stmt::FragStore { to, pitch, .. } => {
                record_place_reads(to, reads);
                record_expr_reads(pitch, false, reads);
            }
            Stmt::Matmul2d {
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
                ..
            } => {
                for place in [a, b, c] {
                    record_place_reads(place, reads);
                }
                for expr in [m, n, k, tile_row, tile_col] {
                    record_expr_reads(expr, false, reads);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    record_expr_reads(detail, false, reads);
                }
            }
            Stmt::Var { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::TileMma { .. } => {}
        }
    }
}

fn record_place_reads(place: &Place, reads: &mut HashMap<VarId, (usize, bool)>) {
    match place {
        Place::Buffer { index, .. }
        | Place::Shared { index, .. }
        | Place::Private { index, .. }
        | Place::Scratch { index, .. } => record_expr_reads(index, true, reads),
    }
}

fn record_expr_reads(expr: &Expr, in_index: bool, reads: &mut HashMap<VarId, (usize, bool)>) {
    if let Expr::Var(var) = expr {
        let (count, outside_index) = reads.entry(*var).or_default();
        *count += 1;
        *outside_index |= !in_index;
        return;
    }
    match expr {
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => record_place_reads(from, reads),
        _ => {
            for child in expr.children() {
                record_expr_reads(child, in_index, reads);
            }
        }
    }
}

fn wrap_sites(expr: &mut Expr, paths: &[Vec<usize>]) {
    let selected = paths.iter().any(Vec::is_empty);
    let Expr::Arith(op, left, right) = expr else {
        return;
    };
    if selected {
        *op = match *op {
            ArithOp::Add => ArithOp::WrapAdd,
            ArithOp::Sub => ArithOp::WrapSub,
            ArithOp::Mul => ArithOp::WrapMul,
            other => other,
        };
    }
    let left_paths = paths
        .iter()
        .filter(|path| path.first() == Some(&0))
        .map(|path| path[1..].to_vec())
        .collect::<Vec<_>>();
    let right_paths = paths
        .iter()
        .filter(|path| path.first() == Some(&1))
        .map(|path| path[1..].to_vec())
        .collect::<Vec<_>>();
    wrap_sites(left, &left_paths);
    wrap_sites(right, &right_paths);
}

fn substitute_expr(expr: &mut Expr, originals: &HashMap<VarId, Expr>, open: &mut HashSet<VarId>) {
    if let Expr::Var(var) = expr
        && let Some(original) = originals.get(var)
    {
        let var = *var;
        if !open.insert(var) {
            return;
        }
        let mut replacement = original.clone();
        substitute_expr(&mut replacement, originals, open);
        open.remove(&var);
        *expr = replacement;
        return;
    }
    for_each_child_mut(expr, |child| substitute_expr(child, originals, open));
}

#[doc(hidden)]
pub const TERM_PROOF_BUDGET: usize = 4096;

/// Symbolically evaluate a non-faulting term, bounding expansion and branch
/// environment copies. Unproved statements retain the element-indexed stage.
/// `ranges` bounds the free integer variables the value may read (the element
/// lanes, when their load cannot fault), so arithmetic over them can be
/// proven inside the integer envelope.
#[doc(hidden)]
pub fn term_value_expr(
    block: &[Stmt],
    value: &Expr,
    outer: &HashMap<VarId, Expr>,
    free: &[VarId],
    float_vars: &[VarId],
    ranges: &HashMap<VarId, (i128, i128)>,
) -> Option<Expr> {
    let mut budget = TERM_PROOF_BUDGET;
    term_value_expr_budget(block, value, outer, free, float_vars, ranges, &mut budget)
}

#[doc(hidden)]
pub fn term_value_expr_budget(
    block: &[Stmt],
    value: &Expr,
    outer: &HashMap<VarId, Expr>,
    free: &[VarId],
    float_vars: &[VarId],
    ranges: &HashMap<VarId, (i128, i128)>,
    budget: &mut usize,
) -> Option<Expr> {
    struct Eval {
        bindings: HashMap<VarId, Expr>,
        declared: HashSet<VarId>,
        mutable: HashSet<VarId>,
        floats: HashSet<VarId>,
        allowed: HashSet<VarId>,
        ranges: HashMap<VarId, (i128, i128)>,
    }
    fn size(expr: &Expr, limit: usize) -> Option<usize> {
        let mut count = 0usize;
        let mut stack = vec![expr];
        while let Some(node) = stack.pop() {
            count = count.checked_add(1)?;
            if count > limit {
                return None;
            }
            stack.extend(node.children());
        }
        Some(count)
    }
    fn charge(budget: &mut usize, amount: usize) -> Option<()> {
        *budget = budget.checked_sub(amount)?;
        Some(())
    }
    fn expand(expr: &Expr, env: &Eval, budget: &mut usize) -> Option<Expr> {
        let mut cost = size(expr, *budget)?;
        let mut valid = true;
        read_vars_of(expr, &mut |v| {
            if let Some(bound) = env.bindings.get(&v) {
                if let Some(n) = size(bound, *budget) {
                    cost = cost.saturating_add(n);
                } else {
                    valid = false;
                }
            } else if !env.allowed.contains(&v) {
                valid = false;
            }
        });
        if !valid {
            return None;
        }
        charge(budget, cost)?;
        let expanded = term_value_over(expr, &env.bindings);
        if !term_expr_safe(expr, &env.floats, &env.ranges)
            && !term_expr_safe(&expanded, &env.floats, &env.ranges)
        {
            return None;
        }
        Some(expanded)
    }
    fn count_reads_expr(
        expr: &Expr,
        reads: &mut HashMap<VarId, usize>,
        budget: &mut usize,
    ) -> Option<()> {
        charge(budget, 1)?;
        if let Expr::Var(var) = expr {
            *reads.entry(*var).or_default() += 1;
        }
        for child in expr.children() {
            count_reads_expr(child, reads, budget)?;
        }
        Some(())
    }
    fn count_rw_block(
        block: &[Stmt],
        reads: &mut HashMap<VarId, usize>,
        mut writes: Option<&mut HashSet<VarId>>,
        budget: &mut usize,
    ) -> Option<()> {
        for stmt in block {
            charge(budget, 1)?;
            match stmt {
                Stmt::Let { value, .. } => count_reads_expr(value, reads, budget)?,
                Stmt::Assign { var, value } => {
                    if let Some(writes) = writes.as_deref_mut() {
                        writes.insert(*var);
                    }
                    count_reads_expr(value, reads, budget)?;
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    count_reads_expr(cond, reads, budget)?;
                    count_rw_block(then_block, reads, writes.as_deref_mut(), budget)?;
                    count_rw_block(else_block, reads, writes.as_deref_mut(), budget)?;
                }
                Stmt::Fault(record) => {
                    if let Some(detail) = &record.detail {
                        count_reads_expr(detail, reads, budget)?;
                    }
                }
                _ => {}
            }
        }
        Some(())
    }
    fn decrement_reads_expr(expr: &Expr, remaining: &mut HashMap<VarId, usize>) {
        if let Expr::Var(var) = expr
            && let Some(count) = remaining.get_mut(var)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                remaining.remove(var);
            }
        }
        for child in expr.children() {
            decrement_reads_expr(child, remaining);
        }
    }
    fn decrement_reads_map(removed: &HashMap<VarId, usize>, remaining: &mut HashMap<VarId, usize>) {
        for (var, &amount) in removed {
            if let Some(count) = remaining.get_mut(var) {
                *count = count.saturating_sub(amount);
                if *count == 0 {
                    remaining.remove(var);
                }
            }
        }
    }
    fn copy_for(
        env: &Eval,
        keep_binding: impl Fn(&VarId) -> bool,
        budget: &mut usize,
    ) -> Option<Eval> {
        // Charge declarations too, including uninitialized mutable locals.
        let mut cost = env
            .declared
            .len()
            .saturating_add(env.allowed.len())
            .saturating_add(env.ranges.len());
        let mut bindings = HashMap::new();
        for (var, expr) in &env.bindings {
            if keep_binding(var) {
                cost = cost.checked_add(size(expr, *budget)?)?;
                bindings.insert(*var, expr.clone());
            }
        }
        charge(budget, cost)?;
        Some(Eval {
            bindings,
            declared: env.declared.clone(),
            mutable: env.mutable.clone(),
            floats: env.floats.clone(),
            allowed: env.allowed.clone(),
            ranges: env.ranges.clone(),
        })
    }
    fn execute(
        block: &[Stmt],
        env: &mut Eval,
        remaining: &mut HashMap<VarId, usize>,
        budget: &mut usize,
    ) -> Option<()> {
        for stmt in block {
            charge(budget, 1)?;
            match stmt {
                Stmt::Var { var, .. } => {
                    if !env.declared.insert(*var) {
                        return None;
                    }
                    env.mutable.insert(*var);
                }
                Stmt::Let { var, value } => {
                    if env.declared.contains(var) {
                        return None;
                    }
                    let float = term_expr_float(value, &env.floats);
                    let expanded = expand(value, env, budget)?;
                    decrement_reads_expr(value, remaining);
                    env.declared.insert(*var);
                    if float {
                        env.floats.insert(*var);
                    }
                    if remaining.contains_key(var) {
                        env.bindings.insert(*var, expanded);
                    }
                }
                Stmt::Assign { var, value } => {
                    if !env.mutable.contains(var) {
                        return None;
                    }
                    let float = term_expr_float(value, &env.floats);
                    let expanded = expand(value, env, budget)?;
                    decrement_reads_expr(value, remaining);
                    if remaining.contains_key(var) {
                        if float {
                            env.floats.insert(*var);
                        } else {
                            env.floats.remove(var);
                        }
                        env.bindings.insert(*var, expanded);
                    } else {
                        env.bindings.remove(var);
                        env.floats.remove(var);
                    }
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let expanded_cond = expand(cond, env, budget)?;
                    decrement_reads_expr(cond, remaining);
                    let mut then_reads = HashMap::new();
                    let mut then_writes = HashSet::new();
                    count_rw_block(then_block, &mut then_reads, Some(&mut then_writes), budget)?;
                    let mut else_reads = HashMap::new();
                    let mut else_writes = HashSet::new();
                    count_rw_block(else_block, &mut else_reads, Some(&mut else_writes), budget)?;
                    // A provably false branch cannot execute its effects. Keep
                    // only assignments to already-declared outer locals.
                    if term_known_bool(&expanded_cond, &env.ranges) == Some(false) {
                        decrement_reads_map(&then_reads, remaining);
                        if else_block.is_empty() {
                            env.bindings.retain(|k, _| remaining.contains_key(k));
                            continue;
                        }
                        let mutated: HashSet<VarId> = else_writes
                            .into_iter()
                            .filter(|v| env.mutable.contains(v))
                            .collect();
                        let mut selected = copy_for(
                            env,
                            |v| {
                                let outside = remaining
                                    .get(v)
                                    .copied()
                                    .unwrap_or(0)
                                    .saturating_sub(else_reads.get(v).copied().unwrap_or(0));
                                else_reads.contains_key(v) || (mutated.contains(v) && outside > 0)
                            },
                            budget,
                        )?;
                        execute(else_block, &mut selected, remaining, budget)?;
                        for var in mutated {
                            if !remaining.contains_key(&var) {
                                env.bindings.remove(&var);
                                env.floats.remove(&var);
                                continue;
                            }
                            if let Some(value) = selected.bindings.get(&var) {
                                env.bindings.insert(var, value.clone());
                                if selected.floats.contains(&var) {
                                    env.floats.insert(var);
                                } else {
                                    env.floats.remove(&var);
                                }
                            } else {
                                env.bindings.remove(&var);
                                env.floats.remove(&var);
                            }
                        }
                        env.bindings.retain(|k, _| remaining.contains_key(k));
                        continue;
                    }
                    let mutated: HashSet<VarId> = then_writes
                        .into_iter()
                        .chain(else_writes)
                        .filter(|v| env.mutable.contains(v))
                        .collect();
                    let outside_live = |v: &VarId| {
                        let inside = then_reads
                            .get(v)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(else_reads.get(v).copied().unwrap_or(0));
                        remaining.get(v).copied().unwrap_or(0) > inside
                    };
                    let mut yes = copy_for(
                        env,
                        |v| then_reads.contains_key(v) || (mutated.contains(v) && outside_live(v)),
                        budget,
                    )?;
                    let mut no = copy_for(
                        env,
                        |v| else_reads.contains_key(v) || (mutated.contains(v) && outside_live(v)),
                        budget,
                    )?;
                    execute(then_block, &mut yes, remaining, budget)?;
                    execute(else_block, &mut no, remaining, budget)?;
                    for var in mutated {
                        if !remaining.contains_key(&var) {
                            env.bindings.remove(&var);
                            env.floats.remove(&var);
                            continue;
                        }
                        match (yes.bindings.get(&var), no.bindings.get(&var)) {
                            (Some(a), Some(b)) => {
                                if a == b {
                                    charge(budget, size(a, *budget)?)?;
                                    env.bindings.insert(var, a.clone());
                                    if yes.floats.contains(&var) && no.floats.contains(&var) {
                                        env.floats.insert(var);
                                    } else {
                                        env.floats.remove(&var);
                                    }
                                    continue;
                                }
                                let cost = size(&expanded_cond, *budget)?
                                    .checked_add(size(a, *budget)?)?
                                    .checked_add(size(b, *budget)?)?
                                    .checked_add(1)?;
                                charge(budget, cost)?;
                                env.bindings.insert(
                                    var,
                                    Expr::Select {
                                        cond: Box::new(expanded_cond.clone()),
                                        then: Box::new(a.clone()),
                                        otherwise: Box::new(b.clone()),
                                    },
                                );
                                if yes.floats.contains(&var) && no.floats.contains(&var) {
                                    env.floats.insert(var);
                                } else {
                                    env.floats.remove(&var);
                                }
                            }
                            _ => {
                                env.bindings.remove(&var);
                                env.floats.remove(&var);
                            }
                        }
                    }
                    env.bindings.retain(|k, _| remaining.contains_key(k));
                }
                _ => return None,
            }
        }
        Some(())
    }
    let mut allowed: HashSet<_> = free.iter().copied().collect();
    for expr in outer.values() {
        let cost = size(expr, *budget)?;
        charge(budget, cost)?;
        read_vars_of(expr, &mut |v| {
            allowed.insert(v);
        });
    }
    let mut remaining = HashMap::new();
    count_rw_block(block, &mut remaining, None, budget)?;
    count_reads_expr(value, &mut remaining, budget)?;
    let mut env = Eval {
        bindings: outer.clone(),
        declared: outer.keys().copied().chain(free.iter().copied()).collect(),
        mutable: HashSet::new(),
        floats: float_vars.iter().copied().collect(),
        allowed,
        ranges: ranges.clone(),
    };
    execute(block, &mut env, &mut remaining, budget)?;
    expand(value, &env, budget)
}

fn term_expr_float(expr: &Expr, floats: &HashSet<VarId>) -> bool {
    match expr {
        Expr::Const(radix_kir::ir::Constant::Float { .. }) => true,
        Expr::Var(var) => floats.contains(var),
        Expr::Convert { to, .. } => to.is_float(),
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, a, b) => {
            term_expr_float(a, floats) && term_expr_float(b, floats)
        }
        Expr::Select {
            then, otherwise, ..
        } => term_expr_float(then, floats) && term_expr_float(otherwise, floats),
        _ => false,
    }
}

// Refuse unknown operations as well as potentially trapping operations: even an
// unused binding must execute in the terms stage if it could fault. `ranges`
// bounds the free integer variables (the element lanes) so arithmetic over
// them can be proven instead of refused wholesale.
fn term_expr_safe(
    expr: &Expr,
    floats: &HashSet<VarId>,
    ranges: &HashMap<VarId, (i128, i128)>,
) -> bool {
    match expr {
        Expr::Const(_) | Expr::Var(_) => true,
        Expr::Arith(
            op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Rem),
            a,
            b,
        ) => {
            (matches!(op, ArithOp::Add | ArithOp::Sub | ArithOp::Mul)
                && term_expr_float(a, floats)
                && term_expr_float(b, floats)
                && term_expr_safe(a, floats, ranges)
                && term_expr_safe(b, floats, ranges))
                || safe_literal_arithmetic(*op, a, b)
                || term_int_range(expr, ranges).is_some()
        }
        Expr::Unary(radix_kir::ir::UnaryOp::Not | radix_kir::ir::UnaryOp::BitNot, value)
        | Expr::Bitcast { value, .. }
        | Expr::FloatFromBits { bits: value, .. }
        | Expr::FloatToBits { value, .. } => term_expr_safe(value, floats, ranges),
        Expr::Compare(_, a, b)
        | Expr::Arith(
            ArithOp::And
            | ArithOp::Or
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul,
            a,
            b,
        ) => term_expr_safe(a, floats, ranges) && term_expr_safe(b, floats, ranges),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            term_expr_safe(cond, floats, ranges)
                && term_expr_safe(then, floats, ranges)
                && term_expr_safe(otherwise, floats, ranges)
        }
        Expr::Convert {
            value, to, policy, ..
        } => {
            matches!(policy, radix_kir::ir::StorePolicy::Plain)
                && term_expr_safe(value, floats, ranges)
                && (to.is_float()
                    || radix_kir::semantics::integer_range(*to).is_some_and(|(lo, hi)| {
                        term_int_range(value, ranges).is_some_and(|(a, b)| a >= lo && b <= hi)
                    }))
        }
        _ => false,
    }
}

// Prove a conservative interval over the exact integers an expression can
// take: typed constants of any integer width, free variables the caller
// bounded (the element lanes), and bindings and branch merges after
// substitution, with checked host arithmetic. Every intermediate must stay
// inside ruling 17's integer envelope (`[-2^63, 2^64 - 1]`), where exact
// integer arithmetic does not fault. Unknown types, unbounded variables and
// potentially faulting children deliberately have no range; wrapping and
// bitwise forms reduce to the signed word and take no interval here.
#[doc(hidden)]
pub fn term_int_range(expr: &Expr, ranges: &HashMap<VarId, (i128, i128)>) -> Option<(i128, i128)> {
    use radix_kir::ir::Constant;
    let bounds = match expr {
        Expr::Const(Constant::Int { ty, value }) => {
            radix_kir::semantics::integer_range(*ty)?;
            (*value, *value)
        }
        Expr::Var(var) => ranges.get(var).copied()?,
        Expr::Convert {
            value, to, policy, ..
        } if matches!(policy, radix_kir::ir::StorePolicy::Plain) => {
            let (a, b) = term_int_range(value, ranges)?;
            let (lo, hi) = radix_kir::semantics::integer_range(*to)?;
            if a < lo || b > hi {
                return None;
            }
            (a, b)
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            if !term_expr_safe(cond, &HashSet::new(), ranges) {
                return None;
            }
            let (a, b) = term_int_range(then, ranges)?;
            let (c, d) = term_int_range(otherwise, ranges)?;
            (a.min(c), b.max(d))
        }
        Expr::Arith(op, a, b) => {
            let (c, d) = term_int_range(b, ranges)?;
            let (a, b) = term_int_range(a, ranges)?;
            match op {
                ArithOp::Add => (a.checked_add(c)?, b.checked_add(d)?),
                ArithOp::Sub => (a.checked_sub(d)?, b.checked_sub(c)?),
                ArithOp::Mul => {
                    let v = [
                        a.checked_mul(c)?,
                        a.checked_mul(d)?,
                        b.checked_mul(c)?,
                        b.checked_mul(d)?,
                    ];
                    (*v.iter().min()?, *v.iter().max()?)
                }
                ArithOp::Div if c > 0 || d < 0 => {
                    let floor = |x: i128, y: i128| {
                        let q = x.checked_div_euclid(y)?;
                        if y < 0 && x.checked_rem_euclid(y)? != 0 {
                            q.checked_sub(1)
                        } else {
                            Some(q)
                        }
                    };
                    let v = [floor(a, c)?, floor(a, d)?, floor(b, c)?, floor(b, d)?];
                    (*v.iter().min()?, *v.iter().max()?)
                }
                // Floor remainder has the divisor's sign and magnitude less
                // than its absolute value, irrespective of the dividend.
                ArithOp::Rem if c > 0 => (0, d.checked_sub(1)?),
                ArithOp::Rem if d < 0 => (c.checked_add(1)?, 0),
                _ => return None,
            }
        }
        _ => return None,
    };
    if !radix_kir::semantics::in_integer_envelope(bounds.0)
        || !radix_kir::semantics::in_integer_envelope(bounds.1)
    {
        return None;
    }
    Some(bounds)
}

// Only conclusions forced by the full conservative intervals are admitted.
// Unknown conditions keep both branches, including any fault in either one.
fn term_known_bool(expr: &Expr, ranges: &HashMap<VarId, (i128, i128)>) -> Option<bool> {
    use radix_kir::ir::{CompareOp, Constant, UnaryOp};
    match expr {
        Expr::Const(Constant::Bool(value)) => Some(*value),
        Expr::Unary(UnaryOp::Not, value) => term_known_bool(value, ranges).map(|v| !v),
        Expr::Arith(ArithOp::And, a, b) => {
            match (term_known_bool(a, ranges), term_known_bool(b, ranges)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            }
        }
        Expr::Arith(ArithOp::Or, a, b) => {
            match (term_known_bool(a, ranges), term_known_bool(b, ranges)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            }
        }
        Expr::Compare(op, a, b) => {
            let (alo, ahi) = term_int_range(a, ranges)?;
            let (blo, bhi) = term_int_range(b, ranges)?;
            match op {
                CompareOp::Eq if ahi < blo || bhi < alo => Some(false),
                CompareOp::Eq if alo == ahi && alo == blo && blo == bhi => Some(true),
                CompareOp::Ne if ahi < blo || bhi < alo => Some(true),
                CompareOp::Ne if alo == ahi && alo == blo && blo == bhi => Some(false),
                CompareOp::Lt if ahi < blo => Some(true),
                CompareOp::Lt if alo >= bhi => Some(false),
                CompareOp::Le if ahi <= blo => Some(true),
                CompareOp::Le if alo > bhi => Some(false),
                CompareOp::Gt if alo > bhi => Some(true),
                CompareOp::Gt if ahi <= blo => Some(false),
                CompareOp::Ge if alo >= bhi => Some(true),
                CompareOp::Ge if ahi < blo => Some(false),
                _ => None,
            }
        }
        _ => None,
    }
}

// Whether the expression provably evaluates to a signed 64-bit word: the
// wrapping and bitwise forms over word-valued operands (integer constants in
// the word, ranged variables inside it, and selects of word arms). Such a
// value always fits an `i64` fold without an interval; it may be negative,
// so a `u64` fold still needs a proven interval. Exact arithmetic forms and
// unknown expressions never qualify.
#[doc(hidden)]
pub fn term_word_result(expr: &Expr, ranges: &HashMap<VarId, (i128, i128)>) -> bool {
    use radix_kir::ir::Constant;
    match expr {
        Expr::Const(Constant::Int { ty, value }) => {
            radix_kir::semantics::integer_range(*ty).is_some()
                && *value >= i64::MIN as i128
                && *value <= i64::MAX as i128
        }
        Expr::Var(var) => ranges
            .get(var)
            .is_some_and(|(lo, hi)| *lo >= i64::MIN as i128 && *hi <= i64::MAX as i128),
        Expr::Arith(
            ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor,
            a,
            b,
        ) => term_word_result(a, ranges) && term_word_result(b, ranges),
        Expr::Select {
            then, otherwise, ..
        } => term_word_result(then, ranges) && term_word_result(otherwise, ranges),
        _ => false,
    }
}

fn safe_literal_arithmetic(op: ArithOp, a: &Expr, b: &Expr) -> bool {
    use radix_kir::ir::Constant;
    let (
        Expr::Const(Constant::Int {
            ty: radix_kir::types::ScalarType::I64,
            value: x,
        }),
        Expr::Const(Constant::Int {
            ty: radix_kir::types::ScalarType::I64,
            value: y,
        }),
    ) = (a, b)
    else {
        return false;
    };
    if i64::try_from(*x).is_err() || i64::try_from(*y).is_err() {
        return false;
    }
    let result = match op {
        ArithOp::Add => x.checked_add(*y),
        ArithOp::Sub => x.checked_sub(*y),
        ArithOp::Mul => x.checked_mul(*y),
        ArithOp::Div if *y != 0 => x.checked_div_euclid(*y).and_then(|q| {
            if *y < 0 && x.checked_rem_euclid(*y)? != 0 {
                q.checked_sub(1)
            } else {
                Some(q)
            }
        }),
        _ => None,
    };
    result.is_some_and(|value| i64::try_from(value).is_ok())
}

/// Replace free term variables without recursively rewriting the replacements.
#[doc(hidden)]
pub fn term_value_over(value: &Expr, outer: &HashMap<VarId, Expr>) -> Expr {
    fn replace(expr: &mut Expr, outer: &HashMap<VarId, Expr>) {
        if let Expr::Var(var) = expr
            && let Some(value) = outer.get(var)
        {
            *expr = value.clone();
            return;
        }
        for_each_child_mut(expr, |child| replace(child, outer));
    }
    let mut expr = value.clone();
    replace(&mut expr, outer);
    expr
}

/// Every variable `expr` reads, in tree order.
fn read_vars_of(expr: &Expr, f: &mut dyn FnMut(VarId)) {
    if let Expr::Var(var) = expr {
        f(*var);
    }
    for child in expr.children() {
        read_vars_of(child, f);
    }
}

fn rewrite_block(block: &mut Block, replacements: &HashMap<VarId, Expr>) {
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
                substitute_expr(value, replacements, &mut HashSet::new());
            }
            Stmt::Store { target, value, .. } => {
                rewrite_place(target, replacements);
                substitute_expr(value, replacements, &mut HashSet::new());
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                substitute_expr(cond, replacements, &mut HashSet::new());
                rewrite_block(then_block, replacements);
                rewrite_block(else_block, replacements);
            }
            Stmt::For { from, to, body, .. } => {
                substitute_expr(from, replacements, &mut HashSet::new());
                substitute_expr(to, replacements, &mut HashSet::new());
                rewrite_block(body, replacements);
            }
            Stmt::Loop { body } => rewrite_block(body, replacements),
            Stmt::Atomic {
                target,
                value,
                expected,
                ..
            } => {
                rewrite_place(target, replacements);
                substitute_expr(value, replacements, &mut HashSet::new());
                if let Some(expected) = expected {
                    substitute_expr(expected, replacements, &mut HashSet::new());
                }
            }
            Stmt::Fold(fold) => {
                substitute_expr(&mut fold.domain.elem, replacements, &mut HashSet::new());
            }
            Stmt::Scan(scan) => {
                substitute_expr(&mut scan.domain.elem, replacements, &mut HashSet::new());
                rewrite_place(&mut scan.output, replacements);
            }
            Stmt::FragFill { value, .. } => {
                substitute_expr(value, replacements, &mut HashSet::new());
            }
            Stmt::FragLoad { from, pitch, .. } => {
                rewrite_place(from, replacements);
                substitute_expr(pitch, replacements, &mut HashSet::new());
            }
            Stmt::FragStore { to, pitch, .. } => {
                rewrite_place(to, replacements);
                substitute_expr(pitch, replacements, &mut HashSet::new());
            }
            Stmt::Matmul2d {
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
                ..
            } => {
                for place in [a, b, c] {
                    rewrite_place(place, replacements);
                }
                for expr in [m, n, k, tile_row, tile_col] {
                    substitute_expr(expr, replacements, &mut HashSet::new());
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &mut record.detail {
                    substitute_expr(detail, replacements, &mut HashSet::new());
                }
            }
            Stmt::Var { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::TileMma { .. } => {}
        }
    }
}

fn rewrite_place(place: &mut Place, replacements: &HashMap<VarId, Expr>) {
    let index = match place {
        Place::Buffer { index, .. }
        | Place::Shared { index, .. }
        | Place::Private { index, .. }
        | Place::Scratch { index, .. } => index,
    };
    substitute_expr(index, replacements, &mut HashSet::new());
}

/// Visit every direct child of `expr` with `visit`, which may replace it.
#[doc(hidden)]
pub fn replace_expr_children(expr: &mut Expr, visit: impl FnMut(&mut Expr)) {
    for_each_child_mut(expr, visit)
}

fn for_each_child_mut(expr: &mut Expr, mut visit: impl FnMut(&mut Expr)) {
    match expr {
        Expr::Unary(_, value)
        | Expr::Convert { value, .. }
        | Expr::Bitcast { value, .. }
        | Expr::FloatFromBits { bits: value, .. }
        | Expr::FloatToBits { value, .. }
        | Expr::Extract { vector: value, .. } => visit(value),
        Expr::Arith(_, left, right)
        | Expr::Compare(_, left, right)
        | Expr::Dot {
            a: left, b: right, ..
        }
        | Expr::MulHi(left, right)
        | Expr::Word {
            a: left, b: right, ..
        }
        | Expr::Overflows {
            a: left, b: right, ..
        }
        | Expr::SubgroupBroadcast {
            value: left,
            lane: right,
        }
        | Expr::SubgroupShuffle {
            value: left,
            src_lane: right,
        } => {
            visit(left);
            visit(right);
        }
        Expr::WorkgroupBroadcast { value } => visit(value),
        Expr::Pack { lanes } => {
            for lane in lanes {
                visit(lane);
            }
        }
        Expr::Fma(a, b, c) | Expr::IntDot { a, b, acc: c, .. } => {
            visit(a);
            visit(b);
            visit(c);
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            visit(cond);
            visit(then);
            visit(otherwise);
        }
        Expr::Math { args, .. } | Expr::Decimal { args, .. } => {
            for arg in args {
                visit(arg);
            }
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => {
            let index = match from {
                Place::Buffer { index, .. }
                | Place::Shared { index, .. }
                | Place::Private { index, .. }
                | Place::Scratch { index, .. } => index,
            };
            visit(index);
        }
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
    }
}

fn block_has_placeholder(block: &Block, placeholders: &HashMap<VarId, Expr>) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
            expr_has_placeholder(value, placeholders)
        }
        Stmt::Store { target, value, .. } => {
            place_has_placeholder(target, placeholders) || expr_has_placeholder(value, placeholders)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            expr_has_placeholder(cond, placeholders)
                || block_has_placeholder(then_block, placeholders)
                || block_has_placeholder(else_block, placeholders)
        }
        Stmt::For { from, to, body, .. } => {
            expr_has_placeholder(from, placeholders)
                || expr_has_placeholder(to, placeholders)
                || block_has_placeholder(body, placeholders)
        }
        Stmt::Loop { body } => block_has_placeholder(body, placeholders),
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            place_has_placeholder(target, placeholders)
                || expr_has_placeholder(value, placeholders)
                || expected
                    .as_ref()
                    .is_some_and(|expr| expr_has_placeholder(expr, placeholders))
        }
        Stmt::Fold(fold) => expr_has_placeholder(&fold.domain.elem, placeholders),
        Stmt::Scan(scan) => {
            expr_has_placeholder(&scan.domain.elem, placeholders)
                || place_has_placeholder(&scan.output, placeholders)
        }
        Stmt::FragFill { value, .. } => expr_has_placeholder(value, placeholders),
        Stmt::FragLoad { from, pitch, .. } => {
            place_has_placeholder(from, placeholders) || expr_has_placeholder(pitch, placeholders)
        }
        Stmt::FragStore { to, pitch, .. } => {
            place_has_placeholder(to, placeholders) || expr_has_placeholder(pitch, placeholders)
        }
        Stmt::Matmul2d {
            a,
            b,
            c,
            m,
            n,
            k,
            tile_row,
            tile_col,
            ..
        } => {
            place_has_placeholder(a, placeholders)
                || place_has_placeholder(b, placeholders)
                || place_has_placeholder(c, placeholders)
                || [m, n, k, tile_row, tile_col]
                    .into_iter()
                    .any(|expr| expr_has_placeholder(expr, placeholders))
        }
        Stmt::Fault(record) => record
            .detail
            .as_ref()
            .is_some_and(|expr| expr_has_placeholder(expr, placeholders)),
        Stmt::Var { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::TileMma { .. } => false,
    })
}

fn place_has_placeholder(place: &Place, placeholders: &HashMap<VarId, Expr>) -> bool {
    let index = match place {
        Place::Buffer { index, .. }
        | Place::Shared { index, .. }
        | Place::Private { index, .. }
        | Place::Scratch { index, .. } => index,
    };
    expr_has_placeholder(index, placeholders)
}

fn expr_has_placeholder(expr: &Expr, placeholders: &HashMap<VarId, Expr>) -> bool {
    matches!(expr, Expr::Var(var) if placeholders.contains_key(var))
        || expr
            .children()
            .into_iter()
            .any(|child| expr_has_placeholder(child, placeholders))
}
