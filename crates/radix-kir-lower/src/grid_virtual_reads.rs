//! Bounded proof of captured tensor reads in a virtual reduction term.

use std::collections::{HashMap, HashSet};

use radix_kir::types::AccessWidth;
use radix_kir::{Expr, Place, Stmt, VarId};

use super::{TermCapture, TermStage};

type Ranges = HashMap<VarId, (i128, i128)>;
pub(super) struct Prepared {
    pub block: Vec<Stmt>,
    pub value: Expr,
    pub reads: HashMap<VarId, Expr>,
    pub free: Vec<VarId>,
    pub floats: Vec<VarId>,
    pub budget: usize,
}

fn collect_expr(expr: &Expr, used: &mut HashSet<VarId>, budget: &mut usize) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    if let Expr::Var(id) = expr {
        used.insert(*id);
    }
    for child in expr.children() {
        collect_expr(child, used, budget)?;
    }
    Some(())
}

fn collect_block(block: &[Stmt], used: &mut HashSet<VarId>, budget: &mut usize) -> Option<()> {
    for stmt in block {
        *budget = budget.checked_sub(1)?;
        match stmt {
            Stmt::Var { var, .. } => {
                used.insert(*var);
            }
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                used.insert(*var);
                collect_expr(value, used, budget)?;
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                collect_expr(cond, used, budget)?;
                collect_block(then_block, used, budget)?;
                collect_block(else_block, used, budget)?;
            }
            Stmt::Fault(_) => {}
            _ => return None,
        }
    }
    Some(())
}

struct Proof<'a> {
    term: &'a TermStage,
    ranges: &'a mut Ranges,
    used: HashSet<VarId>,
    reads: HashMap<VarId, Expr>,
    free: Vec<VarId>,
    floats: Vec<VarId>,
    budget: usize,
    next_id: u32,
}

fn rewrite(expr: &mut Expr, prefix: &[Stmt], p: &mut Proof<'_>) -> Option<()> {
    p.budget = p.budget.checked_sub(1)?;
    if let Expr::Load {
        from: Place::Buffer { param, index },
        width,
        align,
    } = expr
    {
        if *width != AccessWidth::W1 {
            return None;
        }
        let mut matches = p.term.captures.iter().filter_map(|capture| match capture {
            TermCapture::Tensor {
                name,
                elem,
                static_count: Some(count),
                ..
            } if name == param => Some((*elem, *count)),
            _ => None,
        });
        let (elem, count) = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        let index = crate::lane::term_value_expr_budget(
            prefix,
            index,
            &HashMap::new(),
            &p.free,
            &p.floats,
            p.ranges,
            &mut p.budget,
        )?;
        let mut dependencies = HashSet::new();
        collect_expr(&index, &mut dependencies, &mut p.budget)?;
        if dependencies.iter().any(|id| p.reads.contains_key(id)) {
            return None;
        }
        let (lo, hi) = crate::lane::term_int_range(&index, p.ranges)?;
        if lo < 0 || hi >= i128::from(count) {
            return None;
        }
        while p.used.contains(&VarId(p.next_id)) {
            p.budget = p.budget.checked_sub(1)?;
            p.next_id = p.next_id.checked_sub(1)?;
        }
        let id = VarId(p.next_id);
        p.next_id = p.next_id.checked_sub(1)?;
        p.used.insert(id);
        let load = Expr::Load {
            from: Place::Buffer {
                param: param.clone(),
                index: Box::new(index),
            },
            width: *width,
            align: *align,
        };
        if elem.is_float() {
            p.floats.push(id);
        } else {
            p.ranges
                .insert(id, radix_kir::semantics::integer_range(elem)?);
        }
        p.free.push(id);
        p.reads.insert(id, load);
        *expr = Expr::Var(id);
        return Some(());
    }
    let mut ok = true;
    crate::lane::replace_expr_children(expr, |child| {
        if ok && rewrite(child, prefix, p).is_none() {
            ok = false;
        }
    });
    ok.then_some(())
}

pub(super) fn prepare(term: &TermStage, ranges: &mut Ranges) -> Option<Prepared> {
    let mut names = HashSet::new();
    for capture in &term.captures {
        let TermCapture::Tensor { name, .. } = capture else {
            return None;
        };
        if !names.insert(name) {
            return None;
        }
    }
    let mut budget = crate::lane::TERM_PROOF_BUDGET;
    let mut used: HashSet<_> = term.coords.iter().copied().collect();
    collect_block(&term.block, &mut used, &mut budget)?;
    collect_expr(&term.value, &mut used, &mut budget)?;
    let mut p = Proof {
        term,
        ranges,
        used,
        reads: HashMap::new(),
        free: term.coords.clone(),
        floats: Vec::new(),
        budget,
        next_id: u32::MAX,
    };
    let mut block = Vec::with_capacity(term.block.len());
    for stmt in &term.block {
        let mut stmt = stmt.clone();
        match &mut stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => rewrite(value, &block, &mut p)?,
            Stmt::If { cond, .. } => rewrite(cond, &block, &mut p)?,
            _ => {}
        }
        block.push(stmt);
    }
    let mut value = term.value.clone();
    rewrite(&mut value, &block, &mut p)?;
    Some(Prepared {
        block,
        value,
        reads: p.reads,
        free: p.free,
        floats: p.floats,
        budget: p.budget,
    })
}
