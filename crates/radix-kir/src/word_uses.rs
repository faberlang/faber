//! Identify wrapping bindings used exclusively by one word conversion.

use crate::ir::{ArithOp, StorePolicy};
use crate::{Expr, ScalarType, Stmt, VarId};
use std::collections::{BTreeMap, BTreeSet};

/// Return immutable `Let` bindings whose wrapping ring arithmetic feeds only a
/// single narrowing conversion to a 32-bit integer word.
pub fn reduced_bindings(block: &[Stmt]) -> BTreeSet<VarId> {
    let mut uses = BTreeMap::<VarId, usize>::new();
    let mut bindings = BTreeMap::<VarId, &Expr>::new();
    let mut roots = Vec::new();
    let mut definitions = BTreeSet::new();
    let mut duplicates = BTreeSet::new();
    fn expr<'a>(e: &'a Expr, uses: &mut BTreeMap<VarId, usize>, roots: &mut Vec<VarId>) {
        if let Expr::Var(v) = e {
            *uses.entry(*v).or_default() += 1;
        }
        if let Expr::Convert {
            value,
            to: ScalarType::U32 | ScalarType::I32,
            policy: StorePolicy::Wrapping,
            ..
        } = e
            && let Expr::Var(v) = value.as_ref()
        {
            roots.push(*v);
        }
        for child in e.children() {
            expr(child, uses, roots);
        }
    }
    fn walk<'a>(
        block: &'a [Stmt],
        uses: &mut BTreeMap<VarId, usize>,
        bindings: &mut BTreeMap<VarId, &'a Expr>,
        roots: &mut Vec<VarId>,
        definitions: &mut BTreeSet<VarId>,
        duplicates: &mut BTreeSet<VarId>,
    ) {
        for stmt in block {
            let defined = match stmt {
                Stmt::Let { var, .. } | Stmt::Var { var, .. } | Stmt::For { var, .. } => vec![*var],
                Stmt::Atomic { result, .. } => result.iter().copied().collect(),
                Stmt::Fold(fold) => vec![fold.domain.index, fold.result],
                Stmt::Scan(scan) => vec![scan.domain.index],
                _ => Vec::new(),
            };
            for var in defined {
                if !definitions.insert(var) {
                    duplicates.insert(var);
                }
            }
            let mut values: Vec<&Expr> = Vec::new();
            match stmt {
                Stmt::Let { var, value } => {
                    bindings.insert(*var, value);
                    values.push(value);
                }
                Stmt::Assign { value, .. } | Stmt::FragFill { value, .. } => values.push(value),
                Stmt::Store { target, value, .. } => {
                    values.push(target.index());
                    values.push(value);
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    values.push(cond);
                    walk(then_block, uses, bindings, roots, definitions, duplicates);
                    walk(else_block, uses, bindings, roots, definitions, duplicates);
                }
                Stmt::For { from, to, body, .. } => {
                    values.push(from);
                    values.push(to);
                    walk(body, uses, bindings, roots, definitions, duplicates);
                }
                Stmt::Loop { body } => walk(body, uses, bindings, roots, definitions, duplicates),
                Stmt::Atomic {
                    target,
                    value,
                    expected,
                    ..
                } => {
                    values.push(target.index());
                    values.push(value);
                    values.extend(expected.iter());
                }
                Stmt::Fold(fold) => values.push(&fold.domain.elem),
                Stmt::Scan(scan) => {
                    values.push(&scan.domain.elem);
                    values.push(scan.output.index());
                }
                Stmt::FragLoad { from, pitch, .. } => {
                    values.push(from.index());
                    values.push(pitch);
                }
                Stmt::FragStore { to, pitch, .. } => {
                    values.push(to.index());
                    values.push(pitch);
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
                    values.extend([a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col]);
                }
                Stmt::Fault(record) => values.extend(record.detail.iter()),
                Stmt::Var { .. }
                | Stmt::Break
                | Stmt::Return
                | Stmt::Barrier
                | Stmt::Fence { .. }
                | Stmt::TileMma { .. } => {}
            }
            for value in values {
                expr(value, uses, roots);
            }
        }
    }
    walk(
        block,
        &mut uses,
        &mut bindings,
        &mut roots,
        &mut definitions,
        &mut duplicates,
    );
    let mut result = BTreeSet::new();
    for mut v in roots {
        let mut chain = Vec::new();
        loop {
            if uses.get(&v) != Some(&1) || chain.contains(&v) || duplicates.contains(&v) {
                break;
            }
            chain.push(v);
            match bindings.get(&v) {
                Some(Expr::Var(next)) => v = *next,
                Some(Expr::Arith(ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul, _, _)) => {
                    result.extend(chain);
                    break;
                }
                _ => break,
            }
        }
    }
    result
}
