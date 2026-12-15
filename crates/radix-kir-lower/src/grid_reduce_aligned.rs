//! Aligned reads of a reduction term's captured tensors: a read at the
//! element's own coordinates, the row-major linearization of the term's
//! coordinates over the source's extents (the fold's extent guard ties every
//! captured tensor of the source's rank to the source's shape, so a captured
//! tensor's extents are the source's), behind that tensor's own bounds
//! guards. Only a read of the reduction's own source is admitted: the
//! coordinates are the source's, so the read names the fold element's own
//! cell and its guards never fire. A read of any other captured tensor may
//! leave that tensor's cells (the term body may index a kernel tensor the
//! lockstep source rule did not shape-check), so it keeps the stage.
//!
//! A tensor whose type fixes every extent gives those extents as literals:
//! the term lowering folds the row-major index of a statically shaped source
//! into coordinate-times-literal arithmetic, and a literal counts as an
//! axis's extent only when it is the literal a captured tensor of the
//! source's rank (tied to the source's shape by the fold's extent guard)
//! declares for that axis.

use std::collections::{BTreeMap, HashMap, HashSet};

use radix_kir::ScalarType;
use radix_kir::VarId;
use radix_kir::ir::Expr;
use radix_kir::ir::{ArithOp, CompareOp, Constant, Place, Stmt};

use super::{TERM_VAR_BASE, TermCapture, TermStage};

/// A factor of a symbolic index: the element's coordinate on an axis, or a
/// captured tensor's extent on one.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Factor {
    Coord(u8),
    Extent(String, u8),
}

/// A symbolic index: a polynomial over [`Factor`]s, each sorted monomial with
/// its coefficient.
type Poly = BTreeMap<Vec<Factor>, i128>;

fn add(a: Poly, b: Poly, sign: i128) -> Poly {
    let mut sum = a;
    for (monomial, coefficient) in b {
        *sum.entry(monomial).or_default() += sign * coefficient;
    }
    sum.retain(|_, coefficient| *coefficient != 0);
    sum
}

fn mul(a: &Poly, b: &Poly) -> Poly {
    let mut product = Poly::new();
    for (left, x) in a {
        for (right, y) in b {
            let mut monomial = left.clone();
            monomial.extend(right.iter().cloned());
            monomial.sort();
            *product.entry(monomial).or_default() += x * y;
        }
    }
    product.retain(|_, coefficient| *coefficient != 0);
    product
}

fn one(monomial: Vec<Factor>, coefficient: i128) -> Poly {
    [(monomial, coefficient)].into_iter().collect()
}

/// The symbolic index of an expression over the bindings `env`: extents,
/// integer constants, and their sums and products under exact 64-bit
/// conversions. Anything else has no symbol. An extent of a tensor of the
/// source's rank is the source's own extent on that axis (`same`).
fn symbol(expr: &Expr, env: &HashMap<VarId, Poly>, same: &HashMap<String, String>) -> Option<Poly> {
    match expr {
        Expr::Const(Constant::Int { value, .. }) => Some(one(Vec::new(), *value)),
        Expr::Var(var) => env.get(var).cloned(),
        Expr::ExtentOf { buffer, axis } => Some(one(
            vec![Factor::Extent(
                same.get(buffer).unwrap_or(buffer).clone(),
                *axis,
            )],
            1,
        )),
        // A coordinate (below its axis's `u32` extent) and an extent widen
        // exactly into 64 bits, as do their products and sums inside the
        // index domain.
        Expr::Convert { value, to, .. } if matches!(to, ScalarType::I64 | ScalarType::U64) => {
            symbol(value, env, same)
        }
        Expr::Arith(ArithOp::Add, a, b) => {
            Some(add(symbol(a, env, same)?, symbol(b, env, same)?, 1))
        }
        Expr::Arith(ArithOp::Sub, a, b) => {
            Some(add(symbol(a, env, same)?, symbol(b, env, same)?, -1))
        }
        Expr::Arith(ArithOp::Mul, a, b) => {
            Some(mul(&symbol(a, env, same)?, &symbol(b, env, same)?))
        }
        _ => None,
    }
}

fn axis(axis: usize) -> u8 {
    u8::try_from(axis).unwrap_or(u8::MAX)
}

/// The row-major position of the element's coordinates in a tensor of `rank`
/// axes: `Σ coord(k) · Π extent(m)` for `m` above `k`.
fn aligned_poly(buffer: &str, rank: usize) -> Poly {
    let mut poly = Poly::new();
    for k in 0..rank {
        let mut monomial = vec![Factor::Coord(axis(k))];
        for m in k + 1..rank {
            monomial.push(Factor::Extent(buffer.to_owned(), axis(m)));
        }
        monomial.sort();
        poly.insert(monomial, 1);
    }
    poly
}

/// The element count of a captured tensor: the product of its axes' extents.
fn count_poly(buffer: &str, axes: usize) -> Poly {
    let mut monomial: Vec<_> = (0..axes)
        .map(|m| Factor::Extent(buffer.to_owned(), axis(m)))
        .collect();
    monomial.sort();
    one(monomial, 1)
}

/// `poly` with every extent factor replaced by the literal a statically
/// shaped tensor declares for that axis (of the source): a polynomial over
/// the coordinates alone, or `None` when an extent has no literal.
fn grounded(poly: &Poly, literals: &HashMap<(String, u8), i128>) -> Option<Poly> {
    let mut out = Poly::new();
    for (monomial, coefficient) in poly {
        let mut coords = Vec::new();
        let mut factor = *coefficient;
        for factor_of in monomial {
            match factor_of {
                Factor::Coord(_) => coords.push(factor_of.clone()),
                Factor::Extent(buffer, axis) => {
                    factor *= *literals.get(&(buffer.clone(), *axis))?;
                }
            }
        }
        coords.sort();
        *out.entry(coords).or_default() += factor;
    }
    out.retain(|_, coefficient| *coefficient != 0);
    Some(out)
}

/// Whether two symbolic indices denote the same position: equal as written,
/// or equal once every extent each reads is replaced by the literal a
/// statically shaped tensor declares for it.
fn equal(a: &Poly, b: &Poly, literals: &HashMap<(String, u8), i128>) -> bool {
    a == b
        || matches!(
            (grounded(a, literals), grounded(b, literals)),
            (Some(left), Some(right)) if left == right
        )
}

/// The placeholder an aligned read's value is bound to in the block the fusion
/// evaluates: below the term's own ids, so it collides with no term variable,
/// and substituted before any stage is built.
pub(crate) fn placeholder(read: usize) -> VarId {
    VarId(TERM_VAR_BASE - 1 - u32::try_from(read).unwrap_or(u32::MAX))
}

/// The term's block with every captured-tensor read at the element's own
/// coordinates bound to a placeholder, the dead guards and the index
/// arithmetic only they read removed; plus each placeholder and the tensor it
/// reads. `None` when a captured tensor is read anywhere else, a guard is not
/// an aligned read's own, or a fault remains.
pub(super) fn aligned_block(
    term: &TermStage,
    source: &str,
    static_count: Option<u64>,
) -> Option<(Vec<Stmt>, Vec<(VarId, String)>)> {
    let rank = term.coords.len();
    // Every captured tensor a read may name: the source, or a tensor of the
    // same rank whose shape the fold proves equal to the source's.
    let buffers: Vec<(String, usize)> = term
        .captures
        .iter()
        .filter_map(|capture| match capture {
            TermCapture::Tensor { name, axes, .. } => Some((name.clone(), axes.len())),
            TermCapture::Scalar { .. } | TermCapture::Record { .. } => None,
        })
        .collect();
    if buffers.is_empty() {
        return Some((term.block.clone(), Vec::new()));
    }
    // A captured tensor of another rank than the source cannot be read at the
    // element's own coordinates: its read keeps the whole term in its stage.
    if buffers.iter().any(|(_, axes)| *axes != rank) {
        return None;
    }
    let same: HashMap<String, String> = buffers
        .iter()
        .map(|(buffer, _)| (buffer.clone(), source.to_owned()))
        .collect();
    // The literal extent of each axis a captured tensor of the source's rank
    // declares: keyed by the source, whose shape the fold ties it to.
    let mut literals: HashMap<(String, u8), i128> = HashMap::new();
    for capture in &term.captures {
        if let TermCapture::Tensor {
            name,
            static_extents: Some(extents),
            ..
        } = capture
            && buffers.iter().any(|(buffer, _)| buffer == name)
        {
            literals.extend(
                extents
                    .iter()
                    .enumerate()
                    .map(|(k, extent)| ((source.to_owned(), axis(k)), i128::from(*extent))),
            );
        }
    }
    // A symbol must denote the same binding wherever it is used. Exclude
    // variables written more than once, including writes in control flow.
    let mut rebound = HashSet::new();
    find_rebound(&term.block, &mut HashSet::new(), &mut rebound);
    // Pass A: recognize guards and loads with the bindings in scope at each
    // statement. A binding created later cannot justify an earlier guard.
    let mut env: HashMap<VarId, Poly> = term
        .coords
        .iter()
        .enumerate()
        .map(|(k, coord)| (*coord, one(vec![Factor::Coord(axis(k))], 1)))
        .collect();
    let mut bindings = HashMap::new();
    let mut aligned_indices = HashSet::new();
    let mut aligned_loads = Vec::new();
    let mut guards = Vec::new();
    let mut loads = 0;
    for (at, stmt) in term.block.iter().enumerate() {
        reads_of_stmt(stmt, &mut |expr| {
            if let Expr::Load {
                from: Place::Buffer { param, .. },
                ..
            } = expr
                && buffers.iter().any(|(buffer, _)| buffer == param)
            {
                loads += 1;
            }
        });
        let (var, value) = match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => (*var, value),
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                // Each captured tensor's guard is proven against that
                // tensor's own position and count. A literal limit is that
                // tensor's own static count: the source's, or another
                // capture's, which the fold's extent guard then ties to the
                // source's shape. Equal shapes do not make any other literal
                // the count (a guard at `>= 1` on six cells fires where the
                // tensor's own never would), so such a guard keeps the stage.
                if let Some((index, limit)) = buffers.iter().find_map(|(buffer, _)| {
                    let literal_count = if buffer == source {
                        static_count
                    } else {
                        capture_static_count(term, buffer)
                    };
                    guard_of(
                        cond,
                        then_block,
                        else_block,
                        &env,
                        &same,
                        &aligned_poly(source, rank),
                        &count_poly(source, rank),
                        &literals,
                        &|value: i128| literal_count.map(i128::from) == Some(value),
                    )
                }) {
                    guards.push((at, index, limit));
                }
                continue;
            }
            _ => continue,
        };
        if let Some((index, buffer)) = aligned_load(value, &buffers, source, rank, &env, &literals)
        {
            aligned_indices.insert(index);
            aligned_loads.push((at, var, buffer));
        }
        if !rebound.contains(&var)
            && let Some(poly) = symbol(value, &env, &same)
        {
            bindings.insert(var, value.clone());
            env.insert(var, poly);
        } else {
            env.remove(&var);
        }
    }
    // Every captured-tensor load is an aligned top-level one, and every
    // captured tensor is read that way; any other read of a capture, or an
    // unread one, keeps the stage.
    if loads != aligned_loads.len()
        || buffers
            .iter()
            .any(|(buffer, _)| !aligned_loads.iter().any(|(_, _, read)| read == buffer))
    {
        return None;
    }
    // Pass B: the aligned loads take placeholders, their guards go, and so
    // does the index arithmetic nothing else reads.
    let mut block = term.block.clone();
    let mut reads = Vec::new();
    for (at, var, buffer) in aligned_loads {
        reads.push((placeholder(reads.len()), buffer));
        let placeholder = placeholder(reads.len() - 1);
        block[at] = match &block[at] {
            Stmt::Let { var: let_var, .. } if *let_var == var => Stmt::Let {
                var,
                value: Expr::Var(placeholder),
            },
            Stmt::Assign { .. } => Stmt::Assign {
                var,
                value: Expr::Var(placeholder),
            },
            _ => return None,
        };
    }
    let mut arithmetic = HashSet::new();
    let mut drop_guards = vec![false; block.len()];
    for (at, index, limit) in guards {
        if !aligned_indices.contains(&index) {
            continue;
        }
        let mut vars = HashSet::from([index]);
        read_vars_of(limit, &mut |var| {
            vars.insert(var);
        });
        closure(&vars, &bindings, &mut arithmetic);
        drop_guards[at] = true;
    }
    let mut kept = Vec::with_capacity(block.len());
    for (stmt, drop) in block.into_iter().zip(drop_guards) {
        if !drop {
            kept.push(stmt);
        }
    }
    prune(&mut kept, &arithmetic);
    (!super::contains_fault(&kept)).then_some((kept, reads))
}

/// The static element count of the captured tensor `buffer`: `None` for a
/// tensor of run-time shape, whose guard a literal never bounds.
fn capture_static_count(term: &TermStage, buffer: &str) -> Option<u64> {
    term.captures.iter().find_map(|capture| match capture {
        TermCapture::Tensor {
            name, static_count, ..
        } if name == buffer => *static_count,
        TermCapture::Tensor { .. } | TermCapture::Scalar { .. } | TermCapture::Record { .. } => {
            None
        }
    })
}

/// The value that loads a captured tensor at the element's own coordinates:
/// the variable the load indexes and the tensor (the source, or a tensor of
/// the same rank proven to share the source's shape by the fold). Any other
/// captured tensor keeps its stage.
fn aligned_load(
    value: &Expr,
    buffers: &[(String, usize)],
    source: &str,
    rank: usize,
    env: &HashMap<VarId, Poly>,
    literals: &HashMap<(String, u8), i128>,
) -> Option<(VarId, String)> {
    let Expr::Load {
        from: Place::Buffer { param, index },
        ..
    } = value
    else {
        return None;
    };
    let (buffer, axes) = buffers.iter().find(|(buffer, _)| buffer == param)?;
    if *axes != rank {
        return None;
    }
    let Expr::Var(index) = index.as_ref() else {
        return None;
    };
    env.get(index)
        .filter(|poly| equal(poly, &aligned_poly(source, rank), literals))
        .map(|_| (*index, buffer.clone()))
}

/// Only a single definition can have one symbolic value for both guard and
/// load. Count possible writes even in branches and loops.
fn find_rebound(block: &[Stmt], seen: &mut HashSet<VarId>, rebound: &mut HashSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, .. } | Stmt::Assign { var, .. } => {
                if !seen.insert(*var) {
                    rebound.insert(*var);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                find_rebound(then_block, seen, rebound);
                find_rebound(else_block, seen, rebound);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => find_rebound(body, seen, rebound),
            _ => {}
        }
    }
}

/// A guard against zero or the source's element count, on an index already
/// proven aligned at the guard.
fn guard_of<'a>(
    cond: &'a Expr,
    then_block: &[Stmt],
    else_block: &[Stmt],
    env: &HashMap<VarId, Poly>,
    same: &HashMap<String, String>,
    position: &Poly,
    count: &Poly,
    literals: &HashMap<(String, u8), i128>,
    literal_count: &dyn Fn(i128) -> bool,
) -> Option<(VarId, &'a Expr)> {
    let [Stmt::Fault(_)] = then_block else {
        return None;
    };
    if !else_block.is_empty() {
        return None;
    }
    let Expr::Compare(op @ (CompareOp::Lt | CompareOp::Ge), index, limit) = cond else {
        return None;
    };
    let Expr::Var(var) = index.as_ref() else {
        return None;
    };
    if !env
        .get(var)
        .is_some_and(|poly| equal(poly, position, literals))
    {
        return None;
    }
    let bounds = if *op == CompareOp::Lt {
        matches!(limit.as_ref(), Expr::Const(Constant::Int { value: 0, .. }))
    } else {
        matches!(limit.as_ref(), Expr::Const(Constant::Int { value, .. })
            if literal_count(*value))
            || symbol(limit, env, same).is_some_and(|limit| equal(&limit, count, literals))
    };
    bounds.then_some((*var, limit))
}

/// The variables an aligned read's index arithmetic reads, through their own
/// bindings.
fn closure(vars: &HashSet<VarId>, bindings: &HashMap<VarId, Expr>, into: &mut HashSet<VarId>) {
    for var in vars {
        if !into.insert(*var) {
            continue;
        }
        if let Some(value) = bindings.get(var) {
            read_vars_of(value, &mut |read| {
                if !into.contains(&read) {
                    closure(&[read].into_iter().collect(), bindings, into);
                }
            });
        }
    }
}

/// Remove the aligned reads' dead index arithmetic: a binding goes only when
/// it is one of theirs and no remaining statement reads it. Every other
/// statement keeps its place, faulting or not.
fn prune(block: &mut Vec<Stmt>, arithmetic: &HashSet<VarId>) {
    loop {
        let mut read = HashSet::new();
        for stmt in block.iter() {
            reads_of_stmt(stmt, &mut |expr| {
                if let Expr::Var(var) = expr {
                    read.insert(*var);
                }
            });
        }
        let before = block.len();
        block.retain(|stmt| match stmt {
            Stmt::Let { var, .. } | Stmt::Assign { var, .. } | Stmt::Var { var, .. } => {
                !arithmetic.contains(var) || read.contains(var)
            }
            _ => true,
        });
        if block.len() == before {
            return;
        }
    }
}

/// Every expression of a statement, nested blocks included.
fn reads_of_block(stmts: &[Stmt], f: &mut impl FnMut(&Expr)) {
    for stmt in stmts {
        reads_of_stmt(stmt, f);
    }
}

fn reads_of_stmt(stmt: &Stmt, f: &mut impl FnMut(&Expr)) {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => reads_of_expr(value, f),
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            reads_of_expr(cond, f);
            reads_of_block(then_block, f);
            reads_of_block(else_block, f);
        }
        Stmt::For { from, to, body, .. } => {
            reads_of_expr(from, f);
            reads_of_expr(to, f);
            reads_of_block(body, f);
        }
        Stmt::Loop { body } => reads_of_block(body, f),
        Stmt::Store { target, value, .. } => {
            reads_of_expr(target.index(), f);
            reads_of_expr(value, f);
        }
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            reads_of_expr(target.index(), f);
            reads_of_expr(value, f);
            if let Some(expected) = expected {
                reads_of_expr(expected, f);
            }
        }
        Stmt::FragFill { value, .. } => reads_of_expr(value, f),
        Stmt::FragLoad { from, pitch, .. }
        | Stmt::FragStore {
            to: from, pitch, ..
        } => {
            reads_of_expr(from.index(), f);
            reads_of_expr(pitch, f);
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
            for expr in [a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col] {
                reads_of_expr(expr, f);
            }
        }
        Stmt::Fault(record) => {
            if let Some(detail) = &record.detail {
                reads_of_expr(detail, f);
            }
        }
        Stmt::Var { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::Fold(_)
        | Stmt::Scan(_)
        | Stmt::TileMma { .. } => {}
    }
}

fn reads_of_expr(expr: &Expr, f: &mut impl FnMut(&Expr)) {
    f(expr);
    for child in expr.children() {
        reads_of_expr(child, f);
    }
}

fn read_vars_of(expr: &Expr, f: &mut impl FnMut(VarId)) {
    reads_of_expr(expr, &mut |expr| {
        if let Expr::Var(var) = expr {
            f(*var);
        }
    });
}
