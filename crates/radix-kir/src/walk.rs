//! Tree walking helpers shared by the analyses.

use crate::ir::{Expr, Stmt};

/// Call `f` on every statement of `block`, outer statements before the ones
/// nested in them, in source order.
pub(crate) fn for_each_stmt<'a>(block: &'a [Stmt], f: &mut dyn FnMut(&'a Stmt)) {
    for stmt in block {
        f(stmt);
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for_each_stmt(then_block, f);
                for_each_stmt(else_block, f);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => for_each_stmt(body, f),
            _ => {}
        }
    }
}

/// The expressions a statement evaluates directly (not those of nested
/// statements), including place indices.
pub(crate) fn exprs_of_stmt(stmt: &Stmt) -> Vec<&Expr> {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::FragFill { value, .. } => {
            vec![value]
        }
        Stmt::Store { target, value, .. } => vec![target.index(), value],
        Stmt::If { cond, .. } => vec![cond],
        Stmt::For { from, to, .. } => vec![from, to],
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            let mut out = vec![target.index(), value];
            out.extend(expected.as_ref());
            out
        }
        Stmt::Fold(fold) => vec![&fold.domain.elem],
        Stmt::Scan(scan) => vec![&scan.domain.elem, scan.output.index()],
        Stmt::FragLoad { from, pitch, .. } => vec![from.index(), pitch],
        Stmt::FragStore {
            to,
            pitch,
            epilogue,
            ..
        } => {
            let mut v = vec![to.index(), pitch];
            if let Some(e) = epilogue {
                v.extend(e.places().iter().map(|p| p.index()));
                v.extend(e.exprs());
            }
            v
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
        } => vec![a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col],
        Stmt::Fault(record) => record.detail.iter().collect(),
        Stmt::Var { .. }
        | Stmt::Loop { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::TileMma { .. } => Vec::new(),
    }
}

/// Call `f` on `expr` and every sub-expression, parents first.
pub fn for_each_expr<'a>(expr: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    f(expr);
    for child in expr.children() {
        for_each_expr(child, f);
    }
}

/// Call `f` on every expression evaluated anywhere in `block`.
pub fn for_each_expr_in_block<'a>(block: &'a [Stmt], f: &mut dyn FnMut(&'a Expr)) {
    for_each_stmt(block, &mut |stmt| {
        for expr in exprs_of_stmt(stmt) {
            for_each_expr(expr, f);
        }
    });
}
