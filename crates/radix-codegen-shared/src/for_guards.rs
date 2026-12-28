//! Materialize first-class `for` (`itera`) head guards (`while` / `until` / `if`) into an
//! equivalent `HirBlock` for non-Faber source emitters.
//!
//! `HirExpressionKind::For` and `HirExpressionKind::ForLockstep` carry their
//! optional termination guard (`dum` / `while` or `donec` / `until`) and `if` (`si`)
//! filter guard directly so `radix-hir-faber` preserves them verbatim and `radix-semantic`
//! runs flow-sensitive narrowing on them. Source emitters for target languages that
//! lower a loop body through their own `If` / `Break` machinery call
//! [`materialize_for_guards`] to run:
//!
//! 1. `body.statements[..guard_prelude_len]` (head binding projections / conversions),
//! 2. `if !<cond> { break }` (for `while`) or `if <cond> { break }` (for `until`),
//! 3. `if <filter> { <rest of body> }` (when `filter` is present), or `<rest of body>`.
//!
//! When neither guard is present, the original block is borrowed without allocation.

use std::borrow::Cow;

use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLoopGuard, HirLoopGuardPolarity,
    HirStatement, HirStatementKind, HirUnOp,
};
use radix_types::TypeId;

/// Synthetic HIR IDs reserved for materialized loop-guard wrappers; target
/// emitters never look up presentation or analysis side tables on these nodes.
const SYNTHETIC_GUARD_IF_ID: HirId = HirId(u32::MAX);
const SYNTHETIC_GUARD_STMT_ID: HirId = HirId(u32::MAX - 1);
const SYNTHETIC_GUARD_BREAK_ID: HirId = HirId(u32::MAX - 2);
const SYNTHETIC_FILTER_IF_ID: HirId = HirId(u32::MAX - 3);
const SYNTHETIC_FILTER_STMT_ID: HirId = HirId(u32::MAX - 4);
const SYNTHETIC_GUARD_NOT_ID: HirId = HirId(u32::MAX - 5);

/// Materialize optional termination (`while` / `until`) and `filter` guards into a `HirBlock`.
///
/// `loop_ty` should be the enclosing loop expression's `ty` (typically
/// `Some(vacuum)`) so synthetic `If` wrappers carry the same statement-position
/// unit type as lowered `if` statements.
#[must_use]
pub fn materialize_for_guards<'a>(
    body: &'a HirBlock,
    guard_prelude_len: usize,
    guard: Option<&HirLoopGuard>,
    filter: Option<&HirExpression>,
    loop_ty: Option<TypeId>,
) -> Cow<'a, HirBlock> {
    if guard.is_none() && filter.is_none() {
        return Cow::Borrowed(body);
    }
    let prelude_end = guard_prelude_len.min(body.statements.len());
    let mut statements = Vec::with_capacity(prelude_end + 2 + body.statements.len() - prelude_end);
    statements.extend(body.statements[..prelude_end].iter().cloned());

    if let Some(guard) = guard {
        let span = guard.cond.span;
        let break_cond = match guard.polarity {
            HirLoopGuardPolarity::While => HirExpression {
                id: SYNTHETIC_GUARD_NOT_ID,
                kind: HirExpressionKind::Unary(HirUnOp::Not, guard.cond.clone()),
                ty: guard.cond.ty,
                span,
            },
            HirLoopGuardPolarity::Until => (*guard.cond).clone(),
        };
        let break_stmt = HirStatement {
            id: SYNTHETIC_GUARD_BREAK_ID,
            kind: HirStatementKind::Break(None),
            span,
        };
        let if_expr = HirExpression {
            id: SYNTHETIC_GUARD_IF_ID,
            kind: HirExpressionKind::If {
                cond: Box::new(break_cond),
                then_block: HirBlock::simple(vec![break_stmt], None, span),
                then_catch: None,
                else_block: None,
            },
            ty: loop_ty,
            span,
        };
        statements.push(HirStatement {
            id: SYNTHETIC_GUARD_STMT_ID,
            kind: HirStatementKind::Expr(if_expr),
            span,
        });
    }

    let tail_expr = if let Some(filter_expr) = filter {
        let inner_block = HirBlock {
            discipline: Default::default(),
            statements: body.statements[prelude_end..].to_vec(),
            expr: body.expr.clone(),
            end: body.end.clone(),
            breakable: body.breakable,
            span: body.span,
        };
        let if_expr = HirExpression {
            id: SYNTHETIC_FILTER_IF_ID,
            kind: HirExpressionKind::If {
                cond: Box::new(filter_expr.clone()),
                then_block: inner_block,
                then_catch: None,
                else_block: None,
            },
            ty: loop_ty,
            span: body.span,
        };
        statements.push(HirStatement {
            id: SYNTHETIC_FILTER_STMT_ID,
            kind: HirStatementKind::Expr(if_expr),
            span: body.span,
        });
        None
    } else {
        statements.extend(body.statements[prelude_end..].iter().cloned());
        body.expr.clone()
    };

    Cow::Owned(HirBlock {
        discipline: Default::default(),
        statements,
        expr: tail_expr,
        end: body.end.clone(),
        breakable: None,
        span: body.span,
    })
}
