//! Materialize first-class `for` (`itera`) head guards (`until` / `if`) into an
//! equivalent `HirBlock` for non-Faber source emitters.
//!
//! `HirExpressionKind::For` and `HirExpressionKind::ForLockstep` carry their
//! optional `until` (`donec`) stop guard and `if` (`si`) filter guard directly
//! so `radix-hir-faber` preserves them verbatim and `radix-semantic` runs
//! flow-sensitive narrowing on them. Source emitters for target languages that
//! lower a loop body through their own `If` / `Break` machinery call
//! [`materialize_for_guards`] to run:
//!
//! 1. `body.statements[..guard_prelude_len]` (head binding projections / conversions),
//! 2. `if <until> { break }` (when `until` is present),
//! 3. `if <filter> { <rest of body> }` (when `filter` is present), or `<rest of body>`.
//!
//! When neither guard is present, the original block is borrowed without allocation.

use std::borrow::Cow;

use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirStatement, HirStatementKind,
};
use radix_types::TypeId;

/// Synthetic HIR IDs reserved for materialized loop-guard wrappers; target
/// emitters never look up presentation or analysis side tables on these nodes.
const SYNTHETIC_UNTIL_IF_ID: HirId = HirId(u32::MAX);
const SYNTHETIC_UNTIL_STMT_ID: HirId = HirId(u32::MAX - 1);
const SYNTHETIC_UNTIL_BREAK_ID: HirId = HirId(u32::MAX - 2);
const SYNTHETIC_FILTER_IF_ID: HirId = HirId(u32::MAX - 3);
const SYNTHETIC_FILTER_STMT_ID: HirId = HirId(u32::MAX - 4);

/// Materialize optional `until` and `filter` guards into a `HirBlock`.
///
/// `loop_ty` should be the enclosing loop expression's `ty` (typically
/// `Some(vacuum)`) so synthetic `If` wrappers carry the same statement-position
/// unit type as lowered `if` statements.
#[must_use]
pub fn materialize_for_guards<'a>(
    body: &'a HirBlock,
    guard_prelude_len: usize,
    until: Option<&HirExpression>,
    filter: Option<&HirExpression>,
    loop_ty: Option<TypeId>,
) -> Cow<'a, HirBlock> {
    if until.is_none() && filter.is_none() {
        return Cow::Borrowed(body);
    }
    let prelude_end = guard_prelude_len.min(body.statements.len());
    let mut statements = Vec::with_capacity(prelude_end + 2 + body.statements.len() - prelude_end);
    statements.extend(body.statements[..prelude_end].iter().cloned());

    if let Some(until_expr) = until {
        let span = until_expr.span;
        let break_stmt = HirStatement {
            id: SYNTHETIC_UNTIL_BREAK_ID,
            kind: HirStatementKind::Break,
            span,
        };
        let if_expr = HirExpression {
            id: SYNTHETIC_UNTIL_IF_ID,
            kind: HirExpressionKind::If {
                cond: Box::new(until_expr.clone()),
                then_block: HirBlock::simple(vec![break_stmt], None, span),
                then_catch: None,
                else_block: None,
            },
            ty: loop_ty,
            span,
        };
        statements.push(HirStatement {
            id: SYNTHETIC_UNTIL_STMT_ID,
            kind: HirStatementKind::Expr(if_expr),
            span,
        });
    }

    let tail_expr = if let Some(filter_expr) = filter {
        let inner_block = HirBlock {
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
        statements,
        expr: tail_expr,
        end: body.end.clone(),
        breakable: None,
        span: body.span,
    })
}
