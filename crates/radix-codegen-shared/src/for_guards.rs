//! Materialize or borrow first-class `for` (`itera`) head guards (`while` / `until` / `if`)
//! for non-Faber source emitters.
//!
//! `HirExpressionKind::For` and `HirExpressionKind::ForLockstep` carry their
//! optional termination guard (`dum` / `while` or `donec` / `until`) and `if` (`si`)
//! filter guard directly so `radix-hir-faber` preserves them verbatim and `radix-semantic`
//! runs flow-sensitive narrowing on them. Source emitters run:
//!
//! 1. `body.statements[..guard_prelude_len]` (head binding projections / conversions),
//! 2. `if !<cond> { break }` (for `while`) or `if <cond> { break }` (for `until`),
//! 3. `if <filter> { <rest of body> }` (when `filter` is present), or `<rest of body>`.
//!
//! Emitters that can lower the split slices directly call [`ForGuardView::new`] to avoid
//! cloning nested loop tails. Source emitters that lower a loop body through their own
//! `If` / `Break` machinery call [`materialize_for_guards`], which borrows the original
//! block without allocation when neither guard is present.

use std::borrow::Cow;

use radix_hir::visit::HirVisitor;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLoopGuard, HirLoopGuardPolarity,
    HirStatement, HirStatementKind, HirUnOp,
};
use radix_types::TypeId;

/// Synthetic HIR ID reserved for materialized loop-guard `if` expressions;
/// target emitters never look up presentation or analysis side tables on it.
pub const SYNTHETIC_GUARD_IF_ID: HirId = HirId(u32::MAX);
const SYNTHETIC_GUARD_STMT_ID: HirId = HirId(u32::MAX - 1);
const SYNTHETIC_GUARD_BREAK_ID: HirId = HirId(u32::MAX - 2);
const SYNTHETIC_FILTER_IF_ID: HirId = HirId(u32::MAX - 3);
const SYNTHETIC_FILTER_STMT_ID: HirId = HirId(u32::MAX - 4);
const SYNTHETIC_GUARD_NOT_ID: HirId = HirId(u32::MAX - 5);

/// Borrowed view of a `for` (`itera`) loop body split around its optional
/// termination guard (`while` / `until`) and `if` filter guard.
///
/// Unlike [`materialize_for_guards`], constructing this view never clones
/// prelude statements, guard/filter expressions, or loop-tail subtrees, so
/// nested guarded loops can be emitted without quadratic AST copying.
#[derive(Clone, Copy, Debug)]
pub struct ForGuardView<'a> {
    /// Original loop body block.
    pub body: &'a HirBlock,
    /// Head binding projections / conversions evaluated before the guards.
    pub prelude: &'a [HirStatement],
    /// Optional termination guard (`while` / `until`).
    pub guard: Option<&'a HirLoopGuard>,
    /// Optional `if` filter condition wrapping the loop tail.
    pub filter: Option<&'a HirExpression>,
    /// Remaining body statements after `prelude`.
    pub tail_statements: &'a [HirStatement],
    /// Optional trailing expression of `body`.
    pub tail_expr: Option<&'a HirExpression>,
    /// Enclosing loop expression's `ty` for synthetic guard/filter wrappers.
    pub loop_ty: Option<TypeId>,
}

impl<'a> ForGuardView<'a> {
    /// Split `body` into borrowed prelude, guard, filter, and tail views.
    #[must_use]
    pub fn new(
        body: &'a HirBlock,
        guard_prelude_len: usize,
        guard: Option<&'a HirLoopGuard>,
        filter: Option<&'a HirExpression>,
        loop_ty: Option<TypeId>,
    ) -> Self {
        let prelude_end = guard_prelude_len.min(body.statements.len());
        let (prelude, tail_statements) = body.statements.split_at(prelude_end);
        Self {
            body,
            prelude,
            guard,
            filter,
            tail_statements,
            tail_expr: body.expr.as_deref(),
            loop_ty,
        }
    }

    /// Return `true` when either a termination guard or a filter guard is present.
    #[must_use]
    pub const fn has_guards(&self) -> bool {
        self.guard.is_some() || self.filter.is_some()
    }

    /// Borrow the original unguarded block directly when neither guard is present.
    #[must_use]
    pub const fn as_unguarded_block(&self) -> Option<&'a HirBlock> {
        if self.has_guards() {
            None
        } else {
            Some(self.body)
        }
    }

    /// Construct the single-statement `{ break }` leaf block for `self.guard`
    /// without cloning the guard condition or loop tail.
    #[must_use]
    pub fn guard_break_block(&self) -> Option<HirBlock> {
        let guard = self.guard?;
        let span = guard.cond.span;
        let break_stmt = HirStatement {
            id: SYNTHETIC_GUARD_BREAK_ID,
            kind: HirStatementKind::Break(None),
            span,
        };
        Some(HirBlock::simple(vec![break_stmt], None, span))
    }

    /// Visit the borrowed loop body in evaluation order (prelude, guard
    /// condition, filter condition, tail statements, tail expression) without
    /// synthesizing wrapper nodes or cloning subtrees.
    pub fn visit_with<V: HirVisitor>(&self, visitor: &mut V) {
        for stmt in self.prelude {
            visitor.visit_stmt(stmt);
        }
        if let Some(guard) = self.guard {
            visitor.visit_expr(&guard.cond);
        }
        if let Some(filter) = self.filter {
            visitor.visit_expr(filter);
        }
        for stmt in self.tail_statements {
            visitor.visit_stmt(stmt);
        }
        if let Some(expr) = self.tail_expr {
            visitor.visit_expr(expr);
        }
    }

    /// Materialize this view into an owned block when guards are present, or
    /// borrow [`Self::body`] directly when unguarded.
    #[must_use]
    pub fn materialize(&self) -> Cow<'a, HirBlock> {
        materialize_for_guards(
            self.body,
            self.prelude.len(),
            self.guard,
            self.filter,
            self.loop_ty,
        )
    }
}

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

#[cfg(test)]
#[path = "for_guards_test.rs"]
mod tests;
