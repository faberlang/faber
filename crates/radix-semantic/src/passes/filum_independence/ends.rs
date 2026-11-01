//! Statement-exit legality for one `filum` loop body.
//!
//! The parallel-lane admission proof lives in `filum_independence.rs`; this
//! visitor owns the narrower question of which exit statements a lane body
//! may contain. Run in order, `rumpe` and `redde` stop every later iteration;
//! run in parallel only the lane that reached them stops. Placement would
//! change the result, so both are refused by name. `perge` skips one lane
//! and stays legal, as do `rumpe`/`perge` aimed at a sequential loop inside
//! the lane and a `redde` inside a closure or a reduction term body (both
//! return a value of their own, not from the enclosing function).
//!
//! Input is the typed-HIR block of one lane body (the parent pass runs this
//! after the independence proof of the same body). Output is `Ends::errors`:
//! one structured [`SemanticError`] per refusal, which the caller extends
//! its own error list with. Nothing is mutated and no other phase is
//! consulted.

use crate::{SemanticError, SemanticErrorKind};
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirStatement, HirStatementKind};

/// Issue of a `rumpe` that would end the `filum` loop, not just this lane.
pub(super) const BREAK_ISSUE: &str = "break_in_thread_body";
/// Issue of a `redde` inside a lane body: it would return from the enclosing
/// function, whose value no single lane may produce.
pub(super) const RETURN_ISSUE: &str = "return_in_thread_body";

/// What a `rumpe` at this point would leave.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    /// The innermost exit scope is the thread body itself: a `rumpe` here
    /// ends the whole `filum` loop.
    Thread,
    /// The innermost exit scope is a loop or block scope inside the lane: a
    /// `rumpe` here leaves that sequential construct only.
    Sequential,
}

/// Walks the body of one `filum` loop, collecting one error per illegal
/// exit statement.
pub(super) struct Ends {
    /// Innermost exit scope around the cursor, innermost last. A `rumpe` is
    /// judged against the top of this stack.
    targets: Vec<Target>,
    /// Refusals found so far, in source order. The caller merges these into
    /// the pass-level error list.
    pub(super) errors: Vec<SemanticError>,
}

impl Ends {
    /// Starts inside the body of the thread loop being checked.
    pub(super) fn new() -> Self {
        Self {
            targets: vec![Target::Thread],
            errors: Vec::new(),
        }
    }

    /// Record one refusal: the exit statement `stmt` with issue `issue`.
    fn refuse(&mut self, issue: &'static str, stmt: &HirStatement) {
        self.errors.push(
            SemanticError::structured(SemanticErrorKind::TypeMismatch, stmt.span)
                .with_arg("issue", issue),
        );
    }
}

impl HirVisitor for Ends {
    fn visit_block(&mut self, block: &HirBlock) {
        // A `breakable` block carries a loop-scope marker: a `rumpe` inside
        // it targets that scope, not the `filum` loop around it.
        let scope = block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_scope);
        if scope {
            self.targets.push(Target::Sequential);
        }
        walk_block(self, block);
        if scope {
            self.targets.pop();
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Rumpe if self.targets.last() == Some(&Target::Thread) => {
                // Only while the thread body is the innermost exit scope:
                // deeper scopes take the `_` arm and stay legal.
                self.refuse(BREAK_ISSUE, stmt);
            }
            // `redde` produces the enclosing function's value; a lane cannot
            // do that for the other lanes, so every nesting depth refuses it.
            HirStatementKind::Redde(_) => self.refuse(RETURN_ISSUE, stmt),
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // A closure or a term body returns its own value.
            HirExpressionKind::Clausura(..)
            | HirExpressionKind::Reduction { .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::Sort { .. } => {}
            HirExpressionKind::Itera {
                filum: Some(_),
                iter,
                body,
                ..
            } => {
                // The iteration source is evaluated outside the lanes and
                // keeps the enclosing scope; the body is a new thread body.
                self.visit_expr(iter);
                self.targets.push(Target::Thread);
                self.visit_block(body);
                self.targets.pop();
            }
            // Every other loop form is sequential inside the lane: a `rumpe`
            // in one of them leaves only that loop.
            HirExpressionKind::Itera { .. }
            | HirExpressionKind::IteraLockstep { .. }
            | HirExpressionKind::IteraRange { .. }
            | HirExpressionKind::Loop(_)
            | HirExpressionKind::Dum(..) => {
                self.targets.push(Target::Sequential);
                walk_expr(self, expr);
                self.targets.pop();
            }
            _ => walk_expr(self, expr),
        }
    }
}
