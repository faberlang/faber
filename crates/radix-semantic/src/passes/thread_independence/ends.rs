//! Exit-statement legality within one typed-HIR `filum` lane body.
//!
//! The parent `thread_independence` proof owns storage and coordinate independence;
//! this visitor separately refuses `rumpe` aimed at a lane loop and ordinary
//! `redde` from the enclosing function. Sequential execution would end the loop
//! or function for every later iteration, whereas parallel execution would stop
//! only one lane. `perge` and breaks aimed at nested sequential scopes stay legal.
//! `iace` is not an exit refused here: an error escaping the lane is admitted, and its
//! selection and delivery follow the kernel fault rule, which this visitor does not state.
//!
//! The parent creates a fresh `Ends`, visits the lane's block after its independence
//! proof, and appends `errors` to the pass diagnostics. The stack begins at that
//! lane, not at any loop outside it. Nested lane bodies establish new thread
//! targets; breakable blocks and sequential loops establish local break targets.
//! Closures, reductions, scans, and sorts are skipped as complete expression
//! subtrees by this visitor. Placement of `redde filum` belongs to the parent's
//! separate `ThreadReturns` walk, not this ordinary-return check.
//!
//! Refusals are accumulated structured `TypeMismatch` errors at statement spans.
//! HIR is never mutated, and no files, processes, resolver, or type arena are used.

use crate::{SemanticError, SemanticErrorKind};
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirStatement, HirStatementKind};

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
    /// Refusals found so far, in traversal order, with one entry per refused
    /// statement. Empty means no illegal exit was found in visited subtrees;
    /// it says nothing about the parent's other admission checks.
    pub(super) errors: Vec<SemanticError>,
}

impl Ends {
    /// Start with one thread target and no diagnostics.
    /// Visit exactly the lane body to be checked, rather than its enclosing
    /// iteration expression, so surrounding sequential scopes cannot capture its breaks.
    pub(super) fn new() -> Self {
        Self {
            targets: vec![Target::Thread],
            errors: Vec::new(),
        }
    }

    /// Record one refusal: the exit statement `stmt` with diagnostic ID `id`.
    fn refuse(&mut self, id: radix_diagnostics::DiagnosticId, stmt: &HirStatement) {
        self.errors.push(SemanticError::from_id(
            id,
            SemanticErrorKind::TypeMismatch,
            stmt.span,
        ));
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
            HirStatementKind::Break if self.targets.last() == Some(&Target::Thread) => {
                // Only while the thread body is the innermost exit scope:
                // deeper scopes take the `_` arm and stay legal.
                self.refuse(radix_diagnostics::DiagnosticId::BreakInThreadBody, stmt);
            }
            // `redde` produces the enclosing function's value; a lane cannot
            // do that for the other lanes, so every nesting depth refuses it.
            HirStatementKind::Return(_) => {
                self.refuse(radix_diagnostics::DiagnosticId::ReturnInThreadBody, stmt);
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // These constructs have their own return boundaries. Skip the entire
            // node here rather than applying the enclosing lane's return rule.
            HirExpressionKind::Closure(..)
            | HirExpressionKind::Reduction { .. }
            | HirExpressionKind::CarriedReduce { .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::Sort { .. } => {}
            HirExpressionKind::For {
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
            HirExpressionKind::ForLockstep {
                thread: Some(_),
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                self.targets.push(Target::Thread);
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.visit_block(body);
                self.targets.pop();
            }
            // Every other loop form is sequential inside the lane: a `rumpe`
            // in one of them leaves only that loop.
            HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::Loop(_)
            | HirExpressionKind::While(..) => {
                self.targets.push(Target::Sequential);
                walk_expr(self, expr);
                self.targets.pop();
            }
            _ => walk_expr(self, expr),
        }
    }
}
