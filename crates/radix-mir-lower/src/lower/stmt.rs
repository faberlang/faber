//! HIR statement traversal, lexical resource scopes, and context-sensitive return lowering.
//!
//! This module specializes the block, statement, and expression hooks of `HirVisitor` for
//! `FunctionBuilder`; it is not a complete program-lowering traversal. Callable/entry setup lives
//! in `lower.rs`. These hooks consume analyzed blocks with matching definition/type bindings,
//! append MIR through the builder's open frontier, and update resource, breakable, and return
//! contexts. Expression values belong to `expr.rs` and the builder's expression helpers;
//! loop/handler CFG construction belongs to `control.rs`.
//!
//! Ordinary block traversal stops when the frontier closes, skipping unreachable statements and
//! the tail expression. Directly visiting a statement on a closed frontier instead records an
//! error. `redde` may yield a captured term, fold a reduction, or return from the function, in that
//! priority order. Only ordinary valued function returns request the function-return shape check;
//! captured and folded returns instead leave through their installed iteration continuation.
//! Fall-through scopes emit resource releases; handled and terminated edges defer cleanup to their
//! handler or exit machinery. Assignment expressions used as statements retain place-aware lowering.
//! Lexical resource scopes are not binding-map snapshots: this visitor does not remove local
//! definition bindings when a block ends; resolved HIR IDs distinguish the locals.
//!
//! Unsupported forms record errors, and delegated failures may leave partial construction. This
//! visitor returns no success token and does not undo builder changes. In particular, a child
//! returning no operand does not by itself stop block traversal if the frontier is still open;
//! callers must inspect accumulated errors rather than equating continued traversal with success.
//! `lower.rs` supplies body entry and final terminators and validates the complete program. Runtime
//! release and delivery calls are represented in MIR, not executed here; no files or processes are
//! accessed.

#[allow(clippy::wildcard_imports)]
// Shared builder operations and HIR/MIR vocabulary are defined by the parent lowering module.
use super::*;
use radix_hir::visit::HirVisitor;

impl HirVisitor for FunctionBuilder<'_> {
    /// Lower a block for effects in source order while the MIR frontier remains open.
    ///
    /// Breakable blocks delegate before opening an ordinary lexical resource scope. Otherwise the
    /// tail is visited only after all reachable statements and its value is discarded. No implicit
    /// return is synthesized for that tail; function fall-through termination belongs to `lower.rs`.
    /// An open exit releases the scope; a closed handled/trapped exit preserves it for handler
    /// construction. Other closed exits pop the bookkeeping scope without emitting another release.
    /// Child errors remain on the builder; this hook produces no block result and validates no MIR.
    /// Resource-scope depth is captured before the push so normal fall-through releases only this
    /// block's resources. The release helpers, not HIR traversal order, determine cleanup order.
    fn visit_block(&mut self, block: &HirBlock) {
        if block.breakable.is_some() {
            self.lower_breakable_block(block, block.span);
            return;
        }

        let resource_depth = self.scopes.resource_scopes.len();
        self.begin_resource_scope();

        for stmt in &block.statements {
            // A sealed frontier already represents the exit: visiting later HIR would try to append
            // after a terminator rather than create an additional executable path.
            if !self.current_is_open() {
                break;
            }
            self.visit_stmt(stmt);
        }

        if let Some(expr) = &block.expr
            && self.current_is_open()
        {
            self.visit_expr(expr);
        }
        if self.current_is_open() {
            self.release_inner_resource_scopes(resource_depth, block.span);
        } else if self.scopes.has_active_capture() {
            // Preserve this block's scopes for edge-specific handler/trap cleanup.
        } else {
            // A sealed exit cannot accept release statements here. Discard only scopes introduced
            // by this block, never an enclosing lexical scope.
            self.drop_inner_resource_scopes(resource_depth);
        }
    }

    /// Lower a statement using the active return, loop-control, resource, and delivery contexts.
    ///
    /// A closed frontier records an unsupported-lowering error and remains closed. Captured
    /// value returns store to a term local and jump to its continuation; reduction value returns
    /// fold before continuing; ordinary returns perform shape/device-exit work and seal the block.
    /// A valueless return is rejected in a captured term, and thread returns remain unsupported.
    /// Other failures come from delegated lowering and may leave partial MIR. Non-no-op statements
    /// reaching the common epilogue request the device delivery check, which itself needs an open
    /// frontier in an active delivery region. A valueless ordinary return emits `Return(None)`;
    /// it is not a return of the unit constant and does not request a return-value shape check.
    /// Merely having a reduction-fold context does not redirect a valueless return.
    ///
    /// Guard clauses are visited independently in source order, so a later clause still runs after
    /// an earlier clause whose body falls through.
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if !self.current_is_open() {
            self.errors
                .push(MirError::unsupported(stmt.span, "statement after a MIR terminator"));
            return;
        }

        match &stmt.kind {
            HirStatementKind::Local(local) => {
                // Register after initialization so resource bookkeeping can use the installed
                // binding and its resolved storage type, rather than the optional source annotation.
                self.lower_local(local, stmt.span);
                self.record_copy_floor(local);
                // Only an installed resource-bearing binding is recorded; a failed initializer
                // need not have created one. This hook still relies on the lowerer's error list.
                self.record_resource_local(local.def_id);
            }
            HirStatementKind::Expr(expr) => self.visit_expr(expr),
            HirStatementKind::Return(Some(expr)) => {
                // Inline scan and reduction terms reuse `redde` to yield a term value.
                // `ReturnTarget` makes `FilumCapture` and `ReductionFold` mutually exclusive.
                match &self.scopes.return_target {
                    super::ReturnTarget::ThreadCapture(capture) => {
                        let capture = *capture;
                        let Some(value) = self.lower_expr_value(expr) else {
                            return;
                        };
                        self.assign(MirPlace::local(capture.term_result), value, capture.ty, stmt.span);
                        // The enclosing collective installs this continuation alongside the capture.
                        // Never substitute a function return if that construction context is missing.
                        match self
                            .scopes
                            .breakables
                            .last()
                            .and_then(|context| context.perge_target)
                        {
                            Some(exit_target) => {
                                self.emit_eligibility_exits_to(self.scopes.breakables.len(), stmt.span);
                                self.terminate_current(MirTerminatorKind::Goto(exit_target), stmt.span);
                            }
                            None => self
                                .errors
                                .push(MirError::unsupported(stmt.span, "filum redde outside its captured term body")),
                        }
                    }
                    super::ReturnTarget::ReductionFold(_) => {
                        let Some(value) = self.lower_expr_value(expr) else {
                            return;
                        };
                        self.fold_reduction_value(value, stmt.span);
                        if let Some(target) = self.scopes.breakables.last().and_then(|c| c.perge_target) {
                            self.emit_eligibility_exits_to(self.scopes.breakables.len(), stmt.span);
                            self.terminate_open_current(MirTerminatorKind::Goto(target), stmt.span);
                        }
                    }
                    super::ReturnTarget::Function => {
                        // The declared return boundary uses this expression's HIR identity to find
                        // shape obligations. Term-yield paths above are not calls to that boundary.
                        if let Some(value) = self.lower_return_expr(expr) {
                            self.emit_function_return_shape_check(expr.id.0, value.clone(), stmt.span);
                            self.emit_device_exits_to(0, stmt.span);
                            self.terminate_current(MirTerminatorKind::Return(Some(value)), stmt.span);
                        }
                    }
                }
            }
            HirStatementKind::Return(None) => {
                if self.scopes.return_target.filum_capture().is_some() {
                    self.errors
                        .push(MirError::unsupported(stmt.span, "filum reduction redde without a term value"));
                    return;
                }
                self.emit_device_exits_to(0, stmt.span);
                self.terminate_current(MirTerminatorKind::Return(None), stmt.span);
            }
            HirStatementKind::ReturnThread(_) => {
                let Some(idx) = self
                    .scopes
                    .breakables
                    .iter()
                    .rposition(|ctx| ctx.lane_exit.is_some())
                else {
                    self.errors
                        .push(MirError::unsupported(stmt.span, "return thread without an enclosing lane"));
                    return;
                };
                let context = &self.scopes.breakables[idx];
                let exit = context.lane_exit.expect("lane exit");
                let depth = context.resource_depth;
                self.emit_inner_resource_scope_releases(depth, stmt.span);
                self.emit_device_exits_to(idx + 1, stmt.span);
                self.emit_eligibility_exits_to(idx + 1, stmt.span);
                self.terminate_current(MirTerminatorKind::Goto(exit), stmt.span);
            }
            HirStatementKind::ReduceNext(value) => self.lower_reduce_next(value, stmt.span),
            HirStatementKind::ReduceStop => self.lower_reduce_stop(stmt.span),
            HirStatementKind::UnsupportedReduceStop => self
                .errors
                .push(MirError::unsupported(stmt.span, "carried_stop_source_shape_not_lowered")),
            HirStatementKind::Break(target) => self.lower_rumpe(target.as_ref(), stmt.span),
            HirStatementKind::Continue(target) => self.lower_perge(target.as_ref(), stmt.span),
            HirStatementKind::Pass => {}
            HirStatementKind::IncDec(inc_dec) => self.lower_inc_dec_stmt(stmt.id, stmt.span, inc_dec),
            HirStatementKind::Guard(custodi) => {
                // Each clause is a separate guarded statement, not an else-if arm. A terminating
                // clause can close the frontier, so later clauses must observe it before lowering.
                for clause in &custodi.clauses {
                    if !self.current_is_open() {
                        break;
                    }
                    self.lower_si_stmt(&clause.cond, &clause.body, None, None, clause.span);
                }
            }
        }
        // Captured/folded returns exit early above; ordinary sealed exits make this check a no-op.
        // `tacet` creates no work and must not introduce a delivery point on its own.
        if !matches!(stmt.kind, HirStatementKind::Pass | HirStatementKind::UnsupportedReduceStop) {
            self.deliver_after_statement(stmt.span);
        }
    }

    /// Lower an expression for effects, discarding the resulting operand.
    ///
    /// Assignment and conversion-assignment use destination-aware paths so target projections and
    /// writebacks are preserved. All other forms delegate to value lowering. The caller must supply
    /// an open frontier and typed HIR; failures remain in builder state, not a visitor return value.
    /// This hook adds no delivery check of its own: the enclosing `visit_stmt` supplies that boundary
    /// so a nested expression is not itself treated as another statement. Nested blocks still own
    /// their lexical resource scopes even when their final value is discarded by this visitor.
    fn visit_expr(&mut self, expr: &HirExpression) {
        match expr.kind {
            HirExpressionKind::Assign(_, _) => {
                self.lower_assignment_expr(expr);
            }
            HirExpressionKind::ConversionAssign { .. } => {
                self.lower_conversio_assign_expr(expr);
            }
            _ => {
                self.lower_expr_value(expr);
            }
        }
    }
}
