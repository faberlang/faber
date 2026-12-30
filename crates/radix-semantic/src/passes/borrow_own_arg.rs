//! Ownership-transfer diagnostics for call arguments inside the HIR borrow checker.
//!
//! `borrow.rs` owns traversal, type/access classification, ordinary borrow conflicts, and the main
//! per-definition state. This child module adds restrictions on `own` sources, deferred errors for
//! giving away unmarked locals, branch snapshots, repeated-loop-move checks, and capture checks for
//! directly named closure locals. It neither builds the region CFG nor decides region liveness.
//!
//! Callers supply resolved, typed HIR with the parent's matching type arena and seed constants,
//! unmarked parameters, and iteration bindings before checking their uses. `reset` clears
//! body-local facts but preserves the module constant index. An exclusive source goes through the
//! parent's move checker; an unmarked path records the argument span so a later use can blame the
//! transfer and suggest `copy`. Reassigning a whole path
//! revives it; assigning a projection does not. Branch callers restore a common snapshot before
//! each sibling and join only continuing paths. These snapshots are not a copy of all
//! borrow-checker state. A join retains a binding's death if any supplied continuing path retains
//! it; it does not require every path to consume the binding.
//!
//! The parent's call checker chooses acquisition policy before entering this module, including
//! giving a copy destination precedence over an argument's explicit marker. These helpers do not
//! validate parameter types, argument arity, or the consistency of argument and destination modes.
//! They can update transfer facts even when an earlier check has already diagnosed the call.
//!
//! All effects are in-memory updates to `BorrowChecker` and its accumulated semantic diagnostics.
//! Rejected sources are still traversed for ordinary use errors. The loop and divergence helpers
//! are syntactic approximations, not the CFG-based inference in `borrow_region.rs`; closure checks
//! cover recorded direct calls, not arbitrary interprocedural capture propagation. No files or
//! tools are used.

use super::BorrowChecker;
use crate::{SUGGESTION_COPY, SemanticError, SemanticErrorKind};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirStatementKind,
};

use radix_diagnostics::DiagnosticId;

/// Issue for a rooted projection passed as `own` instead of a whole binding.
pub(super) const ISSUE_OWN_ARG_NOT_LOCAL_BINDING: DiagnosticId =
    DiagnosticId::OwnArgumentNotLocalBinding;
/// Issue for giving away a parameter whose unmarked mode does not grant ownership.
pub(super) const ISSUE_OWN_ARG_UNMARKED_PARAMETER: DiagnosticId =
    DiagnosticId::OwnArgumentUnmarkedParameter;
/// Issue for consuming a module constant through a call argument.
pub(super) const ISSUE_OWN_ARG_MODULE_CONSTANT: DiagnosticId =
    DiagnosticId::OwnArgumentModuleConstant;
/// Issue for consuming an iteration binding rather than an independently owned local.
pub(super) const ISSUE_OWN_ARG_LOOP_BINDER: DiagnosticId = DiagnosticId::OwnArgumentLoopBinder;
/// Deferred unmarked-transfer error, reported at the argument rather than the later use.
const ISSUE_USE_AFTER_OWN: DiagnosticId = DiagnosticId::UseAfterOwn;
/// Repeated consumption of an outer binding left dead at the end of a loop body.
const ISSUE_MOVED_IN_LOOP: DiagnosticId = DiagnosticId::MovedInLoop;
/// Direct closure call whose recorded captures include a dead binding.
const ISSUE_MOVED_NAME_CAPTURED: DiagnosticId = DiagnosticId::MovedNameCapturedByClosure;

/// Additional definition-keyed facts for `own` arguments in one borrow-checker run.
///
/// All keys belong to the input HIR's definition namespace, shared with `BorrowChecker::states`.
/// Entries are not removed merely because a lexical block ends; distinct HIR definition IDs
/// keep a body-local binding from being mistaken for a later binding with the same spelling.
/// Empty maps mean no restriction, pending transfer, move site, or recorded capture respectively;
/// they do not certify that the parent's ordinary borrow/move state permits an operation.
#[derive(Default)]
pub(super) struct OwnArgState {
    /// Module-level constants, indexed before body traversal and retained across body resets.
    module_consts: FxHashSet<DefId>,
    /// Bindings that may not be passed as `own`, with the diagnostic ID naming why.
    unpassable: FxHashMap<DefId, DiagnosticId>,
    /// Unmarked locals given away by `own`; a later use rejects the call. Repeated transfers
    /// replace the stored span after checking the previous pending transfer as a use.
    pending: FxHashMap<DefId, radix_lexer::Span>,
    /// Most recently recorded `own` argument span, retained for repeated-loop diagnostics.
    move_spans: FxHashMap<DefId, radix_lexer::Span>,
    /// Outer names a closure local captured when it was created.
    closure_captures: FxHashMap<DefId, Vec<DefId>>,
}

impl OwnArgState {
    /// Clear body-local facts while retaining constants indexed across the whole module.
    ///
    /// The parent must also reset its own per-function state; this is not a complete checker reset.
    pub(super) fn reset(&mut self) {
        self.unpassable.clear();
        self.pending.clear();
        self.move_spans.clear();
        self.closure_captures.clear();
    }

    /// Index a constant before body checking; the restriction survives `reset`.
    pub(super) fn note_module_const(&mut self, def_id: DefId) {
        self.module_consts.insert(def_id);
    }

    /// Forbid giving away this parameter until the next body reset.
    pub(super) fn note_unmarked_param(&mut self, def_id: DefId) {
        self.unpassable
            .insert(def_id, ISSUE_OWN_ARG_UNMARKED_PARAMETER);
    }

    /// Forbid giving away this iteration binding until the next body reset.
    pub(super) fn note_loop_binder(&mut self, def_id: DefId) {
        self.unpassable.insert(def_id, ISSUE_OWN_ARG_LOOP_BINDER);
    }
}

/// Partial flow snapshot used to keep sibling branches independent.
///
/// Only moved flags and their blame spans, and deferred unmarked transfers, participate.
/// Borrow counts, captures, and the set of known definitions remain in the parent checker.
#[derive(Clone, Default)]
pub(super) struct FlowMarks {
    /// Definitions whose parent state currently carries the moved flag.
    moved: FxHashSet<DefId>,
    /// Blame spans for explicit moves, used if another iteration uses the binding.
    move_spans: FxHashMap<DefId, radix_lexer::Span>,
    /// Unmarked transfers still awaiting a later use, keyed to the transfer span.
    pending: FxHashMap<DefId, radix_lexer::Span>,
}

impl FlowMarks {
    /// Union the dead names from distinct paths to the same destination.
    pub(super) fn merge(&mut self, other: Self) {
        self.moved.extend(other.moved);
        self.move_spans.extend(other.move_spans);
        self.pending.extend(other.pending);
    }
}

/// Loop-entry snapshot distinguishing outer bindings from locals created in the body.
///
/// Existing dead bindings are excluded from new repeated-move reports; ordinary use checking owns
/// errors for those bindings.
pub(super) struct LoopEntry {
    /// Definitions present in the parent's state map before entering the body.
    known: FxHashSet<DefId>,
    /// Bindings already moved at loop entry.
    moved: FxHashSet<DefId>,
    /// Bindings already awaiting a deferred unmarked-transfer diagnostic at entry.
    pending: FxHashSet<DefId>,
}

impl BorrowChecker<'_> {
    /// Check a source whose caller has already selected `own` argument handling.
    ///
    /// Rooted projections, recorded module constants, unmarked parameters, and iteration bindings
    /// append mode-mismatch diagnostics and still undergo expression checking. Exclusive paths
    /// delegate to the parent's move checks; other paths become pending transfers. Non-path values
    /// are checked normally without inventing a binding to kill. The marker itself is not
    /// revalidated here.
    pub(super) fn own_argument(&mut self, arg: &HirCallArg) {
        // Widening wrappers inserted for exact rational/inf slots must not hide the authored
        // binding or projection from `own` transfer checking.
        let mut expr = &arg.expr;
        while let HirExpressionKind::Widen { operand, .. } = &expr.kind {
            expr = operand;
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                let issue = if self.own.module_consts.contains(def_id) {
                    Some(ISSUE_OWN_ARG_MODULE_CONSTANT)
                } else {
                    self.own.unpassable.get(def_id).copied()
                };
                if let Some(issue) = issue {
                    // Report the source-category restriction first, but retain ordinary use
                    // checking so a rejected transfer does not hide an earlier dead-name error.
                    self.error(SemanticErrorKind::ModeMismatch, issue, expr.span);
                    self.check_expr(expr);
                    return;
                }
                if self.arg_is_exclusive(expr) {
                    self.own.move_spans.insert(*def_id, expr.span);
                    self.move_from_expr(expr);
                } else {
                    // The transfer is tentative for a nonexclusive source: only a later access
                    // disproves that this was its final use. Check before inserting so a second
                    // transfer diagnoses the earlier one rather than erasing its blame site.
                    self.check_expr(expr);
                    if self.live_borrow_blocks_move(*def_id) {
                        self.error(
                            SemanticErrorKind::CannotMoveOut,
                            super::ISSUE_CANNOT_MOVE_WHILE_BORROWED,
                            expr.span,
                        );
                    } else {
                        self.own.pending.insert(*def_id, expr.span);
                        self.own.move_spans.insert(*def_id, expr.span);
                    }
                }
            }
            HirExpressionKind::Field(..)
            | HirExpressionKind::Index(..)
            | HirExpressionKind::Deref(..)
            | HirExpressionKind::NonNull(..)
                if Self::root_def_id(expr).is_some() =>
            {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_OWN_ARG_NOT_LOCAL_BINDING,
                    expr.span,
                );
                self.check_expr(expr);
            }
            _ => self.check_expr(expr),
        }
    }

    /// Dispatch expression checking according to the argument's explicit marker.
    ///
    /// Only `Some(Own)` selects transfer handling; absent, `ref`, `mut`, and `copy` markers leave
    /// their mode-specific policy to the surrounding caller and ordinary expression checks.
    pub(super) fn check_arg_expr(&mut self, arg: &HirCallArg) {
        if is_own_marked(arg) {
            self.own_argument(arg);
        } else {
            self.check_expr(&arg.expr);
        }
    }

    /// Diagnose a use of an unmarked binding previously given away, at its argument span.
    ///
    /// Removes the pending entry so repeated uses do not repeat this diagnostic. Missing entries
    /// are a no-op; exclusive use-after-move errors are handled by the parent's state checks.
    pub(super) fn note_live_own_arg(&mut self, def_id: DefId) {
        if let Some(span) = self.own.pending.remove(&def_id) {
            self.errors.push(
                SemanticError::from_id(ISSUE_USE_AFTER_OWN, SemanticErrorKind::UseAfterMove, span)
                    .with_arg("suggestion", SUGGESTION_COPY),
            );
        }
    }

    /// Clear transfer death before the caller checks a whole-binding assignment.
    ///
    /// Only a bare path is revived, and no parent state is allocated if it is absent. Projections
    /// cannot restore the whole value. This does not itself check assignment legality or its RHS.
    pub(super) fn revive_on_assign(&mut self, target: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &target.kind {
            self.own.pending.remove(def_id);
            self.own.move_spans.remove(def_id);
            self.body.ledger.revive(*def_id);
        }
    }

    /// Snapshot moved flags and pending transfers before a branch or loop check.
    pub(super) fn flow_marks(&self) -> FlowMarks {
        let moved = self.body.ledger.snapshot_moved();
        let move_spans = moved
            .iter()
            .filter_map(|id| self.own.move_spans.get(id).map(|span| (*id, *span)))
            .collect();
        FlowMarks {
            moved,
            move_spans,
            pending: self.own.pending.clone(),
        }
    }

    /// Restore ownership marks on the currently known definitions.
    ///
    /// Definitions absent from `marks.moved` become unmoved; this neither restores lexical scopes
    /// nor rolls back diagnostics or the capture map. Borrow counts are
    /// unchanged: the caller's scoped borrow ledger, not these marks, owns borrow release.
    pub(super) fn restore_marks(&mut self, marks: &FlowMarks) {
        self.body.ledger.restore_moved(&marks.moved);
        self.own.move_spans.clone_from(&marks.move_spans);
        self.own.pending.clone_from(&marks.pending);
    }

    /// Merge may-be-dead facts from branches the caller considers able to continue.
    ///
    /// The caller must exclude diverging branches. The current branch visitors retain the incoming
    /// snapshot when no branch continues; this helper does not make that choice itself. An empty
    /// input clears both fact classes; when several pending entries name one binding, the last
    /// supplied branch supplies its blame span.
    pub(super) fn join_marks(&mut self, branches: Vec<FlowMarks>) {
        let mut joined = FlowMarks::default();
        for branch in branches {
            joined.merge(branch);
        }
        self.restore_marks(&joined);
    }

    /// Snapshot known and already-dead bindings immediately before traversing a loop body.
    pub(super) fn loop_entry(&self) -> LoopEntry {
        LoopEntry {
            known: self.body.ledger.known_defs(),
            moved: self.flow_marks().moved,
            pending: self.own.pending.keys().copied().collect(),
        }
    }

    /// Report newly dead outer bindings after one syntactic traversal of a loop body.
    ///
    /// `entry` must describe this body's entry state. A possible return or outer-loop break
    /// anywhere in the body suppresses the entire repeated-move check; this is not an all-path exit
    /// proof. Newly moved exclusive bindings need a recorded argument span to be reported here.
    /// Unmarked pending transfers use their own spans. Reports are sorted by source start for
    /// stable output.
    pub(super) fn finish_loop(&mut self, entry: &LoopEntry, body: &HirBlock) {
        if block_may_leave(body) {
            return;
        }
        let mut repeated: Vec<(DefId, radix_lexer::Span)> = Vec::new();
        // Only entry-known roots can be consumed again on the next iteration. A binding declared
        // in the body denotes a fresh per-iteration value even though this traversal sees one ID.
        for def_id in self.body.ledger.snapshot_moved() {
            if !entry.moved.contains(&def_id)
                && entry.known.contains(&def_id)
                && let Some(span) = self.own.move_spans.get(&def_id)
            {
                repeated.push((def_id, *span));
            }
        }
        for (def_id, span) in &self.own.pending {
            if !entry.pending.contains(def_id) && entry.known.contains(def_id) {
                repeated.push((*def_id, *span));
            }
        }
        repeated.sort_by_key(|(_, span)| span.start);
        for (_, span) in repeated {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_MOVED_IN_LOOP, span);
        }
    }

    /// Record path references in a directly bound closure's body that were known at creation.
    ///
    /// `known` is the parent's definition set at the binding site; the closure's own ID is
    /// excluded. The syntactic collector includes nested expressions and may retain duplicate
    /// references. An empty capture set leaves the map unchanged rather than inserting an empty
    /// record.
    pub(super) fn note_closure_captures(
        &mut self,
        closure: DefId,
        body: &HirExpression,
        known: &FxHashSet<DefId>,
    ) {
        let mut finder = PathCollector::default();
        finder.visit_expr(body);
        let captured: Vec<DefId> = finder
            .paths
            .into_iter()
            .filter(|def_id| known.contains(def_id) && *def_id != closure)
            .collect();
        if !captured.is_empty() {
            self.own.closure_captures.insert(closure, captured);
        }
    }

    /// Reject a direct call if any recorded capture is moved or awaiting a transfer error.
    ///
    /// `span` is the call site to blame. The parent invokes this after checking call arguments, so
    /// an argument that consumes a capture can make it dead for this check. Non-path callees and
    /// unrecorded closures are ignored; this is not alias analysis for closure values. One
    /// diagnostic covers all dead captures without consuming pending errors or reviving captures.
    pub(super) fn check_closure_call(&mut self, callee: &HirExpression, span: radix_lexer::Span) {
        let HirExpressionKind::Path(closure) = &callee.kind else {
            return;
        };
        let Some(captured) = self.own.closure_captures.get(closure) else {
            return;
        };
        let dead = captured.iter().any(|def_id| {
            self.own.pending.contains_key(def_id) || self.body.ledger.is_moved(*def_id)
        });
        if dead {
            self.error(
                SemanticErrorKind::UseAfterMove,
                ISSUE_MOVED_NAME_CAPTURED,
                span,
            );
        }
    }
}

/// The loop body contains a statement that can leave the loop or the function.
///
/// A `rumpe` inside a nested loop only leaves that inner loop, and a `redde` inside a closure
/// returns from the closure, so neither stops the outer body from repeating. Any qualifying exit
/// is enough: this visitor does not prove reachability or that every path leaves. Only loop depth
/// is tracked; a breakable non-loop block does not establish a separate break target here.
pub(crate) fn block_may_leave(block: &HirBlock) -> bool {
    let mut finder = LeaveFinder {
        found: false,
        loop_depth: 0,
        inner_loops: Vec::new(),
    };
    finder.visit_block(block);
    finder.found
}

/// Syntactic exit search that stops at closure boundaries and tracks nested loop depth.
struct LeaveFinder {
    /// Sticky result: later statements cannot undo an observed possible exit.
    found: bool,
    /// Zero denotes the loop body being checked, not the absence of an enclosing loop.
    loop_depth: u32,
    /// Owning expression IDs of loops opened inside the visited subtree.
    inner_loops: Vec<radix_hir::HirId>,
}

impl HirVisitor for LeaveFinder {
    /// Treat a return at any loop depth as an exit, count unlabeled breaks only
    /// at depth zero, and count targeted jumps whose owner lies outside `inner_loops`.
    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        let leaves = match &stmt.kind {
            HirStatementKind::Return(_) => true,
            HirStatementKind::Break(None) => self.loop_depth == 0,
            HirStatementKind::Break(Some(target)) | HirStatementKind::Continue(Some(target)) => {
                match target.target_id {
                    Some(id) => {
                        let owner = crate::passes::normal_exit::control_target_owner(id);
                        !self.inner_loops.contains(&owner)
                    }
                    None => self.loop_depth == 0,
                }
            }
            _ => false,
        };
        if leaves {
            self.found = true;
            return;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    /// Exclude closure returns and keep nested-loop breaks from suppressing an outer-loop error.
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Closure(..) => {}
            HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::ForRange { .. } => {
                self.loop_depth += 1;
                self.inner_loops.push(expr.id);
                walk_expr(self, expr);
                self.inner_loops.pop();
                self.loop_depth -= 1;
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Collect all path IDs for later filtering against the closure creation environment.
#[derive(Default)]
struct PathCollector {
    /// Syntactic references in walker order, with repeated uses deliberately retained.
    paths: Vec<DefId>,
}

impl HirVisitor for PathCollector {
    /// Keep nested closure references too; filtering against known outer IDs happens afterward.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind {
            self.paths.push(*def_id);
        }
        walk_expr(self, expr);
    }
}

/// Whether this call argument carries the `own` marker.
pub(super) fn is_own_marked(arg: &HirCallArg) -> bool {
    arg.marker == Some(HirArgMarker::Own)
}
