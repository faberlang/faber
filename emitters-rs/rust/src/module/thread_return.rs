//! Sequential `thread` lane return (`redde filum` / `return thread`) frame tracking.

use super::RustCodegen;
use radix_codegen_shared::for_guards::ForGuardView;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    HirBlock, HirCatch, HirExpression, HirExpressionKind, HirStatement, HirStatementKind,
};

/// Active sequential `thread` lane return frame on [`RustCodegen`].
///
/// The frame is prepared at lane-loop entry with `in_body: false` and matches
/// the lane's body block by address when the sequential loop-body emitter
/// enters it. While `in_body` is true, `return thread` emits `break '<label>;`
/// to exit only the current lane and resume at the next iteration.
///
/// `ordinary_loop_depth` tracks ordinary loops entered inside the lane body so
/// top-level `continue` (`perge`) lowers to `break '<label>;` instead of a bare
/// `continue;` that would cross the labeled lane block (E0695), while loops
/// nested inside the lane keep ordinary `continue;` / `break;` targeting.
///
/// `breakable_depth` tracks one-shot breakable wrapper loops (`fac`/blocks) so
/// `break` targeting those wrappers stays bare `break;`, while direct-depth
/// `break` (including synthetic `while`/`until` guard breaks) sets `break_flag`
/// and exits the lane block to break the enclosing loop after the label (E0695).
#[derive(Clone)]
pub(crate) struct ThreadReturnFrame {
    body_ptr: usize,
    in_body: bool,
    ordinary_loop_depth: u32,
    breakable_depth: u32,
    label: Option<String>,
    break_flag: Option<String>,
}

/// Active lane-body entry token returned by [`RustCodegen::enter_thread_return_body`].
pub(crate) struct ThreadReturnBodyGuard {
    active: bool,
    pub(crate) label: Option<String>,
    pub(crate) break_flag: Option<String>,
}

impl RustCodegen<'_> {
    fn next_thread_return_id(&self) -> u32 {
        let next = self.thread_return_counter.get();
        self.thread_return_counter.set(next.wrapping_add(1));
        next
    }

    pub(crate) fn replace_thread_return(
        &self,
        frame: Option<ThreadReturnFrame>,
    ) -> Option<ThreadReturnFrame> {
        self.thread_return.replace(frame)
    }

    /// Install a pending frame for a sequential `thread` lane body and return
    /// the displaced outer frame for restoration when the loop finishes emitting.
    pub(crate) fn prepare_thread_return_body(
        &self,
        view: ForGuardView<'_>,
        catch: Option<&HirCatch>,
    ) -> Option<ThreadReturnFrame> {
        let (label, break_flag) = if block_contains_return_thread(view.body, catch) {
            let id = self.next_thread_return_id();
            let needs_break_flag =
                catch.is_none() && (view.guard.is_some() || block_has_direct_break(view.body));
            (
                Some(format!("__lane_exit_{id}")),
                needs_break_flag.then(|| format!("__lane_break_{id}")),
            )
        } else {
            (None, None)
        };
        self.replace_thread_return(Some(ThreadReturnFrame {
            body_ptr: std::ptr::from_ref(view.body) as usize,
            in_body: false,
            ordinary_loop_depth: 0,
            breakable_depth: 0,
            label,
            break_flag,
        }))
    }

    pub(crate) fn is_thread_return_labeled_target(&self, block: &HirBlock) -> bool {
        let ptr = std::ptr::from_ref(block) as usize;
        self.thread_return
            .borrow()
            .as_ref()
            .is_some_and(|frame| !frame.in_body && frame.body_ptr == ptr && frame.label.is_some())
    }

    pub(crate) fn enter_thread_return_body(&self, block: &HirBlock) -> ThreadReturnBodyGuard {
        let ptr = std::ptr::from_ref(block) as usize;
        let mut guard = self.thread_return.borrow_mut();
        let Some(frame) = guard.as_mut() else {
            return ThreadReturnBodyGuard {
                active: false,
                label: None,
                break_flag: None,
            };
        };
        if !frame.in_body && frame.body_ptr == ptr {
            frame.in_body = true;
            frame.ordinary_loop_depth = 0;
            frame.breakable_depth = 0;
            ThreadReturnBodyGuard {
                active: true,
                label: frame.label.clone(),
                break_flag: frame.break_flag.clone(),
            }
        } else {
            if frame.in_body {
                frame.ordinary_loop_depth = frame.ordinary_loop_depth.saturating_add(1);
            }
            ThreadReturnBodyGuard {
                active: false,
                label: None,
                break_flag: None,
            }
        }
    }

    pub(crate) fn leave_thread_return_body(&self, entered: ThreadReturnBodyGuard) {
        let mut guard = self.thread_return.borrow_mut();
        let Some(frame) = guard.as_mut() else {
            return;
        };
        if entered.active {
            frame.in_body = false;
            frame.ordinary_loop_depth = 0;
            frame.breakable_depth = 0;
        } else if frame.in_body && frame.ordinary_loop_depth > 0 {
            frame.ordinary_loop_depth -= 1;
        }
    }

    pub(crate) fn enter_ordinary_loop_body(&self) -> bool {
        let mut guard = self.thread_return.borrow_mut();
        let Some(frame) = guard.as_mut() else {
            return false;
        };
        if frame.in_body {
            frame.ordinary_loop_depth = frame.ordinary_loop_depth.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub(crate) fn leave_ordinary_loop_body(&self, entered: bool) {
        if entered
            && let Some(frame) = self.thread_return.borrow_mut().as_mut()
            && frame.ordinary_loop_depth > 0
        {
            frame.ordinary_loop_depth -= 1;
        }
    }

    pub(crate) fn enter_breakable_scope(&self) -> bool {
        let mut guard = self.thread_return.borrow_mut();
        let Some(frame) = guard.as_mut() else {
            return false;
        };
        if frame.in_body {
            frame.breakable_depth = frame.breakable_depth.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub(crate) fn leave_breakable_scope(&self, entered: bool) {
        if entered
            && let Some(frame) = self.thread_return.borrow_mut().as_mut()
            && frame.breakable_depth > 0
        {
            frame.breakable_depth -= 1;
        }
    }

    pub(crate) fn active_thread_return_label(&self) -> Option<String> {
        self.thread_return
            .borrow()
            .as_ref()
            .filter(|frame| frame.in_body)
            .and_then(|frame| frame.label.clone())
    }

    /// Return the active lane-exit label only when directly inside the lane body
    /// (not inside a nested ordinary loop), so top-level `continue` exits the
    /// labeled block without triggering E0695.
    pub(crate) fn direct_thread_return_label(&self) -> Option<String> {
        self.thread_return
            .borrow()
            .as_ref()
            .filter(|frame| frame.in_body && frame.ordinary_loop_depth == 0)
            .and_then(|frame| frame.label.clone())
    }

    /// Return `(exit_label, break_flag)` when a bare `break` sits directly
    /// inside the labeled lane block (outside nested loops and breakable
    /// one-shot `fac`/block wrappers).
    pub(crate) fn direct_thread_return_break(&self) -> Option<(String, String)> {
        self.thread_return
            .borrow()
            .as_ref()
            .filter(|frame| {
                frame.in_body && frame.ordinary_loop_depth == 0 && frame.breakable_depth == 0
            })
            .and_then(|frame| Some((frame.label.clone()?, frame.break_flag.clone()?)))
    }
}

/// Check whether `block` (or its attached `cape` handler) contains a bare
/// `return thread` belonging to this lane, matching the nested-body boundaries
/// enforced by semantic placement checks.
fn block_contains_return_thread(block: &HirBlock, catch: Option<&HirCatch>) -> bool {
    struct Scanner {
        found: bool,
    }

    impl HirVisitor for Scanner {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.found {
                return;
            }
            if matches!(stmt.kind, HirStatementKind::ReturnThread(None)) {
                self.found = true;
                return;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            match &expr.kind {
                HirExpressionKind::For {
                    filum: Some(_),
                    iter,
                    ..
                } => {
                    // The iterator runs in the enclosing lane before the inner lane starts.
                    self.visit_expr(iter);
                }
                HirExpressionKind::ForLockstep {
                    thread: Some(_),
                    sources,
                    ..
                } => {
                    for source in sources {
                        self.visit_expr(source);
                    }
                }
                HirExpressionKind::Closure(params, _, _, _) => {
                    for param in params {
                        if let Some(default) = &param.default {
                            self.visit_expr(default);
                        }
                    }
                }
                HirExpressionKind::Reduction {
                    source,
                    lockstep,
                    group,
                    identity,
                    ..
                } => {
                    self.visit_expr(source);
                    for extra in lockstep {
                        self.visit_expr(&extra.source);
                    }
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                    if let Some(identity) = identity {
                        self.visit_expr(identity);
                    }
                }
                HirExpressionKind::Scan { source, group, .. } => {
                    self.visit_expr(source);
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                }
                HirExpressionKind::CarriedReduce { init, .. } => {
                    self.visit_expr(init);
                }
                HirExpressionKind::Sort { source, .. } => {
                    self.visit_expr(source);
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut scanner = Scanner { found: false };
    scanner.visit_block(block);
    if !scanner.found
        && let Some(catch) = catch
    {
        scanner.visit_block(&catch.body);
    }
    scanner.found
}

/// Check whether `block` contains an unlabeled `break` at direct lane depth
/// (outside nested loops, breakable one-shot wrapper blocks, closures, and
/// nested reduction/scan/sort bodies).
fn block_has_direct_break(block: &HirBlock) -> bool {
    struct Scanner {
        found: bool,
    }

    impl HirVisitor for Scanner {
        fn visit_block(&mut self, block: &HirBlock) {
            if self.found || radix_codegen_shared::breakable::is_breakable(block) {
                return;
            }
            radix_hir::visit::walk_block(self, block);
        }

        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.found {
                return;
            }
            if matches!(stmt.kind, HirStatementKind::Break(None)) {
                self.found = true;
                return;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            match &expr.kind {
                HirExpressionKind::For { iter, .. } => self.visit_expr(iter),
                HirExpressionKind::ForLockstep { sources, .. } => {
                    for source in sources {
                        self.visit_expr(source);
                    }
                }
                HirExpressionKind::ForRange { ranges, .. } => {
                    for range in ranges {
                        self.visit_expr(range);
                    }
                }
                HirExpressionKind::Closure(params, _, _, _) => {
                    for param in params {
                        if let Some(default) = &param.default {
                            self.visit_expr(default);
                        }
                    }
                }
                HirExpressionKind::Reduction {
                    source,
                    lockstep,
                    group,
                    identity,
                    ..
                } => {
                    self.visit_expr(source);
                    for extra in lockstep {
                        self.visit_expr(&extra.source);
                    }
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                    if let Some(identity) = identity {
                        self.visit_expr(identity);
                    }
                }
                HirExpressionKind::Scan { source, group, .. } => {
                    self.visit_expr(source);
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                }
                HirExpressionKind::CarriedReduce { init, .. } => {
                    self.visit_expr(init);
                }
                HirExpressionKind::Sort { source, .. } => {
                    self.visit_expr(source);
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut scanner = Scanner { found: false };
    scanner.visit_block(block);
    scanner.found
}
