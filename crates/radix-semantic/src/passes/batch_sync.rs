//! Warn when a batch block reads a tensor that an earlier launch wrote.
//!
//! `do batch` / `do all` defers recoverable kernel errors to the block exit, so a host read of
//! device-written storage inside the block forces a synchronization before that exit. This pass
//! scans host functions, methods, and the entry in statement order: a kernel call records its
//! `mut` / `own` tensor arguments, a later non-argument use of that binding warns once per
//! (binding, batch), and a whole-binding assignment clears it. Shape-only tensor queries are not
//! reads. Nested `do device` blocks keep their own legality errors, and closure bodies are not
//! executed where they are written, so neither is scanned here.
//!
//! The pass is advisory: it adds [`WarningKind::BatchHostSync`] findings to the kernel-legality
//! sink and does not rewrite HIR, lower a synchronization, or decide target support. Kernel
//! recognition is shared with `device_region`; the scanned module's resolver, types, interner and
//! kernel facts must describe the same typed HIR.

use super::device_region::{
    SHAPE_METHODS, is_kernel_callee, is_tensor, kernel_callee_name, namespace_kernel_name,
};
use super::kernel_legality::{Env, Sink};
use crate::WarningKind;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirItemKind,
    HirModule, HirStatement,
};
use radix_lexer::{Span, Symbol};

/// Diagnostic issue for a host read inside a batch block after a launch wrote the tensor.
pub const ISSUE_BATCH_HOST_SYNC: &str = "batch_host_sync";

/// Scan host callables for a batch-block read of a tensor an earlier launch wrote.
pub(super) fn check_batch_sync(env: &Env<'_>, sink: &mut Sink, hir: &HirModule) {
    let mut scanner = BatchScanner {
        env,
        sink,
        batches: Vec::new(),
        names: FxHashMap::default(),
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if !function.is_kernel => {
                scanner.visit_function(function);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if !method.func.is_kernel {
                        scanner.visit_function(&method.func);
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        scanner.visit_block(entry);
    }
}

/// One enclosing batch block: the writes still visible and the bindings already reported.
#[derive(Default)]
struct BatchState {
    /// Binding written by an earlier launch in this block, and the kernel that wrote it.
    written: FxHashMap<DefId, String>,
    /// Bindings already warned about in this block, so a second read stays quiet.
    warned: FxHashSet<DefId>,
}

/// Ordered scanner for batch blocks. Ordinary blocks continue with the current batch state;
/// a nested batch starts its own state, and a device region or closure body is skipped.
struct BatchScanner<'a, 'e> {
    env: &'a Env<'e>,
    sink: &'a mut Sink,
    batches: Vec<BatchState>,
    /// Definition spellings seen in the scanned callables, used for the diagnostic's tensor arg.
    names: FxHashMap<DefId, Symbol>,
}

impl BatchScanner<'_, '_> {
    /// Whether `kind` marks a one-shot or trailing-condition batch block.
    fn is_batch_block(block: &HirBlock) -> bool {
        block.breakable.is_some_and(|kind| {
            matches!(
                kind,
                radix_hir::HirBreakableKind::FacOmnia
                    | radix_hir::HirBreakableKind::FacOmniaLoop
                    | radix_hir::HirBreakableKind::FacBatch
                    | radix_hir::HirBreakableKind::FacBatchLoop
            )
        })
    }

    /// Scan a block, entering a fresh batch state when it carries a batch marker.
    fn scan_marked_block(&mut self, block: &HirBlock) {
        if Self::is_batch_block(block) {
            self.scan_batch(block);
        } else if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_device_region)
        {
            // Legality already reports device reads in the region; WARN038 stays out.
        } else {
            self.scan_block(block);
        }
    }

    /// Push one batch scope, scan its statements and tail, then pop it.
    fn scan_batch(&mut self, block: &HirBlock) {
        self.batches.push(BatchState::default());
        self.scan_block(block);
        self.batches.pop();
    }

    /// Push one batch scope over an already extracted loop body.
    fn scan_batch_statements(&mut self, statements: &[HirStatement]) {
        self.batches.push(BatchState::default());
        for statement in statements {
            self.visit_stmt(statement);
        }
        self.batches.pop();
    }

    /// Visit statements in source order, then an optional tail.
    fn scan_block(&mut self, block: &HirBlock) {
        for statement in &block.statements {
            self.visit_stmt(statement);
        }
        if let Some(tail) = &block.expr {
            self.visit_expr(tail);
        }
    }

    /// Whether `def_id` was written by an earlier launch in the current batch.
    fn is_written(&self, def_id: DefId) -> bool {
        self.batches
            .last()
            .is_some_and(|state| state.written.contains_key(&def_id))
    }

    /// Record a marked tensor argument as a write by `kernel`.
    fn record_write(&mut self, target: &HirExpression, kernel: &str) {
        let Some(def_id) = root_path(target) else {
            return;
        };
        if let Some(state) = self.batches.last_mut() {
            state.written.insert(def_id, kernel.to_owned());
        }
    }

    /// A whole-binding store replaces the value, so the earlier launch no longer wrote it.
    fn clear_write(&mut self, target: &HirExpression) {
        let HirExpressionKind::Path(def_id) = &target.kind else {
            return;
        };
        if let Some(state) = self.batches.last_mut() {
            state.written.remove(def_id);
        }
    }

    /// Report the first non-argument read of a binding written earlier in this batch.
    fn read(&mut self, def_id: DefId, span: Span) {
        let kernel = {
            let Some(state) = self.batches.last_mut() else {
                return;
            };
            if !state.written.contains_key(&def_id) || !state.warned.insert(def_id) {
                return;
            }
            state.written.get(&def_id).cloned().unwrap_or_default()
        };
        let tensor = self
            .names
            .get(&def_id)
            .map(|name| self.env.interner.resolve(*name).to_owned())
            .or_else(|| {
                self.env
                    .resolver
                    .get_symbol(def_id)
                    .map(|symbol| self.env.interner.resolve(symbol.name).to_owned())
            })
            .unwrap_or_else(|| "tensor".to_owned());
        self.sink.warn(
            WarningKind::BatchHostSync,
            ISSUE_BATCH_HOST_SYNC,
            span,
            &[("tensor", tensor.as_str()), ("kernel", kernel.as_str())],
        );
    }

    /// A kernel call writes its `mut` / `own` tensor arguments and may pass others through.
    fn scan_kernel_call(&mut self, kernel: &str, args: &[HirCallArg]) {
        for arg in args {
            if matches!(arg.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)) {
                if arg.expr.ty.is_some_and(|ty| is_tensor(ty, self.env.types)) {
                    self.record_write(&arg.expr, kernel);
                }
                continue;
            }
            // Passing the tensor handle itself is not a host read; an expression built around it
            // still is, so only the bare path is exempt.
            if matches!(&arg.expr.kind, HirExpressionKind::Path(def_id) if self.is_written(*def_id))
            {
                continue;
            }
            self.visit_expr(&arg.expr);
        }
    }

    /// A kernel result is a handle, not a host read of the receiver.
    fn scan_shape_query(&mut self, receiver: &HirExpression) {
        if !matches!(receiver.kind, HirExpressionKind::Path(_)) {
            self.visit_expr(receiver);
        }
    }
}

impl HirVisitor for BatchScanner<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.read(*def_id, expr.span),
            HirExpressionKind::Assign(target, value) => {
                self.clear_write(target);
                match &target.kind {
                    HirExpressionKind::Path(_) => {}
                    HirExpressionKind::Index(base, index) => {
                        self.visit_expr(base);
                        self.visit_expr(index);
                    }
                    _ => self.visit_expr(target),
                }
                self.visit_expr(value);
            }
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                ..
            } => {
                self.clear_write(target);
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                match &target.kind {
                    HirExpressionKind::Path(_) => {}
                    HirExpressionKind::Index(base, index) => {
                        self.visit_expr(base);
                        self.visit_expr(index);
                    }
                    _ => self.visit_expr(target),
                }
                self.visit_expr(value);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                if is_kernel_callee(self.env, callee) {
                    if let Some(kernel) = kernel_callee_name(self.env, callee) {
                        self.scan_kernel_call(&kernel, args);
                    }
                } else {
                    self.visit_expr(callee);
                    for arg in args {
                        self.visit_expr(&arg.expr);
                    }
                }
            }
            HirExpressionKind::MethodCall(receiver, member, _, args, _) => {
                if let Some(kernel) = namespace_kernel_name(self.env, receiver, *member) {
                    self.scan_kernel_call(&kernel, args);
                } else {
                    if SHAPE_METHODS.contains(&self.env.interner.resolve(*member)) {
                        self.scan_shape_query(receiver);
                    } else {
                        self.visit_expr(receiver);
                    }
                    for arg in args {
                        self.visit_expr(&arg.expr);
                    }
                }
            }
            HirExpressionKind::Block(block) => self.scan_marked_block(block),
            HirExpressionKind::Loop(block) => {
                if Self::is_batch_block(block) {
                    if let Some((body, _, _)) = block.fac_dum_parts() {
                        self.scan_batch_statements(body);
                    } else {
                        self.scan_batch(block);
                    }
                } else if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_device_region)
                {
                    // Device region reads keep their existing legality diagnostic.
                } else {
                    self.scan_block(block);
                }
            }
            // The handler runs after the guarded block exits, outside its batch scope.
            HirExpressionKind::Handled { body, .. } => self.scan_marked_block(body),
            // A closure body is not part of the host statement order that executes here.
            HirExpressionKind::Clausura(..) => {}
            _ => walk_expr(self, expr),
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        walk_stmt(self, stmt);
    }

    fn visit_block(&mut self, block: &HirBlock) {
        self.scan_block(block);
    }

    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.insert(def_id, name);
    }
}

/// Root binding of an assignment target, field access, or index chain.
fn root_path(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
            root_path(object)
        }
        _ => None,
    }
}
