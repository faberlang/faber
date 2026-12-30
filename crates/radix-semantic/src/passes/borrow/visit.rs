//! Expression traversal and `HirVisitor` implementation for the borrow checker.
//!
//! [`BorrowChecker::visit_expr`] routes each access-sensitive HIR expression
//! kind to a dedicated handler; all other expression shapes delegate to
//! [`radix_hir::visit::walk_expr`]. Separating routing from handler bodies keeps
//! branch-join, loop, assignment, closure, and mutating-receiver rules readable
//! and preserves exact traversal order.

use super::state::{BindingFlags, BorrowKind, BorrowLedger, Rebind};
use super::views::{captured_views, closure_captures_tensor_view};
use super::{
    BorrowChecker, ISSUE_ASSIGN_TO_DE_PARAMETER, ISSUE_BOUNDED_BUFFER_CAPTURE,
    ISSUE_TENSOR_VIEW_ESCAPE, ISSUE_TENSOR_VIEW_READ_ONLY,
};
use crate::passes::normal_exit::Exits;
use crate::{SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirCatch, HirExpression, HirExpressionKind, HirForMode,
    HirMatchArm, HirParam, HirParamMode,
};
use radix_lexer::{Span, Symbol};

/// Record where pattern-bound storage lives, without treating the pattern as a use.
struct PatternBindings<'a>(&'a mut BorrowLedger);

impl HirVisitor for PatternBindings<'_> {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.0.ensure_state(def_id);
    }
}

// Special traversal is required where generic child walks would treat a write
// as a read, lose an acquisition, or visit sibling branches with stale dead names.
impl HirVisitor for BorrowChecker<'_> {
    /// Route nested blocks through their borrow-release boundary.
    fn visit_block(&mut self, block: &HirBlock) {
        self.check_block(block);
    }

    /// Visit a handler while its caught value owns a handler-local slot.
    fn visit_cape(&mut self, cape: &HirCatch) {
        self.push_scope();
        self.body.ledger.ensure_state(cape.binding_def_id);
        self.check_block(&cape.body);
        self.pop_scope();
    }

    /// Apply access events in the pass's HIR traversal order. Explicit cases
    /// own their recursive visits; all other shapes use the shared HIR walker.
    fn visit_expr(&mut self, expr: &HirExpression) {
        let returns = self.body.control.take_return();
        if returns {
            self.check_bounded_return(expr);
        }
        match &expr.kind {
            HirExpressionKind::Block(block) if returns => self.check_return_block(block),
            HirExpressionKind::Path(def_id) => self.read_use(*def_id, expr.span),
            HirExpressionKind::Index(source, index)
                if self.is_unbounded_byte_view_result(source) =>
            {
                self.push_scope();
                self.borrow_arg_storage(source, BorrowKind::Shared);
                self.visit_expr(index);
                self.pop_scope();
            }
            HirExpressionKind::Field(object, _) => {
                if matches!(object.kind, HirExpressionKind::Path(_)) {
                    self.read_element_storage(expr);
                }
                if let Some((root, path)) = Self::place_key(expr) {
                    self.seed_place_root(expr);
                    self.read_place(root, &path, expr.span);
                } else {
                    walk_expr(self, expr);
                }
            }
            HirExpressionKind::Index(object, _)
                if matches!(object.kind, HirExpressionKind::Path(_)) =>
            {
                self.read_element_storage(expr);
                walk_expr(self, expr);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.visit_call(callee, args, expr.span);
            }
            HirExpressionKind::OptionalChain(_, radix_hir::HirOptionalChainKind::Call(args))
            | HirExpressionKind::NonNull(_, radix_hir::HirNonNullKind::Call(args)) => {
                self.body.aliases.records.field_elements.clear();
                self.note_mut_forwarding(args);
                walk_expr(self, expr);
            }
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => self.visit_discerne(scrutinees, arms, returns),
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                self.visit_policy_dispatch(arms, returns);
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.visit_si(
                cond,
                then_block,
                then_catch.as_deref(),
                else_block.as_ref(),
                returns,
            ),
            HirExpressionKind::Handled { body, catch } => {
                self.visit_handled_branch(body, catch, returns);
            }
            HirExpressionKind::Trap(body) => {
                self.visit_error_boundary(body, false, |_| true);
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.visit_error_boundary(body, false, |checker| {
                    checker.visit_expr(default);
                    checker.exits().expr(default).has(Exits::NORMAL)
                });
            }
            HirExpressionKind::Throw(value) => {
                self.visit_expr(value);
                if self.exits().expr(value).has(Exits::NORMAL) {
                    self.record_error_marks();
                }
            }
            HirExpressionKind::Await(value) | HirExpressionKind::ReturnAwait(value) => {
                self.visit_expr(value);
                if self.exits().await_can_throw(value) {
                    self.record_error_marks();
                }
            }
            HirExpressionKind::ForRange { ranges, body, .. } => {
                for range in ranges {
                    self.visit_expr(range);
                }
                self.visit_loop_body(body);
            }
            HirExpressionKind::ForLockstep {
                sources,
                bindings,
                guard_prelude_len,
                guard,
                filter,
                body,
                ..
            } => self.visit_itera_lockstep(
                sources,
                bindings,
                *guard_prelude_len,
                guard.as_ref().map(|g| &*g.cond),
                filter.as_deref(),
                body,
            ),
            HirExpressionKind::For {
                mode,
                binding,
                binding_ty,
                iter,
                guard_prelude_len,
                guard,
                filter,
                body: block,
                mutable,
                ..
            } => self.visit_itera(
                *mode,
                *binding,
                *binding_ty,
                iter,
                *guard_prelude_len,
                guard.as_ref().map(|g| &*g.cond),
                filter.as_deref(),
                block,
                *mutable,
            ),
            HirExpressionKind::Assign(target, value) => {
                let previous = self.body.control.stmt_node;
                if let Some(node) = self
                    .regions
                    .and_then(|facts| facts.cfg().node_for_hir_id(expr.id))
                {
                    self.body.control.stmt_node = Some(node);
                }
                self.visit_assign(target, value);
                self.body.control.stmt_node = previous;
            }
            HirExpressionKind::CopyInto { target, value } => {
                self.body.aliases.records.field_elements.clear();
                self.check_copy_into(target, value);
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => {
                self.body.aliases.records.field_elements.clear();
                self.visit_conversio_assign(target, source, recovery.as_deref(), params.is_empty());
            }
            HirExpressionKind::Closure(params, ret_ty, _, body) => {
                // A concise closure can obtain its ref return type from the
                // contextual callable signature, not a written annotation.
                let ret_ty = ret_ty.or_else(|| {
                    let Type::Func(sig) = self.types.get(self.types.peel_access_marker(expr.ty?).1)
                    else {
                        return None;
                    };
                    self.is_view_ref_type(sig.ret).then_some(sig.ret)
                });
                self.visit_clausura(params, ret_ty, body, expr.span);
            }
            HirExpressionKind::Ref(kind, inner) => self.visit_ref(*kind, inner, expr.span),
            HirExpressionKind::MethodCall(receiver, method, _type_args, args, _) => {
                self.visit_method_call(expr, receiver, *method, args);
            }
            HirExpressionKind::SinkInto { sink, item } => self.visit_sink_into(expr, sink, item),
            _ => walk_expr(self, expr),
        }
        if !self.body.error_marks.is_empty() && self.exits().is_implicit_throw_site(expr) {
            let exits = self.exits();
            let completes = |operand| exits.expr(operand).has(Exits::NORMAL);
            let operands_complete = match &expr.kind {
                HirExpressionKind::Call(callee, _, args, _)
                | HirExpressionKind::MethodCall(callee, _, _, args, _) => {
                    completes(callee) && args.iter().all(|arg| completes(&arg.expr))
                }
                HirExpressionKind::Conversion { source, .. } => completes(source),
                HirExpressionKind::ConversionAssign { target, source, .. } => {
                    completes(target) && completes(source)
                }
                HirExpressionKind::ShapedConversion(conversion) => completes(&conversion.source),
                HirExpressionKind::ShapedConversionAssign(assignment) => {
                    completes(&assignment.target) && completes(&assignment.source)
                }
                _ => true,
            };
            if operands_complete {
                self.record_error_marks();
            }
        }
    }
}

impl BorrowChecker<'_> {
    /// Accesses run at the expression's CFG node, not the enclosing
    /// statement's endpoint after its operands or branches have run.
    pub(super) fn visit_at_cfg_node(&mut self, expr: &HirExpression) {
        let previous = self.body.control.stmt_node;
        if let Some(node) = self
            .regions
            .and_then(|facts| facts.cfg().node_for_hir_id(expr.id))
        {
            self.body.control.stmt_node = Some(node);
        }
        self.visit_expr(expr);
        self.body.control.stmt_node = previous;
    }

    /// Check a direct function/closure call expression.
    fn visit_call(&mut self, callee: &HirExpression, args: &[HirCallArg], span: Span) {
        self.note_mut_forwarding(args);
        self.visit_expr(callee);
        self.check_call_args(callee, args);
        self.check_closure_call(callee, span);
        // A call can retain or mutate a list through an alias.
        self.body.aliases.records.field_elements.clear();
    }

    /// Check `discerne` scrutinees and arms with independent sibling dead-name snapshots.
    fn visit_discerne(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirMatchArm],
        returns: bool,
    ) {
        // Each arm starts from the same dead-name facts: a move in one
        // alternative must not poison its sibling. Only fallthrough arms
        // contribute to the joined facts; aliases are not restored by these
        // snapshots, and borrow ledgers have their own scopes.
        for scrutinee in scrutinees {
            self.visit_expr(scrutinee);
        }
        let base = self.flow_marks();
        let mut joined = Vec::new();
        for arm in arms {
            self.restore_marks(&base);
            self.push_scope();
            let mut bindings = PatternBindings(&mut self.body.ledger);
            for pattern in &arm.patterns {
                bindings.visit_pattern(pattern);
            }
            if returns {
                self.check_return_expr(&arm.body);
            } else {
                self.visit_expr(&arm.body);
            }
            self.pop_scope();
            if self.exits().expr(&arm.body).has(Exits::NORMAL) {
                joined.push(self.flow_marks());
            }
        }
        if joined.is_empty() {
            joined.push(base);
        }
        self.join_marks(joined);
    }

    /// Check `PolicyDispatch` arms from one base snapshot, joining fallthrough arm facts.
    fn visit_policy_dispatch(&mut self, arms: &[radix_hir::HirPolicyDispatchArm], returns: bool) {
        let base = self.flow_marks();
        let mut joined = Vec::new();
        for arm in arms {
            self.restore_marks(&base);
            self.push_scope();
            if returns {
                self.check_return_expr(&arm.body);
            } else {
                self.visit_expr(&arm.body);
            }
            self.pop_scope();
            if self.exits().expr(&arm.body).has(Exits::NORMAL) {
                joined.push(self.flow_marks());
            }
        }
        if joined.is_empty() {
            joined.push(base);
        }
        self.join_marks(joined);
    }

    /// Check `si` condition, `then`/`else` branches, and optional catch with branch-mark joins.
    fn visit_si(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
        returns: bool,
    ) {
        self.visit_at_cfg_node(cond);
        // A missing else is a fallthrough path with the incoming facts.
        let base = self.flow_marks();
        let then_reaches = if let Some(catch) = then_catch {
            self.visit_handled_branch(then_block, catch, returns)
        } else {
            self.check_branch_block(then_block, returns);
            self.exits().block(then_block).has(Exits::NORMAL)
        };
        let mut joined = Vec::new();
        if then_reaches {
            joined.push(self.flow_marks());
        }
        self.restore_marks(&base);
        if let Some(else_block) = else_block {
            self.check_branch_block(else_block, returns);
            if self.exits().block(else_block).has(Exits::NORMAL) {
                joined.push(self.flow_marks());
            }
        } else {
            joined.push(self.flow_marks());
        }
        if joined.is_empty() {
            joined.push(base);
        }
        self.join_marks(joined);
    }

    fn visit_handled_branch(&mut self, body: &HirBlock, catch: &HirCatch, returns: bool) -> bool {
        self.visit_error_boundary(body, returns, |checker| {
            checker.visit_cape(catch);
            checker.exits().block(&catch.body).has(Exits::NORMAL)
        })
    }

    pub(super) fn record_error_marks(&mut self) {
        let Some(index) = self.body.error_marks.len().checked_sub(1) else {
            return;
        };
        let marks = self.flow_marks();
        let sink = &mut self.body.error_marks[index];
        if let Some(joined) = sink {
            joined.merge(marks);
        } else {
            *sink = Some(marks);
        }
    }

    /// Only errors raised by the protected code enter this handler. Any error
    /// raised while recovering is recorded at the enclosing sink instead.
    fn visit_error_boundary(
        &mut self,
        body: &HirBlock,
        returns: bool,
        recover: impl FnOnce(&mut Self) -> bool,
    ) -> bool {
        let incoming = self.flow_marks();
        self.body.error_marks.push(None);
        self.check_branch_block(body, returns);
        let thrown = self.body.error_marks.pop().flatten();
        let mut joined = Vec::new();
        if self.exits().block(body).has(Exits::NORMAL) {
            joined.push(self.flow_marks());
        }
        if let Some(thrown) = thrown {
            self.restore_marks(&thrown);
            if recover(self) {
                joined.push(self.flow_marks());
            }
        } else {
            // Still check access rules in a dead handler, but do not let its
            // errors reach enclosing sinks or its moves reach the join.
            self.restore_marks(&incoming);
            self.without_outer_error_sink(recover);
        }
        let reaches = !joined.is_empty();
        if !reaches {
            joined.push(incoming);
        }
        self.join_marks(joined);
        reaches
    }

    fn without_outer_error_sink<T>(&mut self, run: impl FnOnce(&mut Self) -> T) -> T {
        let sinks = std::mem::take(&mut self.body.error_marks);
        let result = run(self);
        self.body.error_marks = sinks;
        result
    }

    /// Route a branch block through either return-position or ordinary block checking.
    fn check_branch_block(&mut self, block: &HirBlock, returns: bool) {
        if returns {
            self.check_return_block(block);
        } else {
            self.check_block(block);
        }
    }

    /// Walk a loop body once with entry/exit repeated-move detection and loop-carried
    /// bounded-ref root propagation.
    fn visit_loop_body(&mut self, block: &HirBlock) {
        self.visit_loop_body_guarded(0, None, None, block);
    }

    /// Whether `source` already carries an identical tracked region borrow for `borrower`.
    fn has_region_borrow(
        &self,
        source: DefId,
        source_path: &[Symbol],
        borrower: DefId,
        kind: BorrowKind,
    ) -> bool {
        self.body.ledger.get(source).is_some_and(|state| {
            state.region_borrows.iter().any(|tracked| {
                tracked.borrower == borrower
                    && tracked.source == source
                    && tracked.source_path == source_path
                    && tracked.kind == kind
            })
        })
    }

    /// Check a lockstep `itera` loop, scoping its per-iteration binders cleanly.
    fn visit_itera_lockstep(
        &mut self,
        sources: &[HirExpression],
        bindings: &[(DefId, Symbol)],
        guard_prelude_len: usize,
        guard_cond: Option<&HirExpression>,
        filter: Option<&HirExpression>,
        body: &HirBlock,
    ) {
        for source in sources {
            self.visit_expr(source);
        }
        let frame = self.body.lexical.enter_block();
        self.push_scope();
        for (index, (binding, _)) in bindings.iter().enumerate() {
            self.body.ledger.ensure_state(*binding);
            let is_bounded = sources
                .get(index)
                .and_then(|source| source.ty)
                .and_then(|ty| iterable_element_type(ty, self.types))
                .is_some_and(|ty| self.types.is_explicit_value(ty));
            self.body.lexical.bind_local(*binding, is_bounded);
            self.own.note_loop_binder(*binding);
        }
        self.visit_loop_body_guarded(guard_prelude_len, guard_cond, filter, body);
        self.pop_scope();
        self.body.lexical.exit_block(frame);
    }

    /// Check a single-source `itera` loop, scoping its iteration binder and read-only alias.
    #[allow(clippy::too_many_arguments)]
    fn visit_itera(
        &mut self,
        mode: HirForMode,
        binding: DefId,
        binding_ty: Option<TypeId>,
        iter: &HirExpression,
        guard_prelude_len: usize,
        guard_cond: Option<&HirExpression>,
        filter: Option<&HirExpression>,
        block: &HirBlock,
        mutable: bool,
    ) {
        self.visit_expr(iter);
        let frame = self.body.lexical.enter_block();
        // Recreated on each iteration; the region of any view into it must
        // end before that iteration exits.
        self.push_scope();
        let is_bounded = binding_ty.is_some_and(|ty| self.types.is_explicit_value(ty));
        self.body.lexical.bind_local(binding, is_bounded);
        self.body.ledger.ensure_state(binding);
        self.note_itera_binder_alias(binding, mode, iter, mutable);
        self.own.note_loop_binder(binding);
        self.visit_loop_body_guarded(guard_prelude_len, guard_cond, filter, block);
        self.pop_scope();
        self.body.lexical.exit_block(frame);
    }

    fn visit_loop_body_guarded(
        &mut self,
        guard_prelude_len: usize,
        guard_cond: Option<&HirExpression>,
        filter: Option<&HirExpression>,
        block: &HirBlock,
    ) {
        self.body.aliases.records.field_elements.clear();
        let entry = self.loop_entry();
        let added = super::super::borrow_region::propagate_loop_bounded_view_roots(
            block,
            self.types,
            &mut self.body.aliases.bounded_view_roots,
            self.regions.map(|facts| &facts.bounded_call_sources),
        );
        for (borrower, source, source_path) in added {
            if self.body.lexical.named_roots.contains(&borrower)
                && self.body.lexical.named_roots.contains(&source)
                && !self.has_region_borrow(source, &source_path, borrower, BorrowKind::Shared)
            {
                self.body.ledger.record_borrow(
                    source,
                    source_path,
                    Some(borrower),
                    BorrowKind::Shared,
                );
            }
        }
        if guard_cond.is_none() && filter.is_none() {
            self.check_block(block);
        } else {
            let frame = self.body.lexical.enter_block();
            self.push_scope();
            let prelude_end = guard_prelude_len.min(block.statements.len());
            for stmt in &block.statements[..prelude_end] {
                self.check_stmt(stmt);
            }
            if let Some(guard_cond) = guard_cond {
                self.visit_at_cfg_node(guard_cond);
            }
            if let Some(filter) = filter {
                self.visit_at_cfg_node(filter);
            }
            for stmt in &block.statements[prelude_end..] {
                self.check_stmt(stmt);
            }
            if let Some(expr) = &block.expr {
                self.visit_expr(expr);
            }
            self.pop_scope();
            self.body.lexical.exit_block(frame);
        }
        self.finish_loop(&entry, block);
    }

    /// Check `target ← value`: rebind depth, revival, lvalue access, provenance, and RHS mode.
    fn visit_assign(&mut self, target: &HirExpression, value: &HirExpression) {
        self.body.aliases.records.field_elements.clear();
        // Type checking already diagnoses bounded named assignment sources.
        let rebind = self.body.control.assign_rebind();
        self.body.control.enter_nested_flow();
        let whole_binding = matches!(target.kind, HirExpressionKind::Path(_));
        if whole_binding {
            // Check borrows on `target` before the RHS acquires any new borrows
            // (for example, `mut` rebind from a field of a wrapper that aliases
            // `target`), while leaving moved/dead status unrevived until the RHS
            // completes normally.
            self.check_whole_binding_lvalue_before_rhs(target);
        } else {
            self.check_lvalue(target);
            self.update_assign_provenance(target, value, rebind);
        }
        if !whole_binding || !target.ty.is_some_and(|ty| self.types.is_ref_view(ty)) {
            self.check_bounded_view_store(value);
        }
        if self.stores_tensor_view(value) {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_ESCAPE,
                value.span,
            );
        } else {
            self.check_mut_tensor_param_rebind(target);
        }
        self.check_assign_rhs(target, value, rebind);
        if whole_binding && self.exits().expr(value).has(Exits::NORMAL) {
            // The slot is live again only once the replacement has a value.
            // A failure while evaluating the RHS still observes the old move.
            self.revive_on_assign(target);
            self.update_assign_provenance(target, value, rebind);
        }
        self.body.control.exit_nested_flow();
    }

    /// Update field-storage or whole-binding alias provenance for `target ← value`.
    fn update_assign_provenance(
        &mut self,
        target: &HirExpression,
        value: &HirExpression,
        rebind: Rebind,
    ) {
        if let HirExpressionKind::Field(_, _) = &target.kind
            && let Some((root, path)) = Self::place_key(target)
            && !path.is_empty()
        {
            self.seed_place_root(target);
            self.note_field_write(root, &path, value, rebind);
        }
        if let HirExpressionKind::Path(def_id) = &target.kind {
            self.note_bind_alias(*def_id, target.ty, value, rebind);
        }
    }

    /// Apply copy/own/mut/bounded-ref/plain acquisition rules to the RHS of `target ← value`.
    fn check_assign_rhs(&mut self, target: &HirExpression, value: &HirExpression, rebind: Rebind) {
        let whole_binding = matches!(target.kind, HirExpressionKind::Path(_));
        let root = Self::root_def_id(target);
        if target.ty.is_some_and(|ty| self.types.is_copy_view(ty))
            || (whole_binding
                && root.is_some_and(|id| self.body.bindings.has_flag(id, BindingFlags::COPY_ROOT)))
        {
            self.bind_copy_from(value);
        } else if target.ty.is_some_and(|ty| self.types.is_own_view(ty))
            || (whole_binding
                && root.is_some_and(|id| self.body.bindings.has_flag(id, BindingFlags::OWN_ROOT)))
        {
            self.bind_own_from(value);
        } else if !self.is_copy_assign_place(target)
            && (target.ty.is_some_and(|ty| self.types.is_mut_view(ty))
                || (whole_binding
                    && root
                        .is_some_and(|id| self.body.bindings.has_flag(id, BindingFlags::MUT_ROOT))))
        {
            self.bind_mut_from(value, None);
        } else if let HirExpressionKind::Path(local) = target.kind
            && target.ty.is_some_and(|ty| self.is_view_ref_type(ty))
        {
            self.repoint_bounded_ref_view(local, value, rebind);
        } else {
            self.visit_expr(value);
        }
    }

    /// Re-point a bounded-buffer `ref` view binding to `value`: acquire region-tracked shared
    /// borrows on `value`'s storage roots (inheriting through chained views) and update
    /// `bounded_view_roots` so later return and closure escape checks observe the new roots.
    fn repoint_bounded_ref_view(&mut self, local: DefId, value: &HirExpression, rebind: Rebind) {
        let assignment_node = self.body.control.stmt_node;
        if self.is_unbounded_byte_view_result(value)
            && self
                .regions
                .is_some_and(|facts| facts.bounded_places(value, false).is_none())
        {
            self.report_bounded_view_store(Some(local), value.span);
            self.visit_expr(value);
            return;
        }
        let Some(source) = Self::root_def_id(value) else {
            if let Some(places) = self
                .regions
                .and_then(|facts| facts.bounded_places(value, true))
                .or_else(|| super::super::borrow_region::bounded_ref_known_places(value))
            {
                let mut roots = FxHashSet::default();
                for (source, _) in places {
                    if let Some(inherited) = self.body.aliases.bounded_view_roots.get(&source) {
                        roots.extend(inherited.iter().copied());
                    } else {
                        roots.insert(source);
                    }
                }
                let mut provenance = roots.clone();
                if self
                    .regions
                    .and_then(|facts| facts.bounded_places(value, false))
                    .or_else(|| super::super::borrow_region::bounded_ref_places(value))
                    .is_none()
                {
                    provenance.insert(local);
                }
                if self.is_must_rebind(local, rebind) {
                    self.body
                        .aliases
                        .bounded_view_roots
                        .insert(local, provenance.clone());
                } else {
                    self.body
                        .aliases
                        .bounded_view_roots
                        .entry(local)
                        .or_default()
                        .extend(provenance.iter().copied());
                }
                self.visit_expr(value);
                self.body.control.stmt_node = assignment_node;
                let mut sorted: Vec<_> = roots.into_iter().collect();
                sorted.sort_unstable_by_key(|root| root.0);
                for root in sorted {
                    if !self
                        .regions
                        .is_some_and(|facts| facts.has_unknown_bounded_origin(root))
                    {
                        self.borrow_shared_with(root, Some(local), value.span);
                    }
                }
            } else {
                if self.is_must_rebind(local, rebind) {
                    self.body
                        .aliases
                        .bounded_view_roots
                        .insert(local, std::iter::once(local).collect());
                } else {
                    self.body
                        .aliases
                        .bounded_view_roots
                        .entry(local)
                        .or_default()
                        .insert(local);
                }
                self.visit_expr(value);
            }
            return;
        };
        let inherited = self.body.aliases.bounded_view_roots.get(&source).cloned();
        let roots = inherited
            .clone()
            .unwrap_or_else(|| std::iter::once(source).collect());
        if self.is_must_rebind(local, rebind) {
            self.body.aliases.bounded_view_roots.insert(local, roots);
        } else {
            self.body
                .aliases
                .bounded_view_roots
                .entry(local)
                .or_default()
                .extend(roots);
        }
        if let Some(roots) = inherited {
            self.visit_expr(value);
            self.body.control.stmt_node = assignment_node;
            let mut sorted: Vec<DefId> = roots.into_iter().collect();
            sorted.sort_unstable_by_key(|def_id| def_id.0);
            for root in sorted {
                if !self
                    .regions
                    .is_some_and(|facts| facts.has_unknown_bounded_origin(root))
                {
                    self.borrow_shared_with(root, Some(local), value.span);
                }
            }
        } else {
            self.bind_ref_from(value, Some(local));
        }
    }

    /// Check `target ↤ source (⇥ recovery)` conversion assignment.
    fn visit_conversio_assign(
        &mut self,
        target: &HirExpression,
        source: &HirExpression,
        recovery: Option<&HirExpression>,
        plain_assign: bool,
    ) {
        // `↤` writes the target place (declared ownership/access rules apply)
        // before visiting the conversion source and its `⇥` recovery.
        self.check_lvalue(target);
        self.check_bounded_view_store(source);
        let admitted_kernel_vector_slice = self.body.control.body_kind.is_kernel()
            && recovery.is_none()
            && plain_assign
            && target.ty.is_some_and(|ty| {
                matches!(
                    self.types.get(self.types.peel_access_marker(ty).1),
                    Type::Vector(_, _)
                )
            })
            && crate::view_qualification::is_admitted_kernel_vector_slice_expr(
                source,
                self.types,
                self.interner,
                &self
                    .body
                    .aliases
                    .tensor_view_roots
                    .keys()
                    .copied()
                    .collect(),
            );
        if self.stores_tensor_view(source) && !admitted_kernel_vector_slice {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_ESCAPE,
                source.span,
            );
        }
        self.visit_expr(source);
        if let Some(recovery) = recovery {
            self.visit_expr(recovery);
        }
    }

    /// Check closure capture restrictions and traverse its body in an isolated closure frame.
    fn visit_clausura(
        &mut self,
        params: &[HirParam],
        ret_ty: Option<TypeId>,
        body: &HirExpression,
        span: Span,
    ) {
        if closure_captures_tensor_view(body, &self.body.aliases.tensor_view_roots) {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_ESCAPE,
                span,
            );
        }
        let escaped_views = captured_views(body, &self.body.aliases.bounded_view_roots);
        let mut ordered_views: Vec<_> = escaped_views.iter().copied().collect();
        ordered_views.sort_by_key(|def_id| def_id.0);
        for def_id in ordered_views {
            let name = self
                .def_spelling(def_id)
                .unwrap_or_else(|| "<view>".to_owned());
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::RefViewEscapeClosure,
                    SemanticErrorKind::LifetimeMismatch,
                    span,
                )
                .with_arg("name", name)
                .with_arg("issue", "ref_view_escape_closure"),
            );
        }
        // The view escape above already names why this capture is refused;
        // repeating it as a bounded-buffer capture only restates the same
        // violation on the same span.
        self.check_bounded_buffer_captures(body, span, &escaped_views);
        // Closure bodies share this checker's outer state and parameter usage
        // summaries; the new scope releases borrows, not moves.
        let frame = self.body.lexical.enter_closure();
        self.push_scope();
        let previous_ret = std::mem::replace(&mut self.body.control.ret_ty, ret_ty);
        let return_params = params
            .iter()
            .filter(|param| self.param_can_back_ref_return(param))
            .map(|param| param.def_id)
            .collect();
        let previous_params =
            std::mem::replace(&mut self.body.control.return_params, return_params);
        for param in params {
            self.register_closure_param(param);
        }
        self.without_outer_error_sink(|checker| checker.check_return_expr(body));
        self.body.control.ret_ty = previous_ret;
        self.body.control.return_params = previous_params;
        self.pop_scope();
        self.body.lexical.exit_closure(frame);
    }

    /// Reject capturing any in-scope bounded buffer inside a closure body.
    fn check_bounded_buffer_captures(
        &mut self,
        body: &HirExpression,
        span: Span,
        already_reported: &FxHashSet<DefId>,
    ) {
        let mut finder = BoundedBufferCaptureFinder {
            bounded_roots: &self.body.lexical.bounded_buffer_roots,
            named_roots: &self.body.lexical.named_roots,
            types: self.types,
            captures: FxHashSet::default(),
        };
        finder.visit_expr(body);
        let mut captures: Vec<DefId> = finder
            .captures
            .into_iter()
            .filter(|def_id| !already_reported.contains(def_id))
            .collect();
        captures.sort_by_key(|def_id| def_id.0);
        for def_id in captures {
            let mut error = SemanticError::from_id(
                ISSUE_BOUNDED_BUFFER_CAPTURE,
                SemanticErrorKind::BoundedBufferCapture,
                span,
            );
            if let Some(name) = self.def_spelling(def_id) {
                error = error.with_arg("name", name);
            }
            self.errors.push(error);
        }
    }

    /// Seed lexical visibility, borrow state, and unmarked-parameter restrictions for a closure param.
    fn register_closure_param(&mut self, param: &HirParam) {
        self.body.bindings.set_name(param.def_id, param.name);
        self.body.lexical.bind_param(
            param.def_id,
            self.types.is_explicit_value(param.ty),
            self.param_return_is_borrowed(param),
        );
        self.body.ledger.ensure_state(param.def_id);
        if self.is_view_ref_type(param.ty) {
            self.body
                .aliases
                .bounded_view_roots
                .insert(param.def_id, std::iter::once(param.def_id).collect());
        }
        if matches!(param.mode, HirParamMode::Owned | HirParamMode::Axis)
            && self.types.peel_access_marker(param.ty).0.is_none()
        {
            self.own.note_unmarked_param(param.def_id);
        }
    }

    /// Check an explicit `&`/`&mut` reference expression.
    fn visit_ref(&mut self, kind: radix_hir::HirRefKind, inner: &HirExpression, span: Span) {
        match Self::root_def_id(inner) {
            Some(def_id) if self.tracks_explicit_ref(def_id) => {
                self.check_projection_inputs(inner);
                match kind {
                    radix_hir::HirRefKind::Shared => self.borrow_shared(def_id, span),
                    radix_hir::HirRefKind::Mutable => self.borrow_mut(def_id, span),
                }
            }
            _ => self.visit_expr(inner),
        }
    }

    /// Check a method call's receiver access and argument contracts.
    fn visit_method_call(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
    ) {
        self.body.aliases.records.field_elements.clear();
        if self.is_container_element_read_method(receiver, method, args.len()) {
            self.read_element_storage(expr);
        }
        let is_mutating = self.method_call_writes_receiver(expr, receiver, method, args);
        let borrowed_view = !is_mutating && self.is_unbounded_byte_view_result(receiver);
        if borrowed_view {
            self.push_scope();
            self.borrow_arg_storage(receiver, BorrowKind::Shared);
        } else {
            self.visit_method_receiver(
                expr,
                receiver,
                method,
                is_mutating,
                args.iter().map(|arg| &arg.expr),
            );
        }
        // A declared class method is held to its parameter modes like a named
        // function: a `mut` argument may not overlap another.
        if let Some(params) = self
            .user_method_params(receiver, method)
            .or_else(|| self.namespace_function_params(receiver, method))
        {
            if is_mutating {
                for (index, arg) in args.iter().enumerate() {
                    if !params
                        .get(index)
                        .is_some_and(|param| self.dest_is_mut_or_own(param))
                    {
                        self.check_bounded_view_store(&arg.expr);
                    }
                }
            }
            self.check_args_against(&params, false, args);
        } else {
            self.note_mut_forwarding(args);
            for arg in args {
                if is_mutating {
                    self.check_bounded_view_store(&arg.expr);
                }
                self.check_arg_expr(arg);
            }
        }
        if borrowed_view {
            self.pop_scope();
        }
    }

    /// Check a `sink ⇽ item` expression, sharing receiver-mutation validation with `MethodCall`.
    fn visit_sink_into(
        &mut self,
        expr: &HirExpression,
        sink: &HirExpression,
        item: &HirExpression,
    ) {
        self.body.aliases.records.field_elements.clear();
        if let Some(method) = self.interner.lookup("sink") {
            let is_mutating = self.method_call_writes_receiver(expr, sink, method, &[]);
            if is_mutating {
                self.check_bounded_view_store(item);
            }
            self.visit_method_receiver(expr, sink, method, is_mutating, std::iter::once(item));
        } else {
            self.visit_expr(sink);
        }
        self.visit_expr(item);
    }

    /// Validate receiver access for a method call or `SinkInto`, diagnosing
    /// read-only tensor views, non-`mut` parameter origins, and view-argument
    /// self-aliasing when `is_mutating` is true.
    fn visit_method_receiver<'e>(
        &mut self,
        call_expr: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
        is_mutating: bool,
        arg_exprs: impl IntoIterator<Item = &'e HirExpression>,
    ) {
        if !is_mutating {
            self.visit_expr(receiver);
            return;
        }
        if !self.tensor_view_origins(receiver).is_empty() {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_READ_ONLY,
                call_expr.span,
            );
        }
        let receiver_root = Self::root_def_id(receiver);
        if self.is_tensor_typed(receiver)
            && let Some(origin) =
                receiver_root.and_then(|d| self.body.bindings.nonmut_tensor_origin(d))
        {
            self.nonmut_tensor_write_error(origin, call_expr.span);
        }
        if let Some(origin) =
            receiver_root.and_then(|d| self.body.bindings.nonmut_agg_alias_origin(d))
        {
            self.nonmut_agg_method_error(origin, method, call_expr.span);
        }
        if let Some(receiver_root) = receiver_root {
            for arg_expr in arg_exprs {
                if self.is_tensor_view(arg_expr)
                    && self.tensor_view_origins(arg_expr).contains(&receiver_root)
                {
                    self.error(
                        SemanticErrorKind::ModeMismatch,
                        ISSUE_TENSOR_VIEW_READ_ONLY,
                        arg_expr.span,
                    );
                }
            }
        }
        let Some(def_id) = receiver_root else {
            self.visit_expr(receiver);
            return;
        };
        self.seed_place_root(receiver);
        self.check_projection_inputs(receiver);
        if self.body.bindings.is_de_param(def_id)
            || self.body.bindings.has_flag(def_id, BindingFlags::DE_ALIAS)
        {
            self.error(
                SemanticErrorKind::AssignToImmutableBorrow,
                ISSUE_ASSIGN_TO_DE_PARAMETER,
                call_expr.span,
            );
        }
        let path = Self::place_key_prefix(receiver).map_or_else(Vec::new, |(_, path)| path);
        self.write_place(def_id, &path, call_expr.span);
    }
}

/// Infer an iteration binder type from a collection value, if its HIR row does not carry one.
pub(super) fn iterable_element_type(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    let (_, carrier) = types.peel_access_marker(ty);
    match types.get(carrier) {
        Type::Alias(_, inner) => iterable_element_type(*inner, types),
        Type::Array(element)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => Some(*element),
        _ => None,
    }
}

/// Find bounded-buffer places named by a closure body. Definition identities distinguish
/// outer captures from same-spelled closure parameters and locals; projected expressions are
/// included when their result type is bounded and their base is an in-scope named place.
struct BoundedBufferCaptureFinder<'a> {
    bounded_roots: &'a FxHashSet<DefId>,
    named_roots: &'a FxHashSet<DefId>,
    types: &'a TypeTable,
    captures: FxHashSet<DefId>,
}

impl HirVisitor for BoundedBufferCaptureFinder<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && self.bounded_roots.contains(def_id)
        {
            self.captures.insert(*def_id);
        }
        if expr.ty.is_some_and(|ty| self.types.is_explicit_value(ty))
            && let Some(root) = BorrowChecker::root_def_id(expr)
            && self.named_roots.contains(&root)
        {
            self.captures.insert(root);
        }
        walk_expr(self, expr);
    }
}
