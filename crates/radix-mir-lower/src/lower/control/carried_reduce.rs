//! Carried-state reduction lowering: `CarriedReduce`, `ReduceNext`, and `ReduceStop`.
//!
//! Lowers `reduce <head> with <init> as <carry> [let …] { … }` as an inline CFG fold without
//! allocating a closure. The state slot is initialized once before the loop nest and bound to
//! `carry`. `ReduceNext` stores the replacement into the state slot, releases scopes opened inside
//! the innermost nest loop, and continues that loop's `perge_target`. `ReduceStop` releases scopes
//! opened inside the reduction and exits directly to the reduction's exit block, where the state
//! slot holds the last accepted value.
//!
//! A device-route record fold also extracts its step into a private function whose entry reads a
//! mutable `u32` stop flag before anything else and returns the incoming state without writing
//! when the flag is set. `ReduceStop` sets the flag and returns the incoming state; a stop that is
//! reachable after the body stored or wrote its state binds the body to a shadow copy, so only
//! the continue edges return the working state.

use super::{
    CarriedReduceContext, DefId, FunctionBuilder, HirBlock, HirExpression, HirExpressionKind,
    HirExpressionLoweringVisitor, HirForMode, HirId, HirParamMode, HirRangeKind, HirStatementKind, HirVisitor,
    LocalBinding, MirBinOp, MirBlock, MirBlockId, MirConstant, MirError, MirFunction, MirFunctionId, MirLocalDecl,
    MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirTerminatorKind, MirType, NumericWidth, Primitive, Span, Symbol,
    Type, TypeId, TypeTable,
};

/// Ensure the `u32` carried-step stop-flag word exists before builders borrow the type arena.
///
/// Interning reuses an existing type when present. This mutates only the lowering-owned arena;
/// it emits no MIR and assigns no layout, and the device step's flag parameter has this exact
/// type, matching the four-byte stop buffer the host initializes.
pub(in crate::lower) fn ensure_carried_stop_flag_type(types: &mut TypeTable) {
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
}

/// The pre-interned `u32` stop-flag word of an extracted step, or `None` when arena preparation
/// omitted [`ensure_carried_stop_flag_type`]. No other carrier may stand in for the flag.
fn carried_stop_flag_type(types: &TypeTable) -> Option<TypeId> {
    types.find_sized_numeric(Primitive::Int, NumericWidth::U32)
}

/// Collect the HIR id(s) of the innermost loop expression(s) inside a `CarriedReduce` nest.
///
/// Ordinary comma nests yield a single loop id. When an outer layer is an unrolled `IteraCampi`,
/// each field step clones the inner loop with a fresh HIR id, so every step's innermost loop id
/// is collected.
fn collect_carried_innermost_loop_ids(expr: &HirExpression, levels: usize, out: &mut Vec<HirId>) {
    if levels == 0 {
        return;
    }
    if levels == 1 {
        if matches!(
            expr.kind,
            HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForRange { .. }
                | HirExpressionKind::ForFields { .. }
        ) {
            out.push(expr.id);
        }
        return;
    }
    match &expr.kind {
        HirExpressionKind::For { body, .. }
        | HirExpressionKind::ForLockstep { body, .. }
        | HirExpressionKind::ForRange { body, .. } => {
            if let Some(next) = last_expr_stmt(body) {
                collect_carried_innermost_loop_ids(next, levels - 1, out);
            }
        }
        HirExpressionKind::ForFields { authored_body, steps, .. } => {
            if steps.is_empty() {
                if let Some(next) = last_expr_stmt(authored_body) {
                    collect_carried_innermost_loop_ids(next, levels - 1, out);
                }
            } else {
                for step in steps {
                    if let Some(next) = last_expr_stmt(&step.body) {
                        collect_carried_innermost_loop_ids(next, levels - 1, out);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Whether the nest contains a carried fold below its top level.
fn carried_step_contains_nested_fold(nest: &HirExpression) -> bool {
    struct Nested(bool);
    impl HirVisitor for Nested {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.0 || matches!(expr.kind, HirExpressionKind::CarriedReduce { .. }) {
                self.0 = true;
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut found = Nested(false);
    found.visit_expr(nest);
    found.0
}

/// One iteration binder of an extracted carried step.
struct CarriedStepBinder {
    def: DefId,
    name: Symbol,
    ty: TypeId,
    /// The binder's authored range source.
    source: HirExpression,
}

impl FunctionBuilder<'_> {
    pub(super) fn is_device_carried_record(&self, state_ty: MirType) -> bool {
        self.is_device_lowering()
            && matches!(self.normalized_type(state_ty.semantic_id()), Type::Struct(_) | Type::Record(_))
    }

    pub(super) fn refuse_carried_step_range(&mut self, span: Span) {
        self.errors
            .push(MirError::unsupported(span, "carried_reduce_range_shape_in_device_step"));
    }

    /// The bound of an ascending zero-start exclusive range may be negative, but its
    /// iteration count is never negative. Use the already evaluated endpoint.
    pub(super) fn nonnegative_carried_count(&mut self, end: MirLocalId, ty: MirType, span: Span) -> MirLocalId {
        let count = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: count, name: None, ty, mutable: true, span });
        let start = MirOperand::Constant(MirConstant::Int(0));
        let endpoint = MirOperand::Place(MirPlace::local(end));
        self.assign(MirPlace::local(count), start.clone(), ty, span);
        let positive = self.fresh_block(span);
        let done = self.fresh_block(span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let condition = self.binary_temp(MirBinOp::Gt, endpoint.clone(), start, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: positive, else_block: done },
            span,
        );
        self.switch_to(positive);
        self.assign(MirPlace::local(count), endpoint, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        count
    }

    /// The binders and body of an extracted step's loop, or `None` for a shape that keeps
    /// only the inline fold (any loop kind other than a plain or lockstep range, or a guard or
    /// filter). Each admitted head is an exclusive, unit-stride, bounded range from an implied
    /// or literal zero start, so its evaluated bound is the actual step count.
    fn carried_step_loop_shape<'a>(&self, nest: &'a HirExpression) -> Option<(Vec<CarriedStepBinder>, &'a HirBlock)> {
        match &nest.kind {
            HirExpressionKind::For {
                mode: HirForMode::Range,
                binding,
                binding_name,
                binding_ty: Some(binding_ty),
                guard: None,
                filter: None,
                iter,
                body,
                ..
            } => Some((
                vec![CarriedStepBinder {
                    def: *binding,
                    name: *binding_name,
                    ty: *binding_ty,
                    source: (**iter).clone(),
                }],
                body,
            )),
            HirExpressionKind::ForLockstep {
                sources, bindings, guard: None, filter: None, thread: None, body, ..
            } => {
                let binders = sources
                    .iter()
                    .zip(bindings)
                    .map(|(source, (def, name))| {
                        Some(CarriedStepBinder {
                            def: *def,
                            name: *name,
                            ty: self.bindings.get(def)?.ty.semantic_id(),
                            source: source.clone(),
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some((binders, body))
            }
            _ => None,
        }
    }

    /// The enclosing locals the step body reads besides its state and binders, in first-read
    /// order, each with its parameter name.
    fn carried_step_captures(
        &self,
        body: &HirBlock,
        carry: DefId,
        enclosing_end: MirLocalId,
        binders: &[CarriedStepBinder],
    ) -> Vec<(DefId, Symbol, TypeId, MirLocalId)> {
        struct Reads(Vec<DefId>);
        impl HirVisitor for Reads {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Path(def) = expr.kind {
                    if !self.0.contains(&def) {
                        self.0.push(def);
                    }
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut reads = Reads(Vec::new());
        reads.visit_block(body);
        reads
            .0
            .into_iter()
            .filter(|def| *def != carry && !binders.iter().any(|binder| binder.def == *def))
            .filter_map(|def| {
                let binding = self.bindings.get(&def)?;
                // Inline lowering has already assigned slots to body declarations. They
                // are defined inside the extracted step, not captured from the caller.
                if binding.local.0 >= enclosing_end.0 {
                    return None;
                }
                let name = self
                    .storage
                    .locals
                    .iter()
                    .find(|decl| decl.id == binding.local)?
                    .name?;
                Some((def, name, binding.ty.semantic_id(), binding.local))
            })
            .collect()
    }
}

/// Whether every step head is an admitted range: bounded, exclusive, unit stride, from an
/// implied or literal zero start.
fn carried_step_ranges_admitted(binders: &[CarriedStepBinder]) -> bool {
    binders
        .iter()
        .all(|binder| carried_step_range_admitted(&binder.source))
}

pub(super) fn carried_step_range_admitted(source: &HirExpression) -> bool {
    match &source.kind {
        HirExpressionKind::Range { start, end, step, kind: HirRangeKind::Exclusive, implied_start, .. } => {
            step.is_none()
                && radix_hir::unbounded_range_direction(end).is_none()
                && (*implied_start
                    || (matches!(start.kind, HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)))
                        && radix_semantic_core::passes::const_int_value(end).is_some_and(|end| end >= 0)))
        }
        _ => false,
    }
}

/// Find the inner loop expression emitted at the end of an outer nested loop's body block.
fn last_expr_stmt(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
    match &block.statements.last()?.kind {
        HirStatementKind::Expr(inner) => Some(inner),
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    /// Lower a carried-state reduction into an inline CFG fold over its loop nest.
    ///
    /// Allocates one mutable state slot initialized from `init`, binds `carry` to that slot,
    /// pushes a [`CarriedReduceContext`], lowers `nest`, and reads the state slot at the exit
    /// block. Faults propagate through the enclosing handler/error edges without producing a
    /// final state.
    pub(in crate::lower) fn lower_carried_reduce_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::CarriedReduce { .. } = &expr.kind else {
            return None;
        };
        // Device bodies lower the same inline fold: a single-lane kernel branches on device
        // data serially, and lockstep sources read their elements through one linear tensor
        // index, so the fold needs no separate device admission.
        self.lower_carried_reduce_fold(expr)
    }

    /// Build the inline fold after the caller has established backend admission.
    fn lower_carried_reduce_fold(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::CarriedReduce { init, carry, state_ty, levels, nest } = &expr.kind else {
            return None;
        };
        let span = expr.span;
        let Some(state_ty_id) = state_ty.or(expr.ty) else {
            self.errors
                .push(MirError::missing_type(span, "carried reduction state"));
            return None;
        };
        let state_ty = MirType::semantic(self.types.peel_access_marker(state_ty_id).1);
        if *levels != 1 && self.is_device_carried_record(state_ty) {
            self.errors
                .push(MirError::unsupported(span, "carried_reduce_multilevel_nest_in_device_step"));
            return None;
        }
        let mut innermost_loop_ids = Vec::new();
        collect_carried_innermost_loop_ids(nest, *levels, &mut innermost_loop_ids);
        if innermost_loop_ids.is_empty() {
            self.errors
                .push(MirError::validation(span, "carried reduction nest has no innermost loop"));
            return None;
        }

        let state_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: state_local,
            name: Some(carry.1),
            ty: state_ty,
            mutable: true,
            span,
        });
        self.lower_carried_state_store(init, MirPlace::local(state_local), state_ty, span)?;
        if !self.current_is_open() {
            return None;
        }
        self.bindings
            .insert(carry.0, LocalBinding { local: state_local, ty: state_ty });
        self.record_resource_local(carry.0);

        let exit_block = self.fresh_block(span);
        let entry_breakables_len = self.scopes.breakables.len();
        let entry_resource_depth = self.scopes.resource_scopes.len();

        self.scopes.carried_reduces.push(CarriedReduceContext {
            state_local,
            incoming: state_local,
            state_ty,
            exit_block,
            stop_exits: Vec::new(),
            stop_flag: None,
            entry_breakables_len,
            entry_resource_depth,
            innermost_loop_ids,
            stop_used: false,
            range: None,
            step: false,
        });
        let nest_result = self.lower_expr_value(nest);
        let context = self.scopes.carried_reduces.pop();
        nest_result?;
        let Some(context) = context else {
            self.errors.push(MirError::validation(
                span,
                "carried reduction context was popped before its nest finished",
            ));
            return None;
        };

        if let Some(mut range) = context.range {
            self.extract_carried_device_step(*carry, state_ty, nest, &mut range, exit_block, span);
            self.scopes.carried_ranges.push(range);
        }
        let normal_reaches = self.terminate_open_current(MirTerminatorKind::Goto(exit_block), span);
        if normal_reaches || context.stop_used {
            self.switch_to(exit_block);
        } else {
            self.seal_unreachable(exit_block, span);
        }
        Some(MirOperand::Place(MirPlace::local(state_local)))
    }

    /// Extract an admitted device-route record fold's step body into a private compute step.
    ///
    /// The inline fold lowered by the caller stays as the reference route; this additionally
    /// lowers the innermost loop's body into a private synthetic function taking the carried
    /// state, one parameter per range or range-lockstep binder, then the enclosing locals the
    /// body reads, and returning the state to carry forward, with the scan helper's
    /// `SyntheticKernelClosure` metadata. Admission requires device lowering, a record (`Struct`
    /// or structural `Record`) state, one range or range-lockstep loop without guard or filter
    /// whose every head is an admitted counted range, and no nested carried fold. A nested fold
    /// and an unadmitted range shape are refused by name; other shapes keep only the inline fold.
    /// Diagnostics leave the range without a step.
    fn extract_carried_device_step(
        &mut self,
        carry: (DefId, Symbol),
        state_ty: MirType,
        nest: &HirExpression,
        range: &mut radix_mir::validate::MirCarriedRange,
        exit_block: MirBlockId,
        span: Span,
    ) {
        if !self.is_device_carried_record(state_ty) {
            return;
        }
        let state_id = state_ty.semantic_id();
        if carried_step_contains_nested_fold(nest) {
            self.errors
                .push(MirError::unsupported(span, "carried_reduce_nested_fold_in_device_step"));
            return;
        }
        let Some((binders, body)) = self.carried_step_loop_shape(nest) else {
            return;
        };
        if !carried_step_ranges_admitted(&binders) {
            self.refuse_carried_step_range(span);
            return;
        }
        let captures = self.carried_step_captures(body, carry.0, range.state, &binders);
        let Some(id) = super::super::scan_device::scan_synthetic_function_id(self) else {
            return;
        };
        // Lower once with the body writing its state parameter directly. When a stop is
        // reachable after the body replaced or wrote that state, lower again with the body bound
        // to a working copy so the stop returns the incoming parameter untouched and only the
        // continue edges return the working state.
        let Some(direct) = self.lower_carried_step_function(
            id, carry, state_id, state_ty, &binders, &captures, body, exit_block, false, span,
        ) else {
            return;
        };
        let can_stop_after_replacement = carried_stop_follows_replacement(
            &direct.function.blocks,
            direct.entry,
            &direct.stop_exits,
            direct.work_state,
        );
        let built = if can_stop_after_replacement {
            let Some(shadowed) = self.lower_carried_step_function(
                id, carry, state_id, state_ty, &binders, &captures, body, exit_block, true, span,
            ) else {
                return;
            };
            shadowed
        } else {
            direct
        };
        self.synthetics.functions.push(built.function);
        self.synthetics.functions.extend(built.synthetic_functions);
        self.closures.environments.extend(built.environments);
        self.synthetics.device_metadata.extend(built.metadata);
        self.synthetics.device_metadata.insert(
            id,
            super::super::scan_device::scan_closure_metadata(self.signature.parent_function_id, id),
        );
        range.step = Some(radix_mir::validate::MirCarriedStep {
            entry: range.entry,
            function: id,
            state: built.state,
            inputs: built.inputs,
            captures: built.captures,
            state_ty,
            exit: exit_block,
            innermost_loop: range.counter,
            bound: range.bound,
            stop_flag: built.stop_flag,
            can_stop_after_replacement,
            shadow: built.shadow,
        });
    }

    /// Lower an extracted step's body into a private synthetic function taking the carried
    /// state, one parameter per binder, then the captures, then a mutable `u32` stop flag. The
    /// entry block reads the flag first and branches to a masked exit that returns the incoming
    /// state without any other write. `ReduceStop` sets the flag and returns the incoming state;
    /// `ReduceNext` and a falling-through body return the working state. With `shadow`, the
    /// body is bound to a working copy of the state and the continue edges return that copy.
    #[allow(clippy::too_many_arguments)]
    fn lower_carried_step_function(
        &mut self,
        id: MirFunctionId,
        carry: (DefId, Symbol),
        state_id: TypeId,
        state_ty: MirType,
        binders: &[CarriedStepBinder],
        captures: &[(DefId, Symbol, TypeId, MirLocalId)],
        body: &HirBlock,
        exit_block: MirBlockId,
        shadow: bool,
        span: Span,
    ) -> Option<CarriedStepBuild> {
        let Some(flag_ty) = carried_stop_flag_type(self.types) else {
            self.errors
                .push(MirError::missing_type(span, "carried-reduce stop flag (sized u32)"));
            return None;
        };
        let flag_ty = MirType::semantic(flag_ty);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        nested.add_param(carry.0, carry.1, state_id, HirParamMode::Owned, span);
        for binder in binders {
            nested.add_param(binder.def, binder.name, binder.ty, HirParamMode::Owned, span);
        }
        for (def, name, ty, _) in captures {
            nested.add_param(*def, *name, *ty, HirParamMode::Owned, span);
        }
        let stop_flag = nested.next_local_id();
        nested.storage.params.push(radix_mir::MirParam {
            local: stop_flag,
            name: None,
            ty: flag_ty,
            mode: radix_mir::MirParamMode::MutRef,
            span,
        });
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: stop_flag, name: None, ty: flag_ty, mutable: true, span });
        let state = nested.bindings.get(&carry.0)?.local;
        let inputs = binders
            .iter()
            .filter_map(|binder| {
                nested
                    .bindings
                    .get(&binder.def)
                    .map(|binding| binding.local)
            })
            .collect::<Vec<_>>();
        let capture_params = captures
            .iter()
            .filter_map(|(def, _, _, source)| {
                nested
                    .bindings
                    .get(def)
                    .map(|binding| radix_mir::validate::MirCarriedCapture { source: *source, param: binding.local })
            })
            .collect::<Vec<_>>();
        let work_state = if shadow {
            let work = nested.next_local_id();
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: work, name: None, ty: state_ty, mutable: true, span });
            nested
                .bindings
                .insert(carry.0, LocalBinding { local: work, ty: state_ty });
            work
        } else {
            state
        };
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        let loaded = nested.next_local_id();
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: loaded, name: None, ty: flag_ty, mutable: false, span });
        nested.assign(
            MirPlace::local(loaded),
            MirOperand::Place(MirPlace::local(stop_flag)),
            flag_ty,
            span,
        );
        let masked = nested.fresh_block(span);
        let body_entry = nested.fresh_block(span);
        let bool_ty = MirType::semantic(nested.types.primitive(Primitive::Bool));
        let condition = nested.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(loaded)),
            MirOperand::Constant(MirConstant::UInt(0)),
            bool_ty,
            span,
        );
        nested.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: masked, else_block: body_entry },
            span,
        );
        nested.switch_to(masked);
        nested.terminate_current(MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(state)))), span);
        nested.switch_to(body_entry);
        if shadow {
            nested.assign(
                MirPlace::local(work_state),
                MirOperand::Place(MirPlace::local(state)),
                state_ty,
                span,
            );
        }
        nested.emit_copy_param_entries();
        nested.scopes.carried_reduces.push(CarriedReduceContext {
            state_local: work_state,
            incoming: state,
            state_ty,
            exit_block,
            stop_exits: Vec::new(),
            stop_flag: Some(stop_flag),
            entry_breakables_len: 0,
            entry_resource_depth: 0,
            innermost_loop_ids: Vec::new(),
            stop_used: false,
            range: None,
            step: true,
        });
        nested.visit_block(body);
        let context = nested.scopes.carried_reduces.pop();
        if nested.current_is_open() {
            nested.terminate_current(
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(work_state)))),
                span,
            );
        }
        let blocks = nested.finish_blocks();
        let synthetic_functions = nested.take_synthetic_functions();
        let environments = nested.take_closure_environments();
        let mut metadata = nested.take_device_function_metadata();
        if !nested.errors.is_empty() {
            self.errors.extend(nested.errors);
            return None;
        }
        metadata.remove(&id);
        Some(CarriedStepBuild {
            function: MirFunction {
                id,
                source: None,
                name: None,
                params: nested.storage.params,
                locals: nested.storage.locals,
                temps: nested.temps,
                blocks,
                return_ty: state_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            },
            entry,
            state,
            work_state,
            shadow: shadow.then_some(work_state),
            stop_flag,
            inputs,
            captures: capture_params,
            stop_exits: context
                .map(|context| context.stop_exits)
                .unwrap_or_default(),
            synthetic_functions,
            environments,
            metadata,
        })
    }

    /// Lower `ReduceNext(value)`: store the next carried state, release inner scopes down to the
    /// innermost nest loop, and jump to that loop's `perge_target`.
    pub(in crate::lower) fn lower_reduce_next(&mut self, value: &HirExpression, span: Span) {
        let Some(frame) = self.scopes.carried_reduces.last().cloned() else {
            self.errors
                .push(MirError::unsupported(span, "reduce next outside a carried reduction"));
            return;
        };
        if frame.step {
            let state = MirPlace::local(frame.state_local);
            if self
                .lower_carried_state_store(value, state.clone(), frame.state_ty, span)
                .is_none()
                || !self.current_is_open()
            {
                return;
            }
            self.terminate_current(MirTerminatorKind::Return(Some(MirOperand::Place(state))), span);
            return;
        }
        let Some(loop_index) = self.scopes.breakables.iter().rposition(|ctx| {
            ctx.hir_id
                .is_some_and(|id| frame.innermost_loop_ids.contains(&id))
        }) else {
            self.errors.push(MirError::validation(
                span,
                "reduce next without an active carried reduction loop",
            ));
            return;
        };
        let loop_ctx = self.scopes.breakables[loop_index];
        let Some(perge_target) = loop_ctx.perge_target else {
            self.errors
                .push(MirError::validation(span, "carried reduction loop has no continue target"));
            return;
        };

        // Store the replacement before releasing body-local scopes so the state slot owns its
        // value before any temporary storage from `value` is released.
        if self
            .lower_carried_state_store(value, MirPlace::local(frame.state_local), frame.state_ty, span)
            .is_none()
        {
            return;
        }
        if !self.current_is_open() {
            return;
        }
        if let Some(block) = self.storage.frontier.current()
            && let Some(range) = self
                .scopes
                .carried_reduces
                .last_mut()
                .and_then(|frame| frame.range.as_mut())
            && range.latch == perge_target
        {
            range.replacements.push(block);
        }
        self.emit_inner_resource_scope_releases(loop_ctx.resource_depth, span);
        self.emit_device_exits_to(loop_index + 1, span);
        self.emit_eligibility_exits_to(loop_index + 1, span);
        self.terminate_current(MirTerminatorKind::Goto(perge_target), span);
    }

    /// Lower `ReduceStop`: release scopes opened inside the active carried reduction and jump to
    /// its exit block, keeping the last accepted state in the state slot.
    pub(in crate::lower) fn lower_reduce_stop(&mut self, span: Span) {
        let Some(frame) = self.scopes.carried_reduces.last_mut() else {
            self.errors
                .push(MirError::unsupported(span, "reduce stop outside a carried reduction"));
            return;
        };
        frame.stop_used = true;
        let incoming = frame.incoming;
        let stop_flag = frame.stop_flag;
        let step = frame.step;
        let exit_block = frame.exit_block;
        let entry_resource_depth = frame.entry_resource_depth;
        let entry_breakables_len = frame.entry_breakables_len;
        if step {
            let current = self.storage.frontier.current();
            // The flag parameter's declared type is the `u32` word the step was built with.
            let flag_ty = stop_flag.and_then(|flag| {
                self.storage
                    .locals
                    .iter()
                    .find(|decl| decl.id == flag)
                    .map(|decl| decl.ty)
            });
            // A stop keeps the state the step received and flags later queued steps.
            if let (Some(flag), Some(flag_ty)) = (stop_flag, flag_ty) {
                self.assign(MirPlace::local(flag), MirOperand::Constant(MirConstant::UInt(1)), flag_ty, span);
            }
            if let Some(block) = current
                && let Some(frame) = self.scopes.carried_reduces.last_mut()
            {
                frame.stop_exits.push(block);
            }
            self.terminate_current(
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(incoming)))),
                span,
            );
            return;
        }
        // Scopes opened inside the carried nest sit above `entry_breakables_len` (whose outermost
        // nest loop occupies index `entry_breakables_len`, giving depth `entry_breakables_len + 1`).
        self.emit_inner_resource_scope_releases(entry_resource_depth, span);
        self.emit_device_exits_to(entry_breakables_len + 1, span);
        self.emit_eligibility_exits_to(entry_breakables_len + 1, span);
        self.terminate_current(MirTerminatorKind::Goto(exit_block), span);
    }

    /// Store `value` into the carried state slot, applying any shape-store obligation attached to
    /// `value` before assigning.
    fn lower_carried_state_store(
        &mut self,
        value: &HirExpression,
        destination: MirPlace,
        state_ty: MirType,
        span: Span,
    ) -> Option<()> {
        if self.context.shapes.stores.contains_key(&value.id)
            && !matches!(value.kind, HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..))
        {
            let operand = self.lower_expr_value(value)?;
            self.emit_store_shape_check(value.id, operand.clone(), span)?;
            self.assign(destination, operand, state_ty, span);
            return Some(());
        }
        self.lower_expr_to_destination(value, destination, state_ty)
    }
}

/// One lowering of an extracted carried step, before it is attached to its enclosing function.
struct CarriedStepBuild {
    function: MirFunction,
    entry: MirBlockId,
    /// The incoming state parameter.
    state: MirLocalId,
    /// The state the body writes and the continue edges return.
    work_state: MirLocalId,
    /// The working copy, present only when a stop is reachable after a replacement.
    shadow: Option<MirLocalId>,
    stop_flag: MirLocalId,
    inputs: Vec<MirLocalId>,
    captures: Vec<radix_mir::validate::MirCarriedCapture>,
    stop_exits: Vec<MirBlockId>,
    synthetic_functions: Vec<MirFunction>,
    environments: Vec<radix_mir::MirClosureEnvironment>,
    metadata: radix_mir::device::MirDeviceFunctionMetadataMap,
}

/// Whether a stop exit of an extracted step is reachable after its body stored or wrote the
/// working state. Walks the step's blocks from its entry in edge order carrying a bit that a
/// store into `work` (whole or projected), or a call that stores into or takes `work`, sets; the
/// entry block's flag load is a read and never sets it. A stop exit reached with the bit set
/// requires a shadow state.
fn carried_stop_follows_replacement(
    blocks: &[MirBlock],
    entry: MirBlockId,
    stop_exits: &[MirBlockId],
    work: MirLocalId,
) -> bool {
    let rooted = |place: &MirPlace| matches!(place.base, MirPlaceBase::Local(id) if id == work);
    let takes = |operand: &MirOperand| matches!(operand, MirOperand::Place(place) if rooted(place));
    let mut seen = std::collections::BTreeSet::new();
    let mut queue = std::collections::VecDeque::from([(entry, false)]);
    while let Some((id, mut replaced)) = queue.pop_front() {
        if !seen.insert((id, replaced)) {
            continue;
        }
        let Some(block) = blocks.iter().find(|block| block.id == id) else {
            continue;
        };
        for statement in &block.statements {
            match &statement.kind {
                radix_mir::MirStatementKind::Assign { place, .. } => replaced |= rooted(place),
                radix_mir::MirStatementKind::Call { destination, args, .. } => {
                    replaced |= destination.as_ref().is_some_and(rooted) || args.iter().any(takes);
                }
                radix_mir::MirStatementKind::RuntimeCall { destination, .. } => {
                    replaced |= destination.as_ref().is_some_and(rooted);
                }
                _ => {}
            }
        }
        if replaced && stop_exits.contains(&id) {
            return true;
        }
        let mut edges: Vec<MirBlockId> = Vec::new();
        match &block.terminator.kind {
            MirTerminatorKind::TryCall { destination, args, ok_block, error_block, .. } => {
                replaced |= destination.as_ref().is_some_and(rooted) || args.iter().any(takes);
                edges.push(*ok_block);
                edges.push(*error_block);
            }
            MirTerminatorKind::Goto(target) => edges.push(*target),
            MirTerminatorKind::Branch { then_block, else_block, .. } => {
                edges.push(*then_block);
                edges.push(*else_block);
            }
            MirTerminatorKind::Switch { cases, default, .. } => {
                edges.extend(cases.iter().map(|case| case.target));
                edges.push(*default);
            }
            _ => {}
        }
        queue.extend(edges.into_iter().map(|edge| (edge, replaced)));
    }
    false
}

#[cfg(test)]
#[path = "carried_reduce_test.rs"]
mod tests;

#[cfg(test)]
#[path = "carried_reduce_step_test.rs"]
mod step_tests;
