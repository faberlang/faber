//! Callable values, forwarding functions, and closure capture environments.
//!
//! `expr.rs` sends closure expressions here; path lowering in `lower.rs` also
//! uses this module for named function values. `collection_higher_order.rs`
//! requests fixed-arity callbacks and emits their loops separately. General
//! failable-call control flow belongs to `runtime.rs`, not the ordinary call
//! emitter here. General closures may have alternate exits; collection callbacks
//! with declared alternate exits are rejected.
//!
//! Analyzed HIR types/definitions must match the builder's arenas and context;
//! emitting a value or call requires an open parent frontier. Capture discovery
//! walks resolved HIR paths against current bindings, not source spellings.
//! Parent body analysis must already have classified rebinding into shared cells.
//! The environment captures those cells, or reads a value from its source place;
//! nested functions reach them through a hidden local and `ClosureCapture`
//! projections. Value capture here does not request a deep `Duplicate`.
//!
//! Produces callable-typed temps holding function constants or closure values,
//! synthetic functions, environment descriptors, and local/temp callee-cache entries.
//! Environment IDs reuse their synthetic function's numeric ID within this unit.
//! Synthetic IDs follow the parent and its accumulated synthetics: callers must
//! reserve that contiguous range and keep counts/additions representable as `u32`.
//! This arithmetic is unchecked and may panic with overflow checks enabled.
//! Do not drain the synthetic queue until allocation is finished, since its
//! length participates in the next ID. `lower.rs` must assemble the functions
//! with their environment/device metadata before whole-program MIR validation.
//!
//! Helpers mutate builder state and, through nested lowering, may append pending
//! tensor-policy work to the shared context queue; they perform no file/process
//! I/O. `None` stops a path; some lookups decline without a diagnostic, while
//! unsupported signatures and nested-body errors record `MirError`. Nested errors
//! prevent publishing that function, but queued environment facts and other
//! mutations are not rolled back. Ordinary call emission can record sealed-block
//! errors while returning an operand; `Some` alone is never a validation proof.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;
use radix_hir::visit::{HirVisitor, walk_expr};

/// Diagnostic detail for callbacks whose alternate exit has no collection-loop edge.
const FAILABLE_CALLBACK_MESSAGE: &str = "failable collection callbacks before failable-callable MIR lowering";

impl FunctionBuilder<'_> {
    /// Lower a closure expression into a typed callable operand.
    ///
    /// `params`, optional authored return/error types, and `body` must be the parts
    /// of `expr`. With no return annotation, infer from the body or callable type.
    /// With no error annotation, the synthetic function has no alternate exit;
    /// this does not infer an error channel from the callable type. A capture-free
    /// constant is still stored in a callable-typed temp. Capturing closures
    /// additionally construct an environment at the parent's current frontier
    /// and cache its callee; the closure body is lowered, not executed, here.
    /// Both forms queue a synthetic function with async/generator flags false.
    ///
    /// # Errors
    ///
    /// Returns `None` if no return type can be established, a required expression
    /// type is missing, or nested body lowering records errors/produces no blocks.
    /// Missing inferred return information can return `None` without a diagnostic.
    /// A missing callable value type is checked after nested-function lowering,
    /// so failure can leave a synthetic function or environment descriptor queued.
    ///
    /// # Panics
    ///
    /// Synthetic function IDs must fit the reserved `u32` range; unchecked ID
    /// addition can panic in overflow-checked builds if that precondition fails.
    pub(super) fn lower_clausura_expr(
        &mut self,
        params: &[radix_hir::HirParam],
        ret_ty: Option<&TypeId>,
        err_ty: Option<&TypeId>,
        body: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let Some(ty) = expr.ty
            && let Type::Point(space) = self.normalized_type(ty).clone()
        {
            let mut scratch = self.types.clone();
            if radix_types::space_mapping::mapping_operands(&space, &mut scratch)
                .ok()
                .flatten()
                .is_some()
            {
                return self.lower_mapping_closure(params, ret_ty, err_ty, body, expr, &space);
            }
        }
        if self.reject_point_closure(expr) {
            return None;
        }
        let return_ty = ret_ty
            .map(|ty| MirType::semantic(*ty))
            .or_else(|| self.infer_closure_return_ty(body, expr))?;
        let captures = self.collect_closure_captures(params, body);
        let function_id = self.lower_closure_from_parts(
            params,
            ret_ty.copied(),
            err_ty.copied(),
            body,
            return_ty,
            expr.ty.map(MirType::semantic),
            captures.as_slice(),
            expr.span,
        )?;
        let value_ty = self.expr_ty(expr)?;
        if captures.is_empty() {
            // A bare function constant is typed as Ignotum by the validator,
            // not as the synthetic function's signature. A typed temp preserves
            // the callable type at higher-order argument boundaries.
            return Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(function_id))),
                value_ty,
                expr.span,
            ));
        }
        let environment_id = MirClosureEnvironmentId(function_id.0);
        let fields = captures
            .iter()
            .map(|capture| MirNamedOperand {
                name: capture.name,
                value: MirOperand::Place(capture.source_place.clone()),
            })
            .collect();
        // The descriptor, not a source-level struct type, supplies environment
        // field types. Ignotum is only the aggregate's storage carrier here.
        let environment = self.construct_temp(
            MirAggregateKind::ClosureEnvironment(environment_id),
            MirAggregateFields::Named(fields),
            MirType::semantic(self.types.primitive(Primitive::Unknown)),
            expr.span,
        );
        let closure = MirClosureCallee { function: function_id, environment, environment_id };
        let operand = self.assign_temp(
            MirValueKind::Closure(MirClosureValue {
                function: closure.function,
                environment: closure.environment.clone(),
                environment_id: closure.environment_id,
            }),
            value_ty,
            expr.span,
        );
        if let MirOperand::Temp(temp) = operand {
            self.closures.temp_callees.insert(temp, closure);
        }
        Some(operand)
    }

    /// A path naming a top-level function, used as a value.
    ///
    /// MIR function ids are assigned as items lower, so the target's id is not
    /// known here. The value is a synthetic forwarding function with the
    /// target's parameter modes that calls the definition; the call through the
    /// value preserves parameter modes and propagates a declared alternate
    /// exit through the forwarding function's failable-call path. A single
    /// `Option<Func>` layer is accepted as the present function payload.
    ///
    /// The context must contain a `function_params` entry for `def_id`; it is an
    /// admission check, not the forwarding signature. The analyzed callable type
    /// supplies parameter order/modes and result/error types, and must agree with
    /// the named definition. Success queues a source-less forwarding function
    /// and returns a temp typed as the expression. No default arguments are
    /// inserted by the forwarder; every signature parameter is passed through.
    ///
    /// # Errors
    ///
    /// Returns `None` without a diagnostic when metadata, expression type, or a
    /// recognized callable signature is absent. Async, generator, and generic
    /// signatures are diagnosed as unsupported; nested errors also prevent
    /// publishing the forwarding function.
    ///
    /// # Panics
    ///
    /// The reserved synthetic ID must fit `u32`; unchecked ID addition can panic
    /// in overflow-checked builds when the range is exhausted.
    pub(super) fn lower_function_value(&mut self, def_id: DefId, expr: &HirExpression) -> Option<MirOperand> {
        if !self
            .context
            .body_tables
            .function_params
            .contains_key(&def_id)
            && !self
                .context
                .body_tables
                .imported_function_params
                .contains_key(&def_id)
        {
            return None;
        }
        let value_ty = expr.ty?;
        // A function stored at an optional callable type is still the present
        // payload. Preserve the outer value type but read its inner signature.
        let signature = match self.normalized_type(value_ty) {
            Type::Func(signature) => signature.clone(),
            Type::Option(inner) => match self.normalized_type(*inner) {
                Type::Func(signature) => signature.clone(),
                _ => return None,
            },
            _ => return None,
        };
        let span = expr.span;
        if signature.is_async || signature.is_generator || !signature.type_params.is_empty() {
            self.errors
                .push(MirError::not_yet(span, "async, generator, or generic function used as a value"));
            return None;
        }
        let return_ty = MirType::semantic(signature.ret);
        let error_ty = signature.err.map(MirType::semantic);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            error_ty,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut args = Vec::with_capacity(signature.params.len());
        for param in &signature.params {
            let local = nested.next_local_id();
            // Access intent travels in MirParamMode. The local holds payload
            // storage so forwarding a borrowed argument does not add a Ref layer.
            let storage_ty = match self.types.get(param.ty) {
                Type::Ref(_, inner) => *inner,
                _ => param.ty,
            };
            let ty = MirType::semantic(storage_ty);
            let (mode, mutable) = match param.mode {
                radix_types::SemanticParamMode::Owned => (MirParamMode::Owned, false),
                radix_types::SemanticParamMode::Ref => (MirParamMode::Ref, false),
                radix_types::SemanticParamMode::MutRef => (MirParamMode::MutRef, true),
                radix_types::SemanticParamMode::Move => (MirParamMode::Move, false),
            };
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable, span });
            args.push(MirOperand::Place(MirPlace::local(local)));
        }
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        let callee = MirCallee::definition(def_id);
        let result = match error_ty {
            Some(error_ty) => nested.lower_failable_call(callee, args, return_ty, error_ty, None, span),
            None => nested.emit_call(callee, args, return_ty, span),
        };
        let returned = if nested.is_vacuum(return_ty) { None } else { result };
        nested.terminate_open_current(MirTerminatorKind::Return(returned), span);
        let blocks = nested.finish_blocks();
        let nested_error_count = nested.errors.len();
        self.errors.extend(nested.errors);
        if nested_error_count > 0 {
            return None;
        }
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        Some(self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(id))),
            MirType::semantic(value_ty),
            span,
        ))
    }

    /// Build a one-parameter, non-failable collection callback callee. Closure
    /// expressions are lifted into synthetic functions; callable values are
    /// evaluated and retained as dynamic callees for the generated loop.
    ///
    /// `expected_return` supplies the return type only when the closure has no
    /// explicit return annotation. Captures produce `MirCallee::Closure`; an empty
    /// capture list produces `MirCallee::Function`. The environment, if needed,
    /// is constructed now in the parent, not afresh for each loop iteration.
    ///
    /// # Errors
    ///
    /// Returns `None` and records errors for a missing or unsupported callback
    /// type, alternate exits, wrong arity, or nested closure-body failure. Type
    /// compatibility is validated later; `expected_return` is a fallback only.
    ///
    /// # Panics
    ///
    /// Synthetic ID addition can panic in overflow-checked builds if the caller's
    /// reserved `u32` function-ID range is exhausted.
    pub(super) fn lower_closure_function(
        &mut self,
        closure: &HirExpression,
        expected_return: MirType,
    ) -> Option<MirCallee> {
        self.lower_collection_closure_function(closure, expected_return, 1)
    }

    /// Build a two-parameter, non-failable reducer callee.
    ///
    /// Uses the same capture and error policy as `lower_closure_function`, but
    /// requires accumulator and element parameters in that order. Callable values
    /// are passed through as dynamic callees. The supplied return type remains a
    /// fallback for an unannotated closure, not a coercion of an explicit annotation.
    ///
    /// # Errors
    ///
    /// Returns `None` for unsupported callback types, alternate exits, wrong arity,
    /// or nested lowering errors, with diagnostics retained in the parent builder.
    ///
    /// # Panics
    ///
    /// Synthetic ID addition can panic in overflow-checked builds if the caller's
    /// reserved `u32` function-ID range is exhausted.
    pub(super) fn lower_reducer_function(
        &mut self,
        closure: &HirExpression,
        expected_return: MirType,
    ) -> Option<MirCallee> {
        self.lower_collection_closure_function(closure, expected_return, 2)
    }

    /// Check callback form and arity before constructing a callee.
    ///
    /// The loop has no alternate-exit edge for a failable callback, so rejecting
    /// `err_ty` here avoids silently discarding an error. This helper constructs
    /// any environment in the parent's current block before returning the callee;
    /// collection loop emission can then reuse it on every iteration.
    fn lower_collection_closure_function(
        &mut self,
        closure: &HirExpression,
        expected_return: MirType,
        expected_params: usize,
    ) -> Option<MirCallee> {
        if matches!(closure.kind, HirExpressionKind::Closure(..)) && self.reject_point_closure(closure) {
            return None;
        }
        let HirExpressionKind::Closure(params, ret_ty, err_ty, body) = &closure.kind else {
            let Some(mut callback_ty) = closure.ty else {
                self.errors
                    .push(MirError::missing_type(closure.span, "collection callback"));
                return None;
            };
            while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(callback_ty) {
                callback_ty = *inner;
            }
            let Type::Func(signature) = self.types.get(callback_ty) else {
                self.errors.push(MirError::unsupported(
                    closure.span,
                    "collection callback must have a callable type",
                ));
                return None;
            };
            if signature.params.len() != expected_params {
                self.errors.push(MirError::unsupported(
                    closure.span,
                    "collection callback arity does not match intrinsic",
                ));
                return None;
            }
            if signature.err.is_some() {
                self.errors
                    .push(MirError::not_yet(closure.span, FAILABLE_CALLBACK_MESSAGE));
                return None;
            }
            if signature.is_async || signature.is_generator || !signature.type_params.is_empty() {
                self.errors.push(MirError::not_yet(
                    closure.span,
                    "async, generator, or generic collection callbacks are unsupported",
                ));
                return None;
            }
            let callback = self.lower_expr_value(closure)?;
            return Some(
                self.closure_callee_for_operand(&callback)
                    .map_or_else(|| MirCallee::Value(callback.clone()), MirCallee::Closure),
            );
        };
        if err_ty.is_some() {
            self.errors
                .push(MirError::not_yet(closure.span, FAILABLE_CALLBACK_MESSAGE));
            return None;
        }
        if params.len() != expected_params {
            self.errors.push(MirError::unsupported(
                closure.span,
                "collection callback arity does not match intrinsic",
            ));
            return None;
        }
        let return_ty = ret_ty.map_or(expected_return, MirType::semantic);
        let captures = self.collect_closure_captures(params, body);
        let function_id = self.lower_closure_from_parts(
            params,
            ret_ty.as_ref().copied(),
            None,
            body,
            return_ty,
            closure.ty.map(MirType::semantic),
            captures.as_slice(),
            closure.span,
        )?;
        if captures.is_empty() {
            return Some(MirCallee::Function(function_id));
        }
        let environment_id = MirClosureEnvironmentId(function_id.0);
        let fields = captures
            .iter()
            .map(|capture| MirNamedOperand {
                name: capture.name,
                value: MirOperand::Place(capture.source_place.clone()),
            })
            .collect();
        let environment = self.construct_temp(
            MirAggregateKind::ClosureEnvironment(environment_id),
            MirAggregateFields::Named(fields),
            MirType::semantic(self.types.primitive(Primitive::Unknown)),
            closure.span,
        );
        Some(MirCallee::Closure(MirClosureCallee {
            function: function_id,
            environment,
            environment_id,
        }))
    }

    /// Mapping points need their own representation; ordinary closure lowering is not one.
    fn reject_point_closure(&mut self, expr: &HirExpression) -> bool {
        let Some(mut ty) = expr.ty else { return false };
        let mut applied = false;
        for _ in 0..self.types.type_count() {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Applied(base, _) => {
                    applied = true;
                    ty = *base;
                }
                Type::Point(_) => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "closure-backed mapping points"));
                    return true;
                }
                // Substitution is unavailable here, so this may resolve to a mapping point.
                Type::Param(_) if applied => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "unresolved applied closure type"));
                    return true;
                }
                _ => return false,
            }
        }
        self.errors
            .push(MirError::unsupported(expr.span, "cyclic closure type"));
        true
    }

    /// Build a nested function and transfer its successful body and auxiliary data.
    ///
    /// `return_ty` is the fallback for absent `ret_ty`; `err_ty: None` means no
    /// alternate exit. For captures, absent `value_ty` uses an unknown callable
    /// carrier in environment metadata. No hidden environment local is created
    /// when captures are empty. Capture source places are in the parent function;
    /// their replacement projections and environment local belong to the nested
    /// function. `value_ty` describes the callable, not a semantic struct layout
    /// for its environment; the descriptor supplies capture-field types.
    ///
    /// Block bodies use ordinary body lowering; expression bodies explicitly
    /// compute shared-binding facts and emit copy-parameter entries before their
    /// result. Nested errors are merged and stop function publication. This is
    /// not transactional: an environment descriptor can already have been queued
    /// when lowering fails.
    fn lower_closure_from_parts(
        &mut self,
        params: &[radix_hir::HirParam],
        ret_ty: Option<TypeId>,
        err_ty: Option<TypeId>,
        body: &HirExpression,
        return_ty: MirType,
        value_ty: Option<MirType>,
        captures: &[MirClosureCapture],
        span: Span,
    ) -> Option<MirFunctionId> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let environment_id = MirClosureEnvironmentId(id.0);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            err_ty.map(MirType::semantic),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        if !captures.is_empty() {
            let value_ty = value_ty.unwrap_or_else(|| MirType::semantic(self.types.primitive(Primitive::Unknown)));
            // This local is populated by closure-call execution, not supplied as
            // an authored parameter. Its projections need the descriptor below.
            let environment_local = nested.add_hidden_closure_environment_local(value_ty, span);
            for capture in captures {
                let slot = MirPlace {
                    base: MirPlaceBase::Local(environment_local),
                    projections: vec![MirProjection::ClosureCapture {
                        environment: environment_id,
                        source: capture.source,
                    }],
                };
                let binding_place = match capture.mode {
                    MirCaptureMode::Value => slot,
                    MirCaptureMode::Shared => {
                        let mut content = slot.clone();
                        content.projections.push(MirProjection::SharedCell);
                        // Preserve the cell for captures by deeper closures, but
                        // make body reads/writes address its content, not the cell.
                        nested.closures.shared_cells.insert(capture.source, slot);
                        content
                    }
                };
                nested
                    .closures
                    .captured_bindings
                    .insert(capture.source, binding_place);
                nested
                    .closures
                    .captured_binding_metadata
                    .insert(capture.source, (capture.name, capture.ty));
            }
            self.closures.environments.push(MirClosureEnvironment {
                id: environment_id,
                function: id,
                value_ty,
                environment_local,
                captures: captures.to_vec(),
            });
        }
        for param in params {
            nested.add_param(param.def_id, param.name, param.ty, param.mode, param.span);
        }
        let blocks = if let HirExpressionKind::Block(block) = &body.kind {
            nested.lower_body(block)
        } else {
            nested.closures.shared_bindings = radix_hir::capture::CaptureFacts::for_expr(body).shared;
            let entry = nested.fresh_block(body.span);
            nested.switch_to(entry);
            nested.emit_copy_param_entries();
            if let Some(value) = nested.lower_expr_value(body) {
                nested.terminate_current(MirTerminatorKind::Return(Some(value)), body.span);
            }
            nested.finish_blocks()
        };
        let nested_synthetics = nested.take_synthetic_functions();
        let nested_environments = nested.take_closure_environments();
        let nested_metadata = nested.take_device_function_metadata();
        let nested_error_count = nested.errors.len();
        self.errors.extend(nested.errors);
        if nested_error_count > 0 {
            return None;
        }
        if blocks.is_empty() {
            self.errors
                .push(MirError::unsupported(span, "closure produced no MIR blocks"));
            return None;
        }

        let return_ty = ret_ty.map_or(return_ty, MirType::semantic);
        let semantic_return = return_ty.semantic_id();
        // Match named functions: keep immutable byte-list references for the borrowed carrier
        // ABI and peel other bounded ref wrappers to their payload handle.
        let return_ty = if self.types.is_ref_view(semantic_return)
            && (self.types.is_bounded_buffer(semantic_return) || self.types.is_bounded_text(semantic_return))
        {
            MirType::semantic(super::return_storage_ty(self.types, semantic_return))
        } else {
            return_ty
        };
        // Publishing the outer synthetic first preserves the ID range assumed
        // by deeper builders. Transfer their environment/device facts with them.
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: err_ty.map(MirType::semantic),
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.functions.extend(nested_synthetics);
        self.closures.environments.extend(nested_environments);
        self.synthetics.device_metadata.extend(nested_metadata);
        Some(id)
    }

    /// Emit an ordinary indirect call, retaining known capture-environment facts.
    ///
    /// Unprojected tracked closure locals/temps use `MirCallee::Closure`; other
    /// operands use `MirCallee::Value`. Caller-supplied arguments and return type
    /// must match the analyzed non-failable signature. Failable calls must use the
    /// `runtime.rs` path instead. Returns `Unit` for vacuum or a fresh result temp;
    /// statement-construction errors accumulate in the builder, not the result.
    /// A cache miss does not discard captures: the value-callee form carries the
    /// runtime closure value, whose environment metadata must also be assembled.
    pub(super) fn call_value_operand(
        &mut self,
        callee: MirOperand,
        args: Vec<MirOperand>,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if let Some(closure) = self.closure_callee_for_operand(&callee) {
            return self.emit_call(MirCallee::Closure(closure), args, return_ty, span);
        }
        self.emit_call(MirCallee::Value(callee), args, return_ty, span)
    }

    /// Emit an ordinary call to an already-lowered collection callback.
    ///
    /// The caller must provide signature-compatible arguments in parameter order
    /// and a non-failable callee. Returns `Unit` for vacuum or a fresh typed temp.
    /// No signature or CFG validation is performed here; emission diagnostics stay
    /// in the builder even though this method always returns an operand.
    pub(super) fn call_callback_callee(
        &mut self,
        callee: MirCallee,
        args: Vec<MirOperand>,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        self.emit_call(callee, args, return_ty, span)
    }

    /// Emit statement-call storage, keeping vacuum out of destination slots.
    ///
    /// Alternate exits require a terminator and cannot be represented here.
    /// `append_stmt` diagnoses a sealed frontier rather than accepting a call
    /// after a terminator; the returned operand alone does not prove emission.
    pub(super) fn emit_call(
        &mut self,
        callee: MirCallee,
        args: Vec<MirOperand>,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let destination = self.call_success_destination(return_ty, span);
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Call { destination: destination.map(MirPlace::temp), callee, args },
            span,
        });
        if self.is_never(return_ty) {
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            None
        } else {
            Some(destination.map_or(MirOperand::Constant(MirConstant::Unit), MirOperand::Temp))
        }
    }

    /// Return type for an arrowless closure head.
    ///
    /// The head-derived type is the block's tail expression, or the body's own
    /// type when the body is not a block. When neither is present the closure
    /// expression's annotated callable type supplies the return (a binding such
    /// as `let (int) → void f ← fn (int n) { do { … } }`). A statement-only `do`/`fac`
    /// body with no annotation falls back to vacuum. A non-block with neither
    /// body typing nor callable annotation returns `None` without a diagnostic.
    fn infer_closure_return_ty(&self, body: &HirExpression, expr: &HirExpression) -> Option<MirType> {
        let head_ty = match &body.kind {
            HirExpressionKind::Block(block) => block.expr.as_ref().and_then(|tail| tail.ty),
            _ => body.ty,
        };
        if let Some(head_ty) = head_ty {
            return Some(MirType::semantic(head_ty));
        }
        if let Some(return_ty) = self.closure_annotation_return_ty(expr) {
            return Some(return_ty);
        }
        match &body.kind {
            HirExpressionKind::Block(_) => Some(MirType::semantic(self.types.primitive(Primitive::Void))),
            _ => None,
        }
    }

    /// The return type a callable-typed closure expression carries from its binding
    /// annotation, when it is a function type.
    ///
    /// `None` means the expression has no type or is not a normalized `Func`;
    /// optional callable wrappers are not peeled by this lookup.
    fn closure_annotation_return_ty(&self, expr: &HirExpression) -> Option<MirType> {
        let ty = expr.ty?;
        match self.normalized_type(ty) {
            Type::Func(signature) => Some(MirType::semantic(signature.ret)),
            _ => None,
        }
    }

    /// Share semantic facts and the pending-work queue with a nested builder.
    ///
    /// Borrowed symbol/diagnostic facts retain their lifetime and arena identity;
    /// reference-counted maps are cloned by handle, not reconstructed or reanalyzed.
    /// The synchronized pending tensor-policy queue is shared too, so nested
    /// lowering contributes work to the same queue. No locals, capture bindings,
    /// CFG state, or synthetic queues are copied. In particular, declared error
    /// channels and handler/trap stacks are not inherited: the nested builder
    /// receives its own error type at construction.
    pub(super) fn clone_context<'a>(context: &'a FunctionBuilderContext<'a>) -> FunctionBuilderContext<'a> {
        context.clone()
    }

    /// Collect referenced outer bindings, excluding the supplied definition IDs.
    ///
    /// Results retain first-path-visit order and contain each `DefId` at most once.
    /// Only bindings discoverable in this builder with capture metadata or a named
    /// local are included; other paths are ignored, not diagnosed. An empty vector
    /// means no captures were found, not that the expression has been validated.
    /// This traversal does not allocate storage or mutate the parent; returned
    /// source places must be interpreted against that parent's locals/captures.
    /// Definition IDs must be unique across nested scopes so exclusions do not
    /// depend on shadowed names.
    pub(super) fn collect_expression_captures(
        &self,
        excluded: FxHashSet<DefId>,
        body: &HirExpression,
    ) -> Vec<MirClosureCapture> {
        let mut collector = ClosureCaptureCollector {
            parent: self,
            params: excluded,
            seen: FxHashSet::default(),
            captures: Vec::new(),
        };
        collector.visit_expr(body);
        collector.captures
    }

    /// Discover captures using the closure's parameters as excluded definitions.
    ///
    /// The visitor walks nested bodies as well: an outer environment may need to
    /// carry a value that only a nested closure references.
    fn collect_closure_captures(&self, params: &[radix_hir::HirParam], body: &HirExpression) -> Vec<MirClosureCapture> {
        let params = params.iter().map(|param| param.def_id).collect();
        let mut collector =
            ClosureCaptureCollector { parent: self, params, seen: FxHashSet::default(), captures: Vec::new() };
        collector.visit_expr(body);
        collector.captures
    }

    /// The outer bindings a `filum` term block reads: every referenced
    /// definition bound in this builder that is not one of `excluded` (the
    /// term's own coordinate and element binders).
    ///
    /// Returns unique captures in first-path-visit order, including nested
    /// bodies. Unavailable/unnamed bindings are skipped as in
    /// `collect_expression_captures`; empty means none were discovered.
    /// Results are discovered without mutating the parent. Capture source places
    /// remain relative to this parent function, not to a generated term function.
    pub(super) fn collect_block_captures(
        &self,
        excluded: FxHashSet<DefId>,
        body: &radix_hir::HirBlock,
    ) -> Vec<MirClosureCapture> {
        let mut collector = ClosureCaptureCollector {
            parent: self,
            params: excluded,
            seen: FxHashSet::default(),
            captures: Vec::new(),
        };
        collector.visit_block(body);
        collector.captures
    }

    /// The outer bindings a `filum` term block and its binder-conversion prelude read:
    /// every referenced definition bound in this builder that is not one of `excluded`
    /// (the term's own coordinate, raw-element, and converted binders).
    ///
    /// The prelude is visited first so a conversion recovery reading an outer local
    /// is captured like a body read. Returns unique captures in first-path-visit
    /// order, with source places relative to the parent function.
    pub(super) fn collect_block_captures_with_prelude(
        &self,
        excluded: FxHashSet<DefId>,
        prelude: &[radix_hir::HirStatement],
        body: &radix_hir::HirBlock,
    ) -> Vec<MirClosureCapture> {
        let mut collector = ClosureCaptureCollector {
            parent: self,
            params: excluded,
            seen: FxHashSet::default(),
            captures: Vec::new(),
        };
        for statement in prelude {
            collector.visit_stmt(statement);
        }
        collector.visit_block(body);
        collector.captures
    }

    /// Reserve immutable storage for the closure-call environment, not a parameter.
    ///
    /// Its ID is local to the nested function; environment metadata tells consumers
    /// which slot to populate and how capture projections are interpreted. The
    /// slot's `ty` is the callable's semantic type, not a separately interned
    /// environment-record type; consumers need the environment descriptor too.
    pub(super) fn add_hidden_closure_environment_local(&mut self, ty: MirType, span: Span) -> MirLocalId {
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: None, ty, mutable: false, span });
        id
    }

    /// Look up cached environment facts for an unprojected local or temp operand.
    ///
    /// Returns a cloned descriptor, leaving the cache unchanged. `None` means no
    /// tracked descriptor or an unsupported operand shape (constants, values, or
    /// projected places); it does not prove that the operand is not callable.
    /// Assigning a tracked closure to a direct local updates this cache through
    /// `record_closure_destination` in `lower.rs`; projected stores do not.
    pub(super) fn closure_callee_for_operand(&self, operand: &MirOperand) -> Option<MirClosureCallee> {
        match operand {
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Local(local) => self.closures.local_callees.get(&local).cloned(),
                MirPlaceBase::Temp(temp) => self.closures.temp_callees.get(&temp).cloned(),
            },
            MirOperand::Temp(temp) => self.closures.temp_callees.get(temp).cloned(),
            _ => None,
        }
    }

    /// Drain accumulated device-function facts, leaving an empty metadata map.
    ///
    /// Transfer these with the synthetic functions they describe before validation
    /// or composition. An empty map means no facts are pending; it is not a claim
    /// that every synthetic function has a device role. Repeated drains are empty.
    pub(super) fn take_device_function_metadata(&mut self) -> MirDeviceFunctionMetadataMap {
        std::mem::take(&mut self.synthetics.device_metadata)
    }
}

/// Discover parent-owned path bindings without inventing captures for definitions.
///
/// Deduplication is by semantic definition, not spelling. The visitor deliberately
/// walks nested expressions; binding availability in `parent` is the scope filter.
struct ClosureCaptureCollector<'a, 'builder> {
    /// Parent storage and capture metadata; never mutated during discovery.
    parent: &'a FunctionBuilder<'builder>,
    /// Definitions excluded by the caller, including parameters or iteration binders.
    params: FxHashSet<DefId>,
    /// Paths already considered, including paths that did not resolve to captures.
    seen: FxHashSet<DefId>,
    /// Captures in first-visit order, with source places in the parent function.
    captures: Vec<MirClosureCapture>,
}

impl HirVisitor for ClosureCaptureCollector<'_, '_> {
    /// Observe resolved paths before descending so capture order follows HIR traversal.
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.capture_path(*def_id),
            // An explicit `size D` argument reads the run-time size binding `D` as the callee's
            // hidden size carrier, so the body needs it captured like any other read.
            HirExpressionKind::Call(_, type_args, _, _) | HirExpressionKind::MethodCall(_, _, type_args, _, _) => {
                for type_arg in type_args {
                    if let Some(binding) = self.explicit_size_binding(*type_arg) {
                        self.capture_path(binding);
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

impl ClosureCaptureCollector<'_, '_> {
    /// The parent binding an explicit `size <name>` type argument names, or `None` for a
    /// literal size, an ordinary type argument, or a name the parent does not bind as a value.
    /// The argument reaches lowering only as its spelling, so the name is matched against the
    /// parent's named locals and inherited captures, as the monomorphizer resolves its carrier.
    fn explicit_size_binding(&self, type_arg: TypeId) -> Option<DefId> {
        let Type::Param(symbol) = self.parent.types.get(type_arg) else {
            return None;
        };
        let interner = self.parent.context.interner?;
        let radix_types::ExplicitSize::Name(name) = radix_types::parse_explicit_size(interner.resolve(*symbol))? else {
            return None;
        };
        let name = interner.lookup(name)?;
        self.parent
            .bindings
            .iter()
            .find(|(_, binding)| {
                self.parent
                    .storage
                    .locals
                    .iter()
                    .any(|local| local.id == binding.local && local.name == Some(name))
            })
            .map(|(def_id, _)| *def_id)
            .or_else(|| {
                self.parent
                    .closures
                    .captured_binding_metadata
                    .iter()
                    .find(|(_, (captured, _))| *captured == name)
                    .map(|(def_id, _)| *def_id)
            })
    }

    /// Prefer shared cells, then inherited captures, then ordinary named locals.
    ///
    /// Unknown paths can denote globals or definitions owned inside the body, so
    /// absence from parent bindings is not itself a lowering error.
    fn capture_path(&mut self, def_id: DefId) {
        if self.params.contains(&def_id) || !self.seen.insert(def_id) {
            return;
        }
        // A shared binding is captured as its cell, so the closure and the
        // enclosing scope alias one storage location.
        let capture = if let (Some(cell), Some((name, ty))) = (
            self.parent.closures.shared_cells.get(&def_id),
            self.parent.closures.captured_binding_metadata.get(&def_id),
        ) {
            Some(MirClosureCapture {
                source: def_id,
                name: *name,
                ty: *ty,
                source_place: cell.clone(),
                mode: MirCaptureMode::Shared,
            })
        } else if let (Some(source_place), Some((name, ty))) = (
            self.parent.closures.captured_bindings.get(&def_id),
            self.parent.closures.captured_binding_metadata.get(&def_id),
        ) {
            // Inherited captures already address the parent's environment. Reuse that
            // place as the source; the child's descriptor will name its own slot.
            Some(MirClosureCapture {
                source: def_id,
                name: *name,
                ty: *ty,
                source_place: source_place.clone(),
                mode: MirCaptureMode::Value,
            })
        } else {
            self.parent
                .bindings
                .get(&def_id)
                .copied()
                .and_then(|binding| {
                    let local = self
                        .parent
                        .storage
                        .locals
                        .iter()
                        .find(|local| local.id == binding.local)?;
                    let name = local.name?;
                    Some(MirClosureCapture {
                        source: def_id,
                        name,
                        ty: binding.ty,
                        source_place: MirPlace::local(binding.local),
                        mode: MirCaptureMode::Value,
                    })
                })
        };
        let Some(capture) = capture else {
            return;
        };
        let capture_ty = capture.ty.semantic_id();
        self.captures.push(capture);

        // A captured generic value can use a runtime scalar binding in its type (for example,
        // `Weights<size D>`). Capture that size local as an ordinary value too: shape lowering
        // already resolves `ScalarBinding` through `captured_bindings`, while deriving it from a
        // tensor carrier would not cover generic values whose shape is represented only by their
        // applied size argument.
        for extent_binding in runtime_scalar_bindings_in_type(self.parent.types, capture_ty) {
            self.capture_path(extent_binding);
        }
    }
}

/// Find runtime scalar locals carried by a captured semantic type, preserving type/index DAG reuse.
pub(super) fn runtime_scalar_bindings_in_type(types: &TypeTable, root: TypeId) -> Vec<DefId> {
    fn visit_index(types: &TypeTable, index: IndexId, seen: &mut FxHashSet<IndexId>, output: &mut Vec<DefId>) {
        if !seen.insert(index) {
            return;
        }
        match types.get_index(index) {
            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => output.push(*binding),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => visit_index(types, *base, seen, output),
            IndexExpr::Divide { numerator, .. } => visit_index(types, *numerator, seen, output),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                visit_index(types, *lhs, seen, output);
                visit_index(types, *rhs, seen, output);
            }
            IndexExpr::Tuple(dimensions) => {
                for dimension in dimensions {
                    visit_index(types, *dimension, seen, output);
                }
            }
            IndexExpr::Literal(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => {}
        }
    }

    fn visit_type(
        types: &TypeTable,
        ty: TypeId,
        seen_types: &mut FxHashSet<TypeId>,
        seen_indices: &mut FxHashSet<IndexId>,
        output: &mut Vec<DefId>,
    ) {
        if !seen_types.insert(ty) {
            return;
        }
        match types.get(ty) {
            Type::Field { domain, element, .. } => {
                fn visit_space(
                    types: &TypeTable,
                    space: &radix_types::SpaceRef,
                    st: &mut FxHashSet<TypeId>,
                    si: &mut FxHashSet<IndexId>,
                    out: &mut Vec<DefId>,
                ) {
                    use radix_types::SpaceRef;
                    match space {
                        SpaceRef::Named(_) => {}
                        SpaceRef::Specialize { base, args } => {
                            visit_space(types, base, st, si, out);
                            for arg in args {
                                match arg {
                                    AppliedArg::Type(id) => visit_type(types, *id, st, si, out),
                                    AppliedArg::Size(id) => visit_index(types, *id, si, out),
                                    AppliedArg::Policy(_) => {}
                                }
                            }
                        }
                        SpaceRef::Refine { base, .. } | SpaceRef::Apply { base, .. } => {
                            visit_space(types, base, st, si, out)
                        }
                        SpaceRef::Mapping { domain: left, codomain: right }
                        | SpaceRef::Binder { domain: left, body: right, .. }
                        | SpaceRef::Binary { left, right, .. }
                        | SpaceRef::Relation { left, right } => {
                            visit_space(types, left, st, si, out);
                            visit_space(types, right, st, si, out);
                        }
                    }
                }
                visit_space(types, domain, seen_types, seen_indices, output);
                visit_type(types, *element, seen_types, seen_indices, output);
            }
            Type::Array(element)
            | Type::Queue(element)
            | Type::Stack(element)
            | Type::Set(element)
            | Type::Promise(element)
            | Type::Cursor(element)
            | Type::Atomic(element)
            | Type::Complex(element)
            | Type::Option(element)
            | Type::Ref(_, element)
            | Type::RangedArray { element, .. } => {
                visit_type(types, *element, seen_types, seen_indices, output);
            }
            Type::Heap { element, capacity, .. } => {
                visit_type(types, *element, seen_types, seen_indices, output);
                if let Some(capacity) = capacity {
                    visit_index(types, *capacity, seen_indices, output);
                }
            }
            Type::BoundedArray { element, capacity }
            | Type::BoundedQueue { element, capacity }
            | Type::BoundedStack { element, capacity } => {
                visit_type(types, *element, seen_types, seen_indices, output);
                visit_index(types, *capacity, seen_indices, output);
            }
            Type::BoundedString { capacity }
            | Type::BoundedAscii { capacity }
            | Type::BoundedBytes { capacity }
            | Type::Pages { count: capacity } => {
                visit_index(types, *capacity, seen_indices, output);
            }
            Type::SymbolicFloat { sign, exp, mant } => {
                visit_index(types, *sign, seen_indices, output);
                visit_index(types, *exp, seen_indices, output);
                visit_index(types, *mant, seen_indices, output);
            }
            Type::SymbolicSigned { width } | Type::SymbolicUnsigned { width } | Type::SymbolicBits { width } => {
                visit_index(types, *width, seen_indices, output);
            }
            Type::SymbolicDecimal { width, scale } => {
                visit_index(types, *width, seen_indices, output);
                visit_index(types, *scale, seen_indices, output);
            }
            Type::Map(key, value)
            | Type::Ledger(key, value)
            | Type::PromiseFailable(key, value)
            | Type::AsyncCursor(key, value) => {
                visit_type(types, *key, seen_types, seen_indices, output);
                visit_type(types, *value, seen_types, seen_indices, output);
            }
            Type::Record(fields) => {
                for field in fields.values() {
                    visit_type(types, *field, seen_types, seen_indices, output);
                }
            }
            Type::Tensor(element, shape)
            | Type::Vector(element, shape)
            | Type::Matrix(element, shape)
            | Type::Sparse(element, shape)
            | Type::Range(element, shape) => {
                visit_type(types, *element, seen_types, seen_indices, output);
                visit_index(types, *shape, seen_indices, output);
            }
            Type::Alias(_, target) => visit_type(types, *target, seen_types, seen_indices, output),
            Type::Func(signature) => {
                for param in &signature.params {
                    visit_type(types, param.ty, seen_types, seen_indices, output);
                }
                visit_type(types, signature.ret, seen_types, seen_indices, output);
                if let Some(error) = signature.err {
                    visit_type(types, error, seen_types, seen_indices, output);
                }
            }
            Type::Applied(base, args) => {
                visit_type(types, *base, seen_types, seen_indices, output);
                for arg in args {
                    match arg {
                        AppliedArg::Type(arg_ty) => {
                            visit_type(types, *arg_ty, seen_types, seen_indices, output);
                        }
                        AppliedArg::Size(arg_index) => visit_index(types, *arg_index, seen_indices, output),
                        AppliedArg::Policy(_) => {}
                    }
                }
            }
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                for member in members {
                    visit_type(types, *member, seen_types, seen_indices, output);
                }
            }
            Type::Rational
            | Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Error => {}
        }
    }

    let mut output = Vec::new();
    visit_type(types, root, &mut FxHashSet::default(), &mut FxHashSet::default(), &mut output);
    output
}

#[cfg(test)]
#[path = "callable_test.rs"]
mod callable_test;
