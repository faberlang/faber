//! Calls: invocation, callee and definition resolution, and routing runtime failures to
//! a function's alternate exit.

use super::{
    CallOutcome, DefId, Host, MAX_CALL_DEPTH, MirBlockId, MirCallee, MirFunctionId,
    MirKernelShaderStage, MirLocalId, MirOperand, MirParamMode, MirPlace, MirPlaceBase,
    NATIVE_STACK_RED_ZONE, NATIVE_STACK_SEGMENT, PlaceAlias, Primitive,
    RUNNER_ISSUE_CALL_DEPTH_EXCEEDED, Rc, Runner, RunnerError, RunnerKernelPolicy, Span,
    StatementOutcome, Type, Value, database_fault_args, failure_channel_value, fault_record_args,
    kernel_trace, round_f64_to_f32, write_slot,
};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Convert a recoverable runtime diagnostic into this function's declared alternate exit.
    /// Text-compatible channels receive text; dynamic fault channels can receive structured
    /// leaf/database facts. No channel leaves the original error fatal; an incompatible channel
    /// is an internal error. Success pops the frame and forbids the caller's destination write.
    pub(crate) fn run_kernel_prelaunch(
        &mut self,
        function: MirFunctionId,
        arg_values: &[Value],
        span: Span,
    ) -> Result<Option<CallOutcome>, RunnerError> {
        let Some(prelaunch_id) = self
            .kernel_dispatcher
            .as_ref()
            .and_then(|dispatcher| dispatcher.borrow().prelaunch_check(function))
        else {
            return Ok(None);
        };
        let params: Vec<MirLocalId> = self
            .function_by_id(prelaunch_id, span)?
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .map(|param| param.local)
            .collect();
        if params.len() != arg_values.len() {
            return Err(RunnerError::internal(
                span,
                "kernel prelaunch argument count mismatch",
            ));
        }
        let locals = params.into_iter().zip(arg_values.iter().cloned()).collect();
        match self.call_with_locals(prelaunch_id, locals)? {
            CallOutcome::Ok(_) => Ok(None),
            outcome @ CallOutcome::Err(_) => Ok(Some(outcome)),
        }
    }

    pub(crate) fn propagate_runtime_failure(
        &mut self,
        error: RunnerError,
    ) -> Result<StatementOutcome, RunnerError> {
        let Some(frame) = self.frames.last() else {
            return Err(error);
        };
        let function = self.function_by_id(frame.function, error.span)?;
        let Some(error_ty) = function.error_ty else {
            return Err(error);
        };
        // A leaf failure carries `fault_kind`: its payload is the two-entry
        // fault record, which also crosses into the dynamic `valor` carrier.
        // Built-in traps can instead carry a validated enum variant. Other
        // failures keep their text/ignotum alternate exit.
        let fault = fault_record_args(&error);
        let database_fault = database_fault_args(&error);
        let builtin_fault =
            error.arg("fault_family").is_some() && error.arg("fault_variant").is_some();
        let accepts_payload =
            if builtin_fault && matches!(self.types.get(error_ty.semantic_id()), Type::Enum(_)) {
                true
            } else if fault.is_some() || database_fault.is_some() {
                matches!(
                    self.types.get(error_ty.semantic_id()),
                    Type::Primitive(Primitive::String | Primitive::Unknown | Primitive::Value)
                )
            } else {
                matches!(
                    self.types.get(error_ty.semantic_id()),
                    Type::Primitive(Primitive::String | Primitive::Unknown)
                )
            };
        if !accepts_payload {
            return Err(RunnerError::internal(
                error.span,
                "recoverable runtime failure requires text-compatible alternate-exit type",
            ));
        }

        // The channel decides the payload shape: an enum carries a built-in
        // fault, ignotum/value carries structured records, and text carries prose.
        let primitive = match self.types.get(error_ty.semantic_id()) {
            Type::Primitive(primitive) => *primitive,
            _ => Primitive::String,
        };

        let value = if let Type::Enum(def) = self.types.get(error_ty.semantic_id()) {
            super::builtin_fault_value(self.context, self.interner, *def, &error).ok_or_else(
                || RunnerError::internal(error.span, "invalid built-in fault carrier schema"),
            )?
        } else {
            failure_channel_value(primitive, fault, database_fault, error.message)
        };
        self.return_value = None;
        self.return_error = Some(value);
        self.pop_frame();
        Ok(StatementOutcome::FrameReturned)
    }

    /// Verify that skipping a shape-guarded call can legally deliver text to both its declared
    /// error channel and the caller's unprojected error slot. Missing/mismatched metadata is not
    /// repaired by inventing a channel; unresolved callees still return runner errors.
    pub(crate) fn shape_failure_try_call_route_is_textus_compatible(
        &mut self,
        callee: &MirCallee,
        error_place: &MirPlace,
        span: Span,
    ) -> Result<bool, RunnerError> {
        let callee_id = match callee {
            MirCallee::Value(operand) => match self.eval_operand(operand, span)? {
                Value::Function(id) | Value::Closure(id, _, _) => id,
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        "call callee is not a function value",
                    ));
                }
            },
            _ => self.resolve_callee(callee, span)?,
        };
        let Some(callee_error_ty) = self.function_by_id(callee_id, span)?.error_ty else {
            return Ok(false);
        };
        if !matches!(
            self.types.get(callee_error_ty.semantic_id()),
            Type::Primitive(Primitive::String | Primitive::Unknown)
        ) || !error_place.projections.is_empty()
        {
            return Ok(false);
        }

        let Some(frame) = self.frames.last() else {
            return Err(RunnerError::internal(span, "no active frame"));
        };
        let error_place_ty = match &error_place.base {
            MirPlaceBase::Local(id) => frame.slots.local_ty(*id),
            MirPlaceBase::Temp(id) => frame.slots.temp_ty(*id),
        };
        Ok(error_place_ty.is_some_and(|ty| {
            matches!(
                self.types.get(ty),
                Type::Primitive(Primitive::String | Primitive::Unknown)
            )
        }))
    }

    /// Resolve a callee/environment, evaluate arguments in order, and preserve its normal versus
    /// alternate return. This is the nested-call policy/arity boundary, distinct from root setup.
    /// Unprojected mutable arguments alias live caller bases; projected ones copy in and schedule
    /// write-back on normal return. Dispatch uses the same argument modes but writes modified
    /// arguments back directly. Local recursion checks active depth before growing native stack.
    /// Errors escape through `RunnerError`, not the language-level alternate payload.
    pub(crate) fn invoke_call(
        &mut self,
        callee: &MirCallee,
        args: &[MirOperand],
        span: Span,
    ) -> Result<CallOutcome, RunnerError> {
        self.invoke_call_with_values(callee, args, None, span)
    }

    /// Invoke using previously evaluated argument values when supplied. The original
    /// operands still describe mutable places for aliasing and write-back.
    ///
    /// This is not yet used by host lane dispatch: projected capture addresses must
    /// first be fixed for the lifetime of a launch.
    pub(crate) fn invoke_call_with_values(
        &mut self,
        callee: &MirCallee,
        args: &[MirOperand],
        values: Option<Vec<Value>>,
        span: Span,
    ) -> Result<CallOutcome, RunnerError> {
        let (func_id, closure_environment) = match callee {
            MirCallee::Closure(closure) => {
                let Some(environment) = self
                    .context
                    .closure_environments
                    .get(&closure.environment_id)
                else {
                    return Err(RunnerError::internal(
                        span,
                        "closure callee metadata is missing",
                    ));
                };
                if environment.function != closure.function {
                    return Err(RunnerError::internal(
                        span,
                        "closure callee function mismatch",
                    ));
                }
                let value = self.eval_operand(&closure.environment, span)?;
                (
                    closure.function,
                    Some((environment.environment_local, value)),
                )
            }
            MirCallee::Value(operand) => match self.eval_operand(operand, span)? {
                Value::Cursor(cursor) => {
                    return Ok(match cursor.take_raised() {
                        Some(raised) => CallOutcome::Err(raised),
                        None => CallOutcome::Ok(Value::Unit),
                    });
                }
                Value::Function(id) => (id, None),
                Value::Closure(function, environment_id, value) => {
                    let Some(environment) = self.context.closure_environments.get(&environment_id)
                    else {
                        return Err(RunnerError::internal(
                            span,
                            "closure value metadata is missing",
                        ));
                    };
                    if environment.function != function {
                        return Err(RunnerError::internal(
                            span,
                            "closure value function mismatch",
                        ));
                    }
                    (function, Some((environment.environment_local, *value)))
                }
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        "call callee is not a function value",
                    ));
                }
            },
            _ => (self.resolve_callee(callee, span)?, None),
        };
        self.refuse_kernel_execution(func_id, span)?;
        let function = self.function_by_id(func_id, span)?;
        let explicit_dispatch = self.kernel_policy == RunnerKernelPolicy::Dispatch
            && function.shader_stage == Some(MirKernelShaderStage::Compute);
        // The run-tier's sequential observation executes a directly called
        // compute kernel once at global lane zero. Device-block calls still need
        // a dispatcher and retain the ordinary arity check.
        let local_kernel_execution = self.kernel_policy == RunnerKernelPolicy::Execute
            && function.shader_stage == Some(MirKernelShaderStage::Compute)
            && self.launch_owner().is_none()
            && !self.eligibility_active();
        let lane_locals: Vec<MirLocalId> = if local_kernel_execution {
            function
                .params
                .iter()
                .filter(|param| param.mode == MirParamMode::Lane)
                .map(|param| param.local)
                .collect()
        } else {
            Vec::new()
        };
        let skip_lane_args = explicit_dispatch || !lane_locals.is_empty();
        let kernel_scope = self.kernel_trace_scope(func_id, span)?;
        let traced = kernel_scope && self.kernel_trace_depth == 0;
        // Calls need parameter identities/modes, not a deep clone of the function body.
        let param_modes: Rc<[(MirLocalId, MirParamMode)]> =
            if !skip_lane_args && let Some(slots) = self.prepared.slot_types.get(&func_id) {
                Rc::clone(&slots.params)
            } else {
                function
                    .params
                    .iter()
                    .map(|param| (param.local, param.mode))
                    // Lane inputs are supplied by dispatch or, for a direct
                    // sequential observation, seeded at global lane zero.
                    .filter(|(_, mode)| !(skip_lane_args && *mode == MirParamMode::Lane))
                    .collect()
            };
        let arg_values = match values {
            Some(values) if values.len() == args.len() => values,
            Some(_) => return Err(RunnerError::internal(span, "call argument count mismatch")),
            None => args
                .iter()
                .map(|arg| self.eval_operand(arg, span))
                .collect::<Result<Vec<_>, _>>()?,
        };
        if param_modes.len() != arg_values.len() {
            return Err(RunnerError::internal(span, "call argument count mismatch"));
        }
        for ((_, mode), operand) in param_modes.iter().zip(args) {
            if *mode == MirParamMode::MutRef && !matches!(operand, MirOperand::Place(_)) {
                return Err(RunnerError::internal(
                    span,
                    "mutable parameter requires a place argument",
                ));
            }
        }
        let dispatched = self.dispatches_kernel(func_id, &arg_values, span)?;
        let trace_roles = traced.then(|| {
            param_modes
                .iter()
                .map(|(_, mode)| {
                    if *mode == MirParamMode::MutRef {
                        kernel_trace::TraceRole::Output
                    } else {
                        kernel_trace::TraceRole::Input
                    }
                })
                .collect::<Vec<_>>()
        });
        if dispatched {
            if let Some(outcome) = self.run_kernel_prelaunch(func_id, &arg_values, span)? {
                return Ok(outcome);
            }
            self.count_designated_entry(func_id);
            let mut arg_values = arg_values;
            let owner = self.launch_owner();
            let value = self.dispatch_kernel_call(func_id, &mut arg_values, span)?;
            if let Some(roles) = &trace_roles {
                let stages = self
                    .kernel_dispatcher
                    .as_ref()
                    .and_then(kernel_trace::last_call_stages);
                self.record_kernel_call(func_id, roles, &arg_values, &value, stages, span)?;
            }
            // `mut` write-back through the existing param-mode path: the
            // dispatcher's final argument value lands in the caller's place.
            for (((_, mode), operand), arg) in param_modes.iter().zip(args).zip(arg_values) {
                if *mode == MirParamMode::MutRef
                    && let MirOperand::Place(place) = operand
                {
                    self.write_place(place, arg, span)?;
                }
            }
            // A failable kernel under an omnia block is queued (its error
            // arrives at a delivery point); anywhere else the call waits.
            if self.function_by_id(func_id, span)?.error_ty.is_some() && !self.top_block_is_omnia()
            {
                self.flush_dispatcher()?;
                if let Some(fault) = self.take_dispatcher_fault(span)? {
                    if fault.owner == owner {
                        return Ok(CallOutcome::Err(Value::Str(fault.text.into())));
                    }
                    // An earlier launch of an outer block failed first: it
                    // unwinds to that block at the next delivery point.
                    self.carried_fault = Some(fault);
                }
            }
            return Ok(CallOutcome::Ok(value));
        }

        let depth = self.frames.len();
        if depth >= MAX_CALL_DEPTH {
            return Err(RunnerError::internal_with_issue(
                span,
                format!("call depth limit of {MAX_CALL_DEPTH} exceeded"),
                RUNNER_ISSUE_CALL_DEPTH_EXCEEDED,
            ));
        }
        self.return_value = None;
        self.return_error = None;
        let locals_buf = self.slot_pool.pop().unwrap_or_default();
        let temps_buf = self.slot_pool.pop().unwrap_or_default();
        let frame = self.new_frame_from(func_id, MirBlockId(0), locals_buf, temps_buf);
        self.resume_frame(frame);
        // The executed kernel's tensors are shared (`Rc`), so the arguments
        // evaluated here still see the body's writes after it returns.
        let trace_args = trace_roles.is_some().then(|| arg_values.clone());
        let callee_slots = self.prepared.slot_types.get(&func_id);
        let mut mut_writebacks: Vec<(usize, MirPlace, MirLocalId)> = Vec::new();
        if let Some(frame) = self.frames.last_mut() {
            if let Some((local, value)) = closure_environment {
                write_slot(&mut frame.locals, local.0 as usize, value, span, "local")?;
            }
            for local in &lane_locals {
                write_slot(
                    &mut frame.locals,
                    local.0 as usize,
                    Value::Int(0),
                    span,
                    "local",
                )?;
            }
            for ((local, mode), (arg, operand)) in param_modes
                .iter()
                .copied()
                .zip(arg_values.into_iter().zip(args))
            {
                // A mutable reference is a borrow contract, not a scalar copy. Keep a
                // direct place alias while the caller frame is live; all
                // other modes retain the existing value transfer behavior.
                if mode == MirParamMode::MutRef
                    && depth > 0
                    && let MirOperand::Place(place) = operand
                    && place.projections.is_empty()
                {
                    frame.aliases.insert(
                        local,
                        PlaceAlias {
                            frame: depth - 1,
                            base: place.base.clone(),
                        },
                    );
                } else {
                    // Binding is a store into the parameter cell: a float
                    // bound to a bare `f32` parameter rounds to binary32, and
                    // a register-class argument is copied, so the callee's lane writes
                    // stay local unless the parameter aliases caller storage.
                    let arg = match arg {
                        Value::Float(v)
                            if callee_slots.is_some_and(|slots| slots.local_is_f32(local)) =>
                        {
                            // A bare f32 parameter must round to binary32.
                            Value::Float(f64::from(round_f64_to_f32(v)))
                        }
                        other => other.copied_register_class(),
                    };
                    write_slot(&mut frame.locals, local.0 as usize, arg, span, "local")?;
                    // A projected `mut` place cannot take the alias branch
                    // (the alias carries the base only), so the value was
                    // copied in; schedule the write-back at return instead
                    // of silently dropping the callee's rebind.
                    if mode == MirParamMode::MutRef
                        && depth > 0
                        && let MirOperand::Place(place) = operand
                    {
                        mut_writebacks.push((depth - 1, place.clone(), local));
                    }
                }
            }
            frame.mut_writebacks = mut_writebacks;
        }
        if kernel_scope {
            self.kernel_trace_depth += 1;
        }
        stacker::maybe_grow(NATIVE_STACK_RED_ZONE, NATIVE_STACK_SEGMENT, || {
            self.run_until_depth(depth);
        });
        if kernel_scope {
            self.kernel_trace_depth -= 1;
        }
        if let Some(error) = self.errors.pop() {
            while self.frames.len() > depth {
                self.pop_frame();
            }
            return Err(error);
        }
        while self.frames.len() > depth {
            self.pop_frame();
        }
        if let Some(error_value) = self.return_error.take() {
            return Ok(CallOutcome::Err(error_value));
        }
        let returned = self.return_value.take().unwrap_or(Value::Unit);
        if let (Some(roles), Some(args)) = (&trace_roles, &trace_args) {
            self.record_kernel_call(func_id, roles, args, &returned, None, span)?;
        }
        Ok(CallOutcome::Ok(returned))
    }

    /// Resolve a direct/definition/value function identity without binding a closure environment.
    /// Closure-valued operands need `invoke_call`'s richer path; a non-function value is refused.
    pub(crate) fn resolve_callee(
        &mut self,
        callee: &MirCallee,
        span: Span,
    ) -> Result<MirFunctionId, RunnerError> {
        match callee {
            MirCallee::Function(id) => Ok(*id),
            MirCallee::Definition { source: def_id, .. } => self.resolve_definition(*def_id, span),
            MirCallee::Closure(closure) => Ok(closure.function),
            MirCallee::Value(operand) => match self.eval_operand(operand, span)? {
                Value::Function(id) => Ok(id),
                _ => Err(RunnerError::internal(
                    span,
                    "call callee is not a function value",
                )),
            },
        }
    }

    /// Map a source definition through the prepared program index; absent definitions are errors.
    pub(crate) fn resolve_definition(
        &self,
        def_id: DefId,
        span: Span,
    ) -> Result<MirFunctionId, RunnerError> {
        self.prepared
            .def_to_function
            .get(&def_id)
            .copied()
            .ok_or_else(|| {
                RunnerError::internal(span, format!("missing MIR function for def#{def_id:?}"))
            })
    }
}
