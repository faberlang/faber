//! Kernel calls: refusal and dispatch decisions, dispatcher flushing, and kernel
//! trace scopes and records.

use super::{
    Host, MirFunctionId, MirKernelShaderStage, Runner, RunnerError, RunnerKernelPolicy, Span,
    Value, device_block, kernel_refused, kernel_trace,
};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Refuse execution of a function carrying the device `@ kernel`
    /// annotation under [`RunnerKernelPolicy::Refuse`]. Execute and dispatch policies pass this
    /// gate; the caller separately chooses local execution or dispatch. The
    /// annotation survives HIR→MIR as the compute shader stage; no
    /// source-name or prose matching belongs in this policy gate.
    pub(crate) fn refuse_kernel_execution(
        &self,
        function_id: MirFunctionId,
        span: Span,
    ) -> Result<(), RunnerError> {
        if self.kernel_policy != RunnerKernelPolicy::Refuse {
            return Ok(());
        }
        let function = self.function_by_id(function_id, span)?;
        if function.shader_stage == Some(MirKernelShaderStage::Compute) {
            return Err(kernel_refused(span));
        }
        Ok(())
    }

    /// Explicit compute calls dispatch under `Dispatch`; ordinary synchronous
    /// calls additionally require active eligibility permission and a guarded
    /// claim from the dispatcher over their already evaluated arguments.
    pub(crate) fn dispatches_kernel(
        &self,
        function_id: MirFunctionId,
        args: &[Value],
        span: Span,
    ) -> Result<bool, RunnerError> {
        if self.kernel_policy != RunnerKernelPolicy::Dispatch {
            return Ok(false);
        }
        let function = self.function_by_id(function_id, span)?;
        if function.shader_stage == Some(MirKernelShaderStage::Compute) {
            return Ok(true);
        }
        if function.is_async || function.is_generator || !self.eligibility_active() {
            return Ok(false);
        }
        let Some(dispatcher) = self.kernel_dispatcher.as_ref() else {
            return Ok(false);
        };
        let hook = dispatcher.clone();
        let mut dispatcher = hook.try_borrow_mut().map_err(|_| {
            RunnerError::internal(
                span,
                "kernel dispatcher is busy during the dispatch claim probe",
            )
        })?;
        Ok(dispatcher.claims_dispatch_for_call(function_id, args))
    }

    /// Delivery point (the `ad` boundary): complete device work and surface
    /// the first deferred fault. No-op without a dispatcher.
    pub(crate) fn flush_dispatcher(&mut self) -> Result<(), RunnerError> {
        let Some(dispatcher) = self.kernel_dispatcher.as_ref() else {
            return Ok(());
        };
        dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                RunnerError::internal(Span::default(), "kernel dispatcher is busy during a flush")
            })?
            .flush()
    }

    /// Delivery point (program end): flush, then release the device.
    pub(crate) fn finish_dispatcher(&mut self) -> Result<(), RunnerError> {
        let Some(dispatcher) = self.kernel_dispatcher.as_ref() else {
            return Ok(());
        };
        let mut dispatcher = dispatcher.try_borrow_mut().map_err(|_| {
            RunnerError::internal(Span::default(), "kernel dispatcher is busy during finish")
        })?;
        let finished = dispatcher.finish();
        // A recoverable error still queued at program end has no handler.
        let leftover = dispatcher.deliver_faults();
        finished?;
        if let Some(fault) = self.carried_fault.take().or(leftover?) {
            return Err(device_block::unhandled_fault_error(&fault, Span::default()));
        }
        Ok(())
    }

    /// Hand a kernel call to the dispatcher; the returned value is the call's
    /// value (`Unit` when the dispatcher returns none). `args` is mutable so
    /// the caller can write `mut` arguments back.
    pub(crate) fn dispatch_kernel_call(
        &mut self,
        function_id: MirFunctionId,
        args: &mut [Value],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let owner = self.launch_owner();
        let Some(dispatcher) = self.kernel_dispatcher.as_ref() else {
            return Err(RunnerError::internal(
                span,
                "kernel dispatch policy has no dispatcher",
            ));
        };
        // A re-entrant host access during dispatch is an error, not a panic.
        let mut dispatcher = dispatcher.try_borrow_mut().map_err(|_| {
            RunnerError::internal(span, "kernel dispatcher is busy during a dispatch")
        })?;
        dispatcher.set_launch_owner(owner);
        // Count every dispatched call, tracing on or off, so a fault can name its source-level
        // position. The tag is one-shot: clear it before returning, including on error, or a
        // later direct bridge dispatch would inherit a stale ordinal.
        self.kernel_call_ordinal += 1;
        dispatcher.set_call_ordinal(Some(self.kernel_call_ordinal));
        let result = dispatcher.dispatch(function_id, args, span);
        dispatcher.set_call_ordinal(None);
        Ok(result?.unwrap_or(Value::Unit))
    }

    /// Whether tracing selects this call: explicit compute-stage metadata always qualifies, while
    /// a caller-supplied inferred candidate also needs active eligibility permission. The caller
    /// uses `kernel_trace_depth` to suppress records nested inside another selected scope. This
    /// selection does not ask whether a dispatcher claims the function or actually dispatches it.
    pub(crate) fn kernel_trace_scope(
        &self,
        function_id: MirFunctionId,
        span: Span,
    ) -> Result<bool, RunnerError> {
        if self.kernel_trace.is_none() {
            return Ok(false);
        }
        Ok(self.function_by_id(function_id, span)?.shader_stage
            == Some(MirKernelShaderStage::Compute)
            || (self.eligibility_active() && self.inferred_trace_candidates.contains(&function_id)))
    }

    /// Append one post-call snapshot of direct tensor arguments, a direct tensor return, and a
    /// supported scalar return. Roles describe parameter modes, not pre-call versus post-call
    /// images; composites are not traversed. Tensor capture can synchronize resident backing
    /// storage and fail before a record is appended. `physical_stages: None` means no dispatcher
    /// stage count was supplied, including all locally interpreted calls.
    pub(crate) fn record_kernel_call(
        &mut self,
        function_id: MirFunctionId,
        roles: &[kernel_trace::TraceRole],
        args: &[Value],
        returned: &Value,
        physical_stages: Option<u32>,
        span: Span,
    ) -> Result<(), RunnerError> {
        let mut tensors = Vec::new();
        for (position, (arg, role)) in args.iter().zip(roles).enumerate() {
            if let Value::Tensor(tensor) = arg {
                tensors.push(kernel_trace::traced_tensor(
                    &format!("arg{position}"),
                    *role,
                    &tensor.borrow(),
                )?);
            }
        }
        if let Value::Tensor(tensor) = returned {
            tensors.push(kernel_trace::traced_tensor(
                "return",
                kernel_trace::TraceRole::Return,
                &tensor.borrow(),
            )?);
        }
        let entry = radix_mir::names::kernel_entry_name(
            self.function_by_id(function_id, span)?,
            self.interner,
        );
        if let Some(trace) = self.kernel_trace.as_mut() {
            trace.push(kernel_trace::KernelTraceRecord {
                index: trace.len() + 1,
                function: function_id.0,
                entry,
                physical_stages,
                tensors,
                result: kernel_trace::traced_result(returned),
            });
        }
        Ok(())
    }
}
