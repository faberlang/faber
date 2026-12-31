//! Direct, indirect and failable calls, device dispatch, runtime intrinsics, and call ABI helpers.

use super::{
    AbiParam, Decline, FuncId, FunctionLower, InstBuilder, IntCC, Linkage, Lowered, MemFlagsData,
    MemberTest, MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirEdgePolicy, MirFunction,
    MirFunctionId, MirHostLaneCaptureMode, MirHostLaneLaunch, MirIntrinsic, MirLiftOp, MirLocalId,
    MirOperand, MirParamMode, MirPlace, MirPlaceBase, MirProviderKind, MirRuntimeCall, MirSermoOp,
    MirStatementKind, MirTerminatorKind, MirType, Module, ModuleState, NumericWidth, Rep,
    SemanticMutability, Signature, Slot, StackSlot, StackSlotData, StackSlotKind, TryCallInfo,
    TryTarget, Type, TypeTable, Value, abi, cranelift_error, member_tests, rep_of, resolve,
    trap_text, types,
};
use cranelift_codegen::ir::FuncRef;

#[derive(Clone, Copy)]
struct DeviceTryCall<'a> {
    destination: Option<&'a MirPlace>,
    id: MirFunctionId,
    args: &'a [MirOperand],
    ok_block: MirBlockId,
    error_place: &'a MirPlace,
    error_block: MirBlockId,
    result_rep: Rep,
    error_rep: Rep,
}

/// Mutable address passing requires a supported non-unit carrier.
pub(super) fn pointer_rep(table: &TypeTable, ty: MirType) -> bool {
    rep_of(table, ty).is_ok_and(|rep| rep != Rep::Unit)
}
/// Non-generator mutable parameters use copy-in/copy-out addresses.
pub(super) fn pointer_param(table: &TypeTable, function: &MirFunction, index: usize) -> bool {
    !function.is_generator
        && function
            .params
            .get(index)
            .is_some_and(|param| param.mode == MirParamMode::MutRef && pointer_rep(table, param.ty))
}
/// Whole-local writes cannot use handle-only reference passing.
fn rebinds_local(function: &MirFunction, id: MirLocalId) -> bool {
    let whole = |place: &MirPlace| {
        place.projections.is_empty()
            && matches!(place.base, MirPlaceBase::Local(found) if found == id)
    };
    function.blocks.iter().any(|block| {
        block
            .statements
            .iter()
            .any(|statement| match &statement.kind {
                MirStatementKind::Assign { place, .. } => whole(place),
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => {
                    destination.as_ref().is_some_and(whole)
                }
                MirStatementKind::Construct { destination, .. } => whole(destination),
            })
            || match &block.terminator.kind {
                MirTerminatorKind::TryCall {
                    destination,
                    error_place,
                    ..
                } => destination.as_ref().is_some_and(whole) || whole(error_place),
                _ => false,
            }
    })
}

/// Whether a function hands the whole local to another call, whose own copy-back then
/// stores into it. Reads, member projections and in-place handle mutations keep the
/// held member; a closure captures a parameter only as a copied value, so captures
/// stay outside this predicate too.
fn forwards_whole_local(function: &MirFunction, id: MirLocalId) -> bool {
    let whole = |operand: &MirOperand| {
        matches!(
            operand,
            MirOperand::Place(place)
                if place.projections.is_empty()
                    && matches!(place.base, MirPlaceBase::Local(found) if found == id)
        )
    };
    function.blocks.iter().any(|block| {
        block
            .statements
            .iter()
            .any(|statement| match &statement.kind {
                MirStatementKind::Call { args, .. } => args.iter().any(&whole),
                _ => false,
            })
            || match &block.terminator.kind {
                MirTerminatorKind::TryCall { args, .. } => args.iter().any(&whole),
                _ => false,
            }
    })
}

impl ModuleState<'_> {
    /// Optional metadata overrides the declared parameter type.
    pub(super) fn param_type(
        &self,
        function: MirFunctionId,
        index: usize,
        declared: MirType,
    ) -> MirType {
        self.input
            .structs
            .optional_params
            .get(&(function, index))
            .copied()
            .unwrap_or(declared)
    }

    /// Arena/collector/environment precede parameters; failable returns are status/result/error
    /// bits. Refuse unsupported modes/omissions.
    pub(super) fn signature_for(&self, function: &MirFunction) -> Lowered<Signature> {
        let mut signature = self.module.make_signature();
        signature.params.push(AbiParam::new(self.pointer));
        if function.is_generator {
            signature.params.push(AbiParam::new(types::I64));
        }
        if self.closure_environment(function.id).is_some() {
            signature.params.push(AbiParam::new(types::I64));
        }
        for (index, param) in function.params.iter().enumerate() {
            // An optional parameter crosses as its box (the override type); a by-address slot
            // would need the caller's place to hold a box too, which no caller provides.
            if self
                .input
                .structs
                .optional_params
                .contains_key(&(function.id, index))
                && pointer_param(self.input.types, function, index)
            {
                return Err(crate::lower::decline_not_yet!(
                    "optional_parameter_omission",
                    "optional parameter omission"
                ));
            }
            if !matches!(
                param.mode,
                MirParamMode::Owned | MirParamMode::Ref | MirParamMode::MutRef | MirParamMode::Move
            ) || (matches!(param.mode, MirParamMode::Ref | MirParamMode::MutRef)
                && !pointer_param(self.input.types, function, index)
                && rebinds_local(function, param.local))
            {
                return Err(crate::lower::decline_not_yet!(
                    "reference_parameter_mode_of_f",
                    format!(
                        "reference parameter {index} mode {:?} of f{}",
                        param.mode, function.id.0
                    )
                ));
            }
            let rep = super::direct_param_rep(
                self.input.types,
                param.mode,
                self.param_type(function.id, index, param.ty),
                self.opaque_maps_safe,
            )?;
            // A unit parameter has no carrier: it is erased from the host ABI, exactly as a
            // unit return is, and callers omit its argument. The local keeps a dummy slot.
            let Some(cl) = rep.cl_type() else {
                continue;
            };
            if pointer_param(self.input.types, function, index) {
                signature.params.push(AbiParam::new(types::I64));
            } else {
                signature.params.push(AbiParam::new(cl));
                if rep == Rep::ByteRef {
                    signature.params.push(AbiParam::new(types::I64));
                }
            }
        }
        let rep = rep_of(self.input.types, function.return_ty)?;
        if function.is_generator {
            if let Some(error_ty) = function.error_ty {
                rep_of(self.input.types, error_ty)?;
                signature.returns.push(AbiParam::new(types::I8));
                signature.returns.push(AbiParam::new(types::I64));
            }
            return Ok(signature);
        }
        if function.error_ty.is_some() {
            signature.returns.push(AbiParam::new(types::I8));
        }
        if super::wide_limbs::is_wide_rep(rep) {
            // Wide fixed-width returns use a caller-owned stack slot pointer appended after user
            // parameters (sret), avoiding arena allocation on function return.
            signature.params.push(AbiParam::new(self.pointer));
        } else if let Some(cl) = rep.cl_type() {
            signature.returns.push(AbiParam::new(cl));
            if rep == Rep::ByteRef {
                signature.returns.push(AbiParam::new(types::I64));
            }
        }
        if let Some(error_ty) = function.error_ty {
            if rep_of(self.input.types, error_ty)? == Rep::ByteRef {
                return Err(Decline::new("byte-list carrier error payload"));
            }
            signature.returns.push(AbiParam::new(types::I64));
        }
        Ok(signature)
    }

    /// Fingerprint the actual native signature and the conventions that interpret
    /// its carriers. The same target and compiler version must produce both sides.
    pub(super) fn binding_signature(&self, function: &MirFunction) -> Lowered<String> {
        let signature = self.signature_for(function)?;
        let mut fingerprint = format!(
            "clif-v1|{signature:?}|generator={}|closure={}|arena={}|opaque_maps={}|pattern_return={}|return={:?}|error={:?}",
            function.is_generator,
            self.closure_environment(function.id).is_some(),
            function.is_arena,
            self.opaque_maps_safe,
            self.patterns.returns(function.id),
            rep_of(self.input.types, function.return_ty)?,
            function
                .error_ty
                .map(|ty| rep_of(self.input.types, ty))
                .transpose()?,
        );
        for (index, param) in function.params.iter().enumerate() {
            let rep = super::direct_param_rep(
                self.input.types,
                param.mode,
                self.param_type(function.id, index, param.ty),
                self.opaque_maps_safe,
            )?;
            fingerprint.push_str(&format!(
                "|{:?}:{rep:?}:pointer={}:pattern={}",
                param.mode,
                pointer_param(self.input.types, function, index),
                self.patterns.param(function.id, index),
            ));
        }
        Ok(fingerprint)
    }

    /// Declare/queue once so recursive calls resolve before definitions.
    pub(super) fn function_id(&mut self, id: MirFunctionId) -> Lowered<FuncId> {
        if let Some(found) = self.functions.get(&id) {
            return Ok(*found);
        }
        // A dispatch target has no host body to declare; calls to it route through the
        // bridge before ever reaching here, so arriving means a non-call reference
        // (a function constant or the entry) tried to make the device body a host value.
        if self.device_target(id) {
            return Err(crate::lower::decline_not_yet!(
                "device_function_as_host_value",
                "device function as host value"
            ));
        }
        let function = self
            .input
            .program
            .indexed_function(&self.function_index, id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        let signature = self.signature_for(function)?;
        let binding = self.input.structs.clif_bindings.get(&id);
        let (name, linkage, define) = match binding {
            Some(super::ClifBinding::Import(name)) => (name.clone(), Linkage::Import, false),
            Some(super::ClifBinding::Export(name)) => (name.clone(), Linkage::Export, true),
            Some(super::ClifBinding::Archive {
                symbol,
                signature: expected,
            }) if self.binding_signature(function)? == *expected => {
                (symbol.clone(), Linkage::Import, false)
            }
            Some(super::ClifBinding::Archive { .. }) => {
                (format!("faber_clif_fn_{}", id.0), Linkage::Local, true)
            }
            None => (format!("faber_clif_fn_{}", id.0), Linkage::Local, true),
        };
        let func_id = self
            .module
            .declare_function(&name, linkage, &signature)
            .map_err(cranelift_error)?;
        self.functions.insert(id, func_id);
        if define {
            self.pending.push(id);
        }
        Ok(func_id)
    }
}

impl FunctionLower<'_, '_> {
    /// Resolve direct/closure/unique definition or function-value calls; ordinary direct calls
    /// refuse failable/generator targets. Copy mutable arguments back.
    pub(super) fn call(
        &mut self,
        destination: Option<&MirPlace>,
        callee: &MirCallee,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let mut environment = None;
        let id = match callee {
            MirCallee::Function(id) => *id,
            MirCallee::Definition { source, type_args } if type_args.is_empty() => {
                let mut matches = self
                    .state
                    .input
                    .program
                    .functions
                    .iter()
                    .filter(|function| function.source == Some(*source));
                match (matches.next(), matches.next()) {
                    (Some(function), None) => function.id,
                    _ => return Err(Decline::new("ambiguous definition call")),
                }
            }
            MirCallee::Value(operand) => {
                return self.indirect_call(destination, operand, args);
            }
            MirCallee::Closure(closure) => {
                let (record, rep) = self.scalar(&closure.environment)?;
                if rep != Rep::Record {
                    return Err(Decline::new("closure environment representation"));
                }
                environment = Some(record);
                closure.function
            }
            MirCallee::Definition { .. } => {
                return Err(crate::lower::decline_not_yet!(
                    "indirect_call",
                    "indirect call"
                ));
            }
        };
        // Dispatch targets route through the device-session bridge, never a local body.
        if self.state.device_target(id) {
            return self.device_call(destination, id, args);
        }
        let reference = self.function_ref(id)?;
        let (params, result_rep, result_ty): (Vec<Rep>, Rep, MirType) = {
            let callee = self
                .state
                .input
                .program
                .functions
                .iter()
                .find(|function| function.id == id)
                .ok_or_else(|| Decline::new("unknown callee"))?;
            let params = callee
                .params
                .iter()
                .enumerate()
                .map(|(index, param)| {
                    super::direct_param_rep(
                        self.state.input.types,
                        param.mode,
                        self.state.param_type(id, index, param.ty),
                        self.state.opaque_maps_safe,
                    )
                })
                .collect::<Lowered<_>>()?;
            (
                params,
                rep_of(self.state.input.types, callee.return_ty)?,
                callee.return_ty,
            )
        };
        if self
            .state
            .input
            .program
            .functions
            .iter()
            .any(|function| function.id == id && function.error_ty.is_some())
        {
            return Err(Decline::new("failable call outside a try"));
        }
        if self
            .state
            .input
            .program
            .functions
            .iter()
            .any(|function| function.id == id && function.is_generator)
        {
            return Err(crate::lower::decline_not_yet!(
                "direct_call_of_a_generator",
                "direct call of a generator"
            ));
        }
        if let Some(destination) = destination
            && self.state.patterns.returns(id)
            && !self
                .int_carriers
                .is_pattern_slot(Self::base_slot(destination))
        {
            return Err(Decline::new("u64 call result without exact flow"));
        }
        let mut values = Vec::with_capacity(args.len() + 3);
        values.push(self.abi.arena());
        values.extend(environment);
        let by_address = self.address_flags(id);
        let returns = self.call_arguments(&by_address, args, &params, Some(id), &mut values)?;
        let wide_sret = super::wide_limbs::wide_rep_bits(result_rep).map(|bits| {
            let sret = match destination {
                Some(dest) => self.wide_dest_stack_addr(dest, bits),
                None => self.alloc_wide_stack_slot(bits),
            };
            values.push(sret);
            sret
        });
        self.publish_tensors();
        let call = self.builder.ins().call(reference, &values);
        let results = self.builder.inst_results(call).to_vec();
        self.read_back_arguments(args, &returns)?;
        if result_rep == Rep::ByteRef {
            if let Some(destination) = destination {
                let [kind, handle] = results.as_slice() else {
                    return Err(Decline::new("byte-list carrier call result"));
                };
                self.define_byte_ref_result(destination, *kind, *handle)?;
            }
            return Ok(());
        }
        if let Some(destination) = destination
            && let Some(result) = wide_sret.or_else(|| results.first().copied())
        {
            // WHY: MIR widens implicitly by slot type; a `T` result stored in a `T ∪ none` slot
            // must be boxed here, as indirect and failable calls already do.
            let target_ty = self.place_type(destination)?;
            let (variable, slot_rep) = self.place_slot(destination)?;
            let result =
                self.coerce_json_call_result(result, result_rep, slot_rep, result_ty, target_ty)?;
            let result = self.pattern_result(destination, result);
            let result = self.copy_wide_into_place(destination, result, slot_rep)?;
            self.define_slot(variable, result);
        }
        Ok(())
    }

    /// Call a statically resolved infallible function and return its value in SSA form.
    ///
    /// Optional-chain method links use this path while they are already inside the
    /// present-base branch. Failable and generator calls still require their statement-level
    /// control-flow forms, and callable values use `indirect_call_value` instead.
    pub(super) fn direct_call_value(
        &mut self,
        callee: &MirCallee,
        args: &[MirOperand],
    ) -> Lowered<Option<(Value, Rep)>> {
        let id = match callee {
            MirCallee::Function(id) => *id,
            MirCallee::Definition { source, type_args } if type_args.is_empty() => {
                let mut matches = self
                    .state
                    .input
                    .program
                    .functions
                    .iter()
                    .filter(|function| function.source == Some(*source));
                match (matches.next(), matches.next()) {
                    (Some(function), None) => function.id,
                    _ => return Err(Decline::new("ambiguous definition call")),
                }
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "optional_chain_direct_call",
                    "optional chain direct call"
                ));
            }
        };
        let function = self
            .state
            .input
            .program
            .indexed_function(&self.state.function_index, id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        if function.error_ty.is_some() {
            return Err(Decline::new("failable call outside a try"));
        }
        if function.is_generator {
            return Err(crate::lower::decline_not_yet!(
                "direct_call_of_a_generator",
                "direct call of a generator"
            ));
        }
        let params: Vec<Rep> = function
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                super::direct_param_rep(
                    self.state.input.types,
                    param.mode,
                    self.state.param_type(id, index, param.ty),
                    self.state.opaque_maps_safe,
                )
            })
            .collect::<Lowered<_>>()?;
        let result_rep = rep_of(self.state.input.types, function.return_ty)?;
        let reference = self.function_ref(id)?;
        let mut values = Vec::with_capacity(args.len() + 3);
        values.push(self.abi.arena());
        let by_address = self.address_flags(id);
        let returns = self.call_arguments(&by_address, args, &params, Some(id), &mut values)?;
        let wide_sret = super::wide_limbs::wide_rep_bits(result_rep).map(|bits| {
            let sret = self.alloc_wide_stack_slot(bits);
            values.push(sret);
            sret
        });
        self.publish_tensors();
        let call = self.builder.ins().call(reference, &values);
        let results = self.builder.inst_results(call).to_vec();
        self.read_back_arguments(args, &returns)?;
        if result_rep == Rep::ByteRef {
            return Err(Decline::new("byte-list carrier in scalar call result"));
        }
        Ok(wide_sret
            .or_else(|| results.first().copied())
            .map(|result| (result, result_rep)))
    }

    /// A call result stored in an exact slot: the callee handed over a `u64` pattern, which the
    /// slot holds zero-extended.
    fn pattern_result(&mut self, destination: &MirPlace, result: Value) -> Value {
        if !self.is_wide(result) && self.int_carriers.is_wide_slot(Self::base_slot(destination)) {
            self.builder.ins().uextend(types::I128, result)
        } else {
            result
        }
    }

    fn prepare_prelaunch_call(
        &mut self,
        prelaunch_id: MirFunctionId,
        args: &[MirOperand],
    ) -> Lowered<(FuncRef, Option<Rep>, Vec<Value>)> {
        let prelaunch = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == prelaunch_id)
            .ok_or_else(|| Decline::new("unknown prelaunch check"))?;
        let prelaunch_error_rep = prelaunch
            .error_ty
            .map(|error_ty| rep_of(self.state.input.types, error_ty))
            .transpose()?;
        let param_reps = prelaunch
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                super::direct_param_rep(
                    self.state.input.types,
                    param.mode,
                    self.state.param_type(prelaunch_id, index, param.ty),
                    self.state.opaque_maps_safe,
                )
            })
            .collect::<Lowered<Vec<_>>>()?;
        let reference = self.function_ref(prelaunch_id)?;
        let mut values = Vec::with_capacity(args.len() + 1);
        values.push(self.abi.arena());
        let by_address = vec![false; param_reps.len()];
        let _staged = self.call_arguments(
            &by_address,
            args,
            &param_reps,
            Some(prelaunch_id),
            &mut values,
        )?;
        Ok((reference, prelaunch_error_rep, values))
    }

    /// Run a kernel's host prelaunch check before non-try device dispatch; any failure traps on
    /// host without issuing a device launch.
    fn emit_device_prelaunch_check(
        &mut self,
        prelaunch_id: MirFunctionId,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (reference, prelaunch_error_rep, values) =
            self.prepare_prelaunch_call(prelaunch_id, args)?;
        self.trap_pending_shape_error()?;
        self.publish_tensors();
        let call = self.builder.ins().call(reference, &values);
        if let Some(err_rep) = prelaunch_error_rep {
            let results = self.builder.inst_results(call).to_vec();
            let status = *results
                .first()
                .ok_or_else(|| Decline::new("failable prelaunch status"))?;
            let payload = *results
                .last()
                .ok_or_else(|| Decline::new("failable prelaunch payload"))?;
            let failed = self.builder.create_block();
            let succeeded = self.builder.create_block();
            self.builder.ins().brif(status, failed, &[], succeeded, &[]);
            self.builder.switch_to_block(failed);
            if matches!(err_rep, Rep::Text | Rep::Opt) {
                let error = self.element_value(payload, err_rep);
                self.trap_with_text(error)?;
            } else {
                self.trap_if(status, "kernel prelaunch rejected call")?;
                self.builder.ins().jump(succeeded, &[]);
            }
            self.builder.switch_to_block(succeeded);
        }
        Ok(())
    }

    /// Run a kernel's host prelaunch check before try-device dispatch, routing any prelaunch
    /// `require ... throw` error directly to `error_block` with zero device launches.
    fn emit_try_device_prelaunch_check(
        &mut self,
        prelaunch_id: MirFunctionId,
        args: &[MirOperand],
        error_place: &MirPlace,
        error_block: MirBlockId,
        expected_error_rep: Rep,
    ) -> Lowered<()> {
        let (reference, Some(prelaunch_error_rep), values) =
            self.prepare_prelaunch_call(prelaunch_id, args)?
        else {
            return self.emit_device_prelaunch_check(prelaunch_id, args);
        };
        let error_target = self.block(error_block)?;
        let call_block = self.builder.create_block();
        if let Some(shape_error) = self.device.shape_error.take_for_try_call() {
            let error_branch = self.builder.create_block();
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, shape_error, zero);
            self.builder
                .ins()
                .brif(failed, error_branch, &[], call_block, &[]);
            self.builder.switch_to_block(error_branch);
            if matches!(expected_error_rep, Rep::Text | Rep::Opt) {
                let (variable, slot_rep) = self.place_slot(error_place)?;
                let error = self.coerce(shape_error, Rep::Text, expected_error_rep)?;
                let error = self.coerce(error, expected_error_rep, slot_rep)?;
                self.define_slot(variable, error);
                self.builder.ins().jump(error_target, &[]);
            } else {
                self.trap_with_text(shape_error)?;
            }
        } else {
            self.builder.ins().jump(call_block, &[]);
        }
        self.builder.switch_to_block(call_block);
        self.publish_tensors();
        let call = self.builder.ins().call(reference, &values);
        let results = self.builder.inst_results(call).to_vec();
        let status = *results
            .first()
            .ok_or_else(|| Decline::new("failable prelaunch status"))?;
        let payload = *results
            .last()
            .ok_or_else(|| Decline::new("failable prelaunch payload"))?;
        let failed = self.builder.create_block();
        let succeeded = self.builder.create_block();
        self.builder.ins().brif(status, failed, &[], succeeded, &[]);
        self.builder.switch_to_block(failed);
        let (variable, slot_rep) = self.place_slot(error_place)?;
        let error = self.element_value(payload, prelaunch_error_rep);
        let error = self.coerce(error, prelaunch_error_rep, slot_rep)?;
        self.define_slot(variable, error);
        self.builder.ins().jump(error_target, &[]);
        self.builder.switch_to_block(succeeded);
        Ok(())
    }

    /// Route one call to a dispatch target through the bridge's device-call symbol.
    ///
    /// Arguments become one tagged cell per declared parameter (integers, floats and
    /// booleans by their scalar carriers, tensors by registry handle); the result list
    /// carries each mutable parameter's final value in declaration order, then the
    /// return value when the callee's result is not unit. Mutable write-back stores
    /// through the caller places, mirroring the interpreter's dispatch contract.
    /// Failable device calls, mutable arguments without caller places, and non-scalar
    /// argument or result carriers decline by name: the bridge marshals exactly these
    /// cells.
    fn device_call(
        &mut self,
        destination: Option<&MirPlace>,
        id: MirFunctionId,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let callee = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        // A failable kernel is launched without waiting only under an omnia region, whose
        // fault the bridge queues for the region's handler.
        if callee.error_ty.is_some() && !self.device.blocks.is_omnia_routed() {
            return Err(crate::lower::decline_not_yet!(
                "failable_device_call",
                "failable device call"
            ));
        }
        if let Some(prelaunch_id) = self
            .state
            .input
            .device
            .and_then(|device| device.prelaunch_checks.get(&id).copied())
        {
            self.emit_device_prelaunch_check(prelaunch_id, args)?;
        }
        // Lane parameters are launch builtins the dispatcher seeds, never call
        // arguments; the interpreter filters them the same way before dispatch.
        let params = callee
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        if args.len() != params.len() {
            return Err(Decline::new("device call arity"));
        }
        let mut cells = Vec::with_capacity(args.len());
        for (param, arg) in params.iter().zip(args) {
            let rep = rep_of(self.state.input.types, param.ty)?;
            let vector_param = matches!(
                self.state.input.types.get(param.ty.semantic_id()),
                Type::Vector(..)
            );
            if !matches!(
                rep,
                Rep::Int
                    | Rep::Bits(_)
                    | Rep::Float
                    | Rep::Bool
                    | Rep::Tensor
                    | Rep::Record
                    | Rep::Unit
                    | Rep::List
            ) && !(rep == Rep::Opt
                && matches!(
                    self.state.input.types.get(param.ty.semantic_id()),
                    Type::Primitive(radix_types::Primitive::None)
                )
                && param.mode != MirParamMode::MutRef)
                || (rep == Rep::List && !vector_param)
            {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_argument_representation",
                    "device call argument representation"
                ));
            }
            if rep == Rep::List && param.mode == MirParamMode::MutRef {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_mutable_vector_argument",
                    "device call mutable vector argument"
                ));
            }
            if rep == Rep::Unit && param.mode == MirParamMode::MutRef {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_mutable_unit_argument",
                    "device call mutable unit argument"
                ));
            }
            if param.mode == MirParamMode::MutRef && !matches!(arg, MirOperand::Place(_)) {
                return Err(Decline::new("device call mutable argument place"));
            }
            cells.push((rep, param.ty, arg));
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .expect("list new returns a handle");
        for &(rep, ty, arg) in &cells {
            self.push_device_cell(list, rep, ty, arg)?;
        }
        let function = self.builder.ins().iconst(types::I64, i64::from(id.0));
        let mut mutable_mask = 0u64;
        for (index, param) in params.iter().enumerate() {
            if param.mode == MirParamMode::MutRef {
                mutable_mask |= 1 << index;
            }
        }
        let mask_bits = i64::try_from(mutable_mask)
            .map_err(|_| Decline::new("device call mutable mask width"))?;
        let mask = self.builder.ins().iconst(types::I64, mask_bits);
        self.tag_launch_owner()?;
        let results = self
            .call_runtime(&abi::device::DEVICE_CALL, &[function, mask, list])?
            .expect("device call returns a result list");
        // Mutable write-back cells come first, in the same declaration order
        // the mask bits name; only those arguments have a result cell.
        let mut result_index = 0usize;
        for (index, &(rep, _, arg)) in cells.iter().enumerate() {
            if mutable_mask >> index & 1 == 0 {
                continue;
            }
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_index)
                    .map_err(|_| Decline::new("device call result width"))?,
            );
            result_index += 1;
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, rep);
            let MirOperand::Place(place) = arg else {
                return Err(Decline::new("device call mutable argument place"));
            };
            if place.projections.is_empty() {
                let (variable, _) = self.place_slot(place)?;
                self.define_slot(variable, value);
            } else {
                self.write_projected(place, value, rep)?;
            }
        }
        let result_rep = (destination.is_some())
            .then(|| rep_of(self.state.input.types, callee.return_ty))
            .transpose()?
            .filter(|rep| *rep != Rep::Unit);
        if let (Some(destination), Some(rep)) = (destination, result_rep) {
            // A tuple result is the bridge's runtime list of cells (a backward companion's
            // gradients); the destination slot holds that list handle as any tuple does.
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_index)
                    .map_err(|_| Decline::new("device call result width"))?,
            );
            if rep == Rep::Opt {
                let payload_ty = self
                    .state
                    .input
                    .types
                    .nullable_inner(callee.return_ty.semantic_id())
                    .map(MirType::semantic)
                    .ok_or_else(|| {
                        crate::lower::decline_not_yet!(
                            "device_call_optional_result_layout",
                            "device call optional result layout"
                        )
                    })?;
                let payload_rep = rep_of(self.state.input.types, payload_ty)?;
                // A present optional tuple is a runtime list of cells, the same carrier a
                // plain tuple result uses; the box keeps it under the tuple handle's list tag.
                if !matches!(payload_rep, Rep::Int | Rep::Float | Rep::Bool | Rep::Tuple) {
                    return Err(crate::lower::decline_not_yet!(
                        "device_call_optional_scalar_result",
                        "device call optional scalar result"
                    ));
                }
                let tag = self
                    .call_runtime(&abi::LIST_TAG, &[results, cell])?
                    .expect("list tag returns a tag");
                let opt_tag = self.builder.ins().iconst(types::I32, abi::TAG_OPT);
                let unit_tag = self.builder.ins().iconst(types::I32, abi::TAG_UNIT);
                let already_optional = self.builder.ins().icmp(IntCC::Equal, tag, opt_tag);
                let is_unit = self.builder.ins().icmp(IntCC::Equal, tag, unit_tag);
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I64);
                let tagged = self.builder.create_block();
                let untagged = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(already_optional, tagged, &[], untagged, &[]);
                self.builder.switch_to_block(tagged);
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[results, cell])?
                    .expect("list get returns bits");
                self.builder
                    .ins()
                    .jump(done, &[super::BlockArg::Value(bits)]);
                self.builder.switch_to_block(untagged);
                let absent = self.builder.create_block();
                let present = self.builder.create_block();
                self.builder.ins().brif(is_unit, absent, &[], present, &[]);
                self.builder.switch_to_block(absent);
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.builder
                    .ins()
                    .jump(done, &[super::BlockArg::Value(zero)]);
                self.builder.switch_to_block(present);
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[results, cell])?
                    .expect("list get returns bits");
                let payload = self.element_value(bits, payload_rep);
                let some = self.wrap_some(payload, payload_rep)?;
                self.builder
                    .ins()
                    .jump(done, &[super::BlockArg::Value(some)]);
                self.builder.switch_to_block(done);
                let value = self.builder.block_params(done)[0];
                let (variable, _) = self.place_slot(destination)?;
                self.define_slot(variable, value);
                return Ok(());
            }
            if !matches!(
                rep,
                Rep::Int | Rep::Float | Rep::Bool | Rep::Tensor | Rep::Tuple
            ) {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_result_representation",
                    "device call result representation"
                ));
            }
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, rep);
            let (variable, _) = self.place_slot(destination)?;
            self.define_slot(variable, value);
        }
        Ok(())
    }

    /// Push one device-call argument cell. A float argument carries the value its own store
    /// already rounded; the tag alone records the declared width for the bridge's cell decode.
    /// The argument list lives for this call only, and its tensors are named by the caller's
    /// slots, so the handles are not pinned. An omitted `optional` tensor parameter arrives as
    /// `nihil`: no payload exists to unwrap, so an absent value crosses as a unit cell, which the
    /// kernel never reads.
    fn push_device_cell(
        &mut self,
        list: Value,
        rep: Rep,
        ty: MirType,
        arg: &MirOperand,
    ) -> Lowered<()> {
        if rep == Rep::Unit {
            return self.push_unit_cell(list);
        }
        let (value, have) = self.scalar(arg)?;
        if have != Rep::Opt || rep != Rep::Tensor {
            let value = self.coerce(value, have, rep)?;
            let tag = self.cell_tag_value(rep, ty)?;
            let bits = self.element_bits_unpinned(value, rep)?;
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
            return Ok(());
        }
        let absent_block = self.builder.create_block();
        let present_block = self.builder.create_block();
        let merge = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        let absent = self.builder.ins().icmp(IntCC::Equal, value, zero);
        self.builder
            .ins()
            .brif(absent, absent_block, &[], present_block, &[]);
        self.builder.switch_to_block(absent_block);
        self.push_unit_cell(list)?;
        self.builder.ins().jump(merge, &[]);
        self.builder.switch_to_block(present_block);
        let value = self.coerce(value, have, rep)?;
        let tag = self.cell_tag_value(rep, ty)?;
        let bits = self.element_bits_unpinned(value, rep)?;
        self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        self.builder.ins().jump(merge, &[]);
        self.builder.switch_to_block(merge);
        Ok(())
    }

    /// Push a unit argument cell: the bridge decodes [`abi::TAG_UNIT`] as the runner's unit
    /// value, the value the interpreter passes for a `void` parameter. The operand itself
    /// is never evaluated; a unit has no payload.
    fn push_unit_cell(&mut self, list: Value) -> Lowered<()> {
        let tag = self.builder.ins().iconst(types::I32, abi::TAG_UNIT);
        let bits = self.builder.ins().iconst(types::I64, 0);
        self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        Ok(())
    }

    /// Lower a failable call to a dispatch target through the bridge's failable device-call
    /// symbol.
    ///
    /// The argument cells, mutable mask, and mutable write-back cells follow
    /// [`Self::device_call`]. The bridge completes the launch before returning (the plain
    /// handled-block contract: a `⇥` kernel call waits at the call), so the returned status
    /// selects the MIR continuation here: nonzero carries the fault text into the error place
    /// and jumps to the error block; zero decodes an optional result and jumps to the ok block.
    /// An omnia region queues faults for its handler instead ([`Self::device_call`] under the
    /// block stack); a dispatcher failure terminates the run like [`Self::device_call`].
    fn try_device_call(&mut self, request: DeviceTryCall<'_>) -> Lowered<()> {
        let DeviceTryCall {
            destination,
            id,
            args,
            ok_block,
            error_place,
            error_block,
            result_rep,
            error_rep,
        } = request;
        if let Some(prelaunch_id) = self
            .state
            .input
            .device
            .and_then(|device| device.prelaunch_checks.get(&id).copied())
        {
            self.emit_try_device_prelaunch_check(
                prelaunch_id,
                args,
                error_place,
                error_block,
                error_rep,
            )?;
        }
        let callee = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        // Lane parameters are launch builtins the dispatcher seeds, never call
        // arguments; the interpreter filters them the same way before dispatch.
        let params = callee
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        if args.len() != params.len() {
            return Err(Decline::new("device call arity"));
        }
        let mut cells = Vec::with_capacity(args.len());
        for (param, arg) in params.iter().zip(args) {
            let rep = rep_of(self.state.input.types, param.ty)?;
            let vector_param = matches!(
                self.state.input.types.get(param.ty.semantic_id()),
                Type::Vector(..)
            );
            if !matches!(
                rep,
                Rep::Int
                    | Rep::Bits(_)
                    | Rep::Float
                    | Rep::Bool
                    | Rep::Tensor
                    | Rep::Record
                    | Rep::Unit
                    | Rep::List
            ) && !(rep == Rep::Opt
                && matches!(
                    self.state.input.types.get(param.ty.semantic_id()),
                    Type::Primitive(radix_types::Primitive::None)
                )
                && param.mode != MirParamMode::MutRef)
                || (rep == Rep::List && !vector_param)
            {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_argument_representation",
                    "device call argument representation"
                ));
            }
            if rep == Rep::List && param.mode == MirParamMode::MutRef {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_mutable_vector_argument",
                    "device call mutable vector argument"
                ));
            }
            if rep == Rep::Unit && param.mode == MirParamMode::MutRef {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_mutable_unit_argument",
                    "device call mutable unit argument"
                ));
            }
            if param.mode == MirParamMode::MutRef && !matches!(arg, MirOperand::Place(_)) {
                return Err(Decline::new("device call mutable argument place"));
            }
            cells.push((rep, param.ty, arg));
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .expect("list new returns a handle");
        for &(rep, ty, arg) in &cells {
            self.push_device_cell(list, rep, ty, arg)?;
        }
        let function = self.builder.ins().iconst(types::I64, i64::from(id.0));
        let mut mutable_mask = 0u64;
        for (index, param) in params.iter().enumerate() {
            if param.mode == MirParamMode::MutRef {
                mutable_mask |= 1 << index;
            }
        }
        let mask_bits = i64::try_from(mutable_mask)
            .map_err(|_| Decline::new("device call mutable mask width"))?;
        let mask = self.builder.ins().iconst(types::I64, mask_bits);
        self.tag_launch_owner()?;
        let results = self
            .call_runtime(&abi::device::DEVICE_TRY_CALL, &[function, mask, list])?
            .expect("device try call returns a result list");
        // Mutable write-back cells come first, in the same declaration order
        // the mask bits name; only those arguments have a result cell. The
        // interpreter copies mutable arguments back on both continuation edges
        // with the same cells, so the read-back is unconditional.
        let mut result_index = 0usize;
        for (index, &(rep, _, arg)) in cells.iter().enumerate() {
            if mutable_mask >> index & 1 == 0 {
                continue;
            }
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_index)
                    .map_err(|_| Decline::new("device call result width"))?,
            );
            result_index += 1;
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, rep);
            let MirOperand::Place(place) = arg else {
                return Err(Decline::new("device call mutable argument place"));
            };
            if place.projections.is_empty() {
                let (variable, _) = self.place_slot(place)?;
                self.define_slot(variable, value);
            } else {
                self.write_projected(place, value, rep)?;
            }
        }
        let has_result = matches!(
            (destination, result_rep),
            (Some(_), rep) if rep != Rep::Unit
        );
        // The bridge appends the mutable cells, then the result cell when the
        // callee's result is not unit, then the status and error cells.
        let result_cell = result_index;
        let status_index = result_index + usize::from(has_result);
        let status_cell = self.builder.ins().iconst(
            types::I64,
            i64::try_from(status_index).map_err(|_| Decline::new("device call result width"))?,
        );
        let status = self
            .call_runtime(&abi::LIST_GET, &[results, status_cell])?
            .expect("list get returns bits");
        let error_cell = self.builder.ins().iconst(
            types::I64,
            i64::try_from(status_index + 1)
                .map_err(|_| Decline::new("device call result width"))?,
        );
        let ok_target = self.block(ok_block)?;
        let error_target = self.block(error_block)?;
        let failed = self.builder.create_block();
        let succeeded = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        let faulted = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
        self.builder
            .ins()
            .brif(faulted, failed, &[], succeeded, &[]);

        self.builder.switch_to_block(succeeded);
        if let (Some(destination), true) = (destination, has_result) {
            if !matches!(result_rep, Rep::Int | Rep::Float | Rep::Bool | Rep::Tensor) {
                return Err(crate::lower::decline_not_yet!(
                    "device_call_result_representation",
                    "device call result representation"
                ));
            }
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_cell).map_err(|_| Decline::new("device call result width"))?,
            );
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, result_rep);
            let (variable, _) = self.place_slot(destination)?;
            self.define_slot(variable, value);
        }
        self.builder.ins().jump(ok_target, &[]);

        self.builder.switch_to_block(failed);
        let bits = self
            .call_runtime(&abi::LIST_GET, &[results, error_cell])?
            .expect("list get returns bits");
        let error = self.element_value(bits, error_rep);
        let (variable, slot_rep) = self.place_slot(error_place)?;
        let error = self.coerce(error, error_rep, slot_rep)?;
        self.define_slot(variable, error);
        self.builder.ins().jump(error_target, &[]);
        Ok(())
    }

    /// Eagerly collect a unique generator; no suspension survives.
    fn cursor_stream(
        &mut self,
        destination: &MirPlace,
        callee: radix_hir::DefId,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let mut matches = self
            .state
            .input
            .program
            .functions
            .iter()
            .filter(|function| function.source == Some(callee));
        let (Some(target), None) = (matches.next(), matches.next()) else {
            return Err(crate::lower::decline_not_yet!(
                "ambiguous_generator",
                "ambiguous generator"
            ));
        };
        if !target.is_generator {
            return Err(Decline::new("cursor stream of a non-generator"));
        }
        if target.error_ty.is_some() {
            return Err(crate::lower::decline_not_yet!(
                "failable_generator_function",
                "failable generator function"
            ));
        }
        let id = target.id;
        let params: Vec<Rep> = target
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                super::direct_param_rep(
                    self.state.input.types,
                    param.mode,
                    self.state.param_type(id, index, param.ty),
                    self.state.opaque_maps_safe,
                )
            })
            .collect::<Lowered<_>>()?;
        let reference = self.function_ref(id)?;
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        let mut values = vec![self.abi.arena(), list];
        for (position, arg) in args.iter().enumerate() {
            // A unit parameter has no ABI slot, so its argument crosses as nothing. Read the
            // operand for its placeholder anyway, as an ordinary call does.
            if params.get(position) == Some(&Rep::Unit) {
                self.scalar_pattern(arg)?;
                continue;
            }
            if params.get(position) == Some(&Rep::ByteRef) {
                let (kind, handle) = self.byte_ref_operand(arg)?;
                values.extend([kind, handle]);
                continue;
            }
            let (value, have) = self.scalar(arg)?;
            let value = match params.get(position) {
                Some(want) => self.coerce(value, have, *want)?,
                None => value,
            };
            values.push(value);
        }
        self.publish_tensors();
        self.builder.ins().call(reference, &values);
        let (variable, slot_rep) = self.place_slot(destination)?;
        let result = if slot_rep == Rep::PackedBytes {
            self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[list])?
                .ok_or_else(|| Decline::new("packed byte cursor stream result"))?
        } else if slot_rep == Rep::List {
            list
        } else {
            return Err(Decline::new("cursor stream destination"));
        };
        self.define_slot(variable, result);
        Ok(())
    }

    /// Require a function object/type; coerce retained results.
    fn indirect_call(
        &mut self,
        destination: Option<&MirPlace>,
        callee: &MirOperand,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (object, rep) = self.scalar(callee)?;
        if rep != Rep::Func {
            return Err(Decline::new("call of a non-function"));
        }
        let ty = self.operand_type(callee)?;
        let result = self.indirect_call_value(object, ty, args)?;
        if let Some(destination) = destination
            && let Some((result, second, result_rep)) = result
        {
            if result_rep == Rep::ByteRef {
                return self.define_byte_ref_result(
                    destination,
                    result,
                    second.ok_or_else(|| Decline::new("indirect byte-list carrier result"))?,
                );
            }
            let Type::Func(signature) = resolve(self.state.input.types, ty.semantic_id()) else {
                return Err(Decline::new("call of a non-function"));
            };
            let result_ty = MirType::semantic(signature.ret);
            let target_ty = self.place_type(destination)?;
            let (variable, slot_rep) = self.place_slot(destination)?;
            let result =
                self.coerce_json_call_result(result, result_rep, slot_rep, result_ty, target_ty)?;
            let result = self.copy_wide_into_place(destination, result, slot_rep)?;
            self.define_slot(variable, result);
        }
        Ok(())
    }

    /// Preserve the distinction between a JSON null document and an absent optional.
    fn coerce_json_call_result(
        &mut self,
        result: Value,
        have: Rep,
        want: Rep,
        source: MirType,
        target: MirType,
    ) -> Lowered<Value> {
        if self.json_to_optional(source, target) {
            self.wrap_optional_json(result)
        } else if self.json_to_optional(target, source) {
            self.narrowed_optional_json(result)
        } else {
            self.coerce(result, have, want)
        }
    }

    /// Split status/result/error-bit returns into MIR continuations, copying mutable arguments
    /// back on both edges.
    pub(super) fn try_call(
        &mut self,
        destination: Option<&MirPlace>,
        callee: &MirCallee,
        args: &[MirOperand],
        ok_block: MirBlockId,
        error_place: &MirPlace,
        error_block: MirBlockId,
    ) -> Lowered<()> {
        if let MirCallee::Value(operand) = callee
            && args.is_empty()
            && self
                .try_stepped_cursor_settle(operand, ok_block, error_place, error_block)?
                .is_some()
        {
            return Ok(());
        }
        let (target, param_reps, result_rep, error_rep, abi_signature, indirect_flags) =
            match callee {
                MirCallee::Value(operand) => self.try_indirect_target(operand)?,
                _ => self.try_direct_target(callee)?,
            };
        if let TryTarget::Direct(id, _) = &target
            && self.state.patterns.returns(*id)
            && let Some(destination) = destination
            && !self
                .int_carriers
                .is_pattern_slot(Self::base_slot(destination))
        {
            return Err(Decline::new("u64 call result without exact flow"));
        }
        // A dispatch target has no host body: the failable call crosses the device
        // bridge and takes its recoverable fault at the call (the plain handled-block
        // contract), never as a local host call.
        if let TryTarget::Direct(id, _) = &target
            && self.state.device_target(*id)
        {
            return self.try_device_call(DeviceTryCall {
                destination,
                id: *id,
                args,
                ok_block,
                error_place,
                error_block,
                result_rep,
                error_rep,
            });
        }
        let mut values = Vec::with_capacity(args.len() + 2);
        values.push(self.abi.arena());
        if let TryTarget::Direct(_, Some(environment)) | TryTarget::Indirect(_, environment) =
            &target
        {
            values.push(*environment);
        }
        let by_address = match &target {
            TryTarget::Direct(id, _) => self.address_flags(*id),
            TryTarget::Indirect(..) => indirect_flags.clone(),
        };
        let direct = match &target {
            TryTarget::Direct(id, _) => Some(*id),
            TryTarget::Indirect(..) => None,
        };
        let returns = self.call_arguments(&by_address, args, &param_reps, direct, &mut values)?;
        let wide_sret = super::wide_limbs::wide_rep_bits(result_rep).map(|bits| {
            let sret = match destination {
                Some(dest) => self.wide_dest_stack_addr(dest, bits),
                None => self.alloc_wide_stack_slot(bits),
            };
            values.push(sret);
            sret
        });
        let error_target = self.block(error_block)?;
        let call_block = self.builder.create_block();
        if let Some(shape_error) = self.device.shape_error.take_for_try_call() {
            let error_branch = self.builder.create_block();
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, shape_error, zero);
            self.builder
                .ins()
                .brif(failed, error_branch, &[], call_block, &[]);

            self.builder.switch_to_block(error_branch);
            if matches!(error_rep, Rep::Text | Rep::Opt) {
                let (variable, slot_rep) = self.place_slot(error_place)?;
                let error = self.coerce(shape_error, Rep::Text, error_rep)?;
                let error = self.coerce(error, error_rep, slot_rep)?;
                self.define_slot(variable, error);
                self.builder.ins().jump(error_target, &[]);
            } else {
                // The callee's error channel cannot carry the shape failure's text (a
                // record or enum error type): the failure is fatal, as on the MIR runner,
                // which fails the run only when the shapes actually disagree.
                self.trap_with_text(shape_error)?;
            }
        } else {
            self.builder.ins().jump(call_block, &[]);
        }
        self.builder.switch_to_block(call_block);
        self.publish_tensors();
        let call = match target {
            TryTarget::Direct(id, _) => {
                let reference = self.function_ref(id)?;
                self.builder.ins().call(reference, &values)
            }
            TryTarget::Indirect(code, _) => {
                let signature = abi_signature.ok_or_else(|| Decline::new("indirect signature"))?;
                let signature_ref = self.builder.import_signature(signature);
                self.builder
                    .ins()
                    .call_indirect(signature_ref, code, &values)
            }
        };
        let results = self.builder.inst_results(call).to_vec();
        let status = *results
            .first()
            .ok_or_else(|| Decline::new("failable call status"))?;
        let payload = *results
            .last()
            .ok_or_else(|| Decline::new("failable call payload"))?;
        let ok_target = self.block(ok_block)?;
        let failed = self.builder.create_block();
        let succeeded = self.builder.create_block();
        self.builder.ins().brif(status, failed, &[], succeeded, &[]);

        self.builder.switch_to_block(succeeded);
        self.read_back_arguments(args, &returns)?;
        if let (Some(destination), true) = (destination, result_rep != Rep::Unit) {
            if result_rep == Rep::ByteRef {
                let kind = *results
                    .get(1)
                    .ok_or_else(|| Decline::new("failable byte-list carrier kind"))?;
                let handle = *results
                    .get(2)
                    .ok_or_else(|| Decline::new("failable byte-list carrier handle"))?;
                self.define_byte_ref_result(destination, kind, handle)?;
            } else {
                let result = match wide_sret {
                    Some(sret) => sret,
                    None => *results
                        .get(1)
                        .ok_or_else(|| Decline::new("failable call result"))?,
                };
                let source_ty = match &target {
                    TryTarget::Direct(id, _) => {
                        self.state
                            .input
                            .program
                            .functions
                            .iter()
                            .find(|function| function.id == *id)
                            .ok_or_else(|| Decline::new("unknown callee"))?
                            .return_ty
                    }
                    TryTarget::Indirect(..) => match callee {
                        MirCallee::Value(operand) => {
                            let ty = self.operand_type(operand)?;
                            match resolve(self.state.input.types, ty.semantic_id()) {
                                Type::Func(signature) => MirType::semantic(signature.ret),
                                _ => return Err(Decline::new("call of a non-function")),
                            }
                        }
                        _ => return Err(Decline::new("indirect call target")),
                    },
                };
                let target_ty = self.place_type(destination)?;
                let (variable, slot_rep) = self.place_slot(destination)?;
                let result = self
                    .coerce_json_call_result(result, result_rep, slot_rep, source_ty, target_ty)?;
                let result = self.pattern_result(destination, result);
                let result = self.copy_wide_into_place(destination, result, slot_rep)?;
                self.define_slot(variable, result);
            }
        }
        self.builder.ins().jump(ok_target, &[]);

        self.builder.switch_to_block(failed);
        self.read_back_arguments(args, &returns)?;
        let (variable, slot_rep) = self.place_slot(error_place)?;
        let error = self.element_value(payload, error_rep);
        let error = self.coerce(error, error_rep, slot_rep)?;
        self.define_slot(variable, error);
        self.builder.ins().jump(error_target, &[]);
        Ok(())
    }

    /// Resolve failable direct/closure targets; generic/ambiguous calls decline.
    fn try_direct_target(&mut self, callee: &MirCallee) -> Lowered<TryCallInfo> {
        let types_table = self.state.input.types;
        let mut environment = None;
        let id = match callee {
            MirCallee::Function(id) => *id,
            MirCallee::Definition { source, type_args } if type_args.is_empty() => {
                let mut matches = self
                    .state
                    .input
                    .program
                    .functions
                    .iter()
                    .filter(|function| function.source == Some(*source));
                match (matches.next(), matches.next()) {
                    (Some(function), None) => function.id,
                    _ => return Err(Decline::new("ambiguous definition call")),
                }
            }
            MirCallee::Closure(closure) => {
                let (record, rep) = self.scalar(&closure.environment)?;
                if rep != Rep::Record {
                    return Err(Decline::new("closure environment representation"));
                }
                environment = Some(record);
                closure.function
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "indirect_call",
                    "indirect call"
                ));
            }
        };
        let target = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        let params = target
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                super::direct_param_rep(
                    types_table,
                    param.mode,
                    self.state.param_type(id, index, param.ty),
                    self.state.opaque_maps_safe,
                )
            })
            .collect::<Lowered<Vec<_>>>()?;
        let error = target
            .error_ty
            .map(|ty| rep_of(types_table, ty))
            .transpose()?
            .ok_or_else(|| Decline::new("try of a non-failable callee"))?;
        let result = rep_of(types_table, target.return_ty)?;
        Ok((
            TryTarget::Direct(id, environment),
            params,
            result,
            error,
            None,
            Vec::new(),
        ))
    }

    /// Derive failable indirect ABI; decode code/environment from the object.
    fn try_indirect_target(&mut self, operand: &MirOperand) -> Lowered<TryCallInfo> {
        let types_table = self.state.input.types;
        let (object, rep) = self.scalar(operand)?;
        if rep != Rep::Func {
            return Err(Decline::new("call of a non-function"));
        }
        let ty = self.operand_type(operand)?;
        let Type::Func(signature) = resolve(types_table, ty.semantic_id()) else {
            return Err(Decline::new("call of a non-function"));
        };
        let Some(err) = signature.err else {
            return Err(Decline::new("try of a non-failable callee"));
        };
        let flags = self.type_address_flags(signature);
        let mut abi_signature = self.state.module.make_signature();
        abi_signature.params.push(AbiParam::new(self.state.pointer));
        abi_signature.params.push(AbiParam::new(types::I64));
        let mut params = Vec::with_capacity(signature.params.len());
        for (position, param) in signature.params.iter().enumerate() {
            let rep = super::function_param_rep(types_table, param)?;
            // Unit parameters are erased from the ABI; their arguments are omitted too. The
            // full-length `params` list keeps `call_arguments` positions aligned with `args`.
            if let Some(cl) = rep.cl_type() {
                let cl = if flags.get(position).copied().unwrap_or(false) {
                    types::I64
                } else {
                    cl
                };
                abi_signature.params.push(AbiParam::new(cl));
                if rep == Rep::ByteRef {
                    abi_signature.params.push(AbiParam::new(types::I64));
                }
            }
            params.push(rep);
        }
        let result = rep_of(types_table, MirType::semantic(signature.ret))?;
        let error = rep_of(types_table, MirType::semantic(err))?;
        if error == Rep::ByteRef {
            return Err(Decline::new("byte-list carrier error payload"));
        }
        abi_signature.returns.push(AbiParam::new(types::I8));
        if super::wide_limbs::is_wide_rep(result) {
            abi_signature.params.push(AbiParam::new(self.state.pointer));
        } else if let Some(cl) = result.cl_type() {
            abi_signature.returns.push(AbiParam::new(cl));
            if result == Rep::ByteRef {
                abi_signature.returns.push(AbiParam::new(types::I64));
            }
        }
        abi_signature.returns.push(AbiParam::new(types::I64));
        let (code, environment) = self.function_parts(object)?;
        Ok((
            TryTarget::Indirect(code, environment),
            params,
            result,
            error,
            Some(abi_signature),
            flags,
        ))
    }

    /// Select intrinsics; erase bookkeeping and refuse unknown operations.
    pub(super) fn runtime_call(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        if let MirIntrinsic::Collection(op) = call.intrinsic
            && let Some(receiver) = call.args.first()
            && let Ok(ty) = self.operand_type(receiver)
            && matches!(
                super::resolve(self.state.input.types, ty.semantic_id()),
                Type::Matrix(..)
            )
            && matches!(
                op,
                MirCollectionOp::TensorGet
                    | MirCollectionOp::TensorSet
                    | MirCollectionOp::TensorShape
                    | MirCollectionOp::TensorFlatten
            )
        {
            return self.matrix_collection(destination, op, call);
        }
        match &call.intrinsic {
            // Eligibility markers are interpreter bookkeeping, not native instructions.
            MirIntrinsic::EligibilityScope(_) => Ok(()),
            MirIntrinsic::ReadAll => {
                let ([], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("stdin read shape"));
                };
                self.device_barrier()?;
                let input = self.call_runtime(&abi::READ_ALL, &[])?;
                self.define_result(destination, input, Rep::Opt)
            }
            MirIntrinsic::Convert(conversion) => self.convert(destination, conversion, &call.args),
            MirIntrinsic::FormatString { template } => {
                let Some(destination) = destination else {
                    return Err(Decline::new("format without destination"));
                };
                self.format_string(destination, *template, &call.args)
            }
            MirIntrinsic::FormatValue { spec } => {
                let ([operand], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("format value shape"));
                };
                let rendered = self.format_value(*spec, operand)?;
                self.define_result(destination, Some(rendered), Rep::Text)
            }
            MirIntrinsic::Collection(MirCollectionOp::CordCursor) => {
                let ([text], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("cord cursor shape"));
                };
                let (text, rep) = self.scalar(text)?;
                if rep != Rep::Text {
                    return Err(Decline::new("cord cursor over a non-text"));
                }
                let letters = self.call_runtime(&abi::TEXT_CHARS, &[text])?;
                self.define_result(destination, letters, Rep::List)
            }
            MirIntrinsic::Channel(op @ (MirSermoOp::SendView | MirSermoOp::ReceiveView)) => {
                let ([handle], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("sermo directional view shape"));
                };
                let (handle, rep) = self.scalar(handle)?;
                if rep != Rep::Record {
                    return Err(Decline::new("sermo directional view receiver"));
                }
                // Conversation handles are positive; the sign identifies the inbound view
                // without losing the shared slot identity across aliases and calls.
                let handle = if matches!(op, MirSermoOp::ReceiveView) {
                    self.builder.ins().ineg(handle)
                } else {
                    handle
                };
                self.define_result(destination, Some(handle), Rep::Record)
            }
            MirIntrinsic::Channel(MirSermoOp::DrainCursor) => {
                let ([cursor], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("cursor drain shape"));
                };
                let (cursor, rep) = self.scalar(cursor)?;
                if rep != Rep::List {
                    return Err(Decline::new("cursor drain of a non-list"));
                }
                let start = self.builder.ins().iconst(types::I64, 0);
                let end = self.builder.ins().iconst(types::I64, i64::MAX);
                let copied = self.call_runtime(&abi::LIST_SLICE, &[cursor, start, end])?;
                self.define_result(destination, copied, Rep::List)
            }
            // Storage markers do not release process-global conversations or implement resource
            // cleanup.
            MirIntrinsic::Channel(MirSermoOp::ReleaseStorage) => {
                if destination.is_some() || call.args.len() != 1 {
                    return Err(Decline::new("release storage marker shape"));
                }
                Ok(())
            }
            MirIntrinsic::Channel(MirSermoOp::Cursor { .. }) => {
                let Some(destination) = destination else {
                    return Err(Decline::new("sermo cursor without destination"));
                };
                self.runtime_sermo_cursor(destination, call)
            }
            MirIntrinsic::Channel(MirSermoOp::Receive { frame }) => {
                let Some(destination) = destination else {
                    return Err(Decline::new("sermo receive without destination"));
                };
                self.runtime_sermo_receive(destination, call, *frame)
            }
            MirIntrinsic::Channel(MirSermoOp::Send) => {
                if destination.is_some() {
                    return Err(Decline::new("channel send destination"));
                }
                self.runtime_sermo_send(call)
            }
            MirIntrinsic::Channel(MirSermoOp::Flush) => {
                let ([handle], None) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("sermo flush shape"));
                };
                let (handle, rep) = self.scalar(handle)?;
                if rep != Rep::Record {
                    return Err(Decline::new("sermo flush receiver"));
                }
                let flushed = self.call_runtime(&abi::SERMO_FLUSH, &[handle])?;
                let flushed = flushed.ok_or_else(|| Decline::new("sermo flush result"))?;
                let open = self.builder.ins().iconst(types::I8, 1);
                let closed = self.builder.ins().icmp(IntCC::NotEqual, flushed, open);
                self.trap_if(closed, trap_text::SERMO_FLUSH_AFTER_CLOSED_SEND_HALF)?;
                Ok(())
            }
            MirIntrinsic::Channel(MirSermoOp::Finish) => {
                let ([handle], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("sermo finish shape"));
                };
                let (handle, rep) = self.scalar(handle)?;
                if rep != Rep::Record {
                    return Err(Decline::new("sermo finish receiver"));
                }
                let terminal = self.call_runtime(&abi::SERMO_FINISH, &[handle])?;
                let terminal = terminal.ok_or_else(|| Decline::new("sermo finish terminal"))?;
                self.sermo_status_variant(destination, call.return_ty, terminal)
            }
            // The close family shares one handle argument and one mailbox: the runtime keeps the
            // error the conversation ended with, the flag reads it without clearing and the error
            // accessor takes it (mirroring the runner's `close` recovery sequence).
            MirIntrinsic::Channel(MirSermoOp::Close) => {
                let ([handle], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("sermo close shape"));
                };
                let (handle, rep) = self.scalar(handle)?;
                if rep != Rep::Record {
                    return Err(Decline::new("sermo close receiver"));
                }
                let closed = self.call_runtime(&abi::SERMO_CLOSE, &[handle])?;
                self.define_result(destination, closed, Rep::Bool)
            }
            MirIntrinsic::Channel(MirSermoOp::CloseFailed) => {
                let ([handle], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("sermo close-failed shape"));
                };
                let (handle, rep) = self.scalar(handle)?;
                if rep != Rep::Record {
                    return Err(Decline::new("sermo close-failed receiver"));
                }
                let failed = self.call_runtime(&abi::SERMO_CLOSE_FAILED, &[handle])?;
                self.define_result(destination, failed, Rep::Bool)
            }
            MirIntrinsic::Channel(MirSermoOp::CloseError) => {
                let ([handle], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("sermo close-error shape"));
                };
                let (handle, rep) = self.scalar(handle)?;
                if rep != Rep::Record {
                    return Err(Decline::new("sermo close-error receiver"));
                }
                let message = self.call_runtime(&abi::SERMO_CLOSE_ERROR, &[handle])?;
                self.define_result(destination, message, Rep::Text)
            }
            MirIntrinsic::ChannelOpen => self.runtime_sermo_open(destination, call),
            MirIntrinsic::ChannelSetOpener => self.runtime_sermo_set_opener(call),
            MirIntrinsic::TensorPermute(permute) => {
                self.tensor_permute(destination, permute.as_slice(), &call.args)
            }
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::TensorCreate
                | MirCollectionOp::TensorFlatten
                | MirCollectionOp::TensorFromFlat
                | MirCollectionOp::TensorGet
                | MirCollectionOp::TensorSet
                | MirCollectionOp::TensorFill
                | MirCollectionOp::TensorCopyInto
                | MirCollectionOp::TensorSliceView
                | MirCollectionOp::TensorReshape
                | MirCollectionOp::TensorExpand
                | MirCollectionOp::TensorShift
                | MirCollectionOp::TensorTranspose
                | MirCollectionOp::TensorMean
                | MirCollectionOp::TensorMaterialize
                | MirCollectionOp::TensorSliceNd
                | MirCollectionOp::TensorConcat
                | MirCollectionOp::TensorSliceAxis
                | MirCollectionOp::TensorSlice
                | MirCollectionOp::TensorShape
                | MirCollectionOp::TensorRank
                | MirCollectionOp::SparseGet
                | MirCollectionOp::SparseSet
                | MirCollectionOp::SparseDensify
                | MirCollectionOp::SparseNonzeroCount),
            ) => self.tensor_collection(destination, *op, call, &call.args),
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::Maximum | MirCollectionOp::Minimum),
            ) if matches!(
                super::resolve(self.state.input.types, call.return_ty.semantic_id()),
                Type::Tensor(..)
            ) =>
            {
                let lift = if *op == MirCollectionOp::Maximum {
                    MirLiftOp::Max
                } else {
                    MirLiftOp::Min
                };
                self.tensor_lift(destination, lift, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorMath(
                function
                @ (radix_types::MirMathFunction::Sqrt | radix_types::MirMathFunction::Cbrt),
            )) => self.tensor_math(destination, *function, call, &call.args),
            MirIntrinsic::Collection(MirCollectionOp::TensorMatMul) => {
                self.tensor_matmul(destination, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorTopk) => {
                self.tensor_topk(destination, call, &call.args)
            }
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::TensorSoftmax
                | MirCollectionOp::TensorCausalMaskedSoftmax
                | MirCollectionOp::TensorRmsNorm
                | MirCollectionOp::TensorLayerNorm
                | MirCollectionOp::TensorCruxEntropia
                | MirCollectionOp::TensorNorm
                | MirCollectionOp::TensorGather
                | MirCollectionOp::TensorIndexedGather
                | MirCollectionOp::TensorIndexedScatter
                | MirCollectionOp::TensorSumAxis
                | MirCollectionOp::TensorRope
                | MirCollectionOp::TensorRopeHalf),
            ) => self.tensor_rows(destination, *op, call, &call.args),
            MirIntrinsic::Collection(MirCollectionOp::TensorMath(
                radix_types::vocabulary::MirMathFunction::Abs,
            )) => self.tensor_absolute(destination, call, &call.args),
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::TensorMath(_)
                | MirCollectionOp::TensorRelu
                | MirCollectionOp::TensorGelu),
            ) => self.tensor_map(destination, *op, call, &call.args),
            MirIntrinsic::Collection(MirCollectionOp::TensorMath2(function)) => {
                self.tensor_map2(destination, *function, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorLdexp) => {
                self.tensor_ldexp(destination, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorFma) => {
                self.tensor_fma(destination, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorAdd) => {
                self.tensor_lift(destination, MirLiftOp::Add, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorSub) => {
                self.tensor_lift(destination, MirLiftOp::Sub, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorMul) => {
                self.tensor_lift(destination, MirLiftOp::Mul, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorDiv) => {
                self.tensor_lift(destination, MirLiftOp::Div, call, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorNeg) => {
                self.tensor_lift(destination, MirLiftOp::Neg, call, &call.args)
            }
            MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(policy)) => {
                self.tensor_limes_builtin(destination, *policy, &call.args)
            }
            MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                policy_def,
                remap,
                transform,
            }) => {
                self.tensor_limes_custom(destination, *policy_def, *remap, *transform, &call.args)
            }
            MirIntrinsic::TensorLift(op @ (MirLiftOp::WholeEq | MirLiftOp::WholeNotEq)) => {
                self.tensor_whole_eq(destination, *op, &call.args)
            }
            MirIntrinsic::TensorLift(
                op @ (MirLiftOp::Add
                | MirLiftOp::Sub
                | MirLiftOp::Mul
                | MirLiftOp::Div
                | MirLiftOp::Mod
                | MirLiftOp::Neg
                | MirLiftOp::TrueDiv
                | MirLiftOp::Max
                | MirLiftOp::Min
                | MirLiftOp::Eq
                | MirLiftOp::NotEq
                | MirLiftOp::Lt
                | MirLiftOp::Gt
                | MirLiftOp::LtEq
                | MirLiftOp::GtEq
                | MirLiftOp::Not
                | MirLiftOp::And
                | MirLiftOp::Or
                | MirLiftOp::Coalesce),
            ) => self.tensor_lift(destination, *op, call, &call.args),
            MirIntrinsic::TensorLift(MirLiftOp::Select) => {
                self.tensor_select(destination, call, &call.args)
            }
            MirIntrinsic::TensorShapeCheck(check) => self.tensor_shape_check(check, &call.args),
            MirIntrinsic::TensorShapeSize(expression) => {
                self.tensor_shape_size(destination, expression, &call.args, call.return_ty)
            }
            MirIntrinsic::Provider(provider)
                if provider.kind
                    == MirProviderKind::Kernel(radix_mir_core::KernelModule::Process)
                    && provider.module.is_empty()
                    && self.state.input.interner.resolve(provider.name)
                        == radix_runtime_contract::clif_cli::DISPATCH_PROVIDER =>
            {
                let ([MirOperand::Constant(MirConstant::String(descriptor))], Some(destination)) =
                    (call.args.as_slice(), destination)
                else {
                    return Err(Decline::new("native CLI route descriptor shape"));
                };
                let text = self.state.input.interner.resolve(*descriptor);
                let data = self.state.string_data(text.as_bytes())?;
                let global = self
                    .state
                    .module
                    .declare_data_in_func(data, self.builder.func);
                let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
                let length = i64::try_from(text.len())
                    .map_err(|_| Decline::new("native CLI route descriptor length"))?;
                let length = self.builder.ins().iconst(types::I64, length);
                let index = self.call_runtime(&abi::CLI_DISPATCH, &[pointer, length])?;
                self.define_result(destination, index, Rep::Int)
            }
            MirIntrinsic::Provider(provider)
                if provider.kind
                    == MirProviderKind::Kernel(radix_mir_core::KernelModule::Process)
                    && provider.module.is_empty()
                    && matches!(
                        self.state.input.interner.resolve(provider.name),
                        radix_runtime_contract::clif_cli::RECORD_PROVIDER
                            | radix_runtime_contract::clif_cli::SUBCOMMAND_RECORD_PROVIDER
                    ) =>
            {
                let ([MirOperand::Constant(MirConstant::String(descriptor))], Some(destination)) =
                    (call.args.as_slice(), destination)
                else {
                    return Err(Decline::new("native CLI descriptor shape"));
                };
                let text = self.state.input.interner.resolve(*descriptor);
                let data = self.state.string_data(text.as_bytes())?;
                let global = self
                    .state
                    .module
                    .declare_data_in_func(data, self.builder.func);
                let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
                let length = i64::try_from(text.len())
                    .map_err(|_| Decline::new("native CLI descriptor length"))?;
                let length = self.builder.ins().iconst(types::I64, length);
                let symbol = if self.state.input.interner.resolve(provider.name)
                    == radix_runtime_contract::clif_cli::SUBCOMMAND_RECORD_PROVIDER
                {
                    &abi::CLI_SUBCOMMAND_RECORD
                } else {
                    &abi::CLI_ENTRY_RECORD
                };
                let record = self.call_runtime(symbol, &[pointer, length])?;
                self.define_result(destination, record, Rep::Record)
            }
            MirIntrinsic::Provider(provider)
                if provider.kind
                    == MirProviderKind::Kernel(radix_mir_core::KernelModule::Process)
                    && self.state.input.interner.resolve(provider.name) == "argv" =>
            {
                let Some(destination) = destination else {
                    return Err(Decline::new("entry args without destination"));
                };
                let symbol = if self.state.input.device.is_some() {
                    &abi::device::ENTRY_ARGS
                } else {
                    &abi::ENTRY_ARGS
                };
                let list = self
                    .call_runtime(symbol, &[])?
                    .expect("entry args returns a list");
                self.define_result(destination, Some(list), Rep::List)
            }
            MirIntrinsic::Collection(MirCollectionOp::Length)
                if self
                    .stepped_cursor_length(destination, &call.args)?
                    .is_some() =>
            {
                Ok(())
            }
            MirIntrinsic::TextBytesView => {
                let ([receiver], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("text byte view shape"));
                };
                let (kind, handle) = self.byte_ref_operand(receiver)?;
                self.define_byte_ref_result(destination, kind, handle)
            }
            MirIntrinsic::CharClassification(predicate) => {
                let ([receiver], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("character classification shape"));
                };
                let (Some(character), Rep::Text) = self.operand(receiver)? else {
                    return Err(Decline::new("character classification receiver"));
                };
                let result = self
                    .call_runtime(&abi::char_classification_symbol(*predicate), &[character])?
                    .ok_or_else(|| Decline::new("character classification result"))?;
                self.define_result(destination, Some(result), Rep::Bool)
            }
            MirIntrinsic::Collection(op) => self.collection_op(destination, *op, &call.args),
            MirIntrinsic::Complex(op) => {
                self.complex_op(destination, *op, call.return_ty, &call.args)
            }
            MirIntrinsic::WordBit(op) => {
                self.word_bit_op(destination, *op, call.return_ty, &call.args)
            }
            MirIntrinsic::RoutedContraction(contract) => {
                self.tensor_routed_contraction(destination, contract, call)
            }
            MirIntrinsic::ScaledContraction(contract) => {
                self.tensor_scaled_contraction(destination, contract, call, &call.args)
            }
            MirIntrinsic::ShapedCompare(compare) => {
                self.shaped_compare(destination, *compare, &call.args)
            }
            MirIntrinsic::TypeCheck(op) => {
                let ([operand], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("type check shape"));
                };
                let result = self.type_check(op, operand)?;
                self.define_result(destination, Some(result), Rep::Bool)
            }
            MirIntrinsic::Duplicate => self.runtime_duplicate(destination, call),
            MirIntrinsic::Suspend => self.runtime_cede(destination, call),
            MirIntrinsic::CursorStream(stream) => {
                let Some(destination) = destination else {
                    return Err(Decline::new("cursor stream without destination"));
                };
                if stream.stepped
                    && !crate::capability::finite_pure_generator_source(
                        self.state.input.program,
                        stream.callee,
                    )
                {
                    return self.stepped_cursor_start(destination, stream.callee, &call.args);
                }
                self.cursor_stream(destination, stream.callee, &call.args)
            }
            MirIntrinsic::Assert => self.runtime_assert(call),
            MirIntrinsic::Panic | MirIntrinsic::Abort => {
                let abort = matches!(call.intrinsic, MirIntrinsic::Abort);
                let [argument] = call.args.as_slice() else {
                    return Err(Decline::new("panic arity"));
                };
                let (value, rep) = self.scalar_wide(argument)?;
                let is_conversation = self
                    .operand_type(argument)
                    .is_ok_and(|ty| self.state.is_sermo_handle(ty));
                if rep == Rep::Record && !is_conversation {
                    // A record keeps its identity to the runtime: a registered fault variant
                    // exits with its own class, not the program-logic one.
                    self.device_barrier()?;
                    if abort {
                        self.abort_with_record(value)?;
                    } else {
                        self.trap_with_record(value)?;
                    }
                } else {
                    let message = self.render_text_operand(value, rep, argument, 0, false)?;
                    // The message is observable output: a pending device fault comes first.
                    self.device_barrier()?;
                    if abort {
                        self.abort_with(message)?;
                    } else {
                        self.trap_with_text(message)?;
                    }
                }
                // Continue in a dead block because MIR still supplies a terminator after panic.
                let dead = self.builder.create_block();
                self.builder.switch_to_block(dead);
                Ok(())
            }
            MirIntrinsic::HostLaneLaunch(launch) => self.runtime_host_lane_launch(launch, call),
            MirIntrinsic::DeviceBlock(op) => self.device_block_marker(*op),
            _ => Err(crate::lower::decline_not_yet!(
                "runtime_call",
                "runtime call"
            )),
        }
    }

    /// Lower a synchronous host lane launch to one sequential body call per lane.
    ///
    /// The extent is read once and clamped to `max(0, extent)`; owned and shared captures are
    /// snapshotted once before the first lane, while mutable captures keep the caller's place so
    /// the body's writes are copied back after every lane and remain visible after the launch.
    /// The lane counter is a scratch temporary redefined from the loop variable each iteration,
    /// so the body call sees an ordinary operand. Projected reference captures are refused
    /// because their addresses cannot stay fixed for the launch's lifetime.
    ///
    /// # Errors
    ///
    /// Missing bodies, failable or generator bodies, projected reference captures, operand
    /// evaluation failures, and body-call refusals return `Decline` after any partial emission.
    pub(super) fn runtime_host_lane_launch(
        &mut self,
        launch: &MirHostLaneLaunch,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let Some((extent_operand, capture_operands)) = call.args.split_first() else {
            return Err(Decline::new("host lane extent operand"));
        };
        if capture_operands.len() != launch.captures.len() {
            return Err(Decline::new("host lane capture arity"));
        }
        let (lane_ty, capture_tys) = {
            let body = self
                .state
                .input
                .program
                .functions
                .iter()
                .find(|function| function.id == launch.body)
                .ok_or_else(|| Decline::new("unknown host lane body"))?;
            if body.error_ty.is_some() {
                return Err(crate::lower::decline_not_yet!(
                    "host_lane_failable_body",
                    "failable host lane body"
                ));
            }
            if body.is_generator {
                return Err(crate::lower::decline_not_yet!(
                    "host_lane_generator_body",
                    "generator host lane body"
                ));
            }
            let Some((lane, captures)) = body.params.split_first() else {
                return Err(Decline::new("host lane body signature"));
            };
            let tys = captures
                .iter()
                .enumerate()
                .map(|(index, param)| self.state.param_type(launch.body, index + 1, param.ty))
                .collect::<Vec<_>>();
            (lane.ty, tys)
        };
        let (extent, extent_rep) = self.scalar(extent_operand)?;
        if extent_rep != Rep::Int {
            return Err(Decline::new("host lane extent representation"));
        }
        let zero = self.builder.ins().iconst(types::I64, 0);
        let extent = self.builder.ins().smax(extent, zero);

        let lane_temp = self.slots.allocate_scratch_temp();
        self.declare(Slot::Temp(lane_temp), Rep::Int, lane_ty);
        let mut args = Vec::with_capacity(1 + capture_operands.len());
        args.push(MirOperand::Temp(lane_temp));
        for ((mode, operand), ty) in launch
            .captures
            .iter()
            .zip(capture_operands)
            .zip(capture_tys)
        {
            match mode {
                MirHostLaneCaptureMode::Owned | MirHostLaneCaptureMode::Ref => {
                    if *mode == MirHostLaneCaptureMode::Ref
                        && let MirOperand::Place(place) = operand
                        && !place.projections.is_empty()
                    {
                        return Err(crate::lower::decline_not_yet!(
                            "host_lane_projected_capture",
                            "projected host lane reference capture"
                        ));
                    }
                    let rep = rep_of(self.state.input.types, ty)?;
                    let scratch = self.slots.allocate_scratch_temp();
                    let slot = Slot::Temp(scratch);
                    self.declare(slot, rep, ty);
                    let (value, have) = self.scalar_pattern(operand)?;
                    if rep != Rep::Unit {
                        let value = self.coerce(value, have, rep)?;
                        // A wide value crosses as a pointer into the source's stack slot, so
                        // defining the scratch with it would alias storage a mutable capture can
                        // overwrite. Copy it into the scratch's own slot once, before the loop.
                        let value =
                            self.copy_wide_into_place(&MirPlace::temp(scratch), value, rep)?;
                        let (variable, _) = self.slot(slot)?;
                        self.define_slot(variable, value);
                    }
                    args.push(MirOperand::Temp(scratch));
                }
                MirHostLaneCaptureMode::MutRef => {
                    let MirOperand::Place(place) = operand else {
                        return Err(Decline::new("host lane mutable capture place"));
                    };
                    if !place.projections.is_empty() {
                        return Err(crate::lower::decline_not_yet!(
                            "host_lane_projected_capture",
                            "projected host lane reference capture"
                        ));
                    }
                    // Keep the caller's place: `call_arguments` passes its address and
                    // `read_back_arguments` copies the body's writes back after every lane.
                    args.push(operand.clone());
                }
            }
        }

        let counter = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(counter, zero);
        let header = self.builder.create_block();
        let lane_block = self.builder.create_block();
        let exit = self.builder.create_block();
        self.builder.ins().jump(header, &[]);
        self.builder.switch_to_block(header);
        let lane = self.builder.use_var(counter);
        let finished = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, lane, extent);
        self.builder
            .ins()
            .brif(finished, exit, &[], lane_block, &[]);
        self.builder.switch_to_block(lane_block);
        let (lane_variable, _) = self.slot(Slot::Temp(lane_temp))?;
        self.define_slot(lane_variable, lane);
        self.call(None, &MirCallee::Function(launch.body), &args)?;
        let one = self.builder.ins().iconst(types::I64, 1);
        let next = self.builder.ins().iadd(lane, one);
        self.builder.def_var(counter, next);
        self.builder.ins().jump(header, &[]);
        self.builder.switch_to_block(exit);
        Ok(())
    }

    /// Lower a constant conversation route, directly dispatching a resolved local Faber handler.
    pub(super) fn runtime_sermo_open(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("sermo open without destination"));
        };
        let [MirOperand::Constant(MirConstant::String(symbol))] = call.args.as_slice() else {
            return Err(Decline::new("sermo route operand"));
        };
        let text = radix_lexer::string_literal::decode_textus_literal(
            self.state.input.interner.resolve(*symbol),
        );
        let handler = self.state.input.structs.handler_targets.get(&text).copied();
        if self.state.input.structs.handler_routes.contains(&text) && handler.is_none() {
            return Err(crate::lower::decline_not_yet!(
                "faber_handler_conversation_route_no_clif_handler_dispatch_table",
                "Faber handler conversation route (no CLIF handler dispatch table)",
            ));
        }
        // The `ad` boundary is where the effect begins (a write, a send, a process start).
        self.device_barrier()?;
        let data = self.state.string_data(text.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let route = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(text.len()).unwrap_or(0));
        let symbol = if handler.is_some() {
            &abi::SERMO_OPEN_HANDLER
        } else {
            &abi::SERMO_OPEN
        };
        let handle = self.call_runtime(symbol, &[route, length])?;
        let handle = handle.ok_or_else(|| Decline::new("sermo open result"))?;
        let no_route = self.builder.ins().iconst(types::I64, 0);
        let unavailable = self.builder.ins().icmp(IntCC::Equal, handle, no_route);
        let fail = self.builder.create_block();
        self.builder.set_cold_block(fail);
        let next = self.builder.create_block();
        self.builder.ins().brif(unavailable, fail, &[], next, &[]);
        self.builder.switch_to_block(fail);
        let message =
            self.text_literal(trap_text::sermo_route_before_provider(&text).as_bytes())?;
        self.trap_with_text(message)?;
        self.builder.switch_to_block(next);
        self.remember_resume_child(Self::base_slot(destination), handle);
        self.define_result(destination, Some(handle), Rep::Record)?;
        if let Some(handler) = handler {
            self.protocol
                .sermo_handlers
                .insert(Self::base_slot(destination), handler);
            let handler_function = self
                .state
                .input
                .program
                .functions
                .iter()
                .find(|function| function.id == handler)
                .ok_or_else(|| Decline::new("missing answer handler"))?;
            if handler_function.params.is_empty() {
                self.invoke_ad_handler(handler, handle, None)?;
            }
        }
        Ok(())
    }

    /// Keep the live directional handle as the physical cursor carrier. Inbound iteration
    /// lowers each receive in its loop condition rather than materializing this cursor.
    fn runtime_sermo_cursor(
        &mut self,
        destination: &MirPlace,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let [receiver] = call.args.as_slice() else {
            return Err(Decline::new("sermo cursor arity"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Record {
            return Err(Decline::new("sermo cursor receiver"));
        }
        let (variable, cursor_rep) = self.place_slot(destination)?;
        if cursor_rep != Rep::List {
            return Err(Decline::new("sermo cursor destination representation"));
        }
        self.define_slot(variable, handle);
        Ok(())
    }

    /// Enqueue one outbound frame on a live send view, trapping if the send half is already closed.
    fn runtime_sermo_send(&mut self, call: &MirRuntimeCall) -> Lowered<()> {
        let [receiver, item] = call.args.as_slice() else {
            return Err(Decline::new("channel send shape"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Record {
            return Err(Decline::new("channel send receiver"));
        }
        let (value, item_rep) = self.operand(item)?;
        if matches!(item_rep, Rep::ByteRef | Rep::ByteView)
            || super::wide_limbs::is_wide_rep(item_rep)
        {
            return Err(crate::lower::decline_not_yet!(
                "channel_send_representation",
                "channel outbound send representation"
            ));
        }
        let tag = match self.operand_type(item) {
            Ok(ty) => Self::cell_tag(self.state.input.types, item_rep, ty)?,
            Err(_) if item_rep == Rep::Unit => abi::TAG_UNIT,
            Err(_) => Self::element_tag(item_rep)?,
        };
        let bits = match value {
            Some(value) => self.element_bits(value, item_rep)?,
            None => self.builder.ins().iconst(types::I64, 0),
        };
        let tag = self.builder.ins().iconst(types::I32, tag);
        let sent = self
            .call_runtime(&abi::SERMO_SEND, &[handle, tag, bits])?
            .ok_or_else(|| Decline::new("channel send result"))?;
        let open = self.builder.ins().iconst(types::I8, 1);
        let closed = self.builder.ins().icmp(IntCC::NotEqual, sent, open);
        self.trap_if(closed, trap_text::SERMO_SEND_HALF_CLOSED)?;
        Ok(())
    }

    /// Consume one inbound value and construct its typed frame record; a null payload selects none.
    fn runtime_sermo_receive(
        &mut self,
        destination: &MirPlace,
        call: &MirRuntimeCall,
        frame: radix_hir::DefId,
    ) -> Lowered<()> {
        let [receiver] = call.args.as_slice() else {
            return Err(Decline::new("sermo receive arity"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Record {
            return Err(Decline::new("sermo receive receiver"));
        }
        let Some(frame_id) = self
            .state
            .input
            .types
            .nullable_inner(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("sermo receive result is not optional"));
        };
        let frame_ty = MirType::semantic(frame_id);
        let resolved_frame = match resolve(self.state.input.types, frame_id) {
            Type::Struct(def) => *def,
            Type::Applied(base, _) => match resolve(self.state.input.types, *base) {
                Type::Struct(def) => *def,
                _ => return Err(Decline::new("sermo receive frame definition")),
            },
            _ => return Err(Decline::new("sermo receive frame type")),
        };
        if resolved_frame != frame {
            return Err(Decline::new("sermo receive frame definition mismatch"));
        }
        // A receive can resume a handler that allocates or collects tensors.
        self.publish_tensors();
        let received = self
            .call_runtime(&abi::SERMO_RECEIVE, &[handle])?
            .ok_or_else(|| Decline::new("sermo receive payload"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let has_frame = self.builder.ins().icmp(IntCC::NotEqual, received, zero);
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Opt {
            return Err(Decline::new("sermo receive destination representation"));
        }
        let present = self.builder.create_block();
        let absent = self.builder.create_block();
        let join = self.builder.create_block();
        self.builder
            .ins()
            .brif(has_frame, present, &[], absent, &[]);
        self.builder.switch_to_block(absent);
        self.builder.def_var(variable, zero);
        self.builder.ins().jump(join, &[]);
        self.builder.switch_to_block(present);
        let frame_name = self
            .state
            .input
            .structs
            .names
            .get(&frame)
            .cloned()
            .unwrap_or_else(|| format!("def{}", frame.0));
        let frame_name = self.text_literal(frame_name.as_bytes())?;
        let struct_flag = self.builder.ins().iconst(types::I32, 0);
        let record = self
            .call_runtime(&abi::RECORD_NEW, &[frame_name, struct_flag])?
            .ok_or_else(|| Decline::new("sermo receive record"))?;
        let order = self
            .state
            .input
            .structs
            .order
            .get(&frame)
            .cloned()
            .ok_or_else(|| Decline::new("sermo receive frame fields"))?;
        for (position, field) in order.iter().enumerate() {
            let field_name = self.state.input.interner.resolve(*field).to_owned();
            let (_, field_ty) = self.field_slot(frame_ty, *field)?;
            let (value, field_rep) = match field_name.as_str() {
                "data" => {
                    let field_rep = rep_of(self.state.input.types, field_ty)?;
                    let value = if field_rep == Rep::Opt {
                        let option_tag = self.builder.ins().iconst(types::I32, abi::TAG_OPT);
                        let tagged_none = self
                            .call_runtime(&abi::UNION_HAS_TAG, &[received, option_tag])?
                            .ok_or_else(|| Decline::new("sermo receive optional tag"))?;
                        let bits = self
                            .call_runtime(&abi::OPT_BITS, &[received])?
                            .ok_or_else(|| Decline::new("sermo receive optional bits"))?;
                        let zero_bits = self.builder.ins().iconst(types::I64, 0);
                        let no_payload = self.builder.ins().icmp(IntCC::Equal, bits, zero_bits);
                        let empty = self.builder.ins().band(tagged_none, no_payload);
                        self.builder.ins().select(empty, zero_bits, received)
                    } else {
                        let bits = self
                            .call_runtime(&abi::OPT_BITS, &[received])?
                            .ok_or_else(|| Decline::new("sermo receive data bits"))?;
                        self.element_value(bits, field_rep)
                    };
                    (value, field_rep)
                }
                "call" => {
                    let route = self
                        .call_runtime(&abi::SERMO_ROUTE, &[handle])?
                        .ok_or_else(|| Decline::new("sermo receive route"))?;
                    let field_rep = rep_of(self.state.input.types, field_ty)?;
                    (self.coerce(route, Rep::Text, field_rep)?, field_rep)
                }
                "parent_id" => {
                    let id = self
                        .call_runtime(&abi::SERMO_ID, &[handle])?
                        .ok_or_else(|| Decline::new("sermo receive id"))?;
                    let field_rep = rep_of(self.state.input.types, field_ty)?;
                    (self.coerce(id, Rep::Text, field_rep)?, field_rep)
                }
                "status" => {
                    let Type::Enum(status_def) =
                        resolve(self.state.input.types, field_ty.semantic_id())
                    else {
                        return Err(Decline::new("sermo receive status type"));
                    };
                    let item = self
                        .state
                        .input
                        .structs
                        .enum_variants
                        .get(status_def)
                        .and_then(|variants| variants.get(1))
                        .copied()
                        .ok_or_else(|| Decline::new("sermo receive item status"))?;
                    let name = self
                        .state
                        .input
                        .structs
                        .names
                        .get(&item)
                        .cloned()
                        .unwrap_or_else(|| format!("def{}", item.0));
                    let name = self.text_literal(name.as_bytes())?;
                    let variant_flag = self.builder.ins().iconst(types::I32, 1);
                    let status = self
                        .call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?
                        .ok_or_else(|| Decline::new("sermo receive status record"))?;
                    (status, Rep::Record)
                }
                _ if rep_of(self.state.input.types, field_ty)? == Rep::Opt => {
                    (self.builder.ins().iconst(types::I64, 0), Rep::Opt)
                }
                _ => return Err(Decline::new("unsupported sermo frame field")),
            };
            let tag = self.cell_tag_value(field_rep, field_ty)?;
            self.set_record_field(record, position, &field_name, tag, value, field_rep, false)?;
        }
        let some = self.wrap_some(record, Rep::Record)?;
        self.builder.def_var(variable, some);
        self.builder.ins().jump(join, &[]);
        self.builder.switch_to_block(join);
        Ok(())
    }

    /// Wrap a conversation terminal as the status enum's fieldless variant.
    ///
    /// The runtime answers the terminal as 0 done, 1 error or 2 cancel; the builtin status
    /// enum carries those variants at positions 4, 5 and 6 — the positions the MIR runner's
    /// `status_variant` selects — and the result crosses as the variant's named record, the
    /// same representation an authored enum construction lowers to.
    fn sermo_status_variant(
        &mut self,
        destination: &MirPlace,
        status_ty: MirType,
        terminal: Value,
    ) -> Lowered<()> {
        const DONE: usize = 4;
        const ERROR: usize = 5;
        const CANCEL: usize = 6;
        let Type::Enum(def) = resolve(self.state.input.types, status_ty.semantic_id()) else {
            return Err(Decline::new("sermo finish status type"));
        };
        let variants = self
            .state
            .input
            .structs
            .enum_variants
            .get(def)
            .cloned()
            .ok_or_else(|| Decline::new("sermo finish status variants"))?;
        let terminal = self.builder.ins().uextend(types::I64, terminal);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let one = self.builder.ins().iconst(types::I64, 1);
        let done = self.builder.ins().icmp(IntCC::Equal, terminal, zero);
        let error = self.builder.ins().icmp(IntCC::Equal, terminal, one);
        let mut names = Vec::with_capacity(3);
        for position in [DONE, ERROR, CANCEL] {
            let variant = variants
                .get(position)
                .copied()
                .ok_or_else(|| Decline::new("sermo finish status variant missing"))?;
            let name = self
                .state
                .input
                .structs
                .names
                .get(&variant)
                .cloned()
                .unwrap_or_else(|| format!("def{}", variant.0));
            names.push(self.text_literal(name.as_bytes())?);
        }
        // Cancel is the remaining terminal: neither done nor error.
        let error_or_cancel = self.builder.ins().select(error, names[1], names[2]);
        let name = self.builder.ins().select(done, names[0], error_or_cancel);
        let variant_flag = self.builder.ins().iconst(types::I32, 1);
        let record = self.call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?;
        let record = record.ok_or_else(|| Decline::new("sermo finish status record"))?;
        self.define_result(destination, Some(record), Rep::Record)
    }

    /// Select nil/integer/boxed-data opener; static Faber routes call their MIR handler directly.
    pub(super) fn runtime_sermo_set_opener(&mut self, call: &MirRuntimeCall) -> Lowered<()> {
        let [handle_operand, opener] = call.args.as_slice() else {
            return Err(Decline::new("sermo opener shape"));
        };
        let handler = match handle_operand {
            MirOperand::Place(place) if place.projections.is_empty() => self
                .protocol
                .sermo_handlers
                .get(&Self::base_slot(place))
                .copied(),
            MirOperand::Temp(temp) => self
                .protocol
                .sermo_handlers
                .get(&Slot::Temp(*temp))
                .copied(),
            _ => None,
        };
        if let Some(handler) = handler {
            let (handle, _) = self.scalar(handle_operand)?;
            self.invoke_ad_handler(handler, handle, Some(opener))?;
            return Ok(());
        }
        let (handle, _) = self.scalar(handle_operand)?;
        match self.operand(opener)? {
            (_, Rep::Unit) => {
                self.call_runtime(&abi::SERMO_SET_OPENER_NIL, &[handle])?;
            }
            (_, Rep::Opt) if matches!(opener, MirOperand::Constant(MirConstant::Nil)) => {
                self.call_runtime(&abi::SERMO_SET_OPENER_NIL, &[handle])?;
            }
            (Some(value), Rep::Int) => {
                let value = self.narrow(value)?;
                self.call_runtime(&abi::SERMO_SET_OPENER_I64, &[handle, value])?;
            }
            (Some(value), Rep::Opt) => {
                // The boxed payload no longer names its element type, so a static
                // `lista<b8>` is folded into one byte argument only when the
                // conversion that built the box said so; other lists (a
                // `[0 ↦ value]` frame, `[id, n]`) cross positionally.
                let symbol = if self.is_byte_list_valor(opener) {
                    &abi::SERMO_SET_OPENER_BYTES
                } else {
                    &abi::SERMO_SET_OPENER_VALOR
                };
                self.call_runtime(symbol, &[handle, value])?;
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "sermo_opener_representation",
                    "sermo opener representation"
                ));
            }
        }
        Ok(())
    }

    /// Invoke a statically resolved `@ ad` handler and cache its reply or textual alternate exit.
    fn invoke_ad_handler(
        &mut self,
        id: MirFunctionId,
        handle: Value,
        opener: Option<&MirOperand>,
    ) -> Lowered<()> {
        let (params, return_ty, error_ty, is_generator) = {
            let function = self
                .state
                .input
                .program
                .functions
                .iter()
                .find(|function| function.id == id)
                .ok_or_else(|| Decline::new("missing answer handler"))?;
            (
                function.params.clone(),
                function.return_ty,
                function.error_ty,
                function.is_generator,
            )
        };
        if params.len() > 1 || params.len() != usize::from(opener.is_some()) {
            return Err(Decline::new("unsupported answer handler opener shape"));
        }
        if let Some(param) = params.first()
            && param.mode == MirParamMode::MutRef
            && !opener.is_some_and(|operand| {
                matches!(operand, MirOperand::Place(_) | MirOperand::Temp(_))
            })
        {
            return Err(crate::lower::decline_not_yet!(
                "answer_handler_mutable_opener",
                "answer handler mutable opener is not yet supported"
            ));
        }
        let param_tys: Vec<MirType> = params
            .iter()
            .enumerate()
            .map(|(index, param)| self.state.param_type(id, index, param.ty))
            .collect();
        let param_reps = params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                super::direct_param_rep(
                    self.state.input.types,
                    param.mode,
                    param_tys[index],
                    self.state.opaque_maps_safe,
                )
            })
            .collect::<Lowered<Vec<_>>>()?;
        let args: Vec<MirOperand> = opener.into_iter().cloned().collect();
        if is_generator {
            if params
                .iter()
                .any(|param| matches!(param.mode, MirParamMode::Ref | MirParamMode::MutRef))
            {
                return Err(crate::lower::decline_not_yet!(
                    "answer_handler_generator_reference",
                    "answer handler generator reference parameter is not yet supported"
                ));
            }
            return self.start_ad_handler_producer(
                id,
                handle,
                &args,
                &param_reps,
                &param_tys,
                return_ty,
                error_ty,
            );
        }
        let result_rep = rep_of(self.state.input.types, return_ty)?;
        if matches!(result_rep, Rep::ByteRef | Rep::ByteView)
            || super::wide_limbs::is_wide_rep(result_rep)
        {
            return Err(crate::lower::decline_not_yet!(
                "answer_handler_reply_representation",
                "answer handler reply representation is not yet supported"
            ));
        }
        let by_address = self.address_flags(id);
        let reference = self.function_ref(id)?;
        let mut values = vec![self.abi.arena()];
        let returns =
            self.call_arguments(&by_address, &args, &param_reps, Some(id), &mut values)?;
        self.publish_tensors();
        let call = self.builder.ins().call(reference, &values);
        let results = self.builder.inst_results(call).to_vec();
        self.read_back_arguments(&args, &returns)?;
        if let Some(error_ty) = error_ty {
            let error_rep = rep_of(self.state.input.types, error_ty)?;
            if error_rep != Rep::Text {
                return Err(crate::lower::decline_not_yet!(
                    "answer_handler_error_representation",
                    "answer handler error representation is not yet supported"
                ));
            }
            let status = *results
                .first()
                .ok_or_else(|| Decline::new("missing answer handler call status"))?;
            let error_value = *results
                .last()
                .ok_or_else(|| Decline::new("missing answer handler error value"))?;
            let failed = self.builder.create_block();
            let succeeded = self.builder.create_block();
            let join = self.builder.create_block();
            self.builder.ins().brif(status, failed, &[], succeeded, &[]);
            self.builder.switch_to_block(succeeded);
            if result_rep == Rep::Unit {
                self.store_ad_handler_reply(handle, return_ty, None, Rep::Unit)?;
            } else {
                let value = *results
                    .get(1)
                    .ok_or_else(|| Decline::new("missing answer handler result"))?;
                self.store_ad_handler_reply(handle, return_ty, Some(value), result_rep)?;
            }
            self.builder.ins().jump(join, &[]);
            self.builder.switch_to_block(failed);
            let error = self.element_value(error_value, error_rep);
            let message = self.element_bits_unpinned(error, error_rep)?;
            self.call_runtime(&abi::SERMO_SET_HANDLER_ERROR, &[handle, message])?;
            self.builder.ins().jump(join, &[]);
            self.builder.switch_to_block(join);
        } else if result_rep == Rep::Unit {
            self.store_ad_handler_reply(handle, return_ty, None, Rep::Unit)?;
        } else {
            let value = *results
                .first()
                .ok_or_else(|| Decline::new("missing answer handler result"))?;
            self.store_ad_handler_reply(handle, return_ty, Some(value), result_rep)?;
        }
        Ok(())
    }

    /// Attach a parked producer whose environment outlives this caller's frame.
    #[allow(clippy::too_many_arguments)]
    fn start_ad_handler_producer(
        &mut self,
        id: MirFunctionId,
        handle: Value,
        args: &[MirOperand],
        params: &[Rep],
        param_tys: &[MirType],
        return_ty: MirType,
        error_ty: Option<MirType>,
    ) -> Lowered<()> {
        let return_rep = rep_of(self.state.input.types, return_ty)?;
        if matches!(return_rep, Rep::Unit | Rep::ByteRef | Rep::ByteView)
            || super::wide_limbs::is_wide_rep(return_rep)
            || params.iter().any(|rep| {
                matches!(rep, Rep::ByteRef | Rep::ByteView) || super::wide_limbs::is_wide_rep(*rep)
            })
            || self.state.closure_environment(id).is_some()
            || error_ty
                .is_some_and(|ty| !matches!(rep_of(self.state.input.types, ty), Ok(Rep::Text)))
        {
            return Err(crate::lower::decline_not_yet!(
                "answer_handler_generator_shape",
                "answer handler generator shape is not yet supported"
            ));
        }
        let reply_tag = Self::cell_tag(self.state.input.types, return_rep, return_ty)?;
        let generator = self
            .state
            .input
            .program
            .indexed_function(&self.state.function_index, id)
            .ok_or_else(|| Decline::new("unknown answer producer"))?;
        let continuation = self.state.continuation_plan(generator);
        let words = u32::try_from(args.len() + 2)
            .ok()
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| Decline::new("answer handler generator environment size overflow"))?;
        let words = continuation.as_ref().map_or(words, |plan| plan.size);
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            words,
            4,
        ));
        let env = self.builder.ins().stack_addr(self.state.pointer, slot, 0);
        let flags = MemFlagsData::new();
        let zero = self.builder.ins().iconst(types::I64, 0);
        for offset in (0..words).step_by(8) {
            self.builder.ins().store(flags, zero, env, offset as i32);
        }
        self.builder.ins().store(flags, self.abi.arena(), env, 0);
        let mut position = 0usize;
        for (index, (arg, want)) in args.iter().zip(params.iter().copied()).enumerate() {
            if want == Rep::Unit {
                continue;
            }
            let (value, have) = self.scalar(arg)?;
            let value =
                self.coerce_call_operand(arg, value, have, want, param_tys.get(index).copied())?;
            let value = if matches!(
                want,
                Rep::List
                    | Rep::PackedBytes
                    | Rep::Record
                    | Rep::Map
                    | Rep::Set
                    | Rep::Opt
                    | Rep::Tuple
            ) {
                let tag = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::element_tag(want)?);
                self.call_runtime(&abi::DUPLICATE, &[tag, value])?
                    .ok_or_else(|| {
                        Decline::new("failed to duplicate answer handler generator opener")
                    })?
            } else {
                if want == Rep::Tensor {
                    self.call_unrooted(&abi::device::TENSOR_PIN, &[value])?;
                }
                value
            };
            let offset = i32::try_from((position + 1) * 16).map_err(|_| {
                Decline::new("answer handler generator environment offset overflow")
            })?;
            self.builder.ins().store(flags, value, env, offset);
            position += 1;
        }
        let body = if continuation.is_some() {
            self.state.resume_body(id)?
        } else {
            self.state.producer_body(id)?
        };
        let reference = self
            .state
            .module
            .declare_func_in_func(body, self.builder.func);
        let body = self.builder.ins().func_addr(self.state.pointer, reference);
        let size = self.builder.ins().iconst(types::I64, i64::from(words));
        let error_offset = if error_ty.is_some() {
            ((position + 1) * 16) as i64
        } else {
            -1
        };
        let error_offset = self.builder.ins().iconst(types::I64, error_offset);
        let reply_tag = self.builder.ins().iconst(types::I32, reply_tag);
        let started = self
            .call_runtime(
                if continuation.is_some() {
                    &abi::SERMO_SET_HANDLER_STACKLESS
                } else {
                    &abi::SERMO_SET_HANDLER_PRODUCER
                },
                &[handle, body, env, size, error_offset, reply_tag],
            )?
            .ok_or_else(|| Decline::new("missing answer handler producer start result"))?;
        self.builder
            .ins()
            .trapz(started, cranelift_codegen::ir::TrapCode::unwrap_user(1));
        Ok(())
    }

    /// Cache one handler reply using the runtime's tagged-value protocol.
    fn store_ad_handler_reply(
        &mut self,
        handle: Value,
        ty: MirType,
        value: Option<Value>,
        rep: Rep,
    ) -> Lowered<()> {
        if matches!(rep, Rep::ByteRef | Rep::ByteView) || super::wide_limbs::is_wide_rep(rep) {
            return Err(crate::lower::decline_not_yet!(
                "answer_handler_reply_representation",
                "answer handler reply representation is not yet supported"
            ));
        }
        let tag = Self::cell_tag(self.state.input.types, rep, ty)?;
        let bits = match value {
            Some(value) => self.element_bits(value, rep)?,
            None => self.builder.ins().iconst(types::I64, 0),
        };
        let tag = self.builder.ins().iconst(types::I32, tag);
        self.call_runtime(&abi::SERMO_SET_HANDLER_REPLY, &[handle, tag, bits])?;
        Ok(())
    }

    /// Publish mutable slots through saved addresses before return.
    pub(super) fn write_back_pointer_params(&mut self) -> Lowered<()> {
        for (slot, address) in self.slots.pointer_params_snapshot() {
            let (variable, rep) = self.slot(slot)?;
            let value = self.builder.use_var(variable);
            let address = self.builder.use_var(address);
            if let Some(bits) = super::wide_limbs::wide_rep_bits(rep) {
                self.copy_wide_to_addr(address, value, bits)?;
            } else {
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), value, address, 0);
            }
        }
        Ok(())
    }

    /// Mutable-address flags; unknown functions give an empty vector.
    pub(super) fn address_flags(&self, id: MirFunctionId) -> Vec<bool> {
        let table = self.state.input.types;
        self.state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .map(|function| {
                (0..function.params.len())
                    .map(|index| pointer_param(table, function, index))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Mutable reference wrappers select indirect-call address arguments.
    pub(super) fn type_address_flags(&self, signature: &radix_types::FuncSig) -> Vec<bool> {
        let table = self.state.input.types;
        signature
            .params
            .iter()
            .map(|param| match table.get(param.ty) {
                Type::Ref(SemanticMutability::Mutable, inner) => {
                    pointer_rep(table, MirType::semantic(*inner))
                }
                _ => false,
            })
            .collect()
    }

    /// Unbox an open-data (`value`/`json`) box into a typed runtime list or packed byte list,
    /// returning a nullable pointer (null when absent, not a list, or mismatched element).
    pub(super) fn unbox_open_list(&mut self, value: Value, target_ty: MirType) -> Lowered<Value> {
        let resolved = resolve(self.state.input.types, target_ty.semantic_id());
        if matches!(
            resolved,
            Type::Primitive(radix_types::Primitive::Bytes) | Type::BoundedBytes { .. }
        ) {
            return self
                .call_runtime(&abi::DYN_PACKED_BYTES, &[value])?
                .ok_or_else(|| Decline::new("open packed bytes result"));
        }
        let (Type::Array(element) | Type::BoundedArray { element, .. }) = resolved else {
            return Err(Decline::new("open list target"));
        };
        match resolve(self.state.input.types, *element) {
            Type::Primitive(radix_types::Primitive::Value | radix_types::Primitive::Json) => self
                .call_runtime(&abi::DYN_LIST, &[value])?
                .ok_or_else(|| Decline::new("open list result")),
            Type::Bits(radix_types::BitsWidth::B8) => self
                .call_runtime(&abi::DYN_PACKED_BYTES, &[value])?
                .ok_or_else(|| Decline::new("open packed bytes result")),
            Type::Struct(def) => {
                let name = self
                    .state
                    .input
                    .structs
                    .names
                    .get(def)
                    .cloned()
                    .ok_or_else(|| Decline::new("open list record name"))?;
                let name = self.text_literal(name.as_bytes())?;
                self.call_runtime(&abi::DYN_RECORD_LIST, &[value, name])?
                    .ok_or_else(|| Decline::new("open record list result"))
            }
            Type::Array(inner) => {
                let kind = self.scalar_element_kind(*inner).ok_or_else(|| {
                    crate::lower::decline_not_yet!(
                        "nested_open_list_element_kind",
                        "nested open list element kind"
                    )
                })?;
                let kind = self.builder.ins().iconst(types::I32, kind);
                self.call_runtime(&abi::DYN_NESTED_SCALAR_LIST, &[value, kind])?
                    .ok_or_else(|| Decline::new("nested open list result"))
            }
            _ => {
                let kind = self.scalar_element_kind(*element).ok_or_else(|| {
                    crate::lower::decline_not_yet!(
                        "open_list_element_kind",
                        "open list element kind"
                    )
                })?;
                let kind = self.builder.ins().iconst(types::I32, kind);
                self.call_runtime(&abi::DYN_SCALAR_LIST, &[value, kind])?
                    .ok_or_else(|| Decline::new("open scalar list result"))
            }
        }
    }

    /// Unbox an open-data (`value`/`json`) box into a typed runtime map, returning a nullable
    /// `*mut Map` (null when the box is absent, not a map, or contains a mismatched entry).
    fn unbox_open_map(&mut self, value: Value, target_ty: MirType) -> Lowered<Value> {
        let Type::Map(key_ty, val_ty) = resolve(self.state.input.types, target_ty.semantic_id())
        else {
            return Err(Decline::new("open map target"));
        };
        let key_ty = *key_ty;
        let val_ty = *val_ty;
        if matches!(
            resolve(self.state.input.types, key_ty),
            Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
        ) && let Some(kind) = self.scalar_element_kind(val_ty)
        {
            let kind = self.builder.ins().iconst(types::I32, kind);
            return self
                .call_runtime(&abi::DYN_SCALAR_MAP, &[value, kind])?
                .ok_or_else(|| Decline::new("open scalar map result"));
        }
        let raw_map = self.coerce(value, Rep::Opt, Rep::Map)?;
        let key_mir = MirType::semantic(key_ty);
        let val_mir = MirType::semantic(val_ty);
        let key_rep = rep_of(self.state.input.types, key_mir)?;
        let val_rep = rep_of(self.state.input.types, val_mir)?;
        let key_tag = self.builder.ins().iconst(
            types::I32,
            Self::cell_tag(self.state.input.types, key_rep, key_mir)?,
        );
        let val_tag = self.builder.ins().iconst(
            types::I32,
            Self::cell_tag(self.state.input.types, val_rep, val_mir)?,
        );
        self.call_runtime(&abi::DYN_MAP_CONVERT, &[raw_map, key_tag, val_tag])?
            .ok_or_else(|| Decline::new("open map convert result"))
    }

    /// Coerce a call argument to its parameter carrier, unboxing open-data (`value`/`json`)
    /// lists and maps into typed collections when the callee expects a typed `list<T>` or `map<K, V>`.
    fn coerce_call_operand(
        &mut self,
        arg: &MirOperand,
        value: Value,
        have: Rep,
        want: Rep,
        param_ty: Option<MirType>,
    ) -> Lowered<Value> {
        if have == Rep::Opt
            && matches!(want, Rep::List | Rep::PackedBytes | Rep::Map)
            && let Some(target_ty) = param_ty
            && self.operand_type(arg).is_ok_and(|source| {
                matches!(
                    resolve(self.state.input.types, source.semantic_id()),
                    Type::Primitive(radix_types::Primitive::Value | radix_types::Primitive::Json)
                )
            })
        {
            let unboxed = if matches!(want, Rep::List | Rep::PackedBytes) {
                self.unbox_open_list(value, target_ty)?
            } else {
                self.unbox_open_map(value, target_ty)?
            };
            let zero = self.builder.ins().iconst(types::I64, 0);
            let absent = self.builder.ins().icmp(IntCC::Equal, unboxed, zero);
            self.trap_if(absent, trap_text::OPTION_NONE_REQUIRED)?;
            return Ok(unboxed);
        }
        self.coerce(value, have, want)
    }

    /// Address arguments use eight-byte cells. Append coercions; return cell/index/carrier
    /// triples for writable place/temp arguments.
    pub(super) fn call_arguments(
        &mut self,
        by_address: &[bool],
        args: &[MirOperand],
        param_reps: &[Rep],
        callee: Option<MirFunctionId>,
        values: &mut Vec<Value>,
    ) -> Lowered<Vec<(StackSlot, usize, Rep, CopyOut)>> {
        let mut returns = Vec::new();
        for (position, arg) in args.iter().enumerate() {
            // A unit parameter has no ABI slot, so its argument crosses as nothing. Read the
            // operand for its placeholder anyway, so a unit-armed trap result is still lowered;
            // a unit argument otherwise adds no value to the call.
            if param_reps.get(position) == Some(&Rep::Unit) {
                self.scalar_pattern(arg)?;
                continue;
            }
            if param_reps.get(position) == Some(&Rep::ByteRef) {
                let (kind, handle) = self.byte_ref_operand(arg)?;
                values.extend([kind, handle]);
                continue;
            }
            let param_ty = callee.and_then(|id| {
                self.state
                    .input
                    .program
                    .functions
                    .iter()
                    .find(|function| function.id == id)
                    .and_then(|function| {
                        function
                            .params
                            .get(position)
                            .map(|param| self.state.param_type(id, position, param.ty))
                    })
            });
            let u64_parameter = param_ty.is_some_and(|ty| {
                super::wide::is_u64_sized(self.state.input.types, ty)
                    || matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::ModularWord(NumericWidth::U64)
                            | Type::SaturatingWord(NumericWidth::U64)
                            | Type::RangedInt {
                                width: NumericWidth::U64,
                                ..
                            }
                            | Type::WitnessRangedInt {
                                width: NumericWidth::U64,
                                ..
                            }
                    )
            });
            // A 64-bit word parameter always crosses as its bit pattern: its exact value may be
            // above `i64::MAX`, whether the argument is a literal, a temp or a local.
            let u64_argument = u64_parameter;
            // U64 arguments cross the native ABI as bit patterns; the callee zero-extends on
            // reads that need their exact mathematical value.
            let (value, have) = if u64_argument
                || callee.is_some_and(|id| self.state.patterns.param(id, position))
            {
                let (value, have) = self.scalar_wide(arg)?;
                if have == Rep::Int {
                    (self.u64_pattern(value)?, have)
                } else {
                    (value, have)
                }
            } else {
                self.scalar(arg)?
            };
            let value = match param_reps.get(position) {
                Some(&Rep::Opt)
                    if have == Rep::Opt
                        && param_ty.is_some_and(|target| {
                            self.json_transfer_type(arg)
                                .is_ok_and(|source| self.json_to_optional(target, source))
                        }) =>
                {
                    self.narrowed_optional_json(value)?
                }
                Some(&Rep::Opt)
                    if have == Rep::Opt
                        && param_ty.is_some_and(|target| {
                            self.json_transfer_type(arg)
                                .is_ok_and(|source| self.json_to_optional(source, target))
                        }) =>
                {
                    self.wrap_optional_json(value)?
                }
                Some(&Rep::Opt) if have != Rep::Opt && have != Rep::Unit => {
                    self.wrap_some_operand(arg, value, have, None, param_ty)?
                }
                Some(want) => self.coerce_call_operand(arg, value, have, *want, param_ty)?,
                None => value,
            };
            if by_address.get(position).copied().unwrap_or(false) {
                let rep = param_reps
                    .get(position)
                    .copied()
                    .ok_or_else(|| Decline::new("reference parameter"))?;
                let writes_back = matches!(arg, MirOperand::Place(_) | MirOperand::Temp(_));
                let pointer = self.state.pointer;
                let (slot, address) = if let Some(bits) = super::wide_limbs::wide_rep_bits(rep) {
                    let slot = self.alloc_wide_stack_slot_raw(bits);
                    let address = self.builder.ins().stack_addr(pointer, slot, 0);
                    self.copy_wide_to_addr(address, value, bits)?;
                    (slot, address)
                } else {
                    let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        8,
                        3,
                    ));
                    let address = self.builder.ins().stack_addr(pointer, slot, 0);
                    self.builder
                        .ins()
                        .store(MemFlagsData::new(), value, address, 0);
                    (slot, address)
                };
                values.push(address);
                if writes_back {
                    let plan = self.copy_out_plan(callee, position, arg)?;
                    returns.push((slot, position, rep, plan));
                }
            } else {
                values.push(value);
            }
        }
        Ok(returns)
    }

    /// Copy call cells to original places/temps, fitting wide storage.
    pub(super) fn read_back_arguments(
        &mut self,
        args: &[MirOperand],
        returns: &[(StackSlot, usize, Rep, CopyOut)],
    ) -> Lowered<()> {
        for (slot, position, rep, plan) in returns {
            let cl = rep
                .cl_type()
                .ok_or_else(|| Decline::new("unit parameter"))?;
            let pointer = self.state.pointer;
            let address = self.builder.ins().stack_addr(pointer, *slot, 0);
            let value = if super::wide_limbs::is_wide_rep(*rep) {
                address
            } else {
                self.builder.ins().load(cl, MemFlagsData::new(), address, 0)
            };
            // Mutable u64 arguments cross the ABI as bit patterns; restore them unsigned.
            let unsigned_u64 = *rep == Rep::Int && self.u64_sized_operand(&args[*position]);
            match &args[*position] {
                MirOperand::Place(place) if place.projections.is_empty() => {
                    let (variable, slot_rep) = self.place_slot(place)?;
                    let (value, rep) = self.union_writeback(value, *rep, slot_rep, plan)?;
                    let wide = self.int_carriers.is_wide_slot(Self::base_slot(place));
                    let value = if wide && unsigned_u64 {
                        self.builder.ins().uextend(types::I128, value)
                    } else {
                        self.fit_int(value, wide && rep == Rep::Int)?
                    };
                    let value = self.copy_wide_into_place(place, value, slot_rep)?;
                    self.define_slot(variable, value);
                }
                MirOperand::Place(place) => {
                    let cell_rep = rep_of(self.state.input.types, self.place_type(place)?)?;
                    let (value, rep) = self.union_writeback(value, *rep, cell_rep, plan)?;
                    self.write_projected(place, value, rep)?
                }
                MirOperand::Temp(id) => {
                    let (variable, slot_rep) = self.slot(Slot::Temp(*id))?;
                    let (value, rep) = self.union_writeback(value, *rep, slot_rep, plan)?;
                    let wide = self.int_carriers.is_wide_slot(Slot::Temp(*id));
                    let value = if wide && unsigned_u64 {
                        self.builder.ins().uextend(types::I128, value)
                    } else {
                        self.fit_int(value, wide && rep == Rep::Int)?
                    };
                    let temp_place = MirPlace::temp(*id);
                    let value = self.copy_wide_into_place(&temp_place, value, slot_rep)?;
                    self.define_slot(variable, value);
                }
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "reference_argument",
                        "reference argument"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Unbox a `mut` union parameter's copy-out cell into the argument's own carrier.
    ///
    /// WHY: the callee crosses a union parameter as a tagged box (tag and payload) over the
    /// caller's address, while the caller's place or temporary keeps the concrete member
    /// carrier it passed; the write-back therefore unboxes the payload, mirroring the
    /// proven-union narrowing an `assign` performs. An argument whose own carrier is the
    /// box (a union-typed place) keeps it, and every other parameter crosses in the
    /// argument's representation already.
    /// EDGE: a `T ∪ nihil` box can hold none; a concrete member argument proves its member
    /// or traps, so a none payload traps (`MUT_UNION_MEMBER_CHANGED`) instead of being
    /// reinterpreted as the argument's carrier.
    fn union_writeback(
        &mut self,
        value: Value,
        param_rep: Rep,
        cell_rep: Rep,
        plan: &CopyOut,
    ) -> Lowered<(Value, Rep)> {
        if param_rep != Rep::Opt || cell_rep == Rep::Opt {
            return Ok((value, param_rep));
        }
        match plan {
            CopyOut::Direct => Ok((value, param_rep)),
            CopyOut::Member(tests) => {
                let mut holds: Option<Value> = None;
                for test in tests {
                    let hit = match test {
                        MemberTest::Tag(tag) => {
                            let tag = self.builder.ins().iconst(types::I32, *tag);
                            self.call_runtime(&abi::UNION_HAS_TAG, &[value, tag])?
                        }
                        MemberTest::Struct(def) => {
                            let name = self
                                .state
                                .input
                                .structs
                                .names
                                .get(def)
                                .ok_or_else(|| Decline::new("union member without a name"))?
                                .clone();
                            let name = self.text_literal(name.as_bytes())?;
                            self.call_runtime(&abi::UNION_IS_STRUCT, &[value, name])?
                        }
                        // The anonymous record's empty name separates it from nominal genus
                        // payloads sharing the structural tag.
                        MemberTest::Record => {
                            let name = self.text_literal(b"")?;
                            self.call_runtime(&abi::UNION_IS_STRUCT, &[value, name])?
                        }
                        // Absence has no payload to unbox into a concrete member carrier; a
                        // family keeps its variant keys here and is not unboxed as one carrier.
                        MemberTest::Nil | MemberTest::Enum(_) => {
                            return Err(Decline::new("union member without a runtime test"));
                        }
                    }
                    .ok_or_else(|| Decline::new("union member test result"))?;
                    holds = Some(match holds {
                        Some(seen) => self.builder.ins().bor(seen, hit),
                        None => hit,
                    });
                }
                let holds =
                    holds.ok_or_else(|| Decline::new("union member without a runtime test"))?;
                let none = self.builder.ins().iconst(types::I8, 0);
                let changed = self.builder.ins().icmp(IntCC::Equal, holds, none);
                self.trap_if(changed, trap_text::MUT_UNION_MEMBER_CHANGED)?;
                self.unbox_union_payload(value, cell_rep)
            }
            CopyOut::Unchecked => self.unbox_union_payload(value, cell_rep),
        }
    }

    /// Payload bits of a proven box in the caller's concrete carrier representation.
    fn unbox_union_payload(&mut self, value: Value, cell_rep: Rep) -> Lowered<(Value, Rep)> {
        let bits = self
            .call_runtime(&abi::OPT_BITS, &[value])?
            .ok_or_else(|| Decline::new("narrowing result"))?;
        Ok((self.element_value(bits, cell_rep), cell_rep))
    }

    /// Plan how one by-address argument's cell returns to the caller's carrier.
    ///
    /// WHY: only a `mut` union parameter crosses in a representation the caller's place
    /// does not share — the callee owns a tagged box while a concrete argument place
    /// keeps its member carrier — so only that parameter narrows on copy-out. Every
    /// other by-address parameter (an optional, an unknown, a handle) stores its cell
    /// back unchanged, exactly as before this planning existed.
    /// EDGE: a union-typed argument keeps the box, so its plan stays `Direct`. A concrete
    /// member argument whose member no runtime test can prove keeps the wider old
    /// behavior only for a callee that cannot exchange the member; a callee that can
    /// refuses here rather than reinterpret another member as the argument's carrier.
    fn copy_out_plan(
        &self,
        callee: Option<MirFunctionId>,
        position: usize,
        arg: &MirOperand,
    ) -> Lowered<CopyOut> {
        let Some(id) = callee else {
            return Ok(CopyOut::Direct);
        };
        let Some(function) = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
        else {
            return Ok(CopyOut::Direct);
        };
        let Some(param) = function.params.get(position) else {
            return Ok(CopyOut::Direct);
        };
        let mut param_id = self.state.param_type(id, position, param.ty).semantic_id();
        let union = loop {
            match self.state.input.types.get(param_id) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => param_id = *inner,
                Type::Union(_) => break true,
                _ => break false,
            }
        };
        let arg_ty = self.operand_type(arg)?;
        if !union || rep_of(self.state.input.types, arg_ty)? == Rep::Opt {
            return Ok(CopyOut::Direct);
        }
        // The tests the argument's own static type admits; a boxed variant record never
        // matches `UNION_IS_STRUCT`, while scalar and tensor payload tags and the anonymous
        // record's empty structural name prove their members.
        let tests = member_tests(self.state.input.types, arg_ty.semantic_id()).filter(|tests| {
            tests.iter().all(|test| match test {
                MemberTest::Tag(_) | MemberTest::Record => true,
                MemberTest::Struct(def) => !self
                    .state
                    .input
                    .structs
                    .enum_variants
                    .values()
                    .any(|variants| variants.contains(def)),
                MemberTest::Nil | MemberTest::Enum(_) => false,
            })
        });
        match tests {
            Some(tests) => Ok(CopyOut::Member(tests)),
            None => {
                if rebinds_local(function, param.local)
                    || forwards_whole_local(function, param.local)
                {
                    return Err(crate::lower::decline_not_yet!(
                        "mutable_union_member_without_a_runtime_test",
                        "mutable union member without a runtime test",
                    ));
                }
                Ok(CopyOut::Unchecked)
            }
        }
    }

    /// Lower `MirIntrinsic::Complex(op)` into its CLIF runtime C-ABI call.
    pub(super) fn complex_op(
        &mut self,
        destination: Option<&MirPlace>,
        op: radix_types::MirComplexOp,
        return_ty: MirType,
        args: &[MirOperand],
    ) -> Lowered<()> {
        use radix_types::MirComplexOp;
        let format = self
            .state
            .input
            .types
            .complex_float_format(return_ty.semantic_id())
            .or_else(|| {
                self.state
                    .input
                    .types
                    .binary_float_format(return_ty.semantic_id())
            })
            .unwrap_or(radix_types::FloatFormat::F64);
        let fmt = self
            .builder
            .ins()
            .iconst(types::I32, Self::pack_float_format(format));
        let (result, rep) = match op {
            MirComplexOp::Neg
            | MirComplexOp::Conj
            | MirComplexOp::Exp
            | MirComplexOp::Ln
            | MirComplexOp::Sqrt
            | MirComplexOp::Sin
            | MirComplexOp::Cos => {
                let [arg] = args else {
                    return Err(Decline::new("unary complex arity"));
                };
                let (val, val_rep) = self.scalar(arg)?;
                if val_rep != Rep::Complex {
                    return Err(Decline::new("unary complex operand representation"));
                }
                let code = match op {
                    MirComplexOp::Neg => 0,
                    MirComplexOp::Conj => 1,
                    MirComplexOp::Exp => 2,
                    MirComplexOp::Ln => 3,
                    MirComplexOp::Sqrt => 4,
                    MirComplexOp::Sin => 5,
                    MirComplexOp::Cos => 6,
                    _ => return Err(Decline::new("unexpected unary complex op")),
                };
                let code_val = self.builder.ins().iconst(types::I32, code);
                let out = self
                    .call_runtime(&abi::COMPLEX_UNARY, &[code_val, val, fmt])?
                    .ok_or_else(|| Decline::new("complex unary result"))?;
                (out, Rep::Complex)
            }
            MirComplexOp::Abs => {
                let [arg] = args else {
                    return Err(Decline::new("complex abs arity"));
                };
                let (val, val_rep) = self.scalar(arg)?;
                if val_rep != Rep::Complex {
                    return Err(Decline::new("complex abs operand representation"));
                }
                let out = self
                    .call_runtime(&abi::COMPLEX_ABS, &[val, fmt])?
                    .ok_or_else(|| Decline::new("complex abs result"))?;
                (out, Rep::Float)
            }
            MirComplexOp::Add | MirComplexOp::Sub | MirComplexOp::Mul | MirComplexOp::Div => {
                let [lhs_arg, rhs_arg] = args else {
                    return Err(Decline::new("binary complex arity"));
                };
                let (lhs, lhs_rep) = self.scalar(lhs_arg)?;
                let (rhs, rhs_rep) = self.scalar(rhs_arg)?;
                if lhs_rep != Rep::Complex || rhs_rep != Rep::Complex {
                    return Err(Decline::new("binary complex operand representation"));
                }
                let code = match op {
                    MirComplexOp::Add => 0,
                    MirComplexOp::Sub => 1,
                    MirComplexOp::Mul => 2,
                    MirComplexOp::Div => 3,
                    _ => return Err(Decline::new("unexpected binary complex op")),
                };
                let code_val = self.builder.ins().iconst(types::I32, code);
                let out = self
                    .call_runtime(&abi::COMPLEX_BINARY, &[code_val, lhs, rhs, fmt])?
                    .ok_or_else(|| Decline::new("complex binary result"))?;
                (out, Rep::Complex)
            }
            MirComplexOp::Eq
            | MirComplexOp::Ne
            | MirComplexOp::ApproxEq
            | MirComplexOp::ApproxNe => {
                let [lhs_arg, rhs_arg] = args else {
                    return Err(Decline::new("complex cmp arity"));
                };
                let (lhs, lhs_rep) = self.scalar(lhs_arg)?;
                let (rhs, rhs_rep) = self.scalar(rhs_arg)?;
                if lhs_rep != Rep::Complex || rhs_rep != Rep::Complex {
                    return Err(Decline::new("complex cmp operand representation"));
                }
                let code = match op {
                    MirComplexOp::Eq => 0,
                    MirComplexOp::Ne => 1,
                    MirComplexOp::ApproxEq => 2,
                    MirComplexOp::ApproxNe => 3,
                    _ => return Err(Decline::new("unexpected complex cmp op")),
                };
                let code_val = self.builder.ins().iconst(types::I32, code);
                let out = self
                    .call_runtime(&abi::COMPLEX_CMP, &[code_val, lhs, rhs])?
                    .ok_or_else(|| Decline::new("complex cmp result"))?;
                (out, Rep::Bool)
            }
        };
        if let Some(destination) = destination {
            self.define_result(destination, Some(result), rep)?;
        }
        Ok(())
    }
}

/// The copy-out one by-address argument's cell needs when the call returns.
#[derive(Clone)]
pub(super) enum CopyOut {
    /// The cell crosses in the argument's own representation, or the argument keeps the
    /// box: store the returned value unchanged.
    Direct,
    /// A `mut` union parameter over a concrete member argument: unbox the payload after
    /// proving the box still holds that member, trapping on a different member rather
    /// than reinterpreting its payload as the argument's carrier.
    Member(Vec<MemberTest>),
    /// A `mut` union parameter over a concrete member argument no runtime test can
    /// prove: unbox unchecked. The plan builder refused every callee that could have
    /// exchanged the member, so the box still holds the argument's own member.
    Unchecked,
}
