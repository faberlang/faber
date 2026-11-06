//! Calls: direct, indirect and failable calls, argument passing with pointer write-back
//! and read-back, pattern results, and eager generator collection.

use super::*;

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
            MirCallee::Definition { .. } => return Err(Decline::new("indirect call")),
        };
        // Dispatch targets route through the device-session bridge, never a local body.
        if self.state.device_target(id) {
            return self.device_call(destination, id, args);
        }
        let reference = self.function_ref(id)?;
        let (params, result_rep): (Vec<Rep>, Rep) = {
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
                    rep_of(
                        self.state.input.types,
                        self.state.param_type(id, index, param.ty),
                    )
                })
                .collect::<Lowered<_>>()?;
            (params, rep_of(self.state.input.types, callee.return_ty)?)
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
            return Err(Decline::new("direct call of a generator"));
        }
        let mut values = Vec::with_capacity(args.len() + 2);
        values.push(self.arena.expect("arena entry parameter"));
        values.extend(environment);
        let by_address = self.address_flags(id);
        let returns = self.call_arguments(&by_address, args, &params, Some(id), &mut values)?;
        self.publish_tensors();
        let call = self.builder.ins().call(reference, &values);
        let results = self.builder.inst_results(call).to_vec();
        self.read_back_arguments(args, &returns)?;
        if let Some(destination) = destination
            && let Some(result) = results.first()
        {
            // WHY: MIR widens implicitly by slot type; a `T` result stored in a `T ∪ none` slot
            // must be boxed here, as indirect and failable calls already do.
            let (variable, slot_rep) = self.place_slot(destination)?;
            let result = self.coerce(*result, result_rep, slot_rep)?;
            let result = self.pattern_result(destination, result);
            self.builder.def_var(variable, result);
        }
        Ok(())
    }

    /// A call result stored in an exact slot: the callee handed over a `u64` pattern, which the
    /// slot holds zero-extended.
    pub(super) fn pattern_result(&mut self, destination: &MirPlace, result: Value) -> Value {
        if !self.is_wide(result) && self.wide_slots.contains(&Self::base_slot(destination)) {
            self.builder.ins().uextend(types::I128, result)
        } else {
            result
        }
    }

    /// Eagerly collect a unique generator; no suspension survives.
    pub(super) fn cursor_stream(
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
            return Err(Decline::new("ambiguous generator"));
        };
        if !target.is_generator {
            return Err(Decline::new("cursor stream of a non-generator"));
        }
        let id = target.id;
        let params: Vec<Rep> = target
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                rep_of(
                    self.state.input.types,
                    self.state.param_type(id, index, param.ty),
                )
            })
            .collect::<Lowered<_>>()?;
        let reference = self.function_ref(id)?;
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        let mut values = vec![self.arena.expect("arena entry parameter"), list];
        for (position, arg) in args.iter().enumerate() {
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
        if slot_rep != Rep::List {
            return Err(Decline::new("cursor stream destination"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Require a function object/type; coerce retained results.
    pub(super) fn indirect_call(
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
            && let Some((result, result_rep)) = result
        {
            let (variable, slot_rep) = self.place_slot(destination)?;
            let result = self.coerce(result, result_rep, slot_rep)?;
            self.builder.def_var(variable, result);
        }
        Ok(())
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
        let (target, param_reps, result_rep, error_rep, abi_signature, indirect_flags) =
            match callee {
                MirCallee::Value(operand) => self.try_indirect_target(operand)?,
                _ => self.try_direct_target(callee)?,
            };
        let mut values = Vec::with_capacity(args.len() + 2);
        values.push(self.arena.expect("arena entry parameter"));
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
        let error_target = self.block(error_block)?;
        let failed = self.builder.create_block();
        let succeeded = self.builder.create_block();
        self.builder.ins().brif(status, failed, &[], succeeded, &[]);

        self.builder.switch_to_block(succeeded);
        self.read_back_arguments(args, &returns)?;
        if let (Some(destination), true) = (destination, result_rep != Rep::Unit) {
            let result = *results
                .get(1)
                .ok_or_else(|| Decline::new("failable call result"))?;
            let (variable, slot_rep) = self.place_slot(destination)?;
            let result = self.coerce(result, result_rep, slot_rep)?;
            let result = self.pattern_result(destination, result);
            self.builder.def_var(variable, result);
        }
        self.builder.ins().jump(ok_target, &[]);

        self.builder.switch_to_block(failed);
        self.read_back_arguments(args, &returns)?;
        let (variable, slot_rep) = self.place_slot(error_place)?;
        let error = self.element_value(payload, error_rep);
        let error = self.coerce(error, error_rep, slot_rep)?;
        self.builder.def_var(variable, error);
        self.builder.ins().jump(error_target, &[]);
        Ok(())
    }

    /// Resolve failable direct/closure targets; generic/ambiguous calls decline.
    pub(super) fn try_direct_target(&mut self, callee: &MirCallee) -> Lowered<TryCallInfo> {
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
            _ => return Err(Decline::new("indirect call")),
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
            .map(|(index, param)| rep_of(types_table, self.state.param_type(id, index, param.ty)))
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
    pub(super) fn try_indirect_target(&mut self, operand: &MirOperand) -> Lowered<TryCallInfo> {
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
            let rep = rep_of(
                types_table,
                MirType::semantic(param_value_type(types_table, param.ty)),
            )?;
            let Some(cl) = rep.cl_type() else {
                return Err(Decline::new("unit parameter"));
            };
            let cl = if flags.get(position).copied().unwrap_or(false) {
                types::I64
            } else {
                cl
            };
            abi_signature.params.push(AbiParam::new(cl));
            params.push(rep);
        }
        let result = rep_of(types_table, MirType::semantic(signature.ret))?;
        let error = rep_of(types_table, MirType::semantic(err))?;
        abi_signature.returns.push(AbiParam::new(types::I8));
        if let Some(cl) = result.cl_type() {
            abi_signature.returns.push(AbiParam::new(cl));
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

    /// Publish mutable slots through saved addresses before return.
    pub(super) fn write_back_pointer_params(&mut self) -> Lowered<()> {
        for (slot, address) in self.pointer_params.clone() {
            let (variable, _) = self.slot(slot)?;
            let value = self.builder.use_var(variable);
            let address = self.builder.use_var(address);
            self.builder
                .ins()
                .store(MemFlagsData::new(), value, address, 0);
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

    /// Address arguments use eight-byte cells. Append coercions; return cell/index/carrier triples
    /// for writable place/temp arguments.
    pub(super) fn call_arguments(
        &mut self,
        by_address: &[bool],
        args: &[MirOperand],
        param_reps: &[Rep],
        callee: Option<MirFunctionId>,
        values: &mut Vec<Value>,
    ) -> Lowered<Vec<(StackSlot, usize, Rep)>> {
        let mut returns = Vec::new();
        for (position, arg) in args.iter().enumerate() {
            // A parameter that takes an exact `u64` as its pattern receives the pattern of the
            // exact value, which no `i64` narrowing could carry.
            let (value, have) = if callee.is_some_and(|id| self.state.patterns.param(id, position))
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
                Some(want) => self.coerce(value, have, *want)?,
                None => value,
            };
            if by_address.get(position).copied().unwrap_or(false) {
                let rep = param_reps
                    .get(position)
                    .copied()
                    .ok_or_else(|| Decline::new("reference parameter"))?;
                let writes_back = matches!(arg, MirOperand::Place(_) | MirOperand::Temp(_));
                let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    8,
                    3,
                ));
                let pointer = self.state.pointer;
                let address = self.builder.ins().stack_addr(pointer, slot, 0);
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), value, address, 0);
                values.push(address);
                if writes_back {
                    returns.push((slot, position, rep));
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
        returns: &[(StackSlot, usize, Rep)],
    ) -> Lowered<()> {
        for (slot, position, rep) in returns {
            let cl = rep
                .cl_type()
                .ok_or_else(|| Decline::new("unit parameter"))?;
            let pointer = self.state.pointer;
            let address = self.builder.ins().stack_addr(pointer, *slot, 0);
            let value = self.builder.ins().load(cl, MemFlagsData::new(), address, 0);
            match &args[*position] {
                MirOperand::Place(place) if place.projections.is_empty() => {
                    let (variable, _) = self.place_slot(place)?;
                    let wide = self.wide_slots.contains(&Self::base_slot(place));
                    let value = self.fit_int(value, wide && *rep == Rep::Int)?;
                    self.builder.def_var(variable, value);
                }
                MirOperand::Place(place) => self.write_projected(place, value, *rep)?,
                MirOperand::Temp(id) => {
                    let (variable, _) = self.slot(Slot::Temp(*id))?;
                    let wide = self.wide_slots.contains(&Slot::Temp(*id));
                    let value = self.fit_int(value, wide && *rep == Rep::Int)?;
                    self.builder.def_var(variable, value);
                }
                _ => return Err(Decline::new("reference argument")),
            }
        }
        Ok(())
    }
}
