use super::{
    BitsWidth, Block, Decline, FunctionLower, FxHashSet, InstBuilder, Lowered, MirConversion,
    MirIntrinsic, MirOperand, MirPlace, MirProgram, MirSermoOp, MirStatementKind, MirType,
    ModuleState, Primitive, Rep, Type, TypeId, TypeTable, Value, abi, convert, resolve, trap_text,
    types,
};

/// Use `SermoOpen` result types as conversation identities.
pub(super) fn sermo_handle_types(program: &MirProgram) -> FxHashSet<TypeId> {
    let mut handles = FxHashSet::default();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                    && matches!(call.intrinsic, MirIntrinsic::SermoOpen)
                {
                    handles.insert(call.return_ty.semantic_id());
                }
            }
        }
    }
    handles
}

/// Peel aliases and view payloads to the builtin struct definition a directional view carries.
///
/// WHY: the type table carries no `meus`/`tuus` identity, so a view is recognized by the
/// definition its carrier resolves to, the same evidence the MIR validator compares against.
pub(crate) fn directional_view_def(types: &TypeTable, ty: MirType) -> Option<radix_hir::DefId> {
    let mut id = ty.semantic_id();
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    match types.get(id) {
        Type::Struct(def) => Some(*def),
        Type::Applied(base, _) => {
            let mut base = *base;
            while let Type::Alias(_, inner) = types.get(base) {
                base = *inner;
            }
            match types.get(base) {
                Type::Struct(def) => Some(*def),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The outbound (`meus`) view's struct identity, as this program derives its outbound views.
///
/// WHY: MIR lowers `meus.fini` and `tuus.fini` to one `Finish` tag, and only the `ViewMeus`
/// result tells the halves apart; a program that derives no outbound view cannot finish one.
pub(crate) fn outbound_view_def(
    types: &TypeTable,
    program: &MirProgram,
) -> Option<radix_hir::DefId> {
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                    && matches!(call.intrinsic, MirIntrinsic::Sermo(MirSermoOp::ViewMeus))
                {
                    return directional_view_def(types, call.return_ty);
                }
            }
        }
    }
    None
}

impl ModuleState<'_> {
    /// Resolve aliases before testing collected conversation identities.
    pub(super) fn is_sermo_handle(&self, ty: MirType) -> bool {
        let mut id = ty.semantic_id();
        while let Type::Alias(_, inner) = self.input.types.get(id) {
            id = *inner;
        }
        self.sermo_handles.contains(&id)
    }

    /// Whether a receiver type resolves to this program's outbound view identity.
    ///
    /// WHY: `None` (no outbound view anywhere) must not match a receiver that also resolves to
    /// no definition, so both sides have to resolve before they compare.
    pub(super) fn is_outbound_view(&self, ty: MirType) -> bool {
        match (
            self.outbound_view,
            directional_view_def(self.input.types, ty),
        ) {
            (Some(derived), Some(receiver)) => derived == receiver,
            (_, _) => false,
        }
    }
}

impl FunctionLower<'_, '_> {
    /// Materialize supported reply types, then handle recovery/faults/capacity. Unrecovered faults
    /// require text/open-data errors or abort in plain functions.
    pub(super) fn sermo_convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        /// Reply families selected by semantic target, not destination carrier.
        enum Reply {
            Drain,
            Int,
            Float,
            Bool,
            Text,
            Bytes,
            Ints,
            Strs,
            Valor,
            Instant,
        }
        let types = self.state.input.types;
        let target = resolve(types, conversion.target_ty.semantic_id()).clone();
        let list_capacity = match &target {
            Type::BoundedArray { capacity, .. } => match types.get_index(*capacity) {
                radix_types::IndexExpr::Literal(capacity) => Some(*capacity),
                _ => return Err(Decline::not_yet("bounded sermo list capacity")),
            },
            _ => None,
        };
        let reply = match &target {
            Type::Primitive(Primitive::Vacuum) => Reply::Drain,
            Type::Primitive(Primitive::Numerus) => Reply::Int,
            Type::Primitive(Primitive::Fractus) => Reply::Float,
            Type::Primitive(Primitive::Bivalens) => Reply::Bool,
            Type::Primitive(Primitive::Textus) => Reply::Text,
            Type::Primitive(Primitive::Valor | Primitive::Json) => Reply::Valor,
            Type::Primitive(Primitive::Instans) | Type::SizedInstans(_) => Reply::Instant,
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                match resolve(types, *element) {
                    Type::Primitive(Primitive::Textus) => Reply::Strs,
                    Type::Bits(BitsWidth::B8) => Reply::Bytes,
                    Type::Primitive(Primitive::Numerus) => Reply::Ints,
                    _ => return Err(Decline::not_yet("sermo materialization target")),
                }
            }
            _ => return Err(Decline::not_yet("sermo materialization target")),
        };
        let (handle, _rep) = self.scalar(argument)?;
        let region = self.recovery_region(conversion);
        let crossing = conversion.recovery.is_none();
        if crossing && !matches!(self.error_rep, None | Some(Rep::Opt | Rep::Text)) {
            return Err(Decline::not_yet("sermo fault channel"));
        }
        let Some(destination) = destination else {
            if !matches!(reply, Reply::Drain) {
                return Err(Decline::new("conversion without destination"));
            }
            self.call_runtime(&abi::SERMO_DRAIN, &[handle])?;
            self.sermo_recovery_branch(handle, conversion)?;
            if crossing {
                self.sermo_fault_crossing(handle)?;
            }
            return Ok(());
        };
        let mut list_fallback = None;
        let (value, rep) = match reply {
            Reply::Drain => {
                self.call_runtime(&abi::SERMO_DRAIN, &[handle])?;
                self.sermo_recovery_branch(handle, conversion)?;
                if crossing {
                    self.sermo_fault_crossing(handle)?;
                }
                return self.define_result(destination, None, Rep::Unit);
            }
            Reply::Int => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_I64, &[handle, fallback])?,
                    Rep::Int,
                )
            }
            Reply::Float => {
                let default = self.builder.ins().f64const(0.0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_F64, &[handle, fallback])?,
                    Rep::Float,
                )
            }
            Reply::Bool => {
                let default = self.builder.ins().iconst(types::I8, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_I8, &[handle, fallback])?,
                    Rep::Bool,
                )
            }
            Reply::Text => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_TEXT, &[handle, fallback])?,
                    Rep::Text,
                )
            }
            Reply::Bytes => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                list_fallback = Some(fallback);
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_BYTES, &[handle, fallback])?,
                    Rep::List,
                )
            }
            Reply::Ints => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                list_fallback = Some(fallback);
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_INTS, &[handle, fallback])?,
                    Rep::List,
                )
            }
            Reply::Strs => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                list_fallback = Some(fallback);
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_STRS, &[handle, fallback])?,
                    Rep::List,
                )
            }
            Reply::Valor => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_VALOR, &[handle, fallback])?,
                    Rep::Opt,
                )
            }
            Reply::Instant => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                let mut epoch = self
                    .call_runtime(&abi::SERMO_MATERIALIZE_I64, &[handle, fallback])?
                    .ok_or_else(|| Decline::new("sermo materialize result"))?;
                if crossing {
                    self.sermo_fault_crossing(handle)?;
                } else {
                    epoch = self.finish_sermo_region(handle, epoch, Rep::Int, region)?;
                }
                let convert::Num::Ins(code) =
                    convert::num_of(types, conversion.target_ty.semantic_id())
                        .ok_or_else(|| Decline::new("sermo instant precision"))?
                else {
                    return Err(Decline::not_yet("sermo instant precision"));
                };
                let code = self.builder.ins().iconst(types::I32, code);
                let instant = self
                    .call_runtime(&abi::INS_FROM_EPOCH, &[epoch, code])?
                    .ok_or_else(|| Decline::new("instant result"))?;
                return self.define_result(destination, Some(instant), Rep::Ins);
            }
        };
        if crossing {
            self.sermo_fault_crossing(handle)?;
        }
        let value = value.ok_or_else(|| Decline::new("sermo materialize result"))?;
        let value = self.finish_sermo_region(handle, value, rep, region)?;
        let value = if rep == Rep::List {
            let recovery = match (&conversion.recovery, region, list_fallback) {
                (Some(_), None, Some(fallback)) => Some((fallback, Rep::List)),
                _ => None,
            };
            let failed =
                self.over_capacity(value, list_capacity, trap_text::LIST_TO_BOUNDED_FAILED)?;
            self.finish_conversion(value, failed, recovery, Rep::List, region)?
        } else {
            value
        };
        let (variable, slot_rep) = self.place_slot(destination)?;
        let value = self.coerce(value, rep, slot_rep)?;
        self.builder.def_var(variable, value);
        Ok(())
    }

    /// Detached root for a recovery temp, or `None` when no region is known.
    pub(super) fn sermo_recovery_block(&self, conversion: &MirConversion) -> Option<Block> {
        let MirOperand::Temp(id) = conversion.recovery.as_ref()? else {
            return None;
        };
        let region = self.recovery_regions.get(id)?;
        self.blocks.get(region).copied()
    }

    /// Enter detached recovery on failure; its tail assigns the result and joins success.
    pub(super) fn sermo_recovery_branch(
        &mut self,
        handle: Value,
        conversion: &MirConversion,
    ) -> Lowered<()> {
        let Some(recovery) = self.sermo_recovery_block(conversion) else {
            return Ok(());
        };
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo recovery state"))?;
        let next = self.builder.create_block();
        self.builder.ins().brif(failed, recovery, &[], next, &[]);
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Lower the recovery operand eagerly unless it names a detached recovery region.
    ///
    /// The runtime still needs a payload argument on a failed materialization; for a detached
    /// region that value is dead because the failure flag branches to the region before storing.
    pub(super) fn sermo_fallback(
        &mut self,
        conversion: &MirConversion,
        default: Value,
    ) -> Lowered<Value> {
        Ok(
            match (&conversion.recovery, self.recovery_region(conversion)) {
                (Some(recovery), None) => self.scalar(recovery)?.0,
                _ => default,
            },
        )
    }

    /// Route a failed leaf materialization into its detached recovery region.
    pub(super) fn finish_sermo_region(
        &mut self,
        handle: Value,
        value: Value,
        rep: Rep,
        region: Option<Block>,
    ) -> Lowered<Value> {
        let Some(region) = region else {
            return Ok(value);
        };
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo fault state"))?;
        self.finish_conversion(
            value,
            Some((
                failed,
                convert::Failure::Static(trap_text::SERMO_MATERIALIZATION_FAILED),
            )),
            None,
            rep,
            Some(region),
        )
    }

    /// Return `{kind, path}` open-data or message-text faults; plain functions abort.
    pub(super) fn sermo_fault_crossing(&mut self, handle: Value) -> Lowered<()> {
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo fault state"))?;
        let fault = self.builder.create_block();
        self.builder.set_cold_block(fault);
        let next = self.builder.create_block();
        self.builder.ins().brif(failed, fault, &[], next, &[]);
        self.builder.switch_to_block(fault);
        match self.error_rep {
            Some(Rep::Opt) => {
                let record = self
                    .call_runtime(&abi::SERMO_FAULT_RECORD, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault record"))?;
                self.error_return(record, Rep::Opt)?;
            }
            Some(Rep::Text) => {
                let message = self
                    .call_runtime(&abi::SERMO_FAULT_MESSAGE, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault message"))?;
                self.error_return(message, Rep::Text)?;
            }
            None => {
                let message = self
                    .call_runtime(&abi::SERMO_FAULT_MESSAGE, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault message"))?;
                self.trap_with_text(message)?;
            }
            Some(_) => return Err(Decline::not_yet("sermo fault channel")),
        }
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Write back parameters; return failed status, inactive result and error bits.
    pub(super) fn error_return(&mut self, value: Value, error_rep: Rep) -> Lowered<()> {
        let payload = self.element_bits(value, error_rep);
        self.write_back_pointer_params()?;
        let mut results = vec![self.builder.ins().iconst(types::I8, 1)];
        if let Some(zero) = self.zero(self.ret_rep) {
            results.push(zero);
        }
        results.push(payload);
        self.leave_function_frame()?;
        self.builder.ins().return_(&results);
        Ok(())
    }
}
