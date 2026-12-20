use super::{
    BitsWidth, Block, Decline, FunctionLower, FxHashSet, InstBuilder, IntCC, Lowered,
    MirConversion, MirIntrinsic, MirOperand, MirPlace, MirProgram, MirStatementKind, MirType,
    ModuleState, Primitive, Rep, Type, TypeId, Value, abi, convert, resolve, trap_text, types,
};
use crate::lower::conversion_payload::label;

/// Use `SermoOpen` result types as conversation identities.
pub(super) fn sermo_handle_types(program: &MirProgram) -> FxHashSet<TypeId> {
    let mut handles = FxHashSet::default();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                    && matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                {
                    handles.insert(call.return_ty.semantic_id());
                }
            }
        }
    }
    handles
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
            List(i64),
            Valor,
            Boxed(Rep),
            Instant,
        }
        let types = self.state.input.types;
        let target = resolve(types, conversion.target_ty.semantic_id()).clone();
        let list_capacity = match &target {
            Type::BoundedArray { capacity, .. } => match types.get_index(*capacity) {
                radix_types::IndexExpr::Literal(capacity) => Some(*capacity),
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "bounded_sermo_list_capacity",
                        "bounded sermo list capacity"
                    ));
                }
            },
            _ => None,
        };
        let reply = match &target {
            Type::Primitive(Primitive::Void) => Reply::Drain,
            Type::Primitive(primitive)
                if super::bare_integer(*primitive)
                    .is_some_and(|(_, width)| width == radix_types::NumericWidth::I64) =>
            {
                Reply::Int
            }
            Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::I8
                | radix_types::NumericWidth::I16
                | radix_types::NumericWidth::I32
                | radix_types::NumericWidth::I64,
            ) => Reply::Int,
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(
                Primitive::Float,
                radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64,
            ) => Reply::Float,
            Type::Primitive(Primitive::Bool) => Reply::Bool,
            Type::Primitive(Primitive::String) => Reply::Text,
            Type::Primitive(Primitive::Value | Primitive::Json) => Reply::Valor,
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => Reply::Instant,
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                match resolve(types, *element) {
                    Type::Primitive(Primitive::String) => Reply::Strs,
                    Type::Bits(BitsWidth::B8) => Reply::Bytes,
                    Type::Primitive(primitive)
                        if super::bare_integer(*primitive)
                            .is_some_and(|(_, width)| width == radix_types::NumericWidth::I64) =>
                    {
                        Reply::Ints
                    }
                    _ => {
                        let elem_ty = MirType::semantic(*element);
                        let elem_rep = super::rep_of(types, elem_ty)?;
                        if matches!(elem_rep, Rep::Unit | Rep::ByteView | Rep::ByteRef)
                            || super::wide_limbs::is_wide_rep(elem_rep)
                        {
                            return Err(crate::lower::decline_not_yet!(
                                "sermo_materialization_target",
                                "sermo materialization target"
                            ));
                        }
                        let elem_tag = Self::cell_tag(types, elem_rep, elem_ty)?;
                        Reply::List(elem_tag)
                    }
                }
            }
            _ => match super::rep_of(types, conversion.target_ty)? {
                Rep::Opt => Reply::Valor,
                rep @ (Rep::Record | Rep::Map | Rep::Set | Rep::Tuple) => Reply::Boxed(rep),
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "sermo_materialization_target",
                        "sermo materialization target"
                    ));
                }
            },
        };
        let (handle, _rep) = self.scalar(argument)?;
        let region = self.recovery_region(conversion);
        let crossing = conversion.recovery.is_none();
        if crossing && !self.abi.error_exit().accepts_sermo_crossing() {
            return Err(crate::lower::decline_not_yet!(
                "sermo_fault_channel",
                "sermo fault channel"
            ));
        }
        // Materialization can resume a generator handler whose body allocates or collects tensors.
        self.publish_tensors();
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
        let mut integer_status = None;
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
                let convert::Num::Int(kind) =
                    convert::num_of(types, conversion.target_ty.semantic_id())
                        .ok_or_else(|| Decline::new("conversation integer target"))?
                else {
                    return Err(Decline::new("conversation integer target"));
                };
                let low = self.builder.ins().iconst(types::I64, kind.low);
                let high = self.builder.ins().iconst(types::I64, kind.high);
                let result = self.call_runtime(
                    &abi::SERMO_MATERIALIZE_INTEGER,
                    &[handle, fallback, low, high],
                )?;
                integer_status = self.call_runtime(&abi::SERMO_INTEGER_STATUS, &[handle])?;
                (result, Rep::Int)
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
                    self.call_runtime(&abi::SERMO_MATERIALIZE_PACKED_BYTES, &[handle, fallback])?,
                    Rep::PackedBytes,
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
            Reply::List(elem_tag) => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                let tag = self.builder.ins().iconst(types::I32, elem_tag);
                list_fallback = Some(fallback);
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_LIST, &[handle, fallback, tag])?,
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
            Reply::Boxed(box_rep) => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                let null_box = self.builder.ins().iconst(types::I64, 0);
                let boxed = self
                    .call_runtime(&abi::SERMO_MATERIALIZE_VALOR, &[handle, null_box])?
                    .ok_or_else(|| Decline::new("sermo materialize valor"))?;
                (
                    self.call_runtime(&abi::OPT_BITS_OR, &[boxed, fallback])?,
                    box_rep,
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
                    return Err(crate::lower::decline_not_yet!(
                        "sermo_instant_precision",
                        "sermo instant precision"
                    ));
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
        let value = if rep == Rep::Float
            && super::rounds_f32(self.state.input.types, conversion.target_ty)
        {
            self.round_f32_keeping_nan(value)
        } else {
            value
        };
        let value = if let Some(status) = integer_status {
            let failed = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
            let recovery = match (&conversion.recovery, region) {
                (Some(operand), None) => Some(self.scalar(operand)?),
                _ => None,
            };
            self.finish_conversion(
                value,
                Some((failed, convert::Failure::Code(status))),
                recovery,
                Rep::Int,
                region,
            )?
        } else {
            value
        };
        let value = if matches!(rep, Rep::List | Rep::PackedBytes) {
            let recovery = match (&conversion.recovery, region, list_fallback) {
                (Some(_), None, Some(fallback)) => Some((fallback, rep)),
                _ => None,
            };
            let failed = if rep == Rep::PackedBytes {
                self.over_packed_capacity(
                    value,
                    list_capacity,
                    convert::Failure::Site {
                        message: trap_text::LIST_TO_BOUNDED_FAILED,
                        variant: "OutOfRange",
                        from: label::LIST,
                        to: label::LIST,
                    },
                )?
            } else {
                self.over_capacity(
                    value,
                    list_capacity,
                    convert::Failure::Site {
                        message: trap_text::LIST_TO_BOUNDED_FAILED,
                        variant: "OutOfRange",
                        from: label::LIST,
                        to: label::LIST,
                    },
                )?
            };
            self.finish_conversion(value, failed, recovery, rep, region)?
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
        self.cfg.recovery_block(*id)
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
        match self.abi.error_rep() {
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
            Some(_) => {
                return Err(crate::lower::decline_not_yet!(
                    "sermo_fault_channel",
                    "sermo fault channel"
                ));
            }
        }
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Return a unit-typed failure payload as zero bits; unit has no runtime value to encode.
    pub(super) fn error_return_unit(&mut self) -> Lowered<()> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.error_return_bits(zero)
    }

    /// Write back parameters; return failed status, inactive result and error bits.
    pub(super) fn error_return(&mut self, value: Value, error_rep: Rep) -> Lowered<()> {
        let payload = self.element_bits(value, error_rep)?;
        self.error_return_bits(payload)
    }

    /// Write back parameters and return failed status, inactive normal result (for non-generators),
    /// and raw 64-bit error payload.
    pub(super) fn error_return_bits(&mut self, payload: Value) -> Lowered<()> {
        let (child, payload) = match self.detach_arena_child()? {
            Some(child) => {
                let promoted = if let Some(error_rep) = self.abi.error_rep() {
                    self.promote_error_bits_for_arena(child, payload, error_rep, self.error_ty)?
                } else {
                    payload
                };
                (Some(child), promoted)
            }
            None => (None, payload),
        };
        let mut results = vec![self.builder.ins().iconst(types::I8, 1)];
        if !self.abi.is_generator()
            && self.abi.wide_sret().is_none()
            && let Some(zero) = self.zero(self.abi.ret_rep())
        {
            results.push(zero);
            if self.abi.ret_rep() == Rep::ByteRef {
                results.push(zero);
            }
        }
        results.push(payload);
        self.finish_stepped_cursors()?;
        self.leave_tensor_roots()?;
        self.write_back_pointer_params()?;
        if let Some(child) = child {
            self.release_arena_child(child)?;
        }
        self.leave_call_depth()?;
        self.builder.ins().return_(&results);
        Ok(())
    }
}
