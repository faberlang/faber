//! Function frame setup: slot declaration, parameter binding, and CFG and recovery
//! reachability.

use super::{
    Block, Decline, FunctionLower, FxHashSet, InstBuilder, Lowered, MemFlagsData, MirBlockId,
    MirClosureEnvironment, MirConstant, MirFunction, MirIntrinsic, MirOperand, MirParamMode,
    MirPlaceBase, MirRuntimeCall, MirStatementKind, MirTempId, MirType, MirValueKind, NumericWidth,
    Rep, Slot, Type, Value, abi, call, closure, direct_slot_rep, resolve, types,
    wide::bit_pattern_plan,
};

impl FunctionLower<'_, '_> {
    /// AOT uses the runtime's repr(C) arena prefix; JIT embedders retain the callback ABI.
    pub(super) fn enter_function_frame(&mut self) -> Lowered<()> {
        if !self.state.inline_call_depth {
            self.call_runtime(&super::abi::CALL_ENTER, &[])?;
            return Ok(());
        }
        let arena = self.abi.arena();
        let depth = self.builder.ins().load(
            self.state.pointer,
            MemFlagsData::new(),
            arena,
            radix_runtime_contract::clif_shapes::ARENA_CALL_DEPTH_OFFSET,
        );
        let limit = self.builder.ins().icmp_imm_s(
            cranelift_codegen::ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
            depth,
            radix_runtime_contract::clif_shapes::CALL_DEPTH_LIMIT,
        );
        self.trap_if(limit, super::trap_text::CALL_DEPTH_LIMIT_EXCEEDED)?;
        let next = self.builder.ins().iadd_imm_s(depth, 1);
        self.builder.ins().store(
            MemFlagsData::new(),
            next,
            arena,
            radix_runtime_contract::clif_shapes::ARENA_CALL_DEPTH_OFFSET,
        );
        Ok(())
    }

    /// Enter a pooled child arena scope on `root` after call-depth checks pass.
    pub(super) fn enter_arena_child(&mut self) -> Lowered<()> {
        let prev = self
            .call_unrooted(&abi::ARENA_ENTER, &[])?
            .ok_or_else(|| Decline::new("arena enter result"))?;
        self.arena_prev = Some(prev);
        Ok(())
    }

    /// Detach the active child arena and restore `root.active` to the saved parent.
    pub(super) fn detach_arena_child(&mut self) -> Lowered<Option<Value>> {
        let Some(prev) = self.arena_prev else {
            return Ok(None);
        };
        let child = self
            .call_unrooted(&abi::ARENA_DETACH, &[prev])?
            .ok_or_else(|| Decline::new("arena detach result"))?;
        Ok(Some(child))
    }

    /// Reset a detached child arena and return it to `root`'s child pool.
    pub(super) fn release_arena_child(&mut self, child: Value) -> Lowered<()> {
        self.call_unrooted(&abi::ARENA_RELEASE, &[child])?;
        Ok(())
    }

    /// Promote a returning register value out of detached `child` into `root`'s active arena.
    ///
    /// Scalars, root-owned tensor handles, and direct `sret` wide values are zero-copy
    /// pass-throughs and emit zero calls to `__faber_clif_v1_arena_promote`.
    pub(super) fn promote_value_for_arena(
        &mut self,
        child: Value,
        value: Value,
        rep: Rep,
        ty: Option<MirType>,
    ) -> Lowered<Value> {
        let tag = match rep {
            Rep::Unit
            | Rep::Bool
            | Rep::Int
            | Rep::Float
            | Rep::Bits(_)
            | Rep::Tensor
            | Rep::WideInt(_) => return Ok(value),
            Rep::Text => abi::TAG_TEXT,
            Rep::Pages => abi::TAG_PAGES,
            Rep::Complex => abi::TAG_COMPLEX,
            Rep::List | Rep::Func => abi::TAG_LIST,
            Rep::PackedBytes => abi::TAG_PACKED_BYTES,
            Rep::Matrix => abi::TAG_MATRIX,
            Rep::Record => abi::TAG_STRUCT,
            Rep::Map
                if ty.is_some_and(|ty| {
                    matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::Ledger(..)
                    )
                }) =>
            {
                abi::TAG_LEDGER
            }
            Rep::Map | Rep::Set => abi::TAG_MAP,
            Rep::Opt => abi::TAG_OPT,
            Rep::Tuple => abi::TAG_TUPLE,
            Rep::Dec => abi::TAG_DEC,
            Rep::Inf => abi::TAG_INF,
            Rep::Ins => abi::TAG_INS,
            Rep::Regex => abi::TAG_REGEX,
            Rep::Match => abi::TAG_MATCH,
            Rep::ByteView | Rep::ByteRef => {
                return Err(Decline::new("arena function returning borrowed byte view"));
            }
        };
        let tag_val = self.builder.ins().iconst(types::I32, tag);
        self.call_unrooted(&abi::ARENA_PROMOTE, &[child, tag_val, value])?
            .ok_or_else(|| Decline::new("arena promote result"))
    }

    /// Promote a 64-bit error-channel payload encoded by `element_bits`.
    ///
    /// Unlike normal `sret` wide returns, wide integers and wide raw-bits on the error channel
    /// are boxed into the active arena by `WIDE_LIMBS_BOX` and therefore must be promoted.
    pub(super) fn promote_error_bits_for_arena(
        &mut self,
        child: Value,
        payload: Value,
        error_rep: Rep,
        error_ty: Option<MirType>,
    ) -> Lowered<Value> {
        let wide_tag = match error_rep {
            Rep::WideInt(_) => Some(abi::TAG_WIDE_INT),
            Rep::Bits(width) if width.is_wide() => Some(abi::TAG_WIDE_BITS),
            _ => None,
        };
        if let Some(tag) = wide_tag {
            let tag_val = self.builder.ins().iconst(types::I32, tag);
            return self
                .call_unrooted(&abi::ARENA_PROMOTE, &[child, tag_val, payload])?
                .ok_or_else(|| Decline::new("arena promote result"));
        }
        self.promote_value_for_arena(child, payload, error_rep, error_ty)
    }

    /// Decrement the run-local call depth counter on `root`.
    pub(super) fn leave_call_depth(&mut self) -> Lowered<()> {
        if self.state.inline_call_depth {
            let arena = self.abi.arena();
            let depth = self.builder.ins().load(
                self.state.pointer,
                MemFlagsData::new(),
                arena,
                radix_runtime_contract::clif_shapes::ARENA_CALL_DEPTH_OFFSET,
            );
            let next = self.builder.ins().iadd_imm_s(depth, -1);
            self.builder.ins().store(
                MemFlagsData::new(),
                next,
                arena,
                radix_runtime_contract::clif_shapes::ARENA_CALL_DEPTH_OFFSET,
            );
        } else {
            self.call_runtime(&super::abi::CALL_LEAVE, &[])?;
        }
        Ok(())
    }

    /// Close all run-local function bookkeeping on every returning path.
    #[allow(dead_code)]
    pub(super) fn leave_function_frame(&mut self) -> Lowered<()> {
        self.finish_stepped_cursors()?;
        self.leave_tensor_roots()?;
        self.leave_call_depth()
    }

    /// Cells/environments override carriers; exact integer temps use `i128`.
    pub(super) fn declare_function_slots(
        &mut self,
        function: &MirFunction,
        environment: Option<&MirClosureEnvironment>,
    ) -> Lowered<()> {
        let table = self.state.input.types;
        let (cells, environments) = closure::construction_slots(function);
        // The exact-value plan for `b64 ↦ u64` conversions: its slots stay `I128`, so a pattern
        // above `i64::MAX` is never narrowed. Saturating `u64` locals and temporaries also use
        // `I128` slots, preserving the full clamp endpoint `u64::MAX`. A slot that cannot be
        // declared wide voids the bit-pattern plan, and that conversion declines.
        let environment_local = environment
            .as_ref()
            .map(|environment| environment.environment_local);
        let pattern_return = self.state.patterns.returns(function.id);
        let (wide_temps, bit_plan) = bit_pattern_plan(
            table,
            function,
            &cells,
            &environments,
            environment_local,
            &self.state.patterns,
            pattern_return,
        );
        self.int_carriers
            .install_bit_pattern(bit_plan, pattern_return);
        let mut unsigned_literal_slots = FxHashSet::default();
        // Parameter bindings keep their ABI carrier; mutable parameters also copy that carrier
        // back through the saved address. A wide local declaration would mismatch both paths.
        let parameter_locals: FxHashSet<_> =
            function.params.iter().map(|param| param.local).collect();
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Assign { place, value } = &statement.kind else {
                    continue;
                };
                if place.projections.is_empty()
                    && Self::is_u64_slot(table, function, Self::base_slot(place))
                    && !matches!(&place.base, MirPlaceBase::Local(id) if parameter_locals.contains(id))
                    && matches!(
                        &value.kind,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(value)))
                            if *value > i64::MAX as u64
                    )
                {
                    unsigned_literal_slots.insert(Self::base_slot(place));
                }
            }
        }
        for (index, param) in function.params.iter().enumerate() {
            if param.mode == MirParamMode::MutRef && super::wide::is_u64_sized(table, param.ty) {
                self.int_carriers.mark_mutable_u64_param(param.local);
            }
            if self.state.patterns.param(function.id, index) {
                self.int_carriers.mark_pattern_param(param.local);
            }
            if self
                .state
                .input
                .structs
                .optional_params
                .contains_key(&(function.id, index))
            {
                self.optional_reads.register_param(param.local, param.ty);
            }
        }
        for local in &function.locals {
            let env_slot = environments.contains(&Slot::Local(local.id))
                || environment
                    .as_ref()
                    .is_some_and(|environment| environment.environment_local == local.id);
            let declared = function
                .params
                .iter()
                .position(|param| param.local == local.id)
                .map_or(local.ty, |index| {
                    self.state.param_type(function.id, index, local.ty)
                });
            let slot = Slot::Local(local.id);
            if (cells.contains(&slot) || env_slot)
                && (super::rep_of(table, declared).is_ok_and(|rep| rep == Rep::ByteRef)
                    || function.params.iter().any(|param| {
                        param.local == local.id
                            && super::carrier_param_rep(table, param.mode, declared)
                                .is_ok_and(|rep| rep == Rep::ByteRef)
                    }))
            {
                return Err(super::Decline::new("byte-list carrier in captured cell"));
            }
            let saturating_u64 = matches!(
                resolve(table, declared.semantic_id()),
                Type::SaturatingWord(NumericWidth::U64)
            );
            if self.int_carriers.is_pattern_slot(slot)
                || (saturating_u64
                    && !parameter_locals.contains(&local.id)
                    && !cells.contains(&slot)
                    && !env_slot)
                || (unsigned_literal_slots.contains(&slot) && !cells.contains(&slot) && !env_slot)
            {
                let variable = self.builder.declare_var(types::I128);
                self.slots.declare_value(slot, variable, Rep::Int, declared);
                self.int_carriers.mark_wide_slot(slot);
                continue;
            }
            let rep = if cells.contains(&slot) {
                Rep::List
            } else if env_slot {
                Rep::Record
            } else if let Some(param) = function.params.iter().find(|param| param.local == local.id)
            {
                super::direct_param_rep(table, param.mode, declared, self.state.opaque_maps_safe)?
            } else {
                direct_slot_rep(table, declared, self.state.opaque_maps_safe)?
            };
            self.declare(slot, rep, declared);
        }
        // EDGE: an omitted bare-optional argument is staged as `%t = const nil` in a temp typed
        // by the parameter's plain type; that temp holds none, so it lives as an optional box.
        let nil_staged: handroll::FxHashSet<MirTempId> = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Assign { place, value }
                    if place.projections.is_empty()
                        && matches!(
                            value.kind,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil))
                        ) =>
                {
                    match place.base {
                        MirPlaceBase::Temp(id) => Some(id),
                        MirPlaceBase::Local(_) => None,
                    }
                }
                _ => None,
            })
            .collect();
        for temp in &function.temps {
            let slot = Slot::Temp(temp.id);
            if (cells.contains(&slot) || environments.contains(&slot))
                && super::rep_of(table, temp.ty).is_ok_and(|rep| rep == Rep::ByteRef)
            {
                return Err(super::Decline::new("byte-list carrier in captured cell"));
            }
            let saturating_u64 = matches!(
                resolve(table, temp.ty.semantic_id()),
                Type::SaturatingWord(NumericWidth::U64)
            );
            if (wide_temps.contains(&temp.id)
                || unsigned_literal_slots.contains(&slot)
                || saturating_u64)
                && !cells.contains(&slot)
                && !environments.contains(&slot)
            {
                let variable = self.builder.declare_var(types::I128);
                self.slots.declare_value(slot, variable, Rep::Int, temp.ty);
                self.int_carriers.mark_wide_slot(slot);
                continue;
            }
            let rep = if cells.contains(&slot) {
                Rep::List
            } else if environments.contains(&slot) {
                Rep::Record
            } else if nil_staged.contains(&temp.id) {
                Rep::Opt
            } else {
                direct_slot_rep(table, temp.ty, self.state.opaque_maps_safe)?
            };
            self.declare(slot, rep, temp.ty);
        }
        Ok(())
    }

    /// Whether a local or temporary is declared as bare unsigned or sized `u64`.
    fn is_u64_slot(table: &radix_types::TypeTable, function: &MirFunction, slot: Slot) -> bool {
        let ty = match slot {
            Slot::Local(id) => function
                .locals
                .iter()
                .find(|local| local.id == id)
                .map(|local| local.ty),
            Slot::Temp(id) => function
                .temps
                .iter()
                .find(|temp| temp.id == id)
                .map(|temp| temp.ty),
        };
        ty.is_some_and(|ty| super::wide::is_u64_sized(table, ty))
    }

    /// Bind hidden/explicit parameters; save mutable addresses, zero other slots.
    pub(super) fn bind_function_params(
        &mut self,
        function: &MirFunction,
        entry: Block,
        environment: Option<&MirClosureEnvironment>,
    ) -> Lowered<()> {
        let table = self.state.input.types;
        let mut cursor = self.abi.user_param_offset();
        if let Some(environment) = &environment {
            let value = self.builder.block_params(entry)[cursor];
            let (variable, _) = self.slot(Slot::Local(environment.environment_local))?;
            self.builder.def_var(variable, value);
            cursor += 1;
        }
        for (index, param) in function.params.iter().enumerate() {
            let rep = super::direct_param_rep(
                table,
                param.mode,
                self.state.param_type(function.id, index, param.ty),
                self.state.opaque_maps_safe,
            )?;
            // A unit parameter is erased from the signature, so it consumes no entry-block
            // parameter and its dummy slot stays unbound; the cursor follows the layout.
            let Some(cl) = rep.cl_type() else {
                continue;
            };
            let value = self.builder.block_params(entry)[cursor];
            cursor += 1;
            let (variable, _) = self.slot(Slot::Local(param.local))?;
            if rep == Rep::ByteRef {
                let (_, handle, _) = self
                    .slots
                    .pair(Slot::Local(param.local))
                    .ok_or_else(|| super::Decline::new("byte-list carrier parameter slot"))?;
                let handle_value = self.builder.block_params(entry)[cursor];
                cursor += 1;
                self.builder.def_var(variable, value);
                self.builder.def_var(handle, handle_value);
            } else if call::pointer_param(self.state.input.types, function, index) {
                let address = self.builder.declare_var(types::I64);
                self.builder.def_var(address, value);
                if super::wide_limbs::is_wide_rep(rep) {
                    let local_place = super::MirPlace::local(param.local);
                    let local_ptr = self.copy_wide_into_place(&local_place, value, rep)?;
                    self.builder.def_var(variable, local_ptr);
                } else {
                    let loaded = self.builder.ins().load(cl, MemFlagsData::new(), value, 0);
                    self.builder.def_var(variable, loaded);
                }
                self.slots
                    .push_pointer_param(Slot::Local(param.local), address);
            } else {
                self.builder.def_var(variable, value);
            }
        }
        for (slot, variable, rep) in self.slots.bindings_snapshot() {
            let is_param = matches!(slot, Slot::Local(id) if function.params.iter().any(|param| param.local == id)
                || environment.as_ref().is_some_and(|environment| environment.environment_local == id));
            if is_param {
                continue;
            }
            let zero = if self.int_carriers.is_wide_slot(slot) {
                Some(self.wide_zero())
            } else {
                self.zero(rep)
            };
            if let Some(zero) = zero {
                self.builder.def_var(variable, zero);
                if let Some((_, second, Rep::ByteRef)) = self.slots.pair(slot) {
                    self.builder.def_var(second, zero);
                }
            }
        }

        Ok(())
    }

    /// Close CFG/recovery reachability to a fixed point and record recovery roots.
    pub(super) fn reachable_blocks(&mut self, function: &MirFunction) -> FxHashSet<MirBlockId> {
        // Trap dead blocks without visiting unsupported code. Detached recoveries become live
        // only when a conversion adds the missing failure edge.
        let successors_of = |id: MirBlockId| -> Vec<MirBlockId> {
            function
                .blocks
                .iter()
                .find(|block| block.id == id)
                .map(|block| radix_mir_core::visit::terminator_successors(&block.terminator.kind))
                .unwrap_or_default()
        };
        let closure_from = |roots: Vec<MirBlockId>,
                            stop: &handroll::FxHashSet<MirBlockId>|
         -> handroll::FxHashSet<MirBlockId> {
            let mut seen: handroll::FxHashSet<MirBlockId> = handroll::FxHashSet::default();
            let mut pending = roots;
            while let Some(id) = pending.pop() {
                if stop.contains(&id) || !seen.insert(id) {
                    continue;
                }
                pending.extend(successors_of(id));
            }
            seen
        };
        let none: handroll::FxHashSet<MirBlockId> = handroll::FxHashSet::default();
        let mut reachable = closure_from(vec![function.blocks[0].id], &none);
        let mut has_predecessor: handroll::FxHashSet<MirBlockId> = handroll::FxHashSet::default();
        for block in &function.blocks {
            has_predecessor.extend(radix_mir_core::visit::terminator_successors(
                &block.terminator.kind,
            ));
        }
        let main = reachable.clone();
        for block in &function.blocks {
            if main.contains(&block.id) || has_predecessor.contains(&block.id) {
                continue;
            }
            let region = closure_from(vec![block.id], &main);
            for member in function.blocks.iter().filter(|b| region.contains(&b.id)) {
                for statement in &member.statements {
                    let defined = match &statement.kind {
                        MirStatementKind::Assign { place, .. } => Some(place),
                        MirStatementKind::Call { destination, .. }
                        | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
                        MirStatementKind::Construct { destination, .. } => Some(destination),
                    };
                    if let Some(place) = defined
                        && place.projections.is_empty()
                        && let MirPlaceBase::Temp(id) = place.base
                    {
                        self.cfg.record_recovery_region(id, block.id);
                    }
                }
            }
        }
        loop {
            let mut grew = false;
            let live = reachable.clone();
            for block in function.blocks.iter().filter(|b| live.contains(&b.id)) {
                for statement in &block.statements {
                    let MirStatementKind::RuntimeCall {
                        call:
                            MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(conversion),
                                ..
                            },
                        ..
                    } = &statement.kind
                    else {
                        continue;
                    };
                    let Some(MirOperand::Temp(id)) = &conversion.recovery else {
                        continue;
                    };
                    let Some(entry) = self.cfg.recovery_region_id(*id) else {
                        continue;
                    };
                    for member in closure_from(vec![entry], &main) {
                        grew |= reachable.insert(member);
                    }
                }
            }
            if !grew {
                break;
            }
        }
        reachable
    }
}
