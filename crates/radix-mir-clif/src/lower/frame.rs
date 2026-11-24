//! Function frame setup: slot declaration, parameter binding, and CFG and recovery
//! reachability.

use super::{
    Block, FunctionLower, FxHashSet, InstBuilder, Lowered, MemFlagsData, MirBlockId,
    MirClosureEnvironment, MirConstant, MirFunction, MirIntrinsic, MirOperand, MirParamMode,
    MirPlaceBase, MirRuntimeCall, MirStatementKind, MirTempId, MirValueKind, NumericWidth,
    Primitive, Rep, Slot, Type, call, closure, rep_of, resolve, types, wide::bit_pattern_plan,
};

impl FunctionLower<'_, '_> {
    /// Close all run-local function bookkeeping on every returning path.
    pub(super) fn leave_function_frame(&mut self) -> Lowered<()> {
        self.finish_stepped_cursors()?;
        self.leave_tensor_roots()?;
        self.call_runtime(&super::abi::CALL_LEAVE, &[])?;
        Ok(())
    }

    /// Cells/environments override carriers; exact integer temps use `i128`.
    pub(super) fn declare_function_slots(
        &mut self,
        function: &MirFunction,
        environment: Option<&MirClosureEnvironment>,
    ) -> Lowered<()> {
        let table = self.state.input.types;
        let (cells, environments) = closure::construction_slots(function);
        self.cells = cells;
        // The exact-value plan for `b64 ↦ u64` conversions: its slots stay `I128`, so a pattern
        // above `i64::MAX` is never narrowed. Saturating `u64` locals and temporaries also use
        // `I128` slots, preserving the full clamp endpoint `u64::MAX`. A slot that cannot be
        // declared wide voids the bit-pattern plan, and that conversion declines.
        let environment_local = environment
            .as_ref()
            .map(|environment| environment.environment_local);
        self.pattern_return = self.state.patterns.returns(function.id);
        let (wide_temps, bit_plan) = bit_pattern_plan(
            table,
            function,
            &self.cells,
            &environments,
            environment_local,
            &self.state.patterns,
            self.pattern_return,
        );
        self.bit_pattern_ok = bit_plan.is_some();
        let bit_plan = bit_plan.unwrap_or_default();
        self.pattern_slots.clone_from(&bit_plan);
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
            if param.mode == MirParamMode::MutRef
                && matches!(
                    resolve(table, param.ty.semantic_id()),
                    Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
                )
            {
                self.mutable_u64_params.insert(param.local);
            }
            if self.state.patterns.param(function.id, index) {
                self.pattern_params.insert(param.local);
            }
            if self
                .state
                .input
                .structs
                .optional_params
                .contains_key(&(function.id, index))
            {
                self.optional_param_locals.insert(param.local, param.ty);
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
            let saturating_u64 = matches!(
                resolve(table, declared.semantic_id()),
                Type::SaturatingWord(NumericWidth::U64)
            );
            if bit_plan.contains(&slot)
                || (saturating_u64
                    && !parameter_locals.contains(&local.id)
                    && !self.cells.contains(&slot)
                    && !env_slot)
                || (unsigned_literal_slots.contains(&slot)
                    && !self.cells.contains(&slot)
                    && !env_slot)
            {
                let variable = self.builder.declare_var(types::I128);
                self.slots.insert(slot, (variable, Rep::Int));
                self.slot_tys.insert(slot, declared);
                self.wide_slots.insert(slot);
                continue;
            }
            let rep = if self.cells.contains(&slot) {
                Rep::List
            } else if env_slot {
                Rep::Record
            } else {
                rep_of(table, declared)?
            };
            self.declare(slot, rep, declared);
            self.slot_tys.insert(slot, declared);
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
            let saturating_u64 = matches!(
                resolve(table, temp.ty.semantic_id()),
                Type::SaturatingWord(NumericWidth::U64)
            );
            if (wide_temps.contains(&temp.id)
                || unsigned_literal_slots.contains(&slot)
                || saturating_u64)
                && !self.cells.contains(&slot)
                && !environments.contains(&slot)
            {
                let variable = self.builder.declare_var(types::I128);
                self.slots.insert(slot, (variable, Rep::Int));
                self.slot_tys.insert(slot, temp.ty);
                self.wide_slots.insert(slot);
                continue;
            }
            let rep = if self.cells.contains(&slot) {
                Rep::List
            } else if environments.contains(&slot) {
                Rep::Record
            } else if nil_staged.contains(&temp.id) {
                Rep::Opt
            } else {
                rep_of(table, temp.ty)?
            };
            self.declare(slot, rep, temp.ty);
            self.slot_tys.insert(slot, temp.ty);
        }
        Ok(())
    }

    /// Whether a local or temporary is declared as a sized `u64`.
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
        ty.is_some_and(|ty| {
            matches!(
                resolve(table, ty.semantic_id()),
                Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
            )
        })
    }

    /// Bind hidden/explicit parameters; save mutable addresses, zero other slots.
    pub(super) fn bind_function_params(
        &mut self,
        function: &MirFunction,
        entry: Block,
        environment: Option<&MirClosureEnvironment>,
    ) -> Lowered<()> {
        let table = self.state.input.types;
        let mut cursor = 1 + usize::from(function.is_generator);
        if function.is_generator {
            self.collector = Some(self.builder.block_params(entry)[1]);
        }
        if let Some(environment) = &environment {
            let value = self.builder.block_params(entry)[cursor];
            let (variable, _) = self.slot(Slot::Local(environment.environment_local))?;
            self.builder.def_var(variable, value);
            cursor += 1;
        }
        for (index, param) in function.params.iter().enumerate() {
            let rep = rep_of(table, self.state.param_type(function.id, index, param.ty))?;
            // A unit parameter is erased from the signature, so it consumes no entry-block
            // parameter and its dummy slot stays unbound; the cursor follows the layout.
            let Some(cl) = rep.cl_type() else {
                continue;
            };
            let value = self.builder.block_params(entry)[cursor];
            cursor += 1;
            let (variable, _) = self.slot(Slot::Local(param.local))?;
            if call::pointer_param(self.state.input.types, function, index) {
                let address = self.builder.declare_var(types::I64);
                self.builder.def_var(address, value);
                let loaded = self.builder.ins().load(cl, MemFlagsData::new(), value, 0);
                self.builder.def_var(variable, loaded);
                self.pointer_params
                    .push((Slot::Local(param.local), address));
            } else {
                self.builder.def_var(variable, value);
            }
        }
        for (slot, (variable, rep)) in &self.slots.clone() {
            let is_param = matches!(slot, Slot::Local(id) if function.params.iter().any(|param| param.local == *id)
                || environment.as_ref().is_some_and(|environment| environment.environment_local == *id));
            if is_param {
                continue;
            }
            let zero = if self.wide_slots.contains(slot) {
                Some(self.wide_zero())
            } else {
                self.zero(*rep)
            };
            if let Some(zero) = zero {
                self.builder.def_var(*variable, zero);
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
                .map(|block| radix_mir::visit::terminator_successors(&block.terminator.kind))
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
            has_predecessor.extend(radix_mir::visit::terminator_successors(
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
                        self.recovery_regions.entry(id).or_insert(block.id);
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
                    let Some(entry) = self.recovery_regions.get(id).copied() else {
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
