//! Function frame setup: slot declaration, parameter binding, CFG and recovery
//! reachability, and container/capture payload reads.

use super::*;

impl FunctionLower<'_, '_> {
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
        // above `i64::MAX` is never narrowed. A slot that cannot be declared wide voids the plan,
        // and the conversion declines.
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
        self.pattern_slots = bit_plan.clone();
        for (index, param) in function.params.iter().enumerate() {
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
            if bit_plan.contains(&slot) {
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
            self.declare(slot, rep);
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
            if wide_temps.contains(&temp.id)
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
            self.declare(slot, rep);
            self.slot_tys.insert(slot, temp.ty);
        }
        Ok(())
    }

    /// Bind hidden/explicit parameters; save mutable addresses, zero other slots.
    pub(super) fn bind_function_params(
        &mut self,
        function: &MirFunction,
        entry: Block,
        environment: Option<&MirClosureEnvironment>,
    ) -> Lowered<()> {
        let table = self.state.input.types;
        let mut offset = 1 + usize::from(function.is_generator);
        if function.is_generator {
            self.collector = Some(self.builder.block_params(entry)[1]);
        }
        if let Some(environment) = &environment {
            let value = self.builder.block_params(entry)[offset];
            let (variable, _) = self.slot(Slot::Local(environment.environment_local))?;
            self.builder.def_var(variable, value);
            offset += 1;
        }
        for (index, param) in function.params.iter().enumerate() {
            let rep = rep_of(table, self.state.param_type(function.id, index, param.ty))?;
            let value = self.builder.block_params(entry)[index + offset];
            let (variable, _) = self.slot(Slot::Local(param.local))?;
            if pointer_param(self.state.input.types, function, index) {
                let cl = rep
                    .cl_type()
                    .ok_or_else(|| Decline::new("unit parameter"))?;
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

    /// Read container/capture payload bits; unsupported projections decline.
    pub(super) fn read_projection_bits(
        &mut self,
        projection: &MirProjection,
        current: Value,
        current_rep: Rep,
        ty: MirType,
    ) -> Lowered<Value> {
        let bits = match projection {
            MirProjection::ClosureCapture {
                environment,
                source,
            } => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("capture of a non-environment"));
                }
                let (position, _, _) = self.capture_slot(*environment, *source)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("capture index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::SharedCell => {
                if current_rep != Rep::List {
                    return Err(Decline::new("cell projection of a non-cell"));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.call_runtime(&abi::LIST_GET, &[current, zero])?
            }
            MirProjection::VectorLane(lane) => {
                if current_rep != Rep::List {
                    return Err(Decline::new("lane of a non-vector"));
                }
                let lane = self.builder.ins().iconst(types::I64, i64::from(*lane));
                self.call_runtime(&abi::LIST_GET, &[current, lane])?
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index)
                if current_rep == Rep::Map =>
            {
                let (key_ty, value_ty) = self.map_types(ty)?;
                let (key, key_rep) = self.element_operand(index, key_ty)?;
                let tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                // EDGE: an open-data map built by the host (a leaf reply record) keeps its values
                // raw-tagged, while native code stores each `valor` as a box. The open read boxes
                // a raw entry and passes a boxed one through, so both read as the same `valor`.
                if matches!(
                    resolve(self.state.input.types, value_ty.semantic_id()),
                    Type::Primitive(Primitive::Valor | Primitive::Json)
                ) {
                    // A present key may hold none (a null box), so membership, not the read,
                    // decides the missing-key trap.
                    let present = self
                        .call_runtime(&abi::MAP_HAS, &[current, tag, key])?
                        .ok_or_else(|| Decline::new("open map membership result"))?;
                    let zero = self.builder.ins().iconst(types::I8, 0);
                    let missing = self.builder.ins().icmp(IntCC::Equal, present, zero);
                    self.trap_if(missing, trap_text::MAP_MISSING_KEY)?;
                    self.call_runtime(&abi::MAP_GET_OPEN, &[current, tag, key])?
                } else {
                    self.call_runtime(&abi::MAP_GET, &[current, tag, key])?
                }
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                if current_rep != Rep::List && current_rep != Rep::Tuple {
                    return Err(Decline::new("index of a non-list"));
                }
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("list index representation"));
                }
                self.call_runtime(&abi::LIST_GET, &[current, index])?
            }
            MirProjection::Field(name) => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("field of a non-genus"));
                }
                let (position, _) = self.field_slot(ty, *name)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::VariantField { variant, field } => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("variant field of a non-enum"));
                }
                let (position, _) = self.variant_slot(*variant, *field)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::MatrixCell { .. } => {
                return Err(Decline::new(format!(
                    "place projection {projection:?} read"
                )));
            }
        }
        .ok_or_else(|| Decline::new("projection result"))?;
        Ok(bits)
    }
}
