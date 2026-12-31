use super::{
    BitsWidth, Block, Decline, FunctionLower, FxHashMap, FxHashSet, InstBuilder, IntCC, Lowered,
    MemFlagsData, MirBlockId, MirConversion, MirFunction, MirIntrinsic, MirOperand, MirPlace,
    MirPlaceBase, MirProgram, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType, ModuleState, Primitive, Rep, Slot, Type, TypeId, Value, abi, convert, resolve,
    trap_text, types,
};
use crate::lower::conversion_payload::label;
use radix_mir_core::visit::{
    MirVisitor, block_successors, walk_aggregate, walk_callee, walk_operand, walk_place,
    walk_runtime_call, walk_value,
};

#[derive(Clone, Copy)]
struct OneShotCandidate {
    open_block: MirBlockId,
    open_stmt: usize,
    writes: usize,
    set_opener: Option<(MirBlockId, usize)>,
    convert: Option<(MirBlockId, usize)>,
    bad: bool,
}

#[derive(Clone, Copy)]
enum AllowedSermoUse {
    None,
    SetOpener(Slot),
    Convert(Slot),
    ReleaseStorage(Slot),
}

struct OneShotSermoScanner {
    candidates: FxHashMap<Slot, OneShotCandidate>,
    block: MirBlockId,
    stmt_idx: usize,
    allowed: AllowedSermoUse,
}

impl OneShotSermoScanner {
    fn whole_slot(operand: &MirOperand) -> Option<Slot> {
        match operand {
            MirOperand::Temp(temp) => Some(Slot::Temp(*temp)),
            MirOperand::Place(place) if place.projections.is_empty() => Some(place_slot(place)),
            _ => None,
        }
    }

    fn note_write(&mut self, place: &MirPlace, is_open: bool) {
        let slot = place_slot(place);
        let Some(entry) = self.candidates.get_mut(&slot) else {
            return;
        };
        if !place.projections.is_empty() {
            entry.bad = true;
            return;
        }
        entry.writes += 1;
        if !is_open || entry.writes > 1 {
            entry.bad = true;
        }
    }

    fn note_read(&mut self, slot: Slot, whole: bool) {
        let Some(entry) = self.candidates.get_mut(&slot) else {
            return;
        };
        if !whole {
            entry.bad = true;
            return;
        }
        match self.allowed {
            AllowedSermoUse::SetOpener(expected) if expected == slot => {
                if entry.set_opener.is_some() {
                    entry.bad = true;
                } else {
                    entry.set_opener = Some((self.block, self.stmt_idx));
                }
            }
            AllowedSermoUse::Convert(expected) if expected == slot => {
                if entry.convert.is_some() {
                    entry.bad = true;
                } else {
                    entry.convert = Some((self.block, self.stmt_idx));
                }
            }
            AllowedSermoUse::ReleaseStorage(expected) if expected == slot => {}
            _ => entry.bad = true,
        }
    }

    fn visit_with_allowed(&mut self, allowed: AllowedSermoUse, f: impl FnOnce(&mut Self)) {
        let prev = self.allowed;
        self.allowed = allowed;
        f(self);
        self.allowed = prev;
    }
}

impl MirVisitor for OneShotSermoScanner {
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                self.note_write(place, false);
                self.visit_with_allowed(AllowedSermoUse::None, |me| {
                    walk_place(me, place);
                    walk_value(me, value);
                });
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                self.note_write(destination, false);
                self.visit_with_allowed(AllowedSermoUse::None, |me| {
                    walk_place(me, destination);
                    walk_aggregate(me, aggregate);
                });
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if let Some(dest) = destination {
                    self.note_write(dest, false);
                    self.visit_with_allowed(AllowedSermoUse::None, |me| walk_place(me, dest));
                }
                self.visit_with_allowed(AllowedSermoUse::None, |me| {
                    walk_callee(me, callee);
                    for arg in args {
                        walk_operand(me, arg);
                    }
                });
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                let is_open = matches!(call.intrinsic, MirIntrinsic::ChannelOpen);
                if let Some(dest) = destination {
                    self.note_write(dest, is_open);
                    self.visit_with_allowed(AllowedSermoUse::None, |me| walk_place(me, dest));
                }
                match &call.intrinsic {
                    MirIntrinsic::Channel(radix_mir_core::MirSermoOp::ReleaseStorage)
                        if destination.is_none() && call.args.len() == 1 =>
                    {
                        if let Some(slot) = Self::whole_slot(&call.args[0]) {
                            self.visit_with_allowed(AllowedSermoUse::ReleaseStorage(slot), |me| {
                                me.visit_operand(&call.args[0]);
                            });
                        } else {
                            self.visit_with_allowed(AllowedSermoUse::None, |me| {
                                me.visit_operand(&call.args[0]);
                            });
                        }
                    }
                    MirIntrinsic::ChannelSetOpener
                        if destination.is_none() && call.args.len() == 2 =>
                    {
                        if let Some(slot) = Self::whole_slot(&call.args[0]) {
                            self.visit_with_allowed(AllowedSermoUse::SetOpener(slot), |me| {
                                me.visit_operand(&call.args[0]);
                            });
                        } else {
                            self.visit_with_allowed(AllowedSermoUse::None, |me| {
                                me.visit_operand(&call.args[0]);
                            });
                        }
                        self.visit_with_allowed(AllowedSermoUse::None, |me| {
                            me.visit_operand(&call.args[1]);
                        });
                    }
                    MirIntrinsic::Convert(conversion)
                        if conversion.store.is_none() && call.args.len() == 1 =>
                    {
                        if let Some(slot) = Self::whole_slot(&call.args[0]) {
                            self.visit_with_allowed(AllowedSermoUse::Convert(slot), |me| {
                                me.visit_operand(&call.args[0]);
                            });
                        } else {
                            self.visit_with_allowed(AllowedSermoUse::None, |me| {
                                me.visit_operand(&call.args[0]);
                            });
                        }
                        self.visit_with_allowed(AllowedSermoUse::None, |me| {
                            if let Some(recovery) = &conversion.recovery {
                                me.visit_operand(recovery);
                            }
                            for defaults in &conversion.struct_defaults {
                                for field in &defaults.fields {
                                    me.visit_operand(&field.value);
                                }
                            }
                        });
                    }
                    _ => {
                        self.visit_with_allowed(AllowedSermoUse::None, |me| {
                            walk_runtime_call(me, call);
                        });
                    }
                }
            }
        }
    }

    fn visit_terminator(&mut self, terminator: &MirTerminator) {
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &terminator.kind
        {
            if let Some(dest) = destination {
                self.note_write(dest, false);
            }
            self.note_write(error_place, false);
        }
        self.visit_with_allowed(AllowedSermoUse::None, |me| {
            radix_mir_core::visit::walk_terminator(me, terminator);
        });
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Temp(temp) => self.note_read(Slot::Temp(*temp), true),
            MirOperand::Place(place) => {
                self.note_read(place_slot(place), place.projections.is_empty());
                self.visit_with_allowed(AllowedSermoUse::None, |me| walk_place(me, place));
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => {}
        }
    }
}

fn place_slot(place: &MirPlace) -> Slot {
    match place.base {
        MirPlaceBase::Local(id) => Slot::Local(id),
        MirPlaceBase::Temp(id) => Slot::Temp(id),
    }
}

/// True if `target` is reachable from `target`'s successors without traversing `avoid`.
fn can_revisit_without_passing(
    function: &MirFunction,
    blocks: &FxHashMap<MirBlockId, usize>,
    target: MirBlockId,
    avoid: MirBlockId,
) -> bool {
    let Some(&start_idx) = blocks.get(&target) else {
        return true;
    };
    let mut stack = block_successors(&function.blocks[start_idx]);
    let mut seen = FxHashSet::default();
    while let Some(next) = stack.pop() {
        if next == target {
            return true;
        }
        if next == avoid || !seen.insert(next) {
            continue;
        }
        if let Some(&idx) = blocks.get(&next) {
            stack.extend(block_successors(&function.blocks[idx]));
        }
    }
    false
}

/// Identify conversation handle slots opened once by `ChannelOpen`, optionally given an opener
/// via `ChannelSetOpener`, and consumed once by an unstored `sermo_convert` without escaping or
/// looping over the same open.
pub(super) fn one_shot_sermo_handles(function: &MirFunction) -> FxHashSet<Slot> {
    let param_locals: FxHashSet<_> = function.params.iter().map(|p| p.local).collect();
    let mut candidates = FxHashMap::default();
    let mut block_index = FxHashMap::default();
    for (idx, block) in function.blocks.iter().enumerate() {
        block_index.insert(block.id, idx);
        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            if let MirStatementKind::RuntimeCall {
                destination: Some(dest),
                call,
            } = &stmt.kind
                && matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                && dest.projections.is_empty()
                && !matches!(dest.base, MirPlaceBase::Local(id) if param_locals.contains(&id))
            {
                let slot = place_slot(dest);
                candidates
                    .entry(slot)
                    .and_modify(|c: &mut OneShotCandidate| c.bad = true)
                    .or_insert(OneShotCandidate {
                        open_block: block.id,
                        open_stmt: stmt_idx,
                        writes: 0,
                        set_opener: None,
                        convert: None,
                        bad: false,
                    });
            }
        }
    }
    if candidates.is_empty() {
        return FxHashSet::default();
    }
    let mut scanner = OneShotSermoScanner {
        candidates,
        block: function.blocks[0].id,
        stmt_idx: 0,
        allowed: AllowedSermoUse::None,
    };
    for block in &function.blocks {
        scanner.block = block.id;
        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            scanner.stmt_idx = stmt_idx;
            scanner.visit_stmt(stmt);
        }
        scanner.visit_terminator(&block.terminator);
    }
    scanner
        .candidates
        .into_iter()
        .filter_map(|(slot, c)| {
            if c.bad || c.writes != 1 {
                return None;
            }
            let (conv_block, conv_stmt) = c.convert?;
            if let Some((set_block, set_stmt)) = c.set_opener {
                if set_block == c.open_block && set_stmt <= c.open_stmt {
                    return None;
                }
                if set_block == conv_block && set_stmt >= conv_stmt {
                    return None;
                }
            }
            if c.open_block == conv_block {
                if c.open_stmt >= conv_stmt {
                    return None;
                }
            } else if can_revisit_without_passing(function, &block_index, conv_block, c.open_block)
            {
                return None;
            }
            Some(slot)
        })
        .collect()
}

/// Only async bodies carry the timer marker; sync wrappers retain ordinary drain.
/// The runtime additionally requires an explicitly admitted host job.
pub(super) fn async_timer_handles(
    function: &MirFunction,
    interner: &radix_lexer::Interner,
    one_shot: &FxHashSet<Slot>,
) -> FxHashSet<Slot> {
    if !function.is_async {
        return FxHashSet::default();
    }
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| {
            let MirStatementKind::RuntimeCall {
                destination: Some(dest),
                call,
            } = &stmt.kind
            else {
                return None;
            };
            if !matches!(call.intrinsic, MirIntrinsic::ChannelOpen) || !dest.projections.is_empty()
            {
                return None;
            }
            let [MirOperand::Constant(radix_mir_core::MirConstant::String(route))] =
                call.args.as_slice()
            else {
                return None;
            };
            if !matches!(
                interner.resolve(*route),
                "tempus:dormiet" | "faber:clock/dormiet"
            ) {
                return None;
            }
            let slot = place_slot(dest);
            one_shot.contains(&slot).then_some(slot)
        })
        .collect()
}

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

/// List nesting depth of a conversation materialization target: `list<T>` is 1,
/// `list<list<T>>` is 2, and non-list elements stop the count. The runtime compares
/// a single-turn reply's observed nesting against this depth to tell the direct
/// form (`target == reply`) from the collect form (`target == list<reply>`), which
/// the element tag alone cannot distinguish when the element is itself a list.
fn sermo_list_target_depth(types: &radix_types::TypeTable, target_ty: MirType) -> i64 {
    let mut depth = 0;
    let mut id = target_ty.semantic_id();
    let mut seen = FxHashSet::default();
    loop {
        let peeled = types.peel_access_marker(id).1;
        if !seen.insert(peeled) {
            return depth;
        }
        match resolve(types, peeled) {
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                depth += 1;
                id = *element;
            }
            _ => return depth,
        }
    }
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
        let one_shot = match argument {
            MirOperand::Temp(temp) => self.protocol.one_shot_sermo.contains(&Slot::Temp(*temp)),
            MirOperand::Place(place) if place.projections.is_empty() => self
                .protocol
                .one_shot_sermo
                .contains(&Self::base_slot(place)),
            _ => false,
        };
        let async_timer = match argument {
            MirOperand::Temp(temp) => self.protocol.async_timer_sermo.contains(&Slot::Temp(*temp)),
            MirOperand::Place(place) if place.projections.is_empty() => self
                .protocol
                .async_timer_sermo
                .contains(&Self::base_slot(place)),
            _ => false,
        };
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
            self.call_runtime(
                if async_timer {
                    &abi::ASYNC_TIMER_DRAIN
                } else {
                    &abi::SERMO_DRAIN
                },
                &[handle],
            )?;
            self.sermo_recovery_branch(handle, conversion, one_shot)?;
            if crossing {
                self.sermo_fault_crossing(handle, one_shot)?;
            } else if one_shot {
                self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
            }
            return Ok(());
        };
        let mut list_fallback = None;
        let mut integer_status = None;
        let (value, rep) = match reply {
            Reply::Drain => {
                self.call_runtime(
                    if async_timer {
                        &abi::ASYNC_TIMER_DRAIN
                    } else {
                        &abi::SERMO_DRAIN
                    },
                    &[handle],
                )?;
                self.sermo_recovery_branch(handle, conversion, one_shot)?;
                if crossing {
                    self.sermo_fault_crossing(handle, one_shot)?;
                } else if one_shot {
                    self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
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
                let depth = self.builder.ins().iconst(
                    types::I32,
                    sermo_list_target_depth(types, conversion.target_ty),
                );
                list_fallback = Some(fallback);
                (
                    self.call_runtime(
                        &abi::SERMO_MATERIALIZE_LIST,
                        &[handle, fallback, tag, depth],
                    )?,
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
                    self.sermo_fault_crossing(handle, one_shot)?;
                } else {
                    epoch = self.finish_sermo_region(handle, epoch, Rep::Int, region, one_shot)?;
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
            self.sermo_fault_crossing(handle, one_shot)?;
        }
        let value = value.ok_or_else(|| Decline::new("sermo materialize result"))?;
        let value = self.finish_sermo_region(handle, value, rep, region, one_shot && !crossing)?;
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
        release: bool,
    ) -> Lowered<()> {
        let Some(recovery) = self.sermo_recovery_block(conversion) else {
            return Ok(());
        };
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo recovery state"))?;
        let next = self.builder.create_block();
        if release {
            let release_block = self.builder.create_block();
            self.builder
                .ins()
                .brif(failed, release_block, &[], next, &[]);
            self.builder.switch_to_block(release_block);
            self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
            self.builder.ins().jump(recovery, &[]);
        } else {
            self.builder.ins().brif(failed, recovery, &[], next, &[]);
        }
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
        release: bool,
    ) -> Lowered<Value> {
        let Some(region) = region else {
            if release {
                self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
            }
            return Ok(value);
        };
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo fault state"))?;
        if release {
            self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
        }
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
    pub(super) fn sermo_fault_crossing(&mut self, handle: Value, release: bool) -> Lowered<()> {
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
                if release {
                    self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
                }
                self.error_return(record, Rep::Opt)?;
            }
            Some(Rep::Text) => {
                let message = self
                    .call_runtime(&abi::SERMO_FAULT_MESSAGE, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault message"))?;
                if release {
                    self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
                }
                self.error_return(message, Rep::Text)?;
            }
            None => {
                let message = self
                    .call_runtime(&abi::SERMO_FAULT_MESSAGE, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault message"))?;
                if release {
                    self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
                }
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
        if release {
            self.call_runtime(&abi::SERMO_RELEASE, &[handle])?;
        }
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
        self.finish_resume_children()?;
        self.finish_stepped_cursors()?;
        self.leave_tensor_roots()?;
        self.write_back_pointer_params()?;
        if let Some(child) = child {
            self.release_arena_child(child)?;
        }
        self.leave_call_depth()?;
        if let Some(resume) = &self.resume {
            // The stepped consumer still reads the frame word used by threaded producers,
            // while the stackless runtime delivers the raw payload through its out cell.
            let (env, offset) = resume.error_frame();
            self.builder
                .ins()
                .store(MemFlagsData::new(), payload, env, offset);
            self.builder
                .ins()
                .store(MemFlagsData::new(), payload, resume.out(), 0);
            let failed = self.builder.ins().iconst(types::I8, -1);
            self.builder.ins().return_(&[failed]);
            return Ok(());
        }
        self.builder.ins().return_(&results);
        Ok(())
    }
}

#[cfg(test)]
#[path = "conversation_test.rs"]
mod conversation_test;
