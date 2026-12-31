//! Keep a host FP64 allocation across a simple loop with no invalidating effects.
//! The first iteration is ordinary checked code. Only after that iteration has
//! materialized any deferred output can we borrow its address. Failure for any
//! operand keeps the entire loop on the bridge, including lazy edge callbacks.

use super::{
    Decline, FunctionLower, FxHashMap, FxHashSet, InstBuilder, IntCC, Lowered, MemFlagsData,
    MirBlockId, MirCollectionOp, MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirStatement, MirStatementKind, MirTerminatorKind, MirType, MirValueKind, Rep,
    Variable, abi, dense_kind_code,
    fast_store::{TempUses, operand_temp},
    rep_of, types,
};
use radix_mir_core::{
    MirAggregateFields, MirAggregateItem, MirBlock, list_tensor_conversion::literal_tensor_dims,
    visit::block_successors,
};

struct Binding {
    local: MirLocalId,
    dims: Vec<i64>,
    writable: bool,
    base: Variable,
}

pub(super) struct DenseLoop {
    first: Variable,
    ready: Variable,
    bindings: Vec<Binding>,
}

#[derive(Default)]
pub(super) struct DenseLoops {
    pub(super) bodies: FxHashMap<MirBlockId, DenseLoop>,
    pub(super) entries: FxHashMap<MirBlockId, MirBlockId>,
}

fn reads_tensor(block: &MirBlock) -> bool {
    block.statements.iter().any(|stmt| {
        matches!(&stmt.kind,
        MirStatementKind::RuntimeCall {call, ..}
            if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGet))
    })
}

impl FunctionLower<'_, '_> {
    fn plain_scalar(&self, op: &MirOperand) -> bool {
        match op {
            MirOperand::Place(p) if !p.projections.is_empty() => false,
            MirOperand::Constant(c) => {
                matches!(c, super::MirConstant::Int(_) | super::MirConstant::Float(_))
            }
            _ => self.operand_type(op).is_ok_and(|ty| self.loop_scalar(ty)),
        }
    }

    fn loop_scalar(&self, ty: MirType) -> bool {
        matches!(
            rep_of(self.state.input.types, ty),
            Ok(Rep::Int | Rep::Float | Rep::Bool | Rep::WideInt(_))
        )
    }

    // No indirect reads/writes, calls, or rebindings of a tensor slot, even via
    // a projection buried in arithmetic or in an index-list constructor.
    fn scalar_step(&self, stmt: &MirStatement) -> bool {
        let MirStatementKind::Assign { place, value } = &stmt.kind else {
            return false;
        };
        if !place.projections.is_empty()
            || !self.place_type(place).is_ok_and(|ty| self.loop_scalar(ty))
            || !self.loop_scalar(value.ty)
        {
            return false;
        }
        match &value.kind {
            MirValueKind::Operand(op) => self.plain_scalar(op),
            MirValueKind::Binary { lhs, rhs, .. } => {
                self.plain_scalar(lhs) && self.plain_scalar(rhs)
            }
            _ => false,
        }
    }

    fn loop_bindings(
        &self,
        body: &MirBlock,
        uses: &TempUses,
    ) -> Option<Vec<(MirLocalId, Vec<i64>, bool)>> {
        let fixed = self.fixed_tensor_coordinate_temps(&body.statements, uses);
        let mut ranks = FxHashMap::default();
        let mut bindings: Vec<(MirLocalId, Vec<i64>, bool)> = Vec::new();
        let table = self.state.input.types;
        for stmt in &body.statements {
            if self.scalar_step(stmt) {
                continue;
            }
            if let MirStatementKind::Construct {
                destination,
                aggregate,
            } = &stmt.kind
                && let MirPlaceBase::Temp(id) = destination.base
                && fixed.contains(&id)
                && let MirAggregateFields::Ordered(items) = &aggregate.fields
                && items.iter().all(
                    |item| matches!(item, MirAggregateItem::Operand(op) if self.plain_scalar(op)),
                )
            {
                ranks.insert(id, items.len());
                continue;
            }
            let MirStatementKind::RuntimeCall { destination, call } = &stmt.kind else {
                return None;
            };
            let [receiver @ MirOperand::Place(place), index, rest @ ..] = call.args.as_slice()
            else {
                return None;
            };
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            if !place.projections.is_empty()
                || dense_kind_code(table, self.tensor_element_type(receiver).ok()?)
                    != Some(abi::device::DENSE_KIND_F64)
            {
                return None;
            }
            let writable = match (&call.intrinsic, destination, rest) {
                (MirIntrinsic::Collection(MirCollectionOp::TensorGet), Some(dest), [])
                    if dest.projections.is_empty()
                        && self.place_slot(dest).ok()?.1 == Rep::Float =>
                {
                    false
                }
                (MirIntrinsic::Collection(MirCollectionOp::TensorSet), None, [v])
                    if self.plain_scalar(v) =>
                {
                    true
                }
                _ => return None,
            };
            let dims = literal_tensor_dims(self.place_type(place).ok()?.semantic_id(), table)?;
            if dims.len() != *ranks.get(&operand_temp(index)?)? || dims.iter().any(|&d| d <= 0) {
                return None;
            }
            if let Some(binding) = bindings.iter_mut().find(|b| b.0 == local) {
                binding.2 |= writable;
            } else {
                bindings.push((local, dims, writable));
            }
        }
        (!bindings.is_empty()).then_some(bindings)
    }

    pub(super) fn dense_loops(
        &mut self,
        function: &MirFunction,
        uses: &TempUses,
        reachable: &FxHashSet<MirBlockId>,
    ) -> DenseLoops {
        let mut loops = DenseLoops::default();
        if function.is_generator
            || function.is_async
            || self.state.pointer != types::I64
            || !function.blocks.iter().any(reads_tensor)
        {
            return loops;
        }
        let mut incoming: FxHashMap<_, Vec<_>> = FxHashMap::default();
        for block in &function.blocks {
            for target in block_successors(block) {
                incoming.entry(target).or_default().push(block.id);
            }
        }
        // Only the preheader may enter the cycle from outside. Include
        // exceptional edges in the predecessor counts, not just terminators.
        for header in &function.blocks {
            let MirTerminatorKind::Branch {
                condition,
                then_block,
                ..
            } = &header.terminator.kind
            else {
                continue;
            };
            let Some(body) = function.block_by_id(*then_block) else {
                continue;
            };
            let MirTerminatorKind::Goto(next) = body.terminator.kind else {
                continue;
            };
            let Some(latch) = function.block_by_id(next) else {
                continue;
            };
            let Some([a, b]) = incoming.get(&header.id).map(Vec::as_slice) else {
                continue;
            };
            let preheader = if *a == latch.id { *b } else { *a };
            if !reads_tensor(body)
                || [header.id, body.id, latch.id].contains(&MirBlockId(0))
                || !reachable.contains(&body.id)
                || !reachable.contains(&preheader)
                || incoming[&body.id] != [header.id]
                || incoming[&latch.id] != [body.id]
                || latch.terminator.kind != MirTerminatorKind::Goto(header.id)
                || !function
                    .block_by_id(preheader)
                    .is_some_and(|p| p.terminator.kind == MirTerminatorKind::Goto(header.id))
                || !self.plain_scalar(condition)
                || !header
                    .statements
                    .iter()
                    .chain(&latch.statements)
                    .all(|s| self.scalar_step(s))
            {
                continue;
            }
            let Some(bindings) = self.loop_bindings(body, uses) else {
                continue;
            };
            let bindings = bindings
                .into_iter()
                .map(|(local, dims, writable)| Binding {
                    local,
                    dims,
                    writable,
                    base: self.builder.declare_var(types::I64),
                })
                .collect();
            loops.entries.insert(preheader, body.id);
            loops.bodies.insert(
                body.id,
                DenseLoop {
                    bindings,
                    first: self.builder.declare_var(types::I8),
                    ready: self.builder.declare_var(types::I8),
                },
            );
        }
        loops
    }

    pub(super) fn start_dense_loop(&mut self, plan: &DenseLoop) {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let no = self.builder.ins().iconst(types::I8, 0);
        let yes = self.builder.ins().iconst(types::I8, 1);
        self.builder.def_var(plan.first, yes);
        self.builder.def_var(plan.ready, no);
        for binding in &plan.bindings {
            self.builder.def_var(binding.base, zero);
        }
    }

    pub(super) fn finish_dense_iteration(&mut self, plan: &DenseLoop) -> Lowered<()> {
        let first = self.builder.use_var(plan.first);
        let resolve = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().brif(first, resolve, &[], done, &[]);
        self.builder.switch_to_block(resolve);
        let no = self.builder.ins().iconst(types::I8, 0);
        self.builder.def_var(plan.first, no);
        let mut ready = self.builder.ins().iconst(types::I8, 1);
        for b in &plan.bindings {
            let (handle, _) = self.scalar(&MirOperand::Place(MirPlace::local(b.local)))?;
            let dims: Vec<_> = b
                .dims
                .iter()
                .map(|&d| self.builder.ins().iconst(types::I64, d))
                .collect();
            let (shape, rank) = self.lower_word_array(&dims)?;
            let write = self.builder.ins().iconst(types::I32, i64::from(b.writable));
            let base = self
                .call_runtime(
                    &abi::device::TENSOR_F64_LOOP_BASE,
                    &[handle, shape, rank, write],
                )?
                .ok_or_else(|| Decline::new("dense FP64 loop base"))?;
            self.builder.def_var(b.base, base);
            let present = self.builder.ins().icmp_imm_s(IntCC::NotEqual, base, 0);
            ready = self.builder.ins().band(ready, present);
        }
        self.builder.def_var(plan.ready, ready);
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
        Ok(())
    }

    pub(super) fn dense_loop_access(
        &mut self,
        plan: &DenseLoop,
        stmt: &MirStatement,
    ) -> Lowered<bool> {
        let MirStatementKind::RuntimeCall { destination, call } = &stmt.kind else {
            return Ok(false);
        };
        let [receiver @ MirOperand::Place(place), index, rest @ ..] = call.args.as_slice() else {
            return Err(Decline::new("dense loop operands"));
        };
        let b = plan
            .bindings
            .iter()
            .find(|b| place.base == MirPlaceBase::Local(b.local))
            .ok_or_else(|| Decline::new("dense loop binding"))?;
        let words = self
            .fixed_coordinate_words(index)
            .ok_or_else(|| Decline::new("dense loop coordinates"))?
            .to_vec();
        // Check axes independently. In particular, a negative coordinate or
        // excess column can flatten to a valid ordinal. On failure replay the
        // original operation for its exact read/write fault and ordering.
        let mut direct = self.builder.use_var(plan.ready);
        let mut offset = self.builder.ins().iconst(types::I64, 0);
        for (&word, &dim) in words.iter().zip(&b.dims) {
            let valid = self
                .builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, word, dim);
            direct = self.builder.ins().band(direct, valid);
            let rows = self.builder.ins().imul_imm_s(offset, dim);
            offset = self.builder.ins().iadd(rows, word);
        }
        let fast = self.builder.create_block();
        let checked = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(checked);
        self.builder.ins().brif(direct, fast, &[], checked, &[]);
        self.builder.switch_to_block(fast);
        let base = self.builder.use_var(b.base);
        let bytes = self.builder.ins().ishl_imm_u(offset, 3);
        let ptr = self.builder.ins().iadd(base, bytes);
        if let Some(dest) = destination {
            let value = self
                .builder
                .ins()
                .load(types::F64, MemFlagsData::new(), ptr, 0);
            self.define_result(dest, Some(value), Rep::Float)?;
        } else {
            let elem = self.tensor_element_type(receiver)?;
            let (value, _) = self.element_operand(&rest[0], MirType::semantic(elem))?;
            self.builder.ins().store(MemFlagsData::new(), value, ptr, 0);
        }
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(checked);
        self.statement(stmt)?;
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
        Ok(true)
    }
}
