//! Stackless generator callbacks. Each suspension returns to the caller and keeps only
//! the planner's typed frame cells; no native stack frame survives a yield.
use super::{
    AbiParam, Block, BlockArg, Decline, FuncId, FunctionBuilder, FunctionLower, InstBuilder,
    Lowered, MemFlagsData, MirBlockId, MirFunctionId, ModuleState, Rep, Signature, TrapCode, Value,
    continuation_plan, lower_function_body, rep_of, types,
};

pub(super) struct ResumeState {
    pub(super) arena: Value,
    pub(super) sink: Value,
    env: Value,
    out: Value,
    error_offset: i32,
    cancel: Value,
    entry: Block,
    args: Vec<Value>,
    targets: Vec<Block>,
    plan: continuation_plan::ContinuationPlan,
    location: Option<(MirBlockId, usize)>,
}

impl ResumeState {
    pub(super) fn out(&self) -> Value {
        self.out
    }

    pub(super) fn error_frame(&self) -> (Value, i32) {
        (self.env, self.error_offset)
    }
}

pub(super) fn callback_signature(state: &ModuleState<'_>) -> Signature {
    let mut signature = state.module.make_signature();
    signature.params.extend([
        AbiParam::new(state.pointer),
        AbiParam::new(state.pointer),
        AbiParam::new(types::I8),
    ]);
    signature.returns.push(AbiParam::new(types::I8));
    signature
}

impl ModuleState<'_> {
    pub(super) fn continuation_plan(
        &self,
        generator: &super::MirFunction,
    ) -> Option<continuation_plan::ContinuationPlan> {
        if self.closure_environment(generator.id).is_some()
            || generator.params.iter().enumerate().any(|(index, _)| {
                self.input
                    .structs
                    .optional_params
                    .contains_key(&(generator.id, index))
                    || super::call::pointer_param(self.input.types, generator, index)
            })
        {
            return None;
        }
        let signature = self.signature_for(generator).ok()?;
        let prefix = u32::try_from(signature.params.len())
            .ok()?
            .checked_mul(16)?;
        let plan = continuation_plan::plan(generator, self.input.types, prefix).ok()?;
        for child in &plan.children {
            let route = generator
                .blocks
                .first()?
                .statements
                .iter()
                .find_map(|statement| {
                    let radix_mir_core::MirStatementKind::RuntimeCall {
                        destination: Some(place),
                        call,
                    } = &statement.kind
                    else {
                        return None;
                    };
                    let slot = match place.base {
                        radix_mir_core::MirPlaceBase::Local(id) => super::Slot::Local(id),
                        radix_mir_core::MirPlaceBase::Temp(id) => super::Slot::Temp(id),
                    };
                    if slot != child.open
                        || !matches!(call.intrinsic, radix_mir_core::MirIntrinsic::ChannelOpen)
                    {
                        return None;
                    }
                    let [
                        radix_mir_core::MirOperand::Constant(radix_mir_core::MirConstant::String(
                            symbol,
                        )),
                    ] = call.args.as_slice()
                    else {
                        return None;
                    };
                    Some(radix_lexer::string_literal::decode_textus_literal(
                        self.input.interner.resolve(*symbol),
                    ))
                })?;
            let id = self.input.structs.handler_targets.get(&route)?;
            let handler = self
                .input
                .program
                .indexed_function(&self.function_index, *id)?;
            if !handler.is_generator {
                return None;
            }
        }
        Some(plan)
    }
    pub(super) fn resume_body(&mut self, generator: MirFunctionId) -> Lowered<FuncId> {
        if let Some(id) = self.resume_bodies.get(&generator) {
            return Ok(*id);
        }
        let signature = callback_signature(self);
        let id = self
            .module
            .declare_anonymous_function(&signature)
            .map_err(super::cranelift_error)?;
        self.resume_bodies.insert(generator, id);
        self.runtime_addresses.insert(id);
        self.pending_resumes.push(generator);
        Ok(id)
    }
}

pub(super) fn define_resume_body(state: &mut ModuleState<'_>, id: MirFunctionId) -> Lowered<()> {
    let function = state
        .input
        .program
        .indexed_function(&state.function_index, id)
        .ok_or_else(|| Decline::new("unknown producer"))?;
    let plan = state
        .continuation_plan(function)
        .ok_or_else(|| Decline::new("unsupported producer continuation"))?;
    let body = state.resume_body(id)?;
    lower_function_body(state, function, Some((body, plan)))
}

pub(super) fn prepare(
    builder: &mut FunctionBuilder<'_>,
    state: &ModuleState<'_>,
    entry: Block,
    signature: &Signature,
    plan: continuation_plan::ContinuationPlan,
) -> Lowered<ResumeState> {
    let dispatch = builder.create_block();
    builder.append_block_params_for_function_params(dispatch);
    for param in &signature.params {
        builder.append_block_param(entry, param.value_type);
    }
    builder.switch_to_block(dispatch);
    let params = builder.block_params(dispatch);
    let (env, out, cancel) = (params[0], params[1], params[2]);
    let error_offset = super::stepped::env_offset(
        signature
            .params
            .len()
            .checked_sub(2)
            .ok_or_else(|| Decline::new("producer signature"))?,
    )?;
    let arena = builder
        .ins()
        .load(state.pointer, MemFlagsData::new(), env, 0);
    let sink = builder.ins().iconst(types::I64, 0);
    let mut args = vec![arena, sink];
    for (position, param) in signature.params.iter().skip(2).enumerate() {
        let offset = i32::try_from((position + 1) * 16)
            .map_err(|_| Decline::new("producer argument offset overflow"))?;
        args.push(
            builder
                .ins()
                .load(param.value_type, MemFlagsData::new(), env, offset),
        );
    }
    let targets = plan.points.iter().map(|_| builder.create_block()).collect();
    Ok(ResumeState {
        arena,
        sink,
        env,
        out,
        error_offset,
        cancel,
        entry,
        args,
        targets,
        plan,
        location: None,
    })
}

impl FunctionLower<'_, '_> {
    pub(super) fn initialize_resume_dispatch(&mut self) -> Lowered<()> {
        let r = self
            .resume
            .as_ref()
            .ok_or_else(|| Decline::new("missing resume state"))?;
        let (cancel, entry, args, env, pc_offset) =
            (r.cancel, r.entry, r.args.clone(), r.env, r.plan.pc_offset);
        let points: Vec<_> = r
            .plan
            .points
            .iter()
            .zip(&r.targets)
            .map(|(p, b)| (p.pc, *b))
            .collect();
        let cancelled = self.builder.create_block();
        let active = self.builder.create_block();
        self.builder.ins().brif(cancel, cancelled, &[], active, &[]);
        self.builder.switch_to_block(cancelled);
        self.finish_resume_children()?;
        let done = self.builder.ins().iconst(types::I8, 0);
        self.builder.ins().return_(&[done]);
        self.builder.switch_to_block(active);
        self.enter_function_frame()?;
        let pc = self
            .builder
            .ins()
            .load(types::I32, MemFlagsData::new(), env, pc_offset);
        for (number, target) in points {
            let next = self.builder.create_block();
            let matches = self.builder.ins().icmp_imm_s(
                cranelift_codegen::ir::condcodes::IntCC::Equal,
                pc,
                i64::from(number),
            );
            self.builder.ins().brif(matches, target, &[], next, &[]);
            self.builder.switch_to_block(next);
        }
        let invalid = self.builder.create_block();
        let zero =
            self.builder
                .ins()
                .icmp_imm_s(cranelift_codegen::ir::condcodes::IntCC::Equal, pc, 0);
        let args: Vec<_> = args.into_iter().map(BlockArg::Value).collect();
        self.builder.ins().brif(zero, entry, &args, invalid, &[]);
        self.builder.switch_to_block(invalid);
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(entry);
        Ok(())
    }

    pub(super) fn set_resume_location(&mut self, block: MirBlockId, statement: usize) {
        if let Some(resume) = &mut self.resume {
            resume.location = Some((block, statement));
        }
    }

    /// Remember an admitted child independently of its aliases and spilled locals.
    pub(super) fn remember_resume_child(&mut self, slot: super::Slot, handle: Value) {
        let Some(resume) = &self.resume else { return };
        let Some(child) = resume.plan.children.iter().find(|child| child.open == slot) else {
            return;
        };
        self.builder
            .ins()
            .store(MemFlagsData::new(), handle, resume.env, child.offset);
    }

    /// Cancel owned inbound children without resuming their ordinary execution.
    pub(super) fn finish_resume_children(&mut self) -> Lowered<()> {
        let Some(resume) = &self.resume else {
            return Ok(());
        };
        let env = resume.env;
        let offsets: Vec<_> = resume
            .plan
            .children
            .iter()
            .map(|child| child.offset)
            .collect();
        for offset in offsets {
            let handle = self
                .builder
                .ins()
                .load(types::I64, MemFlagsData::new(), env, offset);
            let zero = self.builder.ins().iconst(types::I64, 0);
            // Clear before invoking runtime cancellation, which may call nested callbacks.
            self.builder
                .ins()
                .store(MemFlagsData::new(), zero, env, offset);
            let live = self.builder.ins().icmp(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                handle,
                zero,
            );
            let finish = self.builder.create_block();
            let next = self.builder.create_block();
            self.builder.ins().brif(live, finish, &[], next, &[]);
            self.builder.switch_to_block(finish);
            let inbound = self.builder.ins().ineg(handle);
            self.call_runtime(&super::abi::SERMO_FINISH, &[inbound])?;
            self.builder.ins().jump(next, &[]);
            self.builder.switch_to_block(next);
        }
        Ok(())
    }

    pub(super) fn resume_yield(&mut self, rep: Rep, item: Value) -> Lowered<()> {
        let r = self
            .resume
            .as_ref()
            .ok_or_else(|| Decline::new("missing resume state"))?;
        let index = r
            .plan
            .points
            .iter()
            .position(|p| Some((p.block, p.statement)) == r.location)
            .ok_or_else(|| Decline::new("missing planned yield"))?;
        let (pc, target, env, out, pc_offset) = (
            r.plan.points[index].pc,
            r.targets[index],
            r.env,
            r.out,
            r.plan.pc_offset,
        );
        let mut slots = Vec::with_capacity(r.plan.slots.len());
        for planned in &r.plan.slots {
            if self.slots.ty(planned.slot) != Some(planned.ty)
                || rep_of(self.state.input.types, planned.ty)? != planned.rep
            {
                return Err(Decline::new("continuation slot type mismatch"));
            }
            slots.push((planned.slot, planned.offset));
        }
        let bits = self.element_bits(item, rep)?;
        self.builder.ins().store(MemFlagsData::new(), bits, out, 0);
        for (slot, offset) in &slots {
            let (var, rep) = self.slot(*slot)?;
            if rep == Rep::Unit {
                continue;
            }
            let value = self.builder.use_var(var);
            self.builder
                .ins()
                .store(MemFlagsData::new(), value, env, *offset);
        }
        let pc = self.builder.ins().iconst(types::I32, i64::from(pc));
        self.builder
            .ins()
            .store(MemFlagsData::new(), pc, env, pc_offset);
        self.leave_call_depth()?;
        let yielded = self.builder.ins().iconst(types::I8, 1);
        self.builder.ins().return_(&[yielded]);
        self.builder.switch_to_block(target);
        for (slot, offset) in slots {
            let (var, rep) = self.slot(slot)?;
            if rep == Rep::Unit {
                continue;
            }
            let ty = if self.int_carriers.is_wide_slot(slot) {
                types::I128
            } else {
                rep.cl_type()
                    .ok_or_else(|| Decline::new("resume slot type"))?
            };
            let value = self
                .builder
                .ins()
                .load(ty, MemFlagsData::new(), env, offset);
            self.builder.def_var(var, value);
        }
        Ok(())
    }
}
