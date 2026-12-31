//! Stepped cursor streams: a lazy generator walk lowered through the runtime's resumable
//! producer (`runtime/clif` `producer.rs`).
//!
//! MIR marks a direct `itera ex` walk over a generator call `stepped`: the cursor's result
//! temp is read only by the walk, whose condition re-reads `Length` before each `cursor[i]`
//! read. A generator whose body is not proven finite and effect-free cannot be drained up
//! front without reordering its effects against the loop body or hanging on an unbounded
//! producer, so this lowering keeps it lazy:
//!
//! - The producer is the generator body itself. A generator's hidden second parameter is its
//!   sink: a list pointer collects every `cede` (the eager path), and `0` hands each `cede`
//!   to the runtime yield. One compiled body serves both. A small per-generator trampoline,
//!   the `(env) -> i64` body the runtime starts, reads the arena and the arguments from the
//!   environment, calls the generator with sink `0`, and returns `0` on completion or `1`
//!   after storing an error payload in the environment.
//! - The consumer holds the producer handle, walk counters, the current value and any
//!   terminal error in frontend variables. `Length`
//!   resumes the producer one step only when the previous value was read, exactly as the
//!   oracle's `cursor_step_length`; `cursor[i]` reads the pulled value and marks it read.
//! - Leaving the walk early simply never resumes the producer again, so none of its later
//!   effects can run. Its handle is finished (cancelled) when the same stream starts again and
//!   on every return of the consuming function; a handle the runtime already retired on
//!   exhaustion is zeroed first, so a finish never reaches a reused handle.
//!
//! The environment is a stack slot of the consuming frame: the body reads it only when it
//! runs, inside the consumer's `producer_next`, while that frame is live. The terminal
//! rendezvous also orders the producer's error-word store before the consumer reads it.
//!
//! Admission is shared with `capability.rs`: [`stepped_walk_temps`] for the consumer shape and
//! [`stepped_producer_refusal`] for the producer. Anything else keeps a named refusal.

use super::{
    AbiParam, Decline, FuncId, FunctionBuilder, FunctionBuilderContext, FunctionLower, FxHashMap,
    InstBuilder, Lowered, MemFlagsData, MirBlockId, MirCallee, MirFunction, MirFunctionId,
    MirIntrinsic, MirOperand, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatementKind,
    MirTempId, MirTerminatorKind, MirValueKind, ModuleState, Rep, StackSlotData, StackSlotKind,
    TrapCode, Type, Value, Variable, abi, cranelift_error, rep_of, resolve, types,
};
use radix_hir::DefId;
use radix_mir_core::MirCollectionOp;
use radix_mir_core::visit::MirVisitor;

/// Bytes per environment word: wide enough for an `i128` argument carrier.
const ENV_WORD: u32 = 16;

/// The `producer_next` status for a value that crossed into the out cell.
const NEXT_VALUE: i64 = 1;
/// The `producer_next` status for a producer that ended with an error payload in the out cell.
const NEXT_ERROR: i64 = -1;
/// The `producer_yield` status indicating the consumer resumed the producer body.
const YIELD_RESUMED: i64 = 1;

/// Refusal of a stepped walk whose consumer shape this lowering does not take.
pub(crate) const STEPPED_SHAPE_GAP: &str =
    "stepped cursor stream (requires lazy generator suspension)";

/// Why a stepped stream over `callee` cannot run as a resumable producer, or `None` when its
/// unique generator body is admitted.
#[must_use]
pub(crate) fn stepped_producer_refusal(
    program: &MirProgram,
    callee: DefId,
) -> Option<&'static str> {
    let mut matches = program
        .functions
        .iter()
        .filter(|function| function.source == Some(callee));
    let (Some(function), None) = (matches.next(), matches.next()) else {
        return Some("stepped cursor stream of an ambiguous producer");
    };
    if !function.is_generator {
        Some("stepped cursor stream of a non-generator")
    } else {
        None
    }
}

/// The stepped cursor temps of `function` whose only uses are the walk's own `Length` reads
/// and indexed element reads, mapped to their generator. A temp written by more than one
/// stepped stream, or read any other way, is absent and keeps [`STEPPED_SHAPE_GAP`].
#[must_use]
pub(crate) fn stepped_walk_temps(function: &MirFunction) -> FxHashMap<MirTempId, DefId> {
    let mut candidates: FxHashMap<MirTempId, (DefId, usize)> = FxHashMap::default();
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call,
        } = &statement.kind
            && let MirIntrinsic::CursorStream(stream) = &call.intrinsic
            && stream.stepped
            && destination.projections.is_empty()
            && let MirPlaceBase::Temp(temp) = destination.base
        {
            candidates
                .entry(temp)
                .and_modify(|entry| entry.1 += 1)
                .or_insert((stream.callee, 1));
        }
    }
    candidates.retain(|_, (_, writes)| *writes == 1);
    if candidates.is_empty() {
        return FxHashMap::default();
    }
    // Every admitted use, plus the one write, must account for every appearance of the temp.
    let mut allowed: FxHashMap<MirTempId, usize> = FxHashMap::default();
    for block in &function.blocks {
        for statement in &block.statements {
            let temp = match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(MirCollectionOp::Length)
                    ) =>
                {
                    match call.args.as_slice() {
                        [MirOperand::Place(place)] if place.projections.is_empty() => {
                            temp_base(place)
                        }
                        _ => None,
                    }
                }
                MirStatementKind::Assign { value, .. } => match &value.kind {
                    MirValueKind::Operand(MirOperand::Place(place)) => element_read_temp(place),
                    _ => None,
                },
                _ => None,
            };
            if let Some(temp) = temp {
                *allowed.entry(temp).or_default() += 1;
            }
        }
        if let MirTerminatorKind::TryCall {
            callee: MirCallee::Value(operand),
            args,
            ..
        } = &block.terminator.kind
            && args.is_empty()
            && let Some(temp) = match operand {
                MirOperand::Place(place) if place.projections.is_empty() => temp_base(place),
                MirOperand::Temp(temp) => Some(*temp),
                _ => None,
            }
        {
            *allowed.entry(temp).or_default() += 1;
        }
    }
    let mut appearances = TempAppearances {
        counts: FxHashMap::default(),
    };
    for block in &function.blocks {
        appearances.visit_block(block);
    }
    candidates
        .into_iter()
        .filter(|(temp, _)| {
            appearances.counts.get(temp).copied().unwrap_or(0)
                == 1 + allowed.get(temp).copied().unwrap_or(0)
        })
        .map(|(temp, (callee, _))| (temp, callee))
        .collect()
}

/// The temp a projection-free place names.
fn temp_base(place: &MirPlace) -> Option<MirTempId> {
    match place.base {
        MirPlaceBase::Temp(temp) => Some(temp),
        MirPlaceBase::Local(_) => None,
    }
}

/// The temp read by `temp[i]`, the walk's element read.
fn element_read_temp(place: &MirPlace) -> Option<MirTempId> {
    match place.projections.as_slice() {
        [MirProjection::Index(_) | MirProjection::ProvenIndex(_)] => temp_base(place),
        _ => None,
    }
}

/// Count every appearance of each temp, as a place base or as a temp operand.
struct TempAppearances {
    counts: FxHashMap<MirTempId, usize>,
}

impl MirVisitor for TempAppearances {
    fn visit_place(&mut self, place: &MirPlace) {
        if let MirPlaceBase::Temp(temp) = place.base {
            *self.counts.entry(temp).or_default() += 1;
        }
        radix_mir_core::visit::walk_place(self, place);
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(temp) = operand {
            *self.counts.entry(*temp).or_default() += 1;
        }
        radix_mir_core::visit::walk_operand(self, operand);
    }
}

/// One stepped walk's consumer state, held in frontend variables of the consuming function.
pub(super) struct SteppedCursor {
    /// The live producer handle; 0 before the first start and after the runtime retired it.
    handle: Variable,
    /// Values pulled so far: the walk's `Length`.
    pulled: Variable,
    /// 1 while the last pulled value has not been read.
    pending: Variable,
    /// The last pulled value's payload bits.
    current: Variable,
    /// 1 when the producer ended with an error not yet settled.
    failed: Variable,
    /// The error payload bits delivered by `NEXT_ERROR`.
    error_bits: Variable,
    /// Environment address, including the producer error word.
    env: Variable,
    /// Offset of the reserved error word after carried arguments.
    error_offset: i32,
    /// The element carrier.
    element: Rep,
    /// The producer's declared error representation, if failable.
    error_rep: Option<Rep>,
}

impl ModuleState<'_> {
    /// Declare or reuse the producer trampoline of a generator; its body is defined by the
    /// module's pending-work loop through [`define_producer_body`].
    pub(super) fn producer_body(&mut self, generator: MirFunctionId) -> Lowered<FuncId> {
        if let Some(found) = self.producer_bodies.get(&generator) {
            return Ok(*found);
        }
        let mut signature = self.module.make_signature();
        signature.params.push(AbiParam::new(self.pointer));
        signature.returns.push(AbiParam::new(types::I64));
        let id = self
            .module
            .declare_anonymous_function(&signature)
            .map_err(cranelift_error)?;
        self.producer_bodies.insert(generator, id);
        // The runtime calls this body on the producer thread: it crosses the runtime boundary.
        self.runtime_addresses.insert(id);
        self.pending_producers.push(generator);
        Ok(id)
    }
}

/// Define the trampoline the runtime runs on the producer's thread: read the arena and the
/// arguments from the environment, run the generator with sink 0 (every `cede` yields), and
/// report completion or store the error payload and report failure.
///
/// # Errors
///
/// Unknown generators, unsupported signatures and Cranelift failures decline.
pub(super) fn define_producer_body(
    state: &mut ModuleState<'_>,
    generator: MirFunctionId,
) -> Lowered<()> {
    let body = state.producer_body(generator)?;
    let target = state.function_id(generator)?;
    let function = state
        .input
        .program
        .indexed_function(&state.function_index, generator)
        .ok_or_else(|| Decline::new("unknown producer"))?;
    let inner = state.signature_for(function)?;
    let has_error = function.error_ty.is_some();
    let error_offset = env_offset(inner.params.len() - 2)?;
    let pointer = state.pointer;
    let mut signature = state.module.make_signature();
    signature.params.push(AbiParam::new(pointer));
    signature.returns.push(AbiParam::new(types::I64));
    let mut context = state.module.make_context();
    context.func.signature = signature;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        let env = builder.block_params(block)[0];
        let flags = MemFlagsData::new();
        let arena = builder.ins().load(pointer, flags, env, 0);
        let sink = builder.ins().iconst(types::I64, 0);
        let mut args = vec![arena, sink];
        // Parameters after the arena and the sink, in declaration order.
        for (position, param) in inner.params.iter().skip(2).enumerate() {
            let offset = env_offset(position)?;
            args.push(builder.ins().load(param.value_type, flags, env, offset));
        }
        let reference = state.module.declare_func_in_func(target, builder.func);
        let call = builder.ins().call(reference, &args);
        if has_error {
            let results = builder.inst_results(call);
            let status = results[0];
            let payload = results[1];
            let fail_block = builder.create_block();
            let done_block = builder.create_block();
            builder.ins().brif(status, fail_block, &[], done_block, &[]);

            builder.switch_to_block(fail_block);
            builder.ins().store(flags, payload, env, error_offset);
            let done = builder.ins().iconst(types::I64, 1);
            builder.ins().return_(&[done]);

            builder.switch_to_block(done_block);
        }
        let done = builder.ins().iconst(types::I64, 0);
        builder.ins().return_(&[done]);
        builder.seal_all_blocks();
        builder.finalize(state.module.isa().frontend_config());
    }
    state
        .module
        .define_function(body, &mut context)
        .map_err(|error| Decline::new(format!("cranelift: {error:?}")))
}

/// The environment offset of argument `position`; word 0 holds the arena.
pub(super) fn env_offset(position: usize) -> Lowered<i32> {
    u32::try_from(position + 1)
        .ok()
        .and_then(|word| word.checked_mul(ENV_WORD))
        .and_then(|offset| i32::try_from(offset).ok())
        .ok_or_else(|| {
            crate::lower::decline_not_yet!(
                "stepped_cursor_stream_with_too_many_arguments",
                "stepped cursor stream with too many arguments"
            )
        })
}

impl FunctionLower<'_, '_> {
    /// Declare the consumer state of every stepped walk this function lowers lazily, zeroed in
    /// the entry block so a finish before the first start, or on a path that never started the
    /// producer, is a no-op on handle 0.
    pub(super) fn declare_stepped_cursors(&mut self, function: &MirFunction) -> Lowered<()> {
        for (temp, callee) in stepped_walk_temps(function) {
            if crate::capability::finite_pure_generator_source(self.state.input.program, callee) {
                continue;
            }
            let element = self.stepped_element(temp)?;
            let error_rep = self
                .state
                .input
                .program
                .functions
                .iter()
                .find(|candidate| candidate.source == Some(callee))
                .and_then(|candidate| candidate.error_ty)
                .map(|error_ty| rep_of(self.state.input.types, error_ty))
                .transpose()?;
            let generator = self
                .state
                .input
                .program
                .functions
                .iter()
                .find(|f| f.source == Some(callee))
                .ok_or_else(|| Decline::new("unknown producer"))?;
            let error_offset = env_offset(self.state.signature_for(generator)?.params.len() - 2)?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let variables: [Variable; 7] =
                std::array::from_fn(|_| self.builder.declare_var(types::I64));
            for variable in variables {
                self.builder.def_var(variable, zero);
            }
            let [handle, pulled, pending, current, failed, error_bits, env] = variables;
            self.protocol.stepped.insert(
                temp,
                SteppedCursor {
                    handle,
                    pulled,
                    pending,
                    current,
                    failed,
                    error_bits,
                    env,
                    error_offset,
                    element,
                    error_rep,
                },
            );
        }
        Ok(())
    }

    /// The element carrier of a stepped cursor temp typed as its element list.
    fn stepped_element(&self, temp: MirTempId) -> Lowered<Rep> {
        let ty = self.place_type(&MirPlace::temp(temp))?;
        let table = self.state.input.types;
        match resolve(table, ty.semantic_id()) {
            Type::Array(element) | Type::Cursor(element) => {
                rep_of(table, radix_mir_core::MirType::semantic(*element))
            }
            _ => Err(Decline::new("stepped cursor temp is not an element list")),
        }
    }

    /// The stepped cursor a projection-free temp place names, if this function lowers it lazily.
    fn stepped_temp(&self, place: &MirPlace) -> Option<MirTempId> {
        temp_base(place).filter(|temp| self.protocol.stepped.contains_key(temp))
    }

    /// Start the producer of a stepped walk: finish the producer this stream started on an
    /// earlier pass, write the arena and the arguments into a frame-local environment, start
    /// the trampoline and reset the walk's counters.
    pub(super) fn stepped_cursor_start(
        &mut self,
        destination: &MirPlace,
        callee: DefId,
        args: &[MirOperand],
    ) -> Lowered<()> {
        if !destination.projections.is_empty() {
            return Err(crate::lower::decline_not_yet!(
                "stepped_cursor_stream_requires_lazy_generator_suspension",
                STEPPED_SHAPE_GAP
            ));
        }
        let Some(temp) = self.stepped_temp(destination) else {
            return Err(crate::lower::decline_not_yet!(
                "stepped_cursor_stream_requires_lazy_generator_suspension",
                STEPPED_SHAPE_GAP
            ));
        };
        if let Some(reason) = stepped_producer_refusal(self.state.input.program, callee) {
            return Err(crate::lower::decline_not_yet!(
                "stepped_cursor_stream_producer",
                reason
            ));
        }
        let generator = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.source == Some(callee))
            .ok_or_else(|| Decline::new("unknown producer"))?;
        let id = generator.id;
        if self.state.closure_environment(id).is_some() {
            return Err(crate::lower::decline_not_yet!(
                "stepped_cursor_stream_of_a_capturing_producer",
                "stepped cursor stream of a capturing producer",
            ));
        }
        if (0..generator.params.len())
            .any(|index| super::call::pointer_param(self.state.input.types, generator, index))
        {
            return Err(crate::lower::decline_not_yet!(
                "stepped_cursor_stream_of_a_by_reference_producer_parameter",
                "stepped cursor stream of a by-reference producer parameter",
            ));
        }
        if args.len() != generator.params.len() {
            return Err(Decline::new("stepped cursor stream arity"));
        }
        let params: Vec<Rep> = generator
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
        let continuation = self.state.continuation_plan(generator);
        let cursor = &self.protocol.stepped[&temp];
        let (handle, pulled, pending, current, failed, error_bits, env_var) = (
            cursor.handle,
            cursor.pulled,
            cursor.pending,
            cursor.current,
            cursor.failed,
            cursor.error_bits,
            cursor.env,
        );
        // A unit `cede` hands nothing to the sink, so such a walk would never step.
        if cursor.element == Rep::Unit {
            return Err(crate::lower::decline_not_yet!(
                "stepped_cursor_stream_of_unit_values",
                "stepped cursor stream of unit values"
            ));
        }

        // A stream started again (an enclosing loop) abandons the walk it started before.
        let previous = self.builder.use_var(handle);
        self.call_runtime(&abi::PRODUCER_FINISH, &[previous])?;

        let words = u32::try_from(args.len() + 2)
            .ok()
            .and_then(|words| words.checked_mul(ENV_WORD))
            .ok_or_else(|| {
                crate::lower::decline_not_yet!(
                    "stepped_cursor_stream_with_too_many_arguments",
                    "stepped cursor stream with too many arguments"
                )
            })?;
        let words = continuation.as_ref().map_or(words, |plan| plan.size);
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            words,
            4,
        ));
        let pointer = self.state.pointer;
        let env = self.builder.ins().stack_addr(pointer, slot, 0);
        self.builder.def_var(env_var, env);
        let flags = MemFlagsData::new();
        if continuation.is_some() {
            let zero = self.builder.ins().iconst(types::I64, 0);
            for offset in (0..words).step_by(8) {
                self.builder.ins().store(flags, zero, env, offset as i32);
            }
        }
        let arena = self.abi.arena();
        self.builder.ins().store(flags, arena, env, 0);
        let mut position = 0usize;
        for (arg, want) in args.iter().zip(params) {
            // A unit parameter is erased from the generator's signature, so it has no
            // environment word either: the producer loads only the carried parameters.
            if want == Rep::Unit {
                continue;
            }
            let (value, have) = self.scalar(arg)?;
            let value = self.coerce(value, have, want)?;
            self.builder
                .ins()
                .store(flags, value, env, env_offset(position)?);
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
        let body = self.builder.ins().func_addr(pointer, reference);
        let started = self
            .call_runtime(
                if continuation.is_some() {
                    &abi::PRODUCER_START_STACKLESS
                } else {
                    &abi::PRODUCER_START
                },
                &[body, env],
            )?
            .ok_or_else(|| Decline::new("producer start result"))?;
        // Handle 0 is the runtime's fail-closed "no producer"; walking it would silently read
        // an empty stream, so a failed start stops the program instead.
        self.builder.ins().trapz(started, TrapCode::unwrap_user(1));
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(handle, started);
        self.builder.def_var(pulled, zero);
        self.builder.def_var(pending, zero);
        self.builder.def_var(current, zero);
        self.builder.def_var(failed, zero);
        self.builder.def_var(error_bits, zero);
        Ok(())
    }

    /// Lower `Length` of a stepped walk: resume the producer one step unless the last pulled
    /// value is still unread, and answer the number of values pulled. Exhaustion leaves the
    /// count unchanged, so the walk's `index < length` test fails.
    pub(super) fn stepped_cursor_length(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<Option<()>> {
        let ([MirOperand::Place(place)], Some(destination)) = (args, destination) else {
            return Ok(None);
        };
        if !place.projections.is_empty() {
            return Ok(None);
        }
        let Some(temp) = self.stepped_temp(place) else {
            return Ok(None);
        };
        let cursor = &self.protocol.stepped[&temp];
        let (handle, pulled, pending, current, failed, error_bits, env_var) = (
            cursor.handle,
            cursor.pulled,
            cursor.pending,
            cursor.current,
            cursor.failed,
            cursor.error_bits,
            cursor.env,
        );

        let error_offset = cursor.error_offset;
        let pull = self.builder.create_block();
        let got = self.builder.create_block();
        let ended = self.builder.create_block();
        let errored = self.builder.create_block();
        let join = self.builder.create_block();
        let unread = self.builder.use_var(pending);
        self.builder.ins().brif(unread, join, &[], pull, &[]);

        self.builder.switch_to_block(pull);
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            8,
            3,
        ));
        let cell = self.builder.ins().stack_addr(self.state.pointer, slot, 0);
        let live = self.builder.use_var(handle);
        // The producer body runs inside this call and may reach any collecting runtime entry.
        self.publish_tensors();
        let status = self
            .call_runtime(&abi::PRODUCER_NEXT, &[live, cell])?
            .ok_or_else(|| Decline::new("producer next result"))?;
        let is_value = self.builder.ins().icmp_imm_s(
            cranelift_codegen::ir::condcodes::IntCC::Equal,
            status,
            NEXT_VALUE,
        );
        self.builder.ins().brif(is_value, got, &[], ended, &[]);

        self.builder.switch_to_block(got);
        let bits = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), cell, 0);
        self.builder.def_var(current, bits);
        let count = self.builder.use_var(pulled);
        let count = self.builder.ins().iadd_imm_s(count, 1);
        self.builder.def_var(pulled, count);
        let one = self.builder.ins().iconst(types::I64, 1);
        self.builder.def_var(pending, one);
        self.builder.ins().jump(join, &[]);

        // The runtime retired the handle on its terminal outcome; forget it so no later finish
        // can reach a handle reissued to another producer. If the producer ended with an error,
        // latch its payload for the loop's trailing settlement `TryCall`.
        self.builder.switch_to_block(ended);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(handle, zero);
        let is_error = self.builder.ins().icmp_imm_s(
            cranelift_codegen::ir::condcodes::IntCC::Equal,
            status,
            NEXT_ERROR,
        );
        self.builder.ins().brif(is_error, errored, &[], join, &[]);

        self.builder.switch_to_block(errored);
        let env = self.builder.use_var(env_var);
        let err_bits = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), env, error_offset);
        let one = self.builder.ins().iconst(types::I64, 1);
        self.builder.def_var(failed, one);
        self.builder.def_var(error_bits, err_bits);
        self.builder.ins().jump(join, &[]);

        self.builder.switch_to_block(join);
        let length = self.builder.use_var(pulled);
        self.define_result(destination, Some(length), Rep::Int)?;
        Ok(Some(()))
    }

    /// Read a stepped walk's element: the value the last `Length` pulled, now marked read.
    pub(super) fn stepped_cursor_read(&mut self, place: &MirPlace) -> Option<(Value, Rep)> {
        let temp =
            element_read_temp(place).filter(|temp| self.protocol.stepped.contains_key(temp))?;
        let cursor = &self.protocol.stepped[&temp];
        let (pending, current, element) = (cursor.pending, cursor.current, cursor.element);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(pending, zero);
        let bits = self.builder.use_var(current);
        Some((self.element_value(bits, element), element))
    }

    /// Cancel every producer this function may still hold, on each returning path.
    pub(super) fn finish_stepped_cursors(&mut self) -> Lowered<()> {
        let handles: Vec<Variable> = self
            .protocol
            .stepped
            .values()
            .map(|cursor| cursor.handle)
            .collect();
        for handle in handles {
            let live = self.builder.use_var(handle);
            self.call_runtime(&abi::PRODUCER_FINISH, &[live])?;
        }
        Ok(())
    }

    /// Settle a stepped cursor stream after its loop exits: if the producer ended with an error,
    /// clear the one-shot failure flag, store the payload into `error_place`, and jump to
    /// `error_block`; otherwise jump to `ok_block`.
    pub(super) fn try_stepped_cursor_settle(
        &mut self,
        operand: &MirOperand,
        ok_block: MirBlockId,
        error_place: &MirPlace,
        error_block: MirBlockId,
    ) -> Lowered<Option<()>> {
        let temp = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => self.stepped_temp(place),
            MirOperand::Temp(temp) if self.protocol.stepped.contains_key(temp) => Some(*temp),
            _ => None,
        };
        let Some(temp) = temp else {
            return Ok(None);
        };
        let cursor = &self.protocol.stepped[&temp];
        let (failed, error_bits, error_rep) = (cursor.failed, cursor.error_bits, cursor.error_rep);
        let ok_target = self.block(ok_block)?;
        let error_target = self.block(error_block)?;
        let is_failed = self.builder.use_var(failed);
        let failed_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_failed, failed_block, &[], ok_target, &[]);

        self.builder.switch_to_block(failed_block);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(failed, zero);
        let Some(error_rep) = error_rep else {
            return Err(Decline::new("stepped cursor settle without error type"));
        };
        let bits = self.builder.use_var(error_bits);
        let error = self.element_value(bits, error_rep);
        let (variable, slot_rep) = self.place_slot(error_place)?;
        let error = self.coerce(error, error_rep, slot_rep)?;
        self.define_slot(variable, error);
        self.builder.ins().jump(error_target, &[]);
        Ok(Some(()))
    }

    /// Cleanly exit a generator function: close its frame (detaching/releasing any child arena,
    /// finishing any nested stepped cursors, leaving tensor roots, and decrementing call depth)
    /// and return normal completion.
    pub(super) fn return_from_generator(&mut self) -> Lowered<()> {
        let child = self.detach_arena_child()?;
        self.finish_resume_children()?;
        self.finish_stepped_cursors()?;
        self.leave_tensor_roots()?;
        if let Some(child) = child {
            self.release_arena_child(child)?;
        }
        self.leave_call_depth()?;
        if self.resume.is_some() {
            let done = self.builder.ins().iconst(types::I8, 0);
            self.builder.ins().return_(&[done]);
            return Ok(());
        }
        if self.abi.is_failable() {
            let ok = self.builder.ins().iconst(types::I8, 0);
            let zero = self.builder.ins().iconst(types::I64, 0);
            self.builder.ins().return_(&[ok, zero]);
        } else {
            self.builder.ins().return_(&[]);
        }
        Ok(())
    }

    /// Hand one `cede` to the generator's sink: a nonzero sink is the eager collector list, and
    /// sink 0 means the body runs as a resumable producer, so the value goes to the runtime
    /// yield. When the yield reports cancellation (any status other than `YIELD_RESUMED`), branch
    /// directly to the generator's clean exit without running further effects.
    pub(super) fn cede_to_sink(&mut self, sink: Value, rep: Rep, item: Value) -> Lowered<()> {
        if self.resume.is_some() {
            return self.resume_yield(rep, item);
        }
        let push = self.builder.create_block();
        let hand_off = self.builder.create_block();
        let cancelled = self.builder.create_block();
        let after = self.builder.create_block();
        self.builder.ins().brif(sink, push, &[], hand_off, &[]);

        self.builder.switch_to_block(push);
        let tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(rep)?);
        self.push_list_element(sink, tag, item, rep)?;
        self.builder.ins().jump(after, &[]);

        self.builder.switch_to_block(hand_off);
        let bits = self.element_bits(item, rep)?;
        let status = self
            .call_runtime(&abi::PRODUCER_YIELD, &[bits])?
            .ok_or_else(|| Decline::new("producer yield result"))?;
        let resumed = self.builder.ins().icmp_imm_s(
            cranelift_codegen::ir::condcodes::IntCC::Equal,
            status,
            YIELD_RESUMED,
        );
        self.builder.ins().brif(resumed, after, &[], cancelled, &[]);

        self.builder.switch_to_block(cancelled);
        self.return_from_generator()?;

        self.builder.switch_to_block(after);
        Ok(())
    }
}

#[cfg(test)]
#[path = "stepped_test.rs"]
mod stepped_test;
