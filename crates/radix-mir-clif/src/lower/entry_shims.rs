//! Host entry wrappers shared by object and JIT emission.
//!
//! `lower_module` supplies an optional declared entry and four display tokens in the order true,
//! false, none, tuple. This module defines exported `faber_clif_incipit(arena) -> i32`, requesting
//! token installation before calling the MIR entry. It additionally exports C `main(argc, argv)`
//! for process-mode objects; in-process images leave launch and arena ownership to their host.
//!
//! The entry must need only the hidden arena argument: user parameters are refused in
//! `lower_module`, while generator/closure hidden parameters remain a caller precondition here.
//! No entry is valid and returns status zero; an entry with an initial `i64` return supplies a
//! POSIX status only after a signed 0..=255 check. Out-of-range values call the runtime logic-trap
//! route instead of being truncated. This is an ABI convention, not signature validation or
//! alternate-exit handling. Each incipit installs its entry's display tokens on the executing
//! arena so mixed-locale bundles and independent runs keep their own vocabulary.
//!
//! Emission interns token bytes and mutates module declarations/definitions, returning `Decline`
//! on runtime-import or Cranelift failures without rollback. It does not run the entry, print
//! diagnostics, write files, or launch a process. `runtime/clif/src/lib.rs` owns argument capture,
//! root-arena lifetime, and flushing; `jit.rs` owns the finished object bytes or in-memory image.

use handroll::FxHashMap;
use radix_mir_core::MirFunctionId;

use super::{
    AbiParam, DataId, Decline, EntryMode, FuncId, FunctionBuilder, FunctionBuilderContext,
    FunctionLower, InstBuilder, IntCC, Linkage, Lowered, MemFlagsData, ModuleState, Rep, TrapCode,
    Value, abi, cranelift_error, rep_of, types,
};

fn emit_static_route_registrations(
    state: &mut ModuleState<'_>,
    builder: &mut FunctionBuilder<'_>,
    arena: Value,
    static_routes: &[(String, FuncId)],
) -> Lowered<()> {
    if static_routes.is_empty() {
        return Ok(());
    }
    let register_id = state.runtime_id(&abi::SERMO_REGISTER_STATIC_ROUTE)?;
    let register_ref = state.module.declare_func_in_func(register_id, builder.func);
    for (route, trampoline_id) in static_routes {
        let route_data = state.string_data(route.as_bytes())?;
        let route_global = state.module.declare_data_in_func(route_data, builder.func);
        let route_ptr = builder.ins().symbol_value(state.pointer, route_global);
        let route_len = builder
            .ins()
            .iconst(types::I64, i64::try_from(route.len()).unwrap_or(0));
        let tramp_ref = state
            .module
            .declare_func_in_func(*trampoline_id, builder.func);
        let tramp_addr = builder.ins().func_addr(state.pointer, tramp_ref);
        builder
            .ins()
            .call(register_ref, &[arena, route_ptr, route_len, tramp_addr]);
    }
    Ok(())
}

/// Define the incipit and, in process mode, C `main`; return the incipit's module-local ID.
///
/// `entry`, when present, must be declared in this module with an arena-only parameter list and
/// the supported ordinary entry return convention. `None` still requests tokens but runs no MIR.
/// In-process mode omits `main`, allowing the host to call the incipit with its own runtime setup
/// and live arena. Display token strings are raw UTF-8 bytes paired with byte lengths, not runtime
/// text handles or NUL-terminated strings. Empty tokens have length zero; a length outside `i64`
/// also becomes zero rather than returning an emission error.
///
/// # Errors
///
/// Token data and function definitions are retained in `state`; import, declaration, or definition
/// failures return `Decline` with no rollback. The caller must not request duplicate exported
/// entry symbols, nor supply an entry needing a collector, environment, or alternate-exit protocol.
pub(super) fn define_entry_shims(
    state: &mut ModuleState<'_>,
    entry: Option<FuncId>,
    mode: EntryMode,
    static_routes: &[(String, FuncId)],
) -> Lowered<FuncId> {
    let tokens = state.input.tokens.clone();
    // Only a process entry honors a help request; an in-process host owns its own arguments.
    let help = state
        .input
        .cli_help
        .clone()
        .filter(|_| mode == EntryMode::Process);
    if mode == EntryMode::InProcessValue {
        if state
            .input
            .entry
            .and_then(|id| state.input.program.functions.iter().find(|f| f.id == id))
            .is_some_and(|f| {
                rep_of(state.input.types, f.return_ty).is_ok_and(|rep| rep == Rep::ByteRef)
            })
        {
            return Err(Decline::new("byte-list carrier at host entry"));
        }
        let token_data: Vec<DataId> = tokens
            .iter()
            .map(|token| state.string_data(token.as_bytes()))
            .collect::<Lowered<_>>()?;
        let set_tokens = state.runtime_id(&abi::SET_DISPLAY_TOKENS)?;
        return define_value_shim(state, entry, &token_data, set_tokens, static_routes);
    }

    let incipit_id = define_incipit_shim(
        state,
        abi::PROGRAM_INCIPIT,
        state.input.entry,
        entry,
        &tokens,
        help.as_deref(),
        static_routes,
    )?;

    if mode == EntryMode::InProcess {
        return Ok(incipit_id);
    }
    let main_target = state.runtime_id(&abi::MAIN)?;

    // Delegate process setup to the runtime; its run_program also serves in-process JIT launches.
    // MAIN is exceptional among runtime imports: it has no hidden arena, because it creates one.
    let mut main_signature = state.module.make_signature();
    main_signature.params.push(AbiParam::new(types::I32));
    main_signature.params.push(AbiParam::new(state.pointer));
    main_signature.returns.push(AbiParam::new(types::I32));
    let main_id = state
        .module
        .declare_function("main", Linkage::Export, &main_signature)
        .map_err(cranelift_error)?;
    let mut context = state.module.make_context();
    context.func.signature = main_signature;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        let count = builder.block_params(block)[0];
        let values = builder.block_params(block)[1];
        let target = state.module.declare_func_in_func(main_target, builder.func);
        let incipit_ref = state.module.declare_func_in_func(incipit_id, builder.func);
        state.runtime_addresses.insert(incipit_id);
        let incipit_address = builder.ins().func_addr(state.pointer, incipit_ref);
        let call = builder
            .ins()
            .call(target, &[count, values, incipit_address]);
        let result = builder.inst_results(call)[0];
        builder.ins().return_(&[result]);
        builder.seal_all_blocks();
        builder.finalize(state.module.isa().frontend_config());
    }
    state
        .module
        .define_function(main_id, &mut context)
        .map_err(cranelift_error)?;
    Ok(incipit_id)
}

/// Define one exported arena-taking entry shim per `(mir_id, func_id, tokens)` in `entries`.
///
/// Each shim installs its own entry's display tokens, invokes that entry's lowered body, checks
/// integer exit status bounds when present, and finishes the device session when configured.
pub(super) fn define_bundle_entry_shims(
    state: &mut ModuleState<'_>,
    entries: &[(MirFunctionId, FuncId, [String; 4])],
    static_routes: &[(String, FuncId)],
) -> Lowered<FxHashMap<MirFunctionId, FuncId>> {
    let mut shims = FxHashMap::default();
    for (index, (mir_id, func_id, tokens)) in entries.iter().enumerate() {
        let symbol = format!("{}_case_{index}", abi::PROGRAM_INCIPIT);
        let shim_id = define_incipit_shim(
            state,
            &symbol,
            Some(*mir_id),
            Some(*func_id),
            tokens,
            None,
            static_routes,
        )?;
        shims.insert(*mir_id, shim_id);
    }
    Ok(shims)
}

/// Define one exported `(arena) -> i32` entry shim with the given symbol name and display tokens.
fn define_incipit_shim(
    state: &mut ModuleState<'_>,
    symbol: &str,
    mir_entry: Option<MirFunctionId>,
    entry: Option<FuncId>,
    tokens: &[String; 4],
    help: Option<&str>,
    static_routes: &[(String, FuncId)],
) -> Lowered<FuncId> {
    if mir_entry
        .and_then(|id| state.input.program.functions.iter().find(|f| f.id == id))
        .is_some_and(|f| {
            rep_of(state.input.types, f.return_ty).is_ok_and(|rep| rep == Rep::ByteRef)
        })
    {
        return Err(Decline::new("byte-list carrier at host entry"));
    }
    let token_data: Vec<DataId> = tokens
        .iter()
        .map(|token| state.string_data(token.as_bytes()))
        .collect::<Lowered<_>>()?;
    let set_tokens = state.runtime_id(&abi::SET_DISPLAY_TOKENS)?;

    // The incipit accepts an existing arena, so JIT hosts need not enter through process startup.
    let mut incipit_signature = state.module.make_signature();
    incipit_signature.params.push(AbiParam::new(state.pointer));
    incipit_signature.returns.push(AbiParam::new(types::I32));
    let incipit_id = state
        .module
        .declare_function(symbol, Linkage::Export, &incipit_signature)
        .map_err(cranelift_error)?;
    let mut context = state.module.make_context();
    context.func.signature = incipit_signature;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        let arena = builder.block_params(block)[0];
        let mut args = vec![arena];
        for (data, token) in token_data.iter().zip(tokens) {
            let global = state.module.declare_data_in_func(*data, builder.func);
            args.push(builder.ins().symbol_value(state.pointer, global));
            // The token ABI takes readable byte ranges, not text headers or trailing NUL bytes.
            let length = i64::try_from(token.len()).unwrap_or(0);
            args.push(builder.ins().iconst(types::I64, length));
        }
        // Install this entry's display vocabulary on the executing arena before any output.
        let set_ref = state.module.declare_func_in_func(set_tokens, builder.func);
        builder.ins().call(set_ref, &args);
        // Every path reaches `done` with its status, so a help request and an ordinary run share
        // the device finish and the return below.
        let done = builder.create_block();
        builder.append_block_param(done, types::I32);
        let run = builder.create_block();
        if let Some(help) = help {
            // A help request prints the program's usage and returns zero before the entry runs.
            let help_data = state.string_data(help.as_bytes())?;
            let global = state.module.declare_data_in_func(help_data, builder.func);
            let pointer = builder.ins().symbol_value(state.pointer, global);
            let length = builder
                .ins()
                .iconst(types::I64, i64::try_from(help.len()).unwrap_or(0));
            let cli_help = state.runtime_id(&abi::CLI_HELP)?;
            let help_ref = state.module.declare_func_in_func(cli_help, builder.func);
            let call = builder.ins().call(help_ref, &[arena, pointer, length]);
            let printed = builder.inst_results(call)[0];
            let zero = builder.ins().iconst(types::I32, 0);
            builder.ins().brif(printed, done, &[zero.into()], run, &[]);
        } else {
            builder.ins().jump(run, &[]);
        }
        builder.switch_to_block(run);
        emit_static_route_registrations(state, &mut builder, arena, static_routes)?;
        let mut status = builder.ins().iconst(types::I32, 0);
        if let Some(entry) = entry {
            let entry_wide_bits = mir_entry
                .and_then(|id| state.input.program.functions.iter().find(|f| f.id == id))
                .and_then(|f| rep_of(state.input.types, f.return_ty).ok())
                .and_then(super::wide_limbs::wide_rep_bits);
            let returns_status = state
                .module
                .declarations()
                .get_function_decl(entry)
                .signature
                .returns
                .first()
                .is_some_and(|param| param.value_type == types::I64);
            let entry_ref = state.module.declare_func_in_func(entry, builder.func);
            let call = if let Some(width_bits) = entry_wide_bits {
                let limb_count = handroll::wide_limbs::limb_count(width_bits);
                let total_bytes = u32::try_from(8 + limb_count * 8).unwrap_or(24);
                let slot =
                    builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                        cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                        total_bytes,
                        3,
                    ));
                let sret = builder.ins().stack_addr(state.pointer, slot, 0);
                builder.ins().call(entry_ref, &[arena, sret])
            } else {
                builder.ins().call(entry_ref, &[arena])
            };
            if returns_status {
                let code = builder.inst_results(call)[0];
                let zero = builder.ins().iconst(types::I64, 0);
                let upper = builder.ins().iconst(types::I64, 255);
                let negative = builder.ins().icmp(IntCC::SignedLessThan, code, zero);
                let too_large = builder.ins().icmp(IntCC::SignedGreaterThan, code, upper);
                let invalid = builder.ins().bor(negative, too_large);
                let trap_block = builder.create_block();
                builder.set_cold_block(trap_block);
                let valid_block = builder.create_block();
                builder
                    .ins()
                    .brif(invalid, trap_block, &[], valid_block, &[]);
                builder.switch_to_block(trap_block);
                let text = radix_runtime_contract::trap::text::MAIN_EXIT_OUT_OF_RANGE;
                let data = state.string_data(text.as_bytes())?;
                let global = state.module.declare_data_in_func(data, builder.func);
                let pointer = builder.ins().symbol_value(state.pointer, global);
                let length = builder
                    .ins()
                    .iconst(types::I64, i64::try_from(text.len()).unwrap_or(0));
                let trap = state.runtime_id(&abi::TRAP)?;
                let trap_ref = state.module.declare_func_in_func(trap, builder.func);
                builder.ins().call(trap_ref, &[arena, pointer, length]);
                builder.ins().trap(TrapCode::unwrap_user(1));
                builder.switch_to_block(valid_block);
                status = builder.ins().ireduce(types::I32, code);
            }
        }
        builder.ins().jump(done, &[status.into()]);
        builder.switch_to_block(done);
        let status = builder.block_params(done)[0];
        // A device-session route finishes before the status leaves: flush launched work,
        // surface an unhandled recoverable fault, and release the session. The bridge
        // symbol belongs to the embedder's table; a device-free program never declares it.
        if state.input.device.is_some() {
            let finish = state.runtime_id(&abi::device::DEVICE_FINISH)?;
            let finish_ref = state.module.declare_func_in_func(finish, builder.func);
            builder.ins().call(finish_ref, &[arena]);
        }
        builder.ins().return_(&[status]);
        builder.seal_all_blocks();
        builder.finalize(state.module.isa().frontend_config());
    }
    state
        .module
        .define_function(incipit_id, &mut context)
        .map_err(cranelift_error)?;
    Ok(incipit_id)
}

/// Define the exported `faber_clif_incipit(arena, out) -> i32` value shim of
/// [`EntryMode::InProcessValue`]: install the display tokens, call the entry and store its result
/// as an `i64` runtime cell tag then the `i64` payload bits at `out`.
///
/// The entry must return one value of a carrier that has a runtime cell tag; a unit entry or a
/// failable entry (whose status and error would also cross) declines. Object payloads stay in the
/// arena; the host reads them before releasing it.
fn define_value_shim(
    state: &mut ModuleState<'_>,
    entry: Option<FuncId>,
    token_data: &[DataId],
    set_tokens: FuncId,
    static_routes: &[(String, FuncId)],
) -> Lowered<FuncId> {
    let entry = entry.ok_or_else(|| Decline::new("value image without an entry"))?;
    let function = state
        .input
        .entry
        .and_then(|id| state.input.program.functions.iter().find(|f| f.id == id))
        .ok_or_else(|| Decline::new("value image without an entry"))?;
    if function.error_ty.is_some() || function.is_generator {
        return Err(crate::lower::decline_not_yet!(
            "value_entry_with_an_alternate_exit",
            "value entry with an alternate exit"
        ));
    }
    let rep = rep_of(state.input.types, function.return_ty)?;
    if rep.cl_type().is_none() {
        return Err(Decline::new(crate::NO_VALUE_SHAPE));
    }
    let tag = FunctionLower::cell_tag(state.input.types, rep, function.return_ty)?;
    let tokens = state.input.tokens.clone();

    let mut signature = state.module.make_signature();
    signature.params.push(AbiParam::new(state.pointer));
    signature.params.push(AbiParam::new(state.pointer));
    signature.returns.push(AbiParam::new(types::I32));
    let id = state
        .module
        .declare_function(abi::PROGRAM_INCIPIT, Linkage::Export, &signature)
        .map_err(cranelift_error)?;
    let mut context = state.module.make_context();
    context.func.signature = signature;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        let arena = builder.block_params(block)[0];
        let out = builder.block_params(block)[1];
        let mut args = vec![arena];
        for (data, token) in token_data.iter().zip(&tokens) {
            let global = state.module.declare_data_in_func(*data, builder.func);
            args.push(builder.ins().symbol_value(state.pointer, global));
            args.push(
                builder
                    .ins()
                    .iconst(types::I64, i64::try_from(token.len()).unwrap_or(0)),
            );
        }
        let set_ref = state.module.declare_func_in_func(set_tokens, builder.func);
        builder.ins().call(set_ref, &args);
        emit_static_route_registrations(state, &mut builder, arena, static_routes)?;
        let entry_ref = state.module.declare_func_in_func(entry, builder.func);
        let bits = if let Some(width_bits) = super::wide_limbs::wide_rep_bits(rep) {
            let limb_count = handroll::wide_limbs::limb_count(width_bits);
            let total_bytes = u32::try_from(8 + limb_count * 8).unwrap_or(24);
            let slot = builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                total_bytes,
                3,
            ));
            let sret = builder.ins().stack_addr(state.pointer, slot, 0);
            builder.ins().call(entry_ref, &[arena, sret]);
            let box_id = state.runtime_id(&abi::WIDE_LIMBS_BOX)?;
            let box_ref = state.module.declare_func_in_func(box_id, builder.func);
            let boxed = builder.ins().call(box_ref, &[arena, sret]);
            builder.inst_results(boxed)[0]
        } else {
            let call = builder.ins().call(entry_ref, &[arena]);
            let value = builder.inst_results(call)[0];
            match rep {
                Rep::Float => builder
                    .ins()
                    .bitcast(types::I64, MemFlagsData::new(), value),
                Rep::Bool => builder.ins().uextend(types::I64, value),
                _ => value,
            }
        };
        let tag = builder.ins().iconst(types::I64, tag);
        builder.ins().store(MemFlagsData::new(), tag, out, 0);
        builder.ins().store(MemFlagsData::new(), bits, out, 8);
        let status = builder.ins().iconst(types::I32, 0);
        builder.ins().return_(&[status]);
        builder.seal_all_blocks();
        builder.finalize(state.module.isa().frontend_config());
    }
    state
        .module
        .define_function(id, &mut context)
        .map_err(cranelift_error)?;
    Ok(id)
}
