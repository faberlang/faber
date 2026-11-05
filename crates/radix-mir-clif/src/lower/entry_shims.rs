//! Host entry wrappers shared by object and JIT emission.
//!
//! `lower_module` supplies an optional declared entry and four display tokens in the order true,
//! false, none, tuple. This module defines exported `faber_clif_incipit(arena) -> i32`, requesting
//! token installation before calling the MIR entry. It additionally exports C `main(argc, argv)`
//! for process-mode objects; in-process images leave launch and arena ownership to their host.
//!
//! The entry must need only the hidden arena argument: user parameters are refused in
//! `lower_module`, while generator/closure hidden parameters remain a caller precondition here.
//! No entry is valid and returns status zero; an entry with an initial `i64` return supplies its
//! low 32 bits as status, otherwise status is zero. This is an ABI convention, not signature
//! validation or alternate-exit handling. The incipit always attempts token installation; the
//! runtime's one-time token storage keeps the first installed vocabulary across repeated calls.
//!
//! Emission interns token bytes and mutates module declarations/definitions, returning `Decline`
//! on runtime-import or Cranelift failures without rollback. It does not run the entry, print
//! diagnostics, write files, or launch a process. `runtime/clif/src/lib.rs` owns argument capture,
//! root-arena lifetime, and flushing; `jit.rs` owns the finished object bytes or in-memory image.

use super::{
    AbiParam, DataId, EntryMode, FuncId, FunctionBuilder, FunctionBuilderContext, InstBuilder,
    Linkage, Lowered, ModuleState, abi, cranelift_error, types,
};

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
) -> Lowered<FuncId> {
    let tokens = state.input.tokens.clone();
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
        .declare_function(abi::PROGRAM_INCIPIT, Linkage::Export, &incipit_signature)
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
        for (data, token) in token_data.iter().zip(&tokens) {
            let global = state.module.declare_data_in_func(*data, builder.func);
            args.push(builder.ins().symbol_value(state.pointer, global));
            // The token ABI takes readable byte ranges, not text headers or trailing NUL bytes.
            let length = i64::try_from(token.len()).unwrap_or(0);
            args.push(builder.ins().iconst(types::I64, length));
        }
        // Request the vocabulary before any entry output; the runtime owns its one-time policy.
        let set_ref = state.module.declare_func_in_func(set_tokens, builder.func);
        builder.ins().call(set_ref, &args);
        let mut status = builder.ins().iconst(types::I32, 0);
        if let Some(entry) = entry {
            let returns_status = state
                .module
                .declarations()
                .get_function_decl(entry)
                .signature
                .returns
                .first()
                .is_some_and(|param| param.value_type == types::I64);
            let entry_ref = state.module.declare_func_in_func(entry, builder.func);
            let call = builder.ins().call(entry_ref, &[arena]);
            if returns_status {
                // MIR carries the status as `numerus`, but the incipit's host ABI returns i32;
                // truncation deliberately retains the low 32 bits instead of range-checking.
                let code = builder.inst_results(call)[0];
                status = builder.ins().ireduce(types::I32, code);
            }
        }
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
