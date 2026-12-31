//! Compile-time C-ABI trampoline generation for `answer` route handlers.
//!
//! Each eligible `answer` handler recorded in `StructMeta::handler_targets` gets
//! a local C-ABI trampoline `(arena: Ptr, raw_opener: Ptr, out_reply: Ptr) -> I32`
//! that unboxes the dynamic `value` opener via CLIF's own conversion lowering,
//! calls the compiled handler, boxes the normal reply via `DYN_BOX` (or writes
//! the error text handle on failure), and returns `0` on success or `1` on error.
//!
//! Entry shims register each trampoline via `SERMO_REGISTER_STATIC_ROUTE` so
//! `node.register(route)` and `listener.register(route)` can dispatch into
//! compiled `answer` bodies on demand without implicitly advertising routes onto
//! any network socket or mesh.

use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Value, condcodes::IntCC, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{FuncId, Linkage};
use radix_lexer::Span;
use radix_mir_core::{
    MirBlock, MirBlockId, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId,
    MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType,
};
use radix_types::{BitsWidth, Primitive, SemanticMutability, Type, TypeId, TypeTable};

use super::{
    FunctionLower, Lowered, ModuleState, Rep, StructMeta, abi, call, cranelift_error,
    direct_param_rep, drain_pending_lowering, lower_function, rep_of, resolve, wide_limbs,
};

#[cfg(test)]
#[path = "static_routes_test.rs"]
mod tests;

/// How the trampoline turns `raw_opener: *const Present` into the handler's argument.
enum ParamBridge {
    /// Zero parameters or erased `Unit` parameter.
    None,
    /// Handler already expects open data (`value` / `json` / `unknown`).
    PassThrough,
    /// Handler expects a non-optional typed argument `T`; call synthesized `unbox(value) -> T ⇥ string`.
    Unbox { func_id: FuncId },
    /// Handler expects `Option<U>`; null passes null, non-null unboxes `U` and wraps via `OPT_SOME`.
    UnboxOptional {
        inner_unbox: FuncId,
        inner_rep: Rep,
        inner_tag: i64,
    },
}

/// How the trampoline turns a handler's error payload into a runtime text handle (`*const u8`).
#[derive(Clone, Copy)]
enum ErrorBridge {
    Infallible,
    Text,
    Record,
    Unit,
}

fn is_open_data(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        resolve(types, ty),
        Type::Primitive(Primitive::Value | Primitive::Unknown | Primitive::Json)
    )
}

fn peel_immutable_ref(types: &TypeTable, ty: TypeId) -> TypeId {
    let mut cur = ty;
    while let Type::Ref(SemanticMutability::Immutable, inner) = resolve(types, cur) {
        cur = *inner;
    }
    cur
}

/// Conservative check for parameter types supported by CLIF's `value ↦ T` conversion lowering.
fn supports_valor_unbox(types: &TypeTable, structs: &StructMeta, ty: TypeId, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    let resolved = resolve(types, peel_immutable_ref(types, ty));
    match resolved {
        Type::Primitive(
            Primitive::Value
            | Primitive::Unknown
            | Primitive::Json
            | Primitive::Void
            | Primitive::Never
            | Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Bool
            | Primitive::String
            | Primitive::Ascii
            | Primitive::Bytes,
        ) => true,
        Type::SizedNumeric(Primitive::Int, width) => {
            width.integer_range().is_some() && !width.is_wide_int()
        }
        Type::SizedNumeric(Primitive::Float, width) => width.is_float(),
        Type::Struct(def) => structs.fields.get(def).is_some_and(|fields| {
            fields.values().all(|field_ty| {
                let fid = field_ty.semantic_id();
                if let Type::Option(inner) = resolve(types, fid) {
                    supports_valor_unbox(types, structs, *inner, depth + 1)
                } else {
                    supports_valor_unbox(types, structs, fid, depth + 1)
                }
            })
        }),
        Type::Array(elem) => {
            matches!(resolve(types, *elem), Type::Bits(BitsWidth::B8))
                || supports_valor_unbox(types, structs, *elem, depth + 1)
        }
        Type::Map(key, val) => {
            matches!(resolve(types, *key), Type::Primitive(Primitive::String))
                && supports_valor_unbox(types, structs, *val, depth + 1)
        }
        _ => false,
    }
}

/// Build a tiny synthetic MIR function `unbox(raw: value) -> target_ty ⇥ string`
/// that reuses CLIF's full `MirIntrinsic::Convert(Valor -> T)` lowering verbatim.
fn build_unbox_function(
    synth_id: MirFunctionId,
    valor_ty: MirType,
    target_ty: MirType,
    string_ty: MirType,
) -> MirFunction {
    let span = Span::default();
    let raw_local = MirLocalId(0);
    let out_temp = MirTempId(0);
    MirFunction {
        id: synth_id,
        source: None,
        name: None,
        params: vec![MirParam {
            local: raw_local,
            name: None,
            ty: valor_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: raw_local,
            name: None,
            ty: valor_ty,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: out_temp,
            ty: target_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Temp(out_temp),
                        projections: Vec::new(),
                    }),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: valor_ty,
                            target_ty,
                            params: Vec::new(),
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: Vec::new(),
                        }),
                        args: vec![MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(raw_local),
                            projections: Vec::new(),
                        })],
                        return_ty: target_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(out_temp))),
                span,
            },
            span,
        }],
        return_ty: target_ty,
        error_ty: Some(string_ty),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

fn lower_unbox_helper(
    state: &mut ModuleState<'_>,
    synth_index: u32,
    target_ty: MirType,
) -> Lowered<FuncId> {
    let valor_ty = MirType::semantic(state.input.types.primitive(Primitive::Value));
    let string_ty = MirType::semantic(state.input.types.primitive(Primitive::String));
    let synth_id = MirFunctionId(u32::MAX - synth_index);
    let mir_fn = build_unbox_function(synth_id, valor_ty, target_ty, string_ty);
    let sig = state.signature_for(&mir_fn)?;
    let name = format!("faber_clif_static_unbox_{synth_index}");
    let func_id = state
        .module
        .declare_function(&name, Linkage::Local, &sig)
        .map_err(cranelift_error)?;
    state.functions.insert(synth_id, func_id);
    lower_function(state, &mir_fn)?;
    Ok(func_id)
}

fn value_as_i64_bits(builder: &mut FunctionBuilder<'_>, val: Value, rep: Rep) -> Value {
    match rep {
        Rep::Float => builder.ins().bitcast(types::I64, MemFlagsData::new(), val),
        Rep::Bool => builder.ins().uextend(types::I64, val),
        _ => val,
    }
}

/// Compile C-ABI trampolines for every eligible `answer` handler in `handler_targets`.
///
/// Handlers that use unsupported shapes (generators, closures, multi-param, wide
/// carriers, pointer params, or uncapable bodies excluded by `emit.rs`) are skipped
/// cleanly rather than rejecting unrelated programs.
pub(super) fn compile_static_route_trampolines(
    state: &mut ModuleState<'_>,
) -> Lowered<Vec<(String, FuncId)>> {
    if state.input.structs.handler_targets.is_empty() {
        return Ok(Vec::new());
    }
    let mut routes: Vec<(String, MirFunctionId)> = state
        .input
        .structs
        .handler_targets
        .iter()
        .map(|(route, id)| (route.clone(), *id))
        .collect();
    routes.sort_by(|a, b| a.0.cmp(&b.0));

    let mut compiled = Vec::new();
    let mut synth_counter = 0u32;

    for (route, handler_id) in routes {
        if state
            .input
            .structs
            .excluded_static_routes
            .contains(&handler_id)
            || state.device_target(handler_id)
            || state.closure_environment(handler_id).is_some()
            || state.patterns.returns(handler_id)
        {
            continue;
        }
        let Some(handler) = state
            .input
            .program
            .indexed_function(&state.function_index, handler_id)
        else {
            continue;
        };
        if handler.params.len() > 1 {
            continue;
        }
        let is_generator = handler.is_generator;
        let types = state.input.types;
        let Ok(ret_rep) = rep_of(types, handler.return_ty) else {
            continue;
        };
        if wide_limbs::is_wide_rep(ret_rep) || ret_rep == Rep::ByteRef {
            continue;
        }
        let ret_tag = if is_generator {
            Some(abi::TAG_LIST)
        } else if matches!(ret_rep, Rep::Unit | Rep::Opt) {
            None
        } else {
            let Ok(tag) = FunctionLower::cell_tag(types, ret_rep, handler.return_ty) else {
                continue;
            };
            Some(tag)
        };
        let error_bridge = match handler.error_ty {
            None => ErrorBridge::Infallible,
            Some(err_ty) => match rep_of(types, err_ty) {
                Ok(Rep::Text) => ErrorBridge::Text,
                Ok(Rep::Record) => ErrorBridge::Record,
                Ok(Rep::Unit) => ErrorBridge::Unit,
                _ => continue,
            },
        };

        // Validate parameter eligibility before declaring any helper or handler symbol.
        let param_plan = if handler.params.is_empty() {
            Some(None)
        } else {
            if call::pointer_param(types, handler, 0) || state.patterns.param(handler_id, 0) {
                None
            } else {
                let param = &handler.params[0];
                let param_ty = state.param_type(handler_id, 0, param.ty);
                match direct_param_rep(types, param.mode, param_ty, state.opaque_maps_safe) {
                    Ok(Rep::Unit) => Some(None),
                    Ok(rep) if wide_limbs::is_wide_rep(rep) || rep == Rep::ByteRef => None,
                    Ok(Rep::Opt) if is_open_data(types, param_ty.semantic_id()) => {
                        Some(Some((param_ty, true, None)))
                    }
                    Ok(Rep::Opt) => {
                        if let Type::Option(inner) =
                            resolve(types, peel_immutable_ref(types, param_ty.semantic_id()))
                        {
                            let inner_ty = MirType::semantic(*inner);
                            let inner_rep = rep_of(types, inner_ty).ok();
                            let inner_tag = inner_rep
                                .and_then(|r| FunctionLower::cell_tag(types, r, inner_ty).ok());
                            if let (Some(inner_rep), Some(inner_tag)) = (inner_rep, inner_tag)
                                && !matches!(inner_rep, Rep::Unit | Rep::Opt | Rep::ByteRef)
                                && !wide_limbs::is_wide_rep(inner_rep)
                                && supports_valor_unbox(types, state.input.structs, *inner, 0)
                            {
                                Some(Some((inner_ty, false, Some((inner_rep, inner_tag)))))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    Ok(_) => {
                        let concrete_id = peel_immutable_ref(types, param_ty.semantic_id());
                        if supports_valor_unbox(types, state.input.structs, concrete_id, 0) {
                            Some(Some((MirType::semantic(concrete_id), false, None)))
                        } else {
                            None
                        }
                    }
                    Err(_) => None,
                }
            }
        };
        let Some(param_plan) = param_plan else {
            continue;
        };

        let param_bridge = match param_plan {
            None => ParamBridge::None,
            Some((_, true, _)) => ParamBridge::PassThrough,
            Some((target_ty, false, None)) => {
                let unbox_id = lower_unbox_helper(state, synth_counter, target_ty)?;
                synth_counter = synth_counter.saturating_add(1);
                ParamBridge::Unbox { func_id: unbox_id }
            }
            Some((inner_ty, false, Some((inner_rep, inner_tag)))) => {
                let unbox_id = lower_unbox_helper(state, synth_counter, inner_ty)?;
                synth_counter = synth_counter.saturating_add(1);
                ParamBridge::UnboxOptional {
                    inner_unbox: unbox_id,
                    inner_rep,
                    inner_tag,
                }
            }
        };

        let handler_func_id = state.function_id(handler_id)?;
        drain_pending_lowering(state)?;

        let trampoline_id = define_trampoline(
            state,
            compiled.len(),
            handler_func_id,
            is_generator,
            &param_bridge,
            ret_rep,
            ret_tag,
            error_bridge,
        )?;
        compiled.push((route, trampoline_id));
    }

    Ok(compiled)
}

fn define_trampoline(
    state: &mut ModuleState<'_>,
    index: usize,
    handler_func_id: FuncId,
    is_generator: bool,
    param_bridge: &ParamBridge,
    ret_rep: Rep,
    ret_tag: Option<i64>,
    error_bridge: ErrorBridge,
) -> Lowered<FuncId> {
    let mut sig = state.module.make_signature();
    sig.params.push(AbiParam::new(state.pointer)); // arena
    sig.params.push(AbiParam::new(state.pointer)); // raw_opener (*const Present)
    sig.params.push(AbiParam::new(state.pointer)); // out_reply (*mut i64)
    sig.returns.push(AbiParam::new(types::I32)); // 0 = ok, 1 = err, 2 = stream ok

    let symbol = format!("faber_clif_static_route_{index}");
    let trampoline_id = state
        .module
        .declare_function(&symbol, Linkage::Local, &sig)
        .map_err(cranelift_error)?;
    state.runtime_addresses.insert(trampoline_id);

    let mut context = state.module.make_context();
    context.func.signature = sig;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let arena = builder.block_params(entry)[0];
        let raw_opener = builder.block_params(entry)[1];
        let out_reply = builder.block_params(entry)[2];

        let mut call_args = vec![arena];
        let collector = if is_generator {
            let list_new = state.runtime_id(&abi::LIST_NEW)?;
            let list_ref = state.module.declare_func_in_func(list_new, builder.func);
            let list_call = builder.ins().call(list_ref, &[arena]);
            let list_handle = builder.inst_results(list_call)[0];
            call_args.push(list_handle);
            Some(list_handle)
        } else {
            None
        };
        match *param_bridge {
            ParamBridge::None => {}
            ParamBridge::PassThrough => call_args.push(raw_opener),
            ParamBridge::Unbox { func_id } => {
                let unbox_ref = state.module.declare_func_in_func(func_id, builder.func);
                let unbox_call = builder.ins().call(unbox_ref, &[arena, raw_opener]);
                let results = builder.inst_results(unbox_call);
                let status = results[0];
                let unboxed = results[1];

                let err_block = builder.create_block();
                let ok_block = builder.create_block();
                builder.ins().brif(status, err_block, &[], ok_block, &[]);

                builder.switch_to_block(err_block);
                emit_static_error_return(state, &mut builder, out_reply, b"invalid_argument")?;

                builder.switch_to_block(ok_block);
                call_args.push(unboxed);
            }
            ParamBridge::UnboxOptional {
                inner_unbox,
                inner_rep,
                inner_tag,
            } => {
                let null_zero = builder.ins().iconst(state.pointer, 0);
                let is_null = builder.ins().icmp(IntCC::Equal, raw_opener, null_zero);
                let some_block = builder.create_block();
                let join_block = builder.create_block();
                builder.append_block_param(join_block, state.pointer);
                builder
                    .ins()
                    .brif(is_null, join_block, &[null_zero.into()], some_block, &[]);

                builder.switch_to_block(some_block);
                let unbox_ref = state.module.declare_func_in_func(inner_unbox, builder.func);
                let unbox_call = builder.ins().call(unbox_ref, &[arena, raw_opener]);
                let results = builder.inst_results(unbox_call);
                let status = results[0];
                let unboxed = results[1];

                let err_block = builder.create_block();
                let box_block = builder.create_block();
                builder.ins().brif(status, err_block, &[], box_block, &[]);

                builder.switch_to_block(err_block);
                emit_static_error_return(state, &mut builder, out_reply, b"invalid_argument")?;

                builder.switch_to_block(box_block);
                let bits = value_as_i64_bits(&mut builder, unboxed, inner_rep);
                let tag = builder.ins().iconst(types::I32, inner_tag);
                let opt_some = state.runtime_id(&abi::OPT_SOME)?;
                let opt_ref = state.module.declare_func_in_func(opt_some, builder.func);
                let opt_call = builder.ins().call(opt_ref, &[arena, tag, bits]);
                let opt_ptr = builder.inst_results(opt_call)[0];
                builder.ins().jump(join_block, &[opt_ptr.into()]);

                builder.switch_to_block(join_block);
                call_args.push(builder.block_params(join_block)[0]);
            }
        }

        let handler_ref = state
            .module
            .declare_func_in_func(handler_func_id, builder.func);
        let call = builder.ins().call(handler_ref, &call_args);
        let results: Vec<Value> = builder.inst_results(call).to_vec();

        let ok_val = match error_bridge {
            ErrorBridge::Infallible => {
                if is_generator {
                    collector
                } else {
                    results.first().copied()
                }
            }
            ErrorBridge::Text | ErrorBridge::Record | ErrorBridge::Unit => {
                let status = results[0];
                let (ok_val, err_bits) = if is_generator {
                    (collector, results[1])
                } else if ret_rep == Rep::Unit {
                    (None, results[1])
                } else {
                    (Some(results[1]), results[2])
                };
                let err_block = builder.create_block();
                let ok_block = builder.create_block();
                builder.ins().brif(status, err_block, &[], ok_block, &[]);

                builder.switch_to_block(err_block);
                match error_bridge {
                    ErrorBridge::Text => {
                        builder
                            .ins()
                            .store(MemFlagsData::new(), err_bits, out_reply, 0);
                        let one = builder.ins().iconst(types::I32, 1);
                        builder.ins().return_(&[one]);
                    }
                    ErrorBridge::Record => {
                        let fmt_id = state.runtime_id(&abi::TEXT_FROM_RECORD)?;
                        let fmt_ref = state.module.declare_func_in_func(fmt_id, builder.func);
                        let zero_dyn = builder.ins().iconst(types::I32, 0);
                        let fmt_call = builder.ins().call(fmt_ref, &[arena, err_bits, zero_dyn]);
                        let err_text = builder.inst_results(fmt_call)[0];
                        builder
                            .ins()
                            .store(MemFlagsData::new(), err_text, out_reply, 0);
                        let one = builder.ins().iconst(types::I32, 1);
                        builder.ins().return_(&[one]);
                    }
                    ErrorBridge::Unit => {
                        emit_static_error_return(state, &mut builder, out_reply, b"handler_error")?;
                    }
                    ErrorBridge::Infallible => {}
                }

                builder.switch_to_block(ok_block);
                ok_val
            }
        };

        let boxed = if is_generator {
            let list_handle = ok_val.unwrap_or_else(|| builder.ins().iconst(types::I64, 0));
            let tag = builder.ins().iconst(types::I32, abi::TAG_LIST);
            let dyn_box = state.runtime_id(&abi::DYN_BOX)?;
            let box_ref = state.module.declare_func_in_func(dyn_box, builder.func);
            let box_call = builder.ins().call(box_ref, &[arena, tag, list_handle]);
            builder.inst_results(box_call)[0]
        } else {
            match (ret_rep, ok_val, ret_tag) {
                (Rep::Unit, _, _) | (_, None, _) => builder.ins().iconst(types::I64, 0),
                (Rep::Opt, Some(val), _) => val,
                (_, Some(val), Some(tag_val)) => {
                    let bits = value_as_i64_bits(&mut builder, val, ret_rep);
                    let tag = builder.ins().iconst(types::I32, tag_val);
                    let dyn_box = state.runtime_id(&abi::DYN_BOX)?;
                    let box_ref = state.module.declare_func_in_func(dyn_box, builder.func);
                    let box_call = builder.ins().call(box_ref, &[arena, tag, bits]);
                    builder.inst_results(box_call)[0]
                }
                (_, Some(_), None) => builder.ins().iconst(types::I64, 0),
            }
        };
        builder
            .ins()
            .store(MemFlagsData::new(), boxed, out_reply, 0);
        let ok_status = builder
            .ins()
            .iconst(types::I32, if is_generator { 2 } else { 0 });
        builder.ins().return_(&[ok_status]);

        builder.seal_all_blocks();
        builder.finalize(state.module.isa().frontend_config());
    }
    state
        .module
        .define_function(trampoline_id, &mut context)
        .map_err(cranelift_error)?;
    Ok(trampoline_id)
}

fn emit_static_error_return(
    state: &mut ModuleState<'_>,
    builder: &mut FunctionBuilder<'_>,
    out_reply: Value,
    message: &[u8],
) -> Lowered<()> {
    let text_id = state.text_data(message)?;
    let global = state.module.declare_data_in_func(text_id, builder.func);
    let ptr = builder.ins().symbol_value(state.pointer, global);
    builder.ins().store(MemFlagsData::new(), ptr, out_reply, 0);
    let one = builder.ins().iconst(types::I32, 1);
    builder.ins().return_(&[one]);
    Ok(())
}
