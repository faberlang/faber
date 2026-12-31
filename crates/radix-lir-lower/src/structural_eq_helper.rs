//! Auxiliary lowered-function queues (`AuxFuncs`) and cached recursive equality
//! helper generation for boxed nominal structs/enums.

use crate::layout::{HandleKind, ImportTable, PhysicalLayout, ValueRepr};
use crate::{BlockCursor, DataTable, FnLowerer, FnSigInfo, LowerConfig, LowerError, ScalarInfo};
use radix_hir::DefId;
use radix_lir::{Block, BlockHint, CallConv, FuncId, Function, Sig, Term, Ty, ValId};
use radix_mir_core::{
    MirClosureEnvironment, MirClosureEnvironmentId, MirFunctionId, MirValidationContext,
};
use radix_types::{TypeId, TypeTable};
use std::collections::{HashMap, HashSet};

/// Cache key for a generated recursive equality helper over boxed nominal structs/enums.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BoxedEqHelperKey {
    pub(crate) def: DefId,
    pub(crate) lhs_kind: HandleKind,
    pub(crate) rhs_kind: HandleKind,
    pub(crate) lhs_ty: Option<TypeId>,
    pub(crate) rhs_ty: Option<TypeId>,
}

/// Queued recursive equality helper function to be lowered after program functions.
#[derive(Debug, Clone)]
pub(crate) struct PendingBoxedEqHelper {
    pub(crate) id: FuncId,
    pub(crate) key: BoxedEqHelperKey,
}

/// Cache key for a generated recursive display helper over boxed nominal structs/enums.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BoxedDisplayHelperKey {
    pub(crate) kind: HandleKind,
    pub(crate) opt_ty: Option<TypeId>,
    pub(crate) in_collection: bool,
    pub(crate) dynamic: bool,
}

/// Queued recursive display helper function to be lowered after program functions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PendingBoxedDisplayHelper {
    pub(crate) id: FuncId,
    pub(crate) key: BoxedDisplayHelperKey,
}

/// Queued panic-formatting helper function for a physical `Enum` or `Union`.
#[derive(Debug, Clone)]
pub(crate) struct PendingPanicFormatHelper {
    pub(crate) id: FuncId,
    pub(crate) layout: PhysicalLayout,
}

/// Shared function-generation state for value shims, producer trampolines,
/// recursive structural-equality helpers, recursive boxed display helpers,
/// and physical enum/union panic-formatting helpers.
pub(crate) struct AuxFuncs {
    pub(crate) shim_map: HashMap<MirFunctionId, FuncId>,
    pub(crate) pending_shims: Vec<MirFunctionId>,
    pub(crate) producer_map: HashMap<MirFunctionId, FuncId>,
    pub(crate) pending_producers: Vec<MirFunctionId>,
    pub(crate) eq_helper_map: HashMap<BoxedEqHelperKey, FuncId>,
    pub(crate) pending_eq_helpers: Vec<PendingBoxedEqHelper>,
    pub(crate) display_helper_map: HashMap<BoxedDisplayHelperKey, FuncId>,
    pub(crate) pending_display_helpers: Vec<PendingBoxedDisplayHelper>,
    pub(crate) panic_helper_map: HashMap<PhysicalLayout, FuncId>,
    pub(crate) pending_panic_helpers: Vec<PendingPanicFormatHelper>,
    pub(crate) deep_copy_map: HashMap<crate::deep_copy::DeepCopyKey, FuncId>,
    pub(crate) pending_deep_copies: Vec<crate::deep_copy::DeepCopyEntry>,
    pub(crate) next_func_id: u32,
}

impl AuxFuncs {
    pub(crate) fn new(next_func_id: u32) -> Self {
        Self {
            shim_map: HashMap::new(),
            pending_shims: Vec::new(),
            producer_map: HashMap::new(),
            pending_producers: Vec::new(),
            eq_helper_map: HashMap::new(),
            pending_eq_helpers: Vec::new(),
            display_helper_map: HashMap::new(),
            pending_display_helpers: Vec::new(),
            panic_helper_map: HashMap::new(),
            pending_panic_helpers: Vec::new(),
            deep_copy_map: HashMap::new(),
            pending_deep_copies: Vec::new(),
            next_func_id,
        }
    }
}

/// Drain all queued structural-equality helpers, value shims, and producer trampolines
/// into `functions`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_aux_functions(
    aux: &mut AuxFuncs,
    functions: &mut Vec<Function>,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    fn_names: &HashMap<MirFunctionId, String>,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    closure_envs: &HashMap<MirClosureEnvironmentId, &MirClosureEnvironment>,
    channel_handles: &HashSet<TypeId>,
    handler_targets: &HashMap<String, MirFunctionId>,
    handler_routes: &HashSet<String>,
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    interner: Option<&radix_lexer::Interner>,
    data: &mut DataTable,
    imports: &mut ImportTable,
    config: LowerConfig,
) -> Result<(), LowerError> {
    while let Some(helper) = aux.pending_eq_helpers.pop() {
        functions.push(build_boxed_eq_helper(
            helper,
            aux,
            fn_map,
            def_index,
            closure_envs,
            channel_handles,
            handler_targets,
            handler_routes,
            mir_ctx,
            types,
            interner,
            data,
            imports,
            config,
        )?);
    }
    // Drain panic helpers before display helpers so a panic formatter referencing a
    // boxed nominal payload field can queue its display helper cleanly.
    while let Some(helper) = aux.pending_panic_helpers.pop() {
        functions.push(build_panic_format_helper(
            helper,
            aux,
            fn_map,
            def_index,
            closure_envs,
            channel_handles,
            handler_targets,
            handler_routes,
            mir_ctx,
            types,
            interner,
            data,
            imports,
            config,
        )?);
    }
    while let Some(helper) = aux.pending_display_helpers.pop() {
        functions.push(build_boxed_display_helper(
            helper,
            aux,
            fn_map,
            def_index,
            closure_envs,
            channel_handles,
            handler_targets,
            handler_routes,
            mir_ctx,
            types,
            interner,
            data,
            imports,
            config,
        )?);
    }
    while let Some(entry) = aux.pending_deep_copies.pop() {
        functions.push(crate::deep_copy::build_deep_copy_helper(
            entry,
            aux,
            mir_ctx,
            types,
            fn_map,
            def_index,
            closure_envs,
            channel_handles,
            handler_targets,
            handler_routes,
            data,
            imports,
            config,
        )?);
    }
    for mir_fn_id in std::mem::take(&mut aux.pending_shims) {
        let shim_lir_id = aux.shim_map[&mir_fn_id];
        let target_sig = &fn_map[&mir_fn_id];
        let target_name = fn_names.get(&mir_fn_id).map(String::as_str).unwrap_or("fn");
        functions.push(crate::closures::build_value_shim(
            shim_lir_id,
            target_sig,
            target_name,
            config,
        ));
    }
    for gen_id in std::mem::take(&mut aux.pending_producers) {
        let trampoline_id = aux.producer_map[&gen_id];
        functions.push(crate::lifecycle::build_producer_trampoline(
            trampoline_id,
            gen_id,
            fn_map,
            imports,
        )?);
    }
    Ok(())
}

/// Build a cached recursive equality helper function `(arena?, lhs_ptr, rhs_ptr) -> i8`
/// for a boxed nominal struct or enum using its preserved `TypeId` (including `Type::Applied`).
#[allow(clippy::too_many_arguments)]
fn build_boxed_eq_helper(
    helper: PendingBoxedEqHelper,
    aux: &mut AuxFuncs,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    closure_envs: &HashMap<MirClosureEnvironmentId, &MirClosureEnvironment>,
    channel_handles: &HashSet<TypeId>,
    handler_targets: &HashMap<String, MirFunctionId>,
    handler_routes: &HashSet<String>,
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    interner: Option<&radix_lexer::Interner>,
    data: &mut DataTable,
    imports: &mut ImportTable,
    config: LowerConfig,
) -> Result<Function, LowerError> {
    let name = format!("__faber_struct_eq_{}", helper.id.0);
    let mut params = Vec::with_capacity(3);
    let mut param_vals = Vec::with_capacity(3);
    let mut next_val = 0u32;
    let arena_val = if config.thread_arena {
        let v = ValId(next_val);
        next_val += 1;
        params.push(Ty::Ptr);
        param_vals.push((v, Ty::Ptr));
        Some(v)
    } else {
        None
    };
    let lp = ValId(next_val);
    next_val += 1;
    params.push(Ty::Ptr);
    param_vals.push((lp, Ty::Ptr));
    let rp = ValId(next_val);
    next_val += 1;
    params.push(Ty::Ptr);
    param_vals.push((rp, Ty::Ptr));

    let mut lowerer = FnLowerer {
        name: name.clone(),
        mir_ctx,
        types,
        fn_map,
        def_index,
        closure_envs,
        aux,
        lifecycle: crate::lifecycle::LifecycleState::default(),
        lifecycle_has_error: false,
        lifecycle_err_reg_ty: None,
        ret_repr: ValueRepr::Scalar(ScalarInfo {
            ty: Ty::I8,
            policy: crate::ScalarPolicy::Bool,
            bit_width: 1,
        }),
        err_repr: None,
        err_ty: None,
        err_out: false,
        is_generator: false,
        thread_arena: config.thread_arena,
        inline_host_rt: config.inline_host_rt,
        channel_handles,
        handler_targets,
        handler_routes,
        channel_handlers: HashMap::new(),
        cur_channel_site: None,
        interner,
        data,
        imports,
        arena_val,
        ret_out_ptr: None,
        err_ptr: None,
        mut_ref_out_slots: vec![],
        next_val,
        next_block: 1,
        slots: vec![],
        local_storage: HashMap::new(),
        temp_storage: HashMap::new(),
        local_tys: HashMap::new(),
        temp_tys: HashMap::new(),
        wrapping_temps: HashMap::new(),
        proven_int_ranges: None,
        record_field_orders: HashMap::new(),
        block_val_tys: HashMap::new(),
        block_map: HashMap::new(),
        val_reprs: HashMap::new(),
        extra_blocks: vec![],
        known_variants: HashMap::new(),
    };

    let (_, l_layout) = lowerer.unbox_nominal_layout(helper.key.lhs_kind, helper.key.lhs_ty)?;
    let (_, r_layout) = lowerer.unbox_nominal_layout(helper.key.rhs_kind, helper.key.rhs_ty)?;
    let mut cursor = BlockCursor {
        cur_bb_id: radix_lir::BlockId(0),
        cur_bb_params: param_vals,
        insts: vec![],
        block_vals: HashMap::new(),
    };
    let mut completed = Vec::new();
    let mut visiting = HashSet::new();
    visiting.insert(helper.key.def);
    let eq = lowerer.emit_physical_eq(
        lp,
        &l_layout,
        helper.key.lhs_ty,
        rp,
        &r_layout,
        helper.key.rhs_ty,
        &mut visiting,
        0,
        &mut cursor,
        &mut completed,
    )?;
    completed.push(Block {
        id: cursor.cur_bb_id,
        hint: BlockHint::Normal,
        params: cursor.cur_bb_params,
        insts: cursor.insts,
        term: Term::Return { vals: vec![eq] },
    });
    completed.extend(lowerer.extra_blocks);

    Ok(Function {
        id: helper.id,
        name,
        sig: Sig {
            cc: CallConv::FaberFast,
            params,
            rets: vec![Ty::I8],
        },
        section: None,
        slots: lowerer.slots,
        blocks: completed,
    })
}

/// Build a cached recursive display helper `(arena?, ptr) -> ptr` for a boxed nominal
/// struct or enum so self-referential and mutually recursive types terminate lowering cleanly.
#[allow(clippy::too_many_arguments)]
fn build_boxed_display_helper(
    helper: PendingBoxedDisplayHelper,
    aux: &mut AuxFuncs,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    closure_envs: &HashMap<MirClosureEnvironmentId, &MirClosureEnvironment>,
    channel_handles: &HashSet<TypeId>,
    handler_targets: &HashMap<String, MirFunctionId>,
    handler_routes: &HashSet<String>,
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    interner: Option<&radix_lexer::Interner>,
    data: &mut DataTable,
    imports: &mut ImportTable,
    config: LowerConfig,
) -> Result<Function, LowerError> {
    let name = format!("__faber_boxed_display_{}", helper.id.0);
    let mut params = Vec::with_capacity(2);
    let mut param_vals = Vec::with_capacity(2);
    let mut next_val = 0u32;
    let arena_val = if config.thread_arena {
        let v = ValId(next_val);
        next_val += 1;
        params.push(Ty::Ptr);
        param_vals.push((v, Ty::Ptr));
        Some(v)
    } else {
        None
    };
    let ptr = ValId(next_val);
    next_val += 1;
    params.push(Ty::Ptr);
    param_vals.push((ptr, Ty::Ptr));

    let mut lowerer = FnLowerer {
        name: name.clone(),
        mir_ctx,
        types,
        fn_map,
        def_index,
        closure_envs,
        aux,
        lifecycle: crate::lifecycle::LifecycleState::default(),
        lifecycle_has_error: false,
        lifecycle_err_reg_ty: None,
        ret_repr: ValueRepr::Handle(HandleKind::Text),
        err_repr: None,
        err_ty: None,
        err_out: false,
        is_generator: false,
        thread_arena: config.thread_arena,
        inline_host_rt: config.inline_host_rt,
        channel_handles,
        handler_targets,
        handler_routes,
        channel_handlers: HashMap::new(),
        cur_channel_site: None,
        interner,
        data,
        imports,
        arena_val,
        ret_out_ptr: None,
        err_ptr: None,
        mut_ref_out_slots: vec![],
        next_val,
        next_block: 1,
        slots: vec![],
        local_storage: HashMap::new(),
        temp_storage: HashMap::new(),
        local_tys: HashMap::new(),
        temp_tys: HashMap::new(),
        wrapping_temps: HashMap::new(),
        proven_int_ranges: None,
        record_field_orders: HashMap::new(),
        block_val_tys: HashMap::new(),
        block_map: HashMap::new(),
        val_reprs: HashMap::new(),
        extra_blocks: vec![],
        known_variants: HashMap::new(),
    };

    let layout = crate::deep_copy::unbox_nominal_for_ty(
        lowerer.mir_ctx,
        helper.key.kind,
        helper.key.opt_ty,
        &lowerer.name,
        lowerer.channel_handles,
    )?;
    let ctx = crate::runtime::DisplayCtx {
        in_collection: helper.key.in_collection,
        dynamic: helper.key.dynamic,
    };
    let mut cursor = BlockCursor {
        cur_bb_id: radix_lir::BlockId(0),
        cur_bb_params: param_vals,
        insts: vec![],
        block_vals: HashMap::new(),
    };
    let mut completed = Vec::new();
    let txt = lowerer.render_physical_to_text(
        ptr,
        &layout,
        helper.key.opt_ty,
        ctx,
        &mut cursor,
        &mut completed,
    )?;
    completed.push(Block {
        id: cursor.cur_bb_id,
        hint: BlockHint::Normal,
        params: cursor.cur_bb_params,
        insts: cursor.insts,
        term: Term::Return { vals: vec![txt] },
    });
    completed.extend(lowerer.extra_blocks);

    Ok(Function {
        id: helper.id,
        name,
        sig: Sig {
            cc: CallConv::FaberFast,
            params,
            rets: vec![Ty::Ptr],
        },
        section: None,
        slots: lowerer.slots,
        blocks: completed,
    })
}

/// Build a cached panic-formatting helper `(arena?, ptr) -> ptr` for a physical `Enum`
/// or `Union` so uncaught fallible/panic sites emit one `Op::Call` instead of inlining
/// every variant formatting arm.
#[allow(clippy::too_many_arguments)]
fn build_panic_format_helper(
    helper: PendingPanicFormatHelper,
    aux: &mut AuxFuncs,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    closure_envs: &HashMap<MirClosureEnvironmentId, &MirClosureEnvironment>,
    channel_handles: &HashSet<TypeId>,
    handler_targets: &HashMap<String, MirFunctionId>,
    handler_routes: &HashSet<String>,
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    interner: Option<&radix_lexer::Interner>,
    data: &mut DataTable,
    imports: &mut ImportTable,
    config: LowerConfig,
) -> Result<Function, LowerError> {
    let name = format!("__faber_panic_format_{}", helper.id.0);
    let mut params = Vec::with_capacity(2);
    let mut param_vals = Vec::with_capacity(2);
    let mut next_val = 0u32;
    let arena_val = if config.thread_arena {
        let v = ValId(next_val);
        next_val += 1;
        params.push(Ty::Ptr);
        param_vals.push((v, Ty::Ptr));
        Some(v)
    } else {
        None
    };
    let ptr = ValId(next_val);
    next_val += 1;
    params.push(Ty::Ptr);
    param_vals.push((ptr, Ty::Ptr));

    let mut lowerer = FnLowerer {
        name: name.clone(),
        mir_ctx,
        types,
        fn_map,
        def_index,
        closure_envs,
        aux,
        lifecycle: crate::lifecycle::LifecycleState::default(),
        lifecycle_has_error: false,
        lifecycle_err_reg_ty: None,
        ret_repr: ValueRepr::Handle(HandleKind::Text),
        err_repr: None,
        err_ty: None,
        err_out: false,
        is_generator: false,
        thread_arena: config.thread_arena,
        inline_host_rt: config.inline_host_rt,
        channel_handles,
        handler_targets,
        handler_routes,
        channel_handlers: HashMap::new(),
        cur_channel_site: None,
        interner,
        data,
        imports,
        arena_val,
        ret_out_ptr: None,
        err_ptr: None,
        mut_ref_out_slots: vec![],
        next_val,
        next_block: 1,
        slots: vec![],
        local_storage: HashMap::new(),
        temp_storage: HashMap::new(),
        local_tys: HashMap::new(),
        temp_tys: HashMap::new(),
        wrapping_temps: HashMap::new(),
        proven_int_ranges: None,
        record_field_orders: HashMap::new(),
        block_val_tys: HashMap::new(),
        block_map: HashMap::new(),
        val_reprs: HashMap::new(),
        extra_blocks: vec![],
        known_variants: HashMap::new(),
    };

    let mut cursor = BlockCursor {
        cur_bb_id: radix_lir::BlockId(0),
        cur_bb_params: param_vals,
        insts: vec![],
        block_vals: HashMap::new(),
    };
    let mut completed = Vec::new();
    let txt = lowerer.render_physical_panic_text_body(
        ptr,
        &helper.layout,
        &mut cursor,
        &mut completed,
    )?;
    completed.push(Block {
        id: cursor.cur_bb_id,
        hint: BlockHint::Normal,
        params: cursor.cur_bb_params,
        insts: cursor.insts,
        term: Term::Return { vals: vec![txt] },
    });
    completed.extend(lowerer.extra_blocks);

    Ok(Function {
        id: helper.id,
        name,
        sig: Sig {
            cc: CallConv::FaberFast,
            params,
            rets: vec![Ty::Ptr],
        },
        section: None,
        slots: lowerer.slots,
        blocks: completed,
    })
}

/// Stable hashable key for a `MirPlaceBase` (`Local` vs `Temp`).
pub(crate) fn record_base_key(base: &radix_mir_core::MirPlaceBase) -> (u8, u32) {
    match base {
        radix_mir_core::MirPlaceBase::Local(id) => (0, id.0),
        radix_mir_core::MirPlaceBase::Temp(id) => (1, id.0),
    }
}

/// Infer unambiguous written field order for anonymous `Record` places without altering layout.
pub(crate) fn collect_record_field_orders(
    func: &radix_mir_core::MirFunction,
) -> HashMap<(u8, u32), Vec<radix_lexer::Symbol>> {
    use radix_lexer::Symbol;
    use radix_mir_core::{
        MirAggregateFields, MirAggregateKind, MirOperand, MirStatementKind, MirValueId,
        MirValueKind,
    };
    use std::collections::HashSet;

    let mut orders: HashMap<(u8, u32), Vec<Symbol>> = HashMap::new();
    let mut ambig: HashSet<(u8, u32)> = func.params.iter().map(|p| (0, p.local.0)).collect();
    let mut edges: Vec<((u8, u32), (u8, u32))> = Vec::new();
    let record = |orders: &mut HashMap<(u8, u32), Vec<Symbol>>,
                  ambig: &mut HashSet<(u8, u32)>,
                  base: (u8, u32),
                  ord: Vec<Symbol>|
     -> bool {
        if ambig.contains(&base) {
            return false;
        }
        match orders.get(&base) {
            None => {
                orders.insert(base, ord);
                true
            }
            Some(prev) if *prev == ord => false,
            Some(_) => {
                orders.remove(&base);
                ambig.insert(base);
                true
            }
        }
    };
    for block in &func.blocks {
        let mut vals: HashMap<MirValueId, (u8, u32)> = HashMap::new();
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Construct {
                    destination: d,
                    aggregate,
                } if d.projections.is_empty() => {
                    let key = record_base_key(&d.base);
                    if matches!(aggregate.kind, MirAggregateKind::Record)
                        && let MirAggregateFields::Named(named) = &aggregate.fields
                    {
                        record(
                            &mut orders,
                            &mut ambig,
                            key,
                            named.iter().map(|f| f.name).collect(),
                        );
                    } else {
                        orders.remove(&key);
                        ambig.insert(key);
                    }
                }
                MirStatementKind::Assign { place, value } => {
                    let origin = match &value.kind {
                        MirValueKind::Operand(MirOperand::Place(s)) if s.projections.is_empty() => {
                            Some(record_base_key(&s.base))
                        }
                        MirValueKind::Operand(MirOperand::Temp(t)) => Some((1, t.0)),
                        MirValueKind::Operand(MirOperand::Value(v)) => vals.get(v).copied(),
                        _ => None,
                    };
                    if let Some(o) = origin {
                        vals.insert(value.id, o);
                    }
                    if place.projections.is_empty() {
                        let dst = record_base_key(&place.base);
                        if let Some(o) = origin {
                            edges.push((o, dst));
                        } else {
                            orders.remove(&dst);
                            ambig.insert(dst);
                        }
                    }
                }
                MirStatementKind::Call {
                    destination: Some(d),
                    ..
                }
                | MirStatementKind::RuntimeCall {
                    destination: Some(d),
                    ..
                } if d.projections.is_empty() => {
                    let key = record_base_key(&d.base);
                    orders.remove(&key);
                    ambig.insert(key);
                }
                _ => {}
            }
        }
        if let radix_mir_core::MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
        {
            for p in destination.iter().chain(std::iter::once(error_place)) {
                if p.projections.is_empty() {
                    let key = record_base_key(&p.base);
                    orders.remove(&key);
                    ambig.insert(key);
                }
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &(src, dst) in &edges {
            if ambig.contains(&src) {
                if ambig.insert(dst) {
                    orders.remove(&dst);
                    changed = true;
                }
            } else if let Some(ord) = orders.get(&src).cloned() {
                changed |= record(&mut orders, &mut ambig, dst, ord);
            }
        }
    }
    changed = true;
    while changed {
        changed = false;
        for &(src, dst) in &edges {
            if !orders.contains_key(&src) && ambig.insert(dst) {
                orders.remove(&dst);
                changed = true;
            }
        }
    }
    orders
}

#[cfg(test)]
#[path = "panic_format_test.rs"]
mod panic_format_test;
