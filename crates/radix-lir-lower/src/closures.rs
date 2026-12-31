//! Closures, shared mutable cells, indirect calls, value-adapter thunks,
//! and cross-module / monomorphized `MirCallee::Definition` resolution.
//!
//! # Representation
//!
//! * **Function values (`HandleKind::Closure`)**: arena-allocated 16-byte
//!   pair `[code_ptr: Ptr @ 0, env_ptr: Ptr @ 8]`. Plain functions passed as
//!   values reference a lazily emitted adapter thunk that discards the ignored
//!   environment parameter and forwards directly to the underlying body so
//!   direct calls never pay an extra parameter.
//! * **Closure environments (`HandleKind::ClosureEnv`)**: arena-allocated
//!   record laid out in `MirClosureEnvironment::captures` order. Value captures
//!   store their represented value inline; shared captures store their
//!   `HandleKind::SharedCell` pointer.
//! * **Shared cells (`HandleKind::SharedCell`)**: arena-allocated box holding
//!   the mutable content directly at offset `0`. Reads and writes through
//!   `MirProjection::SharedCell` dereference the cell pointer so the enclosing
//!   frame and every closure sharing that cell alias the same storage.
//!
//! # Calling Convention
//!
//! Both closure bodies and value-adapter thunks follow `CallConv::FaberFast`:
//! `[arena: Ptr?], env: Ptr, user_params..., [ret_out: Ptr?], [err_out: Ptr?] -> rets`.

use crate::aggregate::{LocalStorage, LoweredValue};
use crate::layout::{
    HandleKind, ValueRepr, align_up, classify_repr_with_channels, peel_aliases,
    resolve_nominal_field_ty, resolve_variant_field_ty,
};
use crate::{
    BlockCursor, FnLowerer, FnSigInfo, LowerConfig, LowerError, alloc_storage, refuse,
    zero_constant,
};
use radix_hir::DefId;
use radix_lir::{
    Block, BlockHint, BlockId, CallConv, CmpOp, Constant, FuncId, Function, Inst, MemFlags, Op,
    Sig, Term, Ty, ValId,
};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId, MirCallee,
    MirCaptureMode, MirClosureCallee, MirClosureEnvironment, MirClosureEnvironmentId,
    MirClosureValue, MirConstant, MirFunction, MirFunctionId, MirLocalId, MirNamedOperand,
    MirOperand, MirPlace, MirPlaceBase, MirProjection, MirStatementKind, MirTempId,
    MirTerminatorKind, MirType, MirValidationContext, MirValueKind,
};
use radix_types::{Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet};

/// Index supplied operands once, retaining the first occurrence of each name.
struct CaptureFields<'a> {
    supplied: &'a [MirNamedOperand],
    indices: HashMap<radix_lexer::Symbol, usize>,
    #[cfg(test)]
    work: std::cell::Cell<usize>,
}

impl<'a> CaptureFields<'a> {
    fn new(supplied: &'a [MirNamedOperand]) -> Self {
        let mut indices = HashMap::with_capacity(supplied.len());
        for (index, item) in supplied.iter().enumerate() {
            indices.entry(item.name).or_insert(index);
        }
        Self {
            supplied,
            indices,
            #[cfg(test)]
            work: std::cell::Cell::new(supplied.len()),
        }
    }

    fn get(
        &self,
        name: radix_lexer::Symbol,
        context: &str,
    ) -> Result<&'a MirNamedOperand, LowerError> {
        #[cfg(test)]
        self.work.set(self.work.get() + 1);
        self.indices
            .get(&name)
            .map(|&index| &self.supplied[index])
            .ok_or_else(|| refuse("closure-capture-missing", context))
    }
}

/// Size of the arena-allocated closure object `[code_ptr: Ptr, env_ptr: Ptr]`.
const CLOSURE_OBJ_SIZE: u32 = 16;
const CLOSURE_OBJ_ALIGN: u32 = 8;
const CLOSURE_ENV_OFFSET: i32 = 8;

/// Function-local slot identifier spanning locals and temporaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SlotKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl SlotKey {
    pub(crate) fn from_base(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(id) => Self::Local(*id),
            MirPlaceBase::Temp(id) => Self::Temp(*id),
        }
    }
}

/// Internal storage override for a whole local or temporary slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecialSlotKind {
    SharedCell,
    ClosureEnv(Option<MirClosureEnvironmentId>),
}

/// Pre-scanned storage overrides for slots holding shared cells or closure environments.
#[derive(Debug, Default)]
pub(crate) struct SpecialSlots {
    entries: HashMap<SlotKey, SpecialSlotKind>,
}

impl SpecialSlots {
    pub(crate) fn get_local(&self, id: MirLocalId) -> Option<SpecialSlotKind> {
        self.entries.get(&SlotKey::Local(id)).copied()
    }

    pub(crate) fn get_temp(&self, id: MirTempId) -> Option<SpecialSlotKind> {
        self.entries.get(&SlotKey::Temp(id)).copied()
    }

    fn insert(&mut self, key: SlotKey, kind: SpecialSlotKind) -> bool {
        match self.entries.get(&key).copied() {
            Some(SpecialSlotKind::ClosureEnv(None))
                if matches!(kind, SpecialSlotKind::ClosureEnv(Some(_))) =>
            {
                self.entries.insert(key, kind);
                true
            }
            Some(_) => false,
            None => {
                self.entries.insert(key, kind);
                true
            }
        }
    }
}

/// Scan `func` for whole slots constructed as shared cells or closure environments,
/// plus bare copies of those slots (e.g. temporaries forwarding a cell or env handle).
pub(crate) fn scan_special_slots(
    func: &MirFunction,
    env_local: Option<(MirLocalId, MirClosureEnvironmentId)>,
) -> SpecialSlots {
    let mut slots = SpecialSlots::default();
    if let Some((local_id, env_id)) = env_local {
        slots.insert(
            SlotKey::Local(local_id),
            SpecialSlotKind::ClosureEnv(Some(env_id)),
        );
    }

    for block in &func.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } if destination.projections.is_empty() => {
                    let key = SlotKey::from_base(&destination.base);
                    match aggregate.kind {
                        MirAggregateKind::SharedCell => {
                            slots.insert(key, SpecialSlotKind::SharedCell);
                        }
                        MirAggregateKind::ClosureEnvironment(env_id) => {
                            slots.insert(key, SpecialSlotKind::ClosureEnv(Some(env_id)));
                        }
                        _ => {}
                    }
                }
                MirStatementKind::Assign { value, .. } => {
                    if let MirValueKind::Closure(c) = &value.kind {
                        mark_env_operand(&mut slots, &c.environment, c.environment_id);
                    }
                }
                MirStatementKind::Call {
                    callee: MirCallee::Closure(c),
                    ..
                } => {
                    mark_env_operand(&mut slots, &c.environment, c.environment_id);
                }
                _ => {}
            }
        }
        if let MirTerminatorKind::TryCall {
            callee: MirCallee::Closure(c),
            ..
        } = &block.terminator.kind
        {
            mark_env_operand(&mut slots, &c.environment, c.environment_id);
        }
    }

    // Fixed-point propagation across bare copies (`dst = src`).
    loop {
        let mut changed = false;
        for block in &func.blocks {
            for stmt in &block.statements {
                let MirStatementKind::Assign { place, value } = &stmt.kind else {
                    continue;
                };
                if !place.projections.is_empty() {
                    continue;
                }
                let MirValueKind::Operand(src_op) = &value.kind else {
                    continue;
                };
                let src_key = match src_op {
                    MirOperand::Place(src) if src.projections.is_empty() => {
                        Some(SlotKey::from_base(&src.base))
                    }
                    MirOperand::Temp(tid) => Some(SlotKey::Temp(*tid)),
                    _ => None,
                };
                if let Some(sk) = src_key
                    && let Some(kind) = slots.entries.get(&sk).copied()
                    && slots.insert(SlotKey::from_base(&place.base), kind)
                {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    slots
}

fn mark_env_operand(slots: &mut SpecialSlots, op: &MirOperand, env_id: MirClosureEnvironmentId) {
    match op {
        MirOperand::Place(place) if place.projections.is_empty() => {
            slots.insert(
                SlotKey::from_base(&place.base),
                SpecialSlotKind::ClosureEnv(Some(env_id)),
            );
        }
        MirOperand::Temp(tid) => {
            slots.insert(
                SlotKey::Temp(*tid),
                SpecialSlotKind::ClosureEnv(Some(env_id)),
            );
        }
        _ => {}
    }
}

/// Allocate storage for a local or temporary slot honoring closure special-slot overrides.
pub(crate) fn alloc_slot_with_override(
    lowerer: &mut FnLowerer<'_>,
    override_kind: Option<SpecialSlotKind>,
    ty: MirType,
    name: &str,
) -> Result<LocalStorage, LowerError> {
    match override_kind {
        Some(SpecialSlotKind::SharedCell) => {
            let slot = lowerer.alloc_slot(Ty::Ptr);
            Ok(LocalStorage::Handle {
                slot,
                kind: HandleKind::SharedCell,
            })
        }
        Some(SpecialSlotKind::ClosureEnv(_)) => {
            let slot = lowerer.alloc_slot(Ty::Ptr);
            Ok(LocalStorage::Handle {
                slot,
                kind: HandleKind::ClosureEnv,
            })
        }
        None => {
            let repr =
                classify_repr_with_channels(lowerer.mir_ctx, ty, name, lowerer.channel_handles)?;
            alloc_storage(lowerer, &repr, name)
        }
    }
}

/// Byte layout for a single closure capture slot inside its environment record.
#[derive(Debug, Clone)]
struct EnvFieldLayout {
    offset: u32,
    repr: ValueRepr,
}

/// Byte layout for an arena-allocated closure environment record.
#[derive(Debug, Clone)]
struct EnvLayout {
    size: u32,
    align: u32,
    fields: Vec<EnvFieldLayout>,
}

fn compute_env_layout(
    env: &MirClosureEnvironment,
    mir_ctx: &MirValidationContext<'_>,
    channel_handles: &HashSet<TypeId>,
    context: &str,
) -> Result<EnvLayout, LowerError> {
    let mut cursor: u32 = 0;
    let mut max_align: u32 = 1;
    let mut fields = Vec::with_capacity(env.captures.len());
    for capture in &env.captures {
        let repr = match capture.mode {
            MirCaptureMode::Shared => ValueRepr::Handle(HandleKind::SharedCell),
            MirCaptureMode::Value => {
                classify_repr_with_channels(mir_ctx, capture.ty, context, channel_handles)?
            }
        };
        if matches!(repr, ValueRepr::Never) {
            return Err(refuse("never-capture", context));
        }
        let align = repr.storage_align().max(1);
        let size = repr.storage_size();
        let offset = align_up(cursor, align)
            .ok_or_else(|| refuse("closure-env-layout-overflow", context))?;
        cursor = offset
            .checked_add(size)
            .ok_or_else(|| refuse("closure-env-layout-overflow", context))?;
        max_align = max_align.max(align);
        fields.push(EnvFieldLayout { offset, repr });
    }
    let total = align_up(cursor, max_align)
        .ok_or_else(|| refuse("closure-env-layout-overflow", context))?;
    Ok(EnvLayout {
        size: total,
        align: max_align,
        fields,
    })
}

/// Resolved call signature shared by closure direct calls and indirect calls.
#[derive(Debug, Clone)]
pub(crate) struct CallSig {
    pub(crate) param_reprs: Vec<ValueRepr>,
    pub(crate) param_by_ref: Vec<bool>,
    pub(crate) ret_repr: ValueRepr,
    pub(crate) err_repr: Option<ValueRepr>,
    err_out: bool,
    pub(crate) sig: Sig,
}

impl CallSig {
    fn from_fn_sig_info(info: &FnSigInfo) -> Self {
        Self {
            param_reprs: info.param_reprs.clone(),
            param_by_ref: info.param_by_ref.clone(),
            ret_repr: info.ret_repr.clone(),
            err_repr: info.err_repr.clone(),
            err_out: info.err_out,
            sig: info.sig.clone(),
        }
    }

    pub(crate) fn from_func_sig(
        func_sig: &radix_types::FuncSig,
        mir_ctx: &MirValidationContext<'_>,
        channel_handles: &HashSet<TypeId>,
        thread_arena: bool,
        context: &str,
    ) -> Result<Self, LowerError> {
        if func_sig.is_async {
            return Err(refuse("async-indirect-call", context));
        }
        if func_sig.is_generator {
            return Err(refuse("generator-indirect-call", context));
        }
        let types = mir_ctx.types.as_table();
        let mut params = Vec::with_capacity(func_sig.params.len() + 4);
        if thread_arena {
            params.push(Ty::Ptr);
        }
        // Unified indirect ABI always passes the closure environment pointer after arena.
        params.push(Ty::Ptr);
        let mut param_reprs = Vec::with_capacity(func_sig.params.len());
        let mut param_by_ref = Vec::with_capacity(func_sig.params.len());
        for param in &func_sig.params {
            let peeled = peel_aliases(mir_ctx, param.ty).unwrap_or(param.ty);
            let is_mut_ref_ty = matches!(
                types.get(peeled),
                Type::Ref(radix_types::SemanticMutability::Mutable, _)
            );
            let storage_ty = match types.get(peeled) {
                Type::Ref(_, inner) => *inner,
                _ => peeled,
            };
            let repr = classify_repr_with_channels(
                mir_ctx,
                MirType::semantic(storage_ty),
                context,
                channel_handles,
            )?;
            if matches!(repr, ValueRepr::Never) {
                return Err(refuse("never-param", context));
            }
            let by_ref = (param.mode == radix_types::SemanticParamMode::MutRef || is_mut_ref_ty)
                && !matches!(repr, ValueRepr::Void | ValueRepr::Nil);
            if by_ref {
                params.push(Ty::Ptr);
            } else {
                match &repr {
                    ValueRepr::Void | ValueRepr::Nil => {}
                    ValueRepr::Never => return Err(refuse("never-param", context)),
                    ValueRepr::Scalar(info) => params.push(info.ty),
                    ValueRepr::Physical(_) | ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                        params.push(Ty::Ptr);
                    }
                }
            }
            param_reprs.push(repr);
            param_by_ref.push(by_ref);
        }
        let ret_repr = classify_repr_with_channels(
            mir_ctx,
            MirType::semantic(func_sig.ret),
            context,
            channel_handles,
        )?;
        let err_repr = match func_sig.err {
            Some(et) => match classify_repr_with_channels(
                mir_ctx,
                MirType::semantic(et),
                context,
                channel_handles,
            )? {
                ValueRepr::Void | ValueRepr::Nil => None,
                ValueRepr::Never => return Err(refuse("never-error-type", context)),
                other => Some(other),
            },
            None => None,
        };
        let ret_out = matches!(ret_repr, ValueRepr::Physical(_));
        if ret_out {
            params.push(Ty::Ptr);
        }
        let has_reg_ret = matches!(
            ret_repr,
            ValueRepr::Scalar(_) | ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_)
        );
        let err_out = match &err_repr {
            Some(ValueRepr::Physical(_)) => true,
            Some(_) => has_reg_ret,
            None => false,
        };
        if err_out {
            params.push(Ty::Ptr);
        }
        let mut rets = Vec::new();
        match &ret_repr {
            ValueRepr::Scalar(r) => rets.push(r.ty),
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => rets.push(Ty::Ptr),
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Physical(_) => {}
        }
        if let Some(err) = &err_repr {
            if !err_out {
                match err {
                    ValueRepr::Scalar(e) => rets.push(e.ty),
                    ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => rets.push(Ty::Ptr),
                    ValueRepr::Physical(_)
                    | ValueRepr::Void
                    | ValueRepr::Nil
                    | ValueRepr::Never => {}
                }
            }
            rets.push(Ty::I8);
        }
        Ok(Self {
            param_reprs,
            param_by_ref,
            ret_repr,
            err_repr,
            err_out,
            sig: Sig {
                params,
                rets,
                cc: CallConv::FaberFast,
            },
        })
    }
}

pub(crate) enum CallTarget {
    Direct { func: FuncId },
    Indirect { code: ValId, sig: Sig },
}

/// Build an adapter thunk for a plain function used as a `HandleKind::Closure` value.
///
/// The thunk accepts an extra ignored `env: Ptr` parameter right after `arena` (or at
/// index `0` when `!thread_arena`) and forwards every remaining parameter and return
/// lane directly to the underlying function.
pub(crate) fn build_value_shim(
    shim_lir_id: FuncId,
    target_sig: &FnSigInfo,
    target_name: &str,
    config: LowerConfig,
) -> Function {
    let env_idx = usize::from(config.thread_arena);
    let mut shim_params = target_sig.sig.params.clone();
    shim_params.insert(env_idx, Ty::Ptr);
    let shim_sig = Sig {
        params: shim_params,
        rets: target_sig.sig.rets.clone(),
        cc: CallConv::FaberFast,
    };
    let mut next_val: u32 = 0;
    let mut alloc_val = || {
        let id = ValId(next_val);
        next_val += 1;
        id
    };
    let mut bb_params = Vec::with_capacity(shim_sig.params.len());
    let mut call_args = Vec::with_capacity(target_sig.sig.params.len());
    for (idx, &ty) in shim_sig.params.iter().enumerate() {
        let v = alloc_val();
        bb_params.push((v, ty));
        if idx != env_idx {
            call_args.push(v);
        }
    }
    let mut call_results = Vec::with_capacity(target_sig.sig.rets.len());
    let mut ret_vals = Vec::with_capacity(target_sig.sig.rets.len());
    for &ty in &target_sig.sig.rets {
        let v = alloc_val();
        call_results.push((v, ty));
        ret_vals.push(v);
    }
    Function {
        id: shim_lir_id,
        name: format!("{target_name}__fnval_shim"),
        sig: shim_sig,
        section: None,
        slots: Vec::new(),
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: bb_params,
            insts: vec![Inst {
                results: call_results,
                op: Op::Call {
                    func: target_sig.lir_id,
                    args: call_args,
                },
            }],
            term: Term::Return { vals: ret_vals },
        }],
    }
}

/// Resolve a `MirCallee::Definition` against the linked program's function index,
/// supporting cross-module calls and monomorphized specializations sharing a `DefId`.
pub(crate) fn resolve_definition_callee(
    source: DefId,
    type_args: &[MirType],
    args: &[MirOperand],
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    lowerer: &FnLowerer<'_>,
) -> Result<MirFunctionId, LowerError> {
    let Some(candidates) = def_index.get(&source) else {
        return Err(refuse(
            if type_args.is_empty() {
                "external-definition-call"
            } else {
                "generic-definition-call"
            },
            &lowerer.name,
        ));
    };
    if candidates.is_empty() {
        return Err(refuse(
            if type_args.is_empty() {
                "external-definition-call"
            } else {
                "generic-definition-call"
            },
            &lowerer.name,
        ));
    }
    if candidates.len() == 1 {
        return Ok(candidates[0]);
    }
    // Multiple monomorphized bodies share `source`: match by arity and concrete argument types.
    let arity_matches: Vec<MirFunctionId> = candidates
        .iter()
        .copied()
        .filter(|id| {
            fn_map
                .get(id)
                .is_some_and(|info| info.param_tys.len() == args.len())
        })
        .collect();
    if arity_matches.len() == 1 {
        return Ok(arity_matches[0]);
    }
    let types = lowerer.types;
    let arg_tys: Vec<Option<TypeId>> = args
        .iter()
        .map(|arg| lowerer.operand_type_id(arg))
        .collect();
    let typed_matches: Vec<MirFunctionId> = arity_matches
        .iter()
        .copied()
        .filter(|id| {
            let Some(info) = fn_map.get(id) else {
                return false;
            };
            info.param_tys
                .iter()
                .zip(&arg_tys)
                .all(|(&param_ty, opt_arg_ty)| match opt_arg_ty {
                    Some(arg_ty) => types_compatible(lowerer.mir_ctx, types, param_ty, *arg_ty),
                    None => true,
                })
        })
        .collect();
    if typed_matches.len() == 1 {
        return Ok(typed_matches[0]);
    }
    Err(refuse("generic-definition-call", &lowerer.name))
}

fn types_compatible(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    param_ty: TypeId,
    arg_ty: TypeId,
) -> bool {
    let p = peel_aliases(mir_ctx, param_ty).unwrap_or(param_ty);
    let a = peel_aliases(mir_ctx, arg_ty).unwrap_or(arg_ty);
    let p = match types.get(p) {
        Type::Ref(_, inner) => peel_aliases(mir_ctx, *inner).unwrap_or(*inner),
        _ => p,
    };
    let a = match types.get(a) {
        Type::Ref(_, inner) => peel_aliases(mir_ctx, *inner).unwrap_or(*inner),
        _ => a,
    };
    p == a
}

impl FnLowerer<'_> {
    fn ensure_value_shim(&mut self, mir_fn_id: MirFunctionId) -> FuncId {
        if let Some(&id) = self.aux.shim_map.get(&mir_fn_id) {
            return id;
        }
        let id = FuncId(self.aux.next_func_id);
        self.aux.next_func_id += 1;
        self.aux.shim_map.insert(mir_fn_id, id);
        self.aux.pending_shims.push(mir_fn_id);
        id
    }

    fn emit_func_addr(&mut self, insts: &mut Vec<Inst>, func: FuncId) -> ValId {
        let v = self.alloc_val();
        insts.push(Inst {
            results: vec![(v, Ty::Ptr)],
            op: Op::FuncAddr(func),
        });
        v
    }

    pub(crate) fn emit_load_ptr(
        &mut self,
        insts: &mut Vec<Inst>,
        addr: ValId,
        offset: u32,
    ) -> ValId {
        let (eff_addr, eff_off) = match i32::try_from(offset) {
            Ok(o) => (addr, o),
            Err(_) => (self.emit_ptr_offset(insts, addr, offset), 0),
        };
        let val = self.alloc_val();
        insts.push(Inst {
            results: vec![(val, Ty::Ptr)],
            op: Op::Load {
                addr: eff_addr,
                offset: eff_off,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        val
    }

    fn emit_closure_object(
        &mut self,
        insts: &mut Vec<Inst>,
        code_ptr: ValId,
        env_ptr: ValId,
    ) -> ValId {
        let obj = self.emit_arena_alloc(insts, CLOSURE_OBJ_SIZE, CLOSURE_OBJ_ALIGN);
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: obj,
                offset: 0,
                val: code_ptr,
                flags: MemFlags::natural(),
            },
        });
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: obj,
                offset: CLOSURE_ENV_OFFSET,
                val: env_ptr,
                flags: MemFlags::natural(),
            },
        });
        obj
    }

    /// Materialize a plain function constant as a `HandleKind::Closure` object
    /// pairing its adapter thunk address with a null environment pointer.
    pub(crate) fn lower_function_value(
        &mut self,
        mir_fn_id: MirFunctionId,
        cursor: &mut BlockCursor,
    ) -> Result<LoweredValue, LowerError> {
        let target_sig = self
            .fn_map
            .get(&mir_fn_id)
            .ok_or(LowerError::UnknownFunction(mir_fn_id))?;
        if target_sig.has_closure_env {
            return Err(refuse("closure-fn-as-plain-constant", &self.name));
        }
        let shim_id = self.ensure_value_shim(mir_fn_id);
        let code_ptr = self.emit_func_addr(&mut cursor.insts, shim_id);
        let env_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        let obj = self.emit_closure_object(&mut cursor.insts, code_ptr, env_ptr);
        Ok(LoweredValue::Handle {
            ptr: obj,
            kind: HandleKind::Closure,
        })
    }

    /// Materialize a capturing closure value pairing its body address with its environment.
    pub(crate) fn lower_closure_value(
        &mut self,
        closure: &MirClosureValue,
        value_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        if let Some(peeled) = peel_aliases(self.mir_ctx, value_ty.semantic_id())
            && let Type::Func(sig) = self.types.get(peeled)
            && (sig.is_async || sig.is_generator)
        {
            return Err(refuse("async-or-generator-closure", &self.name));
        }
        let target_lir_id = {
            let target_sig = self
                .fn_map
                .get(&closure.function)
                .ok_or(LowerError::UnknownFunction(closure.function))?;
            if !target_sig.has_closure_env {
                return Err(refuse("closure-missing-environment-param", &self.name));
            }
            target_sig.lir_id
        };
        let env_ptr = self.lower_raw_handle(
            &closure.environment,
            HandleKind::ClosureEnv,
            cursor,
            completed,
            "closure-environment-repr",
        )?;
        let code_ptr = self.emit_func_addr(&mut cursor.insts, target_lir_id);
        let obj = self.emit_closure_object(&mut cursor.insts, code_ptr, env_ptr);
        Ok(LoweredValue::Handle {
            ptr: obj,
            kind: HandleKind::Closure,
        })
    }

    fn lower_raw_handle(
        &mut self,
        op: &MirOperand,
        expected: HandleKind,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        err_feature: &'static str,
    ) -> Result<ValId, LowerError> {
        let lowered = match op {
            MirOperand::Place(place) => {
                let resolved = self.resolve_place_typed(place, cursor, completed)?;
                self.read_resolved_place(resolved, cursor)
            }
            MirOperand::Temp(tid) => {
                let resolved =
                    self.resolve_place_typed(&MirPlace::temp(*tid), cursor, completed)?;
                self.read_resolved_place(resolved, cursor)
            }
            MirOperand::Value(vid) => cursor
                .block_vals
                .get(vid)
                .cloned()
                .ok_or(LowerError::UnknownValue(*vid))?,
            _ => return Err(refuse(err_feature, &self.name)),
        };
        match lowered {
            LoweredValue::Handle { ptr, kind } if kind == expected => Ok(ptr),
            _ => Err(refuse(err_feature, &self.name)),
        }
    }

    /// Lower `MirAggregateKind::SharedCell` by arena-allocating a mutable box
    /// holding the initial value directly at offset `0`.
    pub(crate) fn lower_construct_shared_cell(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(refuse("shared-cell-fields", &self.name));
        };
        let [MirAggregateItem::Operand(init_op)] = items.as_slice() else {
            return Err(refuse("shared-cell-fields", &self.name));
        };
        let content_repr = classify_repr_with_channels(
            self.mir_ctx,
            aggregate.ty,
            &self.name,
            self.channel_handles,
        )?;
        let size = content_repr.storage_size().max(1);
        let align = content_repr.storage_align().max(1);
        let cell_ptr = self.emit_arena_alloc(&mut cursor.insts, size, align);
        let init_val = self.lower_typed_operand(init_op, cursor, completed, Some(&content_repr))?;
        self.store_into_offset(cell_ptr, 0, &content_repr, init_val, cursor, completed)?;
        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr: cell_ptr,
                kind: HandleKind::SharedCell,
            },
            cursor,
            completed,
        )
    }

    /// Lower `MirAggregateKind::ClosureEnvironment` by arena-allocating a capture
    /// record laid out in `MirClosureEnvironment::captures` order.
    pub(crate) fn lower_construct_closure_env(
        &mut self,
        destination: &MirPlace,
        env_id: MirClosureEnvironmentId,
        aggregate: &MirAggregate,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let env = self
            .closure_envs
            .get(&env_id)
            .copied()
            .ok_or_else(|| refuse("unknown-closure-environment", &self.name))?;
        let MirAggregateFields::Named(supplied) = &aggregate.fields else {
            return Err(refuse("closure-environment-fields", &self.name));
        };
        let layout = compute_env_layout(env, self.mir_ctx, self.channel_handles, &self.name)?;
        let env_ptr = self.emit_arena_alloc(&mut cursor.insts, layout.size.max(1), layout.align);
        let supplied = CaptureFields::new(supplied);
        for (capture, field) in env.captures.iter().zip(&layout.fields) {
            let item = supplied.get(capture.name, &self.name)?;
            if capture.mode == MirCaptureMode::Shared {
                let cell_ptr = self.lower_raw_handle(
                    &item.value,
                    HandleKind::SharedCell,
                    cursor,
                    completed,
                    "shared-capture-without-cell",
                )?;
                let (eff_addr, eff_off) = match i32::try_from(field.offset) {
                    Ok(o) => (env_ptr, o),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, env_ptr, field.offset),
                        0,
                    ),
                };
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: eff_addr,
                        offset: eff_off,
                        val: cell_ptr,
                        flags: MemFlags::natural(),
                    },
                });
            } else {
                let val =
                    self.lower_typed_operand(&item.value, cursor, completed, Some(&field.repr))?;
                self.store_into_offset(env_ptr, field.offset, &field.repr, val, cursor, completed)?;
            }
        }
        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr: env_ptr,
                kind: HandleKind::ClosureEnv,
            },
            cursor,
            completed,
        )
    }

    /// Walk `MirProjection::ClosureCapture { environment, source }`.
    /// Returns `(env_ptr, field_offset, field_repr, capture_content_ty)`.
    pub(crate) fn project_closure_capture(
        &mut self,
        addr: ValId,
        static_offset: u32,
        current_repr: &ValueRepr,
        env_id: MirClosureEnvironmentId,
        source: DefId,
        cursor: &mut BlockCursor,
    ) -> Result<(ValId, u32, ValueRepr, TypeId), LowerError> {
        if !matches!(current_repr, ValueRepr::Handle(HandleKind::ClosureEnv)) {
            return Err(refuse("place-projection-capture-non-env", &self.name));
        }
        let env = self
            .closure_envs
            .get(&env_id)
            .copied()
            .ok_or_else(|| refuse("unknown-closure-environment", &self.name))?;
        let layout = compute_env_layout(env, self.mir_ctx, self.channel_handles, &self.name)?;
        let Some(pos) = env.captures.iter().position(|c| c.source == source) else {
            return Err(refuse("unknown-closure-capture", &self.name));
        };
        let env_ptr = self.emit_load_ptr(&mut cursor.insts, addr, static_offset);
        let field = &layout.fields[pos];
        let content_ty = env.captures[pos].ty.semantic_id();
        Ok((env_ptr, field.offset, field.repr.clone(), content_ty))
    }

    /// Walk `MirProjection::SharedCell` by dereferencing the cell handle pointer.
    /// Returns `(cell_ptr, 0, content_repr)`.
    pub(crate) fn project_shared_cell(
        &mut self,
        addr: ValId,
        static_offset: u32,
        current_repr: &ValueRepr,
        base: &MirPlaceBase,
        capture_content_ty: Option<TypeId>,
        cursor: &mut BlockCursor,
    ) -> Result<(ValId, u32, ValueRepr), LowerError> {
        if !matches!(current_repr, ValueRepr::Handle(HandleKind::SharedCell)) {
            return Err(refuse("place-projection-cell-non-cell", &self.name));
        }
        let content_ty = capture_content_ty
            .or_else(|| self.base_type_id(base))
            .ok_or_else(|| refuse("place-projection-shared-cell", &self.name))?;
        let cell_ptr = self.emit_load_ptr(&mut cursor.insts, addr, static_offset);
        let content_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(content_ty),
            &self.name,
            self.channel_handles,
        )?;
        Ok((cell_ptr, 0, content_repr))
    }

    fn base_type_id(&self, base: &MirPlaceBase) -> Option<TypeId> {
        match base {
            MirPlaceBase::Local(id) => self.local_tys.get(id).copied(),
            MirPlaceBase::Temp(id) => self.temp_tys.get(id).copied(),
        }
    }

    /// Recover the semantic `TypeId` of `op` for signature lookup and overload selection.
    pub(crate) fn operand_type_id(&self, op: &MirOperand) -> Option<TypeId> {
        match op {
            MirOperand::Place(place) => self.place_type_id(place),
            MirOperand::Temp(tid) => self.temp_tys.get(tid).copied(),
            MirOperand::Value(vid) => self.block_val_tys.get(vid).copied(),
            MirOperand::Constant(_) => None,
        }
    }

    fn place_type_id(&self, place: &MirPlace) -> Option<TypeId> {
        let mut cur = self.base_type_id(&place.base)?;
        let types = self.types;
        for proj in &place.projections {
            let peeled = peel_aliases(self.mir_ctx, cur)?;
            match proj {
                MirProjection::SharedCell => {
                    // Shared-cell slots already carry the content type in `local_tys`/`temp_tys`
                    // or from the preceding `ClosureCapture`.
                    cur = peeled;
                }
                MirProjection::ClosureCapture {
                    environment,
                    source,
                } => {
                    let env = self.closure_envs.get(environment)?;
                    let capture = env.captures.iter().find(|c| c.source == *source)?;
                    cur = capture.ty.semantic_id();
                }
                MirProjection::Field(sym) => match types.get(peeled) {
                    Type::Record(fields) => {
                        cur = *fields.get(sym)?;
                    }
                    Type::Struct(_) | Type::Enum(_) | Type::Applied(..) => {
                        cur = resolve_nominal_field_ty(self.mir_ctx, peeled, *sym, &self.name)
                            .ok()
                            .flatten()?;
                    }
                    _ => return None,
                },
                MirProjection::VariantField { variant, field } => {
                    cur = resolve_variant_field_ty(
                        self.mir_ctx,
                        peeled,
                        *variant,
                        *field,
                        &self.name,
                    )
                    .ok()
                    .flatten()?;
                }
                MirProjection::Index(idx_op) | MirProjection::ProvenIndex(idx_op) => {
                    match types.get(peeled) {
                        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => {
                            cur = *elem;
                        }
                        Type::Map(_, val) => {
                            cur = *val;
                        }
                        Type::Tuple(elems) => {
                            let idx = match idx_op {
                                MirOperand::Constant(MirConstant::Int(n)) => {
                                    usize::try_from(*n).ok()?
                                }
                                MirOperand::Constant(MirConstant::UInt(n)) => {
                                    usize::try_from(*n).ok()?
                                }
                                _ => return None,
                            };
                            cur = *elems.get(idx)?;
                        }
                        _ => return None,
                    }
                }
                MirProjection::VectorLane(_)
                | MirProjection::MatrixCell { .. }
                | MirProjection::ComplexPart(_) => return None,
            }
        }
        Some(cur)
    }

    pub(crate) fn resolve_closure_target(
        &mut self,
        closure: &MirClosureCallee,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(CallTarget, CallSig, ValId), LowerError> {
        let info = self
            .fn_map
            .get(&closure.function)
            .ok_or(LowerError::UnknownFunction(closure.function))?
            .clone();
        if !info.has_closure_env {
            return Err(refuse("closure-missing-environment-param", &self.name));
        }
        let env_ptr = self.lower_raw_handle(
            &closure.environment,
            HandleKind::ClosureEnv,
            cursor,
            completed,
            "closure-environment-repr",
        )?;
        Ok((
            CallTarget::Direct { func: info.lir_id },
            CallSig::from_fn_sig_info(&info),
            env_ptr,
        ))
    }

    fn resolve_indirect_target(
        &mut self,
        callee_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(CallTarget, CallSig, ValId), LowerError> {
        if let MirOperand::Constant(MirConstant::Function(mir_fn_id)) = callee_op {
            let info = self
                .fn_map
                .get(mir_fn_id)
                .ok_or(LowerError::UnknownFunction(*mir_fn_id))?
                .clone();
            if info.has_closure_env {
                return Err(refuse("closure-fn-as-plain-constant", &self.name));
            }
            let shim_id = self.ensure_value_shim(*mir_fn_id);
            let code_ptr = self.emit_func_addr(&mut cursor.insts, shim_id);
            let env_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
            let env_idx = usize::from(self.thread_arena);
            let mut params = info.sig.params.clone();
            params.insert(env_idx, Ty::Ptr);
            let sig = CallSig {
                param_reprs: info.param_reprs,
                param_by_ref: info.param_by_ref,
                ret_repr: info.ret_repr,
                err_repr: info.err_repr,
                err_out: info.err_out,
                sig: Sig {
                    params,
                    rets: info.sig.rets,
                    cc: CallConv::FaberFast,
                },
            };
            return Ok((
                CallTarget::Indirect {
                    code: code_ptr,
                    sig: sig.sig.clone(),
                },
                sig,
                env_ptr,
            ));
        }
        let ty_id = self
            .operand_type_id(callee_op)
            .ok_or_else(|| refuse("indirect-call-unknown-type", &self.name))?;
        let peeled = peel_aliases(self.mir_ctx, ty_id)
            .ok_or_else(|| refuse("recursive-type-alias", &self.name))?;
        let peeled = match self.types.get(peeled) {
            Type::Ref(_, inner) => peel_aliases(self.mir_ctx, *inner).unwrap_or(*inner),
            _ => peeled,
        };
        let Type::Func(func_sig) = self.types.get(peeled).clone() else {
            return Err(refuse("indirect-call-non-function", &self.name));
        };
        let call_sig = CallSig::from_func_sig(
            &func_sig,
            self.mir_ctx,
            self.channel_handles,
            self.thread_arena,
            &self.name,
        )?;
        let obj_ptr = self.lower_raw_handle(
            callee_op,
            HandleKind::Closure,
            cursor,
            completed,
            "indirect-call-non-closure",
        )?;
        let code_ptr = self.emit_load_ptr(&mut cursor.insts, obj_ptr, 0);
        let env_ptr = self.emit_load_ptr(&mut cursor.insts, obj_ptr, 8);
        Ok((
            CallTarget::Indirect {
                code: code_ptr,
                sig: call_sig.sig.clone(),
            },
            call_sig,
            env_ptr,
        ))
    }

    pub(crate) fn build_env_call_args(
        &mut self,
        env_ptr: ValId,
        args: &[MirOperand],
        param_reprs: &[ValueRepr],
        param_by_ref: &[bool],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(Vec<ValId>, Vec<crate::MutRefWriteback>), LowerError> {
        let (mut user_args, writebacks) =
            crate::lower_call_args(self, args, param_reprs, param_by_ref, cursor, completed)?;
        // `lower_call_args` prepends `arena` when present; insert `env_ptr` right after it.
        let insert_idx = usize::from(self.arena_val.is_some());
        user_args.insert(insert_idx, env_ptr);
        Ok((user_args, writebacks))
    }

    pub(crate) fn emit_call_inst(
        &mut self,
        cursor: &mut BlockCursor,
        target: CallTarget,
        results: Vec<(ValId, Ty)>,
        args: Vec<ValId>,
    ) {
        let op = match target {
            CallTarget::Direct { func } => Op::Call { func, args },
            CallTarget::Indirect { code, sig } => Op::CallIndirect {
                callee: code,
                sig,
                args,
            },
        };
        cursor.insts.push(Inst { results, op });
    }

    /// Lower a regular `MirStatementKind::Call` for `MirCallee::Closure`.
    pub(crate) fn lower_closure_call(
        &mut self,
        destination: Option<&MirPlace>,
        closure: &MirClosureCallee,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (target, sig, env_ptr) = self.resolve_closure_target(closure, cursor, completed)?;
        self.lower_call_with_env(destination, target, sig, env_ptr, args, cursor, completed)
    }

    /// Lower a regular `MirStatementKind::Call` for `MirCallee::Value`.
    pub(crate) fn lower_indirect_call(
        &mut self,
        destination: Option<&MirPlace>,
        callee_op: &MirOperand,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (target, sig, env_ptr) = self.resolve_indirect_target(callee_op, cursor, completed)?;
        self.lower_call_with_env(destination, target, sig, env_ptr, args, cursor, completed)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_call_with_env(
        &mut self,
        destination: Option<&MirPlace>,
        target: CallTarget,
        sig: CallSig,
        env_ptr: ValId,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if sig.err_repr.is_some() {
            return Err(refuse("indirect-call-to-fallible-fn", &self.name));
        }
        let (mut lir_args, writebacks) = self.build_env_call_args(
            env_ptr,
            args,
            &sig.param_reprs,
            &sig.param_by_ref,
            cursor,
            completed,
        )?;
        let out_slot = match &sig.ret_repr {
            ValueRepr::Physical(layout) => {
                let slot = self.alloc_out_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                lir_args.push(addr);
                Some((slot, layout.clone()))
            }
            _ => None,
        };
        let mut results = Vec::new();
        match &sig.ret_repr {
            ValueRepr::Scalar(r) => results.push((self.alloc_val(), r.ty)),
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                results.push((self.alloc_val(), Ty::Ptr));
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Physical(_) => {}
        }
        let ret_val = results.first().map(|(v, _)| *v);
        self.emit_call_inst(cursor, target, results, lir_args);
        self.apply_mut_ref_writebacks(&writebacks, cursor, completed)?;
        if let Some(dest_place) = destination {
            self.store_call_result(
                dest_place,
                &sig.ret_repr,
                ret_val,
                out_slot,
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    /// Lower a fallible `MirTerminatorKind::TryCall` for `MirCallee::Closure`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_closure_try_call(
        &mut self,
        destination: Option<&MirPlace>,
        closure: &MirClosureCallee,
        args: &[MirOperand],
        ok_block: MirBlockId,
        error_place: &MirPlace,
        error_block: MirBlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let (target, sig, env_ptr) = self.resolve_closure_target(closure, cursor, completed)?;
        self.lower_try_call_with_env(
            destination,
            target,
            sig,
            env_ptr,
            args,
            ok_block,
            error_place,
            error_block,
            cursor,
            completed,
        )
    }

    /// Lower a fallible `MirTerminatorKind::TryCall` for `MirCallee::Value`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_indirect_try_call(
        &mut self,
        destination: Option<&MirPlace>,
        callee_op: &MirOperand,
        args: &[MirOperand],
        ok_block: MirBlockId,
        error_place: &MirPlace,
        error_block: MirBlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let (target, sig, env_ptr) = self.resolve_indirect_target(callee_op, cursor, completed)?;
        self.lower_try_call_with_env(
            destination,
            target,
            sig,
            env_ptr,
            args,
            ok_block,
            error_place,
            error_block,
            cursor,
            completed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_try_call_with_env(
        &mut self,
        destination: Option<&MirPlace>,
        target: CallTarget,
        sig: CallSig,
        env_ptr: ValId,
        args: &[MirOperand],
        ok_block: MirBlockId,
        error_place: &MirPlace,
        error_block: MirBlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let (mut lir_args, writebacks) = self.build_env_call_args(
            env_ptr,
            args,
            &sig.param_reprs,
            &sig.param_by_ref,
            cursor,
            completed,
        )?;
        let out_slot = match &sig.ret_repr {
            ValueRepr::Physical(layout) => {
                let slot = self.alloc_out_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                lir_args.push(addr);
                Some((slot, layout.clone()))
            }
            _ => None,
        };
        let mut results = Vec::new();
        let payload_val = match &sig.ret_repr {
            ValueRepr::Scalar(r) => {
                let v = self.alloc_val();
                results.push((v, r.ty));
                Some(v)
            }
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                let v = self.alloc_val();
                results.push((v, Ty::Ptr));
                Some(v)
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Physical(_) => None,
        };
        let Some(err_repr) = sig.err_repr.clone() else {
            return Err(refuse("try-call-without-error-ty", &self.name));
        };
        let err_slot = if sig.err_out {
            let slot = match &err_repr {
                ValueRepr::Scalar(err_info) => self.alloc_out_slot(err_info.ty),
                ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => self.alloc_out_slot(Ty::Ptr),
                ValueRepr::Physical(layout) => {
                    self.alloc_out_layout_slot(layout.size, layout.align)
                }
                ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                    return Err(refuse("try-call-without-error-ty", &self.name));
                }
            };
            let addr = self.emit_stack_addr(&mut cursor.insts, slot);
            lir_args.push(addr);
            Some(slot)
        } else {
            None
        };
        let err_payload = if sig.err_out {
            None
        } else {
            let err_ty = match &err_repr {
                ValueRepr::Scalar(err_info) => err_info.ty,
                ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => Ty::Ptr,
                ValueRepr::Physical(_) | ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                    return Err(refuse("try-call-without-error-ty", &self.name));
                }
            };
            let v = self.alloc_val();
            results.push((v, err_ty));
            Some(v)
        };
        let err_tag = self.alloc_val();
        results.push((err_tag, Ty::I8));

        self.emit_call_inst(cursor, target, results, lir_args);
        self.apply_mut_ref_writebacks(&writebacks, cursor, completed)?;

        let zero_tag = self.emit_const(&mut cursor.insts, zero_constant(Ty::I8));
        let is_err = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(is_err, Ty::I8)],
            op: Op::Cmp {
                op: CmpOp::Ne,
                lhs: err_tag,
                rhs: zero_tag,
            },
        });

        let ok_store_bb = self.alloc_block();
        let mut ok_cursor = BlockCursor {
            cur_bb_id: ok_store_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        if let Some(dest_place) = destination {
            self.store_call_result(
                dest_place,
                &sig.ret_repr,
                payload_val,
                out_slot,
                &mut ok_cursor,
                completed,
            )?;
        }
        let ok_target = self.resolve_block(ok_block)?;
        self.extra_blocks.push(Block {
            id: ok_cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: ok_cursor.cur_bb_params,
            insts: ok_cursor.insts,
            term: Term::Jump {
                target: ok_target,
                args: vec![],
            },
        });

        let err_store_bb = self.alloc_block();
        let mut err_cursor = BlockCursor {
            cur_bb_id: err_store_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let err_val = match &err_repr {
            ValueRepr::Scalar(err_info) => {
                let v = if let Some(slot) = err_slot {
                    self.load_slot(&mut err_cursor.insts, slot, err_info.ty)
                } else {
                    err_payload.ok_or_else(|| refuse("try-call-without-error-ty", &self.name))?
                };
                LoweredValue::Scalar(v, *err_info)
            }
            ValueRepr::RuntimeArray(info) => {
                let handle = if let Some(slot) = err_slot {
                    self.load_slot(&mut err_cursor.insts, slot, Ty::Ptr)
                } else {
                    err_payload.ok_or_else(|| refuse("try-call-without-error-ty", &self.name))?
                };
                LoweredValue::RuntimeArray {
                    handle,
                    info: info.clone(),
                }
            }
            ValueRepr::Handle(kind) => {
                let ptr = if let Some(slot) = err_slot {
                    self.load_slot(&mut err_cursor.insts, slot, Ty::Ptr)
                } else {
                    err_payload.ok_or_else(|| refuse("try-call-without-error-ty", &self.name))?
                };
                LoweredValue::Handle { ptr, kind: *kind }
            }
            ValueRepr::Physical(layout) => {
                let slot =
                    err_slot.ok_or_else(|| refuse("try-call-without-error-ty", &self.name))?;
                let addr = self.emit_stack_addr(&mut err_cursor.insts, slot);
                LoweredValue::Physical {
                    addr,
                    layout: layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                }
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                return Err(refuse("try-call-without-error-ty", &self.name));
            }
        };
        let err_dest = self.resolve_place_typed(error_place, &mut err_cursor, completed)?;
        self.write_resolved_place(err_dest, err_val, &mut err_cursor, completed)?;
        let err_target = self.resolve_block(error_block)?;
        self.extra_blocks.push(Block {
            id: err_cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: err_cursor.cur_bb_params,
            insts: err_cursor.insts,
            term: Term::Jump {
                target: err_target,
                args: vec![],
            },
        });

        Ok(Term::Branch {
            cond: is_err,
            then_bb: err_store_bb,
            then_args: vec![],
            else_bb: ok_store_bb,
            else_args: vec![],
        })
    }

    fn store_call_result(
        &mut self,
        dest_place: &MirPlace,
        ret_repr: &ValueRepr,
        ret_val: Option<ValId>,
        out_slot: Option<(radix_lir::SlotId, crate::layout::PhysicalLayout)>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match (ret_repr, ret_val, out_slot) {
            (ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never, _, _) => Ok(()),
            (ValueRepr::Scalar(info), Some(rv), _) => {
                let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                self.write_resolved_place(dest, LoweredValue::Scalar(rv, *info), cursor, completed)
            }
            (ValueRepr::RuntimeArray(info), Some(rv), _) => {
                let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                self.write_resolved_place(
                    dest,
                    LoweredValue::RuntimeArray {
                        handle: rv,
                        info: info.clone(),
                    },
                    cursor,
                    completed,
                )
            }
            (ValueRepr::Handle(kind), Some(rv), _) => {
                let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                self.write_resolved_place(
                    dest,
                    LoweredValue::Handle {
                        ptr: rv,
                        kind: *kind,
                    },
                    cursor,
                    completed,
                )
            }
            (ValueRepr::Physical(_), _, Some((slot, layout))) => {
                let src_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                self.write_resolved_place(
                    dest,
                    LoweredValue::Physical {
                        addr: src_addr,
                        layout,
                        base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                    },
                    cursor,
                    completed,
                )
            }
            _ => Err(refuse("call-result-repr-mismatch", &self.name)),
        }
    }
}

#[cfg(test)]
#[path = "closures_test.rs"]
mod tests;
