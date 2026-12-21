//! Execution-model and runtime-lifecycle lowering for `radix-lir-lower`:
//!
//! - `async` functions (direct payload carriers matching `radix-mir-lower`)
//! - `@ cursor` / `fiunt` generators (dual-mode eager collector + lazy resumable producer)
//! - `MirIntrinsic::Suspend` (`cede` / `yield`)
//! - `MirIntrinsic::CursorStream` (eager and stepped lazy iteration)
//! - `MirIntrinsic::EligibilityScope` (`do eligible` / `fac idonea` push/pop)
//! - Child arena lifecycle (`is_arena`: enter / detach / promote / release)
//! - Recursion-depth guards (`call_enter` / `call_leave` for recursive/indirect functions)
//! - `MirIntrinsic::Atomic` lowered directly onto LIR `Op::Atomic`

use crate::aggregate::LoweredValue;
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, peel_aliases, repr_abi_value_kind,
};
use crate::{
    Block, BlockCursor, FnLowerer, FnSigInfo, LocalStorage, LowerError, ScalarInfo,
    classify_scalar_type, refuse, zero_constant,
};
use radix_abi::{
    PROMOTE_KIND_ARRAY, PROMOTE_KIND_BYTES, PROMOTE_KIND_LEDGER, PROMOTE_KIND_MAP,
    PROMOTE_KIND_MATCH, PROMOTE_KIND_PASSTHROUGH, PROMOTE_KIND_REGEX, PROMOTE_KIND_SET,
    PROMOTE_KIND_TEXT, PROMOTE_KIND_VALUE,
};
use radix_hir::DefId;
use radix_lir::{
    AtomicOp, BlockHint, BlockId, CANONICAL_PTR_BYTES, CallConv, CmpOp, Constant, ConvertOp,
    FuncId, Function, Inst, MemFlags, Op, Ordering, Sig, SlotId, SlotKind, StackSlot, Term,
    TrapKind, Ty, ValId,
};
use radix_mir::visit::{MirVisitor, walk_operand, walk_place};
use radix_mir::{
    MirAtomicOp, MirBlockId, MirCallee, MirCollectionOp, MirCursorStream, MirEligibilityScopeOp,
    MirFunction, MirFunctionId, MirIntrinsic, MirOperand, MirPlace, MirPlaceBase, MirProgram,
    MirProjection, MirStatementKind, MirTempId, MirTerminatorKind, MirValidationContext,
};
use radix_types::{Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet};

/// Bytes per producer environment word: wide enough for an `i128` argument carrier.
const ENV_WORD_BYTES: u32 = 16;

/// `producer_next` status: a yielded value was written to the out cell.
const NEXT_VALUE: i8 = 1;
/// `producer_next` status: the producer ended with an error payload stored in `env`.
const NEXT_ERROR: i8 = -1;
/// `producer_yield` status: the consumer resumed the producer body.
const YIELD_RESUMED: i8 = 1;

/// Per-function state for generators, stepped cursor walks, child arenas, and call depth.
#[derive(Default)]
pub(crate) struct LifecycleState {
    pub(crate) is_recursive: bool,
    pub(crate) is_generator: bool,
    pub(crate) collector_slot: Option<SlotId>,
    pub(crate) generator_ret_repr: Option<ValueRepr>,
    pub(crate) arena_prev_slot: Option<SlotId>,
    pub(crate) stepped: HashMap<MirTempId, SteppedCursorState>,
}

/// Slot state for one lazy stepped cursor walk in a consuming function.
#[derive(Clone)]
pub(crate) struct SteppedCursorState {
    pub(crate) handle: SlotId,
    pub(crate) pulled: SlotId,
    pub(crate) pending: SlotId,
    pub(crate) current: SlotId,
    pub(crate) failed: SlotId,
    pub(crate) error_bits: SlotId,
    pub(crate) env_slot: SlotId,
    pub(crate) out_cell: SlotId,
    pub(crate) error_offset: i32,
    pub(crate) elem_repr: ValueRepr,
    pub(crate) error_repr: Option<ValueRepr>,
}

// ---------------------------------------------------------------------------
// Call-graph recursion analysis
// ---------------------------------------------------------------------------

/// Return the set of functions that may participate in recursion (direct cycles,
/// mutual cycles, or functions performing indirect `MirCallee::Value` calls).
pub(crate) fn compute_recursive_functions(
    program: &MirProgram,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
) -> HashSet<MirFunctionId> {
    let mut adj: HashMap<MirFunctionId, Vec<MirFunctionId>> = HashMap::new();
    let mut indirect: HashSet<MirFunctionId> = HashSet::new();

    for func in &program.functions {
        let edges = adj.entry(func.id).or_default();
        for block in &func.blocks {
            for stmt in &block.statements {
                match &stmt.kind {
                    MirStatementKind::Call { callee, .. } => {
                        record_callee_edge(callee, func.id, def_index, edges, &mut indirect);
                    }
                    MirStatementKind::RuntimeCall { call, .. } => {
                        if let MirIntrinsic::CursorStream(stream) = &call.intrinsic
                            && let Some(targets) = def_index.get(&stream.callee)
                        {
                            edges.extend(targets.iter().copied());
                        }
                    }
                    MirStatementKind::Assign { .. } | MirStatementKind::Construct { .. } => {}
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind {
                record_callee_edge(callee, func.id, def_index, edges, &mut indirect);
            }
        }
    }

    let mut recursive = indirect;
    for func in &program.functions {
        if can_reach_self(func.id, &adj) {
            recursive.insert(func.id);
        }
    }
    recursive
}

fn record_callee_edge(
    callee: &MirCallee,
    caller: MirFunctionId,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    edges: &mut Vec<MirFunctionId>,
    indirect: &mut HashSet<MirFunctionId>,
) {
    match callee {
        MirCallee::Function(id) => edges.push(*id),
        MirCallee::Closure(closure) => edges.push(closure.function),
        MirCallee::Definition { source, .. } => {
            if let Some(targets) = def_index.get(source) {
                edges.extend(targets.iter().copied());
            }
        }
        MirCallee::Value(_) => {
            indirect.insert(caller);
        }
    }
}

fn can_reach_self(start: MirFunctionId, adj: &HashMap<MirFunctionId, Vec<MirFunctionId>>) -> bool {
    let mut visited = HashSet::new();
    let mut stack = match adj.get(&start) {
        Some(next) => next.clone(),
        None => return false,
    };
    while let Some(node) = stack.pop() {
        if node == start {
            return true;
        }
        if visited.insert(node)
            && let Some(next) = adj.get(&node)
        {
            stack.extend(next.iter().copied());
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Stepped cursor walk analysis (mirrors `radix-mir-clif/src/lower/stepped.rs`)
// ---------------------------------------------------------------------------

struct TempAppearances {
    counts: HashMap<MirTempId, usize>,
}

impl MirVisitor for TempAppearances {
    fn visit_place(&mut self, place: &MirPlace) {
        if let MirPlaceBase::Temp(temp) = place.base {
            *self.counts.entry(temp).or_default() += 1;
        }
        walk_place(self, place);
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(temp) = operand {
            *self.counts.entry(*temp).or_default() += 1;
        }
        walk_operand(self, operand);
    }
}

fn temp_base(place: &MirPlace) -> Option<MirTempId> {
    match place.base {
        MirPlaceBase::Temp(temp) => Some(temp),
        MirPlaceBase::Local(_) => None,
    }
}

fn element_read_temp(place: &MirPlace) -> Option<MirTempId> {
    match place.projections.as_slice() {
        [MirProjection::Index(_) | MirProjection::ProvenIndex(_)] => temp_base(place),
        _ => None,
    }
}

/// Identify stepped cursor temps whose only uses are the walk's `Length`, element
/// reads (`temp[i]`), and optional trailing settlement `TryCall`.
pub(crate) fn stepped_walk_temps(function: &MirFunction) -> HashMap<MirTempId, DefId> {
    let mut candidates: HashMap<MirTempId, (DefId, usize)> = HashMap::new();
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
        return HashMap::new();
    }

    let mut allowed: HashMap<MirTempId, usize> = HashMap::new();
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
                    radix_mir::MirValueKind::Operand(MirOperand::Place(place)) => {
                        element_read_temp(place)
                    }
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
        counts: HashMap::new(),
    };
    for block in &function.blocks {
        for stmt in &block.statements {
            appearances.visit_stmt(stmt);
        }
        appearances.visit_terminator(&block.terminator);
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

/// Compute the byte offset of argument `position` inside a producer env buffer
/// (word 0 holds `arena`).
fn env_offset(position: usize, context: &str) -> Result<i32, LowerError> {
    u32::try_from(position)
        .ok()
        .and_then(|pos| pos.checked_add(1))
        .and_then(|word| word.checked_mul(ENV_WORD_BYTES))
        .and_then(|offset| i32::try_from(offset).ok())
        .ok_or_else(|| refuse("stepped-cursor-too-many-args", context))
}

/// Map a `ValueRepr` to its `radix_abi::PROMOTE_KIND_*` discriminant.
pub(crate) fn promote_kind_for_repr(repr: &ValueRepr) -> i32 {
    match repr {
        ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Scalar(_) => {
            PROMOTE_KIND_PASSTHROUGH
        }
        ValueRepr::RuntimeArray(_) => PROMOTE_KIND_ARRAY,
        ValueRepr::Handle(kind) => match kind {
            HandleKind::Text | HandleKind::Ascii => PROMOTE_KIND_TEXT,
            HandleKind::Bytes => PROMOTE_KIND_BYTES,
            HandleKind::Value => PROMOTE_KIND_VALUE,
            HandleKind::Map => PROMOTE_KIND_MAP,
            HandleKind::Ledger => PROMOTE_KIND_LEDGER,
            HandleKind::Set => PROMOTE_KIND_SET,
            HandleKind::Regex => PROMOTE_KIND_REGEX,
            HandleKind::Match => PROMOTE_KIND_MATCH,
            HandleKind::Channel
            | HandleKind::BoxedStruct(_)
            | HandleKind::BoxedEnum(_)
            | HandleKind::Closure
            | HandleKind::ClosureEnv
            | HandleKind::SharedCell
            | HandleKind::Inf
            | HandleKind::Decimal
            | HandleKind::Rational
            | HandleKind::Complex
            | HandleKind::Interval
            | HandleKind::AtomicCell => PROMOTE_KIND_PASSTHROUGH,
        },
        ValueRepr::Physical(_) => PROMOTE_KIND_PASSTHROUGH,
    }
}

/// Resolve the unique generator `MirFunctionId` for `callee`.
fn resolve_unique_generator(
    callee: DefId,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    context: &str,
) -> Result<MirFunctionId, LowerError> {
    let Some(matches) = def_index.get(&callee) else {
        return Err(refuse("unknown-generator", context));
    };
    let [id] = matches.as_slice() else {
        return Err(refuse("ambiguous-generator", context));
    };
    let sig = fn_map.get(id).ok_or(LowerError::UnknownFunction(*id))?;
    if !sig.is_generator {
        return Err(refuse("cursor-stream-non-generator", context));
    }
    Ok(*id)
}

// ---------------------------------------------------------------------------
// Entry/exit lifecycle hooks on `FnLowerer`
// ---------------------------------------------------------------------------

impl FnLowerer<'_> {
    fn require_arena_val(&self) -> Result<ValId, LowerError> {
        self.arena_val
            .ok_or_else(|| refuse("missing-arena-param", &self.name))
    }

    /// Emit entry lifecycle hooks: call-depth enter, child arena enter,
    /// stepped-cursor zero init, and local `atomic<T>` backing slot setup.
    pub(crate) fn emit_lifecycle_prologue(
        &mut self,
        func: &MirFunction,
        cursor: &mut BlockCursor,
    ) -> Result<(), LowerError> {
        if self.thread_arena && self.lifecycle.is_recursive {
            let import = self.imports.call_enter();
            let arena = self.require_arena_val()?;
            cursor.insts.push(Inst {
                results: vec![],
                op: Op::CallImport {
                    import,
                    args: vec![arena],
                },
            });
        }

        if self.thread_arena && func.is_arena {
            let import = self.imports.arena_enter();
            let arena = self.require_arena_val()?;
            let prev = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(prev, Ty::Ptr)],
                op: Op::CallImport {
                    import,
                    args: vec![arena],
                },
            });
            let slot = self.alloc_slot(Ty::Ptr);
            self.store_slot(&mut cursor.insts, slot, prev);
            self.lifecycle.arena_prev_slot = Some(slot);
        }

        // Allocate backing storage for non-parameter `atomic<T>` locals so they
        // have stable addressable memory passed directly to `Op::Atomic`.
        let param_locals: HashSet<_> = func.params.iter().map(|p| p.local).collect();
        for local in &func.locals {
            if param_locals.contains(&local.id) {
                continue;
            }
            let Some(peeled) = peel_aliases(self.mir_ctx, local.ty.semantic_id()) else {
                continue;
            };
            let Type::Atomic(elem_id) = *self.types.get(peeled) else {
                continue;
            };
            let elem_info = classify_scalar_type(self.types, elem_id, &self.name)?;
            let size = elem_info.ty.byte_size(CANONICAL_PTR_BYTES);
            let align = size;
            let backing = self.alloc_layout_slot(size, align);
            let zero = self.emit_const(&mut cursor.insts, zero_constant(elem_info.ty));
            let addr = self.emit_stack_addr(&mut cursor.insts, backing);
            cursor.insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr,
                    offset: 0,
                    val: zero,
                    flags: MemFlags::natural(),
                },
            });
            if let Some(LocalStorage::Handle { slot, .. }) =
                self.local_storage.get(&local.id).cloned()
            {
                self.store_slot(&mut cursor.insts, slot, addr);
            }
        }

        // Declare zero-initialized state slots for every lazy stepped cursor walk.
        let walks = stepped_walk_temps(func);
        for (temp, callee) in walks {
            let gen_id = resolve_unique_generator(callee, self.def_index, self.fn_map, &self.name)?;
            let gen_sig = self
                .fn_map
                .get(&gen_id)
                .ok_or(LowerError::UnknownFunction(gen_id))?
                .clone();
            if gen_sig.has_closure_env {
                return Err(refuse("stepped-capturing-generator", &self.name));
            }
            let carried_count = gen_sig
                .param_reprs
                .iter()
                .filter(|r| !matches!(r, ValueRepr::Void | ValueRepr::Nil))
                .count();
            let env_words = u32::try_from(carried_count)
                .ok()
                .and_then(|c| c.checked_add(2))
                .and_then(|w| w.checked_mul(ENV_WORD_BYTES))
                .ok_or_else(|| refuse("stepped-cursor-too-many-args", &self.name))?;
            let error_offset = env_offset(carried_count, &self.name)?;

            let handle = self.alloc_slot(Ty::I64);
            let pulled = self.alloc_slot(Ty::I64);
            let pending = self.alloc_slot(Ty::I8);
            let current = self.alloc_slot(Ty::I64);
            let failed = self.alloc_slot(Ty::I8);
            let error_bits = self.alloc_slot(Ty::I64);
            let env_slot = self.alloc_layout_slot(env_words, ENV_WORD_BYTES);
            let out_cell = self.alloc_layout_slot(8, 8);

            let zero64 = self.emit_const(&mut cursor.insts, Constant::I64(0));
            let zero8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
            self.store_slot(&mut cursor.insts, handle, zero64);
            self.store_slot(&mut cursor.insts, pulled, zero64);
            self.store_slot(&mut cursor.insts, pending, zero8);
            self.store_slot(&mut cursor.insts, current, zero64);
            self.store_slot(&mut cursor.insts, failed, zero8);
            self.store_slot(&mut cursor.insts, error_bits, zero64);

            self.lifecycle.stepped.insert(
                temp,
                SteppedCursorState {
                    handle,
                    pulled,
                    pending,
                    current,
                    failed,
                    error_bits,
                    env_slot,
                    out_cell,
                    error_offset,
                    elem_repr: gen_sig.ret_repr,
                    error_repr: gen_sig.err_repr,
                },
            );
        }

        Ok(())
    }

    /// Detach child arena if active; returns the detached child pointer `ValId`.
    pub(crate) fn emit_arena_detach(
        &mut self,
        insts: &mut Vec<Inst>,
    ) -> Result<Option<ValId>, LowerError> {
        let Some(prev_slot) = self.lifecycle.arena_prev_slot else {
            return Ok(None);
        };
        let arena = self.require_arena_val()?;
        let prev = self.load_slot(insts, prev_slot, Ty::Ptr);
        let import = self.imports.arena_detach();
        let child = self.alloc_val();
        insts.push(Inst {
            results: vec![(child, Ty::Ptr)],
            op: Op::CallImport {
                import,
                args: vec![arena, prev],
            },
        });
        Ok(Some(child))
    }

    /// Return `true` when `repr` carries or contains a heap pointer that must be
    /// promoted out of a detached child arena before release.
    pub(crate) fn repr_needs_arena_promote(repr: &ValueRepr) -> bool {
        match repr {
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Scalar(_) => false,
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => true,
            ValueRepr::Physical(layout) => Self::physical_needs_arena_promote(layout),
        }
    }

    fn physical_needs_arena_promote(layout: &PhysicalLayout) -> bool {
        match &layout.kind {
            AggregateLayoutKind::WideLimbs { .. } => false,
            AggregateLayoutKind::Record(fields) | AggregateLayoutKind::Struct { fields, .. } => {
                fields
                    .iter()
                    .any(|f| Self::repr_needs_arena_promote(&f.repr))
            }
            AggregateLayoutKind::Tuple(members) => members
                .iter()
                .any(|m| Self::repr_needs_arena_promote(&m.repr)),
            AggregateLayoutKind::BoundedArray { elem, .. } => Self::repr_needs_arena_promote(elem),
            AggregateLayoutKind::Option { payload, .. } => Self::repr_needs_arena_promote(payload),
            AggregateLayoutKind::Enum { variants, .. } => variants.iter().any(|v| {
                v.fields
                    .iter()
                    .any(|f| Self::repr_needs_arena_promote(&f.repr))
            }),
            AggregateLayoutKind::Union { members, .. } => members
                .iter()
                .any(|m| Self::repr_needs_arena_promote(&m.repr)),
        }
    }

    /// Promote a returning pointer `ValId` out of detached `child` into the parent arena.
    ///
    /// Refuses handle kinds whose runtime representation cannot be safely promoted out
    /// of a child arena instead of returning a dangling pointer.
    pub(crate) fn emit_arena_promote_ptr(
        &mut self,
        insts: &mut Vec<Inst>,
        child: ValId,
        ptr: ValId,
        repr: &ValueRepr,
    ) -> Result<ValId, LowerError> {
        let kind = promote_kind_for_repr(repr);
        if kind == PROMOTE_KIND_PASSTHROUGH {
            if matches!(repr, ValueRepr::Handle(_)) {
                return Err(refuse("arena-non-promotable-return", &self.name));
            }
            return Ok(ptr);
        }
        let arena = self.require_arena_val()?;
        let bits = self.emit_convert(insts, ConvertOp::Bitcast, ptr, Ty::I64);
        let kind_val = self.emit_const(insts, Constant::I32(kind));
        let import = self.imports.arena_promote();
        let promoted_bits = self.alloc_val();
        insts.push(Inst {
            results: vec![(promoted_bits, Ty::I64)],
            op: Op::CallImport {
                import,
                args: vec![arena, child, kind_val, bits],
            },
        });
        Ok(self.emit_convert(insts, ConvertOp::Bitcast, promoted_bits, Ty::Ptr))
    }

    /// Recursively promote all heap-pointer fields inside a `PhysicalLayout` residing
    /// at `base_addr` (already copied into the parent `out_ptr` slot) out of detached `child`.
    pub(crate) fn emit_arena_promote_physical_in_place(
        &mut self,
        child: ValId,
        base_addr: ValId,
        layout: &PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if !Self::physical_needs_arena_promote(layout) {
            return Ok(());
        }
        match &layout.kind {
            AggregateLayoutKind::WideLimbs { .. } => Ok(()),
            AggregateLayoutKind::Record(fields) | AggregateLayoutKind::Struct { fields, .. } => {
                for field in fields {
                    self.emit_arena_promote_field(
                        child,
                        base_addr,
                        field.offset,
                        &field.repr,
                        cursor,
                        completed,
                    )?;
                }
                Ok(())
            }
            AggregateLayoutKind::Tuple(members) => {
                for member in members {
                    self.emit_arena_promote_field(
                        child,
                        base_addr,
                        member.offset,
                        &member.repr,
                        cursor,
                        completed,
                    )?;
                }
                Ok(())
            }
            AggregateLayoutKind::BoundedArray {
                elem,
                elem_stride,
                data_offset,
                ..
            } => {
                if !Self::repr_needs_arena_promote(elem) {
                    return Ok(());
                }
                let len = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(len, Ty::I64)],
                    op: Op::Load {
                        addr: base_addr,
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                });
                let hdr_bb = self.alloc_block();
                let body_bb = self.alloc_block();
                let done_bb = self.alloc_block();
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let entry_bb = cursor.cur_bb_id;
                let entry_params = std::mem::take(&mut cursor.cur_bb_params);
                let entry_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: entry_bb,
                    hint: BlockHint::Normal,
                    params: entry_params,
                    insts: entry_insts,
                    term: Term::Jump {
                        target: hdr_bb,
                        args: vec![zero],
                    },
                });

                let idx = self.alloc_val();
                let mut hdr_insts = Vec::new();
                let cond = self.emit_cmp(&mut hdr_insts, CmpOp::SLt, idx, len);
                completed.push(Block {
                    id: hdr_bb,
                    hint: BlockHint::Normal,
                    params: vec![(idx, Ty::I64)],
                    insts: hdr_insts,
                    term: Term::Branch {
                        cond,
                        then_bb: body_bb,
                        then_args: vec![],
                        else_bb: done_bb,
                        else_args: vec![],
                    },
                });

                let mut body_cursor = BlockCursor {
                    cur_bb_id: body_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                let stride = self.emit_const(
                    &mut body_cursor.insts,
                    Constant::I64(i64::from(*elem_stride)),
                );
                let data_off = self.emit_const(
                    &mut body_cursor.insts,
                    Constant::I64(i64::from(*data_offset)),
                );
                let mul = self.alloc_val();
                body_cursor.insts.push(Inst {
                    results: vec![(mul, Ty::I64)],
                    op: Op::IntBin {
                        op: radix_lir::IntBinOp::Mul,
                        lhs: idx,
                        rhs: stride,
                    },
                });
                let total_off = self.alloc_val();
                body_cursor.insts.push(Inst {
                    results: vec![(total_off, Ty::I64)],
                    op: Op::IntBin {
                        op: radix_lir::IntBinOp::Add,
                        lhs: mul,
                        rhs: data_off,
                    },
                });
                let elem_addr = self.alloc_val();
                body_cursor.insts.push(Inst {
                    results: vec![(elem_addr, Ty::Ptr)],
                    op: Op::PtrAdd {
                        base: base_addr,
                        offset: total_off,
                    },
                });
                self.emit_arena_promote_field(
                    child,
                    elem_addr,
                    0,
                    elem,
                    &mut body_cursor,
                    completed,
                )?;
                let one = self.emit_const(&mut body_cursor.insts, Constant::I64(1));
                let next_idx = self.alloc_val();
                body_cursor.insts.push(Inst {
                    results: vec![(next_idx, Ty::I64)],
                    op: Op::IntBin {
                        op: radix_lir::IntBinOp::Add,
                        lhs: idx,
                        rhs: one,
                    },
                });
                completed.push(Block {
                    id: body_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: body_cursor.cur_bb_params,
                    insts: body_cursor.insts,
                    term: Term::Jump {
                        target: hdr_bb,
                        args: vec![next_idx],
                    },
                });

                cursor.cur_bb_id = done_bb;
                cursor.cur_bb_params = Vec::new();
                cursor.insts = Vec::new();
                Ok(())
            }
            AggregateLayoutKind::Option {
                payload,
                payload_offset,
                ..
            } => {
                if !Self::repr_needs_arena_promote(payload) {
                    return Ok(());
                }
                let tag = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag, Ty::I8)],
                    op: Op::Load {
                        addr: base_addr,
                        offset: 0,
                        ty: Ty::I8,
                        flags: MemFlags::natural(),
                    },
                });
                let z = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, z);
                let some_bb = self.alloc_block();
                let join_bb = self.alloc_block();
                let prev_bb = cursor.cur_bb_id;
                let prev_params = std::mem::take(&mut cursor.cur_bb_params);
                let prev_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: prev_bb,
                    hint: BlockHint::Normal,
                    params: prev_params,
                    insts: prev_insts,
                    term: Term::Branch {
                        cond: present,
                        then_bb: some_bb,
                        then_args: vec![],
                        else_bb: join_bb,
                        else_args: vec![],
                    },
                });
                let mut some_cursor = BlockCursor {
                    cur_bb_id: some_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                self.emit_arena_promote_field(
                    child,
                    base_addr,
                    *payload_offset,
                    payload,
                    &mut some_cursor,
                    completed,
                )?;
                completed.push(Block {
                    id: some_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: some_cursor.cur_bb_params,
                    insts: some_cursor.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![],
                    },
                });
                cursor.cur_bb_id = join_bb;
                cursor.cur_bb_params = Vec::new();
                cursor.insts = Vec::new();
                Ok(())
            }
            AggregateLayoutKind::Enum {
                payload_offset,
                variants,
                ..
            } => {
                let tag = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag, Ty::I32)],
                    op: Op::Load {
                        addr: base_addr,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                });
                let join_bb = self.alloc_block();
                let mut cases = Vec::new();
                let mut var_cursors = Vec::new();
                for (idx, variant) in variants.iter().enumerate() {
                    if !variant
                        .fields
                        .iter()
                        .any(|f| Self::repr_needs_arena_promote(&f.repr))
                    {
                        continue;
                    }
                    let bb = self.alloc_block();
                    cases.push(radix_lir::SwitchCase {
                        value: i64::try_from(idx).unwrap_or(0),
                        target: bb,
                        args: vec![],
                    });
                    var_cursors.push((bb, variant));
                }
                if cases.is_empty() {
                    return Ok(());
                }
                let prev_bb = cursor.cur_bb_id;
                let prev_params = std::mem::take(&mut cursor.cur_bb_params);
                let prev_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: prev_bb,
                    hint: BlockHint::Normal,
                    params: prev_params,
                    insts: prev_insts,
                    term: Term::Switch {
                        val: tag,
                        cases,
                        default_bb: join_bb,
                        default_args: vec![],
                    },
                });
                for (bb, variant) in var_cursors {
                    let mut v_cursor = BlockCursor {
                        cur_bb_id: bb,
                        cur_bb_params: vec![],
                        insts: vec![],
                        block_vals: cursor.block_vals.clone(),
                    };
                    for field in &variant.fields {
                        let off = payload_offset.saturating_add(field.offset);
                        self.emit_arena_promote_field(
                            child,
                            base_addr,
                            off,
                            &field.repr,
                            &mut v_cursor,
                            completed,
                        )?;
                    }
                    completed.push(Block {
                        id: v_cursor.cur_bb_id,
                        hint: BlockHint::Normal,
                        params: v_cursor.cur_bb_params,
                        insts: v_cursor.insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![],
                        },
                    });
                }
                cursor.cur_bb_id = join_bb;
                cursor.cur_bb_params = Vec::new();
                cursor.insts = Vec::new();
                Ok(())
            }
            AggregateLayoutKind::Union {
                payload_offset,
                members,
            } => {
                let tag = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag, Ty::I32)],
                    op: Op::Load {
                        addr: base_addr,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                });
                let join_bb = self.alloc_block();
                let mut cases = Vec::new();
                let mut mem_cursors = Vec::new();
                for (idx, member) in members.iter().enumerate() {
                    if !Self::repr_needs_arena_promote(&member.repr) {
                        continue;
                    }
                    let bb = self.alloc_block();
                    cases.push(radix_lir::SwitchCase {
                        value: i64::try_from(idx).unwrap_or(0),
                        target: bb,
                        args: vec![],
                    });
                    mem_cursors.push((bb, member));
                }
                if cases.is_empty() {
                    return Ok(());
                }
                let prev_bb = cursor.cur_bb_id;
                let prev_params = std::mem::take(&mut cursor.cur_bb_params);
                let prev_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: prev_bb,
                    hint: BlockHint::Normal,
                    params: prev_params,
                    insts: prev_insts,
                    term: Term::Switch {
                        val: tag,
                        cases,
                        default_bb: join_bb,
                        default_args: vec![],
                    },
                });
                for (bb, member) in mem_cursors {
                    let mut m_cursor = BlockCursor {
                        cur_bb_id: bb,
                        cur_bb_params: vec![],
                        insts: vec![],
                        block_vals: cursor.block_vals.clone(),
                    };
                    self.emit_arena_promote_field(
                        child,
                        base_addr,
                        *payload_offset,
                        &member.repr,
                        &mut m_cursor,
                        completed,
                    )?;
                    completed.push(Block {
                        id: m_cursor.cur_bb_id,
                        hint: BlockHint::Normal,
                        params: m_cursor.cur_bb_params,
                        insts: m_cursor.insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![],
                        },
                    });
                }
                cursor.cur_bb_id = join_bb;
                cursor.cur_bb_params = Vec::new();
                cursor.insts = Vec::new();
                Ok(())
            }
        }
    }

    fn emit_arena_promote_field(
        &mut self,
        child: ValId,
        base_addr: ValId,
        offset: u32,
        repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if !Self::repr_needs_arena_promote(repr) {
            return Ok(());
        }
        let off = i32::try_from(offset).unwrap_or(0);
        match repr {
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                let raw_ptr = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(raw_ptr, Ty::Ptr)],
                    op: Op::Load {
                        addr: base_addr,
                        offset: off,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                let promoted =
                    self.emit_arena_promote_ptr(&mut cursor.insts, child, raw_ptr, repr)?;
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: base_addr,
                        offset: off,
                        val: promoted,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            ValueRepr::Physical(inner) => {
                let field_addr = if offset == 0 {
                    base_addr
                } else {
                    let off_v =
                        self.emit_const(&mut cursor.insts, Constant::I64(i64::from(offset)));
                    let addr = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(addr, Ty::Ptr)],
                        op: Op::PtrAdd {
                            base: base_addr,
                            offset: off_v,
                        },
                    });
                    addr
                };
                self.emit_arena_promote_physical_in_place(
                    child, field_addr, inner, cursor, completed,
                )
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Scalar(_) => Ok(()),
        }
    }

    /// Release a detached child arena back to the root arena's pool.
    pub(crate) fn emit_arena_release(
        &mut self,
        insts: &mut Vec<Inst>,
        child: ValId,
    ) -> Result<(), LowerError> {
        let arena = self.require_arena_val()?;
        let import = self.imports.arena_release();
        insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import,
                args: vec![arena, child],
            },
        });
        Ok(())
    }

    /// Cancel all live stepped producer handles owned by this function.
    pub(crate) fn emit_finish_stepped_cursors(
        &mut self,
        insts: &mut Vec<Inst>,
    ) -> Result<(), LowerError> {
        if self.lifecycle.stepped.is_empty() || !self.thread_arena {
            return Ok(());
        }
        let handles: Vec<SlotId> = self.lifecycle.stepped.values().map(|s| s.handle).collect();
        let arena = self.require_arena_val()?;
        let import = self.imports.producer_finish();
        for handle_slot in handles {
            let live = self.load_slot(insts, handle_slot, Ty::I64);
            insts.push(Inst {
                results: vec![],
                op: Op::CallImport {
                    import,
                    args: vec![arena, live],
                },
            });
        }
        Ok(())
    }

    /// Emit `call_leave` if this function emitted `call_enter` on entry.
    pub(crate) fn emit_call_leave(&mut self, insts: &mut Vec<Inst>) -> Result<(), LowerError> {
        if !self.thread_arena || !self.lifecycle.is_recursive {
            return Ok(());
        }
        let arena = self.require_arena_val()?;
        let import = self.imports.call_leave();
        insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import,
                args: vec![arena],
            },
        });
        Ok(())
    }

    /// Close frame lifecycle (finish stepped cursors, release child arena, leave call depth)
    /// without promoting any return payload. Used by generator cancellation and normal returns.
    pub(crate) fn emit_lifecycle_epilogue_finish(
        &mut self,
        insts: &mut Vec<Inst>,
        child: Option<ValId>,
    ) -> Result<(), LowerError> {
        self.emit_finish_stepped_cursors(insts)?;
        if let Some(child) = child {
            self.emit_arena_release(insts, child)?;
        }
        self.emit_call_leave(insts)
    }

    // -----------------------------------------------------------------------
    // Element bits encoding / decoding for generator yield & producer cells
    // -----------------------------------------------------------------------

    fn encode_to_i64(
        &mut self,
        val: &LoweredValue,
        repr: &ValueRepr,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match (val, repr) {
            (LoweredValue::Void | LoweredValue::Nil, _) | (_, ValueRepr::Void | ValueRepr::Nil) => {
                Ok(self.emit_const(insts, Constant::I64(0)))
            }
            (LoweredValue::Scalar(v, info), _) => match info.ty {
                Ty::I64 => Ok(*v),
                Ty::I8 | Ty::I16 | Ty::I32 => {
                    let conv = if info.is_signed_int() {
                        ConvertOp::SExt
                    } else {
                        ConvertOp::ZExt
                    };
                    Ok(self.emit_convert(insts, conv, *v, Ty::I64))
                }
                Ty::F64 => Ok(self.emit_convert(insts, ConvertOp::Bitcast, *v, Ty::I64)),
                Ty::F32 => {
                    let i32v = self.emit_convert(insts, ConvertOp::Bitcast, *v, Ty::I32);
                    Ok(self.emit_convert(insts, ConvertOp::ZExt, i32v, Ty::I64))
                }
                Ty::I128 => {
                    if !self.thread_arena {
                        return Err(refuse("producer-i128-without-arena", &self.name));
                    }
                    let arena = self.require_arena_val()?;
                    let sz = self.emit_const(insts, Constant::I64(16));
                    let al = self.emit_const(insts, Constant::I64(16));
                    let alloc = self.imports.arena_alloc();
                    let ptr = self.alloc_val();
                    insts.push(Inst {
                        results: vec![(ptr, Ty::Ptr)],
                        op: Op::CallImport {
                            import: alloc,
                            args: vec![arena, sz, al],
                        },
                    });
                    insts.push(Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ptr,
                            offset: 0,
                            val: *v,
                            flags: MemFlags::natural(),
                        },
                    });
                    Ok(self.emit_convert(insts, ConvertOp::Bitcast, ptr, Ty::I64))
                }
                Ty::Ptr => Ok(self.emit_convert(insts, ConvertOp::Bitcast, *v, Ty::I64)),
                Ty::V128(_) => Err(refuse("producer-v128-element", &self.name)),
            },
            (LoweredValue::RuntimeArray { handle }, _) => {
                Ok(self.emit_convert(insts, ConvertOp::Bitcast, *handle, Ty::I64))
            }
            (LoweredValue::Handle { ptr, .. }, _) => {
                Ok(self.emit_convert(insts, ConvertOp::Bitcast, *ptr, Ty::I64))
            }
            (LoweredValue::Physical { addr, layout, .. }, _) => {
                if !self.thread_arena {
                    return Err(refuse("producer-physical-without-arena", &self.name));
                }
                let arena = self.require_arena_val()?;
                let sz = self.emit_const(insts, Constant::I64(i64::from(layout.size.max(1))));
                let al = self.emit_const(insts, Constant::I64(i64::from(layout.align.max(1))));
                let alloc = self.imports.arena_alloc();
                let dst = self.alloc_val();
                insts.push(Inst {
                    results: vec![(dst, Ty::Ptr)],
                    op: Op::CallImport {
                        import: alloc,
                        args: vec![arena, sz, al],
                    },
                });
                self.emit_mem_copy(insts, dst, *addr, layout.size);
                Ok(self.emit_convert(insts, ConvertOp::Bitcast, dst, Ty::I64))
            }
        }
    }

    fn decode_from_i64(
        &mut self,
        bits: ValId,
        repr: &ValueRepr,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        match repr {
            ValueRepr::Void => Ok(LoweredValue::Void),
            ValueRepr::Nil => Ok(LoweredValue::Nil),
            ValueRepr::Never => Err(refuse("producer-never-element", &self.name)),
            ValueRepr::Scalar(info) => {
                let val = match info.ty {
                    Ty::I64 => bits,
                    Ty::I8 | Ty::I16 | Ty::I32 => {
                        self.emit_convert(insts, ConvertOp::Trunc, bits, info.ty)
                    }
                    Ty::F64 => self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::F64),
                    Ty::F32 => {
                        let i32v = self.emit_convert(insts, ConvertOp::Trunc, bits, Ty::I32);
                        self.emit_convert(insts, ConvertOp::Bitcast, i32v, Ty::F32)
                    }
                    Ty::I128 => {
                        let ptr = self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::Ptr);
                        let out = self.alloc_val();
                        insts.push(Inst {
                            results: vec![(out, Ty::I128)],
                            op: Op::Load {
                                addr: ptr,
                                offset: 0,
                                ty: Ty::I128,
                                flags: MemFlags::natural(),
                            },
                        });
                        out
                    }
                    Ty::Ptr => self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::Ptr),
                    Ty::V128(_) => return Err(refuse("producer-v128-element", &self.name)),
                };
                Ok(LoweredValue::Scalar(val, *info))
            }
            ValueRepr::RuntimeArray(_) => {
                let handle = self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::Ptr);
                Ok(LoweredValue::RuntimeArray { handle })
            }
            ValueRepr::Handle(kind) => {
                let ptr = self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::Ptr);
                Ok(LoweredValue::Handle { ptr, kind: *kind })
            }
            ValueRepr::Physical(layout) => {
                let addr = self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::Ptr);
                Ok(LoweredValue::Physical {
                    addr,
                    layout: layout.clone(),
                    base_place: None,
                })
            }
        }
    }

    // -----------------------------------------------------------------------
    // Eligibility scopes (`MirIntrinsic::EligibilityScope`)
    // -----------------------------------------------------------------------

    pub(crate) fn lower_eligibility_scope(
        &mut self,
        op: MirEligibilityScopeOp,
        cursor: &mut BlockCursor,
    ) -> Result<(), LowerError> {
        if !self.thread_arena {
            return Ok(());
        }
        let arena = self.require_arena_val()?;
        let import = match op {
            MirEligibilityScopeOp::Enter => self.imports.eligibility_enter(),
            MirEligibilityScopeOp::Exit => self.imports.eligibility_exit(),
        };
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import,
                args: vec![arena],
            },
        });
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Generator `cede` / `yield` (`MirIntrinsic::Suspend`)
    // -----------------------------------------------------------------------

    pub(crate) fn lower_suspend(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(refuse("runtime-call-suspend", &self.name));
        };
        let item = self.lower_typed_operand(arg, cursor, completed, None)?;

        // Non-generator `cede` passes the resolved payload straight through.
        let Some(collector_slot) = self.lifecycle.collector_slot else {
            if let Some(dest_place) = destination {
                let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                self.write_resolved_place(dest, item, cursor, completed)?;
            }
            return Ok(());
        };

        let yield_repr = self
            .lifecycle
            .generator_ret_repr
            .clone()
            .ok_or_else(|| refuse("generator-missing-yield-repr", &self.name))?;
        let bits = self.encode_to_i64(&item, &yield_repr, &mut cursor.insts)?;
        let arena = self.require_arena_val()?;
        let collector = self.load_slot(&mut cursor.insts, collector_slot, Ty::Ptr);
        let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        let is_eager = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, collector, null_ptr);

        let eager_bb = self.alloc_block();
        let lazy_bb = self.alloc_block();
        let cancel_bb = self.alloc_block();
        let after_bb = self.alloc_block();

        let entry_bb = cursor.cur_bb_id;
        let entry_params = std::mem::take(&mut cursor.cur_bb_params);
        let entry_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: entry_bb,
            hint: BlockHint::Normal,
            params: entry_params,
            insts: entry_insts,
            term: Term::Branch {
                cond: is_eager,
                then_bb: eager_bb,
                then_args: vec![],
                else_bb: lazy_bb,
                else_args: vec![],
            },
        });

        // Eager collector path: push yielded bits onto the caller's RtArray.
        let mut eager_insts = Vec::new();
        let push_import = self.imports.array_push();
        let updated_col = self.alloc_val();
        eager_insts.push(Inst {
            results: vec![(updated_col, Ty::Ptr)],
            op: Op::CallImport {
                import: push_import,
                args: vec![arena, collector, bits],
            },
        });
        self.store_slot(&mut eager_insts, collector_slot, updated_col);
        completed.push(Block {
            id: eager_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: eager_insts,
            term: Term::Jump {
                target: after_bb,
                args: vec![],
            },
        });

        // Lazy producer path: hand bits to runtime yield; exit cleanly on cancel.
        let mut lazy_insts = Vec::new();
        let yield_import = self.imports.producer_yield();
        let status = self.alloc_val();
        lazy_insts.push(Inst {
            results: vec![(status, Ty::I8)],
            op: Op::CallImport {
                import: yield_import,
                args: vec![arena, bits],
            },
        });
        let resumed_val = self.emit_const(&mut lazy_insts, Constant::I8(YIELD_RESUMED));
        let resumed = self.emit_cmp(&mut lazy_insts, CmpOp::Eq, status, resumed_val);
        completed.push(Block {
            id: lazy_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: lazy_insts,
            term: Term::Branch {
                cond: resumed,
                then_bb: after_bb,
                then_args: vec![],
                else_bb: cancel_bb,
                else_args: vec![],
            },
        });

        // Clean cancellation exit (no further producer effects run).
        let mut cancel_insts = Vec::new();
        let child = self.emit_arena_detach(&mut cancel_insts)?;
        self.emit_lifecycle_epilogue_finish(&mut cancel_insts, child)?;
        let mut cancel_ret_vals = Vec::new();
        if self.lifecycle.is_generator && self.err_ptr.is_none() {
            // If failable generator with register error return, emit ok tag + zero err.
            let has_err = self.sig_has_error_return_flag();
            if has_err.0 {
                if let Some(err_ty) = has_err.1 {
                    let z = self.emit_const(&mut cancel_insts, zero_constant(err_ty));
                    cancel_ret_vals.push(z);
                }
                let ok_tag = self.emit_const(&mut cancel_insts, Constant::I8(0));
                cancel_ret_vals.push(ok_tag);
            }
        } else if self.sig_has_error_return_flag().0 {
            let ok_tag = self.emit_const(&mut cancel_insts, Constant::I8(0));
            cancel_ret_vals.push(ok_tag);
        }
        completed.push(Block {
            id: cancel_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: cancel_insts,
            term: Term::Return {
                vals: cancel_ret_vals,
            },
        });

        cursor.cur_bb_id = after_bb;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        if let Some(dest_place) = destination {
            let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
            self.write_resolved_place(dest, item, cursor, completed)?;
        }
        Ok(())
    }

    /// Helper: returns `(is_failable, register_error_ty)` for the enclosing function.
    fn sig_has_error_return_flag(&self) -> (bool, Option<Ty>) {
        // Set when lowering generator functions via `collector_slot`.
        (self.lifecycle_err_flag(), self.lifecycle_err_reg_ty())
    }

    fn lifecycle_err_flag(&self) -> bool {
        self.lifecycle_has_error
    }

    fn lifecycle_err_reg_ty(&self) -> Option<Ty> {
        self.lifecycle_err_reg_ty
    }

    // -----------------------------------------------------------------------
    // CursorStream (eager collection and lazy stepped producer start)
    // -----------------------------------------------------------------------

    pub(crate) fn lower_cursor_stream(
        &mut self,
        destination: &Option<MirPlace>,
        stream: &MirCursorStream,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(dest_place) = destination else {
            return Err(refuse("cursor-stream-no-dest", &self.name));
        };
        if !self.thread_arena {
            return Err(refuse("cursor-stream-without-arena", &self.name));
        }

        let gen_id =
            resolve_unique_generator(stream.callee, self.def_index, self.fn_map, &self.name)?;
        let gen_sig = self
            .fn_map
            .get(&gen_id)
            .ok_or(LowerError::UnknownFunction(gen_id))?
            .clone();

        if stream.stepped
            && dest_place.projections.is_empty()
            && let MirPlaceBase::Temp(temp) = dest_place.base
            && let Some(state) = self.lifecycle.stepped.get(&temp).cloned()
        {
            return self
                .lower_stepped_cursor_start(gen_id, &gen_sig, &state, args, cursor, completed);
        }

        // Eager cursor materialization.
        if gen_sig.err_repr.is_some() {
            return Err(refuse("failable-generator-eager", &self.name));
        }
        let arena = self.require_arena_val()?;
        let elem_kind = i32::try_from(repr_abi_value_kind(&gen_sig.ret_repr)).unwrap_or(0);
        let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(elem_kind));
        let array_new = self.imports.array_new();
        let list = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(list, Ty::Ptr)],
            op: Op::CallImport {
                import: array_new,
                args: vec![arena, kind_val],
            },
        });

        let mut lir_args = vec![arena, list];
        for (arg, param_repr) in args.iter().zip(&gen_sig.param_reprs) {
            let val = self.lower_typed_operand(arg, cursor, completed, Some(param_repr))?;
            let coerced = self.coerce_to_repr(val, param_repr, cursor, completed)?;
            match coerced {
                LoweredValue::Void | LoweredValue::Nil => {}
                LoweredValue::Scalar(v, _) => lir_args.push(v),
                LoweredValue::RuntimeArray { handle } => lir_args.push(handle),
                LoweredValue::Handle { ptr, .. } => lir_args.push(ptr),
                LoweredValue::Physical { addr, .. } => lir_args.push(addr),
            }
        }
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Call {
                func: gen_sig.lir_id,
                args: lir_args,
            },
        });

        let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::RuntimeArray { handle: list },
            cursor,
            completed,
        )
    }

    fn lower_stepped_cursor_start(
        &mut self,
        gen_id: MirFunctionId,
        gen_sig: &FnSigInfo,
        state: &SteppedCursorState,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let arena = self.require_arena_val()?;
        let prev_handle = self.load_slot(&mut cursor.insts, state.handle, Ty::I64);
        let finish_import = self.imports.producer_finish();
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import: finish_import,
                args: vec![arena, prev_handle],
            },
        });

        let env = self.emit_stack_addr(&mut cursor.insts, state.env_slot);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: env,
                offset: 0,
                val: arena,
                flags: MemFlags::natural(),
            },
        });

        let mut position = 0usize;
        for (arg, param_repr) in args.iter().zip(&gen_sig.param_reprs) {
            if matches!(param_repr, ValueRepr::Void | ValueRepr::Nil) {
                continue;
            }
            let offset = env_offset(position, &self.name)?;
            let val = self.lower_typed_operand(arg, cursor, completed, Some(param_repr))?;
            let coerced = self.coerce_to_repr(val, param_repr, cursor, completed)?;
            let store_val = match coerced {
                LoweredValue::Scalar(v, _) => v,
                LoweredValue::RuntimeArray { handle } => handle,
                LoweredValue::Handle { ptr, .. } => ptr,
                LoweredValue::Physical { addr, .. } => addr,
                LoweredValue::Void | LoweredValue::Nil => {
                    continue;
                }
            };
            cursor.insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr: env,
                    offset,
                    val: store_val,
                    flags: MemFlags::natural(),
                },
            });
            position += 1;
        }

        let trampoline_id = self.get_or_register_producer_trampoline(gen_id);
        let body_ptr = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(body_ptr, Ty::Ptr)],
            op: Op::FuncAddr(trampoline_id),
        });

        let start_import = self.imports.producer_start();
        let started = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(started, Ty::I64)],
            op: Op::CallImport {
                import: start_import,
                args: vec![arena, body_ptr, env],
            },
        });

        // Fail closed if runtime returns 0 (no producer).
        let zero64 = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let ok = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, started, zero64);
        let trap_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        let prev_bb = cursor.cur_bb_id;
        let prev_params = std::mem::take(&mut cursor.cur_bb_params);
        let prev_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: prev_bb,
            hint: BlockHint::Normal,
            params: prev_params,
            insts: prev_insts,
            term: Term::Branch {
                cond: ok,
                then_bb: cont_bb,
                then_args: vec![],
                else_bb: trap_bb,
                else_args: vec![],
            },
        });
        completed.push(Block {
            id: trap_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: vec![],
            term: Term::Trap {
                kind: TrapKind::ProgramLogic,
                site: 0,
            },
        });

        cursor.cur_bb_id = cont_bb;
        let z64 = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let z8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        self.store_slot(&mut cursor.insts, state.handle, started);
        self.store_slot(&mut cursor.insts, state.pulled, z64);
        self.store_slot(&mut cursor.insts, state.pending, z8);
        self.store_slot(&mut cursor.insts, state.current, z64);
        self.store_slot(&mut cursor.insts, state.failed, z8);
        self.store_slot(&mut cursor.insts, state.error_bits, z64);
        Ok(())
    }

    fn get_or_register_producer_trampoline(&mut self, gen_id: MirFunctionId) -> FuncId {
        if let Some(&existing) = self.aux.producer_map.get(&gen_id) {
            return existing;
        }
        let id = FuncId(self.aux.next_func_id);
        self.aux.next_func_id += 1;
        self.aux.producer_map.insert(gen_id, id);
        self.aux.pending_producers.push(gen_id);
        id
    }

    /// Intercept `MirCollectionOp::Length` on a lazy stepped cursor temp.
    pub(crate) fn try_lower_stepped_length(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let ([MirOperand::Place(place)], Some(dest_place)) = (args, destination.as_ref()) else {
            return Ok(false);
        };
        if !place.projections.is_empty() {
            return Ok(false);
        }
        let Some(temp) = temp_base(place) else {
            return Ok(false);
        };
        let Some(state) = self.lifecycle.stepped.get(&temp).cloned() else {
            return Ok(false);
        };

        let pull_bb = self.alloc_block();
        let got_bb = self.alloc_block();
        let ended_bb = self.alloc_block();
        let errored_bb = self.alloc_block();
        let join_bb = self.alloc_block();

        let unread = self.load_slot(&mut cursor.insts, state.pending, Ty::I8);
        let z8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let has_pending = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, unread, z8);

        let entry_bb = cursor.cur_bb_id;
        let entry_params = std::mem::take(&mut cursor.cur_bb_params);
        let entry_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: entry_bb,
            hint: BlockHint::Normal,
            params: entry_params,
            insts: entry_insts,
            term: Term::Branch {
                cond: has_pending,
                then_bb: join_bb,
                then_args: vec![],
                else_bb: pull_bb,
                else_args: vec![],
            },
        });

        let mut pull_insts = Vec::new();
        let arena = self.require_arena_val()?;
        let live = self.load_slot(&mut pull_insts, state.handle, Ty::I64);
        let cell = self.emit_stack_addr(&mut pull_insts, state.out_cell);
        let next_import = self.imports.producer_next();
        let status = self.alloc_val();
        pull_insts.push(Inst {
            results: vec![(status, Ty::I8)],
            op: Op::CallImport {
                import: next_import,
                args: vec![arena, live, cell],
            },
        });
        let val_code = self.emit_const(&mut pull_insts, Constant::I8(NEXT_VALUE));
        let is_value = self.emit_cmp(&mut pull_insts, CmpOp::Eq, status, val_code);
        completed.push(Block {
            id: pull_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: pull_insts,
            term: Term::Branch {
                cond: is_value,
                then_bb: got_bb,
                then_args: vec![],
                else_bb: ended_bb,
                else_args: vec![],
            },
        });

        let mut got_insts = Vec::new();
        let bits = self.alloc_val();
        got_insts.push(Inst {
            results: vec![(bits, Ty::I64)],
            op: Op::Load {
                addr: cell,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        self.store_slot(&mut got_insts, state.current, bits);
        let count = self.load_slot(&mut got_insts, state.pulled, Ty::I64);
        let one64 = self.emit_const(&mut got_insts, Constant::I64(1));
        let next_count = self.alloc_val();
        got_insts.push(Inst {
            results: vec![(next_count, Ty::I64)],
            op: Op::IntBin {
                op: radix_lir::IntBinOp::Add,
                lhs: count,
                rhs: one64,
            },
        });
        self.store_slot(&mut got_insts, state.pulled, next_count);
        let one8 = self.emit_const(&mut got_insts, Constant::I8(1));
        self.store_slot(&mut got_insts, state.pending, one8);
        completed.push(Block {
            id: got_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: got_insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![],
            },
        });

        let mut ended_insts = Vec::new();
        let z64 = self.emit_const(&mut ended_insts, Constant::I64(0));
        self.store_slot(&mut ended_insts, state.handle, z64);
        let err_code = self.emit_const(&mut ended_insts, Constant::I8(NEXT_ERROR));
        let is_err = self.emit_cmp(&mut ended_insts, CmpOp::Eq, status, err_code);
        completed.push(Block {
            id: ended_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: ended_insts,
            term: Term::Branch {
                cond: is_err,
                then_bb: errored_bb,
                then_args: vec![],
                else_bb: join_bb,
                else_args: vec![],
            },
        });

        let mut err_insts = Vec::new();
        let env = self.emit_stack_addr(&mut err_insts, state.env_slot);
        let err_bits = self.alloc_val();
        err_insts.push(Inst {
            results: vec![(err_bits, Ty::I64)],
            op: Op::Load {
                addr: env,
                offset: state.error_offset,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        let one8_e = self.emit_const(&mut err_insts, Constant::I8(1));
        self.store_slot(&mut err_insts, state.failed, one8_e);
        self.store_slot(&mut err_insts, state.error_bits, err_bits);
        completed.push(Block {
            id: errored_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: err_insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![],
            },
        });

        cursor.cur_bb_id = join_bb;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        let length = self.load_slot(&mut cursor.insts, state.pulled, Ty::I64);
        let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Scalar(
                length,
                ScalarInfo {
                    ty: Ty::I64,
                    policy: crate::ScalarPolicy::TrappingSigned,
                    bit_width: 64,
                },
            ),
            cursor,
            completed,
        )?;
        Ok(true)
    }

    /// Intercept `temp[i]` reads on a lazy stepped cursor temp.
    pub(crate) fn try_lower_stepped_element(
        &mut self,
        place: &MirPlace,
        cursor: &mut BlockCursor,
    ) -> Result<Option<LoweredValue>, LowerError> {
        let Some(temp) = element_read_temp(place) else {
            return Ok(None);
        };
        let Some(state) = self.lifecycle.stepped.get(&temp).cloned() else {
            return Ok(None);
        };
        let z8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        self.store_slot(&mut cursor.insts, state.pending, z8);
        let bits = self.load_slot(&mut cursor.insts, state.current, Ty::I64);
        let val = self.decode_from_i64(bits, &state.elem_repr, &mut cursor.insts)?;
        Ok(Some(val))
    }

    /// Intercept trailing settlement `TryCall { callee: Value(temp), args: [] }`
    /// on a lazy stepped cursor temp.
    pub(crate) fn try_lower_stepped_settle(
        &mut self,
        operand: &MirOperand,
        args: &[MirOperand],
        ok_block: MirBlockId,
        error_place: &MirPlace,
        error_block: MirBlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<Term>, LowerError> {
        if !args.is_empty() {
            return Ok(None);
        }
        let temp = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => temp_base(place),
            MirOperand::Temp(temp) => Some(*temp),
            _ => None,
        };
        let Some(temp) = temp else {
            return Ok(None);
        };
        let Some(state) = self.lifecycle.stepped.get(&temp).cloned() else {
            return Ok(None);
        };
        let ok_target = self.resolve_block(ok_block)?;
        let err_target = self.resolve_block(error_block)?;

        let failed_val = self.load_slot(&mut cursor.insts, state.failed, Ty::I8);
        let z8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let is_failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, failed_val, z8);

        let err_bb = self.alloc_block();
        let mut err_cursor = BlockCursor {
            cur_bb_id: err_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let clear = self.emit_const(&mut err_cursor.insts, Constant::I8(0));
        self.store_slot(&mut err_cursor.insts, state.failed, clear);
        let err_repr = state
            .error_repr
            .as_ref()
            .ok_or_else(|| refuse("stepped-settle-without-error-ty", &self.name))?;
        let bits = self.load_slot(&mut err_cursor.insts, state.error_bits, Ty::I64);
        let err_val = self.decode_from_i64(bits, err_repr, &mut err_cursor.insts)?;
        let dest = self.resolve_place_typed(error_place, &mut err_cursor, completed)?;
        self.write_resolved_place(dest, err_val, &mut err_cursor, completed)?;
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

        Ok(Some(Term::Branch {
            cond: is_failed,
            then_bb: err_bb,
            then_args: vec![],
            else_bb: ok_target,
            else_args: vec![],
        }))
    }

    // -----------------------------------------------------------------------
    // Source-level atomics (`MirIntrinsic::Atomic` -> LIR `Op::Atomic`)
    // -----------------------------------------------------------------------

    pub(crate) fn lower_atomic(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirAtomicOp,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(receiver) = args.first() else {
            return Err(refuse("runtime-call-atomic", &self.name));
        };
        let recv_ty = self.atomic_operand_type_id(receiver)?;
        let elem_id = extract_atomic_element_type(self.mir_ctx, self.types, recv_ty)
            .ok_or_else(|| refuse("runtime-call-atomic", &self.name))?;
        let elem_info = classify_scalar_type(self.types, elem_id, &self.name)?;
        if !elem_info.ty.is_int() {
            return Err(refuse("atomic-non-int-element", &self.name));
        }

        let addr = self.lower_atomic_addr(receiver, cursor, completed)?;
        let ordering = Ordering::SeqCst;

        match op {
            MirAtomicOp::Load => {
                if args.len() != 1 {
                    return Err(refuse("runtime-call-atomic", &self.name));
                }
                let res = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(res, elem_info.ty)],
                    op: Op::Atomic {
                        op: AtomicOp::Load,
                        addr,
                        val: None,
                        expected: None,
                        ordering,
                    },
                });
                if let Some(dest_place) = destination {
                    let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                    self.write_resolved_place(
                        dest,
                        LoweredValue::Scalar(res, elem_info),
                        cursor,
                        completed,
                    )?;
                }
            }
            MirAtomicOp::Store => {
                if args.len() != 2 {
                    return Err(refuse("runtime-call-atomic", &self.name));
                }
                let (v, v_info) =
                    self.lower_scalar_operand(&args[1], cursor, completed, Some(elem_info))?;
                let v = self.widen_scalar(&mut cursor.insts, v, v_info, elem_info.ty);
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Atomic {
                        op: AtomicOp::Store,
                        addr,
                        val: Some(v),
                        expected: None,
                        ordering,
                    },
                });
            }
            MirAtomicOp::Exchange => {
                if args.len() != 2 {
                    return Err(refuse("runtime-call-atomic", &self.name));
                }
                let (v, v_info) =
                    self.lower_scalar_operand(&args[1], cursor, completed, Some(elem_info))?;
                let v = self.widen_scalar(&mut cursor.insts, v, v_info, elem_info.ty);
                let prev = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(prev, elem_info.ty)],
                    op: Op::Atomic {
                        op: AtomicOp::Exchange,
                        addr,
                        val: Some(v),
                        expected: None,
                        ordering,
                    },
                });
                if let Some(dest_place) = destination {
                    let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                    self.write_resolved_place(
                        dest,
                        LoweredValue::Scalar(prev, elem_info),
                        cursor,
                        completed,
                    )?;
                }
            }
            MirAtomicOp::CompareExchange => {
                if args.len() != 3 {
                    return Err(refuse("runtime-call-atomic", &self.name));
                }
                let (expected, exp_info) =
                    self.lower_scalar_operand(&args[1], cursor, completed, Some(elem_info))?;
                let expected =
                    self.widen_scalar(&mut cursor.insts, expected, exp_info, elem_info.ty);
                let (replacement, rep_info) =
                    self.lower_scalar_operand(&args[2], cursor, completed, Some(elem_info))?;
                let replacement =
                    self.widen_scalar(&mut cursor.insts, replacement, rep_info, elem_info.ty);
                let prev = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(prev, elem_info.ty)],
                    op: Op::Atomic {
                        op: AtomicOp::CompareExchange,
                        addr,
                        val: Some(replacement),
                        expected: Some(expected),
                        ordering,
                    },
                });
                if let Some(dest_place) = destination {
                    let matched = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, prev, expected);
                    let bool_info = ScalarInfo {
                        ty: Ty::I8,
                        policy: crate::ScalarPolicy::Bool,
                        bit_width: 1,
                    };
                    let dest = self.resolve_place_typed(dest_place, cursor, completed)?;
                    self.write_resolved_place(
                        dest,
                        LoweredValue::Scalar(matched, bool_info),
                        cursor,
                        completed,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn lower_atomic_addr(
        &mut self,
        receiver: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let lowered = self.lower_typed_operand(receiver, cursor, completed, None)?;
        match lowered {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::AtomicCell,
            } => Ok(ptr),
            LoweredValue::Physical { addr, .. } => Ok(addr),
            _ => Err(refuse("runtime-call-atomic", &self.name)),
        }
    }

    fn atomic_operand_type_id(&self, operand: &MirOperand) -> Result<TypeId, LowerError> {
        match operand {
            MirOperand::Place(place) => match place.base {
                MirPlaceBase::Local(id) => self
                    .local_tys
                    .get(&id)
                    .copied()
                    .ok_or(LowerError::UnknownLocal(id)),
                MirPlaceBase::Temp(id) => self
                    .temp_tys
                    .get(&id)
                    .copied()
                    .ok_or(LowerError::UnknownTemp(id)),
            },
            MirOperand::Temp(id) => self
                .temp_tys
                .get(id)
                .copied()
                .ok_or(LowerError::UnknownTemp(*id)),
            MirOperand::Value(id) => self
                .block_val_tys
                .get(id)
                .copied()
                .ok_or(LowerError::UnknownValue(*id)),
            MirOperand::Constant(_) => Err(refuse("runtime-call-atomic", &self.name)),
        }
    }
}

fn extract_atomic_element_type(
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    ty_id: TypeId,
) -> Option<TypeId> {
    let mut cur = peel_aliases(mir_ctx, ty_id)?;
    for _ in 0..8 {
        match types.get(cur) {
            Type::Atomic(elem) => return Some(*elem),
            Type::Ref(_, inner) => cur = peel_aliases(mir_ctx, *inner)?,
            _ => return None,
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Producer trampoline builder
// ---------------------------------------------------------------------------

/// Build the C-ABI `(env: ptr) -> i64` trampoline for a lazy resumable generator.
pub(crate) fn build_producer_trampoline(
    trampoline_id: FuncId,
    gen_id: MirFunctionId,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    imports: &mut crate::layout::ImportTable,
) -> Result<Function, LowerError> {
    let gen_sig = fn_map
        .get(&gen_id)
        .ok_or(LowerError::UnknownFunction(gen_id))?;
    let name = format!("__faber_producer_trampoline_f{}", gen_id.0);
    if gen_sig.has_closure_env {
        return Err(refuse("stepped-capturing-generator", &name));
    }

    let mut next_val: u32 = 0;
    let mut alloc_val = || {
        let v = ValId(next_val);
        next_val += 1;
        v
    };

    let env = alloc_val();
    let mut insts = Vec::new();
    let arena = alloc_val();
    insts.push(Inst {
        results: vec![(arena, Ty::Ptr)],
        op: Op::Load {
            addr: env,
            offset: 0,
            ty: Ty::Ptr,
            flags: MemFlags::natural(),
        },
    });
    let sink = alloc_val();
    insts.push(Inst {
        results: vec![(sink, Ty::Ptr)],
        op: Op::Const(Constant::NullPtr),
    });

    let mut call_args = vec![arena, sink];
    let mut position = 0usize;
    for param_repr in &gen_sig.param_reprs {
        let ty = match param_repr {
            ValueRepr::Void | ValueRepr::Nil => continue,
            ValueRepr::Never => return Err(refuse("never-param", &name)),
            ValueRepr::Scalar(info) => info.ty,
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) | ValueRepr::Physical(_) => Ty::Ptr,
        };
        let offset = env_offset(position, &name)?;
        let arg = alloc_val();
        insts.push(Inst {
            results: vec![(arg, ty)],
            op: Op::Load {
                addr: env,
                offset,
                ty,
                flags: MemFlags::natural(),
            },
        });
        call_args.push(arg);
        position += 1;
    }

    let mut slots = Vec::new();
    let mut err_out_slot = None;
    let mut call_results = Vec::new();

    if let Some(err_repr) = &gen_sig.err_repr {
        let err_ty = match err_repr {
            ValueRepr::Scalar(info) => info.ty,
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => Ty::Ptr,
            ValueRepr::Physical(layout) => {
                let slot = SlotId(u32::try_from(slots.len()).unwrap_or(0));
                slots.push(StackSlot {
                    id: slot,
                    kind: SlotKind::Local,
                    size: layout.size.max(1),
                    align: layout.align.max(1),
                });
                let addr = alloc_val();
                insts.push(Inst {
                    results: vec![(addr, Ty::Ptr)],
                    op: Op::StackAddr(slot),
                });
                call_args.push(addr);
                err_out_slot = Some((slot, layout.clone()));
                Ty::Ptr
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                return Err(refuse("generator-invalid-error-ty", &name));
            }
        };
        let err_val = if err_out_slot.is_none() {
            let ev = alloc_val();
            call_results.push((ev, err_ty));
            Some(ev)
        } else {
            None
        };
        let err_tag = alloc_val();
        call_results.push((err_tag, Ty::I8));
        insts.push(Inst {
            results: call_results,
            op: Op::Call {
                func: gen_sig.lir_id,
                args: call_args,
            },
        });

        let zero_tag = alloc_val();
        insts.push(Inst {
            results: vec![(zero_tag, Ty::I8)],
            op: Op::Const(Constant::I8(0)),
        });
        let is_err = alloc_val();
        insts.push(Inst {
            results: vec![(is_err, Ty::I8)],
            op: Op::Cmp {
                op: CmpOp::Ne,
                lhs: err_tag,
                rhs: zero_tag,
            },
        });

        let fail_bb = BlockId(1);
        let done_bb = BlockId(2);
        let mut fail_insts = Vec::new();
        let error_offset = env_offset(position, &name)?;

        let err_bits = if let Some((slot, layout)) = err_out_slot {
            let src = alloc_val();
            fail_insts.push(Inst {
                results: vec![(src, Ty::Ptr)],
                op: Op::StackAddr(slot),
            });
            let sz = alloc_val();
            fail_insts.push(Inst {
                results: vec![(sz, Ty::I64)],
                op: Op::Const(Constant::I64(i64::from(layout.size.max(1)))),
            });
            let al = alloc_val();
            fail_insts.push(Inst {
                results: vec![(al, Ty::I64)],
                op: Op::Const(Constant::I64(i64::from(layout.align.max(1)))),
            });
            let alloc = imports.arena_alloc();
            let dst = alloc_val();
            fail_insts.push(Inst {
                results: vec![(dst, Ty::Ptr)],
                op: Op::CallImport {
                    import: alloc,
                    args: vec![arena, sz, al],
                },
            });
            fail_insts.push(Inst {
                results: vec![],
                op: Op::MemCopy { dst, src, len: sz },
            });
            let b = alloc_val();
            fail_insts.push(Inst {
                results: vec![(b, Ty::I64)],
                op: Op::Convert {
                    op: ConvertOp::Bitcast,
                    src: dst,
                    dst: Ty::I64,
                },
            });
            b
        } else if let Some(ev) = err_val {
            match err_ty {
                Ty::I64 => ev,
                Ty::Ptr => {
                    let b = alloc_val();
                    fail_insts.push(Inst {
                        results: vec![(b, Ty::I64)],
                        op: Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ev,
                            dst: Ty::I64,
                        },
                    });
                    b
                }
                Ty::F64 => {
                    let b = alloc_val();
                    fail_insts.push(Inst {
                        results: vec![(b, Ty::I64)],
                        op: Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ev,
                            dst: Ty::I64,
                        },
                    });
                    b
                }
                Ty::F32 => {
                    let i32v = alloc_val();
                    fail_insts.push(Inst {
                        results: vec![(i32v, Ty::I32)],
                        op: Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ev,
                            dst: Ty::I32,
                        },
                    });
                    let b = alloc_val();
                    fail_insts.push(Inst {
                        results: vec![(b, Ty::I64)],
                        op: Op::Convert {
                            op: ConvertOp::ZExt,
                            src: i32v,
                            dst: Ty::I64,
                        },
                    });
                    b
                }
                Ty::I8 | Ty::I16 | Ty::I32 => {
                    let b = alloc_val();
                    fail_insts.push(Inst {
                        results: vec![(b, Ty::I64)],
                        op: Op::Convert {
                            op: ConvertOp::ZExt,
                            src: ev,
                            dst: Ty::I64,
                        },
                    });
                    b
                }
                Ty::I128 | Ty::V128(_) => {
                    return Err(refuse("producer-wide-error-ty", &name));
                }
            }
        } else {
            let z = alloc_val();
            fail_insts.push(Inst {
                results: vec![(z, Ty::I64)],
                op: Op::Const(Constant::I64(0)),
            });
            z
        };

        fail_insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: env,
                offset: error_offset,
                val: err_bits,
                flags: MemFlags::natural(),
            },
        });
        let fail_import = imports.producer_fail();
        fail_insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import: fail_import,
                args: vec![arena, err_bits],
            },
        });
        let one = alloc_val();
        fail_insts.push(Inst {
            results: vec![(one, Ty::I64)],
            op: Op::Const(Constant::I64(1)),
        });

        let zero = alloc_val();
        let done_insts = vec![Inst {
            results: vec![(zero, Ty::I64)],
            op: Op::Const(Constant::I64(0)),
        }];

        return Ok(Function {
            id: trampoline_id,
            name,
            sig: Sig {
                params: vec![Ty::Ptr],
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
            section: None,
            slots,
            blocks: vec![
                radix_lir::Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(env, Ty::Ptr)],
                    insts,
                    term: Term::Branch {
                        cond: is_err,
                        then_bb: fail_bb,
                        then_args: vec![],
                        else_bb: done_bb,
                        else_args: vec![],
                    },
                },
                radix_lir::Block {
                    id: fail_bb,
                    hint: BlockHint::Cold,
                    params: vec![],
                    insts: fail_insts,
                    term: Term::Return { vals: vec![one] },
                },
                radix_lir::Block {
                    id: done_bb,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: done_insts,
                    term: Term::Return { vals: vec![zero] },
                },
            ],
        });
    }

    insts.push(Inst {
        results: vec![],
        op: Op::Call {
            func: gen_sig.lir_id,
            args: call_args,
        },
    });
    let zero = alloc_val();
    insts.push(Inst {
        results: vec![(zero, Ty::I64)],
        op: Op::Const(Constant::I64(0)),
    });

    Ok(Function {
        id: trampoline_id,
        name,
        sig: Sig {
            params: vec![Ty::Ptr],
            rets: vec![Ty::I64],
            cc: CallConv::PlatformC,
        },
        section: None,
        slots,
        blocks: vec![radix_lir::Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(env, Ty::Ptr)],
            insts,
            term: Term::Return { vals: vec![zero] },
        }],
    })
}

#[cfg(test)]
#[path = "lifecycle_test.rs"]
mod tests;
