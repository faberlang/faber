//! Extra non-tensor type classification, DAG memoization, bounded queue/stack
//! capacity guards, and byte-buffer collection operations.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::collections::{bool_info, i64_info};
use crate::layout::{
    AggregateLayoutKind, HandleKind, ImportTable, MAX_PHYSICAL_LAYOUT_BYTES, PhysicalLayout,
    ValueRepr, align_up, classify_repr_with_channels, classify_type_id, peel_aliases,
};
use crate::text_windowing::ProjectedStep;
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_abi::{
    SYMBOL_INTERVAL_END, SYMBOL_INTERVAL_INCLUSIVE, SYMBOL_INTERVAL_START, SYMBOL_INTERVAL_STEP,
    TRAP_KIND_PROGRAM_LOGIC,
};
use radix_hir::DefId;
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, ImportId, Inst, IntBinOp, MemFlags, Op,
    Term, TrapKind, Ty, ValId,
};
use radix_mir::{MirCollectionOp, MirOperand, MirPlace, MirType, MirValidationContext};
use radix_runtime_contract::trap::text::{
    INTEGER_INDEX_OUT_OF_RANGE, LIST_WINDOW_OUT_OF_BOUNDS, NEGATIVE_INDEX,
};
use radix_types::{
    AppliedArg, IndexExpr, IntPolicy, NumericWidth, SemanticMutability, Type, TypeId,
};
use std::collections::{HashMap, HashSet};

#[path = "instant.rs"]
mod instant;
#[path = "interface.rs"]
pub(crate) mod interface;

/// Classify `Type::WitnessRangedInt` matching `classify_int_width` and CLIF `rep_of`.
pub(crate) fn classify_witness_ranged_int(
    policy: IntPolicy,
    width: NumericWidth,
    context: &str,
) -> Result<ValueRepr, LowerError> {
    let (bits, unsigned) = match width {
        NumericWidth::I8 => (8, false),
        NumericWidth::I16 => (16, false),
        NumericWidth::I32 => (32, false),
        NumericWidth::I64 => (64, false),
        NumericWidth::U8 => (8, true),
        NumericWidth::U16 => (16, true),
        NumericWidth::U32 => (32, true),
        NumericWidth::U64 => (64, true),
        NumericWidth::SignedBits(w) if (2..=128).contains(&w) => (w, false),
        NumericWidth::UnsignedBits(w) if (1..=128).contains(&w) => (w, true),
        _ => return Err(refuse("non-native-int-width", context)),
    };
    let ty = match bits {
        1..=8 => Ty::I8,
        9..=16 => Ty::I16,
        17..=32 => Ty::I32,
        33..=64 => Ty::I64,
        65..=128 => Ty::I128,
        _ => return Err(refuse("non-native-int-width", context)),
    };
    let scalar_policy = match (policy, unsigned) {
        (IntPolicy::Wrapping, false) => ScalarPolicy::WrappingSigned,
        (IntPolicy::Wrapping, true) => ScalarPolicy::WrappingUnsigned,
        (IntPolicy::Saturating, false) => ScalarPolicy::SaturatingSigned,
        (IntPolicy::Saturating, true) => ScalarPolicy::SaturatingUnsigned,
        (IntPolicy::Trapping, false) => ScalarPolicy::TrappingSigned,
        (IntPolicy::Trapping, true) => ScalarPolicy::TrappingUnsigned,
    };
    Ok(ValueRepr::Scalar(ScalarInfo {
        ty,
        policy: scalar_policy,
        bit_width: bits,
    }))
}

/// Return `true` when nominal `struct`/`enum` `target` participates in a recursive type cycle
/// through aggregate fields, options, tuples, unions, or arrays (order-independent).
pub(crate) fn is_nominal_in_cycle(ctx: &MirValidationContext<'_>, target: DefId) -> bool {
    let mut stack = Vec::new();
    let mut visited = HashSet::new();
    push_nominal_deps(ctx, target, &mut stack);
    while let Some(ty_id) = stack.pop() {
        let Some(peeled) = peel_aliases(ctx, ty_id) else {
            continue;
        };
        if !visited.insert(peeled) {
            continue;
        }
        match ctx.types.as_table().get(peeled) {
            Type::Struct(def) if *def == target => return true,
            Type::Enum(def) if *def == target => return true,
            Type::Struct(def) | Type::Enum(def) => push_nominal_deps(ctx, *def, &mut stack),
            Type::Applied(base, args) => {
                stack.push(*base);
                for arg in args {
                    if let AppliedArg::Type(t) = arg {
                        stack.push(*t);
                    }
                }
            }
            Type::Record(fields) => {
                for &f in fields.values() {
                    stack.push(f);
                }
            }
            Type::Tuple(elems) => stack.extend(elems.iter().copied()),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Array(element)
            | Type::Option(element) => stack.push(*element),
            Type::Union(members) => stack.extend(members.iter().copied()),
            _ => {}
        }
    }
    false
}

fn push_nominal_deps(ctx: &MirValidationContext<'_>, def: DefId, stack: &mut Vec<TypeId>) {
    if let Some(fields) = ctx.struct_fields.get(&def) {
        for &ft in fields.values() {
            stack.push(ft.semantic_id());
        }
    }
    if let Some(variants) = ctx.enum_variants.get(&def) {
        for &v in variants {
            if let Some(fields) = ctx.variant_fields.get(&v) {
                for &ft in fields.values() {
                    stack.push(ft.semantic_id());
                }
            }
        }
    }
}

/// Classify `Type::BoundedArray { element, capacity }` into its inline header+elements layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_bounded_array(
    ctx: &MirValidationContext<'_>,
    element: TypeId,
    capacity: radix_types::IndexId,
    context: &str,
    visiting: &mut Vec<TypeId>,
    memo: &mut ClassifyMemo,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let IndexExpr::Literal(raw_cap) = ctx.types.as_table().get_index(capacity) else {
        return Err(refuse("bounded-array-non-literal-capacity", context));
    };
    let cap =
        u32::try_from(*raw_cap).map_err(|_| refuse("bounded-array-capacity-overflow", context))?;

    let elem_repr = classify_type_id(ctx, element, context, visiting, memo, channel_handles, true)?;
    if matches!(elem_repr, ValueRepr::Never) {
        return Err(refuse("never-element", context));
    }
    let elem_align = elem_repr.storage_align();
    let elem_size = elem_repr.storage_size();
    let elem_stride = align_up(elem_size, elem_align)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;

    // Header: 8-byte `i64` live length at offset 0 so capacity and live length stay distinct.
    let len_size: u32 = 8;
    let len_align: u32 = 8;
    let data_offset = align_up(len_size, elem_align)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let elem_bytes = cap
        .checked_mul(elem_stride)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let raw_size = data_offset
        .checked_add(elem_bytes)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let align = len_align.max(elem_align);
    let size =
        align_up(raw_size, align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    if size > MAX_PHYSICAL_LAYOUT_BYTES {
        return Err(refuse("aggregate-layout-overflow", context));
    }

    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::BoundedArray {
            elem: Box::new(elem_repr),
            capacity: cap,
            elem_stride,
            data_offset,
        },
    }))
}

/// Memoization state threaded through type classification so diamond/DAG
/// struct, record, and enum graphs validate in O(V + E) instead of O(2^depth).
#[derive(Debug, Default)]
pub(crate) struct ClassifyMemo {
    pub(crate) validated_structs: HashSet<TypeId>,
    pub(crate) records: HashMap<TypeId, ValueRepr>,
    pub(crate) enums: HashMap<(TypeId, bool), ValueRepr>,
}

/// Classify `Type::Ref(mutability, inner)` mirroring CLIF `rep_of`.
///
/// Immutable borrows delegate directly to the referent representation.
/// Mutable borrows preserve aliasing only when the referent is already a
/// heap-carried handle; otherwise they refuse with `"non-scalar-type"`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_ref(
    ctx: &MirValidationContext<'_>,
    mutability: SemanticMutability,
    inner: TypeId,
    context: &str,
    visiting: &mut Vec<TypeId>,
    memo: &mut ClassifyMemo,
    channel_handles: &HashSet<TypeId>,
    in_aggregate: bool,
) -> Result<ValueRepr, LowerError> {
    let inner_repr = classify_type_id(
        ctx,
        inner,
        context,
        visiting,
        memo,
        channel_handles,
        in_aggregate,
    )?;
    match mutability {
        SemanticMutability::Mutable => match inner_repr {
            ValueRepr::RuntimeArray(_)
            | ValueRepr::Handle(
                HandleKind::Bytes
                | HandleKind::BoxedStruct(_)
                | HandleKind::BoxedEnum(_)
                | HandleKind::Map
                | HandleKind::Ledger
                | HandleKind::Set,
            ) => Ok(inner_repr),
            ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Union { ref members, .. },
                ..
            }) if !members.is_empty()
                && members
                    .iter()
                    .all(|m| matches!(m.repr, ValueRepr::Handle(HandleKind::BoxedStruct(_)))) =>
            {
                Ok(inner_repr)
            }
            _ => Err(refuse("non-scalar-type", context)),
        },
        _ => Ok(inner_repr),
    }
}

fn byte_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I8,
        policy: ScalarPolicy::Bits,
        bit_width: 8,
    }
}

impl ImportTable {
    pub(crate) fn interval_start(&mut self) -> ImportId {
        self.intern(SYMBOL_INTERVAL_START, vec![Ty::Ptr], vec![Ty::I64])
    }
    pub(crate) fn interval_end(&mut self) -> ImportId {
        self.intern(SYMBOL_INTERVAL_END, vec![Ty::Ptr], vec![Ty::I64])
    }
    pub(crate) fn interval_step(&mut self) -> ImportId {
        self.intern(SYMBOL_INTERVAL_STEP, vec![Ty::Ptr], vec![Ty::I64])
    }
    pub(crate) fn interval_inclusive(&mut self) -> ImportId {
        self.intern(SYMBOL_INTERVAL_INCLUSIVE, vec![Ty::Ptr], vec![Ty::I32])
    }
}

impl FnLowerer<'_> {
    /// Load a `BoundedArray` live length at offset `0` and trap `IndexOutOfBounds`
    /// for negative indices or indices `>= live_len` (handling narrow, unsigned,
    /// `I128`, and `WideLimbs` indices without silent truncation).
    pub(crate) fn lower_bounded_index_checked_inner(
        &mut self,
        array_addr: ValId,
        idx_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let live_len = self.load_i64(&mut cursor.insts, array_addr);
        match self.lower_typed_operand(idx_op, cursor, completed, None)? {
            LoweredValue::Scalar(idx_val, idx_info) if idx_info.ty.is_int() => {
                let (oob, idx_i64) = if idx_info.ty == Ty::I128 {
                    let max_i64 =
                        self.emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MAX)));
                    let out_of_i64 = if idx_info.is_signed_int() {
                        let min_i64 = self
                            .emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MIN)));
                        let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx_val, min_i64);
                        let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, idx_val, max_i64);
                        self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above)
                    } else {
                        self.emit_cmp(&mut cursor.insts, CmpOp::UGt, idx_val, max_i64)
                    };
                    self.emit_message_trap_branch(
                        cursor,
                        completed,
                        out_of_i64,
                        INTEGER_INDEX_OUT_OF_RANGE,
                        TRAP_KIND_PROGRAM_LOGIC,
                        TrapKind::ProgramLogic,
                    );
                    let idx_i64 =
                        self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, idx_val, Ty::I64);
                    let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx_i64, zero);
                    let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx_i64, live_len);
                    (
                        self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi),
                        idx_i64,
                    )
                } else {
                    let idx_i64 = self.fit_extend(&mut cursor.insts, idx_val, idx_info, Ty::I64);
                    let oob = if idx_info.is_signed_int() {
                        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                        let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx_i64, zero);
                        let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx_i64, live_len);
                        self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi)
                    } else {
                        self.emit_cmp(&mut cursor.insts, CmpOp::UGe, idx_i64, live_len)
                    };
                    (oob, idx_i64)
                };
                self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                Ok(idx_i64)
            }
            LoweredValue::Physical {
                addr: waddr,
                layout,
                ..
            } if crate::wide::wide_spec(&layout).is_some() => {
                let idx_i64 = self.narrow_wide_index_to_i64(waddr, cursor, completed);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx_i64, zero);
                let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx_i64, live_len);
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
                self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                Ok(idx_i64)
            }
            _ => Err(refuse("non-int-array-index", &self.name)),
        }
    }

    /// Resolve a `MirProjection::Index` / `ProvenIndex` on a `HandleKind::Bytes` slot.
    ///
    /// Interval indices allocate a windowed `Bytes` buffer matching list windowing
    /// semantics; integer indices (including `I128` and `WideLimbs`) bounds-check
    /// against `[0, len)` and yield a writable `ResolvedPlace::Scalar` byte at `ptr + 8 + idx`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_bytes_index(
        &mut self,
        addr: ValId,
        static_offset: u32,
        idx_op: &MirOperand,
        is_last: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ProjectedStep, LowerError> {
        let (base, load_off) = match i32::try_from(static_offset) {
            Ok(off) => (addr, off),
            Err(_) => (
                self.emit_ptr_offset(&mut cursor.insts, addr, static_offset),
                0,
            ),
        };
        let bytes_ptr = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(bytes_ptr, Ty::Ptr)],
            op: Op::Load {
                addr: base,
                offset: load_off,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        let idx_val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
        if let LoweredValue::Handle {
            ptr: iv_ptr,
            kind: HandleKind::Interval,
        } = idx_val
        {
            let windowed = self.emit_bytes_window(bytes_ptr, iv_ptr, cursor, completed);
            if is_last {
                return Ok(ProjectedStep::Done(ResolvedPlace::Computed(
                    LoweredValue::Handle {
                        ptr: windowed,
                        kind: HandleKind::Bytes,
                    },
                )));
            }
            let slot = self.alloc_layout_slot(8, 8);
            let slot_addr = self.emit_stack_addr(&mut cursor.insts, slot);
            cursor.insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr: slot_addr,
                    offset: 0,
                    val: windowed,
                    flags: MemFlags::natural(),
                },
            });
            return Ok(ProjectedStep::Next {
                addr: slot_addr,
                repr: ValueRepr::Handle(HandleKind::Bytes),
            });
        }
        let len = self.load_i64(&mut cursor.insts, bytes_ptr);
        let idx64 = self.check_bytes_index_trapping(idx_val, len, cursor, completed)?;
        let header = self.emit_const(&mut cursor.insts, Constant::I64(8));
        let off = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: header,
                rhs: idx64,
            },
        );
        let elem_addr = self.emit_tagged(
            &mut cursor.insts,
            Ty::Ptr,
            Op::PtrAdd {
                base: bytes_ptr,
                offset: off,
            },
        );
        if is_last {
            Ok(ProjectedStep::Done(ResolvedPlace::Scalar {
                addr: elem_addr,
                offset: 0,
                info: byte_info(),
            }))
        } else {
            Ok(ProjectedStep::Next {
                addr: elem_addr,
                repr: ValueRepr::Scalar(byte_info()),
            })
        }
    }

    fn check_bytes_index_trapping(
        &mut self,
        idx_val: LoweredValue,
        len: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match idx_val {
            LoweredValue::Scalar(raw_idx, idx_info) if idx_info.ty.is_int() => {
                let (in_bounds, idx64) =
                    self.emit_bytes_checked_index(&mut cursor.insts, raw_idx, idx_info, len);
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, in_bounds, one);
                self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                Ok(idx64)
            }
            LoweredValue::Physical {
                addr: waddr,
                layout,
                ..
            } if crate::wide::wide_spec(&layout).is_some() => {
                let idx64 = self.narrow_wide_index_to_i64(waddr, cursor, completed);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx64, zero);
                let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx64, len);
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
                self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                Ok(idx64)
            }
            _ => Err(refuse("non-int-array-index", &self.name)),
        }
    }

    /// Copy the interval-selected byte window of a length-prefixed `Bytes` handle
    /// into a freshly arena-allocated `Bytes` buffer matching `__faber_clif_v1_list_range`.
    pub(crate) fn emit_bytes_window(
        &mut self,
        bytes_ptr: ValId,
        iv_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let s_imp = self.imports.interval_start();
        let e_imp = self.imports.interval_end();
        let st_imp = self.imports.interval_step();
        let inc_imp = self.imports.interval_inclusive();
        let start = self.call_rt_import_val(&mut cursor.insts, s_imp, &[iv_ptr], Ty::I64);
        let end_raw = self.call_rt_import_val(&mut cursor.insts, e_imp, &[iv_ptr], Ty::I64);
        let step = self.call_rt_import_val(&mut cursor.insts, st_imp, &[iv_ptr], Ty::I64);
        let inc32 = self.call_rt_import_val(&mut cursor.insts, inc_imp, &[iv_ptr], Ty::I32);
        let len = self.load_i64(&mut cursor.insts, bytes_ptr);

        let zero64 = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let start_neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, start, zero64);
        let end_neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, end_raw, zero64);
        let any_neg = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, start_neg, end_neg);
        self.emit_message_trap_branch(
            cursor,
            completed,
            any_neg,
            NEGATIVE_INDEX,
            TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::ProgramLogic,
        );

        let start128 = self.emit_convert(&mut cursor.insts, ConvertOp::SExt, start, Ty::I128);
        let end_raw128 = self.emit_convert(&mut cursor.insts, ConvertOp::SExt, end_raw, Ty::I128);
        let inc128 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, inc32, Ty::I128);
        let end128 = self.emit_tagged(
            &mut cursor.insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: end_raw128,
                rhs: inc128,
            },
        );
        let len128 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, len, Ty::I128);
        let bad_order = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, start128, end128);
        let past_len = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, end128, len128);
        let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, bad_order, past_len);
        self.emit_message_trap_branch(
            cursor,
            completed,
            oob,
            LIST_WINDOW_OUT_OF_BOUNDS,
            TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::ProgramLogic,
        );

        let bad_step = self.emit_cmp(&mut cursor.insts, CmpOp::SLe, step, zero64);
        self.emit_trap_branch(cursor, completed, bad_step, TrapKind::ProgramLogic);

        let end64 = self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, end128, Ty::I64);
        let span = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: end64,
                rhs: start,
            },
        );
        let one64 = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let has_elems = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, span, zero64);
        let span_m1 = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: span,
                rhs: one64,
            },
        );
        let q = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::UDiv,
                lhs: span_m1,
                rhs: step,
            },
        );
        let q_p1 = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: q,
                rhs: one64,
            },
        );
        let out_len = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(out_len, Ty::I64)],
            op: Op::Select {
                cond: has_elems,
                when_true: q_p1,
                when_false: zero64,
            },
        });

        let eight = self.emit_const(&mut cursor.insts, Constant::I64(8));
        let total = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: eight,
                rhs: out_len,
            },
        );
        let alloc_imp = self.imports.arena_alloc();
        let out_ptr =
            self.call_rt_import_val(&mut cursor.insts, alloc_imp, &[total, eight], Ty::Ptr);
        self.store_i64(&mut cursor.insts, out_ptr, out_len);

        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        self.store_i64(&mut cursor.insts, idx_addr, zero64);

        let head_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let exit_bb = self.alloc_block();
        let saved = cursor.block_vals.clone();
        let pre = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: head_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved.clone(),
            },
        );
        completed.push(Block {
            id: pre.cur_bb_id,
            hint: BlockHint::Normal,
            params: pre.cur_bb_params,
            insts: pre.insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![],
            },
        });

        let i = self.load_i64(&mut cursor.insts, idx_addr);
        let cont = self.emit_cmp(&mut cursor.insts, CmpOp::ULt, i, out_len);
        let head_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: body_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved.clone(),
            },
        );
        completed.push(Block {
            id: head_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: head_done.cur_bb_params,
            insts: head_done.insts,
            term: Term::Branch {
                cond: cont,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });

        let scaled = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Mul,
                lhs: i,
                rhs: step,
            },
        );
        let src_idx = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: start,
                rhs: scaled,
            },
        );
        let byte = self.emit_load_byte_at(&mut cursor.insts, bytes_ptr, src_idx);
        let dst_off = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: eight,
                rhs: i,
            },
        );
        let dst_addr = self.emit_tagged(
            &mut cursor.insts,
            Ty::Ptr,
            Op::PtrAdd {
                base: out_ptr,
                offset: dst_off,
            },
        );
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: dst_addr,
                offset: 0,
                val: byte,
                flags: MemFlags::natural(),
            },
        });
        let next_i = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: i,
                rhs: one64,
            },
        );
        self.store_i64(&mut cursor.insts, idx_addr, next_i);
        let body_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: exit_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved,
            },
        );
        completed.push(Block {
            id: body_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: body_done.cur_bb_params,
            insts: body_done.insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![],
            },
        });

        out_ptr
    }

    /// Trap with `BOUNDED_COLLECTION_PUSH_AT_CAPACITY` (`TrapKind::ProgramLogic`)
    /// before pushing onto a full `BoundedQueue` or `BoundedStack` (peeling
    /// `Type::Alias` and `Type::Ref` layers like CLIF `referent()`).
    pub(crate) fn emit_bounded_queue_stack_guard(
        &mut self,
        recv_op: &MirOperand,
        handle: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(mut cur) = self.operand_type_id(recv_op) else {
            return Ok(());
        };
        let mut peeled = None;
        for _ in 0..64 {
            let Some(next) = peel_aliases(self.mir_ctx, cur) else {
                return Err(refuse("recursive-type-alias", &self.name));
            };
            match self.types.get(next) {
                Type::Ref(_, inner) => cur = *inner,
                _ => {
                    peeled = Some(next);
                    break;
                }
            }
        }
        let Some(peeled) = peeled else {
            return Err(refuse("recursive-type-alias", &self.name));
        };
        let capacity = match self.types.get(peeled) {
            Type::BoundedQueue { capacity, .. } | Type::BoundedStack { capacity, .. } => *capacity,
            _ => return Ok(()),
        };
        let IndexExpr::Literal(raw_cap) = self.types.get_index(capacity) else {
            return Err(refuse(
                "bounded-queue-stack-non-literal-capacity",
                &self.name,
            ));
        };
        let bound = i64::try_from(*raw_cap)
            .map_err(|_| refuse("bounded-queue-stack-capacity-overflow", &self.name))?;
        let len_imp = self.imports.array_length();
        let live = self.call_rt_import_val(&mut cursor.insts, len_imp, &[handle], Ty::I64);
        let limit = self.emit_const(&mut cursor.insts, Constant::I64(bound));
        let full = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, live, limit);
        self.emit_message_trap_branch(
            cursor,
            completed,
            full,
            radix_runtime_contract::trap::text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::ProgramLogic,
        );
        Ok(())
    }

    /// Lower `MirCollectionOp` on a `HandleKind::Bytes` receiver (`bytes` / `octeti[N]`).
    ///
    /// Uses the length-prefixed `[len: i64 (LE), raw_bytes...]` layout directly,
    /// requiring zero new runtime ABI symbols.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_bytes_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        bytes_ptr: ValId,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::Length => {
                let len = self.load_i64(&mut cursor.insts, bytes_ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::IsEmpty => {
                let len = self.load_i64(&mut cursor.insts, bytes_ptr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let empty = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, len, zero);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(empty, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Index => {
                let [_, idx_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let idx_val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
                if let LoweredValue::Handle {
                    ptr: iv_ptr,
                    kind: HandleKind::Interval,
                } = idx_val
                {
                    let out = self.emit_bytes_window(bytes_ptr, iv_ptr, cursor, completed);
                    return self.write_opt_dest(
                        destination,
                        LoweredValue::Handle {
                            ptr: out,
                            kind: HandleKind::Bytes,
                        },
                        cursor,
                        completed,
                    );
                }
                let len = self.load_i64(&mut cursor.insts, bytes_ptr);
                let dst_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    return_ty,
                    &self.name,
                    self.channel_handles,
                )?;
                if let ValueRepr::Physical(opt_layout) = &dst_repr
                    && matches!(opt_layout.kind, AggregateLayoutKind::Option { .. })
                {
                    let (in_bounds, idx) = match idx_val {
                        LoweredValue::Scalar(raw_idx, idx_info) if idx_info.ty.is_int() => {
                            self.emit_bytes_checked_index(&mut cursor.insts, raw_idx, idx_info, len)
                        }
                        LoweredValue::Physical {
                            addr: waddr,
                            layout,
                            ..
                        } if crate::wide::wide_spec(&layout).is_some() => {
                            let idx64 = self.narrow_wide_index_fits_i64_opt(waddr, cursor);
                            let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                            let ge_zero = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx64, zero);
                            let lt_len = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx64, len);
                            let ib = self.emit_bit(
                                &mut cursor.insts,
                                BitOp::And,
                                Ty::I8,
                                ge_zero,
                                lt_len,
                            );
                            (ib, idx64)
                        }
                        _ => return Err(refuse("runtime-call-collection", &self.name)),
                    };
                    self.emit_bytes_opt_at(
                        destination,
                        bytes_ptr,
                        idx,
                        in_bounds,
                        opt_layout,
                        cursor,
                        completed,
                    )
                } else {
                    let ValueRepr::Scalar(info) = dst_repr else {
                        return Err(refuse("runtime-call-collection", &self.name));
                    };
                    if !info.ty.is_int() {
                        return Err(refuse("runtime-call-collection", &self.name));
                    }
                    let idx = match idx_val {
                        LoweredValue::Scalar(raw_idx, idx_info) if idx_info.ty.is_int() => {
                            let (in_bounds, idx64) = self.emit_bytes_checked_index(
                                &mut cursor.insts,
                                raw_idx,
                                idx_info,
                                len,
                            );
                            let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                            let oob = self.emit_bit(
                                &mut cursor.insts,
                                BitOp::Xor,
                                Ty::I8,
                                in_bounds,
                                one,
                            );
                            self.emit_trap_branch(
                                cursor,
                                completed,
                                oob,
                                TrapKind::IndexOutOfBounds,
                            );
                            idx64
                        }
                        LoweredValue::Physical {
                            addr: waddr,
                            layout,
                            ..
                        } if crate::wide::wide_spec(&layout).is_some() => {
                            let idx64 = self.narrow_wide_index_to_i64(waddr, cursor, completed);
                            let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                            let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx64, zero);
                            let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx64, len);
                            let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
                            self.emit_trap_branch(
                                cursor,
                                completed,
                                oob,
                                TrapKind::IndexOutOfBounds,
                            );
                            idx64
                        }
                        _ => return Err(refuse("runtime-call-collection", &self.name)),
                    };
                    let byte = self.emit_load_byte_at(&mut cursor.insts, bytes_ptr, idx);
                    let out = self.widen_scalar(&mut cursor.insts, byte, byte_info(), info.ty);
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(out, info),
                        cursor,
                        completed,
                    )
                }
            }
            MirCollectionOp::First | MirCollectionOp::Last => {
                let len = self.load_i64(&mut cursor.insts, bytes_ptr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let non_empty = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, len, zero);
                let idx = if matches!(op, MirCollectionOp::First) {
                    zero
                } else {
                    let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                    self.emit_tagged(
                        &mut cursor.insts,
                        Ty::I64,
                        Op::IntBin {
                            op: IntBinOp::Sub,
                            lhs: len,
                            rhs: one,
                        },
                    )
                };
                let dst_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    return_ty,
                    &self.name,
                    self.channel_handles,
                )?;
                if let ValueRepr::Physical(opt_layout) = &dst_repr
                    && matches!(opt_layout.kind, AggregateLayoutKind::Option { .. })
                {
                    self.emit_bytes_opt_at(
                        destination,
                        bytes_ptr,
                        idx,
                        non_empty,
                        opt_layout,
                        cursor,
                        completed,
                    )
                } else {
                    let ValueRepr::Scalar(info) = dst_repr else {
                        return Err(refuse("runtime-call-collection", &self.name));
                    };
                    if !info.ty.is_int() {
                        return Err(refuse("runtime-call-collection", &self.name));
                    }
                    let empty = self.emit_cmp(&mut cursor.insts, CmpOp::SLe, len, zero);
                    self.emit_trap_branch(cursor, completed, empty, TrapKind::IndexOutOfBounds);
                    let byte = self.emit_load_byte_at(&mut cursor.insts, bytes_ptr, idx);
                    let out = self.widen_scalar(&mut cursor.insts, byte, byte_info(), info.ty);
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(out, info),
                        cursor,
                        completed,
                    )
                }
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    fn emit_bytes_checked_index(
        &mut self,
        insts: &mut Vec<Inst>,
        raw_idx: ValId,
        idx_info: ScalarInfo,
        len: ValId,
    ) -> (ValId, ValId) {
        if idx_info.ty == Ty::I128 {
            let len128 = self.emit_convert(insts, ConvertOp::ZExt, len, Ty::I128);
            let in_bounds = if idx_info.is_signed_int() {
                let zero = self.emit_const(insts, Constant::I128(0));
                let ge_zero = self.emit_cmp(insts, CmpOp::SGe, raw_idx, zero);
                let lt_len = self.emit_cmp(insts, CmpOp::SLt, raw_idx, len128);
                self.emit_bit(insts, BitOp::And, Ty::I8, ge_zero, lt_len)
            } else {
                self.emit_cmp(insts, CmpOp::ULt, raw_idx, len128)
            };
            let idx64 = self.emit_convert(insts, ConvertOp::Trunc, raw_idx, Ty::I64);
            (in_bounds, idx64)
        } else {
            let idx64 = self.fit_extend(insts, raw_idx, idx_info, Ty::I64);
            let in_bounds = if idx_info.is_signed_int() {
                let zero = self.emit_const(insts, Constant::I64(0));
                let ge_zero = self.emit_cmp(insts, CmpOp::SGe, idx64, zero);
                let lt_len = self.emit_cmp(insts, CmpOp::SLt, idx64, len);
                self.emit_bit(insts, BitOp::And, Ty::I8, ge_zero, lt_len)
            } else {
                self.emit_cmp(insts, CmpOp::ULt, idx64, len)
            };
            (in_bounds, idx64)
        }
    }

    fn emit_load_byte_at(&mut self, insts: &mut Vec<Inst>, bytes_ptr: ValId, idx: ValId) -> ValId {
        let header = self.emit_const(insts, Constant::I64(8));
        let off = self.emit_tagged(
            insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: header,
                rhs: idx,
            },
        );
        let addr = self.emit_tagged(
            insts,
            Ty::Ptr,
            Op::PtrAdd {
                base: bytes_ptr,
                offset: off,
            },
        );
        let byte = self.alloc_val();
        insts.push(Inst {
            results: vec![(byte, Ty::I8)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::I8,
                flags: MemFlags::natural(),
            },
        });
        byte
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bytes_opt_at(
        &mut self,
        destination: &Option<MirPlace>,
        bytes_ptr: ValId,
        idx: ValId,
        present: ValId,
        opt_layout: &PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let AggregateLayoutKind::Option {
            payload_offset,
            payload,
            ..
        } = &opt_layout.kind
        else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let slot = self.alloc_layout_slot(opt_layout.size, opt_layout.align);
        let dst_addr = self.emit_stack_addr(&mut cursor.insts, slot);
        self.emit_mem_zero(&mut cursor.insts, dst_addr, opt_layout.size);
        let some_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: some_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = cur.block_vals;
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond: present,
                then_bb: some_bb,
                then_args: vec![],
                else_bb: done_bb,
                else_args: vec![],
            },
        });
        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: dst_addr,
                offset: 0,
                val: one,
                flags: MemFlags::natural(),
            },
        });
        let byte = self.emit_load_byte_at(&mut cursor.insts, bytes_ptr, idx);
        let payload_val = LoweredValue::Scalar(byte, byte_info());
        self.store_into_offset(
            dst_addr,
            *payload_offset,
            payload,
            payload_val,
            cursor,
            completed,
        )?;
        let some_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: done_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = some_done.block_vals;
        completed.push(Block {
            id: some_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: some_done.cur_bb_params,
            insts: some_done.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });
        self.write_opt_dest(
            destination,
            LoweredValue::Physical {
                addr: dst_addr,
                layout: opt_layout.clone(),
                base_place: None,
            },
            cursor,
            completed,
        )
    }
}

#[cfg(test)]
#[path = "extra_types_test.rs"]
mod tests;
