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
        let live = self.emit_array_length(&mut cursor.insts, handle);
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
                base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
            },
            cursor,
            completed,
        )
    }

    /// Resolve `(key_ty, key_repr)` from a `Map`/`Ledger` semantic type (peeling aliases and refs).
    pub(crate) fn map_key_info_from_ty(
        &self,
        raw_ty: TypeId,
    ) -> Result<Option<(TypeId, ValueRepr)>, LowerError> {
        let mut cur = raw_ty;
        for _ in 0..64 {
            let Some(next) = peel_aliases(self.mir_ctx, cur) else {
                return Ok(None);
            };
            match self.types.get(next) {
                Type::Ref(_, inner) => cur = *inner,
                Type::Map(k, _) | Type::Ledger(k, _) | Type::Set(k) => {
                    let kr = classify_repr_with_channels(
                        self.mir_ctx,
                        MirType::semantic(*k),
                        &self.name,
                        self.channel_handles,
                    )?;
                    return Ok(Some((*k, kr)));
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
    }

    /// Attach a `KEY_DESC_*` descriptor for `Inf`, `Struct`, `Tuple`, `Option`, or `BoxedStruct`
    /// keys (including tuples nested inside structs/options/boxed structs). `Tuple` shares the
    /// runtime's `KEY_DESC_STRUCT = 2` wire format (`count, [offset, sub_desc]*`).
    pub(crate) fn maybe_attach_key_desc_ext(
        &mut self,
        handle: ValId,
        key_ty: Option<TypeId>,
        key_repr: &ValueRepr,
        cursor: &mut BlockCursor,
    ) -> ValId {
        let mut buf = Vec::<u8>::new();
        let ok = match key_repr {
            ValueRepr::Handle(HandleKind::Inf) => {
                buf.extend_from_slice(&5u32.to_le_bytes()); // KEY_DESC_ROOT_MAGNUS
                true
            }
            ValueRepr::Handle(HandleKind::BoxedStruct(def)) => {
                let layout = crate::deep_copy::unbox_nominal_for_ty(
                    self.mir_ctx,
                    HandleKind::BoxedStruct(*def),
                    key_ty,
                    &self.name,
                    self.channel_handles,
                );
                layout.is_ok_and(|layout| {
                    encode_key_desc_node_ext(self, &ValueRepr::Physical(layout), &mut buf, 0)
                })
            }
            ValueRepr::Physical(l)
                if matches!(
                    l.kind,
                    AggregateLayoutKind::Struct { .. }
                        | AggregateLayoutKind::Tuple(_)
                        | AggregateLayoutKind::Enum { .. }
                        | AggregateLayoutKind::Union { .. }
                        | AggregateLayoutKind::Option { .. }
                ) =>
            {
                encode_key_desc_node_ext(self, key_repr, &mut buf, 0)
            }
            _ => return handle,
        };
        let desc_ptr = if ok {
            let data_id = self.data.intern_bytes(&buf);
            let base_ptr = self.emit_data_addr(&mut cursor.insts, data_id);
            self.emit_ptr_offset(&mut cursor.insts, base_ptr, 8)
        } else {
            self.emit_const(&mut cursor.insts, radix_lir::Constant::NullPtr)
        };
        let imp = self.imports.map_set_key_desc();
        self.call_rt_import_val(&mut cursor.insts, imp, &[handle, desc_ptr], Ty::Ptr)
    }

    /// Prepare a `Map`/`Ledger`/`Set` key word, attaching `KEY_DESC_*` (including `Tuple` keys)
    /// and arena-boxing `Inf`/`Tuple`/`Struct`/`Option` keys when required.
    pub(crate) fn prepare_container_key_ext(
        &mut self,
        handle: ValId,
        key_op: &MirOperand,
        key_info: Option<&(TypeId, ValueRepr)>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let Some((key_ty, key_repr)) = key_info else {
            let key = self.lower_typed_operand(key_op, cursor, completed, None)?;
            return Ok((
                self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?,
                handle,
            ));
        };
        let ptr = self.maybe_attach_key_desc_ext(handle, Some(*key_ty), key_repr, cursor);
        let key = self.lower_typed_operand(key_op, cursor, completed, Some(key_repr))?;
        let encoded = match key_repr {
            ValueRepr::Handle(HandleKind::Inf) => {
                let ptr = self.coerce_to_inf(key, &mut cursor.insts)?;
                let inf_val = LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                };
                self.encode_array_elem_value(inf_val, key_repr, cursor, completed)?
            }
            ValueRepr::Physical(l)
                if matches!(
                    l.kind,
                    AggregateLayoutKind::Option { .. }
                        | AggregateLayoutKind::Struct { .. }
                        | AggregateLayoutKind::Tuple(_)
                        | AggregateLayoutKind::Enum { .. }
                        | AggregateLayoutKind::Union { .. }
                ) =>
            {
                self.encode_array_elem_value(key, key_repr, cursor, completed)?
            }
            _ => self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?,
        };
        Ok((encoded, ptr))
    }

    /// Lower and encode a `Map`/`Ledger` index key, attaching `key_desc` (including `Tuple` keys)
    /// and promoting bounded integer keys into `HandleKind::Inf` when the map's key type is `inf`.
    pub(crate) fn encode_map_index_key(
        &mut self,
        map_ptr: ValId,
        map_ty: Option<TypeId>,
        idx_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let key_info = if let Some(raw_ty) = map_ty {
            self.map_key_info_from_ty(raw_ty)?
        } else {
            None
        };
        self.prepare_container_key_ext(map_ptr, idx_op, key_info.as_ref(), cursor, completed)
    }

    /// Encode a map literal key word, widening bounded integers to `HandleKind::Inf` and
    /// arena-boxing physical `Struct`/`Tuple`/`Option` keys when required.
    pub(crate) fn encode_map_construct_key(
        &mut self,
        k_val: LoweredValue,
        key_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match key_repr {
            ValueRepr::Handle(HandleKind::Inf) => {
                self.encode_array_elem_value(k_val, key_repr, cursor, completed)
            }
            ValueRepr::Physical(l)
                if matches!(
                    l.kind,
                    AggregateLayoutKind::Option { .. }
                        | AggregateLayoutKind::Struct { .. }
                        | AggregateLayoutKind::Tuple(_)
                        | AggregateLayoutKind::Enum { .. }
                        | AggregateLayoutKind::Union { .. }
                ) =>
            {
                self.encode_array_elem_value(k_val, key_repr, cursor, completed)
            }
            _ => self.encode_handle_or_scalar_i64(k_val, &mut cursor.insts),
        }
    }

    fn resolve_map_val_repr_from_ty(
        &self,
        map_ty: Option<TypeId>,
    ) -> Result<ValueRepr, LowerError> {
        let Some(mut cur) = map_ty else {
            return Err(refuse("place-projection-field-non-aggregate", &self.name));
        };
        for _ in 0..64 {
            let Some(next) = peel_aliases(self.mir_ctx, cur) else {
                break;
            };
            match self.types.get(next) {
                Type::Ref(_, inner) => cur = *inner,
                Type::Map(_, v) | Type::Ledger(_, v) => {
                    return classify_repr_with_channels(
                        self.mir_ctx,
                        MirType::semantic(*v),
                        &self.name,
                        self.channel_handles,
                    );
                }
                _ => break,
            }
        }
        Err(refuse("place-projection-field-non-aggregate", &self.name))
    }

    /// Resolve `MirProjection::Field(sym)` across aggregates, fault enums/unions (`.nuntius` /
    /// `.message`), and `Map`/`Ledger` dot-key lookups (`m.key`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_field_projection(
        &mut self,
        addr: ValId,
        static_offset: u32,
        current_repr: ValueRepr,
        pre_proj_ty: Option<TypeId>,
        sym: radix_lexer::Symbol,
        is_last: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ProjectedStep, LowerError> {
        if matches!(
            current_repr,
            ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger)
        ) {
            let Some(interner) = self.interner else {
                return Err(refuse("place-projection-field-non-aggregate", &self.name));
            };
            let key_name = interner.resolve(sym).to_owned();
            let (load_addr, load_off) = match i32::try_from(static_offset) {
                Ok(off) => (addr, off),
                Err(_) => (
                    self.emit_ptr_offset(&mut cursor.insts, addr, static_offset),
                    0,
                ),
            };
            let map_ptr = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(map_ptr, Ty::Ptr)],
                op: Op::Load {
                    addr: load_addr,
                    offset: load_off,
                    ty: Ty::Ptr,
                    flags: MemFlags::natural(),
                },
            });
            let data_id = self.data.intern_text(&key_name);
            let key_ptr = self.emit_data_addr(&mut cursor.insts, data_id);
            let key_i64 =
                self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, key_ptr, Ty::I64);
            let val_repr = self.resolve_map_val_repr_from_ty(pre_proj_ty)?;
            if is_last {
                return Ok(ProjectedStep::Done(ResolvedPlace::MapEntry {
                    map_ptr,
                    key_i64,
                    val_repr: Box::new(val_repr),
                }));
            }
            let get_imp = self.imports.map_get();
            let raw =
                self.call_rt_import_val(&mut cursor.insts, get_imp, &[map_ptr, key_i64], Ty::I64);
            return match val_repr {
                ValueRepr::Physical(layout) => {
                    let next_addr =
                        self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
                    Ok(ProjectedStep::Next {
                        addr: next_addr,
                        repr: ValueRepr::Physical(layout),
                    })
                }
                other @ (ValueRepr::Handle(
                    HandleKind::Map
                    | HandleKind::Ledger
                    | HandleKind::BoxedStruct(_)
                    | HandleKind::BoxedEnum(_),
                )
                | ValueRepr::RuntimeArray(_)) => {
                    let ptr =
                        self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
                    let slot = self.alloc_layout_slot(8, 8);
                    let slot_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                    cursor.insts.push(Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: slot_addr,
                            offset: 0,
                            val: ptr,
                            flags: MemFlags::natural(),
                        },
                    });
                    Ok(ProjectedStep::Next {
                        addr: slot_addr,
                        repr: other,
                    })
                }
                _ => Err(refuse("place-projection-map-nested", &self.name)),
            };
        }

        let ValueRepr::Physical(layout) = current_repr else {
            return Err(refuse("place-projection-field-non-aggregate", &self.name));
        };
        let (field_offset, field_repr) = match layout.kind {
            AggregateLayoutKind::Record(fields) | AggregateLayoutKind::Struct { fields, .. } => {
                let Some(field) = fields.into_iter().find(|f| f.name == sym) else {
                    return Err(refuse("place-projection-unknown-field", &self.name));
                };
                (field.offset, field.repr)
            }
            AggregateLayoutKind::Enum { def, variants, .. } => {
                match self.resolve_enum_shared_field(&variants, sym) {
                    Ok(found) => found,
                    Err(_) if self.is_fault_enum_message_sym(&variants, sym) => {
                        let base = self.emit_ptr_offset(&mut cursor.insts, addr, static_offset);
                        let msg =
                            self.emit_fault_enum_message(base, def, &variants, cursor, completed)?;
                        return self.finish_computed_text_step(msg, is_last, cursor);
                    }
                    Err(err) => return Err(err),
                }
            }
            AggregateLayoutKind::Union {
                payload_offset,
                members,
            } if self.is_message_sym(sym) => {
                let base = self.emit_ptr_offset(&mut cursor.insts, addr, static_offset);
                let msg = self.emit_direct_fault_union_message(
                    base,
                    payload_offset,
                    &members,
                    cursor,
                    completed,
                )?;
                return self.finish_computed_text_step(msg, is_last, cursor);
            }
            _ => return Err(refuse("place-projection-field-kind", &self.name)),
        };
        let next_off = static_offset
            .checked_add(field_offset)
            .ok_or_else(|| refuse("place-projection-offset-overflow", &self.name))?;
        Ok(ProjectedStep::Next {
            addr: self.emit_ptr_offset(&mut cursor.insts, addr, next_off),
            repr: field_repr,
        })
    }

    fn finish_computed_text_step(
        &mut self,
        msg: LoweredValue,
        is_last: bool,
        cursor: &mut BlockCursor,
    ) -> Result<ProjectedStep, LowerError> {
        if is_last {
            return Ok(ProjectedStep::Done(ResolvedPlace::Computed(msg)));
        }
        let LoweredValue::Handle { ptr, kind } = msg else {
            return Err(refuse("place-projection-field-kind", &self.name));
        };
        let slot = self.alloc_layout_slot(8, 8);
        let slot_addr = self.emit_stack_addr(&mut cursor.insts, slot);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: slot_addr,
                offset: 0,
                val: ptr,
                flags: MemFlags::natural(),
            },
        });
        Ok(ProjectedStep::Next {
            addr: slot_addr,
            repr: ValueRepr::Handle(kind),
        })
    }

    fn emit_direct_fault_union_message(
        &mut self,
        addr: ValId,
        payload_offset: u32,
        members: &[crate::layout::UnionMemberLayout],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
        let done_bb = self.alloc_block();
        let join_val = self.alloc_val();
        let saved_vals = cursor.block_vals.clone();
        let mut matched_any = false;
        for m in members {
            let member_msg_kind = match &m.repr {
                ValueRepr::Handle(HandleKind::Text) => Some(0u8),
                ValueRepr::Handle(HandleKind::Ascii) => Some(1u8),
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::Enum { variants, .. },
                    ..
                }) if self.is_fault_enum_variants(variants) => Some(2u8),
                _ => None,
            };
            let Some(kind) = member_msg_kind else {
                continue;
            };
            matched_any = true;
            cursor.block_vals = saved_vals.clone();
            let expected = self.emit_const(&mut cursor.insts, Constant::I32(m.tag));
            let is_hit = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected);
            let hit_bb = self.alloc_block();
            let next_bb = self.alloc_block();
            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Branch {
                    cond: is_hit,
                    then_bb: hit_bb,
                    then_args: vec![],
                    else_bb: next_bb,
                    else_args: vec![],
                },
            });
            let mut hit_cursor = BlockCursor {
                cur_bb_id: hit_bb,
                cur_bb_params: vec![],
                insts: vec![],
                block_vals: saved_vals.clone(),
            };
            let payload = self.read_option_payload(
                addr,
                crate::aggregate::PhysicalOrigin::Unknown,
                &m.repr,
                payload_offset,
                &mut hit_cursor,
            )?;
            let text_ptr = match (kind, payload) {
                (0, LoweredValue::Handle { ptr, .. }) => ptr,
                (1, LoweredValue::Handle { ptr, .. }) => {
                    let imp = self.imports.text_from_ascii();
                    self.call_rt_import_val(&mut hit_cursor.insts, imp, &[ptr], Ty::Ptr)
                }
                (
                    2,
                    LoweredValue::Physical {
                        addr: e_addr,
                        layout:
                            PhysicalLayout {
                                kind: AggregateLayoutKind::Enum { def, variants, .. },
                                ..
                            },
                        ..
                    },
                ) => {
                    let LoweredValue::Handle { ptr, .. } = self.emit_fault_enum_message(
                        e_addr,
                        def,
                        &variants,
                        &mut hit_cursor,
                        completed,
                    )?
                    else {
                        return Err(refuse("place-projection-unknown-field", &self.name));
                    };
                    ptr
                }
                _ => return Err(refuse("place-projection-unknown-field", &self.name)),
            };
            completed.push(Block {
                id: hit_cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: hit_cursor.cur_bb_params,
                insts: hit_cursor.insts,
                term: Term::Jump {
                    target: done_bb,
                    args: vec![text_ptr],
                },
            });
            cursor.cur_bb_id = next_bb;
            cursor.cur_bb_params = vec![];
            cursor.insts = vec![];
        }
        if !matched_any {
            return Err(refuse("place-projection-unknown-field", &self.name));
        }
        self.emit_unconditional_message_trap(
            cursor,
            completed,
            "unknown fault carrier",
            TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::ProgramLogic,
        );
        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![(join_val, Ty::Ptr)];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals;
        Ok(LoweredValue::Handle {
            ptr: join_val,
            kind: HandleKind::Text,
        })
    }

    /// Compare two length-prefixed `HandleKind::Bytes` buffers for `==` / `!=` inline.
    pub(crate) fn lower_bytes_eq(
        &mut self,
        op: radix_mir::MirBinOp,
        lhs_ptr: ValId,
        rhs_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let len_l = self.load_i64(&mut cursor.insts, lhs_ptr);
        let len_r = self.load_i64(&mut cursor.insts, rhs_ptr);
        let same_len = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, len_l, len_r);

        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        self.store_i64(&mut cursor.insts, idx_addr, zero);
        let eq_slot = self.alloc_layout_slot(1, 1);
        let eq_addr = self.emit_stack_addr(&mut cursor.insts, eq_slot);
        let false_v = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let true_v = self.emit_const(&mut cursor.insts, Constant::I8(1));
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: eq_addr,
                offset: 0,
                val: same_len,
                flags: MemFlags::natural(),
            },
        });

        let head_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let mismatch_bb = self.alloc_block();
        let step_bb = self.alloc_block();
        let exit_bb = self.alloc_block();
        let saved_vals = cursor.block_vals.clone();

        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: same_len,
                then_bb: head_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = head_bb;
        cursor.block_vals = saved_vals.clone();
        let cur_i = self.load_i64(&mut cursor.insts, idx_addr);
        let more = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, cur_i, len_l);
        completed.push(Block {
            id: head_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: more,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = body_bb;
        let bl = self.emit_load_byte_at(&mut cursor.insts, lhs_ptr, cur_i);
        let br = self.emit_load_byte_at(&mut cursor.insts, rhs_ptr, cur_i);
        let byte_eq = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, bl, br);
        completed.push(Block {
            id: body_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: byte_eq,
                then_bb: step_bb,
                then_args: vec![],
                else_bb: mismatch_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = mismatch_bb;
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: eq_addr,
                offset: 0,
                val: false_v,
                flags: MemFlags::natural(),
            },
        });
        completed.push(Block {
            id: mismatch_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Jump {
                target: exit_bb,
                args: vec![],
            },
        });

        cursor.cur_bb_id = step_bb;
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let next_i = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: cur_i,
                rhs: one,
            },
        );
        self.store_i64(&mut cursor.insts, idx_addr, next_i);
        completed.push(Block {
            id: step_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Jump {
                target: head_bb,
                args: vec![],
            },
        });

        cursor.cur_bb_id = exit_bb;
        cursor.block_vals = saved_vals;
        let res = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(res, Ty::I8)],
            op: Op::Load {
                addr: eq_addr,
                offset: 0,
                ty: Ty::I8,
                flags: MemFlags::natural(),
            },
        });
        if matches!(op, radix_mir::MirBinOp::NotEq) {
            self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, res, true_v)
        } else {
            res
        }
    }
}

fn encode_key_desc_node_ext(
    lowerer: &FnLowerer<'_>,
    repr: &ValueRepr,
    out: &mut Vec<u8>,
    depth: u32,
) -> bool {
    if depth > 16 {
        return false;
    }
    match repr {
        ValueRepr::Physical(layout) => match &layout.kind {
            AggregateLayoutKind::Struct { fields, .. } => {
                out.extend_from_slice(&2u32.to_le_bytes()); // KEY_DESC_STRUCT
                let Ok(count) = u32::try_from(fields.len()) else {
                    return false;
                };
                out.extend_from_slice(&count.to_le_bytes());
                for f in fields {
                    out.extend_from_slice(&f.offset.to_le_bytes());
                    if !encode_key_desc_node_ext(lowerer, &f.repr, out, depth + 1) {
                        return false;
                    }
                }
                true
            }
            AggregateLayoutKind::Tuple(members) => {
                out.extend_from_slice(&2u32.to_le_bytes()); // KEY_DESC_STRUCT
                let Ok(count) = u32::try_from(members.len()) else {
                    return false;
                };
                out.extend_from_slice(&count.to_le_bytes());
                for m in members {
                    out.extend_from_slice(&m.offset.to_le_bytes());
                    if !encode_key_desc_node_ext(lowerer, &m.repr, out, depth + 1) {
                        return false;
                    }
                }
                true
            }
            AggregateLayoutKind::Enum { variants, .. } => {
                let Ok(count) = u32::try_from(variants.len()) else {
                    return false;
                };
                out.extend_from_slice(&6u32.to_le_bytes()); // KEY_DESC_TAGGED
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&count.to_le_bytes());
                for variant in variants {
                    let (Ok(tag), Ok(count)) = (
                        u32::try_from(variant.tag),
                        u32::try_from(variant.fields.len()),
                    ) else {
                        return false;
                    };
                    out.extend_from_slice(&tag.to_le_bytes());
                    out.extend_from_slice(&count.to_le_bytes());
                    for field in &variant.fields {
                        out.extend_from_slice(&field.offset.to_le_bytes());
                        if !encode_key_desc_node_ext(lowerer, &field.repr, out, depth + 1) {
                            return false;
                        }
                    }
                }
                true
            }
            AggregateLayoutKind::Union {
                payload_offset,
                members,
            } => {
                let Ok(count) = u32::try_from(members.len()) else {
                    return false;
                };
                out.extend_from_slice(&6u32.to_le_bytes()); // KEY_DESC_TAGGED
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&count.to_le_bytes());
                for member in members {
                    let Ok(tag) = u32::try_from(member.tag) else {
                        return false;
                    };
                    out.extend_from_slice(&tag.to_le_bytes());
                    let present = !matches!(member.repr, ValueRepr::Nil);
                    out.extend_from_slice(&u32::from(present).to_le_bytes());
                    if present {
                        out.extend_from_slice(&payload_offset.to_le_bytes());
                        if !encode_key_desc_node_ext(lowerer, &member.repr, out, depth + 1) {
                            return false;
                        }
                    }
                }
                true
            }
            AggregateLayoutKind::Option {
                payload_offset,
                payload,
                ..
            } => {
                out.extend_from_slice(&3u32.to_le_bytes()); // KEY_DESC_OPTION
                out.extend_from_slice(&0u32.to_le_bytes()); // tag_offset
                out.extend_from_slice(&payload_offset.to_le_bytes());
                encode_key_desc_node_ext(lowerer, payload, out, depth + 1)
            }
            _ => false,
        },
        ValueRepr::Handle(HandleKind::BoxedStruct(def)) => {
            let Ok(layout) = crate::deep_copy::unbox_nominal_for_ty(
                lowerer.mir_ctx,
                HandleKind::BoxedStruct(*def),
                None,
                &lowerer.name,
                lowerer.channel_handles,
            ) else {
                return false;
            };
            out.extend_from_slice(&4u32.to_le_bytes()); // KEY_DESC_DEREF_PTR
            encode_key_desc_node_ext(lowerer, &ValueRepr::Physical(layout), out, depth + 1)
        }
        ValueRepr::Scalar(_)
        | ValueRepr::Handle(
            HandleKind::Text | HandleKind::Ascii | HandleKind::Inf | HandleKind::Instant,
        ) => {
            let kind = crate::ad_routes::container_abi_value_kind(repr);
            out.extend_from_slice(&1u32.to_le_bytes()); // KEY_DESC_LEAF
            out.extend_from_slice(&kind.to_le_bytes());
            true
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "extra_types_test.rs"]
mod tests;
