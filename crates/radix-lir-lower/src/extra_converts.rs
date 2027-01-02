//! Additional `MirConversion` routes closing the gap between `containers.rs`
//! and the CLIF oracle in `crates/radix-mir-clif/src/lower/convert.rs`.
//!
//! Dispatched from `containers.rs::lower_container_convert`. Reuses existing
//! `radix-abi` / `faber-rt-v1` symbols (only `SYMBOL_INF_PACK` is imported here
//! in addition to imports already defined in `layout.rs` and `numerics.rs`).
//!
//! Covered routes:
//! 1. Same-width `Bits <-> Float / Int` with `recovery`, `recovery_block`, or
//!    conversion error channels (fixes `collections.rs` routing `Bits <-> Float`
//!    through numeric float<->int rounding when `recovery` is present).
//! 2. `String / BoundedString / Ascii / BoundedAscii -> Bool` matching the
//!    runtime's active code-locale `true`/`false` words via `text_i1` + `text_eq`.
//! 3. `Int / Inf -> BoundedAscii { capacity } via hex|bin|oct` (zero-padded
//!    lowercase digits, failing closed on negative sources or width overflow).
//! 4. `String / BoundedString / Ascii / BoundedAscii -> list<b8|b16|b32>` and
//!    `list<b8|b16|b32> -> String` (UTF-8 / UTF-16 / UTF-32 encode & decode with
//!    full surrogate/overlong/range validation in pure LIR).
//! 5. `list<T> / RangedArray<T> -> BoundedArray`, `BoundedArray -> BoundedArray`
//!    capacity resize, and `BoundedArray -> list<T>`.
//! 6. `Bytes / BoundedBytes <-> list<b8>`, `Bytes -> BoundedBytes` (exact width),
//!    `BoundedBytes -> Bytes`, and little/big-endian scalar read/write
//!    (`via le|be`) for 1/2/4/8-byte integers, bits, `f32`, and `f64`.
//! 7. `Handle(Value)` (`valor`) extractions for `Scalar`, `Float` (widening
//!    boxed `int`), `Text`, `BoundedString`, `Ascii`, `BoundedAscii`, `Bytes`,
//!    `RuntimeArray` (via `SYMBOL_VALOR_GET_ARRAY_OR`), `Map`/`Ledger` (with
//!    element validation and `int -> float` widening), and `BoxedStruct`/`Struct`
//!    (in `valor_struct.rs`).
//! 8. `Int -> BoundedString{1} | BoundedAscii{1}` (`via code` and bare digit,
//!    in `valor_struct.rs`).

#[path = "bytes_regroup.rs"]
mod bytes_regroup;
#[path = "utf_codec.rs"]
mod utf_codec;
#[path = "valor_struct.rs"]
mod valor_struct;

use crate::aggregate::LoweredValue;
use crate::collections::{bool_info, i64_info};
use crate::conversion_errors::{ConversionFailureSource, LABEL_FLOAT, LABEL_INT, LABEL_TEXT};
use crate::layout::{
    AggregateLayoutKind, HandleKind, ImportTable, PhysicalLayout, ValueRepr, peel_aliases,
};
use crate::numerics::{any_float_format, pack_float_format};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_abi::{
    SYMBOL_INF_PACK, SYMBOL_VALOR_GET_ARRAY_OR, SYMBOL_VALOR_GET_ASCII_OR,
    SYMBOL_VALOR_GET_OCTETI_OR, VALOR_CLASS_BIVALENS,
};
use radix_lir::{
    BitOp, Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, ImportId, Inst, IntBinOp,
    MemFlags, Op, Term, Ty, ValId,
};
use radix_mir_core::{MirConversion, MirOperand, MirPlace, MirValueId};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{FloatFormat, IndexExpr, NumericWidth, Primitive, Type, TypeId};
use std::collections::HashMap;

const LABEL_VALUE: &str = "valor";
const LABEL_BOOL: &str = "bivalens";
const LABEL_ASCII: &str = "ascii";
const LABEL_LIST: &str = "lista";
const LABEL_BYTES: &str = "list<b8>";
const LABEL_MAP: &str = "tabula";

type BlockVals = HashMap<MirValueId, LoweredValue>;

impl ImportTable {
    /// `__faber_rt_v1_inf_pack(arena, value, width: i64, radix: i32) -> *const u8`.
    pub(crate) fn inf_pack(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INF_PACK,
            vec![Ty::Ptr, Ty::I64, Ty::I32],
            vec![Ty::Ptr],
        )
    }

    /// `__faber_rt_v1_valor_get_ascii_or(arena, val, fallback) -> *const u8`.
    pub(crate) fn value_get_ascii_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_ASCII_OR,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    /// `__faber_rt_v1_valor_get_octeti_or(arena, val, fallback) -> *const u8`.
    pub(crate) fn value_get_octeti_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_OCTETI_OR,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    /// `__faber_rt_v1_valor_get_array_or(arena, val, fallback) -> *mut RtArray`.
    pub(crate) fn value_get_array_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_ARRAY_OR,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

#[derive(Clone, Copy)]
struct XFail {
    variant: &'static str,
    from: &'static str,
    to: &'static str,
    msg_val: Option<ValId>,
    msg_str: Option<&'static str>,
}

const fn xf(from: &'static str, to: &'static str) -> XFail {
    XFail {
        variant: "Failed",
        from,
        to,
        msg_val: None,
        msg_str: None,
    }
}

const fn xf_msg(from: &'static str, to: &'static str, msg: &'static str) -> XFail {
    XFail {
        variant: "Failed",
        from,
        to,
        msg_val: None,
        msg_str: Some(msg),
    }
}

const fn xo_val(from: &'static str, to: &'static str, msg_val: Option<ValId>) -> XFail {
    XFail {
        variant: "OutOfRange",
        from,
        to,
        msg_val,
        msg_str: None,
    }
}

pub(super) fn fresh(id: BlockId, block_vals: BlockVals) -> BlockCursor {
    BlockCursor {
        cur_bb_id: id,
        cur_bb_params: vec![],
        insts: Vec::new(),
        block_vals,
    }
}

pub(super) fn seal_jmp(
    c: &mut BlockCursor,
    out: &mut Vec<Block>,
    target: BlockId,
    next: BlockId,
    v: BlockVals,
) {
    let old = std::mem::replace(c, fresh(next, v));
    out.push(Block {
        id: old.cur_bb_id,
        hint: BlockHint::Normal,
        params: old.cur_bb_params,
        insts: old.insts,
        term: Term::Jump {
            target,
            args: vec![],
        },
    });
}

pub(super) fn seal_br(
    c: &mut BlockCursor,
    out: &mut Vec<Block>,
    cond: ValId,
    t: BlockId,
    e: BlockId,
    next: BlockId,
    v: BlockVals,
) {
    let old = std::mem::replace(c, fresh(next, v));
    out.push(Block {
        id: old.cur_bb_id,
        hint: BlockHint::Normal,
        params: old.cur_bb_params,
        insts: old.insts,
        term: Term::Branch {
            cond,
            then_bb: t,
            then_args: vec![],
            else_bb: e,
            else_args: vec![],
        },
    });
}

fn is_b8_like(r: &ValueRepr) -> bool {
    matches!(r, ValueRepr::Scalar(s) if s.bit_width == 8 && (s.is_raw_bits() || s.is_unsigned()))
}

fn bounded_of(r: &ValueRepr) -> Option<(&PhysicalLayout, &ValueRepr, u32, u32, u32)> {
    match r {
        ValueRepr::Physical(
            l @ PhysicalLayout {
                kind:
                    AggregateLayoutKind::BoundedArray {
                        elem,
                        capacity,
                        elem_stride,
                        data_offset,
                    },
                ..
            },
        ) => Some((l, elem.as_ref(), *capacity, *elem_stride, *data_offset)),
        _ => None,
    }
}

impl FnLowerer<'_> {
    /// Entry point dispatched at the end of `containers.rs::lower_container_convert`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_lower_extra_convert(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let (Some(src_ty), Some(dst_ty)) = (
            peel_aliases(self.mir_ctx, conv.source_ty.semantic_id()),
            peel_aliases(self.mir_ctx, conv.target_ty.semantic_id()),
        ) else {
            return Ok(false);
        };
        if self.try_lower_channel_materialize_extra(
            dest, conv, arg, src_ty, dst_ty, src_r, dst_r, cur, comp,
        )? || self.xconv_bits(dest, conv, arg, src_r, dst_r, cur, comp)?
            || self.xconv_text_bool(dest, conv, arg, src_r, dst_r, cur, comp)?
            || self.xconv_int_to_char(dest, conv, arg, dst_ty, src_r, dst_r, cur, comp)?
            || self.xconv_pack_ascii(dest, conv, arg, src_ty, dst_ty, src_r, cur, comp)?
            || self.xconv_text_bits_list(dest, conv, arg, src_r, dst_r, cur, comp)?
            || self.xconv_bounded_array(dest, conv, arg, src_ty, src_r, dst_r, cur, comp)?
            || self.xconv_bytes_regroup(dest, conv, arg, src_ty, dst_ty, src_r, dst_r, cur, comp)?
            || self.xconv_bytes_endian(dest, conv, arg, src_ty, dst_ty, src_r, dst_r, cur, comp)?
            || self.xconv_valor(dest, conv, arg, src_ty, dst_ty, src_r, dst_r, cur, comp)?
            || self.xconv_int_to_ascii(dest, conv, arg, dst_ty, src_r, dst_r, cur, comp)?
            || self.xconv_option_valor(dest, conv, arg, src_ty, dst_ty, src_r, dst_r, cur, comp)?
            || self.xconv_collection_convert(
                dest, conv, arg, src_ty, dst_ty, src_r, dst_r, cur, comp,
            )?
        {
            return Ok(true);
        }
        Ok(false)
    }
    // -----------------------------------------------------------------------
    // Shared micro-helpers
    // -----------------------------------------------------------------------

    fn param_word(&self, conv: &MirConversion, match_fn: fn(&str) -> bool) -> Option<String> {
        let i = self.interner?;
        conv.params
            .iter()
            .map(|s| i.resolve(*s))
            .find(|w| match_fn(w))
            .map(str::to_owned)
    }

    fn resolve_endian(&self, conv: &MirConversion, width_bytes: u32) -> Option<Endian> {
        let found = self
            .param_word(conv, |w| matches!(w, "le" | "be"))
            .map(|w| {
                if w == "be" {
                    Endian::Big
                } else {
                    Endian::Little
                }
            });
        if width_bytes == 1 {
            found.or(Some(Endian::Little))
        } else {
            found
        }
    }

    fn resolve_radix(&self, conv: &MirConversion) -> Option<i32> {
        match self
            .param_word(conv, |w| matches!(w, "hex" | "bin" | "oct"))?
            .as_str()
        {
            "hex" => Some(16),
            "bin" => Some(2),
            "oct" => Some(8),
            _ => None,
        }
    }

    pub(super) fn slot_addr(&mut self, insts: &mut Vec<Inst>, size: u32, align: u32) -> ValId {
        self.slot_addr_origin(insts, size, align).0
    }

    pub(super) fn slot_addr_origin(
        &mut self,
        insts: &mut Vec<Inst>,
        size: u32,
        align: u32,
    ) -> (ValId, crate::aggregate::PhysicalOrigin) {
        let slot = self.alloc_layout_slot(size, align);
        let addr = self.emit_stack_addr(insts, slot);
        (addr, crate::aggregate::PhysicalOrigin::FreshSlot(slot))
    }

    pub(super) fn i64_slot(&mut self, insts: &mut Vec<Inst>, init: i64) -> ValId {
        let addr = self.slot_addr(insts, 8, 8);
        let v = self.emit_const(insts, Constant::I64(init));
        self.store_i64(insts, addr, v);
        addr
    }

    pub(super) fn i64_bin(
        &mut self,
        insts: &mut Vec<Inst>,
        op: IntBinOp,
        a: ValId,
        b: ValId,
    ) -> ValId {
        self.emit_tagged(insts, Ty::I64, Op::IntBin { op, lhs: a, rhs: b })
    }

    pub(super) fn i64_add(&mut self, insts: &mut Vec<Inst>, a: ValId, imm: i64) -> ValId {
        let c = self.emit_const(insts, Constant::I64(imm));
        self.i64_bin(insts, IntBinOp::Add, a, c)
    }

    pub(super) fn i64_sub(&mut self, insts: &mut Vec<Inst>, a: ValId, imm: i64) -> ValId {
        let c = self.emit_const(insts, Constant::I64(imm));
        self.i64_bin(insts, IntBinOp::Sub, a, c)
    }

    pub(super) fn bit_i(&mut self, insts: &mut Vec<Inst>, op: BitOp, a: ValId, imm: i64) -> ValId {
        let c = self.emit_const(insts, Constant::I64(imm));
        self.emit_bit(insts, op, Ty::I64, a, c)
    }

    pub(super) fn cmp_i(&mut self, insts: &mut Vec<Inst>, op: CmpOp, a: ValId, imm: i64) -> ValId {
        let c = self.emit_const(insts, Constant::I64(imm));
        self.emit_cmp(insts, op, a, c)
    }

    pub(super) fn and_i8(&mut self, insts: &mut Vec<Inst>, a: ValId, b: ValId) -> ValId {
        self.emit_bit(insts, BitOp::And, Ty::I8, a, b)
    }

    pub(super) fn or_i8(&mut self, insts: &mut Vec<Inst>, a: ValId, b: ValId) -> ValId {
        self.emit_bit(insts, BitOp::Or, Ty::I8, a, b)
    }

    pub(super) fn ld_u8(&mut self, insts: &mut Vec<Inst>, addr: ValId, offset: i32) -> ValId {
        let v = self.alloc_val();
        insts.push(Inst {
            results: vec![(v, Ty::I8)],
            op: Op::Load {
                addr,
                offset,
                ty: Ty::I8,
                flags: MemFlags::natural(),
            },
        });
        v
    }

    pub(super) fn ld_u8_z(&mut self, insts: &mut Vec<Inst>, base: ValId, off: i32) -> ValId {
        let v = self.ld_u8(insts, base, off);
        self.emit_convert(insts, ConvertOp::ZExt, v, Ty::I64)
    }

    pub(super) fn st_u8(&mut self, insts: &mut Vec<Inst>, addr: ValId, offset: i32, val: ValId) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    pub(super) fn st_ptr(&mut self, insts: &mut Vec<Inst>, addr: ValId, val: ValId) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: 0,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    pub(super) fn ptr_add(&mut self, insts: &mut Vec<Inst>, base: ValId, off: ValId) -> ValId {
        let v = self.alloc_val();
        insts.push(Inst {
            results: vec![(v, Ty::Ptr)],
            op: Op::PtrAdd { base, offset: off },
        });
        v
    }

    pub(super) fn arena_buf(&mut self, insts: &mut Vec<Inst>, size: ValId, align: i64) -> ValId {
        let al = self.emit_const(insts, Constant::I64(align));
        let imp = self.imports.arena_alloc();
        self.call_rt_import_val(insts, imp, &[size, al], Ty::Ptr)
    }

    pub(super) fn ab<const N: usize>(&mut self) -> [BlockId; N] {
        std::array::from_fn(|_| self.alloc_block())
    }

    fn expect_handle_ptr(
        &mut self,
        arg: &MirOperand,
        src_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match self.lower_typed_operand(arg, cur, comp, Some(src_r))? {
            LoweredValue::Handle { ptr, .. } => Ok(ptr),
            _ => Err(refuse("runtime-call-convert", &self.name)),
        }
    }

    fn expect_array_handle(
        &mut self,
        arg: &MirOperand,
        src_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match self.lower_typed_operand(arg, cur, comp, Some(src_r))? {
            LoweredValue::RuntimeArray { handle, .. } => Ok(handle),
            _ => Err(refuse("runtime-call-convert", &self.name)),
        }
    }

    fn expect_phys_addr(
        &mut self,
        arg: &MirOperand,
        src_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match self.lower_typed_operand(arg, cur, comp, Some(src_r))? {
            LoweredValue::Physical { addr, .. } => Ok(addr),
            _ => Err(refuse("runtime-call-convert", &self.name)),
        }
    }

    fn literal_cap(&self, ty: TypeId) -> (Option<i64>, Option<i64>) {
        let idx = |id| match self.types.get_index(id) {
            IndexExpr::Literal(c) => i64::try_from(*c).ok(),
            _ => None,
        };
        match self.types.get(ty) {
            Type::BoundedString { capacity } => (idx(*capacity), None),
            Type::BoundedAscii { capacity } => (None, idx(*capacity)),
            _ => (None, None),
        }
    }

    fn bounded_bytes_cap(&self, ty: TypeId) -> Option<i64> {
        match self.types.get(ty) {
            Type::BoundedBytes { capacity } => match self.types.get_index(*capacity) {
                IndexExpr::Literal(c) => i64::try_from(*c).ok(),
                _ => None,
            },
            _ => None,
        }
    }

    /// Branch on `failed` with `recovery_block`, lazy `recovery`, error channel, or exit-65 trap.
    #[allow(clippy::too_many_arguments)]
    fn xconv_branch<F>(
        &mut self,
        failed: ValId,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        dst_r: &ValueRepr,
        f: XFail,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
        build_ok: F,
    ) -> Result<(), LowerError>
    where
        F: FnOnce(&mut Self, &mut BlockCursor, &mut Vec<Block>) -> Result<LoweredValue, LowerError>,
    {
        let saved = cur.block_vals.clone();
        if let Some(rec_bb) = conv.recovery_block {
            let (tgt, ok_bb) = (self.resolve_block(rec_bb)?, self.alloc_block());
            seal_br(cur, comp, failed, tgt, ok_bb, ok_bb, saved);
            let ok_v = build_ok(self, cur, comp)?;
            return self.write_opt_dest(dest, ok_v, cur, comp);
        }
        if let Some(rec_op) = conv.recovery.as_ref() {
            let (ok_bb, fail_bb, done_bb) =
                (self.alloc_block(), self.alloc_block(), self.alloc_block());
            seal_br(cur, comp, failed, fail_bb, ok_bb, ok_bb, saved.clone());
            let ok_v = build_ok(self, cur, comp)?;
            self.write_opt_dest(dest, ok_v, cur, comp)?;
            seal_jmp(cur, comp, done_bb, fail_bb, saved.clone());
            let fb_v = self.lower_typed_operand(rec_op, cur, comp, Some(dst_r))?;
            self.write_opt_dest(dest, fb_v, cur, comp)?;
            seal_jmp(cur, comp, done_bb, done_bb, saved);
            return Ok(());
        }
        let (ok_bb, fail_bb) = (self.alloc_block(), self.alloc_block());
        seal_br(cur, comp, failed, fail_bb, ok_bb, fail_bb, saved.clone());
        let err_msg = match (f.msg_val, f.msg_str) {
            (Some(v), _) => Some(v),
            (None, Some(s))
                if !self.is_conversion_error_channel()
                    || matches!(
                        self.err_repr,
                        Some(ValueRepr::Handle(HandleKind::Text | HandleKind::Value))
                    ) =>
            {
                let id = self.data.intern_text(s);
                Some(self.emit_data_addr(&mut cur.insts, id))
            }
            _ => None,
        };
        let src = ConversionFailureSource::Fault {
            variant: f.variant,
            from: f.from,
            to: f.to,
            err_msg,
        };
        let term = self.emit_conversion_failure_term(src, cur, comp)?;
        let old = std::mem::replace(cur, fresh(ok_bb, saved));
        comp.push(Block {
            id: old.cur_bb_id,
            hint: BlockHint::Cold,
            params: old.cur_bb_params,
            insts: old.insts,
            term,
        });
        let ok_v = build_ok(self, cur, comp)?;
        self.write_opt_dest(dest, ok_v, cur, comp)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_fail_if(
        &mut self,
        cond: ValId,
        from: &'static str,
        to: &'static str,
        msg: &str,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let id = self.data.intern_text(msg);
        let p = self.emit_data_addr(&mut cur.insts, id);
        let src = ConversionFailureSource::Fault {
            variant: "Failed",
            from,
            to,
            err_msg: Some(p),
        };
        self.emit_conversion_failure(cond, src, cur, comp)
    }

    pub(crate) fn copy_list_to_bytes(
        &mut self,
        handle: ValId,
        len: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let total = self.i64_add(&mut cur.insts, len, 8);
        let buf = self.arena_buf(&mut cur.insts, total, 8);
        self.store_i64(&mut cur.insts, buf, len);
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        let idx = self.i64_slot(&mut cur.insts, 0);
        self.emit_spread_loop(cur, comp, idx, len, |this, i, bc, _| {
            let w = this.emit_array_get(&mut bc.insts, handle, i);
            let b = this.emit_convert(&mut bc.insts, ConvertOp::Trunc, w, Ty::I8);
            let p = this.ptr_add(&mut bc.insts, data, i);
            this.st_u8(&mut bc.insts, p, 0, b);
            Ok(())
        })?;
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_bits(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let (ValueRepr::Scalar(s), ValueRepr::Scalar(d)) = (src_r, dst_r) else {
            return Ok(false);
        };
        let has_rc = conv.recovery.is_some()
            || conv.recovery_block.is_some()
            || (conv.store.is_none() && self.is_conversion_error_channel());
        if !has_rc || !conv.params.is_empty() || s.bit_width != d.bit_width || s.bit_width > 64 {
            return Ok(false);
        }
        let bf = (s.is_raw_bits() && d.ty.is_float()) || (s.ty.is_float() && d.is_raw_bits());
        let bi = (s.is_raw_bits()
            && !d.ty.is_float()
            && !d.is_raw_bits()
            && d.policy != ScalarPolicy::Bool)
            || (!s.ty.is_float()
                && !s.is_raw_bits()
                && s.policy != ScalarPolicy::Bool
                && d.is_raw_bits());
        if !bf && !bi {
            return Ok(false);
        }
        if bf
            && !matches!(
                (s.ty, d.ty),
                (Ty::I32, Ty::F32) | (Ty::F32, Ty::I32) | (Ty::I64, Ty::F64) | (Ty::F64, Ty::I64)
            )
        {
            return Ok(false);
        }
        let (src, _) = self.lower_scalar_operand(arg, cur, comp, Some(*s))?;
        let out = if bf {
            self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, src, d.ty)
        } else {
            self.canonicalize(&mut cur.insts, src, *d)
        };
        self.write_opt_dest(dest, LoweredValue::Scalar(out, *d), cur, comp)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_text_bool(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        if !matches!(
            src_r,
            ValueRepr::Handle(HandleKind::Text | HandleKind::Ascii)
        ) || !matches!(dst_r, ValueRepr::Scalar(i) if i.policy == ScalarPolicy::Bool)
        {
            return Ok(false);
        }
        let tp = self.lower_text_arg(arg, cur, comp)?;
        let (t1, f0) = (
            self.emit_const(&mut cur.insts, Constant::I8(1)),
            self.emit_const(&mut cur.insts, Constant::I8(0)),
        );
        let ti1 = self.imports.text_i1();
        let tw = self.call_rt_import_val(&mut cur.insts, ti1, &[t1], Ty::Ptr);
        let fw = self.call_rt_import_val(&mut cur.insts, ti1, &[f0], Ty::Ptr);
        let eq = self.imports.text_eq();
        let is_t = self.call_rt_import_val(&mut cur.insts, eq, &[tp, tw], Ty::I8);
        let is_f = self.call_rt_import_val(&mut cur.insts, eq, &[tp, fw], Ty::I8);
        let valid = self.or_i8(&mut cur.insts, is_t, is_f);
        let failed = self.emit_cmp(&mut cur.insts, CmpOp::Eq, valid, f0);
        let dr = ValueRepr::Scalar(bool_info());
        self.xconv_branch(
            failed,
            dest,
            conv,
            &dr,
            xf(LABEL_TEXT, LABEL_BOOL),
            cur,
            comp,
            |_, _, _| Ok(LoweredValue::Scalar(is_t, bool_info())),
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_pack_ascii(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_ty: TypeId,
        dst_ty: TypeId,
        src_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let (_, Some(cap)) = self.literal_cap(dst_ty) else {
            return Ok(false);
        };
        let Some(radix) = self.resolve_radix(conv) else {
            return Ok(false);
        };
        let dst_r = ValueRepr::Handle(HandleKind::Ascii);
        if matches!(
            self.types.get(src_ty),
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
        ) && matches!(src_r, ValueRepr::Handle(HandleKind::Inf))
        {
            let inf = self.expect_handle_ptr(arg, src_r, cur, comp)?;
            let neg_imp = self.imports.inf_negative();
            let neg = self.call_rt_import_val(&mut cur.insts, neg_imp, &[inf], Ty::I8);
            self.finish_pack(inf, neg, cap, radix, "inf", dest, conv, &dst_r, cur, comp)?;
            return Ok(true);
        }
        let ValueRepr::Scalar(si) = *src_r else {
            return Ok(false);
        };
        if si.ty.is_float() || si.policy == ScalarPolicy::Bool || si.bit_width > 64 {
            return Ok(false);
        }
        let (src, _) = self.lower_scalar_operand(arg, cur, comp, Some(si))?;
        if si.is_unsigned() && si.bit_width == 64 {
            let (ascii_ptr, ovf) = self.pack_u64_ascii(src, cap, radix, cur, comp);
            let msg = (!self.is_conversion_error_channel()).then(|| {
                let id = self.data.intern_text(trap_text::ASCII_PACK_WIDTH_OVERFLOW);
                self.emit_data_addr(&mut cur.insts, id)
            });
            self.xconv_branch(
                ovf,
                dest,
                conv,
                &dst_r,
                xo_val(LABEL_INT, LABEL_ASCII, msg),
                cur,
                comp,
                |_, _, _| {
                    Ok(LoweredValue::Handle {
                        ptr: ascii_ptr,
                        kind: HandleKind::Ascii,
                    })
                },
            )?;
            return Ok(true);
        }
        let s64 = self.fit_extend(&mut cur.insts, src, si, Ty::I64);
        let neg = if si.is_signed_int() {
            self.cmp_i(&mut cur.insts, CmpOp::SLt, s64, 0)
        } else {
            self.emit_const(&mut cur.insts, Constant::I8(0))
        };
        let inf_imp = self.imports.inf_int();
        let inf = self.call_rt_import_val(&mut cur.insts, inf_imp, &[s64], Ty::Ptr);
        self.finish_pack(
            inf, neg, cap, radix, LABEL_INT, dest, conv, &dst_r, cur, comp,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_pack(
        &mut self,
        inf: ValId,
        neg: ValId,
        cap: i64,
        radix: i32,
        from: &'static str,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let w = self.emit_const(&mut cur.insts, Constant::I64(cap));
        let r = self.emit_const(&mut cur.insts, Constant::I32(radix));
        let imp = self.imports.inf_pack();
        let packed = self.call_rt_import_val(&mut cur.insts, imp, &[inf, w, r], Ty::Ptr);
        let null_p = self.emit_const(&mut cur.insts, Constant::NullPtr);
        let ovf = self.emit_cmp(&mut cur.insts, CmpOp::Eq, packed, null_p);
        let failed = self.or_i8(&mut cur.insts, neg, ovf);
        let msg = (!self.is_conversion_error_channel()).then(|| {
            let ni = self.data.intern_text(trap_text::ASCII_PACK_NEGATIVE_SOURCE);
            let oi = self.data.intern_text(trap_text::ASCII_PACK_WIDTH_OVERFLOW);
            let np = self.emit_data_addr(&mut cur.insts, ni);
            let op = self.emit_data_addr(&mut cur.insts, oi);
            self.emit_select(&mut cur.insts, Ty::Ptr, neg, np, op)
        });
        self.xconv_branch(
            failed,
            dest,
            conv,
            dst_r,
            xo_val(from, LABEL_ASCII, msg),
            cur,
            comp,
            |this, c, _| {
                let imp = this.imports.ascii_from_text();
                let ptr = this.call_rt_import_val(&mut c.insts, imp, &[packed], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Ascii,
                })
            },
        )
    }

    fn pack_u64_ascii(
        &mut self,
        val: ValId,
        cap: i64,
        radix: i32,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> (ValId, ValId) {
        let total = self.emit_const(&mut cur.insts, Constant::I64(cap.saturating_add(1)));
        let buf = self.arena_buf(&mut cur.insts, total, 1);
        let cap_v = self.emit_const(&mut cur.insts, Constant::I64(cap));
        let nul = self.ptr_add(&mut cur.insts, buf, cap_v);
        let z8 = self.emit_const(&mut cur.insts, Constant::I8(0));
        self.st_u8(&mut cur.insts, nul, 0, z8);
        let rem_addr = self.i64_slot(&mut cur.insts, 0);
        self.store_i64(&mut cur.insts, rem_addr, val);
        let pos_addr = self.i64_slot(&mut cur.insts, cap);
        let rv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(radix)));
        let [head, body, exit] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, head, head, saved.clone());
        let pos = self.load_i64(&mut cur.insts, pos_addr);
        let cont = self.cmp_i(&mut cur.insts, CmpOp::SGt, pos, 0);
        seal_br(cur, comp, cont, body, exit, body, saved.clone());
        let np = self.i64_sub(&mut cur.insts, pos, 1);
        self.store_i64(&mut cur.insts, pos_addr, np);
        let r = self.load_i64(&mut cur.insts, rem_addr);
        let d = self.i64_bin(&mut cur.insts, IntBinOp::URem, r, rv);
        let nr = self.i64_bin(&mut cur.insts, IntBinOp::UDiv, r, rv);
        self.store_i64(&mut cur.insts, rem_addr, nr);
        let dec = self.cmp_i(&mut cur.insts, CmpOp::ULt, d, 10);
        let dc = self.i64_add(&mut cur.insts, d, i64::from(b'0'));
        let hc = self.i64_add(&mut cur.insts, d, i64::from(b'a' - 10));
        let ch64 = self.emit_select(&mut cur.insts, Ty::I64, dec, dc, hc);
        let ch8 = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, ch64, Ty::I8);
        let p = self.ptr_add(&mut cur.insts, buf, np);
        self.st_u8(&mut cur.insts, p, 0, ch8);
        seal_jmp(cur, comp, head, exit, saved);
        let left = self.load_i64(&mut cur.insts, rem_addr);
        (buf, self.cmp_i(&mut cur.insts, CmpOp::Ne, left, 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_text_bits_list(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let bits_elem = |r: &ValueRepr| match r {
            ValueRepr::RuntimeArray(info) => match info.elem.as_ref() {
                ValueRepr::Scalar(s) if s.is_raw_bits() && matches!(s.bit_width, 8 | 16 | 32) => {
                    Some((s.bit_width, info.value_kind))
                }
                _ => None,
            },
            _ => None,
        };
        if matches!(
            src_r,
            ValueRepr::Handle(HandleKind::Text | HandleKind::Ascii)
        ) && let ValueRepr::RuntimeArray(info) = dst_r
            && let Some((w, kind)) = bits_elem(dst_r)
        {
            if w == 8 {
                if conv.recovery.is_none() && conv.recovery_block.is_none() {
                    return Ok(false);
                }
                let p = self.lower_text_arg(arg, cur, comp)?;
                let imp = self.imports.text_bytes_list();
                let out = self.call_rt_import_val(&mut cur.insts, imp, &[p], Ty::Ptr);
                self.write_opt_dest(
                    dest,
                    LoweredValue::RuntimeArray {
                        handle: out,
                        info: info.clone(),
                    },
                    cur,
                    comp,
                )?;
                return Ok(true);
            }
            let tp = self.lower_text_arg(arg, cur, comp)?;
            let out = self.encode_utf8_list(tp, w, kind, cur, comp);
            self.write_opt_dest(
                dest,
                LoweredValue::RuntimeArray {
                    handle: out,
                    info: info.clone(),
                },
                cur,
                comp,
            )?;
            return Ok(true);
        }
        if matches!(dst_r, ValueRepr::Handle(HandleKind::Text))
            && let Some((w, _)) = bits_elem(src_r)
        {
            let handle = self.expect_array_handle(arg, src_r, cur, comp)?;
            let (buf, failed) = match w {
                8 => self.decode_utf8_list(handle, cur, comp)?,
                16 => self.decode_utf16_list(handle, cur, comp),
                _ => self.decode_utf32_list(handle, cur, comp),
            };
            let from = if w == 8 { LABEL_BYTES } else { "bits list" };
            self.xconv_branch(
                failed,
                dest,
                conv,
                dst_r,
                xf(from, LABEL_TEXT),
                cur,
                comp,
                |this, c, _| {
                    let imp = this.imports.text_from_bytes();
                    let ptr = this.call_rt_import_val(&mut c.insts, imp, &[buf], Ty::Ptr);
                    Ok(LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    })
                },
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_bounded_array(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_ty: TypeId,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        if let (Some((_, se, _, ss, sof)), ValueRepr::Handle(HandleKind::Value)) =
            (bounded_of(src_r), dst_r)
        {
            let sa = self.expect_phys_addr(arg, src_r, cur, comp)?;
            let vp = self.box_bounded_array_to_valor(sa, src_ty, se, ss, sof, 0, cur, comp)?;
            self.write_opt_dest(
                dest,
                LoweredValue::Handle {
                    ptr: vp,
                    kind: HandleKind::Value,
                },
                cur,
                comp,
            )?;
            return Ok(true);
        }
        if let (ValueRepr::RuntimeArray(si), Some((dl, de, cap, ds, dof))) =
            (src_r, bounded_of(dst_r))
            && si.elem.as_ref() == de
        {
            let handle = self.expect_array_handle(arg, src_r, cur, comp)?;
            let len = self.emit_array_length(&mut cur.insts, handle);
            let bad = self.cmp_i(&mut cur.insts, CmpOp::UGt, len, i64::from(cap));
            let (dlc, ec) = (dl.clone(), de.clone());
            let f = xf_msg(LABEL_LIST, LABEL_LIST, trap_text::LIST_TO_BOUNDED_FAILED);
            self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |this, c, cp| {
                this.fill_bounded_from_array(handle, len, dlc, ec, ds, dof, c, cp)
            })?;
            return Ok(true);
        }
        if let (Some((_, se, _, ss, sof)), Some((dl, de, cap, ds, dof))) =
            (bounded_of(src_r), bounded_of(dst_r))
            && se == de
        {
            let sa = self.expect_phys_addr(arg, src_r, cur, comp)?;
            let len = self.load_i64(&mut cur.insts, sa);
            let bad = self.cmp_i(&mut cur.insts, CmpOp::UGt, len, i64::from(cap));
            let (dlc, ec) = (dl.clone(), de.clone());
            let f = xf_msg(LABEL_LIST, LABEL_LIST, trap_text::LIST_TO_BOUNDED_FAILED);
            self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |this, c, cp| {
                this.fill_bounded_from_bounded(sa, len, dlc, ec, (ss, sof), (ds, dof), c, cp)
            })?;
            return Ok(true);
        }
        if let (Some((_, se, _, ss, sof)), ValueRepr::RuntimeArray(di)) = (bounded_of(src_r), dst_r)
            && se == di.elem.as_ref()
        {
            let sa = self.expect_phys_addr(arg, src_r, cur, comp)?;
            let len = self.load_i64(&mut cur.insts, sa);
            let ha = self.slot_addr(&mut cur.insts, 8, 8);
            let h0 = self.emit_array_new(&mut cur.insts, di.value_kind);
            self.st_ptr(&mut cur.insts, ha, h0);
            let sb = self.emit_ptr_offset(&mut cur.insts, sa, sof);
            let idx = self.i64_slot(&mut cur.insts, 0);
            let ssv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(ss)));
            let ec = se.clone();
            self.emit_spread_loop(cur, comp, idx, len, |this, i, bc, bcp| {
                let bo = this.i64_bin(&mut bc.insts, IntBinOp::Mul, i, ssv);
                let sp = this.ptr_add(&mut bc.insts, sb, bo);
                let ev = this.load_from_addr(&mut bc.insts, sp, &ec);
                let enc = this.encode_array_elem_value(ev, &ec, bc, bcp)?;
                let ch = this.emit_load_ptr(&mut bc.insts, ha, 0);
                let ph = this.emit_array_push(&mut bc.insts, ch, enc);
                this.st_ptr(&mut bc.insts, ha, ph);
                Ok(())
            })?;
            let fh = self.emit_load_ptr(&mut cur.insts, ha, 0);
            self.write_opt_dest(
                dest,
                LoweredValue::RuntimeArray {
                    handle: fh,
                    info: di.clone(),
                },
                cur,
                comp,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_bounded_from_array(
        &mut self,
        handle: ValId,
        len: ValId,
        dlc: PhysicalLayout,
        ec: ValueRepr,
        ds: u32,
        dof: u32,
        c: &mut BlockCursor,
        cp: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let (da, origin) = self.slot_addr_origin(&mut c.insts, dlc.size, dlc.align);
        self.store_i64(&mut c.insts, da, len);
        let db = self.emit_ptr_offset(&mut c.insts, da, dof);
        let idx = self.i64_slot(&mut c.insts, 0);
        let sv = self.emit_const(&mut c.insts, Constant::I64(i64::from(ds)));
        self.emit_spread_loop(c, cp, idx, len, |this, i, bc, bcp| {
            let raw = this.emit_array_get(&mut bc.insts, handle, i);
            let ev = this.decode_array_elem_value(&mut bc.insts, raw, &ec);
            let bo = this.i64_bin(&mut bc.insts, IntBinOp::Mul, i, sv);
            let ep = this.ptr_add(&mut bc.insts, db, bo);
            this.store_into_offset(ep, 0, &ec, ev, bc, bcp)
        })?;
        Ok(LoweredValue::Physical {
            addr: da,
            layout: dlc,
            base_place: origin,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_bounded_from_bounded(
        &mut self,
        sa: ValId,
        len: ValId,
        dlc: PhysicalLayout,
        ec: ValueRepr,
        (ss, sof): (u32, u32),
        (ds, dof): (u32, u32),
        c: &mut BlockCursor,
        cp: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let (da, origin) = self.slot_addr_origin(&mut c.insts, dlc.size, dlc.align);
        self.store_i64(&mut c.insts, da, len);
        let (sb, db) = (
            self.emit_ptr_offset(&mut c.insts, sa, sof),
            self.emit_ptr_offset(&mut c.insts, da, dof),
        );
        let idx = self.i64_slot(&mut c.insts, 0);
        let (ssv, dsv) = (
            self.emit_const(&mut c.insts, Constant::I64(i64::from(ss))),
            self.emit_const(&mut c.insts, Constant::I64(i64::from(ds))),
        );
        self.emit_spread_loop(c, cp, idx, len, |this, i, bc, bcp| {
            let bo = this.i64_bin(&mut bc.insts, IntBinOp::Mul, i, ssv);
            let sp = this.ptr_add(&mut bc.insts, sb, bo);
            let dbo = this.i64_bin(&mut bc.insts, IntBinOp::Mul, i, dsv);
            let dp = this.ptr_add(&mut bc.insts, db, dbo);
            let ev = this.load_from_addr(&mut bc.insts, sp, &ec);
            this.store_into_offset(dp, 0, &ec, ev, bc, bcp)
        })?;
        Ok(LoweredValue::Physical {
            addr: da,
            layout: dlc,
            base_place: origin,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_bytes_endian(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_ty: TypeId,
        dst_ty: TypeId,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let dst_cap = self.bounded_bytes_cap(dst_ty);
        // `Bytes / BoundedBytes -> BoundedBytes` or `BoundedBytes -> Bytes`
        if matches!(src_r, ValueRepr::Handle(HandleKind::Bytes))
            && matches!(dst_r, ValueRepr::Handle(HandleKind::Bytes))
        {
            if let Some(cap) = dst_cap {
                let ptr = self.expect_handle_ptr(arg, src_r, cur, comp)?;
                let len = self.load_i64(&mut cur.insts, ptr);
                let bad = self.cmp_i(&mut cur.insts, CmpOp::UGt, len, cap);
                let f = xf_msg(LABEL_BYTES, LABEL_BYTES, trap_text::BYTES_TO_BOUNDED_FAILED);
                self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |_, _, _| {
                    Ok(LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Bytes,
                    })
                })?;
                return Ok(true);
            }
            if matches!(self.types.get(src_ty), Type::BoundedBytes { .. })
                && matches!(self.types.get(dst_ty), Type::Primitive(Primitive::Bytes))
            {
                let ptr = self.expect_handle_ptr(arg, src_r, cur, comp)?;
                self.write_opt_dest(
                    dest,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Bytes,
                    },
                    cur,
                    comp,
                )?;
                return Ok(true);
            }
        }
        // `Bytes -> list<b8|u8>`
        if matches!(src_r, ValueRepr::Handle(HandleKind::Bytes))
            && let ValueRepr::RuntimeArray(di) = dst_r
            && is_b8_like(di.elem.as_ref())
        {
            let ptr = self.expect_handle_ptr(arg, src_r, cur, comp)?;
            let len = self.load_i64(&mut cur.insts, ptr);
            let db = self.emit_ptr_offset(&mut cur.insts, ptr, 8);
            let ha = self.slot_addr(&mut cur.insts, 8, 8);
            let h0 = self.emit_array_new(&mut cur.insts, di.value_kind);
            self.st_ptr(&mut cur.insts, ha, h0);
            let idx = self.i64_slot(&mut cur.insts, 0);
            self.emit_spread_loop(cur, comp, idx, len, |this, i, bc, _| {
                let p = this.ptr_add(&mut bc.insts, db, i);
                let w = this.ld_u8_z(&mut bc.insts, p, 0);
                let ch = this.emit_load_ptr(&mut bc.insts, ha, 0);
                let ph = this.emit_array_push(&mut bc.insts, ch, w);
                this.st_ptr(&mut bc.insts, ha, ph);
                Ok(())
            })?;
            let fh = self.emit_load_ptr(&mut cur.insts, ha, 0);
            self.write_opt_dest(
                dest,
                LoweredValue::RuntimeArray {
                    handle: fh,
                    info: di.clone(),
                },
                cur,
                comp,
            )?;
            return Ok(true);
        }
        // `list<b8|u8> -> Bytes / BoundedBytes`
        if let ValueRepr::RuntimeArray(si) = src_r
            && is_b8_like(si.elem.as_ref())
            && matches!(dst_r, ValueRepr::Handle(HandleKind::Bytes))
        {
            let handle = self.expect_array_handle(arg, src_r, cur, comp)?;
            let len = self.emit_array_length(&mut cur.insts, handle);
            if let Some(cap) = dst_cap {
                let bad = self.cmp_i(&mut cur.insts, CmpOp::UGt, len, cap);
                let f = xf_msg(LABEL_BYTES, LABEL_BYTES, trap_text::BYTES_TO_BOUNDED_FAILED);
                self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |this, c, cp| {
                    let ptr = this.copy_list_to_bytes(handle, len, c, cp)?;
                    Ok(LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Bytes,
                    })
                })?;
            } else {
                let ptr = self.copy_list_to_bytes(handle, len, cur, comp)?;
                self.write_opt_dest(
                    dest,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Bytes,
                    },
                    cur,
                    comp,
                )?;
            }
            return Ok(true);
        }
        // Endian scalar read
        if let ValueRepr::Scalar(di) = *dst_r
            && di.policy != ScalarPolicy::Bool
            && matches!(di.bit_width, 8 | 16 | 32 | 64)
            && let wb = u32::from(di.bit_width / 8)
            && let Some(endian) = self.resolve_endian(conv, wb)
        {
            return self.xconv_endian_read(
                dest, conv, arg, dst_ty, src_r, dst_r, di, wb, endian, cur, comp,
            );
        }
        // Endian scalar write
        if let ValueRepr::Scalar(si) = *src_r
            && si.policy != ScalarPolicy::Bool
            && matches!(si.bit_width, 8 | 16 | 32 | 64)
            && let wb = u32::from(si.bit_width / 8)
            && let Some(endian) = self.resolve_endian(conv, wb)
        {
            return self
                .xconv_endian_write(dest, arg, src_ty, dst_r, dst_cap, si, wb, endian, cur, comp);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_endian_read(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        dst_ty: TypeId,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        di: ScalarInfo,
        wb: u32,
        endian: Endian,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let half_fmt = if di.ty == Ty::F64 && di.bit_width == 16 {
            let Some(fmt) = any_float_format(self.types, dst_ty) else {
                return Ok(false);
            };
            Some(fmt)
        } else {
            None
        };
        let kind = match src_r {
            ValueRepr::Handle(HandleKind::Bytes) => 0u8,
            ValueRepr::RuntimeArray(i) if is_b8_like(i.elem.as_ref()) => 1u8,
            ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::BoundedArray { elem, .. },
                ..
            }) if is_b8_like(elem.as_ref()) => 2u8,
            _ => return Ok(false),
        };
        let sv = self.lower_typed_operand(arg, cur, comp, Some(src_r))?;
        let (len, ptr, stride, off) = match (kind, sv, src_r) {
            (0, LoweredValue::Handle { ptr, .. }, _) => {
                (self.load_i64(&mut cur.insts, ptr), ptr, 1u32, 8u32)
            }
            (1, LoweredValue::RuntimeArray { handle, .. }, _) => {
                (self.emit_array_length(&mut cur.insts, handle), handle, 0, 0)
            }
            (
                2,
                LoweredValue::Physical { addr, .. },
                ValueRepr::Physical(PhysicalLayout {
                    kind:
                        AggregateLayoutKind::BoundedArray {
                            elem_stride,
                            data_offset,
                            ..
                        },
                    ..
                }),
            ) => (
                self.load_i64(&mut cur.insts, addr),
                addr,
                *elem_stride,
                *data_offset,
            ),
            _ => return Err(refuse("runtime-call-convert", &self.name)),
        };
        let bad = self.cmp_i(&mut cur.insts, CmpOp::Ne, len, i64::from(wb));
        let to = if di.ty.is_float() {
            LABEL_FLOAT
        } else {
            LABEL_INT
        };
        let f = xf_msg(LABEL_BYTES, to, trap_text::BYTES_ENDIAN_WIDTH_MISMATCH);
        self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |this, c, _| {
            let mut acc = this.emit_const(&mut c.insts, Constant::I64(0));
            for i in 0..wb {
                let b = if kind == 1 {
                    let iv = this.emit_const(&mut c.insts, Constant::I64(i64::from(i)));
                    let w = this.emit_array_get(&mut c.insts, ptr, iv);
                    this.bit_i(&mut c.insts, BitOp::And, w, 0xFF)
                } else {
                    let p = this.emit_ptr_offset(&mut c.insts, ptr, off + i * stride);
                    this.ld_u8_z(&mut c.insts, p, 0)
                };
                let sb = if endian == Endian::Little {
                    i
                } else {
                    wb - 1 - i
                };
                let sh = if sb == 0 {
                    b
                } else {
                    this.bit_i(&mut c.insts, BitOp::Shl, b, i64::from(sb * 8))
                };
                acc = this.emit_bit(&mut c.insts, BitOp::Or, Ty::I64, acc, sh);
            }
            let out = match di.ty {
                Ty::F32 => {
                    let v32 = this.emit_convert(&mut c.insts, ConvertOp::Trunc, acc, Ty::I32);
                    this.emit_convert(&mut c.insts, ConvertOp::Bitcast, v32, Ty::F32)
                }
                Ty::F64 => {
                    if let Some(fmt) = half_fmt {
                        if fmt == FloatFormat::F16 {
                            let imp = this.imports.f16_from_bits();
                            this.call_rt_import_val(&mut c.insts, imp, &[acc], Ty::F64)
                        } else {
                            let pf = this
                                .emit_const(&mut c.insts, Constant::I32(pack_float_format(fmt)));
                            let imp = this.imports.param_float_from_bits();
                            this.call_rt_import_val(&mut c.insts, imp, &[acc, pf], Ty::F64)
                        }
                    } else {
                        this.emit_convert(&mut c.insts, ConvertOp::Bitcast, acc, Ty::F64)
                    }
                }
                Ty::I64 => acc,
                t => {
                    let tr = this.emit_convert(&mut c.insts, ConvertOp::Trunc, acc, t);
                    this.canonicalize(&mut c.insts, tr, di)
                }
            };
            Ok(LoweredValue::Scalar(out, di))
        })?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_endian_write(
        &mut self,
        dest: &Option<MirPlace>,
        arg: &MirOperand,
        src_ty: TypeId,
        dst_r: &ValueRepr,
        dst_cap: Option<i64>,
        si: ScalarInfo,
        wb: u32,
        endian: Endian,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let half_fmt = if si.ty == Ty::F64 && si.bit_width == 16 {
            let Some(fmt) = any_float_format(self.types, src_ty) else {
                return Ok(false);
            };
            Some(fmt)
        } else {
            None
        };
        let ok = match dst_r {
            ValueRepr::Handle(HandleKind::Bytes) => dst_cap.is_none_or(|c| c == i64::from(wb)),
            ValueRepr::RuntimeArray(i) => is_b8_like(i.elem.as_ref()),
            ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::BoundedArray { elem, capacity, .. },
                ..
            }) => is_b8_like(elem.as_ref()) && *capacity == wb,
            _ => false,
        };
        if !ok {
            return Ok(false);
        }
        let (src, _) = self.lower_scalar_operand(arg, cur, comp, Some(si))?;
        let bits = match si.ty {
            Ty::F32 => {
                let v32 = self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, src, Ty::I32);
                self.emit_convert(&mut cur.insts, ConvertOp::ZExt, v32, Ty::I64)
            }
            Ty::F64 => {
                if let Some(fmt) = half_fmt {
                    if fmt == FloatFormat::F16 {
                        let imp = self.imports.f16_to_bits();
                        self.call_rt_import_val(&mut cur.insts, imp, &[src], Ty::I64)
                    } else {
                        let pf =
                            self.emit_const(&mut cur.insts, Constant::I32(pack_float_format(fmt)));
                        let imp = self.imports.param_float_to_bits();
                        self.call_rt_import_val(&mut cur.insts, imp, &[src, pf], Ty::I64)
                    }
                } else {
                    self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, src, Ty::I64)
                }
            }
            Ty::I64 => src,
            _ => self.emit_convert(&mut cur.insts, ConvertOp::ZExt, src, Ty::I64),
        };
        let bytes: Vec<ValId> = (0..wb)
            .map(|i| {
                let sb = if endian == Endian::Little {
                    i
                } else {
                    wb - 1 - i
                };
                let sh = if sb == 0 {
                    bits
                } else {
                    self.bit_i(&mut cur.insts, BitOp::LShr, bits, i64::from(sb * 8))
                };
                self.bit_i(&mut cur.insts, BitOp::And, sh, 0xFF)
            })
            .collect();
        let val = match dst_r {
            ValueRepr::Handle(HandleKind::Bytes) => {
                let total = self.emit_const(&mut cur.insts, Constant::I64(i64::from(8 + wb)));
                let buf = self.arena_buf(&mut cur.insts, total, 8);
                let wbv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(wb)));
                self.store_i64(&mut cur.insts, buf, wbv);
                for (i, bv) in bytes.into_iter().enumerate() {
                    let b8 = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, bv, Ty::I8);
                    self.st_u8(&mut cur.insts, buf, 8 + i32::try_from(i).unwrap_or(0), b8);
                }
                LoweredValue::Handle {
                    ptr: buf,
                    kind: HandleKind::Bytes,
                }
            }
            ValueRepr::RuntimeArray(info) => {
                let mut arr = self.emit_array_new(&mut cur.insts, info.value_kind);
                for bv in bytes {
                    arr = self.emit_array_push(&mut cur.insts, arr, bv);
                }
                LoweredValue::RuntimeArray {
                    handle: arr,
                    info: info.clone(),
                }
            }
            ValueRepr::Physical(
                l @ PhysicalLayout {
                    kind:
                        AggregateLayoutKind::BoundedArray {
                            elem_stride,
                            data_offset,
                            ..
                        },
                    ..
                },
            ) => {
                let (addr, origin) = self.slot_addr_origin(&mut cur.insts, l.size, l.align);
                let wbv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(wb)));
                self.store_i64(&mut cur.insts, addr, wbv);
                for (i, bv) in bytes.into_iter().enumerate() {
                    let b8 = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, bv, Ty::I8);
                    let p = self.emit_ptr_offset(
                        &mut cur.insts,
                        addr,
                        data_offset + u32::try_from(i).unwrap_or(0) * elem_stride,
                    );
                    self.st_u8(&mut cur.insts, p, 0, b8);
                }
                LoweredValue::Physical {
                    addr,
                    layout: l.clone(),
                    base_place: origin,
                }
            }
            _ => return Err(refuse("runtime-call-convert", &self.name)),
        };
        self.write_opt_dest(dest, val, cur, comp)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn box_bounded_array_to_valor(
        &mut self,
        sa: ValId,
        src_ty: TypeId,
        se: &ValueRepr,
        ss: u32,
        sof: u32,
        depth: u8,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if depth >= 16 {
            return Err(refuse("runtime-call-convert", &self.name));
        }
        let len = self.load_i64(&mut cur.insts, sa);
        let ha = self.slot_addr(&mut cur.insts, 8, 8);
        let h0 = self.emit_array_new(&mut cur.insts, radix_abi::VALUE_KIND_VALOR);
        self.st_ptr(&mut cur.insts, ha, h0);
        let sb = self.emit_ptr_offset(&mut cur.insts, sa, sof);
        let idx = self.i64_slot(&mut cur.insts, 0);
        let ssv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(ss)));
        let ec = se.clone();
        let elem_ty = peel_aliases(self.mir_ctx, src_ty).and_then(|id| match self.types.get(id) {
            Type::BoundedArray { element, .. } => Some(*element),
            _ => None,
        });
        self.emit_spread_loop(cur, comp, idx, len, |this, i, bc, bcp| {
            let bo = this.i64_bin(&mut bc.insts, IntBinOp::Mul, i, ssv);
            let sp = this.ptr_add(&mut bc.insts, sb, bo);
            let ev = this.load_from_addr(&mut bc.insts, sp, &ec);
            let boxed = if let (Some(et), Some((_, ne, _, ns, nof))) = (elem_ty, bounded_of(&ec)) {
                let LoweredValue::Physical { addr: na, .. } = ev else {
                    return Err(refuse("runtime-call-convert", &this.name));
                };
                this.box_bounded_array_to_valor(na, et, ne, ns, nof, depth + 1, bc, bcp)?
            } else {
                this.box_to_value_typed(ev, elem_ty, bc, bcp, depth + 1)?
            };
            let word = this.encode_array_elem_value(
                LoweredValue::Handle {
                    ptr: boxed,
                    kind: HandleKind::Value,
                },
                &ValueRepr::Handle(HandleKind::Value),
                bc,
                bcp,
            )?;
            let ch = this.emit_load_ptr(&mut bc.insts, ha, 0);
            let ph = this.emit_array_push(&mut bc.insts, ch, word);
            this.st_ptr(&mut bc.insts, ha, ph);
            Ok(())
        })?;
        let fh = self.emit_load_ptr(&mut cur.insts, ha, 0);
        let imp = self.imports.value_array();
        Ok(self.call_rt_import_val(&mut cur.insts, imp, &[fh], Ty::Ptr))
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_valor(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_ty: TypeId,
        dst_ty: TypeId,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        // `list<valor> -> list<T>` and `map<K, valor> -> map<K, V>` preserve dynamic per-element strictness.
        if let (ValueRepr::RuntimeArray(si), ValueRepr::RuntimeArray(di)) = (src_r, dst_r)
            && matches!(si.elem.as_ref(), ValueRepr::Handle(HandleKind::Value))
            && !matches!(di.elem.as_ref(), ValueRepr::Handle(HandleKind::Value))
            && self.can_handle_valor_dst(conv, dst_ty, dst_r)
        {
            let h = self.expect_array_handle(arg, src_r, cur, comp)?;
            let imp = self.imports.value_array();
            let vp = self.call_rt_import_val(&mut cur.insts, imp, &[h], Ty::Ptr);
            return self.xconv_valor_array(vp, dest, conv, src_ty, dst_ty, dst_r, cur, comp);
        }
        if let (
            ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger),
            ValueRepr::Handle(dk @ (HandleKind::Map | HandleKind::Ledger)),
        ) = (src_r, dst_r)
            && matches!(
                self.types.get(src_ty),
                Type::Map(_, v) | Type::Ledger(_, v)
                    if peel_aliases(self.mir_ctx, *v).is_some_and(|id| {
                        matches!(self.types.get(id), Type::Primitive(Primitive::Value))
                    })
            )
            && self.can_handle_valor_dst(conv, dst_ty, dst_r)
        {
            let mp = self.expect_handle_ptr(arg, src_r, cur, comp)?;
            let imp = self.imports.value_map();
            let vp = self.call_rt_import_val(&mut cur.insts, imp, &[mp], Ty::Ptr);
            return self.xconv_valor_map(vp, *dk, dest, conv, src_ty, dst_ty, dst_r, cur, comp);
        }
        if !matches!(src_r, ValueRepr::Handle(HandleKind::Value)) {
            return Ok(false);
        }
        if !self.can_handle_valor_dst(conv, dst_ty, dst_r) {
            return Ok(false);
        }
        let vp = self.expect_handle_ptr(arg, src_r, cur, comp)?;
        self.xconv_valor_ptr(vp, dest, conv, src_ty, dst_ty, dst_r, cur, comp)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn xconv_valor_ptr(
        &mut self,
        vp: ValId,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        src_ty: TypeId,
        dst_ty: TypeId,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let (b_str, b_asc) = self.literal_cap(dst_ty);
        match dst_r {
            ValueRepr::Scalar(di) if di.policy == ScalarPolicy::Bool => {
                let bad = self.valor_mismatch(&mut cur.insts, vp, VALOR_CLASS_BIVALENS);
                let msg = (!self.is_conversion_error_channel())
                    .then_some("value to bool conversion failed");
                let f = XFail {
                    variant: "Failed",
                    from: LABEL_VALUE,
                    to: LABEL_BOOL,
                    msg_val: None,
                    msg_str: msg,
                };
                self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |this, c, _| {
                    let imp = this.imports.value_get_i1_or();
                    let z = this.emit_const(&mut c.insts, Constant::I8(0));
                    Ok(LoweredValue::Scalar(
                        this.call_rt_import_val(&mut c.insts, imp, &[vp, z], Ty::I8),
                        bool_info(),
                    ))
                })?;
                Ok(true)
            }
            ValueRepr::Scalar(di)
                if di.policy == ScalarPolicy::Float && matches!(di.ty, Ty::F32 | Ty::F64) =>
            {
                self.xconv_valor_float(vp, *di, dest, conv, dst_r, cur, comp)
            }
            ValueRepr::Scalar(di) => {
                let (r0, bad) = self.extract_valor_int(vp, *di, cur, comp);
                let di = *di;
                self.xconv_branch(
                    bad,
                    dest,
                    conv,
                    dst_r,
                    xf(LABEL_VALUE, LABEL_INT),
                    cur,
                    comp,
                    |this, c, cp| {
                        Ok(LoweredValue::Scalar(
                            this.finish_scalar_to_dst(c, cp, r0, i64_info(), di),
                            di,
                        ))
                    },
                )?;
                Ok(true)
            }
            ValueRepr::Handle(HandleKind::Text) => {
                let imp = self.imports.value_get_text_or();
                let np = self.emit_const(&mut cur.insts, Constant::NullPtr);
                let tp = self.call_rt_import_val(&mut cur.insts, imp, &[vp, np], Ty::Ptr);
                let is_null = self.emit_cmp(&mut cur.insts, CmpOp::Eq, tp, np);
                self.xconv_branch(
                    is_null,
                    dest,
                    conv,
                    dst_r,
                    xf(LABEL_VALUE, LABEL_TEXT),
                    cur,
                    comp,
                    |this, c, cp| {
                        this.finish_valor_bounded_handle(
                            tp,
                            HandleKind::Text,
                            b_str,
                            LABEL_VALUE,
                            conv,
                            dst_r,
                            c,
                            cp,
                        )
                    },
                )?;
                Ok(true)
            }
            ValueRepr::Handle(HandleKind::Ascii) => {
                // `valor_get_ascii_or` rejects non-text, non-ASCII UTF-8 bytes, and embedded NULs.
                let imp = self.imports.value_get_ascii_or();
                let np = self.emit_const(&mut cur.insts, Constant::NullPtr);
                let ap = self.call_rt_import_val(&mut cur.insts, imp, &[vp, np], Ty::Ptr);
                let is_null = self.emit_cmp(&mut cur.insts, CmpOp::Eq, ap, np);
                self.xconv_branch(
                    is_null,
                    dest,
                    conv,
                    dst_r,
                    xf(LABEL_VALUE, LABEL_ASCII),
                    cur,
                    comp,
                    |this, c, cp| {
                        this.finish_valor_bounded_handle(
                            ap,
                            HandleKind::Ascii,
                            b_asc,
                            LABEL_VALUE,
                            conv,
                            dst_r,
                            c,
                            cp,
                        )
                    },
                )?;
                Ok(true)
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let imp = self.imports.value_get_octeti_or();
                let np = self.emit_const(&mut cur.insts, Constant::NullPtr);
                let bp = self.call_rt_import_val(&mut cur.insts, imp, &[vp, np], Ty::Ptr);
                let is_null = self.emit_cmp(&mut cur.insts, CmpOp::Eq, bp, np);
                let b_cap = self.bounded_bytes_cap(dst_ty);
                self.xconv_branch(
                    is_null,
                    dest,
                    conv,
                    dst_r,
                    xf(LABEL_VALUE, LABEL_BYTES),
                    cur,
                    comp,
                    |this, c, cp| {
                        this.finish_valor_bounded_handle(
                            bp,
                            HandleKind::Bytes,
                            b_cap,
                            LABEL_VALUE,
                            conv,
                            dst_r,
                            c,
                            cp,
                        )
                    },
                )?;
                Ok(true)
            }
            ValueRepr::Handle(kind @ (HandleKind::Map | HandleKind::Ledger)) => {
                self.xconv_valor_map(vp, *kind, dest, conv, src_ty, dst_ty, dst_r, cur, comp)
            }
            ValueRepr::RuntimeArray(_) => {
                self.xconv_valor_array(vp, dest, conv, src_ty, dst_ty, dst_r, cur, comp)
            }
            ValueRepr::Handle(HandleKind::BoxedStruct(_))
            | ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Struct { .. },
                ..
            }) => self.xconv_valor_struct(vp, dest, conv, src_ty, dst_ty, dst_r, cur, comp),
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_valor_bounded_handle(
        &mut self,
        ptr: ValId,
        kind: HandleKind,
        cap: Option<i64>,
        from_label: &'static str,
        conv: &MirConversion,
        dst_r: &ValueRepr,
        c: &mut BlockCursor,
        cp: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let Some(cap) = cap else {
            return Ok(LoweredValue::Handle { ptr, kind });
        };
        let (len, to, msg) = match kind {
            HandleKind::Ascii => {
                let to_t = self.imports.text_from_ascii();
                let tp = self.call_rt_import_val(&mut c.insts, to_t, &[ptr], Ty::Ptr);
                let li = self.imports.text_byte_len();
                (
                    self.call_rt_import_val(&mut c.insts, li, &[tp], Ty::I64),
                    LABEL_ASCII,
                    "ascii to bounded ascii conversion failed",
                )
            }
            HandleKind::Bytes => (
                self.load_i64(&mut c.insts, ptr),
                LABEL_BYTES,
                trap_text::BYTES_TO_BOUNDED_FAILED,
            ),
            _ => {
                let li = self.imports.text_length();
                (
                    self.call_rt_import_val(&mut c.insts, li, &[ptr], Ty::I64),
                    LABEL_TEXT,
                    trap_text::TEXTUS_TO_BOUNDED_TEXTUS_FAILED,
                )
            }
        };
        let cmp_op = if kind == HandleKind::Bytes {
            CmpOp::UGt
        } else {
            CmpOp::Ne
        };
        let bad = self.cmp_i(&mut c.insts, cmp_op, len, cap);
        let saved = c.block_vals.clone();
        if let Some(rec_bb) = conv.recovery_block {
            let (tgt, ok_b) = (self.resolve_block(rec_bb)?, self.alloc_block());
            seal_br(c, cp, bad, tgt, ok_b, ok_b, saved);
            return Ok(LoweredValue::Handle { ptr, kind });
        }
        if let Some(rec_op) = conv.recovery.as_ref() {
            let [ok_b, fail_b, done_b] = self.ab();
            let slot = self.slot_addr(&mut c.insts, 8, 8);
            seal_br(c, cp, bad, fail_b, ok_b, ok_b, saved.clone());
            self.st_ptr(&mut c.insts, slot, ptr);
            seal_jmp(c, cp, done_b, fail_b, saved.clone());
            let fb_p = if kind == HandleKind::Text {
                self.lower_text_arg(rec_op, c, cp)?
            } else {
                match self.lower_typed_operand(rec_op, c, cp, Some(dst_r))? {
                    LoweredValue::Handle { ptr: p, .. } => p,
                    _ => self.emit_const(&mut c.insts, Constant::NullPtr),
                }
            };
            self.st_ptr(&mut c.insts, slot, fb_p);
            seal_jmp(c, cp, done_b, done_b, saved);
            return Ok(LoweredValue::Handle {
                ptr: self.emit_load_ptr(&mut c.insts, slot, 0),
                kind,
            });
        }
        self.xconv_fail_if(bad, from_label, to, msg, c, cp)?;
        Ok(LoweredValue::Handle { ptr, kind })
    }

    fn valor_mismatch(&mut self, insts: &mut Vec<Inst>, vp: ValId, class: u32) -> ValId {
        let cls = self.emit_const(insts, Constant::I32(i32::try_from(class).unwrap_or(0)));
        let z32 = self.emit_const(insts, Constant::I32(0));
        let imp = self.imports.value_is();
        let ok = self.call_rt_import_val(insts, imp, &[vp, cls, z32], Ty::I8);
        let z8 = self.emit_const(insts, Constant::I8(0));
        self.emit_cmp(insts, CmpOp::Eq, ok, z8)
    }

    /// Stable pure-LIR `argsort` indices for scalar numeric lists (`descending: bool`).
    pub(crate) fn lower_array_argsort_handle(
        &mut self,
        src: ValId,
        desc: ValId,
        elem: ScalarInfo,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let len = self.emit_array_length(&mut cur.insts, src);
        let idx_slot = self.slot_addr(&mut cur.insts, 8, 8);
        let init = self.emit_array_new(&mut cur.insts, radix_abi::VALUE_KIND_I64);
        self.st_ptr(&mut cur.insts, idx_slot, init);
        let i0 = self.i64_slot(&mut cur.insts, 0);
        self.emit_spread_loop(cur, comp, i0, len, |t, i, bc, _| {
            let h = t.emit_load_ptr(&mut bc.insts, idx_slot, 0);
            let nh = t.emit_array_push(&mut bc.insts, h, i);
            t.st_ptr(&mut bc.insts, idx_slot, nh);
            Ok(())
        })?;
        let idx_h = self.emit_load_ptr(&mut cur.insts, idx_slot, 0);
        let (oa, ja) = (
            self.i64_slot(&mut cur.insts, 1),
            self.i64_slot(&mut cur.insts, 0),
        );
        let [oh, ob, wh, wc, wb, wi, oe] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, oh, oh, saved.clone());
        let i = self.load_i64(&mut cur.insts, oa);
        let oc = self.emit_cmp(&mut cur.insts, CmpOp::SLt, i, len);
        seal_br(cur, comp, oc, ob, oe, ob, saved.clone());
        let key_idx = self.emit_array_get(&mut cur.insts, idx_h, i);
        let key_raw = self.emit_array_get(&mut cur.insts, src, key_idx);
        let jm1 = self.i64_sub(&mut cur.insts, i, 1);
        self.store_i64(&mut cur.insts, ja, jm1);
        seal_jmp(cur, comp, wh, wh, saved.clone());
        let j = self.load_i64(&mut cur.insts, ja);
        let ge0 = self.cmp_i(&mut cur.insts, CmpOp::SGe, j, 0);
        seal_br(cur, comp, ge0, wc, wi, wc, saved.clone());
        let cur_idx = self.emit_array_get(&mut cur.insts, idx_h, j);
        let cur_raw = self.emit_array_get(&mut cur.insts, src, cur_idx);
        let (kf, cf, lt_op, gt_op) = if elem.ty == Ty::F32 {
            let k32 = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, key_raw, Ty::I32);
            let c32 = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, cur_raw, Ty::I32);
            (
                self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, k32, Ty::F32),
                self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, c32, Ty::F32),
                CmpOp::FLt,
                CmpOp::FGt,
            )
        } else if elem.ty == Ty::F64 {
            (
                self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, key_raw, Ty::F64),
                self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, cur_raw, Ty::F64),
                CmpOp::FLt,
                CmpOp::FGt,
            )
        } else if elem.is_unsigned() || elem.is_raw_bits() {
            (key_raw, cur_raw, CmpOp::ULt, CmpOp::UGt)
        } else {
            (key_raw, cur_raw, CmpOp::SLt, CmpOp::SGt)
        };
        let lt = self.emit_cmp(&mut cur.insts, lt_op, kf, cf);
        let gt = self.emit_cmp(&mut cur.insts, gt_op, kf, cf);
        let swap = self.emit_select(&mut cur.insts, Ty::I8, desc, gt, lt);
        seal_br(cur, comp, swap, wb, wi, wb, saved.clone());
        let jp1 = self.i64_add(&mut cur.insts, j, 1);
        self.emit_array_set(&mut cur.insts, idx_h, jp1, cur_idx);
        let jn = self.i64_sub(&mut cur.insts, j, 1);
        self.store_i64(&mut cur.insts, ja, jn);
        seal_jmp(cur, comp, wh, wi, saved.clone());
        let j_fin = self.load_i64(&mut cur.insts, ja);
        let jp = self.i64_add(&mut cur.insts, j_fin, 1);
        self.emit_array_set(&mut cur.insts, idx_h, jp, key_idx);
        let ni = self.i64_add(&mut cur.insts, i, 1);
        self.store_i64(&mut cur.insts, oa, ni);
        seal_jmp(cur, comp, oh, oe, saved);
        Ok((idx_h, len))
    }

    /// Lower `list.topk(k, descending)` -> `[list<T>, list<int>]` in pure LIR.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_array_topk(
        &mut self,
        dest: &Option<MirPlace>,
        src: ValId,
        k_val: ValId,
        desc: ValId,
        elem: ScalarInfo,
        val_kind: u32,
        return_ty: TypeId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (idx_h, len) = self.lower_array_argsort_handle(src, desc, elem, cur, comp)?;
        let z = self.emit_const(&mut cur.insts, Constant::I64(0));
        let neg = self.emit_cmp(&mut cur.insts, CmpOp::SLt, k_val, z);
        let lo = self.emit_select(&mut cur.insts, Ty::I64, neg, z, k_val);
        let over = self.emit_cmp(&mut cur.insts, CmpOp::SGt, lo, len);
        let lim = self.emit_select(&mut cur.insts, Ty::I64, over, len, lo);
        let (vs, ps) = (
            self.slot_addr(&mut cur.insts, 8, 8),
            self.slot_addr(&mut cur.insts, 8, 8),
        );
        let v0 = self.emit_array_new(&mut cur.insts, val_kind);
        let p0 = self.emit_array_new(&mut cur.insts, radix_abi::VALUE_KIND_I64);
        self.st_ptr(&mut cur.insts, vs, v0);
        self.st_ptr(&mut cur.insts, ps, p0);
        let ia = self.i64_slot(&mut cur.insts, 0);
        self.emit_spread_loop(cur, comp, ia, lim, |t, i, bc, _| {
            let oi = t.emit_array_get(&mut bc.insts, idx_h, i);
            let ev = t.emit_array_get(&mut bc.insts, src, oi);
            for (slot, val) in [(vs, ev), (ps, oi)] {
                let c = t.emit_load_ptr(&mut bc.insts, slot, 0);
                let n = t.emit_array_push(&mut bc.insts, c, val);
                t.st_ptr(&mut bc.insts, slot, n);
            }
            Ok(())
        })?;
        let (vh, ph) = (
            self.emit_load_ptr(&mut cur.insts, vs, 0),
            self.emit_load_ptr(&mut cur.insts, ps, 0),
        );
        let ValueRepr::Physical(layout) = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            radix_mir_core::MirType::semantic(return_ty),
            &self.name,
            self.channel_handles,
        )?
        else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let AggregateLayoutKind::Tuple(ref fields) = layout.kind else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let [f0, f1] = fields.as_slice() else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let (tup, origin) = self.slot_addr_origin(&mut cur.insts, layout.size, layout.align);
        let p0a = self.emit_ptr_offset(&mut cur.insts, tup, f0.offset);
        let p1a = self.emit_ptr_offset(&mut cur.insts, tup, f1.offset);
        self.st_ptr(&mut cur.insts, p0a, vh);
        self.st_ptr(&mut cur.insts, p1a, ph);
        let lv = LoweredValue::Physical {
            addr: tup,
            layout,
            base_place: origin,
        };
        self.write_opt_dest(dest, lv, cur, comp)
    }
}

#[cfg(test)]
#[path = "extra_converts_test.rs"]
mod tests;
