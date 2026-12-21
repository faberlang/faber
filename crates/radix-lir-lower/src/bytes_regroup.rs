//! Submodule of `extra_converts.rs` covering:
//! 1. Bulk byte-list regrouping and same-width reinterpretation:
//!    `Bytes / BoundedBytes / list<T1> / BoundedArray<T1> <-> Bytes / BoundedBytes / list<T2> / BoundedArray<T2>`
//!    for 1/2/4/8-byte scalar integer, `Bits`, and float (`f16`, `bf16`, `f32`, `f64`) elements,
//!    with `via le|be` for width changes (no-op on 8-bit / equal-width pairs), bit-exact float
//!    NaN payload preservation, ragged-length checks (`BITS_LIST_LENGTH_MISMATCH`), and bounded /
//!    ranged length checks (`BYTES_TO_BOUNDED_FAILED` / `LIST_TO_BOUNDED_FAILED`).
//! 2. `Bytes / BoundedBytes / list<b8|u8> -> Ascii / BoundedAscii` (with `BYTES_TO_ASCII_FAILED`).
//! 3. `Bytes / BoundedBytes -> Text / BoundedString` (with `recovery` / `recovery_block` / error
//!    channel) and `list<u8> -> Text / BoundedString` (with `BYTES_TO_TEXT_FAILED`).
//! 4. `Ascii / BoundedAscii -> Bytes / BoundedBytes` (with `BYTES_TO_BOUNDED_FAILED`).

use super::{
    Endian, LABEL_ASCII, LABEL_BYTES, LABEL_LIST, LABEL_TEXT, XFail, bounded_of, seal_br, seal_jmp,
    xf_msg,
};
use crate::aggregate::LoweredValue;
use crate::layout::{AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, peel_aliases};
use crate::numerics::{any_float_format, pack_float_format};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy};
use radix_lir::{BitOp, Block, CmpOp, Constant, ConvertOp, Inst, IntBinOp, Ty, ValId};
use radix_mir::{MirConversion, MirOperand, MirPlace};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{BitsWidth, FloatFormat, NumericWidth, Primitive, Type, TypeId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ElemSpec {
    bytes: u32,
    si: ScalarInfo,
    half_fmt: Option<FloatFormat>,
}

#[derive(Clone)]
enum SeqKind {
    Bytes {
        cap: Option<i64>,
    },
    Array {
        elem: ElemSpec,
        value_kind: u32,
        min_len: u64,
        max_len: Option<u64>,
    },
    Bounded {
        elem: ElemSpec,
        layout: PhysicalLayout,
        cap: u32,
        stride: u32,
        data_offset: u32,
    },
}

impl SeqKind {
    fn elem_bytes(&self) -> u32 {
        match self {
            SeqKind::Bytes { .. } => 1,
            SeqKind::Array { elem, .. } | SeqKind::Bounded { elem, .. } => elem.bytes,
        }
    }

    fn is_bytes(&self) -> bool {
        matches!(self, SeqKind::Bytes { .. })
    }

    fn is_raw_bits_or_bytes(&self) -> bool {
        match self {
            SeqKind::Bytes { .. } => true,
            SeqKind::Array { elem, .. } | SeqKind::Bounded { elem, .. } => elem.si.is_raw_bits(),
        }
    }

    fn is_exact_same_shape(&self, other: &SeqKind) -> bool {
        match (self, other) {
            (
                SeqKind::Array {
                    elem: a,
                    min_len: am,
                    max_len: ax,
                    ..
                },
                SeqKind::Array {
                    elem: b,
                    min_len: bm,
                    max_len: bx,
                    ..
                },
            ) => a == b && am == bm && ax == bx,
            (
                SeqKind::Bounded {
                    elem: a, cap: ac, ..
                },
                SeqKind::Bounded {
                    elem: b, cap: bc, ..
                },
            ) => a == b && ac == bc,
            (SeqKind::Array { elem: a, .. }, SeqKind::Bounded { elem: b, .. })
            | (SeqKind::Bounded { elem: a, .. }, SeqKind::Array { elem: b, .. }) => a == b,
            _ => false,
        }
    }
}

fn byte_mask(bytes: u32) -> i64 {
    match bytes {
        1 => 0xFF,
        2 => 0xFFFF,
        4 => 0xFFFF_FFFF,
        _ => -1,
    }
}

impl FnLowerer<'_> {
    fn classify_regroup_elem(&self, elem_ty: TypeId, repr: &ValueRepr) -> Option<ElemSpec> {
        let ValueRepr::Scalar(si) = *repr else {
            return None;
        };
        if si.policy == ScalarPolicy::Bool || !matches!(si.bit_width, 8 | 16 | 32 | 64) {
            return None;
        }
        let peeled = peel_aliases(self.mir_ctx, elem_ty)?;
        let bytes = u32::from(si.bit_width / 8);
        let ok = match self.types.get(peeled) {
            Type::Bits(BitsWidth::B8 | BitsWidth::B16 | BitsWidth::B32 | BitsWidth::B64) => true,
            Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8
                | NumericWidth::U8
                | NumericWidth::I16
                | NumericWidth::U16
                | NumericWidth::I32
                | NumericWidth::U32
                | NumericWidth::I64
                | NumericWidth::U64,
            ) => true,
            Type::Primitive(Primitive::Int) => si.bit_width == 64,
            Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16
                | NumericWidth::BF16
                | NumericWidth::F32
                | NumericWidth::F64
                | NumericWidth::FloatBits(_),
            ) => si.ty.is_float(),
            Type::Primitive(Primitive::Float) => si.ty.is_float() && si.bit_width == 64,
            _ => false,
        };
        if !ok {
            return None;
        }
        let half_fmt = if si.ty == Ty::F64 && si.bit_width == 16 {
            Some(any_float_format(self.types, peeled)?)
        } else {
            None
        };
        Some(ElemSpec {
            bytes,
            si,
            half_fmt,
        })
    }

    fn classify_seq_kind(&self, ty: TypeId, repr: &ValueRepr) -> Option<SeqKind> {
        let peeled = peel_aliases(self.mir_ctx, ty)?;
        match repr {
            ValueRepr::Handle(HandleKind::Bytes) => {
                let cap = self.bounded_bytes_cap(peeled);
                Some(SeqKind::Bytes { cap })
            }
            ValueRepr::RuntimeArray(info) => {
                let (elem_ty, min_len, max_len) = match self.types.get(peeled) {
                    Type::Array(e) => (*e, 0, None),
                    Type::RangedArray { element, min, max } => (*element, *min, *max),
                    _ => return None,
                };
                let elem = self.classify_regroup_elem(elem_ty, info.elem.as_ref())?;
                Some(SeqKind::Array {
                    elem,
                    value_kind: info.value_kind,
                    min_len,
                    max_len,
                })
            }
            _ => {
                let (layout, elem_repr, cap, stride, data_offset) = bounded_of(repr)?;
                let Type::BoundedArray { element, .. } = self.types.get(peeled) else {
                    return None;
                };
                let elem = self.classify_regroup_elem(*element, elem_repr)?;
                Some(SeqKind::Bounded {
                    elem,
                    layout: layout.clone(),
                    cap,
                    stride,
                    data_offset,
                })
            }
        }
    }

    fn is_byte_list_u8_or_b8(&self, ty: TypeId, repr: &ValueRepr) -> bool {
        match self.classify_seq_kind(ty, repr) {
            Some(SeqKind::Bytes { .. }) => true,
            Some(SeqKind::Array { elem, .. } | SeqKind::Bounded { elem, .. }) => {
                elem.bytes == 1 && (elem.si.is_raw_bits() || elem.si.is_unsigned())
            }
            None => false,
        }
    }

    /// Entry point dispatched from `extra_converts.rs::try_lower_extra_convert`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn xconv_bytes_regroup(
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
        // 1. `Ascii / BoundedAscii -> Bytes / BoundedBytes`
        if matches!(src_r, ValueRepr::Handle(HandleKind::Ascii))
            && matches!(dst_r, ValueRepr::Handle(HandleKind::Bytes))
        {
            return self.xconv_ascii_to_bytes(dest, conv, arg, dst_ty, src_r, dst_r, cur, comp);
        }
        // 2. `Bytes / BoundedBytes / list<b8|u8> -> Ascii / BoundedAscii`
        if matches!(dst_r, ValueRepr::Handle(HandleKind::Ascii))
            && self.is_byte_list_u8_or_b8(src_ty, src_r)
        {
            return self.xconv_bytes_to_ascii_or_text(
                dest, conv, arg, src_ty, dst_ty, src_r, dst_r, true, cur, comp,
            );
        }
        // 3. `Bytes / BoundedBytes -> Text / BoundedString` (with recovery / error channel, or BoundedBytes)
        //    and `list<u8> -> Text / BoundedString`
        if matches!(dst_r, ValueRepr::Handle(HandleKind::Text))
            && self.is_byte_list_u8_or_b8(src_ty, src_r)
        {
            let has_rc = conv.recovery.is_some()
                || conv.recovery_block.is_some()
                || (conv.store.is_none() && self.is_conversion_error_channel());
            let (dst_bstr, _) = self.literal_cap(dst_ty);
            let is_u8_list = matches!(src_r, ValueRepr::RuntimeArray(i) if matches!(i.elem.as_ref(), ValueRepr::Scalar(s) if s.is_unsigned() && s.bit_width == 8))
                || matches!(src_r, ValueRepr::Physical(PhysicalLayout { kind: AggregateLayoutKind::BoundedArray { elem, .. }, .. }) if matches!(elem.as_ref(), ValueRepr::Scalar(s) if s.bit_width == 8 && (s.is_raw_bits() || s.is_unsigned())));
            let is_bounded_bytes = matches!(self.types.get(src_ty), Type::BoundedBytes { .. });
            if has_rc || dst_bstr.is_some() || is_u8_list || is_bounded_bytes {
                return self.xconv_bytes_to_ascii_or_text(
                    dest, conv, arg, src_ty, dst_ty, src_r, dst_r, false, cur, comp,
                );
            }
        }
        // 4. Sequence-to-sequence regrouping / same-width reinterpretation
        let (Some(src_k), Some(dst_k)) = (
            self.classify_seq_kind(src_ty, src_r),
            self.classify_seq_kind(dst_ty, dst_r),
        ) else {
            return Ok(false);
        };
        // Only regroup/reinterpret when at least one side is `Bytes`/`BoundedBytes` or `Bits`.
        // Pure numeric-to-numeric list conversions (e.g. `list<i32> -> list<f32>`) must decline
        // rather than silently raw-bitcasting element patterns.
        if !src_k.is_raw_bits_or_bytes() && !dst_k.is_raw_bits_or_bytes() {
            return Ok(false);
        }
        let src_wb = src_k.elem_bytes();
        let dst_wb = dst_k.elem_bytes();
        let has_endian = self
            .param_word(conv, |w| matches!(w, "le" | "be"))
            .is_some();

        // Preserve existing copy / bounded-array paths when shapes match and no `via` hint is given.
        if !has_endian && src_k.is_exact_same_shape(&dst_k) {
            return Ok(false);
        }
        // Same-width `Bytes -> Bytes` (including `via le|be` 8-bit no-op)
        if src_k.is_bytes() && dst_k.is_bytes() {
            let ptr = self.expect_handle_ptr(arg, src_r, cur, comp)?;
            if let SeqKind::Bytes { cap: Some(cap) } = dst_k {
                let len = self.load_i64(&mut cur.insts, ptr);
                let bad = self.cmp_i(&mut cur.insts, CmpOp::UGt, len, cap);
                let f = xf_msg(LABEL_BYTES, LABEL_BYTES, trap_text::BYTES_TO_BOUNDED_FAILED);
                self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |_, _, _| {
                    Ok(LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Bytes,
                    })
                })?;
            } else {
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
        // Require `via le|be` when element width changes.
        let endian = if src_wb == dst_wb {
            Endian::Little
        } else {
            let Some(e) = self.resolve_endian(conv, dst_wb.max(src_wb)) else {
                return Ok(false);
            };
            e
        };
        self.lower_seq_regroup(
            dest, conv, arg, src_r, dst_r, src_k, dst_k, endian, cur, comp,
        )?;
        Ok(true)
    }

    fn emit_regroup_loop(
        &mut self,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
        count: ValId,
        mut body: impl FnMut(
            &mut Self,
            ValId,
            &mut BlockCursor,
            &mut Vec<Block>,
        ) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        let idx = self.i64_slot(&mut cur.insts, 0);
        let [head, body_bb, exit] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, head, head, saved.clone());
        let i = self.load_i64(&mut cur.insts, idx);
        let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, count);
        seal_br(cur, comp, cont, body_bb, exit, body_bb, saved.clone());
        body(self, i, cur, comp)?;
        let ni = self.i64_add(&mut cur.insts, i, 1);
        self.store_i64(&mut cur.insts, idx, ni);
        seal_jmp(cur, comp, head, exit, saved);
        Ok(())
    }

    fn load_seq_src(
        &mut self,
        arg: &MirOperand,
        src_r: &ValueRepr,
        src_k: &SeqKind,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        match src_k {
            SeqKind::Bytes { .. } => {
                let ptr = self.expect_handle_ptr(arg, src_r, cur, comp)?;
                let len = self.load_i64(&mut cur.insts, ptr);
                Ok((ptr, len))
            }
            SeqKind::Array { .. } => {
                let handle = self.expect_array_handle(arg, src_r, cur, comp)?;
                let imp = self.imports.array_length();
                let len = self.call_rt_import_val(&mut cur.insts, imp, &[handle], Ty::I64);
                Ok((handle, len))
            }
            SeqKind::Bounded { .. } => {
                let addr = self.expect_phys_addr(arg, src_r, cur, comp)?;
                let len = self.load_i64(&mut cur.insts, addr);
                Ok((addr, len))
            }
        }
    }

    fn read_byte_from_seq(
        &mut self,
        src_k: &SeqKind,
        base: ValId,
        idx: ValId,
        cur: &mut BlockCursor,
    ) -> ValId {
        match src_k {
            SeqKind::Bytes { .. } => {
                let data = self.emit_ptr_offset(&mut cur.insts, base, 8);
                let p = self.ptr_add(&mut cur.insts, data, idx);
                self.ld_u8_z(&mut cur.insts, p, 0)
            }
            SeqKind::Array { .. } => {
                let w = self.emit_array_get(&mut cur.insts, base, idx);
                self.bit_i(&mut cur.insts, BitOp::And, w, 0xFF)
            }
            SeqKind::Bounded {
                stride,
                data_offset,
                ..
            } => {
                let data = self.emit_ptr_offset(&mut cur.insts, base, *data_offset);
                let sv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(*stride)));
                let off = self.i64_bin(&mut cur.insts, IntBinOp::Mul, idx, sv);
                let p = self.ptr_add(&mut cur.insts, data, off);
                self.ld_u8_z(&mut cur.insts, p, 0)
            }
        }
    }

    fn read_elem_raw_bits(
        &mut self,
        src_k: &SeqKind,
        base: ValId,
        idx: ValId,
        cur: &mut BlockCursor,
    ) -> ValId {
        match src_k {
            SeqKind::Bytes { .. } => self.read_byte_from_seq(src_k, base, idx, cur),
            SeqKind::Array { elem, .. } => {
                let raw = self.emit_array_get(&mut cur.insts, base, idx);
                if let Some(fmt) = elem.half_fmt {
                    let f = self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, raw, Ty::F64);
                    self.half_to_bits(&mut cur.insts, f, fmt)
                } else if elem.bytes < 8 {
                    self.bit_i(&mut cur.insts, BitOp::And, raw, byte_mask(elem.bytes))
                } else {
                    raw
                }
            }
            SeqKind::Bounded {
                elem,
                stride,
                data_offset,
                ..
            } => {
                let data = self.emit_ptr_offset(&mut cur.insts, base, *data_offset);
                let sv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(*stride)));
                let off = self.i64_bin(&mut cur.insts, IntBinOp::Mul, idx, sv);
                let p = self.ptr_add(&mut cur.insts, data, off);
                let LoweredValue::Scalar(v, si) =
                    self.load_from_addr(&mut cur.insts, p, &ValueRepr::Scalar(elem.si))
                else {
                    unreachable!("regroup element is scalar")
                };
                self.scalar_to_raw_bits(&mut cur.insts, v, si, elem.half_fmt)
            }
        }
    }

    fn half_to_bits(&mut self, insts: &mut Vec<Inst>, f: ValId, fmt: FloatFormat) -> ValId {
        if fmt == FloatFormat::F16 {
            let imp = self.imports.f16_to_bits();
            self.call_rt_import_val(insts, imp, &[f], Ty::I64)
        } else {
            let pf = self.emit_const(insts, Constant::I32(pack_float_format(fmt)));
            let imp = self.imports.param_float_to_bits();
            self.call_rt_import_val(insts, imp, &[f, pf], Ty::I64)
        }
    }

    fn half_from_bits(&mut self, insts: &mut Vec<Inst>, bits: ValId, fmt: FloatFormat) -> ValId {
        if fmt == FloatFormat::F16 {
            let imp = self.imports.f16_from_bits();
            self.call_rt_import_val(insts, imp, &[bits], Ty::F64)
        } else {
            let pf = self.emit_const(insts, Constant::I32(pack_float_format(fmt)));
            let imp = self.imports.param_float_from_bits();
            self.call_rt_import_val(insts, imp, &[bits, pf], Ty::F64)
        }
    }

    fn scalar_to_raw_bits(
        &mut self,
        insts: &mut Vec<Inst>,
        v: ValId,
        si: ScalarInfo,
        half_fmt: Option<FloatFormat>,
    ) -> ValId {
        match si.ty {
            Ty::F32 => {
                let v32 = self.emit_convert(insts, ConvertOp::Bitcast, v, Ty::I32);
                self.emit_convert(insts, ConvertOp::ZExt, v32, Ty::I64)
            }
            Ty::F64 => {
                if let Some(fmt) = half_fmt {
                    self.half_to_bits(insts, v, fmt)
                } else {
                    self.emit_convert(insts, ConvertOp::Bitcast, v, Ty::I64)
                }
            }
            Ty::I64 => v,
            _ => self.emit_convert(insts, ConvertOp::ZExt, v, Ty::I64),
        }
    }

    fn raw_bits_to_array_word(
        &mut self,
        insts: &mut Vec<Inst>,
        bits: ValId,
        elem: ElemSpec,
    ) -> ValId {
        if let Some(fmt) = elem.half_fmt {
            let f = self.half_from_bits(insts, bits, fmt);
            self.emit_convert(insts, ConvertOp::Bitcast, f, Ty::I64)
        } else if elem.si.ty.is_float() {
            if elem.bytes == 4 {
                self.bit_i(insts, BitOp::And, bits, 0xFFFF_FFFF)
            } else {
                bits
            }
        } else if elem.si.is_signed_int() && elem.bytes < 8 {
            let tr = self.emit_convert(insts, ConvertOp::Trunc, bits, elem.si.ty);
            self.emit_convert(insts, ConvertOp::SExt, tr, Ty::I64)
        } else if elem.bytes < 8 {
            self.bit_i(insts, BitOp::And, bits, byte_mask(elem.bytes))
        } else {
            bits
        }
    }

    fn raw_bits_to_lowered(
        &mut self,
        insts: &mut Vec<Inst>,
        bits: ValId,
        elem: ElemSpec,
    ) -> LoweredValue {
        let v = match elem.si.ty {
            Ty::F32 => {
                let v32 = self.emit_convert(insts, ConvertOp::Trunc, bits, Ty::I32);
                self.emit_convert(insts, ConvertOp::Bitcast, v32, Ty::F32)
            }
            Ty::F64 => {
                if let Some(fmt) = elem.half_fmt {
                    self.half_from_bits(insts, bits, fmt)
                } else {
                    self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::F64)
                }
            }
            Ty::I64 => bits,
            t => {
                let tr = self.emit_convert(insts, ConvertOp::Trunc, bits, t);
                self.canonicalize(insts, tr, elem.si)
            }
        };
        LoweredValue::Scalar(v, elem.si)
    }

    fn init_seq_dst(&mut self, dst_k: &SeqKind, count: ValId, cur: &mut BlockCursor) -> ValId {
        match dst_k {
            SeqKind::Bytes { .. } => {
                let total = self.i64_add(&mut cur.insts, count, 8);
                let buf = self.arena_buf(&mut cur.insts, total, 8);
                self.store_i64(&mut cur.insts, buf, count);
                buf
            }
            SeqKind::Array { value_kind, .. } => {
                let slot = self.slot_addr(&mut cur.insts, 8, 8);
                let arr = self.emit_array_new(&mut cur.insts, *value_kind);
                self.st_ptr(&mut cur.insts, slot, arr);
                slot
            }
            SeqKind::Bounded { layout, .. } => {
                let addr = self.slot_addr(&mut cur.insts, layout.size, layout.align);
                self.store_i64(&mut cur.insts, addr, count);
                addr
            }
        }
    }

    fn write_elem_to_dst(
        &mut self,
        dst_k: &SeqKind,
        dst_state: ValId,
        idx: ValId,
        bits: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match dst_k {
            SeqKind::Bytes { .. } => {
                let data = self.emit_ptr_offset(&mut cur.insts, dst_state, 8);
                let p = self.ptr_add(&mut cur.insts, data, idx);
                let b8 = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, bits, Ty::I8);
                self.st_u8(&mut cur.insts, p, 0, b8);
            }
            SeqKind::Array { elem, .. } => {
                let word = self.raw_bits_to_array_word(&mut cur.insts, bits, *elem);
                let arr = self.emit_load_ptr(&mut cur.insts, dst_state, 0);
                let narr = self.emit_array_push(&mut cur.insts, arr, word);
                self.st_ptr(&mut cur.insts, dst_state, narr);
            }
            SeqKind::Bounded {
                elem,
                stride,
                data_offset,
                ..
            } => {
                let data = self.emit_ptr_offset(&mut cur.insts, dst_state, *data_offset);
                let sv = self.emit_const(&mut cur.insts, Constant::I64(i64::from(*stride)));
                let off = self.i64_bin(&mut cur.insts, IntBinOp::Mul, idx, sv);
                let p = self.ptr_add(&mut cur.insts, data, off);
                let lv = self.raw_bits_to_lowered(&mut cur.insts, bits, *elem);
                self.store_into_offset(p, 0, &ValueRepr::Scalar(elem.si), lv, cur, comp)?;
            }
        }
        Ok(())
    }

    fn finish_seq_dst(
        &mut self,
        dst_k: &SeqKind,
        dst_state: ValId,
        cur: &mut BlockCursor,
    ) -> LoweredValue {
        match dst_k {
            SeqKind::Bytes { .. } => LoweredValue::Handle {
                ptr: dst_state,
                kind: HandleKind::Bytes,
            },
            SeqKind::Array { .. } => LoweredValue::RuntimeArray {
                handle: self.emit_load_ptr(&mut cur.insts, dst_state, 0),
            },
            SeqKind::Bounded { layout, .. } => LoweredValue::Physical {
                addr: dst_state,
                layout: layout.clone(),
                base_place: None,
            },
        }
    }

    fn pack_seq_to_bytes_buf(
        &mut self,
        src_k: &SeqKind,
        base: ValId,
        src_len: ValId,
        endian: Endian,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let wb = src_k.elem_bytes();
        let wb_v = self.emit_const(&mut cur.insts, Constant::I64(i64::from(wb)));
        let total_bytes = self.i64_bin(&mut cur.insts, IntBinOp::Mul, src_len, wb_v);
        let alloc_sz = self.i64_add(&mut cur.insts, total_bytes, 8);
        let buf = self.arena_buf(&mut cur.insts, alloc_sz, 8);
        self.store_i64(&mut cur.insts, buf, total_bytes);
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        self.emit_regroup_loop(cur, comp, src_len, |this, i, bc, _| {
            let bits = this.read_elem_raw_bits(src_k, base, i, bc);
            let bo = this.i64_bin(&mut bc.insts, IntBinOp::Mul, i, wb_v);
            let out_p = this.ptr_add(&mut bc.insts, data, bo);
            for k in 0..wb {
                let sb = if endian == Endian::Little {
                    k
                } else {
                    wb - 1 - k
                };
                let sh = if sb == 0 {
                    bits
                } else {
                    this.bit_i(&mut bc.insts, BitOp::LShr, bits, i64::from(sb * 8))
                };
                let b8 = this.emit_convert(&mut bc.insts, ConvertOp::Trunc, sh, Ty::I8);
                this.st_u8(&mut bc.insts, out_p, i32::try_from(k).unwrap_or(0), b8);
            }
            Ok(())
        })?;
        Ok((buf, total_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_seq_regroup(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        src_k: SeqKind,
        dst_k: SeqKind,
        endian: Endian,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (src_base, src_len) = self.load_seq_src(arg, src_r, &src_k, cur, comp)?;
        let src_wb = src_k.elem_bytes();
        let dst_wb = dst_k.elem_bytes();

        // Compute `byte_len`, `ragged`, and `dst_count`.
        let byte_len = if src_wb == 1 {
            src_len
        } else {
            let sw = self.emit_const(&mut cur.insts, Constant::I64(i64::from(src_wb)));
            self.i64_bin(&mut cur.insts, IntBinOp::Mul, src_len, sw)
        };
        let (dst_count, ragged) = if src_wb == dst_wb {
            (src_len, self.emit_const(&mut cur.insts, Constant::I8(0)))
        } else if dst_wb == 1 {
            (byte_len, self.emit_const(&mut cur.insts, Constant::I8(0)))
        } else {
            let dw = self.emit_const(&mut cur.insts, Constant::I64(i64::from(dst_wb)));
            let rem = self.i64_bin(&mut cur.insts, IntBinOp::URem, byte_len, dw);
            let cnt = self.i64_bin(&mut cur.insts, IntBinOp::UDiv, byte_len, dw);
            let rag = self.cmp_i(&mut cur.insts, CmpOp::Ne, rem, 0);
            (cnt, rag)
        };

        // Check destination capacity / range bounds.
        let (over, bound_msg) = match &dst_k {
            SeqKind::Bytes { cap: Some(cap) } => (
                self.cmp_i(&mut cur.insts, CmpOp::UGt, dst_count, *cap),
                trap_text::BYTES_TO_BOUNDED_FAILED,
            ),
            SeqKind::Bounded { cap, .. } => (
                self.cmp_i(&mut cur.insts, CmpOp::UGt, dst_count, i64::from(*cap)),
                trap_text::LIST_TO_BOUNDED_FAILED,
            ),
            SeqKind::Array {
                min_len, max_len, ..
            } if *min_len > 0 || max_len.is_some() => {
                let mut oob = if *min_len > 0 {
                    self.cmp_i(
                        &mut cur.insts,
                        CmpOp::ULt,
                        dst_count,
                        i64::try_from(*min_len).unwrap_or(i64::MAX),
                    )
                } else {
                    self.emit_const(&mut cur.insts, Constant::I8(0))
                };
                if let Some(mx) = max_len {
                    let gt = self.cmp_i(
                        &mut cur.insts,
                        CmpOp::UGt,
                        dst_count,
                        i64::try_from(*mx).unwrap_or(i64::MAX),
                    );
                    oob = self.or_i8(&mut cur.insts, oob, gt);
                }
                (oob, trap_text::LIST_TO_BOUNDED_FAILED)
            }
            _ => (
                self.emit_const(&mut cur.insts, Constant::I8(0)),
                trap_text::LIST_TO_BOUNDED_FAILED,
            ),
        };
        let may_ragged = src_wb != dst_wb && dst_wb != 1;
        let may_over = matches!(
            &dst_k,
            SeqKind::Bytes { cap: Some(_) } | SeqKind::Bounded { .. }
        ) || matches!(
            &dst_k,
            SeqKind::Array { min_len, max_len, .. } if *min_len > 0 || max_len.is_some()
        );
        let build_ok = |this: &mut Self,
                        c: &mut BlockCursor,
                        cp: &mut Vec<Block>|
         -> Result<LoweredValue, LowerError> {
            // Fast path: narrow directly into `Bytes`
            if src_wb > 1 && dst_k.is_bytes() {
                let (buf, _) =
                    this.pack_seq_to_bytes_buf(&src_k, src_base, src_len, endian, c, cp)?;
                return Ok(LoweredValue::Handle {
                    ptr: buf,
                    kind: HandleKind::Bytes,
                });
            }
            let dst_state = this.init_seq_dst(&dst_k, dst_count, c);
            if src_wb == dst_wb {
                this.emit_regroup_loop(c, cp, src_len, |t, i, bc, bcp| {
                    let bits = t.read_elem_raw_bits(&src_k, src_base, i, bc);
                    t.write_elem_to_dst(&dst_k, dst_state, i, bits, bc, bcp)
                })?;
            } else if src_wb == 1 {
                let dw = this.emit_const(&mut c.insts, Constant::I64(i64::from(dst_wb)));
                this.emit_regroup_loop(c, cp, dst_count, |t, i, bc, bcp| {
                    let b0 = t.i64_bin(&mut bc.insts, IntBinOp::Mul, i, dw);
                    let mut acc = t.emit_const(&mut bc.insts, Constant::I64(0));
                    for k in 0..dst_wb {
                        let idx = if k == 0 {
                            b0
                        } else {
                            t.i64_add(&mut bc.insts, b0, i64::from(k))
                        };
                        let byte = t.read_byte_from_seq(&src_k, src_base, idx, bc);
                        let sb = if endian == Endian::Little {
                            k
                        } else {
                            dst_wb - 1 - k
                        };
                        let sh = if sb == 0 {
                            byte
                        } else {
                            t.bit_i(&mut bc.insts, BitOp::Shl, byte, i64::from(sb * 8))
                        };
                        acc = t.emit_bit(&mut bc.insts, BitOp::Or, Ty::I64, acc, sh);
                    }
                    t.write_elem_to_dst(&dst_k, dst_state, i, acc, bc, bcp)
                })?;
            } else if dst_wb == 1 {
                let sw = this.emit_const(&mut c.insts, Constant::I64(i64::from(src_wb)));
                this.emit_regroup_loop(c, cp, src_len, |t, i, bc, bcp| {
                    let bits = t.read_elem_raw_bits(&src_k, src_base, i, bc);
                    let b0 = t.i64_bin(&mut bc.insts, IntBinOp::Mul, i, sw);
                    for k in 0..src_wb {
                        let sb = if endian == Endian::Little {
                            k
                        } else {
                            src_wb - 1 - k
                        };
                        let sh = if sb == 0 {
                            bits
                        } else {
                            t.bit_i(&mut bc.insts, BitOp::LShr, bits, i64::from(sb * 8))
                        };
                        let byte = t.bit_i(&mut bc.insts, BitOp::And, sh, 0xFF);
                        let idx = if k == 0 {
                            b0
                        } else {
                            t.i64_add(&mut bc.insts, b0, i64::from(k))
                        };
                        t.write_elem_to_dst(&dst_k, dst_state, idx, byte, bc, bcp)?;
                    }
                    Ok(())
                })?;
            } else {
                // General multi-byte -> multi-byte regroup via packed arena byte buffer.
                let (buf, _) =
                    this.pack_seq_to_bytes_buf(&src_k, src_base, src_len, endian, c, cp)?;
                let data = this.emit_ptr_offset(&mut c.insts, buf, 8);
                let dw = this.emit_const(&mut c.insts, Constant::I64(i64::from(dst_wb)));
                this.emit_regroup_loop(c, cp, dst_count, |t, i, bc, bcp| {
                    let b0 = t.i64_bin(&mut bc.insts, IntBinOp::Mul, i, dw);
                    let p = t.ptr_add(&mut bc.insts, data, b0);
                    let mut acc = t.emit_const(&mut bc.insts, Constant::I64(0));
                    for k in 0..dst_wb {
                        let byte = t.ld_u8_z(&mut bc.insts, p, i32::try_from(k).unwrap_or(0));
                        let sb = if endian == Endian::Little {
                            k
                        } else {
                            dst_wb - 1 - k
                        };
                        let sh = if sb == 0 {
                            byte
                        } else {
                            t.bit_i(&mut bc.insts, BitOp::Shl, byte, i64::from(sb * 8))
                        };
                        acc = t.emit_bit(&mut bc.insts, BitOp::Or, Ty::I64, acc, sh);
                    }
                    t.write_elem_to_dst(&dst_k, dst_state, i, acc, bc, bcp)
                })?;
            }
            Ok(this.finish_seq_dst(&dst_k, dst_state, c))
        };

        if !may_ragged && !may_over {
            let v = build_ok(self, cur, comp)?;
            return self.write_opt_dest(dest, v, cur, comp);
        }

        let failed = self.or_i8(&mut cur.insts, ragged, over);
        let msg_val = if !self.is_conversion_error_channel()
            || matches!(
                self.err_repr,
                Some(ValueRepr::Handle(HandleKind::Text | HandleKind::Value))
            ) {
            let ri = self.data.intern_text(trap_text::BITS_LIST_LENGTH_MISMATCH);
            let bi = self.data.intern_text(bound_msg);
            let rp = self.emit_data_addr(&mut cur.insts, ri);
            let bp = self.emit_data_addr(&mut cur.insts, bi);
            Some(self.emit_select(&mut cur.insts, Ty::Ptr, ragged, rp, bp))
        } else {
            None
        };
        let fail_info = XFail {
            variant: "Failed",
            from: if src_k.is_bytes() {
                LABEL_BYTES
            } else {
                "bits list"
            },
            to: if dst_k.is_bytes() {
                LABEL_BYTES
            } else {
                LABEL_LIST
            },
            msg_val,
            msg_str: None,
        };

        self.xconv_branch(failed, dest, conv, dst_r, fail_info, cur, comp, build_ok)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_ascii_to_bytes(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        dst_ty: TypeId,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let ap = self.expect_handle_ptr(arg, src_r, cur, comp)?;
        let tfa = self.imports.text_from_ascii();
        let tp = self.call_rt_import_val(&mut cur.insts, tfa, &[ap], Ty::Ptr);
        let bft = self.imports.bytes_from_text();
        let bp = self.call_rt_import_val(&mut cur.insts, bft, &[tp], Ty::Ptr);
        if let Some(cap) = self.bounded_bytes_cap(dst_ty) {
            let len = self.load_i64(&mut cur.insts, bp);
            let bad = self.cmp_i(&mut cur.insts, CmpOp::UGt, len, cap);
            let f = xf_msg(LABEL_ASCII, LABEL_BYTES, trap_text::BYTES_TO_BOUNDED_FAILED);
            self.xconv_branch(bad, dest, conv, dst_r, f, cur, comp, |_, _, _| {
                Ok(LoweredValue::Handle {
                    ptr: bp,
                    kind: HandleKind::Bytes,
                })
            })?;
        } else {
            self.write_opt_dest(
                dest,
                LoweredValue::Handle {
                    ptr: bp,
                    kind: HandleKind::Bytes,
                },
                cur,
                comp,
            )?;
        }
        Ok(true)
    }

    fn validate_bytes_buf_ascii(
        &mut self,
        buf: ValId,
        len: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        let fail_slot = self.slot_addr(&mut cur.insts, 1, 1);
        let z8 = self.emit_const(&mut cur.insts, Constant::I8(0));
        self.st_u8(&mut cur.insts, fail_slot, 0, z8);
        self.emit_regroup_loop(cur, comp, len, |this, i, bc, _| {
            let p = this.ptr_add(&mut bc.insts, data, i);
            let b = this.ld_u8_z(&mut bc.insts, p, 0);
            let bad = this.cmp_i(&mut bc.insts, CmpOp::UGt, b, 0x7F);
            let prev = this.ld_u8(&mut bc.insts, fail_slot, 0);
            let next = this.or_i8(&mut bc.insts, prev, bad);
            this.st_u8(&mut bc.insts, fail_slot, 0, next);
            Ok(())
        })?;
        Ok(self.ld_u8(&mut cur.insts, fail_slot, 0))
    }

    fn validate_bytes_buf_utf8(
        &mut self,
        buf: ValId,
        len: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> ValId {
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        let idx = self.i64_slot(&mut cur.insts, 0);
        let fail_slot = self.slot_addr(&mut cur.insts, 1, 1);
        let z8 = self.emit_const(&mut cur.insts, Constant::I8(0));
        self.st_u8(&mut cur.insts, fail_slot, 0, z8);
        let [head, body, fail, exit, a1, c2, o2, l2, c3, o3, l3, c4, l4] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, head, head, saved.clone());
        let i = self.load_i64(&mut cur.insts, idx);
        let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, len);
        seal_br(cur, comp, cont, body, exit, body, saved.clone());
        let p0 = self.ptr_add(&mut cur.insts, data, i);
        let b0 = self.ld_u8_z(&mut cur.insts, p0, 0);
        let rem = self.i64_bin(&mut cur.insts, IntBinOp::Sub, len, i);

        let is1 = self.cmp_i(&mut cur.insts, CmpOp::ULt, b0, 0x80);
        seal_br(cur, comp, is1, a1, c2, a1, saved.clone());
        let ni1 = self.i64_add(&mut cur.insts, i, 1);
        self.store_i64(&mut cur.insts, idx, ni1);
        seal_jmp(cur, comp, head, c2, saved.clone());

        let ge2 = self.cmp_i(&mut cur.insts, CmpOp::UGe, b0, 0xC2);
        let le2 = self.cmp_i(&mut cur.insts, CmpOp::ULe, b0, 0xDF);
        let in2 = self.and_i8(&mut cur.insts, ge2, le2);
        seal_br(cur, comp, in2, o2, c3, o2, saved.clone());
        let has2 = self.cmp_i(&mut cur.insts, CmpOp::UGe, rem, 2);
        seal_br(cur, comp, has2, l2, fail, l2, saved.clone());
        let b1 = self.ld_u8_z(&mut cur.insts, p0, 1);
        let m1 = self.bit_i(&mut cur.insts, BitOp::And, b1, 0xC0);
        let ok2 = self.cmp_i(&mut cur.insts, CmpOp::Eq, m1, 0x80);
        let ni2 = self.i64_add(&mut cur.insts, i, 2);
        self.store_i64(&mut cur.insts, idx, ni2);
        seal_br(cur, comp, ok2, head, fail, c3, saved.clone());

        let ge3 = self.cmp_i(&mut cur.insts, CmpOp::UGe, b0, 0xE0);
        let le3 = self.cmp_i(&mut cur.insts, CmpOp::ULe, b0, 0xEF);
        let in3 = self.and_i8(&mut cur.insts, ge3, le3);
        seal_br(cur, comp, in3, o3, c4, o3, saved.clone());
        let has3 = self.cmp_i(&mut cur.insts, CmpOp::UGe, rem, 3);
        seal_br(cur, comp, has3, l3, fail, l3, saved.clone());
        let (b1, b2) = (
            self.ld_u8_z(&mut cur.insts, p0, 1),
            self.ld_u8_z(&mut cur.insts, p0, 2),
        );
        let k1 = {
            let m = self.bit_i(&mut cur.insts, BitOp::And, b1, 0xC0);
            self.cmp_i(&mut cur.insts, CmpOp::Eq, m, 0x80)
        };
        let k2 = {
            let m = self.bit_i(&mut cur.insts, BitOp::And, b2, 0xC0);
            self.cmp_i(&mut cur.insts, CmpOp::Eq, m, 0x80)
        };
        let t0 = self.bit_i(&mut cur.insts, BitOp::And, b0, 0x0F);
        let t0 = self.bit_i(&mut cur.insts, BitOp::Shl, t0, 12);
        let t1 = self.bit_i(&mut cur.insts, BitOp::And, b1, 0x3F);
        let t1 = self.bit_i(&mut cur.insts, BitOp::Shl, t1, 6);
        let t2 = self.bit_i(&mut cur.insts, BitOp::And, b2, 0x3F);
        let cp3 = self.emit_bit(&mut cur.insts, BitOp::Or, Ty::I64, t0, t1);
        let cp3 = self.emit_bit(&mut cur.insts, BitOp::Or, Ty::I64, cp3, t2);
        let r3 = self.cmp_i(&mut cur.insts, CmpOp::UGe, cp3, 0x800);
        let sl = self.cmp_i(&mut cur.insts, CmpOp::ULt, cp3, 0xD800);
        let sh = self.cmp_i(&mut cur.insts, CmpOp::UGe, cp3, 0xE000);
        let ns = self.or_i8(&mut cur.insts, sl, sh);
        let k12 = self.and_i8(&mut cur.insts, k1, k2);
        let rn = self.and_i8(&mut cur.insts, r3, ns);
        let ok3 = self.and_i8(&mut cur.insts, k12, rn);
        let ni3 = self.i64_add(&mut cur.insts, i, 3);
        self.store_i64(&mut cur.insts, idx, ni3);
        seal_br(cur, comp, ok3, head, fail, c4, saved.clone());

        let ge4 = self.cmp_i(&mut cur.insts, CmpOp::UGe, b0, 0xF0);
        let le4 = self.cmp_i(&mut cur.insts, CmpOp::ULe, b0, 0xF4);
        let in4 = self.and_i8(&mut cur.insts, ge4, le4);
        let has4 = self.cmp_i(&mut cur.insts, CmpOp::UGe, rem, 4);
        let hdr4 = self.and_i8(&mut cur.insts, in4, has4);
        seal_br(cur, comp, hdr4, l4, fail, l4, saved.clone());
        let (b1, b2, b3) = (
            self.ld_u8_z(&mut cur.insts, p0, 1),
            self.ld_u8_z(&mut cur.insts, p0, 2),
            self.ld_u8_z(&mut cur.insts, p0, 3),
        );
        let k1 = {
            let m = self.bit_i(&mut cur.insts, BitOp::And, b1, 0xC0);
            self.cmp_i(&mut cur.insts, CmpOp::Eq, m, 0x80)
        };
        let k2 = {
            let m = self.bit_i(&mut cur.insts, BitOp::And, b2, 0xC0);
            self.cmp_i(&mut cur.insts, CmpOp::Eq, m, 0x80)
        };
        let k3 = {
            let m = self.bit_i(&mut cur.insts, BitOp::And, b3, 0xC0);
            self.cmp_i(&mut cur.insts, CmpOp::Eq, m, 0x80)
        };
        let u0 = self.bit_i(&mut cur.insts, BitOp::And, b0, 0x07);
        let u0 = self.bit_i(&mut cur.insts, BitOp::Shl, u0, 18);
        let u1 = self.bit_i(&mut cur.insts, BitOp::And, b1, 0x3F);
        let u1 = self.bit_i(&mut cur.insts, BitOp::Shl, u1, 12);
        let u2 = self.bit_i(&mut cur.insts, BitOp::And, b2, 0x3F);
        let u2 = self.bit_i(&mut cur.insts, BitOp::Shl, u2, 6);
        let u3 = self.bit_i(&mut cur.insts, BitOp::And, b3, 0x3F);
        let cp4 = self.emit_bit(&mut cur.insts, BitOp::Or, Ty::I64, u0, u1);
        let cp4 = self.emit_bit(&mut cur.insts, BitOp::Or, Ty::I64, cp4, u2);
        let cp4 = self.emit_bit(&mut cur.insts, BitOp::Or, Ty::I64, cp4, u3);
        let gl4 = self.cmp_i(&mut cur.insts, CmpOp::UGe, cp4, 0x1_0000);
        let ll4 = self.cmp_i(&mut cur.insts, CmpOp::ULe, cp4, 0x10_FFFF);
        let rr = self.and_i8(&mut cur.insts, gl4, ll4);
        let k12 = self.and_i8(&mut cur.insts, k1, k2);
        let k123 = self.and_i8(&mut cur.insts, k12, k3);
        let ok4 = self.and_i8(&mut cur.insts, k123, rr);
        let ni4 = self.i64_add(&mut cur.insts, i, 4);
        self.store_i64(&mut cur.insts, idx, ni4);
        seal_br(cur, comp, ok4, head, fail, fail, saved.clone());
        let one = self.emit_const(&mut cur.insts, Constant::I8(1));
        self.st_u8(&mut cur.insts, fail_slot, 0, one);
        seal_jmp(cur, comp, exit, exit, saved);
        self.ld_u8(&mut cur.insts, fail_slot, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn xconv_bytes_to_ascii_or_text(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_ty: TypeId,
        dst_ty: TypeId,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        is_ascii: bool,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(src_k) = self.classify_seq_kind(src_ty, src_r) else {
            return Ok(false);
        };
        let (src_base, len) = self.load_seq_src(arg, src_r, &src_k, cur, comp)?;
        let buf = if src_k.is_bytes() {
            src_base
        } else {
            let (b, _) =
                self.pack_seq_to_bytes_buf(&src_k, src_base, len, Endian::Little, cur, comp)?;
            b
        };
        let mut bad = if is_ascii {
            self.validate_bytes_buf_ascii(buf, len, cur, comp)?
        } else {
            self.validate_bytes_buf_utf8(buf, len, cur, comp)
        };
        let (b_str, b_asc) = self.literal_cap(dst_ty);
        if is_ascii && let Some(cap) = b_asc {
            let ne = self.cmp_i(&mut cur.insts, CmpOp::Ne, len, cap);
            bad = self.or_i8(&mut cur.insts, bad, ne);
        }
        let (to_label, msg) = if is_ascii {
            (LABEL_ASCII, trap_text::BYTES_TO_ASCII_FAILED)
        } else {
            (LABEL_TEXT, trap_text::BYTES_TO_TEXT_FAILED)
        };
        self.xconv_branch(
            bad,
            dest,
            conv,
            dst_r,
            xf_msg(LABEL_BYTES, to_label, msg),
            cur,
            comp,
            |this, c, cp| {
                let tfb = this.imports.text_from_bytes();
                let tp = this.call_rt_import_val(&mut c.insts, tfb, &[buf], Ty::Ptr);
                if is_ascii {
                    let aft = this.imports.ascii_from_text();
                    let ap = this.call_rt_import_val(&mut c.insts, aft, &[tp], Ty::Ptr);
                    Ok(LoweredValue::Handle {
                        ptr: ap,
                        kind: HandleKind::Ascii,
                    })
                } else if let Some(cap) = b_str {
                    this.finish_valor_bounded_handle(
                        tp,
                        HandleKind::Text,
                        Some(cap),
                        LABEL_BYTES,
                        conv,
                        dst_r,
                        c,
                        cp,
                    )
                } else {
                    Ok(LoweredValue::Handle {
                        ptr: tp,
                        kind: HandleKind::Text,
                    })
                }
            },
        )?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "bytes_regroup_test.rs"]
mod tests;
