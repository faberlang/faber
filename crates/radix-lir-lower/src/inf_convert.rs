//! `inf` conversion and store-policy lowering to schema-1 LIR.
//!
//! Handles:
//! - `inf` -> fixed integer (`Wrapping`, `Saturating`, `Trapping`), including
//!   non-native bit-widths (`signed[W]` / `unsigned[W]`), `RangedInt` (including
//!   `u64` high ranges and `i128`/`u128` bounds), store-site traps (exit 70),
//!   explicit narrowing traps (exit 65), `recovery` / `recovery_block`, and
//!   conversion error channels (`ConversioFault`, `textus`, `ignotum`).
//! - `valor` / `valor ∪ none` / `nil` -> `inf` with full recovery and error
//!   channel routing.
//! - `float` / `text` -> `inf` with full recovery and error channel routing.
//! - `inf` <-> `Bytes` / `BoundedBytes` / `list<b8>` / `list<u8>` honoring
//!   `via be` / `via le` minimal two's-complement byte order.
//! - Handoff of `inf -> BoundedAscii` (e.g. `via hex|bin|oct`) to
//!   `extra_converts.rs::xconv_pack_ascii`.
//! - `WideLimbs -> inf` coercion via `wide_limbs_text` + `inf_digits`.

use super::{any_float_format, f64_info, pack_float_format};
use crate::aggregate::LoweredValue;
use crate::conversion_errors::{ConversionFailureSource, LABEL_INT};
use crate::layout::{AggregateLayoutKind, HandleKind, ValueRepr, peel_aliases};
use crate::wide::wide_spec;
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_lir::{
    AlignFact, BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, MemFlags, Op, Term,
    TrapKind, Ty, ValId,
};
use radix_mir_core::{MirConversion, MirPlace, MirType};
use radix_types::{FloatFormat, IntPolicy, Type, TypeId};

const VALUE_SOURCE_LABEL: &str = "valor";

fn is_byte_scalar(repr: &ValueRepr) -> bool {
    matches!(
        repr,
        ValueRepr::Scalar(info)
            if info.bit_width == 8
                && !info.ty.is_float()
                && (info.is_unsigned() || info.is_raw_bits())
    )
}

fn split_i128_pair(value: i128) -> (i64, i64) {
    let bytes = value.to_le_bytes();
    let lo = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let hi = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    (lo, hi)
}

impl FnLowerer<'_> {
    /// Resolve `via be` (`1`) vs `via le` / default (`0`) for `inf <-> bytes` conversions.
    fn inf_bytes_big_endian(&self, conv: &MirConversion) -> i32 {
        let Some(interner) = self.interner else {
            return 0;
        };
        i32::from(conv.params.iter().any(|p| interner.resolve(*p) == "be"))
    }

    /// Construct an `inf` handle representing an arbitrary `u128` value (including `>= 2^127`).
    fn emit_inf_from_u128(&mut self, insts: &mut Vec<Inst>, value: u128) -> ValId {
        if let Ok(signed) = i128::try_from(value) {
            let (lo, hi) = split_i128_pair(signed);
            let lo_v = self.emit_const(insts, Constant::I64(lo));
            let hi_v = self.emit_const(insts, Constant::I64(hi));
            let imp = self.imports.inf_wide();
            self.call_rt_import_val(insts, imp, &[lo_v, hi_v], Ty::Ptr)
        } else {
            let digits = value.to_string();
            let ptr = self.emit_text_ptr(insts, &digits);
            let imp = self.imports.inf_digits();
            self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr)
        }
    }

    /// Construct an `inf` handle representing `1 << shift` (exact for any shift >= 0).
    fn emit_inf_pow2(&mut self, insts: &mut Vec<Inst>, shift: i64) -> ValId {
        let one_v = self.emit_const(insts, Constant::I64(1));
        let shift_v = self.emit_const(insts, Constant::I64(shift));
        let inf_int = self.imports.inf_int();
        let one_inf = self.call_rt_import_val(insts, inf_int, &[one_v], Ty::Ptr);
        let shift_inf = self.call_rt_import_val(insts, inf_int, &[shift_v], Ty::Ptr);
        let dir = self.emit_const(insts, Constant::I32(0));
        let shl_imp = self.imports.inf_shift();
        self.call_rt_import_val(insts, shl_imp, &[one_inf, shift_inf, dir], Ty::Ptr)
    }

    /// Extract the low 64 bits of an `inf` handle as a raw `i64` bit pattern (exact modulo `2^64`).
    fn emit_inf_low_u64(&mut self, insts: &mut Vec<Inst>, inf_ptr: ValId) -> ValId {
        let two_64 = self.emit_inf_pow2(insts, 64);
        let rem_op = self.emit_const(insts, Constant::I32(4));
        let bin_imp = self.imports.inf_binary();
        let reduced = self.call_rt_import_val(insts, bin_imp, &[inf_ptr, two_64, rem_op], Ty::Ptr);
        let to_u64 = self.imports.inf_to_u64();
        self.call_rt_import_val(insts, to_u64, &[reduced], Ty::I64)
    }

    /// Extract the exact two's-complement 128-bit pattern of an `inf` already known to fit in
    /// `i128` or `u128` (or reduced modulo `2^128`).
    fn emit_inf_to_i128_bits(&mut self, insts: &mut Vec<Inst>, inf_ptr: ValId) -> ValId {
        let two_128 = self.emit_inf_pow2(insts, 128);
        let rem_op = self.emit_const(insts, Constant::I32(4));
        let bin_imp = self.imports.inf_binary();
        let reduced = self.call_rt_import_val(insts, bin_imp, &[inf_ptr, two_128, rem_op], Ty::Ptr);
        let lo = self.emit_inf_low_u64(insts, reduced);
        let sixty_four = self.emit_const(insts, Constant::I64(64));
        let inf_int = self.imports.inf_int();
        let shift_inf = self.call_rt_import_val(insts, inf_int, &[sixty_four], Ty::Ptr);
        let dir = self.emit_const(insts, Constant::I32(1));
        let shl_imp = self.imports.inf_shift();
        let hi_inf = self.call_rt_import_val(insts, shl_imp, &[reduced, shift_inf, dir], Ty::Ptr);
        let to_u64 = self.imports.inf_to_u64();
        let hi = self.call_rt_import_val(insts, to_u64, &[hi_inf], Ty::I64);
        let lo_128 = self.emit_convert(insts, ConvertOp::ZExt, lo, Ty::I128);
        let hi_128 = self.emit_convert(insts, ConvertOp::ZExt, hi, Ty::I128);
        let shift_128 = self.emit_const(insts, Constant::I128(64));
        let hi_shifted = self.emit_bit(insts, BitOp::Shl, Ty::I128, hi_128, shift_128);
        self.emit_bit(insts, BitOp::Or, Ty::I128, hi_shifted, lo_128)
    }

    /// Extract a scalar constant `i128` encoded for `dst_info`'s carrier type.
    fn emit_i128_as_dst(
        &mut self,
        insts: &mut Vec<Inst>,
        value: i128,
        dst_info: ScalarInfo,
    ) -> ValId {
        let raw = self.emit_const(insts, crate::emit::encode_constant(dst_info.ty, value));
        self.canonicalize(insts, raw, dst_info)
    }

    /// Convert an `inf` handle known to fit within `[lo, hi]` into `dst_info`.
    fn emit_inf_in_range_to_scalar(
        &mut self,
        insts: &mut Vec<Inst>,
        inf_ptr: ValId,
        lo: i128,
        hi: i128,
        dst_info: ScalarInfo,
    ) -> ValId {
        if dst_info.ty == Ty::I128 {
            let bits = self.emit_inf_to_i128_bits(insts, inf_ptr);
            self.canonicalize(insts, bits, dst_info)
        } else if lo >= 0 && hi <= i128::from(u64::MAX) {
            let to_u64 = self.imports.inf_to_u64();
            let raw = self.call_rt_import_val(insts, to_u64, &[inf_ptr], Ty::I64);
            let out = if dst_info.ty == Ty::I64 {
                raw
            } else {
                self.emit_convert(insts, ConvertOp::Trunc, raw, dst_info.ty)
            };
            self.canonicalize(insts, out, dst_info)
        } else if let (Ok(lo64), Ok(hi64)) = (i64::try_from(lo), i64::try_from(hi)) {
            let lo_v = self.emit_const(insts, Constant::I64(lo64));
            let hi_v = self.emit_const(insts, Constant::I64(hi64));
            let to_int = self.imports.inf_to_int();
            let raw = self.call_rt_import_val(insts, to_int, &[inf_ptr, lo_v, hi_v], Ty::I64);
            let out = if dst_info.ty == Ty::I64 {
                raw
            } else {
                self.emit_convert(insts, ConvertOp::Trunc, raw, dst_info.ty)
            };
            self.canonicalize(insts, out, dst_info)
        } else {
            let bits = self.emit_inf_to_i128_bits(insts, inf_ptr);
            let out = self.emit_convert(insts, ConvertOp::Trunc, bits, dst_info.ty);
            self.canonicalize(insts, out, dst_info)
        }
    }

    /// Coerce a `LoweredValue` fallback operand into `HandleKind::Inf` when recovery targets `inf`.
    fn coerce_inf_recovery_operand(
        &mut self,
        fb: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        let ptr = self.coerce_to_inf(fb, insts)?;
        Ok(LoweredValue::Handle {
            ptr,
            kind: HandleKind::Inf,
        })
    }

    /// Finish a fallible `-> Inf` conversion honoring `recovery_block`, `recovery`,
    /// conversion error channels, and exit-65 conversion traps.
    #[allow(clippy::too_many_arguments)]
    fn finish_inf_producing_fallible(
        &mut self,
        failed: ValId,
        inf_ptr: ValId,
        source: ConversionFailureSource,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if conv.recovery.is_some() || conv.recovery_block.is_some() {
            let (ok_bb, fail_bb, done_bb) =
                (self.alloc_block(), self.alloc_block(), self.alloc_block());
            let saved_vals = cursor.block_vals.clone();
            let next = |id, vals| BlockCursor {
                cur_bb_id: id,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: vals,
            };
            let cur = std::mem::replace(cursor, next(ok_bb, saved_vals.clone()));
            completed.push(Block {
                id: cur.cur_bb_id,
                hint: BlockHint::Normal,
                params: cur.cur_bb_params,
                insts: cur.insts,
                term: Term::Branch {
                    cond: failed,
                    then_bb: fail_bb,
                    then_args: vec![],
                    else_bb: ok_bb,
                    else_args: vec![],
                },
            });
            self.write_optional_dest(
                destination,
                LoweredValue::Handle {
                    ptr: inf_ptr,
                    kind: HandleKind::Inf,
                },
                cursor,
                completed,
            )?;
            let ok_done = std::mem::replace(cursor, next(fail_bb, saved_vals.clone()));
            completed.push(Block {
                id: ok_done.cur_bb_id,
                hint: BlockHint::Normal,
                params: ok_done.cur_bb_params,
                insts: ok_done.insts,
                term: Term::Jump {
                    target: done_bb,
                    args: vec![],
                },
            });
            let fail_term = if let Some(rec_bb) = conv.recovery_block {
                Term::Jump {
                    target: self.resolve_block(rec_bb)?,
                    args: vec![],
                }
            } else if let Some(rec_op) = &conv.recovery {
                let fb = self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))?;
                let fb = self.coerce_inf_recovery_operand(fb, &mut cursor.insts)?;
                self.write_optional_dest(destination, fb, cursor, completed)?;
                Term::Jump {
                    target: done_bb,
                    args: vec![],
                }
            } else {
                Term::Jump {
                    target: done_bb,
                    args: vec![],
                }
            };
            let fail_done = std::mem::replace(cursor, next(done_bb, saved_vals));
            completed.push(Block {
                id: fail_done.cur_bb_id,
                hint: BlockHint::Normal,
                params: fail_done.cur_bb_params,
                insts: fail_done.insts,
                term: fail_term,
            });
            Ok(())
        } else {
            self.emit_conversion_failure(failed, source, cursor, completed)?;
            self.write_optional_dest(
                destination,
                LoweredValue::Handle {
                    ptr: inf_ptr,
                    kind: HandleKind::Inf,
                },
                cursor,
                completed,
            )
        }
    }

    /// Unbox a `Handle(Value)` pointer into `Handle(Inf)` honoring recovery & error channels.
    #[allow(clippy::too_many_arguments)]
    fn lower_value_ptr_to_inf(
        &mut self,
        valor_ptr: ValId,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let imp = self.imports.inf_unbox();
        let out = self.call_rt_import_val(&mut cursor.insts, imp, &[valor_ptr], Ty::Ptr);
        let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        let bad = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, out, null);
        self.finish_inf_producing_fallible(
            bad,
            out,
            ConversionFailureSource::Fault {
                variant: "Failed",
                from: VALUE_SOURCE_LABEL,
                to: LABEL_INT,
                err_msg: None,
            },
            destination,
            conv,
            dst_repr,
            cursor,
            completed,
        )
    }

    /// Copy a length-prefixed `Bytes` handle (`[len: i64][u8; len]`) into a fresh `list<b8>` / `list<u8>`.
    fn copy_bytes_to_byte_list(
        &mut self,
        bytes_ptr: ValId,
        value_kind: u32,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let len = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(len, Ty::I64)],
            op: Op::Load {
                addr: bytes_ptr,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags {
                    align: AlignFact::Bytes(8),
                    volatile: false,
                },
            },
        });
        let data = self.emit_ptr_offset(&mut cursor.insts, bytes_ptr, 8);
        let init_list = self.emit_array_new(&mut cursor.insts, value_kind);
        let list_slot = self.alloc_layout_slot(8, 8);
        let list_addr = self.emit_stack_addr(&mut cursor.insts, list_slot);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: list_addr,
                offset: 0,
                val: init_list,
                flags: MemFlags::natural(),
            },
        });
        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: idx_addr,
                offset: 0,
                val: zero,
                flags: MemFlags::natural(),
            },
        });
        let hdr_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let exit_bb = self.alloc_block();
        let saved_vals = cursor.block_vals.clone();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: hdr_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals.clone(),
            },
        );
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![],
            },
        });
        let cur_i = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(cur_i, Ty::I64)],
            op: Op::Load {
                addr: idx_addr,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        let cond = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, cur_i, len);
        let hdr_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: body_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals.clone(),
            },
        );
        completed.push(Block {
            id: hdr_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: hdr_done.cur_bb_params,
            insts: hdr_done.insts,
            term: Term::Branch {
                cond,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });
        let elem_ptr = self.emit_tagged(
            &mut cursor.insts,
            Ty::Ptr,
            Op::PtrAdd {
                base: data,
                offset: cur_i,
            },
        );
        let byte = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(byte, Ty::I8)],
            op: Op::Load {
                addr: elem_ptr,
                offset: 0,
                ty: Ty::I8,
                flags: MemFlags::natural(),
            },
        });
        let byte_i64 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, byte, Ty::I64);
        let cur_list = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(cur_list, Ty::Ptr)],
            op: Op::Load {
                addr: list_addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        let next_list = self.emit_array_push(&mut cursor.insts, cur_list, byte_i64);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: list_addr,
                offset: 0,
                val: next_list,
                flags: MemFlags::natural(),
            },
        });
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let next_i = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: radix_lir::IntBinOp::Add,
                lhs: cur_i,
                rhs: one,
            },
        );
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: idx_addr,
                offset: 0,
                val: next_i,
                flags: MemFlags::natural(),
            },
        });
        let body_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: exit_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals,
            },
        );
        completed.push(Block {
            id: body_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: body_done.cur_bb_params,
            insts: body_done.insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![],
            },
        });
        let out_list = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(out_list, Ty::Ptr)],
            op: Op::Load {
                addr: list_addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        Ok(out_list)
    }

    /// Emit the contextual exit-70 store trap for an out-of-range `inf` store using the exact
    /// semantic target marker (`trapping<i32, 1‥11>`, `trapping<unsigned[6], 0‥10>`, etc.).
    #[allow(clippy::too_many_arguments)]
    fn emit_inf_store_trap_with_marker(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        failed: ValId,
        inf_ptr: ValId,
        conv: &MirConversion,
        dst_ty: TypeId,
        dst_info: ScalarInfo,
    ) {
        let marker = self.store_target_marker(dst_ty, dst_info);
        let suffix = conv.store.as_ref().map_or_else(
            || format!(" -> {marker} (integer overflow)"),
            |site| {
                let slot = site
                    .slot
                    .and_then(|sym| self.interner.map(|i| i.resolve(sym)));
                let mut s =
                    radix_mir_core::store_trap::store_trap_suffix(site, slot, &marker, false);
                s.push_str(" (integer overflow)");
                s
            },
        );
        let suffix_data = self.data.intern_raw_utf8(&suffix);
        let suffix_len = i64::try_from(suffix.len()).unwrap_or(0);
        let trap_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: failed,
                then_bb: trap_bb,
                then_args: vec![],
                else_bb: cont_bb,
                else_args: vec![],
            },
        });
        let mut trap_insts = Vec::new();
        let s_ptr = self.emit_data_addr(&mut trap_insts, suffix_data);
        let s_len = self.emit_const(&mut trap_insts, Constant::I64(suffix_len));
        let uns = self.emit_const(
            &mut trap_insts,
            Constant::I8(i8::from(dst_info.is_unsigned())),
        );
        let trap_imp = self.imports.inf_trap_store();
        self.call_rt_import_void(&mut trap_insts, trap_imp, &[inf_ptr, s_ptr, s_len, uns]);
        completed.push(Block {
            id: trap_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: trap_insts,
            term: Term::Trap {
                kind: TrapKind::StoreOverflow,
                site: 0,
            },
        });
        cursor.cur_bb_id = cont_bb;
        cursor.block_vals.clear();
    }

    /// Check `inf_ptr` against inclusive `[lo, hi]`, returning `(raw_scalar, raw_ty, failed, status_i32)`.
    fn emit_inf_range_check_to_scalar(
        &mut self,
        insts: &mut Vec<Inst>,
        inf_ptr: ValId,
        lo: i128,
        hi: i128,
        dst_info: ScalarInfo,
    ) -> (ValId, Ty, ValId, ValId) {
        let status_imp = self.imports.numeric_parse_status();
        if dst_info.ty != Ty::I128 && lo >= 0 && hi <= i128::from(u64::MAX) {
            let to_u64 = self.imports.inf_to_u64();
            let raw64 = self.call_rt_import_val(insts, to_u64, &[inf_ptr], Ty::I64);
            let status = self.call_rt_import_val(insts, status_imp, &[], Ty::I32);
            let zero32 = self.emit_const(insts, Constant::I32(0));
            let mut failed = self.emit_cmp(insts, CmpOp::Ne, status, zero32);
            let lo_u64 = u64::try_from(lo).unwrap_or(0);
            let hi_u64 = u64::try_from(hi).unwrap_or(u64::MAX);
            if lo_u64 > 0 {
                let lo_c = self.emit_const(insts, Constant::I64(lo_u64.cast_signed()));
                let below = self.emit_cmp(insts, CmpOp::ULt, raw64, lo_c);
                failed = self.emit_bit(insts, BitOp::Or, Ty::I8, failed, below);
            }
            if hi_u64 < u64::MAX {
                let hi_c = self.emit_const(insts, Constant::I64(hi_u64.cast_signed()));
                let above = self.emit_cmp(insts, CmpOp::UGt, raw64, hi_c);
                failed = self.emit_bit(insts, BitOp::Or, Ty::I8, failed, above);
            }
            let status_6 = self.emit_const(insts, Constant::I32(6));
            (raw64, Ty::I64, failed, status_6)
        } else if dst_info.ty != Ty::I128
            && let (Ok(lo64), Ok(hi64)) = (i64::try_from(lo), i64::try_from(hi))
        {
            let lo_v = self.emit_const(insts, Constant::I64(lo64));
            let hi_v = self.emit_const(insts, Constant::I64(hi64));
            let to_int = self.imports.inf_to_int();
            let raw64 = self.call_rt_import_val(insts, to_int, &[inf_ptr, lo_v, hi_v], Ty::I64);
            let status = self.call_rt_import_val(insts, status_imp, &[], Ty::I32);
            let zero32 = self.emit_const(insts, Constant::I32(0));
            let failed = self.emit_cmp(insts, CmpOp::Ne, status, zero32);
            (raw64, Ty::I64, failed, status)
        } else {
            let (lo_lo, lo_hi) = split_i128_pair(lo);
            let (hi_lo, hi_hi) = split_i128_pair(hi);
            let lo_lo_v = self.emit_const(insts, Constant::I64(lo_lo));
            let lo_hi_v = self.emit_const(insts, Constant::I64(lo_hi));
            let hi_lo_v = self.emit_const(insts, Constant::I64(hi_lo));
            let hi_hi_v = self.emit_const(insts, Constant::I64(hi_hi));
            let inf_wide = self.imports.inf_wide();
            let lo_inf = self.call_rt_import_val(insts, inf_wide, &[lo_lo_v, lo_hi_v], Ty::Ptr);
            let hi_inf = self.call_rt_import_val(insts, inf_wide, &[hi_lo_v, hi_hi_v], Ty::Ptr);
            let cmp_imp = self.imports.inf_compare();
            let ord_lo = self.call_rt_import_val(insts, cmp_imp, &[inf_ptr, lo_inf], Ty::I32);
            let ord_hi = self.call_rt_import_val(insts, cmp_imp, &[inf_ptr, hi_inf], Ty::I32);
            let zero32 = self.emit_const(insts, Constant::I32(0));
            let below = self.emit_cmp(insts, CmpOp::SLt, ord_lo, zero32);
            let above = self.emit_cmp(insts, CmpOp::SGt, ord_hi, zero32);
            let failed = self.emit_bit(insts, BitOp::Or, Ty::I8, below, above);
            let status_6 = self.emit_const(insts, Constant::I32(6));
            let raw_128 = self.emit_inf_to_i128_bits(insts, inf_ptr);
            (raw_128, Ty::I128, failed, status_6)
        }
    }

    /// Lower a trapping `inf -> fixed int` conversion with recovery, store trap (exit 70),
    /// error channel, or explicit conversion trap (exit 65).
    #[allow(clippy::too_many_arguments)]
    fn finish_inf_to_int_checked(
        &mut self,
        inf_ptr: ValId,
        lo: i128,
        hi: i128,
        is_full_u128: bool,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_ty: TypeId,
        dst_info: ScalarInfo,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (out_val, raw_ty, failed, status) = if is_full_u128 {
            let zero_inf = self.emit_inf_from_u128(&mut cursor.insts, 0);
            let max_inf = self.emit_inf_from_u128(&mut cursor.insts, u128::MAX);
            let cmp_imp = self.imports.inf_compare();
            let ord_lo =
                self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[inf_ptr, zero_inf], Ty::I32);
            let ord_hi =
                self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[inf_ptr, max_inf], Ty::I32);
            let zero32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
            let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, ord_lo, zero32);
            let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, ord_hi, zero32);
            let failed = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
            let status = self.emit_const(&mut cursor.insts, Constant::I32(6));
            let raw = self.emit_inf_to_i128_bits(&mut cursor.insts, inf_ptr);
            (raw, Ty::I128, failed, status)
        } else {
            self.emit_inf_range_check_to_scalar(&mut cursor.insts, inf_ptr, lo, hi, dst_info)
        };
        if conv.recovery.is_some() || conv.recovery_block.is_some() {
            return self.emit_branch_with_recovery(
                failed,
                destination,
                conv,
                dst_repr,
                cursor,
                completed,
                |this, bc, _| {
                    let narrowed = if raw_ty == dst_info.ty {
                        out_val
                    } else {
                        this.emit_convert(&mut bc.insts, ConvertOp::Trunc, out_val, dst_info.ty)
                    };
                    let final_val = this.canonicalize(&mut bc.insts, narrowed, dst_info);
                    Ok((LoweredValue::Scalar(final_val, dst_info), None))
                },
            );
        }
        if conv.store.is_some() {
            self.emit_inf_store_trap_with_marker(
                cursor, completed, failed, inf_ptr, conv, dst_ty, dst_info,
            );
        } else {
            self.emit_conversion_failure(
                failed,
                ConversionFailureSource::Status(status),
                cursor,
                completed,
            )?;
        }
        let narrowed = if raw_ty == dst_info.ty {
            out_val
        } else {
            self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, out_val, dst_info.ty)
        };
        let final_val = self.canonicalize(&mut cursor.insts, narrowed, dst_info);
        self.write_optional_dest(
            destination,
            LoweredValue::Scalar(final_val, dst_info),
            cursor,
            completed,
        )
    }

    /// Lower `inf -> fixed int` for `RangedInt`, `ModularWord`, `SaturatingWord`, non-native widths,
    /// and trapping fixed integers.
    #[allow(clippy::too_many_arguments)]
    fn lower_inf_to_fixed_int(
        &mut self,
        inf_ptr: ValId,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_ty: TypeId,
        dst_info: ScalarInfo,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let resolved_dst = peel_aliases(self.mir_ctx, dst_ty).unwrap_or(dst_ty);
        if let Type::RangedInt { policy, lo, hi, .. } = *self.types.get(resolved_dst) {
            return match policy {
                IntPolicy::Wrapping => {
                    let out =
                        self.lower_inf_wrap_ranged(&mut cursor.insts, inf_ptr, lo, hi, dst_info);
                    self.write_optional_dest(
                        destination,
                        LoweredValue::Scalar(out, dst_info),
                        cursor,
                        completed,
                    )
                }
                IntPolicy::Saturating => {
                    let out = self.lower_inf_saturate_range(
                        &mut cursor.insts,
                        inf_ptr,
                        lo,
                        hi,
                        false,
                        dst_info,
                    );
                    self.write_optional_dest(
                        destination,
                        LoweredValue::Scalar(out, dst_info),
                        cursor,
                        completed,
                    )
                }
                IntPolicy::Trapping => self.finish_inf_to_int_checked(
                    inf_ptr,
                    lo,
                    hi,
                    false,
                    destination,
                    conv,
                    resolved_dst,
                    dst_info,
                    dst_repr,
                    cursor,
                    completed,
                ),
            };
        }

        match dst_info.policy {
            ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned => {
                let width = i64::from(dst_info.bit_width);
                let modulus = self.emit_inf_pow2(&mut cursor.insts, width);
                let rem_op = self.emit_const(&mut cursor.insts, Constant::I32(4));
                let bin_imp = self.imports.inf_binary();
                let reduced = self.call_rt_import_val(
                    &mut cursor.insts,
                    bin_imp,
                    &[inf_ptr, modulus, rem_op],
                    Ty::Ptr,
                );
                let out = if dst_info.ty == Ty::I128 {
                    let raw = self.emit_inf_to_i128_bits(&mut cursor.insts, reduced);
                    self.canonicalize(&mut cursor.insts, raw, dst_info)
                } else {
                    let to_u64 = self.imports.inf_to_u64();
                    let raw64 =
                        self.call_rt_import_val(&mut cursor.insts, to_u64, &[reduced], Ty::I64);
                    let narrowed = if dst_info.ty == Ty::I64 {
                        raw64
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, raw64, dst_info.ty)
                    };
                    self.canonicalize(&mut cursor.insts, narrowed, dst_info)
                };
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => {
                let is_full_u128 = dst_info.is_unsigned() && dst_info.bit_width == 128;
                let (lo, hi) = dst_info.int_range().unwrap_or((0, i128::MAX));
                let out = self.lower_inf_saturate_range(
                    &mut cursor.insts,
                    inf_ptr,
                    lo,
                    hi,
                    is_full_u128,
                    dst_info,
                );
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            _ => {
                let is_full_u128 = dst_info.is_unsigned() && dst_info.bit_width == 128;
                let (lo, hi) = dst_info
                    .int_range()
                    .unwrap_or((i128::from(i64::MIN), i128::from(i64::MAX)));
                self.finish_inf_to_int_checked(
                    inf_ptr,
                    lo,
                    hi,
                    is_full_u128,
                    destination,
                    conv,
                    resolved_dst,
                    dst_info,
                    dst_repr,
                    cursor,
                    completed,
                )
            }
        }
    }

    fn lower_inf_wrap_ranged(
        &mut self,
        insts: &mut Vec<Inst>,
        inf_ptr: ValId,
        lo: i128,
        hi: i128,
        dst_info: ScalarInfo,
    ) -> ValId {
        if hi < lo {
            return self.emit_i128_as_dst(insts, lo, dst_info);
        }
        let Some(span) = hi.abs_diff(lo).checked_add(1) else {
            // Full `i128` span `2^128`.
            let bits = self.emit_inf_to_i128_bits(insts, inf_ptr);
            return self.canonicalize(insts, bits, dst_info);
        };
        if span == 1 {
            return self.emit_i128_as_dst(insts, lo, dst_info);
        }
        let (lo_lo, lo_hi) = split_i128_pair(lo);
        let lo_lo_v = self.emit_const(insts, Constant::I64(lo_lo));
        let lo_hi_v = self.emit_const(insts, Constant::I64(lo_hi));
        let inf_wide = self.imports.inf_wide();
        let lo_inf = self.call_rt_import_val(insts, inf_wide, &[lo_lo_v, lo_hi_v], Ty::Ptr);
        let span_inf = self.emit_inf_from_u128(insts, span);
        let bin_imp = self.imports.inf_binary();
        let sub_op = self.emit_const(insts, Constant::I32(1));
        let rem_op = self.emit_const(insts, Constant::I32(4));
        let add_op = self.emit_const(insts, Constant::I32(0));
        let shifted = self.call_rt_import_val(insts, bin_imp, &[inf_ptr, lo_inf, sub_op], Ty::Ptr);
        let rem = self.call_rt_import_val(insts, bin_imp, &[shifted, span_inf, rem_op], Ty::Ptr);
        let res_inf = self.call_rt_import_val(insts, bin_imp, &[rem, lo_inf, add_op], Ty::Ptr);
        self.emit_inf_in_range_to_scalar(insts, res_inf, lo, hi, dst_info)
    }

    fn lower_inf_saturate_range(
        &mut self,
        insts: &mut Vec<Inst>,
        inf_ptr: ValId,
        lo: i128,
        hi: i128,
        is_full_u128: bool,
        dst_info: ScalarInfo,
    ) -> ValId {
        let zero32 = self.emit_const(insts, Constant::I32(0));
        let zero8 = self.emit_const(insts, Constant::I8(0));
        // Fast paths when bounds fit directly in `inf_to_u64` or `inf_to_int`.
        if !is_full_u128 && dst_info.ty != Ty::I128 && lo == 0 && hi == i128::from(u64::MAX) {
            let neg_imp = self.imports.inf_negative();
            let neg = self.call_rt_import_val(insts, neg_imp, &[inf_ptr], Ty::I8);
            let is_neg = self.emit_cmp(insts, CmpOp::Ne, neg, zero8);
            let to_u64 = self.imports.inf_to_u64();
            let integer = self.call_rt_import_val(insts, to_u64, &[inf_ptr], Ty::I64);
            let status_imp = self.imports.numeric_parse_status();
            let status = self.call_rt_import_val(insts, status_imp, &[], Ty::I32);
            let oob = self.emit_cmp(insts, CmpOp::Ne, status, zero32);
            let low_v = self.emit_const(insts, Constant::I64(0));
            let high_v = self.emit_const(insts, Constant::I64(-1));
            let bound = self.emit_select(insts, Ty::I64, is_neg, low_v, high_v);
            let chosen = self.emit_select(insts, Ty::I64, oob, bound, integer);
            let out = if dst_info.ty == Ty::I64 {
                chosen
            } else {
                self.emit_convert(insts, ConvertOp::Trunc, chosen, dst_info.ty)
            };
            return self.canonicalize(insts, out, dst_info);
        }
        if !is_full_u128
            && dst_info.ty != Ty::I128
            && lo <= 0
            && hi >= 0
            && let (Ok(lo64), Ok(hi64)) = (i64::try_from(lo), i64::try_from(hi))
        {
            let neg_imp = self.imports.inf_negative();
            let neg = self.call_rt_import_val(insts, neg_imp, &[inf_ptr], Ty::I8);
            let is_neg = self.emit_cmp(insts, CmpOp::Ne, neg, zero8);
            let lo_v = self.emit_const(insts, Constant::I64(lo64));
            let hi_v = self.emit_const(insts, Constant::I64(hi64));
            let to_int = self.imports.inf_to_int();
            let integer = self.call_rt_import_val(insts, to_int, &[inf_ptr, lo_v, hi_v], Ty::I64);
            let status_imp = self.imports.numeric_parse_status();
            let status = self.call_rt_import_val(insts, status_imp, &[], Ty::I32);
            let oob = self.emit_cmp(insts, CmpOp::Ne, status, zero32);
            let bound = self.emit_select(insts, Ty::I64, is_neg, lo_v, hi_v);
            let chosen = self.emit_select(insts, Ty::I64, oob, bound, integer);
            let out = if dst_info.ty == Ty::I64 {
                chosen
            } else {
                self.emit_convert(insts, ConvertOp::Trunc, chosen, dst_info.ty)
            };
            return self.canonicalize(insts, out, dst_info);
        }

        // General `[lo, hi]` clamp (including `u64` high ranges and `i128` / `u128`).
        let (lo_inf, hi_inf, lo_c, hi_c) = if is_full_u128 {
            (
                self.emit_inf_from_u128(insts, 0),
                self.emit_inf_from_u128(insts, u128::MAX),
                self.emit_const(insts, Constant::I128(0)),
                self.emit_const(insts, Constant::I128(-1)),
            )
        } else {
            let (lo_lo, lo_hi) = split_i128_pair(lo);
            let (hi_lo, hi_hi) = split_i128_pair(hi);
            let lo_lo_v = self.emit_const(insts, Constant::I64(lo_lo));
            let lo_hi_v = self.emit_const(insts, Constant::I64(lo_hi));
            let hi_lo_v = self.emit_const(insts, Constant::I64(hi_lo));
            let hi_hi_v = self.emit_const(insts, Constant::I64(hi_hi));
            let inf_wide = self.imports.inf_wide();
            (
                self.call_rt_import_val(insts, inf_wide, &[lo_lo_v, lo_hi_v], Ty::Ptr),
                self.call_rt_import_val(insts, inf_wide, &[hi_lo_v, hi_hi_v], Ty::Ptr),
                self.emit_i128_as_dst(insts, lo, dst_info),
                self.emit_i128_as_dst(insts, hi, dst_info),
            )
        };
        let cmp_imp = self.imports.inf_compare();
        let ord_lo = self.call_rt_import_val(insts, cmp_imp, &[inf_ptr, lo_inf], Ty::I32);
        let ord_hi = self.call_rt_import_val(insts, cmp_imp, &[inf_ptr, hi_inf], Ty::I32);
        let below = self.emit_cmp(insts, CmpOp::SLt, ord_lo, zero32);
        let above = self.emit_cmp(insts, CmpOp::SGt, ord_hi, zero32);
        let clamped_inf = self.emit_select(insts, Ty::Ptr, below, lo_inf, inf_ptr);
        let clamped_inf = self.emit_select(insts, Ty::Ptr, above, hi_inf, clamped_inf);
        let extracted = if is_full_u128 {
            self.emit_inf_to_i128_bits(insts, clamped_inf)
        } else {
            self.emit_inf_in_range_to_scalar(insts, clamped_inf, lo, hi, dst_info)
        };
        let out = self.emit_select(insts, dst_info.ty, below, lo_c, extracted);
        let out = self.emit_select(insts, dst_info.ty, above, hi_c, out);
        self.canonicalize(insts, out, dst_info)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_lower_inf_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        src_val: LoweredValue,
        dst_ty: TypeId,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let resolved_dst = peel_aliases(self.mir_ctx, dst_ty).unwrap_or(dst_ty);

        // Hand off `inf -> BoundedAscii` (e.g. `via hex|bin|oct|dec`) to `extra_converts::xconv_pack_ascii`.
        if matches!(
            (&src_val, dst_repr),
            (
                LoweredValue::Handle {
                    kind: HandleKind::Inf,
                    ..
                },
                ValueRepr::Handle(HandleKind::Ascii),
            )
        ) && matches!(self.types.get(resolved_dst), Type::BoundedAscii { .. })
        {
            return Ok(false);
        }

        let big_endian = self.inf_bytes_big_endian(conv);

        match (src_val, dst_repr) {
            // `inf -> fixed int` (trapping, wrapping, saturating, non-native, ranged)
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Scalar(dst_info),
            ) if !dst_info.ty.is_float() && dst_info.policy != ScalarPolicy::Bool => {
                self.lower_inf_to_fixed_int(
                    ptr,
                    destination,
                    conv,
                    resolved_dst,
                    *dst_info,
                    dst_repr,
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `float -> inf` (honoring rounding mode, recovery, error channels, status 7)
            (LoweredValue::Scalar(v, info), ValueRepr::Handle(HandleKind::Inf))
                if info.ty.is_float() =>
            {
                let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(self.conversion_rounding_mode(conv, 3)),
                );
                let imp = self.imports.inf_from_float();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[v64, mode], Ty::Ptr);
                let status_imp = self.imports.numeric_parse_status();
                let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
                self.finish_inf_producing_fallible(
                    failed,
                    out,
                    ConversionFailureSource::Status(status),
                    destination,
                    conv,
                    dst_repr,
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `text -> inf` (honoring radix, recovery, error channels, status 1)
            (
                LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                },
                ValueRepr::Handle(HandleKind::Inf),
            ) => {
                let radix = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(self.conversion_radix_hint(conv)),
                );
                let imp = self.imports.inf_parse();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[txt, radix], Ty::Ptr);
                let status_imp = self.imports.numeric_parse_status();
                let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
                self.finish_inf_producing_fallible(
                    failed,
                    out,
                    ConversionFailureSource::Status(status),
                    destination,
                    conv,
                    dst_repr,
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `valor -> inf` (honoring recovery and error channels)
            (
                LoweredValue::Handle {
                    ptr: valor,
                    kind: HandleKind::Value,
                },
                ValueRepr::Handle(HandleKind::Inf),
            ) => {
                self.lower_value_ptr_to_inf(valor, destination, conv, dst_repr, cursor, completed)?;
                Ok(true)
            }
            // `nil -> inf` (always fails with `valor -> numerus`)
            (LoweredValue::Nil, ValueRepr::Handle(HandleKind::Inf)) => {
                let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                self.lower_value_ptr_to_inf(null, destination, conv, dst_repr, cursor, completed)?;
                Ok(true)
            }
            // `valor ∪ none -> inf`
            (LoweredValue::Physical { addr, layout, .. }, ValueRepr::Handle(HandleKind::Inf))
                if matches!(
                    &layout.kind,
                    AggregateLayoutKind::Option { payload, .. }
                        if matches!(payload.as_ref(), ValueRepr::Handle(HandleKind::Value))
                ) =>
            {
                let AggregateLayoutKind::Option { payload_offset, .. } = layout.kind else {
                    unreachable!()
                };
                let tag = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag, Ty::I8)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::I8,
                        flags: MemFlags::natural(),
                    },
                });
                let payload_ptr = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(payload_ptr, Ty::Ptr)],
                    op: Op::Load {
                        addr,
                        offset: i32::try_from(payload_offset).unwrap_or(8),
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                let zero8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero8);
                let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let valor_ptr =
                    self.emit_select(&mut cursor.insts, Ty::Ptr, present, payload_ptr, null);
                self.lower_value_ptr_to_inf(
                    valor_ptr,
                    destination,
                    conv,
                    dst_repr,
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `WideLimbs -> inf`
            (LoweredValue::Physical { addr, layout, .. }, ValueRepr::Handle(HandleKind::Inf))
                if wide_spec(&layout).is_some() =>
            {
                let txt_imp = self.imports.wide_limbs_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, txt_imp, &[addr], Ty::Ptr);
                let digits_imp = self.imports.inf_digits();
                let out = self.call_rt_import_val(&mut cursor.insts, digits_imp, &[txt], Ty::Ptr);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Inf,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `inf -> inf`
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Handle(HandleKind::Inf),
            ) => {
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Inf,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `int -> inf`
            (LoweredValue::Scalar(v, info), ValueRepr::Handle(HandleKind::Inf)) => {
                let ptr = self.coerce_to_inf(LoweredValue::Scalar(v, info), &mut cursor.insts)?;
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Inf,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `Bytes / BoundedBytes -> inf` (honoring `via be|le`)
            (
                LoweredValue::Handle {
                    ptr: bytes,
                    kind: HandleKind::Bytes,
                },
                ValueRepr::Handle(HandleKind::Inf),
            ) => {
                let be = self.emit_const(&mut cursor.insts, Constant::I32(big_endian));
                let imp = self.imports.inf_from_bytes();
                let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[bytes, be], Ty::Ptr);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Inf,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `list<b8> / list<u8> -> inf` (honoring `via be|le`)
            (LoweredValue::RuntimeArray { handle, .. }, ValueRepr::Handle(HandleKind::Inf))
                if matches!(
                    peel_aliases(self.mir_ctx, conv.source_ty.semantic_id())
                        .map(|id| self.types.get(id)),
                    Some(
                        Type::Array(elem)
                            | Type::BoundedArray { element: elem, .. }
                            | Type::RangedArray { element: elem, .. }
                    ) if matches!(
                        crate::layout::classify_repr_with_channels(
                            self.mir_ctx,
                            MirType::semantic(*elem),
                            &self.name,
                            self.channel_handles,
                        ),
                        Ok(ref er) if is_byte_scalar(er)
                    )
                ) =>
            {
                let len = self.emit_array_length(&mut cursor.insts, handle);
                let bytes_buf = self.copy_list_to_bytes(handle, len, cursor, completed)?;
                let be = self.emit_const(&mut cursor.insts, Constant::I32(big_endian));
                let imp = self.imports.inf_from_bytes();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[bytes_buf, be], Ty::Ptr);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Inf,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `inf -> Text` (bounded strings require exact-length checks outside this path)
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Handle(HandleKind::Text),
            ) => {
                if matches!(self.types.get(resolved_dst), Type::BoundedString { .. }) {
                    return Ok(false);
                }
                let imp = self.imports.inf_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: txt,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `inf -> Bytes` (honoring `via be|le`; bounded bytes require capacity checks outside this path)
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Handle(HandleKind::Bytes),
            ) => {
                if matches!(self.types.get(resolved_dst), Type::BoundedBytes { .. }) {
                    return Ok(false);
                }
                let be = self.emit_const(&mut cursor.insts, Constant::I32(big_endian));
                let imp = self.imports.inf_to_bytes();
                let bytes = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, be], Ty::Ptr);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: bytes,
                        kind: HandleKind::Bytes,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `inf -> list<b8> / list<u8>` (honoring `via be|le`)
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::RuntimeArray(info),
            ) if is_byte_scalar(&info.elem) => {
                let be = self.emit_const(&mut cursor.insts, Constant::I32(big_endian));
                let imp = self.imports.inf_to_bytes();
                let bytes = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, be], Ty::Ptr);
                let handle =
                    self.copy_bytes_to_byte_list(bytes, info.value_kind, cursor, completed)?;
                self.write_optional_dest(
                    destination,
                    LoweredValue::RuntimeArray {
                        handle,
                        info: info.clone(),
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `inf -> Value`
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Handle(HandleKind::Value),
            ) => {
                let imp = self.imports.inf_box();
                let boxed = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: boxed,
                        kind: HandleKind::Value,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // `inf -> Float`
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Scalar(dst_info),
            ) => {
                let fmt = any_float_format(self.types, dst_ty).unwrap_or(FloatFormat::F64);
                let f64_val = if fmt == FloatFormat::F64 {
                    let imp = self.imports.inf_to_float();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::F64)
                } else {
                    let code = if fmt == FloatFormat::F32 {
                        1
                    } else if fmt == FloatFormat::F16 {
                        2
                    } else if fmt == FloatFormat::BF16 {
                        3
                    } else {
                        0
                    };
                    let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                    let imp = self.imports.inf_float();
                    let raw =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, code_val], Ty::F64);
                    if code == 0 {
                        let pf = self
                            .emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                        let policy = super::float_policy_of_type(self.types, resolved_dst);
                        let rnd = if matches!(policy, Some(radix_types::FloatPolicy::Saturating)) {
                            self.imports.param_float_saturating_round()
                        } else {
                            self.imports.param_float_round()
                        };
                        self.call_rt_import_val(&mut cursor.insts, rnd, &[raw, pf], Ty::F64)
                    } else {
                        raw
                    }
                };
                if (conv.recovery.is_some() || conv.recovery_block.is_some())
                    && let Some(failed) =
                        self.float_policy_or_range_failure(&mut cursor.insts, f64_val, resolved_dst)
                {
                    let dst_repr = ValueRepr::Scalar(*dst_info);
                    self.emit_branch_with_recovery(
                        failed,
                        destination,
                        conv,
                        &dst_repr,
                        cursor,
                        completed,
                        |this, cur, _| {
                            let clamped =
                                this.emit_float_policy_clamp(&mut cur.insts, f64_val, resolved_dst);
                            let out = if dst_info.ty == Ty::F32 {
                                this.emit_convert(
                                    &mut cur.insts,
                                    ConvertOp::FloatDemote,
                                    clamped,
                                    Ty::F32,
                                )
                            } else {
                                clamped
                            };
                            Ok((LoweredValue::Scalar(out, *dst_info), None))
                        },
                    )?;
                    return Ok(true);
                }
                let checked = self.apply_float_policy_or_range(
                    cursor,
                    completed,
                    f64_val,
                    f64_info(),
                    f64_val,
                    f64_info(),
                    resolved_dst,
                    conv,
                )?;
                let out =
                    self.finish_scalar_to_dst(cursor, completed, checked, f64_info(), *dst_info);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(out, *dst_info),
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            _ => Err(refuse("inf-convert", &self.name)),
        }
    }
}
