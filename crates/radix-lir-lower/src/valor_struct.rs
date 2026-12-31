//! Submodule of `extra_converts.rs` covering:
//! - `Int -> BoundedString{1} | BoundedAscii{1}` (`via code` and bare digit `0..=9`).
//! - `Handle(Value)` (`valor`) extraction for `Float` (widening boxed `int`),
//!   `RuntimeArray` (via `SYMBOL_VALOR_GET_ARRAY_OR` with element validation),
//!   `Map`/`Ledger` (with element validation & `int -> float` widening), and
//!   `BoxedStruct`/`Struct` (field-by-field decoding from `VALOR_CLASS_TABULA`
//!   with `json_struct_field_keys`, `struct_defaults`, `Option`, and JSON
//!   missing-field rejection).

use super::{
    LABEL_ASCII, LABEL_LIST, LABEL_MAP, LABEL_TEXT, LABEL_VALUE, seal_br, seal_jmp, xf, xf_msg,
};
use crate::aggregate::LoweredValue;
use crate::collections::{bool_info, i64_info};
use crate::conversion_errors::{LABEL_FLOAT, LABEL_INT};
use crate::deep_copy::unbox_nominal_for_ty;
use crate::layout::{
    AggregateLayoutKind, FieldLayout, HandleKind, ImportTable, PhysicalLayout, ValueRepr,
    classify_repr_with_channels, peel_aliases, repr_abi_value_kind,
};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy};
use radix_abi::{
    INSTANS_PRECISION_MICROS, INSTANS_PRECISION_MILLIS, INSTANS_PRECISION_NANOS,
    INSTANS_PRECISION_SECONDS, SYMBOL_VALOR_GET_STRUCT_MAP_OR, SYMBOL_VALOR_IS_GENUS_OR_MAP,
    SYMBOL_VALOR_STRUCT_FROM_LEDGER, VALOR_CLASS_BIVALENS, VALOR_CLASS_FRACTUS, VALOR_CLASS_GENUS,
    VALOR_CLASS_LISTA, VALOR_CLASS_NIHIL, VALOR_CLASS_NUMERUS, VALOR_CLASS_TABULA, VALUE_KIND_TEXT,
    VALUE_KIND_VALOR,
};
use radix_hir::DefId;
use radix_lir::{Block, CmpOp, Constant, ConvertOp, ImportId, Inst, MemFlags, Op, Ty, ValId};
use radix_mir_core::{MirConversion, MirOperand, MirPlace, MirStructFieldDefaults, MirType};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{InstansPrecision, Primitive, Type, TypeId};

const MAX_VALOR_DECODE_DEPTH: u8 = 8;
const LABEL_STRUCT: &str = "struct";

impl ImportTable {
    /// `__faber_rt_v1_valor_struct_from_ledger(arena, type_name, ledger) -> *mut Present`.
    pub(crate) fn valor_struct_from_ledger(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_STRUCT_FROM_LEDGER,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    /// `__faber_rt_v1_valor_is_genus_or_map(arena, val, expected_name) -> i8`.
    pub(crate) fn valor_is_genus_or_map(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_IS_GENUS_OR_MAP,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    /// `__faber_rt_v1_valor_get_struct_map_or(arena, val, expected_name, fallback) -> *mut RtMap`.
    pub(crate) fn valor_get_struct_map_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_STRUCT_MAP_OR,
            vec![Ty::Ptr, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }
}

fn valor_instans_precision_code(
    mir_ctx: &radix_mir_core::MirValidationContext<'_>,
    raw_ty: TypeId,
) -> Option<i32> {
    let peeled = peel_aliases(mir_ctx, raw_ty)?;
    let code = match mir_ctx.types.as_table().get(peeled) {
        Type::Primitive(Primitive::Instant) => INSTANS_PRECISION_SECONDS,
        Type::SizedInstant(InstansPrecision::Millis) => INSTANS_PRECISION_MILLIS,
        Type::SizedInstant(InstansPrecision::Micros) => INSTANS_PRECISION_MICROS,
        Type::SizedInstant(InstansPrecision::Nanos) => INSTANS_PRECISION_NANOS,
        _ => return None,
    };
    i32::try_from(code).ok()
}

const fn f64_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::F64,
        policy: ScalarPolicy::Float,
        bit_width: 64,
    }
}

impl FnLowerer<'_> {
    fn is_scalar_char_dst(&self, dst_ty: TypeId) -> Option<bool> {
        let (b_str, b_asc) = self.literal_cap(dst_ty);
        if b_str == Some(1) {
            Some(false)
        } else if b_asc == Some(1) {
            Some(true)
        } else {
            None
        }
    }

    fn has_code_hint(&self, conv: &MirConversion) -> bool {
        self.param_word(conv, |w| w == "code").is_some()
    }

    /// Lower `Int -> string[1] | ascii[1]` (`via code` or bare decimal digit `0..=9`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn xconv_int_to_char(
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
        let Some(is_ascii) = self.is_scalar_char_dst(dst_ty) else {
            return Ok(false);
        };
        let ValueRepr::Scalar(si) = *src_r else {
            return Ok(false);
        };
        if si.ty.is_float()
            || si.policy == ScalarPolicy::Bool
            || si.is_raw_bits()
            || si.bit_width > 64
        {
            return Ok(false);
        }
        let expected_kind = if is_ascii {
            HandleKind::Ascii
        } else {
            HandleKind::Text
        };
        if !matches!(dst_r, ValueRepr::Handle(k) if *k == expected_kind) {
            return Ok(false);
        }
        let is_code = self.has_code_hint(conv);
        if !is_code && !conv.params.is_empty() {
            return Ok(false);
        }
        let (raw, _) = self.lower_scalar_operand(arg, cur, comp, Some(si))?;
        let n = self.fit_extend(&mut cur.insts, raw, si, Ty::I64);
        let (cp, failed) = if is_code {
            let neg = if si.is_signed_int() {
                self.cmp_i(&mut cur.insts, CmpOp::SLt, n, 0)
            } else {
                self.emit_const(&mut cur.insts, Constant::I8(0))
            };
            let oob = if is_ascii {
                self.cmp_i(&mut cur.insts, CmpOp::UGt, n, 127)
            } else {
                let gt_max = self.cmp_i(&mut cur.insts, CmpOp::UGt, n, 0x10_FFFF);
                let ge_lo = self.cmp_i(&mut cur.insts, CmpOp::UGe, n, 0xD800);
                let le_hi = self.cmp_i(&mut cur.insts, CmpOp::ULe, n, 0xDFFF);
                let surr = self.and_i8(&mut cur.insts, ge_lo, le_hi);
                self.or_i8(&mut cur.insts, gt_max, surr)
            };
            (n, self.or_i8(&mut cur.insts, neg, oob))
        } else {
            let neg = if si.is_signed_int() {
                self.cmp_i(&mut cur.insts, CmpOp::SLt, n, 0)
            } else {
                self.emit_const(&mut cur.insts, Constant::I8(0))
            };
            let gt9 = self.cmp_i(&mut cur.insts, CmpOp::UGt, n, 9);
            let digit_cp = self.i64_add(&mut cur.insts, n, i64::from(b'0'));
            (digit_cp, self.or_i8(&mut cur.insts, neg, gt9))
        };
        let to = if is_ascii { LABEL_ASCII } else { LABEL_TEXT };
        self.xconv_branch(
            failed,
            dest,
            conv,
            dst_r,
            xf(LABEL_INT, to),
            cur,
            comp,
            |this, c, cp_blocks| {
                let buf = this.encode_utf8_cp_buf(cp, c, cp_blocks);
                let tfb = this.imports.text_from_bytes();
                let tp = this.call_rt_import_val(&mut c.insts, tfb, &[buf], Ty::Ptr);
                if is_ascii {
                    let aft = this.imports.ascii_from_text();
                    let ap = this.call_rt_import_val(&mut c.insts, aft, &[tp], Ty::Ptr);
                    Ok(LoweredValue::Handle {
                        ptr: ap,
                        kind: HandleKind::Ascii,
                    })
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

    /// Exact pre-check ensuring `xconv_valor` never calls `expect_handle_ptr`
    /// unless it actually handles `(dst_ty, dst_r)`.
    pub(super) fn can_handle_valor_dst(
        &self,
        conv: &MirConversion,
        dst_ty: TypeId,
        dst_r: &ValueRepr,
    ) -> bool {
        let (b_str, _) = self.literal_cap(dst_ty);
        let has_eager_rec = conv.recovery.is_some() && conv.recovery_block.is_none();
        match dst_r {
            ValueRepr::Handle(HandleKind::Value) => false,
            ValueRepr::Scalar(di) => {
                if matches!(
                    self.types.get(dst_ty),
                    Type::RangedInt { .. } | Type::RangedFloat { .. } | Type::PolicyFloat(..)
                ) {
                    return false;
                }
                if di.policy == ScalarPolicy::Float && matches!(di.ty, Ty::F32 | Ty::F64) {
                    return true;
                }
                if has_eager_rec {
                    return false;
                }
                if di.policy == ScalarPolicy::Bool {
                    return true;
                }
                di.ty != Ty::I128 && !((di.is_unsigned() || di.is_raw_bits()) && di.bit_width >= 64)
            }
            ValueRepr::Handle(HandleKind::Text) => !has_eager_rec || b_str.is_some(),
            ValueRepr::Handle(HandleKind::Ascii | HandleKind::Bytes) => true,
            ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger) => {
                matches!(self.types.get(dst_ty), Type::Map(..) | Type::Ledger(..))
            }
            ValueRepr::RuntimeArray(_) => matches!(
                peel_aliases(self.mir_ctx, dst_ty).map(|id| self.types.get(id)),
                Some(Type::Array(_) | Type::RangedArray { .. })
            ),
            ValueRepr::Handle(HandleKind::BoxedStruct(def)) => {
                self.mir_ctx.struct_fields.contains_key(def)
                    && self.mir_ctx.struct_field_order.contains_key(def)
            }
            ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Struct { def, .. },
                ..
            }) => {
                self.mir_ctx.struct_fields.contains_key(def)
                    && self.mir_ctx.struct_field_order.contains_key(def)
            }
            _ => false,
        }
    }

    /// Extract a `f32`/`f64` from `valor`, widening boxed `VALOR_CLASS_NUMERUS` via `SIToF`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn xconv_valor_float(
        &mut self,
        vp: ValId,
        di: ScalarInfo,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let (f_val, bad) = self.extract_valor_float(vp, cur, comp);
        self.xconv_branch(
            bad,
            dest,
            conv,
            dst_r,
            xf(LABEL_VALUE, LABEL_FLOAT),
            cur,
            comp,
            |this, c, cp| {
                Ok(LoweredValue::Scalar(
                    this.finish_scalar_to_dst(c, cp, f_val, f64_info(), di),
                    di,
                ))
            },
        )?;
        Ok(true)
    }

    fn extract_valor_float(
        &mut self,
        vp: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> (ValId, ValId) {
        let is_flt = self.valor_matches(&mut cur.insts, vp, VALOR_CLASS_FRACTUS);
        let is_num = self.valor_matches(&mut cur.insts, vp, VALOR_CLASS_NUMERUS);
        let ok = self.or_i8(&mut cur.insts, is_flt, is_num);
        let z8 = self.emit_const(&mut cur.insts, Constant::I8(0));
        let bad_init = self.emit_cmp(&mut cur.insts, CmpOp::Eq, ok, z8);
        let bad_slot = self.slot_addr(&mut cur.insts, 1, 1);
        self.st_u8(&mut cur.insts, bad_slot, 0, bad_init);
        let slot = self.slot_addr(&mut cur.insts, 8, 8);
        let zf = self.emit_const(&mut cur.insts, Constant::F64(0.0));
        self.store_f64(&mut cur.insts, slot, zf);
        let [flt_bb, chk_num, num_bb, done_bb] = self.ab();
        let saved = cur.block_vals.clone();
        seal_br(cur, comp, is_flt, flt_bb, chk_num, flt_bb, saved.clone());
        let gfo = self.imports.value_get_f64_or();
        let fv = self.call_rt_import_val(&mut cur.insts, gfo, &[vp, zf], Ty::F64);
        self.store_f64(&mut cur.insts, slot, fv);
        seal_jmp(cur, comp, done_bb, chk_num, saved.clone());
        seal_br(cur, comp, is_num, num_bb, done_bb, num_bb, saved.clone());
        let gio = self.imports.value_get_i64_or();
        let (z0, z1) = (
            self.emit_const(&mut cur.insts, Constant::I64(0)),
            self.emit_const(&mut cur.insts, Constant::I64(1)),
        );
        let r0 = self.call_rt_import_val(&mut cur.insts, gio, &[vp, z0], Ty::I64);
        let r1 = self.call_rt_import_val(&mut cur.insts, gio, &[vp, z1], Ty::I64);
        let missed = self.emit_cmp(&mut cur.insts, CmpOp::Ne, r0, r1);
        let cur_bad = self.ld_u8(&mut cur.insts, bad_slot, 0);
        let nb = self.or_i8(&mut cur.insts, cur_bad, missed);
        self.st_u8(&mut cur.insts, bad_slot, 0, nb);
        let wf = self.emit_convert(&mut cur.insts, ConvertOp::SIntToFloat, r0, Ty::F64);
        self.store_f64(&mut cur.insts, slot, wf);
        seal_jmp(cur, comp, done_bb, done_bb, saved);
        let out = self.load_f64(&mut cur.insts, slot);
        (out, self.ld_u8(&mut cur.insts, bad_slot, 0))
    }

    fn store_f64(&mut self, insts: &mut Vec<Inst>, addr: ValId, val: ValId) {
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

    fn load_f64(&mut self, insts: &mut Vec<Inst>, addr: ValId) -> ValId {
        let v = self.alloc_val();
        insts.push(Inst {
            results: vec![(v, Ty::F64)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::F64,
                flags: MemFlags::natural(),
            },
        });
        v
    }

    fn valor_matches(&mut self, insts: &mut Vec<Inst>, vp: ValId, class: u32) -> ValId {
        let cls = self.emit_const(insts, Constant::I32(i32::try_from(class).unwrap_or(0)));
        let z32 = self.emit_const(insts, Constant::I32(0));
        let imp = self.imports.value_is();
        self.call_rt_import_val(insts, imp, &[vp, cls, z32], Ty::I8)
    }

    /// Lower `Handle(Value) -> RuntimeArray` via `SYMBOL_VALOR_GET_ARRAY_OR` + element validation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn xconv_valor_array(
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
        let is_json = matches!(self.types.get(src_ty), Type::Primitive(Primitive::Json));
        let ValueRepr::RuntimeArray(info) = dst_r else {
            return Ok(false);
        };
        let Some((elem_ty, min_len, max_len)) =
            peel_aliases(self.mir_ctx, dst_ty).and_then(|id| match self.types.get(id) {
                Type::Array(e) => Some((*e, 0, None)),
                Type::RangedArray { element, min, max } => Some((*element, *min, *max)),
                _ => None,
            })
        else {
            return Ok(false);
        };
        let (handle, bad) = self.extract_valor_array_inner(
            vp,
            info.value_kind,
            elem_ty,
            info.elem.as_ref(),
            (min_len, max_len),
            is_json,
            &conv.struct_defaults,
            0,
            cur,
            comp,
        )?;
        let info = info.clone();
        self.xconv_branch(
            bad,
            dest,
            conv,
            dst_r,
            xf(LABEL_VALUE, LABEL_LIST),
            cur,
            comp,
            |_, _, _| {
                Ok(LoweredValue::RuntimeArray {
                    handle,
                    info: info.clone(),
                })
            },
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_valor_array_inner(
        &mut self,
        vp: ValId,
        elem_kind: u32,
        elem_ty: TypeId,
        elem_repr: &ValueRepr,
        (min_len, max_len): (u64, Option<u64>),
        is_json: bool,
        struct_defaults: &[MirStructFieldDefaults],
        depth: u8,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let not_list = self.valor_mismatch(&mut cur.insts, vp, VALOR_CLASS_LISTA);
        let out_slot = self.slot_addr(&mut cur.insts, 8, 8);
        let empty = self.emit_array_new(&mut cur.insts, elem_kind);
        self.st_ptr(&mut cur.insts, out_slot, empty);
        let fail_slot = self.slot_addr(&mut cur.insts, 1, 1);
        self.st_u8(&mut cur.insts, fail_slot, 0, not_list);

        let [ok_bb, done_bb] = self.ab();
        let saved = cur.block_vals.clone();
        seal_br(cur, comp, not_list, done_bb, ok_bb, ok_bb, saved.clone());

        let fb = self.emit_array_new(&mut cur.insts, VALUE_KIND_VALOR);
        let get_imp = self.imports.value_get_array_or();
        let src_arr = self.call_rt_import_val(&mut cur.insts, get_imp, &[vp, fb], Ty::Ptr);
        let len = self.emit_array_length(&mut cur.insts, src_arr);
        let [head, body, fail_bb] = self.ab();
        if min_len > 0 || max_len.is_some() {
            let mut oob = if min_len > 0 {
                let min_v = i64::try_from(min_len).unwrap_or(i64::MAX);
                self.cmp_i(&mut cur.insts, CmpOp::ULt, len, min_v)
            } else {
                self.emit_const(&mut cur.insts, Constant::I8(0))
            };
            if let Some(max_cap) = max_len {
                let max_v = i64::try_from(max_cap).unwrap_or(i64::MAX);
                let gt = self.cmp_i(&mut cur.insts, CmpOp::UGt, len, max_v);
                oob = self.or_i8(&mut cur.insts, oob, gt);
            }
            let [in_rng] = self.ab();
            seal_br(cur, comp, oob, fail_bb, in_rng, in_rng, saved.clone());
        }
        let idx = self.i64_slot(&mut cur.insts, 0);
        seal_jmp(cur, comp, head, head, saved.clone());
        let i = self.load_i64(&mut cur.insts, idx);
        let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, len);
        seal_br(cur, comp, cont, body, done_bb, body, saved.clone());

        let raw = self.emit_array_get(&mut cur.insts, src_arr, i);
        let ep = self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
        if let Some((ev, ebad)) = self.decode_valor_to_repr(
            ep,
            elem_ty,
            elem_repr,
            is_json,
            struct_defaults,
            depth + 1,
            cur,
            comp,
        )? {
            let [good_bb] = self.ab();
            let cur_bad = self.ld_u8(&mut cur.insts, fail_slot, 0);
            let nb = self.or_i8(&mut cur.insts, cur_bad, ebad);
            self.st_u8(&mut cur.insts, fail_slot, 0, nb);
            seal_br(cur, comp, ebad, fail_bb, good_bb, good_bb, saved.clone());
            let word = self.encode_array_elem_value(ev, elem_repr, cur, comp)?;
            let ch = self.emit_load_ptr(&mut cur.insts, out_slot, 0);
            let nh = self.emit_array_push(&mut cur.insts, ch, word);
            self.st_ptr(&mut cur.insts, out_slot, nh);
            let ni = self.i64_add(&mut cur.insts, i, 1);
            self.store_i64(&mut cur.insts, idx, ni);
            seal_jmp(cur, comp, head, fail_bb, saved.clone());
        } else {
            seal_jmp(cur, comp, fail_bb, fail_bb, saved.clone());
        }
        // Single shared fail_bb always sets fail_slot = 1 (covers oob, ebad, and Ok(None)).
        let one = self.emit_const(&mut cur.insts, Constant::I8(1));
        self.st_u8(&mut cur.insts, fail_slot, 0, one);
        seal_jmp(cur, comp, done_bb, done_bb, saved);
        Ok((
            self.emit_load_ptr(&mut cur.insts, out_slot, 0),
            self.ld_u8(&mut cur.insts, fail_slot, 0),
        ))
    }

    /// Lower `Handle(Value) -> Map / Ledger` with element validation and `int -> float` widening.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn xconv_valor_map(
        &mut self,
        vp: ValId,
        kind: HandleKind,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        src_ty: TypeId,
        dst_ty: TypeId,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let is_json = matches!(self.types.get(src_ty), Type::Primitive(Primitive::Json));
        let (key_ty, val_ty, is_ledger) = match self.types.get(dst_ty) {
            Type::Map(k, v) => (*k, *v, false),
            Type::Ledger(k, v) => (*k, *v, true),
            _ => return Ok(false),
        };
        let k_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(key_ty),
            &self.name,
            self.channel_handles,
        )?;
        let v_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(val_ty),
            &self.name,
            self.channel_handles,
        )?;
        let (kk, vk) = (
            i32::try_from(repr_abi_value_kind(&k_repr)).unwrap_or(0),
            i32::try_from(repr_abi_value_kind(&v_repr)).unwrap_or(0),
        );
        // Fast path for `map<K, value>`: just normalize `TAG_OPT` entries.
        if matches!(v_repr, ValueRepr::Handle(HandleKind::Value)) {
            let bad = self.valor_map_mismatch(&mut cur.insts, vp);
            let reusable_rec = conv
                .recovery
                .as_ref()
                .filter(|_| conv.recovery_block.is_none())
                .filter(|op| {
                    matches!(
                        op,
                        MirOperand::Place(_) | MirOperand::Temp(_) | MirOperand::Value(_)
                    )
                })
                .filter(|op| {
                    self.operand_type_id(op).is_some_and(|op_ty| {
                        peel_aliases(self.mir_ctx, op_ty) == peel_aliases(self.mir_ctx, dst_ty)
                    })
                });
            self.xconv_branch(
                bad,
                dest,
                conv,
                dst_r,
                xf(LABEL_VALUE, LABEL_MAP),
                cur,
                comp,
                |this, c, comp| {
                    // Reuse an already-materialized recovery handle of matching map type via
                    // `valor_get_map_or`; otherwise call `valor_get_map(vp, kk, vk)` so
                    // `TAG_OPT` normalization runs with zero throwaway `map_new` allocation.
                    let mp = if let Some(rec_op) = reusable_rec
                        && let LoweredValue::Handle {
                            ptr: fb_ptr,
                            kind: fb_kind,
                        } = this.lower_typed_operand(rec_op, c, comp, Some(dst_r))?
                        && fb_kind == kind
                    {
                        let get_imp = this.imports.value_get_map_or();
                        this.call_rt_import_val(&mut c.insts, get_imp, &[vp, fb_ptr], Ty::Ptr)
                    } else {
                        let kk_v = this.emit_const(&mut c.insts, Constant::I32(kk));
                        let vk_v = this.emit_const(&mut c.insts, Constant::I32(vk));
                        let get_imp = this.imports.value_get_map();
                        this.call_rt_import_val(&mut c.insts, get_imp, &[vp, kk_v, vk_v], Ty::Ptr)
                    };
                    Ok(LoweredValue::Handle { ptr: mp, kind })
                },
            )?;
            return Ok(true);
        }
        let (mp, bad) = self.extract_valor_map_inner(
            vp,
            kk,
            vk,
            is_ledger,
            val_ty,
            &v_repr,
            is_json,
            &conv.struct_defaults,
            0,
            cur,
            comp,
        )?;
        self.xconv_branch(
            bad,
            dest,
            conv,
            dst_r,
            xf(LABEL_VALUE, LABEL_MAP),
            cur,
            comp,
            |_, _, _| Ok(LoweredValue::Handle { ptr: mp, kind }),
        )?;
        Ok(true)
    }

    /// Return `1` when `vp` is neither a boxed map/ledger (`VALOR_CLASS_TABULA`)
    /// nor a nominal struct (`VALOR_CLASS_GENUS`), preserving `VALOR_CLASS_TABULA`
    /// semantics for `valor ⊨ map` and `valor ⊨ <Genus>` checks.
    fn valor_map_mismatch(&mut self, insts: &mut Vec<Inst>, vp: ValId) -> ValId {
        let z32 = self.emit_const(insts, Constant::I32(0));
        let imp = self.imports.value_is();
        let tab_cls = self.emit_const(
            insts,
            Constant::I32(i32::try_from(VALOR_CLASS_TABULA).unwrap_or(0)),
        );
        let is_tab = self.call_rt_import_val(insts, imp, &[vp, tab_cls, z32], Ty::I8);
        let gen_cls = self.emit_const(
            insts,
            Constant::I32(i32::try_from(VALOR_CLASS_GENUS).unwrap_or(0)),
        );
        let is_gen = self.call_rt_import_val(insts, imp, &[vp, gen_cls, z32], Ty::I8);
        let ok = self.or_i8(insts, is_tab, is_gen);
        let z8 = self.emit_const(insts, Constant::I8(0));
        self.emit_cmp(insts, CmpOp::Eq, ok, z8)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_valor_map_inner(
        &mut self,
        vp: ValId,
        kk: i32,
        vk: i32,
        is_ledger: bool,
        val_ty: TypeId,
        v_repr: &ValueRepr,
        is_json: bool,
        struct_defaults: &[MirStructFieldDefaults],
        depth: u8,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let not_map = self.valor_map_mismatch(&mut cur.insts, vp);
        let out_slot = self.slot_addr(&mut cur.insts, 8, 8);
        let null_out = self.emit_const(&mut cur.insts, Constant::NullPtr);
        self.st_ptr(&mut cur.insts, out_slot, null_out);
        let fail_slot = self.slot_addr(&mut cur.insts, 1, 1);
        self.st_u8(&mut cur.insts, fail_slot, 0, not_map);

        let [ok_bb, done_bb] = self.ab();
        let saved = cur.block_vals.clone();
        seal_br(cur, comp, not_map, done_bb, ok_bb, ok_bb, saved.clone());

        let new_imp = if is_ledger {
            self.imports.ledger_new()
        } else {
            self.imports.map_new()
        };
        let kk_v = self.emit_const(&mut cur.insts, Constant::I32(kk));
        let vk_v = self.emit_const(&mut cur.insts, Constant::I32(vk));
        let out_mp = self.call_rt_import_val(&mut cur.insts, new_imp, &[kk_v, vk_v], Ty::Ptr);
        self.st_ptr(&mut cur.insts, out_slot, out_mp);

        let valor_vk = i32::try_from(VALUE_KIND_VALOR).unwrap_or(0);
        let vkv = self.emit_const(&mut cur.insts, Constant::I32(valor_vk));
        let get_imp = self.imports.value_get_map();
        let src_mp = self.call_rt_import_val(&mut cur.insts, get_imp, &[vp, kk_v, vkv], Ty::Ptr);
        let keys_imp = self.imports.map_keys();
        let vals_imp = self.imports.map_values();
        let keys = self.call_rt_import_val(&mut cur.insts, keys_imp, &[src_mp], Ty::Ptr);
        let vals = self.call_rt_import_val(&mut cur.insts, vals_imp, &[src_mp], Ty::Ptr);
        let len = self.emit_array_length(&mut cur.insts, vals);
        let idx = self.i64_slot(&mut cur.insts, 0);
        let [head, body, fail_bb] = self.ab();
        seal_jmp(cur, comp, head, head, saved.clone());
        let i = self.load_i64(&mut cur.insts, idx);
        let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, len);
        seal_br(cur, comp, cont, body, done_bb, body, saved.clone());

        let kw = self.emit_array_get(&mut cur.insts, keys, i);
        let rw = self.emit_array_get(&mut cur.insts, vals, i);
        let ep = self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, rw, Ty::Ptr);
        if let Some((ev, ebad)) = self.decode_valor_to_repr(
            ep,
            val_ty,
            v_repr,
            is_json,
            struct_defaults,
            depth + 1,
            cur,
            comp,
        )? {
            let [good_bb] = self.ab();
            let cur_bad = self.ld_u8(&mut cur.insts, fail_slot, 0);
            let nb = self.or_i8(&mut cur.insts, cur_bad, ebad);
            self.st_u8(&mut cur.insts, fail_slot, 0, nb);
            seal_br(cur, comp, ebad, fail_bb, good_bb, good_bb, saved.clone());
            let vw = self.encode_array_elem_value(ev, v_repr, cur, comp)?;
            let put_imp = self.imports.map_put();
            let cm = self.emit_load_ptr(&mut cur.insts, out_slot, 0);
            let nm = self.call_rt_import_val(&mut cur.insts, put_imp, &[cm, kw, vw], Ty::Ptr);
            self.st_ptr(&mut cur.insts, out_slot, nm);
            let ni = self.i64_add(&mut cur.insts, i, 1);
            self.store_i64(&mut cur.insts, idx, ni);
            seal_jmp(cur, comp, head, fail_bb, saved.clone());
        } else {
            seal_jmp(cur, comp, fail_bb, fail_bb, saved.clone());
        }
        // Single shared fail_bb always sets fail_slot = 1.
        let one = self.emit_const(&mut cur.insts, Constant::I8(1));
        self.st_u8(&mut cur.insts, fail_slot, 0, one);
        seal_jmp(cur, comp, done_bb, done_bb, saved);
        Ok((
            self.emit_load_ptr(&mut cur.insts, out_slot, 0),
            self.ld_u8(&mut cur.insts, fail_slot, 0),
        ))
    }

    /// Lower `Handle(Value) -> BoxedStruct(def) | Struct { def, fields }`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn xconv_valor_struct(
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
        let is_json = matches!(self.types.get(src_ty), Type::Primitive(Primitive::Json));
        let (boxed, def, layout) = match dst_r {
            ValueRepr::Handle(HandleKind::BoxedStruct(def)) => (
                true,
                *def,
                unbox_nominal_for_ty(
                    self.mir_ctx,
                    HandleKind::BoxedStruct(*def),
                    Some(dst_ty),
                    &self.name,
                    self.channel_handles,
                )?,
            ),
            ValueRepr::Physical(
                l @ PhysicalLayout {
                    kind: AggregateLayoutKind::Struct { def, .. },
                    ..
                },
            ) => (false, *def, l.clone()),
            _ => return Ok(false),
        };
        let (ptr, bad) = self.extract_valor_struct_inner(
            vp,
            def,
            &layout,
            boxed,
            is_json,
            &conv.struct_defaults,
            0,
            cur,
            comp,
        )?;
        self.xconv_branch(
            bad,
            dest,
            conv,
            dst_r,
            xf_msg(
                LABEL_VALUE,
                LABEL_STRUCT,
                trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
            ),
            cur,
            comp,
            |_, _, _| {
                if boxed {
                    Ok(LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::BoxedStruct(def),
                    })
                } else {
                    Ok(LoweredValue::Physical {
                        addr: ptr,
                        layout,
                        base_place: crate::aggregate::PhysicalOrigin::Unknown,
                    })
                }
            },
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_valor_struct_inner(
        &mut self,
        vp: ValId,
        def: DefId,
        layout: &PhysicalLayout,
        boxed: bool,
        is_json: bool,
        struct_defaults: &[MirStructFieldDefaults],
        depth: u8,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let AggregateLayoutKind::Struct { fields, .. } = &layout.kind else {
            return Ok((
                self.emit_const(&mut cur.insts, Constant::NullPtr),
                self.emit_const(&mut cur.insts, Constant::I8(1)),
            ));
        };
        let field_map = self.mir_ctx.struct_fields.get(&def).cloned();
        let Some(field_map) = field_map else {
            return Ok((
                self.emit_const(&mut cur.insts, Constant::NullPtr),
                self.emit_const(&mut cur.insts, Constant::I8(1)),
            ));
        };
        let size = layout.size.max(1);
        let align = layout.align.max(1);
        let out_ptr = if boxed {
            self.emit_arena_alloc(&mut cur.insts, size, align)
        } else {
            self.slot_addr(&mut cur.insts, size, align)
        };
        self.emit_mem_zero(&mut cur.insts, out_ptr, size);
        let struct_name_id = self
            .mir_ctx
            .display_names
            .get(&def)
            .cloned()
            .map(|name| self.data.intern_text(&name));
        let not_genus_or_map = if let Some(name_id) = struct_name_id {
            let name_ptr = self.emit_data_addr(&mut cur.insts, name_id);
            let is_imp = self.imports.valor_is_genus_or_map();
            let ok = self.call_rt_import_val(&mut cur.insts, is_imp, &[vp, name_ptr], Ty::I8);
            let z8 = self.emit_const(&mut cur.insts, Constant::I8(0));
            self.emit_cmp(&mut cur.insts, CmpOp::Eq, ok, z8)
        } else {
            self.valor_mismatch(&mut cur.insts, vp, VALOR_CLASS_TABULA)
        };
        let fail_slot = self.slot_addr(&mut cur.insts, 1, 1);
        self.st_u8(&mut cur.insts, fail_slot, 0, not_genus_or_map);

        let [ok_bb, done_bb] = self.ab();
        let saved = cur.block_vals.clone();
        seal_br(
            cur,
            comp,
            not_genus_or_map,
            done_bb,
            ok_bb,
            ok_bb,
            saved.clone(),
        );

        let tkk = self.emit_const(
            &mut cur.insts,
            Constant::I32(i32::try_from(VALUE_KIND_TEXT).unwrap_or(0)),
        );
        let vkv = self.emit_const(
            &mut cur.insts,
            Constant::I32(i32::try_from(VALUE_KIND_VALOR).unwrap_or(0)),
        );
        let new_imp = self.imports.map_new();
        let fb = self.call_rt_import_val(&mut cur.insts, new_imp, &[tkk, vkv], Ty::Ptr);
        let src_mp = if let Some(name_id) = struct_name_id {
            let name_ptr = self.emit_data_addr(&mut cur.insts, name_id);
            let get_imp = self.imports.valor_get_struct_map_or();
            self.call_rt_import_val(&mut cur.insts, get_imp, &[vp, name_ptr, fb], Ty::Ptr)
        } else {
            let get_imp = self.imports.value_get_map_or();
            self.call_rt_import_val(&mut cur.insts, get_imp, &[vp, fb], Ty::Ptr)
        };
        let json_keys = self.mir_ctx.json_struct_field_keys.get(&def).cloned();
        let fields_owned: Vec<FieldLayout> = fields.clone();

        for field in &fields_owned {
            let Some(&field_mty) = field_map.get(&field.name) else {
                continue;
            };
            let field_ty = field_mty.semantic_id();
            let wire_key = json_keys
                .as_ref()
                .and_then(|jk| jk.get(&field.name))
                .cloned()
                .or_else(|| self.interner.map(|i| i.resolve(field.name).to_owned()))
                .unwrap_or_default();
            let key_id = self.data.intern_text(&wire_key);
            let key_ptr = self.emit_data_addr(&mut cur.insts, key_id);
            let key_w = self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, key_ptr, Ty::I64);
            let has_imp = self.imports.map_contains();
            let present =
                self.call_rt_import_val(&mut cur.insts, has_imp, &[src_mp, key_w], Ty::I8);
            let [p_bb, a_bb, next_bb] = self.ab();
            let fsaved = cur.block_vals.clone();
            seal_br(cur, comp, present, p_bb, a_bb, p_bb, fsaved.clone());

            // Present branch
            let mget = self.imports.map_get();
            let raw = self.call_rt_import_val(&mut cur.insts, mget, &[src_mp, key_w], Ty::I64);
            let fvp = self.emit_convert(&mut cur.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
            if let Some((fv, fbad)) = self.decode_valor_to_repr(
                fvp,
                field_ty,
                &field.repr,
                is_json,
                struct_defaults,
                depth + 1,
                cur,
                comp,
            )? {
                let cur_bad = self.ld_u8(&mut cur.insts, fail_slot, 0);
                let nb = self.or_i8(&mut cur.insts, cur_bad, fbad);
                self.st_u8(&mut cur.insts, fail_slot, 0, nb);
                let [st_ok] = self.ab();
                seal_br(cur, comp, fbad, next_bb, st_ok, st_ok, fsaved.clone());
                self.store_into_offset(out_ptr, field.offset, &field.repr, fv, cur, comp)?;
                seal_jmp(cur, comp, next_bb, a_bb, fsaved.clone());
            } else {
                let one = self.emit_const(&mut cur.insts, Constant::I8(1));
                self.st_u8(&mut cur.insts, fail_slot, 0, one);
                seal_jmp(cur, comp, next_bb, a_bb, fsaved.clone());
            }

            // Absent branch
            let default_op = struct_defaults
                .iter()
                .find(|d| d.def_id == def)
                .and_then(|d| d.fields.iter().find(|item| item.name == field.name))
                .map(|item| item.value.clone());
            if let Some(ref dop) = default_op {
                let dv = self.lower_typed_operand(dop, cur, comp, Some(&field.repr))?;
                self.store_into_offset(out_ptr, field.offset, &field.repr, dv, cur, comp)?;
            } else if matches!(
                &field.repr,
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::Option { .. },
                    ..
                })
            ) {
                // Zero-initialized slot already has tag 0 (None).
            } else if is_json {
                let one = self.emit_const(&mut cur.insts, Constant::I8(1));
                self.st_u8(&mut cur.insts, fail_slot, 0, one);
            } else if !self.init_valor_natural_default(
                out_ptr,
                field.offset,
                field_ty,
                &field.repr,
                cur,
                comp,
            )? {
                let one = self.emit_const(&mut cur.insts, Constant::I8(1));
                self.st_u8(&mut cur.insts, fail_slot, 0, one);
            }
            seal_jmp(cur, comp, next_bb, next_bb, fsaved);
        }
        seal_jmp(cur, comp, done_bb, done_bb, saved);
        Ok((out_ptr, self.ld_u8(&mut cur.insts, fail_slot, 0)))
    }

    fn init_valor_natural_default(
        &mut self,
        base: ValId,
        offset: u32,
        field_ty: TypeId,
        repr: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let peeled = peel_aliases(self.mir_ctx, field_ty).unwrap_or(field_ty);
        let (b_str, b_asc) = self.literal_cap(peeled);
        let val = match repr {
            ValueRepr::Scalar(_) => return Ok(true), // Already zero-initialized.
            ValueRepr::Handle(HandleKind::Text) if b_str.is_none() => {
                let id = self.data.intern_text("");
                LoweredValue::Handle {
                    ptr: self.emit_data_addr(&mut cur.insts, id),
                    kind: HandleKind::Text,
                }
            }
            ValueRepr::Handle(HandleKind::Ascii) if b_asc.is_none() => {
                let id = self.data.intern_ascii("");
                LoweredValue::Handle {
                    ptr: self.emit_data_addr(&mut cur.insts, id),
                    kind: HandleKind::Ascii,
                }
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let id = self.data.intern_bytes(&[]);
                LoweredValue::Handle {
                    ptr: self.emit_data_addr(&mut cur.insts, id),
                    kind: HandleKind::Bytes,
                }
            }
            ValueRepr::RuntimeArray(info)
                if !matches!(
                    self.types.get(peeled),
                    Type::RangedArray { min, .. } if *min > 0
                ) =>
            {
                LoweredValue::RuntimeArray {
                    handle: self.emit_array_new(&mut cur.insts, info.value_kind),
                    info: info.clone(),
                }
            }
            ValueRepr::Handle(kind @ (HandleKind::Map | HandleKind::Ledger)) => {
                let (kk, vk) = match self.types.get(peeled) {
                    Type::Map(k, v) | Type::Ledger(k, v) => {
                        let kr = classify_repr_with_channels(
                            self.mir_ctx,
                            MirType::semantic(*k),
                            &self.name,
                            self.channel_handles,
                        )?;
                        let vr = classify_repr_with_channels(
                            self.mir_ctx,
                            MirType::semantic(*v),
                            &self.name,
                            self.channel_handles,
                        )?;
                        (
                            i32::try_from(repr_abi_value_kind(&kr)).unwrap_or(0),
                            i32::try_from(repr_abi_value_kind(&vr)).unwrap_or(0),
                        )
                    }
                    _ => (0, 0),
                };
                let kk_v = self.emit_const(&mut cur.insts, Constant::I32(kk));
                let vk_v = self.emit_const(&mut cur.insts, Constant::I32(vk));
                let imp = if *kind == HandleKind::Ledger {
                    self.imports.ledger_new()
                } else {
                    self.imports.map_new()
                };
                LoweredValue::Handle {
                    ptr: self.call_rt_import_val(&mut cur.insts, imp, &[kk_v, vk_v], Ty::Ptr),
                    kind: *kind,
                }
            }
            ValueRepr::Handle(HandleKind::Set) => {
                let Type::Set(elem_ty) = self.types.get(peeled) else {
                    return Ok(false);
                };
                let er = classify_repr_with_channels(
                    self.mir_ctx,
                    MirType::semantic(*elem_ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let ek = self.emit_const(
                    &mut cur.insts,
                    Constant::I32(i32::try_from(repr_abi_value_kind(&er)).unwrap_or(0)),
                );
                let imp = self.imports.set_new();
                LoweredValue::Handle {
                    ptr: self.call_rt_import_val(&mut cur.insts, imp, &[ek], Ty::Ptr),
                    kind: HandleKind::Set,
                }
            }
            // Nested structs, bounded text/ascii, instants, ranged arrays (min > 0), etc. have no natural default.
            _ => return Ok(false),
        };
        self.store_into_offset(base, offset, repr, val, cur, comp)?;
        Ok(true)
    }

    fn check_nested_handle_bound(
        &mut self,
        ptr: ValId,
        null_bad: ValId,
        kind: HandleKind,
        ty: TypeId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> ValId {
        let peeled = peel_aliases(self.mir_ctx, ty).unwrap_or(ty);
        let (cap, cmp_op) = match kind {
            HandleKind::Text => (self.literal_cap(peeled).0, CmpOp::Ne),
            HandleKind::Ascii => (self.literal_cap(peeled).1, CmpOp::Ne),
            HandleKind::Bytes => (self.bounded_bytes_cap(peeled), CmpOp::UGt),
            _ => (None, CmpOp::Ne),
        };
        let Some(cap) = cap else {
            return null_bad;
        };
        let fail_slot = self.slot_addr(&mut cur.insts, 1, 1);
        self.st_u8(&mut cur.insts, fail_slot, 0, null_bad);
        let [chk_bb, done_bb] = self.ab();
        let saved = cur.block_vals.clone();
        seal_br(cur, comp, null_bad, done_bb, chk_bb, chk_bb, saved.clone());
        let len = match kind {
            HandleKind::Ascii => {
                let to_t = self.imports.text_from_ascii();
                let tp = self.call_rt_import_val(&mut cur.insts, to_t, &[ptr], Ty::Ptr);
                let li = self.imports.text_byte_len();
                self.call_rt_import_val(&mut cur.insts, li, &[tp], Ty::I64)
            }
            HandleKind::Bytes => self.load_i64(&mut cur.insts, ptr),
            _ => {
                let li = self.imports.text_length();
                self.call_rt_import_val(&mut cur.insts, li, &[ptr], Ty::I64)
            }
        };
        let oob = self.cmp_i(&mut cur.insts, cmp_op, len, cap);
        self.st_u8(&mut cur.insts, fail_slot, 0, oob);
        seal_jmp(cur, comp, done_bb, done_bb, saved);
        self.ld_u8(&mut cur.insts, fail_slot, 0)
    }

    /// Recursively decode a non-null `*const Present` into `(LoweredValue, failed_i8)`.
    /// Returns `Ok(None)` when `repr` is unsupported or `depth` exceeds the guard.
    #[allow(clippy::too_many_arguments)]
    fn decode_valor_to_repr(
        &mut self,
        vp: ValId,
        ty: TypeId,
        repr: &ValueRepr,
        is_json: bool,
        struct_defaults: &[MirStructFieldDefaults],
        depth: u8,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<Option<(LoweredValue, ValId)>, LowerError> {
        if depth > MAX_VALOR_DECODE_DEPTH {
            return Ok(None);
        }
        let peeled_ty = peel_aliases(self.mir_ctx, ty).unwrap_or(ty);
        if matches!(repr, ValueRepr::Scalar(_))
            && matches!(
                self.types.get(peeled_ty),
                Type::RangedInt { .. } | Type::RangedFloat { .. } | Type::PolicyFloat(..)
            )
        {
            return Ok(None);
        }
        let z8 = self.emit_const(&mut cur.insts, Constant::I8(0));
        match repr {
            ValueRepr::Handle(HandleKind::Value) => Ok(Some((
                LoweredValue::Handle {
                    ptr: vp,
                    kind: HandleKind::Value,
                },
                z8,
            ))),
            ValueRepr::Scalar(di) if di.policy == ScalarPolicy::Bool => {
                let bad = self.valor_mismatch(&mut cur.insts, vp, VALOR_CLASS_BIVALENS);
                let imp = self.imports.value_get_i1_or();
                let v = self.call_rt_import_val(&mut cur.insts, imp, &[vp, z8], Ty::I8);
                Ok(Some((LoweredValue::Scalar(v, bool_info()), bad)))
            }
            ValueRepr::Scalar(di)
                if di.policy == ScalarPolicy::Float && matches!(di.ty, Ty::F32 | Ty::F64) =>
            {
                let (fv, bad) = self.extract_valor_float(vp, cur, comp);
                let out = self.narrow_after_guard(bad, fv, f64_info(), *di, cur, comp);
                Ok(Some((LoweredValue::Scalar(out, *di), bad)))
            }
            ValueRepr::Scalar(di)
                if di.ty != Ty::I128
                    && !((di.is_unsigned() || di.is_raw_bits()) && di.bit_width >= 64) =>
            {
                let (r0, bad) = self.extract_valor_int(vp, *di, cur, comp);
                let out = self.narrow_after_guard(bad, r0, i64_info(), *di, cur, comp);
                Ok(Some((LoweredValue::Scalar(out, *di), bad)))
            }
            ValueRepr::Handle(HandleKind::Text) => {
                let imp = self.imports.value_get_text_or();
                let np = self.emit_const(&mut cur.insts, Constant::NullPtr);
                let tp = self.call_rt_import_val(&mut cur.insts, imp, &[vp, np], Ty::Ptr);
                let null_bad = self.emit_cmp(&mut cur.insts, CmpOp::Eq, tp, np);
                let bad = self.check_nested_handle_bound(
                    tp,
                    null_bad,
                    HandleKind::Text,
                    peeled_ty,
                    cur,
                    comp,
                );
                Ok(Some((
                    LoweredValue::Handle {
                        ptr: tp,
                        kind: HandleKind::Text,
                    },
                    bad,
                )))
            }
            ValueRepr::Handle(HandleKind::Ascii) => {
                let imp = self.imports.value_get_ascii_or();
                let np = self.emit_const(&mut cur.insts, Constant::NullPtr);
                let ap = self.call_rt_import_val(&mut cur.insts, imp, &[vp, np], Ty::Ptr);
                let null_bad = self.emit_cmp(&mut cur.insts, CmpOp::Eq, ap, np);
                let bad = self.check_nested_handle_bound(
                    ap,
                    null_bad,
                    HandleKind::Ascii,
                    peeled_ty,
                    cur,
                    comp,
                );
                Ok(Some((
                    LoweredValue::Handle {
                        ptr: ap,
                        kind: HandleKind::Ascii,
                    },
                    bad,
                )))
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let imp = self.imports.value_get_octeti_or();
                let np = self.emit_const(&mut cur.insts, Constant::NullPtr);
                let bp = self.call_rt_import_val(&mut cur.insts, imp, &[vp, np], Ty::Ptr);
                let null_bad = self.emit_cmp(&mut cur.insts, CmpOp::Eq, bp, np);
                let bad = self.check_nested_handle_bound(
                    bp,
                    null_bad,
                    HandleKind::Bytes,
                    peeled_ty,
                    cur,
                    comp,
                );
                Ok(Some((
                    LoweredValue::Handle {
                        ptr: bp,
                        kind: HandleKind::Bytes,
                    },
                    bad,
                )))
            }
            ValueRepr::Handle(HandleKind::Instant) => {
                let Some(prec) = valor_instans_precision_code(self.mir_ctx, peeled_ty) else {
                    return Ok(None);
                };
                let prec_v = self.emit_const(&mut cur.insts, Constant::I32(prec));
                let imp = self.imports.instans_from_valor();
                let ins_ptr = self.call_rt_import_val(&mut cur.insts, imp, &[vp, prec_v], Ty::Ptr);
                let np = self.emit_const(&mut cur.insts, Constant::NullPtr);
                let bad = self.emit_cmp(&mut cur.insts, CmpOp::Eq, ins_ptr, np);
                Ok(Some((
                    LoweredValue::Handle {
                        ptr: ins_ptr,
                        kind: HandleKind::Instant,
                    },
                    bad,
                )))
            }
            ValueRepr::Handle(HandleKind::Set) => {
                let Type::Set(elem_ty) = self.types.get(peeled_ty) else {
                    return Ok(None);
                };
                let elem_ty = *elem_ty;
                let elem_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    MirType::semantic(elem_ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let elem_kind = repr_abi_value_kind(&elem_repr);
                let (arr_h, arr_bad) = self.extract_valor_array_inner(
                    vp,
                    elem_kind,
                    elem_ty,
                    &elem_repr,
                    (0, None),
                    is_json,
                    struct_defaults,
                    depth,
                    cur,
                    comp,
                )?;
                let ek = self.emit_const(
                    &mut cur.insts,
                    Constant::I32(i32::try_from(elem_kind).unwrap_or(0)),
                );
                let new_imp = self.imports.set_new();
                let set_h = self.call_rt_import_val(&mut cur.insts, new_imp, &[ek], Ty::Ptr);
                let set_slot = self.slot_addr(&mut cur.insts, 8, 8);
                self.st_ptr(&mut cur.insts, set_slot, set_h);
                let [ok_bb, done_bb, head, body] = self.ab();
                let saved = cur.block_vals.clone();
                seal_br(cur, comp, arr_bad, done_bb, ok_bb, ok_bb, saved.clone());
                let len = self.emit_array_length(&mut cur.insts, arr_h);
                let idx = self.i64_slot(&mut cur.insts, 0);
                seal_jmp(cur, comp, head, head, saved.clone());
                let i = self.load_i64(&mut cur.insts, idx);
                let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, len);
                seal_br(cur, comp, cont, body, done_bb, body, saved.clone());
                let ew = self.emit_array_get(&mut cur.insts, arr_h, i);
                let add_imp = self.imports.set_add();
                let cs = self.emit_load_ptr(&mut cur.insts, set_slot, 0);
                let ns = self.call_rt_import_val(&mut cur.insts, add_imp, &[cs, ew], Ty::Ptr);
                self.st_ptr(&mut cur.insts, set_slot, ns);
                let ni = self.i64_add(&mut cur.insts, i, 1);
                self.store_i64(&mut cur.insts, idx, ni);
                seal_jmp(cur, comp, head, done_bb, saved);
                Ok(Some((
                    LoweredValue::Handle {
                        ptr: self.emit_load_ptr(&mut cur.insts, set_slot, 0),
                        kind: HandleKind::Set,
                    },
                    arr_bad,
                )))
            }
            ValueRepr::RuntimeArray(info) => {
                let Some((elem_ty, min_len, max_len)) = (match self.types.get(peeled_ty) {
                    Type::Array(e) => Some((*e, 0, None)),
                    Type::RangedArray { element, min, max } => Some((*element, *min, *max)),
                    _ => None,
                }) else {
                    return Ok(None);
                };
                let (h, bad) = self.extract_valor_array_inner(
                    vp,
                    info.value_kind,
                    elem_ty,
                    info.elem.as_ref(),
                    (min_len, max_len),
                    is_json,
                    struct_defaults,
                    depth,
                    cur,
                    comp,
                )?;
                Ok(Some((
                    LoweredValue::RuntimeArray {
                        handle: h,
                        info: info.clone(),
                    },
                    bad,
                )))
            }
            ValueRepr::Handle(kind @ (HandleKind::Map | HandleKind::Ledger)) => {
                let (key_ty, val_ty, is_ledger) = match self.types.get(peeled_ty) {
                    Type::Map(k, v) => (*k, *v, false),
                    Type::Ledger(k, v) => (*k, *v, true),
                    _ => return Ok(None),
                };
                let k_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    MirType::semantic(key_ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let v_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    MirType::semantic(val_ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let (kk, vk) = (
                    i32::try_from(repr_abi_value_kind(&k_repr)).unwrap_or(0),
                    i32::try_from(repr_abi_value_kind(&v_repr)).unwrap_or(0),
                );
                let (mp, bad) = self.extract_valor_map_inner(
                    vp,
                    kk,
                    vk,
                    is_ledger,
                    val_ty,
                    &v_repr,
                    is_json,
                    struct_defaults,
                    depth,
                    cur,
                    comp,
                )?;
                Ok(Some((
                    LoweredValue::Handle {
                        ptr: mp,
                        kind: *kind,
                    },
                    bad,
                )))
            }
            ValueRepr::Handle(HandleKind::BoxedStruct(def)) => {
                let layout = unbox_nominal_for_ty(
                    self.mir_ctx,
                    HandleKind::BoxedStruct(*def),
                    Some(ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let (ptr, bad) = self.extract_valor_struct_inner(
                    vp,
                    *def,
                    &layout,
                    true,
                    is_json,
                    struct_defaults,
                    depth,
                    cur,
                    comp,
                )?;
                Ok(Some((
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::BoxedStruct(*def),
                    },
                    bad,
                )))
            }
            ValueRepr::Physical(
                l @ PhysicalLayout {
                    kind: AggregateLayoutKind::Struct { def, .. },
                    ..
                },
            ) => {
                let (addr, bad) = self.extract_valor_struct_inner(
                    vp,
                    *def,
                    l,
                    false,
                    is_json,
                    struct_defaults,
                    depth,
                    cur,
                    comp,
                )?;
                Ok(Some((
                    LoweredValue::Physical {
                        addr,
                        layout: l.clone(),
                        base_place: crate::aggregate::PhysicalOrigin::Unknown,
                    },
                    bad,
                )))
            }
            ValueRepr::Physical(
                l @ PhysicalLayout {
                    kind:
                        AggregateLayoutKind::Option {
                            payload_ty,
                            payload,
                            payload_offset,
                        },
                    ..
                },
            ) => {
                let (slot, slot_origin) =
                    self.slot_addr_origin(&mut cur.insts, l.size.max(1), l.align.max(1));
                self.emit_mem_zero(&mut cur.insts, slot, l.size.max(1));
                let fail_slot = self.slot_addr(&mut cur.insts, 1, 1);
                self.st_u8(&mut cur.insts, fail_slot, 0, z8);
                let is_nil = self.valor_matches(&mut cur.insts, vp, VALOR_CLASS_NIHIL);
                let [some_bb, done_bb] = self.ab();
                let saved = cur.block_vals.clone();
                seal_br(cur, comp, is_nil, done_bb, some_bb, some_bb, saved.clone());
                if let Some((pv, pbad)) = self.decode_valor_to_repr(
                    vp,
                    *payload_ty,
                    payload.as_ref(),
                    is_json,
                    struct_defaults,
                    depth + 1,
                    cur,
                    comp,
                )? {
                    self.st_u8(&mut cur.insts, fail_slot, 0, pbad);
                    let [st_bb] = self.ab();
                    seal_br(cur, comp, pbad, done_bb, st_bb, st_bb, saved.clone());
                    let one = self.emit_const(&mut cur.insts, Constant::I8(1));
                    self.st_u8(&mut cur.insts, slot, 0, one);
                    self.store_into_offset(slot, *payload_offset, payload.as_ref(), pv, cur, comp)?;
                    seal_jmp(cur, comp, done_bb, done_bb, saved);
                } else {
                    let one = self.emit_const(&mut cur.insts, Constant::I8(1));
                    self.st_u8(&mut cur.insts, fail_slot, 0, one);
                    seal_jmp(cur, comp, done_bb, done_bb, saved);
                }
                Ok(Some((
                    LoweredValue::Physical {
                        addr: slot,
                        layout: l.clone(),
                        base_place: slot_origin,
                    },
                    self.ld_u8(&mut cur.insts, fail_slot, 0),
                )))
            }
            _ => Ok(None),
        }
    }

    fn narrow_after_guard(
        &mut self,
        bad: ValId,
        raw: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> ValId {
        if src_info == dst_info {
            return raw;
        }
        let size = match dst_info.ty {
            Ty::I8 => 1,
            Ty::I16 => 2,
            Ty::I32 | Ty::F32 => 4,
            Ty::I128 => 16,
            _ => 8,
        };
        let slot = self.slot_addr(&mut cur.insts, size, size);
        let zero = self.emit_const(&mut cur.insts, crate::zero_constant(dst_info.ty));
        cur.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: slot,
                offset: 0,
                val: zero,
                flags: MemFlags::natural(),
            },
        });
        let [ok_bb, done_bb] = self.ab();
        let saved = cur.block_vals.clone();
        seal_br(cur, comp, bad, done_bb, ok_bb, ok_bb, saved.clone());
        let narrowed = self.finish_scalar_to_dst(cur, comp, raw, src_info, dst_info);
        cur.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: slot,
                offset: 0,
                val: narrowed,
                flags: MemFlags::natural(),
            },
        });
        seal_jmp(cur, comp, done_bb, done_bb, saved);
        let v = self.alloc_val();
        cur.insts.push(Inst {
            results: vec![(v, dst_info.ty)],
            op: Op::Load {
                addr: slot,
                offset: 0,
                ty: dst_info.ty,
                flags: MemFlags::natural(),
            },
        });
        v
    }

    pub(super) fn extract_valor_int(
        &mut self,
        vp: ValId,
        di: ScalarInfo,
        cur: &mut BlockCursor,
        _comp: &mut Vec<Block>,
    ) -> (ValId, ValId) {
        let not_num = self.valor_mismatch(&mut cur.insts, vp, VALOR_CLASS_NUMERUS);
        let imp = self.imports.value_get_i64_or();
        let (s0, s1) = (
            self.emit_const(&mut cur.insts, Constant::I64(0)),
            self.emit_const(&mut cur.insts, Constant::I64(1)),
        );
        let r0 = self.call_rt_import_val(&mut cur.insts, imp, &[vp, s0], Ty::I64);
        let r1 = self.call_rt_import_val(&mut cur.insts, imp, &[vp, s1], Ty::I64);
        let missed = self.emit_cmp(&mut cur.insts, CmpOp::Ne, r0, r1);
        let mut bad = self.or_i8(&mut cur.insts, not_num, missed);
        if let Some((lo, hi)) = di.int_range()
            && (di.bit_width < 64 || di.is_unsigned())
        {
            let bl = self.cmp_i(
                &mut cur.insts,
                CmpOp::SLt,
                r0,
                i64::try_from(lo).unwrap_or(i64::MIN),
            );
            let ab = self.cmp_i(
                &mut cur.insts,
                CmpOp::SGt,
                r0,
                i64::try_from(hi).unwrap_or(i64::MAX),
            );
            let oob = self.or_i8(&mut cur.insts, bl, ab);
            bad = self.or_i8(&mut cur.insts, bad, oob);
        }
        (r0, bad)
    }
}
