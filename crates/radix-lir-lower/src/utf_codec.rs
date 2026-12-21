//! Pure-LIR UTF-8 / UTF-16 / UTF-32 encode and decode routines shared by `extra_converts.rs`.
//!
//! Validates overlong UTF-8 sequences, truncated sequences, surrogate code points,
//! unpaired UTF-16 surrogates, and code points above `U+10FFFF` before producing
//! a length-prefixed `[len: i64 LE, utf8_bytes...]` buffer for `text_from_bytes`.

use super::{seal_br, seal_jmp};
use crate::{BlockCursor, FnLowerer, LowerError};
use radix_lir::{BitOp, Block, CmpOp, Constant, ConvertOp, Inst, IntBinOp, Ty, ValId};

impl FnLowerer<'_> {
    fn is_cont(&mut self, insts: &mut Vec<Inst>, b: ValId) -> ValId {
        let m = self.bit_i(insts, BitOp::And, b, 0xC0);
        self.cmp_i(insts, CmpOp::Eq, m, 0x80)
    }

    fn in_range(&mut self, insts: &mut Vec<Inst>, v: ValId, lo: i64, hi: i64) -> ValId {
        let a = self.cmp_i(insts, CmpOp::UGe, v, lo);
        let b = self.cmp_i(insts, CmpOp::ULe, v, hi);
        self.and_i8(insts, a, b)
    }

    fn not_surr(&mut self, insts: &mut Vec<Inst>, cp: ValId) -> ValId {
        let lo = self.cmp_i(insts, CmpOp::ULt, cp, 0xD800);
        let hi = self.cmp_i(insts, CmpOp::UGe, cp, 0xE000);
        self.or_i8(insts, lo, hi)
    }

    fn utf8_join(&mut self, insts: &mut Vec<Inst>, b0: ValId, mask: i64, conts: &[ValId]) -> ValId {
        let mut acc = self.bit_i(insts, BitOp::And, b0, mask);
        for &c in conts {
            acc = self.bit_i(insts, BitOp::Shl, acc, 6);
            let low = self.bit_i(insts, BitOp::And, c, 0x3F);
            acc = self.emit_bit(insts, BitOp::Or, Ty::I64, acc, low);
        }
        acc
    }

    /// Encode valid UTF-8 text handle `tp` into a `list<b16>` (UTF-16) or `list<b32>` (UTF-32).
    pub(super) fn encode_utf8_list(
        &mut self,
        tp: ValId,
        target_bits: u16,
        kind: u32,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> ValId {
        let len_imp = self.imports.text_byte_len();
        let blen = self.call_rt_import_val(&mut cur.insts, len_imp, &[tp], Ty::I64);
        let data = self.emit_ptr_offset(&mut cur.insts, tp, 8);
        let arr_addr = self.slot_addr(&mut cur.insts, 8, 8);
        let init_a = self.emit_array_new(&mut cur.insts, kind);
        self.st_ptr(&mut cur.insts, arr_addr, init_a);
        let idx = self.i64_slot(&mut cur.insts, 0);
        let cp_addr = self.i64_slot(&mut cur.insts, 0);
        let [head, body, exit, b1, m2, b2, m3, b3, b4, em] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, head, head, saved.clone());
        let i = self.load_i64(&mut cur.insts, idx);
        let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, blen);
        seal_br(cur, comp, cont, body, exit, body, saved.clone());
        let p0 = self.ptr_add(&mut cur.insts, data, i);
        let b0 = self.ld_u8_z(&mut cur.insts, p0, 0);

        let is1 = self.cmp_i(&mut cur.insts, CmpOp::ULt, b0, 0x80);
        seal_br(cur, comp, is1, b1, m2, b1, saved.clone());
        self.store_i64(&mut cur.insts, cp_addr, b0);
        let ni1 = self.i64_add(&mut cur.insts, i, 1);
        self.store_i64(&mut cur.insts, idx, ni1);
        seal_jmp(cur, comp, em, m2, saved.clone());

        let is2 = self.cmp_i(&mut cur.insts, CmpOp::ULt, b0, 0xE0);
        seal_br(cur, comp, is2, b2, m3, b2, saved.clone());
        let c1 = self.ld_u8_z(&mut cur.insts, p0, 1);
        let cp2 = self.utf8_join(&mut cur.insts, b0, 0x1F, &[c1]);
        self.store_i64(&mut cur.insts, cp_addr, cp2);
        let ni2 = self.i64_add(&mut cur.insts, i, 2);
        self.store_i64(&mut cur.insts, idx, ni2);
        seal_jmp(cur, comp, em, m3, saved.clone());

        let is3 = self.cmp_i(&mut cur.insts, CmpOp::ULt, b0, 0xF0);
        seal_br(cur, comp, is3, b3, b4, b3, saved.clone());
        let (c1, c2) = (
            self.ld_u8_z(&mut cur.insts, p0, 1),
            self.ld_u8_z(&mut cur.insts, p0, 2),
        );
        let cp3 = self.utf8_join(&mut cur.insts, b0, 0x0F, &[c1, c2]);
        self.store_i64(&mut cur.insts, cp_addr, cp3);
        let ni3 = self.i64_add(&mut cur.insts, i, 3);
        self.store_i64(&mut cur.insts, idx, ni3);
        seal_jmp(cur, comp, em, b4, saved.clone());

        let (c1, c2, c3) = (
            self.ld_u8_z(&mut cur.insts, p0, 1),
            self.ld_u8_z(&mut cur.insts, p0, 2),
            self.ld_u8_z(&mut cur.insts, p0, 3),
        );
        let cp4 = self.utf8_join(&mut cur.insts, b0, 0x07, &[c1, c2, c3]);
        self.store_i64(&mut cur.insts, cp_addr, cp4);
        let ni4 = self.i64_add(&mut cur.insts, i, 4);
        self.store_i64(&mut cur.insts, idx, ni4);
        seal_jmp(cur, comp, em, em, saved.clone());

        let cp = self.load_i64(&mut cur.insts, cp_addr);
        if target_bits == 32 {
            let a = self.emit_load_ptr(&mut cur.insts, arr_addr, 0);
            let a = self.emit_array_push(&mut cur.insts, a, cp);
            self.st_ptr(&mut cur.insts, arr_addr, a);
            seal_jmp(cur, comp, head, exit, saved);
        } else {
            let [single, pair] = self.ab();
            let bmp = self.cmp_i(&mut cur.insts, CmpOp::ULt, cp, 0x1_0000);
            seal_br(cur, comp, bmp, single, pair, single, saved.clone());
            let a = self.emit_load_ptr(&mut cur.insts, arr_addr, 0);
            let a = self.emit_array_push(&mut cur.insts, a, cp);
            self.st_ptr(&mut cur.insts, arr_addr, a);
            seal_jmp(cur, comp, head, pair, saved.clone());
            let u = self.i64_sub(&mut cur.insts, cp, 0x1_0000);
            let hi_s = self.bit_i(&mut cur.insts, BitOp::LShr, u, 10);
            let hi = self.bit_i(&mut cur.insts, BitOp::Or, hi_s, 0xD800);
            let lo_m = self.bit_i(&mut cur.insts, BitOp::And, u, 0x3FF);
            let lo = self.bit_i(&mut cur.insts, BitOp::Or, lo_m, 0xDC00);
            let a2 = self.emit_load_ptr(&mut cur.insts, arr_addr, 0);
            let a2 = self.emit_array_push(&mut cur.insts, a2, hi);
            let a2 = self.emit_array_push(&mut cur.insts, a2, lo);
            self.st_ptr(&mut cur.insts, arr_addr, a2);
            seal_jmp(cur, comp, head, exit, saved);
        }
        self.emit_load_ptr(&mut cur.insts, arr_addr, 0)
    }

    /// Validate UTF-8 in `list<b8>`, returning `(bytes_buf, failed_i8)`.
    pub(super) fn decode_utf8_list(
        &mut self,
        handle: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let len_imp = self.imports.array_length();
        let len = self.call_rt_import_val(&mut cur.insts, len_imp, &[handle], Ty::I64);
        let buf = self.copy_list_to_bytes(handle, len, cur, comp)?;
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        let (idx, _, fail_addr) = self.decode_state(&mut cur.insts);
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

        let in2 = self.in_range(&mut cur.insts, b0, 0xC2, 0xDF);
        seal_br(cur, comp, in2, o2, c3, o2, saved.clone());
        let has2 = self.cmp_i(&mut cur.insts, CmpOp::UGe, rem, 2);
        seal_br(cur, comp, has2, l2, fail, l2, saved.clone());
        let b1 = self.ld_u8_z(&mut cur.insts, p0, 1);
        let ok2 = self.is_cont(&mut cur.insts, b1);
        let ni2 = self.i64_add(&mut cur.insts, i, 2);
        self.store_i64(&mut cur.insts, idx, ni2);
        seal_br(cur, comp, ok2, head, fail, c3, saved.clone());

        let in3 = self.in_range(&mut cur.insts, b0, 0xE0, 0xEF);
        seal_br(cur, comp, in3, o3, c4, o3, saved.clone());
        let has3 = self.cmp_i(&mut cur.insts, CmpOp::UGe, rem, 3);
        seal_br(cur, comp, has3, l3, fail, l3, saved.clone());
        let (b1, b2) = (
            self.ld_u8_z(&mut cur.insts, p0, 1),
            self.ld_u8_z(&mut cur.insts, p0, 2),
        );
        let (k1, k2) = (
            self.is_cont(&mut cur.insts, b1),
            self.is_cont(&mut cur.insts, b2),
        );
        let cp3 = self.utf8_join(&mut cur.insts, b0, 0x0F, &[b1, b2]);
        let r3 = self.cmp_i(&mut cur.insts, CmpOp::UGe, cp3, 0x800);
        let ns = self.not_surr(&mut cur.insts, cp3);
        let k12 = self.and_i8(&mut cur.insts, k1, k2);
        let rn = self.and_i8(&mut cur.insts, r3, ns);
        let ok3 = self.and_i8(&mut cur.insts, k12, rn);
        let ni3 = self.i64_add(&mut cur.insts, i, 3);
        self.store_i64(&mut cur.insts, idx, ni3);
        seal_br(cur, comp, ok3, head, fail, c4, saved.clone());

        let in4 = self.in_range(&mut cur.insts, b0, 0xF0, 0xF4);
        let has4 = self.cmp_i(&mut cur.insts, CmpOp::UGe, rem, 4);
        let hdr4 = self.and_i8(&mut cur.insts, in4, has4);
        seal_br(cur, comp, hdr4, l4, fail, l4, saved.clone());
        let (b1, b2, b3) = (
            self.ld_u8_z(&mut cur.insts, p0, 1),
            self.ld_u8_z(&mut cur.insts, p0, 2),
            self.ld_u8_z(&mut cur.insts, p0, 3),
        );
        let (k1, k2, k3) = (
            self.is_cont(&mut cur.insts, b1),
            self.is_cont(&mut cur.insts, b2),
            self.is_cont(&mut cur.insts, b3),
        );
        let cp4 = self.utf8_join(&mut cur.insts, b0, 0x07, &[b1, b2, b3]);
        let k12 = self.and_i8(&mut cur.insts, k1, k2);
        let k123 = self.and_i8(&mut cur.insts, k12, k3);
        let rr = self.in_range(&mut cur.insts, cp4, 0x1_0000, 0x10_FFFF);
        let ok4 = self.and_i8(&mut cur.insts, k123, rr);
        let ni4 = self.i64_add(&mut cur.insts, i, 4);
        self.store_i64(&mut cur.insts, idx, ni4);
        seal_br(cur, comp, ok4, head, fail, fail, saved.clone());
        let one = self.emit_const(&mut cur.insts, Constant::I8(1));
        self.st_u8(&mut cur.insts, fail_addr, 0, one);
        seal_jmp(cur, comp, exit, exit, saved);
        Ok((buf, self.ld_u8(&mut cur.insts, fail_addr, 0)))
    }

    /// Decode UTF-16 code units in `list<b16>` into `(bytes_buf, failed_i8)`.
    pub(super) fn decode_utf16_list(
        &mut self,
        handle: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> (ValId, ValId) {
        let len_imp = self.imports.array_length();
        let len = self.call_rt_import_val(&mut cur.insts, len_imp, &[handle], Ty::I64);
        let c3 = self.emit_const(&mut cur.insts, Constant::I64(3));
        let max_b = self.i64_bin(&mut cur.insts, IntBinOp::Mul, len, c3);
        let total = self.i64_add(&mut cur.insts, max_b, 8);
        let buf = self.arena_buf(&mut cur.insts, total, 8);
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        let (idx, out, fail_addr) = self.decode_state(&mut cur.insts);
        let [head, body, hi_b, hi_ok, pair, lo_chk, scal, fail, exit] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, head, head, saved.clone());
        let i = self.load_i64(&mut cur.insts, idx);
        let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, len);
        seal_br(cur, comp, cont, body, exit, body, saved.clone());
        let w = self.emit_array_get(&mut cur.insts, handle, i);
        let u0 = self.bit_i(&mut cur.insts, BitOp::And, w, 0xFFFF);
        let i1 = self.i64_add(&mut cur.insts, i, 1);
        let is_hi = self.in_range(&mut cur.insts, u0, 0xD800, 0xDBFF);
        seal_br(cur, comp, is_hi, hi_b, lo_chk, hi_b, saved.clone());
        let has_n = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i1, len);
        seal_br(cur, comp, has_n, hi_ok, fail, hi_ok, saved.clone());
        let w2 = self.emit_array_get(&mut cur.insts, handle, i1);
        let u1 = self.bit_i(&mut cur.insts, BitOp::And, w2, 0xFFFF);
        let lo_ok = self.in_range(&mut cur.insts, u1, 0xDC00, 0xDFFF);
        let hp = self.i64_sub(&mut cur.insts, u0, 0xD800);
        let hs = self.bit_i(&mut cur.insts, BitOp::Shl, hp, 10);
        let lp = self.i64_sub(&mut cur.insts, u1, 0xDC00);
        let comb = self.emit_bit(&mut cur.insts, BitOp::Or, Ty::I64, hs, lp);
        let cp_p = self.i64_add(&mut cur.insts, comb, 0x1_0000);
        seal_br(cur, comp, lo_ok, pair, fail, pair, saved.clone());
        self.write_utf8_cp(cp_p, data, out, cur, comp);
        let i2 = self.i64_add(&mut cur.insts, i, 2);
        self.store_i64(&mut cur.insts, idx, i2);
        seal_jmp(cur, comp, head, lo_chk, saved.clone());
        let lone = self.in_range(&mut cur.insts, u0, 0xDC00, 0xDFFF);
        seal_br(cur, comp, lone, fail, scal, scal, saved.clone());
        self.write_utf8_cp(u0, data, out, cur, comp);
        self.store_i64(&mut cur.insts, idx, i1);
        seal_jmp(cur, comp, head, fail, saved.clone());
        let one = self.emit_const(&mut cur.insts, Constant::I8(1));
        self.st_u8(&mut cur.insts, fail_addr, 0, one);
        seal_jmp(cur, comp, exit, exit, saved);
        let olen = self.load_i64(&mut cur.insts, out);
        self.store_i64(&mut cur.insts, buf, olen);
        (buf, self.ld_u8(&mut cur.insts, fail_addr, 0))
    }

    /// Decode UTF-32 scalar values in `list<b32>` into `(bytes_buf, failed_i8)`.
    pub(super) fn decode_utf32_list(
        &mut self,
        handle: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> (ValId, ValId) {
        let len_imp = self.imports.array_length();
        let len = self.call_rt_import_val(&mut cur.insts, len_imp, &[handle], Ty::I64);
        let c4 = self.emit_const(&mut cur.insts, Constant::I64(4));
        let max_b = self.i64_bin(&mut cur.insts, IntBinOp::Mul, len, c4);
        let total = self.i64_add(&mut cur.insts, max_b, 8);
        let buf = self.arena_buf(&mut cur.insts, total, 8);
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        let (idx, out, fail_addr) = self.decode_state(&mut cur.insts);
        let [head, body, ok_b, fail, exit] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, head, head, saved.clone());
        let i = self.load_i64(&mut cur.insts, idx);
        let cont = self.emit_cmp(&mut cur.insts, CmpOp::ULt, i, len);
        seal_br(cur, comp, cont, body, exit, body, saved.clone());
        let w = self.emit_array_get(&mut cur.insts, handle, i);
        let cp = self.bit_i(&mut cur.insts, BitOp::And, w, 0xFFFF_FFFF);
        let le_m = self.cmp_i(&mut cur.insts, CmpOp::ULe, cp, 0x10_FFFF);
        let ns = self.not_surr(&mut cur.insts, cp);
        let ok = self.and_i8(&mut cur.insts, le_m, ns);
        seal_br(cur, comp, ok, ok_b, fail, ok_b, saved.clone());
        self.write_utf8_cp(cp, data, out, cur, comp);
        let ni = self.i64_add(&mut cur.insts, i, 1);
        self.store_i64(&mut cur.insts, idx, ni);
        seal_jmp(cur, comp, head, fail, saved.clone());
        let one = self.emit_const(&mut cur.insts, Constant::I8(1));
        self.st_u8(&mut cur.insts, fail_addr, 0, one);
        seal_jmp(cur, comp, exit, exit, saved);
        let olen = self.load_i64(&mut cur.insts, out);
        self.store_i64(&mut cur.insts, buf, olen);
        (buf, self.ld_u8(&mut cur.insts, fail_addr, 0))
    }

    fn decode_state(&mut self, insts: &mut Vec<Inst>) -> (ValId, ValId, ValId) {
        let (idx, out) = (self.i64_slot(insts, 0), self.i64_slot(insts, 0));
        let fail = self.slot_addr(insts, 1, 1);
        let z = self.emit_const(insts, Constant::I8(0));
        self.st_u8(insts, fail, 0, z);
        (idx, out, fail)
    }

    /// Encode a single validated Unicode scalar value `cp` into a length-prefixed
    /// arena buffer `[len: i64 LE, utf8_bytes...]` suitable for `text_from_bytes`.
    pub(super) fn encode_utf8_cp_buf(
        &mut self,
        cp: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> ValId {
        let total = self.emit_const(&mut cur.insts, Constant::I64(12));
        let buf = self.arena_buf(&mut cur.insts, total, 8);
        let data = self.emit_ptr_offset(&mut cur.insts, buf, 8);
        let out = self.i64_slot(&mut cur.insts, 0);
        self.write_utf8_cp(cp, data, out, cur, comp);
        let olen = self.load_i64(&mut cur.insts, out);
        self.store_i64(&mut cur.insts, buf, olen);
        buf
    }

    fn write_utf8_cp(
        &mut self,
        cp: ValId,
        data: ValId,
        out: ValId,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) {
        let saved = cur.block_vals.clone();
        let [w1, c2, w2, c3, w3, w4, done] = self.ab();
        let is1 = self.cmp_i(&mut cur.insts, CmpOp::ULt, cp, 0x80);
        seal_br(cur, comp, is1, w1, c2, w1, saved.clone());
        let pos = self.load_i64(&mut cur.insts, out);
        let p = self.ptr_add(&mut cur.insts, data, pos);
        let b0 = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, cp, Ty::I8);
        self.st_u8(&mut cur.insts, p, 0, b0);
        let np = self.i64_add(&mut cur.insts, pos, 1);
        self.store_i64(&mut cur.insts, out, np);
        seal_jmp(cur, comp, done, c2, saved.clone());
        let is2 = self.cmp_i(&mut cur.insts, CmpOp::ULt, cp, 0x800);
        seal_br(cur, comp, is2, w2, c3, w2, saved.clone());
        self.write_utf8_mb(&mut cur.insts, cp, data, out, 2);
        seal_jmp(cur, comp, done, c3, saved.clone());
        let is3 = self.cmp_i(&mut cur.insts, CmpOp::ULt, cp, 0x1_0000);
        seal_br(cur, comp, is3, w3, w4, w3, saved.clone());
        self.write_utf8_mb(&mut cur.insts, cp, data, out, 3);
        seal_jmp(cur, comp, done, w4, saved.clone());
        self.write_utf8_mb(&mut cur.insts, cp, data, out, 4);
        seal_jmp(cur, comp, done, done, saved);
    }

    fn write_utf8_mb(&mut self, insts: &mut Vec<Inst>, cp: ValId, data: ValId, out: ValId, n: i64) {
        let pos = self.load_i64(insts, out);
        let p = self.ptr_add(insts, data, pos);
        let tag = match n {
            2 => 0xC0,
            3 => 0xE0,
            _ => 0xF0,
        };
        let top = self.bit_i(insts, BitOp::LShr, cp, 6 * (n - 1));
        let b0 = self.bit_i(insts, BitOp::Or, top, tag);
        let b0_8 = self.emit_convert(insts, ConvertOp::Trunc, b0, Ty::I8);
        self.st_u8(insts, p, 0, b0_8);
        for k in 1..n {
            let s = self.bit_i(insts, BitOp::LShr, cp, 6 * (n - 1 - k));
            let lo = self.bit_i(insts, BitOp::And, s, 0x3F);
            let ct = self.bit_i(insts, BitOp::Or, lo, 0x80);
            let ct8 = self.emit_convert(insts, ConvertOp::Trunc, ct, Ty::I8);
            self.st_u8(insts, p, i32::try_from(k).unwrap_or(0), ct8);
        }
        let np = self.i64_add(insts, pos, n);
        self.store_i64(insts, out, np);
    }
}
