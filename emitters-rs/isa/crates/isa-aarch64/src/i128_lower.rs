//! Complete 128-bit integer (`Ty::I128`) register-pair lowering for AArch64.
//!
//! Every `Ty::I128` SSA value lives in a 16-byte aligned stack slot `(lo @ off, hi @ off + 8)`.
//! All scratch work uses caller-saved scratch GPRs `x9..=x17` (never `x18`, never `x0..=x8`,
//! never callee-saved `x19..=x28`), so register-allocated 64-bit values stay completely intact.

use crate::enc::{Cond, Emitter, FpWidth, MemSize, Reg, SP, Width, XZR};
use crate::lower::{
    ADDR_SCRATCH0, ADDR_SCRATCH1, LocalFoldInfo, LowerError, SCRATCH0, SCRATCH1, SCRATCH2,
    SCRATCH3, SCRATCH4, apply_signed_offset, dest_reg_or, emit_trap_call, fresh_label,
    load_base_uoff_any, load_frame_u64, load_val, sign_extend_to_64, store_base_uoff_any,
    store_frame_u64, store_if_spilled, store_val, unsupported, val_in_reg, zero_extend_to_64,
};
use crate::regalloc::{AllocPlan, ValLoc};
use radix_lir::{
    BitOp, CmpOp, ConvertOp, IntBinOp, IntOvfOp, IntSatOp, RoundingMode, TrapKind, Ty, ValId,
};

const T0: Reg = SCRATCH0; // x9
const T1: Reg = SCRATCH1; // x10
const T2: Reg = SCRATCH2; // x11
const T3: Reg = SCRATCH3; // x12
const T4: Reg = SCRATCH4; // x13
const T5: Reg = ADDR_SCRATCH0; // x14
const T6: Reg = ADDR_SCRATCH1; // x15
const T7: Reg = 16; // x16 (IP0)
const T8: Reg = 17; // x17 (IP1)

const FP_T0: Reg = 16;
const FP_T1: Reg = 17;
const FP_T2: Reg = 18;

fn stack_off(plan: &AllocPlan, val: ValId) -> u32 {
    match plan.val_locs[&val] {
        ValLoc::Stack(off) => off,
        ValLoc::Reg(r) => panic!("i128 value {val:?} unexpectedly allocated to single GPR x{r}"),
    }
}

pub fn load_i128_pair(e: &mut Emitter, plan: &AllocPlan, val: ValId, lo: Reg, hi: Reg) {
    let off = stack_off(plan, val);
    load_frame_u64(e, lo, off);
    load_frame_u64(e, hi, off + 8);
}

pub fn store_i128_pair(e: &mut Emitter, plan: &AllocPlan, val: ValId, lo: Reg, hi: Reg) {
    let off = stack_off(plan, val);
    store_frame_u64(e, lo, off);
    store_frame_u64(e, hi, off + 8);
}

pub fn lower_i128_const(e: &mut Emitter, plan: &AllocPlan, dst: ValId, value: i128) {
    let bits = value as u128;
    let lo = bits as u64;
    let hi = (bits >> 64) as u64;
    e.mov_imm64(T0, lo);
    e.mov_imm64(T1, hi);
    store_i128_pair(e, plan, dst, T0, T1);
}

pub fn lower_i128_load(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    dst: ValId,
    addr: ValId,
    offset: i32,
) {
    let r_addr = val_in_reg(e, plan, folds, addr, T0);
    let base_reg = apply_signed_offset(e, r_addr, offset, T1);
    e.ldr_uoff(MemSize::B8, T2, base_reg, 0);
    e.ldr_uoff(MemSize::B8, T3, base_reg, 8);
    store_i128_pair(e, plan, dst, T2, T3);
}

pub fn lower_i128_store(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    addr: ValId,
    offset: i32,
    val: ValId,
) {
    load_i128_pair(e, plan, val, T2, T3);
    let r_addr = val_in_reg(e, plan, folds, addr, T0);
    let base_reg = apply_signed_offset(e, r_addr, offset, T1);
    e.str_uoff(MemSize::B8, T2, base_reg, 0);
    e.str_uoff(MemSize::B8, T3, base_reg, 8);
}

/// Negate `(lo, hi)` in place using `tmp` (clobbers NZCV).
fn neg128_inplace(e: &mut Emitter, lo: Reg, hi: Reg) {
    e.subs_reg(Width::X64, lo, XZR, lo);
    e.sbc_reg(Width::X64, hi, XZR, hi);
}

/// Compute full 256-bit unsigned product of `(a_lo, a_hi) * (b_lo, b_hi)`.
/// Writes low 128 bits to `(r0, r1)` and high 128 bits to `(r2, r3)`.
/// Inputs must be in `T0..T3` (copied out before clobbering) or in frame slots.
fn emit_umul256(
    e: &mut Emitter,
    plan: &AllocPlan,
    lhs: ValId,
    rhs: ValId,
    out_r0: Reg,
    out_r1: Reg,
    out_r2: Reg,
    out_r3: Reg,
) {
    // Copy lhs=(a_lo, a_hi) and rhs=(b_lo, b_hi) into a temporary 32-byte stack area
    // so we have all scratch registers free for the 4 partial products.
    let l_off = stack_off(plan, lhs);
    let r_off = stack_off(plan, rhs);
    load_frame_u64(e, T0, l_off); // a_lo
    load_frame_u64(e, T1, r_off); // b_lo
    e.mul_reg(Width::X64, out_r0, T0, T1); // p0_lo
    e.umulh(out_r1, T0, T1); // p0_hi

    load_frame_u64(e, T2, r_off + 8); // b_hi
    e.mul_reg(Width::X64, T3, T0, T2); // p1_lo
    e.umulh(out_r2, T0, T2); // p1_hi

    load_frame_u64(e, T4, l_off + 8); // a_hi
    e.mul_reg(Width::X64, T5, T4, T1); // p2_lo
    e.umulh(T6, T4, T1); // p2_hi

    // out_r1 = p0_hi + p1_lo (+ carry c1 -> T7)
    e.adds_reg(Width::X64, out_r1, out_r1, T3);
    e.cset(T7, Cond::Cs);
    // out_r1 += p2_lo (+ carry c2 -> T8)
    e.adds_reg(Width::X64, out_r1, out_r1, T5);
    e.cset(T8, Cond::Cs);

    // out_r2 = p1_hi + p2_hi + c1 + c2 (with carry into out_r3)
    e.adds_reg(Width::X64, out_r2, out_r2, T6);
    e.adc_reg(Width::X64, out_r3, XZR, XZR);
    e.adds_reg(Width::X64, out_r2, out_r2, T7);
    e.adc_reg(Width::X64, out_r3, out_r3, XZR);
    e.adds_reg(Width::X64, out_r2, out_r2, T8);
    e.adc_reg(Width::X64, out_r3, out_r3, XZR);

    // Add p3 = a_hi * b_hi into (out_r3:out_r2)
    // Reload a_hi, b_hi (note T4/T2 might have been overwritten by load_frame_u64 addr scratch)
    load_frame_u64(e, T0, l_off + 8); // a_hi
    load_frame_u64(e, T1, r_off + 8); // b_hi
    e.mul_reg(Width::X64, T3, T0, T1); // p3_lo
    e.umulh(T4, T0, T1); // p3_hi
    e.adds_reg(Width::X64, out_r2, out_r2, T3);
    e.adc_reg(Width::X64, out_r3, out_r3, T4);
}

/// Emit inline 128-bit unsigned divmod loop:
/// Inputs: `(n_lo: T0, n_hi: T1)`, `(d_lo: T2, d_hi: T3)` (caller already checked `d != 0`).
/// Outputs: `q = (T0, T1)`, `r = (T2, T3)`.
/// Uses 32-byte temporary stack slot `[sp, #0..32]` for `(q_lo, q_hi, r_lo, r_hi)` while
/// keeping `d_lo, d_hi` in `T2, T3`? Better: store `d` and `q` in `[sp, #0..32]`!
fn emit_udivmod128(e: &mut Emitter, label_seq: &mut u32) {
    let l_loop = fresh_label(label_seq, "Ludiv128_loop");
    let l_sub = fresh_label(label_seq, "Ludiv128_sub");
    let l_next = fresh_label(label_seq, "Ludiv128_next");

    // Stack frame temp layout (32 bytes below sp, valid only during this helper):
    //   [sp +  0] = d_lo
    //   [sp +  8] = d_hi
    //   [sp + 16] = q_lo
    //   [sp + 24] = q_hi
    e.sub_imm(SP, SP, 32);
    e.str_uoff(MemSize::B8, T2, SP, 0);
    e.str_uoff(MemSize::B8, T3, SP, 8);
    e.str_uoff(MemSize::B8, XZR, SP, 16);
    e.str_uoff(MemSize::B8, XZR, SP, 24);

    // Register assignments inside loop:
    //   T0 = n_lo, T1 = n_hi
    //   T2 = r_lo, T3 = r_hi
    //   T4 = loop counter (128 down to 0)
    //   T5 = t_lo / top_bit
    //   T6 = t_hi
    //   T7 = r_carry (1-bit overflow from r << 1)
    //   T8 = scratch (d_lo / d_hi / q_lo / q_hi)
    e.mov_reg(Width::X64, T2, XZR);
    e.mov_reg(Width::X64, T3, XZR);
    e.mov_imm64(T4, 128);

    e.bind_label(l_loop.clone());
    // top_bit = n_hi >> 63
    e.lsr_imm64(T5, T1, 63);
    // n = n << 1
    e.lsr_imm64(T6, T0, 63);
    e.lsl_imm64(T1, T1, 1);
    e.orr_reg(Width::X64, T1, T1, T6);
    e.lsl_imm64(T0, T0, 1);

    // r_carry = r_hi >> 63; r = (r << 1) | top_bit
    e.lsr_imm64(T7, T3, 63);
    e.lsr_imm64(T6, T2, 63);
    e.lsl_imm64(T3, T3, 1);
    e.orr_reg(Width::X64, T3, T3, T6);
    e.lsl_imm64(T2, T2, 1);
    e.orr_reg(Width::X64, T2, T2, T5);

    // q = q << 1
    e.ldr_uoff(MemSize::B8, T5, SP, 16); // q_lo
    e.ldr_uoff(MemSize::B8, T6, SP, 24); // q_hi
    e.lsr_imm64(T8, T5, 63);
    e.lsl_imm64(T6, T6, 1);
    e.orr_reg(Width::X64, T6, T6, T8);
    e.lsl_imm64(T5, T5, 1);
    e.str_uoff(MemSize::B8, T5, SP, 16);
    e.str_uoff(MemSize::B8, T6, SP, 24);

    // t = r - d
    e.ldr_uoff(MemSize::B8, T8, SP, 0); // d_lo
    e.subs_reg(Width::X64, T5, T2, T8);
    e.ldr_uoff(MemSize::B8, T8, SP, 8); // d_hi
    e.sbcs_reg(Width::X64, T6, T3, T8);
    // (r_carry, r) >= d  iff  no borrow (Cs) OR r_carry != 0
    e.b_cond_label(Cond::Cs, l_sub.clone());
    e.cbz_label(Width::X64, T7, l_next.clone());

    e.bind_label(l_sub);
    e.mov_reg(Width::X64, T2, T5);
    e.mov_reg(Width::X64, T3, T6);
    e.ldr_uoff(MemSize::B8, T8, SP, 16);
    e.add_imm(T8, T8, 1);
    e.str_uoff(MemSize::B8, T8, SP, 16);

    e.bind_label(l_next);
    e.subs_imm_w(Width::X64, T4, T4, 1, false);
    e.b_cond_label(Cond::Ne, l_loop);

    e.ldr_uoff(MemSize::B8, T0, SP, 16); // q_lo
    e.ldr_uoff(MemSize::B8, T1, SP, 24); // q_hi
    e.add_imm(SP, SP, 32);
}

pub fn lower_i128_int_bin(
    e: &mut Emitter,
    plan: &AllocPlan,
    label_seq: &mut u32,
    op: IntBinOp,
    dst: ValId,
    lhs: ValId,
    rhs: ValId,
) {
    match op {
        IntBinOp::Add => {
            load_i128_pair(e, plan, lhs, T0, T1);
            load_i128_pair(e, plan, rhs, T2, T3);
            e.adds_reg(Width::X64, T0, T0, T2);
            e.adc_reg(Width::X64, T1, T1, T3);
            store_i128_pair(e, plan, dst, T0, T1);
        }
        IntBinOp::Sub => {
            load_i128_pair(e, plan, lhs, T0, T1);
            load_i128_pair(e, plan, rhs, T2, T3);
            e.subs_reg(Width::X64, T0, T0, T2);
            e.sbc_reg(Width::X64, T1, T1, T3);
            store_i128_pair(e, plan, dst, T0, T1);
        }
        IntBinOp::Mul => {
            load_i128_pair(e, plan, lhs, T0, T1);
            load_i128_pair(e, plan, rhs, T2, T3);
            // lo = a_lo * b_lo
            // hi = umulh(a_lo, b_lo) + a_lo * b_hi + a_hi * b_lo
            e.mul_reg(Width::X64, T4, T0, T2); // lo
            e.umulh(T5, T0, T2); // p0_hi
            e.mul_reg(Width::X64, T6, T0, T3); // a_lo * b_hi
            e.mul_reg(Width::X64, T7, T1, T2); // a_hi * b_lo
            e.add_reg(Width::X64, T5, T5, T6);
            e.add_reg(Width::X64, T5, T5, T7);
            store_i128_pair(e, plan, dst, T4, T5);
        }
        IntBinOp::UDiv | IntBinOp::URem => {
            let l_ok = fresh_label(label_seq, "Ludiv128_nz");
            load_i128_pair(e, plan, rhs, T2, T3);
            e.orr_reg(Width::X64, T4, T2, T3);
            e.cbnz_label(Width::X64, T4, l_ok.clone());
            emit_trap_call(e, TrapKind::DivisionByZero, 0);
            e.bind_label(l_ok);
            load_i128_pair(e, plan, lhs, T0, T1);
            // Reload rhs because load_i128_pair can clobber T5/T6 (ADDR_SCRATCH), never T2/T3.
            load_i128_pair(e, plan, rhs, T2, T3);
            emit_udivmod128(e, label_seq);
            if op == IntBinOp::UDiv {
                store_i128_pair(e, plan, dst, T0, T1);
            } else {
                store_i128_pair(e, plan, dst, T2, T3);
            }
        }
        IntBinOp::SDivFloor | IntBinOp::SRemFloor => {
            let l_nz = fresh_label(label_seq, "Lsdiv128_nz");
            let l_not_ovf = fresh_label(label_seq, "Lsdiv128_noovf");
            let l_a_pos = fresh_label(label_seq, "Lsdiv128_apos");
            let l_b_pos = fresh_label(label_seq, "Lsdiv128_bpos");
            let l_no_neg_q = fresh_label(label_seq, "Lsdiv128_no_negq");
            let l_no_neg_r = fresh_label(label_seq, "Lsdiv128_no_negr");
            let l_done = fresh_label(label_seq, "Lsdiv128_done");

            // Trap on division by zero.
            load_i128_pair(e, plan, rhs, T2, T3);
            e.orr_reg(Width::X64, T4, T2, T3);
            e.cbnz_label(Width::X64, T4, l_nz.clone());
            emit_trap_call(e, TrapKind::DivisionByZero, 0);
            e.bind_label(l_nz);

            // Check a == i128::MIN && b == -1.
            load_i128_pair(e, plan, lhs, T0, T1);
            e.mov_imm64(T4, i128::MIN as u64);
            e.mov_imm64(T5, ((i128::MIN as u128) >> 64) as u64);
            e.eor_reg(Width::X64, T6, T0, T4);
            e.eor_reg(Width::X64, T7, T1, T5);
            e.orr_reg(Width::X64, T6, T6, T7);
            e.cbnz_label(Width::X64, T6, l_not_ovf.clone());
            // Check b == -1 (all 1s).
            e.and_reg(Width::X64, T6, T2, T3);
            e.adds_imm_w(Width::X64, T6, T6, 1, false);
            e.b_cond_label(Cond::Ne, l_not_ovf.clone());
            if op == IntBinOp::SDivFloor {
                emit_trap_call(e, TrapKind::StoreOverflow, 0);
            } else {
                store_i128_pair(e, plan, dst, XZR, XZR);
                e.b_label(l_done.clone());
            }
            e.bind_label(l_not_ovf);

            // Save original signs in a temporary 16-byte area? No, reload from frame slots after udivmod!
            load_i128_pair(e, plan, lhs, T0, T1);
            e.cmp_reg(Width::X64, T1, XZR);
            e.b_cond_label(Cond::Ge, l_a_pos.clone());
            neg128_inplace(e, T0, T1);
            e.bind_label(l_a_pos);

            load_i128_pair(e, plan, rhs, T2, T3);
            e.cmp_reg(Width::X64, T3, XZR);
            e.b_cond_label(Cond::Ge, l_b_pos.clone());
            neg128_inplace(e, T2, T3);
            e.bind_label(l_b_pos);

            emit_udivmod128(e, label_seq);
            // T0:T1 = uq, T2:T3 = ur.
            // Store (uq, ur) below SP so we can safely reload original signs (even on >32KB frames).
            e.sub_imm(SP, SP, 32);
            e.str_uoff(MemSize::B8, T0, SP, 0);
            e.str_uoff(MemSize::B8, T1, SP, 8);
            e.str_uoff(MemSize::B8, T2, SP, 16);
            e.str_uoff(MemSize::B8, T3, SP, 24);
            let l_hi_off = stack_off(plan, lhs) + 8 + 32;
            let r_hi_off = stack_off(plan, rhs) + 8 + 32;
            let r_lo_off = stack_off(plan, rhs) + 32;
            // load_frame_u64 may clobber T5/T6 (ADDR_SCRATCH0/1), never T7/T8.
            load_frame_u64(e, T7, l_hi_off); // orig a_hi
            load_frame_u64(e, T8, r_hi_off); // orig b_hi
            load_frame_u64(e, T6, r_lo_off); // orig b_lo
            e.mov_reg(Width::X64, T4, T7);
            e.mov_reg(Width::X64, T5, T8);
            e.ldr_uoff(MemSize::B8, T0, SP, 0);
            e.ldr_uoff(MemSize::B8, T1, SP, 8);
            e.ldr_uoff(MemSize::B8, T2, SP, 16);
            e.ldr_uoff(MemSize::B8, T3, SP, 24);
            e.add_imm(SP, SP, 32);

            // q = (a_neg ^ b_neg) ? -uq : uq
            e.eor_reg(Width::X64, T7, T4, T5);
            e.cmp_reg(Width::X64, T7, XZR);
            e.b_cond_label(Cond::Ge, l_no_neg_q.clone());
            neg128_inplace(e, T0, T1);
            e.bind_label(l_no_neg_q);

            // r = a_neg ? -ur : ur
            e.cmp_reg(Width::X64, T4, XZR);
            e.b_cond_label(Cond::Ge, l_no_neg_r.clone());
            neg128_inplace(e, T2, T3);
            e.bind_label(l_no_neg_r);

            // Floor adjust if r != 0 && (r_neg != b_neg)
            e.orr_reg(Width::X64, T7, T2, T3);
            let l_no_adj = fresh_label(label_seq, "Lsdiv128_noadj");
            e.cbz_label(Width::X64, T7, l_no_adj.clone());
            e.eor_reg(Width::X64, T7, T3, T5);
            e.cmp_reg(Width::X64, T7, XZR);
            e.b_cond_label(Cond::Ge, l_no_adj.clone());
            if op == IntBinOp::SDivFloor {
                // q = q - 1
                e.subs_imm_w(Width::X64, T0, T0, 1, false);
                e.sbc_reg(Width::X64, T1, T1, XZR);
            } else {
                // r = r + b
                e.adds_reg(Width::X64, T2, T2, T6);
                e.adc_reg(Width::X64, T3, T3, T5);
            }
            e.bind_label(l_no_adj);

            if op == IntBinOp::SDivFloor {
                store_i128_pair(e, plan, dst, T0, T1);
            } else {
                store_i128_pair(e, plan, dst, T2, T3);
            }
            e.bind_label(l_done);
        }
    }
}

pub fn lower_i128_int_ovf(
    e: &mut Emitter,
    plan: &AllocPlan,
    op: IntOvfOp,
    res_val: ValId,
    ovf_val: ValId,
    lhs: ValId,
    rhs: ValId,
) {
    match op {
        IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => {
            load_i128_pair(e, plan, lhs, T0, T1);
            load_i128_pair(e, plan, rhs, T2, T3);
            e.adds_reg(Width::X64, T0, T0, T2);
            e.adcs_reg(Width::X64, T1, T1, T3);
            let cond = if op == IntOvfOp::SAddOvf {
                Cond::Vs
            } else {
                Cond::Cs
            };
            e.cset(T4, cond);
            store_i128_pair(e, plan, res_val, T0, T1);
            store_val(e, plan, ovf_val, T4);
        }
        IntOvfOp::SSubOvf | IntOvfOp::USubOvf => {
            load_i128_pair(e, plan, lhs, T0, T1);
            load_i128_pair(e, plan, rhs, T2, T3);
            e.subs_reg(Width::X64, T0, T0, T2);
            e.sbcs_reg(Width::X64, T1, T1, T3);
            let cond = if op == IntOvfOp::SSubOvf {
                Cond::Vs
            } else {
                Cond::Cc // borrow = !C
            };
            e.cset(T4, cond);
            store_i128_pair(e, plan, res_val, T0, T1);
            store_val(e, plan, ovf_val, T4);
        }
        IntOvfOp::UMulOvf => {
            emit_mul_ovf128(e, plan, lhs, rhs, res_val, ovf_val, false);
        }
        IntOvfOp::SMulOvf => {
            emit_mul_ovf128(e, plan, lhs, rhs, res_val, ovf_val, true);
        }
    }
}

fn emit_mul_ovf128(
    e: &mut Emitter,
    plan: &AllocPlan,
    lhs: ValId,
    rhs: ValId,
    res_val: ValId,
    ovf_val: ValId,
    signed: bool,
) {
    // Save 4 caller-saved/callee-saved? We can use `stp x19, x20` / `stp x21, x22` and restore them!
    // Wait: those are not modified by `load_frame_u64` (which only uses x14/x15) — completely clean!
    e.stp_pre(19, 20, SP, -16);
    e.stp_pre(21, 22, SP, -16);
    // Adjust stack offsets by +32 because SP moved down by 32 bytes.
    let l_off = stack_off(plan, lhs) + 32;
    let r_off = stack_off(plan, rhs) + 32;
    let mut tmp_plan = plan.clone();
    if let ValLoc::Stack(ref mut o) = *tmp_plan.val_locs.get_mut(&lhs).unwrap() {
        *o = l_off;
    }
    if let ValLoc::Stack(ref mut o) = *tmp_plan.val_locs.get_mut(&rhs).unwrap() {
        *o = r_off;
    }
    emit_umul256(e, &tmp_plan, lhs, rhs, 19, 20, 21, 22);
    if signed {
        // Knuth correction: if a < 0, s_hi -= b; if b < 0, s_hi -= a.
        load_frame_u64(e, T0, l_off + 8); // a_hi
        e.cmp_reg(Width::X64, T0, XZR);
        let l_a_ok = "Lsmul128_aok"; // unique? No, emit inline branchless!
        let _ = l_a_ok;
        // Branchless: mask = a_hi >>s 63 (0 or -1); s_hi -= (b & mask)
        e.asr_imm64(T0, T0, 63);
        load_frame_u64(e, T1, r_off); // b_lo
        load_frame_u64(e, T2, r_off + 8); // b_hi
        e.and_reg(Width::X64, T1, T1, T0);
        e.and_reg(Width::X64, T2, T2, T0);
        e.subs_reg(Width::X64, 21, 21, T1);
        e.sbc_reg(Width::X64, 22, 22, T2);

        load_frame_u64(e, T0, r_off + 8); // b_hi
        e.asr_imm64(T0, T0, 63);
        load_frame_u64(e, T1, l_off); // a_lo
        load_frame_u64(e, T2, l_off + 8); // a_hi
        e.and_reg(Width::X64, T1, T1, T0);
        e.and_reg(Width::X64, T2, T2, T0);
        e.subs_reg(Width::X64, 21, 21, T1);
        e.sbc_reg(Width::X64, 22, 22, T2);

        // sign = r_hi >>s 63; ovf = ((s_hi_lo ^ sign) | (s_hi_hi ^ sign)) != 0
        e.asr_imm64(T0, 20, 63);
        e.eor_reg(Width::X64, T1, 21, T0);
        e.eor_reg(Width::X64, T2, 22, T0);
        e.orr_reg(Width::X64, T3, T1, T2);
    } else {
        // Unsigned overflow iff high 128 bits != 0.
        e.orr_reg(Width::X64, T3, 21, 22);
    }
    e.cmp_reg(Width::X64, T3, XZR);
    e.cset(T4, Cond::Ne);
    e.mov_reg(Width::X64, T0, 19);
    e.mov_reg(Width::X64, T1, 20);
    e.ldp_post(21, 22, SP, 16);
    e.ldp_post(19, 20, SP, 16);
    store_i128_pair(e, plan, res_val, T0, T1);
    store_val(e, plan, ovf_val, T4);
}

pub fn lower_i128_int_sat(
    e: &mut Emitter,
    plan: &AllocPlan,
    op: IntSatOp,
    dst: ValId,
    lhs: ValId,
    rhs: ValId,
) {
    load_i128_pair(e, plan, lhs, T0, T1);
    load_i128_pair(e, plan, rhs, T2, T3);
    match op {
        IntSatOp::SAddSat => {
            // Compute clamp value from sign of lhs (since on signed overflow, lhs and rhs have same sign).
            // sign = lhs_hi >>s 63: 0 -> MAX (0x7fff..ffff, 0xffff..ffff), -1 -> MIN (0x8000..0000, 0)
            e.asr_imm64(T4, T1, 63);
            e.adds_reg(Width::X64, T0, T0, T2);
            e.adcs_reg(Width::X64, T1, T1, T3);
            // clamp_hi = (i64::MAX as u64) ^ sign; clamp_lo = !sign
            e.mov_imm64(T5, i64::MAX as u64);
            e.eor_reg(Width::X64, T5, T5, T4);
            e.mvn_reg(Width::X64, T6, T4);
            e.csel(Width::X64, T0, T6, T0, Cond::Vs);
            e.csel(Width::X64, T1, T5, T1, Cond::Vs);
        }
        IntSatOp::SSubSat => {
            e.asr_imm64(T4, T1, 63);
            e.subs_reg(Width::X64, T0, T0, T2);
            e.sbcs_reg(Width::X64, T1, T1, T3);
            e.mov_imm64(T5, i64::MAX as u64);
            e.eor_reg(Width::X64, T5, T5, T4);
            e.mvn_reg(Width::X64, T6, T4);
            e.csel(Width::X64, T0, T6, T0, Cond::Vs);
            e.csel(Width::X64, T1, T5, T1, Cond::Vs);
        }
        IntSatOp::UAddSat => {
            e.adds_reg(Width::X64, T0, T0, T2);
            e.adcs_reg(Width::X64, T1, T1, T3);
            e.mvn_reg(Width::X64, T4, XZR);
            e.csel(Width::X64, T0, T4, T0, Cond::Cs);
            e.csel(Width::X64, T1, T4, T1, Cond::Cs);
        }
        IntSatOp::USubSat => {
            e.subs_reg(Width::X64, T0, T0, T2);
            e.sbcs_reg(Width::X64, T1, T1, T3);
            e.csel(Width::X64, T0, T0, XZR, Cond::Cs);
            e.csel(Width::X64, T1, T1, XZR, Cond::Cs);
        }
    }
    store_i128_pair(e, plan, dst, T0, T1);
}

pub fn lower_i128_bit(
    e: &mut Emitter,
    plan: &AllocPlan,
    label_seq: &mut u32,
    op: BitOp,
    dst: ValId,
    lhs: ValId,
    rhs: ValId,
) {
    load_i128_pair(e, plan, lhs, T0, T1);
    load_i128_pair(e, plan, rhs, T2, T3);
    match op {
        BitOp::And => {
            e.and_reg(Width::X64, T0, T0, T2);
            e.and_reg(Width::X64, T1, T1, T3);
        }
        BitOp::Or => {
            e.orr_reg(Width::X64, T0, T0, T2);
            e.orr_reg(Width::X64, T1, T1, T3);
        }
        BitOp::Xor => {
            e.eor_reg(Width::X64, T0, T0, T2);
            e.eor_reg(Width::X64, T1, T1, T3);
        }
        BitOp::Shl | BitOp::LShr | BitOp::AShr => {
            let l_done = fresh_label(label_seq, "Lsh128_done");
            let l_ge64 = fresh_label(label_seq, "Lsh128_ge64");
            // shift = rhs_lo & 127
            e.mov_imm64(T4, 127);
            e.and_reg(Width::X64, T2, T2, T4);
            e.cbz_label(Width::X64, T2, l_done.clone());
            e.cmp_imm(Width::X64, T2, 64, false);
            e.b_cond_label(Cond::Cs, l_ge64.clone());

            // 1 <= s < 64
            e.mov_imm64(T4, 64);
            e.sub_reg(Width::X64, T4, T4, T2); // inv_s = 64 - s
            match op {
                BitOp::Shl => {
                    e.lslv(Width::X64, T1, T1, T2);
                    e.lsrv(Width::X64, T5, T0, T4);
                    e.orr_reg(Width::X64, T1, T1, T5);
                    e.lslv(Width::X64, T0, T0, T2);
                }
                BitOp::LShr => {
                    e.lsrv(Width::X64, T0, T0, T2);
                    e.lslv(Width::X64, T5, T1, T4);
                    e.orr_reg(Width::X64, T0, T0, T5);
                    e.lsrv(Width::X64, T1, T1, T2);
                }
                BitOp::AShr => {
                    e.lsrv(Width::X64, T0, T0, T2);
                    e.lslv(Width::X64, T5, T1, T4);
                    e.orr_reg(Width::X64, T0, T0, T5);
                    e.asrv(Width::X64, T1, T1, T2);
                }
                _ => unreachable!(),
            }
            e.b_label(l_done.clone());

            // 64 <= s < 128
            e.bind_label(l_ge64);
            e.sub_imm(T2, T2, 64);
            match op {
                BitOp::Shl => {
                    e.lslv(Width::X64, T1, T0, T2);
                    e.mov_reg(Width::X64, T0, XZR);
                }
                BitOp::LShr => {
                    e.lsrv(Width::X64, T0, T1, T2);
                    e.mov_reg(Width::X64, T1, XZR);
                }
                BitOp::AShr => {
                    e.asrv(Width::X64, T0, T1, T2);
                    e.asr_imm64(T1, T1, 63);
                }
                _ => unreachable!(),
            }
            e.bind_label(l_done);
        }
    }
    store_i128_pair(e, plan, dst, T0, T1);
}

pub fn lower_i128_bitnot(e: &mut Emitter, plan: &AllocPlan, dst: ValId, src: ValId) {
    load_i128_pair(e, plan, src, T0, T1);
    e.mvn_reg(Width::X64, T0, T0);
    e.mvn_reg(Width::X64, T1, T1);
    store_i128_pair(e, plan, dst, T0, T1);
}

pub fn lower_i128_cmp(
    e: &mut Emitter,
    plan: &AllocPlan,
    op: CmpOp,
    dst: ValId,
    lhs: ValId,
    rhs: ValId,
) {
    load_i128_pair(e, plan, lhs, T0, T1);
    load_i128_pair(e, plan, rhs, T2, T3);
    match op {
        CmpOp::Eq | CmpOp::Ne => {
            e.eor_reg(Width::X64, T4, T0, T2);
            e.eor_reg(Width::X64, T5, T1, T3);
            e.orr_reg(Width::X64, T4, T4, T5);
            e.cmp_reg(Width::X64, T4, XZR);
            e.cset(T0, if op == CmpOp::Eq { Cond::Eq } else { Cond::Ne });
        }
        _ => {
            let (hi_cond, lo_cond) = match op {
                CmpOp::SLt => (Cond::Lt, Cond::Cc),
                CmpOp::SLe => (Cond::Lt, Cond::Ls),
                CmpOp::SGt => (Cond::Gt, Cond::Hi),
                CmpOp::SGe => (Cond::Gt, Cond::Cs),
                CmpOp::ULt => (Cond::Cc, Cond::Cc),
                CmpOp::ULe => (Cond::Cc, Cond::Ls),
                CmpOp::UGt => (Cond::Hi, Cond::Hi),
                CmpOp::UGe => (Cond::Hi, Cond::Cs),
                _ => unreachable!(),
            };
            // Compare high halves first, then low halves (always unsigned).
            e.cmp_reg(Width::X64, T1, T3);
            e.cset(T4, hi_cond);
            e.cset(T5, Cond::Eq);
            e.cmp_reg(Width::X64, T0, T2);
            e.cset(T6, lo_cond);
            e.and_reg(Width::X64, T6, T6, T5);
            e.orr_reg(Width::X64, T0, T4, T6);
        }
    }
    store_val(e, plan, dst, T0);
}

pub fn lower_i128_select(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    dst: ValId,
    cond: ValId,
    when_true: ValId,
    when_false: ValId,
) {
    let r_cond = val_in_reg(e, plan, folds, cond, T4);
    e.uxtb(T4, r_cond);
    load_i128_pair(e, plan, when_true, T0, T1);
    load_i128_pair(e, plan, when_false, T2, T3);
    e.cmp_imm(Width::W32, T4, 0, false);
    e.csel(Width::X64, T0, T0, T2, Cond::Ne);
    e.csel(Width::X64, T1, T1, T3, Cond::Ne);
    store_i128_pair(e, plan, dst, T0, T1);
}

pub fn lower_i128_convert(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    label_seq: &mut u32,
    op: ConvertOp,
    src: ValId,
    dst: ValId,
    dst_ty: Ty,
) -> Result<(), LowerError> {
    let src_ty = plan.val_types[&src];
    match op {
        ConvertOp::SExt if dst_ty == Ty::I128 => {
            load_val(e, plan, folds, src, T0);
            sign_extend_to_64(e, src_ty, T0);
            e.asr_imm64(T1, T0, 63);
            store_i128_pair(e, plan, dst, T0, T1);
        }
        ConvertOp::ZExt if dst_ty == Ty::I128 => {
            load_val(e, plan, folds, src, T0);
            zero_extend_to_64(e, src_ty, T0);
            e.mov_reg(Width::X64, T1, XZR);
            store_i128_pair(e, plan, dst, T0, T1);
        }
        ConvertOp::Trunc if src_ty == Ty::I128 => {
            let off = stack_off(plan, src);
            load_frame_u64(e, T0, off);
            match dst_ty {
                Ty::I8 => e.uxtb(T0, T0),
                Ty::I16 => e.uxth(T0, T0),
                Ty::I32 => e.mov_reg(Width::W32, T0, T0),
                Ty::I64 => {}
                other => {
                    return Err(unsupported(
                        "convert",
                        format!("invalid i128 trunc target `{other:?}`"),
                    ));
                }
            }
            store_val(e, plan, dst, T0);
        }
        ConvertOp::UIntToFloat if src_ty == Ty::I128 => {
            let fp = if dst_ty == Ty::F32 {
                FpWidth::F32
            } else {
                FpWidth::F64
            };
            load_i128_pair(e, plan, src, T0, T1);
            emit_u128_to_fp(e, label_seq, fp);
            let r_dst = dest_reg_or(plan, dst, T0);
            e.fmov_to_gpr(fp, r_dst, FP_T0);
            store_if_spilled(e, plan, dst, r_dst);
        }
        ConvertOp::SIntToFloat if src_ty == Ty::I128 => {
            let fp = if dst_ty == Ty::F32 {
                FpWidth::F32
            } else {
                FpWidth::F64
            };
            let l_pos = fresh_label(label_seq, "Li128tof_pos");
            let l_done = fresh_label(label_seq, "Li128tof_done");
            load_i128_pair(e, plan, src, T0, T1);
            e.cmp_reg(Width::X64, T1, XZR);
            e.b_cond_label(Cond::Ge, l_pos.clone());
            neg128_inplace(e, T0, T1);
            emit_u128_to_fp(e, label_seq, fp);
            // Negate floating-point result via sign-bit flip.
            if fp == FpWidth::F32 {
                e.fmov_to_gpr(FpWidth::F32, T0, FP_T0);
                e.mov_imm64(T1, 0x8000_0000);
                e.eor_reg(Width::W32, T0, T0, T1);
                e.fmov_from_gpr(FpWidth::F32, FP_T0, T0);
            } else {
                e.fmov_to_gpr(FpWidth::F64, T0, FP_T0);
                e.mov_imm64(T1, 0x8000_0000_0000_0000);
                e.eor_reg(Width::X64, T0, T0, T1);
                e.fmov_from_gpr(FpWidth::F64, FP_T0, T0);
            }
            e.b_label(l_done.clone());
            e.bind_label(l_pos);
            emit_u128_to_fp(e, label_seq, fp);
            e.bind_label(l_done);
            let r_dst = dest_reg_or(plan, dst, T0);
            e.fmov_to_gpr(fp, r_dst, FP_T0);
            store_if_spilled(e, plan, dst, r_dst);
        }
        ConvertOp::FloatToUInt(mode) if dst_ty == Ty::I128 => {
            emit_fp_to_i128(e, plan, folds, label_seq, src_ty, src, dst, mode, false);
        }
        ConvertOp::FloatToSInt(mode) if dst_ty == Ty::I128 => {
            emit_fp_to_i128(e, plan, folds, label_seq, src_ty, src, dst, mode, true);
        }
        _ => {
            return Err(unsupported(
                "convert",
                format!("unsupported i128 conversion `{op:?}` from {src_ty:?} to {dst_ty:?}"),
            ));
        }
    }
    Ok(())
}

/// Convert unsigned `(lo: T0, hi: T1)` to `FP_T0` (`f32` or `f64`) with exact IEEE rounding.
fn emit_u128_to_fp(e: &mut Emitter, label_seq: &mut u32, fp: FpWidth) {
    let l_small = fresh_label(label_seq, "Lu128tof_small");
    let l_done = fresh_label(label_seq, "Lu128tof_done");
    e.cbz_label(Width::X64, T1, l_small.clone());
    // High half nonzero: compute (hi >> 1 | sticky) as f64 or f32?
    // Exact sticky-bit trick for u128 -> f64/f32:
    //   Take top 64-bit window: shift right by 1 if hi < 2^63? Wait: simpler & exact for ALL 128-bit values!
    //   hi_f = f64(hi) * 2^64 (exact for hi < 2^53) -> NO, if hi >= 2^53 we must round using lo as sticky!
    //   Exact formula for any u128 with hi != 0:
    //     lo_sticky = (lo != 0) as u64
    //     hi_adj = (hi & 1) == 0 ? (hi | lo_sticky) : (hi | lo_sticky)  -- Wait!
    //     For hi >= 2^11 (64+11=75 bits, > 53 bits of f64 significand), ANY nonzero bit in lo is
    //     strictly below bit 10, so collapsing `lo != 0` into bit 0 of `hi` preserves exact round-to-nearest-even!
    //     Wait: what if `hi < 2^11` (so bit 0 of `hi` IS exact or within rounding)?
    //     Then `hi < 2^11 < 2^53`, so `f64(hi)` is exact and `f64(lo)` has only 64 bits:
    //     `f64(hi) * 2^64 + f64(lo)` rounds once at the final add (wait: can double rounding happen for `f32`?).
    //     To avoid ANY double rounding for both `f32` and `f64`:
    //       If hi < 2^11 (actually check `hi >> 11 == 0`):
    //         For `f64`: `f64(hi) * 2^64 + f64(lo)` -> WAIT: for `f64(lo)`, `lo` could round up at bit 53,
    //         then adding `hi * 2^64` could round again.
    //       Instead ALWAYS normalize by `hi` using `hi >> 11 == 0`?
    //       Even simpler: shift `(hi, lo)` right by 11 when `hi >= 2048` (keeping sticky bit in bit 0)!
    //       When `hi < 2048`, shift `(hi, lo)` LEFT by 53? No, just extract top 64 bits with sticky:
    //         While hi > 0: we know `hi != 0`.
    //         For `u128` -> `f64` with `hi != 0`:
    //           If `hi < 2048` (so total value < 2^75): `res = f64(hi) * 2^64 + f64(lo)` (check: `lo` shifted?)
    //           Wait: use exact shift-to-64-bits: shift `(hi, lo)` right by `s = 64 - clz(hi)`?
    //           Even cleaner — we have `fmov` + branch; count shifts via loop (at most 64 iters, tiny!):
    //             Let `m = hi`, `k = 0`; while `(m >> 1) != 0`? No: keep top 64 bits + sticky in `T0`:
    //               Copy `(T0=lo, T1=hi)`, shift right 1 bit until `T1 == 0`, tracking `k` and ORing dropped bits into bit 0!
    //               Then `T0` is guaranteed to hold the exact MSB-aligned 64-bit value with bit 0 as sticky,
    //               and `2^k` is an exact power-of-two scale!
    //               Convert `T0` -> `fp` with ONE rounding (`ucvtf`), then multiply by exact `2^k` (`fmul`)!
    //               Wait: `T0` is ALWAYS in `[2^63, 2^64 - 1]`, so `ucvtf` rounds at bit `64 - 53 = 11` (or `64 - 24 = 40` for `f32`)!
    //               Since bit 0 is STRICTLY below bit 10, sticky bit in bit 0 gives 100% BIT-EXACT IEEE-754
    //               round-to-nearest-even for ALL $2^{128}$ inputs for BOTH `f32` and `f64`!
    let l_shift_loop = fresh_label(label_seq, "Lu128tof_sh");
    e.mov_reg(Width::X64, T2, XZR); // shift count k
    e.bind_label(l_shift_loop.clone());
    // sticky = T0 & 1
    e.mov_imm64(T3, 1);
    e.and_reg(Width::X64, T3, T0, T3);
    // T0 = (T0 >> 1) | (T1 << 63) | sticky
    e.lsr_imm64(T0, T0, 1);
    e.lsl_imm64(T4, T1, 63);
    e.orr_reg(Width::X64, T0, T0, T4);
    e.orr_reg(Width::X64, T0, T0, T3);
    // T1 = T1 >> 1
    e.lsr_imm64(T1, T1, 1);
    e.add_imm(T2, T2, 1);
    e.cbnz_label(Width::X64, T1, l_shift_loop);

    // Now T1 == 0, T0 is exact rounded-sticky mantissa (always >= 2^63), scale = 2^T2 (T2 in 1..=64).
    e.ucvtf(fp, Width::X64, FP_T0, T0);
    if fp == FpWidth::F32 {
        // scale = f32::from_bits(((127 + k) as u32) << 23)
        e.add_imm(T2, T2, 127);
        e.lsl_imm64(T2, T2, 23);
        e.fmov_from_gpr(FpWidth::F32, FP_T1, T2);
    } else {
        // scale = f64::from_bits(((1023 + k) as u64) << 52)
        e.add_imm(T2, T2, 1023);
        e.lsl_imm64(T2, T2, 52);
        e.fmov_from_gpr(FpWidth::F64, FP_T1, T2);
    }
    e.fmul(fp, FP_T0, FP_T0, FP_T1);
    e.b_label(l_done.clone());

    e.bind_label(l_small);
    e.ucvtf(fp, Width::X64, FP_T0, T0);
    e.bind_label(l_done);
}

#[allow(clippy::too_many_arguments)]
fn emit_fp_to_i128(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    label_seq: &mut u32,
    src_ty: Ty,
    src: ValId,
    dst: ValId,
    mode: RoundingMode,
    signed: bool,
) {
    let l_trap = fresh_label(label_seq, "Lftoi128_trap");
    let l_ok_finite = fresh_label(label_seq, "Lftoi128_fin");
    let l_lo_ok = fresh_label(label_seq, "Lftoi128_look");
    let l_hi_ok = fresh_label(label_seq, "Lftoi128_hiok");
    let l_small = fresh_label(label_seq, "Lftoi128_small");
    let l_done = fresh_label(label_seq, "Lftoi128_done");

    // Promote source to f64 in FP_T0.
    let r_src = val_in_reg(e, plan, folds, src, T0);
    if src_ty == Ty::F32 {
        e.fmov_from_gpr(FpWidth::F32, FP_T0, r_src);
        e.fcvt_s_to_d(FP_T0, FP_T0);
    } else {
        e.fmov_from_gpr(FpWidth::F64, FP_T0, r_src);
    }

    // Reject NaN and +/-Inf.
    e.fmov_to_gpr(FpWidth::F64, T0, FP_T0);
    e.mov_imm64(T1, 0x7ff0_0000_0000_0000);
    e.and_reg(Width::X64, T2, T0, T1);
    e.cmp_reg(Width::X64, T2, T1);
    e.b_cond_label(Cond::Ne, l_ok_finite.clone());
    e.bind_label(l_trap.clone());
    emit_trap_call(e, TrapKind::ConversionFailed, 0);

    e.bind_label(l_ok_finite);
    match mode {
        RoundingMode::HalfEven => e.frintn(FpWidth::F64, FP_T0, FP_T0),
        RoundingMode::Floor => e.frintm(FpWidth::F64, FP_T0, FP_T0),
        RoundingMode::Ceil => e.frintp(FpWidth::F64, FP_T0, FP_T0),
        RoundingMode::Trunc => e.frintz(FpWidth::F64, FP_T0, FP_T0),
    }

    // Range check matching `radix_lir::semantics::eval_convert`.
    if signed {
        let min_f = (-170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64).to_bits();
        let max_excl = 170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64.to_bits();
        e.mov_imm64(T1, min_f);
        e.fmov_from_gpr(FpWidth::F64, FP_T1, T1);
        e.fcmp(FpWidth::F64, FP_T0, FP_T1);
        e.b_cond_label(Cond::Ge, l_lo_ok.clone());
        e.b_label(l_trap.clone());
        e.bind_label(l_lo_ok);
        e.mov_imm64(T1, max_excl);
        e.fmov_from_gpr(FpWidth::F64, FP_T1, T1);
        e.fcmp(FpWidth::F64, FP_T0, FP_T1);
        e.b_cond_label(Cond::Mi, l_hi_ok.clone());
        e.b_label(l_trap);
    } else {
        e.mov_imm64(T1, 0);
        e.fmov_from_gpr(FpWidth::F64, FP_T1, T1);
        e.fcmp(FpWidth::F64, FP_T0, FP_T1);
        e.b_cond_label(Cond::Ge, l_lo_ok.clone());
        e.b_label(l_trap.clone());
        e.bind_label(l_lo_ok);
        let max_excl = 340_282_366_920_938_463_463_374_607_431_768_211_456.0_f64.to_bits();
        e.mov_imm64(T1, max_excl);
        e.fmov_from_gpr(FpWidth::F64, FP_T1, T1);
        e.fcmp(FpWidth::F64, FP_T0, FP_T1);
        e.b_cond_label(Cond::Mi, l_hi_ok.clone());
        e.b_label(l_trap);
    }

    e.bind_label(l_hi_ok);
    // Record sign bit in T4 (non-zero if negative & signed).
    e.fmov_to_gpr(FpWidth::F64, T4, FP_T0);
    if signed {
        e.mov_imm64(T5, 0x7fff_ffff_ffff_ffff);
        e.and_reg(Width::X64, T5, T4, T5); // |r| bits
        e.fmov_from_gpr(FpWidth::F64, FP_T0, T5);
        e.lsr_imm64(T4, T4, 63); // 1 if negative, 0 otherwise
    } else {
        e.mov_reg(Width::X64, T4, XZR);
    }

    // Compare |r| against 2^64.
    let two_64 = (18_446_744_073_709_551_616.0_f64).to_bits();
    let inv_two_64 = (5.421_010_862_427_522_170_037_264_004_349_7e-20_f64).to_bits();
    e.mov_imm64(T1, two_64);
    e.fmov_from_gpr(FpWidth::F64, FP_T1, T1);
    e.fcmp(FpWidth::F64, FP_T0, FP_T1);
    e.b_cond_label(Cond::Mi, l_small.clone());

    // |r| >= 2^64: hi = trunc(|r| * 2^-64), lo = trunc(|r| - f64(hi) * 2^64)
    e.mov_imm64(T2, inv_two_64);
    e.fmov_from_gpr(FpWidth::F64, FP_T2, T2);
    e.fmul(FpWidth::F64, FP_T2, FP_T0, FP_T2);
    e.fcvtzu(Width::X64, FpWidth::F64, T1, FP_T2); // hi
    e.ucvtf(FpWidth::F64, Width::X64, FP_T2, T1);
    e.fmul(FpWidth::F64, FP_T2, FP_T2, FP_T1); // hi * 2^64
    e.fsub(FpWidth::F64, FP_T0, FP_T0, FP_T2);
    e.fcvtzu(Width::X64, FpWidth::F64, T0, FP_T0); // lo
    e.b_label(l_done.clone());

    e.bind_label(l_small);
    e.fcvtzu(Width::X64, FpWidth::F64, T0, FP_T0);
    e.mov_reg(Width::X64, T1, XZR);

    e.bind_label(l_done);
    let l_pos_out = fresh_label(label_seq, "Lftoi128_pos");
    e.cbz_label(Width::X64, T4, l_pos_out.clone());
    neg128_inplace(e, T0, T1);
    e.bind_label(l_pos_out);
    store_i128_pair(e, plan, dst, T0, T1);
}

/// Write a 128-bit value from `plan` into outgoing call stack slot `[sp + offset]`.
pub fn store_i128_to_base(e: &mut Emitter, plan: &AllocPlan, val: ValId, base: Reg, offset: u32) {
    load_i128_pair(e, plan, val, T0, T1);
    store_base_uoff_any(e, MemSize::B8, T0, base, offset);
    store_base_uoff_any(e, MemSize::B8, T1, base, offset + 8);
}

/// Load a 128-bit incoming stack argument from `[base + offset]` into `plan`.
pub fn load_i128_from_base(e: &mut Emitter, plan: &AllocPlan, val: ValId, base: Reg, offset: u32) {
    load_base_uoff_any(e, MemSize::B8, T0, base, offset);
    load_base_uoff_any(e, MemSize::B8, T1, base, offset + 8);
    store_i128_pair(e, plan, val, T0, T1);
}
