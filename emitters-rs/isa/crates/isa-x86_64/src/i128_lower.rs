//! Complete 128-bit integer (`Ty::I128`) register-pair lowering for x86-64 SysV AMD64.
//!
//! Every `Ty::I128` SSA value lives in a 16-byte aligned stack slot `(lo @ off, hi @ off + 8)`.
//! Simple ops use only the dedicated scratch GPRs (`RAX`, `R10`, `R11`). Complex ops save and
//! restore any extra GPRs on the stack (always keeping `RSP` 16-byte aligned before trap calls)
//! and adjust frame offsets by the pushed byte delta so register-allocated values stay intact.

use crate::enc::{
    Cond, Emitter, FpWidth, MemSize, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBX, RCX, RDI, RDX,
    RSI, RSP, Reg, RoundImm, Width,
};
use crate::lower::{
    FP_SCRATCH0, FP_SCRATCH1, LocalFoldInfo, LowerError, SCRATCH0, SCRATCH1, SCRATCH2, dest_reg_or,
    emit_trap_call, fresh_label, load_val, sign_extend_to_64, store_if_spilled, store_val,
    unsupported, val_in_reg, zero_extend_to_64,
};
use isa_core::regalloc::{AllocPlan, ValLoc};
use radix_lir::{
    BitOp, CmpOp, ConvertOp, IntBinOp, IntOvfOp, IntSatOp, RoundingMode, TrapKind, Ty, ValId,
};

fn stack_off(plan: &AllocPlan, val: ValId) -> u32 {
    match plan.val_locs[&val] {
        ValLoc::Stack(off) => off,
        ValLoc::Reg(r) => panic!("i128 value {val:?} unexpectedly allocated to single GPR r{r}"),
    }
}

fn load_pair_delta(e: &mut Emitter, plan: &AllocPlan, val: ValId, delta: u32, lo: Reg, hi: Reg) {
    let off = stack_off(plan, val) + delta;
    e.load_mem(MemSize::B8, lo, RSP, off as i32);
    e.load_mem(MemSize::B8, hi, RSP, (off + 8) as i32);
}

fn store_pair_delta(e: &mut Emitter, plan: &AllocPlan, val: ValId, delta: u32, lo: Reg, hi: Reg) {
    let off = stack_off(plan, val) + delta;
    e.store_mem(MemSize::B8, RSP, off as i32, lo);
    e.store_mem(MemSize::B8, RSP, (off + 8) as i32, hi);
}

pub fn load_i128_pair(e: &mut Emitter, plan: &AllocPlan, val: ValId, lo: Reg, hi: Reg) {
    load_pair_delta(e, plan, val, 0, lo, hi);
}

pub fn store_i128_pair(e: &mut Emitter, plan: &AllocPlan, val: ValId, lo: Reg, hi: Reg) {
    store_pair_delta(e, plan, val, 0, lo, hi);
}

pub fn store_i128_to_rsp(e: &mut Emitter, plan: &AllocPlan, val: ValId, offset: u32) {
    load_i128_pair(e, plan, val, SCRATCH0, SCRATCH1);
    e.store_mem(MemSize::B8, RSP, offset as i32, SCRATCH0);
    e.store_mem(MemSize::B8, RSP, (offset + 8) as i32, SCRATCH1);
}

pub fn load_i128_from_rbp(e: &mut Emitter, plan: &AllocPlan, val: ValId, disp: i32) {
    e.load_mem(MemSize::B8, SCRATCH0, crate::enc::RBP, disp);
    e.load_mem(MemSize::B8, SCRATCH1, crate::enc::RBP, disp + 8);
    store_i128_pair(e, plan, val, SCRATCH0, SCRATCH1);
}

pub fn lower_i128_const(e: &mut Emitter, plan: &AllocPlan, dst: ValId, value: i128) {
    let bits = value as u128;
    e.mov_imm64(SCRATCH0, bits as u64);
    e.mov_imm64(SCRATCH1, (bits >> 64) as u64);
    store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
}

pub fn lower_i128_load(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    dst: ValId,
    addr: ValId,
    offset: i32,
) {
    let r_addr = val_in_reg(e, plan, folds, addr, SCRATCH2);
    e.load_mem(MemSize::B8, SCRATCH0, r_addr, offset);
    e.load_mem(MemSize::B8, SCRATCH1, r_addr, offset + 8);
    store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
}

pub fn lower_i128_store(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    addr: ValId,
    offset: i32,
    val: ValId,
) {
    let r_addr = val_in_reg(e, plan, folds, addr, SCRATCH2);
    load_i128_pair(e, plan, val, SCRATCH0, SCRATCH1);
    e.store_mem(MemSize::B8, r_addr, offset, SCRATCH0);
    e.store_mem(MemSize::B8, r_addr, offset + 8, SCRATCH1);
}

fn neg128_with_zero(e: &mut Emitter, lo: Reg, hi: Reg, zero: Reg) {
    e.not_reg(Width::W64, lo);
    e.not_reg(Width::W64, hi);
    e.add_imm(Width::W64, lo, 1);
    e.adc_reg(Width::W64, hi, zero);
}

/// Push an even list of GPRs so `RSP` stays 16-byte aligned; returns byte delta.
fn push_regs(e: &mut Emitter, regs: &[Reg]) -> u32 {
    debug_assert_eq!(regs.len() % 2, 0, "keep RSP 16-byte aligned");
    for &r in regs {
        e.push(r);
    }
    (regs.len() as u32) * 8
}

fn pop_regs(e: &mut Emitter, regs: &[Reg]) {
    for &r in regs.iter().rev() {
        e.pop(r);
    }
}

/// Compute 256-bit unsigned product of `lhs * rhs` (with frame offsets shifted by `delta`).
/// Saves/restores 6 GPRs; leaves `(r0, r1, r2, r3)` in `(RBX, R12, R13, R14)`.
/// Caller must have already pushed `[RBX, R12, R13, R14, RDX, RCX]`!
fn emit_umul256_in_regs(e: &mut Emitter, plan: &AllocPlan, delta: u32, lhs: ValId, rhs: ValId) {
    let l_off = (stack_off(plan, lhs) + delta) as i32;
    let r_off = (stack_off(plan, rhs) + delta) as i32;

    // p0 = a_lo * b_lo -> (R12:RBX)
    e.load_mem(MemSize::B8, RAX, RSP, l_off);
    e.load_mem(MemSize::B8, R10, RSP, r_off);
    e.mul_reg(Width::W64, R10); // RDX:RAX
    e.mov_reg(Width::W64, RBX, RAX); // r0
    e.mov_reg(Width::W64, R12, RDX); // p0_hi

    // p1 = a_lo * b_hi -> (R13:RAX)
    e.load_mem(MemSize::B8, RAX, RSP, l_off);
    e.load_mem(MemSize::B8, R10, RSP, r_off + 8);
    e.mul_reg(Width::W64, R10); // RDX:RAX
    e.mov_reg(Width::W64, RCX, RAX); // p1_lo
    e.mov_reg(Width::W64, R13, RDX); // p1_hi

    // r1 = p0_hi + p1_lo, carry into R14
    e.xor_reg(Width::W32, R14, R14);
    e.add_reg(Width::W64, R12, RCX);
    e.setcc(Cond::B, R11);
    e.movzx_b(R11, R11);
    e.add_reg(Width::W64, R13, R11);
    e.adc_reg(Width::W64, R14, R14);

    // p2 = a_hi * b_lo -> (RDX:RAX)
    e.load_mem(MemSize::B8, RAX, RSP, l_off + 8);
    e.load_mem(MemSize::B8, R10, RSP, r_off);
    e.mul_reg(Width::W64, R10); // RDX:RAX
    e.add_reg(Width::W64, R12, RAX); // r1 += p2_lo
    e.adc_reg(Width::W64, R13, RDX); // r2 += p2_hi + c2
    e.mov_imm64(R11, 0);
    e.adc_reg(Width::W64, R14, R11); // r3 += c3

    // p3 = a_hi * b_hi -> (RDX:RAX)
    e.load_mem(MemSize::B8, RAX, RSP, l_off + 8);
    e.load_mem(MemSize::B8, R10, RSP, r_off + 8);
    e.mul_reg(Width::W64, R10); // RDX:RAX
    e.add_reg(Width::W64, R13, RAX); // r2 += p3_lo
    e.adc_reg(Width::W64, R14, RDX); // r3 += p3_hi + c4
}

/// Inline unsigned 128-bit divmod loop.
/// Inputs: `n = (R8, R9)`, `d = (RDI, RSI)` (must be nonzero).
/// Outputs: `q = (RBX, R12)`, `r = (R13, R14)`.
/// Clobbers: `RAX, RCX, RDX, R8, R9, R10, R11, R15`.
fn emit_udivmod128_in_regs(e: &mut Emitter, label_seq: &mut u32) {
    let l_loop = fresh_label(label_seq, ".Ludiv128_loop");
    let l_sub = fresh_label(label_seq, ".Ludiv128_sub");
    let l_next = fresh_label(label_seq, ".Ludiv128_next");

    e.xor_reg(Width::W32, RBX, RBX); // q_lo
    e.xor_reg(Width::W32, R12, R12); // q_hi
    e.xor_reg(Width::W32, R13, R13); // r_lo
    e.xor_reg(Width::W32, R14, R14); // r_hi
    e.mov_imm64(RCX, 128);

    e.bind_label(l_loop.clone());
    // top_bit = n_hi >> 63 (RAX)
    e.mov_reg(Width::W64, RAX, R9);
    e.shr_imm(Width::W64, RAX, 63);
    // n = n << 1
    e.mov_reg(Width::W64, R10, R8);
    e.shr_imm(Width::W64, R10, 63);
    e.shl_imm(Width::W64, R9, 1);
    e.or_reg(Width::W64, R9, R10);
    e.shl_imm(Width::W64, R8, 1);

    // r_carry = r_hi >> 63 (R15); r = (r << 1) | top_bit
    e.mov_reg(Width::W64, R15, R14);
    e.shr_imm(Width::W64, R15, 63);
    e.mov_reg(Width::W64, R10, R13);
    e.shr_imm(Width::W64, R10, 63);
    e.shl_imm(Width::W64, R14, 1);
    e.or_reg(Width::W64, R14, R10);
    e.shl_imm(Width::W64, R13, 1);
    e.or_reg(Width::W64, R13, RAX);

    // q = q << 1
    e.mov_reg(Width::W64, R10, RBX);
    e.shr_imm(Width::W64, R10, 63);
    e.shl_imm(Width::W64, R12, 1);
    e.or_reg(Width::W64, R12, R10);
    e.shl_imm(Width::W64, RBX, 1);

    // t = r - d -> (R11:R10)
    e.mov_reg(Width::W64, R10, R13);
    e.mov_reg(Width::W64, R11, R14);
    e.sub_reg(Width::W64, R10, RDI);
    e.sbb_reg(Width::W64, R11, RSI);
    // (r_carry, r) >= d  iff  no borrow (AE) OR r_carry != 0
    e.jcc_label(Cond::Ae, l_sub.clone());
    e.test_reg(Width::W64, R15, R15);
    e.jcc_label(Cond::E, l_next.clone());

    e.bind_label(l_sub);
    e.mov_reg(Width::W64, R13, R10);
    e.mov_reg(Width::W64, R14, R11);
    e.add_imm(Width::W64, RBX, 1);

    e.bind_label(l_next);
    e.sub_imm(Width::W64, RCX, 1);
    e.jcc_label(Cond::Ne, l_loop);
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
            load_i128_pair(e, plan, lhs, SCRATCH0, SCRATCH1);
            let r_off = stack_off(plan, rhs) as i32;
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off);
            e.add_reg(Width::W64, SCRATCH0, SCRATCH2);
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off + 8);
            e.adc_reg(Width::W64, SCRATCH1, SCRATCH2);
            store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
        }
        IntBinOp::Sub => {
            load_i128_pair(e, plan, lhs, SCRATCH0, SCRATCH1);
            let r_off = stack_off(plan, rhs) as i32;
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off);
            e.sub_reg(Width::W64, SCRATCH0, SCRATCH2);
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off + 8);
            e.sbb_reg(Width::W64, SCRATCH1, SCRATCH2);
            store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
        }
        IntBinOp::Mul => {
            let saved = [RBX, R12, R13, R14, RDX, RCX];
            let delta = push_regs(e, &saved);
            emit_umul256_in_regs(e, plan, delta, lhs, rhs);
            store_pair_delta(e, plan, dst, delta, RBX, R12);
            pop_regs(e, &saved);
        }
        IntBinOp::UDiv | IntBinOp::URem => {
            let saved = [RBX, R12, R13, R14, R15, RDI, RSI, RDX, RCX, R8, R9, RAX];
            let delta = push_regs(e, &saved);
            let l_nz = fresh_label(label_seq, ".Ludiv128_nz");
            load_pair_delta(e, plan, rhs, delta, RDI, RSI);
            e.mov_reg(Width::W64, RAX, RDI);
            e.or_reg(Width::W64, RAX, RSI);
            e.jcc_label(Cond::Ne, l_nz.clone());
            emit_trap_call(e, TrapKind::DivisionByZero, 0);
            e.bind_label(l_nz);
            load_pair_delta(e, plan, lhs, delta, R8, R9);
            emit_udivmod128_in_regs(e, label_seq);
            if op == IntBinOp::UDiv {
                store_pair_delta(e, plan, dst, delta, RBX, R12);
            } else {
                store_pair_delta(e, plan, dst, delta, R13, R14);
            }
            pop_regs(e, &saved);
        }
        IntBinOp::SDivFloor | IntBinOp::SRemFloor => {
            let saved = [RBX, R12, R13, R14, R15, RDI, RSI, RDX, RCX, R8, R9, RAX];
            let delta = push_regs(e, &saved);
            let l_nz = fresh_label(label_seq, ".Lsdiv128_nz");
            let l_no_ovf = fresh_label(label_seq, ".Lsdiv128_noovf");
            let l_a_pos = fresh_label(label_seq, ".Lsdiv128_apos");
            let l_b_pos = fresh_label(label_seq, ".Lsdiv128_bpos");
            let l_no_neg_q = fresh_label(label_seq, ".Lsdiv128_nonegq");
            let l_no_neg_r = fresh_label(label_seq, ".Lsdiv128_nonegr");
            let l_no_adj = fresh_label(label_seq, ".Lsdiv128_noadj");
            let l_done = fresh_label(label_seq, ".Lsdiv128_done");

            load_pair_delta(e, plan, rhs, delta, RDI, RSI);
            e.mov_reg(Width::W64, RAX, RDI);
            e.or_reg(Width::W64, RAX, RSI);
            e.jcc_label(Cond::Ne, l_nz.clone());
            emit_trap_call(e, TrapKind::DivisionByZero, 0);
            e.bind_label(l_nz);

            // Check a == i128::MIN && b == -1.
            load_pair_delta(e, plan, lhs, delta, R8, R9);
            e.mov_imm64(RAX, ((i128::MIN as u128) >> 64) as u64);
            e.xor_reg(Width::W64, RAX, R9);
            e.or_reg(Width::W64, RAX, R8);
            e.jcc_label(Cond::Ne, l_no_ovf.clone());
            e.mov_reg(Width::W64, RAX, RDI);
            e.and_reg(Width::W64, RAX, RSI);
            e.add_imm(Width::W64, RAX, 1);
            e.jcc_label(Cond::Ne, l_no_ovf.clone());
            if op == IntBinOp::SDivFloor {
                emit_trap_call(e, TrapKind::StoreOverflow, 0);
            } else {
                e.xor_reg(Width::W32, RAX, RAX);
                store_pair_delta(e, plan, dst, delta, RAX, RAX);
                e.jmp_label(l_done.clone());
            }
            e.bind_label(l_no_ovf);

            // Take absolute values using R15 = 0.
            e.xor_reg(Width::W32, R15, R15);
            e.test_reg(Width::W64, R9, R9);
            e.jcc_label(Cond::Ns, l_a_pos.clone());
            neg128_with_zero(e, R8, R9, R15);
            e.bind_label(l_a_pos);

            e.test_reg(Width::W64, RSI, RSI);
            e.jcc_label(Cond::Ns, l_b_pos.clone());
            neg128_with_zero(e, RDI, RSI, R15);
            e.bind_label(l_b_pos);

            emit_udivmod128_in_regs(e, label_seq);
            // Reload original a_hi -> R8, b_lo -> RDI, b_hi -> RSI.
            let l_off = (stack_off(plan, lhs) + delta) as i32;
            let r_off = (stack_off(plan, rhs) + delta) as i32;
            e.load_mem(MemSize::B8, R8, RSP, l_off + 8);
            e.load_mem(MemSize::B8, RDI, RSP, r_off);
            e.load_mem(MemSize::B8, RSI, RSP, r_off + 8);
            e.xor_reg(Width::W32, R15, R15);

            // q = (a_neg ^ b_neg) ? -uq : uq
            e.mov_reg(Width::W64, RAX, R8);
            e.xor_reg(Width::W64, RAX, RSI);
            e.jcc_label(Cond::Ns, l_no_neg_q.clone());
            neg128_with_zero(e, RBX, R12, R15);
            e.bind_label(l_no_neg_q);

            // r = a_neg ? -ur : ur
            e.test_reg(Width::W64, R8, R8);
            e.jcc_label(Cond::Ns, l_no_neg_r.clone());
            neg128_with_zero(e, R13, R14, R15);
            e.bind_label(l_no_neg_r);

            // Floor adjust if r != 0 && (r_neg != b_neg)
            e.mov_reg(Width::W64, RAX, R13);
            e.or_reg(Width::W64, RAX, R14);
            e.jcc_label(Cond::E, l_no_adj.clone());
            e.mov_reg(Width::W64, RAX, R14);
            e.xor_reg(Width::W64, RAX, RSI);
            e.jcc_label(Cond::Ns, l_no_adj.clone());
            if op == IntBinOp::SDivFloor {
                e.sub_imm(Width::W64, RBX, 1);
                e.sbb_reg(Width::W64, R12, R15);
            } else {
                e.add_reg(Width::W64, R13, RDI);
                e.adc_reg(Width::W64, R14, RSI);
            }
            e.bind_label(l_no_adj);

            if op == IntBinOp::SDivFloor {
                store_pair_delta(e, plan, dst, delta, RBX, R12);
            } else {
                store_pair_delta(e, plan, dst, delta, R13, R14);
            }
            e.bind_label(l_done);
            pop_regs(e, &saved);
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
            load_i128_pair(e, plan, lhs, SCRATCH0, SCRATCH1);
            let r_off = stack_off(plan, rhs) as i32;
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off);
            e.add_reg(Width::W64, SCRATCH0, SCRATCH2);
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off + 8);
            e.adc_reg(Width::W64, SCRATCH1, SCRATCH2);
            let cond = if op == IntOvfOp::SAddOvf {
                Cond::O
            } else {
                Cond::B
            };
            e.setcc(cond, SCRATCH2);
            e.movzx_b(SCRATCH2, SCRATCH2);
            store_i128_pair(e, plan, res_val, SCRATCH0, SCRATCH1);
            store_val(e, plan, ovf_val, SCRATCH2);
        }
        IntOvfOp::SSubOvf | IntOvfOp::USubOvf => {
            load_i128_pair(e, plan, lhs, SCRATCH0, SCRATCH1);
            let r_off = stack_off(plan, rhs) as i32;
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off);
            e.sub_reg(Width::W64, SCRATCH0, SCRATCH2);
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off + 8);
            e.sbb_reg(Width::W64, SCRATCH1, SCRATCH2);
            let cond = if op == IntOvfOp::SSubOvf {
                Cond::O
            } else {
                Cond::B
            };
            e.setcc(cond, SCRATCH2);
            e.movzx_b(SCRATCH2, SCRATCH2);
            store_i128_pair(e, plan, res_val, SCRATCH0, SCRATCH1);
            store_val(e, plan, ovf_val, SCRATCH2);
        }
        IntOvfOp::UMulOvf | IntOvfOp::SMulOvf => {
            let saved = [RBX, R12, R13, R14, RDX, RCX];
            let delta = push_regs(e, &saved);
            emit_umul256_in_regs(e, plan, delta, lhs, rhs);
            if op == IntOvfOp::SMulOvf {
                let l_off = (stack_off(plan, lhs) + delta) as i32;
                let r_off = (stack_off(plan, rhs) + delta) as i32;
                // mask = a_hi >>s 63; s_hi -= (b & mask)
                e.load_mem(MemSize::B8, RAX, RSP, l_off + 8);
                e.sar_imm(Width::W64, RAX, 63);
                e.load_mem(MemSize::B8, R10, RSP, r_off);
                e.load_mem(MemSize::B8, R11, RSP, r_off + 8);
                e.and_reg(Width::W64, R10, RAX);
                e.and_reg(Width::W64, R11, RAX);
                e.sub_reg(Width::W64, R13, R10);
                e.sbb_reg(Width::W64, R14, R11);

                // mask = b_hi >>s 63; s_hi -= (a & mask)
                e.load_mem(MemSize::B8, RAX, RSP, r_off + 8);
                e.sar_imm(Width::W64, RAX, 63);
                e.load_mem(MemSize::B8, R10, RSP, l_off);
                e.load_mem(MemSize::B8, R11, RSP, l_off + 8);
                e.and_reg(Width::W64, R10, RAX);
                e.and_reg(Width::W64, R11, RAX);
                e.sub_reg(Width::W64, R13, R10);
                e.sbb_reg(Width::W64, R14, R11);

                // sign = r_hi >>s 63
                e.mov_reg(Width::W64, RAX, R12);
                e.sar_imm(Width::W64, RAX, 63);
                e.xor_reg(Width::W64, R13, RAX);
                e.xor_reg(Width::W64, R14, RAX);
            }
            e.or_reg(Width::W64, R13, R14);
            e.setcc(Cond::Ne, R10);
            e.movzx_b(R10, R10);
            store_pair_delta(e, plan, res_val, delta, RBX, R12);
            // Save overflow byte to RAX before popping (avoid clobbering ovf_val's register!)
            e.mov_reg(Width::W64, RAX, R10);
            pop_regs(e, &saved);
            store_val(e, plan, ovf_val, RAX);
        }
    }
}

pub fn lower_i128_int_sat(
    e: &mut Emitter,
    plan: &AllocPlan,
    op: IntSatOp,
    dst: ValId,
    lhs: ValId,
    rhs: ValId,
) {
    let saved = [RBX, RCX, R12, R13];
    let delta = push_regs(e, &saved);
    load_pair_delta(e, plan, lhs, delta, RAX, R10);
    let r_off = (stack_off(plan, rhs) + delta) as i32;
    match op {
        IntSatOp::SAddSat | IntSatOp::SSubSat => {
            // sign = lhs_hi >>s 63; clamp_lo = !sign; clamp_hi = i64::MAX ^ sign
            e.mov_reg(Width::W64, RCX, R10);
            e.sar_imm(Width::W64, RCX, 63);
            e.load_mem(MemSize::B8, R11, RSP, r_off);
            if op == IntSatOp::SAddSat {
                e.add_reg(Width::W64, RAX, R11);
                e.load_mem(MemSize::B8, R11, RSP, r_off + 8);
                e.adc_reg(Width::W64, R10, R11);
            } else {
                e.sub_reg(Width::W64, RAX, R11);
                e.load_mem(MemSize::B8, R11, RSP, r_off + 8);
                e.sbb_reg(Width::W64, R10, R11);
            }
            // Note: preserve OF flag across clamp materialization!
            e.mov_reg(Width::W64, RBX, RCX);
            e.not_reg(Width::W64, RBX); // clamp_lo (NOT does not touch flags)
            // Save OF with seto first, then compute clamp_hi = i64::MIN ^ (!sign):
            //   sign =  0 -> RBX = -1 -> clamp_hi = i64::MAX
            //   sign = -1 -> RBX =  0 -> clamp_hi = i64::MIN
            e.setcc(Cond::O, R11);
            e.movzx_b(R11, R11);
            e.mov_imm64(RCX, i64::MIN as u64);
            e.xor_reg(Width::W64, RCX, RBX);
            e.test_reg(Width::W32, R11, R11);
            e.cmovcc(Width::W64, Cond::Ne, RAX, RBX);
            e.cmovcc(Width::W64, Cond::Ne, R10, RCX);
        }
        IntSatOp::UAddSat => {
            e.load_mem(MemSize::B8, R11, RSP, r_off);
            e.add_reg(Width::W64, RAX, R11);
            e.load_mem(MemSize::B8, R11, RSP, r_off + 8);
            e.adc_reg(Width::W64, R10, R11);
            e.mov_imm64(RBX, u64::MAX);
            e.cmovcc(Width::W64, Cond::B, RAX, RBX);
            e.cmovcc(Width::W64, Cond::B, R10, RBX);
        }
        IntSatOp::USubSat => {
            e.load_mem(MemSize::B8, R11, RSP, r_off);
            e.sub_reg(Width::W64, RAX, R11);
            e.load_mem(MemSize::B8, R11, RSP, r_off + 8);
            e.sbb_reg(Width::W64, R10, R11);
            // Save borrow (CF) before zeroing RBX (xor clobbers CF).
            e.setcc(Cond::B, R11);
            e.movzx_b(R11, R11);
            e.xor_reg(Width::W32, RBX, RBX);
            e.test_reg(Width::W32, R11, R11);
            e.cmovcc(Width::W64, Cond::Ne, RAX, RBX);
            e.cmovcc(Width::W64, Cond::Ne, R10, RBX);
        }
    }
    store_pair_delta(e, plan, dst, delta, RAX, R10);
    pop_regs(e, &saved);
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
    match op {
        BitOp::And | BitOp::Or | BitOp::Xor => {
            load_i128_pair(e, plan, lhs, SCRATCH0, SCRATCH1);
            let r_off = stack_off(plan, rhs) as i32;
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off);
            match op {
                BitOp::And => e.and_reg(Width::W64, SCRATCH0, SCRATCH2),
                BitOp::Or => e.or_reg(Width::W64, SCRATCH0, SCRATCH2),
                BitOp::Xor => e.xor_reg(Width::W64, SCRATCH0, SCRATCH2),
                _ => unreachable!(),
            }
            e.load_mem(MemSize::B8, SCRATCH2, RSP, r_off + 8);
            match op {
                BitOp::And => e.and_reg(Width::W64, SCRATCH1, SCRATCH2),
                BitOp::Or => e.or_reg(Width::W64, SCRATCH1, SCRATCH2),
                BitOp::Xor => e.xor_reg(Width::W64, SCRATCH1, SCRATCH2),
                _ => unreachable!(),
            }
            store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
        }
        BitOp::Shl | BitOp::LShr | BitOp::AShr => {
            let saved = [RBX, RCX];
            let delta = push_regs(e, &saved);
            let l_done = fresh_label(label_seq, ".Lsh128_done");
            let l_ge64 = fresh_label(label_seq, ".Lsh128_ge64");

            load_pair_delta(e, plan, lhs, delta, RAX, R10);
            let r_off = (stack_off(plan, rhs) + delta) as i32;
            e.load_mem(MemSize::B8, RCX, RSP, r_off);
            e.and_imm8(Width::W64, RCX, 127);
            e.test_reg(Width::W64, RCX, RCX);
            e.jcc_label(Cond::E, l_done.clone());
            e.cmp_imm(Width::W64, RCX, 64);
            e.jcc_label(Cond::Ae, l_ge64.clone());

            // 1 <= s < 64
            e.mov_imm64(RBX, 64);
            e.sub_reg(Width::W64, RBX, RCX); // inv_s = 64 - s
            match op {
                BitOp::Shl => {
                    e.shl_cl(Width::W64, R10);
                    e.mov_reg(Width::W64, R11, RAX);
                    e.shl_cl(Width::W64, RAX);
                    e.mov_reg(Width::W64, RCX, RBX);
                    e.shr_cl(Width::W64, R11);
                    e.or_reg(Width::W64, R10, R11);
                }
                BitOp::LShr | BitOp::AShr => {
                    e.shr_cl(Width::W64, RAX);
                    e.mov_reg(Width::W64, R11, R10);
                    if op == BitOp::LShr {
                        e.shr_cl(Width::W64, R10);
                    } else {
                        e.sar_cl(Width::W64, R10);
                    }
                    e.mov_reg(Width::W64, RCX, RBX);
                    e.shl_cl(Width::W64, R11);
                    e.or_reg(Width::W64, RAX, R11);
                }
                _ => unreachable!(),
            }
            e.jmp_label(l_done.clone());

            // 64 <= s < 128
            e.bind_label(l_ge64);
            e.sub_imm(Width::W64, RCX, 64);
            match op {
                BitOp::Shl => {
                    e.mov_reg(Width::W64, R10, RAX);
                    e.shl_cl(Width::W64, R10);
                    e.xor_reg(Width::W32, RAX, RAX);
                }
                BitOp::LShr => {
                    e.mov_reg(Width::W64, RAX, R10);
                    e.shr_cl(Width::W64, RAX);
                    e.xor_reg(Width::W32, R10, R10);
                }
                BitOp::AShr => {
                    e.mov_reg(Width::W64, RAX, R10);
                    e.sar_cl(Width::W64, RAX);
                    e.sar_imm(Width::W64, R10, 63);
                }
                _ => unreachable!(),
            }
            e.bind_label(l_done);
            store_pair_delta(e, plan, dst, delta, RAX, R10);
            pop_regs(e, &saved);
        }
    }
}

pub fn lower_i128_bitnot(e: &mut Emitter, plan: &AllocPlan, dst: ValId, src: ValId) {
    load_i128_pair(e, plan, src, SCRATCH0, SCRATCH1);
    e.not_reg(Width::W64, SCRATCH0);
    e.not_reg(Width::W64, SCRATCH1);
    store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
}

pub fn lower_i128_cmp(
    e: &mut Emitter,
    plan: &AllocPlan,
    op: CmpOp,
    dst: ValId,
    lhs: ValId,
    rhs: ValId,
) {
    let saved = [RBX, RCX, R12, R13];
    let delta = push_regs(e, &saved);
    load_pair_delta(e, plan, lhs, delta, RAX, R10);
    load_pair_delta(e, plan, rhs, delta, RBX, RCX);
    match op {
        CmpOp::Eq | CmpOp::Ne => {
            e.xor_reg(Width::W64, RAX, RBX);
            e.xor_reg(Width::W64, R10, RCX);
            e.or_reg(Width::W64, RAX, R10);
            e.setcc(if op == CmpOp::Eq { Cond::E } else { Cond::Ne }, RAX);
            e.movzx_b(RAX, RAX);
        }
        _ => {
            let (hi_cond, lo_cond) = match op {
                CmpOp::SLt => (Cond::L, Cond::B),
                CmpOp::SLe => (Cond::L, Cond::Be),
                CmpOp::SGt => (Cond::G, Cond::A),
                CmpOp::SGe => (Cond::G, Cond::Ae),
                CmpOp::ULt => (Cond::B, Cond::B),
                CmpOp::ULe => (Cond::B, Cond::Be),
                CmpOp::UGt => (Cond::A, Cond::A),
                CmpOp::UGe => (Cond::A, Cond::Ae),
                _ => unreachable!(),
            };
            e.cmp_reg(Width::W64, R10, RCX);
            e.setcc(hi_cond, R10);
            e.setcc(Cond::E, R11);
            e.cmp_reg(Width::W64, RAX, RBX);
            e.setcc(lo_cond, RAX);
            e.movzx_b(R10, R10);
            e.movzx_b(R11, R11);
            e.movzx_b(RAX, RAX);
            e.and_reg(Width::W32, RAX, R11);
            e.or_reg(Width::W32, RAX, R10);
        }
    }
    pop_regs(e, &saved);
    store_val(e, plan, dst, RAX);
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
    let saved = [RBX, RCX, R12, R13];
    let delta = push_regs(e, &saved);
    // Load condition carefully before offsetting: if cond is in a stack slot, adjust by delta.
    let cond_reg = match folds.slot_load_alias.get(&cond).copied() {
        Some(r) => r,
        None => match plan.val_locs[&cond] {
            ValLoc::Reg(r) => r,
            ValLoc::Stack(off) => {
                e.load_mem(MemSize::B8, R11, RSP, (off + delta) as i32);
                R11
            }
        },
    };
    e.movzx_b(R11, cond_reg);
    load_pair_delta(e, plan, when_true, delta, RAX, R10);
    load_pair_delta(e, plan, when_false, delta, RBX, RCX);
    e.test_reg(Width::W32, R11, R11);
    e.cmovcc(Width::W64, Cond::E, RAX, RBX);
    e.cmovcc(Width::W64, Cond::E, R10, RCX);
    store_pair_delta(e, plan, dst, delta, RAX, R10);
    pop_regs(e, &saved);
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
            load_val(e, plan, folds, src, SCRATCH0);
            sign_extend_to_64(e, src_ty, SCRATCH0);
            e.mov_reg(Width::W64, SCRATCH1, SCRATCH0);
            e.sar_imm(Width::W64, SCRATCH1, 63);
            store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
        }
        ConvertOp::ZExt if dst_ty == Ty::I128 => {
            load_val(e, plan, folds, src, SCRATCH0);
            zero_extend_to_64(e, src_ty, SCRATCH0);
            e.xor_reg(Width::W32, SCRATCH1, SCRATCH1);
            store_i128_pair(e, plan, dst, SCRATCH0, SCRATCH1);
        }
        ConvertOp::Trunc if src_ty == Ty::I128 => {
            let off = stack_off(plan, src);
            e.load_mem(MemSize::B8, SCRATCH0, RSP, off as i32);
            match dst_ty {
                Ty::I8 => e.movzx_b(SCRATCH0, SCRATCH0),
                Ty::I16 => e.movzx_w(SCRATCH0, SCRATCH0),
                Ty::I32 => e.mov_reg(Width::W32, SCRATCH0, SCRATCH0),
                Ty::I64 => {}
                other => {
                    return Err(unsupported(
                        "convert",
                        format!("invalid i128 trunc target `{other:?}`"),
                    ));
                }
            }
            store_val(e, plan, dst, SCRATCH0);
        }
        ConvertOp::UIntToFloat if src_ty == Ty::I128 => {
            let fp = if dst_ty == Ty::F32 {
                FpWidth::F32
            } else {
                FpWidth::F64
            };
            let saved = [RBX, RCX];
            let delta = push_regs(e, &saved);
            load_pair_delta(e, plan, src, delta, RAX, R10);
            emit_u128_to_fp(e, label_seq, fp);
            e.mov_xmm_to_gpr(fp, RAX, FP_SCRATCH0);
            pop_regs(e, &saved);
            let r_dst = dest_reg_or(plan, dst, SCRATCH0);
            if r_dst != RAX {
                e.mov_reg(Width::W64, r_dst, RAX);
            }
            store_if_spilled(e, plan, dst, r_dst);
        }
        ConvertOp::SIntToFloat if src_ty == Ty::I128 => {
            let fp = if dst_ty == Ty::F32 {
                FpWidth::F32
            } else {
                FpWidth::F64
            };
            let saved = [RBX, RCX];
            let delta = push_regs(e, &saved);
            let l_pos = fresh_label(label_seq, ".Li128tof_pos");
            let l_done = fresh_label(label_seq, ".Li128tof_done");
            load_pair_delta(e, plan, src, delta, RAX, R10);
            e.test_reg(Width::W64, R10, R10);
            e.jcc_label(Cond::Ns, l_pos.clone());
            e.xor_reg(Width::W32, RBX, RBX);
            neg128_with_zero(e, RAX, R10, RBX);
            emit_u128_to_fp(e, label_seq, fp);
            e.mov_xmm_to_gpr(fp, RAX, FP_SCRATCH0);
            let sign_bit = if fp == FpWidth::F32 {
                0x8000_0000u64
            } else {
                0x8000_0000_0000_0000u64
            };
            e.mov_imm64(R10, sign_bit);
            e.xor_reg(Width::W64, RAX, R10);
            e.jmp_label(l_done.clone());
            e.bind_label(l_pos);
            emit_u128_to_fp(e, label_seq, fp);
            e.mov_xmm_to_gpr(fp, RAX, FP_SCRATCH0);
            e.bind_label(l_done);
            pop_regs(e, &saved);
            let r_dst = dest_reg_or(plan, dst, SCRATCH0);
            if r_dst != RAX {
                e.mov_reg(Width::W64, r_dst, RAX);
            }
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

/// Exact unsigned `u64` in `RAX` -> `FP_SCRATCH0` (`fp`), clobbers `R10, R11, RAX`.
fn emit_u64_to_fp(e: &mut Emitter, label_seq: &mut u32, fp: FpWidth) {
    let l_small = fresh_label(label_seq, ".Lu64tof_s");
    let l_done = fresh_label(label_seq, ".Lu64tof_d");
    e.test_reg(Width::W64, RAX, RAX);
    e.jcc_label(Cond::Ns, l_small.clone());
    // Shift right 1 with sticky bit, convert signed, then double!
    e.mov_reg(Width::W64, R10, RAX);
    e.shr_imm(Width::W64, R10, 1);
    e.and_imm8(Width::W64, RAX, 1);
    e.or_reg(Width::W64, R10, RAX);
    e.cvtsi2fp_i64(fp, FP_SCRATCH0, R10);
    e.fadd(fp, FP_SCRATCH0, FP_SCRATCH0);
    e.jmp_label(l_done.clone());
    e.bind_label(l_small);
    e.cvtsi2fp_i64(fp, FP_SCRATCH0, RAX);
    e.bind_label(l_done);
}

/// Convert unsigned `(lo: RAX, hi: R10)` to `FP_SCRATCH0` (`f32` or `f64`) with exact IEEE rounding.
/// Uses `RBX, RCX, R11` as temporaries.
fn emit_u128_to_fp(e: &mut Emitter, label_seq: &mut u32, fp: FpWidth) {
    let l_small = fresh_label(label_seq, ".Lu128tof_small");
    let l_sh = fresh_label(label_seq, ".Lu128tof_sh");
    let l_done = fresh_label(label_seq, ".Lu128tof_done");

    e.test_reg(Width::W64, R10, R10);
    e.jcc_label(Cond::E, l_small.clone());

    e.xor_reg(Width::W32, RCX, RCX); // shift count k
    e.bind_label(l_sh.clone());
    e.mov_reg(Width::W64, RBX, RAX);
    e.and_imm8(Width::W64, RBX, 1); // sticky
    e.shr_imm(Width::W64, RAX, 1);
    e.mov_reg(Width::W64, R11, R10);
    e.shl_imm(Width::W64, R11, 63);
    e.or_reg(Width::W64, RAX, R11);
    e.or_reg(Width::W64, RAX, RBX);
    e.shr_imm(Width::W64, R10, 1);
    e.add_imm(Width::W64, RCX, 1);
    e.test_reg(Width::W64, R10, R10);
    e.jcc_label(Cond::Ne, l_sh);

    // RAX is >= 2^63 with sticky in bit 0; convert to fp and multiply by exact 2^k.
    emit_u64_to_fp(e, label_seq, fp);
    if fp == FpWidth::F32 {
        e.add_imm(Width::W64, RCX, 127);
        e.shl_imm(Width::W64, RCX, 23);
    } else {
        e.add_imm(Width::W64, RCX, 1023);
        e.shl_imm(Width::W64, RCX, 52);
    }
    e.mov_gpr_to_xmm(fp, FP_SCRATCH1, RCX);
    e.fmul(fp, FP_SCRATCH0, FP_SCRATCH1);
    e.jmp_label(l_done.clone());

    e.bind_label(l_small);
    emit_u64_to_fp(e, label_seq, fp);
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
    let saved = [RBX, RCX, R12, R13];
    let delta = push_regs(e, &saved);

    let l_trap = fresh_label(label_seq, ".Lftoi128_trap");
    let l_fin = fresh_label(label_seq, ".Lftoi128_fin");
    let l_lo_ok = fresh_label(label_seq, ".Lftoi128_look");
    let l_hi_ok = fresh_label(label_seq, ".Lftoi128_hiok");
    let l_small = fresh_label(label_seq, ".Lftoi128_small");
    let l_done = fresh_label(label_seq, ".Lftoi128_done");
    let l_pos_out = fresh_label(label_seq, ".Lftoi128_pos");

    let src_reg = match folds.slot_load_alias.get(&src).copied() {
        Some(r) => r,
        None => match plan.val_locs[&src] {
            ValLoc::Reg(r) => r,
            ValLoc::Stack(off) => {
                e.load_mem(MemSize::B8, RAX, RSP, (off + delta) as i32);
                RAX
            }
        },
    };
    if src_ty == Ty::F32 {
        e.mov_gpr_to_xmm(FpWidth::F32, FP_SCRATCH0, src_reg);
        e.cvtss2sd(FP_SCRATCH0, FP_SCRATCH0);
    } else {
        e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH0, src_reg);
    }

    // Reject NaN and +/-Inf.
    e.mov_xmm_to_gpr(FpWidth::F64, RAX, FP_SCRATCH0);
    e.mov_imm64(R10, 0x7ff0_0000_0000_0000);
    e.mov_reg(Width::W64, R11, RAX);
    e.and_reg(Width::W64, R11, R10);
    e.cmp_reg(Width::W64, R11, R10);
    e.jcc_label(Cond::Ne, l_fin.clone());
    e.bind_label(l_trap.clone());
    emit_trap_call(e, TrapKind::ConversionFailed, 0);

    e.bind_label(l_fin);
    let rimm = match mode {
        RoundingMode::HalfEven => RoundImm::NearestEven,
        RoundingMode::Floor => RoundImm::Floor,
        RoundingMode::Ceil => RoundImm::Ceil,
        RoundingMode::Trunc => RoundImm::Trunc,
    };
    e.roundsd(FP_SCRATCH0, FP_SCRATCH0, rimm);

    if signed {
        let min_f = (-170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64).to_bits();
        let max_excl = 170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64.to_bits();
        e.mov_imm64(R10, min_f);
        e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R10);
        e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
        e.jcc_label(Cond::Ae, l_lo_ok.clone());
        e.jmp_label(l_trap.clone());
        e.bind_label(l_lo_ok);
        e.mov_imm64(R10, max_excl);
        e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R10);
        e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
        e.jcc_label(Cond::B, l_hi_ok.clone());
        e.jmp_label(l_trap);
    } else {
        e.xor_reg(Width::W32, R10, R10);
        e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R10);
        e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
        e.jcc_label(Cond::Ae, l_lo_ok.clone());
        e.jmp_label(l_trap.clone());
        e.bind_label(l_lo_ok);
        let max_excl = 340_282_366_920_938_463_463_374_607_431_768_211_456.0_f64.to_bits();
        e.mov_imm64(R10, max_excl);
        e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R10);
        e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
        e.jcc_label(Cond::B, l_hi_ok.clone());
        e.jmp_label(l_trap);
    }

    e.bind_label(l_hi_ok);
    e.mov_xmm_to_gpr(FpWidth::F64, RBX, FP_SCRATCH0);
    if signed {
        e.mov_imm64(R10, 0x7fff_ffff_ffff_ffff);
        e.mov_reg(Width::W64, R11, RBX);
        e.and_reg(Width::W64, R11, R10);
        e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH0, R11);
        e.shr_imm(Width::W64, RBX, 63); // 1 if negative
    } else {
        e.xor_reg(Width::W32, RBX, RBX);
    }

    // Convert |r| in FP_SCRATCH0 into unsigned (hi: R10, lo: RAX).
    let two_64 = (18_446_744_073_709_551_616.0_f64).to_bits();
    let two_63 = (9_223_372_036_854_775_808.0_f64).to_bits();
    let inv_two_64 = (5.421_010_862_427_522_170_037_264_004_349_7e-20_f64).to_bits();

    // Helper inline: unsigned f64 -> u64 (handles >= 2^63 via subtract 2^63 + flip MSB).
    e.mov_imm64(RCX, two_64);
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, RCX);
    e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
    e.jcc_label(Cond::B, l_small.clone());

    // |r| >= 2^64:
    // Save |r| in R12 (untouched by emit_f64_to_u64_inline / emit_u64_to_fp).
    e.mov_xmm_to_gpr(FpWidth::F64, R12, FP_SCRATCH0);
    e.mov_imm64(R10, inv_two_64);
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R10);
    e.fmul(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
    emit_f64_to_u64_inline(e, label_seq, two_63, R13); // hi in R13
    // Reconstruct lo = u64(|r| - f64(hi) * 2^64)
    e.mov_reg(Width::W64, RAX, R13);
    emit_u64_to_fp(e, label_seq, FpWidth::F64); // f64(hi) in FP_SCRATCH0
    e.mov_imm64(R10, two_64);
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R10);
    e.fmul(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1); // hi * 2^64
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R12); // |r|
    e.fsub(FpWidth::F64, FP_SCRATCH1, FP_SCRATCH0); // |r| - hi*2^64
    e.mov_xmm_to_gpr(FpWidth::F64, RAX, FP_SCRATCH1);
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH0, RAX);
    emit_f64_to_u64_inline(e, label_seq, two_63, RAX); // lo in RAX
    e.mov_reg(Width::W64, R10, R13); // hi in R10
    e.jmp_label(l_done.clone());

    e.bind_label(l_small);
    emit_f64_to_u64_inline(e, label_seq, two_63, RAX);
    e.xor_reg(Width::W32, R10, R10);

    e.bind_label(l_done);
    e.test_reg(Width::W64, RBX, RBX);
    e.jcc_label(Cond::E, l_pos_out.clone());
    e.xor_reg(Width::W32, RBX, RBX);
    neg128_with_zero(e, RAX, R10, RBX);
    e.bind_label(l_pos_out);
    store_pair_delta(e, plan, dst, delta, RAX, R10);
    pop_regs(e, &saved);
}

/// Convert non-negative `f64` in `FP_SCRATCH0` (already verified in `[0, 2^64)`) to `u64` in `dst`.
/// Clobbers `R11` and `FP_SCRATCH1`.
fn emit_f64_to_u64_inline(e: &mut Emitter, label_seq: &mut u32, two_63: u64, dst: Reg) {
    let l_small = fresh_label(label_seq, ".Lf2u64_s");
    let l_done = fresh_label(label_seq, ".Lf2u64_d");
    e.mov_imm64(R11, two_63);
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, R11);
    e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
    e.jcc_label(Cond::B, l_small.clone());
    e.fsub(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
    e.cvttsd2si_i64(dst, FP_SCRATCH0);
    e.mov_imm64(R11, 0x8000_0000_0000_0000);
    e.xor_reg(Width::W64, dst, R11);
    e.jmp_label(l_done.clone());
    e.bind_label(l_small);
    e.cvttsd2si_i64(dst, FP_SCRATCH0);
    e.bind_label(l_done);
}
