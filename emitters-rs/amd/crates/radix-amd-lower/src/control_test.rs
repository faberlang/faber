//! Wave-model execution and allocation tests for structured control lowering.
use crate::lower::lower;
use radix_amd::ir::{self, AddressSpace, Arithmetic, Kernel, MemoryEffect, Op, Terminator};
use radix_amd::reg::{Access, Bank, PReg, Register, Special};
use radix_amd::regalloc::allocate;
use radix_amd::verify_phys;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access as KirAccess;
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use std::collections::HashMap;

fn build_kernel(f: impl FnOnce(&mut KernelBuilder)) -> Program {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    f(&mut k);
    let mut p = ProgramBuilder::new("control_test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.build()
}

fn as_scalar(reg: Register) -> Option<usize> {
    match reg {
        Register::Physical(PReg::General {
            bank: Bank::Scalar,
            index,
            ..
        }) => Some(index as usize),
        _ => None,
    }
}

fn as_vector(reg: Register) -> Option<usize> {
    match reg {
        Register::Physical(PReg::General {
            bank: Bank::Vector,
            index,
            ..
        }) => Some(index as usize),
        _ => None,
    }
}

/// Execute a physical `radix_amd` kernel under a 64-lane wave model.
/// Each buffer is a `Vec<u32>` (32-bit words, e.g. `f32::to_bits`).
fn run_wave64(kernel: &Kernel, buffers: &mut [Vec<u32>], initial_exec: u64) {
    let mut sgprs = [0u64; 128];
    let mut vgprs = [[0u32; 64]; 256];
    let mut exec = initial_exec;
    let mut scc = false;

    let block_map: HashMap<ir::BlockId, usize> = kernel
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    let read_scalar = |reg: Register, sgprs: &[u64; 128], exec: u64| -> u64 {
        if let Some(n) = as_scalar(reg) {
            sgprs[n]
        } else if reg == Register::Physical(PReg::Special(Special::Exec)) {
            exec
        } else if let Register::Literal(v) = reg {
            v as u64
        } else {
            panic!("unexpected scalar read: {reg:?}");
        }
    };
    let read_scalar64 = |reg: Register, sgprs: &[u64; 128], exec: u64| -> u64 {
        if let Some(n) = as_scalar(reg) {
            (sgprs[n] & 0xffff_ffff) | ((sgprs[n + 1] & 0xffff_ffff) << 32)
        } else if reg == Register::Physical(PReg::Special(Special::Exec)) {
            exec
        } else {
            panic!("unexpected scalar64 read: {reg:?}");
        }
    };
    let write_scalar = |reg: Register, val: u64, sgprs: &mut [u64; 128], exec: &mut u64| {
        if let Some(n) = as_scalar(reg) {
            sgprs[n] = val;
        } else if reg == Register::Physical(PReg::Special(Special::Exec)) {
            *exec = val;
        } else {
            panic!("unexpected scalar write: {reg:?}");
        }
    };
    let write_scalar64 = |reg: Register, val: u64, sgprs: &mut [u64; 128], exec: &mut u64| {
        if let Some(n) = as_scalar(reg) {
            sgprs[n] = val & 0xffff_ffff;
            sgprs[n + 1] = val >> 32;
        } else if reg == Register::Physical(PReg::Special(Special::Exec)) {
            *exec = val;
        } else {
            panic!("unexpected scalar64 write: {reg:?}");
        }
    };
    let read_lane =
        |reg: Register, lane: usize, sgprs: &[u64; 128], vgprs: &[[u32; 64]; 256]| -> u32 {
            if let Some(n) = as_vector(reg) {
                vgprs[n][lane]
            } else if let Some(n) = as_scalar(reg) {
                sgprs[n] as u32
            } else if let Register::Literal(v) = reg {
                v as u32
            } else {
                panic!("unexpected lane read: {reg:?}");
            }
        };
    let read_lane64 =
        |reg: Register, lane: usize, sgprs: &[u64; 128], vgprs: &[[u32; 64]; 256]| -> u64 {
            if let Some(n) = as_vector(reg) {
                u64::from(vgprs[n][lane]) | (u64::from(vgprs[n + 1][lane]) << 32)
            } else if let Some(n) = as_scalar(reg) {
                (sgprs[n] & 0xffff_ffff) | ((sgprs[n + 1] & 0xffff_ffff) << 32)
            } else {
                panic!("unexpected lane64 read: {reg:?}");
            }
        };

    let mut pc = 0usize;
    let mut steps = 0usize;
    loop {
        steps += 1;
        assert!(steps < 10_000, "infinite loop in wave model");
        let block = &kernel.blocks[pc];
        for inst in &block.instructions {
            match &inst.op {
                Op::KernargPointer { offset } => {
                    let buf_idx = (*offset / 8) as u64;
                    write_scalar64(inst.operands[0].reg, buf_idx << 32, &mut sgprs, &mut exec);
                }
                Op::Constant(bits) => {
                    let dst = &inst.operands[0];
                    match dst.ty {
                        radix_amd::reg::Type::LaneMask { .. } => {
                            write_scalar64(dst.reg, *bits, &mut sgprs, &mut exec);
                        }
                        radix_amd::reg::Type::Reg {
                            bank: Bank::Scalar,
                            width: 1,
                        } => {
                            write_scalar(dst.reg, *bits, &mut sgprs, &mut exec);
                        }
                        radix_amd::reg::Type::Reg {
                            bank: Bank::Vector,
                            width: 1,
                        } => {
                            let v = as_vector(dst.reg).unwrap();
                            for lane in 0..64 {
                                if (exec >> lane) & 1 == 1 {
                                    vgprs[v][lane] = *bits as u32;
                                }
                            }
                        }
                        radix_amd::reg::Type::Reg {
                            bank: Bank::Vector,
                            width: 2,
                        } => {
                            let v = as_vector(dst.reg).unwrap();
                            for lane in 0..64 {
                                if (exec >> lane) & 1 == 1 {
                                    vgprs[v][lane] = *bits as u32;
                                    vgprs[v + 1][lane] = (*bits >> 32) as u32;
                                }
                            }
                        }
                        other => panic!("unexpected constant type: {other:?}"),
                    }
                }
                Op::ThreadIdX => {
                    let v = as_vector(inst.operands[0].reg).unwrap();
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            vgprs[v][lane] = lane as u32;
                        }
                    }
                }
                Op::GroupIdX => {
                    let v = as_vector(inst.operands[0].reg).unwrap();
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            vgprs[v][lane] = 0;
                        }
                    }
                }
                Op::ZeroExtend32 => {
                    let dst = as_vector(inst.operands[0].reg).unwrap();
                    let src = inst.operands[1].reg;
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            vgprs[dst][lane] = read_lane(src, lane, &sgprs, &vgprs);
                            vgprs[dst + 1][lane] = 0;
                        }
                    }
                }
                Op::GlobalAddress => {
                    let dst = as_vector(inst.operands[0].reg).unwrap();
                    let base = read_scalar64(inst.operands[1].reg, &sgprs, exec);
                    let off_reg = inst.operands[2].reg;
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            let off = read_lane64(off_reg, lane, &sgprs, &vgprs);
                            let addr = base + off;
                            vgprs[dst][lane] = addr as u32;
                            vgprs[dst + 1][lane] = (addr >> 32) as u32;
                        }
                    }
                }
                Op::VMov => {
                    let dst = as_vector(inst.operands[0].reg).unwrap();
                    let src = inst.operands[1].reg;
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            vgprs[dst][lane] = read_lane(src, lane, &sgprs, &vgprs);
                        }
                    }
                }
                Op::SaveExec => {
                    write_scalar64(inst.operands[0].reg, exec, &mut sgprs, &mut exec);
                }
                Op::RestoreExec => {
                    exec = read_scalar64(inst.operands[0].reg, &sgprs, exec);
                }
                Op::MaskAnd => {
                    let a = read_scalar64(inst.operands[1].reg, &sgprs, exec);
                    let b = read_scalar64(inst.operands[2].reg, &sgprs, exec);
                    write_scalar64(inst.operands[0].reg, a & b, &mut sgprs, &mut exec);
                }
                Op::MaskAndNot => {
                    let a = read_scalar64(inst.operands[1].reg, &sgprs, exec);
                    let b = read_scalar64(inst.operands[2].reg, &sgprs, exec);
                    write_scalar64(inst.operands[0].reg, a & !b, &mut sgprs, &mut exec);
                }
                Op::FloatAdd { .. } => {
                    let dst = as_vector(inst.operands[0].reg).unwrap();
                    let a = inst.operands[1].reg;
                    let b = inst.operands[2].reg;
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            let fa = f32::from_bits(read_lane(a, lane, &sgprs, &vgprs));
                            let fb = f32::from_bits(read_lane(b, lane, &sgprs, &vgprs));
                            vgprs[dst][lane] = (fa + fb).to_bits();
                        }
                    }
                }
                Op::Arithmetic(arith) => {
                    let dst = &inst.operands[0];
                    let a = inst.operands[1].reg;
                    let b = inst.operands[2].reg;
                    match dst.ty {
                        radix_amd::reg::Type::Reg {
                            bank: Bank::Scalar,
                            width: 1,
                        } => {
                            let va = read_scalar(a, &sgprs, exec) as u32;
                            let vb = read_scalar(b, &sgprs, exec) as u32;
                            let res = match arith {
                                Arithmetic::Add => va.wrapping_add(vb),
                                Arithmetic::Sub => va.wrapping_sub(vb),
                                Arithmetic::Mul => va.wrapping_mul(vb),
                                _ => panic!("unsupported scalar arith: {arith:?}"),
                            };
                            write_scalar(dst.reg, u64::from(res), &mut sgprs, &mut exec);
                        }
                        radix_amd::reg::Type::Reg {
                            bank: Bank::Vector,
                            width: 1,
                        } => {
                            let d = as_vector(dst.reg).unwrap();
                            for lane in 0..64 {
                                if (exec >> lane) & 1 == 1 {
                                    let va = read_lane(a, lane, &sgprs, &vgprs);
                                    let vb = read_lane(b, lane, &sgprs, &vgprs);
                                    let res = match arith {
                                        Arithmetic::Add => va.wrapping_add(vb),
                                        Arithmetic::Sub => va.wrapping_sub(vb),
                                        Arithmetic::Mul => va.wrapping_mul(vb),
                                        Arithmetic::FloatMul => {
                                            (f32::from_bits(va) * f32::from_bits(vb)).to_bits()
                                        }
                                        _ => panic!("unsupported vector arith: {arith:?}"),
                                    };
                                    vgprs[d][lane] = res;
                                }
                            }
                        }
                        radix_amd::reg::Type::Reg {
                            bank: Bank::Vector,
                            width: 2,
                        } => {
                            let d = as_vector(dst.reg).unwrap();
                            for lane in 0..64 {
                                if (exec >> lane) & 1 == 1 {
                                    let va = read_lane64(a, lane, &sgprs, &vgprs);
                                    let vb = read_lane64(b, lane, &sgprs, &vgprs);
                                    let res = match arith {
                                        Arithmetic::Add => va.wrapping_add(vb),
                                        Arithmetic::Mul => va.wrapping_mul(vb),
                                        _ => panic!("unsupported vector64 arith: {arith:?}"),
                                    };
                                    vgprs[d][lane] = res as u32;
                                    vgprs[d + 1][lane] = (res >> 32) as u32;
                                }
                            }
                        }
                        other => panic!("unexpected arith type: {other:?}"),
                    }
                }
                Op::Selected(name) if name.starts_with("s_cmp_") => {
                    let va = read_scalar(inst.operands[1].reg, &sgprs, exec) as u32;
                    let vb = read_scalar(inst.operands[2].reg, &sgprs, exec) as u32;
                    let res = cmp_u32(name, va, vb);
                    if inst.operands[0].reg == Register::Physical(PReg::Special(Special::Scc)) {
                        scc = res;
                    } else if let Some(n) = as_scalar(inst.operands[0].reg) {
                        sgprs[n] = u64::from(res);
                    } else {
                        panic!("unexpected s_cmp dst: {:?}", inst.operands[0].reg);
                    }
                }
                Op::Selected(name) if name.starts_with("v_cmp_") => {
                    let a = inst.operands[1].reg;
                    let b = inst.operands[2].reg;
                    let mut mask = 0u64;
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            let va = read_lane(a, lane, &sgprs, &vgprs);
                            let vb = read_lane(b, lane, &sgprs, &vgprs);
                            if cmp_u32(name, va, vb) {
                                mask |= 1u64 << lane;
                            }
                        }
                    }
                    write_scalar64(inst.operands[0].reg, mask, &mut sgprs, &mut exec);
                }
                Op::Memory {
                    space: AddressSpace::Global,
                    effect: MemoryEffect::Read,
                } => {
                    let dst = as_vector(inst.operands[0].reg).unwrap();
                    let addr_reg = inst.operands[1].reg;
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            let addr = read_lane64(addr_reg, lane, &sgprs, &vgprs);
                            let buf = (addr >> 32) as usize;
                            let idx = ((addr & 0xffff_ffff) / 4) as usize;
                            vgprs[dst][lane] = buffers[buf][idx];
                        }
                    }
                }
                Op::Memory {
                    space: AddressSpace::Global,
                    effect: MemoryEffect::Write,
                } => {
                    let addr_reg = inst.operands[0].reg;
                    let val_reg = inst.operands[1].reg;
                    for lane in 0..64 {
                        if (exec >> lane) & 1 == 1 {
                            let addr = read_lane64(addr_reg, lane, &sgprs, &vgprs);
                            let buf = (addr >> 32) as usize;
                            let idx = ((addr & 0xffff_ffff) / 4) as usize;
                            buffers[buf][idx] = read_lane(val_reg, lane, &sgprs, &vgprs);
                        }
                    }
                }
                Op::Wait { .. } => {}
                other => panic!("unsupported op in wave model: {other:?}"),
            }
        }
        let edge = match block.terminator.as_ref().unwrap() {
            Terminator::Return => break,
            Terminator::Branch(e) => e,
            Terminator::BranchIf {
                condition,
                then_edge,
                else_edge,
            } => {
                let cond = if condition.reg == Register::Physical(PReg::Special(Special::Scc)) {
                    scc
                } else if let Some(n) = as_scalar(condition.reg) {
                    sgprs[n] != 0
                } else {
                    panic!("unexpected branch cond: {:?}", condition.reg);
                };
                if cond { then_edge } else { else_edge }
            }
            Terminator::BranchExecZero { zero, nonzero } => {
                if exec == 0 {
                    zero
                } else {
                    nonzero
                }
            }
        };
        let next_pc = block_map[&edge.target];
        assert!(
            edge.args
                .iter()
                .zip(&kernel.blocks[next_pc].params)
                .all(|(a, p)| a.reg == p.reg && a.access == Access::Use)
        );
        pc = next_pc;
    }
}

fn cmp_u32(name: &str, a: u32, b: u32) -> bool {
    if name.contains("_f32") {
        let fa = f32::from_bits(a);
        let fb = f32::from_bits(b);
        if name.contains("_eq_") {
            fa == fb
        } else if name.contains("_ne_") {
            fa != fb
        } else if name.contains("_lt_") {
            fa < fb
        } else if name.contains("_le_") {
            fa <= fb
        } else if name.contains("_gt_") {
            fa > fb
        } else if name.contains("_ge_") {
            fa >= fb
        } else {
            panic!("{name}")
        }
    } else if name.contains("_i32") {
        let ia = a as i32;
        let ib = b as i32;
        if name.contains("_eq_") {
            ia == ib
        } else if name.contains("_ne_") {
            ia != ib
        } else if name.contains("_lt_") {
            ia < ib
        } else if name.contains("_le_") {
            ia <= ib
        } else if name.contains("_gt_") {
            ia > ib
        } else if name.contains("_ge_") {
            ia >= ib
        } else {
            panic!("{name}")
        }
    } else if name.contains("_eq_") {
        a == b
    } else if name.contains("_ne_") {
        a != b
    } else if name.contains("_lt_") {
        a < b
    } else if name.contains("_le_") {
        a <= b
    } else if name.contains("_gt_") {
        a > b
    } else if name.contains("_ge_") {
        a >= b
    } else {
        panic!("{name}")
    }
}

fn compile_and_run(program: &Program, buffers: &mut [Vec<u32>], initial_exec: u64) -> Kernel {
    let (_, virtual_mod) = lower(program, &Target::amdgcn_gfx942()).unwrap();
    let alloc = allocate(&virtual_mod).unwrap();
    verify_phys::verify(&alloc.legalized, &alloc.physical, &alloc.usage).unwrap();
    run_wave64(&alloc.physical.kernels[0], buffers, initial_exec);
    alloc.physical.kernels[0].clone()
}

#[test]
fn wave_model_uniform_if_does_not_touch_exec() {
    let p = build_kernel(|k| {
        let out = k.buffer("out", ScalarType::F32, KirAccess::Write);
        let acc = k.var(ScalarType::F32, expr::lit_f32(0.0));
        k.if_else(
            expr::lt(expr::lit_u32(1), expr::lit_u32(2)),
            |k| k.assign(acc, expr::lit_f32(10.0)),
            |k| k.assign(acc, expr::lit_f32(20.0)),
        );
        k.store(out.at(expr::thread_x()), acc.get());
    });
    let mut out = vec![0u32; 64];
    let phys = compile_and_run(&p, std::slice::from_mut(&mut out), !0u64);
    assert!(
        !phys
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(i.op, Op::SaveExec | Op::RestoreExec))
    );
    assert!(out.iter().all(|&w| f32::from_bits(w) == 10.0));
}

#[test]
fn wave_model_divergent_if_else_mixed_all_true_all_false_and_partial() {
    let p = build_kernel(|k| {
        let out = k.buffer("out", ScalarType::F32, KirAccess::Write);
        let acc = k.var(ScalarType::F32, expr::lit_f32(1.0));
        k.if_else(
            expr::lt(expr::thread_x(), expr::lit_u32(16)),
            |k| k.assign(acc, expr::lit_f32(100.0)),
            |k| k.assign(acc, expr::lit_f32(200.0)),
        );
        k.store(out.at(expr::thread_x()), acc.get());
    });
    // Mixed active lanes
    let mut out = vec![0u32; 64];
    compile_and_run(&p, std::slice::from_mut(&mut out), !0u64);
    for (lane, &w) in out.iter().enumerate() {
        assert_eq!(
            f32::from_bits(w),
            if lane < 16 { 100.0 } else { 200.0 },
            "lane {lane}"
        );
    }

    // All-false (empty EXEC)
    let mut empty_out = vec![999f32.to_bits(); 64];
    compile_and_run(&p, std::slice::from_mut(&mut empty_out), 0u64);
    assert!(empty_out.iter().all(|&w| f32::from_bits(w) == 999.0));

    // Partial wave (only lanes 10..20 active)
    let partial_mask = ((1u64 << 10) - 1) << 10;
    let mut partial_out = vec![0u32; 64];
    compile_and_run(&p, std::slice::from_mut(&mut partial_out), partial_mask);
    for (lane, &w) in partial_out.iter().enumerate() {
        let expected = if (10..20).contains(&lane) {
            if lane < 16 { 100.0 } else { 200.0 }
        } else {
            0.0
        };
        assert_eq!(f32::from_bits(w), expected, "partial lane {lane}");
    }
}

#[test]
fn wave_model_counted_for_and_nested_loop_break() {
    let p = build_kernel(|k| {
        let out = k.buffer("out", ScalarType::F32, KirAccess::Write);
        let sum = k.var(ScalarType::F32, expr::lit_f32(0.0));
        k.for_range(expr::lit_u32(0), expr::lit_u32(4), Size::lit(1), |k, _| {
            k.assign(sum, expr::add(sum.get(), expr::lit_f32(2.0)));
        });
        let count = k.var(ScalarType::U32, expr::lit_u32(0));
        k.loop_(|k| {
            k.if_then(expr::ge(count.get(), expr::thread_x()), |k| k.break_());
            k.assign(sum, expr::add(sum.get(), expr::lit_f32(1.0)));
            k.assign(count, expr::add(count.get(), expr::lit_u32(1)));
        });
        k.store(out.at(expr::thread_x()), sum.get());
    });
    let mut out = vec![0u32; 64];
    compile_and_run(&p, std::slice::from_mut(&mut out), !0u64);
    for (lane, &w) in out.iter().enumerate() {
        assert_eq!(f32::from_bits(w), 8.0 + lane as f32, "lane {lane}");
    }
}

#[test]
fn wave_model_early_return_never_resurrects_lanes_after_mask_restore() {
    let p = build_kernel(|k| {
        let out = k.buffer("out", ScalarType::F32, KirAccess::Write);
        k.store(out.at(expr::thread_x()), expr::lit_f32(1.0));
        k.if_then(expr::lt(expr::thread_x(), expr::lit_u32(32)), |k| {
            let iter = k.var(ScalarType::U32, expr::lit_u32(0));
            k.loop_(|k| {
                k.if_then(expr::lt(expr::thread_x(), expr::lit_u32(8)), |k| {
                    k.return_();
                });
                k.if_then(expr::ge(iter.get(), expr::lit_u32(2)), |k| k.break_());
                k.assign(iter, expr::add(iter.get(), expr::lit_u32(1)));
            });
            // Lanes 0..8 returned inside the loop; they MUST NOT be resurrected here!
            k.store(out.at(expr::thread_x()), expr::lit_f32(2.0));
        });
        // Lanes 0..8 MUST NOT be resurrected after the outer If restores EXEC either!
        k.store(out.at(expr::thread_x()), expr::lit_f32(3.0));
    });
    let mut out = vec![0u32; 64];
    compile_and_run(&p, std::slice::from_mut(&mut out), !0u64);
    for (lane, &w) in out.iter().enumerate() {
        let expected = if lane < 8 { 1.0 } else { 3.0 };
        assert_eq!(f32::from_bits(w), expected, "lane {lane}");
    }
}
