//! Thin ISA-neutral helpers shared across direct-ISA backends:
//! - CFG block ordering (`BlockId(0)` first, `BlockHint::Cold` sunk to the end)
//! - Deterministic frame & stack-slot layout (16-byte aligned)
//! - Cycle-safe parallel-copy resolution for CFG block arguments
//! - Shared LIR local optimization, slot promotion, and linear-scan register allocation

pub mod regalloc;

use radix_lir::{BlockHint, BlockId, Function, SlotId, TrapKind, Ty, ValId};
use std::collections::{BTreeMap, BTreeSet};

/// Order basic blocks so `BlockId(0)` is first, normal blocks follow in original order,
/// and `BlockHint::Cold` blocks are sunk to the end of the function.
pub fn order_blocks(func: &Function) -> Vec<BlockId> {
    let mut normal = Vec::with_capacity(func.blocks.len());
    let mut cold = Vec::new();
    for block in &func.blocks {
        if block.id == BlockId(0) {
            normal.insert(0, block.id);
        } else if block.hint == BlockHint::Cold {
            cold.push(block.id);
        } else {
            normal.push(block.id);
        }
    }
    normal.extend(cold);
    normal
}

/// Deterministic stack-frame layout for one LIR function.
///
/// Offsets are positive byte displacements from the post-prologue `sp` (after
/// `stp x29, x30, [sp, #-16]!` and `sub sp, sp, #frame_size`).
#[derive(Debug, Clone)]
pub struct FrameLayout {
    pub slot_offsets: BTreeMap<SlotId, u32>,
    pub val_offsets: BTreeMap<ValId, u32>,
    pub val_types: BTreeMap<ValId, Ty>,
    /// Byte size of the zero-initialized LIR `StackSlot` region at the bottom of the frame.
    pub slots_region_bytes: u32,
    /// Total 16-byte aligned frame size in bytes (excluding the saved `(fp, lr)` pair).
    pub frame_size: u32,
}

impl FrameLayout {
    pub fn compute(func: &Function) -> Self {
        let mut cursor: u32 = 0;
        let mut slot_offsets = BTreeMap::new();

        // 1. Place explicit LIR stack slots first so we can zero-initialize them cleanly.
        for slot in &func.slots {
            let align = slot.align.max(1);
            cursor = align_up(cursor, align);
            slot_offsets.insert(slot.id, cursor);
            cursor += slot.size.max(1);
        }
        let slots_region_bytes = align_up(cursor, 8);
        cursor = slots_region_bytes;

        // 2. Collect every SSA value (block params + instruction results) deterministically.
        let mut val_types = BTreeMap::new();
        for block in &func.blocks {
            for &(val, ty) in &block.params {
                val_types.insert(val, ty);
            }
            for inst in &block.insts {
                for &(val, ty) in &inst.results {
                    val_types.insert(val, ty);
                }
            }
        }

        // 3. Assign every SSA value an 8-byte aligned home slot in the baseline allocator.
        let mut val_offsets = BTreeMap::new();
        for (&val, &ty) in &val_types {
            let size = ty.canonical_byte_size().max(8);
            let align = size.min(16);
            cursor = align_up(cursor, align);
            val_offsets.insert(val, cursor);
            cursor += size;
        }

        // 4. Keep total frame 16-byte aligned (required by AAPCS64 & SysV AMD64).
        let frame_size = align_up(cursor, 16);

        Self {
            slot_offsets,
            val_offsets,
            val_types,
            slots_region_bytes,
            frame_size,
        }
    }
}

pub const fn align_up(value: u32, align: u32) -> u32 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// One sequential step from resolving a set of simultaneous `(src -> dst)` copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyStep {
    /// Copy `src` directly into `dst`.
    Move { src: u32, dst: u32 },
    /// Save `src` into a scratch temporary to break a cycle.
    SaveToScratch { src: u32 },
    /// Store the scratch temporary into `dst`.
    RestoreFromScratch { dst: u32 },
}

/// Resolve simultaneous `(src, dst)` copies into an ordered sequence of moves using at most
/// one scratch temporary to break cycles.
pub fn resolve_parallel_copies(moves: &[(u32, u32)]) -> Vec<CopyStep> {
    let mut pending: Vec<(u32, u32)> = moves
        .iter()
        .copied()
        .filter(|(src, dst)| src != dst)
        .collect();
    let mut steps = Vec::with_capacity(pending.len() + 2);

    while !pending.is_empty() {
        let srcs: BTreeSet<u32> = pending.iter().map(|(src, _)| *src).collect();
        if let Some(pos) = pending.iter().position(|(_, dst)| !srcs.contains(dst)) {
            let (src, dst) = pending.remove(pos);
            steps.push(CopyStep::Move { src, dst });
        } else {
            // Every destination is also a source -> break one cycle via scratch.
            let (cycle_src, cycle_dst) = pending.remove(0);
            steps.push(CopyStep::SaveToScratch { src: cycle_src });
            let mut cur_dst = cycle_src;
            while cur_dst != cycle_dst {
                let pos = pending
                    .iter()
                    .position(|(_, dst)| *dst == cur_dst)
                    .expect("cycle must close");
                let (next_src, dst) = pending.remove(pos);
                steps.push(CopyStep::Move { src: next_src, dst });
                cur_dst = next_src;
            }
            steps.push(CopyStep::RestoreFromScratch { dst: cycle_dst });
        }
    }

    steps
}

/// Physical location of a single call argument or incoming parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgLoc {
    /// Passed in general-purpose argument register index (`0..8` on AArch64, `0..6` on SysV x86-64).
    GprReg(u8),
    /// Passed in a consecutive pair of GPR argument registers (128-bit integer `lo`, `hi`).
    GprPair { lo: u8, hi: u8 },
    /// Passed in floating-point argument register index (`0..8`).
    FpReg(u8),
    /// Passed on the stack at `offset` bytes from caller-outgoing `sp` (callee `[fp + 16 + offset]`).
    Stack { offset: u32, ty: Ty },
}

/// Complete ABI argument placement plan for one function signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallAbiLayout {
    pub args: Vec<ArgLoc>,
    /// Number of FP register arguments (0..=8; passed in `al` on SysV AMD64).
    pub fp_reg_count: u8,
    /// Unrounded byte size of stack-spilled argument area.
    pub stack_bytes: u32,
    /// 16-byte aligned size of stack-spilled argument area.
    pub aligned_stack_bytes: u32,
}

const fn is_fp_or_vec_ty(ty: Ty) -> bool {
    matches!(ty, Ty::F32 | Ty::F64 | Ty::V128(_))
}

/// Darwin AAPCS64 (`arm64-apple-darwin`) argument placement:
/// - Up to 8 GPR (`x0..=x7`) and 8 FP/SIMD (`s0..=s7` / `d0..=d7` / `q0..=q7`) args assigned independently.
/// - Overflow args are tightly packed on the stack in declaration order using natural alignment
///   (`i8`: 1/1, `i16`: 2/2, `i32`/`f32`: 4/4, `i64`/`f64`/`ptr`: 8/8, `v128`: 16/16), per Apple's ARM64 ABI.
pub fn compute_darwin_aapcs64_args(params: &[Ty]) -> CallAbiLayout {
    let mut next_gpr: u8 = 0;
    let mut next_fp: u8 = 0;
    let mut nsaa: u32 = 0;
    let mut args = Vec::with_capacity(params.len());

    for &ty in params {
        if is_fp_or_vec_ty(ty) {
            if next_fp < 8 {
                args.push(ArgLoc::FpReg(next_fp));
                next_fp += 1;
            } else {
                let size = ty.canonical_byte_size().max(1);
                let offset = align_up(nsaa, size);
                args.push(ArgLoc::Stack { offset, ty });
                nsaa = offset + size;
            }
        } else if ty == Ty::I128 {
            // Apple Darwin arm64 ABI: 128-bit integers take two consecutive GPRs (no even
            // alignment required; e.g., `(u8, i128, i128)` uses `w0, x1:x2, x3:x4`).
            // If fewer than 2 GPRs remain, the pair spills 16-byte aligned to the stack.
            if next_gpr + 2 <= 8 {
                args.push(ArgLoc::GprPair {
                    lo: next_gpr,
                    hi: next_gpr + 1,
                });
                next_gpr += 2;
            } else {
                next_gpr = 8;
                let offset = align_up(nsaa, 16);
                args.push(ArgLoc::Stack { offset, ty });
                nsaa = offset + 16;
            }
        } else if next_gpr < 8 {
            args.push(ArgLoc::GprReg(next_gpr));
            next_gpr += 1;
        } else {
            let size = ty.canonical_byte_size().max(1);
            let offset = align_up(nsaa, size);
            args.push(ArgLoc::Stack { offset, ty });
            nsaa = offset + size;
        }
    }

    CallAbiLayout {
        args,
        fp_reg_count: next_fp,
        stack_bytes: nsaa,
        aligned_stack_bytes: align_up(nsaa, 16),
    }
}

/// Linux SysV AMD64 (`x86_64-unknown-linux-gnu`) argument placement:
/// - Up to 6 GPR (`rdi, rsi, rdx, rcx, r8, r9`) and 8 FP/SIMD (`xmm0..=xmm7`) args assigned independently.
/// - Every overflow scalar arg occupies an 8-byte (eightbyte) stack slot; overflow `v128` args
///   are 16-byte aligned and occupy 16 bytes.
pub fn compute_sysv_amd64_args(params: &[Ty]) -> CallAbiLayout {
    let mut next_gpr: u8 = 0;
    let mut next_fp: u8 = 0;
    let mut nsaa: u32 = 0;
    let mut args = Vec::with_capacity(params.len());

    for &ty in params {
        if is_fp_or_vec_ty(ty) {
            if next_fp < 8 {
                args.push(ArgLoc::FpReg(next_fp));
                next_fp += 1;
            } else if matches!(ty, Ty::V128(_)) {
                let offset = align_up(nsaa, 16);
                args.push(ArgLoc::Stack { offset, ty });
                nsaa = offset + 16;
            } else {
                args.push(ArgLoc::Stack { offset: nsaa, ty });
                nsaa += 8;
            }
        } else if ty == Ty::I128 {
            // SysV AMD64: 128-bit integers consume two consecutive GPRs (no even alignment required)
            // or a 16-byte-aligned 16-byte stack slot when fewer than 2 GPRs remain.
            if next_gpr + 2 <= 6 {
                args.push(ArgLoc::GprPair {
                    lo: next_gpr,
                    hi: next_gpr + 1,
                });
                next_gpr += 2;
            } else {
                next_gpr = 6;
                let offset = align_up(nsaa, 16);
                args.push(ArgLoc::Stack { offset, ty });
                nsaa = offset + 16;
            }
        } else if next_gpr < 6 {
            args.push(ArgLoc::GprReg(next_gpr));
            next_gpr += 1;
        } else {
            args.push(ArgLoc::Stack { offset: nsaa, ty });
            nsaa += 8;
        }
    }

    CallAbiLayout {
        args,
        fp_reg_count: next_fp,
        stack_bytes: nsaa,
        aligned_stack_bytes: align_up(nsaa, 16),
    }
}

/// Stable numeric trap kind tag passed to `__faber_rt_v1_trap_kind_site(arena, kind, site)`.
/// Mirrors `radix_abi::TRAP_KIND_*`: `0` = program logic (exit 70), `1` = conversion (exit 65).
pub const fn trap_kind_code(kind: TrapKind) -> u32 {
    match kind {
        TrapKind::ConversionFailed => 1,
        TrapKind::ProgramLogic
        | TrapKind::StoreOverflow
        | TrapKind::DivisionByZero
        | TrapKind::IndexOutOfBounds
        | TrapKind::UnhandledError => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_copy_breaks_swap_cycle() {
        let steps = resolve_parallel_copies(&[(0, 8), (8, 0)]);
        assert_eq!(
            steps,
            vec![
                CopyStep::SaveToScratch { src: 0 },
                CopyStep::Move { src: 8, dst: 0 },
                CopyStep::RestoreFromScratch { dst: 8 },
            ]
        );
    }

    #[test]
    fn parallel_copy_orders_chain_without_scratch() {
        let steps = resolve_parallel_copies(&[(0, 8), (8, 16)]);
        assert_eq!(
            steps,
            vec![
                CopyStep::Move { src: 8, dst: 16 },
                CopyStep::Move { src: 0, dst: 8 },
            ]
        );
    }

    #[test]
    fn darwin_aapcs64_packs_spilled_args_tightly() {
        let params = [
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I8,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F32,
            Ty::I16,
            Ty::F64,
            Ty::I8,
            Ty::I32,
            Ty::Ptr,
        ];
        let layout = compute_darwin_aapcs64_args(&params);
        assert_eq!(layout.fp_reg_count, 8);
        assert_eq!(
            &layout.args[8..9],
            &[ArgLoc::Stack {
                offset: 0,
                ty: Ty::I8
            }]
        );
        assert_eq!(
            &layout.args[17..],
            &[
                ArgLoc::Stack {
                    offset: 4,
                    ty: Ty::F32
                },
                ArgLoc::Stack {
                    offset: 8,
                    ty: Ty::I16
                },
                ArgLoc::Stack {
                    offset: 16,
                    ty: Ty::F64
                },
                ArgLoc::Stack {
                    offset: 24,
                    ty: Ty::I8
                },
                ArgLoc::Stack {
                    offset: 28,
                    ty: Ty::I32
                },
                ArgLoc::Stack {
                    offset: 32,
                    ty: Ty::Ptr
                },
            ]
        );
        assert_eq!(layout.stack_bytes, 40);
        assert_eq!(layout.aligned_stack_bytes, 48);
    }

    #[test]
    fn sysv_amd64_uses_eightbyte_stack_slots() {
        let params = [
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I8,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F64,
            Ty::F32,
            Ty::I16,
            Ty::Ptr,
        ];
        let layout = compute_sysv_amd64_args(&params);
        assert_eq!(layout.fp_reg_count, 8);
        assert_eq!(
            &layout.args[6..7],
            &[ArgLoc::Stack {
                offset: 0,
                ty: Ty::I8
            }]
        );
        assert_eq!(
            &layout.args[15..],
            &[
                ArgLoc::Stack {
                    offset: 8,
                    ty: Ty::F32
                },
                ArgLoc::Stack {
                    offset: 16,
                    ty: Ty::I16
                },
                ArgLoc::Stack {
                    offset: 24,
                    ty: Ty::Ptr
                },
            ]
        );
        assert_eq!(layout.stack_bytes, 32);
        assert_eq!(layout.aligned_stack_bytes, 32);
    }

    #[test]
    fn v128_shares_fp_regs_and_spills_16b_aligned() {
        let v = Ty::V128(radix_lir::LaneTy::I32);
        let params = [Ty::F64, Ty::F32, v, v, v, v, v, v, Ty::I8, v, Ty::I64];
        let darwin = compute_darwin_aapcs64_args(&params);
        assert_eq!(darwin.fp_reg_count, 8);
        assert_eq!(darwin.args[2], ArgLoc::FpReg(2));
        assert_eq!(darwin.args[7], ArgLoc::FpReg(7));
        assert_eq!(darwin.args[8], ArgLoc::GprReg(0));
        assert_eq!(darwin.args[9], ArgLoc::Stack { offset: 0, ty: v });
        assert_eq!(darwin.args[10], ArgLoc::GprReg(1));
        assert_eq!(darwin.stack_bytes, 16);
        assert_eq!(darwin.aligned_stack_bytes, 16);

        let mut sysv_params = vec![Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I8];
        sysv_params.extend([Ty::F64, Ty::F32, v, v, v, v, v, v]);
        sysv_params.push(v);
        let sysv = compute_sysv_amd64_args(&sysv_params);
        assert_eq!(sysv.fp_reg_count, 8);
        assert_eq!(
            sysv.args[6],
            ArgLoc::Stack {
                offset: 0,
                ty: Ty::I8
            }
        );
        assert_eq!(sysv.args[15], ArgLoc::Stack { offset: 16, ty: v });
        assert_eq!(sysv.stack_bytes, 32);
        assert_eq!(sysv.aligned_stack_bytes, 32);
    }
}
