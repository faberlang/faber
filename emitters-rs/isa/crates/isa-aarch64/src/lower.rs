//! Scalar LIR -> AArch64 lowering with baseline (`OptLevel::None`) and
//! slot-promoted + linear-scan register-allocated (`OptLevel::Basic`) codegen.

use crate::enc::{Cond, Emitter, FP, FpWidth, LR, MemSize, Reg, SP, Width, XZR};
use crate::i128_lower;
use crate::regalloc::{
    AllocPlan, SlotLoc, ValLoc, allocate_aarch64, op_used_vals, optimize_function_lir, term_targets,
};
use isa_core::{
    ArgLoc, CopyStep, align_up, compute_darwin_aapcs64_args, order_blocks, resolve_parallel_copies,
    trap_kind_code,
};
use isa_macho::{DefinedSymbol, MachOInput, SectionKind, TextReloc};
use radix_lir::{
    AtomicOp, BitOp, BlockId, CmpOp, Constant, ConvertOp, DataId, EntryKind, FloatBinOp, FuncId,
    Function, ImportId, Inst, IntBinOp, IntOvfOp, IntSatOp, Op, Ordering, Program, RoundingMode,
    Term, TrapKind, Ty, ValId, ValidatedLir,
};
use std::collections::{BTreeMap, BTreeSet};

/// Scratch GPRs (caller-saved on AAPCS64, disjoint from `x0..=x8` and `x19..=x28`).
pub(crate) const SCRATCH0: Reg = 9;
pub(crate) const SCRATCH1: Reg = 10;
pub(crate) const SCRATCH2: Reg = 11;
pub(crate) const SCRATCH3: Reg = 12;
pub(crate) const SCRATCH4: Reg = 13;
pub(crate) const ADDR_SCRATCH0: Reg = 14;
pub(crate) const ADDR_SCRATCH1: Reg = 15;
/// IP0 — AAPCS64 intra-procedure-call scratch register, ideal for `BLR x16`.
const CALL_TARGET_REG: Reg = 16;

/// Scratch FP registers (caller-saved on AAPCS64, disjoint from `d0..=d7` / `q0..=q7`).
const FP_SCRATCH0: Reg = 16;
const FP_SCRATCH1: Reg = 17;
const FP_SCRATCH2: Reg = 18;
const VEC_SCRATCH0: Reg = 16;
const VEC_SCRATCH1: Reg = 17;

/// Code-generation optimization level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OptLevel {
    /// Deterministic stack-backed baseline allocator (retained for debugging & pure-Faber parity).
    None,
    /// Sound non-escaping StackSlot promotion + loop-aware linear-scan regalloc + branch fusion.
    #[default]
    Basic,
}

/// Output of lowering a validated LIR program to AArch64 machine code + Mach-O metadata.
#[derive(Debug, Clone)]
pub struct CompiledProgram {
    pub macho: MachOInput,
    pub asm: String,
    pub func_symbols: BTreeMap<FuncId, String>,
}

/// Lowering failure for constructs not yet implemented in the direct-ISA backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowerError {
    pub feature: &'static str,
    pub message: String,
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "unsupported LIR feature `{}`: {}",
            self.feature, self.message
        )
    }
}

impl std::error::Error for LowerError {}

pub(crate) fn unsupported(feature: &'static str, message: impl Into<String>) -> LowerError {
    LowerError {
        feature,
        message: message.into(),
    }
}

/// Compile a validated LIR program with default optimizations (`OptLevel::Basic`).
pub fn compile_program(validated: &ValidatedLir) -> Result<CompiledProgram, LowerError> {
    compile_program_with_opt(validated, OptLevel::Basic)
}

const PRIVATE_ENTRY_BODY_SYM: &str = "___faber_entry_body";
const PROGRAM_ENTRY_SYM: &str = "___faber_program_entry_v1";
const SET_DISPLAY_TOKENS_SYM: &str = "___faber_clif_v1_set_display_tokens";
const RUNTIME_TRAP_SYM: &str = "___faber_clif_v1_trap";
const TRAP_KIND_SITE_SYM: &str = "___faber_rt_v1_trap_kind_site";
const MAIN_EXIT_TRAP_MSG: &[u8] = b"main exit code outside 0..255";

fn is_reserved_entry_symbol(name: &str) -> bool {
    matches!(
        name,
        "main"
            | "__faber_program_entry_v1"
            | "__faber_entry_body"
            | "__faber_clif_v1_set_display_tokens"
            | "__faber_clif_v1_trap"
            | "__faber_rt_v1_trap_kind_site"
    )
}

fn push_const_bytes(
    const_data: &mut Vec<u8>,
    symbols: &mut Vec<DefinedSymbol>,
    sym: &str,
    bytes: &[u8],
    align: u32,
) {
    let padded = align_up(const_data.len() as u32, align.max(1)) as usize;
    const_data.resize(padded, 0);
    let offset = const_data.len() as u64;
    const_data.extend_from_slice(bytes);
    symbols.push(DefinedSymbol {
        name: sym.to_owned(),
        section: SectionKind::Const,
        offset,
        global: false,
    });
}

fn emit_entry_adapter(
    takes_arena: bool,
    ret_ty: Option<Ty>,
    base_text_offset: u32,
) -> Result<(Vec<u8>, Vec<TextReloc>, String), LowerError> {
    let mut e = Emitter::new();
    e.bind_label(PROGRAM_ENTRY_SYM);
    e.stp_pre(FP, LR, SP, -16);
    e.add_imm(FP, SP, 0);
    e.stp_pre(19, XZR, SP, -16);
    e.mov_reg(Width::X64, 19, 0);

    e.adrp_add_symbol(1, "Lfaber_tok_true");
    e.mov_imm64(2, 4);
    e.adrp_add_symbol(3, "Lfaber_tok_false");
    e.mov_imm64(4, 5);
    e.adrp_add_symbol(5, "Lfaber_tok_none");
    e.mov_imm64(6, 4);
    e.adrp_add_symbol(7, "Lfaber_tok_tuple");
    // 9th arg (len of tuple = 5) is passed on the stack at [sp + 0] on Darwin AAPCS64.
    e.sub_imm(SP, SP, 16);
    e.mov_imm64(SCRATCH0, 5);
    e.str_uoff(MemSize::B8, SCRATCH0, SP, 0);
    e.bl_symbol(SET_DISPLAY_TOKENS_SYM);
    e.add_imm(SP, SP, 16);

    if takes_arena {
        e.mov_reg(Width::X64, 0, 19);
    }
    e.bl_symbol(PRIVATE_ENTRY_BODY_SYM);

    match ret_ty {
        None => {
            e.movz(0, 0, 0);
        }
        Some(Ty::I32) => {
            e.sxtw(0, 0);
            e.cmp_imm(Width::X64, 0, 255, false);
            e.b_cond_label(Cond::Ls, "Lentry_ok");
            e.mov_reg(Width::X64, 0, 19);
            e.adrp_add_symbol(1, "Lfaber_main_exit_trap_msg");
            e.mov_imm64(2, MAIN_EXIT_TRAP_MSG.len() as u64);
            e.bl_symbol(RUNTIME_TRAP_SYM);
            e.brk(1);
            e.bind_label("Lentry_ok");
        }
        Some(Ty::I64) => {
            e.cmp_imm(Width::X64, 0, 255, false);
            e.b_cond_label(Cond::Ls, "Lentry_ok");
            e.mov_reg(Width::X64, 0, 19);
            e.adrp_add_symbol(1, "Lfaber_main_exit_trap_msg");
            e.mov_imm64(2, MAIN_EXIT_TRAP_MSG.len() as u64);
            e.bl_symbol(RUNTIME_TRAP_SYM);
            e.brk(1);
            e.bind_label("Lentry_ok");
        }
        Some(other) => {
            return Err(unsupported(
                "main-entry",
                format!("unsupported main entry return type `{other:?}`"),
            ));
        }
    }

    e.ldp_post(19, XZR, SP, 16);
    e.ldp_post(FP, LR, SP, 16);
    e.ret();
    e.finish(base_text_offset)
        .map_err(|msg| unsupported("label-fixup", msg))
}

/// Compile a validated LIR program at the specified [`OptLevel`].
pub fn compile_program_with_opt(
    validated: &ValidatedLir,
    opt: OptLevel,
) -> Result<CompiledProgram, LowerError> {
    let program = validated.program();
    let mut text = Vec::new();
    let mut const_data = Vec::new();
    let mut rw_data = Vec::new();
    let mut rw_data_align: u32 = 8;
    let mut bss_size: u64 = 0;
    let mut bss_align: u32 = 8;
    let mut symbols = Vec::new();
    let mut text_relocs = Vec::new();
    let data_relocs = Vec::new();
    let mut asm_parts = Vec::new();

    // 0. Enforce authored `(section "...")` placement obligation (fail closed, zero bytes).
    for data in &program.data {
        if let Some(section) = &data.section {
            return Err(unsupported(
                "section",
                format!(
                    "data object `data{}` requests unsupported linker section `{section}`",
                    data.id.0
                ),
            ));
        }
    }
    for func in &program.functions {
        if let Some(section) = &func.section {
            return Err(unsupported(
                "section",
                format!(
                    "function `fn{}` requests unsupported linker section `{section}`",
                    func.id.0
                ),
            ));
        }
    }

    // Check optional unique `EntryKind::Main` entry.
    let mut main_entry_func: Option<FuncId> = None;
    for entry in &program.entries {
        if entry.kind == EntryKind::Main {
            if main_entry_func.is_some() {
                return Err(unsupported(
                    "main-entry",
                    "multiple main entries in LIR program",
                ));
            }
            main_entry_func = Some(entry.func);
        }
    }
    if let Some(main_fid) = main_entry_func {
        let main_fn = program.function(main_fid).expect("validated main func");
        if main_fn.sig.params.len() > 1
            || (main_fn.sig.params.len() == 1 && main_fn.sig.params[0] != Ty::Ptr)
        {
            return Err(unsupported(
                "main-entry",
                "unsupported main entry parameter signature",
            ));
        }
        if main_fn.sig.rets.len() > 1
            || (main_fn.sig.rets.len() == 1 && !matches!(main_fn.sig.rets[0], Ty::I32 | Ty::I64))
        {
            return Err(unsupported(
                "main-entry",
                "unsupported main entry return type",
            ));
        }
    }

    // 1. Assign stable Mach-O symbol names for internal functions, imports, and data objects.
    let mut func_symbols = BTreeMap::new();
    let mut used_names: BTreeMap<String, usize> = BTreeMap::new();
    for func in &program.functions {
        if main_entry_func == Some(func.id) {
            func_symbols.insert(func.id, PRIVATE_ENTRY_BODY_SYM.to_owned());
            continue;
        }
        let raw_base = if func.name.is_empty() {
            format!("faber_fn_{}", func.id.0)
        } else {
            sanitize_symbol(&func.name)
        };
        let base = if is_reserved_entry_symbol(&raw_base) {
            format!("faber_user_{raw_base}")
        } else {
            raw_base
        };
        let count = used_names.entry(base.clone()).or_insert(0);
        let sym = if *count == 0 {
            format!("_{base}")
        } else {
            format!("_{base}_{}", func.id.0)
        };
        *count += 1;
        func_symbols.insert(func.id, sym);
    }

    let mut import_symbols = BTreeMap::new();
    for imp in &program.imports {
        import_symbols.insert(imp.id, format!("_{}", sanitize_symbol(&imp.name)));
    }

    let mut data_symbols = BTreeMap::new();
    for data in &program.data {
        let align = data.align.max(1);
        let sym = format!("Lfaber_data_{}", data.id.0);
        if data.readonly {
            let padded = align_up(const_data.len() as u32, align) as usize;
            const_data.resize(padded, 0);
            let offset = const_data.len() as u64;
            const_data.extend_from_slice(&data.bytes);
            symbols.push(DefinedSymbol {
                name: sym.clone(),
                section: SectionKind::Const,
                offset,
                global: false,
            });
        } else if data.bytes.iter().all(|&b| b == 0) {
            bss_align = bss_align.max(align);
            let offset = align_up(bss_size as u32, align) as u64;
            bss_size = offset + (data.bytes.len() as u64);
            symbols.push(DefinedSymbol {
                name: sym.clone(),
                section: SectionKind::Bss,
                offset,
                global: false,
            });
        } else {
            rw_data_align = rw_data_align.max(align);
            let padded = align_up(rw_data.len() as u32, align) as usize;
            rw_data.resize(padded, 0);
            let offset = rw_data.len() as u64;
            rw_data.extend_from_slice(&data.bytes);
            symbols.push(DefinedSymbol {
                name: sym.clone(),
                section: SectionKind::Data,
                offset,
                global: false,
            });
        }
        data_symbols.insert(data.id, sym);
    }

    // 2. Lower every function into `__TEXT,__text`.
    let mut func_offsets = BTreeMap::new();
    for func in &program.functions {
        let base_off = text.len() as u32;
        func_offsets.insert(func.id, u64::from(base_off));
        let sym = func_symbols[&func.id].clone();
        let is_global = main_entry_func != Some(func.id);
        symbols.push(DefinedSymbol {
            name: sym.clone(),
            section: SectionKind::Text,
            offset: u64::from(base_off),
            global: is_global,
        });

        let (fn_bytes, fn_relocs, fn_asm) = lower_function(
            program,
            func,
            &sym,
            base_off,
            opt,
            &func_symbols,
            &import_symbols,
            &data_symbols,
        )?;
        text.extend_from_slice(&fn_bytes);
        text_relocs.extend(fn_relocs);
        asm_parts.push(fn_asm);
    }

    // 3. Emit alias symbols for explicit non-`Main` `entries` if their name differs from the function symbol.
    for entry in &program.entries {
        if entry.kind == EntryKind::Main {
            continue;
        }
        let raw = sanitize_symbol(&entry.name);
        if is_reserved_entry_symbol(&raw) {
            continue;
        }
        let entry_sym = format!("_{raw}");
        let func_sym = &func_symbols[&entry.func];
        if &entry_sym != func_sym {
            symbols.push(DefinedSymbol {
                name: entry_sym,
                section: SectionKind::Text,
                offset: func_offsets[&entry.func],
                global: true,
            });
        }
    }

    // 4. Emit C-compatible `___faber_program_entry_v1` adapter if `EntryKind::Main` is present.
    if let Some(main_fid) = main_entry_func {
        let main_fn = program.function(main_fid).expect("validated main func");
        push_const_bytes(&mut const_data, &mut symbols, "Lfaber_tok_true", b"true", 1);
        push_const_bytes(
            &mut const_data,
            &mut symbols,
            "Lfaber_tok_false",
            b"false",
            1,
        );
        push_const_bytes(&mut const_data, &mut symbols, "Lfaber_tok_none", b"none", 1);
        push_const_bytes(
            &mut const_data,
            &mut symbols,
            "Lfaber_tok_tuple",
            b"tuple",
            1,
        );
        push_const_bytes(
            &mut const_data,
            &mut symbols,
            "Lfaber_main_exit_trap_msg",
            MAIN_EXIT_TRAP_MSG,
            1,
        );
        let base_off = text.len() as u32;
        symbols.push(DefinedSymbol {
            name: PROGRAM_ENTRY_SYM.to_owned(),
            section: SectionKind::Text,
            offset: u64::from(base_off),
            global: true,
        });
        let (ad_bytes, ad_relocs, ad_asm) = emit_entry_adapter(
            main_fn.sig.params.len() == 1,
            main_fn.sig.rets.first().copied(),
            base_off,
        )?;
        text.extend_from_slice(&ad_bytes);
        text_relocs.extend(ad_relocs);
        asm_parts.push(ad_asm);
    }

    Ok(CompiledProgram {
        macho: MachOInput {
            text,
            const_data,
            data: rw_data,
            data_align: rw_data_align,
            bss_size,
            bss_align,
            symbols,
            text_relocs,
            data_relocs,
        },
        asm: asm_parts.join("\n\n"),
        func_symbols,
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_function(
    program: &Program,
    func: &Function,
    func_sym: &str,
    base_text_offset: u32,
    opt: OptLevel,
    func_symbols: &BTreeMap<FuncId, String>,
    import_symbols: &BTreeMap<ImportId, String>,
    data_symbols: &BTreeMap<DataId, String>,
) -> Result<(Vec<u8>, Vec<TextReloc>, String), LowerError> {
    if func.sig.rets.len() > 2 {
        return Err(unsupported(
            "many-returns",
            format!(
                "function `{}` has {} returns (max 2)",
                func.name,
                func.sig.rets.len()
            ),
        ));
    }
    for &ty in &func.sig.params {
        check_supported_ty(ty)?;
    }
    for &ty in &func.sig.rets {
        check_supported_ty(ty)?;
    }

    let owned_opt_func;
    let func = if opt == OptLevel::Basic {
        let mut opt_func = optimize_function_lir(func);
        cse_non_imm12_consts(&mut opt_func);
        owned_opt_func = opt_func;
        &owned_opt_func
    } else {
        func
    };

    let block_order = order_blocks(func);
    let (mut plan, folds) = match opt {
        OptLevel::None => (AllocPlan::baseline(func), LocalFoldInfo::default()),
        OptLevel::Basic => {
            let imm_consts = compute_foldable_imm_consts(func);
            let mut elided_vals = compute_fused_elided_vals(func);
            elided_vals.extend(imm_consts.keys().copied());
            let plan = allocate_aarch64(func, &block_order, elided_vals);
            let folds = LocalFoldInfo {
                imm_consts,
                slot_load_alias: plan.slot_load_alias.clone(),
            };
            (plan, folds)
        }
    };

    // Reserve a 16-byte aligned outgoing stack-argument area at `[sp + 0 .. outgoing_arg_bytes]`
    // so spilled caller args never overlap local slots or spilled SSA values.
    let outgoing_arg_bytes = max_outgoing_arg_bytes(program, func);
    if outgoing_arg_bytes > 0 {
        for loc in plan.slot_locs.values_mut() {
            if let SlotLoc::Stack(off) = loc {
                *off += outgoing_arg_bytes;
            }
        }
        for loc in plan.val_locs.values_mut() {
            if let ValLoc::Stack(off) = loc {
                *off += outgoing_arg_bytes;
            }
        }
        plan.frame_size = align_up(plan.frame_size + outgoing_arg_bytes, 16);
    }

    let mut e = Emitter::new();
    let mut label_seq: u32 = 0;

    e.bind_label(func_sym);

    // Prologue: save fp/lr, save used callee-saved registers, allocate local frame.
    e.stp_pre(FP, LR, SP, -16);
    e.add_imm(FP, SP, 0);
    emit_save_callee_saved(&mut e, &plan.used_callee_saved);
    e.sub_sp(plan.frame_size, ADDR_SCRATCH0);

    // Zero-initialize unpromoted local stack slots (looped when > 128 B to handle large frames).
    if plan.slots_region_bytes > 0 {
        if plan.slots_region_bytes <= 128 {
            let mut zoff = 0u32;
            while zoff < plan.slots_region_bytes {
                store_frame_u64(&mut e, XZR, outgoing_arg_bytes + zoff);
                zoff += 8;
            }
        } else {
            let l_zero = fresh_label(&mut label_seq, "Lzero_slots");
            e.add_offset(ADDR_SCRATCH1, SP, outgoing_arg_bytes, ADDR_SCRATCH0);
            e.mov_imm64(SCRATCH0, u64::from(plan.slots_region_bytes / 8));
            e.bind_label(l_zero.clone());
            e.str_uoff(MemSize::B8, XZR, ADDR_SCRATCH1, 0);
            e.add_imm(ADDR_SCRATCH1, ADDR_SCRATCH1, 8);
            e.subs_imm_w(Width::X64, SCRATCH0, SCRATCH0, 1, false);
            e.b_cond_label(Cond::Ne, l_zero);
        }
    }
    // Zero-initialize promoted slot registers (preserving exact zero-init semantics).
    for &loc in plan.slot_locs.values() {
        if let SlotLoc::PromotedReg(r) = loc {
            e.mov_reg(Width::X64, r, XZR);
        }
    }

    // Move incoming Darwin AAPCS64 register and stack arguments into `bb0` parameter locations.
    let entry_block = func.block(BlockId(0)).expect("validated function has bb0");
    let entry_abi = compute_darwin_aapcs64_args(&func.sig.params);
    for (&(val, ty), &arg_loc) in entry_block.params.iter().zip(entry_abi.args.iter()) {
        match arg_loc {
            ArgLoc::FpReg(fp_reg) => {
                if matches!(ty, Ty::V128(_)) {
                    let ValLoc::Stack(off) = plan.val_locs[&val] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    store_frame_q(&mut e, fp_reg, off);
                } else {
                    let fp = fp_width(ty).expect("float arg loc matches float ty");
                    e.fmov_to_gpr(fp, SCRATCH0, fp_reg);
                    store_val(&mut e, &plan, val, SCRATCH0);
                }
            }
            ArgLoc::GprReg(gpr_reg) => {
                store_val(&mut e, &plan, val, gpr_reg);
            }
            ArgLoc::GprPair { lo, hi } => {
                i128_lower::store_i128_pair(&mut e, &plan, val, lo, hi);
            }
            ArgLoc::Stack { offset, ty: s_ty } => {
                if matches!(s_ty, Ty::V128(_)) {
                    let ValLoc::Stack(dst_off) = plan.val_locs[&val] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    load_base_q_any(&mut e, VEC_SCRATCH0, FP, 16 + offset);
                    store_frame_q(&mut e, VEC_SCRATCH0, dst_off);
                } else if s_ty == Ty::I128 {
                    i128_lower::load_i128_from_base(&mut e, &plan, val, FP, 16 + offset);
                } else {
                    let size = ty_mem_size(s_ty)?;
                    load_base_uoff_any(&mut e, size, SCRATCH0, FP, 16 + offset);
                    store_val(&mut e, &plan, val, SCRATCH0);
                }
            }
        }
    }

    // Identify loop headers (targets of backward edges in `block_order`) for 16-byte alignment.
    let mut loop_headers: BTreeSet<BlockId> = BTreeSet::new();
    if opt == OptLevel::Basic {
        let block_pos: BTreeMap<BlockId, usize> = block_order
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i))
            .collect();
        for (idx, &bb_id) in block_order.iter().enumerate() {
            let block = func.block(bb_id).expect("block exists");
            for target in term_targets(&block.term) {
                if block_pos.get(&target).is_some_and(|&tpos| tpos <= idx) {
                    loop_headers.insert(target);
                }
            }
        }
    }

    // Lower each basic block in cold-sunk order.
    for (idx, &bb_id) in block_order.iter().enumerate() {
        let next_bb = block_order.get(idx + 1).copied();
        let block = func.block(bb_id).expect("block exists");
        if loop_headers.contains(&bb_id) {
            e.align_to(16);
        }
        e.bind_label(bb_label(bb_id));

        // Check if we can fuse the last instruction with a conditional Branch terminator.
        let fused = if opt == OptLevel::Basic {
            try_match_fused_branch(&block.insts, &block.term, &plan)
        } else {
            None
        };

        let inst_count = if fused.is_some() {
            block.insts.len() - 1
        } else {
            block.insts.len()
        };

        let mut i = 0;
        while i < inst_count {
            if opt == OptLevel::Basic {
                // 1. Fuse `Sub(lhs, rhs) + Cmp(UGe|ULt, lhs, rhs) + Select` -> `subs; csel`.
                if i + 2 < inst_count
                    && let Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs,
                        rhs,
                    } = block.insts[i].op
                    && matches!(block.insts[i].results[0].1, Ty::I32 | Ty::I64)
                    && let Op::Cmp {
                        op: cmp_op @ (CmpOp::UGe | CmpOp::ULt),
                        lhs: clhs,
                        rhs: crhs,
                    } = block.insts[i + 1].op
                    && clhs == lhs
                    && crhs == rhs
                    && block.insts[i + 1].results.len() == 1
                {
                    let sub_val = block.insts[i].results[0].0;
                    let cond_val = block.insts[i + 1].results[0].0;
                    if plan.val_use_counts.get(&sub_val).copied().unwrap_or(0) == 1
                        && plan.val_use_counts.get(&cond_val).copied().unwrap_or(0) == 1
                        && let Op::Select {
                            cond,
                            when_true,
                            when_false,
                        } = block.insts[i + 2].op
                        && cond == cond_val
                        && ((when_true == sub_val && when_false != sub_val)
                            || (when_false == sub_val && when_true != sub_val))
                    {
                        let cmp_cond = if cmp_op == CmpOp::ULt {
                            Cond::Cc
                        } else {
                            Cond::Cs
                        };
                        let sel_res = block.insts[i + 2].results[0];
                        let coalesced_dst = coalesced_promoted_store_dst(
                            &block.insts,
                            i + 3,
                            inst_count,
                            sel_res.0,
                            &plan,
                        );
                        emit_fused_bin_select(
                            &mut e,
                            &plan,
                            &folds,
                            IntOvfOp::USubOvf,
                            lhs,
                            rhs,
                            sub_val,
                            cmp_cond,
                            sel_res,
                            when_true,
                            when_false,
                            coalesced_dst,
                        )?;
                        i += if coalesced_dst.is_some() { 4 } else { 3 };
                        continue;
                    }
                }

                // 2. Fuse `IntBinOvf(Add|Sub) + Select(ovf, res, other)` -> `adds/subs; csel`.
                if i + 1 < inst_count
                    && let Op::IntBinOvf {
                        op:
                            ovf_op @ (IntOvfOp::SAddOvf
                            | IntOvfOp::SSubOvf
                            | IntOvfOp::UAddOvf
                            | IntOvfOp::USubOvf),
                        lhs,
                        rhs,
                    } = block.insts[i].op
                    && block.insts[i].results.len() == 2
                    && matches!(block.insts[i].results[0].1, Ty::I32 | Ty::I64)
                {
                    let res_val = block.insts[i].results[0].0;
                    let ovf_val = block.insts[i].results[1].0;
                    if plan.val_use_counts.get(&res_val).copied().unwrap_or(0) == 1
                        && plan.val_use_counts.get(&ovf_val).copied().unwrap_or(0) == 1
                        && let Op::Select {
                            cond,
                            when_true,
                            when_false,
                        } = block.insts[i + 1].op
                        && cond == ovf_val
                        && ((when_true == res_val && when_false != res_val)
                            || (when_false == res_val && when_true != res_val))
                    {
                        let ovf_cond = match ovf_op {
                            IntOvfOp::SAddOvf | IntOvfOp::SSubOvf => Cond::Vs,
                            IntOvfOp::UAddOvf => Cond::Cs,
                            IntOvfOp::USubOvf => Cond::Cc,
                            _ => unreachable!(),
                        };
                        let sel_res = block.insts[i + 1].results[0];
                        let coalesced_dst = coalesced_promoted_store_dst(
                            &block.insts,
                            i + 2,
                            inst_count,
                            sel_res.0,
                            &plan,
                        );
                        emit_fused_bin_select(
                            &mut e,
                            &plan,
                            &folds,
                            ovf_op,
                            lhs,
                            rhs,
                            res_val,
                            ovf_cond,
                            sel_res,
                            when_true,
                            when_false,
                            coalesced_dst,
                        )?;
                        i += if coalesced_dst.is_some() { 3 } else { 2 };
                        continue;
                    }
                }

                // 3. Fuse `Cmp + Select` -> `cmp; csel` (+ optional promoted store coalescing).
                if i + 1 < inst_count
                    && let Op::Cmp { op, lhs, rhs } = block.insts[i].op
                    && !op.is_float()
                    && plan.val_types[&lhs] != Ty::I128
                    && block.insts[i].results.len() == 1
                {
                    let cond_val = block.insts[i].results[0].0;
                    if plan.val_use_counts.get(&cond_val).copied().unwrap_or(0) == 1
                        && let Op::Select {
                            cond,
                            when_true,
                            when_false,
                        } = block.insts[i + 1].op
                        && cond == cond_val
                        && !matches!(block.insts[i + 1].results[0].1, Ty::V128(_) | Ty::I128)
                    {
                        let sel_res = block.insts[i + 1].results[0];
                        let coalesced_dst = coalesced_promoted_store_dst(
                            &block.insts,
                            i + 2,
                            inst_count,
                            sel_res.0,
                            &plan,
                        );
                        emit_fused_cmp_select(
                            &mut e,
                            &plan,
                            &folds,
                            op,
                            lhs,
                            rhs,
                            sel_res,
                            when_true,
                            when_false,
                            coalesced_dst,
                        )?;
                        i += if coalesced_dst.is_some() { 3 } else { 2 };
                        continue;
                    }
                }

                // 4. Coalesce `IntBin(Add|Sub|Mul) + Store(promoted_slot)` directly into `sreg`.
                if i + 1 < inst_count
                    && let Op::IntBin {
                        op: bin_op @ (IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul),
                        lhs,
                        rhs,
                    } = block.insts[i].op
                    && matches!(block.insts[i].results[0].1, Ty::I32 | Ty::I64)
                {
                    let res_val = block.insts[i].results[0].0;
                    let ty = block.insts[i].results[0].1;
                    if let Some(sreg) = coalesced_promoted_store_dst(
                        &block.insts,
                        i + 1,
                        inst_count,
                        res_val,
                        &plan,
                    ) {
                        emit_int_add_sub_mul(&mut e, &plan, &folds, bin_op, ty, lhs, rhs, sreg)?;
                        i += 2;
                        continue;
                    }
                }
            }

            let inst = &block.insts[i];
            lower_inst(
                &mut e,
                program,
                &plan,
                &folds,
                &mut label_seq,
                &inst.results,
                &inst.op,
                func_symbols,
                import_symbols,
                data_symbols,
            )?;
            i += 1;
        }

        if let Some(kind) = fused {
            emit_fused_branch(&mut e, func, &plan, &folds, opt, kind, next_bb)?;
        } else {
            lower_term(
                &mut e,
                func,
                &plan,
                &folds,
                opt,
                next_bb,
                &mut label_seq,
                &block.term,
            )?;
        }
    }

    e.finish(base_text_offset)
        .map_err(|msg| unsupported("label-fixup", msg))
}

/// AArch64 12-bit immediate (optionally shifted left by 12, and optionally negated for `add`/`sub`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Imm12 {
    imm: u16,
    shift12: bool,
    neg: bool,
}

fn encode_imm12_signed(v: i64) -> Option<Imm12> {
    if (0..=4095).contains(&v) {
        return Some(Imm12 {
            imm: v as u16,
            shift12: false,
            neg: false,
        });
    }
    if v > 0 && (v & 0xfff) == 0 && (v >> 12) <= 4095 {
        return Some(Imm12 {
            imm: (v >> 12) as u16,
            shift12: true,
            neg: false,
        });
    }
    if let Some(pos) = v.checked_neg() {
        if (1..=4095).contains(&pos) {
            return Some(Imm12 {
                imm: pos as u16,
                shift12: false,
                neg: true,
            });
        }
        if (pos & 0xfff) == 0 && (pos >> 12) <= 4095 {
            return Some(Imm12 {
                imm: (pos >> 12) as u16,
                shift12: true,
                neg: true,
            });
        }
    }
    None
}

/// Sound local codegen folding tables computed for `OptLevel::Basic`:
/// - `imm_consts`: `Op::Const` values whose every use is a foldable AArch64 `imm12` RHS.
/// - `slot_load_alias`: intra-block `Op::Load`s from promoted slots that can read `sreg` directly.
#[derive(Debug, Default)]
pub(crate) struct LocalFoldInfo {
    imm_consts: BTreeMap<ValId, Imm12>,
    slot_load_alias: BTreeMap<ValId, Reg>,
}

/// Deduplicate non-`imm12` integer constants from `bb0` (which dominates every block) and within
/// each basic block so repeated large constants (like a modulus `1_000_000` in an unrolled loop)
/// are materialized once in a register rather than reloaded on every step.
fn cse_non_imm12_consts(func: &mut Function) {
    let const_key = |op: &Op, ty: Ty| -> Option<(Ty, u64)> {
        match *op {
            Op::Const(Constant::I32(v)) if encode_imm12_signed(i64::from(v)).is_none() => {
                Some((ty, (v as u32) as u64))
            }
            Op::Const(Constant::I64(v)) if encode_imm12_signed(v).is_none() => Some((ty, v as u64)),
            _ => None,
        }
    };

    let mut entry_consts: BTreeMap<(Ty, u64), ValId> = BTreeMap::new();
    let mut subst: BTreeMap<ValId, ValId> = BTreeMap::new();

    if let Some(bb0) = func.blocks.iter_mut().find(|b| b.id == BlockId(0)) {
        bb0.insts.retain(|inst| {
            if inst.results.len() == 1
                && let Some(key) = const_key(&inst.op, inst.results[0].1)
            {
                let vid = inst.results[0].0;
                if let Some(&existing) = entry_consts.get(&key) {
                    subst.insert(vid, existing);
                    return false;
                }
                entry_consts.insert(key, vid);
            }
            true
        });
    }

    for block in &mut func.blocks {
        if block.id == BlockId(0) {
            continue;
        }
        let mut local_consts: BTreeMap<(Ty, u64), ValId> = BTreeMap::new();
        block.insts.retain(|inst| {
            if inst.results.len() == 1
                && let Some(key) = const_key(&inst.op, inst.results[0].1)
            {
                let vid = inst.results[0].0;
                if let Some(&existing) = entry_consts.get(&key).or_else(|| local_consts.get(&key)) {
                    subst.insert(vid, existing);
                    return false;
                }
                local_consts.insert(key, vid);
            }
            true
        });
    }

    if subst.is_empty() {
        return;
    }
    let map_val = |v: &mut ValId| {
        if let Some(&rep) = subst.get(v) {
            *v = rep;
        }
    };
    for block in &mut func.blocks {
        for inst in &mut block.insts {
            rewrite_op_vals(&mut inst.op, &map_val);
        }
        rewrite_term_vals(&mut block.term, &map_val);
    }
}

fn rewrite_op_vals(op: &mut Op, f: &impl Fn(&mut ValId)) {
    match op {
        Op::Const(_) | Op::StackAddr(_) | Op::DataAddr(_) | Op::FuncAddr(_) | Op::Fence(_) => {}
        Op::PtrAdd { base, offset } => {
            f(base);
            f(offset);
        }
        Op::Load { addr, .. } => f(addr),
        Op::Store { addr, val, .. } => {
            f(addr);
            f(val);
        }
        Op::MemCopy { dst, src, len } => {
            f(dst);
            f(src);
            f(len);
        }
        Op::MemZero { dst, len } => {
            f(dst);
            f(len);
        }
        Op::IntBin { lhs, rhs, .. }
        | Op::IntBinOvf { lhs, rhs, .. }
        | Op::IntBinSat { lhs, rhs, .. }
        | Op::FloatBin { lhs, rhs, .. }
        | Op::Bit { lhs, rhs, .. }
        | Op::Cmp { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        Op::BitNot(src) | Op::Convert { src, .. } => f(src),
        Op::Select {
            cond,
            when_true,
            when_false,
        } => {
            f(cond);
            f(when_true);
            f(when_false);
        }
        Op::Call { args, .. } | Op::CallImport { args, .. } => {
            for a in args {
                f(a);
            }
        }
        Op::CallIndirect { callee, args, .. } => {
            f(callee);
            for a in args {
                f(a);
            }
        }
        Op::Fma { a, b, c } => {
            f(a);
            f(b);
            f(c);
        }
        Op::Atomic {
            addr,
            val,
            expected,
            ..
        } => {
            f(addr);
            if let Some(v) = val {
                f(v);
            }
            if let Some(ex) = expected {
                f(ex);
            }
        }
    }
}

fn rewrite_term_vals(term: &mut Term, f: &impl Fn(&mut ValId)) {
    match term {
        Term::Jump { args, .. } | Term::Return { vals: args } => {
            for a in args {
                f(a);
            }
        }
        Term::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            f(cond);
            for a in then_args {
                f(a);
            }
            for a in else_args {
                f(a);
            }
        }
        Term::Switch {
            val,
            cases,
            default_args,
            ..
        } => {
            f(val);
            for c in cases {
                for a in &mut c.args {
                    f(a);
                }
            }
            for a in default_args {
                f(a);
            }
        }
        Term::Trap { .. } | Term::Unreachable => {}
    }
}

fn term_used_vals(term: &Term) -> Vec<ValId> {
    match term {
        Term::Jump { args, .. } | Term::Return { vals: args } => args.clone(),
        Term::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let mut out = Vec::with_capacity(1 + then_args.len() + else_args.len());
            out.push(*cond);
            out.extend_from_slice(then_args);
            out.extend_from_slice(else_args);
            out
        }
        Term::Switch {
            val,
            cases,
            default_args,
            ..
        } => {
            let mut out = vec![*val];
            for c in cases {
                out.extend_from_slice(&c.args);
            }
            out.extend_from_slice(default_args);
            out
        }
        Term::Trap { .. } | Term::Unreachable => Vec::new(),
    }
}

/// Identify single-use `Cmp`, `Sub`, and `IntBinOvf` results guaranteed to be fused during
/// AArch64 lowering so they never occupy an allocated register or spill slot.
fn compute_fused_elided_vals(func: &Function) -> BTreeSet<ValId> {
    let mut val_types: BTreeMap<ValId, Ty> = BTreeMap::new();
    let mut use_counts: BTreeMap<ValId, usize> = BTreeMap::new();
    for block in &func.blocks {
        for &(v, ty) in &block.params {
            val_types.insert(v, ty);
        }
        for inst in &block.insts {
            for &(v, ty) in &inst.results {
                val_types.insert(v, ty);
            }
            for u in op_used_vals(&inst.op) {
                *use_counts.entry(u).or_insert(0) += 1;
            }
        }
        for u in term_used_vals(&block.term) {
            *use_counts.entry(u).or_insert(0) += 1;
        }
    }

    let mut elided = BTreeSet::new();
    for block in &func.blocks {
        let mut inst_count = block.insts.len();
        if let Term::Branch {
            cond,
            then_args,
            else_args,
            ..
        } = &block.term
            && then_args.is_empty()
            && else_args.is_empty()
            && use_counts.get(cond).copied().unwrap_or(0) == 1
            && let Some(last) = block.insts.last()
        {
            let matched = match &last.op {
                Op::IntBinOvf { op, .. }
                    if last.results.len() == 2
                        && last.results[1].0 == *cond
                        && matches!(last.results[0].1, Ty::I32 | Ty::I64)
                        && matches!(
                            op,
                            IntOvfOp::SAddOvf
                                | IntOvfOp::SSubOvf
                                | IntOvfOp::UAddOvf
                                | IntOvfOp::USubOvf
                        ) =>
                {
                    true
                }
                Op::Cmp { op, lhs, .. }
                    if !op.is_float()
                        && val_types[lhs] != Ty::I128
                        && last.results.len() == 1
                        && last.results[0].0 == *cond =>
                {
                    true
                }
                _ => false,
            };
            if matched {
                elided.insert(*cond);
                inst_count -= 1;
            }
        }

        let mut i = 0;
        while i < inst_count {
            if i + 2 < inst_count
                && let Op::IntBin {
                    op: IntBinOp::Sub,
                    lhs,
                    rhs,
                } = block.insts[i].op
                && matches!(block.insts[i].results[0].1, Ty::I32 | Ty::I64)
                && let Op::Cmp {
                    op: CmpOp::UGe | CmpOp::ULt,
                    lhs: clhs,
                    rhs: crhs,
                } = block.insts[i + 1].op
                && clhs == lhs
                && crhs == rhs
                && block.insts[i + 1].results.len() == 1
            {
                let sub_val = block.insts[i].results[0].0;
                let cond_val = block.insts[i + 1].results[0].0;
                if use_counts.get(&sub_val).copied().unwrap_or(0) == 1
                    && use_counts.get(&cond_val).copied().unwrap_or(0) == 1
                    && let Op::Select {
                        cond,
                        when_true,
                        when_false,
                    } = block.insts[i + 2].op
                    && cond == cond_val
                    && ((when_true == sub_val && when_false != sub_val)
                        || (when_false == sub_val && when_true != sub_val))
                {
                    elided.insert(sub_val);
                    elided.insert(cond_val);
                    i += 3;
                    continue;
                }
            }
            if i + 1 < inst_count
                && let Op::IntBinOvf {
                    op:
                        IntOvfOp::SAddOvf | IntOvfOp::SSubOvf | IntOvfOp::UAddOvf | IntOvfOp::USubOvf,
                    ..
                } = block.insts[i].op
                && block.insts[i].results.len() == 2
                && matches!(block.insts[i].results[0].1, Ty::I32 | Ty::I64)
            {
                let res_val = block.insts[i].results[0].0;
                let ovf_val = block.insts[i].results[1].0;
                if use_counts.get(&res_val).copied().unwrap_or(0) == 1
                    && use_counts.get(&ovf_val).copied().unwrap_or(0) == 1
                    && let Op::Select {
                        cond,
                        when_true,
                        when_false,
                    } = block.insts[i + 1].op
                    && cond == ovf_val
                    && ((when_true == res_val && when_false != res_val)
                        || (when_false == res_val && when_true != res_val))
                {
                    elided.insert(res_val);
                    elided.insert(ovf_val);
                    i += 2;
                    continue;
                }
            }
            if i + 1 < inst_count
                && let Op::Cmp { op, lhs, .. } = block.insts[i].op
                && !op.is_float()
                && val_types[&lhs] != Ty::I128
                && block.insts[i].results.len() == 1
            {
                let cond_val = block.insts[i].results[0].0;
                if use_counts.get(&cond_val).copied().unwrap_or(0) == 1
                    && let Op::Select { cond, .. } = block.insts[i + 1].op
                    && cond == cond_val
                    && !matches!(block.insts[i + 1].results[0].1, Ty::V128(_) | Ty::I128)
                {
                    elided.insert(cond_val);
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }
    }
    elided
}

/// Collect `Op::Const` values whose every use is an AArch64 foldable `imm12` RHS.
/// Negative `imm12` values are only folded into non-flag `IntBin::Add|Sub` (never `IntBinOvf` or
/// `Cmp`, where ARM64's carry flag semantics differ between `adds #(-k)` and `subs #k`).
fn compute_foldable_imm_consts(func: &Function) -> BTreeMap<ValId, Imm12> {
    let mut val_types: BTreeMap<ValId, Ty> = BTreeMap::new();
    let mut const_candidates: BTreeMap<ValId, Imm12> = BTreeMap::new();
    for block in &func.blocks {
        for &(v, ty) in &block.params {
            val_types.insert(v, ty);
        }
        for inst in &block.insts {
            for &(v, ty) in &inst.results {
                val_types.insert(v, ty);
            }
            match inst.op {
                Op::Const(Constant::I32(v)) => {
                    if let Some(imm) = encode_imm12_signed(i64::from(v)) {
                        const_candidates.insert(inst.results[0].0, imm);
                    }
                }
                Op::Const(Constant::I64(v)) => {
                    if let Some(imm) = encode_imm12_signed(v) {
                        const_candidates.insert(inst.results[0].0, imm);
                    }
                }
                _ => {}
            }
        }
    }

    let mut foldable_const_uses: BTreeSet<ValId> = BTreeSet::new();
    let mut non_foldable_const_uses: BTreeSet<ValId> = BTreeSet::new();

    for block in &func.blocks {
        for inst in &block.insts {
            match &inst.op {
                Op::IntBin {
                    op: IntBinOp::Add | IntBinOp::Sub,
                    lhs,
                    rhs,
                } if matches!(inst.results[0].1, Ty::I32 | Ty::I64) => {
                    non_foldable_const_uses.insert(*lhs);
                    if const_candidates.contains_key(rhs) {
                        foldable_const_uses.insert(*rhs);
                    }
                }
                Op::IntBinOvf {
                    op:
                        IntOvfOp::SAddOvf | IntOvfOp::SSubOvf | IntOvfOp::UAddOvf | IntOvfOp::USubOvf,
                    lhs,
                    rhs,
                } if matches!(inst.results[0].1, Ty::I32 | Ty::I64) => {
                    non_foldable_const_uses.insert(*lhs);
                    if let Some(imm) = const_candidates.get(rhs) {
                        if !imm.neg {
                            foldable_const_uses.insert(*rhs);
                        } else {
                            non_foldable_const_uses.insert(*rhs);
                        }
                    }
                }
                Op::Cmp { op, lhs, rhs }
                    if !op.is_float() && matches!(val_types.get(lhs), Some(Ty::I32 | Ty::I64)) =>
                {
                    non_foldable_const_uses.insert(*lhs);
                    if let Some(imm) = const_candidates.get(rhs) {
                        if !imm.neg {
                            foldable_const_uses.insert(*rhs);
                        } else {
                            non_foldable_const_uses.insert(*rhs);
                        }
                    }
                }
                other => {
                    for u in op_used_vals(other) {
                        non_foldable_const_uses.insert(u);
                    }
                }
            }
        }
        for u in term_used_vals(&block.term) {
            non_foldable_const_uses.insert(u);
        }
    }

    const_candidates
        .into_iter()
        .filter(|(v, _)| foldable_const_uses.contains(v) && !non_foldable_const_uses.contains(v))
        .collect()
}

fn coalesced_promoted_store_dst(
    insts: &[Inst],
    store_idx: usize,
    inst_count: usize,
    val_id: ValId,
    plan: &AllocPlan,
) -> Option<Reg> {
    if store_idx < inst_count
        && plan.val_use_counts.get(&val_id).copied().unwrap_or(0) == 1
        && let Op::Store {
            addr,
            offset: 0,
            val,
            flags,
        } = &insts[store_idx].op
        && !flags.volatile
        && *val == val_id
        && let Some(&slot_id) = plan.promoted_addr_of.get(addr)
        && let Some(&SlotLoc::PromotedReg(sreg)) = plan.slot_locs.get(&slot_id)
    {
        Some(sreg)
    } else {
        None
    }
}

fn resolve_jump_target(func: &Function, opt: OptLevel, mut target: BlockId) -> BlockId {
    if opt != OptLevel::Basic {
        return target;
    }
    let mut hops = 0;
    while hops < 8 {
        let Some(blk) = func.block(target) else {
            break;
        };
        if blk.insts.is_empty()
            && blk.params.is_empty()
            && let Term::Jump { target: next, args } = &blk.term
            && args.is_empty()
            && *next != target
        {
            target = *next;
            hops += 1;
        } else {
            break;
        }
    }
    target
}

fn emit_cond_branch_with_fallthrough(
    e: &mut Emitter,
    cond: Cond,
    then_bb: BlockId,
    else_bb: BlockId,
    next_bb: Option<BlockId>,
) {
    if Some(then_bb) == next_bb && Some(else_bb) != next_bb {
        e.b_cond_label(cond.invert(), bb_label(else_bb));
    } else {
        e.b_cond_label(cond, bb_label(then_bb));
        if Some(else_bb) != next_bb {
            e.b_label(bb_label(else_bb));
        }
    }
}

pub(crate) fn emit_trap_call(e: &mut Emitter, kind: TrapKind, site: u32) {
    e.mov_imm64(0, 0);
    e.mov_imm64(1, u64::from(trap_kind_code(kind)));
    e.mov_imm64(2, u64::from(site));
    e.bl_symbol(TRAP_KIND_SITE_SYM);
    e.brk(1);
}

#[allow(clippy::too_many_arguments)]
fn emit_int_add_sub_mul(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    op: IntBinOp,
    ty: Ty,
    lhs: ValId,
    rhs: ValId,
    dst: Reg,
) -> Result<(), LowerError> {
    let w = int_width(ty)?;
    let r_lhs = val_in_reg(e, plan, folds, lhs, SCRATCH0);
    if matches!(op, IntBinOp::Add | IntBinOp::Sub)
        && let Some(&imm) = folds.imm_consts.get(&rhs)
    {
        let do_sub = (op == IntBinOp::Sub) ^ imm.neg;
        if do_sub {
            e.sub_imm_w(w, dst, r_lhs, imm.imm, imm.shift12);
        } else {
            e.add_imm_w(w, dst, r_lhs, imm.imm, imm.shift12);
        }
        return Ok(());
    }
    let r_rhs = val_in_reg(e, plan, folds, rhs, SCRATCH1);
    match op {
        IntBinOp::Add => e.add_reg(w, dst, r_lhs, r_rhs),
        IntBinOp::Sub => e.sub_reg(w, dst, r_lhs, r_rhs),
        IntBinOp::Mul => e.mul_reg(w, dst, r_lhs, r_rhs),
        _ => unreachable!(),
    }
    Ok(())
}

fn emit_int_cmp(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    op: CmpOp,
    lhs: ValId,
    rhs: ValId,
) -> Result<Cond, LowerError> {
    let ty = plan.val_types[&lhs];
    let w = int_width(ty)?;
    let (signed, cond) = int_cmp_cond(op);
    if matches!(ty, Ty::I8 | Ty::I16) {
        load_val(e, plan, folds, lhs, SCRATCH0);
        load_val(e, plan, folds, rhs, SCRATCH1);
        if signed {
            sign_extend_narrow(e, ty, SCRATCH0);
            sign_extend_narrow(e, ty, SCRATCH1);
        } else {
            zero_extend_narrow(e, ty, SCRATCH0);
            zero_extend_narrow(e, ty, SCRATCH1);
        }
        e.cmp_reg(w, SCRATCH0, SCRATCH1);
    } else {
        let r_lhs = val_in_reg(e, plan, folds, lhs, SCRATCH0);
        if let Some(&imm) = folds.imm_consts.get(&rhs)
            && !imm.neg
        {
            e.cmp_imm(w, r_lhs, imm.imm, imm.shift12);
        } else {
            let r_rhs = val_in_reg(e, plan, folds, rhs, SCRATCH1);
            e.cmp_reg(w, r_lhs, r_rhs);
        }
    }
    Ok(cond)
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_bin_select(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    op: IntOvfOp,
    lhs: ValId,
    rhs: ValId,
    res_val: ValId,
    flag_cond: Cond,
    select_result: (ValId, Ty),
    when_true: ValId,
    when_false: ValId,
    coalesced_dst: Option<Reg>,
) -> Result<(), LowerError> {
    let (sel_val, ty) = select_result;
    check_supported_ty(ty)?;
    let w = int_width(ty)?;
    let other_val = if when_true == res_val {
        when_false
    } else {
        when_true
    };
    let r_lhs = val_in_reg(e, plan, folds, lhs, SCRATCH0);
    let r_other = val_in_reg(e, plan, folds, other_val, SCRATCH3);
    if let Some(&imm) = folds.imm_consts.get(&rhs)
        && !imm.neg
    {
        match op {
            IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => {
                e.adds_imm_w(w, SCRATCH2, r_lhs, imm.imm, imm.shift12);
            }
            IntOvfOp::SSubOvf | IntOvfOp::USubOvf => {
                e.subs_imm_w(w, SCRATCH2, r_lhs, imm.imm, imm.shift12);
            }
            _ => unreachable!(),
        }
    } else {
        let r_rhs = val_in_reg(e, plan, folds, rhs, SCRATCH1);
        match op {
            IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => e.adds_reg(w, SCRATCH2, r_lhs, r_rhs),
            IntOvfOp::SSubOvf | IntOvfOp::USubOvf => e.subs_reg(w, SCRATCH2, r_lhs, r_rhs),
            _ => unreachable!(),
        }
    }
    let r_out = coalesced_dst.unwrap_or_else(|| dest_reg_or(plan, sel_val, SCRATCH2));
    if when_true == res_val {
        e.csel(w, r_out, SCRATCH2, r_other, flag_cond);
    } else {
        e.csel(w, r_out, r_other, SCRATCH2, flag_cond);
    }
    if coalesced_dst.is_none() {
        store_if_spilled(e, plan, sel_val, r_out);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_cmp_select(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    cmp_op: CmpOp,
    lhs: ValId,
    rhs: ValId,
    result: (ValId, Ty),
    when_true: ValId,
    when_false: ValId,
    coalesced_dst: Option<Reg>,
) -> Result<(), LowerError> {
    let (sel_val, ty) = result;
    check_supported_ty(ty)?;
    let w = if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::F32) {
        Width::W32
    } else {
        Width::X64
    };
    let cond = emit_int_cmp(e, plan, folds, cmp_op, lhs, rhs)?;
    // `ldr`, `mov`, and `add` (non-S) never modify NZCV flags on AArch64.
    let r_true = val_in_reg(e, plan, folds, when_true, SCRATCH2);
    let r_false = val_in_reg(e, plan, folds, when_false, SCRATCH3);
    let r_out = coalesced_dst.unwrap_or_else(|| dest_reg_or(plan, sel_val, SCRATCH0));
    e.csel(w, r_out, r_true, r_false, cond);
    if coalesced_dst.is_none() {
        store_if_spilled(e, plan, sel_val, r_out);
    }
    Ok(())
}

enum FusedBranch<'a> {
    IntOvf {
        inst: &'a Inst,
        cond: Cond,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    IntCmp {
        op: CmpOp,
        lhs: ValId,
        rhs: ValId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
}

fn try_match_fused_branch<'a>(
    insts: &'a [Inst],
    term: &Term,
    plan: &AllocPlan,
) -> Option<FusedBranch<'a>> {
    let Term::Branch {
        cond,
        then_bb,
        then_args,
        else_bb,
        else_args,
    } = term
    else {
        return None;
    };
    if !then_args.is_empty() || !else_args.is_empty() {
        return None;
    }
    if plan.val_use_counts.get(cond).copied().unwrap_or(0) != 1 {
        return None;
    }
    let last = insts.last()?;
    match &last.op {
        Op::IntBinOvf { op, .. } if last.results.len() == 2 && last.results[1].0 == *cond => {
            let ty = last.results[0].1;
            if !matches!(ty, Ty::I32 | Ty::I64) {
                return None;
            }
            let br_cond = match op {
                IntOvfOp::SAddOvf | IntOvfOp::SSubOvf => Cond::Vs,
                IntOvfOp::UAddOvf => Cond::Cs,
                IntOvfOp::USubOvf => Cond::Cc,
                IntOvfOp::SMulOvf | IntOvfOp::UMulOvf => return None,
            };
            Some(FusedBranch::IntOvf {
                inst: last,
                cond: br_cond,
                then_bb: *then_bb,
                else_bb: *else_bb,
            })
        }
        Op::Cmp { op, lhs, rhs }
            if !op.is_float()
                && plan.val_types[lhs] != Ty::I128
                && last.results.len() == 1
                && last.results[0].0 == *cond =>
        {
            Some(FusedBranch::IntCmp {
                op: *op,
                lhs: *lhs,
                rhs: *rhs,
                then_bb: *then_bb,
                else_bb: *else_bb,
            })
        }
        _ => None,
    }
}

fn emit_fused_branch(
    e: &mut Emitter,
    func: &Function,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    opt: OptLevel,
    fused: FusedBranch<'_>,
    next_bb: Option<BlockId>,
) -> Result<(), LowerError> {
    match fused {
        FusedBranch::IntOvf {
            inst,
            cond,
            then_bb,
            else_bb,
        } => {
            let Op::IntBinOvf { op, lhs, rhs } = &inst.op else {
                unreachable!()
            };
            let (res_val, ty) = inst.results[0];
            let w = int_width(ty)?;
            let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
            let r_dst = dest_reg_or(plan, res_val, SCRATCH2);
            if let Some(&imm) = folds.imm_consts.get(rhs)
                && !imm.neg
            {
                match op {
                    IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => {
                        e.adds_imm_w(w, r_dst, r_lhs, imm.imm, imm.shift12);
                    }
                    IntOvfOp::SSubOvf | IntOvfOp::USubOvf => {
                        e.subs_imm_w(w, r_dst, r_lhs, imm.imm, imm.shift12);
                    }
                    _ => unreachable!(),
                }
            } else {
                let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                match op {
                    IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => e.adds_reg(w, r_dst, r_lhs, r_rhs),
                    IntOvfOp::SSubOvf | IntOvfOp::USubOvf => e.subs_reg(w, r_dst, r_lhs, r_rhs),
                    _ => unreachable!(),
                }
            }
            if let ValLoc::Stack(off) = plan.val_locs[&res_val] {
                store_frame_u64(e, r_dst, off);
            }
            let then_bb = resolve_jump_target(func, opt, then_bb);
            let else_bb = resolve_jump_target(func, opt, else_bb);
            emit_cond_branch_with_fallthrough(e, cond, then_bb, else_bb, next_bb);
        }
        FusedBranch::IntCmp {
            op,
            lhs,
            rhs,
            then_bb,
            else_bb,
        } => {
            let cond = emit_int_cmp(e, plan, folds, op, lhs, rhs)?;
            let then_bb = resolve_jump_target(func, opt, then_bb);
            let else_bb = resolve_jump_target(func, opt, else_bb);
            emit_cond_branch_with_fallthrough(e, cond, then_bb, else_bb, next_bb);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_inst(
    e: &mut Emitter,
    program: &Program,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    label_seq: &mut u32,
    results: &[(ValId, Ty)],
    op: &Op,
    func_symbols: &BTreeMap<FuncId, String>,
    import_symbols: &BTreeMap<ImportId, String>,
    data_symbols: &BTreeMap<DataId, String>,
) -> Result<(), LowerError> {
    for &(_, ty) in results {
        check_supported_ty(ty)?;
    }

    match op {
        Op::Const(c) => {
            let (res_val, _) = results[0];
            if let Constant::I128(v) = *c {
                i128_lower::lower_i128_const(e, plan, res_val, v);
                return Ok(());
            }
            if folds.imm_consts.contains_key(&res_val) {
                return Ok(());
            }
            let bits: u64 = match *c {
                Constant::I8(v) => (v as u8) as u64,
                Constant::I16(v) => (v as u16) as u64,
                Constant::I32(v) => (v as u32) as u64,
                Constant::I64(v) => v as u64,
                Constant::F32(v) => u64::from(v.to_bits()),
                Constant::F64(v) => v.to_bits(),
                Constant::NullPtr => 0,
                other => {
                    return Err(unsupported(
                        "const",
                        format!("constant `{other:?}` not yet supported"),
                    ));
                }
            };
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.mov_imm64(dst, bits);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::StackAddr(slot_id) => {
            let (res_val, _) = results[0];
            if plan.promoted_addr_of.contains_key(&res_val) {
                return Ok(());
            }
            let SlotLoc::Stack(slot_off) = plan.slot_locs[slot_id] else {
                unreachable!("non-promoted StackAddr must have stack offset");
            };
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.add_offset(dst, SP, slot_off, ADDR_SCRATCH0);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::DataAddr(data_id) => {
            let (res_val, _) = results[0];
            let sym = data_symbols[data_id].clone();
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.adrp_add_symbol(dst, sym);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::FuncAddr(func_id) => {
            let (res_val, _) = results[0];
            let sym = func_symbols[func_id].clone();
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.adrp_add_symbol(dst, sym);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::PtrAdd { base, offset } => {
            let (res_val, _) = results[0];
            let r_base = val_in_reg(e, plan, folds, *base, SCRATCH0);
            let r_off = val_in_reg(e, plan, folds, *offset, SCRATCH1);
            let dst = dest_reg_or(plan, res_val, SCRATCH2);
            e.add_reg(Width::X64, dst, r_base, r_off);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Load {
            addr, offset, ty, ..
        } => {
            let (res_val, _) = results[0];
            if folds.slot_load_alias.contains_key(&res_val) {
                return Ok(());
            }
            if let Some(&slot_id) = plan.promoted_addr_of.get(addr) {
                let SlotLoc::PromotedReg(sreg) = plan.slot_locs[&slot_id] else {
                    unreachable!()
                };
                let dst = dest_reg_or(plan, res_val, SCRATCH0);
                match ty {
                    Ty::I8 => e.uxtb(dst, sreg),
                    Ty::I16 => e.uxth(dst, sreg),
                    Ty::I32 | Ty::F32 => e.mov_reg(Width::W32, dst, sreg),
                    _ => {
                        if dst != sreg {
                            e.mov_reg(Width::X64, dst, sreg);
                        }
                    }
                }
                store_if_spilled(e, plan, res_val, dst);
                return Ok(());
            }
            if matches!(ty, Ty::V128(_)) {
                let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH0);
                let base_reg = apply_signed_offset(e, r_addr, *offset, SCRATCH1);
                e.ldr_q_uoff(VEC_SCRATCH0, base_reg, 0);
                let ValLoc::Stack(off) = plan.val_locs[&res_val] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                store_frame_q(e, VEC_SCRATCH0, off);
                return Ok(());
            }
            if *ty == Ty::I128 {
                i128_lower::lower_i128_load(e, plan, folds, res_val, *addr, *offset);
                return Ok(());
            }
            let size = ty_mem_size(*ty)?;
            let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH0);
            let base_reg = apply_signed_offset(e, r_addr, *offset, SCRATCH1);
            let dst = dest_reg_or(plan, res_val, SCRATCH2);
            e.ldr_uoff(size, dst, base_reg, 0);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Store {
            addr, offset, val, ..
        } => {
            let val_ty = plan.val_types[val];
            if matches!(val_ty, Ty::V128(_)) {
                let ValLoc::Stack(off) = plan.val_locs[val] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                load_frame_q(e, VEC_SCRATCH0, off);
                let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH0);
                let base_reg = apply_signed_offset(e, r_addr, *offset, SCRATCH1);
                e.str_q_uoff(VEC_SCRATCH0, base_reg, 0);
                return Ok(());
            }
            if let Some(&slot_id) = plan.promoted_addr_of.get(addr) {
                let SlotLoc::PromotedReg(sreg) = plan.slot_locs[&slot_id] else {
                    unreachable!()
                };
                let r_val = val_in_reg(e, plan, folds, *val, SCRATCH0);
                match val_ty {
                    Ty::I8 => e.uxtb(sreg, r_val),
                    Ty::I16 => e.uxth(sreg, r_val),
                    Ty::I32 | Ty::F32 => {
                        if sreg != r_val {
                            e.mov_reg(Width::W32, sreg, r_val);
                        }
                    }
                    _ => {
                        if sreg != r_val {
                            e.mov_reg(Width::X64, sreg, r_val);
                        }
                    }
                }
                return Ok(());
            }
            if val_ty == Ty::I128 {
                i128_lower::lower_i128_store(e, plan, folds, *addr, *offset, *val);
                return Ok(());
            }
            let size = ty_mem_size(val_ty)?;
            let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH0);
            let r_val = val_in_reg(e, plan, folds, *val, SCRATCH1);
            let base_reg = apply_signed_offset(e, r_addr, *offset, SCRATCH2);
            e.str_uoff(size, r_val, base_reg, 0);
        }

        Op::Fence(_) => {
            e.dmb_ish();
        }

        Op::MemCopy { dst, src, len } => {
            let l_loop = fresh_label(label_seq, "Lmemcpy_loop");
            let l_done = fresh_label(label_seq, "Lmemcpy_done");
            load_val(e, plan, folds, *dst, SCRATCH0);
            load_val(e, plan, folds, *src, SCRATCH1);
            load_val(e, plan, folds, *len, SCRATCH2);
            e.cbz_label(Width::X64, SCRATCH2, l_done.clone());
            e.bind_label(l_loop.clone());
            e.ldrb_post1(SCRATCH3, SCRATCH1);
            e.strb_post1(SCRATCH3, SCRATCH0);
            e.subs_imm_w(Width::X64, SCRATCH2, SCRATCH2, 1, false);
            e.b_cond_label(Cond::Ne, l_loop);
            e.bind_label(l_done);
        }

        Op::MemZero { dst, len } => {
            let l_loop = fresh_label(label_seq, "Lmemzero_loop");
            let l_done = fresh_label(label_seq, "Lmemzero_done");
            load_val(e, plan, folds, *dst, SCRATCH0);
            load_val(e, plan, folds, *len, SCRATCH1);
            e.cbz_label(Width::X64, SCRATCH1, l_done.clone());
            e.bind_label(l_loop.clone());
            e.strb_post1(XZR, SCRATCH0);
            e.subs_imm_w(Width::X64, SCRATCH1, SCRATCH1, 1, false);
            e.b_cond_label(Cond::Ne, l_loop);
            e.bind_label(l_done);
        }

        Op::IntBin { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            if ty == Ty::I128 {
                i128_lower::lower_i128_int_bin(e, plan, label_seq, *op, res_val, *lhs, *rhs);
                return Ok(());
            }
            let width = int_width(ty)?;
            match op {
                IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul => {
                    let dst = dest_reg_or(plan, res_val, SCRATCH2);
                    emit_int_add_sub_mul(e, plan, folds, *op, ty, *lhs, *rhs, dst)?;
                    mask_narrow(e, ty, dst);
                    store_if_spilled(e, plan, res_val, dst);
                }
                IntBinOp::UDiv | IntBinOp::URem => {
                    load_val(e, plan, folds, *lhs, SCRATCH0);
                    load_val(e, plan, folds, *rhs, SCRATCH1);
                    zero_extend_narrow(e, ty, SCRATCH0);
                    zero_extend_narrow(e, ty, SCRATCH1);
                    let l_ok = fresh_label(label_seq, "Ludiv_ok");
                    e.cbnz_label(width, SCRATCH1, l_ok.clone());
                    emit_trap_call(e, TrapKind::DivisionByZero, 0);
                    e.bind_label(l_ok);
                    let dst = dest_reg_or(plan, res_val, SCRATCH2);
                    if *op == IntBinOp::UDiv {
                        e.udiv(width, dst, SCRATCH0, SCRATCH1);
                    } else {
                        e.udiv(width, SCRATCH3, SCRATCH0, SCRATCH1);
                        e.msub(width, dst, SCRATCH3, SCRATCH1, SCRATCH0);
                    }
                    mask_narrow(e, ty, dst);
                    store_if_spilled(e, plan, res_val, dst);
                }
                IntBinOp::SDivFloor | IntBinOp::SRemFloor => {
                    load_val(e, plan, folds, *lhs, SCRATCH0);
                    load_val(e, plan, folds, *rhs, SCRATCH1);
                    sign_extend_narrow(e, ty, SCRATCH0);
                    sign_extend_narrow(e, ty, SCRATCH1);
                    let l_nz = fresh_label(label_seq, "Lsdiv_nz");
                    e.cbnz_label(width, SCRATCH1, l_nz.clone());
                    emit_trap_call(e, TrapKind::DivisionByZero, 0);
                    e.bind_label(l_nz);
                    if *op == IntBinOp::SDivFloor {
                        let l_norm = fresh_label(label_seq, "Lsdiv_norm");
                        let min_val: i64 = match ty {
                            Ty::I8 => i64::from(i8::MIN),
                            Ty::I16 => i64::from(i16::MIN),
                            Ty::I32 => i64::from(i32::MIN),
                            Ty::I64 => i64::MIN,
                            _ => unreachable!(),
                        };
                        e.mov_imm64(SCRATCH3, (-1i64) as u64);
                        e.cmp_reg(width, SCRATCH1, SCRATCH3);
                        e.b_cond_label(Cond::Ne, l_norm.clone());
                        e.mov_imm64(SCRATCH3, min_val as u64);
                        e.cmp_reg(width, SCRATCH0, SCRATCH3);
                        e.b_cond_label(Cond::Ne, l_norm.clone());
                        emit_trap_call(e, TrapKind::StoreOverflow, 0);
                        e.bind_label(l_norm);
                    }
                    e.sdiv(width, SCRATCH2, SCRATCH0, SCRATCH1);
                    e.msub(width, SCRATCH3, SCRATCH2, SCRATCH1, SCRATCH0);
                    e.eor_reg(width, SCRATCH4, SCRATCH0, SCRATCH1);
                    e.cmp_reg(width, SCRATCH4, XZR);
                    e.cset(SCRATCH4, Cond::Lt);
                    e.cmp_reg(width, SCRATCH3, XZR);
                    e.cset(ADDR_SCRATCH0, Cond::Ne);
                    e.and_reg(Width::W32, SCRATCH4, SCRATCH4, ADDR_SCRATCH0);
                    e.cmp_reg(Width::W32, SCRATCH4, XZR);
                    if *op == IntBinOp::SDivFloor {
                        e.sub_imm_w(width, ADDR_SCRATCH1, SCRATCH2, 1, false);
                        e.csel(width, SCRATCH2, ADDR_SCRATCH1, SCRATCH2, Cond::Ne);
                    } else {
                        e.add_reg(width, ADDR_SCRATCH1, SCRATCH3, SCRATCH1);
                        e.csel(width, SCRATCH2, ADDR_SCRATCH1, SCRATCH3, Cond::Ne);
                    }
                    mask_narrow(e, ty, SCRATCH2);
                    store_val(e, plan, res_val, SCRATCH2);
                }
            }
        }

        Op::IntBinOvf { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            let (ovf_val, _) = results[1];
            if ty == Ty::I128 {
                i128_lower::lower_i128_int_ovf(e, plan, *op, res_val, ovf_val, *lhs, *rhs);
                return Ok(());
            }

            match (op, ty) {
                (
                    IntOvfOp::SAddOvf | IntOvfOp::SSubOvf | IntOvfOp::UAddOvf | IntOvfOp::USubOvf,
                    Ty::I32 | Ty::I64,
                ) => {
                    let w = int_width(ty)?;
                    let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
                    let r_dst = dest_reg_or(plan, res_val, SCRATCH2);
                    if let Some(&imm) = folds.imm_consts.get(rhs)
                        && !imm.neg
                    {
                        match op {
                            IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => {
                                e.adds_imm_w(w, r_dst, r_lhs, imm.imm, imm.shift12);
                            }
                            IntOvfOp::SSubOvf | IntOvfOp::USubOvf => {
                                e.subs_imm_w(w, r_dst, r_lhs, imm.imm, imm.shift12);
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                        match op {
                            IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => {
                                e.adds_reg(w, r_dst, r_lhs, r_rhs);
                            }
                            IntOvfOp::SSubOvf | IntOvfOp::USubOvf => {
                                e.subs_reg(w, r_dst, r_lhs, r_rhs);
                            }
                            _ => unreachable!(),
                        }
                    }
                    let cond = match op {
                        IntOvfOp::SAddOvf | IntOvfOp::SSubOvf => Cond::Vs,
                        IntOvfOp::UAddOvf => Cond::Cs,
                        IntOvfOp::USubOvf => Cond::Cc,
                        _ => unreachable!(),
                    };
                    let ovf_dst = dest_reg_or(plan, ovf_val, SCRATCH3);
                    e.cset(ovf_dst, cond);
                    store_if_spilled(e, plan, res_val, r_dst);
                    store_if_spilled(e, plan, ovf_val, ovf_dst);
                }
                _ => {
                    load_val(e, plan, folds, *lhs, SCRATCH0);
                    load_val(e, plan, folds, *rhs, SCRATCH1);
                    match (op, ty) {
                        (IntOvfOp::SMulOvf, Ty::I32) => {
                            e.sxtw(SCRATCH0, SCRATCH0);
                            e.sxtw(SCRATCH1, SCRATCH1);
                            e.mul_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                            e.sxtw(SCRATCH4, SCRATCH2);
                            e.cmp_reg(Width::X64, SCRATCH2, SCRATCH4);
                            e.cset(SCRATCH3, Cond::Ne);
                            e.mov_reg(Width::W32, SCRATCH2, SCRATCH2);
                        }
                        (IntOvfOp::SMulOvf, Ty::I64) => {
                            e.mul_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                            e.smulh(SCRATCH4, SCRATCH0, SCRATCH1);
                            e.asr_imm64(ADDR_SCRATCH0, SCRATCH2, 63);
                            e.cmp_reg(Width::X64, SCRATCH4, ADDR_SCRATCH0);
                            e.cset(SCRATCH3, Cond::Ne);
                        }
                        (IntOvfOp::UMulOvf, Ty::I32) => {
                            e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
                            e.mov_reg(Width::W32, SCRATCH1, SCRATCH1);
                            e.mul_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                            e.mov_reg(Width::W32, SCRATCH4, SCRATCH2);
                            e.cmp_reg(Width::X64, SCRATCH2, SCRATCH4);
                            e.cset(SCRATCH3, Cond::Ne);
                            e.mov_reg(Width::W32, SCRATCH2, SCRATCH2);
                        }
                        (IntOvfOp::UMulOvf, Ty::I64) => {
                            e.mul_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                            e.umulh(SCRATCH4, SCRATCH0, SCRATCH1);
                            e.cmp_reg(Width::X64, SCRATCH4, XZR);
                            e.cset(SCRATCH3, Cond::Ne);
                        }
                        (
                            IntOvfOp::SAddOvf | IntOvfOp::SSubOvf | IntOvfOp::SMulOvf,
                            Ty::I8 | Ty::I16,
                        ) => {
                            sign_extend_narrow(e, ty, SCRATCH0);
                            sign_extend_narrow(e, ty, SCRATCH1);
                            match op {
                                IntOvfOp::SAddOvf => {
                                    e.add_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                                }
                                IntOvfOp::SSubOvf => {
                                    e.sub_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                                }
                                IntOvfOp::SMulOvf => {
                                    e.mul_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                                }
                                _ => unreachable!(),
                            }
                            e.mov_reg(Width::X64, SCRATCH4, SCRATCH2);
                            sign_extend_narrow(e, ty, SCRATCH4);
                            e.cmp_reg(Width::X64, SCRATCH2, SCRATCH4);
                            e.cset(SCRATCH3, Cond::Ne);
                            mask_narrow(e, ty, SCRATCH2);
                        }
                        (
                            IntOvfOp::UAddOvf | IntOvfOp::USubOvf | IntOvfOp::UMulOvf,
                            Ty::I8 | Ty::I16,
                        ) => {
                            zero_extend_narrow(e, ty, SCRATCH0);
                            zero_extend_narrow(e, ty, SCRATCH1);
                            match op {
                                IntOvfOp::UAddOvf => {
                                    e.add_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                                }
                                IntOvfOp::USubOvf => {
                                    e.sub_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                                }
                                IntOvfOp::UMulOvf => {
                                    e.mul_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                                }
                                _ => unreachable!(),
                            }
                            e.mov_reg(Width::X64, SCRATCH4, SCRATCH2);
                            mask_narrow(e, ty, SCRATCH4);
                            e.cmp_reg(Width::X64, SCRATCH2, SCRATCH4);
                            e.cset(SCRATCH3, Cond::Ne);
                            mask_narrow(e, ty, SCRATCH2);
                        }
                        _ => {
                            return Err(unsupported(
                                "int-ovf",
                                format!("overflow op {op:?} on {ty:?} not supported"),
                            ));
                        }
                    }
                    store_val(e, plan, res_val, SCRATCH2);
                    store_val(e, plan, ovf_val, SCRATCH3);
                }
            }
        }

        Op::IntBinSat { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            if ty == Ty::I128 {
                i128_lower::lower_i128_int_sat(e, plan, *op, res_val, *lhs, *rhs);
                return Ok(());
            }
            load_val(e, plan, folds, *lhs, SCRATCH0);
            load_val(e, plan, folds, *rhs, SCRATCH1);
            lower_int_sat(e, *op, ty)?;
            store_val(e, plan, res_val, SCRATCH2);
        }

        Op::FloatBin { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            let fp = fp_width(ty)
                .ok_or_else(|| unsupported("float-bin", format!("non-float ty `{ty:?}`")))?;
            let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
            let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
            e.fmov_from_gpr(fp, FP_SCRATCH0, r_lhs);
            e.fmov_from_gpr(fp, FP_SCRATCH1, r_rhs);
            match op {
                FloatBinOp::Add => e.fadd(fp, FP_SCRATCH2, FP_SCRATCH0, FP_SCRATCH1),
                FloatBinOp::Sub => e.fsub(fp, FP_SCRATCH2, FP_SCRATCH0, FP_SCRATCH1),
                FloatBinOp::Mul => e.fmul(fp, FP_SCRATCH2, FP_SCRATCH0, FP_SCRATCH1),
                FloatBinOp::Div => e.fdiv(fp, FP_SCRATCH2, FP_SCRATCH0, FP_SCRATCH1),
            }
            let dst = dest_reg_or(plan, res_val, SCRATCH2);
            e.fmov_to_gpr(fp, dst, FP_SCRATCH2);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Fma { a, b, c } => {
            let (res_val, ty) = results[0];
            let fp =
                fp_width(ty).ok_or_else(|| unsupported("fma", format!("non-float ty `{ty:?}`")))?;
            let r_a = val_in_reg(e, plan, folds, *a, SCRATCH0);
            e.fmov_from_gpr(fp, FP_SCRATCH0, r_a);
            let r_b = val_in_reg(e, plan, folds, *b, SCRATCH0);
            e.fmov_from_gpr(fp, FP_SCRATCH1, r_b);
            let r_c = val_in_reg(e, plan, folds, *c, SCRATCH0);
            e.fmov_from_gpr(fp, FP_SCRATCH2, r_c);
            e.fmadd(fp, FP_SCRATCH0, FP_SCRATCH0, FP_SCRATCH1, FP_SCRATCH2);
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.fmov_to_gpr(fp, dst, FP_SCRATCH0);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Bit { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            if ty == Ty::I128 {
                i128_lower::lower_i128_bit(e, plan, label_seq, *op, res_val, *lhs, *rhs);
                return Ok(());
            }
            let w = int_width(ty)?;
            if matches!(ty, Ty::I32 | Ty::I64) {
                let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
                let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                let dst = dest_reg_or(plan, res_val, SCRATCH2);
                match op {
                    BitOp::And => e.and_reg(w, dst, r_lhs, r_rhs),
                    BitOp::Or => e.orr_reg(w, dst, r_lhs, r_rhs),
                    BitOp::Xor => e.eor_reg(w, dst, r_lhs, r_rhs),
                    BitOp::Shl => e.lslv(w, dst, r_lhs, r_rhs),
                    BitOp::LShr => e.lsrv(w, dst, r_lhs, r_rhs),
                    BitOp::AShr => e.asrv(w, dst, r_lhs, r_rhs),
                }
                store_if_spilled(e, plan, res_val, dst);
            } else {
                load_val(e, plan, folds, *lhs, SCRATCH0);
                load_val(e, plan, folds, *rhs, SCRATCH1);
                match op {
                    BitOp::And => e.and_reg(w, SCRATCH2, SCRATCH0, SCRATCH1),
                    BitOp::Or => e.orr_reg(w, SCRATCH2, SCRATCH0, SCRATCH1),
                    BitOp::Xor => e.eor_reg(w, SCRATCH2, SCRATCH0, SCRATCH1),
                    BitOp::Shl => {
                        let mask: u16 = if ty == Ty::I8 { 7 } else { 15 };
                        e.mov_imm64(SCRATCH3, u64::from(mask));
                        e.and_reg(Width::W32, SCRATCH1, SCRATCH1, SCRATCH3);
                        e.lslv(w, SCRATCH2, SCRATCH0, SCRATCH1);
                    }
                    BitOp::LShr => {
                        zero_extend_narrow(e, ty, SCRATCH0);
                        let mask: u16 = if ty == Ty::I8 { 7 } else { 15 };
                        e.mov_imm64(SCRATCH3, u64::from(mask));
                        e.and_reg(Width::W32, SCRATCH1, SCRATCH1, SCRATCH3);
                        e.lsrv(w, SCRATCH2, SCRATCH0, SCRATCH1);
                    }
                    BitOp::AShr => {
                        sign_extend_narrow(e, ty, SCRATCH0);
                        let mask: u16 = if ty == Ty::I8 { 7 } else { 15 };
                        e.mov_imm64(SCRATCH3, u64::from(mask));
                        e.and_reg(Width::W32, SCRATCH1, SCRATCH1, SCRATCH3);
                        e.asrv(w, SCRATCH2, SCRATCH0, SCRATCH1);
                    }
                }
                mask_narrow(e, ty, SCRATCH2);
                store_val(e, plan, res_val, SCRATCH2);
            }
        }

        Op::BitNot(src) => {
            let (res_val, ty) = results[0];
            if ty == Ty::I128 {
                i128_lower::lower_i128_bitnot(e, plan, res_val, *src);
                return Ok(());
            }
            let w = int_width(ty)?;
            let r_src = val_in_reg(e, plan, folds, *src, SCRATCH0);
            let dst = dest_reg_or(plan, res_val, SCRATCH1);
            e.mvn_reg(w, dst, r_src);
            mask_narrow(e, ty, dst);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Cmp { op, lhs, rhs } => {
            let (res_val, _) = results[0];
            let ty = plan.val_types[lhs];
            if ty == Ty::I128 {
                i128_lower::lower_i128_cmp(e, plan, *op, res_val, *lhs, *rhs);
                return Ok(());
            }
            if op.is_float() {
                let fp = fp_width(ty)
                    .ok_or_else(|| unsupported("float-cmp", format!("non-float ty `{ty:?}`")))?;
                let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
                let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                e.fmov_from_gpr(fp, FP_SCRATCH0, r_lhs);
                e.fmov_from_gpr(fp, FP_SCRATCH1, r_rhs);
                e.fcmp(fp, FP_SCRATCH0, FP_SCRATCH1);
                let cond = match op {
                    CmpOp::FEq => Cond::Eq,
                    CmpOp::FNe => Cond::Ne,
                    CmpOp::FLt => Cond::Mi,
                    CmpOp::FLe => Cond::Ls,
                    CmpOp::FGt => Cond::Gt,
                    CmpOp::FGe => Cond::Ge,
                    _ => unreachable!(),
                };
                let dst = dest_reg_or(plan, res_val, SCRATCH2);
                e.cset(dst, cond);
                store_if_spilled(e, plan, res_val, dst);
            } else {
                let cond = emit_int_cmp(e, plan, folds, *op, *lhs, *rhs)?;
                let dst = dest_reg_or(plan, res_val, SCRATCH2);
                e.cset(dst, cond);
                store_if_spilled(e, plan, res_val, dst);
            }
        }

        Op::Select {
            cond,
            when_true,
            when_false,
        } => {
            let (res_val, ty) = results[0];
            if matches!(ty, Ty::V128(_)) {
                let l_false = fresh_label(label_seq, "Lvsel_false");
                let l_done = fresh_label(label_seq, "Lvsel_done");
                load_val(e, plan, folds, *cond, SCRATCH0);
                e.uxtb(SCRATCH0, SCRATCH0);
                e.cbz_label(Width::W32, SCRATCH0, l_false.clone());
                let ValLoc::Stack(t_off) = plan.val_locs[when_true] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                load_frame_q(e, VEC_SCRATCH0, t_off);
                e.b_label(l_done.clone());
                e.bind_label(l_false);
                let ValLoc::Stack(f_off) = plan.val_locs[when_false] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                load_frame_q(e, VEC_SCRATCH0, f_off);
                e.bind_label(l_done);
                let ValLoc::Stack(d_off) = plan.val_locs[&res_val] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                store_frame_q(e, VEC_SCRATCH0, d_off);
                return Ok(());
            }
            if ty == Ty::I128 {
                i128_lower::lower_i128_select(
                    e,
                    plan,
                    folds,
                    res_val,
                    *cond,
                    *when_true,
                    *when_false,
                );
                return Ok(());
            }
            let w = if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::F32) {
                Width::W32
            } else {
                Width::X64
            };
            load_val(e, plan, folds, *cond, SCRATCH0);
            let r_t = val_in_reg(e, plan, folds, *when_true, SCRATCH1);
            let r_f = val_in_reg(e, plan, folds, *when_false, SCRATCH2);
            e.uxtb(SCRATCH0, SCRATCH0);
            e.cmp_reg(Width::W32, SCRATCH0, XZR);
            let dst = dest_reg_or(plan, res_val, SCRATCH3);
            e.csel(w, dst, r_t, r_f, Cond::Ne);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Convert { op, src, dst } => {
            let (res_val, _) = results[0];
            let src_ty = plan.val_types[src];
            if src_ty == Ty::I128 || *dst == Ty::I128 {
                i128_lower::lower_i128_convert(
                    e, plan, folds, label_seq, *op, *src, res_val, *dst,
                )?;
                return Ok(());
            }
            load_val(e, plan, folds, *src, SCRATCH0);
            lower_convert(e, label_seq, *op, src_ty, *dst)?;
            store_val(e, plan, res_val, SCRATCH0);
        }

        Op::Call { func, args } => {
            let callee = program.function(*func).expect("validated callee exists");
            let callee_sym = func_symbols[func].clone();
            load_call_args(e, plan, folds, args, &callee.sig.params)?;
            e.bl_symbol(callee_sym);
            store_call_results(e, plan, results);
        }

        Op::CallImport { import, args } => {
            let imp = program.import(*import).expect("validated import exists");
            for &ty in imp.sig.params.iter().chain(imp.sig.rets.iter()) {
                check_supported_ty(ty)?;
            }
            let imp_sym = import_symbols[import].clone();
            load_call_args(e, plan, folds, args, &imp.sig.params)?;
            e.bl_symbol(imp_sym);
            store_call_results(e, plan, results);
        }

        Op::CallIndirect { callee, sig, args } => {
            for &ty in sig.params.iter().chain(sig.rets.iter()) {
                check_supported_ty(ty)?;
            }
            load_val(e, plan, folds, *callee, CALL_TARGET_REG);
            load_call_args(e, plan, folds, args, &sig.params)?;
            e.blr(CALL_TARGET_REG);
            store_call_results(e, plan, results);
        }

        Op::Atomic {
            op: atomic_op,
            addr,
            val,
            expected,
            ordering,
        } => {
            let (acq, rel) = match ordering {
                Ordering::Relaxed => (false, false),
                Ordering::Acquire => (true, false),
                Ordering::Release => (false, true),
                Ordering::AcqRel | Ordering::SeqCst => (true, true),
            };
            match atomic_op {
                AtomicOp::Load => {
                    let (res_val, ty) = results[0];
                    if ty == Ty::I128 {
                        return Err(unsupported(
                            "atomic-i128",
                            "i128 atomic load not yet supported",
                        ));
                    }
                    let size = ty_mem_size(ty)?;
                    let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH0);
                    let dst = dest_reg_or(plan, res_val, SCRATCH1);
                    if *ordering == Ordering::Relaxed {
                        e.ldr_uoff(size, dst, r_addr, 0);
                    } else {
                        e.ldar(size, dst, r_addr);
                    }
                    store_if_spilled(e, plan, res_val, dst);
                }
                AtomicOp::Store => {
                    let val_id = val.expect("validated atomic store has val");
                    let ty = plan.val_types[&val_id];
                    if ty == Ty::I128 {
                        return Err(unsupported(
                            "atomic-i128",
                            "i128 atomic store not yet supported",
                        ));
                    }
                    let size = ty_mem_size(ty)?;
                    let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH0);
                    let r_val = val_in_reg(e, plan, folds, val_id, SCRATCH1);
                    if *ordering == Ordering::Relaxed {
                        e.str_uoff(size, r_val, r_addr, 0);
                    } else {
                        e.stlr(size, r_val, r_addr);
                    }
                }
                AtomicOp::Add => {
                    let (res_val, ty) = results[0];
                    if ty == Ty::I128 {
                        return Err(unsupported(
                            "atomic-i128",
                            "i128 atomic add not yet supported",
                        ));
                    }
                    let val_id = val.expect("validated atomic add has val");
                    let size = ty_mem_size(ty)?;
                    let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH2);
                    let r_val = val_in_reg(e, plan, folds, val_id, SCRATCH1);
                    let dst = dest_reg_or(plan, res_val, SCRATCH0);
                    e.ldadd(size, acq, rel, r_val, dst, r_addr);
                    store_if_spilled(e, plan, res_val, dst);
                }
                AtomicOp::Exchange => {
                    let (res_val, ty) = results[0];
                    if ty == Ty::I128 {
                        return Err(unsupported(
                            "atomic-i128",
                            "i128 atomic xchg not yet supported",
                        ));
                    }
                    let val_id = val.expect("validated atomic xchg has val");
                    let size = ty_mem_size(ty)?;
                    let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH2);
                    let r_val = val_in_reg(e, plan, folds, val_id, SCRATCH1);
                    let dst = dest_reg_or(plan, res_val, SCRATCH0);
                    e.swp(size, acq, rel, r_val, dst, r_addr);
                    store_if_spilled(e, plan, res_val, dst);
                }
                AtomicOp::CompareExchange => {
                    let (res_val, ty) = results[0];
                    if ty == Ty::I128 {
                        return Err(unsupported(
                            "atomic-i128",
                            "i128 atomic cmpxchg not yet supported",
                        ));
                    }
                    let val_id = val.expect("validated atomic cmpxchg has val");
                    let exp_id = expected.expect("validated atomic cmpxchg has expected");
                    let size = ty_mem_size(ty)?;
                    // `cas` compares `[addr]` with `SCRATCH0` (expected), stores `SCRATCH1` if equal,
                    // and overwrites `SCRATCH0` with the previous memory value.
                    load_val(e, plan, folds, exp_id, SCRATCH0);
                    load_val(e, plan, folds, val_id, SCRATCH1);
                    load_val(e, plan, folds, *addr, SCRATCH2);
                    e.cas(size, acq, rel, SCRATCH0, SCRATCH1, SCRATCH2);
                    store_val(e, plan, res_val, SCRATCH0);
                }
            }
        }
    }

    Ok(())
}

fn int_cmp_cond(op: CmpOp) -> (bool, Cond) {
    match op {
        CmpOp::Eq => (false, Cond::Eq),
        CmpOp::Ne => (false, Cond::Ne),
        CmpOp::SLt => (true, Cond::Lt),
        CmpOp::SLe => (true, Cond::Le),
        CmpOp::SGt => (true, Cond::Gt),
        CmpOp::SGe => (true, Cond::Ge),
        CmpOp::ULt => (false, Cond::Cc),
        CmpOp::ULe => (false, Cond::Ls),
        CmpOp::UGt => (false, Cond::Hi),
        CmpOp::UGe => (false, Cond::Cs),
        _ => unreachable!(),
    }
}

fn lower_int_sat(e: &mut Emitter, op: IntSatOp, ty: Ty) -> Result<(), LowerError> {
    match (op, ty) {
        (IntSatOp::SAddSat | IntSatOp::SSubSat, Ty::I8 | Ty::I16 | Ty::I32) => {
            let (min_v, max_v): (i64, i64) = match ty {
                Ty::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
                Ty::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
                Ty::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
                _ => unreachable!(),
            };
            sign_extend_to_64(e, ty, SCRATCH0);
            sign_extend_to_64(e, ty, SCRATCH1);
            match op {
                IntSatOp::SAddSat => e.add_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1),
                IntSatOp::SSubSat => e.sub_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1),
                _ => unreachable!(),
            }
            e.mov_imm64(SCRATCH3, min_v as u64);
            e.cmp_reg(Width::X64, SCRATCH2, SCRATCH3);
            e.csel(Width::X64, SCRATCH2, SCRATCH3, SCRATCH2, Cond::Lt);
            e.mov_imm64(SCRATCH3, max_v as u64);
            e.cmp_reg(Width::X64, SCRATCH2, SCRATCH3);
            e.csel(Width::X64, SCRATCH2, SCRATCH3, SCRATCH2, Cond::Gt);
            mask_narrow(e, ty, SCRATCH2);
            if ty == Ty::I32 {
                e.mov_reg(Width::W32, SCRATCH2, SCRATCH2);
            }
        }
        (IntSatOp::UAddSat | IntSatOp::USubSat, Ty::I8 | Ty::I16 | Ty::I32) => {
            let max_v: u64 = match ty {
                Ty::I8 => u64::from(u8::MAX),
                Ty::I16 => u64::from(u16::MAX),
                Ty::I32 => u64::from(u32::MAX),
                _ => unreachable!(),
            };
            zero_extend_to_64(e, ty, SCRATCH0);
            zero_extend_to_64(e, ty, SCRATCH1);
            match op {
                IntSatOp::UAddSat => {
                    e.add_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                    e.mov_imm64(SCRATCH3, max_v);
                    e.cmp_reg(Width::X64, SCRATCH2, SCRATCH3);
                    e.csel(Width::X64, SCRATCH2, SCRATCH3, SCRATCH2, Cond::Hi);
                }
                IntSatOp::USubSat => {
                    e.subs_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
                    e.csel(Width::X64, SCRATCH2, SCRATCH2, XZR, Cond::Cs);
                }
                _ => unreachable!(),
            }
        }
        (IntSatOp::SAddSat, Ty::I64) => {
            e.mov_imm64(SCRATCH3, i64::MAX as u64);
            e.mov_imm64(SCRATCH4, i64::MIN as u64);
            e.cmp_reg(Width::X64, SCRATCH1, XZR);
            e.csel(Width::X64, SCRATCH3, SCRATCH3, SCRATCH4, Cond::Ge);
            e.adds_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
            e.csel(Width::X64, SCRATCH2, SCRATCH3, SCRATCH2, Cond::Vs);
        }
        (IntSatOp::SSubSat, Ty::I64) => {
            e.mov_imm64(SCRATCH3, i64::MAX as u64);
            e.mov_imm64(SCRATCH4, i64::MIN as u64);
            e.cmp_reg(Width::X64, SCRATCH1, XZR);
            e.csel(Width::X64, SCRATCH3, SCRATCH3, SCRATCH4, Cond::Lt);
            e.subs_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
            e.csel(Width::X64, SCRATCH2, SCRATCH3, SCRATCH2, Cond::Vs);
        }
        (IntSatOp::UAddSat, Ty::I64) => {
            e.mov_imm64(SCRATCH3, u64::MAX);
            e.adds_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
            e.csel(Width::X64, SCRATCH2, SCRATCH3, SCRATCH2, Cond::Cs);
        }
        (IntSatOp::USubSat, Ty::I64) => {
            e.subs_reg(Width::X64, SCRATCH2, SCRATCH0, SCRATCH1);
            e.csel(Width::X64, SCRATCH2, SCRATCH2, XZR, Cond::Cs);
        }
        _ => {
            return Err(unsupported(
                "int-sat",
                format!("saturating op {op:?} on {ty:?} not supported"),
            ));
        }
    }
    Ok(())
}

fn lower_convert(
    e: &mut Emitter,
    label_seq: &mut u32,
    op: ConvertOp,
    src_ty: Ty,
    dst: Ty,
) -> Result<(), LowerError> {
    match op {
        ConvertOp::SExt => {
            sign_extend_to_64(e, src_ty, SCRATCH0);
            mask_narrow(e, dst, SCRATCH0);
            if dst == Ty::I32 {
                e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
            }
        }
        ConvertOp::ZExt => {
            zero_extend_to_64(e, src_ty, SCRATCH0);
        }
        ConvertOp::Trunc => {
            mask_narrow(e, dst, SCRATCH0);
            if dst == Ty::I32 {
                e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
            }
        }
        ConvertOp::SIntToFloat => {
            let fp = fp_width(dst)
                .ok_or_else(|| unsupported("convert", format!("SIntToFloat dst {dst:?}")))?;
            sign_extend_to_64(e, src_ty, SCRATCH0);
            e.scvtf(fp, Width::X64, FP_SCRATCH0, SCRATCH0);
            e.fmov_to_gpr(fp, SCRATCH0, FP_SCRATCH0);
        }
        ConvertOp::UIntToFloat => {
            let fp = fp_width(dst)
                .ok_or_else(|| unsupported("convert", format!("UIntToFloat dst {dst:?}")))?;
            zero_extend_to_64(e, src_ty, SCRATCH0);
            e.ucvtf(fp, Width::X64, FP_SCRATCH0, SCRATCH0);
            e.fmov_to_gpr(fp, SCRATCH0, FP_SCRATCH0);
        }
        ConvertOp::FloatToSInt(mode) => {
            lower_float_to_int(e, label_seq, src_ty, dst, mode, true)?;
        }
        ConvertOp::FloatToUInt(mode) => {
            lower_float_to_int(e, label_seq, src_ty, dst, mode, false)?;
        }
        ConvertOp::FloatPromote => {
            e.fmov_from_gpr(FpWidth::F32, FP_SCRATCH0, SCRATCH0);
            e.fcvt_s_to_d(FP_SCRATCH0, FP_SCRATCH0);
            e.fmov_to_gpr(FpWidth::F64, SCRATCH0, FP_SCRATCH0);
        }
        ConvertOp::FloatDemote => {
            e.fmov_from_gpr(FpWidth::F64, FP_SCRATCH0, SCRATCH0);
            e.fcvt_d_to_s(FP_SCRATCH0, FP_SCRATCH0);
            e.fmov_to_gpr(FpWidth::F32, SCRATCH0, FP_SCRATCH0);
        }
        ConvertOp::Bitcast => match (src_ty, dst) {
            (Ty::Ptr, Ty::I64) | (Ty::I64, Ty::Ptr) | (Ty::F64, Ty::I64) | (Ty::I64, Ty::F64) => {}
            (Ty::F32, Ty::I32) | (Ty::I32, Ty::F32) => {
                e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
            }
            _ => {
                return Err(unsupported(
                    "bitcast",
                    format!("bitcast {src_ty:?} -> {dst:?} not supported"),
                ));
            }
        },
    }
    Ok(())
}

fn lower_float_to_int(
    e: &mut Emitter,
    label_seq: &mut u32,
    src_ty: Ty,
    dst: Ty,
    mode: RoundingMode,
    signed: bool,
) -> Result<(), LowerError> {
    match src_ty {
        Ty::F32 => {
            e.fmov_from_gpr(FpWidth::F32, FP_SCRATCH0, SCRATCH0);
            e.fcvt_s_to_d(FP_SCRATCH0, FP_SCRATCH0);
        }
        Ty::F64 => {
            e.fmov_from_gpr(FpWidth::F64, FP_SCRATCH0, SCRATCH0);
        }
        _ => {
            return Err(unsupported(
                "float-to-int",
                format!("non-float src {src_ty:?}"),
            ));
        }
    }

    match mode {
        RoundingMode::HalfEven => e.frintn(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH0),
        RoundingMode::Floor => e.frintm(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH0),
        RoundingMode::Ceil => e.frintp(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH0),
        RoundingMode::Trunc => e.frintz(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH0),
    }

    let (min_incl, max_bound, upper_excl): (f64, f64, bool) = if signed {
        match dst {
            Ty::I8 => (f64::from(i8::MIN), f64::from(i8::MAX), false),
            Ty::I16 => (f64::from(i16::MIN), f64::from(i16::MAX), false),
            Ty::I32 => (f64::from(i32::MIN), f64::from(i32::MAX), false),
            Ty::I64 => (i64::MIN as f64, 9_223_372_036_854_775_808.0, true),
            _ => return Err(unsupported("float-to-int", format!("dst {dst:?}"))),
        }
    } else {
        match dst {
            Ty::I8 => (0.0, f64::from(u8::MAX), false),
            Ty::I16 => (0.0, f64::from(u16::MAX), false),
            Ty::I32 => (0.0, f64::from(u32::MAX), false),
            Ty::I64 => (0.0, 18_446_744_073_709_551_616.0, true),
            _ => return Err(unsupported("float-to-int", format!("dst {dst:?}"))),
        }
    };

    let l_ok_lo = fresh_label(label_seq, "Lf2i_ok_lo");
    let l_ok_hi = fresh_label(label_seq, "Lf2i_ok_hi");
    let l_trap = fresh_label(label_seq, "Lf2i_trap");

    e.mov_imm64(SCRATCH1, min_incl.to_bits());
    e.fmov_from_gpr(FpWidth::F64, FP_SCRATCH1, SCRATCH1);
    e.fcmp(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
    e.b_cond_label(Cond::Ge, l_ok_lo.clone());
    e.b_label(l_trap.clone());

    e.bind_label(l_ok_lo);
    e.mov_imm64(SCRATCH1, max_bound.to_bits());
    e.fmov_from_gpr(FpWidth::F64, FP_SCRATCH1, SCRATCH1);
    e.fcmp(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
    let upper_cond = if upper_excl { Cond::Mi } else { Cond::Ls };
    e.b_cond_label(upper_cond, l_ok_hi.clone());

    e.bind_label(l_trap);
    emit_trap_call(e, TrapKind::ConversionFailed, 0);

    e.bind_label(l_ok_hi);
    if signed {
        e.fcvtzs(Width::X64, FpWidth::F64, SCRATCH0, FP_SCRATCH0);
    } else {
        e.fcvtzu(Width::X64, FpWidth::F64, SCRATCH0, FP_SCRATCH0);
    }
    mask_narrow(e, dst, SCRATCH0);
    if dst == Ty::I32 {
        e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
    }
    Ok(())
}

fn max_outgoing_arg_bytes(program: &Program, func: &Function) -> u32 {
    let mut max_bytes = 0u32;
    for block in &func.blocks {
        for inst in &block.insts {
            let bytes = match &inst.op {
                Op::Call {
                    func: callee_id, ..
                } => {
                    let callee = program
                        .function(*callee_id)
                        .expect("validated callee exists");
                    compute_darwin_aapcs64_args(&callee.sig.params).aligned_stack_bytes
                }
                Op::CallImport { import, .. } => {
                    let imp = program.import(*import).expect("validated import exists");
                    compute_darwin_aapcs64_args(&imp.sig.params).aligned_stack_bytes
                }
                Op::CallIndirect { sig, .. } => {
                    compute_darwin_aapcs64_args(&sig.params).aligned_stack_bytes
                }
                _ => 0,
            };
            max_bytes = max_bytes.max(bytes);
        }
    }
    max_bytes
}

fn load_call_args(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    args: &[ValId],
    param_tys: &[Ty],
) -> Result<(), LowerError> {
    let abi = compute_darwin_aapcs64_args(param_tys);
    // 1. Write all stack-spilled outgoing arguments first (disjoint from arg registers).
    for (&arg, &loc) in args.iter().zip(abi.args.iter()) {
        if let ArgLoc::Stack { offset, ty } = loc {
            if matches!(ty, Ty::V128(_)) {
                let ValLoc::Stack(src_off) = plan.val_locs[&arg] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                load_frame_q(e, VEC_SCRATCH0, src_off);
                store_base_q_any(e, VEC_SCRATCH0, SP, offset);
            } else if ty == Ty::I128 {
                i128_lower::store_i128_to_base(e, plan, arg, SP, offset);
            } else {
                let size = ty_mem_size(ty)?;
                let r = val_in_reg(e, plan, folds, arg, SCRATCH0);
                store_base_uoff_any(e, size, r, SP, offset);
            }
        }
    }
    // 2. Populate GPR and FP/SIMD argument registers.
    for (&arg, &loc) in args.iter().zip(abi.args.iter()) {
        match loc {
            ArgLoc::FpReg(fp_reg) => {
                let ty = plan.val_types[&arg];
                if matches!(ty, Ty::V128(_)) {
                    let ValLoc::Stack(src_off) = plan.val_locs[&arg] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    load_frame_q(e, fp_reg, src_off);
                } else {
                    let fp = fp_width(ty).expect("float arg loc matches float ty");
                    let r = val_in_reg(e, plan, folds, arg, SCRATCH0);
                    e.fmov_from_gpr(fp, fp_reg, r);
                }
            }
            ArgLoc::GprReg(gpr_reg) => {
                load_val(e, plan, folds, arg, gpr_reg);
            }
            ArgLoc::GprPair { lo, hi } => {
                i128_lower::load_i128_pair(e, plan, arg, lo, hi);
            }
            ArgLoc::Stack { .. } => {}
        }
    }
    Ok(())
}

fn store_call_results(e: &mut Emitter, plan: &AllocPlan, results: &[(ValId, Ty)]) {
    let mut next_gpr: Reg = 0;
    let mut next_fp: Reg = 0;
    for &(res_val, ty) in results {
        if matches!(ty, Ty::V128(_)) {
            let ValLoc::Stack(off) = plan.val_locs[&res_val] else {
                unreachable!("v128 values always have 16-byte aligned stack homes");
            };
            store_frame_q(e, next_fp, off);
            next_fp += 1;
        } else if let Some(fp) = fp_width(ty) {
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.fmov_to_gpr(fp, dst, next_fp);
            store_if_spilled(e, plan, res_val, dst);
            next_fp += 1;
        } else if ty == Ty::I128 {
            if next_gpr % 2 != 0 {
                next_gpr += 1;
            }
            i128_lower::store_i128_pair(e, plan, res_val, next_gpr, next_gpr + 1);
            next_gpr += 2;
        } else {
            store_val(e, plan, res_val, next_gpr);
            next_gpr += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_term(
    e: &mut Emitter,
    func: &Function,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    opt: OptLevel,
    next_bb: Option<BlockId>,
    label_seq: &mut u32,
    term: &Term,
) -> Result<(), LowerError> {
    match term {
        Term::Jump { target, args } => {
            if args.is_empty() {
                let resolved = resolve_jump_target(func, opt, *target);
                if opt != OptLevel::Basic || Some(resolved) != next_bb {
                    e.b_label(bb_label(resolved));
                }
            } else {
                emit_block_arg_copies(e, func, plan, folds, *target, args);
                if opt != OptLevel::Basic || Some(*target) != next_bb {
                    e.b_label(bb_label(*target));
                }
            }
        }

        Term::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } => {
            load_val(e, plan, folds, *cond, SCRATCH0);
            e.uxtb(SCRATCH0, SCRATCH0);
            if then_args.is_empty() && else_args.is_empty() {
                let then_bb = resolve_jump_target(func, opt, *then_bb);
                let else_bb = resolve_jump_target(func, opt, *else_bb);
                if opt == OptLevel::Basic && Some(then_bb) == next_bb && Some(else_bb) != next_bb {
                    e.cbz_label(Width::W32, SCRATCH0, bb_label(else_bb));
                } else {
                    e.cbnz_label(Width::W32, SCRATCH0, bb_label(then_bb));
                    if opt != OptLevel::Basic || Some(else_bb) != next_bb {
                        e.b_label(bb_label(else_bb));
                    }
                }
            } else {
                let edge_then = fresh_label(label_seq, "Lbr_then");
                e.cbnz_label(Width::W32, SCRATCH0, edge_then.clone());
                emit_block_arg_copies(e, func, plan, folds, *else_bb, else_args);
                let else_resolved = if else_args.is_empty() {
                    resolve_jump_target(func, opt, *else_bb)
                } else {
                    *else_bb
                };
                e.b_label(bb_label(else_resolved));
                e.bind_label(edge_then);
                emit_block_arg_copies(e, func, plan, folds, *then_bb, then_args);
                let then_resolved = if then_args.is_empty() {
                    resolve_jump_target(func, opt, *then_bb)
                } else {
                    *then_bb
                };
                if opt != OptLevel::Basic || Some(then_resolved) != next_bb {
                    e.b_label(bb_label(then_resolved));
                }
            }
        }

        Term::Switch {
            val,
            cases,
            default_bb,
            default_args,
        } => {
            let ty = plan.val_types[val];
            load_val(e, plan, folds, *val, SCRATCH0);
            sign_extend_to_64(e, ty, SCRATCH0);

            let mut case_labels = Vec::with_capacity(cases.len());
            for case in cases {
                let lbl = fresh_label(label_seq, "Lsw_case");
                if let Some(imm) = encode_imm12_signed(case.value)
                    && !imm.neg
                {
                    e.cmp_imm(Width::X64, SCRATCH0, imm.imm, imm.shift12);
                } else {
                    e.mov_imm64(SCRATCH1, case.value as u64);
                    e.cmp_reg(Width::X64, SCRATCH0, SCRATCH1);
                }
                e.b_cond_label(Cond::Eq, lbl.clone());
                case_labels.push(lbl);
            }

            emit_block_arg_copies(e, func, plan, folds, *default_bb, default_args);
            e.b_label(bb_label(*default_bb));

            for (case, lbl) in cases.iter().zip(case_labels.into_iter()) {
                e.bind_label(lbl);
                emit_block_arg_copies(e, func, plan, folds, case.target, &case.args);
                e.b_label(bb_label(case.target));
            }
        }

        Term::Return { vals } => {
            let mut next_gpr: Reg = 0;
            let mut next_fp: Reg = 0;
            for val in vals {
                let ty = plan.val_types[val];
                if matches!(ty, Ty::V128(_)) {
                    let ValLoc::Stack(off) = plan.val_locs[val] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    load_frame_q(e, next_fp, off);
                    next_fp += 1;
                } else if let Some(fp) = fp_width(ty) {
                    let r = val_in_reg(e, plan, folds, *val, SCRATCH0);
                    e.fmov_from_gpr(fp, next_fp, r);
                    next_fp += 1;
                } else if ty == Ty::I128 {
                    if next_gpr % 2 != 0 {
                        next_gpr += 1;
                    }
                    i128_lower::load_i128_pair(e, plan, *val, next_gpr, next_gpr + 1);
                    next_gpr += 2;
                } else {
                    load_val(e, plan, folds, *val, next_gpr);
                    next_gpr += 1;
                }
            }
            e.add_sp(plan.frame_size, ADDR_SCRATCH0);
            emit_restore_callee_saved(e, &plan.used_callee_saved);
            e.ldp_post(FP, LR, SP, 16);
            e.ret();
        }

        Term::Trap { kind, site } => {
            emit_trap_call(e, *kind, *site);
        }

        Term::Unreachable => {
            e.brk(2);
        }
    }

    Ok(())
}

fn emit_save_callee_saved(e: &mut Emitter, regs: &[Reg]) {
    let mut i = 0;
    while i + 1 < regs.len() {
        e.stp_pre(regs[i], regs[i + 1], SP, -16);
        i += 2;
    }
    if i < regs.len() {
        e.sub_imm(SP, SP, 16);
        e.str_uoff(MemSize::B8, regs[i], SP, 0);
    }
}

fn emit_restore_callee_saved(e: &mut Emitter, regs: &[Reg]) {
    let pairs = regs.len() / 2;
    if regs.len() % 2 == 1 {
        let last = regs[regs.len() - 1];
        e.ldr_uoff(MemSize::B8, last, SP, 0);
        e.add_imm(SP, SP, 16);
    }
    for p in (0..pairs).rev() {
        e.ldp_post(regs[p * 2], regs[p * 2 + 1], SP, 16);
    }
}

const STACK_LOC_TAG: u32 = 1024;

fn encode_loc(loc: ValLoc) -> u32 {
    match loc {
        ValLoc::Reg(r) => u32::from(r),
        ValLoc::Stack(off) => STACK_LOC_TAG + off,
    }
}

fn decode_loc(id: u32) -> ValLoc {
    if id < STACK_LOC_TAG {
        ValLoc::Reg(id as Reg)
    } else {
        ValLoc::Stack(id - STACK_LOC_TAG)
    }
}

fn emit_block_arg_copies(
    e: &mut Emitter,
    func: &Function,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    target: BlockId,
    args: &[ValId],
) {
    if args.is_empty() {
        return;
    }
    let target_block = func.block(target).expect("validated target block exists");
    let mut scalar_moves: Vec<(u32, u32)> = Vec::new();
    let mut vec_moves: Vec<(u32, u32)> = Vec::new();
    for (src, (dst, ty)) in args.iter().zip(target_block.params.iter()) {
        if matches!(ty, Ty::V128(_)) {
            let (ValLoc::Stack(s_off), ValLoc::Stack(d_off)) =
                (plan.val_locs[src], plan.val_locs[dst])
            else {
                unreachable!("v128 values always have 16-byte aligned stack homes");
            };
            vec_moves.push((s_off, d_off));
        } else if *ty == Ty::I128 {
            let (ValLoc::Stack(s_off), ValLoc::Stack(d_off)) =
                (plan.val_locs[src], plan.val_locs[dst])
            else {
                panic!("i128 block arg must be stack-allocated");
            };
            scalar_moves.push((
                encode_loc(ValLoc::Stack(s_off)),
                encode_loc(ValLoc::Stack(d_off)),
            ));
            scalar_moves.push((
                encode_loc(ValLoc::Stack(s_off + 8)),
                encode_loc(ValLoc::Stack(d_off + 8)),
            ));
        } else {
            let src_loc = folds
                .slot_load_alias
                .get(src)
                .map(|&r| ValLoc::Reg(r))
                .unwrap_or_else(|| plan.val_locs[src]);
            scalar_moves.push((encode_loc(src_loc), encode_loc(plan.val_locs[dst])));
        }
    }
    for step in resolve_parallel_copies(&scalar_moves) {
        match step {
            CopyStep::Move { src, dst } => match (decode_loc(src), decode_loc(dst)) {
                (ValLoc::Reg(rs), ValLoc::Reg(rd)) => {
                    if rs != rd {
                        e.mov_reg(Width::X64, rd, rs);
                    }
                }
                (ValLoc::Reg(rs), ValLoc::Stack(off)) => store_frame_u64(e, rs, off),
                (ValLoc::Stack(off), ValLoc::Reg(rd)) => load_frame_u64(e, rd, off),
                (ValLoc::Stack(s_off), ValLoc::Stack(d_off)) => {
                    load_frame_u64(e, SCRATCH1, s_off);
                    store_frame_u64(e, SCRATCH1, d_off);
                }
            },
            CopyStep::SaveToScratch { src } => match decode_loc(src) {
                ValLoc::Reg(rs) => e.mov_reg(Width::X64, SCRATCH2, rs),
                ValLoc::Stack(off) => load_frame_u64(e, SCRATCH2, off),
            },
            CopyStep::RestoreFromScratch { dst } => match decode_loc(dst) {
                ValLoc::Reg(rd) => e.mov_reg(Width::X64, rd, SCRATCH2),
                ValLoc::Stack(off) => store_frame_u64(e, SCRATCH2, off),
            },
        }
    }
    for step in resolve_parallel_copies(&vec_moves) {
        match step {
            CopyStep::Move { src, dst } => {
                load_frame_q(e, VEC_SCRATCH0, src);
                store_frame_q(e, VEC_SCRATCH0, dst);
            }
            CopyStep::SaveToScratch { src } => {
                load_frame_q(e, VEC_SCRATCH1, src);
            }
            CopyStep::RestoreFromScratch { dst } => {
                store_frame_q(e, VEC_SCRATCH1, dst);
            }
        }
    }
}

pub(crate) fn val_in_reg(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    val: ValId,
    scratch: Reg,
) -> Reg {
    if let Some(&sreg) = folds.slot_load_alias.get(&val) {
        return sreg;
    }
    match plan.val_locs[&val] {
        ValLoc::Reg(r) => r,
        ValLoc::Stack(off) => {
            load_frame_u64(e, scratch, off);
            scratch
        }
    }
}

pub(crate) fn dest_reg_or(plan: &AllocPlan, val: ValId, scratch: Reg) -> Reg {
    match plan.val_locs[&val] {
        ValLoc::Reg(r) => r,
        ValLoc::Stack(_) => scratch,
    }
}

pub(crate) fn store_if_spilled(e: &mut Emitter, plan: &AllocPlan, val: ValId, reg: Reg) {
    if let ValLoc::Stack(off) = plan.val_locs[&val] {
        store_frame_u64(e, reg, off);
    }
}

pub(crate) fn load_val(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    val: ValId,
    rd: Reg,
) {
    if let Some(&sreg) = folds.slot_load_alias.get(&val) {
        if sreg != rd {
            e.mov_reg(Width::X64, rd, sreg);
        }
        return;
    }
    match plan.val_locs[&val] {
        ValLoc::Reg(rs) => {
            if rs != rd {
                e.mov_reg(Width::X64, rd, rs);
            }
        }
        ValLoc::Stack(off) => load_frame_u64(e, rd, off),
    }
}

pub(crate) fn store_val(e: &mut Emitter, plan: &AllocPlan, val: ValId, rt: Reg) {
    match plan.val_locs[&val] {
        ValLoc::Reg(rd) => {
            if rd != rt {
                e.mov_reg(Width::X64, rd, rt);
            }
        }
        ValLoc::Stack(off) => store_frame_u64(e, rt, off),
    }
}

const fn mem_size_scale(size: MemSize) -> u32 {
    match size {
        MemSize::B1 => 1,
        MemSize::B2 => 2,
        MemSize::B4 => 4,
        MemSize::B8 => 8,
    }
}

pub(crate) fn load_base_uoff_any(e: &mut Emitter, size: MemSize, rd: Reg, base: Reg, offset: u32) {
    let scale = mem_size_scale(size);
    if offset % scale == 0 && offset / scale < 4096 {
        e.ldr_uoff(size, rd, base, offset);
    } else {
        e.add_offset(ADDR_SCRATCH1, base, offset, ADDR_SCRATCH0);
        e.ldr_uoff(size, rd, ADDR_SCRATCH1, 0);
    }
}

pub(crate) fn store_base_uoff_any(e: &mut Emitter, size: MemSize, rt: Reg, base: Reg, offset: u32) {
    let scale = mem_size_scale(size);
    if offset % scale == 0 && offset / scale < 4096 {
        e.str_uoff(size, rt, base, offset);
    } else {
        e.add_offset(ADDR_SCRATCH1, base, offset, ADDR_SCRATCH0);
        e.str_uoff(size, rt, ADDR_SCRATCH1, 0);
    }
}

pub(crate) fn load_frame_u64(e: &mut Emitter, rd: Reg, offset: u32) {
    load_base_uoff_any(e, MemSize::B8, rd, SP, offset);
}

pub(crate) fn store_frame_u64(e: &mut Emitter, rt: Reg, offset: u32) {
    store_base_uoff_any(e, MemSize::B8, rt, SP, offset);
}

fn load_base_q_any(e: &mut Emitter, qt: Reg, base: Reg, offset: u32) {
    if offset % 16 == 0 && offset / 16 < 4096 {
        e.ldr_q_uoff(qt, base, offset);
    } else {
        e.add_offset(ADDR_SCRATCH1, base, offset, ADDR_SCRATCH0);
        e.ldr_q_uoff(qt, ADDR_SCRATCH1, 0);
    }
}

fn store_base_q_any(e: &mut Emitter, qt: Reg, base: Reg, offset: u32) {
    if offset % 16 == 0 && offset / 16 < 4096 {
        e.str_q_uoff(qt, base, offset);
    } else {
        e.add_offset(ADDR_SCRATCH1, base, offset, ADDR_SCRATCH0);
        e.str_q_uoff(qt, ADDR_SCRATCH1, 0);
    }
}

fn load_frame_q(e: &mut Emitter, qt: Reg, offset: u32) {
    load_base_q_any(e, qt, SP, offset);
}

fn store_frame_q(e: &mut Emitter, qt: Reg, offset: u32) {
    store_base_q_any(e, qt, SP, offset);
}

pub(crate) fn apply_signed_offset(e: &mut Emitter, base: Reg, offset: i32, scratch: Reg) -> Reg {
    if offset == 0 {
        return base;
    }
    e.mov_imm64(scratch, (offset as i64) as u64);
    e.add_reg(Width::X64, scratch, base, scratch);
    scratch
}

fn check_supported_ty(ty: Ty) -> Result<(), LowerError> {
    match ty {
        Ty::I8
        | Ty::I16
        | Ty::I32
        | Ty::I64
        | Ty::I128
        | Ty::F32
        | Ty::F64
        | Ty::Ptr
        | Ty::V128(_) => Ok(()),
    }
}

const fn fp_width(ty: Ty) -> Option<FpWidth> {
    match ty {
        Ty::F32 => Some(FpWidth::F32),
        Ty::F64 => Some(FpWidth::F64),
        _ => None,
    }
}

fn int_width(ty: Ty) -> Result<Width, LowerError> {
    match ty {
        Ty::I8 | Ty::I16 | Ty::I32 => Ok(Width::W32),
        Ty::I64 | Ty::Ptr => Ok(Width::X64),
        other => Err(unsupported(
            "int-width",
            format!("non-integer type `{other:?}`"),
        )),
    }
}

fn ty_mem_size(ty: Ty) -> Result<MemSize, LowerError> {
    match ty {
        Ty::I8 => Ok(MemSize::B1),
        Ty::I16 => Ok(MemSize::B2),
        Ty::I32 | Ty::F32 => Ok(MemSize::B4),
        Ty::I64 | Ty::F64 | Ty::Ptr => Ok(MemSize::B8),
        other => Err(unsupported(
            "mem-size",
            format!("unsupported memory type `{other:?}`"),
        )),
    }
}

fn sign_extend_narrow(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.sxtb(r, r),
        Ty::I16 => e.sxth(r, r),
        _ => {}
    }
}

pub(crate) fn sign_extend_to_64(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.sxtb(r, r),
        Ty::I16 => e.sxth(r, r),
        Ty::I32 => e.sxtw(r, r),
        _ => {}
    }
}

fn zero_extend_narrow(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.uxtb(r, r),
        Ty::I16 => e.uxth(r, r),
        _ => {}
    }
}

pub(crate) fn zero_extend_to_64(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.uxtb(r, r),
        Ty::I16 => e.uxth(r, r),
        Ty::I32 => e.mov_reg(Width::W32, r, r),
        _ => {}
    }
}

fn mask_narrow(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.uxtb(r, r),
        Ty::I16 => e.uxth(r, r),
        _ => {}
    }
}

fn bb_label(id: BlockId) -> String {
    format!("Lbb_{}", id.0)
}

pub(crate) fn fresh_label(seq: &mut u32, prefix: &str) -> String {
    let id = *seq;
    *seq += 1;
    format!("{prefix}_{id}")
}

fn sanitize_symbol(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
