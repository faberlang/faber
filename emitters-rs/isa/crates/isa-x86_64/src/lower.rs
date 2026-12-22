//! Scalar LIR -> x86-64 SysV AMD64 lowering with baseline (`OptLevel::None`) and
//! slot-promoted + linear-scan register-allocated + branch-fused (`OptLevel::Basic`) codegen.

use crate::enc::{
    Cond, Emitter, FpWidth, MemSize, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI,
    RDX, RSI, RSP, Reg, RoundImm, SYSV_GPR_ARGS, Width, Xmm,
};
use crate::i128_lower;
use isa_core::regalloc::{
    AllocPlan, RegAllocConfig, SlotLoc, ValLoc, op_used_vals, optimize_function_lir, term_targets,
    term_used_vals,
};
use isa_core::{
    ArgLoc, CopyStep, align_up, compute_sysv_amd64_args, order_blocks, resolve_parallel_copies,
    trap_kind_code,
};
use isa_elf::{DefinedSymbol, ElfInput, SectionKind, TextReloc};
use radix_lir::{
    AtomicOp, BitOp, BlockId, CmpOp, Constant, ConvertOp, DataId, EntryKind, FloatBinOp, FuncId,
    Function, ImportId, Inst, IntBinOp, IntOvfOp, IntSatOp, Op, Ordering, Program, RoundingMode,
    Term, TrapKind, Ty, ValId, ValidatedLir,
};
use std::collections::{BTreeMap, BTreeSet};

/// Scratch GPRs (all caller-saved on SysV AMD64, disjoint from callee-saved pool).
pub(crate) const SCRATCH0: Reg = RAX;
pub(crate) const SCRATCH1: Reg = R10;
pub(crate) const SCRATCH2: Reg = R11;
const SCRATCH3: Reg = R8;
const SCRATCH4: Reg = R9;

/// Scratch FP registers (caller-saved on SysV AMD64, disjoint from `xmm0..=xmm7`).
pub(crate) const FP_SCRATCH0: Xmm = 8;
pub(crate) const FP_SCRATCH1: Xmm = 9;
const FP_SCRATCH2: Xmm = 10;
const VEC_SCRATCH0: Xmm = 8;
const VEC_SCRATCH1: Xmm = 9;

/// Code-generation optimization level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OptLevel {
    /// Deterministic stack-backed baseline allocator (retained for debugging & pure-Faber parity).
    None,
    /// Sound non-escaping StackSlot promotion + loop-aware linear-scan regalloc + branch fusion.
    #[default]
    Basic,
}

/// Output of lowering a validated LIR program to x86-64 machine code + ELF64 metadata.
#[derive(Debug, Clone)]
pub struct CompiledProgram {
    pub elf: ElfInput,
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

const PRIVATE_ENTRY_BODY_SYM: &str = "__faber_entry_body";
const PROGRAM_ENTRY_SYM: &str = "__faber_program_entry_v1";
const SET_DISPLAY_TOKENS_SYM: &str = "__faber_clif_v1_set_display_tokens";
const RUNTIME_TRAP_SYM: &str = "__faber_clif_v1_trap";
const TRAP_KIND_SITE_SYM: &str = "__faber_rt_v1_trap_kind_site";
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

fn push_rodata_bytes(
    rodata: &mut Vec<u8>,
    symbols: &mut Vec<DefinedSymbol>,
    sym: &str,
    bytes: &[u8],
    align: u32,
) {
    let padded = align_up(rodata.len() as u32, align.max(1)) as usize;
    rodata.resize(padded, 0);
    let offset = rodata.len() as u64;
    rodata.extend_from_slice(bytes);
    symbols.push(DefinedSymbol {
        name: sym.to_owned(),
        section: SectionKind::Rodata,
        offset,
        size: bytes.len() as u64,
        global: false,
    });
}

fn emit_entry_adapter(
    takes_arena: bool,
    ret_ty: Option<Ty>,
    base_text_offset: u64,
) -> Result<(Vec<u8>, Vec<TextReloc>, String), LowerError> {
    let mut e = Emitter::new();
    e.bind_label(PROGRAM_ENTRY_SYM);
    // Entry RSP is 8 mod 16 -> push rbp (0 mod 16), push rbx (8 mod 16), sub rsp, 40 (0 mod 16).
    // Outgoing stack args for set_display_tokens (9 args -> 3 on stack = 24 bytes): [rsp+0], [rsp+8], [rsp+16].
    e.push(RBP);
    e.mov_reg(Width::W64, RBP, RSP);
    e.push(RBX);
    e.sub_rsp_imm(40);
    e.mov_reg(Width::W64, RBX, RDI);

    e.lea_rip_symbol(RSI, ".Lfaber_tok_true");
    e.mov_imm64(RDX, 4);
    e.lea_rip_symbol(RCX, ".Lfaber_tok_false");
    e.mov_imm64(R8, 5);
    e.lea_rip_symbol(R9, ".Lfaber_tok_none");
    // arg6 = 4 (none_len), arg7 = tuple_ptr, arg8 = 5 (tuple_len)
    e.mov_imm64(RAX, 4);
    e.store_mem(MemSize::B8, RSP, 0, RAX);
    e.lea_rip_symbol(RAX, ".Lfaber_tok_tuple");
    e.store_mem(MemSize::B8, RSP, 8, RAX);
    e.mov_imm64(RAX, 5);
    e.store_mem(MemSize::B8, RSP, 16, RAX);
    e.xor_reg(Width::W32, RAX, RAX);
    e.call_symbol(SET_DISPLAY_TOKENS_SYM);

    if takes_arena {
        e.mov_reg(Width::W64, RDI, RBX);
    }
    e.xor_reg(Width::W32, RAX, RAX);
    e.call_symbol(PRIVATE_ENTRY_BODY_SYM);

    match ret_ty {
        None => {
            e.xor_reg(Width::W32, RAX, RAX);
        }
        Some(Ty::I32) => {
            e.movsxd(RAX, RAX);
            e.cmp_imm(Width::W64, RAX, 255);
            e.jcc_label(Cond::Be, ".Lentry_ok");
            e.mov_reg(Width::W64, RDI, RBX);
            e.lea_rip_symbol(RSI, ".Lfaber_main_exit_trap_msg");
            e.mov_imm64(RDX, MAIN_EXIT_TRAP_MSG.len() as u64);
            e.xor_reg(Width::W32, RAX, RAX);
            e.call_symbol(RUNTIME_TRAP_SYM);
            e.ud2();
            e.bind_label(".Lentry_ok");
        }
        Some(Ty::I64) => {
            e.cmp_imm(Width::W64, RAX, 255);
            e.jcc_label(Cond::Be, ".Lentry_ok");
            e.mov_reg(Width::W64, RDI, RBX);
            e.lea_rip_symbol(RSI, ".Lfaber_main_exit_trap_msg");
            e.mov_imm64(RDX, MAIN_EXIT_TRAP_MSG.len() as u64);
            e.xor_reg(Width::W32, RAX, RAX);
            e.call_symbol(RUNTIME_TRAP_SYM);
            e.ud2();
            e.bind_label(".Lentry_ok");
        }
        Some(other) => {
            return Err(unsupported(
                "main-entry",
                format!("unsupported main entry return type `{other:?}`"),
            ));
        }
    }

    e.add_rsp_imm(40);
    e.pop(RBX);
    e.pop(RBP);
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
    let mut rodata = Vec::new();
    let mut rw_data = Vec::new();
    let mut rw_data_align: u64 = 8;
    let mut bss_size: u64 = 0;
    let mut bss_align: u64 = 8;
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

    // 1. Assign ELF symbol names (no leading `_` on Linux SysV ABI).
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
            base
        } else {
            format!("{base}_{}", func.id.0)
        };
        *count += 1;
        func_symbols.insert(func.id, sym);
    }

    let mut import_symbols = BTreeMap::new();
    for imp in &program.imports {
        import_symbols.insert(imp.id, sanitize_symbol(&imp.name));
    }

    let mut data_symbols = BTreeMap::new();
    let mut rodata_align: u64 = 8;
    for data in &program.data {
        let align = data.align.max(1);
        let sym = format!(".Lfaber_data_{}", data.id.0);
        if data.readonly {
            rodata_align = rodata_align.max(u64::from(align));
            let padded = align_up(rodata.len() as u32, align) as usize;
            rodata.resize(padded, 0);
            let offset = rodata.len() as u64;
            rodata.extend_from_slice(&data.bytes);
            symbols.push(DefinedSymbol {
                name: sym.clone(),
                section: SectionKind::Rodata,
                offset,
                size: data.bytes.len() as u64,
                global: false,
            });
        } else if data.bytes.iter().all(|&b| b == 0) {
            bss_align = bss_align.max(u64::from(align));
            let offset = align_up(bss_size as u32, align) as u64;
            bss_size = offset + (data.bytes.len() as u64);
            symbols.push(DefinedSymbol {
                name: sym.clone(),
                section: SectionKind::Bss,
                offset,
                size: data.bytes.len() as u64,
                global: false,
            });
        } else {
            rw_data_align = rw_data_align.max(u64::from(align));
            let padded = align_up(rw_data.len() as u32, align) as usize;
            rw_data.resize(padded, 0);
            let offset = rw_data.len() as u64;
            rw_data.extend_from_slice(&data.bytes);
            symbols.push(DefinedSymbol {
                name: sym.clone(),
                section: SectionKind::Data,
                offset,
                size: data.bytes.len() as u64,
                global: false,
            });
        }
        data_symbols.insert(data.id, sym);
    }

    // 2. Lower every function into `.text` (16-byte aligned between functions).
    let mut func_spans: BTreeMap<FuncId, (u64, u64)> = BTreeMap::new();
    for func in &program.functions {
        let padded = align_up(text.len() as u32, 16) as usize;
        text.resize(padded, 0x90); // NOP padding between functions
        let base_off = text.len() as u64;
        let sym = func_symbols[&func.id].clone();
        let is_global = main_entry_func != Some(func.id);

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
        let fn_len = fn_bytes.len() as u64;
        func_spans.insert(func.id, (base_off, fn_len));
        symbols.push(DefinedSymbol {
            name: sym,
            section: SectionKind::Text,
            offset: base_off,
            size: fn_len,
            global: is_global,
        });
        text.extend_from_slice(&fn_bytes);
        text_relocs.extend(fn_relocs);
        asm_parts.push(fn_asm);
    }

    // 3. Emit alias symbols for explicit non-`Main` `entries` if their name differs from the function symbol.
    for entry in &program.entries {
        if entry.kind == EntryKind::Main {
            continue;
        }
        let entry_sym = sanitize_symbol(&entry.name);
        if is_reserved_entry_symbol(&entry_sym) {
            continue;
        }
        let func_sym = &func_symbols[&entry.func];
        if &entry_sym != func_sym {
            let (offset, size) = func_spans[&entry.func];
            symbols.push(DefinedSymbol {
                name: entry_sym,
                section: SectionKind::Text,
                offset,
                size,
                global: true,
            });
        }
    }

    // 4. Emit C-compatible `__faber_program_entry_v1` adapter if `EntryKind::Main` is present.
    if let Some(main_fid) = main_entry_func {
        let main_fn = program.function(main_fid).expect("validated main func");
        push_rodata_bytes(&mut rodata, &mut symbols, ".Lfaber_tok_true", b"true", 1);
        push_rodata_bytes(&mut rodata, &mut symbols, ".Lfaber_tok_false", b"false", 1);
        push_rodata_bytes(&mut rodata, &mut symbols, ".Lfaber_tok_none", b"none", 1);
        push_rodata_bytes(&mut rodata, &mut symbols, ".Lfaber_tok_tuple", b"tuple", 1);
        push_rodata_bytes(
            &mut rodata,
            &mut symbols,
            ".Lfaber_main_exit_trap_msg",
            MAIN_EXIT_TRAP_MSG,
            1,
        );
        let padded = align_up(text.len() as u32, 16) as usize;
        text.resize(padded, 0x90);
        let base_off = text.len() as u64;
        let (ad_bytes, ad_relocs, ad_asm) = emit_entry_adapter(
            main_fn.sig.params.len() == 1,
            main_fn.sig.rets.first().copied(),
            base_off,
        )?;
        let ad_len = ad_bytes.len() as u64;
        symbols.push(DefinedSymbol {
            name: PROGRAM_ENTRY_SYM.to_owned(),
            section: SectionKind::Text,
            offset: base_off,
            size: ad_len,
            global: true,
        });
        text.extend_from_slice(&ad_bytes);
        text_relocs.extend(ad_relocs);
        asm_parts.push(ad_asm);
    }

    Ok(CompiledProgram {
        elf: ElfInput {
            text,
            rodata,
            rodata_align,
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

fn allocate_x86_64(
    func: &Function,
    block_order: &[BlockId],
    elided_vals: BTreeSet<ValId>,
) -> AllocPlan {
    let mut has_call = false;
    let mut has_memops = false;
    let mut has_shifts = false;
    let mut has_div_or_umul = false;
    let mut uses_r9_scratch = false;

    for block in &func.blocks {
        for inst in &block.insts {
            match &inst.op {
                Op::Call { .. } | Op::CallImport { .. } | Op::CallIndirect { .. } => {
                    has_call = true;
                }
                Op::MemCopy { .. } | Op::MemZero { .. } => {
                    has_memops = true;
                }
                Op::Bit {
                    op: BitOp::Shl | BitOp::LShr | BitOp::AShr,
                    ..
                } => {
                    has_shifts = true;
                }
                Op::IntBin {
                    op: IntBinOp::UDiv | IntBinOp::URem,
                    ..
                }
                | Op::IntBinOvf {
                    op: IntOvfOp::UMulOvf,
                    ..
                } => {
                    has_div_or_umul = true;
                }
                Op::IntBin {
                    op: IntBinOp::SDivFloor | IntBinOp::SRemFloor,
                    ..
                } => {
                    has_div_or_umul = true;
                    uses_r9_scratch = true;
                }
                Op::IntBinSat { .. } => {
                    uses_r9_scratch = true;
                }
                _ => {}
            }
        }
    }

    let num_gpr_params = func
        .sig
        .params
        .iter()
        .filter(|&&ty| !is_fp_or_vec_ty(ty))
        .count();
    let num_gpr_rets = func
        .sig
        .rets
        .iter()
        .filter(|&&ty| !is_fp_or_vec_ty(ty))
        .count();

    // Build register pool:
    // 1. Safe caller-saved regs in leaf functions (zero save/restore cost, disjoint from incoming
    //    SysV param regs, return regs, and instruction scratches).
    // 2. Callee-saved regs [RBX, R12, R13, R14, R15] (always safe across calls, divs, shifts, memops).
    let mut reg_pool: Vec<Reg> = Vec::new();
    if !has_call {
        if !uses_r9_scratch && num_gpr_params < 6 {
            reg_pool.push(R9);
        }
        if !has_memops && !has_shifts && num_gpr_params < 4 {
            reg_pool.push(RCX);
        }
        if !has_div_or_umul && num_gpr_params < 3 && num_gpr_rets <= 1 {
            reg_pool.push(RDX);
        }
        if !has_memops && num_gpr_params < 2 {
            reg_pool.push(RSI);
        }
        if !has_memops && num_gpr_params < 1 {
            reg_pool.push(RDI);
        }
    }
    let callee_saved_list = [RBX, R12, R13, R14, R15];
    let mut callee_saved = BTreeSet::new();
    for r in callee_saved_list {
        reg_pool.push(r);
        callee_saved.insert(r);
    }

    let config = RegAllocConfig {
        reg_pool,
        callee_saved,
        min_ssa_regs: 3,
        elided_vals,
        alias_promoted_loads: true,
    };
    AllocPlan::optimized_with_config(func, block_order, &config)
}

#[allow(clippy::too_many_arguments)]
fn lower_function(
    program: &Program,
    func: &Function,
    func_sym: &str,
    base_text_offset: u64,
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
        owned_opt_func = optimize_function_lir(func);
        &owned_opt_func
    } else {
        func
    };

    let block_order = order_blocks(func);
    let imm_consts = if opt == OptLevel::Basic {
        compute_foldable_imm_consts(func)
    } else {
        BTreeMap::new()
    };
    let mut plan = match opt {
        OptLevel::None => AllocPlan::baseline(func),
        OptLevel::Basic => {
            let mut elided: BTreeSet<ValId> = imm_consts.keys().copied().collect();
            elided.extend(compute_fused_elided_vals(func));
            allocate_x86_64(func, &block_order, elided)
        }
    };
    let folds = if opt == OptLevel::Basic {
        LocalFoldInfo {
            imm_consts,
            slot_load_alias: plan.slot_load_alias.clone(),
        }
    } else {
        LocalFoldInfo::default()
    };

    // Reserve a 16-byte aligned outgoing stack-argument area at `[rsp + 0 .. outgoing_arg_bytes]`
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

    // SysV AMD64 prologue:
    // Entry RSP is 8 mod 16 -> `push rbp` makes it 0 mod 16.
    // Push used callee-saved regs; if odd count, add 8-byte pad so post-prologue RSP is 0 mod 16.
    e.push(RBP);
    e.mov_reg(Width::W64, RBP, RSP);
    for &r in &plan.used_callee_saved {
        e.push(r);
    }
    let stack_alloc = plan.frame_size
        + if plan.used_callee_saved.len() % 2 == 1 {
            8
        } else {
            0
        };
    e.sub_rsp_imm(stack_alloc);

    // Zero-initialize unpromoted local stack slots without clobbering incoming arg regs
    // (`rdi..r9`, `xmm0..xmm7`). Use a compact loop when > 128 B to handle large frames.
    if plan.slots_region_bytes > 0 {
        e.xor_reg(Width::W32, SCRATCH0, SCRATCH0);
        if plan.slots_region_bytes <= 128 {
            let mut zoff = 0u32;
            while zoff < plan.slots_region_bytes {
                e.store_mem(
                    MemSize::B8,
                    RSP,
                    (outgoing_arg_bytes + zoff) as i32,
                    SCRATCH0,
                );
                zoff += 8;
            }
        } else {
            let l_zero = fresh_label(&mut label_seq, ".Lzero_slots");
            e.lea_mem(SCRATCH1, RSP, outgoing_arg_bytes as i32);
            e.mov_imm64(SCRATCH2, u64::from(plan.slots_region_bytes / 8));
            e.bind_label(l_zero.clone());
            e.store_mem(MemSize::B8, SCRATCH1, 0, SCRATCH0);
            e.add_imm(Width::W64, SCRATCH1, 8);
            e.sub_imm(Width::W64, SCRATCH2, 1);
            e.jcc_label(Cond::Ne, l_zero);
        }
    }
    // Zero-initialize promoted slot registers (preserving exact zero-init semantics).
    for &loc in plan.slot_locs.values() {
        if let SlotLoc::PromotedReg(r) = loc {
            e.xor_reg(Width::W32, r, r);
        }
    }

    // Move incoming SysV AMD64 register and stack parameters into `bb0` parameter locations.
    let entry_block = func.block(BlockId(0)).expect("validated function has bb0");
    let entry_abi = compute_sysv_amd64_args(&func.sig.params);
    for (&(val, ty), &arg_loc) in entry_block.params.iter().zip(entry_abi.args.iter()) {
        match arg_loc {
            ArgLoc::FpReg(fp_reg) => {
                if matches!(ty, Ty::V128(_)) {
                    let ValLoc::Stack(off) = plan.val_locs[&val] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    e.movdqu_store(RSP, off as i32, fp_reg);
                } else {
                    let fp = fp_width(ty).expect("float arg loc matches float ty");
                    let dst = dest_reg_or(&plan, val, SCRATCH0);
                    e.mov_xmm_to_gpr(fp, dst, fp_reg);
                    store_if_spilled(&mut e, &plan, val, dst);
                }
            }
            ArgLoc::GprReg(gpr_idx) => {
                let arg_reg = SYSV_GPR_ARGS[gpr_idx as usize];
                // Canonicalize narrow incoming GPRs (SysV AMD64 psABI leaves upper bits undefined).
                match ty {
                    Ty::I8 => {
                        let dst = dest_reg_or(&plan, val, SCRATCH0);
                        e.movzx_b(dst, arg_reg);
                        store_if_spilled(&mut e, &plan, val, dst);
                    }
                    Ty::I16 => {
                        let dst = dest_reg_or(&plan, val, SCRATCH0);
                        e.movzx_w(dst, arg_reg);
                        store_if_spilled(&mut e, &plan, val, dst);
                    }
                    Ty::I32 => {
                        let dst = dest_reg_or(&plan, val, SCRATCH0);
                        e.mov_reg(Width::W32, dst, arg_reg);
                        store_if_spilled(&mut e, &plan, val, dst);
                    }
                    _ => store_val(&mut e, &plan, val, arg_reg),
                }
            }
            ArgLoc::GprPair { lo, hi } => {
                i128_lower::store_i128_pair(
                    &mut e,
                    &plan,
                    val,
                    SYSV_GPR_ARGS[lo as usize],
                    SYSV_GPR_ARGS[hi as usize],
                );
            }
            ArgLoc::Stack { offset, ty: s_ty } => {
                if matches!(s_ty, Ty::V128(_)) {
                    let ValLoc::Stack(dst_off) = plan.val_locs[&val] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    e.movdqu_load(VEC_SCRATCH0, RBP, (16 + offset) as i32);
                    e.movdqu_store(RSP, dst_off as i32, VEC_SCRATCH0);
                } else if s_ty == Ty::I128 {
                    i128_lower::load_i128_from_rbp(&mut e, &plan, val, (16 + offset) as i32);
                } else {
                    let size = ty_mem_size(s_ty)?;
                    let dst = dest_reg_or(&plan, val, SCRATCH0);
                    e.load_mem(size, dst, RBP, (16 + offset) as i32);
                    store_if_spilled(&mut e, &plan, val, dst);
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
                // 1. Fuse `Sub(lhs, rhs) + Cmp(UGe|ULt, lhs, rhs) + Select` -> `sub; cmovb/cmovae`.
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
                            Cond::B
                        } else {
                            Cond::Ae
                        };
                        let sel_res = block.insts[i + 2].results[0];
                        let coalesced_dst = if i + 3 < inst_count
                            && plan.val_use_counts.get(&sel_res.0).copied().unwrap_or(0) == 1
                            && let Op::Store {
                                addr,
                                offset: 0,
                                val,
                                flags,
                            } = &block.insts[i + 3].op
                            && !flags.volatile
                            && *val == sel_res.0
                            && let Some(&slot_id) = plan.promoted_addr_of.get(addr)
                            && let Some(&SlotLoc::PromotedReg(sreg)) = plan.slot_locs.get(&slot_id)
                        {
                            Some(sreg)
                        } else {
                            None
                        };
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

                // 2. Fuse `IntBinOvf(Add|Sub) + Select(ovf, res, other)` -> `add/sub; cmovcc`.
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
                            IntOvfOp::SAddOvf | IntOvfOp::SSubOvf => Cond::O,
                            IntOvfOp::UAddOvf | IntOvfOp::USubOvf => Cond::B,
                            _ => unreachable!(),
                        };
                        let sel_res = block.insts[i + 1].results[0];
                        let coalesced_dst = if i + 2 < inst_count
                            && plan.val_use_counts.get(&sel_res.0).copied().unwrap_or(0) == 1
                            && let Op::Store {
                                addr,
                                offset: 0,
                                val,
                                flags,
                            } = &block.insts[i + 2].op
                            && !flags.volatile
                            && *val == sel_res.0
                            && let Some(&slot_id) = plan.promoted_addr_of.get(addr)
                            && let Some(&SlotLoc::PromotedReg(sreg)) = plan.slot_locs.get(&slot_id)
                        {
                            Some(sreg)
                        } else {
                            None
                        };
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

                // 3. Fuse `Cmp + Select` -> `cmp; cmovcc`.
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
                        emit_fused_cmp_select(
                            &mut e,
                            &plan,
                            &folds,
                            op,
                            lhs,
                            rhs,
                            block.insts[i + 1].results[0],
                            when_true,
                            when_false,
                        )?;
                        i += 2;
                        continue;
                    }
                }

                // 4. Coalesce `IntBin(Add|Sub) + Store(promoted_slot)` directly into `sreg`.
                if i + 1 < inst_count
                    && let Op::IntBin {
                        op: bin_op @ (IntBinOp::Add | IntBinOp::Sub),
                        lhs,
                        rhs,
                    } = block.insts[i].op
                    && matches!(block.insts[i].results[0].1, Ty::I32 | Ty::I64)
                    && let Op::Store {
                        addr,
                        offset: 0,
                        val,
                        flags,
                    } = &block.insts[i + 1].op
                    && !flags.volatile
                {
                    let res_val = block.insts[i].results[0].0;
                    let ty = block.insts[i].results[0].1;
                    if *val == res_val
                        && plan.val_use_counts.get(&res_val).copied().unwrap_or(0) == 1
                        && let Some(&slot_id) = plan.promoted_addr_of.get(addr)
                        && let Some(&SlotLoc::PromotedReg(sreg)) = plan.slot_locs.get(&slot_id)
                        && try_emit_coalesced_int_bin_to_reg(
                            &mut e, &plan, &folds, bin_op, ty, lhs, rhs, sreg,
                        )?
                    {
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
            emit_fused_branch(&mut e, &plan, &folds, kind, next_bb)?;
        } else {
            lower_term(
                &mut e,
                func,
                &plan,
                &folds,
                opt,
                stack_alloc,
                next_bb,
                &mut label_seq,
                &block.term,
            )?;
        }
    }

    e.finish(base_text_offset)
        .map_err(|msg| unsupported("label-fixup", msg))
}

/// Sound local codegen folding tables computed for `OptLevel::Basic`:
/// - `imm_consts`: `Op::Const` values whose every use is a foldable `imm32` RHS.
/// - `slot_load_alias`: intra-block `Op::Load`s from promoted slots that can read `sreg` directly.
#[derive(Debug, Default)]
pub(crate) struct LocalFoldInfo {
    imm_consts: BTreeMap<ValId, i32>,
    pub(crate) slot_load_alias: BTreeMap<ValId, Reg>,
}

/// Identify single-use `Cmp`, `Sub`, and `IntBinOvf` results that are guaranteed to be fused
/// during x86-64 lowering and therefore never need an allocated register or spill slot.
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
        // Check fused branch at block end (mirrors `try_match_fused_branch`).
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
                        && !matches!(op, IntOvfOp::UMulOvf) =>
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

        // Mirror the exact fusion loop in `lower_function` so elided vals match 1:1.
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

fn compute_foldable_imm_consts(func: &Function) -> BTreeMap<ValId, i32> {
    let mut val_types: BTreeMap<ValId, Ty> = BTreeMap::new();
    let mut const_candidates: BTreeMap<ValId, i32> = BTreeMap::new();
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
                    const_candidates.insert(inst.results[0].0, v);
                }
                Op::Const(Constant::I64(v)) => {
                    if let Ok(v32) = i32::try_from(v) {
                        const_candidates.insert(inst.results[0].0, v32);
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
                    if const_candidates.contains_key(rhs) {
                        foldable_const_uses.insert(*rhs);
                    }
                }
                Op::Cmp { op, lhs, rhs }
                    if !op.is_float() && matches!(val_types.get(lhs), Some(Ty::I32 | Ty::I64)) =>
                {
                    non_foldable_const_uses.insert(*lhs);
                    if const_candidates.contains_key(rhs) {
                        foldable_const_uses.insert(*rhs);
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
                IntOvfOp::SAddOvf | IntOvfOp::SSubOvf | IntOvfOp::SMulOvf => Cond::O,
                IntOvfOp::UAddOvf | IntOvfOp::USubOvf => Cond::B,
                IntOvfOp::UMulOvf => return None,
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
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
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
            if matches!(
                op,
                IntOvfOp::SAddOvf | IntOvfOp::UAddOvf | IntOvfOp::SSubOvf | IntOvfOp::USubOvf
            ) && let Some(&imm) = folds.imm_consts.get(rhs)
            {
                let r_dst = dest_reg_or(plan, res_val, SCRATCH0);
                load_val(e, plan, folds, *lhs, r_dst);
                match op {
                    IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => e.add_imm(w, r_dst, imm),
                    IntOvfOp::SSubOvf | IntOvfOp::USubOvf => e.sub_imm(w, r_dst, imm),
                    _ => unreachable!(),
                }
                store_if_spilled(e, plan, res_val, r_dst);
            } else {
                let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                let r_dst = match plan.val_locs[&res_val] {
                    ValLoc::Reg(rd) if rd != r_rhs => rd,
                    _ => SCRATCH0,
                };
                load_val(e, plan, folds, *lhs, r_dst);
                match op {
                    IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => e.add_reg(w, r_dst, r_rhs),
                    IntOvfOp::SSubOvf | IntOvfOp::USubOvf => e.sub_reg(w, r_dst, r_rhs),
                    IntOvfOp::SMulOvf => e.imul_reg(w, r_dst, r_rhs),
                    IntOvfOp::UMulOvf => unreachable!(),
                }
                // Note: `mov` (reg/mem) on x86-64 never modifies EFLAGS, so OF/CF stay intact.
                store_val(e, plan, res_val, r_dst);
            }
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
            emit_cond_branch_with_fallthrough(e, cond, then_bb, else_bb, next_bb);
        }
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
    if matches!(ty, Ty::I32 | Ty::I64)
        && let Some(&imm) = folds.imm_consts.get(&rhs)
    {
        let r_lhs = val_in_reg(e, plan, folds, lhs, SCRATCH0);
        e.cmp_imm(w, r_lhs, imm);
    } else {
        let r_lhs = if matches!(ty, Ty::I8 | Ty::I16) {
            load_val(e, plan, folds, lhs, SCRATCH0);
            if signed {
                sign_extend_narrow(e, ty, SCRATCH0);
            } else {
                zero_extend_narrow(e, ty, SCRATCH0);
            }
            SCRATCH0
        } else {
            val_in_reg(e, plan, folds, lhs, SCRATCH0)
        };
        let r_rhs = if matches!(ty, Ty::I8 | Ty::I16) {
            load_val(e, plan, folds, rhs, SCRATCH1);
            if signed {
                sign_extend_narrow(e, ty, SCRATCH1);
            } else {
                zero_extend_narrow(e, ty, SCRATCH1);
            }
            SCRATCH1
        } else {
            val_in_reg(e, plan, folds, rhs, SCRATCH1)
        };
        e.cmp_reg(w, r_lhs, r_rhs);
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
    let (other_val, move_other_cond) = if when_true == res_val {
        (when_false, flag_cond.invert())
    } else {
        (when_true, flag_cond)
    };
    let pref_dst = coalesced_dst.or_else(|| match plan.val_locs[&sel_val] {
        ValLoc::Reg(rd) => Some(rd),
        ValLoc::Stack(_) => None,
    });
    let r_other = val_in_reg(e, plan, folds, other_val, SCRATCH2);
    let r_dst = if let Some(&imm) = folds.imm_consts.get(&rhs) {
        let r_dst = match pref_dst {
            Some(rd) if rd != r_other => rd,
            _ => SCRATCH0,
        };
        load_val(e, plan, folds, lhs, r_dst);
        match op {
            IntOvfOp::SAddOvf | IntOvfOp::UAddOvf => e.add_imm(w, r_dst, imm),
            IntOvfOp::SSubOvf | IntOvfOp::USubOvf => e.sub_imm(w, r_dst, imm),
            _ => unreachable!(),
        }
        r_dst
    } else {
        let r_rhs = val_in_reg(e, plan, folds, rhs, SCRATCH1);
        let is_add = matches!(op, IntOvfOp::SAddOvf | IntOvfOp::UAddOvf);
        if is_add {
            match pref_dst {
                Some(rd) if rd != r_other && rd == r_rhs => {
                    let r_lhs = val_in_reg(e, plan, folds, lhs, SCRATCH0);
                    e.add_reg(w, rd, r_lhs);
                    rd
                }
                Some(rd) if rd != r_other => {
                    load_val(e, plan, folds, lhs, rd);
                    e.add_reg(w, rd, r_rhs);
                    rd
                }
                _ => {
                    load_val(e, plan, folds, lhs, SCRATCH0);
                    e.add_reg(w, SCRATCH0, r_rhs);
                    SCRATCH0
                }
            }
        } else {
            let r_dst = match pref_dst {
                Some(rd) if rd != r_other && rd != r_rhs => rd,
                _ => SCRATCH0,
            };
            load_val(e, plan, folds, lhs, r_dst);
            e.sub_reg(w, r_dst, r_rhs);
            r_dst
        }
    };
    e.cmovcc(w, move_other_cond, r_dst, r_other);
    if let Some(sreg) = coalesced_dst {
        if r_dst != sreg {
            e.mov_reg(w, sreg, r_dst);
        }
    } else {
        store_val(e, plan, sel_val, r_dst);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_emit_coalesced_int_bin_to_reg(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    op: IntBinOp,
    ty: Ty,
    lhs: ValId,
    rhs: ValId,
    dst: Reg,
) -> Result<bool, LowerError> {
    let w = int_width(ty)?;
    if let Some(&imm) = folds.imm_consts.get(&rhs) {
        let r_lhs = val_in_reg(e, plan, folds, lhs, SCRATCH0);
        if r_lhs == dst {
            match op {
                IntBinOp::Add => e.add_imm(w, dst, imm),
                IntBinOp::Sub => e.sub_imm(w, dst, imm),
                _ => unreachable!(),
            }
        } else {
            match op {
                IntBinOp::Add => e.lea_add_imm(w, dst, r_lhs, imm),
                IntBinOp::Sub => {
                    if let Some(neg) = imm.checked_neg() {
                        e.lea_add_imm(w, dst, r_lhs, neg);
                    } else {
                        load_val(e, plan, folds, lhs, dst);
                        e.sub_imm(w, dst, imm);
                    }
                }
                _ => unreachable!(),
            }
        }
        return Ok(true);
    }
    let r_rhs = val_in_reg(e, plan, folds, rhs, SCRATCH1);
    match op {
        IntBinOp::Add => {
            let r_lhs = val_in_reg(e, plan, folds, lhs, SCRATCH0);
            if dst == r_lhs {
                e.add_reg(w, dst, r_rhs);
            } else if dst == r_rhs {
                e.add_reg(w, dst, r_lhs);
            } else {
                e.lea_add_reg(w, dst, r_lhs, r_rhs);
            }
            Ok(true)
        }
        IntBinOp::Sub => {
            if dst == r_rhs {
                return Ok(false);
            }
            load_val(e, plan, folds, lhs, dst);
            e.sub_reg(w, dst, r_rhs);
            Ok(true)
        }
        _ => Ok(false),
    }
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
) -> Result<(), LowerError> {
    let (res_val, ty) = result;
    check_supported_ty(ty)?;
    let w = if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::F32) {
        Width::W32
    } else {
        Width::W64
    };
    let cond = emit_int_cmp(e, plan, folds, cmp_op, lhs, rhs)?;
    // `mov` and stack loads never modify EFLAGS on x86-64.
    let r_true = val_in_reg(e, plan, folds, when_true, SCRATCH1);
    match plan.val_locs[&res_val] {
        ValLoc::Reg(rd) if rd != r_true => {
            load_val(e, plan, folds, when_false, rd);
            e.cmovcc(w, cond, rd, r_true);
        }
        ValLoc::Reg(rd) => {
            let r_false = val_in_reg(e, plan, folds, when_false, SCRATCH1);
            e.cmovcc(w, cond.invert(), rd, r_false);
        }
        ValLoc::Stack(_) => {
            load_val(e, plan, folds, when_false, SCRATCH0);
            e.cmovcc(w, cond, SCRATCH0, r_true);
            store_if_spilled(e, plan, res_val, SCRATCH0);
        }
    }
    Ok(())
}

fn emit_cond_branch_with_fallthrough(
    e: &mut Emitter,
    cond: Cond,
    then_bb: BlockId,
    else_bb: BlockId,
    next_bb: Option<BlockId>,
) {
    if Some(then_bb) == next_bb && Some(else_bb) != next_bb {
        e.jcc_label(cond.invert(), bb_label(else_bb));
    } else {
        e.jcc_label(cond, bb_label(then_bb));
        if Some(else_bb) != next_bb {
            e.jmp_label(bb_label(else_bb));
        }
    }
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
            e.lea_mem(dst, RSP, slot_off as i32);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::DataAddr(data_id) => {
            let (res_val, _) = results[0];
            let sym = data_symbols[data_id].clone();
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.lea_rip_symbol(dst, sym);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::FuncAddr(func_id) => {
            let (res_val, _) = results[0];
            let sym = func_symbols[func_id].clone();
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.lea_rip_symbol(dst, sym);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::PtrAdd { base, offset } => {
            let (res_val, _) = results[0];
            let r_off = val_in_reg(e, plan, folds, *offset, SCRATCH1);
            let r_dst = match plan.val_locs[&res_val] {
                ValLoc::Reg(rd) if rd != r_off => rd,
                _ => SCRATCH0,
            };
            load_val(e, plan, folds, *base, r_dst);
            e.add_reg(Width::W64, r_dst, r_off);
            store_val(e, plan, res_val, r_dst);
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
                    Ty::I8 => e.movzx_b(dst, sreg),
                    Ty::I16 => e.movzx_w(dst, sreg),
                    Ty::I32 | Ty::F32 => e.mov_reg(Width::W32, dst, sreg),
                    _ => {
                        if dst != sreg {
                            e.mov_reg(Width::W64, dst, sreg);
                        }
                    }
                }
                store_if_spilled(e, plan, res_val, dst);
                return Ok(());
            }
            if matches!(ty, Ty::V128(_)) {
                let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH1);
                e.movdqu_load(VEC_SCRATCH0, r_addr, *offset);
                let ValLoc::Stack(off) = plan.val_locs[&res_val] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                e.movdqu_store(RSP, off as i32, VEC_SCRATCH0);
                return Ok(());
            }
            if *ty == Ty::I128 {
                i128_lower::lower_i128_load(e, plan, folds, res_val, *addr, *offset);
                return Ok(());
            }
            let size = ty_mem_size(*ty)?;
            let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH1);
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.load_mem(size, dst, r_addr, *offset);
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
                e.movdqu_load(VEC_SCRATCH0, RSP, off as i32);
                let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH1);
                e.movdqu_store(r_addr, *offset, VEC_SCRATCH0);
                return Ok(());
            }
            if let Some(&slot_id) = plan.promoted_addr_of.get(addr) {
                let SlotLoc::PromotedReg(sreg) = plan.slot_locs[&slot_id] else {
                    unreachable!()
                };
                let r_val = val_in_reg(e, plan, folds, *val, SCRATCH0);
                match val_ty {
                    Ty::I8 => e.movzx_b(sreg, r_val),
                    Ty::I16 => e.movzx_w(sreg, r_val),
                    Ty::I32 | Ty::F32 => e.mov_reg(Width::W32, sreg, r_val),
                    _ => {
                        if sreg != r_val {
                            e.mov_reg(Width::W64, sreg, r_val);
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
            let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH1);
            let r_val = val_in_reg(e, plan, folds, *val, SCRATCH0);
            e.store_mem(size, r_addr, *offset, r_val);
        }

        Op::Fence(_) => {
            e.mfence();
        }

        Op::MemCopy { dst, src, len } => {
            load_val(e, plan, folds, *dst, RDI);
            load_val(e, plan, folds, *src, RSI);
            load_val(e, plan, folds, *len, RCX);
            zero_extend_to_64(e, plan.val_types[len], RCX);
            e.rep_movsb();
        }

        Op::MemZero { dst, len } => {
            load_val(e, plan, folds, *dst, RDI);
            load_val(e, plan, folds, *len, RCX);
            zero_extend_to_64(e, plan.val_types[len], RCX);
            e.xor_reg(Width::W32, RAX, RAX);
            e.rep_stosb();
        }

        Op::IntBin { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            if ty == Ty::I128 {
                i128_lower::lower_i128_int_bin(e, plan, label_seq, *op, res_val, *lhs, *rhs);
                return Ok(());
            }
            let w = int_width(ty)?;
            match op {
                IntBinOp::Add | IntBinOp::Sub
                    if matches!(ty, Ty::I32 | Ty::I64) && folds.imm_consts.contains_key(rhs) =>
                {
                    let imm = folds.imm_consts[rhs];
                    let r_dst = dest_reg_or(plan, res_val, SCRATCH0);
                    let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
                    if r_dst == r_lhs {
                        match op {
                            IntBinOp::Add => e.add_imm(w, r_dst, imm),
                            IntBinOp::Sub => e.sub_imm(w, r_dst, imm),
                            _ => unreachable!(),
                        }
                    } else {
                        match op {
                            IntBinOp::Add => e.lea_add_imm(w, r_dst, r_lhs, imm),
                            IntBinOp::Sub => {
                                if let Some(neg) = imm.checked_neg() {
                                    e.lea_add_imm(w, r_dst, r_lhs, neg);
                                } else {
                                    load_val(e, plan, folds, *lhs, r_dst);
                                    e.sub_imm(w, r_dst, imm);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    store_if_spilled(e, plan, res_val, r_dst);
                }
                IntBinOp::Add if matches!(ty, Ty::I32 | Ty::I64) => {
                    let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
                    let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                    let r_dst = dest_reg_or(plan, res_val, SCRATCH0);
                    if r_dst == r_lhs {
                        e.add_reg(w, r_dst, r_rhs);
                    } else if r_dst == r_rhs {
                        e.add_reg(w, r_dst, r_lhs);
                    } else {
                        e.lea_add_reg(w, r_dst, r_lhs, r_rhs);
                    }
                    store_if_spilled(e, plan, res_val, r_dst);
                }
                IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul => {
                    let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                    let r_dst = match plan.val_locs[&res_val] {
                        ValLoc::Reg(rd) if rd != r_rhs => rd,
                        _ => SCRATCH0,
                    };
                    load_val(e, plan, folds, *lhs, r_dst);
                    match op {
                        IntBinOp::Add => e.add_reg(w, r_dst, r_rhs),
                        IntBinOp::Sub => e.sub_reg(w, r_dst, r_rhs),
                        IntBinOp::Mul => e.imul_reg(w, r_dst, r_rhs),
                        _ => unreachable!(),
                    }
                    mask_narrow(e, ty, r_dst);
                    store_val(e, plan, res_val, r_dst);
                }
                IntBinOp::UDiv | IntBinOp::URem => {
                    load_val(e, plan, folds, *lhs, SCRATCH0);
                    load_val(e, plan, folds, *rhs, SCRATCH1);
                    zero_extend_narrow(e, ty, SCRATCH0);
                    zero_extend_narrow(e, ty, SCRATCH1);
                    let l_ok = fresh_label(label_seq, ".Ludiv_ok");
                    e.test_reg(w, SCRATCH1, SCRATCH1);
                    e.jcc_label(Cond::Ne, l_ok.clone());
                    emit_trap_call(e, TrapKind::DivisionByZero, 0);
                    e.bind_label(l_ok);
                    e.xor_reg(Width::W32, RDX, RDX);
                    e.div_reg(w, SCRATCH1);
                    if *op == IntBinOp::URem {
                        e.mov_reg(w, SCRATCH0, RDX);
                    }
                    mask_narrow(e, ty, SCRATCH0);
                    store_val(e, plan, res_val, SCRATCH0);
                }
                IntBinOp::SDivFloor | IntBinOp::SRemFloor => {
                    load_val(e, plan, folds, *lhs, SCRATCH0);
                    load_val(e, plan, folds, *rhs, SCRATCH1);
                    sign_extend_narrow(e, ty, SCRATCH0);
                    sign_extend_narrow(e, ty, SCRATCH1);
                    let l_nonzero = fresh_label(label_seq, ".Lsdiv_nz");
                    let l_normal = fresh_label(label_seq, ".Lsdiv_norm");
                    let l_done = fresh_label(label_seq, ".Lsdiv_done");

                    // 1. Check divisor == 0 -> DivisionByZero trap.
                    e.test_reg(w, SCRATCH1, SCRATCH1);
                    e.jcc_label(Cond::Ne, l_nonzero.clone());
                    emit_trap_call(e, TrapKind::DivisionByZero, 0);

                    // 2. Check (lhs == MIN && rhs == -1) -> StoreOverflow trap (SDivFloor) or 0 (SRemFloor).
                    e.bind_label(l_nonzero);
                    let min_val: i64 = match ty {
                        Ty::I8 => i64::from(i8::MIN),
                        Ty::I16 => i64::from(i16::MIN),
                        Ty::I32 => i64::from(i32::MIN),
                        Ty::I64 => i64::MIN,
                        _ => unreachable!(),
                    };
                    e.mov_imm64(SCRATCH3, (-1i64) as u64);
                    e.cmp_reg(w, SCRATCH1, SCRATCH3);
                    e.jcc_label(Cond::Ne, l_normal.clone());
                    e.mov_imm64(SCRATCH3, min_val as u64);
                    e.cmp_reg(w, SCRATCH0, SCRATCH3);
                    e.jcc_label(Cond::Ne, l_normal.clone());
                    if *op == IntBinOp::SDivFloor {
                        emit_trap_call(e, TrapKind::StoreOverflow, 0);
                    } else {
                        e.xor_reg(Width::W32, SCRATCH0, SCRATCH0);
                        e.jmp_label(l_done.clone());
                    }

                    e.bind_label(l_normal);
                    e.mov_reg(Width::W64, SCRATCH2, SCRATCH0);
                    match w {
                        Width::W32 => e.cdq(),
                        Width::W64 => e.cqo(),
                    }
                    e.idiv_reg(w, SCRATCH1);
                    e.xor_reg(w, SCRATCH2, SCRATCH1);
                    e.test_reg(w, SCRATCH2, SCRATCH2);
                    e.setcc(Cond::L, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                    e.test_reg(w, RDX, RDX);
                    e.setcc(Cond::Ne, SCRATCH4);
                    e.movzx_b(SCRATCH4, SCRATCH4);
                    e.and_reg(Width::W32, SCRATCH3, SCRATCH4);
                    if *op == IntBinOp::SDivFloor {
                        e.mov_reg(w, SCRATCH4, RAX);
                        e.add_imm8(w, SCRATCH4, -1);
                        e.test_reg(Width::W32, SCRATCH3, SCRATCH3);
                        e.cmovcc(w, Cond::Ne, RAX, SCRATCH4);
                    } else {
                        e.mov_reg(w, SCRATCH4, RDX);
                        e.add_reg(w, SCRATCH4, SCRATCH1);
                        e.mov_reg(w, RAX, RDX);
                        e.test_reg(Width::W32, SCRATCH3, SCRATCH3);
                        e.cmovcc(w, Cond::Ne, RAX, SCRATCH4);
                    }
                    e.bind_label(l_done);
                    mask_narrow(e, ty, SCRATCH0);
                    store_val(e, plan, res_val, SCRATCH0);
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
            load_val(e, plan, folds, *lhs, SCRATCH0);
            let rhs_imm = if matches!(ty, Ty::I32 | Ty::I64)
                && matches!(
                    op,
                    IntOvfOp::SAddOvf | IntOvfOp::SSubOvf | IntOvfOp::UAddOvf | IntOvfOp::USubOvf
                ) {
                folds.imm_consts.get(rhs).copied()
            } else {
                None
            };
            if rhs_imm.is_none() {
                load_val(e, plan, folds, *rhs, SCRATCH1);
            }

            match (op, ty) {
                (IntOvfOp::SAddOvf, Ty::I32 | Ty::I64) => {
                    let w = int_width(ty)?;
                    if let Some(imm) = rhs_imm {
                        e.add_imm(w, SCRATCH0, imm);
                    } else {
                        e.add_reg(w, SCRATCH0, SCRATCH1);
                    }
                    e.setcc(Cond::O, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                }
                (IntOvfOp::SSubOvf, Ty::I32 | Ty::I64) => {
                    let w = int_width(ty)?;
                    if let Some(imm) = rhs_imm {
                        e.sub_imm(w, SCRATCH0, imm);
                    } else {
                        e.sub_reg(w, SCRATCH0, SCRATCH1);
                    }
                    e.setcc(Cond::O, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                }
                (IntOvfOp::UAddOvf, Ty::I32 | Ty::I64) => {
                    let w = int_width(ty)?;
                    if let Some(imm) = rhs_imm {
                        e.add_imm(w, SCRATCH0, imm);
                    } else {
                        e.add_reg(w, SCRATCH0, SCRATCH1);
                    }
                    e.setcc(Cond::B, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                }
                (IntOvfOp::USubOvf, Ty::I32 | Ty::I64) => {
                    let w = int_width(ty)?;
                    if let Some(imm) = rhs_imm {
                        e.sub_imm(w, SCRATCH0, imm);
                    } else {
                        e.sub_reg(w, SCRATCH0, SCRATCH1);
                    }
                    e.setcc(Cond::B, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                }
                (IntOvfOp::SMulOvf, Ty::I32 | Ty::I64) => {
                    let w = int_width(ty)?;
                    e.imul_reg(w, SCRATCH0, SCRATCH1);
                    e.setcc(Cond::O, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                }
                (IntOvfOp::UMulOvf, Ty::I32 | Ty::I64) => {
                    let w = int_width(ty)?;
                    e.mul_reg(w, SCRATCH1);
                    e.setcc(Cond::B, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                }
                (IntOvfOp::SAddOvf | IntOvfOp::SSubOvf | IntOvfOp::SMulOvf, Ty::I8 | Ty::I16) => {
                    sign_extend_to_64(e, ty, SCRATCH0);
                    sign_extend_to_64(e, ty, SCRATCH1);
                    match op {
                        IntOvfOp::SAddOvf => e.add_reg(Width::W64, SCRATCH0, SCRATCH1),
                        IntOvfOp::SSubOvf => e.sub_reg(Width::W64, SCRATCH0, SCRATCH1),
                        IntOvfOp::SMulOvf => e.imul_reg(Width::W64, SCRATCH0, SCRATCH1),
                        _ => unreachable!(),
                    }
                    e.mov_reg(Width::W64, SCRATCH2, SCRATCH0);
                    sign_extend_to_64(e, ty, SCRATCH2);
                    e.cmp_reg(Width::W64, SCRATCH0, SCRATCH2);
                    e.setcc(Cond::Ne, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                    mask_narrow(e, ty, SCRATCH0);
                }
                (IntOvfOp::UAddOvf | IntOvfOp::USubOvf | IntOvfOp::UMulOvf, Ty::I8 | Ty::I16) => {
                    zero_extend_to_64(e, ty, SCRATCH0);
                    zero_extend_to_64(e, ty, SCRATCH1);
                    match op {
                        IntOvfOp::UAddOvf => e.add_reg(Width::W64, SCRATCH0, SCRATCH1),
                        IntOvfOp::USubOvf => e.sub_reg(Width::W64, SCRATCH0, SCRATCH1),
                        IntOvfOp::UMulOvf => e.imul_reg(Width::W64, SCRATCH0, SCRATCH1),
                        _ => unreachable!(),
                    }
                    e.mov_reg(Width::W64, SCRATCH2, SCRATCH0);
                    mask_narrow(e, ty, SCRATCH2);
                    e.cmp_reg(Width::W64, SCRATCH0, SCRATCH2);
                    e.setcc(Cond::Ne, SCRATCH3);
                    e.movzx_b(SCRATCH3, SCRATCH3);
                    mask_narrow(e, ty, SCRATCH0);
                }
                _ => {
                    return Err(unsupported(
                        "int-ovf",
                        format!("overflow op {op:?} on {ty:?} not supported"),
                    ));
                }
            }

            store_val(e, plan, res_val, SCRATCH0);
            store_val(e, plan, ovf_val, SCRATCH3);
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
            store_val(e, plan, res_val, SCRATCH0);
        }

        Op::FloatBin { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            let fp = fp_width(ty)
                .ok_or_else(|| unsupported("float-bin", format!("non-float ty `{ty:?}`")))?;
            let r_lhs = val_in_reg(e, plan, folds, *lhs, SCRATCH0);
            let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
            e.mov_gpr_to_xmm(fp, FP_SCRATCH0, r_lhs);
            e.mov_gpr_to_xmm(fp, FP_SCRATCH1, r_rhs);
            match op {
                FloatBinOp::Add => e.fadd(fp, FP_SCRATCH0, FP_SCRATCH1),
                FloatBinOp::Sub => e.fsub(fp, FP_SCRATCH0, FP_SCRATCH1),
                FloatBinOp::Mul => e.fmul(fp, FP_SCRATCH0, FP_SCRATCH1),
                FloatBinOp::Div => e.fdiv(fp, FP_SCRATCH0, FP_SCRATCH1),
            }
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.mov_xmm_to_gpr(fp, dst, FP_SCRATCH0);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Fma { a, b, c } => {
            let (res_val, ty) = results[0];
            let fp =
                fp_width(ty).ok_or_else(|| unsupported("fma", format!("non-float ty `{ty:?}`")))?;
            let r_a = val_in_reg(e, plan, folds, *a, SCRATCH0);
            e.mov_gpr_to_xmm(fp, FP_SCRATCH0, r_a);
            let r_b = val_in_reg(e, plan, folds, *b, SCRATCH0);
            e.mov_gpr_to_xmm(fp, FP_SCRATCH1, r_b);
            let r_c = val_in_reg(e, plan, folds, *c, SCRATCH0);
            e.mov_gpr_to_xmm(fp, FP_SCRATCH2, r_c);
            e.vfmadd213(fp, FP_SCRATCH0, FP_SCRATCH1, FP_SCRATCH2);
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            e.mov_xmm_to_gpr(fp, dst, FP_SCRATCH0);
            store_if_spilled(e, plan, res_val, dst);
        }

        Op::Bit { op, lhs, rhs } => {
            let (res_val, ty) = results[0];
            if ty == Ty::I128 {
                i128_lower::lower_i128_bit(e, plan, label_seq, *op, res_val, *lhs, *rhs);
                return Ok(());
            }
            let w = int_width(ty)?;
            load_val(e, plan, folds, *lhs, SCRATCH0);
            match op {
                BitOp::And => {
                    let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                    e.and_reg(w, SCRATCH0, r_rhs);
                }
                BitOp::Or => {
                    let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                    e.or_reg(w, SCRATCH0, r_rhs);
                }
                BitOp::Xor => {
                    let r_rhs = val_in_reg(e, plan, folds, *rhs, SCRATCH1);
                    e.xor_reg(w, SCRATCH0, r_rhs);
                }
                BitOp::Shl => {
                    load_val(e, plan, folds, *rhs, RCX);
                    mask_narrow_shift_count(e, ty, RCX);
                    e.shl_cl(w, SCRATCH0);
                }
                BitOp::LShr => {
                    zero_extend_narrow(e, ty, SCRATCH0);
                    load_val(e, plan, folds, *rhs, RCX);
                    mask_narrow_shift_count(e, ty, RCX);
                    e.shr_cl(w, SCRATCH0);
                }
                BitOp::AShr => {
                    sign_extend_narrow(e, ty, SCRATCH0);
                    load_val(e, plan, folds, *rhs, RCX);
                    mask_narrow_shift_count(e, ty, RCX);
                    e.sar_cl(w, SCRATCH0);
                }
            }
            mask_narrow(e, ty, SCRATCH0);
            store_val(e, plan, res_val, SCRATCH0);
        }

        Op::BitNot(src) => {
            let (res_val, ty) = results[0];
            if ty == Ty::I128 {
                i128_lower::lower_i128_bitnot(e, plan, res_val, *src);
                return Ok(());
            }
            let w = int_width(ty)?;
            let dst = dest_reg_or(plan, res_val, SCRATCH0);
            load_val(e, plan, folds, *src, dst);
            e.not_reg(w, dst);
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
                e.mov_gpr_to_xmm(fp, FP_SCRATCH0, r_lhs);
                e.mov_gpr_to_xmm(fp, FP_SCRATCH1, r_rhs);
                match op {
                    CmpOp::FEq => {
                        e.ucomi(fp, FP_SCRATCH0, FP_SCRATCH1);
                        e.setcc(Cond::E, SCRATCH0);
                        e.setcc(Cond::Np, SCRATCH1);
                        e.and_reg(Width::W32, SCRATCH0, SCRATCH1);
                        e.movzx_b(SCRATCH0, SCRATCH0);
                    }
                    CmpOp::FNe => {
                        e.ucomi(fp, FP_SCRATCH0, FP_SCRATCH1);
                        e.setcc(Cond::Ne, SCRATCH0);
                        e.setcc(Cond::P, SCRATCH1);
                        e.or_reg(Width::W32, SCRATCH0, SCRATCH1);
                        e.movzx_b(SCRATCH0, SCRATCH0);
                    }
                    CmpOp::FGt => {
                        e.ucomi(fp, FP_SCRATCH0, FP_SCRATCH1);
                        e.setcc(Cond::A, SCRATCH0);
                        e.movzx_b(SCRATCH0, SCRATCH0);
                    }
                    CmpOp::FGe => {
                        e.ucomi(fp, FP_SCRATCH0, FP_SCRATCH1);
                        e.setcc(Cond::Ae, SCRATCH0);
                        e.movzx_b(SCRATCH0, SCRATCH0);
                    }
                    CmpOp::FLt => {
                        e.ucomi(fp, FP_SCRATCH1, FP_SCRATCH0);
                        e.setcc(Cond::A, SCRATCH0);
                        e.movzx_b(SCRATCH0, SCRATCH0);
                    }
                    CmpOp::FLe => {
                        e.ucomi(fp, FP_SCRATCH1, FP_SCRATCH0);
                        e.setcc(Cond::Ae, SCRATCH0);
                        e.movzx_b(SCRATCH0, SCRATCH0);
                    }
                    _ => unreachable!(),
                }
                store_val(e, plan, res_val, SCRATCH0);
            } else {
                let cond = emit_int_cmp(e, plan, folds, *op, *lhs, *rhs)?;
                let dst = dest_reg_or(plan, res_val, SCRATCH0);
                e.setcc(cond, dst);
                e.movzx_b(dst, dst);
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
                let l_false = fresh_label(label_seq, ".Lvsel_false");
                let l_done = fresh_label(label_seq, ".Lvsel_done");
                load_val(e, plan, folds, *cond, SCRATCH0);
                e.movzx_b(SCRATCH0, SCRATCH0);
                e.test_reg(Width::W32, SCRATCH0, SCRATCH0);
                e.jcc_label(Cond::E, l_false.clone());
                let ValLoc::Stack(t_off) = plan.val_locs[when_true] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                e.movdqu_load(VEC_SCRATCH0, RSP, t_off as i32);
                e.jmp_label(l_done.clone());
                e.bind_label(l_false);
                let ValLoc::Stack(f_off) = plan.val_locs[when_false] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                e.movdqu_load(VEC_SCRATCH0, RSP, f_off as i32);
                e.bind_label(l_done);
                let ValLoc::Stack(d_off) = plan.val_locs[&res_val] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                e.movdqu_store(RSP, d_off as i32, VEC_SCRATCH0);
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
                Width::W64
            };
            load_val(e, plan, folds, *cond, SCRATCH2);
            e.movzx_b(SCRATCH2, SCRATCH2);
            load_val(e, plan, folds, *when_false, SCRATCH0);
            let r_true = val_in_reg(e, plan, folds, *when_true, SCRATCH1);
            e.test_reg(Width::W32, SCRATCH2, SCRATCH2);
            e.cmovcc(w, Cond::Ne, SCRATCH0, r_true);
            store_val(e, plan, res_val, SCRATCH0);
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
            let fp_count = load_call_args(e, plan, folds, args, &callee.sig.params)?;
            e.mov_imm64(RAX, u64::from(fp_count));
            e.call_symbol(callee_sym);
            store_call_results(e, plan, results);
        }

        Op::CallImport { import, args } => {
            let imp = program.import(*import).expect("validated import exists");
            for &ty in imp.sig.params.iter().chain(imp.sig.rets.iter()) {
                check_supported_ty(ty)?;
            }
            let imp_sym = import_symbols[import].clone();
            let fp_count = load_call_args(e, plan, folds, args, &imp.sig.params)?;
            e.mov_imm64(RAX, u64::from(fp_count));
            e.call_symbol(imp_sym);
            store_call_results(e, plan, results);
        }

        Op::CallIndirect { callee, sig, args } => {
            for &ty in sig.params.iter().chain(sig.rets.iter()) {
                check_supported_ty(ty)?;
            }
            load_val(e, plan, folds, *callee, R11);
            let fp_count = load_call_args(e, plan, folds, args, &sig.params)?;
            e.mov_imm64(RAX, u64::from(fp_count));
            e.call_reg(R11);
            store_call_results(e, plan, results);
        }

        Op::Atomic {
            op: atomic_op,
            addr,
            val,
            expected,
            ordering,
        } => match atomic_op {
            AtomicOp::Load => {
                let (res_val, ty) = results[0];
                if ty == Ty::I128 {
                    return Err(unsupported(
                        "atomic-i128",
                        "i128 atomic load not yet supported",
                    ));
                }
                let size = ty_mem_size(ty)?;
                let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH1);
                let dst = dest_reg_or(plan, res_val, SCRATCH0);
                // x86-64 TSO guarantees acquire/seq-cst load ordering for aligned `MOV`
                // when seq-cst stores emit `MFENCE`.
                e.load_mem(size, dst, r_addr, 0);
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
                let r_addr = val_in_reg(e, plan, folds, *addr, SCRATCH1);
                let r_val = val_in_reg(e, plan, folds, val_id, SCRATCH0);
                e.store_mem(size, r_addr, 0, r_val);
                if *ordering == Ordering::SeqCst {
                    e.mfence();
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
                load_val(e, plan, folds, val_id, SCRATCH0);
                load_val(e, plan, folds, *addr, SCRATCH1);
                e.lock_xadd(size, SCRATCH1, SCRATCH0);
                mask_narrow(e, ty, SCRATCH0);
                if ty == Ty::I32 {
                    e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
                }
                store_val(e, plan, res_val, SCRATCH0);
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
                load_val(e, plan, folds, val_id, SCRATCH0);
                load_val(e, plan, folds, *addr, SCRATCH1);
                e.xchg_mem(size, SCRATCH1, SCRATCH0);
                mask_narrow(e, ty, SCRATCH0);
                if ty == Ty::I32 {
                    e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
                }
                store_val(e, plan, res_val, SCRATCH0);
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
                // `LOCK CMPXCHG [R10], R11` compares against `RAX` and returns old value in `RAX`.
                load_val(e, plan, folds, exp_id, RAX);
                load_val(e, plan, folds, *addr, SCRATCH1);
                load_val(e, plan, folds, val_id, SCRATCH2);
                e.lock_cmpxchg(size, SCRATCH1, SCRATCH2);
                mask_narrow(e, ty, RAX);
                if ty == Ty::I32 {
                    e.mov_reg(Width::W32, RAX, RAX);
                }
                store_val(e, plan, res_val, RAX);
            }
        },
    }

    Ok(())
}

fn int_cmp_cond(op: CmpOp) -> (bool, Cond) {
    match op {
        CmpOp::Eq => (false, Cond::E),
        CmpOp::Ne => (false, Cond::Ne),
        CmpOp::SLt => (true, Cond::L),
        CmpOp::SLe => (true, Cond::Le),
        CmpOp::SGt => (true, Cond::G),
        CmpOp::SGe => (true, Cond::Ge),
        CmpOp::ULt => (false, Cond::B),
        CmpOp::ULe => (false, Cond::Be),
        CmpOp::UGt => (false, Cond::A),
        CmpOp::UGe => (false, Cond::Ae),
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
                IntSatOp::SAddSat => e.add_reg(Width::W64, SCRATCH0, SCRATCH1),
                IntSatOp::SSubSat => e.sub_reg(Width::W64, SCRATCH0, SCRATCH1),
                _ => unreachable!(),
            }
            e.mov_imm64(SCRATCH3, min_v as u64);
            e.cmp_reg(Width::W64, SCRATCH0, SCRATCH3);
            e.cmovcc(Width::W64, Cond::L, SCRATCH0, SCRATCH3);
            e.mov_imm64(SCRATCH3, max_v as u64);
            e.cmp_reg(Width::W64, SCRATCH0, SCRATCH3);
            e.cmovcc(Width::W64, Cond::G, SCRATCH0, SCRATCH3);
            mask_narrow(e, ty, SCRATCH0);
            if ty == Ty::I32 {
                e.mov_reg(Width::W32, SCRATCH0, SCRATCH0);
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
                    e.add_reg(Width::W64, SCRATCH0, SCRATCH1);
                    e.mov_imm64(SCRATCH3, max_v);
                    e.cmp_reg(Width::W64, SCRATCH0, SCRATCH3);
                    e.cmovcc(Width::W64, Cond::A, SCRATCH0, SCRATCH3);
                }
                IntSatOp::USubSat => {
                    e.xor_reg(Width::W32, SCRATCH3, SCRATCH3);
                    e.sub_reg(Width::W64, SCRATCH0, SCRATCH1);
                    e.cmovcc(Width::W64, Cond::B, SCRATCH0, SCRATCH3);
                }
                _ => unreachable!(),
            }
        }
        (IntSatOp::SAddSat, Ty::I64) => {
            e.mov_imm64(SCRATCH3, i64::MAX as u64);
            e.mov_imm64(SCRATCH4, i64::MIN as u64);
            e.test_reg(Width::W64, SCRATCH1, SCRATCH1);
            e.cmovcc(Width::W64, Cond::L, SCRATCH3, SCRATCH4);
            e.add_reg(Width::W64, SCRATCH0, SCRATCH1);
            e.cmovcc(Width::W64, Cond::O, SCRATCH0, SCRATCH3);
        }
        (IntSatOp::SSubSat, Ty::I64) => {
            e.mov_imm64(SCRATCH3, i64::MIN as u64);
            e.mov_imm64(SCRATCH4, i64::MAX as u64);
            e.test_reg(Width::W64, SCRATCH1, SCRATCH1);
            e.cmovcc(Width::W64, Cond::L, SCRATCH3, SCRATCH4);
            e.sub_reg(Width::W64, SCRATCH0, SCRATCH1);
            e.cmovcc(Width::W64, Cond::O, SCRATCH0, SCRATCH3);
        }
        (IntSatOp::UAddSat, Ty::I64) => {
            e.mov_imm64(SCRATCH3, u64::MAX);
            e.add_reg(Width::W64, SCRATCH0, SCRATCH1);
            e.cmovcc(Width::W64, Cond::B, SCRATCH0, SCRATCH3);
        }
        (IntSatOp::USubSat, Ty::I64) => {
            e.xor_reg(Width::W32, SCRATCH3, SCRATCH3);
            e.sub_reg(Width::W64, SCRATCH0, SCRATCH1);
            e.cmovcc(Width::W64, Cond::B, SCRATCH0, SCRATCH3);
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
            e.cvtsi2fp_i64(fp, FP_SCRATCH0, SCRATCH0);
            e.mov_xmm_to_gpr(fp, SCRATCH0, FP_SCRATCH0);
        }
        ConvertOp::UIntToFloat => {
            let fp = fp_width(dst)
                .ok_or_else(|| unsupported("convert", format!("UIntToFloat dst {dst:?}")))?;
            if src_ty == Ty::I64 {
                let l_high = fresh_label(label_seq, ".Lu2f_high");
                let l_done = fresh_label(label_seq, ".Lu2f_done");
                e.test_reg(Width::W64, SCRATCH0, SCRATCH0);
                e.jcc_label(Cond::S, l_high.clone());
                e.cvtsi2fp_i64(fp, FP_SCRATCH0, SCRATCH0);
                e.jmp_label(l_done.clone());
                e.bind_label(l_high);
                e.mov_reg(Width::W64, SCRATCH1, SCRATCH0);
                e.shr_imm(Width::W64, SCRATCH0, 1);
                e.and_imm8(Width::W64, SCRATCH1, 1);
                e.or_reg(Width::W64, SCRATCH0, SCRATCH1);
                e.cvtsi2fp_i64(fp, FP_SCRATCH0, SCRATCH0);
                e.fadd(fp, FP_SCRATCH0, FP_SCRATCH0);
                e.bind_label(l_done);
            } else {
                zero_extend_to_64(e, src_ty, SCRATCH0);
                e.cvtsi2fp_i64(fp, FP_SCRATCH0, SCRATCH0);
            }
            e.mov_xmm_to_gpr(fp, SCRATCH0, FP_SCRATCH0);
        }
        ConvertOp::FloatToSInt(mode) => {
            lower_float_to_int(e, label_seq, src_ty, dst, mode, true)?;
        }
        ConvertOp::FloatToUInt(mode) => {
            lower_float_to_int(e, label_seq, src_ty, dst, mode, false)?;
        }
        ConvertOp::FloatPromote => {
            e.mov_gpr_to_xmm(FpWidth::F32, FP_SCRATCH0, SCRATCH0);
            e.cvtss2sd(FP_SCRATCH0, FP_SCRATCH0);
            e.mov_xmm_to_gpr(FpWidth::F64, SCRATCH0, FP_SCRATCH0);
        }
        ConvertOp::FloatDemote => {
            e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH0, SCRATCH0);
            e.cvtsd2ss(FP_SCRATCH0, FP_SCRATCH0);
            e.mov_xmm_to_gpr(FpWidth::F32, SCRATCH0, FP_SCRATCH0);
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
            e.mov_gpr_to_xmm(FpWidth::F32, FP_SCRATCH0, SCRATCH0);
            e.cvtss2sd(FP_SCRATCH0, FP_SCRATCH0);
        }
        Ty::F64 => {
            e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH0, SCRATCH0);
        }
        _ => {
            return Err(unsupported(
                "float-to-int",
                format!("non-float src {src_ty:?}"),
            ));
        }
    }

    let round_imm = match mode {
        RoundingMode::HalfEven => RoundImm::NearestEven,
        RoundingMode::Floor => RoundImm::Floor,
        RoundingMode::Ceil => RoundImm::Ceil,
        RoundingMode::Trunc => RoundImm::Trunc,
    };
    e.roundsd(FP_SCRATCH0, FP_SCRATCH0, round_imm);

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

    let l_ok_lo = fresh_label(label_seq, ".Lf2i_ok_lo");
    let l_ok_hi = fresh_label(label_seq, ".Lf2i_ok_hi");
    let l_trap = fresh_label(label_seq, ".Lf2i_trap");

    e.mov_imm64(SCRATCH1, min_incl.to_bits());
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, SCRATCH1);
    e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
    e.jcc_label(Cond::Ae, l_ok_lo.clone());
    e.jmp_label(l_trap.clone());

    e.bind_label(l_ok_lo);
    e.mov_imm64(SCRATCH1, max_bound.to_bits());
    e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, SCRATCH1);
    e.ucomi(FpWidth::F64, FP_SCRATCH1, FP_SCRATCH0);
    let upper_cond = if upper_excl { Cond::A } else { Cond::Ae };
    e.jcc_label(upper_cond, l_ok_hi.clone());

    e.bind_label(l_trap);
    emit_trap_call(e, TrapKind::ConversionFailed, 0);

    e.bind_label(l_ok_hi);
    if signed || dst != Ty::I64 {
        e.cvttsd2si_i64(SCRATCH0, FP_SCRATCH0);
    } else {
        let l_big = fresh_label(label_seq, ".Lf2u64_big");
        let l_done = fresh_label(label_seq, ".Lf2u64_done");
        e.mov_imm64(SCRATCH1, 9_223_372_036_854_775_808.0_f64.to_bits());
        e.mov_gpr_to_xmm(FpWidth::F64, FP_SCRATCH1, SCRATCH1);
        e.ucomi(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
        e.jcc_label(Cond::Ae, l_big.clone());
        e.cvttsd2si_i64(SCRATCH0, FP_SCRATCH0);
        e.jmp_label(l_done.clone());
        e.bind_label(l_big);
        e.fsub(FpWidth::F64, FP_SCRATCH0, FP_SCRATCH1);
        e.cvttsd2si_i64(SCRATCH0, FP_SCRATCH0);
        e.mov_imm64(SCRATCH1, 1u64 << 63);
        e.xor_reg(Width::W64, SCRATCH0, SCRATCH1);
        e.bind_label(l_done);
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
                    compute_sysv_amd64_args(&callee.sig.params).aligned_stack_bytes
                }
                Op::CallImport { import, .. } => {
                    let imp = program.import(*import).expect("validated import exists");
                    compute_sysv_amd64_args(&imp.sig.params).aligned_stack_bytes
                }
                Op::CallIndirect { sig, .. } => {
                    compute_sysv_amd64_args(&sig.params).aligned_stack_bytes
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
) -> Result<u8, LowerError> {
    let abi = compute_sysv_amd64_args(param_tys);
    // 1. Store all stack-spilled outgoing arguments at `[rsp + offset]`.
    //    Use only SCRATCH0 (RAX), SCRATCH1 (R10), and VEC_SCRATCH0 (XMM8) so R11 (indirect callee)
    //    and arg regs stay intact.
    for (&arg, &loc) in args.iter().zip(abi.args.iter()) {
        if let ArgLoc::Stack { offset, ty } = loc {
            if matches!(ty, Ty::V128(_)) {
                let ValLoc::Stack(src_off) = plan.val_locs[&arg] else {
                    unreachable!("v128 values always have 16-byte aligned stack homes");
                };
                e.movdqu_load(VEC_SCRATCH0, RSP, src_off as i32);
                e.movdqu_store(RSP, offset as i32, VEC_SCRATCH0);
            } else if ty == Ty::I128 {
                i128_lower::store_i128_to_rsp(e, plan, arg, offset);
            } else {
                load_val(e, plan, folds, arg, SCRATCH0);
                match ty {
                    Ty::I8 => e.movzx_b(SCRATCH0, SCRATCH0),
                    Ty::I16 => e.movzx_w(SCRATCH0, SCRATCH0),
                    Ty::I32 | Ty::F32 => e.mov_reg(Width::W32, SCRATCH0, SCRATCH0),
                    Ty::I64 | Ty::F64 | Ty::Ptr => {}
                    other => {
                        return Err(unsupported(
                            "call-args",
                            format!("unsupported stack arg type `{other:?}`"),
                        ));
                    }
                }
                e.store_mem(MemSize::B8, RSP, offset as i32, SCRATCH0);
            }
        }
    }
    // 2. Populate GPR and XMM argument registers.
    for (&arg, &loc) in args.iter().zip(abi.args.iter()) {
        match loc {
            ArgLoc::FpReg(fp_reg) => {
                let ty = plan.val_types[&arg];
                if matches!(ty, Ty::V128(_)) {
                    let ValLoc::Stack(src_off) = plan.val_locs[&arg] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    e.movdqu_load(fp_reg, RSP, src_off as i32);
                } else {
                    let fp = fp_width(ty).expect("float arg loc matches float ty");
                    let r = val_in_reg(e, plan, folds, arg, SCRATCH1);
                    e.mov_gpr_to_xmm(fp, fp_reg, r);
                }
            }
            ArgLoc::GprReg(gpr_idx) => {
                load_val(e, plan, folds, arg, SYSV_GPR_ARGS[gpr_idx as usize]);
            }
            ArgLoc::GprPair { lo, hi } => {
                i128_lower::load_i128_pair(
                    e,
                    plan,
                    arg,
                    SYSV_GPR_ARGS[lo as usize],
                    SYSV_GPR_ARGS[hi as usize],
                );
            }
            ArgLoc::Stack { .. } => {}
        }
    }
    Ok(abi.fp_reg_count)
}

fn store_call_results(e: &mut Emitter, plan: &AllocPlan, results: &[(ValId, Ty)]) {
    const RET_GPRS: [Reg; 3] = [RAX, RDX, RCX];
    let mut next_gpr = 0usize;
    let mut next_fp: Xmm = 0;
    for &(res_val, ty) in results {
        if matches!(ty, Ty::V128(_)) {
            let ValLoc::Stack(off) = plan.val_locs[&res_val] else {
                unreachable!("v128 values always have 16-byte aligned stack homes");
            };
            e.movdqu_store(RSP, off as i32, next_fp);
            next_fp += 1;
        } else if let Some(fp) = fp_width(ty) {
            let dst = dest_reg_or(plan, res_val, SCRATCH1);
            e.mov_xmm_to_gpr(fp, dst, next_fp);
            store_if_spilled(e, plan, res_val, dst);
            next_fp += 1;
        } else if ty == Ty::I128 {
            i128_lower::store_i128_pair(
                e,
                plan,
                res_val,
                RET_GPRS[next_gpr],
                RET_GPRS[next_gpr + 1],
            );
            next_gpr += 2;
        } else {
            store_val(e, plan, res_val, RET_GPRS[next_gpr]);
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
    stack_alloc: u32,
    next_bb: Option<BlockId>,
    label_seq: &mut u32,
    term: &Term,
) -> Result<(), LowerError> {
    match term {
        Term::Jump { target, args } => {
            emit_block_arg_copies(e, func, plan, folds, *target, args);
            if Some(*target) != next_bb {
                e.jmp_label(bb_label(*target));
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
            e.movzx_b(SCRATCH0, SCRATCH0);
            e.test_reg(Width::W32, SCRATCH0, SCRATCH0);
            if then_args.is_empty() && else_args.is_empty() {
                if opt == OptLevel::Basic {
                    emit_cond_branch_with_fallthrough(e, Cond::Ne, *then_bb, *else_bb, next_bb);
                } else {
                    e.jcc_label(Cond::Ne, bb_label(*then_bb));
                    if Some(*else_bb) != next_bb {
                        e.jmp_label(bb_label(*else_bb));
                    }
                }
            } else {
                let edge_then = fresh_label(label_seq, ".Lbr_then");
                e.jcc_label(Cond::Ne, edge_then.clone());
                emit_block_arg_copies(e, func, plan, folds, *else_bb, else_args);
                e.jmp_label(bb_label(*else_bb));
                e.bind_label(edge_then);
                emit_block_arg_copies(e, func, plan, folds, *then_bb, then_args);
                if Some(*then_bb) != next_bb {
                    e.jmp_label(bb_label(*then_bb));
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
                let lbl = fresh_label(label_seq, ".Lsw_case");
                e.mov_imm64(SCRATCH1, case.value as u64);
                e.cmp_reg(Width::W64, SCRATCH0, SCRATCH1);
                e.jcc_label(Cond::E, lbl.clone());
                case_labels.push(lbl);
            }

            emit_block_arg_copies(e, func, plan, folds, *default_bb, default_args);
            e.jmp_label(bb_label(*default_bb));

            for (case, lbl) in cases.iter().zip(case_labels) {
                e.bind_label(lbl);
                emit_block_arg_copies(e, func, plan, folds, case.target, &case.args);
                e.jmp_label(bb_label(case.target));
            }
        }

        Term::Return { vals } => {
            const RET_GPRS: [Reg; 3] = [RAX, RDX, RCX];
            let mut next_gpr = 0usize;
            let mut next_fp: Xmm = 0;
            for val in vals {
                let ty = plan.val_types[val];
                if matches!(ty, Ty::V128(_)) {
                    let ValLoc::Stack(off) = plan.val_locs[val] else {
                        unreachable!("v128 values always have 16-byte aligned stack homes");
                    };
                    e.movdqu_load(next_fp, RSP, off as i32);
                    next_fp += 1;
                } else if let Some(fp) = fp_width(ty) {
                    let r = val_in_reg(e, plan, folds, *val, SCRATCH1);
                    e.mov_gpr_to_xmm(fp, next_fp, r);
                    next_fp += 1;
                } else if ty == Ty::I128 {
                    i128_lower::load_i128_pair(
                        e,
                        plan,
                        *val,
                        RET_GPRS[next_gpr],
                        RET_GPRS[next_gpr + 1],
                    );
                    next_gpr += 2;
                } else {
                    load_val(e, plan, folds, *val, RET_GPRS[next_gpr]);
                    next_gpr += 1;
                }
            }
            e.add_rsp_imm(stack_alloc);
            for &r in plan.used_callee_saved.iter().rev() {
                e.pop(r);
            }
            e.pop(RBP);
            e.ret();
        }

        Term::Trap { kind, site } => {
            emit_trap_call(e, *kind, *site);
        }

        Term::Unreachable => {
            e.ud2();
        }
    }

    Ok(())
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
                .copied()
                .map(ValLoc::Reg)
                .unwrap_or_else(|| plan.val_locs[src]);
            scalar_moves.push((encode_loc(src_loc), encode_loc(plan.val_locs[dst])));
        }
    }
    for step in resolve_parallel_copies(&scalar_moves) {
        match step {
            CopyStep::Move { src, dst } => match (decode_loc(src), decode_loc(dst)) {
                (ValLoc::Reg(rs), ValLoc::Reg(rd)) => {
                    if rs != rd {
                        e.mov_reg(Width::W64, rd, rs);
                    }
                }
                (ValLoc::Reg(rs), ValLoc::Stack(off)) => {
                    e.store_mem(MemSize::B8, RSP, off as i32, rs);
                }
                (ValLoc::Stack(off), ValLoc::Reg(rd)) => {
                    e.load_mem(MemSize::B8, rd, RSP, off as i32);
                }
                (ValLoc::Stack(s_off), ValLoc::Stack(d_off)) => {
                    e.load_mem(MemSize::B8, SCRATCH1, RSP, s_off as i32);
                    e.store_mem(MemSize::B8, RSP, d_off as i32, SCRATCH1);
                }
            },
            CopyStep::SaveToScratch { src } => match decode_loc(src) {
                ValLoc::Reg(rs) => e.mov_reg(Width::W64, SCRATCH2, rs),
                ValLoc::Stack(off) => e.load_mem(MemSize::B8, SCRATCH2, RSP, off as i32),
            },
            CopyStep::RestoreFromScratch { dst } => match decode_loc(dst) {
                ValLoc::Reg(rd) => e.mov_reg(Width::W64, rd, SCRATCH2),
                ValLoc::Stack(off) => e.store_mem(MemSize::B8, RSP, off as i32, SCRATCH2),
            },
        }
    }
    for step in resolve_parallel_copies(&vec_moves) {
        match step {
            CopyStep::Move { src, dst } => {
                e.movdqu_load(VEC_SCRATCH0, RSP, src as i32);
                e.movdqu_store(RSP, dst as i32, VEC_SCRATCH0);
            }
            CopyStep::SaveToScratch { src } => {
                e.movdqu_load(VEC_SCRATCH1, RSP, src as i32);
            }
            CopyStep::RestoreFromScratch { dst } => {
                e.movdqu_store(RSP, dst as i32, VEC_SCRATCH1);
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
            e.load_mem(MemSize::B8, scratch, RSP, off as i32);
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
        e.store_mem(MemSize::B8, RSP, off as i32, reg);
    }
}

pub(crate) fn load_val(
    e: &mut Emitter,
    plan: &AllocPlan,
    folds: &LocalFoldInfo,
    val: ValId,
    dst: Reg,
) {
    if let Some(&sreg) = folds.slot_load_alias.get(&val) {
        if sreg != dst {
            e.mov_reg(Width::W64, dst, sreg);
        }
        return;
    }
    match plan.val_locs[&val] {
        ValLoc::Reg(rs) => {
            if rs != dst {
                e.mov_reg(Width::W64, dst, rs);
            }
        }
        ValLoc::Stack(off) => e.load_mem(MemSize::B8, dst, RSP, off as i32),
    }
}

pub(crate) fn store_val(e: &mut Emitter, plan: &AllocPlan, val: ValId, src: Reg) {
    match plan.val_locs[&val] {
        ValLoc::Reg(rd) => {
            if rd != src {
                e.mov_reg(Width::W64, rd, src);
            }
        }
        ValLoc::Stack(off) => e.store_mem(MemSize::B8, RSP, off as i32, src),
    }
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

const fn is_fp_or_vec_ty(ty: Ty) -> bool {
    matches!(ty, Ty::F32 | Ty::F64 | Ty::V128(_))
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
        Ty::I64 | Ty::Ptr => Ok(Width::W64),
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
        Ty::I8 => e.movsx_b(r, r),
        Ty::I16 => e.movsx_w(r, r),
        _ => {}
    }
}

pub(crate) fn sign_extend_to_64(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.movsx_b(r, r),
        Ty::I16 => e.movsx_w(r, r),
        Ty::I32 => e.movsxd(r, r),
        _ => {}
    }
}

fn zero_extend_narrow(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.movzx_b(r, r),
        Ty::I16 => e.movzx_w(r, r),
        _ => {}
    }
}

pub(crate) fn zero_extend_to_64(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.movzx_b(r, r),
        Ty::I16 => e.movzx_w(r, r),
        Ty::I32 => e.mov_reg(Width::W32, r, r),
        _ => {}
    }
}

fn mask_narrow(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.movzx_b(r, r),
        Ty::I16 => e.movzx_w(r, r),
        _ => {}
    }
}

fn mask_narrow_shift_count(e: &mut Emitter, ty: Ty, r: Reg) {
    match ty {
        Ty::I8 => e.and_imm8(Width::W32, r, 7),
        Ty::I16 => e.and_imm8(Width::W32, r, 15),
        _ => {}
    }
}

pub(crate) fn emit_trap_call(e: &mut Emitter, kind: TrapKind, site: u32) {
    e.mov_imm64(RDI, 0);
    e.mov_imm64(RSI, u64::from(trap_kind_code(kind)));
    e.mov_imm64(RDX, u64::from(site));
    e.xor_reg(Width::W32, RAX, RAX);
    e.call_symbol(TRAP_KIND_SITE_SYM);
    e.ud2();
}

fn bb_label(id: BlockId) -> String {
    format!(".Lbb_{}", id.0)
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
