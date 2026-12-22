//! Differential oracle, native linked execution (Darwin arm64), and ELF64 structural
//! verification (x86-64) for `Op::FuncAddr`, writable `.data`/`.bss`, pointer relocations
//! inside data objects, and complete `i128` register-pair support under both
//! `OptLevel::None` and `OptLevel::Basic`.

use isa_aarch64::OptLevel;
use isa_elf::{
    DefinedSymbol as ElfSym, ElfInput, SectionKind as ElfSec, TextReloc as ElfReloc,
    X86_64RelocKind, emit_x86_64_object,
};
use isa_macho::{
    Arm64RelocKind, DataReloc as MachODataReloc, DefinedSymbol as MachOSym, MachOInput,
    SectionKind as MachOSec, emit_arm64_object,
};
use radix_lir::semantics::Scalar;
use radix_lir::{
    BitOp, Block, BlockHint, BlockId, CallConv, CmpOp, Constant, ConvertOp, DataId, DataObject,
    Entry, EntryKind, FuncId, Function, Inst, IntBinOp, IntOvfOp, IntSatOp, MemFlags, Op, Program,
    RoundingMode, Sig, SlotId, SlotKind, StackSlot, Term, Ty, ValId, sexp, validate,
};
use radix_lir_oracle::{NoopHost, Outcome, run};
use std::fs;
use std::process::Command;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn link_and_run_c(obj_bytes: &[u8], harness_c: &str) -> (i32, String, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("prog.o");
    let c_path = dir.path().join("harness.c");
    let exe_path = dir.path().join("prog");
    fs::write(&obj_path, obj_bytes).expect("write obj");
    fs::write(&c_path, harness_c).expect("write harness");
    let link = Command::new("cc")
        .arg("-arch")
        .arg("arm64")
        .arg(&obj_path)
        .arg(&c_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("spawn cc");
    assert!(
        link.status.success(),
        "cc link failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let out = Command::new(&exe_path).output().expect("run linked binary");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const TRAP_STUB_C: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
void __faber_rt_v1_trap_kind_site(void *arena, int32_t kind, uint32_t site) {
    (void)arena;
    fprintf(stderr, "TRAP:%d:%u\n", kind, site);
    exit(kind == 1 ? 65 : 70);
}
"#;

/// Helper to parse ELF64 section headers `(name, sh_type, sh_flags, sh_size, sh_offset)`.
fn parse_elf64_sections(bytes: &[u8]) -> Vec<(String, u32, u64, u64, u64)> {
    assert_eq!(&bytes[0..4], b"\x7fELF");
    assert_eq!(bytes[4], 2); // ELFCLASS64
    let e_shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(bytes[58..60].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes(bytes[60..62].try_into().unwrap()) as usize;
    let e_shstrndx = u16::from_le_bytes(bytes[62..64].try_into().unwrap()) as usize;
    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off =
        u64::from_le_bytes(bytes[shstr_hdr + 24..shstr_hdr + 32].try_into().unwrap()) as usize;
    let shstr_size =
        u64::from_le_bytes(bytes[shstr_hdr + 32..shstr_hdr + 40].try_into().unwrap()) as usize;
    let shstr = &bytes[shstr_off..shstr_off + shstr_size];

    let mut out = Vec::new();
    for i in 0..e_shnum {
        let h = e_shoff + i * e_shentsize;
        let sh_name = u32::from_le_bytes(bytes[h..h + 4].try_into().unwrap()) as usize;
        let sh_type = u32::from_le_bytes(bytes[h + 4..h + 8].try_into().unwrap());
        let sh_flags = u64::from_le_bytes(bytes[h + 8..h + 16].try_into().unwrap());
        let sh_offset = u64::from_le_bytes(bytes[h + 24..h + 32].try_into().unwrap());
        let sh_size = u64::from_le_bytes(bytes[h + 32..h + 40].try_into().unwrap());
        let end = shstr[sh_name..].iter().position(|&b| b == 0).unwrap_or(0);
        let name = std::str::from_utf8(&shstr[sh_name..sh_name + end])
            .unwrap()
            .to_owned();
        out.push((name, sh_type, sh_flags, sh_size, sh_offset));
    }
    out
}

fn func_addr_globals_program() -> Program {
    Program {
        name: "func_addr_globals".to_owned(),
        data: vec![
            DataObject {
                id: DataId(0),
                name: "ro_bias".to_owned(),
                align: 8,
                readonly: true,
                section: None,
                bytes: 10i64.to_le_bytes().to_vec(),
            },
            DataObject {
                id: DataId(1),
                name: "rw_counter".to_owned(),
                align: 8,
                readonly: false,
                section: None,
                bytes: 7i64.to_le_bytes().to_vec(),
            },
            DataObject {
                id: DataId(2),
                name: "bss_accum".to_owned(),
                align: 16,
                readonly: false,
                section: None,
                bytes: vec![0u8; 16],
            },
            DataObject {
                id: DataId(3),
                name: "fn_slot".to_owned(),
                align: 8,
                readonly: false,
                section: None,
                bytes: vec![0u8; 8],
            },
        ],
        imports: vec![],
        entries: vec![Entry {
            name: "run_func_addr_globals".to_owned(),
            func: FuncId(2),
            kind: EntryKind::Export,
        }],
        functions: vec![
            Function {
                id: FuncId(0),
                name: "add_bias".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(1), Ty::Ptr)],
                            op: Op::DataAddr(DataId(0)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::I64)],
                            op: Op::Load {
                                addr: ValId(1),
                                offset: 0,
                                ty: Ty::I64,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(3), Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(0),
                                rhs: ValId(2),
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(3)],
                    },
                }],
            },
            Function {
                id: FuncId(1),
                name: "double_val".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(0),
                            rhs: ValId(0),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                }],
            },
            Function {
                id: FuncId(2),
                name: "run_func_addr_globals".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64)],
                    insts: vec![
                        // Mutate initialized writable .data global rw_counter += arg
                        Inst {
                            results: vec![(ValId(1), Ty::Ptr)],
                            op: Op::DataAddr(DataId(1)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::I64)],
                            op: Op::Load {
                                addr: ValId(1),
                                offset: 0,
                                ty: Ty::I64,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(3), Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(2),
                                rhs: ValId(0),
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(1),
                                offset: 0,
                                val: ValId(3),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(4), Ty::I64)],
                            op: Op::Load {
                                addr: ValId(1),
                                offset: 0,
                                ty: Ty::I64,
                                flags: MemFlags::natural(),
                            },
                        },
                        // Store FuncAddr(fn0) into writable .bss slot, reload, and call indirectly!
                        Inst {
                            results: vec![(ValId(5), Ty::Ptr)],
                            op: Op::FuncAddr(FuncId(0)),
                        },
                        Inst {
                            results: vec![(ValId(6), Ty::Ptr)],
                            op: Op::FuncAddr(FuncId(1)),
                        },
                        Inst {
                            results: vec![(ValId(7), Ty::Ptr)],
                            op: Op::DataAddr(DataId(3)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(7),
                                offset: 0,
                                val: ValId(5),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(8), Ty::Ptr)],
                            op: Op::Load {
                                addr: ValId(7),
                                offset: 0,
                                ty: Ty::Ptr,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(9), Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::Ne,
                                lhs: ValId(8),
                                rhs: ValId(6),
                            },
                        },
                        Inst {
                            results: vec![(ValId(10), Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::Eq,
                                lhs: ValId(8),
                                rhs: ValId(5),
                            },
                        },
                        Inst {
                            results: vec![(ValId(11), Ty::I8)],
                            op: Op::Bit {
                                op: BitOp::And,
                                lhs: ValId(9),
                                rhs: ValId(10),
                            },
                        },
                        Inst {
                            results: vec![(ValId(12), Ty::I64)],
                            op: Op::CallIndirect {
                                callee: ValId(8),
                                sig: Sig {
                                    params: vec![Ty::I64],
                                    rets: vec![Ty::I64],
                                    cc: CallConv::FaberFast,
                                },
                                args: vec![ValId(4)],
                            },
                        },
                        Inst {
                            results: vec![(ValId(13), Ty::I64)],
                            op: Op::CallIndirect {
                                callee: ValId(6),
                                sig: Sig {
                                    params: vec![Ty::I64],
                                    rets: vec![Ty::I64],
                                    cc: CallConv::FaberFast,
                                },
                                args: vec![ValId(12)],
                            },
                        },
                        // Accumulate into zero-initialized .bss global
                        Inst {
                            results: vec![(ValId(14), Ty::Ptr)],
                            op: Op::DataAddr(DataId(2)),
                        },
                        Inst {
                            results: vec![(ValId(15), Ty::I64)],
                            op: Op::Load {
                                addr: ValId(14),
                                offset: 0,
                                ty: Ty::I64,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(16), Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(15),
                                rhs: ValId(13),
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(14),
                                offset: 0,
                                val: ValId(16),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(17), Ty::I64)],
                            op: Op::Load {
                                addr: ValId(14),
                                offset: 0,
                                ty: Ty::I64,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(18), Ty::I64)],
                            op: Op::Convert {
                                op: ConvertOp::ZExt,
                                src: ValId(11),
                                dst: Ty::I64,
                            },
                        },
                        Inst {
                            results: vec![(ValId(19), Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(17),
                                rhs: ValId(18),
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(19)],
                    },
                }],
            },
        ],
    }
}

#[test]
fn func_addr_and_writable_data_bss_macho_and_elf64() {
    let prog = func_addr_globals_program();
    let valid = validate(&prog).expect("validate func_addr_globals");
    let mut host = NoopHost;

    // First call: rw=7+5=12, bias=22, dbl=44, bss=44, +1 = 45
    assert_eq!(
        run(&valid, FuncId(2), &[Scalar::I64(5)], &mut host).expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(45)])
    );

    // Verify sexp round-trip
    let encoded = sexp::to_string_pretty(&prog);
    assert_eq!(sexp::decode(&encoded).expect("decode"), prog);

    for opt in [OptLevel::None, OptLevel::Basic] {
        // 1. x86-64 ELF64 lowering, section flags, and relocations
        let x86_opt = match opt {
            OptLevel::None => isa_x86_64::OptLevel::None,
            OptLevel::Basic => isa_x86_64::OptLevel::Basic,
        };
        let elf_prog = isa_x86_64::compile_program_with_opt(&valid, x86_opt)
            .expect("x86_64 compile func_addr_globals");
        assert_eq!(elf_prog.elf.rodata.len(), 8);
        assert_eq!(elf_prog.elf.data.len(), 8);
        assert!(elf_prog.elf.bss_size >= 24);
        assert!(
            elf_prog
                .elf
                .text_relocs
                .iter()
                .any(|r| r.symbol == "add_bias" && r.kind == X86_64RelocKind::Pc32),
            "expected RIP-relative PC32 reloc for FuncAddr(add_bias): {:?}",
            elf_prog.elf.text_relocs
        );
        let elf_bytes = emit_x86_64_object(&elf_prog.elf);
        let secs = parse_elf64_sections(&elf_bytes);
        let ro = secs
            .iter()
            .find(|s| s.0 == ".rodata")
            .expect(".rodata present");
        assert_eq!(ro.2, 0x2); // SHF_ALLOC only (no SHF_WRITE)
        let rw = secs.iter().find(|s| s.0 == ".data").expect(".data present");
        assert_eq!(rw.1, 1); // SHT_PROGBITS
        assert_eq!(rw.2, 0x3); // SHF_ALLOC | SHF_WRITE
        let bss = secs.iter().find(|s| s.0 == ".bss").expect(".bss present");
        assert_eq!(bss.1, 8); // SHT_NOBITS
        assert_eq!(bss.2, 0x3); // SHF_ALLOC | SHF_WRITE
        assert!(bss.3 >= 24);

        // 2. Darwin arm64 Mach-O lowering, link, and native execution (verifies runtime mutation across calls!)
        let arm_prog = isa_aarch64::compile_program_with_opt(&valid, opt)
            .expect("aarch64 compile func_addr_globals");
        assert_eq!(arm_prog.macho.const_data.len(), 8);
        assert_eq!(arm_prog.macho.data.len(), 8);
        assert!(arm_prog.macho.bss_size >= 24);
        assert!(
            arm_prog
                .macho
                .text_relocs
                .iter()
                .any(|r| r.symbol == "_add_bias" && r.kind == Arm64RelocKind::Page21),
            "expected Page21 reloc for FuncAddr(_add_bias): {:?}",
            arm_prog.macho.text_relocs
        );
        let macho_bytes = emit_arm64_object(&arm_prog.macho);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // Verify persistent mutation across 2 calls without segfaulting!
            // Call 1 (arg=5): rw=12 -> (12+10)*2=44 -> bss=44 -> return 45
            // Call 2 (arg=3): rw=15 -> (15+10)*2=50 -> bss=94 -> return 95
            let harness = format!(
                r#"{TRAP_STUB_C}
extern int64_t run_func_addr_globals(int64_t);
int main(void) {{
    int64_t r1 = run_func_addr_globals(5);
    int64_t r2 = run_func_addr_globals(3);
    printf("%lld %lld\n", (long long)r1, (long long)r2);
    return (r1 == 45 && r2 == 95) ? 0 : 1;
}}"#
            );
            let (code, stdout, stderr) = link_and_run_c(&macho_bytes, &harness);
            assert_eq!(code, 0, "opt={opt:?} stdout={stdout} stderr={stderr}");
            assert_eq!(stdout.trim(), "45 95");
        }
    }
}

#[test]
fn data_object_pointer_relocations_macho_and_elf64() {
    // Verify both object writers emit valid 64-bit pointer relocations in .data / __DATA,__data.
    let elf_bytes = emit_x86_64_object(&ElfInput {
        text: vec![0xC3], // ret
        rodata: vec![],
        rodata_align: 8,
        data: vec![0u8; 8],
        data_align: 8,
        bss_size: 0,
        bss_align: 8,
        symbols: vec![
            ElfSym {
                name: "target_fn".to_owned(),
                section: ElfSec::Text,
                offset: 0,
                size: 1,
                global: true,
            },
            ElfSym {
                name: "fn_table".to_owned(),
                section: ElfSec::Data,
                offset: 0,
                size: 8,
                global: true,
            },
        ],
        text_relocs: vec![],
        data_relocs: vec![ElfReloc {
            offset: 0,
            symbol: "target_fn".to_owned(),
            kind: X86_64RelocKind::Abs64,
            addend: 0,
        }],
    });
    let secs = parse_elf64_sections(&elf_bytes);
    assert!(secs.iter().any(|s| s.0 == ".rela.data" && s.1 == 4));

    let macho_bytes = emit_arm64_object(&MachOInput {
        text: vec![0xc0, 0x03, 0x5f, 0xd6], // ret
        const_data: vec![],
        data: vec![0u8; 8],
        data_align: 8,
        bss_size: 0,
        bss_align: 8,
        symbols: vec![
            MachOSym {
                name: "_target_fn".to_owned(),
                section: MachOSec::Text,
                offset: 0,
                global: true,
            },
            MachOSym {
                name: "_fn_table".to_owned(),
                section: MachOSec::Data,
                offset: 0,
                global: true,
            },
        ],
        text_relocs: vec![],
        data_relocs: vec![MachODataReloc {
            offset: 0,
            symbol: "_target_fn".to_owned(),
        }],
    });
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let harness = r#"
#include <stdint.h>
#include <stdio.h>
extern void target_fn(void);
extern void (*fn_table)(void);
int main(void) {
    fn_table();
    return fn_table == target_fn ? 0 : 1;
}"#;
        let (code, stdout, stderr) = link_and_run_c(&macho_bytes, harness);
        assert_eq!(code, 0, "stdout={stdout} stderr={stderr}");
    }
}

fn build_i128_bin_program(op: IntBinOp) -> Program {
    Program {
        name: "i128_bin".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "f".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![Ty::I128, Ty::I128],
                rets: vec![Ty::I128],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![StackSlot {
                id: SlotId(0),
                size: 16,
                align: 16,
                kind: SlotKind::Local,
            }],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I128), (ValId(1), Ty::I128)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(2), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(2),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I128)],
                        op: Op::Load {
                            addr: ValId(2),
                            offset: 0,
                            ty: Ty::I128,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(4), Ty::I128)],
                        op: Op::IntBin {
                            op,
                            lhs: ValId(3),
                            rhs: ValId(1),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(4)],
                },
            }],
        }],
    }
}

fn build_i128_ovf_program(op: IntOvfOp) -> Program {
    Program {
        name: "i128_ovf".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "f".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![Ty::I128, Ty::I128],
                rets: vec![Ty::I128, Ty::I8],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I128), (ValId(1), Ty::I128)],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I128), (ValId(3), Ty::I8)],
                    op: Op::IntBinOvf {
                        op,
                        lhs: ValId(0),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(2), ValId(3)],
                },
            }],
        }],
    }
}

fn build_i128_sat_program(op: IntSatOp) -> Program {
    Program {
        name: "i128_sat".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "f".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![Ty::I128, Ty::I128],
                rets: vec![Ty::I128],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I128), (ValId(1), Ty::I128)],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I128)],
                    op: Op::IntBinSat {
                        op,
                        lhs: ValId(0),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
    }
}

fn build_i128_bit_program(op: BitOp) -> Program {
    Program {
        name: "i128_bit".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "f".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![Ty::I128, Ty::I128],
                rets: vec![Ty::I128],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I128), (ValId(1), Ty::I128)],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I128)],
                    op: Op::Bit {
                        op,
                        lhs: ValId(0),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
    }
}

fn build_i128_cmp_program(op: CmpOp) -> Program {
    Program {
        name: "i128_cmp".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "f".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![Ty::I128, Ty::I128],
                rets: vec![Ty::I8],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I128), (ValId(1), Ty::I128)],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I8)],
                    op: Op::Cmp {
                        op,
                        lhs: ValId(0),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
    }
}

fn build_i128_all_suite() -> Program {
    let mut fns = Vec::new();
    let mut id = 0u32;
    for op in [
        IntBinOp::Add,
        IntBinOp::Sub,
        IntBinOp::Mul,
        IntBinOp::SDivFloor,
        IntBinOp::SRemFloor,
        IntBinOp::UDiv,
        IntBinOp::URem,
    ] {
        let mut f = build_i128_bin_program(op).functions.pop().unwrap();
        f.id = FuncId(id);
        f.name = format!("bin_{id}");
        fns.push(f);
        id += 1;
    }
    for op in [
        IntOvfOp::SAddOvf,
        IntOvfOp::SSubOvf,
        IntOvfOp::SMulOvf,
        IntOvfOp::UAddOvf,
        IntOvfOp::USubOvf,
        IntOvfOp::UMulOvf,
    ] {
        let mut f = build_i128_ovf_program(op).functions.pop().unwrap();
        f.id = FuncId(id);
        f.name = format!("ovf_{id}");
        fns.push(f);
        id += 1;
    }
    for op in [
        IntSatOp::SAddSat,
        IntSatOp::SSubSat,
        IntSatOp::UAddSat,
        IntSatOp::USubSat,
    ] {
        let mut f = build_i128_sat_program(op).functions.pop().unwrap();
        f.id = FuncId(id);
        f.name = format!("sat_{id}");
        fns.push(f);
        id += 1;
    }
    for op in [
        BitOp::And,
        BitOp::Or,
        BitOp::Xor,
        BitOp::Shl,
        BitOp::LShr,
        BitOp::AShr,
    ] {
        let mut f = build_i128_bit_program(op).functions.pop().unwrap();
        f.id = FuncId(id);
        f.name = format!("bit_{id}");
        fns.push(f);
        id += 1;
    }
    // bitnot
    fns.push(Function {
        id: FuncId(id),
        name: "bitnot_128".to_owned(),
        sig: Sig {
            params: vec![Ty::I128],
            rets: vec![Ty::I128],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I128)],
            insts: vec![Inst {
                results: vec![(ValId(1), Ty::I128)],
                op: Op::BitNot(ValId(0)),
            }],
            term: Term::Return {
                vals: vec![ValId(1)],
            },
        }],
    });
    id += 1;
    for op in [
        CmpOp::Eq,
        CmpOp::Ne,
        CmpOp::SLt,
        CmpOp::SLe,
        CmpOp::SGt,
        CmpOp::SGe,
        CmpOp::ULt,
        CmpOp::ULe,
        CmpOp::UGt,
        CmpOp::UGe,
    ] {
        let mut f = build_i128_cmp_program(op).functions.pop().unwrap();
        f.id = FuncId(id);
        f.name = format!("cmp_{id}");
        fns.push(f);
        id += 1;
    }
    // select
    fns.push(Function {
        id: FuncId(id),
        name: "sel_128".to_owned(),
        sig: Sig {
            params: vec![Ty::I8, Ty::I128, Ty::I128],
            rets: vec![Ty::I128],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![
                (ValId(0), Ty::I8),
                (ValId(1), Ty::I128),
                (ValId(2), Ty::I128),
            ],
            insts: vec![Inst {
                results: vec![(ValId(3), Ty::I128)],
                op: Op::Select {
                    cond: ValId(0),
                    when_true: ValId(1),
                    when_false: ValId(2),
                },
            }],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    });
    id += 1;
    // convs: sext/zext i64->i128, trunc i128->i64, sitofp/uitofp i128->f64/f32, fptosi/fptoui f64->i128
    let convs: Vec<(&str, Ty, Ty, ConvertOp)> = vec![
        ("sext_64_128", Ty::I64, Ty::I128, ConvertOp::SExt),
        ("zext_64_128", Ty::I64, Ty::I128, ConvertOp::ZExt),
        ("trunc_128_64", Ty::I128, Ty::I64, ConvertOp::Trunc),
        ("sitofp_128_f64", Ty::I128, Ty::F64, ConvertOp::SIntToFloat),
        ("uitofp_128_f64", Ty::I128, Ty::F64, ConvertOp::UIntToFloat),
        ("sitofp_128_f32", Ty::I128, Ty::F32, ConvertOp::SIntToFloat),
        ("uitofp_128_f32", Ty::I128, Ty::F32, ConvertOp::UIntToFloat),
        (
            "fptosi_he_128",
            Ty::F64,
            Ty::I128,
            ConvertOp::FloatToSInt(RoundingMode::HalfEven),
        ),
        (
            "fptosi_fl_128",
            Ty::F64,
            Ty::I128,
            ConvertOp::FloatToSInt(RoundingMode::Floor),
        ),
        (
            "fptosi_ce_128",
            Ty::F64,
            Ty::I128,
            ConvertOp::FloatToSInt(RoundingMode::Ceil),
        ),
        (
            "fptosi_tr_128",
            Ty::F64,
            Ty::I128,
            ConvertOp::FloatToSInt(RoundingMode::Trunc),
        ),
        (
            "fptoui_he_128",
            Ty::F64,
            Ty::I128,
            ConvertOp::FloatToUInt(RoundingMode::HalfEven),
        ),
    ];
    for (name, st, dt, cop) in convs {
        fns.push(Function {
            id: FuncId(id),
            name: name.to_owned(),
            sig: Sig {
                params: vec![st],
                rets: vec![dt],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), st)],
                insts: vec![Inst {
                    results: vec![(ValId(1), dt)],
                    op: Op::Convert {
                        op: cop,
                        src: ValId(0),
                        dst: dt,
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(1)],
                },
            }],
        });
        id += 1;
    }

    // Also test spilled i128 parameter + loop phi (cyclic block arg)!
    fns.push(Function {
        id: FuncId(id),
        name: "spilled_i128_arg".to_owned(),
        sig: Sig {
            params: vec![
                Ty::I64,
                Ty::I64,
                Ty::I64,
                Ty::I64,
                Ty::I64,
                Ty::I64,
                Ty::I64,
                Ty::I128,
                Ty::I128,
            ],
            rets: vec![Ty::I128],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![
                (ValId(0), Ty::I64),
                (ValId(1), Ty::I64),
                (ValId(2), Ty::I64),
                (ValId(3), Ty::I64),
                (ValId(4), Ty::I64),
                (ValId(5), Ty::I64),
                (ValId(6), Ty::I64),
                (ValId(7), Ty::I128),
                (ValId(8), Ty::I128),
            ],
            insts: vec![Inst {
                results: vec![(ValId(9), Ty::I128)],
                op: Op::IntBin {
                    op: IntBinOp::Add,
                    lhs: ValId(7),
                    rhs: ValId(8),
                },
            }],
            term: Term::Return {
                vals: vec![ValId(9)],
            },
        }],
    });
    id += 1;

    // Loop summing i128 accumulator (tests cyclic block-arg parallel copy on i128)
    fns.push(Function {
        id: FuncId(id),
        name: "i128_loop_sum".to_owned(),
        sig: Sig {
            params: vec![Ty::I128, Ty::I64],
            rets: vec![Ty::I128],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I128), (ValId(1), Ty::I64)],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I128)],
                    op: Op::Const(Constant::I128(0)),
                }],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(2), ValId(1)],
                },
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![(ValId(3), Ty::I128), (ValId(4), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(5), Ty::I64)],
                        op: Op::Const(Constant::I64(0)),
                    },
                    Inst {
                        results: vec![(ValId(6), Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::SGt,
                            lhs: ValId(4),
                            rhs: ValId(5),
                        },
                    },
                ],
                term: Term::Branch {
                    cond: ValId(6),
                    then_bb: BlockId(2),
                    then_args: vec![],
                    else_bb: BlockId(3),
                    else_args: vec![],
                },
            },
            Block {
                id: BlockId(2),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(7), Ty::I128)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(3),
                            rhs: ValId(0),
                        },
                    },
                    Inst {
                        results: vec![(ValId(8), Ty::I64)],
                        op: Op::Const(Constant::I64(1)),
                    },
                    Inst {
                        results: vec![(ValId(9), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Sub,
                            lhs: ValId(4),
                            rhs: ValId(8),
                        },
                    },
                ],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(7), ValId(9)],
                },
            },
            Block {
                id: BlockId(3),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![],
                term: Term::Return {
                    vals: vec![ValId(3)],
                },
            },
        ],
    });

    Program {
        name: "i128_all_suite".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: fns,
    }
}

#[test]
fn differential_i128_all_ops_none_and_basic() {
    let prog = build_i128_all_suite();
    let valid = validate(&prog).expect("validate i128 suite");

    // 1. Verify full x86-64 ELF64 compilation under BOTH OptLevel::None and OptLevel::Basic
    for xopt in [isa_x86_64::OptLevel::None, isa_x86_64::OptLevel::Basic] {
        let compiled = isa_x86_64::compile_program_with_opt(&valid, xopt)
            .expect("x86_64 compile full i128 suite");
        let elf_bytes = emit_x86_64_object(&compiled.elf);
        let secs = parse_elf64_sections(&elf_bytes);
        assert!(secs.iter().any(|s| s.0 == ".text" && s.3 > 0));
    }

    // 2. Verify Darwin arm64 native execution differentially against radix-lir-oracle!
    let mut host = NoopHost;
    let pairs: &[(i128, i128)] = &[
        (0, 1),
        (1, 1),
        (-7, 2),
        (7, -2),
        (-7, -2),
        (i128::MAX, 1),
        (i128::MIN, 1),
        (i128::MIN, -1),
        (i128::MIN, i128::MIN),
        (i128::MAX, i128::MAX),
        (-1, -1),
        (0x1_0000_0000_0000_0000i128, 0x1_0000_0000_0000_0000i128),
        (
            0x0123_4567_89ab_cdef_1122_3344_5566_7788i128,
            -0x0000_0001_0000_0002_0000_0003_0000_0004i128,
        ),
        (
            0x0000_0000_0000_0001_0000_0000_0000_0001i128,
            0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffffi128,
        ),
        (
            0x0000_0000_0000_0000_ffff_ffff_ffff_ffffi128,
            0x0000_0000_0000_0000_ffff_ffff_ffff_ffffi128,
        ),
        (i128::MAX, (1i128 << 127) as i128),
    ];
    let shift_rhs: &[i128] = &[0, 1, 7, 63, 64, 65, 127, 128, 129, -1];
    let float_vals: &[f64] = &[
        0.0, -0.0, 1.5, -1.5, 2.5, -2.5, 1e20, -1e20, 1e35, -1e35, 1.7e38, -1.7e38,
    ];

    for opt in [OptLevel::None, OptLevel::Basic] {
        let compiled = isa_aarch64::compile_program_with_opt(&valid, opt)
            .expect("aarch64 compile full i128 suite");
        let macho_bytes = emit_arm64_object(&compiled.macho);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut c_decls = String::new();
            let mut c_body = String::new();
            let mut idx = 0usize;

            for func in &prog.functions {
                let fid = func.id;
                let cname = &func.name;
                match cname.as_str() {
                    n if n.starts_with("bin_") => {
                        c_decls
                            .push_str(&format!("extern __int128 {cname}(__int128, __int128);\n"));
                        for &(a, b) in pairs {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I128(a), Scalar::I128(b)], &mut host)
                                    .unwrap()
                            else {
                                continue; // Skip trapping cases (tested separately)
                            };
                            let Scalar::I128(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 g = {cname}(a, b);\n\
                                     if (g != e) {{ fprintf(stderr, \"FAIL {cname} case {idx}\\n\"); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64,
                                b as u64, ((b as u128) >> 64) as u64,
                                exp as u64, ((exp as u128) >> 64) as u64,
                            ));
                            idx += 1;
                        }
                    }
                    n if n.starts_with("ovf_") => {
                        // Darwin arm64 returns (i128 in x0:x1, i8 in x2); verify via tiny wrapper struct?
                        // AAPCS64 struct { __int128 v; int8_t o; } is returned indirectly, NOT in x0:x1:x2!
                        // So test 2-value return via an internal LIR wrapper function below instead.
                        let _ = c_decls.len();
                    }
                    n if n.starts_with("sat_") => {
                        c_decls
                            .push_str(&format!("extern __int128 {cname}(__int128, __int128);\n"));
                        for &(a, b) in pairs {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I128(a), Scalar::I128(b)], &mut host)
                                    .unwrap()
                            else {
                                panic!()
                            };
                            let Scalar::I128(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 g = {cname}(a, b);\n\
                                     if (g != e) {{ fprintf(stderr, \"FAIL {cname} case {idx}\\n\"); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64,
                                b as u64, ((b as u128) >> 64) as u64,
                                exp as u64, ((exp as u128) >> 64) as u64,
                            ));
                            idx += 1;
                        }
                    }
                    n if n.starts_with("bit_") => {
                        c_decls
                            .push_str(&format!("extern __int128 {cname}(__int128, __int128);\n"));
                        let a = 0xfedc_ba98_7654_3210_0123_4567_89ab_cdefu128 as i128;
                        for &s in shift_rhs {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I128(a), Scalar::I128(s)], &mut host)
                                    .unwrap()
                            else {
                                panic!()
                            };
                            let Scalar::I128(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 g = {cname}(a, b);\n\
                                     if (g != e) {{ fprintf(stderr, \"FAIL {cname} s={s}\\n\"); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64,
                                s as u64, ((s as u128) >> 64) as u64,
                                exp as u64, ((exp as u128) >> 64) as u64,
                            ));
                        }
                    }
                    "bitnot_128" => {
                        c_decls.push_str("extern __int128 bitnot_128(__int128);\n");
                        for &(a, _) in pairs {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I128(a)], &mut host).unwrap()
                            else {
                                panic!()
                            };
                            let Scalar::I128(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     if (bitnot_128(a) != e) {{ fprintf(stderr, \"FAIL bitnot_128\\n\"); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64,
                                exp as u64, ((exp as u128) >> 64) as u64,
                            ));
                        }
                    }
                    n if n.starts_with("cmp_") => {
                        c_decls.push_str(&format!("extern uint8_t {cname}(__int128, __int128);\n"));
                        for &(a, b) in pairs {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I128(a), Scalar::I128(b)], &mut host)
                                    .unwrap()
                            else {
                                panic!()
                            };
                            let Scalar::I8(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     if (({cname}(a, b) & 1) != {}) {{ fprintf(stderr, \"FAIL {cname}\\n\"); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64,
                                b as u64, ((b as u128) >> 64) as u64,
                                exp,
                            ));
                        }
                    }
                    "sel_128" => {
                        c_decls.push_str("extern __int128 sel_128(uint8_t, __int128, __int128);\n");
                        let a = 0x1111_2222_3333_4444_5555_6666_7777_8888i128;
                        let b = -0x1111_2222_3333_4444_5555_6666_7777_8888i128;
                        c_body.push_str(&format!(
                            "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                 __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                 if (sel_128(1, a, b) != a || sel_128(0, a, b) != b) {{ fprintf(stderr, \"FAIL sel_128\\n\"); return 1; }} }}\n",
                            a as u64, ((a as u128) >> 64) as u64,
                            b as u64, ((b as u128) >> 64) as u64,
                        ));
                    }
                    "sext_64_128" | "zext_64_128" => {
                        c_decls.push_str(&format!("extern __int128 {cname}(int64_t);\n"));
                        for v in [0i64, 1, -1, i64::MIN, i64::MAX] {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I64(v)], &mut host).unwrap()
                            else {
                                panic!()
                            };
                            let Scalar::I128(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     if ({cname}((int64_t)0x{:016x}ULL) != e) {{ fprintf(stderr, \"FAIL {cname}\\n\"); return 1; }} }}\n",
                                exp as u64, ((exp as u128) >> 64) as u64, v as u64,
                            ));
                        }
                    }
                    "trunc_128_64" => {
                        c_decls.push_str("extern int64_t trunc_128_64(__int128);\n");
                        for &(a, _) in pairs {
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     if ((uint64_t)trunc_128_64(a) != 0x{:016x}ULL) {{ fprintf(stderr, \"FAIL trunc_128_64\\n\"); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64, a as u64,
                            ));
                        }
                    }
                    "sitofp_128_f64" | "uitofp_128_f64" => {
                        c_decls.push_str(&format!("extern double {cname}(__int128);\n"));
                        for &(a, _) in pairs {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I128(a)], &mut host).unwrap()
                            else {
                                panic!()
                            };
                            let Scalar::F64(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     double g = {cname}(a);\n\
                                     uint64_t gb; memcpy(&gb, &g, 8);\n\
                                     if (gb != 0x{:016x}ULL) {{ fprintf(stderr, \"FAIL {cname} a=%llx:%llx got=%016llx exp=%016llx\\n\", (unsigned long long)(a>>64), (unsigned long long)a, (unsigned long long)gb, (unsigned long long)0x{:016x}ULL); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64, exp.to_bits(), exp.to_bits(),
                            ));
                        }
                    }
                    "sitofp_128_f32" | "uitofp_128_f32" => {
                        c_decls.push_str(&format!("extern float {cname}(__int128);\n"));
                        for &(a, _) in pairs {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::I128(a)], &mut host).unwrap()
                            else {
                                panic!()
                            };
                            let Scalar::F32(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     float g = {cname}(a);\n\
                                     uint32_t gb; memcpy(&gb, &g, 4);\n\
                                     if (gb != 0x{:08x}U) {{ fprintf(stderr, \"FAIL {cname} got=%08x exp=%08x\\n\", gb, 0x{:08x}U); return 1; }} }}\n",
                                a as u64, ((a as u128) >> 64) as u64, exp.to_bits(), exp.to_bits(),
                            ));
                        }
                    }
                    n if n.starts_with("fptosi_") || n.starts_with("fptoui_") => {
                        c_decls.push_str(&format!("extern __int128 {cname}(double);\n"));
                        for &fv in float_vals {
                            let Outcome::Returned(res) =
                                run(&valid, fid, &[Scalar::F64(fv)], &mut host).unwrap()
                            else {
                                continue; // negative -> unsigned traps
                            };
                            let Scalar::I128(exp) = res[0] else { panic!() };
                            c_body.push_str(&format!(
                                "  {{ double fv; uint64_t fb = 0x{:016x}ULL; memcpy(&fv, &fb, 8);\n\
                                     __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                     __int128 g = {cname}(fv);\n\
                                     if (g != e) {{ fprintf(stderr, \"FAIL {cname} fv={fv}\\n\"); return 1; }} }}\n",
                                fv.to_bits(), exp as u64, ((exp as u128) >> 64) as u64,
                            ));
                        }
                    }
                    "spilled_i128_arg" => {
                        c_decls.push_str("extern __int128 spilled_i128_arg(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,__int128,__int128);\n");
                        let a = 0x0102_0304_0506_0708_1112_1314_1516_1718i128;
                        let b = 0x2030_4050_6070_8090_a0b0_c0d0_e0f0_0102i128;
                        let exp = a.wrapping_add(b);
                        c_body.push_str(&format!(
                            "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                 __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                 __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                 if (spilled_i128_arg(1,2,3,4,5,6,7,a,b) != e) {{ fprintf(stderr, \"FAIL spilled_i128_arg\\n\"); return 1; }} }}\n",
                            a as u64, ((a as u128) >> 64) as u64,
                            b as u64, ((b as u128) >> 64) as u64,
                            exp as u64, ((exp as u128) >> 64) as u64,
                        ));
                    }
                    "i128_loop_sum" => {
                        c_decls.push_str("extern __int128 i128_loop_sum(__int128, int64_t);\n");
                        let step = 0x0000_0000_0000_0001_0000_0000_0000_0003i128;
                        let exp = step * 10;
                        c_body.push_str(&format!(
                            "  {{ __int128 s = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                 __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                                 if (i128_loop_sum(s, 10) != e) {{ fprintf(stderr, \"FAIL i128_loop_sum\\n\"); return 1; }} }}\n",
                            step as u64, ((step as u128) >> 64) as u64,
                            exp as u64, ((exp as u128) >> 64) as u64,
                        ));
                    }
                    _ => {}
                }
            }

            let harness = format!(
                "{TRAP_STUB_C}\n#include <string.h>\n{c_decls}\nint main(void) {{\n{c_body}  return 0;\n}}\n"
            );
            let (code, stdout, stderr) = link_and_run_c(&macho_bytes, &harness);
            assert_eq!(code, 0, "opt={opt:?} stdout={stdout} stderr={stderr}");
        }
    }
}

#[test]
fn differential_i128_ovf_and_traps_via_public_fixtures() {
    fn strip_hdr(s: &str) -> &str {
        s.strip_prefix("+++ sexp lir\n").unwrap_or(s)
    }

    // Self-contained copies of the schema-1 conformance fixtures (`func-addr-globals.lir`, `i128-ops.lir`).
    let fa_src = strip_hdr(
        r#"+++ sexp lir
(lir (schema 1) (name "func_addr_globals")
  (data
    (obj data0 "ro_bias" (align 8) (readonly #true) (bytes 10 0 0 0 0 0 0 0))
    (obj data1 "rw_counter" (align 8) (readonly #false) (bytes 7 0 0 0 0 0 0 0))
    (obj data2 "bss_accum" (align 8) (readonly #false) (bytes 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)))
  (entries
    (entry export "run_func_addr_globals" fn2))
  (functions
    (fn fn0 "add_bias"
      (sig (cc fast) (params i64) (rets i64))
      (block bb0 (params (v0 i64))
        (inst (res (v1 ptr)) (data.addr data0))
        (inst (res (v2 i64)) (load i64 v1 +0 natural))
        (inst (res (v3 i64)) (int add v0 v2))
        (ret v3)))
    (fn fn1 "double_val"
      (sig (cc fast) (params i64) (rets i64))
      (block bb0 (params (v0 i64))
        (inst (res (v1 i64)) (int add v0 v0))
        (ret v1)))
    (fn fn2 "run_func_addr_globals"
      (sig (cc fast) (params i64) (rets i64))
      (block bb0 (params (v0 i64))
        (inst (res (v1 ptr)) (data.addr data1))
        (inst (res (v2 i64)) (load i64 v1 +0 natural))
        (inst (res (v3 i64)) (int add v2 v0))
        (inst (res) (store v1 +0 v3 natural))
        (inst (res (v4 i64)) (load i64 v1 +0 natural))
        (inst (res (v5 ptr)) (func.addr fn0))
        (inst (res (v6 ptr)) (func.addr fn1))
        (inst (res (v7 i64)) (const (i64 +0)))
        (inst (res (v8 i8)) (cmp ne v5 v6))
        (inst (res (v9 i8)) (cmp eq v5 v5))
        (inst (res (v10 i8)) (bit and v8 v9))
        (inst (res (v11 i64)) (call.indirect (sig (cc fast) (params i64) (rets i64)) v5 v4))
        (inst (res (v12 i64)) (call.indirect (sig (cc fast) (params i64) (rets i64)) v6 v11))
        (inst (res (v13 ptr)) (data.addr data2))
        (inst (res (v14 i64)) (load i64 v13 +0 natural))
        (inst (res (v15 i64)) (int add v14 v12))
        (inst (res) (store v13 +0 v15 natural))
        (inst (res (v16 i64)) (load i64 v13 +0 natural))
        (inst (res (v17 i64)) (convert zext v10 i64))
        (inst (res (v18 i64)) (int add v16 v17))
        (inst (res (v19 i64)) (int add v18 v7))
        (ret v19)))))
"#,
    );
    let i128_src = strip_hdr(
        r#"+++ sexp lir
(lir (schema 1) (name "i128_ops")
  (entries
    (entry export "i128_arith" fn0)
    (entry export "i128_ovf_sat" fn1)
    (entry export "i128_bits_cmp_conv" fn2))
  (functions
    (fn fn0 "i128_arith"
      (sig (cc fast) (params i128 i128) (rets i128))
      (slots
        (slot s0 local (size 16) (align 16)))
      (block bb0 (params (v0 i128) (v1 i128))
        (inst (res (v2 ptr)) (stack.addr s0))
        (inst (res (v3 i128)) (int add v0 v1))
        (inst (res) (store v2 +0 v3 natural))
        (inst (res (v4 i128)) (load i128 v2 +0 natural))
        (inst (res (v5 i128)) (int sub v4 v1))
        (inst (res (v6 i128)) (const (i128 +3)))
        (inst (res (v7 i128)) (int mul v5 v6))
        (inst (res (v8 i128)) (int sdiv.floor v7 v6))
        (inst (res (v9 i128)) (int srem.floor v7 v6))
        (inst (res (v10 i128)) (int add v8 v9))
        (inst (res (v11 i128)) (int udiv v10 v6))
        (inst (res (v12 i128)) (int urem v10 v6))
        (inst (res (v13 i128)) (int add v11 v12))
        (ret v13)))
    (fn fn1 "i128_ovf_sat"
      (sig (cc fast) (params i128 i128) (rets i128 i8))
      (block bb0 (params (v0 i128) (v1 i128))
        (inst (res (v2 i128) (v3 i8)) (int.ovf sadd.ovf v0 v1))
        (inst (res (v4 i128) (v5 i8)) (int.ovf ssub.ovf v0 v1))
        (inst (res (v6 i128) (v7 i8)) (int.ovf smul.ovf v0 v1))
        (inst (res (v8 i128) (v9 i8)) (int.ovf uadd.ovf v0 v1))
        (inst (res (v10 i128) (v11 i8)) (int.ovf usub.ovf v0 v1))
        (inst (res (v12 i128) (v13 i8)) (int.ovf umul.ovf v0 v1))
        (inst (res (v14 i128)) (int.sat sadd.sat v0 v1))
        (inst (res (v15 i128)) (int.sat ssub.sat v0 v1))
        (inst (res (v16 i128)) (int.sat uadd.sat v0 v1))
        (inst (res (v17 i128)) (int.sat usub.sat v0 v1))
        (inst (res (v18 i128)) (int add v2 v4))
        (inst (res (v19 i128)) (int add v18 v6))
        (inst (res (v20 i128)) (int add v19 v8))
        (inst (res (v21 i128)) (int add v20 v10))
        (inst (res (v22 i128)) (int add v21 v12))
        (inst (res (v23 i128)) (int add v22 v14))
        (inst (res (v24 i128)) (int add v23 v15))
        (inst (res (v25 i128)) (int add v24 v16))
        (inst (res (v26 i128)) (int add v25 v17))
        (inst (res (v27 i8)) (bit or v3 v5))
        (inst (res (v28 i8)) (bit or v27 v7))
        (inst (res (v29 i8)) (bit or v28 v9))
        (inst (res (v30 i8)) (bit or v29 v11))
        (inst (res (v31 i8)) (bit or v30 v13))
        (ret v26 v31)))
    (fn fn2 "i128_bits_cmp_conv"
      (sig (cc fast) (params i128 i128) (rets i128))
      (block bb0 (params (v0 i128) (v1 i128))
        (inst (res (v2 i128)) (const (i128 +65)))
        (inst (res (v3 i128)) (bit and v0 v1))
        (inst (res (v4 i128)) (bit or v0 v1))
        (inst (res (v5 i128)) (bit xor v0 v1))
        (inst (res (v6 i128)) (bitnot v0))
        (inst (res (v7 i128)) (bit shl v0 v2))
        (inst (res (v8 i128)) (bit lshr v1 v2))
        (inst (res (v9 i128)) (bit ashr v0 v2))
        (inst (res (v10 i8)) (cmp slt v0 v1))
        (inst (res (v11 i128)) (select v10 v7 v8))
        (inst (res (v12 i64)) (convert trunc v11 i64))
        (inst (res (v13 i128)) (convert sext v12 i128))
        (inst (res (v14 i128)) (convert zext v12 i128))
        (inst (res (v15 i128)) (bit xor v3 v4))
        (inst (res (v16 i128)) (bit xor v15 v5))
        (inst (res (v17 i128)) (bit xor v16 v6))
        (inst (res (v18 i128)) (bit xor v17 v9))
        (inst (res (v19 i128)) (bit xor v18 v13))
        (inst (res (v20 i128)) (bit xor v19 v14))
        (ret v20)))))
"#,
    );
    let fa_prog = sexp::decode(fa_src).expect("decode func-addr-globals.lir");
    let i128_prog = sexp::decode(i128_src).expect("decode i128-ops.lir");
    let fa_valid = validate(&fa_prog).expect("validate func-addr-globals.lir");
    let i128_valid = validate(&i128_prog).expect("validate i128-ops.lir");

    // Compile both fixtures for x86-64 ELF64 under None & Basic
    for xopt in [isa_x86_64::OptLevel::None, isa_x86_64::OptLevel::Basic] {
        let e1 = emit_x86_64_object(
            &isa_x86_64::compile_program_with_opt(&fa_valid, xopt)
                .unwrap()
                .elf,
        );
        let e2 = emit_x86_64_object(
            &isa_x86_64::compile_program_with_opt(&i128_valid, xopt)
                .unwrap()
                .elf,
        );
        assert!(parse_elf64_sections(&e1).iter().any(|s| s.0 == ".data"));
        assert!(parse_elf64_sections(&e1).iter().any(|s| s.0 == ".bss"));
        assert!(
            parse_elf64_sections(&e2)
                .iter()
                .any(|s| s.0 == ".text" && s.3 > 0)
        );
    }

    // Run both fixtures on Darwin arm64 and verify exact match with radix-lir-oracle!
    let mut host = NoopHost;
    let a = 0x0123_4567_89ab_cdef_1122_3344_5566_7788i128;
    let b = -0x0000_0001_0000_0002_0000_0003_0000_0004i128;
    let Outcome::Returned(r0) = run(
        &i128_valid,
        FuncId(0),
        &[Scalar::I128(a), Scalar::I128(b)],
        &mut host,
    )
    .unwrap() else {
        panic!()
    };
    let Outcome::Returned(r2) = run(
        &i128_valid,
        FuncId(2),
        &[Scalar::I128(a), Scalar::I128(b)],
        &mut host,
    )
    .unwrap() else {
        panic!()
    };
    let (Scalar::I128(e0), Scalar::I128(e2)) = (r0[0], r2[0]) else {
        panic!()
    };

    for opt in [OptLevel::None, OptLevel::Basic] {
        let fa_m = emit_arm64_object(
            &isa_aarch64::compile_program_with_opt(&fa_valid, opt)
                .unwrap()
                .macho,
        );
        let i128_m = emit_arm64_object(
            &isa_aarch64::compile_program_with_opt(&i128_valid, opt)
                .unwrap()
                .macho,
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let (code, stdout, stderr) = link_and_run_c(
                &fa_m,
                &format!(
                    "{TRAP_STUB_C}\nextern int64_t run_func_addr_globals(int64_t);\nint main(void) {{ return run_func_addr_globals(5) == 45 ? 0 : 1; }}"
                ),
            );
            assert_eq!(
                code, 0,
                "fa fixture opt={opt:?} stdout={stdout} stderr={stderr}"
            );

            let (code, stdout, stderr) = link_and_run_c(
                &i128_m,
                &format!(
                    "{TRAP_STUB_C}\nextern __int128 i128_arith(__int128, __int128);\nextern __int128 i128_bits_cmp_conv(__int128, __int128);\n\
                 int main(void) {{\n\
                   __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                   __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                   __int128 e0 = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                   __int128 e2 = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                   if (i128_arith(a, b) != e0) return 1;\n\
                   if (i128_bits_cmp_conv(a, b) != e2) return 2;\n\
                   return 0;\n}}",
                    a as u64,
                    ((a as u128) >> 64) as u64,
                    b as u64,
                    ((b as u128) >> 64) as u64,
                    e0 as u64,
                    ((e0 as u128) >> 64) as u64,
                    e2 as u64,
                    ((e2 as u128) >> 64) as u64,
                ),
            );
            assert_eq!(
                code, 0,
                "i128 fixture opt={opt:?} stdout={stdout} stderr={stderr}"
            );
        }
    }

    // Wrap every overflow op inside a single-i64-return caller (sum of lo^hi^ovf) to verify exact
    // (wrapped_val, ovf_flag) pairs for BOTH OptLevel::None and OptLevel::Basic!
    let ovf_ops = [
        IntOvfOp::SAddOvf,
        IntOvfOp::SSubOvf,
        IntOvfOp::SMulOvf,
        IntOvfOp::UAddOvf,
        IntOvfOp::USubOvf,
        IntOvfOp::UMulOvf,
    ];
    let ovf_cases: &[(i128, i128)] = &[
        (0, 0),
        (i128::MAX, 1),
        (i128::MIN, -1),
        (i128::MIN, 1),
        (i128::MIN, i128::MIN),
        (i128::MAX, 2),
        (-1, 1),
        (0x1_0000_0000_0000_0000i128, 0x1_0000_0000_0000_0000i128),
        (0xffff_ffff_ffff_ffffi128, 0xffff_ffff_ffff_ffffi128),
        (0x0000_0000_0000_0001_0000_0000_0000_0000i128, -1),
    ];
    let mut ovf_fns = Vec::new();
    for (i, &op) in ovf_ops.iter().enumerate() {
        let fid = FuncId(i as u32);
        ovf_fns.push(Function {
            id: fid,
            name: format!("ovf_wrap_{i}"),
            sig: Sig {
                params: vec![Ty::I128, Ty::I128, Ty::Ptr],
                rets: vec![Ty::I8],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![
                    (ValId(0), Ty::I128),
                    (ValId(1), Ty::I128),
                    (ValId(2), Ty::Ptr),
                ],
                insts: vec![
                    Inst {
                        results: vec![(ValId(3), Ty::I128), (ValId(4), Ty::I8)],
                        op: Op::IntBinOvf {
                            op,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(2),
                            offset: 0,
                            val: ValId(3),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(4)],
                },
            }],
        });
    }
    let ovf_prog = Program {
        name: "ovf_wrap".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: ovf_fns,
    };
    let ovf_valid = validate(&ovf_prog).expect("validate ovf_wrap");
    for opt in [OptLevel::None, OptLevel::Basic] {
        let m = emit_arm64_object(
            &isa_aarch64::compile_program_with_opt(&ovf_valid, opt)
                .unwrap()
                .macho,
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut decls = String::new();
            let mut body = String::new();
            for (i, &op) in ovf_ops.iter().enumerate() {
                decls.push_str(&format!(
                    "extern uint8_t ovf_wrap_{i}(__int128, __int128, __int128 *);\n"
                ));
                for &(x, y) in ovf_cases {
                    let (exp_v, exp_o) =
                        radix_lir::semantics::eval_int_ovf(op, Scalar::I128(x), Scalar::I128(y))
                            .unwrap();
                    let (Scalar::I128(ev), Scalar::I8(eo)) = (exp_v, exp_o) else {
                        panic!()
                    };
                    body.push_str(&format!(
                        "  {{ __int128 a = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                             __int128 b = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                             __int128 e = (__int128)0x{:016x}ULL | ((__int128)0x{:016x}ULL << 64);\n\
                             __int128 out = 0; uint8_t o = ovf_wrap_{i}(a, b, &out);\n\
                             if (out != e || (o & 1) != {eo}) {{ fprintf(stderr, \"FAIL ovf_{op:?} o=%d exp_o={eo}\\n\", o); return 1; }} }}\n",
                        x as u64, ((x as u128) >> 64) as u64,
                        y as u64, ((y as u128) >> 64) as u64,
                        ev as u64, ((ev as u128) >> 64) as u64,
                    ));
                }
            }
            let (code, stdout, stderr) = link_and_run_c(
                &m,
                &format!("{TRAP_STUB_C}\n{decls}\nint main(void) {{\n{body}  return 0;\n}}"),
            );
            assert_eq!(
                code, 0,
                "ovf_wrap opt={opt:?} stdout={stdout} stderr={stderr}"
            );
        }
    }

    // Verify i128 division by zero and i128::MIN / -1 trap cleanly with exit 70!
    let sdiv_prog = build_i128_bin_program(IntBinOp::SDivFloor);
    let sdiv_valid = validate(&sdiv_prog).unwrap();
    let sdiv_m = emit_arm64_object(
        &isa_aarch64::compile_program_with_opt(&sdiv_valid, OptLevel::Basic)
            .unwrap()
            .macho,
    );
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let (c1, _, se1) = link_and_run_c(
            &sdiv_m,
            &format!(
                "{TRAP_STUB_C}\nextern __int128 f(__int128, __int128);\nint main(void) {{ (void)f(5, 0); return 0; }}"
            ),
        );
        assert_eq!(c1, 70, "expected div-by-zero trap: {se1}");
        let (c2, _, se2) = link_and_run_c(
            &sdiv_m,
            &format!(
                "{TRAP_STUB_C}\nextern __int128 f(__int128, __int128);\nint main(void) {{ __int128 min = ((__int128)1) << 127; (void)f(min, -1); return 0; }}"
            ),
        );
        assert_eq!(c2, 70, "expected MIN/-1 overflow trap: {se2}");
    }
}
