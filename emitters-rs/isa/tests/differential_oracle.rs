//! Differential oracle suite proving bit-for-bit agreement between native Apple Silicon AArch64
//! execution (`faber-emit-isa` -> direct Mach-O `.o` -> `cc` link) and `radix-lir-oracle`.

use faber_emit_isa::document::{TargetArch, compile_for_target};
use isa_aarch64::OptLevel;
use isa_core::trap_kind_code;
use radix_lir::semantics::Scalar;
use radix_lir::{
    BitOp, Block, BlockHint, BlockId, CallConv, CmpOp, Constant, ConvertOp, Entry, EntryKind,
    FloatBinOp, FuncId, Function, Inst, IntBinOp, IntOvfOp, IntSatOp, MemFlags, Op, Ordering,
    Program, RoundingMode, Sig, SlotId, SlotKind, StackSlot, SwitchCase, Term, Ty, ValId,
};
use radix_lir_oracle::{NoopHost, Outcome, run as oracle_run};
use std::fs;
use std::process::Command;

/// Compile `program` for the current host target (`.o`) at BOTH `OptLevel::Basic` and `OptLevel::None`,
/// link each with `c_harness`, run both native binaries, assert identical stdout, and return it.
fn compile_link_run(program: &Program, c_harness: &str) -> String {
    let basic_out = compile_link_run_with_opt(program, c_harness, OptLevel::Basic);
    let none_out = compile_link_run_with_opt(program, c_harness, OptLevel::None);
    assert_eq!(
        basic_out, none_out,
        "OptLevel::Basic diverged from OptLevel::None"
    );
    basic_out
}

fn compile_link_run_with_opt(program: &Program, c_harness: &str, opt: OptLevel) -> String {
    let sexp = radix_lir::sexp::format_section(program);
    let arch = TargetArch::host_default();
    let (_prog, compiled) =
        compile_for_target(&sexp, arch, opt).expect("compile LIR for host target");
    let obj = compiled.obj_bytes;

    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("prog.o");
    let c_path = dir.path().join("harness.c");
    let bin_path = dir.path().join("runner");
    fs::write(&obj_path, &obj).expect("write .o");
    fs::write(&c_path, c_harness).expect("write harness.c");

    let mut cmd = Command::new("cc");
    if arch == TargetArch::AArch64Darwin {
        cmd.args(["-arch", "arm64"]);
    }
    let link = cmd
        .arg(&obj_path)
        .arg(&c_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("spawn cc");
    assert!(
        link.status.success(),
        "cc link failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );

    let run = Command::new(&bin_path)
        .output()
        .expect("execute native binary");
    assert!(
        run.status.success(),
        "native binary failed ({:?}):\nstdout: {}\nstderr: {}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
    String::from_utf8(run.stdout).expect("utf-8 stdout")
}

fn binop_program(name: &str, ty: Ty, ret_ty: Ty, op: Op) -> Program {
    Program {
        name: name.to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: name.to_owned(),
            sig: Sig {
                params: vec![ty, ty],
                rets: vec![ret_ty],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), ty), (ValId(1), ty)],
                insts: vec![Inst {
                    results: vec![(ValId(2), ret_ty)],
                    op,
                }],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
        entries: vec![Entry {
            name: name.to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
    }
}

#[test]
fn differential_saturating_integer_arithmetic_all_widths() {
    // Pack all 16 (op x width) functions into one Mach-O `.o` and check every boundary case.
    let ops = [
        ("sadd", IntSatOp::SAddSat),
        ("ssub", IntSatOp::SSubSat),
        ("uadd", IntSatOp::UAddSat),
        ("usub", IntSatOp::USubSat),
    ];
    let widths = [
        ("i8", Ty::I8),
        ("i16", Ty::I16),
        ("i32", Ty::I32),
        ("i64", Ty::I64),
    ];

    let mut functions = Vec::new();
    let mut entries = Vec::new();
    let mut idx = 0u32;
    for (op_name, op) in ops {
        for (w_name, ty) in widths {
            let fname = format!("{op_name}_{w_name}");
            functions.push(Function {
                id: FuncId(idx),
                name: fname.clone(),
                sig: Sig {
                    params: vec![ty, ty],
                    rets: vec![ty],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), ty), (ValId(1), ty)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), ty)],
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
            });
            entries.push(Entry {
                name: fname,
                func: FuncId(idx),
                kind: EntryKind::Export,
            });
            idx += 1;
        }
    }

    let program = Program {
        name: "sat_matrix".to_owned(),
        data: vec![],
        imports: vec![],
        functions,
        entries,
    };
    let validated = radix_lir::validate(&program).expect("valid sat_matrix");

    let pairs_i8: &[(i8, i8)] = &[(100, 50), (-100, -50), (0, i8::MIN), (10, 20), (-1, 5)];
    let pairs_i16: &[(i16, i16)] = &[
        (30000, 10000),
        (-30000, -10000),
        (0, i16::MIN),
        (10, 20),
        (-1, 5),
    ];
    let pairs_i32: &[(i32, i32)] = &[
        (i32::MAX, 1),
        (i32::MIN, -1),
        (0, i32::MIN),
        (10, 20),
        (-1, 5),
    ];
    let pairs_i64: &[(i64, i64)] = &[
        (i64::MAX, 1),
        (i64::MIN, -1),
        (0, i64::MIN),
        (10, 20),
        (-1, 5),
        (i64::MAX, -1),
    ];

    let mut decls = String::new();
    let mut checks = String::new();
    let mut host = NoopHost;
    let mut fid = 0u32;

    for (op_name, _) in ops {
        for (w_name, ty) in widths {
            let fname = format!("{op_name}_{w_name}");
            let c_ty = match ty {
                Ty::I8 => "uint8_t",
                Ty::I16 => "uint16_t",
                Ty::I32 => "uint32_t",
                Ty::I64 => "uint64_t",
                _ => unreachable!(),
            };
            decls.push_str(&format!("extern {c_ty} {fname}({c_ty}, {c_ty});\n"));

            let test_cases: Vec<(Scalar, Scalar, u64, u64)> = match ty {
                Ty::I8 => pairs_i8
                    .iter()
                    .map(|&(a, b)| {
                        (
                            Scalar::I8(a),
                            Scalar::I8(b),
                            (a as u8) as u64,
                            (b as u8) as u64,
                        )
                    })
                    .collect(),
                Ty::I16 => pairs_i16
                    .iter()
                    .map(|&(a, b)| {
                        (
                            Scalar::I16(a),
                            Scalar::I16(b),
                            (a as u16) as u64,
                            (b as u16) as u64,
                        )
                    })
                    .collect(),
                Ty::I32 => pairs_i32
                    .iter()
                    .map(|&(a, b)| {
                        (
                            Scalar::I32(a),
                            Scalar::I32(b),
                            (a as u32) as u64,
                            (b as u32) as u64,
                        )
                    })
                    .collect(),
                Ty::I64 => pairs_i64
                    .iter()
                    .map(|&(a, b)| (Scalar::I64(a), Scalar::I64(b), a as u64, b as u64))
                    .collect(),
                _ => unreachable!(),
            };

            for (sa, sb, ua, ub) in test_cases {
                let Outcome::Returned(vals) =
                    oracle_run(&validated, FuncId(fid), &[sa, sb], &mut host).expect("oracle")
                else {
                    panic!("sat op trapped unexpectedly");
                };
                let expected: u64 = match vals[0] {
                    Scalar::I8(v) => (v as u8) as u64,
                    Scalar::I16(v) => (v as u16) as u64,
                    Scalar::I32(v) => (v as u32) as u64,
                    Scalar::I64(v) => v as u64,
                    _ => unreachable!(),
                };
                checks.push_str(&format!(
                    "    {{ uint64_t got = (uint64_t){fname}(({c_ty}){ua}ULL, ({c_ty}){ub}ULL); \
                     if (got != {expected}ULL) {{ fprintf(stderr, \"FAIL {fname}({ua},{ub}): got=%llu exp=%llu\\n\", (unsigned long long)got, (unsigned long long){expected}ULL); return 1; }} }}\n"
                ));
            }
            fid += 1;
        }
    }

    let c_harness = format!(
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
         {decls}\nint main(void) {{\n{checks}    puts(\"SAT_OK\");\n    return 0;\n}}\n"
    );
    let out = compile_link_run(&program, &c_harness);
    assert_eq!(out, "SAT_OK\n");
}

#[test]
fn differential_signed_flooring_div_and_rem() {
    let cases = [
        (7i64, 3i64),
        (-7, 3),
        (7, -3),
        (-7, -3),
        (-6, 3),
        (6, -3),
        (0, -5),
    ];

    let div_prog = binop_program(
        "fdiv_i64",
        Ty::I64,
        Ty::I64,
        Op::IntBin {
            op: IntBinOp::SDivFloor,
            lhs: ValId(0),
            rhs: ValId(1),
        },
    );
    let rem_prog = binop_program(
        "frem_i64",
        Ty::I64,
        Ty::I64,
        Op::IntBin {
            op: IntBinOp::SRemFloor,
            lhs: ValId(0),
            rhs: ValId(1),
        },
    );

    for (name, prog) in [("fdiv_i64", div_prog), ("frem_i64", rem_prog)] {
        let validated = radix_lir::validate(&prog).expect("valid");
        let mut host = NoopHost;
        let mut checks = String::new();
        for (a, b) in cases {
            let Outcome::Returned(vals) = oracle_run(
                &validated,
                FuncId(0),
                &[Scalar::I64(a), Scalar::I64(b)],
                &mut host,
            )
            .expect("oracle") else {
                panic!("unexpected trap");
            };
            let Scalar::I64(exp) = vals[0] else {
                unreachable!()
            };
            checks.push_str(&format!(
                "    if ({name}({a}LL, {b}LL) != {exp}LL) return 1;\n"
            ));
        }
        let harness = format!(
            "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
             void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
             extern int64_t {name}(int64_t, int64_t);\n\
             int main(void) {{\n{checks}    puts(\"OK\");\n    return 0;\n}}\n"
        );
        assert_eq!(compile_link_run(&prog, &harness), "OK\n");
    }
}

#[test]
fn differential_float_ops_nan_cmp_and_rounding_traps() {
    // 1. f64 arithmetic + f32 promote/demote + bitcast
    let fadd_prog = binop_program(
        "fadd64",
        Ty::F64,
        Ty::F64,
        Op::FloatBin {
            op: FloatBinOp::Add,
            lhs: ValId(0),
            rhs: ValId(1),
        },
    );
    let v = radix_lir::validate(&fadd_prog).unwrap();
    let mut host = NoopHost;
    let Outcome::Returned(exp_vals) = oracle_run(
        &v,
        FuncId(0),
        &[Scalar::F64(1.5), Scalar::F64(2.25)],
        &mut host,
    )
    .unwrap() else {
        panic!("trap");
    };
    let Scalar::F64(exp) = exp_vals[0] else {
        unreachable!()
    };
    let out = compile_link_run(
        &fadd_prog,
        &format!(
            "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
             void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
             extern double fadd64(double, double);\n\
             int main(void) {{ double r = fadd64(1.5, 2.25); printf(\"%.2f\\n\", r); return r == {exp:.17e} ? 0 : 1; }}\n"
        ),
    );
    assert_eq!(out, "3.75\n");

    // 2. NaN comparisons across all 6 CmpOp::F* predicates
    let cmp_ops = [
        ("feq", CmpOp::FEq),
        ("fne", CmpOp::FNe),
        ("flt", CmpOp::FLt),
        ("fle", CmpOp::FLe),
        ("fgt", CmpOp::FGt),
        ("fge", CmpOp::FGe),
    ];
    let mut functions = Vec::new();
    let mut entries = Vec::new();
    for (idx, &(name, op)) in cmp_ops.iter().enumerate() {
        functions.push(Function {
            id: FuncId(idx as u32),
            name: name.to_owned(),
            sig: Sig {
                params: vec![Ty::F64, Ty::F64],
                rets: vec![Ty::I8],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::F64), (ValId(1), Ty::F64)],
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
        });
        entries.push(Entry {
            name: name.to_owned(),
            func: FuncId(idx as u32),
            kind: EntryKind::Export,
        });
    }
    let cmp_prog = Program {
        name: "fcmp_matrix".to_owned(),
        data: vec![],
        imports: vec![],
        functions,
        entries,
    };
    let validated_cmp = radix_lir::validate(&cmp_prog).unwrap();
    let cmp_pairs: &[(f64, f64, &str, &str)] = &[
        (1.0, 2.0, "1.0", "2.0"),
        (2.0, 2.0, "2.0", "2.0"),
        (-0.0, 0.0, "-0.0", "0.0"),
        (f64::NAN, 1.0, "NAN", "1.0"),
        (1.0, f64::NAN, "1.0", "NAN"),
        (f64::NAN, f64::NAN, "NAN", "NAN"),
    ];
    let mut decls = String::new();
    let mut checks = String::new();
    for (idx, &(name, _)) in cmp_ops.iter().enumerate() {
        decls.push_str(&format!("extern uint8_t {name}(double, double);\n"));
        for &(a, b, ca, cb) in cmp_pairs {
            let Outcome::Returned(res) = oracle_run(
                &validated_cmp,
                FuncId(idx as u32),
                &[Scalar::F64(a), Scalar::F64(b)],
                &mut host,
            )
            .unwrap() else {
                panic!("trap");
            };
            let Scalar::I8(exp) = res[0] else {
                unreachable!()
            };
            checks.push_str(&format!(
                "    if ({name}({ca}, {cb}) != {exp}) {{ fprintf(stderr, \"FAIL {name}({ca},{cb})\\n\"); return 1; }}\n"
            ));
        }
    }
    let cmp_harness = format!(
        "#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
         {decls}\nint main(void) {{\n{checks}    puts(\"FCMP_OK\");\n    return 0;\n}}\n"
    );
    assert_eq!(compile_link_run(&cmp_prog, &cmp_harness), "FCMP_OK\n");

    // 3. FloatToSInt & FloatToUInt across all 4 RoundingModes + NaN/Inf/out-of-range trap parity!
    let modes = [
        ("half_even", RoundingMode::HalfEven),
        ("floor", RoundingMode::Floor),
        ("ceil", RoundingMode::Ceil),
        ("trunc", RoundingMode::Trunc),
    ];
    let mut conv_fns = Vec::new();
    let mut conv_entries = Vec::new();
    let mut fid = 0u32;
    for (mname, mode) in modes {
        for (sname, signed, dst) in [
            ("s32", true, Ty::I32),
            ("u32", false, Ty::I32),
            ("s8", true, Ty::I8),
        ] {
            let fname = format!("f2{sname}_{mname}");
            let op = if signed {
                ConvertOp::FloatToSInt(mode)
            } else {
                ConvertOp::FloatToUInt(mode)
            };
            conv_fns.push(Function {
                id: FuncId(fid),
                name: fname.clone(),
                sig: Sig {
                    params: vec![Ty::F64],
                    rets: vec![dst],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::F64)],
                    insts: vec![Inst {
                        results: vec![(ValId(1), dst)],
                        op: Op::Convert {
                            op,
                            src: ValId(0),
                            dst,
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                }],
            });
            conv_entries.push(Entry {
                name: fname,
                func: FuncId(fid),
                kind: EntryKind::Export,
            });
            fid += 1;
        }
    }
    let conv_prog = Program {
        name: "f2i_matrix".to_owned(),
        data: vec![],
        imports: vec![],
        functions: conv_fns,
        entries: conv_entries,
    };
    let validated_conv = radix_lir::validate(&conv_prog).unwrap();
    let inputs: &[(f64, &str)] = &[
        (2.5, "2.5"),
        (3.5, "3.5"),
        (-2.5, "-2.5"),
        (-3.5, "-3.5"),
        (127.0, "127.0"),
        (200.0, "200.0"),
        (-1.0, "-1.0"),
        (f64::NAN, "NAN"),
        (f64::INFINITY, "INFINITY"),
        (f64::NEG_INFINITY, "-INFINITY"),
    ];

    let mut decls = String::new();
    let mut checks = String::new();
    let mut fid = 0u32;
    for (mname, _) in modes {
        for (sname, _, dst) in [
            ("s32", true, Ty::I32),
            ("u32", false, Ty::I32),
            ("s8", true, Ty::I8),
        ] {
            let fname = format!("f2{sname}_{mname}");
            let c_ret = if dst == Ty::I8 { "uint8_t" } else { "uint32_t" };
            decls.push_str(&format!("extern {c_ret} {fname}(double);\n"));
            for &(val, c_expr) in inputs {
                let outcome =
                    oracle_run(&validated_conv, FuncId(fid), &[Scalar::F64(val)], &mut host)
                        .unwrap();
                match outcome {
                    Outcome::Returned(res) => {
                        let exp: u64 = match res[0] {
                            Scalar::I8(v) => (v as u8) as u64,
                            Scalar::I32(v) => (v as u32) as u64,
                            _ => unreachable!(),
                        };
                        checks.push_str(&format!(
                            "    if (sigsetjmp(g_jmp, 1) != 0) {{ fprintf(stderr, \"UNEXPECTED TRAP {fname}({c_expr})\\n\"); return 1; }}\n\
                             {{ uint64_t got = (uint64_t){fname}({c_expr}); if (got != {exp}ULL) {{ fprintf(stderr, \"MISMATCH {fname}({c_expr}): got=%llu exp=%llu\\n\", (unsigned long long)got, (unsigned long long){exp}ULL); return 1; }} }}\n"
                        ));
                    }
                    Outcome::Trapped { kind, site } => {
                        let code = trap_kind_code(kind);
                        checks.push_str(&format!(
                            "    if (sigsetjmp(g_jmp, 1) == 0) {{ (void){fname}({c_expr}); fprintf(stderr, \"EXPECTED TRAP {fname}({c_expr})\\n\"); return 1; }}\n\
                             if (g_trap_kind != {code} || g_trap_site != {site}) {{ fprintf(stderr, \"WRONG TRAP {fname}({c_expr}): got=(%u,%u) exp=({code},{site})\\n\", g_trap_kind, g_trap_site); return 1; }}\n"
                        ));
                    }
                }
            }
            fid += 1;
        }
    }
    let conv_harness = format!(
        "#include <math.h>\n#include <setjmp.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
         static sigjmp_buf g_jmp;\nstatic uint32_t g_trap_kind, g_trap_site;\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; g_trap_kind = (uint32_t)k; g_trap_site = s; siglongjmp(g_jmp, 1); }}\n\
         {decls}\nint main(void) {{\n{checks}    puts(\"F2I_OK\");\n    return 0;\n}}\n"
    );
    assert_eq!(compile_link_run(&conv_prog, &conv_harness), "F2I_OK\n");
}

#[test]
fn differential_loop_cyclic_block_args_switch_call_indirect_and_memops() {
    // 1. Iterative Fibonacci + cyclic swap loop (`a, b = b, a` across block args!) + Switch
    //    `dispatch(mode, n)`:
    //      mode 0 => iterative fib(n)
    //      mode 1 => swap(10, 20) `n` times and return first element
    //      default => -99
    let prog = Program {
        name: "cfg_suite".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![
            // fn0: dispatch(mode: i32, n: i64) -> i64
            Function {
                id: FuncId(0),
                name: "dispatch".to_owned(),
                sig: Sig {
                    params: vec![Ty::I32, Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![
                    Block {
                        id: BlockId(0),
                        hint: BlockHint::Normal,
                        params: vec![(ValId(0), Ty::I32), (ValId(1), Ty::I64)],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(2), Ty::I64)],
                                op: Op::Const(Constant::I64(0)),
                            },
                            Inst {
                                results: vec![(ValId(3), Ty::I64)],
                                op: Op::Const(Constant::I64(1)),
                            },
                            Inst {
                                results: vec![(ValId(4), Ty::I64)],
                                op: Op::Const(Constant::I64(10)),
                            },
                            Inst {
                                results: vec![(ValId(5), Ty::I64)],
                                op: Op::Const(Constant::I64(20)),
                            },
                        ],
                        term: Term::Switch {
                            val: ValId(0),
                            cases: vec![
                                SwitchCase {
                                    value: 0,
                                    target: BlockId(1),
                                    args: vec![ValId(1), ValId(2), ValId(3)],
                                },
                                SwitchCase {
                                    value: 1,
                                    target: BlockId(3),
                                    args: vec![ValId(1), ValId(4), ValId(5)],
                                },
                            ],
                            default_bb: BlockId(5),
                            default_args: vec![],
                        },
                    },
                    // bb1: fib_loop(rem, a, b)
                    Block {
                        id: BlockId(1),
                        hint: BlockHint::Normal,
                        params: vec![
                            (ValId(10), Ty::I64),
                            (ValId(11), Ty::I64),
                            (ValId(12), Ty::I64),
                        ],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(13), Ty::I64)],
                                op: Op::Const(Constant::I64(0)),
                            },
                            Inst {
                                results: vec![(ValId(14), Ty::I8)],
                                op: Op::Cmp {
                                    op: CmpOp::Eq,
                                    lhs: ValId(10),
                                    rhs: ValId(13),
                                },
                            },
                        ],
                        term: Term::Branch {
                            cond: ValId(14),
                            then_bb: BlockId(2),
                            then_args: vec![ValId(11)],
                            else_bb: BlockId(6),
                            else_args: vec![],
                        },
                    },
                    // bb6: fib_step
                    Block {
                        id: BlockId(6),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(15), Ty::I64)],
                                op: Op::Const(Constant::I64(1)),
                            },
                            Inst {
                                results: vec![(ValId(16), Ty::I64)],
                                op: Op::IntBin {
                                    op: IntBinOp::Sub,
                                    lhs: ValId(10),
                                    rhs: ValId(15),
                                },
                            },
                            Inst {
                                results: vec![(ValId(17), Ty::I64)],
                                op: Op::IntBin {
                                    op: IntBinOp::Add,
                                    lhs: ValId(11),
                                    rhs: ValId(12),
                                },
                            },
                        ],
                        term: Term::Jump {
                            target: BlockId(1),
                            args: vec![ValId(16), ValId(12), ValId(17)],
                        },
                    },
                    // bb2: return_i64(v)
                    Block {
                        id: BlockId(2),
                        hint: BlockHint::Normal,
                        params: vec![(ValId(20), Ty::I64)],
                        insts: vec![],
                        term: Term::Return {
                            vals: vec![ValId(20)],
                        },
                    },
                    // bb3: cyclic_swap(rem, x, y) -> jumps back with (rem-1, y, x)!
                    Block {
                        id: BlockId(3),
                        hint: BlockHint::Normal,
                        params: vec![
                            (ValId(30), Ty::I64),
                            (ValId(31), Ty::I64),
                            (ValId(32), Ty::I64),
                        ],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(33), Ty::I64)],
                                op: Op::Const(Constant::I64(0)),
                            },
                            Inst {
                                results: vec![(ValId(34), Ty::I8)],
                                op: Op::Cmp {
                                    op: CmpOp::Eq,
                                    lhs: ValId(30),
                                    rhs: ValId(33),
                                },
                            },
                        ],
                        term: Term::Branch {
                            cond: ValId(34),
                            then_bb: BlockId(2),
                            then_args: vec![ValId(31)],
                            else_bb: BlockId(4),
                            else_args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(4),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(35), Ty::I64)],
                                op: Op::Const(Constant::I64(1)),
                            },
                            Inst {
                                results: vec![(ValId(36), Ty::I64)],
                                op: Op::IntBin {
                                    op: IntBinOp::Sub,
                                    lhs: ValId(30),
                                    rhs: ValId(35),
                                },
                            },
                        ],
                        term: Term::Jump {
                            target: BlockId(3),
                            args: vec![ValId(36), ValId(32), ValId(31)],
                        },
                    },
                    // bb5: default -> -99
                    Block {
                        id: BlockId(5),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![Inst {
                            results: vec![(ValId(40), Ty::I64)],
                            op: Op::Const(Constant::I64(-99)),
                        }],
                        term: Term::Return {
                            vals: vec![ValId(40)],
                        },
                    },
                ],
            },
            // fn1: indirect_call(fp: ptr, x: i64) -> i64
            Function {
                id: FuncId(1),
                name: "indirect_call".to_owned(),
                sig: Sig {
                    params: vec![Ty::Ptr, Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::CallIndirect {
                            callee: ValId(0),
                            sig: Sig {
                                params: vec![Ty::I64],
                                rets: vec![Ty::I64],
                                cc: CallConv::PlatformC,
                            },
                            args: vec![ValId(1)],
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            },
            // fn2: mem_roundtrip(v: i64) -> i64 (writes v to s0, MemCopy s0->s1, MemZero s0, Fence, loads s1+s0)
            Function {
                id: FuncId(2),
                name: "mem_roundtrip".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![
                    StackSlot {
                        id: SlotId(0),
                        size: 8,
                        align: 8,
                        kind: SlotKind::Local,
                    },
                    StackSlot {
                        id: SlotId(1),
                        size: 8,
                        align: 8,
                        kind: SlotKind::Local,
                    },
                ],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(1), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(0)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(1)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(1),
                                offset: 0,
                                val: ValId(0),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(3), Ty::I64)],
                            op: Op::Const(Constant::I64(8)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::MemCopy {
                                dst: ValId(2),
                                src: ValId(1),
                                len: ValId(3),
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::MemZero {
                                dst: ValId(1),
                                len: ValId(3),
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Fence(Ordering::SeqCst),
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
                        Inst {
                            results: vec![(ValId(5), Ty::I64)],
                            op: Op::Load {
                                addr: ValId(2),
                                offset: 0,
                                ty: Ty::I64,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(6), Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(4),
                                rhs: ValId(5),
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(6)],
                    },
                }],
            },
        ],
        entries: vec![
            Entry {
                name: "dispatch".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "indirect_call".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "mem_roundtrip".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
        ],
    };

    let validated = radix_lir::validate(&prog).expect("valid cfg_suite");
    let mut host = NoopHost;

    // Verify `dispatch` and `mem_roundtrip` against oracle first.
    let dispatch_cases = [
        (0i32, 10i64),
        (0, 0),
        (1, 0),
        (1, 1),
        (1, 5),
        (1, 6),
        (42, 0),
    ];
    let mut checks = String::new();
    for (mode, n) in dispatch_cases {
        let Outcome::Returned(res) = oracle_run(
            &validated,
            FuncId(0),
            &[Scalar::I32(mode), Scalar::I64(n)],
            &mut host,
        )
        .unwrap() else {
            panic!("trap");
        };
        let Scalar::I64(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (dispatch({mode}, {n}LL) != {exp}LL) return 1;\n"
        ));
    }

    let Outcome::Returned(mem_res) = oracle_run(
        &validated,
        FuncId(2),
        &[Scalar::I64(0x1234_5678_9abc_def0)],
        &mut host,
    )
    .unwrap() else {
        panic!("trap");
    };
    let Scalar::I64(mem_exp) = mem_res[0] else {
        unreachable!()
    };
    checks.push_str(&format!(
        "    if (mem_roundtrip(0x123456789abcdef0LL) != {mem_exp}LL) return 2;\n"
    ));
    checks.push_str("    if (indirect_call((void*)triple, 14) != 42) return 3;\n");

    let harness = format!(
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
         extern int64_t dispatch(int32_t, int64_t);\n\
         extern int64_t indirect_call(void*, int64_t);\n\
         extern int64_t mem_roundtrip(int64_t);\n\
         static int64_t triple(int64_t x) {{ return x * 3; }}\n\
         int main(void) {{\n{checks}    puts(\"CFG_OK\");\n    return 0;\n}}\n"
    );
    assert_eq!(compile_link_run(&prog, &harness), "CFG_OK\n");
}

#[test]
fn differential_u64_float_conversions_mul_overflow_and_shifts() {
    // Exercises x86-64 / AArch64 edge cases:
    // - UIntToFloat (u64 -> f64, including high-bit set values >= 2^63)
    // - FloatToUInt (f64 -> u64, including values in [2^63, 2^64))
    // - SMulOvf & UMulOvf on i64 (2-return Pair { val, ovf })
    // - Bit shifts (Shl, LShr, AShr) on i32/i64 & BitNot + Select
    let prog = Program {
        name: "edge_ops".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![
            // fn0: u64_to_f64(x: i64) -> f64
            Function {
                id: FuncId(0),
                name: "u64_to_f64".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64],
                    rets: vec![Ty::F64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(1), Ty::F64)],
                        op: Op::Convert {
                            op: ConvertOp::UIntToFloat,
                            src: ValId(0),
                            dst: Ty::F64,
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                }],
            },
            // fn1: f64_to_u64(x: f64) -> i64
            Function {
                id: FuncId(1),
                name: "f64_to_u64".to_owned(),
                sig: Sig {
                    params: vec![Ty::F64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::F64)],
                    insts: vec![Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Convert {
                            op: ConvertOp::FloatToUInt(RoundingMode::Trunc),
                            src: ValId(0),
                            dst: Ty::I64,
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                }],
            },
            // fn2: smul_ovf64(a: i64, b: i64) -> (i64, i8)
            Function {
                id: FuncId(2),
                name: "smul_ovf64".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64, Ty::I64],
                    rets: vec![Ty::I64, Ty::I8],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64), (ValId(3), Ty::I8)],
                        op: Op::IntBinOvf {
                            op: IntOvfOp::SMulOvf,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2), ValId(3)],
                    },
                }],
            },
            // fn3: umul_ovf64(a: i64, b: i64) -> (i64, i8)
            Function {
                id: FuncId(3),
                name: "umul_ovf64".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64, Ty::I64],
                    rets: vec![Ty::I64, Ty::I8],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64), (ValId(3), Ty::I8)],
                        op: Op::IntBinOvf {
                            op: IntOvfOp::UMulOvf,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2), ValId(3)],
                    },
                }],
            },
            // fn4: shift_select(x: i64, sh: i64, sel: i8) -> i64
            Function {
                id: FuncId(4),
                name: "shift_select".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64, Ty::I64, Ty::I8],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64), (ValId(2), Ty::I8)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(3), Ty::I64)],
                            op: Op::Bit {
                                op: BitOp::AShr,
                                lhs: ValId(0),
                                rhs: ValId(1),
                            },
                        },
                        Inst {
                            results: vec![(ValId(4), Ty::I64)],
                            op: Op::Bit {
                                op: BitOp::LShr,
                                lhs: ValId(0),
                                rhs: ValId(1),
                            },
                        },
                        Inst {
                            results: vec![(ValId(5), Ty::I64)],
                            op: Op::Select {
                                cond: ValId(2),
                                when_true: ValId(3),
                                when_false: ValId(4),
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(5)],
                    },
                }],
            },
        ],
        entries: vec![
            Entry {
                name: "u64_to_f64".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "f64_to_u64".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "smul_ovf64".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "umul_ovf64".to_owned(),
                func: FuncId(3),
                kind: EntryKind::Export,
            },
            Entry {
                name: "shift_select".to_owned(),
                func: FuncId(4),
                kind: EntryKind::Export,
            },
        ],
    };

    let validated = radix_lir::validate(&prog).expect("valid edge_ops");
    let mut host = NoopHost;
    let mut checks = String::new();

    for x in [
        0u64,
        42,
        (1u64 << 63) - 1,
        1u64 << 63,
        (1u64 << 63) + 1025,
        u64::MAX,
    ] {
        let Outcome::Returned(res) =
            oracle_run(&validated, FuncId(0), &[Scalar::I64(x as i64)], &mut host).unwrap()
        else {
            panic!("trap");
        };
        let Scalar::F64(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    {{ double g = u64_to_f64({x}ULL); uint64_t gb; memcpy(&gb, &g, 8); if (gb != 0x{:016x}ULL) return 1; }}\n",
            exp.to_bits()
        ));
    }

    for (val, c_expr) in [
        (0.0f64, "0.0"),
        (123456.75, "123456.75"),
        (9_223_372_036_854_775_808.0, "9223372036854775808.0"),
        (18_446_744_073_709_549_568.0, "18446744073709549568.0"),
    ] {
        let Outcome::Returned(res) =
            oracle_run(&validated, FuncId(1), &[Scalar::F64(val)], &mut host).unwrap()
        else {
            panic!("trap");
        };
        let Scalar::I64(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (f64_to_u64({c_expr}) != {}ULL) return 2;\n",
            exp as u64
        ));
    }

    for (fid, name) in [(2u32, "smul_ovf64"), (3u32, "umul_ovf64")] {
        for (a, b) in [
            (6i64, 7i64),
            (i64::MAX, 2),
            (i64::MIN, -1),
            (-1, -1),
            (1i64 << 32, 1i64 << 32),
        ] {
            let Outcome::Returned(res) = oracle_run(
                &validated,
                FuncId(fid),
                &[Scalar::I64(a), Scalar::I64(b)],
                &mut host,
            )
            .unwrap() else {
                panic!("trap");
            };
            let Scalar::I64(ev) = res[0] else {
                unreachable!()
            };
            let Scalar::I8(eo) = res[1] else {
                unreachable!()
            };
            checks.push_str(&format!(
                "    {{ Pair p = {name}((uint64_t){}ULL, (uint64_t){}ULL); if (p.val != {}ULL || p.ovf != {}) return 3; }}\n",
                a as u64, b as u64, ev as u64, eo as u8
            ));
        }
    }

    for (x, sh, sel) in [(-16i64, 2i64, 1i8), (-16i64, 2i64, 0i8), (1024, 3, 1)] {
        let Outcome::Returned(res) = oracle_run(
            &validated,
            FuncId(4),
            &[Scalar::I64(x), Scalar::I64(sh), Scalar::I8(sel)],
            &mut host,
        )
        .unwrap() else {
            panic!("trap");
        };
        let Scalar::I64(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (shift_select((uint64_t){}ULL, (uint64_t){}ULL, {}) != (uint64_t){}ULL) return 4;\n",
            x as u64, sh as u64, sel as u8, exp as u64
        ));
    }

    let harness = format!(
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\
         typedef struct {{ uint64_t val; uint8_t ovf; }} Pair;\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
         extern double u64_to_f64(uint64_t);\n\
         extern uint64_t f64_to_u64(double);\n\
         extern Pair smul_ovf64(uint64_t, uint64_t);\n\
         extern Pair umul_ovf64(uint64_t, uint64_t);\n\
         extern uint64_t shift_select(uint64_t, uint64_t, uint8_t);\n\
         int main(void) {{\n{checks}    puts(\"EDGE_OK\");\n    return 0;\n}}\n"
    );
    assert_eq!(compile_link_run(&prog, &harness), "EDGE_OK\n");
}

#[test]
fn differential_div_traps_srem_min_neg1_and_narrow_shift_mask() {
    // Verifies:
    // - SRemFloor(i64::MIN, -1) == 0 (must NOT SIGFPE on x86-64 idiv!)
    // - SDivFloor(i64::MIN, -1) traps with StoreOverflow
    // - UDiv(42, 0) traps with DivisionByZero
    // - 1i8 << 8 == 1 (modulo-8 shift count masking)
    let prog = Program {
        name: "div_shift_edge".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![
            Function {
                id: FuncId(0),
                name: "srem64".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64, Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::SRemFloor,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            },
            Function {
                id: FuncId(1),
                name: "sdiv64".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64, Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::SDivFloor,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            },
            Function {
                id: FuncId(2),
                name: "udiv64".to_owned(),
                sig: Sig {
                    params: vec![Ty::I64, Ty::I64],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::UDiv,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            },
            Function {
                id: FuncId(3),
                name: "shl_i8".to_owned(),
                sig: Sig {
                    params: vec![Ty::I8, Ty::I8],
                    rets: vec![Ty::I8],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I8), (ValId(1), Ty::I8)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I8)],
                        op: Op::Bit {
                            op: BitOp::Shl,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            },
        ],
        entries: vec![
            Entry {
                name: "srem64".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "sdiv64".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "udiv64".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "shl_i8".to_owned(),
                func: FuncId(3),
                kind: EntryKind::Export,
            },
        ],
    };

    let validated = radix_lir::validate(&prog).expect("valid");
    let mut host = NoopHost;

    let Outcome::Returned(rem_res) = oracle_run(
        &validated,
        FuncId(0),
        &[Scalar::I64(i64::MIN), Scalar::I64(-1)],
        &mut host,
    )
    .unwrap() else {
        panic!("SRemFloor(MIN, -1) should return 0");
    };
    assert_eq!(rem_res, vec![Scalar::I64(0)]);

    let Outcome::Trapped { kind: ovf_kind, .. } = oracle_run(
        &validated,
        FuncId(1),
        &[Scalar::I64(i64::MIN), Scalar::I64(-1)],
        &mut host,
    )
    .unwrap() else {
        panic!("SDivFloor(MIN, -1) should trap");
    };

    let Outcome::Trapped {
        kind: div0_kind, ..
    } = oracle_run(
        &validated,
        FuncId(2),
        &[Scalar::I64(42), Scalar::I64(0)],
        &mut host,
    )
    .unwrap()
    else {
        panic!("UDiv(42, 0) should trap");
    };

    let Outcome::Returned(shl_res) = oracle_run(
        &validated,
        FuncId(3),
        &[Scalar::I8(1), Scalar::I8(8)],
        &mut host,
    )
    .unwrap() else {
        panic!("shl_i8 trapped");
    };
    let Scalar::I8(shl_exp) = shl_res[0] else {
        unreachable!()
    };

    let ovf_code = trap_kind_code(ovf_kind);
    let div0_code = trap_kind_code(div0_kind);

    let harness = format!(
        "#include <limits.h>\n#include <setjmp.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
         static sigjmp_buf g_jmp;\nstatic uint32_t g_trap_kind;\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; g_trap_kind = (uint32_t)k; siglongjmp(g_jmp, 1); }}\n\
         extern int64_t srem64(int64_t, int64_t);\n\
         extern int64_t sdiv64(int64_t, int64_t);\n\
         extern uint64_t udiv64(uint64_t, uint64_t);\n\
         extern uint8_t shl_i8(uint8_t, uint8_t);\n\
         int main(void) {{\n\
             if (srem64(INT64_MIN, -1) != 0) return 1;\n\
             if (sigsetjmp(g_jmp, 1) == 0) {{ (void)sdiv64(INT64_MIN, -1); return 2; }}\n\
             if (g_trap_kind != {ovf_code}) return 3;\n\
             if (sigsetjmp(g_jmp, 1) == 0) {{ (void)udiv64(42, 0); return 4; }}\n\
             if (g_trap_kind != {div0_code}) return 5;\n\
             if (shl_i8(1, 8) != {}) return 6;\n\
             puts(\"DIV_SHIFT_OK\");\n\
             return 0;\n\
         }}\n",
        shl_exp as u8
    );
    assert_eq!(compile_link_run(&prog, &harness), "DIV_SHIFT_OK\n");
}

#[test]
fn differential_pure_diamond_select_and_trapping_arm_guard() {
    // Exercises:
    // 1. fn0 (`clamp_mod_one_sided`): one-sided pure diamond `if x >= limit { x -= limit }`
    //    with entry-block constant slot `limit = 1_000_000` -> converted to Op::Select + fused cmov.
    // 2. fn1 (`choose_two_sided`): two-sided pure diamond writing same local slot -> Op::Select.
    // 3. fn2 (`safe_div_guarded`): one-sided diamond containing `UDiv` -> MUST NOT hoist `UDiv`,
    //    so `safe_div_guarded(42, 0)` returns 99 without trapping!
    // 4. fn3 (`read_before_init`): reads local slot in bb0 before its only store in bb0 ->
    //    MUST observe zero-init (0), not the later-stored constant (77)!
    let prog = Program {
        name: "diamond_select_suite".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![
            // fn0: clamp_mod_one_sided(x: i32) -> i32
            Function {
                id: FuncId(0),
                name: "clamp_mod_one_sided".to_owned(),
                sig: Sig {
                    params: vec![Ty::I32],
                    rets: vec![Ty::I32],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![
                    StackSlot {
                        id: SlotId(0),
                        size: 4,
                        align: 4,
                        kind: SlotKind::Local,
                    },
                    StackSlot {
                        id: SlotId(1),
                        size: 4,
                        align: 4,
                        kind: SlotKind::Local,
                    },
                ],
                blocks: vec![
                    Block {
                        id: BlockId(0),
                        hint: BlockHint::Normal,
                        params: vec![(ValId(0), Ty::I32)],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(1), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![],
                                op: Op::Store {
                                    addr: ValId(1),
                                    offset: 0,
                                    val: ValId(0),
                                    flags: MemFlags::natural(),
                                },
                            },
                            Inst {
                                results: vec![(ValId(2), Ty::I32)],
                                op: Op::Const(Constant::I32(1_000_000)),
                            },
                            Inst {
                                results: vec![(ValId(3), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(1)),
                            },
                            Inst {
                                results: vec![],
                                op: Op::Store {
                                    addr: ValId(3),
                                    offset: 0,
                                    val: ValId(2),
                                    flags: MemFlags::natural(),
                                },
                            },
                            Inst {
                                results: vec![(ValId(4), Ty::I32)],
                                op: Op::Load {
                                    addr: ValId(1),
                                    offset: 0,
                                    ty: Ty::I32,
                                    flags: MemFlags::natural(),
                                },
                            },
                            Inst {
                                results: vec![(ValId(5), Ty::I32)],
                                op: Op::Load {
                                    addr: ValId(3),
                                    offset: 0,
                                    ty: Ty::I32,
                                    flags: MemFlags::natural(),
                                },
                            },
                            Inst {
                                results: vec![(ValId(6), Ty::I8)],
                                op: Op::Cmp {
                                    op: CmpOp::UGe,
                                    lhs: ValId(4),
                                    rhs: ValId(5),
                                },
                            },
                        ],
                        term: Term::Branch {
                            cond: ValId(6),
                            then_bb: BlockId(1),
                            then_args: vec![],
                            else_bb: BlockId(2),
                            else_args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(1),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(7), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![(ValId(8), Ty::I32)],
                                op: Op::Load {
                                    addr: ValId(7),
                                    offset: 0,
                                    ty: Ty::I32,
                                    flags: MemFlags::natural(),
                                },
                            },
                            Inst {
                                results: vec![(ValId(9), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(1)),
                            },
                            Inst {
                                results: vec![(ValId(10), Ty::I32)],
                                op: Op::Load {
                                    addr: ValId(9),
                                    offset: 0,
                                    ty: Ty::I32,
                                    flags: MemFlags::natural(),
                                },
                            },
                            Inst {
                                results: vec![(ValId(11), Ty::I32)],
                                op: Op::IntBin {
                                    op: IntBinOp::Sub,
                                    lhs: ValId(8),
                                    rhs: ValId(10),
                                },
                            },
                            Inst {
                                results: vec![],
                                op: Op::Store {
                                    addr: ValId(7),
                                    offset: 0,
                                    val: ValId(11),
                                    flags: MemFlags::natural(),
                                },
                            },
                        ],
                        term: Term::Jump {
                            target: BlockId(2),
                            args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(2),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(12), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![(ValId(13), Ty::I32)],
                                op: Op::Load {
                                    addr: ValId(12),
                                    offset: 0,
                                    ty: Ty::I32,
                                    flags: MemFlags::natural(),
                                },
                            },
                        ],
                        term: Term::Return {
                            vals: vec![ValId(13)],
                        },
                    },
                ],
            },
            // fn1: choose_two_sided(x: i32, y: i32) -> i32  (if x < y { x + 10 } else { y - 5 })
            Function {
                id: FuncId(1),
                name: "choose_two_sided".to_owned(),
                sig: Sig {
                    params: vec![Ty::I32, Ty::I32],
                    rets: vec![Ty::I32],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![StackSlot {
                    id: SlotId(0),
                    size: 4,
                    align: 4,
                    kind: SlotKind::Local,
                }],
                blocks: vec![
                    Block {
                        id: BlockId(0),
                        hint: BlockHint::Normal,
                        params: vec![(ValId(0), Ty::I32), (ValId(1), Ty::I32)],
                        insts: vec![Inst {
                            results: vec![(ValId(2), Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::SLt,
                                lhs: ValId(0),
                                rhs: ValId(1),
                            },
                        }],
                        term: Term::Branch {
                            cond: ValId(2),
                            then_bb: BlockId(1),
                            then_args: vec![],
                            else_bb: BlockId(2),
                            else_args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(1),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(3), Ty::I32)],
                                op: Op::Const(Constant::I32(10)),
                            },
                            Inst {
                                results: vec![(ValId(4), Ty::I32)],
                                op: Op::IntBin {
                                    op: IntBinOp::Add,
                                    lhs: ValId(0),
                                    rhs: ValId(3),
                                },
                            },
                            Inst {
                                results: vec![(ValId(5), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![],
                                op: Op::Store {
                                    addr: ValId(5),
                                    offset: 0,
                                    val: ValId(4),
                                    flags: MemFlags::natural(),
                                },
                            },
                        ],
                        term: Term::Jump {
                            target: BlockId(3),
                            args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(2),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(6), Ty::I32)],
                                op: Op::Const(Constant::I32(5)),
                            },
                            Inst {
                                results: vec![(ValId(7), Ty::I32)],
                                op: Op::IntBin {
                                    op: IntBinOp::Sub,
                                    lhs: ValId(1),
                                    rhs: ValId(6),
                                },
                            },
                            Inst {
                                results: vec![(ValId(8), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![],
                                op: Op::Store {
                                    addr: ValId(8),
                                    offset: 0,
                                    val: ValId(7),
                                    flags: MemFlags::natural(),
                                },
                            },
                        ],
                        term: Term::Jump {
                            target: BlockId(3),
                            args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(3),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(9), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![(ValId(10), Ty::I32)],
                                op: Op::Load {
                                    addr: ValId(9),
                                    offset: 0,
                                    ty: Ty::I32,
                                    flags: MemFlags::natural(),
                                },
                            },
                        ],
                        term: Term::Return {
                            vals: vec![ValId(10)],
                        },
                    },
                ],
            },
            // fn2: safe_div_guarded(x: i32, d: i32) -> i32  (res = 99; if d != 0 { res = x / d }; return res)
            Function {
                id: FuncId(2),
                name: "safe_div_guarded".to_owned(),
                sig: Sig {
                    params: vec![Ty::I32, Ty::I32],
                    rets: vec![Ty::I32],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![StackSlot {
                    id: SlotId(0),
                    size: 4,
                    align: 4,
                    kind: SlotKind::Local,
                }],
                blocks: vec![
                    Block {
                        id: BlockId(0),
                        hint: BlockHint::Normal,
                        params: vec![(ValId(0), Ty::I32), (ValId(1), Ty::I32)],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(2), Ty::I32)],
                                op: Op::Const(Constant::I32(99)),
                            },
                            Inst {
                                results: vec![(ValId(3), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![],
                                op: Op::Store {
                                    addr: ValId(3),
                                    offset: 0,
                                    val: ValId(2),
                                    flags: MemFlags::natural(),
                                },
                            },
                            Inst {
                                results: vec![(ValId(4), Ty::I32)],
                                op: Op::Const(Constant::I32(0)),
                            },
                            Inst {
                                results: vec![(ValId(5), Ty::I8)],
                                op: Op::Cmp {
                                    op: CmpOp::Ne,
                                    lhs: ValId(1),
                                    rhs: ValId(4),
                                },
                            },
                        ],
                        term: Term::Branch {
                            cond: ValId(5),
                            then_bb: BlockId(1),
                            then_args: vec![],
                            else_bb: BlockId(2),
                            else_args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(1),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(6), Ty::I32)],
                                op: Op::IntBin {
                                    op: IntBinOp::UDiv,
                                    lhs: ValId(0),
                                    rhs: ValId(1),
                                },
                            },
                            Inst {
                                results: vec![(ValId(7), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![],
                                op: Op::Store {
                                    addr: ValId(7),
                                    offset: 0,
                                    val: ValId(6),
                                    flags: MemFlags::natural(),
                                },
                            },
                        ],
                        term: Term::Jump {
                            target: BlockId(2),
                            args: vec![],
                        },
                    },
                    Block {
                        id: BlockId(2),
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![
                            Inst {
                                results: vec![(ValId(8), Ty::Ptr)],
                                op: Op::StackAddr(SlotId(0)),
                            },
                            Inst {
                                results: vec![(ValId(9), Ty::I32)],
                                op: Op::Load {
                                    addr: ValId(8),
                                    offset: 0,
                                    ty: Ty::I32,
                                    flags: MemFlags::natural(),
                                },
                            },
                        ],
                        term: Term::Return {
                            vals: vec![ValId(9)],
                        },
                    },
                ],
            },
            // fn3: read_before_init() -> i32  (reads zero-init slot before its single store of 77)
            Function {
                id: FuncId(3),
                name: "read_before_init".to_owned(),
                sig: Sig {
                    params: vec![],
                    rets: vec![Ty::I32],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![StackSlot {
                    id: SlotId(0),
                    size: 4,
                    align: 4,
                    kind: SlotKind::Local,
                }],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(0), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(0)),
                        },
                        Inst {
                            results: vec![(ValId(1), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(0),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::I32)],
                            op: Op::Const(Constant::I32(77)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(0),
                                offset: 0,
                                val: ValId(2),
                                flags: MemFlags::natural(),
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                }],
            },
        ],
        entries: vec![
            Entry {
                name: "clamp_mod_one_sided".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "choose_two_sided".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "safe_div_guarded".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "read_before_init".to_owned(),
                func: FuncId(3),
                kind: EntryKind::Export,
            },
        ],
    };

    let validated = radix_lir::validate(&prog).expect("valid diamond_select_suite");
    let mut host = NoopHost;

    // Verify optimizer structurally converted fn0 & fn1 to branchless Op::Select, while keeping
    // the branch on fn2 (trapping UDiv).
    let opt0 = isa_core::regalloc::optimize_function_lir(&prog.functions[0]);
    assert_eq!(
        opt0.blocks.len(),
        1,
        "fn0 one-sided diamond should merge into 1 block"
    );
    assert!(
        opt0.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::Select { .. })),
        "fn0 should contain Op::Select"
    );
    let opt1 = isa_core::regalloc::optimize_function_lir(&prog.functions[1]);
    assert_eq!(
        opt1.blocks.len(),
        1,
        "fn1 two-sided diamond should merge into 1 block"
    );
    assert!(
        opt1.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::Select { .. })),
        "fn1 should contain Op::Select"
    );
    let opt2 = isa_core::regalloc::optimize_function_lir(&prog.functions[2]);
    assert!(
        opt2.blocks.len() >= 3,
        "fn2 trapping UDiv diamond must NOT be if-converted"
    );

    let mut checks = String::new();
    for x in [0u32, 999_999, 1_000_000, 1_543_210, u32::MAX] {
        let Outcome::Returned(res) =
            oracle_run(&validated, FuncId(0), &[Scalar::I32(x as i32)], &mut host).unwrap()
        else {
            panic!("clamp_mod_one_sided trapped");
        };
        let Scalar::I32(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (clamp_mod_one_sided({x}u) != {}u) return 1;\n",
            exp as u32
        ));
    }
    for (x, y) in [(-10i32, 5), (5, 5), (20, 3), (i32::MIN, i32::MAX)] {
        let Outcome::Returned(res) = oracle_run(
            &validated,
            FuncId(1),
            &[Scalar::I32(x), Scalar::I32(y)],
            &mut host,
        )
        .unwrap() else {
            panic!("choose_two_sided trapped");
        };
        let Scalar::I32(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (choose_two_sided({x}, {y}) != {exp}) return 2;\n"
        ));
    }
    for (x, d) in [(42u32, 0u32), (42, 6), (100, 7)] {
        let Outcome::Returned(res) = oracle_run(
            &validated,
            FuncId(2),
            &[Scalar::I32(x as i32), Scalar::I32(d as i32)],
            &mut host,
        )
        .unwrap() else {
            panic!("safe_div_guarded trapped for ({x}, {d})");
        };
        let Scalar::I32(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (safe_div_guarded({x}u, {d}u) != {}u) return 3;\n",
            exp as u32
        ));
    }
    let Outcome::Returned(res3) = oracle_run(&validated, FuncId(3), &[], &mut host).unwrap() else {
        panic!("read_before_init trapped");
    };
    let Scalar::I32(exp3) = res3[0] else {
        unreachable!()
    };
    assert_eq!(exp3, 0);
    checks.push_str("    if (read_before_init() != 0) return 4;\n");

    let harness = format!(
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
         extern uint32_t clamp_mod_one_sided(uint32_t);\n\
         extern int32_t choose_two_sided(int32_t, int32_t);\n\
         extern uint32_t safe_div_guarded(uint32_t, uint32_t);\n\
         extern int32_t read_before_init(void);\n\
         int main(void) {{\n{checks}    puts(\"DIAMOND_OK\");\n    return 0;\n}}\n"
    );
    assert_eq!(compile_link_run(&prog, &harness), "DIAMOND_OK\n");
}

#[test]
fn differential_loop_rotation_unrolling_and_bounded_mod_add_guards() {
    // Helper to build a fib_mod-shaped counted u32 loop with configurable initial (a0, b0, m).
    let make_mod_loop = |id: u32, name: &str, a0: u32, b0: u32, m: u32| -> Function {
        Function {
            id: FuncId(id),
            name: name.to_owned(),
            sig: Sig {
                params: vec![Ty::I32],
                rets: vec![Ty::I32],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![
                StackSlot {
                    id: SlotId(0),
                    size: 4,
                    align: 4,
                    kind: SlotKind::Local,
                }, // a
                StackSlot {
                    id: SlotId(1),
                    size: 4,
                    align: 4,
                    kind: SlotKind::Local,
                }, // b
                StackSlot {
                    id: SlotId(2),
                    size: 4,
                    align: 4,
                    kind: SlotKind::Local,
                }, // i
                StackSlot {
                    id: SlotId(3),
                    size: 4,
                    align: 4,
                    kind: SlotKind::Local,
                }, // wrapped
            ],
            blocks: vec![
                Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I32)], // n
                    insts: vec![
                        Inst {
                            results: vec![(ValId(1), Ty::I32)],
                            op: Op::Const(Constant::I32(a0 as i32)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(0)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(2),
                                offset: 0,
                                val: ValId(1),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(3), Ty::I32)],
                            op: Op::Const(Constant::I32(b0 as i32)),
                        },
                        Inst {
                            results: vec![(ValId(4), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(1)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(4),
                                offset: 0,
                                val: ValId(3),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(5), Ty::I32)],
                            op: Op::Const(Constant::I32(0)),
                        },
                        Inst {
                            results: vec![(ValId(6), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(2)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(6),
                                offset: 0,
                                val: ValId(5),
                                flags: MemFlags::natural(),
                            },
                        },
                    ],
                    term: Term::Jump {
                        target: BlockId(1),
                        args: vec![],
                    },
                },
                Block {
                    id: BlockId(1),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(7), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(2)),
                        },
                        Inst {
                            results: vec![(ValId(8), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(7),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(9), Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::ULt,
                                lhs: ValId(8),
                                rhs: ValId(0),
                            },
                        },
                    ],
                    term: Term::Branch {
                        cond: ValId(9),
                        then_bb: BlockId(2),
                        then_args: vec![],
                        else_bb: BlockId(5),
                        else_args: vec![],
                    },
                },
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(10), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(0)),
                        },
                        Inst {
                            results: vec![(ValId(11), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(10),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(12), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(1)),
                        },
                        Inst {
                            results: vec![(ValId(13), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(12),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(14), Ty::I32)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(11),
                                rhs: ValId(13),
                            },
                        },
                        Inst {
                            results: vec![(ValId(15), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(3)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(15),
                                offset: 0,
                                val: ValId(14),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(16), Ty::I32)],
                            op: Op::Const(Constant::I32(m as i32)),
                        },
                        Inst {
                            results: vec![(ValId(17), Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::UGe,
                                lhs: ValId(14),
                                rhs: ValId(16),
                            },
                        },
                    ],
                    term: Term::Branch {
                        cond: ValId(17),
                        then_bb: BlockId(3),
                        then_args: vec![],
                        else_bb: BlockId(4),
                        else_args: vec![],
                    },
                },
                Block {
                    id: BlockId(3),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(18), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(3)),
                        },
                        Inst {
                            results: vec![(ValId(19), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(18),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(20), Ty::I32)],
                            op: Op::Const(Constant::I32(m as i32)),
                        },
                        Inst {
                            results: vec![(ValId(21), Ty::I32)],
                            op: Op::IntBin {
                                op: IntBinOp::Sub,
                                lhs: ValId(19),
                                rhs: ValId(20),
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(18),
                                offset: 0,
                                val: ValId(21),
                                flags: MemFlags::natural(),
                            },
                        },
                    ],
                    term: Term::Jump {
                        target: BlockId(4),
                        args: vec![],
                    },
                },
                Block {
                    id: BlockId(4),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(22), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(1)),
                        },
                        Inst {
                            results: vec![(ValId(23), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(22),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(24), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(0)),
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(24),
                                offset: 0,
                                val: ValId(23),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(25), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(3)),
                        },
                        Inst {
                            results: vec![(ValId(26), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(25),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(22),
                                offset: 0,
                                val: ValId(26),
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(27), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(2)),
                        },
                        Inst {
                            results: vec![(ValId(28), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(27),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(29), Ty::I32)],
                            op: Op::Const(Constant::I32(1)),
                        },
                        Inst {
                            results: vec![(ValId(30), Ty::I32)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(28),
                                rhs: ValId(29),
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: ValId(27),
                                offset: 0,
                                val: ValId(30),
                                flags: MemFlags::natural(),
                            },
                        },
                    ],
                    term: Term::Jump {
                        target: BlockId(1),
                        args: vec![],
                    },
                },
                Block {
                    id: BlockId(5),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(31), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(0)),
                        },
                        Inst {
                            results: vec![(ValId(32), Ty::I32)],
                            op: Op::Load {
                                addr: ValId(31),
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::natural(),
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(32)],
                    },
                },
            ],
        }
    };

    // fn3: sum_range(start: u32, end: u32) -> u32 (uses IV inside body; tests near-u32::MAX bounds!)
    let sum_range_fn = Function {
        id: FuncId(3),
        name: "sum_range".to_owned(),
        sig: Sig {
            params: vec![Ty::I32, Ty::I32],
            rets: vec![Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![
            StackSlot {
                id: SlotId(0),
                size: 4,
                align: 4,
                kind: SlotKind::Local,
            }, // i
            StackSlot {
                id: SlotId(1),
                size: 4,
                align: 4,
                kind: SlotKind::Local,
            }, // sum
        ],
        blocks: vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I32), (ValId(1), Ty::I32)],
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
                        results: vec![(ValId(3), Ty::I32)],
                        op: Op::Const(Constant::I32(0)),
                    },
                    Inst {
                        results: vec![(ValId(4), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(1)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(4),
                            offset: 0,
                            val: ValId(3),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![],
                },
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(5), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![(ValId(6), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(5),
                            offset: 0,
                            ty: Ty::I32,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(7), Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::ULt,
                            lhs: ValId(6),
                            rhs: ValId(1),
                        },
                    },
                ],
                term: Term::Branch {
                    cond: ValId(7),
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
                        results: vec![(ValId(8), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![(ValId(9), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(8),
                            offset: 0,
                            ty: Ty::I32,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(10), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(1)),
                    },
                    Inst {
                        results: vec![(ValId(11), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(10),
                            offset: 0,
                            ty: Ty::I32,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(12), Ty::I32)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(11),
                            rhs: ValId(9),
                        },
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(10),
                            offset: 0,
                            val: ValId(12),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(13), Ty::I32)],
                        op: Op::Const(Constant::I32(1)),
                    },
                    Inst {
                        results: vec![(ValId(14), Ty::I32)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(9),
                            rhs: ValId(13),
                        },
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(8),
                            offset: 0,
                            val: ValId(14),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![],
                },
            },
            Block {
                id: BlockId(3),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(15), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(1)),
                    },
                    Inst {
                        results: vec![(ValId(16), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(15),
                            offset: 0,
                            ty: Ty::I32,
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(16)],
                },
            },
        ],
    };

    // fn4: aliased_load_block_arg(x: i32) -> i32
    // Loads a promoted local slot and passes the aliased load directly as a Jump block arg
    // (guards against eager `unwrap_or(plan.val_locs[src])` panic when `src` is in `slot_load_alias`).
    let aliased_block_arg_fn = Function {
        id: FuncId(4),
        name: "aliased_load_block_arg".to_owned(),
        sig: Sig {
            params: vec![Ty::I32],
            rets: vec![Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![StackSlot {
            id: SlotId(0),
            size: 4,
            align: 4,
            kind: SlotKind::Local,
        }],
        blocks: vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I32)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(1), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(2), Ty::I32)],
                        op: Op::Const(Constant::I32(0)),
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::SGt,
                            lhs: ValId(0),
                            rhs: ValId(2),
                        },
                    },
                ],
                term: Term::Branch {
                    cond: ValId(3),
                    then_bb: BlockId(1),
                    then_args: vec![],
                    else_bb: BlockId(2),
                    else_args: vec![],
                },
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(4), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![(ValId(5), Ty::I32)],
                        op: Op::Const(Constant::I32(10)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(4),
                            offset: 0,
                            val: ValId(5),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Jump {
                    target: BlockId(2),
                    args: vec![],
                },
            },
            Block {
                id: BlockId(2),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(6), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![(ValId(7), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(6),
                            offset: 0,
                            ty: Ty::I32,
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Jump {
                    target: BlockId(3),
                    args: vec![ValId(7)],
                },
            },
            Block {
                id: BlockId(3),
                hint: BlockHint::Normal,
                params: vec![(ValId(8), Ty::I32)],
                insts: vec![],
                term: Term::Return {
                    vals: vec![ValId(8)],
                },
            },
        ],
    };

    let prog = Program {
        name: "loop_mod_add_suite".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![
            // fn0: bounded (0 < M <= 2^31, a0 < M, b0 < M) -> MUST trigger UAddOvf rewrite
            make_mod_loop(0, "fib_bounded", 0, 1, 1_000_000),
            // fn1: unbounded initial value (a0 = 1_500_000 >= M) -> MUST NOT trigger UAddOvf rewrite
            make_mod_loop(1, "fib_unbounded_init", 1_500_000, 1, 1_000_000),
            // fn2: modulus > 2^31 (M = 0x8000_0001) -> MUST NOT trigger UAddOvf rewrite
            make_mod_loop(2, "fib_large_mod", 0x7FFF_FFFE, 0x7FFF_FFFF, 0x8000_0001),
            // fn3: counted loop using IV inside body, tested up to u32::MAX
            sum_range_fn,
            // fn4: aliased promoted-slot load passed directly as Jump block arg
            aliased_block_arg_fn,
        ],
        entries: vec![
            Entry {
                name: "fib_bounded".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "fib_unbounded_init".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "fib_large_mod".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "sum_range".to_owned(),
                func: FuncId(3),
                kind: EntryKind::Export,
            },
            Entry {
                name: "aliased_load_block_arg".to_owned(),
                func: FuncId(4),
                kind: EntryKind::Export,
            },
        ],
    };

    // Structural verification + validate optimized LIR itself!
    let opt_funcs: Vec<Function> = prog
        .functions
        .iter()
        .map(isa_core::regalloc::optimize_function_lir)
        .collect();
    let opt_prog = Program {
        name: prog.name.clone(),
        data: vec![],
        imports: vec![],
        functions: opt_funcs.clone(),
        entries: prog.entries.clone(),
    };
    radix_lir::validate(&opt_prog).expect("optimized LIR must remain strictly valid schema-1 LIR");

    let has_uadd_ovf = |f: &Function| {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i.op,
                    Op::IntBinOvf {
                        op: IntOvfOp::UAddOvf,
                        ..
                    }
                )
            })
        })
    };
    assert!(
        has_uadd_ovf(&opt_funcs[0]),
        "fn0 bounded loop must rewrite to UAddOvf"
    );
    assert!(
        !has_uadd_ovf(&opt_funcs[1]),
        "fn1 unbounded init must NOT rewrite to UAddOvf"
    );
    assert!(
        !has_uadd_ovf(&opt_funcs[2]),
        "fn2 M > 2^31 must NOT rewrite to UAddOvf"
    );

    let validated = radix_lir::validate(&prog).expect("valid loop_mod_add_suite");
    let mut host = NoopHost;
    let mut checks = String::new();

    for (fid, cname) in [
        (FuncId(0), "fib_bounded"),
        (FuncId(1), "fib_unbounded_init"),
        (FuncId(2), "fib_large_mod"),
    ] {
        for n in [0u32, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 30] {
            let Outcome::Returned(res) =
                oracle_run(&validated, fid, &[Scalar::I32(n as i32)], &mut host).unwrap()
            else {
                panic!("{cname}({n}) trapped");
            };
            let Scalar::I32(exp) = res[0] else {
                unreachable!()
            };
            checks.push_str(&format!(
                "    if ({cname}({n}u) != {}u) return {};\n",
                exp as u32,
                fid.0 + 1
            ));
        }
    }

    for (start, end) in [
        (0u32, 0u32),
        (5, 3),
        (0, 1),
        (0, 3),
        (0, 4),
        (0, 9),
        (10, 25),
        (u32::MAX - 7, u32::MAX),
        (u32::MAX - 3, u32::MAX),
        (u32::MAX - 4, u32::MAX),
    ] {
        let Outcome::Returned(res) = oracle_run(
            &validated,
            FuncId(3),
            &[Scalar::I32(start as i32), Scalar::I32(end as i32)],
            &mut host,
        )
        .unwrap() else {
            panic!("sum_range({start}, {end}) trapped");
        };
        let Scalar::I32(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (sum_range({start}u, {end}u) != {}u) return 4;\n",
            exp as u32
        ));
    }

    for x in [-5i32, 0, 7] {
        let Outcome::Returned(res) =
            oracle_run(&validated, FuncId(4), &[Scalar::I32(x)], &mut host).unwrap()
        else {
            panic!("aliased_load_block_arg({x}) trapped");
        };
        let Scalar::I32(exp) = res[0] else {
            unreachable!()
        };
        checks.push_str(&format!(
            "    if (aliased_load_block_arg({x}) != {exp}) return 5;\n"
        ));
    }

    let harness = format!(
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n\
         void __faber_rt_v1_trap_kind_site(void *arena, int32_t k, uint32_t s) {{ (void)arena; (void)s; exit(100 + k); }}\n\
         extern uint32_t fib_bounded(uint32_t);\n\
         extern uint32_t fib_unbounded_init(uint32_t);\n\
         extern uint32_t fib_large_mod(uint32_t);\n\
         extern uint32_t sum_range(uint32_t, uint32_t);\n\
         extern int32_t aliased_load_block_arg(int32_t);\n\
         int main(void) {{\n{checks}    puts(\"LOOP_MOD_ADD_OK\");\n    return 0;\n}}\n"
    );
    assert_eq!(compile_link_run(&prog, &harness), "LOOP_MOD_ADD_OK\n");
}
