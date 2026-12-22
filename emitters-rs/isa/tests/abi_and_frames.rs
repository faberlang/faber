//! ABI & frame conformance tests for mixed int/FP stack-spilled args,
//! hidden out-parameters, large stack frames (>4 KB, >64 KB, 1 MiB), live C interop,
//! authored `(section "...")` refusal, and entry adapter contracts.

use faber_emit_isa::document::{TargetArch, compile_for_target};
use isa_aarch64::OptLevel;
use radix_lir::semantics::Scalar;
use radix_lir::{
    AlignFact, Block, BlockHint, BlockId, CallConv, Constant, ConvertOp, DataId, DataObject, Entry,
    EntryKind, FuncId, Function, Import, ImportId, Inst, IntBinOp, MemFlags, Op, Program, Sig,
    SlotId, SlotKind, StackSlot, Term, Ty, ValId,
};
use radix_lir_oracle::{NoopHost, Outcome, run as oracle_run};
use std::fs;
use std::process::Command;

fn mem_flags() -> MemFlags {
    MemFlags {
        align: AlignFact::Natural,
        volatile: false,
    }
}

fn compile_link_run_with_opt(program: &Program, c_harness: &str, opt: OptLevel) -> String {
    let sexp = radix_lir::sexp::format_section(program);
    let arch = TargetArch::host_default();
    let (_prog, compiled) =
        compile_for_target(&sexp, arch, opt).expect("compile LIR for host target");

    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("prog.o");
    let c_path = dir.path().join("harness.c");
    let bin_path = dir.path().join("runner");
    fs::write(&obj_path, &compiled.obj_bytes).expect("write .o");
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

fn compile_link_run_both_opts(program: &Program, c_harness: &str) -> String {
    let basic = compile_link_run_with_opt(program, c_harness, OptLevel::Basic);
    let none = compile_link_run_with_opt(program, c_harness, OptLevel::None);
    assert_eq!(basic, none, "OptLevel::Basic diverged from OptLevel::None");
    basic
}

/// 23 mixed parameters spanning GPR overflow (interleaved with FP regs) and FP overflow:
/// - `g0..g7`: i64, i32, i16, i8, ptr, i64, i32, i16
/// - `s_g8`: i8 (spilled GPR #9, before FP args!)
/// - `f0..f7`: f64, f32, f64, f32, f64, f32, f64, f32
/// - `s_f8`: f32 (spilled FP #9)
/// - `s_g9`: i16 (spilled GPR #10)
/// - `s_f9`: f64 (spilled FP #10)
/// - `s_g10`: i8 (spilled GPR #11)
/// - `s_g11`: i32 (spilled GPR #12)
/// - `s_ptr`: ptr (spilled GPR #13)
/// - `s_g12`: i64 (spilled GPR #14)
fn mixed_23_params() -> Vec<Ty> {
    vec![
        Ty::I64,
        Ty::I32,
        Ty::I16,
        Ty::I8,
        Ty::Ptr,
        Ty::I64,
        Ty::I32,
        Ty::I16,
        Ty::I8,
        Ty::F64,
        Ty::F32,
        Ty::F64,
        Ty::F32,
        Ty::F64,
        Ty::F32,
        Ty::F64,
        Ty::F32,
        Ty::F32,
        Ty::I16,
        Ty::F64,
        Ty::I8,
        Ty::I32,
        Ty::Ptr,
        Ty::I64,
    ]
}

fn build_mixed_checksum_func(id: FuncId, name: &str, cc: CallConv, two_ret: bool) -> Function {
    let params = mixed_23_params();
    let rets = if two_ret {
        vec![Ty::I64, Ty::I32]
    } else {
        vec![Ty::I64]
    };
    let mut bb_params = Vec::with_capacity(params.len());
    for (i, &ty) in params.iter().enumerate() {
        bb_params.push((ValId(i as u32), ty));
    }

    let mut next_v = params.len() as u32;
    let mut fresh = || {
        let v = ValId(next_v);
        next_v += 1;
        v
    };
    let mut insts = Vec::new();
    let mut acc = {
        let v = fresh();
        insts.push(Inst {
            results: vec![(v, Ty::I64)],
            op: Op::Const(Constant::I64(0)),
        });
        v
    };

    for (i, &ty) in params.iter().enumerate() {
        let src = ValId(i as u32);
        let as_i64 = match ty {
            Ty::I64 => src,
            Ty::I8 | Ty::I16 | Ty::I32 => {
                let v = fresh();
                insts.push(Inst {
                    results: vec![(v, Ty::I64)],
                    op: Op::Convert {
                        op: ConvertOp::ZExt,
                        src,
                        dst: Ty::I64,
                    },
                });
                v
            }
            Ty::Ptr => {
                let v = fresh();
                insts.push(Inst {
                    results: vec![(v, Ty::I64)],
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src,
                        dst: Ty::I64,
                    },
                });
                v
            }
            Ty::F32 => {
                let v32 = fresh();
                insts.push(Inst {
                    results: vec![(v32, Ty::I32)],
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src,
                        dst: Ty::I32,
                    },
                });
                let v64 = fresh();
                insts.push(Inst {
                    results: vec![(v64, Ty::I64)],
                    op: Op::Convert {
                        op: ConvertOp::ZExt,
                        src: v32,
                        dst: Ty::I64,
                    },
                });
                v64
            }
            Ty::F64 => {
                let v = fresh();
                insts.push(Inst {
                    results: vec![(v, Ty::I64)],
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src,
                        dst: Ty::I64,
                    },
                });
                v
            }
            _ => unreachable!(),
        };

        let weight = fresh();
        insts.push(Inst {
            results: vec![(weight, Ty::I64)],
            op: Op::Const(Constant::I64((i as i64) + 1)),
        });
        let term = fresh();
        insts.push(Inst {
            results: vec![(term, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Mul,
                lhs: as_i64,
                rhs: weight,
            },
        });
        let next_acc = fresh();
        insts.push(Inst {
            results: vec![(next_acc, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Add,
                lhs: acc,
                rhs: term,
            },
        });
        acc = next_acc;
    }

    let term = if two_ret {
        let tag = fresh();
        insts.push(Inst {
            results: vec![(tag, Ty::I32)],
            op: Op::Const(Constant::I32(0x5A5A)),
        });
        Term::Return {
            vals: vec![acc, tag],
        }
    } else {
        Term::Return { vals: vec![acc] }
    };

    Function {
        id,
        name: name.to_owned(),
        sig: Sig { params, rets, cc },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: bb_params,
            insts,
            term,
        }],
    }
}

fn mixed_23_sample_scalars() -> Vec<Scalar> {
    vec![
        Scalar::I64(101),
        Scalar::I32(202),
        Scalar::I16(0x1234),
        Scalar::I8(0x5A),
        Scalar::Ptr(0x1000_2000),
        Scalar::I64(606),
        Scalar::I32(707),
        Scalar::I16(0x3456),
        Scalar::I8(0x7E),
        Scalar::F64(1.25),
        Scalar::F32(2.5),
        Scalar::F64(3.75),
        Scalar::F32(4.125),
        Scalar::F64(5.5),
        Scalar::F32(6.25),
        Scalar::F64(7.875),
        Scalar::F32(8.5),
        Scalar::F32(9.75),
        Scalar::I16(0x2B4D),
        Scalar::F64(10.625),
        Scalar::I8(0x3C),
        Scalar::I32(0x1357_2468),
        Scalar::Ptr(0xDEAD_BEEF_0010),
        Scalar::I64(0x0102_0304_0506_0708),
    ]
}

fn scalar_const(s: Scalar) -> Constant {
    match s {
        Scalar::I8(v) => Constant::I8(v),
        Scalar::I16(v) => Constant::I16(v),
        Scalar::I32(v) => Constant::I32(v),
        Scalar::I64(v) => Constant::I64(v),
        Scalar::F32(v) => Constant::F32(v),
        Scalar::F64(v) => Constant::F64(v),
        Scalar::Ptr(v) => Constant::I64(v as i64),
        _ => unreachable!(),
    }
}

fn emit_sample_arg_vals(insts: &mut Vec<Inst>, next_v: &mut u32) -> Vec<ValId> {
    let samples = mixed_23_sample_scalars();
    let mut args = Vec::with_capacity(samples.len());
    for s in samples {
        let v = ValId(*next_v);
        *next_v += 1;
        if let Scalar::Ptr(_) = s {
            let vi = v;
            insts.push(Inst {
                results: vec![(vi, Ty::I64)],
                op: Op::Const(scalar_const(s)),
            });
            let vp = ValId(*next_v);
            *next_v += 1;
            insts.push(Inst {
                results: vec![(vp, Ty::Ptr)],
                op: Op::Convert {
                    op: ConvertOp::Bitcast,
                    src: vi,
                    dst: Ty::Ptr,
                },
            });
            args.push(vp);
        } else {
            let c = scalar_const(s);
            insts.push(Inst {
                results: vec![(v, c.ty())],
                op: Op::Const(c),
            });
            args.push(v);
        }
    }
    args
}

#[test]
fn differential_mixed_int_fp_stack_args_and_c_interop() {
    let callee_fast =
        build_mixed_checksum_func(FuncId(0), "callee_fast", CallConv::FaberFast, true);
    let callee_c = build_mixed_checksum_func(FuncId(1), "callee_c", CallConv::PlatformC, false);

    // Caller 1: direct `Op::Call` to `callee_fast` (2 returns!).
    let mut next_v = 0u32;
    let mut insts1 = Vec::new();
    let args1 = emit_sample_arg_vals(&mut insts1, &mut next_v);
    let r_sum1 = ValId(next_v);
    next_v += 1;
    let r_tag1 = ValId(next_v);
    insts1.push(Inst {
        results: vec![(r_sum1, Ty::I64), (r_tag1, Ty::I32)],
        op: Op::Call {
            func: FuncId(0),
            args: args1,
        },
    });
    let caller_direct = Function {
        id: FuncId(2),
        name: "caller_direct".to_owned(),
        sig: Sig {
            params: vec![],
            rets: vec![Ty::I64, Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![],
            insts: insts1,
            term: Term::Return {
                vals: vec![r_sum1, r_tag1],
            },
        }],
    };

    // Caller 2: `Op::CallImport` to C-compiled `c_mixed_checksum` (PlatformC).
    let mut next_v = 0u32;
    let mut insts2 = Vec::new();
    let args2 = emit_sample_arg_vals(&mut insts2, &mut next_v);
    let r_sum2 = ValId(next_v);
    insts2.push(Inst {
        results: vec![(r_sum2, Ty::I64)],
        op: Op::CallImport {
            import: ImportId(0),
            args: args2,
        },
    });
    let caller_import = Function {
        id: FuncId(3),
        name: "caller_import".to_owned(),
        sig: Sig {
            params: vec![],
            rets: vec![Ty::I64],
            cc: CallConv::PlatformC,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![],
            insts: insts2,
            term: Term::Return { vals: vec![r_sum2] },
        }],
    };

    // Caller 3: `Op::CallIndirect` to supplied C/ISA function pointer.
    let mut next_v = 1u32;
    let mut insts3 = Vec::new();
    let args3 = emit_sample_arg_vals(&mut insts3, &mut next_v);
    let r_sum3 = ValId(next_v);
    insts3.push(Inst {
        results: vec![(r_sum3, Ty::I64)],
        op: Op::CallIndirect {
            callee: ValId(0),
            sig: Sig {
                params: mixed_23_params(),
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
            args: args3,
        },
    });
    let caller_indirect = Function {
        id: FuncId(4),
        name: "caller_indirect".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr],
            rets: vec![Ty::I64],
            cc: CallConv::PlatformC,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::Ptr)],
            insts: insts3,
            term: Term::Return { vals: vec![r_sum3] },
        }],
    };

    let program = Program {
        name: "mixed_24_abi".to_owned(),
        data: vec![],
        imports: vec![Import {
            id: ImportId(0),
            name: "c_mixed_checksum".to_owned(),
            sig: Sig {
                params: mixed_23_params(),
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
        }],
        functions: vec![
            callee_fast,
            callee_c,
            caller_direct,
            caller_import,
            caller_indirect,
        ],
        entries: vec![
            Entry {
                name: "callee_fast".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "callee_c".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "caller_direct".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "caller_import".to_owned(),
                func: FuncId(3),
                kind: EntryKind::Export,
            },
            Entry {
                name: "caller_indirect".to_owned(),
                func: FuncId(4),
                kind: EntryKind::Export,
            },
        ],
    };

    let validated = radix_lir::validate(&program).expect("valid mixed_24_abi");
    let mut host = NoopHost;
    let Outcome::Returned(oracle_vals) =
        oracle_run(&validated, FuncId(2), &[], &mut host).expect("oracle")
    else {
        panic!("oracle trapped");
    };
    let Scalar::I64(expected_sum) = oracle_vals[0] else {
        unreachable!()
    };
    assert_eq!(oracle_vals[1], Scalar::I32(0x5A5A));

    let c_harness = format!(
        r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {{ int64_t sum; int32_t tag; }} Pair;
typedef int64_t (*MixedFn)(
    int64_t g0, int32_t g1, uint16_t g2, uint8_t g3, void *g4, int64_t g5, int32_t g6, uint16_t g7,
    uint8_t s_g8,
    double f0, float f1, double f2, float f3, double f4, float f5, double f6, float f7,
    float s_f8, uint16_t s_g9, double s_f9, uint8_t s_g10, int32_t s_g11, void *s_ptr, int64_t s_g12
);

extern Pair callee_fast(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);
extern int64_t callee_c(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);
extern Pair caller_direct(void);
extern int64_t caller_import(void);
extern int64_t caller_indirect(MixedFn fn);

static uint64_t f32_bits(float v) {{ uint32_t b; memcpy(&b, &v, 4); return (uint64_t)b; }}
static uint64_t f64_bits(double v) {{ uint64_t b; memcpy(&b, &v, 8); return b; }}

int64_t c_mixed_checksum(
    int64_t g0, int32_t g1, uint16_t g2, uint8_t g3, void *g4, int64_t g5, int32_t g6, uint16_t g7,
    uint8_t s_g8,
    double f0, float f1, double f2, float f3, double f4, float f5, double f6, float f7,
    float s_f8, uint16_t s_g9, double s_f9, uint8_t s_g10, int32_t s_g11, void *s_ptr, int64_t s_g12
) {{
    uint64_t vals[24] = {{
        (uint64_t)g0, (uint64_t)(uint32_t)g1, (uint64_t)g2, (uint64_t)g3, (uint64_t)(uintptr_t)g4,
        (uint64_t)g5, (uint64_t)(uint32_t)g6, (uint64_t)g7, (uint64_t)s_g8,
        f64_bits(f0), f32_bits(f1), f64_bits(f2), f32_bits(f3),
        f64_bits(f4), f32_bits(f5), f64_bits(f6), f32_bits(f7),
        f32_bits(s_f8), (uint64_t)s_g9, f64_bits(s_f9), (uint64_t)s_g10,
        (uint64_t)(uint32_t)s_g11, (uint64_t)(uintptr_t)s_ptr, (uint64_t)s_g12
    }};
    uint64_t acc = 0;
    for (int i = 0; i < 24; i++) acc += vals[i] * (uint64_t)(i + 1);
    return (int64_t)acc;
}}

int main(void) {{
    int64_t exp = {expected_sum}LL;
    Pair pd = caller_direct();
    int64_t pi = caller_import();
    int64_t pind_c = caller_indirect(c_mixed_checksum);
    int64_t pind_isa = caller_indirect(callee_c);
    Pair pc_fast = callee_fast(
        101, 202, 0x1234, 0x5A, (void*)0x10002000ULL, 606, 707, 0x3456, 0x7E,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 0x2B4D, 10.625, 0x3C, 0x13572468, (void*)0xDEADBEEF0010ULL, 0x0102030405060708LL
    );
    int64_t pc_c = callee_c(
        101, 202, 0x1234, 0x5A, (void*)0x10002000ULL, 606, 707, 0x3456, 0x7E,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 0x2B4D, 10.625, 0x3C, 0x13572468, (void*)0xDEADBEEF0010ULL, 0x0102030405060708LL
    );
    if (pd.sum != exp || pd.tag != 0x5A5A) {{ fprintf(stderr, "direct fail %lld %d\n", (long long)pd.sum, pd.tag); return 1; }}
    if (pi != exp) {{ fprintf(stderr, "import fail %lld exp %lld\n", (long long)pi, (long long)exp); return 2; }}
    if (pind_c != exp) {{ fprintf(stderr, "indirect_c fail %lld exp %lld\n", (long long)pind_c, (long long)exp); return 3; }}
    if (pind_isa != exp) {{ fprintf(stderr, "indirect_isa fail %lld exp %lld\n", (long long)pind_isa, (long long)exp); return 4; }}
    if (pc_fast.sum != exp || pc_fast.tag != 0x5A5A) {{ fprintf(stderr, "c_to_fast fail %lld %d\n", (long long)pc_fast.sum, pc_fast.tag); return 5; }}
    if (pc_c != exp) {{ fprintf(stderr, "c_to_c fail %lld exp %lld\n", (long long)pc_c, (long long)exp); return 6; }}
    puts("MIXED_ABI_OK");
    return 0;
}}
"#
    );

    let out = compile_link_run_both_opts(&program, &c_harness);
    assert_eq!(out, "MIXED_ABI_OK\n");
}

#[test]
fn hidden_out_param_with_arena_and_err_ptr() {
    // 11 params: arena(ptr), out(ptr/OutParam), err_out(ptr), a..h (8 i64/f64) -> (i64, i32)
    let callee_sig = Sig {
        params: vec![
            Ty::Ptr,
            Ty::Ptr,
            Ty::Ptr,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::I64,
            Ty::F64,
        ],
        rets: vec![Ty::I64, Ty::I32],
        cc: CallConv::FaberFast,
    };

    let callee = Function {
        id: FuncId(0),
        name: "fill_out_param".to_owned(),
        sig: callee_sig.clone(),
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: callee_sig
                .params
                .iter()
                .enumerate()
                .map(|(i, &ty)| (ValId(i as u32), ty))
                .collect(),
            insts: vec![
                Inst {
                    results: vec![(ValId(11), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(3),
                        rhs: ValId(4),
                    },
                },
                Inst {
                    results: vec![(ValId(12), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(5),
                        rhs: ValId(6),
                    },
                },
                Inst {
                    results: vec![(ValId(13), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(7),
                        rhs: ValId(8),
                    },
                },
                Inst {
                    results: vec![(ValId(14), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(11),
                        rhs: ValId(12),
                    },
                },
                Inst {
                    results: vec![(ValId(15), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(14),
                        rhs: ValId(13),
                    },
                },
                Inst {
                    results: vec![(ValId(16), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(15),
                        rhs: ValId(9),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(16),
                        flags: mem_flags(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 8,
                        val: ValId(10),
                        flags: mem_flags(),
                    },
                },
                Inst {
                    results: vec![(ValId(17), Ty::I32)],
                    op: Op::Const(Constant::I32(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(17),
                        flags: mem_flags(),
                    },
                },
                Inst {
                    results: vec![(ValId(18), Ty::I32)],
                    op: Op::Const(Constant::I32(7)),
                },
            ],
            term: Term::Return {
                vals: vec![ValId(16), ValId(18)],
            },
        }],
    };

    let caller = Function {
        id: FuncId(1),
        name: "call_with_out_param".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr],
            rets: vec![Ty::I64, Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![
            StackSlot {
                id: SlotId(0),
                size: 16,
                align: 8,
                kind: SlotKind::OutParam,
            },
            StackSlot {
                id: SlotId(1),
                size: 4,
                align: 4,
                kind: SlotKind::Local,
            },
        ],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::Ptr)],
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
                    results: vec![(ValId(3), Ty::I64)],
                    op: Op::Const(Constant::I64(10)),
                },
                Inst {
                    results: vec![(ValId(4), Ty::I64)],
                    op: Op::Const(Constant::I64(20)),
                },
                Inst {
                    results: vec![(ValId(5), Ty::I64)],
                    op: Op::Const(Constant::I64(30)),
                },
                Inst {
                    results: vec![(ValId(6), Ty::I64)],
                    op: Op::Const(Constant::I64(40)),
                },
                Inst {
                    results: vec![(ValId(7), Ty::I64)],
                    op: Op::Const(Constant::I64(50)),
                },
                Inst {
                    results: vec![(ValId(8), Ty::I64)],
                    op: Op::Const(Constant::I64(60)),
                },
                Inst {
                    results: vec![(ValId(9), Ty::I64)],
                    op: Op::Const(Constant::I64(70)),
                },
                Inst {
                    results: vec![(ValId(10), Ty::F64)],
                    op: Op::Const(Constant::F64(3.5)),
                },
                Inst {
                    results: vec![(ValId(11), Ty::I64), (ValId(12), Ty::I32)],
                    op: Op::Call {
                        func: FuncId(0),
                        args: vec![
                            ValId(0),
                            ValId(1),
                            ValId(2),
                            ValId(3),
                            ValId(4),
                            ValId(5),
                            ValId(6),
                            ValId(7),
                            ValId(8),
                            ValId(9),
                            ValId(10),
                        ],
                    },
                },
                Inst {
                    results: vec![(ValId(13), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I64,
                        flags: mem_flags(),
                    },
                },
                Inst {
                    results: vec![(ValId(14), Ty::F64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 8,
                        ty: Ty::F64,
                        flags: mem_flags(),
                    },
                },
                Inst {
                    results: vec![(ValId(15), Ty::I64)],
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src: ValId(14),
                        dst: Ty::I64,
                    },
                },
                Inst {
                    results: vec![(ValId(16), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(13),
                        rhs: ValId(15),
                    },
                },
                Inst {
                    results: vec![(ValId(17), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(16),
                        rhs: ValId(11),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(17), ValId(12)],
            },
        }],
    };

    let program = Program {
        name: "out_param_abi".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![callee, caller],
        entries: vec![Entry {
            name: "call_with_out_param".to_owned(),
            func: FuncId(1),
            kind: EntryKind::Export,
        }],
    };

    let validated = radix_lir::validate(&program).expect("valid out_param_abi");
    let mut host = NoopHost;
    let Outcome::Returned(oracle_vals) =
        oracle_run(&validated, FuncId(1), &[Scalar::Ptr(0)], &mut host).expect("oracle")
    else {
        panic!("oracle trapped");
    };
    let Scalar::I64(exp0) = oracle_vals[0] else {
        unreachable!()
    };
    let Scalar::I32(exp1) = oracle_vals[1] else {
        unreachable!()
    };

    let c_harness = format!(
        r#"#include <stdint.h>
#include <stdio.h>
typedef struct {{ int64_t a; int32_t b; }} Pair;
extern Pair call_with_out_param(void *arena);
int main(void) {{
    Pair p = call_with_out_param(NULL);
    if (p.a != {exp0}LL || p.b != {exp1}) {{
        fprintf(stderr, "FAIL got=(%lld,%d) exp=(%lld,%d)\n", (long long)p.a, p.b, (long long){exp0}LL, {exp1});
        return 1;
    }}
    puts("OUT_PARAM_OK");
    return 0;
}}
"#
    );
    let out = compile_link_run_both_opts(&program, &c_harness);
    assert_eq!(out, "OUT_PARAM_OK\n");
}

#[test]
fn large_stack_frames_4kb_64kb_1mib_with_sp_alignment_and_spilled_call() {
    let make_frame_fn = |id: FuncId, name: &str, size: u32| {
        let mid = (size / 2) as i32;
        let top = (size - 8) as i32;
        let zero_check = (size / 4) as i32;
        Function {
            id,
            name: name.to_owned(),
            sig: Sig {
                params: vec![Ty::I64],
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
            section: None,
            slots: vec![StackSlot {
                id: SlotId(0),
                size,
                align: 16,
                kind: SlotKind::Local,
            }],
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
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: mem_flags(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::Const(Constant::I64(0x1122_3344_5566_7788)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: mid,
                            val: ValId(2),
                            flags: mem_flags(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I64)],
                        op: Op::Const(Constant::I64(0x0102_0304_0506_0708)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: top,
                            val: ValId(3),
                            flags: mem_flags(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(4), Ty::I64)],
                        op: Op::CallImport {
                            import: ImportId(0),
                            args: vec![],
                        },
                    },
                    Inst {
                        results: vec![(ValId(5), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(1),
                            offset: 0,
                            ty: Ty::I64,
                            flags: mem_flags(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(6), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(1),
                            offset: mid,
                            ty: Ty::I64,
                            flags: mem_flags(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(7), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(1),
                            offset: top,
                            ty: Ty::I64,
                            flags: mem_flags(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(8), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(1),
                            offset: zero_check,
                            ty: Ty::I64,
                            flags: mem_flags(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(9), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(5),
                            rhs: ValId(6),
                        },
                    },
                    Inst {
                        results: vec![(ValId(10), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(9),
                            rhs: ValId(7),
                        },
                    },
                    Inst {
                        results: vec![(ValId(11), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(10),
                            rhs: ValId(8),
                        },
                    },
                    Inst {
                        results: vec![(ValId(12), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(11),
                            rhs: ValId(4),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(12)],
                },
            }],
        }
    };

    // Large frame (128 KB) combined with a 24-arg spilled call!
    let mixed_callee =
        build_mixed_checksum_func(FuncId(3), "mixed_callee", CallConv::PlatformC, false);
    let mut next_v = 1u32;
    let mut lf_insts = vec![Inst {
        results: vec![(ValId(next_v), Ty::Ptr)],
        op: Op::StackAddr(SlotId(0)),
    }];
    let slot_ptr = ValId(next_v);
    next_v += 1;
    lf_insts.push(Inst {
        results: vec![],
        op: Op::Store {
            addr: slot_ptr,
            offset: 131072 - 8,
            val: ValId(0),
            flags: mem_flags(),
        },
    });
    let args = emit_sample_arg_vals(&mut lf_insts, &mut next_v);
    let call_res = ValId(next_v);
    next_v += 1;
    lf_insts.push(Inst {
        results: vec![(call_res, Ty::I64)],
        op: Op::Call {
            func: FuncId(3),
            args,
        },
    });
    let reloaded = ValId(next_v);
    next_v += 1;
    lf_insts.push(Inst {
        results: vec![(reloaded, Ty::I64)],
        op: Op::Load {
            addr: slot_ptr,
            offset: 131072 - 8,
            ty: Ty::I64,
            flags: mem_flags(),
        },
    });
    let final_sum = ValId(next_v);
    lf_insts.push(Inst {
        results: vec![(final_sum, Ty::I64)],
        op: Op::IntBin {
            op: IntBinOp::Add,
            lhs: call_res,
            rhs: reloaded,
        },
    });
    let large_plus_spilled = Function {
        id: FuncId(4),
        name: "large_128k_plus_spilled_call".to_owned(),
        sig: Sig {
            params: vec![Ty::I64],
            rets: vec![Ty::I64],
            cc: CallConv::PlatformC,
        },
        section: None,
        slots: vec![StackSlot {
            id: SlotId(0),
            size: 131072,
            align: 16,
            kind: SlotKind::Local,
        }],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: lf_insts,
            term: Term::Return {
                vals: vec![final_sum],
            },
        }],
    };

    let program = Program {
        name: "large_frames".to_owned(),
        data: vec![],
        imports: vec![Import {
            id: ImportId(0),
            name: "check_sp_align".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
        }],
        functions: vec![
            make_frame_fn(FuncId(0), "frame_8k", 8192),
            make_frame_fn(FuncId(1), "frame_128k", 131072),
            make_frame_fn(FuncId(2), "frame_1m", 1024 * 1024),
            mixed_callee,
            large_plus_spilled,
        ],
        entries: vec![
            Entry {
                name: "frame_8k".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "frame_128k".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "frame_1m".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "large_128k_plus_spilled_call".to_owned(),
                func: FuncId(4),
                kind: EntryKind::Export,
            },
        ],
    };

    let validated = radix_lir::validate(&program).expect("valid large_frames");
    let mut host = NoopHost;
    let Outcome::Returned(oracle_spilled) =
        oracle_run(&validated, FuncId(4), &[Scalar::I64(999)], &mut host).expect("oracle")
    else {
        panic!("oracle trapped");
    };
    let Scalar::I64(exp_spilled) = oracle_spilled[0] else {
        unreachable!()
    };
    let exp_frame = 42i64
        .wrapping_add(0x1122_3344_5566_7788)
        .wrapping_add(0x0102_0304_0506_0708)
        .wrapping_add(1);

    let c_harness = format!(
        r#"#include <stdint.h>
#include <stdio.h>
int64_t check_sp_align(void) {{
    uintptr_t sp_val;
    __asm__ volatile("mov %0, sp" : "=r"(sp_val));
    return (sp_val & 15) == 0 ? 1 : -999999;
}}
extern int64_t frame_8k(int64_t x);
extern int64_t frame_128k(int64_t x);
extern int64_t frame_1m(int64_t x);
extern int64_t large_128k_plus_spilled_call(int64_t x);
int main(void) {{
    int64_t exp = {exp_frame}LL;
    if (frame_8k(42) != exp) {{ fprintf(stderr, "8k fail\n"); return 1; }}
    if (frame_128k(42) != exp) {{ fprintf(stderr, "128k fail\n"); return 2; }}
    if (frame_1m(42) != exp) {{ fprintf(stderr, "1m fail\n"); return 3; }}
    int64_t sp = large_128k_plus_spilled_call(999);
    if (sp != {exp_spilled}LL) {{ fprintf(stderr, "128k+spilled fail %lld exp %lld\n", (long long)sp, (long long){exp_spilled}LL); return 4; }}
    puts("LARGE_FRAMES_OK");
    return 0;
}}
"#
    );
    let out = compile_link_run_both_opts(&program, &c_harness);
    assert_eq!(out, "LARGE_FRAMES_OK\n");
}

#[test]
fn x86_64_elf64_sysv_stack_args_and_large_frame_disasm() {
    let callee = build_mixed_checksum_func(FuncId(0), "sysv_callee", CallConv::PlatformC, false);
    let mut next_v = 0u32;
    let mut c_insts = Vec::new();
    let args = emit_sample_arg_vals(&mut c_insts, &mut next_v);
    let r = ValId(next_v);
    c_insts.push(Inst {
        results: vec![(r, Ty::I64)],
        op: Op::Call {
            func: FuncId(0),
            args,
        },
    });
    let caller = Function {
        id: FuncId(1),
        name: "sysv_caller".to_owned(),
        sig: Sig {
            params: vec![],
            rets: vec![Ty::I64],
            cc: CallConv::PlatformC,
        },
        section: None,
        slots: vec![StackSlot {
            id: SlotId(0),
            size: 131072,
            align: 16,
            kind: SlotKind::Local,
        }],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![],
            insts: c_insts,
            term: Term::Return { vals: vec![r] },
        }],
    };
    let program = Program {
        name: "sysv_abi_check".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![callee, caller],
        entries: vec![],
    };
    let sexp = radix_lir::sexp::format_section(&program);
    let (_p, compiled) = compile_for_target(&sexp, TargetArch::X86_64Linux, OptLevel::Basic)
        .expect("compile x86_64");
    assert_eq!(&compiled.obj_bytes[..4], b"\x7fELF");
    // Compact zero-init loop keeps object tiny even with a 128 KB frame.
    assert!(
        compiled.obj_bytes.len() < 4096,
        "unexpectedly bloated ELF object: {} bytes",
        compiled.obj_bytes.len()
    );

    let objdump = ["/opt/homebrew/opt/llvm/bin/llvm-objdump", "llvm-objdump"]
        .into_iter()
        .find(|p| Command::new(p).arg("--version").output().is_ok());
    let Some(objdump) = objdump else {
        eprintln!("skipping llvm-objdump check (not installed)");
        return;
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("sysv.o");
    fs::write(&obj_path, &compiled.obj_bytes).expect("write .o");
    let out = Command::new(objdump)
        .args(["-d", "-r"])
        .arg(&obj_path)
        .output()
        .expect("llvm-objdump");
    assert!(out.status.success());
    let dis = String::from_utf8_lossy(&out.stdout);

    // Callee reads SysV 8-byte stack args from 0x10(%rbp)..0x58(%rbp) (10 spilled args: #7..#14 GPR + #9..#10 FP).
    for off in [
        0x10u32, 0x18, 0x20, 0x28, 0x30, 0x38, 0x40, 0x48, 0x50, 0x58,
    ] {
        assert!(
            dis.contains(&format!("0x{off:x}(%rbp)")),
            "missing callee stack arg load at 0x{off:x}(%rbp):\n{dis}"
        );
    }
    // Caller writes outgoing stack args to (%rsp), 0x8(%rsp), ..., 0x48(%rsp).
    for off in [0x8u32, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38, 0x40, 0x48] {
        assert!(
            dis.contains(&format!("0x{off:x}(%rsp)")),
            "missing caller stack arg store at 0x{off:x}(%rsp):\n{dis}"
        );
    }
    assert!(
        dis.contains("(%rsp)"),
        "missing caller stack arg 0 at (%rsp):\n{dis}"
    );
    // SysV AL = 8 FP register args (capped at 8, NOT 10).
    assert!(
        dis.contains("movl\t$0x8, %eax"),
        "expected AL = 8 FP register args before call:\n{dis}"
    );
    // Large frame uses imm32 subq keeping 16-byte alignment before call (5 callee-saved pushes => sub ≡ 8 mod 16).
    let sub_line = dis
        .lines()
        .find(|l| l.contains("subq\t$0x20") && l.contains("%rsp"))
        .unwrap_or_else(|| panic!("expected 128KB+arg imm32 subq %rsp:\n{dis}"));
    let hex_str = sub_line
        .split("$0x")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .expect("parse subq imm");
    let sub_bytes = u32::from_str_radix(hex_str, 16).expect("hex imm");
    assert_eq!(
        sub_bytes % 16,
        8,
        "expected subq %rsp ≡ 8 (mod 16) with 5 pushes: {sub_line}"
    );
}

#[test]
fn section_refusal_and_entry_adapter_contracts() {
    // 1. #902 fail-closed section refusal for both functions and data objects.
    let mut sec_fn_prog = Program {
        name: "sec_fn".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![],
                cc: CallConv::FaberFast,
            },
            section: Some(".ramfunc".to_owned()),
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![],
                term: Term::Return { vals: vec![] },
            }],
        }],
        entries: vec![],
    };
    let sexp_fn = radix_lir::sexp::format_section(&sec_fn_prog);
    for arch in [TargetArch::AArch64Darwin, TargetArch::X86_64Linux] {
        let err = compile_for_target(&sexp_fn, arch, OptLevel::Basic)
            .expect_err("function section must refuse");
        let msg = err.to_string();
        assert!(msg.contains("section") && msg.contains(".ramfunc"), "{msg}");
    }

    sec_fn_prog.functions[0].section = None;
    sec_fn_prog.data.push(DataObject {
        id: DataId(0),
        name: "d".to_owned(),
        align: 1,
        readonly: true,
        section: Some(".isr_vector".to_owned()),
        bytes: vec![0],
    });
    let sexp_data = radix_lir::sexp::format_section(&sec_fn_prog);
    for arch in [TargetArch::AArch64Darwin, TargetArch::X86_64Linux] {
        let err = compile_for_target(&sexp_data, arch, OptLevel::Basic)
            .expect_err("data section must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("section") && msg.contains(".isr_vector"),
            "{msg}"
        );
    }

    // 2. #898 entry adapter returns 42 and traps on -1 / 256 without defining `_main`/`main`.
    for (rc_val, expect_exit, expect_err) in [
        (0i64, 0, ""),
        (42, 42, ""),
        (255, 255, ""),
        (-1, 70, "TRAP:main exit code outside 0..255"),
        (256, 70, "TRAP:main exit code outside 0..255"),
    ] {
        let prog = Program {
            name: "entry_test".to_owned(),
            data: vec![],
            imports: vec![],
            functions: vec![Function {
                id: FuncId(0),
                name: "main".to_owned(),
                sig: Sig {
                    params: vec![Ty::Ptr],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::Ptr)],
                    insts: vec![Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Const(Constant::I64(rc_val)),
                    }],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                }],
            }],
            entries: vec![Entry {
                name: "main".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Main,
            }],
        };
        let c_harness = format!(
            r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
extern int32_t __faber_program_entry_v1(void *arena);
static int g_tokens = 0;
void __faber_clif_v1_set_display_tokens(void *a, const uint8_t *t, int64_t tl, const uint8_t *f, int64_t fl, const uint8_t *n, int64_t nl, const uint8_t *u, int64_t ul) {{
    (void)a; (void)t; (void)f; (void)n; (void)u;
    if (tl == 4 && fl == 5 && nl == 4 && ul == 5) g_tokens = 1;
}}
void __faber_clif_v1_trap(void *a, const uint8_t *m, int64_t l) {{
    (void)a;
    printf("TRAP:%.*s", (int)l, (const char *)m);
    exit(70);
}}
int main(void) {{
    int32_t r = __faber_program_entry_v1((void*)42);
    if (!g_tokens) return 99;
    return r == {expect_exit} ? 0 : 98;
}}
"#
        );
        let sexp = radix_lir::sexp::format_section(&prog);
        let (_p, compiled) = compile_for_target(&sexp, TargetArch::host_default(), OptLevel::Basic)
            .expect("compile entry");
        let dir = tempfile::tempdir().expect("tempdir");
        let obj_path = dir.path().join("entry.o");
        let c_path = dir.path().join("harness.c");
        let bin_path = dir.path().join("runner");
        fs::write(&obj_path, &compiled.obj_bytes).expect("write .o");
        fs::write(&c_path, &c_harness).expect("write harness.c");
        let link = Command::new("cc")
            .args(["-arch", "arm64"])
            .arg(&obj_path)
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .output()
            .expect("cc");
        assert!(
            link.status.success(),
            "{}",
            String::from_utf8_lossy(&link.stderr)
        );
        let run = Command::new(&bin_path).output().expect("run");
        if expect_err.is_empty() {
            assert!(
                run.status.success(),
                "rc_val={rc_val} status={:?}",
                run.status
            );
        } else {
            assert_eq!(run.status.code(), Some(expect_exit), "rc_val={rc_val}");
            assert_eq!(String::from_utf8_lossy(&run.stdout), expect_err);
        }
    }
}
