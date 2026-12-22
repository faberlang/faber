//! M1.3b conformance tests for `Fma`, `Atomic` (all ops/orderings/widths + pthread stress),
//! `v128` SIMD (load/store/select/phi/multi-return/spilled-args/large-frame), and independent
//! `call.indirect` native execution tests (passing function pointers from C).

use faber_emit_isa::document::{TargetArch, compile_for_target};
use isa_aarch64::OptLevel;
use radix_lir::semantics::Scalar;
use radix_lir::{
    AlignFact, AtomicOp, Block, BlockHint, BlockId, CallConv, CmpOp, Constant, ConvertOp, Entry,
    EntryKind, FuncId, Function, Inst, IntBinOp, LaneTy, MemFlags, Op, Ordering, Program, Sig,
    SlotId, SlotKind, StackSlot, Term, Ty, ValId,
};
use radix_lir_oracle::{NoopHost, Outcome, run as oracle_run};
use std::fs;
use std::process::Command;

fn mem_nat() -> MemFlags {
    MemFlags {
        align: AlignFact::Natural,
        volatile: false,
    }
}

fn mem_unaligned() -> MemFlags {
    MemFlags {
        align: AlignFact::Unaligned,
        volatile: false,
    }
}

fn compile_link_run_with_opt(
    program: &Program,
    c_harness: &str,
    opt: OptLevel,
    extra_cc_args: &[&str],
) -> String {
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
    for arg in extra_cc_args {
        cmd.arg(arg);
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
        "native binary failed ({:?}, {opt:?}):\nstdout: {}\nstderr: {}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
    String::from_utf8(run.stdout).expect("utf-8 stdout")
}

fn compile_link_run_both_opts(
    program: &Program,
    c_harness: &str,
    extra_cc_args: &[&str],
) -> String {
    let basic = compile_link_run_with_opt(program, c_harness, OptLevel::Basic, extra_cc_args);
    let none = compile_link_run_with_opt(program, c_harness, OptLevel::None, extra_cc_args);
    assert_eq!(basic, none, "OptLevel::Basic diverged from OptLevel::None");
    basic
}

fn build_fma_program() -> Program {
    let fma_fn = |id: FuncId, name: &str, ty: Ty| Function {
        id,
        name: name.to_owned(),
        sig: Sig {
            params: vec![ty, ty, ty],
            rets: vec![ty],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), ty), (ValId(1), ty), (ValId(2), ty)],
            insts: vec![Inst {
                results: vec![(ValId(3), ty)],
                op: Op::Fma {
                    a: ValId(0),
                    b: ValId(1),
                    c: ValId(2),
                },
            }],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    };
    Program {
        name: "fma_matrix".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![
            fma_fn(FuncId(0), "fma_f32", Ty::F32),
            fma_fn(FuncId(1), "fma_f64", Ty::F64),
        ],
        entries: vec![
            Entry {
                name: "fma_f32".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "fma_f64".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
        ],
    }
}

#[test]
fn fma_differential_oracle_and_single_rounding() {
    let prog = build_fma_program();
    let validated = radix_lir::validate(&prog).expect("valid FMA program");

    let f32_vectors: &[(f32, f32, f32)] = &[
        // Single-rounding discriminator: (1 + 2^-12)*(1 + 2^-12) - 1
        (1.0 + 2.0_f32.powi(-12), 1.0 + 2.0_f32.powi(-12), -1.0),
        // Overflow avoidance: f32::MAX * 2.0 + (-f32::MAX) == f32::MAX (mul+add gives +inf)
        (f32::MAX, 2.0, -f32::MAX),
        // Precision discriminator with eps
        (1.0 + f32::EPSILON, 1.0 + f32::EPSILON, -1.0),
        // Signed zeros, subnormals, inf, NaN
        (0.0, 0.0, -0.0),
        (-0.0, 1.0, -0.0),
        (f32::from_bits(1), 2.0, f32::from_bits(1)),
        (1.5, -2.5, 4.25),
        (f32::INFINITY, 0.0, 1.0),
        (f32::NAN, 1.0, 2.0),
    ];
    let f64_vectors: &[(f64, f64, f64)] = &[
        // Single-rounding discriminator: (1 + 2^-27)*(1 + 2^-27) - 1
        // Exact product is 1 + 2^-26 + 2^-54; unfused mul rounds off 2^-54, FMA keeps it.
        (1.0 + 2.0_f64.powi(-27), 1.0 + 2.0_f64.powi(-27), -1.0),
        // Overflow avoidance: f64::MAX * 2.0 + (-f64::MAX) == f64::MAX
        (f64::MAX, 2.0, -f64::MAX),
        // Precision discriminator with eps
        (1.0 + f64::EPSILON, 1.0 + f64::EPSILON, -1.0),
        // Signed zeros, subnormals, inf, NaN
        (0.0, 0.0, -0.0),
        (-0.0, 1.0, -0.0),
        (f64::from_bits(1), 2.0, f64::from_bits(1)),
        (-3.125, 7.25, 0.5),
        (f64::INFINITY, 0.0, 1.0),
        (f64::NAN, 1.0, 2.0),
    ];

    // Confirm our discriminators actually separate FMA from unfused mul+add!
    let (a32, b32, c32) = f32_vectors[0];
    assert_ne!(a32.mul_add(b32, c32).to_bits(), (a32 * b32 + c32).to_bits());
    let (a32o, b32o, c32o) = f32_vectors[1];
    assert!(a32o.mul_add(b32o, c32o).is_finite());
    assert!((a32o * b32o + c32o).is_infinite());

    let (a64, b64, c64) = f64_vectors[0];
    assert_ne!(a64.mul_add(b64, c64).to_bits(), (a64 * b64 + c64).to_bits());
    let (a64o, b64o, c64o) = f64_vectors[1];
    assert!(a64o.mul_add(b64o, c64o).is_finite());
    assert!((a64o * b64o + c64o).is_infinite());

    let mut c = String::from(
        r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern float fma_f32(float a, float b, float c);
extern double fma_f64(double a, double b, double c);

static float f32_from_bits(uint32_t b) { float v; memcpy(&v, &b, 4); return v; }
static uint32_t f32_to_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static double f64_from_bits(uint64_t b) { double v; memcpy(&v, &b, 8); return v; }
static uint64_t f64_to_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

int main(void) {
"#,
    );

    for (i, &(a, b, cv)) in f32_vectors.iter().enumerate() {
        let out = oracle_run(
            &validated,
            FuncId(0),
            &[Scalar::F32(a), Scalar::F32(b), Scalar::F32(cv)],
            &mut NoopHost,
        )
        .expect("oracle fma_f32");
        let Outcome::Returned(vals) = out else {
            panic!("expected return");
        };
        let Scalar::F32(exp) = vals[0] else {
            panic!("expected f32");
        };
        if exp.is_nan() {
            c.push_str(&format!(
                "  {{ float r = fma_f32(f32_from_bits(0x{:08x}u), f32_from_bits(0x{:08x}u), f32_from_bits(0x{:08x}u)); if (r == r) {{ fprintf(stderr, \"f32[{i}] expected NaN got 0x%08x\\n\", f32_to_bits(r)); return 1; }} }}\n",
                a.to_bits(), b.to_bits(), cv.to_bits(),
            ));
        } else {
            c.push_str(&format!(
                "  {{ uint32_t g = f32_to_bits(fma_f32(f32_from_bits(0x{:08x}u), f32_from_bits(0x{:08x}u), f32_from_bits(0x{:08x}u))); if (g != 0x{:08x}u) {{ fprintf(stderr, \"f32[{i}] got 0x%08x exp 0x{:08x}\\n\", g); return 1; }} }}\n",
                a.to_bits(), b.to_bits(), cv.to_bits(), exp.to_bits(), exp.to_bits(),
            ));
        }
    }

    for (i, &(a, b, cv)) in f64_vectors.iter().enumerate() {
        let out = oracle_run(
            &validated,
            FuncId(1),
            &[Scalar::F64(a), Scalar::F64(b), Scalar::F64(cv)],
            &mut NoopHost,
        )
        .expect("oracle fma_f64");
        let Outcome::Returned(vals) = out else {
            panic!("expected return");
        };
        let Scalar::F64(exp) = vals[0] else {
            panic!("expected f64");
        };
        if exp.is_nan() {
            c.push_str(&format!(
                "  {{ double r = fma_f64(f64_from_bits(0x{:016x}ull), f64_from_bits(0x{:016x}ull), f64_from_bits(0x{:016x}ull)); if (r == r) {{ fprintf(stderr, \"f64[{i}] expected NaN got 0x%016llx\\n\", (unsigned long long)f64_to_bits(r)); return 2; }} }}\n",
                a.to_bits(), b.to_bits(), cv.to_bits(),
            ));
        } else {
            c.push_str(&format!(
                "  {{ uint64_t g = f64_to_bits(fma_f64(f64_from_bits(0x{:016x}ull), f64_from_bits(0x{:016x}ull), f64_from_bits(0x{:016x}ull))); if (g != 0x{:016x}ull) {{ fprintf(stderr, \"f64[{i}] got 0x%016llx exp 0x{:016x}\\n\", (unsigned long long)g); return 2; }} }}\n",
                a.to_bits(), b.to_bits(), cv.to_bits(), exp.to_bits(), exp.to_bits(),
            ));
        }
    }

    c.push_str("  puts(\"OK\"); return 0;\n}\n");
    let stdout = compile_link_run_both_opts(&prog, &c, &[]);
    assert_eq!(stdout.trim(), "OK");
}

fn build_atomic_matrix_program() -> Program {
    let widths = [
        ("i8", Ty::I8),
        ("i16", Ty::I16),
        ("i32", Ty::I32),
        ("i64", Ty::I64),
    ];
    let orderings = [
        ("rlx", Ordering::Relaxed),
        ("acq", Ordering::Acquire),
        ("rel", Ordering::Release),
        ("acqrel", Ordering::AcqRel),
        ("seqcst", Ordering::SeqCst),
    ];

    let mut functions = Vec::new();
    let mut entries = Vec::new();
    let mut fid = 0u32;

    for &(wname, ty) in &widths {
        for &(oname, ord) in &orderings {
            // load
            let name = format!("at_load_{wname}_{oname}");
            functions.push(Function {
                id: FuncId(fid),
                name: name.clone(),
                sig: Sig {
                    params: vec![Ty::Ptr],
                    rets: vec![ty],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::Ptr)],
                    insts: vec![Inst {
                        results: vec![(ValId(1), ty)],
                        op: Op::Atomic {
                            op: AtomicOp::Load,
                            addr: ValId(0),
                            val: None,
                            expected: None,
                            ordering: ord,
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                }],
            });
            entries.push(Entry {
                name,
                func: FuncId(fid),
                kind: EntryKind::Export,
            });
            fid += 1;

            // store
            let name = format!("at_store_{wname}_{oname}");
            functions.push(Function {
                id: FuncId(fid),
                name: name.clone(),
                sig: Sig {
                    params: vec![Ty::Ptr, ty],
                    rets: vec![],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::Ptr), (ValId(1), ty)],
                    insts: vec![Inst {
                        results: vec![],
                        op: Op::Atomic {
                            op: AtomicOp::Store,
                            addr: ValId(0),
                            val: Some(ValId(1)),
                            expected: None,
                            ordering: ord,
                        },
                    }],
                    term: Term::Return { vals: vec![] },
                }],
            });
            entries.push(Entry {
                name,
                func: FuncId(fid),
                kind: EntryKind::Export,
            });
            fid += 1;

            // add
            let name = format!("at_add_{wname}_{oname}");
            functions.push(Function {
                id: FuncId(fid),
                name: name.clone(),
                sig: Sig {
                    params: vec![Ty::Ptr, ty],
                    rets: vec![ty],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::Ptr), (ValId(1), ty)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), ty)],
                        op: Op::Atomic {
                            op: AtomicOp::Add,
                            addr: ValId(0),
                            val: Some(ValId(1)),
                            expected: None,
                            ordering: ord,
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            });
            entries.push(Entry {
                name,
                func: FuncId(fid),
                kind: EntryKind::Export,
            });
            fid += 1;

            // xchg
            let name = format!("at_xchg_{wname}_{oname}");
            functions.push(Function {
                id: FuncId(fid),
                name: name.clone(),
                sig: Sig {
                    params: vec![Ty::Ptr, ty],
                    rets: vec![ty],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::Ptr), (ValId(1), ty)],
                    insts: vec![Inst {
                        results: vec![(ValId(2), ty)],
                        op: Op::Atomic {
                            op: AtomicOp::Exchange,
                            addr: ValId(0),
                            val: Some(ValId(1)),
                            expected: None,
                            ordering: ord,
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            });
            entries.push(Entry {
                name,
                func: FuncId(fid),
                kind: EntryKind::Export,
            });
            fid += 1;

            // cmpxchg
            let name = format!("at_cas_{wname}_{oname}");
            functions.push(Function {
                id: FuncId(fid),
                name: name.clone(),
                sig: Sig {
                    params: vec![Ty::Ptr, ty, ty],
                    rets: vec![ty],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::Ptr), (ValId(1), ty), (ValId(2), ty)],
                    insts: vec![Inst {
                        results: vec![(ValId(3), ty)],
                        op: Op::Atomic {
                            op: AtomicOp::CompareExchange,
                            addr: ValId(0),
                            val: Some(ValId(1)),
                            expected: Some(ValId(2)),
                            ordering: ord,
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(3)],
                    },
                }],
            });
            entries.push(Entry {
                name,
                func: FuncId(fid),
                kind: EntryKind::Export,
            });
            fid += 1;
        }
    }

    // Multi-threaded CAS retry increment loop: `cas_inc_loop(ptr counter, i64 iters)`
    functions.push(Function {
        id: FuncId(fid),
        name: "cas_inc_loop".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr, Ty::I64],
            rets: vec![],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::Const(Constant::I64(0)),
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I64)],
                        op: Op::Const(Constant::I64(1)),
                    },
                ],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(2)],
                },
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![(ValId(4), Ty::I64)],
                insts: vec![Inst {
                    results: vec![(ValId(5), Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::SLt,
                        lhs: ValId(4),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Branch {
                    cond: ValId(5),
                    then_bb: BlockId(2),
                    then_args: vec![],
                    else_bb: BlockId(4),
                    else_args: vec![],
                },
            },
            Block {
                id: BlockId(2),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![Inst {
                    results: vec![(ValId(6), Ty::I64)],
                    op: Op::Atomic {
                        op: AtomicOp::Load,
                        addr: ValId(0),
                        val: None,
                        expected: None,
                        ordering: Ordering::Relaxed,
                    },
                }],
                term: Term::Jump {
                    target: BlockId(3),
                    args: vec![ValId(6)],
                },
            },
            Block {
                id: BlockId(3),
                hint: BlockHint::Normal,
                params: vec![(ValId(7), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(8), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(7),
                            rhs: ValId(3),
                        },
                    },
                    Inst {
                        results: vec![(ValId(9), Ty::I64)],
                        op: Op::Atomic {
                            op: AtomicOp::CompareExchange,
                            addr: ValId(0),
                            val: Some(ValId(8)),
                            expected: Some(ValId(7)),
                            ordering: Ordering::AcqRel,
                        },
                    },
                    Inst {
                        results: vec![(ValId(10), Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::Eq,
                            lhs: ValId(9),
                            rhs: ValId(7),
                        },
                    },
                    Inst {
                        results: vec![(ValId(11), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(4),
                            rhs: ValId(3),
                        },
                    },
                ],
                term: Term::Branch {
                    cond: ValId(10),
                    then_bb: BlockId(1),
                    then_args: vec![ValId(11)],
                    else_bb: BlockId(3),
                    else_args: vec![ValId(9)],
                },
            },
            Block {
                id: BlockId(4),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![],
                term: Term::Return { vals: vec![] },
            },
        ],
    });
    entries.push(Entry {
        name: "cas_inc_loop".to_owned(),
        func: FuncId(fid),
        kind: EntryKind::Export,
    });

    Program {
        name: "atomic_matrix".to_owned(),
        data: vec![],
        imports: vec![],
        functions,
        entries,
    }
}

#[test]
fn atomic_single_threaded_and_multithreaded_pthread_stress() {
    let prog = build_atomic_matrix_program();
    let _ = radix_lir::validate(&prog).expect("valid atomic matrix");

    let mut c = String::from(
        r#"#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void cas_inc_loop(int64_t *counter, int64_t iters);
"#,
    );
    let widths = [
        ("i8", "uint8_t"),
        ("i16", "uint16_t"),
        ("i32", "uint32_t"),
        ("i64", "uint64_t"),
    ];
    let ords = ["rlx", "acq", "rel", "acqrel", "seqcst"];
    for &(wn, ct) in &widths {
        for &on in &ords {
            c.push_str(&format!(
                "extern {ct} at_load_{wn}_{on}({ct} *p);\n\
                 extern void at_store_{wn}_{on}({ct} *p, {ct} v);\n\
                 extern {ct} at_add_{wn}_{on}({ct} *p, {ct} v);\n\
                 extern {ct} at_xchg_{wn}_{on}({ct} *p, {ct} v);\n\
                 extern {ct} at_cas_{wn}_{on}({ct} *p, {ct} v, {ct} exp);\n"
            ));
        }
    }

    c.push_str(
        r#"
#define NTHREADS 4
#define ADD_ITERS 50000
#define CAS_ITERS 20000
#define XCHG_ITERS 20000
#define MSG_ITERS 50000

static int64_t g_add_i64 = 0;
static int32_t g_add_i32 = 0;
static int64_t g_cas_i64 = 0;
static uint32_t g_lock = 0;
static int64_t g_protected = 0;
static uint64_t g_msg_payload = 0;
static uint32_t g_msg_flag = 0;
static uint64_t g_sc_x = 0;
static uint64_t g_sc_y = 0;

static void *worker_add(void *arg) {
    (void)arg;
    uint64_t sum = 0;
    for (int i = 0; i < ADD_ITERS; i++) {
        sum += at_add_i64_acqrel((uint64_t *)&g_add_i64, 1ULL);
        at_add_i32_acqrel((uint32_t *)&g_add_i32, 1U);
    }
    return (void *)(uintptr_t)sum;
}

static void *worker_cas(void *arg) {
    (void)arg;
    cas_inc_loop(&g_cas_i64, CAS_ITERS);
    return NULL;
}

static void *worker_xchg_lock(void *arg) {
    (void)arg;
    for (int i = 0; i < XCHG_ITERS; i++) {
        while (at_xchg_i32_acqrel(&g_lock, 1U) != 0U) {}
        g_protected += 1;
        at_store_i32_rel(&g_lock, 0U);
    }
    return NULL;
}

static void *worker_producer(void *arg) {
    (void)arg;
    for (uint64_t i = 1; i <= MSG_ITERS; i++) {
        while (at_load_i32_acq(&g_msg_flag) != 0U) {}
        g_msg_payload = i * 0x010101010101ULL;
        at_store_i32_rel(&g_msg_flag, 1U);
    }
    return NULL;
}

static void *worker_consumer(void *arg) {
    (void)arg;
    for (uint64_t i = 1; i <= MSG_ITERS; i++) {
        while (at_load_i32_acq(&g_msg_flag) == 0U) {}
        uint64_t got = g_msg_payload;
        if (got != i * 0x010101010101ULL) {
            fprintf(stderr, "acq/rel stale read at %llu: got 0x%llx\n",
                    (unsigned long long)i, (unsigned long long)got);
            exit(30);
        }
        at_store_i32_rel(&g_msg_flag, 0U);
    }
    return NULL;
}

int main(void) {
"#,
    );

    // Emit single-threaded tests for every (width x ordering x op).
    for &(wn, ct) in &widths {
        for &on in &ords {
            c.push_str(&format!(
                "  {{ {ct} cell = 0;\n\
                     at_store_{wn}_{on}(&cell, ({ct})10);\n\
                     if (at_load_{wn}_{on}(&cell) != ({ct})10) return 10;\n\
                     if (at_add_{wn}_{on}(&cell, ({ct})5) != ({ct})10) return 11;\n\
                     if (at_load_{wn}_{on}(&cell) != ({ct})15) return 12;\n\
                     if (at_xchg_{wn}_{on}(&cell, ({ct})77) != ({ct})15) return 13;\n\
                     if (at_load_{wn}_{on}(&cell) != ({ct})77) return 14;\n\
                     if (at_cas_{wn}_{on}(&cell, ({ct})99, ({ct})12) != ({ct})77) return 15;\n\
                     if (at_load_{wn}_{on}(&cell) != ({ct})77) return 16;\n\
                     if (at_cas_{wn}_{on}(&cell, ({ct})99, ({ct})77) != ({ct})77) return 17;\n\
                     if (at_load_{wn}_{on}(&cell) != ({ct})99) return 18; }}\n"
            ));
        }
    }

    // Run multi-threaded stress checks.
    c.push_str(
        r#"
    // Check high-bit zero-extension on narrow i8/i16 atomics.
    {
        uint8_t b = 0xFE;
        if (at_add_i8_acqrel(&b, 1) != 0xFE || b != 0xFF) return 19;
        if (at_cas_i8_seqcst(&b, 0x7F, 0xFF) != 0xFF || b != 0x7F) return 20;
        uint16_t h = 0xFFFE;
        if (at_xchg_i16_seqcst(&h, 0x8001) != 0xFFFE || h != 0x8001) return 21;
    }

    pthread_t ts[NTHREADS];
    uint64_t old_sum = 0;
    for (int i = 0; i < NTHREADS; i++) pthread_create(&ts[i], NULL, worker_add, NULL);
    for (int i = 0; i < NTHREADS; i++) { void *r; pthread_join(ts[i], &r); old_sum += (uint64_t)(uintptr_t)r; }
    int64_t total_add = NTHREADS * ADD_ITERS;
    uint64_t exp_old_sum = (uint64_t)total_add * (uint64_t)(total_add - 1) / 2ULL;
    if (g_add_i64 != total_add || g_add_i32 != total_add || old_sum != exp_old_sum) {
        fprintf(stderr, "atomic add fail: i64=%lld i32=%d old_sum=%llu exp=%llu\n",
                (long long)g_add_i64, g_add_i32, (unsigned long long)old_sum, (unsigned long long)exp_old_sum);
        return 22;
    }

    for (int i = 0; i < NTHREADS; i++) pthread_create(&ts[i], NULL, worker_cas, NULL);
    for (int i = 0; i < NTHREADS; i++) pthread_join(ts[i], NULL);
    if (g_cas_i64 != NTHREADS * CAS_ITERS) {
        fprintf(stderr, "atomic cas loop fail: got=%lld exp=%d\n",
                (long long)g_cas_i64, NTHREADS * CAS_ITERS);
        return 23;
    }

    for (int i = 0; i < NTHREADS; i++) pthread_create(&ts[i], NULL, worker_xchg_lock, NULL);
    for (int i = 0; i < NTHREADS; i++) pthread_join(ts[i], NULL);
    if (g_protected != NTHREADS * XCHG_ITERS) {
        fprintf(stderr, "atomic xchg lock fail: got=%lld exp=%d\n",
                (long long)g_protected, NTHREADS * XCHG_ITERS);
        return 24;
    }

    pthread_t tp, tc;
    pthread_create(&tp, NULL, worker_producer, NULL);
    pthread_create(&tc, NULL, worker_consumer, NULL);
    pthread_join(tp, NULL);
    pthread_join(tc, NULL);

    // Quick SeqCst store/load smoke.
    at_store_i64_seqcst(&g_sc_x, 0x1122334455667788ULL);
    at_store_i64_seqcst(&g_sc_y, 0xAABBCCDDEEFF0011ULL);
    if (at_load_i64_seqcst(&g_sc_x) != 0x1122334455667788ULL ||
        at_load_i64_seqcst(&g_sc_y) != 0xAABBCCDDEEFF0011ULL) return 25;

    puts("OK");
    return 0;
}
"#,
    );

    let stdout = compile_link_run_both_opts(&prog, &c, &["-pthread"]);
    assert_eq!(stdout.trim(), "OK");
}

#[test]
fn atomic_i128_fails_closed() {
    let prog = Program {
        name: "atomic_i128".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![Ty::Ptr],
                rets: vec![Ty::I128],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::Ptr)],
                insts: vec![Inst {
                    results: vec![(ValId(1), Ty::I128)],
                    op: Op::Atomic {
                        op: AtomicOp::Load,
                        addr: ValId(0),
                        val: None,
                        expected: None,
                        ordering: Ordering::SeqCst,
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(1)],
                },
            }],
        }],
        entries: vec![],
    };
    let sexp = radix_lir::sexp::format_section(&prog);
    for arch in [TargetArch::AArch64Darwin, TargetArch::X86_64Linux] {
        let err = compile_for_target(&sexp, arch, OptLevel::Basic)
            .expect_err("i128 atomic must fail closed");
        assert!(
            err.to_string().to_ascii_lowercase().contains("i128"),
            "{arch:?}: {err}"
        );
    }
}

fn build_v128_program() -> Program {
    let vi8 = Ty::V128(LaneTy::I8);
    let vi32 = Ty::V128(LaneTy::I32);
    let vi64 = Ty::V128(LaneTy::I64);
    let vf32 = Ty::V128(LaneTy::F32);
    let vf64 = Ty::V128(LaneTy::F64);

    // fn0: v128_copy_unaligned(src: ptr, dst: ptr) -> () using unaligned offset +3 and -3
    let f_copy = Function {
        id: FuncId(0),
        name: "v128_copy_unaligned".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr, Ty::Ptr],
            rets: vec![],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::Ptr)],
            insts: vec![
                Inst {
                    results: vec![(ValId(2), vi8)],
                    op: Op::Load {
                        addr: ValId(0),
                        offset: 3,
                        ty: vi8,
                        flags: mem_unaligned(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 5,
                        val: ValId(2),
                        flags: mem_unaligned(),
                    },
                },
            ],
            term: Term::Return { vals: vec![] },
        }],
    };

    // fn1: v128_select_and_swap(a: v128.i32, b: v128.i32, cond: i8, swaps: i64) -> (v128.i32, v128.i32)
    // Loops `swaps` times swapping (x, y) via cyclic block args, then selects `cond ? x : y`.
    let f_sel_swap = Function {
        id: FuncId(1),
        name: "v128_select_and_swap".to_owned(),
        sig: Sig {
            params: vec![vi32, vi32, Ty::I8, Ty::I64],
            rets: vec![vi32, vi32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![
                    (ValId(0), vi32),
                    (ValId(1), vi32),
                    (ValId(2), Ty::I8),
                    (ValId(3), Ty::I64),
                ],
                insts: vec![Inst {
                    results: vec![(ValId(4), Ty::I64)],
                    op: Op::Const(Constant::I64(1)),
                }],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(0), ValId(1), ValId(3)],
                },
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![(ValId(5), vi32), (ValId(6), vi32), (ValId(7), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(8), Ty::I64)],
                        op: Op::Const(Constant::I64(0)),
                    },
                    Inst {
                        results: vec![(ValId(9), Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::SGt,
                            lhs: ValId(7),
                            rhs: ValId(8),
                        },
                    },
                ],
                term: Term::Branch {
                    cond: ValId(9),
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
                insts: vec![Inst {
                    results: vec![(ValId(10), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: ValId(7),
                        rhs: ValId(4),
                    },
                }],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(6), ValId(5), ValId(10)],
                },
            },
            Block {
                id: BlockId(3),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![Inst {
                    results: vec![(ValId(11), vi32)],
                    op: Op::Select {
                        cond: ValId(2),
                        when_true: ValId(5),
                        when_false: ValId(6),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(11), ValId(6)],
                },
            },
        ],
    };

    // fn2: v128_spilled_callee (10 SIMD args: q0..q7 + 2 spilled on stack, plus mixed GPR) -> v128.f64
    let spilled_params = vec![
        vf64,
        vf64,
        vf32,
        vi64,
        Ty::I32,
        vf64,
        vf64,
        vf64,
        vf64,
        vf64,
        vf64,
    ];
    let f_spilled_callee = Function {
        id: FuncId(2),
        name: "v128_spilled_callee".to_owned(),
        sig: Sig {
            params: spilled_params.clone(),
            rets: vec![vf64],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: spilled_params
                .iter()
                .enumerate()
                .map(|(i, &ty)| (ValId(i as u32), ty))
                .collect(),
            insts: vec![
                Inst {
                    results: vec![(ValId(20), Ty::I32)],
                    op: Op::Const(Constant::I32(0)),
                },
                Inst {
                    results: vec![(ValId(21), Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::Eq,
                        lhs: ValId(4),
                        rhs: ValId(20),
                    },
                },
                Inst {
                    results: vec![(ValId(22), vf64)],
                    op: Op::Select {
                        cond: ValId(21),
                        when_true: ValId(9),
                        when_false: ValId(10),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(22)],
            },
        }],
    };

    // fn3: v128_spilled_caller forwards into v128_spilled_callee
    let f_spilled_caller = Function {
        id: FuncId(3),
        name: "v128_spilled_caller".to_owned(),
        sig: Sig {
            params: spilled_params.clone(),
            rets: vec![vf64],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: spilled_params
                .iter()
                .enumerate()
                .map(|(i, &ty)| (ValId(i as u32), ty))
                .collect(),
            insts: vec![Inst {
                results: vec![(ValId(20), vf64)],
                op: Op::Call {
                    func: FuncId(2),
                    args: (0..spilled_params.len()).map(|i| ValId(i as u32)).collect(),
                },
            }],
            term: Term::Return {
                vals: vec![ValId(20)],
            },
        }],
    };

    // fn4: v128_large_frame (> 64 KiB slot) storing/reloading a v128 vector
    let f_large_frame = Function {
        id: FuncId(4),
        name: "v128_large_frame".to_owned(),
        sig: Sig {
            params: vec![vi64],
            rets: vec![vi64],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![
            StackSlot {
                id: SlotId(0),
                kind: SlotKind::Local,
                size: 80 * 1024,
                align: 16,
            },
            StackSlot {
                id: SlotId(1),
                kind: SlotKind::Local,
                size: 16,
                align: 16,
            },
        ],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), vi64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(1)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: mem_nat(),
                    },
                },
                Inst {
                    results: vec![(ValId(2), vi64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: vi64,
                        flags: mem_nat(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    };

    Program {
        name: "v128_matrix".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![
            f_copy,
            f_sel_swap,
            f_spilled_callee,
            f_spilled_caller,
            f_large_frame,
        ],
        entries: vec![
            Entry {
                name: "v128_copy_unaligned".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "v128_select_and_swap".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "v128_spilled_callee".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "v128_spilled_caller".to_owned(),
                func: FuncId(3),
                kind: EntryKind::Export,
            },
            Entry {
                name: "v128_large_frame".to_owned(),
                func: FuncId(4),
                kind: EntryKind::Export,
            },
        ],
    }
}

#[test]
fn v128_native_execution_all_paths() {
    let prog = build_v128_program();
    let _ = radix_lir::validate(&prog).expect("valid v128 program");

    let c = r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { uint64_t lo; uint64_t hi; } __attribute__((aligned(16))) V128;
typedef struct {
    int32_t v __attribute__((vector_size(16)));
} VecI32;
typedef struct {
    double v __attribute__((vector_size(16)));
} VecF64;
typedef struct {
    uint64_t v __attribute__((vector_size(16)));
} VecI64;

typedef int32_t v4i32 __attribute__((vector_size(16)));
typedef int64_t v2i64 __attribute__((vector_size(16)));
typedef float v4f32 __attribute__((vector_size(16)));
typedef double v2f64 __attribute__((vector_size(16)));

typedef struct { v4i32 first; v4i32 second; } VPair;

extern void v128_copy_unaligned(const uint8_t *src, uint8_t *dst);
extern VPair v128_select_and_swap(v4i32 a, v4i32 b, uint8_t cond, int64_t swaps);
extern v2f64 v128_spilled_caller(
    v2f64 a0, v2f64 a1, v4f32 a2, v2i64 a3, int32_t sel,
    v2f64 a4, v2f64 a5, v2f64 a6, v2f64 a7, v2f64 sp0, v2f64 sp1
);
extern v2i64 v128_large_frame(v2i64 x);

static int eq16(const void *a, const void *b) { return memcmp(a, b, 16) == 0; }

int main(void) {
    // 1. Unaligned load (+3) and store (+5).
    uint8_t src[32], dst[32];
    for (int i = 0; i < 32; i++) { src[i] = (uint8_t)(i * 7 + 13); dst[i] = 0xAA; }
    v128_copy_unaligned(src, dst);
    if (memcmp(src + 3, dst + 5, 16) != 0) return 1;
    if (dst[4] != 0xAA || dst[21] != 0xAA) return 2;

    // 2. Select + cyclic phi swap (even & odd iterations) + multi-return.
    v4i32 a = { 10, -20, 30, -40 };
    v4i32 b = { 100, 200, 300, 400 };
    VPair p_odd = v128_select_and_swap(a, b, 1, 3);
    if (!eq16(&p_odd.first, &b) || !eq16(&p_odd.second, &a)) return 3;
    VPair p_even = v128_select_and_swap(a, b, 0, 4);
    if (!eq16(&p_even.first, &b) || !eq16(&p_even.second, &b)) return 4;
    VPair p_even_t = v128_select_and_swap(a, b, 1, 4);
    if (!eq16(&p_even_t.first, &a) || !eq16(&p_even_t.second, &b)) return 5;

    // 3. Spilled v128 arguments (past q7/xmm7) + forwarding call.
    v2f64 z = { 0.0, 0.0 };
    v4f32 zf = { 0.0f, 0.0f, 0.0f, 0.0f };
    v2i64 zi = { 0, 0 };
    v2f64 sp0 = { 123.5, -456.25 };
    v2f64 sp1 = { 789.125, -0.0625 };
    v2f64 r0 = v128_spilled_caller(z, z, zf, zi, 0, z, z, z, z, sp0, sp1);
    v2f64 r1 = v128_spilled_caller(z, z, zf, zi, 1, z, z, z, z, sp0, sp1);
    if (!eq16(&r0, &sp0) || !eq16(&r1, &sp1)) {
        fprintf(stderr, "r0={%f,%f} exp={%f,%f} r1={%f,%f} exp={%f,%f}\n",
                r0[0], r0[1], sp0[0], sp0[1], r1[0], r1[1], sp1[0], sp1[1]);
        return 6;
    }

    // 4. Large frame (> 64 KiB) with v128 load/store.
    v2i64 big = { 0x0123456789ABCDEFLL, -0x0FEDCBA987654321LL };
    v2i64 got_big = v128_large_frame(big);
    if (!eq16(&got_big, &big)) return 7;

    puts("OK");
    return 0;
}
"#;

    let stdout = compile_link_run_both_opts(&prog, c, &[]);
    assert_eq!(stdout.trim(), "OK");
}

fn build_call_indirect_program() -> Program {
    let vf32 = Ty::V128(LaneTy::F32);
    let mixed_params = vec![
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
    ];

    // fn0: fast_pair_target(a: i64, b: i32) -> (i64, i32)
    let f0 = Function {
        id: FuncId(0),
        name: "fast_pair_target".to_owned(),
        sig: Sig {
            params: vec![Ty::I64, Ty::I32],
            rets: vec![Ty::I64, Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I32)],
            insts: vec![
                Inst {
                    results: vec![(ValId(2), Ty::I64)],
                    op: Op::Convert {
                        op: ConvertOp::SExt,
                        src: ValId(1),
                        dst: Ty::I64,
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
                Inst {
                    results: vec![(ValId(4), Ty::I32)],
                    op: Op::Const(Constant::I32(7)),
                },
                Inst {
                    results: vec![(ValId(5), Ty::I32)],
                    op: Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: ValId(1),
                        rhs: ValId(4),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3), ValId(5)],
            },
        }],
    };

    // fn1: call_ind_fast_pair(fn_ptr: ptr, a: i64, b: i32) -> (i64, i32)
    let f1 = Function {
        id: FuncId(1),
        name: "call_ind_fast_pair".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr, Ty::I64, Ty::I32],
            rets: vec![Ty::I64, Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![
                (ValId(0), Ty::Ptr),
                (ValId(1), Ty::I64),
                (ValId(2), Ty::I32),
            ],
            insts: vec![Inst {
                results: vec![(ValId(3), Ty::I64), (ValId(4), Ty::I32)],
                op: Op::CallIndirect {
                    callee: ValId(0),
                    sig: Sig {
                        params: vec![Ty::I64, Ty::I32],
                        rets: vec![Ty::I64, Ty::I32],
                        cc: CallConv::FaberFast,
                    },
                    args: vec![ValId(1), ValId(2)],
                },
            }],
            term: Term::Return {
                vals: vec![ValId(3), ValId(4)],
            },
        }],
    };

    // fn2: call_ind_fast_v128_ret(fn_ptr: ptr, v: v128.f32, tag: i32) -> (v128.f32, i32)
    let f2 = Function {
        id: FuncId(2),
        name: "call_ind_fast_v128_ret".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr, vf32, Ty::I32],
            rets: vec![vf32, Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::Ptr), (ValId(1), vf32), (ValId(2), Ty::I32)],
            insts: vec![Inst {
                results: vec![(ValId(3), vf32), (ValId(4), Ty::I32)],
                op: Op::CallIndirect {
                    callee: ValId(0),
                    sig: Sig {
                        params: vec![vf32, Ty::I32],
                        rets: vec![vf32, Ty::I32],
                        cc: CallConv::FaberFast,
                    },
                    args: vec![ValId(1), ValId(2)],
                },
            }],
            term: Term::Return {
                vals: vec![ValId(3), ValId(4)],
            },
        }],
    };

    // fn3: call_ind_c_mixed(fn_ptr: ptr, ...24 mixed int/FP args...) -> i64
    let mut f3_params = vec![Ty::Ptr];
    f3_params.extend(mixed_params.clone());
    let f3 = Function {
        id: FuncId(3),
        name: "call_ind_c_mixed".to_owned(),
        sig: Sig {
            params: f3_params.clone(),
            rets: vec![Ty::I64],
            cc: CallConv::PlatformC,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: f3_params
                .iter()
                .enumerate()
                .map(|(i, &ty)| (ValId(i as u32), ty))
                .collect(),
            insts: vec![Inst {
                results: vec![(ValId(30), Ty::I64)],
                op: Op::CallIndirect {
                    callee: ValId(0),
                    sig: Sig {
                        params: mixed_params.clone(),
                        rets: vec![Ty::I64],
                        cc: CallConv::PlatformC,
                    },
                    args: (1..=mixed_params.len()).map(|i| ValId(i as u32)).collect(),
                },
            }],
            term: Term::Return {
                vals: vec![ValId(30)],
            },
        }],
    };

    // fn4: call_ind_table_loop(table: ptr, count: i64, x: i64) -> i64
    // Calls `table[i](x)` sequentially via `Op::CallIndirect` in a loop.
    let f4 = Function {
        id: FuncId(4),
        name: "call_ind_table_loop".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr, Ty::I64, Ty::I64],
            rets: vec![Ty::I64],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![
                    (ValId(0), Ty::Ptr),
                    (ValId(1), Ty::I64),
                    (ValId(2), Ty::I64),
                ],
                insts: vec![
                    Inst {
                        results: vec![(ValId(3), Ty::I64)],
                        op: Op::Const(Constant::I64(0)),
                    },
                    Inst {
                        results: vec![(ValId(4), Ty::I64)],
                        op: Op::Const(Constant::I64(1)),
                    },
                    Inst {
                        results: vec![(ValId(5), Ty::I64)],
                        op: Op::Const(Constant::I64(8)),
                    },
                ],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(3), ValId(2)],
                },
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![(ValId(6), Ty::I64), (ValId(7), Ty::I64)],
                insts: vec![Inst {
                    results: vec![(ValId(8), Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::SLt,
                        lhs: ValId(6),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Branch {
                    cond: ValId(8),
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
                        results: vec![(ValId(9), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Mul,
                            lhs: ValId(6),
                            rhs: ValId(5),
                        },
                    },
                    Inst {
                        results: vec![(ValId(10), Ty::Ptr)],
                        op: Op::PtrAdd {
                            base: ValId(0),
                            offset: ValId(9),
                        },
                    },
                    Inst {
                        results: vec![(ValId(11), Ty::Ptr)],
                        op: Op::Load {
                            addr: ValId(10),
                            offset: 0,
                            ty: Ty::Ptr,
                            flags: mem_nat(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(12), Ty::I64)],
                        op: Op::CallIndirect {
                            callee: ValId(11),
                            sig: Sig {
                                params: vec![Ty::I64],
                                rets: vec![Ty::I64],
                                cc: CallConv::PlatformC,
                            },
                            args: vec![ValId(7)],
                        },
                    },
                    Inst {
                        results: vec![(ValId(13), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(6),
                            rhs: ValId(4),
                        },
                    },
                ],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(13), ValId(12)],
                },
            },
            Block {
                id: BlockId(3),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![],
                term: Term::Return {
                    vals: vec![ValId(7)],
                },
            },
        ],
    };

    Program {
        name: "call_indirect_matrix".to_owned(),
        data: vec![],
        imports: vec![],
        functions: vec![f0, f1, f2, f3, f4],
        entries: vec![
            Entry {
                name: "fast_pair_target".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
            Entry {
                name: "call_ind_fast_pair".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Export,
            },
            Entry {
                name: "call_ind_fast_v128_ret".to_owned(),
                func: FuncId(2),
                kind: EntryKind::Export,
            },
            Entry {
                name: "call_ind_c_mixed".to_owned(),
                func: FuncId(3),
                kind: EntryKind::Export,
            },
            Entry {
                name: "call_ind_table_loop".to_owned(),
                func: FuncId(4),
                kind: EntryKind::Export,
            },
        ],
    }
}

#[test]
fn call_indirect_independent_native_matrix() {
    let prog = build_call_indirect_program();
    let _ = radix_lir::validate(&prog).expect("valid call.indirect program");

    let c = r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef float v4f32 __attribute__((vector_size(16)));
typedef struct { int64_t a; int32_t b; } Pair;
typedef struct { v4f32 v; int32_t tag; } VecPair;
typedef int64_t (*MixedFn)(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);
typedef int64_t (*UnaryFn)(int64_t);

extern Pair fast_pair_target(int64_t a, int32_t b);
extern Pair call_ind_fast_pair(void *fp, int64_t a, int32_t b);
extern VecPair call_ind_fast_v128_ret(void *fp, v4f32 v, int32_t tag);
extern int64_t call_ind_c_mixed(
    MixedFn fp,
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);
extern int64_t call_ind_table_loop(UnaryFn *table, int64_t count, int64_t x);

static uint64_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint64_t)b; }
static uint64_t f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

static VecPair vec_pair_target(v4f32 v, int32_t tag) {
    VecPair out;
    out.v = (v4f32){ v[3], v[2], v[1], v[0] };
    out.tag = tag + 100;
    return out;
}

static int64_t c_mixed_sum(
    int64_t g0, int32_t g1, uint16_t g2, uint8_t g3, void *g4, int64_t g5, int32_t g6, uint16_t g7,
    uint8_t s_g8,
    double f0, float f1, double f2, float f3, double f4, float f5, double f6, float f7,
    float s_f8, uint16_t s_g9, double s_f9, uint8_t s_g10, int32_t s_g11, void *s_ptr, int64_t s_g12
) {
    uint64_t vals[24] = {
        (uint64_t)g0, (uint64_t)(uint32_t)g1, (uint64_t)g2, (uint64_t)g3, (uint64_t)(uintptr_t)g4,
        (uint64_t)g5, (uint64_t)(uint32_t)g6, (uint64_t)g7, (uint64_t)s_g8,
        f64_bits(f0), f32_bits(f1), f64_bits(f2), f32_bits(f3),
        f64_bits(f4), f32_bits(f5), f64_bits(f6), f32_bits(f7),
        f32_bits(s_f8), (uint64_t)s_g9, f64_bits(s_f9), (uint64_t)s_g10,
        (uint64_t)(uint32_t)s_g11, (uint64_t)(uintptr_t)s_ptr, (uint64_t)s_g12
    };
    uint64_t acc = 0;
    for (int i = 0; i < 24; i++) acc += vals[i] * (uint64_t)(i + 1);
    return (int64_t)acc;
}

static int64_t op_add3(int64_t x) { return x + 3; }
static int64_t op_mul5(int64_t x) { return x * 5; }
static int64_t op_sub1(int64_t x) { return x - 1; }

int main(void) {
    // 1. FaberFast multi-return (i64, i32) indirect call.
    Pair p = call_ind_fast_pair((void *)fast_pair_target, 1000, -42);
    if (p.a != 958 || p.b != -49) return 1;

    // 2. FaberFast multi-return (v128.f32, i32) indirect call.
    v4f32 in = { 1.0f, 2.0f, 3.0f, 4.0f };
    v4f32 exp_v = { 4.0f, 3.0f, 2.0f, 1.0f };
    VecPair vp = call_ind_fast_v128_ret((void *)vec_pair_target, in, 7);
    if (memcmp(&vp.v, &exp_v, 16) != 0 || vp.tag != 107) return 2;

    // 3. PlatformC indirect call with 24 mixed int/FP + spilled arguments.
    int64_t exp = c_mixed_sum(
        101, 202, 4660, 90, (void *)268443648ULL, 606, 707, 13398, 126,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 11085, 10.625, 60, 324478056, (void *)244837814042640ULL, 72623859790382856LL
    );
    int64_t got = call_ind_c_mixed(
        c_mixed_sum,
        101, 202, 4660, 90, (void *)268443648ULL, 606, 707, 13398, 126,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 11085, 10.625, 60, 324478056, (void *)244837814042640ULL, 72623859790382856LL
    );
    if (got != exp) return 3;

    // 4. Dynamic dispatch table loop.
    UnaryFn tbl[3] = { op_add3, op_mul5, op_sub1 };
    int64_t res = call_ind_table_loop(tbl, 3, 10);
    if (res != 64) return 4;

    puts("OK");
    return 0;
}
"#;

    let stdout = compile_link_run_both_opts(&prog, c, &[]);
    assert_eq!(stdout.trim(), "OK");
}

#[test]
fn x86_64_elf64_fma_atomic_v128_and_call_indirect_disasm() {
    let cases = [
        (
            "fma",
            build_fma_program(),
            &["vfmadd213ss", "vfmadd213sd"][..],
        ),
        (
            "atomic",
            build_atomic_matrix_program(),
            &[
                "lock", "xaddb", "xaddw", "xaddl", "xaddq", "xchgb", "xchgw", "xchgl", "xchgq",
                "cmpxchgb", "cmpxchgw", "cmpxchgl", "cmpxchgq", "mfence",
            ][..],
        ),
        ("v128", build_v128_program(), &["movdqu"][..]),
        (
            "call_indirect",
            build_call_indirect_program(),
            &["callq\t*%r11"][..],
        ),
    ];

    for (name, prog, needles) in cases {
        let sexp = radix_lir::sexp::format_section(&prog);
        for opt in [OptLevel::None, OptLevel::Basic] {
            let (_p, compiled) = compile_for_target(&sexp, TargetArch::X86_64Linux, opt)
                .unwrap_or_else(|e| panic!("x86_64 {name} {opt:?}: {e}"));
            let dir = tempfile::tempdir().expect("tempdir");
            let obj = dir.path().join(format!("{name}.o"));
            fs::write(&obj, &compiled.obj_bytes).expect("write ELF .o");

            let out = Command::new("llvm-objdump")
                .args(["-dr", obj.to_str().unwrap()])
                .output()
                .expect("run llvm-objdump");
            assert!(out.status.success(), "{name} {opt:?} objdump failed");
            let dis = String::from_utf8_lossy(&out.stdout);
            for needle in needles {
                assert!(
                    dis.contains(needle),
                    "{name} {opt:?} missing `{needle}` in disassembly:\n{}",
                    &dis[..dis.len().min(2000)]
                );
            }
        }
    }
}

#[test]
fn capability_report_advertises_m1_3b_features() {
    let programs = [
        build_fma_program(),
        build_atomic_matrix_program(),
        build_v128_program(),
        build_call_indirect_program(),
    ];
    for arch in [TargetArch::AArch64Darwin, TargetArch::X86_64Linux] {
        let target = arch.lir_target();
        for prog in &programs {
            let report = radix_lir::capability::report(prog, &target);
            assert!(
                report.is_supported(),
                "{} missing features for {}: {}",
                arch.triple(),
                prog.name,
                report.render()
            );
        }
    }
    let wasm = radix_lir::Target::wasm32();
    assert!(!radix_lir::capability::report(&build_fma_program(), &wasm).is_supported());
    assert!(!radix_lir::capability::report(&build_atomic_matrix_program(), &wasm).is_supported());
    assert!(!radix_lir::capability::report(&build_v128_program(), &wasm).is_supported());
}
