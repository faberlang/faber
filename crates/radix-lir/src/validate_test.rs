use super::*;
use crate::capability::{self, Feature};
use crate::ir::{AtomicOp, Block, BlockHint, Ordering, Term};
use crate::program::{Function, Program};
use crate::sexp::{decode, to_string_pretty};
use crate::target::{Endian, Target, TargetId};
use crate::types::{AlignFact, CallConv, LaneTy, MemFlags, Sig};
use std::collections::BTreeSet;

fn single_block_program(name: &str, params: Vec<(ValId, Ty)>, insts: Vec<Inst>) -> Program {
    let param_tys: Vec<Ty> = params.iter().map(|(_, t)| *t).collect();
    Program {
        name: name.to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: name.to_owned(),
            sig: Sig {
                params: param_tys,
                rets: vec![],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params,
                insts,
                term: Term::Return { vals: vec![] },
            }],
        }],
    }
}

#[test]
fn call_indirect_rejects_over_long_results_and_atomic_rejects_malformed_cmpxchg() {
    // CallIndirect: more results than the call-site sig declares.
    let over_long = single_block_program(
        "call_indirect_over_long",
        vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I32)],
        vec![Inst {
            results: vec![(ValId(2), Ty::I32), (ValId(3), Ty::I8)],
            op: Op::CallIndirect {
                callee: ValId(0),
                sig: Sig {
                    params: vec![Ty::I32],
                    rets: vec![Ty::I32],
                    cc: CallConv::FaberFast,
                },
                args: vec![ValId(1)],
            },
        }],
    );
    let errs = validate(&over_long).expect_err("over-long CallIndirect results");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::TypeMismatch {
            detail,
            ..
        } if detail.contains("call.indirect")
    )));

    // Well-formed atomic load is accepted.
    let load_ok = single_block_program(
        "atomic_load_ok",
        vec![(ValId(0), Ty::Ptr)],
        vec![Inst {
            results: vec![(ValId(1), Ty::I32)],
            op: Op::Atomic {
                op: AtomicOp::Load,
                addr: ValId(0),
                val: None,
                expected: None,
                ordering: Ordering::SeqCst,
            },
        }],
    );
    assert!(validate(&load_ok).is_ok());

    // Atomic load with two results must be rejected.
    let load_over_long = single_block_program(
        "atomic_load_over_long",
        vec![(ValId(0), Ty::Ptr)],
        vec![Inst {
            results: vec![(ValId(1), Ty::I32), (ValId(2), Ty::I8)],
            op: Op::Atomic {
                op: AtomicOp::Load,
                addr: ValId(0),
                val: None,
                expected: None,
                ordering: Ordering::SeqCst,
            },
        }],
    );
    let errs = validate(&load_over_long).expect_err("atomic load over-long");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::TypeMismatch {
            detail,
            ..
        } if detail.contains("atomic load must produce one int result")
    )));

    // CompareExchange missing expected must be rejected.
    let cmpxchg_missing = single_block_program(
        "atomic_cmpxchg_missing_expected",
        vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I32)],
        vec![Inst {
            results: vec![(ValId(2), Ty::I32)],
            op: Op::Atomic {
                op: AtomicOp::CompareExchange,
                addr: ValId(0),
                val: Some(ValId(1)),
                expected: None,
                ordering: Ordering::SeqCst,
            },
        }],
    );
    let errs = validate(&cmpxchg_missing).expect_err("cmpxchg missing expected");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::TypeMismatch {
            detail,
            ..
        } if detail.contains("cmpxchg requires both val and expected")
    )));

    // CompareExchange with mismatched val/expected types must be rejected.
    let cmpxchg_mismatch = single_block_program(
        "atomic_cmpxchg_type_mismatch",
        vec![
            (ValId(0), Ty::Ptr),
            (ValId(1), Ty::I32),
            (ValId(2), Ty::I64),
        ],
        vec![Inst {
            results: vec![(ValId(3), Ty::I32)],
            op: Op::Atomic {
                op: AtomicOp::CompareExchange,
                addr: ValId(0),
                val: Some(ValId(1)),
                expected: Some(ValId(2)),
                ordering: Ordering::SeqCst,
            },
        }],
    );
    let errs = validate(&cmpxchg_mismatch).expect_err("cmpxchg type mismatch");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::TypeMismatch {
            detail,
            ..
        } if detail.contains("val/expected must be the same int type")
    )));

    // Well-formed cmpxchg is accepted.
    let cmpxchg_ok = single_block_program(
        "atomic_cmpxchg_ok",
        vec![
            (ValId(0), Ty::Ptr),
            (ValId(1), Ty::I32),
            (ValId(2), Ty::I32),
        ],
        vec![Inst {
            results: vec![(ValId(3), Ty::I32)],
            op: Op::Atomic {
                op: AtomicOp::CompareExchange,
                addr: ValId(0),
                val: Some(ValId(1)),
                expected: Some(ValId(2)),
                ordering: Ordering::SeqCst,
            },
        }],
    );
    assert!(validate(&cmpxchg_ok).is_ok());
}

#[test]
fn validate_accepts_wide_ops_and_capability_report_names_gaps() {
    let program = single_block_program(
        "wide",
        vec![
            (ValId(0), Ty::I128),
            (ValId(1), Ty::F64),
            (ValId(2), Ty::F64),
            (ValId(3), Ty::F64),
            (ValId(4), Ty::V128(LaneTy::I32)),
        ],
        vec![Inst {
            results: vec![(ValId(5), Ty::F64)],
            op: Op::Fma {
                a: ValId(1),
                b: ValId(2),
                c: ValId(3),
            },
        }],
    );
    assert!(validate(&program).is_ok());
    let weak = Target {
        id: TargetId::new("weak-consumer"),
        ptr_bytes: 8,
        endian: Endian::Little,
        stack_align: 16,
        red_zone_bytes: 0,
        simd_bytes: 0,
        max_fast_returns: 2,
        features: BTreeSet::new(),
    };
    let report = capability::report(&program, &weak);
    for feature in [Feature::I128Arith, Feature::Fma, Feature::Simd128] {
        assert!(
            report.missing.iter().any(|req| req.feature == feature),
            "missing {feature}"
        );
    }
    assert!(!report.is_supported());
    assert!(report.render().contains("missing on weak-consumer"));
    let host = capability::report(&program, &Target::aarch64_unknown_linux_gnu());
    assert!(host.is_supported());
    assert!(
        host.render()
            .contains("supported on aarch64-unknown-linux-gnu")
    );
}

#[test]
fn wasm32_consumer_profile_report_and_sizing_helpers() {
    // Consumer-side helpers: canonical sizing delegates to byte_size(8).
    assert_eq!(Ty::Ptr.byte_size(4), 4);
    assert_eq!(Ty::Ptr.byte_size(8), 8);
    assert_eq!(Ty::Ptr.canonical_byte_size(), 8);
    assert_eq!(crate::types::CANONICAL_PTR_BYTES, 8);
    assert_eq!(Ty::ptr_int_ty(4), Ty::I32);
    assert_eq!(Ty::ptr_int_ty(8), Ty::I64);

    let program = single_block_program(
        "wide_for_wasm32",
        vec![
            (ValId(0), Ty::I128),
            (ValId(1), Ty::F64),
            (ValId(2), Ty::F64),
            (ValId(3), Ty::F64),
            (ValId(4), Ty::V128(LaneTy::I32)),
            (ValId(5), Ty::I64),
            (ValId(6), Ty::I64),
        ],
        vec![
            Inst {
                results: vec![(ValId(7), Ty::F64)],
                op: Op::Fma {
                    a: ValId(1),
                    b: ValId(2),
                    c: ValId(3),
                },
            },
            Inst {
                results: vec![(ValId(8), Ty::I64), (ValId(9), Ty::I8)],
                op: Op::IntBinOvf {
                    op: crate::ir::IntOvfOp::SMulOvf,
                    lhs: ValId(5),
                    rhs: ValId(6),
                },
            },
        ],
    );
    // Target-independent validation accepts every feature the wasm32 consumer lacks.
    assert!(validate(&program).is_ok());
    assert_eq!(Target::by_id("wasm32").map(|t| t.ptr_bytes), Some(4));
    let report = capability::report(&program, &Target::wasm32());
    for feature in [
        Feature::I128Arith,
        Feature::Fma,
        Feature::Simd128,
        Feature::MulOvf64,
    ] {
        assert!(
            report.missing.iter().any(|req| req.feature == feature),
            "wasm32 missing {feature}"
        );
    }
    assert!(!report.is_supported());
    assert!(report.render().contains("missing on wasm32"));
    assert!(capability::report(&program, &Target::aarch64_unknown_linux_gnu()).is_supported());
}

#[test]
fn reject_invalid_memory_alignment() {
    let load_program = |name: &str, flags: MemFlags| {
        single_block_program(
            name,
            vec![(ValId(0), Ty::Ptr)],
            vec![Inst {
                results: vec![(ValId(1), Ty::I32)],
                op: Op::Load {
                    addr: ValId(0),
                    offset: 0,
                    ty: Ty::I32,
                    flags,
                },
            }],
        )
    };
    let store_program = |name: &str, flags: MemFlags| {
        single_block_program(
            name,
            vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I32)],
            vec![Inst {
                results: vec![],
                op: Op::Store {
                    addr: ValId(0),
                    offset: 0,
                    val: ValId(1),
                    flags,
                },
            }],
        )
    };
    let roundtrip = |program: &Program| {
        let encoded = to_string_pretty(program);
        let decoded = decode(&encoded).expect("codec accepts explicit alignment facts");
        assert_eq!(&decoded, program);
        decoded
    };

    for volatile in [false, true] {
        for bad in [0_u32, 3_u32] {
            let flags = MemFlags {
                align: AlignFact::Bytes(bad),
                volatile,
            };
            for program in [
                load_program("load_bad_align", flags),
                store_program("store_bad_align", flags),
            ] {
                let expected_func = program.name.clone();
                let decoded = roundtrip(&program);
                let errs = validate(&decoded).expect_err("invalid explicit alignment must fail");
                assert_eq!(
                    errs,
                    vec![ValidationError::InvalidMemAlign {
                        func: expected_func,
                        block: BlockId(0),
                        align: bad,
                    }]
                );
                assert!(
                    errs[0].to_string().contains(&bad.to_string()),
                    "{}",
                    errs[0]
                );
            }
        }

        for good in [
            AlignFact::Natural,
            AlignFact::Unaligned,
            AlignFact::Bytes(1),
            AlignFact::Bytes(4),
        ] {
            let flags = MemFlags {
                align: good,
                volatile,
            };
            for program in [
                load_program("load_good_align", flags),
                store_program("store_good_align", flags),
            ] {
                let decoded = roundtrip(&program);
                assert!(
                    validate(&decoded).is_ok(),
                    "expected valid alignment {good:?} (volatile={volatile})"
                );
            }
        }
    }
}
