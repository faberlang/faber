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
        } if detail.contains("atomic load must produce one signed result")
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
        } if detail.contains("val/expected must be the same signed type")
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
            (ValId(10), Ty::Ptr),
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
            Inst {
                results: vec![(ValId(11), Ty::I64)],
                op: Op::IntBinSat {
                    op: crate::ir::IntSatOp::SAddSat,
                    lhs: ValId(5),
                    rhs: ValId(6),
                },
            },
            Inst {
                results: vec![(ValId(12), Ty::I32)],
                op: Op::Atomic {
                    op: AtomicOp::Load,
                    addr: ValId(10),
                    val: None,
                    expected: None,
                    ordering: Ordering::SeqCst,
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
        Feature::Atomics,
        Feature::SaturatingArith,
    ] {
        assert!(
            report.missing.iter().any(|req| req.feature == feature),
            "wasm32 missing {feature}"
        );
        let mut enabled = Target::wasm32();
        enabled.features.insert(feature);
        let enabled_report = capability::report(&program, &enabled);
        assert!(
            enabled_report
                .required
                .iter()
                .any(|req| req.feature == feature)
        );
        assert!(
            !enabled_report
                .missing
                .iter()
                .any(|req| req.feature == feature)
        );
    }
    assert!(!report.is_supported());
    assert!(report.render().contains("missing on wasm32"));
    for native in [
        Target::aarch64_apple_darwin(),
        Target::aarch64_unknown_linux_gnu(),
        Target::x86_64_unknown_linux_gnu(),
        Target::x86_64_pc_windows_msvc(),
        Target::clif_host(),
    ] {
        assert!(capability::report(&program, &native).is_supported());
    }
}

#[test]
fn wasm32_capability_samples_report_each_feature() {
    use crate::ir::{FloatBinOp, IntBinOp, IntOvfOp, IntSatOp};

    let binary = |name: &str, ty: Ty, op: Op, results: Vec<(ValId, Ty)>| {
        single_block_program(
            name,
            vec![(ValId(0), ty), (ValId(1), ty)],
            vec![Inst { results, op }],
        )
    };
    let int_add = |name: &str, ty: Ty| {
        binary(
            name,
            ty,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: ValId(0),
                rhs: ValId(1),
            },
            vec![(ValId(2), ty)],
        )
    };
    let checked_mul = |name: &str, ty: Ty| {
        binary(
            name,
            ty,
            Op::IntBinOvf {
                op: IntOvfOp::SMulOvf,
                lhs: ValId(0),
                rhs: ValId(1),
            },
            vec![(ValId(2), ty), (ValId(3), Ty::I8)],
        )
    };
    let scalar = |name: &str, ty: Ty| single_block_program(name, vec![(ValId(0), ty)], vec![]);
    let float_params = vec![
        (ValId(0), Ty::F64),
        (ValId(1), Ty::F64),
        (ValId(2), Ty::F64),
    ];
    let fma = single_block_program(
        "fma",
        float_params.clone(),
        vec![Inst {
            results: vec![(ValId(3), Ty::F64)],
            op: Op::Fma {
                a: ValId(0),
                b: ValId(1),
                c: ValId(2),
            },
        }],
    );
    let fmul = single_block_program(
        "fmul",
        float_params,
        vec![Inst {
            results: vec![(ValId(3), Ty::F64)],
            op: Op::FloatBin {
                op: FloatBinOp::Mul,
                lhs: ValId(0),
                rhs: ValId(1),
            },
        }],
    );
    let memory = |name: &str, op: Op| {
        single_block_program(
            name,
            vec![(ValId(0), Ty::Ptr)],
            vec![Inst {
                results: vec![(ValId(1), Ty::I32)],
                op,
            }],
        )
    };
    let atomic = memory(
        "atomic_load",
        Op::Atomic {
            op: AtomicOp::Load,
            addr: ValId(0),
            val: None,
            expected: None,
            ordering: Ordering::SeqCst,
        },
    );
    let load = memory(
        "load",
        Op::Load {
            addr: ValId(0),
            offset: 0,
            ty: Ty::I32,
            flags: MemFlags::natural(),
        },
    );
    let sat = binary(
        "sadd_sat",
        Ty::I64,
        Op::IntBinSat {
            op: IntSatOp::SAddSat,
            lhs: ValId(0),
            rhs: ValId(1),
        },
        vec![(ValId(2), Ty::I64)],
    );
    let samples = [
        (
            Feature::I128Arith,
            int_add("i128_add", Ty::I128),
            int_add("i64_add", Ty::I64),
        ),
        (Feature::Fma, fma, fmul),
        (
            Feature::Simd128,
            scalar("v128_parameter", Ty::V128(LaneTy::I32)),
            scalar("i32_parameter", Ty::I32),
        ),
        (Feature::Atomics, atomic, load),
        (
            Feature::SaturatingArith,
            sat,
            int_add("i64_wrapping_add", Ty::I64),
        ),
        (
            Feature::MulOvf64,
            checked_mul("i64_smul_ovf", Ty::I64),
            checked_mul("i32_smul_ovf", Ty::I32),
        ),
    ];
    for (feature, missing, supported) in samples {
        assert!(validate(&missing).is_ok(), "{}", missing.name);
        assert!(validate(&supported).is_ok(), "{}", supported.name);
        let report = capability::report(&missing, &Target::wasm32());
        assert_eq!(
            report.missing,
            vec![capability::Requirement {
                feature,
                context: format!("fn {}", missing.name)
            }]
        );
        assert!(
            report
                .render()
                .contains(&format!("{} (fn {})", feature.name(), missing.name))
        );
        assert!(
            capability::report(&supported, &Target::wasm32()).is_supported(),
            "{}",
            supported.name
        );
        assert!(capability::report(&missing, &Target::aarch64_unknown_linux_gnu()).is_supported());
    }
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

#[test]
fn section_name_validation_accepts_authored_and_rejects_invalid() {
    use crate::program::{DataObject, Program};

    let data_program = |section: Option<&str>| Program {
        name: "data_section".to_owned(),
        data: vec![DataObject {
            id: DataId(0),
            name: "vec".to_owned(),
            align: 4,
            readonly: true,
            section: section.map(str::to_owned),
            bytes: vec![0, 0, 0, 0],
        }],
        imports: vec![],
        entries: vec![],
        functions: vec![],
    };

    let fn_program = |section: Option<&str>| {
        let mut p = single_block_program("fn_section", vec![], vec![]);
        p.functions[0].section = section.map(str::to_owned);
        p
    };

    for valid in [
        None,
        Some(".isr_vector"),
        Some(".ramfunc"),
        Some(".rodata"),
        Some("__DATA,__const"),
        Some(".rdata$zzz"),
    ] {
        for program in [data_program(valid), fn_program(valid)] {
            let encoded = to_string_pretty(&program);
            let decoded = decode(&encoded).expect("codec accepts valid section");
            assert_eq!(decoded, program);
            assert!(
                validate(&decoded).is_ok(),
                "expected valid section {valid:?} on {}",
                program.name
            );
        }
    }

    for invalid in ["", " ", "\t", ".a b", ".a\nb", ".a\0b", "\x7f", ".séct"] {
        let dp = data_program(Some(invalid));
        let d_encoded = to_string_pretty(&dp);
        let d_decoded = decode(&d_encoded).expect("codec preserves raw UTF-8 section");
        assert_eq!(d_decoded, dp);
        assert_eq!(
            validate(&d_decoded).expect_err("invalid data section must fail"),
            vec![ValidationError::InvalidSection {
                owner: "data0".to_owned(),
                section: invalid.to_owned(),
            }],
            "data section {invalid:?}"
        );

        let fp = fn_program(Some(invalid));
        let f_encoded = to_string_pretty(&fp);
        let f_decoded = decode(&f_encoded).expect("codec preserves raw UTF-8 section");
        assert_eq!(f_decoded, fp);
        assert_eq!(
            validate(&f_decoded).expect_err("invalid fn section must fail"),
            vec![ValidationError::InvalidSection {
                owner: "fn0".to_owned(),
                section: invalid.to_owned(),
            }],
            "fn section {invalid:?}"
        );
    }
}

#[test]
fn call_conv_and_entry_and_import_return_arity_rules() {
    use crate::program::{Entry, EntryKind, Import};

    let make_fn = |cc: CallConv, rets: Vec<Ty>| Program {
        name: "cc_fn".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "exp".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![],
                rets: rets.clone(),
                cc,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![],
                insts: rets
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| Inst {
                        results: vec![(ValId(i as u32), *ty)],
                        op: Op::Const(crate::ir::Constant::I32(0)),
                    })
                    .collect(),
                term: Term::Return {
                    vals: (0..rets.len() as u32).map(ValId).collect(),
                },
            }],
        }],
    };

    // FaberFast allows 2-value returns on internal and Faber-facing exported functions.
    assert!(validate(&make_fn(CallConv::FaberFast, vec![Ty::I32, Ty::I32])).is_ok());
    // FaberFast rejects 3-value returns.
    let errs = validate(&make_fn(
        CallConv::FaberFast,
        vec![Ty::I32, Ty::I32, Ty::I32],
    ))
    .expect_err("fast with 3 rets must fail");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::TooManyReturns {
            cc: CallConv::FaberFast,
            count: 3,
            limit: 2,
            ..
        }
    )));
    // PlatformC rejects 2-value returns.
    let errs = validate(&make_fn(CallConv::PlatformC, vec![Ty::I32, Ty::I32]))
        .expect_err("c with 2 rets must fail");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::TooManyReturns {
            cc: CallConv::PlatformC,
            count: 2,
            limit: 1,
            ..
        }
    )));

    // Imports allow at most 1 return regardless of cc in schema 1.
    for cc in [CallConv::PlatformC, CallConv::FaberFast] {
        let ok_imp = Program {
            name: "imp_ok".to_owned(),
            data: vec![],
            imports: vec![Import {
                id: ImportId(0),
                name: "rt_fn".to_owned(),
                sig: Sig {
                    params: vec![],
                    rets: vec![Ty::I32],
                    cc,
                },
            }],
            entries: vec![],
            functions: vec![],
        };
        assert!(validate(&ok_imp).is_ok(), "import 1 ret with {cc:?}");

        let bad_imp = Program {
            name: "imp_bad".to_owned(),
            data: vec![],
            imports: vec![Import {
                id: ImportId(0),
                name: "rt_fn".to_owned(),
                sig: Sig {
                    params: vec![],
                    rets: vec![Ty::I32, Ty::I8],
                    cc,
                },
            }],
            entries: vec![],
            functions: vec![],
        };
        assert_eq!(
            validate(&bad_imp).expect_err("import 2 rets must fail"),
            vec![ValidationError::TooManyReturns {
                func: "rt_fn".to_owned(),
                cc,
                count: 2,
                limit: 1,
            }]
        );
    }

    // CallIndirect enforces cc.max_returns().
    let indirect_fn = |cc: CallConv, rets: Vec<Ty>| {
        single_block_program(
            "indirect",
            vec![(ValId(0), Ty::Ptr)],
            vec![Inst {
                results: rets
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| (ValId(1 + i as u32), *ty))
                    .collect(),
                op: Op::CallIndirect {
                    callee: ValId(0),
                    sig: Sig {
                        params: vec![],
                        rets,
                        cc,
                    },
                    args: vec![],
                },
            }],
        )
    };
    assert!(validate(&indirect_fn(CallConv::FaberFast, vec![Ty::I32, Ty::I8])).is_ok());
    let errs = validate(&indirect_fn(CallConv::PlatformC, vec![Ty::I32, Ty::I8]))
        .expect_err("call.indirect c with 2 rets must fail");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::TooManyReturns {
            cc: CallConv::PlatformC,
            count: 2,
            limit: 1,
            ..
        }
    )));
}

#[test]
fn block_hint_is_purely_advisory() {
    let normal = single_block_program("hinted", vec![(ValId(0), Ty::I32)], vec![]);
    let mut cold = normal.clone();
    cold.functions[0].blocks[0].hint = BlockHint::Cold;

    assert!(validate(&normal).is_ok());
    assert!(validate(&cold).is_ok());
    let target = Target::aarch64_unknown_linux_gnu();
    assert_eq!(
        capability::report(&normal, &target),
        capability::report(&cold, &target)
    );
}

#[test]
fn import_signature_conflicts_are_rejected() {
    use crate::program::Import;

    let base_sig = Sig {
        params: vec![Ty::Ptr, Ty::Ptr],
        rets: vec![Ty::I8],
        cc: CallConv::PlatformC,
    };

    // Identical signatures declared under distinct ImportIds are accepted.
    let same_sig = Program {
        name: "imp_same".to_owned(),
        data: vec![],
        imports: vec![
            Import {
                id: ImportId(0),
                name: "__faber_rt_v1_text_eq".to_owned(),
                sig: base_sig.clone(),
            },
            Import {
                id: ImportId(1),
                name: "__faber_rt_v1_text_eq".to_owned(),
                sig: base_sig.clone(),
            },
        ],
        entries: vec![],
        functions: vec![],
    };
    assert!(validate(&same_sig).is_ok());

    let conflicts = [
        (
            "param_count",
            Sig {
                params: vec![Ty::Ptr],
                rets: vec![Ty::I8],
                cc: CallConv::PlatformC,
            },
        ),
        (
            "param_type",
            Sig {
                params: vec![Ty::Ptr, Ty::I64],
                rets: vec![Ty::I8],
                cc: CallConv::PlatformC,
            },
        ),
        (
            "ret_type",
            Sig {
                params: vec![Ty::Ptr, Ty::Ptr],
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
        ),
        (
            "call_conv",
            Sig {
                params: vec![Ty::Ptr, Ty::Ptr],
                rets: vec![Ty::I8],
                cc: CallConv::FaberFast,
            },
        ),
    ];

    for (label, conflicting_sig) in conflicts {
        let program = Program {
            name: format!("imp_conflict_{label}"),
            data: vec![],
            imports: vec![
                Import {
                    id: ImportId(0),
                    name: "__faber_rt_v1_text_eq".to_owned(),
                    sig: base_sig.clone(),
                },
                Import {
                    id: ImportId(1),
                    name: "__faber_rt_v1_text_eq".to_owned(),
                    sig: conflicting_sig,
                },
            ],
            entries: vec![],
            functions: vec![],
        };
        let errs = validate(&program).expect_err(label);
        assert!(
            errs.iter().any(|e| matches!(
                e,
                ValidationError::TypeMismatch {
                    func,
                    block: BlockId(0),
                    detail,
                } if func == "__faber_rt_v1_text_eq" && detail.contains("conflicting signature")
            )),
            "{label}: {errs:?}"
        );
    }
}

#[test]
fn func_addr_validates_target_and_result_type() {
    let mut ok = single_block_program("fa_ok", vec![], vec![]);
    ok.functions[0].sig.rets = vec![Ty::Ptr];
    ok.functions[0].blocks[0].insts.push(Inst {
        results: vec![(ValId(0), Ty::Ptr)],
        op: Op::FuncAddr(FuncId(0)),
    });
    ok.functions[0].blocks[0].term = Term::Return {
        vals: vec![ValId(0)],
    };
    assert!(validate(&ok).is_ok());

    let mut bad_callee = ok.clone();
    bad_callee.functions[0].blocks[0].insts[0].op = Op::FuncAddr(FuncId(99));
    let errs = validate(&bad_callee).expect_err("unknown func.addr target");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::UnknownCallee {
            callee: FuncId(99),
            ..
        }
    )));

    let mut bad_ty = ok;
    bad_ty.functions[0].sig.rets = vec![Ty::I64];
    bad_ty.functions[0].blocks[0].insts[0].results = vec![(ValId(0), Ty::I64)];
    let errs = validate(&bad_ty).expect_err("func.addr must return ptr");
    assert!(
        errs.iter()
            .any(|e| matches!(e, ValidationError::TypeMismatch { .. }))
    );
}
