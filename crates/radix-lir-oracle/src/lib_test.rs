use super::*;
use radix_lir::{
    AlignFact, Block, BlockHint, CallConv, CmpOp, ConvertOp, DataObject, Feature, Function, Inst,
    IntBinOp, IntOvfOp, MemFlags, Ordering, Program, Sig, SlotKind, StackSlot, Target, Ty,
    ValidationError, sexp, validate,
};

#[test]
fn wasm32_memory_suite_matches_controlled_one_page() {
    let mut program = sexp::decode(include_str!(
        "../../../emitters/wasm32/tests/memory_suite.lir"
    ))
    .expect("decode shared wasm32 memory fixture");
    // The oracle reserves 16 bytes before data; size this object so its
    // address space matches the single-page Wasm fixture exactly.
    program.data.push(DataObject {
        id: DataId(0),
        name: "memory".to_owned(),
        align: 1,
        readonly: false,
        section: None,
        bytes: vec![0; 65520],
    });
    let valid = validate(&program).expect("validate memory fixture");
    let mut host = NoopHost;
    let call = |id, args: &[Scalar], host: &mut NoopHost| {
        run_for_target(&valid, &Target::wasm32(), FuncId(id), args, host)
    };
    assert_eq!(
        call(0, &[Scalar::I64(0xffff_ffff), Scalar::I64(2)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I64(1)])
    );
    assert_eq!(
        call(1, &[Scalar::I64(101), Scalar::I32(12345)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I32(12345)])
    );
    assert_eq!(
        call(2, &[Scalar::I64(65535), Scalar::I8(127)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I8(127)])
    );
    assert_eq!(
        call(
            3,
            &[Scalar::I64(100), Scalar::I64(0x1_0000_0007)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(7)])
    );
    assert_eq!(
        call(4, &[Scalar::I64(100), Scalar::I64(123456)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I64(123456)])
    );
    assert_eq!(
        call(
            5,
            &[Scalar::I64(100), Scalar::I64(0x1_0000_0007)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(0x5566_7788_0000_0007)])
    );
    assert_eq!(
        call(6, &[Scalar::I64(32)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I64(32)])
    );
    assert_eq!(
        call(7, &[Scalar::I8(0), Scalar::I64(0)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I32(42)])
    );
    assert!(matches!(
        call(7, &[Scalar::I8(1), Scalar::I64(0)], &mut host),
        Err(OracleError::InvalidMemoryAccess { .. })
    ));
    assert_eq!(
        call(8, &[Scalar::I64(-1)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I8(0)])
    );
    assert!(matches!(
        call(1, &[Scalar::I64(1), Scalar::I32(42)], &mut host),
        Err(OracleError::InvalidMemoryAccess { .. })
    ));
    assert!(matches!(
        call(1, &[Scalar::I64(65535), Scalar::I32(42)], &mut host),
        Err(OracleError::InvalidMemoryAccess { .. })
    ));
}

/// Demonstrates Faber's exact-in-the-ether `(a + 1) - 1` pattern:
/// hot path runs native `i64` `sadd.ovf`; on overflow, cold block replays in `i128`
/// and recovers `i64::MAX` without trapping!
#[test]
fn fast_store_hot_cold_exact_replay_recovers_i64_max() {
    let program = Program {
        name: "fast_store_replay".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "inc_dec".to_owned(),
            sig: Sig {
                params: vec![Ty::I64],
                rets: vec![Ty::I64],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![
                // bb0 (hot): (a + 1) - 1 in i64 with overflow check
                Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(1), Ty::I64)],
                            op: Op::Const(Constant::I64(1)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::I64), (ValId(3), Ty::I8)],
                            op: Op::IntBinOvf {
                                op: IntOvfOp::SAddOvf,
                                lhs: ValId(0),
                                rhs: ValId(1),
                            },
                        },
                    ],
                    term: Term::Branch {
                        cond: ValId(3),
                        then_bb: BlockId(2),
                        then_args: vec![],
                        else_bb: BlockId(1),
                        else_args: vec![ValId(2)],
                    },
                },
                // bb1 (hot): subtract 1 and return
                Block {
                    id: BlockId(1),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(4), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(5), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Sub,
                            lhs: ValId(4),
                            rhs: ValId(1),
                        },
                    }],
                    term: Term::Return {
                        vals: vec![ValId(5)],
                    },
                },
                // bb2 (cold): exact i128 replay of (a + 1) - 1
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Cold,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(6), Ty::I128)],
                            op: Op::Convert {
                                op: ConvertOp::SExt,
                                src: ValId(0),
                                dst: Ty::I128,
                            },
                        },
                        Inst {
                            results: vec![(ValId(7), Ty::I128)],
                            op: Op::Const(Constant::I128(1)),
                        },
                        Inst {
                            results: vec![(ValId(8), Ty::I128)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: ValId(6),
                                rhs: ValId(7),
                            },
                        },
                        Inst {
                            results: vec![(ValId(9), Ty::I128)],
                            op: Op::IntBin {
                                op: IntBinOp::Sub,
                                lhs: ValId(8),
                                rhs: ValId(7),
                            },
                        },
                        Inst {
                            results: vec![(ValId(10), Ty::I64)],
                            op: Op::Convert {
                                op: ConvertOp::Trunc,
                                src: ValId(9),
                                dst: Ty::I64,
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(10)],
                    },
                },
            ],
        }],
    };

    // Round-trip through `+++ sexp lir` before validating and running.
    let encoded = sexp::to_string_pretty(&program);
    let decoded = sexp::decode(&encoded).expect("decode sexp lir");
    let validated = validate(&decoded).expect("validate lir");

    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(41)], &mut host).expect("hot path"),
        Outcome::Returned(vec![Scalar::I64(41)])
    );
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(i64::MAX)], &mut host).expect("cold replay"),
        Outcome::Returned(vec![Scalar::I64(i64::MAX)])
    );
}

/// Demonstrates multi-return `⇥` error channel `(payload, err_tag)` + `StackSlot` I/O.
#[test]
fn multi_return_error_channel_and_stack_slot() {
    let program = Program {
        name: "div_error_channel".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "divide".to_owned(),
            sig: Sig {
                params: vec![Ty::I64, Ty::I64],
                rets: vec![Ty::I64, Ty::I32],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![StackSlot {
                id: SlotId(0),
                size: 8,
                align: 8,
                kind: SlotKind::Local,
            }],
            blocks: vec![
                Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(2), Ty::I64)],
                            op: Op::Const(Constant::I64(0)),
                        },
                        Inst {
                            results: vec![(ValId(3), Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::Eq,
                                lhs: ValId(1),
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
                    hint: BlockHint::Cold,
                    params: vec![],
                    insts: vec![Inst {
                        results: vec![(ValId(4), Ty::I32)],
                        op: Op::Const(Constant::I32(1)),
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2), ValId(4)],
                    },
                },
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(5), Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::SDivFloor,
                                lhs: ValId(0),
                                rhs: ValId(1),
                            },
                        },
                        Inst {
                            results: vec![(ValId(6), Ty::Ptr)],
                            op: Op::StackAddr(SlotId(0)),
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
                        Inst {
                            results: vec![(ValId(7), Ty::I64)],
                            op: Op::Load {
                                addr: ValId(6),
                                offset: 0,
                                ty: Ty::I64,
                                flags: MemFlags::natural(),
                            },
                        },
                        Inst {
                            results: vec![(ValId(8), Ty::I32)],
                            op: Op::Const(Constant::I32(0)),
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(7), ValId(8)],
                    },
                },
            ],
        }],
    };

    let validated = validate(&program).expect("validate lir");
    let mut host = NoopHost;
    // Flooring division: -7 / 2 == -4, err_tag == 0
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(-7), Scalar::I64(2)],
            &mut host
        )
        .expect("ok divide"),
        Outcome::Returned(vec![Scalar::I64(-4), Scalar::I32(0)])
    );
    // Divide by zero returns error tag 1 without trapping
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(7), Scalar::I64(0)],
            &mut host
        )
        .expect("err divide"),
        Outcome::Returned(vec![Scalar::I64(0), Scalar::I32(1)])
    );
}

#[test]
fn store_into_readonly_data_object_returns_invalid_memory_access() {
    let program = Program {
        name: "store_to_ro_data".to_owned(),
        data: vec![DataObject {
            id: DataId(0),
            name: "lit".to_owned(),
            align: 1,
            readonly: true,
            section: None,
            bytes: vec![0x41, 0x42, 0x43, 0x44],
        }],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "corrupt".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(0), Ty::Ptr)],
                        op: Op::DataAddr(DataId(0)),
                    },
                    Inst {
                        results: vec![(ValId(1), Ty::I8)],
                        op: Op::Const(Constant::I8(0x5a)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(0),
                            offset: 0,
                            val: ValId(1),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Return { vals: vec![] },
            }],
        }],
    };

    let validated = validate(&program).expect("validate lir");
    let mut host = NoopHost;
    let err = run(&validated, FuncId(0), &[], &mut host).expect_err("must reject store to data");
    assert!(matches!(err, OracleError::InvalidMemoryAccess { .. }));
}

#[test]
fn zero_length_memzero_into_readonly_data_object_returns() {
    let program = Program {
        name: "memzero_len0_ro_data".to_owned(),
        data: vec![DataObject {
            id: DataId(0),
            name: "lit".to_owned(),
            align: 1,
            readonly: true,
            section: None,
            bytes: vec![0x41, 0x42, 0x43, 0x44],
        }],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "noop_zero".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(0), Ty::Ptr)],
                        op: Op::DataAddr(DataId(0)),
                    },
                    Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Const(Constant::I64(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::MemZero {
                            dst: ValId(0),
                            len: ValId(1),
                        },
                    },
                ],
                term: Term::Return { vals: vec![] },
            }],
        }],
    };

    let validated = validate(&program).expect("validate lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host).expect("zero-length memzero is a no-op"),
        Outcome::Returned(vec![])
    );
}

#[test]
fn memzero_huge_length_returns_invalid_memory_access_without_panicking() {
    let program = Program {
        name: "memzero_oob".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "huge_zero".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![StackSlot {
                id: SlotId(0),
                size: 8,
                align: 8,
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
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Const(Constant::I64(i64::MAX)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::MemZero {
                            dst: ValId(0),
                            len: ValId(1),
                        },
                    },
                ],
                term: Term::Return { vals: vec![] },
            }],
        }],
    };

    let validated = validate(&program).expect("validate lir");
    let mut host = NoopHost;
    let err = run(&validated, FuncId(0), &[], &mut host).expect_err("must reject oob memzero");
    assert!(matches!(err, OracleError::InvalidMemoryAccess { .. }));
}

/// Canonical pointers are `Ptr <-> I64` and `PtrAdd` takes `I64`. `I32` forms are rejected.
/// Validation accepts `MulOvf64`; a weaker consumer target reports it missing.
#[test]
fn canonical_ptr_bitcast_and_consumer_capability_report() {
    let bitcast_ok = Program {
        name: "wasm_ptr_bitcast".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "ptr_roundtrip".to_owned(),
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
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src: ValId(0),
                        dst: Ty::I64,
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(1)],
                },
            }],
        }],
    };

    let validated = validate(&bitcast_ok).expect("ptr<->i64 bitcast valid");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::Ptr(0x1234_0000_0000)],
            &mut host
        )
        .expect("run bitcast"),
        Outcome::Returned(vec![Scalar::I64(0x1234_0000_0000)])
    );

    let mut bitcast_bad = bitcast_ok.clone();
    bitcast_bad.functions[0].sig.rets = vec![Ty::I32];
    bitcast_bad.functions[0].blocks[0].insts[0] = Inst {
        results: vec![(ValId(1), Ty::I32)],
        op: Op::Convert {
            op: ConvertOp::Bitcast,
            src: ValId(0),
            dst: Ty::I32,
        },
    };
    assert!(
        validate(&bitcast_bad).is_err(),
        "ptr<->i32 bitcast is invalid"
    );

    // `CallIndirect` carries an explicit call-site signature and round-trips through sexp.
    let indirect_prog = Program {
        name: "wasm_call_indirect".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "dispatch".to_owned(),
            sig: Sig {
                params: vec![Ty::Ptr, Ty::I32],
                rets: vec![Ty::I32],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I32)],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I32)],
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
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
    };
    assert!(validate(&indirect_prog).is_ok());
    let decoded = sexp::decode(&sexp::to_string_pretty(&indirect_prog)).expect("decode");
    assert_eq!(decoded, indirect_prog);

    // Validation accepts 64-bit `SMulOvf`. A consumer without the feature hears that by name.
    let mul_ovf64 = Program {
        name: "wasm_mul_ovf64".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "mul64".to_owned(),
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
        }],
    };
    validate(&mul_ovf64).expect("validation accepts mul-ovf-64");
    let weak = Target {
        id: radix_lir::TargetId::new("weak-consumer"),
        ptr_bytes: 8,
        endian: radix_lir::Endian::Little,
        stack_align: 16,
        red_zone_bytes: 0,
        simd_bytes: 0,
        max_fast_returns: 2,
        features: std::collections::BTreeSet::new(),
    };
    let report = radix_lir::capability::report(&mul_ovf64, &weak);
    assert!(
        report
            .missing
            .iter()
            .any(|req| req.feature == Feature::MulOvf64)
    );
    assert!(report.render().contains("missing on weak-consumer"));
    assert!(
        radix_lir::capability::report(&mul_ovf64, &Target::aarch64_apple_darwin()).is_supported()
    );
}

/// Verifies CFG dominance rejection, volatile MMIO + fence + section round-trip,
/// and strict `PtrAdd` offset width checking.
#[test]
fn dominance_mem_flags_section_and_ptr_add_width() {
    // Non-dominating sibling use: bb0 branches to bb1/bb2; bb2 defines v2; bb1 uses v2.
    let bad_dom = Program {
        name: "bad_dom".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "bad_dom".to_owned(),
            sig: Sig {
                params: vec![Ty::I8],
                rets: vec![Ty::I64],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![
                Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I8)],
                    insts: vec![],
                    term: Term::Branch {
                        cond: ValId(0),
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
                    insts: vec![],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                },
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::Const(Constant::I64(7)),
                    }],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                },
            ],
        }],
    };
    let dom_errs = validate(&bad_dom).expect_err("non-dominating use must fail");
    assert!(dom_errs.iter().any(|e| matches!(
        e,
        ValidationError::UndefinedValue {
            block: BlockId(1),
            val: ValId(2),
            ..
        }
    )));

    // Volatile MMIO load/store + fence + linker sections round-trip. `PtrAdd` offset is `I64`.
    let mmio = Program {
        name: "mmio_demo".to_owned(),
        data: vec![DataObject {
            id: DataId(0),
            name: "vectors".to_owned(),
            align: 4,
            readonly: true,
            section: Some(".isr_vector".to_owned()),
            bytes: vec![1, 2, 3, 4],
        }],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "poll_reg".to_owned(),
            sig: Sig {
                params: vec![Ty::Ptr, Ty::I64],
                rets: vec![Ty::I32],
                cc: CallConv::FaberFast,
            },
            section: Some(".text.isr".to_owned()),
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(2), Ty::Ptr)],
                        op: Op::PtrAdd {
                            base: ValId(0),
                            offset: ValId(1),
                        },
                    },
                    Inst {
                        results: vec![],
                        op: Op::Fence(Ordering::AcqRel),
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(2),
                            offset: 0,
                            ty: Ty::I32,
                            flags: MemFlags::volatile(AlignFact::Natural),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(3)],
                },
            }],
        }],
    };
    assert!(validate(&mmio).is_ok());
    let decoded = sexp::decode(&sexp::to_string_pretty(&mmio)).expect("decode mmio sexp");
    assert_eq!(decoded, mmio);
    assert!(!sexp::to_string_pretty(&mmio).contains("(target"));

    let mut bad_ptr_add = mmio.clone();
    bad_ptr_add.functions[0].sig.params = vec![Ty::Ptr, Ty::I32];
    bad_ptr_add.functions[0].blocks[0].params = vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I32)];
    assert!(
        validate(&bad_ptr_add).is_err(),
        "i32 ptr.add offset is invalid"
    );
}

/// One canonical `ValidatedLir` runs under both widths: `run` (8-byte) keeps the
/// upper 32 bits of `Ptr <-> I64`, `PtrAdd`, and a stored `Ty::Ptr`;
/// `run_for_target(&Target::wasm32())` (4-byte) narrows/zero-extends them.
#[test]
fn wasm32_run_for_target_narrows_ptr_bitcast_ptradd_and_load_store() {
    let inst = |id: u32, ty: Ty, op: Op| Inst {
        results: vec![(ValId(id), ty)],
        op,
    };
    let program = Program {
        name: "ptr_width_probe".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "probe".to_owned(),
            sig: Sig {
                params: vec![Ty::I64, Ty::I64],
                rets: vec![Ty::I64, Ty::I64],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![StackSlot {
                id: SlotId(0),
                size: 8,
                align: 8,
                kind: SlotKind::Local,
            }],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64), (ValId(10), Ty::I64)],
                insts: vec![
                    inst(
                        1,
                        Ty::Ptr,
                        Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ValId(0),
                            dst: Ty::Ptr,
                        },
                    ),
                    inst(
                        2,
                        Ty::I64,
                        Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ValId(1),
                            dst: Ty::I64,
                        },
                    ),
                    inst(3, Ty::Ptr, Op::StackAddr(SlotId(0))),
                    inst(11, Ty::I64, Op::Const(Constant::I64(0x5566_7788_0000_0000))),
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(3),
                            offset: 0,
                            val: ValId(11),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(3),
                            offset: 0,
                            val: ValId(1),
                            flags: MemFlags::natural(),
                        },
                    },
                    inst(
                        4,
                        Ty::Ptr,
                        Op::Load {
                            addr: ValId(3),
                            offset: 0,
                            ty: Ty::Ptr,
                            flags: MemFlags::natural(),
                        },
                    ),
                    inst(
                        5,
                        Ty::I64,
                        Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ValId(4),
                            dst: Ty::I64,
                        },
                    ),
                    inst(
                        7,
                        Ty::Ptr,
                        Op::PtrAdd {
                            base: ValId(1),
                            offset: ValId(10),
                        },
                    ),
                    inst(
                        8,
                        Ty::I64,
                        Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ValId(7),
                            dst: Ty::I64,
                        },
                    ),
                    inst(
                        9,
                        Ty::I64,
                        Op::Convert {
                            op: ConvertOp::Bitcast,
                            src: ValId(3),
                            dst: Ty::I64,
                        },
                    ),
                    inst(
                        12,
                        Ty::I64,
                        Op::Load {
                            addr: ValId(3),
                            offset: 0,
                            ty: Ty::I64,
                            flags: MemFlags::natural(),
                        },
                    ),
                ],
                term: Term::Return {
                    vals: vec![ValId(5), ValId(8)],
                },
            }],
        }],
    };
    let validated = validate(&program).expect("canonical validate");
    let input = 0x1234_0000_0000_0020i64;
    let mut host = NoopHost;

    let Outcome::Returned(canon) = run(
        &validated,
        FuncId(0),
        &[Scalar::I64(input), Scalar::I64(0x1_0000_0004)],
        &mut host,
    )
    .expect("canonical run") else {
        panic!("canonical run must return");
    };
    assert_eq!(
        canon[0],
        Scalar::I64(input),
        "8-byte Ptr->I64 keeps upper bits"
    );
    assert_eq!(
        canon[1],
        Scalar::I64(input.wrapping_add(0x1_0000_0004)),
        "8-byte PtrAdd keeps upper bits"
    );

    let Outcome::Returned(narrowed) = run_for_target(
        &validated,
        &Target::wasm32(),
        FuncId(0),
        &[Scalar::I64(input), Scalar::I64(0x1_0000_0004)],
        &mut host,
    )
    .expect("wasm32 run") else {
        panic!("wasm32 run must return");
    };
    let low = i64::from(input as u32);
    assert_eq!(
        narrowed[0],
        Scalar::I64(low),
        "4-byte Ptr->I64 zero-extends and Load transfers 4 bytes"
    );
    assert_eq!(
        narrowed[1],
        Scalar::I64(low + 4),
        "4-byte PtrAdd wraps offset to 32 bits"
    );
    // Return the original i64 alongside the raw slot. A narrow store must leave
    // the upper four sentinel bytes intact, even though the slot is eight bytes.
    let mut store_probe = program.clone();
    store_probe.functions[0].blocks[0].term = Term::Return {
        vals: vec![ValId(0), ValId(12)],
    };
    let store_probe = validate(&store_probe).expect("validate store probe");
    let args = [Scalar::I64(input), Scalar::I64(0)];
    assert_eq!(
        run(&store_probe, FuncId(0), &args, &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I64(input), Scalar::I64(input)])
    );
    assert_eq!(
        run_for_target(&store_probe, &Target::wasm32(), FuncId(0), &args, &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I64(input), Scalar::I64(0x5566_7788_0000_0020)])
    );

    // A slot-zero ID encodes generation in the high word and slot + 1 in the
    // low word. Show the collision directly, independently of load/store.
    let mut id_probe = program.clone();
    id_probe.functions[0].blocks[0].term = Term::Return {
        vals: vec![ValId(0), ValId(2)],
    };
    let id_probe = validate(&id_probe).expect("validate ID probe");
    for generation in [1_i64, 2] {
        let id = (generation << 32) | 1;
        let args = [Scalar::I64(id), Scalar::I64(0)];
        assert_eq!(
            run(&id_probe, FuncId(0), &args, &mut host).unwrap(),
            Outcome::Returned(vec![Scalar::I64(id), Scalar::I64(id)])
        );
        assert_eq!(
            run_for_target(&id_probe, &Target::wasm32(), FuncId(0), &args, &mut host).unwrap(),
            Outcome::Returned(vec![Scalar::I64(id), Scalar::I64(1)])
        );
    }

    // Address wrapping is independent of the opaque ID representation.
    for (base, offset, canonical, wasm) in [
        (0_i64, 0_i64, 0_i64, 0_i64),
        (0, -1, -1, 0xffff_ffff),
        (0xffff_ffff, 1, 0x1_0000_0000, 0),
    ] {
        let args = [Scalar::I64(base), Scalar::I64(offset)];
        let Outcome::Returned(native) = run(&validated, FuncId(0), &args, &mut host).unwrap()
        else {
            panic!("canonical address run")
        };
        let Outcome::Returned(narrow) =
            run_for_target(&validated, &Target::wasm32(), FuncId(0), &args, &mut host).unwrap()
        else {
            panic!("wasm address run")
        };
        assert_eq!(native[1], Scalar::I64(canonical));
        assert_eq!(narrow[1], Scalar::I64(wasm));
    }
}

#[test]
fn abi_conformance_fixtures_decode_validate_and_run_in_oracle() {
    fn strip_lir_header(src: &str) -> &str {
        src.strip_prefix("+++ sexp lir\n").unwrap_or(src)
    }

    let spilled_int = strip_lir_header(include_str!("../../../fixtures/lir/abi-spilled-int.lir"));
    let spilled_int_prog = sexp::decode(spilled_int).expect("decode abi-spilled-int.lir");
    let spilled_int_valid = validate(&spilled_int_prog).expect("validate abi-spilled-int.lir");
    let mut host = NoopHost;
    let Outcome::Returned(int_vals) =
        run(&spilled_int_valid, FuncId(1), &[], &mut host).expect("run spilled_int_caller")
    else {
        panic!("spilled_int_caller trapped");
    };
    let expected_int: i64 = 101i64
        .wrapping_add(202 * 2)
        .wrapping_add(4660 * 3)
        .wrapping_add(90 * 4)
        .wrapping_add(268_443_648 * 5)
        .wrapping_add(606 * 6)
        .wrapping_add(707 * 7)
        .wrapping_add(13_398 * 8)
        .wrapping_add(126 * 9)
        .wrapping_add(11_085 * 10)
        .wrapping_add(324_478_056 * 11)
        .wrapping_add(72_623_859_790_382_856i64.wrapping_mul(12));
    assert_eq!(
        int_vals,
        vec![Scalar::I64(expected_int), Scalar::I32(23_130)]
    );

    let spilled_mixed =
        strip_lir_header(include_str!("../../../fixtures/lir/abi-spilled-mixed.lir"));
    let spilled_mixed_prog = sexp::decode(spilled_mixed).expect("decode abi-spilled-mixed.lir");
    let spilled_mixed_valid =
        validate(&spilled_mixed_prog).expect("validate abi-spilled-mixed.lir");
    let Outcome::Returned(mixed_vals) = run(
        &spilled_mixed_valid,
        FuncId(1),
        &[Scalar::Ptr(0)],
        &mut host,
    )
    .expect("run call_with_out_param") else {
        panic!("call_with_out_param trapped");
    };
    let expected_sum: i64 = 101i64
        .wrapping_add(202)
        .wrapping_add(4_660)
        .wrapping_add(90)
        .wrapping_add(1.25_f64.to_bits().cast_signed())
        .wrapping_add(i64::from(2.5_f32.to_bits()))
        .wrapping_add(i64::from(9.75_f32.to_bits()))
        .wrapping_add(11_085)
        .wrapping_add(10.625_f64.to_bits().cast_signed())
        .wrapping_add(60)
        .wrapping_add(324_478_056)
        .wrapping_add(244_837_814_042_640)
        .wrapping_add(72_623_859_790_382_856);
    assert_eq!(
        mixed_vals,
        vec![Scalar::I64(expected_sum.wrapping_mul(2)), Scalar::I32(7)]
    );

    let large_frames = strip_lir_header(include_str!("../../../fixtures/lir/abi-large-frames.lir"));
    let large_frames_prog = sexp::decode(large_frames).expect("decode abi-large-frames.lir");
    let large_frames_valid = validate(&large_frames_prog).expect("validate abi-large-frames.lir");
    let expected_frame = 42i64
        .wrapping_add(0x1122_3344_5566_7788)
        .wrapping_add(0x0102_0304_0506_0708);
    for fid in [FuncId(0), FuncId(1), FuncId(2)] {
        let Outcome::Returned(vals) =
            run(&large_frames_valid, fid, &[Scalar::I64(42)], &mut host).expect("run frame fn")
        else {
            panic!("frame fn {fid:?} trapped");
        };
        assert_eq!(vals, vec![Scalar::I64(expected_frame)]);
    }

    let c_interop = strip_lir_header(include_str!("../../../fixtures/lir/abi-c-interop.lir"));
    let c_interop_prog = sexp::decode(c_interop).expect("decode abi-c-interop.lir");
    assert!(validate(&c_interop_prog).is_ok());
}

#[test]
fn func_addr_globals_and_i128_fixtures_roundtrip_and_run_in_oracle() {
    fn strip_lir_header(src: &str) -> &str {
        src.strip_prefix("+++ sexp lir\n").unwrap_or(src)
    }

    let fa_src = strip_lir_header(include_str!("../../../fixtures/lir/func-addr-globals.lir"));
    let fa_prog = sexp::decode(fa_src).expect("decode func-addr-globals.lir");
    assert_eq!(
        sexp::decode(&sexp::to_string_pretty(&fa_prog)).expect("re-decode func-addr-globals.lir"),
        fa_prog
    );
    let fa_valid = validate(&fa_prog).expect("validate func-addr-globals.lir");
    let mut host = NoopHost;
    // rw_counter starts at 7, += 5 -> 12; add_bias(12) -> 22; double_val(22) -> 44; bss_accum += 44 -> 44; +(v5!=v6 && v5==v5) = 45
    assert_eq!(
        run(&fa_valid, FuncId(2), &[Scalar::I64(5)], &mut host).expect("run func_addr_globals"),
        Outcome::Returned(vec![Scalar::I64(45)])
    );

    let i128_src = strip_lir_header(include_str!("../../../fixtures/lir/i128-ops.lir"));
    let i128_prog = sexp::decode(i128_src).expect("decode i128-ops.lir");
    assert_eq!(
        sexp::decode(&sexp::to_string_pretty(&i128_prog)).expect("re-decode i128-ops.lir"),
        i128_prog
    );
    let i128_valid = validate(&i128_prog).expect("validate i128-ops.lir");
    let a = 0x0123_4567_89ab_cdef_1122_3344_5566_7788i128;
    let b = -0x0000_0001_0000_0002_0000_0003_0000_0004i128;

    // fn0: i128_arith(a, b)
    let v5 = a.wrapping_add(b).wrapping_sub(b);
    let v7 = v5.wrapping_mul(3);
    let v8 = v7.div_euclid(3);
    let v9 = v7 - v8 * 3;
    let v10 = v8.wrapping_add(v9);
    let v11 = (v10.cast_unsigned() / 3u128).cast_signed();
    let v12 = (v10.cast_unsigned() % 3u128).cast_signed();
    let expected_fn0 = v11.wrapping_add(v12);
    assert_eq!(
        run(
            &i128_valid,
            FuncId(0),
            &[Scalar::I128(a), Scalar::I128(b)],
            &mut host
        )
        .expect("run i128_arith"),
        Outcome::Returned(vec![Scalar::I128(expected_fn0)])
    );

    // fn1: i128_ovf_sat(i128::MAX - 5, 10)
    let x = i128::MAX - 5;
    let y = 10i128;
    let (sadd, o1) = x.overflowing_add(y);
    let (ssub, o2) = x.overflowing_sub(y);
    let (smul, o3) = x.overflowing_mul(y);
    let (uadd, o4) = x.cast_unsigned().overflowing_add(y.cast_unsigned());
    let (usub, o5) = x.cast_unsigned().overflowing_sub(y.cast_unsigned());
    let (umul, o6) = x.cast_unsigned().overflowing_mul(y.cast_unsigned());
    let expected_fn1_val = sadd
        .wrapping_add(ssub)
        .wrapping_add(smul)
        .wrapping_add(uadd.cast_signed())
        .wrapping_add(usub.cast_signed())
        .wrapping_add(umul.cast_signed())
        .wrapping_add(x.saturating_add(y))
        .wrapping_add(x.saturating_sub(y))
        .wrapping_add(
            x.cast_unsigned()
                .saturating_add(y.cast_unsigned())
                .cast_signed(),
        )
        .wrapping_add(
            x.cast_unsigned()
                .saturating_sub(y.cast_unsigned())
                .cast_signed(),
        );
    let expected_fn1_ovf = i8::from(o1 || o2 || o3 || o4 || o5 || o6);
    assert_eq!(
        run(
            &i128_valid,
            FuncId(1),
            &[Scalar::I128(x), Scalar::I128(y)],
            &mut host
        )
        .expect("run i128_ovf_sat"),
        Outcome::Returned(vec![
            Scalar::I128(expected_fn1_val),
            Scalar::I8(expected_fn1_ovf),
        ])
    );

    // fn2: i128_bits_cmp_conv(a, b)
    let shl = a.wrapping_shl(65);
    let lshr = b.cast_unsigned().wrapping_shr(65).cast_signed();
    let ashr = a.wrapping_shr(65);
    let sel = if a < b { shl } else { lshr };
    #[allow(clippy::cast_possible_truncation)]
    let trunc = sel as i64;
    let sext = i128::from(trunc);
    let zext = i128::from(trunc.cast_unsigned());
    let expected_fn2 = (a & b) ^ (a | b) ^ (a ^ b) ^ (!a) ^ ashr ^ sext ^ zext;
    assert_eq!(
        run(
            &i128_valid,
            FuncId(2),
            &[Scalar::I128(a), Scalar::I128(b)],
            &mut host
        )
        .expect("run i128_bits_cmp_conv"),
        Outcome::Returned(vec![Scalar::I128(expected_fn2)])
    );
}

#[test]
fn call_indirect_rejects_bad_callee_and_sig_mismatch() {
    let prog = Program {
        name: "bad_indirect".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![
            Function {
                id: FuncId(0),
                name: "callee".to_owned(),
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
                    insts: vec![],
                    term: Term::Return {
                        vals: vec![ValId(0)],
                    },
                }],
            },
            Function {
                id: FuncId(1),
                name: "bad_sig_call".to_owned(),
                sig: Sig {
                    params: vec![],
                    rets: vec![Ty::I32],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(0), Ty::Ptr)],
                            op: Op::FuncAddr(FuncId(0)),
                        },
                        Inst {
                            results: vec![(ValId(1), Ty::I32)],
                            op: Op::Const(Constant::I32(1)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::I32)],
                            op: Op::CallIndirect {
                                callee: ValId(0),
                                sig: Sig {
                                    params: vec![Ty::I32],
                                    rets: vec![Ty::I32],
                                    cc: CallConv::FaberFast,
                                },
                                args: vec![ValId(1)],
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            },
            Function {
                id: FuncId(2),
                name: "null_call".to_owned(),
                sig: Sig {
                    params: vec![],
                    rets: vec![Ty::I64],
                    cc: CallConv::FaberFast,
                },
                section: None,
                slots: vec![],
                blocks: vec![Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(0), Ty::Ptr)],
                            op: Op::Const(Constant::NullPtr),
                        },
                        Inst {
                            results: vec![(ValId(1), Ty::I64)],
                            op: Op::Const(Constant::I64(1)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::I64)],
                            op: Op::CallIndirect {
                                callee: ValId(0),
                                sig: Sig {
                                    params: vec![Ty::I64],
                                    rets: vec![Ty::I64],
                                    cc: CallConv::FaberFast,
                                },
                                args: vec![ValId(1)],
                            },
                        },
                    ],
                    term: Term::Return {
                        vals: vec![ValId(2)],
                    },
                }],
            },
        ],
    };
    let valid = validate(&prog).expect("validate");
    let mut host = NoopHost;
    assert_eq!(
        run(&valid, FuncId(1), &[], &mut host),
        Err(OracleError::TypeMismatch)
    );
    assert_eq!(
        run(&valid, FuncId(2), &[], &mut host),
        Err(OracleError::InvalidMemoryAccess { addr: 0, len: 0 })
    );
}

#[test]
fn m1_3b_conformance_fixtures_validate_and_check_oracle() {
    fn strip_lir_header(src: &str) -> &str {
        src.strip_prefix("+++ sexp lir\n").unwrap_or(src)
    }

    let darwin = Target::aarch64_apple_darwin();
    let linux = Target::x86_64_unknown_linux_gnu();
    let wasm = Target::wasm32();
    let mut host = NoopHost;

    // 1. FMA: validate, round-trip, capability check, and single-rounding oracle semantics.
    let fma_src = strip_lir_header(include_str!("../../../fixtures/lir/fma.lir"));
    let fma_prog = sexp::decode(fma_src).expect("decode fma.lir");
    let fma_roundtrip =
        sexp::decode(&sexp::to_string_pretty(&fma_prog)).expect("re-decode fma.lir");
    assert_eq!(fma_prog, fma_roundtrip);
    let fma_valid = validate(&fma_prog).expect("validate fma.lir");
    assert!(radix_lir::capability::report(&fma_prog, &darwin).is_supported());
    assert!(radix_lir::capability::report(&fma_prog, &linux).is_supported());
    assert!(!radix_lir::capability::report(&fma_prog, &wasm).is_supported());

    let a32 = 1.0_f32 + 2.0_f32.powi(-12);
    let b32 = a32;
    let c32 = -1.0_f32;
    assert_ne!(a32.mul_add(b32, c32).to_bits(), (a32 * b32 + c32).to_bits());
    let Outcome::Returned(r32) = run(
        &fma_valid,
        FuncId(0),
        &[Scalar::F32(a32), Scalar::F32(b32), Scalar::F32(c32)],
        &mut host,
    )
    .expect("oracle fma_f32") else {
        panic!("fma_f32 trapped");
    };
    assert_eq!(r32, vec![Scalar::F32(a32.mul_add(b32, c32))]);

    let a64 = 1.0_f64 + 2.0_f64.powi(-27);
    let b64 = a64;
    let c64 = -1.0_f64;
    assert_ne!(a64.mul_add(b64, c64).to_bits(), (a64 * b64 + c64).to_bits());
    let Outcome::Returned(r64) = run(
        &fma_valid,
        FuncId(1),
        &[Scalar::F64(a64), Scalar::F64(b64), Scalar::F64(c64)],
        &mut host,
    )
    .expect("oracle fma_f64") else {
        panic!("fma_f64 trapped");
    };
    assert_eq!(r64, vec![Scalar::F64(a64.mul_add(b64, c64))]);

    // 2. Atomic: validate, round-trip, capability check, and expected oracle refusal.
    let atomic_src = strip_lir_header(include_str!("../../../fixtures/lir/atomic.lir"));
    let atomic_prog = sexp::decode(atomic_src).expect("decode atomic.lir");
    let atomic_roundtrip =
        sexp::decode(&sexp::to_string_pretty(&atomic_prog)).expect("re-decode atomic.lir");
    assert_eq!(atomic_prog, atomic_roundtrip);
    let atomic_valid = validate(&atomic_prog).expect("validate atomic.lir");
    assert!(radix_lir::capability::report(&atomic_prog, &darwin).is_supported());
    assert!(radix_lir::capability::report(&atomic_prog, &linux).is_supported());
    assert!(!radix_lir::capability::report(&atomic_prog, &wasm).is_supported());
    assert_eq!(
        run(&atomic_valid, FuncId(0), &[Scalar::Ptr(16)], &mut host),
        Err(OracleError::InvalidMemoryAccess { addr: 16, len: 1 })
    );

    // 3. v128: validate, round-trip, capability check, and direct oracle execution.
    let v128_src = strip_lir_header(include_str!("../../../fixtures/lir/v128.lir"));
    let v128_prog = sexp::decode(v128_src).expect("decode v128.lir");
    let v128_roundtrip =
        sexp::decode(&sexp::to_string_pretty(&v128_prog)).expect("re-decode v128.lir");
    assert_eq!(v128_prog, v128_roundtrip);
    let v128_valid = validate(&v128_prog).expect("validate v128.lir");
    assert!(radix_lir::capability::report(&v128_prog, &darwin).is_supported());
    assert!(radix_lir::capability::report(&v128_prog, &linux).is_supported());
    assert!(!radix_lir::capability::report(&v128_prog, &wasm).is_supported());

    let va = Scalar::V128(
        radix_lir::LaneTy::I32,
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    );
    let vb = Scalar::V128(
        radix_lir::LaneTy::I32,
        [
            101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
        ],
    );
    let Outcome::Returned(swap_odd) = run(
        &v128_valid,
        FuncId(1),
        &[va, vb, Scalar::I8(1), Scalar::I64(3)],
        &mut host,
    )
    .expect("oracle v128_select_and_swap odd") else {
        panic!("v128_select_and_swap trapped");
    };
    assert_eq!(swap_odd, vec![vb, va]);

    let Outcome::Returned(swap_even) = run(
        &v128_valid,
        FuncId(1),
        &[va, vb, Scalar::I8(0), Scalar::I64(4)],
        &mut host,
    )
    .expect("oracle v128_select_and_swap even") else {
        panic!("v128_select_and_swap trapped");
    };
    assert_eq!(swap_even, vec![vb, vb]);

    let vf0 = Scalar::V128(radix_lir::LaneTy::F64, [0; 16]);
    let vf32 = Scalar::V128(radix_lir::LaneTy::F32, [0; 16]);
    let vi64 = Scalar::V128(radix_lir::LaneTy::I64, [0; 16]);
    let sp0 = Scalar::V128(radix_lir::LaneTy::F64, [0xAA; 16]);
    let sp1 = Scalar::V128(radix_lir::LaneTy::F64, [0x55; 16]);
    let Outcome::Returned(sp_ret) = run(
        &v128_valid,
        FuncId(3),
        &[
            vf0,
            vf0,
            vf32,
            vi64,
            Scalar::I32(0),
            vf0,
            vf0,
            vf0,
            vf0,
            sp0,
            sp1,
        ],
        &mut host,
    )
    .expect("oracle v128_spilled_caller") else {
        panic!("v128_spilled_caller trapped");
    };
    assert_eq!(sp_ret, vec![sp0]);

    let big = Scalar::V128(radix_lir::LaneTy::I64, [0x11; 16]);
    let Outcome::Returned(big_ret) =
        run(&v128_valid, FuncId(4), &[big], &mut host).expect("oracle v128_large_frame")
    else {
        panic!("v128_large_frame trapped");
    };
    assert_eq!(big_ret, vec![big]);

    // 4. call.indirect: validate, round-trip, capability check, and oracle invalid-callee check.
    let ind_src = strip_lir_header(include_str!(
        "../../../fixtures/lir/call-indirect-matrix.lir"
    ));
    let ind_prog = sexp::decode(ind_src).expect("decode call-indirect-matrix.lir");
    let ind_roundtrip = sexp::decode(&sexp::to_string_pretty(&ind_prog))
        .expect("re-decode call-indirect-matrix.lir");
    assert_eq!(ind_prog, ind_roundtrip);
    let ind_valid = validate(&ind_prog).expect("validate call-indirect-matrix.lir");
    assert!(radix_lir::capability::report(&ind_prog, &darwin).is_supported());
    assert!(radix_lir::capability::report(&ind_prog, &linux).is_supported());
    assert_eq!(
        run(
            &ind_valid,
            FuncId(1),
            &[Scalar::Ptr(16), Scalar::I64(1), Scalar::I32(2)],
            &mut host
        ),
        Err(OracleError::InvalidMemoryAccess { addr: 16, len: 0 })
    );
}
