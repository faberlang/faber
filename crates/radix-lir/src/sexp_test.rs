use super::*;
use crate::validate::validate;

#[test]
fn roundtrip_fast_store_and_multi_return() {
    let program = Program {
        name: "sample".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "add_checked".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "add_checked".to_owned(),
            sig: Sig {
                params: vec![Ty::Ptr, Ty::I64, Ty::I64],
                rets: vec![Ty::I64, Ty::I32],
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
                    insts: vec![Inst {
                        results: vec![(ValId(3), Ty::I64), (ValId(4), Ty::I8)],
                        op: Op::IntBinOvf {
                            op: IntOvfOp::SAddOvf,
                            lhs: ValId(1),
                            rhs: ValId(2),
                        },
                    }],
                    term: Term::Branch {
                        cond: ValId(4),
                        then_bb: BlockId(2),
                        then_args: vec![],
                        else_bb: BlockId(1),
                        else_args: vec![ValId(3)],
                    },
                },
                Block {
                    id: BlockId(1),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(5), Ty::I64)],
                    insts: vec![Inst {
                        results: vec![(ValId(6), Ty::I32)],
                        op: Op::Const(Constant::I32(0)),
                    }],
                    term: Term::Return {
                        vals: vec![ValId(5), ValId(6)],
                    },
                },
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Cold,
                    params: vec![],
                    insts: vec![],
                    term: Term::Trap {
                        kind: TrapKind::StoreOverflow,
                        site: 1,
                    },
                },
            ],
        }],
    };

    assert!(validate(&program).is_ok());
    let text = to_string_pretty(&program);
    assert!(!text.contains("(target"));
    assert!(decode("(lir (schema 1) (name \"n\") (target \"wasm32\"))").is_err());
    let decoded = decode(&text).expect("decode sexp lir");
    assert_eq!(decoded, program);
    let section = format_section(&program);
    let body = section
        .strip_prefix("+++ sexp lir\n")
        .expect("section header");
    assert_eq!(decode(body).expect("decode section body"), program);
}

#[test]
fn semantics_traps_signed_min_div_neg_one_and_i128_float_overflow() {
    use crate::semantics::{EvalError, Scalar, eval_convert, eval_int_bin};
    use crate::types::RoundingMode;

    assert_eq!(
        eval_int_bin(IntBinOp::SDivFloor, Scalar::I64(i64::MIN), Scalar::I64(-1)),
        Err(EvalError::Trap(TrapKind::StoreOverflow))
    );
    assert_eq!(
        eval_int_bin(IntBinOp::SDivFloor, Scalar::I8(i8::MIN), Scalar::I8(-1)),
        Err(EvalError::Trap(TrapKind::StoreOverflow))
    );
    assert_eq!(
        eval_convert(
            ConvertOp::FloatToSInt(RoundingMode::Trunc),
            Scalar::F64(1e50),
            Ty::I128,
            8
        ),
        Err(EvalError::Trap(TrapKind::ConversionFailed))
    );
    assert_eq!(
        eval_convert(
            ConvertOp::FloatToUInt(RoundingMode::Trunc),
            Scalar::F64(1e50),
            Ty::I128,
            8
        ),
        Err(EvalError::Trap(TrapKind::ConversionFailed))
    );
}

#[test]
fn validator_rejects_use_before_def_and_non_dominating_uses_and_accepts_loop_params() {
    use crate::validate::ValidationError;

    // 1. Same-block use-before-def must be rejected.
    let use_before_def = Program {
        name: "use_before_def".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "bad_order".to_owned(),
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
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(0),
                            rhs: ValId(1),
                        },
                    },
                    Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Const(Constant::I64(1)),
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
    };
    let errs = validate(&use_before_def).expect_err("use-before-def must fail");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::UndefinedValue {
            block: BlockId(0),
            val: ValId(1),
            ..
        }
    )));

    // 2. Sibling-branch non-dominating use must be rejected.
    let sibling_use = Program {
        name: "sibling_use".to_owned(),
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
                    insts: vec![Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Const(Constant::I64(7)),
                    }],
                    term: Term::Jump {
                        target: BlockId(3),
                        args: vec![],
                    },
                },
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![],
                    term: Term::Jump {
                        target: BlockId(3),
                        args: vec![],
                    },
                },
                Block {
                    id: BlockId(3),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![],
                    term: Term::Return {
                        vals: vec![ValId(1)],
                    },
                },
            ],
        }],
    };
    let errs = validate(&sibling_use).expect_err("non-dominating use must fail");
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::UndefinedValue {
            block: BlockId(3),
            val: ValId(1),
            ..
        }
    )));

    // 3. Loop-carried block parameters must be accepted.
    let loop_carried = Program {
        name: "loop_carried".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "countdown".to_owned(),
            sig: Sig {
                params: vec![Ty::I64],
                rets: vec![Ty::I64],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![
                Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(1), Ty::I64)],
                            op: Op::Const(Constant::I64(0)),
                        },
                        Inst {
                            results: vec![(ValId(2), Ty::I64)],
                            op: Op::Const(Constant::I64(1)),
                        },
                    ],
                    term: Term::Jump {
                        target: BlockId(1),
                        args: vec![ValId(0)],
                    },
                },
                Block {
                    id: BlockId(1),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(3), Ty::I64)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(4), Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::Eq,
                                lhs: ValId(3),
                                rhs: ValId(1),
                            },
                        },
                        Inst {
                            results: vec![(ValId(5), Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Sub,
                                lhs: ValId(3),
                                rhs: ValId(2),
                            },
                        },
                    ],
                    term: Term::Branch {
                        cond: ValId(4),
                        then_bb: BlockId(2),
                        then_args: vec![],
                        else_bb: BlockId(1),
                        else_args: vec![ValId(5)],
                    },
                },
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![],
                    term: Term::Return {
                        vals: vec![ValId(3)],
                    },
                },
            ],
        }],
    };
    assert!(validate(&loop_carried).is_ok());
}
