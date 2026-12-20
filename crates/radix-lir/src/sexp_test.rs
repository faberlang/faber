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
    assert_eq!(
        decode("(lir (schema 1) (name \"n\") (target \"wasm32\"))"),
        Err(CodecError::LegacyTargetField)
    );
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

#[test]
fn decode_envelope_negative_matrix() {
    // 1. Legacy (target ...) envelopes are explicitly refused with LegacyTargetField.
    for legacy in [
        "(lir (schema 1) (name \"n\") (target \"wasm32\"))",
        "(lir (schema 1) (name \"n\") (target \"clif-host\"))",
        "(lir (schema 1) (target \"aarch64-apple-darwin\") (name \"n\"))",
        "(lir (schema 1) (name \"n\") (target clif-host))",
        "(lir (schema 1) (name \"n\") (target))",
        "(lir (schema 1) (name \"n\") (target \"a\" \"b\"))",
    ] {
        let err = decode(legacy).expect_err("legacy target field must be refused");
        assert_eq!(err, CodecError::LegacyTargetField, "input: {legacy}");
        assert!(err.to_string().contains("target"), "display: {err}");
    }

    // 2. Unsupported numeric schema versions are refused with UnsupportedSchema(v).
    for (version, input) in [
        (0, "(lir (schema 0) (name \"n\"))"),
        (2, "(lir (schema 2) (name \"n\"))"),
        (99, "(lir (schema 99) (name \"n\") (functions))"),
    ] {
        assert_eq!(
            decode(input),
            Err(CodecError::UnsupportedSchema(version)),
            "input: {input}"
        );
    }

    // 3. Missing, misplaced, or malformed schema/envelope headers are InvalidEnvelope.
    for invalid in [
        "42",
        "lir",
        "()",
        "(lir)",
        "(mir (schema 1) (name \"n\"))",
        "(lir (name \"n\"))",
        "(lir (target \"clif-host\") (name \"n\"))",
        "(lir (not-schema 1) (name \"n\"))",
        "(lir (schema) (name \"n\"))",
        "(lir (schema 1 2) (name \"n\"))",
        "(lir (schema \"1\") (name \"n\"))",
        "(lir (schema -1) (name \"n\"))",
    ] {
        assert_eq!(
            decode(invalid),
            Err(CodecError::InvalidEnvelope),
            "input: {invalid}"
        );
    }

    // 4. Missing or malformed required name is rejected.
    assert_eq!(
        decode("(lir (schema 1))"),
        Err(CodecError::Malformed("missing `name`".to_owned()))
    );
    assert_eq!(
        decode("(lir (schema 1) (functions))"),
        Err(CodecError::Malformed("missing `name`".to_owned()))
    );
    for malformed_name in [
        "(lir (schema 1) (name))",
        "(lir (schema 1) (name \"a\" \"b\"))",
    ] {
        assert_eq!(
            decode(malformed_name),
            Err(CodecError::Malformed("malformed name".to_owned())),
            "input: {malformed_name}"
        );
    }

    // 5. Duplicate top-level envelope fields are rejected.
    for (field, input) in [
        ("name", "(lir (schema 1) (name \"a\") (name \"b\"))"),
        ("data", "(lir (schema 1) (name \"n\") (data) (data))"),
        (
            "imports",
            "(lir (schema 1) (name \"n\") (imports) (imports))",
        ),
        (
            "entries",
            "(lir (schema 1) (name \"n\") (entries) (entries))",
        ),
        (
            "functions",
            "(lir (schema 1) (name \"n\") (functions) (functions))",
        ),
    ] {
        assert_eq!(
            decode(input),
            Err(CodecError::Malformed(format!("duplicate field `{field}`"))),
            "input: {input}"
        );
    }

    // 6. Unknown and empty top-level fields are rejected.
    assert_eq!(
        decode("(lir (schema 1) (name \"n\") (bogus))"),
        Err(CodecError::Malformed("unknown field `bogus`".to_owned()))
    );
    assert_eq!(
        decode("(lir (schema 1) (name \"n\") ())"),
        Err(CodecError::Malformed("empty top-level field".to_owned()))
    );

    // 7. Malformed S-expression syntax fails with Syntax.
    assert!(matches!(
        decode("(lir (schema 1)"),
        Err(CodecError::Syntax(_))
    ));
}

#[test]
fn canonical_format_1_roundtrip_and_zero_aliasing() {
    let plain = Program {
        name: "plain".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "add_i32".to_owned(),
            sig: Sig {
                params: vec![Ty::I32, Ty::I32],
                rets: vec![Ty::I32],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I32), (ValId(1), Ty::I32)],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I32)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(0),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
    };
    assert!(crate::capability::required_feature_tags(&plain).is_empty());

    let canonical_text = to_string_pretty_canonical(&plain);
    assert!(
        canonical_text.starts_with("(\n  lir\n  (format 1)\n  (requires ())"),
        "unexpected canonical header: {canonical_text}"
    );
    assert!(!canonical_text.contains("(schema 1)"));
    let decoded_canon = decode_with_header(&canonical_text).expect("decode canonical plain");
    assert_eq!(
        decoded_canon.header,
        LirHeader {
            family: WireFamily::Canonical,
            version: 1,
            requires: vec![],
        }
    );
    assert_eq!(decoded_canon.program, plain);

    let legacy_text = to_string_pretty(&plain);
    assert!(
        legacy_text.starts_with("(\n  lir\n  (schema 1)"),
        "unexpected legacy header: {legacy_text}"
    );
    let decoded_legacy = decode_with_header(&legacy_text).expect("decode legacy plain");
    assert_eq!(
        decoded_legacy.header,
        LirHeader {
            family: WireFamily::Legacy,
            version: 1,
            requires: vec![],
        }
    );
    assert_eq!(decoded_legacy.program, plain);

    // Feature-rich program emits exact sorted minimal tags including func-addr-v1.
    let rich = Program {
        name: "rich".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "f".to_owned(),
            sig: Sig {
                params: vec![Ty::I64, Ty::F64, Ty::V128(crate::LaneTy::I32)],
                rets: vec![Ty::I64, Ty::I8],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![
                    (ValId(0), Ty::I64),
                    (ValId(1), Ty::F64),
                    (ValId(2), Ty::V128(crate::LaneTy::I32)),
                ],
                insts: vec![
                    Inst {
                        results: vec![(ValId(3), Ty::Ptr)],
                        op: Op::FuncAddr(FuncId(0)),
                    },
                    Inst {
                        results: vec![(ValId(4), Ty::F64)],
                        op: Op::Fma {
                            a: ValId(1),
                            b: ValId(1),
                            c: ValId(1),
                        },
                    },
                    Inst {
                        results: vec![(ValId(5), Ty::I128)],
                        op: Op::Const(Constant::I128(1)),
                    },
                    Inst {
                        results: vec![(ValId(6), Ty::I64), (ValId(7), Ty::I8)],
                        op: Op::IntBinOvf {
                            op: IntOvfOp::SMulOvf,
                            lhs: ValId(0),
                            rhs: ValId(0),
                        },
                    },
                    Inst {
                        results: vec![(ValId(8), Ty::I64)],
                        op: Op::Atomic {
                            op: AtomicOp::Load,
                            addr: ValId(3),
                            val: None,
                            expected: None,
                            ordering: Ordering::Acquire,
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(6), ValId(7)],
                },
            }],
        }],
    };
    let expected_tags = vec![
        "atomics-v1",
        "float-64-v1",
        "fma-v1",
        "func-addr-v1",
        "i128-arith-v1",
        "int-64-v1",
        "mul-ovf-64-v1",
        "multi-return-v1",
        "simd-128-v1",
    ];
    let rich_canon = to_string_pretty_canonical(&rich);
    let rich_header = decode_header(&rich_canon).expect("decode canonical header");
    assert_eq!(rich_header.family, WireFamily::Canonical);
    assert_eq!(rich_header.version, 1);
    assert_eq!(rich_header.requires, expected_tags);
    assert_eq!(decode(&rich_canon).expect("decode canonical body"), rich);

    // Every canonical feature tag satisfies the grammar and round-trips through Feature::from_tag.
    for &feature in crate::Feature::all() {
        let tag = feature.tag();
        assert!(valid_feature_tag(tag), "invalid tag {tag}");
        assert_eq!(crate::Feature::from_tag(tag), Some(feature));
    }

    // Unsupported format majors fail with UnsupportedFormat, never UnsupportedSchema.
    for (version, input) in [
        (0, "(lir (format 0) (requires ()) (name \"n\"))"),
        (2, "(lir (format 2) (requires ()) (name \"n\"))"),
    ] {
        assert_eq!(
            decode(input),
            Err(CodecError::UnsupportedFormat(version)),
            "input: {input}"
        );
    }

    // Hybrid and malformed canonical headers are rejected cleanly (zero aliasing).
    for invalid in [
        "(lir (format 1))",
        "(lir (format \"1\") (requires ()) (name \"n\"))",
        "(lir (format -1) (requires ()) (name \"n\"))",
    ] {
        assert_eq!(
            decode(invalid),
            Err(CodecError::InvalidEnvelope),
            "input: {invalid}"
        );
    }
    for malformed in [
        "(lir (format 1) (name \"n\"))",
        "(lir (format 1) (schema 1) (name \"n\"))",
        "(lir (schema 1) (requires ()) (name \"n\"))",
        "(lir (schema 1) (format 1) (name \"n\"))",
        "(lir (format 1) (requires ()) (schema 1) (name \"n\"))",
        "(lir (format 1) (requires ()) (requires ()) (name \"n\"))",
        "(lir (format 1) (requires (simd-128-v1 fma-v1)) (name \"n\"))",
        "(lir (format 1) (requires (fma-v1 fma-v1)) (name \"n\"))",
        "(lir (format 1) (requires (fma)) (name \"n\"))",
        "(lir (format 1) (requires (Fma-v1)) (name \"n\"))",
        "(lir (format 1) (requires ()) (name \"n\") (bogus))",
    ] {
        assert!(
            matches!(decode(malformed), Err(CodecError::Malformed(_))),
            "expected Malformed for {malformed}, got {:?}",
            decode(malformed)
        );
    }
    assert_eq!(
        decode("(lir (format 1) (requires ()) (target \"clif-host\") (name \"n\"))"),
        Err(CodecError::LegacyTargetField)
    );
}
