use super::{EncodedConstant, encode_constant, validate_and_header};
use radix_lir::{
    AlignFact, AtomicOp, Block, BlockHint, BlockId, CallConv, Constant, DataId, DataObject, Entry,
    EntryKind, FloatBinOp, FuncId, Function, Import, ImportId, Inst, IntBinOp, IntOvfOp, IntSatOp,
    LaneTy, MemFlags, Op, Ordering, Program, Sig, SlotId, SlotKind, StackSlot, Term, Ty, ValId,
};

fn minimal_program() -> Program {
    Program {
        name: "minimal".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![Entry {
            name: "main".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Main,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "main".to_owned(),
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
                insts: vec![Inst {
                    results: vec![(ValId(0), Ty::I32)],
                    op: Op::Const(Constant::I32(0)),
                }],
                term: Term::Return {
                    vals: vec![ValId(0)],
                },
            }],
        }],
    }
}

fn feature_rich_program() -> Program {
    Program {
        name: "rich".to_owned(),
        data: vec![DataObject {
            id: DataId(0),
            name: "msg".to_owned(),
            align: 4,
            readonly: true,
            section: None,
            bytes: b"ok".to_vec(),
        }],
        imports: vec![Import {
            id: ImportId(0),
            name: "rt_log".to_owned(),
            sig: Sig {
                params: vec![Ty::Ptr],
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
        }],
        entries: vec![Entry {
            name: "main".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Main,
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "entry".to_owned(),
            sig: Sig {
                params: vec![
                    Ty::Ptr,
                    Ty::I64,
                    Ty::F32,
                    Ty::F64,
                    Ty::I128,
                    Ty::V128(LaneTy::I32),
                ],
                rets: vec![Ty::I64, Ty::I8],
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
                params: vec![
                    (ValId(0), Ty::Ptr),
                    (ValId(1), Ty::I64),
                    (ValId(2), Ty::F32),
                    (ValId(3), Ty::F64),
                    (ValId(4), Ty::I128),
                    (ValId(5), Ty::V128(LaneTy::I32)),
                ],
                insts: vec![
                    Inst {
                        results: vec![(ValId(6), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::SDivFloor,
                            lhs: ValId(1),
                            rhs: ValId(1),
                        },
                    },
                    Inst {
                        results: vec![(ValId(7), Ty::I64), (ValId(8), Ty::I8)],
                        op: Op::IntBinOvf {
                            op: IntOvfOp::SMulOvf,
                            lhs: ValId(1),
                            rhs: ValId(6),
                        },
                    },
                    Inst {
                        results: vec![(ValId(9), Ty::I64)],
                        op: Op::IntBinSat {
                            op: IntSatOp::SAddSat,
                            lhs: ValId(1),
                            rhs: ValId(7),
                        },
                    },
                    Inst {
                        results: vec![(ValId(10), Ty::F32)],
                        op: Op::FloatBin {
                            op: FloatBinOp::Add,
                            lhs: ValId(2),
                            rhs: ValId(2),
                        },
                    },
                    Inst {
                        results: vec![(ValId(11), Ty::F64)],
                        op: Op::Fma {
                            a: ValId(3),
                            b: ValId(3),
                            c: ValId(3),
                        },
                    },
                    Inst {
                        results: vec![(ValId(12), Ty::Ptr)],
                        op: Op::FuncAddr(FuncId(0)),
                    },
                    Inst {
                        results: vec![(ValId(13), Ty::I64)],
                        op: Op::Atomic {
                            op: AtomicOp::Load,
                            addr: ValId(0),
                            val: None,
                            expected: None,
                            ordering: Ordering::SeqCst,
                        },
                    },
                    Inst {
                        results: vec![(ValId(14), Ty::Ptr)],
                        op: Op::DataAddr(DataId(0)),
                    },
                    Inst {
                        results: vec![(ValId(15), Ty::I64)],
                        op: Op::CallImport {
                            import: ImportId(0),
                            args: vec![ValId(14)],
                        },
                    },
                    Inst {
                        results: vec![(ValId(16), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(16),
                            offset: 0,
                            val: ValId(15),
                            flags: MemFlags {
                                align: AlignFact::Natural,
                                volatile: false,
                            },
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(13), ValId(8)],
                },
            }],
        }],
    }
}

#[test]
fn f32_signalling_nan_is_refused() {
    let expected = Err("signalling f32 NaN cannot be represented losslessly".to_owned());
    assert_eq!(
        encode_constant(Constant::F32(f32::from_bits(0x7f80_0001))),
        expected
    );
    assert_eq!(
        encode_constant(Constant::F32(f32::from_bits(0xff80_0001))),
        expected
    );
    assert_eq!(
        encode_constant(Constant::F32(f32::from_bits(0x7fbf_ffff))),
        expected
    );
}

#[test]
fn f32_quiet_nan_widens_preserving_sign_and_payload() {
    assert_eq!(
        encode_constant(Constant::F32(f32::from_bits(0x7fc0_0000))),
        Ok(EncodedConstant::F32("+nan.0x7ff8000000000000".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F32(f32::from_bits(0x7fc0_0001))),
        Ok(EncodedConstant::F32("+nan.0x7ff8000020000000".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F32(f32::from_bits(0xffc0_0000))),
        Ok(EncodedConstant::F32("+nan.0xfff8000000000000".to_owned()))
    );
}

#[test]
fn f32_finite_and_infinite_values() {
    assert_eq!(
        encode_constant(Constant::F32(1.5)),
        Ok(EncodedConstant::F32("1.5".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F32(-0.0)),
        Ok(EncodedConstant::F32("-0.0".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F32(f32::INFINITY)),
        Ok(EncodedConstant::F32("+inf.0".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F32(f32::NEG_INFINITY)),
        Ok(EncodedConstant::F32("-inf.0".to_owned()))
    );
}

#[test]
fn f64_nan_bits_preserved_without_refusal_plus_finite_and_inf() {
    assert_eq!(
        encode_constant(Constant::F64(f64::from_bits(0x7ff0_0000_0000_0001))),
        Ok(EncodedConstant::F64("+nan.0x7ff0000000000001".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F64(f64::from_bits(0x7ff8_0000_0000_0000))),
        Ok(EncodedConstant::F64("+nan.0x7ff8000000000000".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F64(1.5)),
        Ok(EncodedConstant::F64("1.5".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F64(f64::INFINITY)),
        Ok(EncodedConstant::F64("+inf.0".to_owned()))
    );
    assert_eq!(
        encode_constant(Constant::F64(f64::NEG_INFINITY)),
        Ok(EncodedConstant::F64("-inf.0".to_owned()))
    );
}

#[test]
fn i128_values_encoded_as_decimal_strings() {
    assert_eq!(
        encode_constant(Constant::I128(1i128 << 100)),
        Ok(EncodedConstant::I128(
            "1267650600228229401496703205376".to_owned()
        ))
    );
    assert_eq!(
        encode_constant(Constant::I128(i128::MIN)),
        Ok(EncodedConstant::I128(
            "-170141183460469231731687303715884105728".to_owned()
        ))
    );
    assert_eq!(
        encode_constant(Constant::I128(i128::MAX)),
        Ok(EncodedConstant::I128(
            "170141183460469231731687303715884105727".to_owned()
        ))
    );
}

#[test]
fn narrow_ints_widened_to_i64_and_null_ptr_passthrough() {
    assert_eq!(
        encode_constant(Constant::I8(-128)),
        Ok(EncodedConstant::I8(-128))
    );
    assert_eq!(
        encode_constant(Constant::I16(32767)),
        Ok(EncodedConstant::I16(32767))
    );
    assert_eq!(
        encode_constant(Constant::I32(-2_147_483_648)),
        Ok(EncodedConstant::I32(-2_147_483_648))
    );
    assert_eq!(
        encode_constant(Constant::I64(i64::MIN)),
        Ok(EncodedConstant::I64(i64::MIN))
    );
    assert_eq!(
        encode_constant(Constant::NullPtr),
        Ok(EncodedConstant::NullPtr)
    );
}

#[test]
fn validate_and_header_derives_canonical_version_and_feature_tags() {
    let minimal = minimal_program();
    assert_eq!(validate_and_header(&minimal), Ok((1, vec![])));

    let rich = feature_rich_program();
    assert_eq!(
        validate_and_header(&rich),
        Ok((
            1,
            vec![
                "atomics-v1".to_owned(),
                "float-32-v1".to_owned(),
                "float-64-v1".to_owned(),
                "fma-v1".to_owned(),
                "func-addr-v1".to_owned(),
                "i128-arith-v1".to_owned(),
                "int-64-v1".to_owned(),
                "int-div-v1".to_owned(),
                "mul-ovf-64-v1".to_owned(),
                "multi-return-v1".to_owned(),
                "saturating-arith-v1".to_owned(),
                "simd-128-v1".to_owned(),
            ],
        ))
    );
}

#[test]
fn validate_and_header_refuses_invalid_lir_with_exact_prefix() {
    let mut invalid = minimal_program();
    invalid.functions[0].blocks.clear();
    let err = validate_and_header(&invalid).expect_err("empty function must be rejected");
    assert!(
        err.starts_with("invalid LIR: "),
        "unexpected refusal message: {err}"
    );

    let mut bad_entry = minimal_program();
    bad_entry.entries[0].func = FuncId(99);
    let err = validate_and_header(&bad_entry).expect_err("unknown entry function must be rejected");
    assert!(
        err.starts_with("invalid LIR: "),
        "unexpected refusal message: {err}"
    );
}

#[cfg(faber_generated_norma)]
#[test]
fn convert_projects_valid_program_and_refuses_invalid_or_signalling_nan() {
    use faber_gen_norma::lir::types as t;

    let rich = feature_rich_program();
    let decoded = super::convert(&rich).expect("valid LIR converts");
    assert_eq!(decoded.header.family, t::WireFamily::Canonical);
    assert_eq!(decoded.header.version, 1);
    assert_eq!(
        decoded.header.requires,
        vec![
            "atomics-v1".to_owned(),
            "float-32-v1".to_owned(),
            "float-64-v1".to_owned(),
            "fma-v1".to_owned(),
            "func-addr-v1".to_owned(),
            "i128-arith-v1".to_owned(),
            "int-64-v1".to_owned(),
            "int-div-v1".to_owned(),
            "mul-ovf-64-v1".to_owned(),
            "multi-return-v1".to_owned(),
            "saturating-arith-v1".to_owned(),
            "simd-128-v1".to_owned(),
        ]
    );
    assert_eq!(decoded.prog.name, "rich");
    assert_eq!(decoded.prog.data.len(), 1);
    assert_eq!(decoded.prog.imports.len(), 1);
    assert_eq!(decoded.prog.entries.len(), 1);
    assert_eq!(decoded.prog.functions.len(), 1);

    let mut snan = minimal_program();
    snan.functions[0].sig.rets = vec![Ty::F32];
    snan.functions[0].blocks[0].insts[0] = Inst {
        results: vec![(ValId(0), Ty::F32)],
        op: Op::Const(Constant::F32(f32::from_bits(0x7f80_0001))),
    };
    assert_eq!(
        super::convert(&snan).err(),
        Some("signalling f32 NaN cannot be represented losslessly".to_owned())
    );

    let mut invalid = minimal_program();
    invalid.functions[0].blocks.clear();
    let err = super::convert(&invalid)
        .err()
        .expect("invalid LIR must fail");
    assert!(
        err.starts_with("invalid LIR: "),
        "unexpected refusal message: {err}"
    );
}
