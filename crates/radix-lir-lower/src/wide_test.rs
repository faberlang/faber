//! Lowering and schema-1 round-trip tests for fixed-limb wide integers
//! (`signed[129..=65535]`, `unsigned[129..=65535]`) and wide raw bits
//! (`bits[65..=65535]`).

use crate::*;
use radix_abi::{
    SYMBOL_WIDE_BITS_BINOP, SYMBOL_WIDE_BITS_NOT, SYMBOL_WIDE_BITS_SHIFT, SYMBOL_WIDE_HI,
    SYMBOL_WIDE_LIMBS_BINOP, SYMBOL_WIDE_LIMBS_CMP, SYMBOL_WIDE_LIMBS_CMP_FLOAT,
    SYMBOL_WIDE_LIMBS_FORMAT, SYMBOL_WIDE_LIMBS_FROM_DEC, SYMBOL_WIDE_LIMBS_FROM_FLOAT,
    SYMBOL_WIDE_LIMBS_FROM_I64, SYMBOL_WIDE_LIMBS_FROM_I128, SYMBOL_WIDE_LIMBS_FROM_U64,
    SYMBOL_WIDE_LIMBS_PARSE, SYMBOL_WIDE_LIMBS_REINTERPRET, SYMBOL_WIDE_LIMBS_STORE,
    SYMBOL_WIDE_LIMBS_TEXT, SYMBOL_WIDE_LIMBS_TO_FLOAT, SYMBOL_WIDE_LIMBS_TO_NARROW_STORE,
    SYMBOL_WIDE_LIMBS_UNOP,
};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirConversion,
    MirConversionFlavor, MirInterner, MirIntrinsic, MirLocal, MirParam, MirParamMode, MirProgram,
    MirRuntimeCall, MirStatement, MirTerminator, MirValidationContext,
};

fn span() -> Span {
    Span::new(0, 0)
}

fn local_place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: span(),
    }
}

fn blk(statements: Vec<MirStatement>, terminator: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(0),
        statements,
        terminator: MirTerminator {
            kind: terminator,
            span: span(),
        },
        span: span(),
    }
}

fn assign(id: u32, val_id: u32, ty: MirType, kind: MirValueKind) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: local_place(id),
            value: MirValue {
                id: MirValueId(val_id),
                kind,
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

fn convert_stmt(
    dst: u32,
    src: u32,
    source_ty: MirType,
    target_ty: MirType,
    store: Option<HirStoreSite>,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(local_place(dst)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    source_ty,
                    target_ty,
                    flavor: MirConversionFlavor::Runtime,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                    store,
                }),
                args: vec![MirOperand::Place(local_place(src))],
                return_ty: target_ty,
            },
        },
        span: span(),
    }
}

fn lower_and_validate(func: MirFunction, types: &TypeTable, interner: &Interner) -> Program {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![func],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program(&mir).expect("lower wide-limb program");
    let text = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&text).expect("decode schema-1 LIR");
    validate(&decoded).expect("validate schema-1 LIR");
    decoded
}

fn import_names(program: &Program) -> Vec<&str> {
    program.imports.iter().map(|i| i.name.as_str()).collect()
}

#[test]
fn wide_arithmetic_widening_and_non_power_of_two_widths_lower_to_valid_lir() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let u256_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(256),
    )));
    let i192_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(192),
    )));
    let u300_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(300),
    )));
    let i512_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(512),
    )));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));

    let big_u128_sym = "340282366920938463463374607431768211455".to_owned();
    let neg_512_sym = "-1000000000000000000000000000000".to_owned();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u256_ty)],
        locals: vec![
            local(0, u256_ty),
            local(1, u128_ty),
            local(2, u256_ty),
            local(3, i192_ty),
            local(4, u300_ty),
            local(5, i512_ty),
            local(6, bool_ty),
        ],
        temps: vec![],
        blocks: vec![blk(
            vec![
                assign(
                    1,
                    0,
                    u128_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(big_u128_sym))),
                ),
                assign(
                    2,
                    1,
                    u256_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(local_place(1)),
                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                    },
                ),
                assign(
                    2,
                    2,
                    u256_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(local_place(2)),
                        rhs: MirOperand::Place(local_place(0)),
                    },
                ),
                assign(
                    3,
                    3,
                    i192_ty,
                    MirValueKind::Unary {
                        op: MirUnOp::Neg,
                        operand: MirOperand::Constant(MirConstant::Int(42)),
                    },
                ),
                assign(
                    4,
                    4,
                    u300_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(255))),
                ),
                assign(
                    5,
                    5,
                    i512_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(neg_512_sym))),
                ),
                assign(
                    6,
                    6,
                    bool_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Gt,
                        lhs: MirOperand::Place(local_place(2)),
                        rhs: MirOperand::Constant(MirConstant::Int(0)),
                    },
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(local_place(2)))),
        )],
        return_ty: u256_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let decoded = lower_and_validate(func, &types, &interner);
    let imports = import_names(&decoded);
    for expected in [
        SYMBOL_WIDE_LIMBS_FROM_I128,
        SYMBOL_WIDE_LIMBS_FROM_I64,
        SYMBOL_WIDE_LIMBS_FROM_U64,
        SYMBOL_WIDE_LIMBS_FROM_DEC,
        SYMBOL_WIDE_LIMBS_BINOP,
        SYMBOL_WIDE_LIMBS_UNOP,
        SYMBOL_WIDE_LIMBS_CMP,
    ] {
        assert!(
            imports.contains(&expected),
            "missing expected import {expected} in {imports:?}"
        );
    }

    let f = decoded.functions.first().expect("fn0");
    assert_eq!(f.sig.params, vec![Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    assert!(f.sig.rets.is_empty());
    let sizes: Vec<u32> = f.slots.iter().map(|s| s.size).collect();
    for expected_size in [40_u32, 32, 48, 72] {
        assert!(
            sizes.contains(&expected_size),
            "expected slot size {expected_size} in {sizes:?}"
        );
    }
}

#[test]
fn wide_bits_bitcasts_shifts_stores_formatting_and_conversions_lower_cleanly() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let slot_sym = interner.intern("narrow_dst");
    let spec_sym = interner.intern("\"0x\"");

    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let wrap_u128_ty =
        MirType::semantic(types.intern(Type::ModularWord(NumericWidth::UnsignedBits(128))));
    let sat_u256_ty =
        MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::UnsignedBits(256))));
    let i256_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(256),
    )));
    let b256_ty =
        MirType::semantic(types.intern(Type::Bits(BitsWidth::from_bits(256).expect("bits 256"))));
    let b1024_ty =
        MirType::semantic(types.intern(Type::Bits(BitsWidth::from_bits(1024).expect("bits 1024"))));
    let b128_ty =
        MirType::semantic(types.intern(Type::Bits(BitsWidth::from_bits(128).expect("bits 128"))));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, i256_ty),
            local(1, b256_ty),
            local(2, b1024_ty),
            local(3, b1024_ty),
            local(4, sat_u256_ty),
            local(5, wrap_u128_ty),
            local(6, i64_ty),
            local(7, str_ty),
            local(8, str_ty),
            local(9, f64_ty),
            local(10, bool_ty),
            local(11, b128_ty),
            local(12, u128_ty),
        ],
        temps: vec![],
        blocks: vec![blk(
            vec![
                assign(
                    0,
                    0,
                    i256_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                ),
                convert_stmt(1, 0, i256_ty, b256_ty, None),
                assign(
                    1,
                    1,
                    b256_ty,
                    MirValueKind::Unary {
                        op: MirUnOp::BitNot,
                        operand: MirOperand::Place(local_place(1)),
                    },
                ),
                assign(
                    1,
                    2,
                    b256_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::BitXor,
                        lhs: MirOperand::Place(local_place(1)),
                        rhs: MirOperand::Constant(MirConstant::Int(255)),
                    },
                ),
                assign(
                    2,
                    3,
                    b1024_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(1))),
                ),
                assign(
                    3,
                    4,
                    b1024_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Shl,
                        lhs: MirOperand::Place(local_place(2)),
                        rhs: MirOperand::Constant(MirConstant::Int(1023)),
                    },
                ),
                convert_stmt(4, 0, i256_ty, sat_u256_ty, None),
                convert_stmt(5, 0, i256_ty, wrap_u128_ty, None),
                // Implicit narrowing assign directly into wrapping<u128> (matches wide-int.fab)
                assign(
                    5,
                    7,
                    wrap_u128_ty,
                    MirValueKind::Operand(MirOperand::Place(local_place(0))),
                ),
                convert_stmt(
                    6,
                    0,
                    i256_ty,
                    i64_ty,
                    Some(HirStoreSite {
                        kind: HirStoreKind::Declaration,
                        slot: Some(slot_sym),
                        inferred_from: None,
                        inferred_text: None,
                    }),
                ),
                convert_stmt(7, 0, i256_ty, str_ty, None),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(local_place(8)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatValue { spec: spec_sym },
                            args: vec![MirOperand::Place(local_place(0))],
                            return_ty: str_ty,
                        },
                    },
                    span: span(),
                },
                convert_stmt(9, 0, i256_ty, f64_ty, None),
                convert_stmt(0, 9, f64_ty, i256_ty, None),
                convert_stmt(0, 7, str_ty, i256_ty, None),
                assign(
                    10,
                    5,
                    bool_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Eq,
                        lhs: MirOperand::Place(local_place(0)),
                        rhs: MirOperand::Place(local_place(9)),
                    },
                ),
                assign(
                    11,
                    6,
                    b128_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(7))),
                ),
                convert_stmt(12, 11, b128_ty, u128_ty, None),
            ],
            MirTerminatorKind::Return(None),
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let decoded = lower_and_validate(func, &types, &interner);
    let imports = import_names(&decoded);
    for expected in [
        SYMBOL_WIDE_LIMBS_REINTERPRET,
        SYMBOL_WIDE_BITS_NOT,
        SYMBOL_WIDE_BITS_BINOP,
        SYMBOL_WIDE_BITS_SHIFT,
        SYMBOL_WIDE_LIMBS_STORE,
        SYMBOL_WIDE_LIMBS_TO_NARROW_STORE,
        SYMBOL_WIDE_LIMBS_TEXT,
        SYMBOL_WIDE_LIMBS_FORMAT,
        SYMBOL_WIDE_LIMBS_TO_FLOAT,
        SYMBOL_WIDE_LIMBS_FROM_FLOAT,
        SYMBOL_WIDE_LIMBS_PARSE,
        SYMBOL_WIDE_LIMBS_CMP_FLOAT,
    ] {
        assert!(
            imports.contains(&expected),
            "missing expected import {expected} in {imports:?}"
        );
    }
    assert!(
        decoded.data.iter().any(|d| {
            let s = String::from_utf8_lossy(&d.bytes);
            s.contains("narrow_dst") && s.contains("integer overflow")
        }),
        "expected wide-to-narrow trapping store suffix in data table"
    );
    // Offset-8 i128 loads from 8-byte-aligned wide slots must declare Bytes(8), not Natural (16).
    let has_i128_align8 = decoded.functions[0].blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst.op,
                Op::Load {
                    offset: 8,
                    ty: Ty::I128,
                    flags: MemFlags {
                        align: radix_lir::AlignFact::Bytes(8),
                        volatile: false,
                    },
                    ..
                }
            )
        })
    });
    assert!(
        has_i128_align8,
        "expected offset-8 Ty::I128 load to carry AlignFact::Bytes(8)"
    );
    let _ = SYMBOL_WIDE_HI;
}

#[test]
fn wide_limb_fields_in_tuple_and_runtime_array_lower_cleanly() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u256_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(256),
    )));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let tup_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        u256_ty.semantic_id(),
        i64_ty.semantic_id(),
    ])));
    let arr_ty = MirType::semantic(types.intern(Type::Array(u256_ty.semantic_id())));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, u256_ty), local(1, tup_ty), local(2, arr_ty)],
        temps: vec![],
        blocks: vec![blk(
            vec![
                assign(
                    0,
                    0,
                    u256_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(9))),
                ),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: local_place(1),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tup_ty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Place(local_place(0))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    1,
                                ))),
                            ]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: local_place(2),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: arr_ty,
                            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                                MirOperand::Place(local_place(0)),
                            )]),
                        },
                    },
                    span: span(),
                },
            ],
            MirTerminatorKind::Return(None),
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let decoded = lower_and_validate(func, &types, &interner);
    let tuple_slot = decoded.functions[0]
        .slots
        .iter()
        .find(|s| s.size == 48)
        .expect("tuple(u256, i64) slot of 40 + 8 = 48 bytes");
    assert_eq!(tuple_slot.align, 8);
}

#[test]
fn wide_radix_and_rounding_hints_match_strict_param_parity() {
    use super::{wide_radix_hint, wide_rounding_hint};
    assert_eq!(wide_radix_hint(&[]), Some(10));
    assert_eq!(wide_radix_hint(&["bin".to_owned()]), Some(2));
    assert_eq!(wide_radix_hint(&["oct".to_owned()]), Some(8));
    assert_eq!(wide_radix_hint(&["dec".to_owned()]), Some(10));
    assert_eq!(wide_radix_hint(&["hex".to_owned()]), Some(16));
    assert_eq!(wide_radix_hint(&["unknown".to_owned()]), None);
    assert_eq!(wide_radix_hint(&["hex".to_owned(), "bin".to_owned()]), None);

    assert_eq!(wide_rounding_hint(&[]), Some(3));
    assert_eq!(wide_rounding_hint(&["floor".to_owned()]), Some(0));
    assert_eq!(wide_rounding_hint(&["ceil".to_owned()]), Some(1));
    assert_eq!(wide_rounding_hint(&["half_even".to_owned()]), Some(2));
    assert_eq!(wide_rounding_hint(&["trunc".to_owned()]), Some(3));
    assert_eq!(wide_rounding_hint(&["nearest".to_owned()]), None);
    assert_eq!(
        wide_rounding_hint(&["floor".to_owned(), "ceil".to_owned()]),
        None
    );
}

#[test]
fn wide_convert_with_recovery_lowers_and_runs_without_refusal() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};

    struct WideRecHost {
        status: i32,
        narrow_out: i64,
    }
    impl RuntimeHost for WideRecHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            _args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                "__faber_rt_v1_wide_limbs_to_narrow_store" => {
                    if self.status != 0 {
                        Ok(Some(Scalar::I64(0)))
                    } else {
                        Ok(Some(Scalar::I64(self.narrow_out)))
                    }
                }
                "__faber_rt_v1_wide_limbs_from_i64" => Ok(None),
                "__faber_rt_v1_parse_status" => Ok(Some(Scalar::I32(self.status))),
                other => panic!("unexpected import `{other}`"),
            }
        }
    }

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let s192_id = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(192));
    let u32_id = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let s192_ty = MirType::semantic(s192_id);
    let u32_ty = MirType::semantic(u32_id);

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, s192_ty)],
        locals: vec![local(0, s192_ty), local(1, u32_ty)],
        temps: vec![],
        blocks: vec![blk(
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(local_place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            source_ty: s192_ty,
                            target_ty: u32_ty,
                            flavor: MirConversionFlavor::Runtime,
                            params: vec![],
                            recovery: Some(MirOperand::Constant(MirConstant::Int(99))),
                            recovery_block: None,
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Place(local_place(0))],
                        return_ty: u32_ty,
                    },
                },
                span: span(),
            }],
            MirTerminatorKind::Return(Some(MirOperand::Place(local_place(1)))),
        )],
        return_ty: u32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let wrapper = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, s192_ty), local(1, u32_ty)],
        temps: vec![],
        blocks: vec![blk(
            vec![
                assign(
                    0,
                    0,
                    s192_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(12345))),
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(local_place(1)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                source_ty: s192_ty,
                                target_ty: u32_ty,
                                flavor: MirConversionFlavor::Runtime,
                                params: vec![],
                                recovery: Some(MirOperand::Constant(MirConstant::Int(99))),
                                recovery_block: None,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(local_place(0))],
                            return_ty: u32_ty,
                        },
                    },
                    span: span(),
                },
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(local_place(1)))),
        )],
        return_ty: u32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let w_decoded = lower_and_validate(wrapper, &types, &interner);
    let w_checked = radix_lir::validate(&w_decoded).expect("validate wrapper");

    // Overflow -> falls back to 99
    let mut host_fail = WideRecHost {
        status: 1,
        narrow_out: 0,
    };
    assert_eq!(
        run(
            &w_checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0)],
            &mut host_fail
        )
        .expect("run fail"),
        Outcome::Returned(vec![Scalar::I32(99)])
    );

    // In-range -> keeps 42
    let mut host_ok = WideRecHost {
        status: 0,
        narrow_out: 42,
    };
    assert_eq!(
        run(
            &w_checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0)],
            &mut host_ok
        )
        .expect("run ok"),
        Outcome::Returned(vec![Scalar::I32(42)])
    );
    let _ = func;
}
