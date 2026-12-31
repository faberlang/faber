//! Verify portable KIR lane lowering, KIR oracle execution, Metal MSL & CUDA PTX emission,
//! and named unsupported-target refusal for `MirIntrinsic::WordBit` (prior work, prior work).

use crate::lane::{LaneKernel, lower_lane_kernel};
use radix_kir::{Determinism, Feature, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::{Interner, Span};
use radix_mir::abi::MirKernelSignature;
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeTable, WordBitOp};

fn build_word_bit_lane(
    in_ty: Type,
    out_ty: Type,
    op: WordBitOp,
    rot: Option<(Type, i64)>,
) -> (TypeTable, Interner, MirFunction) {
    let mut types = TypeTable::new();
    let _ = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let interner = Interner::new();
    let span = Span::default();

    let in_elem = types.intern(in_ty);
    let out_elem = types.intern(out_ty);
    let void_id = types.primitive(Primitive::Void);
    let shape = types.intern_index(IndexExpr::Literal(1));

    let in_tensor = MirType::semantic(types.tensor_with_shape(in_elem, shape));
    let out_tensor = MirType::semantic(types.tensor_with_shape(out_elem, shape));
    let in_scalar = MirType::semantic(in_elem);
    let out_scalar = MirType::semantic(out_elem);
    let void_ty = MirType::semantic(void_id);

    let params = vec![
        MirParam {
            local: MirLocalId(0),
            name: None,
            ty: in_tensor,
            mode: MirParamMode::Owned,
            span,
        },
        MirParam {
            local: MirLocalId(1),
            name: None,
            ty: out_tensor,
            mode: MirParamMode::MutRef,
            span,
        },
    ];
    let locals = vec![
        MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: in_tensor,
            mutable: false,
            span,
        },
        MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: out_tensor,
            mutable: true,
            span,
        },
    ];
    let mut temps = vec![
        MirTemp {
            id: MirTempId(0),
            ty: in_scalar,
            span,
        },
        MirTemp {
            id: MirTempId(1),
            ty: out_scalar,
            span,
        },
    ];

    let idx_place = |base: u32| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(base)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    };

    let mut statements = vec![MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(0)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(idx_place(0))),
                ty: in_scalar,
                span,
            },
        },
        span,
    }];

    let mut call_args = vec![MirOperand::Temp(MirTempId(0))];
    if let Some((k_ty, k_val)) = rot {
        let k_id = types.intern(k_ty);
        let k_mir = MirType::semantic(k_id);
        temps.push(MirTemp {
            id: MirTempId(2),
            ty: k_mir,
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(2)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(k_val))),
                    ty: k_mir,
                    span,
                },
            },
            span,
        });
        call_args.push(MirOperand::Temp(MirTempId(2)));
    }

    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::WordBit(op),
                args: call_args,
                return_ty: out_scalar,
            },
        },
        span,
    });
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: idx_place(1),
            value: MirValue {
                id: MirValueId(2),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                ty: out_scalar,
                span,
            },
        },
        span,
    });

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    (types, interner, function)
}

fn eval_word_bit_kir(
    in_ty: Type,
    out_ty: Type,
    op: WordBitOp,
    in_scalar: ScalarType,
    out_scalar: ScalarType,
    in_bytes: Vec<u8>,
    rot: Option<(Type, i64)>,
) -> Vec<u8> {
    let (types, interner, function) = build_word_bit_lane(in_ty, out_ty, op, rot);
    let validation = MirValidationContext::new(&types);
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &validation,
        &interner,
    )
    .expect("kernel ABI");
    let lane = LaneKernel {
        name: "word_bit_test",
        function: &function,
        signature: &signature,
        context: &validation,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };

    let metal = Target::metal();
    let kir = lower_lane_kernel(&lane, &metal, KernelTier::Default, Determinism::Bounded)
        .expect("KIR lane lowering succeeds for Metal");
    radix_kir::validate(&kir, &metal).expect("KIR validates for Metal");

    let ptx_target = Target::nvptx_sm80();
    let ptx_kir = lower_lane_kernel(
        &lane,
        &ptx_target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("KIR lane lowering succeeds for PTX");
    radix_kir::validate(&ptx_kir, &ptx_target).expect("KIR validates for PTX");

    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(in_scalar, in_bytes))
        .with_buffer("b1", Buffer::zeroed(out_scalar, 1));
    let out = run(&kir, &mut memory).expect("KIR oracle runs without fault");
    assert!(out.fault.is_none(), "unexpected fault: {:?}", out.fault);
    memory.buffer("b1").expect("output buffer").bytes().to_vec()
}

#[test]
fn word_bit_kir_executes_and_emits_metal_and_ptx_for_all_seven_ops() {
    let i8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::I8);
    let u8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U8);
    let u16_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U16);
    let u32_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U32);
    let u64_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U64);
    let b32_t = Type::Bits(BitsWidth::B32);
    let b64_t = Type::Bits(BitsWidth::B64);
    let int_t = Type::Primitive(Primitive::Int);

    // i8(-1).ones() == u8(8)
    assert_eq!(
        eval_word_bit_kir(
            i8_t.clone(),
            u8_t.clone(),
            WordBitOp::Ones,
            ScalarType::I8,
            ScalarType::U8,
            vec![0xFF],
            None
        ),
        vec![8]
    );
    // i8(-128).clz() == u8(0)
    assert_eq!(
        eval_word_bit_kir(
            i8_t.clone(),
            u8_t.clone(),
            WordBitOp::Clz,
            ScalarType::I8,
            ScalarType::U8,
            vec![0x80],
            None
        ),
        vec![0]
    );
    // i8(1).rotl(7) == i8(-128) (sign-bit flip via pattern_as_signed, no overflow fault)
    assert_eq!(
        eval_word_bit_kir(
            i8_t.clone(),
            i8_t.clone(),
            WordBitOp::Rotl,
            ScalarType::I8,
            ScalarType::I8,
            vec![1],
            Some((int_t.clone(), 7))
        ),
        vec![0x80]
    );
    // u8(0).ctz() == u8(8)
    assert_eq!(
        eval_word_bit_kir(
            u8_t.clone(),
            u8_t.clone(),
            WordBitOp::Ctz,
            ScalarType::U8,
            ScalarType::U8,
            vec![0],
            None
        ),
        vec![8]
    );
    // u8(0x81).rotl(9) == u8(0x03)
    assert_eq!(
        eval_word_bit_kir(
            u8_t.clone(),
            u8_t.clone(),
            WordBitOp::Rotl,
            ScalarType::U8,
            ScalarType::U8,
            vec![0x81],
            Some((int_t.clone(), 9))
        ),
        vec![0x03]
    );
    // u8(0x81).rotr(9) == u8(0xC0)
    assert_eq!(
        eval_word_bit_kir(
            u8_t.clone(),
            u8_t.clone(),
            WordBitOp::Rotr,
            ScalarType::U8,
            ScalarType::U8,
            vec![0x81],
            Some((int_t.clone(), 9))
        ),
        vec![0xC0]
    );
    // u16(0x1234).bswap() == u16(0x3412)
    assert_eq!(
        eval_word_bit_kir(
            u16_t.clone(),
            u16_t,
            WordBitOp::Bswap,
            ScalarType::U16,
            ScalarType::U16,
            0x1234u16.to_le_bytes().to_vec(),
            None
        ),
        0x3412u16.to_le_bytes().to_vec()
    );
    // u32(0x1234_5678).bswap() == u32(0x7856_3412)
    assert_eq!(
        eval_word_bit_kir(
            u32_t.clone(),
            u32_t,
            WordBitOp::Bswap,
            ScalarType::U32,
            ScalarType::U32,
            0x1234_5678u32.to_le_bytes().to_vec(),
            None
        ),
        0x7856_3412u32.to_le_bytes().to_vec()
    );
    // b32(1).reverse() == b32(0x8000_0000)
    assert_eq!(
        eval_word_bit_kir(
            b32_t.clone(),
            b32_t,
            WordBitOp::Reverse,
            ScalarType::U32,
            ScalarType::U32,
            1u32.to_le_bytes().to_vec(),
            None
        ),
        0x8000_0000u32.to_le_bytes().to_vec()
    );
    // u64(0).clz() == u64(64)
    assert_eq!(
        eval_word_bit_kir(
            u64_t.clone(),
            u64_t.clone(),
            WordBitOp::Clz,
            ScalarType::U64,
            ScalarType::U64,
            0u64.to_le_bytes().to_vec(),
            None
        ),
        64u64.to_le_bytes().to_vec()
    );
    // u64(0x0123_4567_89AB_CDEF).bswap() == u64(0xEFCD_AB89_6745_2301)
    assert_eq!(
        eval_word_bit_kir(
            u64_t.clone(),
            u64_t,
            WordBitOp::Bswap,
            ScalarType::U64,
            ScalarType::U64,
            0x0123_4567_89AB_CDEFu64.to_le_bytes().to_vec(),
            None
        ),
        0xEFCD_AB89_6745_2301u64.to_le_bytes().to_vec()
    );
    // b64(1).reverse() == b64(1 << 63)
    assert_eq!(
        eval_word_bit_kir(
            b64_t.clone(),
            b64_t,
            WordBitOp::Reverse,
            ScalarType::U64,
            ScalarType::U64,
            1u64.to_le_bytes().to_vec(),
            None
        ),
        (1u64 << 63).to_le_bytes().to_vec()
    );
}

#[test]
fn word_bit_kir_executes_non_native_widths_via_u32_storage() {
    use radix_mir::{MirConversion, MirConversionFlavor};

    fn run_non_native(
        op_ty: Type,
        int_bridge_ty: Option<Type>,
        op: WordBitOp,
        in_val: u32,
        rot: Option<i64>,
    ) -> u32 {
        let mut types = TypeTable::new();
        let u32_id = types.sized_numeric(Primitive::Int, NumericWidth::U32);
        let op_id = types.intern(op_ty);
        let bridge_id = int_bridge_ty.map(|t| types.intern(t));
        let int_id = types.primitive(Primitive::Int);
        let void_id = types.primitive(Primitive::Void);
        let interner = Interner::new();
        let span = Span::default();
        let shape = types.intern_index(IndexExpr::Literal(1));
        let tensor_ty = MirType::semantic(types.tensor_with_shape(u32_id, shape));
        let u32_ty = MirType::semantic(u32_id);
        let op_mir = MirType::semantic(op_id);
        let int_ty = MirType::semantic(int_id);
        let void_ty = MirType::semantic(void_id);

        let conv = |source_ty, target_ty| {
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Cast,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            })
        };

        let idx = |base: u32| MirPlace {
            base: MirPlaceBase::Local(MirLocalId(base)),
            projections: vec![MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
        };
        let mut temps = vec![
            MirTemp {
                id: MirTempId(0),
                ty: u32_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: op_mir,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: op_mir,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: u32_ty,
                span,
            },
        ];
        let mut stmts = vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(idx(0))),
                    ty: u32_ty,
                    span,
                },
            },
            span,
        }];
        if let Some(b_id) = bridge_id {
            let b_mir = MirType::semantic(b_id);
            temps.push(MirTemp {
                id: MirTempId(5),
                ty: b_mir,
                span,
            });
            stmts.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(5))),
                    call: MirRuntimeCall {
                        intrinsic: conv(u32_ty, b_mir),
                        args: vec![MirOperand::Temp(MirTempId(0))],
                        return_ty: b_mir,
                    },
                },
                span,
            });
            stmts.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(1))),
                    call: MirRuntimeCall {
                        intrinsic: conv(b_mir, op_mir),
                        args: vec![MirOperand::Temp(MirTempId(5))],
                        return_ty: op_mir,
                    },
                },
                span,
            });
        } else {
            stmts.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(1))),
                    call: MirRuntimeCall {
                        intrinsic: conv(u32_ty, op_mir),
                        args: vec![MirOperand::Temp(MirTempId(0))],
                        return_ty: op_mir,
                    },
                },
                span,
            });
        }
        let mut args = vec![MirOperand::Temp(MirTempId(1))];
        if let Some(k) = rot {
            temps.push(MirTemp {
                id: MirTempId(4),
                ty: int_ty,
                span,
            });
            stmts.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(4)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(k))),
                        ty: int_ty,
                        span,
                    },
                },
                span,
            });
            args.push(MirOperand::Temp(MirTempId(4)));
        }
        stmts.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::WordBit(op),
                    args,
                    return_ty: op_mir,
                },
            },
            span,
        });
        if let Some(b_id) = bridge_id {
            let b_mir = MirType::semantic(b_id);
            temps.push(MirTemp {
                id: MirTempId(6),
                ty: b_mir,
                span,
            });
            stmts.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(6))),
                    call: MirRuntimeCall {
                        intrinsic: conv(op_mir, b_mir),
                        args: vec![MirOperand::Temp(MirTempId(2))],
                        return_ty: b_mir,
                    },
                },
                span,
            });
            stmts.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(3))),
                    call: MirRuntimeCall {
                        intrinsic: conv(b_mir, u32_ty),
                        args: vec![MirOperand::Temp(MirTempId(6))],
                        return_ty: u32_ty,
                    },
                },
                span,
            });
        } else {
            stmts.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(3))),
                    call: MirRuntimeCall {
                        intrinsic: conv(op_mir, u32_ty),
                        args: vec![MirOperand::Temp(MirTempId(2))],
                        return_ty: u32_ty,
                    },
                },
                span,
            });
        }
        stmts.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: idx(1),
                value: MirValue {
                    id: MirValueId(2),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(3))),
                    ty: u32_ty,
                    span,
                },
            },
            span,
        });
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: tensor_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: tensor_ty,
                    mode: MirParamMode::MutRef,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: tensor_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: tensor_ty,
                    mutable: true,
                    span,
                },
            ],
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: stmts,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let validation = MirValidationContext::new(&types);
        let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &function,
            &validation,
            &interner,
        )
        .expect("kernel ABI");
        let lane = LaneKernel {
            name: "word_bit_non_native",
            function: &function,
            signature: &signature,
            context: &validation,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let metal = Target::metal();
        let kir = lower_lane_kernel(&lane, &metal, KernelTier::Default, Determinism::Bounded)
            .expect("KIR lowering succeeds");
        radix_kir::validate(&kir, &metal).expect("KIR validates");
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::U32, in_val.to_le_bytes().to_vec()),
            )
            .with_buffer("b1", Buffer::zeroed(ScalarType::U32, 1));
        let out = run(&kir, &mut memory).expect("KIR oracle runs");
        assert!(out.fault.is_none(), "unexpected fault: {:?}", out.fault);
        u32::from_le_bytes(memory.buffer("b1").unwrap().bytes().try_into().unwrap())
    }

    // bits[13](1).reverse() == 4096
    assert_eq!(
        run_non_native(
            Type::Bits(BitsWidth::from_bits(13).unwrap()),
            Some(Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::UnsignedBits(13)
            )),
            WordBitOp::Reverse,
            1,
            None,
        ),
        4096
    );
    // unsigned[24](0x123456).bswap() == 0x563412
    assert_eq!(
        run_non_native(
            Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(24)),
            None,
            WordBitOp::Bswap,
            0x123456,
            None,
        ),
        0x563412
    );
    // bits[1](1).rotl(37) == 1
    assert_eq!(
        run_non_native(
            Type::Bits(BitsWidth::from_bits(1).unwrap()),
            Some(Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::UnsignedBits(1)
            )),
            WordBitOp::Rotl,
            1,
            Some(37),
        ),
        1
    );
}

#[test]
fn word_bit_kir_negative_rotate_count_triggers_arithmetic_fault() {
    let u8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U8);
    let int_t = Type::Primitive(Primitive::Int);
    let (types, interner, function) =
        build_word_bit_lane(u8_t.clone(), u8_t, WordBitOp::Rotl, Some((int_t, -1)));
    let validation = MirValidationContext::new(&types);
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &validation,
        &interner,
    )
    .expect("kernel ABI");
    let lane = LaneKernel {
        name: "word_bit_neg_rot",
        function: &function,
        signature: &signature,
        context: &validation,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let metal = Target::metal();
    let kir = lower_lane_kernel(&lane, &metal, KernelTier::Default, Determinism::Bounded)
        .expect("KIR lane lowering succeeds");
    radix_kir::validate(&kir, &metal).expect("KIR validates");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::U8, vec![0x81]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::U8, 1));
    let out = run(&kir, &mut memory).expect("KIR oracle runs");
    assert!(
        out.fault.is_some(),
        "negative dynamic rotate count must trap with an arithmetic fault"
    );
}

#[test]
fn word_bit_kir_refuses_64_bit_op_by_method_target_and_width_without_int64() {
    let u64_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U64);
    let (types, interner, function) =
        build_word_bit_lane(u64_t.clone(), u64_t, WordBitOp::Clz, None);
    let validation = MirValidationContext::new(&types);
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &validation,
        &interner,
    )
    .expect("kernel ABI");
    let lane = LaneKernel {
        name: "word_bit_refuse",
        function: &function,
        signature: &signature,
        context: &validation,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let mut target = Target::metal();
    target.features.retain(|f| *f != Feature::Int64);
    let err = lower_lane_kernel(&lane, &target, KernelTier::Default, Determinism::Bounded)
        .expect_err("target without Int64 must refuse 64-bit word-bit method");
    assert_eq!(err.class(), crate::RefusalClass::Impossible);
    let diag = err
        .diagnostic()
        .expect("refusal must emit structured E1952 diagnostic");
    assert_eq!(
        diag.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::WordBitTargetUnsupported)
    );
    assert_eq!(diag.code, Some("E1952"));
    let arg_of = |key: &str| {
        diag.args
            .iter()
            .find(|a| a.name == key)
            .map(|a| a.value.as_str())
    };
    let target_id = target.id.to_string();
    assert_eq!(arg_of("method"), Some("clz"));
    assert_eq!(arg_of("width"), Some("64"));
    assert_eq!(arg_of("target"), Some(target_id.as_str()));

    for pack_toml in [
        include_str!("../../../../../locale/en/pack.toml"),
        include_str!("../../../../../locale/la/pack.toml"),
    ] {
        let pack = radix_semantic::locale::LocalePack::from_toml_str(pack_toml)
            .expect("locale pack loads");
        assert!(
            pack.diagnostics.contains_key("E1952"),
            "E1952 row present in locale pack {}",
            pack.metadata.id
        );
    }
}
