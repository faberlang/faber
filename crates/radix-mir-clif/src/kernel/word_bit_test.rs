//! CPU lane-kernel CLIF execution tests for `MirIntrinsic::WordBit`.

use crate::kernel::{BindingFact, CellCodec, LaneKernelRequest, ParamSeed, abi};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    ValidatedMir,
};
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeTable, WordBitOp};

fn compile_word_bit_lane(
    in_ty: Type,
    in_codec: CellCodec,
    out_ty: Type,
    out_codec: CellCodec,
    op: WordBitOp,
    rot: Option<(Type, CellCodec)>,
) -> crate::kernel::LaneKernelJit {
    let mut types = TypeTable::new();
    let span = Span::default();
    let in_id = types.intern(in_ty);
    let out_id = types.intern(out_ty);
    let lane_id = types.primitive(Primitive::Int);
    let void_id = types.primitive(Primitive::Void);

    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let in_tensor = MirType::semantic(types.tensor_with_shape(in_id, shape));
    let out_tensor = MirType::semantic(types.tensor_with_shape(out_id, shape));
    let in_scalar = MirType::semantic(in_id);
    let out_scalar = MirType::semantic(out_id);
    let lane_ty = MirType::semantic(lane_id);
    let void_ty = MirType::semantic(void_id);

    let mut params = vec![MirParam {
        local: MirLocalId(0),
        name: None,
        ty: in_tensor,
        mode: MirParamMode::Owned,
        span,
    }];
    let mut locals = vec![MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: in_tensor,
        mutable: false,
        span,
    }];
    let mut param_seeds = vec![ParamSeed::Tensor {
        local: MirLocalId(0),
        binding: 0,
    }];
    let mut bindings = vec![BindingFact::Tensor {
        codec: in_codec,
        extent_args: Vec::new(),
    }];

    let rot_scalar = rot.as_ref().map(|(ty, _)| {
        let id = types.intern(ty.clone());
        MirType::semantic(id)
    });
    let rot_local = if let Some((rot_ty, rot_codec)) = rot {
        let rot_id = types.intern(rot_ty);
        let rot_tensor = MirType::semantic(types.tensor_with_shape(rot_id, shape));
        params.push(MirParam {
            local: MirLocalId(1),
            name: None,
            ty: rot_tensor,
            mode: MirParamMode::Owned,
            span,
        });
        locals.push(MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: rot_tensor,
            mutable: false,
            span,
        });
        param_seeds.push(ParamSeed::Tensor {
            local: MirLocalId(1),
            binding: 1,
        });
        bindings.push(BindingFact::Tensor {
            codec: rot_codec,
            extent_args: Vec::new(),
        });
        Some(1u32)
    } else {
        None
    };

    let out_local = if rot_local.is_some() { 2 } else { 1 };
    let lane_local = out_local + 1;
    params.push(MirParam {
        local: MirLocalId(out_local),
        name: None,
        ty: out_tensor,
        mode: MirParamMode::MutRef,
        span,
    });
    params.push(MirParam {
        local: MirLocalId(lane_local),
        name: None,
        ty: lane_ty,
        mode: MirParamMode::Owned,
        span,
    });
    locals.push(MirLocal {
        id: MirLocalId(out_local),
        name: None,
        ty: out_tensor,
        mutable: true,
        span,
    });
    locals.push(MirLocal {
        id: MirLocalId(lane_local),
        name: None,
        ty: lane_ty,
        mutable: false,
        span,
    });
    param_seeds.push(ParamSeed::Tensor {
        local: MirLocalId(out_local),
        binding: bindings.len(),
    });
    bindings.push(BindingFact::Tensor {
        codec: out_codec,
        extent_args: Vec::new(),
    });
    param_seeds.push(ParamSeed::Lane {
        local: MirLocalId(lane_local),
    });

    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(lane_local)));
    let indexed = |id: u32| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id)),
        projections: vec![MirProjection::Index(lane_op.clone())],
    };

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
    let mut statements = vec![MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(0)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(indexed(0))),
                ty: in_scalar,
                span,
            },
        },
        span,
    }];
    let mut call_args = vec![MirOperand::Temp(MirTempId(0))];
    if let (Some(rl), Some(rs)) = (rot_local, rot_scalar) {
        temps.push(MirTemp {
            id: MirTempId(2),
            ty: rs,
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(2)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Operand(MirOperand::Place(indexed(rl))),
                    ty: rs,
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
            place: indexed(out_local),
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
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(&types),
    )
    .expect("word_bit lane MIR validates");
    let interner = Interner::new();
    crate::kernel::compile_lane_kernel(&LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params: param_seeds,
        bindings,
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    })
    .expect("compile word_bit lane kernel")
}

fn invoke(jit: &crate::kernel::LaneKernelJit, args: &mut [abi::PackedArgRepr]) -> [u32; 3] {
    let mut status = [u32::MAX; 3];
    // SAFETY: descriptors refer to four live cells each; writable output is exclusive.
    unsafe { (jit.entry())(0, 4, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    status
}

fn read_desc<T>(values: &[T]) -> abi::PackedArgRepr {
    abi::PackedArgRepr {
        read: values.as_ptr().cast(),
        scratch: std::ptr::null_mut(),
        len: std::mem::size_of_val(values),
        element: u32::try_from(std::mem::size_of::<T>()).unwrap(),
    }
}

fn write_desc<T>(values: &mut [T]) -> abi::PackedArgRepr {
    let ptr = values.as_mut_ptr();
    abi::PackedArgRepr {
        read: ptr.cast(),
        scratch: ptr.cast(),
        len: std::mem::size_of_val(values),
        element: u32::try_from(std::mem::size_of::<T>()).unwrap(),
    }
}

#[test]
fn word_bit_cpu_kernel_executes_all_seven_ops() {
    let i8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::I8);
    let u8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U8);
    let u32_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U32);
    let u64_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U64);
    let b64_t = Type::Bits(BitsWidth::B64);
    let int_t = Type::Primitive(Primitive::Int);

    // i8.ones() -> u8
    let jit = compile_word_bit_lane(
        i8_t.clone(),
        CellCodec::I8,
        u8_t.clone(),
        CellCodec::U8,
        WordBitOp::Ones,
        None,
    );
    let inp: [i8; 4] = [0, 1, -128, -1];
    let mut out = [0u8; 4];
    let status = invoke(&jit, &mut [read_desc(&inp), write_desc(&mut out)]);
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out, [0, 1, 1, 8]);

    // i8.clz() -> u8
    let jit = compile_word_bit_lane(
        i8_t.clone(),
        CellCodec::I8,
        u8_t.clone(),
        CellCodec::U8,
        WordBitOp::Clz,
        None,
    );
    let mut out = [0u8; 4];
    let status = invoke(&jit, &mut [read_desc(&inp), write_desc(&mut out)]);
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out, [8, 7, 0, 0]);

    // u8.ctz() -> u8
    let jit = compile_word_bit_lane(
        u8_t.clone(),
        CellCodec::U8,
        u8_t.clone(),
        CellCodec::U8,
        WordBitOp::Ctz,
        None,
    );
    let inp_u8: [u8; 4] = [0, 1, 8, 0x80];
    let mut out = [0u8; 4];
    let status = invoke(&jit, &mut [read_desc(&inp_u8), write_desc(&mut out)]);
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out, [8, 0, 3, 7]);

    // u8.rotl(k) and u8.rotr(k)
    let jit = compile_word_bit_lane(
        u8_t.clone(),
        CellCodec::U8,
        u8_t.clone(),
        CellCodec::U8,
        WordBitOp::Rotl,
        Some((int_t.clone(), CellCodec::I64)),
    );
    let inp_rot: [u8; 4] = [0x81, 0x81, 0x01, 0x80];
    let ks: [i64; 4] = [0, 9, 7, 1];
    let mut out = [0u8; 4];
    let status = invoke(
        &jit,
        &mut [read_desc(&inp_rot), read_desc(&ks), write_desc(&mut out)],
    );
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out, [0x81, 0x03, 0x80, 0x01]);

    let jit = compile_word_bit_lane(
        u8_t.clone(),
        CellCodec::U8,
        u8_t,
        CellCodec::U8,
        WordBitOp::Rotr,
        Some((int_t, CellCodec::I64)),
    );
    let mut out = [0u8; 4];
    let status = invoke(
        &jit,
        &mut [read_desc(&inp_rot), read_desc(&ks), write_desc(&mut out)],
    );
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out, [0x81, 0xC0, 0x02, 0x40]);

    // u32.bswap()
    let jit = compile_word_bit_lane(
        u32_t.clone(),
        CellCodec::U32,
        u32_t,
        CellCodec::U32,
        WordBitOp::Bswap,
        None,
    );
    let inp_u32: [u32; 4] = [0x1234_5678, 0x0000_0001, 0xAABB_CCDD, 0];
    let mut out_u32 = [0u32; 4];
    let status = invoke(&jit, &mut [read_desc(&inp_u32), write_desc(&mut out_u32)]);
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out_u32, [0x7856_3412, 0x0100_0000, 0xDDCC_BBAA, 0]);

    // b64.reverse() and u64.clz()
    let jit = compile_word_bit_lane(
        b64_t.clone(),
        CellCodec::U64,
        b64_t,
        CellCodec::U64,
        WordBitOp::Reverse,
        None,
    );
    let inp_b64: [u64; 4] = [0, 1, 1 << 63, 0xF000_0000_0000_000F];
    let mut out_b64 = [0u64; 4];
    let status = invoke(&jit, &mut [read_desc(&inp_b64), write_desc(&mut out_b64)]);
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out_b64, [0, 1 << 63, 1, 0xF000_0000_0000_000F]);

    let jit = compile_word_bit_lane(
        u64_t.clone(),
        CellCodec::U64,
        u64_t,
        CellCodec::U64,
        WordBitOp::Clz,
        None,
    );
    let inp_u64: [u64; 4] = [0, 1, 1 << 63, 0x00FF_0000_0000_0000];
    let mut out_u64 = [0u64; 4];
    let status = invoke(&jit, &mut [read_desc(&inp_u64), write_desc(&mut out_u64)]);
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(out_u64, [64, 63, 0, 8]);
}

#[test]
fn word_bit_cpu_kernel_negative_signed_rotate_returns_fatal_arithmetic() {
    let u8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U8);
    let int_t = Type::Primitive(Primitive::Int);
    let jit = compile_word_bit_lane(
        u8_t.clone(),
        CellCodec::U8,
        u8_t,
        CellCodec::U8,
        WordBitOp::Rotl,
        Some((int_t, CellCodec::I64)),
    );
    let inp: [u8; 4] = [0x81, 0x81, 0x81, 0x81];
    let ks: [i64; 4] = [1, 2, -1, 3];
    let mut out = [0u8; 4];
    let status = invoke(
        &jit,
        &mut [read_desc(&inp), read_desc(&ks), write_desc(&mut out)],
    );
    assert_eq!(status[0], abi::FATAL_ARITHMETIC);
    assert_eq!(status[1], 2, "fault must report offending lane 2");
}
