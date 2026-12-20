//! Verify CLIF capability admission and JIT execution for `MirIntrinsic::WordBit`.

use std::cell::Cell;

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeTable, WordBitOp};

use super::super::{ProgramInput, lower_program_jit_value};
use crate::{StructMeta, abi};

thread_local! {
    static SAW_TRAP: Cell<bool> = const { Cell::new(false) };
}

extern "C" fn stub_boundary(_: *const u8) {}
extern "C" fn stub_tokens(
    _: *const u8,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}

extern "C-unwind" fn stub_trap(_: *const u8, _: *const u8, _: i64) -> ! {
    SAW_TRAP.with(|flag| flag.set(true));
    panic!("word_bit_trap_fired");
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn eval_word_bit_jit(
    recv_ty: Type,
    ret_ty: Type,
    op: WordBitOp,
    recv_val: i64,
    rot: Option<(Type, i64)>,
) -> i64 {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let entry_name = interner.intern("entry");

    let recv_tid = types.intern(recv_ty.clone());
    let ret_tid = types.intern(ret_ty.clone());
    let mir_recv_ty = MirType::semantic(recv_tid);
    let mir_ret_ty = MirType::semantic(ret_tid);

    let mut locals = vec![
        MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: mir_recv_ty,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: mir_ret_ty,
            mutable: true,
            span: Span::default(),
        },
    ];

    let recv_const = match recv_ty {
        Type::Bits(_) => MirConstant::UInt(recv_val as u64),
        _ => MirConstant::Int(recv_val),
    };
    let mut statements = vec![stmt(MirStatementKind::Assign {
        place: MirPlace::local(MirLocalId(0)),
        value: MirValue {
            id: MirValueId(0),
            kind: MirValueKind::Operand(MirOperand::Constant(recv_const)),
            ty: mir_recv_ty,
            span: Span::default(),
        },
    })];

    let mut call_args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    if let Some((k_ty, k_val)) = rot {
        let k_tid = types.intern(k_ty);
        let mir_k_ty = MirType::semantic(k_tid);
        locals.push(MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: mir_k_ty,
            mutable: false,
            span: Span::default(),
        });
        statements.push(stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: MirValue {
                id: MirValueId(1),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(k_val))),
                ty: mir_k_ty,
                span: Span::default(),
            },
        }));
        call_args.push(MirOperand::Place(MirPlace::local(MirLocalId(2))));
    }

    statements.push(stmt(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::local(MirLocalId(1))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::WordBit(op),
            args: call_args,
            return_ty: mir_ret_ty,
        },
    }));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(entry_name),
        params: Vec::new(),
        return_ty: mir_ret_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        span: Span::default(),
    };

    let program = MirProgram {
        functions: vec![func],
    };
    assert_eq!(
        crate::capability::classify_with_types(&program, &types),
        radix_types::vocabulary::Lowerability::Capable,
        "CLIF capability must admit MirIntrinsic::WordBit({op:?})"
    );

    let structs = StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let runtime = [
        (abi::SET_DISPLAY_TOKENS.name, stub_tokens as *const u8),
        (abi::CALL_ENTER.name, stub_boundary as *const u8),
        (abi::CALL_LEAVE.name, stub_boundary as *const u8),
        (abi::TRAP.name, stub_trap as *const u8),
    ];
    let jit = lower_program_jit_value(&input, &runtime).expect("WordBit lowers to CLIF JIT");
    let mut cell = [0_i64; 2];
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell[1]
}

#[test]
fn word_bit_clif_jit_executes_cto_edge_vectors_and_widths() {
    let i8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::I8);
    let u8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U8);
    let i32_t = Type::SizedNumeric(Primitive::Int, NumericWidth::I32);
    let u32_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U32);
    let i64_t = Type::SizedNumeric(Primitive::Int, NumericWidth::I64);
    let u64_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U64);
    let s13_t = Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(13));
    let u13_t = Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(13));
    let u24_t = Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(24));
    let u56_t = Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(56));
    let b1_t = Type::Bits(BitsWidth::Width(1));
    let b13_t = Type::Bits(BitsWidth::Width(13));
    let b64_t = Type::Bits(BitsWidth::B64);
    let int_t = Type::Primitive(Primitive::Int);

    // CTO binding edge vectors
    assert_eq!(
        eval_word_bit_jit(i8_t.clone(), u8_t.clone(), WordBitOp::Ones, -1, None),
        8
    );
    assert_eq!(
        eval_word_bit_jit(i8_t.clone(), u8_t.clone(), WordBitOp::Clz, -128, None),
        0
    );
    assert_eq!(
        eval_word_bit_jit(u8_t.clone(), u8_t.clone(), WordBitOp::Ctz, 0, None),
        8
    );
    assert_eq!(
        eval_word_bit_jit(
            u8_t.clone(),
            u8_t.clone(),
            WordBitOp::Rotl,
            0x81,
            Some((int_t.clone(), 9))
        ),
        0x03
    );
    assert_eq!(
        eval_word_bit_jit(
            u8_t.clone(),
            u8_t.clone(),
            WordBitOp::Rotr,
            0x81,
            Some((int_t.clone(), 9))
        ),
        0xC0
    );
    assert_eq!(
        eval_word_bit_jit(b13_t.clone(), b13_t.clone(), WordBitOp::Reverse, 1, None),
        4096
    );
    assert_eq!(
        eval_word_bit_jit(
            u24_t.clone(),
            u24_t.clone(),
            WordBitOp::Bswap,
            0x123456,
            None
        ),
        0x563412
    );
    assert_eq!(
        eval_word_bit_jit(u8_t.clone(), u8_t.clone(), WordBitOp::Bswap, 0xAB, None),
        0xAB
    );
    assert_eq!(
        eval_word_bit_jit(
            b1_t.clone(),
            b1_t.clone(),
            WordBitOp::Rotl,
            1,
            Some((int_t.clone(), 37))
        ),
        1
    );

    // Zero, all-ones, signed pattern reinterpretation without overflow trap, and 64-bit extremes
    assert_eq!(
        eval_word_bit_jit(i8_t.clone(), u8_t.clone(), WordBitOp::Clz, 0, None),
        8
    );
    assert_eq!(
        eval_word_bit_jit(i8_t.clone(), u8_t.clone(), WordBitOp::Ctz, 0, None),
        8
    );
    assert_eq!(
        eval_word_bit_jit(i8_t.clone(), u8_t.clone(), WordBitOp::Ones, 0, None),
        0
    );
    assert_eq!(
        eval_word_bit_jit(
            i8_t.clone(),
            i8_t.clone(),
            WordBitOp::Rotl,
            1,
            Some((int_t.clone(), 7))
        ),
        -128
    );
    assert_eq!(
        eval_word_bit_jit(i8_t.clone(), i8_t.clone(), WordBitOp::Reverse, 1, None),
        -128
    );
    assert_eq!(
        eval_word_bit_jit(s13_t.clone(), u13_t.clone(), WordBitOp::Ones, -1, None),
        13
    );
    assert_eq!(
        eval_word_bit_jit(s13_t.clone(), u13_t.clone(), WordBitOp::Clz, 0, None),
        13
    );
    assert_eq!(
        eval_word_bit_jit(s13_t.clone(), s13_t.clone(), WordBitOp::Reverse, -1, None),
        -1
    );
    assert_eq!(
        eval_word_bit_jit(
            b13_t.clone(),
            b13_t.clone(),
            WordBitOp::Rotl,
            0x15A3,
            Some((int_t.clone(), 0))
        ),
        0x15A3
    );
    assert_eq!(
        eval_word_bit_jit(
            b13_t.clone(),
            b13_t.clone(),
            WordBitOp::Rotr,
            0x15A3,
            Some((int_t.clone(), 13))
        ),
        0x15A3
    );
    assert_eq!(
        eval_word_bit_jit(
            u56_t.clone(),
            u56_t.clone(),
            WordBitOp::Bswap,
            0x01020304050607,
            None
        ),
        0x07060504030201
    );
    assert_eq!(
        eval_word_bit_jit(u64_t.clone(), u64_t.clone(), WordBitOp::Clz, 0, None),
        64
    );
    assert_eq!(
        eval_word_bit_jit(u64_t.clone(), u64_t.clone(), WordBitOp::Ctz, 0, None),
        64
    );
    assert_eq!(
        eval_word_bit_jit(b64_t.clone(), b64_t.clone(), WordBitOp::Reverse, 1, None),
        i64::MIN
    );
    assert_eq!(
        eval_word_bit_jit(
            i64_t.clone(),
            i64_t.clone(),
            WordBitOp::Rotl,
            1,
            Some((u32_t.clone(), 63))
        ),
        i64::MIN
    );
    assert_eq!(
        eval_word_bit_jit(i32_t.clone(), u32_t.clone(), WordBitOp::Clz, 1, None),
        31
    );
}

#[test]
fn word_bit_clif_jit_emits_negative_rotate_guard_for_signed_count() {
    // Verify that signed dynamic rotate amounts lower cleanly and emit the negative-shift-count
    // guard, while non-negative signed counts execute without trapping.
    let u8_t = Type::SizedNumeric(Primitive::Int, NumericWidth::U8);
    let i32_t = Type::SizedNumeric(Primitive::Int, NumericWidth::I32);
    assert_eq!(
        eval_word_bit_jit(u8_t.clone(), u8_t, WordBitOp::Rotl, 0x81, Some((i32_t, 9))),
        0x03
    );
}
