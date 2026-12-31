//! Companion unit tests for aggregate, scalar, and collection lowering helpers.

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{
    FloatFormat, FloatPolicy, MirMathFunction, NumericWidth, Primitive, Type, TypeTable,
};

use crate::StructMeta;
use crate::abi;
use crate::lower::{ProgramInput, lower_program};

use super::aggregate::map_runtime_kind;
use super::scalar::{
    float_format_of_type, is_unsigned_int_type, pack_float_format, scalar_math_runtime_code,
};

#[test]
fn map_runtime_kind_distinguishes_ledger_set_and_map() {
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let ledger = Type::Ledger(int_ty, int_ty);
    let map = Type::Map(int_ty, int_ty);
    let set = Type::Set(int_ty);

    assert_eq!(map_runtime_kind(&ledger, false), abi::MAP_KIND_LEDGER);
    assert_eq!(map_runtime_kind(&set, true), 1);
    assert_eq!(map_runtime_kind(&map, false), 0);
}

#[test]
fn scalar_math_runtime_codes_match_host_abi_table() {
    let expected = [
        (MirMathFunction::Asinh, 13),
        (MirMathFunction::Acosh, 14),
        (MirMathFunction::Atanh, 15),
        (MirMathFunction::Exp2, 16),
        (MirMathFunction::Log2, 17),
        (MirMathFunction::Expm1, 18),
        (MirMathFunction::Log1p, 19),
        // Fallback code for functions normally lowered via libm/instructions.
        (MirMathFunction::Sin, 5),
    ];
    for (function, code) in expected {
        assert_eq!(scalar_math_runtime_code(function), code, "{function:?}");
    }
}

#[test]
fn pack_float_format_encodes_sign_exponent_and_mantissa_bytes() {
    assert_eq!(
        pack_float_format(FloatFormat::F64),
        (1 << 16) | (11 << 8) | 52
    );
    assert_eq!(
        pack_float_format(FloatFormat::F32),
        (1 << 16) | (8 << 8) | 23
    );
    assert_eq!(
        pack_float_format(FloatFormat::F16),
        (1 << 16) | (5 << 8) | 10
    );
}

#[test]
fn unsigned_int_and_float_format_classification_handles_wrappers() {
    let mut types = TypeTable::new();
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
    let u64_mod = types.intern(Type::ModularWord(NumericWidth::U64));
    let u16_sat = types.intern(Type::SaturatingWord(NumericWidth::U16));
    let i32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let f16_policy = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F16,
    ));
    let default_float = types.primitive(Primitive::Float);

    assert!(is_unsigned_int_type(&types, u32_ty));
    assert!(is_unsigned_int_type(&types, u64_mod));
    assert!(is_unsigned_int_type(&types, u16_sat));
    assert!(!is_unsigned_int_type(&types, i32_ty));
    assert!(!is_unsigned_int_type(&types, f32_ty));

    assert_eq!(float_format_of_type(&types, f32_ty), FloatFormat::F32);
    assert_eq!(float_format_of_type(&types, f16_policy), FloatFormat::F16);
    assert_eq!(
        float_format_of_type(&types, default_float),
        FloatFormat::F64
    );
}

fn build_single_statement_program(
    locals: Vec<MirLocal>,
    statement: MirStatementKind,
    return_ty: MirType,
) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: statement,
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

#[test]
fn unsupported_collection_operation_declines_with_named_slug() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Uppercase),
        args: vec![MirOperand::Constant(MirConstant::Int(42))],
        return_ty: int_ty,
    };
    let program = build_single_statement_program(
        Vec::new(),
        MirStatementKind::RuntimeCall {
            destination: None,
            call,
        },
        unit_ty,
    );
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let error = lower_program(&input).expect_err("uppercase on signed must decline");
    assert_eq!(error.slug, Some("clif_collection_operation_on_not_yet"));
}

#[test]
fn set_construction_with_spread_declines_with_named_slug() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let int_id = types.primitive(Primitive::Int);
    let set_ty = MirType::semantic(types.set(int_id));
    let local = MirLocalId(0);
    let aggregate = MirAggregate {
        kind: MirAggregateKind::Set,
        ty: set_ty,
        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(MirOperand::Place(
            MirPlace::local(local),
        ))]),
    };
    let program = build_single_statement_program(
        vec![MirLocal {
            id: local,
            name: None,
            ty: set_ty,
            mutable: true,
            span: Span::default(),
        }],
        MirStatementKind::Construct {
            destination: MirPlace::local(local),
            aggregate,
        },
        unit_ty,
    );
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let error = lower_program(&input).expect_err("set spread must decline");
    assert_eq!(error.slug, Some("clif_set_spread_not_yet"));
}

#[test]
fn text_find_requires_canonical_three_operand_shape() {
    let args = [
        MirOperand::Constant(MirConstant::Int(7)),
        MirOperand::Constant(MirConstant::Int(8)),
        MirOperand::Constant(MirConstant::Int(9)),
        MirOperand::Constant(MirConstant::Int(10)),
    ];
    let Some((needle, offset)) = super::text::find_operands(&args[..3]) else {
        panic!("three operands must be accepted");
    };
    assert!(matches!(needle, MirOperand::Constant(MirConstant::Int(8))));
    assert!(matches!(offset, MirOperand::Constant(MirConstant::Int(9))));
    assert!(super::text::find_operands(&args[..2]).is_none());
    assert!(super::text::find_operands(&args).is_none());
}

/// List-join lowering names the linear runtime join: the receiver lowers as a
/// list handle and the text separator as a scalar, and the emitted object
/// imports `__faber_clif_v1_text_join_list` (never the pair `text_join`).
#[test]
fn list_join_names_the_linear_runtime_join() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let list_ty = MirType::semantic(types.array(types.primitive(Primitive::String)));
    let receiver = MirLocalId(0);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Join),
        args: vec![
            MirOperand::Place(MirPlace::local(receiver)),
            MirOperand::Constant(MirConstant::String(interner.intern(", "))),
        ],
        return_ty: text_ty,
    };
    let program = build_single_statement_program(
        vec![MirLocal {
            id: receiver,
            name: None,
            ty: list_ty,
            mutable: false,
            span: Span::default(),
        }],
        MirStatementKind::RuntimeCall {
            destination: None,
            call,
        },
        unit_ty,
    );
    let object = crate::emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("list join lowers");
    let names = |name: &str| {
        object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes())
    };
    assert!(
        names("__faber_clif_v1_text_join_list"),
        "the object names the linear list join"
    );
    assert!(
        !names("__faber_clif_v1_text_join\u{0}"),
        "the object does not call the pair text join"
    );
}

#[test]
fn slice_from_text_slice_bytes_and_text_byte_len_emit_expected_abi_imports_and_jit_calls() {
    use std::cell::Cell;

    thread_local! {
        static BYTE_LEN_CALLS: Cell<usize> = const { Cell::new(0) };
        static SLICE_BYTES_ARGS: Cell<(i64, i64)> = const { Cell::new((-1, -1)) };
        static SLICE_FROM_START: Cell<i64> = const { Cell::new(-1) };
    }

    unsafe fn decode_handle<'a>(handle: *const u8) -> &'a [u8] {
        // SAFETY: CLIF literal text handles store `{ len: i64, bytes: [u8; len] }` inline.
        let len = unsafe { *(handle.cast::<i64>()) } as usize;
        unsafe { std::slice::from_raw_parts(handle.add(8), len) }
    }

    extern "C" fn stub_boundary(_: *const u8) {}
    extern "C" fn stub_trap(_: *const u8, _: *const u8, _: i64) -> ! {
        std::process::abort()
    }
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
    extern "C" fn stub_byte_len(_: *const u8, handle: *const u8) -> i64 {
        BYTE_LEN_CALLS.with(|c| c.set(c.get() + 1));
        // SAFETY: `handle` points to a CLIF literal text handle.
        let bytes = unsafe { decode_handle(handle) };
        assert_eq!(bytes, b"abcdef");
        bytes.len() as i64
    }
    extern "C" fn stub_slice_bytes(
        _: *const u8,
        handle: *const u8,
        start: i64,
        end: i64,
    ) -> *const u8 {
        SLICE_BYTES_ARGS.with(|c| c.set((start, end)));
        // SAFETY: `handle` points to a CLIF literal text handle.
        assert_eq!(unsafe { decode_handle(handle) }, b"abcdef");
        handle
    }
    extern "C" fn stub_slice_from(_: *const u8, handle: *const u8, start: i64) -> *const u8 {
        SLICE_FROM_START.with(|c| c.set(start));
        // SAFETY: `handle` points to a CLIF literal text handle.
        assert_eq!(unsafe { decode_handle(handle) }, b"hello world");
        handle
    }

    let types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ascii_sym = interner.intern("abcdef");
    let text_sym = interner.intern("hello world");

    let stmt = |kind| MirStatement {
        kind,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: Some(interner.intern("entry")),
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: int_ty,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: text_ty,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: text_ty,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TextByteLen),
                            args: vec![MirOperand::Constant(MirConstant::Ascii(ascii_sym))],
                            return_ty: int_ty,
                        },
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TextSliceBytes),
                            args: vec![
                                MirOperand::Constant(MirConstant::Ascii(ascii_sym)),
                                MirOperand::Constant(MirConstant::Int(1)),
                                MirOperand::Constant(MirConstant::Int(4)),
                            ],
                            return_ty: text_ty,
                        },
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::SliceFrom),
                            args: vec![
                                MirOperand::Constant(MirConstant::String(text_sym)),
                                MirOperand::Constant(MirConstant::Int(6)),
                            ],
                            return_ty: text_ty,
                        },
                    }),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    assert_eq!(
        crate::capability::classify_with_types(&program, &types),
        radix_types::vocabulary::Lowerability::Capable
    );

    let object = crate::emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("slice/byte-len ops emit object");
    for symbol in [
        abi::TEXT_BYTE_LEN.name,
        abi::TEXT_SLICE_BYTES.name,
        abi::TEXT_SLICE_FROM.name,
    ] {
        assert!(
            object
                .bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "missing ABI symbol {symbol}"
        );
    }

    BYTE_LEN_CALLS.with(|c| c.set(0));
    SLICE_BYTES_ARGS.with(|c| c.set((-1, -1)));
    SLICE_FROM_START.with(|c| c.set(-1));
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
        (abi::TEXT_BYTE_LEN.name, stub_byte_len as *const u8),
        (abi::TEXT_SLICE_BYTES.name, stub_slice_bytes as *const u8),
        (abi::TEXT_SLICE_FROM.name, stub_slice_from as *const u8),
        (abi::TRAP.name, stub_trap as *const u8),
    ];
    let jit = crate::lower::lower_program_jit(&input, &runtime).expect("JIT lowers");
    // SAFETY: literal text handles live in the JIT module for the duration of this call.
    let byte_len = unsafe { (jit.incipit())(std::ptr::null()) };
    assert_eq!(byte_len, 6);
    assert_eq!(BYTE_LEN_CALLS.with(Cell::get), 1);
    assert_eq!(SLICE_BYTES_ARGS.with(Cell::get), (1, 4));
    assert_eq!(SLICE_FROM_START.with(Cell::get), 6);
}
