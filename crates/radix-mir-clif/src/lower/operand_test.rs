//! Regression tests for `saturating<u64>` and `ranged<u64>` handling in `scalar()` and
//! `returned_value()`.

use std::cell::Cell;
use std::ffi::c_void;

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirOptionOp, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue,
    MirValueId, MirValueKind,
};
use radix_types::{BitsWidth, IntPolicy, NumericWidth, Primitive, Type, TypeTable};

use crate::lower::{ProgramInput, lower_program_jit_value, lower_test::with_captured_ir};
use crate::{StructMeta, abi};

thread_local! {
    static LAST_OPT_SOME: Cell<Option<(i64, i64)>> = const { Cell::new(None) };
    static LAST_TEXT_INDEX: Cell<Option<i64>> = const { Cell::new(None) };
}

unsafe extern "C" fn tokens(
    _: *const c_void,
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

unsafe extern "C" fn boundary(_: *const c_void) {}

unsafe extern "C" fn record_opt_some(_: *const c_void, tag: i32, bits: i64) -> i64 {
    LAST_OPT_SOME.with(|cell| cell.set(Some((i64::from(tag), bits))));
    0x1000
}

unsafe extern "C" fn record_text_index(_: *const c_void, _text: *const u8, index: i64) -> i64 {
    LAST_TEXT_INDEX.with(|cell| cell.set(Some(index)));
    0x2000
}

unsafe extern "C" fn unexpected_trap(_: *const c_void, _: *const u8, _: i64) {
    std::process::abort();
}

fn assign(place: MirPlace, id: u32, ty: MirType, kind: MirValueKind) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(id),
                ty,
                kind,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn test_symbols() -> [(&'static str, *const u8); 7] {
    [
        (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
        (abi::CALL_ENTER.name, boundary as *const u8),
        (abi::CALL_LEAVE.name, boundary as *const u8),
        (abi::OPT_SOME.name, record_opt_some as *const u8),
        (abi::TEXT_INDEX.name, record_text_index as *const u8),
        (abi::TRAP.name, unexpected_trap as *const u8),
        (abi::TRAP_TEXT.name, unexpected_trap as *const u8),
    ]
}

fn run_single(types: &TypeTable, function: MirFunction) -> (crate::lower::JitProgram, Vec<String>) {
    let program = MirProgram {
        functions: vec![function],
    };
    let interner = Interner::new();
    let structs = StructMeta::default();
    let input = ProgramInput {
        program: &program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        structs: &structs,
        cli_help: None,
        device: None,
    };
    let symbols = test_symbols();
    let (result, ir) = with_captured_ir(|| lower_program_jit_value(&input, &symbols));
    (result.expect("lower operand test"), ir)
}

#[test]
fn scalar_saturating_u64_above_i64_max_in_option_some_keeps_pattern() {
    LAST_OPT_SOME.with(|cell| cell.set(None));
    let mut types = TypeTable::new();
    let sat_u64 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U64)));
    let opt_sat_u64 = MirType::semantic(types.option(sat_u64.semantic_id()));
    let span = Span::default();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: sat_u64,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: opt_sat_u64,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    sat_u64,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(u64::MAX))),
                ),
                assign(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    opt_sat_u64,
                    MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: opt_sat_u64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let (jit, ir) = run_single(&types, function);
    assert!(
        ir[0].contains("uextend.i128"),
        "expected u64_pattern check:\n{}",
        ir[0]
    );
    let mut cell = [0_i64; 2];
    // SAFETY: the fixture imports only local stubs that never dereference the arena.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(
        LAST_OPT_SOME.with(Cell::get),
        Some((abi::TAG_U64, u64::MAX.cast_signed()))
    );
}

#[test]
fn scalar_saturating_u64_above_i64_max_text_index_clamps_to_i64_max() {
    LAST_TEXT_INDEX.with(|cell| cell.set(None));
    let mut types = TypeTable::new();
    let sat_u64 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U64)));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let span = Span::default();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: text_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: sat_u64,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: text_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    MirPlace::local(MirLocalId(1)),
                    0,
                    sat_u64,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(u64::MAX))),
                ),
                assign(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    text_ty,
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::Index(MirOperand::Place(
                            MirPlace::local(MirLocalId(1)),
                        ))],
                    })),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: text_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let (jit, ir) = run_single(&types, function);
    assert!(
        ir[0].contains("uextend.i128"),
        "expected u64_pattern check before index clamp:\n{}",
        ir[0]
    );
    let mut cell = [0_i64; 2];
    // SAFETY: the fixture imports only local stubs that never dereference the arena.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(LAST_TEXT_INDEX.with(Cell::get), Some(i64::MAX));
}

#[test]
fn returned_value_saturating_u64_matching_return_keeps_pattern() {
    let mut types = TypeTable::new();
    let sat_u64 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U64)));
    let span = Span::default();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: sat_u64,
            mutable: false,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                MirPlace::local(MirLocalId(0)),
                0,
                sat_u64,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(u64::MAX))),
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span,
            },
            span,
        }],
        return_ty: sat_u64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let (jit, ir) = run_single(&types, function);
    assert!(ir[0].contains("uextend.i128"), "{}", ir[0]);
    let mut cell = [0_i64; 2];
    // SAFETY: the fixture imports only local stubs that never dereference the arena.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [abi::TAG_U64, u64::MAX.cast_signed()]);
}

#[test]
fn returned_value_saturating_and_ranged_u64_gate_on_return_ty() {
    let mut types = TypeTable::new();
    let sat_u64 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U64)));
    let ranged_u64 = MirType::semantic(types.ranged_int(
        IntPolicy::Trapping,
        NumericWidth::U64,
        0,
        i128::from(u64::MAX),
    ));
    let i64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let span = Span::default();
    let build = |operand_ty, return_ty, value| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: operand_ty,
            mutable: false,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                MirPlace::local(MirLocalId(0)),
                0,
                operand_ty,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(value))),
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span,
            },
            span,
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![build(sat_u64, i64_ty, u64::MAX)],
    };
    let interner = Interner::new();
    let structs = StructMeta::default();
    let input = ProgramInput {
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        structs: &structs,
        cli_help: None,
        device: None,
    };
    let symbols = test_symbols();
    let sat_to_i64 = lower_program_jit_value(&input, &symbols)
        .err()
        .map(|error| error.shape);
    assert_eq!(
        sat_to_i64.as_deref(),
        Some("integer constant beyond i64"),
        "saturating<u64> returned as i64 must go through narrow(), not u64_pattern()"
    );

    let (_, ranged_to_ranged) = run_single(&types, build(ranged_u64, ranged_u64, 42));
    let ranged_to_ranged = &ranged_to_ranged[0];
    assert!(
        ranged_to_ranged.contains("uextend.i128"),
        "expected u64_pattern path for ranged<u64> returned as ranged<u64>:\n{ranged_to_ranged}"
    );

    let (_, ranged_to_i64) = run_single(&types, build(ranged_u64, i64_ty, 42));
    let ranged_to_i64 = &ranged_to_i64[0];
    assert!(
        !ranged_to_i64.contains("uextend.i128"),
        "ranged<u64> returned as i64 must not take u64_pattern path:\n{ranged_to_i64}"
    );
}

#[test]
fn bits_literal_in_option_some_keeps_bits_cell_tag() {
    let mut types = TypeTable::new();
    for width in [
        BitsWidth::B8,
        BitsWidth::B16,
        BitsWidth::B32,
        BitsWidth::B64,
        BitsWidth::Width(4),
    ] {
        let bits_ty = types.bits(width);
        assert_eq!(
            crate::lower::FunctionLower::cell_tag(
                &types,
                crate::lower::Rep::Int,
                MirType::semantic(bits_ty),
            )
            .unwrap(),
            abi::bits_tag(width),
            "cell_tag for Rep::Int into {width:?}"
        );
    }
    let wide_bits_ty = types.bits(BitsWidth::Width(128));
    assert_eq!(
        crate::lower::FunctionLower::cell_tag(
            &types,
            crate::lower::Rep::Int,
            MirType::semantic(wide_bits_ty),
        )
        .unwrap(),
        abi::TAG_INT,
        "unboxed Rep::Int must not emit TAG_WIDE_BITS for wide bits"
    );

    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();
    for (width, expected_tag) in [
        (BitsWidth::B8, abi::bits_tag(BitsWidth::B8)),
        (BitsWidth::B32, abi::bits_tag(BitsWidth::B32)),
    ] {
        let bits_ty = types.bits(width);
        let opt_bits = MirType::semantic(types.option(bits_ty));
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: opt_bits,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    int_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: opt_bits,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        LAST_OPT_SOME.with(|cell| cell.set(None));
        let (jit, _) = run_single(&types, function);
        let mut cell = [0_i64; 2];
        // SAFETY: the fixture imports only local stubs that never dereference the arena.
        let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(
            LAST_OPT_SOME.with(Cell::get),
            Some((expected_tag, 0)),
            "OPT_SOME tag/payload for {width:?} ∪ none ← 0x0"
        );
    }
}
