//! Integer switch-case equality on non-wide `Bits` subjects (`b8`, `b32`, `b64`)
//! and preservation of wide `Bits` (`b128`) switch lowering.

use crate::lower::{ProgramInput, lower_program_jit_value};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirPlace, MirProgram, MirStatement, MirStatementKind, MirSwitchCase, MirTerminator,
    MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{BitsWidth, Primitive, TypeTable};
use std::sync::atomic::{AtomicUsize, Ordering};

unsafe extern "C" fn stub_display_tokens(
    _arena: *const std::ffi::c_void,
    _true: *const std::ffi::c_void,
    _true_len: i64,
    _false: *const std::ffi::c_void,
    _false_len: i64,
    _none: *const std::ffi::c_void,
    _none_len: i64,
    _tuple: *const std::ffi::c_void,
    _tuple_len: i64,
) {
}

unsafe extern "C" fn stub_call_boundary(_arena: *const std::ffi::c_void) {}

/// Build a single-function MIR program that initializes a `Bits(width)` local to `subject`,
/// switches on it over `cases` (returning each arm's `i64` code), and returns `default_result`
/// on fallthrough.
fn bits_switch_program(
    width: BitsWidth,
    subject: MirConstant,
    cases: &[(MirConstant, i64)],
    default_result: i64,
) -> (TypeTable, MirProgram) {
    let mut types = TypeTable::new();
    let bits_ty = MirType::semantic(types.bits(width));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    let mut switch_cases = Vec::with_capacity(cases.len());
    let mut blocks = Vec::with_capacity(cases.len() + 2);

    let default_block = MirBlockId((cases.len() + 1) as u32);
    for (idx, (case_const, _)) in cases.iter().enumerate() {
        switch_cases.push(MirSwitchCase {
            value: case_const.clone(),
            target: MirBlockId((idx + 1) as u32),
        });
    }

    blocks.push(MirBlock {
        id: MirBlockId(0),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    ty: bits_ty,
                    kind: MirValueKind::Operand(MirOperand::Constant(subject)),
                    span,
                },
            },
            span,
        }],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Switch {
                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                cases: switch_cases,
                default: default_block,
            },
            span,
        },
        span,
    });

    for (idx, (_, result)) in cases.iter().enumerate() {
        blocks.push(MirBlock {
            id: MirBlockId((idx + 1) as u32),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                    *result,
                )))),
                span,
            },
            span,
        });
    }

    blocks.push(MirBlock {
        id: default_block,
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                default_result,
            )))),
            span,
        },
        span,
    });

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: bits_ty,
                mutable: false,
                span,
            }],
            temps: Vec::new(),
            blocks,
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };

    (types, program)
}

fn run_bits_switch(
    width: BitsWidth,
    subject: MirConstant,
    cases: &[(MirConstant, i64)],
    default_result: i64,
) -> i64 {
    let (types, program) = bits_switch_program(width, subject, cases, default_result);
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let runtime = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            stub_display_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, stub_call_boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, stub_call_boundary as *const u8),
    ];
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
    let jit = lower_program_jit_value(&input, &runtime)
        .expect("non-wide bits switch lowers and executes on JIT");
    let mut cell = [0_i64; 2];
    // SAFETY: runtime stubs ignore the arena and `cell` holds the two shim return words.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], crate::abi::TAG_INT);
    cell[1]
}

#[test]
fn narrow_bits_switch_matches_exact_integer_cases_and_falls_through() {
    assert_eq!(
        run_bits_switch(
            BitsWidth::B8,
            MirConstant::Int(0xFF),
            &[(MirConstant::Int(0xFF), 1)],
            0
        ),
        1,
    );
    assert_eq!(
        run_bits_switch(
            BitsWidth::B8,
            MirConstant::Int(254),
            &[(MirConstant::Int(0xFF), 1)],
            0
        ),
        0,
    );
    assert_eq!(
        run_bits_switch(
            BitsWidth::B32,
            MirConstant::Int(0xFFFF_FFFF),
            &[(MirConstant::Int(0xFFFF_FFFF), 1)],
            0,
        ),
        1,
    );
    assert_eq!(
        run_bits_switch(
            BitsWidth::B32,
            MirConstant::Int(0xFFFF_FFFE),
            &[(MirConstant::Int(0xFFFF_FFFF), 1)],
            0,
        ),
        0,
    );
    assert_eq!(
        run_bits_switch(
            BitsWidth::B64,
            MirConstant::Int(0xFF),
            &[(MirConstant::Int(0xFF), 1)],
            0,
        ),
        1,
    );
    assert_eq!(
        run_bits_switch(
            BitsWidth::B64,
            MirConstant::Int(254),
            &[(MirConstant::Int(0xFF), 1)],
            0,
        ),
        0,
    );
}

#[test]
fn narrow_bits_switch_zero_extends_high_bit_b64_without_aliasing_negative_int() {
    let cases = [
        (MirConstant::Int(-1), 10),
        (MirConstant::Int(i64::MIN), 20),
        (MirConstant::UInt(u64::MAX), 1),
        (MirConstant::UInt(1_u64 << 63), 2),
    ];
    assert_eq!(
        run_bits_switch(BitsWidth::B64, MirConstant::UInt(u64::MAX), &cases, 0),
        1,
    );
    assert_eq!(
        run_bits_switch(BitsWidth::B64, MirConstant::UInt(1_u64 << 63), &cases, 0),
        2,
    );
    assert_eq!(
        run_bits_switch(BitsWidth::B64, MirConstant::UInt(u64::MAX - 1), &cases, 0),
        0,
    );
}

#[test]
fn narrow_bits_switch_preserves_overwide_case_patterns() {
    let cases = [
        (MirConstant::Int(0x1FF), 10),
        (MirConstant::UInt(0x8000_0000_0000_00FF), 20),
        (MirConstant::Int(-1), 30),
        (MirConstant::Int(0xFF), 1),
    ];
    assert_eq!(
        run_bits_switch(BitsWidth::B8, MirConstant::Int(0xFF), &cases, 0),
        1,
    );
    assert_eq!(
        run_bits_switch(BitsWidth::B8, MirConstant::Int(254), &cases, 0),
        0,
    );
}

static WIDE_CMP_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn stub_wide_from_i64(
    _arena: *const std::ffi::c_void,
    out: *mut u8,
    val: i64,
    _bits: i32,
    _signed: i32,
    _is_bits: i32,
) {
    // SAFETY: Cranelift allocated at least 24 bytes for the 128-bit stack slot.
    unsafe {
        out.cast::<i64>().write(val);
    }
}

unsafe extern "C" fn stub_wide_copy(
    _arena: *const std::ffi::c_void,
    dst: *mut u8,
    src: *const u8,
    _bits: i32,
) {
    // SAFETY: Cranelift allocated both 128-bit stack slots.
    unsafe {
        dst.cast::<i64>().write(src.cast::<i64>().read());
    }
}

unsafe extern "C" fn stub_wide_cmp(
    _arena: *const std::ffi::c_void,
    lhs: *const u8,
    rhs: *const u8,
) -> i32 {
    WIDE_CMP_CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: both pointers reference 128-bit stack slots initialized above.
    let (a, b) = unsafe { (lhs.cast::<i64>().read(), rhs.cast::<i64>().read()) };
    match a.cmp(&b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

#[test]
fn wide_bits_switch_keeps_wide_limbs_comparison_route() {
    let width = BitsWidth::from_bits(128).expect("128-bit wide bits");
    let (types, program) = bits_switch_program(
        width,
        MirConstant::Int(0xFF),
        &[(MirConstant::Int(0xFF), 1)],
        0,
    );
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let runtime = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            stub_display_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, stub_call_boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, stub_call_boundary as *const u8),
        (
            crate::abi::WIDE_LIMBS_FROM_I64.name,
            stub_wide_from_i64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_COPY.name,
            stub_wide_copy as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, stub_wide_cmp as *const u8),
    ];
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
    let before = WIDE_CMP_CALLS.load(Ordering::Relaxed);
    let jit = lower_program_jit_value(&input, &runtime)
        .expect("wide bits switch lowers and executes on JIT");
    let mut cell = [0_i64; 2];
    // SAFETY: runtime stubs ignore the arena and `cell` holds the two shim return words.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], crate::abi::TAG_INT);
    assert_eq!(cell[1], 1);
    assert!(
        WIDE_CMP_CALLS.load(Ordering::Relaxed) > before,
        "wide bits switch must continue invoking WIDE_LIMBS_CMP",
    );
}
