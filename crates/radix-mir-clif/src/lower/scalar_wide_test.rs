use super::{MirBinOp, NumericWidth, result_fits, scalar_range};

#[test]
fn scalar_wide_bounds_prove_exact_results() {
    let unsigned = scalar_range(NumericWidth::U64).unwrap_or((0, 0));
    let signed = scalar_range(NumericWidth::I64).unwrap_or((0, 0));
    let u128_width = NumericWidth::UnsignedBits(128);
    let i128_width = NumericWidth::SignedBits(128);
    assert!(result_fits(MirBinOp::Add, unsigned, unsigned, u128_width));
    assert!(result_fits(MirBinOp::Sub, unsigned, unsigned, i128_width));
    assert!(!result_fits(MirBinOp::Sub, unsigned, unsigned, u128_width));
    assert!(result_fits(MirBinOp::Add, signed, signed, i128_width));
    assert!(result_fits(MirBinOp::Sub, signed, unsigned, i128_width));
    assert!(result_fits(MirBinOp::Mul, signed, signed, i128_width));
    assert!(result_fits(MirBinOp::Mul, unsigned, unsigned, u128_width));
    assert!(!result_fits(MirBinOp::Mul, unsigned, unsigned, i128_width));
    assert!(result_fits(MirBinOp::Mul, signed, unsigned, i128_width));
    assert!(!result_fits(
        MirBinOp::Add,
        unsigned,
        unsigned,
        NumericWidth::SignedBits(65)
    ));
    assert_eq!(scalar_range(i128_width), None);
    assert_eq!(unsigned.1 + unsigned.1, 2 * i128::from(u64::MAX));
    assert_eq!(0 - unsigned.1, -i128::from(u64::MAX));
}

use std::cell::UnsafeCell;
use std::ffi::c_void;

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirStatement, MirStatementKind,
    MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{Primitive, TypeTable};

use crate::lower::{ProgramInput, lower_program_jit_value, lower_test::with_captured_ir};
use crate::{StructMeta, abi};

thread_local! {
    // The value shim boxes the returned wide slot. Keep that copy alive until it is inspected.
    static BOXED: UnsafeCell<[u64; 3]> = const { UnsafeCell::new([0; 3]) };
}

unsafe extern "C" fn box_wide(_: *const c_void, src: *const u8) -> i64 {
    BOXED.with(|slot| {
        let dst = slot.get().cast::<u8>();
        // SAFETY: the test only returns 128-bit slots, each containing 24 bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, 24) };
        dst as usize as i64
    })
}

unsafe extern "C" fn copy_wide(_: *const c_void, dst: *mut u8, src: *const u8, _: i32) {
    // SAFETY: both slots contain the same 128-bit value and may alias.
    unsafe { std::ptr::copy(src, dst, 24) };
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

unsafe extern "C" fn unexpected_helper() {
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

/// Build real MIR with typed local operands and inspect the returned wide slot.
fn run_case(
    op: MirBinOp,
    left_width: NumericWidth,
    right_width: NumericWidth,
    result_width: NumericWidth,
    left: MirConstant,
    right: MirConstant,
    escaping: bool,
) -> ([u64; 3], String) {
    let mut types = TypeTable::new();
    let left_ty = MirType::semantic(types.sized_numeric(Primitive::Int, left_width));
    let right_ty = MirType::semantic(types.sized_numeric(Primitive::Int, right_width));
    let result_ty = MirType::semantic(types.sized_numeric(Primitive::Int, result_width));
    let span = Span::default();
    let mut statements = vec![assign(
        MirPlace::temp(MirTempId(0)),
        0,
        result_ty,
        MirValueKind::Binary {
            op,
            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
        },
    )];
    if escaping {
        statements.push(assign(
            MirPlace::temp(MirTempId(1)),
            1,
            result_ty,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
        ));
    }
    let program = MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![],
                temps: vec![MirTemp {
                    id: MirTempId(0),
                    ty: result_ty,
                    span,
                }],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::temp(MirTempId(0))),
                            callee: MirCallee::Function(MirFunctionId(1)),
                            args: vec![MirOperand::Constant(left), MirOperand::Constant(right)],
                        },
                        span,
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                        span,
                    },
                    span,
                }],
                return_ty: result_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            },
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![
                    MirParam {
                        local: MirLocalId(0),
                        name: None,
                        ty: left_ty,
                        mode: MirParamMode::Owned,
                        span,
                    },
                    MirParam {
                        local: MirLocalId(1),
                        name: None,
                        ty: right_ty,
                        mode: MirParamMode::Owned,
                        span,
                    },
                ],
                locals: vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: left_ty,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: right_ty,
                        mutable: false,
                        span,
                    },
                ],
                temps: vec![
                    MirTemp {
                        id: MirTempId(0),
                        ty: result_ty,
                        span,
                    },
                    MirTemp {
                        id: MirTempId(1),
                        ty: result_ty,
                        span,
                    },
                ],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements,
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                        span,
                    },
                    span,
                }],
                return_ty: result_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            },
        ],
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
    let symbols = [
        (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
        (abi::CALL_ENTER.name, boundary as *const u8),
        (abi::CALL_LEAVE.name, boundary as *const u8),
        (abi::WIDE_LIMBS_BOX.name, box_wide as *const u8),
        (abi::WIDE_LIMBS_COPY.name, copy_wide as *const u8),
        (
            abi::WIDE_LIMBS_FROM_I64.name,
            unexpected_helper as *const u8,
        ),
        (
            abi::WIDE_LIMBS_FROM_U64.name,
            unexpected_helper as *const u8,
        ),
        (
            abi::WIDE_LIMBS_FROM_I128.name,
            unexpected_helper as *const u8,
        ),
        (abi::WIDE_LIMBS_BINOP.name, unexpected_helper as *const u8),
        (abi::TRAP.name, unexpected_helper as *const u8),
        (abi::TRAP_TEXT.name, unexpected_helper as *const u8),
    ];
    let (jit, ir) = with_captured_ir(|| {
        lower_program_jit_value(&input, &symbols).expect("lower wide scalar test")
    });
    if escaping {
        // The ordinary limb path is inspected without executing the aborting helper stubs.
        return ([0; 3], ir[1].clone());
    }
    assert!(
        !ir[1].contains(WIDE_BINOP_SIGNATURE),
        "unexpected limb binary: {}",
        ir[1]
    );
    let mut cell = [0_i64; 2];
    // SAFETY: the shim writes two words and the test runtime stubs implement its ABI.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], abi::TAG_WIDE_INT);
    let slot = BOXED.with(|slot| unsafe { *slot.get() });
    (slot, ir[1].clone())
}

// Captured CLIF uses function references instead of import names. This is the
// unique signature of WIDE_LIMBS_BINOP in these programs on 64-bit hosts.
const WIDE_BINOP_SIGNATURE: &str = "(i64, i64, i32, i64, i64, i32, i32)";

#[test]
fn scalar_wide_native_add_sub_executes_without_limb_binary() {
    let u128_width = NumericWidth::UnsignedBits(128);
    let i128_width = NumericWidth::SignedBits(128);
    let cases = [
        (
            MirBinOp::Add,
            NumericWidth::U64,
            NumericWidth::U64,
            u128_width,
            MirConstant::UInt(u64::MAX),
            MirConstant::UInt(u64::MAX),
            (u64::MAX - 1, 1),
        ),
        (
            MirBinOp::Sub,
            NumericWidth::U64,
            NumericWidth::U64,
            i128_width,
            MirConstant::UInt(0),
            MirConstant::UInt(u64::MAX),
            (1, u64::MAX),
        ),
        (
            MirBinOp::Add,
            NumericWidth::I64,
            NumericWidth::I64,
            i128_width,
            MirConstant::Int(i64::MIN),
            MirConstant::Int(i64::MIN),
            (0, u64::MAX),
        ),
        (
            MirBinOp::Sub,
            NumericWidth::I64,
            NumericWidth::I64,
            i128_width,
            MirConstant::Int(i64::MAX),
            MirConstant::Int(i64::MIN),
            (u64::MAX, 0),
        ),
        (
            MirBinOp::Add,
            NumericWidth::I64,
            NumericWidth::U64,
            i128_width,
            MirConstant::Int(-1),
            MirConstant::UInt(u64::MAX),
            (u64::MAX - 1, 0),
        ),
    ];
    for (op, a, b, width, left, right, expected) in cases {
        let (slot, ir) = run_case(op, a, b, width, left, right, false);
        assert_eq!((slot[1], slot[2]), expected);
        assert!(!ir.contains(WIDE_BINOP_SIGNATURE), "{ir}");
    }
}

#[test]
fn scalar_wide_escaping_value_keeps_limb_path() {
    let (_, ir) = run_case(
        MirBinOp::Add,
        NumericWidth::U64,
        NumericWidth::U64,
        NumericWidth::UnsignedBits(128),
        MirConstant::UInt(u64::MAX),
        MirConstant::UInt(u64::MAX),
        true,
    );
    assert!(ir.contains(WIDE_BINOP_SIGNATURE), "{ir}");
}

#[test]
fn scalar_wide_native_products_execute_without_limb_binary() {
    let cases = [
        (
            NumericWidth::U64,
            NumericWidth::U64,
            NumericWidth::UnsignedBits(128),
            MirConstant::UInt(u64::MAX),
            MirConstant::UInt(u64::MAX),
            (1, u64::MAX - 1),
        ),
        (
            NumericWidth::I64,
            NumericWidth::I64,
            NumericWidth::SignedBits(128),
            MirConstant::Int(i64::MIN),
            MirConstant::Int(i64::MIN),
            (0, 1 << 62),
        ),
        (
            NumericWidth::I64,
            NumericWidth::U64,
            NumericWidth::SignedBits(128),
            MirConstant::Int(-2),
            MirConstant::UInt(u64::MAX),
            (2, u64::MAX - 1),
        ),
        (
            NumericWidth::U64,
            NumericWidth::I64,
            NumericWidth::SignedBits(128),
            MirConstant::UInt(u64::MAX),
            MirConstant::Int(-1),
            (1, u64::MAX),
        ),
    ];
    for (a, b, width, left, right, expected) in cases {
        let (slot, ir) = run_case(MirBinOp::Mul, a, b, width, left, right, false);
        assert_eq!((slot[1], slot[2]), expected);
        assert!(!ir.contains(WIDE_BINOP_SIGNATURE), "{ir}");
    }
}

#[test]
fn scalar_wide_rejects_noncanonical_unsigned_bits_64() {
    use super::scalar_type_range;
    use radix_types::Type;

    assert_eq!(
        scalar_type_range(&Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::UnsignedBits(64),
        )),
        None
    );
    assert_eq!(
        scalar_type_range(&Type::SizedNumeric(Primitive::Int, NumericWidth::U64)),
        Some((0, i128::from(u64::MAX)))
    );
    assert_eq!(
        scalar_type_range(&Type::SizedNumeric(Primitive::Int, NumericWidth::I64)),
        Some((i128::from(i64::MIN), i128::from(i64::MAX)))
    );
    assert_eq!(scalar_type_range(&Type::Primitive(Primitive::Int)), None);
}

#[test]
fn scalar_wide_rejects_non_int_shared_cell_slot() {
    use radix_mir::{MirAggregate, MirAggregateFields, MirAggregateKind};

    let mut types = TypeTable::new();
    let operand_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let result_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let span = Span::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: operand_ty,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: operand_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: result_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::SharedCell,
                                ty: operand_ty,
                                fields: MirAggregateFields::Ordered(vec![]),
                            },
                        },
                        span,
                    },
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        0,
                        result_ty,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        },
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                    span,
                },
                span,
            }],
            return_ty: result_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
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
    let symbols = [
        (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
        (abi::CALL_ENTER.name, boundary as *const u8),
        (abi::CALL_LEAVE.name, boundary as *const u8),
        (abi::WIDE_LIMBS_BOX.name, box_wide as *const u8),
        (abi::WIDE_LIMBS_COPY.name, copy_wide as *const u8),
        (abi::WIDE_LIMBS_BINOP.name, unexpected_helper as *const u8),
        (abi::TRAP.name, unexpected_helper as *const u8),
        (abi::TRAP_TEXT.name, unexpected_helper as *const u8),
    ];
    let result = with_captured_ir(|| lower_program_jit_value(&input, &symbols));
    assert!(
        result.0.is_err(),
        "shared cell handle must not be fed to scalar_wide iadd: {:?}",
        result.1
    );
}
