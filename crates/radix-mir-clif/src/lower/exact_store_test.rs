use std::ffi::c_void;

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp,
    MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

use crate::lower::{ProgramInput, lower_program_jit_value, lower_test::with_captured_ir};
use crate::{StructMeta, abi};

unsafe extern "C" fn boundary(_: *const c_void) {}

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

unsafe extern "C" fn unexpected() {
    std::process::abort();
}

/// Build the same direct store and an interrupted control with identical operands.
fn run_case(
    width: NumericWidth,
    op: MirBinOp,
    a: MirConstant,
    b: MirConstant,
    escaping: bool,
    inspect_only: bool,
) -> (i64, String) {
    let mut types = TypeTable::new();
    let scalar = MirType::semantic(types.sized_numeric(Primitive::Int, width));
    let wide_width = match (width, op) {
        (NumericWidth::U64, MirBinOp::Add) => NumericWidth::UnsignedBits(128),
        _ => NumericWidth::SignedBits(128),
    };
    let wide = MirType::semantic(types.sized_numeric(Primitive::Int, wide_width));
    let span = Span::default();
    let assign = |id, place, ty, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(id),
                ty,
                kind,
                span,
            },
        },
        span,
    };
    let mut statements = vec![assign(
        2,
        MirPlace::temp(MirTempId(0)),
        wide,
        MirValueKind::Binary {
            op,
            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
        },
    )];
    if escaping {
        statements.push(assign(
            3,
            MirPlace::temp(MirTempId(2)),
            wide,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
        ));
    }
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind: radix_hir::HirStoreKind::Return,
                        slot: None,
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: wide,
                    target_ty: scalar,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(0))],
                return_ty: scalar,
            },
        },
        span,
    });
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: scalar,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Constant(a), MirOperand::Constant(b)],
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: scalar,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: (0..2)
            .map(|id| MirParam {
                local: MirLocalId(id),
                name: None,
                ty: scalar,
                mode: MirParamMode::Owned,
                span,
            })
            .collect(),
        locals: (0..2)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty: scalar,
                mutable: false,
                span,
            })
            .collect(),
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: wide,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: scalar,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: wide,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span,
            },
            span,
        }],
        return_ty: scalar,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let program = MirProgram {
        functions: vec![entry, callee],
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
        (abi::WIDE_LIMBS_FROM_I64.name, unexpected as *const u8),
        (abi::WIDE_LIMBS_FROM_U64.name, unexpected as *const u8),
        (abi::WIDE_LIMBS_FROM_I128.name, unexpected as *const u8),
        (abi::WIDE_LIMBS_BINOP.name, unexpected as *const u8),
        (
            abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            unexpected as *const u8,
        ),
        (abi::WIDE_LIMBS_COPY.name, unexpected as *const u8),
        (abi::TRAP.name, unexpected as *const u8),
        (abi::TRAP_TEXT.name, unexpected as *const u8),
        (abi::TRAP_STORE.name, unexpected as *const u8),
        (abi::TRAP_STORE_WIDE.name, unexpected as *const u8),
        (abi::PARSE_STATUS.name, unexpected as *const u8),
        (abi::WIDE_HI.name, unexpected as *const u8),
    ];
    let (jit, ir) =
        with_captured_ir(|| lower_program_jit_value(&input, &symbols).expect("lower exact store"));
    // The interrupted control may use runtime wide helpers, so inspect it only.
    if escaping || inspect_only {
        return (0, ir[1].clone());
    }
    let mut cell = [0_i64; 2];
    // SAFETY: the shim writes two words and all called runtime entries are supplied.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(
        cell[0],
        if width == NumericWidth::U64 {
            abi::TAG_U64
        } else {
            abi::TAG_INT
        }
    );
    (cell[1], ir[1].clone())
}

#[test]
fn exact_store_native_fit_and_interrupted_control() {
    let cases = [
        (
            NumericWidth::I64,
            MirBinOp::Add,
            MirConstant::Int(i64::MAX - 1),
            MirConstant::Int(1),
            i64::MAX,
        ),
        (
            NumericWidth::I64,
            MirBinOp::Sub,
            MirConstant::Int(i64::MIN + 1),
            MirConstant::Int(1),
            i64::MIN,
        ),
        (
            NumericWidth::U64,
            MirBinOp::Add,
            MirConstant::UInt(u64::MAX - 1),
            MirConstant::UInt(1),
            -1,
        ),
        (
            NumericWidth::U64,
            MirBinOp::Sub,
            MirConstant::UInt(1),
            MirConstant::UInt(1),
            0,
        ),
    ];
    for (width, op, a, b, expected) in cases {
        let (actual, ir) = run_case(width, op, a.clone(), b.clone(), false, false);
        assert_eq!(actual, expected);
        let (_, control) = run_case(width, op, a, b, true, true);
        assert!(control.contains("stack_addr"), "{control}");
        // Only the cold replay may materialize the wide temporary.
        let hot = ir.split("brif").next().unwrap_or(&ir);
        assert!(!hot.contains("stack_addr"), "{ir}");
    }
}

#[test]
fn exact_store_overflow_edges_keep_cold_store() {
    let cases = [
        (
            NumericWidth::I64,
            MirBinOp::Add,
            MirConstant::Int(i64::MAX),
            MirConstant::Int(1),
            "sadd_overflow",
        ),
        (
            NumericWidth::I64,
            MirBinOp::Add,
            MirConstant::Int(i64::MIN),
            MirConstant::Int(-1),
            "sadd_overflow",
        ),
        (
            NumericWidth::I64,
            MirBinOp::Sub,
            MirConstant::Int(i64::MIN),
            MirConstant::Int(1),
            "ssub_overflow",
        ),
        (
            NumericWidth::I64,
            MirBinOp::Sub,
            MirConstant::Int(i64::MAX),
            MirConstant::Int(-1),
            "ssub_overflow",
        ),
        (
            NumericWidth::U64,
            MirBinOp::Add,
            MirConstant::UInt(u64::MAX),
            MirConstant::UInt(1),
            "uadd_overflow",
        ),
        (
            NumericWidth::U64,
            MirBinOp::Sub,
            MirConstant::UInt(0),
            MirConstant::UInt(1),
            "usub_overflow",
        ),
    ];
    for (width, op, a, b, flag) in cases {
        let (_, ir) = run_case(width, op, a, b, false, true);
        let hot = ir.split("brif").next().unwrap_or(&ir);
        assert!(hot.contains(flag), "{ir}");
        assert!(!hot.contains("stack_addr"), "{ir}");
        assert!(ir.contains("cold:"), "{ir}");
    }
}
