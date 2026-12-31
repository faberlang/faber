//! Tests for the fused `i64` checked-arithmetic store fast path (`fast_store.rs`).

use std::ffi::c_void;

use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueId, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

use crate::StructMeta;
use crate::abi;
use crate::lower::{ProgramInput, lower_program_jit_value};

unsafe extern "C" fn display_tokens_stub(
    _arena: *const c_void,
    _true_ptr: *const c_void,
    _true_len: i64,
    _false_ptr: *const c_void,
    _false_len: i64,
    _none_ptr: *const c_void,
    _none_len: i64,
    _tuple_ptr: *const c_void,
    _tuple_len: i64,
) {
}

unsafe extern "C" fn call_boundary_stub(_arena: *const c_void) {}

unsafe extern "C" fn trap_stub(_arena: *const c_void, _ptr: *const u8, _len: i64) {}

unsafe extern "C" fn trap_store_wide_stub(
    _arena: *const c_void,
    _lo: i64,
    _hi: i64,
    _ptr: *const u8,
    _len: i64,
    _unsigned: i8,
) {
}

// These symbols are referenced only by the cold fallback in the wide-chain test.
// Abort rather than fabricate a result if the supposedly hot path calls one.
unsafe extern "C" fn unexpected_wide_call() {
    std::process::abort();
}

fn runtime_stubs() -> [(&'static str, *const u8); 23] {
    [
        (
            abi::SET_DISPLAY_TOKENS.name,
            display_tokens_stub as *const u8,
        ),
        (abi::CALL_ENTER.name, call_boundary_stub as *const u8),
        (abi::CALL_LEAVE.name, call_boundary_stub as *const u8),
        (abi::TRAP.name, trap_stub as *const u8),
        (abi::TRAP_TEXT.name, trap_stub as *const u8),
        (abi::TRAP_STORE_WIDE.name, trap_store_wide_stub as *const u8),
        (
            abi::WIDE_LIMBS_FROM_I64.name,
            unexpected_wide_call as *const u8,
        ),
        (
            abi::WIDE_LIMBS_BINOP.name,
            unexpected_wide_call as *const u8,
        ),
        (abi::WIDE_LIMBS_COPY.name, unexpected_wide_call as *const u8),
        (
            abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            unexpected_wide_call as *const u8,
        ),
        (abi::PARSE_STATUS.name, unexpected_wide_call as *const u8),
        (
            abi::WIDE_LIMBS_TO_INF.name,
            unexpected_wide_call as *const u8,
        ),
        (abi::INF_INT.name, unexpected_wide_call as *const u8),
        (abi::INF_BINARY.name, unexpected_wide_call as *const u8),
        (abi::INF_RELEASE.name, unexpected_wide_call as *const u8),
        (
            abi::WIDE_LIMBS_FROM_INF.name,
            unexpected_wide_call as *const u8,
        ),
        (abi::WIDE_HI.name, unexpected_wide_call as *const u8),
        (
            abi::WIDE_LIMBS_STORE.name,
            unexpected_wide_call as *const u8,
        ),
        (abi::TRAP_CONVERSION.name, unexpected_wide_call as *const u8),
        (
            abi::TRAP_CONVERSION_TEXT.name,
            unexpected_wide_call as *const u8,
        ),
        (
            abi::TRAP_CONVERSION_FAULT.name,
            unexpected_wide_call as *const u8,
        ),
        (
            abi::WIDE_LIMBS_FROM_I128.name,
            unexpected_wide_call as *const u8,
        ),
        (abi::WIDE_DIV.name, unexpected_wide_call as *const u8),
    ]
}

fn store_convert_stmt(
    dest: MirPlace,
    arg: MirOperand,
    int: MirType,
    slot_name: Option<radix_lexer::Symbol>,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dest),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(HirStoreSite {
                        kind: HirStoreKind::Assignment,
                        slot: slot_name,
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: int,
                    target_ty: int,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![arg],
                return_ty: int,
            },
        },
        span: Span::default(),
    }
}

fn assign_stmt(place: MirPlace, id: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn run_single_i64(
    types: &TypeTable,
    interner: &Interner,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    statements: Vec<MirStatement>,
    returned: MirOperand,
) -> (i64, Vec<String>) {
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(returned)),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: int,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let structs = StructMeta::default();
    let input = ProgramInput {
        program: &program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        structs: &structs,
        cli_help: None,
        device: None,
    };
    let (jit, captured) = crate::lower::lower_test::with_captured_ir(|| {
        lower_program_jit_value(&input, &runtime_stubs()).expect("jit lower succeeds")
    });
    let mut out = [0_i64; 2];
    let entry = jit.value_entry();
    // SAFETY: `out` points to two writable `i64` words and the runtime stubs ignore `arena`.
    let status = unsafe { entry(std::ptr::null(), out.as_mut_ptr()) };
    assert_eq!(status, 0);
    (out[1], captured)
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: Span::default(),
    }
}

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: Span::default(),
    }
}

/// Fuses `3 * n + 1` into native `smul_overflow` + `sadd_overflow` on the hot path
/// while keeping exact `i128` recovery on the cold path (`(i64::MAX + 1) - 1 == i64::MAX`).
#[test]
fn mul_add_chain_fuses_with_exact_cold_path_recovery() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let slot_n = interner.intern("n");
    let int = MirType::semantic(types.primitive(Primitive::Int));

    // Normal in-range `3 * 27 + 1 == 82`
    let (value, ir) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int)],
        vec![temp(0, int), temp(1, int), temp(2, int)],
        vec![
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(27))),
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Constant(MirConstant::Int(3)),
                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                },
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(1)),
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Temp(MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                int,
            ),
            store_convert_stmt(
                MirPlace::temp(MirTempId(2)),
                MirOperand::Temp(MirTempId(1)),
                int,
                Some(slot_n),
            ),
        ],
        MirOperand::Temp(MirTempId(2)),
    );
    assert_eq!(value, 82);
    let user_ir = &ir[0];
    assert!(
        user_ir.contains("smul_overflow"),
        "expected smul_overflow in fast path:\n{user_ir}"
    );
    assert!(
        user_ir.contains("sadd_overflow"),
        "expected sadd_overflow in fast path:\n{user_ir}"
    );
    assert!(
        user_ir.contains("cold"),
        "expected cold fallback block for exact overflow handling:\n{user_ir}"
    );

    // Cold-path recovery: `(i64::MAX + 1) - 1` overflows `i64` in step 1 but lands in `i64::MAX`.
    let (recovered, _) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int)],
        vec![temp(0, int), temp(1, int), temp(2, int)],
        vec![
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MAX))),
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(1)),
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Sub,
                    lhs: MirOperand::Temp(MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                int,
            ),
            store_convert_stmt(
                MirPlace::temp(MirTempId(2)),
                MirOperand::Temp(MirTempId(1)),
                int,
                Some(slot_n),
            ),
        ],
        MirOperand::Temp(MirTempId(2)),
    );
    assert_eq!(recovered, i64::MAX);

    // Cold-path recovery with unary negation: `-(i64::MIN) - 1 == i64::MAX`.
    let (neg_recovered, _) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int)],
        vec![temp(0, int), temp(1, int), temp(2, int)],
        vec![
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MIN))),
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                1,
                MirValueKind::Unary {
                    op: MirUnOp::Neg,
                    operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                },
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(1)),
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Sub,
                    lhs: MirOperand::Temp(MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                int,
            ),
            store_convert_stmt(
                MirPlace::temp(MirTempId(2)),
                MirOperand::Temp(MirTempId(1)),
                int,
                Some(slot_n),
            ),
        ],
        MirOperand::Temp(MirTempId(2)),
    );
    assert_eq!(neg_recovered, i64::MAX);
}

/// Positive power-of-two floor division and remainder into a trapping `i64` store
/// never overflow `i64`, so they emit zero `i128` widening and zero trap blocks.
#[test]
fn power_of_two_div_and_mod_store_elides_wide_checks() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));

    for (input, divisor, op, expected) in [
        (42, 2, MirBinOp::Div, 21),
        (-1, 2, MirBinOp::Div, -1),
        (-3, 2, MirBinOp::Div, -2),
        (i64::MIN, 2, MirBinOp::Div, i64::MIN / 2),
        (-1, 4, MirBinOp::Mod, 3),
        (7, 4, MirBinOp::Mod, 3),
    ] {
        let (value, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int)],
            vec![temp(0, int), temp(1, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(divisor)),
                    },
                    int,
                ),
                store_convert_stmt(
                    MirPlace::temp(MirTempId(1)),
                    MirOperand::Temp(MirTempId(0)),
                    int,
                    None,
                ),
            ],
            MirOperand::Temp(MirTempId(1)),
        );
        assert_eq!(value, expected);
        let user_ir = &ir[0];
        assert!(
            !user_ir.contains("i128"),
            "power-of-two div/mod store should not widen to i128:\n{user_ir}"
        );
        assert!(
            !user_ir.contains("trap "),
            "power-of-two div/mod store should not emit any trap:\n{user_ir}"
        );
    }
}

/// An intermediate read outside the store chain is NOT fused so external
/// wide observers keep seeing the exact wide temporary.
#[test]
fn escaping_intermediate_is_not_fused() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));

    let (value, ir) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int)],
        vec![temp(0, int), temp(1, int), temp(2, int)],
        vec![
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(10))),
                int,
            ),
            // `%0 = local0 + 1` is read both by the store `%1` AND by `%2 = %0 + %1`.
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                int,
            ),
            store_convert_stmt(
                MirPlace::temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(0)),
                int,
                None,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(2)),
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Temp(MirTempId(0)),
                    rhs: MirOperand::Temp(MirTempId(1)),
                },
                int,
            ),
        ],
        MirOperand::Temp(MirTempId(2)),
    );
    assert_eq!(value, 22);
    let user_ir = &ir[0];
    assert!(
        !user_ir.contains("sadd_overflow"),
        "escaping intermediate must not fuse into fast store:\n{user_ir}"
    );
}

#[test]
fn inferred_wide_chain_uses_native_checked_hot_path() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let wide =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let wider =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(256)));
    let mut store = store_convert_stmt(
        MirPlace::temp(MirTempId(2)),
        MirOperand::Temp(MirTempId(1)),
        int,
        None,
    );
    if let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind {
        if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
            conversion.source_ty = wider;
        }
    }
    let (result, ir) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int)],
        vec![temp(0, wide), temp(1, wider), temp(2, int)],
        vec![
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(27))),
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(3)),
                },
                wide,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(1)),
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Temp(MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                wider,
            ),
            store,
        ],
        MirOperand::Temp(MirTempId(2)),
    );
    assert_eq!(result, 82);
    assert!(ir[0].contains("smul_overflow"), "{}", ir[0]);
    assert!(ir[0].contains("sadd_overflow"), "{}", ir[0]);
    assert!(ir[0].contains("cold"), "{}", ir[0]);
}

#[test]
fn positive_constant_division_fuses_with_floor_semantics() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    for (op, input, expected) in [
        (MirBinOp::Div, -15, -3),
        (MirBinOp::Mod, -15, 6),
        (MirBinOp::Div, -14, -2),
        (MirBinOp::Mod, 15, 1),
        (MirBinOp::Mod, i64::MIN, 6),
    ] {
        let (result, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int)],
            vec![temp(0, int), temp(1, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(7)),
                    },
                    int,
                ),
                store_convert_stmt(
                    MirPlace::temp(MirTempId(1)),
                    MirOperand::Temp(MirTempId(0)),
                    int,
                    None,
                ),
            ],
            MirOperand::Temp(MirTempId(1)),
        );
        assert_eq!(result, expected);
        assert!(ir[0].contains("umulhi"), "{}", ir[0]);
        assert!(!ir[0].contains("srem"), "{}", ir[0]);
        assert!(!ir[0].contains("sdiv"), "{}", ir[0]);
        assert!(!ir[0].contains("trapnz"), "{}", ir[0]);
    }
}

#[test]
fn positive_constant_floor_division_matches_reference_across_boundaries() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    for divisor in [3, 6, 8, 100003, i64::MAX] {
        let dividends = [
            i64::MIN,
            -divisor - 1,
            -divisor,
            -1,
            0,
            1,
            divisor - 1,
            divisor,
            i64::MAX,
        ];
        for dividend in dividends {
            for op in [MirBinOp::Div, MirBinOp::Mod] {
                let expected = if op == MirBinOp::Div {
                    dividend.div_euclid(divisor)
                } else {
                    dividend.rem_euclid(divisor)
                };
                let (result, ir) = run_single_i64(
                    &types,
                    &interner,
                    vec![local(0, int)],
                    vec![temp(0, int), temp(1, int)],
                    vec![
                        assign_stmt(
                            MirPlace::local(MirLocalId(0)),
                            0,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(dividend))),
                            int,
                        ),
                        assign_stmt(
                            MirPlace::temp(MirTempId(0)),
                            1,
                            MirValueKind::Binary {
                                op,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(divisor)),
                            },
                            int,
                        ),
                        store_convert_stmt(
                            MirPlace::temp(MirTempId(1)),
                            MirOperand::Temp(MirTempId(0)),
                            int,
                            None,
                        ),
                    ],
                    MirOperand::Temp(MirTempId(1)),
                );
                assert_eq!(
                    result, expected,
                    "{dividend} {op:?} {divisor} emitted:\n{}",
                    ir[0]
                );
                assert!(!ir[0].contains("sdiv"), "{}", ir[0]);
                assert!(!ir[0].contains("srem"), "{}", ir[0]);
            }
        }
    }
}

#[test]
fn positive_constant_division_uses_wide_exact_path_without_fusing() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    for (op, expected) in [(MirBinOp::Div, -3), (MirBinOp::Mod, 6)] {
        let (result, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int)],
            vec![temp(0, int), temp(1, int), temp(2, int), temp(3, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-15))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(0)),
                    },
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(1)),
                    2,
                    MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Constant(MirConstant::Int(7)),
                    },
                    int,
                ),
                store_convert_stmt(
                    MirPlace::temp(MirTempId(2)),
                    MirOperand::Temp(MirTempId(1)),
                    int,
                    None,
                ),
                // Reading the quotient twice keeps the store chain unfused, so the
                // general `wide_arithmetic` route lowers the constant divisor.
                assign_stmt(
                    MirPlace::temp(MirTempId(3)),
                    3,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Temp(MirTempId(1)),
                        rhs: MirOperand::Temp(MirTempId(2)),
                    },
                    int,
                ),
            ],
            MirOperand::Temp(MirTempId(3)),
        );
        assert_eq!(result, expected + expected);
        assert!(ir[0].contains("umulhi"), "{}", ir[0]);
        assert!(!ir[0].contains("sdiv"), "{}", ir[0]);
        assert!(!ir[0].contains("srem"), "{}", ir[0]);
    }
}

#[test]
fn inferred_wide_modulo_chain_avoids_limbs_on_hot_path() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let wide =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let (result, ir) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int)],
        vec![temp(0, wide), temp(1, int), temp(2, int)],
        vec![
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-5))),
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(3)),
                },
                wide,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(1)),
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Mod,
                    lhs: MirOperand::Temp(MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Int(7)),
                },
                int,
            ),
            store_convert_stmt(
                MirPlace::temp(MirTempId(2)),
                MirOperand::Temp(MirTempId(1)),
                int,
                None,
            ),
        ],
        MirOperand::Temp(MirTempId(2)),
    );
    assert_eq!(result, 6);
    assert!(ir[0].contains("smul_overflow"), "{}", ir[0]);
    assert!(ir[0].contains("umulhi"), "{}", ir[0]);
    assert!(!ir[0].contains("srem"), "{}", ir[0]);
    assert!(!ir[0].contains("sdiv"), "{}", ir[0]);
}

#[test]
fn zero_constant_divisors_do_not_fuse() {
    let types = TypeTable::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    for divisor in [0] {
        for op in [MirBinOp::Div, MirBinOp::Mod] {
            let value = MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op,
                    lhs: MirOperand::Constant(MirConstant::Int(3)),
                    rhs: MirOperand::Constant(MirConstant::Int(divisor)),
                },
                ty: int,
                span: Span::default(),
            };
            assert!(super::classify_fast_value(MirTempId(0), &value).is_none());
        }
    }
    for divisor in [-1, -7] {
        for op in [MirBinOp::Div, MirBinOp::Mod] {
            let value = MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op,
                    lhs: MirOperand::Constant(MirConstant::Int(3)),
                    rhs: MirOperand::Constant(MirConstant::Int(divisor)),
                },
                ty: int,
                span: Span::default(),
            };
            assert!(super::classify_fast_value(MirTempId(0), &value).is_some());
        }
    }
}

#[test]
fn dynamic_divisor_fuses_and_floors() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let wide =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    for (op, input, divisor, expected) in [
        (MirBinOp::Div, 15, -7, -3),
        (MirBinOp::Mod, 15, -7, -6),
        (MirBinOp::Div, -15, -7, 2),
        (MirBinOp::Mod, -15, -7, -1),
        (MirBinOp::Div, -15, 7, -3),
        (MirBinOp::Mod, -15, 7, 6),
        (MirBinOp::Div, i64::MIN, 1, i64::MIN),
        (MirBinOp::Div, 15, -1, -15),
        (MirBinOp::Div, -15, -1, 15),
        (MirBinOp::Mod, i64::MIN, -1, 0),
        (MirBinOp::Mod, 15, -1, 0),
        (MirBinOp::Mod, i64::MIN, 7, 6),
    ] {
        let result_ty = if op == MirBinOp::Div { wide } else { int };
        let mut store = store_convert_stmt(
            MirPlace::temp(MirTempId(2)),
            MirOperand::Temp(MirTempId(1)),
            int,
            None,
        );
        if let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind {
            if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
                conversion.source_ty = result_ty;
            }
        }
        let (result, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int), local(1, int)],
            vec![temp(0, wide), temp(1, result_ty), temp(2, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    int,
                ),
                assign_stmt(
                    MirPlace::local(MirLocalId(1)),
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(divisor))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(0)),
                    },
                    wide,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(1)),
                    3,
                    MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    },
                    result_ty,
                ),
                store,
            ],
            MirOperand::Temp(MirTempId(2)),
        );
        assert_eq!(result, expected);
        assert!(ir[0].contains("srem"), "{}", ir[0]);
        assert!(ir[0].contains("select"), "{}", ir[0]);
    }
}

#[test]
fn negative_constant_division_specializes_floor_and_minus_one() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    for (op, input, divisor, expected) in [
        (MirBinOp::Div, 15, -7, -3),
        (MirBinOp::Mod, 15, -7, -6),
        (MirBinOp::Div, -15, -7, 2),
        (MirBinOp::Mod, -15, -7, -1),
        (MirBinOp::Div, i64::MIN, i64::MIN, 1),
        (MirBinOp::Mod, 1, i64::MIN, i64::MIN + 1),
        (MirBinOp::Div, 15, -8, -2),
        (MirBinOp::Mod, 15, -8, -1),
        (MirBinOp::Div, -15, -8, 1),
        (MirBinOp::Mod, -15, -8, -7),
        (MirBinOp::Div, i64::MIN, -8, 1152921504606846976),
        (MirBinOp::Mod, i64::MIN, -8, 0),
        (MirBinOp::Div, 15, -1, -15),
        (MirBinOp::Mod, i64::MIN, -1, 0),
    ] {
        let (result, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int)],
            vec![temp(0, int), temp(1, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(divisor)),
                    },
                    int,
                ),
                store_convert_stmt(
                    MirPlace::temp(MirTempId(1)),
                    MirOperand::Temp(MirTempId(0)),
                    int,
                    None,
                ),
            ],
            MirOperand::Temp(MirTempId(1)),
        );
        assert_eq!(result, expected);
        let hot = ir[0].split("block1 cold:").next().unwrap();
        if divisor == -1 || divisor.unsigned_abs().is_power_of_two() {
            assert!(!hot.contains("srem"), "{}", hot);
            assert!(!hot.contains("sdiv"), "{}", hot);
        } else {
            assert!(hot.contains("srem"), "{}", hot);
            assert!(!hot.contains("select") || op == MirBinOp::Mod, "{}", hot);
        }
    }
}

#[test]
fn negative_power_wide_chain_avoids_division_and_helpers_on_hot_path() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let wide =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    for (op, input, expected) in [(MirBinOp::Div, 14, -2), (MirBinOp::Mod, -16, -7)] {
        let mut store = store_convert_stmt(
            MirPlace::temp(MirTempId(2)),
            MirOperand::Temp(MirTempId(1)),
            int,
            None,
        );
        if let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind
            && let MirIntrinsic::Convert(conversion) = &mut call.intrinsic
        {
            conversion.source_ty = wide;
        }
        let (result, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int)],
            vec![temp(0, wide), temp(1, wide), temp(2, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                    },
                    wide,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(1)),
                    2,
                    MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Constant(MirConstant::Int(-8)),
                    },
                    wide,
                ),
                store,
            ],
            MirOperand::Temp(MirTempId(2)),
        );
        assert_eq!(result, expected);
        let hot = ir[0].split("block1 cold:").next().unwrap();
        assert!(!hot.contains("sdiv") && !hot.contains("srem"), "{hot}");
        let arithmetic = hot.split("sadd_overflow").nth(1).unwrap();
        assert!(!arithmetic.contains("call "), "{hot}");
    }
}

#[test]
fn narrow_copy_store_fuses_wide_remainder_chain() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let wide =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let (result, ir) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int), local(1, int)],
        vec![temp(0, wide), temp(1, int)],
        vec![
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-5))),
                int,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(3)),
                },
                wide,
            ),
            assign_stmt(
                MirPlace::temp(MirTempId(1)),
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Mod,
                    lhs: MirOperand::Temp(MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Int(7)),
                },
                int,
            ),
            assign_stmt(
                MirPlace::local(MirLocalId(1)),
                3,
                MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                int,
            ),
        ],
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(result, 6);
    assert!(ir[0].contains("smul_overflow"), "{}", ir[0]);
    assert!(ir[0].contains("umulhi"), "{}", ir[0]);
    assert!(!ir[0].contains("srem"), "{}", ir[0]);
    assert!(!ir[0].contains("sdiv"), "{}", ir[0]);
}

#[test]
fn copy_store_with_live_value_is_not_fused() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let (result, ir) = run_single_i64(
        &types,
        &interner,
        vec![local(0, int)],
        vec![temp(0, int)],
        vec![
            assign_stmt(
                MirPlace::temp(MirTempId(0)),
                0,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Constant(MirConstant::Int(3)),
                    rhs: MirOperand::Constant(MirConstant::Int(4)),
                },
                int,
            ),
            assign_stmt(
                MirPlace::local(MirLocalId(0)),
                1,
                MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                int,
            ),
        ],
        MirOperand::Value(MirValueId(1)),
    );
    assert_eq!(result, 7);
    assert!(!ir[0].contains("sadd_overflow"), "{}", ir[0]);
}

#[test]
fn narrow_remainder_guards_bounds_and_replays_exact_result() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let u16_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U16));
    let s17_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(17)));

    for (result_ty, low, high, input, divisor, dynamic, expected) in [
        // `ModPow2` with unsigned narrow `u16` result (in-range and out-of-range).
        (u16_ty, "0", "0xffff", 12_345, 131_072, false, 12_345),
        (u16_ty, "0", "0xffff", 70_000, 131_072, false, 70_000),
        (u16_ty, "0", "0xffff", -1, 131_072, false, 131_071),
        // `DivConst` remainder with `u16` result.
        (u16_ty, "0", "0xffff", 12_345, 100_000, false, 12_345),
        (u16_ty, "0", "0xffff", 70_000, 100_000, false, 70_000),
        // `DivNegConst` remainder with `u16` result (negative remainder below lower bound).
        (u16_ty, "0", "0xffff", 14, -7, false, 0),
        (u16_ty, "0", "0xffff", 15, -7, false, -6),
        // `DivDynamic` remainder with `u16` result.
        (u16_ty, "0", "0xffff", 14, -7, true, 0),
        (u16_ty, "0", "0xffff", 15, -7, true, -6),
        // Signed narrow `signed[17]` result (both upper and lower bound violations).
        (s17_ty, "-65536", "0xffff", 65_535, 131_072, false, 65_535),
        (s17_ty, "-65536", "0xffff", 65_536, 131_072, false, 65_536),
        (
            s17_ty, "-65536", "0xffff", -65_536, -100_000, false, -65_536,
        ),
        (
            s17_ty, "-65536", "0xffff", -65_537, -100_000, false, -65_537,
        ),
    ] {
        // Store into trapping `int` so `chain.bounds` is `None` and the only
        // source of range checks on the hot path is `narrow_remainder`.
        let mut store = store_convert_stmt(
            MirPlace::temp(MirTempId(1)),
            MirOperand::Temp(MirTempId(0)),
            int,
            None,
        );
        if let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind
            && let MirIntrinsic::Convert(conversion) = &mut call.intrinsic
        {
            conversion.source_ty = result_ty;
        }
        let mut locals = vec![local(0, int)];
        let mut statements = vec![assign_stmt(
            MirPlace::local(MirLocalId(0)),
            0,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
            int,
        )];
        let rhs = if dynamic {
            locals.push(local(1, int));
            statements.push(assign_stmt(
                MirPlace::local(MirLocalId(1)),
                1,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(divisor))),
                int,
            ));
            MirOperand::Place(MirPlace::local(MirLocalId(1)))
        } else {
            MirOperand::Constant(MirConstant::Int(divisor))
        };
        statements.push(assign_stmt(
            MirPlace::temp(MirTempId(0)),
            2,
            MirValueKind::Binary {
                op: MirBinOp::Mod,
                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                rhs,
            },
            result_ty,
        ));
        statements.push(store);

        let (result, ir) = run_single_i64(
            &types,
            &interner,
            locals,
            vec![temp(0, result_ty), temp(1, int)],
            statements,
            MirOperand::Temp(MirTempId(1)),
        );
        assert_eq!(result, expected, "ir:\n{}", ir[0]);
        let (hot, cold) = ir[0]
            .split_once("block1 cold:")
            .unwrap_or_else(|| panic!("expected cold replay block:\n{}", ir[0]));
        assert!(
            hot.lines()
                .any(|line| line.contains("icmp slt") && line.ends_with(&format!("= {low}"))),
            "expected lower-bound guard `icmp slt ... {low}` on hot path:\n{hot}"
        );
        assert!(
            hot.lines()
                .any(|line| line.contains("icmp sgt") && line.ends_with(&format!("= {high}"))),
            "expected upper-bound guard `icmp sgt ... {high}` on hot path:\n{hot}"
        );
        assert!(
            hot.contains("brif") && !cold.is_empty(),
            "expected branch to cold replay block:\n{}",
            ir[0]
        );
    }
}

#[path = "fast_store_extrema_test.rs"]
mod extrema_test;
