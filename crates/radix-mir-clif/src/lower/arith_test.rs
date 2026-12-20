use super::{
    MirConstant, MirOperand, positive_divisor, positive_power_of_two_shift, unsigned_division_magic,
};

/// Runtime map codes preserve the checked semantics of the supported tensor unary operations.
#[test]
fn tensor_unary_map_codes_keep_checked_exp_log_and_supported_activation_tags() {
    for (op, code) in [
        (radix_mir::MirUnOp::Exp, 103),
        (radix_mir::MirUnOp::Log, 105),
        (radix_mir::MirUnOp::Sqrt, 106),
        (radix_mir::MirUnOp::Gelu, 101),
        (radix_mir::MirUnOp::Relu, 100),
        (radix_mir::MirUnOp::Tanh, 107),
    ] {
        assert_eq!(super::tensor_unary_map_code(op), Some(code));
    }
    for op in [radix_mir::MirUnOp::F16Round] {
        assert_eq!(super::tensor_unary_map_code(op), None);
    }
}

#[test]
fn positive_power_of_two_literals_select_shift_division() {
    for (divisor, shift) in [(1, 0), (2, 1), (4, 2), (1i64 << 62, 62)] {
        let operand = MirOperand::Constant(MirConstant::Int(divisor));
        assert_eq!(positive_power_of_two_shift(&operand), Some(shift));
    }
}

#[test]
fn other_divisors_keep_checked_floor_division() {
    for divisor in [i64::MIN, -2, -1, 0, 3, i64::MAX] {
        let operand = MirOperand::Constant(MirConstant::Int(divisor));
        assert_eq!(positive_power_of_two_shift(&operand), None);
    }
    let variable = MirOperand::Temp(radix_mir::MirTempId(0));
    assert_eq!(positive_power_of_two_shift(&variable), None);
}

#[test]
fn word_route_tags_remain_exact_integer_arithmetic() {
    for width in [
        radix_types::NumericWidth::I8,
        radix_types::NumericWidth::U64,
    ] {
        for op in [
            radix_mir::MirBinOp::DivWord(width),
            radix_mir::MirBinOp::ModWord(width),
        ] {
            assert!(super::wide::arithmetic(op));
            assert_eq!(
                super::wide::arithmetic(op),
                super::wide::arithmetic(op.without_word_route())
            );
        }
    }
}

/// Fake handles for the unbounded-integer runtime stubs: distinct addresses the
/// recorded calls compare as opaque pointers, never dereferenced.
static INF_DIGITS_HANDLE: u8 = 0;
static INF_INT_HANDLE: u8 = 0;
/// Inputs of every `APPROX_INF` call, in call order: `(left, right)` handles.
static APPROX_INF_INPUTS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
/// The last value handed to `INF_INT`, so the bounded peer's exact value is proven.
static INF_INT_INPUT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

unsafe extern "C" fn install_display_tokens(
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

unsafe extern "C" fn call_boundary_stub(_arena: *const std::ffi::c_void) {}

extern "C" fn inf_digits_stub(_arena: *const std::ffi::c_void, _digits: *const u8) -> *const u8 {
    std::ptr::addr_of!(INF_DIGITS_HANDLE)
}

extern "C" fn inf_int_stub(_arena: *const std::ffi::c_void, value: i64) -> *const u8 {
    INF_INT_INPUT.store(value, std::sync::atomic::Ordering::SeqCst);
    std::ptr::addr_of!(INF_INT_HANDLE)
}

extern "C" fn approx_inf_stub(
    _arena: *const std::ffi::c_void,
    left: *const u8,
    right: *const u8,
) -> i8 {
    APPROX_INF_INPUTS
        .lock()
        .expect("approx inputs lock")
        .push((left as usize, right as usize));
    1
}

/// The default-tolerance `≈` joins an `inf` operand with its bounded peer
/// through the exact unbounded test: both operand orders (an `inf` receiver and
/// an `inf` right operand) route to `APPROX_INF`, and the bounded operand
/// reaches it as an `INF_INT` handle rather than a rounded float.
#[test]
fn default_tolerance_approximate_equality_joins_inf_operands_exactly() {
    use std::sync::atomic::Ordering;

    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
        MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
        MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
    };
    use radix_types::{Primitive, TypeTable};

    use crate::StructMeta;
    use crate::lower::{ProgramInput, lower_program_jit};

    let types = TypeTable::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let big = MirOperand::Constant(MirConstant::Magnus("18446744073709551617".to_owned()));
    let near = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let default_tolerances = || {
        vec![
            MirOperand::Constant(MirConstant::Float(1e-9)),
            MirOperand::Constant(MirConstant::Float(0.0)),
            MirOperand::Constant(MirConstant::Bool(false)),
        ]
    };
    let approximate = |args: Vec<MirOperand>| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(radix_mir::MirCollectionOp::Approximate),
                args,
                return_ty: boolean,
            },
        },
        span: radix_lexer::Span::default(),
    };
    let local = |id: u32, ty| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: radix_lexer::Span::default(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![local(0, int), local(1, boolean)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(1_000_000_000_000),
                                )),
                                ty: int,
                                span: radix_lexer::Span::default(),
                            },
                        },
                        span: radix_lexer::Span::default(),
                    },
                    // An inf receiver against a bounded right operand.
                    approximate([vec![big.clone(), near.clone()], default_tolerances()].concat()),
                    // The mirrored order: a bounded receiver against an inf right operand.
                    approximate([vec![near, big], default_tolerances()].concat()),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: radix_lexer::Span::default(),
                },
                span: radix_lexer::Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: radix_lexer::Span::default(),
        }],
    };
    let interner = radix_lexer::Interner::new();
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
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            (install_display_tokens as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::CALL_ENTER.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::CALL_LEAVE.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::INF_DIGITS.name,
            (inf_digits_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::INF_INT.name,
            (inf_int_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::APPROX_INF.name,
            (approx_inf_stub as *const ()).cast::<u8>(),
        ),
    ];
    APPROX_INF_INPUTS
        .lock()
        .expect("approx inputs lock")
        .clear();
    INF_INT_INPUT.store(0, Ordering::SeqCst);
    let jit = lower_program_jit(&input, &runtime).expect("inf approximate equality lowers on JIT");
    // SAFETY: Every runtime stub ignores its arena; the fake handles are recorded as opaque
    // pointers and never dereferenced.
    let status = unsafe { (jit.incipit())(std::ptr::null()) };
    assert_eq!(status, 0, "the entry returns cleanly");
    assert_eq!(
        INF_INT_INPUT.load(Ordering::SeqCst),
        1_000_000_000_000,
        "the bounded operand joins through INF_INT with its exact value"
    );
    let inf_handle = std::ptr::addr_of!(INF_DIGITS_HANDLE) as usize;
    let int_handle = std::ptr::addr_of!(INF_INT_HANDLE) as usize;
    assert_eq!(
        *APPROX_INF_INPUTS.lock().expect("approx inputs lock"),
        vec![(inf_handle, int_handle), (int_handle, inf_handle)],
        "both operand orders take the exact APPROX_INF route with their handles in order"
    );
}

/// Mirror the emitted positive-constant reduction in plain Rust so the magic
/// multiplier and the floor correction are checked at every boundary dividend.
fn reduced_floor(dividend: i64, divisor: i64, remainder: bool) -> i64 {
    if divisor.count_ones() == 1 {
        let shift = divisor.trailing_zeros();
        return if remainder {
            dividend & (divisor - 1)
        } else {
            dividend >> shift
        };
    }
    let negative = dividend < 0;
    let magnitude = if negative {
        dividend.wrapping_neg() as u64
    } else {
        dividend as u64
    };
    let (magic, shift, add) = unsigned_division_magic(divisor);
    let high = ((u128::from(magic) * u128::from(magnitude)) >> 64) as u64;
    let quotient = if add {
        magnitude.wrapping_add(high) >> shift
    } else {
        high >> shift
    };
    let rest = magnitude - quotient * divisor as u64;
    if remainder {
        if negative && rest != 0 {
            (divisor as u64 - rest) as i64
        } else {
            rest as i64
        }
    } else if negative {
        (quotient + u64::from(rest != 0)).wrapping_neg() as i64
    } else {
        quotient as i64
    }
}

#[test]
fn positive_divisor_accepts_only_positive_integer_constants() {
    for divisor in [1, 2, 7, 100003, i64::MAX] {
        let operand = MirOperand::Constant(MirConstant::Int(divisor));
        assert_eq!(positive_divisor(&operand), Some(divisor));
    }
    for divisor in [i64::MIN, -7, 0] {
        let operand = MirOperand::Constant(MirConstant::Int(divisor));
        assert_eq!(positive_divisor(&operand), None);
    }
    let variable = MirOperand::Temp(radix_mir::MirTempId(0));
    assert_eq!(positive_divisor(&variable), None);
}

#[test]
fn positive_constant_floor_division_matches_euclidean_reference_at_boundaries() {
    for divisor in [1, 2, 3, 4, 6, 7, 8, 9, 100003, i64::MAX] {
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
            assert_eq!(
                reduced_floor(dividend, divisor, false),
                dividend.div_euclid(divisor),
                "quotient {dividend} / {divisor}"
            );
            assert_eq!(
                reduced_floor(dividend, divisor, true),
                dividend.rem_euclid(divisor),
                "remainder {dividend} % {divisor}"
            );
        }
    }
}

#[test]
fn wide_approximate_equality_uses_wide_pick_instead_of_smax_i128() {
    use radix_mir::{
        MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
        MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
        MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
        MirValueKind,
    };
    use radix_types::{NumericWidth, Primitive, TypeTable};

    use crate::StructMeta;
    use crate::lower::{ProgramInput, lower_program};

    let mut types = TypeTable::new();
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let local = |id: u32, ty| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: radix_lexer::Span::default(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![local(0, u64_ty), local(1, u64_ty), local(2, boolean)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(1_000_000_000_000),
                                )),
                                ty: u64_ty,
                                span: radix_lexer::Span::default(),
                            },
                        },
                        span: radix_lexer::Span::default(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(1_000_000_000_001),
                                )),
                                ty: u64_ty,
                                span: radix_lexer::Span::default(),
                            },
                        },
                        span: radix_lexer::Span::default(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(
                                    radix_mir::MirCollectionOp::Approximate,
                                ),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    MirOperand::Constant(MirConstant::Float(1e-9)),
                                    MirOperand::Constant(MirConstant::Float(0.0)),
                                    MirOperand::Constant(MirConstant::Bool(false)),
                                ],
                                return_ty: boolean,
                            },
                        },
                        span: radix_lexer::Span::default(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: radix_lexer::Span::default(),
                },
                span: radix_lexer::Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: radix_lexer::Span::default(),
        }],
    };
    let interner = radix_lexer::Interner::new();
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
    let (result, ir) = crate::lower::lower_test::with_captured_ir(|| lower_program(&input));
    result.expect("wide u64 approximate equality lowers");
    let joined = ir.join("\n");
    assert!(
        joined.contains("select_spectre_guard "),
        "expected wide_pick (`select_spectre_guard`) so Cranelift x86-64 does not rewrite to unsupported smax.i128:\n{joined}"
    );
    assert!(
        !joined.contains("smax"),
        "wide approximate equality must not emit smax:\n{joined}"
    );
}
