use super::*;

/// How a math value image computes its one result.
pub(super) enum MathCompute {
    /// A `ScalarMath` collection intrinsic.
    Scalar(MirMathFunction),
    /// A unary `Exp`/`Log` construct.
    Unary(MirUnOp),
}

/// How many times the image's MATH_F64 route ran; zero for a switched function.
static MATH_F64_CALLS: AtomicI64 = AtomicI64::new(0);

/// The runtime's `__faber_clif_v1_math_f64` arms (runtime/clif `lib.rs`): the
/// std calls its match makes, the same libm functions the direct imports name.
fn reference_math_value(op: i32, value: f64) -> f64 {
    match op {
        0 => value.exp(),
        1 => value.ln(),
        2 => value.log10(),
        3 => value.sin(),
        4 => value.cos(),
        6 => value.cbrt(),
        7 => value.asin(),
        8 => value.acos(),
        9 => value.atan(),
        10 => value.sinh(),
        11 => value.cosh(),
        12 => value.tanh(),
        13 => value.asinh(),
        14 => value.acosh(),
        15 => value.atanh(),
        16 => value.exp2(),
        17 => value.log2(),
        18 => value.exp_m1(),
        19 => value.ln_1p(),
        _ => value.tan(),
    }
}

/// The MATH_F64 symbol the images link against: the reference body plus a call
/// count that separates the direct-libm functions from the runtime-routed ones.
unsafe extern "C" fn reference_math_f64(
    _arena: *const std::ffi::c_void,
    op: i32,
    value: f64,
) -> f64 {
    MATH_F64_CALLS.fetch_add(1, Ordering::SeqCst);
    reference_math_value(op, value)
}

/// One float local holding the grid value, one computed result, returned.
pub(super) fn math_value_program(float: MirType, value: f64, compute: MathCompute) -> MirProgram {
    let load = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(0)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))),
                ty: float,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let computed = match compute {
        MathCompute::Scalar(function) => MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::ScalarMath(function)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: float,
                },
            },
            span: Span::default(),
        },
        MathCompute::Unary(op) => MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Unary {
                        op,
                        operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                    ty: float,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, float), integer_local(1, float)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![load, computed],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: float,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// Lower a math value image against the MATH_F64 reference and return its cell.
pub(super) fn run_math_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
) -> [i64; 2] {
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
        (crate::abi::MATH_F64.name, reference_math_f64 as *const u8),
    ];
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols).expect("a math value image emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

#[test]
fn scalar_rsqrt_uses_reciprocal_root_and_preserves_signed_zero() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let float = MirType::semantic(types.primitive(Primitive::Float));
    for (input, expected) in [
        (4.0, 0.5_f64),
        (0.0, f64::INFINITY),
        (-0.0, f64::NEG_INFINITY),
    ] {
        let [tag, bits] = run_math_image(
            &types,
            &interner,
            &structs,
            &math_value_program(float, input, MathCompute::Scalar(MirMathFunction::Rsqrt)),
        );
        assert_eq!(tag, crate::abi::TAG_FLOAT);
        assert_eq!(
            f64::from_bits(bits.cast_unsigned()).to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn scalar_fma_preserves_fused_cancellation_across_float_formats() {
    extern "C" fn reference_float_fma(
        _arena: *const std::ffi::c_void,
        a: f64,
        b: f64,
        c: f64,
        packed_fmt: i32,
    ) -> f64 {
        let raw = packed_fmt.cast_unsigned();
        let signed = ((raw >> 16) & 1) != 0;
        let exp = ((raw >> 8) & 0xFF) as u8;
        let mant = (raw & 0xFF) as u8;
        radix_types::FloatFormat::new(signed, exp, mant)
            .map_or_else(|| a.mul_add(b, c), |fmt| fmt.fma(a, b, c))
    }
    extern "C" fn reference_f16_to_bits(_arena: *const std::ffi::c_void, value: f64) -> i64 {
        radix_types::FloatFormat::F16
            .encode_f64(value)
            .cast_signed()
    }
    extern "C" fn reference_f16_from_bits(_arena: *const std::ffi::c_void, raw: i64) -> f64 {
        radix_types::FloatFormat::F16.decode_to_f64(raw.cast_unsigned())
    }
    extern "C" fn reference_param_round(
        _arena: *const std::ffi::c_void,
        value: f64,
        packed_fmt: i32,
    ) -> f64 {
        let raw = packed_fmt.cast_unsigned();
        let signed = ((raw >> 16) & 1) != 0;
        let exp = ((raw >> 8) & 0xFF) as u8;
        let mant = (raw & 0xFF) as u8;
        radix_types::FloatFormat::new(signed, exp, mant).map_or(value, |fmt| fmt.round_f64(value))
    }

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let cases = [
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64),
            1.0_f64 + f64::EPSILON,
            1.0_f64 - f64::EPSILON,
            -1.0_f64,
            (1.0_f64 + f64::EPSILON).mul_add(1.0_f64 - f64::EPSILON, -1.0_f64),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32),
            f64::from(1.0_f32 + f32::EPSILON),
            f64::from(1.0_f32 - f32::EPSILON),
            -1.0_f64,
            f64::from((1.0_f32 + f32::EPSILON).mul_add(1.0_f32 - f32::EPSILON, -1.0_f32)),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F16),
            1.0 + 2.0_f64.powi(-10),
            1.0 - 2.0_f64.powi(-10),
            -1.0,
            -2.0_f64.powi(-20),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::BF16),
            1.0 + 2.0_f64.powi(-7),
            1.0 - 2.0_f64.powi(-7),
            -1.0,
            -2.0_f64.powi(-14),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::BF16),
            1.0078125,
            1.5,
            -2.0_f64.powi(-30),
            1.5078125,
        ),
    ];

    for (ty_id, a, b, c, expected) in cases {
        let float = MirType::semantic(ty_id);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    integer_local(0, float),
                    integer_local(1, float),
                    integer_local(2, float),
                    integer_local(3, float),
                ],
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
                                        MirConstant::Float(a),
                                    )),
                                    ty: float,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(1)),
                                value: MirValue {
                                    id: MirValueId(1),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Float(b),
                                    )),
                                    ty: float,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(2)),
                                value: MirValue {
                                    id: MirValueId(2),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Float(c),
                                    )),
                                    ty: float,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(3))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Fma),
                                    args: vec![
                                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                    ],
                                    return_ty: float,
                                },
                            },
                            span: Span::default(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(3),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: float,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                probe_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::TRAP.name, trap_value as *const u8),
            (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
            (crate::abi::FLOAT_FMA.name, reference_float_fma as *const u8),
            (
                crate::abi::F16_TO_BITS.name,
                reference_f16_to_bits as *const u8,
            ),
            (
                crate::abi::F16_FROM_BITS.name,
                reference_f16_from_bits as *const u8,
            ),
            (
                crate::abi::PARAM_FLOAT_ROUND.name,
                reference_param_round as *const u8,
            ),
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
        let jit = lower_program_jit_value(&input, &symbols).expect("fma value image emits");
        let mut probe = EmptyEntryProbe::default();
        let mut cell = [0_i64; 2];
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert!(
            cell[0] == crate::abi::TAG_FLOAT || cell[0] == crate::abi::TAG_FLOAT32,
            "unexpected float tag {}",
            cell[0]
        );
        assert_eq!(
            f64::from_bits(cell[1].cast_unsigned()).to_bits(),
            expected.to_bits()
        );
    }
}

/// The 13 libm-backed scalar math functions and the unary exp/log construct
/// call libm directly and must stay bit-identical to the runtime's
/// `__faber_clif_v1_math_f64` arms on the value grid: signed zeros, subnormals,
/// infinities, NaN and the domain edges, including the `cbrt(-0.0)` sign.
/// asinh, acosh and atanh keep the runtime route: std computes them with Rust
/// formulas, so a libm switch would change program results. The unary construct
/// keeps its domain guards, so its grid holds positive finite inputs whose
/// results stay finite on both sides of the trap checks.
#[test]
fn scalar_math_and_exp_log_call_libm_directly_and_match_the_runtime_bit_for_bit() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let float = MirType::semantic(types.primitive(Primitive::Float));
    let grid = [
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        2.225_073_858_507_201_4e-308,
        1.0,
        -1.0,
        0.5,
        2.0,
        -2.0,
        8.0,
        -8.0,
        1e10,
        -1e10,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let switched = [
        (MirMathFunction::Exp, 0, "exp"),
        (MirMathFunction::Ln, 1, "log"),
        (MirMathFunction::Log10, 2, "log10"),
        (MirMathFunction::Sin, 3, "sin"),
        (MirMathFunction::Cos, 4, "cos"),
        (MirMathFunction::Tan, 5, "tan"),
        (MirMathFunction::Cbrt, 6, "cbrt"),
        (MirMathFunction::Asin, 7, "asin"),
        (MirMathFunction::Acos, 8, "acos"),
        (MirMathFunction::Atan, 9, "atan"),
        (MirMathFunction::Sinh, 10, "sinh"),
        (MirMathFunction::Cosh, 11, "cosh"),
        (MirMathFunction::Tanh, 12, "tanh"),
    ];
    for (function, code, name) in switched {
        let before = MATH_F64_CALLS.load(Ordering::SeqCst);
        for value in grid {
            let [tag, bits] = run_math_image(
                &types,
                &interner,
                &structs,
                &math_value_program(float, value, MathCompute::Scalar(function)),
            );
            assert_eq!(tag, crate::abi::TAG_FLOAT, "{name}({value})");
            let got = f64::from_bits(bits.cast_unsigned());
            let want = reference_math_value(code, value);
            // A NaN result's payload is the domain's, not the route's; every
            // non-NaN result must match bit for bit.
            let identical = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
            assert!(
                identical,
                "{name}({value}): bit pattern {} against {}",
                got.to_bits(),
                want.to_bits()
            );
        }
        assert_eq!(
            MATH_F64_CALLS.load(Ordering::SeqCst),
            before,
            "{name} must call libm directly, not __faber_clif_v1_math_f64"
        );
    }

    // The Rust-formula inverses keep the runtime route, one call each.
    for (function, code, name) in [
        (MirMathFunction::Asinh, 13, "asinh"),
        (MirMathFunction::Acosh, 14, "acosh"),
        (MirMathFunction::Atanh, 15, "atanh"),
    ] {
        let before = MATH_F64_CALLS.load(Ordering::SeqCst);
        let [tag, bits] = run_math_image(
            &types,
            &interner,
            &structs,
            &math_value_program(float, 1.0, MathCompute::Scalar(function)),
        );
        assert_eq!(tag, crate::abi::TAG_FLOAT, "{name}(1.0)");
        let got = f64::from_bits(bits.cast_unsigned());
        assert_eq!(
            got.to_bits(),
            reference_math_value(code, 1.0).to_bits(),
            "{name}(1.0)"
        );
        assert_eq!(
            MATH_F64_CALLS.load(Ordering::SeqCst),
            before + 1,
            "{name} keeps __faber_clif_v1_math_f64"
        );
    }

    // The unary construct: same direct imports behind the guarded route. Its
    // grid holds inputs the guards admit: exp may go negative, log stays
    // positive, and every result on either side remains finite.
    let finite_pairs = [5e-324, 1e-308, 1e-30, 0.5, 1.0, 2.5, 10.0, 709.0, -709.0];
    for (op, code, name) in [(MirUnOp::Exp, 0, "exp"), (MirUnOp::Log, 1, "log")] {
        for value in finite_pairs {
            if op == MirUnOp::Log && value <= 0.0 {
                continue;
            }
            let [tag, bits] = run_math_image(
                &types,
                &interner,
                &structs,
                &math_value_program(float, value, MathCompute::Unary(op)),
            );
            assert_eq!(tag, crate::abi::TAG_FLOAT, "{name}({value})");
            let got = f64::from_bits(bits.cast_unsigned());
            assert_eq!(
                got.to_bits(),
                reference_math_value(code, value).to_bits(),
                "{name}({value})"
            );
        }
    }
}
