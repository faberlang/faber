//! The explicit numeric conversion matrix: which source/target pairs lower,
//! and which stay declined by name.

use super::rep_of;
use super::{
    MemberTest, Num, Seq, dynamic_collection_conversion, dynamic_collection_kind, member_tests,
    numeric_conversion, sequence_conversion,
};
use crate::lower::{ProgramInput, lower_program_jit, lower_program_jit_value};
use crate::{StructMeta, abi, emit_program};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace,
    MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{
    BitsWidth, FloatPolicy, InstansPrecision, MirCollectionOp, NumericWidth, Primitive, Type,
    TypeId, TypeTable,
};

#[test]
fn bare_int_classifier_preserves_width_and_refuses_non_integers() {
    use radix_types::IntPolicy;

    for (primitive, width) in [
        (Primitive::Int, NumericWidth::I64),
        (Primitive::Signed, NumericWidth::I64),
        (Primitive::Unsigned, NumericWidth::U64),
    ] {
        assert_eq!(
            crate::lower::bare_integer(primitive),
            Some((IntPolicy::Trapping, width))
        );
    }
    assert_eq!(crate::lower::bare_integer(Primitive::Float), None);
    let types = TypeTable::new();
    for primitive in [Primitive::Signed, Primitive::Unsigned] {
        assert_eq!(
            rep_of(&types, MirType::semantic(types.primitive(primitive))),
            Ok(crate::lower::Rep::Int)
        );
    }
    let signed = types.primitive(Primitive::Signed);
    let unsigned = types.primitive(Primitive::Unsigned);
    let plan = numeric_conversion(&types, signed, unsigned)
        .expect("bare signed to bare unsigned plans as an integer conversion");
    assert!(matches!(plan.source, Num::Int(_)));
    assert!(matches!(plan.target, Num::Int(_)));
}

#[test]
fn bare_int_member_tests_distinguish_unsigned_tag_from_signed() {
    let mut types = TypeTable::new();
    let signed = types.primitive(Primitive::Signed);
    let unsigned = types.primitive(Primitive::Unsigned);
    let int_ty = types.primitive(Primitive::Int);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    assert_eq!(
        member_tests(&types, unsigned),
        Some(vec![MemberTest::Tag(abi::TAG_U64)])
    );
    assert_eq!(
        member_tests(&types, u64_ty),
        Some(vec![MemberTest::Tag(abi::TAG_U64)])
    );
    assert_eq!(
        member_tests(&types, signed),
        Some(vec![MemberTest::Tag(abi::TAG_INT)])
    );
    assert_eq!(
        member_tests(&types, int_ty),
        Some(vec![MemberTest::Tag(abi::TAG_INT)])
    );
    assert_eq!(
        member_tests(&types, i64_ty),
        Some(vec![MemberTest::Tag(abi::TAG_INT)])
    );
    let both = types.intern(Type::Union(vec![signed, unsigned]));
    let tests = member_tests(&types, both).expect("signed/unsigned union tests by tag");
    assert_eq!(tests.len(), 2);
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_INT)));
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_U64)));
}

#[test]
fn valor_integer_member_tests_erase_width_without_retagging_other_members() {
    let mut types = TypeTable::new();
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let unsigned = types.primitive(Primitive::Unsigned);
    let text = types.primitive(Primitive::String);
    assert_eq!(
        super::value_member_tests(&types, u64_ty),
        Some((vec![MemberTest::Tag(abi::TAG_INT)], true, false))
    );
    assert_eq!(
        super::value_member_tests(&types, unsigned),
        Some((vec![MemberTest::Tag(abi::TAG_U64)], false, false))
    );
    let mixed = types.intern(Type::Union(vec![u64_ty, inf, text]));
    let (tests, integer, unbounded) = super::value_member_tests(&types, mixed).unwrap();
    assert!(integer && unbounded);
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_INT)));
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_INF)));
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_TEXT)));
    assert!(!tests.contains(&MemberTest::Tag(abi::TAG_U64)));
}

#[test]
fn bare_int_cell_tags_preserve_unsigned_display_and_signed_neighbors() {
    let mut types = TypeTable::new();
    let signed64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let unsigned64 = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    for (id, expected) in [
        (types.primitive(Primitive::Signed), abi::TAG_INT),
        (types.primitive(Primitive::Unsigned), abi::TAG_U64),
        (types.primitive(Primitive::Int), abi::TAG_INT),
        (signed64, abi::TAG_INT),
        (unsigned64, abi::TAG_U64),
    ] {
        assert_eq!(
            crate::lower::FunctionLower::cell_tag(
                &types,
                crate::lower::Rep::Int,
                MirType::semantic(id)
            )
            .unwrap(),
            expected
        );
    }
}

#[test]
fn bare_int_wide_classification_and_neighbors() {
    let mut types = TypeTable::new();
    let narrow = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let unsigned = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    for (id, cap, u64_sized) in [
        (types.primitive(Primitive::Int), true, false),
        (types.primitive(Primitive::Signed), true, false),
        (types.primitive(Primitive::Unsigned), true, true),
        (types.primitive(Primitive::Float), false, false),
        (narrow, false, false),
        (unsigned, true, true),
    ] {
        let ty = MirType::semantic(id);
        assert_eq!(crate::lower::wide::cap_int(&types, ty), cap);
        assert_eq!(crate::lower::wide::is_u64_sized(&types, ty), u64_sized);
    }
}

struct Fixture {
    types: TypeTable,
}

impl Fixture {
    fn new() -> Self {
        Self {
            types: TypeTable::new(),
        }
    }

    fn primitive(&self, primitive: Primitive) -> TypeId {
        self.types.primitive(primitive)
    }

    fn sized(&mut self, primitive: Primitive, width: NumericWidth) -> TypeId {
        self.types.intern(Type::SizedNumeric(primitive, width))
    }

    fn modular(&mut self, width: NumericWidth) -> TypeId {
        self.types.intern(Type::ModularWord(width))
    }

    fn saturating(&mut self, width: NumericWidth) -> TypeId {
        self.types.intern(Type::SaturatingWord(width))
    }

    fn sized_instans(&mut self, precision: InstansPrecision) -> TypeId {
        self.types.intern(Type::SizedInstant(precision))
    }

    fn bits(&mut self, width: BitsWidth) -> TypeId {
        self.types.intern(Type::Bits(width))
    }

    fn supported(&self, source: TypeId, target: TypeId) -> bool {
        numeric_conversion(&self.types, source, target).is_some()
    }
}

#[allow(clippy::too_many_arguments)]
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

unsafe extern "C" fn trap_stub(
    _arena: *const std::ffi::c_void,
    _message: *const std::ffi::c_void,
    _length: i64,
) {
}

extern "C" fn f16_to_bits_stub(_arena: *const std::ffi::c_void, value: f64) -> i64 {
    if value.to_bits() == 2049.0_f64.to_bits() {
        0x6800
    } else {
        0
    }
}

extern "C" fn f16_from_bits_stub(_arena: *const std::ffi::c_void, pattern: i64) -> f64 {
    if pattern == 0x6800 { 2048.0 } else { f64::NAN }
}

fn trapping_float_conversion_program(input: f64) -> (MirProgram, TypeTable, Interner) {
    let mut types = TypeTable::new();
    let float = MirType::semantic(types.primitive(Primitive::Float));
    let policy_id = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let policy_float = MirType::semantic(policy_id);
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let conversion = |source_ty, target_ty, recovery, args| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(if target_ty == policy_float {
                MirLocalId(0)
            } else {
                MirLocalId(1)
            })),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: Vec::new(),
                    recovery: Some(recovery),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args,
                return_ty: target_ty,
            },
        },
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: policy_float,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: integer,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    conversion(
                        float,
                        policy_float,
                        MirOperand::Constant(MirConstant::Float(7.0)),
                        vec![MirOperand::Constant(MirConstant::Float(input))],
                    ),
                    conversion(
                        policy_float,
                        integer,
                        MirOperand::Constant(MirConstant::Int(99)),
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: integer,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    (program, types, Interner::new())
}

#[test]
fn scalar_classification_resolves_aliases_and_optional_payloads() {
    let mut types = TypeTable::new();
    let policy = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F32,
    ));
    let alias = types.intern(Type::Alias(radix_hir::DefId(9001), policy));
    let outer_alias = types.intern(Type::Alias(radix_hir::DefId(9002), alias));
    assert_eq!(
        super::num_of(&types, outer_alias),
        Some(Num::PolicyFloat(FloatPolicy::Saturating, NumericWidth::F32))
    );

    let json = types.primitive(Primitive::Json);
    let json_alias = types.intern(Type::Alias(radix_hir::DefId(9003), json));
    let optional_json = types.intern(Type::Option(json_alias));
    let optional_alias = types.intern(Type::Alias(radix_hir::DefId(9004), optional_json));
    assert_eq!(super::num_of(&types, optional_alias), Some(Num::Dyn));
    let float = types.primitive(Primitive::Float);
    let optional_float = types.intern(Type::Option(float));
    assert_eq!(super::num_of(&types, optional_float), None);
}

#[test]
fn policy_float_classification_preserves_conversion_policy() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let trapping = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let saturating = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F32,
    ));

    assert_eq!(
        super::num_of(&types, trapping),
        Some(Num::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32))
    );
    assert_eq!(
        super::num_of(&types, saturating),
        Some(Num::PolicyFloat(FloatPolicy::Saturating, NumericWidth::F32))
    );
    assert_eq!(
        numeric_conversion(&types, float, trapping).map(super::Plan::target),
        Some(Num::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32))
    );
    assert!(numeric_conversion(&types, trapping, float).is_some());
}

#[test]
fn ranged_float_classification_and_half_open_clamp_upper_bound() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let trapping = types.ranged_float(FloatPolicy::Trapping, NumericWidth::F32, 0.0, 1.0, true);
    let saturating = types.ranged_float(
        FloatPolicy::Saturating,
        NumericWidth::F64,
        0.0,
        f64::INFINITY,
        false,
    );

    assert_eq!(
        super::num_of(&types, trapping),
        Some(Num::RangedFloat(
            FloatPolicy::Trapping,
            NumericWidth::F32,
            0.0_f64.to_bits(),
            1.0_f64.to_bits(),
            true,
        ))
    );
    assert_eq!(
        numeric_conversion(&types, float, saturating).map(super::Plan::target),
        Some(Num::RangedFloat(
            FloatPolicy::Saturating,
            NumericWidth::F64,
            0.0_f64.to_bits(),
            f64::INFINITY.to_bits(),
            false,
        ))
    );
    assert!(numeric_conversion(&types, trapping, float).is_some());

    assert_eq!(
        crate::lower::store::ranged_float_clamp_upper(NumericWidth::F32, 1.0_f64.to_bits(), false,),
        f64::from(1.0_f32.next_down())
    );
    assert_eq!(
        crate::lower::store::ranged_float_clamp_upper(
            NumericWidth::F32,
            f64::INFINITY.to_bits(),
            false,
        ),
        f64::from(f32::MAX)
    );
    assert_eq!(
        crate::lower::store::ranged_float_clamp_upper(
            NumericWidth::F64,
            f64::INFINITY.to_bits(),
            false,
        ),
        f64::MAX
    );
    assert_eq!(
        crate::lower::store::ranged_float_clamp_upper(
            NumericWidth::F64,
            f64::INFINITY.to_bits(),
            true,
        ),
        f64::INFINITY
    );
    let e4m3 = NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).expect("e4m3"));
    assert_eq!(
        crate::lower::store::ranged_float_clamp_upper(e4m3, 1.01_f64.to_bits(), false),
        1.0
    );
    assert_eq!(
        crate::lower::store::ranged_float_clamp_upper(e4m3, 1.0_f64.to_bits(), false),
        0.9375
    );
}

#[test]
fn saturating_policy_f16_arithmetic_rounds_before_its_store() {
    let mut types = TypeTable::new();
    let policy = MirType::semantic(types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F16,
    )));
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: policy,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: boolean,
                span: Span::default(),
            }],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Binary {
                                        op: MirBinOp::Add,
                                        lhs: MirOperand::Constant(MirConstant::Float(2048.0)),
                                        rhs: MirOperand::Constant(MirConstant::Float(1.0)),
                                    },
                                    ty: policy,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(MirTempId(0)),
                                value: MirValue {
                                    id: MirValueId(1),
                                    kind: MirValueKind::Binary {
                                        op: MirBinOp::Eq,
                                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                        rhs: MirOperand::Constant(MirConstant::Float(2048.0)),
                                    },
                                    ty: boolean,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Temp(MirTempId(0)),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(2),
                        },
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(1),
                        ))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            return_ty: integer,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let structs = StructMeta::default();
    let interner = Interner::new();
    let program_input = ProgramInput {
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
            abi::SET_DISPLAY_TOKENS.name,
            (install_display_tokens as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_ENTER.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_LEAVE.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (abi::TRAP.name, (trap_stub as *const ()).cast::<u8>()),
        (
            abi::F16_TO_BITS.name,
            (f16_to_bits_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::F16_FROM_BITS.name,
            (f16_from_bits_stub as *const ()).cast::<u8>(),
        ),
    ];
    let jit = lower_program_jit(&program_input, &runtime).expect("the policy-float program lowers");
    // SAFETY: This fixture does not access the arena; all imported runtime stubs ignore it.
    let status = unsafe { (jit.incipit())(std::ptr::null()) };
    assert_eq!(
        status, 1,
        "2048 + 1 must round to binary16 2048 before its store"
    );
}

#[test]
fn trapping_policy_float_conversion_uses_recovery_after_non_finite_rounding() {
    for input_value in [f64::INFINITY, f64::MAX, f64::NAN] {
        let (program, types, interner) = trapping_float_conversion_program(input_value);
        let structs = StructMeta::default();
        let tokens = ["true", "false", "none", "tuple"].map(str::to_owned);
        let program_input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens,
            cli_help: None,
            device: None,
        };
        let runtime = [
            (
                abi::SET_DISPLAY_TOKENS.name,
                (install_display_tokens as *const ()).cast::<u8>(),
            ),
            (
                abi::CALL_ENTER.name,
                (call_boundary_stub as *const ()).cast::<u8>(),
            ),
            (
                abi::CALL_LEAVE.name,
                (call_boundary_stub as *const ()).cast::<u8>(),
            ),
            (abi::TRAP.name, (trap_stub as *const ()).cast::<u8>()),
        ];
        let jit =
            lower_program_jit(&program_input, &runtime).expect("the conversion program lowers");
        // SAFETY: The fixture uses no arena-backed operation; the runtime token stub ignores its
        // arena and all token pointers, so a null arena is sufficient for this entry.
        let status = unsafe { (jit.incipit())(std::ptr::null()) };
        assert_eq!(
            status, 7,
            "input {input_value:?} must select conversion recovery"
        );
    }
}

#[test]
fn finite_cursor_materialization_copies_into_a_list() {
    let mut f = Fixture::new();
    let element = f.primitive(Primitive::Int);
    let cursor = f.types.intern(Type::Cursor(element));
    let list = f.types.array(element);
    assert_eq!(
        sequence_conversion(&f.types, cursor, list),
        Some(Seq::Copy { capacity: None })
    );
}

#[test]
fn integer_lists_widen_by_copy_only_when_every_value_fits() {
    let mut f = Fixture::new();
    let int = f.primitive(Primitive::Int);
    let u8_ = f.sized(Primitive::Int, NumericWidth::U8);
    let i8_ = f.sized(Primitive::Int, NumericWidth::I8);
    let u32_ = f.sized(Primitive::Int, NumericWidth::U32);
    let i32_ = f.sized(Primitive::Int, NumericWidth::I32);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let wrapping_unsigned_byte = f.modular(NumericWidth::U8);
    let list = |f: &mut Fixture, element| f.types.array(element);
    let plan = |f: &Fixture, from, to| sequence_conversion(&f.types, from, to);
    let (list_unsigned_byte, list_signed_byte, list_unsigned_word, list_signed_word) = (
        list(&mut f, u8_),
        list(&mut f, i8_),
        list(&mut f, u32_),
        list(&mut f, i32_),
    );
    let (list_int, list_unsigned_64, list_wrapping_byte) = (
        list(&mut f, int),
        list(&mut f, u64_),
        list(&mut f, wrapping_unsigned_byte),
    );
    let copy = Some(Seq::Copy { capacity: None });
    // Every `u8`, `i8`, `u32` and `i32` is an `int`, and a `u8` is an `i32`.
    assert_eq!(plan(&f, list_unsigned_byte, list_int), copy);
    assert_eq!(plan(&f, list_signed_byte, list_int), copy);
    assert_eq!(plan(&f, list_unsigned_word, list_int), copy);
    assert_eq!(plan(&f, list_signed_word, list_int), copy);
    assert_eq!(plan(&f, list_unsigned_byte, list_signed_word), copy);
    // Narrowing and sign changes use checked element conversions; policy words remain declined.
    assert_eq!(
        plan(&f, list_int, list_unsigned_byte),
        Some(Seq::Elements {
            width: 8,
            signed: false,
            float: false,
            capacity: None
        })
    );
    assert_eq!(
        plan(&f, list_signed_byte, list_unsigned_word),
        Some(Seq::Elements {
            width: 32,
            signed: false,
            float: false,
            capacity: None
        })
    );
    assert_eq!(plan(&f, list_unsigned_byte, list_wrapping_byte), None);
    assert_eq!(
        plan(&f, list_unsigned_word, list_unsigned_64),
        Some(Seq::Elements {
            width: 64,
            signed: false,
            float: false,
            capacity: None
        })
    );
    assert_eq!(
        plan(&f, list_unsigned_64, list_int),
        Some(Seq::Elements {
            width: 64,
            signed: true,
            float: false,
            capacity: None
        })
    );
}

#[test]
fn integer_narrowing_widening_and_policy_words_lower() {
    let mut f = Fixture::new();
    let int = f.primitive(Primitive::Int);
    let u8_ = f.sized(Primitive::Int, NumericWidth::U8);
    let i8_ = f.sized(Primitive::Int, NumericWidth::I8);
    let wrapping_signed_byte = f.modular(NumericWidth::I8);
    let wrapping_unsigned_64 = f.modular(NumericWidth::U64);
    let saturating_u8 = f.saturating(NumericWidth::U8);
    assert!(f.supported(int, u8_));
    assert!(f.supported(u8_, int));
    assert!(f.supported(i8_, u8_));
    assert!(f.supported(int, wrapping_signed_byte));
    assert!(f.supported(int, saturating_u8));
    // A wrapping u64 is the unsigned 64-bit pattern in the i64 carrier: it converts through
    // unsigned float conversion as well as to exact integer forms; it must never sign-extend.
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    let float = f.primitive(Primitive::Float);
    let wrapping_unsigned_byte = f.modular(NumericWidth::U8);
    assert!(f.supported(int, wrapping_unsigned_64));
    assert!(f.supported(wrapping_unsigned_64, int));
    assert!(f.supported(wrapping_unsigned_64, wrapping_unsigned_byte));
    assert!(f.supported(wrapping_unsigned_64, wrapping_unsigned_64));
    assert!(f.supported(wrapping_unsigned_64, inf));
    assert!(f.supported(wrapping_unsigned_64, float));
    assert!(!f.supported(wrapping_unsigned_64, saturating_u8));
}

#[test]
fn float_text_and_bool_pairs() {
    let mut f = Fixture::new();
    let int = f.primitive(Primitive::Int);
    let float = f.primitive(Primitive::Float);
    let text = f.primitive(Primitive::String);
    let boolean = f.primitive(Primitive::Bool);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let wrapping_unsigned_byte = f.modular(NumericWidth::U8);
    assert!(f.supported(float, int));
    assert!(f.supported(text, int));
    assert!(f.supported(text, float));
    assert!(f.supported(text, boolean));
    assert!(f.supported(int, boolean));
    assert!(f.supported(boolean, float));
    // The u64 range exceeds the signed carrier for float conversion, while text parsing uses
    // a dedicated exact unsigned parser.
    assert!(!f.supported(float, u64_));
    assert!(f.supported(text, u64_));
    // Explicit float conversion to policy words is implemented by rounding the source before
    // applying the target's wrap or clamp policy.
    assert!(f.supported(float, wrapping_unsigned_byte));
    assert!(!f.supported(int, text));
}

#[test]
fn raw_bits_pair_only_with_same_width_scalars() {
    let mut f = Fixture::new();
    let i32_ = f.sized(Primitive::Int, NumericWidth::I32);
    let u32_ = f.sized(Primitive::Int, NumericWidth::U32);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let f32_ = f.sized(Primitive::Float, NumericWidth::F32);
    let f16_ = f.sized(Primitive::Float, NumericWidth::F16);
    let bf16_ = f.sized(Primitive::Float, NumericWidth::BF16);
    let b32 = f.bits(BitsWidth::B32);
    let b16 = f.bits(BitsWidth::B16);
    let b64 = f.bits(BitsWidth::B64);
    let b8 = f.bits(BitsWidth::B8);
    let wrap_u8 = f.modular(NumericWidth::U8);
    let wrap_u32 = f.modular(NumericWidth::U32);
    let wrap_u64 = f.modular(NumericWidth::U64);
    let sat_i32 = f.saturating(NumericWidth::I32);
    assert!(f.supported(i32_, b32));
    assert!(f.supported(b32, u32_));
    assert!(f.supported(f32_, b32));
    assert!(f.supported(b32, f32_));
    assert!(!f.supported(i32_, b16));
    assert!(f.supported(f16_, b16));
    assert!(f.supported(b16, f16_));
    assert!(f.supported(bf16_, b16));
    assert!(f.supported(b16, bf16_));
    assert!(!f.supported(bf16_, b32));
    assert!(!f.supported(b32, bf16_));
    assert!(f.supported(u64_, b64));
    assert!(f.supported(b64, u64_));
    // A wrapping word of the pattern's width holds only in-range values, so the store
    // mask is its exact same-width pattern; narrower patterns keep the trapping refusal
    // and the language refuses a pattern into a policy word at analysis.
    assert!(f.supported(wrap_u8, b8));
    assert!(f.supported(wrap_u32, b32));
    assert!(f.supported(wrap_u64, b64));
    assert!(f.supported(sat_i32, b32));
    assert!(!f.supported(wrap_u64, b32));
    assert!(!f.supported(b8, wrap_u8));
    assert!(matches!(
        numeric_conversion(&f.types, i32_, b32).map(super::Plan::target),
        Some(Num::Bits(BitsWidth::B32))
    ));
    assert!(matches!(
        numeric_conversion(&f.types, wrap_u8, b8).map(super::Plan::target),
        Some(Num::Bits(BitsWidth::B8))
    ));
}

#[test]
fn union_targets_test_each_member_and_reject_unlowered_members() {
    let mut f = Fixture::new();
    let int = f.primitive(Primitive::Int);
    let text = f.primitive(Primitive::String);
    let none = f.primitive(Primitive::None);
    let regex = f.primitive(Primitive::Regex);
    let mixed = f.types.intern(Type::Union(vec![int, text]));
    let with_none = f.types.intern(Type::Union(vec![int, none]));
    let json = f.primitive(Primitive::Json);
    let with_json = f.types.intern(Type::Union(vec![int, json]));
    // Union members are stored in id order, so the tests come in either order.
    let tests = member_tests(&f.types, mixed).expect("a union of scalars tests by tag");
    assert_eq!(tests.len(), 2);
    assert!(tests.contains(&MemberTest::Tag(crate::abi::TAG_INT)));
    assert!(tests.contains(&MemberTest::Tag(crate::abi::TAG_TEXT)));
    assert_eq!(member_tests(&f.types, none), Some(vec![MemberTest::Nil]));
    assert_eq!(member_tests(&f.types, regex), None);
    // An unbounded integer is an integer in `i64` (plain tag) or beyond it.
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    assert_eq!(
        member_tests(&f.types, inf),
        Some(vec![
            MemberTest::Tag(crate::abi::TAG_INT),
            MemberTest::Tag(crate::abi::TAG_INF)
        ])
    );
    let d64 = f.sized(Primitive::Int, NumericWidth::D64);
    assert_eq!(member_tests(&f.types, d64), None);
    // Both instant spellings box with the instant tag; precision is erased, as the
    // interpreter accepts any instant value for either target.
    let instant = f.primitive(Primitive::Instant);
    let millis = f.sized_instans(InstansPrecision::Millis);
    assert_eq!(
        member_tests(&f.types, instant),
        Some(vec![MemberTest::Tag(abi::TAG_INS)])
    );
    assert_eq!(
        member_tests(&f.types, millis),
        Some(vec![MemberTest::Tag(abi::TAG_INS)])
    );
    let with_instant = f.types.intern(Type::Union(vec![instant, text]));
    let tests = member_tests(&f.types, with_instant).expect("an instant union member tests by tag");
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_INS)));
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_TEXT)));

    let record = f.types.intern(Type::Record(Default::default()));
    assert_eq!(
        member_tests(&f.types, record),
        Some(vec![MemberTest::Record])
    );
    let with_record = f.types.intern(Type::Union(vec![int, record]));
    assert!(rep_of(&f.types, MirType::semantic(with_record)).is_ok());
    let tests = member_tests(&f.types, with_record).expect("record unions test their member");
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_INT)));
    assert!(tests.contains(&MemberTest::Record));
    // A nominal struct member shares the structural payload tag with an anonymous record,
    // so a mixed union must keep two distinct tests: the tag alone cannot tell them apart.
    let def = radix_hir::DefId(7);
    let named = f.types.intern(Type::Struct(def));
    let mixed_kinds = f.types.intern(Type::Union(vec![record, named]));
    let tests =
        member_tests(&f.types, mixed_kinds).expect("a record/struct union tests both members");
    assert!(tests.contains(&MemberTest::Record));
    assert!(tests.contains(&MemberTest::Struct(def)));

    // A declared fault family is one member test keyed by its definition, never a bare
    // `TAG_STRUCT` hit: beside an ordinary error type the two tests stay distinct.
    let family = radix_hir::DefId(9);
    let fault = f.types.intern(Type::Enum(family));
    assert_eq!(
        member_tests(&f.types, fault),
        Some(vec![MemberTest::Enum(family)])
    );
    let text = f.types.primitive(Primitive::String);
    let caught = f.types.intern(Type::Union(vec![text, fault]));
    let tests = member_tests(&f.types, caught).expect("a mixed catch tests both members");
    assert_eq!(
        tests,
        vec![MemberTest::Tag(abi::TAG_TEXT), MemberTest::Enum(family)]
    );

    let shape = f.types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = f
        .types
        .intern(Type::Tensor(f.primitive(Primitive::Float), shape));
    assert_eq!(
        member_tests(&f.types, tensor),
        Some(vec![MemberTest::Tag(abi::TAG_TENSOR)])
    );
    let with_tensor = f.types.intern(Type::Union(vec![int, tensor]));
    assert!(rep_of(&f.types, MirType::semantic(with_tensor)).is_ok());
    let tests = member_tests(&f.types, with_tensor).expect("tensor unions use their payload tag");
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_INT)));
    assert!(tests.contains(&MemberTest::Tag(abi::TAG_TENSOR)));

    // A boxed union lowers. `T ∪ nihil` lowers as its optional — the none member is the
    // box's null — while a wider none mix and a member outside the subset are refused.
    assert!(rep_of(&f.types, MirType::semantic(mixed)).is_ok());
    assert!(rep_of(&f.types, MirType::semantic(with_none)).is_ok());
    let wide_none = f.types.intern(Type::Union(vec![int, text, none]));
    assert!(rep_of(&f.types, MirType::semantic(wide_none)).is_err());
    assert!(rep_of(&f.types, MirType::semantic(with_json)).is_err());
}

#[test]
fn bounded_text_bytes_and_regrouped_lists_plan_by_type() {
    let mut f = Fixture::new();
    let capacity = f.types.intern_index(radix_types::IndexExpr::Literal(8));
    let text = f.primitive(Primitive::String);
    let ascii = f.primitive(Primitive::Ascii);
    let int = f.primitive(Primitive::Int);
    let bounded_text = f.types.bounded_textus(capacity);
    let bounded_ascii = f.types.bounded_ascii(capacity);
    let plan = |f: &Fixture, from, to| sequence_conversion(&f.types, from, to);
    assert_eq!(
        plan(&f, text, bounded_text),
        Some(Seq::BoundText { capacity: 8 })
    );
    assert_eq!(plan(&f, bounded_text, text), Some(Seq::Release));
    assert_eq!(plan(&f, bounded_ascii, text), Some(Seq::Release));
    assert_eq!(
        plan(&f, int, bounded_ascii),
        Some(Seq::Pack { capacity: 8 })
    );
    // Text and bounded Unicode text narrow to ascii through the runtime's byte check;
    // a multi-char bounded ascii target is rejected upstream, so this plan does not take it.
    assert_eq!(plan(&f, text, ascii), Some(Seq::NarrowAscii));
    assert_eq!(plan(&f, bounded_text, ascii), Some(Seq::NarrowAscii));
    let one = f.types.intern_index(radix_types::IndexExpr::Literal(1));
    let text_one = f.types.bounded_textus(one);
    let ascii_one = f.types.bounded_ascii(one);
    assert_eq!(plan(&f, text_one, ascii), Some(Seq::NarrowAscii));
    assert_eq!(plan(&f, text, bounded_ascii), None);
    let b8 = f.bits(BitsWidth::B8);
    let u16_ = f.sized(Primitive::Int, NumericWidth::U16);
    let bytes = f.types.array(b8);
    assert_eq!(plan(&f, text_one, bytes), Some(Seq::Encode(8)));
    assert_eq!(plan(&f, ascii_one, bytes), Some(Seq::Encode(8)));
    let words = f.types.array(u16_);
    assert_eq!(
        plan(&f, bytes, words),
        Some(Seq::Rewidth {
            from: 8,
            to: 16,
            kind: 1
        })
    );
    assert_eq!(
        plan(&f, words, bytes),
        Some(Seq::Rewidth {
            from: 16,
            to: 8,
            kind: 0
        })
    );
}

#[test]
fn same_width_bits_signed_and_float_lists_reinterpret_their_patterns() {
    let mut f = Fixture::new();
    let b8 = f.bits(BitsWidth::B8);
    let b16 = f.bits(BitsWidth::B16);
    let b32 = f.bits(BitsWidth::B32);
    let b64 = f.bits(BitsWidth::B64);
    let u8_ = f.sized(Primitive::Int, NumericWidth::U8);
    let i8_ = f.sized(Primitive::Int, NumericWidth::I8);
    let i16_ = f.sized(Primitive::Int, NumericWidth::I16);
    let f32_ = f.sized(Primitive::Float, NumericWidth::F32);
    let f64_ = f.sized(Primitive::Float, NumericWidth::F64);
    let plan = |f: &Fixture, from, to| sequence_conversion(&f.types, from, to);
    let (bytes, words, doubles) = (f.types.array(b8), f.types.array(b32), f.types.array(b64));
    let (signed_bytes, floats, doubles_f) =
        (f.types.array(i8_), f.types.array(f32_), f.types.array(f64_));
    // A same-width signed or IEEE target keeps the byte pattern; only the cell reading changes.
    assert_eq!(
        plan(&f, bytes, signed_bytes),
        Some(Seq::Rewidth {
            from: 8,
            to: 8,
            kind: 2
        })
    );
    assert_eq!(
        plan(&f, signed_bytes, bytes),
        Some(Seq::Rewidth {
            from: 8,
            to: 8,
            kind: 0
        })
    );
    assert_eq!(
        plan(&f, words, floats),
        Some(Seq::Rewidth {
            from: 32,
            to: 32,
            kind: 3
        })
    );
    assert_eq!(
        plan(&f, doubles_f, doubles),
        Some(Seq::Rewidth {
            from: 64,
            to: 64,
            kind: 0
        })
    );
    // The bits/unsigned byte pair stays a retag, so a bounded target keeps its length check.
    let unsigned_bytes = f.types.array(u8_);
    assert_eq!(
        plan(&f, bytes, unsigned_bytes),
        Some(Seq::Retag {
            tag: abi::TAG_INT,
            capacity: None
        })
    );
    // Numeric changes convert values rather than regrouping raw bits.
    let signed_halves = f.types.array(i16_);
    assert_eq!(
        plan(&f, signed_halves, signed_bytes),
        Some(Seq::Elements {
            width: 8,
            signed: true,
            float: false,
            capacity: None
        })
    );
    let unsigned_bytes_element = f.types.array(u8_);
    assert_eq!(
        plan(&f, unsigned_bytes_element, signed_bytes),
        Some(Seq::Elements {
            width: 8,
            signed: true,
            float: false,
            capacity: None
        })
    );
    // Equal-width reinterpretation checks the target capacity.
    let capacity = f.types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_signed = f.types.bounded_array(i8_, capacity);
    let bounded_float = f.types.bounded_array(f32_, capacity);
    assert_eq!(
        plan(&f, words, bounded_float),
        Some(Seq::BoundedReinterpret {
            width: 32,
            kind: 3,
            capacity: 4
        })
    );
    let bounded_bits = f.types.bounded_array(b64, capacity);
    assert_eq!(
        plan(&f, doubles_f, bounded_bits),
        Some(Seq::BoundedReinterpret {
            width: 64,
            kind: 0,
            capacity: 4
        })
    );
    let bounded_halves = f.types.bounded_array(b16, capacity);
    let bounded_signed_halves = f.types.bounded_array(i16_, capacity);
    assert_eq!(
        plan(&f, bounded_halves, bounded_signed_halves),
        Some(Seq::BoundedReinterpret {
            width: 16,
            kind: 2,
            capacity: 4
        })
    );
    let bounded_bytes = f.types.bounded_array(b8, capacity);
    assert_eq!(
        plan(&f, bounded_bytes, bounded_signed),
        Some(Seq::BoundedReinterpret {
            width: 8,
            kind: 2,
            capacity: 4
        })
    );
    let small_capacity = f.types.intern_index(radix_types::IndexExpr::Literal(2));
    let smaller_signed = f.types.bounded_array(i8_, small_capacity);
    assert_eq!(
        plan(&f, bounded_bytes, smaller_signed),
        Some(Seq::BoundedReinterpret {
            width: 8,
            kind: 2,
            capacity: 2
        })
    );
    assert_eq!(
        plan(&f, bytes, bounded_signed),
        Some(Seq::BoundedReinterpret {
            width: 8,
            kind: 2,
            capacity: 4
        })
    );
}

#[test]
fn bounded_rewidth_targets_are_declined_before_capacity_can_be_exceeded() {
    let mut f = Fixture::new();
    let b8 = f.bits(BitsWidth::B8);
    let b64 = f.bits(BitsWidth::B64);
    let f64_ = f.sized(Primitive::Float, NumericWidth::F64);
    let u16_ = f.sized(Primitive::Int, NumericWidth::U16);
    let cap = f.types.intern_index(radix_types::IndexExpr::Literal(4));
    let bytes = f.types.array(b8);
    let floats = f.types.array(f64_);
    let words = f.types.array(u16_);
    let bounded_bytes = f.types.bounded_array(b8, cap);
    let bounded_wide = f.types.bounded_array(b64, cap);
    let plan = |from, to| sequence_conversion(&f.types, from, to);
    // One f64 would yield eight bytes, exceeding the four-element target.
    assert_eq!(plan(floats, bounded_bytes), None);
    assert_eq!(plan(words, bounded_bytes), None);
    assert_eq!(plan(bytes, bounded_wide), None);
    assert_eq!(
        plan(floats, bytes),
        Some(Seq::EncodeBytes {
            bytes: 8,
            signed: false,
            float: true
        })
    );
}

#[test]
fn byte_lists_read_as_endian_scalars_and_not_as_u64() {
    let mut f = Fixture::new();
    let b8 = f.bits(BitsWidth::B8);
    let bytes = f.types.array(b8);
    let u32_ = f.sized(Primitive::Int, NumericWidth::U32);
    let i16_ = f.sized(Primitive::Int, NumericWidth::I16);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let f32_ = f.sized(Primitive::Float, NumericWidth::F32);
    let plan = |f: &Fixture, to| sequence_conversion(&f.types, bytes, to);
    assert_eq!(
        plan(&f, u32_),
        Some(Seq::ReadScalar {
            bytes: 4,
            signed: false,
            float: false
        })
    );
    assert_eq!(
        plan(&f, i16_),
        Some(Seq::ReadScalar {
            bytes: 2,
            signed: true,
            float: false
        })
    );
    assert_eq!(
        plan(&f, f32_),
        Some(Seq::ReadScalar {
            bytes: 4,
            signed: false,
            float: true
        })
    );
    // A 64-bit unsigned value leaves the i64 carrier.
    assert_eq!(plan(&f, u64_), None);
}

#[test]
fn u8_lists_read_as_endian_scalars_and_u64_uses_wide_read() {
    let mut f = Fixture::new();
    let u8_ = f.sized(Primitive::Int, NumericWidth::U8);
    let bytes = f.types.array(u8_);
    let u16_ = f.sized(Primitive::Int, NumericWidth::U16);
    let u32_ = f.sized(Primitive::Int, NumericWidth::U32);
    let i16_ = f.sized(Primitive::Int, NumericWidth::I16);
    let i64_ = f.sized(Primitive::Int, NumericWidth::I64);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let f32_ = f.sized(Primitive::Float, NumericWidth::F32);
    let plan = |f: &Fixture, to| sequence_conversion(&f.types, bytes, to);
    assert_eq!(
        plan(&f, u16_),
        Some(Seq::ReadScalar {
            bytes: 2,
            signed: false,
            float: false
        })
    );
    assert_eq!(
        plan(&f, u32_),
        Some(Seq::ReadScalar {
            bytes: 4,
            signed: false,
            float: false
        })
    );
    assert_eq!(
        plan(&f, i16_),
        Some(Seq::ReadScalar {
            bytes: 2,
            signed: true,
            float: false
        })
    );
    assert_eq!(
        plan(&f, i64_),
        Some(Seq::ReadScalar {
            bytes: 8,
            signed: true,
            float: false
        })
    );
    assert_eq!(
        plan(&f, f32_),
        Some(Seq::ReadScalar {
            bytes: 4,
            signed: false,
            float: true
        })
    );
    assert_eq!(plan(&f, u64_), None);
    assert!(super::bytes_u64_read(&f.types, bytes, u64_));
}

#[test]
fn integer_intervals_are_values_and_others_are_not() {
    let mut f = Fixture::new();
    let int = f.primitive(Primitive::Int);
    let float = f.primitive(Primitive::Float);
    let ints = f.types.intervallum(int);
    let floats = f.types.intervallum(float);
    assert!(rep_of(&f.types, MirType::semantic(ints)).is_ok());
    assert!(rep_of(&f.types, MirType::semantic(floats)).is_err());
}

#[test]
fn scalars_write_into_a_byte_buffer_of_their_width() {
    let mut f = Fixture::new();
    f.bits(BitsWidth::B8);
    let u16_ = f.sized(Primitive::Int, NumericWidth::U16);
    let f32_ = f.sized(Primitive::Float, NumericWidth::F32);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let two = f.types.intern_index(radix_types::IndexExpr::Literal(2));
    let four = f.types.intern_index(radix_types::IndexExpr::Literal(4));
    let eight = f.types.intern_index(radix_types::IndexExpr::Literal(8));
    let bytes2 = f.types.bounded_octeti(two);
    let bytes4 = f.types.bounded_octeti(four);
    let bytes8 = f.types.bounded_octeti(eight);
    let plan = |f: &Fixture, from, to| sequence_conversion(&f.types, from, to);
    assert_eq!(
        plan(&f, u16_, bytes2),
        Some(Seq::WriteScalar {
            bytes: 2,
            float: false
        })
    );
    assert_eq!(
        plan(&f, f32_, bytes4),
        Some(Seq::WriteScalar {
            bytes: 4,
            float: true
        })
    );
    assert_eq!(
        plan(&f, u64_, bytes8),
        Some(Seq::WriteScalar {
            bytes: 8,
            float: false
        })
    );
    // The capacity must equal the scalar's width.
    assert_eq!(plan(&f, u16_, bytes4), None);
}

#[test]
fn scalar_text_one_converts_to_and_from_numbers_and_texts() {
    let mut f = Fixture::new();
    let one = f.types.intern_index(radix_types::IndexExpr::Literal(1));
    let letter = f.types.intern(Type::BoundedString { capacity: one });
    let ascii_one = f.types.bounded_ascii(one);
    let text = f.primitive(Primitive::String);
    let int = f.primitive(Primitive::Int);
    let u32_ = f.sized(Primitive::Int, NumericWidth::U32);
    let f64_ = f.sized(Primitive::Float, NumericWidth::F64);
    let bool_ = f.primitive(Primitive::Bool);
    let regex = f.primitive(Primitive::Regex);
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    let d64 = f.sized(Primitive::Int, NumericWidth::D64);
    let instant = f.primitive(Primitive::Instant);
    let i128_ = f.sized(Primitive::Int, NumericWidth::SignedBits(128));
    let wrapping_unsigned_byte = f.modular(NumericWidth::U8);
    assert!(f.supported(text, letter));
    assert!(f.supported(int, letter));
    assert!(f.supported(int, ascii_one));
    assert!(f.supported(letter, int));
    assert!(f.supported(letter, u32_));
    assert!(f.supported(ascii_one, int));
    assert!(f.supported(ascii_one, u32_));
    // Single-scalar text preserves ordinary text conversions alongside char-specific rows.
    for scalar in [letter, ascii_one] {
        assert!(f.supported(scalar, f64_));
        assert!(f.supported(scalar, bool_));
        assert!(f.supported(scalar, regex));
        assert!(f.supported(scalar, inf));
        assert!(f.supported(scalar, d64));
        assert!(f.supported(scalar, instant));
        assert!(f.supported(scalar, i128_));
    }
    assert!(f.supported(letter, ascii_one));
    assert!(f.supported(ascii_one, letter));
    // A string[1] widens to text through assignment / Seq::Release, not numeric conversion.
    assert!(!f.supported(letter, text));
    // A policy word target stays declined.
    assert!(!f.supported(letter, wrapping_unsigned_byte));
    assert_eq!(
        rep_of(&f.types, MirType::semantic(letter)),
        Ok(super::Rep::Text)
    );
    assert_eq!(
        rep_of(&f.types, MirType::semantic(ascii_one)),
        Ok(super::Rep::Text)
    );
}

#[test]
fn decimals_convert_with_integers_floats_and_texts() {
    let mut f = Fixture::new();
    let d64 = f.sized(Primitive::Int, NumericWidth::D64);
    let int = f.primitive(Primitive::Int);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let wrapping_u8 = f.modular(NumericWidth::U8);
    let saturating_u8 = f.saturating(NumericWidth::U8);
    let float = f.primitive(Primitive::Float);
    let text = f.primitive(Primitive::String);
    assert!(f.supported(int, d64));
    assert!(f.supported(float, d64));
    assert!(f.supported(text, d64));
    assert!(f.supported(d64, int));
    assert!(f.supported(d64, wrapping_u8));
    assert!(f.supported(d64, saturating_u8));
    assert!(f.supported(d64, float));
    assert!(f.supported(d64, d64));
    // A 64-bit unsigned cell reaches beyond the carrier, and a decimal does
    // not render through the numeric plans (it renders as text directly).
    assert!(!f.supported(u64_, d64));
    assert!(!f.supported(d64, u64_));
    assert!(!f.supported(d64, text));
}

#[test]
fn infinite_integer_ascii_radix_pack_is_admitted() {
    let mut f = Fixture::new();
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    let capacity = f.types.intern_index(radix_types::IndexExpr::Literal(17));
    let ascii = f.types.intern(Type::BoundedAscii { capacity });
    assert_eq!(
        sequence_conversion(&f.types, inf, ascii),
        Some(Seq::Pack { capacity: 17 })
    );
}

#[test]
fn open_data_and_unbounded_integers_convert_by_tag_and_range() {
    let mut f = Fixture::new();
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    let int = f.primitive(Primitive::Int);
    let u8_ = f.sized(Primitive::Int, NumericWidth::U8);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let value = f.primitive(Primitive::Value);
    let text = f.primitive(Primitive::String);
    let float = f.primitive(Primitive::Float);
    let decimal = f.sized(Primitive::Int, NumericWidth::D64);
    let regex = f.primitive(Primitive::Regex);
    assert!(f.supported(int, inf));
    assert!(f.supported(u64_, inf));
    for source in [
        f.modular(NumericWidth::U16),
        f.saturating(NumericWidth::U16),
    ] {
        assert!(f.supported(source, inf));
        assert!(f.supported(source, decimal));
        assert!(f.supported(source, value));
    }
    let saturating_u64 = f.saturating(NumericWidth::U64);
    assert!(f.supported(saturating_u64, inf));
    assert!(!f.supported(saturating_u64, decimal));
    assert!(!f.supported(saturating_u64, value));
    assert!(f.supported(float, inf));
    assert!(f.supported(decimal, inf));
    assert!(f.supported(text, regex));
    assert!(f.supported(inf, u8_));
    assert!(f.supported(inf, float));
    assert!(f.supported(inf, value));
    assert!(f.supported(value, inf));
    assert!(f.supported(int, value));
    assert!(f.supported(value, text));
    assert!(f.supported(value, float));
    // A 64-bit unsigned cell reaches beyond the carrier.
    assert!(f.supported(inf, u64_));
    assert!(!f.supported(value, u64_));
}

#[test]
fn unbounded_numeric_conversions_cover_float_decimal_and_identity_rows() {
    let mut f = Fixture::new();
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    let float = f.primitive(Primitive::Float);
    let narrow_float = f.sized(Primitive::Float, NumericWidth::F32);
    let decimal = f.sized(Primitive::Int, NumericWidth::D64);
    let text = f.primitive(Primitive::String);
    assert!(f.supported(float, inf));
    assert!(f.supported(decimal, inf));
    assert!(f.supported(inf, inf));
    assert!(f.supported(inf, decimal));
    assert!(f.supported(inf, float));
    assert!(f.supported(inf, narrow_float));
    assert!(f.supported(inf, text));
    // An unbounded integer reduces into a wrapping cell and clamps into a saturating one.
    let wrapping = f.modular(NumericWidth::U8);
    let saturating = f.saturating(NumericWidth::U8);
    assert!(f.supported(inf, wrapping));
    assert!(f.supported(inf, saturating));
}

static INF_TEXT_INPUT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TEST_INF_HANDLE: u8 = 0;
static TEST_TEXT_HANDLE: u8 = 0;

extern "C" fn inf_digits_stub(_arena: *const std::ffi::c_void, _digits: *const u8) -> *const u8 {
    std::ptr::addr_of!(TEST_INF_HANDLE)
}

extern "C" fn inf_text_stub(_arena: *const std::ffi::c_void, integer: *const u8) -> *const u8 {
    INF_TEXT_INPUT.store(integer as usize, std::sync::atomic::Ordering::SeqCst);
    std::ptr::addr_of!(TEST_TEXT_HANDLE)
}

#[test]
fn explicit_inf_to_text_runs_the_exact_runtime_conversion_on_jit() {
    use std::sync::atomic::Ordering;

    let mut types = TypeTable::new();
    let integer = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: text,
                mutable: false,
                span: Span::default(),
            }],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: integer,
                                target_ty: text,
                                params: Vec::new(),
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: Vec::new(),
                            }),
                            args: vec![MirOperand::Constant(MirConstant::Magnus(
                                "18446744073709551616".to_owned(),
                            ))],
                            return_ty: text,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: unit,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let structs = StructMeta::default();
    let interner = Interner::new();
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
            abi::SET_DISPLAY_TOKENS.name,
            (install_display_tokens as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_ENTER.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_LEAVE.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::INF_DIGITS.name,
            (inf_digits_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::INF_TEXT.name,
            (inf_text_stub as *const ()).cast::<u8>(),
        ),
    ];
    INF_TEXT_INPUT.store(0, Ordering::SeqCst);
    let jit = lower_program_jit(&input, &runtime).expect("inf-to-text conversion lowers on JIT");
    // SAFETY: Every runtime stub ignores its arena; the fake bignum and text handles are only
    // compared as opaque pointers and are never dereferenced.
    let status = unsafe { (jit.incipit())(std::ptr::null()) };
    assert_eq!(status, 0);
    assert_eq!(
        INF_TEXT_INPUT.load(Ordering::SeqCst),
        std::ptr::addr_of!(TEST_INF_HANDLE) as usize,
        "the JIT must pass the exact inf handle through INF_TEXT"
    );
}

static PACKED_TEXT_HANDLE: u8 = 0;
/// The answer the `INF_NEGATIVE` stub gives for the latest run.
static INF_NEGATIVE_ANSWER: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(0);
/// The inf handle the `INF_NEGATIVE` stub last received.
static INF_NEGATIVE_INPUT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

extern "C" fn text_pack_stub(
    _arena: *const std::ffi::c_void,
    _value: i64,
    _width: i64,
    _radix: i32,
) -> *const u8 {
    std::ptr::addr_of!(PACKED_TEXT_HANDLE)
}

extern "C" fn inf_pack_stub(
    _arena: *const std::ffi::c_void,
    _value: *const u8,
    _width: i64,
    _radix: i32,
) -> *const u8 {
    std::ptr::addr_of!(PACKED_TEXT_HANDLE)
}

unsafe extern "C" fn inf_negative_stub(_arena: *const std::ffi::c_void, value: *const u8) -> i8 {
    INF_NEGATIVE_INPUT.store(value as usize, std::sync::atomic::Ordering::SeqCst);
    INF_NEGATIVE_ANSWER.load(std::sync::atomic::Ordering::SeqCst)
}

/// An ascii pack keeps its two failure identities apart on the JIT: a negative source
/// selects the `⊥` recovery even when the pack row itself succeeds, and the inf route asks
/// `INF_NEGATIVE` for the sign of exactly its operand. The packed handle is never null here,
/// so only the source's sign can fail the row; the trap texts the identities select are
/// proven end to end by the link-and-run suite.
#[test]
fn ascii_pack_negative_source_selects_recovery_by_the_sources_sign() {
    use std::sync::atomic::Ordering;

    let mut interner = Interner::new();
    let hex = interner.intern("hex");
    let recovered = interner.intern("rec");
    for (name, width, value, inf_negative, recovers) in [
        (
            "negative int",
            NumericWidth::I64,
            MirConstant::Int(-5),
            None,
            true,
        ),
        (
            "nonnegative int",
            NumericWidth::I64,
            MirConstant::Int(255),
            None,
            false,
        ),
        (
            "negative inf",
            NumericWidth::Inf,
            MirConstant::Magnus("-5".to_owned()),
            Some(1),
            true,
        ),
        (
            "nonnegative inf",
            NumericWidth::Inf,
            MirConstant::Magnus("37".to_owned()),
            Some(0),
            false,
        ),
    ] {
        let mut types = TypeTable::new();
        let source = types.sized_numeric(Primitive::Int, width);
        let capacity = types.intern_index(radix_types::IndexExpr::Literal(3));
        let ascii3 = MirType::semantic(types.bounded_ascii(capacity));
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: ascii3,
                    mutable: false,
                    span: Span::default(),
                }],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: MirType::semantic(source),
                                    target_ty: ascii3,
                                    params: vec![hex],
                                    recovery: Some(MirOperand::Constant(MirConstant::String(
                                        recovered,
                                    ))),
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: vec![MirOperand::Constant(value)],
                                return_ty: ascii3,
                            },
                        },
                        span: Span::default(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: ascii3,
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
                abi::SET_DISPLAY_TOKENS.name,
                (install_display_tokens as *const ()).cast::<u8>(),
            ),
            (
                abi::CALL_ENTER.name,
                (call_boundary_stub as *const ()).cast::<u8>(),
            ),
            (
                abi::CALL_LEAVE.name,
                (call_boundary_stub as *const ()).cast::<u8>(),
            ),
            (
                abi::TEXT_PACK.name,
                (text_pack_stub as *const ()).cast::<u8>(),
            ),
            (
                abi::INF_PACK.name,
                (inf_pack_stub as *const ()).cast::<u8>(),
            ),
            (
                abi::INF_NEGATIVE.name,
                (inf_negative_stub as *const ()).cast::<u8>(),
            ),
            (
                abi::INF_DIGITS.name,
                (inf_digits_stub as *const ()).cast::<u8>(),
            ),
        ];
        if let Some(answer) = inf_negative {
            INF_NEGATIVE_ANSWER.store(answer, Ordering::SeqCst);
        }
        INF_NEGATIVE_INPUT.store(0, Ordering::SeqCst);
        let jit = lower_program_jit_value(&input, &runtime)
            .unwrap_or_else(|error| panic!("{name} lowers on JIT: {error:?}"));
        let mut cell = [0_i64; 2];
        // SAFETY: every stub ignores its arena; the handles only decide which value the
        // entry selected, and `cell` has room for the two words the value shim stores.
        let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
        assert_eq!(status, 0, "{name}");
        let packed = cell[1] as usize == std::ptr::addr_of!(PACKED_TEXT_HANDLE) as usize;
        assert_eq!(
            !packed, recovers,
            "{name}: the recovery selection must follow the source's sign"
        );
        if recovers {
            // The recovery default is a headered text literal; read its bytes back.
            let handle = cell[1] as *const u8;
            let length = usize::try_from(unsafe { *handle.cast::<i64>() }).unwrap_or(0);
            let bytes = unsafe { std::slice::from_raw_parts(handle.add(8), length) };
            assert_eq!(bytes, b"rec", "{name}: the recovery default is returned");
        }
        if width == NumericWidth::Inf {
            assert_eq!(
                INF_NEGATIVE_INPUT.load(Ordering::SeqCst),
                std::ptr::addr_of!(TEST_INF_HANDLE) as usize,
                "{name}: INF_NEGATIVE receives exactly the packed operand"
            );
        }
    }
}

static DEC_FROM_INT_HANDLE: u8 = 0;
static INF_FROM_CONVERSION_HANDLE: u8 = 0;
/// `(value, mode)` of every `INF_FROM_FLOAT` call, in call order.
static INF_FROM_FLOAT_INPUTS: std::sync::Mutex<Vec<(f64, i32)>> = std::sync::Mutex::new(Vec::new());
/// `(decimal handle, mode)` of every `INF_FROM_DEC` call, in call order.
static INF_FROM_DEC_INPUTS: std::sync::Mutex<Vec<(usize, i32)>> = std::sync::Mutex::new(Vec::new());
/// The scaled integer handed to `DEC_FROM_INT`, proving the decimal carrier is exact.
static DEC_FROM_INT_INPUT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
/// The last integer joined through `INF_INT`, proving a recovery default reaches it exactly.
static RECOVERY_INF_INT_INPUT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

unsafe extern "C" fn parse_status_stub(_arena: *const std::ffi::c_void) -> i32 {
    0
}

extern "C" fn convert_message_stub(_arena: *const std::ffi::c_void, _code: i32) -> *const u8 {
    std::ptr::addr_of!(INF_FROM_CONVERSION_HANDLE)
}

extern "C" fn text_len_stub(_arena: *const std::ffi::c_void, _text: *const u8) -> i64 {
    0
}

unsafe extern "C" fn trap_conversion_stub(
    _arena: *const std::ffi::c_void,
    _text: *const u8,
    _code: i64,
) {
}

unsafe extern "C" fn trap_conversion_text_stub(_arena: *const std::ffi::c_void, _text: *const u8) {}

unsafe extern "C" fn trap_conversion_fault_stub(
    _arena: *const std::ffi::c_void,
    _from: *const u8,
    _to: *const u8,
    _out_of_range: i8,
) {
}

unsafe extern "C" fn trap_conversion_status_stub(_arena: *const std::ffi::c_void, _status: i32) {}

extern "C" fn dec_from_int_stub(_arena: *const std::ffi::c_void, value: i64) -> *const u8 {
    DEC_FROM_INT_INPUT.store(value, std::sync::atomic::Ordering::SeqCst);
    std::ptr::addr_of!(DEC_FROM_INT_HANDLE)
}

extern "C" fn inf_from_float_stub(
    _arena: *const std::ffi::c_void,
    value: f64,
    mode: i32,
) -> *const u8 {
    INF_FROM_FLOAT_INPUTS
        .lock()
        .expect("inf-from-float inputs lock")
        .push((value, mode));
    std::ptr::addr_of!(INF_FROM_CONVERSION_HANDLE)
}

extern "C" fn inf_from_dec_stub(
    _arena: *const std::ffi::c_void,
    decimal: *const u8,
    mode: i32,
) -> *const u8 {
    INF_FROM_DEC_INPUTS
        .lock()
        .expect("inf-from-dec inputs lock")
        .push((decimal as usize, mode));
    std::ptr::addr_of!(INF_FROM_CONVERSION_HANDLE)
}

extern "C" fn recovery_inf_int_stub(_arena: *const std::ffi::c_void, value: i64) -> *const u8 {
    RECOVERY_INF_INT_INPUT.store(value, std::sync::atomic::Ordering::SeqCst);
    std::ptr::addr_of!(INF_FROM_CONVERSION_HANDLE)
}

/// A float or decimal stored into `inf` rounds by its conversion clause on the JIT:
/// every clause reaches the exact runtime row (`INF_FROM_FLOAT` / `INF_FROM_DEC`) with
/// its mode word (0 floor, 1 ceil, 2 half-even, 3 trunc) and its operand carried
/// exactly, and a `⊥` recovery default joins through the exact integer route.
/// The rounding rules themselves live behind those symbols and are proven in the
/// runtime crate; this pins the routing the corpus rounding cases execute.
#[test]
fn inf_stores_round_floats_and_decimals_by_their_clause_on_jit() {
    use std::sync::atomic::Ordering;

    let mut types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let float = MirType::semantic(types.primitive(Primitive::Float));
    let decimal = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
    let inf = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let clauses = [
        interner.intern("floor"),
        interner.intern("ceil"),
        interner.intern("half_even"),
        interner.intern("trunc"),
    ];
    let store_inf = |clause, operand, destination, source| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: source,
                    target_ty: inf,
                    params: vec![clause],
                    recovery: Some(MirOperand::Constant(MirConstant::Int(99))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![operand],
                return_ty: inf,
            },
        },
        span: Span::default(),
    };
    let local = |id, ty| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: Span::default(),
    };
    let mut statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: integer,
                    target_ty: decimal,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Constant(MirConstant::Int(-250_000_000))],
                return_ty: decimal,
            },
        },
        span: Span::default(),
    }];
    for (index, clause) in clauses.into_iter().enumerate() {
        statements.push(store_inf(
            clause,
            MirOperand::Constant(MirConstant::Float(-2.5)),
            MirLocalId(1 + index as u32),
            float,
        ));
    }
    for (index, clause) in clauses.into_iter().enumerate() {
        statements.push(store_inf(
            clause,
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirLocalId(5 + index as u32),
            decimal,
        ));
    }
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: [vec![(0, decimal)], (1..9).map(|id| (id, inf)).collect()]
                .concat()
                .into_iter()
                .map(|(id, ty)| local(id, ty))
                .collect(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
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
            abi::SET_DISPLAY_TOKENS.name,
            (install_display_tokens as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_ENTER.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_LEAVE.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::PARSE_STATUS.name,
            (parse_status_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::CONVERT_MESSAGE.name,
            (convert_message_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::TEXT_LEN.name,
            (text_len_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::TRAP_CONVERSION.name,
            (trap_conversion_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::TRAP_CONVERSION_TEXT.name,
            (trap_conversion_text_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::TRAP_CONVERSION_FAULT.name,
            (trap_conversion_fault_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::TRAP_CONVERSION_STATUS.name,
            (trap_conversion_status_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::DEC_FROM_INT.name,
            (dec_from_int_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::INF_FROM_FLOAT.name,
            (inf_from_float_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::INF_FROM_DEC.name,
            (inf_from_dec_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::INF_INT.name,
            (recovery_inf_int_stub as *const ()).cast::<u8>(),
        ),
    ];
    INF_FROM_FLOAT_INPUTS
        .lock()
        .expect("inf-from-float inputs lock")
        .clear();
    INF_FROM_DEC_INPUTS
        .lock()
        .expect("inf-from-dec inputs lock")
        .clear();
    DEC_FROM_INT_INPUT.store(0, Ordering::SeqCst);
    RECOVERY_INF_INT_INPUT.store(0, Ordering::SeqCst);
    let jit = lower_program_jit(&input, &runtime).expect("clause-driven inf stores lower on JIT");
    // SAFETY: Every runtime stub ignores its arena; the fake handles are recorded as opaque
    // pointers and never dereferenced.
    let status = unsafe { (jit.incipit())(std::ptr::null()) };
    assert_eq!(status, 0, "the entry returns cleanly");
    assert_eq!(
        DEC_FROM_INT_INPUT.load(Ordering::SeqCst),
        -250_000_000,
        "the decimal operand reaches its conversion as the exact scaled integer"
    );
    assert_eq!(
        *INF_FROM_FLOAT_INPUTS
            .lock()
            .expect("inf-from-float inputs lock"),
        [(-2.5, 0), (-2.5, 1), (-2.5, 2), (-2.5, 3)],
        "each float clause reaches INF_FROM_FLOAT with its mode word and exact value"
    );
    let decimal_handle = std::ptr::addr_of!(DEC_FROM_INT_HANDLE) as usize;
    assert_eq!(
        *INF_FROM_DEC_INPUTS
            .lock()
            .expect("inf-from-dec inputs lock"),
        [
            (decimal_handle, 0),
            (decimal_handle, 1),
            (decimal_handle, 2),
            (decimal_handle, 3)
        ],
        "each decimal clause reaches INF_FROM_DEC with its mode word and the decimal handle"
    );
    assert_eq!(
        RECOVERY_INF_INT_INPUT.load(Ordering::SeqCst),
        99,
        "the recovery default joins through the exact integer route"
    );
}

fn ty(types: &TypeTable, primitive: Primitive) -> MirType {
    MirType::semantic(types.primitive(primitive))
}

/// A bare `<text> ↦ bool` parses the code locale's words; it is not a
/// non-empty length test.
#[test]
fn text_bivalens_lowers_to_the_word_parse_row() {
    let types = TypeTable::new();
    let text = ty(&types, Primitive::String);
    let boolean = ty(&types, Primitive::Bool);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let word = interner.intern("true");
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: boolean,
                mutable: false,
                span: Span::default(),
            }],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: text,
                                target_ty: boolean,
                                params: Vec::new(),
                                // The `⊥` default keeps the raise path out of the
                                // object; that path names the text length for its trap.
                                recovery: Some(MirOperand::Constant(MirConstant::Bool(false))),
                                recovery_block: None,
                                struct_defaults: Vec::new(),
                            }),
                            args: vec![MirOperand::Constant(MirConstant::String(word))],
                            return_ty: boolean,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the text-to-bivalens conversion lowers");

    let names = |name: &str| {
        object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes())
    };
    assert!(
        names("__faber_clif_v1_text_parse_bool"),
        "the object names the word parse"
    );
    assert!(
        !names("__faber_clif_v1_text_len"),
        "the object does not test the text length"
    );
}

#[test]
fn flat_matrix_to_tensor_preserves_elements_and_uses_target_extents() {
    let mut table = TypeTable::new();
    let float = table.sized_numeric(Primitive::Float, NumericWidth::F32);
    let integer = table.sized_numeric(Primitive::Int, NumericWidth::I32);
    let rows = table.intern_index(radix_types::IndexExpr::Literal(2));
    let columns = table.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    let matrix = table.intern(Type::Matrix(float, shape));
    let tensor = table.intern(Type::Tensor(float, shape));
    let integers = table.intern(Type::Tensor(integer, shape));
    assert_eq!(
        super::flat_tensor_conversion(&table, matrix, tensor),
        Some(float)
    );
    assert_eq!(
        super::flat_tensor_conversion(&table, matrix, integers),
        None
    );
    assert_eq!(super::flat_tensor_conversion(&table, tensor, matrix), None);
}

#[test]
fn record_byte_tensor_conversion_is_boxed_and_booleans_stay_declined() {
    let mut table = TypeTable::new();
    let shape = table.intern_index(radix_types::IndexExpr::Literal(2));
    let byte = table.bits(BitsWidth::B8);
    let bytes = table.array(byte);
    let record = table.intern(Type::Struct(radix_hir::DefId(7)));
    let tensor = table.intern(Type::Tensor(record, shape));
    assert_eq!(
        super::bytes_tensor_conversion(&table, bytes, tensor),
        Some(super::BytesTensor::Record { element: record })
    );
    let boolean = table.primitive(Primitive::Bool);
    let boolean_tensor = table.intern(Type::Tensor(boolean, shape));
    assert!(super::bytes_tensor_conversion(&table, bytes, boolean_tensor).is_none());
}

#[test]
fn byte_view_conversion_plans_a_decode_and_a_copy_out_but_no_view_target() {
    let mut table = TypeTable::new();
    let byte = table.bits(BitsWidth::B8);
    let size = table.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded = table.bounded_array(byte, size);
    let view = table.reference(radix_types::SemanticMutability::Immutable, bounded);
    let list = table.array(byte);
    let u32_ty = table.sized_numeric(Primitive::Int, NumericWidth::U32);
    assert_eq!(
        sequence_conversion(&table, view, u32_ty),
        Some(Seq::ViewReadScalar {
            bytes: 4,
            signed: false,
            float: false,
        })
    );
    assert_eq!(
        sequence_conversion(&table, view, list),
        Some(Seq::ViewBytes)
    );
    // The owned byte list keeps its existing copy plan, untouched by the view arms.
    assert_eq!(
        sequence_conversion(&table, bounded, list),
        Some(Seq::Copy { capacity: None })
    );
    // A read-only source-bound window is not a conversion result.
    assert_eq!(sequence_conversion(&table, u32_ty, view), None);
    assert_eq!(sequence_conversion(&table, list, view), None);
}

#[test]
fn byte_view_tensor_conversion_plans_dense_cells_only() {
    let mut table = TypeTable::new();
    let byte = table.bits(BitsWidth::B8);
    let size = table.intern_index(radix_types::IndexExpr::Literal(2));
    let bounded = table.bounded_array(byte, size);
    let view = table.reference(radix_types::SemanticMutability::Immutable, bounded);
    let list = table.array(byte);
    let element = table.sized_numeric(Primitive::Int, NumericWidth::U32);
    let extent = table.intern_index(radix_types::IndexExpr::Literal(1));
    let shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = table.intern(Type::Tensor(element, shape));
    let record = table.intern(Type::Struct(radix_hir::DefId(7)));
    let record_tensor = table.intern(Type::Tensor(record, shape));
    assert_eq!(
        super::bytes_view_tensor_conversion(&table, view, tensor),
        super::bytes_tensor_conversion(&table, list, tensor)
    );
    assert!(super::bytes_view_tensor_conversion(&table, view, tensor).is_some());
    // Only a byte view plans the view twin, and only dense cells decode from one.
    assert!(super::bytes_view_tensor_conversion(&table, list, tensor).is_none());
    assert!(super::bytes_view_tensor_conversion(&table, view, record_tensor).is_none());
}

#[test]
fn text_tensors_use_boxed_storage_not_a_numeric_byte_decoder() {
    let mut table = TypeTable::new();
    let text = table.primitive(Primitive::String);
    let size = table.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![size]));
    let tensor = table.intern(Type::Tensor(text, shape));
    let list = table.array(text);
    let byte = table.bits(BitsWidth::B8);
    let bytes = table.array(byte);
    assert_eq!(
        super::super::tensor_kind_code(&table, text),
        Some(crate::abi::device::TENSOR_KIND_TEXT)
    );
    assert_eq!(super::super::dense_kind_code(&table, text), None);
    assert_eq!(
        super::flat_tensor_conversion(&table, list, tensor),
        Some(text)
    );
    assert!(super::bytes_tensor_conversion(&table, bytes, tensor).is_none());
    assert_eq!(
        rep_of(&table, MirType::semantic(tensor)),
        Ok(super::super::Rep::Tensor)
    );
}

#[test]
fn narrow_tensor_host_backing_does_not_claim_a_dense_byte_codec() {
    let mut table = TypeTable::new();
    let shape = table.intern_index(radix_types::IndexExpr::Literal(3));
    for (width, code) in [
        (NumericWidth::I8, crate::abi::device::DENSE_KIND_I64),
        (NumericWidth::I16, crate::abi::device::DENSE_KIND_I64),
        (NumericWidth::U16, crate::abi::device::TENSOR_KIND_U16),
    ] {
        let element = table.sized_numeric(Primitive::Int, width);
        let tensor = table.intern(Type::Tensor(element, shape));
        assert_eq!(super::super::tensor_kind_code(&table, element), Some(code));
        assert_eq!(super::super::dense_kind_code(&table, element), None);
        assert_eq!(
            rep_of(&table, MirType::semantic(tensor)),
            Ok(super::super::Rep::Tensor)
        );
    }
}

#[test]
fn integer_tensor_store_rejects_explicit_float_and_policy_changing_conversions() {
    let mut table = TypeTable::new();
    let narrow = table.sized_numeric(Primitive::Int, NumericWidth::I8);
    let wide = table.sized_numeric(Primitive::Int, NumericWidth::I16);
    let float = table.primitive(Primitive::Float);
    let wrapping = table.intern(Type::ModularWord(NumericWidth::I8));
    let size = table.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![size]));
    let tensor = table.intern(Type::Tensor(wide, shape));
    let mut conversion = MirConversion {
        store: Some(radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Declaration,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        }),
        flavor: MirConversionFlavor::Runtime,
        source_ty: MirType::semantic(tensor),
        target_ty: MirType::semantic(table.intern(Type::Tensor(narrow, shape))),
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    };
    assert_eq!(
        super::tensor_integer_store(&table, &conversion),
        Some(NumericWidth::I8)
    );
    for element in [float, wrapping] {
        conversion.target_ty = MirType::semantic(table.intern(Type::Tensor(element, shape)));
        assert_eq!(super::tensor_integer_store(&table, &conversion), None);
    }
    conversion.target_ty = MirType::semantic(table.intern(Type::Tensor(narrow, shape)));
    conversion.store = None;
    assert_eq!(super::tensor_integer_store(&table, &conversion), None);
    assert!(crate::abi::device::collects_tensors(
        &crate::abi::device::TENSOR_STORE
    ));
}

#[test]
fn integer_tensor_store_kind_carries_the_declared_target_width() {
    let mut table = TypeTable::new();
    for (width, code) in [
        (NumericWidth::I8, crate::abi::device::TENSOR_KIND_I8),
        (NumericWidth::I16, crate::abi::device::TENSOR_KIND_I16),
        // The widths with a dense cell of their own keep it at the store too.
        (NumericWidth::I32, crate::abi::device::DENSE_KIND_I32),
        (NumericWidth::I64, crate::abi::device::DENSE_KIND_I64),
        (NumericWidth::U8, crate::abi::device::DENSE_KIND_U8),
        (NumericWidth::U16, crate::abi::device::TENSOR_KIND_U16),
        (NumericWidth::U32, crate::abi::device::DENSE_KIND_U32),
        (NumericWidth::U64, crate::abi::device::DENSE_KIND_U64),
    ] {
        let element = table.sized_numeric(Primitive::Int, width);
        assert_eq!(super::tensor_store_kind_code(&table, element), Some(code));
    }
    let packed = table.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(5));
    assert_eq!(
        super::tensor_store_kind_code(&table, packed),
        crate::abi::device::packed_kind_code(5, false)
    );
    let plain = table.primitive(Primitive::Int);
    assert_eq!(
        super::tensor_store_kind_code(&table, plain),
        Some(crate::abi::device::DENSE_KIND_I64)
    );
}

#[test]
fn tensor_representation_changes_require_matching_elements_and_shapes() {
    use super::tensor_representation_conversion;
    use radix_types::IndexExpr;

    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let dense = types.intern(Type::Tensor(float, two));
    // Index expressions are structural identities, not interned IDs.
    let other_two = types.intern_index(IndexExpr::Literal(2));
    assert_ne!(two, other_two);
    let sparse = types.sparsa_with_shape(float, other_two);
    let wrong_element = types.sparsa_with_shape(integer, two);
    let wrong_shape = types.sparsa_with_shape(float, three);
    assert!(tensor_representation_conversion(&types, dense, sparse));
    assert!(tensor_representation_conversion(&types, sparse, dense));
    assert!(!tensor_representation_conversion(
        &types,
        dense,
        wrong_element
    ));
    assert!(!tensor_representation_conversion(
        &types,
        dense,
        wrong_shape
    ));
    assert!(!tensor_representation_conversion(&types, dense, dense));
    assert_eq!(
        rep_of(&types, MirType::semantic(sparse)).expect("sparse carrier"),
        super::Rep::Tensor
    );
}

#[test]
fn tensor_float_conversions_require_matching_shapes_and_floating_targets() {
    use radix_types::IndexExpr;
    let mut table = TypeTable::new();
    let i32_type = table.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_type = table.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_type = table.sized_numeric(Primitive::Float, NumericWidth::F64);
    let shape = table.intern_index(IndexExpr::Literal(2));
    let other_shape = table.intern_index(IndexExpr::Literal(3));
    let integers = table.intern(Type::Tensor(i32_type, shape));
    let narrow = table.intern(Type::Tensor(f32_type, shape));
    let wide = table.intern(Type::Tensor(f64_type, shape));
    let other = table.intern(Type::Tensor(f64_type, other_shape));
    assert_eq!(
        super::tensor_float_conversion(&table, integers, wide),
        Some(crate::abi::device::DENSE_KIND_F64)
    );
    assert_eq!(
        super::tensor_float_conversion(&table, wide, narrow),
        Some(crate::abi::device::DENSE_KIND_F32)
    );
    assert_eq!(
        super::tensor_float_conversion(&table, narrow, integers),
        None
    );
    assert_eq!(
        super::tensor_float_conversion(&table, integers, other),
        None
    );
}

#[test]
fn dynamic_collection_conversions_admit_only_supported_scalar_targets() {
    let mut types = TypeTable::new();
    let value = types.primitive(Primitive::Value);
    let integer = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let text = types.primitive(Primitive::String);
    let boolean = types.primitive(Primitive::Bool);
    let source_list = types.array(value);
    let integer_list = types.array(integer);
    let float_list = types.array(float);
    assert_eq!(dynamic_collection_kind(&types, integer_list), Some(0));
    assert_eq!(
        dynamic_collection_conversion(&types, source_list, integer_list),
        Some(0)
    );
    assert_eq!(
        dynamic_collection_conversion(&types, source_list, float_list),
        Some(1)
    );

    let source_map = types.intern(Type::Map(text, value));
    let integer_map = types.intern(Type::Map(text, integer));
    let boolean_map = types.intern(Type::Map(text, boolean));
    assert_eq!(
        dynamic_collection_conversion(&types, source_map, integer_map),
        Some(0)
    );
    assert_eq!(
        dynamic_collection_conversion(&types, source_map, boolean_map),
        Some(2)
    );
    assert_eq!(
        dynamic_collection_conversion(&types, integer_list, source_list),
        None
    );
}

#[test]
fn array_cursor_conversions_reuse_the_list_carrier() {
    let mut f = Fixture::new();
    let integer = f.primitive(Primitive::Int);
    let array = f.types.array(integer);
    let capacity = f.types.intern_index(radix_types::IndexExpr::Literal(3));
    let bounded = f.types.intern(Type::BoundedArray {
        element: integer,
        capacity,
    });
    let cursor = f.types.intern(Type::Cursor(integer));
    let vacuum = f.primitive(Primitive::Void);
    let async_cursor = f.types.async_cursor(integer, vacuum);
    let expected = Some(Seq::Copy { capacity: None });

    assert_eq!(sequence_conversion(&f.types, array, cursor), expected);
    assert_eq!(sequence_conversion(&f.types, bounded, cursor), expected);
    assert_eq!(sequence_conversion(&f.types, cursor, array), expected);
    assert_eq!(sequence_conversion(&f.types, array, async_cursor), expected);
    assert_eq!(sequence_conversion(&f.types, async_cursor, array), expected);
    assert!(rep_of(&f.types, MirType::semantic(async_cursor)).is_ok());
}

#[test]
fn queue_and_stack_conversions_reuse_the_list_carrier() {
    let mut f = Fixture::new();
    let integer = f.primitive(Primitive::Int);
    let array = f.types.array(integer);
    let queue = f.types.intern(Type::Queue(integer));
    let stack = f.types.intern(Type::Stack(integer));
    let expected = Some(Seq::Copy { capacity: None });

    for (source, target) in [
        (array, queue),
        (array, stack),
        (queue, array),
        (stack, array),
        (queue, stack),
        (stack, queue),
    ] {
        assert_eq!(
            sequence_conversion(&f.types, source, target),
            expected,
            "sequence conversion from {source:?} to {target:?}"
        );
    }
}

#[test]
fn tensor_byte_encoding_uses_semantic_width_not_the_host_backing_width() {
    let mut table = TypeTable::new();
    let shape = table.intern_index(radix_types::IndexExpr::Literal(3));
    let byte = table.bits(BitsWidth::B8);
    let bytes = table.array(byte);
    for (primitive, width, byte_width, float) in [
        (Primitive::Int, NumericWidth::I8, 1, false),
        (Primitive::Int, NumericWidth::U8, 1, false),
        (Primitive::Int, NumericWidth::I16, 2, false),
        (Primitive::Int, NumericWidth::U16, 2, false),
        (Primitive::Int, NumericWidth::I32, 4, false),
        (Primitive::Float, NumericWidth::F32, 4, true),
        (Primitive::Float, NumericWidth::F64, 8, true),
    ] {
        let element = table.sized_numeric(primitive, width);
        let tensor = table.intern(Type::Tensor(element, shape));
        let plan = super::tensor_bytes_conversion(&table, tensor, bytes).expect("byte codec");
        assert_eq!(
            plan,
            super::TensorBytes::Dense {
                element,
                bytes: byte_width,
                float,
                wide: byte_width > 1
            }
        );
    }
    let bf16 = table.sized_numeric(Primitive::Float, NumericWidth::BF16);
    let tensor = table.intern(Type::Tensor(bf16, shape));
    assert!(super::tensor_bytes_conversion(&table, tensor, bytes).is_none());
}

#[test]
fn dense_sparse_identity_requires_the_same_element_carrier() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent, extent]));
    let dense = types.intern(Type::Tensor(float, shape));
    let sparse = types.intern(Type::Sparse(float, shape));
    let other = types.intern(Type::Tensor(integer, shape));
    assert!(super::tensor_identity_conversion(&types, dense, sparse));
    assert!(super::tensor_identity_conversion(&types, sparse, dense));
    assert!(!super::tensor_identity_conversion(&types, dense, other));
}

#[test]
fn numeric_dense_tensor_retags_match_the_shared_cell_runner_contract() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    for dimensions in [vec![], vec![2, 3]] {
        let axes = dimensions
            .into_iter()
            .map(|n| types.intern_index(radix_types::IndexExpr::Literal(n)))
            .collect();
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(axes));
        let dense_float = types.intern(Type::Tensor(float, shape));
        let dense_integer = types.intern(Type::Tensor(integer, shape));
        let dense_boolean = types.intern(Type::Tensor(boolean, shape));
        let sparse_float = types.intern(Type::Sparse(float, shape));
        assert!(super::numeric_tensor_retag(
            &types,
            dense_float,
            dense_integer
        ));
        assert!(super::numeric_tensor_retag(
            &types,
            dense_integer,
            dense_float
        ));
        assert!(!super::numeric_tensor_retag(
            &types,
            dense_integer,
            dense_boolean
        ));
        assert!(!super::numeric_tensor_retag(
            &types,
            sparse_float,
            dense_integer
        ));
        // The sized integer widths retag within their family, in either direction and
        // against the unbounded primitive; a sized float or decimal element does not.
        let narrow = types.sized_numeric(Primitive::Int, NumericWidth::I16);
        let wide = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let decimal = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let float32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let dense_narrow = types.intern(Type::Tensor(narrow, shape));
        let dense_wide = types.intern(Type::Tensor(wide, shape));
        let dense_decimal = types.intern(Type::Tensor(decimal, shape));
        let dense_float32 = types.intern(Type::Tensor(float32, shape));
        let dense_unbounded = types.intern(Type::Tensor(integer, shape));
        assert!(super::numeric_tensor_retag(
            &types,
            dense_wide,
            dense_narrow
        ));
        assert!(super::numeric_tensor_retag(
            &types,
            dense_narrow,
            dense_wide
        ));
        assert!(super::numeric_tensor_retag(
            &types,
            dense_narrow,
            dense_unbounded
        ));
        assert!(super::numeric_tensor_retag(
            &types,
            dense_unbounded,
            dense_narrow
        ));
        assert!(!super::numeric_tensor_retag(
            &types,
            dense_wide,
            dense_float32
        ));
        assert!(!super::numeric_tensor_retag(
            &types,
            dense_narrow,
            dense_decimal
        ));
        assert!(!super::numeric_tensor_retag(
            &types,
            dense_float32,
            dense_narrow
        ));
    }
}

#[test]
fn register_to_tensor_planning_requires_matching_elements_and_literal_extents() {
    use radix_types::IndexExpr;

    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![three]));
    let unknown = types.intern_index(IndexExpr::Unspecified);
    let vector = types.intern(Type::Vector(f32, three));
    let alias = types.intern(Type::Alias(radix_hir::DefId(91), vector));
    let tensor = types.intern(Type::Tensor(f32, shape));
    let other_element = types.intern(Type::Tensor(i32, shape));
    let inferred_shape = types.intern(Type::Tensor(f32, unknown));

    assert_eq!(
        super::flat_tensor_conversion(&types, vector, tensor),
        Some(f32)
    );
    assert_eq!(
        super::flat_tensor_conversion(&types, alias, tensor),
        Some(f32)
    );
    assert_eq!(
        super::flat_tensor_conversion(&types, vector, other_element),
        None
    );
    assert_eq!(
        super::flat_tensor_conversion(&types, vector, inferred_shape),
        None
    );
    assert!(!super::tensor_identity_conversion(&types, vector, tensor));
    assert!(!super::tensor_identity_conversion(
        &types,
        tensor,
        other_element
    ));
    assert!(!super::tensor_identity_conversion(
        &types,
        other_element,
        tensor
    ));
}

#[test]
fn tensor_integer_conversions_admit_widening_float_to_int_and_checked_narrowing() {
    use radix_types::IndexExpr;

    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.primitive(Primitive::Float);
    let d64_ty = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let wrap_i32 = types.intern(Type::ModularWord(NumericWidth::I32));
    let bool_ty = types.primitive(Primitive::Bool);

    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape2 = types.intern_index(IndexExpr::Tuple(vec![two]));
    let shape3 = types.intern_index(IndexExpr::Tuple(vec![three]));

    let ti8 = types.intern(Type::Tensor(i8_ty, shape2));
    let ti32 = types.intern(Type::Tensor(i32_ty, shape2));
    let ti64 = types.intern(Type::Tensor(i64_ty, shape2));
    let tu8 = types.intern(Type::Tensor(u8_ty, shape2));
    let tu16 = types.intern(Type::Tensor(u16_ty, shape2));
    let tf32 = types.intern(Type::Tensor(f32_ty, shape2));
    let tf64 = types.intern(Type::Tensor(f64_ty, shape2));
    let td64 = types.intern(Type::Tensor(d64_ty, shape2));
    let twrap = types.intern(Type::Tensor(wrap_i32, shape2));
    let tbool = types.intern(Type::Tensor(bool_ty, shape2));
    let ti32_other = types.intern(Type::Tensor(i32_ty, shape3));

    assert_eq!(
        super::tensor_integer_conversion(&types, ti32, ti64),
        Some(crate::abi::device::DENSE_KIND_I64),
        "widening integer conversion lowers to target integer kind"
    );
    assert_eq!(
        super::tensor_integer_conversion(&types, tu8, tu16),
        Some(crate::abi::device::TENSOR_KIND_U16),
        "unsigned widening keeps narrow store kind"
    );
    assert_eq!(
        super::tensor_integer_conversion(&types, tf64, ti32),
        Some(crate::abi::device::DENSE_KIND_I32),
        "f64 -> i32 lowers through integer tensor conversion"
    );
    assert_eq!(
        super::tensor_integer_conversion(&types, tf32, ti32),
        Some(crate::abi::device::DENSE_KIND_I32),
        "f32 -> i32 lowers through integer tensor conversion"
    );
    assert_eq!(
        super::tensor_integer_conversion(&types, ti64, ti8),
        Some(crate::abi::device::TENSOR_KIND_I8),
        "narrowing to i8 preserves the narrow store kind code for range checks"
    );
    assert_eq!(
        super::tensor_integer_conversion(&types, tu16, tu8),
        Some(crate::abi::device::DENSE_KIND_U8),
    );
    assert_eq!(
        super::tensor_integer_conversion(&types, ti32, ti32_other),
        None
    );
    assert_eq!(super::tensor_integer_conversion(&types, ti32, twrap), None);
    assert_eq!(super::tensor_integer_conversion(&types, td64, ti32), None);
    assert_eq!(super::tensor_integer_conversion(&types, tbool, ti32), None);
}

/// Serializes the narrowing JIT tests, which share the static fixture counters and root frame.
static NARROW_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// The source handle of a tensor that no checked narrowing can fit (`200` into `i8`).
const NARROW_OUT_OF_RANGE_HANDLE: i64 = 200;
/// The source handle of a tensor the checked narrowing stub accepts.
const NARROW_FITTING_HANDLE: i64 = 201;
/// Calls to the checked narrowing entry, and the source handle of the latest.
static NARROW_CHECKED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static NARROW_CHECKED_INPUT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
static NARROW_CHECKED_KIND: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
/// Calls to the narrowing failure-text entry.
static NARROW_FAILURE_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// The tensor handle the accepted narrowing result carried into the success continuation.
static NARROW_LENGTH_INPUT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
/// The text handle the error continuation received as its failure payload.
static NARROW_FAILURE_TEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The headered text the narrowing failure entry returns, worded by the shared runtime contract.
static NARROW_FAILURE_MESSAGE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();

extern "C" fn narrow_checked_stub(_arena: *const std::ffi::c_void, handle: i64, kind: i64) -> i64 {
    use std::sync::atomic::Ordering;
    NARROW_CHECKED_INPUT.store(handle, Ordering::SeqCst);
    NARROW_CHECKED_KIND.store(kind, Ordering::SeqCst);
    NARROW_CHECKED_CALLS.fetch_add(1, Ordering::SeqCst);
    if handle == NARROW_OUT_OF_RANGE_HANDLE {
        0
    } else {
        handle + 1
    }
}

extern "C" fn narrow_failure_stub(_arena: *const std::ffi::c_void) -> *const u8 {
    use std::sync::atomic::Ordering;
    NARROW_FAILURE_CALLS.fetch_add(1, Ordering::SeqCst);
    let headered = NARROW_FAILURE_MESSAGE.get_or_init(|| {
        let message =
            radix_runtime_contract::trap::text::conversion_out_of_range("numerus", "numerus");
        let mut headered = i64::try_from(message.len())
            .expect("message length fits i64")
            .to_ne_bytes()
            .to_vec();
        headered.extend_from_slice(message.as_bytes());
        headered
    });
    headered.as_ptr()
}

extern "C" fn tensor_length_stub(_arena: *const std::ffi::c_void, handle: i64) -> i64 {
    NARROW_LENGTH_INPUT.store(handle, std::sync::atomic::Ordering::SeqCst);
    2
}

/// The root frame the narrowing functions publish tensor handles in.
static mut NARROW_ROOT_FRAME: [i64; 16] = [0; 16];

extern "C" fn frame_enter_stub(_arena: *const std::ffi::c_void, _count: i64) -> *mut i64 {
    std::ptr::addr_of_mut!(NARROW_ROOT_FRAME).cast::<i64>()
}

extern "C" fn frame_leave_stub(_arena: *const std::ffi::c_void, _base: *mut i64) {}

extern "C" fn text_length_stub(_arena: *const std::ffi::c_void, text: *const u8) -> i64 {
    NARROW_FAILURE_TEXT.store(text as usize, std::sync::atomic::Ordering::SeqCst);
    i64::try_from(unsafe { *text.cast::<i64>() }).unwrap_or(0)
}

/// A `tensor<i16,[2]>` -> `tensor<i8,[2]>` conversion in a text or unit error channel, called
/// through a `TryCall` so a non-failable entry can observe the success/error continuation. The
/// callee takes no parameters: the source handle is the program's operand, standing in for any
/// host tensor.
fn checked_tensor_narrowing_program(
    handle: i64,
    unit_error: bool,
) -> (MirProgram, TypeTable, Interner) {
    use radix_types::IndexExpr;

    let mut types = TypeTable::new();
    let i16_ty = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let error = if unit_error {
        types.primitive(Primitive::Void)
    } else {
        text
    };
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let source = MirType::semantic(types.intern(Type::Tensor(i16_ty, shape)));
    let target = MirType::semantic(types.intern(Type::Tensor(i8_ty, shape)));
    let error_ty = MirType::semantic(error);
    let number_ty = MirType::semantic(number);

    let callee = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: target,
            mutable: false,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: source,
                            target_ty: target,
                            params: Vec::new(),
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: Vec::new(),
                        }),
                        args: vec![MirOperand::Constant(MirConstant::Int(handle))],
                        return_ty: target,
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: target,
        error_ty: Some(error_ty),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    let length = |receiver: MirLocalId| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                args: vec![MirOperand::Place(MirPlace::local(receiver))],
                return_ty: number_ty,
            },
        },
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: target,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: error_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: number_ty,
                mutable: false,
                span: Span::default(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: Vec::new(),
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(1)),
                        error_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![length(MirLocalId(0))],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: if unit_error {
                    Vec::new()
                } else {
                    vec![length(MirLocalId(1))]
                },
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        return_ty: number_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    (
        MirProgram {
            functions: vec![callee, entry],
        },
        types,
        Interner::new(),
    )
}

fn run_checked_tensor_narrowing(handle: i64) -> i32 {
    run_checked_tensor_narrowing_with_error(handle, false)
}

fn run_checked_tensor_narrowing_with_error(handle: i64, unit_error: bool) -> i32 {
    let (program, types, interner) = checked_tensor_narrowing_program(handle, unit_error);
    run_narrowing_program(&program, &types, &interner)
}

fn run_narrowing_program(program: &MirProgram, types: &TypeTable, interner: &Interner) -> i32 {
    run_narrowing_program_with_trap(
        program,
        types,
        interner,
        (trap_conversion_text_stub as *const ()).cast(),
    )
}

fn run_narrowing_program_with_trap(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    trap: *const u8,
) -> i32 {
    let structs = StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(1)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let runtime = [
        (
            abi::SET_DISPLAY_TOKENS.name,
            (install_display_tokens as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_ENTER.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::CALL_LEAVE.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::device::TENSOR_NARROW_CHECKED.name,
            (narrow_checked_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::device::TENSOR_NARROW_FAILURE.name,
            (narrow_failure_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::device::TENSOR_LENGTH.name,
            (tensor_length_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::TEXT_LEN.name,
            (text_length_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::device::FRAME_ENTER.name,
            (frame_enter_stub as *const ()).cast::<u8>(),
        ),
        (
            abi::device::FRAME_LEAVE.name,
            (frame_leave_stub as *const ()).cast::<u8>(),
        ),
        (abi::TRAP.name, (trap_stub as *const ()).cast::<u8>()),
        (abi::TRAP_CONVERSION.name, trap),
        (abi::TRAP_CONVERSION_TEXT.name, trap),
    ];
    let jit = lower_program_jit(&input, &runtime).expect("checked tensor narrowing lowers on JIT");
    // SAFETY: the fixture's stubs ignore the null arena; every handle is an opaque integer.
    unsafe { (jit.incipit())(std::ptr::null()) }
}

#[test]
fn textus_channel_tensor_narrowing_raises_the_out_of_range_message_on_jit() {
    use std::sync::atomic::Ordering;

    let _guard = NARROW_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    NARROW_CHECKED_CALLS.store(0, Ordering::SeqCst);
    NARROW_FAILURE_CALLS.store(0, Ordering::SeqCst);
    NARROW_FAILURE_TEXT.store(0, Ordering::SeqCst);
    assert_eq!(
        run_checked_tensor_narrowing(NARROW_OUT_OF_RANGE_HANDLE),
        1,
        "an out-of-range cell returns the textus error status instead of exiting"
    );
    assert_eq!(
        NARROW_CHECKED_INPUT.load(Ordering::SeqCst),
        NARROW_OUT_OF_RANGE_HANDLE,
        "the conversion calls the checked narrowing entry with its source handle"
    );
    assert_eq!(
        NARROW_CHECKED_CALLS.load(Ordering::SeqCst),
        1,
        "the conversion uses the checked entry once"
    );
    assert_eq!(
        NARROW_FAILURE_CALLS.load(Ordering::SeqCst),
        1,
        "the failure path reads the narrowing failure text"
    );
    let expected =
        radix_runtime_contract::trap::text::conversion_out_of_range("numerus", "numerus");
    let message = NARROW_FAILURE_MESSAGE.get().expect("the failure entry ran");
    assert_eq!(
        NARROW_FAILURE_TEXT.load(Ordering::SeqCst),
        message.as_ptr() as usize,
        "the raised payload is the failure entry's text handle"
    );
    let length = i64::from_ne_bytes(
        message[..8]
            .try_into()
            .expect("the text handle carries an i64 length prefix"),
    );
    assert_eq!(
        u64::try_from(length).expect("a nonnegative prefix"),
        u64::try_from(expected.len()).expect("message length"),
    );
    assert_eq!(&message[8..], expected.as_bytes());

    NARROW_CHECKED_CALLS.store(0, Ordering::SeqCst);
    NARROW_LENGTH_INPUT.store(0, Ordering::SeqCst);
    assert_eq!(
        run_checked_tensor_narrowing(NARROW_FITTING_HANDLE),
        0,
        "a fitting tensor takes the success continuation"
    );
    assert_eq!(
        NARROW_LENGTH_INPUT.load(Ordering::SeqCst),
        NARROW_FITTING_HANDLE + 1,
        "the success continuation receives the checked entry's narrowed handle"
    );
    assert_eq!(
        NARROW_CHECKED_CALLS.load(Ordering::SeqCst),
        1,
        "the fitting conversion also uses the checked entry"
    );
}

#[test]
fn unit_channel_tensor_narrowing_returns_a_zero_payload_on_jit() {
    use std::sync::atomic::Ordering;

    let _guard = NARROW_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    NARROW_CHECKED_CALLS.store(0, Ordering::SeqCst);
    NARROW_FAILURE_CALLS.store(0, Ordering::SeqCst);
    NARROW_LENGTH_INPUT.store(0, Ordering::SeqCst);
    assert_eq!(
        run_checked_tensor_narrowing_with_error(NARROW_OUT_OF_RANGE_HANDLE, true),
        1,
        "an out-of-range cell takes the unit-error continuation"
    );
    assert_eq!(
        NARROW_CHECKED_CALLS.load(Ordering::SeqCst),
        1,
        "the unit error channel uses checked narrowing"
    );
    assert_eq!(
        NARROW_FAILURE_CALLS.load(Ordering::SeqCst),
        0,
        "a unit error payload does not materialize unused error text"
    );

    NARROW_CHECKED_CALLS.store(0, Ordering::SeqCst);
    NARROW_LENGTH_INPUT.store(0, Ordering::SeqCst);
    assert_eq!(
        run_checked_tensor_narrowing_with_error(NARROW_FITTING_HANDLE, true),
        0,
        "a fitting tensor takes the success continuation with a unit error type"
    );
    assert_eq!(
        NARROW_LENGTH_INPUT.load(Ordering::SeqCst),
        NARROW_FITTING_HANDLE + 1,
        "the success continuation receives the narrowed tensor"
    );
}

#[test]
fn byte_lists_plan_inf_reads_without_admitting_wider_elements() {
    let mut f = Fixture::new();
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    let b8 = f.bits(BitsWidth::B8);
    let u8_ = f.sized(Primitive::Int, NumericWidth::U8);
    let u16_ = f.sized(Primitive::Int, NumericWidth::U16);
    let capacity = f.types.intern_index(radix_types::IndexExpr::Literal(3));
    for element in [b8, u8_, u16_] {
        let array = f.types.array(element);
        let bounded = f.types.intern(Type::BoundedArray { element, capacity });
        let expected = if element == u16_ {
            None
        } else {
            Some(Seq::BytesInf)
        };
        assert_eq!(sequence_conversion(&f.types, array, inf), expected);
        assert_eq!(sequence_conversion(&f.types, bounded, inf), expected);
    }
}

#[test]
fn complex_tensor_byte_codec_planner() {
    let mut table = TypeTable::new();
    let shape = table.intern_index(radix_types::IndexExpr::Literal(2));
    let byte = table.bits(BitsWidth::B8);
    let bytes = table.array(byte);
    let float = table.sized_numeric(Primitive::Float, NumericWidth::F32);
    let complex = table.complex(float);
    let tensor = table.intern(Type::Tensor(complex, shape));
    let other = table.intern(Type::Tensor(float, shape));
    let sparse = table.intern(Type::Sparse(complex, shape));
    assert!(super::super::complex::complex_tensor_bytes_pair(
        &table, bytes, tensor
    ));
    assert!(super::super::complex::complex_tensor_bytes_pair(
        &table, tensor, bytes
    ));
    assert!(!super::super::complex::complex_tensor_bytes_pair(
        &table, bytes, other
    ));
    assert!(!super::super::complex::complex_tensor_bytes_pair(
        &table, bytes, sparse
    ));
    assert!(matches!(
        super::bytes_tensor_conversion(&table, bytes, tensor),
        Some(super::BytesTensor::Complex { .. })
    ));
    assert!(matches!(
        super::tensor_bytes_conversion(&table, tensor, bytes),
        Some(super::TensorBytes::Complex { .. })
    ));
    assert!(super::tensor_bytes_conversion(&table, sparse, bytes).is_none());
}

#[test]
fn primitive_site_names_use_canonical_rows_and_reject_internal_types() {
    assert_eq!(
        super::primitive_site_name(Primitive::String).unwrap(),
        "textus"
    );
    assert_eq!(
        super::primitive_site_name(Primitive::Int).unwrap(),
        "numerus"
    );
    assert_eq!(
        super::primitive_site_name(Primitive::Float).unwrap(),
        "fractus"
    );
    assert!(super::primitive_site_name(Primitive::Bytes).is_err());
}

#[test]
fn conversion_fault_identity_resolves_both_variants_and_rejects_unknown() {
    use radix_runtime_contract::trap::ConversionTrap;

    let failed = super::conversion_fault("Failed", "textus", "numerus").unwrap();
    assert_eq!(failed, ConversionTrap::failed("textus", "numerus"));
    assert_eq!(failed.fault_identity(), ("ConversioFault", "Failed"));
    let range = super::conversion_fault("OutOfRange", "fractus", "numerus").unwrap();
    assert_eq!(range, ConversionTrap::out_of_range("fractus", "numerus"));
    assert_eq!(range.fault_identity(), ("ConversioFault", "OutOfRange"));
    assert!(super::conversion_fault("Other", "textus", "numerus").is_err());
}

#[test]
fn numeric_list_elements_check_bounds_and_reject_unsupported_sources() {
    let mut f = Fixture::new();
    let int = f.primitive(Primitive::Int);
    let i8_ = f.sized(Primitive::Int, NumericWidth::I8);
    let f32_ = f.sized(Primitive::Float, NumericWidth::F32);
    let inf = f.sized(Primitive::Int, NumericWidth::Inf);
    let list_int = f.types.array(int);
    let list_inf = f.types.array(inf);
    let list_float = f.types.array(f32_);
    let u64_ = f.sized(Primitive::Int, NumericWidth::U64);
    let list_u64 = f.types.array(u64_);
    assert_eq!(
        sequence_conversion(&f.types, list_float, list_u64),
        Some(Seq::Elements {
            width: 64,
            signed: false,
            float: false,
            capacity: None
        })
    );
    let capacity = f.types.intern_index(radix_types::IndexExpr::Literal(2));
    let bounded = f.types.bounded_array(i8_, capacity);
    let bounded_int = f.types.bounded_array(int, capacity);
    let list_i8 = f.types.array(i8_);
    let unknown = f.types.intern_index(radix_types::IndexExpr::Unspecified);
    let unknown_bound = f.types.bounded_array(i8_, unknown);
    assert_eq!(sequence_conversion(&f.types, list_int, unknown_bound), None);
    assert_eq!(
        sequence_conversion(&f.types, list_int, bounded),
        Some(Seq::Elements {
            width: 8,
            signed: true,
            float: false,
            capacity: Some(2)
        })
    );
    assert_eq!(
        sequence_conversion(&f.types, list_inf, list_float),
        Some(Seq::Elements {
            width: 32,
            signed: false,
            float: true,
            capacity: None
        })
    );
    assert_eq!(
        sequence_conversion(&f.types, list_float, list_inf),
        Some(Seq::Elements {
            width: 0,
            signed: true,
            float: false,
            capacity: None
        })
    );
    let bounded_inf = f.types.bounded_array(inf, capacity);
    assert_eq!(
        sequence_conversion(&f.types, list_int, bounded_inf),
        Some(Seq::Elements {
            width: 0,
            signed: true,
            float: false,
            capacity: Some(2)
        })
    );
    // Widening preserves the integer carrier, including when the destination is bounded.
    assert_eq!(
        sequence_conversion(&f.types, bounded, list_int),
        Some(Seq::Copy { capacity: None })
    );
    assert_eq!(
        sequence_conversion(&f.types, bounded, bounded_int),
        Some(Seq::Copy { capacity: Some(2) })
    );
    // The runner shallow-copies bounded sources rather than converting their elements.
    assert_eq!(sequence_conversion(&f.types, bounded_int, list_i8), None);
    assert_eq!(sequence_conversion(&f.types, bounded_int, list_float), None);
}

#[test]
fn decimal_d64_bits_bitcast_plans_require_exact_64_bit_width() {
    let mut f = Fixture::new();
    let d64 = f.sized(Primitive::Int, NumericWidth::D64);
    let b64 = f.types.bits(radix_types::BitsWidth::B64);
    let b32 = f.types.bits(radix_types::BitsWidth::B32);
    let bits4 = f.types.bits(radix_types::BitsWidth::Width(4));

    assert_eq!(
        numeric_conversion(&f.types, d64, b64).map(super::Plan::target),
        Some(Num::Bits(radix_types::BitsWidth::B64))
    );
    assert_eq!(
        numeric_conversion(&f.types, b64, d64).map(super::Plan::target),
        Some(Num::Dec(NumericWidth::D64))
    );
    let dec24_2 = NumericWidth::decimal_bits(24, 2).expect("decimal[24, 2]");
    let dec24_ty = f.sized(Primitive::Int, dec24_2);
    let bits24 = f.types.bits(radix_types::BitsWidth::Width(24));
    assert_eq!(
        numeric_conversion(&f.types, dec24_ty, bits24).map(super::Plan::target),
        Some(Num::Bits(radix_types::BitsWidth::Width(24)))
    );
    assert_eq!(
        numeric_conversion(&f.types, bits24, dec24_ty).map(super::Plan::target),
        Some(Num::Dec(dec24_2))
    );
    assert_eq!(numeric_conversion(&f.types, d64, b32), None);
    assert_eq!(numeric_conversion(&f.types, b32, d64), None);
    assert_eq!(numeric_conversion(&f.types, d64, bits4), None);
}

#[test]
fn bits_assign_into_signed_bits_slot_sign_extends() {
    let mut types = TypeTable::new();
    let bits4 = MirType::semantic(types.intern(Type::Bits(BitsWidth::Width(4))));
    let i4_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(4)));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let place = |id| MirPlace::local(MirLocalId(id));
    let operand = |id| MirOperand::Place(place(id));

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
                    ty: bits4,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: i4_ty,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: place(0),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(0xf),
                                )),
                                ty: bits4,
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: place(1),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(operand(0)),
                                ty: bits4,
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(operand(1))),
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
    let interner = Interner::new();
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
    unsafe extern "C" fn boundary(_: *const std::ffi::c_void) {}
    unsafe extern "C" fn set_tokens(
        _: *const std::ffi::c_void,
        _: *const u8,
        _: u64,
        _: *const u8,
        _: u64,
        _: *const u8,
        _: u64,
        _: *const u8,
        _: u64,
    ) {
    }
    unsafe extern "C" fn trap(_: *const std::ffi::c_void, _: *const u8, _: u64) -> ! {
        panic!("unexpected trap");
    }
    let runtime = [
        (abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (abi::CALL_ENTER.name, boundary as *const u8),
        (abi::CALL_LEAVE.name, boundary as *const u8),
        (abi::TRAP.name, trap as *const u8),
    ];
    let jit = lower_program_jit_value(&input, &runtime).expect("bits[4] -> i4 lowers");
    let mut out = [0_i64; 2];
    // SAFETY: entry returns the sign-extended i64 value without touching the null arena.
    assert_eq!(
        unsafe { (jit.value_entry())(std::ptr::null(), out.as_mut_ptr()) },
        0
    );
    assert_eq!(out, [abi::TAG_INT, -1]);
}

#[test]
fn packed_image_conversion_classifiers() {
    let mut table = TypeTable::new();
    let byte = table.bits(BitsWidth::B8);
    let bytes = table.array(byte);
    let length = table.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded = table.bounded_array(byte, length);
    let view = table.reference(radix_types::SemanticMutability::Immutable, bounded);
    let shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![length]));
    for (element, bits, signed) in [
        (
            table.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4)),
            4,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::SignedBits(5)),
            5,
            true,
        ),
        (table.bits(BitsWidth::Width(3)), 3, false),
    ] {
        let alias = table.intern(Type::Alias(radix_hir::DefId(991), element));
        let tensor = table.intern(Type::Tensor(alias, shape));
        assert_eq!(
            super::tensor_bytes_conversion(&table, tensor, bytes),
            Some(super::TensorBytes::Packed { bits, signed })
        );
        assert_eq!(
            super::bytes_tensor_conversion(&table, bytes, tensor),
            Some(super::BytesTensor::Packed { bits, signed })
        );
        assert!(super::bytes_view_tensor_conversion(&table, view, tensor).is_none());
    }
    let float = table.sized_numeric(
        Primitive::Float,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    );
    let tensor = table.intern(Type::Tensor(float, shape));
    assert!(super::tensor_bytes_conversion(&table, tensor, bytes).is_none());
    assert!(super::bytes_tensor_conversion(&table, bytes, tensor).is_none());
    let dense = table.sized_numeric(Primitive::Int, NumericWidth::U16);
    let tensor = table.intern(Type::Tensor(dense, shape));
    assert_eq!(
        super::tensor_bytes_conversion(&table, tensor, bytes),
        Some(super::TensorBytes::Dense {
            element: dense,
            bytes: 2,
            float: false,
            wide: true
        })
    );
    assert_eq!(
        super::bytes_tensor_conversion(&table, bytes, tensor),
        Some(super::BytesTensor::Dense {
            kind: abi::device::TENSOR_KIND_U16,
            wide: true
        })
    );
}

#[test]
fn packed_word_conversion_classifiers() {
    let mut table = TypeTable::new();
    let word = table.bits(BitsWidth::B32);
    let words = table.array(word);
    let byte = table.bits(BitsWidth::B8);
    let bytes = table.array(byte);
    let length = table.intern_index(radix_types::IndexExpr::Literal(4));
    let other = table.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![length]));
    for (element, bits, signed) in [
        (
            table.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(3)),
            3,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::SignedBits(63)),
            63,
            true,
        ),
    ] {
        let alias = table.intern(Type::Alias(radix_hir::DefId(992), element));
        for tensor_element in [element, alias] {
            let tensor = table.intern(Type::Tensor(tensor_element, shape));
            assert_eq!(
                super::tensor_word_list_conversion(&table, tensor, words),
                Some((bits, signed))
            );
            assert_eq!(
                super::words_tensor_conversion(&table, words, tensor),
                Some((bits, signed))
            );
        }
    }
    // A packed float has no word image, and the dense and flatten pairs stay unplanned.
    let float = table.sized_numeric(
        Primitive::Float,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    );
    let float_tensor = table.intern(Type::Tensor(float, shape));
    assert!(super::tensor_word_list_conversion(&table, float_tensor, words).is_none());
    assert!(super::words_tensor_conversion(&table, words, float_tensor).is_none());
    let bits_cell = table.bits(BitsWidth::Width(3));
    let bits_tensor = table.intern(Type::Tensor(bits_cell, shape));
    assert!(super::tensor_word_list_conversion(&table, bits_tensor, words).is_none());
    assert!(super::words_tensor_conversion(&table, words, bits_tensor).is_none());
    let dense = table.sized_numeric(Primitive::Int, NumericWidth::U16);
    let dense_tensor = table.intern(Type::Tensor(dense, shape));
    assert!(super::tensor_word_list_conversion(&table, dense_tensor, words).is_none());
    assert!(super::words_tensor_conversion(&table, words, dense_tensor).is_none());
    let element = table.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(3));
    let tensor = table.intern(Type::Tensor(element, shape));
    let tensor_alias = table.intern(Type::Alias(radix_hir::DefId(993), tensor));
    let words_alias = table.intern(Type::Alias(radix_hir::DefId(994), words));
    assert_eq!(
        super::tensor_word_list_conversion(&table, tensor_alias, words_alias),
        Some((3, false))
    );
    assert_eq!(
        super::words_tensor_conversion(&table, words_alias, tensor_alias),
        Some((3, false))
    );
    // Only a `b32` list is the word image: the byte and element-typed pairs decline.
    assert!(super::tensor_word_list_conversion(&table, tensor, bytes).is_none());
    assert!(super::words_tensor_conversion(&table, bytes, tensor).is_none());
    let element_words = table.array(element);
    assert!(super::tensor_word_list_conversion(&table, tensor, element_words).is_none());
    assert!(super::words_tensor_conversion(&table, element_words, tensor).is_none());
    // Other list-like carriers are not the interpreter's unbounded word image.
    let bounded = table.intern(Type::BoundedArray {
        element: word,
        capacity: length,
    });
    assert!(super::tensor_word_list_conversion(&table, tensor, bounded).is_none());
    assert!(super::words_tensor_conversion(&table, bounded, tensor).is_none());
    let queue = table.intern(Type::Queue(word));
    assert!(super::tensor_word_list_conversion(&table, tensor, queue).is_none());
    assert!(super::words_tensor_conversion(&table, queue, tensor).is_none());
    // The word import holds the image against literal target dimensions only.
    let unshaped = table.intern_index(radix_types::IndexExpr::Unspecified);
    let inferred_tensor = table.intern(Type::Tensor(element, unshaped));
    assert!(super::words_tensor_conversion(&table, words, inferred_tensor).is_none());
    assert_eq!(
        super::tensor_word_list_conversion(&table, inferred_tensor, words),
        Some((3, false))
    );
    let zero = table.intern_index(radix_types::IndexExpr::Literal(0));
    let zero_shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![zero]));
    let empty_tensor = table.intern(Type::Tensor(element, zero_shape));
    assert_eq!(
        super::words_tensor_conversion(&table, words, empty_tensor),
        Some((3, false))
    );
    let other_shape = table.intern_index(radix_types::IndexExpr::Tuple(vec![other]));
    let other_tensor = table.intern(Type::Tensor(element, other_shape));
    assert_eq!(
        super::tensor_word_list_conversion(&table, tensor, words),
        Some((3, false))
    );
    assert_eq!(
        super::words_tensor_conversion(&table, words, other_tensor),
        Some((3, false))
    );
}

#[test]
fn byte_decode_failure_labels_keep_wide_unit_neighbor_distinct() {
    for (mode, expected) in [
        (8, "list<b8> to text conversion failed"),
        (1, "list<b8> to ascii conversion failed"),
        (16, "bits list to text conversion failed"),
    ] {
        let super::Failure::Fault { variant, from, to } = super::decode_failure(mode) else {
            panic!("expected a conversion fault");
        };
        let trap = super::conversion_fault(variant, from, to).unwrap();
        assert_eq!(trap.text(), expected);
    }
}

#[test]
fn instans_reads_plan_epoch_counts_and_keep_other_targets_refused() {
    let mut f = Fixture::new();
    let int = f.primitive(Primitive::Int);
    let seconds = f.primitive(Primitive::Instant);
    let nanos = f.sized_instans(InstansPrecision::Nanos);
    let millis = f.sized_instans(InstansPrecision::Millis);
    let float = f.primitive(Primitive::Float);
    let boolean = f.primitive(Primitive::Bool);
    let decimal = f.sized(Primitive::Int, NumericWidth::D64);
    let wrapping = f.modular(NumericWidth::U64);
    let saturating = f.saturating(NumericWidth::I32);
    let value = f.primitive(Primitive::Value);
    // Every precision spelling reads as an epoch count at its declared unit.
    for instant in [seconds, nanos, millis] {
        let plan = numeric_conversion(&f.types, instant, int)
            .expect("an instant to bare signed read plans as an integer conversion");
        assert!(matches!(plan.source, Num::Ins(_)));
        assert!(matches!(plan.target, Num::Int(_)));
    }
    // The neighboring instant rows keep their plans.
    assert!(f.supported(int, nanos));
    assert!(f.supported(nanos, value));
    assert!(f.supported(value, nanos));
    // An instant is a tick count, not a float, bool or decimal: those scalar
    // targets keep their refusals, as do the policy words whose conversion
    // rows do not consume an instant source.
    assert!(!f.supported(nanos, float));
    assert!(!f.supported(nanos, boolean));
    assert!(!f.supported(nanos, decimal));
    assert!(!f.supported(nanos, wrapping));
    assert!(!f.supported(nanos, saturating));
}

unsafe extern "C" fn test_ins_parse(
    _arena: *const std::ffi::c_void,
    text: *const u8,
    code: i32,
) -> *const u8 {
    use radix_runtime_contract::instans::{Instans, InstansPraecisio};

    let len = unsafe { text.cast::<i64>().read() };
    let bytes = unsafe { std::slice::from_raw_parts(text.add(abi::TEXT_HEADER), len as usize) };
    let source = std::str::from_utf8(bytes).expect("the test wire is UTF-8");
    let precision = match code {
        0 => InstansPraecisio::Secunda,
        1 => InstansPraecisio::Millisecunda,
        2 => InstansPraecisio::Microsecunda,
        _ => InstansPraecisio::Nanosecunda,
    };
    let parsed = Instans::from_rfc3339(source, precision).expect("the test wire parses");
    Box::into_raw(Box::new(parsed)).cast::<u8>()
}

unsafe extern "C" fn test_ins_epoch(_arena: *const std::ffi::c_void, value: *const u8) -> i64 {
    unsafe {
        value
            .cast::<radix_runtime_contract::instans::Instans>()
            .read_unaligned()
    }
    .to_epoch_integer()
}

/// Never invoked: the pinned rows carry no conversion failure, so the fault
/// route only needs a symbol with the ABI's shape.
unsafe extern "C" fn test_conversion_fault_stub(
    _arena: *const std::ffi::c_void,
    _from: *const u8,
    _to: *const u8,
    _out_of_range: i8,
) {
}

/// An instant parsed from wire text reads back as its exact epoch count on the
/// JIT: nanoseconds, milliseconds and seconds units each match the host
/// calendar, and a pre-epoch instant reads negative.
#[test]
fn instans_to_int_reads_the_exact_epoch_count_on_jit() {
    let mut interner = Interner::new();
    for (wire, precision, code, expected) in [
        (
            "1979-05-27T07:32:00.123456789Z",
            Some(InstansPrecision::Nanos),
            3_i64,
            296_638_320_123_456_789_i64,
        ),
        (
            "1979-05-27T07:32:00.123456789Z",
            Some(InstansPrecision::Millis),
            1,
            296_638_320_123_i64,
        ),
        ("1969-12-31T23:59:59Z", None, 0, -1_i64),
        ("1960-06-01T12:00:00Z", None, 0, -302_443_200_i64),
    ] {
        let mut types = TypeTable::new();
        let text = MirType::semantic(types.primitive(Primitive::String));
        let instant = MirType::semantic(match precision {
            Some(precision) => types.intern(Type::SizedInstant(precision)),
            None => types.primitive(Primitive::Instant),
        });
        let integer = MirType::semantic(types.primitive(Primitive::Int));
        let unit = MirType::semantic(types.primitive(Primitive::Void));
        let wire = interner.intern(wire);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: instant,
                        mutable: false,
                        span: Span::default(),
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: integer,
                        mutable: false,
                        span: Span::default(),
                    },
                ],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(0))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: text,
                                        target_ty: instant,
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    args: vec![MirOperand::Constant(MirConstant::String(wire))],
                                    return_ty: instant,
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(1))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: instant,
                                        target_ty: integer,
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                    return_ty: integer,
                                },
                            },
                            span: Span::default(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: integer,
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
                abi::SET_DISPLAY_TOKENS.name,
                install_display_tokens as *const u8,
            ),
            (abi::CALL_ENTER.name, call_boundary_stub as *const u8),
            (abi::CALL_LEAVE.name, call_boundary_stub as *const u8),
            (abi::TRAP.name, trap_stub as *const u8),
            (
                abi::TRAP_CONVERSION_FAULT.name,
                test_conversion_fault_stub as *const u8,
            ),
            (abi::INS_PARSE.name, test_ins_parse as *const u8),
            (abi::INS_EPOCH.name, test_ins_epoch as *const u8),
        ];
        let jit = lower_program_jit_value(&input, &runtime)
            .expect("an instant epoch read lowers and executes on JIT");
        let mut cell = [0_i64; 2];
        // SAFETY: the program's runtime shims leak only test-local instant boxes
        // and `cell` holds the value-entry tag and payload words.
        let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(cell[0], abi::TAG_INT);
        assert_eq!(
            cell[1], expected,
            "{wire:?} at precision code {code} ↦ signed"
        );
    }
}

/// Locals of the epoch-read fixtures: the parsed instant, the narrow target,
/// and the `int` the program answers with.
fn epoch_fixture_local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: Span::default(),
    }
}

/// Parse `wire` into local 0, then convert the instant into local 1 at `width`,
/// optionally selecting the `⊥` default on failure.
fn epoch_wire_statements(
    wire: radix_lexer::Symbol,
    text: MirType,
    instant: MirType,
    target: MirType,
    recovery: Option<i64>,
) -> Vec<MirStatement> {
    let convert =
        |source_ty, target_ty, recovery: Option<MirConstant>, destination, args| MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(destination))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty,
                        target_ty,
                        params: Vec::new(),
                        recovery: recovery.map(MirOperand::Constant),
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args,
                    return_ty: target_ty,
                },
            },
            span: Span::default(),
        };
    vec![
        convert(
            text,
            instant,
            None,
            0,
            vec![MirOperand::Constant(MirConstant::String(wire))],
        ),
        convert(
            instant,
            target,
            recovery.map(MirConstant::Int),
            1,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        ),
    ]
}

/// The instant-read runtime surface the epoch fixtures need: token install, call
/// boundaries, the uncaught-fault trap, and the parse/epoch shims.
fn epoch_fixture_runtime() -> [(&'static str, *const u8); 7] {
    [
        (
            abi::SET_DISPLAY_TOKENS.name,
            install_display_tokens as *const u8,
        ),
        (abi::CALL_ENTER.name, call_boundary_stub as *const u8),
        (abi::CALL_LEAVE.name, call_boundary_stub as *const u8),
        (abi::TRAP.name, trap_stub as *const u8),
        (
            abi::TRAP_CONVERSION_FAULT.name,
            test_conversion_fault_stub as *const u8,
        ),
        (abi::INS_PARSE.name, test_ins_parse as *const u8),
        (abi::INS_EPOCH.name, test_ins_epoch as *const u8),
    ]
}

/// A program that reads `wire` as an instant, converts it to `width` with the
/// given `⊥` default, widens the result to `int` and returns it.
fn instant_epoch_narrow_program(
    wire: &str,
    width: NumericWidth,
    recovery: Option<i64>,
) -> (MirProgram, TypeTable, Interner) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let text = MirType::semantic(types.primitive(Primitive::String));
    let instant = MirType::semantic(types.primitive(Primitive::Instant));
    let target = MirType::semantic(types.sized_numeric(Primitive::Int, width));
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let wire = interner.intern(wire);
    let mut statements = epoch_wire_statements(wire, text, instant, target, recovery);
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: target,
                    target_ty: integer,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: integer,
            },
        },
        span: Span::default(),
    });
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                epoch_fixture_local(0, instant),
                epoch_fixture_local(1, target),
                epoch_fixture_local(2, integer),
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: integer,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    (program, types, interner)
}

/// Run the value-entry fixture and return its `int` payload.
fn run_instant_epoch_narrow(wire: &str, width: NumericWidth, recovery: Option<i64>) -> i64 {
    let (program, types, interner) = instant_epoch_narrow_program(wire, width, recovery);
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
    let jit = lower_program_jit_value(&input, &epoch_fixture_runtime())
        .expect("an instant to narrow-integer read lowers and executes on JIT");
    let mut cell = [0_i64; 2];
    // SAFETY: the program's runtime shims leak only test-local instant boxes and
    // `cell` holds the value-entry tag and payload words.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], abi::TAG_INT);
    cell[1]
}

/// A failable callee that reads `wire` as an instant and converts it to `width`
/// with no `⊥`, plus an entry returning `"ok"` on success or the caught
/// conversion error text on failure.
fn instant_epoch_narrow_failable_program(
    wire: &str,
    width: NumericWidth,
) -> (MirProgram, TypeTable, Interner) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let text = MirType::semantic(types.primitive(Primitive::String));
    let instant = MirType::semantic(types.primitive(Primitive::Instant));
    let target = MirType::semantic(types.sized_numeric(Primitive::Int, width));
    let wire = interner.intern(wire);
    let ok_text = interner.intern("ok");
    let callee = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            epoch_fixture_local(0, instant),
            epoch_fixture_local(1, target),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: epoch_wire_statements(wire, text, instant, target, None),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: target,
        error_ty: Some(text),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![epoch_fixture_local(0, target), epoch_fixture_local(1, text)],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: Vec::new(),
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(1)),
                        error_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                        MirConstant::String(ok_text),
                    ))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        return_ty: text,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![callee, entry],
    };
    (program, types, interner)
}

/// Run the failable fixture and return `"ok"` or the caught conversion error text.
fn run_instant_epoch_narrow_failable(wire: &str, width: NumericWidth) -> String {
    let (program, types, interner) = instant_epoch_narrow_failable_program(wire, width);
    let structs = StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(1)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &epoch_fixture_runtime())
        .expect("a failable instant to narrow-integer read lowers on JIT");
    let mut cell = [0_i64; 2];
    // SAFETY: the fixture's stubs ignore the null arena, and `cell` receives a
    // static JIT text handle whose `[len: i64][utf8...]` header stays live with `jit`.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], abi::TAG_TEXT);
    let text = cell[1] as *const u8;
    let len = unsafe { text.cast::<i64>().read() };
    let bytes = unsafe { std::slice::from_raw_parts(text.add(abi::TEXT_HEADER), len as usize) };
    std::str::from_utf8(bytes)
        .expect("conversion error text is UTF-8")
        .to_owned()
}

/// An instant reads into a narrow trapping integer through the destination's
/// bounds on the JIT: an epoch outside `i8`/`u8`/`u64` takes the `⊥` default,
/// an epoch inside them reads unchanged, and an out-of-range read with no `⊥`
/// returns the instant-to-integer conversion error instead of the raw epoch.
#[test]
fn instans_to_narrow_int_applies_destination_bounds_on_jit() {
    assert_eq!(
        run_instant_epoch_narrow("1970-01-01T00:02:08Z", NumericWidth::I8, Some(42)),
        42,
        "128 does not fit i8, so the fallback answers"
    );
    assert_eq!(
        run_instant_epoch_narrow("1969-12-31T23:57:51Z", NumericWidth::I8, Some(42)),
        42,
        "-129 does not fit i8, so the fallback answers"
    );
    assert_eq!(
        run_instant_epoch_narrow("1969-12-31T23:57:52Z", NumericWidth::I8, None),
        -128,
        "-128 fits i8 and reads unchanged without a fallback"
    );
    assert_eq!(
        run_instant_epoch_narrow("1969-12-31T23:59:59Z", NumericWidth::U8, Some(42)),
        42,
        "-1 does not fit u8, so the fallback answers"
    );
    assert_eq!(
        run_instant_epoch_narrow("1970-01-01T00:04:16Z", NumericWidth::U8, Some(42)),
        42,
        "256 does not fit u8, so the fallback answers"
    );
    assert_eq!(
        run_instant_epoch_narrow("1970-01-01T00:04:15Z", NumericWidth::U8, None),
        255,
        "255 fits u8 and reads unchanged without a fallback"
    );
    assert_eq!(
        run_instant_epoch_narrow("1969-12-31T23:59:59Z", NumericWidth::U64, Some(42)),
        42,
        "-1 does not fit u64, so the fallback answers"
    );
    assert_eq!(
        run_instant_epoch_narrow("1970-01-01T00:00:00Z", NumericWidth::U64, None),
        0,
        "0 fits u64 and reads unchanged without a fallback"
    );
    assert_eq!(
        run_instant_epoch_narrow("1970-01-01T00:02:07Z", NumericWidth::I8, None),
        127,
        "127 fits i8 and reads unchanged without a fallback"
    );
    assert_eq!(
        run_instant_epoch_narrow("1970-01-01T00:02:07Z", NumericWidth::I8, Some(42)),
        127,
        "an in-range epoch does not take the fallback"
    );
    assert_eq!(
        run_instant_epoch_narrow_failable("1970-01-01T00:02:07Z", NumericWidth::I8),
        "ok",
        "an in-range epoch succeeds without a fallback"
    );
    assert_eq!(
        run_instant_epoch_narrow_failable("1970-01-01T00:02:08Z", NumericWidth::I8),
        "instant to integer conversion out of range",
        "an out-of-range epoch with no fallback returns the conversion error"
    );
    assert_eq!(
        run_instant_epoch_narrow_failable("1969-12-31T23:59:59Z", NumericWidth::U8),
        "instant to integer conversion out of range",
        "a negative epoch with no u8 fallback returns the conversion error"
    );
    assert_eq!(
        run_instant_epoch_narrow_failable("1969-12-31T23:59:59Z", NumericWidth::U64),
        "instant to integer conversion out of range",
        "a negative epoch with no u64 fallback returns the conversion error"
    );
}

#[path = "packed_narrowing_regression_test.rs"]
mod packed_narrowing_regression_test;

#[test]
fn conversion_status_cases_preserve_range_and_site_labels() {
    use radix_runtime_contract::trap::ConversionTrap;
    let expected = [
        ConversionTrap::out_of_range("textus", "numerus"),
        ConversionTrap::failed("textus", "fractus"),
        ConversionTrap::out_of_range("decimal", "numerus"),
        ConversionTrap::failed("decimal", "numerus"),
        ConversionTrap::out_of_range("numerus", "numerus"),
        ConversionTrap::out_of_range("fractus", "numerus"),
    ];
    assert_eq!(ConversionTrap::SPECIAL_STATUSES, 2..=7);
    for (status, expected) in ConversionTrap::SPECIAL_STATUSES.zip(expected) {
        assert_eq!(ConversionTrap::from_status(status), expected);
    }
    for status in [1, -1, 8] {
        assert_eq!(
            ConversionTrap::from_status(status),
            ConversionTrap::failed("textus", "numerus")
        );
    }
}

#[test]
fn bf16_bitcast_round_trips_patterns_and_values() {
    extern "C" fn param_float_to_bits_stub(
        _arena: *const std::ffi::c_void,
        value: f64,
        packed_fmt: i32,
    ) -> i64 {
        let raw = packed_fmt.cast_unsigned();
        let signed = ((raw >> 16) & 1) != 0;
        let exp = ((raw >> 8) & 0xFF) as u8;
        let mant = (raw & 0xFF) as u8;
        radix_types::FloatFormat::new(signed, exp, mant)
            .map_or(value.to_bits(), |fmt| fmt.encode_f64(value))
            .cast_signed()
    }
    extern "C" fn param_float_from_bits_stub(
        _arena: *const std::ffi::c_void,
        pattern: i64,
        packed_fmt: i32,
    ) -> f64 {
        let raw = packed_fmt.cast_unsigned();
        let signed = ((raw >> 16) & 1) != 0;
        let exp = ((raw >> 8) & 0xFF) as u8;
        let mant = (raw & 0xFF) as u8;
        radix_types::FloatFormat::new(signed, exp, mant).map_or_else(
            || f64::from_bits(pattern.cast_unsigned()),
            |fmt| fmt.decode_to_f64(pattern.cast_unsigned()),
        )
    }
    unsafe extern "C" fn boundary(_: *const std::ffi::c_void) {}
    unsafe extern "C" fn set_tokens(
        _: *const std::ffi::c_void,
        _: *const u8,
        _: u64,
        _: *const u8,
        _: u64,
        _: *const u8,
        _: u64,
        _: *const u8,
        _: u64,
    ) {
    }
    unsafe extern "C" fn trap(_: *const std::ffi::c_void, _: *const u8, _: u64) -> ! {
        panic!("unexpected trap");
    }

    let runtime = [
        (abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (abi::CALL_ENTER.name, boundary as *const u8),
        (abi::CALL_LEAVE.name, boundary as *const u8),
        (abi::TRAP.name, trap as *const u8),
        (
            abi::PARAM_FLOAT_TO_BITS.name,
            param_float_to_bits_stub as *const u8,
        ),
        (
            abi::PARAM_FLOAT_FROM_BITS.name,
            param_float_from_bits_stub as *const u8,
        ),
    ];

    let mut types = TypeTable::new();
    let u16_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U16));
    let b16_ty = MirType::semantic(types.bits(BitsWidth::B16));
    let bf16_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::BF16));
    let interner = Interner::new();
    let structs = StructMeta::default();
    let tokens = ["true", "false", "none", "tuple"].map(str::to_owned);

    let convert = |dest, source_ty, target_ty, arg| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![arg],
                return_ty: target_ty,
            },
        },
        span: Span::default(),
    };
    let local = |id, ty| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: Span::default(),
    };
    let local_op = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));

    let cases: &[(u16, u64)] = &[
        (0x0000, 0.0_f64.to_bits()),
        (0x8000, (-0.0_f64).to_bits()),
        (0x0001, f64::from(f32::from_bits(0x0001_0000)).to_bits()),
        (0x3F80, 1.0_f64.to_bits()),
        (0x3FC0, 1.5_f64.to_bits()),
        (0x4000, 2.0_f64.to_bits()),
        (0x7F80, f64::INFINITY.to_bits()),
        (0xFF80, f64::NEG_INFINITY.to_bits()),
        (0x7FC0, (0x7FF_u64 << 52) | (0x40_u64 << 45)),
        (0x7F81, (0x7FF_u64 << 52) | (0x01_u64 << 45)),
        (0xFF81, (1_u64 << 63) | (0x7FF_u64 << 52) | (0x01_u64 << 45)),
    ];

    for &(pattern, expected_f64_bits) in cases {
        // (u16 ↦ b16) ↦ bf16
        let to_bf16 = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![local(0, b16_ty), local(1, bf16_ty)],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        convert(
                            0,
                            u16_ty,
                            b16_ty,
                            MirOperand::Constant(MirConstant::Int(i64::from(pattern))),
                        ),
                        convert(1, b16_ty, bf16_ty, local_op(0)),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(local_op(1))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: bf16_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let input = ProgramInput {
            structs: &structs,
            program: &to_bf16,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: tokens.clone(),
            cli_help: None,
            device: None,
        };
        let jit = lower_program_jit_value(&input, &runtime)
            .expect("(u16 -> b16) -> bf16 lowers on CLIF JIT");
        let mut out = [0_i64; 2];
        // SAFETY: fixture does not touch the null arena and returns a boxed float value.
        assert_eq!(
            unsafe { (jit.value_entry())(std::ptr::null(), out.as_mut_ptr()) },
            0
        );
        assert_eq!(out[0], abi::TAG_FLOAT32, "pattern {pattern:#06x}");
        assert_eq!(
            out[1].cast_unsigned(),
            expected_f64_bits,
            "(u16 -> b16) -> bf16 for pattern {pattern:#06x}"
        );

        // (bf16 ↦ b16) ↦ u16
        let to_u16 = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    local(0, b16_ty),
                    local(1, bf16_ty),
                    local(2, b16_ty),
                    local(3, u16_ty),
                ],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        convert(
                            0,
                            u16_ty,
                            b16_ty,
                            MirOperand::Constant(MirConstant::Int(i64::from(pattern))),
                        ),
                        convert(1, b16_ty, bf16_ty, local_op(0)),
                        convert(2, bf16_ty, b16_ty, local_op(1)),
                        convert(3, b16_ty, u16_ty, local_op(2)),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(local_op(3))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: u16_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let input = ProgramInput {
            structs: &structs,
            program: &to_u16,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: tokens.clone(),
            cli_help: None,
            device: None,
        };
        let jit = lower_program_jit_value(&input, &runtime)
            .expect("(bf16 -> b16) -> u16 lowers on CLIF JIT");
        let mut out = [0_i64; 2];
        // SAFETY: fixture does not touch the null arena and returns a boxed integer value.
        assert_eq!(
            unsafe { (jit.value_entry())(std::ptr::null(), out.as_mut_ptr()) },
            0
        );
        assert_eq!(out[0], abi::TAG_INT, "pattern {pattern:#06x}");
        assert_eq!(
            out[1],
            i64::from(pattern),
            "bf16 -> b16 -> u16 round-trip for pattern {pattern:#06x}"
        );
    }
}
