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
    let error = lower_program(&input).expect_err("uppercase on int must decline");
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
