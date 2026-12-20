//! inf track U4: the `Magnus` MIR carrier — the appended constant and scalar
//! layout (append-only serde indices), the layout facts, constant typing and
//! validation, and the dump (inf-delivery rulings 34, 44, 46).

use crate::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLayoutKind, MirLayoutTable,
    MirOperand, MirProgram, MirScalarLayout, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, validate_program,
};
use radix_lexer::Span;
use radix_types::{NumericWidth, Primitive, TypeTable};

const TWO_64: &str = "18446744073709551616";

fn returning(ty: MirType, constant: MirConstant) -> MirProgram {
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(constant))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    });
    program
}

fn validate(program: &MirProgram, types: &TypeTable) -> Result<(), Vec<String>> {
    let context = MirValidationContext::new(types);
    validate_program(program, &context)
        .map_err(|errors| errors.into_iter().map(|error| error.message).collect())
}

#[test]
fn a_magnus_constant_round_trips_through_json() {
    // (The positional postcard indices are pinned in `radix-mir-fmir`.)
    let constant = MirConstant::Magnus(format!("-{TWO_64}"));
    let json = serde_json::to_string(&constant).expect("json");
    assert_eq!(
        serde_json::from_str::<MirConstant>(&json).expect("decode"),
        constant
    );
    assert!(json.contains("Magnus"), "{json}");
}

#[test]
fn inf_resolves_to_the_unsized_magnus_scalar_layout() {
    let mut types = TypeTable::new();
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let float_inf = types.sized_numeric(Primitive::Float, NumericWidth::Inf);
    let table = MirLayoutTable::from_types(&types);
    let layout = table
        .layout_for_type(MirType::semantic(inf))
        .expect("inf has a layout");
    assert_eq!(layout.kind, MirLayoutKind::Scalar(MirScalarLayout::Magnus));
    assert_eq!(layout.size_bits, None, "a heap bignum has no fixed size");
    assert_eq!(layout.align_bits, None);
    let scalar = MirScalarLayout::Magnus;
    assert_eq!(scalar.spelling(), "magnus");
    assert!(!scalar.is_integer() && !scalar.is_float());
    assert!(!scalar.is_signed_integer() && !scalar.is_unsigned_integer());
    assert_eq!(scalar.integer_bits(), None);
    assert!(!MirScalarLayout::U64.represents_integer(scalar));
    assert!(!scalar.represents_integer(MirScalarLayout::U8));
    // A bounded width keeps its fixed scalar, and `float<inf>` is not a type.
    let layout = table
        .layout_for_type(MirType::semantic(u8_ty))
        .expect("u8 layout");
    assert_eq!(layout.kind, MirLayoutKind::Scalar(MirScalarLayout::U8));
    assert!(table.layout_for_type(MirType::semantic(float_inf)).is_err());
}

#[test]
fn a_magnus_constant_types_as_inf_and_validates_only_into_inf() {
    let mut types = TypeTable::new();
    let inf = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let constant = MirConstant::Magnus(TWO_64.to_owned());

    validate(&returning(inf, constant.clone()), &types).expect("a bignum constant fits inf");
    validate(&returning(inf, MirConstant::Int(-5)), &types).expect("a small constant fits inf");
    validate(&returning(inf, MirConstant::UInt(u64::MAX)), &types).expect("u64::MAX fits inf");

    for bounded in [u64_ty, int] {
        let errors = validate(&returning(bounded, constant.clone()), &types)
            .expect_err("a bignum constant fits no bounded integer");
        assert_ne!(errors, [] as [std::string::String; 0]);
    }
}

#[test]
fn constant_ty_reads_the_interned_inf_type() {
    let mut types = TypeTable::new();
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let program = MirProgram::new();
    let index = program.function_index();
    let ty = crate::ty::constant_ty_with_index(
        &MirConstant::Magnus(TWO_64.to_owned()),
        &types,
        &program,
        &index,
    )
    .expect("constant type");
    assert_eq!(ty.semantic_id(), inf);
    // Without an interned `inf` the hand-built fallback is a plain integer.
    let bare = TypeTable::new();
    let ty = crate::ty::constant_ty_with_index(
        &MirConstant::Magnus(TWO_64.to_owned()),
        &bare,
        &program,
        &index,
    )
    .expect("constant type");
    assert_eq!(ty.semantic_id(), bare.primitive(Primitive::Int));
}

#[test]
fn the_dump_spells_the_bignum_constant() {
    let mut types = TypeTable::new();
    let inf = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
    let program = returning(inf, MirConstant::Magnus(TWO_64.to_owned()));
    let dump = crate::dump::dump_program(&program);
    assert!(dump.contains(&format!("const magnus {TWO_64}")), "{dump}");
}

#[test]
fn malformed_decimal_constants_are_rejected_without_d64_or_int_fallback() {
    let mut types = TypeTable::new();
    let dec32_2_width = NumericWidth::decimal_bits(32, 2).expect("decimal[32, 2]");
    let dec32_2 = types.sized_numeric(Primitive::Int, dec32_2_width);
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let program = MirProgram::new();
    let index = program.function_index();

    // Valid constant matches its interned decimal type.
    let valid = MirConstant::Decimal {
        carrier: 125,
        bits: 32,
        scale: 2,
    };
    let ty = crate::ty::constant_ty_with_index(&valid, &types, &program, &index)
        .expect("valid decimal constant types");
    assert_eq!(ty.semantic_id(), dec32_2);

    // Invalid (W, S) formats fail instead of falling back to d64.
    for invalid in [
        MirConstant::Decimal {
            carrier: 1,
            bits: 8,
            scale: 3,
        },
        MirConstant::Decimal {
            carrier: 0,
            bits: 1,
            scale: 0,
        },
        MirConstant::Decimal {
            carrier: 200,
            bits: 8,
            scale: 2,
        },
    ] {
        assert!(
            crate::ty::constant_ty_with_index(&invalid, &types, &program, &index).is_err(),
            "malformed decimal constant {invalid:?} must not fall back to d64"
        );
        let errors = validate(&returning(MirType::semantic(d64), invalid.clone()), &types)
            .expect_err("MIR validation must reject malformed decimal constant");
        assert!(!errors.is_empty());
    }

    // Missing interned decimal type fails instead of substituting Primitive::Int.
    let bare = TypeTable::new();
    assert!(
        crate::ty::constant_ty_with_index(&valid, &bare, &program, &index).is_err(),
        "missing interned decimal type must not substitute Primitive::Int"
    );
    let bare_errors = validate(
        &returning(MirType::semantic(bare.primitive(Primitive::Int)), valid),
        &bare,
    )
    .expect_err("MIR validation must reject decimal constant missing its interned type");
    assert!(!bare_errors.is_empty());
}
