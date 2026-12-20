use crate::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLayoutKind, MirLayoutTable,
    MirOperand, MirProgram, MirScalarLayout, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, validate_program,
};
use radix_lexer::Span;
use radix_types::{IndexExpr, Primitive, Type, TypeTable};

fn returning(ty: MirType, numerator: &str, denominator: &str) -> MirProgram {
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
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                    MirConstant::Rational {
                        numerator: numerator.into(),
                        denominator: denominator.into(),
                    },
                ))),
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

#[test]
fn rational_validation_and_dump() {
    let mut types = TypeTable::new();
    let rational = types.rational();
    let float = types.primitive(Primitive::Float);
    let table = MirLayoutTable::from_types(&types);
    let row = table.layout_for_type(MirType::semantic(rational)).unwrap();
    assert_eq!(row.kind, MirLayoutKind::Scalar(MirScalarLayout::Rational));
    assert_eq!((row.size_bits, row.align_bits), (None, None));
    assert_eq!(MirScalarLayout::Rational.spelling(), "rational");
    let check =
        |ty, n, d| validate_program(&returning(ty, n, d), &MirValidationContext::new(&types));
    let large = "-184467440737095516160000000000000000001";
    assert!(check(MirType::semantic(rational), large, "2").is_ok());
    assert!(
        check(
            MirType::semantic(rational),
            "184467440737095516160000000000000000001",
            "184467440737095516160000000000000000000"
        )
        .is_ok()
    );
    assert!(check(MirType::semantic(float), large, "2").is_err());
    let wrong = table.layout_id_for_semantic_type(float).unwrap();
    assert!(check(MirType::with_layout(rational, wrong), "1", "2").is_err());
    for (n, d) in [
        ("2", "4"),
        ("0", "2"),
        ("1", "0"),
        ("1", "-2"),
        ("-0", "1"),
        ("+1", "2"),
        ("01", "2"),
        ("1", "02"),
        ("x", "1"),
        ("", "1"),
    ] {
        assert!(check(MirType::semantic(rational), n, d).is_err(), "{n}/{d}");
    }
    assert!(check(MirType::semantic(rational), "0", "1").is_ok());
    let dump = crate::dump::dump_program(&returning(MirType::semantic(rational), large, "2"));
    assert!(
        dump.contains(&format!("const rational {large}/2")),
        "{dump}"
    );
}

#[test]
fn rational_device_layouts_are_named_refusals() {
    let mut types = TypeTable::new();
    let rational = types.rational();
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
    let vector = types.intern(Type::Vector(rational, dim));
    let matrix = types.intern(Type::Matrix(rational, shape));
    let tensor = types.tensor_with_shape(rational, shape);
    let layouts = MirLayoutTable::from_types(&types);
    for ty in [vector, matrix, tensor] {
        let error = layouts.layout_for_type(MirType::semantic(ty)).unwrap_err();
        assert_eq!(
            error.args,
            vec![("reason", "rational_device_unsupported".to_owned())]
        );
    }
}

#[test]
fn rational_switch_case_is_checked_at_validated_ingestion() {
    let mut types = TypeTable::new();
    let rational = types.rational();
    let mut program = returning(MirType::semantic(rational), "1", "2");
    let bad = MirConstant::Rational {
        numerator: "2".into(),
        denominator: "4".into(),
    };
    program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Switch {
        value: MirOperand::Constant(MirConstant::Int(0)),
        cases: vec![crate::MirSwitchCase {
            value: bad,
            target: MirBlockId(0),
        }],
        default: MirBlockId(0),
    };
    let text = crate::sexp::serde_codec::encode_document(&program).unwrap();
    let error =
        crate::sexp::serde_codec::decode_validated(&text, MirValidationContext::new(&types))
            .unwrap_err();
    assert!(format!("{error:?}").contains("invalid canonical rational constant"));
}
