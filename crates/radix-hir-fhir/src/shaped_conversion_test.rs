//! Shaped arrow carriage is structural: wire admission does not imply executable HIR.

use crate::test_support::stub_artifact;
use crate::{HirArtifact, SCHEMA_VERSION, decode, decode_sexp, encode, encode_sexp};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind as Kind, HirId, HirLiteral, HirShapedConversion,
    HirShapedConversionAssign,
};
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, Primitive, TypeId, TypeTable, USER_DEF_ID_BASE};

fn unit() -> HirArtifact {
    let literal = |id| {
        Box::new(HirExpression {
            id: HirId(id),
            kind: Kind::Literal(HirLiteral::Int(u64::from(id))),
            ty: None,
            span: Span::new(id, id + 1),
        })
    };
    let mut unit = stub_artifact();
    // The text codec requires a definition in the user band, not the stub's zero sentinel.
    let def = DefId(USER_DEF_ID_BASE + 1);
    unit.hir.items[0].def_id = def;
    unit.kernel_eligibility.functions[0].0 = def;
    let conversion = HirExpression {
        id: HirId(2),
        ty: None,
        span: Span::new(12, 40),
        kind: Kind::ShapedConversion(HirShapedConversion {
            target_element: TypeTable::new().primitive(Primitive::Float),
            operator_span: Span::new(14, 17),
            source: literal(3),
            params: vec![Symbol(1)],
            recovery: Some(literal(4)),
            span: Span::new(12, 40),
        }),
    };
    let assignment = HirExpression {
        id: HirId(1),
        ty: None,
        span: Span::new(0, 55),
        kind: Kind::ShapedConversionAssign(HirShapedConversionAssign {
            target: literal(5),
            source: Box::new(conversion),
            params: vec![Symbol(1)],
            recovery: Some(literal(6)),
            operator_span: Span::new(6, 9),
            span: Span::new(0, 55),
        }),
    };
    unit.hir.entry = Some(HirBlock::simple(
        Vec::new(),
        Some(Box::new(assignment)),
        Span::new(0, 55),
    ));
    unit
}

#[test]
fn shaped_conversion_round_trips_with_glyphs_and_tails_in_each_codec() {
    const { assert!(SCHEMA_VERSION >= 151) };
    let unit = unit();
    let postcard = decode(&encode(&unit).unwrap()).unwrap();
    let text = decode_sexp(&encode_sexp(&unit).unwrap()).unwrap();
    let msgpack =
        crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&unit).unwrap()).unwrap();
    for decoded in [postcard, text, msgpack] {
        assert_eq!(decoded.schema_version, SCHEMA_VERSION);
        assert_eq!(decoded.hir.entry, unit.hir.entry);
    }
}

#[test]
fn shaped_conversion_validation_checks_carried_type_symbols_and_children() {
    for fault in 0..5 {
        let mut unit = unit();
        let expr = unit.hir.entry.as_mut().unwrap().expr.as_mut().unwrap();
        let Kind::ShapedConversionAssign(assignment) = &mut expr.kind else {
            unreachable!();
        };
        let Kind::ShapedConversion(conversion) = &mut assignment.source.kind else {
            unreachable!();
        };
        match fault {
            0 => conversion.target_element = TypeId(u32::MAX),
            1 => assignment.params[0] = Symbol(u32::MAX),
            2 => conversion.params[0] = Symbol(u32::MAX),
            3 => assignment.target.kind = Kind::Path(DefId(u32::MAX)),
            _ => conversion.recovery.as_mut().unwrap().kind = Kind::Path(DefId(u32::MAX)),
        }
        assert!(decode(&encode(&unit).unwrap()).is_err(), "fault {fault}");
    }
}
