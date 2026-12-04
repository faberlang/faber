//! Byte-view conversion sources: the unpeeled `ref list<b8, size N>` identity the
//! CLIF planner selects its zero-copy helpers from, and the payload carrier an
//! ordinary byte reference converts off.

use super::*;

/// A checked byte view keeps its reference identity in `conversion.source_ty`.
///
/// Peeling the marker would hand the CLIF planner the owned payload type, whose
/// plans copy the window into an owned byte list first. Only an operand that
/// actually carries the view (the slice call's result, a view-typed slot) keeps it.
#[test]
fn byte_view_conversion_source_keeps_the_view_reference_type() {
    let mut types = TypeTable::new();
    let byte = types.bits(radix_types::BitsWidth::B8);
    let size = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded = types.bounded_array(byte, size);
    let view = types.reference(radix_types::SemanticMutability::Immutable, bounded);
    let numerus = types.primitive(Primitive::Int);
    let mut builder = FunctionBuilder::new(&types);
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Error, ty: Some(view), span: Span::default() };
    let temp = builder.push_temp(MirType::semantic(view), Span::default());
    let operand = MirOperand::Temp(temp);

    assert_eq!(
        builder.lowered_conversio_source_ty(&source, &operand, bounded, numerus),
        MirType::semantic(view),
        "a byte-view source must keep the reference, not its owned payload"
    );
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

/// An ordinary byte reference converts off the payload its operand carries.
///
/// A `ref list<b8, size N>` binding whose slot stores the peeled payload (an
/// ordinary reference read) must not claim the view identity: the CLIF view plans
/// refuse a non-view operand, and MIR validation would report a source mismatch.
#[test]
fn ordinary_byte_reference_conversion_source_matches_its_payload_carrier() {
    let mut types = TypeTable::new();
    let byte = types.bits(radix_types::BitsWidth::B8);
    let size = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded = types.bounded_array(byte, size);
    let view = types.reference(radix_types::SemanticMutability::Immutable, bounded);
    let numerus = types.primitive(Primitive::Int);
    let mut builder = FunctionBuilder::new(&types);
    let source = HirExpression { id: HirId(2), kind: HirExpressionKind::Error, ty: Some(view), span: Span::default() };
    let temp = builder.push_temp(MirType::semantic(bounded), Span::default());
    let operand = MirOperand::Temp(temp);

    assert_eq!(
        builder.lowered_conversio_source_ty(&source, &operand, bounded, numerus),
        MirType::semantic(bounded),
        "an ordinary byte reference converts off its payload carrier, not the view"
    );
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

/// An owned byte buffer and a mutable reference keep the peeled payload path.
#[test]
fn owned_and_mutable_byte_sources_keep_the_payload_type() {
    let mut types = TypeTable::new();
    let byte = types.bits(radix_types::BitsWidth::B8);
    let size = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded = types.bounded_array(byte, size);
    let mutable = types.reference(radix_types::SemanticMutability::Mutable, bounded);
    let numerus = types.primitive(Primitive::Int);
    let mut builder = FunctionBuilder::new(&types);
    let operand = MirOperand::Constant(MirConstant::Int(0));

    for source_ty in [bounded, mutable] {
        let source =
            HirExpression { id: HirId(3), kind: HirExpressionKind::Error, ty: Some(source_ty), span: Span::default() };
        assert_eq!(
            builder.lowered_conversio_source_ty(&source, &operand, bounded, numerus),
            MirType::semantic(bounded),
            "only a read-only bounded byte reference keeps the view identity"
        );
    }
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}
