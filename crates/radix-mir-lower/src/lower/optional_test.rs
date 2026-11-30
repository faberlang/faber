//! `vel` short-circuit coalesce lowering pins.

use super::*;
use radix_hir::HirId;

#[test]
fn coalesce_short_circuit_records_missing_type_for_projected_lhs() {
    // A projected place (a `Field` load) with no analyzed type must record
    // `missing_type` when the short-circuit coalesce captures the place into a
    // temp, instead of silently bailing before any diagnostic.
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.storage.locals.push(MirLocalDecl {
        id: MirLocalId(0),
        name: Some(Symbol(5)),
        ty: MirType::semantic(numerus),
        mutable: false,
        span: Span::default(),
    });
    builder
        .bindings
        .insert(DefId(71), LocalBinding { local: MirLocalId(0), ty: MirType::semantic(numerus) });
    let object = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(71)),
        ty: Some(numerus),
        span: Span::default(),
    };
    let lhs = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Field(Box::new(object), Symbol(6)),
        ty: None,
        span: Span::default(),
    };
    let rhs = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        ty: Some(numerus),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Binary(HirBinOp::Coalesce, Box::new(lhs.clone()), Box::new(rhs.clone())),
        ty: Some(numerus),
        span: Span::default(),
    };
    assert!(
        builder
            .lower_coalesce_short_circuit(&lhs, &rhs, &expr)
            .is_none()
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(builder.errors[0].issue, "missing_type_information_for_mir_lowering_expression");
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    assert!(builder.blocks[entry.0 as usize].terminator.is_none());
}
