//! Guard: a MIR-lowering refusal says in its issue whether it is a designed gap.

use super::*;
use radix_lexer::Span;

/// `not_yet` and `impossible` refuse the same form but must not share an issue:
/// only the not-yet form ends in `_not_yet`, and it ends with exactly one suffix.
#[test]
fn lowering_issue_suffix_follows_the_refusal_class() {
    let span = Span::default();
    let rows = [
        "test form",
        "a form with punctuation: dots and spaces",
        "a form with an already_trailing_underscore_",
    ];
    for what in rows {
        let not_yet = MirError::not_yet(span, what);
        let impossible = MirError::impossible(span, what);
        assert!(
            not_yet.issue.ends_with("_not_yet"),
            "not_yet({what}) issue must end in _not_yet: {}",
            not_yet.issue
        );
        assert!(
            !impossible.issue.ends_with("_not_yet"),
            "impossible({what}) issue must not end in _not_yet: {}",
            impossible.issue
        );
        assert_eq!(
            format!("{}_not_yet", impossible.issue),
            not_yet.issue,
            "the not-yet issue is the impossible issue plus one suffix ({what})"
        );
        assert_eq!(not_yet.span, impossible.span);
    }
}

#[test]
fn reduction_prelude_is_refused_before_visiting_source() {
    use super::expr::HirExpressionLoweringVisitor;
    use radix_hir::{HirId, HirReductionOp, HirStatement, HirStatementKind};
    use radix_lexer::Symbol;

    let types = TypeTable::new();
    let span = Span::default();
    // A raw binder with an empty prelude is half-shaped: the ordinary gate refuses it
    // by name before specialization reads the node. A nonempty prelude is well-shaped
    // conversion metadata (the primary raw binder rides along when the primary binder
    // is the converted one), so the gate lets it through and the downstream gates own
    // its refusals: no term body refuses before the source, a carried body reaches
    // the reduction lowering itself (whose own gaps are not this refusal).
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: None, span };
    for body in [None, Some(HirBlock::default())] {
        let reduction = HirExpression {
            id: HirId(2),
            ty: None,
            span,
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(source.clone()),
                lockstep: vec![],
                coordinates: vec![],
                walk_coordinates: vec![],
                group: None,
                filum: false,
                binding: None,
                filter: None,
                body: body.clone(),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: Some((radix_hir::DefId(4), Symbol(7))),
            },
        };
        let mut builder = FunctionBuilder::new(&types);
        assert!(builder.lower_expr_value(&reduction).is_none());
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(
            builder.errors[0].issue,
            "unsupported_mir_lowering_reduction_binder_conversion_prelude_not_yet"
        );
        assert_eq!(builder.errors[0].span, span);
    }
    // A nonempty prelude without a term body refuses at the conversion gate, still
    // before the source is read.
    let reduction = HirExpression {
        id: HirId(2),
        ty: None,
        span,
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source.clone()),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: false,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: vec![HirStatement { id: HirId(3), kind: HirStatementKind::Pass, span }],
            raw_binding: None,
        },
    };
    let mut builder = FunctionBuilder::new(&types);
    assert!(builder.lower_expr_value(&reduction).is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_reduction_binder_conversion_without_a_term_body"
    );
    assert_eq!(builder.errors[0].span, span);
    // A nonempty prelude with a term body passes the conversion gates and reaches
    // the reduction lowering: its diagnostic is a different reduction gap, never
    // the carried-field refusal.
    let reduction = HirExpression {
        id: HirId(2),
        ty: None,
        span,
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source.clone()),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: false,
            binding: None,
            filter: None,
            body: Some(HirBlock::default()),
            identity: None,
            mutable: false,
            prelude: vec![HirStatement { id: HirId(3), kind: HirStatementKind::Pass, span }],
            raw_binding: None,
        },
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.lower_expr_value(&reduction);
    assert!(
        builder
            .errors
            .iter()
            .all(|error| error.issue != "unsupported_mir_lowering_reduction_binder_conversion_prelude_not_yet"),
        "a well-shaped prelude must not meet the carried-field refusal: {:?}",
        builder.errors
    );
    // The empty control reaches the reduction lowering: no refusal for the
    // carried fields, so any diagnostic is a different reduction gap.
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: None, span };
    let reduction = HirExpression {
        id: HirId(2),
        ty: None,
        span,
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: false,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.lower_expr_value(&reduction);
    assert!(
        builder
            .errors
            .iter()
            .all(|error| error.issue != "unsupported_mir_lowering_reduction_binder_conversion_prelude_not_yet"),
        "an empty prelude and no raw binding must not meet the carried-field refusal: {:?}",
        builder.errors
    );
}

#[test]
fn parameterized_reduction_is_refused_before_visiting_source() {
    use super::expr::HirExpressionLoweringVisitor;
    use radix_hir::{HirId, HirReductionOp};
    use radix_lexer::Symbol;

    let types = TypeTable::new();
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: None, span };
    let mut reduction = HirExpression {
        id: HirId(2),
        ty: None,
        span,
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Param(Symbol(7)),
            source: Box::new(source),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: false,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: vec![],
            raw_binding: None,
        },
    };
    let mut builder = FunctionBuilder::new(&types);
    assert!(builder.lower_expr_value(&reduction).is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_parameterized_reduction_operator_not_yet"
    );

    let HirExpressionKind::Reduction { op, .. } = &mut reduction.kind else {
        panic!()
    };
    *op = HirReductionOp::Sum;
    let mut concrete = FunctionBuilder::new(&types);
    concrete.lower_expr_value(&reduction);
    assert!(
        concrete
            .errors
            .iter()
            .all(|error| error.issue != "unsupported_mir_lowering_parameterized_reduction_operator_not_yet")
    );
}

#[test]
fn attention_source_op_is_refused_but_softmax_is_not() {
    let span = Span::default();
    let error = runtime::unsupported_source_collection_op(MirCollectionOp::TensorBatchedAttention, span)
        .expect("source attention must not emit the fused operation");
    assert_eq!(error.issue, "unsupported_mir_lowering_source_tensor_attention_lowering_not_yet");
    assert_eq!(error.span, span);
    assert!(runtime::unsupported_source_collection_op(MirCollectionOp::TensorSoftmax, span).is_none());
}

#[test]
fn forwarded_attention_policy_is_refused_by_name() {
    let span = Span::default();
    let error = runtime::forwarded_attention_policy_error(span, "Mask");
    assert_eq!(error.span, span);
    assert_eq!(
        error.issue,
        "unsupported_mir_lowering_forwarded_attention_mask_policy_mask_is_not_specialized_yet_not_yet"
    );
}

#[test]
fn parameterized_sort_and_scan_are_refused_by_name() {
    use super::expr::HirExpressionLoweringVisitor;
    use radix_hir::{HirBlock, HirId, HirReductionOp, HirScanTotal, HirSortDirection, HirSortSource};
    use radix_lexer::Symbol;

    let types = TypeTable::new();
    let span = Span::default();
    let literal =
        || HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: None, span };

    let sort = HirExpression {
        id: HirId(2),
        ty: None,
        span,
        kind: HirExpressionKind::Sort {
            direction: HirSortDirection::Param(Symbol(7)),
            source_mode: HirSortSource::Values,
            source: Box::new(literal()),
            binding: None,
            body: None,
            mutable: false,
        },
    };
    let mut sort_builder = FunctionBuilder::new(&types);
    assert!(sort_builder.lower_expr_value(&sort).is_none());
    assert_eq!(sort_builder.errors.len(), 1);
    assert_eq!(
        sort_builder.errors[0].issue,
        "unsupported_mir_lowering_parameterized_sort_direction_not_yet"
    );

    let scan = HirExpression {
        id: HirId(3),
        ty: None,
        span,
        kind: HirExpressionKind::Scan {
            op: HirReductionOp::Param(Symbol(8)),
            total: HirScanTotal::Inclusive,
            source: Box::new(literal()),
            coordinates: vec![],
            group: None,
            group_domain: None,
            order: HirSortDirection::Ascending,
            binding: (radix_hir::DefId(0), Symbol(8)),
            body: HirBlock {
                discipline: Default::default(),
                statements: vec![],
                expr: None,
                span,
                breakable: None,
                end: None,
            },
        },
    };
    let mut scan_builder = FunctionBuilder::new(&types);
    assert!(scan_builder.lower_expr_value(&scan).is_none());
    assert_eq!(scan_builder.errors.len(), 1);
    assert_eq!(
        scan_builder.errors[0].issue,
        "unsupported_mir_lowering_scan_operator_unsupported_not_yet"
    );
}
