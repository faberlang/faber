use super::*;
use radix_hir::{DefId, HirExpressionKind, HirId, HirLiteral, HirStatement, HirStatementKind};
use radix_lexer::Symbol;
use radix_mir::{MirDeviceBlockOp, MirIntrinsic, MirRuntimeCall, MirStatementKind};
use radix_types::{Primitive, TypeTable};

#[test]
fn handler_union_accepts_members_and_union_but_refuses_nonmember() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let other = types.primitive(Primitive::Bool);
    let union = types.intern(Type::Union(vec![text, number]));
    let alias = types.intern(Type::Alias(radix_hir::DefId(42), union));
    let mut builder = FunctionBuilder::new(&types);
    let span = Span::default();
    let block = builder.fresh_block(span);
    let handler = HandlerContext {
        error_place: MirPlace::temp(builder.push_temp(MirType::semantic(union), span)),
        error_ty: MirType::semantic(union),
        error_block: block,
        resource_locals: Vec::new(),
        resource_temps: Vec::new(),
        depth: 1,
    };
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(union), span));
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(alias), span));
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(text), span));
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(number), span));
    assert!(!builder.handler_accepts_error(&handler, MirType::semantic(other), span));
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_throw_into_a_union_handler_requires_a_union_member"
    );
}

#[test]
fn handler_single_type_accepts_its_payload() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let mut builder = FunctionBuilder::new(&types);
    let span = Span::default();
    let block = builder.fresh_block(span);
    let handler = HandlerContext {
        error_place: MirPlace::temp(builder.push_temp(MirType::semantic(text), span)),
        error_ty: MirType::semantic(text),
        error_block: block,
        resource_locals: Vec::new(),
        resource_temps: Vec::new(),
        depth: 1,
    };
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(text), span));
    assert!(builder.errors.is_empty());
}

/// A catch the CFG can never enter is sealed, not lowered into blocks nothing reaches.
///
/// The handler is entered by a lexical error edge or by a device-block marker. An empty body
/// produces neither, so the handler's nested conditional (a second block) must not appear.
#[test]
fn catch_without_an_entry_route_is_sealed() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    let span = Span::new(0, 10);
    let handler_span = Span::new(20, 60);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let body = HirBlock::simple(Vec::new(), None, Span::new(11, 19));
    let catch = HirCatch {
        binding_def_id: DefId(7),
        binding_name: Symbol(8),
        binding_ty: Some(text),
        body: HirBlock::simple(
            vec![HirStatement {
                id: HirId(9),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(10),
                    kind: HirExpressionKind::If {
                        cond: Box::new(HirExpression {
                            id: HirId(11),
                            kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                            ty: Some(bool_ty),
                            span,
                        }),
                        then_block: HirBlock::simple(Vec::new(), None, span),
                        then_catch: None,
                        else_block: None,
                    },
                    ty: Some(vacuum),
                    span,
                }),
                span,
            }],
            None,
            handler_span,
        ),
        span: handler_span,
    };

    builder.lower_handled_block(&body, &catch, span);

    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    let handler = builder
        .blocks
        .iter()
        .find(|block| block.span == handler_span)
        .expect("the handler block exists");
    assert_eq!(
        handler
            .terminator
            .as_ref()
            .map(|terminator| &terminator.kind),
        Some(&MirTerminatorKind::Unreachable),
        "an unreachable catch is sealed"
    );
    assert!(
        !builder.blocks.iter().any(|block| matches!(
            block.terminator.as_ref().map(|terminator| &terminator.kind),
            Some(MirTerminatorKind::Branch { .. })
        )),
        "the dead catch body is not lowered"
    );
}

/// With fault delivery enabled the device-block marker names the handler, so the same catch is
/// a live entry and its nested blocks are lowered.
#[test]
fn catch_entered_by_a_device_block_marker_is_lowered() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let vacuum = types.primitive(Primitive::Void);
    let mut builder = FunctionBuilder::new(&types);
    builder.context.frozen_mut().callables.fault_delivery = true;
    let span = Span::new(0, 10);
    let handler_span = Span::new(20, 60);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let body = HirBlock::simple(Vec::new(), None, Span::new(11, 19));
    let catch = HirCatch {
        binding_def_id: DefId(7),
        binding_name: Symbol(8),
        binding_ty: Some(text),
        body: HirBlock::simple(
            vec![HirStatement {
                id: HirId(9),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(10),
                    kind: HirExpressionKind::If {
                        cond: Box::new(HirExpression {
                            id: HirId(11),
                            kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                            ty: Some(bool_ty),
                            span,
                        }),
                        then_block: HirBlock::simple(Vec::new(), None, span),
                        then_catch: None,
                        else_block: None,
                    },
                    ty: Some(vacuum),
                    span,
                }),
                span,
            }],
            None,
            handler_span,
        ),
        span: handler_span,
    };

    builder.lower_handled_block(&body, &catch, span);

    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    let handler = builder
        .blocks
        .iter()
        .find(|block| block.span == handler_span)
        .expect("the handler block exists");
    assert_ne!(
        handler
            .terminator
            .as_ref()
            .map(|terminator| &terminator.kind),
        Some(&MirTerminatorKind::Unreachable),
        "the marker-entered handler is live"
    );
    assert!(
        builder.blocks.iter().any(|block| matches!(
            block.terminator.as_ref().map(|terminator| &terminator.kind),
            Some(MirTerminatorKind::Branch { .. })
        )),
        "the live catch body is lowered"
    );
    assert!(
        builder.blocks[entry.0 as usize]
            .statements
            .iter()
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Enter { .. }), .. },
                    ..
                }
            )),
        "the entry block opens the handled region"
    );
}
