use super::*;
use crate::FaberCodegen;
use radix_hir::HirLocalSize;
use radix_lexer::{Interner, Span};

/// Build a local initializer in value position without depending on parser availability for
/// value-form control expressions. Classification must inspect the outer statement, not recurse
/// into the initializer and mistake it for a standalone control statement.
fn value_local(kind: HirExpressionKind, name: radix_lexer::Symbol) -> HirStatement {
    HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(1),
            name,
            ty: None,
            init: Some(HirExpression {
                id: HirId(2),
                kind,
                ty: None,
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: Span::default(),
    }
}

#[test]
fn value_position_blocks_are_not_classified_as_block_statements() {
    let mut interner = Interner::new();
    let name = interner.intern("value");
    let block = HirBlock::simple(Vec::new(), None, Span::default());
    let value_kinds = [
        HirExpressionKind::Block(block.clone()),
        HirExpressionKind::Si {
            cond: Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ty: None,
                span: Span::default(),
            }),
            then_block: block.clone(),
            then_catch: None,
            else_block: Some(block.clone()),
        },
        HirExpressionKind::Discerne {
            scrutinees: Vec::new(),
            arms: Vec::new(),
            exhaustive: false,
        },
    ];
    for kind in value_kinds {
        assert!(
            !FaberCodegen::is_block_statement(&value_local(kind, name)),
            "a block-shaped local initializer is a let statement"
        );
    }
}

#[test]
fn block_control_statements_are_classified_as_block_statements() {
    let cond = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
        ty: None,
        span: Span::default(),
    };
    let block = HirBlock::simple(Vec::new(), None, Span::default());
    let controls = [
        HirExpressionKind::Si {
            cond: Box::new(cond.clone()),
            then_block: block.clone(),
            then_catch: None,
            else_block: None,
        },
        HirExpressionKind::Discerne {
            scrutinees: vec![cond],
            arms: Vec::new(),
            exhaustive: false,
        },
        HirExpressionKind::Dum(
            Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ty: None,
                span: Span::default(),
            }),
            block,
        ),
    ];
    for (index, kind) in controls.into_iter().enumerate() {
        let ordinal = u32::try_from(index).expect("small fixture index");
        let stmt = HirStatement {
            id: HirId(ordinal + 10),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(ordinal + 20),
                kind,
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        };
        assert!(FaberCodegen::is_block_statement(&stmt));
    }
}
