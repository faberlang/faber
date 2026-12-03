//! Truth table for the block termination predicate.

use super::*;
use radix_hir::{
    HirBreakableKind, HirExpression, HirGuard, HirGuardClause, HirId, HirLiteral, HirStatement,
};
use radix_lexer::Span;

fn span() -> Span {
    Span::new(0, 0)
}

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty: None,
        span: span(),
    }
}

fn int() -> HirExpression {
    expr(HirExpressionKind::Literal(HirLiteral::Int(0)))
}

fn stmt(kind: HirStatementKind) -> HirStatement {
    HirStatement {
        id: HirId(2),
        kind,
        span: span(),
    }
}

fn block(statements: Vec<HirStatement>) -> HirBlock {
    HirBlock {
        discipline: Default::default(),
        statements,
        expr: None,
        span: span(),
        breakable: None,
        end: None,
    }
}

fn return_statement() -> HirStatement {
    stmt(HirStatementKind::Return(Some(int())))
}

fn expr_stmt(kind: HirExpressionKind) -> HirStatement {
    stmt(HirStatementKind::Expr(expr(kind)))
}

fn throw_expression() -> HirExpression {
    expr(HirExpressionKind::Throw(Box::new(int())))
}

fn panic_expression() -> HirExpression {
    expr(HirExpressionKind::Panic(Box::new(int())))
}

fn terminating() -> HirBlock {
    block(vec![return_statement()])
}

fn falling() -> HirBlock {
    block(vec![stmt(HirStatementKind::Pass)])
}

fn conditional_expression(then_block: HirBlock, else_block: Option<HirBlock>) -> HirExpressionKind {
    HirExpressionKind::If {
        cond: Box::new(expr(HirExpressionKind::Literal(HirLiteral::Bool(true)))),
        then_block,
        then_catch: None,
        else_block,
    }
}

#[test]
fn latin_return_statement_terminates() {
    assert!(block_always_terminates(&block(vec![return_statement()])));
    assert!(block_always_terminates(&block(vec![
        stmt(HirStatementKind::Pass),
        stmt(HirStatementKind::Return(None)),
    ])));
}

#[test]
fn throw_and_panic_expressions_terminate() {
    assert!(block_always_terminates(&block(vec![stmt(
        HirStatementKind::Expr(throw_expression())
    )])));
    assert!(block_always_terminates(&block(vec![stmt(
        HirStatementKind::Expr(panic_expression())
    )])));
}

#[test]
fn tail_expression_throw_terminates() {
    let mut b = block(vec![]);
    b.expr = Some(Box::new(throw_expression()));
    assert!(block_always_terminates(&b));
}

#[test]
fn nested_terminating_block_terminates() {
    let inner = expr_stmt(HirExpressionKind::Block(terminating()));
    assert!(block_always_terminates(&block(vec![inner])));
}

#[test]
fn nested_falling_block_does_not_terminate() {
    let inner = expr_stmt(HirExpressionKind::Block(falling()));
    assert!(!block_always_terminates(&block(vec![inner])));
}

#[test]
fn latin_conditional_with_both_arms_terminating_terminates() {
    let s = expr_stmt(conditional_expression(terminating(), Some(terminating())));
    assert!(block_always_terminates(&block(vec![s])));
}

#[test]
fn latin_conditional_chain_terminates_only_when_every_arm_does() {
    let tail_else = |inner: HirBlock| {
        let mut b = block(vec![]);
        b.expr = Some(Box::new(expr(conditional_expression(
            inner,
            Some(terminating()),
        ))));
        b
    };
    let all = expr_stmt(conditional_expression(
        terminating(),
        Some(tail_else(terminating())),
    ));
    assert!(block_always_terminates(&block(vec![all])));
    let one_open = expr_stmt(conditional_expression(
        terminating(),
        Some(tail_else(falling())),
    ));
    assert!(!block_always_terminates(&block(vec![one_open])));
}

#[test]
fn latin_conditional_without_else_does_not_terminate() {
    let s = expr_stmt(conditional_expression(terminating(), None));
    assert!(!block_always_terminates(&block(vec![s])));
}

#[test]
fn latin_conditional_with_one_open_arm_does_not_terminate() {
    let then_open = expr_stmt(conditional_expression(falling(), Some(terminating())));
    assert!(!block_always_terminates(&block(vec![then_open])));
    let else_open = expr_stmt(conditional_expression(terminating(), Some(falling())));
    assert!(!block_always_terminates(&block(vec![else_open])));
}

#[test]
fn latin_conditional_with_catch_handler_does_not_terminate() {
    let HirExpressionKind::If {
        cond,
        then_block,
        else_block,
        ..
    } = conditional_expression(terminating(), Some(terminating()))
    else {
        unreachable!()
    };
    let handler = radix_hir::HirCatch {
        binding_def_id: radix_hir::DefId(0),
        binding_name: radix_lexer::Symbol(0),
        binding_ty: None,
        body: falling(),
        span: span(),
    };
    let s = expr_stmt(HirExpressionKind::If {
        cond,
        then_block,
        then_catch: Some(Box::new(handler)),
        else_block,
    });
    assert!(!block_always_terminates(&block(vec![s])));
}

#[test]
fn empty_and_plain_blocks_do_not_terminate() {
    assert!(!block_always_terminates(&block(vec![])));
    assert!(!block_always_terminates(&falling()));
    assert!(!block_always_terminates(&block(vec![stmt(
        HirStatementKind::Break
    ),])));
    assert!(!block_always_terminates(&block(vec![stmt(
        HirStatementKind::Continue
    ),])));
}

#[test]
fn loop_with_break_does_not_terminate() {
    let looped = block(vec![stmt(HirStatementKind::Break)]);
    let s = expr_stmt(HirExpressionKind::Loop(looped));
    assert!(!block_always_terminates(&block(vec![s])));
}

#[test]
fn loop_without_break_is_still_not_terminating() {
    let s = expr_stmt(HirExpressionKind::Loop(falling()));
    assert!(!block_always_terminates(&block(vec![s])));
}

#[test]
fn cleanup_handler_does_not_terminate() {
    let clause = HirGuardClause {
        cond: int(),
        body: terminating(),
        span: span(),
    };
    let s = stmt(HirStatementKind::Guard(HirGuard {
        clauses: vec![clause],
    }));
    assert!(!block_always_terminates(&block(vec![s])));
}

#[test]
fn breakable_block_with_break_does_not_terminate() {
    let mut b = block(vec![
        expr_stmt(conditional_expression(
            block(vec![stmt(HirStatementKind::Break)]),
            None,
        )),
        return_statement(),
    ]);
    b.breakable = Some(HirBreakableKind::Do);
    assert!(!block_always_terminates(&b));
}

#[test]
fn breakable_block_without_break_follows_last_statement() {
    let mut b = block(vec![return_statement()]);
    b.breakable = Some(HirBreakableKind::Do);
    assert!(block_always_terminates(&b));
}
