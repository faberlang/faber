//! Leaf-owned proofs for the shared closure-capture analysis.

use crate::capture::CaptureFacts;
use crate::nodes::{
    HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLocal, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::DefId;

fn path(def_id: DefId) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(def_id),
        ty: None,
        span: Span::default(),
    }
}

fn expression(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: Span::default(),
    }
}

/// A block declaring mutable locals `locals` and then a closure whose body is
/// `body`: the smallest shape that observes capture facts for those locals.
fn block_with_closure_body(locals: &[DefId], body: HirExpression) -> HirBlock {
    let mut statements = Vec::new();
    for (ordinal, def_id) in locals.iter().enumerate() {
        let ordinal = u32::try_from(ordinal).unwrap_or(u32::MAX);
        let local = HirLocal {
            def_id: *def_id,
            name: Symbol(ordinal),
            ty: None,
            init: None,
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: crate::HirLocalSize::default(),
        };
        statements.push(HirStatement {
            id: HirId(10_u32.saturating_add(ordinal)),
            kind: HirStatementKind::Local(local),
            span: Span::default(),
        });
    }
    let closure = expression(
        2,
        HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body)),
    );
    statements.push(HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(closure),
        span: Span::default(),
    });
    HirBlock::simple(statements, None, Span::default())
}

/// A `for from … let [mut] <binder> { … }` loop whose body holds
/// `loop_statements` and then a closure with `body`: the smallest shape that
/// observes where a mutable loop binder is rebound.
fn for_loop_with_closure_body(
    mutable: bool,
    binder: DefId,
    loop_statements: Vec<HirStatement>,
    body: HirExpression,
) -> HirBlock {
    let mut statements = loop_statements;
    let closure = expression(
        3,
        HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body)),
    );
    statements.push(HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(closure),
        span: Span::default(),
    });
    let r#loop = HirStatement {
        id: HirId(5),
        kind: HirStatementKind::Expr(expression(
            6,
            HirExpressionKind::For {
                mode: HirForMode::From,
                coordinates: Vec::new(),
                filum: None,
                binding: binder,
                binding_name: Symbol(0),
                binding_ty: None,
                iter: Box::new(expression(10, HirExpressionKind::Path(DefId(9)))),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body: HirBlock::simple(statements, None, Span::default()),
                mutable,
            },
        )),
        span: Span::default(),
    };
    HirBlock::simple(vec![r#loop], None, Span::default())
}

/// A bare-name rebind `binder ← binder` as an expression statement.
fn rebind(def_id: DefId) -> HirExpression {
    expression(
        7,
        HirExpressionKind::Assign(Box::new(path(def_id)), Box::new(path(def_id))),
    )
}

#[test]
fn closure_copy_into_marks_the_target_content_mutated() {
    let target = DefId(1);
    let source = DefId(2);
    let body = expression(
        5,
        HirExpressionKind::CopyInto {
            target: Box::new(path(target)),
            value: Box::new(path(source)),
        },
    );
    let facts = CaptureFacts::for_block(&block_with_closure_body(&[target], body));
    assert!(
        facts.captured.contains(&target),
        "the copy-into target is used inside the closure, so it is captured"
    );
    assert!(
        facts.content_mutated.contains(&target),
        "`target ⇇ source` mutates the target's content in place"
    );
}

#[test]
fn closure_copy_into_operand_is_walked() {
    let target = DefId(1);
    let source = DefId(2);
    let body = expression(
        5,
        HirExpressionKind::CopyInto {
            target: Box::new(path(target)),
            value: Box::new(path(source)),
        },
    );
    let facts = CaptureFacts::for_block(&block_with_closure_body(&[target, source], body));
    assert!(
        facts.captured.contains(&source),
        "the copy-into value operand is read inside the closure, so it is captured"
    );
    assert!(
        !facts.content_mutated.contains(&source),
        "the copied-from operand is read, never mutated in place"
    );
}

#[test]
fn closure_read_of_the_local_does_not_mark_content_mutated() {
    let target = DefId(1);
    let body = path(target);
    let facts = CaptureFacts::for_block(&block_with_closure_body(&[target], body));
    assert!(
        facts.captured.contains(&target),
        "the read still captures the local"
    );
    assert!(
        !facts.content_mutated.contains(&target),
        "a plain read is not an in-place mutation"
    );
}

#[test]
fn mutable_loop_binder_rebound_inside_a_closure_is_reported_apart() {
    let binder = DefId(1);
    let body = rebind(binder);
    let facts =
        CaptureFacts::for_block(&for_loop_with_closure_body(true, binder, Vec::new(), body));
    assert!(
        facts.rebound_in_closure.contains(&binder),
        "a closure that rebinds its captured `mut` loop binder keeps the store privately"
    );
    assert!(
        !facts.shared.contains(&binder),
        "the binder is captured by value: the store never shares the enclosing binder"
    );
    assert!(
        !facts.captured.contains(&binder),
        "loop binders stay out of the local sets"
    );
}

#[test]
fn loop_body_rebind_of_a_mutable_binder_is_not_a_closure_store() {
    let binder = DefId(1);
    let in_loop = HirStatement {
        id: HirId(8),
        kind: HirStatementKind::Expr(rebind(binder)),
        span: Span::default(),
    };
    // The closure only reads the binder.
    let facts = CaptureFacts::for_block(&for_loop_with_closure_body(
        true,
        binder,
        vec![in_loop],
        path(binder),
    ));
    assert!(
        facts.rebound_in_closure.is_empty(),
        "a store in the loop body rebinds the binder itself, not a closure's copy"
    );
}

#[test]
fn immutable_loop_binder_is_never_reported() {
    let binder = DefId(1);
    let facts = CaptureFacts::for_block(&for_loop_with_closure_body(
        false,
        binder,
        Vec::new(),
        rebind(binder),
    ));
    assert!(
        facts.rebound_in_closure.is_empty(),
        "only a `mut` binder can be rebound, so only those are tracked"
    );
}

/// A lockstep walk whose body holds `loop_statements` and then a closure with
/// `body`: the smallest shape that observes a mutable lockstep binder rebind.
fn for_lockstep_with_closure_body(
    mutable: bool,
    binders: &[DefId],
    loop_statements: Vec<HirStatement>,
    body: HirExpression,
) -> HirBlock {
    let mut statements = loop_statements;
    let closure = expression(
        3,
        HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body)),
    );
    statements.push(HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(closure),
        span: Span::default(),
    });
    let bindings = binders
        .iter()
        .enumerate()
        .map(|(ordinal, def_id)| {
            let ordinal = u32::try_from(ordinal).unwrap_or(u32::MAX);
            (*def_id, Symbol(ordinal))
        })
        .collect();
    let sources = binders
        .iter()
        .enumerate()
        .map(|(ordinal, _)| {
            let ordinal = u32::try_from(ordinal).unwrap_or(u32::MAX);
            expression(
                20_u32.saturating_add(ordinal),
                HirExpressionKind::Path(DefId(90_u32.saturating_add(ordinal))),
            )
        })
        .collect();
    let r#loop = HirStatement {
        id: HirId(5),
        kind: HirStatementKind::Expr(expression(
            6,
            HirExpressionKind::ForLockstep {
                sources,
                coordinates: Vec::new(),
                bindings,
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body: HirBlock::simple(statements, None, Span::default()),
                mutable,
                thread: None,
            },
        )),
        span: Span::default(),
    };
    HirBlock::simple(vec![r#loop], None, Span::default())
}

/// A range-product walk whose body holds `loop_statements` and then a closure
/// with `body`: the smallest shape that observes a mutable range binder rebind.
fn for_range_with_closure_body(
    mutable: bool,
    binders: &[DefId],
    loop_statements: Vec<HirStatement>,
    body: HirExpression,
) -> HirBlock {
    let mut statements = loop_statements;
    let closure = expression(
        3,
        HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body)),
    );
    statements.push(HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(closure),
        span: Span::default(),
    });
    let bindings = binders
        .iter()
        .enumerate()
        .map(|(ordinal, def_id)| {
            let ordinal = u32::try_from(ordinal).unwrap_or(u32::MAX);
            (*def_id, Symbol(ordinal))
        })
        .collect();
    let ranges = binders
        .iter()
        .enumerate()
        .map(|(ordinal, _)| {
            let ordinal = u32::try_from(ordinal).unwrap_or(u32::MAX);
            expression(
                30_u32.saturating_add(ordinal),
                HirExpressionKind::Path(DefId(80_u32.saturating_add(ordinal))),
            )
        })
        .collect();
    let r#loop = HirStatement {
        id: HirId(5),
        kind: HirStatementKind::Expr(expression(
            6,
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body: HirBlock::simple(statements, None, Span::default()),
                mutable,
            },
        )),
        span: Span::default(),
    };
    HirBlock::simple(vec![r#loop], None, Span::default())
}

#[test]
fn mutable_lockstep_binder_rebound_inside_a_closure_is_reported_apart() {
    let first = DefId(1);
    let second = DefId(2);
    let body = rebind(first);
    let facts = CaptureFacts::for_block(&for_lockstep_with_closure_body(
        true,
        &[first, second],
        Vec::new(),
        body,
    ));
    assert!(
        facts.rebound_in_closure.contains(&first),
        "a closure that rebinds a captured `mut` lockstep binder keeps the store privately"
    );
    assert!(
        !facts.shared.contains(&first),
        "the binder is captured by value: the store never shares the enclosing binder"
    );
    assert!(
        !facts.captured.contains(&first),
        "lockstep binders stay out of the local sets"
    );
}

#[test]
fn lockstep_body_rebind_of_a_mutable_binder_is_not_a_closure_store() {
    let binder = DefId(1);
    let peer = DefId(2);
    let in_loop = HirStatement {
        id: HirId(8),
        kind: HirStatementKind::Expr(rebind(binder)),
        span: Span::default(),
    };
    let facts = CaptureFacts::for_block(&for_lockstep_with_closure_body(
        true,
        &[binder, peer],
        vec![in_loop],
        path(binder),
    ));
    assert!(
        facts.rebound_in_closure.is_empty(),
        "a store in the lockstep body rebinds the binder itself, not a closure's copy"
    );
}

#[test]
fn immutable_lockstep_binder_is_never_reported() {
    let first = DefId(1);
    let second = DefId(2);
    let facts = CaptureFacts::for_block(&for_lockstep_with_closure_body(
        false,
        &[first, second],
        Vec::new(),
        rebind(first),
    ));
    assert!(
        facts.rebound_in_closure.is_empty(),
        "only a `mut` lockstep binder can be rebound, so only those are tracked"
    );
}

#[test]
fn mutable_range_binder_rebound_inside_a_closure_is_reported_apart() {
    let first = DefId(1);
    let second = DefId(2);
    let body = rebind(second);
    let facts = CaptureFacts::for_block(&for_range_with_closure_body(
        true,
        &[first, second],
        Vec::new(),
        body,
    ));
    assert!(
        facts.rebound_in_closure.contains(&second),
        "a closure that rebinds a captured `mut` range binder keeps the store privately"
    );
    assert!(
        !facts.shared.contains(&second),
        "the binder is captured by value: the store never shares the enclosing binder"
    );
    assert!(
        !facts.captured.contains(&second),
        "range binders stay out of the local sets"
    );
}

#[test]
fn range_body_rebind_of_a_mutable_binder_is_not_a_closure_store() {
    let binder = DefId(1);
    let peer = DefId(2);
    let in_loop = HirStatement {
        id: HirId(8),
        kind: HirStatementKind::Expr(rebind(binder)),
        span: Span::default(),
    };
    let facts = CaptureFacts::for_block(&for_range_with_closure_body(
        true,
        &[binder, peer],
        vec![in_loop],
        path(binder),
    ));
    assert!(
        facts.rebound_in_closure.is_empty(),
        "a store in the range body rebinds the binder itself, not a closure's copy"
    );
}

#[test]
fn immutable_range_binder_is_never_reported() {
    let first = DefId(1);
    let second = DefId(2);
    let facts = CaptureFacts::for_block(&for_range_with_closure_body(
        false,
        &[first, second],
        Vec::new(),
        rebind(first),
    ));
    assert!(
        facts.rebound_in_closure.is_empty(),
        "only a `mut` range binder can be rebound, so only those are tracked"
    );
}
