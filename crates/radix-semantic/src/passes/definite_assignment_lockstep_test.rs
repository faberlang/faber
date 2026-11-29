//! Focused lockstep-reduction coverage: joined sources are reads and their binders are
//! body-scoped locals.
//!
//! Typecheck refuses authored lockstep heads, so these fixtures plant hand-made HIR and
//! call the pass directly. The planted reduction carries one primary binder and one
//! `lockstep` entry; its term body reads the second binder.

use super::definite_assignment;
use crate::SemanticErrorKind;
use crate::scope::Resolver;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirModule, HirReductionLockstep, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{DefId, Primitive, TypeTable};

const XS: DefId = DefId(101);
const YS: DefId = DefId(102);
const FIRST: DefId = DefId(103);
const SECOND: DefId = DefId(104);

fn int_literal(value: u64, ty: radix_types::TypeId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: Span::default(),
    }
}

fn path(def: DefId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Path(def),
        ty: None,
        span: Span::default(),
    }
}

fn local(
    def: DefId,
    name: Symbol,
    init: Option<HirExpression>,
    ty: radix_types::TypeId,
) -> HirStatement {
    HirStatement {
        id: HirId(def.0),
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: Some(ty),
            init,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: Span::default(),
    }
}

/// `reduce via sum from xs and ys let a and b { return a * b }` as planted HIR,
/// with the term body reading the second binder.
fn lockstep_reduction(ys_init: Option<HirExpression>, integer: radix_types::TypeId) -> HirModule {
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(9),
            kind: HirStatementKind::Expr(path(SECOND, HirId(10))),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let reduction = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(path(XS, HirId(12))),
            lockstep: vec![HirReductionLockstep {
                source: path(YS, HirId(13)),
                binding: (SECOND, Symbol(5)),
            }],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: false,
            binding: Some((FIRST, Symbol(4))),
            filter: None,
            body: Some(body),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                local(
                    XS,
                    Symbol(1),
                    Some(int_literal(1, integer, HirId(2))),
                    integer,
                ),
                local(YS, Symbol(2), ys_init, integer),
                HirStatement {
                    id: HirId(14),
                    kind: HirStatementKind::Expr(reduction),
                    span: Span::default(),
                },
            ],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn lockstep_binder_read_in_body_is_assigned_and_extra_source_counts_as_a_read() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Numerus);
    let interner = Interner::new();
    // The second source is never assigned: reading it at the reduction head is the
    // one use-before-init, so the lockstep source counts as a read.
    let hir = lockstep_reduction(None, integer);
    let errors = definite_assignment::analyze(&hir, &Resolver::new(), &types, &interner)
        .expect_err("the unassigned second source must be read");
    assert_eq!(
        errors.len(),
        1,
        "one finding: the joined source read; {errors:?}"
    );
    assert_eq!(errors[0].kind, SemanticErrorKind::UseBeforeInit);
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "possibly_uninitialized"),
        "the joined source counts as a read: {errors:?}"
    );

    // With the second source assigned, the planted module is fully assigned.
    let assigned = lockstep_reduction(Some(int_literal(2, integer, HirId(3))), integer);
    assert!(
        definite_assignment::analyze(&assigned, &Resolver::new(), &types, &interner).is_ok(),
        "a body reading the second binder is not flagged as unassigned"
    );
}
