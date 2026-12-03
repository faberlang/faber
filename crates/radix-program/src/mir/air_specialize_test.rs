//! Unit tests for call-site instance rewriting.

use super::*;
use radix_module::hir::{HirExpression, HirExpressionKind, HirId};
use radix_module::lexer::{Interner, Span};

/// One `Call(Path(callee))` expression with the given identity and span.
fn path_call(id: u32, callee: DefId, type_args: Vec<TypeId>, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(id + 100),
                kind: HirExpressionKind::Path(callee),
                ty: None,
                span,
            }),
            type_args,
            Vec::new(),
            None,
        ),
        ty: None,
        span,
    }
}

#[test]
fn same_span_calls_retarget_only_the_planned_call_id() {
    let unit_path = PathBuf::from("/pkg/main.fab");
    let old_target = DefId(7);
    let planned_target = DefId(9);
    let span = Span { start: 40, end: 60 };
    let mut planned = path_call(1, old_target, vec![TypeId(0)], span);
    let mut unplanned = path_call(2, old_target, vec![TypeId(0)], span);

    let mut targets = HashMap::new();
    targets.insert(
        (unit_path.clone(), None, HirId(1), old_target),
        PlannedInstanceCall {
            target: planned_target,
            has_residual_size_params: false,
        },
    );
    let types = radix_types::TypeTable::new();
    let interner = Interner::new();
    let mut rewriter = InstanceCallRewriter {
        unit_path: &unit_path,
        current_function: None,
        targets: &targets,
        types: &types,
        interner: &interner,
    };
    rewriter.visit_expr_mut(&mut planned);
    rewriter.visit_expr_mut(&mut unplanned);

    let HirExpressionKind::Call(callee, type_args, _, _) = planned.kind else {
        panic!("the planned call must stay a call");
    };
    assert_eq!(callee.kind, HirExpressionKind::Path(planned_target));
    assert!(
        type_args.is_empty(),
        "consumed explicit generic arguments must be filtered"
    );

    let HirExpressionKind::Call(callee, type_args, _, _) = unplanned.kind else {
        panic!("the unplanned call must stay a call");
    };
    assert_eq!(
        callee.kind,
        HirExpressionKind::Path(old_target),
        "an identical span must not retarget an unplanned call"
    );
    assert_eq!(
        type_args,
        vec![TypeId(0)],
        "an unplanned call keeps its explicit generic arguments"
    );
}
