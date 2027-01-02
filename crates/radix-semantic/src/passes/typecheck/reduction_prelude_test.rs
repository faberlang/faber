//! Synthetic-HIR laws for the ordered reduction prelude and its raw binder.
//!
//! Source lowering never produces a prelude, so these tests drive the shaped
//! and range checking paths and the shared prelude checker directly with
//! hand-built conversion metadata, including the malformed shapes a converter
//! could hand us. Identity asserts (code + issue) pin the refusals.

use super::*;
use radix_hir::{HirLocal, HirLocalSize, HirRangeKind, HirStatement, HirStatementKind};
use radix_target::Target;
use radix_types::{IndexExpr, Primitive};

const SRC: DefId = DefId(900);
const RAW: DefId = DefId(901);
const MID: DefId = DefId(902);
const BINDER: DefId = DefId(903);
const OTHER: DefId = DefId(904);

const NAME: Symbol = Symbol(70);

fn span() -> Span {
    Span::default()
}

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: span(),
    }
}

fn path(id: u32, def: DefId) -> HirExpression {
    expr(id, HirExpressionKind::Path(def))
}

fn prelude_local(id: u32, def: DefId, init: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name: NAME,
            ty: None,
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }
}

fn uninitialized_local(id: u32, def: DefId) -> HirStatement {
    let mut stmt = prelude_local(id, def, path(0, SRC));
    if let HirStatementKind::Local(local) = &mut stmt.kind {
        local.init = None;
    }
    stmt
}

fn term_body(value: HirExpression) -> HirBlock {
    HirBlock::simple(
        vec![HirStatement {
            id: HirId(800),
            kind: HirStatementKind::Return(Some(value)),
            span: span(),
        }],
        None,
        span(),
    )
}

fn tensor(checker: &mut TypeChecker<'_>) -> TypeId {
    let elem = checker.types.primitive(Primitive::Int);
    let one = checker.types.intern_index(IndexExpr::Literal(4));
    let shape = checker.types.intern_index(IndexExpr::Tuple(vec![one]));
    checker.types.tensor_with_shape(elem, shape)
}

fn range_source(id: u32, start: u64, end: u64) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Range {
            descending: false,
            start: Box::new(expr(
                id + 1,
                HirExpressionKind::Literal(HirLiteral::Int(start)),
            )),
            end: Box::new(expr(
                id + 2,
                HirExpressionKind::Literal(HirLiteral::Int(end)),
            )),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
    )
}

fn has_error(checker: &TypeChecker<'_>) -> bool {
    checker.errors.iter().any(|error| error.is_error())
}

fn has_id(checker: &TypeChecker<'_>, id: radix_diagnostics::DiagnosticId) -> bool {
    checker.errors.iter().any(|error| {
        error.kind == SemanticErrorKind::TypeMismatch && error.diagnostic_id == Some(id)
    })
}

fn has_undefined(checker: &TypeChecker<'_>) -> bool {
    checker
        .errors
        .iter()
        .any(|error| error.kind == SemanticErrorKind::VariableUndefined)
}

/// Drive `check_reduction_expr` on the shaped path with a `numerus [4]` source.
fn run_shaped(
    checker: &mut TypeChecker<'_>,
    prelude: &mut [HirStatement],
    raw_binding: Option<(DefId, Symbol)>,
    binding: Option<(DefId, Symbol)>,
    body: Option<HirBlock>,
) -> TypeId {
    run_shaped_with_op(
        checker,
        HirReductionOp::Sum,
        prelude,
        raw_binding,
        binding,
        body,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_shaped_with_op(
    checker: &mut TypeChecker<'_>,
    op: HirReductionOp,
    prelude: &mut [HirStatement],
    raw_binding: Option<(DefId, Symbol)>,
    binding: Option<(DefId, Symbol)>,
    body: Option<HirBlock>,
) -> TypeId {
    checker.push_scope();
    let tensor_ty = tensor(checker);
    checker.insert_binding(SRC, tensor_ty);
    let mut source = path(1, SRC);
    let mut walk_coordinates = Vec::new();
    let mut filter: Option<Box<HirExpression>> = None;
    let mut identity = None;
    let mut group: Option<Box<HirExpression>> = None;
    let mut body = body;
    check_reduction_expr(
        checker,
        radix_hir::HirId(0),
        op,
        &mut source,
        &mut [],
        &[],
        &mut walk_coordinates,
        group.as_mut(),
        None,
        binding,
        filter.as_deref_mut(),
        body.as_mut(),
        identity.as_mut(),
        prelude,
        raw_binding,
        None,
        None,
        span(),
    )
}

/// Drive `check_range_reduction_expr` through the shared shaped dispatch with a
/// written `0 ‥ 4` source, so the real dispatch seeds the raw binder's facts.
#[allow(clippy::too_many_arguments)]
fn run_range(
    checker: &mut TypeChecker<'_>,
    prelude: &mut [HirStatement],
    raw_binding: Option<(DefId, Symbol)>,
    binding: Option<(DefId, Symbol)>,
    body: Option<HirBlock>,
) -> TypeId {
    checker.push_scope();
    let mut source = range_source(1, 0, 4);
    let mut walk_coordinates = Vec::new();
    let mut filter: Option<Box<HirExpression>> = None;
    let mut identity = None;
    let mut group: Option<Box<HirExpression>> = None;
    let mut body = body;
    check_reduction_expr(
        checker,
        radix_hir::HirId(0),
        HirReductionOp::Sum,
        &mut source,
        &mut [],
        &[],
        &mut walk_coordinates,
        group.as_mut(),
        None,
        binding,
        filter.as_deref_mut(),
        body.as_mut(),
        identity.as_mut(),
        prelude,
        raw_binding,
        None,
        None,
        span(),
    )
}

#[test]
fn shaped_prelude_binds_raw_then_ordered_locals_then_body() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![
        prelude_local(20, MID, path(21, RAW)),
        prelude_local(22, BINDER, path(23, MID)),
    ];
    let ty = run_shaped(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(!has_error(&checker), "{:?}", checker.errors);
    // The final local's initializer type feeds the filter and body: the raw
    // element's `numerus`, not a fresh inference variable.
    assert_eq!(checker.resolve_inferred_type(ty), checker.number_type());
}

#[test]
fn shaped_final_local_type_feeds_the_reduction_body() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![prelude_local(
        20,
        BINDER,
        expr(21, HirExpressionKind::Literal(HirLiteral::Bool(true))),
    )];
    let ty = run_shaped_with_op(
        &mut checker,
        HirReductionOp::All,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(!has_error(&checker), "{:?}", checker.errors);
    assert_eq!(
        checker.resolve_inferred_type(ty),
        checker.types.primitive(Primitive::Bool)
    );
}

#[test]
fn shaped_empty_prelude_keeps_direct_authored_binding() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = Vec::new();
    let ty = run_shaped(
        &mut checker,
        &mut prelude,
        None,
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(!has_error(&checker), "{:?}", checker.errors);
    assert_eq!(checker.resolve_inferred_type(ty), checker.number_type());
}

#[test]
fn shaped_prelude_requires_the_authored_final_binder() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    // The final local defines a different name than the authored binder.
    let mut prelude = vec![
        prelude_local(20, MID, path(21, RAW)),
        prelude_local(22, OTHER, path(23, MID)),
    ];
    run_shaped(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresAuthoredFinalBinder,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn shaped_prelude_rejects_uninitialized_and_non_local_statements() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![
        uninitialized_local(20, MID),
        prelude_local(22, BINDER, path(23, MID)),
    ];
    run_shaped(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresInitializedLocal,
        ),
        "{:?}",
        checker.errors
    );

    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![
        HirStatement {
            id: HirId(19),
            kind: HirStatementKind::Pass,
            span: span(),
        },
        prelude_local(22, BINDER, path(23, RAW)),
    ];
    run_shaped(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresInitializedLocal,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn shaped_prelude_rejects_forward_and_self_references() {
    // MID's initializer names BINDER before the final local introduces it.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let cached = checker.types.primitive(Primitive::Int);
    checker.const_values.consts.insert(BINDER, cached);
    let mut prelude = vec![
        prelude_local(20, MID, path(21, BINDER)),
        prelude_local(22, BINDER, path(23, MID)),
    ];
    run_shaped(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(has_undefined(&checker), "{:?}", checker.errors);

    // A local naming itself is the same refusal.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let cached = checker.types.primitive(Primitive::Int);
    checker.const_values.consts.insert(BINDER, cached);
    let mut prelude = vec![prelude_local(20, BINDER, path(21, BINDER))];
    run_shaped(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(has_undefined(&checker), "{:?}", checker.errors);
}

#[test]
fn shaped_prelude_requires_a_raw_binder_distinct_from_the_authored_one() {
    // Missing raw binder.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![prelude_local(20, BINDER, path(21, RAW))];
    run_shaped(
        &mut checker,
        &mut prelude,
        None,
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresRawBinder,
        ),
        "{:?}",
        checker.errors
    );

    // The raw binder may not alias the authored definition.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![prelude_local(20, BINDER, path(21, RAW))];
    run_shaped(
        &mut checker,
        &mut prelude,
        Some((BINDER, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRawBinderAliasesAuthored,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn shaped_prelude_requires_both_authored_binder_and_body() {
    // Binding present, body missing: malformed metadata.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![prelude_local(20, BINDER, path(21, RAW))];
    run_shaped(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        None,
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresTerm,
        ),
        "{:?}",
        checker.errors
    );

    // Neither present: the same refusal, and no binder is bound.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![prelude_local(20, MID, path(21, RAW))];
    run_shaped(&mut checker, &mut prelude, Some((RAW, NAME)), None, None);
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresTerm,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn range_prelude_binds_raw_then_ordered_locals_then_body() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![prelude_local(20, BINDER, path(21, RAW))];
    run_range(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(!has_error(&checker), "{:?}", checker.errors);
}

#[test]
fn range_prelude_seeds_source_facts_on_the_raw_binder_only() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    // Facts are live while the body is checked; probe them from the shared
    // checker the way the prelude path seeds them, without any release.
    checker.push_scope();
    let integer = checker.number_type();
    let mut source = range_source(1, 0, 4);
    let source_ty = checker.check_expr_allowing_direct_intervallum_step(&mut source);
    assert!(
        source_ty != checker.error_type,
        "synthetic range must typecheck: {:?}",
        checker.errors
    );
    let mut prelude = vec![prelude_local(
        20,
        BINDER,
        expr(21, HirExpressionKind::Literal(HirLiteral::Int(100))),
    )];
    check_reduction_prelude(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        integer,
        &[],
        Some(&source),
        span(),
    );
    assert!(
        checker.flow.range_flow.get(RAW).is_some(),
        "raw binder carries the range facts"
    );
    assert_ne!(
        checker.flow.range_flow.get(RAW),
        checker.flow.range_flow.get(BINDER),
        "the authored binder's facts come from its own initializer, not the source walk"
    );
    checker.release_range_binders([RAW, BINDER]);
    checker.pop_scope();

    // Empty-prelude control: the authored binder itself is the range walker.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker.push_scope();
    let integer = checker.number_type();
    let mut source = range_source(1, 0, 4);
    checker.insert_binding_with_scalar(BINDER, integer, false, false);
    checker.check_expr_allowing_direct_intervallum_step(&mut source);
    checker.seed_range_loop_binder(BINDER, NAME, &source);
    assert!(checker.flow.range_flow.get(BINDER).is_some());
    checker.release_range_binders([BINDER]);
    checker.pop_scope();
    assert!(
        checker.flow.range_flow.get(BINDER).is_none(),
        "release clears the binder"
    );
}

#[test]
fn range_prelude_without_a_term_is_refused() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![prelude_local(20, BINDER, path(21, RAW))];
    run_range(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        None,
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresTerm,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn range_empty_prelude_keeps_direct_authored_binding() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = Vec::new();
    let ty = run_range(
        &mut checker,
        &mut prelude,
        None,
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(!has_error(&checker), "{:?}", checker.errors);
    // The authored binder is still the range walker: the body reads it
    // directly and its element type is the fold's term type.
    assert_eq!(checker.resolve_inferred_type(ty), checker.number_type());
}

#[test]
fn range_prelude_requires_the_authored_final_binder() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    // The final local defines a different name than the authored binder.
    let mut prelude = vec![
        prelude_local(20, MID, path(21, RAW)),
        prelude_local(22, OTHER, path(23, MID)),
    ];
    run_range(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresAuthoredFinalBinder,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn range_prelude_rejects_uninitialized_and_non_local_statements() {
    // A local without an initializer is refused before any binder is bound.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![
        uninitialized_local(20, MID),
        prelude_local(22, BINDER, path(23, MID)),
    ];
    run_range(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresInitializedLocal,
        ),
        "{:?}",
        checker.errors
    );

    // A non-Local statement is the same refusal.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut prelude = vec![
        HirStatement {
            id: HirId(19),
            kind: HirStatementKind::Pass,
            span: span(),
        },
        prelude_local(22, BINDER, path(23, RAW)),
    ];
    run_range(
        &mut checker,
        &mut prelude,
        Some((RAW, NAME)),
        Some((BINDER, NAME)),
        Some(term_body(path(30, BINDER))),
    );
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresInitializedLocal,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn reduction_prelude_range_rejects_cached_forward_and_self_references() {
    for is_self in [false, true] {
        let mut types = TypeTable::new();
        let resolver = Resolver::new();
        let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
        let cached = checker.types.primitive(Primitive::Int);
        checker.const_values.consts.insert(BINDER, cached);
        let mut prelude = if is_self {
            vec![prelude_local(20, BINDER, path(21, BINDER))]
        } else {
            vec![
                prelude_local(20, MID, path(21, BINDER)),
                prelude_local(22, BINDER, path(23, MID)),
            ]
        };
        run_range(
            &mut checker,
            &mut prelude,
            Some((RAW, NAME)),
            Some((BINDER, NAME)),
            Some(term_body(path(30, BINDER))),
        );
        assert!(has_undefined(&checker), "{:?}", checker.errors);
    }
}

#[test]
fn carried_source_shaped_typecheck_building_block() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut init = expr(1, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let mut walk = expr(2, HirExpressionKind::Block(term_body(path(3, BINDER))));
    let ty =
        check_carried_reduction_expr(&mut checker, &mut init, (BINDER, NAME), &mut walk, span());
    assert!(!has_error(&checker), "{:?}", checker.errors);
    assert_eq!(checker.resolve_inferred_type(ty), checker.number_type());

    let mut init = expr(4, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let value = expr(5, HirExpressionKind::Literal(HirLiteral::Bool(true)));
    let mut walk = expr(6, HirExpressionKind::Block(term_body(value)));
    check_carried_reduction_expr(&mut checker, &mut init, (BINDER, NAME), &mut walk, span());
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionCarryTermTypeMismatch,
        ),
        "{:?}",
        checker.errors
    );

    let mut init = expr(7, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let mut walk = expr(
        8,
        HirExpressionKind::Block(HirBlock::simple(vec![], None, span())),
    );
    check_carried_reduction_expr(&mut checker, &mut init, (BINDER, NAME), &mut walk, span());
    assert_eq!(
        checker
            .errors
            .iter()
            .filter(|e| e.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ReductionCarryTermTypeMismatch))
            .count(),
        1
    );

    let mut init = expr(9, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let mut walk = expr(
        10,
        HirExpressionKind::Block(HirBlock::simple(
            vec![HirStatement {
                id: HirId(11),
                kind: HirStatementKind::Break(None),
                span: span(),
            }],
            None,
            span(),
        )),
    );
    check_carried_reduction_expr(&mut checker, &mut init, (BINDER, NAME), &mut walk, span());
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionBodyForbidsBreak,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn carried_body_exit_laws_building_block() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let stmt = |id, kind| HirStatement {
        id: HirId(id),
        kind,
        span: span(),
    };
    let closure = expr(
        10,
        HirExpressionKind::Closure(
            vec![],
            None,
            None,
            Box::new(expr(
                11,
                HirExpressionKind::Block(HirBlock::simple(
                    vec![
                        stmt(12, HirStatementKind::UnsupportedReduceStop),
                        stmt(13, HirStatementKind::Return(None)),
                    ],
                    None,
                    span(),
                )),
            )),
        ),
    );
    let walk = expr(
        1,
        HirExpressionKind::Block(HirBlock::simple(
            vec![
                stmt(2, HirStatementKind::Continue(None)),
                stmt(3, HirStatementKind::UnsupportedReduceStop),
                stmt(4, HirStatementKind::Return(Some(path(5, BINDER)))),
                stmt(6, HirStatementKind::Expr(closure)),
                stmt(7, HirStatementKind::Break(None)),
                stmt(8, HirStatementKind::Return(None)),
                stmt(
                    9,
                    HirStatementKind::Expr(expr(
                        14,
                        HirExpressionKind::Yield(Box::new(path(15, BINDER))),
                    )),
                ),
                stmt(
                    16,
                    HirStatementKind::Expr(expr(
                        17,
                        HirExpressionKind::Trap(Box::new(HirBlock::simple(vec![], None, span()))),
                    )),
                ),
            ],
            None,
            span(),
        )),
    );
    check_carried_body_laws(&mut checker, &walk);
    for id in [
        radix_diagnostics::DiagnosticId::ReductionStopInClosure,
        radix_diagnostics::DiagnosticId::ReductionBodyForbidsBreak,
        radix_diagnostics::DiagnosticId::ReductionCarryBareReturn,
        radix_diagnostics::DiagnosticId::ReductionBodyForbidsYield,
        radix_diagnostics::DiagnosticId::ReductionBodyForbidsCatch,
    ] {
        assert_eq!(
            checker
                .errors
                .iter()
                .filter(|e| e.diagnostic_id == Some(id))
                .count(),
            1,
            "{id:?}: {:?}",
            checker.errors
        );
    }
    assert_eq!(checker.errors.len(), 5, "{:?}", checker.errors);

    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let empty = expr(
        30,
        HirExpressionKind::Block(HirBlock::simple(vec![], None, span())),
    );
    check_carried_body_laws(&mut checker, &empty);
    assert!(!has_error(&checker), "{:?}", checker.errors);

    let nested = expr(
        31,
        HirExpressionKind::CarriedReduction {
            init: Box::new(path(32, BINDER)),
            carry: (OTHER, NAME),
            walk: Box::new(expr(
                33,
                HirExpressionKind::Block(HirBlock::simple(
                    vec![stmt(34, HirStatementKind::Break(None))],
                    None,
                    span(),
                )),
            )),
        },
    );
    check_carried_body_laws(&mut checker, &nested);
    assert!(
        !has_error(&checker),
        "nested reduction owns its exits: {:?}",
        checker.errors
    );
}

#[test]
fn carried_nested_initializers_belong_to_enclosing_body() {
    let resolver = Resolver::new();
    for source_shaped in [true, false] {
        let mut types = TypeTable::new();
        let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
        let block_with_break = || {
            expr(
                1,
                HirExpressionKind::Block(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(2),
                        kind: HirStatementKind::Break(None),
                        span: span(),
                    }],
                    None,
                    span(),
                )),
            )
        };
        let nested = |init, body| {
            let kind = if source_shaped {
                HirExpressionKind::CarriedReduction {
                    init: Box::new(init),
                    carry: (BINDER, NAME),
                    walk: Box::new(body),
                }
            } else {
                HirExpressionKind::CarriedReduce {
                    init: Box::new(init),
                    carry: (BINDER, NAME),
                    state_ty: None,
                    levels: 1,
                    nest: Box::new(body),
                }
            };
            expr(3, kind)
        };
        let plain = || expr(4, HirExpressionKind::Literal(HirLiteral::Int(0)));
        check_carried_body_laws(&mut checker, &nested(block_with_break(), plain()));
        assert!(has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionBodyForbidsBreak
        ));
        checker.errors.clear();
        check_carried_body_laws(&mut checker, &nested(plain(), block_with_break()));
        assert!(
            !has_error(&checker),
            "nested walk owns its exits: {:?}",
            checker.errors
        );
    }
}

#[test]
fn carried_dispatch_checks_next_and_siste() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut reduction = expr(
        1,
        HirExpressionKind::CarriedReduction {
            init: Box::new(expr(2, HirExpressionKind::Literal(HirLiteral::Int(0)))),
            carry: (BINDER, NAME),
            walk: Box::new(expr(
                3,
                HirExpressionKind::Block(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(4),
                        kind: HirStatementKind::UnsupportedReduceStop,
                        span: span(),
                    }],
                    None,
                    span(),
                )),
            )),
        },
    );
    let ty = checker.check_expr(&mut reduction);
    assert_eq!(checker.resolve_inferred_type(ty), checker.number_type());
    assert!(!has_error(&checker), "{:?}", checker.errors);

    let mut reduction = expr(
        5,
        HirExpressionKind::CarriedReduction {
            init: Box::new(expr(6, HirExpressionKind::Literal(HirLiteral::Int(0)))),
            carry: (BINDER, NAME),
            walk: Box::new(expr(
                7,
                HirExpressionKind::Block(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(8),
                        kind: HirStatementKind::ReduceNext(expr(
                            9,
                            HirExpressionKind::Literal(HirLiteral::Bool(true)),
                        )),
                        span: span(),
                    }],
                    None,
                    span(),
                )),
            )),
        },
    );
    checker.check_expr(&mut reduction);
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionCarryNextType,
        ),
        "{:?}",
        checker.errors
    );
}

#[test]
fn carried_dispatch_runs_the_shared_lockstep_length_proof() {
    let int = |id, value| expr(id, HirExpressionKind::Literal(HirLiteral::Int(value)));
    let array = |id: u32, values: &[u64]| {
        expr(
            id,
            HirExpressionKind::Array(
                values
                    .iter()
                    .enumerate()
                    .map(|(offset, value)| {
                        HirArrayElement::Expr(int(id + 1 + offset as u32, *value))
                    })
                    .collect(),
            ),
        )
    };
    let lockstep = |id, sources| {
        expr(
            id,
            HirExpressionKind::ForLockstep {
                sources,
                coordinates: Vec::new(),
                bindings: vec![(DefId(910), NAME), (DefId(911), NAME)],
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body: HirBlock::simple(Vec::new(), None, span()),
                mutable: false,
                thread: None,
            },
        )
    };
    let reduction = |id, walk| {
        expr(
            id,
            HirExpressionKind::CarriedReduction {
                init: Box::new(int(id + 1, 0)),
                carry: (DefId(912), NAME),
                walk: Box::new(walk),
            },
        )
    };

    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut mismatched = reduction(
        100,
        lockstep(110, vec![array(120, &[1, 2]), array(130, &[3, 4, 5])]),
    );
    checker.check_expr(&mut mismatched);
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch,
        ),
        "{:?}",
        checker.errors
    );

    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let number = checker.number_type();
    checker.push_scope();
    checker.insert_binding_with_scalar(BINDER, number, false, false);
    checker.insert_binding_with_scalar(OTHER, number, false, false);
    let unknown_range = |id, end| {
        expr(
            id,
            HirExpressionKind::Range {
                descending: false,
                start: Box::new(int(id + 1, 0)),
                end: Box::new(path(id + 2, end)),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: false,
            },
        )
    };
    let mut guarded = reduction(
        200,
        lockstep(
            210,
            vec![unknown_range(220, BINDER), unknown_range(230, OTHER)],
        ),
    );
    checker.check_expr(&mut guarded);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);

    // Targets without a carried-range guard still require a static proof.
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirC);
    let number = checker.number_type();
    checker.push_scope();
    checker.insert_binding_with_scalar(BINDER, number, false, false);
    checker.insert_binding_with_scalar(OTHER, number, false, false);
    let mut unproven = reduction(
        200,
        lockstep(
            210,
            vec![unknown_range(220, BINDER), unknown_range(230, OTHER)],
        ),
    );
    checker.check_expr(&mut unproven);
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven
        ),
        "{:?}",
        checker.errors
    );

    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let mut mismatched_term = expr(
        300,
        HirExpressionKind::CarriedReduction {
            init: Box::new(int(301, 0)),
            carry: (DefId(913), NAME),
            walk: Box::new(expr(
                310,
                HirExpressionKind::Block(term_body(expr(
                    311,
                    HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ))),
            )),
        },
    );
    checker.check_expr(&mut mismatched_term);
    assert!(
        has_id(
            &checker,
            radix_diagnostics::DiagnosticId::ReductionCarryTermTypeMismatch,
        ),
        "{:?}",
        checker.errors
    );
}

/// The reduction stop case's own source (`corpus/reference/keyword/itera/
/// binder-conversio-reduce-stop.fab`), without the corpus frontmatter these
/// semantic helpers do not peel.
const TRAPPING_REDUCTION_CASE: &str = "functio total() → signatus {
    redde reducta via summa ex 300 … 300 sit j ↦ u8 ∴ j ↦ signatus
}

incipit {
    nota total()
}
";

/// The same bare failable binder conversion on an `itera` head in a function.
const ITERA_BINDER_STOP_IN_FUNCTION: &str = "functio total() → signatus {
    itera ab 300 … 300 sit n ↦ u8 {
        tacet
    }
    redde 0
}
";

fn has_handler_refusal(unit: &crate::test_support::AnalyzedFixture) -> bool {
    unit.diagnostics.iter().any(|diagnostic| {
        diagnostic.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler)
    })
}

#[test]
fn reduction_binder_conversion_traps_instead_of_requiring_a_handler() {
    // The reduction prelude's `↦` is a binder stop: its failure ends the run
    // through the walk's own conversion trap, exactly as the `itera` head
    // conversion does in the entry frame, so no handler is required even
    // though this case's reduction sits in an ordinary function.
    for target in [Target::HirRust, Target::HirGo] {
        let unit =
            crate::test_support::analyze_source_for_target_la(TRAPPING_REDUCTION_CASE, target);
        assert!(
            !has_handler_refusal(&unit),
            "{target:?} must admit the trapping reduction binder conversion: {:?}",
            unit.diagnostics
        );
    }
}

#[test]
fn itera_binder_conversion_outside_the_entry_frame_still_requires_a_handler() {
    // The trapping admission is the reduction prelude's alone: an `itera` head
    // conversion in a function keeps the ordinary failable-conversion rule.
    let unit = crate::test_support::analyze_source_la(ITERA_BINDER_STOP_IN_FUNCTION);
    assert!(
        has_handler_refusal(&unit),
        "an itera binder conversion in a function must keep its handler requirement: {:?}",
        unit.diagnostics
    );
}

#[test]
fn map_body_laws_reject_bare_continue_outside_loop() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let direct_continue = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Continue(None),
                span: span(),
            },
            HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Return(Some(path(3, BINDER))),
                span: span(),
            },
        ],
        None,
        span(),
    );
    check_map_body_laws(&mut checker, &[], (BINDER, NAME), &direct_continue);
    assert!(
        checker.errors.iter().any(|error| {
            error.kind == SemanticErrorKind::ContinueOutsideLoop
                && error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ContinueOutsideLoop)
        }),
        "bare continue directly in a map body must fail: {:?}",
        checker.errors
    );

    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let inner_loop = expr(
        10,
        HirExpressionKind::ForRange {
            ranges: vec![expr(11, HirExpressionKind::Literal(HirLiteral::Int(3)))],
            bindings: vec![(OTHER, NAME)],
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(12),
                    kind: HirStatementKind::Continue(None),
                    span: span(),
                }],
                None,
                span(),
            ),
            mutable: false,
        },
    );
    let looped_body = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(13),
                kind: HirStatementKind::Expr(inner_loop),
                span: span(),
            },
            HirStatement {
                id: HirId(14),
                kind: HirStatementKind::Return(Some(path(15, BINDER))),
                span: span(),
            },
        ],
        None,
        span(),
    );
    check_map_body_laws(&mut checker, &[], (BINDER, NAME), &looped_body);
    assert!(
        !has_error(&checker),
        "continue inside an inner loop within a map body must remain valid: {:?}",
        checker.errors
    );
}
