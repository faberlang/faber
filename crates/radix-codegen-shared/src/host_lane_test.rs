use super::{HostLanePlan, HostLaneReason, host_lane_plan};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLocal, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

const OUTPUT: DefId = DefId(10);
const INPUT: DefId = DefId(11);
const COORDINATE: DefId = DefId(12);
const ELEMENT: DefId = DefId(13);
const SCALAR: DefId = DefId(14);

struct Fixture {
    types: TypeTable,
    interner: Interner,
    list: TypeId,
    scalar: TypeId,
}

impl Fixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let scalar = types.primitive(Primitive::Int);
        let list = types.intern(Type::Array(scalar));
        Self {
            types,
            interner: Interner::new(),
            list,
            scalar,
        }
    }

    fn expr(&self, id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind,
            ty,
            span: Span::new(id, id + 1),
        }
    }

    fn path(&self, id: u32, def: DefId, ty: TypeId) -> HirExpression {
        self.expr(id, HirExpressionKind::Path(def), Some(ty))
    }

    fn index(&self, id: u32, root: DefId, index: HirExpression) -> HirExpression {
        self.expr(
            id,
            HirExpressionKind::Index(
                Box::new(self.path(id + 1, root, self.list)),
                Box::new(index),
            ),
            Some(self.scalar),
        )
    }

    fn lane_loop(&self, body: HirBlock) -> HirExpression {
        self.expr(
            1,
            HirExpressionKind::For {
                mode: HirForMode::From,
                coordinates: vec![(COORDINATE, Symbol(12))],
                filum: Some(radix_hir::HirFilum {
                    mode: radix_hir::HirFilumMode::Lane,
                    domain: 1,
                }),
                binding: ELEMENT,
                binding_name: Symbol(13),
                binding_ty: Some(self.scalar),
                iter: Box::new(self.path(2, INPUT, self.list)),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
                mutable: false,
            },
            None,
        )
    }

    fn store(&self, root: DefId, coordinate: HirExpression, value: HirExpression) -> HirStatement {
        let target = self.index(20, root, coordinate);
        let assignment = self.expr(
            22,
            HirExpressionKind::Assign(Box::new(target), Box::new(value)),
            None,
        );
        HirStatement {
            id: HirId(23),
            kind: HirStatementKind::Expr(assignment),
            span: Span::new(20, 24),
        }
    }

    fn coordinate(&self) -> HirExpression {
        self.path(30, COORDINATE, self.scalar)
    }
    fn input_at_lane(&self) -> HirExpression {
        self.index(31, INPUT, self.coordinate())
    }
}

fn empty_block(statements: Vec<HirStatement>, expr: Option<HirExpression>) -> HirBlock {
    HirBlock::simple(statements, expr.map(Box::new), Span::new(0, 100))
}

fn plan(fixture: &Fixture, loop_expr: &HirExpression) -> HostLanePlan {
    host_lane_plan(loop_expr, &fixture.types, &fixture.interner)
}

#[test]
fn admits_thread_host_map_shape_with_lane_linear_output_and_scalar_local() {
    let fixture = Fixture::new();
    let local = HirLocal {
        def_id: SCALAR,
        name: Symbol(14),
        ty: Some(fixture.scalar),
        init: Some(fixture.input_at_lane()),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    let local_statement = HirStatement {
        id: HirId(40),
        kind: HirStatementKind::Local(local),
        span: Span::new(40, 41),
    };
    let value = fixture.path(41, SCALAR, fixture.scalar);
    let loop_expr = fixture.lane_loop(empty_block(
        vec![
            local_statement,
            fixture.store(OUTPUT, fixture.coordinate(), value),
        ],
        None,
    ));
    assert_eq!(
        plan(&fixture, &loop_expr),
        HostLanePlan::Parallel {
            written_root: OUTPUT,
            min_parallel_lanes: 50
        }
    );
}

#[test]
fn refuses_a_second_written_root() {
    let fixture = Fixture::new();
    let body = empty_block(
        vec![
            fixture.store(OUTPUT, fixture.coordinate(), fixture.input_at_lane()),
            fixture.store(DefId(15), fixture.coordinate(), fixture.input_at_lane()),
        ],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::MultipleWrittenRoots)
    );
}

#[test]
fn refuses_a_non_lane_linear_store() {
    let fixture = Fixture::new();
    let literal = fixture.expr(
        50,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
        Some(fixture.scalar),
    );
    let body = empty_block(
        vec![fixture.store(OUTPUT, literal, fixture.input_at_lane())],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::NonLaneLinearStore)
    );
}

#[test]
fn refuses_allocation_in_lane_body() {
    let fixture = Fixture::new();
    let allocation = fixture.expr(60, HirExpressionKind::Array(Vec::new()), Some(fixture.list));
    let body = empty_block(
        vec![fixture.store(OUTPUT, fixture.coordinate(), allocation)],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::Allocation)
    );
}

#[test]
fn refuses_pending_carried_reducta_forms_in_lane_body() {
    let fixture = Fixture::new();
    let siste = HirStatement {
        id: HirId(80),
        kind: HirStatementKind::UnsupportedReduceStop,
        span: Span::new(80, 81),
    };
    let body = empty_block(
        vec![
            fixture.store(OUTPUT, fixture.coordinate(), fixture.input_at_lane()),
            siste,
        ],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::UnsupportedBody)
    );

    // The expression form is refused by name as well: no host-lane walk exists for a
    // carried reduction, so it never falls through to the catch-all arm silently.
    let carried = fixture.expr(
        82,
        HirExpressionKind::CarriedReduction {
            init: Box::new(fixture.path(83, SCALAR, fixture.scalar)),
            carry: (SCALAR, Symbol(14)),
            walk: Box::new(fixture.input_at_lane()),
        },
        Some(fixture.scalar),
    );
    let body = empty_block(
        vec![HirStatement {
            id: HirId(84),
            kind: HirStatementKind::Expr(carried),
            span: Span::new(84, 85),
        }],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::UnsupportedBody)
    );
}

#[test]
fn refuses_throw_and_catch_in_lane_body() {
    let fixture = Fixture::new();
    let thrown = fixture.expr(
        70,
        HirExpressionKind::Throw(Box::new(fixture.input_at_lane())),
        Some(fixture.scalar),
    );
    let body = empty_block(
        vec![HirStatement {
            id: HirId(71),
            kind: HirStatementKind::Expr(thrown),
            span: Span::new(71, 72),
        }],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::ThrowOrCatch)
    );

    let caught = fixture.expr(
        73,
        HirExpressionKind::Handled {
            body: empty_block(Vec::new(), Some(fixture.input_at_lane())),
            catch: Box::new(radix_hir::HirCatch {
                binding_def_id: DefId(16),
                binding_name: Symbol(16),
                binding_ty: Some(fixture.scalar),
                body: empty_block(
                    Vec::new(),
                    Some(fixture.path(74, DefId(16), fixture.scalar)),
                ),
                span: Span::new(73, 75),
            }),
        },
        Some(fixture.scalar),
    );
    let catch_body = empty_block(
        vec![HirStatement {
            id: HirId(76),
            kind: HirStatementKind::Expr(caught),
            span: Span::new(76, 77),
        }],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(catch_body)),
        HostLanePlan::Sequential(HostLaneReason::ThrowOrCatch)
    );
}

#[test]
fn reads_of_the_written_root_must_use_the_lane_coordinate() {
    let fixture = Fixture::new();
    let output_value = fixture.index(45, OUTPUT, fixture.coordinate());
    let input_value = fixture.input_at_lane();
    let sum = fixture.expr(
        46,
        HirExpressionKind::Binary(
            radix_hir::HirBinOp::Add,
            Box::new(output_value),
            Box::new(input_value),
        ),
        Some(fixture.scalar),
    );
    let loop_expr = fixture.lane_loop(empty_block(
        vec![fixture.store(OUTPUT, fixture.coordinate(), sum)],
        None,
    ));
    assert!(matches!(
        plan(&fixture, &loop_expr),
        HostLanePlan::Parallel {
            written_root: OUTPUT,
            ..
        }
    ));

    let wrong_index = fixture.expr(
        47,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
        Some(fixture.scalar),
    );
    let wrong_read = fixture.index(48, OUTPUT, wrong_index);
    let loop_expr = fixture.lane_loop(empty_block(
        vec![fixture.store(OUTPUT, fixture.coordinate(), wrong_read)],
        None,
    ));
    assert_eq!(
        plan(&fixture, &loop_expr),
        HostLanePlan::Sequential(HostLaneReason::NonLaneLinearStore)
    );
}

#[test]
fn admits_allowlisted_scalar_intrinsic() {
    let mut fixture = Fixture::new();
    let method = fixture.interner.intern("abs");
    let call = fixture.expr(
        79,
        HirExpressionKind::MethodCall(
            Box::new(fixture.input_at_lane()),
            method,
            Vec::new(),
            Vec::new(),
            None,
        ),
        Some(fixture.scalar),
    );
    let body = empty_block(
        vec![fixture.store(OUTPUT, fixture.coordinate(), call)],
        None,
    );
    assert!(matches!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Parallel {
            written_root: OUTPUT,
            ..
        }
    ));
}

#[test]
fn refuses_printing_in_lane_body() {
    let fixture = Fixture::new();
    let print = fixture.expr(
        78,
        HirExpressionKind::Output(
            radix_hir::HirOutputKind::Write,
            vec![fixture.input_at_lane()],
        ),
        None,
    );
    let body = empty_block(
        vec![HirStatement {
            id: HirId(79),
            kind: HirStatementKind::Expr(print),
            span: Span::new(79, 80),
        }],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::EffectfulOperation)
    );
}

#[test]
fn refuses_call_outside_scalar_intrinsic_allowlist() {
    let mut fixture = Fixture::new();
    let method = fixture.interner.intern("unknown_effect");
    let receiver = fixture.path(80, ELEMENT, fixture.scalar);
    let call = fixture.expr(
        81,
        HirExpressionKind::MethodCall(Box::new(receiver), method, Vec::new(), Vec::new(), None),
        Some(fixture.scalar),
    );
    let body = empty_block(
        vec![fixture.store(OUTPUT, fixture.coordinate(), call)],
        None,
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Sequential(HostLaneReason::CallOutsideScalarAllowlist)
    );
}

#[test]
fn inner_counted_loop_uses_two_lane_threshold() {
    let fixture = Fixture::new();
    let inner = fixture.expr(
        90,
        HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(17),
            binding_name: Symbol(17),
            binding_ty: Some(fixture.scalar),
            iter: Box::new(fixture.expr(
                91,
                HirExpressionKind::Range {
                    start: Box::new(fixture.expr(
                        92,
                        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                        Some(fixture.scalar),
                    )),
                    end: Box::new(fixture.expr(
                        93,
                        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(4)),
                        Some(fixture.scalar),
                    )),
                    step: None,
                    step_fact: radix_hir::HirRangeStepFact::Absent,
                    implied_start: false,
                    kind: radix_hir::HirRangeKind::Inclusive,
                },
                Some(fixture.scalar),
            )),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: empty_block(Vec::new(), None),
            mutable: false,
        },
        None,
    );
    let body = empty_block(
        vec![fixture.store(OUTPUT, fixture.coordinate(), fixture.input_at_lane())],
        Some(inner),
    );
    assert_eq!(
        plan(&fixture, &fixture.lane_loop(body)),
        HostLanePlan::Parallel {
            written_root: OUTPUT,
            min_parallel_lanes: 2
        }
    );
}

#[test]
fn host_lane_copy_candidate_requires_a_single_binder_store() {
    let f = Fixture::new();
    let copy = || f.store(OUTPUT, f.coordinate(), f.path(42, ELEMENT, f.scalar));
    let candidate = |body| super::host_lane_copy_candidate(&f.lane_loop(body), &f.types);
    assert_eq!(
        candidate(empty_block(vec![copy()], None)),
        Some(super::HostLaneCopy {
            source: INPUT,
            destination: OUTPUT
        })
    );
    // A third-input read can trap even when the output has enough capacity.
    assert_eq!(
        candidate(empty_block(
            vec![f.store(
                OUTPUT,
                f.coordinate(),
                f.index(31, DefId(15), f.coordinate()),
            )],
            None
        )),
        None
    );
    // The broad planner admits arithmetic, but it can overflow before a store.
    let sum = f.expr(
        46,
        HirExpressionKind::Binary(
            radix_hir::HirBinOp::Add,
            Box::new(f.path(47, ELEMENT, f.scalar)),
            Box::new(f.path(48, ELEMENT, f.scalar)),
        ),
        Some(f.scalar),
    );
    let arithmetic = f.lane_loop(empty_block(
        vec![f.store(OUTPUT, f.coordinate(), sum)],
        None,
    ));
    assert!(matches!(
        plan(&f, &arithmetic),
        HostLanePlan::Parallel { .. }
    ));
    assert_eq!(super::host_lane_copy_candidate(&arithmetic, &f.types), None);
    assert_eq!(candidate(empty_block(vec![copy(), copy()], None)), None);
    assert_eq!(
        candidate(empty_block(
            vec![copy()],
            Some(f.path(43, ELEMENT, f.scalar))
        )),
        None
    );
    let zero = f.expr(
        44,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
        Some(f.scalar),
    );
    assert_eq!(
        candidate(empty_block(
            vec![f.store(OUTPUT, zero, f.path(45, ELEMENT, f.scalar))],
            None
        )),
        None
    );
}

#[test]
fn host_lane_copy_plan_requires_both_planner_and_nontrapping_body() {
    let f = Fixture::new();
    let body = || {
        empty_block(
            vec![f.store(OUTPUT, f.coordinate(), f.path(42, ELEMENT, f.scalar))],
            None,
        )
    };
    let mut copy = f.lane_loop(body());
    let result = super::host_lane_copy_plan(&copy, &f.types, &f.interner).unwrap();
    assert_eq!(
        result.copy,
        super::HostLaneCopy {
            source: INPUT,
            destination: OUTPUT
        }
    );
    assert!(
        matches!(plan(&f, &copy), HostLanePlan::Parallel { min_parallel_lanes, .. } if min_parallel_lanes == result.min_parallel_lanes)
    );

    // A sequential loop has the same copy body but must not become a host launch.
    let HirExpressionKind::For { filum, .. } = &mut copy.kind else {
        unreachable!()
    };
    *filum = None;
    assert_eq!(
        super::host_lane_copy_plan(&copy, &f.types, &f.interner),
        None
    );

    // An indexed third input is structurally admitted by the broad planner,
    // but can trap before a lane store.
    let trapping = f.lane_loop(empty_block(
        vec![f.store(
            OUTPUT,
            f.coordinate(),
            f.index(31, DefId(15), f.coordinate()),
        )],
        None,
    ));
    assert!(matches!(plan(&f, &trapping), HostLanePlan::Parallel { .. }));
    assert_eq!(
        super::host_lane_copy_plan(&trapping, &f.types, &f.interner),
        None
    );

    // A mutable binder changes per-lane semantics and is not the proven copy.
    let mut mutable = f.lane_loop(body());
    let HirExpressionKind::For {
        mutable: binder_mutable,
        ..
    } = &mut mutable.kind
    else {
        unreachable!()
    };
    *binder_mutable = true;
    assert_eq!(
        super::host_lane_copy_plan(&mutable, &f.types, &f.interner),
        None
    );
}

#[test]
fn host_lane_copy_candidate_does_not_claim_disjointness() {
    let f = Fixture::new();
    let body = empty_block(
        vec![f.store(INPUT, f.coordinate(), f.path(42, ELEMENT, f.scalar))],
        None,
    );
    let loop_expr = f.lane_loop(body);
    assert_eq!(
        super::host_lane_copy_candidate(&loop_expr, &f.types),
        Some(super::HostLaneCopy {
            source: INPUT,
            destination: INPUT
        })
    );
    // The combined structural plan likewise does not claim storage disjointness.
    assert_eq!(
        super::host_lane_copy_plan(&loop_expr, &f.types, &f.interner)
            .unwrap()
            .copy
            .source,
        INPUT
    );
}
