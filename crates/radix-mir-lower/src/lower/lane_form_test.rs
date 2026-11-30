//! Whole-grid reduction result-cell admission pins, and the binder-conversion
//! prelude/raw-binding gates on the lane specialization routes.

use super::*;
use crate::lower::lane_form::LaneRegion;
use radix_hir::{HirArrayElement, HirId, HirLiteral, HirRangeKind, HirReductionOp, HirStatement, HirStatementKind};
use radix_types::{NumericWidth, Primitive as TypesPrimitive};

const PRELUDE_REFUSAL_ISSUE: &str = "unsupported_mir_lowering_reduction_binder_conversion_prelude_not_yet";

/// A typed, one-axis device grid reduction fixture: source `[4] f32`, result `f32`.
struct GridReductionFixture {
    types: TypeTable,
    result_ty: TypeId,
    tensor_ty: TypeId,
    source_def: DefId,
    coordinate_def: DefId,
}

impl GridReductionFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        crate::lower::lane_form::ensure_lane_word_type(&mut types);
        let result_ty = types.sized_numeric(TypesPrimitive::Fractus, NumericWidth::F32);
        let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
        let axis = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
        let tensor_ty = types.intern(Type::Tensor(result_ty, axis));
        Self { types, result_ty, tensor_ty, source_def: DefId(90), coordinate_def: DefId(91) }
    }

    /// An ungrouped device reduction over the typed source with the requested carried fields.
    fn reduction(&self, prelude: Vec<HirStatement>, raw_binding: Option<(DefId, Symbol)>) -> HirExpression {
        let span = Span::default();
        let source = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(self.source_def),
            ty: Some(self.tensor_ty),
            span,
        };
        HirExpression {
            id: HirId(2),
            ty: Some(self.result_ty),
            span,
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(source),
                lockstep: vec![],
                coordinates: vec![(self.coordinate_def, Symbol(3))],
                walk_coordinates: vec![],
                group: None,
                filum: true,
                binding: None,
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude,
                raw_binding,
            },
        }
    }

    fn literal(&self, id: HirId) -> HirExpression {
        HirExpression {
            id,
            kind: HirExpressionKind::Literal(HirLiteral::Float(0.0)),
            ty: Some(self.result_ty),
            span: Span::default(),
        }
    }

    /// A builder with an entry block and the reduction source bound to its tensor local.
    fn bound_builder(&self) -> FunctionBuilder<'_> {
        let mut builder = FunctionBuilder::new(&self.types);
        builder.add_test_binding(self.source_def, MirType::semantic(self.tensor_ty), false);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        builder
    }
}

fn store_site() -> radix_hir::HirStoreSite {
    radix_hir::HirStoreSite {
        kind: radix_hir::HirStoreKind::Assignment,
        slot: Some(Symbol(21)),
        inferred_from: None,
        inferred_text: None,
    }
}

/// The two ways a reduction can carry binder-conversion state.
fn carried_fields() -> Vec<(Vec<HirStatement>, Option<(radix_hir::DefId, radix_lexer::Symbol)>)> {
    let span = Span::default();
    vec![
        (vec![HirStatement { id: HirId(5), kind: HirStatementKind::Tacet, span }], None),
        (Vec::new(), Some((radix_hir::DefId(6), radix_lexer::Symbol(7)))),
    ]
}

#[test]
fn a_whole_grid_reduction_result_cell_takes_a_scalar_or_an_optional_scalar() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(TypesPrimitive::Numerus, NumericWidth::I32);
    let value = types.sized_numeric(TypesPrimitive::Fractus, NumericWidth::F32);
    let flag = types.primitive(TypesPrimitive::Bivalens);
    let none = types.primitive(TypesPrimitive::Nihil);
    let optional_index = types.option(index);
    let optional_value = types.intern(Type::Union(vec![value, none]));
    let optional_flag = types.intern(Type::Union(vec![flag, none]));
    let aliased_value = types.intern(Type::Alias(DefId(1), optional_value));
    let tuple = types.intern(Type::Tuple(vec![index, value]));
    assert!(grid_result_form(&types, index));
    assert!(grid_result_form(&types, value));
    assert!(grid_result_form(&types, optional_index));
    assert!(grid_result_form(&types, optional_value));
    assert!(grid_result_form(&types, optional_flag));
    assert!(grid_result_form(&types, aliased_value));
    assert!(!grid_result_form(&types, tuple));

    // A sized numeric spelling reaches this admission but the kernel ABI has no scalar cell
    // for it, so signature synthesis refuses the payload by name. This pins where the two
    // predicates disagree rather than leaving it to a launch.
    let sized = types.sized_numeric(TypesPrimitive::Numerus, NumericWidth::I16);
    let optional_sized = types.intern(Type::Union(vec![sized, none]));
    assert!(grid_result_form(&types, sized));
    assert!(grid_result_form(&types, optional_sized));
}

/// The coalesce route early-returns into the probe, so the probe itself must
/// refuse carried binder-conversion fields by name: a plain decline would be
/// silent. A typed reduction with nothing carried specializes on the same route.
#[test]
fn coalesce_route_refuses_carried_fields_and_specializes_without_them() {
    let fixture = GridReductionFixture::new();
    for (prelude, raw_binding) in carried_fields() {
        let reduction = fixture.reduction(prelude, raw_binding);
        let mut builder = fixture.bound_builder();
        let identity = fixture.literal(HirId(3));
        let outer = fixture.literal(HirId(4));
        assert!(
            builder
                .lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid)
                .is_none()
        );
        assert_eq!(
            builder.errors.len(),
            1,
            "the early-returning coalesce probe must refuse by name: {:?}",
            builder.errors
        );
        assert_eq!(builder.errors[0].issue, PRELUDE_REFUSAL_ISSUE);
        assert_eq!(builder.errors[0].span, reduction.span);
    }

    // Control: the same typed route with nothing carried lowers the grid node.
    let reduction = fixture.reduction(Vec::new(), None);
    let mut builder = fixture.bound_builder();
    let identity = fixture.literal(HirId(5));
    let outer = fixture.literal(HirId(6));
    let lowered = builder.lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid);
    assert!(
        lowered.is_some(),
        "an empty prelude and no raw binding must specialize, not refuse: {:?}",
        builder.errors
    );
    assert!(
        builder.errors.is_empty(),
        "the coalesce control must lower cleanly: {:?}",
        builder.errors
    );
}

/// The implicit-store route declines silently, so its caller must fall back to
/// ordinary conversion and reach the ordinary gate: exactly one named refusal,
/// not a discarded field. A typed reduction with nothing carried specializes on
/// the same route.
#[test]
fn grid_store_route_refuses_carried_fields_through_the_fallback_and_specializes_without_them() {
    let fixture = GridReductionFixture::new();
    for (prelude, raw_binding) in carried_fields() {
        let reduction = fixture.reduction(prelude, raw_binding);
        let mut builder = fixture.bound_builder();
        builder.device.lane = Some(LaneRegion {
            id: reduction.id,
            lane: MirLocalId(100),
            coordinate_locals: None,
            source_local: None,
            source_field: None,
            returned_grid_reduction: false,
        });
        let lowered =
            builder.visit_conversio_expr(&reduction, fixture.result_ty, &[], None, Some(store_site()), &reduction);
        assert!(lowered.is_none(), "the carried fields must refuse the store route");
        assert_eq!(
            builder.errors.len(),
            1,
            "the store decline must fall through to exactly one ordinary-gate refusal: {:?}",
            builder.errors
        );
        assert_eq!(builder.errors[0].issue, PRELUDE_REFUSAL_ISSUE);
        assert_eq!(builder.errors[0].span, reduction.span);
    }

    // Control: the same typed route with nothing carried lowers the grid node.
    let reduction = fixture.reduction(Vec::new(), None);
    let mut builder = fixture.bound_builder();
    builder.device.lane = Some(LaneRegion {
        id: reduction.id,
        lane: MirLocalId(100),
        coordinate_locals: None,
        source_local: None,
        source_field: None,
        returned_grid_reduction: false,
    });
    let lowered =
        builder.visit_conversio_expr(&reduction, fixture.result_ty, &[], None, Some(store_site()), &reduction);
    assert!(
        lowered.is_some(),
        "an empty prelude and no raw binding must specialize, not refuse: {:?}",
        builder.errors
    );
    assert!(
        builder.errors.is_empty(),
        "the store control must lower cleanly: {:?}",
        builder.errors
    );
}

/// The contraction recognizer must keep recognizing supported matrix-product
/// lane loops (empty fields) and decline loops whose nested reduction carries
/// binder-conversion state, without emitting: the nested reduction then falls
/// to the ordinary walk and its gate.
#[test]
fn contraction_recognition_declines_carried_fields_and_keeps_supported_loops() {
    use radix_hir::HirIteraMode;
    use radix_lexer::Span as SpanType;
    use radix_types::{IndexExpr, NumericWidth as Width, Primitive as Prim};
    let mut types = TypeTable::new();
    let span = SpanType::default();
    // Shapes: Y [3, 4], X [3, 8], W [8, 4], one f32 element; the range walks K = 8.
    let (a, b, k_extent) = (
        types.intern_index(IndexExpr::Literal(3)),
        types.intern_index(IndexExpr::Literal(4)),
        types.intern_index(IndexExpr::Literal(8)),
    );
    let f32_ty = types.sized_numeric(Prim::Fractus, Width::F32);
    let i32_ty = types.sized_numeric(Prim::Numerus, Width::I32);
    let index_list_ty = types.array(i32_ty);
    let vacuum_ty = types.primitive(Prim::Vacuum);
    let mut tensor = |rows: radix_types::IndexId, columns: radix_types::IndexId| {
        let shape = types.intern_index(IndexExpr::Tuple(vec![rows, columns]));
        types.intern(Type::Tensor(f32_ty, shape))
    };
    let y_ty = tensor(a, b);
    let x_ty = tensor(a, k_extent);
    let w_ty = tensor(k_extent, b);
    let (p, q, k, y, x, w) = (
        radix_hir::DefId(1),
        radix_hir::DefId(2),
        radix_hir::DefId(3),
        radix_hir::DefId(4),
        radix_hir::DefId(5),
        radix_hir::DefId(6),
    );
    let path = |id: HirId, def: radix_hir::DefId, ty: Option<TypeId>| HirExpression {
        id,
        kind: HirExpressionKind::Path(def),
        ty,
        span,
    };
    let indexed = |id: HirId,
                   object: radix_hir::DefId,
                   first: radix_hir::DefId,
                   second: radix_hir::DefId,
                   ty: Option<TypeId>|
     -> HirExpression {
        HirExpression {
            id,
            kind: HirExpressionKind::Index(
                Box::new(path(HirId(id.0 + 10), object, ty)),
                Box::new(HirExpression {
                    id: HirId(id.0 + 20),
                    kind: HirExpressionKind::Array(vec![
                        HirArrayElement::Expr(path(HirId(id.0 + 30), first, Some(i32_ty))),
                        HirArrayElement::Expr(path(HirId(id.0 + 40), second, Some(i32_ty))),
                    ]),
                    ty: Some(index_list_ty),
                    span,
                }),
            ),
            ty,
            span,
        }
    };
    let int = |id: HirId, value: u64| HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span,
    };
    let loop_with =
        |prelude: Vec<HirStatement>, raw_binding: Option<(radix_hir::DefId, radix_lexer::Symbol)>| -> HirExpression {
            let term_body = HirBlock {
                statements: vec![HirStatement {
                    id: HirId(70),
                    kind: HirStatementKind::Redde(Some(HirExpression {
                        id: HirId(71),
                        kind: HirExpressionKind::Binary(
                            HirBinOp::Mul,
                            Box::new(indexed(HirId(72), x, p, k, Some(x_ty))),
                            Box::new(indexed(HirId(73), w, k, q, Some(w_ty))),
                        ),
                        ty: None,
                        span,
                    })),
                    span,
                }],
                expr: None,
                span,
                breakable: None,
                end: None,
            };
            let reduction = HirExpression {
                id: HirId(60),
                ty: Some(f32_ty),
                span,
                kind: HirExpressionKind::Reduction {
                    op: HirReductionOp::Sum,
                    source: Box::new(HirExpression {
                        id: HirId(61),
                        kind: HirExpressionKind::Intervallum {
                            start: Box::new(int(HirId(62), 0)),
                            end: Box::new(int(HirId(63), 8)),
                            step: None,
                            implied_start: false,
                            kind: HirRangeKind::Exclusive,
                        },
                        ty: None,
                        span,
                    }),
                    lockstep: vec![],
                    coordinates: vec![],
                    walk_coordinates: vec![],
                    group: None,
                    filum: false,
                    binding: Some((k, radix_lexer::Symbol(11))),
                    filter: None,
                    body: Some(term_body),
                    identity: None,
                    mutable: false,
                    prelude,
                    raw_binding,
                },
            };
            HirExpression {
                id: HirId(50),
                ty: Some(vacuum_ty),
                span,
                kind: HirExpressionKind::Itera {
                    mode: HirIteraMode::Ex,
                    coordinates: vec![(p, radix_lexer::Symbol(12)), (q, radix_lexer::Symbol(13))],
                    filum: Some(1),
                    binding: p,
                    binding_name: radix_lexer::Symbol(12),
                    binding_ty: None,
                    iter: Box::new(path(HirId(51), y, Some(y_ty))),
                    body: HirBlock {
                        statements: vec![HirStatement {
                            id: HirId(52),
                            kind: HirStatementKind::Expr(HirExpression {
                                id: HirId(53),
                                kind: HirExpressionKind::Assign(
                                    Box::new(indexed(HirId(54), y, p, q, Some(f32_ty))),
                                    Box::new(reduction),
                                ),
                                ty: Some(vacuum_ty),
                                span,
                            }),
                            span,
                        }],
                        expr: None,
                        span,
                        breakable: None,
                        end: None,
                    },
                    mutable: false,
                },
            }
        };

    for (prelude, raw_binding) in carried_fields() {
        let loop_expr = loop_with(prelude, raw_binding);
        let builder = FunctionBuilder::new(&types);
        assert!(builder.contraction(&loop_expr).is_none());
        assert!(
            builder.errors.is_empty(),
            "the recognizer declines silently; the nested reduction reaches the ordinary gate: {:?}",
            builder.errors
        );

        // The enclosing route: the decline must fall through the ordinary loop walk
        // to exactly one named refusal from the nested reduction's gate.
        let mut builder = FunctionBuilder::new(&types);
        builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
        builder.add_test_binding(y, MirType::semantic(y_ty), false);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let HirExpressionKind::Itera { mode, coordinates, binding, binding_name, iter, body, .. } = &loop_expr.kind
        else {
            panic!("the fixture is an iteration");
        };
        builder.lower_itera_expr(*mode, coordinates, *binding, *binding_name, false, iter, body, &loop_expr);
        let issues: Vec<&str> = builder
            .errors
            .iter()
            .map(|error| error.issue.as_str())
            .collect();
        assert_eq!(
            issues,
            vec![PRELUDE_REFUSAL_ISSUE],
            "the contraction decline must fall through to exactly one ordinary-gate refusal: {:?}",
            builder.errors
        );
        assert_eq!(builder.errors[0].span, span);
    }

    // Control: the same loop with nothing carried stays recognized, so the
    // supported specialization route is intact.
    let loop_expr = loop_with(Vec::new(), None);
    let builder = FunctionBuilder::new(&types);
    let got = builder
        .contraction(&loop_expr)
        .expect("a supported empty-field matrix-product loop must stay recognized");
    let def = |expr: &HirExpression, want: u32| matches!(&expr.kind, HirExpressionKind::Path(radix_hir::DefId(v)) if *v == want);
    assert!(def(got.y, 4) && def(got.x, 5) && def(got.w, 6));

    // Control: the enclosing route must specialize the same loop end to end.
    // The recognizer's match hands `lower_contraction` the product, and the
    // copy `y ⇇ x ⋅ w` must lower with the operands bound and no error.
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
    builder.add_test_binding(y, MirType::semantic(y_ty), false);
    builder.add_test_binding(w, MirType::semantic(w_ty), false);
    builder.add_test_binding(x, MirType::semantic(x_ty), false);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let HirExpressionKind::Itera { mode, coordinates, binding, binding_name, iter, body, .. } = &loop_expr.kind else {
        panic!("the fixture is an iteration");
    };
    let lowered = builder.lower_itera_expr(*mode, coordinates, *binding, *binding_name, false, iter, body, &loop_expr);
    assert!(
        lowered.is_some(),
        "an empty prelude and no raw binding must specialize through lower_contraction: {:?}",
        builder.errors
    );
    assert!(
        builder.errors.is_empty(),
        "the contraction control must lower cleanly: {:?}",
        builder.errors
    );
    // The contraction emits only the product and copy calls into the entry block;
    // a silent fallback to the ordinary `itera ex` loop walk would seal loop CFG.
    assert_eq!(
        builder.blocks.len(),
        1,
        "the contraction specialization must not fall back to an ordinary loop"
    );
}
