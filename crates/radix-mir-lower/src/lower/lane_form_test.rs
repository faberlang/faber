//! Whole-grid reduction result-cell admission pins, and the binder-conversion
//! prelude/raw-binding gates on the lane specialization routes.

use super::*;
use crate::lower::lane_form::LaneRegion;
use radix_hir::{HirArrayElement, HirId, HirLiteral, HirRangeKind, HirReductionOp, HirStatement, HirStatementKind};
use radix_types::{NumericWidth, Primitive as TypesPrimitive};

const PRELUDE_REFUSAL_ISSUE: &str = "unsupported_mir_lowering_reduction_binder_conversion_prelude_not_yet";
const WITHOUT_TERM_BODY_ISSUE: &str = "unsupported_mir_lowering_reduction_binder_conversion_without_a_term_body";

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
        Self::with_element(
            (TypesPrimitive::Float, NumericWidth::F32),
            (TypesPrimitive::Float, NumericWidth::F32),
        )
    }

    /// A fixture whose raw tensor element and carried result type are given: a binder
    /// conversion reads the raw element and converts it into the result type, so a
    /// non-float target or a differing element width is expressible.
    fn with_element(element: (TypesPrimitive, NumericWidth), result: (TypesPrimitive, NumericWidth)) -> Self {
        let mut types = TypeTable::new();
        crate::lower::lane_form::ensure_lane_word_type(&mut types);
        let element_ty = types.sized_numeric(element.0, element.1);
        let result_ty = types.sized_numeric(result.0, result.1);
        let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
        let axis = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
        let tensor_ty = types.intern(Type::Tensor(element_ty, axis));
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
                filum: Some(radix_hir::HirFilumDirective::Lane),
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

    /// A well-shaped binder conversion: the raw element binder converts through a
    /// prelude local into the authored binder, and a term body yields the converted
    /// binder, so the conversion is shaped exactly as the checker emits one.
    fn reduction_with_conversion(&self) -> HirExpression {
        self.reduction_with_raw_element(self.result_ty)
    }

    /// The same shaped conversion with the raw element binder typed `raw_ty`, the
    /// tensor element the checker binds before the conversion widens or narrows it.
    fn reduction_with_raw_element(&self, raw_ty: TypeId) -> HirExpression {
        let span = Span::default();
        let source = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(self.source_def),
            ty: Some(self.tensor_ty),
            span,
        };
        let authored = (DefId(92), Symbol(8));
        let raw = (DefId(93), Symbol(9));
        let prelude = vec![HirStatement {
            id: HirId(10),
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id: authored.0,
                name: authored.1,
                ty: Some(self.result_ty),
                init: Some(HirExpression {
                    id: HirId(11),
                    kind: HirExpressionKind::Conversion {
                        source: Box::new(HirExpression {
                            id: HirId(12),
                            kind: HirExpressionKind::Path(raw.0),
                            ty: Some(raw_ty),
                            span,
                        }),
                        target: radix_hir::HirConversionTarget::Type(self.result_ty),
                        params: Vec::new(),
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    ty: Some(self.result_ty),
                    span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        }];
        let body = HirBlock::simple(
            vec![HirStatement {
                id: HirId(13),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(14),
                    kind: HirExpressionKind::Path(authored.0),
                    ty: Some(self.result_ty),
                    span,
                })),
                span,
            }],
            None,
            span,
        );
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
                filum: Some(radix_hir::HirFilumDirective::Lane),
                binding: Some(authored),
                filter: None,
                body: Some(body),
                identity: None,
                mutable: false,
                prelude,
                raw_binding: Some(raw),
            },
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
        (vec![HirStatement { id: HirId(5), kind: HirStatementKind::Pass, span }], None),
        (Vec::new(), Some((radix_hir::DefId(6), radix_lexer::Symbol(7)))),
    ]
}

#[test]
fn a_whole_grid_reduction_result_cell_takes_a_scalar_or_an_optional_scalar() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(TypesPrimitive::Int, NumericWidth::I32);
    let value = types.sized_numeric(TypesPrimitive::Float, NumericWidth::F32);
    let flag = types.primitive(TypesPrimitive::Bool);
    let none = types.primitive(TypesPrimitive::None);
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
    let sized = types.sized_numeric(TypesPrimitive::Int, NumericWidth::I16);
    let optional_sized = types.intern(Type::Union(vec![sized, none]));
    assert!(grid_result_form(&types, sized));
    assert!(grid_result_form(&types, optional_sized));
}

#[test]
fn grid_arg_coordinate_form_requires_matching_uniform_sized_integers() {
    use crate::lower::lane_form::grid_arg_coordinate_form;
    let GridReductionFixture { mut types, result_ty: f32_ty, .. } = GridReductionFixture::new();
    let integer = types
        .types()
        .iter()
        .find_map(|ty| match ty {
            Type::SizedNumeric(primitive, NumericWidth::U32) => Some(*primitive),
            _ => None,
        })
        .expect("fixture interns the lane word");
    let i32_ty = types.sized_numeric(integer, NumericWidth::I32);
    let i64_ty = types.sized_numeric(integer, NumericWidth::I64);
    let decimal_ty = types.sized_numeric(integer, NumericWidth::D64);
    let alias = types.intern(Type::Alias(DefId(1), i32_ty));
    let tuple = types.intern(Type::Tuple(vec![i32_ty, alias]));
    let optional = types.option(tuple);
    let alias_optional = types.intern(Type::Alias(DefId(2), optional));
    let mixed = types.intern(Type::Tuple(vec![i32_ty, i64_ty]));
    let floats = types.intern(Type::Tuple(vec![f32_ty, f32_ty]));
    let decimals = types.intern(Type::Tuple(vec![decimal_ty, decimal_ty]));
    let singleton = types.intern(Type::Tuple(vec![i32_ty]));
    assert!(grid_arg_coordinate_form(&types, tuple, 2));
    assert!(grid_arg_coordinate_form(&types, alias_optional, 2));
    assert!(!grid_arg_coordinate_form(&types, tuple, 3));
    assert!(!grid_arg_coordinate_form(&types, mixed, 2));
    assert!(!grid_arg_coordinate_form(&types, floats, 2));
    assert!(!grid_arg_coordinate_form(&types, decimals, 2));
    assert!(!grid_arg_coordinate_form(&types, singleton, 1));
}

/// The coalesce route early-returns into the probe, so the probe itself must
/// refuse carried binder-conversion fields by name: a plain decline would be
/// silent. A typed reduction with nothing carried specializes on the same route.
#[test]
fn coalesce_route_refuses_carried_fields_and_specializes_without_them() {
    let fixture = GridReductionFixture::new();
    for (prelude, raw_binding) in carried_fields() {
        let reduction = fixture.reduction(prelude.clone(), raw_binding);
        let mut builder = fixture.bound_builder();
        let identity = fixture.literal(HirId(3));
        let outer = fixture.literal(HirId(4));
        assert!(
            builder
                .lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid)
                .is_none()
        );
        // A raw binder without its prelude is malformed metadata: the gate refuses
        // it by name. A nonempty prelude is well-shaped but has no term body to
        // feed here, so the conversion gate owns that refusal instead.
        let expected = if prelude.is_empty() {
            PRELUDE_REFUSAL_ISSUE
        } else {
            WITHOUT_TERM_BODY_ISSUE
        };
        assert_eq!(
            builder.errors.len(),
            1,
            "the early-returning coalesce probe must refuse by name: {:?}",
            builder.errors
        );
        assert_eq!(builder.errors[0].issue, expected);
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

    // A well-shaped conversion forwards through the probe: the grid node lowers with a
    // synthetic term function whose element parameter is the raw binder and whose body
    // runs the prelude local ahead of the term.
    let reduction = fixture.reduction_with_conversion();
    let mut builder = fixture.bound_builder();
    let identity = fixture.literal(HirId(7));
    let outer = fixture.literal(HirId(8));
    let lowered = builder.lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid);
    assert!(
        lowered.is_some(),
        "a well-shaped conversion must specialize through the grid node: {:?}",
        builder.errors
    );
    assert!(
        builder.errors.is_empty(),
        "the conversion coalesce must lower cleanly: {:?}",
        builder.errors
    );
    let node = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::ThreadReduce(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .map(|op| (op.term_captures, op.term_binder, op.term_binder_name))
        .expect("the conversion coalesce lowers a FilumReduce node");
    let (term_captures, term_binder, term_binder_name) = node;
    assert!(term_captures.is_some(), "the term runs as a helper function");
    assert_eq!(term_binder_name, Some(Symbol(9)), "the node names the raw binder");
    let functions = builder.take_synthetic_functions();
    let function = functions
        .iter()
        .find(|function| function.return_ty == MirType::semantic(fixture.result_ty))
        .expect("the grid node carries a synthetic term function");
    let element_param = function
        .params
        .last()
        .expect("the term function has an element parameter");
    assert_eq!(element_param.name, Some(Symbol(9)), "the element parameter is the raw binder");
    assert_eq!(term_binder, element_param.local);
    assert!(
        function
            .locals
            .iter()
            .any(|local| local.name == Some(Symbol(8))),
        "the prelude declares the authored binder inside the helper: {:?}",
        function.locals
    );
    assert!(
        function.blocks.iter().any(|block| {
            block.statements.iter().any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                        if conversion.target_ty == MirType::semantic(fixture.result_ty)))
            })
        }),
        "the helper runs the conversion ahead of the term"
    );
    // A fallible conversion also passes through the term helper.
    let mut fallible = fixture.reduction_with_conversion();
    if let HirExpressionKind::Reduction { prelude, .. } = &mut fallible.kind {
        if let HirStatementKind::Local(local) = &mut prelude[0].kind {
            if let Some(HirExpression { kind: HirExpressionKind::Conversion { recovery, .. }, .. }) = &mut local.init {
                *recovery = Some(Box::new(fixture.literal(HirId(15))));
            } else {
                panic!("expected conversion")
            }
        } else {
            panic!("expected local")
        }
    } else {
        panic!("expected reduction")
    }
    let mut builder = fixture.bound_builder();
    assert!(
        builder
            .lower_grid_reduce_coalesce(&fallible, &identity, &outer, MirFilumForm::Grid)
            .is_some(),
        "{:?}",
        builder.errors
    );
    let functions = builder.take_synthetic_functions();
    assert!(functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|stmt|
        matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(&call.intrinsic, MirIntrinsic::Convert(c) if c.recovery.is_some()))));
}

#[test]
fn conversion_prelude_for_another_binder_is_refused() {
    let fixture = GridReductionFixture::new();
    let mut reduction = fixture.reduction_with_conversion();
    if let HirExpressionKind::Reduction { prelude, .. } = &mut reduction.kind {
        if let HirStatementKind::Local(local) = &mut prelude[0].kind {
            local.def_id = DefId(999);
        }
    }
    let mut builder = fixture.bound_builder();
    let identity = fixture.literal(HirId(7));
    let outer = fixture.literal(HirId(8));
    assert!(
        builder
            .lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid)
            .is_none()
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(builder.errors[0].issue, PRELUDE_REFUSAL_ISSUE);
}

#[test]
fn rounding_hint_reaches_the_grid_term_but_other_hints_remain_gated() {
    for (target, hint, admitted) in [
        (TypesPrimitive::Int, "floor", true),
        (TypesPrimitive::Int, "ceil", true),
        (TypesPrimitive::Int, "half_even", true),
        (TypesPrimitive::Int, "trunc", true),
        (TypesPrimitive::Float, "floor", false),
        (TypesPrimitive::Int, "unknown", false),
    ] {
        let mut fixture = GridReductionFixture::with_element(
            (TypesPrimitive::Float, NumericWidth::F32),
            (
                target,
                if target == TypesPrimitive::Int {
                    NumericWidth::I32
                } else {
                    NumericWidth::F32
                },
            ),
        );
        let raw = fixture
            .types
            .sized_numeric(TypesPrimitive::Float, NumericWidth::F32);
        let mut reduction = fixture.reduction_with_raw_element(raw);
        let HirExpressionKind::Reduction { prelude, .. } = &mut reduction.kind else {
            panic!()
        };
        let HirStatementKind::Local(local) = &mut prelude[0].kind else {
            panic!()
        };
        let Some(HirExpression { kind: HirExpressionKind::Conversion { params, .. }, .. }) = &mut local.init else {
            panic!()
        };
        let mut interner = radix_lexer::Interner::new();
        let hint = interner.intern(hint);
        params.push(hint);
        let mut builder = fixture.bound_builder();
        builder.context.interner = Some(&interner);
        let identity = fixture.literal(HirId(7));
        let outer = fixture.literal(HirId(8));
        let result = builder.lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid);
        assert_eq!(result.is_some(), admitted, "{:?}", builder.errors);
        if admitted {
            let functions = builder.take_synthetic_functions();
            assert!(functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|stmt|
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(&call.intrinsic, MirIntrinsic::Convert(c) if c.params == [hint]))));
        } else {
            assert_eq!(builder.errors[0].issue, PRELUDE_REFUSAL_ISSUE);
        }
    }
}

#[test]
fn f32_to_i64_binder_conversion_admits_only_floor_rounding() {
    for (source, hint, admitted) in [
        (NumericWidth::F32, "floor", true),
        (NumericWidth::F32, "ceil", false),
        (NumericWidth::F32, "half_even", false),
        (NumericWidth::F32, "trunc", false),
        (NumericWidth::F64, "ceil", true),
        (NumericWidth::F64, "half_even", true),
        (NumericWidth::F64, "trunc", true),
    ] {
        let mut fixture = GridReductionFixture::with_element(
            (TypesPrimitive::Float, source),
            (TypesPrimitive::Int, NumericWidth::I64),
        );
        let raw = fixture.types.sized_numeric(TypesPrimitive::Float, source);
        let mut reduction = fixture.reduction_with_raw_element(raw);
        let HirExpressionKind::Reduction { prelude, .. } = &mut reduction.kind else {
            panic!()
        };
        let HirStatementKind::Local(local) = &mut prelude[0].kind else {
            panic!()
        };
        let Some(HirExpression { kind: HirExpressionKind::Conversion { params, .. }, .. }) = &mut local.init else {
            panic!()
        };
        let mut interner = radix_lexer::Interner::new();
        let hint = interner.intern(hint);
        params.push(hint);
        let mut builder = fixture.bound_builder();
        builder.context.interner = Some(&interner);
        let identity = fixture.literal(HirId(7));
        let outer = fixture.literal(HirId(8));
        let result = builder.lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid);
        assert_eq!(result.is_some(), admitted, "{source:?} {hint:?}: {:?}", builder.errors);
        if admitted {
            let functions = builder.take_synthetic_functions();
            assert!(functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|stmt|
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(&call.intrinsic, MirIntrinsic::Convert(c) if c.params == [hint]))));
        } else {
            assert_eq!(builder.errors[0].issue, PRELUDE_REFUSAL_ISSUE);
        }
    }
}

#[test]
fn a_float_narrowing_binder_conversion_reaches_the_grid_node() {
    let mut fixture = GridReductionFixture::with_element(
        (TypesPrimitive::Float, NumericWidth::F64),
        (TypesPrimitive::Float, NumericWidth::F32),
    );
    let raw = fixture
        .types
        .sized_numeric(TypesPrimitive::Float, NumericWidth::F64);
    let reduction = fixture.reduction_with_raw_element(raw);
    let mut builder = fixture.bound_builder();
    let identity = fixture.literal(HirId(7));
    let outer = fixture.literal(HirId(8));
    assert!(
        builder
            .lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid)
            .is_some(),
        "{:?}",
        builder.errors
    );
    assert!(builder.errors.is_empty());
}

/// Integer and floating conversions both reach the node helper.
#[test]
fn an_int_to_int_binder_conversion_and_widening_pass_the_node_gate() {
    let mut fixture = GridReductionFixture::with_element(
        (TypesPrimitive::Int, NumericWidth::I8),
        (TypesPrimitive::Int, NumericWidth::U8),
    );
    let raw_i8 = fixture
        .types
        .sized_numeric(TypesPrimitive::Int, NumericWidth::I8);
    let reduction = fixture.reduction_with_raw_element(raw_i8);
    let mut builder = fixture.bound_builder();
    let identity = fixture.literal(HirId(7));
    let outer = fixture.literal(HirId(8));
    assert!(
        builder
            .lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid)
            .is_some(),
        "{:?}",
        builder.errors
    );
    assert!(builder.errors.is_empty());

    // Control: the same byte source through a safe i8→f32 widening still takes
    // the node, with the raw binder as the element parameter.
    let mut widening = GridReductionFixture::with_element(
        (TypesPrimitive::Int, NumericWidth::I8),
        (TypesPrimitive::Float, NumericWidth::F32),
    );
    let raw_i8 = widening
        .types
        .sized_numeric(TypesPrimitive::Int, NumericWidth::I8);
    let reduction = widening.reduction_with_raw_element(raw_i8);
    let mut builder = widening.bound_builder();
    let identity = widening.literal(HirId(7));
    let outer = widening.literal(HirId(8));
    let lowered = builder.lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid);
    assert!(
        lowered.is_some(),
        "a safe signed→float widening must still specialize: {:?}",
        builder.errors
    );
    assert!(
        builder.errors.is_empty(),
        "the widening control must lower cleanly: {:?}",
        builder.errors
    );
    let (term_captures, term_binder, term_binder_name) = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::ThreadReduce(op) => Some((op.term_captures, op.term_binder, op.term_binder_name)),
                _ => None,
            },
            _ => None,
        })
        .expect("the widening control lowers a FilumReduce node");
    assert!(term_captures.is_some(), "the term runs as a helper function");
    assert_eq!(term_binder_name, Some(Symbol(9)), "the node names the raw binder");
    let function = builder
        .take_synthetic_functions()
        .into_iter()
        .find(|function| {
            function
                .params
                .last()
                .is_some_and(|param| param.local == term_binder)
        })
        .expect("the widening node carries the raw-element term function");
    assert!(
        function.blocks.iter().any(|block| {
            block.statements.iter().any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                        if conversion.target_ty == MirType::semantic(widening.result_ty)))
            })
        }),
        "the helper widens the raw i8 element ahead of the term"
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
        let reduction = fixture.reduction(prelude.clone(), raw_binding);
        let mut builder = fixture.bound_builder();
        builder.device.lane = Some(LaneRegion {
            id: reduction.id,
            mode: radix_hir::HirFilumMode::Lane,
            lane: MirLocalId(100),
            coordinate_locals: None,
            source_local: None,
            source_field: None,
            head_product: false,
            returned_grid_reduction: false,
        });
        let lowered =
            builder.visit_conversio_expr(&reduction, fixture.result_ty, &[], None, Some(store_site()), &reduction);
        assert!(lowered.is_none(), "the carried fields must refuse the store route");
        // A raw binder without its prelude is refused by the ordinary gate; a
        // nonempty prelude is well-shaped but has no term body here, so the
        // conversion gate refuses it instead. Either way: one named refusal.
        let expected = if prelude.is_empty() {
            PRELUDE_REFUSAL_ISSUE
        } else {
            WITHOUT_TERM_BODY_ISSUE
        };
        assert_eq!(
            builder.errors.len(),
            1,
            "the store decline must fall through to exactly one ordinary-gate refusal: {:?}",
            builder.errors
        );
        assert_eq!(builder.errors[0].issue, expected);
        assert_eq!(builder.errors[0].span, reduction.span);
    }

    // Control: the same typed route with nothing carried lowers the grid node.
    let reduction = fixture.reduction(Vec::new(), None);
    let mut builder = fixture.bound_builder();
    builder.device.lane = Some(LaneRegion {
        id: reduction.id,
        mode: radix_hir::HirFilumMode::Lane,
        lane: MirLocalId(100),
        coordinate_locals: None,
        source_local: None,
        source_field: None,
        head_product: false,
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

    // A well-shaped conversion forwards through the store route too: the implicit store
    // specializes the grid node with the conversion instead of declining.
    let reduction = fixture.reduction_with_conversion();
    let mut builder = fixture.bound_builder();
    builder.device.lane = Some(LaneRegion {
        id: reduction.id,
        mode: radix_hir::HirFilumMode::Lane,
        lane: MirLocalId(100),
        coordinate_locals: None,
        source_local: None,
        source_field: None,
        head_product: false,
        returned_grid_reduction: false,
    });
    let lowered =
        builder.visit_conversio_expr(&reduction, fixture.result_ty, &[], None, Some(store_site()), &reduction);
    assert!(
        lowered.is_some(),
        "a well-shaped conversion must specialize through the store route: {:?}",
        builder.errors
    );
    assert!(
        builder.errors.is_empty(),
        "the conversion store must lower cleanly: {:?}",
        builder.errors
    );
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, MirIntrinsic::ThreadReduce(op)
                        if op.term_captures.is_some()))
            }),
        "the store route lowers the grid node with the converted term helper"
    );
}

/// The contraction recognizer must keep recognizing supported matrix-product
/// lane loops (empty fields) and decline loops whose nested reduction carries
/// binder-conversion state, without emitting: the nested reduction then falls
/// to the ordinary walk and its gate.
#[test]
fn contraction_recognition_declines_carried_fields_and_keeps_supported_loops() {
    use radix_hir::HirForMode;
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
    let f32_ty = types.sized_numeric(Prim::Float, Width::F32);
    let i32_ty = types.sized_numeric(Prim::Int, Width::I32);
    let index_list_ty = types.array(i32_ty);
    let vacuum_ty = types.primitive(Prim::Void);
    let mut tensor = |rows: radix_types::IndexId, columns: radix_types::IndexId| {
        let shape = types.intern_index(IndexExpr::Tuple(vec![rows, columns]));
        types.intern(Type::Tensor(f32_ty, shape))
    };
    let y_ty = tensor(a, b);
    let x_ty = tensor(a, k_extent);
    let w_ty = tensor(k_extent, b);
    let square_ty = tensor(a, a);
    let wrong_rows_ty = tensor(b, k_extent);
    let wrong_columns_ty = tensor(k_extent, a);
    let integer_shape = types.intern_index(IndexExpr::Tuple(vec![a, b]));
    let integer_ty = types.intern(Type::Tensor(i32_ty, integer_shape));
    let integer_x_shape = types.intern_index(IndexExpr::Tuple(vec![a, k_extent]));
    let integer_x_ty = types.intern(Type::Tensor(i32_ty, integer_x_shape));
    let integer_w_shape = types.intern_index(IndexExpr::Tuple(vec![k_extent, b]));
    let integer_w_ty = types.intern(Type::Tensor(i32_ty, integer_w_shape));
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
                discipline: Default::default(),
                statements: vec![HirStatement {
                    id: HirId(70),
                    kind: HirStatementKind::Return(Some(HirExpression {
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
                        kind: HirExpressionKind::Range {
                            descending: false,
                            start: Box::new(int(HirId(62), 0)),
                            end: Box::new(int(HirId(63), 8)),
                            step: None,
                            step_fact: radix_hir::HirRangeStepFact::Absent,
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
                    filum: None,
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
                kind: HirExpressionKind::For {
                    mode: HirForMode::From,
                    coordinates: vec![(p, radix_lexer::Symbol(12)), (q, radix_lexer::Symbol(13))],
                    filum: Some(radix_hir::HirFilum { mode: radix_hir::HirFilumMode::Lane, domain: 1 }),
                    binding: p,
                    binding_name: radix_lexer::Symbol(12),
                    binding_ty: None,
                    iter: Box::new(path(HirId(51), y, Some(y_ty))),
                    guard_prelude_len: 0,
                    guard: None,
                    filter: None,
                    body: HirBlock {
                        discipline: Default::default(),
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
        let loop_expr = loop_with(prelude.clone(), raw_binding);
        let builder = FunctionBuilder::new(&types);
        assert!(builder.contraction(&loop_expr).is_none());
        assert!(
            builder.errors.is_empty(),
            "the recognizer declines silently; the nested reduction reaches the ordinary gate: {:?}",
            builder.errors
        );

        // The enclosing route: a raw binder without its prelude must fall through
        // the ordinary loop walk to exactly one named refusal from the nested
        // reduction's gate. A well-shaped prelude is not refused by that gate: the
        // walk proceeds into the reduction, and any failure there is a different
        // reduction gap, never the carried-field refusal.
        let mut builder = FunctionBuilder::new(&types);
        builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
        builder.add_test_binding(y, MirType::semantic(y_ty), false);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let HirExpressionKind::For { mode, coordinates, binding, binding_name, iter, body, .. } = &loop_expr.kind
        else {
            panic!("the fixture is an iteration");
        };
        builder.lower_itera_expr(*mode, coordinates, *binding, *binding_name, false, iter, body, &loop_expr);
        if prelude.is_empty() {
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
        } else {
            assert!(
                builder
                    .errors
                    .iter()
                    .all(|error| error.issue != PRELUDE_REFUSAL_ISSUE),
                "a well-shaped prelude must not meet the carried-field refusal: {:?}",
                builder.errors
            );
        }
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

    // The hand-written accumulator has the same product term and range as the reduction.
    let mut accumulator_loop = loop_with(Vec::new(), None);
    let HirExpressionKind::For { body, .. } = &mut accumulator_loop.kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(store) = &mut body.statements[0].kind else {
        unreachable!()
    };
    let HirExpressionKind::Assign(_, value) = &mut store.kind else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { source, body: Some(term_body), .. } = &value.kind else {
        unreachable!()
    };
    let source = source.clone();
    let HirStatementKind::Return(Some(term)) = &term_body.statements[0].kind else {
        unreachable!()
    };
    let term = term.clone();
    let acc = radix_hir::DefId(77);
    *value = Box::new(path(HirId(100), acc, Some(f32_ty)));
    let store = body.statements[0].clone();
    let local = HirStatement {
        id: HirId(101),
        span,
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: acc,
            name: radix_lexer::Symbol(77),
            ty: Some(f32_ty),
            init: Some(HirExpression {
                id: HirId(102),
                kind: HirExpressionKind::Literal(HirLiteral::FloatText {
                    value: 0.0,
                    text: radix_lexer::Symbol(78),
                    atom: None,
                }),
                ty: Some(f32_ty),
                span,
            }),
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
    };
    let update = HirExpression {
        id: HirId(103),
        ty: Some(vacuum_ty),
        span,
        kind: HirExpressionKind::Assign(
            Box::new(path(HirId(104), acc, Some(f32_ty))),
            Box::new(HirExpression {
                id: HirId(105),
                ty: Some(f32_ty),
                span,
                kind: HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(path(HirId(106), acc, Some(f32_ty))),
                    Box::new(term),
                ),
            }),
        ),
    };
    let inner = HirExpression {
        id: HirId(107),
        ty: Some(vacuum_ty),
        span,
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: vec![],
            filum: None,
            binding: k,
            binding_name: radix_lexer::Symbol(11),
            binding_ty: None,
            iter: source,
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(
                vec![HirStatement { id: HirId(108), kind: HirStatementKind::Expr(update), span }],
                None,
                span,
            ),
            mutable: false,
        },
    };
    body.statements = vec![
        local,
        HirStatement { id: HirId(109), kind: HirStatementKind::Expr(inner), span },
        store,
    ];
    assert!(
        FunctionBuilder::new(&types)
            .contraction(&accumulator_loop)
            .is_some()
    );
    // Keep all dimensions valid in the alias controls, so only ownership declines them.
    let mut square = accumulator_loop.clone();
    let HirExpressionKind::For { iter, body, .. } = &mut square.kind else {
        unreachable!()
    };
    iter.ty = Some(square_ty);
    let HirStatementKind::Expr(inner) = &mut body.statements[1].kind else {
        unreachable!()
    };
    let HirExpressionKind::For { iter, body, .. } = &mut inner.kind else {
        unreachable!()
    };
    let HirExpressionKind::Range { end, .. } = &mut iter.kind else {
        unreachable!()
    };
    end.kind = HirExpressionKind::Literal(HirLiteral::Int(3));
    let HirStatementKind::Expr(update) = &mut body.statements[0].kind else {
        unreachable!()
    };
    let HirExpressionKind::Assign(_, sum) = &mut update.kind else {
        unreachable!()
    };
    let HirExpressionKind::Binary(_, _, term) = &mut sum.kind else {
        unreachable!()
    };
    let HirExpressionKind::Binary(_, lhs, rhs) = &mut term.kind else {
        unreachable!()
    };
    let HirExpressionKind::Index(left, _) = &mut lhs.kind else {
        unreachable!()
    };
    let HirExpressionKind::Index(right, _) = &mut rhs.kind else {
        unreachable!()
    };
    left.ty = Some(square_ty);
    right.ty = Some(square_ty);
    assert!(FunctionBuilder::new(&types).contraction(&square).is_some());
    for alias_left in [true, false] {
        let mut alias = square.clone();
        let HirExpressionKind::For { body, .. } = &mut alias.kind else {
            unreachable!()
        };
        let HirStatementKind::Expr(inner) = &mut body.statements[1].kind else {
            unreachable!()
        };
        let HirExpressionKind::For { body, .. } = &mut inner.kind else {
            unreachable!()
        };
        let HirStatementKind::Expr(update) = &mut body.statements[0].kind else {
            unreachable!()
        };
        let HirExpressionKind::Assign(_, sum) = &mut update.kind else {
            unreachable!()
        };
        let HirExpressionKind::Binary(_, _, term) = &mut sum.kind else {
            unreachable!()
        };
        let HirExpressionKind::Binary(_, lhs, rhs) = &mut term.kind else {
            unreachable!()
        };
        let factor = if alias_left { lhs } else { rhs };
        let HirExpressionKind::Index(object, _) = &mut factor.kind else {
            unreachable!()
        };
        object.kind = HirExpressionKind::Path(y);
        assert!(FunctionBuilder::new(&types).contraction(&alias).is_none());
    }
    for change_left in [true, false] {
        let mut mismatch = accumulator_loop.clone();
        let HirExpressionKind::For { body, .. } = &mut mismatch.kind else {
            unreachable!()
        };
        let HirStatementKind::Expr(inner) = &mut body.statements[1].kind else {
            unreachable!()
        };
        let HirExpressionKind::For { body, .. } = &mut inner.kind else {
            unreachable!()
        };
        let HirStatementKind::Expr(update) = &mut body.statements[0].kind else {
            unreachable!()
        };
        let HirExpressionKind::Assign(_, sum) = &mut update.kind else {
            unreachable!()
        };
        let HirExpressionKind::Binary(_, _, term) = &mut sum.kind else {
            unreachable!()
        };
        let HirExpressionKind::Binary(_, lhs, rhs) = &mut term.kind else {
            unreachable!()
        };
        let factor = if change_left { lhs } else { rhs };
        let HirExpressionKind::Index(object, _) = &mut factor.kind else {
            unreachable!()
        };
        object.ty = Some(if change_left { wrong_rows_ty } else { wrong_columns_ty });
        assert!(
            FunctionBuilder::new(&types)
                .contraction(&mismatch)
                .is_none()
        );
    }
    let mut integer = accumulator_loop.clone();
    let HirExpressionKind::For { iter, body, .. } = &mut integer.kind else {
        unreachable!()
    };
    iter.ty = Some(integer_ty);
    let HirStatementKind::Local(local) = &mut body.statements[0].kind else {
        unreachable!()
    };
    local.ty = Some(i32_ty);
    local.init.as_mut().unwrap().ty = Some(i32_ty);
    let HirStatementKind::Expr(store) = &mut body.statements[2].kind else {
        unreachable!()
    };
    let HirExpressionKind::Assign(_, value) = &mut store.kind else {
        unreachable!()
    };
    value.ty = Some(i32_ty);
    let HirStatementKind::Expr(inner) = &mut body.statements[1].kind else {
        unreachable!()
    };
    let HirExpressionKind::For { body, .. } = &mut inner.kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(update) = &mut body.statements[0].kind else {
        unreachable!()
    };
    let HirExpressionKind::Assign(_, sum) = &mut update.kind else {
        unreachable!()
    };
    let HirExpressionKind::Binary(_, _, term) = &mut sum.kind else {
        unreachable!()
    };
    let HirExpressionKind::Binary(_, lhs, rhs) = &mut term.kind else {
        unreachable!()
    };
    let HirExpressionKind::Index(left, _) = &mut lhs.kind else {
        unreachable!()
    };
    let HirExpressionKind::Index(right, _) = &mut rhs.kind else {
        unreachable!()
    };
    left.ty = Some(integer_x_ty);
    right.ty = Some(integer_w_ty);
    assert!(FunctionBuilder::new(&types).contraction(&integer).is_none());
    let mut extra_store = accumulator_loop.clone();
    let HirExpressionKind::For { body, .. } = &mut extra_store.kind else {
        unreachable!()
    };
    body.statements.push(body.statements[2].clone());
    assert!(
        FunctionBuilder::new(&types)
            .contraction(&extra_store)
            .is_none()
    );
    let mut nonzero = accumulator_loop.clone();
    let HirExpressionKind::For { body, .. } = &mut nonzero.kind else {
        unreachable!()
    };
    let HirStatementKind::Local(local) = &mut body.statements[0].kind else {
        unreachable!()
    };
    local.init.as_mut().unwrap().kind = HirExpressionKind::Literal(HirLiteral::Float(1.0));
    assert!(FunctionBuilder::new(&types).contraction(&nonzero).is_none());
    let mut short_fold = accumulator_loop.clone();
    let HirExpressionKind::For { body, .. } = &mut short_fold.kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(inner) = &mut body.statements[1].kind else {
        unreachable!()
    };
    let HirExpressionKind::For { iter, .. } = &mut inner.kind else {
        unreachable!()
    };
    let HirExpressionKind::Range { end, .. } = &mut iter.kind else {
        unreachable!()
    };
    end.kind = HirExpressionKind::Literal(HirLiteral::Int(1));
    assert!(
        FunctionBuilder::new(&types)
            .contraction(&short_fold)
            .is_none()
    );
    let mut guarded = accumulator_loop.clone();
    let HirExpressionKind::For { body, .. } = &mut guarded.kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(inner) = &mut body.statements[1].kind else {
        unreachable!()
    };
    let HirExpressionKind::For { guard_prelude_len, .. } = &mut inner.kind else {
        unreachable!()
    };
    *guard_prelude_len = 1;
    assert!(FunctionBuilder::new(&types).contraction(&guarded).is_none());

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
    let HirExpressionKind::For { mode, coordinates, binding, binding_name, iter, body, .. } = &loop_expr.kind else {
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

#[test]
fn grid_reduction_lockstep_is_not_dropped_by_conversion_routes() {
    let fixture = GridReductionFixture::new();
    for converted in [false, true] {
        let mut reduction = if converted {
            fixture.reduction_with_conversion()
        } else {
            fixture.reduction(Vec::new(), None)
        };
        if let HirExpressionKind::Reduction { source, lockstep, .. } = &mut reduction.kind {
            lockstep.push(radix_hir::HirReductionLockstep {
                source: *source.clone(),
                binding: (DefId(99), Symbol(19)),
                raw_binding: None,
            });
        } else {
            panic!("expected reduction");
        }
        let identity = fixture.literal(HirId(7));
        let mut builder = fixture.bound_builder();
        assert!(
            builder
                .lower_grid_reduce_coalesce(&reduction, &identity, &identity, MirFilumForm::Grid)
                .is_none()
        );
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
        assert!(
            builder
                .blocks
                .iter()
                .all(|block| block.statements.is_empty()),
            "the refused coalesce route must not emit statements"
        );

        let mut builder = fixture.bound_builder();
        builder.device.lane = Some(LaneRegion {
            id: reduction.id,
            mode: radix_hir::HirFilumMode::Lane,
            lane: MirLocalId(100),
            coordinate_locals: None,
            source_local: None,
            source_field: None,
            head_product: false,
            returned_grid_reduction: false,
        });
        assert!(
            builder
                .visit_conversio_expr(&reduction, fixture.result_ty, &[], None, Some(store_site()), &reduction)
                .is_none()
        );
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
        assert!(
            builder
                .blocks
                .iter()
                .all(|block| block.statements.is_empty()),
            "the refused store route must not emit statements"
        );
    }
}

/// A typed reduction region of the requested operation, source rank, and result type.
fn typed_reduction(op: HirReductionOp, result_ty: TypeId, tensor_ty: TypeId) -> HirExpression {
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(90)), ty: Some(tensor_ty), span };
    HirExpression {
        id: HirId(2),
        ty: Some(result_ty),
        span,
        kind: HirExpressionKind::Reduction {
            op,
            source: Box::new(source),
            lockstep: vec![],
            coordinates: vec![(DefId(91), Symbol(3))],
            walk_coordinates: vec![],
            group: None,
            filum: Some(radix_hir::HirFilumDirective::Lane),
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: vec![],
            raw_binding: None,
        },
    }
}

#[test]
fn a_rank2_arg_extremum_takes_the_launch_grid_form_with_its_coordinate_tuple() {
    let mut types = TypeTable::new();
    crate::lower::lane_form::ensure_lane_word_type(&mut types);
    let i32_ty = types.sized_numeric(TypesPrimitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(TypesPrimitive::Float, NumericWidth::F32);
    let none = types.primitive(TypesPrimitive::None);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let axis_pair = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent, extent]));
    let axis_single = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor2 = types.intern(Type::Tensor(f32_ty, axis_pair));
    let tensor1 = types.intern(Type::Tensor(f32_ty, axis_single));
    let coordinates = types.intern(Type::Tuple(vec![i32_ty, i32_ty]));
    let optional_coordinates = types.intern(Type::Union(vec![coordinates, none]));
    let optional_index = types.intern(Type::Union(vec![i32_ty, none]));
    let builder = FunctionBuilder::new(&types);

    // The rank-2 arg extremum's coordinate tuple, optional or plain, is the launch grid's result.
    for result in [optional_coordinates, coordinates] {
        let argmax = typed_reduction(HirReductionOp::ArgMax, result, tensor2);
        assert!(
            !builder.returned_reduction_has_no_grid_form(&argmax, true, LaneFormRole::Launch),
            "a rank-2 argmax with a matching coordinate tuple takes the grid form"
        );
        assert!(
            builder.returned_reduction_has_no_grid_form(&argmax, true, LaneFormRole::Call),
            "a caller's body keeps the sequential fold"
        );
    }
    // The form is tied to the operation and the source rank: a sum with the same tuple result
    // and a rank-1 argmax (whose flat winner is one cell) keep today's scalar-only admission.
    let sum = typed_reduction(HirReductionOp::Sum, optional_coordinates, tensor2);
    assert!(builder.returned_reduction_has_no_grid_form(&sum, true, LaneFormRole::Launch));
    let rank1 = typed_reduction(HirReductionOp::ArgMax, optional_coordinates, tensor1);
    assert!(builder.returned_reduction_has_no_grid_form(&rank1, true, LaneFormRole::Launch));
    // A scalar or optional-scalar result is admitted by the gate's own scalar rule on every
    // reduction; a rank-2 arg extremum cannot carry one, and the recipe refuses that mismatch
    // by name (pinned in radix-kir-lower's grid_recipe tests).
    let scalar = typed_reduction(HirReductionOp::ArgMax, optional_index, tensor2);
    assert!(!builder.returned_reduction_has_no_grid_form(&scalar, true, LaneFormRole::Launch));
    // No result type, no grid form.
    let mut untyped = typed_reduction(HirReductionOp::ArgMax, optional_coordinates, tensor2);
    untyped.ty = None;
    assert!(builder.returned_reduction_has_no_grid_form(&untyped, true, LaneFormRole::Launch));
}

#[test]
fn lane_region_preserves_authored_mode_and_lowers_group_body() {
    let fixture = GridReductionFixture::new();
    let span = Span::default();
    for mode in [radix_hir::HirFilumMode::Lane, radix_hir::HirFilumMode::Group] {
        let iter = HirExpression {
            id: HirId(21),
            kind: HirExpressionKind::Path(fixture.source_def),
            ty: Some(fixture.tensor_ty),
            span,
        };
        let body = HirBlock::simple(Vec::new(), None, span);
        let loop_expr = HirExpression {
            id: HirId(22),
            kind: HirExpressionKind::For {
                mode: HirForMode::From,
                coordinates: vec![(fixture.coordinate_def, Symbol(3))],
                filum: Some(radix_hir::HirFilum { mode, domain: 0 }),
                binding: DefId(92),
                binding_name: Symbol(4),
                binding_ty: Some(fixture.result_ty),
                iter: Box::new(iter),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
                mutable: false,
            },
            ty: None,
            span,
        };
        let block = HirBlock::simple(
            vec![HirStatement { id: HirId(23), kind: HirStatementKind::Expr(loop_expr.clone()), span }],
            None,
            span,
        );
        let mut builder = fixture.bound_builder();
        builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
        builder.prepare_lane_region(&block, LaneFormRole::Launch);
        assert_eq!(builder.device.lane.expect("selected region").mode, mode);
        assert_eq!(
            super::super::thread_region_mode(builder.device.lane),
            match mode {
                radix_hir::HirFilumMode::Lane => radix_mir::device::MirThreadRegionMode::Lane,
                radix_hir::HirFilumMode::Group => radix_mir::device::MirThreadRegionMode::Group,
            }
        );
        assert_eq!(
            super::super::thread_region_mode(None),
            radix_mir::device::MirThreadRegionMode::Lane
        );
        if mode == radix_hir::HirFilumMode::Group {
            let HirExpressionKind::For { coordinates, binding, binding_name, iter, body, .. } = &loop_expr.kind else {
                unreachable!()
            };
            assert!(
                builder
                    .lower_itera_expr(
                        HirForMode::From,
                        coordinates,
                        *binding,
                        *binding_name,
                        false,
                        iter,
                        body,
                        &loop_expr
                    )
                    .is_some()
            );
            assert!(builder.errors.is_empty(), "{:?}", builder.errors);
            let region = builder.device.lane.expect("lowered region");
            let (start, end) = region
                .coordinate_locals
                .expect("coordinate locals recorded");
            assert_eq!(end.0, start.0 + 1);
            assert_eq!(super::super::group_outer_axes(Some(region)), Some(1));
            assert!(region.source_local.is_some());
            assert!(builder.bindings.contains_key(binding));
        }

        // A partial coordinate list is refused for either mode, with a mode-specific identity.
        let mut partial = loop_expr.clone();
        let HirExpressionKind::For { coordinates, .. } = &mut partial.kind else {
            unreachable!()
        };
        coordinates.clear();
        let block = HirBlock::simple(
            vec![HirStatement { id: HirId(23), kind: HirStatementKind::Expr(partial.clone()), span }],
            None,
            span,
        );
        let mut builder = fixture.bound_builder();
        builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
        builder.prepare_lane_region(&block, LaneFormRole::Launch);
        let HirExpressionKind::For { coordinates, binding, binding_name, iter, body, .. } = &partial.kind else {
            unreachable!()
        };
        assert!(
            builder
                .lower_itera_expr(
                    HirForMode::From,
                    coordinates,
                    *binding,
                    *binding_name,
                    false,
                    iter,
                    body,
                    &partial
                )
                .is_none()
        );
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(
            builder.errors[0].issue,
            match mode {
                radix_hir::HirFilumMode::Lane =>
                    "unsupported_mir_lowering_thread_lane_loop_over_a_source_that_is_not_a_ranked_tensor",
                radix_hir::HirFilumMode::Group =>
                    "unsupported_mir_lowering_thread_group_loop_over_a_source_that_is_not_a_ranked_tensor",
            }
        );
    }
}

#[test]
fn group_prefix_binds_only_coordinates_and_guards_the_prefix() {
    let mut fixture = GridReductionFixture::new();
    let two = fixture
        .types
        .intern_index(radix_types::IndexExpr::Literal(2));
    let four = fixture
        .types
        .intern_index(radix_types::IndexExpr::Literal(4));
    let shape = fixture
        .types
        .intern_index(radix_types::IndexExpr::Tuple(vec![two, four]));
    fixture.tensor_ty = fixture.types.intern(Type::Tensor(fixture.result_ty, shape));
    let span = Span::default();
    let iter = HirExpression {
        id: HirId(21),
        kind: HirExpressionKind::Path(fixture.source_def),
        ty: Some(fixture.tensor_ty),
        span,
    };
    let body = HirBlock::simple(Vec::new(), None, span);
    let binding = DefId(92);
    let coordinates = vec![(fixture.coordinate_def, Symbol(3))];
    let loop_expr = HirExpression {
        id: HirId(22),
        ty: None,
        span,
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: coordinates.clone(),
            filum: Some(radix_hir::HirFilum { mode: radix_hir::HirFilumMode::Group, domain: 0 }),
            binding,
            binding_name: Symbol(4),
            binding_ty: Some(fixture.result_ty),
            iter: Box::new(iter.clone()),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: body.clone(),
            mutable: false,
        },
    };
    let block = HirBlock::simple(
        vec![HirStatement { id: HirId(23), kind: HirStatementKind::Expr(loop_expr.clone()), span }],
        None,
        span,
    );
    let mut builder = fixture.bound_builder();
    builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
    builder.prepare_lane_region(&block, LaneFormRole::Launch);
    assert!(
        builder
            .lower_itera_expr(
                HirForMode::From,
                &coordinates,
                binding,
                Symbol(4),
                false,
                &iter,
                &body,
                &loop_expr
            )
            .is_some()
    );
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(builder.bindings.contains_key(&fixture.coordinate_def));
    assert!(!builder.bindings.contains_key(&binding));
    assert_eq!(super::super::group_outer_axes(builder.device.lane), Some(1));
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: radix_mir::MirValue {
                        kind: MirValueKind::Binary {
                            op: MirBinOp::GtEq,
                            rhs: MirOperand::Constant(MirConstant::Int(2)),
                            ..
                        },
                        ..
                    },
                    ..
                }
            )),
        "group guard must use the prefix product, not eight source cells"
    );
}

#[test]
fn lane_region_reduction_retains_lane_mode() {
    let fixture = GridReductionFixture::new();
    let reduction = fixture.reduction(Vec::new(), None);
    let block = HirBlock::simple(
        vec![HirStatement { id: HirId(23), kind: HirStatementKind::Expr(reduction), span: Span::default() }],
        None,
        Span::default(),
    );
    let mut builder = fixture.bound_builder();
    builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
    builder.prepare_lane_region(&block, LaneFormRole::Launch);
    assert_eq!(
        builder.device.lane.expect("selected reduction").mode,
        radix_hir::HirFilumMode::Lane
    );
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
}

#[test]
fn group_region_refuses_nested_lane_sites_before_lowering() {
    let fixture = GridReductionFixture::new();
    let span = Span::default();
    let source = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Path(fixture.source_def),
        ty: Some(fixture.tensor_ty),
        span,
    };
    let make_loop = |filum, body| HirExpression {
        id: HirId(31),
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: vec![(fixture.coordinate_def, Symbol(3))],
            filum,
            binding: DefId(92),
            binding_name: Symbol(4),
            binding_ty: Some(fixture.result_ty),
            iter: Box::new(source.clone()),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
            mutable: false,
        },
        ty: None,
        span,
    };
    let block = |expr| {
        HirBlock::simple(
            vec![HirStatement { id: HirId(32), kind: HirStatementKind::Expr(expr), span }],
            None,
            span,
        )
    };
    let lane = radix_hir::HirFilum { mode: radix_hir::HirFilumMode::Lane, domain: 1 };
    let empty = HirBlock::simple(Vec::new(), None, span);
    let nested_loop = make_loop(Some(lane), empty.clone());
    let nested_reduction = fixture.reduction(Vec::new(), None);
    let nested_scan = HirExpression {
        id: HirId(33),
        kind: HirExpressionKind::Scan {
            op: radix_hir::HirReductionOp::Count,
            total: radix_hir::HirScanTotal::Inclusive,
            source: Box::new(source.clone()),
            coordinates: vec![],
            group: None,
            directive: radix_hir::HirFilumDirective::Lane,
            group_domain: None,
            order: radix_hir::HirSortDirection::Ascending,
            binding: (DefId(93), Symbol(5)),
            body: empty.clone(),
        },
        ty: None,
        span,
    };
    let mut ordered_reduction = nested_reduction.clone();
    let HirExpressionKind::Reduction { filum, .. } = &mut ordered_reduction.kind else {
        unreachable!()
    };
    *filum = Some(radix_hir::HirFilumDirective::Ordered);
    let mut ordered_scan = nested_scan.clone();
    let HirExpressionKind::Scan { directive, .. } = &mut ordered_scan.kind else {
        unreachable!()
    };
    *directive = radix_hir::HirFilumDirective::Ordered;
    let hidden_scan = make_loop(None, block(nested_scan.clone()));
    let mut ordinary_reduction = nested_reduction.clone();
    if let HirExpressionKind::Reduction { filum, .. } = &mut ordinary_reduction.kind {
        *filum = None;
    } else {
        unreachable!();
    }
    // A sequential loop does not hide a lane site, and is not itself one.
    let hidden = make_loop(None, block(nested_loop.clone()));
    let ordinary = make_loop(None, empty);
    assert!(group_nested_lane_site(&block(ordinary), false).is_none());
    assert!(group_nested_lane_site(&block(ordinary_reduction), false).is_none());
    // The authored suffix pass is admitted at preflight; its admission (the group's own
    // source and exactly the suffix coordinates) is decided where it is lowered.
    assert!(group_nested_lane_site(&block(nested_loop.clone()), false).is_none());
    assert!(group_nested_lane_site(&block(hidden), false).is_none());
    // An ungrouped lane fold over the group's own source is admitted: its domain is the
    // suffix `[G,R)`, decided where the fold is lowered. Ordered folds and scans stay refused.
    let hidden = make_loop(None, block(nested_reduction.clone()));
    assert!(group_nested_lane_site(&block(nested_reduction.clone()), false).is_none());
    assert!(group_nested_lane_site(&block(hidden.clone()), false).is_none());
    for (site, expected) in [
        (
            ordered_reduction,
            "unsupported_mir_lowering_thread_group_region_containing_a_nested_ordered_reduction_not_yet",
        ),
        (
            ordered_scan,
            "unsupported_mir_lowering_thread_group_region_containing_a_nested_ordered_scan_not_yet",
        ),
        (
            nested_scan,
            "unsupported_mir_lowering_thread_group_region_containing_a_nested_lane_scan_not_yet",
        ),
        (
            hidden_scan,
            "unsupported_mir_lowering_thread_group_region_containing_a_nested_lane_scan_not_yet",
        ),
    ] {
        let mut builder = fixture.bound_builder();
        builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
        builder.device.lane = Some(LaneRegion {
            id: HirId(40),
            mode: radix_hir::HirFilumMode::Group,
            lane: MirLocalId(0),
            coordinate_locals: None,
            source_local: None,
            source_field: None,
            head_product: false,
            returned_grid_reduction: false,
        });
        let outer = make_loop(
            Some(radix_hir::HirFilum { mode: radix_hir::HirFilumMode::Group, domain: 0 }),
            block(site),
        );
        let HirExpressionKind::For { coordinates, binding, binding_name, iter, body, .. } = &outer.kind else {
            unreachable!()
        };
        assert!(
            builder
                .lower_lane_form_itera(coordinates, *binding, *binding_name, iter, body, &outer)
                .is_none()
        );
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(builder.errors[0].issue, expected);
    }
}

/// The value kind that defines `base` in the open blocks, in block/statement order.
fn open_block_definition<'a>(blocks: &'a [OpenBlock], base: &MirPlaceBase) -> Option<&'a MirValueKind> {
    blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign { place, value } if place.base == *base => Some(&value.kind),
            _ => None,
        })
}

/// Lower `[rows, columns]` with a strict-prefix group head `at [i]` whose body holds the
/// authored suffix pass `for from src at [j] thread lane let v { … }` over the group's own
/// source, and return the builder together with the suffix and element binder IDs.
fn lower_strict_prefix_group_with_suffix_pass(
    rows: u64,
    columns: u64,
    suffix_coordinates: usize,
    check: impl FnOnce(&FunctionBuilder<'_>, DefId, DefId),
) {
    let mut fixture = GridReductionFixture::new();
    let rows = fixture
        .types
        .intern_index(radix_types::IndexExpr::Literal(rows));
    let columns = fixture
        .types
        .intern_index(radix_types::IndexExpr::Literal(columns));
    let shape = fixture
        .types
        .intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    fixture.tensor_ty = fixture.types.intern(Type::Tensor(fixture.result_ty, shape));
    let span = Span::default();
    let source =
        |id| HirExpression { id, kind: HirExpressionKind::Path(fixture.source_def), ty: Some(fixture.tensor_ty), span };
    let inner_coordinate = DefId(94);
    let inner_binding = DefId(95);
    let int_ty = fixture
        .types
        .intern(Type::Primitive(radix_types::Primitive::Int));
    let dst_index = HirExpression {
        id: HirId(33),
        ty: Some(fixture.result_ty),
        span,
        kind: HirExpressionKind::Index(
            Box::new(source(HirId(34))),
            Box::new(HirExpression {
                id: HirId(35),
                ty: Some(fixture.types.intern(Type::Tuple(vec![int_ty, int_ty]))),
                span,
                kind: HirExpressionKind::Tuple(
                    vec![
                        HirExpression {
                            id: HirId(36),
                            ty: Some(int_ty),
                            span,
                            kind: HirExpressionKind::Path(fixture.coordinate_def),
                        },
                        HirExpression {
                            id: HirId(37),
                            ty: Some(int_ty),
                            span,
                            kind: HirExpressionKind::Path(inner_coordinate),
                        },
                    ],
                    None,
                ),
            }),
        ),
    };
    let store_stmt = HirStatement {
        id: HirId(38),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(40),
            ty: Some(fixture.result_ty),
            span,
            kind: HirExpressionKind::Assign(
                Box::new(dst_index),
                Box::new(HirExpression {
                    id: HirId(39),
                    ty: Some(fixture.result_ty),
                    span,
                    kind: HirExpressionKind::Path(inner_binding),
                }),
            ),
        }),
        span,
    };
    let inner = HirExpression {
        id: HirId(31),
        ty: None,
        span,
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: vec![(inner_coordinate, Symbol(5)); suffix_coordinates],
            filum: Some(radix_hir::HirFilum { mode: radix_hir::HirFilumMode::Lane, domain: 1 }),
            binding: inner_binding,
            binding_name: Symbol(6),
            binding_ty: Some(fixture.result_ty),
            iter: Box::new(source(HirId(30))),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![store_stmt], None, span),
            mutable: false,
        },
    };
    let group_body = HirBlock::simple(
        vec![HirStatement { id: HirId(32), kind: HirStatementKind::Expr(inner), span }],
        None,
        span,
    );
    let binding = DefId(92);
    let coordinates = vec![(fixture.coordinate_def, Symbol(3))];
    let group = HirExpression {
        id: HirId(22),
        ty: None,
        span,
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: coordinates.clone(),
            filum: Some(radix_hir::HirFilum { mode: radix_hir::HirFilumMode::Group, domain: 0 }),
            binding,
            binding_name: Symbol(4),
            binding_ty: Some(fixture.result_ty),
            iter: Box::new(source(HirId(21))),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: group_body.clone(),
            mutable: false,
        },
    };
    let block = HirBlock::simple(
        vec![HirStatement { id: HirId(23), kind: HirStatementKind::Expr(group.clone()), span }],
        None,
        span,
    );
    let mut builder = fixture.bound_builder();
    builder.device.role = Some(radix_mir::MirDeviceRole::Kernel);
    builder.prepare_lane_region(&block, LaneFormRole::Launch);
    assert!(
        builder
            .lower_itera_expr(
                HirForMode::From,
                &coordinates,
                binding,
                Symbol(4),
                false,
                &source(HirId(21)),
                &group_body,
                &group
            )
            .is_some()
    );
    check(&builder, inner_coordinate, inner_binding);
}

#[test]
fn group_axis_split() {
    lower_strict_prefix_group_with_suffix_pass(2, 4, 1, |builder, inner_coordinate, inner_binding| {
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let region = builder.device.lane.expect("group region");
        assert_eq!(super::super::group_outer_axes(builder.device.lane), Some(1));
        // The prefix head binds coordinates only; the suffix pass binds its coordinate and element.
        assert!(!builder.bindings.contains_key(&DefId(92)));
        let j = builder.bindings[&inner_coordinate].local;
        let element = builder.bindings[&inner_binding].local;
        assert_ne!(j, element);

        let definitions = |base: MirPlaceBase| open_block_definition(&builder.blocks, &base);
        // The suffix pass is `j_flat = 0 .. lane_total` with stride one.
        let j_flat = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Local(local), projections },
                    value:
                        radix_mir::MirValue {
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))), ..
                        },
                } if projections.is_empty()
                    && *local != region.lane
                    && builder
                        .storage
                        .locals
                        .iter()
                        .any(|decl| decl.id == *local && decl.name.is_none()) =>
                {
                    Some(*local)
                }
                _ => None,
            })
            .expect("a flat suffix counter initialized to zero");
        let stride_temp = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Local(local), projections },
                    value: radix_mir::MirValue { kind: MirValueKind::Operand(MirOperand::Temp(temp)), .. },
                } if projections.is_empty() && *local == j_flat => Some(*temp),
                _ => None,
            })
            .expect("the flat suffix counter's stride step");
        let Some(MirValueKind::Binary { op: MirBinOp::Add, lhs, rhs }) =
            open_block_definition(&builder.blocks, &MirPlaceBase::Temp(stride_temp))
        else {
            panic!("the flat suffix counter steps by a sum")
        };
        assert_eq!(*lhs, MirOperand::Place(MirPlace::local(j_flat)));
        assert_eq!(*rhs, MirOperand::Constant(MirConstant::Int(1)));

        // The guard tests `j_flat < 4`: the suffix product for `[2, 4]`, `G = 1`, neither the
        // prefix product 2 nor the whole-resource count 8.
        let bound = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign {
                value: radix_mir::MirValue { kind: MirValueKind::Binary { op: MirBinOp::Lt, lhs, rhs }, .. },
                ..
            } if matches!(lhs, MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), projections }) if projections.is_empty() && *local == j_flat) => {
                Some(rhs.clone())
            }
            _ => None,
        })
        .expect("the suffix bound");
        assert_eq!(bound, MirOperand::Constant(MirConstant::Int(4)));

        // The suffix coordinate is decomposed from `j_flat` (row-major: the last axis is the remainder).
        let Some(MirValueKind::Operand(MirOperand::Place(MirPlace { base: MirPlaceBase::Local(source), projections }))) =
            definitions(MirPlaceBase::Local(j))
        else {
            panic!("the suffix coordinate is assigned from a place")
        };
        assert!(projections.is_empty());
        assert_eq!(*source, j_flat);

        // The element read addresses the physical cell `group_x() * 4 + j_flat`: the same cell a
        // composed `dst[[i, j]]` store addresses. The builder bounds the cell itself, so the
        // read is proven: a GPU body states no check for it.
        let Some(MirValueKind::Operand(MirOperand::Place(MirPlace { base: _, projections }))) =
            definitions(MirPlaceBase::Local(element))
        else {
            panic!("the element is assigned from a place")
        };
        let [MirProjection::ProvenIndex(MirOperand::Temp(cell))] = projections.as_slice() else {
            panic!("the element is a proven linear index read: {projections:?}")
        };
        let store_cell = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Assign {
                    place: MirPlace { projections, .. },
                    value:
                        radix_mir::MirValue {
                            kind:
                                MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(src),
                                    projections: src_proj,
                                })),
                            ..
                        },
                } if src_proj.is_empty() && *src == element => match projections.as_slice() {
                    [MirProjection::Index(MirOperand::Temp(store_cell))] => Some(*store_cell),
                    _ => None,
                },
                _ => None,
            })
            .expect("expected a composed dst[[i, j]] <- v store");
        let assert_cell_addr = |addr_cell: radix_mir::MirTempId| {
            let def = definitions(MirPlaceBase::Temp(addr_cell));
            let Some(MirValueKind::Binary { op: MirBinOp::Add, lhs: row_base, rhs }) = def else {
                panic!("the cell {addr_cell:?} is not a sum: {def:?}")
            };
            assert_eq!(*rhs, MirOperand::Place(MirPlace::local(j_flat)));
            let MirOperand::Temp(row_base) = row_base else {
                panic!("the row base is a temporary: {row_base:?}")
            };
            let Some(MirValueKind::Binary { op: MirBinOp::Mul, lhs, rhs }) = definitions(MirPlaceBase::Temp(*row_base))
            else {
                panic!("the row base is a product")
            };
            assert_eq!(*lhs, MirOperand::Place(MirPlace::local(region.lane)));
            assert_eq!(*rhs, MirOperand::Constant(MirConstant::Int(4)));
        };
        assert_cell_addr(*cell);
        let store_coords = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Construct {
                    destination: MirPlace { base: MirPlaceBase::Temp(t), projections },
                    aggregate:
                        radix_mir::MirAggregate {
                            kind: radix_mir::MirAggregateKind::Tuple,
                            fields: radix_mir::MirAggregateFields::Ordered(fields),
                            ..
                        },
                } if projections.is_empty() && *t == store_cell => Some(fields.as_slice()),
                _ => None,
            })
            .expect("the composed store index is a tuple (i, j)");
        let [
            radix_mir::MirAggregateItem::Operand(MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(store_i),
                projections: store_i_proj,
            })),
            radix_mir::MirAggregateItem::Operand(MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(store_j),
                projections: store_j_proj,
            })),
        ] = store_coords
        else {
            panic!("expected two local coordinates in store tuple: {store_coords:?}")
        };
        assert!(store_i_proj.is_empty() && store_j_proj.is_empty());
        assert_eq!(
            definitions(MirPlaceBase::Local(*store_i)),
            Some(&MirValueKind::Operand(MirOperand::Place(MirPlace::local(region.lane))))
        );
        assert_eq!(*store_j, j);
    });
}

#[test]
fn group_axis_split_singleton_suffix_runs_once() {
    lower_strict_prefix_group_with_suffix_pass(2, 1, 1, |builder, inner_coordinate, _| {
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let j = builder.bindings[&inner_coordinate].local;
        // `[2, 1]` with `G = 1`: the suffix is one cell, so the pass runs exactly once per group.
        let singleton_bound = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: radix_mir::MirValue {
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Lt,
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                                ..
                            },
                            ..
                        },
                        ..
                    }
                )
            });
        assert!(singleton_bound, "the singleton suffix is bounded by one, not skipped");
        assert!(builder.blocks.iter().all(|block| {
            block.statements.iter().all(|statement| {
                !matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: radix_mir::MirValue { kind: MirValueKind::Binary { op: MirBinOp::Mod, .. }, .. },
                        ..
                    }
                )
            })
        }));
        let _ = j;
    });
}

#[test]
fn group_axis_split_refuses_unsupported_nested_lane_sites() {
    // Two suffix coordinates on a rank-two source with `G = 1` is not the suffix.
    lower_strict_prefix_group_with_suffix_pass(2, 4, 2, |builder, _, _| {
        assert_eq!(builder.errors.len(), 1, "{:?}", builder.errors);
        assert!(builder.errors[0].issue.contains("not_yet"), "{:?}", builder.errors[0]);
        assert_eq!(
            builder.errors[0].issue,
            "unsupported_mir_lowering_a_thread_lane_loop_inside_a_prefix_thread_group_whose_coordinate_count_is_not_the_suffix_rank_not_yet"
        );
    });
}

#[test]
fn coalesce_route_preserves_grid_group_and_rejects_nested_group() {
    let mut types = TypeTable::new();
    crate::lower::lane_form::ensure_lane_word_type(&mut types);
    let f32_ty = types.sized_numeric(TypesPrimitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(TypesPrimitive::Int, NumericWidth::I32);
    let d0 = types.intern_index(radix_types::IndexExpr::Literal(2));
    let d1 = types.intern_index(radix_types::IndexExpr::Literal(3));
    let in_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![d0, d1]));
    let out_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![d0]));
    let in_tensor = types.tensor_with_shape(f32_ty, in_shape);
    let out_tensor = types.tensor_with_shape(i32_ty, out_shape);
    let opt_i32_ty = types.option(i32_ty);
    let opt_out_tensor = types.tensor_with_shape(opt_i32_ty, out_shape);

    let span = Span::default();
    let source_def = DefId(90);
    let row_def = DefId(91);
    let col_def = DefId(92);
    let reduction = HirExpression {
        id: HirId(2),
        ty: Some(opt_out_tensor),
        span,
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::ArgMin,
            source: Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(source_def),
                ty: Some(in_tensor),
                span,
            }),
            lockstep: Vec::new(),
            coordinates: vec![(row_def, Symbol(3)), (col_def, Symbol(4))],
            walk_coordinates: Vec::new(),
            group: Some(Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(row_def),
                ty: Some(i32_ty),
                span,
            })),
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
    };
    let identity =
        HirExpression { id: HirId(4), kind: HirExpressionKind::Literal(HirLiteral::Int(0)), ty: Some(i32_ty), span };
    let outer = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(out_tensor), span };

    // Grid form preserves `group` even when `filum` is `None`.
    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(source_def, MirType::semantic(in_tensor), false);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let lowered = builder.lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid);
    assert!(lowered.is_some(), "{:?}", builder.errors);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let op = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::ThreadReduce(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .expect("grouped argmin grid coalesce emits ThreadReduce");
    assert_eq!(op.form, MirFilumForm::Grid);
    assert_eq!(op.op, radix_mir::MirReduceOp::ArgMin);
    assert!(op.group.is_some());
    assert_eq!(op.group.as_ref().unwrap().dimensions, vec![2]);

    // Nested form continues to reject grouped or threadless reductions.
    let mut nested_builder = FunctionBuilder::new(&types);
    nested_builder.add_test_binding(source_def, MirType::semantic(in_tensor), false);
    let nested_entry = nested_builder.fresh_block(span);
    nested_builder.switch_to(nested_entry);
    assert!(
        nested_builder
            .lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Nested)
            .is_none()
    );
}

#[test]
fn coalesce_route_refuses_grouped_virtual_space_with_error() {
    let mut types = TypeTable::new();
    crate::lower::lane_form::ensure_lane_word_type(&mut types);
    let space_ty = types.intern(Type::Space(DefId(700)));
    let i32_ty = types.sized_numeric(TypesPrimitive::Int, NumericWidth::I32);
    let span = Span::default();
    let row_def = DefId(91);
    let reduction = HirExpression {
        id: HirId(2),
        ty: Some(i32_ty),
        span,
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Max,
            source: Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(DefId(90)),
                ty: Some(space_ty),
                span,
            }),
            lockstep: Vec::new(),
            coordinates: vec![(row_def, Symbol(3))],
            walk_coordinates: Vec::new(),
            group: Some(Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(row_def),
                ty: Some(i32_ty),
                span,
            })),
            filum: Some(radix_hir::HirFilumDirective::Lane),
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
    };
    let identity =
        HirExpression { id: HirId(4), kind: HirExpressionKind::Literal(HirLiteral::Int(0)), ty: Some(i32_ty), span };
    let outer = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(i32_ty), span };

    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let lowered = builder.lower_grid_reduce_coalesce(&reduction, &identity, &outer, MirFilumForm::Grid);
    assert!(lowered.is_none());
    assert_eq!(builder.errors.len(), 1, "{:?}", builder.errors);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_grouped_virtual_reduction_coalesce_not_yet"
    );
}
