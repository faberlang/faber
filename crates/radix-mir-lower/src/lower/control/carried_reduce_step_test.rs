//! Private compute-step extraction for device-route record carried folds.
//!
//! An admitted device fold keeps its inline reference lowering and additionally records a
//! private synthetic step on its `MirCarriedRange`. The step takes the carried state and the
//! iteration binder, returns the state, and carries the scan helper's metadata. Unsupported
//! shapes keep only the inline fold, and a nested carried fold is refused by name.

use super::super::*;
use radix_mir::validate::MirCarriedStep;

struct StepFixture {
    types: TypeTable,
    numerus: TypeId,
    vacuum: TypeId,
    state_ty: TypeId,
    carry_def: DefId,
    item_def: DefId,
    nest_id: HirId,
}

fn new_fixture(state_ty_kind: fn(&mut TypeTable, TypeId) -> TypeId) -> StepFixture {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let state_ty = state_ty_kind(&mut types, numerus);
    StepFixture { types, numerus, vacuum, state_ty, carry_def: DefId(830), item_def: DefId(831), nest_id: HirId(832) }
}

fn struct_state(types: &mut TypeTable, _numerus: TypeId) -> TypeId {
    types.intern(Type::Struct(DefId(829)))
}

fn record_state(types: &mut TypeTable, numerus: TypeId) -> TypeId {
    let mut fields = FxHashMap::default();
    fields.insert(Symbol(828), numerus);
    types.intern(Type::Record(fields))
}

fn scalar_state(_types: &mut TypeTable, numerus: TypeId) -> TypeId {
    numerus
}

fn int_lit(id: u32, value: u64, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: Span::default(),
    }
}

fn path(id: u32, def: DefId, ty: TypeId) -> HirExpression {
    HirExpression { id: HirId(id), kind: HirExpressionKind::Path(def), ty: Some(ty), span: Span::default() }
}

/// `reduce <range> with 7 as carry { next carry }` over one exclusive range.
/// One authored range source over the fixture's integer type.
fn range_source(fixture: &StepFixture, id: u32, shape: RangeShape) -> HirExpression {
    let RangeShape { start, end, implied_start, kind, step } = shape;
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Range {
            start: Box::new(int_lit(id + 1, start, fixture.numerus)),
            end: Box::new(int_lit(id + 2, end, fixture.numerus)),
            step: step.map(|value| Box::new(int_lit(id + 3, value, fixture.numerus))),
            step_fact: if step.is_some() {
                radix_hir::HirRangeStepFact::KnownPositive
            } else {
                radix_hir::HirRangeStepFact::Absent
            },
            kind,
            implied_start,
        },
        ty: None,
        span: Span::default(),
    }
}

#[derive(Clone, Copy)]
struct RangeShape {
    start: u64,
    end: u64,
    implied_start: bool,
    kind: HirRangeKind,
    step: Option<u64>,
}

/// The admitted head: an exclusive unit-stride range from an implied zero start.
fn admitted(end: u64) -> RangeShape {
    RangeShape { start: 0, end, implied_start: true, kind: HirRangeKind::Exclusive, step: None }
}

fn carried(fixture: &StepFixture, end: u64, implied_start: bool, body: HirBlock) -> HirExpression {
    let range = range_source(
        fixture,
        833,
        RangeShape { start: 0, end, implied_start, kind: HirRangeKind::Exclusive, step: None },
    );
    carried_with(fixture, range, body)
}

/// `reduce <range> with 7 as carry { body }` over one plain range source.
fn carried_with(fixture: &StepFixture, range: HirExpression, body: HirBlock) -> HirExpression {
    let nest = HirExpression {
        id: fixture.nest_id,
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: fixture.item_def,
            binding_name: Symbol(836),
            binding_ty: Some(fixture.numerus),
            mutable: false,
            iter: Box::new(range),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
        },
        ty: Some(fixture.vacuum),
        span: Span::default(),
    };
    carried_with_nest(fixture, nest)
}

/// `reduce <nest> with 7 as carry`, the fixture's init and state type.
fn carried_with_nest(fixture: &StepFixture, nest: HirExpression) -> HirExpression {
    HirExpression {
        id: HirId(837),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(838, 7, fixture.numerus)),
            carry: (fixture.carry_def, Symbol(838)),
            state_ty: Some(fixture.state_ty),
            levels: 1,
            nest: Box::new(nest),
        },
        ty: Some(fixture.state_ty),
        span: Span::default(),
    }
}

fn next_body(fixture: &StepFixture) -> HirBlock {
    HirBlock::simple(
        vec![HirStatement {
            id: HirId(840),
            kind: HirStatementKind::ReduceNext(path(841, fixture.carry_def, fixture.state_ty)),
            span: Span::default(),
        }],
        None,
        Span::default(),
    )
}

fn stop_body(_fixture: &StepFixture) -> HirBlock {
    HirBlock::simple(
        vec![HirStatement { id: HirId(842), kind: HirStatementKind::ReduceStop, span: Span::default() }],
        None,
        Span::default(),
    )
}

fn device_builder(fixture: &StepFixture) -> FunctionBuilder<'_> {
    let mut builder = FunctionBuilder::new(&fixture.types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    builder.context.kernel_lowering = KernelLowering::Device;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder
}

fn expected_step(range: &radix_mir::validate::MirCarriedRange, state_ty: TypeId, id: u32) -> MirCarriedStep {
    MirCarriedStep {
        entry: range.entry,
        function: MirFunctionId(id),
        state: range.state,
        inputs: vec![MirLocalId(1)],
        captures: Vec::new(),
        state_ty: MirType::semantic(state_ty),
        exit: range.exit,
        innermost_loop: range.counter,
        bound: range.bound,
    }
}

#[test]
fn carried_reduce_device_record_fold_extracts_private_step_and_marker() {
    for state_kind in [struct_state as fn(&mut TypeTable, TypeId) -> TypeId, record_state] {
        let fixture = new_fixture(state_kind);
        let expr = carried(&fixture, 3, false, next_body(&fixture));
        let mut builder = device_builder(&fixture);
        let result = builder.lower_carried_reduce_expr(&expr);
        assert!(result.is_some(), "device record carried reduce must lower");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        // The inline reference fold is unchanged: one initial store and one replacement.
        let state = builder
            .bindings
            .get(&fixture.carry_def)
            .expect("carry bound")
            .local;
        let stores = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter(
                |stmt| matches!(&stmt.kind, MirStatementKind::Assign { place, .. } if *place == MirPlace::local(state)),
            )
            .count();
        assert_eq!(stores, 2, "the inline fold keeps its initial state and one replacement");

        let ranges = builder.scopes.carried_ranges.clone();
        assert_eq!(ranges.len(), 1, "one carried range");
        let range = &ranges[0];
        let step = range
            .step
            .clone()
            .expect("record fold records a private step");
        assert_eq!(step.function, MirFunctionId(builder.signature.parent_function_id.0 + 1));
        assert_eq!(step.entry, range.entry);
        assert_eq!(step.exit, range.exit);
        assert_eq!(step.innermost_loop, range.counter);
        assert_eq!(step.bound, range.bound, "the step references the evaluated source bound");
        assert_eq!(step.state_ty, MirType::semantic(fixture.state_ty));

        let steps = builder.take_synthetic_functions();
        assert_eq!(steps.len(), 1, "one private step");
        let function = &steps[0];
        assert_eq!(function.id, step.function);
        assert_eq!(function.return_ty, step.state_ty);
        let names: Vec<_> = function.params.iter().map(|param| param.name).collect();
        assert_eq!(names, [Some(Symbol(838)), Some(Symbol(836))], "state then iteration binder");
        assert_eq!(function.params[0].local, step.state);
        assert_eq!(function.params[1].local, step.inputs[0]);
        assert!(
            function.blocks.iter().any(|block| matches!(
                &block.terminator.kind,
                MirTerminatorKind::Return(Some(MirOperand::Place(place))) if *place == MirPlace::local(step.state)
            )),
            "the step returns its state slot"
        );
        let metadata = builder
            .synthetics
            .device_metadata
            .get(&step.function)
            .cloned()
            .expect("the step carries device metadata");
        assert_eq!(metadata.origin, MirFunctionOrigin::SyntheticKernelClosure);
        assert_eq!(metadata.visibility, MirFunctionVisibility::Private);
        assert_eq!(metadata.shader_stage, MirKernelShaderStage::Compute);
        assert_eq!(metadata.identity.parent, range.entry);
    }
}

#[test]
fn carried_reduce_device_record_step_admits_implied_start_and_empty_range() {
    for (end, implied_start) in [(0, true), (0, false), (5, true)] {
        let fixture = new_fixture(struct_state);
        let expr = carried(&fixture, end, implied_start, next_body(&fixture));
        let mut builder = device_builder(&fixture);
        builder.lower_carried_reduce_expr(&expr);
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let range = &builder.scopes.carried_ranges[0];
        assert!(range.step.is_some(), "end {end} implied {implied_start} records a step");
        assert_eq!(range.step.as_ref().map(|step| step.bound), Some(range.bound));
        // The bound is evaluated once into its own local before the loop condition.
        let bound_stores = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter(|stmt| matches!(&stmt.kind, MirStatementKind::Assign { place, .. } if *place == MirPlace::local(range.bound)))
            .count();
        assert_eq!(bound_stores, 1, "the bound is evaluated exactly once");
        // The incoming state is initialized before the bound is evaluated.
        let first_store = |local: MirLocalId| {
            builder
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(block, open)| {
                    open.statements
                        .iter()
                        .enumerate()
                        .filter(move |(_, stmt)| {
                            matches!(&stmt.kind, MirStatementKind::Assign { place, .. }
                                if matches!(place.base, MirPlaceBase::Local(id) if id == local))
                        })
                        .map(move |(index, _)| (block, index))
                })
                .next()
        };
        let init = first_store(range.state).expect("the state has an initial store");
        let bound = first_store(range.bound).expect("the bound has a store");
        assert!(init < bound, "init {init:?} precedes bound {bound:?}");
        let steps = builder.take_synthetic_functions();
        assert_eq!(steps.len(), 1);
    }
}

#[test]
fn carried_reduce_step_returns_incoming_state_on_stop() {
    let fixture = new_fixture(struct_state);
    let expr = carried(&fixture, 3, false, stop_body(&fixture));
    let mut builder = device_builder(&fixture);
    builder.lower_carried_reduce_expr(&expr);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let step = builder.scopes.carried_ranges[0].step.clone().expect("step");
    let _ = step;
    let steps = builder.take_synthetic_functions();
    assert_eq!(steps.len(), 1);
    let returns = steps[0]
        .blocks
        .iter()
        .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_))))
        .count();
    assert_eq!(returns, 1, "a stop-only body returns the incoming state once");
}

#[test]
fn carried_reduce_step_is_limited_to_device_record_folds() {
    // Scalar state in device lowering keeps only the inline fold.
    let fixture = new_fixture(scalar_state);
    let expr = carried(&fixture, 3, false, next_body(&fixture));
    let mut builder = device_builder(&fixture);
    builder.lower_carried_reduce_expr(&expr);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(builder.scopes.carried_ranges[0].step.is_none());
    assert!(builder.take_synthetic_functions().is_empty());

    // A record fold under host lowering keeps only the inline fold.
    let fixture = new_fixture(struct_state);
    let expr = carried(&fixture, 3, false, next_body(&fixture));
    let mut builder = FunctionBuilder::new(&fixture.types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.lower_carried_reduce_expr(&expr);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(builder.scopes.carried_ranges[0].step.is_none());
    assert!(builder.take_synthetic_functions().is_empty());
}

#[test]
fn carried_reduce_device_record_fold_refuses_nested_fold_by_name() {
    let fixture = new_fixture(struct_state);
    let inner = carried(&fixture, 2, false, next_body(&fixture));
    let body = HirBlock::simple(
        vec![HirStatement { id: HirId(850), kind: HirStatementKind::Expr(inner), span: Span::default() }],
        None,
        Span::default(),
    );
    let expr = carried(&fixture, 3, false, body);
    let mut builder = device_builder(&fixture);
    builder.lower_carried_reduce_expr(&expr);
    assert!(
        builder
            .errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_carried_reduce_nested_fold_in_device_step"),
        "expected the nested-fold refusal, got {:?}",
        builder.errors
    );
    // The inner fold's marker is propagated with its own step; the outer fold keeps only its
    // inline range and is refused by name.
    let ranges = builder.scopes.carried_ranges.clone();
    assert_eq!(ranges.len(), 2, "the inner and outer folds both record their ranges");
    let inner = ranges
        .iter()
        .find(|range| range.step.is_some())
        .expect("the inner fold's marker survives with its step");
    let outer = ranges
        .iter()
        .find(|range| range.step.is_none())
        .expect("the outer fold records no step");
    assert_eq!(outer.entry, inner.entry, "both markers name the same enclosing function");
    let inner_step = inner.step.as_ref().unwrap().function;
    let steps = builder.take_synthetic_functions();
    assert_eq!(steps.len(), 1, "only the inner step is registered");
    assert_eq!(steps[0].id, inner_step);
}

#[test]
fn carried_reduce_step_marker_matches_range() {
    let fixture = new_fixture(struct_state);
    let expr = carried(&fixture, 3, false, next_body(&fixture));
    let mut builder = device_builder(&fixture);
    builder.lower_carried_reduce_expr(&expr);
    let range = builder.scopes.carried_ranges[0].clone();
    assert_eq!(
        range.step,
        Some(expected_step(
            &range,
            fixture.state_ty,
            builder.signature.parent_function_id.0 + 1
        ))
    );
}

#[test]
fn carried_reduce_device_record_fold_refuses_unadmitted_range_shapes_by_name() {
    // An explicit nonzero start, an inclusive bound and a non-unit stride are not admitted
    // heads: their endpoint is not the step count, so the fold is refused by name and keeps
    // only its inline range without a step.
    for shape in [
        RangeShape { start: 2, end: 8, implied_start: false, kind: HirRangeKind::Exclusive, step: None },
        RangeShape { start: 0, end: 8, implied_start: true, kind: HirRangeKind::Inclusive, step: None },
        RangeShape { start: 0, end: 8, implied_start: true, kind: HirRangeKind::Exclusive, step: Some(2) },
    ] {
        let fixture = new_fixture(struct_state);
        let expr = carried_with(&fixture, range_source(&fixture, 833, shape), next_body(&fixture));
        let mut builder = device_builder(&fixture);
        builder.lower_carried_reduce_expr(&expr);
        assert!(
            builder
                .errors
                .iter()
                .any(|error| error.issue == "unsupported_mir_lowering_carried_reduce_range_shape_in_device_step"),
            "start {} end {} kind {:?} step {:?}: expected the range-shape refusal, got {:?}",
            shape.start,
            shape.end,
            shape.kind,
            shape.step,
            builder.errors
        );
        assert_eq!(builder.scopes.carried_ranges.len(), 1, "the inline range is still recorded");
        assert!(
            builder.scopes.carried_ranges[0].step.is_none(),
            "no step for an unadmitted head"
        );
        assert!(builder.take_synthetic_functions().is_empty(), "no private step is registered");
    }
}

#[test]
fn carried_reduce_device_record_fold_admits_literal_zero_start() {
    // An explicit literal zero start is the same head as an implied zero start.
    let fixture = new_fixture(struct_state);
    let expr = carried(&fixture, 6, false, next_body(&fixture));
    let mut builder = device_builder(&fixture);
    builder.lower_carried_reduce_expr(&expr);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let range = &builder.scopes.carried_ranges[0];
    let step = range
        .step
        .as_ref()
        .expect("a literal zero start records a step");
    assert_eq!(step.bound, range.bound, "the admitted count is the evaluated bound");
    assert_eq!(step.inputs.len(), 1);
    assert!(step.captures.is_empty());
}

/// Two aligned implied-zero ranges of `length` over a structural record state.
fn lockstep_fixture(length: u64) -> (StepFixture, DefId, HirExpression) {
    let mut fixture = new_fixture(record_state);
    let interval = fixture.types.intervallum(fixture.numerus);
    let mut sources = vec![
        range_source(&fixture, 860, admitted(length)),
        range_source(&fixture, 864, admitted(length)),
    ];
    for source in &mut sources {
        source.ty = Some(interval);
    }
    let second_def = DefId(869);
    let nest = HirExpression {
        id: fixture.nest_id,
        kind: HirExpressionKind::ForLockstep {
            sources,
            coordinates: Vec::new(),
            bindings: vec![(fixture.item_def, Symbol(836)), (second_def, Symbol(870))],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: next_body(&fixture),
            mutable: false,
            thread: None,
        },
        ty: Some(fixture.vacuum),
        span: Span::default(),
    };
    let expr = carried_with_nest(&fixture, nest);
    (fixture, second_def, expr)
}

#[test]
fn carried_reduce_device_record_fold_extracts_range_lockstep_step() {
    // Two aligned implied-zero ranges: the step takes the state, then both binders in source
    // order, and the inline fold keeps its ordinary lockstep alignment.
    let (fixture, _, expr) = lockstep_fixture(4);
    let mut builder = device_builder(&fixture);
    builder.lower_carried_reduce_expr(&expr);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let range = &builder.scopes.carried_ranges[0];
    let step = range
        .step
        .clone()
        .expect("a range-lockstep fold records a step");
    assert_eq!(step.bound, range.bound);
    assert_eq!(step.inputs.len(), 2, "one input per lockstep binder");
    assert!(step.captures.is_empty());
    let steps = builder.take_synthetic_functions();
    assert_eq!(steps.len(), 1);
    let names: Vec<_> = steps[0].params.iter().map(|param| param.name).collect();
    assert_eq!(
        names,
        [Some(Symbol(838)), Some(Symbol(836)), Some(Symbol(870))],
        "state then both binders"
    );
    assert_eq!(steps[0].params[1].local, step.inputs[0]);
    assert_eq!(steps[0].params[2].local, step.inputs[1]);
    assert_eq!(steps[0].params[2].name, Some(Symbol(870)));
}

/// An admitted pair of empty lockstep ranges still lowers the fold's loop scaffolding, so
/// its marker records the actual count of zero and its private step exists.
#[test]
fn carried_reduce_device_record_fold_empty_lockstep_records_zero_count_step() {
    let (fixture, _, expr) = lockstep_fixture(0);
    let mut builder = device_builder(&fixture);
    builder.lower_carried_reduce_expr(&expr);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let ranges = builder.scopes.carried_ranges.clone();
    assert_eq!(ranges.len(), 1, "an empty lockstep fold still records its range");
    let range = &ranges[0];
    let step = range
        .step
        .clone()
        .expect("an empty lockstep fold records a private step");
    assert_eq!(step.bound, range.bound);
    assert_eq!(step.inputs.len(), 2, "one input per lockstep binder");
    // The bound local holds the actual count: zero for the empty walk.
    let bound_value = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::Assign { place, value, .. }
                if matches!(place.base, MirPlaceBase::Local(id) if id == range.bound) =>
            {
                Some(value.kind.clone())
            }
            _ => None,
        })
        .expect("the bound local is assigned");
    assert_eq!(bound_value, MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))));
    let steps = builder.take_synthetic_functions();
    assert_eq!(steps.len(), 1);
    let names: Vec<_> = steps[0].params.iter().map(|param| param.name).collect();
    assert_eq!(names, [Some(Symbol(838)), Some(Symbol(836)), Some(Symbol(870))]);
}

#[test]
fn carried_reduce_device_record_fold_carries_enclosing_locals_into_step() {
    // The body reads an enclosing local besides the state and binder: it becomes a trailing
    // step parameter recorded as a capture, and the inline fold lowers without errors.
    let fixture = new_fixture(struct_state);
    let factor_def = DefId(875);
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(876),
            kind: HirStatementKind::ReduceNext(HirExpression {
                id: HirId(877),
                kind: HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(path(878, fixture.carry_def, fixture.state_ty)),
                    Box::new(path(879, factor_def, fixture.state_ty)),
                ),
                ty: Some(fixture.state_ty),
                span: Span::default(),
            }),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let expr = carried(&fixture, 3, true, body);
    let mut builder = device_builder(&fixture);
    let factor_local = builder.next_local_id();
    builder.storage.locals.push(MirLocalDecl {
        id: factor_local,
        name: Some(Symbol(880)),
        ty: MirType::semantic(fixture.state_ty),
        mutable: false,
        span: Span::default(),
    });
    builder.bindings.insert(
        factor_def,
        LocalBinding { local: factor_local, ty: MirType::semantic(fixture.state_ty) },
    );
    builder.lower_carried_reduce_expr(&expr);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let range = &builder.scopes.carried_ranges[0];
    let step = range
        .step
        .clone()
        .expect("a captured local does not block extraction");
    assert_eq!(step.captures.len(), 1, "one enclosing local is captured");
    assert_eq!(step.captures[0].source, factor_local);
    let steps = builder.take_synthetic_functions();
    assert_eq!(steps.len(), 1);
    let names: Vec<_> = steps[0].params.iter().map(|param| param.name).collect();
    assert_eq!(
        names,
        [Some(Symbol(838)), Some(Symbol(836)), Some(Symbol(880))],
        "state, binder, capture"
    );
    assert_eq!(steps[0].params[2].local, step.captures[0].param);
}

fn dynamic_lockstep_fixture(kind: HirRangeKind) -> (StepFixture, HirExpression, DefId) {
    let (fixture, _, mut expr) = lockstep_fixture(0);
    let limit = DefId(884);
    let HirExpressionKind::CarriedReduce { nest, .. } = &mut expr.kind else {
        unreachable!()
    };
    let HirExpressionKind::ForLockstep { sources, .. } = &mut nest.kind else {
        unreachable!()
    };
    for source in sources {
        let HirExpressionKind::Range { end, kind: axis_kind, .. } = &mut source.kind else {
            unreachable!()
        };
        *axis_kind = kind;
        **end = path(end.id.0, limit, fixture.numerus);
    }
    (fixture, expr, limit)
}

#[test]
fn carried_reduce_device_record_lockstep_refuses_dynamic_inclusive_range() {
    let (fixture, expr, limit) = dynamic_lockstep_fixture(HirRangeKind::Inclusive);
    let mut builder = device_builder(&fixture);
    builder.add_param(limit, Symbol(885), fixture.numerus, HirParamMode::Owned, Span::default());
    assert!(builder.lower_carried_reduce_expr(&expr).is_none());
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_carried_reduce_range_shape_in_device_step"
    );
    assert!(builder.take_synthetic_functions().is_empty());
}

#[test]
fn carried_reduce_device_record_lockstep_records_dynamic_aligned_count() {
    let (fixture, expr, limit) = dynamic_lockstep_fixture(HirRangeKind::Exclusive);
    let mut builder = device_builder(&fixture);
    builder.add_param(limit, Symbol(885), fixture.numerus, HirParamMode::Owned, Span::default());
    let limit_local = builder.bindings[&limit].local;
    assert!(builder.lower_carried_reduce_expr(&expr).is_some());
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let range = &builder.scopes.carried_ranges[0];
    let step = range
        .step
        .as_ref()
        .expect("dynamic lockstep has a private step");
    assert_eq!(step.bound, range.bound);
    assert_eq!(step.inputs.len(), 2);
    assert_ne!(step.bound, range.state);

    let endpoint_stores: Vec<_> = builder.blocks.iter().flat_map(|block| &block.statements).filter_map(|stmt| {
        let MirStatementKind::Assign { place, value } = &stmt.kind else { return None };
        matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if *source == MirPlace::local(limit_local)).then_some(place.clone())
    }).collect();
    assert_eq!(endpoint_stores.len(), 2, "each source evaluates its endpoint once");
    let (aligned_block, mismatch_block) = builder
        .blocks
        .iter()
        .find_map(|block| {
            let MirTerminatorKind::Branch { then_block, else_block, .. } = &block.terminator.as_ref()?.kind else {
                return None;
            };
            let mismatch = &builder.blocks[else_block.0 as usize];
            mismatch
                .statements
                .iter()
                .any(|stmt| {
                    matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
            if call.intrinsic == MirIntrinsic::Panic
                && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))]
                    if *message == builder.context.diagnostics.lockstep_length_mismatch))
                })
                .then_some((&builder.blocks[then_block.0 as usize], mismatch))
        })
        .expect("normal lockstep alignment precedes count recording");
    assert!(matches!(
        mismatch_block.terminator.as_ref().unwrap().kind,
        MirTerminatorKind::Unreachable
    ));
    let MirTerminatorKind::Branch { then_block, else_block, .. } = aligned_block.terminator.as_ref().unwrap().kind
    else {
        panic!("aligned path clamps the count to zero for a nonpositive endpoint");
    };
    let positive = &builder.blocks[then_block.0 as usize];
    let done = &builder.blocks[else_block.0 as usize];
    let positive_store = positive
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::Assign { place, value }
                if matches!(&value.kind,
            MirValueKind::Operand(MirOperand::Place(source)) if *source == endpoint_stores[0]) =>
            {
                Some(place)
            }
            _ => None,
        })
        .expect("positive count uses the evaluated first endpoint");
    assert!(
        aligned_block
            .statements
            .iter()
            .any(|stmt| matches!(&stmt.kind,
        MirStatementKind::Assign { place, value } if place == positive_store
            && matches!(&value.kind, MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))))))
    );
    assert!(done.statements.iter().any(|stmt| matches!(&stmt.kind,
        MirStatementKind::Assign { place, value } if *place == MirPlace::local(step.bound)
            && matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if source == positive_store))));
}

#[test]
fn carried_reduce_device_record_fold_refuses_multilevel_nest_by_name() {
    let fixture = new_fixture(struct_state);
    let inner = carried(&fixture, 2, true, next_body(&fixture));
    let HirExpressionKind::CarriedReduce { mut nest, .. } = inner.kind else {
        unreachable!()
    };
    nest.id = HirId(886);
    let body = HirBlock::simple(
        vec![HirStatement { id: HirId(887), kind: HirStatementKind::Expr(*nest), span: Span::default() }],
        None,
        Span::default(),
    );
    let mut expr = carried(&fixture, 3, true, body);
    let HirExpressionKind::CarriedReduce { levels, .. } = &mut expr.kind else {
        unreachable!()
    };
    *levels = 2;
    let mut builder = device_builder(&fixture);
    assert!(builder.lower_carried_reduce_expr(&expr).is_none());
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_carried_reduce_multilevel_nest_in_device_step"
    );
    assert!(builder.scopes.carried_ranges.is_empty());
    assert!(builder.take_synthetic_functions().is_empty());
}

#[test]
fn carried_reduce_device_record_single_range_clamps_dynamic_empty_count() {
    let fixture = new_fixture(struct_state);
    let limit = DefId(884);
    let mut source = range_source(&fixture, 833, admitted(0));
    let HirExpressionKind::Range { end, .. } = &mut source.kind else {
        panic!("fixture is a range");
    };
    **end = path(end.id.0, limit, fixture.numerus);
    let expr = carried_with(&fixture, source, next_body(&fixture));
    let mut builder = device_builder(&fixture);
    builder.add_param(limit, Symbol(885), fixture.numerus, HirParamMode::Owned, Span::default());
    let limit = MirPlace::local(builder.bindings[&limit].local);
    builder.lower_carried_reduce_expr(&expr).unwrap();
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let range = &builder.scopes.carried_ranges[0];
    let count = MirPlace::local(range.step.as_ref().unwrap().bound);
    let endpoint_stores: Vec<_> = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| {
            let MirStatementKind::Assign { place, value } = &stmt.kind else {
                return None;
            };
            matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if *source == limit).then_some(place)
        })
        .collect();
    assert_eq!(endpoint_stores.len(), 1);
    let endpoint = endpoint_stores[0];
    assert_ne!(count, *endpoint);
    let setup = builder
        .blocks
        .iter()
        .find(|block| {
            block.statements.iter().any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::Assign { place, value } if *place == count
            && matches!(value.kind, MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0)))))
            })
        })
        .expect("empty count is initialized to zero");
    let Some(MirTerminatorKind::Branch { then_block, else_block, .. }) =
        setup.terminator.as_ref().map(|term| &term.kind)
    else {
        panic!("count is updated only for a positive endpoint");
    };
    assert!(setup.statements.iter().any(|stmt| matches!(&stmt.kind, MirStatementKind::Assign { value, .. }
        if matches!(&value.kind, MirValueKind::Binary { op: MirBinOp::Gt, lhs: MirOperand::Place(source), rhs: MirOperand::Constant(MirConstant::Int(0)) } if source == endpoint))));
    let positive = &builder.blocks[then_block.0 as usize];
    assert!(positive.statements.iter().any(|stmt| matches!(&stmt.kind, MirStatementKind::Assign { place, value }
        if *place == count && matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if source == endpoint))));
    assert!(
        matches!(positive.terminator.as_ref().map(|term| &term.kind), Some(MirTerminatorKind::Goto(done)) if done == else_block)
    );
}

#[test]
fn carried_reduce_plain_range_marker_clamps_dynamic_count() {
    for device in [false, true] {
        let fixture = new_fixture(scalar_state);
        let limit = DefId(884);
        let mut source = range_source(&fixture, 833, admitted(0));
        let HirExpressionKind::Range { end, .. } = &mut source.kind else {
            unreachable!()
        };
        **end = path(end.id.0, limit, fixture.numerus);
        let expr = carried_with(&fixture, source, next_body(&fixture));
        let mut builder = if device {
            device_builder(&fixture)
        } else {
            let mut builder = FunctionBuilder::new(&fixture.types);
            let entry = builder.fresh_block(Span::default());
            builder.switch_to(entry);
            builder
        };
        builder.add_param(limit, Symbol(885), fixture.numerus, HirParamMode::Owned, Span::default());
        let limit = MirPlace::local(builder.bindings[&limit].local);
        builder.lower_carried_reduce_expr(&expr).unwrap();
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let count = MirPlace::local(builder.scopes.carried_ranges[0].bound);
        let endpoint_stores: Vec<_> = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|stmt| {
                let MirStatementKind::Assign { place, value } = &stmt.kind else {
                    return None;
                };
                matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if *source == limit)
                    .then_some(place)
            })
            .collect();
        assert_eq!(endpoint_stores.len(), 1, "endpoint evaluated once");
        let endpoint = endpoint_stores[0];
        assert_ne!(&count, endpoint);
        assert!(
            builder
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|stmt| matches!(&stmt.kind,
            MirStatementKind::Assign { value, .. } if matches!(&value.kind,
                MirValueKind::Binary { op: MirBinOp::Lt, rhs: MirOperand::Place(source), .. } if source == endpoint))),
            "inline loop still compares against the evaluated endpoint"
        );
        let setup = builder
            .blocks
            .iter()
            .find(|block| {
                block.statements.iter().any(|stmt| {
                    matches!(&stmt.kind,
            MirStatementKind::Assign { place, value } if *place == count && matches!(value.kind,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0)))))
                })
            })
            .unwrap();
        let Some(MirTerminatorKind::Branch { condition, then_block, else_block }) =
            setup.terminator.as_ref().map(|term| &term.kind)
        else {
            panic!("expected count branch")
        };
        assert!(setup.statements.iter().any(|stmt| matches!(&stmt.kind, MirStatementKind::Assign { place, value }
            if matches!(condition, MirOperand::Temp(temp) if *place == MirPlace::temp(*temp)) && matches!(&value.kind,
                MirValueKind::Binary { op: MirBinOp::Gt, lhs: MirOperand::Place(source), rhs: MirOperand::Constant(MirConstant::Int(0)) } if source == endpoint))));
        let positive = &builder.blocks[then_block.0 as usize];
        assert!(positive.statements.iter().any(|stmt| matches!(&stmt.kind, MirStatementKind::Assign { place, value }
            if *place == count && matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if source == endpoint))));
        assert!(
            matches!(positive.terminator.as_ref().map(|term| &term.kind), Some(MirTerminatorKind::Goto(done)) if done == else_block)
        );
        // Evaluate the emitted clamp instructions for both sides of its branch.
        for (end, expected) in [(-5, 0), (0, 0), (7, 7)] {
            let mut value = None;
            let mut condition_value = None;
            for stmt in &setup.statements {
                if let MirStatementKind::Assign { place, value: assigned } = &stmt.kind {
                    if *place == count {
                        if let MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(n))) = assigned.kind {
                            value = Some(n);
                        }
                    }
                    if matches!(condition, MirOperand::Temp(temp) if *place == MirPlace::temp(*temp)) {
                        if let MirValueKind::Binary {
                            op: MirBinOp::Gt,
                            rhs: MirOperand::Constant(MirConstant::Int(n)),
                            ..
                        } = &assigned.kind
                        {
                            condition_value = Some(end > *n);
                        }
                    }
                }
            }
            if condition_value.expect("comparison assigned") {
                for stmt in &positive.statements {
                    if let MirStatementKind::Assign { place, value: assigned } = &stmt.kind {
                        if *place == count
                            && matches!(&assigned.kind, MirValueKind::Operand(MirOperand::Place(source)) if source == endpoint)
                        {
                            value = Some(end);
                        }
                    }
                }
            }
            assert_eq!(value, Some(expected), "endpoint {end}");
        }
    }
}
