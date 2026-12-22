//! Witness-ended call arguments defer their checked store to the call site.
//!
//! The ends name the callee's generic size parameters (`Param(A)`), which the caller cannot
//! resolve while it is still evaluating the arguments that bind them. These pins build the
//! caller-side frame by hand: a run-time sibling witness produces `[value, lo, hi]` with `hi`
//! read from argument 1's axis 0, an explicit literal binding folds `hi`, and a missing binding
//! row keeps the named decline.

use super::*;

const CALLEE: DefId = DefId(4096);
const SIZE: Symbol = Symbol(11);
const LOW: Symbol = Symbol(12);
const VALUE: DefId = DefId(17);

/// A builder whose entry block is open, with one int local for the deferred source.
fn base<'a>(types: &'a TypeTable, source_ty: MirType) -> FunctionBuilder<'a> {
    let mut builder = FunctionBuilder::new(types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.add_test_binding(VALUE, source_ty, false);
    builder.begin_witness_call_frame();
    builder.set_witness_call_argument(0);
    builder
}

fn store_site() -> radix_hir::HirStoreSite {
    radix_hir::HirStoreSite {
        kind: radix_hir::HirStoreKind::Argument,
        slot: Some(Symbol(21)),
        inferred_from: None,
        inferred_text: None,
    }
}

fn resolved_call(span: Span, call_id: radix_hir::HirId, witness: IndexId) -> radix_types::ResolvedGenericCall {
    radix_types::ResolvedGenericCall {
        call_span: span,
        call_id: Some(call_id),
        callee: Some(CALLEE),
        bindings: vec![radix_types::ResolvedGenericBinding {
            name: SIZE,
            source: radix_types::GenericBindingSource::Inferred,
            witness: radix_types::GenericWitness::Size(witness),
        }],
    }
}

fn runtime_call<'b>(
    builder: &'b FunctionBuilder<'_>,
    matches: impl Fn(&MirIntrinsic) -> bool,
) -> Option<(&'b MirRuntimeCall, Option<MirTempId>)> {
    builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, destination } = &statement.kind else {
                return None;
            };
            if !matches(&call.intrinsic) {
                return None;
            }
            let destination = match destination {
                Some(MirPlace { base: MirPlaceBase::Temp(temp), .. }) => Some(*temp),
                _ => None,
            };
            Some((call, destination))
        })
}

fn argument_store(builder: &FunctionBuilder<'_>) -> (MirRuntimeCall, MirTempId) {
    let (call, destination) = runtime_call(builder, |intrinsic| {
        matches!(intrinsic, MirIntrinsic::Convert(conversion)
            if conversion.store.as_ref().is_some_and(|site| site.kind == radix_hir::HirStoreKind::Argument))
    })
    .expect("the deferred store Convert is emitted before the call");
    (call.clone(), destination.expect("the store Convert writes a temp"))
}

fn expressions(source_ty: TypeId, row_ty: TypeId, span: Span) -> (HirExpression, HirExpression) {
    let source =
        HirExpression { id: radix_hir::HirId(1), kind: HirExpressionKind::Path(VALUE), ty: Some(source_ty), span };
    let conversion =
        HirExpression { id: radix_hir::HirId(2), kind: HirExpressionKind::Path(VALUE), ty: Some(row_ty), span };
    (source, conversion)
}

#[test]
fn deferred_argument_store_carries_value_lo_and_the_sibling_axis_hi() {
    let span = Span { start: 10, end: 20 };
    let mut types = TypeTable::new();
    let source_ty_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let size = types.intern_index(IndexExpr::Param(SIZE));
    let row_ty = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, size);
    let sibling = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::CallArgumentAxis { argument: 1, axis: 0 }));
    types
        .resolved_generic_calls
        .push(resolved_call(span, radix_hir::HirId(7), zero));
    let source_ty = MirType::semantic(source_ty_id);
    let mut builder = base(&types, source_ty);
    builder.context.shapes_mut().call_size_bindings.insert(
        radix_hir::HirId(7),
        vec![RuntimeSizeBinding { parameter: 0, witness: sibling, span }],
    );

    let (source, conversion) = expressions(source_ty_id, row_ty, span);
    let value = builder
        .lower_conversio(&source, row_ty, &[], None, Some(store_site()), &conversion)
        .expect("the deferred argument lowers its source only");
    builder.end_witness_call_frame();
    let mut arguments = vec![value.clone(), MirOperand::Constant(MirConstant::Int(0))];
    builder
        .emit_call_shape_check(radix_hir::HirId(7), &mut arguments, 0, span)
        .expect("the call site drains the deferred store");

    let (call, store_temp) = argument_store(&builder);
    assert_eq!(call.args.len(), 3, "the store Convert carries [value, lo, hi]");
    assert_eq!(call.args[0], value);
    assert_eq!(
        call.args[1],
        MirOperand::Constant(MirConstant::Int(0)),
        "lo is the literal start"
    );

    let (shape, shape_temp) = runtime_call(&builder, |intrinsic| matches!(intrinsic, MirIntrinsic::TensorShapeSize(_)))
        .expect("the high end reads its run-time extent");
    let MirIntrinsic::TensorShapeSize(expression) = &shape.intrinsic else {
        unreachable!("selected TensorShapeSize");
    };
    assert_eq!(
        expression,
        &MirShapeExpr::TensorAxis { argument: 1, axis: 0 },
        "hi is derived from argument 1's axis 0"
    );
    let shape_temp = shape_temp.expect("the shape read writes a temp");
    assert_eq!(
        shape.return_ty.semantic_id(),
        builder.types.primitive(Primitive::Int),
        "the shape extent is materialized directly as signatus without f64 conversion"
    );
    assert_eq!(
        call.args[2],
        MirOperand::Temp(shape_temp),
        "the high end is the integer shape extent"
    );
    assert_eq!(
        arguments[0],
        MirOperand::Temp(store_temp),
        "the call argument is the converted store value"
    );
}

#[test]
fn shadowed_callee_size_uses_the_call_binding() {
    let span = Span { start: 10, end: 20 };
    let mut types = TypeTable::new();
    let source_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let size = types.intern_index(IndexExpr::Param(SIZE));
    let row = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, size);
    let sibling = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::CallArgumentAxis { argument: 1, axis: 0 }));
    types
        .resolved_generic_calls
        .push(resolved_call(span, radix_hir::HirId(7), zero));
    let mut builder = base(&types, MirType::semantic(source_ty));
    builder.signature.size_params.insert(DefId(99), SIZE);
    builder.context.shapes_mut().call_size_bindings.insert(
        radix_hir::HirId(7),
        vec![RuntimeSizeBinding { parameter: 0, witness: sibling, span }],
    );
    let (source, conversion) = expressions(source_ty, row, span);
    let value = builder
        .lower_conversio(&source, row, &[], None, Some(store_site()), &conversion)
        .unwrap();
    builder.end_witness_call_frame();
    let mut arguments = vec![value, MirOperand::Constant(MirConstant::Int(0))];
    builder
        .emit_call_shape_check(radix_hir::HirId(7), &mut arguments, 0, span)
        .unwrap();
    let (shape, _) = runtime_call(&builder, |intrinsic| matches!(intrinsic, MirIntrinsic::TensorShapeSize(_))).unwrap();
    assert!(matches!(
        shape.intrinsic,
        MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { argument: 1, axis: 0 })
    ));
    argument_store(&builder);
}

#[test]
fn a_parameter_low_end_also_binds_at_the_call_site() {
    let span = Span { start: 90, end: 100 };
    let mut types = TypeTable::new();
    let source_ty_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let low = types.intern_index(IndexExpr::Param(LOW));
    let size = types.intern_index(IndexExpr::Param(SIZE));
    let four = types.intern_index(IndexExpr::Literal(4));
    let row_ty = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, low, size);
    let sibling = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::CallArgumentAxis { argument: 1, axis: 0 }));
    types
        .resolved_generic_calls
        .push(radix_types::ResolvedGenericCall {
            call_span: span,
            call_id: Some(radix_hir::HirId(7)),
            callee: Some(CALLEE),
            bindings: vec![
                radix_types::ResolvedGenericBinding {
                    name: LOW,
                    source: radix_types::GenericBindingSource::Inferred,
                    witness: radix_types::GenericWitness::Size(low),
                },
                radix_types::ResolvedGenericBinding {
                    name: SIZE,
                    source: radix_types::GenericBindingSource::Inferred,
                    witness: radix_types::GenericWitness::Size(four),
                },
            ],
        });
    let source_ty = MirType::semantic(source_ty_id);
    let mut builder = base(&types, source_ty);
    builder.context.shapes_mut().call_size_bindings.insert(
        radix_hir::HirId(7),
        vec![RuntimeSizeBinding { parameter: 0, witness: sibling, span }],
    );

    let (source, conversion) = expressions(source_ty_id, row_ty, span);
    let value = builder
        .lower_conversio(&source, row_ty, &[], None, Some(store_site()), &conversion)
        .expect("the deferred argument lowers its source only");
    builder.end_witness_call_frame();
    let mut arguments = vec![value.clone(), MirOperand::Constant(MirConstant::Int(0))];
    builder
        .emit_call_shape_check(radix_hir::HirId(7), &mut arguments, 0, span)
        .expect("the call site drains the deferred store");

    let (call, _) = argument_store(&builder);
    assert_eq!(call.args.len(), 3, "the store Convert carries [value, lo, hi]");
    assert_eq!(call.args[0], value);
    let (shape, shape_temp) = runtime_call(&builder, |intrinsic| matches!(intrinsic, MirIntrinsic::TensorShapeSize(_)))
        .expect("the low end reads its run-time extent");
    assert_eq!(
        &shape.intrinsic,
        &MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { argument: 1, axis: 0 }),
        "lo is derived from argument 1's axis 0"
    );
    let shape_temp = shape_temp.expect("the shape read writes a temp");
    assert_eq!(
        shape.return_ty.semantic_id(),
        builder.types.primitive(Primitive::Int),
        "the low shape extent is materialized directly as signatus without f64 conversion"
    );
    assert_eq!(call.args[1], MirOperand::Temp(shape_temp), "lo is the integer sibling extent");
    assert_eq!(
        call.args[2],
        MirOperand::Constant(MirConstant::Int(4)),
        "hi folds the static literal binding"
    );
}

#[test]
fn explicit_literal_size_binding_folds_the_high_end() {
    let span = Span { start: 30, end: 40 };
    let mut types = TypeTable::new();
    let source_ty_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let size = types.intern_index(IndexExpr::Param(SIZE));
    let four = types.intern_index(IndexExpr::Literal(4));
    let row_ty = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, size);
    types
        .resolved_generic_calls
        .push(resolved_call(span, radix_hir::HirId(7), four));
    let source_ty = MirType::semantic(source_ty_id);
    let mut builder = base(&types, source_ty);

    let (source, conversion) = expressions(source_ty_id, row_ty, span);
    let value = builder
        .lower_conversio(&source, row_ty, &[], None, Some(store_site()), &conversion)
        .expect("the explicit-size argument defers its store");
    builder.end_witness_call_frame();
    let mut arguments = vec![value, MirOperand::Constant(MirConstant::Int(0))];
    builder
        .emit_call_shape_check(radix_hir::HirId(7), &mut arguments, 0, span)
        .expect("the call site drains the explicit-size store");

    let (call, _) = argument_store(&builder);
    assert_eq!(call.args.len(), 3);
    assert_eq!(call.args[1], MirOperand::Constant(MirConstant::Int(0)));
    assert_eq!(
        call.args[2],
        MirOperand::Constant(MirConstant::Int(4)),
        "an explicit literal size binding stands in for the high end"
    );
}

#[test]
fn a_missing_binding_row_declines_by_name() {
    let span = Span { start: 50, end: 60 };
    let mut types = TypeTable::new();
    let source_ty_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let size = types.intern_index(IndexExpr::Param(SIZE));
    let row_ty = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, size);
    let source_ty = MirType::semantic(source_ty_id);
    let mut builder = base(&types, source_ty);

    let (source, conversion) = expressions(source_ty_id, row_ty, span);
    let value = builder
        .lower_conversio(&source, row_ty, &[], None, Some(store_site()), &conversion)
        .expect("the source still lowers before the binding is needed");
    builder.end_witness_call_frame();
    let mut arguments = vec![value, MirOperand::Constant(MirConstant::Int(0))];
    assert!(
        builder
            .emit_call_shape_check(radix_hir::HirId(7), &mut arguments, 0, span)
            .is_none(),
        "a missing binding row refuses the call"
    );
    assert!(
        builder.errors.iter().any(|error| error.issue
            == "unsupported_mir_lowering_runtime_shape_relation_retains_an_unbound_generic_dimension_not_yet"),
        "expected the unbound-witness decline, got {:?}",
        builder.errors
    );
}

#[test]
fn a_method_receiver_offset_places_the_deferred_store_in_its_abi_slot() {
    let span = Span { start: 70, end: 80 };
    let mut types = TypeTable::new();
    let source_ty_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let size = types.intern_index(IndexExpr::Param(SIZE));
    let row_ty = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, size);
    let sibling = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::CallArgumentAxis { argument: 0, axis: 0 }));
    types
        .resolved_generic_calls
        .push(resolved_call(span, radix_hir::HirId(7), zero));
    let source_ty = MirType::semantic(source_ty_id);
    let mut builder = base(&types, source_ty);
    builder.context.shapes_mut().call_size_bindings.insert(
        radix_hir::HirId(7),
        vec![RuntimeSizeBinding { parameter: 0, witness: sibling, span }],
    );

    let (source, conversion) = expressions(source_ty_id, row_ty, span);
    let value = builder
        .lower_conversio(&source, row_ty, &[], None, Some(store_site()), &conversion)
        .expect("the deferred argument lowers its source only");
    builder.end_witness_call_frame();
    let receiver = MirOperand::Constant(MirConstant::Int(9));
    let mut arguments = vec![
        receiver.clone(),
        value.clone(),
        MirOperand::Constant(MirConstant::Int(0)),
    ];
    builder
        .emit_call_shape_check(radix_hir::HirId(7), &mut arguments, 1, span)
        .expect("the call site drains the deferred store after the receiver");

    let (call, store_temp) = argument_store(&builder);
    assert_eq!(call.args.len(), 3);
    assert_eq!(call.args[0], value, "the deferred value is still the store source");
    let (shape, _) = runtime_call(&builder, |intrinsic| matches!(intrinsic, MirIntrinsic::TensorShapeSize(_)))
        .expect("the high end reads its run-time extent");
    let MirIntrinsic::TensorShapeSize(expression) = &shape.intrinsic else {
        unreachable!("selected TensorShapeSize");
    };
    assert_eq!(
        expression,
        &MirShapeExpr::TensorAxis { argument: 1, axis: 0 },
        "the callee's argument 0 is ABI argument 1 behind the receiver"
    );
    assert_eq!(receiver, arguments[0], "the receiver slot is untouched");
    assert_eq!(
        arguments[1],
        MirOperand::Temp(store_temp),
        "the deferred store lands in the callee's parameter slot, not the receiver's"
    );
}

#[test]
fn witness_store_bounds_use_exact_integer_materialization_without_f64() {
    let span = Span { start: 110, end: 120 };
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let u64_max = types.intern_index(IndexExpr::Literal(u64::MAX));
    let binding = DefId(99);
    let witness = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)));
    let exclusive_hi = types.intern_index(IndexExpr::Affine { base: witness, offset: -1 });
    let sat_u32_ex =
        types.witness_ranged_int(radix_types::IntPolicy::Saturating, NumericWidth::U32, zero, exclusive_hi);
    let sat_u64_lo = types.witness_ranged_int(radix_types::IntPolicy::Saturating, NumericWidth::U64, witness, u64_max);

    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder.add_test_binding(binding, MirType::semantic(int_ty), false);

    let bounds_ex = builder
        .lower_witness_store_bounds(sat_u32_ex, span)
        .expect("0 ‥ N lowers without f64");
    assert_eq!(bounds_ex.len(), 2);
    assert_eq!(bounds_ex[0], MirOperand::Constant(MirConstant::Int(0)));

    let bounds_u64 = builder
        .lower_witness_store_bounds(sat_u64_lo, span)
        .expect("N … u64::MAX lowers without truncating u64::MAX");
    assert_eq!(bounds_u64.len(), 2);
    assert_eq!(bounds_u64[1], MirOperand::Constant(MirConstant::UInt(u64::MAX)));

    let float_ty = types.primitive(Primitive::Float);
    for block in &builder.blocks {
        for statement in &block.statements {
            if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind {
                assert_ne!(
                    call.return_ty.semantic_id(),
                    float_ty,
                    "witness store bounds must never materialize through f64: {:?}",
                    call.intrinsic
                );
            }
        }
    }
    let _ = u64_ty;
}
