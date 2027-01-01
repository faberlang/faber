#![cfg(feature = "private-tests")]
use super::*;

#[test]
fn inferred_kernel_role_alone_does_not_enable_slice_alias_lowering() {
    let types = TypeTable::new();
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    assert!(!builder.is_device_kernel_entry_lowering());

    builder.device.kernel_slice_aliases_admitted = true;
    assert!(builder.is_device_kernel_entry_lowering());
}

#[test]
fn only_checker_recorded_access_ids_lower_to_proven_indexes() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let index_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    let index_local = builder.add_test_binding(index_def, MirType::semantic(int_ty), false);
    let index = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(index_def),
        ty: Some(int_ty),
        span: Span::default(),
    };
    builder.context.shapes_mut().proven_indexes.insert(HirId(2));

    let base = MirPlace::local(MirLocalId(0));
    let proven = builder
        .lower_index_projection(&base, None, &index, HirId(2))
        .expect("proven index lowers");
    let checked = builder
        .lower_index_projection(&base, None, &index, HirId(3))
        .expect("ordinary index lowers");
    let operand = MirOperand::Place(MirPlace::local(index_local));
    assert_eq!(proven, MirProjection::ProvenIndex(operand.clone()));
    assert_eq!(checked, MirProjection::Index(operand));
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

#[test]
fn host_kernel_tensor_view_index_list_lowers_to_its_scalar_coordinate() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let vector_width = types.intern_index(IndexExpr::Literal(4));
    let vector_ty = types.intern(Type::Vector(f32_ty, vector_width));
    let tensor_shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(vector_ty, tensor_shape);
    let list_capacity = types.intern_index(IndexExpr::Literal(1));
    let coordinate_list_ty = types.bounded_array(i32_ty, list_capacity);

    let coordinate_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Host;
    let coordinate_local = builder.add_test_binding(coordinate_def, MirType::semantic(i32_ty), false);
    let coordinate = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(coordinate_def),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let index_list = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(coordinate)]),
        ty: Some(coordinate_list_ty),
        span: Span::default(),
    };

    let projection = builder
        .lower_index_projection(&MirPlace::local(MirLocalId(0)), Some(tensor_ty), &index_list, HirId(3))
        .expect("tensor coordinate list lowers");
    assert_eq!(
        projection,
        MirProjection::Index(MirOperand::Place(MirPlace::local(coordinate_local))),
        "host-kernel tensor view indexes must carry the scalar i32 coordinate, not the coordinate list"
    );
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

#[test]
fn tensor_bracket_get_preserves_element_type_when_widening_to_signed() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let signed_ty = types.primitive(Primitive::Signed);
    let int_ty = types.primitive(Primitive::Int);
    let opt_signed_ty = types.option(signed_ty);
    let opt_i32_ty = types.option(i32_ty);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor_ty = types.tensor_with_shape(i32_ty, shape);
    let dyn_dim = types.intern_index(IndexExpr::Param(Symbol(99)));
    let dyn_tensor_ty = types.tensor_with_shape(i32_ty, dyn_dim);
    let list_capacity = types.intern_index(IndexExpr::Literal(1));
    let coord_list_ty = types.bounded_array(int_ty, list_capacity);

    let lower_read = |recv_ty: TypeId, expr_ty: TypeId| {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let recv_def = DefId(17);
        builder.add_test_binding(recv_def, MirType::semantic(recv_ty), false);
        let object = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(recv_def),
            ty: Some(recv_ty),
            span: Span::default(),
        };
        let index_elem = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(int_ty),
            span: Span::default(),
        };
        let index = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(index_elem)]),
            ty: Some(coord_list_ty),
            span: Span::default(),
        };
        let expr = HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Index(Box::new(object.clone()), Box::new(index.clone())),
            ty: Some(expr_ty),
            span: Span::default(),
        };
        builder
            .lower_tensor_bracket_get(&object, &index, &expr)
            .expect("tensor bracket read lowers");
        let calls: Vec<_> = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|stmt| match &stmt.kind {
                MirStatementKind::RuntimeCall { call, .. } => Some(call.clone()),
                _ => None,
            })
            .collect();
        (calls, builder.errors)
    };

    // Widening i32 -> signed keeps TensorGet typed as i32 and appends a widening Convert.
    let (widened, errors) = lower_read(tensor_ty, signed_ty);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert_eq!(widened.len(), 2);
    assert_eq!(widened[0].intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorGet));
    assert_eq!(widened[0].return_ty.semantic_id(), i32_ty);
    assert!(matches!(
        &widened[1].intrinsic,
        MirIntrinsic::Convert(conv)
            if conv.source_ty.semantic_id() == i32_ty && conv.target_ty.semantic_id() == signed_ty
    ));

    // Checked optional widening i32 -> option<signed> keeps TensorGet typed as i32 and converts.
    let (opt_widened, errors) = lower_read(tensor_ty, opt_signed_ty);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert_eq!(opt_widened[0].intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorGet));
    assert_eq!(opt_widened[0].return_ty.semantic_id(), i32_ty);
    assert!(matches!(
        &opt_widened[1].intrinsic,
        MirIntrinsic::Convert(conv)
            if conv.source_ty.semantic_id() == i32_ty && conv.target_ty.semantic_id() == signed_ty
    ));

    // Dynamic-shape optional read preserves option<i32> on TensorGet (no trapping unwrap).
    let (dyn_opt, errors) = lower_read(dyn_tensor_ty, opt_i32_ty);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert_eq!(dyn_opt.len(), 1);
    assert_eq!(dyn_opt[0].return_ty.semantic_id(), opt_i32_ty);

    // Invalid narrowing (i32 -> i8) is not rewritten into a widening conversion.
    let (narrowed, errors) = lower_read(tensor_ty, i8_ty);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert_eq!(narrowed.len(), 1);
    assert_eq!(narrowed[0].return_ty.semantic_id(), i8_ty);
}

#[test]
fn a_proven_tensor_coordinate_list_lowers_to_a_proven_index_projection() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let row_extent = types.intern_index(IndexExpr::Literal(8));
    let one = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![row_extent, one]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let list_capacity = types.intern_index(IndexExpr::Literal(2));
    let coordinate_list_ty = types.bounded_array(i32_ty, list_capacity);

    let row_def = DefId(17);
    let witness = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let zero = types.intern_index(IndexExpr::Literal(0));
    let row_ty = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, witness);
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Host;
    builder.add_test_binding(row_def, MirType::semantic(row_ty), false);
    let row =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Path(row_def), ty: Some(row_ty), span: Span::default() };
    let literal = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let index_list = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(row), HirArrayElement::Expr(literal)]),
        ty: Some(coordinate_list_ty),
        span: Span::default(),
    };
    builder.context.shapes_mut().proven_indexes.insert(HirId(4));

    let projection = builder
        .lower_index_projection(&MirPlace::local(MirLocalId(0)), Some(tensor_ty), &index_list, HirId(4))
        .expect("proven tensor coordinate list lowers");
    assert!(
        matches!(projection, MirProjection::ProvenIndex(_)),
        "the checker proof becomes a ProvenIndex projection, got {projection:?}"
    );
}

#[test]
fn an_unproven_tensor_coordinate_list_lowers_to_a_checked_index_projection() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let row_extent = types.intern_index(IndexExpr::Literal(8));
    let one = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![row_extent, one]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let list_capacity = types.intern_index(IndexExpr::Literal(2));
    let coordinate_list_ty = types.bounded_array(i32_ty, list_capacity);

    let row_def = DefId(17);
    let witness = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let zero = types.intern_index(IndexExpr::Literal(0));
    let row_ty = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, witness);
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Host;
    builder.add_test_binding(row_def, MirType::semantic(row_ty), false);
    let row =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Path(row_def), ty: Some(row_ty), span: Span::default() };
    let literal = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let index_list = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(row), HirArrayElement::Expr(literal)]),
        ty: Some(coordinate_list_ty),
        span: Span::default(),
    };

    // The checker recorded no proof for this access, which is what a coordinate
    // whose range ends at another witness than the indexed axis produces.
    let projection = builder
        .lower_index_projection(&MirPlace::local(MirLocalId(0)), Some(tensor_ty), &index_list, HirId(4))
        .expect("unproven tensor coordinate list lowers");
    assert!(
        matches!(projection, MirProjection::Index(_)),
        "an access the checker did not prove stays a checked Index, got {projection:?}"
    );
}

#[test]
fn literal_range_enumeration_stops_on_overflow_and_keeps_inclusive_endpoint() {
    assert_eq!(enumerate_literal_range(1, 4, i128::MAX, false), Some(vec![1]));
    assert_eq!(enumerate_literal_range(i128::MAX, i128::MAX, 1, true), Some(vec![i128::MAX]));
    assert_eq!(enumerate_literal_range(0, 4, 0, false), None);
}

#[test]
fn kernel_slice_with_a_zero_step_is_refused_by_name() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let span = Span::default();
    let literal = |id: u32, value: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(i32_ty),
        span,
    };
    let slot = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(literal(4, 0)),
            end: Box::new(literal(5, 4)),
            step: Some(Box::new(literal(6, 0))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: Some(i32_ty),
        span,
    };
    let inner = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(slot)]),
        ty: None,
        span,
    };
    let base = HirExpression { id: HirId(8), kind: HirExpressionKind::Path(DefId(21)), ty: Some(tensor_ty), span };
    let coordinate = HirExpression { id: HirId(9), kind: HirExpressionKind::Path(DefId(22)), ty: Some(i32_ty), span };
    let outer = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(coordinate)]),
        ty: None,
        span,
    };

    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(DefId(21), MirType::semantic(tensor_ty), false);
    builder.add_test_binding(DefId(22), MirType::semantic(i32_ty), false);
    assert!(
        builder
            .lower_device_range_bracket(&base, &inner, &outer, &outer)
            .is_none()
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
    );
}

#[test]
fn kernel_slice_without_a_matching_outer_coordinate_is_refused_by_name() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let span = Span::default();
    let slot = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: Some(i32_ty),
                span,
            }),
            end: Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                ty: Some(i32_ty),
                span,
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: Some(i32_ty),
        span,
    };
    let inner = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(slot)]),
        ty: None,
        span,
    };
    let base = HirExpression { id: HirId(7), kind: HirExpressionKind::Path(DefId(21)), ty: Some(tensor_ty), span };
    let outer = HirExpression { id: HirId(8), kind: HirExpressionKind::Array(Vec::new()), ty: None, span };

    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(DefId(21), MirType::semantic(tensor_ty), false);
    assert!(
        builder
            .lower_device_range_bracket(&base, &inner, &outer, &outer)
            .is_none()
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
    );
}

#[test]
fn kernel_slice_on_a_non_tensor_base_is_refused_by_name() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let span = Span::default();
    let base = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(21)), ty: Some(i32_ty), span };
    let inner = HirExpression { id: HirId(2), kind: HirExpressionKind::Array(Vec::new()), ty: None, span };
    let outer = HirExpression { id: HirId(3), kind: HirExpressionKind::Array(Vec::new()), ty: None, span };

    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(DefId(21), MirType::semantic(i32_ty), false);
    assert!(
        builder
            .lower_device_range_bracket(&base, &inner, &outer, &outer)
            .is_none()
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
    );
}

#[test]
fn kernel_slice_with_a_non_literal_start_is_refused_by_name() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let span = Span::default();
    let literal = |id: u32, value: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(i32_ty),
        span,
    };
    let start = HirExpression { id: HirId(4), kind: HirExpressionKind::Path(DefId(23)), ty: Some(i32_ty), span };
    let slot = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(start),
            end: Box::new(literal(6, 4)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: Some(i32_ty),
        span,
    };
    let inner = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(slot)]),
        ty: None,
        span,
    };
    let base = HirExpression { id: HirId(8), kind: HirExpressionKind::Path(DefId(21)), ty: Some(tensor_ty), span };
    let outer = HirExpression { id: HirId(9), kind: HirExpressionKind::Array(Vec::new()), ty: None, span };

    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(DefId(21), MirType::semantic(tensor_ty), false);
    builder.add_test_binding(DefId(23), MirType::semantic(i32_ty), false);
    assert_eq!(builder.lower_device_range_bracket(&base, &inner, &outer, &outer), None);
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
    );
}

#[test]
fn fragment_body_range_slice_is_refused_instead_of_becoming_an_alias() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let span = Span::default();
    let literal = |id: u32, value: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(i32_ty),
        span,
    };
    let slot = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(literal(4, 0)),
            end: Box::new(literal(5, 8)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: Some(i32_ty),
        span,
    };
    let inner = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(slot)]),
        ty: None,
        span,
    };
    let base_def = DefId(21);
    let base = HirExpression { id: HirId(7), kind: HirExpressionKind::Path(base_def), ty: Some(tensor_ty), span };
    let init = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Index(Box::new(base), Box::new(inner)),
        ty: Some(tensor_ty),
        span,
    };
    let local_def = DefId(22);
    let local = HirLocal {
        def_id: local_def,
        name: radix_lexer::Symbol(99),
        ty: Some(tensor_ty),
        init: Some(init),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };

    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Device;
    builder.device.role = Some(MirDeviceRole::Fragment);
    builder.add_test_binding(base_def, MirType::semantic(tensor_ty), false);

    assert!(builder.lower_local(&local, span).is_none());
    assert!(
        !builder.device.slice_views.contains_key(&local_def),
        "a helper body must not record a slice view the checker never admitted"
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
    );
}

/// Lower a source through analysis and MIR validation, reporting whether the
/// result contains a converted runtime operand. Panics with the diagnostics
/// when analysis, lowering, or validation refuses the source.
fn lower_window_source(source: &str) -> bool {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered =
        lower_analyzed_unit(view, MirLoweringOptions::default()).expect("marked text indices lower to validated MIR");
    let program = lowered.validated.program();
    program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| matches!(
        &s.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Convert(_))
    ))
}

fn assert_window_indices_lower(source: &str) {
    assert!(lower_window_source(source), "wide index must be converted");
}

#[test]
fn marked_text_parameter_indices_lower_through_pipeline() {
    let case = include_str!(
        "../../../../corpus/behavior/marked-parameter-index/own-and-copy-text-parameters-index-as-text/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    assert_window_indices_lower(source);
}

#[test]
fn ascii_computed_index_lowers_through_pipeline() {
    assert_window_indices_lower("fn last(ascii s) → string { return s[s.length() - 1] }\nmain { print last('abc') }");
}

#[test]
fn computed_text_range_bounds_lower_through_pipeline() {
    let case = include_str!("../../../../corpus/behavior/textus/computed-range-window-reads-the-substring/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    lower_window_source(source);
}
