use super::*;
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCaptureMode, MirClosureCapture, MirClosureEnvironment, MirClosureEnvironmentId, MirConstant,
    MirFunction, MirFunctionId, MirKeyValueOperand, MirLocal, MirLocalId, MirNamedOperand,
    MirOperand, MirPlace, MirProgram, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{AppliedArg, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn empty_only_aggregates_accept_empty_and_accumulate_item_and_type_errors() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let num = types.primitive(Primitive::Int);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(float, extent));
    let sparse_ty = MirType::semantic(types.sparsa_with_shape(float, extent));
    let pages_ty = MirType::semantic(types.pages(extent));
    let num_ty = MirType::semantic(num);

    for (kind, good_ty, empty_issue, type_issue) in [
        (
            MirAggregateKind::Tensor,
            tensor_ty,
            "mir_validation_tensor_aggregate_construction_supports_only_vacua_in_mir",
            "mir_validation_tensor_aggregate_type_is_not_tensor",
        ),
        (
            MirAggregateKind::SparseTensor,
            sparse_ty,
            "mir_validation_sparse_tensor_aggregate_construction_supports_only_vacua_in_mir",
            "mir_validation_sparse_tensor_aggregate_type_is_not_sparsa",
        ),
        (
            MirAggregateKind::Pages,
            pages_ty,
            "mir_validation_pages_aggregate_construction_supports_only_zero_init_in_mir",
            "mir_validation_pages_aggregate_type_is_not_pages",
        ),
    ] {
        let valid = construct_program(
            &types,
            good_ty,
            vec![],
            kind.clone(),
            MirAggregateFields::Ordered(vec![]),
        );
        assert!(issues(&valid, &types).is_empty());

        let invalid = construct_program(
            &types,
            num_ty,
            vec![],
            kind,
            MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
        );
        let found = issues(&invalid, &types);
        assert!(found.contains(&empty_issue.to_owned()), "got {found:?}");
        assert!(found.contains(&type_issue.to_owned()), "got {found:?}");
    }
}

#[test]
fn complex_aggregate_validates_type_arity_spreads_and_components() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let complex_ty = MirType::semantic(types.complex(float));
    let num_ty = MirType::semantic(types.primitive(Primitive::Int));

    let valid = construct_program(
        &types,
        complex_ty,
        vec![],
        MirAggregateKind::Complex,
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(float_const(1.0)),
            MirAggregateItem::Operand(float_const(2.0)),
        ]),
    );
    assert!(issues(&valid, &types).is_empty());

    let wrong_type = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Complex,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(float_const(1.0))]),
    );
    assert_eq!(
        issues(&wrong_type, &types),
        ["mir_validation_complex_aggregate_type_is_not_complex"]
    );

    let wrong_arity = construct_program(
        &types,
        complex_ty,
        vec![],
        MirAggregateKind::Complex,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(float_const(1.0))]),
    );
    assert_eq!(
        issues(&wrong_arity, &types),
        ["mir_validation_complex_aggregate_construction_expects_exactly_2_items_re_im"]
    );

    let spread_and_mismatch = construct_program(
        &types,
        complex_ty,
        vec![],
        MirAggregateKind::Complex,
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Spread(place(99)),
            MirAggregateItem::Operand(bool_const(true)),
        ]),
    );
    assert_eq!(
        issues(&spread_and_mismatch, &types),
        [
            "mir_validation_complex_aggregate_construction_does_not_admit_spreads",
            "mir_validation_complex_aggregate_component_type_mismatch",
        ]
    );
}

#[test]
fn tuple_aggregate_checks_type_and_validates_excess_items_on_arity_mismatch() {
    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let num_ty = MirType::semantic(num);
    let tuple_ty = MirType::semantic(types.tuple(vec![num]));

    let non_tuple = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Tuple,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
    );
    assert_eq!(
        issues(&non_tuple, &types),
        ["mir_validation_tuple_aggregate_type_is_not_tuple"]
    );

    let excess_invalid = construct_program(
        &types,
        tuple_ty,
        vec![],
        MirAggregateKind::Tuple,
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(int_const(1)),
            MirAggregateItem::Operand(place(99)),
        ]),
    );
    let found = issues(&excess_invalid, &types);
    assert!(
        found.contains(
            &"mir_validation_tuple_aggregate_element_count_2_does_not_match_tuple_arity_1"
                .to_owned()
        ),
        "got {found:?}"
    );
    assert!(
        found.contains(&"mir_validation_local_99_does_not_exist".to_owned()),
        "got {found:?}"
    );
}

#[test]
fn interval_aggregate_rejects_non_interval_bad_arity_and_spread_bound() {
    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let num_ty = MirType::semantic(num);
    let interval_ty = MirType::semantic(types.intervallum(num));

    let wrong_type = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Interval { inclusive: false },
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(int_const(0)),
            MirAggregateItem::Operand(int_const(5)),
        ]),
    );
    assert_eq!(
        issues(&wrong_type, &types),
        ["mir_validation_interval_aggregate_type_is_not_intervallum"]
    );

    let bad_arity_and_spread = construct_program(
        &types,
        interval_ty,
        vec![],
        MirAggregateKind::Interval { inclusive: true },
        MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(place(99))]),
    );
    assert_eq!(
        issues(&bad_arity_and_spread, &types),
        [
            "mir_validation_interval_aggregate_requires_two_bounds_and_an_optional_step",
            "mir_validation_interval_aggregate_bound_cannot_spread",
        ]
    );
}

#[test]
fn vector_aggregate_validates_type_width_fitting_constants_and_spreads() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let width = types.intern_index(IndexExpr::Literal(2));
    let sym_width = types.intern_index(IndexExpr::Param(Symbol(1)));
    let vec_ty = MirType::semantic(types.vector_with_width(u8_ty, width));
    let sym_vec_ty = MirType::semantic(types.vector_with_width(u8_ty, sym_width));
    let num_ty = MirType::semantic(types.primitive(Primitive::Int));

    let valid = construct_program(
        &types,
        vec_ty,
        vec![],
        MirAggregateKind::Vector,
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(int_const(0)),
            MirAggregateItem::Operand(int_const(255)),
        ]),
    );
    assert!(issues(&valid, &types).is_empty());

    let non_vector = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Vector,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(place(99))]),
    );
    let found = issues(&non_vector, &types);
    assert!(
        found.contains(&"mir_validation_vector_aggregate_type_is_not_vector".to_owned()),
        "got {found:?}"
    );
    assert!(
        found.contains(&"mir_validation_local_99_does_not_exist".to_owned()),
        "got {found:?}"
    );
    assert!(
        found.contains(&"mir_validation_vector_aggregate_spread_is_unsupported".to_owned()),
        "got {found:?}"
    );

    let non_literal_width = construct_program(
        &types,
        sym_vec_ty,
        vec![],
        MirAggregateKind::Vector,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(bool_const(true))]),
    );
    assert_eq!(
        issues(&non_literal_width, &types),
        [
            "mir_validation_vector_aggregate_width_is_not_a_literal",
            "mir_validation_vector_aggregate_element_type_mismatch",
        ]
    );

    let count_mismatch = construct_program(
        &types,
        vec_ty,
        vec![],
        MirAggregateKind::Vector,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
    );
    assert_eq!(
        issues(&count_mismatch, &types),
        ["mir_validation_vector_aggregate_element_count_does_not_match_width"]
    );
}

#[test]
fn matrix_aggregate_validates_type_shape_fitting_constants_and_spreads() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let two = types.intern_index(IndexExpr::Literal(2));
    let sym = types.intern_index(IndexExpr::Param(Symbol(1)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let sym_shape = types.intern_index(IndexExpr::Tuple(vec![sym, two]));
    let mat_ty = MirType::semantic(types.matrix_with_shape(u8_ty, shape));
    let sym_mat_ty = MirType::semantic(types.matrix_with_shape(u8_ty, sym_shape));
    let num_ty = MirType::semantic(types.primitive(Primitive::Int));

    let valid = construct_program(
        &types,
        mat_ty,
        vec![],
        MirAggregateKind::Matrix,
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(int_const(1)),
            MirAggregateItem::Operand(int_const(2)),
            MirAggregateItem::Operand(int_const(3)),
            MirAggregateItem::Operand(int_const(4)),
        ]),
    );
    assert!(issues(&valid, &types).is_empty());

    let non_matrix = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Matrix,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(place(99))]),
    );
    let found = issues(&non_matrix, &types);
    assert!(
        found.contains(&"mir_validation_matrix_aggregate_type_is_not_matrix".to_owned()),
        "got {found:?}"
    );
    assert!(
        found.contains(&"mir_validation_local_99_does_not_exist".to_owned()),
        "got {found:?}"
    );
    assert!(
        found.contains(&"mir_validation_matrix_aggregate_spread_is_unsupported".to_owned()),
        "got {found:?}"
    );

    let non_literal_shape = construct_program(
        &types,
        sym_mat_ty,
        vec![],
        MirAggregateKind::Matrix,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(bool_const(false))]),
    );
    assert_eq!(
        issues(&non_literal_shape, &types),
        [
            "mir_validation_matrix_aggregate_shape_is_not_literal",
            "mir_validation_matrix_aggregate_element_type_mismatch",
        ]
    );

    let count_mismatch = construct_program(
        &types,
        mat_ty,
        vec![],
        MirAggregateKind::Matrix,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
    );
    assert_eq!(
        issues(&count_mismatch, &types),
        ["mir_validation_matrix_aggregate_element_count_does_not_match_shape"]
    );
}

#[test]
fn ordered_collection_aggregates_distinguish_dynamic_value_arrays_from_sets() {
    let mut types = TypeTable::new();
    let valor_ty = MirType::semantic(types.primitive(Primitive::Value));
    let num = types.primitive(Primitive::Int);
    let queue_ty = MirType::semantic(types.queue(num));
    let set_ty = MirType::semantic(types.set(num));

    let valor_array = construct_program(
        &types,
        valor_ty,
        vec![],
        MirAggregateKind::Array,
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(int_const(1)),
            MirAggregateItem::Operand(bool_const(true)),
        ]),
    );
    assert!(issues(&valor_array, &types).is_empty());

    let valor_array_bad_operand = construct_program(
        &types,
        valor_ty,
        vec![],
        MirAggregateKind::Array,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(place(99))]),
    );
    assert_eq!(
        issues(&valor_array_bad_operand, &types),
        ["mir_validation_local_99_does_not_exist"]
    );

    let valor_set = construct_program(
        &types,
        valor_ty,
        vec![],
        MirAggregateKind::Set,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
    );
    assert_eq!(
        issues(&valor_set, &types),
        ["mir_validation_ordered_collection_aggregate_type_is_not_array_queue_stack_or_set"]
    );

    let queue_ok = construct_program(
        &types,
        queue_ty,
        vec![],
        MirAggregateKind::Array,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(7))]),
    );
    assert!(issues(&queue_ok, &types).is_empty());

    let set_mismatch = construct_program(
        &types,
        set_ty,
        vec![],
        MirAggregateKind::Set,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(bool_const(true))]),
    );
    assert_eq!(
        issues(&set_mismatch, &types),
        ["mir_validation_aggregate_element_type_mismatch"]
    );
}

#[test]
fn map_aggregate_validates_map_ledger_dynamic_and_key_value_types() {
    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let map_ty = MirType::semantic(types.map(num, bool_ty));
    let ledger_ty = MirType::semantic(types.ledger(num, bool_ty));
    let json_ty = MirType::semantic(types.primitive(Primitive::Json));
    let num_ty = MirType::semantic(num);

    for good_ty in [map_ty, ledger_ty, json_ty] {
        let valid = construct_program(
            &types,
            good_ty,
            vec![],
            MirAggregateKind::Map,
            MirAggregateFields::Keyed(vec![MirKeyValueOperand {
                key: int_const(1),
                value: bool_const(true),
            }]),
        );
        assert!(issues(&valid, &types).is_empty());
    }

    let mismatches = construct_program(
        &types,
        map_ty,
        vec![],
        MirAggregateKind::Map,
        MirAggregateFields::Keyed(vec![MirKeyValueOperand {
            key: bool_const(true),
            value: int_const(1),
        }]),
    );
    assert_eq!(
        issues(&mismatches, &types),
        [
            "mir_validation_map_aggregate_key_type_mismatch",
            "mir_validation_map_aggregate_value_type_mismatch",
        ]
    );

    let non_map = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Map,
        MirAggregateFields::Keyed(vec![MirKeyValueOperand {
            key: place(99),
            value: int_const(1),
        }]),
    );
    assert_eq!(
        issues(&non_map, &types),
        [
            "mir_validation_map_aggregate_type_is_not_map",
            "mir_validation_local_99_does_not_exist",
        ]
    );
}

#[test]
fn record_aggregate_validates_type_and_field_completeness() {
    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let rec_ty = MirType::semantic(types.record([(Symbol(1), num), (Symbol(2), bool_ty)]));
    let num_ty = MirType::semantic(num);

    let valid = construct_program(
        &types,
        rec_ty,
        vec![],
        MirAggregateKind::Record,
        MirAggregateFields::Named(vec![named(1, int_const(10)), named(2, bool_const(false))]),
    );
    assert!(issues(&valid, &types).is_empty());

    let non_record = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Record,
        MirAggregateFields::Named(vec![]),
    );
    assert_eq!(
        issues(&non_record, &types),
        ["mir_validation_record_aggregate_type_is_not_record"]
    );

    let broken = construct_program(
        &types,
        rec_ty,
        vec![],
        MirAggregateKind::Record,
        MirAggregateFields::Named(vec![
            named(1, bool_const(true)),
            named(1, int_const(2)),
            named(9, int_const(3)),
        ]),
    );
    assert_eq!(
        issues(&broken, &types),
        [
            "mir_validation_record_aggregate_field_type_mismatch",
            "mir_validation_record_aggregate_field_is_duplicated",
            "mir_validation_record_aggregate_references_unknown_field",
            "mir_validation_record_aggregate_is_missing_required_field",
        ]
    );
}

#[test]
fn closure_environment_aggregate_validates_metadata_and_captures() {
    let types = TypeTable::new();
    let num_ty = MirType::semantic(types.primitive(Primitive::Int));
    let env_id = MirClosureEnvironmentId(7);

    let missing_meta = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::ClosureEnvironment(env_id),
        MirAggregateFields::Named(vec![]),
    );
    assert_eq!(
        issues(&missing_meta, &types),
        ["mir_validation_closure_environment_aggregate_is_missing_metadata"]
    );

    let mut context = MirValidationContext::new(&types);
    context.closure_environments.insert(
        env_id,
        MirClosureEnvironment {
            id: env_id,
            function: MirFunctionId(0),
            value_ty: num_ty,
            environment_local: MirLocalId(0),
            captures: vec![
                MirClosureCapture {
                    source: DefId(1),
                    name: Symbol(1),
                    ty: num_ty,
                    source_place: MirPlace::local(MirLocalId(0)),
                    mode: MirCaptureMode::Value,
                },
                MirClosureCapture {
                    source: DefId(2),
                    name: Symbol(2),
                    ty: num_ty,
                    source_place: MirPlace::local(MirLocalId(0)),
                    mode: MirCaptureMode::Value,
                },
            ],
        },
    );

    let valid = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::ClosureEnvironment(env_id),
        MirAggregateFields::Named(vec![named(1, int_const(1)), named(2, int_const(2))]),
    );
    assert!(issues_with_context(&valid, &context).is_empty());

    let broken = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::ClosureEnvironment(env_id),
        MirAggregateFields::Named(vec![
            named(1, bool_const(true)),
            named(1, int_const(2)),
            named(9, int_const(3)),
        ]),
    );
    assert_eq!(
        issues_with_context(&broken, &context),
        [
            "mir_validation_closure_environment_capture_type_mismatch",
            "mir_validation_closure_environment_field_is_duplicated",
            "mir_validation_closure_environment_references_unknown_capture",
            "mir_validation_closure_environment_references_unknown_capture",
            "mir_validation_closure_environment_is_missing_required_capture",
        ]
    );
}

#[test]
fn struct_aggregate_validates_nominal_identity_optional_fields_and_applied_generics() {
    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let num_ty = MirType::semantic(num);
    let bool_mty = MirType::semantic(bool_ty);
    let struct_def = DefId(10);
    let other_def = DefId(11);
    let struct_ty_id = types.intern(Type::Struct(struct_def));
    let other_struct_ty_id = types.intern(Type::Struct(other_def));
    let struct_ty = MirType::semantic(struct_ty_id);
    let other_struct_ty = MirType::semantic(other_struct_ty_id);
    let applied_ty = MirType::semantic(
        types.intern(Type::Applied(struct_ty_id, vec![AppliedArg::Type(bool_ty)])),
    );
    let wrong_applied_ty = MirType::semantic(types.intern(Type::Applied(
        other_struct_ty_id,
        vec![AppliedArg::Type(bool_ty)],
    )));
    let type_param_ty = MirType::semantic(types.intern(Type::Param(Symbol(99))));

    let mut context = MirValidationContext::new(&types);
    context.struct_fields.insert(
        struct_def,
        FxHashMap::from_iter([(Symbol(1), num_ty), (Symbol(2), num_ty)]),
    );
    context
        .optional_struct_fields
        .insert(struct_def, FxHashSet::from_iter([Symbol(2)]));

    let omitted_optional = construct_program(
        &types,
        struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![named(1, int_const(5))]),
    );
    assert!(issues_with_context(&omitted_optional, &context).is_empty());

    let nil_optional = construct_program(
        &types,
        struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![
            named(1, int_const(5)),
            named(2, MirOperand::Constant(MirConstant::Nil)),
        ]),
    );
    assert!(issues_with_context(&nil_optional, &context).is_empty());

    let wrong_def_id = construct_program(
        &types,
        other_struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![named(1, int_const(5))]),
    );
    assert_eq!(
        issues_with_context(&wrong_def_id, &context),
        ["mir_validation_struct_aggregate_defid_does_not_match_aggregate_type"]
    );

    let wrong_applied = construct_program(
        &types,
        wrong_applied_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![named(1, int_const(5))]),
    );
    assert_eq!(
        issues_with_context(&wrong_applied, &context),
        [
            "mir_validation_struct_aggregate_type_is_not_struct",
            "mir_validation_applied_struct_field_projection_is_missing_field_metadata",
        ]
    );

    let missing_required = construct_program(
        &types,
        struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![
            named(2, int_const(1)),
            named(2, int_const(2)),
            named(9, int_const(3)),
        ]),
    );
    assert_eq!(
        issues_with_context(&missing_required, &context),
        [
            "mir_validation_named_aggregate_field_is_duplicated",
            "mir_validation_named_aggregate_references_unknown_field",
            "mir_validation_named_aggregate_is_missing_required_field",
        ]
    );

    let empty_ctx = MirValidationContext::new(&types);
    let missing_metadata = construct_program(
        &types,
        struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![named(1, place(99)), named(1, int_const(2))]),
    );
    assert_eq!(
        issues_with_context(&missing_metadata, &empty_ctx),
        [
            "mir_validation_local_99_does_not_exist",
            "mir_validation_named_aggregate_field_is_duplicated",
            "mir_validation_named_aggregate_is_missing_field_metadata",
        ]
    );

    let mut generic_ctx = MirValidationContext::new(&types);
    generic_ctx
        .struct_type_params
        .insert(struct_def, vec![Symbol(99)]);
    generic_ctx.struct_fields.insert(
        struct_def,
        FxHashMap::from_iter([(Symbol(1), type_param_ty)]),
    );
    let applied_valid = construct_program(
        &types,
        applied_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![named(1, bool_const(true))]),
    );
    assert!(issues_with_context(&applied_valid, &generic_ctx).is_empty());

    let applied_mismatch = construct_program(
        &types,
        applied_ty,
        vec![local(1, bool_mty)],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![named(1, int_const(4))]),
    );
    assert_eq!(
        issues_with_context(&applied_mismatch, &generic_ctx),
        ["mir_validation_named_aggregate_field_type_mismatch"]
    );
}

#[test]
fn named_aggregate_missing_field_error_names_owner_fields_and_falls_back() {
    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let num_ty = MirType::semantic(num);
    let struct_def = DefId(10);
    let variant_def = DefId(30);
    let enum_def = DefId(20);
    let struct_ty = MirType::semantic(types.intern(Type::Struct(struct_def)));
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));
    let literal_span = Span::new(14, 38);

    let mut interner = radix_lexer::Interner::new();
    let name = interner.intern("name");
    let dtype = interner.intern("dtype");
    let shape = interner.intern("shape");
    let value = interner.intern("value");

    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    context
        .display_names
        .insert(struct_def, "PlanSpec".to_owned());
    context
        .display_names
        .insert(variant_def, "Carrier.Primum".to_owned());
    context.struct_fields.insert(
        struct_def,
        FxHashMap::from_iter([(name, num_ty), (dtype, num_ty), (shape, num_ty)]),
    );
    context
        .struct_field_order
        .insert(struct_def, vec![name, dtype, shape]);
    context.variant_parents.insert(variant_def, enum_def);
    context
        .variant_fields
        .insert(variant_def, FxHashMap::from_iter([(value, num_ty)]));
    context.variant_field_order.insert(variant_def, vec![value]);

    // Single missing field names the struct and field, preserving issue and span.
    let mut one_missing = construct_program(
        &types,
        struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![
            named(name.0, int_const(1)),
            named(shape.0, int_const(2)),
        ]),
    );
    one_missing.functions[0].blocks[0].statements[0].span = literal_span;
    let errors = validate_program(&one_missing, &context).unwrap_err();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].issue, NAMED_AGGREGATE_MISSING_REQUIRED_FIELD);
    assert_eq!(
        errors[0].message,
        "struct `PlanSpec` is missing required field `dtype`"
    );
    assert_eq!(errors[0].span, literal_span);

    // Multiple missing fields produce one diagnostic ordered by declaration order.
    let many_missing = construct_program(
        &types,
        struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![]),
    );
    let errors = validate_program(&many_missing, &context).unwrap_err();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].issue, NAMED_AGGREGATE_MISSING_REQUIRED_FIELD);
    assert_eq!(
        errors[0].message,
        "struct `PlanSpec` is missing required fields: `name`, `dtype`, `shape`"
    );

    // Variant missing field names the variant display name and field.
    let variant_missing = construct_program(
        &types,
        enum_ty,
        vec![],
        MirAggregateKind::EnumVariant(variant_def),
        MirAggregateFields::Named(vec![]),
    );
    let errors = validate_program(&variant_missing, &context).unwrap_err();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].issue, NAMED_AGGREGATE_MISSING_REQUIRED_FIELD);
    assert_eq!(
        errors[0].message,
        "variant `Carrier.Primum` is missing required field `value`"
    );

    // Absent display_names and absent interner fall back cleanly to numeric IDs.
    let mut fallback_ctx = MirValidationContext::new(&types);
    fallback_ctx
        .struct_fields
        .insert(struct_def, FxHashMap::from_iter([(Symbol(7), num_ty)]));
    let fallback_missing = construct_program(
        &types,
        struct_ty,
        vec![],
        MirAggregateKind::Struct(struct_def),
        MirAggregateFields::Named(vec![]),
    );
    let errors = validate_program(&fallback_missing, &fallback_ctx).unwrap_err();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].issue, NAMED_AGGREGATE_MISSING_REQUIRED_FIELD);
    assert_eq!(
        errors[0].message,
        "struct def#10 is missing required field field#7"
    );
}

#[test]
fn enum_variant_aggregates_validate_parentage_generics_and_missing_metadata() {
    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let num_ty = MirType::semantic(num);
    let enum_def = DefId(20);
    let other_enum_def = DefId(21);
    let variant_def = DefId(30);
    let enum_ty_id = types.intern(Type::Enum(enum_def));
    let enum_ty = MirType::semantic(enum_ty_id);
    let applied_enum_ty =
        MirType::semantic(types.intern(Type::Applied(enum_ty_id, vec![AppliedArg::Type(bool_ty)])));
    let type_param_ty = MirType::semantic(types.intern(Type::Param(Symbol(88))));

    let mut context = MirValidationContext::new(&types);
    context.variant_parents.insert(variant_def, enum_def);
    context.enum_type_params.insert(enum_def, vec![Symbol(88)]);
    context.variant_fields.insert(
        variant_def,
        FxHashMap::from_iter([(Symbol(1), type_param_ty)]),
    );
    context
        .variant_field_order
        .insert(variant_def, vec![Symbol(1)]);

    let named_applied_ok = construct_program(
        &types,
        applied_enum_ty,
        vec![],
        MirAggregateKind::EnumVariant(variant_def),
        MirAggregateFields::Named(vec![named(1, bool_const(true))]),
    );
    assert!(issues_with_context(&named_applied_ok, &context).is_empty());

    let ordered_applied_mismatch = construct_program(
        &types,
        applied_enum_ty,
        vec![],
        MirAggregateKind::EnumVariant(variant_def),
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
    );
    assert_eq!(
        issues_with_context(&ordered_applied_mismatch, &context),
        ["mir_validation_enum_variant_aggregate_element_type_mismatch"]
    );

    let non_enum = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::EnumVariant(variant_def),
        MirAggregateFields::Named(vec![named(1, bool_const(true))]),
    );
    let found = issues_with_context(&non_enum, &context);
    assert!(
        found.contains(&"mir_validation_enum_variant_aggregate_type_is_not_enum".to_owned()),
        "got {found:?}"
    );

    let mut wrong_parent_ctx = context.clone();
    wrong_parent_ctx
        .variant_parents
        .insert(variant_def, other_enum_def);
    let wrong_parent = construct_program(
        &types,
        enum_ty,
        vec![],
        MirAggregateKind::EnumVariant(variant_def),
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
    );
    let found = issues_with_context(&wrong_parent, &wrong_parent_ctx);
    assert!(
        found.contains(&"mir_validation_enum_variant_does_not_belong_to_enum_type".to_owned()),
        "got {found:?}"
    );

    let mut no_fields_ctx = MirValidationContext::new(&types);
    no_fields_ctx.variant_parents.insert(variant_def, enum_def);
    let ordered_without_metadata = construct_program(
        &types,
        enum_ty,
        vec![],
        MirAggregateKind::EnumVariant(variant_def),
        MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(place(99)),
            MirAggregateItem::Spread(int_const(1)),
        ]),
    );
    assert_eq!(
        issues_with_context(&ordered_without_metadata, &no_fields_ctx),
        [
            "mir_validation_local_99_does_not_exist",
            "mir_validation_enum_variant_aggregate_spread_is_unsupported",
        ]
    );

    let mut bad_order_ctx = MirValidationContext::new(&types);
    bad_order_ctx.variant_parents.insert(variant_def, enum_def);
    bad_order_ctx
        .variant_fields
        .insert(variant_def, FxHashMap::from_iter([(Symbol(1), num_ty)]));
    bad_order_ctx
        .variant_field_order
        .insert(variant_def, vec![Symbol(2)]);
    let bad_order = construct_program(
        &types,
        enum_ty,
        vec![],
        MirAggregateKind::EnumVariant(variant_def),
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(1))]),
    );
    assert_eq!(
        issues_with_context(&bad_order, &bad_order_ctx),
        ["mir_validation_enum_variant_aggregate_payload_metadata_is_missing_a_declared_field"]
    );
}

#[test]
fn shared_cell_and_payload_shape_mismatches_are_validated() {
    let mut types = TypeTable::new();
    let u8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U8));
    let num = types.primitive(Primitive::Int);
    let num_ty = MirType::semantic(num);

    let valid = construct_program(
        &types,
        u8_ty,
        vec![],
        MirAggregateKind::SharedCell,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(int_const(42))]),
    );
    assert!(issues(&valid, &types).is_empty());

    let bad_arity = construct_program(
        &types,
        u8_ty,
        vec![],
        MirAggregateKind::SharedCell,
        MirAggregateFields::Ordered(vec![]),
    );
    assert_eq!(
        issues(&bad_arity, &types),
        ["mir_validation_shared_cell_aggregate_requires_exactly_one_operand"]
    );

    let bad_type = construct_program(
        &types,
        u8_ty,
        vec![],
        MirAggregateKind::SharedCell,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(bool_const(true))]),
    );
    assert_eq!(
        issues(&bad_type, &types),
        ["mir_validation_shared_cell_content_type_mismatch"]
    );

    let shape_mismatch = construct_program(
        &types,
        num_ty,
        vec![],
        MirAggregateKind::Map,
        MirAggregateFields::Ordered(vec![]),
    );
    assert_eq!(
        issues(&shape_mismatch, &types),
        ["mir_validation_aggregate_payload_shape_does_not_match_aggregate_kind"]
    );
}

#[test]
fn enum_variant_payload_instantiation_requires_recorded_type_params() {
    // The applied-enum payload substitution keys on `enum_type_params`: without
    // the entry, validation keeps the raw `Param` field type and reports the
    // aggregate field mismatch; with it, the payload instantiates to the
    // argument type. This is the context fact a package link must preserve for
    // an imported generic union.
    let mut types = TypeTable::new();
    let bool_ty = types.primitive(Primitive::Bool);
    let enum_def = DefId(40);
    let variant_def = DefId(41);
    let enum_ty_id = types.intern(Type::Enum(enum_def));
    let applied_enum_ty =
        MirType::semantic(types.intern(Type::Applied(enum_ty_id, vec![AppliedArg::Type(bool_ty)])));
    let type_param_ty = MirType::semantic(types.intern(Type::Param(Symbol(88))));

    let build = || {
        construct_program(
            &types,
            applied_enum_ty,
            vec![],
            MirAggregateKind::EnumVariant(variant_def),
            MirAggregateFields::Named(vec![named(1, bool_const(true))]),
        )
    };

    let mut bare = MirValidationContext::new(&types);
    bare.variant_parents.insert(variant_def, enum_def);
    bare.variant_fields.insert(
        variant_def,
        FxHashMap::from_iter([(Symbol(1), type_param_ty)]),
    );
    bare.variant_field_order
        .insert(variant_def, vec![Symbol(1)]);
    assert_eq!(
        issues_with_context(&build(), &bare),
        ["mir_validation_named_aggregate_field_type_mismatch"]
    );

    bare.enum_type_params.insert(enum_def, vec![Symbol(88)]);
    assert!(issues_with_context(&build(), &bare).is_empty());
}

#[test]
fn aliased_point_construct_and_projection_peel_aliases_cycle_safely() {
    use crate::{MirPlaceBase, MirProjection, MirValue, MirValueId, MirValueKind};
    use radix_types::{
        SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateExpr,
        SpaceRef, TypeId,
    };

    let mut types = TypeTable::new();
    let sym_x = Symbol(1);
    let sym_y = Symbol(2);
    let sym_z = Symbol(3);
    let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let i64_ty = MirType::semantic(i64_id);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let space_def = DefId(9200);
    let domain_x = SpaceAxisDomain::IntRange {
        start: SpaceAxisValue::Int(0),
        end: SpaceAxisValue::Int(100),
        inclusive: true,
        step: 1,
    };
    let domain_y = SpaceAxisDomain::IntRange {
        start: SpaceAxisValue::Int(0),
        end: SpaceAxisValue::Int(100),
        inclusive: true,
        step: 1,
    };
    let extent_x = types.intern_index(IndexExpr::Literal(101));
    let extent_y = types.intern_index(IndexExpr::Literal(101));
    types.register_space_domain(
        space_def,
        SpaceDomainSpec {
            space_def_id: space_def,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: DefId(9201),
                    origin: None,
                    name: sym_x,
                    order: 0,
                    ty: i64_id,
                    domain: domain_x,
                    extent: extent_x,
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: DefId(9202),
                    origin: None,
                    name: sym_y,
                    order: 1,
                    ty: i64_id,
                    domain: domain_y,
                    extent: extent_y,
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        },
    );

    let point_ty = types.point(SpaceRef::Named(space_def));
    let inner_alias = types.intern(Type::Alias(DefId(9203), point_ty));
    let outer_alias = MirType::semantic(types.intern(Type::Alias(DefId(9204), inner_alias)));
    let non_point_alias = MirType::semantic(types.intern(Type::Alias(DefId(9205), i64_id)));

    let cycle_a_id = TypeId(types.type_count() as u32);
    let cycle_b_id = TypeId(cycle_a_id.0 + 1);
    let inserted_a = types.intern(Type::Alias(DefId(9206), cycle_b_id));
    let inserted_b = types.intern(Type::Alias(DefId(9207), cycle_a_id));
    assert_eq!(inserted_a, cycle_a_id);
    assert_eq!(inserted_b, cycle_b_id);
    let cycle_a = MirType::semantic(cycle_a_id);

    let project_program = |point_local_ty: MirType, field: Symbol| MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, point_local_ty), local(1, i64_ty), local(2, i64_ty)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Point,
                                ty: point_local_ty,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(place(1)),
                                    MirAggregateItem::Operand(place(2)),
                                ]),
                            },
                        },
                        span: Span::default(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![MirProjection::Field(field)],
                                })),
                                ty: i64_ty,
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };

    assert!(issues(&project_program(outer_alias, sym_x), &types).is_empty());
    assert!(issues(&project_program(outer_alias, sym_y), &types).is_empty());
    assert_eq!(
        issues(&project_program(outer_alias, sym_z), &types),
        ["mir_validation_point_field_projection_references_unknown_axis"]
    );

    // Call `validate_aggregate` and `project_field` directly for cyclic aliases:
    // `stmt`'s `require_assignable` destination check goes through
    // `TypeTable::peel_access_marker`, which does not guard alias cycles.
    let cyclic_program = project_program(cycle_a, sym_x);
    let cyclic_ctx = MirValidationContext::new(&types);
    let functions_by_id = FxHashMap::from_iter([(MirFunctionId(0), &cyclic_program.functions[0])]);
    let scope = FunctionScope {
        function: &cyclic_program.functions[0],
        functions_by_id: &functions_by_id,
        locals: FxHashMap::from_iter([
            (MirLocalId(0), cycle_a),
            (MirLocalId(1), i64_ty),
            (MirLocalId(2), i64_ty),
        ]),
        temps: FxHashMap::default(),
        blocks: FxHashSet::from_iter([MirBlockId(0)]),
        values: FxHashMap::default(),
    };
    let mut validator = Validator {
        program: &cyclic_program,
        context: &cyclic_ctx,
        errors: Vec::new(),
        existing_type_index: std::cell::OnceCell::new(),
    };
    assert_eq!(validator.peel_aliases(cycle_a_id), None);
    validator.validate_aggregate(
        &scope,
        &MirAggregate {
            kind: MirAggregateKind::Point,
            ty: cycle_a,
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(place(1)),
                MirAggregateItem::Operand(place(2)),
            ]),
        },
        Span::default(),
    );
    assert_eq!(
        validator.project_field(cycle_a, sym_x, Span::default()),
        None
    );
    let cyclic_found: Vec<String> = validator.errors.into_iter().map(|e| e.issue).collect();
    assert!(
        cyclic_found.contains(
            &"mir_validation_point_aggregate_type_contains_a_cyclic_type_alias".to_owned()
        ),
        "got {cyclic_found:?}"
    );
    assert!(
        cyclic_found.contains(
            &"mir_validation_field_projection_base_contains_a_cyclic_type_alias".to_owned()
        ),
        "got {cyclic_found:?}"
    );

    let non_point_found = issues(&project_program(non_point_alias, sym_x), &types);
    assert!(
        non_point_found.contains(&"mir_validation_point_aggregate_type_is_not_point".to_owned()),
        "got {non_point_found:?}"
    );
    assert!(
        non_point_found
            .contains(&"mir_validation_field_projection_base_is_not_a_struct_or_record".to_owned()),
        "got {non_point_found:?}"
    );
}

fn place(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn int_const(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

fn float_const(value: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(value))
}

fn bool_const(value: bool) -> MirOperand {
    MirOperand::Constant(MirConstant::Bool(value))
}

fn named(symbol: u32, value: MirOperand) -> MirNamedOperand {
    MirNamedOperand {
        name: Symbol(symbol),
        value,
    }
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        ty,
        name: None,
        mutable: true,
        span: Span::default(),
    }
}

fn construct_program(
    types: &TypeTable,
    aggregate_ty: MirType,
    extra_locals: Vec<MirLocal>,
    kind: MirAggregateKind,
    fields: MirAggregateFields,
) -> MirProgram {
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut locals = vec![local(0, aggregate_ty)];
    locals.extend(extra_locals);
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind,
                            ty: aggregate_ty,
                            fields,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn issues(program: &MirProgram, types: &TypeTable) -> Vec<String> {
    let context = MirValidationContext::new(types);
    issues_with_context(program, &context)
}

fn issues_with_context(program: &MirProgram, context: &MirValidationContext<'_>) -> Vec<String> {
    validate_program(program, context)
        .err()
        .unwrap_or_default()
        .into_iter()
        .map(|error| error.issue)
        .collect()
}
