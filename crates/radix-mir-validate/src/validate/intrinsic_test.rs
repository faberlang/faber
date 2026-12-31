use super::*;
use crate::{
    MirAtomicOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{Primitive, Type, TypeTable};

#[test]
fn declared_filum_reduction_accepts_exact_integer_scalar_results() {
    let mut types = TypeTable::new();
    let i8_type = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let axis = types.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis]));
    let tensor_type = MirType::semantic(types.tensor_with_shape(i8_type, shape));
    let i8_mir_type = MirType::semantic(i8_type);
    let op = crate::MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op: crate::MirReduceOp::Sum,
        form: crate::MirFilumForm::Declared,
        filum_binder: None,
        term_binder: MirLocalId(2),
        term_binder_name: None,
        coordinates: Vec::new(),
        lane_width: 32,
        term_body: Vec::new(),
        term_captures: None,
        term_result: MirLocalId(2),
        term_ty: i8_mir_type,
        group: None,
    };
    let mir = program(
        &types,
        vec![
            local(0, tensor_type),
            local(1, i8_mir_type),
            local(2, i8_mir_type),
        ],
        vec![runtime(
            MirIntrinsic::ThreadReduce(op),
            vec![place(0)],
            i8_mir_type,
            Some(1),
        )],
    );

    assert!(
        issues(&mir, &types).is_empty(),
        "the declared host sum retains its exact integer result type"
    );
}

#[test]
fn grid_arg_reduction_admits_its_rank_matched_coordinate_tuple() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let none = types.primitive(Primitive::None);
    let tuple = types.intern(Type::Tuple(vec![i32_id, i32_id]));
    let optional = types.intern(Type::Union(vec![tuple, none]));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent, extent]));
    let tensor = MirType::semantic(types.tensor_with_shape(f32_id, shape));
    let mir = grid_arg_program(
        &types,
        tensor,
        MirType::semantic(i32_id),
        MirType::semantic(tuple),
        MirType::semantic(optional),
    );

    assert!(
        issues(&mir, &types).is_empty(),
        "a rank-two arg extremum's optional coordinate tuple is its result"
    );
}

#[test]
fn grid_arg_reduction_refuses_coordinate_tuples_by_name() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let none = types.primitive(Primitive::None);
    let binary = types.intern(Type::Tuple(vec![i32_id, i32_id]));
    let optional_binary = types.intern(Type::Union(vec![binary, none]));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent, extent]));
    let tensor = MirType::semantic(types.tensor_with_shape(f32_id, shape));
    let element = MirType::semantic(i32_id);

    let wrong = types.intern(Type::Tuple(vec![i32_id, i32_id, i32_id]));
    let wrong_optional = types.intern(Type::Union(vec![wrong, none]));
    let wrong_arity = grid_arg_program(
        &types,
        tensor,
        element,
        MirType::semantic(wrong),
        MirType::semantic(wrong_optional),
    );
    assert_eq!(
        issues(&wrong_arity, &types),
        ["mir_validation_arg_reduction_coordinate_tuple_arity_differs_from_its_source_rank"]
    );

    let mixed = types.intern(Type::Tuple(vec![i32_id, f32_id]));
    let mixed_optional = types.intern(Type::Union(vec![mixed, none]));
    let mixed_elements = grid_arg_program(
        &types,
        tensor,
        element,
        MirType::semantic(mixed),
        MirType::semantic(mixed_optional),
    );
    assert_eq!(
        issues(&mixed_elements, &types),
        ["mir_validation_arg_reduction_coordinate_tuple_must_repeat_one_sized_integer_type"]
    );

    let plain = grid_arg_program(
        &types,
        tensor,
        element,
        MirType::semantic(binary),
        MirType::semantic(binary),
    );
    assert_eq!(
        issues(&plain, &types),
        ["mir_validation_an_arg_reduction_coordinate_tuple_result_must_be_optional"]
    );

    let aliased = types.intern(Type::Alias(DefId(7), optional_binary));
    let admitted = grid_arg_program(
        &types,
        tensor,
        element,
        MirType::semantic(binary),
        MirType::semantic(aliased),
    );
    assert!(
        issues(&admitted, &types).is_empty(),
        "an alias of the optional coordinate tuple keeps the declared optional result"
    );
}

#[test]
fn tensor_fill_row_broadcast_destinationless_row_and_scalar_calls_validate() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let rows = types.intern_index(radix_types::IndexExpr::Literal(2));
    let columns = types.intern_index(radix_types::IndexExpr::Literal(3));
    let receiver_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    let row_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![columns]));
    let receiver = MirType::semantic(types.tensor_with_shape(element, receiver_shape));
    let row = MirType::semantic(types.tensor_with_shape(element, row_shape));
    let scalar = MirType::semantic(element);
    let fill = |value| {
        runtime(
            MirIntrinsic::Collection(crate::MirCollectionOp::TensorFill),
            vec![place(0), place(value)],
            receiver,
            None,
        )
    };
    let mir = program(
        &types,
        vec![local(0, receiver), local(1, row), local(2, scalar)],
        vec![fill(1), fill(2)],
    );

    assert!(
        issues(&mir, &types).is_empty(),
        "destination-less row and scalar TensorFill calls retain intrinsic validation"
    );
}

#[test]
fn tensor_fill_row_broadcast_destinationless_malformed_calls_still_reject() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.tensor_with_shape(element, extent));
    let scalar = MirType::semantic(element);
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let mir = program(
        &types,
        vec![local(0, tensor), local(1, scalar), local(2, number)],
        vec![
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorFill),
                vec![place(1), place(0)],
                tensor,
                None,
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorFill),
                vec![place(0), place(1)],
                scalar,
                None,
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorFill),
                vec![place(0), place(1)],
                tensor,
                Some(2),
            ),
        ],
    );

    let issues = issues(&mir, &types);
    assert!(issues.contains(&"mir_validation_tensor_fill_receiver_is_not_tensor".to_owned()));
    assert!(issues.contains(&"mir_validation_tensor_fill_result_is_not_tensor".to_owned()));
    assert!(issues.contains(&"mir_validation_destination_type_mismatch".to_owned()));
    assert!(!issues.contains(&"mir_validation_non_vacuum_result_has_no_destination".to_owned()));
}

#[test]
fn tensor_fill_row_broadcast_destinationless_unrelated_result_still_requires_destination() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.tensor_with_shape(element, extent));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let mir = program(
        &types,
        vec![local(0, tensor)],
        vec![runtime(
            MirIntrinsic::Collection(crate::MirCollectionOp::TensorRank),
            vec![place(0)],
            number,
            None,
        )],
    );

    assert_eq!(
        issues(&mir, &types),
        ["mir_validation_non_vacuum_result_has_no_destination"]
    );
}

/// A rank-two grid arg extremum whose declared return and call payload are supplied separately:
/// grid lowering carries the payload while the function declaration records whether it is optional.
fn grid_arg_program(
    types: &TypeTable,
    source: MirType,
    element: MirType,
    payload: MirType,
    function_return: MirType,
) -> MirProgram {
    let op = crate::MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op: crate::MirReduceOp::ArgMax,
        form: crate::MirFilumForm::Grid,
        filum_binder: None,
        term_binder: MirLocalId(2),
        term_binder_name: None,
        coordinates: vec![
            crate::MirFilumCoordinate {
                local: MirLocalId(3),
                name: None,
            },
            crate::MirFilumCoordinate {
                local: MirLocalId(4),
                name: None,
            },
        ],
        lane_width: 32,
        term_body: Vec::new(),
        term_captures: None,
        term_result: MirLocalId(2),
        term_ty: element,
        group: None,
    };
    let mut mir = program(
        types,
        vec![
            local(0, source),
            local(1, payload),
            local(2, element),
            local(3, element),
            local(4, element),
        ],
        vec![runtime(
            MirIntrinsic::ThreadReduce(op),
            vec![
                place(0),
                MirOperand::Constant(MirConstant::Int(4)),
                MirOperand::Constant(MirConstant::Int(4)),
            ],
            payload,
            Some(1),
        )],
    );
    mir.functions[0].return_ty = function_return;
    mir.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Return(Some(place(1)));
    mir
}

fn place(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

/// A runtime call whose result lands in `destination`; the validator requires a
/// destination for every non-vacuum result.
fn runtime(
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    return_ty: MirType,
    destination: Option<u32>,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: destination.map(|id| MirPlace::local(MirLocalId(id))),
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: Span::default(),
    }
}

fn float(value: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(value))
}

fn atomic(
    op: MirAtomicOp,
    args: Vec<MirOperand>,
    result: MirType,
    destination: Option<u32>,
) -> MirStatement {
    runtime(MirIntrinsic::Atomic(op), args, result, destination)
}

fn collection(op: crate::MirCollectionOp, result: MirType, destination: u32) -> MirStatement {
    runtime(
        MirIntrinsic::Collection(op),
        vec![place(0)],
        result,
        Some(destination),
    )
}

fn program(types: &TypeTable, locals: Vec<MirLocal>, statements: Vec<MirStatement>) -> MirProgram {
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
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
                statements,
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

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        ty,
        name: None,
        mutable: true,
        span: Span::default(),
    }
}

#[test]
fn sermo_operations_reject_a_receiver_with_the_wrong_handle_type() {
    let mut types = TypeTable::new();
    let sermo_def = DefId(10);
    let wrong_def = DefId(11);
    let wrong_receiver = MirType::semantic(types.intern(Type::Struct(wrong_def)));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let mir = program(
        &types,
        vec![local(0, wrong_receiver), local(1, boolean)],
        vec![runtime(
            MirIntrinsic::Channel(crate::MirSermoOp::Close),
            vec![place(0)],
            boolean,
            Some(1),
        )],
    );
    let mut context = MirValidationContext::new(&types);
    context.sermo_def = Some(sermo_def);

    assert_eq!(
        issues_with_context(&mir, &context),
        ["mir_validation_sermo_operation_receiver_type_does_not_match_its_owner"]
    );
}

#[test]
fn sermo_operations_accept_an_alias_of_the_expected_handle_type() {
    let mut types = TypeTable::new();
    let sermo_def = DefId(12);
    let sermo_type = types.intern(Type::Struct(sermo_def));
    let alias_type = MirType::semantic(types.intern(Type::Alias(DefId(13), sermo_type)));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let mir = program(
        &types,
        vec![local(0, alias_type), local(1, boolean)],
        vec![runtime(
            MirIntrinsic::Channel(crate::MirSermoOp::Close),
            vec![place(0)],
            boolean,
            Some(1),
        )],
    );
    let mut context = MirValidationContext::new(&types);
    context.sermo_def = Some(sermo_def);

    assert_eq!(issues_with_context(&mir, &context).len(), 0);
}

#[test]
fn sermo_resource_id_rejects_a_non_textus_kind_operand() {
    let mut types = TypeTable::new();
    let sermo_def = DefId(20);
    let sermo = MirType::semantic(types.intern(Type::Struct(sermo_def)));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let mir = program(
        &types,
        vec![local(0, sermo), local(1, number), local(2, number)],
        vec![runtime(
            MirIntrinsic::Channel(crate::MirSermoOp::ResourceId),
            vec![place(0), place(1)],
            number,
            Some(2),
        )],
    );
    let mut context = MirValidationContext::new(&types);
    context.sermo_def = Some(sermo_def);

    assert_eq!(
        issues_with_context(&mir, &context),
        ["mir_validation_sermo_resource_id_kind_is_not_textus"]
    );
}

#[test]
fn atomic_operations_validate_matching_types_and_reject_mismatches() {
    let mut types = TypeTable::new();
    // An atomic's element is a storage-class 32-bit integer; any other element has
    // no atomic layout.
    let number_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let number = MirType::semantic(number_id);
    let atomic_ty = MirType::semantic(types.atomic(number_id));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let receiver = place(0);
    // Locals 1..=4 receive the non-vacuum results, typed as the calls return them; the
    // i32 locals also serve as the well-typed value operands (an `int` literal is not
    // an i32 operand).
    let locals = vec![
        local(0, atomic_ty),
        local(1, number),
        local(2, number),
        local(3, boolean),
        local(4, text),
    ];
    let statements = vec![
        atomic(MirAtomicOp::Load, vec![receiver.clone()], number, Some(1)),
        atomic(
            MirAtomicOp::Store,
            vec![receiver.clone(), place(1)],
            vacuum,
            None,
        ),
        atomic(
            MirAtomicOp::Exchange,
            vec![receiver.clone(), place(1)],
            number,
            Some(2),
        ),
        atomic(
            MirAtomicOp::CompareExchange,
            vec![receiver.clone(), place(1), place(2)],
            boolean,
            Some(3),
        ),
        atomic(
            MirAtomicOp::Store,
            vec![receiver.clone(), float(1.0)],
            text,
            Some(4),
        ),
        atomic(MirAtomicOp::Load, vec![receiver], vacuum, None),
    ];
    let mir = program(&types, locals, statements);
    let found = issues(&mir, &types);

    assert_eq!(
        found,
        [
            "mir_validation_atomic_store_does_not_return_vacuum",
            "mir_validation_atomic_store_value_type_mismatch",
            "mir_validation_atomic_load_result_type_mismatch",
        ]
    );
}

#[test]
fn map_key_and_value_snapshots_preserve_their_element_types() {
    let mut types = TypeTable::new();
    let number_id = types.primitive(Primitive::Int);
    let text_id = types.primitive(Primitive::String);
    let map_ty = MirType::semantic(types.map(number_id, text_id));
    let number_list = MirType::semantic(types.array(number_id));
    let text_list = MirType::semantic(types.array(text_id));
    let wrong_list = MirType::semantic(types.array(number_id));
    let mir = program(
        &types,
        vec![
            local(0, map_ty),
            local(1, number_list),
            local(2, text_list),
            local(3, wrong_list),
        ],
        vec![
            collection(crate::MirCollectionOp::Keys, number_list, 1),
            collection(crate::MirCollectionOp::Values, text_list, 2),
            collection(crate::MirCollectionOp::Values, wrong_list, 3),
        ],
    );
    let found = issues(&mir, &types);

    assert_eq!(
        found,
        ["mir_validation_collection_values_result_is_not_an_array_of_the_map_value_type"]
    );
}

#[test]
fn shape_checks_validate_expression_trees_and_bad_witnesses() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let wrong_result = MirType::semantic(types.primitive(Primitive::String));
    let nested = crate::MirShapeExpr::Product(vec![
        crate::MirShapeExpr::Literal(3),
        crate::MirShapeExpr::Affine {
            base: Box::new(crate::MirShapeExpr::TensorFieldAxis {
                argument: 1,
                fields: vec![],
                axis: 0,
            }),
            offset: 1,
        },
    ]);
    let check = crate::MirShapeCheck {
        relations: vec![crate::MirShapeRelation {
            left: crate::MirShapeExpr::ScalarArgument { argument: 0 },
            right: crate::MirShapeExpr::Divide {
                numerator: Box::new(crate::MirShapeExpr::TensorAxis {
                    argument: 2,
                    axis: 0,
                }),
                divisor: 0,
            },
        }],
        size_bindings: vec![crate::MirShapeBinding {
            parameter: 0,
            witness: nested.clone(),
        }],
    };
    let mir = program(
        &types,
        vec![local(0, wrong_result)],
        vec![
            runtime(MirIntrinsic::TensorShapeCheck(check), vec![], vacuum, None),
            runtime(
                MirIntrinsic::TensorShapeSize(nested),
                vec![],
                wrong_result,
                Some(0),
            ),
        ],
    );
    let found = issues(&mir, &types);

    let missing = "mir_validation_tensor_shape_check_references_a_missing_argument";
    assert_eq!(
        found
            .iter()
            .filter(|issue| issue.as_str() == missing)
            .count(),
        4
    );
    assert!(
        found
            .iter()
            .any(|issue| issue == "mir_validation_tensor_shape_check_divides_by_zero")
    );
    assert!(found.iter().any(
        |issue| issue == "mir_validation_tensor_shape_size_does_not_return_fractus_or_numerus"
    ));

    // Both `fractus` (AIR ratios) and `numerus` (exact integer extents) are admitted.
    let float_ty = MirType::semantic(types.primitive(Primitive::Float));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let valid_shape = crate::MirShapeExpr::Literal(4);
    let valid = program(
        &types,
        vec![local(0, float_ty), local(1, int_ty)],
        vec![
            runtime(
                MirIntrinsic::TensorShapeSize(valid_shape.clone()),
                vec![],
                float_ty,
                Some(0),
            ),
            runtime(
                MirIntrinsic::TensorShapeSize(valid_shape),
                vec![],
                int_ty,
                Some(1),
            ),
        ],
    );
    assert!(issues(&valid, &types).is_empty());
}

#[test]
fn binary_tensor_arithmetic_admits_scalar_first_and_rejects_scalar_pairs() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let axis = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis]));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32_id, shape));

    let ops = [
        crate::MirCollectionOp::TensorAdd,
        crate::MirCollectionOp::TensorSub,
        crate::MirCollectionOp::TensorMul,
        crate::MirCollectionOp::TensorDiv,
    ];
    for op in ops {
        let valid = program(
            &types,
            vec![
                local(0, f32_ty),
                local(1, tensor_ty),
                local(2, tensor_ty),
                local(3, tensor_ty),
            ],
            vec![
                runtime(
                    MirIntrinsic::Collection(op),
                    vec![place(0), place(1)],
                    tensor_ty,
                    Some(2),
                ),
                runtime(
                    MirIntrinsic::Collection(op),
                    vec![place(1), place(0)],
                    tensor_ty,
                    Some(3),
                ),
            ],
        );
        assert_eq!(issues(&valid, &types), Vec::<String>::new());

        let scalar_pair = program(
            &types,
            vec![local(0, f32_ty), local(1, tensor_ty)],
            vec![runtime(
                MirIntrinsic::Collection(op),
                vec![place(0), place(0)],
                tensor_ty,
                Some(1),
            )],
        );
        assert_eq!(
            issues(&scalar_pair, &types),
            ["mir_validation_tensor_intrinsic_receiver_is_not_tensor"]
        );

        let scalar_result = program(
            &types,
            vec![local(0, f32_ty), local(1, tensor_ty), local(2, f32_ty)],
            vec![runtime(
                MirIntrinsic::Collection(op),
                vec![place(0), place(1)],
                f32_ty,
                Some(2),
            )],
        );
        assert_eq!(
            issues(&scalar_result, &types),
            ["mir_validation_tensor_intrinsic_result_is_not_tensor"]
        );
    }
}

#[test]
fn exact_i64_from_float_decodes_whole_numbers_and_rejects_invalid_values() {
    use super::intrinsic::exact_i64_from_float;

    assert_eq!(exact_i64_from_float(0.0), Some(0));
    assert_eq!(exact_i64_from_float(-0.0), Some(0));
    assert_eq!(exact_i64_from_float(1.0), Some(1));
    assert_eq!(exact_i64_from_float(64.0), Some(64));
    assert_eq!(exact_i64_from_float(-4.0), Some(-4));
    assert_eq!(exact_i64_from_float(2.0_f64.powi(52)), Some(1_i64 << 52));
    assert_eq!(exact_i64_from_float(2.0_f64.powi(62)), Some(1_i64 << 62));
    assert_eq!(exact_i64_from_float(-(2.0_f64.powi(63))), Some(i64::MIN));

    assert_eq!(exact_i64_from_float(0.5), None);
    assert_eq!(exact_i64_from_float(1.5), None);
    assert_eq!(exact_i64_from_float(f64::MIN_POSITIVE / 2.0), None);
    assert_eq!(exact_i64_from_float(2.0_f64.powi(63)), None);
    assert_eq!(exact_i64_from_float(f64::NAN), None);
    assert_eq!(exact_i64_from_float(f64::INFINITY), None);
    assert_eq!(exact_i64_from_float(f64::NEG_INFINITY), None);
}

#[test]
fn custom_edge_policy_with_short_remap_and_transform_reports_diagnostics_without_panicking() {
    let mut types = TypeTable::new();
    let policy_def = DefId(90);
    let policy_ty = MirType::semantic(types.intern(Type::Struct(policy_def)));
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let axis = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis]));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32_id, shape));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let remap_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![crate::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: policy_ty,
            mode: crate::MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: vec![local(0, policy_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let transform_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![
            crate::MirParam {
                local: MirLocalId(0),
                name: None,
                ty: policy_ty,
                mode: crate::MirParamMode::Owned,
                span: Span::default(),
            },
            crate::MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mode: crate::MirParamMode::Owned,
                span: Span::default(),
            },
            crate::MirParam {
                local: MirLocalId(2),
                name: None,
                ty: f32_ty,
                mode: crate::MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![local(0, policy_ty), local(1, i64_ty), local(2, f32_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(place(2))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    let mut mir = program(
        &types,
        vec![local(0, tensor_ty), local(1, tensor_ty)],
        vec![runtime(
            MirIntrinsic::TensorEdgePolicy(crate::MirEdgePolicy::Custom {
                policy_def,
                remap: MirFunctionId(1),
                transform: Some(MirFunctionId(2)),
            }),
            vec![place(0)],
            tensor_ty,
            Some(1),
        )],
    );
    mir.functions[0].return_ty = vacuum;
    mir.functions.push(remap_fn);
    mir.functions.push(transform_fn);

    let mut context = MirValidationContext::new(&types);
    context
        .struct_fields
        .insert(policy_def, std::collections::HashMap::default());

    assert_eq!(
        issues_with_context(&mir, &context),
        [
            "mir_validation_tensor_edge_resolution_remap_callback_has_an_invalid_receiver_coordinate_arity"
        ]
    );
}

#[test]
fn collection_variable_arity_diagnostics_preserve_exact_issue_identities() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let axis = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis]));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32_id, shape));

    let mir = program(
        &types,
        vec![
            local(0, tensor_ty),
            local(1, f32_ty),
            local(2, bool_ty),
            local(3, tensor_ty),
        ],
        vec![
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::Approximate),
                vec![place(1), place(1)],
                bool_ty,
                Some(2),
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorLayerNorm),
                vec![place(0), place(1)],
                tensor_ty,
                Some(3),
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorFromFlat),
                vec![place(0)],
                tensor_ty,
                Some(3),
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorGather),
                vec![place(0)],
                tensor_ty,
                Some(3),
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorMax),
                vec![place(0), place(1), place(1)],
                f32_ty,
                Some(1),
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorSlice),
                vec![place(0)],
                tensor_ty,
                Some(3),
            ),
            runtime(
                MirIntrinsic::Collection(crate::MirCollectionOp::TensorBatchedAttention),
                vec![place(0)],
                tensor_ty,
                Some(3),
            ),
        ],
    );

    let found = issues(&mir, &types);
    for expected in [
        "mir_validation_collection_approximate_expects_3_or_5_mir_arguments",
        "mir_validation_collection_tensorlayernorm_expects_3_5_mir_arguments",
        "mir_validation_collection_tensorfromflat_expects_3_or_4_mir_arguments",
        "mir_validation_collection_tensorgather_expects_2_or_3_mir_arguments",
        "mir_validation_collection_tensormax_expects_1_or_2_mir_arguments",
        "mir_validation_collection_tensorslice_expects_3_or_4_mir_arguments",
        "mir_validation_collection_tensorbatchedattention_expects_7_16_mir_arguments",
    ] {
        assert!(
            found.iter().any(|issue| issue == expected),
            "missing expected arity issue {expected} in {found:?}"
        );
    }
}

#[test]
fn complex_tensor_sum_validates_as_a_numeric_sum() {
    let mut types = TypeTable::new();
    let f64_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64);
    let cell_id = types.complex(f64_id);
    let cell = MirType::semantic(cell_id);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.tensor_with_shape(cell_id, shape));
    let real = MirType::semantic(f64_id);

    let mir = program(
        &types,
        vec![local(0, tensor), local(1, cell)],
        vec![collection(crate::MirCollectionOp::Sum, cell, 1)],
    );
    assert!(
        issues(&mir, &types).is_empty(),
        "a complex tensor cell is a numeric sum element"
    );

    let mismatch = program(
        &types,
        vec![local(0, tensor), local(1, real)],
        vec![collection(crate::MirCollectionOp::Sum, real, 1)],
    );
    assert_eq!(
        issues(&mismatch, &types),
        ["mir_validation_collection_sum_result_type_mismatch"]
    );
}

#[test]
fn complex_list_sum_still_requires_numeric_elements() {
    let mut types = TypeTable::new();
    let f64_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64);
    let cell_id = types.complex(f64_id);
    let cell = MirType::semantic(cell_id);
    let lista = MirType::semantic(types.array(cell_id));

    let mir = program(
        &types,
        vec![local(0, lista), local(1, cell)],
        vec![collection(crate::MirCollectionOp::Sum, cell, 1)],
    );
    assert_eq!(
        issues(&mir, &types),
        ["mir_validation_collection_sum_element_is_not_numeric"]
    );
}

#[test]
fn byte_view_accepts_only_a_byte_list_receiver_with_a_numerus_offset() {
    let mut types = TypeTable::new();
    let byte = types.bits(radix_types::BitsWidth::B8);
    let number = types.primitive(Primitive::Int);
    let size = types.intern_index(radix_types::IndexExpr::Literal(4));
    let packed = MirType::semantic(types.primitive(Primitive::Bytes));
    let bounded_packed = MirType::semantic(types.bounded_octeti(size));
    let bytes = MirType::semantic(types.array(byte));
    let bounded_bytes = types.bounded_array(byte, size);
    let words = MirType::semantic(types.array(number));
    let scalar = MirType::semantic(number);
    let view = MirType::semantic(
        types.reference(radix_types::SemanticMutability::Immutable, bounded_bytes),
    );

    let byte_view = |receiver: u32, return_ty: MirType, destination: u32| {
        runtime(
            MirIntrinsic::Collection(crate::MirCollectionOp::ByteView),
            vec![place(receiver), place(9)],
            return_ty,
            Some(destination),
        )
    };

    let accepted = program(
        &types,
        vec![
            local(0, packed),
            local(1, bounded_packed),
            local(2, bytes),
            local(3, view),
            local(9, MirType::semantic(number)),
        ],
        vec![
            byte_view(0, view, 3),
            byte_view(1, view, 3),
            byte_view(2, view, 3),
        ],
    );
    assert!(
        issues(&accepted, &types).is_empty(),
        "packed bytes and list<b8>, bounded or not, are byte lists"
    );

    let rejected = program(
        &types,
        vec![
            local(0, words),
            local(1, scalar),
            local(2, view),
            local(9, MirType::semantic(number)),
        ],
        vec![byte_view(0, view, 2), byte_view(1, view, 2)],
    );
    assert_eq!(
        issues(&rejected, &types),
        [
            "mir_validation_byte_view_receiver_is_not_a_byte_list",
            "mir_validation_byte_view_receiver_is_not_a_byte_list",
        ]
    );

    let bad_offset = program(
        &types,
        vec![
            local(0, bytes),
            local(1, view),
            local(9, MirType::semantic(types.primitive(Primitive::Bool))),
        ],
        vec![byte_view(0, view, 1)],
    );
    assert_eq!(
        issues(&bad_offset, &types),
        ["mir_validation_byte_view_offset_is_not_numerus"]
    );
}

/// A well-formed static `TensorPermute` validates; malformed arity retains its refusal.
#[test]
fn unconsumed_tensor_permute_staging_is_rejected_by_name() {
    use crate::{MirTensorPermute, UNCONSUMED_PERMUTE_STAGING};

    let mut types = TypeTable::new();
    let i32_type =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32));
    let axis = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis, axis]));
    let tensor_type = MirType::semantic(types.tensor_with_shape(i32_type.semantic_id(), shape));
    let permute = MirIntrinsic::TensorPermute(MirTensorPermute::from_usizes(&[1, 0]).unwrap());
    let mir = program(
        &types,
        vec![local(0, tensor_type), local(1, tensor_type)],
        vec![runtime(
            permute.clone(),
            vec![place(0)],
            tensor_type,
            Some(1),
        )],
    );
    assert_eq!(issues(&mir, &types), Vec::<String>::new());

    // Malformed calls retain their arity diagnostic alongside the survivor.
    let bad_arity = program(
        &types,
        vec![local(0, tensor_type), local(1, tensor_type)],
        vec![runtime(
            permute.clone(),
            vec![place(0), place(0)],
            tensor_type,
            Some(1),
        )],
    );
    let found = issues(&bad_arity, &types);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found.contains(&UNCONSUMED_PERMUTE_STAGING.to_owned()));

    // Static calls pass the `ValidatedMir` boundary too.
    let context = crate::MirValidationContext::new(&types);
    crate::ValidatedMir::new(mir, context).expect("a static TensorPermute validates");
}

/// Build the resident rank-2 permute-swap kernel shape: parameters `x` and `w`, the
/// swap view `wt`, and one product reading `wt` as its right operand.
fn permute_swap_program(
    _types: &mut TypeTable,
    source_ty: MirType,
    view_ty: MirType,
    left_ty: MirType,
    result_ty: MirType,
    map: &[usize],
) -> MirProgram {
    let permute = MirIntrinsic::TensorPermute(
        crate::MirTensorPermute::from_usizes(map).expect("test map is bijective"),
    );
    let param = |id: u32, ty: MirType| crate::MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: crate::MirParamMode::Owned,
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, left_ty), param(1, source_ty)],
            locals: vec![local(2, view_ty), local(3, result_ty)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    runtime(permute, vec![place(1)], view_ty, Some(2)),
                    runtime(
                        MirIntrinsic::Collection(crate::MirCollectionOp::TensorMatMul),
                        vec![place(0), place(2)],
                        result_ty,
                        Some(3),
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(place(3))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: result_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn literal_rank2_ty(
    types: &mut TypeTable,
    element: radix_types::TypeId,
    dims: [u64; 2],
) -> MirType {
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(radix_types::IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.tensor_with_shape(element, shape))
}

/// A static rank-2 `TensorPermute([1, 0])` over an unwritten kernel parameter, read once
/// by a rank-2 product as its right operand, validates: it is the resident out-major view,
/// not staging to refuse.
#[test]
fn resident_rank2_permute_swap_validates_with_its_product() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let left = literal_rank2_ty(&mut types, f32_id, [4, 3]);
    let source = literal_rank2_ty(&mut types, f32_id, [3, 2]);
    let view = literal_rank2_ty(&mut types, f32_id, [2, 3]);
    let result = literal_rank2_ty(&mut types, f32_id, [4, 2]);
    let mir = permute_swap_program(&mut types, source, view, left, result, &[1, 0]);
    assert_eq!(issues(&mir, &types), Vec::<String>::new());
}

/// Dynamic and shape-mismatched permutes retain the staging refusal; static rank 3 validates.
#[test]
fn dynamic_and_mismatched_permute_survivors_keep_the_staging_refusal() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let left = literal_rank2_ty(&mut types, f32_id, [4, 3]);
    let source = literal_rank2_ty(&mut types, f32_id, [3, 2]);
    let result = literal_rank2_ty(&mut types, f32_id, [4, 2]);

    // Dynamic extents: the swap is resident-shaped, but no static contract holds.
    let runtime_extent = types.intern_index(radix_types::IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarParameter { parameter: 0 },
    ));
    let dynamic_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![
        runtime_extent,
        runtime_extent,
    ]));
    let dynamic = MirType::semantic(types.tensor_with_shape(f32_id, dynamic_shape));
    let dynamic_mir = permute_swap_program(&mut types, dynamic, dynamic, dynamic, dynamic, &[1, 0]);
    assert_eq!(
        issues(&dynamic_mir, &types),
        [UNCONSUMED_PERMUTE_STAGING.to_owned()],
        "a dynamic swap keeps the survivor refusal"
    );

    let dynamic_result = permute_swap_program(&mut types, source, dynamic, left, result, &[1, 0]);
    assert!(
        issues(&dynamic_result, &types).contains(&UNCONSUMED_PERMUTE_STAGING.to_owned()),
        "a dynamic result remains refused even with a static source"
    );

    // Rank 3: a mapped static result is accepted independently of product use.
    let rank3 = |types: &mut TypeTable, dims: [u64; 3]| {
        let dim_ids = dims
            .iter()
            .map(|&dim| types.intern_index(radix_types::IndexExpr::Literal(dim)))
            .collect::<Vec<_>>();
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(dim_ids));
        MirType::semantic(types.tensor_with_shape(f32_id, shape))
    };
    let rank3_source = rank3(&mut types, [2, 3, 4]);
    let rank3_view = rank3(&mut types, [2, 4, 3]);
    let rank3_mir = permute_swap_program(
        &mut types,
        rank3_source,
        rank3_view,
        rank3_view,
        rank3_view,
        &[0, 2, 1],
    );
    assert_eq!(issues(&rank3_mir, &types), Vec::<String>::new());

    // Shape mismatch: static extents that disagree with the mapped source.
    let mismatched_view = literal_rank2_ty(&mut types, f32_id, [3, 2]);
    let mismatched_mir =
        permute_swap_program(&mut types, source, mismatched_view, left, result, &[1, 0]);
    let found = issues(&mismatched_mir, &types);
    assert!(
        found.contains(&crate::TENSOR_PERMUTE_MISMATCH.to_owned()),
        "a static mismatch names the mismatch diagnostic: {found:?}"
    );
    assert!(
        found.contains(&UNCONSUMED_PERMUTE_STAGING.to_owned()),
        "a mismatched survivor keeps the staging refusal: {found:?}"
    );
}

#[test]
fn static_nonresident_permute_is_admitted_and_element_mismatch_is_refused() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let left = literal_rank2_ty(&mut types, f32_id, [4, 3]);
    let source = literal_rank2_ty(&mut types, f32_id, [3, 2]);
    let view = literal_rank2_ty(&mut types, f32_id, [2, 3]);
    let result = literal_rank2_ty(&mut types, f32_id, [4, 2]);
    let mut nonresident = permute_swap_program(&mut types, source, view, left, result, &[1, 0]);
    nonresident.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Return(Some(place(2)));
    nonresident.functions[0].return_ty = view;
    assert_eq!(issues(&nonresident, &types), Vec::<String>::new());
    let wrong_element = literal_rank2_ty(&mut types, i32_id, [2, 3]);
    let mismatch = permute_swap_program(&mut types, source, wrong_element, left, result, &[1, 0]);
    let found = issues(&mismatch, &types);
    assert!(found.contains(&crate::TENSOR_PERMUTE_MISMATCH.to_owned()));
    assert!(found.contains(&UNCONSUMED_PERMUTE_STAGING.to_owned()));
}

#[test]
fn permute_checks_the_projected_tensor_shape_without_retyping_index_reads() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dims = [2, 3, 4].map(|dim| types.intern_index(radix_types::IndexExpr::Literal(dim)));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(dims.to_vec()));
    let source = MirType::semantic(types.tensor_with_shape(element, shape));
    let result = literal_rank2_ty(&mut types, element, [4, 3]);
    let permute =
        MirIntrinsic::TensorPermute(crate::MirTensorPermute::from_usizes(&[1, 0]).unwrap());
    let make = |index, result| {
        let mut source_place = MirPlace::local(MirLocalId(0));
        source_place
            .projections
            .push(crate::MirProjection::Index(MirOperand::Constant(
                crate::MirConstant::Int(index),
            )));
        program(
            &types,
            vec![local(0, source), local(1, result)],
            vec![runtime(
                permute.clone(),
                vec![MirOperand::Place(source_place)],
                result,
                Some(1),
            )],
        )
    };
    assert!(issues(&make(0, result), &types).is_empty());
    assert!(issues(&make(1, result), &types).is_empty());
    let invalid = issues(&make(2, result), &types);
    assert!(invalid.contains(&crate::TENSOR_PERMUTE_MISMATCH.to_owned()));
    assert!(invalid.contains(&UNCONSUMED_PERMUTE_STAGING.to_owned()));
}

#[test]
fn tensor_reduction_allows_nullable_result_only_for_one_operand_extrema() {
    let mut types = TypeTable::new();
    let f64_id = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64);
    let none_id = types.primitive(Primitive::None);
    let bool_id = types.primitive(Primitive::Bool);
    let nullable_f64_id = types.intern(Type::Union(vec![f64_id, none_id]));
    let nullable_bool_id = types.intern(Type::Union(vec![bool_id, none_id]));

    let f64_ty = MirType::semantic(f64_id);
    let nullable_f64_ty = MirType::semantic(nullable_f64_id);
    let nullable_bool_ty = MirType::semantic(nullable_bool_id);

    let empty_extent = types.intern_index(radix_types::IndexExpr::Literal(0));
    let empty_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![empty_extent]));
    let empty_tensor_ty = MirType::semantic(types.tensor_with_shape(f64_id, empty_shape));

    let nonempty_extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let nonempty_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![nonempty_extent]));
    let nonempty_tensor_ty = MirType::semantic(types.tensor_with_shape(f64_id, nonempty_shape));

    // Destination and runtime call return_ty match on purpose so any diagnostic
    // comes strictly from tensor reduction result validation.
    let reduction_issues = |op: crate::MirCollectionOp,
                            tensor_ty: MirType,
                            identity: Option<MirType>,
                            result_ty: MirType| {
        let mut locals = vec![local(0, tensor_ty), local(1, result_ty)];
        let mut args = vec![place(0)];
        if let Some(identity_ty) = identity {
            locals.push(local(2, identity_ty));
            args.push(place(2));
        }
        let mir = program(
            &types,
            locals,
            vec![runtime(
                MirIntrinsic::Collection(op),
                args,
                result_ty,
                Some(1),
            )],
        );
        issues(&mir, &types)
    };

    assert!(
        reduction_issues(
            crate::MirCollectionOp::TensorMean,
            nonempty_tensor_ty,
            None,
            f64_ty
        )
        .is_empty(),
        "bare numeric TensorMean must be accepted"
    );
    assert_eq!(
        reduction_issues(
            crate::MirCollectionOp::TensorMean,
            nonempty_tensor_ty,
            None,
            nullable_f64_ty
        ),
        ["mir_validation_tensor_reduction_result_is_not_numeric"]
    );
    assert_eq!(
        reduction_issues(
            crate::MirCollectionOp::TensorMean,
            empty_tensor_ty,
            None,
            nullable_f64_ty
        ),
        ["mir_validation_tensor_reduction_result_is_not_numeric"]
    );

    for op in [
        crate::MirCollectionOp::TensorMax,
        crate::MirCollectionOp::TensorMin,
    ] {
        assert!(
            reduction_issues(op, nonempty_tensor_ty, None, f64_ty).is_empty(),
            "bare one-operand {op:?} must remain accepted"
        );
        assert!(
            reduction_issues(op, empty_tensor_ty, None, nullable_f64_ty).is_empty(),
            "nullable one-operand empty {op:?} must remain accepted"
        );
        assert_eq!(
            reduction_issues(op, empty_tensor_ty, None, nullable_bool_ty),
            ["mir_validation_tensor_reduction_result_is_not_numeric"]
        );
        assert!(
            reduction_issues(op, empty_tensor_ty, Some(f64_ty), f64_ty).is_empty(),
            "bare coalesced two-operand {op:?} must be accepted"
        );
        assert_eq!(
            reduction_issues(op, empty_tensor_ty, Some(f64_ty), nullable_f64_ty),
            ["mir_validation_tensor_reduction_result_is_not_numeric"]
        );
        assert_eq!(
            reduction_issues(op, nonempty_tensor_ty, Some(f64_ty), nullable_f64_ty),
            ["mir_validation_tensor_reduction_result_is_not_numeric"]
        );
    }
}
