//! Lowering pins for `lista ↦ tensor` error-channel propagation, and for the `tensor ↦
//! vector`/`tensor ↦ matrix` element-list interning that `lower_analyzed_unit` pre-interns.

use super::*;
use crate::lower::FunctionBuilder;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_mir::{MirCollectionOp, MirIntrinsic, MirStatementKind, MirTerminatorKind, MirType};
use radix_semantic::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

const SOURCE_DEF: DefId = DefId(1);
const SOURCE_NAME: Symbol = Symbol(1);

fn setup_types() -> (
    TypeTable,
    radix_semantic::TypeId,
    radix_semantic::TypeId,
    radix_semantic::TypeId,
) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let numerus_ty = types.primitive(Primitive::Int);
    let textus_ty = types.primitive(Primitive::String);
    let _lista_numerus = types.intern(Type::Array(numerus_ty));
    let flat_ty = types.intern(Type::Array(f32_ty));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    (types, flat_ty, tensor_ty, textus_ty)
}

#[test]
fn literal_list_to_tensor_propagates_on_declared_error_channel_without_handler() {
    let (types, flat_ty, tensor_ty, textus_ty) = setup_types();
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(SOURCE_DEF),
        ty: Some(flat_ty),
        span: Span::default(),
    };

    // Function with declared `⇥ textus` error channel and no inner `fac`/`cape` handler or trap.
    let mut builder = FunctionBuilder::new(&types);
    builder.signature.error_ty = Some(MirType::semantic(textus_ty));
    builder.add_param(SOURCE_DEF, SOURCE_NAME, flat_ty, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    assert!(
        builder.tensor_from_flat_is_handled(tensor_ty),
        "declared error channel without inner handler/trap must route through failable helper"
    );

    let lowered = builder
        .lower_lista_to_tensor_conversio(&source, tensor_ty, MirType::semantic(tensor_ty), Span::default())
        .expect("list to tensor conversion lowers");
    builder.terminate_current(MirTerminatorKind::Return(Some(lowered)), Span::default());

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1, "expected one TensorFromFlat helper");
    assert_eq!(
        builder.synthetics.functions[0].error_ty,
        Some(MirType::semantic(textus_ty)),
        "helper must declare textus error channel"
    );

    let has_try_call = builder.blocks.iter().any(|block| {
        matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::TryCall { .. })
        )
    });
    let has_return_error = builder.blocks.iter().any(|block| {
        matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::ReturnError(_))
        )
    });
    assert!(has_try_call, "caller must invoke helper with TryCall");
    assert!(has_return_error, "caller must propagate count mismatch on error channel");
}

#[test]
fn literal_list_to_tensor_without_error_channel_or_handler_stays_direct() {
    let (types, flat_ty, tensor_ty, _) = setup_types();
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(SOURCE_DEF),
        ty: Some(flat_ty),
        span: Span::default(),
    };

    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(SOURCE_DEF, SOURCE_NAME, flat_ty, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    assert!(!builder.tensor_from_flat_is_handled(tensor_ty));

    let lowered = builder
        .lower_lista_to_tensor_conversio(&source, tensor_ty, MirType::semantic(tensor_ty), Span::default())
        .expect("list to tensor conversion lowers");
    builder.terminate_current(MirTerminatorKind::Return(Some(lowered)), Span::default());

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert!(builder.synthetics.functions.is_empty());
    let has_direct_tensor_from_flat = builder.blocks.iter().any(|block| {
        block.statements.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)
            )
        })
    });
    assert!(has_direct_tensor_from_flat);
}

/// Types for `tensor ↦ vector` / `tensor ↦ matrix` lowering whose `lista<f32>` is never interned
/// by the fixture itself, matching a module that never spells the element list.
struct TensorFamilyConversionFixture {
    types: TypeTable,
    f32_ty: radix_semantic::TypeId,
    tensor_for_vector: radix_semantic::TypeId,
    tensor_for_matrix: radix_semantic::TypeId,
    vector_ty: radix_semantic::TypeId,
    matrix_ty: radix_semantic::TypeId,
}

fn tensor_family_conversion_fixture() -> TensorFamilyConversionFixture {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d3 = types.intern_index(IndexExpr::Literal(3));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let vector_ty = types.vector_with_width(f32_ty, d3);
    let matrix_shape = types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
    let matrix_ty = types.matrix_with_shape(f32_ty, matrix_shape);
    let vector_shape = types.intern_index(IndexExpr::Tuple(vec![d3]));
    let tensor_for_vector = types.tensor_with_shape(f32_ty, vector_shape);
    let tensor_for_matrix = types.tensor_with_shape(f32_ty, matrix_shape);
    TensorFamilyConversionFixture { types, f32_ty, tensor_for_vector, tensor_for_matrix, vector_ty, matrix_ty }
}

#[test]
fn conversio_pre_interns_vector_and_matrix_element_lista() {
    let mut fixture = tensor_family_conversion_fixture();
    assert!(
        fixture.types.find_array(fixture.f32_ty).is_none(),
        "fixture must not intern lista<f32> itself"
    );
    crate::lower::ensure_conversio_vector_matrix_array_types(&mut fixture.types);
    let lista = fixture
        .types
        .find_array(fixture.f32_ty)
        .expect("vector and matrix element lista must be interned");
    assert!(matches!(
        fixture.types.get(lista),
        Type::Array(element) if *element == fixture.f32_ty
    ));
}

/// The flatten carrier of `tensor ↦ vector`/`tensor ↦ matrix` is the pre-interned `lista<T>`.
fn flatten_return_types(builder: &FunctionBuilder<'_>) -> Vec<MirType> {
    builder
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFlatten) =>
            {
                Some(call.return_ty.clone())
            }
            _ => None,
        })
        .collect()
}

#[test]
fn tensor_to_vector_conversio_lowers_once_the_element_lista_is_interned() {
    let mut fixture = tensor_family_conversion_fixture();
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(SOURCE_DEF),
        ty: Some(fixture.tensor_for_vector),
        span: Span::default(),
    };

    // Without the pre-interned element list the read-only builder must refuse by issue, not
    // intern a type of its own.
    let mut refused = FunctionBuilder::new(&fixture.types);
    refused.add_param(
        SOURCE_DEF,
        SOURCE_NAME,
        fixture.tensor_for_vector,
        HirParamMode::Owned,
        Span::default(),
    );
    let entry = refused.fresh_block(Span::default());
    refused.switch_to(entry);
    assert!(
        refused
            .lower_tensor_to_vector_conversio(
                &source,
                fixture.vector_ty,
                MirType::semantic(fixture.vector_ty),
                Span::default(),
            )
            .is_none()
    );
    assert_eq!(
        refused
            .errors
            .iter()
            .map(|error| error.issue.as_str())
            .collect::<Vec<_>>(),
        ["unsupported_mir_lowering_vector_element_lista_type_before_mir_lowering"],
        "the missing interned element lista must refuse by issue"
    );
    drop(refused);

    // `lower_analyzed_unit` interns the element list before any body is lowered.
    crate::lower::ensure_conversio_vector_matrix_array_types(&mut fixture.types);
    let lista = fixture
        .types
        .find_array(fixture.f32_ty)
        .expect("element lista interned");
    let mut builder = FunctionBuilder::new(&fixture.types);
    builder.add_param(
        SOURCE_DEF,
        SOURCE_NAME,
        fixture.tensor_for_vector,
        HirParamMode::Owned,
        Span::default(),
    );
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let vector = builder
        .lower_tensor_to_vector_conversio(
            &source,
            fixture.vector_ty,
            MirType::semantic(fixture.vector_ty),
            Span::default(),
        )
        .expect("tensor to vector conversion lowers");
    builder.terminate_current(MirTerminatorKind::Return(Some(vector)), Span::default());

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(
        flatten_return_types(&builder),
        vec![MirType::semantic(lista)],
        "the flatten carrier must be the pre-interned lista<f32>"
    );
}

#[test]
fn tensor_to_matrix_conversio_lowers_once_the_element_lista_is_interned() {
    let mut fixture = tensor_family_conversion_fixture();
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(SOURCE_DEF),
        ty: Some(fixture.tensor_for_matrix),
        span: Span::default(),
    };

    let mut refused = FunctionBuilder::new(&fixture.types);
    refused.add_param(
        SOURCE_DEF,
        SOURCE_NAME,
        fixture.tensor_for_matrix,
        HirParamMode::Owned,
        Span::default(),
    );
    let entry = refused.fresh_block(Span::default());
    refused.switch_to(entry);
    assert!(
        refused
            .lower_tensor_to_matrix_conversio(
                &source,
                fixture.matrix_ty,
                MirType::semantic(fixture.matrix_ty),
                Span::default(),
            )
            .is_none()
    );
    assert_eq!(
        refused
            .errors
            .iter()
            .map(|error| error.issue.as_str())
            .collect::<Vec<_>>(),
        ["unsupported_mir_lowering_matrix_element_lista_type_before_mir_lowering"],
        "the missing interned element lista must refuse by issue"
    );
    drop(refused);

    crate::lower::ensure_conversio_vector_matrix_array_types(&mut fixture.types);
    let lista = fixture
        .types
        .find_array(fixture.f32_ty)
        .expect("element lista interned");
    let mut builder = FunctionBuilder::new(&fixture.types);
    builder.add_param(
        SOURCE_DEF,
        SOURCE_NAME,
        fixture.tensor_for_matrix,
        HirParamMode::Owned,
        Span::default(),
    );
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let matrix = builder
        .lower_tensor_to_matrix_conversio(
            &source,
            fixture.matrix_ty,
            MirType::semantic(fixture.matrix_ty),
            Span::default(),
        )
        .expect("tensor to matrix conversion lowers");
    builder.terminate_current(MirTerminatorKind::Return(Some(matrix)), Span::default());

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(
        flatten_return_types(&builder),
        vec![MirType::semantic(lista)],
        "the flatten carrier must be the pre-interned lista<f32>"
    );
}

#[test]
fn runtime_extent_shape_coerces_unsigned_but_not_numerus() {
    for primitive in [Primitive::Unsigned, Primitive::Int] {
        let mut types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let extent_ty = types.primitive(primitive);
        let lista = types.ensure_array(numerus);
        let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let binding = DefId(42);
        let axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)));
        let shape = types.intern_index(IndexExpr::Tuple(vec![axis]));
        let tensor = types.tensor_with_shape(element, shape);
        let mut builder = FunctionBuilder::new(&types);
        builder.add_test_binding(binding, MirType::semantic(extent_ty), false);
        let extent = MirOperand::Place(MirPlace::local(builder.bindings[&binding].local));
        let block = builder.fresh_block(Span::default());
        builder.switch_to(block);
        builder
            .lower_lista_to_tensor_shape_with_expression(
                MirOperand::Constant(MirConstant::Int(0)),
                tensor,
                None,
                Span::default(),
                false,
            )
            .expect("runtime shape lowers");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let statements = &builder.blocks[block.0 as usize].statements;
        let conversions: Vec<_> = statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { destination: Some(destination), call }
                    if matches!(call.intrinsic, MirIntrinsic::Convert(_)) =>
                {
                    Some((destination, call))
                }
                _ => None,
            })
            .collect();
        let expected_axis = if primitive == Primitive::Unsigned {
            assert_eq!(conversions.len(), 1);
            let (destination, call) = conversions[0];
            let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                unreachable!()
            };
            assert_eq!(conversion.flavor, MirConversionFlavor::Runtime);
            assert_eq!(conversion.source_ty, MirType::semantic(extent_ty));
            assert_eq!(conversion.target_ty, MirType::semantic(numerus));
            assert_eq!(call.args, vec![extent]);
            let radix_mir::MirPlaceBase::Temp(temp) = destination.base else {
                panic!("conversion must write a temp")
            };
            assert!(destination.projections.is_empty());
            MirOperand::Temp(temp)
        } else {
            assert!(conversions.is_empty(), "numerus must not be converted");
            extent
        };
        assert!(
            statements.iter().any(|statement| matches!(&statement.kind,
                MirStatementKind::Construct { aggregate, .. }
                    if aggregate.ty == MirType::semantic(lista)
                        && matches!(&aggregate.fields, MirAggregateFields::Ordered(fields)
                            if matches!(fields.as_slice(), [MirAggregateItem::Operand(axis)] if *axis == expected_axis))
            )),
            "shape must contain the expected extent"
        );
    }
}
