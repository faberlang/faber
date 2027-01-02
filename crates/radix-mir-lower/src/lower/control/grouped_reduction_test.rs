//! Whole-grid reduction node result-cell admission pins.

use super::*;
use radix_types::NumericWidth;

#[test]
fn a_grid_result_form_accepts_the_optional_spellings_lane_selection_accepts() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let value = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let flag = types.primitive(Primitive::Bool);
    let none = types.primitive(Primitive::None);
    let optional_index = types.option(index);
    let optional_value = types.intern(Type::Union(vec![value, none]));
    let optional_flag = types.intern(Type::Union(vec![flag, none]));
    let aliased_value = types.intern(Type::Alias(DefId(1), optional_value));
    let tuple = types.intern(Type::Tuple(vec![index, value]));

    for result in [
        index,
        value,
        optional_index,
        optional_value,
        optional_flag,
        aliased_value,
    ] {
        assert!(
            filum_reduce_result_form(&types, result, MirFilumForm::Grid, false, None),
            "the grid node takes every result cell lane selection admits"
        );
    }
    assert!(!filum_reduce_result_form(&types, tuple, MirFilumForm::Grid, false, None));
    assert!(!filum_reduce_result_form(
        &types,
        optional_value,
        MirFilumForm::Nested,
        false,
        None
    ));
    assert!(!filum_reduce_result_form(
        &types,
        optional_value,
        MirFilumForm::Declared,
        false,
        None
    ));
}

#[test]
fn a_grid_node_takes_a_rank_matched_coordinate_tuple_and_no_other_tuple_result() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let value = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let none = types.primitive(Primitive::None);
    let coordinates = types.intern(Type::Tuple(vec![index, index]));
    let optional_coordinates = types.intern(Type::Union(vec![coordinates, none]));
    let wrong_arity = types.intern(Type::Tuple(vec![index]));
    let mixed = types.intern(Type::Tuple(vec![index, value]));

    // A rank-2 arg extremum's coordinate tuple, optional spelling included, reaches the node.
    for result in [coordinates, optional_coordinates] {
        assert!(
            filum_reduce_result_form(&types, result, MirFilumForm::Grid, false, Some(2)),
            "the grid node takes a rank-2 arg extremum's coordinate tuple"
        );
    }
    // The tuple form is tied to the arg rank: no arg rank, wrong arity, or a mixed tuple stays
    // refused, and so does every non-grid form.
    assert!(!filum_reduce_result_form(&types, coordinates, MirFilumForm::Grid, false, None));
    assert!(!filum_reduce_result_form(
        &types,
        coordinates,
        MirFilumForm::Grid,
        false,
        Some(3)
    ));
    assert!(!filum_reduce_result_form(
        &types,
        wrong_arity,
        MirFilumForm::Grid,
        false,
        Some(2)
    ));
    assert!(!filum_reduce_result_form(&types, mixed, MirFilumForm::Grid, false, Some(2)));
    assert!(!filum_reduce_result_form(
        &types,
        optional_coordinates,
        MirFilumForm::Nested,
        false,
        Some(2)
    ));
}

#[test]
fn static_size_param_rank_accepts_size_params_and_rejects_runtime_and_literals() {
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let r = interner.intern("R");
    let p_r = types.intern_index(IndexExpr::Param(r));
    let lit_2 = types.intern_index(IndexExpr::Literal(2));
    let lit_3 = types.intern_index(IndexExpr::Literal(3));
    let runtime = types.intern_index(IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(DefId(1))));
    let affine_r = types.intern_index(IndexExpr::Affine { base: p_r, offset: 1 });
    let div_r = types.intern_index(IndexExpr::Divide { numerator: p_r, divisor: 2 });

    let tuple_r = types.intern_index(IndexExpr::Tuple(vec![p_r]));
    let tuple_r_3 = types.intern_index(IndexExpr::Tuple(vec![p_r, lit_3]));
    let tuple_affine = types.intern_index(IndexExpr::Tuple(vec![affine_r]));
    let tuple_div = types.intern_index(IndexExpr::Tuple(vec![div_r]));
    let tuple_lit = types.intern_index(IndexExpr::Tuple(vec![lit_2, lit_3]));
    let tuple_runtime = types.intern_index(IndexExpr::Tuple(vec![runtime]));
    let tuple_empty = types.intern_index(IndexExpr::Tuple(vec![]));

    assert_eq!(static_size_param_rank(p_r, &types), Some(1));
    assert_eq!(static_size_param_rank(tuple_r, &types), Some(1));
    assert_eq!(static_size_param_rank(tuple_r_3, &types), Some(2));
    assert_eq!(static_size_param_rank(tuple_affine, &types), Some(1));
    assert_eq!(static_size_param_rank(tuple_div, &types), Some(1));

    assert_eq!(static_size_param_rank(tuple_lit, &types), None);
    assert_eq!(static_size_param_rank(tuple_runtime, &types), None);
    assert_eq!(static_size_param_rank(tuple_empty, &types), None);
}

#[test]
fn finalize_filum_group_dimensions_populates_concrete_extents_and_rejects_runtime() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let lit_2 = types.intern_index(IndexExpr::Literal(2));
    let lit_3 = types.intern_index(IndexExpr::Literal(3));
    let concrete_shape = types.intern_index(IndexExpr::Tuple(vec![lit_2, lit_3]));
    let concrete_tensor = types.intern(Type::Tensor(f32_ty, concrete_shape));

    let mut group = MirFilumGroupOp {
        dimensions: Vec::new(),
        result_element_ty: MirType::semantic(i32_ty),
        keys: vec![
            MirFilumGroupKey { captures: 0, key_ty: MirType::semantic(i32_ty) },
            MirFilumGroupKey { captures: 0, key_ty: MirType::semantic(i32_ty) },
        ],
    };
    let mut errors = Vec::new();
    assert!(finalize_filum_group_dimensions(
        &types,
        MirType::semantic(concrete_tensor),
        &mut group,
        Span::default(),
        &mut errors,
    ));
    assert!(errors.is_empty());
    assert_eq!(group.dimensions, vec![2, 3]);
    assert_eq!(group.result_element_ty, MirType::semantic(f32_ty));

    let runtime_dim = types.intern_index(IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(DefId(1))));
    let runtime_shape = types.intern_index(IndexExpr::Tuple(vec![runtime_dim]));
    let runtime_tensor = types.intern(Type::Tensor(f32_ty, runtime_shape));
    assert!(!finalize_filum_group_dimensions(
        &types,
        MirType::semantic(runtime_tensor),
        &mut group,
        Span::default(),
        &mut errors,
    ));
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].issue,
        "unsupported_mir_lowering_grouped_grid_reduction_requires_literal_result_extents_not_yet"
    );
}

#[test]
fn filum_reduce_result_form_admits_grouped_tensor_only_in_grid_form() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let lit_2 = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![lit_2]));
    let tensor_ty = types.tensor_with_shape(i32_ty, shape);

    assert!(filum_reduce_result_form(&types, tensor_ty, MirFilumForm::Grid, true, None));
    assert!(!filum_reduce_result_form(&types, tensor_ty, MirFilumForm::Grid, false, None));
    assert!(!filum_reduce_result_form(&types, tensor_ty, MirFilumForm::Nested, true, None));
    assert!(!filum_reduce_result_form(&types, tensor_ty, MirFilumForm::Declared, true, None));
}
