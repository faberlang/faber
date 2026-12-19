//! Storage-handle classification and the narrower sharing-bind predicate.
//!
//! Register-class `vector`/`matrix` are values, not containers: every store of
//! one COPIES (operator ruling 7b25889f R1, which retires the 2026-09-30 Q1
//! aliasing posture for them, and the 2026-11-20 ruling that register types
//! are values), so neither [`TypeTable::is_aliasing_container`] nor
//! [`TypeTable::binds_by_sharing`] holds. Optional containers retain their
//! underlying handle and binding classifications.

use crate::index::IndexExpr;
use crate::{NumericWidth, Primitive, TypeTable};

#[test]
fn vector_and_matrix_are_register_values_not_aliasing_containers() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim2, dim2]));
    let vector = types.vector_with_width(f32_ty, dim4);
    let matrix = types.matrix_with_shape(f32_ty, shape);
    assert!(!types.is_aliasing_container(vector));
    assert!(!types.is_aliasing_container(matrix));
    assert!(types.is_register_class_value(vector));
    assert!(types.is_register_class_value(matrix));
}

#[test]
fn register_class_values_copy_on_an_unmarked_bind() {
    // Operator ruling 7b25889f R1: `b ← a` copies for a vector or matrix, as
    // for a scalar, so neither is a sharing bind and neither aliases through
    // an option.
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let int = types.primitive(Primitive::Int);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim2, dim2]));
    let vector = types.vector_with_width(f32_ty, dim4);
    let matrix = types.matrix_with_shape(f32_ty, shape);
    let optional_vector = types.option(vector);
    let optional_matrix = types.option(matrix);
    let list = types.array(int);
    let optional_list = types.option(list);
    assert!(!types.binds_by_sharing(vector));
    assert!(!types.binds_by_sharing(matrix));
    assert!(!types.binds_by_sharing_through_option(vector));
    assert!(!types.binds_by_sharing_through_option(optional_vector));
    assert!(!types.binds_by_sharing_through_option(optional_matrix));
    // Referential containers still share on an unmarked bind.
    assert!(types.binds_by_sharing(list));
    assert!(types.binds_by_sharing_through_option(optional_list));
    assert!(!types.binds_by_sharing(int));
}

#[test]
fn scalars_and_text_are_not_aliasing_containers() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let optional_int = types.option(int);
    assert!(!types.is_aliasing_container(int));
    assert!(!types.is_aliasing_container(text));
    assert!(!types.is_aliasing_container_through_option(int));
    assert!(!types.is_aliasing_container_through_option(text));
    assert!(!types.is_aliasing_container_through_option(optional_int));
}

#[test]
fn option_peels_only_in_the_through_option_form() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let list = types.array(int);
    let optional_list = types.option(list);
    assert!(types.is_aliasing_container(list));
    assert!(!types.is_aliasing_container(optional_list));
    assert!(types.is_aliasing_container_through_option(list));
    assert!(types.is_aliasing_container_through_option(optional_list));
}

#[test]
fn optional_vector_is_not_an_aliasing_container() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let vector = types.vector_with_width(f32_ty, dim4);
    let optional_vector = types.option(vector);
    assert!(!types.is_aliasing_container_through_option(optional_vector));
    assert!(!types.binds_by_sharing_through_option(optional_vector));
}

#[test]
fn pages_is_buffer_class_and_words_is_value_class() {
    let mut types = TypeTable::new();
    let count = types.intern_index(IndexExpr::Literal(4));
    let words = types.bits(crate::BitsWidth::from_word_count(4).unwrap());
    let pages = types.pages(count);

    assert!(!types.is_aliasing_container(words));
    assert!(!types.is_bounded_buffer(words));
    assert!(!types.binds_by_sharing(words));

    assert!(types.is_aliasing_container(pages));
    assert!(types.is_bounded_buffer(pages));
    assert!(types.binds_by_sharing(pages));
    assert!(!types.is_scalar_for_access_marker(pages));
    assert_eq!(types.first_authored_pages(), Some(count));
}

#[test]
fn explicit_value_family_and_options() {
    use crate::{AccessMarker, DefId, Type, TypeId};
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let n = types.intern_index(IndexExpr::Literal(4));
    let family = [
        types.bounded_array(int, n),
        types.ranged_array(int, 1, Some(4)),
        types.bounded_octeti(n),
        types.bounded_queue(int, n),
        types.bounded_stack(int, n),
    ];
    for (i, ty) in family.into_iter().enumerate() {
        let alias = types.intern(Type::Alias(DefId(i as u32), ty));
        let marked = types.access_marker(AccessMarker::Ref, alias);
        let optional = types.option(alias);
        let alias_option = types.intern(Type::Alias(DefId(100 + i as u32), optional));
        assert!(types.is_explicit_value(ty));
        assert!(types.is_explicit_value(marked));
        assert!(!types.is_explicit_value(alias_option));
        assert!(types.is_explicit_value_through_option(alias_option));
    }
    let pages = types.pages(n);
    let words = types.bits(crate::BitsWidth::from_word_count(4).unwrap());
    let list = types.array(int);
    let unbounded_range = types.ranged_array(int, 1, None);
    let bounded_text = types.bounded_textus(n);
    let bounded_ascii = types.bounded_ascii(n);
    for ty in [
        pages,
        words,
        list,
        unbounded_range,
        int,
        bounded_text,
        bounded_ascii,
    ] {
        let option = types.option(ty);
        assert!(!types.is_explicit_value(ty));
        assert!(!types.is_explicit_value_through_option(option));
    }
    let nihil = types.primitive(Primitive::None);
    let union = types.intern(Type::Union(vec![family[0], nihil]));
    assert!(types.is_explicit_value_through_option(union));
    let next = u32::try_from(types.type_count()).unwrap();
    let cycle = types.intern(Type::Alias(DefId(500), TypeId(next)));
    assert!(!types.is_explicit_value(cycle));
    assert!(!types.is_explicit_value_through_option(cycle));
    // Explicit values do not alias; Pages retains its sharing classification.
    assert!(!types.is_aliasing_container(family[0]));
    assert!(types.is_aliasing_container(pages));
}

#[test]
fn bounded_explicit_values_neither_alias_nor_bind_by_sharing() {
    // Bounded values do not alias or share; Pages and unbounded containers do.
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let n = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![n]));
    let bounded_family = [
        types.bounded_array(int, n),
        types.ranged_array(int, 1, Some(4)),
        types.bounded_octeti(n),
        types.bounded_queue(int, n),
        types.bounded_stack(int, n),
    ];
    for (i, ty) in bounded_family.into_iter().enumerate() {
        let alias = types.intern(crate::Type::Alias(crate::DefId(i as u32), ty));
        for marker in [
            crate::AccessMarker::Ref,
            crate::AccessMarker::Mut,
            crate::AccessMarker::Own,
            crate::AccessMarker::Copy,
        ] {
            let marked = types.access_marker(marker, alias);
            let optional_marked = types.option(marked);
            assert!(types.is_explicit_value(marked));
            assert!(!types.is_aliasing_container(marked));
            assert!(!types.binds_by_sharing(marked));
            assert!(!types.is_aliasing_container_through_option(optional_marked));
            assert!(!types.binds_by_sharing_through_option(optional_marked));
        }
        let optional = types.option(ty);
        let optional_alias = types.option(alias);
        let alias_option = types.intern(crate::Type::Alias(crate::DefId(200 + i as u32), optional));
        assert!(!types.is_aliasing_container(alias));
        assert!(!types.binds_by_sharing(alias));
        assert!(!types.is_aliasing_container(ty));
        assert!(!types.is_aliasing_container_through_option(optional));
        assert!(!types.binds_by_sharing(ty));
        assert!(!types.binds_by_sharing_through_option(optional));
        assert!(!types.is_aliasing_container_through_option(optional_alias));
        assert!(!types.binds_by_sharing_through_option(optional_alias));
        assert!(!types.is_aliasing_container_through_option(alias_option));
        assert!(!types.binds_by_sharing_through_option(alias_option));
    }
    let shareable = [
        types.array(int),
        types.ranged_array(int, 1, None),
        types.queue(int),
        types.stack(int),
        types.pages(n),
        types.map(int, int),
        types.set(int),
        types.ledger(int, int),
        types.tensor_with_shape(int, shape),
        types.sparsa_with_shape(int, shape),
    ];
    for (i, ty) in shareable.into_iter().enumerate() {
        let alias = types.intern(crate::Type::Alias(crate::DefId(100 + i as u32), ty));
        let optional = types.option(alias);
        assert!(types.is_aliasing_container(ty));
        assert!(types.binds_by_sharing(ty));
        assert!(types.is_aliasing_container(alias));
        assert!(types.binds_by_sharing(alias));
        assert!(types.is_aliasing_container_through_option(optional));
        assert!(types.binds_by_sharing_through_option(optional));
    }
    let map = types.map(int, int);
    let set = types.set(int);
    assert!(types.is_aliasing_container(map));
    assert!(types.is_aliasing_container(set));
}
