use crate::{MirConstant, MirOperand, MirTempId, MirType, ty::tuple_index_projection};
use radix_types::{IndexExpr, Primitive, SemanticMutability, Type, TypeTable};

fn tuple_fixture() -> (TypeTable, MirType, radix_types::TypeId, radix_types::TypeId) {
    let mut types = TypeTable::new();
    let first = types.primitive(Primitive::Numerus);
    let second = types.primitive(Primitive::Textus);
    let tuple = types.intern(Type::Tuple(vec![first, second]));
    (types, MirType::semantic(tuple), first, second)
}

#[test]
fn index_projection_result_type_resolves_through_access_markers() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Fractus, radix_types::NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor = types.intern(Type::Tensor(element, shape));
    let expected = Ok(MirType::semantic(element));

    for mutability in [SemanticMutability::Immutable, SemanticMutability::Mutable] {
        let marked = types.reference(mutability, tensor);
        assert_eq!(
            crate::ty::index_projection_result_ty(MirType::semantic(marked), &types),
            expected,
            "indexed tensor argument with {mutability:?} access must resolve its element type"
        );
    }
}

#[test]
fn bounded_byte_index_projection_preserves_unsigned_byte_type() {
    let mut types = TypeTable::new();
    let byte = types.sized_numeric(Primitive::Numerus, radix_types::NumericWidth::U8);
    let capacity = types.intern_index(IndexExpr::Literal(3));
    let octeti = types.bounded_octeti(capacity);

    assert_eq!(
        crate::ty::index_projection_result_ty(MirType::semantic(octeti), &types),
        Ok(MirType::semantic(byte))
    );
}

#[test]
fn tuple_index_projection_resolves_signed_and_unsigned_constants() {
    let (types, tuple, first, second) = tuple_fixture();

    assert_eq!(
        tuple_index_projection(&MirOperand::Constant(MirConstant::Int(0)), tuple, &types)
            .expect("first tuple field resolves"),
        Some((0, MirType::semantic(first)))
    );
    assert_eq!(
        tuple_index_projection(&MirOperand::Constant(MirConstant::UInt(1)), tuple, &types)
            .expect("second tuple field resolves"),
        Some((1, MirType::semantic(second)))
    );
}

#[test]
fn tuple_index_projection_rejects_out_of_range_index() {
    let (types, tuple, _, _) = tuple_fixture();
    let error = tuple_index_projection(&MirOperand::Constant(MirConstant::UInt(2)), tuple, &types)
        .expect_err("index at arity is out of range");

    assert_eq!(error.issue, "mir_type_tuple_index_out_of_bounds");
}

#[test]
fn tuple_index_projection_rejects_negative_index() {
    let (types, tuple, _, _) = tuple_fixture();
    let error = tuple_index_projection(&MirOperand::Constant(MirConstant::Int(-1)), tuple, &types)
        .expect_err("negative index is out of range");

    assert_eq!(error.issue, "mir_type_tuple_index_out_of_bounds");
}

#[test]
fn tuple_index_projection_rejects_nonconstant_index() {
    let (types, tuple, _, _) = tuple_fixture();
    let error = tuple_index_projection(&MirOperand::Temp(MirTempId(0)), tuple, &types)
        .expect_err("runtime operand is not a tuple constant");

    assert_eq!(error.issue, "mir_type_tuple_index_not_constant");
}

#[test]
fn tuple_index_projection_returns_none_for_non_tuple_base() {
    let types = TypeTable::new();
    let base = MirType::semantic(types.primitive(Primitive::Numerus));

    assert_eq!(
        tuple_index_projection(&MirOperand::Constant(MirConstant::Int(0)), base, &types)
            .expect("non-tuple base is not a tuple query"),
        None
    );
}

#[test]
fn type_query_issue_suffix_follows_the_refusal_class() {
    let not_yet = crate::ty::MirTypeError::not_yet("test shape");
    let impossible = crate::ty::MirTypeError::impossible("test shape");
    assert_eq!(not_yet.issue, "mir_type_unsupported_not_yet");
    assert_eq!(impossible.issue, "mir_type_unsupported");
    assert!(not_yet.issue.ends_with("_not_yet"));
    assert!(!impossible.issue.ends_with("_not_yet"));
}
