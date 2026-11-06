use crate::{MirConstant, MirOperand, MirTempId, MirType, ty::tuple_index_projection};
use radix_types::{Primitive, Type, TypeTable};

fn tuple_fixture() -> (TypeTable, MirType, radix_types::TypeId, radix_types::TypeId) {
    let mut types = TypeTable::new();
    let first = types.primitive(Primitive::Numerus);
    let second = types.primitive(Primitive::Textus);
    let tuple = types.intern(Type::Tuple(vec![first, second]));
    (types, MirType::semantic(tuple), first, second)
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
    assert_eq!(error.message, "tuple index 2 out of bounds for arity 2");
}

#[test]
fn tuple_index_projection_rejects_negative_index() {
    let (types, tuple, _, _) = tuple_fixture();
    let error = tuple_index_projection(&MirOperand::Constant(MirConstant::Int(-1)), tuple, &types)
        .expect_err("negative index is out of range");

    assert_eq!(error.issue, "mir_type_tuple_index_out_of_bounds");
    assert_eq!(error.message, "tuple index -1 out of bounds for arity 2");
}

#[test]
fn tuple_index_projection_rejects_nonconstant_index() {
    let (types, tuple, _, _) = tuple_fixture();
    let error = tuple_index_projection(&MirOperand::Temp(MirTempId(0)), tuple, &types)
        .expect_err("runtime operand is not a tuple constant");

    assert_eq!(error.issue, "mir_type_tuple_index_not_constant");
    assert_eq!(
        error.message,
        "tuple subscript requires compile-time constant index"
    );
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
