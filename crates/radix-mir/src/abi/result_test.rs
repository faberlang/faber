//! Focused checks for the kernel result layout and its presence carrier.

use super::*;
use crate::MirType;
use crate::MirValidationContext;
use radix_types::{DefId, NumericWidth, Primitive, Type, TypeId};

fn scalar_ty(id: u32) -> MirType {
    MirType::semantic(TypeId(id))
}

#[test]
fn an_unconditional_result_has_no_presence_carrier() {
    let layout = MirKernelResultLayout::scalar(scalar_ty(3));
    assert_eq!(layout.value_ty, scalar_ty(3));
    assert_eq!(layout.presence, None);
    assert!(!layout.is_optional());
}

#[test]
fn an_optional_grid_reduce_result_derives_presence_from_the_source_extent() {
    let layout = MirKernelResultLayout::optional(scalar_ty(7), ResultPresence::SourceExtent);
    assert_eq!(layout.value_ty, scalar_ty(7));
    assert_eq!(layout.presence, Some(ResultPresence::SourceExtent));
    assert!(layout.is_optional());
}

#[test]
fn a_device_presence_cell_is_a_distinct_carrier() {
    let layout = MirKernelResultLayout::optional(scalar_ty(0), ResultPresence::DeviceCell);
    assert_ne!(layout.presence, Some(ResultPresence::SourceExtent));
    assert_eq!(ResultPresence::SourceExtent.spelling(), "source-extent");
    assert_eq!(ResultPresence::DeviceCell.spelling(), "device-cell");
}

#[test]
fn an_optional_result_type_is_recognized_through_option_and_union() {
    let mut types = TypeTable::new();
    let number = types.sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::I32);
    let none = types.primitive(radix_types::Primitive::None);
    let option = types.option(number);
    let union = types.intern(radix_types::Type::Union(vec![number, none]));
    let plain = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    assert!(is_optional_result(&types, option));
    assert!(!is_optional_result(&types, number));
    assert!(is_optional_result(&types, union));
    assert!(!is_optional_result(&types, plain));
}

#[test]
fn an_optional_scalar_result_layout_derives_presence_from_the_source_extent() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::I32);
    let none = types.primitive(radix_types::Primitive::None);
    let optional = types.intern(radix_types::Type::Union(vec![index, none]));
    let validation = MirValidationContext::new(&types);
    let layout = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::Max,
        1,
        MirType::semantic(optional),
        &validation,
    )
    .expect("an optional i32 result is an admitted scalar layout")
    .expect("a scalar result has a layout");
    assert_eq!(layout.value_ty, MirType::semantic(index));
    assert_eq!(layout.presence, Some(ResultPresence::SourceExtent));
}

#[test]
fn an_optional_float_result_layout_derives_presence_from_the_source_extent() {
    let mut types = TypeTable::new();
    let value = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let none = types.primitive(radix_types::Primitive::None);
    let optional = types.intern(radix_types::Type::Union(vec![value, none]));
    let validation = MirValidationContext::new(&types);
    let layout = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::Max,
        1,
        MirType::semantic(optional),
        &validation,
    )
    .expect("an optional f32 result is an admitted scalar layout")
    .expect("a scalar result has a layout");
    assert_eq!(layout.value_ty, MirType::semantic(value));
    assert_eq!(layout.presence, Some(ResultPresence::SourceExtent));
}

#[test]
fn a_plain_scalar_result_still_has_no_presence_carrier_when_derived() {
    let mut types = TypeTable::new();
    let value = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let validation = MirValidationContext::new(&types);
    let layout = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::Max,
        1,
        MirType::semantic(value),
        &validation,
    )
    .expect("a plain scalar is admitted")
    .expect("a scalar result has a layout");
    assert_eq!(
        layout,
        MirKernelResultLayout::scalar(MirType::semantic(value))
    );
}

#[test]
fn a_boolean_quantifier_result_is_a_scalar_layout() {
    let mut types = TypeTable::new();
    let value = types.primitive(Primitive::Bool);
    let validation = MirValidationContext::new(&types);
    for op in [crate::MirReduceOp::All, crate::MirReduceOp::Any] {
        let layout =
            MirKernelResultLayout::for_result_type(op, 1, MirType::semantic(value), &validation)
                .unwrap_or_else(|error| panic!("{op:?}: {error:?}"))
                .unwrap_or_else(|| panic!("{op:?}: a bool result has a layout"));
        assert_eq!(
            layout,
            MirKernelResultLayout::scalar(MirType::semantic(value)),
            "{op:?}"
        );
    }
}

#[test]
fn an_optional_result_payload_that_is_not_a_scalar_is_refused_by_name() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let cells = types.intern(radix_types::Type::Tensor(element, shape));
    let optional = types.option(cells);
    assert_eq!(types.nullable_inner(optional), Some(cells));
    let validation = MirValidationContext::new(&types);
    let error = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::Max,
        1,
        MirType::semantic(optional),
        &validation,
    )
    .expect_err("an optional tensor has no scalar presence carrier");
    assert_eq!(error.issue, "mir_optional_result_not_scalar");
}

#[test]
fn a_non_scalar_result_has_no_kernel_result_layout() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let cells = types.intern(radix_types::Type::Tensor(element, shape));
    let validation = MirValidationContext::new(&types);
    assert_eq!(
        MirKernelResultLayout::for_result_type(
            crate::MirReduceOp::Max,
            1,
            MirType::semantic(cells),
            &validation
        ),
        Ok(None)
    );
}

#[test]
fn a_rank_r_arg_reduction_tuple_of_identical_integers_gets_a_tuple_shape() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let index_alias = types.intern(Type::Alias(DefId(1), index));
    let tuple = types.intern(Type::Tuple(vec![index_alias, index_alias, index_alias]));
    let tuple_alias = types.intern(Type::Alias(DefId(2), tuple));
    let none = types.primitive(Primitive::None);
    let optional = types.intern(Type::Union(vec![tuple_alias, none]));
    let validation = MirValidationContext::new(&types);
    let layout = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::ArgMax,
        3,
        MirType::semantic(optional),
        &validation,
    )
    .expect("a rank-3 arg reduction's tuple result is classified")
    .expect("a tuple result has a layout");
    assert_eq!(layout.value_ty, MirType::semantic(index));
    assert_eq!(layout.shape, MirKernelResultShape::Tuple { arity: 3 });
    assert_eq!(layout.presence, Some(ResultPresence::SourceExtent));
    assert!(layout.is_optional());
}

#[test]
fn a_tuple_of_the_wrong_arity_keeps_the_not_scalar_refusal() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let none = types.primitive(Primitive::None);
    let tuple = types.intern(Type::Tuple(vec![index, index]));
    let optional = types.intern(Type::Union(vec![tuple, none]));
    let validation = MirValidationContext::new(&types);
    let error = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::ArgMax,
        3,
        MirType::semantic(optional),
        &validation,
    )
    .expect_err("a 2-coordinate tuple is not a rank-3 arg reduction's result");
    assert_eq!(error.issue, ERR_OPTIONAL_RESULT_NOT_SCALAR);
}

#[test]
fn a_tuple_of_mixed_element_types_keeps_the_not_scalar_refusal() {
    let mut types = TypeTable::new();
    let signed = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let unsigned = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let none = types.primitive(Primitive::None);
    let tuple = types.intern(Type::Tuple(vec![signed, unsigned]));
    let optional = types.intern(Type::Union(vec![tuple, none]));
    let validation = MirValidationContext::new(&types);
    let error = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::ArgMin,
        2,
        MirType::semantic(optional),
        &validation,
    )
    .expect_err("a mixed tuple has no one shared element type");
    assert_eq!(error.issue, ERR_OPTIONAL_RESULT_NOT_SCALAR);
}

#[test]
fn a_non_arg_reduction_keeps_the_scalar_rule_for_a_tuple_payload() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let none = types.primitive(Primitive::None);
    let tuple = types.intern(Type::Tuple(vec![index, index]));
    let optional = types.intern(Type::Union(vec![tuple, none]));
    let validation = MirValidationContext::new(&types);
    let error = MirKernelResultLayout::for_result_type(
        crate::MirReduceOp::Max,
        2,
        MirType::semantic(optional),
        &validation,
    )
    .expect_err("a max reduction's tuple payload has no scalar presence cell");
    assert_eq!(error.issue, ERR_OPTIONAL_RESULT_NOT_SCALAR);
}
