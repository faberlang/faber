//! Focused checks for the kernel result layout and its presence carrier.

use super::*;
use crate::MirType;
use crate::MirValidationContext;
use radix_types::TypeId;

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
    let number = types.sized_numeric(
        radix_types::Primitive::Numerus,
        radix_types::NumericWidth::I32,
    );
    let none = types.primitive(radix_types::Primitive::Nihil);
    let option = types.option(number);
    let union = types.intern(radix_types::Type::Union(vec![number, none]));
    let plain = types.sized_numeric(
        radix_types::Primitive::Fractus,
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
    let index = types.sized_numeric(
        radix_types::Primitive::Numerus,
        radix_types::NumericWidth::I32,
    );
    let none = types.primitive(radix_types::Primitive::Nihil);
    let optional = types.intern(radix_types::Type::Union(vec![index, none]));
    let validation = MirValidationContext::new(&types);
    let layout = MirKernelResultLayout::for_result_type(MirType::semantic(optional), &validation)
        .expect("an optional i32 result is an admitted scalar layout")
        .expect("a scalar result has a layout");
    assert_eq!(layout.value_ty, MirType::semantic(index));
    assert_eq!(layout.presence, Some(ResultPresence::SourceExtent));
}

#[test]
fn an_optional_float_result_layout_derives_presence_from_the_source_extent() {
    let mut types = TypeTable::new();
    let value = types.sized_numeric(
        radix_types::Primitive::Fractus,
        radix_types::NumericWidth::F32,
    );
    let none = types.primitive(radix_types::Primitive::Nihil);
    let optional = types.intern(radix_types::Type::Union(vec![value, none]));
    let validation = MirValidationContext::new(&types);
    let layout = MirKernelResultLayout::for_result_type(MirType::semantic(optional), &validation)
        .expect("an optional f32 result is an admitted scalar layout")
        .expect("a scalar result has a layout");
    assert_eq!(layout.value_ty, MirType::semantic(value));
    assert_eq!(layout.presence, Some(ResultPresence::SourceExtent));
}

#[test]
fn a_plain_scalar_result_still_has_no_presence_carrier_when_derived() {
    let mut types = TypeTable::new();
    let value = types.sized_numeric(
        radix_types::Primitive::Fractus,
        radix_types::NumericWidth::F32,
    );
    let validation = MirValidationContext::new(&types);
    let layout = MirKernelResultLayout::for_result_type(MirType::semantic(value), &validation)
        .expect("a plain scalar is admitted")
        .expect("a scalar result has a layout");
    assert_eq!(
        layout,
        MirKernelResultLayout::scalar(MirType::semantic(value))
    );
}

#[test]
fn an_optional_result_payload_that_is_not_a_scalar_is_refused_by_name() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(
        radix_types::Primitive::Fractus,
        radix_types::NumericWidth::F32,
    );
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let cells = types.intern(radix_types::Type::Tensor(element, shape));
    let optional = types.option(cells);
    assert_eq!(types.nullable_inner(optional), Some(cells));
    let validation = MirValidationContext::new(&types);
    let error = MirKernelResultLayout::for_result_type(MirType::semantic(optional), &validation)
        .expect_err("an optional tensor has no scalar presence carrier");
    assert_eq!(error.issue, "mir_optional_result_not_scalar");
}

#[test]
fn a_non_scalar_result_has_no_kernel_result_layout() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(
        radix_types::Primitive::Fractus,
        radix_types::NumericWidth::F32,
    );
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let cells = types.intern(radix_types::Type::Tensor(element, shape));
    let validation = MirValidationContext::new(&types);
    assert_eq!(
        MirKernelResultLayout::for_result_type(MirType::semantic(cells), &validation),
        Ok(None)
    );
}
