//! Focused checks for the kernel result layout and its presence carrier.

use super::*;
use crate::MirType;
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
