//! Companion unit tests for `borrow/views.rs`: view-method classification and
//! byte-list carrier recognition.

use super::BorrowChecker;
use super::views::is_byte_list;
use crate::{Primitive, Type, TypeTable};
use radix_types::BitsWidth;

#[test]
fn view_methods_exclude_materialization_and_detect_byte_lists() {
    assert!(BorrowChecker::is_view_method("sectio"));
    assert!(BorrowChecker::is_view_method("reshape"));
    assert!(BorrowChecker::is_view_method("transpose"));
    assert!(!BorrowChecker::is_view_method("materialize"));

    let mut types = TypeTable::new();
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    let b16 = types.intern(Type::Bits(BitsWidth::B16));
    let byte_array = types.intern(Type::Array(b8));
    let u16_array = types.intern(Type::Array(b16));
    let octeti = types.intern(Type::Primitive(Primitive::Octeti));

    assert!(is_byte_list(&types, byte_array));
    assert!(is_byte_list(&types, octeti));
    assert!(!is_byte_list(&types, u16_array));
}
