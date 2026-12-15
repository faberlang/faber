//! Verify the zero-copy text/ASCII byte-view catalog rows and family lookup.

use super::{
    IntrinsicId, IntrinsicMirKind, IntrinsicReceiver, IntrinsicReturnKind, is_allocating_intrinsic,
    is_mutating_receiver, lookup_method, lookup_method_for_type_id,
};
use radix_types::{IndexExpr, Primitive, Type, TypeTable};

#[test]
fn text_bytes_view_catalog_rows_are_nonmutating_infallible_and_nonallocating() {
    let key = IntrinsicId::TextBytes.canonical_key();
    for family in [IntrinsicReceiver::String, IntrinsicReceiver::Ascii] {
        let row = lookup_method(family, key, 0).expect("text family method");
        assert_eq!(row.receiver, family);
        assert_eq!(row.id(), Some(IntrinsicId::TextBytes));
        assert_eq!(row.mir_kind, IntrinsicMirKind::TextBytesView);
        assert_eq!(row.return_kind, IntrinsicReturnKind::TextBytesView);
        assert!(!row.failable);
        assert!(!is_mutating_receiver(row));
        assert!(!is_allocating_intrinsic(row));
        assert!(lookup_method(family, key, 1).is_none());
    }
    assert!(lookup_method(IntrinsicReceiver::List, key, 0).is_none());

    let slice_row = lookup_method(IntrinsicReceiver::List, "sectio", 1)
        .expect("list byte slice view row remains distinct");
    assert_eq!(slice_row.mir_kind, IntrinsicMirKind::ByteSliceView);
    assert_ne!(slice_row.id(), Some(IntrinsicId::TextBytes));
}

#[test]
fn text_bytes_view_type_id_lookup_prefers_ascii_row_and_serves_bounded_forms() {
    let mut types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);
    let ascii_ty = types.primitive(Primitive::Ascii);
    let cap = types.intern_index(IndexExpr::Literal(8));
    let bounded_string_ty = types.intern(Type::BoundedString { capacity: cap });
    let bounded_ascii_ty = types.bounded_ascii(cap);
    let key = IntrinsicId::TextBytes.canonical_key();

    let string_row = lookup_method_for_type_id(string_ty, &types, key, 0)
        .expect("unbounded string resolves text bytes view");
    assert_eq!(string_row.receiver, IntrinsicReceiver::String);
    assert_eq!(string_row.mir_kind, IntrinsicMirKind::TextBytesView);

    let bounded_string_row = lookup_method_for_type_id(bounded_string_ty, &types, key, 0)
        .expect("bounded string resolves through String family");
    assert_eq!(bounded_string_row.receiver, IntrinsicReceiver::String);
    assert_eq!(bounded_string_row.mir_kind, IntrinsicMirKind::TextBytesView);

    let ascii_row = lookup_method_for_type_id(ascii_ty, &types, key, 0)
        .expect("unbounded ascii resolves its own Ascii row before String fallback");
    assert_eq!(ascii_row.receiver, IntrinsicReceiver::Ascii);
    assert_eq!(ascii_row.mir_kind, IntrinsicMirKind::TextBytesView);

    let bounded_ascii_row = lookup_method_for_type_id(bounded_ascii_ty, &types, key, 0)
        .expect("bounded ascii resolves through Ascii row before String fallback");
    assert_eq!(bounded_ascii_row.receiver, IntrinsicReceiver::Ascii);
    assert_eq!(bounded_ascii_row.mir_kind, IntrinsicMirKind::TextBytesView);
}
