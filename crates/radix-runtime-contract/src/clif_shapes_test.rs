use std::mem::{align_of, offset_of, size_of};

use super::{
    FaberClifLeafFault, FaberClifListCell, FaberClifListHeader, FaberClifMatrixHeader,
    FaberClifPackedByteListHeader, FaberClifRawSlice, FaberClifRecordField, FaberClifRecordHeader,
    FaberClifReplyAggregate, FaberClifReplyField, FaberClifReplyRecord, FaberClifReplyValue,
    FaberClifTextHandle, FaberRtV1ArrayHeader,
};

#[test]
fn clif_shapes_have_expected_64_bit_layout() {
    assert_eq!(size_of::<FaberClifRawSlice>(), 16);
    assert_eq!(size_of::<FaberClifTextHandle>(), 8);
    assert_eq!(size_of::<FaberClifReplyValue>(), 16);
    assert_eq!(size_of::<FaberClifReplyAggregate>(), 16);
    assert_eq!(size_of::<FaberClifReplyField>(), 24);
    assert_eq!(size_of::<FaberClifReplyRecord>(), 16);
    assert_eq!(size_of::<FaberClifLeafFault>(), 40);
    assert_eq!(size_of::<FaberClifRecordField>(), 24);
    assert_eq!(size_of::<FaberClifRecordHeader>(), 24);

    assert_eq!(align_of::<FaberClifRawSlice>(), 8);
    assert_eq!(align_of::<FaberClifTextHandle>(), 8);
    assert_eq!(align_of::<FaberClifReplyValue>(), 8);
    assert_eq!(align_of::<FaberClifReplyAggregate>(), 8);
    assert_eq!(align_of::<FaberClifReplyField>(), 8);
    assert_eq!(align_of::<FaberClifReplyRecord>(), 8);
    assert_eq!(align_of::<FaberClifLeafFault>(), 8);
    assert_eq!(align_of::<FaberClifRecordField>(), 8);
    assert_eq!(align_of::<FaberClifRecordHeader>(), 8);

    assert_eq!(offset_of!(FaberClifRawSlice, ptr), 0);
    assert_eq!(offset_of!(FaberClifRawSlice, len), 8);
    assert_eq!(offset_of!(FaberClifTextHandle, ptr), 0);
    assert_eq!(offset_of!(FaberClifReplyValue, tag), 0);
    assert_eq!(offset_of!(FaberClifReplyValue, bits), 8);
    assert_eq!(offset_of!(FaberClifReplyAggregate, len), 0);
    assert_eq!(offset_of!(FaberClifReplyAggregate, values), 8);
    assert_eq!(offset_of!(FaberClifReplyField, key), 0);
    assert_eq!(offset_of!(FaberClifReplyField, value), 8);
    assert_eq!(offset_of!(FaberClifReplyRecord, len), 0);
    assert_eq!(offset_of!(FaberClifReplyRecord, fields), 8);
    assert_eq!(offset_of!(FaberClifLeafFault, code), 0);
    assert_eq!(offset_of!(FaberClifLeafFault, kind), 8);
    assert_eq!(offset_of!(FaberClifLeafFault, path), 24);
    assert_eq!(offset_of!(FaberClifRecordField, name), 0);
    assert_eq!(offset_of!(FaberClifRecordField, tag), 8);
    assert_eq!(offset_of!(FaberClifRecordField, initialized), 12);
    assert_eq!(offset_of!(FaberClifRecordField, bits), 16);
    assert_eq!(offset_of!(FaberClifRecordHeader, fields), 0);
    assert_eq!(offset_of!(FaberClifRecordHeader, len), 8);
    assert_eq!(offset_of!(FaberClifRecordHeader, capacity), 16);
}

#[test]
fn clif_list_shapes_have_expected_64_bit_layout() {
    assert_eq!(size_of::<FaberClifListCell>(), 16);
    assert_eq!(align_of::<FaberClifListCell>(), 8);
    assert_eq!(offset_of!(FaberClifListCell, tag), 0);
    assert_eq!(offset_of!(FaberClifListCell, _pad), 4);
    assert_eq!(offset_of!(FaberClifListCell, bits), 8);
    assert_eq!(size_of::<FaberClifListHeader>(), 48);
    assert_eq!(align_of::<FaberClifListHeader>(), 8);
    assert_eq!(offset_of!(FaberClifListHeader, items), 0);
    assert_eq!(offset_of!(FaberClifListHeader, len), 8);
    assert_eq!(offset_of!(FaberClifListHeader, capacity), 16);
    assert_eq!(offset_of!(FaberClifListHeader, wide_storage), 24);
    assert_eq!(offset_of!(FaberClifListHeader, wide_len), 32);
    assert_eq!(offset_of!(FaberClifListHeader, wide_capacity), 40);
    assert_eq!(size_of::<FaberRtV1ArrayHeader>(), 16);
    assert_eq!(align_of::<FaberRtV1ArrayHeader>(), 8);
    assert_eq!(offset_of!(FaberRtV1ArrayHeader, elem_tag), 0);
    assert_eq!(offset_of!(FaberRtV1ArrayHeader, _pad), 4);
    assert_eq!(offset_of!(FaberRtV1ArrayHeader, list), 8);
    assert_eq!(size_of::<FaberClifPackedByteListHeader>(), 24);
    assert_eq!(align_of::<FaberClifPackedByteListHeader>(), 8);
    assert_eq!(offset_of!(FaberClifPackedByteListHeader, items), 0);
    assert_eq!(offset_of!(FaberClifPackedByteListHeader, len), 8);
    assert_eq!(offset_of!(FaberClifPackedByteListHeader, capacity), 16);
}

#[test]
fn matrix_header_matches_runtime_matrix_layout() {
    assert_eq!(size_of::<FaberClifMatrixHeader>(), 40);
    assert_eq!(align_of::<FaberClifMatrixHeader>(), 8);
    assert_eq!(offset_of!(FaberClifMatrixHeader, element_tag), 0);
    assert_eq!(offset_of!(FaberClifMatrixHeader, rows), 4);
    assert_eq!(offset_of!(FaberClifMatrixHeader, columns), 8);
    assert_eq!(offset_of!(FaberClifMatrixHeader, cells), 16);
    assert_eq!(offset_of!(FaberClifMatrixHeader, len), 24);
    assert_eq!(offset_of!(FaberClifMatrixHeader, capacity), 32);
}
