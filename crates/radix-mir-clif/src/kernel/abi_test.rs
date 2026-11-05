//! Layout facts of the mirrored native-chunk ABI.

use super::PackedArgRepr;

/// The mirror keeps the frozen machine shape: one pointer, one pointer, one
/// length, one element width — 32 bytes on a 64-bit host.
#[test]
fn packed_arg_layout_is_frozen() {
    assert_eq!(std::mem::size_of::<PackedArgRepr>(), 32);
    assert_eq!(std::mem::align_of::<PackedArgRepr>(), 8);
}
