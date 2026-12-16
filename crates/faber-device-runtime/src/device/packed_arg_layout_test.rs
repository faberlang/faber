//! The shared chunk-ABI layout the pointer cast in
//! [`execute_native_chunk`](super::execute_native_chunk) relies on: sizes,
//! alignment and field offsets of the host's `PackedArg` against the
//! emitted-body side's `PackedArgRepr`, plus the element-width convention
//! both sides of the cast read the launch signature with.

use radix_device_cpu::native::{NativeSignature, PackedArg};
use radix_mir_clif::kernel::abi::PackedArgRepr;
use std::mem::{align_of, offset_of, size_of};

/// The chunk ABI is one shared layout: `execute_native_chunk` hands the
/// call's `PackedArg` rows to the entry as `PackedArgRepr` rows through a
/// pointer cast, so the two shapes must agree field for field. Pinning them
/// here (against `radix-mir-clif`'s own `abi_test`, which fixes the repr at
/// size 32, align 8) is what makes the cast safe.
#[test]
fn packed_arg_and_repr_share_one_layout() {
    assert_eq!(size_of::<PackedArg>(), size_of::<PackedArgRepr>());
    assert_eq!(align_of::<PackedArg>(), align_of::<PackedArgRepr>());
    assert_eq!(offset_of!(PackedArg, read), offset_of!(PackedArgRepr, read));
    assert_eq!(
        offset_of!(PackedArg, scratch),
        offset_of!(PackedArgRepr, scratch)
    );
    assert_eq!(offset_of!(PackedArg, len), offset_of!(PackedArgRepr, len));
    assert_eq!(
        offset_of!(PackedArg, element),
        offset_of!(PackedArgRepr, element)
    );
}

/// The element-width convention both sides of the cast rely on: a
/// descriptor carries its write width and 0 for read-only, and
/// `native_element_width` reads the same signature the same way — the
/// agreement `execute_native_chunk` asserts in debug builds.
#[test]
fn descriptor_element_widths_match_the_signature_reader() {
    assert_eq!(PackedArg::read_only(&[0u8; 3]).element, 0);
    assert!(!PackedArg::read_only(&[0u8; 3]).is_target());
    let mut scratch = [0u8; 8];
    let target = PackedArg::target(&[0u8; 8], &mut scratch, 4)
        .expect("8 B is a whole number of 4 B elements");
    assert_eq!(target.element, 4);
    assert!(target.is_target());
    let signature = NativeSignature {
        element_of: vec![None, Some(4)],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    assert_eq!(super::native_element_width(&signature, 0), 0);
    assert_eq!(super::native_element_width(&signature, 1), 4);
    assert_eq!(super::native_element_width(&signature, 9), 0);
}
