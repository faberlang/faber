//! Private packed local `list<b8>` carrier for the #241 CLIF fast path (Epic #225).
//!
//! Layout is a 24-byte `#[repr(C)]` [`ArenaBuf<u8>`] header with 1 byte per
//! capacity slot, zero per-element tags, and zero `wide_storage` header. The
//! public list ABI ([`crate::List`] / `FaberClifListHeader`) is unchanged and
//! continues to serve every local not admitted by `PackedByteListAnalysis`.

use crate::arena::{Arena, ArenaBuf, ArenaPointer};
use crate::index_out_of_bounds;

/// Private 24-byte header for a proven non-escaping local `list<b8>`.
#[repr(C)]
pub struct PackedByteList {
    pub(crate) items: ArenaBuf<u8>,
}

// Pin the layout that `radix-mir-clif` reads and writes inline on 64-bit hosts.
const _: () = {
    assert!(std::mem::size_of::<PackedByteList>() == 24);
    assert!(std::mem::align_of::<PackedByteList>() == 8);
    assert!(std::mem::offset_of!(PackedByteList, items) == 0);
    assert!(std::mem::offset_of!(ArenaBuf<u8>, items) == 0);
    assert!(std::mem::offset_of!(ArenaBuf<u8>, length) == 8);
    assert!(std::mem::offset_of!(ArenaBuf<u8>, capacity) == 16);
};

/// Allocate an empty packed byte list (0 element bytes until the first push).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_packed_byte_list_new(arena: *const Arena) -> *mut PackedByteList {
    arena.put(PackedByteList {
        items: ArenaBuf::new(),
    })
}

/// Append one byte to a packed byte list, growing geometrically inside `arena`.
///
/// Generated code handles the `length < capacity` fast path inline and calls
/// this helper only on the cold growth edge.
///
/// # Safety
///
/// `list` must be a live handle returned by `__faber_clif_v1_packed_byte_list_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_push(
    arena: *const Arena,
    list: *mut PackedByteList,
    byte: u8,
) {
    unsafe { &mut *list }.items.push(arena, byte);
}

/// Read the byte at `index` zero-extended to `i64`; out-of-range indices trap
/// identically to `__faber_clif_v1_list_get`.
///
/// # Safety
///
/// `list` must be a live handle returned by `__faber_clif_v1_packed_byte_list_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_byte_list_get(
    _arena: *const Arena,
    list: *const PackedByteList,
    index: i64,
) -> i64 {
    let list = unsafe { &*list };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some(byte) => i64::from(byte),
        None => index_out_of_bounds(index),
    }
}

#[cfg(test)]
#[path = "packed_byte_list_test.rs"]
mod packed_byte_list_test;
