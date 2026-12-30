//! Shared byte-materialization helpers for [`super`] (`sermo`).

use super::{
    CONVERSATIONS, Fault, LeafErrorKind, clear_fault, drain_generator, list_elements,
    record_invalid_argument, slot,
};
use crate::arena::{Arena, ArenaBuf, ArenaPointer, out_of_memory};
use crate::packed_byte_list::{PackedByteList, packed_bytes, packed_new_from};
use crate::text::{text_bytes, text_str};
use crate::values::Present;
use crate::{TAG_BITS, TAG_CHAR, TAG_LIST, TAG_OPT, TAG_PACKED_BYTES, TAG_TEXT, TAG_UNIT};

/// Whether `handle` holds a single-turn text/char handler reply (keeps UTF-8 conversion).
pub(super) fn single_text_handler(handle: i64) -> bool {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot(&mut table, handle).is_some_and(|open| {
        !open.generator && matches!(open.handler_reply, Some((TAG_TEXT | TAG_CHAR, _)))
    })
}

/// Unwrap nested `TAG_OPT` boxes; returns `None` for `nihil` (null pointer).
fn unwrap_opt(mut tag: i32, mut bits: i64) -> Option<(i32, i64)> {
    while tag == TAG_OPT {
        let present = unsafe { (bits as *const Present).as_ref() }?;
        tag = present.tag;
        bits = present.bits;
    }
    Some((tag, bits))
}

/// Validate generator items and return their exact materialized byte length.
fn validated_generator_byte_len(handle: i64, items: &[(i32, i64)]) -> Result<usize, ()> {
    let mut total = 0usize;
    for &(raw_tag, raw_bits) in items {
        let Some((tag, bits)) = unwrap_opt(raw_tag, raw_bits) else {
            record_invalid_argument(handle);
            return Err(());
        };
        let len = match tag {
            TAG_PACKED_BYTES => unsafe { packed_bytes(bits as *const PackedByteList) }.len(),
            TAG_TEXT | TAG_CHAR => text_str(unsafe { text_bytes(bits as *const u8) }).len(),
            TAG_BITS if u8::try_from(bits).is_ok() => 1,
            _ => {
                record_invalid_argument(handle);
                return Err(());
            }
        };
        total = total.checked_add(len).unwrap_or_else(|| out_of_memory());
    }
    Ok(total)
}

/// Copy validated generator items into `sink` without intermediate heap copies.
fn write_generator_bytes(items: &[(i32, i64)], mut sink: impl FnMut(&[u8])) {
    for &(raw_tag, raw_bits) in items {
        let Some((tag, bits)) = unwrap_opt(raw_tag, raw_bits) else {
            unreachable!("validated by validated_generator_byte_len");
        };
        match tag {
            TAG_PACKED_BYTES => sink(unsafe { packed_bytes(bits as *const PackedByteList) }),
            TAG_TEXT | TAG_CHAR => {
                sink(text_str(unsafe { text_bytes(bits as *const u8) }).as_bytes())
            }
            TAG_BITS => sink(&[bits as u8]),
            _ => unreachable!("validated by validated_generator_byte_len"),
        }
    }
}

/// Drain a generator conversation into a contiguous byte buffer, recording faults on mismatch.
pub(super) fn drain_generator_bytes(
    arena: *const Arena,
    handle: i64,
) -> Option<Result<Vec<u8>, ()>> {
    let drained = drain_generator(arena, handle)?;
    let Ok(items) = drained else {
        return Some(Err(()));
    };
    let Ok(total) = validated_generator_byte_len(handle, &items) else {
        return Some(Err(()));
    };
    let mut bytes = Vec::with_capacity(total);
    write_generator_bytes(&items, |chunk| bytes.extend_from_slice(chunk));
    clear_fault(handle);
    Some(Ok(bytes))
}

/// Drain a generator conversation directly into an exact-sized [`PackedByteList`].
pub(super) fn drain_generator_packed_bytes(
    arena: *const Arena,
    handle: i64,
) -> Option<Result<*mut PackedByteList, ()>> {
    let drained = drain_generator(arena, handle)?;
    let Ok(items) = drained else {
        return Some(Err(()));
    };
    let Ok(total) = validated_generator_byte_len(handle, &items) else {
        return Some(Err(()));
    };
    let mut out = ArenaBuf::<u8>::with_capacity(arena, total);
    write_generator_bytes(&items, |chunk| out.extend_from_slice(arena, chunk));
    clear_fault(handle);
    Some(Ok(arena.put(PackedByteList { items: out })))
}

/// Copy `Reply::Strs` parts directly into an exact-sized [`PackedByteList`] without `concat()`.
pub(super) fn packed_from_strs(arena: *const Arena, parts: &[String]) -> *mut PackedByteList {
    let total = parts.iter().fold(0usize, |acc, part| {
        acc.checked_add(part.len())
            .unwrap_or_else(|| out_of_memory())
    });
    let mut out = ArenaBuf::<u8>::with_capacity(arena, total);
    for part in parts {
        out.extend_from_slice(arena, part.as_bytes());
    }
    arena.put(PackedByteList { items: out })
}

#[cfg(test)]
pub(crate) fn set_test_strs_reply(handle: i64, parts: Vec<String>) {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle) {
        open.conversation.served = Some(Ok(super::Reply::Strs(parts)));
    }
}

/// Materialize a single-turn handler reply directly into a [`PackedByteList`].
pub(super) fn materialize_handler_packed_bytes(
    arena: *const Arena,
    handle: i64,
) -> Option<Result<*mut PackedByteList, ()>> {
    let handler_state = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let open = slot(&mut table, handle)?;
        if let Some(message) = open.handler_error.clone() {
            open.fault = Some(Fault::closed(LeafErrorKind::Unavailable, &message));
            return Some(Err(()));
        }
        open.handler_reply
    };
    let (tag, bits) = handler_state?;
    match tag {
        TAG_UNIT => {
            clear_fault(handle);
            Some(Ok(packed_new_from(arena, &[])))
        }
        TAG_PACKED_BYTES => {
            clear_fault(handle);
            let bytes = unsafe { packed_bytes(bits as *const PackedByteList) };
            Some(Ok(packed_new_from(arena, bytes)))
        }
        TAG_LIST => {
            let items = list_elements(bits);
            let mut out = crate::arena::ArenaBuf::<u8>::with_capacity(arena, items.len());
            for &(item_tag, item_bits) in items {
                let Some(byte) = (if item_tag == TAG_BITS {
                    u8::try_from(item_bits).ok()
                } else {
                    None
                }) else {
                    record_invalid_argument(handle);
                    return Some(Err(()));
                };
                out.push(arena, byte);
            }
            clear_fault(handle);
            Some(Ok(arena.put(PackedByteList { items: out })))
        }
        TAG_BITS => {
            let Ok(byte) = u8::try_from(bits) else {
                record_invalid_argument(handle);
                return Some(Err(()));
            };
            clear_fault(handle);
            Some(Ok(packed_new_from(arena, &[byte])))
        }
        _ => {
            record_invalid_argument(handle);
            Some(Err(()))
        }
    }
}
