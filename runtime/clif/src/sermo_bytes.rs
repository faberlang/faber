//! Shared byte-materialization helpers for [`super`] (`sermo`).

use super::{
    CONVERSATIONS, Fault, LeafErrorKind, Reply, clear_fault, drain_generator,
    leaf_reply_from_tagged, list_elements, record_invalid_argument, slot,
};
use crate::arena::{Arena, ArenaPointer};
use crate::packed_byte_list::{PackedByteList, packed_bytes, packed_new_from};
use crate::{TAG_BITS, TAG_CHAR, TAG_LIST, TAG_PACKED_BYTES, TAG_TEXT, TAG_UNIT};

/// Whether `handle` holds a single-turn text/char handler reply (keeps UTF-8 conversion).
pub(super) fn single_text_handler(handle: i64) -> bool {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot(&mut table, handle).is_some_and(|open| {
        !open.generator && matches!(open.handler_reply, Some((TAG_TEXT | TAG_CHAR, _)))
    })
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
    let mut bytes = Vec::new();
    for (tag, bits) in items {
        match leaf_reply_from_tagged(tag, bits) {
            Some(Reply::Bytes(chunk)) => bytes.extend_from_slice(&chunk),
            Some(Reply::Str(text)) => bytes.extend_from_slice(text.as_bytes()),
            Some(Reply::Strs(parts)) => {
                for part in parts {
                    bytes.extend_from_slice(part.as_bytes());
                }
            }
            _ if tag == TAG_PACKED_BYTES => {
                bytes.extend_from_slice(unsafe { packed_bytes(bits as *const PackedByteList) });
            }
            _ if tag == TAG_BITS => {
                let Ok(byte) = u8::try_from(bits) else {
                    record_invalid_argument(handle);
                    return Some(Err(()));
                };
                bytes.push(byte);
            }
            _ => {
                record_invalid_argument(handle);
                return Some(Err(()));
            }
        }
    }
    clear_fault(handle);
    Some(Ok(bytes))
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
