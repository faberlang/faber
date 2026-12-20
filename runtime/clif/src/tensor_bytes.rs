//! Direct dense `u32` and `f32` tensor byte serialization for CLIF executables.

use radix_runtime_contract::trap::TrapKind;

use crate::tensor::{Cells, host};
use crate::{Arena, List, exit_trap};

/// Encode a dense `u32` or `f32` tensor's logical cells directly into an exact-sized
/// `list<b8>`, skipping intermediate value vectors, typed lists, and tagged byte vectors.
///
/// Flags follow `LIST_ENCODE_BYTES` (bit 0 big-endian, bit 2 float).
///
/// # Safety
///
/// `arena` is live and `handle` names a registered dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_to_bytes(
    arena: *const Arena,
    handle: i64,
    width: i32,
    flags: i32,
) -> *mut List {
    if width != 4 || flags & !(1 | 4) != 0 {
        exit_trap("invalid dense tensor byte encoding", TrapKind::ProgramLogic);
    }
    let big_endian = flags & 1 != 0;
    let is_float = flags & 4 != 0;
    // SAFETY: live arena; the handle names a registry tensor.
    let arena_ref = unsafe { &*arena };
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_none() && tensor.is_contiguous() {
        let cells = tensor.cells.borrow();
        let encoded = match (is_float, &*cells) {
            (false, Cells::U32(values, _)) => Some(crate::list::list_from_u32_bytes(
                arena_ref,
                values.as_slice(),
                big_endian,
            )),
            (true, Cells::F32(values, _)) => Some(crate::list::list_from_f32_bytes(
                arena_ref,
                values.as_slice(),
                big_endian,
            )),
            _ => None,
        };
        if let Some(result) = encoded {
            return result.unwrap_or_else(|| {
                exit_trap("tensor byte list size overflow", TrapKind::ProgramLogic)
            });
        }
    }
    let len = tensor.logical_len();
    crate::list::list_from_four_byte_words(
        arena_ref,
        len,
        big_endian,
        (0..len).map(|logical| {
            let bits = tensor.load_cell(logical).cast_unsigned();
            if is_float {
                crate::numeric::f32_bits_from_carrier(bits)
            } else {
                u32::try_from(bits & u64::from(u32::MAX)).unwrap_or_default()
            }
        }),
    )
    .unwrap_or_else(|| exit_trap("tensor byte list size overflow", TrapKind::ProgramLogic))
}
