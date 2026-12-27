//! Tensor store ABI entry and narrow-failure reporting, extracted from
//! `tensor.rs` (file-size split, 2026-12-27).

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "semantic numeric conversions between raw tensor cell carriers and host indexes"
)]

use super::*;

/// Store an integer tensor under a new declared element width, checking every cell once at the
/// store: `(source handle, target element kind code, store-site suffix pointer, suffix length)
/// -> handle`. The source is read in logical order with its exact signedness, dense or packed;
/// the first cell outside the target width ends the run with `<value><suffix>`, worded as the
/// scalar store trap. The result owns fresh backing (dense for a native code, packed for a
/// `PACKED_KIND_BASE` code) and is registered under the source's root. The JIT bridge's tensor
/// store is the same contract.
///
/// # Safety
///
/// `arena` is the live arena, `handle` names a live registry tensor, and `suffix` points to
/// `length` readable bytes in the generated image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_store(
    arena: *const Arena,
    handle: i64,
    code: i64,
    suffix: *const u8,
    length: i64,
) -> i64 {
    let length = usize::try_from(length).unwrap_or(0);
    let bytes: &[u8] = if suffix.is_null() {
        &[]
    } else {
        // SAFETY: the generated caller owns the static suffix bytes for this call.
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let suffix = String::from_utf8_lossy(bytes).into_owned();
    let packed = packed_narrowing_of(code);
    let (low, high) = match packed {
        Some((_, _, low, high)) => (low, high),
        None => {
            let (_, low, high, _) = integer_narrowing_target(code);
            (low, high)
        }
    };
    let unsigned = low == 0;
    let (shape, exact) = {
        // SAFETY: live arena; the handle names a registry tensor.
        let host = unsafe { host(arena) };
        let mut exact = Vec::new();
        let shape = match host.slot(handle) {
            TensorSlot::Dense(source) => {
                let shape = clone_copy(&source.shape);
                for offset in 0..source.logical_len() {
                    let value = match exact_integer_cell(source, source.load_cell(offset)) {
                        Ok(value) => value,
                        Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
                    };
                    if !(low..=high).contains(&value) {
                        exit_trap(
                            &store_out_of_range(value, &suffix, unsigned),
                            TrapKind::ProgramLogic,
                        );
                    }
                    exact.push(value);
                }
                shape
            }
            TensorSlot::Packed(source) => {
                let shape = clone_copy(&source.shape);
                for offset in 0..source.logical_len() {
                    let Some(raw) = source.get(offset) else {
                        exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic);
                    };
                    let value = i128::from(raw);
                    if !(low..=high).contains(&value) {
                        exit_trap(
                            &store_out_of_range(value, &suffix, unsigned),
                            TrapKind::ProgramLogic,
                        );
                    }
                    exact.push(value);
                }
                shape
            }
        };
        (shape, exact)
    };
    let alloc = unsafe { allocator(arena) };
    let Some((bits, signed, _, _)) = packed else {
        let (target_kind, _, _, _) = integer_narrowing_target(code);
        let mut cells = RegionVec::with_capacity_in(exact.len(), alloc);
        cells.extend(exact.iter().map(|value| match target_kind {
            DenseKind::I32 => u64::from((*value as i32) as u32),
            DenseKind::I64 => (*value as i64) as u64,
            _ => *value as u64,
        }));
        let stored = Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        );
        // SAFETY: live arena; the source handle stays rooted across collection.
        return unsafe { register(arena, stored, &[handle]) };
    };
    let cells: Vec<i64> = exact.iter().map(|value| *value as i64).collect();
    let Some(stored) = packed_tensor_from_cells(alloc, &shape, bits, signed, &cells) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic);
    };
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register_packed(arena, stored, &[handle]) }
}

/// The store trap of one out-of-range cell: the exact value, the store-site suffix, and the
/// unsigned-slot note, as the scalar store trap words it.
fn store_out_of_range(value: i128, suffix: &str, unsigned: bool) -> String {
    if value < 0 && unsigned {
        let (site, overflow) = suffix
            .strip_suffix(" (integer overflow)")
            .map_or((suffix, ""), |site| (site, " (integer overflow)"));
        return format!(
            "{value}{site}{}{overflow}",
            trap_text::UNSIGNED_SLOT_NEGATIVE
        );
    }
    format!("{value}{suffix}")
}

/// The message of the latest checked integer narrowing's out-of-range cell: () -> text handle.
/// Read only on the failure path, as [`__faber_clif_v1_tensor_flat_failure`] is.
///
/// # Safety
///
/// `arena` is the live arena for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_narrow_failure(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    let message = unsafe { host(arena) }
        .narrow_failure
        .take()
        .unwrap_or_default();
    text_new(arena, message.as_bytes()) as i64
}

/// Keep a tensor for the rest of the run: its handle was stored in an aggregate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_pin(arena: *const Arena, handle: i64) {
    // SAFETY: live arena for the call.
    if !unsafe { host(arena) }.pin(handle) {
        exit_trap(trap_text::clif::TENSOR_HANDLE, TrapKind::ProgramLogic);
    }
}

/// Deliver pending device faults before a host effect. The object route has no
/// device session, so there is never queued work to deliver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_device_flush(_arena: *const Arena) {}

/// Finish the device session at program end. The object route has no session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_device_finish(_arena: *const Arena) {}

pub(super) fn trap_store_element_kind() -> ! {
    exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
}
