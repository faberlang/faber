//! Fixed-width wide integer (`signed[65..=65535]` / `unsigned[65..=65535]`) and wide
//! raw-bits (`bits[65..=65535]`) runtime helpers for CLIF executables.
//!
//! Live wide values are carried inline in caller-owned Cranelift stack slots of
//! `8 + ceil(bits / 64) * 8` bytes (`WideLimbsHeader` followed inline by little-endian
//! `u64` limbs). All local/intermediate operations, mutable-parameter write-backs, and
//! function returns (`sret`) write directly into caller-owned stack slots with zero arena
//! allocation and zero `Magnus` dynamic bignum fallback.
//!
//! Lists, tuples, records, maps, and sets store wide elements/fields/entries directly
//! in aggregate-owned contiguous `wide_storage` buffers (overwriting existing wide slots
//! in place with zero arena allocation). Optional and union cells (`Present`) store
//! fixed-count wide limbs inline inside the `Present` allocation itself (`__faber_clif_v1_opt_some_wide`).
//! Standalone arena boxing (`__faber_clif_v1_wide_limbs_box`) is reserved for the host
//! `EntryMode::InProcessValue` output cell and cross-boundary raw payloads, sharing the
//! identical self-describing `WideLimbsHeader + [u64; limb_count]` layout so every reader
//! handles stack, aggregate, optional-owned, and boxed pointers identically.

use std::cmp::Ordering;
use std::sync::atomic::Ordering as AtomicOrdering;

use crate::arena::{Arena, ArenaBuf};
use crate::magnus::{Magnus, Radix};
use crate::numeric::{PARSE_STATUS, join_wide, return_wide};
use crate::text::{text_bytes, text_new, text_str};
use crate::wide_limbs_core::{self as core_limbs, BitwiseOp, PowError, ShiftError};
use crate::{exact_trap, exit_trap};
use radix_runtime_contract::trap::{TrapKind, text as trap_text};

/// Header preceding `limb_count` inline little-endian `u64` limbs in stack or boxed storage.
#[repr(C)]
#[derive(Clone, Copy)]
struct WideLimbsHeader {
    bits: u16,
    signed: u8,
    is_bits: u8,
    limb_count: u32,
}

const HEADER_SIZE: usize = std::mem::size_of::<WideLimbsHeader>();
const HEADER_ALIGN: usize = 8;

const _: () = assert!(HEADER_SIZE == std::mem::size_of::<u64>());

/// Number of `u64` words occupied by one aggregate-owned wide slot (`header + limbs`).
pub(crate) const fn wide_slot_words(bits: u16) -> usize {
    1 + core_limbs::limb_count(bits)
}

/// Number of `u64` words occupied by the initialized wide slot at `handle`.
///
/// # Safety
///
/// `handle` must be null or point to an initialized `WideLimbsHeader`.
pub(crate) unsafe fn wide_handle_words(handle: *const u8) -> usize {
    if handle.is_null() {
        return 0;
    }
    let header = unsafe { *handle.cast::<WideLimbsHeader>() };
    1 + (header.limb_count as usize)
}

/// Overwrite an existing aggregate-owned wide slot in place when its capacity fits `dst_bits`.
/// Returns `true` when updated in place with zero arena allocation.
///
/// # Safety
///
/// `dst` and `src` must be null or point to initialized `WideLimbsHeader` slots.
pub(crate) unsafe fn try_overwrite_in_place(dst: *mut u8, src: *const u8, dst_bits: u16) -> bool {
    if dst.is_null() || src.is_null() {
        return false;
    }
    if std::ptr::eq(dst.cast_const(), src) {
        return true;
    }
    let dst_header = unsafe { *dst.cast::<WideLimbsHeader>() };
    let (src_header, src_limbs) = unsafe { header_and_limbs(src) };
    let copy_bits = if dst_bits == 0 {
        src_header.bits.max(1)
    } else {
        dst_bits
    };
    let needed = core_limbs::limb_count(copy_bits);
    if (dst_header.limb_count as usize) < needed {
        return false;
    }
    let mut copied = core_limbs::LimbBuf::try_zeroed(needed)
        .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
    if src_header.bits == copy_bits {
        let len = needed.min(src_limbs.len());
        copied[..len].copy_from_slice(&src_limbs[..len]);
    } else {
        let src_signed = src_header.signed != 0 && src_header.is_bits == 0;
        core_limbs::extend_into(src_limbs, src_header.bits, src_signed, &mut copied);
    }
    unsafe {
        write_wide_slot(
            dst,
            copy_bits,
            src_header.signed != 0,
            src_header.is_bits != 0,
            &copied,
        );
    }
    true
}

unsafe fn copy_wide_limbs_buf(
    src: *const u8,
    dst_bits: u16,
) -> (u16, bool, bool, core_limbs::LimbBuf) {
    if src.is_null() {
        let bits = dst_bits.max(1);
        let count = core_limbs::limb_count(bits);
        let buf = core_limbs::LimbBuf::try_zeroed(count)
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
        (bits, false, false, buf)
    } else {
        let (src_header, src_limbs) = unsafe { header_and_limbs(src) };
        let bits = if dst_bits == 0 {
            src_header.bits.max(1)
        } else {
            dst_bits
        };
        let count = core_limbs::limb_count(bits);
        let mut buf = core_limbs::LimbBuf::try_zeroed(count)
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
        if src_header.bits == bits {
            let len = count.min(src_limbs.len());
            buf[..len].copy_from_slice(&src_limbs[..len]);
        } else {
            let src_signed = src_header.signed != 0 && src_header.is_bits == 0;
            core_limbs::extend_into(src_limbs, src_header.bits, src_signed, &mut buf);
        }
        (bits, src_header.signed != 0, src_header.is_bits != 0, buf)
    }
}

/// Allocate a single `Present` cell with its fixed-count wide limbs stored inline
/// immediately following the `Present` header (one arena allocation, zero separate
/// wide-box allocation).
///
/// # Safety
///
/// `arena` must be live and `src` must be null or point to an initialized
/// `WideLimbsHeader` slot.
pub(crate) unsafe fn alloc_present_wide(
    arena: *const Arena,
    tag: i32,
    src: *const u8,
    dst_bits: u16,
) -> *const crate::values::Present {
    let (copy_bits, signed, is_bits, copied) = unsafe { copy_wide_limbs_buf(src, dst_bits) };
    let header_bytes = std::mem::size_of::<crate::values::Present>();
    let wide_bytes = wide_slot_words(copy_bits) * std::mem::size_of::<u64>();
    let total_bytes = header_bytes + wide_bytes;
    let align = std::mem::align_of::<crate::values::Present>().max(HEADER_ALIGN);
    let base = unsafe { (&*arena).alloc_raw(total_bytes, align) };
    let inline_slot = unsafe { base.add(header_bytes) };
    unsafe {
        write_wide_slot(inline_slot, copy_bits, signed, is_bits, &copied);
        base.cast::<crate::values::Present>()
            .write(crate::values::Present {
                tag,
                bits: inline_slot as i64,
            });
    }
    base.cast::<crate::values::Present>()
}

/// Append a fixed-count wide slot directly into an aggregate's own `wide_storage` buffer.
///
/// Copies `src` to a stack `LimbBuf` before reserving so self-aliasing writes remain sound
/// even when `storage` grows. Returns the newly written slot pointer and an optional
/// `(old_base, old_end, new_base)` tuple when `storage` relocated.
///
/// # Safety
///
/// `arena` must be live and `src` must be null or point to an initialized `WideLimbsHeader` slot.
pub(crate) unsafe fn append_to_storage(
    arena: *const Arena,
    storage: &mut ArenaBuf<u64>,
    src: *const u8,
    dst_bits: u16,
) -> (*mut u8, Option<(usize, usize, usize)>) {
    let (copy_bits, signed, is_bits, copied) = unsafe { copy_wide_limbs_buf(src, dst_bits) };

    let words = wide_slot_words(copy_bits);
    let start_word = storage.len();
    let old_base = storage.as_ptr() as usize;
    let old_len_bytes = start_word * std::mem::size_of::<u64>();
    storage.resize(arena, start_word + words, 0);
    let new_base = storage.as_ptr() as usize;
    // SAFETY: `storage` now has `start_word + words` initialized `u64` elements.
    let slot_ptr = unsafe { storage.as_mut_ptr().add(start_word).cast::<u8>() };
    unsafe { write_wide_slot(slot_ptr, copy_bits, signed, is_bits, &copied) };
    let rebased = if old_len_bytes > 0 && old_base != new_base {
        Some((old_base, old_base + old_len_bytes, new_base))
    } else {
        None
    };
    (slot_ptr, rebased)
}

/// Rebase a wide pointer inside an aggregate cell when its owning `wide_storage` grew.
pub(crate) fn rebase_wide_ptr(bits: &mut i64, rebase: (usize, usize, usize)) {
    let (old_base, old_end, new_base) = rebase;
    let addr = *bits as usize;
    if addr >= old_base && addr < old_end {
        *bits = (new_base + (addr - old_base)) as i64;
    }
}

/// Write a fixed-width wide value directly into a caller-owned `out` buffer
/// (typically a Cranelift stack slot of `8 + ceil(bits / 64) * 8` bytes) with zero
/// arena allocation.
///
/// # Safety
///
/// `out` must point to at least `HEADER_SIZE + limb_count(bits) * 8` writable,
/// 8-byte aligned bytes.
unsafe fn write_wide_slot(out: *mut u8, bits: u16, signed: bool, is_bits: bool, limbs: &[u64]) {
    unsafe { write_wide_slot_extended(out, bits, signed, is_bits, limbs, false) }
}

/// Write low words followed by the requested extension to a writable wide slot.
///
/// # Safety
/// `out` must point to a writable, aligned slot for `bits`.
unsafe fn write_wide_slot_extended(
    out: *mut u8,
    bits: u16,
    signed: bool,
    is_bits: bool,
    limbs: &[u64],
    negative: bool,
) {
    let count = core_limbs::limb_count(bits);
    let header = WideLimbsHeader {
        bits,
        signed: u8::from(signed),
        is_bits: u8::from(is_bits),
        limb_count: u32::try_from(count).unwrap_or(0),
    };
    unsafe {
        out.cast::<WideLimbsHeader>().write(header);
        let payload = out.add(HEADER_SIZE).cast::<u64>();
        for index in 0..count {
            let word = limbs
                .get(index)
                .copied()
                .unwrap_or(if negative { u64::MAX } else { 0 });
            payload.add(index).write(word);
        }
        let slice = std::slice::from_raw_parts_mut(payload, count);
        core_limbs::mask_in_place(slice, bits);
    }
}

/// Write a scalar's low words and extension directly into the destination slot.
/// WHY: Constructing a `LimbBuf` reserves the maximum static width even for two words.
///
/// # Safety
/// `out` must be a writable, aligned slot for `bits`.
unsafe fn write_scalar_slot(
    out: *mut u8,
    bits: u16,
    signed: bool,
    is_bits: bool,
    low: u64,
    high: u64,
    fill: u64,
) {
    let count = core_limbs::limb_count(bits);
    if count <= 2 {
        unsafe { write_wide_slot(out, bits, signed, is_bits, &[low, high]) };
        return;
    }
    let header = WideLimbsHeader {
        bits,
        signed: u8::from(signed),
        is_bits: u8::from(is_bits),
        limb_count: u32::try_from(count).unwrap_or(0),
    };
    unsafe {
        out.cast::<WideLimbsHeader>().write(header);
        let payload = out.add(HEADER_SIZE).cast::<u64>();
        payload.write(low);
        payload.add(1).write(high);
        for index in 2..count {
            payload.add(index).write(fill);
        }
        *payload.add(count - 1) &= core_limbs::top_limb_mask(bits);
    }
}

/// Read header and inline limb slice from either a stack-slot or arena-boxed wide value.
///
/// # Safety
///
/// `handle` must point to an initialized `WideLimbsHeader` followed by `limb_count` `u64`s.
unsafe fn header_and_limbs<'a>(handle: *const u8) -> (WideLimbsHeader, &'a [u64]) {
    let header = unsafe { *handle.cast::<WideLimbsHeader>() };
    let count = header.limb_count as usize;
    let payload = unsafe { handle.add(HEADER_SIZE).cast::<u64>() };
    let limbs = unsafe { std::slice::from_raw_parts(payload, count) };
    (header, limbs)
}

/// Write a `bits[W]` wide slot (`signed = false, is_bits = true`) into `out`.
///
/// # Safety
///
/// `out` must point to a writable stack or buffer slot large enough for `wide_slot_words(bits)` `u64`s.
pub(crate) unsafe fn write_wide_bits_slot(out: *mut u8, bits: u16, limbs: &[u64]) {
    unsafe { write_wide_slot(out, bits, false, true, limbs) }
}

/// Read `(bits, limbs)` from an initialized wide-bits slot.
///
/// # Safety
///
/// `handle` must point to an initialized `WideLimbsHeader` followed by `limb_count` `u64`s.
pub(crate) unsafe fn read_wide_bits_limbs<'a>(handle: *const u8) -> (u16, &'a [u64]) {
    let (header, limbs) = unsafe { header_and_limbs(handle) };
    (header.bits, limbs)
}

/// Convert a live wide-limbs value to its exact `Magnus` mathematical value (`inf` interop only).
///
/// # Safety
///
/// `handle` must point to an initialized wide-limbs value.
pub(crate) unsafe fn to_magnus(handle: *const u8) -> Magnus {
    let (header, limbs) = unsafe { header_and_limbs(handle) };
    if header.is_bits != 0 || header.signed == 0 {
        core_limbs::limbs_to_magnus_unsigned(limbs, header.bits)
    } else {
        core_limbs::limbs_to_magnus_signed(limbs, header.bits)
    }
}

/// Display a wide-limbs value: decimal for integers, zero-padded `0x…` hex for bits.
///
/// # Safety
///
/// `handle` must point to an initialized wide-limbs value.
pub(crate) unsafe fn text(handle: *const u8) -> String {
    let (header, limbs) = unsafe { header_and_limbs(handle) };
    if header.is_bits != 0 {
        core_limbs::bits_format_hex(limbs, header.bits)
    } else {
        core_limbs::limbs_format_decimal(limbs, header.bits, header.signed != 0)
    }
}

/// Whole-value ordering of two wide-limbs values.
///
/// # Safety
///
/// Both pointers must point to initialized wide-limbs values.
pub(crate) unsafe fn order(left: *const u8, right: *const u8) -> Ordering {
    let (lh, ll) = unsafe { header_and_limbs(left) };
    let (rh, rl) = unsafe { header_and_limbs(right) };
    if lh.is_bits != 0 && rh.is_bits != 0 && lh.bits == rh.bits {
        return core_limbs::bits_cmp(ll, rl, lh.bits);
    }
    core_limbs::limbs_cmp_int(ll, lh.bits, lh.signed != 0, rl, rh.bits, rh.signed != 0)
}

/// Whole-value equality of two wide-limbs values.
///
/// # Safety
///
/// Both pointers must point to initialized wide-limbs values.
pub(crate) unsafe fn equal(left: *const u8, right: *const u8) -> bool {
    unsafe { order(left, right) }.is_eq()
}

fn trap_with_text(
    rendered: &str,
    is_negative: bool,
    suffix: *const u8,
    length: i64,
    unsigned_slot: bool,
) -> ! {
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if suffix.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let mut message = format!("{rendered}{}", String::from_utf8_lossy(bytes));
    if is_negative && unsigned_slot {
        message.push_str(trap_text::UNSIGNED_SLOT_NEGATIVE);
    }
    exit_trap(&message, TrapKind::ProgramLogic)
}

fn width_bits(bits: i32) -> u16 {
    u16::try_from(bits).unwrap_or(128).max(1)
}

fn floor_div_i128(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let q = a.checked_div(b)?;
    let r = a.checked_rem(b)?;
    if r != 0 && ((a < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

fn floor_rem_i128(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let r = a.checked_rem(b).unwrap_or(0);
    if r != 0 && ((r < 0) != (b < 0)) {
        r.checked_add(b)
    } else {
        Some(r)
    }
}

/// Box a stack-carried wide value into the arena at an escape boundary (dynamic cell,
/// aggregate container, closure capture, or host value-entry output).
///
/// # Safety
///
/// `arena` must be a live arena and `src` must be null or point to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_box(
    arena: *const Arena,
    src: *const u8,
) -> *const u8 {
    if src.is_null() {
        return std::ptr::null();
    }
    let (header, limbs) = unsafe { header_and_limbs(src) };
    let count = core_limbs::limb_count(header.bits);
    let total_bytes = HEADER_SIZE + count * std::mem::size_of::<u64>();
    let raw = unsafe { &*arena }.alloc_raw(total_bytes, HEADER_ALIGN);
    unsafe {
        write_wide_slot(
            raw,
            header.bits,
            header.signed != 0,
            header.is_bits != 0,
            limbs,
        );
    }
    raw.cast_const()
}

/// Copy a fixed-width wide value into a destination stack slot (value-copy semantics on
/// local assignment, zero arena allocation).
///
/// # Safety
///
/// `dst` must point to a writable stack slot for `dst_bits`; `src` must be null or point
/// to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_copy(
    _arena: *const Arena,
    dst: *mut u8,
    src: *const u8,
    dst_bits: i32,
) {
    if dst.is_null() || src.is_null() || std::ptr::eq(dst.cast_const(), src) {
        return;
    }
    let dst_bits = width_bits(dst_bits);
    // Read the header first and move the payload before writing the header. The
    // slots may overlap in either direction.
    let header = unsafe { *src.cast::<WideLimbsHeader>() };
    let copy_bits = header.bits.min(dst_bits);
    let count = core_limbs::limb_count(copy_bits);
    if count <= 2 {
        let payload = unsafe { src.add(HEADER_SIZE).cast::<u64>() };
        let low = unsafe { payload.read() };
        let high = if count == 2 {
            unsafe { payload.add(1).read() }
        } else {
            0
        };
        unsafe {
            write_wide_slot(
                dst,
                copy_bits,
                header.signed != 0,
                header.is_bits != 0,
                &[low, high],
            )
        };
        return;
    }
    unsafe { copy_wide_payload(dst, src, header, copy_bits, count) };
}

/// Move a multiword payload after saving its header, preserving overlapping slots.
#[inline(never)]
unsafe fn copy_wide_payload(
    dst: *mut u8,
    src: *const u8,
    header: WideLimbsHeader,
    copy_bits: u16,
    count: usize,
) {
    let copied_header = WideLimbsHeader {
        bits: copy_bits,
        signed: header.signed,
        is_bits: header.is_bits,
        limb_count: u32::try_from(count).unwrap_or(0),
    };
    unsafe {
        let payload = dst.add(HEADER_SIZE).cast::<u64>();
        std::ptr::copy(src.add(HEADER_SIZE).cast::<u64>(), payload, count);
        dst.cast::<WideLimbsHeader>().write(copied_header);
        *payload.add(count - 1) &= core_limbs::top_limb_mask(copy_bits);
    }
}

/// Construct a wide value from a signed `i64` directly into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_from_i64(
    _arena: *const Arena,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let bits = width_bits(bits);
    let fill = if is_bits == 0 && value < 0 {
        u64::MAX
    } else {
        0
    };
    unsafe {
        write_scalar_slot(
            out,
            bits,
            signed != 0,
            is_bits != 0,
            value.cast_unsigned(),
            fill,
            fill,
        )
    };
}

/// Construct a wide value from an unsigned `u64` directly into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_from_u64(
    _arena: *const Arena,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let bits = width_bits(bits);
    unsafe {
        write_scalar_slot(
            out,
            bits,
            signed != 0,
            is_bits != 0,
            value.cast_unsigned(),
            0,
            0,
        )
    };
}

/// Construct a wide value from a signed 128-bit `(low, high)` pair directly into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_from_i128(
    _arena: *const Arena,
    out: *mut u8,
    low: i64,
    high: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let bits = width_bits(bits);
    let fill = if is_bits == 0 && signed != 0 && high < 0 {
        u64::MAX
    } else {
        0
    };
    unsafe {
        write_scalar_slot(
            out,
            bits,
            signed != 0,
            is_bits != 0,
            low.cast_unsigned(),
            high.cast_unsigned(),
            fill,
        )
    };
}

/// Construct a wide value from canonical decimal digits (`MirConstant::Magnus`) directly
/// into stack slot `out` without allocating an arena object or `Magnus` bignum.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`; `ptr` must point to `len` UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_from_dec(
    _arena: *const Arena,
    out: *mut u8,
    ptr: *const u8,
    len: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let bits = width_bits(bits);
    let len = usize::try_from(len).unwrap_or(0);
    let bytes = if ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    };
    let Ok(text) = std::str::from_utf8(bytes) else {
        exact_trap("invalid wide integer decimal constant");
    };
    let Some(limbs) = core_limbs::limbs_parse_decimal_wrapping(text, bits) else {
        exact_trap("invalid wide integer decimal constant");
    };
    unsafe { write_wide_slot(out, bits, signed != 0, is_bits != 0, &limbs) };
}

/// Convert an `inf` handle into a fixed-width wide integer in stack slot `out` under `policy`
/// (`0` = trapping, `1` = wrapping, `2` = saturating). When `policy == 0` and `trap_len == 0`,
/// sets `PARSE_STATUS = 1` and zeroes `out` for explicit failable conversion recovery.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`; `handle` must be a live `inf` handle;
/// `trap_ptr` must be null or point to `trap_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_from_inf(
    _arena: *const Arena,
    out: *mut u8,
    handle: *const u8,
    bits: i32,
    signed: i32,
    policy: i32,
    trap_ptr: *const u8,
    trap_len: i64,
) {
    let bits = width_bits(bits);
    let is_signed = signed != 0;
    let value = unsafe { crate::inf::magnus(handle) };
    match policy {
        1 => {
            let wrapped = core_limbs::wrap_magnus_to_width(value, bits, is_signed);
            let limbs = core_limbs::limbs_from_magnus_wrapping(&wrapped, bits);
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, bits, is_signed, false, &limbs) };
        }
        2 => {
            let clamped = core_limbs::clamp_magnus_to_width(value, bits, is_signed);
            let limbs = core_limbs::limbs_from_magnus_wrapping(&clamped, bits);
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, bits, is_signed, false, &limbs) };
        }
        _ => {
            let fits = if is_signed {
                core_limbs::magnus_fits_signed(value, bits)
            } else {
                core_limbs::magnus_fits_unsigned(value, bits)
            };
            if fits {
                let limbs = core_limbs::limbs_from_magnus_wrapping(value, bits);
                PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
                unsafe { write_wide_slot(out, bits, is_signed, false, &limbs) };
            } else if trap_len > 0 {
                let rendered = value.to_string_radix(Radix::Dec);
                trap_with_text(
                    &rendered,
                    value.is_negative(),
                    trap_ptr,
                    trap_len,
                    !is_signed,
                )
            } else {
                PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
                unsafe { write_wide_slot(out, bits, is_signed, false, &[]) };
            }
        }
    }
}

/// Convert a wide-limbs value into an arena-allocated `inf` (`Magnus`) handle.
///
/// # Safety
///
/// `arena` must be a live arena and `handle` must point to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_to_inf(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    let value = unsafe { to_magnus(handle) };
    crate::inf::make_pooled(arena, value)
}

// Keep each width class in a separate frame, including the maximum-width fallback.
macro_rules! dispatch_wide_words {
    ($count:expr, $func:ident, $($arg:expr),* $(,)?) => {{
        match $count {
            0..=4 => unsafe { $func::<4>($($arg),*) },
            5..=8 => unsafe { $func::<8>($($arg),*) },
            9..=16 => unsafe { $func::<16>($($arg),*) },
            17..=32 => unsafe { $func::<32>($($arg),*) },
            33..=64 => unsafe { $func::<64>($($arg),*) },
            65..=128 => unsafe { $func::<128>($($arg),*) },
            129..=256 => unsafe { $func::<256>($($arg),*) },
            257..=512 => unsafe { $func::<512>($($arg),*) },
            _ => unsafe { $func::<1024>($($arg),*) },
        }
    }};
}

/// Exact integer binary operation on two wide-limbs operands, writing the `(dst_bits, dst_signed)`
/// result directly into stack slot `out` using native `i128`/`u128` fast paths and fixed-count
/// `[u64]` limb arithmetic (zero arena allocation, zero `Magnus` fallback).
///
/// `op`: `0=Add, 1=Sub, 2=Mul, 3=Div, 4=Mod, 5=BitAnd, 6=BitOr, 7=BitXor, 8=Shl, 9=Shr, 10=Power`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `dst_bits`; `lhs` and `rhs` must point to
/// initialized wide values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_binop(
    _arena: *const Arena,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    let dst_bits = width_bits(dst_bits);
    let dst_signed = dst_signed != 0;
    let (lh, ll) = unsafe { header_and_limbs(lhs) };
    let (rh, rl) = unsafe { header_and_limbs(rhs) };
    let l_signed = lh.signed != 0 && lh.is_bits == 0;
    let r_signed = rh.signed != 0 && rh.is_bits == 0;

    if dst_bits <= 128
        && unsafe {
            try_native_binop(
                out, op, ll, lh.bits, l_signed, rl, rh.bits, r_signed, dst_bits, dst_signed,
            )
        }
    {
        return;
    }

    if matches!(op, 0..=2) {
        unsafe {
            wide_add_sub_mul(
                out, op, ll, lh.bits, l_signed, rl, rh.bits, r_signed, dst_bits, dst_signed,
            )
        };
        return;
    }
    if matches!(op, 3 | 4) {
        unsafe {
            wide_division(
                out,
                op == 4,
                ll,
                lh.bits,
                l_signed,
                rl,
                rh.bits,
                r_signed,
                dst_bits,
                dst_signed,
            )
        };
        return;
    }

    if matches!(op, 5..=10) {
        let words = if op == 10 {
            core_limbs::limb_count(dst_bits).max(core_limbs::limb_count(lh.bits))
        } else {
            core_limbs::limb_count(dst_bits)
        };
        dispatch_wide_words!(
            words,
            wide_remaining_scratch,
            out,
            op,
            ll,
            lh.bits,
            l_signed,
            rl,
            rh.bits,
            r_signed,
            dst_bits,
            dst_signed
        );
        return;
    }

    exact_trap("invalid wide integer operator");
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn wide_remaining_scratch<const WORDS: usize>(
    out: *mut u8,
    op: i32,
    ll: &[u64],
    l_bits: u16,
    l_signed: bool,
    rl: &[u64],
    r_bits: u16,
    r_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) {
    let count = core_limbs::limb_count(dst_bits);
    let mut scratch = [0_u64; WORDS];
    let result = &mut scratch[..count];
    match op {
        5..=7 => {
            let kind = match op {
                5 => BitwiseOp::And,
                6 => BitwiseOp::Or,
                _ => BitwiseOp::Xor,
            };
            core_limbs::limbs_int_bitwise_into(
                kind, ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, result,
            );
        }
        8 => {
            match core_limbs::limbs_int_shl_into(
                ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, result,
            ) {
                Ok(()) => (),
                Err(ShiftError::NegativeCount) => exact_trap(trap_text::NEGATIVE_SHIFT_COUNT),
                Err(ShiftError::Overflow) => exact_trap(trap_text::NUMERUS_OVERFLOW),
            }
            // Check the exact shift by reversing it before writing the destination.
            let mut back = [0_u64; WORDS];
            let back = &mut back[..count];
            core_limbs::limbs_int_shr_into(
                result, dst_bits, dst_signed, rl, r_bits, r_signed, dst_bits, back,
            )
            .unwrap_or_else(|_| exact_trap(trap_text::NEGATIVE_SHIFT_COUNT));
            if core_limbs::limbs_cmp_int(back, dst_bits, dst_signed, ll, l_bits, l_signed)
                != Ordering::Equal
            {
                exact_trap(trap_text::NUMERUS_OVERFLOW);
            }
        }
        9 => match core_limbs::limbs_int_shr_into(
            ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, result,
        ) {
            Ok(()) => (),
            Err(ShiftError::NegativeCount) => exact_trap(trap_text::NEGATIVE_SHIFT_COUNT),
            Err(ShiftError::Overflow) => exact_trap(trap_text::NUMERUS_OVERFLOW),
        },
        10 => match core_limbs::limbs_int_pow_into::<WORDS>(
            ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, dst_signed, result,
        ) {
            Ok(()) => (),
            Err(PowError::NegativeExponent) => exact_trap("negative exponent in integer power"),
            Err(PowError::Overflow) => exact_trap(trap_text::NUMERUS_OVERFLOW),
        },
        _ => exact_trap("invalid wide integer operator"),
    }
    unsafe { write_wide_slot(out, dst_bits, dst_signed, false, result) };
}

// Separate frames keep larger scratch classes off the common arithmetic paths.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn wide_add_sub_mul(
    out: *mut u8,
    op: i32,
    ll: &[u64],
    l_bits: u16,
    l_signed: bool,
    rl: &[u64],
    r_bits: u16,
    r_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) {
    macro_rules! run {
        ($words:literal) => {
            unsafe {
                wide_add_sub_mul_scratch::<$words>(
                    out, op, ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, dst_signed,
                )
            }
        };
    }
    match core_limbs::limb_count(dst_bits) {
        0..=4 => run!(4),
        5..=8 => run!(8),
        9..=16 => run!(16),
        17..=32 => run!(32),
        33..=64 => run!(64),
        65..=128 => run!(128),
        129..=256 => run!(256),
        257..=512 => run!(512),
        _ => run!(1024),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn wide_add_sub_mul_scratch<const WORDS: usize>(
    out: *mut u8,
    op: i32,
    ll: &[u64],
    l_bits: u16,
    l_signed: bool,
    rl: &[u64],
    r_bits: u16,
    r_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) {
    let mut scratch = [0_u64; WORDS];
    let result = &mut scratch[..core_limbs::limb_count(dst_bits)];
    match op {
        0 => {
            core_limbs::limbs_add_into(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, result)
        }
        1 => {
            core_limbs::limbs_sub_into(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, result)
        }
        2 => {
            core_limbs::limbs_mul_into(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits, result)
        }
        _ => exact_trap("invalid wide integer arithmetic operator"),
    }
    unsafe { write_wide_slot(out, dst_bits, dst_signed, false, result) };
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn try_native_binop(
    out: *mut u8,
    op: i32,
    ll: &[u64],
    l_bits: u16,
    l_signed: bool,
    rl: &[u64],
    r_bits: u16,
    r_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) -> bool {
    let raw = if dst_signed {
        let (Some(a), Some(b)) = (
            core_limbs::try_to_i128(ll, l_bits, l_signed),
            core_limbs::try_to_i128(rl, r_bits, r_signed),
        ) else {
            return false;
        };
        let result = match op {
            0 => a.checked_add(b),
            1 => a.checked_sub(b),
            2 => a.checked_mul(b),
            3 | 4 if b == 0 => exact_trap(trap_text::NUMERUS_DIVISION_FAILED),
            3 => floor_div_i128(a, b),
            4 => floor_rem_i128(a, b),
            5 => Some(a & b),
            6 => Some(a | b),
            7 => Some(a ^ b),
            _ => None,
        };
        let Some(result) = result else { return false };
        result.cast_unsigned()
    } else {
        let (Some(a), Some(b)) = (
            core_limbs::try_to_u128(ll, l_bits, l_signed),
            core_limbs::try_to_u128(rl, r_bits, r_signed),
        ) else {
            return false;
        };
        let result = match op {
            0 => a.checked_add(b),
            1 => a.checked_sub(b),
            2 => a.checked_mul(b),
            3 | 4 if b == 0 => exact_trap(trap_text::NUMERUS_DIVISION_FAILED),
            3 => Some(a / b),
            4 => Some(a % b),
            5 => Some(a & b),
            6 => Some(a | b),
            7 => Some(a ^ b),
            _ => None,
        };
        let Some(result) = result else { return false };
        result
    };
    // The destination is at most two words. write_wide_slot masks the final word.
    #[allow(clippy::cast_possible_truncation)]
    let words = [raw as u64, (raw >> 64) as u64];
    unsafe { write_wide_slot(out, dst_bits, dst_signed, false, &words) };
    true
}

// Keep division scratch separate from other operations. The result is consumed
// before the width-specific stack frame is released.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn wide_division(
    out: *mut u8,
    remainder: bool,
    ll: &[u64],
    l_bits: u16,
    l_signed: bool,
    rl: &[u64],
    r_bits: u16,
    r_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) {
    core_limbs::with_floor_division(
        ll,
        l_bits,
        l_signed,
        rl,
        r_bits,
        r_signed,
        dst_bits,
        remainder,
        |result, negative| unsafe {
            write_wide_slot_extended(out, dst_bits, dst_signed, false, result, negative)
        },
    )
    .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_DIVISION_FAILED));
}

// Raw bits and integer complements share the same width-bounded output storage.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn wide_simple_scratch<const WORDS: usize>(
    out: *mut u8,
    op: i32,
    lhs: &[u64],
    rhs: &[u64],
    bits: u16,
    signed: bool,
    raw_bits: bool,
    shift: u64,
    src_bits: u16,
    src_signed: bool,
) {
    let mut scratch = [0_u64; WORDS];
    let result = &mut scratch[..core_limbs::limb_count(bits)];
    match op {
        0..=2 => {
            let kind = match op {
                0 => BitwiseOp::And,
                1 => BitwiseOp::Or,
                _ => BitwiseOp::Xor,
            };
            core_limbs::limbs_int_bitwise_into(
                kind, lhs, bits, signed, rhs, bits, false, bits, result,
            );
        }
        3 => core_limbs::limbs_int_bitnot_into(lhs, src_bits, src_signed, bits, result),
        4 => core_limbs::bits_shl_into(lhs, shift, bits, result),
        5 => core_limbs::bits_shr_into(lhs, shift, bits, result),
        _ => exact_trap("invalid wide bits operator"),
    }
    unsafe { write_wide_slot(out, bits, signed, raw_bits, result) };
}

/// Exact integer unary operation (`0=Neg, 1=BitNot, 2=Abs, 3=Sign`) directly into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `dst_bits`; `operand` must point to an
/// initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_unop(
    _arena: *const Arena,
    out: *mut u8,
    op: i32,
    operand: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    let dst_bits = width_bits(dst_bits);
    let dst_signed = dst_signed != 0;
    let (oh, ol) = unsafe { header_and_limbs(operand) };
    let o_signed = oh.signed != 0 && oh.is_bits == 0;
    if op == 1 {
        dispatch_wide_words!(
            core_limbs::limb_count(dst_bits),
            wide_simple_scratch,
            out,
            3,
            ol,
            &[],
            dst_bits,
            dst_signed,
            false,
            0,
            oh.bits,
            o_signed
        );
        // The operand and destination widths can differ.
        return;
    }
    let result = match op {
        0 => core_limbs::limbs_int_neg(ol, oh.bits, o_signed, dst_bits),
        1 => core_limbs::limbs_int_bitnot(ol, oh.bits, o_signed, dst_bits),
        2 => core_limbs::limbs_int_abs(ol, oh.bits, o_signed, dst_bits),
        3 => core_limbs::limbs_int_sign(ol, oh.bits, o_signed, dst_bits),
        _ => exact_trap("invalid wide integer unary operator"),
    };
    unsafe { write_wide_slot(out, dst_bits, dst_signed, false, &result) };
}

/// Masked bitwise binary operation (`0=And, 1=Or, 2=Xor`) on two wide `bits[W]` values,
/// writing directly into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`; `lhs` and `rhs` must point to
/// initialized wide values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_bits_binop(
    _arena: *const Arena,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    bits: i32,
) {
    let bits = width_bits(bits);
    let (_, ll) = unsafe { header_and_limbs(lhs) };
    let (_, rl) = unsafe { header_and_limbs(rhs) };
    if !(0..=2).contains(&op) {
        exact_trap("invalid wide bits operator");
    }
    dispatch_wide_words!(
        core_limbs::limb_count(bits),
        wide_simple_scratch,
        out,
        op,
        ll,
        rl,
        bits,
        false,
        true,
        0,
        bits,
        false
    );
}

/// Masked bitwise complement (`¬x`) on a wide `bits[W]` value, writing into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`; `operand` must point to an initialized
/// wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_bits_not(
    _arena: *const Arena,
    out: *mut u8,
    operand: *const u8,
    bits: i32,
) {
    let bits = width_bits(bits);
    let (_, limbs) = unsafe { header_and_limbs(operand) };
    dispatch_wide_words!(
        core_limbs::limb_count(bits),
        wide_simple_scratch,
        out,
        3,
        limbs,
        &[],
        bits,
        false,
        true,
        0,
        bits,
        false
    );
}

/// Masked logical shift (`0=Shl, 1=Shr`) on a wide `bits[W]` value, writing into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `bits`; `operand` must point to an initialized
/// wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_bits_shift(
    _arena: *const Arena,
    out: *mut u8,
    op: i32,
    operand: *const u8,
    count_lo: i64,
    count_hi: i64,
    bits: i32,
) {
    let count = join_wide(count_lo, count_hi);
    if count < 0 {
        exact_trap(trap_text::NEGATIVE_SHIFT_COUNT);
    }
    let bits = width_bits(bits);
    let (_, limbs) = unsafe { header_and_limbs(operand) };
    let shift = u64::try_from(count).unwrap_or(u64::MAX);
    if !(0..=1).contains(&op) {
        exact_trap("invalid wide bits shift operator");
    }
    dispatch_wide_words!(
        core_limbs::limb_count(bits),
        wide_simple_scratch,
        out,
        op + 4,
        limbs,
        &[],
        bits,
        false,
        true,
        shift,
        bits,
        false
    );
}

/// Reinterpret fixed-width raw bits between `bits[W]`, `signed[W]`, and `unsigned[W]`
/// directly into stack slot `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `dst_bits`; `operand` must point to an
/// initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_reinterpret(
    _arena: *const Arena,
    out: *mut u8,
    operand: *const u8,
    dst_bits: i32,
    dst_signed: i32,
    dst_is_bits: i32,
) {
    let dst_bits = width_bits(dst_bits);
    let (_, limbs) = unsafe { header_and_limbs(operand) };
    let Some(copy) = core_limbs::LimbBuf::try_from_slice(limbs) else {
        exact_trap("wide integer width exceeds static limit");
    };
    unsafe { write_wide_slot(out, dst_bits, dst_signed != 0, dst_is_bits != 0, &copy) };
}

/// Enforce trapping (`0`), wrapping (`1`), or saturating (`2`) store into a wide destination
/// stack slot `out` directly on fixed-count `[u64]` limbs (zero arena allocation).
///
/// # Safety
///
/// `out` must point to a writable stack slot for `dst_bits`; `operand` must point to an
/// initialized wide value; `trap_ptr` must be null or point to `trap_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_store(
    _arena: *const Arena,
    out: *mut u8,
    operand: *const u8,
    dst_bits: i32,
    dst_signed: i32,
    policy: i32,
    trap_ptr: *const u8,
    trap_len: i64,
) {
    let dst_bits = width_bits(dst_bits);
    let is_signed = dst_signed != 0;
    let (oh, ol) = unsafe { header_and_limbs(operand) };
    let src_signed = oh.signed != 0 && oh.is_bits == 0;
    if dst_bits <= 128 {
        let fits =
            policy == 1 || core_limbs::fits_width(ol, oh.bits, src_signed, dst_bits, is_signed);
        if fits || policy == 2 {
            // Snapshot before writing so an overlapping destination cannot change the input.
            let mut words = [0; 2];
            if fits {
                core_limbs::extend_into(ol, oh.bits, src_signed, &mut words);
            } else {
                let negative = src_signed && core_limbs::is_negative_signed(ol, oh.bits);
                if negative && is_signed {
                    let sign = usize::from(dst_bits - 1);
                    words[sign / 64] = 1 << (sign % 64);
                } else if !negative {
                    words.fill(u64::MAX);
                    if is_signed {
                        let sign = usize::from(dst_bits - 1);
                        words[sign / 64] &= !(1 << (sign % 64));
                    }
                }
            }
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, dst_bits, is_signed, false, &words) };
            return;
        }
    }
    unsafe { wide_store_fallback(out, ol, oh, dst_bits, is_signed, policy, trap_ptr, trap_len) };
}

/// Keep maximum-width scratch out of the scalar store's stack frame.
#[inline(never)]
unsafe fn wide_store_fallback(
    out: *mut u8,
    ol: &[u64],
    oh: WideLimbsHeader,
    dst_bits: u16,
    is_signed: bool,
    policy: i32,
    trap_ptr: *const u8,
    trap_len: i64,
) {
    let src_signed = oh.signed != 0 && oh.is_bits == 0;
    match policy {
        1 => {
            let result = core_limbs::store_wrapping(ol, oh.bits, src_signed, dst_bits);
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, dst_bits, is_signed, false, &result) };
        }
        2 => {
            let result = core_limbs::store_saturating(ol, oh.bits, src_signed, dst_bits, is_signed);
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, dst_bits, is_signed, false, &result) };
        }
        _ => {
            if let Some(result) =
                core_limbs::store_trapping(ol, oh.bits, src_signed, dst_bits, is_signed)
            {
                PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
                unsafe { write_wide_slot(out, dst_bits, is_signed, false, &result) };
            } else if trap_len > 0 {
                let rendered = core_limbs::limbs_format_decimal(ol, oh.bits, src_signed);
                let is_neg = src_signed && core_limbs::is_negative_signed(ol, oh.bits);
                trap_with_text(&rendered, is_neg, trap_ptr, trap_len, !is_signed)
            } else {
                PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
                unsafe { write_wide_slot(out, dst_bits, is_signed, false, &[]) };
            }
        }
    }
}

/// Enforce trapping (`0`), wrapping (`1`), or saturating (`2`) store from a wide-limbs value
/// into a `<= 64`-bit integer range `[lo, hi]` directly on fixed-count limbs, returning
/// `(low: i64, high via WIDE_HI)`.
///
/// # Safety
///
/// `operand` must point to an initialized wide value; `trap_ptr` must be null or point to
/// `trap_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_to_narrow_store(
    _arena: *const Arena,
    operand: *const u8,
    lo_lo: i64,
    lo_hi: i64,
    hi_lo: i64,
    hi_hi: i64,
    policy: i32,
    trap_ptr: *const u8,
    trap_len: i64,
) -> i64 {
    let lo = join_wide(lo_lo, lo_hi);
    let hi = join_wide(hi_lo, hi_hi);
    let unsigned_slot = lo >= 0;
    let (oh, ol) = unsafe { header_and_limbs(operand) };
    let src_signed = oh.signed != 0 && oh.is_bits == 0;
    if let Some(result) = core_limbs::limbs_narrow_store(ol, oh.bits, src_signed, lo, hi, policy) {
        PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
        return_wide(result)
    } else if trap_len > 0 {
        let rendered = core_limbs::limbs_format_decimal(ol, oh.bits, src_signed);
        let is_neg = src_signed && core_limbs::is_negative_signed(ol, oh.bits);
        trap_with_text(&rendered, is_neg, trap_ptr, trap_len, unsigned_slot)
    } else {
        PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
        return_wide(0)
    }
}

/// Convert a wide list index to i64, returning failure independently of other calls.
///
/// # Safety
/// `operand` must point to an initialized wide value and `out` to a writable i64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_index(
    _arena: *const Arena,
    operand: *const u8,
    out: *mut i64,
) -> i32 {
    let (header, limbs) = unsafe { header_and_limbs(operand) };
    let signed = header.signed != 0 && header.is_bits == 0;
    match core_limbs::limbs_narrow_store(
        limbs,
        header.bits,
        signed,
        i64::MIN as i128,
        i64::MAX as i128,
        0,
    ) {
        Some(value) => {
            unsafe { out.write(value as i64) };
            0
        }
        None => 1,
    }
}

/// Failure to represent a wide integer as a natural shape extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideExtentError {
    /// A signed integer was negative.
    Negative,
    /// A nonnegative integer exceeded the `u64` extent carrier.
    Overflow,
    /// The wide value was a bits value rather than an integer.
    NotInteger,
}

/// Read a wide integer as an exact natural extent without changing runtime status.
///
/// # Safety
/// `operand` must point to an initialized wide value for the duration of this call.
pub unsafe fn wide_integer_extent(operand: *const u8) -> Result<u64, WideExtentError> {
    let (header, limbs) = unsafe { header_and_limbs(operand) };
    if header.is_bits != 0 {
        return Err(WideExtentError::NotInteger);
    }
    let signed = header.signed != 0;
    if signed && core_limbs::is_negative_signed(limbs, header.bits) {
        return Err(WideExtentError::Negative);
    }
    core_limbs::limbs_narrow_store(limbs, header.bits, signed, 0, i128::from(u64::MAX), 0)
        .and_then(|value| u64::try_from(value).ok())
        .ok_or(WideExtentError::Overflow)
}

/// Compare two wide-limbs values (`-1`, `0`, `1`).
///
/// # Safety
///
/// `lhs` and `rhs` must point to initialized wide values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_cmp(
    _arena: *const Arena,
    lhs: *const u8,
    rhs: *const u8,
) -> i32 {
    match unsafe { order(lhs, rhs) } {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

/// Render a wide-limbs value as arena-allocated text (decimal for ints, zero-padded hex for bits).
///
/// # Safety
///
/// `arena` must be a live arena and `handle` must point to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_text(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    let rendered = unsafe { text(handle) };
    text_new(arena, rendered.as_bytes())
}

/// Convert a wide-limbs integer to IEEE-754 float (`narrow`: `1` = f32, `0` = f64).
///
/// # Safety
///
/// `handle` must point to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_to_float(
    _arena: *const Arena,
    handle: *const u8,
    narrow: i32,
) -> f64 {
    let (oh, ol) = unsafe { header_and_limbs(handle) };
    let is_signed = oh.signed != 0 && oh.is_bits == 0;
    let f = core_limbs::limbs_to_f64(ol, oh.bits, is_signed);
    if narrow != 0 {
        f64::from(crate::numeric::f64_to_f32(f))
    } else {
        f
    }
}

/// Convert a finite float directly into stack slot `out`; non-finite or out-of-range sets
/// `PARSE_STATUS = 1` and zeroes `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `dst_bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_from_float(
    _arena: *const Arena,
    out: *mut u8,
    value: f64,
    mode: i32,
    dst_bits: i32,
    dst_signed: i32,
) {
    let dst_bits = width_bits(dst_bits);
    let is_signed = dst_signed != 0;
    if !value.is_finite() {
        PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
        unsafe { write_wide_slot(out, dst_bits, is_signed, false, &[]) };
        return;
    }
    let rounded = match mode {
        0 => value.floor(),
        1 => value.ceil(),
        2 => {
            let lower = value.floor();
            let fraction = value - lower;
            if fraction < 0.5 {
                lower
            } else if fraction > 0.5 || lower.rem_euclid(2.0) != 0.0 {
                lower + 1.0
            } else {
                lower
            }
        }
        _ => value.trunc(),
    };
    match core_limbs::limbs_from_f64(rounded, dst_bits, is_signed) {
        Some(limbs) => {
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, dst_bits, is_signed, false, &limbs) };
        }
        None => {
            PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, dst_bits, is_signed, false, &[]) };
        }
    }
}

/// Parse text into a wide-limbs integer in radix `2`/`8`/`10`/`16` directly into stack slot `out`;
/// invalid or out-of-range sets `PARSE_STATUS = 1` and zeroes `out`.
///
/// # Safety
///
/// `out` must point to a writable stack slot for `dst_bits`; `text` must be a live text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_parse(
    _arena: *const Arena,
    out: *mut u8,
    text: *const u8,
    radix: i32,
    dst_bits: i32,
    dst_signed: i32,
) {
    let raw = text_str(unsafe { text_bytes(text) });
    let trimmed = raw.trim();
    let radix = match radix {
        2 => Radix::Bin,
        8 => Radix::Oct,
        16 => Radix::Hex,
        _ => Radix::Dec,
    };
    let dst_bits = width_bits(dst_bits);
    let is_signed = dst_signed != 0;
    match core_limbs::limbs_parse_radix_buf(trimmed, radix, dst_bits, is_signed) {
        Some(limbs) => {
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, dst_bits, is_signed, false, &limbs) };
        }
        None => {
            PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
            unsafe { write_wide_slot(out, dst_bits, is_signed, false, &[]) };
        }
    }
}

/// Compare a wide-limbs integer directly against a binary64 float (`-1`, `0`, `1`; `2` for NaN).
///
/// # Safety
///
/// `handle` must point to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_cmp_float(
    _arena: *const Arena,
    handle: *const u8,
    float: f64,
) -> i32 {
    let (oh, ol) = unsafe { header_and_limbs(handle) };
    let is_signed = oh.signed != 0 && oh.is_bits == 0;
    match core_limbs::limbs_cmp_f64(ol, oh.bits, is_signed, float) {
        Some(Ordering::Less) => -1,
        Some(Ordering::Equal) => 0,
        Some(Ordering::Greater) => 1,
        None => 2,
    }
}

/// Format a wide-limbs integer through a validated format specification.
///
/// # Safety
///
/// `arena` must be a live arena, `handle` an initialized wide value, and `spec` a validated
/// format spec handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_wide_limbs_format(
    arena: *const Arena,
    handle: *const u8,
    spec: *const u8,
) -> *const u8 {
    let big = unsafe { to_magnus(handle) };
    unsafe { crate::format_rt::format_magnus_with_spec(arena, &big, spec) }
}

#[cfg(test)]
#[path = "wide_index_test.rs"]
mod wide_index_test;

#[cfg(test)]
#[path = "wide_conversion_test.rs"]
mod wide_conversion_test;

#[cfg(test)]
#[path = "wide_pow_test.rs"]
mod wide_pow_test;

#[cfg(test)]
#[path = "wide_binop_test.rs"]
mod wide_binop_test;
