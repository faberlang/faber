//! Multi-word (`w1`–`w32` / `verba<magnitudo N>`) runtime values and conversions.
//!
//! Each live `wN` value is an arena-allocated `Words` struct holding its word
//! count (`1..=32`) and up to 32 `u32` words. Failable conversions (`list<b32>`,
//! `list<b8>`, `string ↦ wN via hex`) record status in `PARSE_STATUS` (`0` on
//! success, `1` on failure) and return null on failure so the caller's
//! recovery/trap/handler edge decides the outcome.

use super::{
    List, PARSE_STATUS, TAG_BITS, TAG_WORDS, exit_trap, list_new_from, list_ref, text_bytes,
    text_new,
};
use crate::arena::Arena;
use radix_runtime_contract::trap::TrapKind;
use std::sync::atomic::Ordering;

/// Arena-allocated multi-word bit container (`1 <= count <= 32`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Words {
    pub(crate) count: u8,
    pub(crate) words: [u32; 32],
}

pub(crate) fn alloc_words(arena: *const Arena, count: u8, words: [u32; 32]) -> *mut u8 {
    let raw =
        unsafe { &*arena }.alloc_raw(std::mem::size_of::<Words>(), std::mem::align_of::<Words>());
    unsafe { raw.cast::<Words>().write(Words { count, words }) };
    raw
}

pub(crate) unsafe fn words_ref<'a>(ptr: *const u8) -> &'a Words {
    unsafe { &*ptr.cast::<Words>() }
}

pub(crate) unsafe fn words_eq(left: *const u8, right: *const u8) -> bool {
    let a = unsafe { words_ref(left) };
    let b = unsafe { words_ref(right) };
    let n = a.count as usize;
    a.count == b.count && a.words[..n] == b.words[..n]
}

pub(crate) unsafe fn words_text(ptr: *const u8) -> String {
    let w = unsafe { words_ref(ptr) };
    let n = w.count as usize;
    let mut out = String::with_capacity(n * 8);
    for &word in &w.words[..n] {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

fn validate_count(count: i64) -> u8 {
    if !(1..=32).contains(&count) {
        exit_trap("words count out of 1..=32 range", TrapKind::ProgramLogic);
    }
    count as u8
}

/// Zero-initialized `wN` value.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_zero(arena: *const Arena, count: i64) -> *mut u8 {
    let count = validate_count(count);
    alloc_words(arena, count, [0u32; 32])
}

/// Whole-value equality for `wN`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_eq(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i8 {
    i8::from(unsafe { words_eq(left, right) })
}

/// Word-wise bitwise operation (`0` = and, `1` = or, `2` = xor, `3` = not).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_bitop(
    arena: *const Arena,
    op: i32,
    left: *const u8,
    right: *const u8,
) -> *mut u8 {
    let a = unsafe { words_ref(left) };
    let n = a.count as usize;
    let mut out = [0u32; 32];
    match op {
        0 => {
            let b = unsafe { words_ref(right) };
            for ((dst, &lhs), &rhs) in out.iter_mut().zip(&a.words).zip(&b.words).take(n) {
                *dst = lhs & rhs;
            }
        }
        1 => {
            let b = unsafe { words_ref(right) };
            for ((dst, &lhs), &rhs) in out.iter_mut().zip(&a.words).zip(&b.words).take(n) {
                *dst = lhs | rhs;
            }
        }
        2 => {
            let b = unsafe { words_ref(right) };
            for ((dst, &lhs), &rhs) in out.iter_mut().zip(&a.words).zip(&b.words).take(n) {
                *dst = lhs ^ rhs;
            }
        }
        3 => {
            for (dst, &lhs) in out.iter_mut().zip(&a.words).take(n) {
                *dst = !lhs;
            }
        }
        _ => exit_trap("invalid words bitop code", TrapKind::ProgramLogic),
    }
    alloc_words(arena, a.count, out)
}

/// Read word lane `index` as zero-extended `b32`, trapping if outside `0..count`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_get(
    _arena: *const Arena,
    words: *const u8,
    index: i64,
) -> i64 {
    let w = unsafe { words_ref(words) };
    if index < 0 || index >= i64::from(w.count) {
        exit_trap("word index out of bounds", TrapKind::ProgramLogic);
    }
    i64::from(w.words[index as usize])
}

/// Construct `w1` from the low 32 bits of `bits`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_from_u32(arena: *const Arena, bits: i64) -> *mut u8 {
    let mut out = [0u32; 32];
    out[0] = (bits as u64) as u32;
    alloc_words(arena, 1, out)
}

/// Extract the single 32-bit word of `w1` as zero-extended `i64`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_to_u32(_arena: *const Arena, words: *const u8) -> i64 {
    let w = unsafe { words_ref(words) };
    i64::from(w.words[0])
}

/// Construct `w2` from a 64-bit pattern in little-endian (`big_endian == 0`) or big-endian word order.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_from_u64(
    arena: *const Arena,
    bits: i64,
    big_endian: i8,
) -> *mut u8 {
    let raw = u64::from_ne_bytes(bits.to_ne_bytes());
    let lo = raw as u32;
    let hi = (raw >> 32) as u32;
    let mut out = [0u32; 32];
    if big_endian != 0 {
        out[0] = hi;
        out[1] = lo;
    } else {
        out[0] = lo;
        out[1] = hi;
    }
    alloc_words(arena, 2, out)
}

/// Extract a 64-bit pattern from `w2` in little-endian (`big_endian == 0`) or big-endian word order.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_to_u64(
    _arena: *const Arena,
    words: *const u8,
    big_endian: i8,
) -> i64 {
    let w = unsafe { words_ref(words) };
    let raw = if big_endian != 0 {
        (u64::from(w.words[0]) << 32) | u64::from(w.words[1])
    } else {
        u64::from(w.words[0]) | (u64::from(w.words[1]) << 32)
    };
    i64::from_ne_bytes(raw.to_ne_bytes())
}

const TAG_B32: i32 = TAG_BITS + 2;
const TAG_B8: i32 = TAG_BITS;

/// Convert `wN` to `list<b32>` / `list<b32, size N>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_to_b32_list(
    arena: *const Arena,
    words: *const u8,
) -> *mut List {
    let w = unsafe { words_ref(words) };
    let n = w.count as usize;
    let items: Vec<(i32, i64)> = w.words[..n]
        .iter()
        .map(|&word| (TAG_B32, i64::from(word)))
        .collect();
    list_new_from(arena, &items)
}

/// Convert `list<b32>` / `list<b32, size N>` to `wN`; sets `PARSE_STATUS` to 1 on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_from_b32_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
) -> *mut u8 {
    let count_u8 = validate_count(count);
    let n = count_u8 as usize;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != n {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let mut out = [0u32; 32];
    for (i, &(_, bits)) in items.iter().enumerate() {
        out[i] = (bits as u64) as u32;
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    alloc_words(arena, count_u8, out)
}

/// Convert `wN` to `list<b8>` / `list<b8, size 4 * N>` in little- or big-endian byte order per word.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_to_b8_list(
    arena: *const Arena,
    words: *const u8,
    big_endian: i8,
) -> *mut List {
    let w = unsafe { words_ref(words) };
    let n = w.count as usize;
    let mut items = Vec::with_capacity(n * 4);
    for &word in &w.words[..n] {
        let bytes = if big_endian != 0 {
            word.to_be_bytes()
        } else {
            word.to_le_bytes()
        };
        for byte in bytes {
            items.push((TAG_B8, i64::from(byte)));
        }
    }
    list_new_from(arena, &items)
}

/// Convert `list<b8>` / `list<b8, size 4 * N>` to `wN`; sets `PARSE_STATUS` to 1 on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_from_b8_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
    big_endian: i8,
) -> *mut u8 {
    let count_u8 = validate_count(count);
    let n = count_u8 as usize;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != n * 4 {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let mut out = [0u32; 32];
    let (chunks, _) = items.as_chunks::<4>();
    for (i, chunk) in chunks.iter().enumerate() {
        let bytes = [
            chunk[0].1 as u8,
            chunk[1].1 as u8,
            chunk[2].1 as u8,
            chunk[3].1 as u8,
        ];
        out[i] = if big_endian != 0 {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        };
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    alloc_words(arena, count_u8, out)
}

/// Flatten `list<wN>` into `list<b32>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_words_to_b32_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
) -> *mut List {
    let n = validate_count(count) as usize;
    let items = unsafe { list_ref(list) }.items.as_slice();
    let mut out = Vec::with_capacity(items.len() * n);
    for &(_, ptr) in items {
        let w = unsafe { words_ref(ptr as *const u8) };
        for &word in &w.words[..n] {
            out.push((TAG_B32, i64::from(word)));
        }
    }
    list_new_from(arena, &out)
}

/// Group `list<b32>` into `list<wN>`; sets `PARSE_STATUS` to 1 if length is not a multiple of `N`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_b32_list_to_list_words(
    arena: *const Arena,
    list: *const List,
    count: i64,
) -> *mut List {
    let count_u8 = validate_count(count);
    let n = count_u8 as usize;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() % n != 0 {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let mut out = Vec::with_capacity(items.len() / n);
    for chunk in items.chunks_exact(n) {
        let mut words = [0u32; 32];
        for (i, &(_, bits)) in chunk.iter().enumerate() {
            words[i] = (bits as u64) as u32;
        }
        let ptr = alloc_words(arena, count_u8, words);
        out.push((TAG_WORDS, ptr as i64));
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    list_new_from(arena, &out)
}

/// Flatten `list<wN>` into `list<b8>` in little- or big-endian byte order per word.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_words_to_b8_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
    big_endian: i8,
) -> *mut List {
    let n = validate_count(count) as usize;
    let items = unsafe { list_ref(list) }.items.as_slice();
    let mut out = Vec::with_capacity(items.len() * n * 4);
    for &(_, ptr) in items {
        let w = unsafe { words_ref(ptr as *const u8) };
        for &word in &w.words[..n] {
            let bytes = if big_endian != 0 {
                word.to_be_bytes()
            } else {
                word.to_le_bytes()
            };
            for byte in bytes {
                out.push((TAG_B8, i64::from(byte)));
            }
        }
    }
    list_new_from(arena, &out)
}

/// Group `list<b8>` into `list<wN>`; sets `PARSE_STATUS` to 1 if length is not a multiple of `4 * N`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_b8_list_to_list_words(
    arena: *const Arena,
    list: *const List,
    count: i64,
    big_endian: i8,
) -> *mut List {
    let count_u8 = validate_count(count);
    let n = count_u8 as usize;
    let items = unsafe { list_ref(list) }.items.as_slice();
    let stride = n * 4;
    if items.len() % stride != 0 {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let mut out = Vec::with_capacity(items.len() / stride);
    for group in items.chunks_exact(stride) {
        let mut words = [0u32; 32];
        let (chunks, _) = group.as_chunks::<4>();
        for (i, chunk) in chunks.iter().enumerate() {
            let bytes = [
                chunk[0].1 as u8,
                chunk[1].1 as u8,
                chunk[2].1 as u8,
                chunk[3].1 as u8,
            ];
            words[i] = if big_endian != 0 {
                u32::from_be_bytes(bytes)
            } else {
                u32::from_le_bytes(bytes)
            };
        }
        let ptr = alloc_words(arena, count_u8, words);
        out.push((TAG_WORDS, ptr as i64));
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    list_new_from(arena, &out)
}

/// Parse `string` of exact length `8 * N` hex digits into `wN`; sets `PARSE_STATUS` to 1 on error.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_from_hex(
    arena: *const Arena,
    text: *const u8,
    count: i64,
) -> *mut u8 {
    let count_u8 = validate_count(count);
    let n = count_u8 as usize;
    let bytes = unsafe { text_bytes(text) };
    if bytes.len() != n * 8 || !bytes.iter().all(u8::is_ascii_hexdigit) {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let mut out = [0u32; 32];
    let (chunks, _) = bytes.as_chunks::<8>();
    for (i, chunk) in chunks.iter().enumerate() {
        let Ok(s) = std::str::from_utf8(chunk) else {
            PARSE_STATUS.store(1, Ordering::Relaxed);
            return std::ptr::null_mut();
        };
        let Ok(val) = u32::from_str_radix(s, 16) else {
            PARSE_STATUS.store(1, Ordering::Relaxed);
            return std::ptr::null_mut();
        };
        out[i] = val;
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    alloc_words(arena, count_u8, out)
}

/// Format `wN` as `8 * N` lowercase hex digits (`ascii<size 8 * N>`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_words_to_hex(arena: *const Arena, words: *const u8) -> *const u8 {
    let s = unsafe { words_text(words) };
    text_new(arena, s.as_bytes())
}
