//! Word-aligned `bits[32 * N]` (`w1`..`w32`, `words[1..=2047]`) lane indexing and
//! exact buffer/hex conversions for CLIF executables.
//!
//! Small word-aligned bits (`b32` = `w1`, `b64` = `w2`) are carried in `i64` registers;
//! wide word-aligned bits (`bits[96..=65504]`, `w3`..`words[2047]`) are carried in
//! caller-owned `WideLimbsHeader + [u64; limb_count]` stack slots (`wide_limbs.rs`).
//! Failable conversions record status in `PARSE_STATUS` (`0` on success, `1` on failure)
//! so the caller's recovery/trap/handler edge decides the outcome.

use super::{
    List, PARSE_STATUS, TAG_BITS, TAG_WIDE_BITS, exit_trap, list_new_from, list_ref, text_bytes,
    text_new,
};
use crate::arena::Arena;
use crate::list::{__faber_clif_v1_list_new_wide, __faber_clif_v1_list_push_wide};
use crate::packed_byte_list::{PackedByteList, packed_new_from, packed_ref};
use crate::wide_limbs::{read_wide_bits_limbs, wide_slot_words, write_wide_bits_slot};
use radix_runtime_contract::trap::TrapKind;
use std::sync::atomic::Ordering;

const TAG_B8: i32 = TAG_BITS;
const TAG_B32: i32 = TAG_BITS + 2;
const TAG_B64: i32 = TAG_BITS + 3;

fn small_bits_tag(byte_count: usize) -> i32 {
    match byte_count {
        4 => TAG_B32,
        8 => TAG_B64,
        _ => TAG_B8,
    }
}

fn limbs_from_u32_words(words: &[u32], limb_count: usize) -> Vec<u64> {
    let mut limbs = vec![0u64; limb_count];
    for (idx, &word) in words.iter().enumerate() {
        limbs[idx / 2] |= u64::from(word) << (32 * (idx % 2));
    }
    limbs
}

fn u32_word_from_limbs(limbs: &[u64], word_index: usize) -> u32 {
    let limb = limbs.get(word_index / 2).copied().unwrap_or(0);
    ((limb >> (32 * (word_index % 2))) & 0xffff_ffff) as u32
}

fn byte_from_limbs(limbs: &[u64], byte_index: usize) -> u8 {
    let limb = limbs.get(byte_index / 8).copied().unwrap_or(0);
    ((limb >> (8 * (byte_index % 8))) & 0xff) as u8
}

fn write_byte_into_limbs(limbs: &mut [u64], byte_index: usize, byte: u8) {
    limbs[byte_index / 8] |= u64::from(byte) << (8 * (byte_index % 8));
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Read 32-bit word lane `index` from a wide `bits[32 * N]` (`N >= 3`) slot (`0 <= index < N`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_wide_bits_get_word(
    _arena: *const Arena,
    ptr: *const u8,
    index: i64,
) -> i64 {
    let (bits, limbs) = unsafe { read_wide_bits_limbs(ptr) };
    let word_count = i64::from(bits / 32);
    if index < 0 || index >= word_count {
        exit_trap("words index out of bounds", TrapKind::ProgramLogic);
    }
    i64::from(u32_word_from_limbs(limbs, index as usize))
}

/// Convert small `bits[32]` (`w1`) or `bits[64]` (`w2`) to `list<b32>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_to_b32_list(
    arena: *const Arena,
    value: i64,
    word_count: i64,
) -> *mut List {
    let n = usize::try_from(word_count).unwrap_or(0);
    let raw = value as u64;
    let mut items = Vec::with_capacity(n);
    for idx in 0..n {
        let word = ((raw >> (32 * idx)) & 0xffff_ffff) as u32;
        items.push((TAG_B32, i64::from(word)));
    }
    list_new_from(arena, &items)
}

/// Convert wide `bits[32 * N]` (`N >= 3`) to `list<b32>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_to_b32_list(
    arena: *const Arena,
    ptr: *const u8,
    word_count: i64,
) -> *mut List {
    let (_, limbs) = unsafe { read_wide_bits_limbs(ptr) };
    let n = usize::try_from(word_count).unwrap_or(0);
    let mut items = Vec::with_capacity(n);
    for idx in 0..n {
        items.push((TAG_B32, i64::from(u32_word_from_limbs(limbs, idx))));
    }
    list_new_from(arena, &items)
}

/// Convert `list<b32>` to small `bits[32]` (`w1`) or `bits[64]` (`w2`); sets `PARSE_STATUS` on mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_from_b32_list(
    _arena: *const Arena,
    list: *const List,
    word_count: i64,
) -> i64 {
    let n = usize::try_from(word_count).unwrap_or(0);
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != n {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return 0;
    }
    let mut out = 0u64;
    for (idx, &(_, bits)) in items.iter().enumerate() {
        out |= (bits as u64 & 0xffff_ffff) << (32 * idx);
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out as i64
}

/// Convert `list<b32>` to wide `bits[32 * N]` (`N >= 3`) into caller slot `out`; sets `PARSE_STATUS`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_from_b32_list(
    _arena: *const Arena,
    list: *const List,
    word_count: i64,
    out: *mut u8,
) -> *mut u8 {
    let n = usize::try_from(word_count).unwrap_or(0);
    let bit_width = u16::try_from(n * 32).unwrap_or(0);
    let limb_count = usize::from(bit_width).div_ceil(64);
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != n {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        unsafe { write_wide_bits_slot(out, bit_width, &[]) };
        return out;
    }
    let words: Vec<u32> = items
        .iter()
        .map(|&(_, bits)| (bits as u64) as u32)
        .collect();
    let limbs = limbs_from_u32_words(&words, limb_count);
    unsafe { write_wide_bits_slot(out, bit_width, &limbs) };
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out
}

/// Convert small `bits[8..=64]` (`byte_count` in `1..=8`) to `list<b8>` (`le` or `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_to_b8_list(
    arena: *const Arena,
    value: i64,
    byte_count: i64,
    big_endian: i8,
) -> *mut List {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let raw = value as u64;
    let mut items = Vec::with_capacity(n);
    for idx in 0..n {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        let byte = ((raw >> (8 * pos)) & 0xff) as u8;
        items.push((TAG_B8, i64::from(byte)));
    }
    list_new_from(arena, &items)
}

/// Convert wide `bits[W]` (`W % 8 == 0`, `byte_count = W / 8`) to `list<b8>` (`le` or `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_to_b8_list(
    arena: *const Arena,
    ptr: *const u8,
    byte_count: i64,
    big_endian: i8,
) -> *mut List {
    let (_, limbs) = unsafe { read_wide_bits_limbs(ptr) };
    let n = usize::try_from(byte_count).unwrap_or(0);
    let mut items = Vec::with_capacity(n);
    for idx in 0..n {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        items.push((TAG_B8, i64::from(byte_from_limbs(limbs, pos))));
    }
    list_new_from(arena, &items)
}

/// Convert `list<b8>` to small `bits[8..=64]`; sets `PARSE_STATUS` on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_from_b8_list(
    _arena: *const Arena,
    list: *const List,
    byte_count: i64,
    big_endian: i8,
) -> i64 {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != n {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return 0;
    }
    let mut out = 0u64;
    for (idx, &(_, bits)) in items.iter().enumerate() {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        out |= (bits as u64 & 0xff) << (8 * pos);
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out as i64
}

/// Convert `list<b8>` to wide `bits[W]` (`byte_count = W / 8`) into `out`; sets `PARSE_STATUS`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_from_b8_list(
    _arena: *const Arena,
    list: *const List,
    byte_count: i64,
    big_endian: i8,
    out: *mut u8,
) -> *mut u8 {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let bit_width = u16::try_from(n * 8).unwrap_or(0);
    let limb_count = usize::from(bit_width).div_ceil(64);
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != n {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        unsafe { write_wide_bits_slot(out, bit_width, &[]) };
        return out;
    }
    let mut limbs = vec![0u64; limb_count];
    for (idx, &(_, bits)) in items.iter().enumerate() {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        write_byte_into_limbs(&mut limbs, pos, (bits as u64) as u8);
    }
    unsafe { write_wide_bits_slot(out, bit_width, &limbs) };
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out
}

/// Convert `list<bits[32 * N]>` to flat `list<b32>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_bits_to_b32_list(
    arena: *const Arena,
    list: *const List,
    word_count: i64,
) -> *mut List {
    let n = usize::try_from(word_count).unwrap_or(0);
    let items = unsafe { list_ref(list) }.items.as_slice();
    let mut out = Vec::with_capacity(items.len() * n);
    if n <= 2 {
        for &(_, raw) in items {
            let val = raw as u64;
            for idx in 0..n {
                let word = ((val >> (32 * idx)) & 0xffff_ffff) as u32;
                out.push((TAG_B32, i64::from(word)));
            }
        }
    } else {
        for &(_, ptr) in items {
            let (_, limbs) = unsafe { read_wide_bits_limbs(ptr as usize as *const u8) };
            for idx in 0..n {
                out.push((TAG_B32, i64::from(u32_word_from_limbs(limbs, idx))));
            }
        }
    }
    list_new_from(arena, &out)
}

/// Convert `list<b32>` to `list<bits[32 * N]>`; sets `PARSE_STATUS` on non-multiple length.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_b32_list_to_list_bits(
    arena: *const Arena,
    list: *const List,
    word_count: i64,
) -> *mut List {
    let n = usize::try_from(word_count).unwrap_or(0);
    let items = unsafe { list_ref(list) }.items.as_slice();
    if n == 0 || items.len() % n != 0 {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let elem_count = items.len() / n;
    if n <= 2 {
        let tag = small_bits_tag(n * 4);
        let mut out = Vec::with_capacity(elem_count);
        for chunk in items.chunks_exact(n) {
            let mut val = 0u64;
            for (idx, &(_, bits)) in chunk.iter().enumerate() {
                val |= (bits as u64 & 0xffff_ffff) << (32 * idx);
            }
            out.push((tag, val as i64));
        }
        PARSE_STATUS.store(0, Ordering::Relaxed);
        return list_new_from(arena, &out);
    }
    let bit_width = u16::try_from(n * 32).unwrap_or(0);
    let slot_words = wide_slot_words(bit_width);
    let limb_count = usize::from(bit_width).div_ceil(64);
    let out =
        __faber_clif_v1_list_new_wide(arena, elem_count as i64, (elem_count * slot_words) as i64);
    let mut slot = vec![0u64; slot_words];
    for chunk in items.chunks_exact(n) {
        let words: Vec<u32> = chunk
            .iter()
            .map(|&(_, bits)| (bits as u64) as u32)
            .collect();
        let limbs = limbs_from_u32_words(&words, limb_count);
        unsafe {
            write_wide_bits_slot(slot.as_mut_ptr().cast::<u8>(), bit_width, &limbs);
            __faber_clif_v1_list_push_wide(
                arena,
                out,
                TAG_WIDE_BITS,
                slot.as_ptr().cast::<u8>(),
                i32::from(bit_width),
            );
        }
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out
}

/// Convert `list<bits[W]>` (`byte_count = W / 8`) to flat `list<b8>` (`le` or `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_bits_to_b8_list(
    arena: *const Arena,
    list: *const List,
    byte_count: i64,
    big_endian: i8,
) -> *mut List {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let items = unsafe { list_ref(list) }.items.as_slice();
    let mut out = Vec::with_capacity(items.len() * n);
    if n <= 8 {
        for &(_, raw) in items {
            let val = raw as u64;
            for idx in 0..n {
                let pos = if big_endian != 0 { n - 1 - idx } else { idx };
                let byte = ((val >> (8 * pos)) & 0xff) as u8;
                out.push((TAG_B8, i64::from(byte)));
            }
        }
    } else {
        for &(_, ptr) in items {
            let (_, limbs) = unsafe { read_wide_bits_limbs(ptr as usize as *const u8) };
            for idx in 0..n {
                let pos = if big_endian != 0 { n - 1 - idx } else { idx };
                out.push((TAG_B8, i64::from(byte_from_limbs(limbs, pos))));
            }
        }
    }
    list_new_from(arena, &out)
}

/// Convert `list<b8>` to `list<bits[W]>` (`byte_count = W / 8`); sets `PARSE_STATUS` on mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_b8_list_to_list_bits(
    arena: *const Arena,
    list: *const List,
    byte_count: i64,
    big_endian: i8,
) -> *mut List {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let items = unsafe { list_ref(list) }.items.as_slice();
    if n == 0 || items.len() % n != 0 {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let elem_count = items.len() / n;
    if n <= 8 {
        let tag = small_bits_tag(n);
        let mut out = Vec::with_capacity(elem_count);
        for chunk in items.chunks_exact(n) {
            let mut val = 0u64;
            for (idx, &(_, bits)) in chunk.iter().enumerate() {
                let pos = if big_endian != 0 { n - 1 - idx } else { idx };
                val |= (bits as u64 & 0xff) << (8 * pos);
            }
            out.push((tag, val as i64));
        }
        PARSE_STATUS.store(0, Ordering::Relaxed);
        return list_new_from(arena, &out);
    }
    let bit_width = u16::try_from(n * 8).unwrap_or(0);
    let slot_words = wide_slot_words(bit_width);
    let limb_count = usize::from(bit_width).div_ceil(64);
    let out =
        __faber_clif_v1_list_new_wide(arena, elem_count as i64, (elem_count * slot_words) as i64);
    let mut slot = vec![0u64; slot_words];
    let mut limbs = vec![0u64; limb_count];
    for chunk in items.chunks_exact(n) {
        limbs.fill(0);
        for (idx, &(_, bits)) in chunk.iter().enumerate() {
            let pos = if big_endian != 0 { n - 1 - idx } else { idx };
            write_byte_into_limbs(&mut limbs, pos, (bits as u64) as u8);
        }
        unsafe {
            write_wide_bits_slot(slot.as_mut_ptr().cast::<u8>(), bit_width, &limbs);
            __faber_clif_v1_list_push_wide(
                arena,
                out,
                TAG_WIDE_BITS,
                slot.as_ptr().cast::<u8>(),
                i32::from(bit_width),
            );
        }
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out
}

/// Convert small `bits[8..=64]` (`byte_count` in `1..=8`) to a packed `b8` list (`le` or `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_to_packed_b8(
    arena: *const Arena,
    value: i64,
    byte_count: i64,
    big_endian: i8,
) -> *mut PackedByteList {
    let n = usize::try_from(byte_count).unwrap_or(0).min(8);
    let raw = value as u64;
    let mut bytes = Vec::with_capacity(n);
    for idx in 0..n {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        bytes.push(((raw >> (8 * pos)) & 0xff) as u8);
    }
    packed_new_from(arena, &bytes)
}

/// Convert wide `bits[W]` (`W % 8 == 0`, `byte_count = W / 8`) to a packed `b8` list (`le` or `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_to_packed_b8(
    arena: *const Arena,
    ptr: *const u8,
    byte_count: i64,
    big_endian: i8,
) -> *mut PackedByteList {
    let (_, limbs) = unsafe { read_wide_bits_limbs(ptr) };
    let n = usize::try_from(byte_count).unwrap_or(0);
    let mut bytes = Vec::with_capacity(n);
    for idx in 0..n {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        bytes.push(byte_from_limbs(limbs, pos));
    }
    packed_new_from(arena, &bytes)
}

/// Convert a packed `b8` list to small `bits[8..=64]`; sets `PARSE_STATUS` on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_from_packed_b8(
    _arena: *const Arena,
    list: *const PackedByteList,
    byte_count: i64,
    big_endian: i8,
) -> i64 {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let bytes = unsafe { packed_ref(list) }.items.as_slice();
    if n > 8 || bytes.len() != n {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return 0;
    }
    let mut out = 0u64;
    for (idx, &byte) in bytes.iter().enumerate() {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        out |= u64::from(byte) << (8 * pos);
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out as i64
}

/// Convert a packed `b8` list to wide `bits[W]` (`byte_count = W / 8`) into `out`; sets `PARSE_STATUS`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_from_packed_b8(
    _arena: *const Arena,
    list: *const PackedByteList,
    byte_count: i64,
    big_endian: i8,
    out: *mut u8,
) -> *mut u8 {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let bit_width = u16::try_from(n * 8).unwrap_or(0);
    let limb_count = usize::from(bit_width).div_ceil(64);
    let bytes = unsafe { packed_ref(list) }.items.as_slice();
    if bytes.len() != n {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        unsafe { write_wide_bits_slot(out, bit_width, &[]) };
        return out;
    }
    let mut limbs = vec![0u64; limb_count];
    for (idx, &byte) in bytes.iter().enumerate() {
        let pos = if big_endian != 0 { n - 1 - idx } else { idx };
        write_byte_into_limbs(&mut limbs, pos, byte);
    }
    unsafe { write_wide_bits_slot(out, bit_width, &limbs) };
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out
}

/// Convert `list<bits[W]>` (`byte_count = W / 8`) to a flat packed `b8` list (`le` or `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_bits_to_packed_b8(
    arena: *const Arena,
    list: *const List,
    byte_count: i64,
    big_endian: i8,
) -> *mut PackedByteList {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let items = unsafe { list_ref(list) }.items.as_slice();
    let mut out = Vec::with_capacity(items.len() * n);
    if n <= 8 {
        for &(_, raw) in items {
            let val = raw as u64;
            for idx in 0..n {
                let pos = if big_endian != 0 { n - 1 - idx } else { idx };
                out.push(((val >> (8 * pos)) & 0xff) as u8);
            }
        }
    } else {
        for &(_, ptr) in items {
            let (_, limbs) = unsafe { read_wide_bits_limbs(ptr as usize as *const u8) };
            for idx in 0..n {
                let pos = if big_endian != 0 { n - 1 - idx } else { idx };
                out.push(byte_from_limbs(limbs, pos));
            }
        }
    }
    packed_new_from(arena, &out)
}

/// Convert a packed `b8` list to `list<bits[W]>` (`byte_count = W / 8`); sets `PARSE_STATUS` on mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_packed_b8_to_list_bits(
    arena: *const Arena,
    list: *const PackedByteList,
    byte_count: i64,
    big_endian: i8,
) -> *mut List {
    let n = usize::try_from(byte_count).unwrap_or(0);
    let bytes = unsafe { packed_ref(list) }.items.as_slice();
    if n == 0 || !bytes.len().is_multiple_of(n) {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let elem_count = bytes.len() / n;
    if n <= 8 {
        let tag = small_bits_tag(n);
        let mut out = Vec::with_capacity(elem_count);
        for chunk in bytes.chunks_exact(n) {
            let mut val = 0u64;
            for (idx, &byte) in chunk.iter().enumerate() {
                let pos = if big_endian != 0 { n - 1 - idx } else { idx };
                val |= u64::from(byte) << (8 * pos);
            }
            out.push((tag, val as i64));
        }
        PARSE_STATUS.store(0, Ordering::Relaxed);
        return list_new_from(arena, &out);
    }
    let bit_width = u16::try_from(n * 8).unwrap_or(0);
    let slot_words = wide_slot_words(bit_width);
    let limb_count = usize::from(bit_width).div_ceil(64);
    let out =
        __faber_clif_v1_list_new_wide(arena, elem_count as i64, (elem_count * slot_words) as i64);
    let mut slot = vec![0u64; slot_words];
    let mut limbs = vec![0u64; limb_count];
    for chunk in bytes.chunks_exact(n) {
        limbs.fill(0);
        for (idx, &byte) in chunk.iter().enumerate() {
            let pos = if big_endian != 0 { n - 1 - idx } else { idx };
            write_byte_into_limbs(&mut limbs, pos, byte);
        }
        unsafe {
            write_wide_bits_slot(slot.as_mut_ptr().cast::<u8>(), bit_width, &limbs);
            __faber_clif_v1_list_push_wide(
                arena,
                out,
                TAG_WIDE_BITS,
                slot.as_ptr().cast::<u8>(),
                i32::from(bit_width),
            );
        }
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out
}

/// Parse exact-width MSB-first lowercase/uppercase hex into small `bits[W]` (`W <= 64`, `W % 8 == 0`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_from_hex(
    _arena: *const Arena,
    text: *const u8,
    bit_width: i64,
) -> i64 {
    let bits = usize::try_from(bit_width).unwrap_or(0);
    let expected_chars = bits / 4;
    let bytes = unsafe { text_bytes(text) };
    if bytes.len() != expected_chars {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return 0;
    }
    let mut val = 0u64;
    for &b in bytes {
        let Some(nibble) = hex_nibble(b) else {
            PARSE_STATUS.store(1, Ordering::Relaxed);
            return 0;
        };
        val = (val << 4) | u64::from(nibble);
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    val as i64
}

/// Parse exact-width MSB-first hex into wide `bits[W]` (`W > 64`, `W % 8 == 0`) slot `out`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_from_hex(
    _arena: *const Arena,
    text: *const u8,
    bit_width: i64,
    out: *mut u8,
) -> *mut u8 {
    let bits = u16::try_from(bit_width).unwrap_or(0);
    let byte_count = usize::from(bits) / 8;
    let expected_chars = byte_count * 2;
    let bytes = unsafe { text_bytes(text) };
    if bytes.len() != expected_chars {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        unsafe { write_wide_bits_slot(out, bits, &[]) };
        return out;
    }
    let limb_count = usize::from(bits).div_ceil(64);
    let mut limbs = vec![0u64; limb_count];
    for (idx, pair) in bytes.chunks_exact(2).enumerate() {
        let (Some(hi), Some(lo)) = (hex_nibble(pair[0]), hex_nibble(pair[1])) else {
            PARSE_STATUS.store(1, Ordering::Relaxed);
            unsafe { write_wide_bits_slot(out, bits, &[]) };
            return out;
        };
        let byte = (hi << 4) | lo;
        write_byte_into_limbs(&mut limbs, byte_count - 1 - idx, byte);
    }
    unsafe { write_wide_bits_slot(out, bits, &limbs) };
    PARSE_STATUS.store(0, Ordering::Relaxed);
    out
}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn push_hex_byte(buf: &mut Vec<u8>, byte: u8) {
    buf.push(HEX_LOWER[usize::from(byte >> 4)]);
    buf.push(HEX_LOWER[usize::from(byte & 0x0f)]);
}

/// Format small `bits[W]` (`W <= 64`, `W % 8 == 0`) as exact-width lowercase MSB-first hex (no `0x`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_small_to_hex(
    arena: *const Arena,
    value: i64,
    bit_width: i64,
) -> *const u8 {
    let byte_count = usize::try_from(bit_width).unwrap_or(0) / 8;
    let raw = value as u64;
    let mut buf = Vec::with_capacity(byte_count * 2);
    for idx in (0..byte_count).rev() {
        push_hex_byte(&mut buf, ((raw >> (idx * 8)) & 0xff) as u8);
    }
    text_new(arena, &buf)
}

/// Format wide `bits[W]` (`W > 64`, `W % 8 == 0`) as exact-width lowercase MSB-first hex (no `0x`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_bits_wide_to_hex(
    arena: *const Arena,
    ptr: *const u8,
    bit_width: i64,
) -> *const u8 {
    let (_, limbs) = unsafe { read_wide_bits_limbs(ptr) };
    let byte_count = usize::try_from(bit_width).unwrap_or(0) / 8;
    let mut buf = Vec::with_capacity(byte_count * 2);
    for idx in (0..byte_count).rev() {
        push_hex_byte(&mut buf, byte_from_limbs(limbs, idx));
    }
    text_new(arena, &buf)
}
