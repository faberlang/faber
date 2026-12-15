//! Arena-backed hash-indexed maps, ordered ledgers, and set algebra.

use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::trap::{Trap, TrapKind};

use crate::arena::{Arena, ArenaBuf, ArenaPointer};
use crate::list::{List, list_new_from};
use crate::text::{text_bytes, text_new, text_str};
use crate::values::{
    Present, TAG_BOOL, TAG_CHAR, TAG_INT, TAG_OPT, TAG_TEXT, TAG_U64, TAG_WIDE_BITS, TAG_WIDE_INT,
    element_equal, element_text_with, is_float_tag, present_box,
};
use crate::wide_limbs::{
    append_to_storage, rebase_wide_ptr, try_overwrite_in_place, wide_handle_words,
};
use crate::{emit, exit_contract_trap, with_tokens};

/// A runtime map, set, or ledger: tagged key/value entries in insertion order,
/// plus map-owned contiguous wide-limb storage for fixed-width keys/values (`W > 64`).
/// Ledgers additionally preserve that order in equality and dynamic display.
pub struct Map {
    pub(crate) set: bool,
    pub(crate) ledger: bool,
    pub(crate) entries: ArenaBuf<(i32, i64, i32, i64)>,
    pub(crate) wide_storage: ArenaBuf<u64>,
    // Open-addressed entry positions; zero means empty, otherwise position + 1.
    // Only keys with a content-consistent hash are indexed. Other key families
    // retain the equality-preserving linear scan in `map_find`.
    pub(crate) slots: ArenaBuf<usize>,
    pub(crate) index_mask: usize,
    pub(crate) indexed_len: usize,
}

pub(crate) fn rebase_map_entries(
    entries: &mut [(i32, i64, i32, i64)],
    rebase: (usize, usize, usize),
) {
    for (kt, kb, vt, vb) in entries {
        if *kt == TAG_WIDE_INT || *kt == TAG_WIDE_BITS {
            rebase_wide_ptr(kb, rebase);
        }
        if *vt == TAG_WIDE_INT || *vt == TAG_WIDE_BITS {
            rebase_wide_ptr(vb, rebase);
        }
    }
}

/// Construct a map/set/ledger from entry cells, copying any wide keys or values
/// into the new container's own `wide_storage` so mutations never alias.
pub(crate) fn map_new_from_entries(
    arena: *const Arena,
    set: bool,
    ledger: bool,
    entries: &[(i32, i64, i32, i64)],
) -> *mut Map {
    let mut wide_words = 0_usize;
    for &(kt, kb, vt, vb) in entries {
        if kt == TAG_WIDE_INT || kt == TAG_WIDE_BITS {
            wide_words += unsafe { wide_handle_words(kb as *const u8) };
        }
        if vt == TAG_WIDE_INT || vt == TAG_WIDE_BITS {
            wide_words += unsafe { wide_handle_words(vb as *const u8) };
        }
    }
    if wide_words == 0 {
        return arena.put(Map {
            set,
            ledger,
            entries: ArenaBuf::from_slice(arena, entries),
            wide_storage: ArenaBuf::new(),
            slots: ArenaBuf::new(),
            index_mask: 0,
            indexed_len: 0,
        });
    }
    let mut owned_entries = ArenaBuf::with_capacity(arena, entries.len());
    let mut wide_storage = ArenaBuf::with_capacity(arena, wide_words);
    for &(kt, kb, vt, vb) in entries {
        let mut stored_key = kb;
        if kt == TAG_WIDE_INT || kt == TAG_WIDE_BITS {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(arena, &mut wide_storage, kb as *const u8, 0) };
            if let Some(rebase) = rebased {
                rebase_map_entries(owned_entries.as_mut_slice(), rebase);
            }
            stored_key = slot_ptr as i64;
        }
        let mut stored_val = vb;
        if vt == TAG_WIDE_INT || vt == TAG_WIDE_BITS {
            let (slot_ptr, rebased) =
                unsafe { append_to_storage(arena, &mut wide_storage, vb as *const u8, 0) };
            if let Some(rebase) = rebased {
                rebase_map_entries(owned_entries.as_mut_slice(), rebase);
                if kt == TAG_WIDE_INT || kt == TAG_WIDE_BITS {
                    rebase_wide_ptr(&mut stored_key, rebase);
                }
            }
            stored_val = slot_ptr as i64;
        }
        owned_entries.push(arena, (kt, stored_key, vt, stored_val));
    }
    arena.put(Map {
        set,
        ledger,
        entries: owned_entries,
        wide_storage,
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// The `(key tag, key bits, value tag, value bits)` entries of a runtime map, in insertion order.
///
/// # Safety
/// `handle` is a live map handle (a `TAG_MAP` or `TAG_LEDGER` payload).
pub unsafe fn map_cells(handle: *const Map) -> Vec<(i32, i64, i32, i64)> {
    unsafe { &*handle }.entries.as_slice().to_vec()
}

/// A map's rows as `{"key": value, ...}`: text keys quoted, each value shown as a
/// list element is. In the dynamic display the rows sort by key (text keys by their
/// bytes), as the runner orders a `valor`/`json` object.
pub(crate) fn map_text_with(map: &Map, dynamic: bool, tokens: &DisplayTokens) -> String {
    if map.set {
        let parts: Vec<String> = map
            .entries
            .iter()
            .map(|&(tag, bits, _, _)| element_text_with(tag, bits, dynamic, tokens))
            .collect();
        return format!("[{}]", parts.join(", "));
    }
    // Each row keeps its bare key for ordering beside its rendered form.
    let mut rows: Vec<(String, String)> = map
        .entries
        .iter()
        .map(|&(kt, kb, vt, vb)| {
            let (key, shown) = if kt == TAG_TEXT {
                let key = text_str(unsafe { text_bytes(kb as *const u8) }).into_owned();
                let shown = format!("\"{key}\"");
                (key, shown)
            } else {
                let key = element_text_with(kt, kb, dynamic, tokens);
                (key.clone(), key)
            };
            (
                key,
                format!("{shown}: {}", element_text_with(vt, vb, dynamic, tokens)),
            )
        })
        .collect();
    if dynamic && !map.ledger {
        rows.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    }
    let parts: Vec<String> = rows.into_iter().map(|(_, row)| row).collect();
    format!("{{{}}}", parts.join(", "))
}

#[cfg(test)]
pub(crate) fn map_text_in(map: &Map, dynamic: bool) -> String {
    map_text_with(map, dynamic, crate::default_tokens())
}

/// Finalizer for map key families that need avalanche mixing: multiply-and-xor, no keyed
/// state. Numeric cells use a cheaper multiplicative mix; this finalizer scatters the other
/// indexed keys across slots.
fn map_hash_mix(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Mix a text key's bytes eight at a time, so a long key costs a few multiplies per word.
fn map_bytes_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0x517c_c1b7_2722_0a95u64 ^ (bytes.len() as u64);
    let (words, tail) = bytes.as_chunks::<8>();
    for word in words {
        hash = map_hash_mix(hash ^ u64::from_ne_bytes(*word));
    }
    let mut cell = [0u8; 8];
    cell[..tail.len()].copy_from_slice(tail);
    map_hash_mix(hash ^ u64::from_ne_bytes(cell))
}

pub(crate) fn map_key_hash(tag: i32, bits: i64) -> Option<u64> {
    let key = match tag {
        // One multiply and rotate folds high numeric bits into the low table
        // index bits without the full avalanche used for text and float keys.
        tag if matches!(tag, TAG_INT | TAG_U64 | TAG_BOOL) || crate::values::is_bits_tag(tag) => {
            let key = u64::from_ne_bytes(bits.to_ne_bytes());
            return Some(key.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_right(32));
        }
        tag if is_float_tag(tag) => {
            let value = f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes()));
            if value == 0.0 { 0 } else { value.to_bits() }
        }
        TAG_TEXT | TAG_CHAR => map_bytes_hash(unsafe { text_bytes(bits as *const u8) }),
        // Pointer-backed/deep values retain the equality-preserving scan;
        // never use their addresses as a key hash.
        _ => return None,
    };
    let tag_salt = u64::from(tag.cast_unsigned()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    Some(map_hash_mix(tag_salt ^ key))
}

/// Slots for `count` indexed keys: 80% full, the same threshold `map_index_insert` grows at,
/// because the power-of-two rounding wastes a whole doubling on a tighter fill and the slot
/// table is what a probe touches.
pub(crate) fn map_index_capacity(count: usize) -> Option<usize> {
    let required = count.checked_mul(5)?.checked_div(4)?.checked_add(1)?;
    required
        .checked_next_power_of_two()
        .map(|capacity| capacity.max(8))
}

/// Mask a 64-bit hash into a power-of-two slot table index.
fn map_index_slot(hash: u64, mask: usize) -> usize {
    let mask_u64 = u64::try_from(mask).unwrap_or(u64::MAX);
    usize::try_from(hash & mask_u64).unwrap_or(0)
}

fn map_index_build(arena: *const Arena, map: &mut Map) {
    map.indexed_len = map
        .entries
        .iter()
        .filter(|&&(tag, bits, _, _)| map_key_hash(tag, bits).is_some())
        .count();
    let Some(capacity) = map_index_capacity(map.indexed_len) else {
        map.slots.clear();
        map.indexed_len = 0;
        return;
    };
    let mask = capacity - 1;
    let mut slots = ArenaBuf::filled(arena, capacity, 0);
    for (position, &(tag, bits, _, _)) in map.entries.iter().enumerate() {
        if let Some(hash) = map_key_hash(tag, bits) {
            let mut slot = map_index_slot(hash, mask);
            while slots[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            slots[slot] = position + 1;
        }
    }
    map.slots = slots;
    map.index_mask = mask;
}

pub(crate) fn map_index_insert(
    arena: *const Arena,
    map: &mut Map,
    hash: Option<u64>,
    position: usize,
) {
    let Some(hash) = hash else {
        return;
    };
    let Some(indexed_len) = map.indexed_len.checked_add(1) else {
        map.slots.clear();
        map.indexed_len = 0;
        return;
    };
    map.indexed_len = indexed_len;
    if map.slots.is_empty() {
        if map.indexed_len >= 8 {
            map_index_build(arena, map);
        }
        return;
    }
    let needs_growth = map
        .indexed_len
        .checked_mul(5)
        .zip(map.slots.len().checked_mul(4))
        .is_none_or(|(count, limit)| count >= limit);
    if needs_growth {
        map_index_build(arena, map);
        return;
    }
    let mut slot = map_index_slot(hash, map.index_mask);
    while map.slots[slot] != 0 {
        slot = (slot + 1) & map.index_mask;
    }
    map.slots[slot] = position + 1;
}

pub(crate) fn map_find(map: &Map, tag: i32, bits: i64) -> Option<usize> {
    map_find_hashed(map, map_key_hash(tag, bits), tag, bits)
}

pub(crate) fn map_find_hashed(map: &Map, hash: Option<u64>, tag: i32, bits: i64) -> Option<usize> {
    if let Some(hash) = hash.filter(|_| !map.slots.is_empty()) {
        let mut slot = map_index_slot(hash, map.index_mask);
        loop {
            let encoded = map.slots[slot];
            if encoded == 0 {
                return None;
            }
            let position = encoded - 1;
            let (key_tag, key_bits, _, _) = map.entries[position];
            if key_tag == tag && element_equal(tag, key_bits, bits) {
                return Some(position);
            }
            slot = (slot + 1) & map.index_mask;
        }
    }
    map.entries
        .iter()
        .position(|&(key_tag, key_bits, _, _)| key_tag == tag && element_equal(tag, key_bits, bits))
}

pub(crate) fn map_equal(left: &Map, right: &Map, ordered: bool) -> bool {
    if ordered && std::ptr::eq(left, right) {
        return true;
    }
    if left.set != right.set || left.entries.len() != right.entries.len() {
        return false;
    }
    if ordered {
        return left.entries.iter().zip(&right.entries).all(|(a, b)| {
            a.0 == b.0 && element_equal(a.0, a.1, b.1) && a.2 == b.2 && element_equal(a.2, a.3, b.3)
        });
    }
    left.entries
        .iter()
        .all(|&(key_tag, key, value_tag, value)| {
            map_find(right, key_tag, key).is_some_and(|at| {
                let entry = right.entries[at];
                entry.2 == value_tag && element_equal(value_tag, entry.3, value)
            })
        })
}

/// Structural, order-insensitive equality of two maps or sets.
///
/// # Safety
///
/// Both handles are live runtime maps or sets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_eq(
    _arena: *const Arena,
    left: *const Map,
    right: *const Map,
) -> i8 {
    i8::from(map_equal(unsafe { &*left }, unsafe { &*right }, false))
}

/// Structural, insertion-order-sensitive equality of two ledgers.
///
/// # Safety
///
/// Both handles are live runtime ledgers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_ledger_eq(
    _arena: *const Arena,
    left: *const Map,
    right: *const Map,
) -> i8 {
    i8::from(map_equal(unsafe { &*left }, unsafe { &*right }, true))
}

/// New empty map (flag 0), set (flag 1), or ledger (flag 2).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_map_new(arena: *const Arena, set: i32) -> *mut Map {
    arena.put(Map {
        set: set != 0 && set != 2,
        ledger: set == 2,
        entries: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// New empty map/set/ledger with pre-reserved entry capacity and map-owned wide storage.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_map_new_wide(
    arena: *const Arena,
    set: i32,
    entry_capacity: i64,
    wide_words: i64,
) -> *mut Map {
    let entry_cap = usize::try_from(entry_capacity).unwrap_or(0);
    let word_cap = usize::try_from(wide_words).unwrap_or(0);
    arena.put(Map {
        set: set != 0 && set != 2,
        ledger: set == 2,
        entries: ArenaBuf::with_capacity(arena, entry_cap),
        wide_storage: ArenaBuf::with_capacity(arena, word_cap),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// Insert or replace an entry.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_set(
    arena: *const Arena,
    map: *mut Map,
    key_tag: i32,
    key: i64,
    value_tag: i32,
    value: i64,
) {
    let map = unsafe { &mut *map };
    // One hash serves both the probe and the index insert.
    let hash = map_key_hash(key_tag, key);
    if let Some(at) = map_find_hashed(map, hash, key_tag, key) {
        map.entries[at] = (key_tag, key, value_tag, value);
    } else {
        let position = map.entries.len();
        map.entries.push(arena, (key_tag, key, value_tag, value));
        map_index_insert(arena, map, hash, position);
    }
}

/// Insert or overwrite a map/set entry where the key (`key_bits > 0`) and/or value
/// (`value_bits > 0`) is a fixed-width wide value (`W > 64`).
///
/// Existing keys are reused without reallocation, and existing wide values are
/// overwritten in place in `map.wide_storage` with zero arena allocation.
///
/// # Safety
///
/// `map` is a live runtime map; wide key/value payloads must point to initialized wide values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_set_wide(
    arena: *const Arena,
    map: *mut Map,
    key_tag: i32,
    key: i64,
    key_bits: i32,
    value_tag: i32,
    value: i64,
    value_bits: i32,
) {
    let map = unsafe { &mut *map };
    let key_w = u16::try_from(key_bits).unwrap_or(0);
    let val_w = u16::try_from(value_bits).unwrap_or(0);
    let hash = map_key_hash(key_tag, key);
    if let Some(at) = map_find_hashed(map, hash, key_tag, key) {
        if val_w == 0 {
            let entry = &mut map.entries.as_mut_slice()[at];
            entry.2 = value_tag;
            entry.3 = value;
            return;
        }
        let (_, _, old_vt, old_vb) = map.entries[at];
        if (old_vt == TAG_WIDE_INT || old_vt == TAG_WIDE_BITS)
            && unsafe { try_overwrite_in_place(old_vb as *mut u8, value as *const u8, val_w) }
        {
            map.entries.as_mut_slice()[at].2 = value_tag;
            return;
        }
        let (slot_ptr, rebased) =
            unsafe { append_to_storage(arena, &mut map.wide_storage, value as *const u8, val_w) };
        if let Some(rebase) = rebased {
            rebase_map_entries(map.entries.as_mut_slice(), rebase);
        }
        let entry = &mut map.entries.as_mut_slice()[at];
        entry.2 = value_tag;
        entry.3 = slot_ptr as i64;
        return;
    }

    let mut stored_key = key;
    if key_w > 0 {
        let (slot_ptr, rebased) =
            unsafe { append_to_storage(arena, &mut map.wide_storage, key as *const u8, key_w) };
        if let Some(rebase) = rebased {
            rebase_map_entries(map.entries.as_mut_slice(), rebase);
        }
        stored_key = slot_ptr as i64;
    }
    let mut stored_val = value;
    if val_w > 0 {
        let (slot_ptr, rebased) =
            unsafe { append_to_storage(arena, &mut map.wide_storage, value as *const u8, val_w) };
        if let Some(rebase) = rebased {
            rebase_map_entries(map.entries.as_mut_slice(), rebase);
            if key_w > 0 {
                rebase_wide_ptr(&mut stored_key, rebase);
            }
        }
        stored_val = slot_ptr as i64;
    }
    let position = map.entries.len();
    map.entries
        .push(arena, (key_tag, stored_key, value_tag, stored_val));
    map_index_insert(arena, map, hash, position);
}

/// Value bits for a key; a missing key ends the run.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_get(
    _arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> i64 {
    let map = unsafe { &*map };
    match map_find(map, key_tag, key) {
        Some(at) => map.entries[at].3,
        None => exit_contract_trap(Trap::MapMissingKey, TrapKind::ProgramLogic),
    }
}

/// Value as an optional.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_get_opt(
    arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> *const Present {
    let map = unsafe { &*map };
    match map_find(map, key_tag, key) {
        Some(at) => {
            let (_, _, tag, bits) = map.entries[at];
            present_box(arena, Some((tag, bits)))
        }
        None => std::ptr::null(),
    }
}

/// Value of an open-data map (`map<textus, valor>`) as open data.
///
/// An entry stored as an optional cell (`TAG_OPT`, as native code puts a `valor`) already is the
/// box, so it is returned as it is: wrapping it again would hide its payload tag from a type test.
/// An entry with a raw tag (a host reply or a parsed document keeps its values raw) is boxed. A
/// missing key is none.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_get_open(
    arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> *const Present {
    let map = unsafe { &*map };
    match map_find(map, key_tag, key) {
        Some(at) => {
            let (_, _, tag, bits) = map.entries[at];
            if tag == TAG_OPT {
                bits as *const Present
            } else {
                present_box(arena, Some((tag, bits)))
            }
        }
        None => std::ptr::null(),
    }
}

/// Key membership.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_has(
    _arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> i8 {
    i8::from(map_find(unsafe { &*map }, key_tag, key).is_some())
}

/// Remove a key; true when it was present.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_remove(
    arena: *const Arena,
    map: *mut Map,
    key_tag: i32,
    key: i64,
) -> i8 {
    let map = unsafe { &mut *map };
    match map_find(map, key_tag, key) {
        Some(at) => {
            map.entries.remove(at);
            if !map.slots.is_empty() {
                map_index_build(arena, map);
            }
            1
        }
        None => 0,
    }
}

/// Entry count.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_len(_arena: *const Arena, map: *const Map) -> i64 {
    i64::try_from(unsafe { &*map }.entries.len()).unwrap_or(i64::MAX)
}

/// Keys as a new list.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_keys(
    arena: *const Arena,
    map: *const Map,
) -> *mut List {
    let items: Vec<(i32, i64)> = unsafe { &*map }
        .entries
        .iter()
        .map(|&(tag, bits, _, _)| (tag, bits))
        .collect();
    list_new_from(arena, &items)
}

/// Values as a new list.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_values(
    arena: *const Arena,
    map: *const Map,
) -> *mut List {
    let items: Vec<(i32, i64)> = unsafe { &*map }
        .entries
        .iter()
        .map(|&(_, _, tag, bits)| (tag, bits))
        .collect();
    list_new_from(arena, &items)
}

/// Print one map or set line.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_map(
    arena: *const Arena,
    stream: i32,
    map: *const Map,
    dynamic: i32,
) {
    with_tokens(arena, |tokens| {
        emit(
            stream,
            &map_text_with(unsafe { &*map }, dynamic != 0, tokens),
        );
    });
}

/// Render a map or set as text.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_map(
    arena: *const Arena,
    map: *const Map,
    dynamic: i32,
) -> *const u8 {
    let rendered = with_tokens(arena, |tokens| {
        map_text_with(unsafe { &*map }, dynamic != 0, tokens)
    });
    text_new(arena, rendered.as_bytes())
}

/// Set algebra into a new set: 0 union, 1 intersection, 2 difference,
/// 3 symmetric difference.
///
/// # Safety
///
/// Both are live runtime sets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_set_algebra(
    arena: *const Arena,
    left: *const Map,
    right: *const Map,
    op: i32,
) -> *mut Map {
    let (left, right) = unsafe { (&*left, &*right) };
    let has = |set: &Map, entry: &(i32, i64, i32, i64)| map_find(set, entry.0, entry.1).is_some();
    let mut entries: Vec<(i32, i64, i32, i64)> = Vec::new();
    match op {
        0 => {
            entries.extend(left.entries.iter().copied());
            entries.extend(right.entries.iter().filter(|e| !has(left, e)).copied());
        }
        1 => entries.extend(left.entries.iter().filter(|e| has(right, e)).copied()),
        2 => entries.extend(left.entries.iter().filter(|e| !has(right, e)).copied()),
        _ => {
            entries.extend(left.entries.iter().filter(|e| !has(right, e)).copied());
            entries.extend(right.entries.iter().filter(|e| !has(left, e)).copied());
        }
    }
    map_new_from_entries(arena, true, false, &entries)
}

/// Inclusive subset (mode 0) or superset (mode 1); strict subset (mode 2)
/// or superset (mode 3).
///
/// # Safety
///
/// Both are live runtime sets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_set_subset(
    _arena: *const Arena,
    left: *const Map,
    right: *const Map,
    mode: i32,
) -> i8 {
    let (left, right) = unsafe { (&*left, &*right) };
    let (inner, outer) = if mode == 0 || mode == 2 {
        (left, right)
    } else {
        (right, left)
    };
    let strict = mode == 2 || mode == 3;
    i8::from(
        (!strict || inner.entries.len() < outer.entries.len())
            && inner
                .entries
                .iter()
                .all(|entry| map_find(outer, entry.0, entry.1).is_some()),
    )
}

#[cfg(test)]
#[path = "map_test.rs"]
mod map_test;
