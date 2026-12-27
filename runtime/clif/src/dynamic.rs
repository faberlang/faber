//! Open-data (`valor`) and JSON boxing, scalar conversions, and record projection.

use radix_runtime_contract::trap::text as trap_text;

use crate::arena::{Arena, ArenaBuf, ArenaPointer};
use crate::list::{List, list_new_from, list_ref};
use crate::map::{Map, map_find, map_index_insert, map_key_hash, map_new_from_entries};
use crate::numeric::{f64_to_f32, i64_to_f64};
use crate::packed_byte_list::{
    PackedByteList, packed_bytes, packed_new_from, packed_ref, packed_to_list_handle,
};
use crate::text::{text_bytes, text_new};
use crate::values::{
    __faber_clif_v1_record_new, __faber_clif_v1_record_set, Present, Record, TAG_BITS, TAG_BOOL,
    TAG_CHAR, TAG_COMPLEX, TAG_FLOAT, TAG_FLOAT32, TAG_INF, TAG_INS, TAG_INT, TAG_LEDGER, TAG_LIST,
    TAG_MAP, TAG_MATRIX, TAG_OPT, TAG_PACKED_BYTES, TAG_STRUCT, TAG_TENSOR_VALUE, TAG_TEXT,
    TAG_TUPLE, TAG_U64, TAG_WIDE_BITS, TAG_WIDE_INT, is_float_tag,
};
use crate::wide_limbs::alloc_present_wide;
use crate::{exact_trap, inf};

/// A list or map element as an open-data element: a box of its tagged payload,
/// with nested lists and maps boxed the same way. An element with no open-data
/// form ends the run.
fn box_open_element(arena: *const Arena, tag: i32, bits: i64) -> (i32, i64) {
    let payload = match tag {
        TAG_OPT => {
            // Preserve absence, but snapshot collections behind transparent optionals.
            if let Some(present) = unsafe { (bits as *const Present).as_ref() } {
                if present.tag == TAG_OPT {
                    let (tag, bits) = box_open_element(arena, present.tag, present.bits);
                    return (TAG_OPT, arena.put(Present { tag, bits }) as i64);
                }
                if matches!(
                    present.tag,
                    TAG_MATRIX | TAG_LIST | TAG_PACKED_BYTES | TAG_TUPLE | TAG_MAP | TAG_LEDGER
                ) {
                    return box_open_element(arena, present.tag, present.bits);
                }
            }
            return (tag, bits);
        }
        TAG_WIDE_INT => {
            // Open-data integers use the same canonical representation whether boxed
            // individually or as list elements. Copy before the source list can change.
            let value = unsafe { crate::wide_limbs::to_magnus(bits as *const u8) };
            let inf = inf::make(arena, value);
            return box_open_element(arena, TAG_INF, inf as i64);
        }
        TAG_WIDE_BITS => {
            return (
                TAG_OPT,
                unsafe { alloc_present_wide(arena, tag, bits as *const u8, 0) } as i64,
            );
        }
        // An instant carrier boxes as its own tag, the same present `ins_box` builds.
        // Open data erases the storage width of floating point values, just as
        // scalar conversion does. The payload is already an f64 carrier.
        TAG_FLOAT32 => (TAG_FLOAT, bits),
        // Open-data integers that fit the signed carrier use the ordinary tag.
        TAG_U64 if bits >= 0 => (TAG_INT, bits),
        TAG_INT | TAG_U64 | TAG_FLOAT | TAG_BOOL | TAG_TEXT | TAG_CHAR | TAG_INS | TAG_STRUCT
        | TAG_TENSOR_VALUE | TAG_COMPLEX => (tag, bits),
        TAG_INF => match unsafe { inf::as_i64(bits as *const u8) } {
            Some(integer) => (TAG_INT, integer),
            None => (TAG_INF, bits),
        },
        TAG_MATRIX => {
            let matrix = unsafe { &*(bits as *const crate::values::Matrix) };
            let items: Vec<_> = matrix
                .cells
                .iter()
                .map(|&bits| {
                    let tag = if matrix.element_tag == TAG_BITS {
                        TAG_INT
                    } else {
                        matrix.element_tag
                    };
                    box_open_element(arena, tag, bits)
                })
                .collect();
            (TAG_LIST, list_new_from(arena, &items) as i64)
        }
        TAG_PACKED_BYTES => {
            let source = unsafe { packed_ref(bits as *const PackedByteList) };
            (
                TAG_PACKED_BYTES,
                packed_new_from(arena, source.items.as_slice()) as i64,
            )
        }
        TAG_LIST | TAG_TUPLE => {
            let list = unsafe { list_ref(bits as *const List) };
            let items: Vec<(i32, i64)> = list
                .items
                .iter()
                .map(|&(tag, bits)| {
                    // A typed `lista<b8>` boxes each byte as a numerus, like the runner.
                    // Keep scalar bits boxing unchanged; only list elements use this rule.
                    let tag = if tag == TAG_BITS { TAG_INT } else { tag };
                    box_open_element(arena, tag, bits)
                })
                .collect();
            (tag, list_new_from(arena, &items) as i64)
        }
        TAG_MAP | TAG_LEDGER => {
            let map = unsafe { &*(bits as *const Map) };
            // Map projection expects raw value tags. Recursively snapshot collection
            // payloads while keeping those tags, including boxed elements inside lists.
            // A narrow float value cell retags to the open-data float tag: open data
            // erases the storage width, exactly as boxed list elements do, and the
            // payload is already an f64 carrier. Keys keep their own tags.
            let entries: Vec<_> = map
                .entries
                .iter()
                .map(|&(kt, kb, vt, vb)| {
                    let (vt, vb) = if matches!(
                        vt,
                        TAG_LIST | TAG_PACKED_BYTES | TAG_TUPLE | TAG_MAP | TAG_LEDGER | TAG_MATRIX
                    ) {
                        let (_, boxed) = box_open_element(arena, vt, vb);
                        let present = unsafe { &*(boxed as *const Present) };
                        (present.tag, present.bits)
                    } else if vt == TAG_OPT {
                        box_open_element(arena, vt, vb)
                    } else if vt == TAG_FLOAT32 {
                        (TAG_FLOAT, vb)
                    } else {
                        (vt, vb)
                    };
                    // Composite keys can contain mutable matrix handles. Snapshot them
                    // without changing their tags, which map lookup relies on.
                    let kb = if matches!(
                        kt,
                        TAG_MATRIX
                            | TAG_LIST
                            | TAG_PACKED_BYTES
                            | TAG_TUPLE
                            | TAG_OPT
                            | TAG_STRUCT
                            | TAG_MAP
                            | TAG_LEDGER
                    ) {
                        crate::values::duplicate(arena, kt, kb)
                    } else {
                        kb
                    };
                    (kt, kb, vt, vb)
                })
                .collect();
            (
                tag,
                map_new_from_entries(arena, map.set, map.ledger, &entries) as i64,
            )
        }
        _ => exact_trap(trap_text::OPEN_DATA_UNAVAILABLE),
    };
    let boxed = arena.put(Present {
        tag: payload.0,
        bits: payload.1,
    });
    (TAG_OPT, boxed as i64)
}

/// A list or map as open data: a box whose elements are open-data boxes.
///
/// # Safety
///
/// `bits` is a live runtime list (tag `TAG_LIST`) or map (tag `TAG_MAP`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_box(
    arena: *const Arena,
    tag: i32,
    bits: i64,
) -> *const Present {
    let (_, boxed) = box_open_element(arena, tag, bits);
    boxed as *const Present
}

/// An open-data list as a fresh list sharing its element cells, or null when the box is absent
/// or holds another payload. This is the `valor ↦ lista<valor>` extraction: the result is its
/// own list, so growing it never changes the document it came from.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_list(
    arena: *const Arena,
    handle: *const Present,
) -> *mut List {
    match unsafe { handle.as_ref() } {
        Some(present) if present.tag == TAG_LIST || present.tag == TAG_TUPLE => {
            let items: Vec<(i32, i64)> = unsafe { list_ref(present.bits as *const List) }
                .items
                .iter()
                .copied()
                .collect();
            list_new_from(arena, &items)
        }
        Some(present) if present.tag == TAG_PACKED_BYTES => packed_to_list_handle(arena, unsafe {
            packed_bytes(present.bits as *const PackedByteList)
        }),
        _ => std::ptr::null_mut(),
    }
}

fn widen_int_to_f64_bits(bits: i64) -> i64 {
    i64_to_f64(bits).to_bits().cast_signed()
}

fn narrow_f64_to_f32_carrier(bits: i64) -> i64 {
    f64::from(f64_to_f32(f64::from_bits(bits.cast_unsigned())))
        .to_bits()
        .cast_signed()
}

fn narrow_int_to_f32_carrier(bits: i64) -> i64 {
    f64::from(f64_to_f32(i64_to_f64(bits)))
        .to_bits()
        .cast_signed()
}

pub(crate) fn convert_dyn_map_value(
    value_target: i32,
    value_tag: i32,
    value_bits: i64,
) -> Option<(i32, i64)> {
    match value_target {
        // Open-data maps retain heterogeneous payload tags, including absent values.
        // Map projection boxes these raw cells when they are read as `valor`.
        TAG_OPT => Some((value_tag, value_bits)),
        TAG_U64 if value_tag == TAG_INT && value_bits >= 0 => Some((TAG_U64, value_bits)),
        TAG_FLOAT if value_tag == TAG_INT => Some((TAG_FLOAT, widen_int_to_f64_bits(value_bits))),
        TAG_FLOAT if value_tag == TAG_FLOAT || value_tag == TAG_FLOAT32 => {
            Some((TAG_FLOAT, value_bits))
        }
        TAG_FLOAT32 if value_tag == TAG_INT => {
            Some((TAG_FLOAT32, narrow_int_to_f32_carrier(value_bits)))
        }
        TAG_FLOAT32 if value_tag == TAG_FLOAT || value_tag == TAG_FLOAT32 => {
            Some((TAG_FLOAT32, narrow_f64_to_f32_carrier(value_bits)))
        }
        tag if tag == value_tag => Some((value_tag, value_bits)),
        _ => None,
    }
}

unsafe fn convert_dyn_list_item(target: i32, tag: i32, bits: i64, name: *const u8) -> Option<i64> {
    match target {
        TAG_INT if tag == TAG_INT => Some(bits),
        TAG_U64 if tag == TAG_U64 => Some(bits),
        TAG_U64 if tag == TAG_INT && bits >= 0 => Some(bits),
        TAG_FLOAT if tag == TAG_FLOAT || tag == TAG_FLOAT32 => Some(bits),
        TAG_FLOAT if tag == TAG_INT => Some(widen_int_to_f64_bits(bits)),
        TAG_FLOAT32 if tag == TAG_FLOAT || tag == TAG_FLOAT32 => {
            Some(narrow_f64_to_f32_carrier(bits))
        }
        TAG_FLOAT32 if tag == TAG_INT => Some(narrow_int_to_f32_carrier(bits)),
        TAG_BOOL if tag == TAG_BOOL => Some(bits),
        TAG_BITS if tag == TAG_BITS => Some(bits),
        TAG_TEXT if tag == TAG_TEXT => Some(bits),
        TAG_CHAR if tag == TAG_CHAR => Some(bits),
        TAG_STRUCT if tag == TAG_STRUCT && !name.is_null() => {
            let record = unsafe { &*(bits as *const Record) };
            (unsafe { text_bytes(record.name) == text_bytes(name) } && !record.variant)
                .then_some(bits)
        }
        _ => None,
    }
}

/// Convert a map's entries to the requested scalar key/value tags, unboxing dynamic cells.
/// A failed root or entry kind returns null without changing the source map.
///
/// # Safety
///
/// `handle` is null or a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_map_convert(
    arena: *const Arena,
    handle: *const Map,
    key_target: i32,
    value_target: i32,
) -> *mut Map {
    let Some(source) = (unsafe { handle.as_ref() }).filter(|source| !source.set) else {
        return std::ptr::null_mut();
    };
    let mut entries = Vec::with_capacity(source.entries.len());
    for &(key_tag, key_bits, mut value_tag, mut value_bits) in &source.entries {
        let Some((key_tag, key_bits)) = dyn_cell(key_tag, key_bits) else {
            return std::ptr::null_mut();
        };
        if value_tag == TAG_OPT {
            match unsafe { (value_bits as *const Present).as_ref() } {
                Some(inner) => {
                    value_tag = inner.tag;
                    value_bits = inner.bits;
                }
                None if value_target == TAG_OPT => {}
                None => return std::ptr::null_mut(),
            }
        }
        if key_tag != key_target {
            return std::ptr::null_mut();
        }
        let Some((value_tag, value_bits)) =
            convert_dyn_map_value(value_target, value_tag, value_bits)
        else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, value_tag, value_bits));
    }
    map_new_from_entries(arena, false, false, &entries)
}

/// Convert every element in an open-data list to one target payload kind. `name` is required for
/// a struct target and ignored for scalar targets; any absent, wrong-kind, or wrong-name element
/// makes the whole conversion fail.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` is null or a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_list_convert(
    arena: *const Arena,
    handle: *const Present,
    target: i32,
    name: *const u8,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return std::ptr::null_mut();
    };
    if present.tag == TAG_PACKED_BYTES {
        let src = unsafe { packed_bytes(present.bits as *const PackedByteList) };
        let mut items = Vec::with_capacity(src.len());
        let elem_tag = if target == TAG_BITS {
            TAG_BITS
        } else {
            TAG_INT
        };
        for &byte in src {
            let Some(bits) =
                (unsafe { convert_dyn_list_item(target, elem_tag, i64::from(byte), name) })
            else {
                return std::ptr::null_mut();
            };
            items.push((target, bits));
        }
        return list_new_from(arena, &items);
    }
    if present.tag != TAG_LIST {
        return std::ptr::null_mut();
    }
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut items = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some((tag, bits)) = dyn_cell(tag, bits) else {
            return std::ptr::null_mut();
        };
        let Some(bits) = (unsafe { convert_dyn_list_item(target, tag, bits, name) }) else {
            return std::ptr::null_mut();
        };
        items.push((target, bits));
    }
    list_new_from(arena, &items)
}

/// An open-data list of byte values as a fresh `b8` list, or null when the box is absent, holds
/// another payload, or has an element that is not an integer or bit pattern in `0..=255`. This
/// is the `valor ↦ list<b8>` extraction: the elements are open-data boxes or raw cells, and each
/// is read by value, so the result is its own list.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_bytes(
    arena: *const Arena,
    handle: *const Present,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return std::ptr::null_mut();
    };
    if present.tag == TAG_PACKED_BYTES {
        return packed_to_list_handle(arena, unsafe {
            packed_bytes(present.bits as *const PackedByteList)
        });
    }
    if present.tag != TAG_LIST {
        return std::ptr::null_mut();
    }
    let mut bytes = Vec::new();
    let list = unsafe { list_ref(present.bits as *const List) };
    for &(tag, bits) in &list.items {
        let (tag, bits) = match tag {
            TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
                Some(inner) => (inner.tag, inner.bits),
                None => return std::ptr::null_mut(),
            },
            tag => (tag, bits),
        };
        let pattern = match tag {
            TAG_INT => u64::try_from(bits).ok(),
            TAG_U64 => Some(u64::from_ne_bytes(bits.to_ne_bytes())),
            tag if crate::values::is_bits_tag(tag) => Some(bits.cast_unsigned()),
            _ => None,
        };
        match pattern.and_then(|pattern| u8::try_from(pattern).ok()) {
            Some(byte) => bytes.push((TAG_BITS, i64::from(byte))),
            None => return std::ptr::null_mut(),
        }
    }
    list_new_from(arena, &bytes)
}

/// Unbox an open-data byte list directly into a 1 B/byte [`PackedByteList`], or return null
/// when absent, wrong-typed, or containing an element outside `0..=255`.
///
/// # Safety
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_packed_bytes(
    arena: *const Arena,
    handle: *const Present,
) -> *mut PackedByteList {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return std::ptr::null_mut();
    };
    if present.tag == TAG_PACKED_BYTES {
        return packed_new_from(arena, unsafe {
            packed_bytes(present.bits as *const PackedByteList)
        });
    }
    if present.tag != TAG_LIST {
        return std::ptr::null_mut();
    }
    let list = unsafe { list_ref(present.bits as *const List) };
    let mut items = ArenaBuf::with_capacity(arena, list.items.len());
    for &(tag, bits) in &list.items {
        let (tag, bits) = match tag {
            TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
                Some(inner) => (inner.tag, inner.bits),
                None => return std::ptr::null_mut(),
            },
            tag => (tag, bits),
        };
        let pattern = match tag {
            TAG_INT => u64::try_from(bits).ok(),
            TAG_U64 => Some(u64::from_ne_bytes(bits.to_ne_bytes())),
            tag if crate::values::is_bits_tag(tag) => Some(bits.cast_unsigned()),
            _ => None,
        };
        let Some(byte) = pattern.and_then(|pattern| u8::try_from(pattern).ok()) else {
            return std::ptr::null_mut();
        };
        items.push(arena, byte);
    }
    arena.put(PackedByteList { items })
}

/// An open-data list as a fresh list of one element kind, or null when the box is absent, holds
/// another payload, or has an element of another kind. `kind` selects integer, float, boolean,
/// text, or nested list/genus values (0 through 4). The result owns a fresh list of its cells.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_scalar_list(
    arena: *const Arena,
    handle: *const Present,
    kind: i32,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    scalar_list_from(
        arena,
        unsafe { list_ref(present.bits as *const List) },
        kind,
    )
}

/// A scalar integer stored directly or inside an open-data box.
///
/// # Safety
///
/// When `tag` is `TAG_OPT`, `bits` is null or a live `Present` handle.
unsafe fn dynamic_integer(tag: i32, bits: i64) -> Option<i64> {
    match tag {
        TAG_INT => Some(bits),
        TAG_OPT => unsafe { (bits as *const Present).as_ref() }
            .filter(|present| present.tag == TAG_INT)
            .map(|present| present.bits),
        _ => None,
    }
}

/// Convert boxed integers in a list and use the entire fallback list on mismatch.
///
/// # Safety
///
/// Both handles are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_list_int_default(
    arena: *const Arena,
    source: *const List,
    fallback: *const List,
) -> *mut List {
    let source = unsafe { list_ref(source) };
    let mut converted = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some(value) = (unsafe { dynamic_integer(tag, bits) }) else {
            return fallback.cast_mut();
        };
        converted.push((TAG_INT, value));
    }
    list_new_from(arena, &converted)
}

/// Convert boxed integers in a map and use the entire fallback map on mismatch.
///
/// # Safety
///
/// Both handles are live runtime maps.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_map_int_default(
    arena: *const Arena,
    source: *const Map,
    fallback: *const Map,
) -> *mut Map {
    let source = unsafe { &*source };
    let mut converted = Map {
        set: false,
        ledger: false,
        entries: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    };
    for &(key_tag, key_bits, value_tag, value_bits) in &source.entries {
        let Some(value) = (unsafe { dynamic_integer(value_tag, value_bits) }) else {
            return fallback.cast_mut();
        };
        let position = converted.entries.len();
        converted
            .entries
            .push(arena, (key_tag, key_bits, TAG_INT, value));
        map_index_insert(
            arena,
            &mut converted,
            map_key_hash(key_tag, key_bits),
            position,
        );
    }
    arena.put(converted)
}

/// A single open-data scalar to an element carrier selected by `kind`.
pub(crate) fn dyn_scalar_cell(kind: i32, tag: i32, bits: i64) -> Option<(i32, i64)> {
    match (kind, tag) {
        (0, TAG_INT) => Some((TAG_INT, bits)),
        (0, TAG_U64) => Some((TAG_U64, bits)),
        (1, TAG_INT) => {
            let float = i64_to_f64(bits);
            Some((TAG_FLOAT, float.to_bits().cast_signed()))
        }
        (1, tag) if is_float_tag(tag) => Some((TAG_FLOAT, bits)),
        (2, TAG_BOOL) => Some((TAG_BOOL, bits)),
        (3, TAG_TEXT) => Some((TAG_TEXT, bits)),
        (4, TAG_LIST | TAG_PACKED_BYTES | TAG_STRUCT) => Some((tag, bits)),
        _ => None,
    }
}

/// Read one list cell as its open-data payload; a missing optional is not a value.
fn dyn_cell(tag: i32, bits: i64) -> Option<(i32, i64)> {
    if tag == TAG_OPT {
        unsafe { (bits as *const Present).as_ref() }.map(|present| (present.tag, present.bits))
    } else {
        Some((tag, bits))
    }
}

/// Build a fresh typed list after unwrapping and validating each dynamic cell.
fn scalar_list_from(arena: *const Arena, list: &List, kind: i32) -> *mut List {
    let mut items = Vec::with_capacity(list.items.len());
    for &(tag, bits) in &list.items {
        let Some(cell) =
            dyn_cell(tag, bits).and_then(|(tag, bits)| dyn_scalar_cell(kind, tag, bits))
        else {
            return std::ptr::null_mut();
        };
        items.push(cell);
    }
    list_new_from(arena, &items)
}

/// Build a fresh typed map after validating its text keys and every dynamic value.
fn scalar_map_from(arena: *const Arena, map: &Map, kind: i32) -> *mut Map {
    if map.set {
        return std::ptr::null_mut();
    }
    let mut entries = Vec::with_capacity(map.entries.len());
    for &(key_tag, key_bits, value_tag, value_bits) in &map.entries {
        if key_tag != TAG_TEXT {
            return std::ptr::null_mut();
        }
        let Some((value_tag, value_bits)) = dyn_cell(value_tag, value_bits)
            .and_then(|(tag, bits)| dyn_scalar_cell(kind, tag, bits))
        else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, value_tag, value_bits));
    }
    map_new_from_entries(arena, false, false, &entries)
}

/// An open-data map of scalar values as a fresh typed map, or null on a key/value mismatch.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_scalar_map(
    arena: *const Arena,
    handle: *const Present,
    kind: i32,
) -> *mut Map {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_MAP)
    else {
        return std::ptr::null_mut();
    };
    scalar_map_from(arena, unsafe { &*(present.bits as *const Map) }, kind)
}

/// Convert a typed list's dynamic cells into a fresh typed list, or null on any mismatch.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_scalar_convert(
    arena: *const Arena,
    list: *const List,
    kind: i32,
) -> *mut List {
    scalar_list_from(arena, unsafe { list_ref(list) }, kind)
}

/// Convert a typed map's dynamic values into a fresh typed map, or null on any mismatch.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_scalar_convert(
    arena: *const Arena,
    map: *const Map,
    kind: i32,
) -> *mut Map {
    scalar_map_from(arena, unsafe { &*map }, kind)
}

/// Unwrap a map's stored open-data cells and optionally widen numeric values to floats.
/// `value_kind` 1 accepts integers and floats, widening integers; other values preserve tags.
///
/// # Safety
///
/// `source` is null or a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_map(
    arena: *const Arena,
    source: *const Map,
    value_kind: i32,
) -> *mut Map {
    let Some(source) = (unsafe { source.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let mut entries = Vec::with_capacity(source.entries.len());
    for &(key_tag, key_bits, value_tag, value_bits) in &source.entries {
        let value = if value_tag == TAG_OPT {
            match unsafe { (value_bits as *const Present).as_ref() } {
                Some(present) => Some((present.tag, present.bits)),
                None => Some((TAG_OPT, 0)),
            }
        } else {
            Some((value_tag, value_bits))
        };
        let Some((value_tag, value_bits)) = value.and_then(|(tag, bits)| {
            if value_kind == 1 {
                dyn_scalar_cell(value_kind, tag, bits)
            } else {
                Some((tag, bits))
            }
        }) else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, value_tag, value_bits));
    }
    map_new_from_entries(arena, source.set, source.ledger, &entries)
}

/// An open-data list of records of one nominal genus, or null on any mismatch.
///
/// # Safety
///
/// `handle` is null or a live open-data box and `name` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_record_list(
    arena: *const Arena,
    handle: *const Present,
    name: *const u8,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let wanted = unsafe { text_bytes(name) };
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut output = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some((tag, bits)) = dyn_cell(tag, bits) else {
            return std::ptr::null_mut();
        };
        if tag != TAG_STRUCT {
            return std::ptr::null_mut();
        }
        let record = unsafe { &*(bits as *const Record) };
        if record.variant || unsafe { text_bytes(record.name) } != wanted {
            return std::ptr::null_mut();
        }
        output.push((TAG_STRUCT, bits));
    }
    list_new_from(arena, &output)
}

fn convert_json_field(kind: u8, tag: i32, bits: i64) -> Option<(i32, i64)> {
    match (kind, tag) {
        (b'i', TAG_INT) => Some((TAG_INT, bits)),
        (b'u', TAG_U64) => Some((TAG_U64, bits)),
        (b'u', TAG_INT) if bits >= 0 => Some((TAG_U64, bits)),
        (b'd', TAG_INT) => Some((TAG_FLOAT, widen_int_to_f64_bits(bits))),
        (b'd', TAG_FLOAT) => Some((TAG_FLOAT, bits)),
        (b'd', TAG_FLOAT32) => Some((TAG_FLOAT, narrow_f64_to_f32_carrier(bits))),
        (b'f', TAG_INT) => Some((TAG_FLOAT32, narrow_int_to_f32_carrier(bits))),
        (b'f', TAG_FLOAT | TAG_FLOAT32) => Some((TAG_FLOAT32, narrow_f64_to_f32_carrier(bits))),
        (b'b', TAG_BOOL) => Some((TAG_BOOL, bits)),
        (b's', TAG_TEXT) => Some((TAG_TEXT, bits)),
        _ => None,
    }
}

/// Convert a JSON object map into one nominal record using an encoded scalar-field schema.
/// The descriptor rows are kind, two eight-digit hexadecimal byte lengths, field name, JSON key.
fn dyn_json_record(
    arena: *const Arena,
    source: *const Map,
    name: *const u8,
    schema: *const u8,
) -> Option<*mut Record> {
    let source = unsafe { source.as_ref() }?;
    if source.set {
        return None;
    }
    let bytes = unsafe { text_bytes(schema) };
    let record = unsafe { __faber_clif_v1_record_new(arena, name, 0) };
    let mut cursor = 0;
    let mut field_index = 0_i64;
    while cursor < bytes.len() {
        let kind = *bytes.get(cursor)?;
        cursor += 1;
        let field_len = usize::from_str_radix(
            std::str::from_utf8(bytes.get(cursor..cursor + 8)?).ok()?,
            16,
        )
        .ok()?;
        cursor += 8;
        let key_len = usize::from_str_radix(
            std::str::from_utf8(bytes.get(cursor..cursor + 8)?).ok()?,
            16,
        )
        .ok()?;
        cursor += 8;
        let field_bytes = bytes.get(cursor..cursor.checked_add(field_len)?)?;
        cursor += field_len;
        let key_bytes = bytes.get(cursor..cursor.checked_add(key_len)?)?;
        cursor += key_len;
        let key = text_new(arena, key_bytes);
        let at = map_find(source, TAG_TEXT, key as i64)?;
        let (_, _, tag, bits) = source.entries[at];
        let (tag, bits) = dyn_cell(tag, bits)?;
        let (tag, bits) = convert_json_field(kind, tag, bits)?;
        let field = text_new(arena, field_bytes);
        unsafe {
            __faber_clif_v1_record_set(arena, record, field_index, field, tag, bits);
        }
        field_index = field_index.checked_add(1)?;
    }
    Some(record)
}

/// Convert an open-data list of JSON objects into typed records of one nominal genus.
/// Any absent, non-object, missing-field, wrong-kind or wrong-name row fails the whole list.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` and `schema` are text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_json_record_list(
    arena: *const Arena,
    handle: *const Present,
    name: *const u8,
    schema: *const u8,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut output = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some((tag, bits)) = dyn_cell(tag, bits) else {
            return std::ptr::null_mut();
        };
        if tag != TAG_MAP {
            return std::ptr::null_mut();
        }
        let Some(record) = dyn_json_record(arena, bits as *const Map, name, schema) else {
            return std::ptr::null_mut();
        };
        output.push((TAG_STRUCT, record as i64));
    }
    list_new_from(arena, &output)
}

/// Convert an open-data map of JSON objects into a typed map of nominal records.
/// Map keys are retained; an invalid object value fails the whole conversion.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` and `schema` are text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_json_record_map(
    arena: *const Arena,
    handle: *const Present,
    name: *const u8,
    schema: *const u8,
) -> *mut Map {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_MAP)
    else {
        return std::ptr::null_mut();
    };
    let source = unsafe { &*(present.bits as *const Map) };
    if source.set {
        return std::ptr::null_mut();
    }
    let mut entries = Vec::with_capacity(source.entries.len());
    for &(key_tag, key_bits, value_tag, value_bits) in &source.entries {
        if key_tag != TAG_TEXT {
            return std::ptr::null_mut();
        }
        let Some((value_tag, value_bits)) = dyn_cell(value_tag, value_bits) else {
            return std::ptr::null_mut();
        };
        if value_tag != TAG_MAP {
            return std::ptr::null_mut();
        }
        let Some(record) = dyn_json_record(arena, value_bits as *const Map, name, schema) else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, TAG_STRUCT, record as i64));
    }
    map_new_from_entries(arena, false, false, &entries)
}

/// An open-data list whose elements are scalar lists, materialized as a list of typed lists.
///
/// # Safety
///
/// `handle` is null or a live open-data box; `kind` selects int, float, bool or text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_nested_scalar_list(
    arena: *const Arena,
    handle: *const Present,
    kind: i32,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut output = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some((tag, bits)) = dyn_cell(tag, bits) else {
            return std::ptr::null_mut();
        };
        if tag != TAG_LIST {
            return std::ptr::null_mut();
        }
        let inner = unsafe { list_ref(bits as *const List) };
        let mut cells = Vec::with_capacity(inner.items.len());
        for &(tag, bits) in &inner.items {
            let Some((tag, bits)) =
                dyn_cell(tag, bits).and_then(|(tag, bits)| dyn_scalar_cell(kind, tag, bits))
            else {
                return std::ptr::null_mut();
            };
            cells.push((tag, bits));
        }
        let list = list_new_from(arena, &cells);
        output.push((TAG_LIST, list as i64));
    }
    list_new_from(arena, &output)
}

/// Whether one open-data cell is a supported, finite json node. A cell is raw (a number, text,
/// list or map payload) or a boxed `TAG_OPT` payload; an absent box is `null`, which is finite.
fn json_cell_is_finite(tag: i32, bits: i64) -> bool {
    match tag {
        TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
            Some(present) => json_cell_is_finite(present.tag, present.bits),
            None => true,
        },
        tag if is_float_tag(tag) => {
            f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())).is_finite()
        }
        TAG_MATRIX => {
            let matrix = unsafe { &*(bits as *const crate::values::Matrix) };
            matrix
                .cells
                .iter()
                .all(|&bits| json_cell_is_finite(matrix.element_tag, bits))
        }
        TAG_LIST | TAG_TUPLE => unsafe { list_ref(bits as *const List) }
            .items
            .iter()
            .all(|&(tag, bits)| json_cell_is_finite(tag, bits)),
        TAG_MAP => {
            let map = unsafe { &*(bits as *const Map) };
            if map.set {
                exact_trap(trap_text::VALUE_OUTSIDE_KERNEL_VALOR_BRIDGE);
            }
            map.entries
                .iter()
                .all(|&(key_tag, _, value_tag, value_bits)| {
                    if key_tag != TAG_TEXT {
                        exact_trap(trap_text::MAP_KEY_NOT_TEXTUS_VALOR);
                    }
                    json_cell_is_finite(value_tag, value_bits)
                })
        }
        _ => true,
    }
}

/// Whether an open-data box is a json document: any root whose descendants hold only
/// finite numbers. RFC 8259 admits object, array, string, number, boolean and `null`
/// documents, so the `valor ↦ json` check imposes no root shape; it returns 1 for a
/// document (an absent box is the `null` document) and 0 only for a non-finite
/// number, and never changes the box.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_json(
    _arena: *const Arena,
    handle: *const Present,
) -> i32 {
    match unsafe { handle.as_ref() } {
        Some(present) => i32::from(json_cell_is_finite(present.tag, present.bits)),
        None => 1,
    }
}

#[cfg(test)]
#[path = "dynamic_test.rs"]
mod dynamic_test;
