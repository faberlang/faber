//! Instant (`instans`) and remaining dynamic-value (`valor_get_*_or`)
//! `faber-rt-v1` facade exports over `runtime/clif`.
//!
//! Kept in a dedicated module beside `rt_v1.rs` and `rt_v1_lifecycle.rs` so
//! `radix-lir-lower` can lower precision-aware instants and full `valor ↦ T`
//! extraction without touching raw `__faber_clif_v1_*` entry points.

use crate::arena::{Arena, ArenaPointer, arena_ref};
use crate::ins::{
    __faber_clif_v1_ins_box, __faber_clif_v1_ins_compare, __faber_clif_v1_ins_epoch,
    __faber_clif_v1_ins_from_epoch, __faber_clif_v1_ins_parse, __faber_clif_v1_ins_retag,
    __faber_clif_v1_ins_text, __faber_clif_v1_ins_unbox,
};
use crate::list::{List, list_new_from, list_ref};
use crate::packed_byte_list::{PackedByteList, packed_bytes};
use crate::rt_v1::{RtArray, RtMap};
use crate::rt_v1_collections::__faber_rt_v1_ascii_from_text;
use crate::text::{empty_text_handle, text_bytes};
use crate::values::{
    __faber_clif_v1_record_new, __faber_clif_v1_record_set, Present, Record, TAG_INF, TAG_INT,
    TAG_LEDGER, TAG_LIST, TAG_MAP, TAG_OPT, TAG_PACKED_BYTES, TAG_STRUCT, TAG_TEXT, TAG_U64,
    is_bits_tag,
};

// ---------------------------------------------------------------------------
// Instants (`instans` / `SizedInstant`)
// ---------------------------------------------------------------------------

/// Parse RFC 3339 `text` into an arena-owned instant at `precision`, returning
/// null when `text` is null or malformed.
///
/// # Safety
///
/// `arena` is live and `text` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_from_text(
    arena: *const Arena,
    text: *const u8,
    precision: i32,
) -> *const u8 {
    if text.is_null() {
        return std::ptr::null();
    }
    unsafe { __faber_clif_v1_ins_parse(arena, text, precision) }
}

/// Parse RFC 3339 `text` into an instant at `precision`, returning `fallback`
/// when `text` is null or malformed.
///
/// # Safety
///
/// `arena` is live and `text` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_from_text_or(
    arena: *const Arena,
    text: *const u8,
    precision: i32,
    fallback: *const u8,
) -> *const u8 {
    let parsed = unsafe { __faber_rt_v1_instans_from_text(arena, text, precision) };
    if parsed.is_null() { fallback } else { parsed }
}

/// Unbox a dynamic [`Present`] into an instant at `precision`, returning null
/// when `val` is null, mismatched, or malformed RFC 3339 text.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_from_valor(
    arena: *const Arena,
    val: *const Present,
    precision: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_ins_unbox(arena, val, precision) }
}

/// Unbox a dynamic [`Present`] into an instant at `precision`, returning
/// `fallback` when `val` is null, mismatched, or malformed RFC 3339 text.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_from_valor_or(
    arena: *const Arena,
    val: *const Present,
    precision: i32,
    fallback: *const u8,
) -> *const u8 {
    let unboxed = unsafe { __faber_clif_v1_ins_unbox(arena, val, precision) };
    if unboxed.is_null() { fallback } else { unboxed }
}

/// Retag an instant handle to `precision` (`INSTANS_PRECISION_*`), returning
/// null when `ins` is null.
///
/// # Safety
///
/// `arena` is live and `ins` is null or addresses a live instant handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_retag(
    arena: *const Arena,
    ins: *const u8,
    precision: i32,
) -> *const u8 {
    if ins.is_null() {
        return std::ptr::null();
    }
    unsafe { __faber_clif_v1_ins_retag(arena, ins, precision) }
}

/// Format an instant handle as an arena-owned RFC 3339 text handle.
///
/// # Safety
///
/// `arena` is live and `ins` is null or addresses a live instant handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_get_text(
    arena: *const Arena,
    ins: *const u8,
) -> *const u8 {
    if ins.is_null() {
        return empty_text_handle();
    }
    unsafe { __faber_clif_v1_ins_text(arena, ins) }
}

/// Diagnostic display rendering of an instant handle (RFC 3339 text).
///
/// # Safety
///
/// `arena` is live and `ins` is null or addresses a live instant handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_display(
    arena: *const Arena,
    ins: *const u8,
) -> *const u8 {
    unsafe { __faber_rt_v1_instans_get_text(arena, ins) }
}

/// Construct an arena-owned instant from an epoch integer in `precision`'s native unit.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_instans_from_epoch(
    arena: *const Arena,
    epoch: i64,
    precision: i32,
) -> *const u8 {
    __faber_clif_v1_ins_from_epoch(arena, epoch, precision)
}

/// Return the epoch count of an instant in its declared precision's native unit.
///
/// # Safety
///
/// `ins` is null or addresses a live instant handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_epoch(arena: *const Arena, ins: *const u8) -> i64 {
    if ins.is_null() {
        return 0;
    }
    unsafe { __faber_clif_v1_ins_epoch(arena, ins) }
}

/// Three-way comparison of two instants at the coarser precision: `-1`, `0`, or `1`.
///
/// # Safety
///
/// `left` and `right` are null or address live instant handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_instans_compare(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i32 {
    match (left.is_null(), right.is_null()) {
        (true, true) => 0,
        (true, false) => -1,
        (false, true) => 1,
        (false, false) => unsafe { __faber_clif_v1_ins_compare(arena, left, right) },
    }
}

/// Box an instant handle into an arena-owned `Present`, returning null if `ins` is null.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_instans_box(arena: *const Arena, ins: *const u8) -> *const Present {
    if ins.is_null() {
        return std::ptr::null();
    }
    __faber_clif_v1_ins_box(arena, ins)
}

// ---------------------------------------------------------------------------
// Dynamic value extractors (`valor_get_*_or`)
// ---------------------------------------------------------------------------

fn alloc_bytes_handle(arena: *const Arena, raw: &[u8]) -> *const u8 {
    let total = size_of::<i64>().saturating_add(raw.len());
    let ptr = arena_ref(arena).alloc_raw(total, align_of::<i64>());
    let len_i64 = i64::try_from(raw.len()).unwrap_or(i64::MAX);
    unsafe {
        std::ptr::write_unaligned(ptr.cast::<i64>(), len_i64);
        if !raw.is_empty() {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), ptr.add(size_of::<i64>()), raw.len());
        }
    }
    ptr.cast_const()
}

/// Extract a NUL-terminated ASCII pointer from a `TAG_TEXT` [`Present`], or
/// return `fallback` when `val` is null, non-text, non-ASCII, or contains NUL.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_ascii_or(
    arena: *const Arena,
    val: *const Present,
    fallback: *const u8,
) -> *const u8 {
    let Some(p) = (unsafe { val.as_ref() }) else {
        return fallback;
    };
    if p.tag != TAG_TEXT {
        return fallback;
    }
    let text_ptr = std::ptr::with_exposed_provenance::<u8>(usize::try_from(p.bits).unwrap_or(0));
    if text_ptr.is_null() {
        return fallback;
    }
    let raw = unsafe { text_bytes(text_ptr) };
    if raw.iter().any(|&b| b == 0 || b >= 128) {
        return fallback;
    }
    unsafe { __faber_rt_v1_ascii_from_text(arena, text_ptr) }.cast_const()
}

/// Extract a length-prefixed `[len: i64 LE, bytes...]` handle from a boxed byte
/// sequence (`TAG_PACKED_BYTES` or a `TAG_LIST` whose elements are all
/// `is_bits_tag` values in `0..=255`), or return `fallback` on null or mismatch.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_octeti_or(
    arena: *const Arena,
    val: *const Present,
    fallback: *const u8,
) -> *const u8 {
    let Some(p) = (unsafe { val.as_ref() }) else {
        return fallback;
    };
    let addr = usize::try_from(p.bits).unwrap_or(0);
    if addr == 0 {
        return fallback;
    }
    match p.tag {
        TAG_PACKED_BYTES => {
            let packed_ptr = std::ptr::with_exposed_provenance::<PackedByteList>(addr);
            let raw = unsafe { packed_bytes(packed_ptr) };
            alloc_bytes_handle(arena, raw)
        }
        TAG_LIST => {
            let list_ptr = std::ptr::with_exposed_provenance::<List>(addr);
            let list = unsafe { list_ref(list_ptr) };
            let mut out = Vec::with_capacity(list.items.len());
            for &(tag, bits) in list.items.as_slice() {
                if !is_bits_tag(tag) {
                    return fallback;
                }
                let Ok(byte) = u8::try_from(bits) else {
                    return fallback;
                };
                out.push(byte);
            }
            alloc_bytes_handle(arena, &out)
        }
        _ => fallback,
    }
}

/// Extract an [`RtArray`] handle from a `TAG_LIST` [`Present`], or return
/// `fallback` on null or mismatched tag.
///
/// When `fallback.elem_tag == TAG_OPT` (`list<value>`), raw element cells are
/// wrapped into `TAG_OPT`-boxed [`Present`] handles without double-boxing
/// existing `TAG_OPT` cells, mirroring `__faber_rt_v1_valor_get_map_or`.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_array_or(
    arena: *const Arena,
    val: *const Present,
    fallback: *mut RtArray,
) -> *mut RtArray {
    let Some(p) = (unsafe { val.as_ref() }) else {
        return fallback;
    };
    if p.tag != TAG_LIST {
        return fallback;
    }
    let list_ptr =
        std::ptr::with_exposed_provenance_mut::<List>(usize::try_from(p.bits).unwrap_or(0));
    if list_ptr.is_null() {
        return fallback;
    }
    let orig = unsafe { list_ref(list_ptr) };
    let fallback_ref = unsafe { fallback.as_ref() };
    if fallback_ref.is_some_and(|fb| fb.elem_tag == TAG_OPT) {
        let has_raw = orig.items.as_slice().iter().any(|&(t, _)| t != TAG_OPT);
        let out_list = if has_raw {
            let normalized: Vec<(i32, i64)> = orig
                .items
                .as_slice()
                .iter()
                .map(|&(t, b)| {
                    if t == TAG_OPT {
                        (t, b)
                    } else {
                        let boxed = arena.put(Present { tag: t, bits: b });
                        (TAG_OPT, boxed as i64)
                    }
                })
                .collect();
            list_new_from(arena, &normalized)
        } else {
            list_ptr
        };
        return arena.put(RtArray {
            elem_tag: TAG_OPT,
            list: out_list,
        });
    }
    let elem_tag = orig.items.as_slice().first().map_or_else(
        || fallback_ref.map_or(TAG_OPT, |fb| fb.elem_tag),
        |&(t, _)| t,
    );
    arena.put(RtArray {
        elem_tag,
        list: list_ptr,
    })
}

/// Extract ASCII, returning null on failure.
///
/// # Safety
/// `arena` and `val` obey the corresponding `_or` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_ascii(
    arena: *const Arena,
    val: *const Present,
) -> *const u8 {
    unsafe { __faber_rt_v1_valor_get_ascii_or(arena, val, std::ptr::null()) }
}

/// Extract bytes, returning null on failure.
///
/// # Safety
/// `arena` and `val` obey the corresponding `_or` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_octeti(
    arena: *const Arena,
    val: *const Present,
) -> *const u8 {
    unsafe { __faber_rt_v1_valor_get_octeti_or(arena, val, std::ptr::null()) }
}

/// Extract an array, returning null on failure.
///
/// # Safety
/// `arena` and `val` obey the corresponding `_or` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_array(
    arena: *const Arena,
    val: *const Present,
) -> *mut RtArray {
    unsafe { __faber_rt_v1_valor_get_array_or(arena, val, std::ptr::null_mut()) }
}

/// Extract a non-variant genus carrier or return the fallback.
///
/// # Safety
/// Pointers must be live runtime handles or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_genus_or(
    arena: *const Arena,
    val: *const Present,
    fallback: *mut RtMap,
) -> *mut RtMap {
    unsafe { crate::rt_v1::__faber_rt_v1_valor_get_map_or(arena, val, fallback) }
}

/// Extract named fields into pre-seeded word slots atomically.
///
/// # Safety
/// Runtime handles must be live; arrays must contain `field_count` valid entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_genus(
    arena: *const Arena,
    val: *const Present,
    field_count: i64,
    names: *const *const u8,
    kinds: *const i32,
    policies: *const u8,
    outs: *mut i64,
) -> i8 {
    let Ok(count) = usize::try_from(field_count) else {
        return 0;
    };
    if count > 0 && (names.is_null() || kinds.is_null() || policies.is_null() || outs.is_null()) {
        return 0;
    }
    let carrier = unsafe { __faber_rt_v1_valor_get_genus_or(arena, val, std::ptr::null_mut()) };
    let Some(map) = (unsafe { carrier.as_ref() }).and_then(|m| unsafe { m.map.as_ref() }) else {
        return 0;
    };
    let mut updates = Vec::new();
    for i in 0..count {
        let name = unsafe { *names.add(i) };
        let kind = unsafe { *kinds.add(i) };
        let policy = unsafe { *policies.add(i) };
        if name.is_null() || !matches!(kind, 1..=12 | 14 | 15 | 17..=19) || policy > 1 {
            return 0;
        }
        let cell = map.entries.as_slice().iter().find(|&&(kt, kb, _, _)| {
            let key = std::ptr::with_exposed_provenance::<u8>(usize::try_from(kb).unwrap_or(0));
            kt == TAG_TEXT && !key.is_null() && unsafe { text_bytes(key) == text_bytes(name) }
        });
        let Some(&(_, _, mut tag, mut bits)) = cell else {
            if policy == 0 {
                return 0;
            } else {
                continue;
            }
        };
        let original = (tag, bits);
        if tag == TAG_OPT {
            let ptr =
                std::ptr::with_exposed_provenance::<Present>(usize::try_from(bits).unwrap_or(0));
            let Some(inner) = (unsafe { ptr.as_ref() }) else {
                if policy == 0 {
                    return 0;
                } else {
                    continue;
                }
            };
            tag = inner.tag;
            bits = inner.bits;
        }
        let result = if kind == 15 {
            if original.0 == TAG_OPT {
                original.1
            } else {
                arena.put(Present { tag, bits }) as i64
            }
        } else {
            let target = crate::rt_v1::value_kind_to_tag(kind);
            let Some((_, converted)) = crate::dynamic::convert_dyn_map_value(target, tag, bits)
            else {
                return 0;
            };
            converted
        };
        updates.push((i, result));
    }
    for (i, value) in updates {
        unsafe {
            *outs.add(i) = value;
        }
    }
    1
}

/// Box named fields into a nominal `TAG_STRUCT` [`Present`] (`Record` carrier),
/// the boxing counterpart of [`__faber_rt_v1_valor_get_genus`].
///
/// `genus_name` is the nominal type name as a text handle, or null for the
/// empty name. `names`, `kinds`, and `inputs` are parallel arrays in
/// declaration order: field-name text handles, `VALUE_KIND_*` codes in `i32`
/// slots (the representation `__faber_rt_v1_valor_get_genus` consumes), and one
/// host word per field. Each field is stored verbatim as
/// `(value_kind_to_tag(kind), inputs[i])` with no unwrapping: scalar kinds
/// arrive already sign/zero-extended or bitcast into the runtime cell word,
/// and pointer kinds carry the handle pointer in the word.
///
/// Returns null without allocating the record when `arena` is null, `count`
/// is negative, a required array is null, a field name is null or duplicated,
/// or a kind is outside the extractor's accepted set
/// (`1..=12 | 14 | 15 | 17..=19`; `VALUE_KIND_F16` and `VALUE_KIND_OPTION_I64`
/// have no extractable record cell). A zero `count` with null arrays boxes an
/// empty record.
///
/// # Safety
///
/// `arena` is live, `genus_name` is null or a well-formed text handle, and
/// when `count > 0` the three arrays address `count` entries whose names are
/// well-formed text handles and whose input words are valid cell bits for
/// their kinds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_genus(
    arena: *const Arena,
    genus_name: *const u8,
    count: i64,
    names: *const *const u8,
    kinds: *const i32,
    inputs: *const i64,
) -> *mut Present {
    if arena.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(count) = usize::try_from(count) else {
        return std::ptr::null_mut();
    };
    if count > 0 && (names.is_null() || kinds.is_null() || inputs.is_null()) {
        return std::ptr::null_mut();
    }
    for i in 0..count {
        let (name, kind) = unsafe { (*names.add(i), *kinds.add(i)) };
        if name.is_null() || !matches!(kind, 1..=12 | 14 | 15 | 17..=19) {
            return std::ptr::null_mut();
        }
        for j in 0..i {
            let prior = unsafe { *names.add(j) };
            if unsafe { text_bytes(prior) == text_bytes(name) } {
                return std::ptr::null_mut();
            }
        }
    }
    let name = if genus_name.is_null() {
        empty_text_handle()
    } else {
        genus_name
    };
    let rec = unsafe { __faber_clif_v1_record_new(arena, name, 0) };
    for i in 0..count {
        let (field_name, kind, bits) = unsafe { (*names.add(i), *kinds.add(i), *inputs.add(i)) };
        unsafe {
            __faber_clif_v1_record_set(
                arena,
                rec,
                i64::try_from(i).unwrap_or(0),
                field_name,
                crate::rt_v1::value_kind_to_tag(kind),
                bits,
            );
        }
    }
    arena.put(Present {
        tag: TAG_STRUCT,
        bits: i64::try_from(rec.addr()).unwrap_or(0),
    })
}

// ---------------------------------------------------------------------------
// Nominal `valor` struct boxing, identity predicate, and field extraction
// ---------------------------------------------------------------------------

/// Box a ledger [`RtMap`] into a nominal `TAG_STRUCT` [`Present`] preserving
/// field insertion order so dynamic `valor` display prints `{"x": 3, "y": 4}`
/// and typed display prints `Punctum { x = 3, y = 4 }`.
///
/// # Safety
///
/// `arena` is live, `type_name` is null or a well-formed text handle, and
/// `ledger` is null or a live [`RtMap`] whose keys are `TAG_TEXT` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_struct_from_ledger(
    arena: *const Arena,
    type_name: *const u8,
    ledger: *mut RtMap,
) -> *mut Present {
    let name = if type_name.is_null() {
        empty_text_handle()
    } else {
        type_name
    };
    let rec = unsafe { __faber_clif_v1_record_new(arena, name, 0) };
    if let Some(rt_map) = unsafe { ledger.as_ref() }
        && let Some(map) = unsafe { rt_map.map.as_ref() }
    {
        let mut field_index = 0_i64;
        for &(kt, kb, vt, vb) in map.entries.as_slice() {
            if kt != TAG_TEXT {
                continue;
            }
            let key_ptr = std::ptr::with_exposed_provenance::<u8>(usize::try_from(kb).unwrap_or(0));
            if key_ptr.is_null() {
                continue;
            }
            let (field_tag, field_bits) = if vt == TAG_OPT {
                match unsafe {
                    std::ptr::with_exposed_provenance::<Present>(usize::try_from(vb).unwrap_or(0))
                        .as_ref()
                } {
                    Some(inner) => (inner.tag, inner.bits),
                    None => (TAG_OPT, 0),
                }
            } else {
                (vt, vb)
            };
            unsafe {
                __faber_clif_v1_record_set(arena, rec, field_index, key_ptr, field_tag, field_bits);
            }
            field_index += 1;
        }
    }
    arena.put(Present {
        tag: TAG_STRUCT,
        bits: i64::try_from(rec.addr()).unwrap_or(0),
    })
}

/// Return `1` when `val` is a `TAG_STRUCT` whose record name matches
/// `expected_name`, or when `val` is a `TAG_MAP` / `TAG_LEDGER` (preserving
/// map-to-genus conversion with defaults); otherwise return `0`.
///
/// # Safety
///
/// `val` is null or addresses a live [`Present`], and `expected_name` is null
/// or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_is_genus_or_map(
    _arena: *const Arena,
    val: *const Present,
    expected_name: *const u8,
) -> i8 {
    let Some(p) = (unsafe { val.as_ref() }) else {
        return 0;
    };
    match p.tag {
        TAG_STRUCT => {
            if expected_name.is_null() {
                return 0;
            }
            let rec_ptr =
                std::ptr::with_exposed_provenance::<Record>(usize::try_from(p.bits).unwrap_or(0));
            let Some(rec) = (unsafe { rec_ptr.as_ref() }) else {
                return 0;
            };
            if rec.variant || rec.name.is_null() {
                return 0;
            }
            i8::from(unsafe { text_bytes(rec.name) == text_bytes(expected_name) })
        }
        TAG_MAP | TAG_LEDGER => 1,
        _ => 0,
    }
}

/// Extract a field ledger [`RtMap`] (`TAG_TEXT` -> `TAG_OPT`-boxed [`Present`])
/// from a `TAG_STRUCT` whose name matches `expected_name`, or wrap a `TAG_MAP` /
/// `TAG_LEDGER`; returns `fallback` on null, name mismatch, or other tag.
///
/// # Safety
///
/// `arena` is live, `val` is null or addresses a live [`Present`], and
/// `expected_name` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_struct_map_or(
    arena: *const Arena,
    val: *const Present,
    expected_name: *const u8,
    fallback: *mut RtMap,
) -> *mut RtMap {
    let Some(p) = (unsafe { val.as_ref() }) else {
        return fallback;
    };
    match p.tag {
        TAG_STRUCT => {
            if expected_name.is_null() {
                return fallback;
            }
            let rec_ptr =
                std::ptr::with_exposed_provenance::<Record>(usize::try_from(p.bits).unwrap_or(0));
            let Some(rec) = (unsafe { rec_ptr.as_ref() }) else {
                return fallback;
            };
            if rec.variant
                || rec.name.is_null()
                || unsafe { text_bytes(rec.name) != text_bytes(expected_name) }
            {
                return fallback;
            }
            unsafe { crate::rt_v1::record_to_rt_map(arena, rec, TAG_TEXT, true, true) }
        }
        TAG_MAP | TAG_LEDGER => unsafe {
            crate::rt_v1::__faber_rt_v1_valor_get_map_or(arena, val, fallback)
        },
        _ => fallback,
    }
}

// ---------------------------------------------------------------------------
// Unsigned 64-bit dynamic value (`valor_u64`)
// ---------------------------------------------------------------------------

/// Box an unsigned 64-bit integer into an arena-owned `Present`, storing values
/// that fit signed `i64` as `TAG_INT` and values above `i64::MAX` as `TAG_U64`
/// (matching CLIF `dynamic.rs`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_valor_u64(arena: *const Arena, value: u64) -> *mut Present {
    let (tag, bits) = match i64::try_from(value) {
        Ok(signed) => (TAG_INT, signed),
        Err(_) => (TAG_U64, value.cast_signed()),
    };
    arena.put(Present { tag, bits })
}

/// Extract a `u64` from a non-negative `TAG_INT`, any `TAG_U64`, or an in-range
/// `TAG_INF` [`Present`], writing `1` to `ok_out` (if non-null) on success.
/// Otherwise writes `0` to `ok_out` and returns `fallback`.
///
/// # Safety
///
/// `val` is null or addresses a live [`Present`], and `ok_out` is null or
/// writable for one `i8`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_u64_or(
    _arena: *const Arena,
    val: *const Present,
    fallback: u64,
    ok_out: *mut i8,
) -> u64 {
    let parsed = match unsafe { val.as_ref() } {
        Some(p) if p.tag == TAG_INT => u64::try_from(p.bits).ok(),
        Some(p) if p.tag == TAG_U64 => Some(p.bits.cast_unsigned()),
        Some(p) if p.tag == TAG_INF => {
            let inf_ptr =
                std::ptr::with_exposed_provenance::<u8>(usize::try_from(p.bits).unwrap_or(0));
            if inf_ptr.is_null() {
                None
            } else {
                unsafe { crate::inf::magnus(inf_ptr) }.to_u64()
            }
        }
        _ => None,
    };
    if let Some(value) = parsed {
        if !ok_out.is_null() {
            unsafe { ok_out.write(1) };
        }
        value
    } else {
        if !ok_out.is_null() {
            unsafe { ok_out.write(0) };
        }
        fallback
    }
}

#[cfg(test)]
#[path = "rt_v1_instans_test.rs"]
mod tests;
