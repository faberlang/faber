//! Tagged runtime values: type tag constants, optionals (`Present`), records,
//! deep duplication, display formatting, equality, and ordering.

use std::collections::HashMap;

use radix_runtime_contract::clif_shapes::{
    FaberClifMatrixHeader, FaberClifRecordField, FaberClifRecordHeader,
};
use radix_runtime_contract::display::{display_bivalens, display_fractus};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::trap::text as trap_text;

use crate::arena::{Arena, ArenaBuf, ArenaPointer};
use crate::list::{List, list_new_from, list_order, list_ref};
use crate::map::{Map, map_equal, map_new_from_entries, map_text_with};
use crate::numeric::f64_to_f32;
use crate::packed_byte_list::{PackedByteList, packed_new_from, packed_order, packed_ref};
use crate::text::{text_bytes, text_new, text_str, text_string};
use crate::wide_limbs::{
    __faber_clif_v1_wide_limbs_box, alloc_present_wide, append_to_storage, rebase_wide_ptr,
    try_overwrite_in_place, wide_handle_words,
};
use crate::{bits_text, complex, dec, emit, exact_trap, inf, ins, regex_rt, with_tokens};

pub(crate) const TAG_INT: i32 = 0;
// Internal discriminator for the code pointer in a function object.
pub(crate) const TAG_FUNCTION_CODE: i32 = 32;
pub(crate) const TAG_U64: i32 = 24;
pub(crate) const TAG_FLOAT: i32 = 1;
/// A float cell of declared `f32` width: same payload law as [`TAG_FLOAT`],
/// rendered at single precision.
pub(crate) const TAG_FLOAT32: i32 = 18;

/// A float cell tag: `f64` or the `f32` carrier.
pub(crate) const fn is_float_tag(tag: i32) -> bool {
    tag == TAG_FLOAT || tag == TAG_FLOAT32
}
pub(crate) const TAG_BOOL: i32 = 2;
pub(crate) const TAG_TEXT: i32 = 3;
pub(crate) const TAG_BITS: i32 = 4;
/// Base tag for non-byte parameterized `bits[W]` cells (`100 + W` for `W ∈ 1..=63`).
pub(crate) const TAG_BITS_WIDTH_BASE: i32 = 100;

/// Bit width of a raw-bits runtime tag (`8`, `16`, `32`, `64`, or non-byte `1..=63`).
pub(crate) const fn bits_tag_width(tag: i32) -> Option<i32> {
    if tag >= TAG_BITS && tag < TAG_BITS + 4 {
        Some(8 << (tag - TAG_BITS))
    } else if tag > TAG_BITS_WIDTH_BASE && tag <= TAG_BITS_WIDTH_BASE + 63 {
        Some(tag - TAG_BITS_WIDTH_BASE)
    } else {
        None
    }
}

/// Whether `tag` carries a raw-bits pattern (`b8..b64` or parameterized `bits[W]`).
pub(crate) const fn is_bits_tag(tag: i32) -> bool {
    bits_tag_width(tag).is_some()
}
pub(crate) const TAG_LIST: i32 = 8;
/// A 1-byte-per-element packed byte list (`PackedByteList` handle).
pub(crate) const TAG_PACKED_BYTES: i32 = 33;
pub(crate) const TAG_TUPLE: i32 = 23;
pub(crate) const TAG_MATRIX: i32 = 25;
pub(crate) const TAG_STRUCT: i32 = 9;
pub(crate) const TAG_OPT: i32 = 10;
pub(crate) const TAG_MAP: i32 = 11;
pub(crate) const TAG_LEDGER: i32 = 21;
pub(crate) const TAG_CHAR: i32 = 12;
pub(crate) const TAG_MATCH: i32 = 13;
pub(crate) const TAG_REGEX: i32 = 14;
pub(crate) const TAG_DEC: i32 = 15;
pub(crate) const TAG_INF: i32 = 16;
pub(crate) const TAG_INS: i32 = 17;
pub(crate) const TAG_TENSOR: i32 = 19;
/// A flattened dense tensor carried by `valor`; unlike `TAG_TENSOR`, the payload is a List.
pub(crate) const TAG_TENSOR_VALUE: i32 = 22;
pub(crate) const TAG_UNIT: i32 = 20;
pub(crate) const TAG_PAGES: i32 = 28;
pub(crate) const TAG_COMPLEX: i32 = 29;
pub(crate) const TAG_WIDE_INT: i32 = 30;
pub(crate) const TAG_WIDE_BITS: i32 = 31;

/// A present optional payload.
#[repr(C)]
pub struct Present {
    pub(crate) tag: i32,
    pub(crate) bits: i64,
}

/// A register matrix: one homogeneous tag, literal extents, and a row-major
/// payload block of exactly `rows * columns` cells.
///
/// The leading scalar fields and `cells` buffer are [`FaberClifMatrixHeader`],
/// which generated code reads to access cells inline.
#[repr(C)]
pub struct Matrix {
    pub(crate) element_tag: i32,
    pub(crate) rows: i32,
    pub(crate) columns: i32,
    pub(crate) _pad: i32,
    pub(crate) cells: ArenaBuf<i64>,
}

const _: () = {
    assert!(std::mem::size_of::<FaberClifMatrixHeader>() == 40);
    assert!(std::mem::offset_of!(FaberClifMatrixHeader, element_tag) == 0);
    assert!(std::mem::offset_of!(FaberClifMatrixHeader, rows) == 4);
    assert!(std::mem::offset_of!(FaberClifMatrixHeader, columns) == 8);
    assert!(std::mem::offset_of!(FaberClifMatrixHeader, cells) == 16);
    assert!(std::mem::offset_of!(FaberClifMatrixHeader, len) == 24);
    assert!(std::mem::size_of::<Matrix>() == std::mem::size_of::<FaberClifMatrixHeader>());
    assert!(std::mem::offset_of!(Matrix, cells) == 16);
    assert!(std::mem::size_of::<Present>() == 16);
    assert!(std::mem::align_of::<Present>() == 8);
};

/// Read a nullable runtime cell without exposing its allocation layout.
///
/// # Safety
/// `handle` must be null or a live present optional allocation.
pub unsafe fn optional_cell(handle: *const Present) -> Option<(i32, i64)> {
    // SAFETY: the caller supplies a live optional handle or null.
    unsafe { handle.as_ref() }.map(|present| (present.tag, present.bits))
}

/// The named, tagged fields of a runtime record, in declaration order.
///
/// # Safety
/// `handle` is a live record handle (a `TAG_STRUCT` payload).
pub unsafe fn record_cells(handle: *const Record) -> Vec<(String, i32, i64)> {
    unsafe { &*handle }
        .fields
        .as_slice()
        .iter()
        .map(|field| (unsafe { text_string(field.name) }, field.tag, field.bits))
        .collect()
}

/// A runtime `genus` instance: its named, tagged fields in declaration order,
/// prefixed with `fields` so generated Cranelift code can access initialized
/// slots directly via [`FaberClifRecordHeader`].
#[repr(C)]
pub struct Record {
    pub(crate) fields: ArenaBuf<FaberClifRecordField>,
    /// Canonical field indexes in first-write order, used for literal display order.
    pub(crate) display_order: ArenaBuf<usize>,
    /// Record-owned contiguous storage for wide fixed-width field values (`W > 64`).
    pub(crate) wide_storage: ArenaBuf<u64>,
    pub(crate) name: *const u8,
    pub(crate) variant: bool,
}

const _: () = {
    assert!(std::mem::offset_of!(Record, fields) == 0);
    assert!(
        std::mem::size_of::<ArenaBuf<FaberClifRecordField>>()
            == std::mem::size_of::<FaberClifRecordHeader>()
    );
    assert!(
        std::mem::offset_of!(ArenaBuf<FaberClifRecordField>, items)
            == std::mem::offset_of!(FaberClifRecordHeader, fields)
    );
    assert!(
        std::mem::offset_of!(ArenaBuf<FaberClifRecordField>, length)
            == std::mem::offset_of!(FaberClifRecordHeader, len)
    );
    assert!(
        std::mem::offset_of!(ArenaBuf<FaberClifRecordField>, capacity)
            == std::mem::offset_of!(FaberClifRecordHeader, capacity)
    );
};

/// Display one element; text elements are quoted as the runner quotes them.
#[cfg(test)]
pub(crate) fn element_text(tag: i32, bits: i64) -> String {
    element_text_with(tag, bits, false, crate::default_tokens())
}

/// Display one element. In the typed display text is quoted; in the dynamic
/// (`valor`/`json`) display it is bare and maps sort their keys, all the way down,
/// as the runner's dynamic display does.
#[cfg(test)]
pub(crate) fn element_text_in(tag: i32, bits: i64, dynamic: bool) -> String {
    element_text_with(tag, bits, dynamic, crate::default_tokens())
}

/// Display one element using the active display tokens for the executing arena.
pub(crate) fn element_text_with(
    tag: i32,
    bits: i64,
    dynamic: bool,
    tokens: &DisplayTokens,
) -> String {
    let float = f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes()));
    match tag {
        TAG_TEXT | TAG_CHAR if dynamic => {
            text_str(unsafe { text_bytes(bits as *const u8) }).into_owned()
        }
        TAG_FLOAT => display_fractus(float),
        TAG_FLOAT32 => display_fractus(f64_to_f32(float)),
        TAG_U64 => u64::from_ne_bytes(bits.to_ne_bytes()).to_string(),
        TAG_BOOL => display_bivalens(bits != 0, tokens).to_owned(),
        TAG_TEXT => format!("{:?}", text_str(unsafe { text_bytes(bits as *const u8) })),
        TAG_CHAR => format!(
            "{:?}",
            text_str(unsafe { text_bytes(bits as *const u8) })
                .chars()
                .next()
                .unwrap_or_default()
        ),
        TAG_DEC => unsafe { dec::text(bits as *const u8) },
        TAG_INF => unsafe { inf::text(bits as *const u8) },
        TAG_INS => unsafe { ins::text(bits as *const u8) },
        TAG_COMPLEX => unsafe { complex::complex_text(bits as *const u8) },
        TAG_WIDE_INT | TAG_WIDE_BITS => unsafe { crate::wide_limbs::text(bits as *const u8) },
        TAG_MATCH => regex_rt::match_element_text(bits),
        TAG_REGEX => regex_rt::regex_element_text(bits),
        TAG_LIST | TAG_TENSOR_VALUE => {
            list_text_with(unsafe { list_ref(bits as *const List) }, dynamic, tokens)
        }
        TAG_PACKED_BYTES => packed_bytes_text_with(
            unsafe { packed_ref(bits as *const PackedByteList) },
            dynamic,
        ),
        TAG_MATRIX => matrix_flat_text_with(unsafe { &*(bits as *const Matrix) }, dynamic, tokens),
        TAG_TUPLE => format!(
            "{} {}",
            tokens.tuple,
            list_text_with(unsafe { list_ref(bits as *const List) }, false, tokens)
        ),
        TAG_STRUCT => match unsafe { (bits as *const Record).as_ref() } {
            // Plain-function shims store a zero env sentinel that must not be read
            // (`plain_function_value` in radix-mir-clif). Treat it as an empty record.
            None => "{}".to_owned(),
            Some(record) => record_text_with(record, dynamic, tokens),
        },
        TAG_TENSOR if dynamic => {
            list_text_with(unsafe { list_ref(bits as *const List) }, true, tokens)
        }
        TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
            Some(present) => element_text_with(present.tag, present.bits, dynamic, tokens),
            None => tokens.none.clone(),
        },
        TAG_MAP | TAG_LEDGER => map_text_with(unsafe { &*(bits as *const Map) }, dynamic, tokens),
        tag if is_bits_tag(tag) => {
            bits_tag_width(tag).map_or_else(|| bits.to_string(), |width| bits_text(bits, width))
        }
        _ => bits.to_string(),
    }
}

#[cfg(test)]
pub(crate) fn list_text(list: &List) -> String {
    list_text_with(list, false, crate::default_tokens())
}

pub(crate) fn list_text_with(list: &List, dynamic: bool, tokens: &DisplayTokens) -> String {
    // Function objects carry a dedicated code tag, independent of their environment.
    if list.items.len() == 2 {
        let (code_tag, _) = list.items[0];
        let (env_tag, _) = list.items[1];
        if code_tag == TAG_FUNCTION_CODE && env_tag == TAG_STRUCT {
            return "<closure>".to_owned();
        }
    }
    let parts: Vec<String> = list
        .items
        .iter()
        .map(|&(tag, bits)| element_text_with(tag, bits, dynamic, tokens))
        .collect();
    format!("[{}]", parts.join(", "))
}

/// Format a packed byte list: typed mode renders `b8` patterns (`bits_text`),
/// while dynamic (`valor`/`json`) mode renders decimal byte integers matching
/// `dynamic.rs`'s `TAG_BITS -> TAG_INT` list boxing rule.
pub(crate) fn packed_bytes_text_with(list: &PackedByteList, dynamic: bool) -> String {
    let parts: Vec<String> = list
        .items
        .as_slice()
        .iter()
        .map(|&byte| {
            if dynamic {
                byte.to_string()
            } else {
                bits_text(i64::from(byte), 8)
            }
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

pub(crate) fn record_text_with(record: &Record, dynamic: bool, tokens: &DisplayTokens) -> String {
    let name = text_str(unsafe { text_bytes(record.name) }).into_owned();
    if record.fields.is_empty() {
        return if dynamic || name.is_empty() {
            "{}".to_owned()
        } else if record.variant {
            name
        } else {
            format!("{name} {{}}")
        };
    }
    let parts: Vec<String> = record
        .display_order
        .as_slice()
        .iter()
        .filter_map(|&index| record.fields.get(index))
        .map(|entry| {
            let field = text_str(unsafe { text_bytes(entry.name) });
            if dynamic {
                format!(
                    "{field:?}: {}",
                    element_text_with(entry.tag, entry.bits, true, tokens)
                )
            } else {
                format!(
                    "{field} = {}",
                    element_text_with(entry.tag, entry.bits, false, tokens)
                )
            }
        })
        .collect();
    if dynamic {
        format!("{{{}}}", parts.join(", "))
    } else if name.is_empty() {
        format!("{{ {} }}", parts.join(", "))
    } else {
        format!("{name} {{ {} }}", parts.join(", "))
    }
}

#[cfg(test)]
pub(crate) fn record_text_in(record: &Record, dynamic: bool) -> String {
    record_text_with(record, dynamic, crate::default_tokens())
}

#[cfg(test)]
pub(crate) fn record_text(record: &Record) -> String {
    record_text_with(record, false, crate::default_tokens())
}

/// Tags whose `duplicate` performs a deep copy or arena re-box; every other tag
/// represents an immediate scalar or an immutable arena value whose bits copy
/// directly.
#[inline]
const fn needs_deep_duplicate(tag: i32) -> bool {
    matches!(
        tag,
        TAG_MAP
            | TAG_LEDGER
            | TAG_OPT
            | TAG_LIST
            | TAG_PACKED_BYTES
            | TAG_TUPLE
            | TAG_MATRIX
            | TAG_STRUCT
            | TAG_WIDE_INT
            | TAG_WIDE_BITS
    )
}

#[inline]
const fn is_wide_tag(tag: i32) -> bool {
    tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS
}

/// Deep-duplicate a runtime list or tuple directly into arena storage.
///
/// Scalar/immutable-only lists copy their tagged-cell run in one `ArenaBuf::from_slice`
/// without staging through a heap `Vec` or recursing per element. Nested-container lists
/// without wide elements likewise write straight into their destination `ArenaBuf`.
fn duplicate_list(
    arena: *const Arena,
    source: &List,
    memo: &mut HashMap<(i32, i64), i64>,
) -> *mut List {
    let src = source.items.as_slice();
    if source.wide_storage.is_empty() && !src.iter().any(|&(tag, _)| needs_deep_duplicate(tag)) {
        return arena.put(List {
            items: ArenaBuf::from_slice(arena, src),
            wide_storage: ArenaBuf::new(),
        });
    }
    if source.wide_storage.is_empty() && !src.iter().any(|&(tag, _)| is_wide_tag(tag)) {
        let mut items = ArenaBuf::with_capacity(arena, src.len());
        for &(tag, bits) in src {
            let copied_bits = if needs_deep_duplicate(tag) {
                duplicate_memo(arena, tag, bits, memo)
            } else {
                bits
            };
            items.push(arena, (tag, copied_bits));
        }
        return arena.put(List {
            items,
            wide_storage: ArenaBuf::new(),
        });
    }
    // `list_new_from` copies wide elements directly into the new list's `wide_storage`.
    let items: Vec<(i32, i64)> = src
        .iter()
        .map(|&(tag, bits)| {
            if is_wide_tag(tag) || !needs_deep_duplicate(tag) {
                (tag, bits)
            } else {
                (tag, duplicate_memo(arena, tag, bits, memo))
            }
        })
        .collect();
    list_new_from(arena, &items)
}

/// Deep-duplicate a runtime map, set, or ledger, copying scalar-only entry slices
/// straight into the arena without staging a temporary heap `Vec`.
fn duplicate_map(
    arena: *const Arena,
    source: &Map,
    memo: &mut HashMap<(i32, i64), i64>,
) -> *mut Map {
    let src = source.entries.as_slice();
    if source.wide_storage.is_empty()
        && !src
            .iter()
            .any(|&(kt, _, vt, _)| needs_deep_duplicate(kt) || needs_deep_duplicate(vt))
    {
        return arena.put(Map {
            set: source.set,
            ledger: source.ledger,
            entries: ArenaBuf::from_slice(arena, src),
            wide_storage: ArenaBuf::new(),
            slots: ArenaBuf::new(),
            index_mask: 0,
            indexed_len: 0,
        });
    }
    if source.wide_storage.is_empty()
        && !src
            .iter()
            .any(|&(kt, _, vt, _)| is_wide_tag(kt) || is_wide_tag(vt))
    {
        let mut entries = ArenaBuf::with_capacity(arena, src.len());
        for &(kt, kb, vt, vb) in src {
            let key_bits = if needs_deep_duplicate(kt) {
                duplicate_memo(arena, kt, kb, memo)
            } else {
                kb
            };
            let val_bits = if needs_deep_duplicate(vt) {
                duplicate_memo(arena, vt, vb, memo)
            } else {
                vb
            };
            entries.push(arena, (kt, key_bits, vt, val_bits));
        }
        return arena.put(Map {
            set: source.set,
            ledger: source.ledger,
            entries,
            wide_storage: ArenaBuf::new(),
            slots: ArenaBuf::new(),
            index_mask: 0,
            indexed_len: 0,
        });
    }
    // `map_new_from_entries` copies wide keys and values directly into the
    // new container's own `wide_storage`.
    let entries: Vec<(i32, i64, i32, i64)> = src
        .iter()
        .map(|&(kt, kb, vt, vb)| {
            let key_bits = if is_wide_tag(kt) || !needs_deep_duplicate(kt) {
                kb
            } else {
                duplicate_memo(arena, kt, kb, memo)
            };
            let val_bits = if is_wide_tag(vt) || !needs_deep_duplicate(vt) {
                vb
            } else {
                duplicate_memo(arena, vt, vb, memo)
            };
            (kt, key_bits, vt, val_bits)
        })
        .collect();
    map_new_from_entries(arena, source.set, source.ledger, &entries)
}

pub(crate) fn duplicate(arena: *const Arena, tag: i32, bits: i64) -> i64 {
    duplicate_memo(arena, tag, bits, &mut HashMap::new())
}

fn duplicate_memo(
    arena: *const Arena,
    tag: i32,
    bits: i64,
    memo: &mut HashMap<(i32, i64), i64>,
) -> i64 {
    let tracked = bits != 0
        && matches!(
            tag,
            TAG_MAP
                | TAG_LEDGER
                | TAG_OPT
                | TAG_LIST
                | TAG_PACKED_BYTES
                | TAG_TUPLE
                | TAG_STRUCT
                | TAG_MATRIX
        );
    if tracked && let Some(&copy) = memo.get(&(tag, bits)) {
        return copy;
    }
    let copied = match tag {
        TAG_MAP | TAG_LEDGER => {
            let source = unsafe { &*(bits as *const Map) };
            duplicate_map(arena, source, memo) as i64
        }
        TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
            Some(present) if is_wide_tag(present.tag) => unsafe {
                alloc_present_wide(arena, present.tag, present.bits as *const u8, 0) as i64
            },
            Some(present) => arena.put(Present {
                tag: present.tag,
                bits: if needs_deep_duplicate(present.tag) {
                    duplicate_memo(arena, present.tag, present.bits, memo)
                } else {
                    present.bits
                },
            }) as i64,
            None => 0,
        },
        TAG_LIST | TAG_TUPLE => {
            let source = unsafe { list_ref(bits as *const List) };
            duplicate_list(arena, source, memo) as i64
        }
        TAG_PACKED_BYTES => {
            let source = unsafe { packed_ref(bits as *const PackedByteList) };
            packed_new_from(arena, source.items.as_slice()) as i64
        }
        TAG_MATRIX => {
            let source = unsafe { &*(bits as *const Matrix) };
            duplicate_matrix(arena, source, memo) as i64
        }
        TAG_STRUCT if bits == 0 => 0,
        TAG_STRUCT => {
            let source = unsafe { &*(bits as *const Record) };
            let mut wide_words = 0_usize;
            for field in source.fields.as_slice() {
                if field.initialized != 0 && is_wide_tag(field.tag) {
                    wide_words += unsafe { wide_handle_words(field.bits as *const u8) };
                }
            }
            let mut wide_storage = if wide_words > 0 {
                ArenaBuf::with_capacity(arena, wide_words)
            } else {
                ArenaBuf::new()
            };
            let mut fields: ArenaBuf<FaberClifRecordField> =
                ArenaBuf::with_capacity(arena, source.fields.len());
            for field in source.fields.as_slice() {
                let bits = if field.initialized != 0 && is_wide_tag(field.tag) {
                    let (slot_ptr, rebased) = unsafe {
                        append_to_storage(arena, &mut wide_storage, field.bits as *const u8, 0)
                    };
                    if let Some(rebase) = rebased {
                        for existing in fields.as_mut_slice() {
                            if existing.initialized != 0 && is_wide_tag(existing.tag) {
                                rebase_wide_ptr(&mut existing.bits, rebase);
                            }
                        }
                    }
                    slot_ptr as i64
                } else if needs_deep_duplicate(field.tag) {
                    duplicate_memo(arena, field.tag, field.bits, memo)
                } else {
                    field.bits
                };
                fields.push(
                    arena,
                    FaberClifRecordField {
                        name: field.name,
                        tag: field.tag,
                        initialized: field.initialized,
                        bits,
                    },
                );
            }
            arena.put(Record {
                fields,
                display_order: ArenaBuf::from_slice(arena, source.display_order.as_slice()),
                wide_storage,
                name: source.name,
                variant: source.variant,
            }) as i64
        }
        TAG_WIDE_INT | TAG_WIDE_BITS => unsafe {
            __faber_clif_v1_wide_limbs_box(arena, bits as *const u8) as i64
        },
        _ => bits,
    };
    if tracked {
        memo.insert((tag, bits), copied);
    }
    copied
}

/// Deep copy of a list or record value; other values copy as themselves.
///
/// # Safety
///
/// `bits` is a live handle of the kind `tag` names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_duplicate(
    arena: *const Arena,
    tag: i32,
    bits: i64,
) -> i64 {
    duplicate(arena, tag, bits)
}

/// Box a present optional payload.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_opt_some(
    arena: *const Arena,
    tag: i32,
    bits: i64,
) -> *const Present {
    arena.put(Present { tag, bits })
}

/// Box a present optional or union payload carrying a fixed-width wide value (`W > 64`)
/// directly inside one optional-owned `Present + inline wide limbs` allocation.
///
/// # Safety
///
/// `arena` is live and `src` is null or points to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_opt_some_wide(
    arena: *const Arena,
    tag: i32,
    src: *const u8,
    bits: i32,
) -> *const Present {
    let dst_bits = u16::try_from(bits).unwrap_or(0);
    unsafe { alloc_present_wide(arena, tag, src, dst_bits) }
}

/// Payload bits of a present optional; none ends the run.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_opt_bits(
    _arena: *const Arena,
    handle: *const Present,
) -> i64 {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        exact_trap(trap_text::UNWRAP_OF_NIHIL);
    };
    present.bits
}

/// Payload bits, or `fallback` when none.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_opt_bits_or(
    _arena: *const Arena,
    handle: *const Present,
    fallback: i64,
) -> i64 {
    unsafe { handle.as_ref() }.map_or(fallback, |present| present.bits)
}

/// Optional equality.
///
/// # Safety
///
/// Both are null or present optionals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_opt_eq(
    _arena: *const Arena,
    left: *const Present,
    right: *const Present,
) -> i8 {
    match unsafe { (left.as_ref(), right.as_ref()) } {
        (None, None) => 1,
        (Some(a), Some(b)) => i8::from(tagged_value_equal(a.tag, a.bits, b.tag, b.bits)),
        _ => 0,
    }
}

fn opt_top_text_with(handle: *const Present, dynamic: bool, tokens: &DisplayTokens) -> String {
    match unsafe { handle.as_ref() } {
        None => tokens.none.clone(),
        Some(present) if present.tag == TAG_TEXT || present.tag == TAG_CHAR => {
            text_str(unsafe { text_bytes(present.bits as *const u8) }).into_owned()
        }
        Some(present) => element_text_with(present.tag, present.bits, dynamic, tokens),
    }
}

/// Print one optional line.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_opt(
    arena: *const Arena,
    stream: i32,
    handle: *const Present,
    dynamic: i32,
) {
    with_tokens(arena, |tokens| {
        emit(stream, &opt_top_text_with(handle, dynamic != 0, tokens));
    });
}

/// Render an optional as text.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_opt(
    arena: *const Arena,
    handle: *const Present,
    dynamic: i32,
) -> *const u8 {
    let rendered = with_tokens(arena, |tokens| {
        opt_top_text_with(handle, dynamic != 0, tokens)
    });
    text_new(arena, rendered.as_bytes())
}

/// Render a union member, using the coded display for built-in fault records.
///
/// # Safety
/// `handle` is null or a live tagged payload and `arena` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_union(
    arena: *const Arena,
    handle: *const Present,
    dynamic: i32,
) -> *const u8 {
    if let Some(present) = unsafe { handle.as_ref() }
        && present.tag == TAG_STRUCT
        && let Some(record) = unsafe { (present.bits as *const Record).as_ref() }
        && let Some(text) = crate::record_fault_display(record)
    {
        return text_new(arena, text.as_bytes());
    }
    let rendered = with_tokens(arena, |tokens| {
        opt_top_text_with(handle, dynamic != 0, tokens)
    });
    text_new(arena, rendered.as_bytes())
}

/// New empty record.
///
/// # Safety
///
/// `name` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_new(
    arena: *const Arena,
    name: *const u8,
    variant: i32,
) -> *mut Record {
    arena.put(Record {
        fields: ArenaBuf::new(),
        display_order: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
        name,
        variant: variant != 0,
    })
}

/// New empty record with pre-reserved field capacity and record-owned contiguous wide storage.
///
/// # Safety
///
/// `name` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_new_wide(
    arena: *const Arena,
    name: *const u8,
    variant: i32,
    field_capacity: i64,
    wide_words: i64,
) -> *mut Record {
    let field_cap = usize::try_from(field_capacity).unwrap_or(0);
    let word_cap = usize::try_from(wide_words).unwrap_or(0);
    arena.put(Record {
        fields: ArenaBuf::with_capacity(arena, field_cap),
        display_order: ArenaBuf::with_capacity(arena, field_cap),
        wide_storage: ArenaBuf::with_capacity(arena, word_cap),
        name,
        variant: variant != 0,
    })
}

fn record_equal(left: &Record, right: &Record) -> bool {
    (unsafe { text_bytes(left.name) == text_bytes(right.name) })
        && left.fields.len() == right.fields.len()
        && left
            .fields
            .iter()
            .zip(&right.fields)
            .all(|(a, b)| tagged_value_equal(a.tag, a.bits, b.tag, b.bits))
}

/// Structural equality of two records or variants.
///
/// # Safety
///
/// Both are live runtime records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_eq(
    _arena: *const Arena,
    left: *const Record,
    right: *const Record,
) -> i8 {
    i8::from(record_equal(unsafe { &*left }, unsafe { &*right }))
}

/// Set (or extend to) field `index`.
///
/// # Safety
///
/// `record` is a live runtime record and `field` a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_set(
    arena: *const Arena,
    record: *mut Record,
    index: i64,
    field: *const u8,
    tag: i32,
    bits: i64,
) {
    let record = unsafe { &mut *record };
    let index = usize::try_from(index).unwrap_or(0);
    if record.fields.len() <= index {
        record.fields.resize(
            arena,
            index + 1,
            FaberClifRecordField {
                name: field,
                tag: 0,
                initialized: 0,
                bits: 0,
            },
        );
    }
    if record.fields[index].initialized == 0 {
        record.display_order.push(arena, index);
    }
    record.fields.set(
        index,
        FaberClifRecordField {
            name: field,
            tag,
            initialized: 1,
            bits,
        },
    );
}

/// Store a wide fixed-width field into `record` using record-owned `wide_storage`.
/// Overwrites initialized wide fields in place with zero arena allocation.
///
/// # Safety
///
/// `record` is a live runtime record, `field` is a well-formed text, and `src` points
/// to an initialized wide value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_set_wide(
    arena: *const Arena,
    record: *mut Record,
    index: i64,
    field: *const u8,
    tag: i32,
    src: *const u8,
    bits: i32,
) {
    let record = unsafe { &mut *record };
    let index = usize::try_from(index).unwrap_or(0);
    let dst_bits = u16::try_from(bits).unwrap_or(0);
    if let Some(existing) = record.fields.as_mut_slice().get_mut(index)
        && existing.initialized != 0
        && (existing.tag == TAG_WIDE_INT || existing.tag == TAG_WIDE_BITS)
        && unsafe { try_overwrite_in_place(existing.bits as *mut u8, src, dst_bits) }
    {
        existing.name = field;
        existing.tag = tag;
        return;
    }
    if record.fields.len() <= index {
        record.fields.resize(
            arena,
            index + 1,
            FaberClifRecordField {
                name: field,
                tag: 0,
                initialized: 0,
                bits: 0,
            },
        );
    }
    if record.fields[index].initialized == 0 {
        record.display_order.push(arena, index);
    }
    let (slot_ptr, rebased) =
        unsafe { append_to_storage(arena, &mut record.wide_storage, src, dst_bits) };
    if let Some(rebase) = rebased {
        for existing in record.fields.as_mut_slice() {
            if existing.initialized != 0
                && (existing.tag == TAG_WIDE_INT || existing.tag == TAG_WIDE_BITS)
            {
                rebase_wide_ptr(&mut existing.bits, rebase);
            }
        }
    }
    record.fields.set(
        index,
        FaberClifRecordField {
            name: field,
            tag,
            initialized: 1,
            bits: slot_ptr as i64,
        },
    );
}

/// Field bits at `index`.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_get(
    _arena: *const Arena,
    record: *const Record,
    index: i64,
) -> i64 {
    let record = unsafe { &*record };
    usize::try_from(index)
        .ok()
        .and_then(|at| record.fields.get(at))
        .map_or(0, |field| field.bits)
}

/// Print one record line.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_record(
    arena: *const Arena,
    stream: i32,
    record: *const Record,
) {
    with_tokens(arena, |tokens| {
        emit(
            stream,
            &record_text_with(unsafe { &*record }, false, tokens),
        );
    });
}

/// Render a record as text.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_record(
    arena: *const Arena,
    record: *const Record,
) -> *const u8 {
    let rendered = with_tokens(arena, |tokens| {
        record_text_with(unsafe { &*record }, false, tokens)
    });
    text_new(arena, rendered.as_bytes())
}

fn matrix_flat_text_with(matrix: &Matrix, dynamic: bool, tokens: &DisplayTokens) -> String {
    let parts: Vec<String> = matrix
        .cells
        .iter()
        .map(|&bits| element_text_with(matrix.element_tag, bits, dynamic, tokens))
        .collect();
    format!("[{}]", parts.join(", "))
}

fn duplicate_matrix(
    arena: *const Arena,
    source: &Matrix,
    memo: &mut HashMap<(i32, i64), i64>,
) -> *mut Matrix {
    let cells = if needs_deep_duplicate(source.element_tag) {
        let mut cells = ArenaBuf::with_capacity(arena, source.cells.len());
        for &bits in source.cells.iter() {
            cells.push(arena, duplicate_memo(arena, source.element_tag, bits, memo));
        }
        cells
    } else {
        ArenaBuf::from_slice(arena, source.cells.as_slice())
    };
    arena.put(Matrix {
        element_tag: source.element_tag,
        rows: source.rows,
        columns: source.columns,
        _pad: 0,
        cells,
    })
}

/// New row-major register matrix with zero-filled cells: (rows, columns, element tag).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_matrix_new(
    arena: *const Arena,
    rows: i64,
    columns: i64,
    element_tag: i32,
) -> *mut Matrix {
    let rows = u32::try_from(rows).unwrap_or(0);
    let columns = u32::try_from(columns).unwrap_or(0);
    let count = usize::try_from(u64::from(rows) * u64::from(columns)).unwrap_or(0);
    arena.put(Matrix {
        element_tag,
        rows: i32::try_from(rows).unwrap_or(i32::MAX),
        columns: i32::try_from(columns).unwrap_or(i32::MAX),
        _pad: 0,
        cells: ArenaBuf::filled(arena, count, 0),
    })
}

/// Structural equality of two register matrices: element-wise over row-major cells.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_matrix_eq(
    _arena: *const Arena,
    left: *const Matrix,
    right: *const Matrix,
) -> i8 {
    i8::from(element_equal(TAG_MATRIX, left as i64, right as i64))
}

/// Three-way order of two register matrices: lexicographic over row-major cells.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_matrix_compare(
    _arena: *const Arena,
    left: *const Matrix,
    right: *const Matrix,
) -> i64 {
    element_order(TAG_MATRIX, left as i64, right as i64) as i64
}

/// The runner's float equality is the exact `==` on the reconstructed bits
/// (signed zero ties compare equal), not an epsilon compare.
#[allow(clippy::float_cmp)]
pub(crate) fn element_equal(tag: i32, left: i64, right: i64) -> bool {
    match tag {
        tag if is_float_tag(tag) => {
            f64::from_bits(u64::from_ne_bytes(left.to_ne_bytes()))
                == f64::from_bits(u64::from_ne_bytes(right.to_ne_bytes()))
        }
        TAG_TEXT | TAG_CHAR => unsafe {
            text_bytes(left as *const u8) == text_bytes(right as *const u8)
        },
        TAG_DEC => unsafe { dec::order(left as *const u8, right as *const u8) }.is_eq(),
        TAG_INF => unsafe { inf::order(left as *const u8, right as *const u8) }.is_eq(),
        TAG_INS => unsafe { ins::order(left as *const u8, right as *const u8) }.is_eq(),
        TAG_COMPLEX => unsafe { complex::complex_eq(left as *const u8, right as *const u8) },
        TAG_WIDE_INT | TAG_WIDE_BITS => unsafe {
            crate::wide_limbs::equal(left as *const u8, right as *const u8)
        },
        TAG_MATCH => regex_rt::match_element_equal(left, right),
        TAG_REGEX => regex_rt::regex_element_equal(left, right),
        TAG_MAP | TAG_LEDGER => unsafe {
            map_equal(
                &*(left as *const Map),
                &*(right as *const Map),
                tag == TAG_LEDGER,
            )
        },
        TAG_STRUCT => unsafe {
            record_equal(&*(left as *const Record), &*(right as *const Record))
        },
        TAG_MATRIX => unsafe {
            let (left, right) = (&*(left as *const Matrix), &*(right as *const Matrix));
            left.element_tag == right.element_tag
                && left.rows == right.rows
                && left.columns == right.columns
                && left.cells.len() == right.cells.len()
                && left
                    .cells
                    .iter()
                    .zip(right.cells.iter())
                    .all(|(&a, &b)| element_equal(left.element_tag, a, b))
        },
        TAG_LIST | TAG_TUPLE => unsafe {
            let (left, right) = (
                list_ref(left as *const List),
                list_ref(right as *const List),
            );
            left.items.len() == right.items.len()
                && left
                    .items
                    .iter()
                    .zip(&right.items)
                    .all(|(a, b)| tagged_value_equal(a.0, a.1, b.0, b.1))
        },
        TAG_PACKED_BYTES => unsafe {
            let (left, right) = (
                packed_ref(left as *const PackedByteList),
                packed_ref(right as *const PackedByteList),
            );
            left.items.as_slice() == right.items.as_slice()
        },
        TAG_OPT => unsafe {
            match (
                (left as *const Present).as_ref(),
                (right as *const Present).as_ref(),
            ) {
                (None, None) => true,
                (Some(a), Some(b)) => tagged_value_equal(a.tag, a.bits, b.tag, b.bits),
                _ => false,
            }
        },
        _ => left == right,
    }
}

/// Compare two tagged runtime values, treating `TAG_PACKED_BYTES` and a
/// `TAG_LIST` of matching `TAG_BITS` byte cells as structurally equal.
pub(crate) fn tagged_value_equal(left_tag: i32, left: i64, right_tag: i32, right: i64) -> bool {
    if left_tag == right_tag {
        return element_equal(left_tag, left, right);
    }
    match (left_tag, right_tag) {
        (TAG_PACKED_BYTES, TAG_LIST) => unsafe {
            packed_equals_list(
                packed_ref(left as *const PackedByteList),
                list_ref(right as *const List),
            )
        },
        (TAG_LIST, TAG_PACKED_BYTES) => unsafe {
            packed_equals_list(
                packed_ref(right as *const PackedByteList),
                list_ref(left as *const List),
            )
        },
        _ => false,
    }
}

fn packed_equals_list(packed: &PackedByteList, list: &List) -> bool {
    let bytes = packed.items.as_slice();
    bytes.len() == list.items.len()
        && bytes
            .iter()
            .zip(list.items.as_slice())
            .all(|(&byte, &(tag, bits))| tag == TAG_BITS && bits == i64::from(byte))
}

pub(crate) fn element_order(tag: i32, left: i64, right: i64) -> std::cmp::Ordering {
    match tag {
        tag if is_float_tag(tag) => f64::from_bits(u64::from_ne_bytes(left.to_ne_bytes()))
            .total_cmp(&f64::from_bits(u64::from_ne_bytes(right.to_ne_bytes()))),
        TAG_TEXT | TAG_CHAR => unsafe {
            text_bytes(left as *const u8).cmp(text_bytes(right as *const u8))
        },
        TAG_DEC => unsafe { dec::order(left as *const u8, right as *const u8) },
        TAG_INF => unsafe { inf::order(left as *const u8, right as *const u8) },
        TAG_WIDE_INT | TAG_WIDE_BITS => unsafe {
            crate::wide_limbs::order(left as *const u8, right as *const u8)
        },
        TAG_INS => unsafe { ins::order(left as *const u8, right as *const u8) },
        TAG_INT => left.cmp(&right),
        tag if tag == TAG_U64 || is_bits_tag(tag) => {
            u64::from_ne_bytes(left.to_ne_bytes()).cmp(&u64::from_ne_bytes(right.to_ne_bytes()))
        }
        TAG_OPT => unsafe {
            match (
                (left as *const Present).as_ref(),
                (right as *const Present).as_ref(),
            ) {
                (None, None) => std::cmp::Ordering::Equal,
                (None, Some(_)) => std::cmp::Ordering::Less,
                (Some(_), None) => std::cmp::Ordering::Greater,
                (Some(a), Some(b)) => a
                    .tag
                    .cmp(&b.tag)
                    .then_with(|| element_order(a.tag, a.bits, b.bits)),
            }
        },
        TAG_MATRIX => unsafe {
            let (left, right) = (&*(left as *const Matrix), &*(right as *const Matrix));
            left.rows
                .cmp(&right.rows)
                .then(left.columns.cmp(&right.columns))
                .then(left.element_tag.cmp(&right.element_tag))
                .then_with(|| {
                    left.cells
                        .iter()
                        .zip(right.cells.iter())
                        .map(|(&a, &b)| element_order(left.element_tag, a, b))
                        .find(|order| !order.is_eq())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        },
        TAG_LIST | TAG_TUPLE => unsafe {
            list_order(
                list_ref(left as *const List),
                list_ref(right as *const List),
            )
        },
        TAG_PACKED_BYTES => unsafe {
            packed_order(
                packed_ref(left as *const PackedByteList),
                packed_ref(right as *const PackedByteList),
            )
        },
        _ => left.cmp(&right),
    }
}

pub(crate) fn present_box(arena: *const Arena, item: Option<(i32, i64)>) -> *const Present {
    match item {
        Some((tag, bits)) if tag == TAG_WIDE_INT || tag == TAG_WIDE_BITS => unsafe {
            alloc_present_wide(arena, tag, bits as *const u8, 0)
        },
        Some((tag, bits)) => arena.put(Present { tag, bits }),
        None => std::ptr::null(),
    }
}

/// Whether a boxed payload carries `tag`; null (a none) never does.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_union_has_tag(
    _arena: *const Arena,
    handle: *const Present,
    tag: i32,
) -> i8 {
    i8::from(unsafe { handle.as_ref() }.is_some_and(|present| present.tag == tag))
}

/// Whether a record is a `genus` instance (`variant` zero) or a `discretio`
/// variant (`variant` nonzero) named `name`.
///
/// # Safety
///
/// `record` is a live runtime record; `name` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_is_named(
    _arena: *const Arena,
    record: *const Record,
    name: *const u8,
    variant: i32,
) -> i8 {
    let record = unsafe { &*record };
    i8::from(
        record.variant == (variant != 0) && unsafe { text_bytes(record.name) == text_bytes(name) },
    )
}

/// Whether a boxed payload is a `genus` instance named `name`.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_union_is_struct(
    _arena: *const Arena,
    handle: *const Present,
    name: *const u8,
) -> i8 {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if present.tag != TAG_STRUCT {
        return 0;
    }
    let record = unsafe { &*(present.bits as *const Record) };
    i8::from(!record.variant && unsafe { text_bytes(record.name) == text_bytes(name) })
}

/// Whether a boxed payload is a variant with the supplied name.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_union_is_variant(
    _arena: *const Arena,
    handle: *const Present,
    name: *const u8,
) -> i8 {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if present.tag != TAG_STRUCT {
        return 0;
    }
    let record = unsafe { &*(present.bits as *const Record) };
    i8::from(record.variant && unsafe { text_bytes(record.name) == text_bytes(name) })
}

#[cfg(test)]
#[path = "values_test.rs"]
mod values_test;
