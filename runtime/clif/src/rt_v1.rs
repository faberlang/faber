//! Versioned `faber-rt-v1` C ABI facade over `runtime/clif` and `faber-leaf`.
//!
//! `radix-lir-lower` emits neutral `__faber_rt_v1_*` imports with an explicit
//! leading `arena: *const Arena` parameter (`LowerConfig::canonical()`). This
//! module adapts those contracts directly onto `runtime/clif`'s existing arena,
//! trap, text, list, map, dynamic-value (`Present`), and `sermo` machinery with
//! no global mutable state and no duplicate runtime implementation.
//!
//! # Static Handle Layout Parity
//!
//! * **Text (`HandleKind::Text`)**: `[len: i64 (LE), utf8_bytes...]` (8-byte
//!   aligned), matching `radix-lir-lower`'s `DataTable::intern_text` byte-for-byte
//!   with `runtime/clif/src/text.rs`'s inline text layout (`word0 >= 0`).
//! * **Bytes (`HandleKind::Bytes`)**: `[len: i64 (LE), raw_bytes...]` (8-byte
//!   aligned), matching `DataTable::intern_bytes`.
//! * **ASCII (`HandleKind::Ascii`)**: NUL-terminated `[ascii_bytes..., 0u8]`
//!   (1-byte aligned), matching `DataTable::intern_ascii`.

use std::ffi::{CStr, c_char};
use std::io::Write;

use radix_runtime_contract::fault_codes::fault_code;
use radix_runtime_contract::trap::{
    ABORT_LINE_PREFIX, TRAP_LINE_PREFIX, Trap, TrapKind, abort_exit_status,
    arithmetic_fault_for_text, exit_status, trap_line,
};

use crate::arena::{Arena, ArenaPointer};
use crate::format_rt::{__faber_clif_v1_format_dec, __faber_clif_v1_format_inf};
use crate::list::{
    __faber_clif_v1_list_get, __faber_clif_v1_list_len, __faber_clif_v1_list_new,
    __faber_clif_v1_list_push, __faber_clif_v1_list_set, List, list_new_from, list_ref,
};
use crate::map::{
    __faber_clif_v1_map_get, __faber_clif_v1_map_new, __faber_clif_v1_map_set, Map,
    map_new_from_entries,
};
use crate::sermo::{
    __faber_clif_v1_sermo_close, __faber_clif_v1_sermo_close_error,
    __faber_clif_v1_sermo_close_failed, __faber_clif_v1_sermo_failed,
    __faber_clif_v1_sermo_fault_message, __faber_clif_v1_sermo_fault_record,
    __faber_clif_v1_sermo_finish, __faber_clif_v1_sermo_flush, __faber_clif_v1_sermo_id,
    __faber_clif_v1_sermo_integer_status, __faber_clif_v1_sermo_materialize_bytes,
    __faber_clif_v1_sermo_materialize_integer, __faber_clif_v1_sermo_materialize_strs,
    __faber_clif_v1_sermo_materialize_text, __faber_clif_v1_sermo_materialize_valor,
    __faber_clif_v1_sermo_open, __faber_clif_v1_sermo_open_handler, __faber_clif_v1_sermo_receive,
    __faber_clif_v1_sermo_route, __faber_clif_v1_sermo_send,
    __faber_clif_v1_sermo_set_handler_error, __faber_clif_v1_sermo_set_handler_reply,
    __faber_clif_v1_sermo_set_opener_valor, __faber_clif_v1_sermo_text,
};
use crate::text::{
    __faber_clif_v1_text_concat, __faber_clif_v1_text_debug, __faber_clif_v1_text_eq,
    __faber_clif_v1_text_from_i64, empty_text_handle, text_bytes, text_new, text_str,
};
use crate::values::{
    __faber_clif_v1_text_from_opt, Present, Record, TAG_BITS, TAG_BOOL, TAG_FLOAT, TAG_FLOAT32,
    TAG_INF, TAG_INS, TAG_INT, TAG_LEDGER, TAG_LIST, TAG_MAP, TAG_OPT, TAG_STRUCT, TAG_TEXT,
    TAG_U64, TAG_UNIT, TAG_WIDE_INT, is_bits_tag, is_float_tag,
};
use crate::{
    __faber_clif_v1_conversion_fault_text, __faber_clif_v1_float_store_message,
    __faber_clif_v1_main, __faber_clif_v1_set_display_tokens, __faber_clif_v1_text_from_bits,
    __faber_clif_v1_text_from_bool, __faber_clif_v1_text_from_f64,
    __faber_clif_v1_text_tuple_prefix, __faber_clif_v1_trap_conversion_status,
    __faber_clif_v1_trap_float_store, __faber_clif_v1_trap_store, __faber_clif_v1_trap_store_wide,
    Incipit, emit, flush, with_tokens,
};

// Mirrors `radix_abi::TRAP_KIND_*` (runtime crates cannot depend on `radix-abi`),
// extended with LIR `Term::Trap` kinds emitted by direct native backends.
pub(crate) const TRAP_KIND_PROGRAM_LOGIC: i32 = 0;
pub(crate) const TRAP_KIND_CONVERSION: i32 = 1;
pub(crate) const TRAP_KIND_ABORT: i32 = 2;
pub(crate) const TRAP_KIND_LIR_STORE_OVERFLOW: i32 = 3;
pub(crate) const TRAP_KIND_LIR_DIV_BY_ZERO: i32 = 4;
pub(crate) const TRAP_KIND_LIR_INDEX_OOB: i32 = 5;
pub(crate) const TRAP_KIND_LIR_UNHANDLED_ERROR: i32 = 6;

// Mirrors `radix_abi::VALOR_CLASS_*`.
pub(crate) const VALOR_CLASS_NIHIL: i32 = 1;
pub(crate) const VALOR_CLASS_BIVALENS: i32 = 2;
pub(crate) const VALOR_CLASS_NUMERUS: i32 = 3;
pub(crate) const VALOR_CLASS_FRACTUS: i32 = 4;
pub(crate) const VALOR_CLASS_TEXTUS: i32 = 5;
pub(crate) const VALOR_CLASS_OCTETI: i32 = 6;
pub(crate) const VALOR_CLASS_LISTA: i32 = 7;
pub(crate) const VALOR_CLASS_TABULA: i32 = 8;
pub(crate) const VALOR_CLASS_INSTANS: i32 = 9;
pub(crate) const VALOR_CLASS_GENUS: i32 = 10;

/// Arena-owned `faber-rt-v1` array wrapper preserving the declared `VALUE_KIND_*`
/// element tag alongside the underlying [`List`] without altering `List`'s ABI layout.
#[repr(C)]
pub struct RtArray {
    pub(crate) elem_tag: i32,
    pub(crate) list: *mut List,
}

const _: () = {
    use radix_runtime_contract::clif_shapes::FaberRtV1ArrayHeader;
    assert!(std::mem::size_of::<RtArray>() == std::mem::size_of::<FaberRtV1ArrayHeader>());
    assert!(std::mem::align_of::<RtArray>() == std::mem::align_of::<FaberRtV1ArrayHeader>());
    assert!(
        std::mem::offset_of!(RtArray, elem_tag)
            == std::mem::offset_of!(FaberRtV1ArrayHeader, elem_tag)
    );
    assert!(
        std::mem::offset_of!(RtArray, list) == std::mem::offset_of!(FaberRtV1ArrayHeader, list)
    );
};

/// Arena-owned `faber-rt-v1` map wrapper preserving declared `VALUE_KIND_*` key and
/// value tags alongside the underlying [`Map`].
#[repr(C)]
pub struct RtMap {
    pub(crate) key_tag: i32,
    pub(crate) val_tag: i32,
    pub(crate) map: *mut Map,
    pub(crate) key_desc: *const u8,
    pub(crate) key_desc_required: bool,
}

const KEY_DESC_LEAF: u32 = 1;
const KEY_DESC_STRUCT: u32 = 2;
const KEY_DESC_OPTION: u32 = 3;
const KEY_DESC_DEREF_PTR: u32 = 4;
const KEY_DESC_ROOT_MAGNUS: u32 = 5;
const KEY_DESC_TAGGED: u32 = 6;

fn desc_read_u32(desc: *const u8, cursor: &mut usize) -> u32 {
    let val = unsafe { desc.add(*cursor).cast::<u32>().read_unaligned() };
    *cursor += 4;
    u32::from_le(val)
}

unsafe fn key_desc_eq_at(desc: *const u8, cursor: &mut usize, a: *const u8, b: *const u8) -> bool {
    match desc_read_u32(desc, cursor) {
        KEY_DESC_LEAF => {
            let kind = desc_read_u32(desc, cursor);
            match kind {
                1 => unsafe { (*a != 0) == (*b != 0) },
                2 | 9 => unsafe { *a == *b },
                8 | 10 => unsafe {
                    a.cast::<u16>().read_unaligned() == b.cast::<u16>().read_unaligned()
                },
                3 | 11 => unsafe {
                    a.cast::<u32>().read_unaligned() == b.cast::<u32>().read_unaligned()
                },
                4 | 12 => unsafe {
                    a.cast::<u64>().read_unaligned() == b.cast::<u64>().read_unaligned()
                },
                5 => unsafe {
                    let la = f32::from_bits(a.cast::<u32>().read_unaligned());
                    let lb = f32::from_bits(b.cast::<u32>().read_unaligned());
                    la == lb
                },
                6 => unsafe {
                    let la = f64::from_bits(a.cast::<u64>().read_unaligned());
                    let lb = f64::from_bits(b.cast::<u64>().read_unaligned());
                    la == lb
                },
                14 => unsafe {
                    let pa = a.cast::<*const u8>().read_unaligned();
                    let pb = b.cast::<*const u8>().read_unaligned();
                    text_bytes(pa) == text_bytes(pb)
                },
                18 => unsafe {
                    let pa = a.cast::<*const u8>().read_unaligned();
                    let pb = b.cast::<*const u8>().read_unaligned();
                    ascii_bytes(pa) == ascii_bytes(pb)
                },
                19 => unsafe {
                    let pa = a.cast::<*const u8>().read_unaligned();
                    let pb = b.cast::<*const u8>().read_unaligned();
                    crate::inf::order(pa, pb).is_eq()
                },
                17 => unsafe {
                    let pa = a.cast::<*const u8>().read_unaligned();
                    let pb = b.cast::<*const u8>().read_unaligned();
                    crate::values::element_equal(TAG_INS, pa as i64, pb as i64)
                },
                _ => false,
            }
        }
        KEY_DESC_STRUCT => {
            let count = desc_read_u32(desc, cursor);
            let mut ok = true;
            for _ in 0..count {
                let off = desc_read_u32(desc, cursor) as usize;
                if ok {
                    ok = unsafe { key_desc_eq_at(desc, cursor, a.add(off), b.add(off)) };
                } else {
                    skip_key_desc(desc, cursor);
                }
            }
            ok
        }
        KEY_DESC_OPTION => {
            let tag_off = desc_read_u32(desc, cursor) as usize;
            let pay_off = desc_read_u32(desc, cursor) as usize;
            let ta = unsafe { *a.add(tag_off) != 0 };
            let tb = unsafe { *b.add(tag_off) != 0 };
            if ta != tb {
                skip_key_desc(desc, cursor);
                false
            } else if !ta {
                skip_key_desc(desc, cursor);
                true
            } else {
                unsafe { key_desc_eq_at(desc, cursor, a.add(pay_off), b.add(pay_off)) }
            }
        }
        KEY_DESC_DEREF_PTR => {
            let pa = unsafe { a.cast::<*const u8>().read_unaligned() };
            let pb = unsafe { b.cast::<*const u8>().read_unaligned() };
            if pa.is_null() && pb.is_null() {
                skip_key_desc(desc, cursor);
                true
            } else if pa.is_null() || pb.is_null() {
                skip_key_desc(desc, cursor);
                false
            } else {
                unsafe { key_desc_eq_at(desc, cursor, pa, pb) }
            }
        }
        KEY_DESC_TAGGED => {
            let tag_off = desc_read_u32(desc, cursor) as usize;
            let member_count = desc_read_u32(desc, cursor);
            let ta = i32::from_le(unsafe { a.add(tag_off).cast::<i32>().read_unaligned() });
            let tb = i32::from_le(unsafe { b.add(tag_off).cast::<i32>().read_unaligned() });
            let mut matched = false;
            let mut ok = ta == tb;
            let ta_u32 = u32::try_from(ta).ok();
            for _ in 0..member_count {
                let tag = desc_read_u32(desc, cursor);
                let field_count = desc_read_u32(desc, cursor);
                let is_match = ok && !matched && ta_u32 == Some(tag);
                if is_match {
                    matched = true;
                }
                for _ in 0..field_count {
                    let off = desc_read_u32(desc, cursor) as usize;
                    if is_match && ok {
                        ok = unsafe { key_desc_eq_at(desc, cursor, a.add(off), b.add(off)) };
                    } else {
                        skip_key_desc(desc, cursor);
                    }
                }
            }
            matched && ok
        }
        _ => false,
    }
}

fn skip_key_desc(desc: *const u8, cursor: &mut usize) {
    match desc_read_u32(desc, cursor) {
        KEY_DESC_LEAF => {
            *cursor += 4;
        }
        KEY_DESC_STRUCT => {
            let count = desc_read_u32(desc, cursor);
            for _ in 0..count {
                *cursor += 4;
                skip_key_desc(desc, cursor);
            }
        }
        KEY_DESC_OPTION => {
            *cursor += 8;
            skip_key_desc(desc, cursor);
        }
        KEY_DESC_DEREF_PTR => skip_key_desc(desc, cursor),
        KEY_DESC_TAGGED => {
            let Some(after_tag_off) = cursor.checked_add(4) else {
                return;
            };
            *cursor = after_tag_off;
            let member_count = desc_read_u32(desc, cursor);
            for _ in 0..member_count {
                let Some(after_tag) = cursor.checked_add(4) else {
                    return;
                };
                *cursor = after_tag;
                let field_count = desc_read_u32(desc, cursor);
                for _ in 0..field_count {
                    let Some(after_off) = cursor.checked_add(4) else {
                        return;
                    };
                    *cursor = after_off;
                    skip_key_desc(desc, cursor);
                }
            }
        }
        _ => {}
    }
}

pub(crate) unsafe fn rt_map_find_desc(map: &Map, desc: *const u8, key: i64) -> Option<usize> {
    let key_ptr = key as *const u8;
    if desc.is_null() || key_ptr.is_null() {
        return None;
    }
    map.entries.iter().position(|&(_, entry_key, _, _)| {
        let entry_ptr = entry_key as *const u8;
        if entry_ptr.is_null() {
            return false;
        }
        let mut cursor = 0usize;
        unsafe { key_desc_eq_at(desc, &mut cursor, entry_ptr, key_ptr) }
    })
}

pub(crate) unsafe fn rt_map_set_desc(
    arena: *const Arena,
    rt: &RtMap,
    key: i64,
    val_tag: i32,
    val: i64,
) {
    let map = unsafe { &mut *rt.map };
    if let Some(at) = unsafe { rt_map_find_desc(map, rt.key_desc, key) } {
        map.entries[at] = (rt.key_tag, key, val_tag, val);
    } else {
        map.entries.push(arena, (rt.key_tag, key, val_tag, val));
    }
}

pub(crate) unsafe fn rt_map_remove_desc(rt: &RtMap, key: i64) -> i8 {
    let map = unsafe { &mut *rt.map };
    let Some(at) = (unsafe { rt_map_find_desc(map, rt.key_desc, key) }) else {
        return 0;
    };
    map.entries.remove(at);
    1
}

/// Map `radix_abi::VALUE_KIND_*` wire codes to `runtime/clif`'s internal `TAG_*`.
pub(crate) const fn value_kind_to_tag(value_kind: i32) -> i32 {
    match value_kind {
        1 => TAG_BOOL,
        5 | 13 => TAG_FLOAT32,
        6 => TAG_FLOAT,
        // `VALUE_KIND_PTR` (7) carries opaque pointer-sized element words (boxed
        // physical aggregates such as structs/enums/options/records/tuples, nested
        // `RtArray`, `RtMap`, bytes, and channel handles). `runtime/clif`'s `List`
        // and `Map` have no generic raw-pointer tag separate from integer words, so
        // the address bits travel in `TAG_INT`; callers retain the semantic element
        // layout in `radix-lir-lower` and never interpret these cells as numbers.
        7 => TAG_INT,
        12 => TAG_U64,
        14 | 18 => TAG_TEXT,
        15 | 16 => TAG_OPT,
        17 => TAG_INS,
        19 => TAG_INF,
        _ => TAG_INT,
    }
}

/// Whether `message` is an unhandled `IoFault` panic rendered by `radix-lir-lower`
/// (`"<ERRnnn> IoFault.<Variant>"`), which prints with `error: ` rather than `abort: `
/// while keeping the fault variant's sysexits class.
fn is_unhandled_io_fault_message(message: &str) -> bool {
    let Some((code, rest)) = message.split_once(' ') else {
        return false;
    };
    let Some((family, variant)) = rest.split_once('.') else {
        return false;
    };
    let variant = variant.split_whitespace().next().unwrap_or(variant);
    family == "IoFault" && fault_code(family, variant) == Some(code)
}

/// Format a `faber-rt-v1` trap line and its matching sysexits exit code without exiting.
pub(crate) fn format_trap_outcome(message: &str, kind: i32) -> (String, i32) {
    match kind {
        TRAP_KIND_ABORT => {
            let prefix = if is_unhandled_io_fault_message(message) {
                TRAP_LINE_PREFIX
            } else {
                ABORT_LINE_PREFIX
            };
            (format!("{prefix}{message}"), abort_exit_status(message))
        }
        TRAP_KIND_CONVERSION => {
            let line = arithmetic_fault_for_text(message)
                .map_or_else(|| trap_line(message), |trap| trap.line());
            (line, exit_status(TrapKind::Conversion))
        }
        TRAP_KIND_PROGRAM_LOGIC => {
            let line = arithmetic_fault_for_text(message)
                .map_or_else(|| trap_line(message), |trap| trap.line());
            (line, exit_status(TrapKind::ProgramLogic))
        }
        _ => {
            let line = arithmetic_fault_for_text(message)
                .map_or_else(|| trap_line(message), |trap| trap.line());
            (line, exit_status(TrapKind::ProgramLogic))
        }
    }
}

/// Format a `Term::Trap { kind, site }` diagnostic line and exit code without exiting.
pub(crate) fn format_trap_kind_site(kind: i32, site: i32) -> (String, i32) {
    match kind {
        TRAP_KIND_LIR_STORE_OVERFLOW => (
            Trap::NumerusOverflow.line(),
            exit_status(TrapKind::ProgramLogic),
        ),
        TRAP_KIND_LIR_DIV_BY_ZERO => (
            Trap::NumerusDivisionByZero.line(),
            exit_status(TrapKind::ProgramLogic),
        ),
        TRAP_KIND_LIR_INDEX_OOB => (
            Trap::ListIndexOutOfBounds.line(),
            exit_status(TrapKind::ProgramLogic),
        ),
        TRAP_KIND_LIR_UNHANDLED_ERROR => {
            format_trap_outcome("unhandled error", TRAP_KIND_PROGRAM_LOGIC)
        }
        _ => {
            let msg = format!("trap kind={kind} site={site}");
            format_trap_outcome(&msg, kind)
        }
    }
}

fn exit_with_formatted_trap(line: &str, code: i32) -> ! {
    flush();
    let mut stderr = std::io::stderr().lock();
    if writeln!(stderr, "{line}").is_ok() {
        drop(stderr.flush());
    }
    std::process::exit(code);
}

pub(crate) unsafe fn ascii_bytes<'a>(ptr: *const u8) -> &'a [u8] {
    if ptr.is_null() {
        return &[];
    }
    unsafe { CStr::from_ptr(ptr.cast::<c_char>()) }.to_bytes()
}

pub(crate) unsafe fn length_prefixed_bytes<'a>(handle: *const u8) -> &'a [u8] {
    if handle.is_null() {
        return &[];
    }
    let len = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    if len <= 0 {
        return &[];
    }
    let Ok(len_usize) = usize::try_from(len) else {
        return &[];
    };
    unsafe { std::slice::from_raw_parts(handle.add(size_of::<i64>()), len_usize) }
}

fn channel_to_id(channel: *mut u8) -> i64 {
    // Preserve signed directional handles: negative values encode `ReceiveView` (`tuus`).
    u64::try_from(channel.addr()).map_or(0, u64::cast_signed)
}

fn id_to_channel(handle: i64) -> *mut u8 {
    match usize::try_from(handle.cast_unsigned()) {
        Ok(addr) => std::ptr::without_provenance_mut(addr),
        Err(_) => std::ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------
// Startup, lifecycle, and traps
// ---------------------------------------------------------------------------

/// `faber-rt-v1` startup adapter over [`__faber_clif_v1_main`].
///
/// # Safety
///
/// `argument_values` addresses `argument_count` C strings (or is null) and
/// `incipit` is the program's emitted entry function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_main(
    argument_count: i32,
    argument_values: *const *const c_char,
    incipit: Incipit,
) -> i32 {
    unsafe { __faber_clif_v1_main(argument_count, argument_values, incipit) }
}

/// Install the entry's localized display tokens (`true`, `false`, `none`, `tuple`)
/// on the executing arena via [`__faber_clif_v1_set_display_tokens`].
///
/// # Safety
///
/// Each `(pointer, length)` pair addresses `length` readable UTF-8 bytes (or `pointer`
/// is null when `length == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_display_tokens(
    arena: *const Arena,
    true_pointer: *const u8,
    true_length: i64,
    false_pointer: *const u8,
    false_length: i64,
    none_pointer: *const u8,
    none_length: i64,
    tuple_pointer: *const u8,
    tuple_length: i64,
) {
    unsafe {
        __faber_clif_v1_set_display_tokens(
            arena,
            true_pointer,
            true_length,
            false_pointer,
            false_length,
            none_pointer,
            none_length,
            tuple_pointer,
            tuple_length,
        );
    }
}

/// Report a `faber-rt-v1` trap with a text handle and exit with its sysexits class.
///
/// # Safety
///
/// `message` is null or addresses a well-formed inline/view text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_trap(
    _arena: *const Arena,
    message: *const u8,
    kind: i32,
) -> ! {
    let text = if message.is_null() {
        String::new()
    } else {
        text_str(unsafe { text_bytes(message) }).into_owned()
    };
    let (line, code) = format_trap_outcome(&text, kind);
    exit_with_formatted_trap(&line, code);
}

/// Report a `Term::Trap { kind, site }` failure and exit with its sysexits class.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_trap_kind_site(_arena: *const Arena, kind: i32, site: i32) -> ! {
    let (line, code) = format_trap_kind_site(kind, site);
    exit_with_formatted_trap(&line, code);
}

/// Report a failed conversion from its runtime status through
/// [`__faber_clif_v1_trap_conversion_status`] (exit 65).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_trap_conversion_status(arena: *const Arena, status: i32) -> ! {
    __faber_clif_v1_trap_conversion_status(arena, status)
}

/// Report a failed implicit integer store through [`__faber_clif_v1_trap_store`].
///
/// # Safety
///
/// `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_trap_store(
    arena: *const Arena,
    value: i64,
    suffix: *const u8,
    length: i64,
    unsigned_slot: i8,
) -> ! {
    unsafe { __faber_clif_v1_trap_store(arena, value, suffix, length, unsigned_slot) }
}

/// Report a failed wide (`i128` split into `(low, high)`) implicit integer store
/// through [`__faber_clif_v1_trap_store_wide`].
///
/// # Safety
///
/// `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_trap_store_wide(
    arena: *const Arena,
    low: i64,
    high: i64,
    suffix: *const u8,
    length: i64,
    unsigned_slot: i8,
) -> ! {
    unsafe { __faber_clif_v1_trap_store_wide(arena, low, high, suffix, length, unsigned_slot) }
}

/// Report a failed implicit float store through [`__faber_clif_v1_trap_float_store`].
///
/// # Safety
///
/// `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_trap_float_store(
    arena: *const Arena,
    value: f64,
    suffix: *const u8,
    length: i64,
) -> ! {
    unsafe { __faber_clif_v1_trap_float_store(arena, value, suffix, length) }
}

/// Format a recoverable float-store failure text through [`__faber_clif_v1_float_store_message`].
///
/// # Safety
///
/// `arena` is live and `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_float_store_message(
    arena: *const Arena,
    value: f64,
    suffix: *const u8,
    length: i64,
    narrow: i8,
) -> *const u8 {
    unsafe { __faber_clif_v1_float_store_message(arena, value, suffix, length, narrow) }
}

/// Write one text line to stdout.
///
/// # Safety
///
/// `handle` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_write_nota_text(_arena: *const Arena, handle: *const u8) {
    if handle.is_null() {
        emit(0, "");
        return;
    }
    emit(0, &text_str(unsafe { text_bytes(handle) }));
}

// ---------------------------------------------------------------------------
// Text, ASCII, and formatting
// ---------------------------------------------------------------------------

/// Text content equality (`[len: i64, utf8_bytes...]` or `TextView` handles).
///
/// # Safety
///
/// Both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_eq(
    arena: *const Arena,
    lhs: *const u8,
    rhs: *const u8,
) -> i8 {
    unsafe { __faber_clif_v1_text_eq(arena, lhs, rhs) }
}

/// Text content inequality.
///
/// # Safety
///
/// Both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_ne(
    arena: *const Arena,
    lhs: *const u8,
    rhs: *const u8,
) -> i8 {
    i8::from(unsafe { __faber_clif_v1_text_eq(arena, lhs, rhs) } == 0)
}

/// NUL-terminated ASCII content equality.
///
/// # Safety
///
/// Each pointer is null or references a NUL-terminated byte sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_ascii_eq(
    _arena: *const Arena,
    lhs: *const u8,
    rhs: *const u8,
) -> i8 {
    i8::from(unsafe { ascii_bytes(lhs) == ascii_bytes(rhs) })
}

/// NUL-terminated ASCII content inequality.
///
/// # Safety
///
/// Each pointer is null or references a NUL-terminated byte sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_ascii_ne(
    _arena: *const Arena,
    lhs: *const u8,
    rhs: *const u8,
) -> i8 {
    i8::from(unsafe { ascii_bytes(lhs) != ascii_bytes(rhs) })
}

/// Concatenate two text handles into an arena-allocated text handle.
///
/// # Safety
///
/// `arena` is live and both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_concat(
    arena: *const Arena,
    lhs: *const u8,
    rhs: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_concat(arena, lhs, rhs) }
}

/// Format a signed 64-bit integer as an arena-allocated text handle.
///
/// # Safety
///
/// `arena` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_i64(arena: *const Arena, value: i64) -> *const u8 {
    unsafe { __faber_clif_v1_text_from_i64(arena, value) }
}

/// Format a 64-bit float as an arena-allocated text handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_text_f64(arena: *const Arena, value: f64) -> *const u8 {
    __faber_clif_v1_text_from_f64(arena, value, 0)
}

/// Format a boolean byte as an arena-allocated text handle using the arena's display tokens.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_text_i1(arena: *const Arena, value: i8) -> *const u8 {
    __faber_clif_v1_text_from_bool(arena, value)
}

/// Format a raw-bits value as lowercase zero-padded hex (`0x...`) matching its bit width.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_text_bits(
    arena: *const Arena,
    value: i64,
    width: i32,
) -> *const u8 {
    __faber_clif_v1_text_from_bits(arena, value, width)
}

/// Format a 32-bit float using CLIF's narrow-float display contract.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_text_f32(arena: *const Arena, value: f32) -> *const u8 {
    __faber_clif_v1_text_from_f64(arena, f64::from(value), 1)
}

/// Return the active locale's `none` display token as an arena-allocated text handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_text_none(arena: *const Arena) -> *const u8 {
    with_tokens(arena, |tokens| text_new(arena, tokens.none.as_bytes()))
}

/// Return the active locale's typed-tuple prefix (`"{tuple} ["`) as a text handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_text_tuple_prefix(arena: *const Arena) -> *const u8 {
    __faber_clif_v1_text_tuple_prefix(arena)
}

/// Render a text handle with Rust debug quoting/escaping for typed collection display.
///
/// # Safety
///
/// `arena` is live and `text` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_debug(
    arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_debug(arena, text) }
}

/// Render a boxed dynamic `valor` (`Present` pointer or null) as text.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_display(
    arena: *const Arena,
    val: *const Present,
    dynamic: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_from_opt(arena, val, dynamic) }
}

/// Render a conversation (`sermo`) channel handle as text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_text(arena: *const Arena, channel: *mut u8) -> *const u8 {
    __faber_clif_v1_sermo_text(arena, channel_to_id(channel))
}

/// Format an exact decimal handle with a validated `¶` layout spec text handle.
///
/// # Safety
///
/// `arena` is live, `dec` is a decimal handle, and `spec` is a validated spec text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_format_dec_spec(
    arena: *const Arena,
    dec: *const u8,
    spec: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_format_dec(arena, dec, spec) }
}

/// Format an unbounded integer (`inf`) handle with a validated `¶` layout spec text handle.
///
/// # Safety
///
/// `arena` is live, `inf` is an inf handle, and `spec` is a validated spec text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_format_inf_spec(
    arena: *const Arena,
    inf: *const u8,
    spec: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_format_inf(arena, inf, spec) }
}

/// Render a `ConversioFault` variant with its registry code and `from`/`to` type labels.
/// Returns null for an unknown variant name or missing registry code.
///
/// # Safety
///
/// `arena` is live and `variant`, `from`, and `to` are live text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_conversion_fault_text(
    arena: *const Arena,
    variant: *const u8,
    from: *const u8,
    to: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_conversion_fault_text(arena, variant, from, to) }
}

// ---------------------------------------------------------------------------
// Dynamic `valor` boxing, predicates, and fallback extraction
// ---------------------------------------------------------------------------

/// Box a signed 64-bit integer into an arena-owned `Present`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_valor_i64(arena: *const Arena, value: i64) -> *mut Present {
    arena.put(Present {
        tag: TAG_INT,
        bits: value,
    })
}

/// Box a 64-bit float into an arena-owned `Present`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_valor_f64(arena: *const Arena, value: f64) -> *mut Present {
    arena.put(Present {
        tag: TAG_FLOAT,
        bits: value.to_bits().cast_signed(),
    })
}

/// Box a boolean byte into an arena-owned `Present`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_valor_i1(arena: *const Arena, value: i8) -> *mut Present {
    arena.put(Present {
        tag: TAG_BOOL,
        bits: i64::from(value != 0),
    })
}

/// Box a text handle into an arena-owned `Present`.
///
/// # Safety
///
/// `handle` addresses a well-formed text handle with lifetime covering the arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_text(
    arena: *const Arena,
    handle: *const u8,
) -> *mut Present {
    arena.put(Present {
        tag: TAG_TEXT,
        bits: i64::try_from(handle.addr()).unwrap_or(0),
    })
}

/// Box a NUL-terminated ASCII pointer into an arena-owned `Present` holding a text handle.
///
/// # Safety
///
/// `ptr` is null or references a NUL-terminated byte sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_ascii(
    arena: *const Arena,
    ptr: *const u8,
) -> *mut Present {
    let text = text_new(arena, unsafe { ascii_bytes(ptr) });
    arena.put(Present {
        tag: TAG_TEXT,
        bits: i64::try_from(text.addr()).unwrap_or(0),
    })
}

/// Box a length-prefixed byte handle (`[len: i64 (LE), raw_bytes...]`) into a `TAG_LIST`
/// of `TAG_BITS` byte cells, matching `runtime/clif`'s `lista<b8>` convention.
///
/// # Safety
///
/// `handle` is null or addresses a valid `[len: i64, bytes...]` buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_octeti(
    arena: *const Arena,
    handle: *const u8,
) -> *mut Present {
    let raw = unsafe { length_prefixed_bytes(handle) };
    let cells: Vec<(i32, i64)> = raw.iter().map(|&b| (TAG_BITS, i64::from(b))).collect();
    let list = list_new_from(arena, &cells);
    arena.put(Present {
        tag: TAG_LIST,
        bits: i64::try_from(list.addr()).unwrap_or(0),
    })
}

/// Box an [`RtArray`] handle into an arena-owned `Present` carrying its underlying [`List`].
///
/// # Safety
///
/// `handle` is a live [`RtArray`] allocated in `arena`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_array(
    arena: *const Arena,
    handle: *const RtArray,
) -> *mut Present {
    let arr = unsafe { &*handle };
    arena.put(Present {
        tag: TAG_LIST,
        bits: i64::try_from(arr.list.addr()).unwrap_or(0),
    })
}

/// Box an [`RtMap`] handle into an arena-owned `Present` carrying its underlying [`Map`].
///
/// # Safety
///
/// `handle` is a live [`RtMap`] allocated in `arena`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_map(
    arena: *const Arena,
    handle: *const RtMap,
) -> *mut Present {
    let map = unsafe { &*handle };
    arena.put(Present {
        tag: TAG_MAP,
        bits: i64::try_from(map.map.addr()).unwrap_or(0),
    })
}

/// Return the null sentinel representing `nihil` (`none`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_valor_nihil(_arena: *const Arena) -> *mut Present {
    std::ptr::null_mut()
}

/// Dynamic type predicate matching `radix_abi::VALOR_CLASS_*`.
///
/// # Safety
///
/// `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_is(
    _arena: *const Arena,
    val: *const Present,
    class_code: i32,
    _origin_tag: i32,
) -> i8 {
    let Some(present) = (unsafe { val.as_ref() }) else {
        return i8::from(class_code == VALOR_CLASS_NIHIL);
    };
    let matches = match class_code {
        VALOR_CLASS_NIHIL => false,
        VALOR_CLASS_BIVALENS => present.tag == TAG_BOOL,
        VALOR_CLASS_NUMERUS => matches!(present.tag, TAG_INT | TAG_U64 | TAG_INF | TAG_WIDE_INT),
        VALOR_CLASS_FRACTUS => is_float_tag(present.tag),
        VALOR_CLASS_TEXTUS => present.tag == TAG_TEXT,
        VALOR_CLASS_OCTETI => {
            if present.tag == TAG_LIST {
                let ptr = usize::try_from(present.bits).unwrap_or(0);
                let list_ptr = std::ptr::with_exposed_provenance::<List>(ptr);
                let list = unsafe { list_ref(list_ptr) };
                list.items.iter().all(|&(tag, _)| is_bits_tag(tag))
            } else {
                false
            }
        }
        VALOR_CLASS_LISTA => present.tag == TAG_LIST,
        VALOR_CLASS_TABULA => matches!(present.tag, TAG_MAP | TAG_LEDGER),
        VALOR_CLASS_INSTANS => present.tag == TAG_INS,
        VALOR_CLASS_GENUS => {
            if present.tag != TAG_STRUCT {
                false
            } else {
                let rec_ptr = std::ptr::with_exposed_provenance::<Record>(
                    usize::try_from(present.bits).unwrap_or(0),
                );
                matches!(unsafe { rec_ptr.as_ref() }, Some(rec) if !rec.variant)
            }
        }
        _ => false,
    };
    i8::from(matches)
}

/// Extract an `i64` from `val`, or return `fallback` on null or mismatched tag.
///
/// # Safety
///
/// `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_i64_or(
    _arena: *const Arena,
    val: *const Present,
    fallback: i64,
) -> i64 {
    match unsafe { val.as_ref() } {
        Some(p) if p.tag == TAG_INT => p.bits,
        Some(p) if p.tag == TAG_U64 && p.bits >= 0 => p.bits,
        _ => fallback,
    }
}

/// Extract an `f64` from `val`, or return `fallback` on null or mismatched tag.
///
/// # Safety
///
/// `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_f64_or(
    _arena: *const Arena,
    val: *const Present,
    fallback: f64,
) -> f64 {
    match unsafe { val.as_ref() } {
        Some(p) if is_float_tag(p.tag) => f64::from_bits(p.bits.cast_unsigned()),
        _ => fallback,
    }
}

/// Extract a boolean byte from `val`, or return `fallback` on null or mismatched tag.
///
/// # Safety
///
/// `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_i1_or(
    _arena: *const Arena,
    val: *const Present,
    fallback: i8,
) -> i8 {
    match unsafe { val.as_ref() } {
        Some(p) if p.tag == TAG_BOOL => i8::from(p.bits != 0),
        _ => fallback,
    }
}

/// Extract a text handle from `val`, or return `fallback` on null or mismatched tag.
///
/// # Safety
///
/// `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_text_or(
    _arena: *const Arena,
    val: *const Present,
    fallback: *const u8,
) -> *const u8 {
    match unsafe { val.as_ref() } {
        Some(p) if p.tag == TAG_TEXT => {
            std::ptr::with_exposed_provenance(usize::try_from(p.bits).unwrap_or(0))
        }
        _ => fallback,
    }
}

/// Extract an [`RtMap`] handle from `map_ptr`, normalizing raw entries to
/// `TAG_OPT`-boxed [`Present`] handles when `normalize_opt` is set.
///
/// # Safety
///
/// `arena` is live and `map_ptr` addresses a live [`Map`].
unsafe fn valor_extract_map(
    arena: *const Arena,
    map_ptr: *mut Map,
    default_key_tag: i32,
    normalize_opt: bool,
    key_desc: *const u8,
    key_desc_required: bool,
) -> *mut RtMap {
    let orig = unsafe { &*map_ptr };
    let key_tag = orig
        .entries
        .first()
        .map_or(default_key_tag, |&(kt, _, _, _)| kt);
    if normalize_opt {
        // Open-data maps constructed by host replies (`sermo` / `reply_map`) store
        // raw value tags (`TAG_TEXT`, `TAG_MAP`, ...) rather than `TAG_OPT`-boxed
        // `Present` handles. Normalize raw entries on extraction into `map<K, value>`
        // so `map_get`, `map_get_opt_out`, and `map_values` always hand out valid
        // `*const Present` handles without double-boxing `TAG_OPT` / `Nil` entries.
        let has_raw = orig.entries.iter().any(|&(_, _, vt, _)| vt != TAG_OPT);
        let out_map = if has_raw {
            let normalized: Vec<(i32, i64, i32, i64)> = orig
                .entries
                .iter()
                .map(|&(kt, kb, vt, vb)| {
                    if vt == TAG_OPT {
                        (kt, kb, vt, vb)
                    } else {
                        let boxed = arena.put(Present { tag: vt, bits: vb });
                        (kt, kb, TAG_OPT, boxed as i64)
                    }
                })
                .collect();
            map_new_from_entries(arena, orig.set, orig.ledger, &normalized)
        } else {
            map_ptr
        };
        return arena.put(RtMap {
            key_tag,
            val_tag: TAG_OPT,
            map: out_map,
            key_desc,
            key_desc_required,
        });
    }
    let val_tag = orig.entries.first().map_or(TAG_OPT, |&(_, _, vt, _)| vt);
    arena.put(RtMap {
        key_tag,
        val_tag,
        map: map_ptr,
        key_desc,
        key_desc_required,
    })
}

/// Materialize a nominal/record [`Record`] into an [`RtMap`] preserving field
/// declaration/display order, normalizing non-`TAG_OPT` cells into `Present`
/// handles when `normalize_opt` is set.
///
/// # Safety
///
/// `arena` is live and `rec` references a live [`Record`].
pub(crate) unsafe fn record_to_rt_map(
    arena: *const Arena,
    rec: &Record,
    default_key_tag: i32,
    normalize_opt: bool,
    ledger: bool,
    key_desc: *const u8,
    key_desc_required: bool,
) -> *mut RtMap {
    let mut entries = Vec::with_capacity(rec.fields.len());
    let mut push_field = |idx: usize| {
        let Some(entry) = rec.fields.get(idx) else {
            return;
        };
        if entry.initialized == 0 || entry.name.is_null() {
            return;
        }
        let (val_tag, val_bits) = if normalize_opt {
            let boxed_bits = if entry.tag == TAG_OPT {
                entry.bits
            } else {
                i64::try_from(
                    arena
                        .put(Present {
                            tag: entry.tag,
                            bits: entry.bits,
                        })
                        .addr(),
                )
                .unwrap_or(0)
            };
            (TAG_OPT, boxed_bits)
        } else {
            (entry.tag, entry.bits)
        };
        entries.push((
            TAG_TEXT,
            i64::try_from(entry.name.addr()).unwrap_or(0),
            val_tag,
            val_bits,
        ));
    };
    if rec.display_order.is_empty() {
        for idx in 0..rec.fields.len() {
            push_field(idx);
        }
    } else {
        for &idx in rec.display_order.as_slice() {
            push_field(idx);
        }
    }
    let key_tag = entries.first().map_or(default_key_tag, |&(kt, _, _, _)| kt);
    let val_tag = if normalize_opt {
        TAG_OPT
    } else {
        entries.first().map_or(TAG_OPT, |&(_, _, vt, _)| vt)
    };
    let map: *mut Map = map_new_from_entries(arena, false, ledger, &entries);
    arena.put(RtMap {
        key_tag,
        val_tag,
        map,
        key_desc,
        key_desc_required,
    })
}

/// Extract a map handle from `val` for declared `(key_kind, val_kind)` without
/// requiring a pre-allocated fallback map, normalizing raw entries when
/// `val_kind` maps to `TAG_OPT` (`VALUE_KIND_VALOR`). Returns null on null or
/// mismatched tag.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_map(
    arena: *const Arena,
    val: *const Present,
    key_kind: i32,
    val_kind: i32,
) -> *mut RtMap {
    let Some(p) = (unsafe { val.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let default_key_tag = value_kind_to_tag(key_kind);
    let normalize_opt = value_kind_to_tag(val_kind) == TAG_OPT;
    match p.tag {
        TAG_MAP | TAG_LEDGER => {
            let map_ptr =
                std::ptr::with_exposed_provenance_mut::<Map>(usize::try_from(p.bits).unwrap_or(0));
            if map_ptr.is_null() {
                return std::ptr::null_mut();
            }
            unsafe {
                valor_extract_map(
                    arena,
                    map_ptr,
                    default_key_tag,
                    normalize_opt,
                    std::ptr::null(),
                    false,
                )
            }
        }
        TAG_STRUCT => {
            let rec_ptr =
                std::ptr::with_exposed_provenance::<Record>(usize::try_from(p.bits).unwrap_or(0));
            let Some(rec) = (unsafe { rec_ptr.as_ref() }) else {
                return std::ptr::null_mut();
            };
            if rec.variant {
                return std::ptr::null_mut();
            }
            unsafe {
                record_to_rt_map(
                    arena,
                    rec,
                    default_key_tag,
                    normalize_opt,
                    false,
                    std::ptr::null(),
                    false,
                )
            }
        }
        _ => std::ptr::null_mut(),
    }
}

/// Extract a map handle from `val`, or return `fallback` on null or mismatched tag.
///
/// # Safety
///
/// `arena` is live and `val` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_get_map_or(
    arena: *const Arena,
    val: *const Present,
    fallback: *mut RtMap,
) -> *mut RtMap {
    let Some(p) = (unsafe { val.as_ref() }) else {
        return fallback;
    };
    let fallback_ref = unsafe { fallback.as_ref() };
    let default_key_tag = fallback_ref.map_or(TAG_TEXT, |fb| fb.key_tag);
    let normalize_opt = fallback_ref.is_some_and(|fb| fb.val_tag == TAG_OPT);
    // Thread the fallback's structural key descriptor verbatim so an extracted
    // map keeps comparing keys structurally instead of falling back to pointer
    // identity. Never synthesize `required` without a descriptor here: callers
    // without a fallback (`valor_get_map`) pass `null`/`false`.
    let fallback_key_desc = fallback_ref.map_or(std::ptr::null(), |fb| fb.key_desc);
    let fallback_key_desc_required = fallback_ref.is_some_and(|fb| fb.key_desc_required);
    match p.tag {
        TAG_MAP | TAG_LEDGER => {
            let map_ptr =
                std::ptr::with_exposed_provenance_mut::<Map>(usize::try_from(p.bits).unwrap_or(0));
            if map_ptr.is_null() {
                return fallback;
            }
            unsafe {
                valor_extract_map(
                    arena,
                    map_ptr,
                    default_key_tag,
                    normalize_opt,
                    fallback_key_desc,
                    fallback_key_desc_required,
                )
            }
        }
        TAG_STRUCT => {
            let rec_ptr =
                std::ptr::with_exposed_provenance::<Record>(usize::try_from(p.bits).unwrap_or(0));
            let Some(rec) = (unsafe { rec_ptr.as_ref() }) else {
                return fallback;
            };
            if rec.variant {
                return fallback;
            }
            let ledger =
                fallback_ref.is_some_and(|fb| unsafe { fb.map.as_ref() }.is_some_and(|m| m.ledger));
            unsafe {
                record_to_rt_map(
                    arena,
                    rec,
                    default_key_tag,
                    normalize_opt,
                    ledger,
                    fallback_key_desc,
                    fallback_key_desc_required,
                )
            }
        }
        _ => fallback,
    }
}

// ---------------------------------------------------------------------------
// Arrays
// ---------------------------------------------------------------------------

/// Allocate a new empty arena-owned [`RtArray`] carrying `elem_kind` (`VALUE_KIND_*`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_array_new(arena: *const Arena, elem_kind: i32) -> *mut RtArray {
    let list = __faber_clif_v1_list_new(arena);
    arena.put(RtArray {
        elem_tag: value_kind_to_tag(elem_kind),
        list,
    })
}

/// Append one element word to `handle`, returning `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_push(
    arena: *const Arena,
    handle: *mut RtArray,
    val: i64,
) -> *mut RtArray {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_push(arena, arr.list, arr.elem_tag, val) };
    handle
}

/// Return the live element count of `handle`.
///
/// # Safety
///
/// `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_length(
    arena: *const Arena,
    handle: *const RtArray,
) -> i64 {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_len(arena, arr.list) }
}

/// Return the raw element word at `idx`, trapping on out-of-bounds access.
///
/// # Safety
///
/// `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_get(
    arena: *const Arena,
    handle: *const RtArray,
    idx: i64,
) -> i64 {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_get(arena, arr.list, idx) }
}

/// Overwrite the element word at `idx`, trapping on out-of-bounds access.
///
/// # Safety
///
/// `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_set(
    arena: *const Arena,
    handle: *mut RtArray,
    idx: i64,
    val: i64,
) {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_set(arena, arr.list, idx, arr.elem_tag, val) };
}

// ---------------------------------------------------------------------------
// Maps
// ---------------------------------------------------------------------------

/// Allocate a new empty arena-owned [`RtMap`] with `key_kind` and `val_kind` (`VALUE_KIND_*`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_map_new(
    arena: *const Arena,
    key_kind: i32,
    val_kind: i32,
) -> *mut RtMap {
    let map = __faber_clif_v1_map_new(arena, 0);
    arena.put(RtMap {
        key_tag: value_kind_to_tag(key_kind),
        val_tag: value_kind_to_tag(val_kind),
        map,
        key_desc: std::ptr::null(),
        key_desc_required: false,
    })
}

/// Attach a structural key descriptor (static `KEY_DESC_*` bytecode) to `handle`.
///
/// # Safety
///
/// `handle` addresses a live [`RtMap`], and `desc` is null or points to static immutable
/// `KEY_DESC_*` words valid for the lifetime of `handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_set_key_desc(
    _arena: *const Arena,
    handle: *mut RtMap,
    desc: *const u8,
) -> *mut RtMap {
    let map = unsafe { &mut *handle };
    if !desc.is_null() {
        let mut cursor = 0usize;
        if desc_read_u32(desc, &mut cursor) == KEY_DESC_ROOT_MAGNUS {
            map.key_tag = TAG_INF;
            map.key_desc_required = false;
            map.key_desc = std::ptr::null();
            return handle;
        }
    }
    map.key_desc_required = true;
    map.key_desc = desc;
    handle
}

/// Insert or replace `(key, val)` in `handle`, returning `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_put(
    arena: *const Arena,
    handle: *mut RtMap,
    key: i64,
    val: i64,
) -> *mut RtMap {
    let map = unsafe { &*handle };
    if map.key_desc_required {
        unsafe { rt_map_set_desc(arena, map, key, map.val_tag, val) };
    } else {
        unsafe { __faber_clif_v1_map_set(arena, map.map, map.key_tag, key, map.val_tag, val) };
    }
    handle
}

/// Look up `key` in `handle`, trapping if missing.
///
/// # Safety
///
/// `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_get(
    arena: *const Arena,
    handle: *const RtMap,
    key: i64,
) -> i64 {
    let map = unsafe { &*handle };
    if map.key_desc_required {
        let inner = unsafe { &*map.map };
        return match unsafe { rt_map_find_desc(inner, map.key_desc, key) } {
            Some(at) => inner.entries[at].3,
            None => crate::exit_contract_trap(
                radix_runtime_contract::trap::Trap::MapMissingKey,
                radix_runtime_contract::trap::TrapKind::ProgramLogic,
            ),
        };
    }
    unsafe { __faber_clif_v1_map_get(arena, map.map, map.key_tag, key) }
}

// ---------------------------------------------------------------------------
// Conversations (`sermo`)
// ---------------------------------------------------------------------------

/// Open a `sermo` conversation handle for `route_text` (a `[len: i64, utf8_bytes...]` handle).
/// Returns null on an invalid or unknown route.
///
/// # Safety
///
/// `arena` is live and `route_text` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_sermo_open(
    arena: *const Arena,
    route_text: *const u8,
) -> *mut u8 {
    if route_text.is_null() {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { text_bytes(route_text) };
    let Ok(len) = i64::try_from(bytes.len()) else {
        return std::ptr::null_mut();
    };
    let id = unsafe { __faber_clif_v1_sermo_open(arena, bytes.as_ptr(), len) };
    id_to_channel(id)
}

/// Replace the opening payload on `channel` with a boxed `Present` value.
///
/// # Safety
///
/// `payload` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_sermo_set_opener(
    arena: *const Arena,
    channel: *mut u8,
    payload: *const Present,
) {
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, channel_to_id(channel), payload) };
}

/// Materialize a conversation reply as a text handle (empty text on fault/unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_materialize_text(
    arena: *const Arena,
    channel: *mut u8,
) -> *const u8 {
    __faber_clif_v1_sermo_materialize_text(arena, channel_to_id(channel), empty_text_handle())
}

/// Materialize a conversation reply as a boxed `Present` (null on nihil/fault/unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_materialize_valor(
    arena: *const Arena,
    channel: *mut u8,
) -> *mut Present {
    __faber_clif_v1_sermo_materialize_valor(arena, channel_to_id(channel), std::ptr::null_mut())
}

/// Open a `sermo` conversation handle for a local `@answer` / `@ad` handler route.
/// Returns null on a null, invalid, or non-UTF-8 route text handle.
///
/// # Safety
///
/// `arena` is live and `route_text` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_sermo_open_handler(
    arena: *const Arena,
    route_text: *const u8,
) -> *mut u8 {
    if route_text.is_null() {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { text_bytes(route_text) };
    let Ok(len) = i64::try_from(bytes.len()) else {
        return std::ptr::null_mut();
    };
    let id = unsafe { __faber_clif_v1_sermo_open_handler(arena, bytes.as_ptr(), len) };
    id_to_channel(id)
}

/// Cache a statically executed local handler's boxed `Present` reply on `channel`.
/// A null `payload` records a unit reply.
///
/// # Safety
///
/// `arena` is live and `payload` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_sermo_set_handler_reply(
    arena: *const Arena,
    channel: *mut u8,
    payload: *const Present,
) {
    let (tag, bits) = match unsafe { payload.as_ref() } {
        Some(present) => (present.tag, present.bits),
        None => (TAG_UNIT, 0),
    };
    __faber_clif_v1_sermo_set_handler_reply(arena, channel_to_id(channel), tag, bits);
}

/// Cache a statically executed local handler's textual alternate exit on `channel`.
///
/// # Safety
///
/// `message` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_sermo_set_handler_error(
    arena: *const Arena,
    channel: *mut u8,
    message: *const u8,
) {
    unsafe { __faber_clif_v1_sermo_set_handler_error(arena, channel_to_id(channel), message) };
}

/// Return `1` when `channel` is in a failed state (or unknown), else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_failed(arena: *const Arena, channel: *mut u8) -> i8 {
    __faber_clif_v1_sermo_failed(arena, channel_to_id(channel))
}

/// Return the recorded fault of `channel` as a boxed `{kind, path}` `Present`,
/// or null when no fault is recorded or the handle is unknown.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_fault_record(
    arena: *const Arena,
    channel: *mut u8,
) -> *mut Present {
    __faber_clif_v1_sermo_fault_record(arena, channel_to_id(channel))
}

/// Return the recorded fault message of `channel` as an arena text handle
/// (empty text when no fault is recorded or the handle is unknown).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_fault_message(
    arena: *const Arena,
    channel: *mut u8,
) -> *const u8 {
    __faber_clif_v1_sermo_fault_message(arena, channel_to_id(channel))
}

/// Materialize a conversation reply into the inclusive integer range `[low, high]`.
/// Conversion status is recorded for [`__faber_rt_v1_sermo_integer_status`].
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_materialize_integer(
    arena: *const Arena,
    channel: *mut u8,
    fallback: i64,
    low: i64,
    high: i64,
) -> i64 {
    __faber_clif_v1_sermo_materialize_integer(arena, channel_to_id(channel), fallback, low, high)
}

/// Return the last scalar integer conversion status recorded on `channel`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_integer_status(arena: *const Arena, channel: *mut u8) -> i32 {
    __faber_clif_v1_sermo_integer_status(arena, channel_to_id(channel))
}

/// Close a conversation and release any attached storage.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_release_storage(arena: *const Arena, channel: *mut u8) {
    if __faber_clif_v1_sermo_close(arena, channel_to_id(channel)) == 0 {
        return;
    }
}

/// Materialize a conversation reply as an arena-owned [`RtArray`] of text handles.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_materialize_strs(
    arena: *const Arena,
    channel: *mut u8,
) -> *mut RtArray {
    let list =
        __faber_clif_v1_sermo_materialize_strs(arena, channel_to_id(channel), std::ptr::null_mut());
    let list = if list.is_null() {
        __faber_clif_v1_list_new(arena)
    } else {
        list
    };
    arena.put(RtArray {
        elem_tag: TAG_TEXT,
        list,
    })
}

/// Materialize a conversation reply into an arena-owned 8-byte-aligned `[len: i64 (LE), bytes...]`
/// handle matching `HandleKind::Bytes`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_materialize_bytes(
    arena: *const Arena,
    channel: *mut u8,
) -> *mut u8 {
    let list = __faber_clif_v1_sermo_materialize_bytes(
        arena,
        channel_to_id(channel),
        std::ptr::null_mut(),
    );
    let mut payload = Vec::new();
    if !list.is_null() {
        let list_data = unsafe { list_ref(list) };
        payload.reserve(list_data.items.len());
        for i in 0..list_data.items.len() {
            if let Some((item_tag, item_bits)) = list_data.items.get(i)
                && (item_tag == TAG_BITS || item_tag == TAG_INT)
                && let Ok(byte) = u8::try_from(item_bits)
            {
                payload.push(byte);
            }
        }
    }
    let Some(arena_ref) = (unsafe { arena.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let total = 8usize.saturating_add(payload.len());
    let ptr = arena_ref.alloc_raw(total, 8);
    let len_i64 = i64::try_from(payload.len()).unwrap_or(i64::MAX);
    unsafe {
        std::ptr::write_unaligned(ptr.cast::<i64>(), len_i64);
        if !payload.is_empty() {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr.add(8), payload.len());
        }
    }
    ptr
}

/// Enqueue one outbound boxed `Present` frame on `channel` (null sends unit).
/// Returns `1` while the send half is open, `0` once closed or unknown.
///
/// # Safety
///
/// `arena` is live and `payload` is null or addresses a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_sermo_send(
    arena: *const Arena,
    channel: *mut u8,
    payload: *const Present,
) -> i8 {
    let (tag, bits) = match unsafe { payload.as_ref() } {
        Some(present) => (present.tag, present.bits),
        None => (TAG_UNIT, 0),
    };
    __faber_clif_v1_sermo_send(arena, channel_to_id(channel), tag, bits)
}

/// Flush pending outbound frames on `channel`; returns `1` while open, `0` once closed/unknown.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_flush(arena: *const Arena, channel: *mut u8) -> i8 {
    __faber_clif_v1_sermo_flush(arena, channel_to_id(channel))
}

/// Finish a directional view on `channel`, returning `0` (done), `1` (error), or `2` (cancel).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_finish(arena: *const Arena, channel: *mut u8) -> i32 {
    __faber_clif_v1_sermo_finish(arena, channel_to_id(channel))
}

/// Close `channel`; returns `1` on the first close, `0` if already closed or unknown.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_close(arena: *const Arena, channel: *mut u8) -> i8 {
    __faber_clif_v1_sermo_close(arena, channel_to_id(channel))
}

/// Return `1` when `channel`'s close mailbox holds an unconsumed error message, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_close_failed(arena: *const Arena, channel: *mut u8) -> i8 {
    __faber_clif_v1_sermo_close_failed(arena, channel_to_id(channel))
}

/// Take `channel`'s close error message as an arena text handle (empty text when absent).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_close_error(
    arena: *const Arena,
    channel: *mut u8,
) -> *const u8 {
    __faber_clif_v1_sermo_close_error(arena, channel_to_id(channel))
}

/// Receive the next inbound frame payload as a boxed `Present` (null when exhausted or faulted).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_receive(
    arena: *const Arena,
    channel: *mut u8,
) -> *mut Present {
    __faber_clif_v1_sermo_receive(arena, channel_to_id(channel))
}

/// Return the raw route of `channel` as an arena text handle (empty when unknown).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_route(arena: *const Arena, channel: *mut u8) -> *const u8 {
    __faber_clif_v1_sermo_route(arena, channel_to_id(channel))
}

/// Return the run-scoped identifier of `channel` as an arena text handle (empty when unknown).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_sermo_id(arena: *const Arena, channel: *mut u8) -> *const u8 {
    __faber_clif_v1_sermo_id(arena, channel_to_id(channel))
}

/// Extract the Unicode scalar code point of a single-character text (`via code`).
///
/// # Safety
///
/// `text` must be a valid runtime text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_char_code(arena: *const Arena, text: *const u8) -> i64 {
    unsafe { crate::text::__faber_clif_v1_char_code(arena, text) }
}

#[cfg(test)]
#[path = "rt_v1_test.rs"]
mod rt_v1_test;
