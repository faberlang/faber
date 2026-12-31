//! Generator-side declarations for the versioned CLIF runtime ABI.
//!
//! The private lowering translates `RuntimeSymbol` descriptors to Cranelift imports;
//! `runtime/clif` owns the implementations and allocation. Descriptors list only explicit
//! parameters: lowering prepends the current arena pointer to every runtime call except
//! `MAIN`, which creates the root arena before invoking the generated program entry.
//! A descriptor's `ret: None` means no ABI return value, not a nullable result or proof that
//! the function never returns. Trapping operations are identified in their own comments.
//!
//! # Carrier and lifetime rules
//!
//! Handles must refer to objects of the described runtime kind and remain live for the call.
//! Generated text literals live in module data; computed objects live in the run's arena.
//! Raw pointer/length pairs describe readable bytes, not NUL-terminated C strings. Text byte
//! lengths and Unicode-scalar indices are distinct. Tagged cells carry a 32-bit tag and
//! 64-bit payload: integer bits, IEEE float bits, or an encoded handle address as appropriate.
//! `TAG_*` constants use `i64` for lowering convenience; tag parameters on the wire are `I32`.
//! Null represents an absent optional only where the individual declaration says so.
//!
//! Unless stated otherwise, a new collection copies tagged cells, not the objects their
//! handles refer to; `DUPLICATE` is the recursive-copy operation. Mutating imports require
//! writable runtime objects, not literal data. Integer modes and widths are compiler-selected
//! operation codes, not validated semantic types. Callers must supply the documented codes
//! and payload kinds; most imports do not check them before interpreting or dereferencing bits.
//! The arena and process-global result/status slots assume single-threaded program execution.
//!
//! # Failure and phase boundary
//!
//! The declarations below only construct constants. The shape-wire encoders allocate their
//! scratch buffers and decline an unsupported shape by returning `None`; nothing here performs
//! calls or I/O. Invoking an import can allocate, mutate runtime state, print, perform
//! conversation effects,
//! or terminate the process. Traps are runtime failures, not compiler diagnostics. Allocation
//! failure is not encoded by every pointer result; null has the per-symbol meaning below.
//!
//! `RUNTIME_SYMBOLS` is the catalogue checked by `tests/abi_symbols.rs` against runtime
//! export names. That source-level test does not check signatures or prevent constructing a
//! separate descriptor. Keep signatures, tags and the runtime implementations in agreement;
//! the object linker and JIT symbol resolver cannot establish that agreement for callers.
//! [`crate::emit_object`] and [`crate::emit_jit`] own artifact construction; structural target
//! admission lives in [`crate::capability`], not in this wire-format catalogue.

/// Scalar wire type for a runtime parameter or result, not a semantic Faber type.
///
/// Integer variants specify width, not signedness; individual operations define the meaning
/// of their bits. Pointer types use the selected host ISA's pointer width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiTy {
    /// Eight-bit integer carrier, commonly a boolean or a small status sentinel.
    I8,
    /// Thirty-two-bit integer carrier for tags, flags, modes and process status.
    I32,
    /// Sixty-four-bit integer carrier for values, lengths and encoded payload bits.
    I64,
    /// IEEE binary64 carrier, also used for already-rounded narrower float values.
    F64,
    /// Host-width data, object or function pointer; pointee requirements are per symbol.
    Ptr,
}

/// Runtime import name and explicit scalar signature in the host C calling convention.
///
/// The lowering adds the hidden arena parameter except for `MAIN`. Public fields permit
/// custom descriptors, but do not check runtime availability, pointer validity or signature
/// compatibility. Use the catalogue constants for the matching `runtime/clif` implementation.
/// Lowering caches declarations by name alone, so two descriptors with the same name must
/// agree on their signature. The hidden-arena exception is also selected by `MAIN.name`,
/// not by the descriptor's position in [`RUNTIME_SYMBOLS`].
#[derive(Debug, Clone, Copy)]
pub struct RuntimeSymbol {
    /// Exact linker/JIT lookup name, including the runtime ABI version prefix.
    pub name: &'static str,
    /// Explicit parameters in call order, excluding the hidden arena pointer.
    /// An empty slice means there are no explicit arguments.
    pub params: &'static [AbiTy],
    /// Single scalar result, or `None` for a void ABI return.
    /// Nullable pointer results are expressed as `Some(AbiTy::Ptr)` instead.
    pub ret: Option<AbiTy>,
}

use AbiTy::{F64, I8, I32, I64, Ptr};

/// Print one signed integer line: (stream, value).
///
/// All `PRINT_*` imports append a newline: stream 0 selects buffered stdout and every
/// nonzero stream selects stderr. The compiler uses 1 for stderr. These imports do not
/// return an I/O status; the runtime ignores write failures.
pub const PRINT_I64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_i64",
    params: &[I32, I64],
    ret: None,
};
/// Print one float line: (stream, value, f32 flag).
/// A zero flag uses binary64 display; a nonzero flag rounds/displays as binary32.
pub const PRINT_F64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_f64",
    params: &[I32, F64, I32],
    ret: None,
};
/// Print one boolean line: (stream, value).
pub const PRINT_BOOL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_bool",
    params: &[I32, I8],
    ret: None,
};
/// Print one text line: (stream, text handle).
pub const PRINT_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_text",
    params: &[I32, Ptr],
    ret: None,
};
/// Print one raw-bits line: (stream, zero-extended pattern, width in bits).
pub const PRINT_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_bits",
    params: &[I32, I64, I32],
    ret: None,
};
/// Render a raw-bits value as text: (pattern, width in bits) -> text handle.
pub const TEXT_FROM_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_bits",
    params: &[I64, I32],
    ret: Some(Ptr),
};
/// Tagged-cell discriminator for a signed integer payload carried directly in 64 bits.
pub const TAG_INT: i64 = 0;
/// Internal discriminator for the code pointer in a function object.
pub const TAG_FUNCTION_CODE: i64 = 32;
/// Tagged-cell discriminator for an unsigned 64-bit integer payload carried as its raw pattern.
pub const TAG_U64: i64 = 24;
/// Tagged-cell discriminator for a 4 KiB page-aligned buffer (`p1`–`p32` / `pages[N]`) handle.
pub const TAG_PAGES: i64 = 28;
/// Tagged-cell discriminator for a `complex<T>` handle.
pub const TAG_COMPLEX: i64 = 29;
/// Tagged-cell discriminator for a fixed-width wide integer (`signed[65..=65535]` / `unsigned[65..=65535]`).
pub const TAG_WIDE_INT: i64 = 30;
/// Tagged-cell discriminator for a fixed-width wide raw-bits value (`bits[65..=65535]`).
pub const TAG_WIDE_BITS: i64 = 31;
/// Tagged-cell discriminator for IEEE binary64 payload bits, not a numeric integer cast.
pub const TAG_FLOAT: i64 = 1;
/// A float cell of declared `f32` width: the payload is still the `f64`
/// carrier of the `f32`-rounded value, and the tag makes the runtime render
/// and order it at single precision.
pub const TAG_FLOAT32: i64 = 18;
/// Tagged-cell discriminator for a boolean payload; zero is false, nonzero is true.
pub const TAG_BOOL: i64 = 2;
/// Tagged-cell discriminator for a text handle encoded in the payload bits.
/// The handle addresses the length header, not the first UTF-8 byte; see [`TEXT_HEADER`].
pub const TAG_TEXT: i64 = 3;
/// Base tagged-cell discriminator for raw bits, carried as a zero-extended pattern.
/// Widths 8, 16, 32 and 64 use `TAG_BITS + log2(width / 8)`: tags 4, 5, 6 and 7.
pub const TAG_BITS: i64 = 4;
/// Base tagged-cell discriminator for non-byte-aligned raw bits `bits[W]` (`1..=63`
/// excluding `8`, `16`, `32`), encoded as `TAG_BITS_WIDTH_BASE + W` (`101..=163`).
pub const TAG_BITS_WIDTH_BASE: i64 = 100;

/// Encode a raw-bits width (`1..=65535`) into its tagged-cell discriminator.
#[must_use]
pub const fn bits_tag(width: radix_types::BitsWidth) -> i64 {
    match width {
        radix_types::BitsWidth::B8 => TAG_BITS,
        radix_types::BitsWidth::B16 => TAG_BITS + 1,
        radix_types::BitsWidth::B32 => TAG_BITS + 2,
        radix_types::BitsWidth::B64 => TAG_BITS + 3,
        radix_types::BitsWidth::Width(bits) if bits > 64 => TAG_WIDE_BITS,
        radix_types::BitsWidth::Width(bits) => TAG_BITS_WIDTH_BASE + bits as i64,
    }
}
/// Tagged-cell discriminator for a runtime list handle.
pub const TAG_LIST: i64 = 8;
/// Tagged-cell discriminator for a 1 B/byte packed byte list (`PackedByteList`).
pub const TAG_PACKED_BYTES: i64 = 33;
/// `ByteListCarrier` discriminator for a polymorphic `List` backing.
pub const BYTE_LIST_CARRIER_LIST: i64 = 0;
/// `ByteListCarrier` discriminator for a UTF-8 text handle backing.
pub const BYTE_LIST_CARRIER_TEXT: i64 = 1;
/// `ByteListCarrier` discriminator for a checked `ByteView` window backing.
pub const BYTE_LIST_CARRIER_WINDOW: i64 = 2;
/// `ByteListCarrier` discriminator for a 1 B/byte `PackedByteList` backing.
pub const BYTE_LIST_CARRIER_PACKED: i64 = 3;
/// Tagged-cell discriminator for a device-bridge tensor registry handle, used only in
/// [`device`] bridge calls. The payload is the same nonzero `i64` handle a tensor value
/// carries inside generated code; zero is never a live tensor.
pub const TAG_TENSOR: i64 = 19;
/// Tagged-cell discriminator for a unit (`void`) argument, used only in [`device`] bridge
/// calls: the residual slot of a reverse-mode backward companion, `(params…, residual,
/// upstream)`, is a unit parameter. The payload is zero and never read; the bridge decodes
/// the cell as the runner's unit value so the dispatcher sees the interpreter's arguments.
pub const TAG_UNIT: i64 = 20;
/// Tagged-cell discriminator for a dense tensor flattened into an open-data list. Unlike
/// [`TAG_TENSOR`], its payload points to the flattened list rather than a device tensor handle.
pub const TAG_TENSOR_VALUE: i64 = 22;
/// Tagged-cell discriminator for a runtime record or variant handle.
pub const TAG_STRUCT: i64 = 9;
/// Tagged-cell discriminator for a tuple handle, kept distinct for recursive typed display.
pub const TAG_TUPLE: i64 = 23;
/// A homogeneous row-major register matrix handle.
pub const TAG_MATRIX: i64 = 25;
/// Tagged-cell discriminator for a boxed optional handle; zero payload denotes none.
pub const TAG_OPT: i64 = 10;
/// Tagged-cell discriminator for a runtime map or set handle.
pub const TAG_MAP: i64 = 11;
/// Tagged-cell discriminator for an insertion-ordered ledger handle.
pub const TAG_LEDGER: i64 = 21;
/// A `littera` element: the payload is a text handle of one letter; it
/// displays quoted with single quotes inside a collection.
pub const TAG_CHAR: i64 = 12;
/// A `match` element: a handle to a match record; it displays as its text.
pub const TAG_MATCH: i64 = 13;
/// A `regex` element: a handle to a compiled program; it displays as its
/// pattern.
pub const TAG_REGEX: i64 = 14;
/// Tagged-cell discriminator for an arena-owned decimal handle, including `d64` values.
/// The payload is an address, not the scale-8 stored integer carrier.
pub const TAG_DEC: i64 = 15;

/// The captured program arguments as a fresh list of text cells: () -> list handle.
/// The list excludes the host executable name and each text value is owned by the run arena.
pub const ENTRY_ARGS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_entry_args",
    params: &[],
    ret: Some(Ptr),
};

/// Map-construction flag selecting insertion-ordered ledger semantics.
pub const MAP_KIND_LEDGER: i64 = 2;

/// New empty map (flag 0), set (flag 1), or ledger (flag 2).
pub const MAP_NEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_new",
    params: &[I32],
    ret: Some(Ptr),
};
/// Insert or replace in place: (map, key tag, key bits, value tag, value bits).
/// Replacing an equal key preserves its position; a new key is appended. Tags determine
/// equality and how handle payloads are interpreted; the runtime does not infer their types.
pub const MAP_SET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_set",
    params: &[Ptr, I32, I64, I32, I64],
    ret: None,
};
/// Value bits for (map, key tag, key bits); a missing key traps and ends the run.
/// The result omits the stored value tag, so the caller must know its carrier.
pub const MAP_GET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_get",
    params: &[Ptr, I32, I64],
    ret: Some(I64),
};
/// Value as a boxed optional: (map, key tag, key bits) -> present value, or null for a missing key.
pub const MAP_GET_OPT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_get_opt",
    params: &[Ptr, I32, I64],
    ret: Some(Ptr),
};
/// Value of a `map<text, value>` as open data: (map, key tag, key bits) -> the stored box, or
/// a fresh box around a raw entry, or null for a missing key. An entry stored as an optional cell
/// is returned as it is rather than boxed again.
pub const MAP_GET_OPEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_get_open",
    params: &[Ptr, I32, I64],
    ret: Some(Ptr),
};
/// Element as a boxed optional: (list, zero-based index) -> present element, or null out of range.
/// Negative indices are out of range rather than counting from the end.
pub const LIST_GET_OPT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_get_opt",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Open optional element: return its existing box, box a raw element, or null on a miss.
pub const LIST_GET_OPT_FLAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_get_opt_flat",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Character as a boxed optional: (text, zero-based Unicode-scalar index) -> present text or null.
pub const TEXT_INDEX_OPT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_index_opt",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// A new list with one element appended: (list, tag, bits).
/// Leaves the source list unchanged and retains existing nested handles.
pub const LIST_APPENDED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_appended",
    params: &[Ptr, I32, I64],
    ret: Some(Ptr),
};
/// A new list of the half-open clamped range: (list, start, end).
/// Each negative bound becomes zero; end is capped at length, then start is capped at end.
/// Unlike [`LIST_RANGE`], out-of-bounds limits do not trap.
pub const LIST_SLICE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_slice",
    params: &[Ptr, I64, I64],
    ret: Some(Ptr),
};
/// A new text of the half-open Unicode-scalar range: (text, start, end).
/// Bounds are checked against `0..=char_len` and trap on out of bounds.
pub const TEXT_SLICE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_slice",
    params: &[Ptr, I64, I64],
    ret: Some(Ptr),
};
/// A suffix slice `start..char_len` of a text: (text, start) -> new text handle.
/// Bounds are checked against `0..=char_len` and trap on out of bounds.
pub const TEXT_SLICE_FROM: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_slice_from",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Pure byte-offset slice `start..end` for statically-known ASCII receivers:
/// (text, start, end) -> new text handle. Traps if out of `0..=byte_len`.
pub const TEXT_SLICE_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_slice_bytes",
    params: &[Ptr, I64, I64],
    ret: Some(Ptr),
};
/// A new list window: (list, mode, count), with 0 take, 1 take-last, 2 drop-first.
/// Negative counts become zero; counts beyond length select all or none as appropriate.
pub const LIST_WINDOW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_window",
    params: &[Ptr, I32, I64],
    ret: Some(Ptr),
};
/// Remove the first element in place and return its boxed optional; null for an empty list.
pub const LIST_REMOVE_FIRST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_remove_first",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Remove the last element in place and return its boxed optional; null for an empty list.
pub const LIST_REMOVE_LAST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_remove_last",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Reverse a list in place.
pub const LIST_REVERSE_IN_PLACE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_reverse_in_place",
    params: &[Ptr],
    ret: None,
};
/// A transformed text: 0 uppercase, 1 lowercase, 2 trim.
pub const TEXT_MAP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_map",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// A text test against a second text: 0 starts-with, 1 ends-with, 2 contains.
pub const TEXT_TEST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_test",
    params: &[Ptr, Ptr, I32],
    ret: Some(I8),
};
/// Search from a Unicode-scalar offset: (text, needle, offset). Negative offsets trap;
/// out-of-range offsets and unmatched needles return null, otherwise a boxed integer index.
/// An empty needle matches at every valid boundary, including the end of the text.
pub const TEXT_FIND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_find",
    params: &[Ptr, Ptr, I64],
    ret: Some(Ptr),
};
/// A list of the pieces of a text between delimiters.
pub const TEXT_SPLIT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_split",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// A text with every occurrence of one text replaced.
pub const TEXT_REPLACE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_replace",
    params: &[Ptr, Ptr, Ptr],
    ret: Some(Ptr),
};
/// Checked sum of a list of signed integer payloads; empty returns zero.
/// An intermediate `i64` overflow traps, even if later elements would bring the sum in range.
pub const LIST_SUM_I64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sum_i64",
    params: &[Ptr],
    ret: Some(I64),
};
/// Checked sum of unsigned 64-bit payloads, returned in the exact `u64` bit pattern.
pub const LIST_SUM_U64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sum_u64",
    params: &[Ptr],
    ret: Some(I64),
};
/// Exact sum of an integer list, returned as an `i128` through the low/high result channel.
/// `mode` 0 reads signed payloads; mode 1 reads unsigned 64-bit payloads.
/// Signed intermediates outside the exact `i64`/`u64` range trap before a typed store; unsigned
/// intermediates use the positive `i128` range.
pub const LIST_SUM_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sum_wide",
    params: &[Ptr, I32],
    ret: Some(I64),
};
/// Left-to-right sum of a list of binary64 payload bits; empty returns `0.0`.
/// Element tags are not checked and do not select a different accumulator precision.
pub const LIST_SUM_F64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sum_f64",
    params: &[Ptr],
    ret: Some(F64),
};
/// A new list with every element clamped by a scalar bound: mode 0 is the
/// integer minimum, 1 the integer maximum, 2 the float minimum, 3 the float
/// maximum (a float bound travels as its bits).
pub const LIST_EXTREMUM: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_extremum",
    params: &[Ptr, I64, I32],
    ret: Some(Ptr),
};
/// Structural equality of two maps; entries may occur in any order.
pub const MAP_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Structural equality of two ledgers; entries are compared in insertion order.
pub const LEDGER_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ledger_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Key membership: (map, key tag, key bits) -> 1 if present, otherwise 0.
pub const MAP_HAS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_has",
    params: &[Ptr, I32, I64],
    ret: Some(I8),
};
/// Remove a key in place: (map, key tag, key bits) -> 1 if removed, otherwise 0.
/// Remaining entries keep their relative order.
pub const MAP_REMOVE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_remove",
    params: &[Ptr, I32, I64],
    ret: Some(I8),
};
/// Entry count of a map or set, saturated at `i64::MAX`.
pub const MAP_LEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_len",
    params: &[Ptr],
    ret: Some(I64),
};
/// Keys as a new list in the map's current insertion order, retaining nested handles.
pub const MAP_KEYS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_keys",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Values as a new list in the same order as [`MAP_KEYS`], retaining nested handles.
pub const MAP_VALUES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_values",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Print a map or set line; the last argument selects the dynamic (`value`/`json`) display.
pub const PRINT_MAP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_map",
    params: &[I32, Ptr, I32],
    ret: None,
};
/// Render a map or set as text; the last argument selects the dynamic (`value`/`json`) display.
pub const TEXT_FROM_MAP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_map",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// Read one stdin line, returning none only when EOF precedes any bytes.
pub const READ_LINE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_read_line",
    params: &[],
    ret: Some(Ptr),
};
/// Read all remaining stdin bytes as UTF-8 text, returning none only when the stream has no bytes.
pub const READ_ALL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_read_all",
    params: &[],
    ret: Some(Ptr),
};
/// Allocate a present optional payload: (tag, bits) -> non-null optional handle.
/// Absence is represented separately by a null handle, not by any particular payload bits.
pub const OPT_SOME: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_opt_some",
    params: &[I32, I64],
    ret: Some(Ptr),
};
/// Payload bits of a present optional; none ends the run.
pub const OPT_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_opt_bits",
    params: &[Ptr],
    ret: Some(I64),
};
/// Payload bits, or the fallback bits when none: (optional, fallback).
pub const OPT_BITS_OR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_opt_bits_or",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Optional equality: both none, or both present with equal payloads.
pub const OPT_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_opt_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Print an optional line; the last argument selects the dynamic (`value`/`json`) display.
pub const PRINT_OPT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_opt",
    params: &[I32, Ptr, I32],
    ret: None,
};
/// Render an optional as text; the last argument selects the dynamic (`value`/`json`) display.
pub const TEXT_FROM_OPT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_opt",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// Render a union payload, including coded built-in fault records.
pub const TEXT_FROM_UNION: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_union",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// New empty record: (name text handle, variant flag). A variant with no
/// fields displays as its bare name.
pub const RECORD_NEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_record_new",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Structural equality of two records or variants.
pub const RECORD_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_record_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Structural equality of two lists or tuples.
pub const LIST_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Set or extend to a field: (record, zero-based index, field-name text handle, tag, bits).
/// A negative index is treated as zero. Extension fills skipped positions with the supplied
/// field name and integer-zero payloads; construction must initialize every meaningful field.
pub const RECORD_SET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_record_set",
    params: &[Ptr, I64, Ptr, I32, I64],
    ret: None,
};
/// Field bits at (record, zero-based index); a negative or missing index returns zero.
/// Zero is not a presence indicator: the caller must already know the field and its tag.
pub const RECORD_GET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_record_get",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Recursively copy a tagged value: (tag, bits) -> payload bits with the same outer tag.
/// Lists, records, maps/sets and present optionals are rebuilt, including nested mutable
/// containers. Other payloads are retained; null optionals remain null. Cyclic object
/// graphs are not detected, so callers must not supply one.
pub const DUPLICATE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_duplicate",
    params: &[I32, I64],
    ret: Some(I64),
};
/// Print a record line.
pub const PRINT_RECORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_record",
    params: &[I32, Ptr],
    ret: None,
};
/// Render a record as text.
pub const TEXT_FROM_RECORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_record",
    params: &[Ptr],
    ret: Some(Ptr),
};

/// Render a conversion fault from its variant and site type names; null means unknown identity.
pub const CONVERSION_FAULT_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_conversion_fault_text",
    params: &[Ptr, Ptr, Ptr],
    ret: Some(Ptr),
};

/// Render a built-in fault record as code-prefixed text, or null for an unknown carrier.
pub const FAULT_RECORD_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_fault_record_text",
    params: &[Ptr],
    ret: Some(Ptr),
};

/// Render the bare sentence of a statically verified built-in fault record, or null.
pub const FAULT_RECORD_MESSAGE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_fault_record_message",
    params: &[Ptr],
    ret: Some(Ptr),
};

/// New empty list.
pub const LIST_NEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_new",
    params: &[],
    ret: Some(Ptr),
};
/// New zero-filled register matrix: (rows, columns, element tag) -> handle.
pub const MATRIX_NEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_matrix_new",
    params: &[I64, I64, I32],
    ret: Some(Ptr),
};
/// Structural equality of two register matrices: (left, right) -> `1` or `0`.
pub const MATRIX_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_matrix_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Three-way order of two register matrices: -1, 0 or 1.
pub const MATRIX_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_matrix_compare",
    params: &[Ptr, Ptr],
    ret: Some(I64),
};
/// New empty list with a capacity hint: (element count). The hint is advisory;
/// the runtime clamps a negative or absurd count instead of failing the run.
pub const LIST_WITH_CAPACITY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_with_capacity",
    params: &[I64],
    ret: Some(Ptr),
};
/// Append one element: (list, tag, bits).
pub const LIST_PUSH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_push",
    params: &[Ptr, I32, I64],
    ret: None,
};
/// Allocate a private empty packed byte list (24-byte header, 0 element bytes).
pub const PACKED_BYTE_LIST_NEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_new",
    params: &[],
    ret: Some(Ptr),
};
/// Allocate an empty packed byte list with a byte capacity hint.
pub const PACKED_BYTE_LIST_WITH_CAPACITY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_with_capacity",
    params: &[I64],
    ret: Some(Ptr),
};
/// Clone a packed byte list into a fresh 1 B/byte allocation.
pub const PACKED_BYTE_LIST_CLONE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_clone",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Allocate a packed byte list filled with `count` copies of `byte`.
pub const PACKED_BYTE_LIST_REPEAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_repeat",
    params: &[I8, I64],
    ret: Some(Ptr),
};
/// Expand a packed byte list into a polymorphic `List` of `TAG_BITS` cells.
pub const PACKED_BYTE_LIST_TO_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_to_list",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Compact a polymorphic `List` of byte cells into a 1 B/byte packed byte list.
pub const PACKED_BYTE_LIST_FROM_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_from_list",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Number of bytes in a packed byte list.
pub const PACKED_BYTE_LIST_LEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_len",
    params: &[Ptr],
    ret: Some(I64),
};
/// Append one byte to a private packed byte list (cold growth path).
pub const PACKED_BYTE_LIST_PUSH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_push",
    params: &[Ptr, I8],
    ret: None,
};
/// Remove and return the last byte as a boxed optional, or null if empty.
pub const PACKED_BYTE_LIST_POP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_pop",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Read one zero-extended byte from a private packed byte list (cold OOB trap path).
pub const PACKED_BYTE_LIST_GET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_get",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Read one byte as a boxed optional, or null when out of range.
pub const PACKED_BYTE_LIST_GET_OPT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_get_opt",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Overwrite one byte at `index`; traps out of range.
pub const PACKED_BYTE_LIST_SET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_set",
    params: &[Ptr, I64, I8],
    ret: None,
};
/// Append every byte of `source` onto `list`.
pub const PACKED_BYTE_LIST_EXTEND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_extend",
    params: &[Ptr, Ptr],
    ret: None,
};
/// Append every byte of a `ByteListCarrier` onto `list`.
pub const PACKED_BYTE_LIST_EXTEND_CARRIER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_extend_carrier",
    params: &[Ptr, I64, Ptr],
    ret: None,
};
/// Concatenate two packed byte lists into a fresh allocation.
pub const PACKED_BYTE_LIST_CONCAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_concat",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Return a fresh packed byte list with one byte appended.
pub const PACKED_BYTE_LIST_APPEND_IMMUTABLE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_append_immutable",
    params: &[Ptr, I8],
    ret: Some(Ptr),
};
/// Return a fresh packed byte list for the clamped range `start..end`.
pub const PACKED_BYTE_LIST_SLICE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_slice",
    params: &[Ptr, I64, I64],
    ret: Some(Ptr),
};
/// Return a fresh packed byte list selected by an interval handle.
pub const PACKED_BYTE_LIST_RANGE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_range",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Return a packed byte-list window: (list, mode, count).
pub const PACKED_BYTE_LIST_WINDOW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_window",
    params: &[Ptr, I32, I64],
    ret: Some(Ptr),
};
/// Reverse a packed byte list in place.
pub const PACKED_BYTE_LIST_REVERSE_IN_PLACE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_reverse_in_place",
    params: &[Ptr],
    ret: None,
};
/// Return a reversed copy of a packed byte list.
pub const PACKED_BYTE_LIST_REVERSED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_reversed",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Remove and return the first byte as a boxed optional, or null if empty.
pub const PACKED_BYTE_LIST_REMOVE_FIRST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_remove_first",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Remove and return the last byte as a boxed optional, or null if empty.
pub const PACKED_BYTE_LIST_REMOVE_LAST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_remove_last",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Return an ascending sorted copy of a packed byte list.
pub const PACKED_BYTE_LIST_SORTED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_sorted",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Test whether a byte occurs in a packed byte list.
pub const PACKED_BYTE_LIST_CONTAINS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_contains",
    params: &[Ptr, I64],
    ret: Some(I8),
};
/// Return the first index of a byte in a packed byte list, or `-1`.
pub const PACKED_BYTE_LIST_INDEX_OF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_index_of",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Three-way lexicographic unsigned comparison of two packed byte lists.
pub const PACKED_BYTE_LIST_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_compare",
    params: &[Ptr, Ptr],
    ret: Some(I64),
};
/// Structural equality of two packed byte lists.
pub const PACKED_BYTE_LIST_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Print a packed byte-list line: (stream, list, dynamic).
pub const PACKED_BYTE_LIST_PRINT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_print",
    params: &[I32, Ptr, I32],
    ret: None,
};
/// Render a packed byte list as text: (list, dynamic) -> text handle.
pub const PACKED_BYTE_LIST_TO_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_to_text",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Decode a packed byte list to text under `mode`: (list, mode) -> nullable text handle.
pub const PACKED_BYTE_LIST_DECODE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_decode",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Decode a scalar from the leading `width` bytes of a packed byte list.
pub const PACKED_BYTE_LIST_READ_SCALAR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_read_scalar",
    params: &[Ptr, I32, I32],
    ret: Some(I64),
};
/// Append an encoded scalar directly onto a packed byte list.
pub const PACKED_BYTE_LIST_APPEND_ENCODED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_append_encoded_bytes",
    params: &[Ptr, I64, I32, I32],
    ret: Some(Ptr),
};
/// Encode one scalar into a fresh packed byte list.
pub const PACKED_BYTE_LIST_SCALAR_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_scalar_bytes",
    params: &[I64, I32, I32],
    ret: Some(Ptr),
};
/// Encode every element of a list into a fresh packed byte list.
pub const PACKED_BYTE_LIST_ENCODE_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_encode_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Regroup a packed byte list into `to`-bit elements.
pub const PACKED_BYTE_LIST_REWIDTH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_list_rewidth",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Create a zero-copy checked `ByteView` over a packed byte list.
pub const PACKED_BYTE_VIEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_byte_view",
    params: &[Ptr, I64, I64],
    ret: Some(Ptr),
};
/// Copy a checked `ByteView` window into a fresh packed byte list.
pub const BYTE_VIEW_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_view_packed_bytes",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Materialize a carrier's clamped range into a packed byte list.
pub const BYTE_LIST_SLICE_PACKED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_slice_packed",
    params: &[I64, Ptr, I64, I64],
    ret: Some(Ptr),
};
/// Materialize a reversed carrier into a packed byte list.
pub const BYTE_LIST_REVERSED_PACKED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_reversed_packed",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a sorted carrier into a packed byte list.
pub const BYTE_LIST_SORTED_PACKED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_sorted_packed",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a carrier with one byte appended into a packed byte list.
pub const BYTE_LIST_APPENDED_PACKED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_appended_packed",
    params: &[I64, Ptr, I64],
    ret: Some(Ptr),
};
/// Unbox an open-data byte list directly into a packed byte list.
pub const DYN_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_packed_bytes",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Encode a UTF-8 text handle directly into a packed byte list.
pub const TEXT_ENCODE_PACKED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_encode_packed",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Convert small `bits[8..=64]` to a packed `b8` list.
pub const BITS_SMALL_TO_PACKED_B8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_to_packed_b8",
    params: &[I64, I64, I8],
    ret: Some(Ptr),
};
/// Convert wide `bits[W]` to a packed `b8` list.
pub const BITS_WIDE_TO_PACKED_B8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_to_packed_b8",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Convert a packed `b8` list to small `bits[8..=64]`.
pub const BITS_SMALL_FROM_PACKED_B8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_from_packed_b8",
    params: &[Ptr, I64, I8],
    ret: Some(I64),
};
/// Convert a packed `b8` list to wide `bits[W]` into caller slot `out`.
pub const BITS_WIDE_FROM_PACKED_B8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_from_packed_b8",
    params: &[Ptr, I64, I8, Ptr],
    ret: Some(Ptr),
};
/// Convert `list<bits[W]>` to a flat packed `b8` list.
pub const LIST_BITS_TO_PACKED_B8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_bits_to_packed_b8",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Convert a packed `b8` list to `list<bits[W]>`.
pub const PACKED_B8_TO_LIST_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_b8_to_list_bits",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Decode a packed byte list into scalar `complex<T>`.
pub const COMPLEX_FROM_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_from_packed_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Encode scalar `complex<T>` into a packed byte list.
pub const COMPLEX_TO_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_to_packed_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Decode a packed byte list into `list<complex<T>>`.
pub const COMPLEX_LIST_FROM_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_list_from_packed_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Encode `list<complex<T>>` into a packed byte list.
pub const COMPLEX_LIST_TO_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_list_to_packed_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Encode `inf` into a minimal two's-complement packed byte list.
pub const INF_TO_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_to_packed_bytes",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Decode a two's-complement packed byte list into `inf`.
pub const INF_FROM_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_from_packed_bytes",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Convert `pages[N]` into a packed `b8` list.
pub const PAGES_TO_PACKED_B8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_to_packed_b8",
    params: &[Ptr, I8],
    ret: Some(Ptr),
};
/// Convert a packed `b8` list into `pages[N]`.
pub const PAGES_FROM_PACKED_B8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_from_packed_b8",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Materialize a conversation directly into a 1 B/byte packed byte list.
pub const SERMO_MATERIALIZE_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_packed_bytes",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Read one element's tag: (list, zero-based index) -> tag. Companion to
/// [`LIST_GET`] for embedder bridges that must re-discriminate mixed cells;
/// an index out of range ends the run.
pub const LIST_TAG: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_tag",
    params: &[Ptr, I64],
    ret: Some(I32),
};
/// Append every element of the second list to the first.
pub const LIST_EXTEND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_extend",
    params: &[Ptr, Ptr],
    ret: None,
};
/// Create a checked non-owning view: (list, start, size) -> null or descriptor.
pub const BYTE_VIEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_view",
    params: &[Ptr, I64, I64],
    ret: Some(Ptr),
};
/// Construct a prevalidated byte-list window from a tagged carrier.
pub const BYTE_LIST_VIEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_view",
    params: &[I64, Ptr, I64, I64],
    ret: Some(Ptr),
};
/// Read from a view after checking the index against its static length.
pub const BYTE_VIEW_GET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_view_get",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Decode a scalar off a checked view's window: (view, width, flags) -> bits.
/// Flags match [`LIST_READ_SCALAR`]; the generated code owns the static-length
/// mismatch failure, so the read never builds an intermediate list.
pub const BYTE_VIEW_READ_SCALAR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_view_read_scalar",
    params: &[Ptr, I32, I32],
    ret: Some(I64),
};
/// Copy a checked view's window into a fresh owned byte list: (view, size) -> list handle.
pub const BYTE_VIEW_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_view_bytes",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Length of a borrowed byte-list carrier: (kind, handle).
pub const BYTE_LIST_LEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_len",
    params: &[I64, Ptr],
    ret: Some(I64),
};
/// Decode a scalar from a borrowed byte-list carrier: (kind, handle, width, flags).
/// The caller checks length; flags match [`LIST_READ_SCALAR`].
pub const BYTE_LIST_READ_SCALAR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_read_scalar",
    params: &[I64, Ptr, I32, I32],
    ret: Some(I64),
};
/// Read a byte from a carrier, trapping on an invalid index.
pub const BYTE_LIST_GET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_get",
    params: &[I64, Ptr, I64],
    ret: Some(I64),
};
/// Read a byte as an optional, returning none for an invalid index.
pub const BYTE_LIST_GET_OPT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_get_opt",
    params: &[I64, Ptr, I64],
    ret: Some(Ptr),
};
/// Materialize a carrier's clamped half-open range.
pub const BYTE_LIST_SLICE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_slice",
    params: &[I64, Ptr, I64, I64],
    ret: Some(Ptr),
};
/// Test a byte-list carrier for a byte.
pub const BYTE_LIST_CONTAINS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_contains",
    params: &[I64, Ptr, I64],
    ret: Some(I8),
};
/// Compare two byte-list carriers.
pub const BYTE_LIST_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_compare",
    params: &[I64, Ptr, I64, Ptr],
    ret: Some(I64),
};
/// Materialize a reversed byte-list carrier.
pub const BYTE_LIST_REVERSED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_reversed",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a sorted byte-list carrier.
pub const BYTE_LIST_SORTED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_sorted",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a byte-list carrier with one byte appended.
pub const BYTE_LIST_APPENDED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_appended",
    params: &[I64, Ptr, I64],
    ret: Some(Ptr),
};
/// Decode a borrowed byte-list carrier directly into `to`-bit elements without materializing a byte list.
pub const BYTE_LIST_REWIDTH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_byte_list_rewidth",
    params: &[I64, Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Number of list elements, saturated at `i64::MAX`.
pub const LIST_LEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_len",
    params: &[Ptr],
    ret: Some(I64),
};
/// Element bits at (list, zero-based index); a negative or out-of-range index traps.
/// No tag accompanies the result; the caller must know how to interpret its payload.
pub const LIST_GET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_get",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Current payload address of one `f64` cell: (list, zero-based index) -> non-null pointer.
/// A negative or out-of-range index traps with the ordinary list-index failure; a cell with
/// another tag traps rather than exposing its payload as float bits. The address is valid only
/// until the next operation that can grow the list; callers reacquire it for every access.
pub const LIST_F64_CELL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_f64_cell",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Current payload address of one signed `i64` cell: (list, zero-based index) -> non-null pointer.
/// Bounds and tag failures trap as for [`LIST_F64_CELL`]. Reacquire the address for every access;
/// list growth can replace the backing allocation.
pub const LIST_I64_CELL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_i64_cell",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Current payload address of one bool cell: (list, zero-based index) -> non-null pointer.
/// Bounds and tag failures trap as for [`LIST_F64_CELL`]. Reacquire the address for every access;
/// list growth can replace the backing allocation.
pub const LIST_BOOL_CELL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_bool_cell",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Overwrite an element in place: (list, zero-based index, tag, bits).
/// A negative or out-of-range index traps; this operation never grows the list.
pub const LIST_SET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_set",
    params: &[Ptr, I64, I32, I64],
    ret: None,
};
/// Membership: (list, tag, bits) -> 0/1.
pub const LIST_CONTAINS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_contains",
    params: &[Ptr, I32, I64],
    ret: Some(I8),
};
/// A new reversed copy.
pub const LIST_REVERSED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_reversed",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// A new sorted copy (ascending).
pub const LIST_SORTED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sorted",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Stable top-k selection as a tuple of values and indices.
pub const LIST_TOPK: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_topk",
    params: &[I64, Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Stable original indices in ascending or descending element order.
pub const LIST_ARGSORT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_argsort",
    params: &[Ptr, I8],
    ret: Some(Ptr),
};
/// A new copy ordered stably by (list, parallel key list).
/// A length mismatch traps. Keys must have compatible tags for runtime ordering; ties
/// preserve source order. Both inputs remain unchanged.
pub const LIST_SORTED_BY_KEYS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sorted_by_keys",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Print a list line; the last argument selects the dynamic (`value`/`json`) display.
pub const PRINT_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_list",
    params: &[I32, Ptr, I32],
    ret: None,
};
/// Print a tuple line using the active locale's tuple word.
pub const PRINT_TUPLE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_tuple",
    params: &[I32, Ptr, I32],
    ret: None,
};
/// Render a list as text; the last argument selects the dynamic (`value`/`json`) display.
pub const TEXT_FROM_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_list",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// One Unicode scalar of a text: (text, zero-based scalar index) -> new text handle.
/// A negative or out-of-range index traps; indices are neither byte nor grapheme offsets.
pub const TEXT_INDEX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_index",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Concatenate two texts: (left, right) -> new text handle.
pub const TEXT_CONCAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_concat",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Join counted text handles into one new text: (count, parts) -> new text handle.
pub const TEXT_JOIN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_join",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Join a text list with a separator in one pass: (list, separator) -> new text handle.
pub const TEXT_JOIN_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_join_list",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Render an integer as text: value -> text handle.
pub const TEXT_FROM_I64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_i64",
    params: &[I64],
    ret: Some(Ptr),
};
/// Render a float as text: (value, f32 flag) -> text handle.
/// A zero flag uses binary64 display; a nonzero flag rounds/displays as binary32.
pub const TEXT_FROM_F64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_f64",
    params: &[F64, I32],
    ret: Some(Ptr),
};
/// Render a boolean as text with the program's output tokens.
pub const TEXT_FROM_BOOL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_bool",
    params: &[I8],
    ret: Some(Ptr),
};
/// Render the active locale's typed-tuple prefix (`"{tuple} ["`) as a text handle.
///
/// Typed tuple display reads this at runtime so shared multi-entry JIT helpers honor each
/// shim's installed tokens instead of baking the first entry's tuple word while lowering.
pub const TEXT_TUPLE_PREFIX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_tuple_prefix",
    params: &[],
    ret: Some(Ptr),
};
/// Render one text value as the quoted/escaped form used for typed collection elements.
pub const TEXT_DEBUG: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_debug",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Text equality: (left, right) -> 0/1.
pub const TEXT_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Text ordering by bytes: (left, right) -> -1, 0 or 1.
pub const TEXT_CMP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_cmp",
    params: &[Ptr, Ptr],
    ret: Some(I64),
};
/// Text length in Unicode scalars, not UTF-8 bytes or grapheme clusters.
pub const TEXT_LEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_len",
    params: &[Ptr],
    ret: Some(I64),
};
/// Text length in UTF-8 bytes in O(1), used for statically-known ASCII receivers.
pub const TEXT_BYTE_LEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_byte_len",
    params: &[Ptr],
    ret: Some(I64),
};
/// Narrow a text to ASCII: (text) -> the same handle when every byte is below 0x80, null when
/// any byte is not. Success is the identity because the ascii carrier is a text handle; a null
/// result is the conversion failure the caller reports, not an allocation failure.
pub const TEXT_ASCII: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_ascii",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Parse a text as a boolean by exact word match against the program's
/// display words: 1 true word, 0 false word, -1 any other text.
pub const TEXT_PARSE_BOOL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_parse_bool",
    params: &[Ptr],
    ret: Some(I8),
};
/// Abort with a text message (`abort: <message>` on stderr, exit 1). Never
/// returns.
pub const ABORT_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_abort_text",
    params: &[Ptr],
    ret: None,
};
/// Abort with a record value (`abort: <display>` on stderr). A registered
/// fault variant leads with its stable code and exits with its class. Never
/// returns.
pub const ABORT_RECORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_abort_record",
    params: &[Ptr],
    ret: None,
};
/// Trap with a message: (pointer, length). Never returns.
pub const TRAP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap",
    params: &[Ptr, I64],
    ret: None,
};
/// Trap with a runtime text handle (inline or view): (text). Never returns.
pub const TRAP_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_text",
    params: &[Ptr],
    ret: None,
};
/// Trap with a record value (`error: <display>` on stderr). A registered fault
/// variant leads with its stable code and exits with its class. Never returns.
pub const TRAP_RECORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_record",
    params: &[Ptr],
    ret: None,
};
/// Trap with a registered fault: (code pointer, code length, message pointer,
/// message length). Never returns; the line is `error[ERRnnn]: <message>` in
/// the program-logic class.
pub const TRAP_FAULT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_fault",
    params: &[Ptr, I64, Ptr, I64],
    ret: None,
};
/// Trap with a conversion failure message: (pointer, length). Never returns;
/// the exit status is the conversion class.
pub const TRAP_CONVERSION: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_conversion",
    params: &[Ptr, I64],
    ret: None,
};
/// Trap with a conversion failure text handle (inline or view): (text). Never returns;
/// the exit status is the conversion class.
pub const TRAP_CONVERSION_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_conversion_text",
    params: &[Ptr],
    ret: None,
};
/// Trap on a conversion failure rebuilt from its compile-time site labels:
/// (from pointer, to pointer, out-of-range flag). Never returns; the exit status
/// is the conversion class and the line carries the registered code.
pub const TRAP_CONVERSION_FAULT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_conversion_fault",
    params: &[Ptr, Ptr, I8],
    ret: None,
};
/// Trap on a nonzero conversion status: (status). Never returns; the exit status
/// is the conversion class and the line carries the registered code.
pub const TRAP_CONVERSION_STATUS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_conversion_status",
    params: &[I32],
    ret: None,
};
/// Trap on a failed implicit store: (value, suffix pointer, suffix byte length,
/// unsigned-slot flag). The runtime words it `error: <value><suffix>`, adding
/// the unsigned-slot note for a negative value. Never returns.
pub const TRAP_STORE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_store",
    params: &[I64, Ptr, I64, I8],
    ret: None,
};
/// Trap on a failed trapping-float store: (original value, suffix pointer, suffix byte length).
/// Never returns; the runtime renders the value using the language's float display format.
pub const TRAP_FLOAT_STORE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_float_store",
    params: &[F64, Ptr, I64],
    ret: None,
};
/// Recoverable float-store failure text: (value, suffix pointer, suffix byte length,
/// f32-narrow flag) -> text.
///
/// Digits match Go `strconv.FormatFloat(..., 'g', -1, bits)` with `bits = 32` when the
/// narrow flag is nonzero and `bits = 64` otherwise — not `display_fractus`.
pub const FLOAT_STORE_MESSAGE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_float_store_message",
    params: &[F64, Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Print one signed integer line for an exact intermediate beyond the 64-bit
/// carrier: (stream, low half, high half).
pub const PRINT_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_print_wide",
    params: &[I32, I64, I64],
    ret: None,
};
/// Render an exact intermediate as text: (low half, high half) -> text handle.
pub const TEXT_FROM_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_from_wide",
    params: &[I64, I64],
    ret: Some(Ptr),
};
/// [`TRAP_STORE`] for an exact intermediate: (low half, high half, suffix
/// pointer, suffix length, unsigned-slot flag).
pub const TRAP_STORE_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_store_wide",
    params: &[I64, I64, Ptr, I64, I8],
    ret: None,
};
/// Exact product of two 128-bit intermediates: (a low, a high, b low, b high)
/// -> low half; the high half is read from [`WIDE_HI`]. A product outside the
/// exact range [-2^63, 2^64 - 1] ends the run with the runner's wording.
pub const WIDE_MUL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_mul",
    params: &[I64, I64, I64, I64],
    ret: Some(I64),
};
/// Floor quotient (remainder flag 0) or floor remainder (flag 1) of two
/// 128-bit intermediates: (a low, a high, b low, b high, flag) -> low half;
/// the high half is read from [`WIDE_HI`]. A zero divisor ends the run.
/// Inputs must be within the compiler's exact range `[-2^63, 2^64 - 1]`;
/// the runtime does not guard every overflow possible for arbitrary `i128` pairs.
pub const WIDE_DIV: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_div",
    params: &[I64, I64, I64, I64, I32],
    ret: Some(I64),
};
/// The high half of the latest [`WIDE_MUL`] or [`WIDE_DIV`] result.
/// The slot is process-global: consume it before another wide operation overwrites it;
/// this is not a multi-value C return or a result attached to a particular arena.
pub const WIDE_HI: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_hi",
    params: &[],
    ret: Some(I64),
};
/// A one-letter text from a text of exactly one Unicode scalar: text -> the
/// same handle, or null when the text does not hold exactly one scalar.
pub const CHAR_FROM_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_from_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// A one-letter text from a code point: value -> text handle, or null for a
/// surrogate or a value outside Unicode.
pub const CHAR_FROM_CODE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_from_code",
    params: &[I64],
    ret: Some(Ptr),
};
/// A one-letter text from a decimal digit: value -> text handle, or null
/// outside 0 to 9.
pub const CHAR_FROM_DIGIT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_from_digit",
    params: &[I64],
    ret: Some(Ptr),
};
/// The code point of a one-letter text, or zero unless it contains exactly one Unicode scalar.
/// Zero also represents U+0000, so callers must establish the one-letter invariant first.
pub const CHAR_CODE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_code",
    params: &[Ptr],
    ret: Some(I64),
};
/// The ASCII decimal digit a one-letter text holds, or -1 for any other text.
pub const CHAR_DIGIT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_digit",
    params: &[Ptr],
    ret: Some(I64),
};
/// Test Unicode general category Decimal_Number (Nd) on a one-scalar char handle.
/// Other numeric characters do not match. Returns an I8 boolean; a live text
/// that is not exactly one scalar returns false.
pub const CHAR_IS_DIGIT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_is_digit",
    params: &[Ptr],
    ret: Some(I8),
};
/// Test Unicode derived property Alphabetic on a one-scalar char handle. Returns an I8 boolean;
/// a live text that is not exactly one scalar returns false.
pub const CHAR_IS_LETTER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_is_letter",
    params: &[Ptr],
    ret: Some(I8),
};
/// Test Unicode White_Space property on a one-scalar char handle. Returns an I8 boolean;
/// a live text that is not exactly one scalar returns false.
pub const CHAR_IS_SPACE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_is_space",
    params: &[Ptr],
    ret: Some(I8),
};
/// Test Unicode derived property Uppercase on a one-scalar char handle. Returns an I8 boolean;
/// a live text that is not exactly one scalar returns false.
pub const CHAR_IS_UPPER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_is_upper",
    params: &[Ptr],
    ret: Some(I8),
};
/// Test Unicode derived property Lowercase on a one-scalar char handle. Returns an I8 boolean;
/// a live text that is not exactly one scalar returns false.
pub const CHAR_IS_LOWER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_is_lower",
    params: &[Ptr],
    ret: Some(I8),
};
/// Test Unicode general category Control (Cc) on a one-scalar char handle. Returns an I8 boolean;
/// a live text that is not exactly one scalar returns false.
pub const CHAR_IS_CONTROL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_is_control",
    params: &[Ptr],
    ret: Some(I8),
};
/// Test ASCII range U+0000 through U+007F on a one-scalar char handle. Returns an I8 boolean;
/// a live text that is not exactly one scalar returns false.
pub const CHAR_IS_ASCII: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_char_is_ascii",
    params: &[Ptr],
    ret: Some(I8),
};
/// Select the runtime import for a scalar classification identity.
///
/// This mapping does not admit source calls or perform MIR lowering. The caller supplies
/// a live one-scalar text handle; each import returns an I8 boolean.
#[must_use]
pub fn char_classification_symbol(predicate: radix_types::CharClassification) -> RuntimeSymbol {
    use radix_types::CharClassification;
    match predicate {
        CharClassification::Digit => CHAR_IS_DIGIT,
        CharClassification::Letter => CHAR_IS_LETTER,
        CharClassification::Space => CHAR_IS_SPACE,
        CharClassification::Upper => CHAR_IS_UPPER,
        CharClassification::Lower => CHAR_IS_LOWER,
        CharClassification::Control => CHAR_IS_CONTROL,
        CharClassification::Ascii => CHAR_IS_ASCII,
    }
}

/// The letters of a text as a list: text -> list of one-letter texts, one
/// per Unicode scalar.
pub const TEXT_CHARS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_chars",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// The `b16` pattern of an `f16` value held as `f64`: value -> pattern.
pub const F16_TO_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_f16_to_bits",
    params: &[F64],
    ret: Some(I64),
};
/// The `f16` value of a `b16` pattern, held as `f64`: pattern -> value.
pub const F16_FROM_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_f16_from_bits",
    params: &[I64],
    ret: Some(F64),
};
/// Round `f64` once into a packed parameterized float format `(signed<<16)|(E<<8)|M`.
pub const PARAM_FLOAT_ROUND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_param_float_round",
    params: &[F64, I32],
    ret: Some(F64),
};
/// Saturating-round `f64` into a packed parameterized float format.
pub const PARAM_FLOAT_SATURATING_ROUND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_param_float_saturating_round",
    params: &[F64, I32],
    ret: Some(F64),
};
/// Encode `f64` into a packed parameterized float format's bit pattern.
pub const PARAM_FLOAT_TO_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_param_float_to_bits",
    params: &[F64, I32],
    ret: Some(I64),
};
/// Decode a packed parameterized float format bit pattern into exact `f64`.
pub const PARAM_FLOAT_FROM_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_param_float_from_bits",
    params: &[I64, I32],
    ret: Some(F64),
};
/// Compute single-rounded `x * 2^k` in a packed binary float format.
pub const FLOAT_LDEXP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_float_ldexp",
    params: &[F64, I64, I8, I32],
    ret: Some(F64),
};
/// Compute exact single-rounded fused multiply-add `a * b + c` in a packed binary float format.
pub const FLOAT_FMA: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_float_fma",
    params: &[F64, F64, F64, I32],
    ret: Some(F64),
};
/// Compile a pattern text: text -> regex handle, or null when the pattern is
/// rejected (its payload is [`REGEX_ERROR`]).
pub const REGEX_COMPILE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_compile",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// The payload of the latest rejected pattern, copied into a new text handle.
/// Read after a null [`REGEX_COMPILE`] result, before another rejection replaces the shared
/// slot. A successful compilation does not clear the previous failure payload.
pub const REGEX_ERROR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_error",
    params: &[],
    ret: Some(Ptr),
};
/// A regex literal's pattern text -> regex handle; an invalid constant ends
/// the run.
pub const REGEX_LITERAL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_literal",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Whether a regex matches anywhere in a text: (regex, text) -> bool.
pub const REGEX_MATCHES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_matches",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// The leftmost-first match: (regex, text) -> a present optional or null.
pub const REGEX_FIND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_find",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Every non-overlapping match: (regex, text) -> list of matches.
pub const REGEX_FIND_ALL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_find_all",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// The pieces between the matches: (regex, text) -> list of texts.
pub const REGEX_SPLIT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_split",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Every match replaced by a literal text: (regex, text, replacement) -> text.
pub const REGEX_REPLACE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_replace",
    params: &[Ptr, Ptr, Ptr],
    ret: Some(Ptr),
};
/// The i-th match replaced by the i-th text of a list: (regex, text,
/// replacements) -> text. A replacement-count mismatch traps; list payloads must be texts.
pub const REGEX_REPLACE_EACH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_replace_each",
    params: &[Ptr, Ptr, Ptr],
    ret: Some(Ptr),
};
/// The text of a match.
pub const MATCH_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_match_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// The code-point offset where a match starts.
pub const MATCH_START: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_match_start",
    params: &[Ptr],
    ret: Some(I64),
};
/// The code-point offset where a match ends.
pub const MATCH_END: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_match_end",
    params: &[Ptr],
    ret: Some(I64),
};
/// A numbered group: (match, zero-based index) -> boxed present text, or null if the
/// index is negative/out of range or the group did not participate. Group 0 is the full match.
pub const MATCH_GROUP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_match_group",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// A named group: (match, name text) -> boxed present text, or null if the name is
/// absent or the group did not participate.
pub const MATCH_NAMED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_match_named",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// A pattern text matching the text literally.
pub const TEXT_ESCAPE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_escape",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// The pattern of a regex, as a text (its display).
pub const REGEX_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_regex_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Install the program's output tokens (true, false, none, tuple), each as
/// (pointer, byte length), with no required trailing NUL.
/// The runtime copies these bytes into process-wide state on the first installation;
/// later calls do not replace already initialized tokens.
pub const SET_DISPLAY_TOKENS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_set_display_tokens",
    params: &[Ptr, I64, Ptr, I64, Ptr, I64, Ptr, I64],
    ret: None,
};

/// Print the program's generated `--help` text when the captured arguments ask for it:
/// (pointer, byte length) -> 1 when help was printed, else 0.
///
/// The text is raw UTF-8 without a trailing newline. A request is `--help` or `-h` before a
/// `--` argument. The runtime prints the text followed by one newline to stdout and the entry
/// shim then returns status zero without running the program.
pub const CLI_HELP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_cli_help",
    params: &[Ptr, I64],
    ret: Some(I32),
};

/// Parse native process argv from a checked descriptor (bytes, length) -> argument record.
pub const CLI_ENTRY_RECORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_cli_entry_record",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};

/// Parse a selected subcommand's process arguments into its record.
pub const CLI_SUBCOMMAND_RECORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_cli_subcommand_record",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};

/// Select a native subcommand from a checked route descriptor (bytes, length) -> command index.
pub const CLI_DISPATCH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_cli_dispatch",
    params: &[Ptr, I64],
    ret: Some(I64),
};

/// Parse a text as an integer in a radix from 2 through 36 and range-check it against
/// `[low, high]`: (text, radix, low, high) -> value. The outcome is read
/// from [`PARSE_STATUS`] (0 ok, 1 malformed, 2 out of range); failure returns a zero placeholder.
/// The caller must read that status before another status-setting conversion overwrites it.
pub const PARSE_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_parse_int",
    params: &[Ptr, I32, I64, I64],
    ret: Some(I64),
};
/// Parse an unsigned 64-bit integer over its full range: (text, radix) -> raw 64-bit pattern.
pub const PARSE_U64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_parse_u64",
    params: &[Ptr, I32],
    ret: Some(I64),
};
/// Parse a text as a float: (text) -> value, with [`PARSE_STATUS`] 0 on success or 3 if malformed.
/// A malformed input returns `0.0` as a placeholder; inspect status to distinguish a real zero.
pub const PARSE_F64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_parse_f64",
    params: &[Ptr],
    ret: Some(F64),
};
/// Construct `complex<T>`: (re, im, packed_fmt) -> complex handle.
pub const COMPLEX_NEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_new",
    params: &[F64, F64, I32],
    ret: Some(Ptr),
};
/// Read real part `.re`: (complex) -> f64.
pub const COMPLEX_RE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_re",
    params: &[Ptr],
    ret: Some(F64),
};
/// Read imaginary part `.im`: (complex) -> f64.
pub const COMPLEX_IM: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_im",
    params: &[Ptr],
    ret: Some(F64),
};
/// Complex modulus `.abs()`: (complex, packed_fmt) -> f64.
pub const COMPLEX_ABS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_abs",
    params: &[Ptr, I32],
    ret: Some(F64),
};
/// Complex unary/math op (`0=neg..6=cos`): (op, complex, packed_fmt) -> complex handle.
pub const COMPLEX_UNARY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_unary",
    params: &[I32, Ptr, I32],
    ret: Some(Ptr),
};
/// Complex binary op (`0=add..3=div`): (op, lhs, rhs, packed_fmt) -> complex handle.
pub const COMPLEX_BINARY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_binary",
    params: &[I32, Ptr, Ptr, I32],
    ret: Some(Ptr),
};
/// Complex comparison (`0=eq, 1=ne, 2=approx_eq, 3=approx_ne`): (op, lhs, rhs) -> bool.
pub const COMPLEX_CMP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_cmp",
    params: &[I32, Ptr, Ptr],
    ret: Some(I8),
};
/// Render `complex<T>` as text: (complex) -> text handle.
pub const COMPLEX_TO_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_to_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Decode `list<b8>` into `complex<T>`: (list, packed_fmt, big_endian) -> complex handle (or null).
pub const COMPLEX_FROM_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_from_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Encode `complex<T>` into `list<b8>`: (complex, packed_fmt, big_endian) -> list handle.
pub const COMPLEX_TO_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_to_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Decode `list<b8>` into `list<complex<T>>`: (list, packed_fmt, big_endian) -> list handle (or null).
pub const COMPLEX_LIST_FROM_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_list_from_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Encode `list<complex<T>>` into `list<b8>`: (list, packed_fmt, big_endian) -> list handle.
pub const COMPLEX_LIST_TO_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_list_to_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Reattach the declared component format to a list of complex cells.
pub const COMPLEX_LIST_REFORMAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_complex_list_reformat",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Word-lane index on wide `bits[32 * N]` (`N >= 3`, traps on OOB): (ptr, index) -> zero-extended b32.
pub const WIDE_BITS_GET_WORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_bits_get_word",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Convert small `bits[32]`/`bits[64]` to `list<b32>`: (value, word_count) -> list handle.
pub const BITS_SMALL_TO_B32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_to_b32_list",
    params: &[I64, I64],
    ret: Some(Ptr),
};
/// Convert wide `bits[32 * N]` to `list<b32>`: (ptr, word_count) -> list handle.
pub const BITS_WIDE_TO_B32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_to_b32_list",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Convert `list<b32>` to small `bits[32]`/`bits[64]` (sets [`PARSE_STATUS`]): (list, word_count) -> i64.
pub const BITS_SMALL_FROM_B32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_from_b32_list",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Convert `list<b32>` to wide `bits[32 * N]` into `out` (sets [`PARSE_STATUS`]): (list, word_count, out) -> ptr.
pub const BITS_WIDE_FROM_B32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_from_b32_list",
    params: &[Ptr, I64, Ptr],
    ret: Some(Ptr),
};
/// Convert small `bits[W]` to `list<b8>`: (value, byte_count, big_endian) -> list handle.
pub const BITS_SMALL_TO_B8_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_to_b8_list",
    params: &[I64, I64, I8],
    ret: Some(Ptr),
};
/// Convert wide `bits[W]` to `list<b8>`: (ptr, byte_count, big_endian) -> list handle.
pub const BITS_WIDE_TO_B8_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_to_b8_list",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Convert `list<b8>` to small `bits[W]` (sets [`PARSE_STATUS`]): (list, byte_count, big_endian) -> i64.
pub const BITS_SMALL_FROM_B8_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_from_b8_list",
    params: &[Ptr, I64, I8],
    ret: Some(I64),
};
/// Convert `list<b8>` to wide `bits[W]` into `out` (sets [`PARSE_STATUS`]): (list, byte_count, big_endian, out) -> ptr.
pub const BITS_WIDE_FROM_B8_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_from_b8_list",
    params: &[Ptr, I64, I8, Ptr],
    ret: Some(Ptr),
};
/// Flatten `list<bits[32 * N]>` to `list<b32>`: (list, word_count) -> list handle.
pub const LIST_BITS_TO_B32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_bits_to_b32_list",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Group `list<b32>` to `list<bits[32 * N]>` (sets [`PARSE_STATUS`]): (list, word_count) -> list handle.
pub const B32_LIST_TO_LIST_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_b32_list_to_list_bits",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Flatten `list<bits[W]>` to `list<b8>`: (list, byte_count, big_endian) -> list handle.
pub const LIST_BITS_TO_B8_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_bits_to_b8_list",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Group `list<b8>` to `list<bits[W]>` (sets [`PARSE_STATUS`]): (list, byte_count, big_endian) -> list handle.
pub const B8_LIST_TO_LIST_BITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_b8_list_to_list_bits",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Parse exact-width hex into small `bits[W]` (sets [`PARSE_STATUS`]): (text, bit_width) -> i64.
pub const BITS_SMALL_FROM_HEX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_from_hex",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Parse exact-width hex into wide `bits[W]` slot `out` (sets [`PARSE_STATUS`]): (text, bit_width, out) -> ptr.
pub const BITS_WIDE_FROM_HEX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_from_hex",
    params: &[Ptr, I64, Ptr],
    ret: Some(Ptr),
};
/// Format small `bits[W]` as exact-width lowercase hex (no `0x`): (value, bit_width) -> text handle.
pub const BITS_SMALL_TO_HEX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_small_to_hex",
    params: &[I64, I64],
    ret: Some(Ptr),
};
/// Format wide `bits[W]` as exact-width lowercase hex (no `0x`): (ptr, bit_width) -> text handle.
pub const BITS_WIDE_TO_HEX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_bits_wide_to_hex",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Zero-initialized `pN` buffer (4096-byte aligned): (count) -> pages handle.
pub const PAGES_ZERO: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_zero",
    params: &[I64],
    ret: Some(Ptr),
};
/// Clone `pN` into a fresh 4096-byte aligned buffer: (pages) -> pages handle.
pub const PAGES_CLONE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_clone",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Whole-buffer equality for `pN`: (left, right) -> i8.
pub const PAGES_EQ: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_eq",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};
/// Word-wise bitwise op for `pN` (0=and, 1=or, 2=xor, 3=not): (op, left, right) -> pages handle.
pub const PAGES_BITOP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_bitop",
    params: &[I32, Ptr, Ptr],
    ret: Some(Ptr),
};
/// Read `w32` (`bits[1024]`) block `index` from `pages[N]` into `out`, trapping if out of bounds: (pages, index, out) -> out.
pub const PAGES_GET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_get",
    params: &[Ptr, I64, Ptr],
    ret: Some(Ptr),
};
/// Convert `pN` to `list<w32>`: (pages) -> list handle.
pub const PAGES_TO_W32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_to_w32_list",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Convert `list<w32>` to `pN` (sets [`PARSE_STATUS`] on length mismatch): (list, count) -> pages handle.
pub const PAGES_FROM_W32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_from_w32_list",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Convert `pN` to `list<b32>`: (pages) -> list handle.
pub const PAGES_TO_B32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_to_b32_list",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Convert `list<b32>` to `pN` (sets [`PARSE_STATUS`] on length mismatch): (list, count) -> pages handle.
pub const PAGES_FROM_B32_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_from_b32_list",
    params: &[Ptr, I64],
    ret: Some(Ptr),
};
/// Convert `pN` to `list<b8>`: (pages, big_endian) -> list handle.
pub const PAGES_TO_B8_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_to_b8_list",
    params: &[Ptr, I8],
    ret: Some(Ptr),
};
/// Convert `list<b8>` to `pN` (sets [`PARSE_STATUS`] on length mismatch): (list, count, big_endian) -> pages handle.
pub const PAGES_FROM_B8_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_pages_from_b8_list",
    params: &[Ptr, I64, I8],
    ret: Some(Ptr),
};
/// Status of the latest status-setting parse or numeric conversion; zero means success.
/// Besides [`PARSE_INT`] and [`PARSE_F64`], decimal and unbounded-integer conversions use this
/// process-global slot. Codes are 1 malformed integer/decimal, 2 parse/decimal range failure,
/// 3 malformed float, 4 decimal-to-integer range failure, 5 decimal-to-integer computation
/// failure, and 6 unbounded-to-integer range failure. Read immediately after the operation:
/// the slot is not per arena, per call or thread-local, and reading it does not clear it.
/// Nonzero codes select [`CONVERT_MESSAGE`]; they are not an ABI exception or trap.
pub const PARSE_STATUS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_parse_status",
    params: &[],
    ret: Some(I32),
};
/// Allocate failure text for a nonzero parse/conversion status.
/// Codes 2 through 6 have dedicated messages; every other code uses the generic
/// text-to-integer failure message. This does not inspect or clear [`PARSE_STATUS`].
pub const CONVERT_MESSAGE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_convert_message",
    params: &[I32],
    ret: Some(Ptr),
};

/// Three-way compare of two tuples or lists: -1, 0 or 1.
pub const LIST_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_compare",
    params: &[Ptr, Ptr],
    ret: Some(I64),
};
/// Set algebra into a new set: 0 union, 1 intersection, 2 difference,
/// 3 symmetric difference.
pub const SET_ALGEBRA: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_set_algebra",
    params: &[Ptr, Ptr, I32],
    ret: Some(Ptr),
};
/// Subset (mode 0) or superset (mode 1) test.
pub const SET_SUBSET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_set_subset",
    params: &[Ptr, Ptr, I32],
    ret: Some(I8),
};
/// Scalar math: 0 exp, 1 ln, 2 log10, 3 sin, 4 cos, 5 tan, 6 cbrt, 7 asin,
/// 8 acos, 9 atan, 10 sinh, 11 cosh, 12 tanh, 13 asinh, 14 acosh, 15 atanh.
pub const MATH_F64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_math_f64",
    params: &[I32, F64],
    ret: Some(F64),
};
/// Quadrant-aware arctangent `atan2(y, x)` (libm).
pub const FLOAT_ATAN2: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_float_atan2",
    params: &[F64, F64],
    ret: Some(F64),
};
/// Two-operand hypotenuse `hypot(y, x)` (libm).
pub const FLOAT_HYPOT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_float_hypot",
    params: &[F64, F64],
    ret: Some(F64),
};
/// Float remainder with the sign of the dividend (`fmod`).
pub const FLOAT_REM: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_float_rem",
    params: &[F64, F64],
    ret: Some(F64),
};
/// Index of the largest (flag 1) or smallest (flag 0) list element, as a boxed integer.
/// Empty lists return null. Inputs must be integer or float payloads; incompatible pairs
/// trap. Ties keep the first index, and non-NaN floats are preferred to NaNs.
pub const LIST_ARG_EXTREMUM: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_arg_extremum",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Exact integer approximate-equality test: (left, right) -> 0/1.
/// Computes `10^9 * |left - right| <= max(|left|, |right|)` using `i128` intermediates.
pub const APPROX_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_approx_int",
    params: &[I64, I64],
    ret: Some(I8),
};
/// Exact unbounded-integer approximate-equality test: (left, right) -> 0/1.
/// Computes `10^9 * |left - right| <= max(|left|, |right|)` over `inf` handles, like
/// [`APPROX_INT`] but without the 64-bit carrier limit.
pub const APPROX_INF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_approx_inf",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};

/// A list into a new set; equal elements collapse to the first occurrence.
pub const LIST_TO_SET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_to_set",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// A list of integer or raw-bits elements regrouped at another width through
/// the byte string they spell: (list, from bits, to bits, flags) -> list, or
/// null when the bytes do not divide into whole target elements. Flag 1 is
/// big-endian; bits 1 and 2 give the target kind (0 raw bits, 1 unsigned, 2
/// signed, 3 IEEE float at 32 or 64 bits). Both widths must be one of 8, 16, 32 or 64; invalid widths can panic
/// inside the runtime rather than produce a conversion refusal.
pub const LIST_REWIDTH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_rewidth",
    params: &[Ptr, I32, I32, I32],
    ret: Some(Ptr),
};
/// Checked per-element numeric list conversions; null indicates a failed conversion.
pub const LIST_CONVERT_INTEGER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_convert_integer",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Convert numeric list elements to unbounded integers.
pub const LIST_CONVERT_INF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_convert_inf",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Convert numeric list elements to floating-point carriers.
pub const LIST_CONVERT_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_convert_float",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// A scalar read from a list of bytes in the byte order of a flag: (list,
/// byte count, flags) -> 64 bits. Flag 1 is big-endian, 2 sign-extends, 4
/// reads an IEEE float and returns it widened to f64 bits. Use byte counts 1,
/// 2, 4 or 8 for integer reads and 4 or 8 for floats. Missing bytes read as
/// zero; bytes beyond the requested count are ignored, and element tags are not checked.
pub const LIST_READ_SCALAR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_read_scalar",
    params: &[Ptr, I32, I32],
    ret: Some(I64),
};
/// A scalar written as bytes: (bits, byte count, flags) -> list of raw
/// bytes. Flag 1 is big-endian; flag 4 takes the bits as an f64 and writes an
/// IEEE float. Use byte counts 1, 2, 4 or 8 for integers and 4 or 8 for floats;
/// a four-byte float write narrows through binary32 before extracting its bytes.
pub const SCALAR_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_scalar_bytes",
    params: &[I64, I32, I32],
    ret: Some(Ptr),
};
/// The ruled direct encode onto a dynamic byte list: (list, bits, byte count,
/// flags) pushes the scalar's encoded bytes onto the list's grow end in place and
/// returns the same list. The operands follow [`SCALAR_BYTES`] exactly (flag 1
/// big-endian, flag 4 float); no encoded list is allocated.
pub const LIST_APPEND_ENCODED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_append_encoded_bytes",
    params: &[Ptr, I64, I32, I32],
    ret: Some(Ptr),
};
/// Every element of a list written as its own bytes, bulk-encoding the list:
/// (list, byte count, flags) -> list of raw bytes, four times the elements for
/// `list<f32>`, eight for `list<f64>`, and so on. Flags follow
/// [`SCALAR_BYTES`] exactly (1 big-endian, 4 float); element tags are not checked.
pub const LIST_ENCODE_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_encode_bytes",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Intersection (mode 0) or union (mode 1) of two integer intervals:
/// (mode, left, right) -> a boxed optional interval, null when the result is
/// empty (intersection) or the parts are disjoint (union).
///
/// An unboxed integer interval handle used by `INTERVAL_*` imports is a runtime list
/// with exactly three tagged cells: integer start, integer end, and boolean end-inclusive
/// flag. The runtime indexes those cells directly; an ordinary list is not a substitute.
pub const INTERVAL_COMBINE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_interval_combine",
    params: &[I32, Ptr, Ptr],
    ret: Some(Ptr),
};
/// Query an integer interval: (mode, interval, value) -> integer.
/// Mode 0 returns length (ignoring value), 1 returns membership as 0/1, and 2 clamps
/// value into the interval. Length saturates at `i64::MAX`. For an exclusive end, the
/// upper clamp bound is `end.saturating_sub(1)`; if that bound precedes start, value is
/// returned unchanged. The handle layout is defined by [`INTERVAL_COMBINE`].
pub const INTERVAL_QUERY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_interval_query",
    params: &[I32, Ptr, I64],
    ret: Some(I64),
};
/// Point-set inclusion of two unit-step integer intervals:
/// (mode, left, right) -> 0/1 boolean. Modes 0..=3 are signed (`⊆`, `⊇`, `⊂`, `⊃`);
/// modes 4..=7 are unsigned 64-bit (`⊆`, `⊇`, `⊂`, `⊃`).
pub const INTERVAL_RELATION: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_interval_relation",
    params: &[I32, Ptr, Ptr],
    ret: Some(I8),
};
/// The integers of an interval, in ascending order: interval -> new list.
/// Empty intervals produce an empty list; no maximum materialized length is enforced here.
pub const INTERVAL_MATERIALIZE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_interval_materialize",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Copy the Unicode-scalar range named by an interval: (text, interval) -> text.
/// Negative bounds or a range not fully inside the text trap; this does not return null
/// on a range failure. Unlike [`TEXT_SLICE`], bounds are not clamped.
pub const TEXT_RANGE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_range",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Copy the element range named by an interval: (list, interval) -> new list.
/// Negative bounds or a range not fully inside the list trap; this does not return null
/// on a range failure. Unlike [`LIST_SLICE`], bounds are not clamped.
pub const LIST_RANGE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_range",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// A copy of a list with every element tag replaced: (list, new tag) -> list.
/// Payload bits are unchanged, so callers must establish that each payload is valid
/// under the new tag; this is not a numeric or pointer conversion.
pub const LIST_RETAG: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_retag",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// Text to a list of UTF-8 (8), UTF-16 (16) or UTF-32 (32) units, tagged as
/// raw bits of that width: (text, width) -> list.
pub const TEXT_ENCODE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_encode",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// A non-negative integer as fixed-width zero-padded digits in radix 2, 8 or
/// 16 (lowercase): (value, digit count, radix) -> text. Null when the value is
/// negative, does not fit the digit count, or the radix is unsupported.
pub const TEXT_PACK: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_text_pack",
    params: &[I64, I64, I32],
    ret: Some(Ptr),
};
/// A list of unit patterns to text: mode 8, 16 or 32 decodes UTF-8, UTF-16 or
/// UTF-32, mode 1 narrows bytes to ascii. Null when the list is malformed.
pub const LIST_DECODE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_decode",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// Whether a boxed union (or optional) payload carries a tag; null never does.
pub const UNION_HAS_TAG: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_union_has_tag",
    params: &[Ptr, I32],
    ret: Some(I8),
};
/// Whether a record is a `genus` instance (variant flag 0) or a `discretio`
/// variant (variant flag 1) of the named type.
pub const RECORD_IS_NAMED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_record_is_named",
    params: &[Ptr, Ptr, I32],
    ret: Some(I8),
};
/// Whether a boxed payload is a `genus` instance of the named type.
pub const UNION_IS_STRUCT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_union_is_struct",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};

/// Whether a boxed payload is a variant of the named type.
pub const UNION_IS_VARIANT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_union_is_variant",
    params: &[Ptr, Ptr],
    ret: Some(I8),
};

/// Runtime entry called by the emitted C `main`: (argc, argv, incipit) -> process status.
///
/// Unlike the other descriptors, this has no hidden arena argument: the runtime owns root
/// arena setup and release. `argv` addresses the C argument strings, and `incipit` must be
/// the generated `(arena pointer) -> i32` function, callable for the duration of the run.
/// Runtime traps and uncaught failures may exit the process rather than return a status.
pub const MAIN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_main",
    params: &[I32, Ptr, Ptr],
    ret: Some(I32),
};

/// A stored `d64` carrier (scale 8) -> decimal handle.
pub const DEC_STORED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_stored",
    params: &[I64],
    ret: Some(Ptr),
};
/// A stored parameterized `decimal[W, S]` carrier -> decimal handle.
pub const DEC_STORED_SCALED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_stored_scaled",
    params: &[I64, I32],
    ret: Some(Ptr),
};
/// An integer value as a decimal handle; no scale-8 range check is performed.
/// The runtime may canonicalize an exactly representable value to its stored representation.
pub const DEC_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_int",
    params: &[I64],
    ret: Some(Ptr),
};
/// `left op right` over decimals, op 0 `+`, 1 `-`, 2 `*`, 3 `/`, 4 `%`.
/// Allocates a decimal result. The result is exact whatever its width: only division by zero
/// and a scale beyond `u32` trap. Division rounds half-even at the larger operand scale, and
/// remainder uses floor division.
pub const DEC_BINARY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_binary",
    params: &[Ptr, Ptr, I32],
    ret: Some(Ptr),
};
/// Exact sum of a list of decimal-handle payloads, as a new decimal handle.
/// Empty returns decimal zero. The total is exact; exceeding the narrower stored `d64` range
/// does not fail until a later store.
pub const LIST_SUM_DEC: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sum_dec",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Exact unbounded-integer sum of a list of inf handles; empty input yields inf zero.
pub const LIST_SUM_INF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_sum_inf",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// `-value` over a decimal.
pub const DEC_NEG: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_neg",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Half-even square root of a nonnegative decimal at the operand's own scale; traps on negative.
pub const DEC_SQRT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_sqrt",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Three-way decimal comparison: -1, 0, 1.
pub const DEC_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_compare",
    params: &[Ptr, Ptr],
    ret: Some(I32),
};
/// Exact decimal/binary64 order: -1, 0, 1, or 2 for unordered NaN.
pub const DEC_FLOAT_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_float_compare",
    params: &[Ptr, F64],
    ret: Some(I32),
};
/// A decimal rounded half-even to a scale-8 `d64` slot, or null if its scaled
/// carrier does not fit `i64`. Does not set [`PARSE_STATUS`]; a failed implicit
/// store is reported separately through [`DEC_TRAP_STORE`].
pub const DEC_STORE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_store",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// A decimal rounded half-even to `decimal[W, S]`, or null if outside its `W`-bit carrier.
pub const DEC_STORE_WS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_store_ws",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// A decimal as its shortest text.
pub const DEC_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// End the run: a decimal does not fit its slot (value, suffix pointer, suffix length).
pub const DEC_TRAP_STORE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_trap_store",
    params: &[Ptr, Ptr, I64],
    ret: None,
};
/// The raw cell carrier of a decimal tensor cell: the `d64` store policy
/// (half-even at scale 8, trapped outside the `i64` carrier) applied once
/// before the bits cross to the device bridge, whose decimal cells are raw
/// [`TAG_INT`] carriers (value, suffix pointer, suffix length).
pub const DEC_CELL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_cell",
    params: &[Ptr, Ptr, I64],
    ret: Some(I64),
};
/// The raw cell carrier of a parameterized `decimal[W, S]` tensor cell.
pub const DEC_CELL_WS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_cell_ws",
    params: &[Ptr, I32, I32, Ptr, I64],
    ret: Some(I64),
};
/// Exact order of an integer and a float: -1, 0, 1, or 2 when unordered.
pub const INT_FLOAT_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_int_float_compare",
    params: &[I64, F64],
    ret: Some(I32),
};

/// An integer converted to a scale-8 stored decimal. Sets [`PARSE_STATUS`] to 0
/// on success or 2 and returns null when the scaled value does not fit `i64`.
pub const DEC_FROM_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_from_int",
    params: &[I64],
    ret: Some(Ptr),
};
/// An integer converted to a stored `decimal[W, S]`.
pub const DEC_FROM_INT_WS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_from_int_ws",
    params: &[I64, I32, I32],
    ret: Some(Ptr),
};
/// A float converted through its shortest decimal text to a scale-8 stored decimal.
/// Returns null with [`PARSE_STATUS`] 1 for malformed/non-decimal text or 2 for a range
/// failure; success sets status 0. This is not an exact binary-float-to-decimal expansion.
pub const DEC_FROM_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_from_float",
    params: &[F64],
    ret: Some(Ptr),
};
/// A float converted through its shortest decimal text to a stored `decimal[W, S]`.
pub const DEC_FROM_FLOAT_WS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_from_float_ws",
    params: &[F64, I32, I32],
    ret: Some(Ptr),
};
/// A text converted to a scale-8 stored decimal, with half-even rounding.
/// Returns null with [`PARSE_STATUS`] 1 for malformed text or 2 for a range failure;
/// success sets status 0. Failure does not itself trap.
pub const DEC_FROM_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_from_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// A text converted to a stored `decimal[W, S]`, with half-even rounding.
pub const DEC_FROM_TEXT_WS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_from_text_ws",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Reinterpret a `decimal[W, S]` carrier as its low `W`-bit unsigned pattern.
pub const DEC_TO_BITS_WS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_to_bits_ws",
    params: &[Ptr, I32, I32],
    ret: Some(I64),
};
/// Reinterpret a raw `W`-bit pattern as a signed `decimal[W, S]` carrier.
pub const DEC_FROM_BITS_WS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_from_bits_ws",
    params: &[I64, I32, I32],
    ret: Some(Ptr),
};
/// A decimal as a float (the flag rounds it through `f32`).
pub const DEC_TO_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_to_float",
    params: &[Ptr, I32],
    ret: Some(F64),
};
/// A decimal rounded to an integer: (decimal, mode, low, high) -> value.
/// Modes are 0 floor, 1 ceil, 2 half-even, 3 truncation. Sets [`PARSE_STATUS`] to
/// 0 on success, 4 outside the inclusive bounds, or 5 on computation failure;
/// failures return a zero placeholder. Read status even when the result is zero.
pub const DEC_TO_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dec_to_int",
    params: &[Ptr, I32, I64, I64],
    ret: Some(I64),
};

/// Box a tagged list or map as open data: (tag, handle bits) -> boxed payload.
/// Lists recursively box their elements, converting byte-list elements to numeric tags;
/// maps retain raw value tags while recursively snapshotting nested lists and maps.
/// Unsupported nested payload kinds trap.
pub const DYN_BOX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_box",
    params: &[I32, I64],
    ret: Some(Ptr),
};

/// An open-data list as a fresh list sharing its element cells: (box) -> list handle, or null
/// when the box is absent or holds another payload kind.
pub const DYN_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_list",
    params: &[Ptr],
    ret: Some(Ptr),
};

/// Convert a raw map's key/value cells to requested scalar tags: (map, key tag, value tag) ->
/// fresh map or null when the root or any entry has another kind.
pub const DYN_MAP_CONVERT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_map_convert",
    params: &[Ptr, I32, I32],
    ret: Some(Ptr),
};

/// Convert every value in an open-data list to one requested element kind: (box, tag, name) ->
/// a fresh typed list, or null if the payload/any element does not match. `name` is used only for
/// `TAG_STRUCT`; a null name selects scalar conversion.
pub const DYN_LIST_CONVERT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_list_convert",
    params: &[Ptr, I32, Ptr],
    ret: Some(Ptr),
};

/// Unwrap the values of a raw map carrier into a fresh typed-map payload; kind 1 widens integer
/// values to floats. Returns null when a requested scalar widening finds an incompatible value.
pub const DYN_MAP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_map",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// Whether an open-data box is a json document: (box) -> 1 for any root (an absent box is the
/// `null` document) whose numbers are all finite, 0 for a non-finite number.
pub const DYN_JSON: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_json",
    params: &[Ptr],
    ret: Some(I32),
};

/// An open-data list of byte values as a fresh `b8` list, or null: (box) -> list. Null covers an
/// absent box, a payload that is not a list, and an element that is not an integer or bit pattern
/// in `0..=255`. This is the `value ↦ list<b8>` extraction.
pub const DYN_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_bytes",
    params: &[Ptr],
    ret: Some(Ptr),
};

/// An open-data list of scalars as a fresh list of one element kind, or null: (box, kind) -> list.
/// `kind` is 0 integer, 1 float (integers widen), 2 boolean, 3 text, 4 nested list or genus record.
/// Null covers an absent box, a payload that is not a list, or an element of another kind.
pub const DYN_SCALAR_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_scalar_list",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// An open-data map of scalar values as a fresh typed map, or null: (box, kind) -> map.
pub const DYN_SCALAR_MAP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_scalar_map",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Convert the dynamically boxed cells of a typed list into a fresh typed list, or null.
pub const LIST_SCALAR_CONVERT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_scalar_convert",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Convert the dynamically boxed values of a typed map into a fresh typed map, or null.
pub const MAP_SCALAR_CONVERT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_scalar_convert",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// An open-data list of records with one nominal name: (box, name) -> list handle, or null.
pub const DYN_RECORD_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_record_list",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};

/// JSON object maps in an open-data list decoded as records using a static field schema.
pub const DYN_JSON_RECORD_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_json_record_list",
    params: &[Ptr, Ptr, Ptr],
    ret: Some(Ptr),
};

/// A JSON object map decoded as a typed map of records using a static field schema.
pub const DYN_JSON_RECORD_MAP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_json_record_map",
    params: &[Ptr, Ptr, Ptr],
    ret: Some(Ptr),
};

/// An open-data list of scalar lists: (box, element kind) -> nested list handle, or null.
pub const DYN_NESTED_SCALAR_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_nested_scalar_list",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Convert `list<valor>` to `list<numerus>`, selecting the whole fallback on any item mismatch.
pub const DYN_LIST_INT_DEFAULT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_list_int_default",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Convert `map<K, valor>` to `map<K, numerus>`, selecting the whole fallback on any value mismatch.
pub const DYN_MAP_INT_DEFAULT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_dyn_map_int_default",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};

/// Rational new runtime operation.
pub const RATIONAL_NEW: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_rational_new",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Rational retain runtime operation.
pub const RATIONAL_RETAIN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_rational_retain",
    params: &[Ptr],
    ret: None,
};
/// Rational release runtime operation.
pub const RATIONAL_RELEASE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_rational_release",
    params: &[Ptr],
    ret: None,
};
/// Rational numerator runtime operation.
pub const RATIONAL_NUMERATOR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_rational_numerator",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Rational denominator runtime operation.
pub const RATIONAL_DENOMINATOR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_rational_denominator",
    params: &[Ptr],
    ret: Some(Ptr),
};

/// Element tag of an `inf` handle.
pub const TAG_INF: i64 = 16;
/// An integer as an `inf` handle.
pub const INF_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_int",
    params: &[I64],
    ret: Some(Ptr),
};
/// Releases a pooled inf handle (`inf_int`, `inf_wide`, `wide_limbs_to_inf`) whose only
/// use, as an operand the lowering materialized it for, has read it.
pub const INF_RELEASE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_release",
    params: &[Ptr],
    ret: None,
};
/// Adds one reference to a pooled inf handle copied into a tracked local; a root handle keeps no count.
pub const INF_RETAIN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_retain",
    params: &[Ptr],
    ret: None,
};
/// An inf from a finite binary float after a rounding mode (0 floor, 1 ceil, 2 half-even, 3 trunc).
/// A non-finite source returns null and sets [`PARSE_STATUS`] to a nonzero status.
pub const INF_FROM_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_from_float",
    params: &[F64, I32],
    ret: Some(Ptr),
};
/// Exact conversion of a decimal by rounding mode 0 floor, 1 ceil, 2 half-even or 3 trunc.
/// The host runtime never fails here (the integer is unbounded); a null return with
/// [`PARSE_STATUS`] 5 is the failure shape other runtimes may use.
pub const INF_FROM_DEC: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_from_dec",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// An exact 128-bit intermediate (low, high) as an `inf` handle.
pub const INF_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_wide",
    params: &[I64, I64],
    ret: Some(Ptr),
};
/// A constant's signed decimal digit text as an `inf` handle; malformed digits trap.
pub const INF_DIGITS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_digits",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// `left op right` over infs, op 0 `+`, 1 `-`, 2 `*`, 3 `/` (floor), 4 `%` (floor),
/// 5 `&`, 6 `|`, or 7 `^`.
/// Allocates an exact unbounded result; a zero divisor traps.
pub const INF_BINARY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_binary",
    params: &[Ptr, Ptr, I32],
    ret: Some(Ptr),
};
/// Exact arithmetic shifts: (inf value, inf count, direction) -> inf; direction 0 is left, 1 right.
/// Negative counts trap, and left-shift resource exhaustion matches the runner.
pub const INF_SHIFT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_shift",
    params: &[Ptr, Ptr, I32],
    ret: Some(Ptr),
};
/// An inf converted to the float width code (0 `f64`, 1 `f32`, 2 `f16`, 3 `bf16`).
pub const INF_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_float",
    params: &[Ptr, I32],
    ret: Some(F64),
};
/// Exact three-way comparison between an inf and a decimal handle.
pub const INF_DEC_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_dec_compare",
    params: &[Ptr, Ptr],
    ret: Some(I32),
};
/// Exact comparison between an inf and an f64; result 2 means unordered (NaN).
pub const INF_FLOAT_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_float_compare",
    params: &[Ptr, F64],
    ret: Some(I32),
};
/// Whether an inf holds a negative value: (value) -> 1 when negative, else 0.
/// The ascii pack route keeps its negative-source failure identity apart from a
/// width overflow with this predicate.
pub const INF_NEGATIVE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_negative",
    params: &[Ptr],
    ret: Some(I8),
};
/// Nonnegative inf to fixed-width radix text: (inf, digits, radix) -> text or null.
pub const INF_PACK: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_pack",
    params: &[Ptr, I64, I32],
    ret: Some(Ptr),
};
/// Trap an unbounded integer store using its exact decimal spelling and contextual suffix.
pub const TRAP_STORE_INF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_trap_store_inf",
    params: &[Ptr, Ptr, I64, I8],
    ret: None,
};
/// Exact text parse into an inf: (text, radix) -> handle, radix 2, 8, 10 or 16. Malformed
/// text sets [`PARSE_STATUS`] to 1 and returns null; success sets 0. A token longer than the
/// runner's digit ceiling traps.
pub const INF_PARSE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_parse",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// `-value` over an inf.
pub const INF_NEG: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_neg",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Three-way inf comparison: -1, 0, 1.
pub const INF_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_compare",
    params: &[Ptr, Ptr],
    ret: Some(I32),
};
/// An inf as decimal text.
pub const INF_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Minimal two's-complement bytes from an `inf`: (value, big-endian flag) -> byte list.
pub const INF_TO_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_to_bytes",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// Decode a byte list as two's-complement `inf`: (list, big-endian flag) -> integer handle.
pub const INF_FROM_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_from_bytes",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// An `inf` as an IEEE binary64 value, rounded by the bignum implementation.
pub const INF_TO_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_to_float",
    params: &[Ptr],
    ret: Some(F64),
};
/// An inf as an integer in inclusive [low, high]. Sets [`PARSE_STATUS`] to 0 on
/// success or 6 on range failure; failure returns zero, not a usable narrowed value.
pub const INF_TO_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_to_int",
    params: &[Ptr, I64, I64],
    ret: Some(I64),
};
/// An inf as an unsigned 64-bit value, returned as its raw i64 bits. Sets
/// [`PARSE_STATUS`] to 0 on success or 6 when negative or above `u64::MAX`.
pub const INF_TO_U64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_to_u64",
    params: &[Ptr],
    ret: Some(I64),
};
/// An inf as open data (a plain integer payload when it fits `i64`).
pub const INF_BOX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_box",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// The inf an open-data box holds, or null for none or an incompatible tag.
/// A plain integer payload allocates a new inf; an inf payload returns the existing handle.
pub const INF_UNBOX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_inf_unbox",
    params: &[Ptr],
    ret: Some(Ptr),
};

/// Element tag of an `instans` handle.
pub const TAG_INS: i64 = 17;
/// An instant from RFC 3339 text at a precision code (0 s, 1 ms, 2 us, 3 ns).
/// Returns null when malformed; no parse-status slot is updated. Other precision codes
/// currently select nanoseconds, but generated callers use the four documented codes.
pub const INS_PARSE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_parse",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// An instant from (epoch integer, precision code), in that precision's native units.
/// Precision codes match [`INS_PARSE`]; this conversion allocates a new instant handle.
pub const INS_FROM_EPOCH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_from_epoch",
    params: &[I64, I32],
    ret: Some(Ptr),
};
/// A new instant at another precision: (instant, precision code) -> instant handle.
/// Precision codes match [`INS_PARSE`]; the source handle is not modified.
pub const INS_RETAG: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_retag",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};
/// An instant as RFC 3339 text at its precision.
pub const INS_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_text",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Three-way instant comparison at the coarser precision: -1, 0, 1.
pub const INS_COMPARE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_compare",
    params: &[Ptr, Ptr],
    ret: Some(I32),
};
/// The epoch count of an instant in its declared precision's native units —
/// the exact inverse of [`INS_FROM_EPOCH`]'s unit rule.
pub const INS_EPOCH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_epoch",
    params: &[Ptr],
    ret: Some(I64),
};
/// An instant as open data.
pub const INS_BOX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_box",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// The instant an open-data box holds at a precision, or null for none, an incompatible
/// tag or malformed text. Accepts instant, RFC 3339 text and epoch-integer payloads;
/// precision codes are the same as [`INS_PARSE`].
pub const INS_UNBOX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_ins_unbox",
    params: &[Ptr, I32],
    ret: Some(Ptr),
};

/// Byte size of a text handle's native-endian `i64` byte-length header.
///
/// UTF-8 bytes immediately follow, without a required trailing NUL. Literals use static
/// module data in this layout; runtime-built texts use arena storage valid for the run.
pub const TEXT_HEADER: usize = 8;

/// Exported full-program entry name shared by object emission and the JIT.
///
/// Its host C signature is `(arena pointer) -> i32`: it installs display tokens, invokes
/// the selected MIR entry if present, and returns process status. It is not a MIR function
/// name or the signature of the independent constant-object probe.
pub const PROGRAM_INCIPIT: &str = "faber_clif_incipit";

/// `value ¶ "spec"` over an integer: (low half, high half, spec text) -> text.
/// All `FORMAT_*` imports allocate result text and require a spec admitted for the
/// subject kind. Non-instant imports require layout specs; [`FORMAT_INS`] requires a
/// preset. The runtime traps if parsing finds the wrong spec family or malformed text.
pub const FORMAT_INT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_format_int",
    params: &[I64, I64, Ptr],
    ret: Some(Ptr),
};
/// `value ¶ "spec"` over a float: (value, f32 flag, spec text) -> text.
pub const FORMAT_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_format_float",
    params: &[F64, I32, Ptr],
    ret: Some(Ptr),
};
/// `value ¶ "spec"` over a text: (text, spec text) -> text.
pub const FORMAT_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_format_text",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// `value ¶ "spec"` over a decimal: (decimal, spec text) -> text.
pub const FORMAT_DEC: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_format_dec",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// `value ¶ "spec"` over an inf: (inf, spec text) -> text.
pub const FORMAT_INF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_format_inf",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// `value ¶ "spec"` over an instant preset: (instant, spec text) -> text.
pub const FORMAT_INS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_format_ins",
    params: &[Ptr, Ptr],
    ret: Some(Ptr),
};
/// Open a conversation on a route: (route bytes, route byte length) -> one-based
/// handle, or 0 for a null route pointer, negative length, invalid UTF-8 or an unowned route.
/// The route is copied and a slot allocated in the arena; opening does not yet serve
/// the leaf. All `SERMO_MATERIALIZE_*` calls serve or reuse the cached reply, record a
/// leaf/reply-shape fault on a known slot, and clear its fault on success. An unknown
/// handle returns the supplied fallback without recording a fault. Query [`SERMO_FAILED`]
/// before treating a failure placeholder as an ordinary result.
pub const SERMO_OPEN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_open",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Open a conversation for a statically registered Faber route. Unlike `SERMO_OPEN`, the
/// route need not belong to the shared host-leaf registry: the generated caller invokes its
/// registered handler and seeds the cached reply or error before materialization.
pub const SERMO_OPEN_HANDLER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_open_handler",
    params: &[Ptr, I64],
    ret: Some(I64),
};
/// Store a statically executed route handler reply: (handle, value tag, payload bits).
/// Supports any single-word CLIF value tag (scalars, unit, lists, records/classes, tuples,
/// maps, sets, optionals/unions, etc.); subsequent materialization and receive use the
/// cached reply directly.
pub const SERMO_SET_HANDLER_REPLY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_set_handler_reply",
    params: &[I64, I32, I64],
    ret: None,
};
/// Attach a lazy generator producer to a conversation, copying its environment into the arena:
/// (handle, body, env, size, error_offset, reply_tag) -> 1 on success, 0 on failure.
pub const SERMO_SET_HANDLER_PRODUCER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_conversation_set_handler_producer",
    params: &[I64, Ptr, Ptr, I64, I64, I32],
    ret: Some(I64),
};
/// Attach a stackless callback with an arena-owned copy of its frame. The arena and
/// handler remain on the installing thread. If error_offset is supplied, an error
/// payload must be a valid text handle or zero for an empty message.
pub const SERMO_SET_HANDLER_STACKLESS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_conversation_set_handler_stackless",
    params: &[I64, Ptr, Ptr, I64, I64, I32],
    ret: Some(I64),
};
/// Store a Faber handler's textual alternate exit as the conversation's failure message.
pub const SERMO_SET_HANDLER_ERROR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_set_handler_error",
    params: &[I64, Ptr],
    ret: None,
};
/// Reopen a conversation on `nihil` as its only opener value: (handle) -> unit.
/// Discards the cached reply and recorded fault. An unknown handle is a no-op.
pub const SERMO_SET_OPENER_NIL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_set_opener_nil",
    params: &[I64],
    ret: None,
};
/// Reopen a conversation on a `number` opener: (handle, value) -> unit.
/// Discards the cached reply and recorded fault. An unknown handle is a no-op.
pub const SERMO_SET_OPENER_I64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_set_opener_i64",
    params: &[I64, I64],
    ret: None,
};
/// Reopen a conversation on a `value` opener: (handle, boxed payload) -> unit.
/// Null supplies one `nihil` argument; unsupported scalar payloads supply no arguments.
/// Lists cross positionally, one argument per element. Unsupported positional elements are
/// dropped. Reopening discards the cached reply and fault; an unknown handle is a no-op.
pub const SERMO_SET_OPENER_VALOR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_set_opener_valor",
    params: &[I64, Ptr],
    ret: None,
};
/// Reopen a conversation on a `value` opener the lowering proved is a static byte list
/// (`lista<b8>`): (handle, boxed payload) -> unit. A nonempty whole byte payload supplies one
/// byte argument; a null, empty, or non-byte payload falls back to the positional crossing of
/// [`SERMO_SET_OPENER_VALOR`]. Reopening discards the cached reply and fault; an unknown handle
/// is a no-op.
pub const SERMO_SET_OPENER_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_set_opener_bytes",
    params: &[I64, Ptr],
    ret: None,
};
/// Render a conversation's route without materializing it.
pub const SERMO_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_text",
    params: &[I64],
    ret: Some(Ptr),
};
/// Materialize a conversation as a `number`: (handle, fallback) -> the leaf
/// value, or `fallback` when the leaf faults or the handle is unknown.
pub const SERMO_MATERIALIZE_I64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_i64",
    params: &[I64, I64],
    ret: Some(I64),
};
/// Materialize an integer reply with inclusive destination bounds.
pub const SERMO_MATERIALIZE_INTEGER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_integer",
    params: &[I64, I64, I64, I64],
    ret: Some(I64),
};
/// Retrieve the integer conversion status independently of the leaf fault.
pub const SERMO_INTEGER_STATUS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_integer_status",
    params: &[I64],
    ret: Some(I32),
};
/// Materialize a conversation as a `bivalens`: (handle, fallback) -> the leaf
/// value, or `fallback` when the leaf faults or the handle is unknown.
pub const SERMO_MATERIALIZE_I8: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_i8",
    params: &[I64, I8],
    ret: Some(I8),
};
/// Materialize a conversation as a `float`: (handle, fallback) -> the leaf
/// value, or `fallback` when the leaf faults or the handle is unknown.
pub const SERMO_MATERIALIZE_F64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_f64",
    params: &[I64, F64],
    ret: Some(F64),
};
/// Materialize a conversation as a `text`: (handle, fallback) -> a text
/// handle, or exactly `fallback` when the leaf faults or the handle is unknown.
/// A null fallback is an unchecked failure placeholder, not a readable empty-text handle.
pub const SERMO_MATERIALIZE_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_text",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a conversation as a `list<b8>`: (handle, fallback) -> a list
/// handle whose elements are `b8` patterns, or exactly `fallback` when the leaf
/// faults or the handle is unknown. Null is a failure placeholder, not a live list.
pub const SERMO_MATERIALIZE_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_bytes",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a generator conversation as `lista<numerus>`: (handle, fallback) -> a fresh list or fallback.
pub const SERMO_MATERIALIZE_INTS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_ints",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a conversation as a `list<text>`: (handle, fallback) -> a
/// list handle of text elements, or exactly `fallback` when the leaf faults or
/// the handle is unknown. Null is a failure placeholder, not a live list.
pub const SERMO_MATERIALIZE_STRS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_strs",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Materialize a conversation (single-turn list/value or generator stream) as a `list<T>`
/// whose elements carry `expected_tag`: (handle, fallback, expected_tag, target_depth) ->
/// a fresh list handle, or exactly `fallback` when the handler/leaf faults or the reply
/// shape does not match. `target_depth` is the target type's list nesting depth (0 when
/// unknown): a single-turn reply nested exactly one level shallower is the collect form
/// `list<R>`, so the runtime wraps it in one element instead of unwrapping it as `R`.
pub const SERMO_MATERIALIZE_LIST: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_conversation_materialize_list",
    params: &[I64, Ptr, I32, I32],
    ret: Some(Ptr),
};
/// Materialize a conversation as open data: (handle, fallback) -> tagged box, null for nil, or
/// `fallback` on fault/unknown handle. List/map replies use the shared headered aggregate shapes.
pub const SERMO_MATERIALIZE_VALOR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_materialize_valor",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// The recorded fault as the two-entry `kind`/`path` open-data record, or null if absent.
pub const SERMO_FAULT_RECORD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_fault_record",
    params: &[I64],
    ret: Some(Ptr),
};
/// Recorded fault message text (`"<kind> <path>"` or empty text when absent/unknown; never null).
pub const SERMO_FAULT_MESSAGE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_fault_message",
    params: &[I64],
    ret: Some(Ptr),
};
/// Drain a conversation for effects: (handle) -> unit. Unknown handles are no-ops.
pub const SERMO_DRAIN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_drain",
    params: &[I64],
    ret: None,
};
/// Drain an async clock conversation, using a timer only in an admitted host job.
pub const ASYNC_TIMER_DRAIN: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_async_timer_drain",
    params: &[I64],
    ret: None,
};
/// Whether a conversation is failed: (handle) -> 1 on fault or unknown handle, else 0.
pub const SERMO_FAILED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_failed",
    params: &[I64],
    ret: Some(I8),
};
/// Push an outbound frame: (handle, tag, bits) -> 1 if open, 0 if closed/unknown.
pub const SERMO_SEND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_send",
    params: &[I64, I32, I64],
    ret: Some(I8),
};
/// Receive one inbound payload: (handle) -> tagged present payload, or null when exhausted/unknown.
pub const SERMO_RECEIVE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_receive",
    params: &[I64],
    ret: Some(Ptr),
};
/// Register one compiled `answer` route trampoline in the process-global table:
/// `(route_ptr, route_len, trampoline_fn_ptr) -> void`.
pub const SERMO_REGISTER_STATIC_ROUTE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_register_static_route",
    params: &[Ptr, I64, Ptr],
    ret: None,
};
/// The raw route of a conversation as a text handle; an unknown handle answers empty text.
pub const SERMO_ROUTE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_route",
    params: &[I64],
    ret: Some(Ptr),
};
/// The run-scoped conversation handle rendered as a text parent id; unknown answers empty text.
pub const SERMO_ID: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_id",
    params: &[I64],
    ret: Some(Ptr),
};
/// Flush outbound frames keeping the conversation open: 1 if open, 0 if closed/unknown.
pub const SERMO_FLUSH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_flush",
    params: &[I64],
    ret: Some(I8),
};
/// Finish a directional view (positive: outbound, negative: inbound): 0 done, 1 error, 2 cancel.
pub const SERMO_FINISH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_finish",
    params: &[I64],
    ret: Some(I32),
};
/// Close a conversation explicitly: 1 once, 0 on repeat/unknown; keeps cached reply & close error.
pub const SERMO_CLOSE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_close",
    params: &[I64],
    ret: Some(I8),
};
/// Tombstone a one-shot conversation slot and drop its cached reply and opener payloads.
pub const SERMO_RELEASE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_release",
    params: &[I64],
    ret: None,
};
/// Whether the shared close/resource error mailbox holds an unconsumed message:
/// (handle) -> 1 or 0, without clearing it. An unknown handle owns no mailbox and answers 0.
pub const SERMO_CLOSE_FAILED: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_close_failed",
    params: &[I64],
    ret: Some(I8),
};
/// Take the shared close/resource error message as a text handle, clearing the mailbox:
/// (handle) -> text. No message or an unknown handle answers an allocated empty text.
pub const SERMO_CLOSE_ERROR: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_close_error",
    params: &[I64],
    ret: Some(Ptr),
};
/// The recorded fault kind as raw bytes: (handle, length-out pointer) -> non-null pointer.
/// A null output pointer suppresses the length write; otherwise it must address a writable,
/// aligned `i64`. No recorded fault or an unknown handle reports zero bytes. This is not
/// a headered text handle; copy the bytes before mutating/resetting the conversation.
pub const SERMO_FAULT_KIND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_fault_kind",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// The recorded fault path as raw bytes: (handle, length-out pointer) -> non-null pointer.
/// The output pointer follows [`SERMO_FAULT_KIND`]'s contract. Zero bytes can mean an empty
/// fault path, no recorded fault or an unknown handle. Returned bytes borrow slot storage:
/// consume or copy them before another operation can clear, replace or reset that fault.
pub const SERMO_FAULT_PATH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_sermo_fault_path",
    params: &[I64, Ptr],
    ret: Some(Ptr),
};
/// Register a dormant producer: (body, environment) -> handle, or 0 if registration fails.
/// The worker starts on the first pull; an OS spawn failure traps. The body yields through
/// [`PRODUCER_YIELD`] and returns zero for completion or a nonzero error payload.
pub const PRODUCER_START: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_producer_start",
    params: &[Ptr, Ptr],
    ret: Some(I64),
};
/// Start a direct callback producer using a caller-owned frame. The callback is
/// `(env, out, cancel) -> i8`: 1 yields, 0 completes, and -1 reports an error.
/// Cancellation is delivered only to a previously yielded live frame. Callback execution
/// and frame destruction must remain on the creating thread; foreign operations fail closed.
pub const PRODUCER_START_STACKLESS: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_producer_start_stackless",
    params: &[Ptr, Ptr],
    ret: Some(I64),
};
/// Resume a producer one step: (handle, value out cell) -> 1 with the yielded value written to the
/// cell, 0 when the producer completed normally or the handle names no live producer (fail
/// closed), -1 with the producer's error payload written to the cell. A done or error outcome
/// frees the handle; later reads answer 0.
pub const PRODUCER_NEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_producer_next",
    params: &[I64, Ptr],
    ret: Some(I8),
};
/// Hand one value to the consumer from inside a producer body and suspend until its next
/// [`PRODUCER_NEXT`]: (value) -> 1 once the body resumed, -1 when [`PRODUCER_FINISH`] abandoned
/// the producer (the body must exit cleanly without running further effects), or 0 when this
/// thread runs no producer (the value is dropped).
pub const PRODUCER_YIELD: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_producer_yield",
    params: &[I64],
    ret: Some(I8),
};
/// Record an explicit error payload on the current producer thread before returning:
/// (payload) -> unit. Allows zero-bit error payloads to be distinguished from normal completion.
pub const PRODUCER_FAIL: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_producer_fail",
    params: &[I64],
    ret: None,
};
/// Cancel a producer and free its handle: (handle) -> unit. A yielded stackless frame receives
/// cancellation; a running threaded producer is joined. Unread frames never execute.
pub const PRODUCER_FINISH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_producer_finish",
    params: &[I64],
    ret: None,
};

/// Device-session bridge imports for JIT execution of kernel packages (surface H).
///
/// Unlike the rest of this catalogue these symbols have no `runtime/clif` implementation:
/// the embedding product installs them into the JIT symbol table together with the generic
/// runtime, backed by an in-process device session. They are declared only by programs
/// lowered with a device route (see [`crate::capability`]); object emission never
/// references them, and the JIT completeness check requires the embedder's table to
/// carry every one the lowering declared. Argument tags reuse the `TAG_*` discriminants
/// above; [`TAG_TENSOR`] names the bridge-owned tensor registry handle that is also the
/// plain `i64` carrier of a tensor value inside generated code.
///
/// Element kinds are small non-negative codes over the dense backing kinds a tensor cell
/// can carry, in the order documented on `DENSE_KIND_*`, plus boxed F16 and BF16 cells. They select
/// host storage, not device byte widths; lowering applies scalar store rounding and the
/// device transport owns the packed wire layout.
pub mod device {
    use super::{F64, I8, I32, I64, Ptr, RuntimeSymbol};

    /// Dense backing kind code: IEEE binary32 read as a widened float.
    pub const DENSE_KIND_F32: i64 = 0;
    /// Dense backing kind code: IEEE binary64.
    pub const DENSE_KIND_F64: i64 = 1;
    /// Dense backing kind code: signed 32-bit integer.
    pub const DENSE_KIND_I32: i64 = 2;
    /// Dense backing kind code: signed 64-bit integer.
    pub const DENSE_KIND_I64: i64 = 3;
    /// Dense backing kind code: unsigned byte.
    pub const DENSE_KIND_U8: i64 = 4;
    /// Dense backing kind code: unsigned 32-bit integer.
    pub const DENSE_KIND_U32: i64 = 5;
    /// Dense backing kind code: unsigned 64-bit integer.
    pub const DENSE_KIND_U64: i64 = 6;
    /// Dense backing kind code: boolean byte, exactly zero or one.
    pub const DENSE_KIND_BOOL: i64 = 7;

    /// Boxed, already-rounded BF16 float cells; not a typed dense backing or byte decoder kind.
    pub const TENSOR_KIND_BF16: i64 = 8;
    /// Boxed owned text cells; never a numeric backing or byte decoder kind.
    pub const TENSOR_KIND_TEXT: i64 = 9;
    /// Signed byte element with widened i64 host backing and checked final cell stores.
    pub const TENSOR_KIND_I8: i64 = 10;
    /// Signed 16-bit element with widened i64 host backing and checked final cell stores.
    pub const TENSOR_KIND_I16: i64 = 11;
    /// Unsigned 16-bit element with widened i64 host backing and checked final cell stores.
    pub const TENSOR_KIND_U16: i64 = 12;
    /// Boxed optional cells (`T ∪ none` over a dense inner carrier); not a typed dense
    /// backing. An absent element crosses as the none optional, a present one as its
    /// inner carrier cell.
    pub const TENSOR_KIND_OPT: i64 = 13;
    /// Boxed owned record rows with a fixed MIR layout; created only from little-endian bytes.
    pub const TENSOR_KIND_RECORD: i64 = 14;
    /// Boxed, already-rounded F16 float cells; not a typed dense backing or byte decoder kind.
    pub const TENSOR_KIND_F16: i64 = 15;
    /// Boxed binary32 complex cells (`cf32`), carried as the runner's complex value.
    pub const TENSOR_KIND_CF32: i64 = 16;
    /// Boxed binary64 complex cells (`cf64`), carried as the runner's complex value.
    pub const TENSOR_KIND_CF64: i64 = 17;
    /// JIT-only sentinel for a boxed exact signed-128 lift-to-store intermediate.
    /// Negative so it cannot collide with dense, sparse, or packed element codes.
    pub const TENSOR_KIND_WIDE_I128: i64 = -1;

    /// First packed element-kind code, above every sparse code: the dense and boxed kinds own
    /// `0..=17`, so no packed code can collide with a sparse member and the sparse admission
    /// table stays untouched.
    pub const PACKED_KIND_BASE: i64 = 18;

    /// Packed element-kind code for a non-native bit-packed integer element
    /// (`tensor<uK|iK, …>`): `PACKED_KIND_BASE + 2·bits + signed`. Width and signedness ride
    /// inside one code instead of one sparse member per width, so every admitted K (unsigned
    /// 1..=63, signed 2..=63) has a collision-free code. `None` outside the admitted widths
    /// (`i0`, `i1`, `u0` and 64+-bit spellings have no packed carrier here), exactly the widths
    /// `radix_mir_core::non_native_int_width` admits.
    #[must_use]
    pub const fn packed_kind_code(bits: u8, signed: bool) -> Option<i64> {
        let admitted = match (signed, bits) {
            (false, 1..=63) | (true, 2..=63) => true,
            _ => false,
        };
        if admitted {
            // `bits` is at most 63 and the offset at most 127, so the widening casts are exact.
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the admitted widths bound the encoded offset to 127"
            )]
            Some(PACKED_KIND_BASE + (bits as i64) * 2 + (signed as i64))
        } else {
            None
        }
    }

    /// Decode a packed element-kind code into `(bits, signed)`. `None` for every sparse code
    /// and for the gap codes the encoding never produces (width 0 and signed width 1), so a sparse kind can never
    /// be misread as packed and vice versa.
    #[must_use]
    pub const fn packed_kind_of(code: i64) -> Option<(u8, bool)> {
        if code < PACKED_KIND_BASE + 2 || code > PACKED_KIND_BASE + 127 {
            return None;
        }
        let offset = code - PACKED_KIND_BASE;
        // `offset` is `bits * 2 + signed` for an admitted width, so the quotient is 1..=63.
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "the range check above bounds the offset to one admitted width encoding"
        )]
        let bits = (offset / 2) as u8;
        let signed = offset % 2 == 1;
        if packed_kind_code(bits, signed).is_some() {
            Some((bits, signed))
        } else {
            None
        }
    }

    /// First packed-float element-kind code, above all dense/boxed (`0..=17`) and packed-integer
    /// (`18..=145`) codes. Encodes `(sign_bits, exp_bits, mant_bits)` as
    /// `PACKED_FLOAT_KIND_BASE + ((s << 10) | (e << 6) | m)`.
    pub const PACKED_FLOAT_KIND_BASE: i64 = 256;

    /// Encode a parameterized binary float format `(sign_bits, exp_bits, mant_bits)` into a
    /// collision-free tensor element kind code.
    #[must_use]
    pub const fn packed_float_kind_code(sign_bits: u8, exp_bits: u8, mant_bits: u8) -> Option<i64> {
        if sign_bits > 1
            || radix_types::FloatFormat::new(sign_bits != 0, exp_bits, mant_bits).is_none()
        {
            return None;
        }
        let payload = ((sign_bits as i64) << 10) | ((exp_bits as i64) << 6) | (mant_bits as i64);
        Some(PACKED_FLOAT_KIND_BASE + payload)
    }

    /// Decode a packed-float element-kind code back to `(sign_bits, exp_bits, mant_bits)`.
    #[must_use]
    pub const fn packed_float_kind_of(code: i64) -> Option<(u8, u8, u8)> {
        if code < PACKED_FLOAT_KIND_BASE {
            return None;
        }
        let payload = code - PACKED_FLOAT_KIND_BASE;
        if payload >= (1 << 11) {
            return None;
        }
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "payload is bounded to 0..2048 above"
        )]
        let sign_bits = ((payload >> 10) & 1) as u8;
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "payload is bounded to 0..2048 above"
        )]
        let exp_bits = ((payload >> 6) & 0xf) as u8;
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "payload is bounded to 0..2048 above"
        )]
        let mant_bits = (payload & 0x3f) as u8;
        if radix_types::FloatFormat::new(sign_bits != 0, exp_bits, mant_bits).is_some() {
            Some((sign_bits, exp_bits, mant_bits))
        } else {
            None
        }
    }

    /// Complex format kind for sum and select. Other tensor operations must opt in
    /// separately. The payload uses the packed-float encoding in a disjoint range.
    #[must_use]
    pub fn complex_sum_kind_code(format: radix_types::FloatFormat) -> i64 {
        if format == radix_types::FloatFormat::F32 {
            return TENSOR_KIND_CF32;
        }
        if format == radix_types::FloatFormat::F64 {
            return TENSOR_KIND_CF64;
        }
        4096 + PACKED_FLOAT_KIND_BASE
            + (i64::from(format.is_signed()) << 10)
            + (i64::from(format.exp_bits()) << 6)
            + i64::from(format.mant_bits())
    }

    /// Decode the extended complex format range used by sum and select.
    #[must_use]
    pub fn complex_sum_kind_format(code: i64) -> Option<radix_types::FloatFormat> {
        let (sign, exp, mant) = packed_float_kind_of(code.checked_sub(4096)?)?;
        radix_types::FloatFormat::new(sign != 0, exp, mant)
    }

    /// Packed-tensor storage and element access: one distinct ABI beside the dense
    /// tensor entries, for `tensor<uK|iK>` values the object runtime keeps as
    /// row-padded 32-bit words. Dense operations reject a packed handle and these
    /// entries reject a dense one; shape, extent and length metadata serve both.
    /// Parameters omit the implicit arena pointer every entry receives first.

    /// (shape list of `TAG_INT` cells, element width, signed flag) -> handle. Rank
    /// must be at least one (the last axis is the packed inner row); unsigned widths
    /// are 1..=64 and signed widths 2..=64. Storage is zero-initialized, and a shape
    /// no packed buffer can represent ends the run before any allocation.
    pub const PACKED_TENSOR_CREATE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_create",
        params: &[Ptr, I64, I32],
        ret: Some(I64),
    };
    /// Checked packed read (handle, index list) -> element bits: signed values
    /// sign-extended, unsigned values zero-extended.
    pub const PACKED_TENSOR_GET: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_get",
        params: &[I64, Ptr],
        ret: Some(I64),
    };
    /// Checked packed linear read (handle, row-major logical index) -> element
    /// bits, sharing the coordinate read's storage and carrier contract.
    pub const PACKED_TENSOR_INDEX: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_index",
        params: &[I64, I64],
        ret: Some(I64),
    };
    /// Checked packed store (handle, index list, value tag, value bits). The whole
    /// element is validated before any word is touched, so a rejected value leaves
    /// every neighbor untouched. Signed carriers use `TAG_INT`; unsigned stores
    /// accept nonnegative `TAG_INT` or `TAG_U64` bit patterns.
    pub const PACKED_TENSOR_SET: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_set",
        params: &[I64, Ptr, I32, I64],
        ret: None,
    };
    /// Checked packed linear store (handle, row-major logical index, value tag,
    /// value bits), sharing the coordinate store's storage and validation contract.
    pub const PACKED_TENSOR_SET_INDEX: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_set_index",
        params: &[I64, I64, I32, I64],
        ret: None,
    };
    /// Build a packed tensor from a flat list of element cells: (flat list, shape
    /// list of `TAG_INT` cells, element width, signed flag) -> handle. The list
    /// must fill the shape exactly (a count mismatch ends the run with the Rust
    /// carrier's count text), and every cell must carry an in-range element in the
    /// packed store's carrier form, or the run ends as a rejected store does.
    pub const PACKED_TENSOR_FROM_FLAT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_from_flat",
        params: &[Ptr, Ptr, I64, I32],
        ret: Some(I64),
    };
    /// Copy a packed tensor's logical elements into a fresh list tagged as the
    /// call names, row-major over every axis: (handle, tag) -> list handle.
    pub const PACKED_TENSOR_FLATTEN: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_flatten",
        params: &[I64, I32],
        ret: Some(Ptr),
    };
    /// Build a packed tensor from a row-padded `list<b32>` word stream: (word
    /// list, shape list of `TAG_INT` cells, element width, signed flag) -> handle.
    /// The bridge returns the zero handle when the word count is not the shape's
    /// padded layout, and generated code routes that as the conversion's
    /// recoverable failure; a bad shape, a non-`b32` carrier or a shape with no
    /// representable packed layout ends the run. The trailing padding bits of
    /// every inner row are zeroed on import.
    pub const PACKED_TENSOR_FROM_WORDS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_from_words",
        params: &[Ptr, Ptr, I64, I32],
        ret: Some(I64),
    };
    /// Copy a packed tensor's row-padded 32-bit words into a fresh `list<b32>`,
    /// logical row order, every row's trailing padding bits zero: (handle) ->
    /// list handle. The export has no failure mode: the handle names a packed
    /// tensor and the words are taken at its snapshot shape.
    pub const PACKED_TENSOR_TO_WORDS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_packed_tensor_to_words",
        params: &[I64],
        ret: Some(Ptr),
    };
    pub use crate::abi_device_packed::*;

    /// Decode fixed-layout little-endian record rows: (byte list, shape list, semantic element type id).
    pub const TENSOR_FROM_RECORD_BYTES: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_from_record_bytes",
        params: &[Ptr, Ptr, I64],
        ret: Some(I64),
    };

    /// Build record rows from a flat list of struct cells and a shape.
    pub const TENSOR_FROM_FLAT_RECORD: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_from_flat_record",
        params: &[Ptr, Ptr, I64],
        ret: Some(I64),
    };

    /// (fill tag, fill bits, shape list handle of `TAG_INT` cells, element kind) -> handle.
    /// The handle is nonzero and owned by the bridge registry until generated code drops its
    /// last reference (see [`FRAME_ENTER`] and [`TENSOR_PIN`]).
    /// Negative or nonintegral shape cells, or unrepresentable strides, terminate the run
    /// exactly as the interpreter's `tensor_create` internal errors do.
    pub const TENSOR_CREATE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_create",
        params: &[I32, I64, Ptr, I64],
        ret: Some(I64),
    };
    /// Checked read (handle, index list) -> element bits. The element carrier is selected by
    /// the static tensor element type at the call site: float elements return the `f64` carrier
    /// of the stored (possibly binary32-rounded) value as raw bits; integer and boolean elements
    /// return their widened `i64` carrier. An out-of-range or wrong-rank index terminates the
    /// run like the interpreter's checked read; reads first make the backing host-current through
    /// the session.
    pub const TENSOR_GET: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_get",
        params: &[I64, Ptr],
        ret: Some(I64),
    };
    /// (handle, expected extents, rank, writable) -> borrowed FP64 base or null.
    /// Valid only in a compiler-proven region without collection or backing changes.
    pub const TENSOR_F64_LOOP_BASE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_f64_loop_base",
        params: &[I64, Ptr, I64, I32],
        ret: Some(Ptr),
    };
    /// Checked read from a caller-owned stack array of signed coordinates.
    pub const TENSOR_GET_COORDS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_get_coords",
        params: &[I64, Ptr, I64],
        ret: Some(I64),
    };
    /// Checked rank-one projection (handle, index) -> element carrier bits.
    /// The embedder reads the cell directly, without allocating a coordinate list.
    pub const TENSOR_GET_RANK1: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_get_rank1",
        params: &[I64, I64],
        ret: Some(I64),
    };
    /// Checked linear logical read (handle, index) -> element bits, with the same carrier and
    /// host-coherence contract as [`TENSOR_GET`]. Unlike a coordinate read this accepts one
    /// row-major logical index at any rank, preserving view strides and edge policies.
    /// No runtime coordinate list is constructed for scalar MIR projections.
    pub const TENSOR_INDEX: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_index",
        params: &[I64, I64],
        ret: Some(I64),
    };
    /// Unchecked linear logical read (handle, index) -> element bits for a MIR-proven index
    /// into a statically known dense scalar tensor. Contiguous storage skips the bounds check
    /// directly; non-contiguous views keep strided offset resolution and host coherence.
    pub const TENSOR_INDEX_UNCHECKED: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_index_unchecked",
        params: &[I64, I64],
        ret: Some(I64),
    };
    /// Whether a rank-zero tensor is the unbacked empty seed.
    pub const TENSOR_UNBACKED_SEED: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_unbacked_seed",
        params: &[I64],
        ret: Some(I64),
    };
    /// Optional read (handle, index list) -> boxed optional element. A valid coordinate returns
    /// a tagged present value; an out-of-range or wrong-rank coordinate returns null, matching
    /// the runner's optional tensor read. Malformed coordinate cells still fail by name.
    pub const TENSOR_GET_OPT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_get_opt",
        params: &[I64, Ptr],
        ret: Some(I64),
    };
    /// Write one element by coordinate list: (handle, index list, value tag, value bits).
    /// Out-of-range or wrong-rank indexes terminate the run like the interpreter's store;
    /// the write invalidates any device-resident copy of the backing.
    pub const TENSOR_SET: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_set",
        params: &[I64, Ptr, I32, I64],
        ret: None,
    };
    /// Checked store from a caller-owned stack array of signed coordinates.
    pub const TENSOR_SET_COORDS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_set_coords",
        params: &[I64, Ptr, I64, I32, I64],
        ret: None,
    };
    /// Attempt one finite FP64 read-add-write at caller-owned coordinates.
    /// Returns zero without storing when the general checked sequence is required.
    pub const TENSOR_TRY_ADD_F64_COORDS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_try_add_f64_coords",
        params: &[I64, Ptr, I64, F64],
        ret: Some(I32),
    };
    /// Unchecked linear logical store (handle, index, value bits) for a MIR-proven index into
    /// a statically known dense scalar tensor. Omits coordinate-list allocation, contiguous
    /// bounds checks, and runtime value-tag checks while preserving view strides, element
    /// width narrowing, and device invalidation.
    pub const TENSOR_SET_INDEX_UNCHECKED: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_set_index_unchecked",
        params: &[I64, I64, I64],
        ret: None,
    };
    /// Scalar fill (handle, value tag, value bits, copy flag) -> handle. A dropped-result
    /// statement writes existing storage through view strides; a bound result is a fresh tensor.
    pub const TENSOR_FILL: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_fill",
        params: &[I64, I32, I64, I32],
        ret: Some(I64),
    };
    /// Row broadcast fill (handle, fill handle, copy flag) -> handle. The fill tensor's shape
    /// must equal the receiver's shape without its last axis (the AIR `Fill` shape rule that
    /// expands a last-axis reduction); each fill cell fills one row of the receiver's last
    /// axis. A dropped-result statement writes existing storage; a bound result is a fresh
    /// tensor. An incompatible fill shape traps.
    pub const TENSOR_FILL_ROW: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_fill_row",
        params: &[I64, I64, I32],
        ret: Some(I64),
    };
    /// Deep-copy one tensor: (handle) -> handle. A `copy` binding is independent
    /// storage, so writes through one name never cross the other.
    pub const TENSOR_DUPLICATE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_duplicate",
        params: &[I64],
        ret: Some(I64),
    };
    /// Embedder-only layout-preserving reshape: (handle, integer shape list) -> handle.
    pub const TENSOR_RESHAPE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_reshape",
        params: &[I64, Ptr],
        ret: Some(I64),
    };
    /// Embedder-only zero-copy broadcast view: (handle, shape list) -> handle.
    pub const TENSOR_EXPAND: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_expand",
        params: &[I64, Ptr],
        ret: Some(I64),
    };
    /// Embedder-only lazy shift view: (handle, signed shift list) -> handle. The result shares
    /// the receiver's storage and records the displacement in its logical coordinate space;
    /// reads then resolve the shift against the receiver's extents at read time.
    pub const TENSOR_SHIFT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_shift",
        params: &[I64, Ptr],
        ret: Some(I64),
    };
    /// Embedder-only resolution of a pending shifted view under one built-in edge policy:
    /// (handle, policy code 0 clamp / 1 reflect / 2 wrap) -> handle. The resolved view stays
    /// lazy; only its coordinate lookup changes.
    pub const TENSOR_LIMES_BUILTIN: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_limes_builtin",
        params: &[I64, I64],
        ret: Some(I64),
    };
    /// Embedder-only resolution of a pending shifted view under one custom edge policy:
    /// (handle, policy receiver, remap code pointer, transform code pointer or zero) -> handle.
    /// The receiver is an empty record of the policy class, which each callback takes as its first
    /// argument. Each code pointer is the address of the policy callback's function-value shim,
    /// which takes the run arena, one unused environment word, the policy receiver and the
    /// callback arguments. The bridge keeps the pointers with the resolved view, bypasses both
    /// callbacks for an in-bounds read, and reports a policy-coordinate failure with the
    /// interpreter's diagnostic identity.
    pub const TENSOR_LIMES_CUSTOM: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_limes_custom",
        params: &[I64, I64, Ptr, Ptr],
        ret: Some(I64),
    };
    /// Zero-copy shared-storage transpose of the last two axes: (handle) -> handle.
    pub const TENSOR_TRANSPOSE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_transpose",
        params: &[I64],
        ret: Some(I64),
    };
    /// Embedder-only integer tensor mean, accumulated in the runner's binary64 order.
    pub const TENSOR_MEAN: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_mean",
        params: &[I64],
        ret: Some(F64),
    };
    /// Embedder-only logical materialization into fresh storage: (handle) -> handle.
    pub const TENSOR_MATERIALIZE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_materialize",
        params: &[I64],
        ret: Some(I64),
    };
    /// Copy one tensor into another's existing storage: (destination, source) -> void.
    /// The bridge snapshots source values before writing, preserves destination identity, and
    /// routes each write through tensor residency so a subsequent device call uploads them.
    pub const TENSOR_COPY_INTO: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_copy_into",
        params: &[I64, I64],
        ret: None,
    };
    /// Copy one tensor into a contiguous leading-axis window of another's existing storage:
    /// (base, leading index, leading extent, source) -> void.
    pub const TENSOR_SLICE_VIEW_COPY_INTO: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_slice_view_copy_into",
        params: &[I64, I64, I64, I64],
        ret: None,
    };
    /// Sum a dense tensor's logical elements and return scalar carrier bits. The element-kind
    /// code preserves the result carrier for empty tensors; floating results are binary64 bits.
    pub const TENSOR_SUM: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_sum",
        params: &[I64, I64],
        ret: Some(I64),
    };
    /// Fold max (1) or min (0) over logical cells as binary64. Empty tensors
    /// return the supplied optional identity; nonempty tensors return a present result.
    pub const TENSOR_EXTREMUM: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_extremum",
        params: &[I64, I32, Ptr],
        ret: Some(Ptr),
    };
    /// Apply a unary tensor operation with an explicit output backing kind:
    /// (handle, operation code, dense kind) -> handle. Codes 0..18 are the
    /// catalogued tensor math functions (0..=17); 100..101 are relu and gelu,
    /// 102 converts numeric cells to the requested floating kind, 103 is the
    /// checked tensor Exp MIR unary operation (unrounded, unlike TensorMath(Exp)),
    /// 104 converts numeric cells elementwise to a trapping fixed-width integer
    /// kind (using the store kind codes so narrow signed widths check their range),
    /// and 105 is the checked tensor Log MIR unary operation (the scalar log
    /// domain and non-finite guards, unrounded). 106 is checked MIR Sqrt
    /// (nonnegative cells only, unrounded).
    pub const TENSOR_MAP: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_map",
        params: &[I64, I64, I64],
        ret: Some(I64),
    };
    /// Apply a binary elementwise tensor math operation over two equal-shape
    /// tensor handles: (left handle, right handle, operation code, dense kind)
    /// -> handle. Codes 0 is atan2 (`left` is `y`, `right` is `x`) and 1 is
    /// hypot; each element pair computes in binary64 and a binary32 result
    /// kind narrows per element, as [`TENSOR_MAP`] does. Shape mismatch and a
    /// non-float cell trap.
    pub const TENSOR_MAP2: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_map2",
        params: &[I64, I64, I64, I64],
        ret: Some(I64),
    };
    /// Scale every element of a float tensor by a scalar integer exponent:
    /// `(tensor_handle, k_bits, unsigned_exp, element_kind) -> handle`.
    pub const TENSOR_LDEXP_SCALAR: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_ldexp_scalar",
        params: &[I64, I64, I32, I64],
        ret: Some(I64),
    };
    /// Elementwise `x.ldexp(k)` over a float tensor and an equal-shape integer tensor:
    /// `(left_handle, right_handle, unsigned_exp, element_kind) -> handle`.
    pub const TENSOR_LDEXP_TENSOR: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_ldexp_tensor",
        params: &[I64, I64, I32, I64],
        ret: Some(I64),
    };
    /// Elementwise fused multiply-add `a.fma(b, c)` over three equal-shape float tensors:
    /// `(a_handle, b_handle, c_handle, element_kind) -> handle`.
    pub const TENSOR_FMA: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_fma",
        params: &[I64, I64, I64, I64],
        ret: Some(I64),
    };
    /// Legacy tensor arithmetic methods, whose floating cells retain f64 intermediates:
    /// (operation, left tag/bits, right tag/bits, element kind) -> tensor handle.
    /// Unlike `TensorLift`, these methods apply element policies without float-width rounding.
    pub const TENSOR_METHOD: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_method",
        params: &[I64, I32, I64, I32, I64, I64],
        ret: Some(I64),
    };
    /// Row operations: (handle, op, axis, epsilon, gamma/target handle, beta handle)
    /// -> tensor handle, or binary64 bits for cross entropy. Ops: 0 softmax, 1 causal
    /// softmax, 2 RMS normalization, 3 layer normalization, 4 cross entropy, 5 Euclidean
    /// norm (binary64 bits), 6 row gather (`gamma` is the id tensor), 7 and 8 rotary
    /// embedding of consecutive and half-split pairs (`axis` is the rotated width, `gamma`
    /// the cosine/sine table), 9 axis sum (`beta` is the result kind code), 10 indexed
    /// gather on any static axis (`axis` is the axis, `gamma` the id tensor), 11 indexed
    /// scatter (`axis` is the axis, `epsilon` the policy code, `gamma` the id tensor,
    /// `beta` the updates).
    pub const TENSOR_ROWS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_rows",
        params: &[I64, I64, I64, F64, I64, I64],
        ret: Some(I64),
    };
    /// Select top-k values and `u32` axis-local indices along one tensor axis:
    /// `(handle, k, axis, descending) -> tuple [values_tensor, indices_tensor]`.
    pub const TENSOR_TOPK: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_topk",
        params: &[I64, I64, I64, I8],
        ret: Some(Ptr),
    };
    /// Runtime rank (number of axes), without materializing a shape list: (handle) -> rank.
    /// JIT bridge only.
    pub const TENSOR_RANK: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_rank",
        params: &[I64],
        ret: Some(I64),
    };
    /// Count numeric nonzero cells in a sparse tensor's logical backing: (handle) -> count.
    /// Both signs of floating zero count as zero. Uses the runner's shared tensor carrier;
    /// residency failures propagate before a result is returned. JIT bridge only.
    pub const SPARSE_NONZERO_COUNT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_sparse_nonzero_count",
        params: &[I64],
        ret: Some(I64),
    };
    /// The empty tensor: () -> handle. The aggregate construction form carries
    /// no elements by construction (the interpreter admits only vacua), so this
    /// is the whole construction surface.
    pub const TENSOR_EMPTY: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_empty",
        params: &[],
        ret: Some(I64),
    };
    /// Embedder-only symbol (not part of the object runtime table).
    /// Storage-sharing axis-zero window: (tensor, start, end, step) -> handle. The caller has
    /// checked `0 <= start <= end <= extent` and a positive step.
    pub const TENSOR_SLICE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_slice",
        params: &[I64, I64, I64, I64],
        ret: Some(I64),
    };
    /// Embedder-only symbol (not part of the object runtime table).
    /// Storage-sharing multidimensional slice: (tensor, starts, ends, steps, keeps, inclusives).
    /// Each list has one cell per input axis; false keep flags drop an axis.
    pub const TENSOR_SLICE_ND: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_slice_nd",
        params: &[I64, Ptr, Ptr, Ptr, Ptr, Ptr],
        ret: Some(I64),
    };
    /// Embedder-only symbol (not part of the object runtime table).
    /// Allocating axis concatenation: (axis, peers_ptr, peer_count) -> handle.
    pub const TENSOR_CONCAT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_concat",
        params: &[I64, Ptr, I64],
        ret: Some(I64),
    };
    /// Embedder-only symbol (not part of the object runtime table).
    /// Static axis permutation as a shared-storage view:
    /// (handle, axes_ptr, axis_count) -> handle; `axes[output]` names the source axis.
    pub const TENSOR_PERMUTE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_permute",
        params: &[I64, Ptr, I64],
        ret: Some(I64),
    };
    /// Embedder-only symbol (not part of the object runtime table).
    /// Allocating per-input slice of an axis concatenation's cotangent:
    /// (axis, index, source_handle, witnesses_ptr, witness_count) -> handle.
    pub const TENSOR_SLICE_AXIS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_slice_axis",
        params: &[I64, I64, I64, Ptr, I64],
        ret: Some(I64),
    };
    /// Read one axis extent: (handle, zero-based axis) -> extent. An out-of-range axis
    /// terminates the run like the interpreter's extent read.
    pub const TENSOR_EXTENT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_extent",
        params: &[I64, I32],
        ret: Some(I64),
    };
    /// Evaluate serialized shape-check obligations against tagged call arguments:
    /// (descriptor bytes, byte length, argument list) -> null when every relation holds, or a
    /// text-handle carrying the recoverable mismatch when an obligation fails. Lowering routes
    /// that error through a following failable call's error edge, preserving `do`/`catch`.
    /// Malformed descriptors are an embedder contract violation. The descriptor encoding is
    /// [`encode_shape_check`].
    pub const TENSOR_SHAPE_CHECK: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_shape_check",
        params: &[Ptr, I64, Ptr],
        ret: Some(I64),
    };
    /// Read a tensor's extents: (handle) -> a fresh list of `TAG_INT` cells, one per axis in
    /// axis order, as the interpreter's `shape()` read produces.
    pub const TENSOR_SHAPE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_shape",
        params: &[I64],
        ret: Some(Ptr),
    };
    /// Evaluate one serialized shape extent against tagged call arguments:
    /// (descriptor bytes, byte length, argument list) -> the exact `u64` extent as an `I64` bit
    /// pattern. Integer callers retain the exact extent without `f64` rounding; float callers
    /// convert the unsigned extent with `fcvt_from_uint`. The descriptor is a shape check with no
    /// relations and a single size binding whose witness is the extent expression
    /// ([`encode_shape_size`]). An invalid extent (overflow, a negative affine result, an
    /// inexact division) terminates the run with the interpreter's shape failure.
    pub const TENSOR_SHAPE_SIZE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_shape_size",
        params: &[Ptr, I64, Ptr],
        ret: Some(I64),
    };
    /// Route one call to a device function through the embedder's kernel dispatcher:
    /// (function ordinal, mutable-argument mask, argument list) -> result list. The
    /// argument list carries one tagged cell per declared parameter; bit `i` of the mask
    /// marks parameter `i` mutable. The result list carries one tagged cell per set mask
    /// bit in declaration order (that parameter's final value), then the return value
    /// when the callee's declared result is not unit. A dispatcher failure terminates
    /// the run with its device error.
    /// Record a fresh invocation of a designated host step function.
    pub const STEP_ENTRY: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_step_entry",
        params: &[I64],
        ret: None,
    };
    pub const DEVICE_CALL: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_call",
        params: &[I64, I64, Ptr],
        ret: Some(Ptr),
    };
    /// Route one failable call to a device function through the embedder's kernel dispatcher,
    /// completing the launch and taking a recoverable kernel fault at the call (the plain
    /// handled-block contract; an omnia region queues through [`DEVICE_CALL`] instead):
    /// (function ordinal, mutable-argument mask, argument list) -> result list. The argument
    /// list and the mutable/return result cells follow [`DEVICE_CALL`]. The list then carries
    /// one `TAG_INT` status cell (zero ok, nonzero faulted) and one error cell: a `TAG_TEXT`
    /// fault text when faulted, otherwise the null tag. A dispatcher failure (an unsupported
    /// or fatal-fault launch) terminates the run with its device error, as [`DEVICE_CALL`] does.
    pub const DEVICE_TRY_CALL: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_try_call",
        params: &[I64, I64, Ptr],
        ret: Some(Ptr),
    };
    /// Open one handled device block: (omnia flag, handler ordinal) -> void. Embedder-only.
    /// The bridge pushes a block with a fresh launch-owner id onto its run-wide block stack;
    /// the handler ordinal is the MIR block id of the block's `cape` entry in the opening
    /// function, handed back when a fault is routed to this block.
    pub const DEVICE_BLOCK_ENTER: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_block_enter",
        params: &[I32, I64],
        ret: None,
    };
    /// The depth of the bridge's block stack: () -> depth. A function that opens handled
    /// blocks reads it once at entry; every later block operation names that base, so the
    /// blocks above it are this function's own. Embedder-only.
    pub const DEVICE_BLOCK_DEPTH: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_block_depth",
        params: &[],
        ret: Some(I64),
    };
    /// Tag the next device call with the innermost block above the given base:
    /// (base) -> void. Embedder-only.
    pub const DEVICE_BLOCK_OWNER: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_block_owner",
        params: &[I64],
        ret: None,
    };
    /// Close the innermost block above the base: (base, error-edge flag) -> routed handler
    /// ordinal plus one, or zero to continue. An omnia block completes its queued launches and
    /// delivers its own fault first; the error edge closes first and discards faults owned by
    /// that block or a newer one. A nonzero result leaves the routed fault text for
    /// [`DEVICE_BLOCK_ERROR`]. Embedder-only.
    pub const DEVICE_BLOCK_EXIT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_block_exit",
        params: &[I64, I32],
        ret: Some(I64),
    };
    /// Take a fault a delivery point already surfaced: (base, sync flag) -> routed handler
    /// ordinal plus one, or zero to continue. The synchronizing form completes queued
    /// launches first. Embedder-only.
    pub const DEVICE_BLOCK_DELIVER: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_block_deliver",
        params: &[I64, I32],
        ret: Some(I64),
    };
    /// The text of the fault the latest routing chose, as a `TAG_TEXT` payload:
    /// () -> text bits. Embedder-only.
    pub const DEVICE_BLOCK_ERROR: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_block_error",
        params: &[],
        ret: Some(I64),
    };
    /// The process argument vector as one fresh list of text cells: () -> list handle.
    /// The device embedder serves it from the run's captured program arguments.
    pub const ENTRY_ARGS: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_entry_args",
        params: &[],
        ret: Some(Ptr),
    };
    /// Decode a byte image into a dense tensor: (byte list, shape list of `TAG_INT` cells, element
    /// kind code, flags) -> handle. Flag bit 0 selects big-endian wide elements. The bridge reads
    /// the bytes exactly as the interpreter's `list<b8> ↦ tensor via le|be` does. The handle is zero
    /// when the byte count is not the shape's element count times the element width, which the
    /// caller routes as the conversion's recoverable failure; a shape cell that is not a
    /// nonnegative integer terminates the run.
    pub const TENSOR_FROM_BYTES: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_from_bytes",
        params: &[Ptr, Ptr, I64, I32],
        ret: Some(I64),
    };
    /// Decode a checked byte-view window into a dense tensor: (view, static size, shape list,
    /// element kind code, flags) -> handle. The view-source twin of [`TENSOR_FROM_BYTES`]: same
    /// zero-handle length failure, no owned byte list materialized.
    pub const BYTE_VIEW_TENSOR: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_byte_view_tensor",
        params: &[Ptr, I64, Ptr, I64, I32],
        ret: Some(I64),
    };
    /// Decode a borrowed byte-list carrier directly into a dense tensor.
    pub const BYTE_LIST_TENSOR: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_byte_list_tensor",
        params: &[I64, Ptr, Ptr, I64, I32],
        ret: Some(I64),
    };
    /// The element count of a tensor, the product of its extents with rank zero counting one:
    /// (handle) -> count. A product that overflows ends the run as the interpreter's does.
    pub const TENSOR_LENGTH: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_length",
        params: &[I64],
        ret: Some(I64),
    };
    /// Copy a tensor's logical cells into a fresh list: (handle, element cell tag) -> list handle.
    /// The tag is the one the generated code uses for that element type in a list (a narrow float
    /// carries its width), so the list reads back like any list built by the host. Cells follow
    /// row-major order; a read of device-resident cells makes them host-current first, and a
    /// download failure ends the run with the device error, as a coordinate read does.
    pub const TENSOR_FLATTEN: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_flatten",
        params: &[I64, I32],
        ret: Some(Ptr),
    };
    /// Encode a dense `i32`, `u32` or `f32` tensor's logical cells directly into an exact-sized
    /// `list<b8>`: (handle, byte width, flags) -> list handle. Flags follow
    /// [`LIST_ENCODE_BYTES`] (bit 0 big-endian, bit 2 float). Contiguous row-major dense
    /// storage is read without intermediate value vectors, typed lists, or temporary
    /// tagged byte vectors. Reads of device-resident cells make the required host range
    /// current first, and download failures end the run with the device error.
    pub const TENSOR_TO_BYTES: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_to_bytes",
        params: &[I64, I32, I32],
        ret: Some(Ptr),
    };
    /// Build a tensor from a flat list: (list, shape list of `TAG_INT` cells, element kind code,
    /// fill tag, fill bits, flags) -> handle. Flag bit 0 selects the padded form: a list shorter
    /// than the shape is filled out with the given cell, and a longer one ends the run. Without it
    /// the list must fill the shape exactly; a count mismatch returns the zero handle and records
    /// the counts for [`TENSOR_FLAT_FAILURE`], which generated code routes as the conversion's
    /// recoverable failure. A shape cell that is not a nonnegative integer ends the run.
    pub const TENSOR_FROM_FLAT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_from_flat",
        params: &[Ptr, Ptr, I64, I32, I64, I32],
        ret: Some(I64),
    };
    /// The message of the latest [`TENSOR_FROM_FLAT`] count mismatch, as the interpreter words it:
    /// () -> text handle. Read only on the failure path.
    pub const TENSOR_FLAT_FAILURE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_flat_failure",
        params: &[],
        ret: Some(Ptr),
    };
    /// Validate an initialized rank-1 contiguous dense tensor backing for a zero-copy
    /// compact field view without allocating:
    /// `(handle, expected_kind, expected_len, elem_bytes, elem_align, cardinality_limit) -> handle`
    /// (or `0` on failure).
    /// When `cardinality_limit` is nonzero, the backing must be an unsigned integer kind
    /// (`u8`, `u32`, or `u64`) and every element must satisfy `value < cardinality_limit as u64`.
    /// On failure, records the error text for [`COMPACT_FIELD_FAILURE`].
    pub const TENSOR_VALIDATE_COMPACT_FIELD: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_validate_compact_field",
        params: &[I64, I64, I64, I64, I64, I64],
        ret: Some(I64),
    };
    /// The message of the latest [`TENSOR_VALIDATE_COMPACT_FIELD`] failure: () -> text handle.
    /// Read only on the failure path.
    pub const COMPACT_FIELD_FAILURE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_compact_field_failure",
        params: &[],
        ret: Some(Ptr),
    };
    /// Validate an initialized observation record's `(values, valid)` dense scalar tensors for a
    /// zero-copy rectangular masked field view without allocating:
    /// `(values_handle, valid_handle, expected_kind, elem_bytes, elem_align, shape_ptr, shape_len, mask_ptr, mask_len) -> 1|0`.
    /// On failure, returns `0` and records the error text for [`MASKED_FIELD_FAILURE`].
    pub const TENSOR_VALIDATE_MASKED_FIELD: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_validate_masked_field",
        params: &[I64, I64, I64, I64, I64, Ptr, I64, Ptr, I64],
        ret: Some(I64),
    };
    /// The message of the latest [`TENSOR_VALIDATE_MASKED_FIELD`] failure: () -> text handle.
    /// Read only on the failure path.
    pub const MASKED_FIELD_FAILURE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_masked_field_failure",
        params: &[],
        ret: Some(Ptr),
    };
    /// Narrow a tensor under a new fixed-width integer kind: (source handle, target element kind
    /// code) -> handle. A fitting tensor returns its fresh handle; the first cell that does not
    /// fit returns the zero handle and records the message op 104 of [`TENSOR_MAP`] would trap
    /// with, for [`TENSOR_NARROW_FAILURE`].
    pub const TENSOR_NARROW_CHECKED: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_narrow_checked",
        params: &[I64, I64],
        ret: Some(I64),
    };
    /// The message of the latest [`TENSOR_NARROW_CHECKED`] out-of-range cell, as the interpreter
    /// words it: () -> text handle. Read only on the failure path.
    pub const TENSOR_NARROW_FAILURE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_narrow_failure",
        params: &[],
        ret: Some(Ptr),
    };
    /// Create a vector-element tensor by repeating one fill vector: (fill lane list, shape list of
    /// `TAG_INT` cells, lane element kind code, lane count) -> handle. The fill list carries one
    /// tagged scalar cell per lane; every logical cell is an independent copy of that vector, as
    /// the interpreter's `tensor_create` over a vector element builds boxed vector values. The
    /// lane kind must be one of the dense scalar codes; the storage keeps boxed vectors, exactly
    /// as the interpreter's construction does, so kernel binding encodes lanes on upload.
    pub const TENSOR_CREATE_LANES: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_create_lanes",
        params: &[Ptr, Ptr, I64, I32],
        ret: Some(I64),
    };
    /// Build a vector-element tensor from a flat list of vectors: (flat list whose cells are
    /// `TAG_LIST` lane lists, shape list of `TAG_INT` cells, lane element kind code, lane count)
    /// -> handle, or zero on a count mismatch, which records the counts for
    /// [`TENSOR_FLAT_FAILURE`] exactly as [`TENSOR_FROM_FLAT`] does. Each cell's lane list must
    /// carry exactly the lane count; the bridge traps otherwise, as a wrong-shape element is not
    /// a recoverable conversion failure.
    pub const TENSOR_FROM_FLAT_LANES: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_from_flat_lanes",
        params: &[Ptr, Ptr, I64, I32],
        ret: Some(I64),
    };

    /// Make queued device work observable before host output: () -> void. A kernel's results are
    /// read back when the host reads them, so the fault a launch recorded would otherwise
    /// surface after later output; the output paths of a device-route module call this first,
    /// and a fatal fault terminates the run with the dispatcher's error, as the interpreter's
    /// output delivery point does.
    pub const DEVICE_FLUSH: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_flush",
        params: &[],
        ret: None,
    };
    /// Sign bit tagging an arena list pointer in a published root word. Tensor registry handles
    /// are nonnegative, and supported hosts' userspace pointers have this bit clear. One tagged
    /// word roots a tuple without a separate marker store before every collecting call.
    pub const AGGREGATE_ROOT_TAG: i64 = i64::MIN;

    /// Open a root frame for one generated function: (word count) -> the address of that many
    /// zeroed words. The function updates marked tuple-list pointers on assignment and stores
    /// tensor handles before collecting calls. The frame stack is the collector's root view.
    pub const FRAME_ENTER: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_frame_enter",
        params: &[I64],
        ret: Some(Ptr),
    };
    /// Close the root frame opened at the given address, and every frame above it.
    pub const FRAME_LEAVE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_frame_leave",
        params: &[Ptr],
        ret: None,
    };
    /// Keep a tensor for the rest of the run only when a value is stored in an aggregate the
    /// collector cannot scan. Tuple results instead publish their list pointers in root frames.
    pub const TENSOR_PIN: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_pin",
        params: &[I64],
        ret: None,
    };
    /// Finish the device session at program end: flush launched work, deliver leftover
    /// recoverable faults as the unhandled-fault failure, and release device resources.
    /// Called by the generated entry shim after the entry returns, before the run status.
    /// The archive's host-tensor route exports a no-op under the same name.
    pub const DEVICE_FINISH: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_device_finish",
        params: &[],
        ret: None,
    };
    /// Apply one elementwise operator over a tensor and a tensor or broadcast scalar:
    /// (op, left tag, left bits, right tag, right bits, result element kind) -> handle.
    /// Op codes are 0 add, 1 subtract, 2 multiply. A `TAG_TENSOR` cell carries a handle;
    /// any other cell is a scalar broadcast over the tensor's shape, and two tensors must
    /// share one shape. Each element follows the scalar operator in the wider domain and
    /// stores under the result kind, where the numeric model applies widths.
    pub const TENSOR_LIFT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_lift",
        params: &[I64, I32, I64, I32, I64, I64],
        ret: Some(I64),
    };
    /// Embedder-only extended arithmetic uses a separate entry so admitted add/subtract/multiply loops
    /// remain unchanged. Codes: 3 floor divide, 4 floor remainder, 5 negate,
    /// 6 true divide, 7 maximum, 8 minimum, 9 square root, 10 cube root,
    /// 11 element equality, 12 element inequality, 13–16 the ordered comparisons,
    /// 17 mask negation, 18 mask conjunction, 19 mask disjunction, 20 elementwise
    /// coalesce (a `none` cell of the left tensor takes the right carrier); cells follow
    /// the lift ABI above, 11–19 store under the boolean dense kind, and 20 stores under
    /// the declared result element kind.
    pub const TENSOR_ARITHMETIC: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_arithmetic",
        params: &[I64, I32, I64, I32, I64, I64],
        ret: Some(I64),
    };
    /// Select tensor lanes by a boolean mask: (mask tag, mask bits, then tag, then bits,
    /// else tag, else bits, result element kind) -> handle. The mask is a `TAG_TENSOR`
    /// cell of boolean cells; each branch is a tensor of the mask's shape or a broadcast
    /// scalar cell, and both branches are read at every lane before the verdict picks
    /// the stored cell. Embedder-only, like the arithmetic entry beside it.
    pub const TENSOR_SELECT: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_select",
        params: &[I32, I64, I32, I64, I32, I64, I64],
        ret: Some(I64),
    };
    /// Multiply a rank-two tensor by a rank-two tensor or a vector in the interpreter's
    /// i/k/j accumulation order: (left handle, right handle, result element kind) -> handle.
    /// Contracted extents must agree; a wider receiver or argument ends the run with the
    /// interpreter's rank failures.
    pub const TENSOR_MATMUL: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_matmul",
        params: &[I64, I64, I64],
        ret: Some(I64),
    };
    /// Fused block-scaled contraction without materializing a dequantized `[N, K]` tensor:
    /// `(peer, weights, scales, biases, orientation, groups, expected_group_width, result_kind) -> handle`.
    ///
    /// Handles arrive in canonical MIR order (`peer`, `weights`, `scales`, optional `biases`,
    /// where `0` unambiguously represents absent bias because zero is never a live handle).
    /// `orientation` encodes `ScaledOrientationCode` (`0..=3`); `groups` is the validated
    /// positive literal `G`; `expected_group_width` is the literal `K / G` or `-1`
    /// (`QUOTIENT_GROUP_WIDTH`) for dynamic quotient validation; `result_kind` is
    /// `DENSE_KIND_F32` or `DENSE_KIND_F64`.
    pub const TENSOR_SCALED_CONTRACTION: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_scaled_contraction",
        params: &[I64, I64, I64, I64, I64, I64, I64, I64],
        ret: Some(I64),
    };

    /// Routed expert contraction: bank, ids, gates, x, result element kind.
    pub const TENSOR_ROUTED_CONTRACTION: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_routed_contraction",
        params: &[I64, I64, I64, I64, I64],
        ret: Some(I64),
    };

    /// Compare two complete tensor values: equal shape and elementwise value equality.
    pub const TENSOR_WHOLE_EQ: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_whole_eq",
        params: &[I64, I64],
        ret: Some(I8),
    };

    /// Fused whole-tensor comparison reduction returning one scalar boolean:
    /// `(op_code, left_tag, left_bits, right_tag, right_bits) -> i8`.
    ///
    /// `op_code`: `0` = Below (`<`), `1` = BelowEq (`<=`), `2` = Above (`>`), `3` = AboveEq (`>=`).
    /// Each operand is either `TAG_TENSOR` (tensor handle) or a numeric scalar cell.
    /// Short-circuits on the first failing element, evaluates empty shapes vacuously to `1`,
    /// returns `0` for any float `NaN`, and allocates no intermediate boolean mask buffer.
    pub const TENSOR_SHAPED_COMPARE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_shaped_compare",
        params: &[I64, I32, I64, I32, I64],
        ret: Some(I8),
    };

    /// Store an integer tensor under a new declared element width, checking every final cell:
    /// (source handle, target element kind, contextual trap suffix pointer, suffix length).
    /// The result owns fresh row-major backing. Both host routes export it: the JIT bridge and
    /// the `runtime/clif` archive, which reads packed or dense sources in logical order.
    pub const TENSOR_STORE: RuntimeSymbol = RuntimeSymbol {
        name: "__faber_clif_v1_tensor_store",
        params: &[I64, I64, Ptr, I64],
        ret: Some(I64),
    };

    /// Whether a call to `symbol` can free tensors, so lowering publishes its roots first.
    pub fn collects_tensors(symbol: &RuntimeSymbol) -> bool {
        [
            TENSOR_CREATE.name,
            TENSOR_CREATE_LANES.name,
            TENSOR_FILL.name,
            TENSOR_FILL_ROW.name,
            TENSOR_EMPTY.name,
            TENSOR_FROM_BYTES.name,
            TENSOR_FROM_PACKED_BYTES.name,
            PACKED_TENSOR_FROM_BYTES.name,
            PACKED_TENSOR_FROM_PACKED_BYTES.name,
            TENSOR_FROM_RECORD_BYTES.name,
            TENSOR_FROM_RECORD_PACKED_BYTES.name,
            TENSOR_FROM_FLAT_RECORD.name,
            TENSOR_FROM_FLAT.name,
            TENSOR_FROM_FLAT_LANES.name,
            TENSOR_NARROW_CHECKED.name,
            TENSOR_LIFT.name,
            TENSOR_ARITHMETIC.name,
            TENSOR_SELECT.name,
            TENSOR_MATMUL.name,
            TENSOR_SCALED_CONTRACTION.name,
            TENSOR_ROUTED_CONTRACTION.name,
            TENSOR_MAP.name,
            TENSOR_MAP2.name,
            TENSOR_LDEXP_SCALAR.name,
            TENSOR_LDEXP_TENSOR.name,
            TENSOR_FMA.name,
            TENSOR_METHOD.name,
            TENSOR_ROWS.name,
            TENSOR_TOPK.name,
            TENSOR_STORE.name,
            TENSOR_DUPLICATE.name,
            TENSOR_RESHAPE.name,
            TENSOR_EXPAND.name,
            TENSOR_SHIFT.name,
            TENSOR_LIMES_BUILTIN.name,
            TENSOR_LIMES_CUSTOM.name,
            TENSOR_TRANSPOSE.name,
            TENSOR_MATERIALIZE.name,
            TENSOR_SLICE_ND.name,
            TENSOR_CONCAT.name,
            TENSOR_SLICE_AXIS.name,
            TENSOR_PERMUTE.name,
            TENSOR_SLICE.name,
            PACKED_TENSOR_RESHAPE.name,
            PACKED_TENSOR_SLICE.name,
            PACKED_TENSOR_SLICE_ND.name,
            DEVICE_CALL.name,
            DEVICE_TRY_CALL.name,
        ]
        .contains(&symbol.name)
    }
}

fn encode_shape_expr(bytes: &mut Vec<u8>, expression: &radix_mir_core::MirShapeExpr) -> Option<()> {
    use radix_mir_core::MirShapeExpr;
    match expression {
        MirShapeExpr::Literal(value) => {
            bytes.push(0);
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        MirShapeExpr::ScalarArgument { argument } => {
            bytes.push(1);
            bytes.extend_from_slice(&argument.to_le_bytes());
        }
        MirShapeExpr::TensorAxis { argument, axis } => {
            bytes.push(2);
            bytes.extend_from_slice(&argument.to_le_bytes());
            bytes.extend_from_slice(&axis.to_le_bytes());
        }
        MirShapeExpr::Product(factors) => {
            bytes.push(3);
            let count = u32::try_from(factors.len()).ok()?;
            bytes.extend_from_slice(&count.to_le_bytes());
            for factor in factors {
                encode_shape_expr(bytes, factor)?;
            }
        }
        MirShapeExpr::Affine { base, offset } => {
            bytes.push(4);
            encode_shape_expr(bytes, base)?;
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        MirShapeExpr::Divide { numerator, divisor } => {
            bytes.push(5);
            encode_shape_expr(bytes, numerator)?;
            bytes.extend_from_slice(&divisor.to_le_bytes());
        }
        MirShapeExpr::TensorFieldAxis { .. } => return None,
    }
    Some(())
}

/// Encode one shape-check obligation set as descriptor bytes for
/// [`device::TENSOR_SHAPE_CHECK`].
///
/// The wire format is a length-prefixed recursive encoding of extent expressions:
/// one relation count, one binding count, then for each relation two expressions and
/// for each binding its parameter ordinal then one expression. An expression is a one-byte opcode followed by its
/// fixed payload: `0` literal (`u64` little-endian), `1` scalar argument (`u32` index),
/// `2` tensor axis (`u32` argument, `u32` axis), `3` product (child count, then children),
/// `4` affine (child, `i128` offset), `5` exact divide (child, `u64` divisor). Field-axis
/// expressions (`tensor.field[a, b].axis n`) have no opcode: callers first rewrite them as
/// tensor axes of projected operands with [`project_shape_check`], so the bridge only ever
/// receives tensor handles. The decoder reconstructs [`radix_mir_core::MirShapeExpr`] values and
/// evaluates them with the runner's own expression evaluator, keeping failure semantics
/// oracle-exact.
///
/// Returns `None` for a field-axis expression, which callers treat as a named decline.
pub fn encode_shape_check(check: &radix_mir_core::MirShapeCheck) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    let relations = u32::try_from(check.relations.len()).ok()?;
    let bindings = u32::try_from(check.size_bindings.len()).ok()?;
    bytes.extend_from_slice(&relations.to_le_bytes());
    bytes.extend_from_slice(&bindings.to_le_bytes());
    for relation in &check.relations {
        encode_shape_expr(&mut bytes, &relation.left)?;
        encode_shape_expr(&mut bytes, &relation.right)?;
    }
    for binding in &check.size_bindings {
        bytes.extend_from_slice(&binding.parameter.to_le_bytes());
        encode_shape_expr(&mut bytes, &binding.witness)?;
    }
    Some(bytes)
}

/// Rewrite a shape check's field-axis extents as tensor axes of projected call operands.
///
/// `tensor.field[a, b].axis n` over call operand `k` reads the same extent as axis `n` of the
/// operand `k.a.b`, so the rewritten check takes that field place as an operand of its own and
/// names it by a tensor axis. Operands no expression reads are dropped, and the rest are
/// renumbered in first-use order: the bridge then receives only scalars and tensor handles,
/// never the record that carried them. Returns `None` when a field path starts from an
/// operand that names no storage (a constant or SSA value), which has no place to project.
pub fn project_shape_check(
    check: &radix_mir_core::MirShapeCheck,
    args: &[MirOperand],
) -> Option<(radix_mir_core::MirShapeCheck, Vec<MirOperand>)> {
    let mut operands = ShapeOperands {
        source: args,
        keys: Vec::new(),
        projected: Vec::new(),
    };
    let relations = check
        .relations
        .iter()
        .map(|relation| {
            Some(radix_mir_core::MirShapeRelation {
                left: operands.rewrite(&relation.left)?,
                right: operands.rewrite(&relation.right)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let size_bindings = check
        .size_bindings
        .iter()
        .map(|binding| {
            Some(radix_mir_core::MirShapeBinding {
                parameter: binding.parameter,
                witness: operands.rewrite(&binding.witness)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some((
        radix_mir_core::MirShapeCheck {
            relations,
            size_bindings,
        },
        operands.projected,
    ))
}

/// [`project_shape_check`] for the single extent of a shape-size read.
pub fn project_shape_size(
    expression: &radix_mir_core::MirShapeExpr,
    args: &[MirOperand],
) -> Option<(radix_mir_core::MirShapeExpr, Vec<MirOperand>)> {
    let mut operands = ShapeOperands {
        source: args,
        keys: Vec::new(),
        projected: Vec::new(),
    };
    let expression = operands.rewrite(expression)?;
    Some((expression, operands.projected))
}

use radix_mir_core::{MirOperand, MirPlace, MirPlaceBase, MirProjection};

/// The operand list a projected shape check reads, built in first-use order.
struct ShapeOperands<'a> {
    /// The original call operands the expressions index.
    source: &'a [MirOperand],
    /// Original operand index and field path of each projected operand.
    keys: Vec<(u32, Vec<radix_lexer::Symbol>)>,
    /// The projected operands, parallel to `keys`.
    projected: Vec<MirOperand>,
}

impl ShapeOperands<'_> {
    /// The new index of original operand `argument` read through `fields`, adding it on first use.
    fn index(&mut self, argument: u32, fields: &[radix_lexer::Symbol]) -> Option<u32> {
        if let Some(found) = self
            .keys
            .iter()
            .position(|(known, path)| *known == argument && path.as_slice() == fields)
        {
            return u32::try_from(found).ok();
        }
        let operand = self.source.get(usize::try_from(argument).ok()?)?;
        let operand = if fields.is_empty() {
            operand.clone()
        } else {
            let mut place = match operand {
                MirOperand::Place(place) => place.clone(),
                MirOperand::Temp(temp) => MirPlace {
                    base: MirPlaceBase::Temp(*temp),
                    projections: Vec::new(),
                },
                MirOperand::Value(_) | MirOperand::Constant(_) => return None,
            };
            place
                .projections
                .extend(fields.iter().map(|field| MirProjection::Field(*field)));
            MirOperand::Place(place)
        };
        let index = u32::try_from(self.projected.len()).ok()?;
        self.keys.push((argument, fields.to_vec()));
        self.projected.push(operand);
        Some(index)
    }

    /// The same extent with every operand reference renumbered and every field axis projected.
    fn rewrite(
        &mut self,
        expression: &radix_mir_core::MirShapeExpr,
    ) -> Option<radix_mir_core::MirShapeExpr> {
        use radix_mir_core::MirShapeExpr;
        Some(match expression {
            MirShapeExpr::Literal(value) => MirShapeExpr::Literal(*value),
            MirShapeExpr::ScalarArgument { argument } => MirShapeExpr::ScalarArgument {
                argument: self.index(*argument, &[])?,
            },
            MirShapeExpr::TensorAxis { argument, axis } => MirShapeExpr::TensorAxis {
                argument: self.index(*argument, &[])?,
                axis: *axis,
            },
            MirShapeExpr::TensorFieldAxis {
                argument,
                fields,
                axis,
            } => MirShapeExpr::TensorAxis {
                argument: self.index(*argument, fields)?,
                axis: *axis,
            },
            MirShapeExpr::Product(factors) => MirShapeExpr::Product(
                factors
                    .iter()
                    .map(|factor| self.rewrite(factor))
                    .collect::<Option<Vec<_>>>()?,
            ),
            MirShapeExpr::Affine { base, offset } => MirShapeExpr::Affine {
                base: Box::new(self.rewrite(base)?),
                offset: *offset,
            },
            MirShapeExpr::Divide { numerator, divisor } => MirShapeExpr::Divide {
                numerator: Box::new(self.rewrite(numerator)?),
                divisor: *divisor,
            },
        })
    }
}

/// Encode one shape extent for [`device::TENSOR_SHAPE_SIZE`]: the [`encode_shape_check`] wire
/// format of a check with no relations and one binding, so one decoder serves both symbols.
///
/// Returns `None` for a field-axis expression, which callers treat as a named decline.
pub fn encode_shape_size(expression: &radix_mir_core::MirShapeExpr) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0u32.to_le_bytes()); // relations
    bytes.extend_from_slice(&1u32.to_le_bytes()); // bindings
    bytes.extend_from_slice(&0u32.to_le_bytes()); // parameter
    encode_shape_expr(&mut bytes, expression)?;
    Some(bytes)
}

/// Enter a host function, enforcing the run-local call depth limit.
pub const CALL_ENTER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_call_enter",
    params: &[],
    ret: None,
};
/// Leave a host function on either normal or recoverable error return.
pub const CALL_LEAVE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_call_leave",
    params: &[],
    ret: None,
};
/// Enter a pooled child arena scope on the root arena, returning the previous active pointer.
pub const ARENA_ENTER: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_arena_enter",
    params: &[],
    ret: Some(Ptr),
};
/// Restore `root.active` to `prev` and return the detached child arena pointer.
pub const ARENA_DETACH: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_arena_detach",
    params: &[Ptr],
    ret: Some(Ptr),
};
/// Promote `(tag, bits)` out of detached `child` into `root`'s active parent arena.
pub const ARENA_PROMOTE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_arena_promote",
    params: &[Ptr, I32, I64],
    ret: Some(I64),
};
/// Reset detached `child` and return it to `root`'s child pool.
pub const ARENA_RELEASE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_arena_release",
    params: &[Ptr],
    ret: None,
};

/// Runtime import catalogue whose names must match the `runtime/clif` exports.
///
/// Lowering declares only the symbols it uses, not this whole slice. Catalogue order is
/// not a numeric symbol identity or a required declaration order. The ABI name tests
/// compare this catalogue with runtime source exports in both directions; they do not
/// compare parameter/result types, call the functions or establish runtime behavior.
/// The [`device`] bridge symbols are deliberately absent: no `runtime/clif` export
/// backs them, and only embedder-installed JIT tables resolve them.
pub const RUNTIME_SYMBOLS: &[RuntimeSymbol] = &[
    CALL_ENTER,
    CALL_LEAVE,
    ARENA_ENTER,
    ARENA_DETACH,
    ARENA_PROMOTE,
    ARENA_RELEASE,
    MAIN,
    ENTRY_ARGS,
    PRINT_I64,
    PRINT_TUPLE,
    PRINT_WIDE,
    REGEX_COMPILE,
    REGEX_ERROR,
    REGEX_LITERAL,
    REGEX_MATCHES,
    REGEX_FIND,
    REGEX_FIND_ALL,
    REGEX_SPLIT,
    REGEX_REPLACE,
    REGEX_REPLACE_EACH,
    MATCH_TEXT,
    MATCH_START,
    MATCH_END,
    MATCH_GROUP,
    MATCH_NAMED,
    TEXT_ESCAPE,
    REGEX_TEXT,
    F16_TO_BITS,
    F16_FROM_BITS,
    PARAM_FLOAT_ROUND,
    PARAM_FLOAT_SATURATING_ROUND,
    PARAM_FLOAT_TO_BITS,
    PARAM_FLOAT_FROM_BITS,
    FLOAT_LDEXP,
    FLOAT_FMA,
    TEXT_CHARS,
    TEXT_JOIN_LIST,
    CHAR_FROM_TEXT,
    CHAR_FROM_CODE,
    CHAR_FROM_DIGIT,
    CHAR_CODE,
    CHAR_DIGIT,
    CHAR_IS_DIGIT,
    CHAR_IS_LETTER,
    CHAR_IS_SPACE,
    CHAR_IS_UPPER,
    CHAR_IS_LOWER,
    CHAR_IS_CONTROL,
    CHAR_IS_ASCII,
    TEXT_FROM_WIDE,
    TRAP_STORE_WIDE,
    WIDE_MUL,
    WIDE_DIV,
    WIDE_HI,
    PRINT_F64,
    PRINT_BOOL,
    LIST_NEW,
    MATRIX_NEW,
    MATRIX_EQ,
    MATRIX_COMPARE,
    LIST_WITH_CAPACITY,
    LIST_PUSH,
    PACKED_BYTE_LIST_NEW,
    PACKED_BYTE_LIST_WITH_CAPACITY,
    PACKED_BYTE_LIST_CLONE,
    PACKED_BYTE_LIST_REPEAT,
    PACKED_BYTE_LIST_TO_LIST,
    PACKED_BYTE_LIST_FROM_LIST,
    PACKED_BYTE_LIST_LEN,
    PACKED_BYTE_LIST_PUSH,
    PACKED_BYTE_LIST_POP,
    PACKED_BYTE_LIST_GET,
    PACKED_BYTE_LIST_GET_OPT,
    PACKED_BYTE_LIST_SET,
    PACKED_BYTE_LIST_EXTEND,
    PACKED_BYTE_LIST_EXTEND_CARRIER,
    PACKED_BYTE_LIST_CONCAT,
    PACKED_BYTE_LIST_APPEND_IMMUTABLE,
    PACKED_BYTE_LIST_SLICE,
    PACKED_BYTE_LIST_RANGE,
    PACKED_BYTE_LIST_WINDOW,
    PACKED_BYTE_LIST_REVERSE_IN_PLACE,
    PACKED_BYTE_LIST_REVERSED,
    PACKED_BYTE_LIST_REMOVE_FIRST,
    PACKED_BYTE_LIST_REMOVE_LAST,
    PACKED_BYTE_LIST_SORTED,
    PACKED_BYTE_LIST_CONTAINS,
    PACKED_BYTE_LIST_INDEX_OF,
    PACKED_BYTE_LIST_COMPARE,
    PACKED_BYTE_LIST_EQ,
    PACKED_BYTE_LIST_PRINT,
    PACKED_BYTE_LIST_TO_TEXT,
    PACKED_BYTE_LIST_DECODE,
    PACKED_BYTE_LIST_READ_SCALAR,
    PACKED_BYTE_LIST_APPEND_ENCODED_BYTES,
    PACKED_BYTE_LIST_SCALAR_BYTES,
    PACKED_BYTE_LIST_ENCODE_BYTES,
    PACKED_BYTE_LIST_REWIDTH,
    PACKED_BYTE_VIEW,
    BYTE_VIEW_PACKED_BYTES,
    BYTE_LIST_SLICE_PACKED,
    BYTE_LIST_REVERSED_PACKED,
    BYTE_LIST_SORTED_PACKED,
    BYTE_LIST_APPENDED_PACKED,
    DYN_PACKED_BYTES,
    TEXT_ENCODE_PACKED,
    BITS_SMALL_TO_PACKED_B8,
    BITS_WIDE_TO_PACKED_B8,
    BITS_SMALL_FROM_PACKED_B8,
    BITS_WIDE_FROM_PACKED_B8,
    LIST_BITS_TO_PACKED_B8,
    PACKED_B8_TO_LIST_BITS,
    COMPLEX_FROM_PACKED_BYTES,
    COMPLEX_TO_PACKED_BYTES,
    COMPLEX_LIST_FROM_PACKED_BYTES,
    COMPLEX_LIST_TO_PACKED_BYTES,
    INF_TO_PACKED_BYTES,
    INF_FROM_PACKED_BYTES,
    PAGES_TO_PACKED_B8,
    PAGES_FROM_PACKED_B8,
    SERMO_MATERIALIZE_PACKED_BYTES,
    LIST_EXTEND,
    BYTE_VIEW,
    BYTE_LIST_VIEW,
    BYTE_VIEW_GET,
    BYTE_VIEW_READ_SCALAR,
    BYTE_VIEW_BYTES,
    BYTE_LIST_LEN,
    BYTE_LIST_READ_SCALAR,
    BYTE_LIST_GET,
    BYTE_LIST_GET_OPT,
    BYTE_LIST_SLICE,
    BYTE_LIST_CONTAINS,
    BYTE_LIST_COMPARE,
    BYTE_LIST_REVERSED,
    BYTE_LIST_SORTED,
    BYTE_LIST_APPENDED,
    BYTE_LIST_REWIDTH,
    LIST_LEN,
    LIST_GET,
    LIST_F64_CELL,
    LIST_I64_CELL,
    LIST_BOOL_CELL,
    LIST_TAG,
    LIST_SET,
    LIST_CONTAINS,
    LIST_REVERSED,
    LIST_SORTED,
    LIST_ARGSORT,
    LIST_SORTED_BY_KEYS,
    LIST_TOPK,
    PRINT_LIST,
    TEXT_FROM_LIST,
    MAP_NEW,
    MAP_SET,
    MAP_EQ,
    MAP_GET,
    MAP_GET_OPT,
    MAP_GET_OPEN,
    LIST_GET_OPT,
    LIST_GET_OPT_FLAT,
    LIST_SUM_I64,
    LIST_SUM_U64,
    LIST_SUM_WIDE,
    LIST_SUM_F64,
    LIST_EXTREMUM,
    TEXT_MAP,
    TEXT_TEST,
    TEXT_FIND,
    TEXT_SPLIT,
    TEXT_REPLACE,
    LIST_APPENDED,
    LIST_SLICE,
    TEXT_SLICE,
    TEXT_SLICE_FROM,
    TEXT_SLICE_BYTES,
    LIST_WINDOW,
    LIST_REMOVE_FIRST,
    LIST_REMOVE_LAST,
    LIST_REVERSE_IN_PLACE,
    TEXT_INDEX_OPT,
    LEDGER_EQ,
    MAP_HAS,
    MAP_REMOVE,
    MAP_LEN,
    MAP_KEYS,
    MAP_VALUES,
    PRINT_MAP,
    TEXT_FROM_MAP,
    OPT_SOME,
    OPT_BITS,
    OPT_BITS_OR,
    OPT_EQ,
    PRINT_OPT,
    TEXT_FROM_OPT,
    TEXT_FROM_UNION,
    DUPLICATE,
    RECORD_NEW,
    RECORD_EQ,
    LIST_EQ,
    RECORD_SET,
    RECORD_GET,
    PRINT_RECORD,
    TEXT_FROM_RECORD,
    CONVERSION_FAULT_TEXT,
    FAULT_RECORD_TEXT,
    FAULT_RECORD_MESSAGE,
    PRINT_TEXT,
    READ_LINE,
    READ_ALL,
    PRINT_BITS,
    TEXT_FROM_BITS,
    TEXT_CONCAT,
    TEXT_JOIN,
    TEXT_FROM_I64,
    TEXT_FROM_F64,
    TEXT_FROM_BOOL,
    TEXT_TUPLE_PREFIX,
    TEXT_DEBUG,
    TEXT_EQ,
    TEXT_CMP,
    TEXT_LEN,
    TEXT_BYTE_LEN,
    TEXT_ASCII,
    TEXT_PARSE_BOOL,
    TEXT_INDEX,
    ABORT_TEXT,
    ABORT_RECORD,
    TRAP,
    TRAP_TEXT,
    TRAP_RECORD,
    TRAP_FAULT,
    TRAP_CONVERSION,
    TRAP_CONVERSION_TEXT,
    TRAP_CONVERSION_FAULT,
    TRAP_CONVERSION_STATUS,
    TRAP_STORE,
    TRAP_FLOAT_STORE,
    FLOAT_STORE_MESSAGE,
    PARSE_INT,
    PARSE_U64,
    PARSE_F64,
    PARSE_STATUS,
    WIDE_BITS_GET_WORD,
    BITS_SMALL_TO_B32_LIST,
    BITS_WIDE_TO_B32_LIST,
    BITS_SMALL_FROM_B32_LIST,
    BITS_WIDE_FROM_B32_LIST,
    BITS_SMALL_TO_B8_LIST,
    BITS_WIDE_TO_B8_LIST,
    BITS_SMALL_FROM_B8_LIST,
    BITS_WIDE_FROM_B8_LIST,
    LIST_BITS_TO_B32_LIST,
    B32_LIST_TO_LIST_BITS,
    LIST_BITS_TO_B8_LIST,
    B8_LIST_TO_LIST_BITS,
    BITS_SMALL_FROM_HEX,
    BITS_WIDE_FROM_HEX,
    BITS_SMALL_TO_HEX,
    BITS_WIDE_TO_HEX,
    PAGES_ZERO,
    PAGES_CLONE,
    PAGES_EQ,
    PAGES_BITOP,
    PAGES_GET,
    PAGES_TO_W32_LIST,
    PAGES_FROM_W32_LIST,
    PAGES_TO_B32_LIST,
    PAGES_FROM_B32_LIST,
    PAGES_TO_B8_LIST,
    PAGES_FROM_B8_LIST,
    COMPLEX_NEW,
    COMPLEX_RE,
    COMPLEX_IM,
    COMPLEX_ABS,
    COMPLEX_UNARY,
    COMPLEX_BINARY,
    COMPLEX_CMP,
    COMPLEX_TO_TEXT,
    COMPLEX_FROM_BYTES,
    COMPLEX_TO_BYTES,
    COMPLEX_LIST_FROM_BYTES,
    COMPLEX_LIST_TO_BYTES,
    COMPLEX_LIST_REFORMAT,
    CONVERT_MESSAGE,
    LIST_COMPARE,
    SET_ALGEBRA,
    SET_SUBSET,
    MATH_F64,
    FLOAT_ATAN2,
    FLOAT_HYPOT,
    FLOAT_REM,
    LIST_ARG_EXTREMUM,
    APPROX_INT,
    APPROX_INF,
    LIST_TO_SET,
    LIST_RETAG,
    LIST_READ_SCALAR,
    SCALAR_BYTES,
    LIST_APPEND_ENCODED_BYTES,
    LIST_ENCODE_BYTES,
    INTERVAL_COMBINE,
    INTERVAL_QUERY,
    INTERVAL_RELATION,
    INTERVAL_MATERIALIZE,
    LIST_RANGE,
    TEXT_RANGE,
    LIST_REWIDTH,
    LIST_CONVERT_INTEGER,
    LIST_CONVERT_INF,
    LIST_CONVERT_FLOAT,
    TEXT_ENCODE,
    TEXT_PACK,
    LIST_DECODE,
    UNION_HAS_TAG,
    UNION_IS_STRUCT,
    UNION_IS_VARIANT,
    RECORD_IS_NAMED,
    SET_DISPLAY_TOKENS,
    CLI_HELP,
    CLI_ENTRY_RECORD,
    CLI_SUBCOMMAND_RECORD,
    CLI_DISPATCH,
    DEC_STORED,
    DEC_STORED_SCALED,
    DEC_INT,
    DEC_BINARY,
    LIST_SUM_DEC,
    LIST_SUM_INF,
    DEC_NEG,
    DEC_SQRT,
    DEC_COMPARE,
    DEC_FLOAT_COMPARE,
    DEC_STORE,
    DEC_STORE_WS,
    DEC_TEXT,
    DEC_TRAP_STORE,
    DEC_CELL,
    DEC_CELL_WS,
    INT_FLOAT_COMPARE,
    DEC_FROM_INT,
    DEC_FROM_INT_WS,
    DEC_FROM_FLOAT,
    DEC_FROM_FLOAT_WS,
    DEC_FROM_TEXT,
    DEC_FROM_TEXT_WS,
    DEC_TO_BITS_WS,
    DEC_FROM_BITS_WS,
    DEC_TO_FLOAT,
    DEC_TO_INT,
    DYN_BOX,
    DYN_LIST,
    DYN_MAP_CONVERT,
    DYN_LIST_CONVERT,
    DYN_MAP,
    DYN_RECORD_LIST,
    DYN_JSON_RECORD_LIST,
    DYN_JSON_RECORD_MAP,
    DYN_NESTED_SCALAR_LIST,
    DYN_LIST_INT_DEFAULT,
    DYN_MAP_INT_DEFAULT,
    DYN_JSON,
    DYN_BYTES,
    DYN_SCALAR_LIST,
    DYN_SCALAR_MAP,
    LIST_SCALAR_CONVERT,
    MAP_SCALAR_CONVERT,
    RATIONAL_NEW,
    RATIONAL_RETAIN,
    RATIONAL_RELEASE,
    RATIONAL_NUMERATOR,
    RATIONAL_DENOMINATOR,
    INF_INT,
    INF_RELEASE,
    INF_RETAIN,
    INF_FROM_FLOAT,
    INF_FROM_DEC,
    INF_WIDE,
    INF_DIGITS,
    INF_BINARY,
    INF_SHIFT,
    INF_FLOAT,
    INF_DEC_COMPARE,
    INF_FLOAT_COMPARE,
    INF_PACK,
    INF_NEGATIVE,
    TRAP_STORE_INF,
    INF_PARSE,
    INF_NEG,
    INF_COMPARE,
    INF_TEXT,
    INF_TO_BYTES,
    INF_FROM_BYTES,
    INF_TO_FLOAT,
    INF_TO_INT,
    INF_TO_U64,
    INF_BOX,
    INF_UNBOX,
    INS_PARSE,
    INS_FROM_EPOCH,
    INS_RETAG,
    INS_TEXT,
    INS_COMPARE,
    INS_EPOCH,
    INS_BOX,
    INS_UNBOX,
    FORMAT_INT,
    FORMAT_FLOAT,
    FORMAT_TEXT,
    FORMAT_DEC,
    FORMAT_INF,
    FORMAT_INS,
    SERMO_OPEN,
    SERMO_OPEN_HANDLER,
    SERMO_REGISTER_STATIC_ROUTE,
    SERMO_TEXT,
    SERMO_SET_HANDLER_REPLY,
    SERMO_SET_HANDLER_ERROR,
    SERMO_SET_HANDLER_PRODUCER,
    SERMO_SET_HANDLER_STACKLESS,
    SERMO_SET_OPENER_NIL,
    SERMO_SET_OPENER_I64,
    SERMO_SET_OPENER_VALOR,
    SERMO_SET_OPENER_BYTES,
    SERMO_MATERIALIZE_I64,
    SERMO_MATERIALIZE_INTEGER,
    SERMO_INTEGER_STATUS,
    SERMO_MATERIALIZE_I8,
    SERMO_MATERIALIZE_F64,
    SERMO_MATERIALIZE_TEXT,
    SERMO_MATERIALIZE_BYTES,
    SERMO_MATERIALIZE_INTS,
    SERMO_MATERIALIZE_STRS,
    SERMO_MATERIALIZE_LIST,
    SERMO_MATERIALIZE_VALOR,
    SERMO_FAULT_RECORD,
    SERMO_FAULT_MESSAGE,
    SERMO_DRAIN,
    ASYNC_TIMER_DRAIN,
    SERMO_FAILED,
    SERMO_SEND,
    SERMO_RECEIVE,
    SERMO_ROUTE,
    SERMO_ID,
    SERMO_FLUSH,
    SERMO_FINISH,
    SERMO_CLOSE,
    SERMO_RELEASE,
    SERMO_CLOSE_FAILED,
    SERMO_CLOSE_ERROR,
    SERMO_FAULT_KIND,
    SERMO_FAULT_PATH,
    PRODUCER_START,
    PRODUCER_START_STACKLESS,
    PRODUCER_NEXT,
    PRODUCER_YIELD,
    PRODUCER_FAIL,
    PRODUCER_FINISH,
    // The host-tensor surface the runtime archive exports for the object
    // route (the JIT bridge serves the same names from the embedder's table).
    device::TENSOR_CREATE,
    device::TENSOR_GET,
    device::TENSOR_GET_COORDS,
    device::TENSOR_F64_LOOP_BASE,
    device::TENSOR_INDEX,
    device::TENSOR_INDEX_UNCHECKED,
    device::TENSOR_UNBACKED_SEED,
    device::TENSOR_GET_OPT,
    device::TENSOR_SET,
    device::TENSOR_SET_COORDS,
    device::TENSOR_TRY_ADD_F64_COORDS,
    device::TENSOR_SET_INDEX_UNCHECKED,
    device::TENSOR_TRANSPOSE,
    device::TENSOR_COPY_INTO,
    device::TENSOR_SLICE_VIEW_COPY_INTO,
    device::TENSOR_RESHAPE,
    device::TENSOR_EXPAND,
    device::TENSOR_SHIFT,
    device::TENSOR_LIMES_BUILTIN,
    device::TENSOR_MATERIALIZE,
    device::SPARSE_NONZERO_COUNT,
    device::TENSOR_RANK,
    device::TENSOR_SLICE_ND,
    device::TENSOR_SLICE,
    device::TENSOR_WHOLE_EQ,
    device::TENSOR_SELECT,
    device::TENSOR_ARITHMETIC,
    device::TENSOR_METHOD,
    device::TENSOR_SUM,
    device::TENSOR_MEAN,
    device::TENSOR_EXTREMUM,
    device::TENSOR_EMPTY,
    device::TENSOR_EXTENT,
    device::TENSOR_LENGTH,
    device::TENSOR_SHAPE,
    device::TENSOR_FLATTEN,
    device::TENSOR_TO_BYTES,
    device::TENSOR_TO_PACKED_BYTES,
    device::TENSOR_FROM_FLAT,
    device::TENSOR_FLAT_FAILURE,
    device::TENSOR_VALIDATE_COMPACT_FIELD,
    device::COMPACT_FIELD_FAILURE,
    device::TENSOR_VALIDATE_MASKED_FIELD,
    device::MASKED_FIELD_FAILURE,
    device::TENSOR_NARROW_CHECKED,
    device::TENSOR_NARROW_FAILURE,
    device::TENSOR_STORE,
    device::TENSOR_FROM_BYTES,
    device::TENSOR_FROM_PACKED_BYTES,
    device::BYTE_VIEW_TENSOR,
    device::BYTE_LIST_TENSOR,
    device::TENSOR_FILL,
    device::TENSOR_FILL_ROW,
    device::TENSOR_DUPLICATE,
    device::TENSOR_CREATE_LANES,
    device::TENSOR_SHAPE_CHECK,
    device::TENSOR_SHAPE_SIZE,
    device::TENSOR_LIFT,
    device::TENSOR_SHAPED_COMPARE,
    device::TENSOR_MAP,
    device::TENSOR_MAP2,
    device::TENSOR_LDEXP_SCALAR,
    device::TENSOR_LDEXP_TENSOR,
    device::TENSOR_FMA,
    device::TENSOR_MATMUL,
    device::TENSOR_SCALED_CONTRACTION,
    device::TENSOR_ROUTED_CONTRACTION,
    device::TENSOR_ROWS,
    device::TENSOR_TOPK,
    device::PACKED_TENSOR_CREATE,
    device::PACKED_TENSOR_GET,
    device::PACKED_TENSOR_INDEX,
    device::PACKED_TENSOR_SET,
    device::PACKED_TENSOR_SET_INDEX,
    device::PACKED_TENSOR_FROM_FLAT,
    device::PACKED_TENSOR_FLATTEN,
    device::PACKED_TENSOR_FROM_WORDS,
    device::PACKED_TENSOR_TO_WORDS,
    device::PACKED_TENSOR_FROM_BYTES,
    device::PACKED_TENSOR_FROM_PACKED_BYTES,
    device::PACKED_TENSOR_TO_BYTES,
    device::PACKED_TENSOR_RESHAPE,
    device::PACKED_TENSOR_SLICE,
    device::PACKED_TENSOR_SLICE_ND,
    device::PACKED_TENSOR_TRANSPOSE,
    device::FRAME_ENTER,
    device::FRAME_LEAVE,
    device::TENSOR_PIN,
    device::DEVICE_FLUSH,
    device::DEVICE_FINISH,
    LIST_NEW_WIDE,
    LIST_PUSH_WIDE,
    LIST_SET_WIDE,
    MAP_NEW_WIDE,
    MAP_SET_WIDE,
    OPT_SOME_WIDE,
    RECORD_NEW_WIDE,
    RECORD_SET_WIDE,
    WIDE_LIMBS_BOX,
    WIDE_LIMBS_COPY,
    WIDE_LIMBS_FROM_I64,
    WIDE_LIMBS_FROM_U64,
    WIDE_LIMBS_FROM_I128,
    WIDE_LIMBS_FROM_DEC,
    WIDE_LIMBS_FROM_INF,
    WIDE_LIMBS_TO_INF,
    WIDE_LIMBS_BINOP,
    WIDE_LIMBS_UNOP,
    WIDE_BITS_BINOP,
    WIDE_BITS_NOT,
    WIDE_BITS_SHIFT,
    WIDE_LIMBS_REINTERPRET,
    WIDE_LIMBS_STORE,
    WIDE_LIMBS_TO_NARROW_STORE,
    WIDE_LIMBS_INDEX,
    WIDE_LIMBS_CMP,
    WIDE_LIMBS_TEXT,
    WIDE_LIMBS_TO_FLOAT,
    WIDE_LIMBS_FROM_FLOAT,
    WIDE_LIMBS_PARSE,
    WIDE_LIMBS_CMP_FLOAT,
    WIDE_LIMBS_FORMAT,
];

/// New empty list with pre-reserved item capacity and list-owned wide storage: `(item_cap, wide_words) -> list`.
pub const LIST_NEW_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_new_wide",
    params: &[I64, I64],
    ret: Some(I64),
};
/// Append one fixed-width wide value into a list's own wide storage: `(list, tag, src, bits)`.
pub const LIST_PUSH_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_push_wide",
    params: &[I64, I32, I64, I32],
    ret: None,
};
/// Overwrite a wide value in a list in place (zero allocation when slot already owns wide storage): `(list, index, tag, src, bits)`.
pub const LIST_SET_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_list_set_wide",
    params: &[I64, I64, I32, I64, I32],
    ret: None,
};
/// New empty map/set/ledger with pre-reserved entry capacity and map-owned wide storage: `(set_flag, entry_cap, wide_words) -> map`.
pub const MAP_NEW_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_new_wide",
    params: &[I32, I64, I64],
    ret: Some(I64),
};
/// Insert or overwrite a map/set/ledger entry whose key (`key_bits > 0`) and/or value (`val_bits > 0`) is wide: `(map, key_tag, key, key_bits, val_tag, val, val_bits)`.
pub const MAP_SET_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_map_set_wide",
    params: &[I64, I32, I64, I32, I32, I64, I32],
    ret: None,
};
/// Box a present optional or union payload carrying a fixed-width wide value directly inside one optional-owned allocation: `(tag, src, bits) -> present`.
pub const OPT_SOME_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_opt_some_wide",
    params: &[I32, I64, I32],
    ret: Some(Ptr),
};
/// New empty record with pre-reserved field capacity and record-owned wide storage: `(name, variant, field_cap, wide_words) -> record`.
pub const RECORD_NEW_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_record_new_wide",
    params: &[Ptr, I32, I64, I64],
    ret: Some(I64),
};
/// Store or overwrite a wide field directly in a record's own wide storage: `(record, index, field, tag, src, bits)`.
pub const RECORD_SET_WIDE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_record_set_wide",
    params: &[I64, I64, Ptr, I32, I64, I32],
    ret: None,
};
/// Box a stack-carried wide value into the arena at an escape boundary: `(src) -> handle`.
pub const WIDE_LIMBS_BOX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_box",
    params: &[I64],
    ret: Some(I64),
};
/// Copy a fixed-width wide value into a destination stack slot: `(dst, src, dst_bits)`.
pub const WIDE_LIMBS_COPY: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_copy",
    params: &[Ptr, I64, I32],
    ret: None,
};
/// Construct a wide-limbs value from a signed `i64` into stack slot `out`: `(out, value, bits, signed, is_bits)`.
pub const WIDE_LIMBS_FROM_I64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_from_i64",
    params: &[Ptr, I64, I32, I32, I32],
    ret: None,
};
/// Construct a wide-limbs value from an unsigned `u64` into stack slot `out`: `(out, value, bits, signed, is_bits)`.
pub const WIDE_LIMBS_FROM_U64: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_from_u64",
    params: &[Ptr, I64, I32, I32, I32],
    ret: None,
};
/// Construct a wide-limbs value from a signed 128-bit pair into stack slot `out`: `(out, lo, hi, bits, signed, is_bits)`.
pub const WIDE_LIMBS_FROM_I128: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_from_i128",
    params: &[Ptr, I64, I64, I32, I32, I32],
    ret: None,
};
/// Construct a wide-limbs value from decimal digits into stack slot `out`: `(out, ptr, len, bits, signed, is_bits)`.
pub const WIDE_LIMBS_FROM_DEC: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_from_dec",
    params: &[Ptr, Ptr, I64, I32, I32, I32],
    ret: None,
};
/// Convert an `inf` handle into a wide-limbs integer in stack slot `out` under policy: `(out, inf, bits, signed, policy, trap_ptr, trap_len)`.
pub const WIDE_LIMBS_FROM_INF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_from_inf",
    params: &[Ptr, I64, I32, I32, I32, Ptr, I64],
    ret: None,
};
/// Convert a wide-limbs value into an `inf` handle: `(handle) -> inf`.
pub const WIDE_LIMBS_TO_INF: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_to_inf",
    params: &[I64],
    ret: Some(I64),
};
/// Exact integer binary op on wide-limbs values into stack slot `out`: `(out, op, lhs, rhs, dst_bits, dst_signed)`.
pub const WIDE_LIMBS_BINOP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_binop",
    params: &[Ptr, I32, I64, I64, I32, I32],
    ret: None,
};
/// Exact integer unary op on a wide-limbs value into stack slot `out`: `(out, op, operand, dst_bits, dst_signed)`.
pub const WIDE_LIMBS_UNOP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_unop",
    params: &[Ptr, I32, I64, I32, I32],
    ret: None,
};
/// Masked bitwise binary op on wide `bits[W]` values into stack slot `out`: `(out, op, lhs, rhs, bits)`.
pub const WIDE_BITS_BINOP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_bits_binop",
    params: &[Ptr, I32, I64, I64, I32],
    ret: None,
};
/// Masked bitwise complement on a wide `bits[W]` value into stack slot `out`: `(out, operand, bits)`.
pub const WIDE_BITS_NOT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_bits_not",
    params: &[Ptr, I64, I32],
    ret: None,
};
/// Masked logical shift on a wide `bits[W]` value into stack slot `out`: `(out, op, operand, count_lo, count_hi, bits)`.
pub const WIDE_BITS_SHIFT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_bits_shift",
    params: &[Ptr, I32, I64, I64, I64, I32],
    ret: None,
};
/// Reinterpret fixed-width bits into stack slot `out`: `(out, operand, dst_bits, dst_signed, dst_is_bits)`.
pub const WIDE_LIMBS_REINTERPRET: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_reinterpret",
    params: &[Ptr, I64, I32, I32, I32],
    ret: None,
};
/// Checked/wrapping/saturating store into a wide destination stack slot `out`: `(out, operand, dst_bits, dst_signed, policy, trap_ptr, trap_len)`.
pub const WIDE_LIMBS_STORE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_store",
    params: &[Ptr, I64, I32, I32, I32, Ptr, I64],
    ret: None,
};
/// Checked/wrapping/saturating store from a wide value into `<= 64`-bit bounds `[lo, hi]`: returns low half (`WIDE_HI` carries high half).
pub const WIDE_LIMBS_TO_NARROW_STORE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_to_narrow_store",
    params: &[I64, I64, I64, I64, I64, I32, Ptr, I64],
    ret: Some(I64),
};
/// Checked wide list index conversion, with a caller-owned result and per-call status.
pub const WIDE_LIMBS_INDEX: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_index",
    params: &[I64, Ptr],
    ret: Some(I32),
};
/// Compare two wide-limbs values: `(lhs, rhs) -> -1 | 0 | 1`.
pub const WIDE_LIMBS_CMP: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_cmp",
    params: &[I64, I64],
    ret: Some(I32),
};
/// Render a wide-limbs value to arena text: `(handle) -> text`.
pub const WIDE_LIMBS_TEXT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_text",
    params: &[I64],
    ret: Some(I64),
};
/// Convert a wide-limbs integer to float: `(handle, narrow) -> f64`.
pub const WIDE_LIMBS_TO_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_to_float",
    params: &[I64, I32],
    ret: Some(F64),
};
/// Convert a float to a wide-limbs integer in stack slot `out`: `(out, value, mode, dst_bits, dst_signed)`.
pub const WIDE_LIMBS_FROM_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_from_float",
    params: &[Ptr, F64, I32, I32, I32],
    ret: None,
};
/// Parse text into a wide-limbs integer in stack slot `out`: `(out, text, radix, dst_bits, dst_signed)`.
pub const WIDE_LIMBS_PARSE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_parse",
    params: &[Ptr, I64, I32, I32, I32],
    ret: None,
};
/// Compare a wide-limbs integer against a binary64 float: `(handle, value) -> -1 | 0 | 1 | 2`.
pub const WIDE_LIMBS_CMP_FLOAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_cmp_float",
    params: &[I64, F64],
    ret: Some(I32),
};
/// Format a wide-limbs integer with a validated format spec: `(handle, spec) -> text`.
pub const WIDE_LIMBS_FORMAT: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_wide_limbs_format",
    params: &[I64, I64],
    ret: Some(I64),
};

#[cfg(test)]
#[path = "abi_char_classification_test.rs"]
mod char_classification_tests;

#[cfg(test)]
#[path = "abi_collects_test.rs"]
mod collects_tests;
