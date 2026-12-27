//! Bounded BFAB v1 binary container and S-expression token-stream codec.
//!
//! Implements the experimental, opt-in BFAB v1 format specified in `docs/design/bfab-v1-spec.md`:
//!
//! * A fixed 56-byte little-endian container header authenticated by `header_toc_sha256`.
//! * A strictly sorted 72-byte-per-entry Table of Contents (`TOC`) with independent tier schema
//!   versions and per-section SHA-256 payload digests.
//! * Self-contained per-section interned UTF-8 string/symbol tables using deterministic Group 1 /
//!   Group 2 ordering.
//! * A packed, byte-aligned, varint-backed, arity-prefixed token stream preserving exact
//!   [`Sexp`] atom kinds and IEEE-754 binary64 bit patterns, plus distinguishing bare symbols from
//!   bar-quoted symbols via [`BfabValue`].
//! * Optional section-level `ITEM_INDEX` for direct seek to depth-1 and depth-2 subtrees.
//! * Hard pre-allocation bounds ([`BfabLimits`]) and deterministic refusal ordering
//!   ([`BfabErrorKind`]).
//!
//! This module owns generic binary container framing and S-expression encoding only. It does not
//! validate IR tier schemas (such as HIR/MIR/LIR) or change `.fab` text signing rules; callers
//! enforcing text v1 signing invariants must call [`guard_text_signing_v1`].
//!
//! All multi-byte reads decode unaligned little-endian bytes (`from_le_bytes`), because sections
//! are tightly packed with zero alignment padding. Decoding and encoding are strictly iterative
//! and never recurse on input nesting depth.

use std::fmt;

use crate::sexp::{MAX_DEPTH, Sexp, bare_symbol};
use handroll::sha256::{Sha256, sha256};
use handroll::{FxHashMap, FxHashSet};

/// Exact ASCII container header magic (`42 46 41 42`).
pub const MAGIC: &[u8; 4] = b"BFAB";
/// BFAB container format version implemented by this module.
pub const FORMAT_VERSION: u16 = 1;
/// Fixed size in bytes of the BFAB v1 container header.
pub const HEADER_SIZE: usize = 56;
/// Fixed size in bytes of each TOC entry.
pub const TOC_ENTRY_SIZE: usize = 72;
/// TOC `encoding_flags` bit indicating the optional `ITEM_INDEX` trailer is present.
pub const SECTION_FLAG_ITEM_INDEX: u32 = 0x0000_0001;

/// Default maximum container byte length (256 MiB).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 268_435_456;
/// Default maximum number of sections in a container.
pub const DEFAULT_MAX_SECTIONS: u32 = 64;
/// Default maximum number of interned strings per section (4M).
pub const DEFAULT_MAX_STRINGS: u32 = 4_194_304;
/// Default maximum UTF-8 arena byte length per section (128 MiB).
pub const DEFAULT_MAX_STRING_BYTES: u32 = 134_217_728;
/// Default maximum list arity (1M).
pub const DEFAULT_MAX_LIST_ARITY: u64 = 1_048_576;
/// Default maximum list nesting depth, matching [`crate::sexp::MAX_DEPTH`].
pub const DEFAULT_MAX_DEPTH: usize = MAX_DEPTH;
/// Default maximum number of decoded nodes per section (32M).
pub const DEFAULT_MAX_NODES: u64 = 33_554_432;

const SECTION_HEADER_SIZE: usize = 16;
const MIN_SECTION_BYTES: usize = 20;

// Opcodes (all 256 byte values assigned per spec section 6.2).
const OP_LIST_SMALL_MAX: u8 = 0x1F;
const OP_UINT_SMALL_BASE: u8 = 0x20;
const OP_UINT_SMALL_MAX: u8 = 0x2F;
const OP_UINT14_BASE: u8 = 0x30;
const OP_UINT14_MAX: u8 = 0x6F;
const OP_SYM_INLINE_BASE: u8 = 0x70;
const OP_SYM_INLINE_MAX: u8 = 0xEF;
const OP_LIST_VARINT: u8 = 0xF0;
const OP_SYM_VARINT: u8 = 0xF1;
const OP_QUOTED_SYM: u8 = 0xF2;
const OP_STR: u8 = 0xF3;
const OP_UINT_VARINT: u8 = 0xF4;
const OP_INT_VARINT: u8 = 0xF5;
const OP_FLOAT64: u8 = 0xF6;
const OP_BOOL_FALSE: u8 = 0xF7;
const OP_BOOL_TRUE: u8 = 0xF8;
const OP_SHORT_BOOL_FALSE: u8 = 0xF9;
const OP_SHORT_BOOL_TRUE: u8 = 0xFA;
const OP_NIL: u8 = 0xFB;

const UINT_SMALL_MAX: u64 = 15;
const UINT14_MAX: u64 = 16_383;
const SYM_INLINE_MAX: u32 = 127;

/// Pre-allocation resource bounds enforced before allocating proportional to untrusted input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BfabLimits {
    /// Maximum allowed total container length in bytes.
    pub max_file_bytes: u64,
    /// Maximum allowed TOC section count.
    pub max_sections: u32,
    /// Maximum allowed unique interned strings per section.
    pub max_strings: u32,
    /// Maximum allowed UTF-8 string arena length in bytes per section.
    pub max_string_bytes: u32,
    /// Maximum allowed child count for any single list.
    pub max_list_arity: u64,
    /// Maximum allowed list nesting depth (`1024` nested lists around an atom are accepted).
    pub max_depth: usize,
    /// Maximum allowed total nodes (lists and atoms) decoded per section.
    pub max_nodes: u64,
}

impl Default for BfabLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_sections: DEFAULT_MAX_SECTIONS,
            max_strings: DEFAULT_MAX_STRINGS,
            max_string_bytes: DEFAULT_MAX_STRING_BYTES,
            max_list_arity: DEFAULT_MAX_LIST_ARITY,
            max_depth: DEFAULT_MAX_DEPTH,
            max_nodes: DEFAULT_MAX_NODES,
        }
    }
}

/// Deterministic error categories matching spec section 8.1 and the H2 golden-vector manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BfabErrorKind {
    /// Header bytes `0..4` are not `b"BFAB"`.
    BadMagic,
    /// Header `format_version` is not `1`.
    UnsupportedFormatVersion,
    /// Non-zero reserved bit in header `flags` or TOC `encoding_flags`.
    UnsupportedFlags,
    /// Non-zero header `reserved`, zero `section_count`, malformed name/padding, or unexpected
    /// `item_index_count` when `SECTION_FLAG_ITEM_INDEX` is clear.
    InvalidHeader,
    /// Input ended before header, `file_length`, TOC, section body, varint, `Float64`, or open list.
    TruncatedInput,
    /// Bytes past `file_length`, gap between sections, extra bytes after section end, or extra
    /// tokens after the root value.
    TrailingBytes,
    /// `header_toc_sha256` or section `payload_sha256` digest mismatch.
    ChecksumMismatch,
    /// Two TOC entries share the same section name.
    DuplicateSection,
    /// TOC entries are not in strictly ascending raw ASCII/UTF-8 byte order.
    UnsortedToc,
    /// Two section byte ranges overlap.
    OverlappingSections,
    /// Section offset precedes `toc_end`, overflows `u64`, or exceeds `file_length`.
    OutOfBoundsOffset,
    /// Input exceeds a configured [`BfabLimits`] ceiling.
    LimitExceeded,
    /// `str_offsets[0] != 0`, non-monotonic offsets, or `str_offsets[S] != string_bytes_len`.
    InvalidStringTable,
    /// A string-table entry slice is not valid strict RFC 3629 UTF-8.
    InvalidUtf8,
    /// Token references a string index `>= string_count`.
    StringIndexOutOfBounds,
    /// ULEB128 overflows `u64` (or `u32` for string indices) or SLEB128 overflows `i128`.
    IntegerOverflow,
    /// Overlong ULEB128 or SLEB128 encoding.
    NonCanonicalVarint,
    /// Reserved opcode byte `0xFC..=0xFF`.
    InvalidOpcode,
    /// Sum of pending open-list children exceeds remaining token-stream bytes.
    ChildBoundsExceeded,
    /// Entering a list when `open_lists == limits.max_depth`.
    ExcessiveDepth,
    /// `ITEM_INDEX` offset out of range, non-increasing, missing, or mismatched with depth-1/2 starts.
    InvalidItemIndex,
    /// Signing/envelope-layer refusal when attempting to sign BFAB bytes under text v1.
    SignedBinaryForbidden,
}

impl BfabErrorKind {
    /// Wire / manifest string name matching spec section 8.1.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BadMagic => "bad_magic",
            Self::UnsupportedFormatVersion => "unsupported_format_version",
            Self::UnsupportedFlags => "unsupported_flags",
            Self::InvalidHeader => "invalid_header",
            Self::TruncatedInput => "truncated_input",
            Self::TrailingBytes => "trailing_bytes",
            Self::ChecksumMismatch => "checksum_mismatch",
            Self::DuplicateSection => "duplicate_section",
            Self::UnsortedToc => "unsorted_toc",
            Self::OverlappingSections => "overlapping_sections",
            Self::OutOfBoundsOffset => "out_of_bounds_offset",
            Self::LimitExceeded => "limit_exceeded",
            Self::InvalidStringTable => "invalid_string_table",
            Self::InvalidUtf8 => "invalid_utf8",
            Self::StringIndexOutOfBounds => "string_index_out_of_bounds",
            Self::IntegerOverflow => "integer_overflow",
            Self::NonCanonicalVarint => "non_canonical_varint",
            Self::InvalidOpcode => "invalid_opcode",
            Self::ChildBoundsExceeded => "child_bounds_exceeded",
            Self::ExcessiveDepth => "excessive_depth",
            Self::InvalidItemIndex => "invalid_item_index",
            Self::SignedBinaryForbidden => "signed_binary_forbidden",
        }
    }
}

/// Structured BFAB v1 encode, decode, or signing-guard failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BfabError {
    /// Normative error category.
    pub kind: BfabErrorKind,
    /// Human-readable detail for diagnostics and tests.
    pub message: String,
}

impl BfabError {
    fn new(kind: BfabErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for BfabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.as_str(), self.message)
    }
}

impl std::error::Error for BfabError {}

/// Lossless BFAB v1 value model preserving exact atom kinds, integer widths, float bits, and
/// bare vs bar-quoted symbol identity (spec section 6.1).
///
/// `Float64` stores raw IEEE-754 binary64 bits so `PartialEq`/`Eq` compare `+0.0` vs `-0.0` and
/// NaN payloads bit-for-bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BfabValue {
    /// Ordered sequence of child values.
    List(Vec<Self>),
    /// Bare (unquoted) symbol.
    Symbol(String),
    /// Bar-quoted symbol (`|...|`).
    QuotedSym(String),
    /// Pre-decoded UTF-8 double-quoted string.
    Str(String),
    /// Exact unsigned integer (`0..=u64::MAX`).
    Uint(u64),
    /// Exact signed integer (`i128::MIN..=i128::MAX`).
    Int(i128),
    /// Exact IEEE-754 binary64 bit pattern.
    Float64(u64),
    /// Long boolean (`#true` / `#false`).
    Bool(bool),
    /// Short boolean (`#t` / `#f`).
    ShortBool(bool),
    /// Singleton `#nil`.
    Nil,
}

impl BfabValue {
    /// Convert a [`Sexp`] tree into a [`BfabValue`] tree, using [`crate::sexp::bare_symbol`] to
    /// distinguish bare symbols from bar-quoted symbols.
    pub fn from_sexp(sexp: &Sexp) -> Self {
        let mut stack: Vec<(&Sexp, bool)> = vec![(sexp, false)];
        let mut built: Vec<Self> = Vec::new();
        while let Some((node, visited)) = stack.pop() {
            match node {
                Sexp::List(items) if !visited => {
                    stack.push((node, true));
                    for item in items.iter().rev() {
                        stack.push((item, false));
                    }
                }
                Sexp::List(items) => {
                    let start = built.len().saturating_sub(items.len());
                    let children = built.split_off(start);
                    built.push(Self::List(children));
                }
                Sexp::Symbol(text) => {
                    if bare_symbol(text) {
                        built.push(Self::Symbol(text.clone()));
                    } else {
                        built.push(Self::QuotedSym(text.clone()));
                    }
                }
                Sexp::Str(text) => built.push(Self::Str(text.clone())),
                Sexp::Uint(value) => built.push(Self::Uint(*value)),
                Sexp::Int(value) => built.push(Self::Int(*value)),
                Sexp::Float(value) => built.push(Self::Float64(value.to_bits())),
                Sexp::Bool(value) => built.push(Self::Bool(*value)),
                Sexp::ShortBool(value) => built.push(Self::ShortBool(*value)),
                Sexp::Nil => built.push(Self::Nil),
            }
        }
        built.pop().unwrap_or(Self::Nil)
    }

    /// Convert this [`BfabValue`] tree into a [`Sexp`] tree iteratively.
    pub fn to_sexp(self) -> Sexp {
        enum Task {
            Visit(BfabValue),
            FinishList(usize),
        }
        let mut stack = vec![Task::Visit(self)];
        let mut built: Vec<Sexp> = Vec::new();
        while let Some(task) = stack.pop() {
            match task {
                Task::FinishList(arity) => {
                    let start = built.len().saturating_sub(arity);
                    let children = built.split_off(start);
                    built.push(Sexp::List(children));
                }
                Task::Visit(value) => match value {
                    Self::List(items) => {
                        stack.push(Task::FinishList(items.len()));
                        for item in items.into_iter().rev() {
                            stack.push(Task::Visit(item));
                        }
                    }
                    Self::Symbol(text) | Self::QuotedSym(text) => built.push(Sexp::Symbol(text)),
                    Self::Str(text) => built.push(Sexp::Str(text)),
                    Self::Uint(value) => built.push(Sexp::Uint(value)),
                    Self::Int(value) => built.push(Sexp::Int(value)),
                    Self::Float64(bits) => built.push(Sexp::Float(f64::from_bits(bits))),
                    Self::Bool(value) => built.push(Sexp::Bool(value)),
                    Self::ShortBool(value) => built.push(Sexp::ShortBool(value)),
                    Self::Nil => built.push(Sexp::Nil),
                },
            }
        }
        built.pop().unwrap_or(Sexp::Nil)
    }
}

/// Section specification for encoding a [`BfabValue`] tree.
#[derive(Debug, Clone, Copy)]
pub struct SectionSpec<'a> {
    /// Section name matching `^[a-z][a-z0-9._-]{0,14}$`.
    pub name: &'a str,
    /// Independent IR tier schema version (for example `168` for HIR, `1` for LIR).
    pub tier_schema_version: u32,
    /// Whether to emit the optional `ITEM_INDEX` trailer and set `SECTION_FLAG_ITEM_INDEX`.
    pub include_item_index: bool,
    /// Root value encoded in this section.
    pub root: &'a BfabValue,
}

/// Section specification for encoding a [`Sexp`] tree directly without intermediate conversion.
#[derive(Debug, Clone, Copy)]
pub struct SexpSectionSpec<'a> {
    /// Section name matching `^[a-z][a-z0-9._-]{0,14}$`.
    pub name: &'a str,
    /// Independent IR tier schema version (for example `168` for HIR, `1` for LIR).
    pub tier_schema_version: u32,
    /// Whether to emit the optional `ITEM_INDEX` trailer and set `SECTION_FLAG_ITEM_INDEX`.
    pub include_item_index: bool,
    /// Root S-expression encoded in this section.
    pub root: &'a Sexp,
}

/// Decoded Table of Contents entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TocEntry {
    /// Validated ASCII section name.
    pub name: String,
    /// IR tier schema version.
    pub tier_schema_version: u32,
    /// Section encoding flags (`SECTION_FLAG_ITEM_INDEX` is the only valid bit in v1).
    pub encoding_flags: u32,
    /// Byte offset of section payload from start of container.
    pub byte_offset: u64,
    /// Exact byte length of section payload.
    pub byte_len: u64,
    /// Expected SHA-256 digest of the section payload bytes.
    pub payload_sha256: [u8; 32],
}

/// One validated, decoded section payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSection<T> {
    /// Matching TOC entry metadata.
    pub entry: TocEntry,
    /// Per-section interned UTF-8 string/symbol table.
    pub strings: Vec<String>,
    /// Optional depth-1 and depth-2 token-stream byte offsets (empty when absent).
    pub item_index: Vec<u32>,
    /// Decoded root value.
    pub root: T,
}

/// A fully validated, decoded BFAB v1 container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedContainer<T> {
    /// Container format version (always `1` for valid v1 input).
    pub format_version: u16,
    /// Sections in strictly ascending TOC name order.
    pub sections: Vec<DecodedSection<T>>,
}

/// Signing/envelope-layer guard prohibiting text v1 `+++ signature` over BFAB bytes (spec §8.2).
///
/// # Errors
///
/// Returns [`BfabErrorKind::SignedBinaryForbidden`] when `data` begins with `b"BFAB"`.
pub fn guard_text_signing_v1(data: &[u8]) -> Result<(), BfabError> {
    if data.starts_with(MAGIC) {
        return Err(BfabError::new(
            BfabErrorKind::SignedBinaryForbidden,
            "BFAB binary bytes must not be signed under text v1",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal zero-overhead abstractions over BfabValue and Sexp
// ---------------------------------------------------------------------------

enum NodeView<'a, T> {
    List(&'a [T]),
    Symbol(&'a str),
    QuotedSym(&'a str),
    Str(&'a str),
    Uint(u64),
    Int(i128),
    Float64(u64),
    Bool(bool),
    ShortBool(bool),
    Nil,
}

trait BfabNode: Sized {
    fn view(&self) -> NodeView<'_, Self>;
}

impl BfabNode for BfabValue {
    fn view(&self) -> NodeView<'_, Self> {
        match self {
            Self::List(items) => NodeView::List(items),
            Self::Symbol(text) => NodeView::Symbol(text),
            Self::QuotedSym(text) => NodeView::QuotedSym(text),
            Self::Str(text) => NodeView::Str(text),
            Self::Uint(value) => NodeView::Uint(*value),
            Self::Int(value) => NodeView::Int(*value),
            Self::Float64(bits) => NodeView::Float64(*bits),
            Self::Bool(value) => NodeView::Bool(*value),
            Self::ShortBool(value) => NodeView::ShortBool(*value),
            Self::Nil => NodeView::Nil,
        }
    }
}

impl BfabNode for Sexp {
    fn view(&self) -> NodeView<'_, Self> {
        match self {
            Self::List(items) => NodeView::List(items),
            Self::Symbol(text) => {
                if bare_symbol(text) {
                    NodeView::Symbol(text)
                } else {
                    NodeView::QuotedSym(text)
                }
            }
            Self::Str(text) => NodeView::Str(text),
            Self::Uint(value) => NodeView::Uint(*value),
            Self::Int(value) => NodeView::Int(*value),
            Self::Float(value) => NodeView::Float64(value.to_bits()),
            Self::Bool(value) => NodeView::Bool(*value),
            Self::ShortBool(value) => NodeView::ShortBool(*value),
            Self::Nil => NodeView::Nil,
        }
    }
}

trait BfabBuilder: Sized {
    fn list(items: Vec<Self>) -> Self;
    fn symbol(text: String) -> Self;
    fn quoted_sym(text: String) -> Self;
    fn string(text: String) -> Self;
    fn uint(value: u64) -> Self;
    fn int(value: i128) -> Self;
    fn float64(bits: u64) -> Self;
    fn bool_atom(value: bool) -> Self;
    fn short_bool(value: bool) -> Self;
    fn nil() -> Self;
}

impl BfabBuilder for BfabValue {
    fn list(items: Vec<Self>) -> Self {
        Self::List(items)
    }
    fn symbol(text: String) -> Self {
        Self::Symbol(text)
    }
    fn quoted_sym(text: String) -> Self {
        Self::QuotedSym(text)
    }
    fn string(text: String) -> Self {
        Self::Str(text)
    }
    fn uint(value: u64) -> Self {
        Self::Uint(value)
    }
    fn int(value: i128) -> Self {
        Self::Int(value)
    }
    fn float64(bits: u64) -> Self {
        Self::Float64(bits)
    }
    fn bool_atom(value: bool) -> Self {
        Self::Bool(value)
    }
    fn short_bool(value: bool) -> Self {
        Self::ShortBool(value)
    }
    fn nil() -> Self {
        Self::Nil
    }
}

impl BfabBuilder for Sexp {
    fn list(items: Vec<Self>) -> Self {
        Self::List(items)
    }
    fn symbol(text: String) -> Self {
        Self::Symbol(text)
    }
    fn quoted_sym(text: String) -> Self {
        Self::Symbol(text)
    }
    fn string(text: String) -> Self {
        Self::Str(text)
    }
    fn uint(value: u64) -> Self {
        Self::Uint(value)
    }
    fn int(value: i128) -> Self {
        Self::Int(value)
    }
    fn float64(bits: u64) -> Self {
        Self::Float(f64::from_bits(bits))
    }
    fn bool_atom(value: bool) -> Self {
        Self::Bool(value)
    }
    fn short_bool(value: bool) -> Self {
        Self::ShortBool(value)
    }
    fn nil() -> Self {
        Self::Nil
    }
}

// ---------------------------------------------------------------------------
// Unaligned little-endian integer helpers & section-name validation
// ---------------------------------------------------------------------------

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let arr: [u8; 2] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn is_valid_section_name(bytes: &[u8]) -> bool {
    let Some((&first, rest)) = bytes.split_first() else {
        return false;
    };
    if bytes.len() > 15 || !first.is_ascii_lowercase() {
        return false;
    }
    rest.iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
}

fn header_toc_digest(header_prefix_24: &[u8], toc_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(header_prefix_24);
    hasher.update(toc_bytes);
    hasher.finalize()
}

// ---------------------------------------------------------------------------
// Strict LEB128 varint codecs (spec section 6.4)
// ---------------------------------------------------------------------------

fn encode_uleb128(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = value.to_le_bytes()[0] & 0x7F;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn decode_uleb128(buf: &[u8], pos: &mut usize) -> Result<u64, BfabError> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    for index in 1..=10_u8 {
        let Some(&byte) = buf.get(*pos) else {
            return Err(BfabError::new(
                BfabErrorKind::TruncatedInput,
                "EOF inside ULEB128",
            ));
        };
        *pos += 1;
        if index == 10 {
            return match byte {
                0x01 => Ok(result | (1_u64 << 63)),
                0x00 => Err(BfabError::new(
                    BfabErrorKind::NonCanonicalVarint,
                    "overlong 10-byte ULEB128",
                )),
                _ => Err(BfabError::new(
                    BfabErrorKind::IntegerOverflow,
                    "ULEB128 overflows u64",
                )),
            };
        }
        result |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            if index > 1 && byte == 0x00 {
                return Err(BfabError::new(
                    BfabErrorKind::NonCanonicalVarint,
                    "redundant trailing zero in ULEB128",
                ));
            }
            return Ok(result);
        }
        shift += 7;
    }
    Err(BfabError::new(
        BfabErrorKind::IntegerOverflow,
        "ULEB128 overflows u64",
    ))
}

fn encode_sleb128(mut value: i128, out: &mut Vec<u8>) {
    loop {
        let byte = value.to_le_bytes()[0] & 0x7F;
        value >>= 7;
        let sign_set = (byte & 0x40) != 0;
        if (value == 0 && !sign_set) || (value == -1 && sign_set) {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn decode_sleb128(buf: &[u8], pos: &mut usize) -> Result<i128, BfabError> {
    let mut result = 0_u128;
    let mut shift = 0_u32;
    let mut prev = 0_u8;
    for index in 1..=19_u8 {
        let Some(&byte) = buf.get(*pos) else {
            return Err(BfabError::new(
                BfabErrorKind::TruncatedInput,
                "EOF inside SLEB128",
            ));
        };
        *pos += 1;
        if index == 19 {
            if !matches!(byte, 0x00 | 0x01 | 0x7E | 0x7F) {
                return Err(BfabError::new(
                    BfabErrorKind::IntegerOverflow,
                    "SLEB128 overflows i128",
                ));
            }
            if (byte == 0x00 && (prev & 0x40) == 0) || (byte == 0x7F && (prev & 0x40) != 0) {
                return Err(BfabError::new(
                    BfabErrorKind::NonCanonicalVarint,
                    "redundant sign extension in SLEB128",
                ));
            }
            result |= u128::from(byte & 0x7F) << 126;
            return Ok(result.cast_signed());
        }
        result |= u128::from(byte & 0x7F) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            if index > 1
                && ((byte == 0x00 && (prev & 0x40) == 0) || (byte == 0x7F && (prev & 0x40) != 0))
            {
                return Err(BfabError::new(
                    BfabErrorKind::NonCanonicalVarint,
                    "redundant sign extension in SLEB128",
                ));
            }
            if (byte & 0x40) != 0 {
                result |= (!0_u128) << shift;
            }
            return Ok(result.cast_signed());
        }
        prev = byte;
    }
    Err(BfabError::new(
        BfabErrorKind::IntegerOverflow,
        "SLEB128 overflows i128",
    ))
}

// ---------------------------------------------------------------------------
// Encoder (spec sections 3, 4, 5, 6)
// ---------------------------------------------------------------------------

struct RawSectionInput<'a, N> {
    name: &'a str,
    tier_schema_version: u32,
    include_item_index: bool,
    root: &'a N,
}

/// Encode one or more [`BfabValue`] sections into a deterministic BFAB v1 container using default
/// limits.
///
/// # Errors
///
/// Returns [`BfabError`] if section names are invalid or duplicated, or if any default limit is
/// exceeded.
pub fn encode_container(sections: &[SectionSpec<'_>]) -> Result<Vec<u8>, BfabError> {
    encode_container_with_limits(sections, &BfabLimits::default())
}

/// Encode one or more [`BfabValue`] sections into a deterministic BFAB v1 container enforcing
/// `limits`.
///
/// # Errors
///
/// Returns [`BfabError`] if section names are invalid or duplicated, or if any configured limit is
/// exceeded.
pub fn encode_container_with_limits(
    sections: &[SectionSpec<'_>],
    limits: &BfabLimits,
) -> Result<Vec<u8>, BfabError> {
    let inputs: Vec<RawSectionInput<'_, BfabValue>> = sections
        .iter()
        .map(|spec| RawSectionInput {
            name: spec.name,
            tier_schema_version: spec.tier_schema_version,
            include_item_index: spec.include_item_index,
            root: spec.root,
        })
        .collect();
    encode_container_generic(&inputs, limits)
}

/// Encode one or more [`Sexp`] sections directly into a deterministic BFAB v1 container using
/// default limits, without allocating an intermediate [`BfabValue`] tree.
///
/// # Errors
///
/// Returns [`BfabError`] if section names are invalid or duplicated, or if any default limit is
/// exceeded.
pub fn encode_sexp_container(sections: &[SexpSectionSpec<'_>]) -> Result<Vec<u8>, BfabError> {
    encode_sexp_container_with_limits(sections, &BfabLimits::default())
}

/// Encode one or more [`Sexp`] sections directly into a deterministic BFAB v1 container enforcing
/// `limits`, without allocating an intermediate [`BfabValue`] tree.
///
/// # Errors
///
/// Returns [`BfabError`] if section names are invalid or duplicated, or if any configured limit is
/// exceeded.
pub fn encode_sexp_container_with_limits(
    sections: &[SexpSectionSpec<'_>],
    limits: &BfabLimits,
) -> Result<Vec<u8>, BfabError> {
    let inputs: Vec<RawSectionInput<'_, Sexp>> = sections
        .iter()
        .map(|spec| RawSectionInput {
            name: spec.name,
            tier_schema_version: spec.tier_schema_version,
            include_item_index: spec.include_item_index,
            root: spec.root,
        })
        .collect();
    encode_container_generic(&inputs, limits)
}

fn build_string_table<'a, N: BfabNode>(
    root: &'a N,
    limits: &BfabLimits,
) -> Result<(Vec<&'a str>, FxHashMap<&'a str, u32>, u32), BfabError> {
    // Keep the traversal maps hash-based. Canonical ordering is imposed once below, after all
    // counts are known. This avoids a logarithmic tree lookup for every atom while retaining the
    // exact Group 1 and Group 2 ordering required by the wire format.
    let mut bare_counts: FxHashMap<&'a str, u64> = FxHashMap::default();
    let mut other_strings: FxHashSet<&'a str> = FxHashSet::default();
    let mut stack: Vec<(&'a N, usize)> = vec![(root, 0)];
    let mut nodes = 0_u64;

    while let Some((node, depth)) = stack.pop() {
        nodes = nodes.saturating_add(1);
        if nodes > limits.max_nodes {
            return Err(BfabError::new(
                BfabErrorKind::LimitExceeded,
                "encoded node count exceeds max_nodes",
            ));
        }
        match node.view() {
            NodeView::List(items) => {
                let arity = items.len() as u64;
                if arity > limits.max_list_arity {
                    return Err(BfabError::new(
                        BfabErrorKind::LimitExceeded,
                        "list arity exceeds max_list_arity",
                    ));
                }
                if depth >= limits.max_depth {
                    return Err(BfabError::new(
                        BfabErrorKind::ExcessiveDepth,
                        "nesting exceeds max_depth",
                    ));
                }
                for item in items.iter().rev() {
                    stack.push((item, depth + 1));
                }
            }
            NodeView::Symbol(text) => {
                let entry = bare_counts.entry(text).or_insert(0);
                *entry = entry.saturating_add(1);
            }
            NodeView::QuotedSym(text) | NodeView::Str(text) => {
                other_strings.insert(text);
            }
            NodeView::Uint(_)
            | NodeView::Int(_)
            | NodeView::Float64(_)
            | NodeView::Bool(_)
            | NodeView::ShortBool(_)
            | NodeView::Nil => {}
        }
    }

    // Group 1: bare symbols sorted by descending frequency, then ascending UTF-8 bytes.
    let mut group1: Vec<(&'a str, u64)> = bare_counts.iter().map(|(&k, &v)| (k, v)).collect();
    group1.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.0.as_bytes().cmp(b.0.as_bytes()))
    });

    let mut table: Vec<&'a str> =
        Vec::with_capacity(group1.len().saturating_add(other_strings.len()));
    for (text, _) in group1 {
        table.push(text);
    }
    // Group 2: remaining QuotedSym/Str values in ascending UTF-8 bytes. The sort restores the
    // deterministic order that the old BTreeSet supplied without paying tree costs while walking
    // the input.
    let mut group2: Vec<&'a str> = other_strings
        .into_iter()
        .filter(|text| !bare_counts.contains_key(text))
        .collect();
    group2.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    table.extend(group2);

    let string_count = u32::try_from(table.len()).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "string_count exceeds u32::MAX",
        )
    })?;
    if string_count > limits.max_strings {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "string_count exceeds max_strings",
        ));
    }

    let mut total_bytes = 0_u64;
    let mut index: FxHashMap<&'a str, u32> = FxHashMap::default();
    for (idx, &text) in table.iter().enumerate() {
        total_bytes = total_bytes.saturating_add(text.len() as u64);
        if total_bytes > u64::from(limits.max_string_bytes) {
            return Err(BfabError::new(
                BfabErrorKind::LimitExceeded,
                "string_bytes_len exceeds max_string_bytes",
            ));
        }
        let slot = u32::try_from(idx).map_err(|_| {
            BfabError::new(
                BfabErrorKind::LimitExceeded,
                "string index exceeds u32::MAX",
            )
        })?;
        index.insert(text, slot);
    }

    let string_bytes_len = u32::try_from(total_bytes).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "string_bytes_len exceeds u32::MAX",
        )
    })?;

    Ok((table, index, string_bytes_len))
}

fn encode_token_stream<N: BfabNode>(
    root: &N,
    str_index: &FxHashMap<&str, u32>,
    collect_index: bool,
) -> Result<(Vec<u8>, Vec<u32>), BfabError> {
    let mut out = Vec::new();
    let mut item_index = Vec::new();
    let mut stack: Vec<(&N, usize)> = vec![(root, 0)];

    while let Some((node, depth)) = stack.pop() {
        if collect_index && (depth == 1 || depth == 2) {
            let offset = u32::try_from(out.len()).map_err(|_| {
                BfabError::new(
                    BfabErrorKind::LimitExceeded,
                    "token_stream_len exceeds u32::MAX",
                )
            })?;
            item_index.push(offset);
        }
        match node.view() {
            NodeView::List(items) => {
                let arity = items.len();
                if arity <= usize::from(OP_LIST_SMALL_MAX) {
                    out.push(u8::try_from(arity).map_err(|_| {
                        BfabError::new(BfabErrorKind::LimitExceeded, "list arity overflow")
                    })?);
                } else {
                    out.push(OP_LIST_VARINT);
                    encode_uleb128(arity as u64, &mut out);
                }
                for item in items.iter().rev() {
                    stack.push((item, depth + 1));
                }
            }
            NodeView::Symbol(text) => {
                let sid = *str_index.get(text).ok_or_else(|| {
                    BfabError::new(
                        BfabErrorKind::StringIndexOutOfBounds,
                        "symbol missing from built string table",
                    )
                })?;
                if sid <= SYM_INLINE_MAX {
                    let offset = u8::try_from(sid).map_err(|_| {
                        BfabError::new(
                            BfabErrorKind::StringIndexOutOfBounds,
                            "inline symbol index overflow",
                        )
                    })?;
                    out.push(OP_SYM_INLINE_BASE + offset);
                } else {
                    out.push(OP_SYM_VARINT);
                    encode_uleb128(u64::from(sid), &mut out);
                }
            }
            NodeView::QuotedSym(text) => {
                let sid = *str_index.get(text).ok_or_else(|| {
                    BfabError::new(
                        BfabErrorKind::StringIndexOutOfBounds,
                        "quoted symbol missing from built string table",
                    )
                })?;
                out.push(OP_QUOTED_SYM);
                encode_uleb128(u64::from(sid), &mut out);
            }
            NodeView::Str(text) => {
                let sid = *str_index.get(text).ok_or_else(|| {
                    BfabError::new(
                        BfabErrorKind::StringIndexOutOfBounds,
                        "string missing from built string table",
                    )
                })?;
                out.push(OP_STR);
                encode_uleb128(u64::from(sid), &mut out);
            }
            NodeView::Uint(value) => {
                if value <= UINT_SMALL_MAX {
                    let offset = u8::try_from(value).map_err(|_| {
                        BfabError::new(BfabErrorKind::IntegerOverflow, "small uint overflow")
                    })?;
                    out.push(OP_UINT_SMALL_BASE + offset);
                } else if value <= UINT14_MAX {
                    let hi = u8::try_from(value >> 8).map_err(|_| {
                        BfabError::new(BfabErrorKind::IntegerOverflow, "uint14 high byte overflow")
                    })?;
                    out.push(OP_UINT14_BASE + hi);
                    out.push(value.to_le_bytes()[0]);
                } else {
                    out.push(OP_UINT_VARINT);
                    encode_uleb128(value, &mut out);
                }
            }
            NodeView::Int(value) => {
                out.push(OP_INT_VARINT);
                encode_sleb128(value, &mut out);
            }
            NodeView::Float64(bits) => {
                out.push(OP_FLOAT64);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            NodeView::Bool(true) => out.push(OP_BOOL_TRUE),
            NodeView::Bool(false) => out.push(OP_BOOL_FALSE),
            NodeView::ShortBool(true) => out.push(OP_SHORT_BOOL_TRUE),
            NodeView::ShortBool(false) => out.push(OP_SHORT_BOOL_FALSE),
            NodeView::Nil => out.push(OP_NIL),
        }
    }

    if u32::try_from(out.len()).is_err() {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "token_stream_len exceeds u32::MAX",
        ));
    }
    Ok((out, item_index))
}

fn encode_section_payload<N: BfabNode>(
    root: &N,
    include_item_index: bool,
    limits: &BfabLimits,
) -> Result<(Vec<u8>, u32), BfabError> {
    let (strings, str_index, string_bytes_len) = build_string_table(root, limits)?;
    let (token_stream, item_index) = encode_token_stream(root, &str_index, include_item_index)?;

    let string_count = u32::try_from(strings.len()).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "string_count exceeds u32::MAX",
        )
    })?;
    let token_stream_len = u32::try_from(token_stream.len()).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "token_stream_len exceeds u32::MAX",
        )
    })?;
    let item_index_count = u32::try_from(item_index.len()).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "item_index_count exceeds u32::MAX",
        )
    })?;

    let offsets_bytes = (strings.len() + 1).checked_mul(4).ok_or_else(|| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "section offset table size overflows usize",
        )
    })?;
    let index_bytes = item_index.len().checked_mul(4).ok_or_else(|| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "section item index size overflows usize",
        )
    })?;
    let total_u64 = (SECTION_HEADER_SIZE as u64)
        .checked_add(offsets_bytes as u64)
        .and_then(|v| v.checked_add(u64::from(string_bytes_len)))
        .and_then(|v| v.checked_add(u64::from(token_stream_len)))
        .and_then(|v| v.checked_add(index_bytes as u64))
        .ok_or_else(|| {
            BfabError::new(
                BfabErrorKind::LimitExceeded,
                "section payload size overflows u64",
            )
        })?;
    if total_u64 > limits.max_file_bytes {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "section payload exceeds max_file_bytes",
        ));
    }
    let total_len = usize::try_from(total_u64).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "section payload size exceeds usize",
        )
    })?;

    let mut payload = Vec::with_capacity(total_len);
    payload.extend_from_slice(&string_count.to_le_bytes());
    payload.extend_from_slice(&string_bytes_len.to_le_bytes());
    payload.extend_from_slice(&token_stream_len.to_le_bytes());
    payload.extend_from_slice(&item_index_count.to_le_bytes());

    let mut cursor = 0_u32;
    payload.extend_from_slice(&cursor.to_le_bytes());
    for text in &strings {
        let len_u32 = u32::try_from(text.len()).map_err(|_| {
            BfabError::new(
                BfabErrorKind::LimitExceeded,
                "string entry exceeds u32::MAX",
            )
        })?;
        cursor = cursor.checked_add(len_u32).ok_or_else(|| {
            BfabError::new(
                BfabErrorKind::LimitExceeded,
                "string arena offset overflows u32",
            )
        })?;
        payload.extend_from_slice(&cursor.to_le_bytes());
    }
    for text in &strings {
        payload.extend_from_slice(text.as_bytes());
    }
    payload.extend_from_slice(&token_stream);
    for offset in &item_index {
        payload.extend_from_slice(&offset.to_le_bytes());
    }

    let flags = if include_item_index {
        SECTION_FLAG_ITEM_INDEX
    } else {
        0
    };
    Ok((payload, flags))
}

fn encode_container_generic<N: BfabNode>(
    sections: &[RawSectionInput<'_, N>],
    limits: &BfabLimits,
) -> Result<Vec<u8>, BfabError> {
    if sections.is_empty() {
        return Err(BfabError::new(
            BfabErrorKind::InvalidHeader,
            "section_count must be >= 1",
        ));
    }
    let section_count = u32::try_from(sections.len()).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "section_count exceeds u32::MAX",
        )
    })?;
    if section_count > limits.max_sections {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "section_count exceeds max_sections",
        ));
    }

    let mut ordered: Vec<&RawSectionInput<'_, N>> = sections.iter().collect();
    for spec in &ordered {
        if !is_valid_section_name(spec.name.as_bytes()) {
            return Err(BfabError::new(
                BfabErrorKind::InvalidHeader,
                format!("invalid section name {:?}", spec.name),
            ));
        }
    }
    ordered.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    for pair in ordered.windows(2) {
        if pair[0].name == pair[1].name {
            return Err(BfabError::new(
                BfabErrorKind::DuplicateSection,
                format!("duplicate section {:?}", pair[1].name),
            ));
        }
    }

    let toc_len = (ordered.len())
        .checked_mul(TOC_ENTRY_SIZE)
        .ok_or_else(|| BfabError::new(BfabErrorKind::LimitExceeded, "TOC size overflows usize"))?;
    let toc_end_u64 = (HEADER_SIZE as u64)
        .checked_add(toc_len as u64)
        .ok_or_else(|| BfabError::new(BfabErrorKind::LimitExceeded, "toc_end overflows u64"))?;
    if toc_end_u64 > limits.max_file_bytes {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "header and TOC exceed max_file_bytes",
        ));
    }

    let mut cursor = toc_end_u64;
    let mut toc_bytes = Vec::with_capacity(toc_len);
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(ordered.len());

    for spec in ordered {
        let (payload, encoding_flags) =
            encode_section_payload(spec.root, spec.include_item_index, limits)?;
        let payload_len = payload.len() as u64;
        let next_cursor = cursor.checked_add(payload_len).ok_or_else(|| {
            BfabError::new(BfabErrorKind::LimitExceeded, "file_length overflows u64")
        })?;
        if next_cursor > limits.max_file_bytes {
            return Err(BfabError::new(
                BfabErrorKind::LimitExceeded,
                "container exceeds max_file_bytes",
            ));
        }

        let name_bytes = spec.name.as_bytes();
        let name_len = u8::try_from(name_bytes.len()).map_err(|_| {
            BfabError::new(
                BfabErrorKind::InvalidHeader,
                "section name exceeds 15 bytes",
            )
        })?;
        let mut padded_name = [0_u8; 15];
        padded_name[..name_bytes.len()].copy_from_slice(name_bytes);

        let digest = sha256(&payload);
        toc_bytes.push(name_len);
        toc_bytes.extend_from_slice(&padded_name);
        toc_bytes.extend_from_slice(&spec.tier_schema_version.to_le_bytes());
        toc_bytes.extend_from_slice(&encoding_flags.to_le_bytes());
        toc_bytes.extend_from_slice(&cursor.to_le_bytes());
        toc_bytes.extend_from_slice(&payload_len.to_le_bytes());
        toc_bytes.extend_from_slice(&digest);

        payloads.push(payload);
        cursor = next_cursor;
    }

    let total_len = usize::try_from(cursor)
        .map_err(|_| BfabError::new(BfabErrorKind::LimitExceeded, "file_length exceeds usize"))?;
    let mut header_prefix = [0_u8; 24];
    header_prefix[0..4].copy_from_slice(MAGIC);
    header_prefix[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    // flags (6..8) and reserved (12..16) are 0.
    header_prefix[8..12].copy_from_slice(&section_count.to_le_bytes());
    header_prefix[16..24].copy_from_slice(&cursor.to_le_bytes());
    let digest = header_toc_digest(&header_prefix, &toc_bytes);

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header_prefix);
    out.extend_from_slice(&digest);
    out.extend_from_slice(&toc_bytes);
    for payload in payloads {
        out.extend_from_slice(&payload);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Strict Decoder (spec section 8.3 exact validation order)
// ---------------------------------------------------------------------------

/// Validate and decode every section of a BFAB v1 container into [`BfabValue`] trees.
///
/// # Errors
///
/// Returns [`BfabError`] following the exact validation order in spec section 8.3.
pub fn decode_container(
    data: &[u8],
    limits: &BfabLimits,
) -> Result<DecodedContainer<BfabValue>, BfabError> {
    decode_container_generic(data, limits)
}

/// Validate and decode every section of a BFAB v1 container directly into [`Sexp`] trees.
///
/// # Errors
///
/// Returns [`BfabError`] following the exact validation order in spec section 8.3.
pub fn decode_sexp_container(
    data: &[u8],
    limits: &BfabLimits,
) -> Result<DecodedContainer<Sexp>, BfabError> {
    decode_container_generic(data, limits)
}

/// Binary-search the TOC for `name` and hash/decode only that single section into a [`BfabValue`].
///
/// Returns `Ok(None)` when the container header and TOC are valid but no section matches `name`.
///
/// # Errors
///
/// Returns [`BfabError`] if the container header/TOC or sought section fails validation.
pub fn decode_section_by_name(
    data: &[u8],
    name: &str,
    limits: &BfabLimits,
) -> Result<Option<DecodedSection<BfabValue>>, BfabError> {
    decode_section_by_name_generic(data, name, limits)
}

/// Binary-search the TOC for `name` and hash/decode only that single section directly into a
/// [`Sexp`].
///
/// Returns `Ok(None)` when the container header and TOC are valid but no section matches `name`.
///
/// # Errors
///
/// Returns [`BfabError`] if the container header/TOC or sought section fails validation.
pub fn decode_sexp_section_by_name(
    data: &[u8],
    name: &str,
    limits: &BfabLimits,
) -> Result<Option<DecodedSection<Sexp>>, BfabError> {
    decode_section_by_name_generic(data, name, limits)
}

/// Direct-seek decode of one depth-1/depth-2 subtree via `ITEM_INDEX` into a [`BfabValue`].
///
/// Returns `Ok(None)` if no section matches `section_name`.
///
/// # Errors
///
/// Returns [`BfabError`] if header/TOC/section tables fail validation, or
/// [`BfabErrorKind::InvalidItemIndex`] if the section has no entry at `item_pos`.
pub fn decode_item_at(
    data: &[u8],
    section_name: &str,
    item_pos: usize,
    limits: &BfabLimits,
) -> Result<Option<BfabValue>, BfabError> {
    decode_item_at_generic(data, section_name, item_pos, limits)
}

/// Direct-seek decode of one depth-1/depth-2 subtree via `ITEM_INDEX` directly into a [`Sexp`].
///
/// Returns `Ok(None)` if no section matches `section_name`.
///
/// # Errors
///
/// Returns [`BfabError`] if header/TOC/section tables fail validation, or
/// [`BfabErrorKind::InvalidItemIndex`] if the section has no entry at `item_pos`.
pub fn decode_sexp_item_at(
    data: &[u8],
    section_name: &str,
    item_pos: usize,
    limits: &BfabLimits,
) -> Result<Option<Sexp>, BfabError> {
    decode_item_at_generic(data, section_name, item_pos, limits)
}

fn parse_header_and_toc(
    data: &[u8],
    limits: &BfabLimits,
) -> Result<(u16, Vec<TocEntry>), BfabError> {
    let total_len = data.len() as u64;

    // Step 1: Header pre-checks.
    if total_len < HEADER_SIZE as u64 {
        return Err(BfabError::new(
            BfabErrorKind::TruncatedInput,
            "input shorter than 56-byte header",
        ));
    }
    if total_len > limits.max_file_bytes {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "input exceeds max_file_bytes",
        ));
    }
    if &data[0..4] != MAGIC {
        return Err(BfabError::new(
            BfabErrorKind::BadMagic,
            "header magic is not BFAB",
        ));
    }
    let format_version = read_u16_le(data, 4)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "truncated format_version"))?;
    if format_version != FORMAT_VERSION {
        return Err(BfabError::new(
            BfabErrorKind::UnsupportedFormatVersion,
            format!("unsupported format_version {format_version}"),
        ));
    }
    let flags = read_u16_le(data, 6)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "truncated header flags"))?;
    if flags != 0 {
        return Err(BfabError::new(
            BfabErrorKind::UnsupportedFlags,
            format!("unsupported header flags {flags:#x}"),
        ));
    }
    let section_count = read_u32_le(data, 8)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "truncated section_count"))?;
    let reserved = read_u32_le(data, 12).ok_or_else(|| {
        BfabError::new(BfabErrorKind::TruncatedInput, "truncated header reserved")
    })?;
    if reserved != 0 {
        return Err(BfabError::new(
            BfabErrorKind::InvalidHeader,
            "non-zero header reserved field",
        ));
    }
    if section_count == 0 {
        return Err(BfabError::new(
            BfabErrorKind::InvalidHeader,
            "section_count must be >= 1",
        ));
    }
    if section_count > limits.max_sections {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "section_count exceeds max_sections",
        ));
    }
    let file_length = read_u64_le(data, 16)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "truncated file_length"))?;
    if file_length > limits.max_file_bytes {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "header file_length exceeds max_file_bytes",
        ));
    }
    if file_length > total_len {
        return Err(BfabError::new(
            BfabErrorKind::TruncatedInput,
            "file shorter than header file_length",
        ));
    }
    let toc_bytes_u64 = u64::from(section_count)
        .checked_mul(TOC_ENTRY_SIZE as u64)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "TOC size overflows u64"))?;
    let toc_end = (HEADER_SIZE as u64)
        .checked_add(toc_bytes_u64)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "toc_end overflows u64"))?;
    if toc_end > total_len {
        return Err(BfabError::new(
            BfabErrorKind::TruncatedInput,
            "file shorter than header + TOC",
        ));
    }
    if file_length < total_len {
        return Err(BfabError::new(
            BfabErrorKind::TrailingBytes,
            "file has trailing bytes past header file_length",
        ));
    }
    let toc_end_usize = usize::try_from(toc_end)
        .map_err(|_| BfabError::new(BfabErrorKind::LimitExceeded, "toc_end exceeds usize"))?;

    // Step 2: Header + TOC SHA-256.
    let stored_digest: [u8; 32] = data[24..56]
        .try_into()
        .map_err(|_| BfabError::new(BfabErrorKind::TruncatedInput, "truncated header digest"))?;
    let computed_digest = header_toc_digest(&data[0..24], &data[HEADER_SIZE..toc_end_usize]);
    if computed_digest != stored_digest {
        return Err(BfabError::new(
            BfabErrorKind::ChecksumMismatch,
            "header_toc_sha256 mismatch",
        ));
    }

    // Step 3: TOC entries in five deterministic passes.
    let section_count_usize = usize::try_from(section_count)
        .map_err(|_| BfabError::new(BfabErrorKind::LimitExceeded, "section_count exceeds usize"))?;
    let mut entries = Vec::with_capacity(section_count_usize);

    // Pass 1: name grammar, zero padding, and encoding_flags.
    for i in 0..section_count_usize {
        let base = HEADER_SIZE + i * TOC_ENTRY_SIZE;
        let name_len = usize::from(data[base]);
        if !(1..=15).contains(&name_len) {
            return Err(BfabError::new(
                BfabErrorKind::InvalidHeader,
                "TOC name_len out of range",
            ));
        }
        let raw_name = &data[base + 1..base + 16];
        let name_bytes = &raw_name[..name_len];
        if !is_valid_section_name(name_bytes) {
            return Err(BfabError::new(
                BfabErrorKind::InvalidHeader,
                "TOC section name fails ASCII grammar",
            ));
        }
        if raw_name[name_len..].iter().any(|&b| b != 0) {
            return Err(BfabError::new(
                BfabErrorKind::InvalidHeader,
                "non-zero padding byte in TOC name",
            ));
        }
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| {
                BfabError::new(
                    BfabErrorKind::InvalidHeader,
                    "TOC section name is not valid ASCII",
                )
            })?
            .to_owned();
        let tier_schema_version = read_u32_le(data, base + 16).ok_or_else(|| {
            BfabError::new(
                BfabErrorKind::TruncatedInput,
                "truncated tier_schema_version",
            )
        })?;
        let encoding_flags = read_u32_le(data, base + 20).ok_or_else(|| {
            BfabError::new(BfabErrorKind::TruncatedInput, "truncated encoding_flags")
        })?;
        if (encoding_flags & !SECTION_FLAG_ITEM_INDEX) != 0 {
            return Err(BfabError::new(
                BfabErrorKind::UnsupportedFlags,
                format!("unsupported TOC encoding_flags {encoding_flags:#x}"),
            ));
        }
        let byte_offset = read_u64_le(data, base + 24).ok_or_else(|| {
            BfabError::new(BfabErrorKind::TruncatedInput, "truncated byte_offset")
        })?;
        let byte_len = read_u64_le(data, base + 32)
            .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "truncated byte_len"))?;
        let payload_sha256: [u8; 32] = data[base + 40..base + 72].try_into().map_err(|_| {
            BfabError::new(BfabErrorKind::TruncatedInput, "truncated payload digest")
        })?;
        entries.push(TocEntry {
            name,
            tier_schema_version,
            encoding_flags,
            byte_offset,
            byte_len,
            payload_sha256,
        });
    }

    // Pass 2: duplicate / strict ascending sort order.
    for pair in entries.windows(2) {
        match pair[1].name.as_bytes().cmp(pair[0].name.as_bytes()) {
            std::cmp::Ordering::Equal => {
                return Err(BfabError::new(
                    BfabErrorKind::DuplicateSection,
                    format!("duplicate section {:?}", pair[1].name),
                ));
            }
            std::cmp::Ordering::Less => {
                return Err(BfabError::new(
                    BfabErrorKind::UnsortedToc,
                    format!("TOC out of order at {:?}", pair[1].name),
                ));
            }
            std::cmp::Ordering::Greater => {}
        }
    }

    // Pass 3: range bounds and u64 overflow.
    for entry in &entries {
        if entry.byte_offset < toc_end {
            return Err(BfabError::new(
                BfabErrorKind::OutOfBoundsOffset,
                format!("section {:?} starts before toc_end", entry.name),
            ));
        }
        let end = entry
            .byte_offset
            .checked_add(entry.byte_len)
            .ok_or_else(|| {
                BfabError::new(
                    BfabErrorKind::OutOfBoundsOffset,
                    format!("section {:?} overflows u64", entry.name),
                )
            })?;
        if end > file_length {
            return Err(BfabError::new(
                BfabErrorKind::OutOfBoundsOffset,
                format!("section {:?} exceeds file_length", entry.name),
            ));
        }
    }

    // Pass 4: interval overlap (sort indices by byte_offset, byte_len).
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by_key(|&i| (entries[i].byte_offset, entries[i].byte_len));
    for pair in order.windows(2) {
        let prev = &entries[pair[0]];
        let curr = &entries[pair[1]];
        let prev_end = prev.byte_offset + prev.byte_len;
        if prev_end > curr.byte_offset {
            return Err(BfabError::new(
                BfabErrorKind::OverlappingSections,
                format!("sections overlap near {:?}", curr.name),
            ));
        }
    }

    // Pass 5: exact contiguity.
    let mut cursor = toc_end;
    for entry in &entries {
        if entry.byte_offset != cursor {
            return Err(BfabError::new(
                BfabErrorKind::TrailingBytes,
                format!("gap before section {:?}", entry.name),
            ));
        }
        cursor += entry.byte_len;
    }
    if cursor != file_length {
        return Err(BfabError::new(
            BfabErrorKind::TrailingBytes,
            "unreferenced bytes after final section",
        ));
    }

    Ok((format_version, entries))
}

fn slice_section<'a>(data: &'a [u8], entry: &TocEntry) -> Result<&'a [u8], BfabError> {
    let start = usize::try_from(entry.byte_offset).map_err(|_| {
        BfabError::new(
            BfabErrorKind::OutOfBoundsOffset,
            "section byte_offset exceeds usize",
        )
    })?;
    let len = usize::try_from(entry.byte_len).map_err(|_| {
        BfabError::new(
            BfabErrorKind::OutOfBoundsOffset,
            "section byte_len exceeds usize",
        )
    })?;
    let end = start.checked_add(len).ok_or_else(|| {
        BfabError::new(
            BfabErrorKind::OutOfBoundsOffset,
            "section range overflows usize",
        )
    })?;
    data.get(start..end).ok_or_else(|| {
        BfabError::new(
            BfabErrorKind::OutOfBoundsOffset,
            "section range outside buffer",
        )
    })
}

fn parse_section_tables<'a>(
    entry: &TocEntry,
    payload: &'a [u8],
    limits: &BfabLimits,
) -> Result<(Vec<String>, &'a [u8], Vec<u32>), BfabError> {
    // Step 4.1: payload_sha256.
    if sha256(payload) != entry.payload_sha256 {
        return Err(BfabError::new(
            BfabErrorKind::ChecksumMismatch,
            format!("payload_sha256 mismatch for section {:?}", entry.name),
        ));
    }

    // Step 4.2: minimum section length.
    let byte_len = payload.len() as u64;
    if payload.len() < MIN_SECTION_BYTES {
        return Err(BfabError::new(
            BfabErrorKind::TruncatedInput,
            "section payload shorter than 20 bytes",
        ));
    }

    // Step 4.3: section header limits and exact length law.
    let string_count = read_u32_le(payload, 0)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "truncated string_count"))?;
    let string_bytes_len = read_u32_le(payload, 4).ok_or_else(|| {
        BfabError::new(BfabErrorKind::TruncatedInput, "truncated string_bytes_len")
    })?;
    let token_stream_len = read_u32_le(payload, 8).ok_or_else(|| {
        BfabError::new(BfabErrorKind::TruncatedInput, "truncated token_stream_len")
    })?;
    let item_index_count = read_u32_le(payload, 12).ok_or_else(|| {
        BfabError::new(BfabErrorKind::TruncatedInput, "truncated item_index_count")
    })?;
    if string_count > limits.max_strings {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "string_count exceeds max_strings",
        ));
    }
    if string_bytes_len > limits.max_string_bytes {
        return Err(BfabError::new(
            BfabErrorKind::LimitExceeded,
            "string_bytes_len exceeds max_string_bytes",
        ));
    }
    let has_index = (entry.encoding_flags & SECTION_FLAG_ITEM_INDEX) != 0;
    if item_index_count != 0 && !has_index {
        return Err(BfabError::new(
            BfabErrorKind::InvalidHeader,
            "item_index_count non-zero without SECTION_FLAG_ITEM_INDEX",
        ));
    }
    if token_stream_len == 0 {
        return Err(BfabError::new(
            BfabErrorKind::TruncatedInput,
            "token_stream_len is 0",
        ));
    }

    let offsets_len_u64 = (u64::from(string_count) + 1) * 4;
    let index_len_u64 = u64::from(item_index_count) * 4;
    let expected_len = (SECTION_HEADER_SIZE as u64)
        .checked_add(offsets_len_u64)
        .and_then(|v| v.checked_add(u64::from(string_bytes_len)))
        .and_then(|v| v.checked_add(u64::from(token_stream_len)))
        .and_then(|v| v.checked_add(index_len_u64))
        .ok_or_else(|| {
            BfabError::new(
                BfabErrorKind::TruncatedInput,
                "section expected_len overflows u64",
            )
        })?;
    if expected_len > byte_len {
        return Err(BfabError::new(
            BfabErrorKind::TruncatedInput,
            "section payload shorter than expected_len",
        ));
    }
    if expected_len < byte_len {
        return Err(BfabError::new(
            BfabErrorKind::TrailingBytes,
            "section payload has trailing bytes past expected_len",
        ));
    }

    // Step 4.4: str_offsets invariants + per-entry strict UTF-8 (unaligned reads).
    let string_count_usize = usize::try_from(string_count)
        .map_err(|_| BfabError::new(BfabErrorKind::LimitExceeded, "string_count exceeds usize"))?;
    let offsets_len = usize::try_from(offsets_len_u64)
        .map_err(|_| BfabError::new(BfabErrorKind::LimitExceeded, "str_offsets exceeds usize"))?;
    let string_bytes_usize = usize::try_from(string_bytes_len).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "string_bytes_len exceeds usize",
        )
    })?;
    let token_stream_usize = usize::try_from(token_stream_len).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "token_stream_len exceeds usize",
        )
    })?;
    let item_index_count_usize = usize::try_from(item_index_count).map_err(|_| {
        BfabError::new(
            BfabErrorKind::LimitExceeded,
            "item_index_count exceeds usize",
        )
    })?;

    let first_offset = read_u32_le(payload, SECTION_HEADER_SIZE)
        .ok_or_else(|| BfabError::new(BfabErrorKind::TruncatedInput, "truncated str_offsets[0]"))?;
    if first_offset != 0 {
        return Err(BfabError::new(
            BfabErrorKind::InvalidStringTable,
            "str_offsets[0] != 0",
        ));
    }
    let mut prev_offset = first_offset;
    for i in 1..=string_count_usize {
        let curr_offset = read_u32_le(payload, SECTION_HEADER_SIZE + i * 4).ok_or_else(|| {
            BfabError::new(BfabErrorKind::TruncatedInput, "truncated str_offsets entry")
        })?;
        if prev_offset > curr_offset {
            return Err(BfabError::new(
                BfabErrorKind::InvalidStringTable,
                format!("non-monotonic str_offsets at {}", i - 1),
            ));
        }
        prev_offset = curr_offset;
    }
    if prev_offset != string_bytes_len {
        return Err(BfabError::new(
            BfabErrorKind::InvalidStringTable,
            "str_offsets[S] != string_bytes_len",
        ));
    }

    let data_start = SECTION_HEADER_SIZE + offsets_len;
    let str_data = &payload[data_start..data_start + string_bytes_usize];
    let mut strings = Vec::with_capacity(string_count_usize);
    let mut entry_start = 0_usize;
    for i in 0..string_count_usize {
        let raw_end = read_u32_le(payload, SECTION_HEADER_SIZE + (i + 1) * 4).ok_or_else(|| {
            BfabError::new(BfabErrorKind::TruncatedInput, "truncated str_offsets entry")
        })?;
        let entry_end = usize::try_from(raw_end).map_err(|_| {
            BfabError::new(
                BfabErrorKind::InvalidStringTable,
                "str_offsets entry exceeds usize",
            )
        })?;
        let raw_slice = str_data.get(entry_start..entry_end).ok_or_else(|| {
            BfabError::new(
                BfabErrorKind::InvalidStringTable,
                "str_offsets slice out of range",
            )
        })?;
        let text = std::str::from_utf8(raw_slice).map_err(|err| {
            BfabError::new(
                BfabErrorKind::InvalidUtf8,
                format!("invalid UTF-8 in string entry {i}: {err}"),
            )
        })?;
        strings.push(text.to_owned());
        entry_start = entry_end;
    }

    let stream_start = data_start + string_bytes_usize;
    let token_stream = &payload[stream_start..stream_start + token_stream_usize];

    // Step 4.5: item_index range and strict monotonicity (unaligned reads).
    let idx_start = stream_start + token_stream_usize;
    let mut item_index = Vec::with_capacity(item_index_count_usize);
    let mut prev_idx: Option<u32> = None;
    for i in 0..item_index_count_usize {
        let offset = read_u32_le(payload, idx_start + i * 4).ok_or_else(|| {
            BfabError::new(BfabErrorKind::TruncatedInput, "truncated item_index entry")
        })?;
        if offset >= token_stream_len {
            return Err(BfabError::new(
                BfabErrorKind::InvalidItemIndex,
                format!("item_index offset {offset} >= token_stream_len"),
            ));
        }
        if let Some(prev) = prev_idx
            && offset <= prev
        {
            return Err(BfabError::new(
                BfabErrorKind::InvalidItemIndex,
                "item_index is not strictly increasing",
            ));
        }
        prev_idx = Some(offset);
        item_index.push(offset);
    }

    Ok((strings, token_stream, item_index))
}

fn decode_one_value<T: BfabBuilder>(
    token_stream: &[u8],
    start_pos: usize,
    strings: &[String],
    limits: &BfabLimits,
    collect_index: bool,
) -> Result<(T, usize, Vec<u32>), BfabError> {
    let stream_len = token_stream.len();
    let mut pos = start_pos;
    let mut nodes = 0_u64;
    let mut pending_children = 0_u64;
    let mut observed_index = Vec::new();
    let mut stack: Vec<(Vec<T>, u64)> = Vec::new();

    loop {
        let Some(&opcode) = token_stream.get(pos) else {
            return Err(BfabError::new(
                BfabErrorKind::TruncatedInput,
                "EOF before completing S-expression",
            ));
        };
        let depth = stack.len();
        if collect_index && (depth == 1 || depth == 2) {
            let offset = u32::try_from(pos).map_err(|_| {
                BfabError::new(
                    BfabErrorKind::LimitExceeded,
                    "token_stream offset exceeds u32",
                )
            })?;
            observed_index.push(offset);
        }

        nodes = nodes.saturating_add(1);
        if nodes > limits.max_nodes {
            return Err(BfabError::new(
                BfabErrorKind::LimitExceeded,
                "decoded node count exceeds max_nodes",
            ));
        }

        pos += 1;
        if depth > 0 {
            pending_children -= 1;
        }

        let completed: Option<T> = match opcode {
            0x00..=OP_LIST_SMALL_MAX | OP_LIST_VARINT => {
                let arity = if opcode <= OP_LIST_SMALL_MAX {
                    u64::from(opcode)
                } else {
                    decode_uleb128(token_stream, &mut pos)?
                };
                if arity > limits.max_list_arity {
                    return Err(BfabError::new(
                        BfabErrorKind::LimitExceeded,
                        "list arity exceeds max_list_arity",
                    ));
                }
                if depth >= limits.max_depth {
                    return Err(BfabError::new(
                        BfabErrorKind::ExcessiveDepth,
                        "nesting exceeds max_depth",
                    ));
                }
                let remaining_bytes = (stream_len - pos) as u64;
                let new_pending = pending_children.checked_add(arity).ok_or_else(|| {
                    BfabError::new(
                        BfabErrorKind::ChildBoundsExceeded,
                        "pending children overflow u64",
                    )
                })?;
                if new_pending > remaining_bytes {
                    return Err(BfabError::new(
                        BfabErrorKind::ChildBoundsExceeded,
                        "pending children exceed remaining bytes",
                    ));
                }
                if arity == 0 {
                    Some(T::list(Vec::new()))
                } else {
                    let cap = usize::try_from(arity).map_err(|_| {
                        BfabError::new(
                            BfabErrorKind::ChildBoundsExceeded,
                            "list arity exceeds usize",
                        )
                    })?;
                    pending_children = new_pending;
                    stack.push((Vec::with_capacity(cap), arity));
                    None
                }
            }
            OP_UINT_SMALL_BASE..=OP_UINT_SMALL_MAX => {
                Some(T::uint(u64::from(opcode - OP_UINT_SMALL_BASE)))
            }
            OP_UINT14_BASE..=OP_UINT14_MAX => {
                let Some(&lo) = token_stream.get(pos) else {
                    return Err(BfabError::new(
                        BfabErrorKind::TruncatedInput,
                        "EOF inside Uint14 operand",
                    ));
                };
                pos += 1;
                let value = (u64::from(opcode - OP_UINT14_BASE) << 8) | u64::from(lo);
                Some(T::uint(value))
            }
            OP_SYM_INLINE_BASE..=OP_SYM_INLINE_MAX => {
                let sid = usize::from(opcode - OP_SYM_INLINE_BASE);
                let text = strings.get(sid).ok_or_else(|| {
                    BfabError::new(
                        BfabErrorKind::StringIndexOutOfBounds,
                        format!("SymInline {sid} >= {}", strings.len()),
                    )
                })?;
                Some(T::symbol(text.clone()))
            }
            OP_SYM_VARINT | OP_QUOTED_SYM | OP_STR => {
                let raw_sid = decode_uleb128(token_stream, &mut pos)?;
                let sid_u32 = u32::try_from(raw_sid).map_err(|_| {
                    BfabError::new(BfabErrorKind::IntegerOverflow, "string index overflows u32")
                })?;
                let sid = usize::try_from(sid_u32).map_err(|_| {
                    BfabError::new(
                        BfabErrorKind::StringIndexOutOfBounds,
                        "string index exceeds usize",
                    )
                })?;
                let text = strings.get(sid).ok_or_else(|| {
                    BfabError::new(
                        BfabErrorKind::StringIndexOutOfBounds,
                        format!("string index {sid_u32} >= {}", strings.len()),
                    )
                })?;
                match opcode {
                    OP_SYM_VARINT => Some(T::symbol(text.clone())),
                    OP_QUOTED_SYM => Some(T::quoted_sym(text.clone())),
                    _ => Some(T::string(text.clone())),
                }
            }
            OP_UINT_VARINT => Some(T::uint(decode_uleb128(token_stream, &mut pos)?)),
            OP_INT_VARINT => Some(T::int(decode_sleb128(token_stream, &mut pos)?)),
            OP_FLOAT64 => {
                let bits = read_u64_le(token_stream, pos).ok_or_else(|| {
                    BfabError::new(BfabErrorKind::TruncatedInput, "EOF inside Float64 operand")
                })?;
                pos += 8;
                Some(T::float64(bits))
            }
            OP_BOOL_FALSE => Some(T::bool_atom(false)),
            OP_BOOL_TRUE => Some(T::bool_atom(true)),
            OP_SHORT_BOOL_FALSE => Some(T::short_bool(false)),
            OP_SHORT_BOOL_TRUE => Some(T::short_bool(true)),
            OP_NIL => Some(T::nil()),
            0xFC..=0xFF => {
                return Err(BfabError::new(
                    BfabErrorKind::InvalidOpcode,
                    format!("reserved opcode {opcode:#04x}"),
                ));
            }
        };

        if let Some(mut value) = completed {
            loop {
                let Some(frame) = stack.last_mut() else {
                    return Ok((value, pos, observed_index));
                };
                frame.0.push(value);
                frame.1 -= 1;
                if frame.1 > 0 {
                    break;
                }
                let Some((items, _)) = stack.pop() else {
                    return Ok((T::list(Vec::new()), pos, observed_index));
                };
                value = T::list(items);
            }
        }
    }
}

fn decode_section<T: BfabBuilder>(
    entry: TocEntry,
    payload: &[u8],
    limits: &BfabLimits,
) -> Result<DecodedSection<T>, BfabError> {
    let (strings, token_stream, item_index) = parse_section_tables(&entry, payload, limits)?;
    let has_index = (entry.encoding_flags & SECTION_FLAG_ITEM_INDEX) != 0;
    let (root, end_pos, observed_index) =
        decode_one_value::<T>(token_stream, 0, &strings, limits, has_index)?;
    if end_pos < token_stream.len() {
        return Err(BfabError::new(
            BfabErrorKind::TrailingBytes,
            "trailing bytes after root S-expression",
        ));
    }
    if has_index && observed_index != item_index {
        return Err(BfabError::new(
            BfabErrorKind::InvalidItemIndex,
            "item_index does not match depth-1/depth-2 token starts",
        ));
    }
    Ok(DecodedSection {
        entry,
        strings,
        item_index,
        root,
    })
}

fn decode_container_generic<T: BfabBuilder>(
    data: &[u8],
    limits: &BfabLimits,
) -> Result<DecodedContainer<T>, BfabError> {
    let (format_version, entries) = parse_header_and_toc(data, limits)?;
    let mut sections = Vec::with_capacity(entries.len());
    for entry in entries {
        let payload = slice_section(data, &entry)?;
        sections.push(decode_section::<T>(entry, payload, limits)?);
    }
    Ok(DecodedContainer {
        format_version,
        sections,
    })
}

fn find_toc_entry(entries: &[TocEntry], name: &str) -> Option<usize> {
    entries
        .binary_search_by(|entry| entry.name.as_bytes().cmp(name.as_bytes()))
        .ok()
}

fn decode_section_by_name_generic<T: BfabBuilder>(
    data: &[u8],
    name: &str,
    limits: &BfabLimits,
) -> Result<Option<DecodedSection<T>>, BfabError> {
    let (_, mut entries) = parse_header_and_toc(data, limits)?;
    let Some(idx) = find_toc_entry(&entries, name) else {
        return Ok(None);
    };
    let entry = entries.swap_remove(idx);
    let payload = slice_section(data, &entry)?;
    decode_section::<T>(entry, payload, limits).map(Some)
}

fn decode_item_at_generic<T: BfabBuilder>(
    data: &[u8],
    section_name: &str,
    item_pos: usize,
    limits: &BfabLimits,
) -> Result<Option<T>, BfabError> {
    let (_, entries) = parse_header_and_toc(data, limits)?;
    let Some(idx) = find_toc_entry(&entries, section_name) else {
        return Ok(None);
    };
    let entry = &entries[idx];
    let payload = slice_section(data, entry)?;
    let (strings, token_stream, item_index) = parse_section_tables(entry, payload, limits)?;
    let Some(&raw_offset) = item_index.get(item_pos) else {
        return Err(BfabError::new(
            BfabErrorKind::InvalidItemIndex,
            format!("item_index position {item_pos} out of bounds"),
        ));
    };
    let start_pos = usize::try_from(raw_offset).map_err(|_| {
        BfabError::new(
            BfabErrorKind::InvalidItemIndex,
            "item_index offset exceeds usize",
        )
    })?;
    let (subtree, _, _) = decode_one_value::<T>(token_stream, start_pos, &strings, limits, false)?;
    Ok(Some(subtree))
}

#[cfg(test)]
#[path = "bfab_test.rs"]
mod tests;
