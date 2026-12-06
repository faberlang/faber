//! Named-field `MessagePack` encoding and validation for FHIR packages.
//!
//! The live package entry points take and return [`FhirPackage`]. In memory each module holds
//! postcard unit bytes; on this wire it holds a nested named unit map instead. Private DTOs bridge
//! those forms and turn function-fact and GPU-builtin tuple rows into named records. The standalone
//! `MessagePack` unit helpers remain internal to this private module; the public unit codec is
//! [`crate::encode`] / [`crate::decode()`]. Envelope metadata and shared table checks live in
//! [`crate::package`]; compiler reconstruction lives in `radix-module/src/hir/package.rs`. That
//! adapter decodes the returned postcard units and rebuilds each module's live arenas separately;
//! this codec neither links modules nor merges their ID spaces.
//!
//! The serializer writes structs as field-name maps, tuples/sequences as arrays, and enum variants
//! as maps with a string `tag`. Struct-variant fields are inline; other payloads use `value`.
//! Options use the bare payload or `nil`. Signed and unsigned integers retain separate opcode
//! families, floats use float opcodes, and `i128` uses application extension type 1. Byte
//! serializers use `bin`; an ordinary `Vec<u8>` is still a sequence unless its serde implementation
//! requests bytes. Multi-byte scalars are big-endian. Supplied collection order is preserved, not
//! canonicalized. Named records make the wire inspectable, not schema-independent: exact unit
//! version/shape and package-version checks still apply.
//!
//! Decoding first rejects recognized legacy prefixes, then parses one complete owned value tree.
//! Version and unit-shape gates run before typed deserialization, not before parsing/allocation.
//! Integrity, source-hash agreement, and package table checks follow. IDs remain unit-local with
//! their companion tables. No compiler analysis, source reads, dependency acquisition, diagnostic
//! emission, filesystem writes, or external processes occur here.
//!
//! Failures return [`MsgpackError`] without partial output. Nesting is bounded and declared lengths
//! do not trigger full-sized upfront container allocations, but there is no total memory or element
//! budget. Serde visitors determine unknown/duplicate field handling; this is not a blanket
//! strict-key validator. Package encoding validates embedded postcard units, not all envelope
//! invariants. Platform stack safety at the nesting bound is not verified.

use serde::de::{DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess, Visitor};
use serde::ser::{
    SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};
use serde::{Deserialize, Deserializer, Serialize};

use crate::artifact::{
    CliProgramWire, ContractRolesWire, DisplayTokensWire, FunctionFactTableWire, FunctionFactWire,
    FunctionProvenanceTableWire, GpuBuiltinWire, HirArtifact, KernelRequirementsWire,
    ProviderCarriageEntryWire, RadixLaneEntryWire, ResolvedUseWire, ResolverSnapshot,
    SCHEMA_VERSION, ShapeObligationTableWire, SourceIdentity, TensorEdgePolicyTableWire,
};
use crate::decode::{decode as decode_unit_bytes, encode as encode_unit_bytes};
use crate::error::HirArtifactError;
use crate::package::{
    FhirPackage, FhirPackageError, FhirPackageModule, LibraryImportWire, LocalLinkWire,
    PACKAGE_SCHEMA_VERSION, PackageDependencyWire, PackageIdentityWire, validate_dependencies,
    validate_identity, validate_local_links, validate_module_table,
};
use crate::shape::wire_shape_hash;
use crate::validate::validate_referential_integrity;
use radix_hir::{HirModule, HirPresentation, LibraryRegistry};
use radix_types::{DefId, ResolvedGenericCall, TypeTableSnapshot};
use std::collections::BTreeMap;

/// Maximum nesting depth accepted when parsing a `MessagePack` document.
///
/// `read_value` rejects depths greater than this bound, with the root at depth zero. This bounds
/// parser recursion, not total document size or a verified platform stack allowance.
const MAX_DEPTH: usize = 1024;

/// `MessagePack` extension type id of a signed 128-bit integer.
///
/// `MessagePack` integers stop at 64 bits, so a Rust `i128` rides the one project-owned application
/// extension (type ids 0..=127 are application owned): `fixext 16` (marker `0xd8`), this type id,
/// then the value as 16 bytes of big-endian two's complement. Every `i128` field is written this
/// way, whatever its magnitude, so the wire form is a function of the Rust type alone, and a value
/// never reads back as a narrower `int`. Any other extension type fails closed.
const I128_EXT_TYPE: u8 = 1;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Serialization, syntax, compatibility, and integrity failures for the `MessagePack` codecs.
///
/// Decoding returns the first failure and no partial artifact. `Invalid` and `InvalidPackage`
/// expose their wrapped errors through `std::error::Error::source`; textual encode/decode details
/// do not. Error display wording mentions units in some shared cases even when decoding a package.
#[derive(Debug)]
pub enum MsgpackError {
    /// Serialization failed, a declared length was unsupported/oversized, or embedded postcard unit
    /// conversion failed. Carries detail text rather than a structured unit error.
    Encode(String),
    /// The payload ended before a complete `MessagePack` value was read.
    Truncated,
    /// Invalid syntax or typed shape: unsupported marker/extension, invalid UTF-8, trailing bytes,
    /// excessive nesting, wrong value kind, missing fields, or a serde visitor rejection.
    Decode(String),
    /// Standalone unit schema version differs from this reader's accepted version.
    UnsupportedSchemaVersion {
        /// Rejected input version; values above `u32::MAX` are reported as `u32::MAX`.
        found: u32,
        /// Version this codec accepts.
        expected: u32,
    },
    /// A standalone unit's shape hash differs from this reader's derived hash, even though its
    /// schema version was accepted. Mirrors the postcard unit header gate.
    UnsupportedWireShape {
        /// Shape hash encoded in the unit value.
        found: u64,
        /// Shape hash of this codec's type definitions.
        expected: u64,
    },
    /// A standalone unit failed the artifact referential-integrity validator.
    Invalid(HirArtifactError),
    /// The package value carries a package schema version this codec does not support (fail-closed,
    /// mirrors `FhirPackageError`).
    UnsupportedPackageSchemaVersion {
        /// Rejected envelope version; values above `u32::MAX` are reported as `u32::MAX`.
        found: u32,
        /// Version this codec accepts.
        expected: u32,
    },
    /// The package value failed a package-level gate: recognized legacy prefix, embedded-unit
    /// version/shape, unit validation, source-hash consistency, or the module/dependency/link-table
    /// checks shared with the postcard path.
    InvalidPackage(crate::package::FhirPackageError),
}

impl std::fmt::Display for MsgpackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Encode(detail) => write!(f, "msgpack encode failed: {detail}"),
            Self::Truncated => write!(f, "truncated msgpack unit value: unexpected end of data"),
            Self::Decode(detail) => write!(f, "malformed msgpack unit value: {detail}"),
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported msgpack unit schema version {found} (expected {expected})"
            ),
            Self::UnsupportedWireShape { found, expected } => write!(
                f,
                "msgpack unit wire shape {found:#018x} differs from this build's {expected:#018x} \
                 (a serialized type changed without a schema version bump); rebuild the artifact"
            ),
            Self::Invalid(inner) => write!(f, "invalid msgpack artifact: {inner}"),
            Self::UnsupportedPackageSchemaVersion { found, expected } => write!(
                f,
                "unsupported msgpack package schema version {found} (expected {expected})"
            ),
            Self::InvalidPackage(inner) => write!(f, "invalid msgpack package: {inner}"),
        }
    }
}

impl std::error::Error for MsgpackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid(inner) => Some(inner),
            Self::InvalidPackage(inner) => Some(inner),
            _ => None,
        }
    }
}

impl From<FhirPackageError> for MsgpackError {
    fn from(inner: FhirPackageError) -> Self {
        Self::InvalidPackage(inner)
    }
}

impl serde::ser::Error for MsgpackError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self::Encode(msg.to_string())
    }
}

impl serde::de::Error for MsgpackError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self::Decode(msg.to_string())
    }
}

// ---------------------------------------------------------------------------
// Owned `MessagePack` value tree
// ---------------------------------------------------------------------------

/// Owned syntax tree between byte parsing and typed serde decoding.
///
/// Map entries retain input order and duplicate keys; validation is deferred to field lookup and
/// serde visitors. Strings and byte buffers are owned, so returned artifacts do not borrow input.
/// Integer variants retain the parsed opcode family, not its original width: re-encoding may
/// shorten a nonminimal integer or container header without changing the represented value.
#[derive(Debug, Clone, PartialEq)]
enum Value {
    Nil,
    Bool(bool),
    Uint(u64),
    Int(i64),
    /// The project `i128` extension (`I128_EXT_TYPE`); never a plain `int`.
    Int128(i128),
    F32(f32),
    F64(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
}

impl Value {
    /// Parses one complete `MessagePack` document; trailing bytes are rejected.
    fn from_bytes(bytes: &[u8]) -> Result<Self, MsgpackError> {
        let mut pos = 0;
        let value = read_value(bytes, &mut pos, 0)?;
        if pos != bytes.len() {
            return Err(MsgpackError::Decode(format!(
                "{} trailing byte(s) after msgpack value",
                bytes.len() - pos
            )));
        }
        Ok(value)
    }
}

// ---------------------------------------------------------------------------
// Writer primitives (big-endian, minimal-width per the `MessagePack` spec)
// ---------------------------------------------------------------------------

/// Emit the smallest unsigned opcode that holds `n`, including positive fixint.
fn write_uint(out: &mut Vec<u8>, n: u64) {
    let bytes = n.to_be_bytes();
    if n <= 0x7f {
        out.push(bytes[7]);
    } else if u8::try_from(n).is_ok() {
        out.push(0xcc);
        out.push(bytes[7]);
    } else if u16::try_from(n).is_ok() {
        out.push(0xcd);
        out.extend_from_slice(&bytes[6..8]);
    } else if u32::try_from(n).is_ok() {
        out.push(0xce);
        out.extend_from_slice(&bytes[4..8]);
    } else {
        out.push(0xcf);
        out.extend_from_slice(&bytes);
    }
}

/// Emit signed opcodes even for nonnegative values so field signedness survives encoding. Negative
/// fixint is used only for -32 through -1; nonnegative signed values start with int8.
fn write_int(out: &mut Vec<u8>, n: i64) {
    if (-32..0).contains(&n) {
        // Negative fixint 0xe0..=0xff is the low byte of -32..=-1 itself.
        out.push(n.to_be_bytes()[7]);
    } else if i8::try_from(n).is_ok() {
        out.push(0xd0);
        out.extend_from_slice(&n.to_be_bytes()[7..8]);
    } else if i16::try_from(n).is_ok() {
        out.push(0xd1);
        out.extend_from_slice(&n.to_be_bytes()[6..8]);
    } else if i32::try_from(n).is_ok() {
        out.push(0xd2);
        out.extend_from_slice(&n.to_be_bytes()[4..8]);
    } else {
        out.push(0xd3);
        out.extend_from_slice(&n.to_be_bytes());
    }
}

/// Signed 128-bit integer as the `I128_EXT_TYPE` `fixext 16` value.
fn write_i128(out: &mut Vec<u8>, n: i128) {
    out.push(0xd8);
    out.push(I128_EXT_TYPE);
    out.extend_from_slice(&n.to_be_bytes());
}

/// Preserve the source float width and IEEE bit pattern rather than choosing an integer opcode.
fn write_f32(out: &mut Vec<u8>, n: f32) {
    out.push(0xca);
    out.extend_from_slice(&n.to_be_bytes());
}

/// Preserve all 64 float bits, including non-finite payloads; no finite-value policy is applied.
fn write_f64(out: &mut Vec<u8>, n: f64) {
    out.push(0xcb);
    out.extend_from_slice(&n.to_be_bytes());
}

/// Low byte of a length already known to fit one byte.
fn len_byte(len: u32) -> u8 {
    len.to_be_bytes()[3]
}

/// Low two bytes (big-endian) of a length already known to fit a `u16`.
fn len_u16_be(len: u32) -> [u8; 2] {
    let bytes = len.to_be_bytes();
    [bytes[2], bytes[3]]
}

/// Prefix a UTF-8 string by byte length, rejecting lengths outside `MessagePack`'s `u32` range.
fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), MsgpackError> {
    let len = u32::try_from(s.len())
        .map_err(|_| MsgpackError::Encode("string length exceeds msgpack u32".to_string()))?;
    if len <= 31 {
        out.push(0xa0 | len_byte(len));
    } else if len <= 0xff {
        out.push(0xd9);
        out.push(len_byte(len));
    } else if len <= 0xffff {
        out.push(0xda);
        out.extend_from_slice(&len_u16_be(len));
    } else {
        out.push(0xdb);
        out.extend_from_slice(&len.to_be_bytes());
    }
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Encode an explicit serde byte payload as `bin`, not as an integer array; reject oversized
/// lengths.
fn write_bin(out: &mut Vec<u8>, b: &[u8]) -> Result<(), MsgpackError> {
    let len = u32::try_from(b.len())
        .map_err(|_| MsgpackError::Encode("byte length exceeds msgpack u32".to_string()))?;
    if len <= 0xff {
        out.push(0xc4);
        out.push(len_byte(len));
    } else if len <= 0xffff {
        out.push(0xc5);
        out.extend_from_slice(&len_u16_be(len));
    } else {
        out.push(0xc6);
        out.extend_from_slice(&len.to_be_bytes());
    }
    out.extend_from_slice(b);
    Ok(())
}

/// Prefix a known element count with the smallest array header; reject counts above `u32::MAX`.
fn write_array_len(out: &mut Vec<u8>, len: usize) -> Result<(), MsgpackError> {
    let len = u32::try_from(len)
        .map_err(|_| MsgpackError::Encode("array length exceeds msgpack u32".to_string()))?;
    if len <= 15 {
        out.push(0x90 | len_byte(len));
    } else if len <= 0xffff {
        out.push(0xdc);
        out.extend_from_slice(&len_u16_be(len));
    } else {
        out.push(0xdd);
        out.extend_from_slice(&len.to_be_bytes());
    }
    Ok(())
}

/// Prefix a known pair count with the smallest map header; callers supply exactly that many pairs.
fn write_map_len(out: &mut Vec<u8>, len: usize) -> Result<(), MsgpackError> {
    let len = u32::try_from(len)
        .map_err(|_| MsgpackError::Encode("map length exceeds msgpack u32".to_string()))?;
    if len <= 15 {
        out.push(0x80 | len_byte(len));
    } else if len <= 0xffff {
        out.push(0xde);
        out.extend_from_slice(&len_u16_be(len));
    } else {
        out.push(0xdf);
        out.extend_from_slice(&len.to_be_bytes());
    }
    Ok(())
}

/// Serializes a `Value` tree back to bytes (test seam for wire-shape pins).
#[cfg(test)]
fn write_value(out: &mut Vec<u8>, value: &Value) -> Result<(), MsgpackError> {
    match value {
        Value::Nil => out.push(0xc0),
        Value::Bool(b) => out.push(if *b { 0xc3 } else { 0xc2 }),
        Value::Uint(n) => write_uint(out, *n),
        Value::Int(n) => write_int(out, *n),
        Value::Int128(n) => write_i128(out, *n),
        Value::F32(n) => write_f32(out, *n),
        Value::F64(n) => write_f64(out, *n),
        Value::Str(s) => write_str(out, s)?,
        Value::Bin(b) => write_bin(out, b)?,
        Value::Array(items) => {
            write_array_len(out, items.len())?;
            for item in items {
                write_value(out, item)?;
            }
        }
        Value::Map(entries) => {
            write_map_len(out, entries.len())?;
            for (key, val) in entries {
                write_value(out, key)?;
                write_value(out, val)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Reader primitives
// ---------------------------------------------------------------------------

/// Advance only after a marker byte is available; an exhausted input is `Truncated`.
fn read_u8(bytes: &[u8], pos: &mut usize) -> Result<u8, MsgpackError> {
    let b = *bytes.get(*pos).ok_or(MsgpackError::Truncated)?;
    *pos += 1;
    Ok(b)
}

/// Read a fixed-width scalar body with checked end arithmetic, advancing only on success.
fn read_exact<const N: usize>(bytes: &[u8], pos: &mut usize) -> Result<[u8; N], MsgpackError> {
    let end = pos
        .checked_add(N)
        .ok_or_else(|| MsgpackError::Decode("length overflow".to_string()))?;
    let slice = bytes.get(*pos..end).ok_or(MsgpackError::Truncated)?;
    let mut buf = [0u8; N];
    buf.copy_from_slice(slice);
    *pos = end;
    Ok(buf)
}

/// Decode a marker-selected unsigned width into `usize`, checking host representability. Also used
/// for unsigned scalar bodies, not just collection lengths: on a narrower host this rejects
/// otherwise valid `uint64` scalars above `usize::MAX`, including header hashes.
fn read_len(bytes: &[u8], pos: &mut usize, marker: u8) -> Result<usize, MsgpackError> {
    // Byte widths: bin8/uint8/str8 → 1; bin16/uint16/str16/array16/map16 → 2;
    // bin32/uint32/str32/array32/map32 → 4; uint64 → 8.
    let len = match marker {
        0xc4 | 0xcc | 0xd9 => u64::from(u8::from_be_bytes(read_exact::<1>(bytes, pos)?)),
        0xc5 | 0xcd | 0xda | 0xdc | 0xde => {
            u64::from(u16::from_be_bytes(read_exact::<2>(bytes, pos)?))
        }
        0xc6 | 0xce | 0xdb | 0xdd | 0xdf => {
            u64::from(u32::from_be_bytes(read_exact::<4>(bytes, pos)?))
        }
        0xcf => u64::from_be_bytes(read_exact::<8>(bytes, pos)?),
        _ => return Err(MsgpackError::Decode("not a length marker".to_string())),
    };
    usize::try_from(len).map_err(|_| MsgpackError::Decode("length exceeds usize".to_string()))
}

/// Parse one supported value at the cursor, enforcing the recursive depth bound. Containers
/// preserve input order; unsupported extension families and markers fail rather than being skipped.
/// Cursor state on failure is not rolled back, so callers abandon the parse. Nonminimal opcode
/// widths are accepted: canonical writer output is not a prerequisite for decoding.
fn read_value(bytes: &[u8], pos: &mut usize, depth: usize) -> Result<Value, MsgpackError> {
    if depth > MAX_DEPTH {
        return Err(MsgpackError::Decode("nesting depth exceeded".to_string()));
    }
    let marker = read_u8(bytes, pos)?;
    match marker {
        0x00..=0x7f => Ok(Value::Uint(u64::from(marker))),
        0xe0..=0xff => Ok(Value::Int(i64::from(i8::from_ne_bytes([marker])))),
        0x80..=0x8f => read_map(bytes, pos, usize::from(marker & 0x0f), depth),
        0x90..=0x9f => read_array(bytes, pos, usize::from(marker & 0x0f), depth),
        0xa0..=0xbf => read_str(bytes, pos, usize::from(marker & 0x1f)),
        0xc0 => Ok(Value::Nil),
        0xc2 => Ok(Value::Bool(false)),
        0xc3 => Ok(Value::Bool(true)),
        0xc4..=0xc6 => {
            let len = read_len(bytes, pos, marker)?;
            Ok(Value::Bin(read_body(bytes, pos, len)?.to_vec()))
        }
        0xca => Ok(Value::F32(f32::from_be_bytes(read_exact::<4>(bytes, pos)?))),
        0xcb => Ok(Value::F64(f64::from_be_bytes(read_exact::<8>(bytes, pos)?))),
        0xcc..=0xcf => Ok(Value::Uint(read_len(bytes, pos, marker)? as u64)),
        0xd0 => Ok(Value::Int(i64::from(i8::from_be_bytes(read_exact::<1>(
            bytes, pos,
        )?)))),
        0xd1 => Ok(Value::Int(i64::from(i16::from_be_bytes(read_exact::<2>(
            bytes, pos,
        )?)))),
        0xd2 => Ok(Value::Int(i64::from(i32::from_be_bytes(read_exact::<4>(
            bytes, pos,
        )?)))),
        0xd3 => Ok(Value::Int(i64::from_be_bytes(read_exact::<8>(bytes, pos)?))),
        0xd8 => {
            let ext_type = read_u8(bytes, pos)?;
            if ext_type != I128_EXT_TYPE {
                return Err(MsgpackError::Decode(format!(
                    "unsupported msgpack extension type {ext_type}"
                )));
            }
            Ok(Value::Int128(i128::from_be_bytes(read_exact::<16>(
                bytes, pos,
            )?)))
        }
        0xd9..=0xdb => {
            let len = read_len(bytes, pos, marker)?;
            read_str(bytes, pos, len)
        }
        0xdc | 0xdd => {
            let len = read_len(bytes, pos, marker)?;
            read_array(bytes, pos, len, depth)
        }
        0xde | 0xdf => {
            let len = read_len(bytes, pos, marker)?;
            read_map(bytes, pos, len, depth)
        }
        _ => Err(MsgpackError::Decode(format!(
            "unsupported msgpack marker 0x{marker:02x}"
        ))),
    }
}

/// Borrows the next `len` bytes and advances `pos`; a short tail is a truncation error.
fn read_body<'b>(bytes: &'b [u8], pos: &mut usize, len: usize) -> Result<&'b [u8], MsgpackError> {
    let body = bytes
        .get(*pos..pos.saturating_add(len))
        .ok_or(MsgpackError::Truncated)?;
    *pos += len;
    Ok(body)
}

/// Require valid UTF-8 for `str`; opaque bytes must use the separate `bin` representation.
fn read_str(bytes: &[u8], pos: &mut usize, len: usize) -> Result<Value, MsgpackError> {
    let body = read_body(bytes, pos, len)?;
    let s = std::str::from_utf8(body)
        .map_err(|_| MsgpackError::Decode("msgpack str is not UTF-8".to_string()))?;
    Ok(Value::Str(s.to_string()))
}

/// Build an ordered array while allocating initially for at most 1024 elements. A hostile declared
/// count must not cause a huge allocation before any elements are read; successful elements can
/// still grow the vector without a total size budget.
fn read_array(
    bytes: &[u8],
    pos: &mut usize,
    len: usize,
    depth: usize,
) -> Result<Value, MsgpackError> {
    let mut items = Vec::with_capacity(len.min(1024));
    for _ in 0..len {
        items.push(read_value(bytes, pos, depth + 1)?);
    }
    Ok(Value::Array(items))
}

/// Build ordered key/value pairs with bounded initial reservation, retaining duplicate keys.
/// Generic serde maps can have non-string keys; named struct/enum constraints are applied later.
fn read_map(
    bytes: &[u8],
    pos: &mut usize,
    len: usize,
    depth: usize,
) -> Result<Value, MsgpackError> {
    let mut entries = Vec::with_capacity(len.min(1024));
    for _ in 0..len {
        let key = read_value(bytes, pos, depth + 1)?;
        let val = read_value(bytes, pos, depth + 1)?;
        entries.push((key, val));
    }
    Ok(Value::Map(entries))
}

// ---------------------------------------------------------------------------
// Generic serde Serializer over `MessagePack` bytes
// ---------------------------------------------------------------------------

/// Serde adapter that appends to one buffer; it trusts serde's declared compound lengths. Codec
/// entry points discard the buffer on error rather than exposing a partially written value.
///
/// Sequences and maps must provide `Some(len)` up front; `None` is an encoding error, not a request
/// to buffer and count children. Compound `end` methods do not check the declared count. Struct
/// variants reserve the `tag` key, so payload fields must not use that name. Bare-payload options
/// cannot distinguish `Some(())` or `Some(None)` from `None`; schema types must avoid that
/// ambiguity. The adapter inherits serde's human-readable default, whereas `Value` decoding reports
/// false; a custom serde implementation that branches on that flag need not round-trip.
struct Serializer<'a> {
    out: &'a mut Vec<u8>,
}

impl Serializer<'_> {
    /// Reborrow the shared output buffer for a child without adding a wrapper value.
    fn elem<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), MsgpackError> {
        value.serialize(Serializer {
            out: &mut *self.out,
        })
    }
}

/// Drives element/field serialization into the same output buffer for every serde compound kind
/// (seq, tuple, map, struct, struct variant).
struct Compound<'a> {
    out: &'a mut Vec<u8>,
}

impl Compound<'_> {
    /// Reborrow the shared output buffer for a child without adding a wrapper value.
    fn elem<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), MsgpackError> {
        value.serialize(Serializer {
            out: &mut *self.out,
        })
    }
}

impl<'a> serde::Serializer for Serializer<'a> {
    type Ok = ();
    type Error = MsgpackError;
    type SerializeSeq = Compound<'a>;
    type SerializeTuple = Compound<'a>;
    type SerializeTupleStruct = Compound<'a>;
    type SerializeTupleVariant = Compound<'a>;
    type SerializeMap = Compound<'a>;
    type SerializeStruct = Compound<'a>;
    type SerializeStructVariant = Compound<'a>;

    fn serialize_bool(self, v: bool) -> Result<(), MsgpackError> {
        (*self.out).push(if v { 0xc3 } else { 0xc2 });
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> Result<(), MsgpackError> {
        write_int(&mut *self.out, i64::from(v));
        Ok(())
    }
    fn serialize_i16(self, v: i16) -> Result<(), MsgpackError> {
        write_int(&mut *self.out, i64::from(v));
        Ok(())
    }
    fn serialize_i32(self, v: i32) -> Result<(), MsgpackError> {
        write_int(&mut *self.out, i64::from(v));
        Ok(())
    }
    fn serialize_i64(self, v: i64) -> Result<(), MsgpackError> {
        write_int(&mut *self.out, v);
        Ok(())
    }
    fn serialize_i128(self, v: i128) -> Result<(), MsgpackError> {
        write_i128(&mut *self.out, v);
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> Result<(), MsgpackError> {
        write_uint(&mut *self.out, u64::from(v));
        Ok(())
    }
    fn serialize_u16(self, v: u16) -> Result<(), MsgpackError> {
        write_uint(&mut *self.out, u64::from(v));
        Ok(())
    }
    fn serialize_u32(self, v: u32) -> Result<(), MsgpackError> {
        write_uint(&mut *self.out, u64::from(v));
        Ok(())
    }
    fn serialize_u64(self, v: u64) -> Result<(), MsgpackError> {
        write_uint(&mut *self.out, v);
        Ok(())
    }

    fn serialize_f32(self, v: f32) -> Result<(), MsgpackError> {
        write_f32(&mut *self.out, v);
        Ok(())
    }
    fn serialize_f64(self, v: f64) -> Result<(), MsgpackError> {
        write_f64(&mut *self.out, v);
        Ok(())
    }

    fn serialize_char(self, v: char) -> Result<(), MsgpackError> {
        let mut buf = [0u8; 4];
        write_str(&mut *self.out, v.encode_utf8(&mut buf))
    }

    fn serialize_str(self, v: &str) -> Result<(), MsgpackError> {
        write_str(&mut *self.out, v)
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<(), MsgpackError> {
        write_bin(&mut *self.out, v)
    }

    fn serialize_none(self) -> Result<(), MsgpackError> {
        (*self.out).push(0xc0);
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(mut self, value: &T) -> Result<(), MsgpackError> {
        self.elem(value)
    }

    fn serialize_unit(self) -> Result<(), MsgpackError> {
        (*self.out).push(0xc0);
        Ok(())
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), MsgpackError> {
        (*self.out).push(0xc0);
        Ok(())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant_name: &'static str,
    ) -> Result<(), MsgpackError> {
        write_map_len(&mut *self.out, 1)?;
        write_str(&mut *self.out, "tag")?;
        write_str(&mut *self.out, variant_name)
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        mut self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), MsgpackError> {
        self.elem(value)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        mut self,
        _name: &'static str,
        _index: u32,
        variant_name: &'static str,
        value: &T,
    ) -> Result<(), MsgpackError> {
        write_map_len(&mut *self.out, 2)?;
        write_str(&mut *self.out, "tag")?;
        write_str(&mut *self.out, variant_name)?;
        write_str(&mut *self.out, "value")?;
        self.elem(value)
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Compound<'a>, MsgpackError> {
        // The header precedes its children; unknown counts cannot be streamed into this format
        // without a separate buffering or backpatching protocol.
        write_array_len(
            &mut *self.out,
            len.ok_or_else(|| {
                MsgpackError::Encode("msgpack requires a sequence length".to_string())
            })?,
        )?;
        Ok(Compound { out: self.out })
    }

    fn serialize_tuple(self, len: usize) -> Result<Compound<'a>, MsgpackError> {
        write_array_len(&mut *self.out, len)?;
        Ok(Compound { out: self.out })
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Compound<'a>, MsgpackError> {
        write_array_len(&mut *self.out, len)?;
        Ok(Compound { out: self.out })
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant_name: &'static str,
        len: usize,
    ) -> Result<Compound<'a>, MsgpackError> {
        write_map_len(&mut *self.out, 2)?;
        write_str(&mut *self.out, "tag")?;
        write_str(&mut *self.out, variant_name)?;
        write_str(&mut *self.out, "value")?;
        write_array_len(&mut *self.out, len)?;
        Ok(Compound { out: self.out })
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Compound<'a>, MsgpackError> {
        write_map_len(
            &mut *self.out,
            len.ok_or_else(|| MsgpackError::Encode("msgpack requires a map length".to_string()))?,
        )?;
        Ok(Compound { out: self.out })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Compound<'a>, MsgpackError> {
        write_map_len(&mut *self.out, len)?;
        Ok(Compound { out: self.out })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant_name: &'static str,
        len: usize,
    ) -> Result<Compound<'a>, MsgpackError> {
        // The tag shares the payload map, so its extra pair must be included in the header.
        // Checked addition keeps an invalid serde field count from wrapping into a shorter map.
        write_map_len(
            &mut *self.out,
            len.checked_add(1).ok_or_else(|| {
                MsgpackError::Encode("struct variant field count overflow".to_string())
            })?,
        )?;
        write_str(&mut *self.out, "tag")?;
        write_str(&mut *self.out, variant_name)?;
        Ok(Compound { out: self.out })
    }
}

impl SerializeSeq for Compound<'_> {
    type Ok = ();
    type Error = MsgpackError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), MsgpackError> {
        self.elem(value)
    }
    fn end(self) -> Result<(), MsgpackError> {
        Ok(())
    }
}

impl SerializeTuple for Compound<'_> {
    type Ok = ();
    type Error = MsgpackError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), MsgpackError> {
        self.elem(value)
    }
    fn end(self) -> Result<(), MsgpackError> {
        Ok(())
    }
}

impl SerializeTupleStruct for Compound<'_> {
    type Ok = ();
    type Error = MsgpackError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), MsgpackError> {
        self.elem(value)
    }
    fn end(self) -> Result<(), MsgpackError> {
        Ok(())
    }
}

impl SerializeTupleVariant for Compound<'_> {
    type Ok = ();
    type Error = MsgpackError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), MsgpackError> {
        self.elem(value)
    }
    fn end(self) -> Result<(), MsgpackError> {
        Ok(())
    }
}

impl SerializeMap for Compound<'_> {
    type Ok = ();
    type Error = MsgpackError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), MsgpackError> {
        self.elem(key)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), MsgpackError> {
        self.elem(value)
    }
    fn end(self) -> Result<(), MsgpackError> {
        Ok(())
    }
}

impl SerializeStruct for Compound<'_> {
    type Ok = ();
    type Error = MsgpackError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), MsgpackError> {
        write_str(&mut *self.out, key)?;
        self.elem(value)
    }
    fn end(self) -> Result<(), MsgpackError> {
        Ok(())
    }
}

impl SerializeStructVariant for Compound<'_> {
    type Ok = ();
    type Error = MsgpackError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), MsgpackError> {
        write_str(&mut *self.out, key)?;
        self.elem(value)
    }
    fn end(self) -> Result<(), MsgpackError> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Generic serde Deserializer over the Value tree
// ---------------------------------------------------------------------------

impl Value {
    /// Accept either integer opcode family when its value fits `i64`; do not coerce floats/i128.
    fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(n) => Some(*n),
            Value::Uint(n) => i64::try_from(*n).ok(),
            _ => None,
        }
    }

    /// Accept unsigned or nonnegative signed integer values, but never floats or the i128
    /// extension.
    fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Uint(n) => Some(*n),
            Value::Int(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }

    /// Refuse positional struct/enum encodings while retaining map entry order for the visitor.
    fn expect_map(self, expected: &str) -> Result<Vec<(Value, Value)>, MsgpackError> {
        match self {
            Value::Map(entries) => Ok(entries),
            other => Err(MsgpackError::Decode(format!(
                "expected a map for {expected}, found {other:?}"
            ))),
        }
    }
}

/// Owned sequence cursor; exhaustion reports `None`, and tuple length is checked before visiting.
struct SeqDeserializer {
    iter: std::vec::IntoIter<Value>,
}

impl<'de> SeqAccess<'de> for SeqDeserializer {
    type Error = MsgpackError;
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, MsgpackError> {
        match self.iter.next() {
            Some(value) => Ok(Some(seed.deserialize(value)?)),
            None => Ok(None),
        }
    }
    fn size_hint(&self) -> Option<usize> {
        Some(self.iter.len())
    }
}

/// Split each owned pair into serde's key-then-value protocol. `pending_value == None` means no
/// unread value is staged; requesting one then is an error. Visitors must consume each staged value
/// before asking for the next key.
struct MapDeserializer {
    iter: std::vec::IntoIter<(Value, Value)>,
    pending_value: Option<Value>,
}

impl<'de> MapAccess<'de> for MapDeserializer {
    type Error = MsgpackError;
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, MsgpackError> {
        match self.iter.next() {
            Some((key, value)) => {
                self.pending_value = Some(value);
                Ok(Some(seed.deserialize(key)?))
            }
            None => Ok(None),
        }
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, MsgpackError> {
        let value = self
            .pending_value
            .take()
            .ok_or_else(|| MsgpackError::Decode("map value requested before key".to_string()))?;
        seed.deserialize(value)
    }
}

/// Variant name removed from `tag`, with the remaining map left for payload interpretation.
struct EnumDeserializer {
    tag: String,
    entries: Vec<(Value, Value)>,
}

impl<'de> EnumAccess<'de> for EnumDeserializer {
    type Error = MsgpackError;
    type Variant = VariantDeserializer;
    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, VariantDeserializer), MsgpackError> {
        let variant = seed.deserialize(Value::Str(self.tag))?;
        Ok((
            variant,
            VariantDeserializer {
                entries: self.entries,
            },
        ))
    }
}

/// Interpret remaining enum entries according to the variant kind chosen by serde. Unit variants
/// require no entries; struct variants visit the whole remaining map. Tuple/newtype variants use
/// the first `value` entry and ignore other payload entries; this is not strict enum-key
/// validation.
struct VariantDeserializer {
    entries: Vec<(Value, Value)>,
}

impl VariantDeserializer {
    /// Extract the first `value` payload for a tuple/newtype variant; extra entries are not
    /// checked.
    fn take_value(self) -> Result<Value, MsgpackError> {
        self.entries
            .into_iter()
            .find(|(key, _)| matches!(key, Value::Str(k) if k == "value"))
            .map(|(_, value)| value)
            .ok_or_else(|| {
                MsgpackError::Decode(
                    "enum variant payload must ride under the \"value\" key".to_string(),
                )
            })
    }
}

impl<'de> VariantAccess<'de> for VariantDeserializer {
    type Error = MsgpackError;
    fn unit_variant(self) -> Result<(), MsgpackError> {
        if self.entries.is_empty() {
            Ok(())
        } else {
            Err(MsgpackError::Decode(
                "unexpected payload fields on a unit variant".to_string(),
            ))
        }
    }
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, MsgpackError> {
        seed.deserialize(self.take_value()?)
    }
    fn tuple_variant<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        self.take_value()?.deserialize_tuple(len, visitor)
    }
    fn struct_variant<V: Visitor<'de>>(
        self,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        visitor.visit_map(MapDeserializer {
            iter: self.entries.into_iter(),
            pending_value: None,
        })
    }
}

// Typed decoding does not coerce integers to floats. Integer opcode signedness is accepted when
// representable, and serde's primitive visitors enforce narrower widths. Only the extension can
// decode as i128. Unknown-field and duplicate-field policy otherwise belongs to each serde visitor.
impl<'de> Deserializer<'de> for Value {
    type Error = MsgpackError;

    fn is_human_readable(&self) -> bool {
        false
    }

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Nil => visitor.visit_unit(),
            Value::Bool(b) => visitor.visit_bool(b),
            Value::Uint(n) => visitor.visit_u64(n),
            Value::Int(n) => visitor.visit_i64(n),
            Value::Int128(n) => visitor.visit_i128(n),
            Value::F32(n) => visitor.visit_f32(n),
            Value::F64(n) => visitor.visit_f64(n),
            Value::Str(s) => visitor.visit_string(s),
            Value::Bin(b) => visitor.visit_byte_buf(b),
            Value::Array(items) => visitor.visit_seq(SeqDeserializer {
                iter: items.into_iter(),
            }),
            Value::Map(entries) => visitor.visit_map(MapDeserializer {
                iter: entries.into_iter(),
                pending_value: None,
            }),
        }
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Bool(b) => visitor.visit_bool(b),
            other => Err(MsgpackError::Decode(format!(
                "expected a bool, found {other:?}"
            ))),
        }
    }

    fn deserialize_i8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_i64(visitor)
    }
    fn deserialize_i16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_i64(visitor)
    }
    fn deserialize_i32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_i64(visitor)
    }
    fn deserialize_i64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self.as_i64() {
            Some(n) => visitor.visit_i64(n),
            None => Err(MsgpackError::Decode(format!(
                "expected an int, found {self:?}"
            ))),
        }
    }

    fn deserialize_i128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Int128(n) => visitor.visit_i128(n),
            other => Err(MsgpackError::Decode(format!(
                "expected an i128 extension value, found {other:?}"
            ))),
        }
    }

    fn deserialize_u8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_u64(visitor)
    }
    fn deserialize_u16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_u64(visitor)
    }
    fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_u64(visitor)
    }
    fn deserialize_u64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self.as_u64() {
            Some(n) => visitor.visit_u64(n),
            None => Err(MsgpackError::Decode(format!(
                "expected a uint, found {self:?}"
            ))),
        }
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::F32(n) => visitor.visit_f32(n),
            Value::F64(n) => visitor.visit_f64(n),
            other => Err(MsgpackError::Decode(format!(
                "expected a float, found {other:?}"
            ))),
        }
    }

    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::F32(n) => visitor.visit_f32(n),
            Value::F64(n) => visitor.visit_f64(n),
            other => Err(MsgpackError::Decode(format!(
                "expected a float, found {other:?}"
            ))),
        }
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Str(s) => {
                let mut chars = s.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) => visitor.visit_char(c),
                    _ => Err(MsgpackError::Decode(format!(
                        "expected a single-char str, found {s:?}"
                    ))),
                }
            }
            other => Err(MsgpackError::Decode(format!(
                "expected a char, found {other:?}"
            ))),
        }
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_string(visitor)
    }

    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Str(s) => visitor.visit_string(s),
            other => Err(MsgpackError::Decode(format!(
                "expected a str, found {other:?}"
            ))),
        }
    }

    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_byte_buf(visitor)
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Bin(b) => visitor.visit_byte_buf(b),
            other => Err(MsgpackError::Decode(format!(
                "expected bin bytes, found {other:?}"
            ))),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Nil => visitor.visit_none(),
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Nil => visitor.visit_unit(),
            other => Err(MsgpackError::Decode(format!(
                "expected nil, found {other:?}"
            ))),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        match self {
            Value::Array(items) => visitor.visit_seq(SeqDeserializer {
                iter: items.into_iter(),
            }),
            other => Err(MsgpackError::Decode(format!(
                "expected an array, found {other:?}"
            ))),
        }
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        match &self {
            Value::Array(items) if items.len() == len => self.deserialize_seq(visitor),
            _ => Err(MsgpackError::Decode(format!(
                "expected a tuple of length {len}"
            ))),
        }
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        self.deserialize_tuple(len, visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        let entries = self.expect_map("a map value")?;
        visitor.visit_map(MapDeserializer {
            iter: entries.into_iter(),
            pending_value: None,
        })
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        let entries = self.expect_map("a struct value")?;
        visitor.visit_map(MapDeserializer {
            iter: entries.into_iter(),
            pending_value: None,
        })
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        let mut entries = self.expect_map("an enum value")?;
        let tag = entries
            .iter()
            .position(|(key, _)| matches!(key, Value::Str(k) if k == "tag"))
            .map(|at| entries.remove(at).1)
            .and_then(|value| match value {
                Value::Str(s) => Some(s),
                _ => None,
            })
            .ok_or_else(|| {
                MsgpackError::Decode(
                    "enum value must carry its variant name under the \"tag\" key".to_string(),
                )
            })?;
        visitor.visit_enum(EnumDeserializer { tag, entries })
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MsgpackError> {
        self.deserialize_string(visitor)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, MsgpackError> {
        // Parsing already consumed and checked this entire subtree, so ignoring an unknown field
        // here cannot leave unread bytes or bypass the parser's marker/depth checks.
        visitor.visit_unit()
    }
}

// ---------------------------------------------------------------------------
// Unit artifact DTO (named records for tuple-based side tables)
// ---------------------------------------------------------------------------

/// Replace one `(DefId, GpuBuiltinWire)` row with stable field names on the `MessagePack` wire.
#[derive(Serialize, Deserialize)]
struct GpuBuiltinEntryDto {
    def_id: DefId,
    builtin: GpuBuiltinWire,
}

/// Replace one `(DefId, FunctionFactWire)` row with a named definition/facts record.
#[derive(Serialize, Deserialize)]
struct FunctionFactEntryDto {
    def_id: DefId,
    facts: FunctionFactWire,
}

/// Function facts with named rows; `entry == None` retains the absence of entry-block facts.
#[derive(Serialize, Deserialize)]
struct FunctionFactTableDto {
    /// Definition/fact rows in the artifact's supplied order, not a lookup map or a new ID space.
    entries: Vec<FunctionFactEntryDto>,
    /// Facts for the optional executable entry block; `None` carries no entry facts.
    entry: Option<FunctionFactWire>,
}

/// Mirror of the artifact's fields with the two tuple-based side tables converted to named rows.
/// Other tuples inside HIR and companion tables remain arrays under the generic serializer.
/// Field declaration order determines writer order; header gates look keys up by name. Keep this
/// mirror and all three conversion implementations aligned with `HirArtifact`; the shape hash
/// traces that artifact, not this DTO, so it does not independently detect DTO-only drift.
#[derive(Serialize, Deserialize)]
struct HirArtifactDto {
    schema_version: u32,
    shape_hash: u64,
    source_identity: SourceIdentity,
    portable_policy: String,
    hir: HirModule,
    presentation: HirPresentation,
    cli_program: Option<CliProgramWire>,
    types: TypeTableSnapshot,
    authored_wide_int: Option<crate::AuthoredWideIntWire>,
    resolved_generic_calls: Vec<ResolvedGenericCall>,
    conversion_policy_verdicts: Vec<(radix_hir::HirId, u16)>,
    radix_lanes: Vec<RadixLaneEntryWire>,
    interner: Vec<String>,
    resolver: ResolverSnapshot,
    libraries: LibraryRegistry,
    function_facts: FunctionFactTableDto,
    callable_discipline: Vec<crate::CallableDisciplineWire>,
    resolved_uses: Vec<ResolvedUseWire>,
    analysis_stamp: u64,
    gpu_builtins: Vec<GpuBuiltinEntryDto>,
    capability_provenance: FunctionProvenanceTableWire,
    provider_units: BTreeMap<String, ProviderCarriageEntryWire>,
    shape_obligations: ShapeObligationTableWire,
    contract_roles: ContractRolesWire,
    kernel_requirements: KernelRequirementsWire,
    kernel_eligibility: crate::artifact::KernelEligibilityWire,
    tensor_edge_policies: TensorEdgePolicyTableWire,
    display_tokens: DisplayTokensWire,
    conversation_constructor: Option<DefId>,
    #[serde(default)]
    deprecations: radix_hir::HirDeprecationTable,
    discard_binding_exprs: Vec<radix_hir::HirId>,
}

impl From<HirArtifact> for HirArtifactDto {
    /// Consuming form: the package encode path has just decoded the unit and needs the DTO once, so
    /// its HIR and companion tables move rather than being cloned.
    fn from(artifact: HirArtifact) -> Self {
        Self {
            schema_version: artifact.schema_version,
            shape_hash: artifact.shape_hash,
            source_identity: artifact.source_identity,
            portable_policy: artifact.portable_policy,
            hir: artifact.hir,
            presentation: artifact.presentation,
            cli_program: artifact.cli_program,
            types: artifact.types,
            authored_wide_int: artifact.authored_wide_int,
            resolved_generic_calls: artifact.resolved_generic_calls,
            conversion_policy_verdicts: artifact.conversion_policy_verdicts,
            radix_lanes: artifact.radix_lanes,
            interner: artifact.interner,
            resolver: artifact.resolver,
            libraries: artifact.libraries,
            function_facts: FunctionFactTableDto {
                entries: artifact
                    .function_facts
                    .entries
                    .into_iter()
                    .map(|(def_id, facts)| FunctionFactEntryDto { def_id, facts })
                    .collect(),
                entry: artifact.function_facts.entry,
            },
            callable_discipline: artifact.callable_discipline,
            resolved_uses: artifact.resolved_uses,
            analysis_stamp: artifact.analysis_stamp,
            gpu_builtins: artifact
                .gpu_builtins
                .into_iter()
                .map(|(def_id, builtin)| GpuBuiltinEntryDto { def_id, builtin })
                .collect(),
            capability_provenance: artifact.capability_provenance,
            provider_units: artifact.provider_units,
            shape_obligations: artifact.shape_obligations,
            contract_roles: artifact.contract_roles,
            kernel_requirements: artifact.kernel_requirements,
            kernel_eligibility: artifact.kernel_eligibility,
            tensor_edge_policies: artifact.tensor_edge_policies,
            display_tokens: artifact.display_tokens,
            conversation_constructor: artifact.conversation_constructor,
            deprecations: artifact.deprecations,
            discard_binding_exprs: artifact.discard_binding_exprs,
        }
    }
}

impl From<&HirArtifact> for HirArtifactDto {
    /// Preserve the caller's artifact for standalone unit encoding, cloning the owned DTO fields.
    /// Tuple conversion preserves row order and definition identities without reanalysis.
    fn from(artifact: &HirArtifact) -> Self {
        Self {
            schema_version: artifact.schema_version,
            shape_hash: artifact.shape_hash,
            source_identity: artifact.source_identity.clone(),
            portable_policy: artifact.portable_policy.clone(),
            hir: artifact.hir.clone(),
            presentation: artifact.presentation.clone(),
            cli_program: artifact.cli_program.clone(),
            types: artifact.types.clone(),
            authored_wide_int: artifact.authored_wide_int,
            resolved_generic_calls: artifact.resolved_generic_calls.clone(),
            conversion_policy_verdicts: artifact.conversion_policy_verdicts.clone(),
            radix_lanes: artifact.radix_lanes.clone(),
            interner: artifact.interner.clone(),
            resolver: artifact.resolver.clone(),
            libraries: artifact.libraries.clone(),
            function_facts: FunctionFactTableDto {
                entries: artifact
                    .function_facts
                    .entries
                    .iter()
                    .map(|(def_id, facts)| FunctionFactEntryDto {
                        def_id: *def_id,
                        facts: facts.clone(),
                    })
                    .collect(),
                entry: artifact.function_facts.entry.clone(),
            },
            callable_discipline: artifact.callable_discipline.clone(),
            resolved_uses: artifact.resolved_uses.clone(),
            analysis_stamp: artifact.analysis_stamp,
            gpu_builtins: artifact
                .gpu_builtins
                .iter()
                .map(|(def_id, builtin)| GpuBuiltinEntryDto {
                    def_id: *def_id,
                    builtin: *builtin,
                })
                .collect(),
            capability_provenance: artifact.capability_provenance.clone(),
            provider_units: artifact.provider_units.clone(),
            shape_obligations: artifact.shape_obligations.clone(),
            contract_roles: artifact.contract_roles.clone(),
            kernel_requirements: artifact.kernel_requirements.clone(),
            kernel_eligibility: artifact.kernel_eligibility.clone(),
            tensor_edge_policies: artifact.tensor_edge_policies.clone(),
            display_tokens: artifact.display_tokens.clone(),
            conversation_constructor: artifact.conversation_constructor,
            deprecations: artifact.deprecations.clone(),
            discard_binding_exprs: artifact.discard_binding_exprs.clone(),
        }
    }
}

impl From<HirArtifactDto> for HirArtifact {
    /// Restore tuple side tables without remapping IDs; callers still owe the integrity checks.
    fn from(dto: HirArtifactDto) -> Self {
        Self {
            schema_version: dto.schema_version,
            shape_hash: dto.shape_hash,
            source_identity: dto.source_identity,
            portable_policy: dto.portable_policy,
            hir: dto.hir,
            presentation: dto.presentation,
            cli_program: dto.cli_program,
            types: dto.types,
            authored_wide_int: dto.authored_wide_int,
            resolved_generic_calls: dto.resolved_generic_calls,
            conversion_policy_verdicts: dto.conversion_policy_verdicts,
            radix_lanes: dto.radix_lanes,
            interner: dto.interner,
            resolver: dto.resolver,
            libraries: dto.libraries,
            function_facts: FunctionFactTableWire {
                entries: dto
                    .function_facts
                    .entries
                    .into_iter()
                    .map(|entry| (entry.def_id, entry.facts))
                    .collect(),
                entry: dto.function_facts.entry,
            },
            callable_discipline: dto.callable_discipline,
            resolved_uses: dto.resolved_uses,
            analysis_stamp: dto.analysis_stamp,
            gpu_builtins: dto
                .gpu_builtins
                .into_iter()
                .map(|entry| (entry.def_id, entry.builtin))
                .collect(),
            capability_provenance: dto.capability_provenance,
            provider_units: dto.provider_units,
            shape_obligations: dto.shape_obligations,
            contract_roles: dto.contract_roles,
            kernel_requirements: dto.kernel_requirements,
            kernel_eligibility: dto.kernel_eligibility,
            tensor_edge_policies: dto.tensor_edge_policies,
            display_tokens: dto.display_tokens,
            conversation_constructor: dto.conversation_constructor,
            deprecations: dto.deprecations,
            discard_binding_exprs: dto.discard_binding_exprs,
        }
    }
}

// ---------------------------------------------------------------------------
// Package DTO: envelope with nested named unit values
// ---------------------------------------------------------------------------

/// Package-wire module metadata with a nested unit map instead of postcard bytes. This keeps the
/// entire package inspectable as one `MessagePack` document, while `FhirPackageModule` can continue
/// to use the public postcard unit codec as its in-memory interchange form.
#[derive(Serialize, Deserialize)]
struct FhirPackageModuleDto {
    path: String,
    module_segments: Vec<String>,
    is_entry: bool,
    export_names: Vec<String>,
    local_links: Vec<LocalLinkWire>,
    library_imports: Vec<LibraryImportWire>,
    source_hash: String,
    /// Manifest version copy, retained independently of the nested artifact's own header.
    unit_schema_version: u32,
    /// Named unit value on the package wire, not a byte array or a package-global HIR arena.
    unit: HirArtifactDto,
}

/// Package wire shape: the envelope's named keys in declaration order (`package_schema_version`
/// first, the version prefix gate), modules carrying nested named unit values.
#[derive(Serialize, Deserialize)]
struct FhirPackageDto {
    package_schema_version: u32,
    identity: PackageIdentityWire,
    entry_path: String,
    entry_frontmatter: Option<String>,
    modules: Vec<FhirPackageModuleDto>,
    dependencies: Vec<PackageDependencyWire>,
}

impl FhirPackageDto {
    /// Decodes each module's postcard unit bytes and embeds it as a nested named value.
    /// Fail-closed: a module whose unit bytes do not decode through the unit codec's own gates
    /// cannot be embedded. Envelope versions, manifest copies, source hashes, and record order are
    /// copied unchecked; this is not package validation.
    fn from_package(pkg: &FhirPackage) -> Result<Self, MsgpackError> {
        let mut modules = Vec::with_capacity(pkg.modules.len());
        for module in &pkg.modules {
            let artifact = decode_unit_bytes(&module.unit).map_err(|error| {
                MsgpackError::Encode(format!(
                    "module `{}` unit failed to decode for embedding: {error}",
                    module.path
                ))
            })?;
            modules.push(FhirPackageModuleDto {
                path: module.path.clone(),
                module_segments: module.module_segments.clone(),
                is_entry: module.is_entry,
                export_names: module.export_names.clone(),
                local_links: module.local_links.clone(),
                library_imports: module.library_imports.clone(),
                source_hash: module.source_hash.clone(),
                unit_schema_version: module.unit_schema_version,
                unit: HirArtifactDto::from(artifact),
            });
        }
        Ok(Self {
            package_schema_version: pkg.package_schema_version,
            identity: pkg.identity.clone(),
            entry_path: pkg.entry_path.clone(),
            entry_frontmatter: pkg.entry_frontmatter.clone(),
            modules,
            dependencies: pkg.dependencies.clone(),
        })
    }

    /// Restore postcard unit storage after parsed-tree version/shape gates have already passed.
    /// Check each artifact's integrity and hash agreement before re-encoding; then apply shared
    /// module, dependency, and link checks. No partial package escapes a later failure.
    fn into_package(self) -> Result<FhirPackage, MsgpackError> {
        use crate::package::DecodedFhirPackageModule;

        let mut modules = Vec::with_capacity(self.modules.len());
        let mut decoded = Vec::with_capacity(self.modules.len());
        for module in self.modules {
            let mut artifact = HirArtifact::from(module.unit);
            let type_count = artifact.types.type_count();
            let interner_len = artifact.interner.len();
            validate_referential_integrity(&artifact, type_count, interner_len).map_err(
                |error| {
                    MsgpackError::InvalidPackage(FhirPackageError::MalformedUnit {
                        module: module.path.clone(),
                        detail: error.to_string(),
                    })
                },
            )?;
            // Re-derive step facts before the unit is re-encoded, so the
            // stored postcard bytes carry the same proven facts the
            // standalone unit decoder would return.
            crate::step_fact::normalize_range_step_facts(&mut artifact);
            if artifact.source_identity.content_hash != module.source_hash {
                return Err(MsgpackError::InvalidPackage(
                    FhirPackageError::MismatchedContentHash {
                        module: module.path.clone(),
                        expected: module.source_hash.clone(),
                        actual: artifact.source_identity.content_hash.clone(),
                    },
                ));
            }
            // The unit stays postcard bytes in the in-memory wire form (the
            // unit artifact's own codec); the nested named value is
            // re-encoded deterministically.
            let unit = encode_unit_bytes(&artifact).map_err(|error| {
                MsgpackError::Encode(format!(
                    "module `{}` unit failed to re-encode: {error}",
                    module.path
                ))
            })?;
            modules.push(FhirPackageModule {
                path: module.path.clone(),
                module_segments: module.module_segments.clone(),
                is_entry: module.is_entry,
                export_names: module.export_names.clone(),
                local_links: module.local_links.clone(),
                library_imports: module.library_imports.clone(),
                source_hash: module.source_hash.clone(),
                unit_schema_version: module.unit_schema_version,
                unit,
            });
            decoded.push(DecodedFhirPackageModule {
                path: module.path,
                module_segments: module.module_segments,
                is_entry: module.is_entry,
                export_names: module.export_names,
                local_links: module.local_links,
                library_imports: module.library_imports,
                unit: artifact,
            });
        }
        let pkg = FhirPackage {
            package_schema_version: self.package_schema_version,
            identity: self.identity,
            entry_path: self.entry_path,
            entry_frontmatter: self.entry_frontmatter,
            modules,
            dependencies: self.dependencies,
        };
        validate_identity(&pkg)?;
        validate_module_table(&pkg, &decoded)?;
        validate_dependencies(&pkg)?;
        validate_local_links(&pkg)?;
        Ok(pkg)
    }
}

/// Borrow the first matching string-keyed field, or report it missing. Duplicate rejection is not
/// done here; typed struct deserialization follows the header gates.
fn named_field<'a>(entries: &'a [(Value, Value)], key: &str) -> Result<&'a Value, MsgpackError> {
    entries
        .iter()
        .find(|(k, _)| matches!(k, Value::Str(s) if s == key))
        .map(|(_, v)| v)
        .ok_or_else(|| MsgpackError::Decode(format!("value must carry {key} as a named field")))
}

/// Version gates read from the parsed package value **before** payload deserialization (the
/// complete untyped tree has already been parsed):
///
/// 1. `package_schema_version` must equal [`PACKAGE_SCHEMA_VERSION`];
/// 2. every module's `unit_schema_version` manifest copy and its nested unit's own `schema_version`
///    must equal [`SCHEMA_VERSION`], with module attribution; each nested unit must also carry the
///    current shape hash.
fn gate_package_versions(value: &Value) -> Result<(), MsgpackError> {
    let Value::Map(entries) = value else {
        return Err(MsgpackError::Decode(
            "the package value must be a map of named fields".to_string(),
        ));
    };
    let found = named_field(entries, "package_schema_version")?
        .as_u64()
        .ok_or_else(|| MsgpackError::Decode("package_schema_version must be a uint".to_string()))?;
    if found != u64::from(PACKAGE_SCHEMA_VERSION) {
        return Err(MsgpackError::UnsupportedPackageSchemaVersion {
            found: u32::try_from(found).unwrap_or(u32::MAX),
            expected: PACKAGE_SCHEMA_VERSION,
        });
    }

    let modules = match named_field(entries, "modules")? {
        Value::Array(modules) => modules,
        other => {
            return Err(MsgpackError::Decode(format!(
                "modules must be an array, found {other:?}"
            )));
        }
    };
    for module in modules {
        gate_module_versions(module)?;
    }
    Ok(())
}

/// Gates one module record: the `unit_schema_version` manifest copy and the nested unit's own
/// `schema_version`, both read before payload deserialization, with module attribution. Then check
/// the nested shape hash. Version values outside `u32` remain mismatches, with `u32::MAX` used only
/// in the reported error.
fn gate_module_versions(module: &Value) -> Result<(), MsgpackError> {
    let module_entries = match module {
        Value::Map(entries) => entries,
        other => {
            return Err(MsgpackError::Decode(format!(
                "a module record must be a map, found {other:?}"
            )));
        }
    };
    let path = match named_field(module_entries, "path")? {
        Value::Str(path) => path.clone(),
        other => {
            return Err(MsgpackError::Decode(format!(
                "module path must be a str, found {other:?}"
            )));
        }
    };
    let manifest = named_field(module_entries, "unit_schema_version")?
        .as_u64()
        .ok_or_else(|| MsgpackError::Decode("unit_schema_version must be a uint".to_string()))?;
    if manifest != u64::from(SCHEMA_VERSION) {
        return Err(MsgpackError::InvalidPackage(
            FhirPackageError::UnsupportedUnitSchemaVersion {
                module: path,
                found: u32::try_from(manifest).unwrap_or(u32::MAX),
                expected: SCHEMA_VERSION,
            },
        ));
    }
    let unit_entries = match named_field(module_entries, "unit")? {
        Value::Map(entries) => entries,
        other => {
            return Err(MsgpackError::Decode(format!(
                "the embedded unit must be a nested named map, found {other:?}"
            )));
        }
    };
    let unit_version = named_field(unit_entries, "schema_version")?
        .as_u64()
        .ok_or_else(|| MsgpackError::Decode("unit schema_version must be a uint".to_string()))?;
    if unit_version != u64::from(SCHEMA_VERSION) {
        return Err(MsgpackError::InvalidPackage(
            FhirPackageError::UnsupportedUnitSchemaVersion {
                module: path,
                found: u32::try_from(unit_version).unwrap_or(u32::MAX),
                expected: SCHEMA_VERSION,
            },
        ));
    }
    // The derived wire-shape hash rides beside the version; a unit written by
    // a build whose serialized types differ fails closed with attribution.
    let unit_shape = named_field(unit_entries, "shape_hash")?
        .as_u64()
        .ok_or_else(|| MsgpackError::Decode("unit shape_hash must be a uint".to_string()))?;
    if unit_shape != wire_shape_hash() {
        return Err(MsgpackError::InvalidPackage(
            FhirPackageError::UnsupportedUnitWireShape {
                module: path,
                found: unit_shape,
                expected: wire_shape_hash(),
            },
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Legacy postcard rejection
// ---------------------------------------------------------------------------

/// Recognize an integer-shaped prefix with trailing payload as legacy, without decoding it.
///
/// Real version-1 postcard envelopes start with byte 1, whereas live packages start with a map.
/// This is a rejection classifier, not a general postcard varint parser: it also recognizes
/// `MessagePack` unsigned width markers and does not validate the following envelope bytes. Returns
/// `None` for map markers, incomplete/bare integers, and values outside `u32`.
fn legacy_postcard_version(bytes: &[u8]) -> Option<u32> {
    // Live maps cannot match these integer prefixes. Decide without a full tree parse that
    // would allocate an intermediate value only to discard it on the known legacy path.
    let (&marker, rest) = bytes.split_first()?;
    let (width, value) = match marker {
        0x00..=0x7f => (0usize, u64::from(marker)),
        0xcc => (1, u64::from(*rest.first()?)),
        0xcd => (
            2,
            u64::from(u16::from_be_bytes(rest.get(..2)?.try_into().ok()?)),
        ),
        0xce => (
            4,
            u64::from(u32::from_be_bytes(rest.get(..4)?.try_into().ok()?)),
        ),
        0xcf => (8, u64::from_be_bytes(rest.get(..8)?.try_into().ok()?)),
        _ => return None,
    };
    // A legacy envelope is never a single complete uint — the version
    // varint is only its prefix; a bare uint takes the ordinary
    // malformed path instead.
    if rest.len() > width {
        u32::try_from(value).ok()
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Public codec entry points
// ---------------------------------------------------------------------------

/// Serialize a standalone artifact as a named-field `MessagePack` value, without validation.
///
/// This internal alternative does not replace the public postcard unit codec. It clones the
/// artifact into a DTO and preserves its versions, shape hash, IDs, and row order as supplied. No
/// I/O occurs; success does not establish that a decoder will accept the artifact.
///
/// # Errors
///
/// Returns [`MsgpackError::Encode`] for unsupported data shapes or lengths above `u32::MAX`.
#[allow(dead_code)]
pub fn encode_msgpack(artifact: &HirArtifact) -> Result<Vec<u8>, MsgpackError> {
    let dto = HirArtifactDto::from(artifact);
    let mut out = Vec::new();
    dto.serialize(Serializer { out: &mut out })?;
    Ok(out)
}

/// Parse and validate a standalone named-field `MessagePack` artifact into owned portable data.
///
/// Reject trailing bytes, gate the parsed map's `schema_version` and `shape_hash`, deserialize the
/// DTO, then run the same referential-integrity validator as [`crate::decode()`]. No arena
/// reconstruction or semantic analysis occurs. Header key order is not an input requirement;
/// version gates occur after the complete untyped tree has been allocated. Accepted nonminimal
/// opcodes and ignored unknown fields mean decoding and re-encoding need not reproduce input bytes.
///
/// # Errors
///
/// Returns [`MsgpackError::Truncated`] for missing bytes and [`MsgpackError::Decode`] for syntax,
/// depth, unsigned scalars exceeding `usize::MAX`, or typed-shape failures. Header mismatches use
/// [`MsgpackError::UnsupportedSchemaVersion`] or [`MsgpackError::UnsupportedWireShape`]; artifact
/// integrity failures use [`MsgpackError::Invalid`]. No partial artifact is returned.
#[allow(dead_code)]
pub fn decode_msgpack(bytes: &[u8]) -> Result<HirArtifact, MsgpackError> {
    let value = Value::from_bytes(bytes)?;

    // Check compatibility before serde interprets the current payload layout; map key order
    // need not match the writer's order for this lookup.
    let Value::Map(version_entries) = &value else {
        return Err(MsgpackError::Decode(
            "the unit value must be a map of named fields".to_string(),
        ));
    };
    let found = version_entries
        .iter()
        .find(|(key, _)| matches!(key, Value::Str(k) if k == "schema_version"))
        .and_then(|(_, v)| v.as_u64())
        .ok_or_else(|| {
            MsgpackError::Decode(
                "unit value must carry schema_version as a named uint field".to_string(),
            )
        })?;
    if found != u64::from(SCHEMA_VERSION) {
        return Err(MsgpackError::UnsupportedSchemaVersion {
            found: u32::try_from(found).unwrap_or(u32::MAX),
            expected: SCHEMA_VERSION,
        });
    }

    // A matching version alone cannot detect an unversioned change to reachable artifact types.
    let found_shape = version_entries
        .iter()
        .find(|(key, _)| matches!(key, Value::Str(k) if k == "shape_hash"))
        .and_then(|(_, v)| v.as_u64())
        .ok_or_else(|| {
            MsgpackError::Decode(
                "unit value must carry shape_hash as a named uint field".to_string(),
            )
        })?;
    if found_shape != wire_shape_hash() {
        return Err(MsgpackError::UnsupportedWireShape {
            found: found_shape,
            expected: wire_shape_hash(),
        });
    }

    // Both header checks precede typed deserialization, preserving compatibility errors.
    let dto = HirArtifactDto::deserialize(value)?;

    // Sharing the validator keeps this codec from admitting references the postcard path refuses.
    let mut artifact = HirArtifact::from(dto);
    let type_count = artifact.types.type_count();
    let interner_len = artifact.interner.len();
    validate_referential_integrity(&artifact, type_count, interner_len)
        .map_err(MsgpackError::Invalid)?;
    // The step fact is producer data, not a proof: re-derive it from the
    // authored step so an unprovable wire claim cannot skip a runtime guard.
    crate::step_fact::normalize_range_step_facts(&mut artifact);

    Ok(artifact)
}

/// Serialize a package to the live named-field `MessagePack` envelope.
///
/// Each module's postcard unit bytes are decoded through [`crate::decode()`] and moved into a
/// nested named unit map, not a binary blob. Unit-local IDs and tables retain their identities. The
/// supplied envelope metadata, version, manifest copies, and record order are preserved unchecked:
/// the caller must stamp [`PACKAGE_SCHEMA_VERSION`] and provide a coherent, canonically ordered
/// package. A successful encode alone does not imply successful package decode.
///
/// Output is deterministic for a fixed input value. This function allocates the DTO and output
/// bytes but performs no I/O, frontend passes, or dependency resolution.
///
/// # Errors
///
/// Returns [`MsgpackError::Encode`] if an embedded postcard unit fails decoding/version/shape/
/// integrity gates, serialization fails, or a length cannot fit `MessagePack`'s `u32` range.
/// Embedded-unit failures retain the module path in detail text, not as `InvalidPackage`.
pub fn encode_package_msgpack(pkg: &FhirPackage) -> Result<Vec<u8>, MsgpackError> {
    let dto = FhirPackageDto::from_package(pkg)?;
    let mut out = Vec::new();
    dto.serialize(Serializer { out: &mut out })?;
    Ok(out)
}

/// Decode the live `MessagePack` envelope, validate it, and restore postcard unit-byte storage.
///
/// Checks run in this order, stopping at the first error without returning partial output:
///
/// 1. reject recognized legacy integer prefixes without attempting a postcard fallback;
/// 2. parse one complete owned tree, rejecting trailing bytes, unsupported markers, and excess
///    depth;
/// 3. require [`PACKAGE_SCHEMA_VERSION`], then each module's manifest and nested [`SCHEMA_VERSION`]
///    and current nested wire-shape hash, with module attribution;
/// 4. deserialize the DTO, validate each unit's referential integrity and matching source-hash
///    strings, then deterministically encode that unit through [`crate::encode`];
/// 5. require strict module/dependency/local-binding order, unique keys, one flagged entry matching
///    `entry_path`, and local-link targets present in the module table.
///
/// Header gates precede typed deserialization, not tree parsing/allocation. The returned
/// [`FhirPackage`] still needs compiler arena reconstruction before use as analyzed modules. Path
/// normalization, export/library resolution, frontmatter parsing, dependency acquisition, and
/// source-byte verification are outside these checks. No files are read or written and no tools or
/// compiler frontend phases run. Input record order is preserved rather than repaired. Accepted
/// bytes are not retained verbatim: unknown fields can be discarded and nonminimal opcodes
/// normalized by re-encoding. Only units actually present in the module table are checked; local
/// links may be cyclic or self-referential, and reachability from the entry is not required.
///
/// # Errors
///
/// Returns [`MsgpackError::InvalidPackage`] containing [`FhirPackageError::LegacyPostcardPackage`]
/// for recognized legacy prefixes, [`MsgpackError::Truncated`] for short input, and
/// [`MsgpackError::Decode`] for syntax, depth, unsigned scalars exceeding `usize::MAX`,
/// missing/wrong fields, or serde visitor failures. Envelope-version mismatches use
/// [`MsgpackError::UnsupportedPackageSchemaVersion`]; module version/shape, unit integrity,
/// source-hash, and table failures use [`MsgpackError::InvalidPackage`] with the appropriate
/// [`FhirPackageError`]. Postcard unit re-encoding failures use [`MsgpackError::Encode`] even
/// though this is a decode operation.
pub fn decode_package_msgpack(bytes: &[u8]) -> Result<FhirPackage, MsgpackError> {
    // Distinguish recognized old envelopes before parsing so callers get a rebuild instruction,
    // not a misleading trailing-byte or typed-layout error. Never try a fallback decoder.
    if let Some(found) = legacy_postcard_version(bytes) {
        return Err(MsgpackError::InvalidPackage(
            crate::package::FhirPackageError::LegacyPostcardPackage {
                found,
                expected: PACKAGE_SCHEMA_VERSION,
            },
        ));
    }

    let value = Value::from_bytes(bytes)?;

    // Compatibility gates must precede typed DTO decoding; otherwise incompatible field layouts
    // could be reported as ordinary missing-field or enum errors.
    gate_package_versions(&value)?;

    // Header checks precede typed deserialization, preserving module-attributed failures.
    let dto = FhirPackageDto::deserialize(value)?;

    dto.into_package()
}

#[cfg(test)]
#[path = "msgpack_test.rs"]
mod tests;

#[cfg(test)]
#[path = "discard_test.rs"]
mod discard_tests;
