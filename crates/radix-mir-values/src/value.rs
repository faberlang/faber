//! Runtime carriers, shared storage, rendering, and scalar operations for the MIR interpreter.
//!
//! Execution in `lib.rs` constructs these values from validated MIR; the public constructors
//! here do not themselves require or establish validation. Collection/intrinsic execution lives
//! in `runtime.rs`, destination-slot policy in `store.rs`, and the host API in `host.rs`.
//! This module neither lowers MIR nor infers types. Definition, function, environment, and symbol
//! identities require the executing program and its matching arenas/interner; they are not
//! portable identities.
//!
//! A carrier is not a complete static type: decimal integers, raw bits, characters, tuples,
//! and intervals need declared metadata at display or numeric boundaries. [`FieldOrder`]
//! borrows declaration/name tables from the MIR context and field-type indexes prepared by
//! `RunnerPrepared` in `lib.rs`. Rendering returns owned text; scalar helpers return carriers
//! or [`RunnerError`] at the supplied span. Errors are returned, not printed. Tensor reads
//! distinguish unavailable cells (`None`) from optional shifted-edge holes (`Some(Value::Nil)`).
//!
//! Ordinary clones share aggregate cells, immutable text bytes, and tensor backing storage;
//! they are not a general independent-copy boundary. [`Text`] keeps scalar-count and ASCII
//! metadata with its UTF-8 bytes; declared text types and their bounds remain external. Callers
//! maintain carrier/type compatibility, non-conflicting cell borrows, and coherent tensor layouts;
//! constructors check only their documented subset. Explicit copying memoizes supported container
//! identities, but rendering, equality, and key conversion do not detect cycles. Violating borrow
//! or recursion preconditions can panic or exhaust the stack rather than return a runner
//! diagnostic. Numeric results need not fit a narrower destination slot: the store boundary applies
//! that slot's check, wrap, clamp, or rounding policy. Equality, ordered predicates, sorting, and
//! hashable key conversion are separate contracts, not interchangeable views of one comparison.
//!
//! Most operations only allocate or mutate memory. Map/set rendering can initialize the
//! process-wide shuffle seed; tensor access can call device-residency hooks; releasing a
//! conversation can invoke cleanup owned by `sermo.rs`. No file/process I/O or diagnostic
//! output is performed directly here. Dense encoding lives in `dense.rs`, exact integer math
//! in `exact_int.rs`/`inf.rs`, decimal math in `decimal.rs`, and edge policies in `tensor_edge.rs`.

#![allow(
    clippy::cast_lossless,
    clippy::match_same_arms,
    clippy::missing_errors_doc,
    clippy::needless_lifetimes,
    clippy::needless_pass_by_value,
    clippy::map_unwrap_or
)]
// Semantic numeric conversions between host value kinds: map-key
// canonicalization, modular-word carriers, width-check i128 intermediates,
// shift-count bounds, and mixed-carrier numeric math all convert between
// i64/u64/f64 by design.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "semantic numeric conversions between host value kinds in the runner value model"
)]

use super::RunnerError;
use crate::dense::{ComplexListCell, DenseCell, DenseStorage};
use crate::kernel_dispatch::{DeviceToken, ResidencyHook, ResidencySlot};
use crate::regex_program::RegexProgram;
use crate::tensor_edge::{
    CustomEdgeValueError, RunnerCustomEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution,
    custom_edge_error, resolve_builtin, resolve_custom_value, resolve_optional,
};
use handroll::{FxHashMap, FxHashSet, Magnus};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir_core::{MirBinOp, MirClosureEnvironmentId, MirFunctionId};
use radix_runtime_contract::display::{display_bivalens, display_fractus, display_text_payload};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::instans::{Instans, InstansPraecisio};
use radix_runtime_contract::trap::Trap;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{FloatPolicy, NumericWidth, Type, TypeId, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

// Display metadata

/// Declaration-order field symbols keyed by their owning struct or variant definition.
/// Maps use the executing MIR program's identities. Missing definitions or empty lists
/// provide no ordering hints: display appends unlisted fields in resolved-name order
/// and skips declared fields absent from the value. Producers should list each symbol once:
/// duplicate hints repeat that field in the rendered output rather than being deduplicated.
pub type StructFieldOrder = FxHashMap<DefId, Vec<Symbol>>;

/// Non-f64 float or decimal display width, keyed by `(struct or variant definition, field)`.
/// Supported collection/option wrappers expose their element width. Decimal widths matter
/// because stored decimals use integer carriers. Missing entries use an inherited display
/// width, if any, then carrier defaults. `RunnerPrepared` builds this index in `lib.rs` from
/// the validation context's field types; it omits f64 entries and bounds wrapper traversal.
/// An absent entry therefore supplies no proof that the field is nonnumeric or untyped.
pub type FieldFloatWidths = FxHashMap<(DefId, Symbol), NumericWidth>;

/// Construction-literal display name of each `genus` and `discretio` variant
/// (`Pulsus`, `Nuntius.Pulsus`), from MIR validation metadata.
/// A missing struct name renders as `defN`; a missing variant name selects JSON-shaped
/// field display rather than construction syntax.
pub type DisplayNames = FxHashMap<DefId, String>;

/// Struct and variant fields whose declared type is or holds a `littera` through supported
/// collection/option wrappers, keyed by `(definition, field)`. Named construction fields
/// use this set to choose character quoting (`'q'`) instead of text quoting (`"q"`) for
/// ASCII carriers; the hint also flows into list-like elements. Bare ASCII scalars,
/// including direct map values, remain unquoted. The static type decides, never the byte
/// count: a `'q'` literal can reach the runner as [`Value::Ascii`] in either a `littera`
/// or an ASCII text slot. Absent keys clear the character hint at named construction fields.
pub type FieldCharSet = FxHashSet<(DefId, Symbol)>;

/// Declared display shape of a tuple: one entry per element, in order. Only
/// the static type tells a tuple from an interval (both are `Value::Tuple`),
/// and only it tells a `d64` element from an integer one, so a value is shown
/// as a tuple construction literal when this shape is attached to its display.
/// The public `.0` field contains ordered element descriptions; empty means an empty tuple.
/// Callers should provide one description per element: missing descriptions use carrier
/// defaults, and extra descriptions are ignored.
#[derive(Debug, Clone, PartialEq)]
pub struct TupleParts(pub Vec<TuplePart>);

/// One element of a [`TupleParts`]: the width its value renders at, and the
/// shape of the element itself when it is a tuple (or holds one).
#[derive(Debug, Clone, PartialEq)]
pub struct TuplePart {
    /// Declared float or decimal width, including through supported wrappers.
    /// `None` uses the element carrier's default numeric display.
    pub width: Option<NumericWidth>,
    /// Raw-bits width of the element or wrapped payload; `None` disables hex display.
    pub bits: Option<radix_types::BitsWidth>,
    /// Nested tuple shape, including through supported wrappers; `None` provides no shape.
    pub tuple: Option<TupleParts>,
}

/// Tuple shapes keyed by `(struct or variant definition, field)`.
/// Missing entries provide no tuple shape; they do not request an empty tuple.
pub type FieldTupleParts = FxHashMap<(DefId, Symbol), TupleParts>;

/// Struct and variant fields whose declared type is (or holds, through
/// collections and options) a raw-bits `bN`, keyed by `(def, field)`. A `bN`
/// prints as hexadecimal at its full width. A missing entry supplies no raw-bits hint.
pub type FieldBitsWidths = FxHashMap<(DefId, Symbol), radix_types::BitsWidth>;

// Shared empty tables and Latin tokens avoid allocating defaults per display call;
// empty defaults provide no missing static type information.
static NO_BITS_FIELDS: std::sync::LazyLock<FieldBitsWidths> =
    std::sync::LazyLock::new(FxHashMap::default);

/// Hexadecimal display of a raw-bits value: `0x` then lowercase digits at the
/// type's full width (`0x7f` for a `b8`, `0xa` for a `bits[4]`, `0x007f` for a `b16`).
/// Callers must supply a zero-extended pattern: formatting pads but does not mask excess bits.
fn display_bits(pattern: u64, width: radix_types::BitsWidth) -> String {
    let digits = usize::try_from(width.bits().div_ceil(4)).unwrap_or(0);
    format!("0x{pattern:0digits$x}")
}

/// Hexadecimal display of a wide (`> 64`-bit) raw-bits value carried in `Magnus`.
fn display_bits_magnus(value: &Magnus, width: radix_types::BitsWidth) -> String {
    let limbs = handroll::wide_limbs::limbs_from_magnus_wrapping(value, width.bits_u16());
    handroll::wide_limbs::bits_format_hex(&limbs, width.bits_u16())
}

static NO_TUPLE_FIELDS: std::sync::LazyLock<FieldTupleParts> =
    std::sync::LazyLock::new(FxHashMap::default);

static NO_FLOAT_WIDTHS: std::sync::LazyLock<FieldFloatWidths> =
    std::sync::LazyLock::new(FxHashMap::default);

static NO_CHAR_FIELDS: std::sync::LazyLock<FieldCharSet> =
    std::sync::LazyLock::new(FxHashSet::default);

static LATIN_DISPLAY_TOKENS: std::sync::LazyLock<DisplayTokens> =
    std::sync::LazyLock::new(DisplayTokens::latin);

static NO_DISPLAY_NAMES: std::sync::LazyLock<DisplayNames> =
    std::sync::LazyLock::new(FxHashMap::default);

/// Borrowed display context for a value and aggregates reached while rendering it.
/// Tables must use the same definition/symbol identities as the value and interner.
/// Builders consume and return a context, replacing only the named setting without copying
/// tables, validating values, or deriving static types. Empty tables select fallback spellings
/// rather than reporting missing metadata. The context and its borrowed tables must outlive
/// the render, but the resulting string owns its text and retains no table references.
///
/// Value-level hints flow through list-like wrappers. Named construction fields replace
/// character, tuple, and raw-bits hints from field tables; dynamic object display instead
/// forwards the context and only looks up numeric widths for struct fields.
#[derive(Clone, Copy)]
pub struct FieldOrder<'a> {
    /// Struct declaration order; unlisted fields follow in resolved-name order.
    pub structs: &'a StructFieldOrder,
    /// Payload declaration order keyed by variant definition, not the enclosing enum.
    pub variants: &'a StructFieldOrder,
    /// Per-field float/decimal widths; absent entries may inherit the caller's width.
    pub float_widths: &'a FieldFloatWidths,
    /// Fields whose declared type holds a `littera` (see [`FieldCharSet`]).
    pub char_fields: &'a FieldCharSet,
    /// The value being shown holds a `littera` per its static type, so an
    /// ascii-carried element prints as a char literal. Reset per field inside a
    /// construction literal, where the field's declared type decides.
    pub char_text: bool,
    /// Construction names; missing entries use the fallbacks in [`DisplayNames`].
    pub names: &'a DisplayNames,
    /// Caller-selected words for booleans, the null value, and a tuple head.
    /// The interpreter selects the printing function's tokens, not the value's origin locale.
    pub tokens: &'a DisplayTokens,
    /// Select dynamic `valor`/`json` display instead of construction literals.
    /// Unordered map keys sort by document spelling, while named aggregates retain field
    /// order. Composite text is unquoted; this mode does not promise valid serialized JSON.
    pub dynamic: bool,
    /// Declared tuple fields (see [`FieldTupleParts`]).
    pub tuple_fields: &'a FieldTupleParts,
    /// The value being shown is (or holds) a tuple per its static type: its
    /// shape. `None` removes the hint rather than describing an empty tuple.
    /// Reset per field and per tuple element, where the declared type decides.
    pub tuple: Option<&'a TupleParts>,
    /// Declared raw-bits fields (see [`FieldBitsWidths`]).
    pub bits_fields: &'a FieldBitsWidths,
    /// The value being shown is (or holds, through collections) a raw-bits
    /// `bN` per its static type: it prints as hexadecimal at the full width.
    /// `None` removes the hint. Reset per field and per tuple element.
    pub bits: Option<radix_types::BitsWidth>,
    /// The value being shown is (or holds, through collections) an
    /// `intervallum` per its static type: its tuple-shaped carrier renders as
    /// the interval construction literal (`2‥9`) rather than debug text.
    pub interval: bool,
}

impl<'a> FieldOrder<'a> {
    /// Borrow orders with empty type/name tables, Latin tokens, and all value hints off.
    /// Callers without type metadata lose distinctions such as decimal scale and tuple
    /// shape. Table contents are neither validated nor copied.
    #[must_use]
    pub fn new(structs: &'a StructFieldOrder, variants: &'a StructFieldOrder) -> Self {
        Self {
            structs,
            variants,
            float_widths: &NO_FLOAT_WIDTHS,
            char_fields: &NO_CHAR_FIELDS,
            char_text: false,
            names: &NO_DISPLAY_NAMES,
            tokens: &LATIN_DISPLAY_TOKENS,
            dynamic: false,
            tuple_fields: &NO_TUPLE_FIELDS,
            tuple: None,
            bits_fields: &NO_BITS_FIELDS,
            bits: None,
            interval: false,
        }
    }

    /// Replace the interval hint; `false` disables interval-shaped tuple rendering.
    /// With `true`, a non-interval tuple carrier still falls back to tuple/debug display.
    #[must_use]
    pub fn with_interval(self, interval: bool) -> Self {
        Self { interval, ..self }
    }

    /// Replace the raw-bits hint; `None` restores the carrier's ordinary display.
    /// `UInt` pads to the width without checking or masking excess bits. `Octeti` uses the
    /// hint to render bytes as a bit-token list instead of lossy text; other carriers
    /// forward it through supported composites or ignore it.
    #[must_use]
    pub fn with_bits(self, bits: Option<radix_types::BitsWidth>) -> Self {
        Self { bits, ..self }
    }

    /// The same metadata with the declared raw-bits fields attached.
    #[must_use]
    pub fn with_bits_fields(self, bits_fields: &'a FieldBitsWidths) -> Self {
        Self {
            bits_fields,
            ..self
        }
    }

    /// Replace the tuple shape; `None` removes the hint rather than describing an empty tuple.
    #[must_use]
    pub fn with_tuple(self, tuple: Option<&'a TupleParts>) -> Self {
        Self { tuple, ..self }
    }

    /// Replace construction-literal names without changing definition or field-order tables.
    /// Missing names retain the struct/variant fallbacks documented on [`DisplayNames`].
    #[must_use]
    pub fn with_names(self, names: &'a DisplayNames) -> Self {
        Self { names, ..self }
    }

    /// Replace the printing function's output tokens without changing value/type hints.
    /// Tokens are borrowed as supplied; this does not select or load a locale.
    #[must_use]
    pub fn with_tokens(self, tokens: &'a DisplayTokens) -> Self {
        Self { tokens, ..self }
    }

    /// The Latin output tokens, the fallback for a function with no entry.
    #[must_use]
    pub fn latin_tokens() -> &'static DisplayTokens {
        &LATIN_DISPLAY_TOKENS
    }

    /// Enable or disable dynamic display without changing other type hints.
    #[must_use]
    pub fn with_dynamic(self, dynamic: bool) -> Self {
        Self { dynamic, ..self }
    }

    /// The same metadata with the declared `littera` fields attached.
    #[must_use]
    pub fn with_char_fields(self, char_fields: &'a FieldCharSet) -> Self {
        Self {
            char_fields,
            ..self
        }
    }

    /// Replace the character hint for quoting ASCII carriers inside composites.
    /// `false` treats them as text; top-level scalar display is unchanged.
    #[must_use]
    pub fn with_char_text(self, char_text: bool) -> Self {
        Self { char_text, ..self }
    }
}

// Runtime carriers and shared storage

/// Immutable text allocation and metadata kept together so aliases cannot stale the caches.
/// Construction establishes both facts; concatenation derives them from its operands.
#[derive(Debug)]
struct TextData {
    /// Original UTF-8 payload, without normalization or an ASCII-only restriction.
    bytes: String,
    /// Number of Unicode scalars, not bytes or grapheme clusters.
    scalar_len: usize,
    /// Whether every payload byte is ASCII; true for the empty string.
    ascii: bool,
}

/// Immutable UTF-8 text shared by [`Value::Str`] carriers within one interpreter thread.
///
/// Cloning shares the allocation and its cached Unicode-scalar count and ASCII flag; it
/// does not copy or rescan the bytes. Construction owns valid UTF-8 through `String`, and
/// the absence of mutable byte access keeps the caches valid for every alias. Declared
/// text length bounds and ASCII-only types are enforced elsewhere, not by this carrier.
///
/// [`Self::scalar_len`] and [`Self::is_ascii`] are constant-time queries. Dereferencing
/// gives ordinary `str` behavior: `len()` counts bytes, range indexing uses byte boundaries,
/// and character iteration still scans UTF-8. Scalar indexing belongs to
/// [`scalar_text_index`]; character-range slicing lives in `text_slice.rs`.
/// Equality and ordering compare the text contents, not allocation identity or cached facts,
/// with Rust's lexical string order and no Unicode normalization. `Display` writes the raw
/// contents, while `Debug` uses the quoted, escaped string representation.
#[derive(Clone)]
pub struct Text {
    data: Rc<TextData>,
}

impl std::fmt::Debug for Text {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), formatter)
    }
}

impl Text {
    /// Take ownership of UTF-8 text and cache its scalar count and ASCII status in one pass.
    ///
    /// The string's bytes are not copied or normalized. Empty text has scalar count zero
    /// and is ASCII. This does not check any declared text-length or ASCII-only constraint.
    /// `From<String>` uses this path; `From<&str>` first copies the borrowed bytes.
    #[must_use]
    pub fn new(text: String) -> Self {
        let mut scalar_len = 0;
        let mut ascii = true;
        // Valid UTF-8 has exactly one non-continuation byte per scalar. Counting those
        // bytes computes length alongside ASCII detection without a second scan.
        for byte in text.bytes() {
            ascii &= byte.is_ascii();
            scalar_len += usize::from(byte & 0b1100_0000 != 0b1000_0000);
        }
        Self {
            data: Rc::new(TextData {
                bytes: text,
                scalar_len,
                ascii,
            }),
        }
    }

    /// Concatenate into a fresh allocation, leaving both operands and their aliases intact.
    ///
    /// Bytes are copied in operand order without normalization. Scalar counts add even when
    /// the join places a combining mark after a base character; these are not grapheme counts.
    /// ASCII status is the conjunction of the operand flags, so neither cached fact needs a
    /// further scan. Even an empty operand takes this allocation-and-copy path.
    ///
    /// # Panics
    ///
    /// Panics if the combined byte length exceeds the host's string-capacity limit.
    #[must_use]
    pub fn concat(&self, other: &Self) -> Self {
        let mut bytes = String::with_capacity(self.len() + other.len());
        bytes.push_str(self.as_str());
        bytes.push_str(other.as_str());
        Self {
            data: Rc::new(TextData {
                bytes,
                scalar_len: self.scalar_len() + other.scalar_len(),
                ascii: self.is_ascii() && other.is_ascii(),
            }),
        }
    }

    /// Cached Unicode-scalar count, zero for empty text; not a byte or grapheme count.
    /// The query does not scan the backing string.
    #[must_use]
    pub fn scalar_len(&self) -> usize {
        self.data.scalar_len
    }

    /// Cached test that all payload bytes are ASCII, including `true` for empty text.
    /// When true, byte and scalar positions coincide; no scan occurs here.
    #[must_use]
    pub fn is_ascii(&self) -> bool {
        self.data.ascii
    }

    /// Borrow the complete UTF-8 payload for this handle's lifetime, without copying.
    /// `str` operations on the result retain their ordinary byte-boundary requirements.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.data.bytes
    }
}

impl From<String> for Text {
    fn from(text: String) -> Self {
        Self::new(text)
    }
}

impl From<&str> for Text {
    fn from(text: &str) -> Self {
        Self::new(text.to_owned())
    }
}

impl std::ops::Deref for Text {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl std::fmt::Display for Text {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl PartialEq for Text {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<str> for Text {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for Text {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for Text {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<Text> for String {
    fn eq(&self, other: &Text) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialOrd for Text {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Text {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl Eq for Text {}

/// Interpreter carrier, not a complete semantic type or serialized representation.
///
/// `Clone` shares `Rc` cells and immutable text; owned byte/tuple vectors are cloned, but
/// nested shared cells still alias. [`Self::copied_register_class`] and [`Self::deep_copy`]
/// implement explicit copy boundaries. Definition and MIR IDs require the owning program;
/// field symbols require its interner. Producers maintain the stated carrier invariants;
/// directly constructing an enum variant does not check its semantic type or payload shape.
///
/// Derived `PartialEq` compares representation; use [`values_equal`] for cross-carrier
/// scalar and supported collection equality rules. [`compare_values`] evaluates ordered
/// predicates, with NaN unordered, whereas list sorting uses a separate float total order.
/// [`Self::to_key`] admits only hashable carriers and can distinguish values that compare
/// equal, notably instants with different declared precisions.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Signed integer, or stored `d64` scaled by 10^8 when the static type says decimal.
    Int(i64),
    /// Unsigned magnitude, also the zero-extended raw-bits pattern carrier; never sign-encoded.
    UInt(u64),
    /// Unbounded `inf` integer beyond the bounded carrier range. **Canonical form**:
    /// a `Magnus` holds only a value outside `[i64::MIN, u64::MAX]`; producers use
    /// `crate::inf::from_magnus` to retain `Int`/`UInt` whenever either can hold the value.
    /// Key conversion and other consumers rely on this without rechecking it.
    BigInt(Rc<Magnus>),
    /// Immutable canonical rational.
    Rational(Rc<handroll::Rational>),
    /// Exact decimal intermediate: the first payload is the carrier, the second its scale,
    /// giving `carrier × 10^-scale`. Stored `d64` values use `Int` at scale 8; results
    /// not exactly representable in that form retain this wider intermediate until stored.
    Dec(i128, u32),
    /// Arbitrary-precision decimal intermediate whose exact carrier exceeds `i128`:
    /// represents `carrier × 10^-scale`. Producers use [`crate::decimal::canonical_wide`]
    /// so values fitting `i128` stay `Int` or `Dec`.
    DecWide(Rc<Magnus>, u32),
    /// Float widened to f64; declared arithmetic and slot widths live outside the carrier.
    Float(f64),
    /// Boolean payload; display spelling comes from the printing function's tokens.
    Bool(bool),
    /// Immutable UTF-8 text with cached ASCII and Unicode-scalar metadata.
    Str(Text),
    /// Compact ASCII scalar (`'x'`, `s[i]`), also used for ASCII `littera` values.
    /// Producers must restrict the byte to `0..=0x7f`; this enum does not check it.
    Ascii(u8),
    /// One Unicode scalar, `littera`: text iteration and cursors. An
    /// ASCII scalar may also arrive as [`Value::Ascii`] (a `'x'` literal or
    /// `ascii[i]`); equality, order, display, and keys join the two by
    /// scalar value.
    Char(char),
    /// Absent optional/dynamic value, distinct from the no-result marker [`Value::Unit`].
    Nil,
    /// No-result marker; top-level display is empty and key conversion merges it with `Nil`.
    Unit,
    /// Shared byte backing, not necessarily UTF-8. A `ref` bind or call forwards
    /// the handle; explicit copies duplicate the bytes and mutations use copy-on-write.
    /// Unhinted display replaces invalid UTF-8 lossily; a raw-bits hint selects list-shaped display.
    Bytes(Rc<Vec<u8>>),
    /// Absolute timestamp retaining declared precision for comparison and RFC 3339 display.
    Instant(Instans),
    /// Shared compiled pattern; validation and compilation belong to `regex_program.rs`.
    Regex(Rc<RegexProgram>),
    /// One successful regex match (internal only, no source spelling).
    Match(Rc<MatchValue>),
    /// Shared conversation view; routing and resource cleanup belong to `sermo.rs`.
    Conversation(Rc<RefCell<SermoValue>>),
    /// Function identity in the executing MIR program, with no embedded body or environment.
    Function(MirFunctionId),
    /// Callable function, environment-layout identity, and captured environment carrier.
    Closure(MirFunctionId, MirClosureEnvironmentId, Box<Value>),
    /// Environment-layout identity and captured symbol bindings, possibly with shared cells.
    ClosureEnvironment(
        MirClosureEnvironmentId,
        Rc<RefCell<FxHashMap<Symbol, Value>>>,
    ),
    /// Storage of a binding shared by reference with closures
    /// (`MirAggregateKind::SharedCell`); read and written through
    /// `MirProjection::SharedCell`, never observed as a value.
    SharedCell(Rc<RefCell<Value>>),
    /// Shared list-like sequence; ordinary clones alias element writes.
    Array(Rc<RefCell<Vec<Value>>>),
    /// Packed list of complex floating-point values.
    ComplexList(Rc<RefCell<ComplexListCell>>),
    /// Shared tensor descriptor; distinct descriptors can also share its dense allocation
    /// and residency slot. Descriptor cloning does not copy elements; see [`TensorValue`].
    Tensor(Rc<RefCell<TensorValue>>),
    /// Register-class vector: lane-ordered numeric cells matching `VectorLane(i)`.
    /// Producers supply the declared lane count; ordinary Rust clones still share the cell,
    /// while interpreter register stores use [`Value::copied_register_class`].
    Vector(Rc<RefCell<Vec<Value>>>),
    /// Register-class matrix: row-major flat cells matching `MatrixCell { row, column }`.
    Matrix(Rc<RefCell<MatrixValue>>),
    /// Shared unordered map with immutable key snapshots from [`Value::to_key`].
    Map(Rc<RefCell<FxHashMap<MapKey, Value>>>),
    /// Insertion-ordered `tabulae<K, V>`; see [`LedgerValue`].
    Ledger(Rc<RefCell<LedgerValue>>),
    /// Shared unordered set of keys; display/iteration order is not a value property.
    Set(Rc<RefCell<FxHashSet<MapKey>>>),
    /// Anonymous record: shared unordered fields plus immutable written display order.
    /// Producers should list each field once; display appends unlisted fields by resolved name.
    Record(Rc<RefCell<FxHashMap<Symbol, Value>>>, Rc<[Symbol]>),
    /// Struct definition and shared instance fields; declaration order is supplied separately.
    Struct(DefId, Rc<RefCell<FxHashMap<Symbol, Value>>>),
    /// Variant definition, not enclosing enum definition, and its shared payload fields.
    EnumVariant(DefId, Rc<RefCell<FxHashMap<Symbol, Value>>>),
    /// Owned ordered parts; empty means no parts, not `Nil` or `Unit`.
    /// Also carries intervals as `[start, end, Bool(inclusive)]` with an optional fourth
    /// step value; external static metadata distinguishes interval and tuple display.
    Tuple(Vec<Value>),
    /// First-class complex value `(re, im)` stored as `f64` carriers rounded to component format.
    Complex(f64, f64),
    /// Opaque gradient-handle id for in-process gradient accumulation
    /// (`MirIntrinsic::Gradient`). Carries the handle-key into the gradient
    /// storage map on the runner; never a numeric value.
    GradientHandle(u64),
    /// Suspended `fiunt`/`fient` generator read by a stepped `itera ex` walk;
    /// never observed outside that walk's `length`/index reads.
    Cursor(crate::cursor::GeneratorCursor),
}

/// A regex match: the matched text and its half-open span in code points of
/// the haystack (offsets are code points, never bytes), plus the text of each
/// capture group (`0` the whole match; `None` for a group that did not
/// participate) and the `(?P<name>…)` group names with their indices.
/// `regex_program.rs` constructs these records from engine captures. Direct callers must
/// keep the span, whole-match text, and group-zero text consistent; accessors do not validate them.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchValue {
    /// Owned whole-match text; empty text is a successful zero-length match.
    pub text: String,
    /// Inclusive code-point offset in the haystack, not a byte offset.
    pub start: usize,
    /// Exclusive code-point offset; equals `start` for an empty match.
    pub end: usize,
    /// Capture texts from index zero (whole match); `None` means non-participation.
    pub groups: Vec<Option<String>>,
    /// Named captures and indices into `groups`; empty when there are no named groups.
    /// Engine-produced names are unique; manually duplicated names use the first match.
    pub names: Vec<(String, usize)>,
}

impl MatchValue {
    /// Text of group `index`; `None` when out of range or not participating.
    #[must_use]
    pub fn group(&self, index: usize) -> Option<&str> {
        self.groups.get(index)?.as_deref()
    }

    /// Text of the group named `name`; `None` when unknown, not participating, or mapped
    /// to an out-of-range group index. Duplicate names select the first stored index.
    #[must_use]
    pub fn named(&self, name: &str) -> Option<&str> {
        let (_, index) = self.names.iter().find(|(known, _)| known == name)?;
        self.group(*index)
    }
}

/// Logical tensor layout over shared dense storage, with optional lazy edge operations.
///
/// Strides and origin count elements, not bytes. Valid direct tensors have one stride per
/// non-negative extent and storage consistent with their logical count; views may cover a
/// subset or repeat cells with zero strides. Empty backing is also a runner sentinel, for
/// which [`Self::logical_len`] reports zero even if nonzero extents are retained. Contiguous
/// constructors check stride representability, not storage length or semantic element type.
/// Public layout fields allow unchecked edits, so construction is not a permanent validation token.
///
/// Affine-offset helpers describe the current layout without resolving lazy edges or checking
/// residency. Logical reads reverse view/shift history before accessing the saved base layout;
/// optional edge holes are successful `Nil` values, not missing storage. Clones/views share
/// residency state, and reads/writes may synchronize device data through dispatcher hooks.
/// Accessing `data` directly bypasses that synchronization and invalidation; callers must
/// preserve coherence. `Arc` ownership does not provide synchronized access to [`DenseCell`].
///
/// Derived equality compares the descriptor and whole backing representation, not logical
/// view elements. It ignores residency and does not download device data; backing equality
/// can materialize deferred zeros. Use logical reads when the view's element sequence matters.
///
/// # Panics
///
/// Methods accessing shared backing inherit the single-thread borrow discipline of
/// [`DenseCell`]; conflicting access can panic in debug builds. Release builds omit those
/// checks rather than making overlapping access safe. Malformed record storage with zero
/// row size can panic when querying backing length. Residency-slot access also uses
/// `RefCell` borrowing, including from methods taking only `&self`.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorValue {
    /// Shared flat allocation. Tensor views keep this identity and carry their
    /// own logical shape, strides, and origin.
    pub data: Arc<DenseCell>,
    /// Logical extents; valid extents are non-negative. `[]` is a scalar with backing,
    /// or an unshaped empty seed without backing.
    pub shape: Vec<i64>,
    /// Signed element offsets per axis; negative and zero strides are permitted in views.
    pub strides: Vec<isize>,
    /// Element offset of logical coordinate zero in `data`, not a byte offset.
    pub offset: isize,
    // Views require bounds checks, not equality of backing and logical lengths.
    is_view: bool,
    /// Original affine layout before the first lazy shift; `None` means no saved layout.
    pub edge_base: Option<TensorEdgeBase>,
    /// Shift/view history in creation order; reads invert it newest first.
    pub edge_ops: Vec<TensorEdgeOp>,
    /// Device residency of the shared backing; absent unless a dispatcher set it.
    residency: ResidencySlot,
    /// Whether this tensor holds optional (`T ∪ none`) elements represented flatly as `Value::Nil`
    /// or a bare inner `Value`, so host bridges re-box present cells into `Rep::Opt` on read.
    pub optional_elements: bool,
}

/// Original affine layout retained while later tensor operations remain lazy.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorEdgeBase {
    /// Extents in the coordinate space where the first shift was declared.
    pub shape: Vec<i64>,
    /// Original signed element strides into the shared allocation.
    pub strides: Vec<isize>,
    /// Original element origin in the shared allocation.
    pub offset: isize,
}

/// A sequence of logical operations layered over the affine backing layout.
/// Reads traverse this list backward, so views created after a shift remain
/// lazy and preserve the coordinate space in which each shift was declared.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorEdgeOp {
    /// Displacement and edge policy in the saved `input_shape` coordinate space.
    Shift {
        /// Extents before applying this displacement.
        input_shape: Vec<i64>,
        /// Rank-matched displacement and optional/builtin/custom resolution policy.
        descriptor: RunnerTensorEdgeDescriptor,
    },
    /// Shape change whose inverse maps later reads into the preceding layout.
    View {
        /// Coordinate shape before the view was created.
        input_shape: Vec<i64>,
        /// Coordinate shape after the view was created.
        output_shape: Vec<i64>,
        /// Checked output-to-input coordinate mapping applied during a read.
        inverse: TensorInverseMap,
    },
}

/// Coordinate inverse recorded for a view layered after a lazy edge operation.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorInverseMap {
    /// Undo an axis-zero slice with its start index and strictly positive step.
    SliceAxis0 {
        /// First source coordinate included on axis zero.
        start: usize,
        /// Positive source-coordinate increment per output element.
        step: usize,
    },
    /// Swap the final two coordinates; requires rank at least two.
    TransposeLastTwo,
    /// Map each output axis to its corresponding input axis.
    Permute {
        /// A bijection from output axes to input axes.
        output_to_input: Vec<usize>,
    },
    /// Map output axes to source axes; `None` marks an inserted broadcast axis.
    Expand {
        /// One entry per target axis; each source axis must occur exactly once.
        target_to_source: Vec<Option<usize>>,
    },
    /// Preserve row-major ordinal while changing coordinate shape.
    Reshape,
}

impl TensorValue {
    /// Construct the unshaped empty seed: rank zero with no backing elements or residency.
    /// This is not the backed rank-zero scalar, whose logical length is one. No strides
    /// need to be representable, so this constructor cannot reject a shape.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            data: Arc::new(DenseCell::new(DenseStorage::Values(Vec::new()))),
            shape: Vec::new(),
            strides: Vec::new(),
            offset: 0,
            is_view: false,
            edge_base: None,
            edge_ops: Vec::new(),
            residency: ResidencySlot::default(),
            optional_elements: false,
        }
    }

    /// Own boxed elements in new row-major storage with zero origin and no residency.
    /// `None` means negative extents or stride/product overflow in `isize`. Does not compare
    /// `data.len()` with the shape product; callers establish that invariant, except for
    /// the runner's empty-backing sentinel. Taking the vector does not recursively copy
    /// elements: nested aggregates retain their existing shared cells.
    #[must_use]
    pub fn try_contiguous(data: Vec<Value>, shape: Vec<i64>) -> Option<Self> {
        Self::try_contiguous_typed(DenseStorage::Values(data), shape)
    }

    /// Own dense storage without converting its element kind or uploading it.
    /// Uses the shape checks of [`Self::try_contiguous`]; length and element compatibility
    /// remain caller obligations. Returns `None` if the shape checks fail.
    #[must_use]
    pub fn try_contiguous_typed(storage: DenseStorage, shape: Vec<i64>) -> Option<Self> {
        let strides = Self::try_contiguous_strides(&shape)?;
        Some(Self {
            data: Arc::new(DenseCell::new(storage)),
            shape,
            strides,
            offset: 0,
            is_view: false,
            edge_base: None,
            edge_ops: Vec::new(),
            residency: ResidencySlot::default(),
            optional_elements: false,
        })
    }

    /// Build a contiguous tensor descriptor over an existing dense allocation.
    ///
    /// This is useful for sharing an immutable decoded tensor backing between workers. The
    /// caller must ensure there are no concurrent writes while descriptors use the allocation.
    /// Returns `None` when the shape cannot have representable contiguous strides.
    #[must_use]
    pub fn try_contiguous_shared(data: Arc<DenseCell>, shape: Vec<i64>) -> Option<Self> {
        let strides = Self::try_contiguous_strides(&shape)?;
        Some(Self {
            data,
            shape,
            strides,
            offset: 0,
            is_view: false,
            edge_base: None,
            edge_ops: Vec::new(),
            residency: ResidencySlot::default(),
            optional_elements: false,
        })
    }

    /// Row-major element strides, last axis fastest; empty shape gives empty strides.
    /// `None` means negative extents, an extent outside `isize`, or product overflow,
    /// including overflow of the full shape product.
    #[must_use]
    pub fn try_contiguous_strides(shape: &[i64]) -> Option<Vec<isize>> {
        if shape.iter().any(|dimension| *dimension < 0) {
            return None;
        }
        let mut strides = vec![0; shape.len()];
        let mut stride = 1_isize;
        for axis in (0..shape.len()).rev() {
            strides[axis] = stride;
            let dimension = isize::try_from(shape[axis]).ok()?;
            stride = stride.checked_mul(dimension)?;
        }
        Some(strides)
    }

    /// Zero-copy view gate over packed storage (prior work Phase 2 wave 1): packed
    /// elements are addressed through row-padded inner rows, so a view must
    /// keep the last axis at the full `inner_cols` width with unit stride and
    /// start at a row boundary. Any other layout crosses a row-padding
    /// boundary and is refused rather than copied or repacked.
    fn packed_layout_is_aligned(&self, shape: &[i64], strides: &[isize], offset: isize) -> bool {
        let Some(facts) = self.data.packed_facts() else {
            return true;
        };
        let Ok(inner_shape) = i64::try_from(facts.inner_cols) else {
            return false;
        };
        if shape.last().copied() != Some(inner_shape) || strides.last().copied() != Some(1) {
            return false;
        }
        let Ok(inner) = isize::try_from(facts.inner_cols) else {
            return false;
        };
        if inner == 0 {
            return offset == 0;
        }
        offset.checked_rem(inner).is_some_and(|rem| rem == 0)
    }

    /// Create a descriptor sharing backing/residency and copying the current edge history.
    /// The new affine layout must fit the allocation.
    /// `offset` is absolute, not relative to this descriptor's origin. Returns `None` for
    /// rank mismatch, invalid extents/arithmetic, or out-of-backing cells. Empty layouts
    /// may use a one-past-end origin. No lazy inverse is appended: internal callers that
    /// transform an edge-backed tensor must record that inverse separately. Packed storage
    /// also requires the aligned inner row described by [`Self::packed_layout_is_aligned`].
    #[must_use]
    pub fn view(&self, shape: Vec<i64>, strides: Vec<isize>, offset: isize) -> Option<Self> {
        if shape.len() != strides.len()
            || !self.packed_layout_is_aligned(&shape, &strides, offset)
            || !Self::layout_fits(self.data.len(), &shape, &strides, offset)
        {
            return None;
        }
        Some(Self {
            data: Arc::clone(&self.data),
            shape,
            strides,
            offset,
            is_view: true,
            edge_base: self.edge_base.clone(),
            edge_ops: self.edge_ops.clone(),
            residency: self.residency.clone(),
            optional_elements: self.optional_elements,
        })
    }

    /// Share storage while checking only rank agreement and non-negative extents.
    /// Permits out-of-bounds origins/strides for later lazy coordinate resolution.
    /// `None` means a rank/extent failure; success proves neither readable cells nor safe
    /// offset arithmetic. Residency and edge history remain shared/copied as in [`Self::view`].
    #[must_use]
    pub fn view_allowing_out_of_bounds(
        &self,
        shape: Vec<i64>,
        strides: Vec<isize>,
        offset: isize,
    ) -> Option<Self> {
        if shape.len() != strides.len()
            || shape.iter().any(|dimension| *dimension < 0)
            || !self.packed_layout_is_aligned(&shape, &strides, offset)
        {
            return None;
        }
        Some(Self {
            data: Arc::clone(&self.data),
            shape,
            strides,
            offset,
            is_view: true,
            edge_base: self.edge_base.clone(),
            edge_ops: self.edge_ops.clone(),
            residency: self.residency.clone(),
            optional_elements: self.optional_elements,
        })
    }

    /// Use permissive bounds only when saved edge coordinates govern reads.
    /// Callers adding an edge-transforming view must also record its inverse; ordinary
    /// strided slices preserve the existing edge history. Shared by the runner and native
    /// host bridge so both keep the same backing, residency and bounds policy. Packed storage
    /// is refused unless the aligned inner row survives (see [`Self::view`]).
    #[must_use]
    pub fn logical_view(
        &self,
        shape: Vec<i64>,
        strides: Vec<isize>,
        offset: isize,
    ) -> Option<Self> {
        if self.edge_base.is_some() {
            self.view_allowing_out_of_bounds(shape, strides, offset)
        } else {
            self.view(shape, strides, offset)
        }
    }

    /// Logical count, or `None` for invalid extents or a product outside `usize`.
    /// Empty backing gives zero after shape-product checks. Shape `[]` with any backing
    /// has one scalar; this does not validate strides or backing length.
    #[must_use]
    pub fn logical_len(&self) -> Option<usize> {
        if self.shape.is_empty() {
            // `[]` is the rank-zero shape (one scalar) when storage exists.
            // The runner also uses an empty `([], [])` tensor as an unshaped
            // seed before a shape-bearing tensor operation.
            return Some(usize::from(!self.data.is_empty()));
        }
        let count = self.shape.iter().try_fold(1_usize, |count, dimension| {
            usize::try_from(*dimension)
                .ok()
                .and_then(|dimension| count.checked_mul(dimension))
        })?;
        // An empty backing is the runner's established empty-runtime tensor
        // representation, even when its shape is retained as metadata.
        Some(if self.data.is_empty() { 0 } else { count })
    }

    /// Detect a malformed direct contiguous tensor while allowing affine views
    /// to share a larger or non-contiguous backing allocation. `false` is not a complete
    /// layout proof: edge histories and unrecognized non-contiguous owner layouts bypass
    /// this particular mismatch check.
    #[must_use]
    pub fn has_contiguous_backing_mismatch(&self) -> bool {
        if !self.edge_ops.is_empty() {
            return false;
        }
        if self.is_view {
            return !Self::layout_fits(self.data.len(), &self.shape, &self.strides, self.offset);
        }
        if self.offset != 0 {
            return false;
        }
        let Some(strides) = Self::try_contiguous_strides(&self.shape) else {
            return false;
        };
        if self.strides != strides {
            return false;
        }
        let Some(expected) = self.shape.iter().try_fold(1_usize, |count, dimension| {
            usize::try_from(*dimension)
                .ok()
                .and_then(|dimension| count.checked_mul(dimension))
        }) else {
            return false;
        };
        let data_len = self.data.len();
        data_len != 0 && data_len != expected
    }

    /// Convert a checked logical ordinal to an affine element offset.
    /// `None` means an invalid ordinal/layout or unrepresentable/negative offset. Does not
    /// resolve lazy edges, check backing length at the result, or synchronize residency.
    #[must_use]
    pub fn physical_offset(&self, logical_index: usize) -> Option<usize> {
        let count = self.logical_len()?;
        if logical_index >= count || self.strides.len() != self.shape.len() {
            return None;
        }
        let coordinates = decompose_row_major(logical_index, &self.shape)?;
        self.physical_offset_for_coordinates(&coordinates)
    }

    /// Compute an affine element offset in this descriptor's shape.
    /// `None` means rank/bounds mismatch or offset arithmetic/conversion failure. Does not
    /// check backing length or apply lazy edges; use [`Self::value_at_coordinates`] for a
    /// logical read with edge resolution and residency synchronization.
    #[must_use]
    pub fn physical_offset_for_coordinates(&self, coordinates: &[usize]) -> Option<usize> {
        Self::physical_offset_in_layout(coordinates, &self.shape, &self.strides, self.offset)
    }

    /// Convert an in-range ordinal to coordinates, last axis fastest; a scalar yields `[]`.
    /// `None` means an invalid shape/count or an out-of-range ordinal.
    #[must_use]
    pub fn logical_coordinates(&self, logical_index: usize) -> Option<Vec<usize>> {
        let count = self.logical_len()?;
        if logical_index >= count {
            return None;
        }
        decompose_row_major(logical_index, &self.shape)
    }

    /// Append a shift, saving the affine layout only for the first edge operation.
    /// The displacement must have this tensor's rank; no validation occurs here.
    pub fn push_edge_shift(&mut self, descriptor: RunnerTensorEdgeDescriptor) {
        if self.edge_base.is_none() {
            self.edge_base = Some(TensorEdgeBase {
                shape: self.shape.clone(),
                strides: self.strides.clone(),
                offset: self.offset,
            });
        }
        self.edge_ops.push(TensorEdgeOp::Shift {
            input_shape: self.shape.clone(),
            descriptor,
        });
    }

    /// Resolve the newest optional shift without materializing data.
    /// `false` leaves history unchanged when no shift is eligible or resolution is optional.
    pub fn resolve_edge_shift(
        &mut self,
        resolution: TensorEdgeResolution<RunnerCustomEdgePolicy>,
    ) -> bool {
        let Some(TensorEdgeOp::Shift { descriptor, .. }) =
            self.edge_ops.iter_mut().rev().find(|operation| {
                matches!(
                    operation,
                    TensorEdgeOp::Shift { descriptor, .. }
                        if matches!(descriptor.resolution, TensorEdgeResolution::Optional)
                )
            })
        else {
            return false;
        };
        let Some(resolved) = descriptor.clone().limes(resolution) else {
            return false;
        };
        *descriptor = resolved;
        true
    }

    /// Whether any recorded shift still produces optional holes rather than a resolved policy.
    #[must_use]
    pub fn has_unresolved_edge_shift(&self) -> bool {
        self.edge_ops.iter().any(|operation| {
            matches!(
                operation,
                TensorEdgeOp::Shift { descriptor, .. }
                    if matches!(descriptor.resolution, TensorEdgeResolution::Optional)
            )
        })
    }

    /// Record an inverse for edge-backed tensors after installing the output layout.
    /// Plain affine views encode the transform in strides and need no history entry.
    /// `input_shape` must describe the preceding layout and `inverse` must map this view's
    /// output coordinates back into it; this append does not validate either contract.
    pub fn push_edge_view(&mut self, input_shape: Vec<i64>, inverse: TensorInverseMap) {
        if self.edge_base.is_some() {
            self.edge_ops.push(TensorEdgeOp::View {
                input_shape,
                output_shape: self.shape.clone(),
                inverse,
            });
        }
    }

    /// Swap the last two axes without copying or reading backing storage.
    /// Edge-backed views retain the inverse transform as well as their shared residency.
    #[must_use]
    pub fn transposed_view(&self) -> Option<Self> {
        // Zero-copy view contract over packed storage (prior work Phase 2 wave 1):
        // a transpose crosses every row-padding boundary, so it is refused
        // rather than silently copied or repacked.
        if self.data.packed_facts().is_some() {
            return None;
        }
        let input_shape = self.shape.clone();
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        if shape.len() >= 2 {
            let rank = shape.len();
            shape.swap(rank - 2, rank - 1);
            strides.swap(rank - 2, rank - 1);
        }
        let mut view = self.logical_view(shape, strides, self.offset)?;
        view.push_edge_view(input_shape, TensorInverseMap::TransposeLastTwo);
        Some(view)
    }

    /// Permute axes without copying backing storage. `order` maps output axes to input axes.
    /// Invalid permutations and non-identity permutations of packed storage are refused.
    #[must_use]
    pub fn permuted_view(&self, order: &[usize]) -> Option<Self> {
        let rank = self.shape.len();
        if order.len() != rank || self.strides.len() != rank {
            return None;
        }
        let mut seen = vec![false; rank];
        for &axis in order {
            let entry = seen.get_mut(axis)?;
            if *entry {
                return None;
            }
            *entry = true;
        }
        if self.data.packed_facts().is_some()
            && order
                .iter()
                .enumerate()
                .any(|(axis, &source)| axis != source)
        {
            return None;
        }
        let shape = order.iter().map(|&axis| self.shape[axis]).collect();
        let strides = order.iter().map(|&axis| self.strides[axis]).collect();
        let mut view = self.logical_view(shape, strides, self.offset)?;
        view.push_edge_view(
            self.shape.clone(),
            TensorInverseMap::Permute {
                output_to_input: order.to_vec(),
            },
        );
        Some(view)
    }

    /// Swap two axes without copying. Out-of-range axes and unsupported packed layouts
    /// are refused. Swapping an axis with itself produces an identity view.
    #[must_use]
    pub fn swapped_axes_view(&self, first: usize, second: usize) -> Option<Self> {
        let rank = self.shape.len();
        if first >= rank || second >= rank {
            return None;
        }
        let mut order: Vec<_> = (0..rank).collect();
        order.swap(first, second);
        self.permuted_view(&order)
    }

    /// Add broadcast axes or stretch singleton axes without copying storage.
    /// Globally prefer exact extents; ties select rightmost compatible target axes while
    /// preserving source-axis order. Inserted/stretched axes get zero strides. `None` means
    /// invalid extents/rank, no compatible embedding, or a rejected layout. Backing and
    /// residency remain shared; the view owns its copied and extended edge history.
    ///
    /// Over packed storage a broadcast is admitted exactly while it keeps the inner row
    /// intact: inserted leading axes and outer stretches keep the last axis at the packed
    /// `inner_cols` width with unit stride, while stretching the inner singleton axis (or
    /// inserting a wider target inner axis) gives a zero or changed inner stride and is
    /// refused. The gate is [`Self::packed_layout_is_aligned`], the same one every other
    /// view path uses.
    ///
    /// # Panics
    ///
    /// Can panic when public layout fields were edited to leave fewer strides than axes.
    #[must_use]
    pub fn expanded_view(&self, target_shape: Vec<i64>) -> Option<Self> {
        if target_shape.len() < self.shape.len()
            || target_shape.iter().any(|dimension| *dimension < 0)
            || self.shape.iter().any(|dimension| *dimension < 0)
        {
            return None;
        }
        let source_rank = self.shape.len();
        let target_rank = target_shape.len();
        // Minimize singleton stretches across the whole suffix before choosing axes;
        // greedily taking a nearby match can consume an axis needed by a later extent.
        let impossible = usize::MAX;
        let mut costs = vec![vec![impossible; target_rank + 1]; source_rank + 1];
        costs[source_rank].fill(0);
        for source_axis in (0..source_rank).rev() {
            for first_target_axis in (0..target_rank).rev() {
                let mut best = impossible;
                for target_axis in first_target_axis..target_rank {
                    let source_extent = self.shape[source_axis];
                    let target_extent = target_shape[target_axis];
                    let stretch = if source_extent == target_extent {
                        0
                    } else if source_extent == 1 {
                        1
                    } else {
                        continue;
                    };
                    let suffix = costs[source_axis + 1][target_axis + 1];
                    if suffix != impossible {
                        best = best.min(suffix + stretch);
                    }
                }
                costs[source_axis][first_target_axis] = best;
            }
        }
        let &minimum_stretches = costs.first().and_then(|row| row.first())?;
        if minimum_stretches == impossible {
            return None;
        }

        let mut target_strides = vec![0_isize; target_rank];
        let mut target_to_source = vec![None; target_rank];
        let mut first_target_axis = 0;
        let mut remaining_stretches = minimum_stretches;
        for source_axis in 0..source_rank {
            let mut selected = None;
            // Among equally cheap embeddings, reconstruct from the right to make
            // broadcast-axis placement deterministic.
            for target_axis in (first_target_axis..target_rank).rev() {
                let source_extent = self.shape[source_axis];
                let target_extent = target_shape[target_axis];
                let stretch = if source_extent == target_extent {
                    0
                } else if source_extent == 1 {
                    1
                } else {
                    continue;
                };
                let suffix = costs[source_axis + 1][target_axis + 1];
                if suffix != impossible && suffix + stretch == remaining_stretches {
                    selected = Some((target_axis, stretch));
                    break;
                }
            }
            let (target_axis, stretch) = selected?;
            target_to_source[target_axis] = Some(source_axis);
            target_strides[target_axis] = if stretch == 0 {
                self.strides[source_axis]
            } else {
                0
            };
            remaining_stretches -= stretch;
            first_target_axis = target_axis + 1;
        }
        let mut view = self.logical_view(target_shape, target_strides, self.offset)?;
        view.push_edge_view(
            self.shape.clone(),
            TensorInverseMap::Expand { target_to_source },
        );
        Some(view)
    }

    /// Dense-read gate: logical ordinals equal physical backing indices without edge mapping.
    /// Requires no lazy edge operations, zero origin, and exact row-major strides. Slices,
    /// transposes, and broadcasts can have no edge history yet still fail the stride check.
    /// This proves neither matching backing length nor readable cells: a contiguous prefix
    /// view can pass, as can a malformed short backing. Bulk copy checks length separately.
    #[must_use]
    pub fn is_dense_row_major(&self) -> bool {
        if !self.edge_ops.is_empty() || self.offset != 0 {
            return false;
        }
        Self::try_contiguous_strides(&self.shape).is_some_and(|strides| strides == self.strides)
    }

    /// Independent copy of a fully dense typed backing; `None` for `Values`
    /// storage, non-dense/incomplete layouts, or failed synchronization. Dense views
    /// covering exactly the allocation can also use this path; others copy elementwise.
    fn typed_deep_copy(&self) -> Option<Self> {
        if self.data.kind().is_none()
            || !self.is_dense_row_major()
            || self.logical_len()? != self.data.len()
            || !self.residency.ensure_host(0..self.data.len())
        {
            return None;
        }
        Self::try_contiguous_typed(self.data.clone_storage(), self.shape.clone())
    }

    /// [`Self::value_at`] for an index proved inside this tensor's current logical extent.
    /// A dense row-major tensor skips the logical-extent comparison and reads backing
    /// directly; other layouts retain the checked path. Callers must keep the proof valid
    /// across layout changes. `None` still covers failed synchronization or malformed
    /// backing, and the checked path retains its usual mapping failures.
    #[must_use]
    pub fn value_at_proven(&self, logical_index: usize) -> Option<Value> {
        if self.is_dense_row_major() {
            return self.read_physical(logical_index);
        }
        self.value_at(logical_index)
    }

    /// Read a logical ordinal, resolving edges and synchronizing host storage as needed.
    /// Returned carriers may still share nested aggregate cells with the backing; this is
    /// not a deep copy. `None` means invalid index/layout, unsupported custom dispatch,
    /// missing cells, or a failed download; [`Self::take_residency_error`] retrieves device
    /// faults. `Some(Value::Nil)` is a successful optional edge hole, not a failed read.
    #[must_use]
    pub fn value_at(&self, logical_index: usize) -> Option<Value> {
        if self.is_dense_row_major() {
            let count = self.logical_len()?;
            if logical_index >= count {
                return None;
            }
            return self.read_physical(logical_index);
        }
        let coordinates = self.logical_coordinates(logical_index)?;
        self.value_at_coordinates(&coordinates)
    }

    /// Read a coordinate by reversing view/shift history before accessing the backing.
    /// An optional shifted coordinate outside its input shape yields `Some(Value::Nil)`.
    /// A host custom policy executes its callbacks here through the runner descriptor helpers.
    /// Other invalid mappings, missing cells and download failures give `None`; use
    /// [`Self::resolve_edge_coordinate`] when a custom policy's failure stage matters.
    #[must_use]
    pub fn value_at_coordinates(&self, coordinates: &[usize]) -> Option<Value> {
        self.resolve_edge_coordinate(coordinates).ok().flatten()
    }

    /// Coordinate read that preserves a host custom policy's failure stage.
    ///
    /// An interpreter-resolved custom descriptor is not executed here: its dispatch identity
    /// belongs to the runner's MIR reentry path, so it reads as no value.
    ///
    /// # Errors
    ///
    /// `CustomEdgeValueError` names the failing stage: policy-coordinate validation, remap, read
    /// or transform. Nested reads keep their own stage.
    pub fn resolve_edge_coordinate(
        &self,
        coordinates: &[usize],
    ) -> Result<Option<Value>, CustomEdgeValueError<RunnerError>> {
        if !coordinate_fits(coordinates, &self.shape) {
            return Ok(None);
        }
        if self.edge_ops.is_empty() {
            let Some(physical) = self.physical_offset_for_coordinates(coordinates) else {
                return Ok(None);
            };
            return Ok(self.read_physical(physical));
        }
        self.resolve_edge_chain(self.edge_ops.len(), coordinates)
    }

    /// Undo `operation_count` edge operations, newest first, then read the base layout.
    fn resolve_edge_chain(
        &self,
        operation_count: usize,
        coordinates: &[usize],
    ) -> Result<Option<Value>, CustomEdgeValueError<RunnerError>> {
        if operation_count == 0 {
            let Some(base) = self.edge_base.as_ref() else {
                return Ok(None);
            };
            let Some(physical) = Self::physical_offset_in_layout(
                coordinates,
                &base.shape,
                &base.strides,
                base.offset,
            ) else {
                return Ok(None);
            };
            return Ok(self.read_physical(physical));
        }
        let Some(operation) = self.edge_ops.get(operation_count - 1) else {
            return Ok(None);
        };
        match operation {
            TensorEdgeOp::View {
                input_shape,
                output_shape,
                inverse,
            } => {
                if !coordinate_fits(coordinates, output_shape) {
                    return Ok(None);
                }
                let Some(mapped) =
                    inverse_view_coordinate(coordinates, input_shape, output_shape, inverse)
                else {
                    return Ok(None);
                };
                self.resolve_edge_chain(operation_count - 1, &mapped)
            }
            TensorEdgeOp::Shift {
                input_shape,
                descriptor,
            } => {
                let Some(extents) = input_shape
                    .iter()
                    .map(|dimension| usize::try_from(*dimension).ok())
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };
                let Some(coordinate) = coordinates
                    .iter()
                    .map(|coordinate| i128::try_from(*coordinate).ok())
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };
                match &descriptor.resolution {
                    TensorEdgeResolution::Optional => {
                        let Some(mapped) =
                            resolve_optional(&coordinate, &descriptor.shift, &extents)
                        else {
                            return Ok(Some(Value::Nil));
                        };
                        self.resolve_edge_chain(operation_count - 1, &mapped)
                    }
                    TensorEdgeResolution::Builtin(policy) => {
                        let Some(mapped) =
                            resolve_builtin(*policy, &coordinate, &descriptor.shift, &extents)
                        else {
                            return Ok(None);
                        };
                        self.resolve_edge_chain(operation_count - 1, &mapped)
                    }
                    TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Mir(_)) => Ok(None),
                    TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Host(callbacks)) => {
                        let oracle = callbacks.oracle();
                        resolve_custom_value(
                            &coordinate,
                            &descriptor.shift,
                            &extents,
                            |displaced| oracle.remap(displaced),
                            |mapped| match self.resolve_edge_chain(operation_count - 1, mapped) {
                                Ok(Some(value)) => Ok(value),
                                Ok(None) => Err(RunnerError::internal(
                                    Span::default(),
                                    "resolved tensor edge chain returned no value",
                                )),
                                Err(error) => Err(custom_edge_error(error, Span::default())),
                            },
                            |displaced, value| oracle.transform(displaced, value),
                        )
                        .map(Some)
                    }
                }
            }
        }
    }

    /// Host read of one backing element: the residency synchronization point.
    /// Takes a physical index, not a logical view ordinal. With a residency marker, callers
    /// must keep it in the backing: the download hook runs before the storage bounds check.
    /// `None` means a failed download or an absent/undecodable cell.
    pub fn read_physical(&self, physical: usize) -> Option<Value> {
        if !self
            .residency
            .ensure_host_element(physical, self.data.len())
        {
            return None;
        }
        self.data.get(physical)
    }

    /// Make the host copy of `range` current (a download when the device copy
    /// is the current one). `false` when the download failed; the error is
    /// kept for `host_read_error`. The range counts physical backing elements and must fit
    /// the allocation; no view-to-backing translation or range validation occurs here.
    #[must_use]
    pub fn make_host_current(&self, range: std::ops::Range<usize>) -> bool {
        self.residency.ensure_host(range)
    }

    /// Mark this tensor's storage (and every view of it) device-resident under `token`.
    /// The token must name this backing in `hook`'s dispatcher. `host_current` says the whole
    /// host copy also agrees (an upload), rather than being stale (a kernel result).
    /// This only replaces bookkeeping: it neither uploads nor validates storage, and it
    /// discards the previous marker's cached ranges and retained error for all sharing views.
    /// It does not flush or release a previous token; token lifetime belongs to the dispatcher.
    pub fn mark_device_resident(
        &self,
        token: DeviceToken,
        hook: ResidencyHook,
        host_current: bool,
    ) {
        self.residency.mark(token, hook, host_current);
    }

    /// Mark a device token stale while the full host backing is current. Host reads do not
    /// download, and a device bind uploads this host backing before using the token.
    pub fn mark_device_stale(&self, token: DeviceToken, hook: ResidencyHook) {
        self.residency.mark_device_stale(token, hook);
    }

    /// Device token and device-current flag, or `None` for host-only storage.
    /// `false` means a host write invalidated the device copy. This query does not sync.
    #[must_use]
    pub fn device_residency(&self) -> Option<(DeviceToken, bool)> {
        self.residency.state()
    }

    /// Remove and return the last retained download error, if any, for every sharing view.
    /// `None` does not prove a read succeeded: layout failures store no device error.
    /// A successful retry does not itself clear a retained error; taking it or replacing
    /// the residency marker does. Taking an error does not change which copy is current.
    #[must_use]
    pub fn take_residency_error(&self) -> Option<RunnerError> {
        self.residency.take_error()
    }

    /// The error for a host read of this tensor that yielded nothing: a
    /// device fault stored by a failed residency download surfaces as itself
    /// (the dispatcher's error and issue code); otherwise `fallback`.
    pub fn host_read_error(&self, fallback: impl FnOnce() -> RunnerError) -> RunnerError {
        self.take_residency_error().unwrap_or_else(fallback)
    }

    /// Write through an affine view, downloading stale host data before abandoning device data.
    /// `None` means lazy edge history, invalid index/layout, failed download, or refusal by
    /// the dense element kind. Success makes the device copy stale for all sharing views.
    /// A refused dense store may still synchronize data and invalidate residency. Dense
    /// encoding can round or reject a carrier; declared slot-policy enforcement belongs to
    /// the caller. Boxed element stores retain the supplied value's ordinary clone aliases.
    pub fn set_value_at(&self, logical_index: usize, value: Value) -> Option<()> {
        if !self.edge_ops.is_empty() {
            return None;
        }
        let physical = self.physical_offset(logical_index)?;
        let len = self.data.len();
        if !self.residency.before_write(len) {
            return None;
        }
        self.data.set(physical, &value).then_some(())
    }

    /// [`Self::set_value_at`] for an index proved inside this tensor's current logical extent.
    /// A dense row-major tensor skips logical-extent/stride recomputation and writes backing
    /// directly; other layouts retain the checked path. Device residency invalidation and dense
    /// storage checks remain intact.
    pub fn set_value_at_proven(&self, logical_index: usize, value: Value) -> Option<()> {
        if !self.edge_ops.is_empty() {
            return None;
        }
        let physical = if self.is_dense_row_major() {
            logical_index
        } else {
            self.physical_offset(logical_index)?
        };
        let len = self.data.len();
        if !self.residency.before_write(len) {
            return None;
        }
        self.data.set(physical, &value).then_some(())
    }

    /// Materialize logical reads in row-major order without deep-copying nested carriers.
    /// Empty gives `Some(vec![])`; any failed read discards partial output and gives `None`.
    /// May download device ranges; optional edge holes remain `Value::Nil`.
    #[must_use]
    pub fn logical_values(&self) -> Option<Vec<Value>> {
        if self.is_dense_row_major() {
            let count = self.logical_len()?;
            if !self.residency.ensure_host(0..count) {
                return None;
            }
            // Ordinal == physical offset here, so the storage prefix is the
            // logical read; a short backing fails exactly where the
            // per-element read would.
            return if self.data.len() >= count {
                Some(self.data.values_prefix(count))
            } else {
                None
            };
        }
        (0..self.logical_len()?)
            .map(|index| self.value_at(index))
            .collect()
    }

    /// Read one logical cell while retaining custom edge callback failures.
    ///
    /// Views without lazy edge history read directly through [`Self::value_at`]
    /// without materializing the tensor; views with lazy edge history resolve
    /// only the requested logical cell and return any custom edge failure
    /// unchanged. Callers must not hold locks needed by a custom callback
    /// during this read.
    ///
    /// # Errors
    ///
    /// Returns the original custom edge failure, including the callback stage,
    /// without replacing it with an absent cell.
    pub fn logical_value_checked(
        &self,
        logical_index: usize,
    ) -> Result<Option<Value>, CustomEdgeValueError<RunnerError>> {
        if self.edge_ops.is_empty() {
            return Ok(self.value_at(logical_index));
        }
        let Some(coordinates) = self.logical_coordinates(logical_index) else {
            return Ok(None);
        };
        self.resolve_edge_coordinate(&coordinates)
    }

    /// Materialize logical cells while retaining custom edge callback failures.
    ///
    /// Layout, missing-storage and download failures still return `Ok(None)`; a caller can
    /// retrieve a download error with [`Self::take_residency_error`]. Optional edge holes are
    /// successful `Value::Nil` cells. Like [`Self::logical_values`], aggregate cells are not
    /// deep-copied. Callers must not hold locks needed by a custom callback during this read.
    ///
    /// # Errors
    ///
    /// Returns the original custom edge failure, including the callback stage, without replacing
    /// it with an absent cell or an empty result.
    pub fn logical_values_checked(
        &self,
    ) -> Result<Option<Vec<Value>>, CustomEdgeValueError<RunnerError>> {
        if self.edge_ops.is_empty() {
            return Ok(self.logical_values());
        }
        let Some(count) = self.logical_len() else {
            return Ok(None);
        };
        let mut values = Vec::with_capacity(count);
        for index in 0..count {
            let Some(coordinates) = self.logical_coordinates(index) else {
                return Ok(None);
            };
            let Some(value) = self.resolve_edge_coordinate(&coordinates)? else {
                return Ok(None);
            };
            values.push(value);
        }
        Ok(Some(values))
    }

    /// The dense row-major float prefix of this tensor as plain binary64 values, without
    /// building boxed carriers: binary32 backings widen elementwise exactly as [`Self::get`]
    /// does. This is the unboxed form of [`Self::logical_values`]' fast branch: the same
    /// row-major gate, the same residency request, and the same backing-prefix bounds.
    /// `None` declines — non-dense layouts, deferred zeros, non-float or too-short backings,
    /// or a failed synchronization — and the caller keeps its boxed path unchanged.
    #[must_use]
    pub fn float_prefix(&self, count: usize) -> Option<Vec<f64>> {
        if !self.is_dense_row_major() || self.data.is_deferred_zeros() {
            return None;
        }
        if !self.residency.ensure_host(0..count) {
            return None;
        }
        if self.data.len() < count {
            return None;
        }
        let widened = self
            .data
            .with_slice::<f64, _>(|items| items.get(..count).map(<[f64]>::to_vec))
            .flatten();
        if widened.is_some() {
            return widened;
        }
        self.data
            .with_slice::<f32, _>(|items| {
                items
                    .get(..count)
                    .map(|items| items.iter().map(|item| f64::from(*item)).collect())
            })
            .flatten()
    }

    /// Zero or unrepresentable logical length; malformed shapes count as empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.logical_len().is_none_or(|count| count == 0)
    }

    /// Test row-major stride progression, ignoring singleton-axis strides and origin.
    /// Empty layouts are contiguous. This is not a backing-bounds or edge-history check;
    /// it is weaker than the dense-read gate `is_dense_row_major`.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        let Some(count) = self.logical_len() else {
            return false;
        };
        if count == 0 {
            return true;
        }
        let mut expected = 1_isize;
        for axis in (0..self.shape.len()).rev() {
            let Ok(dimension) = isize::try_from(self.shape[axis]) else {
                return false;
            };
            if dimension > 1 && self.strides.get(axis) != Some(&expected) {
                return false;
            }
            let Some(next) = expected.checked_mul(dimension) else {
                return false;
            };
            expected = next;
        }
        true
    }

    /// Share storage under a shape with the same checked logical count, without copying data.
    /// A changed shape needs contiguity or saved lazy-edge coordinates; unchanged shapes
    /// preserve strides. `None` means invalid/overflowing counts or strides, a non-contiguous
    /// affine reshape, or a rejected layout. No download occurs. Over packed storage the
    /// reshape is zero-copy exactly while the inner row width is unchanged
    /// (`[2, 4, 8] → [8, 8]`); a reshape that changes the last axis crosses
    /// row-padding boundaries and is refused.
    #[must_use]
    pub fn reshaped_view(&self, shape: Vec<i64>) -> Option<Self> {
        if !self.packed_layout_is_aligned(&self.shape, &self.strides, self.offset) {
            return None;
        }
        let input_shape = self.shape.clone();
        let current_count = self.logical_len()?;
        let requested_count = shape.iter().try_fold(1_usize, |count, dimension| {
            usize::try_from(*dimension)
                .ok()
                .and_then(|dimension| count.checked_mul(dimension))
        })?;
        if current_count != requested_count {
            return None;
        }
        let strides = if shape == self.shape {
            self.strides.clone()
        } else if self.edge_base.is_some() || self.is_contiguous() {
            Self::try_contiguous_strides(&shape)?
        } else {
            return None;
        };
        if !self.packed_layout_is_aligned(&shape, &strides, self.offset) {
            return None;
        }
        let mut view = self.logical_view(shape, strides, self.offset)?;
        view.push_edge_view(input_shape, TensorInverseMap::Reshape);
        Some(view)
    }

    /// Share an axis-zero slice, clamping bounds to the axis and preserving lazy edge history.
    /// A zero step, rank-zero input, or unrepresentable layout returns `None`; no cells are read.
    /// Over packed storage the slice is zero-copy only on rank >= 2 with the
    /// last axis equal to the packed inner row (outer rows stay 32-bit
    /// word-aligned); slicing the inner axis of any rank crosses row-padding
    /// boundaries and is refused.
    #[must_use]
    pub fn sliced_axis_zero(&self, start: usize, end: usize, step: usize) -> Option<Self> {
        if step == 0
            || (self.data.packed_facts().is_some() && self.shape.len() < 2)
            || !self.packed_layout_is_aligned(&self.shape, &self.strides, self.offset)
        {
            return None;
        }
        let axis = usize::try_from(*self.shape.first()?).ok()?;
        let end = end.min(axis);
        let start = start.min(end);
        let length = (end - start).div_ceil(step);
        let first_stride = *self.strides.first()?;
        let mut shape = self.shape.clone();
        shape[0] = i64::try_from(length).ok()?;
        let offset = if length == 0 {
            self.offset
        } else {
            self.offset
                .checked_add(isize::try_from(start).ok()?.checked_mul(first_stride)?)?
        };
        let mut strides = self.strides.clone();
        strides[0] = first_stride.checked_mul(isize::try_from(step).ok()?)?;
        if !self.packed_layout_is_aligned(&shape, &strides, offset) {
            return None;
        }
        let mut view = self.logical_view(shape, strides, offset)?;
        view.push_edge_view(
            self.shape.clone(),
            TensorInverseMap::SliceAxis0 { start, step },
        );
        Some(view)
    }

    /// Checked affine element sum, independent of backing length and residency.
    /// `None` covers rank/bounds mismatch and signed offset arithmetic/conversion failures.
    pub fn physical_offset_in_layout(
        coordinates: &[usize],
        shape: &[i64],
        strides: &[isize],
        offset: isize,
    ) -> Option<usize> {
        if coordinates.len() != shape.len() || shape.len() != strides.len() {
            return None;
        }
        let mut physical = offset;
        for ((coordinate, dimension), stride) in coordinates.iter().zip(shape).zip(strides) {
            if *coordinate >= usize::try_from(*dimension).ok()? {
                return None;
            }
            physical =
                physical.checked_add(isize::try_from(*coordinate).ok()?.checked_mul(*stride)?)?;
        }
        usize::try_from(physical).ok()
    }

    /// Bound both ends of the reachable affine range to account for negative strides.
    /// Empty layouts allow a one-past-end origin; an empty scalar seed needs origin zero.
    #[must_use]
    fn layout_fits(data_len: usize, shape: &[i64], strides: &[isize], offset: isize) -> bool {
        if shape.len() != strides.len() {
            return false;
        }
        if shape.is_empty() {
            return if data_len == 0 {
                offset == 0
            } else {
                usize::try_from(offset).is_ok_and(|offset| offset < data_len)
            };
        }
        let Some(element_count) = shape.iter().try_fold(1_usize, |count, dimension| {
            usize::try_from(*dimension)
                .ok()
                .and_then(|dimension| count.checked_mul(dimension))
        }) else {
            return false;
        };
        if element_count == 0 {
            return usize::try_from(offset).is_ok_and(|offset| offset <= data_len);
        }
        let Some((lowest, highest)) = shape.iter().zip(strides).try_fold(
            (offset, offset),
            |(lowest, highest), (dimension, stride)| {
                let extent = isize::try_from(*dimension)
                    .ok()?
                    .checked_sub(1)?
                    .checked_mul(*stride)?;
                if extent < 0 {
                    Some((lowest.checked_add(extent)?, highest))
                } else {
                    Some((lowest, highest.checked_add(extent)?))
                }
            },
        ) else {
            return false;
        };
        usize::try_from(lowest).is_ok()
            && usize::try_from(highest).is_ok_and(|highest| highest < data_len)
    }
}

/// Check rank and per-axis bounds; the empty coordinate fits the rank-zero shape.
#[must_use]
pub fn coordinate_fits(coordinate: &[usize], shape: &[i64]) -> bool {
    coordinate.len() == shape.len()
        && coordinate.iter().zip(shape).all(|(coordinate, extent)| {
            usize::try_from(*extent).is_ok_and(|extent| *coordinate < extent)
        })
}

/// Undo a recorded view in its original coordinate space.
/// `None` means bad coordinates, inconsistent metadata, overflow, or an inverse outside
/// the input shape. Expansion producers must supply a complete, non-duplicated axis map.
pub fn inverse_view_coordinate(
    output_coordinate: &[usize],
    input_shape: &[i64],
    output_shape: &[i64],
    inverse: &TensorInverseMap,
) -> Option<Vec<usize>> {
    if !coordinate_fits(output_coordinate, output_shape) {
        return None;
    }
    match inverse {
        TensorInverseMap::SliceAxis0 { start, step } => {
            if input_shape.len() != output_shape.len() || output_shape.is_empty() || *step == 0 {
                return None;
            }
            let mut coordinate = output_coordinate.to_vec();
            coordinate[0] = start.checked_add(coordinate[0].checked_mul(*step)?)?;
            coordinate_fits(&coordinate, input_shape).then_some(coordinate)
        }
        TensorInverseMap::TransposeLastTwo => {
            let rank = output_shape.len();
            if rank < 2
                || input_shape.len() != rank
                || input_shape[..rank - 2] != output_shape[..rank - 2]
                || input_shape[rank - 2] != output_shape[rank - 1]
                || input_shape[rank - 1] != output_shape[rank - 2]
            {
                return None;
            }
            let mut coordinate = output_coordinate.to_vec();
            coordinate.swap(rank - 2, rank - 1);
            coordinate_fits(&coordinate, input_shape).then_some(coordinate)
        }
        TensorInverseMap::Permute { output_to_input } => {
            let rank = input_shape.len();
            if output_shape.len() != rank || output_to_input.len() != rank {
                return None;
            }
            let mut coordinate = vec![0; rank];
            let mut seen = vec![false; rank];
            for (axis, &source) in output_to_input.iter().enumerate() {
                let entry = seen.get_mut(source)?;
                if *entry || input_shape[source] != output_shape[axis] {
                    return None;
                }
                *entry = true;
                coordinate[source] = output_coordinate[axis];
            }
            coordinate_fits(&coordinate, input_shape).then_some(coordinate)
        }
        TensorInverseMap::Expand { target_to_source } => {
            if target_to_source.len() != output_shape.len()
                || input_shape.len() != target_to_source.iter().flatten().count()
            {
                return None;
            }
            let mut coordinate = vec![0; input_shape.len()];
            for (target_axis, source_axis) in target_to_source.iter().enumerate() {
                if let Some(source_axis) = source_axis {
                    let extent = *input_shape.get(*source_axis)?;
                    // A stretched singleton always reads its sole source cell.
                    coordinate[*source_axis] = if extent == 1 {
                        0
                    } else {
                        output_coordinate[target_axis]
                    };
                }
            }
            coordinate_fits(&coordinate, input_shape).then_some(coordinate)
        }
        TensorInverseMap::Reshape => {
            let flat = flatten_coordinate(output_coordinate, output_shape)?;
            unflatten_coordinate(flat, input_shape)
        }
    }
}

/// Checked row-major ordinal of an in-bounds coordinate; no backing storage is consulted.
fn flatten_coordinate(coordinate: &[usize], shape: &[i64]) -> Option<usize> {
    if !coordinate_fits(coordinate, shape) {
        return None;
    }
    coordinate
        .iter()
        .zip(shape)
        .try_fold(0_usize, |flat, (coordinate, extent)| {
            flat.checked_mul(usize::try_from(*extent).ok()?)?
                .checked_add(*coordinate)
        })
}

/// Check the shape product and ordinal before decomposition, including rank-zero scalars.
fn unflatten_coordinate(flat: usize, shape: &[i64]) -> Option<Vec<usize>> {
    let count = shape.iter().try_fold(1_usize, |count, extent| {
        count.checked_mul(usize::try_from(*extent).ok()?)
    })?;
    if flat >= count {
        return None;
    }
    decompose_row_major(flat, shape)
}

/// Row-major coordinates of a flat ordinal: the last axis varies fastest.
/// Fails when an extent does not fit `usize` or is zero; every caller checks
/// the ordinal against the shape's element count first, so the zero-extent
/// arm only guards direct misuse.
fn decompose_row_major(flat: usize, shape: &[i64]) -> Option<Vec<usize>> {
    let mut remainder = flat;
    let mut coordinates = vec![0; shape.len()];
    for axis in (0..shape.len()).rev() {
        let extent = usize::try_from(shape[axis]).ok()?;
        if extent == 0 {
            return None;
        }
        coordinates[axis] = remainder % extent;
        remainder /= extent;
    }
    Some(coordinates)
}

/// Host-side accumulation buffer indexed by [`Value::GradientHandle`] on the runner.
/// `runtime.rs` owns allocation, accumulation, zeroing, and handle lookup. Data is flat
/// in element order with explicit shape; no device buffer ownership is implied here.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientStorage {
    /// Flat accumulated values, initialized as floating zero by the runtime create operation.
    pub data: Vec<Value>,
    /// Logical parameter extents accompanying the flat buffer; not validated by this struct.
    pub shape: Vec<i64>,
}

/// Small row-major register matrix carried by the CPU runner.
/// Producers must supply `rows * columns` elements; this public struct does not enforce
/// that length or numeric lane types. Register stores duplicate cells rather than aliasing.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixValue {
    /// Logical row count; zero describes a matrix with no rows.
    pub rows: u8,
    /// Logical column count, also the row-major element stride.
    pub columns: u8,
    /// Row-major length `rows * columns`.
    pub data: Vec<Value>,
}

impl MatrixValue {
    /// Borrow the cell at flat offset `row * columns + column`.
    /// Callers must check `row < rows` and `column < columns`: only the flat offset is
    /// bounds-checked here, so an excessive column can otherwise name a later row's cell.
    /// `None` means that offset is absent from `data`, including short malformed storage.
    #[must_use]
    pub fn cell(&self, row: u8, column: u8) -> Option<&Value> {
        let index = usize::from(row) * usize::from(self.columns) + usize::from(column);
        self.data.get(index)
    }

    /// Mutably borrow a flat-indexed cell under the coordinate preconditions of [`Self::cell`].
    /// `None` means the computed offset is outside `data`, not a per-axis bounds check.
    #[must_use]
    pub fn cell_mut(&mut self, row: u8, column: u8) -> Option<&mut Value> {
        let index = usize::from(row) * usize::from(self.columns) + usize::from(column);
        self.data.get_mut(index)
    }
}

/// Conversation-view carrier; routing, ownership, and cleanup are defined in `crate::sermo`.
pub use crate::sermo::SermoValue;

/// Immutable hashable snapshots for maps, ledgers, and sets.
/// [`Value::to_key`] enforces canonical integer carriers and sorted named fields recursively;
/// direct construction does not. Float, decimal-intermediate, and mutable collection carriers
/// are unsupported. Snapshotting prevents later instance-field writes from changing a key.
/// Definition and symbol identities remain local to the executing program/interner.
///
/// Derived equality/hash use the complete key representation, not [`values_equal`]. In
/// particular, instant keys retain precision, and named composite keys compare already-converted
/// parts. A caller constructing keys directly must preserve these canonical forms for lookups
/// to agree with keys produced by the interpreter.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MapKey {
    /// Negative integers only; non-negative integers canonicalize to `UInt`.
    Int(i64),
    /// Non-negative integers of either carrier, plus all unsigned magnitudes:
    /// same-value keys collide, upper-half magnitudes never sign-encode.
    UInt(u64),
    /// An `inf` key beyond the 64-bit carriers (canonical: never a value
    /// `Int`/`UInt` can hold, see [`Value::BigInt`]).
    BigInt(Magnus),
    /// Canonical rational key, distinct from integer keys.
    Rational(handroll::Rational),
    /// Boolean key, distinct from integer magnitudes.
    Bool(bool),
    /// Owned text key; ASCII and character carriers also canonicalize to this form.
    Str(String),
    /// One absolute instant: nanoseconds since the Unix epoch and declared precision.
    /// Producers preserve the instant's precision-truncated nanoseconds. Both fields take
    /// part in key equality/hash, unlike the coarser-precision equality of [`values_equal`].
    Instant(i64, InstansPraecisio),
    /// Shared absent/no-result key: both `Nil` and `Unit` map here, and iteration reads
    /// it back as [`Value::Nil`]. Key conversion therefore loses which sentinel was supplied.
    Unit,
    /// Composite `iuncta` key: hashable when every part is.
    Tuple(Vec<MapKey>),
    /// A `class` / `genus` value key: its definition plus fields sorted by
    /// symbol, so equal instances compare independently of allocation.
    Struct(DefId, Vec<(Symbol, MapKey)>),
    /// A `discretio` variant key: the variant's `DefId` plus its
    /// payload fields as `(name, key)` pairs, sorted by symbol so hashing is
    /// order-stable.
    Enum(DefId, Vec<(Symbol, MapKey)>),
}

impl MapKey {
    /// Reconstruct a value for map-key or set-element iteration when no declared type is known.
    /// Composite mutable cells are freshly allocated. Canonicalization is not reversed here:
    /// callers that know the MIR key/element type restore its carrier at the iteration site.
    /// Non-negative integers become `UInt`, character keys become `Str`, and `Unit` keys
    /// become `Nil`; definition IDs and field symbols still require their original context.
    #[must_use]
    pub fn to_value(&self) -> Value {
        match self {
            MapKey::Int(v) => Value::Int(*v),
            MapKey::UInt(v) => Value::UInt(*v),
            MapKey::BigInt(v) => Value::BigInt(Rc::new(v.clone())),
            MapKey::Rational(v) => Value::Rational(Rc::new(v.clone())),
            MapKey::Bool(v) => Value::Bool(*v),
            MapKey::Str(v) => Value::Str(v.clone().into()),
            MapKey::Instant(nanos, precision) => {
                Value::Instant(Instans::from_nanos(*nanos, *precision))
            }
            MapKey::Unit => Value::Nil,
            MapKey::Tuple(parts) => Value::Tuple(parts.iter().map(MapKey::to_value).collect()),
            MapKey::Struct(def, parts) => Value::Struct(
                *def,
                Rc::new(RefCell::new(
                    parts
                        .iter()
                        .map(|(name, key)| (*name, key.to_value()))
                        .collect(),
                )),
            ),
            MapKey::Enum(def, parts) => Value::EnumVariant(
                *def,
                Rc::new(RefCell::new(
                    parts
                        .iter()
                        .map(|(name, key)| (*name, key.to_value()))
                        .collect(),
                )),
            ),
        }
    }

    /// Plain-text key spelling for document encoders (JSON/TOML object
    /// keys); a composite key spells its parts comma-separated.
    /// `Unit` spells as empty text. Named composites include numeric definition/symbol IDs,
    /// not resolved source names; there is no escaping or uniqueness guarantee for this
    /// lossy spelling. Use the key itself, not this string, for equality or lookup.
    #[must_use]
    pub fn document_key(&self) -> String {
        match self {
            MapKey::Str(value) => value.clone(),
            MapKey::Instant(nanos, precision) => {
                Instans::from_nanos(*nanos, *precision).to_rfc3339()
            }
            MapKey::Int(value) => value.to_string(),
            MapKey::UInt(value) => value.to_string(),
            MapKey::BigInt(value) => value.to_string(),
            MapKey::Rational(value) => format!("{}/{}", value.numerator(), value.denominator()),
            MapKey::Bool(value) => value.to_string(),
            MapKey::Unit => String::new(),
            MapKey::Tuple(parts) => parts
                .iter()
                .map(MapKey::document_key)
                .collect::<Vec<_>>()
                .join(","),
            MapKey::Struct(def, parts) => {
                let joined = parts
                    .iter()
                    .map(|(name, key)| format!("{}.{}", name.0, key.document_key()))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("class{}#{joined}", def.0)
            }
            MapKey::Enum(def, parts) => {
                let joined = parts
                    .iter()
                    .map(|(name, key)| format!("{}.{}", name.0, key.document_key()))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{}#{joined}", def.0)
            }
        }
    }
}

/// Insertion-ordered ledger (`tabulae<K, V>`): the native map from key to
/// slot number plus an array of entries in insertion order. Removal leaves a
/// hole in the array; holes are dropped, and slots renumbered, when the table
/// rebuilds. The slot number is never visible to a program, and order is part
/// of a ledger's equality. Equality compares live key/value pairs with derived `Value`
/// equality, ignoring tombstones and physical slot numbers. Cloning copies the ledger
/// structure but keeps ordinary aliases inside its values; it is not a deep copy.
///
/// Callers must use the same canonical keys for insertion and lookup, normally through
/// [`Value::to_key`]. No ledger operation canonicalizes or validates a directly built key.
#[derive(Debug, Clone, Default)]
pub struct LedgerValue {
    // Every indexed key names exactly one live entry; tombstones have no index entry.
    index: FxHashMap<MapKey, usize>,
    // Stable insertion slots until compaction; `None` is a removed entry, not a nil value.
    entries: Vec<Option<(MapKey, Value)>>,
    // Excludes tombstones so length queries do not scan the slot array.
    live: usize,
}

impl LedgerValue {
    /// Empty ledger with no entries or tombstones; equivalent to `Default::default()`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            index: FxHashMap::default(),
            entries: Vec::new(),
            live: 0,
        }
    }

    /// Insert or replace: an existing key keeps its slot, a new key is pushed
    /// at the end. The caller supplies a canonical [`MapKey`]; this does not normalize it.
    /// Values are stored as supplied, so shared carriers retain their existing aliases.
    pub fn insert(&mut self, key: MapKey, value: Value) {
        if let Some(&slot) = self.index.get(&key) {
            self.entries[slot] = Some((key, value));
            return;
        }
        self.index.insert(key.clone(), self.entries.len());
        self.entries.push(Some((key, value)));
        self.live += 1;
    }

    /// Borrow an existing value, or `None` for an absent key; stored `Nil` is still `Some`.
    #[must_use]
    pub fn get(&self, key: &MapKey) -> Option<&Value> {
        let slot = *self.index.get(key)?;
        self.entries.get(slot)?.as_ref().map(|(_, value)| value)
    }

    /// Whether the key has a live entry, independent of its stored value.
    #[must_use]
    pub fn contains_key(&self, key: &MapKey) -> bool {
        self.index.contains_key(key)
    }

    /// Remove a key: its slot becomes a hole and the key is dropped from the
    /// index. Holes over half the entry array trigger a compaction preserving live order.
    /// Returns the removed value, or `None` without mutation when the key is absent.
    /// Reinserting a removed key appends it rather than reclaiming its previous position.
    pub fn remove(&mut self, key: &MapKey) -> Option<Value> {
        let slot = self.index.remove(key)?;
        let (_, value) = self.entries.get_mut(slot)?.take()?;
        self.live -= 1;
        let holes = self.entries.len() - self.live;
        if holes > self.entries.len() / 2 {
            self.compact();
        }
        Some(value)
    }

    /// Rebuild both storage and index together so renumbered live slots still agree.
    /// Flattening preserves insertion order; no tombstone contributes to `live`.
    fn compact(&mut self) {
        let entries = std::mem::take(&mut self.entries);
        self.entries = entries.into_iter().flatten().map(Some).collect();
        let mut index = FxHashMap::default();
        for (slot, entry) in self.entries.iter().enumerate() {
            if let Some((key, _)) = entry {
                index.insert(key.clone(), slot);
            }
        }
        self.index = index;
    }

    /// Number of live entries, excluding removed slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Whether no live entries remain, regardless of retained tombstones.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Live entries in slot (insertion) order.
    pub fn iter(&self) -> impl Iterator<Item = (&MapKey, &Value)> {
        self.entries
            .iter()
            .filter_map(Option::as_ref)
            .map(|(key, value)| (key, value))
    }

    /// Live keys in slot (insertion) order.
    pub fn keys(&self) -> impl Iterator<Item = &MapKey> {
        self.entries
            .iter()
            .filter_map(Option::as_ref)
            .map(|(key, _)| key)
    }

    /// Live values in slot (insertion) order.
    pub fn values(&self) -> impl Iterator<Item = &Value> {
        self.entries
            .iter()
            .filter_map(Option::as_ref)
            .map(|(_, value)| value)
    }

    /// Take every live value out of the ledger for deterministic resource
    /// teardown. The normal ledger drop order is an implementation detail;
    /// storage cleanup needs the same direct-resource-first ordering as other
    /// aggregates.
    pub fn take_values(&mut self) -> Vec<Value> {
        self.index.clear();
        self.live = 0;
        self.entries
            .drain(..)
            .filter_map(|entry| entry.map(|(_, value)| value))
            .collect()
    }
}

impl PartialEq for LedgerValue {
    // Order is observable for ledgers; pair equality here uses derived `Value::PartialEq`,
    // not the cross-carrier normalization performed by `values_equal` on lists.
    fn eq(&self, other: &Self) -> bool {
        self.live == other.live && self.iter().eq(other.iter())
    }
}

// Copy and value conversion

fn release_nested_values(values: impl IntoIterator<Item = Value>) {
    let mut nested = Vec::new();
    for value in values {
        if matches!(value, Value::Conversation(_)) {
            drop(value);
        } else {
            nested.push(value);
        }
    }
    for value in nested {
        value.release_storage();
    }
}

fn copy_memo_cell<T>(
    rc: &Rc<RefCell<T>>,
    memo: &mut FxHashMap<*const (), Value>,
    wrap: impl Fn(Rc<RefCell<T>>) -> Value,
    copy: impl FnOnce(&T, &mut FxHashMap<*const (), Value>) -> T,
    empty: impl FnOnce() -> T,
) -> Value {
    let key = Rc::as_ptr(rc).cast::<()>();
    if let Some(done) = memo.get(&key) {
        return done.clone();
    }
    // Register the fresh cell before descending so a cycle back to this source resolves.
    let fresh = Rc::new(RefCell::new(empty()));
    memo.insert(key, wrap(Rc::clone(&fresh)));
    let copied = copy(&rc.borrow(), memo);
    *fresh.borrow_mut() = copied;
    wrap(fresh)
}

fn copy_memo_fields(
    source: &FxHashMap<Symbol, Value>,
    memo: &mut FxHashMap<*const (), Value>,
) -> FxHashMap<Symbol, Value> {
    source
        .iter()
        .map(|(name, value)| (*name, value.deep_copy_memo(memo)))
        .collect()
}

fn copy_memo_elements(source: &[Value], memo: &mut FxHashMap<*const (), Value>) -> Vec<Value> {
    source
        .iter()
        .map(|value| value.deep_copy_memo(memo))
        .collect()
}

fn deep_copy_collection(value: &Value, memo: &mut FxHashMap<*const (), Value>) -> Option<Value> {
    let copied = match value {
        Value::Array(rc) => copy_memo_cell(
            rc,
            memo,
            Value::Array,
            |items, memo| copy_memo_elements(items, memo),
            Vec::new,
        ),
        Value::ComplexList(rc) => {
            let key = Rc::as_ptr(rc).cast::<()>();
            if let Some(done) = memo.get(&key) {
                done.clone()
            } else {
                let copied = Value::ComplexList(Rc::new(RefCell::new(rc.borrow().clone())));
                memo.insert(key, copied.clone());
                copied
            }
        }
        Value::Vector(rc) => copy_memo_cell(
            rc,
            memo,
            Value::Vector,
            |items, memo| copy_memo_elements(items, memo),
            Vec::new,
        ),
        Value::Tensor(rc) => copy_memo_cell(
            rc,
            memo,
            Value::Tensor,
            |tensor, memo| {
                if let Some(copied) = tensor.typed_deep_copy() {
                    return copied;
                }
                TensorValue::try_contiguous(
                    copy_memo_elements(&tensor.logical_values().unwrap_or_default(), memo),
                    tensor.shape.clone(),
                )
                .unwrap_or_else(|| tensor.clone())
            },
            TensorValue::empty,
        ),
        Value::Matrix(rc) => {
            let source = rc.borrow();
            let mut copied = source.clone();
            copied.data = copy_memo_elements(&source.data, memo);
            Value::Matrix(Rc::new(RefCell::new(copied)))
        }
        Value::Map(rc) => copy_memo_cell(
            rc,
            memo,
            Value::Map,
            |map, memo| {
                map.iter()
                    .map(|(key, value)| (key.clone(), value.deep_copy_memo(memo)))
                    .collect()
            },
            FxHashMap::default,
        ),
        Value::Ledger(rc) => copy_memo_cell(
            rc,
            memo,
            Value::Ledger,
            |ledger, memo| {
                let mut copied = LedgerValue::new();
                for (key, value) in ledger.iter() {
                    copied.insert(key.clone(), value.deep_copy_memo(memo));
                }
                copied
            },
            LedgerValue::new,
        ),
        Value::Set(rc) => Value::Set(Rc::new(RefCell::new(rc.borrow().clone()))),
        _ => return None,
    };
    Some(copied)
}

impl Value {
    /// Whether a supported cell reachable from `self` is the root cell of `candidate`.
    /// This is directional: only `self` is traversed, and tensors, matrices, sets, and
    /// immutable handles are not identity matches here. Outer cells must have matching
    /// carrier variants; conversations instead compare their underlying conversation identity.
    /// Visited aggregate identities prevent cycles from repeating. The frame's implicit-value
    /// cache uses this to discard copies retaining a released lexical resource graph. A cached
    /// aggregate that merely contains the released storage is deliberately kept: its own root
    /// may back a different, still-live slot whose value ID can be read again, and the lease it
    /// retains ends when the frame's value cache clears.
    ///
    /// # Panics
    ///
    /// Traversed cells and compared conversation views must not be mutably borrowed.
    #[must_use]
    pub fn shares_storage(&self, candidate: &Value) -> bool {
        // Conversations compare their underlying resource identity, not just view handles;
        // ordinary supported aggregates compare their shared outer cell.
        fn same_cell(left: &Value, right: &Value) -> bool {
            match (left, right) {
                (Value::Conversation(left), Value::Conversation(right)) => {
                    Rc::ptr_eq(&left.borrow().conversation, &right.borrow().conversation)
                }
                (Value::Array(left), Value::Array(right)) => Rc::ptr_eq(left, right),
                (Value::ComplexList(left), Value::ComplexList(right)) => Rc::ptr_eq(left, right),
                (Value::Vector(left), Value::Vector(right)) => Rc::ptr_eq(left, right),
                (Value::Map(left), Value::Map(right)) => Rc::ptr_eq(left, right),
                (Value::Ledger(left), Value::Ledger(right)) => Rc::ptr_eq(left, right),
                (Value::SharedCell(left), Value::SharedCell(right)) => Rc::ptr_eq(left, right),
                (Value::Record(left, _), Value::Record(right, _))
                | (Value::Struct(_, left), Value::Struct(_, right))
                | (Value::EnumVariant(_, left), Value::EnumVariant(_, right))
                | (Value::ClosureEnvironment(_, left), Value::ClosureEnvironment(_, right)) => {
                    Rc::ptr_eq(left, right)
                }
                _ => false,
            }
        }

        // Record identities before descending so resource-bearing cyclic graphs terminate.
        fn walk(value: &Value, candidate: &Value, seen: &mut FxHashSet<*const ()>) -> bool {
            if same_cell(value, candidate) {
                return true;
            }
            let identity = match value {
                Value::Array(cell) => Some(Rc::as_ptr(cell).cast::<()>()),
                Value::ComplexList(cell) => Some(Rc::as_ptr(cell).cast::<()>()),
                Value::Vector(cell) => Some(Rc::as_ptr(cell).cast::<()>()),
                Value::Map(cell) => Some(Rc::as_ptr(cell).cast::<()>()),
                Value::Ledger(cell) => Some(Rc::as_ptr(cell).cast::<()>()),
                Value::SharedCell(cell) => Some(Rc::as_ptr(cell).cast::<()>()),
                Value::Record(cell, _)
                | Value::Struct(_, cell)
                | Value::EnumVariant(_, cell)
                | Value::ClosureEnvironment(_, cell) => Some(Rc::as_ptr(cell).cast::<()>()),
                _ => None,
            };
            if let Some(identity) = identity
                && !seen.insert(identity)
            {
                return false;
            }
            match value {
                Value::Struct(_, fields)
                | Value::EnumVariant(_, fields)
                | Value::Record(fields, _)
                | Value::ClosureEnvironment(_, fields) => fields
                    .borrow()
                    .values()
                    .any(|value| walk(value, candidate, seen)),
                Value::Array(values) | Value::Vector(values) => values
                    .borrow()
                    .iter()
                    .any(|value| walk(value, candidate, seen)),
                Value::Tuple(values) => values.iter().any(|value| walk(value, candidate, seen)),
                Value::Map(values) => values
                    .borrow()
                    .values()
                    .any(|value| walk(value, candidate, seen)),
                Value::Ledger(values) => values
                    .borrow()
                    .values()
                    .any(|value| walk(value, candidate, seen)),
                Value::SharedCell(value) => walk(&value.borrow(), candidate, seen),
                Value::Closure(_, _, environment) => walk(environment, candidate, seen),
                _ => false,
            }
        }

        walk(self, candidate, &mut FxHashSet::default())
    }

    /// Release resource-bearing values in an aggregate without relying on
    /// `HashMap` field-drop order. A prepared writer owns a direct lease and
    /// also retains its parent transaction; direct sermo fields must therefore
    /// drop before nested aggregate fields so the writer closes before the
    /// transaction rolls back. Uniquely owned supported cells are drained recursively;
    /// aliased cells are left intact, with only temporary direct-sermo clones released.
    /// This can run resource destructors, but does not forcibly invalidate surviving aliases.
    /// Tensors, matrices, and opaque carriers outside the explicit traversal use ordinary drop,
    /// not this aggregate-specific ordering. This is distinct from an ordinary Rust `Drop`
    /// implementation: the frame teardown and lexical release paths call it explicitly.
    ///
    /// # Panics
    ///
    /// A uniquely owned traversed cell must permit mutable borrowing; aliased inspected cells
    /// must permit shared borrowing. Panics from resource cleanup are not caught here.
    pub fn release_storage(self) {
        // Two passes close direct leases before recursively releasing their parent resources,
        // regardless of the source aggregate's field or iteration order.
        match self {
            Value::Conversation(_) => {}
            Value::Struct(_def, fields) | Value::EnumVariant(_def, fields) => {
                if Rc::strong_count(&fields) == 1 {
                    let fields = std::mem::take(&mut *fields.borrow_mut());
                    release_nested_values(fields.into_values());
                } else {
                    let direct = fields
                        .borrow()
                        .values()
                        .filter(|value| matches!(value, Value::Conversation(_)))
                        .cloned()
                        .collect::<Vec<_>>();
                    release_nested_values(direct);
                }
            }
            Value::Record(fields, _) | Value::ClosureEnvironment(_, fields) => {
                if Rc::strong_count(&fields) == 1 {
                    let fields = std::mem::take(&mut *fields.borrow_mut());
                    release_nested_values(fields.into_values());
                } else {
                    let direct = fields
                        .borrow()
                        .values()
                        .filter(|value| matches!(value, Value::Conversation(_)))
                        .cloned()
                        .collect::<Vec<_>>();
                    release_nested_values(direct);
                }
            }
            Value::Array(values) | Value::Vector(values) => {
                if Rc::strong_count(&values) == 1 {
                    let values = std::mem::take(&mut *values.borrow_mut());
                    release_nested_values(values);
                } else {
                    let direct = values
                        .borrow()
                        .iter()
                        .filter(|value| matches!(value, Value::Conversation(_)))
                        .cloned()
                        .collect::<Vec<_>>();
                    release_nested_values(direct);
                }
            }
            Value::Map(values) => {
                if Rc::strong_count(&values) == 1 {
                    let values = std::mem::take(&mut *values.borrow_mut());
                    release_nested_values(values.into_values());
                } else {
                    let direct = values
                        .borrow()
                        .values()
                        .filter(|value| matches!(value, Value::Conversation(_)))
                        .cloned()
                        .collect::<Vec<_>>();
                    release_nested_values(direct);
                }
            }
            Value::Ledger(values) => {
                if Rc::strong_count(&values) == 1 {
                    let values = values.borrow_mut().take_values();
                    release_nested_values(values);
                } else {
                    let direct = values
                        .borrow()
                        .values()
                        .filter(|value| matches!(value, Value::Conversation(_)))
                        .cloned()
                        .collect::<Vec<_>>();
                    release_nested_values(direct);
                }
            }
            Value::Tuple(values) => release_nested_values(values),
            Value::Closure(_, _, environment) => environment.release_storage(),
            Value::SharedCell(value) => {
                if Rc::strong_count(&value) == 1 {
                    let value = std::mem::replace(&mut *value.borrow_mut(), Value::Unit);
                    value.release_storage();
                } else if matches!(&*value.borrow(), Value::Conversation(_)) {
                    value.borrow().clone().release_storage();
                }
            }
            other => drop(other),
        }
    }

    /// A store of a register-class value owns its storage: vectors and
    /// matrices are silent values, so `b ← a` copies and a later lane write
    /// through one binding never reaches another. Tensors and every heap
    /// container keep their reference store.
    /// A vector's lanes are numeric scalars, so the deep duplicate is the
    /// whole copy. Non-register carriers are returned unchanged.
    ///
    /// # Panics
    ///
    /// Register copying inherits the borrow and recursion limits of [`Self::deep_copy`].
    #[must_use]
    #[inline]
    pub fn copied_register_class(self) -> Value {
        match self {
            Value::Vector(_) | Value::Matrix(_) => self.deep_copy(),
            other => other,
        }
    }

    /// `count` stored copies of this value: a register-class vector or matrix gives each
    /// element its own lanes, every other carrier clones as usual.
    #[must_use]
    pub fn repeated_stores(&self, count: usize) -> Vec<Value> {
        if matches!(self, Value::Vector(_) | Value::Matrix(_)) {
            (0..count).map(|_| self.deep_copy()).collect()
        } else {
            vec![self.clone(); count]
        }
    }

    /// Duplicate payload containers for an explicit copy boundary.
    ///
    /// Arrays, vectors, tensors, maps, ledgers, records, structs, and variants use a memo
    /// to preserve repeated outer-cell references and cycles within that supported graph.
    /// Sets and matrices get fresh cells without memoizing their outer identity. Tuples
    /// copy their parts, byte buffers copy their bytes, and immutable text stays shared.
    /// Closures, environments, shared binding cells, conversations, cursors, and other
    /// opaque carriers follow ordinary clone behavior instead. No semantic type, declared
    /// collection bound, or numeric destination policy is checked by copying.
    ///
    /// Tensor memoization uses descriptor-cell identity, not dense-allocation identity:
    /// distinct source views sharing one backing need not share their copied backings.
    /// Tensor copies materialize logical values, with a typed fast path for dense storage.
    /// This API has no error channel: an unavailable logical read currently becomes empty
    /// backing; if contiguous strides cannot be constructed, the descriptor clone retains
    /// the source backing. Thus fresh storage is not guaranteed for malformed tensor layouts.
    /// May synchronize resident tensors and retain a download error on the source.
    ///
    /// # Panics
    ///
    /// Panics on conflicting mutable `RefCell` borrows. Cycles through non-memoized matrix
    /// cells are not supported and can recurse without bound.
    #[must_use]
    pub fn deep_copy(&self) -> Value {
        self.deep_copy_memo(&mut FxHashMap::default())
    }

    /// Rebuild supported cells using source allocation identity, not content equality.
    /// The memo owns partially constructed destinations until recursive population completes.
    fn deep_copy_memo(&self, memo: &mut FxHashMap<*const (), Value>) -> Value {
        if let Some(copied) = deep_copy_collection(self, memo) {
            return copied;
        }
        match self {
            Value::Record(rc, written) => {
                let written = Rc::clone(written);
                copy_memo_cell(
                    rc,
                    memo,
                    move |fields| Value::Record(fields, Rc::clone(&written)),
                    copy_memo_fields,
                    FxHashMap::default,
                )
            }
            Value::Struct(def, rc) => {
                let def = *def;
                copy_memo_cell(
                    rc,
                    memo,
                    move |fields| Value::Struct(def, fields),
                    copy_memo_fields,
                    FxHashMap::default,
                )
            }
            Value::EnumVariant(def, rc) => {
                let def = *def;
                copy_memo_cell(
                    rc,
                    memo,
                    move |fields| Value::EnumVariant(def, fields),
                    copy_memo_fields,
                    FxHashMap::default,
                )
            }
            Value::Tuple(items) => Value::Tuple(copy_memo_elements(items, memo)),
            Value::Bytes(bytes) => Value::Bytes(bytes.to_vec().into()),
            other => other.clone(),
        }
    }

    /// Extract a boolean without truthiness conversion.
    ///
    /// # Errors
    ///
    /// Returns an internal runner error at `span` for every non-`Bool` carrier.
    pub fn as_bool(&self, span: Span) -> Result<bool, RunnerError> {
        match self {
            Value::Bool(value) => Ok(*value),
            _ => Err(RunnerError::internal(span, "expected bivalens operand")),
        }
    }

    /// Extract a non-negative machine-sized position from `Int` or `UInt`.
    ///
    /// # Errors
    ///
    /// Negative values, magnitudes outside `usize`, and other carriers all use the
    /// negative-index trap at `span`; this does not check any collection's bounds.
    /// The raise selects the exact payload-free `IndexFault.NegativeIndex`
    /// identity (`Trap::fault_identity`, `ERR018`), so the record a `cape` or a
    /// fault surface sees names the declared variant rather than a bare sentence.
    pub fn as_index(&self, span: Span) -> Result<usize, RunnerError> {
        let negative_index = || RunnerError::trap(span, &Trap::NegativeIndex);
        match self {
            Value::Int(value) => usize::try_from(*value).map_err(|_| negative_index()),
            Value::UInt(value) => usize::try_from(*value).map_err(|_| negative_index()),
            _ => Err(negative_index()),
        }
    }

    /// Render owned display text with no top-level declared numeric-width override.
    /// Uses the metadata, effects, and failure contract of [`Self::display_typed`].
    ///
    /// # Errors
    ///
    /// Propagates recursive display failures, including tensor layout/download failures.
    ///
    /// # Panics
    ///
    /// Inherits the borrow, symbol-context, and recursion preconditions of [`Self::display_typed`].
    pub fn display(
        &self,
        interner: &Interner,
        order: FieldOrder<'_>,
        span: Span,
    ) -> Result<String, RunnerError> {
        self.display_typed(interner, order, span, None)
    }

    /// Render owned text using the matching interner, display context, and numeric width.
    /// Non-f64 float display uses binary32 spelling; decimal width restores an integer
    /// carrier's scale. `None` uses carrier defaults, not type inference. Bare text is
    /// unquoted, `Unit` is empty, and composite quoting depends on the display context.
    /// Unshaped tuples use debug text. Outside dynamic mode, lists and construction fields
    /// quote text; map and ledger values use bare display in either mode. Ordinary map/set order
    /// is unspecified and passes through the process-wide shuffle configuration; ledger order
    /// is insertion order. This is display, not a serialization/round-trip API, and performs
    /// no output through the host. Reading a tensor for display may download device storage.
    ///
    /// # Errors
    ///
    /// Propagates nested failures. Invalid/unreadable tensor layouts report an internal
    /// error at `span`; a retained residency-download error takes precedence.
    ///
    /// # Panics
    ///
    /// Conflicting mutable cell borrows panic; cyclic value graphs can recurse indefinitely.
    /// Symbols must belong to `interner`, whose lookup contract applies to every field.
    pub fn display_typed(
        &self,
        interner: &Interner,
        order: FieldOrder<'_>,
        span: Span,
        float_width: Option<NumericWidth>,
    ) -> Result<String, RunnerError> {
        Ok(match self {
            Value::Int(v) => match order.bits {
                Some(width) if *v >= 0 => display_bits(v.cast_unsigned(), width),
                _ => display_int_at_width(*v, float_width),
            },
            Value::UInt(v) => order
                .bits
                .map_or_else(|| v.to_string(), |width| display_bits(*v, width)),
            Value::BigInt(v) => order
                .bits
                .map_or_else(|| v.to_string(), |width| display_bits_magnus(v, width)),
            Value::Rational(v) => format!("{}/{}", v.numerator(), v.denominator()),
            Value::Dec(carrier, scale) => crate::decimal::format(*carrier, *scale),
            Value::DecWide(carrier, scale) => crate::decimal::format_wide(carrier, *scale),
            Value::Float(v) => display_float_at_width(*v, float_width),
            Value::Complex(re, im) => {
                let re_s = display_float_at_width(*re, float_width);
                if im.is_sign_negative() && !im.is_nan() {
                    let im_s = display_float_at_width(im.abs(), float_width);
                    format!("{re_s} - {im_s}i")
                } else {
                    let im_s = display_float_at_width(*im, float_width);
                    format!("{re_s} + {im_s}i")
                }
            }
            Value::Bool(v) => display_bivalens(*v, order.tokens).to_owned(),
            Value::Str(v) => display_text_payload(v).to_owned(),
            Value::Ascii(b) => display_char(char::from(*b)),
            Value::Char(ch) => display_char(*ch),
            Value::Nil => order.tokens.none.clone(),
            Value::Unit => String::new(),
            // A bounded byte buffer is `list<b8, N>` when the operand's static type says
            // so: the bits hint renders the initialized prefix as the same bit-token list
            // an unbounded `list<b8>` value prints. Without the hint this is the `octeti`
            // byte carrier and keeps the lossy text rendering.
            Value::Bytes(bytes) => display_byte_buffer(bytes, interner, order, span, float_width)?,
            Value::Instant(value) => value.to_rfc3339(),
            Value::Regex(program) => program.pattern().to_owned(),
            Value::Match(found) => found.text.clone(),
            Value::Conversation(sermo) => {
                format!("sermo({})", sermo.borrow().conversation.borrow().route)
            }
            Value::Function(id) => format!("function f{}", id.0),
            Value::Closure(id, environment, _) => {
                format!("closure f{} env{}", id.0, environment.0)
            }
            Value::ClosureEnvironment(id, _) => format!("closure env{}", id.0),
            Value::SharedCell(cell) => {
                cell.borrow()
                    .display_typed(interner, order, span, float_width)?
            }
            Value::Array(items) => {
                display_list(&items.borrow(), interner, order, span, float_width)?
            }
            Value::ComplexList(cell) => {
                let cell = cell.borrow();
                let values: Vec<_> = (0..cell.len())
                    .map(|i| cell.get(i))
                    .collect::<Option<_>>()
                    .ok_or_else(|| {
                        RunnerError::internal(span, "complex list has invalid storage layout")
                    })?;
                display_list(&values, interner, order, span, float_width)?
            }
            Value::Tensor(tensor) => {
                let tensor = tensor.borrow();
                let values = tensor.logical_values().ok_or_else(|| {
                    tensor.host_read_error(|| {
                        RunnerError::internal(span, "tensor view has invalid storage layout")
                    })
                })?;
                display_list(&values, interner, order, span, float_width)?
            }
            Value::Vector(lanes) => {
                display_list(&lanes.borrow(), interner, order, span, float_width)?
            }
            Value::Matrix(matrix) => {
                display_matrix(&matrix.borrow(), interner, order, span, float_width)?
            }
            Value::Map(entries) => {
                display_tabula_map(&entries.borrow(), interner, order, span, float_width)?
            }
            Value::Ledger(entries) => {
                display_ledger(&entries.borrow(), interner, order, span, float_width)?
            }
            Value::Struct(def, fields) => {
                display_tabula_struct(*def, fields, interner, order, span, float_width)?
            }
            Value::Record(fields, written) => {
                display_record(fields, written, interner, order, span)?
            }
            Value::EnumVariant(def, fields) => {
                display_enum_variant(*def, fields, interner, order, span)?
            }
            Value::Tuple(items) => display_tuple_value(items, interner, order, span, self)?,
            Value::Set(cell) => display_set(&cell.borrow(), interner, order, span, float_width)?,
            Value::GradientHandle(id) => format!("gradient-handle#{id}"),
            Value::Cursor(_) => "cursor".to_owned(),
        })
    }

    /// Snapshot a hashable value, canonicalizing integer and text carriers recursively.
    /// Non-negative integers use `UInt`; ASCII/characters use text; `Nil` and `Unit` merge.
    /// Named fields sort by symbol ID, so insertion order and cell allocation do not matter.
    /// Instant keys retain both epoch nanoseconds and declared precision; no coarser-precision
    /// normalization is performed. Empty tuples and payload-free named values remain distinct
    /// composite keys, rather than merging with the `Nil`/`Unit` key.
    ///
    /// # Errors
    ///
    /// Unsupported carriers, including floats and mutable collections, fail at `span`;
    /// one unsupported composite member rejects the whole key. `Magnus` inputs must
    /// already satisfy their carrier invariant; this method does not recanonicalize them.
    ///
    /// # Panics
    ///
    /// Conflicting mutable field borrows panic. Cyclic named values are not supported.
    pub fn to_key(&self, span: Span) -> Result<MapKey, RunnerError> {
        match self {
            // Canonical numeric key: every non-negative integer maps to `UInt`
            // so the same value finds the same entry regardless of carrier.
            // Negative values keep the signed key; upper-half unsigned
            // magnitudes can never collide with signed keys.
            Value::Int(v) if *v >= 0 => Ok(MapKey::UInt(*v as u64)),
            Value::Int(v) => Ok(MapKey::Int(*v)),
            Value::UInt(v) => Ok(MapKey::UInt(*v)),
            // Canonical `Magnus` is always beyond the 64-bit keys above.
            Value::BigInt(v) => Ok(MapKey::BigInt((**v).clone())),
            Value::Rational(v) => Ok(MapKey::Rational((**v).clone())),
            Value::Bool(v) => Ok(MapKey::Bool(*v)),
            Value::Str(v) => Ok(MapKey::Str(v.to_string())),
            Value::Instant(value) => Ok(MapKey::Instant(value.nanos(), value.praecisio())),
            Value::Ascii(b) => Ok(MapKey::Str(char::from(*b).to_string())),
            Value::Char(ch) => Ok(MapKey::Str(ch.to_string())),
            Value::Nil | Value::Unit => Ok(MapKey::Unit),
            Value::Tuple(items) => items
                .iter()
                .map(|item| item.to_key(span))
                .collect::<Result<Vec<_>, _>>()
                .map(MapKey::Tuple),
            Value::Struct(def, fields) => {
                let mut parts: Vec<(Symbol, MapKey)> = fields
                    .borrow()
                    .iter()
                    .map(|(name, value)| Ok((*name, value.to_key(span)?)))
                    .collect::<Result<Vec<_>, RunnerError>>()?;
                parts.sort_by_key(|(name, _)| name.0);
                Ok(MapKey::Struct(*def, parts))
            }
            Value::EnumVariant(def, fields) => {
                let mut parts: Vec<(Symbol, MapKey)> = fields
                    .borrow()
                    .iter()
                    .map(|(name, value)| Ok((*name, value.to_key(span)?)))
                    .collect::<Result<Vec<_>, _>>()?;
                parts.sort_by_key(|(name, _)| name.0);
                Ok(MapKey::Enum(*def, parts))
            }
            _ => Err(RunnerError::internal(
                span,
                "value is not a valid map/set key",
            )),
        }
    }

    /// Test emptiness of lists, tensors, maps, ledgers, sets, text, and bytes only.
    /// Other carriers, including tuples and register vectors/matrices, return `false`.
    /// Invalid tensor counts follow [`TensorValue::is_empty`] and count as empty.
    ///
    /// # Panics
    ///
    /// Panics if a queried aggregate cell is already mutably borrowed.
    #[must_use]
    pub fn is_empty_collection(&self) -> bool {
        match self {
            Value::Array(cell) => cell.borrow().is_empty(),
            Value::ComplexList(cell) => cell.borrow().is_empty(),
            Value::Tensor(cell) => cell.borrow().is_empty(),
            Value::Map(cell) => cell.borrow().is_empty(),
            Value::Ledger(cell) => cell.borrow().is_empty(),
            Value::Set(cell) => cell.borrow().is_empty(),
            Value::Str(value) => value.is_empty(),
            Value::Ascii(_) => false,
            Value::Bytes(bytes) => bytes.is_empty(),
            _ => false,
        }
    }
}

// Composite display

/// Render an interval carrier as its construction literal: `[start, end,
/// Bool(inclusive)]` prints `2‥9` (exclusive) or `2…9` (inclusive), and a
/// trailing step adds ` per 2`. Parts use bare value display, without inherited numeric
/// widths or composite text quoting. The declared interval type supplies the hint; a
/// carrier with another part count or a non-boolean third part returns `Ok(None)` so the
/// caller can try tuple/debug display. Bound and step types are not validated here;
/// errors from displaying a selected part propagate instead of triggering that fallback.
fn display_interval(
    items: &[Value],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<Option<String>, RunnerError> {
    let (start, end, inclusive, step) = match items {
        [start, end, Value::Bool(inclusive)] => (start, end, *inclusive, None),
        [start, end, Value::Bool(inclusive), step] => (start, end, *inclusive, Some(step)),
        _ => return Ok(None),
    };
    let glyph = if inclusive { '…' } else { '‥' };
    let order = order.with_interval(false);
    let start = start.display_typed(interner, order, span, None)?;
    let end = end.display_typed(interner, order, span, None)?;
    let mut text = format!("{start}{glyph}{end}");
    if let Some(step) = step {
        let step = step.display_typed(interner, order, span, None)?;
        text.push_str(" per ");
        text.push_str(&step);
    }
    Ok(Some(text))
}

/// Render a tuple using the printing function's tuple token and ordered element metadata.
/// Missing metadata uses carrier defaults; extra metadata is ignored rather than indexed.
fn display_tuple<'a>(
    items: &[Value],
    parts: &'a TupleParts,
    interner: &Interner,
    order: FieldOrder<'a>,
    span: Span,
) -> Result<String, RunnerError> {
    let rendered = items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let part = parts.0.get(index);
            display_element(
                item,
                interner,
                order
                    .with_tuple(part.and_then(|part| part.tuple.as_ref()))
                    .with_bits(part.and_then(|part| part.bits)),
                span,
                part.and_then(|part| part.width),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("{} [{}]", order.tokens.tuple, rendered.join(", ")))
}

/// Render elements in supplied order, using composite quoting rather than bare scalar text.
/// The numeric/type hints describe the element type and deliberately flow through wrappers.
fn display_list(
    items: &[Value],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    let parts = items
        .iter()
        .map(|item| display_element(item, interner, order, span, float_width))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("[{}]", parts.join(", ")))
}

/// Render a register matrix as nested rows `[[...],[...]]`, matching the
/// row-major layout (flat cells split on the column count). A missing full row slice
/// renders as an empty row; this display helper does not validate matrix storage.
fn display_matrix(
    matrix: &MatrixValue,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    let rows = usize::from(matrix.rows);
    let columns = usize::from(matrix.columns);
    let row_parts = (0..rows)
        .map(|row| {
            let start = row * columns;
            let end = start + columns;
            display_list(
                matrix.data.get(start..end).unwrap_or(&[]),
                interner,
                order,
                span,
                float_width,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("[{}]", row_parts.join(", ")))
}

fn display_byte_buffer(
    bytes: &[u8],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    match order.bits {
        Some(_) => display_list(
            &bytes
                .iter()
                .map(|byte| Value::UInt(u64::from(*byte)))
                .collect::<Vec<_>>(),
            interner,
            order,
            span,
            float_width,
        ),
        None => Ok(String::from_utf8_lossy(bytes).into_owned()),
    }
}

fn display_record(
    fields: &RefCell<FxHashMap<Symbol, Value>>,
    written: &[Symbol],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<String, RunnerError> {
    if order.dynamic {
        display_json_object(&fields.borrow(), written, None, interner, order, span)
    } else {
        display_anonymous_construction(&fields.borrow(), written, interner, order, span)
    }
}

fn display_enum_variant(
    def: DefId,
    fields: &RefCell<FxHashMap<Symbol, Value>>,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<String, RunnerError> {
    let declared = order.variants.get(&def).map_or(&[][..], Vec::as_slice);
    // Without a registered name, retain the JSON fallback instead of inventing a spelling.
    if order.dynamic || !order.names.contains_key(&def) {
        display_json_object(&fields.borrow(), declared, None, interner, order, span)
    } else {
        display_construction(
            def,
            &fields.borrow(),
            declared,
            Some((def, None)),
            true,
            interner,
            order,
            span,
        )
    }
}

fn display_tuple_value(
    items: &[Value],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    value: &Value,
) -> Result<String, RunnerError> {
    if order.interval
        && let Some(rendered) = display_interval(items, interner, order, span)?
    {
        Ok(rendered)
    } else if let Some(parts) = order.tuple {
        display_tuple(items, parts, interner, order, span)
    } else {
        // Without shape metadata, do not guess whether this tuple represents an interval.
        Ok(format!("{value:?}"))
    }
}

/// A printed set is list-shaped (`[3, 7]`, `["x"]`): every element is rendered
/// exactly as a list element is, so the display tokens of the printing
/// function apply the same way. A set has no defined order, so no sorting applies.
/// Shuffling uses the configured process seed (random by default, zero disables it);
/// test overrides can pin a seed without changing the process-wide configuration.
fn display_set(
    items: &FxHashSet<MapKey>,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    let mut keys: Vec<&MapKey> = items.iter().collect();
    crate::shuffle::shuffle_unordered(&mut keys);
    display_set_keys(&keys, interner, order, span, float_width)
}

/// Render the set elements `keys` in the given order, list-shaped.
pub fn display_set_keys(
    keys: &[&MapKey],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    let values: Vec<Value> = keys.iter().map(|key| key.to_value()).collect();
    display_list(&values, interner, order, span, float_width)
}

/// A composite key shown in a printed map: its parts comma-separated, a bool
/// part through the printing function's tokens (not the document spelling).
fn display_tuple_key(parts: &[MapKey], tokens: &DisplayTokens) -> String {
    parts
        .iter()
        .map(|part| match part {
            MapKey::Bool(v) => display_bivalens(*v, tokens).to_owned(),
            MapKey::Tuple(inner) => display_tuple_key(inner, tokens),
            other => other.document_key(),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Render map rows under the selected ordering policy: dynamic keys sort by document
/// spelling, while ordinary maps use the unordered-display shuffle seam.
fn display_tabula_map(
    entries: &FxHashMap<MapKey, Value>,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    // Unspecified map order must not become a de facto contract through deterministic hashing.
    // Perturb only the display snapshot; the map itself and lookup behavior stay unchanged.
    let mut rows: Vec<(&MapKey, &Value)> = entries.iter().collect();
    if order.dynamic {
        // A `valor`/`json` object has a fixed display order: string keys sort
        // by their own bytes, other keys by their document form. No shuffle
        // applies.
        rows.sort_by_key(|row| row.0.document_key());
    } else {
        crate::shuffle::shuffle_unordered(&mut rows);
    }
    render_map_rows(&rows, interner, order, span, float_width)
}

/// A ledger (`tabulae<K, V>`) renders in slot (insertion) order: order is
/// part of its value, so no sort or shuffle applies.
fn display_ledger(
    entries: &LedgerValue,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    let rows: Vec<(&MapKey, &Value)> = entries.iter().collect();
    render_map_rows(&rows, interner, order, span, float_width)
}

/// Render the rows of a map-shaped value in the order given: each row as
/// `key: value`, the whole as `{row, row}`. Text keys are enclosed in double quotes without
/// escaping, and values render as list elements do (`display_element`): typed text is quoted,
/// while a `valor`/`json` value keeps the bare JSON-like shape. This is deliberately a display
/// spelling, not a document encoder.
fn render_map_rows(
    rows: &[(&MapKey, &Value)],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    let mut parts = Vec::new();
    for (key, value) in rows {
        let key_str = match key {
            MapKey::Str(s) => format!("\"{s}\""),
            MapKey::Int(v) => v.to_string(),
            MapKey::UInt(v) => v.to_string(),
            MapKey::BigInt(v) => v.to_string(),
            MapKey::Rational(v) => format!("{}/{}", v.numerator(), v.denominator()),
            MapKey::Bool(v) => display_bivalens(*v, order.tokens).to_owned(),
            MapKey::Unit => order.tokens.none.clone(),
            MapKey::Tuple(parts) => display_tuple_key(parts, order.tokens),
            MapKey::Struct(..) | MapKey::Enum(..) | MapKey::Instant(..) => key.document_key(),
        };
        let val_str = display_element(value, interner, order, span, float_width)?;
        parts.push(format!("{key_str}: {val_str}"));
    }
    Ok(format!("{{{}}}", parts.join(", ")))
}

/// Choose dynamic object display or named construction display for a struct instance.
/// Declaration order and per-field widths come from the same definition's side tables.
fn display_tabula_struct(
    def: DefId,
    fields: &RefCell<FxHashMap<Symbol, Value>>,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    let declared = order.structs.get(&def).map_or(&[][..], Vec::as_slice);
    if order.dynamic {
        return display_json_object(
            &fields.borrow(),
            declared,
            Some((def, float_width)),
            interner,
            order,
            span,
        );
    }
    display_construction(
        def,
        &fields.borrow(),
        declared,
        Some((def, float_width)),
        false,
        interner,
        order,
        span,
    )
}

/// Named fields in `declared` order, skipping absent fields; unlisted fields follow by
/// resolved name. This stabilizes incomplete metadata without treating it as a type error.
/// The producer must avoid duplicate order hints if each field should appear only once.
fn ordered_field_rows<'a>(
    fields: &'a FxHashMap<Symbol, Value>,
    declared: &[Symbol],
    interner: &Interner,
) -> Vec<(&'a Symbol, &'a Value)> {
    let mut rows: Vec<(&Symbol, &Value)> = declared
        .iter()
        .filter_map(|symbol| fields.get_key_value(symbol))
        .collect();
    let declared_set: FxHashSet<Symbol> = declared.iter().copied().collect();
    let mut rest: Vec<(&Symbol, &Value)> = fields
        .iter()
        .filter(|(symbol, _)| !declared_set.contains(symbol))
        .collect();
    rest.sort_by(|a, b| interner.resolve(*a.0).cmp(interner.resolve(*b.0)));
    rows.extend(rest);
    rows
}

/// Render named fields as `{"name": value, ...}` in `declared` order: an
/// anonymous record (which has no construction-literal name) or any value
/// shown through a dynamic `valor`/`json` carrier. `owner` is the struct whose
/// per-field declared float width applies.
fn display_json_object(
    fields: &FxHashMap<Symbol, Value>,
    declared: &[Symbol],
    owner: Option<(DefId, Option<NumericWidth>)>,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<String, RunnerError> {
    let mut parts = Vec::new();
    for (symbol, value) in ordered_field_rows(fields, declared, interner) {
        let name = interner.resolve(*symbol);
        let width = owner.and_then(|(def, inherited)| {
            order
                .float_widths
                .get(&(def, *symbol))
                .copied()
                .or(inherited)
        });
        let val_str = value.display_typed(interner, order, span, width)?;
        parts.push(format!("\"{name}\": {val_str}"));
    }
    Ok(format!("{{{}}}", parts.join(", ")))
}

/// Render a `genus` value or `discretio` variant as `Name { field = value, ... }` in
/// declaration order, quoting text and characters. With no fields a struct prints `Name {}`
/// and a variant prints its bare qualified name. `owner` selects per-field numeric widths
/// and an optional inherited width; `None` disables that width lookup. Character, tuple,
/// and raw-bits hints are reset independently from the field's declared metadata so hints
/// on the enclosing aggregate cannot accidentally describe one of its fields.
#[expect(clippy::too_many_arguments)]
fn display_construction(
    def: DefId,
    fields: &FxHashMap<Symbol, Value>,
    declared: &[Symbol],
    owner: Option<(DefId, Option<NumericWidth>)>,
    variant: bool,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<String, RunnerError> {
    let name = order
        .names
        .get(&def)
        .cloned()
        .unwrap_or_else(|| format!("def{}", def.0));
    let mut parts = Vec::new();
    for (symbol, value) in ordered_field_rows(fields, declared, interner) {
        let field = interner.resolve(*symbol);
        let width = owner.and_then(|(def, inherited)| {
            order
                .float_widths
                .get(&(def, *symbol))
                .copied()
                .or(inherited)
        });
        // The field's declared type decides char vs text quoting; nothing is
        // inherited from the enclosing value.
        let field_order = order
            .with_char_text(order.char_fields.contains(&(def, *symbol)))
            .with_tuple(order.tuple_fields.get(&(def, *symbol)))
            .with_bits(order.bits_fields.get(&(def, *symbol)).copied());
        let val_str = display_element(value, interner, field_order, span, width)?;
        parts.push(format!("{field} = {val_str}"));
    }
    if parts.is_empty() {
        return Ok(if variant {
            name
        } else {
            format!("{name} {{}}")
        });
    }
    Ok(format!("{name} {{ {} }}", parts.join(", ")))
}

/// Render a `record` value as an anonymous construction literal: `{ field =
/// value, ... }` in written order, each field through `display_element` (the
/// value's default numeric width, since a record has no declared field metadata). A
/// record with no fields prints `{}`. A value shown through a `valor`/`json`
/// carrier keeps the JSON-shaped display (see `display_json_object`).
fn display_anonymous_construction(
    fields: &FxHashMap<Symbol, Value>,
    written: &[Symbol],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<String, RunnerError> {
    let mut parts = Vec::new();
    for (symbol, value) in ordered_field_rows(fields, written, interner) {
        let field = interner.resolve(*symbol);
        let val_str = display_element(value, interner, order, span, None)?;
        parts.push(format!("{field} = {val_str}"));
    }
    if parts.is_empty() {
        return Ok("{}".to_owned());
    }
    Ok(format!("{{ {} }}", parts.join(", ")))
}

/// A value inside a composite (list element or construction-literal field):
/// text and every `ascii` print double-quoted and a `littera` single-quoted,
/// as in source (the static type decides, see [`FieldCharSet`]); everything
/// else renders as it does at the top level. A value shown through a dynamic
/// `valor`/`json` carrier keeps the unquoted JSON-shaped form.
fn display_element(
    value: &Value,
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
    float_width: Option<NumericWidth>,
) -> Result<String, RunnerError> {
    if order.dynamic {
        return value.display_typed(interner, order, span, float_width);
    }
    match value {
        Value::Str(text) => Ok(format!("{text:?}")),
        // An ascii-carried value is a `littera` only when its static type says
        // so (a `'q'` literal reaches the runner as `Ascii` whichever slot it
        // fills); otherwise it is text, however short.
        Value::Ascii(byte) if order.char_text => Ok(format!("{:?}", char::from(*byte))),
        Value::Ascii(byte) => Ok(format!("{:?}", char::from(*byte).to_string())),
        Value::Char(ch) => Ok(format!("{ch:?}")),
        Value::SharedCell(cell) => {
            display_element(&cell.borrow(), interner, order, span, float_width)
        }
        other => other.display_typed(interner, order, span, float_width),
    }
}

/// One Unicode scalar as its text payload (the top-level char display).
fn display_char(ch: char) -> String {
    let mut buf = [0u8; 4];
    display_text_payload(ch.encode_utf8(&mut buf)).to_owned()
}

/// Render an integer carrier at its declared width: a `d64` carrier prints as
/// its shortest decimal (`4.2`, `12`, never the raw `420000000`);
/// every other integer prints as itself. `None` supplies no decimal scale. This formats
/// the supplied carrier without checking whether it fits a declared destination width.
pub fn display_int_at_width(value: i64, width: Option<NumericWidth>) -> String {
    if width.is_some_and(NumericWidth::is_decimal) {
        // `Value::Int` in a decimal slot/intermediate is always a scale-8 carrier;
        // non-`d64` stored decimals live in `Value::Dec(carrier, scale)`.
        crate::decimal::format(i128::from(value), crate::decimal::STORED_SCALE)
    } else {
        value.to_string()
    }
}

/// Render a float at its declared width: non-f64 floats use the shortest
/// binary32 round-trip spelling (`66.666664`), keeping the float `N.0`
/// integral shape. This path also spells f16/bf16 through f32; it does not itself round to
/// those slot formats. f64, `None`, and non-float widths use standard float display.
#[must_use]
pub fn display_float_at_width(value: f64, width: Option<NumericWidth>) -> String {
    match width {
        Some(width) if width.is_float() && width != NumericWidth::F64 => {
            #[expect(clippy::cast_possible_truncation)]
            let narrowed = format!("{}", value as f32);
            let integral = narrowed
                .chars()
                .all(|c| c.is_ascii_digit() || c == '-' || c == '+');
            if integral {
                format!("{narrowed}.0")
            } else {
                narrowed
            }
        }
        _ => display_fractus(value),
    }
}

// Integer and raw-bits operations

/// Exact `& | ^ ⇐ ⇒` on integer carriers: infinite two's-complement bit
/// operations and unmasked shifts. Bounded results are checked against
/// `[i64::MIN, u64::MAX]`, not just the signed carrier range; `inf` uses the unbounded
/// carrier. The store applies the slot's policy. Callers provide an integer width and
/// bitwise/shift operator; this wrapper delegates to the exact-integer implementation
/// without restricting the operator family itself. Its narrow width does not range-check
/// the result against a destination slot.
///
/// # Errors
///
/// Returns errors for non-integer operands, invalid operators, negative shift counts,
/// bounded exact overflow, or unbounded-integer resource exhaustion, at `span`.
pub fn int_bitwise_binop(
    left: Value,
    right: Value,
    op: MirBinOp,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    if let Some(result) = small_unsigned_u32_bitwise(&left, &right, op) {
        return Ok(result);
    }
    match crate::exact_int::exact_int_binop(&left, &right, op, width, span) {
        Some(result) => result,
        None => Err(RunnerError::internal(
            span,
            "bitwise operand requires numerus",
        )),
    }
}

/// Evaluate the common nonnegative-u32 bitwise case without widening through the exact-integer
/// dispatcher. This preserves its infinite two's-complement result: every accepted operation
/// below has a result representable in `u32` (or, for left shift, in `i64`). Other carriers,
/// signed inputs, and wider shifts retain the general exact path.
fn small_unsigned_u32_bitwise(left: &Value, right: &Value, op: MirBinOp) -> Option<Value> {
    let (left, right) = (unsigned_u32(left)?, unsigned_u32(right)?);
    let result = match op {
        MirBinOp::BitAnd => return Some(Value::Int(i64::from(left & right))),
        MirBinOp::BitOr => return Some(Value::Int(i64::from(left | right))),
        MirBinOp::BitXor => return Some(Value::Int(i64::from(left ^ right))),
        MirBinOp::Shr => {
            if right >= u32::BITS {
                0
            } else {
                left >> right
            }
        }
        MirBinOp::Shl if right < u32::BITS => {
            let shifted = u64::from(left) << right;
            // A u32 shifted by at most 31 always fits the signed i64 carrier.
            return Some(Value::Int(i64::try_from(shifted).ok()?));
        }
        MirBinOp::Shl => return None,
        _ => return None,
    };
    Some(Value::Int(i64::from(result)))
}

/// Read a nonnegative integer carrier that fits in an unsigned 32-bit word.
fn unsigned_u32(value: &Value) -> Option<u32> {
    match value {
        Value::Int(value) => u32::try_from(*value).ok(),
        Value::UInt(value) => u32::try_from(*value).ok(),
        _ => None,
    }
}

/// Shared diagnostic detail for a rejected raw-bits shift count.
const NEGATIVE_BITS_SHIFT: &str = trap_text::NEGATIVE_SHIFT_COUNT;

/// The stored pattern of a raw-bits value. A `bN` cell always holds its
/// pattern zero-extended inside N bits; a value outside that
/// range is a representation defect, never silently masked.
fn bits_pattern(
    value: &Value,
    width: radix_types::BitsWidth,
    span: Span,
) -> Result<u64, RunnerError> {
    let pattern = match value {
        Value::UInt(pattern) => *pattern,
        Value::Int(pattern) => u64::try_from(*pattern)
            .map_err(|_| RunnerError::internal(span, "bits operand is not zero-extended"))?,
        _ => return Err(RunnerError::internal(span, "bits operand requires bN")),
    };
    if width.bits() < 64 && pattern >> width.bits() != 0 {
        return Err(RunnerError::internal(
            span,
            "bits operand exceeds its width",
        ));
    }
    Ok(pattern)
}

/// Mask of the low N bits of a `bN`.
fn bits_mask(width: radix_types::BitsWidth) -> u64 {
    if width.bits() == 64 {
        u64::MAX
    } else {
        (1u64 << width.bits()) - 1
    }
}

/// Decode a raw-bits value of width `W > 64` into fixed-length `ceil(W / 64)` limbs.
fn wide_bits_limbs(
    value: &Value,
    width: radix_types::BitsWidth,
    span: Span,
) -> Result<Box<[u64]>, RunnerError> {
    let bits = width.bits_u16();
    let magnus = match value {
        Value::UInt(v) => Magnus::from_u64(*v),
        Value::Int(v) if *v >= 0 => Magnus::from_u64(v.cast_unsigned()),
        Value::BigInt(m) if !m.is_negative() => (**m).clone(),
        Value::Int(_) | Value::BigInt(_) => {
            return Err(RunnerError::internal(
                span,
                "bits operand is not zero-extended",
            ));
        }
        _ => return Err(RunnerError::internal(span, "bits operand requires bN")),
    };
    if !handroll::wide_limbs::magnus_fits_unsigned(&magnus, bits) {
        return Err(RunnerError::internal(
            span,
            "bits operand exceeds its width",
        ));
    }
    Ok(handroll::wide_limbs::limbs_from_magnus_wrapping(
        &magnus, bits,
    ))
}

/// Re-encode fixed-width masked limbs into a runner value (`UInt` when fitting `u64`, else `Magnus`).
fn value_from_wide_bits_limbs(limbs: &[u64], bits: u16) -> Value {
    if limbs.iter().skip(1).all(|&w| w == 0) {
        Value::UInt(limbs.first().copied().unwrap_or(0))
    } else {
        Value::BigInt(Rc::new(handroll::wide_limbs::limbs_to_magnus_unsigned(
            limbs, bits,
        )))
    }
}

/// `∼x` on a `bits[W]`: flips exactly `W` bits.
pub fn bits_not(
    value: &Value,
    width: radix_types::BitsWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    if width.is_wide() {
        let bits = width.bits_u16();
        let limbs = wide_bits_limbs(value, width, span)?;
        let out = handroll::wide_limbs::bits_not(&limbs, bits);
        return Ok(value_from_wide_bits_limbs(&out, bits));
    }
    let pattern = bits_pattern(value, width, span)?;
    Ok(Value::UInt(!pattern & bits_mask(width)))
}

/// `∧ ∨ ⊻ ⇐ ⇒` on a `bits[W]`: every result stays inside `W` bits. A shift count of
/// `W` or more gives all zeros (the count is not wrapped); a negative count is
/// a run-time error; a right shift fills with zeros. Pattern operands must already
/// fit the width; malformed carriers and unsupported operators return errors at `span`.
pub fn bits_binop(
    left: &Value,
    right: &Value,
    op: MirBinOp,
    width: radix_types::BitsWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    if width.is_wide() {
        let bits = width.bits_u16();
        let left = wide_bits_limbs(left, width, span)?;
        let out = match op {
            MirBinOp::BitAnd | MirBinOp::BitOr | MirBinOp::BitXor => {
                let right = wide_bits_limbs(right, width, span)?;
                match op {
                    MirBinOp::BitAnd => handroll::wide_limbs::bits_and(&left, &right, bits),
                    MirBinOp::BitOr => handroll::wide_limbs::bits_or(&left, &right, bits),
                    _ => handroll::wide_limbs::bits_xor(&left, &right, bits),
                }
            }
            MirBinOp::Shl | MirBinOp::Shr => {
                let count: u64 = match right {
                    Value::Int(c) if *c < 0 => {
                        return Err(RunnerError::internal(span, NEGATIVE_BITS_SHIFT));
                    }
                    Value::Int(c) => c.cast_unsigned(),
                    Value::UInt(c) => *c,
                    Value::BigInt(m) if m.is_negative() => {
                        return Err(RunnerError::internal(span, NEGATIVE_BITS_SHIFT));
                    }
                    Value::BigInt(_) => u64::MAX,
                    _ => return Err(RunnerError::internal(span, "shift count requires numerus")),
                };
                if op == MirBinOp::Shl {
                    handroll::wide_limbs::bits_shl(&left, count, bits)
                } else {
                    handroll::wide_limbs::bits_shr(&left, count, bits)
                }
            }
            _ => return Err(RunnerError::internal(span, "invalid bits bitwise operator")),
        };
        return Ok(value_from_wide_bits_limbs(&out, bits));
    }
    let left = bits_pattern(left, width, span)?;
    let pattern = match op {
        MirBinOp::BitAnd | MirBinOp::BitOr | MirBinOp::BitXor => {
            let right = bits_pattern(right, width, span)?;
            match op {
                MirBinOp::BitAnd => left & right,
                MirBinOp::BitOr => left | right,
                _ => left ^ right,
            }
        }
        MirBinOp::Shl | MirBinOp::Shr => {
            let count = match right {
                Value::Int(count) => i128::from(*count),
                Value::UInt(count) => i128::from(*count),
                Value::BigInt(m) if m.is_negative() => {
                    return Err(RunnerError::internal(span, NEGATIVE_BITS_SHIFT));
                }
                Value::BigInt(_) => i128::MAX,
                _ => return Err(RunnerError::internal(span, "shift count requires numerus")),
            };
            if count < 0 {
                return Err(RunnerError::internal(span, NEGATIVE_BITS_SHIFT));
            }
            match u32::try_from(count) {
                Ok(count) if count < width.bits() => {
                    if op == MirBinOp::Shl {
                        (left << count) & bits_mask(width)
                    } else {
                        left >> count
                    }
                }
                _ => 0,
            }
        }
        _ => {
            return Err(RunnerError::internal(span, "invalid bits bitwise operator"));
        }
    };
    Ok(Value::UInt(pattern))
}

/// Inclusive representative range of a bounded integer word, widened to i128.
/// Unsigned words use `0..=2^W-1`; signed words use `-2^(W-1)..=2^(W-1)-1`.
/// Callers admit the width before reaching here; non-word widths take the u64 fallback
/// rather than returning an error or establishing a valid arithmetic policy.
fn modular_word_range(width: NumericWidth) -> (i128, i128) {
    // Total on admitted widths (words never name `inf`: `wrapping<inf>` is bare
    // `inf`); the fallback keeps the helper panic-free.
    width.integer_range().unwrap_or((0, i128::from(u64::MAX)))
}

/// Bit count of the word.
fn modular_word_bits(width: NumericWidth) -> u32 {
    let (lo, hi) = modular_word_range(width);
    (hi - lo + 1).trailing_zeros()
}

/// Reduce an exact integer into the representatives of `width`.
/// The caller supplies a bounded integer word width; other widths take the u64 fallback
/// of `modular_word_range`, not an arbitrary-precision or floating reduction.
pub fn modular_word_reduce(value: i128, width: NumericWidth) -> i128 {
    // Fixed-width casts retain precisely the low bits needed for modular reduction and avoid
    // a variable i128 remainder in the interpreter's wrapping<u32> hot path.
    if let Some(reduced) = narrow_modular_carrier(value, width) {
        return reduced;
    }
    let (lo, hi) = modular_word_range(width);
    let modulus = hi - lo + 1;
    // Reduce into `0..modulus` first, then shift to the signed window: the
    // representative never needs `value - lo`, which overflows near `i128::MIN`
    // and `i128::MAX` for a signed word.
    let residue = value.rem_euclid(modulus);
    if residue > hi {
        residue - modulus
    } else {
        residue
    }
}

/// Narrow to an integer word using Rust's defined low-bit cast semantics. `None` preserves the
/// existing total fallback for non-integer widths such as decimal and floating carriers.
fn narrow_modular_carrier(value: i128, width: NumericWidth) -> Option<i128> {
    let bytes = value.to_le_bytes();
    Some(match width {
        NumericWidth::I8 => i128::from(i8::from_le_bytes([bytes[0]])),
        NumericWidth::I16 => i128::from(i16::from_le_bytes([bytes[0], bytes[1]])),
        NumericWidth::I32 => {
            i128::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        NumericWidth::I64 => i128::from(i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
        NumericWidth::U8 => i128::from(u8::from_le_bytes([bytes[0]])),
        NumericWidth::U16 => i128::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        NumericWidth::U32 => {
            i128::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        NumericWidth::U64 => i128::from(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
        NumericWidth::UnsignedBits(bits) if (1..=63).contains(&bits) => {
            let mask = (1i128 << bits) - 1;
            value & mask
        }
        NumericWidth::SignedBits(bits) if (2..=63).contains(&bits) => {
            let shift = 128 - u32::from(bits);
            (value << shift) >> shift
        }
        NumericWidth::SignedBits(_)
        | NumericWidth::UnsignedBits(_)
        | NumericWidth::F16
        | NumericWidth::BF16
        | NumericWidth::F32
        | NumericWidth::F64
        | NumericWidth::FloatBits(_)
        | NumericWidth::D64
        | NumericWidth::DecimalBits(_)
        | NumericWidth::Inf => return None,
    })
}

/// Reduce an integer-valued float into the ring of `width` exactly. Every
/// finite input must already be integer-valued; the helper does not check that precondition.
/// `% 2^W` gives the residue without first narrowing the original magnitude through `i128`.
/// Width must be a bounded integer word width; NaN/infinity are not admitted inputs.
pub fn modular_word_float_result(value: f64, width: NumericWidth) -> Value {
    let modulus = 2f64.powi(i32::try_from(modular_word_bits(width)).unwrap_or(64));
    // `|residue| < 2^W <= 2^64`, so the cast is exact.
    modular_word_result((value % modulus) as i128, width)
}

/// Reduce `value` into the ring and surface it in the width's carrier.
pub fn modular_word_result(value: i128, width: NumericWidth) -> Value {
    word_carrier(modular_word_reduce(value, width), width)
}

/// The exact representative a wrapping word carries, widened without loss to `i128`.
/// Only the carrier is checked, not membership in any particular word width; `error` is the
/// caller's diagnostic detail for other carriers, including `Magnus` and decimal intermediates.
pub fn modular_operand(value: Value, span: Span, error: &'static str) -> Result<i128, RunnerError> {
    match value {
        Value::Int(value) => Ok(i128::from(value)),
        Value::UInt(value) => Ok(i128::from(value)),
        _ => Err(RunnerError::internal(span, error)),
    }
}

/// Floor quotient and divisor-signed remainder for at-most-64-bit word representatives.
/// `None` means checked division failed (zero divisor, or `i128::MIN / -1` if misused).
/// The representative bound keeps the intermediate quotient product inside `i128`.
fn floor_div_rem(left: i128, right: i128) -> Option<(i128, i128)> {
    let quotient = left.checked_div(right)?;
    let remainder = left - quotient * right;
    if remainder != 0 && ((remainder < 0) != (right < 0)) {
        Some((quotient - 1, remainder + right))
    } else {
        Some((quotient, remainder))
    }
}

/// The single construction of a `wrapping<W>` division-or-remainder failure:
/// a word division by zero traps as a modular failure, never as the checked
/// `numerus` one.
pub fn modular_division_by_zero(span: Span) -> RunnerError {
    RunnerError::internal_with_issue(
        span,
        radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED,
        "modular_division_by_zero",
    )
}

/// Zero-divisor guard for a modular-origin `/` or `%` whose *result* type is a
/// plain integer. Range-based typing can give arithmetic on `wrapping<W>`
/// operands an exact integer result, so the modular carrier no longer selects
/// [`modular_word_numeric_binop`] and the operation would otherwise reach the
/// checked `numerus` dispatch, reporting `runner_numerus_division_failed`. The
/// divisor's zero is still a modular failure.
///
/// A nonzero divisor returns `None`: the operation stays exact and reduces only
/// at the store boundary, never through per-operation wrapping. Inapplicable operators,
/// non-modular origins, and non-`Int`/`UInt` divisors also return `None`; this is a diagnostic
/// guard, not validation of the divisor's carrier or type.
pub fn modular_zero_divisor(
    op: MirBinOp,
    divisor: &Value,
    modular_origin: bool,
    span: Span,
) -> Option<RunnerError> {
    if !modular_origin || !matches!(op, MirBinOp::Div | MirBinOp::Mod) {
        return None;
    }
    let zero = match divisor {
        Value::Int(value) => *value == 0,
        Value::UInt(value) => *value == 0,
        _ => false,
    };
    if zero {
        Some(modular_division_by_zero(span))
    } else {
        None
    }
}

/// Execute one `wrapping<W>` arithmetic operation. Conversion at this boundary
/// keeps modular wraparound separate from checked `numerus` math. `width` must be a
/// bounded integer word width. Inputs must be `Int`/`UInt` representatives; this boundary
/// reduces the result, not the operands. Division floors and remainder takes the divisor's
/// sign. Results use `UInt` for u64 and `Int` for other admitted widths.
///
/// # Errors
///
/// Non-integer carriers and operators other than add/subtract/multiply/divide/remainder
/// return internal errors at `span`. Zero divisors report `modular_division_by_zero`.
pub fn modular_word_numeric_binop(
    left: Value,
    right: Value,
    op: MirBinOp,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    if width == NumericWidth::U32
        && let (Some(left), Some(right)) = (unsigned_u32(&left), unsigned_u32(&right))
    {
        let result = match op {
            MirBinOp::Add => left.wrapping_add(right),
            MirBinOp::Sub => left.wrapping_sub(right),
            MirBinOp::Mul => left.wrapping_mul(right),
            MirBinOp::Div if right != 0 => left / right,
            MirBinOp::Mod if right != 0 => left % right,
            MirBinOp::Div | MirBinOp::Mod => return Err(modular_division_by_zero(span)),
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "invalid modulus arithmetic operator",
                ));
            }
        };
        return Ok(Value::Int(i64::from(result)));
    }
    let left = modular_operand(left, span, "modulus operand mismatch")?;
    let right = modular_operand(right, span, "modulus operand mismatch")?;
    let by_zero = || modular_division_by_zero(span);
    let value = match op {
        // Representatives fit 64 bits, so sums and differences fit i128 exactly.
        MirBinOp::Add => left + right,
        MirBinOp::Sub => left - right,
        // Wrapping the i128 product preserves the low bits needed by every
        // admitted word width (at most 64 bits).
        MirBinOp::Mul => left.wrapping_mul(right),
        MirBinOp::Div => floor_div_rem(left, right).ok_or_else(by_zero)?.0,
        MirBinOp::Mod => floor_div_rem(left, right).ok_or_else(by_zero)?.1,
        _ => {
            return Err(RunnerError::internal(
                span,
                "invalid modulus arithmetic operator",
            ));
        }
    };
    Ok(modular_word_result(value, width))
}

/// Negate an `Int`/`UInt` representative and reduce into a bounded integer word width.
/// Returns `UInt` for u64 and `Int` otherwise; the signed minimum wraps to itself.
///
/// # Errors
///
/// Returns an internal error at `span` for other carriers. Width validity is a caller duty.
pub fn modular_word_neg(
    value: Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    let value = modular_operand(value, span, "modulus negation operand mismatch")?;
    Ok(modular_word_result(-value, width))
}

/// Complement an integer representative and reduce to the bounded word's bit range.
/// `width` must be a bounded integer width; results use the word's signed/unsigned carrier.
///
/// # Errors
///
/// Returns an internal error at `span` for carriers other than `Int`/`UInt`.
pub fn modular_word_bitnot(
    value: Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    let value = modular_operand(value, span, "modulus bitnot operand mismatch")?;
    Ok(modular_word_result(!value, width))
}

/// Apply and/or/xor or an unmasked shift, then reduce to a bounded integer word width.
/// Inputs are `Int`/`UInt` representatives. Right shifts are arithmetic on the representative;
/// oversized counts give zero on the left and the sign on the right. Currently negative
/// counts take that same oversized-count path instead of returning a shift-count error.
/// `width` must be a bounded integer width; results use `UInt` at u64 and `Int` otherwise.
///
/// # Errors
///
/// Returns internal errors at `span` for other carriers or unsupported operators.
pub fn modular_word_bitwise_binop(
    left: Value,
    right: Value,
    op: MirBinOp,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    if width == NumericWidth::U32
        && let (Some(left), Some(right)) = (unsigned_u32(&left), unsigned_u32(&right))
    {
        let result = match op {
            MirBinOp::BitAnd => left & right,
            MirBinOp::BitOr => left | right,
            MirBinOp::BitXor => left ^ right,
            MirBinOp::Shl if right < u32::BITS => left.wrapping_shl(right),
            MirBinOp::Shl => 0,
            MirBinOp::Shr if right < u32::BITS => left >> right,
            MirBinOp::Shr => 0,
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "invalid modulus bitwise operator",
                ));
            }
        };
        return Ok(Value::Int(i64::from(result)));
    }
    let left = modular_operand(left, span, "modulus bitwise operand mismatch")?;
    let right = modular_operand(right, span, "modulus bitwise operand mismatch")?;
    // Shifts are pure math: the count is not masked. A left shift
    // by the word's width or more shifts every bit out; a right shift is
    // arithmetic on the representative (`⇒` floors), so it saturates at the
    // sign bit.
    let bits = modular_word_bits(width);
    let count = u32::try_from(right).ok();
    let value = match op {
        MirBinOp::BitAnd => left & right,
        MirBinOp::BitOr => left | right,
        MirBinOp::BitXor => left ^ right,
        MirBinOp::Shl => match count {
            Some(count) if count < bits => left << count,
            _ => 0,
        },
        MirBinOp::Shr => left >> count.map_or(bits, |count| count.min(bits)),
        _ => {
            return Err(RunnerError::internal(
                span,
                "invalid modulus bitwise operator",
            ));
        }
    };
    Ok(modular_word_result(value, width))
}

/// Compare two `Int`/`UInt` representatives by mathematical value, returning `Value::Bool`.
/// No width is available here: callers must already choose the intended representatives.
///
/// # Errors
///
/// Returns an internal error at `span` for non-integer carriers or operators other than
/// less-than, greater-than, less-or-equal, and greater-or-equal.
pub fn modular_word_compare_values(
    left: Value,
    right: Value,
    op: MirBinOp,
    span: Span,
) -> Result<Value, RunnerError> {
    let left = modular_operand(left, span, "modulus comparison operand mismatch")?;
    let right = modular_operand(right, span, "modulus comparison operand mismatch")?;
    let ordering = left.cmp(&right);
    let result = match op {
        MirBinOp::Lt => ordering.is_lt(),
        MirBinOp::Gt => ordering.is_gt(),
        MirBinOp::LtEq => ordering.is_le(),
        MirBinOp::GtEq => ordering.is_ge(),
        _ => {
            return Err(RunnerError::internal(
                span,
                "invalid modulus comparison operator",
            ));
        }
    };
    Ok(Value::Bool(result))
}

// Integer store-width checks

// INVARIANT: integer overflow here is decided by the declared width, not by
// host i64 bounds. The signed path computes in i128 but fails closed if the
// result cannot fit its i64 carrier; the unsigned path keeps upper-half u64
// magnitudes exact. The signed/unsigned width-checked paths test results, not input membership
// in the declared width; they do not apply wrapping or saturation. Scalar float rounding and
// arbitrary-precision arithmetic are handled separately.

/// Clamp an exact i128 result into `W`. The carrier follows the width like
/// `modular_word_result`: `UInt` at `u64`, `Int` below it.
pub fn saturating_word_result(value: i128, width: NumericWidth) -> Value {
    let (lo, hi) = int_width_range(width);
    word_carrier(value.clamp(lo, hi), width)
}

/// Surface a representative already inside `width`'s range in the width's
/// carrier: `UInt` at `u64`, `Int` at every other width. The `unwrap_or(0)`
/// keeps the helper total; callers reduce or clamp before calling.
fn word_carrier(value: i128, width: NumericWidth) -> Value {
    if width == NumericWidth::U64 {
        Value::UInt(u64::try_from(value).unwrap_or(0))
    } else {
        Value::Int(i64::try_from(value).unwrap_or(0))
    }
}

/// Signed `[min, max]` of an integer width as i128, so every Faber integer width
/// — including `u64` — range-checks without host overflow.
/// Float widths and d64 return the i64 carrier range, not their mathematical value bounds;
/// `Inf` returns the i128 window only to keep this helper total, not an unbounded limit.
#[must_use]
pub fn int_width_range(width: NumericWidth) -> (i128, i128) {
    if let Some(range) = width.integer_range() {
        return range;
    }
    match width {
        // Float rounding does not use integer range checks.
        NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64 => {
            (i64::MIN as i128, i64::MAX as i128)
        }
        // A d64 scaled-integer carrier fits the i64 domain (i64×10⁻⁸);
        // parameterized decimal[W, S] uses its exact W-bit signed two's-complement carrier range.
        NumericWidth::D64 => (i64::MIN as i128, i64::MAX as i128),
        NumericWidth::DecimalBits(fmt) => fmt.carrier_range(),
        // `inf` has no bound: an `inf` operation never range-checks through
        // this i128 window (it computes on `Magnus`, `crate::inf`); the row
        // only keeps this helper total for a caller that reaches it with an
        // `inf`-typed 64-bit-carrier value.
        NumericWidth::Inf => (i128::MIN, i128::MAX),
        _ => (i64::MIN as i128, i64::MAX as i128),
    }
}

/// True when `value` is finite and its truncation toward zero lies in the
/// integer range of `width` (`↦` float-to-integer is a check).
/// Intended for bounded integer widths; the `Inf` fallback is only an i128 window and
/// cannot establish representability of arbitrary-precision conversions.
#[must_use]
pub fn float_truncation_fits_width(value: f64, width: NumericWidth) -> bool {
    if !value.is_finite() {
        return false;
    }
    if width.is_wide_int() {
        let Ok(exact) = Magnus::from_f64(value) else {
            return false;
        };
        return width.contains_magnus(&exact);
    }
    let (lo, hi) = int_width_range(width);
    // f64 -> i128 `as` is exact for |v| < 2^127 and saturates beyond it, which
    // is far outside every <=64-bit integer width's range.
    let truncated = value.trunc() as i128;
    (lo..=hi).contains(&truncated)
}

/// Truncate a float carrier into the declared `numerus<W>` width, with Rust
/// `as` semantics (clamping). Callers own the range check: `fractus ↦ numerus`
/// only reaches this after [`float_truncation_fits_width`]. Without that precheck, this
/// helper silently clamps infinities/out-of-range values and maps NaN to zero.
/// Bounded unsigned widths return `UInt`, signed widths return `Int`, and wide widths
/// (`> 64` bits) return canonical `Int`/`UInt`/`Magnus`.
#[must_use]
pub fn float_to_numerus_width(value: f64, width: NumericWidth) -> Value {
    if width.is_wide_int() {
        return Magnus::from_f64(value)
            .map(crate::inf::from_magnus)
            .unwrap_or(Value::Int(0));
    }
    match width {
        NumericWidth::I8 => Value::Int(i64::from(value as i8)),
        NumericWidth::I16 => Value::Int(i64::from(value as i16)),
        NumericWidth::I32 => Value::Int(i64::from(value as i32)),
        NumericWidth::I64 | NumericWidth::SignedBits(_) => Value::Int(value as i64),
        NumericWidth::U8 => Value::UInt(u64::from(value as u8)),
        NumericWidth::U16 => Value::UInt(u64::from(value as u16)),
        NumericWidth::U32 => Value::UInt(u64::from(value as u32)),
        NumericWidth::U64 | NumericWidth::UnsignedBits(_) => Value::UInt(value as u64),
        // Float and decimal widths keep the width-agnostic saturating carrier;
        // decimals convert through the decimal carrier path.
        NumericWidth::F16
        | NumericWidth::BF16
        | NumericWidth::F32
        | NumericWidth::F64
        | NumericWidth::FloatBits(_)
        | NumericWidth::D64
        | NumericWidth::DecimalBits(_)
        // `float ↦ inf` never reaches this helper: `convert_to_inf` truncates
        // through `Magnus` (NaN and ±∞ fail). Kept on the width-agnostic carrier.
        | NumericWidth::Inf => Value::Int(value as i64),
    }
}

// Reuse the same decimal primitives as literal folding and emitted runtime code.
/// Decimal power-of-ten helper owned by `radix_codegen_shared::decimal`.
pub use radix_codegen_shared::decimal::decimal_scale_factor;
/// Nearest-even quotient helper owned by `radix_codegen_shared::decimal`.
pub use radix_codegen_shared::decimal::round_half_even_quotient;

/// Delegate exact decimal arithmetic to `crate::decimal::binop`.
/// Stored `Int` operands have scale 8; `Dec` operands carry their own scale. The caller
/// establishes decimal types and normalizes any ordinary integer operands before this call.
/// The supplied width is unused: destination rounding/range policy belongs to the store boundary.
///
/// # Errors
///
/// Returns errors for wrong carriers/operators, zero divisors, or intermediate overflow.
///
/// # Panics
///
/// Inherits the decimal division preconditions in `decimal.rs`: callers must avoid the
/// `i128::MIN / -1` intermediate and overflow in the division's scale-exponent arithmetic.
pub fn decimal_numeric_binop(
    left: Value,
    right: Value,
    op: MirBinOp,
    _width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    crate::decimal::binop(&left, &right, op, span)
}

/// Require both the declared range and the signed output carrier to contain an exact result.
/// All failures reuse the caller's diagnostic detail at `span`; no clamping occurs.
fn check_int_width(
    result: i128,
    width: NumericWidth,
    span: Span,
    error: &'static str,
) -> Result<i64, RunnerError> {
    let (lo, hi) = int_width_range(width);
    if !(lo..=hi).contains(&result) {
        return Err(RunnerError::internal(span, error));
    }
    // The i64 carrier cannot sign-encode `numerus<u64>` magnitudes above
    // i64::MAX — a raw `as i64` cast wraps them negative. Fail closed instead,
    // matching the out-of-range discipline of every other width; genuine u64
    // arithmetic runs through the unsigned carrier path (`check_uint_width`),
    // which keeps upper-half magnitudes exact as `UInt`.
    let Ok(encoded) = i64::try_from(result) else {
        return Err(RunnerError::internal(span, error));
    };
    Ok(encoded)
}

/// Negate a signed carrier through i128, then check the declared width and i64 result.
/// Only the result is range-checked; the input need not already fit `width`.
///
/// # Errors
///
/// Returns a integer-overflow error at `span` if either range is exceeded, including a
/// u64-width result above `i64::MAX`. Use unsigned helpers for upper-half u64 magnitudes.
pub fn width_checked_neg(v: i64, width: NumericWidth, span: Span) -> Result<i64, RunnerError> {
    check_int_width(-(v as i128), width, span, trap_text::NUMERUS_OVERFLOW)
}

/// Add signed carriers exactly in i128, then check the declared width and i64 result.
/// Only the result is range-checked; operands need not already fit `width`.
///
/// # Errors
///
/// Returns a integer-overflow error at `span` if either range is exceeded, including a
/// u64-width result above `i64::MAX`. Use unsigned helpers for upper-half u64 magnitudes.
pub fn width_checked_add(
    a: i64,
    b: i64,
    width: NumericWidth,
    span: Span,
) -> Result<i64, RunnerError> {
    check_int_width(
        a as i128 + b as i128,
        width,
        span,
        trap_text::NUMERUS_OVERFLOW,
    )
}

/// Subtract signed carriers in i128, then check the declared width and i64 result.
/// Only the result is range-checked; operands need not already fit `width`.
///
/// # Errors
///
/// Returns a integer-overflow error at `span` if either range is exceeded, including a
/// u64-width result above `i64::MAX`. Use unsigned helpers for upper-half u64 magnitudes.
pub fn width_checked_sub(
    a: i64,
    b: i64,
    width: NumericWidth,
    span: Span,
) -> Result<i64, RunnerError> {
    check_int_width(
        a as i128 - b as i128,
        width,
        span,
        trap_text::NUMERUS_OVERFLOW,
    )
}

/// Multiply signed carriers in i128, then check the declared width and i64 result.
/// Only the result is range-checked; operands need not already fit `width`.
///
/// # Errors
///
/// Returns a integer-overflow error at `span` if either range is exceeded, including a
/// u64-width result above `i64::MAX`. Use unsigned helpers for upper-half u64 magnitudes.
pub fn width_checked_mul(
    a: i64,
    b: i64,
    width: NumericWidth,
    span: Span,
) -> Result<i64, RunnerError> {
    check_int_width(
        a as i128 * b as i128,
        width,
        span,
        trap_text::NUMERUS_OVERFLOW,
    )
}

/// Floor division of signed carriers, checked against the declared width and i64 carrier.
/// A zero divisor reports `integer division failed`; `MIN / -1` is computed exactly in i128
/// and range-checked like any other quotient. Operand membership in `width` is not checked.
///
/// # Errors
///
/// Returns a integer-division failure at `span` for zero divisors or an out-of-range quotient.
pub fn width_checked_div(
    a: i64,
    b: i64,
    width: NumericWidth,
    span: Span,
) -> Result<i64, RunnerError> {
    if b == 0 {
        return Err(RunnerError::internal(
            span,
            trap_text::NUMERUS_DIVISION_FAILED,
        ));
    }
    check_int_width(
        crate::exact_int::floor_div(a as i128, b as i128),
        width,
        span,
        trap_text::NUMERUS_DIVISION_FAILED,
    )
}

/// Floor remainder with the divisor's sign, checked against the declared width and i64 carrier.
/// An exact multiple returns zero, including `i64::MIN` divided by -1. Operand membership
/// in `width` is not checked, and an out-of-range quotient does not invalidate the remainder.
///
/// # Errors
///
/// Returns a integer-division failure at `span` for zero divisors or an out-of-range remainder.
pub fn width_checked_rem(
    a: i64,
    b: i64,
    width: NumericWidth,
    span: Span,
) -> Result<i64, RunnerError> {
    if b == 0 {
        return Err(RunnerError::internal(
            span,
            trap_text::NUMERUS_DIVISION_FAILED,
        ));
    }
    check_int_width(
        crate::exact_int::floor_rem(a as i128, b as i128),
        width,
        span,
        trap_text::NUMERUS_DIVISION_FAILED,
    )
}

/// Unsigned counterparts of the width-checked ops above. They compute in u128
/// and range-check against the declared width so `numerus<u64>` upper-half
/// magnitudes stay exact, never sign-encoded into i64. Callers must supply a bounded
/// integer width: only the upper limit is checked, and it must fit the returned u64.
/// In particular, `Inf` is not supported here: its i128 sentinel would permit a lossy cast.
fn check_uint_width(
    result: u128,
    width: NumericWidth,
    span: Span,
    error: &'static str,
) -> Result<u64, RunnerError> {
    let (_, hi) = int_width_range(width);
    if result <= hi as u128 {
        Ok(result as u64)
    } else {
        Err(RunnerError::internal(span, error))
    }
}

/// Unsigned negation: only zero is representable; the width argument is unused.
///
/// # Errors
///
/// Every nonzero operand returns a integer-overflow error at `span`.
pub fn uint_width_checked_neg(
    v: u64,
    _width: NumericWidth,
    span: Span,
) -> Result<u64, RunnerError> {
    if v == 0 {
        Ok(0)
    } else {
        Err(RunnerError::internal(span, trap_text::NUMERUS_OVERFLOW))
    }
}

/// Add unsigned carriers in u128 and check the declared bounded integer width.
/// The result stays unsigned; upper-half u64 magnitudes are never sign-encoded.
///
/// # Errors
///
/// Returns a integer-overflow error at `span` when the result exceeds that width.
pub fn uint_width_checked_add(
    a: u64,
    b: u64,
    width: NumericWidth,
    span: Span,
) -> Result<u64, RunnerError> {
    check_uint_width(
        a as u128 + b as u128,
        width,
        span,
        trap_text::NUMERUS_OVERFLOW,
    )
}

/// Subtract unsigned carriers and check the declared bounded integer width.
/// The result stays unsigned; upper-half u64 magnitudes are never sign-encoded.
///
/// # Errors
///
/// Returns a integer-overflow error at `span` when subtraction underflows or the result
/// exceeds that width.
pub fn uint_width_checked_sub(
    a: u64,
    b: u64,
    width: NumericWidth,
    span: Span,
) -> Result<u64, RunnerError> {
    let result = a
        .checked_sub(b)
        .ok_or_else(|| RunnerError::internal(span, trap_text::NUMERUS_OVERFLOW))?;
    check_uint_width(result as u128, width, span, trap_text::NUMERUS_OVERFLOW)
}

/// Multiply unsigned carriers in u128 and check the declared bounded integer width.
/// The result stays unsigned; upper-half u64 magnitudes are never sign-encoded.
///
/// # Errors
///
/// Returns a integer-overflow error at `span` when the result exceeds that width.
pub fn uint_width_checked_mul(
    a: u64,
    b: u64,
    width: NumericWidth,
    span: Span,
) -> Result<u64, RunnerError> {
    check_uint_width(
        a as u128 * b as u128,
        width,
        span,
        trap_text::NUMERUS_OVERFLOW,
    )
}

/// Divide unsigned carriers and check the declared bounded integer width.
/// The result stays unsigned; upper-half u64 magnitudes are never sign-encoded.
///
/// # Errors
///
/// Returns a integer-division failure at `span` when the divisor is zero or the quotient
/// exceeds that width.
pub fn uint_width_checked_div(
    a: u64,
    b: u64,
    width: NumericWidth,
    span: Span,
) -> Result<u64, RunnerError> {
    if b == 0 {
        return Err(RunnerError::internal(
            span,
            trap_text::NUMERUS_DIVISION_FAILED,
        ));
    }
    check_uint_width(
        (a / b) as u128,
        width,
        span,
        trap_text::NUMERUS_DIVISION_FAILED,
    )
}

/// Take unsigned remainder and check the declared bounded integer width.
/// The result stays unsigned; upper-half u64 magnitudes are never sign-encoded.
///
/// # Errors
///
/// Returns a integer-division failure at `span` when the divisor is zero or the remainder
/// exceeds that width.
pub fn uint_width_checked_rem(
    a: u64,
    b: u64,
    width: NumericWidth,
    span: Span,
) -> Result<u64, RunnerError> {
    if b == 0 {
        return Err(RunnerError::internal(
            span,
            trap_text::NUMERUS_DIVISION_FAILED,
        ));
    }
    check_uint_width(
        (a % b) as u128,
        width,
        span,
        trap_text::NUMERUS_DIVISION_FAILED,
    )
}

// Scalar arithmetic and ordering

/// Declared numeric width of `ty`, seeing a policy-float cell as the bare
/// float of its width: the cell adds no behavior of its own to evaluation,
/// display or arithmetic; only a `trapping` store checks it (`store.rs`).
///
/// This wraps [`radix_types::effective_width`] rather than extending it: that
/// function also answers the type checker's widening predicates, where a bare
/// float must not read as widening into a cell. `ty` must belong to `types`; `None`
/// means no effective numeric width, not a pending inference result. Alias chains recurse.
pub fn effective_width(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    match types.get(ty) {
        Type::PolicyFloat(_, width) => Some(*width),
        Type::Alias(_, inner) => effective_width(types, *inner),
        _ => radix_types::effective_width(types, ty),
    }
}

/// The overflow policy and width of a policy-float cell, alias-peeled.
/// `None` means the resolved type is not a policy float. `ty` must belong to `types`,
/// with well-founded alias chains; this helper does not validate arena identities.
pub fn policy_float_cell(types: &TypeTable, ty: TypeId) -> Option<(FloatPolicy, NumericWidth)> {
    match types.get(ty) {
        Type::PolicyFloat(policy, width) => Some((*policy, *width)),
        Type::Alias(_, inner) => policy_float_cell(types, *inner),
        _ => None,
    }
}

/// Whether storing `value` into a `trapping<width>` cell traps. NaN and
/// both infinities trap; for unsigned (`S = 0`) float formats, strictly negative values trap;
/// for exponent-only (`M = 0`) formats, zero and underflow trap; finite magnitudes that
/// round past `max_finite` trap.
#[must_use]
pub fn trapping_float_store_fails(value: f64, width: NumericWidth) -> bool {
    match width.float_format() {
        Some(format) => format.trapping_store_fails(value),
        None => !value.is_finite(),
    }
}

/// Round a scalar float to the runner's declared arithmetic width.
///
/// `Value::Float` has a single f64 carrier. Standard `f64` preserves f64, `f32`/`f16`/`bf16`
/// use the f32 round trip, and parameterized `FloatBits` formats round directly to their
/// own format.
#[inline]
pub fn round_float(value: f64, width: NumericWidth) -> f64 {
    match width {
        NumericWidth::F64 => value,
        NumericWidth::FloatBits(format) => format.round_f64(value),
        _ => {
            #[expect(clippy::cast_possible_truncation)]
            {
                value as f32 as f64
            }
        }
    }
}

/// Round a float at a store/conversion slot of `width`: every binary float format
/// (`f16`, `bf16`, `f32`, `f64`, and parameterized `float[S, E, M]`) rounds directly
/// once to its own format, nearest-even; non-float widths pass through unchanged.
#[must_use]
pub fn round_float_at_slot(value: f64, width: NumericWidth) -> f64 {
    match width.float_format() {
        Some(format) => format.round_f64(value),
        None => value,
    }
}

/// Round a float for an unranged `saturating<width>` cell.
#[must_use]
pub fn saturating_float_at_slot(value: f64, width: NumericWidth) -> f64 {
    match width.float_format() {
        Some(format) => format.finite_saturating_round_f64(value),
        None => value,
    }
}

/// Round both operands before invoking the supplied host operation, then round its result.
/// Rounding only the result would incorrectly retain precision from widened carriers.
fn float_binop(
    left: f64,
    right: f64,
    width: NumericWidth,
    float_op: impl FnOnce(f64, f64) -> f64,
) -> f64 {
    let left = round_float(left, width);
    let right = round_float(right, width);
    round_float(float_op(left, right), width)
}

/// Numeric binary dispatch. Bounded integer operands compute exactly within
/// `[i64::MIN, u64::MAX]`; `inf` uses the unbounded carrier. The store into a
/// slot applies the slot's policy. Scalar float operands and results are
/// rounded using `round_float` before and after the operation: f64 stays f64, while every
/// other width uses an f32 round trip, including f16/bf16. Narrow slot rounding is separate.
/// `op` selects integer behavior; `float_op` selects floating behavior and must implement
/// the same operation. The float path does not check `op`. Integer/float mixtures convert
/// bounded integers to f64 first, which can lose low bits; arbitrary-precision integer/float
/// mixtures are not handled here. Decimal callers use the separate decimal dispatch.
/// A floating result may be NaN or infinite without error.
///
/// # Errors
///
/// Returns errors at `span` for unsupported carriers/operators, exact integer overflow,
/// integer division by zero, negative integer shifts, or unbounded-integer resource limits.
///
/// # Panics
///
/// Panics from the caller-supplied floating operation are not intercepted. The callback is
/// invoked only on the floating path, once, after operand rounding; integer dispatch ignores it.
pub fn numeric_binop(
    left: Value,
    right: Value,
    op: MirBinOp,
    float_op: impl FnOnce(f64, f64) -> f64,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    if let Some(result) = crate::exact_int::exact_int_binop(&left, &right, op, width, span) {
        return result;
    }
    match (left, right) {
        (Value::Float(a), Value::Float(b)) => Ok(Value::Float(float_binop(a, b, width, float_op))),
        (Value::Int(a), Value::Float(b)) => {
            Ok(Value::Float(float_binop(a as f64, b, width, float_op)))
        }
        (Value::UInt(a), Value::Float(b)) => {
            Ok(Value::Float(float_binop(a as f64, b, width, float_op)))
        }
        (Value::Float(a), Value::Int(b)) => {
            Ok(Value::Float(float_binop(a, b as f64, width, float_op)))
        }
        (Value::Float(a), Value::UInt(b)) => {
            Ok(Value::Float(float_binop(a, b as f64, width, float_op)))
        }
        _ => Err(RunnerError::internal(span, "numeric operand mismatch")),
    }
}

/// Concatenate two full text carriers, or add numbers without coercing other text forms.
/// Text concatenation creates fresh immutable storage with combined cached metadata; see
/// [`Text::concat`]. Decimal widths dispatch before text/numeric matching; other widths
/// use [`numeric_binop`] for every pair other than two `Str` operands.
///
/// # Errors
///
/// Propagates numeric/decimal overflow, resource-limit, or carrier-mismatch errors at `span`.
/// ASCII and character carriers do not participate in string concatenation here.
///
/// # Panics
///
/// Text concatenation inherits the capacity limit of [`Text::concat`].
pub fn add_values(
    left: Value,
    right: Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    if width.is_decimal() {
        return decimal_numeric_binop(left, right, MirBinOp::Add, width, span);
    }
    match (left, right) {
        (Value::Str(left), Value::Str(right)) => Ok(Value::Str(left.concat(&right))),
        (left, right) => numeric_binop(left, right, MirBinOp::Add, |a, b| a + b, width, span),
    }
}

/// Comparator for list sorting: all integer carrier combinations compare exactly, float
/// pairs use IEEE 754 totalOrder, strings compare lexically, and booleans order false before true.
/// Equal-length tuples compare their components recursively in lexicographic order.
/// Unsupported pairs, including integer/float mixtures and characters, compare lexicographic
/// debug spellings instead. Callers must not treat that fallback as a heterogeneous ordering
/// contract; it is not the ordered-predicate semantics of [`compare_values`]. Aggregate debug
/// formatting can borrow shared cells or recurse, so the fallback is not a validation boundary.
pub fn compare_sort_values(left: &Value, right: &Value) -> std::cmp::Ordering {
    match (left, right) {
        // `inf` has exact order against any integer carrier.
        (Value::BigInt(_), Value::Int(_) | Value::UInt(_) | Value::BigInt(_))
        | (Value::Int(_) | Value::UInt(_), Value::BigInt(_)) => {
            crate::exact_int::cmp_numeric(left, right).unwrap_or(std::cmp::Ordering::Equal)
        }
        (Value::Int(a), Value::Int(b)) => a.cmp(b),
        (Value::UInt(a), Value::UInt(b)) => a.cmp(b),
        // Mixed carriers order by numeric value: a negative signed value
        // sorts below every unsigned value, a non-negative signed value
        // compares by magnitude (same rule as `compare_values`).
        (Value::Int(a), Value::UInt(b)) => {
            if *a < 0 {
                std::cmp::Ordering::Less
            } else {
                (*a as u64).cmp(b)
            }
        }
        (Value::UInt(a), Value::Int(b)) => {
            if *b < 0 {
                std::cmp::Ordering::Greater
            } else {
                a.cmp(&(*b as u64))
            }
        }
        // IEEE 754 totalOrder: -NaN < -∞ < … <
        // -0.0 < +0.0 < … < +∞ < +NaN, so NaN never scrambles a float sort.
        (Value::Float(a), Value::Float(b)) => a.total_cmp(b),
        (Value::Str(a), Value::Str(b)) => a.cmp(b),
        (Value::Bool(a), Value::Bool(b)) => a.cmp(b),
        (Value::Tuple(a), Value::Tuple(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .map(|(x, y)| compare_sort_values(x, y))
            .find(|order| order.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal),
        _ => format!("{left:?}").cmp(&format!("{right:?}")),
    }
}

/// Three-way compare for the built-in collection ordering intrinsic in `runtime.rs`.
///
/// Integer carriers compare by value, float pairs by IEEE 754 totalOrder, strings by Unicode
/// scalar order, and instants at coarser precision. Equal-length tuples recurse lexicographically,
/// stopping at the first non-equal part; later unsupported parts are then not visited. `None`
/// means an unsupported pair, an unsupported visited tuple part, unequal tuple lengths, or a
/// failed instant comparison. There is no debug-spelling fallback for unsupported pairs here.
pub fn contract_compare_values(left: &Value, right: &Value) -> Option<std::cmp::Ordering> {
    match (left, right) {
        (
            Value::Int(_) | Value::UInt(_) | Value::BigInt(_),
            Value::Int(_) | Value::UInt(_) | Value::BigInt(_),
        )
        | (Value::Float(_), Value::Float(_))
        | (Value::Str(_), Value::Str(_)) => Some(compare_sort_values(left, right)),
        (Value::Instant(a), Value::Instant(b)) => a.partial_cmp_at_coarser(*b),
        (Value::Tuple(a), Value::Tuple(b)) if a.len() == b.len() => {
            for (x, y) in a.iter().zip(b) {
                let ordering = contract_compare_values(x, y)?;
                if ordering.is_ne() {
                    return Some(ordering);
                }
            }
            Some(std::cmp::Ordering::Equal)
        }
        _ => None,
    }
}

/// IEEE 754-2019 `minimum`: NaN in either
/// operand propagates, and -0.0 orders below +0.0.
#[allow(clippy::float_cmp)] // IEEE ordering needs exact equality for the signed-zero tie
pub fn ieee_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        a + b
    } else if a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

/// IEEE 754-2019 `maximum`: NaN in either
/// operand propagates, and +0.0 orders above -0.0.
#[allow(clippy::float_cmp)] // IEEE ordering needs exact equality for the signed-zero tie
pub fn ieee_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        a + b
    } else if a > b || (a == b && a.is_sign_positive()) {
        a
    } else {
        b
    }
}

/// Evaluate an ordered scalar predicate and return `Value::Bool`.
/// Numeric mixtures compare exact mathematical values without rounding integers to floats.
/// NaN makes all four ordered predicates false. Text uses lexical Unicode order; ASCII
/// and character carriers interoperate by scalar value, booleans order false before true,
/// and instants compare at coarser precision. Full text does not join character/ASCII
/// carriers for ordering, unlike equality. Tuples and decimal intermediates are not accepted;
/// scale-aware decimal comparison is dispatched in `lib.rs` before reaching this helper.
///
/// # Errors
///
/// Returns an internal error at `span` for unsupported carrier pairs, failed instant
/// comparison, or operators other than less/greater and their inclusive forms.
pub fn compare_values(
    left: Value,
    right: Value,
    op: MirBinOp,
    span: Span,
) -> Result<Value, RunnerError> {
    // IEEE 754: float pairs yield `None` when
    // either side is NaN, and every ordered predicate is then false — NaN
    // flows through comparisons, it never traps.
    let ordering = match (&left, &right) {
        // Integer and float operands compare their exact mathematical values:
        // an integer above 2^53 is never rounded to a float.
        (
            Value::Int(_) | Value::UInt(_) | Value::BigInt(_) | Value::Float(_),
            Value::Int(_) | Value::UInt(_) | Value::BigInt(_) | Value::Float(_),
        ) => crate::exact_int::cmp_numeric(&left, &right),
        (Value::Str(a), Value::Str(b)) => Some(a.cmp(b)),
        (Value::Ascii(a), Value::Ascii(b)) => Some(a.cmp(b)),
        (Value::Char(a), Value::Char(b)) => Some(a.cmp(b)),
        (Value::Char(a), Value::Ascii(b)) => Some(a.cmp(&char::from(*b))),
        (Value::Ascii(a), Value::Char(b)) => Some(char::from(*a).cmp(b)),
        (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
        (Value::Instant(a), Value::Instant(b)) => Some(
            a.partial_cmp_at_coarser(*b)
                .ok_or_else(|| RunnerError::internal(span, "instans compare"))?,
        ),
        _ => return Err(RunnerError::internal(span, "comparison type mismatch")),
    };
    let result = match op {
        MirBinOp::Lt => ordering.is_some_and(std::cmp::Ordering::is_lt),
        MirBinOp::Gt => ordering.is_some_and(std::cmp::Ordering::is_gt),
        MirBinOp::LtEq => ordering.is_some_and(std::cmp::Ordering::is_le),
        MirBinOp::GtEq => ordering.is_some_and(std::cmp::Ordering::is_ge),
        _ => return Err(RunnerError::internal(span, "invalid comparison operator")),
    };
    Ok(Value::Bool(result))
}

/// Test runner equality, including exact mixed integer/float and one-scalar text carriers.
/// Scalar NaN compares unequal; signed float zeros compare equal. Instants use coarser precision.
/// Arrays, vectors, and tuples recursively use this helper; ledgers use order-sensitive
/// derived entry equality, with a same-cell identity shortcut even if entries contain NaN.
/// Other carriers use derived `PartialEq`, so cross-carrier normalization is not applied
/// recursively to every aggregate. Scale-aware decimal comparison is dispatched in `lib.rs`;
/// this helper cannot infer decimal scale from an `Int` alone.
/// This is exact equality, not the approximate-collection operation.
///
/// # Panics
///
/// Conflicting mutable aggregate borrows panic; recursive equality has no cycle detector.
#[must_use]
pub fn values_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Complex(ar, ai), Value::Complex(br, bi)) => *ar == *br && *ai == *bi,
        (Value::Instant(a), Value::Instant(b)) => a
            .partial_cmp_at_coarser(*b)
            .is_some_and(|ord| ord == std::cmp::Ordering::Equal),
        // Mixed carriers compare by numeric value: a non-negative `Int` and a
        // `UInt` with the same magnitude are the same Faber integer.
        // Integer and float operands compare their exact values;
        // NaN equals nothing. Fuzzy `≈` is a collection Approximate call and
        // does not use this exact-value helper.
        (
            Value::Int(_) | Value::UInt(_) | Value::BigInt(_),
            Value::Int(_) | Value::UInt(_) | Value::BigInt(_) | Value::Float(_),
        )
        | (Value::Float(_), Value::Int(_) | Value::UInt(_) | Value::BigInt(_)) => {
            crate::exact_int::cmp_numeric(left, right).is_some_and(std::cmp::Ordering::is_eq)
        }
        // Scalar `s[i]`/`accipe` yields the one-byte `ascii<1>` carrier while
        // literals arrive as heap text; the declared intrinsic return is
        // text, so equality joins the carriers by character value (a single
        // ASCII byte). Multi-byte text never equals an `ascii<1>`.
        (Value::Ascii(a), Value::Str(b)) => b.as_bytes() == [*a],
        (Value::Str(a), Value::Ascii(b)) => a.as_bytes() == [*b],
        // `littera` joins the ascii scalar and a one-letter text by value.
        (Value::Char(a), Value::Ascii(b)) | (Value::Ascii(b), Value::Char(a)) => {
            *a == char::from(*b)
        }
        (Value::Char(a), Value::Str(b)) | (Value::Str(b), Value::Char(a)) => {
            let mut chars = b.chars();
            chars.next() == Some(*a) && chars.next().is_none()
        }
        // A ledger's insertion order is part of its value: entries
        // compare slot-by-slot through `LedgerValue::eq`. `Rc::ptr_eq`
        // short-circuits the same cell before either side is borrowed, so a
        // shared ledger is never borrowed twice here.
        (Value::Ledger(a), Value::Ledger(b)) => Rc::ptr_eq(a, b) || *a.borrow() == *b.borrow(),
        // Collections compare elementwise through this same canonical helper:
        // a converted bits list holds `UInt` cells while an equal-valued
        // literal holds `Int` cells, so derived `PartialEq` would split them.
        (Value::Array(a), Value::Array(b)) | (Value::Vector(a), Value::Vector(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| values_equal(x, y))
        }
        (Value::ComplexList(a), Value::ComplexList(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            a.len() == b.len()
                && (0..a.len()).all(|i| match (a.get(i), b.get(i)) {
                    (Some(x), Some(y)) => values_equal(&x, &y),
                    _ => false,
                })
        }
        (Value::ComplexList(a), Value::Array(b)) | (Value::Array(b), Value::ComplexList(a)) => {
            let a = a.borrow();
            let b = b.borrow();
            a.len() == b.len()
                && b.iter()
                    .enumerate()
                    .all(|(i, y)| a.get(i).is_some_and(|x| values_equal(&x, y)))
        }
        (Value::Tuple(a), Value::Tuple(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| values_equal(x, y))
        }
        // A record's written order is display metadata, not part of its value:
        // two records of one type compare by field name and value.
        (Value::Record(a, _), Value::Record(b, _)) => {
            if Rc::ptr_eq(a, b) {
                return true;
            }
            let a = a.borrow();
            let b = b.borrow();
            a.len() == b.len()
                && a.iter().all(|(name, value)| {
                    b.get(name).is_some_and(|other| values_equal(value, other))
                })
        }
        _ => left == right,
    }
}

// Text, interpolation, and interval indices

/// Construct a compact one-byte ASCII carrier from a Unicode scalar.
///
/// # Errors
///
/// Non-ASCII scalars fail with a text-index trap at `span`; no truncation is performed.
pub fn ascii1_from_scalar(ch: char, span: Span) -> Result<Value, RunnerError> {
    if u32::from(ch) > 0x7f {
        return Err(RunnerError::internal(span, "text index trap"));
    }
    Ok(Value::Ascii(ch as u8))
}

/// Scalar `[i]` on a text/ascii payload: the i-th Unicode scalar (`char` / `littera`).
/// Counts Unicode scalars, not UTF-8 bytes or grapheme clusters; reaching index `i`
/// scans the preceding scalars rather than using a byte offset.
///
/// # Errors
///
/// Returns the text-index-out-of-bounds trap at `span` when no scalar exists at `index`:
/// the declared payload-free `IndexFault.TextIndexOutOfBounds` identity
/// ([`Trap::fault_identity`]), with the same sentence as before.
pub fn scalar_text_index(text: &str, index: usize, span: Span) -> Result<Value, RunnerError> {
    let ch = text
        .chars()
        .nth(index)
        .ok_or_else(|| RunnerError::trap(span, &Trap::TextIndexOutOfBounds))?;
    Ok(Value::Char(ch))
}

/// The position a proven index names. The checker showed `0 <= index`, so the
/// sign is not tested for `Int`, which casts directly. `UInt` still must fit `usize`.
/// `None` means a non-integer or unrepresentable unsigned position, keeping the checked
/// read. Callers must supply the non-negative, machine-representable signed-index proof.
#[must_use]
pub fn proven_position(index: &Value) -> Option<usize> {
    match index {
        Value::Int(value) => Some(*value as usize),
        Value::UInt(value) => usize::try_from(*value).ok(),
        _ => None,
    }
}

/// Text of a value a `textus` consumer accepts. A scalar bracket projection
/// (`s[i]`) carries compact `Value::Ascii`; consumers get a shared immutable text value
/// without copying an existing `Str`. An ASCII carrier allocates one scalar's text. `None`
/// means another carrier, including `Char`, not empty text or failed Unicode conversion.
#[must_use]
pub fn as_text_str(value: Value) -> Option<Text> {
    match value {
        Value::Str(text) => Some(text),
        Value::Ascii(byte) => Some(char::from(byte).to_string().into()),
        _ => None,
    }
}

/// Interpolate `§` placeholders using argument-indexed width and character hints.
/// Bare `§` consumes the next implicit argument; `§N` names zero-based argument N without
/// advancing the implicit counter. Missing arguments remain verbatim, including indices
/// too large for `usize`. There is no escape syntax for the placeholder marker here.
/// Missing metadata entries mean no width/character hint, not an argument error.
/// This wrapper supplies no tuple, raw-bits, or interval hints; use
/// [`format_template_shaped`] when those declared distinctions matter.
///
/// # Errors
///
/// Propagates argument display failures with the contracts of [`Value::display_typed`].
///
/// # Panics
///
/// Selected arguments inherit the borrow and recursion preconditions of [`Value::display_typed`].
pub fn format_template(
    template: &str,
    args: &[Value],
    widths: &[Option<NumericWidth>],
    char_text: &[bool],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<String, RunnerError> {
    format_template_shaped(
        template,
        args,
        widths,
        char_text,
        &[],
        &[],
        &[],
        &[],
        interner,
        order,
        span,
    )
}

/// Interpolate with per-argument tuple, raw-bits, interval and dynamic hints as well as numeric
/// width. A dynamic hint shows that argument in the `valor`/`json` display, as `print` does.
/// Placeholder selection follows [`format_template`]. All metadata slices index `args`,
/// not placeholder occurrences; shorter slices default to absent hints, and excess entries
/// are ignored. Per-argument hints replace the incoming value hints, while shared field
/// tables, tokens, and dynamic mode remain in effect. Unused arguments are not displayed.
///
/// # Errors
///
/// Propagates display errors only from arguments actually selected by a placeholder,
/// including tensor residency/layout errors. Unknown argument indices are retained as text.
/// Repeated references render again rather than caching text, and may repeat read effects.
///
/// # Panics
///
/// Selected arguments inherit the borrow and recursion preconditions of [`Value::display_typed`].
#[expect(clippy::too_many_arguments)]
pub fn format_template_shaped(
    template: &str,
    args: &[Value],
    widths: &[Option<NumericWidth>],
    char_text: &[bool],
    tuples: &[Option<TupleParts>],
    bits: &[Option<radix_types::BitsWidth>],
    intervals: &[bool],
    dynamic: &[bool],
    interner: &Interner,
    order: FieldOrder<'_>,
    span: Span,
) -> Result<String, RunnerError> {
    let mut out = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    let mut next_arg = 0usize;
    while let Some(ch) = chars.next() {
        if ch != '§' {
            out.push(ch);
            continue;
        }
        let mut index = String::new();
        while chars.peek().is_some_and(char::is_ascii_digit) {
            let Some(digit) = chars.next() else {
                break;
            };
            index.push(digit);
        }
        // Explicit references must not consume implicit positions: a later bare marker
        // still names the next implicit argument, even after an indexed substitution.
        let arg_index = if index.is_empty() {
            let current = next_arg;
            next_arg += 1;
            current
        } else {
            index.parse::<usize>().unwrap_or(usize::MAX)
        };
        let rendered = args
            .get(arg_index)
            .map(|arg| {
                let width = widths.get(arg_index).copied().flatten();
                let chars = char_text.get(arg_index).copied().unwrap_or(false);
                let tuple = tuples.get(arg_index).and_then(Option::as_ref);
                let order = order
                    .with_char_text(chars)
                    .with_tuple(tuple)
                    .with_bits(bits.get(arg_index).copied().flatten())
                    .with_interval(intervals.get(arg_index).copied().unwrap_or(false));
                let order = order.with_dynamic(
                    order.dynamic || dynamic.get(arg_index).copied().unwrap_or(false),
                );
                arg.display_typed(interner, order, span, width)
            })
            .transpose()?
            .unwrap_or_else(|| format!("§{index}"));
        out.push_str(&rendered);
    }
    Ok(out)
}

/// Contiguous row window of a packed view, in whole words and in its shared
/// backing elements. Built by `TensorValue::packed_export_window`.
struct PackedExportWindow {
    /// First word of the window in the backing word buffer.
    word_start: usize,
    /// Whole words the view's rows occupy.
    word_count: usize,
    /// First physical element (backing index) the window covers.
    element_start: usize,
    /// Elements the window covers.
    element_count: usize,
}

/// Packed-tensor construction and codec surface (prior work Phase 2 wave 1).
///
/// A packed `tensor<uK|iK>` owns [`DenseStorage::PackedWords`]: LSB-first
/// 32-bit words, each inner row (the last axis) padded to whole words. The
/// word count always equals `radix_types::packed_tensor_word_count(dims, K)`,
/// so `list<b32>`/`list<b8>` (`le|be`) round-trips are exact-length by
/// construction. Views over packed storage are zero-copy exactly while the
/// inner row width is unchanged (see the view methods' contracts).
impl TensorValue {
    /// Row window of this packed view that can be exported as one contiguous
    /// word image, plus the element range it covers in the shared backing.
    /// `None` for a non-packed backing, a layout that does not keep whole
    /// inner rows at unit stride on a row boundary, or a window outside the
    /// backing (including stepped outer slices), or with edge history.
    fn packed_export_window(&self) -> Option<PackedExportWindow> {
        if self.edge_base.is_some() || !self.edge_ops.is_empty() {
            return None;
        }
        let facts = self.data.packed_facts()?;
        let inner = usize::try_from(facts.inner_cols).ok()?;
        let row_words = usize::try_from(facts.row_words()?).ok()?;
        if inner == 0 {
            // A zero-width inner row holds no words and no elements; its only
            // aligned window is the empty one at the origin.
            if self.shape.last().copied() == Some(0)
                && self.strides.last().copied() == Some(1)
                && self.offset == 0
            {
                return Some(PackedExportWindow {
                    word_start: 0,
                    word_count: 0,
                    element_start: 0,
                    element_count: 0,
                });
            }
            return None;
        }
        if row_words == 0 {
            return None;
        }
        if self.shape.last().copied() != Some(i64::try_from(inner).ok()?)
            || self.strides.last().copied() != Some(1)
            || !self.is_contiguous()
        {
            return None;
        }
        let element_start = usize::try_from(self.offset).ok()?;
        if element_start % inner != 0 {
            return None;
        }
        let rows = self.shape[..self.shape.len().checked_sub(1)?]
            .iter()
            .try_fold(1_usize, |rows, extent| {
                rows.checked_mul(usize::try_from(*extent).ok()?)
            })?;
        let element_count = rows.checked_mul(inner)?;
        let word_start = (element_start / inner).checked_mul(row_words)?;
        let word_count = rows.checked_mul(row_words)?;
        let backing_words = self.data.len().checked_div(inner)?.checked_mul(row_words)?;
        if word_start.checked_add(word_count)? > backing_words {
            return None;
        }
        Some(PackedExportWindow {
            word_start,
            word_count,
            element_start,
            element_count,
        })
    }

    /// Make the view's packed element window host-current, then run `f` over
    /// its contiguous word window. `None` when the view is not a packed
    /// contiguous window or synchronization failed.
    fn with_packed_export_words<R>(&self, f: impl FnOnce(&[u32]) -> R) -> Option<R> {
        let window = self.packed_export_window()?;
        if window.element_count > 0
            && !self
                .residency
                .ensure_host(window.element_start..window.element_start + window.element_count)
        {
            return None;
        }
        self.data
            .with_words_b32(|words| {
                words
                    .get(window.word_start..window.word_start + window.word_count)
                    .map(f)
            })
            .flatten()
    }

    /// Zero-initialized packed tensor of `dims` (rank >= 1, last axis inner);
    /// `None` for a shape no packed buffer can represent.
    #[must_use]
    pub fn packed_zeros(bits: u8, signed: bool, dims: &[u64]) -> Option<Self> {
        Self::try_contiguous_typed(
            DenseStorage::packed_zeros(bits, signed, dims)?,
            dims_shape(dims)?,
        )
    }

    /// Packed tensor from a whole word buffer (`words.len() ==
    /// packed_tensor_word_count(dims, bits)`); the `list<b32>` direction of
    /// the word codec. Row padding normalizes to zero.
    #[must_use]
    pub fn packed_from_words_b32(
        bits: u8,
        signed: bool,
        dims: &[u64],
        words: Vec<u32>,
    ) -> Option<Self> {
        Self::try_contiguous_typed(
            DenseStorage::packed_from_words(bits, signed, dims, words)?,
            dims_shape(dims)?,
        )
    }

    /// Packed tensor from a byte image (`bytes.len() == 4 *
    /// packed_tensor_word_count(dims, bits)`, one 32-bit word per four-byte
    /// group, `le|be` per `big_endian`); the `list<b8>` direction of the word
    /// codec.
    #[must_use]
    pub fn packed_from_bytes(
        bits: u8,
        signed: bool,
        dims: &[u64],
        bytes: &[u8],
        big_endian: bool,
    ) -> Option<Self> {
        Self::try_contiguous_typed(
            DenseStorage::packed_from_bytes(bits, signed, dims, bytes, big_endian)?,
            dims_shape(dims)?,
        )
    }

    /// Packed tensor from element values in row-major order, every value
    /// range-checked as the store is (`[0, 2^K - 1]` /
    /// `[-2^(K-1), 2^(K-1) - 1]`); the element-list direction of the codec.
    #[must_use]
    pub fn packed_from_values(
        bits: u8,
        signed: bool,
        dims: &[u64],
        values: Vec<Value>,
    ) -> Option<Self> {
        Self::try_contiguous_typed(
            DenseStorage::packed_from_values(bits, signed, dims, values)?,
            dims_shape(dims)?,
        )
    }

    /// Packed tensor from `list<b32>` word values (`Value::UInt`/`Int` in
    /// `0..=u32::MAX`, one per 32-bit word); `None` for a wrong element count
    /// or carrier.
    #[must_use]
    pub fn packed_from_word_values(
        bits: u8,
        signed: bool,
        dims: &[u64],
        words: &[Value],
    ) -> Option<Self> {
        let count = radix_types::packed_tensor_word_count(dims, bits)?;
        if words.len() != usize::try_from(count).ok()? {
            return None;
        }
        let words = words
            .iter()
            .map(|value| match value {
                Value::Int(word) if *word >= 0 => u32::try_from(*word).ok(),
                Value::UInt(word) => u32::try_from(*word).ok(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Self::packed_from_words_b32(bits, signed, dims, words)
    }

    /// The view's word window as `list<b32>` values (zero-extended `b32`
    /// patterns); `None` for any non-packed backing or a stepped/non-contiguous
    /// view that is not one contiguous row window.
    #[must_use]
    pub fn packed_to_word_values(&self) -> Option<Vec<Value>> {
        self.with_packed_export_words(|words| {
            words
                .iter()
                .map(|word| Value::UInt(u64::from(*word)))
                .collect()
        })
    }

    /// Packed tensor from `list<b8>` byte values (`0..=255`, four per word,
    /// `le|be` per `big_endian`); `None` for a wrong count or carrier.
    #[must_use]
    pub fn packed_from_byte_values(
        bits: u8,
        signed: bool,
        dims: &[u64],
        bytes: &[Value],
        big_endian: bool,
    ) -> Option<Self> {
        let count = radix_types::packed_tensor_word_count(dims, bits)?;
        if bytes.len() != usize::try_from(count).ok()?.checked_mul(4)? {
            return None;
        }
        let bytes = bytes
            .iter()
            .map(|value| match value {
                Value::Int(byte) if *byte >= 0 => u8::try_from(*byte).ok(),
                Value::UInt(byte) => u8::try_from(*byte).ok(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Self::packed_from_bytes(bits, signed, dims, &bytes, big_endian)
    }

    /// The word buffer as `list<b8>` byte values (`le|be` per `big_endian`);
    /// `None` for any non-packed backing.
    #[must_use]
    pub fn packed_to_byte_values(&self, big_endian: bool) -> Option<Vec<Value>> {
        Some(
            self.to_bytes_le_be(big_endian)?
                .into_iter()
                .map(|byte| Value::UInt(u64::from(byte)))
                .collect(),
        )
    }

    /// Borrow the view's word window through `f` (zero-copy, row padding
    /// zero); `None` for any non-packed backing or a stepped/non-contiguous
    /// view.
    #[must_use]
    pub fn with_words_b32<R>(&self, f: impl FnOnce(&[u32]) -> R) -> Option<R> {
        self.with_packed_export_words(f)
    }

    /// The view's word window as bytes (`le|be` per 32-bit word per
    /// `big_endian`); `None` for any non-packed backing or a
    /// stepped/non-contiguous view.
    #[must_use]
    pub fn to_bytes_le_be(&self, big_endian: bool) -> Option<Vec<u8>> {
        self.with_packed_export_words(|words| {
            let mut out = Vec::with_capacity(words.len() * 4);
            for word in words {
                out.extend_from_slice(&if big_endian {
                    word.to_be_bytes()
                } else {
                    word.to_le_bytes()
                });
            }
            out
        })
    }

    /// Every packed element of the view's row window in row-major order,
    /// sign-extended for `iK`; `None` for any non-packed backing or a
    /// stepped/non-contiguous view.
    #[must_use]
    pub fn to_packed_values(&self) -> Option<Vec<Value>> {
        let window = self.packed_export_window()?;
        if window.element_count > 0
            && !self
                .residency
                .ensure_host(window.element_start..window.element_start + window.element_count)
        {
            return None;
        }
        (0..window.element_count)
            .map(|index| self.data.get(window.element_start + index))
            .collect()
    }
}

/// Row-major `Vec<i64>` shape from `u64` extents; `None` on any overflow.
fn dims_shape(dims: &[u64]) -> Option<Vec<i64>> {
    dims.iter().map(|dim| i64::try_from(*dim).ok()).collect()
}

#[cfg(test)]
#[path = "bytes_value_test.rs"]
mod bytes_value_test;
#[cfg(test)]
#[path = "packed_view_test.rs"]
mod packed_view_test;
#[cfg(test)]
#[path = "sort_values_test.rs"]
mod sort_values_test;
#[cfg(test)]
#[path = "tensor_permute_view_test.rs"]
mod tensor_permute_view_test;
#[cfg(test)]
#[path = "value_index_fault_test.rs"]
mod value_index_fault_test;

#[cfg(test)]
#[path = "f16_bf16_slot_round_test.rs"]
mod f16_bf16_slot_round_test;

/// The `(start, end, inclusive)` window of an interval index, or `None` for a
/// plain element index. Tests the carrier shape directly: the fallible
/// `interval_parts` builds (and the caller then drops) a `RunnerError` for
/// every non-interval value, which is every ordinary `xs[i]`.
fn window_interval(value: &Value) -> Option<(Value, Value, bool)> {
    let Value::Tuple(parts) = value else {
        return None;
    };
    // A stepped window carries its step as a fourth part (`window_step`).
    let ([start, end, Value::Bool(inclusive)] | [start, end, Value::Bool(inclusive), _]) =
        parts.as_slice()
    else {
        return None;
    };
    Some((start.clone(), end.clone(), *inclusive))
}

/// The half-open bounds of a range index (an inclusive end advanced by one),
/// `None` when the index is not a range. A negative bound is the negative
/// index failure, as for a scalar index. Non-integer bounds use that same error.
/// Does not check bound ordering, collection length, or a fourth step component; callers
/// apply those independently. i128 bounds retain every u64 endpoint plus the inclusive bump.
///
/// # Errors
///
/// Returns the negative-index trap at `span` for a recognized interval with a negative or
/// non-`Int`/`UInt` endpoint: the exact payload-free `IndexFault.NegativeIndex` identity
/// ([`Trap::fault_identity`]), sentence unchanged. `Ok(None)` only means no interval carrier
/// shape was recognized;
/// it is not a failed bounds check.
pub fn window_bounds(index: &Value, span: Span) -> Result<Option<(i128, i128)>, RunnerError> {
    let Some((start, end, inclusive)) = window_interval(index) else {
        return Ok(None);
    };
    let signed = |bound: &Value| match bound {
        Value::Int(value) if *value >= 0 => Ok(i128::from(*value)),
        Value::UInt(value) => Ok(i128::from(*value)),
        _ => Err(RunnerError::trap(span, &Trap::NegativeIndex)),
    };
    let start = signed(&start)?;
    let end = signed(&end)? + i128::from(inclusive);
    Ok(Some((start, end)))
}

#[cfg(any(test, feature = "test-support"))]
impl TensorValue {
    /// Test constructor: fixture shapes always have representable strides.
    pub fn contiguous(data: Vec<Value>, shape: Vec<i64>) -> Self {
        Self::try_contiguous(data, shape)
            .expect("fixture tensor shape must have representable strides")
    }
}

#[cfg(test)]
#[path = "ordered_field_rows_test.rs"]
mod ordered_field_rows_test;
#[cfg(test)]
#[path = "tensor_display_test.rs"]
mod tensor_display_test;
