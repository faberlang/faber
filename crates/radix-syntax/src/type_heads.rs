//! Pure-English syntax identities for compiler-owned built-in type heads.
//!
//! `radix-parser` classifies recognized built-in type heads once at the parser
//! wall and stores the resulting [`SyntaxBuiltinTypeHead`] on [`crate::TypeExpr`]
//! alongside the authored identifier (which remains available for lexical
//! shadowing, user-defined types, spans, and diagnostics). Downstream semantic
//! phases map this enum directly into `radix_types::BuiltinTypeHead` without
//! re-matching canonical Latin strings.

/// Compiler-owned built-in type-head identity carried across the parser/AST wall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SyntaxBuiltinTypeHead {
    /// Exact rational scalar.
    Rational,
    // Primitives
    /// `ascii` — ASCII-only machine text.
    Ascii,
    /// `textus` — Unicode text.
    Text,
    /// `numerus` — machine-width integer.
    Integer,
    /// `fractus` — floating-point number.
    Float,
    /// `bivalens` — boolean.
    Boolean,
    /// `nihil` — null type.
    Null,
    /// `vacuum` — void effect result.
    Void,
    /// `numquam` — never-returning type.
    Never,
    /// `ignotum` / `objectum` / `quidlibet` — unknown escape type.
    Unknown,
    /// Internal raw byte buffer (`lista<b8>`).
    Bytes,
    /// `regex` — compiled regular expression.
    Regex,
    /// Internal regex match result.
    RegexMatch,
    /// `json` — object-rooted JSON document.
    Json,
    /// `valor` — dynamic data value.
    DynamicValue,
    /// `instans` — absolute point in time.
    Instant,
    /// `littera` — Unicode scalar value.
    Char,

    // Collections
    /// `lista` — growable list.
    List,
    /// `tabula` — hash map.
    Map,
    /// `tabulae` — insertion-ordered map (ledger).
    Ledger,
    /// `copia` — set.
    Set,
    /// `promissum` — async promise handle.
    Promise,
    /// `cursor` — synchronous element stream.
    Stream,
    /// `queue` — FIFO queue.
    Queue,
    /// `stack` — LIFO stack.
    Stack,
    /// `heap` — priority queue with optional capacity and direction.
    Heap,

    // Tensor / shaped families
    /// `tensor` — dense shaped container.
    Tensor,
    /// `vector` — register-class lane vector.
    Vector,
    /// `matrix` — register-class 2D matrix.
    Matrix,
    /// `sparsa` — sparse shaped container.
    Sparse,
    /// `atomic` — storage-sensitive atomic cell.
    Atomic,
    /// `intervallum` — stepped numeric interval.
    Interval,

    // Integer overflow policies
    /// `exactus` — trapping ranged-integer policy.
    Trapping,
    /// `modulus` — wrapping ranged-integer policy.
    Wrapping,
    /// `saturatus` — saturating ranged-integer policy.
    Saturating,

    // Other compiler-owned heads
    /// `verba` — storage-word array.
    Words,
    /// `paginae` — storage-page array.
    Pages,
    /// `complexus` — binary complex scalar.
    Complex,
    /// `iuncta` — monomorphic tuple.
    Tuple,
    /// `ratio` — labeled structural record.
    Record,
    /// `series` — dynamic SQL row carrier.
    Series,
    /// `erratum` — built-in error type.
    Error,
    /// `trapped` — trapped fault carrier.
    Trapped,
    /// `forma` — string-template carrier.
    Template,
    /// `signatus` — parameterized signed integer head.
    Signed,
    /// `insignatus` — parameterized unsigned integer head.
    Unsigned,
    /// `bits` — parameterized raw-bits head (`bits[W]`).
    Bits,
    /// `decimalis` — parameterized fixed-point decimal head.
    Decimal,
    /// `scrinium` — frame envelope carrier.
    Frame,
    /// `status` — frame lifecycle enum.
    Status,
    /// `sermo` — frame conversation channel.
    Channel,
    /// `meus` — outbound directional half-stream view.
    SendView,
    /// `tuus` — inbound directional half-stream view.
    ReceiveView,
}
