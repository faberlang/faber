//! Owned values at the native-effect dispatch boundary.
//!
//! Host adapters turn runtime opener values into positional `Arg` values; leaf handlers validate
//! their route-specific shapes and return `Reply` or `LeafError`. These carriers contain no HIR,
//! MIR, type-arena identities, or resource ownership: an integer handle is meaningful only to the
//! leaf that issued it. Dispatch and error classification live in `lib.rs` and `error.rs`.
//!
//! Construction performs no validation or I/O. Vector order is retained, including map entry order
//! and duplicate keys; adapters may normalize maps when converting back to runtime values. Empty
//! data, explicit null, and successful completion without a value are deliberately distinct.

/// One owned positional argument after host-specific opener conversion.
///
/// A top-level opener list may become several arguments; a nested list can remain one `List`,
/// `Strs`, or `Bytes` argument. The adapter chooses the representation, so a handler must not infer
/// the original source type from the variant alone. Route-specific validation belongs to the
/// handler, not this enum; cloning copies payloads rather than acquiring another native resource.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    /// Explicit null, for example a SQL NULL binding; not a missing positional argument.
    Nil,
    /// UTF-8 text; the empty string is data unless the route refuses it.
    Str(String),
    /// Signed scalar, also used for leaf-local handles; units and ranges belong to the route.
    Int(i64),
    /// Floating-point scalar; this carrier itself permits NaN and infinities.
    Float(f64),
    /// Boolean scalar; any integer-to-boolean coercion is a handler decision.
    Bool(bool),
    /// Binary data with no text encoding; an empty vector is a supplied empty payload.
    Bytes(Vec<u8>),
    /// Ordered text elements supplied as one argument, such as a child command's argv.
    Strs(Vec<String>),
    /// Text-keyed, text-valued entries, such as one HTTP header row; no uniqueness check is made.
    Map(Vec<(String, String)>),
    /// Recursive ordered values, including header rows and database bindings; may be empty.
    List(Vec<Arg>),
}

/// Successful owned result for conversion back to the host runtime.
///
/// At the response-stream boundary, `Unit` completes without an item, `Nil` emits an explicit
/// null item, and `Strs` emits successive text items. `List` is one nested list value, not a stream
/// of its elements. Nested `Unit` conversion is adapter-specific: the runner omits it, while the
/// Rust runtime maps it to null. Callers that need explicit null data should use `Nil`. Failures
/// travel separately as `LeafError`, never as a sentinel variant here.
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    /// Successful completion without a response item; not explicit null data.
    Unit,
    /// Explicit null data, including SQL NULL, distinct from an absent/unit reply.
    Nil,
    /// Boolean result or a route-defined predicate.
    Bool(bool),
    /// Signed scalar; handles, byte counts, durations, and status codes are route-specific.
    Int(i64),
    /// Floating-point result without a finiteness invariant enforced by this carrier.
    Float(f64),
    /// UTF-8 text; an empty string is not universally an end-of-input marker.
    Str(String),
    /// Binary payload; empty bytes can mean EOF or empty data depending on the route.
    Bytes(Vec<u8>),
    /// Ordered text response items; nested conversion instead produces a list of text values.
    Strs(Vec<String>),
    /// Recursive text-keyed entries; duplicate-key handling belongs to the consuming adapter.
    Map(Vec<(String, Reply)>),
    /// One ordered nested list value, including HTTP header rows and snapshot rows.
    List(Vec<Reply>),
}
