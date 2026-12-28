//! Owned values at the native-effect dispatch boundary.
//!
//! Host adapters turn runtime opener values into positional `Arg` values; leaf handlers validate
//! their route-specific shapes and return `Reply` or `LeafError`. These carriers contain no HIR,
//! MIR, type-arena identities, or resource ownership: an integer handle is meaningful only to the
//! leaf that issued it. Copying or dropping a carrier does not acquire, close, or reap the resource
//! named by an id. Dispatch and error classification live in `lib.rs` and `error.rs`.
//!
//! The runner-value bridge is `radix-mir-values/src/routes.rs`; generated Rust uses the Rust
//! emitter plugin's runtime, and native conversations use `runtime/clif/src/sermo.rs`. These
//! adapters, not this module, choose opener flattening and reply-stream materialization.
//!
//! Construction performs no validation or I/O. These Rust enums are an in-memory boundary, not a
//! versioned wire format: callers match variants, not numeric discriminants or `Debug` output.
//! Vector order is retained, including map entry order and duplicate keys; adapters may normalize
//! maps when converting back to runtime values. Empty data, explicit null, and successful
//! completion without a value are deliberately distinct.

/// One owned positional argument after host-specific opener conversion.
///
/// A top-level opener list may become several arguments; a nested list can remain one `List`,
/// `Strs`, or `Bytes` argument. The adapter chooses the representation, so a handler must not infer
/// the original source type from the variant alone. Route-specific validation belongs to the
/// handler, not this enum; cloning copies payloads rather than acquiring another native resource.
/// In particular, `Strs`, `Bytes`, and `List` are distinct even when empty. A missing argument is
/// an absent slice position, not a `Nil` value or an empty container. The derived `PartialEq`
/// compares the variant and its payload, with ordinary floating-point comparison for `Float`:
/// NaN does not compare equal to itself, and empty containers of different variants differ.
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
    /// This is one positional argument, not implicitly one integer argument per byte.
    Bytes(Vec<u8>),
    /// Ordered text elements supplied as one argument, such as a child command's argv.
    /// Empty lists are representable; a command route can reject them for lacking an executable.
    Strs(Vec<String>),
    /// Recursive text-keyed entries; no uniqueness check is made.
    /// Entry order is retained and values can carry any `Arg` variant, matching `Reply::Map`.
    /// Callers requiring flat string-valued maps (such as HTTP headers or process env) validate
    /// via [`Arg::as_string_map`].
    Map(Vec<(String, Arg)>),
    /// Recursive ordered values, including header rows and database bindings; may be empty.
    /// Unlike `Strs` and `Bytes`, elements need not share a variant. Whether a route accepts that
    /// heterogeneity is a separate validation decision.
    List(Vec<Arg>),
}

impl Arg {
    /// Extract flat string-valued map entries when `self` is [`Arg::Map`] and every value is
    /// [`Arg::Str`].
    ///
    /// Preserves entry order and duplicate keys. Returns `None` if `self` is not a map or if any
    /// entry carries a non-string value.
    #[must_use]
    pub fn as_string_map(&self) -> Option<Vec<(String, String)>> {
        let Self::Map(entries) = self else {
            return None;
        };
        entries
            .iter()
            .map(|(key, value)| match value {
                Self::Str(text) => Some((key.clone(), text.clone())),
                _ => None,
            })
            .collect()
    }
}

/// Successful owned result for conversion back to the host runtime.
///
/// At the response-stream boundary, `Unit` completes without an item, `Nil` emits an explicit
/// null item, and `Strs` emits successive text items. `List` is one nested list value, not a stream
/// of its elements. Nested `Unit` conversion is adapter-specific: the runner omits it, while the
/// Rust runtime maps it to null. Callers that need explicit null data should use `Nil`. Failures
/// travel separately as `LeafError`, never as a sentinel variant here. No variant emits a terminal
/// frame on its own: successful completion and error framing belong to the host adapter.
///
/// This is data, not a lazy effect: cloning a reply neither repeats its route nor acknowledges
/// delivery. `PartialEq` compares the stored structure, so map order and duplicate entries affect
/// equality even if a runtime map later normalizes them. `Float` uses ordinary IEEE comparison.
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
    /// The runner converts it to its byte value; the Rust adapter sends a byte content frame.
    /// Neither conversion requires UTF-8, and neither treats an empty payload as `Unit`.
    Bytes(Vec<u8>),
    /// Ordered text response items; nested conversion instead produces a list of text values.
    /// At the runner/Rust response boundary, an empty vector completes without content items.
    Strs(Vec<String>),
    /// Recursive text-keyed entries; duplicate-key handling belongs to the consuming adapter.
    /// The carrier retains entry order but does not promise that a runtime map will retain it.
    /// An empty map remains a content value, not a request to omit the response item.
    Map(Vec<(String, Reply)>),
    /// One ordered nested list value, including HTTP header rows and snapshot rows.
    /// An empty vector is an empty list item, unlike the empty response sequence from `Strs`.
    List(Vec<Reply>),
}

#[cfg(test)]
#[path = "value_test.rs"]
mod tests;
