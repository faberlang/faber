//! Source-buffer byte ranges shared by tokens, syntax, HIR, MIR, and diagnostics.
//!
//! Offsets refer to source bytes, not normalized identifier strings, Unicode
//! scalar indices, or display columns. File identity and source text travel
//! separately; callers must use the buffer whose coordinates produced a span.
//! A peeled source body needs coordinate adjustment before use with a full file.
//!
//! Valid ranges have `start <= end`. Slicing additionally requires in-bounds
//! UTF-8 boundaries. Only construction through `Span::new` checks ordering, and
//! only with debug assertions enabled; public fields and deserialization bypass
//! that check. Operations here neither inspect source text nor emit diagnostics
//! or perform I/O. Source-context recovery belongs to the helpers re-exported
//! at the crate root, and rendering belongs to `radix-module::diagnostics`.

use serde::{Deserialize, Serialize};

/// Half-open byte range in one source buffer, with no embedded file identity.
///
/// Producers must preserve `start <= end` and keep offsets representable as
/// `u32`; source bounds and UTF-8 boundaries are not checked here. An empty
/// span can mark an insertion point or EOF. `Default` is `0..0`, also used by
/// synthetic nodes, so it does not distinguish missing provenance from a real
/// empty range at the start of a file. Use an `Option<Span>` when absence must
/// remain distinguishable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Span {
    /// Inclusive byte offset from the beginning of the associated source buffer.
    pub start: u32,

    /// Exclusive byte offset, at least `start` for a well-formed range.
    ///
    /// May equal the source length for a range ending at EOF.
    pub end: u32,
}

impl Span {
    /// Create a span without inspecting the associated source buffer.
    ///
    /// The caller must supply ordered offsets in the same buffer. No release-mode
    /// validation, source-length check, or UTF-8 boundary check is performed.
    ///
    /// # Panics
    ///
    /// Panics if `start > end` when debug assertions are enabled.
    #[must_use]
    pub fn new(start: u32, end: u32) -> Self {
        debug_assert!(start <= end, "invalid span: start > end");
        Self { start, end }
    }

    /// Return the smallest contiguous span covering both well-formed inputs.
    ///
    /// Both spans must refer to the same source buffer and coordinate origin;
    /// this cannot be checked because spans carry no file identity. Disjoint
    /// spans include the gap between them. Empty spans contribute their offset,
    /// rather than acting as an absent location. No source bounds are checked.
    #[must_use]
    pub fn merge(self, other: Span) -> Span {
        Span {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }

    /// Return `end - start` in bytes, not characters or display columns.
    ///
    /// Requires an ordered span; returns zero for an empty range.
    ///
    /// # Panics
    ///
    /// An invalid range with `end < start` panics when overflow checks are enabled;
    /// without those checks the subtraction wraps. It is not validated here.
    #[must_use]
    pub fn len(&self) -> u32 {
        self.end - self.start
    }

    /// Return whether the endpoints coincide, including for `Default` (`0..0`).
    ///
    /// This tests equality only: a reversed range is invalid, not empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}
