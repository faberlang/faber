//! Radix-owned frame status contract: the lifecycle states of a `sermo`
//! (conversation) frame in the `ad` bridge/gateway architecture.
//!
//! Mirrors `faber::frame::FrameStatus`. This crate is the authority for the
//! contract; the runtime copy is committed as a faithful copy because the
//! runtime package is standalone. The same seven variants, in the same
//! order, are declared in three more places: the builtin `status` enum
//! registered by `radix-semantic/src/builtins/frame_types.rs`
//! (`STATUS_VARIANTS`), the Rust frame shim
//! (`radix-hir-rust/src/frame_shim.rs`), and the Go frame shim
//! (`radix-hir-go/src/frame_shim.rs`). The tests in this file pin this copy's
//! order and classification.
//!
//! KEEP IN SYNC: `runtime/rust/src/contract/frame.rs` and
//! `STATUS_VARIANTS` in `radix-semantic/src/builtins/frame_types.rs`.

/// Frame lifecycle status for stream `ad` conversations.
///
/// The variant order is load-bearing: it matches the canonical
/// `STATUS_VARIANTS` list `request, item, byte, bulk, done, error, cancel`,
/// which is the declaration order of the injected Faber-language `status`
/// enum and the mapping order of the target shims. A status is either
/// terminal ([`Self::is_terminal`]) or carries content
/// ([`Self::is_content`]); `request` is neither, and no variant is both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameStatus {
    /// The opening frame of a conversation: a request crossing to the leaf.
    Request,
    /// A content frame carrying one value (the runtime sends it as `Valor`).
    Item,
    /// A content frame carrying raw bytes (the runtime sends it as `Octeti`).
    Byte,
    /// The third content shape of the lifecycle. Not verified: no runtime
    /// helper in `runtime/rust/src/frame.rs` sends it, so the payload it
    /// names is not established from the sources read.
    Bulk,
    /// Terminal: the conversation ended successfully (an empty payload).
    Done,
    /// Terminal: the conversation ended with a fault (a message or an
    /// open-data record as payload).
    Error,
    /// Terminal: the conversation was cancelled (an empty payload).
    Cancel,
}

impl FrameStatus {
    /// Terminal statuses end the inbound direction of a conversation: after
    /// one of them, no further frame is read.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Error | Self::Cancel)
    }

    /// Content statuses carry user data in the frame payload.
    #[must_use]
    pub fn is_content(self) -> bool {
        matches!(self, Self::Item | Self::Byte | Self::Bulk)
    }
}

#[cfg(test)]
#[path = "frame_test.rs"]
mod tests;
