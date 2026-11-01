//! Radix-owned sparsa (sparse tensor) operation contract: shared error-message
//! constants.
//!
//! Mirrors `faber::sparsa`. This crate is the authority; the runtime copy is
//! expected to become a generated or committed artifact. The text is copied
//! faithfully, byte for byte, because it is the failure text the runtime
//! package's sparsa raises and the Rust backend emits into generated
//! programs: a one-character drift makes the same program print different
//! words depending on how it was built.
//!
//! The constant names use the Norma method names (`accipe` get, `ponde` set,
//! `conversio` conversion): each constant is the failure text of the named
//! operation's invalid-input case.
//!
//! KEEP IN SYNC: `radix-hir-rust/src/runtime_contract_sparsa.rs` and
//! `runtime/rust/src/contract/sparsa.rs`
//! (verified by `radix-hir-rust/tests/runtime_contract_crosscheck.rs` and the
//! text-pinning tests in this file).

/// Shape dimension must be non-negative.
pub const ERR_NEGATIVE_DIM: &str = "sparsa shape dimension must be non-negative";
/// Index must be non-negative. A negative index is its own failure, not the
/// out-of-bounds one, so the program's message says what was wrong and not
/// merely that it was wrong.
pub const ERR_NEGATIVE_INDEX: &str = "sparsa index must be non-negative";
/// Index outside the allocated shape (a non-negative index past a dimension).
pub const ERR_INDEX_OUT_OF_BOUNDS: &str = "sparsa index out of bounds";
/// Index rank does not match shape rank: the coordinate lists a different
/// number of dimensions than the tensor has.
pub const ERR_RANK_MISMATCH: &str = "sparsa index rank does not match shape rank";
/// The count of stored (non-nihil) elements exceeds the representable range
/// of the count carrier.
pub const ERR_NONNIHIL_COUNT_OVERFLOW: &str = "sparsa nonnihil count overflow";
/// Total element count (the product of the shape) exceeds the representable
/// range.
pub const ERR_ELEMENT_COUNT_OVERFLOW: &str = "sparsa element count overflow";
/// A conversion's index rank does not match the shape rank (the conversion
/// route's own check, kept separate from [`ERR_RANK_MISMATCH`] so the two
/// routes can be told apart in output).
pub const ERR_CONVERSIO_RANK_MISMATCH: &str =
    "sparsa conversio index rank does not match shape rank";
/// `accipe` (get) invalid index: the read coordinate is not a valid cell of
/// the shape.
pub const ERR_ACCIPE_INVALID_INDEX: &str = "sparsa accipe invalid index";
/// `ponde` (set) invalid index: the write coordinate is not a valid cell of
/// the shape.
pub const ERR_PONDE_INVALID_INDEX: &str = "sparsa ponde invalid index";

#[cfg(test)]
#[path = "sparsa_test.rs"]
mod tests;
