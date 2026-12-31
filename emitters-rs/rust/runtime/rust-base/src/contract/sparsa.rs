//! Faber runtime package copy of the Radix-owned sparsa (sparse tensor)
//! operation contract: shared error-message constants.
//!
//! Authority: `radix-runtime-contract/src/sparsa.rs` (the compiler-side
//! authority). The runtime package is a standalone public crate, so the
//! contract material is committed here as a faithful copy. Copied faithfully
//! so compile-time and runtime emit byte-identical error text.
//!
//! KEEP IN SYNC: `radix-runtime-contract/src/sparsa.rs` and
//! `radix-hir-rust/src/runtime_contract_sparsa.rs`.

/// Shape dimension must be non-negative.
pub const ERR_NEGATIVE_DIM: &str = "sparse shape dimension must be non-negative";
/// Index must be non-negative.
pub const ERR_NEGATIVE_INDEX: &str = "sparse index must be non-negative";
/// Index outside the allocated shape.
pub const ERR_INDEX_OUT_OF_BOUNDS: &str = "sparse index out of bounds";
/// Index rank does not match shape rank.
pub const ERR_RANK_MISMATCH: &str = "sparse index rank does not match shape rank";
/// Non-nihil element count exceeds representable range.
pub const ERR_NONNIHIL_COUNT_OVERFLOW: &str = "sparse stored count overflow";
/// Element count exceeds representable range.
pub const ERR_ELEMENT_COUNT_OVERFLOW: &str = "sparse element count overflow";
/// Conversio index rank does not match shape rank.
pub const ERR_CONVERSIO_RANK_MISMATCH: &str =
    "sparse conversion index rank does not match shape rank";
/// `accipe` (get) invalid index.
pub const ERR_ACCIPE_INVALID_INDEX: &str = "sparse get invalid index";
/// `ponde` (set) invalid index.
pub const ERR_PONDE_INVALID_INDEX: &str = "sparse set invalid index";
