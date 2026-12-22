//! Radix-owned sparsa (sparse tensor) operation contract: shared error-message
//! constants.
//!
//! Mirrors `faber::sparsa`. Radix is the authority; the runtime copy is
//! expected to become a generated/committed artifact in a later phase. Copied
//! faithfully so compile-time and runtime emit byte-identical error text.
//!
//! KEEP IN SYNC: `radix-runtime-contract/src/sparsa.rs`
//! (verified by `radix_runtime_contract::sparsa::tests`).

/// Shape dimension must be non-negative.
pub const ERR_NEGATIVE_DIM: &str = "sparse shape dimension must be non-negative";
/// Index must be non-negative.
pub const ERR_NEGATIVE_INDEX: &str = "sparse index must be non-negative";
/// Index outside the allocated shape.
pub const ERR_INDEX_OUT_OF_BOUNDS: &str = "sparse index out of bounds";
/// Index rank does not match shape rank.
pub const ERR_RANK_MISMATCH: &str = "sparse index rank does not match shape rank";
/// Non-nihil element count exceeds representable range.
pub const ERR_NON_NULL_COUNT_OVERFLOW: &str = "sparse stored count overflow";
/// Element count exceeds representable range.
pub const ERR_ELEMENT_COUNT_OVERFLOW: &str = "sparse element count overflow";
/// conversion index rank does not match shape rank.
pub const ERR_CONVERSION_RANK_MISMATCH: &str =
    "sparse conversion index rank does not match shape rank";
/// `accipe` (get) invalid index.
pub const ERR_ACCIPE_INVALID_INDEX: &str = "sparse get invalid index";
/// `ponde` (set) invalid index.
pub const ERR_PONDE_INVALID_INDEX: &str = "sparse set invalid index";
