//! Shared method-name admission for the AIR pure tensor subset.
//!
//! `air_unroll` uses this set while screening loop bodies; `air_purity` reuses it for method
//! admission and separately requires a typed tensor receiver. `fragment_definition` derives
//! its narrower device-method set from these rows, and module intrinsic-coverage tests read
//! the same set through `allowed_tensor_intrinsics` rather than maintaining another mirror.
//!
//! Inputs are canonical, resolved method spellings, not source-locale aliases. Membership is
//! only name-level permission: typechecking owns receiver/signature/shape validity, callback
//! lifting owns eligible closure operands, and later consumers may still refuse lowering or
//! reverse differentiation. Unknown spellings return `false`; there are no diagnostics,
//! mutations, allocations, or I/O here. The public accessor borrows the immutable static set.

/// Canonical spellings accepted by the shared name gate, not a lowering or derivative registry.
/// Consumers should test membership; declaration order is not a semantic priority.
const ALLOWED_TENSOR_INTRINSICS: &[&str] = &[
    "addita",
    // Bounded bias broadcasting shares pure tensor admission with ordinary addition.
    "addita_bias",
    "subtracta",
    "multiplicata",
    "divisa",
    "nega",
    "summa",
    "media",
    "maxima",
    "minima",
    // Arg-reduction names participate in admission independently of whether a later
    // consumer has an implementation. The device-fragment set excludes them explicitly.
    "argmaxima",
    "argminima",
    "matmul",
    "transpone",
    "forma",
    "exponentia",
    "logarithmus",
    "activatio_relu",
    "radix",
    "gelu",
    "silu",
    "activatio_tanh",
    "activatio_softmax",
    "laminatio",
    "summa_axis",
    "crux_entropia",
    // Forward admission does not promise a reverse rule for normalization or gather.
    "rms_norm",
    "rope_norm",
    "gather",
    // Higher-order callbacks need their own AIR checks; name admission alone cannot
    // establish that a combine is an AIR function or an eligible capture-free closure.
    "reducta",
    "cumulata",
    "mappata",
    "filtrata",
];

/// Borrow the complete static AIR tensor-method name set without copying or allocation.
///
/// Used by device-subset derivation and intrinsic-coverage tests to keep their candidate
/// vocabulary synchronized with AIR admission. Entries use exact canonical spellings;
/// ordering carries no priority and membership does not certify receiver typing, lowering,
/// or a reverse differentiation rule. The slice has static lifetime and cannot be mutated
/// through this API; adding a row changes admission for both AIR consumers.
#[doc(hidden)]
#[must_use]
pub fn allowed_tensor_intrinsics() -> &'static [&'static str] {
    ALLOWED_TENSOR_INTRINSICS
}

/// Test exact, case-sensitive canonical spelling; unknown names fail closed without diagnostics.
/// Receiver identity and argument validity must be checked by the caller's semantic phase.
pub(super) fn is_allowed_tensor_intrinsic(method: &str) -> bool {
    ALLOWED_TENSOR_INTRINSICS.contains(&method)
}
