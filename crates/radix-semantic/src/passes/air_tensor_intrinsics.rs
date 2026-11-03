//! Shared method-name admission for the AIR pure tensor subset.
//!
//! `air_unroll` uses this set while screening loop bodies; `air_purity` reuses it for method
//! admission and separately requires a typed tensor receiver. `fragment_definition` derives
//! its narrower device-method set by subtracting its exclusions from these rows. Module
//! intrinsic-coverage tests read the same set through `allowed_tensor_intrinsics` instead of
//! maintaining another candidate list; that coverage probe is gated by the device feature.
//!
//! Inputs are canonical, resolved method spellings, not source-locale aliases. Neither API
//! resolves symbols, translates aliases, or normalizes case. Membership is only name-level
//! permission: typechecking owns receiver/signature/shape validity, callback lifting owns
//! eligible closure operands, and later consumers may still refuse lowering or reverse
//! differentiation. No operation implementations, arity dispatch, or per-target capabilities
//! live here. Unknown spellings return `false`; there are no diagnostics, mutations,
//! allocations, or I/O here. The public accessor borrows the immutable static set.

/// Canonical spellings accepted by the shared name gate, not a lowering or derivative registry.
/// The literal rows are the common policy for both consumers: adding a name here changes loop
/// screening as well as final purity admission. Declaration order is not a semantic priority,
/// and no lookup assumes sorting or a fixed ordinal for any method.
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
/// through this API; adding a row changes admission for both AIR consumers. The rows are a
/// candidate vocabulary, not an assertion that every row has a corresponding registry entry.
/// This is the fixed shared table, not an optional override or a per-target filtered view.
/// No arena/interner companion state is needed to inspect these string literals.
#[doc(hidden)]
#[must_use]
pub fn allowed_tensor_intrinsics() -> &'static [&'static str] {
    ALLOWED_TENSOR_INTRINSICS
}

/// Test exact, case-sensitive canonical spelling; unknown names fail closed without diagnostics.
/// Receiver identity and argument validity must be checked by the caller's semantic phase.
/// Empty strings and aliases receive no special handling. This is a linear scan of the same
/// immutable slice returned by `allowed_tensor_intrinsics`, with no cache or initialization.
pub(super) fn is_allowed_tensor_intrinsic(method: &str) -> bool {
    ALLOWED_TENSOR_INTRINSICS.contains(&method)
}
