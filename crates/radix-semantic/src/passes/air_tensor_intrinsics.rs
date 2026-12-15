//! Shared method-name admission for the AIR pure tensor subset.
//!
//! `air_unroll` uses this set while screening loop bodies; `air_purity` reuses it for method
//! admission and separately requires a typed tensor receiver. `device_helpers` derives its
//! narrower device-method set by subtracting its exclusions from these rows. Module
//! intrinsic-coverage tests read the same set through `allowed_tensor_intrinsics` instead of
//! maintaining another candidate list; that coverage probe is gated by the device feature.
//!
//! Inputs are canonical, resolved method spellings, not source-locale aliases. Neither API
//! resolves symbols, translates aliases, or normalizes case. Membership is only name-level
//! permission: typechecking owns receiver/signature/shape validity, callback lifting owns
//! eligible closure operands, and later consumers may still refuse lowering or reverse
//! differentiation. No operation implementations, arity dispatch, or per-target capabilities
//! live here. Unknown spellings return `false`; there are no diagnostics, mutations,
//! or I/O in the membership check. The public accessor lazily builds and borrows a
//! canonical-name projection of the immutable typed set.

use radix_intrinsics::IntrinsicId;
use std::sync::LazyLock;

/// Canonical spellings accepted by the shared name gate, not a lowering or derivative registry.
/// The literal rows are the common policy for both consumers: adding a name here changes loop
/// screening as well as final purity admission. Declaration order is not a semantic priority,
/// and no lookup assumes sorting or a fixed ordinal for any method.
pub(super) const ALLOWED_TENSOR_INTRINSICS: &[IntrinsicId] = &[
    IntrinsicId::Added,
    // Bounded bias broadcasting shares pure tensor admission with ordinary addition.
    IntrinsicId::AddedBias,
    IntrinsicId::Subtracted,
    IntrinsicId::Multiplied,
    IntrinsicId::Divided,
    // The lazy `scaled` view binds nothing until its `⋅`; it is as pure as `transpose`.
    IntrinsicId::Scaled,
    IntrinsicId::Routed,
    IntrinsicId::Negate,
    // Quantization math for detached subgraphs: admitted by name, forward-only in reverse
    // mode (no VJP rule), so it composes under `.detach()` and nothing else.
    IntrinsicId::Abs,
    // Float-valued rounding (`.round()` / `⌊x⌉`); the purity gate strips the glyph marker
    // and refuses an integer destination, so only the float-to-float form enters AIR.
    IntrinsicId::Round,
    IntrinsicId::Sum,
    IntrinsicId::Mean,
    IntrinsicId::Max,
    IntrinsicId::Min,
    // Arg-reduction names participate in admission independently of whether a later
    // consumer has an implementation. The device-method set excludes them explicitly.
    IntrinsicId::Argmax,
    IntrinsicId::Argmin,
    IntrinsicId::Matmul,
    IntrinsicId::Transpose,
    IntrinsicId::Reshape,
    IntrinsicId::Expanded,
    IntrinsicId::Exp,
    IntrinsicId::Ln,
    IntrinsicId::Relu,
    IntrinsicId::Sqrt,
    IntrinsicId::Gelu,
    IntrinsicId::Silu,
    // `sigmoid` is admitted by name only; the AIR lowerer expands it through Tanh.
    IntrinsicId::Sigmoid,
    // Stop-gradient: admitted by name; the AIR lowerer binds one `Detach` node whose
    // forward value is the receiver and whose reverse cotangent is zero.
    IntrinsicId::Detach,
    IntrinsicId::Tanh,
    IntrinsicId::Softmax,
    IntrinsicId::LogSumExp,
    // A zero-copy view with the checker's pre-specialization axis map; its reverse rule is
    // the landed inverse permutation. Admitted by name only with that checked map.
    IntrinsicId::Permute,
    // Attention is typecheck-only in this slice; the device set excludes it below.
    IntrinsicId::Attention,
    IntrinsicId::LayerNorm,
    IntrinsicId::SumAxis,
    IntrinsicId::CrossEntropy,
    // Forward admission does not promise a reverse rule for normalization or gather.
    IntrinsicId::RmsNorm,
    IntrinsicId::Rope,
    IntrinsicId::Attention,
    IntrinsicId::Gather,
    IntrinsicId::Scatter,
    // Higher-order callbacks need their own AIR checks; name admission alone cannot
    // establish that a combine is an AIR function or an eligible capture-free closure.
    IntrinsicId::Reduce,
    IntrinsicId::Cumulate,
    IntrinsicId::Map,
    IntrinsicId::Filter,
];

/// Borrow the complete AIR tensor-method name set after its one-time lazy projection.
///
/// Used by device-subset derivation and intrinsic-coverage tests to keep their candidate
/// vocabulary synchronized with AIR admission. Entries use exact canonical spellings;
/// ordering carries no priority and membership does not certify receiver typing, lowering,
/// or a reverse differentiation rule. The slice has static lifetime and cannot be mutated
/// through this API; adding a row changes admission for both AIR consumers. The rows are a
/// candidate vocabulary, not an assertion that every row has a corresponding registry entry.
/// This is the fixed shared table, not an optional override or a per-target filtered view.
/// No arena/interner companion state is needed to inspect these canonical keys.
#[doc(hidden)]
#[must_use]
pub fn allowed_tensor_intrinsics() -> &'static [&'static str] {
    static NAMES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
        ALLOWED_TENSOR_INTRINSICS
            .iter()
            .map(|id| id.canonical_key())
            .collect()
    });
    &NAMES
}

/// Test exact, case-sensitive canonical spelling; unknown names fail closed without diagnostics.
/// Receiver identity and argument validity must be checked by the caller's semantic phase.
/// Empty strings and aliases receive no special handling. This is a linear scan of the same
/// typed slice used by `allowed_tensor_intrinsics`, without allocating or initializing a cache.
pub(super) fn is_allowed_tensor_intrinsic(method: &str) -> bool {
    IntrinsicId::from_canonical_key(method)
        .is_some_and(|id| ALLOWED_TENSOR_INTRINSICS.contains(&id))
}
