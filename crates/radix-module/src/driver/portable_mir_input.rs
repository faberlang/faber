//! Freshness contract for stamped `+++ sexp mir` sections of library units.
//!
//! A MIR section caches HIR → MIR lowering, so its stamp covers the authored body, the direct
//! imported-interface digests (the same inputs as the HIR stamp) and the lowering policy the
//! section was lowered under. An absent stamp, a mismatch, or a section the reader cannot
//! admit makes the consumer fall back to ordinary lowering; the stamp proves freshness, not
//! payload integrity.

/// Lowering choices that change lowered MIR for one body and import set.
///
/// The policy is carried as plain values so the stamp stays independent of any MIR crate's
/// option types; a consumer builds it from its own lowering options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortableMirLoweringPolicy {
    /// Schema version of the MIR section the lowering wrote.
    pub schema_version: u64,
    /// Whether kernels lower for a device rather than as plain host functions.
    pub device_kernels: bool,
    /// Whether eligible kernel helpers are inferred and materialized.
    pub infer_kernel_helpers: bool,
    /// Whether the default `numerus` walk guards its `i64` carrier edges.
    pub range_guard_i64_edges: bool,
}

/// Compute the `+++ sexp mir` freshness stamp from the peeled body, the current direct
/// imported-interface digests and the lowering policy.
///
/// Digests are sorted and every input is length-prefixed or fixed-width so different input
/// sequences cannot collide by concatenation. Body bytes are kept verbatim.
#[must_use]
pub fn portable_mir_freshness_stamp(
    body: &str,
    imported_interface_digests: &[String],
    policy: &PortableMirLoweringPolicy,
) -> String {
    let mut digests = imported_interface_digests.to_vec();
    digests.sort_unstable();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&policy.schema_version.to_be_bytes());
    bytes.push(u8::from(policy.device_kernels));
    bytes.push(u8::from(policy.infer_kernel_helpers));
    bytes.push(u8::from(policy.range_guard_i64_edges));
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(body.as_bytes());
    for digest in digests {
        bytes.extend_from_slice(&(digest.len() as u64).to_be_bytes());
        bytes.extend_from_slice(digest.as_bytes());
    }
    handroll::sha256_hex(&bytes)
}

/// Whether a `+++ sexp mir` marker `stamp` matches the freshness digest for `body`, the direct
/// imported interfaces resolved in `contract` and `policy`.
///
/// Returns `false` when the direct imports cannot be resolved to interface digests, since an
/// incomplete list cannot prove freshness.
#[cfg(feature = "hir-fhir")]
pub fn portable_mir_freshness_matches(
    stamp: &str,
    body: &str,
    hir: &crate::hir::HirModule,
    interner: &crate::lexer::Interner,
    contract: &super::ModuleImportContract,
    policy: &PortableMirLoweringPolicy,
) -> bool {
    let Some(digests) = super::portable_hir_input::portable_hir_imported_interface_digests(hir, interner, contract)
    else {
        return false;
    };
    stamp == portable_mir_freshness_stamp(body, &digests, policy)
}
