//! Freshness contract for stamped `+++ lean model` sections.
//!
//! A Lean model section caches HIR-derived Lean output from an external emitter, so its
//! stamp covers the authored `+++ toml` header (locale and other emit-facing metadata), the
//! program body left after a lean-model splice, and the direct imported-interface digests
//! (the same digest inputs as the HIR stamp). An absent stamp, a mismatch, or digests the
//! reader cannot resolve make a future consumer treat the section as stale; the stamp proves
//! freshness, not payload integrity.

/// Schema version folded into every Lean-model freshness stamp so a framing change cannot
/// collide with stamps produced under an earlier contract.
pub const LEAN_FRESHNESS_SCHEMA_VERSION: u64 = 1;

/// Compute the `+++ lean model` freshness stamp from the TOML header, the peeled body, and
/// the current direct imported-interface digests.
///
/// Digests are sorted and every input is length-prefixed so different input sequences cannot
/// collide by concatenation. Header and body bytes are kept verbatim. Pass an empty header
/// when the file has no `+++ toml` section; pass an empty digest list only for import-free
/// units whose freshness does not depend on provider interfaces.
#[must_use]
pub fn portable_lean_freshness_stamp(toml_header: &str, body: &str, imported_interface_digests: &[String]) -> String {
    let mut digests = imported_interface_digests.to_vec();
    digests.sort_unstable();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&LEAN_FRESHNESS_SCHEMA_VERSION.to_be_bytes());
    bytes.extend_from_slice(&(toml_header.len() as u64).to_be_bytes());
    bytes.extend_from_slice(toml_header.as_bytes());
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(body.as_bytes());
    for digest in digests {
        bytes.extend_from_slice(&(digest.len() as u64).to_be_bytes());
        bytes.extend_from_slice(digest.as_bytes());
    }
    handroll::sha256_hex(&bytes)
}

/// Whether a `+++ lean model` marker `stamp` matches the freshness digest for `toml_header`,
/// `body`, and the direct imported interfaces resolved in `contract`.
///
/// Returns `false` when the direct imports cannot be resolved to interface digests, since an
/// incomplete list cannot prove freshness.
#[cfg(feature = "hir-fhir")]
pub fn portable_lean_freshness_matches(
    stamp: &str,
    toml_header: &str,
    body: &str,
    hir: &crate::hir::HirModule,
    interner: &crate::lexer::Interner,
    contract: &super::ModuleImportContract,
) -> bool {
    let Some(digests) = super::portable_hir_input::portable_hir_imported_interface_digests(hir, interner, contract)
    else {
        return false;
    };
    stamp == portable_lean_freshness_stamp(toml_header, body, &digests)
}
