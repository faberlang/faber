//! Deterministic direct imported-interface digests shared across portable IR caches.
//!
//! Portable HIR, AIR, MIR, LIR, and Lean freshness stamps all depend on the same
//! normalized digests of a module's direct resolved imports. Keeping these helpers
//! outside the `hir-fhir`-gated HIR loader allows `--features lir` and `--features device`
//! to compute identical import digests without pulling in the FHIR codec.

use super::ModuleImportContract;

/// Compute a deterministic, body-independent digest for one resolved direct
/// import's exported interface, failing closed on serialization errors instead of
/// hashing error text.
///
/// # Errors
///
/// Returns `postcard::Error` if the normalized interface cannot be serialized.
pub fn try_portable_hir_interface_digest(
    import_path: &str,
    interface: &crate::file_interface::FileInterface,
) -> Result<String, postcard::Error> {
    let normalized = interface.normalized_for_digest();
    let encoded = postcard::to_allocvec(&normalized)?;
    let mut bytes = Vec::with_capacity(16 + import_path.len() + encoded.len());
    bytes.extend_from_slice(&(import_path.len() as u64).to_be_bytes());
    bytes.extend_from_slice(import_path.as_bytes());
    bytes.extend_from_slice(&(encoded.len() as u64).to_be_bytes());
    bytes.extend_from_slice(&encoded);
    Ok(handroll::sha256_hex(&bytes))
}

/// Compute a deterministic, body-independent digest for one resolved direct
/// import's exported interface.
///
/// Source byte spans and producer-local HIR IDs are scrubbed before hashing,
/// then encoded canonically via `postcard` so provider implementation-only edits
/// with unchanged exports produce the same digest without depending on `Debug`
/// formatting.
///
/// On serialization failure, returns an empty string (never a digest of error
/// text) so callers cannot admit a false cache hit. Prefer
/// [`try_portable_hir_interface_digest`] for explicit error handling.
#[must_use]
pub fn portable_hir_interface_digest(import_path: &str, interface: &crate::file_interface::FileInterface) -> String {
    try_portable_hir_interface_digest(import_path, interface).unwrap_or_default()
}

/// Compute the direct imported-interface digests required to prove freshness
/// for `hir` against `contract`.
///
/// Returns `None` if `hir` contains a target-native import, if any direct
/// import binding is missing from `contract.file_interfaces`, if interface
/// serialization fails, or if an import-free unit carries unproven contract
/// entries.
pub fn portable_hir_imported_interface_digests(
    hir: &crate::hir::HirModule,
    interner: &crate::lexer::Interner,
    contract: &ModuleImportContract,
) -> Option<Vec<String>> {
    let mut digests = Vec::new();
    let mut matched = false;
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            return None;
        }
        let import_path = interner.resolve(import.path);
        if import.selective {
            let interface = contract.file_interfaces.get(import_path)?;
            digests.push(try_portable_hir_interface_digest(import_path, interface).ok()?);
            matched = true;
        } else {
            if import.items.is_empty() {
                return None;
            }
            for import_item in &import.items {
                let binding = interner.resolve(import_item.alias.unwrap_or(import_item.name));
                let interface = contract.file_interfaces.get(binding)?;
                digests.push(try_portable_hir_interface_digest(import_path, interface).ok()?);
                matched = true;
            }
        }
    }
    use crate::semantic::deprecated_io::CONSOLE;
    for (key, interface) in &contract.file_interfaces {
        if key == CONSOLE
            || key
                .strip_prefix(CONSOLE)
                .is_some_and(|tail| tail.starts_with('/'))
        {
            digests.push(try_portable_hir_interface_digest(key, interface).ok()?);
            matched = true;
        }
    }
    if !matched
        && (!contract.namespace_exports.is_empty()
            || !contract.file_interfaces.is_empty()
            || !contract.namespace_seams.is_empty()
            || !contract.namespace_declarations.is_empty()
            || !contract.default_import_names.is_empty())
    {
        return None;
    }
    Some(digests)
}
