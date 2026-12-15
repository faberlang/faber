//! Deterministic direct imported-interface digests shared across portable IR caches.
//!
//! Portable HIR, AIR, MIR, LIR, and Lean freshness stamps all depend on the same
//! normalized digests of a module's direct resolved imports. Keeping these helpers
//! outside the `hir-fhir`-gated HIR loader allows `--features lir` and `--features device`
//! to compute identical import digests without pulling in the FHIR codec.

use super::ModuleImportContract;

/// Compute a deterministic, body-independent digest for one resolved direct
/// import's exported interface.
///
/// Source byte spans and producer-local HIR IDs are scrubbed before hashing,
/// then encoded canonically via `postcard` so provider implementation-only edits
/// with unchanged exports produce the same digest without depending on `Debug`
/// formatting.
#[must_use]
pub fn portable_hir_interface_digest(import_path: &str, interface: &crate::file_interface::FileInterface) -> String {
    let normalized = interface.normalized_for_digest();
    let encoded = match postcard::to_allocvec(&normalized) {
        Ok(encoded) => encoded,
        Err(error) => error.to_string().into_bytes(),
    };
    let mut bytes = Vec::with_capacity(16 + import_path.len() + encoded.len());
    bytes.extend_from_slice(&(import_path.len() as u64).to_be_bytes());
    bytes.extend_from_slice(import_path.as_bytes());
    bytes.extend_from_slice(&(encoded.len() as u64).to_be_bytes());
    bytes.extend_from_slice(&encoded);
    handroll::sha256_hex(&bytes)
}

/// Compute the direct imported-interface digests required to prove freshness
/// for `hir` against `contract`.
///
/// Returns `None` if `hir` contains a target-native import, if any direct
/// import binding is missing from `contract.file_interfaces`, or if an
/// import-free unit carries unproven contract entries.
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
            digests.push(portable_hir_interface_digest(import_path, interface));
            matched = true;
        } else {
            if import.items.is_empty() {
                return None;
            }
            for import_item in &import.items {
                let binding = interner.resolve(import_item.alias.unwrap_or(import_item.name));
                let interface = contract.file_interfaces.get(binding)?;
                digests.push(portable_hir_interface_digest(import_path, interface));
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
            digests.push(portable_hir_interface_digest(key, interface));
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
