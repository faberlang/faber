//! Identify the Norma console provider and dependencies that direct console
//! emission can substitute without linking route bodies.

use super::input::CodegenAnalysis;
use crate::hir::{HirImport, HirItemKind};
use crate::semantic::deprecated_io::CONSOLE;

/// Whether an import edge names the console library module: the path spells
/// `norma:console` (either separator form) and the interface identity agrees.
///
/// EDGE: the same module carries two documented identity shapes
/// (`native/norma/locale/*/pack.toml`): `provider = "norma"` on the driver path
/// and `provider = "package", package = "norma"` on the package path. A
/// local sibling module never matches: its path is relative (`./…`), and a
/// project named `norma` still imports its own `console.fab` by a relative
/// path, never by the library spelling.
pub(super) fn is_console_module(
    import_path: &str,
    identity: Option<&crate::file_interface::InterfaceLibraryIdentity>,
) -> bool {
    let Some((provider, module)) = import_path.split_once([':', '/']) else {
        return false;
    };
    if !matches!(provider, "norma" | "faber") || module != "console" {
        return false;
    }
    matches!(
        identity,
        Some(identity)
            if identity.module_path.as_slice() == ["console"]
                && (identity.provider == "norma"
                    || identity.package.as_deref() == Some("norma"))
    )
}

pub(super) fn namespace_import(analysis: &dyn CodegenAnalysis, import: &HirImport) -> bool {
    import.visibility == crate::syntax::Visibility::Private
        && !import.selective
        && import.target.is_none()
        && !import.items.is_empty()
        && import.items.iter().all(|binding| {
            analysis
                .resolver()
                .get_symbol(binding.def_id)
                .is_some_and(|namespace| {
                    namespace.kind == crate::semantic::SymbolKind::Module
                        && is_console_module(
                            analysis.interner().resolve(import.path),
                            analysis.resolver().namespace_file_identity(namespace.name),
                        )
                })
        })
}

/// The Swift and Python emitters replace this provider edge rather than linking its
/// route bodies. Selective imports, re-exports and unresolved imports still use
/// the ordinary gate.
pub(super) fn replaces_provider(analysis: &dyn CodegenAnalysis, key: &str) -> bool {
    if !matches!(key, "norma:console" | "norma/console" | "faber:console") {
        return false;
    }
    let mut imports = analysis
        .hir()
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) if analysis.interner().resolve(import.path) == key => Some(import),
            _ => None,
        });
    match imports.next() {
        Some(first) => namespace_import(analysis, first) && imports.all(|import| namespace_import(analysis, import)),
        None => {
            key == CONSOLE
                && analysis
                    .resolver()
                    .deprecated_io_console(analysis.interner())
                    .is_some()
        }
    }
}
