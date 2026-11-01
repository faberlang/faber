//! Filesystem/frontmatter module-segment derivation for package sources.

use std::path::{Component, Path};

use radix_module::driver::FileFrontmatter;

pub fn module_segments_for_file(
    source_root: &Path,
    file: &Path,
    frontmatter: Option<&FileFrontmatter>,
) -> Vec<String> {
    if let Some(group) = frontmatter.and_then(|fm| fm.group()) {
        let segments = group
            .split('.')
            .filter(|segment| !segment.is_empty())
            .map(sanitize_rust_module_ident)
            .collect::<Vec<_>>();
        if !segments.is_empty() {
            return segments;
        }
    }

    module_segments(source_root, file)
}

fn module_segments(source_root: &Path, file: &Path) -> Vec<String> {
    let relative = file.strip_prefix(source_root).unwrap_or(file);
    let mut parts: Vec<String> = relative
        .components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();

    if let Some(last) = parts.last_mut() {
        if last == "main.fab" || last == "mod.fab" {
            parts.pop();
        } else if let Some(stripped) = last.strip_suffix(".fab") {
            *last = stripped.to_string();
        } else if let Some(stripped) = last.strip_suffix(".proba") {
            // Keep test modules distinct from product `name.fab` → `name`.
            // `math.proba` becomes module `math_proba`, never colliding with `math`.
            *last = format!("{stripped}_proba");
        }
    }

    parts
        .into_iter()
        .map(|segment| sanitize_rust_module_ident(&segment))
        .collect()
}

/// Single module-naming policy for the Rust module tree and use-line
/// emission (S-B2): `pub mod` names here and `use crate::<segment>::…`
/// path segments in the Rust HIR backend derive from one definition, so a
/// use line can neither inject foreign Rust text nor dangle away from the
/// module tree this crate generates. Policy doc lives on the definition in
/// `radix_codegen_shared::ident`.
pub use radix_codegen_shared::sanitize_rust_module_ident;

/// Refuse two non-entry source files that derive one module identity, naming
/// both files and the identity they share. The package entry is emitted at the
/// root rather than as a member of the module tree, so its identity is exempt.
///
/// The identity (segments) is the package graph's key and every target's
/// per-unit name — the Rust `mod` tree, the Python writer's file
/// (`twin_.fab` and `_twin.fab` both become `twin.py`). Sanitization trims
/// underscores, so distinct file names can collide; the second file would
/// silently replace the first in the graph and one unit's code would drop
/// from every artifact. The check names the collision so the package is
/// refused by name instead of quietly losing a unit.
pub fn detect_module_name_collisions(
    files: &[super::PackageFile],
    entry: &Path,
) -> Vec<radix_module::diagnostics::Diagnostic> {
    let mut owners: std::collections::BTreeMap<&[String], &Path> =
        std::collections::BTreeMap::new();
    let mut collisions = Vec::new();
    for file in files {
        // The entry is emitted through a separate entry path, not as a member
        // of the module tree. Its empty identity may coexist with src/mod.fab.
        if file.path.as_path() == entry {
            continue;
        }
        let Some(prior) = owners.get(file.module_segments.as_slice()) else {
            owners.insert(file.module_segments.as_slice(), file.path.as_path());
            continue;
        };
        collisions.push(
            crate::package_diagnostic_error(format!(
                "package module name collision: {} and {} both derive module {}; \
                 rename one of the files",
                prior.display(),
                file.path.display(),
                module_display_name(&file.module_segments)
            ))
            .with_file(file.path.display().to_string())
            .with_arg("issue", "package_module_name_collision")
            .with_arg("module", module_display_name(&file.module_segments))
            .with_arg("prior", prior.display().to_string()),
        );
    }
    collisions
}

/// The dotted spelling a collision is refused by: the identity's segments,
/// or the source-root module's `__init__` spelling for empty segments.
fn module_display_name(segments: &[String]) -> String {
    if segments.is_empty() {
        "__init__".to_owned()
    } else {
        segments.join(".")
    }
}

#[cfg(test)]
#[path = "modules_test.rs"]
mod tests;
