//! Derive package module identities from file paths and optional frontmatter groups.
//!
//! Source loading supplies paths and parsed frontmatter; this module returns sanitized segments and
//! diagnoses duplicate non-entry identities before graph construction can overwrite a module. It
//! does not read files, resolve imports, or reserve target keywords. Sanitization is lossy, so callers
//! must run collision detection on the complete file set. Target assemblers may need further checks
//! for their own filename rules; Python assembly does so in `python.rs`.

use std::path::{Component, Path};

use radix_module::driver::FileFrontmatter;

/// Derive a module's ordered path segments without filesystem access.
///
/// A frontmatter group with at least one nonempty dot-separated component overrides the file path;
/// each component is sanitized by `sanitize_rust_module_ident`. Otherwise, use the path relative to
/// `source_root`, or all normal components of `file` if it is outside that root. Non-UTF-8 components
/// are decoded lossily. `main.fab` and `mod.fab` name their containing module, other `.fab` stems name
/// a child, and `.proba` stems gain `_proba` to distinguish tests from product sources.
///
/// An empty result denotes the source-root module. This does not prove uniqueness or keyword
/// validity; callers must check the resulting identities before inserting them into a package graph.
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

/// Path-derived fallback; inspect only normal components so roots and traversal markers are not
/// emitted as module names. This is naming, not path containment validation.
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
            // Keep paired test/product stems distinct. Other source names can still collide after
            // sanitization, so this suffix does not replace package-wide collision detection.
            *last = format!("{stripped}_proba");
        }
    }

    parts
        .into_iter()
        .map(|segment| sanitize_rust_module_ident(&segment))
        .collect()
}

/// Shared segment sanitizer for module-tree declarations and emitted import paths.
///
/// See `radix_codegen_shared::sanitize_rust_module_ident` for the character policy. Both producers
/// must use it to agree on spelling; it neither escapes Rust keywords nor detects collisions.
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
///
/// `files` must already carry their final segments, and `entry` must use the same path spelling as
/// the loaded entry file: exemption uses exact path equality, not normalization. Returns one
/// `PKG001` diagnostic with issue `package_module_name_collision` for each later claimant, in input
/// order, always naming the first owner. An empty vector means no non-entry collisions were found.
/// No files or graph entries are changed.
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
