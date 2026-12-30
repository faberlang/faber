//! Derive logical package module identities and reject multiple claimants before graph insertion.
//!
//! Source loading in `analyze` supplies a source root, file path, optional frontmatter group,
//! and manifest template table. Naming returns ordered, sanitized segments; empty segments identify
//! the source-root module. Group metadata can override the path, but neither route guarantees
//! uniqueness. After loading the complete file set, `detect_module_name_collisions` checks every
//! identity, including the entry's, so inserting graph nodes cannot silently replace a source module.
//!
//! Paths are interpreted lexically after canonicalization when possible. This is naming, not file
//! discovery, import resolution, or containment validation. No files are accessed except by the
//! canonicalization probes; diagnostics are returned rather than emitted. The shared sanitizer also
//! serves import rendering; target assemblers remain responsible for keywords and output-filename
//! restrictions beyond these keys.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use radix_module::driver::FileFrontmatter;

/// Derive a module's ordered path segments without relying on its absolute location.
///
/// A frontmatter group with at least one nonempty dot-separated component overrides the file
/// path; each component is sanitized by `sanitize_rust_module_ident`. Otherwise a file under a
/// declared template base is named `[template alias, path relative to that base...]`; a file under
/// `source_root` uses its source-relative path. A file under neither root falls back to its
/// basename, never its absolute path. Non-UTF-8 components are decoded lossily. `main.fab` and
/// `mod.fab` name their containing module, other `.fab` stems name a child, and `.proba` stems gain
/// `_proba` to distinguish tests from product sources. These suffix rules are case-sensitive and
/// run before sanitization; unrecognized suffixes are kept as part of the final component.
///
/// An empty result denotes the source-root module. This does not prove uniqueness or keyword
/// validity; callers must check the resulting identities before inserting them into a package
/// graph. An empty or dots-only group falls back to the path, whereas a nonempty component made
/// only of punctuation is sanitized to a name rather than discarded. The group does not change
/// `file`.
pub fn module_segments_for_file(
    source_root: &Path,
    file: &Path,
    frontmatter: Option<&FileFrontmatter>,
    templates: &BTreeMap<String, PathBuf>,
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

    let file_key = canonical_or_normalized(file);
    if let Some((alias, base)) = matching_template_base(&file_key, templates) {
        let relative = file_key.strip_prefix(&base).unwrap_or(Path::new(""));
        let mut segments = vec![sanitize_rust_module_ident(&alias)];
        segments.extend(segments_from_relative(relative));
        return segments;
    }

    let source_key = canonical_or_normalized(source_root);
    if let Ok(relative) = file_key.strip_prefix(&source_key) {
        return segments_from_relative(relative);
    }

    // An undeclared external file still needs a stable module identity. Its leaf module name is
    // useful and location-independent; package-wide collision checking handles duplicate leaves.
    segments_from_relative(file.file_name().map_or(Path::new(""), Path::new))
}

/// Derive segments for a synthetic path without filesystem access.
pub(crate) fn module_segments_for_virtual_file(source_root: &Path, file: &Path) -> Vec<String> {
    let root = crate::paths::normalize_path(source_root);
    let path = crate::paths::normalize_path(file);
    let relative = path
        .strip_prefix(&root)
        .unwrap_or_else(|_| file.file_name().map_or(Path::new(""), Path::new));
    segments_from_relative(relative)
}

/// Select the most-specific canonical template base containing `file`. Ties are resolved by the
/// manifest map's alias order, making overlapping declarations deterministic.
fn matching_template_base(
    file: &Path,
    templates: &BTreeMap<String, PathBuf>,
) -> Option<(String, PathBuf)> {
    templates
        .iter()
        .filter_map(|(alias, base)| {
            let base = canonical_or_normalized(base);
            file.starts_with(&base).then(|| (alias.clone(), base))
        })
        .max_by(|(alias_a, base_a), (alias_b, base_b)| {
            base_a
                .components()
                .count()
                .cmp(&base_b.components().count())
                // max_by prefers Greater; reverse aliases so the first lexical alias wins.
                .then_with(|| alias_b.cmp(alias_a))
        })
}

/// Canonicalize existing package paths, retaining lexical behavior for synthetic/nonexistent paths.
fn canonical_or_normalized(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| crate::paths::normalize_path(path))
}

/// Apply source suffix rules to a relative path and sanitize each module component.
fn segments_from_relative(relative: &Path) -> Vec<String> {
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
/// Re-export of `radix_codegen_shared::sanitize_rust_module_ident`, which owns the policy:
/// replace non-ASCII-identifier scalars with underscores, trim edge underscores, use `m` for an
/// empty result, and prefix an initial digit with `m_`. Both producers must use the same
/// spelling. It neither escapes Rust keywords nor detects collisions, so a sanitized segment
/// alone is not a unique, target-valid module declaration.
pub use radix_codegen_shared::sanitize_rust_module_ident;

/// Diagnose repeated module identities, naming the first owner and every later claimant.
///
/// Graph keys use the segment vector rather than the source path. Both `main.fab` and `mod.fab`
/// at the source root claim the empty vector; `_twin.fab` and `twin_.fab` both sanitize to `twin`.
/// Without this check, inserting the second claimant could silently drop the first module's code.
/// The entry has no exemption, and a frontmatter override participates using its final segments.
///
/// `files` must already carry their final segments. Returns one
/// `PKG001` diagnostic with issue `package_module_name_collision` for each later claimant, in input
/// order, always naming the first owner. An empty vector means no collisions were found.
/// No files or graph entries are changed. Paths are used only for attribution: even repeating
/// the same path with the same segments is diagnosed, while disjoint segment vectors never collide
/// here. The package loader sorts files by path before this check; other callers choose their own
/// first owner through input order.
pub fn detect_module_name_collisions(
    files: &[super::PackageFile],
) -> Vec<radix_module::diagnostics::Diagnostic> {
    let mut owners: BTreeMap<&[String], &Path> = BTreeMap::new();
    let mut collisions = Vec::new();
    for file in files {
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
