//! Shared stem derivation for emitted library files and ESM import specifiers,
//! plus target-neutral library identity parsing and generated-Rust path helpers.
//!
//! A provider/module string becomes one dash-joined stem; the relative-import
//! helper wraps that stem with `./` and `.js`. Callers naming files and imports
//! must use the same mapping. The Rust path helpers derive generated-Rust
//! module, item, and re-export paths strictly from target-neutral
//! [`LibraryIdentity`] / [`LibraryItem`] provenance and the shared
//! [`sanitize_rust_module_ident`] policy. None of these pure functions discover
//! libraries, read files, escape arbitrary path text, or diagnose collisions.
//!
//! Only the explicit exclusions below return `None`. Inputs are expected to be
//! validated library specifiers: passing this filter does not prove path safety
//! or uniqueness. Resolution and output-file writing belong to the caller.

use std::collections::BTreeMap;

use radix_hir::{LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider};

use crate::ident::sanitize_rust_module_ident;

/// Borrow the module path after a recognized standard-library prefix
/// (`norma:` or `faber:`), returning `None` for any other specifier, an empty
/// module path, or a module path containing `:`.
///
/// The original specifier is never rewritten here so callers keep authored
/// paths and bindings intact for diagnostics and emitted messages.
#[must_use]
pub fn strip_stdlib_module_prefix(path: &str) -> Option<&str> {
    path.strip_prefix("norma:")
        .or_else(|| path.strip_prefix("faber:"))
        .filter(|module| !module.is_empty() && !module.contains(':'))
}

/// Whether `path` names `module` under either recognized standard-library
/// prefix (`norma:<module>` or `faber:<module>`).
#[must_use]
pub fn is_stdlib_module(path: &str, module: &str) -> bool {
    strip_stdlib_module_prefix(path) == Some(module)
}

/// Derive a dash-joined stem from a validated provider/module specifier.
///
/// For example, `tela:dom` becomes `tela-dom`, and `triga:graph/object` becomes
/// `triga-graph-object`. Returns `None` for no colon, an empty side, provider
/// `norma`, or a module containing `:` or `*`. Other characters are preserved
/// except module slashes, which become dashes. This mapping is not injective
/// and does not sanitize untrusted filesystem paths.
#[must_use]
pub fn library_module_dash_name(path: &str) -> Option<String> {
    let (provider, module) = path.split_once(':')?;
    if provider.is_empty()
        || module.is_empty()
        || module.contains(':')
        || module.contains('*')
        || provider == "norma"
    {
        return None;
    }
    Some(format!("{provider}-{}", module.replace('/', "-")))
}

/// Wrap [`library_module_dash_name`] as a relative `.js` ESM specifier.
///
/// `tela:dom` becomes `./tela-dom.js`; `None` has exactly the stem helper's
/// meaning. No file is created and no check of its existence is performed.
#[must_use]
pub fn library_specifier_to_relative(path: &str) -> Option<String> {
    library_module_dash_name(path).map(|stem| format!("./{stem}.js"))
}

/// Whether `segment` is a valid owner or package segment in a scoped provider.
///
/// Accepts nonempty ASCII alphanumerics, `_`, `-`, and `.`, rejecting `.`, `..`,
/// or any `..` substring to prevent path traversal.
#[must_use]
pub fn is_valid_scoped_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains("..")
        && segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

/// Parse a scoped library provider (`@<owner>/<pkg>`) into `(owner, pkg)`.
#[must_use]
pub fn parse_scoped_provider(provider: &str) -> Option<(&str, &str)> {
    let rest = provider.strip_prefix('@')?;
    let (owner, pkg) = rest.split_once('/')?;
    if pkg.contains('/') {
        return None;
    }
    (is_valid_scoped_segment(owner) && is_valid_scoped_segment(pkg)).then_some((owner, pkg))
}

/// Deterministic, injective identifier segment for a scoped library package (`@<owner>/<pkg>`).
///
/// Returns `None` for unscoped providers (`norma` and legacy flat checkouts). Escapes `_`, `-`,
/// and `.` losslessly so distinct scopes (such as `@foo/util` vs `@bar/util` or `@a-b/c` vs
/// `@a_b/c`) never collide and never emit raw `@` or `/`.
#[must_use]
pub fn scoped_package_module_segment(package: &str) -> Option<String> {
    let (owner, pkg) = parse_scoped_provider(package)?;
    let mut out = String::from("__pkg_");
    encode_scoped_ident_part(owner, &mut out);
    out.push_str("_s_");
    encode_scoped_ident_part(pkg, &mut out);
    Some(out)
}

/// Losslessly encode an owner or package segment into `[A-Za-z0-9_]`.
fn encode_scoped_ident_part(part: &str, out: &mut String) {
    for ch in part.chars() {
        match ch {
            '_' => out.push_str("_u"),
            '-' => out.push_str("_h"),
            '.' => out.push_str("_d"),
            other => out.push(other),
        }
    }
}

/// Borrow the package/provider spelling carried by a target-neutral [`LibraryIdentity`].
fn library_identity_package(identity: &LibraryIdentity) -> &str {
    match &identity.provider {
        LibraryProvider::Builtin(package) | LibraryProvider::Package(package) => package.as_str(),
    }
}

/// Ordered module segments for a package name and raw module path.
///
/// Scoped packages (`@<owner>/<pkg>`) receive a deterministic, injective sanitized
/// package prefix (`__pkg_...`) so distinct packages exporting the same module
/// name never collide in generated module trees. Unscoped providers retain their
/// raw `module_path`.
#[must_use]
pub fn library_package_module_segments(package: &str, module_path: &[String]) -> Vec<String> {
    if let Some(prefix) = scoped_package_module_segment(package) {
        let mut segments = Vec::with_capacity(module_path.len() + 1);
        segments.push(prefix);
        segments.extend(module_path.iter().cloned());
        segments
    } else {
        module_path.to_vec()
    }
}

/// Ordered module segments for an inlined library [`LibraryIdentity`].
///
/// Matches [`library_package_module_segments`] using only target-neutral
/// provenance fields so downstream consumers never need the resolver struct.
#[must_use]
pub fn library_identity_module_segments(identity: &LibraryIdentity) -> Vec<String> {
    library_package_module_segments(library_identity_package(identity), &identity.module_path)
}

/// Parse a target-neutral `<package>:<segment>/<segment>` re-export identity.
///
/// Returns `None` for empty packages, missing or repeated `:` separators
/// (including Rust `::` paths), or empty path segments.
#[must_use]
pub fn parse_library_reexport_identity(target: &str) -> Option<LibraryIdentity> {
    let (package, module_part) = target.split_once(':')?;
    if package.is_empty() || module_part.contains(':') {
        return None;
    }
    let module_path = if module_part.is_empty() {
        Vec::new()
    } else {
        let segments: Vec<String> = module_part.split('/').map(str::to_owned).collect();
        if segments.iter().any(String::is_empty) {
            return None;
        }
        segments
    };
    let provider = if package == "norma" {
        LibraryProvider::Builtin(package.to_owned())
    } else {
        LibraryProvider::Package(package.to_owned())
    };
    Some(LibraryIdentity {
        provider,
        module_path,
    })
}

/// Derive a generated-Rust module path strictly from target-neutral library identity.
///
/// Uses `linked_crate` (sanitized) when provided, otherwise `crate` with scoped
/// package prefixes from [`library_identity_module_segments`].
#[must_use]
pub fn rust_library_module_path(identity: &LibraryIdentity, linked_crate: Option<&str>) -> String {
    let mut path = match linked_crate {
        Some(crate_name) => sanitize_rust_module_ident(crate_name),
        None => String::from("crate"),
    };
    let segments = if linked_crate.is_some() {
        identity.module_path.clone()
    } else {
        library_identity_module_segments(identity)
    };
    for segment in &segments {
        path.push_str("::");
        path.push_str(&sanitize_rust_module_ident(segment));
    }
    path
}

/// Derive a generated-Rust item path strictly from a target-neutral [`LibraryItem`].
///
/// Only functions carry a generated call path today; type-like items return
/// `None` and keep declaration-local handling.
#[must_use]
pub fn rust_library_item_path(item: &LibraryItem, linked_crate: Option<&str>) -> Option<String> {
    if item.kind != LibraryItemKind::Function {
        return None;
    }
    let mut path = rust_library_module_path(&item.identity, linked_crate);
    path.push_str("::");
    path.push_str(&item.exported_name);
    Some(path)
}

/// Derive a generated-Rust namespace path from a neutral `reexports` entry.
///
/// Returns `None` when `target` is not a valid target-neutral
/// `<package>:<segment>/<segment>` identity.
#[must_use]
pub fn rust_library_reexport_path(
    target: &str,
    linked_library_crates: Option<&BTreeMap<String, String>>,
) -> Option<String> {
    let identity = parse_library_reexport_identity(target)?;
    let package = library_identity_package(&identity);
    let linked_crate = linked_library_crates
        .and_then(|map| map.get(package))
        .map(String::as_str);
    Some(rust_library_module_path(&identity, linked_crate))
}

#[cfg(test)]
#[path = "library_module_test.rs"]
mod tests;
