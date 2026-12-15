//! Shared TOML schema for the file named by `[target.<name>].bindings`.
//!
//! The package manifest selects the target and binding-file path; this format
//! carries no target tag of its own. Decoding produces ordered route maps and
//! optional shim metadata, rejecting unknown fields in the manifest and its rows.
//! Missing maps are empty; no shim is required. Keys and target spellings remain
//! author-owned strings, not interned symbols or resolved definition identities.
//!
//! Parsing does not check route existence, nonempty symbols, or path containment.
//! `binding` loads spellings or verifies them against analyzed declarations;
//! `library_link` resolves the package-level Rust shim for linked library crates.
//! Product emission can also consume per-stem shim overrides. Each consumer owns
//! its target-specific interpretation and validation after this schema boundary.
//!
//! The text parser has no effects. The file reader performs UTF-8 filesystem
//! I/O and converts read/schema failures into diagnostics without printing.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use radix::module::diagnostics::Diagnostic;
use serde::Deserialize;

/// Decoded binding metadata, before semantic or filesystem validation.
///
/// Ordered maps make downstream rendering deterministic. Duplicate TOML keys
/// and unknown fields are parse errors; empty symbols and arbitrary routes are not.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BindingManifest {
    /// Declared function route (`provider:module.name`) to its target binding.
    /// Nested module segments use `/`; parsing treats the whole key as opaque.
    /// No rows means no function spellings, not a request for inferred bindings.
    #[serde(default)]
    pub(crate) functions: BTreeMap<String, FunctionBinding>,

    /// Declared type route (`provider:module.Name`) to its opaque target
    /// spelling.
    #[serde(default)]
    pub(crate) types: BTreeMap<String, TypeBinding>,

    /// Declared annotation-contract route (`provider:module.Name`) to its
    /// opaque target spelling, such as WGSL stage words or I/O attributes.
    /// Decoding does not establish that the route names an annotation contract.
    #[serde(default)]
    pub(crate) annotations: BTreeMap<String, TypeBinding>,

    /// Package-level runtime shim; `None` means the table was omitted.
    /// Parsing alone does not establish that its file exists.
    #[serde(default)]
    pub(crate) shim: Option<ShimBinding>,

    /// Per-stem shim overrides (`[shims.<stem>]`) for packages hosting more
    /// than one binding module. An empty map declares no overrides.
    /// Product emission may select one instead of the package-level shim;
    /// `binding` and Rust `library_link` currently consult only `shim`.
    /// Neither stem validity nor override precedence is enforced by decoding.
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) shims: BTreeMap<String, ShimBinding>,
}

/// One function binding: the target symbol plus optional contract notes.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FunctionBinding {
    /// Target callable spelling, passed unchanged to the target's probe renderer.
    /// Presence is required by the schema; nonemptiness is checked by verification.
    pub(crate) symbol: String,

    /// Author-owned opener-argument note; `None` means no note was supplied.
    /// Retained as metadata, not interpreted as an ABI type by verification.
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) opener: Option<String>,

    /// Author-owned result note; `None` means no note was supplied.
    /// Probe signatures come from analyzed source, not this text.
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) result: Option<String>,
}

/// One type binding: the opaque target spelling of a declared Faber type.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TypeBinding {
    /// Target type or annotation spelling, preserved without syntax validation.
    /// Verification rejects whitespace-only values; parsing accepts them.
    pub(crate) symbol: String,
}

/// A runtime shim source path, intended to be relative to the package root.
///
/// Deserialization accepts any string, including empty or escaping paths; this
/// type alone does not establish that it is safe to join or include as source.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ShimBinding {
    /// Source path interpreted relative to the package root, not the binding file.
    /// Containment and existence must be checked by the consumer before use.
    pub(crate) path: String,
}

/// Decode in-memory TOML without reading files or validating referenced routes.
///
/// Empty text yields empty maps and no shim; required row fields such as
/// `symbol` must be supplied whenever their row is present.
///
/// # Errors
///
/// Returns the TOML decoding error for malformed text, missing required row
/// fields, duplicate keys, unknown fields, or values of the wrong type.
pub(crate) fn parse_binding_manifest(source: &str) -> Result<BindingManifest, toml::de::Error> {
    toml::from_str::<BindingManifest>(source)
}

/// Read a UTF-8 binding manifest using the same schema as the text parser.
///
/// The caller must resolve any untrusted package-relative path before this call;
/// this reader accepts `path` as given. It neither prints diagnostics nor exits.
///
/// # Errors
///
/// Returns a one-element diagnostic vector: an I/O diagnostic for read/UTF-8
/// failure, or `invalid_binding_manifest` with the file path for a schema error.
pub(crate) fn read_binding_manifest(path: &Path) -> Result<BindingManifest, Vec<Diagnostic>> {
    let source = fs::read_to_string(path).map_err(|err| vec![Diagnostic::io_error(path, &err)])?;
    parse_binding_manifest(&source).map_err(|err| {
        vec![
            crate::package_diagnostic_error(format!("invalid binding manifest: {err}"))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_binding_manifest"),
        ]
    })
}
