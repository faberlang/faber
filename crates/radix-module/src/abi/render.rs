//! Text serialization of the selected host ABI payload.
//!
//! [`AbiPayload::current`] owns row selection; these renderers accept any borrowed payload and
//! return an owned string without writing files, invoking tools, or probing a runtime. JSON adds
//! a hash of the compact payload value, then pretty-prints it. Rust emits constants, aliases,
//! and a diagnostic lookup helper in payload vector order; it does not emit call signatures or
//! runtime struct definitions and does not compile its output.
//!
//! Default `serde_json` maps sort object keys; a dependency enabling `preserve_order` changes
//! that configuration. Array order is always the supplied order. Rust fields are interpolated
//! verbatim, so custom payloads must supply valid identifiers, type spellings, and strings safe
//! inside Rust literals and generated comments. No schema validation or escaping is added here.
//! Both renderers return serialization errors; all writes into the Rust `String` are infallible.

use crate::abi::{AbiPayload, fingerprint_hex};
use std::fmt::Write;

/// Render pretty JSON with a `fingerprint` field computed before that field is inserted.
///
/// The hash matches [`AbiPayload::fingerprint`] for the same payload and serializer
/// configuration. Vector order and empty sections are preserved; JSON string escaping is
/// handled by `serde_json`. The returned text has no appended newline. It is metadata, not
/// evidence that the named symbols are available in an installed runtime.
///
/// # Errors
///
/// Returns `serde_json::Error` if the payload cannot be serialized to JSON or
/// the pretty-print formatting fails.
pub fn render_json(payload: &AbiPayload) -> Result<String, serde_json::Error> {
    let mut value = serde_json::to_value(payload)?;
    // Hash before inserting the field so JSON and standalone fingerprints share one input.
    let canonical = serde_json::to_string(&value)?;
    let fingerprint = fingerprint_hex(canonical.as_bytes());
    if let serde_json::Value::Object(ref mut map) = value {
        map.insert("fingerprint".to_owned(), serde_json::Value::String(fingerprint));
    }
    serde_json::to_string_pretty(&value)
}

/// Render the payload as a runtime-facing Rust constants artifact.
///
/// Emits build metadata and a fingerprint in comments, an `ABI_VERSION` constant, symbols,
/// enum aliases and members, status codes, and diagnostic rows with a lookup helper. The helper
/// performs an exact, case-sensitive, first-match search and returns `None` for an unlisted
/// kind/carrier pair. Runtime struct layouts and host implementations are not generated.
///
/// The current payload supplies compiler-owned names and codes. For a custom payload, the
/// caller must supply valid, nonconflicting Rust identifiers, valid alias representations,
/// fitting integer codes, and strings containing no unescaped quotes, backslashes, or line
/// breaks. Metadata must also be safe in line comments. These conditions are not checked:
/// `Ok` means text generation succeeded, not that a Rust compiler accepted the artifact.
/// Sections retain input order even when empty, and the result ends with a newline.
///
/// # Errors
///
/// Returns `serde_json::Error` if the payload fingerprint cannot be computed;
/// the artifact text itself is built with infallible string writes.
pub fn render_rust(payload: &AbiPayload) -> Result<String, serde_json::Error> {
    let fingerprint = payload.fingerprint()?;
    let mut out = String::new();
    out.push_str("//! Generated host ABI constants — emitted by `radix abi --format rust`.\n");
    out.push_str("//!\n");
    out.push_str("//! Authority: the Radix compiler binary (`radix abi`). Do not edit by hand.\n");
    writeln!(
        out,
        "//! Compiler: {} {}; ABI version: {}; surface: {}.",
        payload.compiler.name, payload.compiler.version, payload.abi_version, payload.surface,
    )
    .ok();
    writeln!(out, "//! Fingerprint: {fingerprint}.").ok();
    out.push_str("//!\n");
    out.push_str("//! This artifact is a constants view of the Radix-owned contract. The runtime\n");
    out.push_str("//! (public `faber` crate) keeps its own C struct implementations (FaberRtSliceV1,\n");
    out.push_str("//! FaberRtStatusV1, ...); only the symbol names, enum codes, layout spellings,\n");
    out.push_str("//! status codes, and diagnostic rows are generated here.\n\n");

    write!(out, "pub const ABI_VERSION: u32 = {};\n\n", payload.abi_version).ok();

    out.push_str("// --- Host ABI symbols ---\n");
    for row in &payload.symbols {
        writeln!(out, "pub const {}: &str = \"{}\";", row.name, row.value).ok();
    }
    out.push('\n');

    for family in &payload.enums {
        writeln!(out, "// --- {} ---", family.family).ok();
        writeln!(out, "pub type {} = {};", family.type_alias, family.repr).ok();
        for row in &family.rows {
            writeln!(out, "pub const {}: {} = {};", row.name, family.type_alias, row.value).ok();
        }
        out.push('\n');
    }

    out.push_str("// --- Status codes (runtime wraps these in FaberRtStatusV1) ---\n");
    for row in &payload.statuses {
        writeln!(out, "pub const {}: i32 = {};", row.name, row.value).ok();
    }
    out.push('\n');

    out.push_str("// --- Diagnostic symbols ---\n");
    out.push_str("pub const DIAGNOSTIC_SYMBOLS_V1: &[(&str, &str, &str)] = &[\n");
    for row in &payload.diagnostics {
        writeln!(out, "    (\"{}\", \"{}\", \"{}\"),", row.kind, row.carrier, row.symbol).ok();
    }
    out.push_str("];\n\n");
    out.push_str("pub fn diagnostic_symbol_v1(kind: &str, carrier: &str) -> Option<&'static str> {\n");
    out.push_str("    DIAGNOSTIC_SYMBOLS_V1\n");
    out.push_str("        .iter()\n");
    out.push_str("        .find(|(candidate_kind, candidate_carrier, _)| {\n");
    out.push_str("            *candidate_kind == kind && *candidate_carrier == carrier\n");
    out.push_str("        })\n");
    out.push_str("        .map(|(_, _, symbol)| *symbol)\n");
    out.push_str("}\n");

    Ok(out)
}
