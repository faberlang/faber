//! Structured introspection over compiler-owned host ABI names and codes.
//!
//! [`AbiPayload::current`] copies selected static rows from [`host_abi`] into owned vectors;
//! the strings remain borrowed static data. This module owns selection, payload metadata, and
//! fingerprinting, while `render` owns JSON and Rust text generation. The underlying declarations
//! and their wire-code contracts live in `radix_abi`, not in generated output.
//!
//! Construction preserves table order and places ordinary symbols before gradient-storage symbols.
//! The five enum families are selected explicitly; a payload is neither a complete inventory of
//! every re-export nor a capability probe. Its public fields can be replaced by callers, and no
//! constructor or renderer checks uniqueness, Rust syntax, or host compatibility for custom rows.
//!
//! Fingerprints hash the compact JSON value before the renderer adds a fingerprint field. Object
//! order follows the linked `serde_json` map configuration, and vector order remains significant.
//! Construction and rendering allocate data but perform no I/O, launch no processes, and emit no
//! diagnostics. Serialization failures are returned as `serde_json::Error`; the selected scalar
//! and string fields have no expected serialization failure. Companion tests in `mod_test.rs`
//! pin row selection and rendered text, not host execution or generated-source compilation.

/// Compiler-owned host-contract declarations, re-exported from `radix_abi`.
pub mod host_abi;
mod render;

/// Serialize the payload to JSON or generate a Rust constants view without writing files.
pub use render::{render_json, render_rust};

use handroll::FxHasher;
use serde::Serialize;
use std::hash::{Hash, Hasher};

/// Fixed compiler identity placed in ABI introspection metadata.
///
/// This is the literal `"radix"`, not a discovered executable name, host triple, package name,
/// or locale-dependent spelling. Embedding this library does not change it.
pub const COMPILER_NAME: &str = "radix";

/// This crate's version at build time (`CARGO_PKG_VERSION`), not the ABI surface version.
///
/// ABI identity is carried separately by [`AbiPayload::abi_version`]; the
/// compiler version and the ABI version move independently.
pub const COMPILER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Build identity included in serialization and therefore in the content fingerprint.
///
/// [`AbiPayload::current`] supplies the constants above. A hand-built payload may use other
/// static strings; rendering neither validates nor resolves them against an installed compiler.
#[derive(Serialize, Debug)]
pub struct CompilerMeta {
    /// Reported compiler name; the current payload uses `COMPILER_NAME`, not an executable probe.
    pub name: &'static str,
    /// Reported crate version; the current payload uses `COMPILER_VERSION`, not the ABI version.
    pub version: &'static str,
}

/// Named link-symbol row, such as `SYMBOL_INIT = "__faber_rt_v1_init"`.
///
/// `name` is the Rust constant name and `value` the exact, case-sensitive link spelling. Most
/// rows name imported host operations, but the program entry row names an export defined by
/// the generated program. Consumers must follow each operation's import/export direction;
/// the row alone carries no signature. The length of [`AbiPayload::symbols`] is the row count,
/// with no sentinel row.
#[derive(Serialize, Debug)]
pub struct NamedStr {
    /// Rust constant name of the row.
    pub name: &'static str,
    /// Exact link-name spelling the compiler emits.
    pub value: &'static str,
}

/// Named `u32` enum-code row.
///
/// `name` is the Rust constant name and `value` its wire code. Zero has no
/// blanket meaning: each family defines its own codes, and some families
/// deliberately use no zero code.
#[derive(Serialize, Debug)]
pub struct NamedU32 {
    /// Rust constant name of the row.
    pub name: &'static str,
    /// Wire code the compiler emits for this member.
    pub value: u32,
}

/// Named `i32` status-code row.
///
/// Statuses are returned by host calls in the runtime's own status carrier;
/// this row carries only the code, never the payload that follows it. The current table uses
/// zero for success and nonzero codes for failure classes; these are neither process exit
/// statuses nor terminating-trap selectors. Unknown codes have no meaning assigned here.
#[derive(Serialize, Debug)]
pub struct NamedI32 {
    /// Rust constant name of the row.
    pub name: &'static str,
    /// Status code the host returns.
    pub value: i32,
}

/// One ABI enum family (type alias, representation, and member rows).
///
/// The current payload uses `u8` for the field-policy alias and `u32` for the other families.
/// Row values are carried as `u32` either way, so a `u8` family must only declare fitting codes.
/// Renderers do not enforce that bound or validate `type_alias`/`repr` as Rust syntax.
#[derive(Serialize, Debug)]
pub struct EnumFamily {
    /// Render family key, e.g. `"value_kind"`.
    pub family: &'static str,
    /// Rust type alias name emitted alongside the constants.
    pub type_alias: &'static str,
    /// Underlying integer representation, e.g. `"u32"`.
    pub repr: &'static str,
    /// Member rows in declaration order, which contributes to the fingerprint.
    /// An empty vector emits the alias but no member constants; no sentinel is needed.
    pub rows: Vec<NamedU32>,
}

/// Diagnostic carrier symbol row: a `(kind, carrier)` pair and the runtime
/// symbol that renders it.
///
/// `kind` and `carrier` are the exact internal spellings (for example
/// `"nota"`/`"i64"`); lookup is case-sensitive with no wildcard row, so an
/// unlisted pair simply has no mapping.
#[derive(Serialize, Debug)]
pub struct DiagnosticRow {
    /// Diagnostic kind, e.g. `"nota"`.
    pub kind: &'static str,
    /// Carrier spelling, e.g. `"i64"` or `"double"`.
    pub carrier: &'static str,
    /// Exact link name of the runtime diagnostic entry point.
    pub symbol: &'static str,
}

/// Renderable host-contract metadata, normally assembled for the current compiler build.
///
/// [`AbiPayload::current`] preserves declaration order within each selected table. Public fields
/// also permit custom payloads: renderers preserve their vector order and accept empty sections
/// without a sentinel. Callers supplying custom rows must maintain unique Rust identifiers,
/// representable codes, and text safe for the chosen renderer; this is not a validated schema.
///
/// The fingerprint covers every serialized field, including compiler metadata, but is not itself
/// stored here. This avoids hashing an embedded fingerprint and lets both renderers use the same
/// [`AbiPayload::fingerprint`] calculation.
#[derive(Serialize, Debug)]
pub struct AbiPayload {
    /// Compiler name and version block.
    pub compiler: CompilerMeta,
    /// Version of the host contract named by `surface`, independent of the
    /// compiler version.
    pub abi_version: u32,
    /// Stable surface label (for example `"faber-rt-v1"`); not a library
    /// filename or target name.
    pub surface: &'static str,
    /// Link-symbol rows: the ordinary table (including the program entry export) followed
    /// by the gradient-storage symbol rows in the current payload.
    pub symbols: Vec<NamedStr>,
    /// Enum-code families in payload order: value kinds, ad route value kinds, instant precision,
    /// array range mode, array option mode, and field policies in the current payload.
    pub enums: Vec<EnumFamily>,
    /// Status codes the runtime returns to compiled programs.
    pub statuses: Vec<NamedI32>,
    /// Diagnostic kind/carrier/symbol rows.
    pub diagnostics: Vec<DiagnosticRow>,
}

impl AbiPayload {
    /// Build the ABI payload for the current Radix build.
    ///
    /// Selection is explicit and exhaustive over the reported surface: ordinary symbol rows
    /// followed by gradient-storage symbols, six enum families, every status code, and every
    /// diagnostic row. This is not every leaf export: type tags, value classes, gradient
    /// discriminators, and trap kinds are deliberately omitted, so this payload is not a complete
    /// inventory of the leaf surface.
    ///
    /// The result is freshly allocated each call; nothing is cached or
    /// observed from the environment.
    #[must_use]
    pub fn current() -> AbiPayload {
        AbiPayload {
            compiler: CompilerMeta { name: COMPILER_NAME, version: COMPILER_VERSION },
            abi_version: host_abi::ABI_VERSION,
            surface: host_abi::ABI_SURFACE_NAME,
            symbols: {
                let mut s = named_str_rows(host_abi::SYMBOL_ROWS);
                s.extend(named_str_rows(host_abi::GRADIENT_SYMBOL_ROWS));
                s
            },
            enums: vec![
                enum_family("value_kind", "FaberRtValueKindV1", "u32", host_abi::VALUE_KIND_ROWS),
                enum_family("ad_value_kind", "FaberRtAdValueKindV1", "i32", host_abi::AD_VALUE_KIND_ROWS),
                enum_family(
                    "instans_precision",
                    "FaberRtInstansPrecisionV1",
                    "u32",
                    host_abi::INSTANS_PRECISION_ROWS,
                ),
                enum_family(
                    "array_range_mode",
                    "FaberRtArrayRangeModeV1",
                    "u32",
                    host_abi::ARRAY_RANGE_MODE_ROWS,
                ),
                enum_family(
                    "array_option_mode",
                    "FaberRtArrayOptionModeV1",
                    "u32",
                    host_abi::ARRAY_OPTION_MODE_ROWS,
                ),
                enum_family(
                    "genus_field_policy",
                    "FaberRtGenusFieldPolicyV1",
                    "u8",
                    host_abi::GENUS_FIELD_POLICY_ROWS,
                ),
            ],
            statuses: host_abi::STATUS_CODES
                .iter()
                .map(|(name, value)| NamedI32 { name, value: *value })
                .collect(),
            diagnostics: host_abi::DIAGNOSTIC_SYMBOLS_V1
                .iter()
                .map(|(kind, carrier, symbol)| DiagnosticRow { kind, carrier, symbol })
                .collect(),
        }
    }

    /// Return a 64-bit content hash as exactly 16 lowercase hexadecimal digits.
    ///
    /// Hashes the compact JSON representation of `serde_json::Value`, including metadata and
    /// vector order, with `FxHasher`. Object keys are sorted with `serde_json`'s default map;
    /// enabling its `preserve_order` feature changes that assumption. Pretty-print whitespace
    /// and the JSON renderer's added fingerprint field are not part of the hash input.
    ///
    /// Equal payloads yield equal fingerprints under the same serializer and hasher
    /// configuration. This is non-cryptographic drift evidence, not collision-free identity,
    /// ABI compatibility validation, or a guaranteed cross-platform wire digest.
    ///
    /// # Errors
    ///
    /// Returns `serde_json::Error` if the payload cannot be serialized to JSON.
    pub fn fingerprint(&self) -> Result<String, serde_json::Error> {
        let value = serde_json::to_value(self)?;
        let canonical = serde_json::to_string(&value)?;
        Ok(fingerprint_hex(canonical.as_bytes()))
    }
}

/// Copy a leaf `(name, value)` string table into payload rows, preserving
/// declaration order.
fn named_str_rows(rows: &[(&'static str, &'static str)]) -> Vec<NamedStr> {
    rows.iter()
        .map(|(name, value)| NamedStr { name, value })
        .collect()
}

/// Build one enum family from a leaf `(name, code)` table, preserving
/// declaration order.
fn enum_family(
    family: &'static str,
    type_alias: &'static str,
    repr: &'static str,
    rows: &[(&'static str, u32)],
) -> EnumFamily {
    EnumFamily {
        family,
        type_alias,
        repr,
        rows: rows
            .iter()
            .map(|(name, value)| NamedU32 { name, value: *value })
            .collect(),
    }
}

/// Hex content fingerprint over raw bytes using `FxHash`.
///
/// Returns the 64-bit hash as exactly 16 lowercase hex digits. Shared by
/// [`AbiPayload::fingerprint`] and the JSON renderer so a payload's embedded
/// fingerprint and its standalone fingerprint are the same value. Not
/// cryptographic: use it to notice change, never to defend against collisions
/// crafted on purpose.
pub(crate) fn fingerprint_hex(bytes: &[u8]) -> String {
    let mut hasher = FxHasher::default();
    bytes.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;
