//! Renderable view over the compiler-owned host ABI contract.
//!
//! This module assembles the structured payload from the row tables in
//! [`host_abi`] (a re-export of the `radix-abi` leaf) and owns the payload
//! shape, row selection, the deterministic content fingerprint, and the render
//! dispatch used by the developer `radix abi` command. The command wiring and
//! exit-status handling live in `radix-cli`; the individual contract constants
//! and their per-symbol contracts live in `radix-abi`.
//!
//! Authority model: the compiler binary is the ABI authority.
//! `AbiPayload::current` captures the surface this build emits, and renderers
//! turn that payload into canonical JSON or a runtime-facing Rust constants
//! artifact. The pipeline never reads a generated runtime artifact back as an
//! input; consistency between the payload and the leaf tables is pinned by the
//! tests in `mod_test.rs`.
//!
//! Nothing here reads files, launches processes, or mutates shared state:
//! payload construction and fingerprinting are pure functions over static
//! rows. Rendering surfaces failure only through `serde_json` errors — the
//! payload is statically shaped, so a serialization failure is not an expected
//! outcome, only a typed one.

pub mod host_abi;
mod render;

pub use render::{render_json, render_rust};

use handroll::FxHasher;
use serde::Serialize;
use std::hash::{Hash, Hasher};

/// Compiler name reported by `radix abi`.
///
/// Fixed to the developer binary's name; it is not the host triple, the
/// package name, or a locale-dependent spelling.
pub const COMPILER_NAME: &str = "radix";

/// Compiler version reported by `radix abi`: this crate's version at build
/// time (`CARGO_PKG_VERSION`), not the ABI surface version.
///
/// ABI identity is carried separately by [`AbiPayload::abi_version`]; the
/// compiler version and the ABI version move independently.
pub const COMPILER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Compiler and version metadata block.
#[derive(Serialize, Debug)]
pub struct CompilerMeta {
    /// Compiler binary name (`COMPILER_NAME`).
    pub name: &'static str,
    /// Compiler crate version (`CARGO_PKG_VERSION`).
    pub version: &'static str,
}

/// Named string constant row: a host-call link name such as
/// `SYMBOL_INIT = "__faber_rt_v1_init"`.
///
/// `name` is the Rust constant name and `value` the exact, case-sensitive link
/// name a target must import verbatim. Rows are static: the slice length in
/// [`AbiPayload::symbols`] is the row count, with no sentinel row.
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
/// this row carries only the code, never the payload that follows it.
#[derive(Serialize, Debug)]
pub struct NamedI32 {
    /// Rust constant name of the row.
    pub name: &'static str,
    /// Status code the host returns.
    pub value: i32,
}

/// One ABI enum family (type alias, representation, and member rows).
///
/// `repr` names the artifact's alias type (`u8` for the field-policy family,
/// `u32` elsewhere); the row values are carried as `u32` either way, so a
/// `u8` family must only declare codes that fit its representation.
#[derive(Serialize, Debug)]
pub struct EnumFamily {
    /// Render family key, e.g. `"value_kind"`.
    pub family: &'static str,
    /// Rust type alias name emitted alongside the constants.
    pub type_alias: &'static str,
    /// Underlying integer representation, e.g. `"u32"`.
    pub repr: &'static str,
    /// Member rows in declaration order — the order the leaf table declares
    /// them, which the fingerprint depends on. Append rows; do not reorder.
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

/// Canonical ABI payload emitted by this Radix build.
///
/// Built by [`AbiPayload::current`] and serialized by the `radix abi`
/// renderers. Row order inside every vector is the leaf table's declaration
/// order; the fingerprint is computed over that exact content (see
/// [`AbiPayload::fingerprint`]) and is intentionally not a field of the
/// struct so it cannot contribute to its own hash.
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
    /// Host-call symbol rows: the ordinary symbol table followed by the
    /// gradient-storage symbol rows.
    pub symbols: Vec<NamedStr>,
    /// Enum-code families in payload order (value kinds, precision selectors,
    /// array modes, field policies).
    pub enums: Vec<EnumFamily>,
    /// Status codes the runtime returns to compiled programs.
    pub statuses: Vec<NamedI32>,
    /// Diagnostic kind/carrier/symbol rows.
    pub diagnostics: Vec<DiagnosticRow>,
}

impl AbiPayload {
    /// Build the ABI payload for the current Radix build.
    ///
    /// Selection is explicit and exhaustive over the reported surface: the
    /// ordinary symbol rows followed by the gradient-storage rows, the five
    /// enum families named below, every status code, and every diagnostic
    /// row. Not every export of the leaf is in the payload — type tags, valor
    /// classes, gradient discriminators, and trap kinds are deliberately not
    /// reported here, so a payload section cannot be treated as the complete
    /// leaf surface.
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

    /// Deterministic content fingerprint over the canonical payload bytes.
    ///
    /// Non-cryptographic content hash (`FxHash`) of the canonical JSON
    /// serialization (sorted object keys). Stable across runs for an unchanged
    /// payload; meant for drift detection, bug reports, and runtime pairing —
    /// not for security. Two payloads that differ in any reported row, code,
    /// or metadata field produce different fingerprints.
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
