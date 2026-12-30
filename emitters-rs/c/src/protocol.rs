//! External emitter plugin protocol: `capabilities` descriptor, structured JSON
//! refusals, and standard exit codes for `faber-emit-c`.

use crate::document::{DocumentError, EmitError};
use serde::Serialize;
use std::collections::BTreeMap;
use std::process::ExitCode;

/// Plugin protocol major version spoken by `faber-emit-c`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Canonical `+++ sexp hir` wire schema version expected by `radix-hir-fhir`.
pub const HIR_SCHEMA_VERSION: u32 = radix_hir_fhir::SCHEMA_VERSION;

/// Test-emission capability contract version advertised in `capabilities.test_emission`.
pub const TEST_EMISSION_VERSION: u32 = 1;

/// Target name advertised to `faber` plugin discovery.
pub const TARGET_NAME: &str = "c";

/// Standard plugin exit codes matching the external emitter protocol.
pub const EXIT_TARGET_REFUSAL: u8 = 2;
pub const EXIT_USAGE: u8 = 64;
pub const EXIT_DATA_ERROR: u8 = 65;
pub const EXIT_IO_ERROR: u8 = 66;
pub const EXIT_UNAVAILABLE: u8 = 69;
pub const EXIT_BUILD_ERROR: u8 = 70;

/// Output extension advertised for compiled binary artifacts on the host platform.
#[cfg(windows)]
pub const BUILD_BINARY_EXTENSION: &str = "exe";
/// Output extension advertised for compiled binary artifacts on the host platform.
#[cfg(not(windows))]
pub const BUILD_BINARY_EXTENSION: &str = "";

/// Explicit v1 test-emission capability advertising `--with-tests` as unsupported.
#[derive(Debug, Serialize)]
pub struct TestEmissionCapability {
    pub version: u32,
    pub supported: bool,
}

/// Versioned JSON capabilities descriptor printed by `faber-emit-c capabilities`.
#[derive(Debug, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct Capabilities {
    pub protocol_version: u32,
    pub target: &'static str,
    pub description: &'static str,
    pub output_extension: &'static str,
    pub supports_package: bool,
    pub supports_build: bool,
    pub distinct_build_verb: bool,
    pub library_output_extension: Option<&'static str>,
    pub supports_run: bool,
    pub host_float_widen: bool,
    pub input_tiers: Vec<&'static str>,
    pub schema_versions: BTreeMap<&'static str, u32>,
    pub test_emission: TestEmissionCapability,
}

/// Build the canonical capabilities payload for `faber-emit-c`.
pub fn capabilities() -> Capabilities {
    let mut schema_versions = BTreeMap::new();
    schema_versions.insert("hir", HIR_SCHEMA_VERSION);
    Capabilities {
        protocol_version: PROTOCOL_VERSION,
        target: TARGET_NAME,
        description: "C HIR emitter and builder plugin consuming +++ sexp hir",
        output_extension: BUILD_BINARY_EXTENSION,
        supports_package: true,
        supports_build: true,
        distinct_build_verb: true,
        library_output_extension: None,
        supports_run: false,
        host_float_widen: true,
        input_tiers: vec!["hir"],
        schema_versions,
        test_emission: TestEmissionCapability {
            version: TEST_EMISSION_VERSION,
            supported: false,
        },
    }
}

/// Serialize the capabilities descriptor as pretty JSON.
///
/// # Panics
///
/// Panics only if `serde_json` fails to serialize static primitive fields.
pub fn capabilities_json() -> String {
    serde_json::to_string_pretty(&capabilities()).expect("capabilities serialize cleanly")
}

/// Structured single-line JSON refusal emitted to stderr on error.
///
/// Uses `kind = "refusal"` so `faber`'s external plugin runner parses and renders
/// it through its diagnostic stream.
#[derive(Debug, Serialize)]
pub struct Refusal {
    pub kind: &'static str,
    pub category: String,
    pub issue: String,
    pub target: &'static str,
    pub shape: String,
    pub message: String,
}

impl Refusal {
    pub fn new(
        category: impl Into<String>,
        issue: impl Into<String>,
        shape: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind: "refusal",
            category: category.into(),
            issue: issue.into(),
            target: TARGET_NAME,
            shape: shape.into(),
            message: message.into(),
        }
    }

    pub fn usage(message: impl Into<String>) -> Self {
        Self::new("usage", "c_usage_error", "cli", message)
    }

    pub fn io(message: impl Into<String>) -> Self {
        Self::new("io", "c_io_error", "io", message)
    }

    pub fn build(
        issue: impl Into<String>,
        shape: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new("build", issue, shape, message)
    }

    pub fn from_emit_error(error: &EmitError) -> (Self, ExitCode) {
        match error {
            EmitError::Document(
                DocumentError::MissingSection(msg) | DocumentError::DuplicateSection(msg),
            ) => (
                Self::new("section", "c_section_error", "section", msg.clone()),
                ExitCode::from(EXIT_DATA_ERROR),
            ),
            EmitError::Document(DocumentError::Codec(msg)) => (
                Self::new("hir_codec", "c_hir_codec_error", "hir", msg.clone()),
                ExitCode::from(EXIT_DATA_ERROR),
            ),
            EmitError::Codegen(err) => {
                let issue = err
                    .args
                    .iter()
                    .find(|arg| arg.name == "issue")
                    .map_or_else(|| "c_emit_refused".to_owned(), |arg| arg.value.clone());
                let category = if issue.contains("not_yet") || issue.contains("unsupported") {
                    "not_yet"
                } else {
                    "target_refusal"
                };
                (
                    Self::new(category, issue.clone(), issue, err.message.clone()),
                    ExitCode::from(EXIT_TARGET_REFUSAL),
                )
            }
        }
    }

    /// Format as a single JSON line suitable for plugin stderr.
    ///
    /// # Panics
    ///
    /// Panics only if `serde_json` fails to serialize plain string fields.
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).expect("refusal serializes cleanly")
    }
}

/// Emit one structured refusal record on stderr.
pub fn write_refusal(refusal: &Refusal) {
    eprintln!("{}", refusal.to_json_line());
}
