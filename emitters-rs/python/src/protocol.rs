//! External emitter plugin protocol: `capabilities` descriptor, structured JSON
//! refusals, and standard exit codes for `faber-emit-python`.

use crate::document::DocumentError;
use serde::Serialize;
use std::collections::BTreeMap;
use std::process::ExitCode;

/// Plugin protocol major version spoken by `faber-emit-python`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Canonical `+++ sexp hir` wire schema version expected by `radix-hir-fhir`.
pub const HIR_SCHEMA_VERSION: u32 = radix_hir_fhir::SCHEMA_VERSION;

/// Target name advertised to `faber` plugin discovery.
pub const TARGET_NAME: &str = "python";

/// Output extension advertised for Python source artifacts.
pub const OUTPUT_EXTENSION: &str = "py";

/// Standard plugin exit codes matching the external emitter protocol.
pub const EXIT_TARGET_REFUSAL: u8 = 2;
pub const EXIT_USAGE: u8 = 64;
pub const EXIT_DATA_ERROR: u8 = 65;
pub const EXIT_IO_ERROR: u8 = 66;
pub const EXIT_UNAVAILABLE: u8 = 69;
pub const EXIT_BUILD_ERROR: u8 = 70;

/// Versioned JSON capabilities descriptor printed by `faber-emit-python capabilities`.
#[derive(Debug, Serialize)]
pub struct Capabilities {
    pub protocol_version: u32,
    pub target: &'static str,
    pub description: &'static str,
    pub output_extension: &'static str,
    pub supports_package: bool,
    pub supports_build: bool,
    pub package_files_v1: bool,
    pub distinct_build_verb: bool,
    pub library_output_extension: Option<&'static str>,
    pub supports_run: bool,
    pub host_float_widen: bool,
    pub input_tiers: Vec<&'static str>,
    pub schema_versions: BTreeMap<&'static str, u32>,
}

/// Build the canonical capabilities payload for `faber-emit-python`.
pub fn capabilities() -> Capabilities {
    let mut schema_versions = BTreeMap::new();
    schema_versions.insert("hir", HIR_SCHEMA_VERSION);
    Capabilities {
        protocol_version: PROTOCOL_VERSION,
        target: TARGET_NAME,
        description: "Python HIR emitter and package builder plugin consuming +++ sexp hir",
        output_extension: OUTPUT_EXTENSION,
        supports_package: true,
        supports_build: true,
        package_files_v1: true,
        distinct_build_verb: true,
        library_output_extension: None,
        supports_run: false,
        host_float_widen: true,
        input_tiers: vec!["hir"],
        schema_versions,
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
#[derive(Debug, Serialize)]
pub struct Refusal {
    pub kind: &'static str,
    pub category: String,
    pub issue: String,
    pub target: &'static str,
    pub shape: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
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
            file: None,
        }
    }

    pub fn with_file(mut self, file: impl Into<String>) -> Self {
        self.file = Some(file.into());
        self
    }

    pub fn not_yet(message: impl Into<String>) -> Self {
        Self::new("not_yet", "python_unsupported", "hir", message)
    }

    pub fn usage(message: impl Into<String>) -> Self {
        Self::new("usage", "python_usage_error", "cli", message)
    }

    pub fn io(message: impl Into<String>) -> Self {
        Self::new("io", "python_io_error", "io", message)
    }

    pub fn from_document_error(err: &DocumentError) -> Self {
        match err {
            DocumentError::MissingSection(msg) => Self::new(
                "section",
                "python_missing_hir_section",
                "document",
                msg.clone(),
            ),
            DocumentError::DuplicateSection(msg) => Self::new(
                "section",
                "python_duplicate_hir_section",
                "document",
                msg.clone(),
            ),
            DocumentError::Codec(msg) => {
                Self::new("hir_codec", "python_hir_decode_failed", "hir", msg.clone())
            }
        }
    }

    pub fn exit_code(&self) -> ExitCode {
        let code = match self.category.as_str() {
            "usage" => EXIT_USAGE,
            "io" => EXIT_IO_ERROR,
            "target_refusal" | "not_yet" => EXIT_TARGET_REFUSAL,
            "build" => EXIT_BUILD_ERROR,
            _ => EXIT_DATA_ERROR,
        };
        ExitCode::from(code)
    }

    /// Format as a single-line JSON string suitable for stderr.
    ///
    /// # Panics
    ///
    /// Panics only if `serde_json` fails to serialize static string fields.
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).expect("refusal serializes cleanly")
    }
}

/// Emit a structured JSON refusal line to stderr.
pub fn write_refusal(refusal: &Refusal) {
    eprintln!("{}", refusal.to_json_line());
}
