//! Plugin protocol: `capabilities` descriptor, structured JSON refusals, and exit codes.

use crate::document::{DocumentError, EmitError};
use radix_kir::Target;
use radix_kir::printer::{PrintError, RefusalClass};
use radix_kir::target_codec::encode_target;
use serde::Serialize;
use std::collections::BTreeMap;
use std::process::ExitCode;

/// Plugin protocol major version spoken by `faber-emit-cuda`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Canonical `+++ sexp kir` wire schema version expected by `radix-kir::program_codec`.
pub const KIR_SCHEMA_VERSION: u64 = radix_kir::program_codec::SCHEMA_VERSION;

/// Target name advertised to `faber` plugin discovery.
pub const TARGET_NAME: &str = "cuda";

/// Built-in KIR target profile requested from `faber` when preparing `+++ sexp kir`.
pub const KIR_TARGET_ID: &str = "nvptx-sm80";

/// Standard plugin exit codes matching the external emitter protocol.
pub const EXIT_TARGET_REFUSAL: u8 = 2;
pub const EXIT_USAGE: u8 = 64;
pub const EXIT_DATA_ERROR: u8 = 65;
pub const EXIT_IO_ERROR: u8 = 66;

/// Versioned JSON capabilities descriptor printed by `faber-emit-cuda capabilities`.
#[derive(Debug, Serialize)]
pub struct Capabilities {
    pub protocol_version: u32,
    pub target: &'static str,
    pub description: &'static str,
    pub output_extension: &'static str,
    pub supports_package: bool,
    pub supports_build: bool,
    pub supports_run: bool,
    pub input_tiers: Vec<&'static str>,
    pub schema_versions: BTreeMap<&'static str, u64>,
    pub kir_target: &'static str,
    pub kir_target_descriptor: serde_json::Value,
}

/// Build the canonical capabilities payload including the complete `nvptx-sm80` target descriptor.
///
/// # Errors
///
/// Returns an error if the built-in `nvptx-sm80` target descriptor cannot be encoded as JSON.
pub fn capabilities() -> Result<Capabilities, String> {
    let target = Target::nvptx_sm80();
    let encoded =
        encode_target(&target).map_err(|err| format!("encode nvptx-sm80 target: {err}"))?;
    let kir_target_descriptor: serde_json::Value = serde_json::from_str(&encoded)
        .map_err(|err| format!("parse encoded nvptx-sm80 target JSON: {err}"))?;
    let mut schema_versions = BTreeMap::new();
    schema_versions.insert("kir", KIR_SCHEMA_VERSION);
    Ok(Capabilities {
        protocol_version: PROTOCOL_VERSION,
        target: TARGET_NAME,
        description: "NVIDIA CUDA PTX 7.8 (sm_80) direct KIR printer (no LLVM, no CUDA toolkit)",
        output_extension: "ptx",
        supports_package: false,
        supports_build: false,
        supports_run: false,
        input_tiers: vec!["kir"],
        schema_versions,
        kir_target: KIR_TARGET_ID,
        kir_target_descriptor,
    })
}

/// Serialize the capabilities descriptor as pretty JSON.
///
/// # Errors
///
/// Returns an error if building or serializing the capabilities descriptor fails.
pub fn capabilities_json() -> Result<String, String> {
    let caps = capabilities()?;
    serde_json::to_string_pretty(&caps).map_err(|err| format!("serialize capabilities: {err}"))
}

/// Structured single-line JSON refusal emitted to stderr on error.
#[derive(Debug, Serialize)]
pub struct Refusal {
    pub kind: String,
    pub category: String,
    pub issue: String,
    pub target: &'static str,
    pub shape: String,
    pub message: String,
}

impl Refusal {
    pub fn new(
        kind: impl Into<String>,
        category: impl Into<String>,
        issue: impl Into<String>,
        shape: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind: kind.into(),
            category: category.into(),
            issue: issue.into(),
            target: TARGET_NAME,
            shape: shape.into(),
            message: message.into(),
        }
    }

    pub fn usage(message: impl Into<String>) -> Self {
        Self::new("usage", "usage", "cuda_usage_error", "cli", message)
    }

    pub fn io(message: impl Into<String>) -> Self {
        Self::new("io", "io", "cuda_io_error", "io", message)
    }

    pub fn from_emit_error(error: &EmitError) -> (Self, ExitCode) {
        match error {
            EmitError::Document(DocumentError::MissingSection(msg)) => (
                Self::new(
                    "section",
                    "section",
                    "cuda_section_error",
                    "section",
                    msg.clone(),
                ),
                ExitCode::from(EXIT_DATA_ERROR),
            ),
            EmitError::Document(DocumentError::Codec(msg)) => (
                Self::new(
                    "sexp_parse",
                    "kir_codec",
                    "cuda_kir_codec_error",
                    "kir",
                    msg.clone(),
                ),
                ExitCode::from(EXIT_DATA_ERROR),
            ),
            EmitError::Print { program, error } => {
                let refusal = Self::from_print_error(program, error);
                (refusal, ExitCode::from(EXIT_TARGET_REFUSAL))
            }
        }
    }

    fn from_print_error(program: &str, error: &PrintError) -> Self {
        match error {
            PrintError::NotImplemented {
                feature,
                issue,
                class,
                ..
            } => {
                let category = match class {
                    RefusalClass::NotYet => "not_yet",
                    RefusalClass::Impossible => "unsupported",
                    RefusalClass::Internal => "internal",
                };
                Self::new(
                    "target_refusal",
                    category,
                    issue.clone(),
                    feature.clone(),
                    format!("program `{program}`: {error}"),
                )
            }
            PrintError::Refused { .. } => Self::new(
                "target_refusal",
                "unsupported",
                "ptx_capability_refused",
                "capability",
                format!("program `{program}`: {error}"),
            ),
            PrintError::Invalid(errors) => {
                let summary = errors
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ");
                Self::new(
                    "target_refusal",
                    "invalid",
                    "ptx_kir_invalid",
                    "kir_validation",
                    format!("program `{program}`: invalid KIR: {summary}"),
                )
            }
            PrintError::RoutineStage { stage, routine, .. } => Self::new(
                "target_refusal",
                "unsupported",
                "ptx_routine_stage_unsupported",
                "routine_stage",
                format!(
                    "program `{program}` stage {stage}: routine `{routine}` is not supported by the PTX kernel printer"
                ),
            ),
        }
    }

    /// Format as a single JSON line suitable for plugin stderr.
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|err| {
            format!(
                "{{\"kind\":\"internal\",\"category\":\"internal\",\"issue\":\"cuda_refusal_serialize_error\",\"target\":\"cuda\",\"shape\":\"protocol\",\"message\":\"{err}\"}}"
            )
        })
    }
}

/// Emit one structured refusal record on stderr.
pub fn write_refusal(refusal: &Refusal) {
    eprintln!("{}", refusal.to_json_line());
}
