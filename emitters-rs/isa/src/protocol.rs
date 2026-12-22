//! External emitter plugin protocol (`capabilities`, structured refusals, exit codes).

use crate::document::DocumentError;
use serde::Serialize;
use std::collections::BTreeMap;
use std::process::ExitCode;

pub const PROTOCOL_VERSION: u32 = 1;
pub const LIR_SCHEMA_VERSION: u32 = radix_lir::sexp::SCHEMA_VERSION as u32;
pub const TARGET_NAME: &str = "isa";

pub const EXIT_TARGET_REFUSAL: u8 = 2;
pub const EXIT_USAGE: u8 = 64;
pub const EXIT_DATA_ERROR: u8 = 65;
pub const EXIT_IO_ERROR: u8 = 66;

#[derive(Debug, Serialize)]
pub struct Capabilities {
    pub protocol_version: u32,
    pub target: &'static str,
    pub description: &'static str,
    pub output_extension: &'static str,
    pub supports_package: bool,
    pub supports_build: bool,
    pub distinct_build_verb: bool,
    pub supports_run: bool,
    pub input_tiers: Vec<&'static str>,
    pub schema_versions: BTreeMap<&'static str, u32>,
}

pub fn capabilities_json() -> String {
    let mut schema_versions = BTreeMap::new();
    schema_versions.insert("lir", LIR_SCHEMA_VERSION);
    let caps = Capabilities {
        protocol_version: PROTOCOL_VERSION,
        target: TARGET_NAME,
        description: "Direct ISA native backend over +++ sexp lir (AArch64 Mach-O & x86-64 ELF64)",
        output_extension: "",
        supports_package: false,
        supports_build: true,
        distinct_build_verb: true,
        supports_run: false,
        input_tiers: vec!["lir"],
        schema_versions,
    };
    serde_json::to_string_pretty(&caps).expect("serialize capabilities")
}

#[derive(Debug, Serialize)]
pub struct Refusal {
    pub kind: &'static str,
    pub category: &'static str,
    pub issue: &'static str,
    pub target: &'static str,
    pub shape: String,
    pub message: String,
}

impl Refusal {
    pub fn emit_stderr(&self) {
        let line = serde_json::to_string(self).expect("serialize refusal");
        eprintln!("{line}");
    }

    pub fn usage(message: impl Into<String>) -> (Self, ExitCode) {
        (
            Self {
                kind: "usage",
                category: "usage",
                issue: "isa_usage_error",
                target: TARGET_NAME,
                shape: "cli".to_owned(),
                message: message.into(),
            },
            ExitCode::from(EXIT_USAGE),
        )
    }

    pub fn io(message: impl Into<String>) -> (Self, ExitCode) {
        (
            Self {
                kind: "io",
                category: "io",
                issue: "isa_io_error",
                target: TARGET_NAME,
                shape: "io".to_owned(),
                message: message.into(),
            },
            ExitCode::from(EXIT_IO_ERROR),
        )
    }

    pub fn from_document_error(err: &DocumentError) -> (Self, ExitCode) {
        match err {
            DocumentError::MissingSection(m) => (
                Self {
                    kind: "section",
                    category: "section",
                    issue: "isa_missing_lir_section",
                    target: TARGET_NAME,
                    shape: "section".to_owned(),
                    message: m.clone(),
                },
                ExitCode::from(EXIT_DATA_ERROR),
            ),
            DocumentError::Codec(m) => (
                Self {
                    kind: "sexp_parse",
                    category: "lir_codec",
                    issue: "isa_lir_decode_error",
                    target: TARGET_NAME,
                    shape: "lir".to_owned(),
                    message: m.clone(),
                },
                ExitCode::from(EXIT_DATA_ERROR),
            ),
            DocumentError::Validation(m) => (
                Self {
                    kind: "validation",
                    category: "lir_validation",
                    issue: "isa_lir_validation_error",
                    target: TARGET_NAME,
                    shape: "lir".to_owned(),
                    message: m.clone(),
                },
                ExitCode::from(EXIT_DATA_ERROR),
            ),
            DocumentError::Capability(m) => (
                Self {
                    kind: "target_refusal",
                    category: "capability",
                    issue: "isa_capability_refusal",
                    target: TARGET_NAME,
                    shape: "target".to_owned(),
                    message: m.clone(),
                },
                ExitCode::from(EXIT_TARGET_REFUSAL),
            ),
            DocumentError::Lower { feature, message } => (
                Self {
                    kind: "target_refusal",
                    category: "not_yet",
                    issue: "isa_unsupported_lir",
                    target: TARGET_NAME,
                    shape: (*feature).to_owned(),
                    message: message.clone(),
                },
                ExitCode::from(EXIT_TARGET_REFUSAL),
            ),
        }
    }
}
