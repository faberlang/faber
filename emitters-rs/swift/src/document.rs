//! `+++ sexp hir` document framing, decoding via `radix-hir-fhir`, and Swift emission.

use crate::SwiftOutput;
use crate::loaded_adapter::{EmitOptions, emit_loaded_unit};
use radix_codegen_shared::CodegenError;
use radix_hir_fhir::HirArtifactError;
use radix_hir_fhir::loaded::{LoadedUnit, load_sexp};
use std::fmt;

/// Error selecting or decoding a `+++ sexp hir` input document.
#[derive(Debug)]
pub enum DocumentError {
    /// Input was empty or contained no `+++ sexp hir` section.
    MissingSection(String),
    /// Input contained more than one `+++ sexp hir` section.
    DuplicateSection(String),
    /// Input failed canonical HIR S-expression decoding, schema check, or reconstruction.
    Codec(String),
}

impl fmt::Display for DocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSection(msg) | Self::DuplicateSection(msg) | Self::Codec(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl std::error::Error for DocumentError {}

impl From<HirArtifactError> for DocumentError {
    fn from(err: HirArtifactError) -> Self {
        Self::Codec(err.to_string())
    }
}

/// Full error surface when turning a `+++ sexp hir` document into Swift source.
#[derive(Debug)]
pub enum EmitError {
    /// Document framing or HIR S-expression codec error.
    Document(DocumentError),
    /// Rust target refusal or codegen failure.
    Codegen(CodegenError),
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Document(err) => err.fmt(f),
            Self::Codegen(err) => f.write_str(&err.message),
        }
    }
}

impl std::error::Error for EmitError {}

impl From<DocumentError> for EmitError {
    fn from(err: DocumentError) -> Self {
        Self::Document(err)
    }
}

impl From<CodegenError> for EmitError {
    fn from(err: CodegenError) -> Self {
        Self::Codegen(err)
    }
}

/// Check whether a `+++` fence header selects the `sexp hir` section.
///
/// Accepts `+++ sexp hir` as well as freshness-stamped headers such as
/// `+++ sexp hir sha256:<digest>`.
fn is_sexp_hir_fence(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("+++") else {
        return false;
    };
    let mut words = rest.split_whitespace();
    matches!((words.next(), words.next()), (Some("sexp"), Some("hir")))
}

/// Check whether a line begins a `.fab` section fence (`+++` followed by EOL or whitespace).
fn is_section_fence(line: &str) -> bool {
    let trimmed = line.trim();
    match trimmed.strip_prefix("+++") {
        Some("") => true,
        Some(rest) => rest.starts_with(char::is_whitespace),
        None => false,
    }
}

/// Extract the `+++ sexp hir` section body from a `.fab` document, or pass
/// through a raw `(hir ...)` S-expression document.
///
/// # Errors
///
/// Returns `DocumentError::MissingSection` if the input is empty or lacks a
/// `+++ sexp hir` section, or `DocumentError::DuplicateSection` if multiple
/// `+++ sexp hir` sections are present.
pub fn select_hir_section(input: &str) -> Result<String, DocumentError> {
    let body = if input.starts_with("#!") {
        match input.find('\n') {
            Some(pos) => &input[pos + 1..],
            None => "",
        }
    } else {
        input
    };
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(DocumentError::MissingSection(
            "input document is empty; expected `+++ sexp hir` section or HIR S-expression"
                .to_owned(),
        ));
    }

    // Allow raw HIR S-expressions without `.fab` fences.
    if trimmed.starts_with('(') {
        return Ok(trimmed.to_owned());
    }

    let mut saw_fence = false;
    let mut in_hir = false;
    let mut found_hir = false;
    let mut out = String::new();
    for raw_line in body.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if is_section_fence(line) {
            saw_fence = true;
            if in_hir {
                in_hir = false;
            }
            if is_sexp_hir_fence(line) {
                if found_hir {
                    return Err(DocumentError::DuplicateSection(
                        "document contains multiple `+++ sexp hir` sections".to_owned(),
                    ));
                }
                found_hir = true;
                in_hir = true;
            }
            continue;
        }
        if in_hir {
            out.push_str(line);
            out.push('\n');
        }
    }

    if !found_hir {
        let msg = if saw_fence {
            "document has no `+++ sexp hir` section"
        } else {
            "expected `+++ sexp hir` section or HIR S-expression"
        };
        return Err(DocumentError::MissingSection(msg.to_owned()));
    }

    let extracted = out.trim();
    if extracted.is_empty() {
        return Err(DocumentError::MissingSection(
            "`+++ sexp hir` section is empty".to_owned(),
        ));
    }
    Ok(extracted.to_owned())
}

/// Decode a `+++ sexp hir` document into a validated `LoadedUnit`.
///
/// # Errors
///
/// Returns `DocumentError` if the section is missing/duplicated or fails
/// `radix_hir_fhir::loaded::load_sexp` decoding and integrity checks.
pub fn decode_hir_document(input: &str) -> Result<LoadedUnit, DocumentError> {
    let section = select_hir_section(input)?;
    Ok(load_sexp(&section)?)
}

/// Decode a `+++ sexp hir` document and emit Swift source with default options.
///
/// # Errors
///
/// Returns `EmitError` on document framing/codec errors or Swift emission refusals.
pub fn emit_swift_document(input: &str) -> Result<SwiftOutput, EmitError> {
    emit_swift_document_with_options(input, &EmitOptions::default())
}

/// Decode a `+++ sexp hir` document and emit Swift source with explicit options.
///
/// # Errors
///
/// Returns `EmitError` on document framing/codec errors or Swift emission refusals.
pub fn emit_swift_document_with_options(
    input: &str,
    options: &EmitOptions,
) -> Result<SwiftOutput, EmitError> {
    let unit = decode_hir_document(input)?;
    Ok(emit_loaded_unit(&unit, options)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_fenced_sexp_hir_with_shebang_and_freshness_tag() {
        let doc = "#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:abc123\n(hir-artifact)\n\n+++ text stdout\nok\n";
        assert_eq!(select_hir_section(doc).unwrap(), "(hir-artifact)");
    }

    #[test]
    fn passes_through_raw_hir_sexp() {
        let doc = "  (hir-artifact (version 158))\n";
        assert_eq!(
            select_hir_section(doc).unwrap(),
            "(hir-artifact (version 158))"
        );
    }

    #[test]
    fn rejects_document_missing_hir_section() {
        let doc = "+++ toml\n\n+++ sexp mir\n(mir)\n";
        assert!(matches!(
            select_hir_section(doc),
            Err(DocumentError::MissingSection(_))
        ));
    }

    #[test]
    fn rejects_duplicate_hir_sections() {
        let doc = "+++ sexp hir\n(a)\n+++ sexp hir\n(b)\n";
        assert!(matches!(
            select_hir_section(doc),
            Err(DocumentError::DuplicateSection(_))
        ));
    }
}
