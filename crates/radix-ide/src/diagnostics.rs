//! Protocol-neutral diagnostic records and single-file inspection helpers.
//!
//! Runs `radix-module`'s no-discovery inspection seam so callers (LSP or MCP)
//! can analyze an in-memory `.fab` document without triggering builds, code
//! emission, or program execution.

use crate::index::DocumentIndex;
use crate::source::{BodyCoordinates, LineIndex, TextSpan, diagnostic_raw_span};
use radix_module::diagnostics::{Diagnostic, Severity, render_message_with_pack};
use radix_module::driver::Config;
use radix_module::locale::LocalePack;
use radix_module::services::{
    inspect_diagnostics_for_source_with_config, inspect_diagnostics_for_source_without_discovery,
};
use std::collections::BTreeMap;

/// Protocol-neutral diagnostic severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticSeverity {
    /// Fatal or type/semantic error.
    Error,
    /// Non-fatal lint or compiler warning.
    Warning,
    /// Informational diagnostic.
    Info,
}

/// One analyzed diagnostic anchored to a raw-document [`TextSpan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdeDiagnostic {
    /// Half-open UTF-8 byte span in the raw document snapshot.
    pub span: TextSpan,
    /// Diagnostic severity.
    pub severity: DiagnosticSeverity,
    /// Flat diagnostic code (`E####`, `W####`, `I####`), when present.
    pub code: Option<String>,
    /// Localized diagnostic message rendered with the configured pack.
    pub message: String,
    /// Optional rendered help text.
    pub help: Option<String>,
}

/// Combined single-file inspection output (diagnostics + semantic index).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentAnalysis {
    /// Diagnostics produced for the document snapshot.
    pub diagnostics: Vec<IdeDiagnostic>,
    /// Semantic and syntax index built from the same compiler pass.
    pub index: DocumentIndex,
}

/// Check one raw document snapshot with import discovery enabled (honoring
/// `compiler_config.source_overlay`, `templates`, and library homes) and return
/// both its diagnostics and its semantic/syntax [`DocumentIndex`].
#[must_use]
pub fn inspect_document_with_discovery(
    name: &str,
    raw_source: &str,
    templates: Option<&BTreeMap<String, String>>,
    compiler_config: &Config,
    diagnostics_pack: Option<&LocalePack>,
) -> DocumentAnalysis {
    let inspection = inspect_diagnostics_for_source_with_config(
        name,
        raw_source,
        false,
        None,
        templates,
        compiler_config,
    );
    let line_index = LineIndex::new(raw_source);
    let body_coords = BodyCoordinates::from_raw_source(name, raw_source);
    let diagnostics =
        collect_inspection_diagnostics(&line_index, body_coords, &inspection, diagnostics_pack);
    let index = DocumentIndex::build(raw_source, body_coords, &inspection);
    DocumentAnalysis { diagnostics, index }
}

/// Check one raw document snapshot and return both its diagnostics and its
/// semantic/syntax [`DocumentIndex`] from a single compiler pass.
#[must_use]
pub fn inspect_document(
    name: &str,
    raw_source: &str,
    compiler_config: &Config,
    diagnostics_pack: Option<&LocalePack>,
) -> DocumentAnalysis {
    let inspection = inspect_diagnostics_for_source_without_discovery(
        name,
        raw_source,
        false,
        None,
        None,
        compiler_config,
    );
    let line_index = LineIndex::new(raw_source);
    let body_coords = BodyCoordinates::from_raw_source(name, raw_source);
    let diagnostics =
        collect_inspection_diagnostics(&line_index, body_coords, &inspection, diagnostics_pack);
    let index = DocumentIndex::build(raw_source, body_coords, &inspection);
    DocumentAnalysis { diagnostics, index }
}

fn collect_inspection_diagnostics(
    line_index: &LineIndex<'_>,
    body_coords: Option<BodyCoordinates>,
    inspection: &radix_module::services::CheckedDocumentInspection,
    diagnostics_pack: Option<&LocalePack>,
) -> Vec<IdeDiagnostic> {
    let mut diagnostics: Vec<IdeDiagnostic> = inspection
        .diagnostics
        .iter()
        .map(|diag| convert_diagnostic(line_index, body_coords, diag, diagnostics_pack))
        .collect();
    if let Some(test_section) = &inspection.test_section {
        let test_coords = Some(BodyCoordinates {
            body_byte_offset: test_section.byte_offset,
            body_len: test_section.content_len,
        });
        diagnostics.extend(
            test_section
                .inspection
                .diagnostics
                .iter()
                .map(|diag| convert_diagnostic(line_index, test_coords, diag, diagnostics_pack)),
        );
    }
    diagnostics
}

/// Check one raw document snapshot and return its protocol-neutral diagnostics.
#[must_use]
pub fn check_document(
    name: &str,
    raw_source: &str,
    compiler_config: &Config,
    diagnostics_pack: Option<&LocalePack>,
) -> Vec<IdeDiagnostic> {
    let inspection = inspect_diagnostics_for_source_without_discovery(
        name,
        raw_source,
        false,
        None,
        None,
        compiler_config,
    );
    let line_index = LineIndex::new(raw_source);
    let body_coords = BodyCoordinates::from_raw_source(name, raw_source);
    collect_inspection_diagnostics(&line_index, body_coords, &inspection, diagnostics_pack)
}

/// Convert one compiler [`Diagnostic`] into an [`IdeDiagnostic`].
#[must_use]
pub fn convert_diagnostic(
    line_index: &LineIndex<'_>,
    body_coords: Option<BodyCoordinates>,
    diag: &Diagnostic,
    diagnostics_pack: Option<&LocalePack>,
) -> IdeDiagnostic {
    let span = diagnostic_raw_span(line_index, body_coords, diag);
    let severity = match diag.severity {
        Severity::Error => DiagnosticSeverity::Error,
        Severity::Warning => DiagnosticSeverity::Warning,
        Severity::Info => DiagnosticSeverity::Info,
    };
    let code = diag.display_label();
    let message = render_message_with_pack(diag, diagnostics_pack);
    IdeDiagnostic {
        span,
        severity,
        code,
        message,
        help: diag.help.clone(),
    }
}
