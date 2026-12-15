//! Compiler-to-LSP diagnostic translation over [`radix_ide::diagnostics`].

use crate::index::DocumentIndex;
use crate::position::{LineIndex, range_for_text_span};
use crate::protocol::{DiagnosticSeverity, LspDiagnostic};
use radix_ide::{
    IdeDiagnostic, check_document as ide_check_document, inspect_document as ide_inspect_document,
};
use radix_module::driver::Config;
use radix_module::locale::LocalePack;

use std::path::{Path, PathBuf};

/// Check one raw document snapshot and return both its LSP diagnostics and its
/// semantic/syntax [`DocumentIndex`] from a single compiler pass.
#[must_use]
pub fn inspect_document(
    uri: &str,
    raw_source: &str,
    compiler_config: &Config,
    diagnostics_pack: Option<&LocalePack>,
) -> (Vec<LspDiagnostic>, DocumentIndex) {
    let name = display_name_for_uri(uri);
    let analysis = ide_inspect_document(&name, raw_source, compiler_config, diagnostics_pack);
    let line_index = LineIndex::new(raw_source);
    let diagnostics = analysis
        .diagnostics
        .iter()
        .map(|diag| convert_ide_diagnostic(&line_index, diag))
        .collect();
    let index = DocumentIndex::from_ide(raw_source, analysis.index);
    (diagnostics, index)
}

/// Check one raw document snapshot and convert its compiler diagnostics into LSP records.
#[must_use]
pub fn check_document(
    uri: &str,
    raw_source: &str,
    compiler_config: &Config,
    diagnostics_pack: Option<&LocalePack>,
) -> Vec<LspDiagnostic> {
    let name = display_name_for_uri(uri);
    let diagnostics = ide_check_document(&name, raw_source, compiler_config, diagnostics_pack);
    let line_index = LineIndex::new(raw_source);
    diagnostics
        .iter()
        .map(|diag| convert_ide_diagnostic(&line_index, diag))
        .collect()
}

/// Convert one protocol-neutral [`IdeDiagnostic`] into an [`LspDiagnostic`].
#[must_use]
pub(crate) fn convert_ide_diagnostic(
    line_index: &LineIndex<'_>,
    diag: &IdeDiagnostic,
) -> LspDiagnostic {
    let range = range_for_text_span(line_index, diag.span);
    let severity = Some(match diag.severity {
        radix_ide::DiagnosticSeverity::Error => DiagnosticSeverity::Error,
        radix_ide::DiagnosticSeverity::Warning => DiagnosticSeverity::Warning,
        radix_ide::DiagnosticSeverity::Info => DiagnosticSeverity::Information,
    });
    LspDiagnostic {
        range,
        severity,
        code: diag.code.clone(),
        source: Some("faber".to_owned()),
        message: diag.message.clone(),
    }
}

/// Extract a filesystem [`PathBuf`] from a `file://` URI, or `None` for non-file URIs.
#[must_use]
pub fn file_path_for_uri(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let path_part = rest.strip_prefix("localhost").unwrap_or(rest);
    Some(PathBuf::from(percent_decode_utf8(path_part)))
}

/// Convert a filesystem path back into a `file://` URI.
#[must_use]
pub fn uri_for_file_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut encoded = String::with_capacity("file://".len() + raw.len());
    encoded.push_str("file://");
    for byte in raw.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'-' | b'_' | b'.' | b'~' | b':' => {
                encoded.push(byte as char);
            }
            _ => {
                const HEX: &[u8; 16] = b"0123456789ABCDEF";
                encoded.push('%');
                encoded.push(HEX[usize::from(byte >> 4)] as char);
                encoded.push(HEX[usize::from(byte & 0x0F)] as char);
            }
        }
    }
    encoded
}

/// Derive a human-readable diagnostic label from an LSP document URI.
///
/// Strips `file://` and percent-decodes valid UTF-8 sequences when present;
/// non-file URIs (such as `untitled:` or `inmemory:`) are preserved verbatim.
#[must_use]
pub fn display_name_for_uri(uri: &str) -> String {
    let Some(rest) = uri.strip_prefix("file://") else {
        return uri.to_owned();
    };
    let path_part = rest.strip_prefix("localhost").unwrap_or(rest);
    percent_decode_utf8(path_part)
}

/// Percent-decode a URI path segment, preserving any malformed `%` sequences verbatim.
fn percent_decode_utf8(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0;
    while idx < bytes.len() {
        if bytes[idx] == b'%'
            && idx + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_value(bytes[idx + 1]), hex_value(bytes[idx + 2]))
        {
            out.push((hi << 4) | lo);
            idx += 3;
            continue;
        }
        out.push(bytes[idx]);
        idx += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| input.to_owned())
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
