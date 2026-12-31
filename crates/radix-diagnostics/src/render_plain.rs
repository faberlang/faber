//! Packless plain-text diagnostic renderer shared across compiler, protocol, and tooling crates.
//!
//! Renders normalized [`Diagnostic`] values without requiring `LocalePack`, `ariadne`, or
//! `radix-module`, matching `radix_module::diagnostics::render_plain` byte-for-byte.

use crate::{Diagnostic, DiagnosticId, DiagnosticPhase, Severity, is_flat_diagnostic_code};
use std::fmt::Write;
use std::io::IsTerminal;

/// Render one diagnostic as plain text without terminal colors or a locale pack.
#[must_use]
pub fn render_plain(diag: &Diagnostic) -> String {
    render_plain_with_interactive(diag, std::io::stderr().is_terminal())
}

/// Render one diagnostic as plain text with an explicit terminal-isolation flag.
#[must_use]
pub fn render_plain_with_interactive(diag: &Diagnostic, interactive: bool) -> String {
    let severity = severity_name(diag.severity);
    let location = diag.display_location();
    let label = diag.display_label();
    let (message, help) = if retains_packless_prose(diag) {
        (
            Some(sanitize_diagnostic_text(&diag.message)),
            diag.help.as_deref().map(sanitize_diagnostic_text),
        )
    } else {
        (None, None)
    };
    let mut output = plain_header(severity, label.as_deref(), &location, message.as_deref());

    if let Some(line) = &diag.source_line {
        write!(output, "\n  | {}", display_snippet(line, interactive)).ok();
    }

    if let Some(help) = help {
        write!(output, "\n  = help: {help}").ok();
    }

    output
}

/// Whether packless rendering retains the diagnostic's base prose/help rather than compact identity.
#[must_use]
pub fn retains_packless_prose(diag: &Diagnostic) -> bool {
    let effective_code = diag.effective_code();
    let is_flat = effective_code.is_some_and(is_flat_diagnostic_code);
    let is_pkg_envelope = matches!(
        diag.diagnostic_id(),
        Some(
            DiagnosticId::PackageBuildFailed
                | DiagnosticId::PackageFeatureNotYet
                | DiagnosticId::DeviceDescriptorInvalid
        )
    );
    let is_codegen_envelope = matches!(
        diag.diagnostic_id(),
        Some(DiagnosticId::CodegenSourceReemissionFailed | DiagnosticId::CodegenUnsupportedNotYet)
    );
    effective_code.is_none()
        || (diag.phase == DiagnosticPhase::Codegen && (!is_flat || is_codegen_envelope))
        || is_pkg_envelope
}

fn severity_name(severity: Severity) -> &'static str {
    match severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "info",
    }
}

fn plain_header(
    severity: &str,
    label: Option<&str>,
    location: &str,
    message: Option<&str>,
) -> String {
    match (label, message) {
        (Some(label), Some(message)) if location.is_empty() => {
            format!("{severity}[{label}]: {message}")
        }
        (Some(label), Some(message)) => format!("{severity}[{label}]: {location}: {message}"),
        (Some(label), None) => format!("{severity}[{label}]: {location}"),
        (None, Some(message)) => format!("{severity}: {location}: {message}"),
        (None, None) => format!("{severity}: {location}"),
    }
}

fn display_snippet(text: &str, interactive: bool) -> String {
    let safe = sanitize_snippet_text(text);
    if interactive {
        format!("\u{2068}{safe}\u{2069}")
    } else {
        safe
    }
}

fn sanitize_snippet_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_control() || is_bidi_control(ch) {
            write!(out, "U+{:04X}", ch as u32).ok();
        } else {
            out.push(ch);
        }
    }
    out
}

fn sanitize_diagnostic_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_bidi_control(ch) {
            write!(out, "U+{:04X}", ch as u32).ok();
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
    )
}
