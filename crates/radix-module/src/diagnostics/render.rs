//! Presentation boundary for normalized diagnostics: stderr reports and returned text records.
//!
//! Callers supply diagnostic identities, named arguments, optional byte spans, and display file
//! names. Pretty reports read raw source from the first exact filename match in `sources` so
//! spans keep their original coordinates; missing sources become empty text. Plain and expanded
//! records instead use each diagnostic's already-attached source line and need no source map.
//! Plain locations prefer a stored physical line, then fall back to the span's start byte; the
//! two use the same `file:number` spelling. Neither path repairs invalid spans or changes compiler
//! facts, warning policy, or locale choice. These are display formats, not a diagnostic wire codec.
//!
//! Without a pack, most coded diagnostics show compact code/issue identities rather than prose.
//! Uncoded and codegen diagnostics, plus package envelopes, retain message/help text. An explicit
//! pack can supply localized text; malformed templates fail, while missing argument values fall
//! back to base prose with a visible note. Package catch-all diagnostics retain their specific
//! base prose. Catalog ownership and phase conversion live in the neighbouring modules.
//!
//! Plain/expanded snippets escape controls and are isolated when stderr is a terminal;
//! redirected text stays copyable. Ariadne reads raw source and its final report is sanitized,
//! preserving only layout newlines and bounded SGR sequences.
//! Message/help sanitization before layout escapes bidi controls only, not all terminal controls;
//! plain/expanded headers also insert filenames and code/issue labels without sanitizing them.
//! Returned strings are therefore not a general-purpose safe terminal encoding of arbitrary
//! diagnostic fields. String renderers perform no I/O; batch pretty renderers write to stderr
//! and may have written earlier reports before a later template error. No source files or
//! external tools are opened. `super::convert` owns phase normalization, not this module.

use super::{Diagnostic, DiagnosticFix, DiagnosticPhase, Severity};
use crate::locale::{DiagnosticTemplateRenderError, LocalePack, TemplateField};
use ariadne::{Color, Label, Report, ReportKind, Source};
use std::fmt::Write;
use std::io::IsTerminal;

/// Render a batch of normalized diagnostics to stderr with source snippets.
///
/// `sources` is a simple `(display_name, source_text)` map because diagnostics
/// may be produced across package inputs. The first exact display-name match supplies raw text;
/// missing entries supply empty text, but do not remove an existing diagnostic span. Spans must
/// therefore use the selected source's byte coordinates. Diagnostics without spans still get a
/// report header. Empty batches print nothing; source files are not opened.
///
/// Uses compact default identities, with the prose exceptions described in the module header.
/// Internal report-write errors are discarded rather than returned.
///
/// # Panics
///
/// Stderr printing can panic on a write failure, as with `eprint!`.
pub fn render_diagnostics(diagnostics: &[Diagnostic], sources: &[(String, String)]) {
    for diag in diagnostics {
        render_one(diag, sources, None).ok();
    }
}

/// Render a batch to stderr using an explicitly selected diagnostic locale pack.
///
/// Source lookup and span requirements match `render_diagnostics`; the pack affects text only,
/// not how source is parsed. Missing template rows use the pack-less compact/prose policy, not
/// an unconditional message fallback. A missing issue row may carry a pack-generated note;
/// `PKG001` bypasses pack rendering.
///
/// Reports are printed in input order; an empty batch succeeds silently. Earlier reports are
/// already printed if rendering a later diagnostic fails. Internal ariadne write errors are
/// discarded, and no source files are read.
///
/// # Panics
///
/// Stderr printing can panic on a write failure, as with `eprint!`.
///
/// # Errors
///
/// Returns [`DiagnosticTemplateRenderError`] if a template contains unclosed
/// placeholders or invalid format tokens. A missing placeholder value falls
/// back to the base message with a note naming it; it is not an error.
pub fn render_diagnostics_with_pack(
    diagnostics: &[Diagnostic],
    sources: &[(String, String)],
    pack: &LocalePack,
) -> Result<(), DiagnosticTemplateRenderError> {
    for diag in diagnostics {
        render_one(diag, sources, Some(pack))?;
    }
    Ok(())
}

/// Finish template processing before printing so one template failure does not print half a report.
fn render_one(
    diag: &Diagnostic,
    sources: &[(String, String)],
    pack: Option<&LocalePack>,
) -> Result<(), DiagnosticTemplateRenderError> {
    let rendered = render_one_text(diag, sources, pack)?;
    eprint!("{rendered}");
    Ok(())
}

/// Render one diagnostic through ariadne to sanitized text (the eprint payload).
///
/// The report reads the raw source so span offsets stay byte-exact; the
/// control-character policy applies to what ariadne rendered, after the fact.
fn render_one_text(
    diag: &Diagnostic,
    sources: &[(String, String)],
    pack: Option<&LocalePack>,
) -> Result<String, DiagnosticTemplateRenderError> {
    let text = diagnostic_display_text(diag, pack)?;
    let label = diag.display_label();
    let safe_text = SanitizedDiagnosticText::from_display_text(text.as_ref());
    let message = pretty_report_message(label.as_deref(), safe_text.message());
    let source = source_for_diagnostic(diag, sources);

    let mut builder = Report::build(
        report_kind(diag.severity),
        &diag.file,
        diag.span.map_or(0, |s| s.start as usize),
    )
    .with_message(message);

    if let Some(span) = diag.span {
        builder = builder.with_label(
            Label::new((&diag.file, span.start as usize..span.end as usize))
                .with_color(label_color(diag.severity))
                .with_message(
                    safe_text
                        .message()
                        .or(label.as_deref())
                        .unwrap_or("diagnostic"),
                ),
        );
    }

    if let Some(help) = safe_text.help() {
        builder = builder.with_help(help);
    }

    if safe_text.message().is_some() {
        for fix in &diag.fixes {
            if let Some(line) = render_fix_summary(fix) {
                builder = builder.with_note(line);
            }
        }
    }

    let mut rendered = Vec::new();
    builder
        .finish()
        .write((&diag.file, Source::from(source)), &mut rendered)
        .ok();
    Ok(sanitize_rendered_output(&String::from_utf8_lossy(&rendered)))
}

/// Render one diagnostic as plain text without adding terminal colors.
///
/// This mirrors the same semantic pieces as the ariadne renderer while keeping
/// output suitable for environments that cannot render rich spans. Uses the
/// diagnostic's display location and optional attached source line; `None` omits the snippet,
/// while `Some("")` prints an empty snippet. It does not look up files or source maps.
///
/// Most coded diagnostics omit prose/help without a pack; uncoded, codegen, and issue-less
/// `PKG001` diagnostics retain them. Location prefers `diag.line`; without it, a span start is
/// displayed as `file:start_byte`, not converted to a physical line. With no filename, only the
/// available number is shown; with neither number nor filename, the location is empty.
///
/// Source controls are escaped and snippets are isolated when stderr is a terminal. Selected prose
/// escapes bidi controls only, and filename and identity fields are inserted verbatim. Do not treat this string as fully terminal-sanitized.
/// If internal text rendering fails, returns an `error: diagnostic render failed: ...` string
/// rather than a `Result`. No final newline is appended beyond content in supplied fields.
#[must_use]
pub fn render_plain(diag: &Diagnostic) -> String {
    match render_plain_text(diag, None, std::io::stderr().is_terminal()) {
        Ok(text) => text,
        Err(err) => format!("error: diagnostic render failed: {err}"),
    }
}

/// Render one diagnostic as plain text through an explicit locale pack.
///
/// Returns an owned string without printing. Location and source-line handling match
/// `render_plain`; missing template rows retain its compact/prose policy. Its partial terminal
/// sanitization policy also applies to localized prose. The pack selects only diagnostic text,
/// not reader syntax. `PKG001` uses only a matching issue template.
///
/// # Errors
///
/// Returns [`DiagnosticTemplateRenderError`] if the pack template contains
/// malformed placeholders. A missing placeholder value falls back to the base
/// message with a note naming it; it is not an error.
pub fn render_plain_with_pack(diag: &Diagnostic, pack: &LocalePack) -> Result<String, DiagnosticTemplateRenderError> {
    render_plain_text(diag, Some(pack), std::io::stderr().is_terminal())
}

/// Render one diagnostic's body text (localized message and optional help) without file headers or ANSI codes.
///
/// Intended for structured editors and language servers that carry file URI, range, severity,
/// and code in separate protocol fields. Falls back to `diag.message` when no localized pack
/// template applies or template rendering fails.
#[must_use]
pub fn render_message_with_pack(diag: &Diagnostic, pack: Option<&LocalePack>) -> String {
    let rendered = diagnostic_display_text(diag, pack).ok().flatten();
    let Some(text) = rendered else {
        let mut fallback = diag.message.clone();
        if let Some(help) = diag.help.as_deref().filter(|help| !help.is_empty()) {
            if !fallback.is_empty() {
                fallback.push_str("\nhelp: ");
            }
            fallback.push_str(help);
        }
        return fallback;
    };
    let safe_text = SanitizedDiagnosticText::from_display_text(Some(&text));
    let mut output = safe_text
        .message()
        .map_or_else(|| diag.message.clone(), str::to_owned);
    if let Some(help) = safe_text.help().filter(|help| !help.is_empty()) {
        if !output.is_empty() {
            output.push_str("\nhelp: ");
        }
        output.push_str(help);
    }
    output
}

/// Assemble an identity/location header plus optional attached snippet and help.
/// Text selection is shared with the other formats so compactness is not format-specific;
/// user-supplied newlines in message/help are not normalized away.
fn render_plain_text(
    diag: &Diagnostic,
    pack: Option<&LocalePack>,
    interactive: bool,
) -> Result<String, DiagnosticTemplateRenderError> {
    let severity = severity_name(diag.severity);

    let location = diag.display_location();

    let text = diagnostic_display_text(diag, pack)?;
    let label = diag.display_label();
    let safe_text = SanitizedDiagnosticText::from_display_text(text.as_ref());
    let mut output = plain_header(severity, label.as_deref(), &location, safe_text.message());

    if let Some(line) = &diag.source_line {
        write!(output, "\n  | {}", display_snippet(line, interactive)).ok();
    }

    if let Some(help) = safe_text.help() {
        write!(output, "\n  = help: {help}").ok();
    }

    Ok(output)
}

/// Render one diagnostic as an expanded developer record.
///
/// Diagnostics mode is intentionally more internal than normal terminal output:
/// it exposes phase and byte-span ownership so compiler developers can decide
/// where to start debugging without reverse-engineering a pretty report. Missing file, span,
/// and code are written as `<unknown>`, `<none>`, and `uncoded`. A present span is shown as a
/// half-open byte range; it is not converted to a line/column range. Optional snippets come
/// from `source_line`, not filesystem reads.
///
/// Uses the same compact/prose and partial terminal-sanitization rules as `render_plain` and
/// returns an error-description string on a text-rendering failure. Phase, file, and span are
/// shown even when prose is omitted. This function does not print or append a final newline
/// beyond any newline already in supplied content.
#[must_use]
pub fn render_expanded(diag: &Diagnostic) -> String {
    match render_expanded_text(diag, None, std::io::stderr().is_terminal()) {
        Ok(text) => text,
        Err(err) => format!("error: diagnostic render failed: {err}"),
    }
}

/// Render one expanded developer record using an explicit diagnostic locale pack.
///
/// Uses the missing-field sentinels and attached snippets of `render_expanded`, with the
/// template/compact fallback policy of `render_plain_with_pack`. Returns text only; it does not
/// print or read files and does not change the diagnostic's byte coordinates. Localized prose
/// receives the same partial sanitization as other expanded records, not full control escaping.
///
/// # Errors
///
/// Returns [`DiagnosticTemplateRenderError`] if the pack template contains
/// malformed placeholders. A missing placeholder value falls back to the base
/// message with a note naming it; it is not an error.
pub fn render_expanded_with_pack(
    diag: &Diagnostic,
    pack: &LocalePack,
) -> Result<String, DiagnosticTemplateRenderError> {
    render_expanded_text(diag, Some(pack), std::io::stderr().is_terminal())
}

/// Retain phase/file/span ownership even when compact text selection supplies no prose.
fn render_expanded_text(
    diag: &Diagnostic,
    pack: Option<&LocalePack>,
    interactive: bool,
) -> Result<String, DiagnosticTemplateRenderError> {
    let severity = severity_name(diag.severity);
    let label = diag.display_label().unwrap_or_else(|| "uncoded".to_owned());
    let file = if diag.file.is_empty() {
        "<unknown>"
    } else {
        diag.file.as_str()
    };
    let span = diag
        .span
        .map_or_else(|| "<none>".to_owned(), |span| format!("{}..{}", span.start, span.end));

    let text = diagnostic_display_text(diag, pack)?;
    let safe_text = SanitizedDiagnosticText::from_display_text(text.as_ref());
    let mut output = expanded_header(severity, &label, diag.phase, file, &span);

    if let Some(line) = &diag.source_line {
        write!(output, "\nsource: {}", display_snippet(line, interactive)).ok();
    }

    if let Some(message) = safe_text.message() {
        write!(output, "\nmessage: {message}").ok();
    }

    if let Some(help) = safe_text.help() {
        write!(output, "\nhelp: {help}").ok();
    }

    for fix in &diag.fixes {
        if let Some(line) = render_fix_summary(fix) {
            write!(output, "\n{line}").ok();
        }
    }

    Ok(output)
}

/// Render expanded records in input order, separated by one blank line.
///
/// Empty input returns an empty string. Each record uses `render_expanded`, including its
/// error-description fallback and partial sanitization; this does not print or return a separate
/// error channel. The separator is layout only: embedded newlines in fields are not escaped,
/// so splitting on blank lines is not a lossless record decoder.
pub fn render_expanded_diagnostics(diagnostics: &[Diagnostic]) -> String {
    render_expanded_diagnostics_text(diagnostics, std::io::stderr().is_terminal())
}

fn render_expanded_diagnostics_text(diagnostics: &[Diagnostic], interactive: bool) -> String {
    diagnostics
        .iter()
        .map(|diagnostic| {
            render_expanded_text(diagnostic, None, interactive)
                .unwrap_or_else(|err| format!("error: diagnostic render failed: {err}"))
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn render_expanded_diagnostics_with_pack_text(
    diagnostics: &[Diagnostic],
    pack: &LocalePack,
    interactive: bool,
) -> Result<String, DiagnosticTemplateRenderError> {
    let records = diagnostics
        .iter()
        .map(|diagnostic| render_expanded_text(diagnostic, Some(pack), interactive))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(records.join("\n\n"))
}

/// Render expanded records through an explicit locale pack, separated by one blank line.
///
/// Preserves input order and returns an empty string for empty input. Produces no I/O; if a
/// record fails, no partial string is returned. Per-record text, partial sanitization, and
/// sentinel rules match `render_expanded_with_pack`. Blank-line separators do not make arbitrary
/// multiline diagnostic fields unambiguous to a machine parser.
///
/// # Errors
///
/// Returns [`DiagnosticTemplateRenderError`] if any diagnostic template
/// contains malformed placeholders. A missing placeholder value falls back to
/// the base message with a note naming it; it is not an error.
pub fn render_expanded_diagnostics_with_pack(
    diagnostics: &[Diagnostic],
    pack: &LocalePack,
) -> Result<String, DiagnosticTemplateRenderError> {
    render_expanded_diagnostics_with_pack_text(diagnostics, pack, std::io::stderr().is_terminal())
}

/// Selected prose before terminal sanitization. Absence of this whole value means compact
/// identity-only output, not an empty localized message. Help is considered only with selected
/// prose; a compact diagnostic omits it even when `Diagnostic::help` is present.
struct DiagnosticDisplayText {
    message: String,
    help: Option<String>,
}

/// Prose whose bidi controls have been escaped, ready for header/label assembly.
///
/// These strings are not a general terminal-control sanitizer: final ariadne output and source
/// snippets have separate policies.
struct SanitizedDiagnosticText {
    message: Option<String>,
    help: Option<String>,
}

impl SanitizedDiagnosticText {
    /// Preserve absent prose while escaping any selected message and optional help once.
    ///
    /// Headers and labels use independent identity/location fields; this wrapper handles only
    /// prose. Distinguishing absent prose from an empty message preserves compact output.
    fn from_display_text(text: Option<&DiagnosticDisplayText>) -> Self {
        Self {
            message: text.map(|text| sanitize_diagnostic_text(&text.message)),
            help: text
                .and_then(|text| text.help.as_ref())
                .map(|help| sanitize_diagnostic_text(help)),
        }
    }

    /// `None` selects identity-only output; an empty present message remains present.
    fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    /// Help is absent when no prose was selected, even if the original diagnostic had help.
    fn help(&self) -> Option<&str> {
        self.help.as_deref()
    }
}

/// Choose localized prose or compact output without mutating diagnostic identity.
///
/// `None` means omit both message and help. Missing placeholder values become a visible note
/// on base prose; malformed template syntax propagates as an error. The `PKG001` catch-all and
/// uncatalogued `CODEGEN001` backend envelope retain base prose.
fn diagnostic_display_text(
    diag: &Diagnostic,
    pack: Option<&LocalePack>,
) -> Result<Option<DiagnosticDisplayText>, DiagnosticTemplateRenderError> {
    let effective_code = diag.effective_code();
    let is_flat = effective_code.is_some_and(radix_diagnostics::is_flat_diagnostic_code);
    let is_pkg_envelope = matches!(
        diag.diagnostic_id(),
        Some(
            radix_diagnostics::DiagnosticId::PackageBuildFailed
                | radix_diagnostics::DiagnosticId::PackageFeatureNotYet
                | radix_diagnostics::DiagnosticId::DeviceDescriptorInvalid
        )
    );
    let is_codegen_envelope = matches!(
        diag.diagnostic_id(),
        Some(
            radix_diagnostics::DiagnosticId::CodegenSourceReemissionFailed
                | radix_diagnostics::DiagnosticId::CodegenUnsupportedNotYet
        )
    );
    // Uncatalogued package and codegen envelope diagnostics carry their specific detail in
    // `diag.message`; do not replace them with generic `E0470`/`E0002`/`E1741`/`E1747`/`E1765` rows.
    let pack = pack.filter(|_| !is_pkg_envelope && !(is_codegen_envelope && diag.phase == DiagnosticPhase::Codegen));
    if let Some(pack) = pack {
        match pack.render_diagnostic_text(diag) {
            Ok(Some(rendered)) => {
                return Ok(Some(DiagnosticDisplayText { message: rendered.message, help: rendered.help }));
            }
            Ok(None) => {}
            // Missing named facts are a reporting defect, not a reason to hide the original
            // diagnostic. Keep base prose and identify the placeholder rather than aborting
            // the whole batch or silently pretending the localized template succeeded.
            Err(DiagnosticTemplateRenderError::MissingPlaceholder { code, field, placeholder }) => {
                let field = match field {
                    TemplateField::Message => "message",
                    TemplateField::Help => "help",
                };
                return Ok(Some(DiagnosticDisplayText {
                    message: format!(
                        "{} [locale pack template missing placeholder: {code}.{field} {{{placeholder}}}]",
                        diag.message
                    ),
                    help: diag.help.clone(),
                }));
            }
            Err(err) => return Err(err),
        }
    }

    // Package and codegen envelopes carry their specific failure in the base prose.
    if effective_code.is_none()
        || (diag.phase == DiagnosticPhase::Codegen && (!is_flat || is_codegen_envelope))
        || is_pkg_envelope
    {
        return Ok(Some(DiagnosticDisplayText {
            message: diag.message.clone(),
            help: diag.help.clone(),
        }));
    }

    Ok(None)
}

/// Map informational diagnostics to ariadne advice rather than misclassifying them as warnings.
fn report_kind(severity: Severity) -> ReportKind<'static> {
    match severity {
        Severity::Error => ReportKind::Error,
        Severity::Warning => ReportKind::Warning,
        Severity::Info => ReportKind::Advice,
    }
}

/// Keep source-label color aligned with severity independently of localized text.
fn label_color(severity: Severity) -> Color {
    match severity {
        Severity::Error => Color::Red,
        Severity::Warning => Color::Yellow,
        Severity::Info => Color::Blue,
    }
}

/// Use fixed English severity tokens for deterministic plain/expanded record structure.
fn severity_name(severity: Severity) -> &'static str {
    match severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "info",
    }
}

/// Match display filenames literally, with first-match precedence; missing sources are valid
/// for backend/filesystem failures and yield empty text without rewriting the diagnostic span.
fn source_for_diagnostic<'a>(diag: &Diagnostic, sources: &'a [(String, String)]) -> &'a str {
    sources
        .iter()
        .find(|(name, _)| name == &diag.file)
        .map_or("", |(_, content)| content.as_str())
}

/// Combine optional identity and prose without inventing prose for compact diagnostics.
fn pretty_report_message(label: Option<&str>, message: Option<&str>) -> String {
    match (label, message) {
        (Some(label), Some(message)) => format!("[{label}] {message}"),
        (Some(label), None) => format!("[{label}]"),
        (None, Some(message)) => message.to_owned(),
        (None, None) => String::new(),
    }
}

/// Keep identity, location, and prose in a deterministic shape, including compact-only reports.
fn plain_header(severity: &str, label: Option<&str>, location: &str, message: Option<&str>) -> String {
    match (label, message) {
        // A file-less diagnostic has no location; leave the slot out rather than
        // printing an empty `: :` between the identity and the message.
        (Some(label), Some(message)) if location.is_empty() => format!("{severity}[{label}]: {message}"),
        (Some(label), Some(message)) => format!("{severity}[{label}]: {location}: {message}"),
        (Some(label), None) => format!("{severity}[{label}]: {location}"),
        (None, Some(message)) => format!("{severity}: {location}: {message}"),
        (None, None) => format!("{severity}: {location}"),
    }
}

/// Build the developer header with explicit ownership fields, not inferred source locations.
fn expanded_header(severity: &str, label: &str, phase: impl std::fmt::Display, file: &str, span: &str) -> String {
    format!("{severity}[{label}] {phase} {file}\nphase: {phase}\nfile: {file}\nspan: {span}")
}

/// Format one structured fix as a single sanitized preview line, or `None` when it has no edits.
fn render_fix_summary(fix: &DiagnosticFix) -> Option<String> {
    if fix.edits.is_empty() {
        return None;
    }
    let edits = fix
        .edits
        .iter()
        .map(|edit| {
            let clean = sanitize_snippet_text(&edit.replacement);
            format!("{}..{} => `{clean}`", edit.span.start, edit.span.end)
        })
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!("fix ({}): {edits}", fix.applicability.label()))
}

/// Longest SGR parameter run the rendered-output sanitizer passes intact.
const MAX_SGR_PARAMS: usize = 32;

/// Isolate only renderer-owned boundaries, after escaping source-supplied controls.
fn display_snippet(text: &str, interactive: bool) -> String {
    let safe = sanitize_snippet_text(text);
    if interactive {
        format!("\u{2068}{safe}\u{2069}")
    } else {
        safe
    }
}

/// Escape C0/C1/DEL and bidi controls in source-derived snippet text as
/// `U+XXXX` (the `diagnostic_char` shape) before terminal output.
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

/// Escape C0/C1/DEL and bidi controls in ariadne's rendered report while passing
/// bounded, syntactically valid SGR sequences and layout newlines through intact.
/// This recognizes sequence shape, not provenance: source-supplied SGR can also survive. Every
/// other escape use (OSC, cursor movement, device queries) loses its ESC.
fn sanitize_rendered_output(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(ch) = rest.chars().next() {
        let sgr_len = if ch == '\u{1B}' { sgr_sequence_len(rest) } else { 0 };
        if sgr_len > 0 {
            out.push_str(&rest[..sgr_len]);
            rest = &rest[sgr_len..];
            continue;
        }
        if ch != '\n' && (ch.is_control() || is_bidi_control(ch)) {
            write!(out, "U+{:04X}", ch as u32).ok();
        } else {
            out.push(ch);
        }
        rest = &rest[ch.len_utf8()..];
    }
    out
}

/// Length of a well-formed SGR sequence (`ESC [ <digits/;> m`) at the start of
/// `text`, or 0 when the ESC begins anything else, exceeds `MAX_SGR_PARAMS` parameter bytes,
/// or is unterminated. Counting digits and semicolons bounds what may bypass control escaping.
fn sgr_sequence_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&0x1B) || bytes.get(1) != Some(&b'[') {
        return 0;
    }
    let mut params = 0;
    let mut i = 2;
    while i < bytes.len() {
        match bytes[i] {
            b'0'..=b'9' | b';' => {
                params += 1;
                i += 1;
            }
            b'm' => return if params <= MAX_SGR_PARAMS { i + 1 } else { 0 },
            _ => return 0,
        }
    }
    0
}

/// Escape bidi formatting controls in selected message/help without altering ordinary whitespace.
///
/// Unlike snippet/final-report sanitization, this leaves other controls intact; callers should
/// not treat the returned string as fully terminal-sanitized.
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

/// Recognize directional marks, embeddings, overrides, and isolates that could spoof visual order.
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

#[cfg(test)]
#[path = "render_test.rs"]
mod tests;
