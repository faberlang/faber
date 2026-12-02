//! Diagnostic-code reference lookup and rendering for `faber explain`.
//!
//! Unlike language-term lookup in `explain`, this reads message/help templates from locale packs,
//! not exempla. A trimmed code or `code.issue` query selects exactly one row; a missing issue does
//! not fall back to the code row or another locale. Placeholders remain literal because there is no
//! diagnostic instance supplying arguments. The original query and supplying pack ID accompany the
//! owned explanation so renderers need no compiler arenas or source spans.
//!
//! Supplied-pack lookup is pure. Embedded lookup uses `package/embedded_locale.rs` to clone a
//! cached pack or decode and cache a successful load; concurrent misses can decode more than once.
//! It defaults to `en` and reports invalid locale/load/identity failures as `ExplainError`;
//! syntax or row misses return `None`. This module never performs compiler analysis or formats
//! a live diagnostic. No files, processes, or terminal output are involved. The binary's
//! `commands/explain.rs` selects `--diagnostics-locale`, prints output, and chooses exit status;
//! `--locale` controls language-term lookup instead. The renderers here only return strings.

use crate::explain::ExplainError;
use crate::io_buf::writeln_buf;
use crate::package::{EMBEDDED_LOCALE_IDS, load_embedded_locale_pack};
use radix::module::diagnostics::{Severity, is_flat_diagnostic_code, lookup_by_code};
use radix::module::locale::{DiagnosticTemplate, LocalePack};
use serde::Serialize;

/// Diagnostic reference default, independent of package reader-locale discovery.
const DEFAULT_READER_LOCALE: &str = "en";

/// Validated, trimmed flat diagnostic code key; never case-normalized.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DiagnosticLookupKey {
    /// Case-sensitive flat `[EWI]nnnn` or runtime `ERRnnn` code.
    code: String,
}

/// Owned diagnostic reference templates resolved from one exact locale-pack row.
///
/// Lookup constructors preserve placeholders rather than formatting a diagnostic instance. The
/// query is retained as supplied, but code and issue come from the trimmed lookup key. Public
/// fields may also be supplied directly; renderers do not revalidate them or escape terminal
/// control characters in plain output. JSON serialization escapes strings normally.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticExplanation {
    /// Original query supplied by the user.
    pub query: String,

    /// Stable diagnostic code (`E0001`, `W0001`, `I0001`, or runtime `ERR001`).
    pub code: String,

    /// ID of the reader pack supplying the message catalog, not a source file's reader locale
    /// or a locale inferred from the query.
    pub locale: String,

    /// Pack-owned message template. Placeholder braces are kept when the explanation is not tied to
    /// a concrete diagnostic instance.
    pub message: String,

    /// Help template copied from the selected row; `None` means that row defines no help.
    /// `None` is omitted from JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
}

/// Summary row for one diagnostic code in `faber explain --codes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticCodeSummary {
    /// Stable diagnostic code (`E0001`, `W0001`, `I0001`, or runtime `ERR001`).
    pub code: String,

    /// Default severity label (`error`, `warning`, `info`) when registered in the central
    /// `[EWI]nnnn` registry; omitted from JSON for runtime fault codes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub severity: Option<&'static str>,

    /// Pack-owned message template (placeholders remain literal).
    pub message: String,

    /// Whether the row defines a `help` template.
    pub has_help: bool,
}

/// Sorted list of all diagnostic codes available in a locale pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticCodeList {
    /// ID of the locale pack supplying the message catalog.
    pub locale: String,

    /// Diagnostic code entries sorted ascending by code.
    pub codes: Vec<DiagnosticCodeSummary>,
}

fn severity_label(severity: Severity) -> &'static str {
    match severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "info",
    }
}

impl DiagnosticExplanation {
    /// Copy the chosen row and its provenance before releasing the decoded pack.
    fn from_template(
        query: &str,
        key: &DiagnosticLookupKey,
        pack: &LocalePack,
        template: &DiagnosticTemplate,
    ) -> Self {
        Self {
            query: query.to_owned(),
            code: key.code.clone(),
            locale: pack.metadata.id.clone(),
            message: template.message.clone(),
            help: template.help.clone(),
        }
    }

    /// Return the flat lookup key for this diagnostic.
    pub fn lookup_key(&self) -> String {
        self.code.clone()
    }
}

/// Return whether `query` has flat diagnostic-code lookup syntax (`[EWI]nnnn` or `ERRnnn`).
pub fn is_diagnostic_query(query: &str) -> bool {
    DiagnosticLookupKey::parse(query).is_some()
}

/// Resolve a diagnostic explanation from an embedded reader pack.
///
/// `locale: None` selects `en`, not the current package's reader locale. Explicit locale text is
/// trimmed. `Ok(None)` means invalid query syntax or no exact row; invalid syntax returns before
/// loading or validating the locale. A missing issue never falls back to the code-level row.
/// Success returns owned templates and preserves the original, untrimmed query. Embedded IDs
/// are exact and case-sensitive after trimming; aliases and fallback packs are not consulted.
/// Successful pack loads may populate the process cache, but explanations themselves are not
/// cached. No package discovery or filesystem reads occur.
///
/// # Errors
///
/// Returns [`ExplainError`] if the reader locale is empty or its embedded pack cannot be loaded, or
/// the loaded pack ID differs from the requested locale.
pub fn lookup_embedded_diagnostic(
    query: &str,
    locale: Option<&str>,
) -> Result<Option<DiagnosticExplanation>, ExplainError> {
    let Some(key) = DiagnosticLookupKey::parse(query) else {
        return Ok(None);
    };
    let locale = locale.unwrap_or(DEFAULT_READER_LOCALE);
    let pack = load_embedded_reader_pack(locale)?;
    Ok(resolve_diagnostic_row(query, &pack, &key))
}

/// Resolve an exact diagnostic row from an already loaded reader pack, without I/O.
///
/// `None` means invalid query syntax, missing code, or missing issue. Does not consult pack
/// fallback locales or inherit code-level templates for issue queries. Copies templates and the
/// pack's ID; the caller is responsible for providing the intended pack. Unlike embedded lookup,
/// no comparison between a requested locale ID and `pack.metadata.id` is possible here.
pub fn lookup_diagnostic_in_pack(query: &str, pack: &LocalePack) -> Option<DiagnosticExplanation> {
    let key = DiagnosticLookupKey::parse(query)?;
    resolve_diagnostic_row(query, pack, &key)
}

/// Resolve one flat diagnostic row directly from `pack.diagnostics`.
fn resolve_diagnostic_row(
    query: &str,
    pack: &LocalePack,
    key: &DiagnosticLookupKey,
) -> Option<DiagnosticExplanation> {
    let selected = pack.diagnostics.get(&key.code)?;
    Some(DiagnosticExplanation::from_template(
        query, key, pack, selected,
    ))
}

/// Render a manual-page-style diagnostic explanation without terminal styling or I/O.
///
/// Keeps message/help placeholders literal, with four-space indentation on each physical line.
/// Help is omitted only for `None`; `Some("")` still produces a HELP section. Lines are split
/// with `str::lines`, so CRLF is normalized and trailing line terminators are not copied verbatim.
/// Does not substitute arguments or wrap prose; returns a newline-terminated page.
pub fn render_plain(explanation: &DiagnosticExplanation) -> String {
    let lookup_key = explanation.lookup_key();
    let mut out = String::new();
    header(&mut out, &lookup_key);
    let name = format!("{} - diagnostic {}", lookup_key, explanation.message);
    section(&mut out, "NAME", [name.as_str()]);
    section(&mut out, "KIND", ["diagnostic"]);
    section(&mut out, "READER LOCALE", [explanation.locale.as_str()]);
    section(&mut out, "MESSAGE", [explanation.message.as_str()]);

    if let Some(help) = explanation.help.as_deref() {
        section(&mut out, "HELP", [help]);
    }

    let lookup = format!("code: {}", explanation.code);
    section(&mut out, "LOOKUP", [lookup.as_str()]);
    out
}

/// Render one diagnostic explanation as pretty JSON, without a trailing newline or I/O.
///
/// Preserves the original query, selected code/issue, pack ID, and unexpanded templates. Absent
/// issue/help fields are omitted according to [`DiagnosticExplanation`]'s serialization rules.
///
/// # Errors
///
/// Returns [`ExplainError`] if the explanation cannot be serialized as JSON.
pub fn render_json(explanation: &DiagnosticExplanation) -> Result<String, ExplainError> {
    serde_json::to_string_pretty(explanation)
        .map_err(|err| ExplainError::new(format!("failed to render diagnostic JSON: {err}")))
}

/// List all diagnostic codes from an embedded locale pack without compiling source.
///
/// `locale: None` defaults to `en`, independent of the current package's reader locale.
///
/// # Errors
///
/// Returns [`ExplainError`] if the requested locale is empty, unknown, or fails to load.
pub fn list_embedded_diagnostics(locale: Option<&str>) -> Result<DiagnosticCodeList, ExplainError> {
    let locale = locale.unwrap_or(DEFAULT_READER_LOCALE);
    let pack = load_embedded_reader_pack(locale)?;
    Ok(list_diagnostics_in_pack(&pack))
}

/// List all diagnostic codes present in an already-loaded locale pack, sorted by code.
#[must_use]
pub fn list_diagnostics_in_pack(pack: &LocalePack) -> DiagnosticCodeList {
    let mut codes = pack
        .diagnostics
        .iter()
        .map(|(code, template)| DiagnosticCodeSummary {
            code: code.clone(),
            severity: lookup_by_code(code).map(|entry| severity_label(entry.severity)),
            message: template.message.clone(),
            has_help: template.help.is_some(),
        })
        .collect::<Vec<_>>();
    codes.sort_by(|left, right| left.code.cmp(&right.code));
    DiagnosticCodeList {
        locale: pack.metadata.id.clone(),
        codes,
    }
}

/// Render a diagnostic code list as aligned plain text without terminal styling or I/O.
#[must_use]
pub fn render_code_list_plain(list: &DiagnosticCodeList) -> String {
    let mut out = String::new();
    writeln_buf(
        &mut out,
        format_args!(
            "Diagnostic codes ({} entries, locale: {}):",
            list.codes.len(),
            list.locale
        ),
    );
    let width = list
        .codes
        .iter()
        .map(|entry| entry.code.len())
        .max()
        .unwrap_or(5);
    for entry in &list.codes {
        let first_line = entry.message.lines().next().unwrap_or("");
        writeln_buf(
            &mut out,
            format_args!("  {:width$}  {first_line}", entry.code),
        );
    }
    out
}

/// Render a diagnostic code list as pretty JSON, without a trailing newline or I/O.
///
/// # Errors
///
/// Returns [`ExplainError`] if the list cannot be serialized as JSON.
pub fn render_code_list_json(list: &DiagnosticCodeList) -> Result<String, ExplainError> {
    serde_json::to_string_pretty(list).map_err(|err| {
        ExplainError::new(format!("failed to render diagnostic code list JSON: {err}"))
    })
}

/// Reject blank/unknown locales and verify identity so explanations cannot silently use a
/// differently identified pack. Unknown IDs fail without falling back to English. Lists available
/// embedded IDs in load-error guidance; trimming happens here, not in the shared loader.
fn load_embedded_reader_pack(locale: &str) -> Result<LocalePack, ExplainError> {
    if locale.trim().is_empty() {
        return Err(ExplainError::new("--locale must not be empty"));
    }
    let locale = locale.trim();
    let pack = load_embedded_locale_pack(locale).map_err(|err| {
        ExplainError::new(format!(
            "failed to load reader locale '{locale}': {err}\n\
             next action: choose one of the embedded reader locales ({})",
            EMBEDDED_LOCALE_IDS.join(", ")
        ))
    })?;
    if pack.metadata.id != locale {
        return Err(ExplainError::new(format!(
            "reader locale '{locale}' selected embedded pack with id '{}'",
            pack.metadata.id
        )));
    }
    Ok(pack)
}

impl DiagnosticLookupKey {
    /// Accept flat `[EWI]nnnn` compiler diagnostic codes and runtime `ERRnnn` fault codes only.
    fn parse(query: &str) -> Option<Self> {
        let code = query.trim();
        if is_flat_diagnostic_code(code) || is_runtime_fault_code(code) {
            Some(Self {
                code: code.to_owned(),
            })
        } else {
            None
        }
    }
}

/// Recognize runtime fault codes (`ERR` followed by 3 ASCII digits, pending #7578).
fn is_runtime_fault_code(code: &str) -> bool {
    let Some(digits) = code.strip_prefix("ERR") else {
        return false;
    };
    digits.len() == 3 && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Center a byte-counted manual-page heading when it fits; long keys use a compact fallback rather
/// than underflowing the padding calculation. This is not Unicode display-width layout.
fn header(out: &mut String, lookup_key: &str) {
    let page = format!("{}(7)", lookup_key.to_uppercase());
    let center = "Faber Diagnostic Reference";
    let width = 78usize;
    let fixed = page.len() * 2 + center.len();
    if fixed + 2 > width {
        writeln_buf(out, format_args!("{page}  {center}"));
        out.push('\n');
        return;
    }

    let spaces = width - fixed;
    let left_spaces = spaces / 2;
    let right_spaces = spaces - left_spaces;
    writeln_buf(
        out,
        format_args!(
            "{}{}{}{}{}",
            page,
            " ".repeat(left_spaces),
            center,
            " ".repeat(right_spaces),
            page
        ),
    );
    out.push('\n');
}

/// Indent every physical line while retaining blank separators between manual sections.
fn section<I, S>(out: &mut String, title: &str, lines: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    writeln_buf(out, title);
    for line in lines {
        for part in line.as_ref().lines() {
            writeln_buf(out, format_args!("    {part}"));
        }
    }
    out.push('\n');
}
