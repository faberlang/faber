//! Diagnostic-code reference lookup and rendering for `faber explain`.
//!
//! Unlike language-term lookup in `explain`, this reads message/help templates from locale packs,
//! not exempla. A trimmed flat code selects exactly one row; a missing row never falls back to
//! another locale. Templates are rendered for a reader, not for a diagnostic instance: a
//! placeholder that names a keyword, type, or intrinsic row (`{redde}`) takes the supplying pack's
//! spelling, exactly as a live diagnostic renders it, while a placeholder the pack cannot resolve
//! (`{context}`, `{keyword}`) is a value the reporting site fills, so it renders as `<name>` and is
//! listed in a page section instead of leaving braces. The original query and supplying pack ID
//! accompany the owned explanation so renderers need no compiler arenas or source spans.
//!
//! Supplied-pack lookup is pure. Embedded lookup uses `package/embedded_locale.rs` to clone a
//! cached pack or decode and cache a successful load; concurrent misses can decode more than once.
//! It defaults to `en` and reports invalid locale/load/identity failures as `ExplainError`;
//! syntax or row misses return `None`. This module never performs compiler analysis or formats
//! a live diagnostic. No files, processes, or terminal output are involved. The binary's
//! `commands/explain.rs` selects `--diagnostics-locale`, prints output, and chooses exit status;
//! `--locale` controls language-term lookup instead. The renderers here only return strings.

use crate::io_buf::writeln_buf;
use crate::package::{EMBEDDED_LOCALE_IDS, load_embedded_locale_pack};
use radix::module::diagnostics::{Severity, is_flat_diagnostic_code, lookup_by_code};
use radix::module::locale::{DiagnosticTemplate, LocalePack};
use serde::Serialize;

/// Error type for corpus parsing, validation, and rendering failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplainError {
    /// Human-readable diagnostic with source filename when available.
    pub message: String,
}

impl ExplainError {
    /// Keep error text owned across parsing, projection, and rendering boundaries.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ExplainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ExplainError {}

/// Diagnostic reference default, independent of package reader-locale discovery.
const DEFAULT_READER_LOCALE: &str = "en";

/// Validated, trimmed flat diagnostic code key; never case-normalized.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DiagnosticLookupKey {
    /// Case-sensitive flat `[EWI]nnnn` or runtime `ERRnnn` code.
    code: String,
}

/// Owned diagnostic reference text resolved from one exact locale-pack row.
///
/// Lookup constructors render the row's templates for a reader rather than formatting a
/// diagnostic instance: pack-owned word placeholders take the pack's spelling, and call-site
/// value placeholders become `<name>` and are recorded in [`Self::site_fields`]. The query is
/// retained as supplied, but the code comes from the trimmed lookup key. Public fields may also
/// be supplied directly; renderers do not revalidate them or escape terminal control characters
/// in plain output. JSON serialization escapes strings normally.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticExplanation {
    /// Original query supplied by the user.
    pub query: String,

    /// Stable diagnostic code (`E0001`, `W0001`, `I0001`, or runtime `ERR001`).
    pub code: String,

    /// ID of the reader pack supplying the message catalog, not a source file's reader locale
    /// or a locale inferred from the query.
    pub locale: String,

    /// Reader-facing message: pack-owned word placeholders are spelled by the supplying pack, and
    /// each unresolved value placeholder appears as `<name>`.
    pub message: String,

    /// Reader-facing help copied from the selected row; `None` means that row defines no help.
    /// `None` is omitted from JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,

    /// Value-field names the reporting site supplies, in first-appearance order across message
    /// then help. Each is rendered as `<name>`. Plain output lists them; JSON omits this field
    /// because its text already carries the markers.
    #[serde(skip)]
    pub site_fields: Vec<String>,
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

    /// Reader-facing message from the row, with pack spellings substituted and unresolved
    /// value fields marked as `<name>`.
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
    /// Render the chosen row's templates and copy provenance before releasing the decoded pack.
    fn from_template(
        query: &str,
        key: &DiagnosticLookupKey,
        pack: &LocalePack,
        template: &DiagnosticTemplate,
    ) -> Self {
        let message = render_reference_template(pack, &template.message);
        let help = template
            .help
            .as_deref()
            .map(|help| render_reference_template(pack, help));
        let mut site_fields = message.site_fields;
        for field in help.iter().flat_map(|help| help.site_fields.iter()) {
            if !site_fields.contains(field) {
                site_fields.push(field.clone());
            }
        }
        Self {
            query: query.to_owned(),
            code: key.code.clone(),
            locale: pack.metadata.id.clone(),
            message: message.text,
            help: help.map(|help| help.text),
            site_fields,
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
/// loading or validating the locale. A missing code never falls back to another row.
/// Success returns rendered reference text and preserves the original, untrimmed query. Embedded
/// IDs are exact and case-sensitive after trimming; aliases and fallback packs are not consulted.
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
/// `None` means invalid query syntax or a missing code. Does not consult pack fallback locales
/// and does not widen the query to another row. Renders the row's templates with this pack and
/// copies the pack's ID; the caller is responsible for providing the intended pack. Unlike embedded lookup, no comparison between a requested locale ID and
/// `pack.metadata.id` is possible here.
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
/// Prints the reader-facing message/help text supplied by the explanation, with four-space
/// indentation on each physical line. When the reporting site supplies value fields, a SITE
/// FIELDS section names their `<name>` markers so a page never leaves a raw template brace. Help
/// is omitted only for `None`; `Some("")` still produces a HELP section. Lines are split with
/// `str::lines`, so CRLF is normalized and trailing line terminators are not copied verbatim.
/// Does not wrap prose; returns a newline-terminated page.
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

    if !explanation.site_fields.is_empty() {
        let markers = explanation
            .site_fields
            .iter()
            .map(|field| format!("<{field}>"))
            .collect::<Vec<_>>()
            .join(", ");
        let note = format!("{markers}: supplied where the diagnostic is reported");
        section(&mut out, "SITE FIELDS", [note.as_str()]);
    }

    let lookup = format!("code: {}", explanation.code);
    section(&mut out, "LOOKUP", [lookup.as_str()]);
    out
}

/// Render one diagnostic explanation as pretty JSON, without a trailing newline or I/O.
///
/// Preserves the original query, selected code, pack ID, and the same reader-facing message/help
/// text the plain page shows. Absent help is omitted and `site_fields` is not serialized, since
/// the text already marks those fields, according to [`DiagnosticExplanation`]'s serialization
/// rules.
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
            message: render_reference_template(pack, &template.message).text,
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

/// Reader-facing text for one pack template, plus the value fields it leaves to the
/// reporting site.
struct ReferenceText {
    /// Template text with pack-owned spellings substituted and each site field as `<name>`.
    text: String,

    /// Value-field names in first-appearance order, without duplicates.
    site_fields: Vec<String>,
}

/// Render a template for a reference surface that has no diagnostic instance.
///
/// A placeholder naming a keyword, type, or intrinsic row uses the supplying pack's spelling,
/// with the same precedence live diagnostics apply. A placeholder the pack cannot resolve is a
/// value the reporting site supplies, so it renders as `<name>` and is recorded in `site_fields`.
/// An optional `{?name|prefix|suffix}` fragment is omitted when its name has no spelling, as live
/// rendering omits an absent optional argument. `{{` stays the literal-brace escape. An unclosed
/// `{`, a lone `}`, and an empty or positional name are copied verbatim, which validated packs
/// cannot produce.
fn render_reference_template(pack: &LocalePack, template: &str) -> ReferenceText {
    let mut text = String::with_capacity(template.len());
    let mut site_fields = Vec::new();
    let mut rest = template;

    while let Some(start) = rest.find('{') {
        text.push_str(&rest[..start]);
        let after_open = &rest[start + 1..];
        if let Some(literal) = after_open.strip_prefix('{') {
            text.push('{');
            rest = literal;
            continue;
        }
        let Some(end) = after_open.find('}') else {
            text.push_str(&rest[start..]);
            rest = "";
            break;
        };
        render_reference_placeholder(pack, &after_open[..end], &mut text, &mut site_fields);
        rest = &after_open[end + 1..];
    }

    text.push_str(rest);
    ReferenceText { text, site_fields }
}

/// Append one placeholder's substitution, its optional fragment, or its site-field marker.
fn render_reference_placeholder(
    pack: &LocalePack,
    placeholder: &str,
    text: &mut String,
    site_fields: &mut Vec<String>,
) {
    let (optional, name, prefix, suffix) = match placeholder.strip_prefix('?') {
        Some(optional) => {
            let mut parts = optional.splitn(3, '|');
            (
                true,
                parts.next().unwrap_or_default(),
                parts.next().unwrap_or_default(),
                parts.next().unwrap_or_default(),
            )
        }
        None => (false, placeholder, "", ""),
    };

    if name.is_empty() || name.chars().all(|ch| ch.is_ascii_digit()) {
        text.push('{');
        text.push_str(placeholder);
        text.push('}');
        return;
    }
    if let Some(spelling) = pack.template_placeholder_spelling(name) {
        text.push_str(prefix);
        text.push_str(&spelling);
        text.push_str(suffix);
        return;
    }
    if optional {
        return;
    }
    if !site_fields.iter().any(|field| field == name) {
        site_fields.push(name.to_owned());
    }
    text.push('<');
    text.push_str(name);
    text.push('>');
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

/// Recognize runtime fault codes (`ERR` followed by 3 ASCII digits, pending prior work).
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
