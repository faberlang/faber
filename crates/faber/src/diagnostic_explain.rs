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

/// Validated, trimmed transport key; code/issue spelling is never case-normalized.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DiagnosticLookupKey {
    /// Case-sensitive code matching the uppercase-ASCII/digit transport grammar.
    code: String,
    /// One exact child-row key; `None` requests the code row, never an implicit default issue.
    issue: Option<String>,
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

    /// Stable diagnostic code such as `SEM010`.
    pub code: String,

    /// Exact issue row selected under the code; `None` means the code-level row was requested.
    /// Omitted from JSON when absent, rather than serialized as null.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub issue: Option<String>,

    /// ID of the reader pack supplying the message catalog, not a source file's reader locale
    /// or a locale inferred from the query.
    pub locale: String,

    /// Pack-owned message template. Placeholder braces are kept when the explanation is not tied to
    /// a concrete diagnostic instance.
    pub message: String,

    /// Help template copied from the selected row; `None` means that row defines no help. Issue
    /// lookup does not inherit help from the parent code row. `None` is omitted from JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
}

/// Summary row for one diagnostic code in `faber explain --codes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticCodeSummary {
    /// Stable diagnostic code (`E0001`, `W0001`, `I0001`, `ERR001`, or legacy prefix code).
    pub code: String,

    /// Default severity label (`error`, `warning`, `info`) when registered in the central
    /// `[EWI]nnnn` registry; omitted from JSON for legacy or runtime codes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub severity: Option<&'static str>,

    /// Pack-owned message template (placeholders remain literal).
    pub message: String,

    /// Whether the code-level row defines a `help` template.
    pub has_help: bool,

    /// Number of nested legacy `.issue` rows under this code; omitted from JSON when zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub issue_count: usize,
}

/// Sorted list of all diagnostic codes available in a locale pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticCodeList {
    /// ID of the locale pack supplying the message catalog.
    pub locale: String,

    /// Diagnostic code entries sorted ascending by code.
    pub codes: Vec<DiagnosticCodeSummary>,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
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
            issue: key.issue.clone(),
            locale: pack.metadata.id.clone(),
            message: template.message.clone(),
            help: template.help.clone(),
        }
    }

    /// Reconstruct `code.issue`, or just `code` when no issue was selected.
    ///
    /// Rebuilds from `code` and `issue` without reading `query` or validating public fields.
    /// In particular, a manually constructed `Some("")` issue produces a trailing dot rather
    /// than reverting to a code-only key.
    pub fn lookup_key(&self) -> String {
        match self.issue.as_deref() {
            Some(issue) => format!("{}.{}", self.code, issue),
            None => self.code.clone(),
        }
    }
}

/// Return whether `query` has diagnostic-code lookup syntax, not whether a row exists.
///
/// Surrounding whitespace is ignored. A code starts with an ASCII uppercase letter, contains at
/// least one ASCII digit, and otherwise contains only uppercase ASCII letters/digits. One optional
/// `.` introduces a nonempty issue of lowercase ASCII letters, digits, and underscores; another
/// dot is invalid. Issues may start with a digit or underscore. No fixed prefix or code length is
/// required, and matching syntax does not validate the selected locale.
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

/// Require a child row when an issue was requested; broader prose would hide a misspelled key.
fn resolve_diagnostic_row(
    query: &str,
    pack: &LocalePack,
    key: &DiagnosticLookupKey,
) -> Option<DiagnosticExplanation> {
    if let Some(code_template) = pack.diagnostics.get(&key.code) {
        let selected = match key.issue.as_deref() {
            Some(issue) => code_template.issues.get(issue)?,
            None => code_template,
        };
        return Some(DiagnosticExplanation::from_template(
            query, key, pack, selected,
        ));
    }
    let id = radix::module::diagnostics::lookup_by_legacy(&key.code, key.issue.as_deref())?;
    let selected = pack.diagnostics.get(id.code())?;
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

    let mut lookup = vec![format!("code: {}", explanation.code)];
    if let Some(issue) = explanation.issue.as_deref() {
        lookup.push(format!("issue: {issue}"));
    }
    let lookup = lookup.join("\n");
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
            issue_count: template.issues.len(),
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
    /// Reject malformed keys without consulting a catalog; keep the code/issue namespaces exact.
    fn parse(query: &str) -> Option<Self> {
        let query = query.trim();
        if query.is_empty() {
            return None;
        }
        // Split only once: validation of the entire remainder rejects extra dots rather than
        // treating nested issue paths as an alternate lookup or falling back to a parent.
        let (code, issue) = match query.split_once('.') {
            Some((code, issue)) if !issue.is_empty() => (code, Some(issue)),
            Some(_) => return None,
            None => (query, None),
        };
        if !is_diagnostic_code(code) {
            return None;
        }
        // Standardized flat `[EWI]nnnn` codes have no `.issue` sub-rows; reject dotted
        // queries against them so `faber explain E0412.foo` never masquerades as a valid key.
        if issue.is_some() && is_flat_diagnostic_code(code) {
            return None;
        }
        if let Some(issue) = issue
            && !is_diagnostic_issue(issue)
        {
            return None;
        }
        Some(Self {
            code: code.to_owned(),
            issue: issue.map(str::to_owned),
        })
    }
}

/// Recognize the shared uppercase/digit code shape without hard-coding a compiler phase prefix.
fn is_diagnostic_code(code: &str) -> bool {
    let mut chars = code.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_uppercase()
        && code.chars().any(|ch| ch.is_ascii_digit())
        && code
            .chars()
            .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit())
}

/// Check issue characters; the key parser separately excludes an empty issue.
fn is_diagnostic_issue(issue: &str) -> bool {
    issue
        .chars()
        .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_')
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
