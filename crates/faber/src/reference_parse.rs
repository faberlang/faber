//! Extract help-entry metadata, prose, and examples from exempla `.fab` source strings.
//!
//! `crate::reference` selects a file and term from the ownership table; this module returns an
//! owned [`crate::explain::Entry`] with structured frontmatter fields and a rendered body. A file
//! can contribute several entries, but only the entry matching its primary `term` receives its
//! aliases. Ownership, alias lookup, and locale projection do not live here; `crate::explain`
//! performs registry-wide indexing and reference validation after content extraction.
//!
//! Callers supply a path label, UTF-8 source, and selected term; no files are opened. Missing or
//! malformed required metadata, unknown kind spellings, empty syntax/body, and absent recognizable
//! `fab` fences return `ExplainError` with a path label, not a partial entry. Optional fields
//! default as documented below; unknown frontmatter keys, including ownership keys, are ignored.
//!
//! This is not a Faber parser or Markdown validator. It treats leading blank/`#` lines as prose,
//! fences the remaining trimmed source, and normalizes line endings while assembling the body.
//! It does not compile examples, escape embedded fences/locale text, verify grammar IDs, or check
//! alias/related/replacement keys. A valid entry shape is not proof of valid example source.
//! No diagnostics are printed, and no process or external tool is started.

use crate::explain::{Entry, ExplainError, Kind};
use radix::module::driver::split_frontmatter;
use serde::Deserialize;

/// The documented keys of an exemplum's frontmatter. Every field's effect
/// is described below; unknown keys are not rejected here (a corpus file may
/// carry keys for other tools) but they never reach the entry.
#[derive(Debug, Default, Deserialize)]
struct ExemplaFrontmatter {
    /// The exemplum's own primary term; its aliases bind only to it (see
    /// [`entry_from_exempla`]).
    term: Option<String>,
    /// Reference-kind spelling, resolved by `parse_exempla_kind`.
    kind: Option<String>,
    /// Topic bucket shown in listings.
    category: Option<String>,
    /// Whether this term is current syntax; absent means `true`.
    canonical: Option<bool>,
    /// Replacement term for a non-canonical entry; absent is retained as `None`. Registry
    /// construction, not this parser, enforces that a replacement is present and canonical.
    canonical_term: Option<String>,
    /// Reader locale the example source is written in; `en` (the default)
    /// needs no marker. Absent also leaves the extracted source unmarked; other values are
    /// inserted literally without checking that the locale exists.
    locale: Option<String>,
    /// Summary text, required but normalized before validation by trimming and appending
    /// a period. This does not enforce one sentence or nonempty prose.
    summary: Option<String>,
    /// Compact syntax-contract text; required and nonempty after trimming for validation,
    /// but stored verbatim and not parsed as language syntax.
    syntax: Option<String>,
    /// Grammar production IDs the author associates with this entry; empty means none.
    /// These are copied without checking the grammar.
    #[serde(default)]
    grammar: Vec<String>,
    /// Alternate queries that resolve to the primary term.
    #[serde(default)]
    aliases: Vec<String>,
    /// Cross-reference keys, copied in authored order. Empty means no related keys; registry
    /// construction checks that supplied keys exist.
    #[serde(default)]
    related: Vec<String>,
}

/// Parse one exempla file into an explain registry entry.
///
/// `term_override` is the term being explained, taken from the exemplum's
/// `explains` list: one file may explain several terms, and the entry's term
/// is the table's, not necessarily the frontmatter's own `term`. The
/// frontmatter's aliases are kept only when its `term` equals the override —
/// aliases belong to the file's primary term and must not attach to every
/// term the file happens to mention. This function does not require the override to appear in
/// `explains`, so its caller owns that association. `path_label` is only error context.
///
/// Leading blank/`#` lines become prose; the remainder becomes one fenced source example. A
/// non-`en` locale is preserved in synthesized example frontmatter, not used to parse the text.
/// `canonical` defaults to true; absent alias/grammar/related lists are empty. Structured
/// `examples` and `legacy` lists are always empty because examples live in `Entry::body`.
/// The result owns all text and borrows nothing from `source`. Summary normalization appends a
/// period even to empty/whitespace-only text; category and term strings are retained without
/// nonempty checks. Callers needing stronger editorial validation must supply it separately.
///
/// # Errors
///
/// Returns an error when the frontmatter is missing or cannot be split, when it
/// does not parse as TOML, when it lacks the `kind`, `category`, `summary` or
/// `syntax` field, when `kind` is unknown, or when the assembled entry fails
/// local content checks (nonempty syntax/body and a recognizable example fence). Success
/// does not prove registry references resolve or that the example compiles.
pub fn entry_from_exempla(
    path_label: &str,
    source: &str,
    term_override: &str,
) -> Result<Entry, ExplainError> {
    let split = split_frontmatter(source)
        .map_err(|error| ExplainError::new(format!("{path_label}: {error}")))?;

    let Some(frontmatter_text) = split.frontmatter_text else {
        return Err(ExplainError::new(format!(
            "{path_label}: missing +++ frontmatter"
        )));
    };

    let fm: ExemplaFrontmatter = toml::from_str(frontmatter_text)
        .map_err(|error| ExplainError::new(format!("{path_label}: {error}")))?;

    let kind_value = fm
        .kind
        .as_deref()
        .ok_or_else(|| ExplainError::new(format!("{path_label}: frontmatter missing kind")))?;
    let category = fm
        .category
        .ok_or_else(|| ExplainError::new(format!("{path_label}: frontmatter missing category")))?;
    let summary =
        normalize_summary(fm.summary.as_deref().ok_or_else(|| {
            ExplainError::new(format!("{path_label}: frontmatter missing summary"))
        })?);
    let syntax = fm
        .syntax
        .ok_or_else(|| ExplainError::new(format!("{path_label}: frontmatter missing syntax")))?;

    // "en" is the default reader locale, so only a different locale needs a
    // marker on the extracted example.
    let source_locale = fm.locale.filter(|locale| locale != "en");
    let (comment_header, fab_source) = split_header_and_source(split.body);
    let body = build_entry_body(&comment_header, &fab_source, source_locale.as_deref());

    // Aliases are authored against the exemplum's own `term`; when the
    // override names a different term of the same file, the aliases would
    // point at the wrong entry.
    let aliases = if fm.term.as_deref() == Some(term_override) {
        fm.aliases
    } else {
        Vec::new()
    };

    let entry = Entry {
        term: term_override.to_owned(),
        kind: parse_exempla_kind(path_label, kind_value)?,
        category,
        canonical: fm.canonical.unwrap_or(true),
        summary,
        syntax,
        examples: Vec::new(),
        grammar: fm.grammar,
        aliases,
        legacy: Vec::new(),
        canonical_term: fm.canonical_term,
        related: fm.related,
        body,
    };

    validate_exempla_entry(path_label, &entry)?;
    Ok(entry)
}

/// Build a legacy explain entry from a redirect row and its canonical target.
///
/// The caller must pair `canonical` with the matching `canonical_entry`; neither name agreement
/// nor the entry's canonical flag is checked here. Category, syntax, and related keys are cloned;
/// the body uses the first canonical `fab` block, falling back to its whole nonempty body.
/// The result is non-canonical `Kind::Legacy` with `canonical_term = Some(canonical)` and empty
/// alias/grammar/structured-example/legacy lists. Inputs are not mutated, and the returned entry
/// owns its copied strings independently of the canonical entry. Redirect guidance is normalized
/// into the summary, while the body uses a fixed replacement notice rather than that message.
///
/// # Errors
///
/// Returns an error if the constructed entry fails validation: empty syntax or
/// summary after normalization, an empty body, or a body without a recognizable `fab` fence.
/// Errors carry `legacy-redirects.toml:<redirect_term>`; registry-wide validation happens later.
pub fn legacy_entry_from_redirect(
    redirect_term: &str,
    canonical: &str,
    message: &str,
    canonical_entry: &Entry,
) -> Result<Entry, ExplainError> {
    let path_label = format!("legacy-redirects.toml:{redirect_term}");
    let body = legacy_body(redirect_term, canonical, canonical_entry);

    let entry = Entry {
        term: redirect_term.to_owned(),
        kind: Kind::Legacy,
        category: canonical_entry.category.clone(),
        canonical: false,
        summary: normalize_summary(message),
        syntax: canonical_entry.syntax.clone(),
        examples: Vec::new(),
        grammar: Vec::new(),
        aliases: Vec::new(),
        legacy: Vec::new(),
        canonical_term: Some(canonical.to_owned()),
        related: canonical_entry.related.clone(),
        body,
    };

    validate_exempla_entry(&path_label, &entry)?;
    Ok(entry)
}

/// Assemble the entry body: the prose from the comment header, then the
/// example source as a fenced `fab` block. Either part may be absent; the
/// entry validator later refuses a body that is empty or has no recognizable example fence.
/// The example is trimmed before fencing; the prose converter drops blank header lines. Neither
/// route preserves source byte offsets or trivia suitable for compiler presentation side tables.
fn build_entry_body(comment_header: &str, fab_source: &str, locale: Option<&str>) -> String {
    let mut body = String::new();
    let prose = comment_header_to_prose(comment_header);
    if !prose.is_empty() {
        body.push_str(&prose);
        body.push_str("\n\n");
    }

    let fab_source = fab_source.trim();
    if !fab_source.is_empty() {
        let example = with_source_locale_frontmatter(fab_source, locale);
        push_fab_block(&mut body, &example);
    }

    body
}

/// Prefix the example with a source frontmatter when the exemplum declares a
/// non-en reader locale, so the extracted block is a complete file that
/// selects its own reader locale from frontmatter instead of parsing as en.
/// `None` leaves the text unchanged. The caller has already filtered out `en`; this helper
/// interpolates any supplied locale literally, without TOML escaping or locale validation.
fn with_source_locale_frontmatter(source: &str, locale: Option<&str>) -> String {
    match locale {
        Some(locale) => format!("+++\nlocale = \"{locale}\"\n+++\n{source}"),
        None => source.to_owned(),
    }
}

/// Append a fenced `fab` block, guaranteeing a trailing newline inside the
/// fence even when `code` does not end in one. The delimiter is fixed rather than chosen to
/// avoid backticks inside `code`; later extraction stops at the first closing substring.
fn push_fab_block(body: &mut String, code: &str) {
    body.push_str("```fab\n");
    body.push_str(code);
    if !code.ends_with('\n') {
        body.push('\n');
    }
    body.push_str("```\n");
}

/// The body of a redirect entry: one guidance line plus the canonical entry's
/// first example (or its whole body when it has no fenced example), so asking
/// about an old spelling still teaches the current one.
fn legacy_body(redirect_term: &str, canonical: &str, canonical_entry: &Entry) -> String {
    let mut body =
        format!("`{redirect_term}` is not canonical Faber source. Use `{canonical}`.\n\n");
    if let Some(example) = first_fab_block(&canonical_entry.body) {
        push_fab_block(&mut body, example);
    } else if !canonical_entry.body.trim().is_empty() {
        body.push_str(&canonical_entry.body);
    }
    body
}

/// Split an exemplum body into its leading prose header (blank and `#`
/// comment lines) and the Faber source that follows. Everything after the
/// first non-comment, non-blank line is source, including any comment lines
/// that appear later. Joining `str::lines` with `\n` normalizes CRLF and removes the body's
/// final line terminator; this is display extraction, not a lossless source transform.
fn split_header_and_source(body: &str) -> (String, String) {
    let mut header_lines = Vec::new();
    let mut source_lines = Vec::new();
    let mut past_header = false;

    for line in body.lines() {
        let trimmed = line.trim();
        if !past_header && (trimmed.is_empty() || trimmed.starts_with('#')) {
            header_lines.push(line);
            continue;
        }
        past_header = true;
        source_lines.push(line);
    }

    (header_lines.join("\n"), source_lines.join("\n"))
}

/// Unwrap the header's `#` comment markers into plain prose lines, dropping
/// blank lines and any non-comment text. Only the first `#` is stripped, so additional `#`
/// characters remain available as Markdown heading markers. Blank paragraph separators in
/// the original comment header are not preserved.
fn comment_header_to_prose(header: &str) -> String {
    let mut lines = Vec::new();
    for line in header.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix('#') else {
            continue;
        };
        let content = rest.trim_start();
        if !content.is_empty() {
            lines.push(content.to_string());
        }
    }
    lines.join("\n")
}

/// The trimmed code inside the first fenced `fab` block of `body`, or `None`
/// when the opening marker, following newline, or closing marker is missing. Used both to
/// extract examples and to check their presence. This is a substring search, not Markdown
/// parsing: it accepts fence-tag prefixes and does not require nonempty code.
fn first_fab_block(body: &str) -> Option<&str> {
    let start = body.find("```fab")?;
    let code_start = body[start..].find('\n')? + start + 1;
    let code_end = body[code_start..].find("```")? + code_start;
    Some(body[code_start..code_end].trim())
}

/// Trim the summary and append a period unless it already ends in one.
/// This does not enforce a single sentence or nonempty prose: whitespace-only input becomes
/// `.` and other punctuation still receives a trailing period.
fn normalize_summary(summary: &str) -> String {
    let summary = summary.trim().to_owned();
    if summary.ends_with('.') {
        summary
    } else {
        format!("{summary}.")
    }
}

/// Resolve the frontmatter `kind` spelling to a [`Kind`]. Some spellings map
/// onto the same kind (`operator-group` is an operator; `existing-home` a
/// type; `conversio` a conversion) — corpus synonyms, not distinct kinds —
/// and anything unknown is an error naming the file.
fn parse_exempla_kind(path_label: &str, value: &str) -> Result<Kind, ExplainError> {
    match value {
        "keyword" => Ok(Kind::Keyword),
        "operator" | "operator-group" => Ok(Kind::Operator),
        "annotation" => Ok(Kind::Annotation),
        "literal" => Ok(Kind::Literal),
        "type" | "existing-home" => Ok(Kind::Type),
        "modifier" => Ok(Kind::Modifier),
        "legacy" => Ok(Kind::Legacy),
        "concept" => Ok(Kind::Concept),
        "conversion" | "conversio" => Ok(Kind::Conversion),
        other => Err(ExplainError::new(format!(
            "{path_label}: unknown kind {other}"
        ))),
    }
}

/// The minimum every corpus entry must carry: a syntax line, a summary, and
/// a body containing a recognizable fenced `fab` example. These are help-content shape
/// checks, not proof of a working example, a nonempty code block, valid metadata references,
/// or compiler acceptance. Callers normalize summaries before this check.
fn validate_exempla_entry(path_label: &str, entry: &Entry) -> Result<(), ExplainError> {
    // This is intentionally a local shape check. Resolving related/canonical keys requires
    // all entries (and, for localized help, their projected spellings), which are not here yet.
    if entry.syntax.trim().is_empty() {
        return Err(ExplainError::new(format!(
            "{path_label}: syntax must not be empty"
        )));
    }
    if entry.summary.trim().is_empty() {
        return Err(ExplainError::new(format!(
            "{path_label}: summary must not be empty"
        )));
    }
    if entry.body.trim().is_empty() {
        return Err(ExplainError::new(format!(
            "{path_label}: body must not be empty"
        )));
    }
    if first_fab_block(&entry.body).is_none() {
        return Err(ExplainError::new(format!(
            "{path_label}: body must contain a fab code example"
        )));
    }
    Ok(())
}
