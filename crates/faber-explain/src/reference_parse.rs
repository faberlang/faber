//! Content extraction for the exempla-backed `faber explain` reference.
//!
//! `crate::reference` establishes term ownership, then calls these constructors with UTF-8
//! source strings or a redirect and its parsed target. They return owned [`Entry`] values;
//! public callers reach them through `crate::reference`'s re-exports. This module does not load
//! the corpus, project reader spellings, or build lookup indexes. `crate::explain` owns registry
//! validation after all entries are assembled. No compiler arenas or semantic side tables enter
//! this path: reference content is not analyzed HIR or validated MIR.
//!
//! Exempla require first-line `+++` frontmatter and explicit kind/category/summary/syntax fields.
//! The selected term comes from the caller, not from `term` or `explains` in that frontmatter.
//! Delimiter, TOML, kind, and local shape failures return `ExplainError`, never a partial entry.
//! Success establishes nonempty syntax/summary/body text and a recognizable `fab` fence, not
//! meaningful summary prose or compiler acceptance. Redirects receive the same local checks;
//! their target identity and canonical flag are the caller's responsibility.
//!
//! Extraction turns leading blank/`#` lines into prose and the remaining trimmed text into one
//! fenced example, discarding offsets and normalizing line endings. Unknown metadata keys are
//! ignored; locale strings, Markdown fences, and grammar IDs are not validated or escaped.
//! Replacement/related keys are checked only when building the registry. These functions perform
//! no file I/O, diagnostic printing, locale loading, compilation, or execution.

use crate::explain::{Entry, ExplainError, Kind};
use radix::module::driver::split_frontmatter;
use serde::Deserialize;

/// Content metadata decoded separately from the compiler's source-file frontmatter schema.
///
/// `Option` lets deserialization accept absent keys so entry construction can report missing
/// required fields with the source label. Optional scalar defaults are applied there; absent
/// lists deserialize as empty. Unknown keys can serve other corpus tools but never reach the entry.
#[derive(Debug, Default, Deserialize)]
struct ExemplaFrontmatter {
    /// The exemplum's own primary term; only an exact match with the selected term retains
    /// aliases. Absence is allowed and discards all aliases (see `entry_from_exempla`).
    term: Option<String>,
    /// Required, case-sensitive reference-kind spelling, resolved by `parse_exempla_kind`.
    kind: Option<String>,
    /// Required topic bucket shown in listings; empty strings and whitespace are retained.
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
    /// Defining grammar production IDs resolved from `grammar/sources/grammar.jsonl` into the
    /// rendered `GRAMMAR` section; empty means none.
    #[serde(default)]
    productions: Vec<String>,
    /// Alternate queries for the primary term, in authored order; absence means none.
    /// Dropped unless `term` exactly matches the selected entry identity.
    #[serde(default)]
    aliases: Vec<String>,
    /// Cross-reference keys, copied in authored order. Empty means no related keys; registry
    /// construction checks that supplied keys exist.
    #[serde(default)]
    related: Vec<String>,
}

/// Parse one exempla source into an owned reference entry with local shape validation.
///
/// `term_override` is the exact identity selected from the ownership table's `explains` list,
/// not necessarily the frontmatter's primary `term`. The caller must establish that association:
/// this function ignores `explains` and does not consult an ownership table. Aliases attach only
/// when the primary `term` equals the override, so parsing one source for several terms does not
/// duplicate its aliases across entries. `path_label` supplies error context, never a file to read.
///
/// The `+++` opener must occupy the first line, without a BOM or leading blank lines; delimiter
/// lines cannot contain padding. LF and CRLF endings are accepted. Leading blank/`#` lines after
/// frontmatter become prose; remaining text becomes one fenced example. An absent or exactly
/// `en` locale adds no example frontmatter; any other locale string is inserted literally,
/// without loading a reader pack or validating its spelling.
///
/// `canonical` defaults to true; absent alias/grammar/related lists are empty; absent
/// `canonical_term` remains `None`, even for a non-canonical entry. Structured `examples` and
/// `legacy` lists are always empty because example text lives in `Entry::body`. The result owns
/// its strings independently of `source`. Summary text is trimmed and period-terminated; syntax,
/// category, term, and reference keys retain authored whitespace. A whitespace-only summary
/// becomes `.`, and term/category strings have no nonempty check. Stronger editorial validation
/// and registry-wide key validation remain the caller's responsibility.
///
/// # Errors
///
/// Returns a path-labelled `ExplainError` for missing or structurally invalid frontmatter,
/// invalid TOML or field types, absent `kind`/`category`/`summary`/`syntax`, an unknown kind, or
/// failed local shape checks (empty syntax/body or no recognizable example fence). The fence
/// check searches the whole assembled body, including prose; it neither requires nonempty code
/// inside the fence nor proves compiler acceptance. No diagnostics are printed.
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
    let explain_latex = split
        .explain_section()
        .map(|section| section.content.trim().to_owned())
        .filter(|text| !text.is_empty());
    let body = if explain_latex.is_some() {
        build_entry_body("", split.body, source_locale.as_deref())
    } else {
        let (comment_header, fab_source) = split_header_and_source(split.body);
        build_entry_body(&comment_header, &fab_source, source_locale.as_deref())
    };

    // Aliases are authored against the exemplum's own `term`; when the
    // override names a different term of the same file, the aliases would
    // point at the wrong entry.
    let aliases = if fm.term.as_deref() == Some(term_override) {
        fm.aliases
    } else {
        Vec::new()
    };

    let entry = Entry {
        slug: String::new(),
        term: term_override.to_owned(),
        kind: parse_exempla_kind(path_label, kind_value)?,
        category,
        canonical: fm.canonical.unwrap_or(true),
        summary,
        syntax,
        examples: Vec::new(),
        grammar: fm.grammar,
        production_ids: fm.productions,
        grammar_rules: Vec::new(),
        aliases,
        legacy: Vec::new(),
        canonical_term: fm.canonical_term,
        related: fm.related,
        explain_latex,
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
/// Only the first recognizable example is reused, not every example in the target's body; its
/// existing locale marker is retained without translating the example or copying target aliases.
///
/// # Errors
///
/// Returns a labelled `ExplainError` if the copied syntax is empty after trimming or the body
/// has no recognizable `fab` fence. The fixed replacement notice makes the body nonempty;
/// normalization likewise makes the summary nonempty even for an empty `message`, without a
/// prose-quality check. Errors carry `legacy-redirects.toml:<redirect_term>`. No registry
/// references are resolved or diagnostics printed here; callers still need registry validation.
pub fn legacy_entry_from_redirect(
    redirect_term: &str,
    canonical: &str,
    message: &str,
    canonical_entry: &Entry,
) -> Result<Entry, ExplainError> {
    let path_label = format!("legacy-redirects.toml:{redirect_term}");
    let body = legacy_body(redirect_term, canonical, canonical_entry);

    let entry = Entry {
        slug: String::new(),
        term: redirect_term.to_owned(),
        kind: Kind::Legacy,
        category: canonical_entry.category.clone(),
        canonical: false,
        summary: normalize_summary(message),
        syntax: canonical_entry.syntax.clone(),
        examples: Vec::new(),
        grammar: Vec::new(),
        production_ids: Vec::new(),
        grammar_rules: Vec::new(),
        aliases: Vec::new(),
        legacy: Vec::new(),
        canonical_term: Some(canonical.to_owned()),
        related: canonical_entry.related.clone(),
        explain_latex: None,
        body,
    };

    validate_exempla_entry(&path_label, &entry)?;
    Ok(entry)
}

/// Assemble display prose followed by a single fenced source example.
///
/// Either part may be absent; the entry validator later refuses a body that is empty or has no
/// recognizable example fence. The example is trimmed before fencing, while the prose converter
/// drops blank header lines. This is not a lossless transform and carries no source offsets.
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

/// Preserve an example's non-default reader selection when extracting it as a standalone file.
///
/// `None` leaves the text unchanged. The caller has already filtered out `en`; this helper
/// interpolates any supplied locale literally, without TOML escaping or locale validation.
fn with_source_locale_frontmatter(source: &str, locale: Option<&str>) -> String {
    match locale {
        Some(locale) => format!("+++ toml\nlocale = \"{locale}\"\n+++ faber\n{source}"),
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
/// about an old spelling still teaches the current one. The first example's existing locale
/// frontmatter is retained. Names are interpolated as display text, not Markdown-escaped.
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

/// The trimmed code inside the first fenced `fab` block of `body`, or `None` when its opening
/// marker, following newline, or closing marker is missing. `Some("")` is a recognized empty
/// block, not absence. Both extraction and presence validation use this substring search: it
/// accepts fence-tag prefixes and does not require line-aligned Markdown delimiters.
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
/// type; `conversio` a conversion) — corpus synonyms, not distinct kinds. Matching is exact,
/// with no trimming or case folding; an unknown spelling is an error naming the file.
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
    // Search the complete rendered body, not just the source suffix: this recognizes display
    // content, and can accept a fence supplied by prose rather than executable example text.
    if first_fab_block(&entry.body).is_none() {
        return Err(ExplainError::new(format!(
            "{path_label}: body must contain a fab code example"
        )));
    }
    Ok(())
}
