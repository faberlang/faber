//! Embedded EBNF grammar catalog and locale projection for `faber explain`.
//!
//! `build.rs` embeds `grammar/sources/grammar.jsonl` as `EMBEDDED_GRAMMAR_JSONL`. This module
//! parses those rows into an indexed catalog, projects single-quoted keyword/type literals in
//! each production's RHS through a [`LocalePack`], resolves exemplum `productions = [...]`
//! references, and renders standalone `faber explain --grammar <ID>` pages in plain text or JSON.
//! No files or processes are accessed when loading from embedded data; `for_locale` uses the
//! same package-manifest-then-`en` discovery as `explain::Registry::load_for_locale`.

use crate::explain::ExplainError;
use faber_package::io_buf::writeln_buf;
use radix::module::locale::LocalePack;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

include!(concat!(env!("OUT_DIR"), "/grammar_embedded.rs"));

/// One EBNF grammar production from `grammar/sources/grammar.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GrammarProduction {
    /// Stable production ID (`capta_expr`, `range_argument`, `IDENTIFIER`, ...).
    pub id: String,

    /// Grammar region (`rewrite` or `lexicon`).
    pub region: String,

    /// Right-hand side rule, projected into the active reader locale when loaded via a pack.
    /// Empty for lexical terminals (`region == "lexicon"`).
    pub rhs: String,
}

/// Indexed catalog of grammar productions in authored order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarCatalog {
    productions: Vec<GrammarProduction>,
    index: BTreeMap<String, usize>,
    locale: Option<String>,
}

/// Raw JSONL row shape from `grammar/sources/grammar.jsonl`.
#[derive(Debug, Deserialize)]
struct GrammarJsonlRow {
    id: String,
    region: String,
    #[serde(default)]
    rhs: String,
}

impl GrammarCatalog {
    /// Load the identity (unprojected Latin-keyed) grammar catalog embedded in this binary.
    ///
    /// # Errors
    ///
    /// Returns [`ExplainError`] if any embedded JSONL line is malformed or duplicates a production ID.
    pub fn embedded() -> Result<Self, ExplainError> {
        Self::from_jsonl(EMBEDDED_GRAMMAR_JSONL, None)
    }

    /// Load the embedded grammar catalog and project quoted keyword/type literals through `pack`.
    ///
    /// # Errors
    ///
    /// Returns [`ExplainError`] if the embedded JSONL cannot be decoded.
    pub fn for_pack(pack: &LocalePack) -> Result<Self, ExplainError> {
        Self::from_jsonl(EMBEDDED_GRAMMAR_JSONL, Some(pack))
    }

    /// Load the embedded grammar catalog for an explicit `--locale`, else the current package's
    /// `faber.toml` `[locale]`, else the product default (`en`).
    ///
    /// # Errors
    ///
    /// Returns [`ExplainError`] for a blank or unknown locale ID or malformed embedded grammar data.
    pub fn for_locale(locale: Option<&str>) -> Result<Self, ExplainError> {
        let locale = match locale {
            Some(locale) if locale.trim().is_empty() => {
                return Err(ExplainError::new("--locale must not be empty"));
            }
            Some(locale) => locale.trim().to_owned(),
            None => faber_package::package::manifest_locale(std::path::Path::new("."))
                .unwrap_or_else(|| faber_package::package::DEFAULT_CODE_LOCALE.to_owned()),
        };
        let pack = faber_package::package::load_embedded_locale_pack(&locale).map_err(|err| {
            ExplainError::new(format!(
                "failed to load reader locale '{locale}': {err}\n\
                 next action: choose one of the embedded reader locales ({})",
                faber_package::package::EMBEDDED_LOCALE_IDS.join(", ")
            ))
        })?;
        Self::for_pack(&pack)
    }

    /// Parse a JSONL stream into a validated catalog, optionally projecting quoted literals via `pack`.
    ///
    /// # Errors
    ///
    /// Returns [`ExplainError`] on malformed JSON or duplicate production IDs.
    pub fn from_jsonl(jsonl: &str, pack: Option<&LocalePack>) -> Result<Self, ExplainError> {
        let mut productions = Vec::new();
        let mut index = BTreeMap::new();
        for (line_no, raw_line) in jsonl.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let row: GrammarJsonlRow = serde_json::from_str(trimmed).map_err(|err| {
                ExplainError::new(format!(
                    "grammar.jsonl:{}: invalid JSON row: {err}",
                    line_no + 1
                ))
            })?;
            let rhs = match pack {
                Some(pack) => project_rhs(&row.rhs, pack),
                None => row.rhs,
            };
            let pos = productions.len();
            if index.insert(row.id.clone(), pos).is_some() {
                return Err(ExplainError::new(format!(
                    "grammar.jsonl:{}: duplicate production '{}'",
                    line_no + 1,
                    row.id
                )));
            }
            productions.push(GrammarProduction {
                id: row.id,
                region: row.region,
                rhs,
            });
        }
        Ok(Self {
            productions,
            index,
            locale: pack.map(|pack| pack.metadata.id.clone()),
        })
    }

    /// Look up one production by exact ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&GrammarProduction> {
        self.index.get(id).map(|pos| &self.productions[*pos])
    }

    /// Borrow all productions in authored order.
    #[must_use]
    pub fn productions(&self) -> &[GrammarProduction] {
        &self.productions
    }

    /// Active reader locale ID, or `None` for the identity catalog.
    #[must_use]
    pub fn locale(&self) -> Option<&str> {
        self.locale.as_deref()
    }

    /// Resolve an ordered slice of production IDs, failing if any ID is absent from the catalog.
    ///
    /// # Errors
    ///
    /// Returns [`ExplainError`] naming `owner` and the missing production ID.
    pub fn resolve_ids(
        &self,
        owner: &str,
        ids: &[String],
    ) -> Result<Vec<GrammarProduction>, ExplainError> {
        let mut resolved = Vec::with_capacity(ids.len());
        for id in ids {
            let Some(prod) = self.get(id) else {
                return Err(ExplainError::new(format!(
                    "{owner}: unknown grammar production '{id}' (not in grammar/sources/grammar.jsonl)"
                )));
            };
            resolved.push(prod.clone());
        }
        Ok(resolved)
    }

    /// Collect distinct catalog production IDs referenced as non-terminals in `prod.rhs`, in
    /// first-appearance order (excluding self-references).
    #[must_use]
    pub fn referenced_ids<'a>(&'a self, prod: &GrammarProduction) -> Vec<&'a str> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        let mut in_quote = false;
        let mut token = String::new();
        let flush = |token: &mut String, seen: &mut BTreeSet<String>, out: &mut Vec<&'a str>| {
            if token.is_empty() {
                return;
            }
            if token.as_str() != prod.id
                && let Some(target) = self.get(token.as_str())
                && seen.insert(target.id.clone())
            {
                out.push(target.id.as_str());
            }
            token.clear();
        };
        for ch in prod.rhs.chars() {
            if ch == '\'' {
                flush(&mut token, &mut seen, &mut out);
                in_quote = !in_quote;
                continue;
            }
            if in_quote {
                continue;
            }
            if ch.is_ascii_alphanumeric() || ch == '_' {
                token.push(ch);
            } else {
                flush(&mut token, &mut seen, &mut out);
            }
        }
        flush(&mut token, &mut seen, &mut out);
        out
    }
}

/// Format one or more productions with aligned `::=` columns for display inside `GRAMMAR`.
#[must_use]
pub fn format_aligned_rules(rules: &[GrammarProduction]) -> String {
    let width = rules
        .iter()
        .map(|rule| rule.id.chars().count())
        .max()
        .unwrap_or(0);
    let mut out = String::new();
    for (index, rule) in rules.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        let padding = width.saturating_sub(rule.id.chars().count());
        out.push_str(&rule.id);
        out.push_str(&" ".repeat(padding));
        out.push_str(" ::= ");
        if rule.rhs.is_empty() {
            out.push_str("<lexical terminal>");
        } else {
            out.push_str(&rule.rhs);
        }
    }
    out
}

/// Render a standalone `faber explain --grammar <ID>` page in plain text.
#[must_use]
pub fn render_grammar_plain(catalog: &GrammarCatalog, prod: &GrammarProduction) -> String {
    let mut out = String::new();
    header(&mut out, &prod.id);
    let name = format!("{} - EBNF {} production", prod.id, prod.region);
    section(&mut out, "NAME", [name.as_str()]);
    section(&mut out, "REGION", [prod.region.as_str()]);
    if let Some(locale) = catalog.locale() {
        section(&mut out, "LOCALE", [locale]);
    }
    let formatted = format_aligned_rules(std::slice::from_ref(prod));
    section(&mut out, "PRODUCTION", [formatted.as_str()]);

    let refs = catalog.referenced_ids(prod);
    if !refs.is_empty() {
        let joined = refs.join(", ");
        section(&mut out, "REFERENCES", [joined.as_str()]);
    }
    out
}

/// Render a standalone `faber explain --grammar <ID>` result as pretty JSON.
///
/// # Errors
///
/// Returns [`ExplainError`] if JSON serialization fails.
pub fn render_grammar_json(
    catalog: &GrammarCatalog,
    prod: &GrammarProduction,
) -> Result<String, ExplainError> {
    #[derive(Serialize)]
    struct JsonGrammar<'a> {
        id: &'a str,
        region: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        locale: Option<&'a str>,
        rhs: &'a str,
        rule: String,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        references: Vec<&'a str>,
    }

    let payload = JsonGrammar {
        id: &prod.id,
        region: &prod.region,
        locale: catalog.locale(),
        rhs: &prod.rhs,
        rule: format_aligned_rules(std::slice::from_ref(prod)),
        references: catalog.referenced_ids(prod),
    };
    serde_json::to_string_pretty(&payload)
        .map_err(|err| ExplainError::new(format!("failed to render grammar JSON: {err}")))
}

/// Project single-quoted keyword/type literals in an EBNF RHS through `pack`.
///
/// Non-quoted production names (`block_stmt`, `NATURAL`) and punctuation/glyph literals (`'‥'`,
/// `'…'`, `'-'`, `'∞'`) are preserved verbatim.
#[must_use]
pub fn project_rhs(rhs: &str, pack: &LocalePack) -> String {
    let mut out = String::with_capacity(rhs.len());
    let mut rest = rhs;
    while let Some(open) = rest.find('\'') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('\'') else {
            out.push_str(&rest[open..]);
            return out;
        };
        let literal = &after_open[..close];
        out.push('\'');
        if let Some(spelling) = pack.template_placeholder_spelling(literal) {
            out.push_str(&spelling);
        } else {
            out.push_str(literal);
        }
        out.push('\'');
        rest = &after_open[close + 1..];
    }
    out.push_str(rest);
    out
}

fn header(out: &mut String, id: &str) {
    let page = format!("{}(7)", id.to_uppercase());
    let center = "Faber Grammar Reference";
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
