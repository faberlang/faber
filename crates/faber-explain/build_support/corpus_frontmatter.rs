//! Build-time parsing of corpus frontmatter headers and package/case manifests.

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Default, serde::Deserialize)]
pub struct CorpusFrontmatter {
    #[serde(default)]
    pub embed: Option<bool>,
    #[serde(default)]
    pub explains: Vec<String>,
    #[serde(default)]
    pub term: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub grammar: Vec<String>,
    #[serde(default)]
    pub related: Vec<String>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub locale: Option<String>,
    #[serde(default)]
    pub canonical: Option<bool>,
    #[serde(default)]
    pub diagnostic: Option<String>,
    #[serde(default)]
    pub diagnostics: Vec<String>,
    #[serde(default)]
    pub no_expected: Option<String>,
}

fn is_blank(value: Option<&str>) -> bool {
    value.is_none_or(|s| s.trim().is_empty())
}

impl CorpusFrontmatter {
    /// Fill missing fields in `self` from `fallback` (for example, merging
    /// entry-file frontmatter with `case.toml` / `faber.toml` metadata).
    pub fn merge_fallback(&mut self, fallback: Self) {
        if self.embed.is_none() {
            self.embed = fallback.embed;
        }
        if self.explains.is_empty() {
            self.explains = fallback.explains;
        }
        if is_blank(self.term.as_deref()) {
            self.term = fallback.term;
        }
        if is_blank(self.kind.as_deref()) {
            self.kind = fallback.kind;
        }
        if is_blank(self.category.as_deref()) {
            self.category = fallback.category;
        }
        if self.grammar.is_empty() {
            self.grammar = fallback.grammar;
        }
        if self.related.is_empty() {
            self.related = fallback.related;
        }
        if is_blank(self.summary.as_deref()) {
            self.summary = fallback.summary;
        }
        if is_blank(self.locale.as_deref()) {
            self.locale = fallback.locale;
        }
        if self.canonical.is_none() {
            self.canonical = fallback.canonical;
        }
        if self.diagnostic.is_none() {
            self.diagnostic = fallback.diagnostic;
        }
        if self.diagnostics.is_empty() {
            self.diagnostics = fallback.diagnostics;
        }
        if self.no_expected.is_none() {
            self.no_expected = fallback.no_expected;
        }
    }

    /// Merge singular `diagnostic = "..."` and plural `diagnostics = [...]`
    /// in first-seen order without duplicates.
    pub fn merged_diagnostics(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(single) = self
            .diagnostic
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            out.push(single.to_owned());
        }
        for code in &self.diagnostics {
            let trimmed = code.trim();
            if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
                out.push(trimmed.to_owned());
            }
        }
        out
    }

    /// Whether this frontmatter marks an expected-failure / reject case.
    pub fn is_reject(&self, diagnostics: &[String]) -> bool {
        !diagnostics.is_empty()
            || self
                .kind
                .as_deref()
                .is_some_and(|kind| kind.eq_ignore_ascii_case("reject"))
            || self
                .no_expected
                .as_deref()
                .is_some_and(|val| val.eq_ignore_ascii_case("rejects"))
    }
}

#[derive(Default, serde::Deserialize)]
struct CaseManifestFile {
    #[serde(flatten)]
    top: CorpusFrontmatter,
    #[serde(default)]
    corpus: Option<CorpusFrontmatter>,
}

#[derive(Default, serde::Deserialize)]
struct FaberManifestFile {
    #[serde(default)]
    paths: Option<FaberManifestPaths>,
    #[serde(default)]
    locale: Option<FaberManifestLocale>,
    #[serde(default)]
    corpus: Option<CorpusFrontmatter>,
}

#[derive(Default, serde::Deserialize)]
struct FaberManifestPaths {
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    entry: Option<String>,
}

#[derive(Default, serde::Deserialize)]
struct FaberManifestLocale {
    #[serde(default)]
    code: Option<String>,
}

/// Package-level entry resolution and optional manifest metadata read from
/// `faber.toml` and `case.toml`.
pub struct PackageManifestMeta {
    pub entry_path: Option<PathBuf>,
    pub frontmatter: CorpusFrontmatter,
}

/// Inspect `faber.toml` and `case.toml` in a package case directory to resolve
/// the package entry `.fab` file (respecting `[paths] source` and `entry`) and
/// collect any manifest-level `embed` / search metadata.
pub fn load_package_manifest_meta(dir: &Path) -> PackageManifestMeta {
    let mut frontmatter = CorpusFrontmatter::default();
    let mut manifest_entry = None;

    let case_path = dir.join("case.toml");
    if case_path.is_file() {
        let text = fs::read_to_string(&case_path).unwrap_or_else(|err| {
            panic!("read {}: {err}", case_path.display());
        });
        if let Ok(parsed) = toml::from_str::<CaseManifestFile>(&text) {
            if let Some(corpus_tbl) = parsed.corpus {
                frontmatter.merge_fallback(corpus_tbl);
            }
            frontmatter.merge_fallback(parsed.top);
        } else {
            assert!(
                !text
                    .lines()
                    .any(|line| line.trim_start().starts_with("embed =")),
                "invalid corpus metadata in {}",
                case_path.display()
            );
        }
    }

    let faber_path = dir.join("faber.toml");
    if faber_path.is_file() {
        let text = fs::read_to_string(&faber_path).unwrap_or_else(|err| {
            panic!("read {}: {err}", faber_path.display());
        });
        if let Ok(parsed) = toml::from_str::<FaberManifestFile>(&text) {
            if let Some(paths) = parsed.paths {
                let source = paths.source.as_deref().unwrap_or("src");
                let entry = paths.entry.as_deref().unwrap_or("main.fab");
                let candidate = if source == "." || source.is_empty() {
                    dir.join(entry)
                } else {
                    dir.join(source).join(entry)
                };
                if candidate.is_file() {
                    manifest_entry = Some(candidate);
                }
            }
            if let Some(corpus_tbl) = parsed.corpus {
                frontmatter.merge_fallback(corpus_tbl);
            }
            if let Some(code_locale) = parsed.locale.and_then(|loc| loc.code)
                && frontmatter.locale.is_none()
            {
                frontmatter.locale = Some(code_locale);
            }
        }
    }

    let entry_path = manifest_entry.or_else(|| {
        ["src/main.fab", "main.fab"]
            .into_iter()
            .map(|rel| dir.join(rel))
            .find(|p| p.is_file())
    });

    PackageManifestMeta {
        entry_path,
        frontmatter,
    }
}

/// Parse the leading `+++` / `+++ toml` header from a `.fab` file.
///
/// Panics if a header mentioning `embed =` fails TOML parsing so malformed
/// opt-in entries are never silently dropped from the embedded corpus.
pub fn parse_corpus_frontmatter(path: &Path) -> Option<CorpusFrontmatter> {
    let text = fs::read_to_string(path).unwrap_or_else(|err| {
        panic!("read {}: {err}", path.display());
    });
    let mut lines = text.lines();
    if !matches!(lines.next(), Some("+++" | "+++ toml")) {
        return None;
    }
    let mut header = String::new();
    let mut closed = false;
    for line in lines {
        if line.starts_with("+++") {
            closed = true;
            break;
        }
        header.push_str(line);
        header.push('\n');
    }
    if !closed {
        return None;
    }
    match toml::from_str::<CorpusFrontmatter>(&header) {
        Ok(fm) => Some(fm),
        Err(err) => {
            assert!(
                !header
                    .lines()
                    .any(|line| line.trim_start().starts_with("embed =")),
                "invalid corpus frontmatter in {}: {err}",
                path.display()
            );
            None
        }
    }
}

/// Derive a one-line summary from a `.fab` file's leading body comment or
/// metadata when frontmatter omits `summary`.
pub fn derive_summary(
    source_text: &str,
    term: &str,
    category: &str,
    diagnostics: &[String],
    is_reject: bool,
) -> String {
    let body = source_text
        .split_once("+++ faber")
        .map_or(source_text, |(_, rest)| rest);
    for raw_line in body.lines().take(20) {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("+++") {
            break;
        }
        let Some(comment) = line.strip_prefix('#') else {
            break;
        };
        let cleaned = comment.trim();
        if cleaned.is_empty() || cleaned.chars().all(|ch| ch == '=' || ch == '-') {
            continue;
        }
        return cleaned.to_owned();
    }
    if is_reject && !diagnostics.is_empty() {
        format!("Expected diagnostic {} for {term}.", diagnostics.join(", "))
    } else if is_reject {
        format!("Expected-failure corpus case for {term} ({category}).")
    } else {
        format!("Corpus example for {term} ({category}).")
    }
}

/// Extract distinct `norma:*` module imports referenced in Faber source text.
pub fn extract_norma_imports(source_text: &str) -> Vec<String> {
    let mut imports = Vec::new();
    let mut rest = source_text;
    while let Some(idx) = rest.find("\"norma:") {
        let after_quote = &rest[idx + 1..];
        let Some(end) = after_quote.find('"') else {
            break;
        };
        let module = &after_quote[..end];
        if !imports.iter().any(|existing| existing == module) {
            imports.push(module.to_owned());
        }
        rest = &after_quote[end + 1..];
    }
    imports
}

/// Load the authoritative set of grammar production IDs from
/// `grammar/sources/grammar.jsonl` (shipped in both `radix` and the public mirror).
pub fn load_known_grammar_ids(repo_root: &Path) -> std::collections::BTreeSet<String> {
    let grammar_path = repo_root.join("grammar/sources/grammar.jsonl");
    println!("cargo:rerun-if-changed={}", grammar_path.display());
    let text = fs::read_to_string(&grammar_path).unwrap_or_else(|err| {
        panic!("read {}: {err}", grammar_path.display());
    });
    let mut ids = std::collections::BTreeSet::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let id = extract_json_string_field(line, "\"id\":").unwrap_or_else(|| {
            panic!(
                "missing \"id\" field in {}:{}: {line}",
                grammar_path.display(),
                line_no + 1
            )
        });
        ids.insert(id.to_owned());
    }
    assert!(
        !ids.is_empty(),
        "no grammar production IDs loaded from {}",
        grammar_path.display()
    );
    ids
}

fn extract_json_string_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let (_, after_key) = line.split_once(key)?;
    let after_quote = after_key.trim_start().strip_prefix('"')?;
    let end = after_quote.find('"')?;
    Some(&after_quote[..end])
}

/// Validate that `grammar` is non-empty (when required) and every production ID
/// exists in `known_grammar_ids` (`grammar/sources/grammar.jsonl`).
pub fn validate_grammar_ids(
    entry_file: &str,
    grammar: &[String],
    require_non_empty: bool,
    known_grammar_ids: &std::collections::BTreeSet<String>,
) -> Result<(), String> {
    if require_non_empty && grammar.is_empty() {
        return Err(format!(
            "embedded corpus entry {entry_file} must declare or derive non-empty grammar productions"
        ));
    }
    for prod in grammar {
        if !known_grammar_ids.contains(prod) {
            return Err(format!(
                "embedded corpus entry {entry_file} references unknown grammar production {prod:?} (not in grammar/sources/grammar.jsonl)"
            ));
        }
    }
    Ok(())
}

/// Derive structural grammar production IDs for a package entry that omits an
/// explicit `grammar = [...]` list, restricted to valid IDs in `known_grammar_ids`.
pub fn derive_package_grammar(
    sources: &[String],
    known_grammar_ids: &std::collections::BTreeSet<String>,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_known = |id: &str| {
        if known_grammar_ids.contains(id) && !out.iter().any(|existing| existing == id) {
            out.push(id.to_owned());
        }
    };
    push_known("fab_file");
    push_known("program");
    for src in sources {
        for raw_line in src.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with("import ") || line.starts_with("importa ") {
                push_known("importa_decl");
            }
            if line.starts_with("fn ") || line.starts_with("functio ") {
                push_known("functio_decl");
            }
            if line.starts_with("class ") || line.starts_with("genus ") {
                push_known("genus_decl");
            }
            if line.starts_with("main ") || line == "main{" || line.starts_with("incipit ") {
                push_known("incipit_stmt");
            }
            if line.starts_with("suite ") || line.starts_with("probandum ") {
                push_known("probandum_decl");
            }
            if line.starts_with("test ") || line.starts_with("proba ") {
                push_known("proba_stmt");
            }
        }
    }
    out
}
