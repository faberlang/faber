//! Validated language-reference indexing, query resolution, and serialization for `faber explain`.
//!
//! This module indexes the exempla entries embedded in the binary
//! (see [`crate::reference`]) and exposes rendering-friendly lookup/search results. Entry parsing
//! lives in `crate::reference_parse`; this module owns registry indexing and validation. Diagnostic
//! code/issue explanations use the separate `crate::diagnostic_explain` catalog, not this registry.
//!
//! Construction rejects duplicate keys within each index, missing/non-canonical redirect targets,
//! and unknown related keys with `ExplainError`, never a partially usable registry. Cross-index
//! precedence is exact term, then alias, then a `<type>.<member>` parent, then legacy spelling.
//! Stored entry order drives list and category order; search explicitly ranks and sorts results.
//! Registry validation describes the reference, not compiler acceptance of the documented source.
//!
//! Embedded loading and lookup do not read source files. `load_for_locale` additionally probes the
//! current package manifest for reader policy, using the product default when no manifest locale
//! can be read. All renderers return strings without printing; plain lookup/search layout lives in
//! `explain_render`, while JSON and list/category formatting live here. Errors are returned to the
//! command handler, which chooses diagnostics and process status. Each load constructs a fresh
//! registry; only the embedded locale-pack loader caches its successfully decoded input.

use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Parsed explain entry consumed by lookup, search, rendering, and JSON output.
///
/// `canonical` and `canonical_term` form the central invariant: canonical entries describe the
/// current syntax, while non-canonical entries must point at the current term they should redirect
/// users toward. Registry construction checks that replacement resolves and related keys belong to
/// an assembled index. A standalone `Entry` with public fields is not itself validated, typechecked
/// source, or a syntax definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Entry {
    /// Deterministic, collision-free flat ASCII URL slug (for `/releases/current/explain/<slug>`),
    /// assigned to canonical entries during registry construction; empty and omitted in JSON for
    /// non-canonical redirect entries.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub slug: String,

    /// Primary spelling or glyph shown to users.
    pub term: String,

    /// Broad reference kind used for grouping and display.
    pub kind: Kind,

    /// Human-readable topic bucket, such as `comparison` or `control-flow`.
    pub category: String,

    /// Whether this entry describes current canonical Faber syntax.
    pub canonical: bool,

    /// Summary displayed in lists and short renderings. Entry parsing trims it and ensures a final
    /// period, but neither the parser nor the registry enforces a one-sentence limit.
    pub summary: String,

    /// Compact, author-supplied syntax description, not an executable grammar or parser rule.
    pub syntax: String,

    /// Optional structured example snippets; empty means none were supplied, and is omitted in
    /// JSON. Current exempla/redirect parsing leaves this empty and stores fenced examples in
    /// `body`. Plain page rendering reads `body`, not this field.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub examples: Vec<String>,

    /// Grammar production IDs declared by exemplum frontmatter, in authored order. Empty means no
    /// IDs were supplied; omitted in JSON and not validated against a grammar here.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub grammar: Vec<String>,

    /// Defining production IDs declared by exemplum frontmatter (`productions = [...]`) to be
    /// resolved into [`Self::grammar_rules`] against `grammar/sources/grammar.jsonl`.
    #[serde(skip)]
    pub production_ids: Vec<String>,

    /// Defining EBNF productions resolved from `grammar/sources/grammar.jsonl` and projected into
    /// the active reader locale. Empty when the exemplum omits `productions = [...]`; omitted in
    /// JSON when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub grammar_rules: Vec<crate::explain_grammar::GrammarProduction>,

    /// Alternate reference query keys, resolved after exact terms and before legacy spellings.
    /// Empty means no alternate keys; omitted in JSON. This does not certify accepted source
    /// syntax.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,

    /// Historical reference keys indexed separately from aliases; empty is omitted in JSON. An
    /// explicit non-canonical term takes priority over a bare key in this list. Resolving a bare
    /// key requires the owning entry's `canonical_term`; this list alone creates no redirect
    /// target.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub legacy: Vec<String>,

    /// Exact canonical replacement term, required for non-canonical registry entries. `None`
    /// normally means no redirect for a canonical entry and is omitted in JSON. Any supplied
    /// target, even on a canonical entry, must name a canonical exact term, not an alias.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canonical_term: Option<String>,

    /// Related terms, aliases, or legacy keys for cross-reference output, in authored order.
    /// Registry construction checks index membership. Empty means no cross-references; omitted in
    /// JSON. Membership does not separately prove the target of a bare legacy key resolves.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub related: Vec<String>,

    /// Raw LaTeX explanation from a `+++ latex explain` section, preserved verbatim without
    /// locale projection. Absent (`None`) for exempla that still rely on leading `#` comment
    /// prose or legacy redirects; omitted in JSON when `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain_latex: Option<String>,

    /// Renderable body assembled from exemplum comment prose and a fenced source example. Plain
    /// rendering strips fenced blocks from description text and selects the first `fab` block
    /// separately; this is not necessarily a verbatim copy of the text after frontmatter.
    pub body: String,
}

/// Reference taxonomy used for grouping, display, and JSON consumers.
///
/// Kind is descriptive metadata, independent of `Entry::canonical`: it does not itself grant
/// compiler support or force a lookup to redirect. The ordinary list groups omit `Legacy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    /// Reserved word or structural language form.
    Keyword,

    /// Symbolic or word operator.
    Operator,

    /// Metadata marker that modifies declarations or target behavior.
    Annotation,

    /// Literal value syntax.
    Literal,

    /// Built-in or documented type name.
    Type,

    /// Declaration or behavior modifier.
    Modifier,

    /// Non-canonical historical syntax kept for migration guidance.
    Legacy,

    /// Reference topic that explains a language idea rather than one token.
    Concept,

    /// Explicit value-conversion form (`↦ target`).
    Conversion,
}

/// Result of resolving a user query against the registry.
///
/// The variants preserve resolution provenance so renderers can distinguish a direct canonical
/// lookup from an alias hit or a legacy spelling that should show both old and replacement terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lookup<'a> {
    /// Query matched the canonical term exactly.
    Exact(&'a Entry),

    /// Query matched an alternate reference key; no legacy redirect is performed on this route.
    Alias {
        /// Original user query that matched the alias index.
        query: String,

        /// Entry owning the alias. This route does not check its `canonical` flag; renderers
        /// display it as a normal reference page.
        entry: &'a Entry,
    },

    /// Query matched an exact non-canonical term or an indexed historical spelling and resolved
    /// its owner's `canonical_term`. Registry-produced replacements are always canonical.
    Legacy {
        /// Original user query that matched an exact term or the legacy index.
        query: String,

        /// Entry owning the historical key. Normally a legacy entry, but a bare legacy key may
        /// belong to a canonical entry that supplies `canonical_term`.
        entry: &'a Entry,

        /// Canonical entry users should write instead.
        canonical: &'a Entry,
    },

    /// Query named a member of a built-in type, such as `string.split` or `string.split()`.
    ///
    /// Member lookup strips one trailing `()`, takes the text before the final `.` as the parent
    /// type, and resolves that parent through the exact-term or alias index. This is a lookup
    /// convenience for mainstream member-call queries, not a method table: the registry does not
    /// know which methods exist. `documented` only reports whether the parent page's text names
    /// the method, so a miss stays visible instead of becoming a claim.
    Member {
        /// Original user query, with its call parentheses when it had them.
        query: String,

        /// Canonical parent entry whose page the renderer shows.
        parent: &'a Entry,

        /// Member name taken from the text after the final `.`, without `()`.
        method: String,

        /// Whether `parent` already names `method` in its own reference text.
        documented: bool,
    },

    /// Query named a Norma standard-library module or member, such as `norma:console`,
    /// `faber:console`, or `norma:console.print`. Includes the embedded module's
    /// `+++ latex explain` section when present and points to `faber doc <module>`.
    NormaModule {
        /// Original user query.
        query: String,

        /// Full `norma:<module>` or `faber:<module>` module path.
        module: String,

        /// Optional member name following `.` (without trailing `()`).
        member: Option<String>,

        /// Raw LaTeX explanation from the embedded Norma module's `+++ latex explain` section,
        /// preserved verbatim without locale projection when the module exists and declares one.
        explain_latex: Option<String>,
    },
}

/// Ranked search result.
///
/// Lower scores are better. Values are local ranking heuristics, not probabilities or a stable
/// external scale. [`Registry::search`] supplies sorted, deduplicated hits borrowing the registry;
/// manually constructed hits need not satisfy that ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchHit<'a> {
    /// Entry to display for this hit, usually canonicalized from legacy matches.
    pub entry: &'a Entry,

    /// Relative match quality; lower values sort first.
    pub score: u8,
}

/// Parsed and indexed explain corpus.
///
/// The three maps split exact terms, aliases, and legacy spellings because each route has different
/// user-facing behavior. Map values are indexes into `entries`, which keeps lookup results
/// borrowing from one owned corpus. Successful constructors finish both indexing and reference
/// validation before exposing the registry. Entries cannot be mutated through the public API.
/// Ordering comes from the supplied corpus, not map iteration: locale-projected construction sorts
/// entries by displayed term; identity construction retains the reference pack's term entries
/// followed by redirects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registry {
    /// Immutable owned corpus; all index values refer to positions in this vector.
    entries: Vec<Entry>,
    /// Every exact term, including non-canonical entries; consulted first.
    terms: BTreeMap<String, usize>,
    /// Alternate reference keys; consulted before historical spellings.
    aliases: BTreeMap<String, usize>,
    /// Historical terms and bare keys; a hit still needs its owner's replacement target.
    legacy: BTreeMap<String, usize>,
    /// Canonical identity to the spelling the reader locale shows for it, for each entry the locale
    /// renames. Empty for the identity registry.
    renamed: BTreeMap<String, String>,
    locale: Option<String>,
}

/// Error type for corpus parsing, validation, and rendering failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplainError {
    /// Human-readable diagnostic with source filename when available.
    pub message: String,
}

impl ExplainError {
    /// Keep error text owned across parsing, projection, and rendering boundaries.
    pub(crate) fn new(message: impl Into<String>) -> Self {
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

impl Registry {
    /// Build the identity registry from the reference embedded in this binary.
    ///
    /// Terms are the canonical identities the corpus is authored against (the Latin registry keys).
    /// User-facing lookup goes through [`Self::load_for_locale`], which projects them through a
    /// reader pack. This is not a Latin reader-pack load: identity spellings are used unchanged,
    /// even where a reader pack would rename an identity.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedded reference pack cannot be read or the registry cannot be
    /// built from it.
    pub fn load() -> Result<Self, ExplainError> {
        crate::reference::ReferencePack::embedded()?.build_registry()
    }

    /// Build the registry projected through one reader locale pack.
    ///
    /// Uses the supplied pack directly, without loading another locale or consulting the working
    /// directory. Projection rewrites reference spellings/prose, not source examples; entries are
    /// then sorted by display term, indexed, and validated. No files or processes are changed.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedded reference cannot be read or the projected registry fails
    /// validation.
    pub fn load_for_pack(pack: &radix::module::locale::LocalePack) -> Result<Self, ExplainError> {
        crate::reference::ReferencePack::embedded()?.build_registry_for(pack)
    }

    /// Build the registry for the reader locale named by the CLI flag, else the current package's
    /// `faber.toml` `[locale]`, else the product default (`en`).
    ///
    /// Explicit locale text is trimmed. With `None`, manifest discovery starts at the current
    /// directory; absent, unreadable, invalid, or empty manifest locale information falls back to
    /// the product default. Reads manifest data but only uses compiled-in reader packs, caching
    /// successful pack loads process-wide. This is reader spelling policy, not the
    /// diagnostic-message locale.
    ///
    /// # Errors
    ///
    /// Returns an error for an explicitly blank locale, an unavailable/unloadable embedded pack, or
    /// a reference/projection/index validation failure. Locale IDs are otherwise matched exactly:
    /// this method does not case-fold IDs or fall back after an explicit selection fails.
    pub fn load_for_locale(locale: Option<&str>) -> Result<Self, ExplainError> {
        let locale = match locale {
            Some(locale) if locale.trim().is_empty() => {
                return Err(ExplainError::new("--locale must not be empty"));
            }
            Some(locale) => locale.trim().to_owned(),
            None => crate::package::manifest_locale(std::path::Path::new("."))
                .unwrap_or_else(|| crate::package::DEFAULT_CODE_LOCALE.to_owned()),
        };
        let pack = crate::package::load_embedded_locale_pack(&locale).map_err(|err| {
            ExplainError::new(format!(
                "failed to load reader locale '{locale}': {err}\n\
                 next action: choose one of the embedded reader locales ({})",
                crate::package::EMBEDDED_LOCALE_IDS.join(", ")
            ))
        })?;
        Self::load_for_pack(&pack)
    }

    /// The spelling this registry's reader locale uses for a canonical identity, when it differs
    /// (`functio` is `fn` in `en`). Lets a miss on an identity name the spelling to ask for
    /// instead. Returns `None` for unknown identities and unchanged spellings; it is a hint map,
    /// not a general lookup. Identity registries have no rename hints.
    pub fn spelling_of_identity(&self, identity: &str) -> Option<&str> {
        self.renamed.get(identity).map(String::as_str)
    }

    /// Install projection hints after index validation; this map does not affect lookup identity.
    pub(crate) fn set_renamed(&mut self, renamed: BTreeMap<String, String>, locale: &str) {
        self.renamed = renamed;
        self.locale = Some(locale.to_owned());
    }

    /// Reader locale used for the projection.
    pub fn locale(&self) -> Option<&str> {
        self.locale.as_deref()
    }

    /// Resolve a missing spelling only when all embedded locale projections agree on its identity.
    pub fn lookup_cross_locale(&self, query: &str) -> Result<Option<Lookup<'_>>, ExplainError> {
        let identity = Self::load()?;
        let mut identities = BTreeSet::new();
        for locale in crate::package::EMBEDDED_LOCALE_IDS {
            let pack = crate::package::load_embedded_locale_pack(locale).map_err(|err| {
                ExplainError::new(format!("failed to load reader locale '{locale}': {err}"))
            })?;
            let projected = Self::load_for_pack(&pack)?;
            for entry in identity.entries().iter().filter(|entry| entry.canonical) {
                let spelling = projected
                    .spelling_of_identity(&entry.term)
                    .unwrap_or(&entry.term);
                if spelling == query {
                    identities.insert(entry.term.as_str());
                }
            }
        }
        if identities.len() != 1 {
            return Ok(None);
        }
        let Some(identity) = identities.into_iter().next() else {
            return Ok(None);
        };
        let spelling = self.spelling_of_identity(identity).unwrap_or(identity);
        Ok(self.lookup(spelling))
    }

    /// Render a direct lookup, or a uniquely resolved cross-locale lookup on a miss.
    pub fn render_query(&self, query: &str, json: bool) -> Result<Option<String>, ExplainError> {
        let direct = self.lookup(query);
        let cross = if direct.is_none() {
            self.lookup_cross_locale(query)?
        } else {
            None
        };
        let is_cross = cross.is_some();
        let Some(lookup) = direct.or(cross) else {
            return Ok(None);
        };
        if !is_cross {
            return if json {
                render_json(&lookup).map(Some)
            } else {
                Ok(Some(render_plain(&lookup)))
            };
        }
        let spelling = match &lookup {
            Lookup::Exact(entry)
            | Lookup::Alias { entry, .. }
            | Lookup::Member { parent: entry, .. } => &entry.term,
            Lookup::Legacy { canonical, .. } => &canonical.term,
            Lookup::NormaModule { module, .. } => module,
        };
        let locale = self.locale().unwrap_or("unknown");
        if json {
            render_cross_locale_json(&lookup, query, locale, spelling).map(Some)
        } else {
            Ok(Some(render_cross_locale_plain(
                &lookup, query, locale, spelling,
            )))
        }
    }

    /// Take ownership of parsed entries, retaining their order, and publish only after validation.
    /// Entry prose/content validation belongs to the parser, not this constructor.
    ///
    /// # Errors
    ///
    /// Duplicate keys or invalid references return `ExplainError`; all partially built state is
    /// dropped on error.
    pub(crate) fn from_entries(mut entries: Vec<Entry>) -> Result<Self, ExplainError> {
        crate::explain_slug::assign_slugs(&mut entries);
        let mut registry = Self {
            entries,
            terms: BTreeMap::new(),
            aliases: BTreeMap::new(),
            legacy: BTreeMap::new(),
            renamed: BTreeMap::new(),
            locale: None,
        };
        registry.index()?;
        registry.validate_references()?;
        Ok(registry)
    }

    /// Borrow all parsed entries, including legacy entries, in registry/list order.
    ///
    /// An empty corpus yields an empty slice. This order is not necessarily global term order;
    /// callers should not use the slice as a binary-search index.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Return unique borrowed category names in lexicographic order, including legacy categories.
    /// An empty registry yields an empty set.
    pub fn categories(&self) -> BTreeSet<&str> {
        self.entries
            .iter()
            .map(|entry| entry.category.as_str())
            .collect()
    }

    /// Return entries whose category exactly and case-sensitively matches `category`. Includes
    /// legacy entries, preserves registry order, and returns an empty vector on a miss.
    pub fn by_category(&self, category: &str) -> Vec<&Entry> {
        self.entries
            .iter()
            .filter(|entry| entry.category == category)
            .collect()
    }

    /// Resolve an exact term, alias, legacy spelling, or `<type>.<member>` query.
    ///
    /// This function intentionally does not normalize `query`; CLI callers can choose whether exact
    /// explain lookup should be case-sensitive, while [`Registry::search`] handles case-insensitive
    /// substring discovery. Surrounding whitespace is significant here. Exact terms win over
    /// aliases, which win over legacy keys; exact non-canonical terms resolve with their
    /// replacement. A query that no key names is retried once as a member reference: one trailing
    /// `()` is removed and the text before the final `.` must resolve as a canonical term or an
    /// alias. `None` means no key, no resolvable replacement for a bare legacy key, or no member
    /// parent, not an I/O or locale-loading error.
    pub fn lookup(&self, query: &str) -> Option<Lookup<'_>> {
        if let Some(lookup) = self.lookup_raw(query) {
            return Some(lookup);
        }

        let stripped = strip_lookup_affixes(query);
        if !stripped.is_empty()
            && stripped != query
            && let Some(lookup) = self.lookup_raw(stripped)
        {
            return Some(lookup);
        }

        if let Some(lookup) = self.lookup_case_insensitive(query) {
            return Some(lookup);
        }

        if !stripped.is_empty()
            && stripped != query
            && let Some(lookup) = self.lookup_case_insensitive(stripped)
        {
            return Some(lookup);
        }

        None
    }

    fn lookup_case_insensitive(&self, query: &str) -> Option<Lookup<'_>> {
        if let Some((_, &index)) = self
            .terms
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(query))
        {
            let entry = &self.entries[index];
            if entry.canonical {
                return Some(Lookup::Exact(entry));
            }
            let canonical_term = entry.canonical_term.as_deref()?;
            let canonical = self
                .terms
                .get(canonical_term)
                .map(|idx| &self.entries[*idx])?;
            return Some(Lookup::Legacy {
                query: query.to_owned(),
                entry,
                canonical,
            });
        }

        if let Some((_, &index)) = self
            .aliases
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(query))
        {
            return Some(Lookup::Alias {
                query: query.to_owned(),
                entry: &self.entries[index],
            });
        }

        if let Some(lookup) = self.lookup_member_case_insensitive(query) {
            return Some(lookup);
        }

        let lower = query.to_ascii_lowercase();
        if lower != query
            && let Some(lookup) = lookup_norma_module(&lower)
        {
            return Some(lookup);
        }

        if let Some((_, &legacy_index)) = self
            .legacy
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(query))
        {
            let entry = &self.entries[legacy_index];
            let canonical_term = entry.canonical_term.as_deref()?;
            let canonical = self
                .terms
                .get(canonical_term)
                .map(|idx| &self.entries[*idx])?;
            return Some(Lookup::Legacy {
                query: query.to_owned(),
                entry,
                canonical,
            });
        }

        if let Some((head, tail)) = query.split_once(' ') {
            let tail = tail.trim();
            if !head.is_empty() && !tail.is_empty() && !tail.contains(' ') {
                let dotted = format!("{head}.{tail}");
                if let Some(lookup) = self.lookup_member_case_insensitive(&dotted) {
                    return Some(lookup);
                }
            }
        }

        None
    }

    fn lookup_member_case_insensitive(&self, query: &str) -> Option<Lookup<'_>> {
        let trimmed = query.strip_suffix("()").unwrap_or(query);
        let (parent_key, method) = trimmed.rsplit_once('.')?;
        if parent_key.is_empty() || method.is_empty() {
            return None;
        }

        let index = self
            .terms
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(parent_key))
            .or_else(|| {
                self.aliases
                    .iter()
                    .find(|(key, _)| key.eq_ignore_ascii_case(parent_key))
            })
            .map(|(_, &idx)| idx)?;
        let parent = &self.entries[index];
        if !parent.canonical {
            return None;
        }

        Some(Lookup::Member {
            query: query.to_owned(),
            parent,
            method: method.to_owned(),
            documented: entry_documents_member(parent, method),
        })
    }

    fn lookup_raw(&self, query: &str) -> Option<Lookup<'_>> {
        // Exact terms win over aliases and legacy spellings. A non-canonical exact term still
        // resolves as legacy so the caller can display the replacement contract instead of treating
        // old syntax as current.
        if let Some(index) = self.terms.get(query) {
            let entry = &self.entries[*index];
            if entry.canonical {
                return Some(Lookup::Exact(entry));
            }

            let canonical_term = entry.canonical_term.as_deref()?;
            let canonical = self
                .terms
                .get(canonical_term)
                .map(|index| &self.entries[*index])?;
            return Some(Lookup::Legacy {
                query: query.to_owned(),
                entry,
                canonical,
            });
        }

        if let Some(index) = self.aliases.get(query) {
            return Some(Lookup::Alias {
                query: query.to_owned(),
                entry: &self.entries[*index],
            });
        }

        if let Some(lookup) = self.lookup_member(query) {
            return Some(lookup);
        }

        if let Some(lookup) = lookup_norma_module(query) {
            return Some(lookup);
        }

        if let Some(legacy_index) = self.legacy.get(query) {
            let entry = &self.entries[*legacy_index];
            let canonical_term = entry.canonical_term.as_deref()?;
            let canonical = self
                .terms
                .get(canonical_term)
                .map(|index| &self.entries[*index])?;
            return Some(Lookup::Legacy {
                query: query.to_owned(),
                entry,
                canonical,
            });
        }

        // Multi-word fallback such as `string split` -> `string.split`.
        if let Some((head, tail)) = query.split_once(' ') {
            let tail = tail.trim();
            if !head.is_empty() && !tail.is_empty() && !tail.contains(' ') {
                let dotted = format!("{head}.{tail}");
                if let Some(lookup) = self.lookup_member(&dotted) {
                    return Some(lookup);
                }
            }
        }

        None
    }

    /// Resolve `<type>.<member>` (or `<type>.<member>()`) to the canonical type entry.
    ///
    /// Only the text before the final `.` is resolved, and only through the exact-term and alias
    /// indexes; a parent that resolves to a historical redirect is refused rather than redirecting
    /// silently. An empty parent or member yields `None`. The member need not exist: the registry
    /// has no method table, so [`Registry::lookup`] reports whether the parent page names it.
    fn lookup_member(&self, query: &str) -> Option<Lookup<'_>> {
        let trimmed = query.strip_suffix("()").unwrap_or(query);
        let (parent_key, method) = trimmed.rsplit_once('.')?;
        if parent_key.is_empty() || method.is_empty() {
            return None;
        }

        let index = self
            .terms
            .get(parent_key)
            .or_else(|| self.aliases.get(parent_key))?;
        let parent = &self.entries[*index];
        if !parent.canonical {
            return None;
        }

        Some(Lookup::Member {
            query: query.to_owned(),
            parent,
            method: method.to_owned(),
            documented: entry_documents_member(parent, method),
        })
    }

    /// Search terms, aliases, references, summaries, syntax strings, and body text.
    ///
    /// Results are normalized to canonical display entries when a legacy entry matches,
    /// deduplicated by displayed term, then sorted by score, canonical preference, and term. The
    /// query is trimmed and lowercased; empty/whitespace-only queries return no hits. Matches are
    /// exact, prefix, or substring matches, not edit-distance correction. No result limit is
    /// imposed here. Entry categories, grammar IDs, and structured examples are not searched,
    /// unlike the text fields named above. Search scans the corpus rather than using the exact-key
    /// indexes; prose matches therefore remain discoverable even when no lookup key matches.
    pub fn search(&self, query: &str) -> Vec<SearchHit<'_>> {
        let query = normalize_query(query);
        let mut hits: BTreeMap<String, SearchHit<'_>> = BTreeMap::new();

        for entry in &self.entries {
            let Some(score) = search_score(entry, &query) else {
                continue;
            };

            let Some(display_entry) = self.display_search_entry(entry) else {
                continue;
            };

            // Multiple old spellings may point to the same canonical entry. Keep one display row
            // per canonical term, preserving the strongest match score that led the user there.
            let key = display_entry.term.clone();
            let should_replace = match hits.get(&key) {
                Some(existing) => {
                    score < existing.score
                        || (score == existing.score
                            && display_entry.canonical
                            && !existing.entry.canonical)
                }
                None => true,
            };

            if should_replace {
                hits.insert(
                    key,
                    SearchHit {
                        entry: display_entry,
                        score,
                    },
                );
            }
        }

        let mut results: Vec<SearchHit<'_>> = hits.into_values().collect();
        results.sort_by(|left, right| {
            left.score
                .cmp(&right.score)
                .then_with(|| right.entry.canonical.cmp(&left.entry.canonical))
                .then_with(|| left.entry.term.cmp(&right.entry.term))
        });
        results
    }

    /// Populate indexes once on a fresh registry. Keys shared across different maps are allowed
    /// because lookup defines their precedence.
    ///
    /// # Errors
    ///
    /// Duplicate keys within any map return `ExplainError` and may leave partial indexes;
    /// construction must discard the registry on failure.
    pub(crate) fn index(&mut self) -> Result<(), ExplainError> {
        // Terms are globally unique, including non-canonical entries. That lets `lookup()` detect
        // exact old spellings before checking aliases.
        for (index, entry) in self.entries.iter().enumerate() {
            insert_unique(&mut self.terms, &entry.term, index, "term")?;
        }

        // Alias hits use the ordinary entry layout. Historical keys have a separate index so lookup
        // can supply both the old entry and its replacement to the redirect renderer.
        for (index, entry) in self.entries.iter().enumerate() {
            for alias in &entry.aliases {
                insert_unique(&mut self.aliases, alias, index, "alias")?;
            }
        }

        for (index, entry) in self.entries.iter().enumerate() {
            if entry.canonical {
                continue;
            }

            insert_unique(&mut self.legacy, &entry.term, index, "legacy term")?;
        }

        for (index, entry) in self.entries.iter().enumerate() {
            for legacy in &entry.legacy {
                // If a legacy spelling has its own non-canonical entry, prefer that full entry over
                // a bare legacy alias.
                if let Some(explicit_index) = self.terms.get(legacy)
                    && !self.entries[*explicit_index].canonical
                {
                    continue;
                }

                insert_unique(&mut self.legacy, legacy, index, "legacy alias")?;
            }
        }

        Ok(())
    }

    /// Check replacement targets and related-key membership after all indexes exist. Does not parse
    /// examples, validate grammar IDs, or require aliases to own canonical entries.
    ///
    /// # Errors
    ///
    /// Returns `ExplainError` for non-canonical entries lacking a replacement, a replacement
    /// missing from exact terms or naming another non-canonical entry, or an unknown related key.
    pub(crate) fn validate_references(&self) -> Result<(), ExplainError> {
        // Reference validation runs after indexing so related keys may name terms, aliases, or
        // historical spellings. This checks membership, not lookup's redirect traversal.
        for entry in &self.entries {
            if !entry.canonical && entry.canonical_term.is_none() {
                return Err(ExplainError::new(format!(
                    "{} is non-canonical but has no canonical_term",
                    entry.term
                )));
            }

            if let Some(canonical_term) = &entry.canonical_term {
                let Some(index) = self.terms.get(canonical_term) else {
                    return Err(ExplainError::new(format!(
                        "{} points to missing canonical_term {canonical_term}",
                        entry.term
                    )));
                };
                if !self.entries[*index].canonical {
                    return Err(ExplainError::new(format!(
                        "{} points to non-canonical canonical_term {canonical_term}",
                        entry.term
                    )));
                }
            }

            for related in &entry.related {
                if !self.terms.contains_key(related)
                    && !self.aliases.contains_key(related)
                    && !self.legacy.contains_key(related)
                {
                    return Err(ExplainError::new(format!(
                        "{} has unknown related term {related}",
                        entry.term
                    )));
                }
            }
        }

        Ok(())
    }

    /// Collapse a historical match onto its exact replacement; skip an unresolvable redirect.
    fn display_search_entry<'a>(&'a self, entry: &'a Entry) -> Option<&'a Entry> {
        if entry.canonical {
            return Some(entry);
        }

        let canonical_term = entry.canonical_term.as_deref()?;
        let index = self.terms.get(canonical_term)?;
        Some(&self.entries[*index])
    }
}

/// Render one lookup result as a newline-terminated manual-style page, without I/O.
///
/// Exact/alias results use the normal layout; legacy results show the old spelling and replacement.
/// Uses supplied lookup data without revalidation; detailed layout lives in the plain renderer.
pub fn render_plain(lookup: &Lookup<'_>) -> String {
    crate::explain_render::render_lookup_plain(lookup)
}

/// Render a cross-locale result with its provenance, followed by the normal page.
pub fn render_cross_locale_plain(
    lookup: &Lookup<'_>,
    query: &str,
    locale: &str,
    spelling: &str,
) -> String {
    format!(
        "Note: in locale '{locale}', '{query}' is spelled '{spelling}'.\n{}",
        render_plain(lookup)
    )
}

/// Render a cross-locale result as JSON with its original query and active spelling.
pub fn render_cross_locale_json(
    lookup: &Lookup<'_>,
    query: &str,
    locale: &str,
    spelling: &str,
) -> Result<String, ExplainError> {
    let entry: serde_json::Value = serde_json::from_str(&render_json(lookup)?)
        .map_err(|err| ExplainError::new(format!("failed to render JSON: {err}")))?;
    serde_json::to_string_pretty(&serde_json::json!({
        "resolved_from": query, "locale": locale, "spelling": spelling, "entry": entry
    }))
    .map_err(|err| ExplainError::new(format!("failed to render JSON: {err}")))
}

/// Render search results in the supplied order as tab-separated rows, without I/O. Empty hits
/// produce a `No matches.` message. Does not rank, deduplicate, or validate the hits.
pub fn render_search(query: &str, hits: &[SearchHit<'_>]) -> String {
    crate::explain_render::render_search(query, hits)
}

/// Render one lookup result as pretty JSON without I/O or a trailing newline.
///
/// Exact hits serialize the entry itself. Alias/legacy hits use a wrapper with `query`,
/// `resolved_via`, and `entry`; only legacy wrappers include a `canonical` replacement record.
/// Member hits use a wrapper with `query`, `entry` for the parent page, `method`, and
/// `documented`. Entry fields retain their serialization omission rules. No lookup is repeated.
///
/// # Errors
///
/// Returns an error if the lookup cannot be serialized to JSON.
pub fn render_json(lookup: &Lookup<'_>) -> Result<String, ExplainError> {
    match lookup {
        Lookup::Exact(entry) => serde_json::to_string_pretty(entry),
        Lookup::Alias { query, entry } => serde_json::to_string_pretty(&JsonLookup {
            query,
            resolved_via: "alias",
            entry,
            canonical: None,
        }),
        Lookup::Legacy {
            query,
            entry,
            canonical,
        } => serde_json::to_string_pretty(&JsonLookup {
            query,
            resolved_via: "legacy",
            entry,
            canonical: Some(canonical),
        }),
        Lookup::Member {
            query,
            parent,
            method,
            documented,
        } => serde_json::to_string_pretty(&JsonMember {
            query,
            resolved_via: "member",
            entry: parent,
            method,
            documented: *documented,
        }),
        Lookup::NormaModule {
            query,
            module,
            member,
            explain_latex,
        } => serde_json::to_string_pretty(&JsonNormaModule {
            query,
            resolved_via: "norma_module",
            module,
            member: member.as_deref(),
            doc_command: format!("faber doc {module}"),
            explain_latex: explain_latex.as_deref(),
        }),
    }
    .map_err(|err| ExplainError::new(format!("failed to render JSON: {err}")))
}

/// Render a grouped list of canonical explain terms.
///
/// Legacy entries are intentionally omitted from the normal list so the command presents the
/// current reference surface first. Groups follow the fixed kind order shared with JSON output,
/// with registry order inside each group. Empty groups are omitted; an empty registry yields an
/// empty string. Padding counts Unicode scalar values, not terminal display columns. No printing,
/// locale loading, or validation occurs.
pub fn render_list(registry: &Registry) -> String {
    let mut out = String::new();
    let entries = registry
        .entries()
        .iter()
        .filter(|entry| entry.canonical)
        .collect::<Vec<_>>();
    let term_width = entries
        .iter()
        .map(|entry| display_width(&entry.term))
        .max()
        .unwrap_or(0);
    let category_width = entries
        .iter()
        .map(|entry| display_width(&entry.category))
        .max()
        .unwrap_or(0);

    for kind in LIST_KIND_ORDER {
        let group = entries
            .iter()
            .copied()
            .filter(|entry| entry.kind == kind)
            .collect::<Vec<_>>();
        if group.is_empty() {
            continue;
        }

        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(kind.list_title());
        out.push('\n');

        for entry in group {
            out.push_str("  ");
            push_padded(&mut out, &entry.term, term_width);
            out.push_str("  ");
            push_padded(&mut out, &entry.category, category_width);
            out.push_str("  ");
            out.push_str(&entry.summary);
            out.push('\n');
        }
    }
    out
}

/// Render the canonical explain terms as a JSON array of records.
///
/// Records carry `slug`, `term`, `kind`, `category`, and `summary` in the same order as
/// [`render_list`] (kind groups, then registry order), so a consumer gets the plain list without
/// parsing fixed-width text. Legacy entries are omitted. An empty registry serializes as `[]`;
/// successful output is pretty JSON without a trailing newline and does not perform I/O.
///
/// # Errors
///
/// Returns an error if the rows cannot be serialized to JSON.
pub fn render_list_json(registry: &Registry) -> Result<String, ExplainError> {
    let rows = LIST_KIND_ORDER
        .iter()
        .flat_map(|kind| {
            registry
                .entries()
                .iter()
                .filter(move |entry| entry.canonical && entry.kind == *kind)
        })
        .map(|entry| JsonListRow {
            slug: &entry.slug,
            term: &entry.term,
            kind: entry.kind,
            category: &entry.category,
            summary: &entry.summary,
        })
        .collect::<Vec<_>>();
    serde_json::to_string_pretty(&rows)
        .map_err(|err| ExplainError::new(format!("failed to render JSON: {err}")))
}

/// Render the full embedded reference and grammar catalog as a single JSON document for static
/// site generators and offline tooling (`faber explain --export`).
///
/// Emits `version`, active `locale`, all canonical `entries` in list order (each carrying its
/// unique flat ASCII `slug`), resolved legacy `redirects`, and all embedded `grammar` productions
/// projected into the same locale.
///
/// # Errors
///
/// Returns [`ExplainError`] if JSON serialization fails.
pub fn render_export_json(
    registry: &Registry,
    grammar: &crate::explain_grammar::GrammarCatalog,
    version: &str,
) -> Result<String, ExplainError> {
    let entries: Vec<&Entry> = LIST_KIND_ORDER
        .iter()
        .flat_map(|kind| {
            registry
                .entries()
                .iter()
                .filter(move |entry| entry.canonical && entry.kind == *kind)
        })
        .collect();

    let slug_by_term: BTreeMap<&str, &str> = entries
        .iter()
        .map(|entry| (entry.term.as_str(), entry.slug.as_str()))
        .collect();

    let mut redirects: Vec<JsonExportRedirect<'_>> = registry
        .entries()
        .iter()
        .filter(|entry| !entry.canonical)
        .filter_map(|entry| {
            let canonical_term = entry.canonical_term.as_deref()?;
            let canonical_slug = slug_by_term.get(canonical_term).copied()?;
            Some(JsonExportRedirect {
                term: &entry.term,
                canonical_term,
                canonical_slug,
                summary: &entry.summary,
            })
        })
        .collect();
    redirects.sort_by(|left, right| left.term.cmp(right.term));

    let payload = JsonExport {
        version,
        locale: registry
            .locale()
            .or_else(|| grammar.locale())
            .unwrap_or("en"),
        entries,
        redirects,
        grammar: grammar.productions(),
    };
    serde_json::to_string_pretty(&payload)
        .map_err(|err| ExplainError::new(format!("failed to render JSON: {err}")))
}

/// Render all entries in one category.
///
/// Unlike [`render_list`], category output includes legacy entries. This makes category views
/// useful for auditing a whole documentation area. Matches exactly and preserves registry order.
/// `None` means no entries have that category; otherwise the result is a newline-terminated,
/// term/summary table. No printing or lookup normalization occurs.
pub fn render_category(registry: &Registry, category: &str) -> Option<String> {
    let entries = registry.by_category(category);
    if entries.is_empty() {
        return None;
    }

    let mut out = String::new();
    let term_width = entries
        .iter()
        .map(|entry| display_width(&entry.term))
        .max()
        .unwrap_or(0);
    for entry in entries {
        push_padded(&mut out, &entry.term, term_width);
        out.push_str("  ");
        out.push_str(&entry.summary);
        out.push('\n');
    }
    Some(out)
}

/// Saturate padding for unexpectedly wider values instead of truncating reference terms.
fn push_padded(out: &mut String, value: &str, width: usize) {
    out.push_str(value);
    let padding = width.saturating_sub(display_width(value));
    out.push_str(&" ".repeat(padding));
}

/// Count scalar values for simple table alignment; combining/wide characters are not measured as
/// terminal cells, so this is deliberately not a general Unicode layout API.
fn display_width(value: &str) -> usize {
    value.chars().count()
}

/// Group order shared by the plain and JSON list renderings.
const LIST_KIND_ORDER: [Kind; 8] = [
    Kind::Keyword,
    Kind::Operator,
    Kind::Annotation,
    Kind::Literal,
    Kind::Modifier,
    Kind::Type,
    Kind::Concept,
    Kind::Conversion,
];

/// Borrowed subset used by list JSON; avoids exposing full reference bodies in an inventory.
#[derive(Serialize)]
struct JsonListRow<'a> {
    /// Deterministic flat ASCII URL slug for this canonical entry.
    slug: &'a str,
    /// Display spelling, already projected if the registry uses a reader pack.
    term: &'a str,
    /// Machine-readable reference taxonomy, serialized in kebab case.
    kind: Kind,
    /// Topic bucket copied without localization or normalization here.
    category: &'a str,
    /// List description; no body or structured examples are included.
    summary: &'a str,
}

/// Complete single-shot JSON catalog emitted by `faber explain --export`.
#[derive(Serialize)]
struct JsonExport<'a> {
    /// Compiler/CLI release version embedded in this binary.
    version: &'a str,
    /// Active reader locale ID (`en`, `la`, ...).
    locale: &'a str,
    /// Canonical explain entries in list order, each carrying a unique flat ASCII `slug`.
    entries: Vec<&'a Entry>,
    /// Legacy redirect mappings pointing to their canonical term and flat URL `canonical_slug`.
    redirects: Vec<JsonExportRedirect<'a>>,
    /// Embedded EBNF grammar productions projected into `locale`, in authored order.
    grammar: &'a [crate::explain_grammar::GrammarProduction],
}

/// One legacy redirect row in [`JsonExport`].
#[derive(Serialize)]
struct JsonExportRedirect<'a> {
    /// Historical or legacy query spelling.
    term: &'a str,
    /// Canonical replacement term in the active reader locale.
    canonical_term: &'a str,
    /// Flat ASCII URL slug of the canonical target entry.
    canonical_slug: &'a str,
    /// Migration guidance summary.
    summary: &'a str,
}

/// Preserve alternate-key provenance without changing the exact-entry JSON shape.
#[derive(Serialize)]
struct JsonLookup<'a> {
    /// Exact user query, retained even when the resolved entry uses another term.
    query: &'a str,
    /// `alias` or `legacy`; exact hits bypass this wrapper entirely.
    resolved_via: &'static str,
    /// Entry owning the matched key, not necessarily the replacement entry.
    entry: &'a Entry,
    /// Replacement for a legacy hit; omitted, rather than JSON null, for alias hits.
    #[serde(skip_serializing_if = "Option::is_none")]
    canonical: Option<&'a Entry>,
}

/// Member hits carry the parent page plus the member the query named, so a JSON consumer can tell
/// a documented member from one the page does not mention.
#[derive(Serialize)]
struct JsonMember<'a> {
    /// Exact user query, including its call parentheses when it had them.
    query: &'a str,
    /// Always `member`; keeps the wrapper shape explicit for consumers.
    resolved_via: &'static str,
    /// Canonical parent entry whose page the renderer shows.
    entry: &'a Entry,
    /// Member name taken from the query, without `()`.
    method: &'a str,
    /// Whether the parent page's own text names the method.
    documented: bool,
}

/// Norma standard-library module lookup wrapper, carrying the module's embedded
/// `+++ latex explain` payload when present alongside the `faber doc` command pointer.
#[derive(Serialize)]
struct JsonNormaModule<'a> {
    /// Exact user query, including its call parentheses when it had them.
    query: &'a str,
    /// Always `norma_module`; keeps the wrapper shape explicit for consumers.
    resolved_via: &'static str,
    /// Full `norma:<module>` or `faber:<module>` module path.
    module: &'a str,
    /// Optional member name following `.` (without trailing `()`).
    member: Option<&'a str>,
    /// Companion `faber doc` command for live exported signatures.
    doc_command: String,
    /// Raw LaTeX explanation from the module's `+++ latex explain` section; omitted when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    explain_latex: Option<&'a str>,
}

/// Match `norma:<module>` or `norma:<module>.<member>` (optionally with `()`).
/// Strip a single leading `.` (such as `.substring`) and trailing `()` or `(` (such as `join(`)
/// for fallback lookup after exact resolution misses.
fn strip_lookup_affixes(query: &str) -> &str {
    let without_dot = query
        .strip_prefix('.')
        .filter(|rest| !rest.is_empty() && !rest.starts_with('.'))
        .unwrap_or(query);
    without_dot
        .strip_suffix("()")
        .or_else(|| without_dot.strip_suffix('('))
        .filter(|rest| !rest.is_empty())
        .unwrap_or(without_dot)
}

/// Extract the trimmed `+++ latex explain` section from an embedded Norma module, if present.
fn embedded_norma_explain_latex(module_name: &str) -> Option<String> {
    let module = crate::package::embedded_runtime::stdlib_bundle()
        .modules
        .get(module_name)?;
    let split = radix::module::driver::split_frontmatter(&module.source).ok()?;
    let explain = split.explain_section()?;
    let trimmed = explain.content.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn lookup_norma_module<'a>(query: &str) -> Option<Lookup<'a>> {
    let (prefix, rest) = if let Some(rest) = query.strip_prefix("faber:") {
        ("faber", rest)
    } else if let Some(rest) = query.strip_prefix("norma:") {
        ("norma", rest)
    } else {
        return None;
    };
    let trimmed = rest.strip_suffix("()").unwrap_or(rest);
    let (module_name, member) = match trimmed.split_once('.') {
        Some((mod_name, mem)) if !mod_name.is_empty() && !mem.is_empty() => {
            (mod_name, Some(mem.to_owned()))
        }
        Some(_) => return None,
        None if !trimmed.is_empty() => (trimmed, None),
        None => return None,
    };
    let explain_latex = embedded_norma_explain_latex(module_name);
    Some(Lookup::NormaModule {
        query: query.to_owned(),
        module: format!("{prefix}:{module_name}"),
        member,
        explain_latex,
    })
}

/// Match calls in syntax and explicitly labelled method-reference bullets, not examples or mistakes.
fn entry_documents_member(entry: &Entry, method: &str) -> bool {
    let needle = method.to_lowercase();
    if needle.is_empty() {
        return false;
    }
    let syntax = entry.syntax.to_lowercase();
    let contains_call = |text: &str, require_receiver: bool| {
        text.match_indices(&needle).any(|(start, matched)| {
            let before = &text[..start];
            let after = &text[start + matched.len()..];
            if before
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
                || !after.starts_with('(')
            {
                return false;
            }
            if !require_receiver {
                return true;
            }
            let Some(prefix) = before.strip_suffix('.') else {
                return false;
            };
            let receiver = prefix
                .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
                .unwrap_or("");
            !receiver.is_empty() && syntax.contains(&format!("{receiver}."))
        })
    };
    if contains_call(&syntax, false) {
        return true;
    }
    let mut reference = false;
    let mut table = false;
    for line in entry.body.lines() {
        if line.starts_with("```") || line.starts_with("Common mistakes:") {
            break;
        }
        let line = line.to_lowercase();
        if line.starts_with('•') {
            table = line.contains("full method surface:");
            reference = table
                || line.contains("query methods")
                || line.contains("transform methods")
                || line.contains("split and join")
                || line.contains("classification predicates");
        }
        if reference && contains_call(&line, !table) {
            return true;
        }
    }
    false
}

/// Reject duplicate keys even when they name the same entry; an index error aborts construction.
fn insert_unique(
    map: &mut BTreeMap<String, usize>,
    key: &str,
    index: usize,
    label: &str,
) -> Result<(), ExplainError> {
    if let Some(previous) = map.insert(key.to_owned(), index) {
        return Err(ExplainError::new(format!(
            "duplicate {label} {key} in entries {previous} and {index}"
        )));
    }
    Ok(())
}

impl Kind {
    /// Return the stable lowercase kind spelling used by text output and serde serialization. Every
    /// variant has a nonempty spelling; this does not select a localized reader term.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Keyword => "keyword",
            Kind::Operator => "operator",
            Kind::Annotation => "annotation",
            Kind::Literal => "literal",
            Kind::Type => "type",
            Kind::Modifier => "modifier",
            Kind::Legacy => "legacy",
            Kind::Concept => "concept",
            Kind::Conversion => "conversion",
        }
    }

    /// Keep list section headings separate from machine-readable taxonomy keys.
    fn list_title(self) -> &'static str {
        match self {
            Kind::Keyword => "KEYWORDS",
            Kind::Operator => "OPERATORS",
            Kind::Annotation => "ANNOTATIONS",
            Kind::Literal => "LITERALS",
            Kind::Type => "TYPES",
            Kind::Modifier => "MODIFIERS",
            Kind::Legacy => "LEGACY",
            Kind::Concept => "CONCEPTS",
            Kind::Conversion => "CONVERSIONS",
        }
    }
}

/// Search normalizes case/edge whitespace; exact lookup intentionally does neither.
fn normalize_query(query: &str) -> String {
    query.trim().to_lowercase()
}

/// Choose the strongest field match; `None` means no match or an empty normalized query. Lower
/// field biases prefer names over prose without relying on corpus traversal order.
fn search_score(entry: &Entry, query: &str) -> Option<u8> {
    if query.is_empty() {
        return None;
    }

    // Lower is better. Bias keeps exact/current terminology above prose hits while still allowing
    // body text to make an entry discoverable.
    let mut best: Option<u8> = None;
    score_field(&mut best, &entry.term, query, 0);

    for alias in &entry.aliases {
        score_field(&mut best, alias, query, 1);
    }

    for legacy in &entry.legacy {
        score_field(&mut best, legacy, query, 1);
    }

    if let Some(canonical_term) = &entry.canonical_term {
        score_field(&mut best, canonical_term, query, 1);
    }

    score_field(&mut best, &entry.summary, query, 3);
    score_field(&mut best, &entry.syntax, query, 3);
    for rule in &entry.grammar_rules {
        score_field(&mut best, &rule.id, query, 3);
        score_field(&mut best, &rule.rhs, query, 4);
    }
    for related in &entry.related {
        score_field(&mut best, related, query, 3);
    }
    if let Some(latex) = &entry.explain_latex {
        score_field(&mut best, latex, query, 4);
    }
    score_field(&mut best, &entry.body, query, 4);

    best
}

/// Combine field bias with exact/prefix/substring quality and retain the lowest score. The caller
/// supplies an already lowercased, nonempty query and small non-overflowing biases.
fn score_field(best: &mut Option<u8>, candidate: &str, query: &str, bias: u8) {
    let candidate = candidate.to_lowercase();
    let score = if candidate == query {
        Some(bias)
    } else if candidate.starts_with(query) {
        Some(bias + 1)
    } else if candidate.contains(query) {
        Some(bias + 2)
    } else {
        None
    };

    if let Some(score) = score {
        match best {
            Some(current) if *current <= score => {}
            _ => *best = Some(score),
        }
    }
}
