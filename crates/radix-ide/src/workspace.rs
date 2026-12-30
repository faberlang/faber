//! Multi-file workspace session with in-memory dirty overlays, automatic
//! `faber.toml` import-template discovery, cached document analyses, and
//! cross-file hover, definition, references, and workspace symbol search.
//!
//! Shared by both `radix-lsp` (`faber lsp`) and `radix-mcp` (`faber mcp serve`).

use crate::diagnostics::{DocumentAnalysis, inspect_document, inspect_document_with_discovery};
use crate::index::{HoverInfo, SymbolHit};
use crate::source::TextSpan;
use radix_module::driver::Config;
use radix_module::locale::LocalePack;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Safety limit on files scanned during workspace-wide symbol or reference queries.
const MAX_WORKSPACE_FILES: usize = 512;

/// One resolved source location across files in a workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceLocation {
    /// Canonical or lexically normalized path of the owning `.fab` file.
    pub path: PathBuf,
    /// Raw-document UTF-8 byte span inside `path`.
    pub span: TextSpan,
}

/// One symbol match returned by workspace-wide symbol search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceSymbolHit {
    /// Owning `.fab` file path.
    pub path: PathBuf,
    /// Matched symbol metadata inside `path`.
    pub hit: SymbolHit,
}

#[derive(Debug, Clone)]
struct CachedDocument {
    /// Exact raw source text that produced `analysis`.
    text: String,
    /// Monotonic overlay generation at the time this document was analyzed.
    overlay_generation: u64,
    /// Cached diagnostics and semantic index.
    analysis: DocumentAnalysis,
}

/// Stateful multi-file IDE workspace engine shared by LSP and MCP adapters.
pub struct WorkspaceSession {
    compiler_config: Config,
    diagnostics_pack: Option<LocalePack>,
    roots: Vec<PathBuf>,
    overlays: BTreeMap<PathBuf, String>,
    overlay_generation: u64,
    cache: BTreeMap<PathBuf, CachedDocument>,
}

impl WorkspaceSession {
    /// Create a new workspace session with the given compiler configuration and
    /// diagnostic rendering locale pack.
    #[must_use]
    pub fn new(compiler_config: Config, diagnostics_pack: Option<LocalePack>) -> Self {
        Self {
            compiler_config,
            diagnostics_pack,
            roots: Vec::new(),
            overlays: BTreeMap::new(),
            overlay_generation: 0,
            cache: BTreeMap::new(),
        }
    }

    /// Attach initial workspace root directories used for workspace symbol search
    /// and cross-file reference scanning.
    #[must_use]
    pub fn with_roots<I, P>(mut self, roots: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        for root in roots {
            self.add_root(root.as_ref());
        }
        self
    }

    /// Register one workspace root directory (deduplicated).
    pub fn add_root(&mut self, root: &Path) {
        let normalized = normalize_workspace_path(root);
        if !self.roots.contains(&normalized) {
            self.roots.push(normalized);
        }
    }

    /// Borrow configured workspace roots.
    #[must_use]
    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    /// Borrow the base compiler config.
    #[must_use]
    pub fn compiler_config(&self) -> &Config {
        &self.compiler_config
    }

    /// Borrow the diagnostic locale pack.
    #[must_use]
    pub fn diagnostics_pack(&self) -> Option<&LocalePack> {
        self.diagnostics_pack.as_ref()
    }

    /// Install or update an unsaved in-memory overlay for `path`.
    ///
    /// Bumps the overlay generation so dependent files re-analyze against the
    /// new buffer contents on their next query.
    pub fn set_overlay(&mut self, path: &Path, text: String) {
        let key = normalize_workspace_path(path);
        if self.overlays.get(&key).map(String::as_str) == Some(text.as_str()) {
            return;
        }
        self.overlays.insert(key, text);
        self.overlay_generation = self.overlay_generation.saturating_add(1);
    }

    /// Remove an in-memory overlay for `path` (reverts to on-disk contents).
    pub fn remove_overlay(&mut self, path: &Path) {
        let key = normalize_workspace_path(path);
        if self.overlays.remove(&key).is_some() {
            self.overlay_generation = self.overlay_generation.saturating_add(1);
        }
    }

    /// Borrow all currently active in-memory dirty file overlays.
    #[must_use]
    pub fn overlays(&self) -> &BTreeMap<PathBuf, String> {
        &self.overlays
    }

    /// Read the active text for `path` (dirty overlay first, then disk).
    ///
    /// # Errors
    ///
    /// Returns an error message if `path` is not in the overlay and cannot be read.
    pub fn read_text(&self, path: &Path) -> Result<String, String> {
        let key = normalize_workspace_path(path);
        if let Some(overlay) = self.overlays.get(&key) {
            return Ok(overlay.clone());
        }
        fs::read_to_string(&key).map_err(|err| format!("failed to read '{}': {err}", key.display()))
    }

    /// Inspect an isolated in-memory source snippet with no filesystem import discovery.
    #[must_use]
    pub fn inspect_ephemeral_source(&self, name: &str, raw_source: &str) -> DocumentAnalysis {
        inspect_document(
            name,
            raw_source,
            &self.compiler_config,
            self.diagnostics_pack.as_ref(),
        )
    }

    /// Analyze (or return the fresh cached analysis for) `path`, resolving local
    /// sibling imports, `faber.toml` `[paths]` templates, `norma:*`, and dirty overlays.
    ///
    /// # Errors
    ///
    /// Returns an error message if `path` is neither overlaid nor readable on disk.
    pub fn analyze_file(&mut self, path: &Path) -> Result<(&str, &DocumentAnalysis), String> {
        let key = normalize_workspace_path(path);
        let text = self.read_text(&key)?;

        let cache_hit = self.cache.get(&key).is_some_and(|entry| {
            entry.overlay_generation == self.overlay_generation && entry.text == text
        });
        if !cache_hit {
            let analysis = self.run_analysis_for_path(&key, &text);
            self.cache.insert(
                key.clone(),
                CachedDocument {
                    text,
                    overlay_generation: self.overlay_generation,
                    analysis,
                },
            );
        }

        let Some(entry) = self.cache.get(&key) else {
            return Err(format!("internal cache miss for '{}'", key.display()));
        };
        Ok((entry.text.as_str(), &entry.analysis))
    }

    /// Resolve hover at `raw_byte` in `path`, following cross-file imports when
    /// the cursor sits on an imported symbol or namespace member.
    pub fn hover(&mut self, path: &Path, raw_byte: usize) -> Option<HoverInfo> {
        let key = normalize_workspace_path(path);
        let (_, analysis) = self.analyze_file(&key).ok()?;
        let ext = analysis.index.external_ref_at_byte(raw_byte).cloned();
        let local = analysis.index.hover_at_byte(raw_byte);

        // Prefer target-file hover when hovering an imported member (`math.add`,
        // selective import `add`, or `math.Point`) so doc comments and exact
        // signatures from the defining module appear, following re-exported
        // derived-space aliases transitively.
        if let Some(ext_ref) = ext
            && let Some(member) = ext_ref.member_name.as_deref()
            && let Some((_, hit)) = self.resolve_external_member(&ext_ref.target_path, member)
        {
            return Some(HoverInfo {
                markdown: hit.hover_markdown,
                span: ext_ref.span,
            });
        }

        local
    }

    /// Resolve go-to-definition at `raw_byte` in `path`, jumping across files
    /// when `raw_byte` falls on an imported module, namespace member, or selective import.
    pub fn definition(&mut self, path: &Path, raw_byte: usize) -> Option<WorkspaceLocation> {
        let key = normalize_workspace_path(path);
        let (_, analysis) = self.analyze_file(&key).ok()?;

        if let Some(ext_ref) = analysis.index.external_ref_at_byte(raw_byte).cloned() {
            let target_path = normalize_workspace_path(&ext_ref.target_path);
            if let Some(member) = ext_ref.member_name.as_deref()
                && let Some((resolved_path, hit)) =
                    self.resolve_external_member(&target_path, member)
            {
                return Some(WorkspaceLocation {
                    path: resolved_path,
                    span: hit.selection_span,
                });
            }
            return Some(WorkspaceLocation {
                path: target_path,
                span: TextSpan::default(),
            });
        }

        let span = analysis.index.definition_at_byte(raw_byte)?;
        Some(WorkspaceLocation { path: key, span })
    }

    /// Resolve references across the workspace for the symbol at `raw_byte` in `path`.
    ///
    /// Works identically whether invoked on the defining declaration in the provider
    /// module or on an imported use site in a consumer module.
    pub fn references(
        &mut self,
        path: &Path,
        raw_byte: usize,
        include_declaration: bool,
    ) -> Vec<WorkspaceLocation> {
        let key = normalize_workspace_path(path);
        let Ok((_, analysis)) = self.analyze_file(&key) else {
            return Vec::new();
        };

        // Case 1: cursor is on an imported symbol in a consumer file.
        if let Some(ext_ref) = analysis.index.external_ref_at_byte(raw_byte).cloned() {
            let target_path = normalize_workspace_path(&ext_ref.target_path);
            if let Some(member_name) = ext_ref.member_name.as_deref() {
                return self.references_for_target(&target_path, member_name, include_declaration);
            }
            return self.module_import_references(&target_path);
        }

        // Case 2: cursor is on a local definition or local use.
        let local_spans = analysis
            .index
            .references_at_byte(raw_byte, include_declaration);
        let target_names = analysis.index.equivalent_reference_names_at_byte(raw_byte);
        let mut locations: Vec<WorkspaceLocation> = local_spans
            .into_iter()
            .map(|span| WorkspaceLocation {
                path: key.clone(),
                span,
            })
            .collect();

        // Top-level declarations and qualified members can be imported or referenced
        // from other workspace files (directly or through re-exported derived spaces)
        // or from this file's `+++ faber test` section. Local bindings and parameters
        // return an empty target list.
        if !target_names.is_empty() {
            let seeds = target_names
                .into_iter()
                .map(|name| (key.clone(), name))
                .collect();
            self.collect_transitive_external_refs(seeds, &mut locations);
        }

        sort_and_dedup_locations(&mut locations);
        locations
    }

    /// Search for symbols matching `query` across all `.fab` files in the configured
    /// workspace roots and open overlays.
    ///
    /// Uses semantic indexes for both cached and uncached files, prefiltering
    /// uncached files by their source text before analysis.
    pub fn workspace_symbols(&mut self, query: &str) -> Vec<WorkspaceSymbolHit> {
        let files = self.candidate_workspace_files(None);
        let trimmed = query.trim();
        let mut results = Vec::new();
        for file in files {
            if self.cached_fresh_analysis(&file).is_none() {
                let Ok(text) = self.read_text(&file) else {
                    continue;
                };
                if !trimmed.is_empty() && !query_prefilter_matches(&text, trimmed) {
                    continue;
                }
            }
            if let Ok((_, analysis)) = self.analyze_file(&file) {
                for hit in analysis.index.find_symbols(query) {
                    results.push(WorkspaceSymbolHit {
                        path: file.clone(),
                        hit,
                    });
                }
            }
        }
        results.sort_by(|a, b| {
            a.path
                .cmp(&b.path)
                .then_with(|| a.hit.selection_span.start.cmp(&b.hit.selection_span.start))
        });
        results
    }

    fn resolve_external_member(
        &mut self,
        target_path: &Path,
        member: &str,
    ) -> Option<(PathBuf, SymbolHit)> {
        let mut current_path = normalize_workspace_path(target_path);
        let mut current_member = member.to_owned();
        let mut visited = BTreeSet::new();
        while visited.insert((current_path.clone(), current_member.clone())) {
            let (_, target_analysis) = self.analyze_file(&current_path).ok()?;
            if let Some(hit) = target_analysis
                .index
                .top_level_definition_by_name(&current_member)
                .or_else(|| {
                    target_analysis
                        .index
                        .definition_by_name(&current_member)
                        .into_iter()
                        .next()
                })
            {
                return Some((current_path, hit));
            }
            if let Some((next_path, next_member)) = target_analysis
                .index
                .external_space_member_alias(&current_member)
            {
                current_path = normalize_workspace_path(next_path);
                current_member = next_member.to_owned();
                continue;
            }
            return None;
        }
        None
    }

    fn references_for_target(
        &mut self,
        target_path: &Path,
        member_name: &str,
        include_declaration: bool,
    ) -> Vec<WorkspaceLocation> {
        let mut locations = Vec::new();
        let mut seeds = BTreeSet::new();
        let mut current_path = normalize_workspace_path(target_path);
        let mut current_member = member_name.to_owned();
        let mut visited = BTreeSet::new();
        while visited.insert((current_path.clone(), current_member.clone())) {
            seeds.insert((current_path.clone(), current_member.clone()));
            let Ok((_, target_analysis)) = self.analyze_file(&current_path) else {
                break;
            };
            let has_local_def = target_analysis
                .index
                .resolves_external_member_locally(&current_member);
            let (local_spans, resolved_names) = target_analysis
                .index
                .external_member_references(&current_member, include_declaration);
            for name in resolved_names {
                seeds.insert((current_path.clone(), name));
            }
            if has_local_def {
                for span in local_spans {
                    locations.push(WorkspaceLocation {
                        path: current_path.clone(),
                        span,
                    });
                }
                break;
            }
            if let Some((next_path, next_member)) = target_analysis
                .index
                .external_space_member_alias(&current_member)
            {
                current_path = normalize_workspace_path(next_path);
                current_member = next_member.to_owned();
                continue;
            }
            break;
        }
        self.collect_transitive_external_refs(seeds.into_iter().collect(), &mut locations);
        sort_and_dedup_locations(&mut locations);
        locations
    }

    fn collect_transitive_external_refs(
        &mut self,
        seeds: Vec<(PathBuf, String)>,
        locations: &mut Vec<WorkspaceLocation>,
    ) {
        let cached_root_candidates =
            (!self.roots.is_empty()).then(|| self.candidate_workspace_files(None));
        let mut visited_targets: BTreeSet<(PathBuf, String)> = seeds.iter().cloned().collect();
        let mut queue: VecDeque<(PathBuf, String)> = seeds.into_iter().collect();
        while let Some((cur_path, cur_name)) = queue.pop_front() {
            let member_needle = cur_name.rsplit('.').next().unwrap_or(&cur_name);
            let owner_needle = cur_name.split_once('.').map(|(owner, _)| owner);
            let per_path_candidates;
            let candidates = match cached_root_candidates.as_deref() {
                Some(list) => list,
                None => {
                    per_path_candidates = self.candidate_workspace_files(Some(&cur_path));
                    per_path_candidates.as_slice()
                }
            };
            for candidate in candidates {
                if !self.candidate_may_contain(candidate, member_needle)
                    && !owner_needle
                        .is_some_and(|owner| self.candidate_may_contain(candidate, owner))
                {
                    continue;
                }
                if let Ok((_, other_analysis)) = self.analyze_file(candidate) {
                    for span in other_analysis
                        .index
                        .external_refs_to(&cur_path, Some(&cur_name))
                    {
                        locations.push(WorkspaceLocation {
                            path: candidate.clone(),
                            span,
                        });
                    }
                    for alias in other_analysis
                        .index
                        .external_space_member_aliases_to(&cur_path, &cur_name)
                    {
                        let next = (candidate.clone(), alias);
                        if visited_targets.insert(next.clone()) {
                            queue.push_back(next);
                        }
                    }
                }
            }
        }
    }

    fn module_import_references(&mut self, target_path: &Path) -> Vec<WorkspaceLocation> {
        let mut locations = Vec::new();
        let candidates = self.candidate_workspace_files(Some(target_path));
        // An import can name a directory, template, or alias instead of the target stem.
        for candidate in candidates {
            if let Ok((_, other_analysis)) = self.analyze_file(&candidate) {
                for span in other_analysis.index.external_refs_to(target_path, None) {
                    locations.push(WorkspaceLocation {
                        path: candidate.clone(),
                        span,
                    });
                }
            }
        }
        sort_and_dedup_locations(&mut locations);
        locations
    }

    #[cfg(test)]
    pub(crate) fn has_fresh_analysis(&self, path: &Path) -> bool {
        self.cached_fresh_analysis(&normalize_workspace_path(path))
            .is_some()
    }

    fn cached_fresh_analysis(&self, key: &Path) -> Option<&DocumentAnalysis> {
        let entry = self.cache.get(key)?;
        if entry.overlay_generation != self.overlay_generation {
            return None;
        }
        if let Some(overlaid) = self.overlays.get(key) {
            return (entry.text == *overlaid).then_some(&entry.analysis);
        }
        let disk_text = fs::read_to_string(key).ok()?;
        (entry.text == disk_text).then_some(&entry.analysis)
    }

    fn candidate_may_contain(&self, candidate: &Path, needle: &str) -> bool {
        if needle.is_empty() || self.cached_fresh_analysis(candidate).is_some() {
            return true;
        }
        self.read_text(candidate)
            .is_ok_and(|text| contains_case_insensitive(&text, needle))
    }

    fn run_analysis_for_path(&self, path: &Path, text: &str) -> DocumentAnalysis {
        let mut config = self.compiler_config.clone();
        if !self.overlays.is_empty() {
            config = config.with_source_overlay(self.overlays.clone());
        }
        let templates = discover_manifest_templates(path);
        let name = path.display().to_string();
        inspect_document_with_discovery(
            &name,
            text,
            templates.as_ref(),
            &config,
            self.diagnostics_pack.as_ref(),
        )
    }

    fn candidate_workspace_files(&self, anchor_file: Option<&Path>) -> Vec<PathBuf> {
        let mut files = BTreeSet::new();
        for overlaid in self.overlays.keys() {
            files.insert(overlaid.clone());
        }
        let mut scan_roots: Vec<PathBuf> = self.roots.clone();
        if scan_roots.is_empty()
            && let Some(anchor) = anchor_file
            && let Some(root) = nearest_package_or_parent_dir(anchor)
        {
            scan_roots.push(root);
        }
        for root in scan_roots {
            for priority_dir in prioritized_package_dirs(&root) {
                collect_fab_files_bounded(&priority_dir, &mut files, MAX_WORKSPACE_FILES);
                if files.len() >= MAX_WORKSPACE_FILES {
                    break;
                }
            }
            if files.len() >= MAX_WORKSPACE_FILES {
                break;
            }
            collect_fab_files_bounded(&root, &mut files, MAX_WORKSPACE_FILES);
            if files.len() >= MAX_WORKSPACE_FILES {
                break;
            }
        }
        files.into_iter().collect()
    }
}

/// Canonicalize when possible, falling back to lexical normalization so unsaved
/// overlay paths and on-disk paths share consistent map keys.
#[must_use]
pub fn normalize_workspace_path(path: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(path) {
        return canonical;
    }
    if let (Some(parent), Some(file_name)) = (path.parent(), path.file_name())
        && !parent.as_os_str().is_empty()
        && let Ok(canonical_parent) = fs::canonicalize(parent)
    {
        return canonical_parent.join(file_name);
    }
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(comp.as_os_str());
                }
            }
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(comp.as_os_str());
            }
        }
    }
    normalized
}

fn nearest_package_or_parent_dir(file: &Path) -> Option<PathBuf> {
    let start = file.parent()?;
    for ancestor in start.ancestors() {
        if ancestor.join("faber.toml").is_file() {
            return Some(normalize_workspace_path(ancestor));
        }
    }
    if start.is_dir() {
        Some(normalize_workspace_path(start))
    } else {
        None
    }
}

/// Walk up from `file` to the nearest `faber.toml` and extract `[paths]`
/// import template entries (`name = "rel/dir"`, excluding `source`).
fn discover_manifest_templates(file: &Path) -> Option<BTreeMap<String, String>> {
    let start = file.parent()?;
    for ancestor in start.ancestors() {
        let manifest = ancestor.join("faber.toml");
        if manifest.is_file() {
            let content = fs::read_to_string(&manifest).ok()?;
            let templates = parse_manifest_path_templates(&content);
            return (!templates.is_empty()).then_some(templates);
        }
    }
    None
}

/// Return package source directories (`[paths] source`, `tests`) under `root`
/// so bounded workspace scans index authored package code before docs/fixtures.
fn prioritized_package_dirs(root: &Path) -> Vec<PathBuf> {
    let manifest = root.join("faber.toml");
    let Ok(content) = fs::read_to_string(&manifest) else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    if let Some(source_rel) = parse_manifest_paths_entry(&content, "source") {
        let candidate = root.join(source_rel);
        if candidate.is_dir() {
            dirs.push(candidate);
        }
    }
    let tests_dir = root.join("tests");
    if tests_dir.is_dir() {
        dirs.push(tests_dir);
    }
    dirs
}

/// Extract a single string key from `[paths]` in `faber.toml`.
fn parse_manifest_paths_entry(manifest: &str, wanted_key: &str) -> Option<String> {
    let mut in_paths_section = false;
    for raw_line in manifest.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_paths_section = line[1..line.len() - 1].trim() == "paths";
            continue;
        }
        if !in_paths_section {
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        if raw_key.trim().trim_matches('"') == wanted_key
            && let Some(unquoted) = raw_val
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
        {
            return Some(unquoted.to_owned());
        }
    }
    None
}

/// Minimal zero-dependency parser for string `key = "value"` entries inside `[paths]`
/// in `faber.toml` (ignoring `source` and `library_home`).
fn parse_manifest_path_templates(manifest: &str) -> BTreeMap<String, String> {
    let mut templates = BTreeMap::new();
    let mut in_paths_section = false;
    for raw_line in manifest.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            in_paths_section = header == "paths";
            continue;
        }
        if !in_paths_section {
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim().trim_matches('"');
        if key.is_empty() || matches!(key, "source" | "library_home" | "output" | "target") {
            continue;
        }
        let val = raw_val.trim();
        if let Some(unquoted) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            templates.insert(key.to_owned(), unquoted.to_owned());
        }
    }
    templates
}

fn collect_fab_files_bounded(dir: &Path, out: &mut BTreeSet<PathBuf>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut sorted: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    sorted.sort();
    for path in sorted {
        if out.len() >= limit {
            break;
        }
        if path.is_dir() {
            let skip = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                matches!(
                    n,
                    "target" | ".git" | "node_modules" | ".faber" | "dist" | "build"
                )
            });
            if !skip {
                collect_fab_files_bounded(&path, out, limit);
            }
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("fab") {
            out.insert(normalize_workspace_path(&path));
        }
    }
}

fn query_prefilter_matches(haystack: &str, query: &str) -> bool {
    if query.contains('.') {
        return query
            .split('.')
            .filter(|seg| !seg.is_empty())
            .all(|seg| contains_case_insensitive(haystack, seg));
    }
    contains_case_insensitive(haystack, query)
}

fn contains_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.is_ascii() {
        let needle_bytes = needle.as_bytes();
        return haystack
            .as_bytes()
            .windows(needle_bytes.len())
            .any(|window| window.eq_ignore_ascii_case(needle_bytes));
    }
    haystack.to_lowercase().contains(&needle.to_lowercase())
}

fn sort_and_dedup_locations(locations: &mut Vec<WorkspaceLocation>) {
    locations.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.span.start.cmp(&b.span.start))
            .then_with(|| a.span.end.cmp(&b.span.end))
    });
    locations.dedup();
}
