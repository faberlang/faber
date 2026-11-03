//! Pure path-pattern selection for package test-source loading.
//!
//! The package loader in `analyze` applies these filters to `.proba` roots;
//! production `.fab` modules remain available through imports. This selects
//! source files, not individual test names, suites, or tags within those files.
//! Patterns match normalized relative-path text, with excludes taking precedence
//! over includes. Only `*` is special, and it crosses directory separators. A
//! nonempty filter changes the directory loader's seed set to selected test
//! roots; it does not prevent their production imports from entering the graph.
//!
//! No files are read and no diagnostics are produced; patterns have no separate
//! validation step. Path normalization is lexical and lossy, not a containment
//! check: callers supply paths in a common source-root namespace. Discovery and
//! import safety checks live in `source_files` and `import_graph`, respectively.

use std::path::{Component, Path};

/// Include/exclude selection for test sources relative to a package source root.
///
/// An empty include list permits every path unless excluded. Otherwise at least
/// one include must match; any matching exclude still rejects the path. The
/// default filter therefore allows all paths. List order has no significance.
///
/// Matching is case-sensitive and follows `path_pattern_matches`, not a shell
/// or filesystem glob API: `*` spans `/`, while `?`, brackets, and escapes have
/// no special meaning. Bare names can select basenames at any directory depth.
/// Neither path text nor patterns are case-folded or Unicode-normalized; a
/// case-insensitive filesystem does not make this string matcher insensitive.
#[derive(Debug, Clone, Default)]
pub struct TestSourceFilter {
    /// Alternatives that admit a path; empty means no inclusion restriction.
    /// An empty string is a literal empty-path pattern, not an absent pattern.
    /// Entries use the same separator normalization as `allows_relative`.
    pub include: Vec<String>,
    /// Patterns that veto a path even when an include matches; empty vetoes none.
    /// Uses the same wildcard and bare-basename rules as `include`.
    pub exclude: Vec<String>,
}

impl TestSourceFilter {
    /// Whether both pattern lists are empty, meaning no selection restriction.
    ///
    /// The directory loader also uses this structural test to choose between
    /// seeding all production sources and seeding only matching test roots.
    /// This tests stored lists, not whether their patterns happen to allow all
    /// paths. For example, an include list containing `*` is not empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.include.is_empty() && self.exclude.is_empty()
    }

    /// Replace inclusion patterns with the spelling of an explicit test path.
    ///
    /// Clones `existing`, or starts from the default when it is `None`, preserving
    /// all excludes. `source_root` and `path` should use the same lexical prefix;
    /// neither is canonicalized and the extension is not checked here.
    ///
    /// The resulting string is still interpreted by the ordinary pattern matcher,
    /// not as an exact-path identity. In particular, a root-level `cache.proba`
    /// also matches that basename in nested directories, and any `*` in the path
    /// remains a wildcard. An existing exclude can still veto the explicit path.
    #[must_use]
    pub fn restricting_explicit_proba(
        existing: Option<&Self>,
        source_root: &Path,
        path: &Path,
    ) -> Self {
        let mut filter = existing.cloned().unwrap_or_default();
        filter.include = vec![relative_display(source_root, path)];
        filter
    }

    /// Decide whether a path passes this filter in the source-root namespace.
    ///
    /// Callers apply this only to test roots; this method does not check an
    /// extension and would filter `.fab` paths too. Prefix stripping is lexical;
    /// when it fails, the path's normal components are used instead. Root, `.`
    /// and `..` components are omitted and non-UTF-8 components are displayed
    /// lossily. Do not use this result to establish filesystem containment.
    #[must_use]
    pub fn allows_path(&self, source_root: &Path, path: &Path) -> bool {
        let rel = relative_display(source_root, path);
        self.allows_relative(&rel)
    }

    /// Match relative-path text, applying includes first and excludes last.
    ///
    /// Backslashes become `/` and repeated leading `./` prefixes are removed;
    /// interior dot components are not resolved. This differs from `allows_path`,
    /// whose component-based conversion discards parent components rather than
    /// keeping their text. No filesystem access or extension validation occurs.
    /// Empty text is permitted and obeys the same pattern rules as any other input.
    /// Both pattern lists are borrowed unchanged; normalized copies are used
    /// only for this decision, with no caching between calls.
    #[must_use]
    pub fn allows_relative(&self, rel: &str) -> bool {
        let rel = normalize_rel(rel);
        if !self.include.is_empty() {
            let included = self
                .include
                .iter()
                .any(|pattern| path_pattern_matches(pattern, &rel));
            if !included {
                return false;
            }
        }
        if self
            .exclude
            .iter()
            .any(|pattern| path_pattern_matches(pattern, &rel))
        {
            return false;
        }
        true
    }
}

/// Give patterns and path text the same separator and leading-prefix spelling.
/// This is not path resolution: interior `.` and `..` components remain text.
fn normalize_rel(rel: &str) -> String {
    rel.replace('\\', "/").trim_start_matches("./").to_owned()
}

/// Build a slash-separated display key without consulting the filesystem.
///
/// Keeping only normal components suits already-discovered package paths;
/// dropping parent/root components must not be mistaken for proving containment.
fn relative_display(source_root: &Path, path: &Path) -> String {
    let relative = path.strip_prefix(source_root).unwrap_or(path);
    let mut parts = Vec::new();
    for component in relative.components() {
        if let Component::Normal(part) = component {
            parts.push(part.to_string_lossy());
        }
    }
    parts.join("/")
}

/// Match a case-sensitive path pattern, including the bare-name convenience.
///
/// Both inputs have backslashes replaced with `/` and repeated leading `./`
/// removed. A full-string match is attempted with `*` accepting zero or more
/// bytes, including `/`; every other character is literal. An empty pattern
/// matches only empty normalized text.
///
/// A pattern containing neither `/` nor `*` can also match the final filename
/// at any depth, either literally or with a `.proba`/`.fab` suffix added or
/// stripped. Trailing suffix stripping uses `trim_end_matches`, so repeated
/// occurrences of the same suffix are stripped as well. Bare-name matching is
/// only a fallback: patterns containing `/` or `*` must match the complete path.
/// Thus `math` can select `nested/math.proba`, but `math*` cannot skip the leading
/// `nested/`. Representative matches (illustrative text, not filesystem probes):
///
/// ```text
/// pattern       relative path           matches
/// math          nested/math.proba       yes
/// math*         nested/math.proba       no
/// *.proba       nested/math.proba       yes
/// nested/*      nested/deep/math.fab    yes
/// math.proba    nested/math             no
/// ```
///
/// The suffix convenience expands the pattern or strips the filename's suffix;
/// it does not strip a suffix from the pattern itself. No existence or source
/// extension check is implied. Matching uses recursive backtracking and has no
/// pattern-length or work limit; callers should supply short path patterns, not
/// unbounded adversarial input.
#[must_use]
pub fn path_pattern_matches(pattern: &str, rel: &str) -> bool {
    let pattern = normalize_rel(pattern);
    let rel = normalize_rel(rel);
    if pattern.is_empty() {
        return rel.is_empty();
    }
    if glob_match(&pattern, &rel) {
        return true;
    }
    // Bare names are a separate convenience, not an implicit `*/` on every pattern;
    // adding that prefix to wildcard patterns would change directory-sensitive filters.
    if !pattern.contains('/') && !pattern.contains('*') {
        let file_name = rel.rsplit('/').next().unwrap_or(&rel);
        if file_name == pattern
            || file_name == format!("{pattern}.proba")
            || file_name == format!("{pattern}.fab")
            || file_name.trim_end_matches(".proba") == pattern
            || file_name.trim_end_matches(".fab") == pattern
        {
            return true;
        }
    }
    false
}

/// Full-string byte matching for the single-wildcard dialect.
///
/// Byte comparison is sufficient for literal UTF-8 text; `*` has no character
/// or directory-boundary constraints. Multiple stars can revisit the same
/// suffixes, so this is not a linear-time glob implementation.
fn glob_match(pattern: &str, text: &str) -> bool {
    // Keeping the star in the consuming branch lets it absorb any number of bytes;
    // advancing it first lets the remaining literal suffix decide when to stop.
    // Each recursive step shortens a slice, so matching terminates on finite inputs, but
    // recursion depth still grows with pattern/text byte length; there is no stack-depth guard.
    fn rec(p: &[u8], t: &[u8]) -> bool {
        match (p.first(), t.first()) {
            (None, None) => true,
            (Some(b'*'), _) => {
                // Retain the star while consuming input, allowing it to span `/`.
                if rec(&p[1..], t) {
                    return true;
                }
                if !t.is_empty() && rec(p, &t[1..]) {
                    return true;
                }
                false
            }
            (Some(pc), Some(tc)) if pc == tc => rec(&p[1..], &t[1..]),
            _ => false,
        }
    }
    rec(pattern.as_bytes(), text.as_bytes())
}

#[cfg(test)]
#[path = "test_source_filter_test.rs"]
mod test_source_filter_test;
