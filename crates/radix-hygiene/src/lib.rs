//! Text-based production-source hygiene checks for Rust workspace crates.
//!
//! This crate owns source collection, comment/literal scrubbing, pattern counts, and structural
//! assertions, not Faber parsing, HIR/MIR analysis, or product policy. Integration tests choose roots,
//! exclusions, and ceilings: [`collect_production_files`] supplies reusable [`SourceFile`] snapshots
//! to [`count_budgets`], [`scan_command_new`], and [`scan_tool_env_reads`]. Callers enforce the results
//! with [`assert_budgets`] or their own assertions; the companion-module assertion is a separate call.
//! Workspace-wide checks read each member's `hygiene.toml` policy file through
//! [`parse_member_hygiene`] and [`check_workspace_budgets`].
//!
//! A snapshot must keep its original and scrubbed text character-aligned, with matching line breaks.
//! Scans are lexical approximations: they do not resolve Rust names, expand macros, or evaluate build
//! configuration. Counts describe only the supplied files, not a proof that all production code was
//! visited. Budget ratcheting is a caller policy; this crate compares ceilings but stores no history.
//!
//! Collection reads directories and UTF-8 files, silently skipping unreadable entries; companion
//! checks query whether sibling files exist. Missing roots can therefore yield a passing empty scan.
//! Callers requiring coverage must check it themselves. Other scans operate in memory, and explicit
//! assertion functions panic on violations. No files are written, processes launched, environment
//! variables read, or compiler diagnostics emitted here.
//!
//! The integration tests in `tests/scanner.rs`, `tests/env_var_scan.rs`,
//! `tests/lint_suppressions.rs`, and `tests/workspace_budgets.rs` exercise scanner and
//! policy-file behavior; per-member `hygiene.toml` files choose their own production
//! budgets, and `tests/workspace_budgets.rs` enforces every one of them.

use std::fs;
use std::path::{Path, PathBuf};

/// Caller-selected inclusive ceilings for the categories measured by [`count_budgets`].
///
/// Zero forbids any measured match; a positive value permits existing occurrences up to that value.
/// Callers maintain the ratchet by lowering ceilings as occurrences disappear. [`assert_budgets`]
/// checks one observation only and does not enforce monotonicity across runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budgets {
    /// Maximum number of exact `.unwrap()` substrings in scrubbed source.
    pub unwrap: usize,
    /// Maximum number of exact `.expect(` substrings, after any requested `self.expect(` discount.
    pub expect: usize,
    /// Maximum number of exact `panic!(` substrings in scrubbed source.
    pub panic: usize,
    /// Maximum number of exact `unreachable!(` substrings in scrubbed source.
    pub unreachable: usize,
    /// Maximum number of exact `todo!(` substrings in scrubbed source.
    pub todo: usize,
    /// Maximum number of exact `unimplemented!(` substrings in scrubbed source.
    pub unimplemented: usize,
    /// Maximum number of source lines containing the exact substring `let _ =`.
    pub let_underscore: usize,
    /// Maximum number of inline modules recognized by [`count_inline_test_modules`].
    pub inline_test_modules: usize,
    /// Maximum number of supplied files containing at least one exact `#[test]` substring.
    pub test_attr_in_production: usize,
}

/// Aggregate observations over the source snapshots supplied to [`count_budgets`].
///
/// Fields use the same units as [`Budgets`]; they are not all occurrence counts. `Default` sets every
/// field to zero, as does counting an empty slice. These values carry no evidence of scan coverage or
/// of whether the inputs actually excluded test-only files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    /// Exact `.unwrap()` matches in scrubbed source.
    pub unwrap: usize,
    /// Exact `.expect(` matches, less the optional `self.expect(` discount, saturating per file.
    pub expect: usize,
    /// Exact `panic!(` matches in scrubbed source.
    pub panic: usize,
    /// Exact `unreachable!(` matches in scrubbed source.
    pub unreachable: usize,
    /// Exact `todo!(` matches in scrubbed source.
    pub todo: usize,
    /// Exact `unimplemented!(` matches in scrubbed source.
    pub unimplemented: usize,
    /// Lines containing `let _ =`, counted once per matching line.
    pub let_underscore: usize,
    /// Inline modules with a recognized positive `test` configuration attribute.
    pub inline_test_modules: usize,
    /// Files containing `#[test]`, counted once per matching file, not once per attribute.
    pub test_attr_in_production: usize,
}

/// Caller-owned collection settings and policy choices for an integration test.
///
/// [`collect_production_files`] uses only the roots and exclusions. Counting and companion assertions
/// are separate operations; constructing this value does not run or enable them.
#[derive(Debug, Clone)]
pub struct ScanConfig {
    /// Directory roots walked recursively, relative to the process working directory if not absolute.
    /// Empty roots yield no files; overlapping roots can collect the same file more than once.
    pub source_roots: Vec<PathBuf>,
    /// File paths to omit by component-wise `Path::ends_with` matching, not arbitrary string suffixes.
    /// Useful for test-only harnesses within a source root; an empty vector adds no exclusions.
    pub exclude_path_suffixes: Vec<String>,
    /// Suggested discount for parser methods named `expect`, rather than `Result`/`Option` assertions.
    /// Callers must pass this value to [`count_budgets`]; collection does not consume it.
    pub subtract_self_expect: bool,
    /// Caller policy marker with no effect inside this crate. The companion check must be invoked
    /// explicitly with [`assert_companion_tests_use_cfg_path_module_convention`], regardless of value.
    pub check_companion_convention: bool,
}

/// An owned source snapshot shared by the budget, process-construction, and environment-read scans.
///
/// Prefer [`collect_production_files`] for filesystem inputs. For synthetic inputs, set `scrubbed` to
/// [`scrub_rust_source`] applied to the same `content`. Scanners assume, but do not validate, that the
/// two texts have matching character positions and lines; mismatched text can misreport or omit hits.
#[derive(Clone)]
pub struct SourceFile {
    /// Source location used for reporting, path exclusions, and sibling-test lookup.
    /// Collection preserves the walked path without canonicalizing it.
    pub path: PathBuf,
    /// Original UTF-8 source, including comments and literals needed to recover environment names.
    pub content: String,
    /// [`scrub_rust_source`] applied to `content`: one output character per input character, with
    /// newlines preserved and recognized comments/literals blanked. Byte offsets need not match.
    pub scrubbed: String,
}

/// Read and scrub `.rs` files selected by the configured directory roots and path conventions.
///
/// The recursive walk omits child directories named `tests`. It excludes files named `*_test.rs`,
/// `*.test.rs`, or `test_support.rs`, files with a `test_support` path component, and paths matching
/// [`ScanConfig::exclude_path_suffixes`]. It does not inspect module reachability or `cfg` attributes:
/// test-only code with an ordinary production path remains eligible.
///
/// Results follow root order and filesystem iteration order, with no sorting or deduplication.
/// Directory symlinks are followed, with no cycle detection; callers should supply acyclic trees.
/// An empty root list, missing roots, unreadable directories/entries, and files that cannot be read
/// as UTF-8 contribute no results or diagnostics. Check coverage explicitly if an empty or partial
/// scan must fail; the returned vector alone does not distinguish these cases.
#[must_use]
pub fn collect_production_files(config: &ScanConfig) -> Vec<SourceFile> {
    let mut files = Vec::new();
    for root in &config.source_roots {
        collect_rs_files(root, config, &mut files);
    }
    files
}

/// Append readable snapshots from one directory tree, tolerating individual I/O failures.
///
/// Path-based filtering keeps companion fixtures out without needing Rust module resolution; it
/// deliberately leaves inline test code in production paths visible to the structural counters.
fn collect_rs_files(dir: &Path, config: &ScanConfig, out: &mut Vec<SourceFile>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|name| name == "tests") {
                continue;
            }
            collect_rs_files(&path, config, out);
            continue;
        }
        if path.extension().is_none_or(|ext| ext != "rs") {
            continue;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if name.ends_with("_test.rs") || name.ends_with(".test.rs") {
            continue;
        }
        if is_test_support_path(&path) {
            continue;
        }
        if config
            .exclude_path_suffixes
            .iter()
            .any(|suffix| path.ends_with(suffix))
        {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let scrubbed = scrub_rust_source(&content);
        out.push(SourceFile {
            path,
            content,
            scrubbed,
        });
    }
}

/// Aggregate hygiene observations over each file's scrubbed text without reading the filesystem.
///
/// The method/macro categories use exact, non-overlapping substring matches, not parsed Rust tokens;
/// whitespace variants can be missed and longer identifiers can contain a match. `let _ =` is counted
/// per line, `#[test]` per file, and inline test modules by [`count_inline_test_modules`]. Conditional
/// compilation does not remove code from these counts.
///
/// Set `subtract_self_expect` to discount exact `self.expect(` substrings within each file, with a
/// saturating subtraction. This supports parser methods with that spelling; it is not type-based
/// recognition of `Option` or `Result`. An empty slice returns all zeros; repeated snapshots count
/// repeatedly. See [`SourceFile`] for the scrubbed-text invariant.
#[must_use]
pub fn count_budgets(files: &[SourceFile], subtract_self_expect: bool) -> Counts {
    let mut counts = Counts::default();
    for file in files {
        counts.unwrap += count_substring(&file.scrubbed, ".unwrap()");
        counts.expect += count_expect(&file.scrubbed, subtract_self_expect);
        counts.panic += count_substring(&file.scrubbed, "panic!(");
        counts.unreachable += count_substring(&file.scrubbed, "unreachable!(");
        counts.todo += count_substring(&file.scrubbed, "todo!(");
        counts.unimplemented += count_substring(&file.scrubbed, "unimplemented!(");
        counts.let_underscore += count_let_underscore(&file.scrubbed);
        counts.inline_test_modules += count_inline_test_modules(&file.scrubbed);
        if file.scrubbed.contains("#[test]") {
            counts.test_attr_in_production += 1;
        }
    }
    counts
}

/// Assert that every observation is at or below its corresponding inclusive ceiling.
///
/// Checks categories in [`Budgets`] field order. Zero counts pass zero ceilings, including those
/// produced by an empty scan; coverage and historical ratcheting remain the caller's responsibility.
/// This function does not collect sources or emit compiler diagnostics.
///
/// # Panics
///
/// Panics on the first exceeded ceiling, naming the pattern, observed count, and permitted maximum.
pub fn assert_budgets(counts: Counts, budgets: Budgets) {
    let violations = budget_violations(counts, budgets);
    assert!(
        violations.is_empty(),
        "{}",
        violations.first().map_or("", String::as_str)
    );
}

/// Report every exceeded ceiling in [`Budgets`] field order, without panicking.
///
/// Messages match [`assert_budgets`]: `"{name} budget exceeded: found {observed}, max {budget}."`.
/// An empty vector means every observation is at or below its inclusive ceiling.
#[must_use]
pub fn budget_violations(counts: Counts, budgets: Budgets) -> Vec<String> {
    let mut violations = Vec::new();
    check_budget(&mut violations, ".unwrap()", counts.unwrap, budgets.unwrap);
    check_budget(&mut violations, ".expect(", counts.expect, budgets.expect);
    check_budget(&mut violations, "panic!(", counts.panic, budgets.panic);
    check_budget(
        &mut violations,
        "unreachable!(",
        counts.unreachable,
        budgets.unreachable,
    );
    check_budget(&mut violations, "todo!(", counts.todo, budgets.todo);
    check_budget(
        &mut violations,
        "unimplemented!(",
        counts.unimplemented,
        budgets.unimplemented,
    );
    check_budget(
        &mut violations,
        "let _ =",
        counts.let_underscore,
        budgets.let_underscore,
    );
    check_budget(
        &mut violations,
        "inline #[cfg(test)] mod NAME {",
        counts.inline_test_modules,
        budgets.inline_test_modules,
    );
    check_budget(
        &mut violations,
        "#[test] in production files",
        counts.test_attr_in_production,
        budgets.test_attr_in_production,
    );
    violations
}

fn check_budget(violations: &mut Vec<String>, name: &str, observed: usize, budget: usize) {
    if observed > budget {
        violations.push(format!(
            "{name} budget exceeded: found {observed}, max {budget}."
        ));
    }
}

/// One textual `Command::new` candidate, not proof that a process is spawned or is a toolchain.
///
/// [`scan_command_new`] does not resolve the receiver type or inspect later execution calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpawn {
    /// Source path copied from the scanned [`SourceFile`], without canonicalization.
    pub path: PathBuf,
    /// One-based line containing the candidate in the supplied snapshot, not a byte offset.
    pub line: usize,
}

/// Find exact `Command::new` substrings in scrubbed source, excluding ASCII identifier prefixes.
///
/// Recognized comments and literals do not contribute matches. `MyCommand::new` is excluded while
/// `std::process::Command::new` is included. Only the preceding character is checked: neither an
/// opening parenthesis nor an identifier boundary after `new` is required. Renamed imports and
/// whitespace-separated spellings are not recognized; receiver types and build configuration are
/// not resolved.
///
/// Returns one record per match in input-file and source order, retaining multiple matches on the
/// same line. Empty input or no matches returns an empty vector. Operates on the snapshots only;
/// see [`SourceFile`] for their alignment contract.
#[must_use]
pub fn scan_command_new(files: &[SourceFile]) -> Vec<CommandSpawn> {
    let mut spawns = Vec::new();
    for file in files {
        for (index, line) in file.scrubbed.lines().enumerate() {
            let mut offset = 0;
            while let Some(relative) = line[offset..].find("Command::new") {
                let absolute = offset + relative;
                let preceded_by_identifier = line[..absolute]
                    .chars()
                    .next_back()
                    .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_');
                if !preceded_by_identifier {
                    spawns.push(CommandSpawn {
                        path: file.path.clone(),
                        line: index + 1,
                    });
                }
                offset = absolute + "Command::new".len();
            }
        }
    }
    spawns
}

/// A candidate environment read whose argument resolves textually to a `FABER_` or `RADIX_` name.
///
/// These names are reserved for the test harness so compiler/product configuration remains explicit
/// in command-line flags or `faber.toml`. [`scan_tool_env_reads`] reports candidates, not resolved
/// Rust calls or actual environment accesses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvRead {
    /// Source path copied from the scanned [`SourceFile`], without canonicalization.
    pub path: PathBuf,
    /// One-based line where the `env::var(` or `env::var_os(` candidate begins.
    pub line: usize,
    /// Text inside the matched ordinary quoted literal, beginning with `FABER_` or `RADIX_`.
    /// Escape sequences remain spelled as in the source; this is not a decoded runtime value.
    pub name: String,
}

/// Classify paths exempt from the tool-specific environment-read scan by naming convention.
///
/// Returns true for a `tests` or `test_support` component, a final `*_test.rs`, `test_support.rs`, or
/// `golden.rs` component, or the dedicated corpus harness subtree. An empty path returns false.
/// These are lexical path checks using lossy component strings, without filesystem access,
/// canonicalization, or verification that a module is test-only. `*.test.rs` alone is not exempt here,
/// although [`collect_production_files`] excludes that filename form.
#[must_use]
pub fn is_env_harness_path(path: &Path) -> bool {
    let components: Vec<String> = path
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect();
    let Some(file_name) = components.last() else {
        return false;
    };
    if file_name.ends_with("_test.rs") || file_name == "test_support.rs" || file_name == "golden.rs"
    {
        return true;
    }
    if components
        .iter()
        .any(|component| component == "tests" || component == "test_support")
    {
        return true;
    }
    components
        .windows(2)
        .any(|pair| pair[0] == "crates" && pair[1] == "corpus-matrix")
}

// Keep call discovery on scrubbed text: literal arguments are recovered only after a code hit.
const ENV_READ_NEEDLES: [&str; 2] = ["env::var(", "env::var_os("];

/// Find tool-specific environment-read candidates outside [`is_env_harness_path`] exemptions.
///
/// Call discovery requires exact `env::var(` or `env::var_os(` text in scrubbed source with no ASCII
/// identifier character immediately before `env`. Thus qualified `std::env` is recognized but
/// `myenv` and `proto_env` are not. Aliases, whitespace variants, and actual Rust name resolution are
/// outside this scan; a matching local `env` module can also produce candidates.
///
/// Name recovery examines original text from the call through at most two following lines. A leading
/// ordinary quoted literal is reported only if its undecoded body starts with `FABER_` or `RADIX_`;
/// platform names such as `PATH` are ignored. Otherwise a leading bare ASCII identifier is searched
/// throughout the original file for the first matching `identifier = "FABER_…"` or `"RADIX_…"`
/// spelling. That search ignores scope, declaration order, comments, shadowing, and reassignment; it
/// is a heuristic, not binding resolution. Raw literals and computed arguments are not evaluated.
///
/// Returns records in input-file and source order without deduplication. Empty input, exempt paths,
/// and unresolved names produce no records, not errors; an empty result does not prove absence of
/// all environment reads. No environment or filesystem access occurs. Supply coherent [`SourceFile`]
/// snapshots so character positions in scrubbed calls address the corresponding original text.
#[must_use]
pub fn scan_tool_env_reads(files: &[SourceFile]) -> Vec<EnvRead> {
    let mut reads = Vec::new();
    for file in files {
        if is_env_harness_path(&file.path) {
            continue;
        }
        // Discover calls in scrubbed code, then recover literal payloads from the aligned original.
        // Searching only the original would count prose; searching only scrubbed text would lose names.
        let content_lines: Vec<&str> = file.content.lines().collect();
        for (index, line) in file.scrubbed.lines().enumerate() {
            for (char_offset, needle) in env_read_calls(line) {
                let Some(name) = resolve_env_name(file, &content_lines, index, char_offset, needle)
                else {
                    continue;
                };
                reads.push(EnvRead {
                    path: file.path.clone(),
                    line: index + 1,
                    name,
                });
            }
        }
    }
    reads
}

/// Return boundary-checked call needles in source order, using zero-based character offsets.
///
/// Scrubbing can replace a multibyte character with a single-byte space, so byte offsets into this
/// line cannot safely index the original source when recovering an argument.
fn env_read_calls(line: &str) -> Vec<(usize, &'static str)> {
    let mut calls = Vec::new();
    for needle in ENV_READ_NEEDLES {
        for (byte_offset, _matched) in line.match_indices(needle) {
            let preceded_by_identifier = line[..byte_offset]
                .chars()
                .next_back()
                .is_some_and(is_ident_continue);
            if !preceded_by_identifier {
                calls.push((line[..byte_offset].chars().count(), needle));
            }
        }
    }
    calls.sort_by_key(|(offset, _)| *offset);
    calls
}

/// Recover one name from an aligned original-text window, or return `None` if unrecognized.
///
/// A directly quoted non-tool name terminates the search; only a nonliteral leading argument tries
/// the whole-file identifier heuristic. `index` and `char_offset` are zero-based snapshot positions.
fn resolve_env_name(
    file: &SourceFile,
    content_lines: &[&str],
    index: usize,
    char_offset: usize,
    needle: &str,
) -> Option<String> {
    let window = content_window(content_lines, index, char_offset);
    let rest = window.strip_prefix(needle)?.trim_start();
    if let Some(literal) = quoted_literal(rest) {
        return is_tool_env_name(&literal).then_some(literal);
    }
    let identifier = leading_identifier(rest)?;
    chase_bound_literal(&file.content, identifier)
}

/// Build a bounded argument window from character positions, adding a newline after each line.
///
/// Three lines cover short multiline calls without copying the remainder of a file for every hit.
/// An out-of-range line index yields an empty window rather than a resolution error.
fn content_window(content_lines: &[&str], index: usize, char_offset: usize) -> String {
    let mut window = String::new();
    for (offset, line) in content_lines.iter().enumerate().skip(index).take(3) {
        if offset == index {
            window.extend(line.chars().skip(char_offset));
        } else {
            window.push_str(line);
        }
        window.push('\n');
    }
    window
}

/// Extract a leading ordinary quoted body without decoding escapes or checking trailing tokens.
///
/// Escaped characters are retained with their backslash so an escaped quote cannot close the body.
/// Returns `None` for other literal forms, a missing closing quote, or an unfinished escape.
fn quoted_literal(text: &str) -> Option<String> {
    let mut chars = text.strip_prefix('"')?.chars();
    let mut literal = String::new();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                literal.push('\\');
                literal.push(chars.next()?);
            }
            '"' => return Some(literal),
            other => literal.push(other),
        }
    }
    None
}

/// Borrow a leading ASCII identifier, without requiring the remainder to end the argument.
///
/// Returns `None` for an empty argument or a nonidentifier first character; this is not expression
/// parsing and can also return the prefix of a path or computed expression.
fn leading_identifier(rest: &str) -> Option<&str> {
    if !is_ident_start(rest.chars().next()?) {
        return None;
    }
    let mut end = 0;
    for ch in rest.chars() {
        if !is_ident_continue(ch) {
            break;
        }
        end += ch.len_utf8();
    }
    Some(&rest[..end])
}

/// Return the first tool-name literal following a bounded `identifier =` spelling on one line.
///
/// The identifier must be nonempty. Search uses original text so quoted bodies remain available,
/// but does not distinguish code from comments/literals or resolve scopes. Non-tool assignments are
/// skipped rather than proving that a later call cannot use a tool name. `None` means no recognized
/// spelling anywhere in the file, not a proven absence of a binding.
fn chase_bound_literal(content: &str, identifier: &str) -> Option<String> {
    for line in content.lines() {
        let mut offset = 0;
        while let Some(relative) = line[offset..].find(identifier) {
            let start = offset + relative;
            let end = start + identifier.len();
            offset = end;
            let bounded_before = line[..start]
                .chars()
                .next_back()
                .is_none_or(|ch| !is_ident_continue(ch));
            let bounded_after = line[end..]
                .chars()
                .next()
                .is_none_or(|ch| !is_ident_continue(ch));
            if !bounded_before || !bounded_after {
                continue;
            }
            let Some(rest) = line[end..].trim_start().strip_prefix('=') else {
                continue;
            };
            let Some(literal) = quoted_literal(rest.trim_start()) else {
                continue;
            };
            if is_tool_env_name(&literal) {
                return Some(literal);
            }
        }
    }
    None
}

/// Select the reserved tool-name prefixes, case-sensitively, without validating the remaining name.
fn is_tool_env_name(name: &str) -> bool {
    name.starts_with("FABER_") || name.starts_with("RADIX_")
}

/// Assert the repository's external companion-test wiring for each supplied source with a sibling.
///
/// For `foo.rs`, the sibling is `foo_test.rs` (also `mod_test.rs` for `mod.rs`). A path without a file
/// stem or a sibling for which `Path::exists` is false is skipped, including inaccessible siblings.
/// The check reads no sibling contents; source text comes from the supplied snapshots.
///
/// Wiring requires exact `#[path = "foo_test.rs"]` followed by `mod tests;` on the next line, with
/// adjacent preceding attribute lines whose topmost attribute is `#[cfg(test)]`. Other attributes in
/// that stack may only repeat `#[cfg(test)]` or start with `#[cfg(feature = `. This supports optional
/// feature gating while keeping the companion out of normal builds. Blank lines, alternate spacing,
/// and other equivalent Rust spellings are not accepted. Matching uses original text, not parsed
/// attributes, and inspects only the first matching path/module spelling.
///
/// Empty input is a no-op. [`ScanConfig::check_companion_convention`] does not enable or disable this
/// function: callers invoke it explicitly when they adopt the convention.
///
/// # Panics
///
/// Panics at the first existing sibling whose source does not match, reporting both paths and an
/// example of the required wiring. No compiler diagnostic or source rewrite is produced.
pub fn assert_companion_tests_use_cfg_path_module_convention(files: &[SourceFile]) {
    let violations = companion_violations(files);
    assert!(
        violations.is_empty(),
        "{}",
        violations.first().map_or("", String::as_str)
    );
}

/// Report every existing companion test whose source lacks the repository wiring.
///
/// Paths and messages match [`assert_companion_tests_use_cfg_path_module_convention`]. An empty
/// vector means every existing sibling already has the convention.
#[must_use]
pub fn companion_violations(files: &[SourceFile]) -> Vec<String> {
    let mut violations = Vec::new();
    for file in files {
        let Some(companion) = companion_test_path(&file.path) else {
            continue;
        };
        if !companion.exists() {
            continue;
        }

        let companion_name = companion.file_name().unwrap_or_default().to_string_lossy();
        let expected = format!("#[cfg(test)]\n#[path = \"{companion_name}\"]\nmod tests;");
        if !is_companion_wired(&file.content, &companion_name) {
            violations.push(format!(
                "{} has companion test {}, but is missing the repo convention:\n{}",
                file.path.display(),
                companion.display(),
                expected
            ));
        }
    }
    violations
}

/// Check the first exact companion path/module pair and its contiguous preceding attribute stack.
///
/// Requiring the outer test gate prevents a feature gate alone from admitting tests to production.
/// Attributes above the path are trimmed, but the path/module needle itself is whitespace-sensitive;
/// no Rust parsing verifies whether a raw-text match is actually a module declaration.
fn is_companion_wired(content: &str, companion_name: &str) -> bool {
    let needle = format!("#[path = \"{companion_name}\"]\nmod tests;");
    let Some(pos) = content.find(&needle) else {
        return false;
    };
    let above: Vec<&str> = content[..pos]
        .lines()
        .rev()
        .take_while(|line| line.trim_start().starts_with("#["))
        .map(str::trim)
        .collect();
    above.last().copied() == Some("#[cfg(test)]")
        && above
            .iter()
            .all(|attr| *attr == "#[cfg(test)]" || attr.starts_with("#[cfg(feature = "))
}

/// Exclude helper files and helper subtrees by exact names, not by Rust configuration attributes.
fn is_test_support_path(path: &Path) -> bool {
    if path
        .file_name()
        .is_some_and(|name| name == "test_support.rs")
    {
        return true;
    }
    path.components()
        .any(|component| component.as_os_str() == "test_support")
}

/// Derive a sibling name by appending `_test.rs` to the file stem, without checking existence.
/// A stemless path returns `None`; non-UTF-8 stems use the same lossy spelling as reports.
fn companion_test_path(path: &Path) -> Option<PathBuf> {
    let stem = path.file_stem()?.to_string_lossy();
    Some(path.with_file_name(format!("{stem}_test.rs")))
}

/// Count non-overlapping exact spellings; all scanner callers supply a nonempty needle.
fn count_substring(haystack: &str, needle: &str) -> usize {
    haystack.match_indices(needle).count()
}

/// Discount parser-style `self.expect` spellings without trying to identify their receiver type.
/// Saturation prevents a discount from producing an invalid negative observation.
fn count_expect(haystack: &str, subtract_self_expect: bool) -> usize {
    let mut count = count_substring(haystack, ".expect(");
    if subtract_self_expect {
        count = count.saturating_sub(count_substring(haystack, "self.expect("));
    }
    count
}

/// Preserve the budget's line-based unit: multiple discards on one line consume one allowance.
fn count_let_underscore(haystack: &str) -> usize {
    haystack
        .lines()
        .filter(|line| line.contains("let _ ="))
        .count()
}

/// Count inline module openings preceded by attributes containing a positive `test` cfg token.
///
/// Supply the output of [`scrub_rust_source`] so recognized comments and literals cannot impersonate
/// attributes or modules. Empty input and no recognized modules return zero. Counts are per module,
/// not per file; nested openings remain visible. Semicolon-form companion modules are not counted.
///
/// Recognition accepts ASCII module names, optional `pub`/`pub(…)` visibility, and stacked outer
/// attributes separated by whitespace. A `cfg` attribute is considered test-related if it contains
/// the token `test` after removing every `not(…)` group. This recognizes `cfg(test)` as well as
/// `cfg(all(test, …))` and `cfg(any(test, …))`, but does not evaluate predicates or features.
/// Unrecognized or unterminated forms are skipped without diagnostics rather than treated as
/// invalid Rust.
#[must_use]
pub fn count_inline_test_modules(scrubbed: &str) -> usize {
    let chars: Vec<char> = scrubbed.chars().collect();
    let mut count = 0;
    let mut i = 0;
    // Only an uninterrupted attribute stack belongs to the next module. A different code token
    // must clear it so an unrelated item's test gate cannot be inherited by a later module.
    let mut pending_attrs: Vec<String> = Vec::new();

    while i < chars.len() {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        if chars[i] == '#'
            && i + 1 < chars.len()
            && chars[i + 1] == '['
            && let Some((attr, end)) = parse_attribute(&chars, i)
        {
            pending_attrs.push(attr);
            i = end;
            continue;
        }
        if let Some((end, is_inline)) = parse_mod_item(&chars, i) {
            if is_inline && pending_attrs.iter().any(|attr| cfg_enables_test(attr)) {
                count += 1;
            }
            pending_attrs.clear();
            i = end;
            continue;
        }
        pending_attrs.clear();
        i += 1;
    }
    count
}

/// Capture one balanced outer attribute, returning its text and exclusive character end index.
/// Missing openers or unmatched brackets return `None`; input must already have literals scrubbed.
fn parse_attribute(chars: &[char], start: usize) -> Option<(String, usize)> {
    if start + 1 >= chars.len() || chars[start] != '#' || chars[start + 1] != '[' {
        return None;
    }
    let end = skip_balanced(chars, start + 1, '[', ']')?;
    Some((chars[start..end].iter().collect(), end))
}

/// Recognize `pub(…)? mod NAME {` or `;`, returning the exclusive character end and inline flag.
///
/// The end is just after the opening brace or semicolon, not after the body: the caller continues
/// through inline bodies to find nested modules. An unrecognized header returns `None`.
fn parse_mod_item(chars: &[char], start: usize) -> Option<(usize, bool)> {
    let mut i = start;
    if ident_at(chars, i, "pub") {
        i += 3;
        i = skip_ws(chars, i);
        if i < chars.len() && chars[i] == '(' {
            i = skip_balanced(chars, i, '(', ')')?;
            i = skip_ws(chars, i);
        }
    }
    if !ident_at(chars, i, "mod") {
        return None;
    }
    i += 3;
    i = skip_ws(chars, i);
    if i >= chars.len() || !is_ident_start(chars[i]) {
        return None;
    }
    i += 1;
    while i < chars.len() && is_ident_continue(chars[i]) {
        i += 1;
    }
    i = skip_ws(chars, i);
    match chars.get(i) {
        Some('{') => Some((i + 1, true)),
        Some(';') => Some((i + 1, false)),
        _ => None,
    }
}

/// Approximate positive test gating by token presence after removing whitespace and `not` groups.
/// This deliberately does not perform Boolean cfg evaluation or simplify nested negations.
fn cfg_enables_test(attr: &str) -> bool {
    let compact: String = attr.chars().filter(|ch| !ch.is_whitespace()).collect();
    let Some(inner) = compact
        .strip_prefix("#[cfg(")
        .and_then(|rest| rest.strip_suffix(")]"))
    else {
        return false;
    };
    ident_tokens(&strip_not_groups(inner)).any(|token| token == "test")
}

/// Remove each balanced `not(…)` group so its `test` token cannot alone mark a production module.
/// Unbalanced groups are retained as text; nested negations are removed with their entire group.
fn strip_not_groups(pred: &str) -> String {
    let chars: Vec<char> = pred.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        if ident_at(&chars, i, "not") {
            let j = skip_ws(&chars, i + 3);
            if j < chars.len()
                && chars[j] == '('
                && let Some(end) = skip_balanced(&chars, j, '(', ')')
            {
                i = end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Split into nonempty ASCII identifier-character runs for token-presence checks, not Rust lexing.
fn ident_tokens(src: &str) -> impl Iterator<Item = &str> {
    src.split(|ch: char| !is_ident_continue(ch))
        .filter(|token| !token.is_empty())
}

/// Match a spelling at a character index only if neither adjacent character continues an ASCII name.
fn ident_at(chars: &[char], i: usize, ident: &str) -> bool {
    let ident: Vec<char> = ident.chars().collect();
    if i + ident.len() > chars.len() || chars[i..i + ident.len()] != ident {
        return false;
    }
    let end = i + ident.len();
    (i == 0 || !is_ident_continue(chars[i - 1]))
        && (end == chars.len() || !is_ident_continue(chars[end]))
}

/// Advance a character index over whitespace, returning the next token position or the slice end.
fn skip_ws(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
    }
    i
}

/// Find the exclusive character end of a nested delimiter group in already-scrubbed text.
///
/// Returns `None` for a wrong opening position or an unmatched opener. Only the requested delimiter
/// pair affects depth; literals must be removed first so their delimiters cannot affect balancing.
fn skip_balanced(chars: &[char], open_at: usize, open: char, close: char) -> Option<usize> {
    if chars.get(open_at) != Some(&open) {
        return None;
    }
    let mut depth = 0;
    for (offset, ch) in chars[open_at..].iter().enumerate() {
        if *ch == open {
            depth += 1;
        } else if *ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(open_at + offset + 1);
            }
        }
    }
    None
}

/// ASCII-only approximation shared by module names and indirect environment-name arguments.
fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_'
}

/// ASCII-only continuation/boundary rule; not the full Unicode Rust identifier grammar.
fn is_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

/// Look past an already-consumed apostrophe for a one-character or one-escape quoted form.
///
/// This bounded lookahead protects alphabetic literals such as `'T'` from the lifetime heuristic.
/// Longer escape forms fall back to the main scanner; lookahead never consumes the real iterator.
fn looks_like_char_literal(chars: &std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    let mut lookahead = chars.clone();
    let Some(first) = lookahead.next() else {
        return false;
    };

    match first {
        '\\' => lookahead.next().is_some() && lookahead.next() == Some('\''),
        first if first != '\'' && first != '\n' => lookahead.next() == Some('\''),
        _ => false,
    }
}

/// Look ahead after a consumed `r` or `b` for a raw or byte-raw string opener.
///
/// Return `(remaining_opener_characters, hash_count)`, including the opening quote but excluding
/// `first`, without consuming the real iterator. `None` leaves the prefix to ordinary code handling.
/// The caller checks the preceding identifier boundary so a trailing `r` in a name is not an opener.
fn raw_string_open(
    first: char,
    chars: &std::iter::Peekable<std::str::Chars<'_>>,
) -> Option<(usize, usize)> {
    let mut lookahead = chars.clone();
    let mut consumed = 0;
    if first == 'b' {
        if lookahead.next() != Some('r') {
            return None;
        }
        consumed += 1;
    }
    let mut hashes = 0;
    loop {
        match lookahead.next()? {
            '#' => {
                hashes += 1;
                consumed += 1;
            }
            '"' => return Some((consumed + 1, hashes)),
            _ => return None,
        }
    }
}

/// After a consumed quote, require the opener's number of hashes without consuming them yet.
/// Zero hashes accepts the quote itself; surplus hashes remain for ordinary code handling.
fn closes_raw_string(chars: &std::iter::Peekable<std::str::Chars<'_>>, hashes: usize) -> bool {
    let mut lookahead = chars.clone();
    (0..hashes).all(|_| lookahead.next() == Some('#'))
}

/// Blank recognized Rust comments and quoted regions while preserving source character positions.
///
/// Returns one Unicode scalar value per input scalar value, replacing removed characters with ASCII
/// spaces and preserving every newline (`\n`). Byte length and byte offsets need not be preserved
/// when non-ASCII text is blanked. Empty source yields an empty string; source is not mutated.
///
/// Recognition covers line comments, nested block comments, ordinary strings with escapes, raw and
/// byte-raw strings with matching hash counts, character literals, and ASCII lifetime spellings.
/// Quoted delimiters are blanked as well as bodies; ordinary byte-literal prefixes can remain. Rust
/// syntax is not validated, and the scanner is not a full Rust lexer. Unterminated comments or quoted
/// regions stay blank through end of input without an error; unrecognized forms may remain visible.
/// Use the result for textual hygiene scans, not parsing or byte-span diagnostics.
#[must_use]
#[allow(clippy::too_many_lines)] // single six-state machine; arms keep their transitions local
pub fn scrub_rust_source(source: &str) -> String {
    // Keep delimiter handling local to its region: quotes inside comments and comment markers
    // inside strings must not change the interpretation of later production code.
    #[derive(Clone, Copy)]
    enum State {
        Code,
        LineComment,
        BlockComment,
        String,
        RawString(usize),
        Char,
    }

    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    let mut state = State::Code;
    let mut block_depth = 0usize;
    // Raw openers need a left boundary so ordinary names ending in `r` or `b` stay code.
    let mut prev_ident = false;

    while let Some(ch) = chars.next() {
        let was_ident = prev_ident;
        prev_ident = is_ident_continue(ch);
        match state {
            State::Code => match ch {
                'r' | 'b' if !was_ident => {
                    if let Some((consumed, hashes)) = raw_string_open(ch, &chars) {
                        for _ in 0..=consumed {
                            out.push(' ');
                        }
                        for _ in 0..consumed {
                            chars.next();
                        }
                        prev_ident = false;
                        state = State::RawString(hashes);
                    } else {
                        out.push(ch);
                    }
                }
                '/' if chars.peek() == Some(&'/') => {
                    out.push(' ');
                    out.push(' ');
                    chars.next();
                    state = State::LineComment;
                }
                '/' if chars.peek() == Some(&'*') => {
                    out.push(' ');
                    out.push(' ');
                    chars.next();
                    block_depth = 1;
                    state = State::BlockComment;
                }
                '"' => {
                    out.push(' ');
                    state = State::String;
                }
                '\'' => {
                    // Distinguish lifetimes ('ident) from char literals ('x' / '\x').
                    // A closing quote within the short literal forms takes precedence
                    // over the shared alphabetic prefix of a lifetime and char literal.
                    out.push(' ');
                    if looks_like_char_literal(&chars) {
                        state = State::Char;
                    } else if let Some(&next) = chars.peek() {
                        if next.is_ascii_alphabetic() || next == '_' {
                            // Blank lifetime names too, keeping alignment without mistaking their
                            // apostrophe for an unterminated character literal.
                            while let Some(&c) = chars.peek() {
                                if is_ident_continue(c) {
                                    chars.next();
                                    out.push(' ');
                                } else {
                                    break;
                                }
                            }
                        } else {
                            state = State::Char;
                        }
                    }
                }
                _ => out.push(ch),
            },
            State::LineComment => {
                if ch == '\n' {
                    out.push('\n');
                    state = State::Code;
                } else {
                    out.push(' ');
                }
            }
            State::BlockComment => {
                // Rust block comments nest; stopping at the first close would expose comment prose
                // as code and potentially hide the actual code that follows it.
                if ch == '/' && chars.peek() == Some(&'*') {
                    out.push(' ');
                    out.push(' ');
                    chars.next();
                    block_depth += 1;
                } else if ch == '*' && chars.peek() == Some(&'/') {
                    out.push(' ');
                    out.push(' ');
                    chars.next();
                    block_depth -= 1;
                    if block_depth == 0 {
                        state = State::Code;
                    }
                } else if ch == '\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            State::String => {
                if ch == '\\' {
                    out.push(' ');
                    if let Some(escaped) = chars.next() {
                        out.push(if escaped == '\n' { '\n' } else { ' ' });
                    }
                } else if ch == '"' {
                    out.push(' ');
                    state = State::Code;
                } else if ch == '\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            State::RawString(hashes) => {
                // Inner quotes and backslashes are payload until a quote has enough closing hashes.
                if ch == '"' && closes_raw_string(&chars, hashes) {
                    out.push(' ');
                    for _ in 0..hashes {
                        chars.next();
                        out.push(' ');
                    }
                    state = State::Code;
                } else if ch == '\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            State::Char => {
                if ch == '\\' {
                    out.push(' ');
                    if let Some(escaped) = chars.next() {
                        out.push(if escaped == '\n' { '\n' } else { ' ' });
                    }
                } else if ch == '\'' {
                    out.push(' ');
                    state = State::Code;
                } else if ch == '\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
        }
    }

    out
}

/// One workspace member: its package name and the directory holding its `Cargo.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceMember {
    /// The `[package] name` from the member's own manifest.
    pub name: String,
    /// The member's directory (the root manifest's `members` entry, joined to the workspace).
    pub dir: PathBuf,
}

/// One member's `[harness]` policy: a path component that selects test-harness files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessHygiene {
    /// Path component identifying harness files; matching files leave the production scope.
    pub component: String,
    /// File names the harness scope must include.
    pub must_cover: Vec<String>,
    /// Inclusive ceilings for the harness scope, in [`Budgets`] field order.
    pub budgets: Budgets,
}

/// One workspace member's `hygiene.toml` policy.
///
/// Numeric ceilings use the same units as [`Budgets`]. `harness` is `None` when the member has no
/// `[harness]` table. [`check_workspace_budgets`] applies this policy to the member's `src` tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberHygiene {
    /// Discount exact `self.expect(` spellings when counting `.expect(`.
    pub subtract_self_expect: bool,
    /// Run [`companion_violations`] over the collected source files.
    pub companion_convention: bool,
    /// File paths to omit by component-wise `Path::ends_with` matching.
    pub exclude_path_suffixes: Vec<String>,
    /// File names the production scope must include.
    pub must_cover: Vec<String>,
    /// Inclusive production ceilings.
    pub budgets: Budgets,
    /// Optional harness scope, split from production by [`HarnessHygiene::component`].
    pub harness: Option<HarnessHygiene>,
}

const MEMBER_HYGIENE_KEYS: [&str; 24] = [
    "subtract_self_expect",
    "companion_convention",
    "exclude_path_suffixes",
    "must_cover",
    "budgets.unwrap",
    "budgets.expect",
    "budgets.panic",
    "budgets.unreachable",
    "budgets.todo",
    "budgets.unimplemented",
    "budgets.let_underscore",
    "budgets.inline_test_modules",
    "budgets.test_attr_in_production",
    "harness.component",
    "harness.must_cover",
    "harness.budgets.unwrap",
    "harness.budgets.expect",
    "harness.budgets.panic",
    "harness.budgets.unreachable",
    "harness.budgets.todo",
    "harness.budgets.unimplemented",
    "harness.budgets.let_underscore",
    "harness.budgets.inline_test_modules",
    "harness.budgets.test_attr_in_production",
];

const BUDGET_KEYS: [&str; 9] = [
    "unwrap",
    "expect",
    "panic",
    "unreachable",
    "todo",
    "unimplemented",
    "let_underscore",
    "inline_test_modules",
    "test_attr_in_production",
];

/// Parse one member's `hygiene.toml` text.
///
/// The parser is deliberately strict and hand-written: unknown, duplicate, missing, or mistyped keys
/// are errors, as are unknown tables. Keys are the schema's dot-separated spellings (for example
/// `budgets.unwrap` and `harness.budgets.expect`). `#` comments and blank lines are ignored; arrays
/// may span lines. No TOML dependency is used.
///
/// # Errors
///
/// Returns a message naming the offending table or key when the text does not match the schema.
pub fn parse_member_hygiene(text: &str) -> Result<MemberHygiene, String> {
    let mut entries: Vec<(String, String)> = Vec::new();
    let mut section = "";
    let mut lines = text.lines();
    while let Some(raw) = lines.next() {
        let line = strip_toml_comment(raw).trim().to_owned();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            let header = line
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'))
                .map(str::trim)
                .ok_or_else(|| format!("malformed table header {line}"))?;
            match header {
                "budgets" => section = "budgets",
                "harness" => section = "harness",
                "harness.budgets" => section = "harness.budgets",
                _ => return Err(format!("unknown table [{header}]")),
            }
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("malformed line {line}"))?;
        let key = key.trim();
        let mut value = value.trim().to_owned();
        if value.starts_with('[') {
            while !value.contains(']') {
                let next = lines
                    .next()
                    .ok_or_else(|| format!("{key}: unterminated array"))?;
                value.push(' ');
                value.push_str(strip_toml_comment(next).trim());
            }
        }
        let full = if section.is_empty() {
            key.to_owned()
        } else {
            format!("{section}.{key}")
        };
        if entries.iter().any(|(name, _)| name == &full) {
            return Err(format!("duplicate key {full}"));
        }
        entries.push((full, value));
    }

    for (key, _) in &entries {
        if !MEMBER_HYGIENE_KEYS.contains(&key.as_str()) {
            return Err(format!("unknown key {key}"));
        }
    }

    let subtract_self_expect = parse_hygiene_bool(&entries, "subtract_self_expect")?;
    let companion_convention = parse_hygiene_bool(&entries, "companion_convention")?;
    let exclude_path_suffixes = parse_hygiene_string_array(&entries, "exclude_path_suffixes")?;
    let must_cover = optional_hygiene_string_array(&entries, "must_cover")?;
    let budgets = parse_hygiene_budgets(&entries, "budgets.")?;

    let has_harness = entries.iter().any(|(key, _)| key.starts_with("harness."));
    let harness = if has_harness {
        let component = parse_hygiene_string(&entries, "harness.component")?;
        let must_cover = optional_hygiene_string_array(&entries, "harness.must_cover")?;
        let budgets = parse_hygiene_budgets(&entries, "harness.budgets.")?;
        Some(HarnessHygiene {
            component,
            must_cover,
            budgets,
        })
    } else {
        None
    };

    Ok(MemberHygiene {
        subtract_self_expect,
        companion_convention,
        exclude_path_suffixes,
        must_cover,
        budgets,
        harness,
    })
}

/// Read and parse `<dir>/hygiene.toml`.
///
/// # Errors
///
/// Returns a message naming the file when it cannot be read, or the parser's key error.
pub fn read_member_hygiene(dir: &Path) -> Result<MemberHygiene, String> {
    let path = dir.join("hygiene.toml");
    let text =
        fs::read_to_string(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    parse_member_hygiene(&text).map_err(|err| format!("parse {}: {err}", path.display()))
}

/// Check every workspace member's `hygiene.toml` policy against its `src` tree.
///
/// Reports every violation rather than stopping at the first. A missing or unparsable policy, an
/// empty production scan, an empty harness scope, a missing `must_cover` file name, and every
/// exceeded budget are violations. Messages are prefixed with the member name, or
/// `"<member name> (harness): "` for the harness scope. When `companion_convention` is true, the
/// companion check runs over the files collected before the harness split.
///
/// The empty-production scan is a tightening: a member whose `src` tree yields no files fails
/// instead of passing vacuously. Exclusions and `subtract_self_expect` come from the policy file.
#[must_use]
pub fn check_workspace_budgets(workspace: &Path) -> Vec<String> {
    let members = match workspace_members(workspace) {
        Ok(members) => members,
        Err(err) => return vec![err],
    };
    let mut violations = Vec::new();
    for member in &members {
        let hygiene = match read_member_hygiene(&member.dir) {
            Ok(hygiene) => hygiene,
            Err(err) => {
                violations.push(format!("{}: {err}", member.name));
                continue;
            }
        };
        let config = ScanConfig {
            source_roots: vec![member.dir.join("src")],
            exclude_path_suffixes: hygiene.exclude_path_suffixes.clone(),
            subtract_self_expect: hygiene.subtract_self_expect,
            check_companion_convention: hygiene.companion_convention,
        };
        let files = collect_production_files(&config);
        if hygiene.companion_convention {
            for violation in companion_violations(&files) {
                violations.push(format!("{}: {violation}", member.name));
            }
        }

        let (harness_files, production) = match &hygiene.harness {
            Some(harness) => files.into_iter().partition(|file| {
                file.path
                    .components()
                    .any(|component| component.as_os_str() == harness.component.as_str())
            }),
            None => (Vec::new(), files),
        };
        check_member_scope(
            &mut violations,
            &member.name,
            None,
            &production,
            hygiene.budgets,
            &hygiene.must_cover,
            hygiene.subtract_self_expect,
        );
        if let Some(harness) = &hygiene.harness {
            check_member_scope(
                &mut violations,
                &member.name,
                Some("harness"),
                &harness_files,
                harness.budgets,
                &harness.must_cover,
                hygiene.subtract_self_expect,
            );
        }
    }
    violations
}

fn check_member_scope(
    violations: &mut Vec<String>,
    member: &str,
    scope: Option<&str>,
    files: &[SourceFile],
    budgets: Budgets,
    must_cover: &[String],
    subtract_self_expect: bool,
) {
    let prefix = match scope {
        Some(scope) => format!("{member} ({scope}): "),
        None => format!("{member}: "),
    };
    if files.is_empty() {
        let name = scope.unwrap_or("production");
        violations.push(format!("{prefix}{name} scan is empty"));
        return;
    }
    for name in must_cover {
        if !files.iter().any(|file| file.path.ends_with(name)) {
            violations.push(format!("{prefix}must_cover missing {name}"));
        }
    }
    let counts = count_budgets(files, subtract_self_expect);
    for violation in budget_violations(counts, budgets) {
        violations.push(format!("{prefix}{violation}"));
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    for (index, ch) in line.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        } else if ch == '#' {
            return &line[..index];
        }
    }
    line
}

fn parse_hygiene_entry<'a>(entries: &'a [(String, String)], key: &str) -> Result<&'a str, String> {
    entries
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
        .ok_or_else(|| format!("missing key {key}"))
}

fn parse_hygiene_bool(entries: &[(String, String)], key: &str) -> Result<bool, String> {
    match parse_hygiene_entry(entries, key)? {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!("{key}: expected boolean")),
    }
}

fn parse_hygiene_usize(entries: &[(String, String)], key: &str) -> Result<usize, String> {
    parse_hygiene_entry(entries, key)?
        .parse()
        .map_err(|_| format!("{key}: expected integer"))
}

fn parse_hygiene_string(entries: &[(String, String)], key: &str) -> Result<String, String> {
    let value = parse_hygiene_entry(entries, key)?;
    value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .map(str::to_owned)
        .ok_or_else(|| format!("{key}: expected string"))
}

fn parse_hygiene_string_array(
    entries: &[(String, String)],
    key: &str,
) -> Result<Vec<String>, String> {
    let value = parse_hygiene_entry(entries, key)?;
    let inner = value
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .ok_or_else(|| format!("{key}: expected string array"))?;
    let mut items = Vec::new();
    let mut parts = inner.split('"');
    while let Some(prefix) = parts.next() {
        if prefix.trim().trim_matches(',').is_empty() {
            if let Some(item) = parts.next() {
                items.push(item.to_owned());
            } else {
                break;
            }
        } else {
            return Err(format!("{key}: expected string array"));
        }
    }
    Ok(items)
}

fn optional_hygiene_string_array(
    entries: &[(String, String)],
    key: &str,
) -> Result<Vec<String>, String> {
    if entries.iter().any(|(name, _)| name == key) {
        parse_hygiene_string_array(entries, key)
    } else {
        Ok(Vec::new())
    }
}

fn parse_hygiene_budgets(entries: &[(String, String)], prefix: &str) -> Result<Budgets, String> {
    let mut values = [0usize; 9];
    for (value, key) in values.iter_mut().zip(BUDGET_KEYS) {
        *value = parse_hygiene_usize(entries, &format!("{prefix}{key}"))?;
    }
    Ok(Budgets {
        unwrap: values[0],
        expect: values[1],
        panic: values[2],
        unreachable: values[3],
        todo: values[4],
        unimplemented: values[5],
        let_underscore: values[6],
        inline_test_modules: values[7],
        test_attr_in_production: values[8],
    })
}

/// The members of the Cargo workspace rooted at `workspace`, read from the manifests themselves.
///
/// Reads the root `Cargo.toml`'s `[workspace] members = [...]` list of literal paths, then each
/// member's `[package] name`. It runs no process (no `cargo metadata`), so the ratchets that use it
/// stay pure source checks. Glob patterns in `members` are not expanded: this workspace lists every
/// member by path.
///
/// # Errors
///
/// Returns a message when the root manifest cannot be read or has no members list, or a member
/// manifest is missing or has no package name, so a scan cannot pass vacuously.
pub fn workspace_members(workspace: &Path) -> Result<Vec<WorkspaceMember>, String> {
    let root = fs::read_to_string(workspace.join("Cargo.toml"))
        .map_err(|err| format!("read {}/Cargo.toml: {err}", workspace.display()))?;
    let paths = toml_string_array(&root, "[workspace]", "members").ok_or_else(|| {
        format!(
            "{}/Cargo.toml has no [workspace] members list",
            workspace.display()
        )
    })?;
    paths
        .into_iter()
        .map(|path| {
            let dir = workspace.join(&path);
            let manifest = fs::read_to_string(dir.join("Cargo.toml"))
                .map_err(|err| format!("read member manifest {path}/Cargo.toml: {err}"))?;
            let name = toml_string_value(&manifest, "[package]", "name").ok_or_else(|| {
                format!("member manifest {path}/Cargo.toml has no [package] name")
            })?;
            Ok(WorkspaceMember { name, dir })
        })
        .collect()
}

/// The lines of one top-level TOML table, from its header to the next table header.
fn toml_table<'a>(text: &'a str, header: &str) -> Option<Vec<&'a str>> {
    let mut lines = text.lines().skip_while(|line| line.trim() != header);
    lines.next()?;
    Some(
        lines
            .take_while(|line| !line.trim_start().starts_with('['))
            .collect(),
    )
}

/// A `key = "value"` string inside `header`'s table.
fn toml_string_value(text: &str, header: &str, key: &str) -> Option<String> {
    toml_table(text, header)?.into_iter().find_map(|line| {
        let (name, value) = line.split_once('=')?;
        (name.trim() == key).then(|| value.trim().trim_matches('"').to_owned())
    })
}

/// A `key = [ "a", "b", ... ]` string array inside `header`'s table, possibly over several lines.
/// `#` comments are dropped; every quoted string between the brackets is an item.
fn toml_string_array(text: &str, header: &str, key: &str) -> Option<Vec<String>> {
    let table = toml_table(text, header)?;
    let mut lines = table
        .into_iter()
        .map(|line| line.split('#').next().unwrap_or(""));
    let first = lines.find(|line| {
        line.split_once('=')
            .is_some_and(|(name, value)| name.trim() == key && value.trim_start().starts_with('['))
    })?;
    let mut items = Vec::new();
    let mut rest = first.split_once('[')?.1;
    loop {
        let closed = rest.contains(']');
        let body = rest.split(']').next().unwrap_or("");
        items.extend(body.split('"').skip(1).step_by(2).map(str::to_owned));
        if closed {
            return Some(items);
        }
        rest = lines.next()?;
    }
}
