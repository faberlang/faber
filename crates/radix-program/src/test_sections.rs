//! Test-section units: the `+++ faber test` half of a `.fab` file, as a package test unit.
//!
//! A file with a test section carries two compilable texts: its program (what
//! `faber build`, `faber run`, and importers see) and its tests. In test mode the
//! package loader exposes the tests as a synthesized unit whose path is the real
//! file path plus [`TEST_SECTION_UNIT_SUFFIX`]; the suffix keeps the path's
//! directory, so the unit's relative imports resolve beside the real file.
//!
//! The one convenience the format grants a test section is the implicit
//! self-import: the tests see the program section's `@ public` items in scope by
//! name, exactly as a sibling test file that wrote the selective import itself.
//! [`self_import_source_line`] renders that import as real source text —
//! `<import> <from> "./<stem>" <let> { <every public top-level name> }` in the
//! file's own reader spellings — appended to the test section before parsing, so
//! interface installation, private-access checking, and MIR linking run through
//! the same machinery an authored import uses. It is not extra access: names that
//! are not `@ public` are not in the list, and a test that reaches for one gets a
//! named diagnostic rather than silence.
//!
//! This module performs no I/O and emits no diagnostics: path text and import
//! rendering only. Loading lives in `source_files`; policy lives in `analyze`.

use std::path::{Path, PathBuf};

/// Path suffix naming a file's synthesized test-section unit.
///
/// Appended to the whole file path (`metrics.fab` → `metrics.fab::test`), it
/// keeps the parent directory intact for relative-import resolution and reads
/// as a section name in reports and diagnostics.
pub const TEST_SECTION_UNIT_SUFFIX: &str = "::test";

/// The synthesized unit path for a file's `+++ faber test` section.
#[must_use]
pub fn test_section_unit_path(file: &Path) -> PathBuf {
    let mut text = file.as_os_str().to_os_string();
    text.push(TEST_SECTION_UNIT_SUFFIX);
    PathBuf::from(text)
}

/// Whether a path names a synthesized test-section unit rather than a real file.
#[must_use]
pub fn is_test_section_unit_path(path: &Path) -> bool {
    path.as_os_str()
        .to_str()
        .is_some_and(|text| text.ends_with(TEST_SECTION_UNIT_SUFFIX))
}

/// The real file path behind a synthesized test-section unit path.
///
/// Returns `None` for any other path. The result retains the unit path's
/// spelling; no filesystem access occurs.
#[must_use]
pub fn program_path_of_test_unit(path: &Path) -> Option<PathBuf> {
    let text = path.as_os_str().to_str()?;
    let stem = text.strip_suffix(TEST_SECTION_UNIT_SUFFIX)?;
    Some(PathBuf::from(stem))
}

/// Derive a deterministic, `safe_path`-compliant transport path for a paired test section.
///
/// Converts `dir/metrics.fab` to `dir/metrics.__test__.fab` (avoiding the `::test` colon
/// banned by emitter transport validation) and appends `-2`, `-3`, ... if that candidate
/// already collides with a source in `used_sources`.
#[must_use]
pub fn safe_test_section_source(
    owner_source: &str,
    used_sources: &std::collections::BTreeSet<String>,
) -> String {
    let make_candidate = |suffix: &str| -> String {
        if let Some(stem) = owner_source.strip_suffix(".fab") {
            format!("{stem}.{suffix}.fab")
        } else {
            format!("{owner_source}.{suffix}")
        }
    };
    let primary = make_candidate("__test__");
    if !used_sources.contains(&primary) {
        return primary;
    }
    let mut index = 2_u32;
    loop {
        let candidate = make_candidate(&format!("__test__-{index}"));
        if !used_sources.contains(&candidate) {
            return candidate;
        }
        index = index.saturating_add(1);
    }
}

/// Return `preferred` if unused in `used_sources`, otherwise derive a safe non-colliding
/// test-unit path using [`safe_test_section_source`].
#[must_use]
pub fn safe_unique_test_source(
    preferred: &str,
    used_sources: &std::collections::BTreeSet<String>,
) -> String {
    if !used_sources.contains(preferred) {
        return preferred.to_owned();
    }
    safe_test_section_source(preferred, used_sources)
}

/// The import-path spelling of a file's implicit self-import: `./<stem>`.
///
/// This is exactly the specifier a sibling test file would write for the same
/// module. A file stem containing `.` or other characters is taken verbatim, as
/// an authored import would spell it.
#[must_use]
pub fn self_import_path(file: &Path) -> Option<String> {
    let stem = file.file_stem()?.to_str()?;
    Some(format!("./{stem}"))
}

/// Render the implicit self-import as source text for a test-section unit.
///
/// `exported` lists the program section's public top-level names (already
/// spelling-normalized); the line binds each one under its own name, mirroring
/// `<import> <from> "./<stem>" <let> { a, b, … }`. Keyword spellings come from the
/// file's reader `pack` so an English file gets `import from … let { … }` and a
/// Latin one `importa ex … sit { … }`; a missing pack or row falls back to the
/// canonical Latin spelling, which every reader accepts. Returns `None` when
/// there is nothing to import (no public names, or no program section beside
/// the tests). The caller decides where the line goes; the loader appends it
/// after the test source so diagnostic lines of authored test code keep
/// pointing at their physical lines.
#[must_use]
pub fn self_import_source_line(
    path_specifier: &str,
    exported: &[String],
    pack: Option<&radix_module::locale::LocalePack>,
) -> Option<String> {
    if exported.is_empty() {
        return None;
    }
    let spelling = |latin: &str| -> String {
        pack.and_then(|pack| radix_module::lexer::KeywordPack::keyword_spelling(pack, latin))
            .unwrap_or(latin)
            .to_owned()
    };
    // A member whose spelling this file's reader claims as a keyword (the en
    // surface `empty` for `vacua`, `get` for `accipe`, ...) cannot appear in an
    // identifier slot, so the synthesized line leaves it out; a test that needs
    // such a name writes its own qualified import instead.
    let nameable = |name: &str| -> bool {
        match pack {
            Some(pack) => radix_module::lexer::KeywordPack::keyword_latin_key(pack, name).is_none(),
            // Without a pack the parse falls back to the canonical registry spellings.
            None => radix_module::lexer::keyword_token_kind(name).is_none(),
        }
    };
    let names = exported
        .iter()
        .filter(|name| nameable(name))
        .cloned()
        .collect::<Vec<_>>();
    if names.is_empty() {
        return None;
    }
    Some(format!(
        "{} {} \"{}\" {} {{ {} }}",
        spelling("importa"),
        spelling("ex"),
        path_specifier,
        spelling("sit"),
        names.join(", "),
    ))
}

#[cfg(test)]
#[path = "test_sections_test.rs"]
mod test_sections_test;
