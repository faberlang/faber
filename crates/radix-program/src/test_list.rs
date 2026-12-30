//! Parse-only test inventory discovery for `faber test --list`.
//!
//! Discovers test-bearing `.proba` files, `+++ faber test` sections, and inline `test`/`describe`
//! declarations directly from parsed syntax without running HIR lowering, semantic analysis,
//! library resolution, or MIR lowering. Preserves [`crate::analyze::AnalyzedProgram`] unit
//! ordering (`module_segments` / `ModuleId` order), reader-locale selection, edition checks,
//! frontmatter validation, and fail-closed syntax/parse diagnostics.
//!
//! Minimum reads for a focused run: enumeration reads directory entries and file
//! metadata only, never source contents. Selection is applied to those paths
//! before any candidate content is read, so an excluded candidate gets zero
//! content reads, peels, or parses. In the directory-entry path a selected
//! candidate gets one content read, peeled to find its test section or inline
//! tests and parsed only if test-bearing. In the non-directory path the entry
//! file is seeded as the root (mirroring analyze); a non-entry `.fab` file is
//! probed for a test section only when its path is selected, and that
//! selection-gated seeding probe is a Discovery read before the candidate's
//! selection-dependent content read and parse in the loop below. This
//! parse-only inventory does not resolve imports; import following belongs to
//! the analyze root closure. Cache fingerprinting is a separate bound: when a
//! caller hashes package inputs for the cache in test mode, every package
//! source is hashed, excluded files included, but hashed files are never
//! parsed, so a malformed excluded file fails neither a cache-on nor a
//! cache-off focused run. Selected-file errors still fail closed.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    Config, FileFrontmatter, peel_raw_source, section_warning_diagnostics, source_load_diagnostic,
};
use radix_module::lexer::{Interner, KeywordId};
use radix_module::locale::LocalePack;
use radix_module::syntax::Program;

use crate::analyze::{
    AnalysisSeams, TestDiscoveryScope, apply_import_base_override,
    apply_remaining_diagnostic_policy, effective_package_config, explicit_proba_path_filter,
    path_has_test_section, test_section_module_segments,
};
use crate::discovery::{PackageSpec, discover_package};
use crate::frontmatter::{manifest_path_for_spec, validate_frontmatter_against_manifest};
use crate::library::LocaleLoader;
use crate::manifest::{FaberManifest, read_manifest};
use crate::modules::module_segments_for_file;
use crate::paths::normalize_path;
use crate::source_files::{
    LoadedPackageSource, is_proba_source_path, load_package_source_text, load_package_test_section,
    package_source_files, resolve_locale_pack, resolve_source_edition,
};
use crate::test_sections::test_section_unit_path;
use crate::test_source_filter::TestSourceFilter;

/// One parsed test-bearing unit ready for `--list` inventory, ordered identically to
/// [`crate::analyze::AnalyzedProgram::nodes`].
pub struct ParsedTestUnit {
    /// Derived logical module segments matching `ModuleId::segments`.
    pub module_segments: Vec<String>,
    /// Real file path (`.fab` / `.proba`) or synthesized `::test` unit path.
    pub path: PathBuf,
    /// Parsed syntax program for this unit.
    pub program: Program,
    /// Symbol arena owning strings in `program`.
    pub interner: Interner,
}

/// Summary of parse-only package test discovery for `faber test --list`.
pub struct ParsedTestInventory {
    /// Discovered units in deterministic [`crate::analyze::ModuleId`] (`module_segments`) order.
    pub units: Vec<ParsedTestUnit>,
    /// Loaded real-file and synthesized-unit paths (used for `--include` unmatched checks).
    pub loaded_unit_paths: Vec<PathBuf>,
}

/// Discover and parse test-bearing units for `faber test --list` without semantic or MIR passes.
///
/// Respects [`TestDiscoveryScope::SingleFile`] (inspecting only `input`, never walking or parsing
/// unrelated siblings) and [`TestDiscoveryScope::PackageWide`] (mirroring
/// [`crate::analyze::analyze_package_for_tests`] unit selection and ordering). Syntax, parse,
/// frontmatter, edition, and locale errors fail closed with diagnostics.
///
/// # Errors
/// Returns discovery, manifest, I/O, frontmatter, locale, or lex/parse diagnostics.
pub fn discover_package_tests_parse_only(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    seams: &AnalysisSeams,
) -> Result<ParsedTestInventory, Vec<Diagnostic>> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let spec = discover_package(input).map_err(|diag| vec![*diag])?;
    let owned_filter = if test_scope == TestDiscoveryScope::PackageWide {
        explicit_proba_path_filter(&spec, input, proba_filter)
    } else {
        None
    };
    let proba_filter = owned_filter.as_ref().or(proba_filter);
    discover_package_tests_parse_only_for_spec(&config, spec, proba_filter, test_scope, seams)
}

/// Discover and parse test-bearing units for an already-constructed [`PackageSpec`] without
/// calling `discover_package`, `effective_package_config`, semantic analysis, or MIR lowering.
///
/// Respects `spec.manifest_backed`: when `false`, no `faber.toml` is probed or read.
///
/// # Errors
/// Returns manifest, I/O, frontmatter, locale, or lex/parse diagnostics.
pub fn discover_package_tests_parse_only_for_spec(
    config: &Config,
    mut spec: PackageSpec,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    seams: &AnalysisSeams,
) -> Result<ParsedTestInventory, Vec<Diagnostic>> {
    apply_import_base_override(config, &mut spec);
    if let Err(diag) = (seams.manifest_validator)(&spec) {
        return Err(vec![*diag]);
    }
    let compiler_manifest = if spec.manifest_backed {
        match manifest_path_for_spec(&spec) {
            Some(manifest_path) => Some(read_manifest(&manifest_path).map_err(|diag| vec![*diag])?),
            None => None,
        }
    } else {
        None
    };
    let source_root_for_filter = if spec.source_root.is_dir() {
        spec.source_root.clone()
    } else {
        spec.entry
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };
    let normalized_entry = normalize_path(&spec.entry);
    let proba_allowed = |path: &Path| -> bool {
        if !is_proba_source_path(path) {
            return true;
        }
        match proba_filter {
            Some(filter) if !filter.is_empty() => filter.allows_path(&source_root_for_filter, path),
            _ => true,
        }
    };
    let fab_test_section_allowed = |path: &Path| -> bool {
        if test_scope == TestDiscoveryScope::SingleFile && !spec.entry.is_dir() {
            return normalize_path(path) == normalized_entry;
        }
        match proba_filter {
            Some(filter) if !filter.is_empty() => filter.allows_path(&source_root_for_filter, path),
            _ => true,
        }
    };

    let candidate_files = if spec.entry.is_dir() {
        let all = package_source_files(&spec.entry, true)?;
        let proba_only_seed = proba_filter.is_some_and(|filter| !filter.is_empty());
        if proba_only_seed {
            let fab_test_allowed = |path: &Path| -> bool {
                path.extension().and_then(|extension| extension.to_str()) == Some("fab")
                    && proba_filter
                        .is_some_and(|filter| filter.allows_path(&source_root_for_filter, path))
            };
            all.into_iter()
                .filter(|path| {
                    (is_proba_source_path(path) && proba_allowed(path)) || fab_test_allowed(path)
                })
                .collect::<Vec<_>>()
        } else {
            all.into_iter()
                .filter(|path| proba_allowed(path))
                .collect::<Vec<_>>()
        }
    } else {
        let mut files = vec![spec.entry.clone()];
        if !spec.explicit_file_input && test_scope == TestDiscoveryScope::PackageWide {
            for path in package_source_files(&source_root_for_filter, true)? {
                if is_proba_source_path(&path) && proba_allowed(&path) {
                    files.push(path);
                } else if path != spec.entry
                    && path.extension().and_then(|extension| extension.to_str()) == Some("fab")
                    && fab_test_section_allowed(&path)
                    && path_has_test_section(&path)
                {
                    files.push(path);
                }
            }
        }
        files
    };

    let mut seen = BTreeSet::new();
    let mut diagnostics = Vec::new();
    let mut units = Vec::new();
    let mut loaded_unit_paths = Vec::new();
    let single_file_scope = test_scope == TestDiscoveryScope::SingleFile && !spec.entry.is_dir();

    for path in candidate_files {
        let canonical = normalize_path(&path);
        if !seen.insert(canonical.clone()) {
            continue;
        }
        #[cfg(test)]
        crate::read_observer::record(crate::read_observer::Kind::Body, &canonical);
        let raw_source = match fs::read_to_string(&canonical) {
            Ok(source) => source,
            Err(error) => {
                diagnostics.push(Diagnostic::io_error(&canonical, &error));
                continue;
            }
        };
        let display_name = canonical.display().to_string();
        let peeled = match peel_raw_source(&display_name, &raw_source) {
            Ok(peeled) => peeled,
            Err(error) => {
                diagnostics.push(source_load_diagnostic(&display_name, &error));
                continue;
            }
        };
        let has_program = peeled.has_program;
        let has_test_section = peeled.test.is_some();
        let has_ir_sections = !peeled.ir_sections().is_empty();
        let is_test_only = !has_program && has_test_section;
        let body_is_proba = is_proba_source_path(&canonical);

        if has_test_section && fab_test_section_allowed(&canonical) {
            let unit_path = test_section_unit_path(&canonical);
            loaded_unit_paths.push(unit_path.clone());
            if let Some(unit) = load_package_test_section(
                &unit_path,
                &canonical,
                &raw_source,
                compiler_manifest.as_ref(),
                config,
                seams.locale_loader,
                &mut diagnostics,
            ) {
                let segments = test_section_module_segments(
                    &spec.source_root,
                    &canonical,
                    unit.frontmatter.as_ref(),
                    &spec.templates,
                );
                units.push(ParsedTestUnit {
                    module_segments: segments,
                    path: unit_path,
                    program: unit.program,
                    interner: unit.interner,
                });
            }
        }

        if is_test_only {
            continue;
        }
        loaded_unit_paths.push(canonical.clone());

        let should_parse_program = body_is_proba
            || single_file_scope
            || (has_program
                && body_may_contain_inline_tests(
                    &canonical,
                    peeled.body,
                    peeled.frontmatter.as_ref(),
                    &peeled.warnings,
                    compiler_manifest.as_ref(),
                    config,
                    seams.locale_loader,
                    &mut diagnostics,
                ));
        if !should_parse_program && !(!has_program && has_ir_sections && single_file_scope) {
            continue;
        }
        if let Some(loaded) = load_package_source_text(
            &canonical,
            raw_source,
            compiler_manifest.as_ref(),
            config,
            seams.locale_loader,
            &mut diagnostics,
        ) {
            let segments = module_segments_for_file(
                &spec.source_root,
                &canonical,
                loaded.frontmatter.as_ref(),
                &spec.templates,
            );
            units.push(ParsedTestUnit {
                module_segments: segments,
                path: canonical,
                program: loaded.program,
                interner: loaded.interner,
            });
        }
    }

    apply_remaining_diagnostic_policy(&mut diagnostics, &config.diagnostic_policy);
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    units.sort_by(|a, b| {
        a.module_segments
            .cmp(&b.module_segments)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(ParsedTestInventory {
        units,
        loaded_unit_paths,
    })
}

/// Parse one standalone source text for `--no-package --list` without running semantic analysis.
///
/// Mirrors the frontmatter, edition, reader-locale, and lex/parse rules of package source loading
/// and fails closed on any syntax, parse, or promoted diagnostic.
///
/// # Errors
/// Returns frontend diagnostics when peeling, locale/edition resolution, or parsing fails.
pub fn parse_single_source_for_test_list(
    config: &Config,
    name: &str,
    source: &str,
    locale_loader: LocaleLoader,
) -> Result<LoadedPackageSource, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let path = Path::new(name);
    let loaded = match peel_raw_source(name, source) {
        Ok(peeled) if !peeled.has_program && peeled.test.is_some() => load_package_test_section(
            &test_section_unit_path(path),
            path,
            source,
            None,
            config,
            locale_loader,
            &mut diagnostics,
        ),
        _ => load_package_source_text(
            path,
            source.to_owned(),
            None,
            config,
            locale_loader,
            &mut diagnostics,
        ),
    };
    apply_remaining_diagnostic_policy(&mut diagnostics, &config.diagnostic_policy);
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    loaded.ok_or(diagnostics)
}

/// Validate frontmatter/locale/edition and check whether a `.fab` program body could contain
/// inline `test` / `describe` declarations.
#[allow(clippy::too_many_arguments)]
fn body_may_contain_inline_tests(
    path: &Path,
    body: &str,
    frontmatter: Option<&FileFrontmatter>,
    warnings: &[radix_module::driver::SectionWarning],
    manifest: Option<&FaberManifest>,
    config: &Config,
    locale_loader: LocaleLoader,
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    let display_name = path.display().to_string();
    diagnostics.extend(section_warning_diagnostics(&display_name, warnings));
    if let Some(manifest) = manifest
        && let Some(diagnostic) = validate_frontmatter_against_manifest(path, frontmatter, manifest)
    {
        diagnostics.push(diagnostic);
        return false;
    }
    if resolve_source_edition(path, config, manifest, frontmatter, diagnostics).is_err() {
        return false;
    }
    let Ok(resolved_pack) =
        resolve_locale_pack(path, config, locale_loader, frontmatter, diagnostics)
    else {
        return false;
    };
    let pack = match resolved_pack {
        Some(pack) => Some(pack),
        None => match radix_module::driver::default_code_pack(config) {
            Ok(pack) => Some(pack),
            Err(diagnostic) => {
                diagnostics.push((*diagnostic).with_file(display_name));
                return false;
            }
        },
    };
    contains_test_keyword(body, pack.as_ref())
}

/// Fast word-boundary scan for `proba` or `probandum` spellings in the active reader pack.
fn contains_test_keyword(body: &str, pack: Option<&LocalePack>) -> bool {
    for canonical_key in [
        KeywordId::Proba.canonical_key(),
        KeywordId::Probandum.canonical_key(),
    ] {
        if contains_word(body, canonical_key) {
            return true;
        }
        if let Some(binding) = pack.and_then(|pack| pack.keywords.get(canonical_key)) {
            if contains_word(body, &binding.canonical) {
                return true;
            }
            if binding
                .aliases
                .iter()
                .any(|alias| contains_word(body, alias))
            {
                return true;
            }
        }
    }
    false
}

/// True when `needle` appears in `haystack` without adjacent identifier-like characters.
fn contains_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    for (start, _) in haystack.match_indices(needle) {
        let before_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|ch| !ch.is_alphanumeric() && ch != '_');
        let after_ok = haystack[start + needle.len()..]
            .chars()
            .next()
            .is_none_or(|ch| !ch.is_alphanumeric() && ch != '_');
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

#[cfg(test)]
#[path = "test_list_test.rs"]
mod test_list_test;
