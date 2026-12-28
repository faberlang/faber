//! Filesystem discovery and parsing of individual package sources.
//!
//! Discovery returns sorted `.fab` paths, plus `.proba` paths when requested,
//! after checking canonical containment and source-count/metadata-byte limits.
//! Limits bound selected sources, not directory count or total traversal work.
//! Returned paths retain the spelling rooted at the caller's `source_root`;
//! canonical paths are used for containment checks, not for deduplication.
//! Directory aliases are followed without a visited-directory set, so callers
//! must supply an acyclic directory tree. These checks are not a filesystem
//! snapshot or a sandbox against concurrent path changes.
//!
//! Explicit-file loading seeds only the entry and follows imports; directory
//! loading can seed every discovered source. Test-section probes can read text
//! without parsing a body.
//!
//! Loading reads one UTF-8 file, peels frontmatter, selects its reader pack,
//! and returns parsed syntax with its own interner and body-relative byte spans.
//! Only diagnostic line fields are shifted to the raw file: spans, columns,
//! and excerpts still describe the body. The lexer requires a body no larger
//! than `u32::MAX` bytes; this loader does not enforce that bound on direct loads.
//! It does not resolve imports or establish analyzed HIR. The `analyze` module
//! consumes these results to build `PackageFile` values and the package graph;
//! manifest/frontmatter compatibility rules live in `frontmatter`.
//!
//! Discovery fails closed with diagnostics rather than returning partial paths.
//! Loading appends diagnostics to the caller's collection and returns `None`
//! on failure; advisory diagnostics may accompany success. Files and locale
//! packs are read, but this module writes no files and launches no processes.

use std::fs;
use std::path::{Path, PathBuf};

/// Generated portable package tree, excluded from source discovery.
pub(crate) const FHIR_BUNDLE_DIR: &str = "target/faber-hir";

/// Maximum selected source-path count accepted by one directory discovery.
///
/// Both `.fab` and included `.proba` paths count, including aliases of the same
/// file. Exactly this many paths is allowed; the next one fails discovery.
/// Direct single-file loads do not enforce this limit.
pub const MAX_PACKAGE_SOURCE_FILES: usize = 4096;
/// Maximum sum of selected files' metadata lengths, in bytes, per discovery.
///
/// The limit includes frontmatter and counts aliases separately. It does not
/// measure directory entries or verify that files keep the same size when
/// later read. A sum equal to the limit is accepted; overflow is rejected.
pub const MAX_PACKAGE_SOURCE_BYTES: u64 = 64 * 1024 * 1024;

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    Config, FileFrontmatter, SectionWarning, SourceIrSectionRange, peel_raw_source,
    section_warning_diagnostics, source_load_diagnostic, source_reads_as_other_locale,
    split_frontmatter,
};
use radix_module::lexer::Interner;
use radix_module::syntax::Program;

use crate::frontmatter::validate_frontmatter_against_manifest;
use crate::library::LocaleLoader;
use crate::manifest::FaberManifest;
use radix_module::diagnostics::DiagnosticConvert;

/// Parsed source and the reader context required for package graph loading.
///
/// `load_package_source` constructs this only after successful lexing and
/// parsing. Keep `program` with `interner`: its symbols belong to that interner,
/// and its spans index `body`, not `raw_source`. This is untyped syntax, not a
/// certificate of successful semantic analysis.
///
/// `body` must fit the lexer's `u32` span coordinates. Directory discovery's
/// metadata-byte limit normally bounds its inputs, but a standalone call to
/// [`load_package_source`] does not check the body length before lexing.
///
/// Fields are public for transfer into the package carrier; manual construction
/// must preserve the same text, offset, and interner relationships.
pub struct LoadedPackageSource {
    /// Complete UTF-8 file contents, including any frontmatter delimiters.
    pub raw_source: String,
    /// Peeled source text supplied to the lexer and parser, with bytes unchanged.
    /// May be empty; equals `raw_source` when there is no frontmatter.
    pub body: String,
    /// Byte offset where `body` begins in `raw_source`; zero without frontmatter.
    /// `body` is the program slice beginning at this UTF-8 boundary; later labelled sections
    /// may follow it, so it is not necessarily the source suffix.
    /// Add this offset to a body-relative span to locate the same bytes in the raw file.
    pub body_byte_offset: u32,
    /// Whether this unit is an authored program body, not a synthesized test section.
    pub has_program: bool,
    /// IR payload ranges and marker digests in `raw_source`, in file order.
    pub ir_sections: Vec<SourceIrSectionRange>,
    /// Non-fatal pre-lex section findings (`W0005`, `W0006`) recorded while splitting `raw_source`.
    pub section_warnings: Vec<SectionWarning>,
    /// Parsed `+++` metadata, or `None` when the file has no frontmatter block.
    /// `Some` may contain an empty table; presence does not imply a locale declaration.
    pub frontmatter: Option<FileFrontmatter>,
    /// Reader pack used for parsing and retained for subsequent analysis.
    ///
    /// The loader currently always returns `Some`, resolving a missing selection
    /// to the driver's English default or failing. The optional carrier also
    /// permits manually constructed values with no retained pack.
    pub locale_pack: Option<radix_module::locale::LocalePack>,
    /// Whether config explicitly selects a reader, the manifest declares a locale,
    /// or frontmatter contains a locale key.
    ///
    /// A configured pack without the explicit flag does not alone set this bit.
    /// Analysis uses it to distinguish a declaration from a default eligible for
    /// advisory wrong-locale detection; it does not record which selection won.
    /// With an explicit override, even a non-string frontmatter locale is bypassed.
    pub locale_declared: bool,
    /// Active Faber language edition resolved for this source unit.
    pub edition: radix_module::diagnostics::Edition,
    /// Successfully parsed, not yet resolved or typechecked source program.
    pub program: Program,
    /// Symbol storage belonging to `program`; do not substitute another file's.
    pub interner: Interner,
}

/// Discover selected source paths recursively beneath `source_root`.
///
/// Includes lowercase `.fab` extensions and, when `include_proba` is true,
/// lowercase `.proba` extensions. The generated `target/faber-hir` tree is
/// skipped; hidden directories are not. Results
/// are sorted by path and retain the input root's spelling; an empty tree
/// succeeds with an empty vector. The caller must provide a directory tree
/// without directory-symlink cycles: canonical containment is checked for every
/// entry, but canonical directory identities are not tracked.
///
/// This reads directory entries and file metadata, not source contents. Paths
/// may change before the caller loads them; containment is checked at traversal
/// time only. The source limits apply before any test-source filter is applied.
/// In-root symlinks are followed; selected aliases are not collapsed. Selection
/// excludes directories but does not otherwise require a regular-file type.
///
/// # Errors
///
/// Returns I/O diagnostics for unreadable roots, entries, or metadata, and a
/// `PKG001` diagnostic for an entry resolving outside the canonical root.
/// These failures accumulate and suppress the entire path result. Exceeding
/// either source limit, including byte-count overflow, returns immediately with
/// a single limit diagnostic instead of any previously accumulated failures.
/// Result paths are sorted, but traversal and diagnostic order follow filesystem
/// iteration and are not guaranteed to be stable.
pub fn package_source_files(
    source_root: &Path,
    include_proba: bool,
) -> Result<Vec<PathBuf>, Vec<Diagnostic>> {
    let canonical_root = fs::canonicalize(source_root)
        .map_err(|error| vec![Diagnostic::io_error(source_root, &error)])?;
    let bundle_dir = source_root.join(FHIR_BUNDLE_DIR);
    let mut pending = vec![source_root.to_path_buf()];
    let mut files = Vec::new();
    let mut total_bytes = 0_u64;
    let mut diagnostics = Vec::new();
    while let Some(directory) = pending.pop() {
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) => {
                diagnostics.push(Diagnostic::io_error(&directory, &error));
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    diagnostics.push(Diagnostic::io_error(&directory, &error));
                    continue;
                }
            };
            let path = entry.path();
            let canonical_path = match fs::canonicalize(&path) {
                Ok(canonical_path) => canonical_path,
                Err(error) => {
                    diagnostics.push(Diagnostic::io_error(&path, &error));
                    continue;
                }
            };
            // Check every entry before deciding whether to descend or select
            // it: even an otherwise ignored entry must not escape the root.
            if !canonical_path.starts_with(&canonical_root) {
                diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "package source resolves outside the source root: {}",
                        path.display()
                    ))
                    .with_file(path.display().to_string())
                    .with_arg("issue", "package_source_symlink_escape"),
                );
                continue;
            }
            // Root-layout packages must not rediscover their emitted `.fab` copies.
            if path == bundle_dir {
                continue;
            }
            if path.is_dir() {
                pending.push(path);
            } else if is_package_source_path(&path, include_proba) {
                if files.len() >= MAX_PACKAGE_SOURCE_FILES {
                    return Err(vec![package_source_limit_diagnostic(
                        &canonical_root,
                        "package_source_file_limit",
                        format!(
                            "package source file limit exceeded: maximum is {MAX_PACKAGE_SOURCE_FILES} files"
                        ),
                        (files.len() + 1).to_string(),
                        MAX_PACKAGE_SOURCE_FILES.to_string(),
                    )]);
                }
                // Metadata bounds selected bytes before any source contents are loaded. This
                // is deliberately not a read-size guarantee: later reads can observe changed files.
                let byte_length = match fs::metadata(&path) {
                    Ok(metadata) => metadata.len(),
                    Err(error) => {
                        diagnostics.push(Diagnostic::io_error(&path, &error));
                        continue;
                    }
                };
                let Some(new_total_bytes) = total_bytes.checked_add(byte_length) else {
                    return Err(vec![package_source_limit_diagnostic(
                        &canonical_root,
                        "package_source_byte_limit",
                        format!(
                            "package source byte limit exceeded: maximum is {MAX_PACKAGE_SOURCE_BYTES} bytes"
                        ),
                        u64::MAX.to_string(),
                        MAX_PACKAGE_SOURCE_BYTES.to_string(),
                    )]);
                };
                if new_total_bytes > MAX_PACKAGE_SOURCE_BYTES {
                    return Err(vec![package_source_limit_diagnostic(
                        &canonical_root,
                        "package_source_byte_limit",
                        format!(
                            "package source byte limit exceeded: maximum is {MAX_PACKAGE_SOURCE_BYTES} bytes"
                        ),
                        new_total_bytes.to_string(),
                        MAX_PACKAGE_SOURCE_BYTES.to_string(),
                    )]);
                }
                total_bytes = new_total_bytes;
                files.push(path);
            }
        }
    }
    if diagnostics.is_empty() {
        files.sort();
        Ok(files)
    } else {
        Err(diagnostics)
    }
}

/// Describe a discovery limit using machine-readable observed/limit arguments.
///
/// The canonical root identifies the failed traversal rather than blaming the
/// last file visited, whose position depends on directory iteration order.
/// On byte-count overflow, `observed` is the `u64::MAX` sentinel, not an exact sum.
fn package_source_limit_diagnostic(
    source_root: &Path,
    issue: &str,
    message: String,
    observed: String,
    limit: String,
) -> Diagnostic {
    crate::package_diagnostic_error(message)
        .with_file(source_root.display().to_string())
        .with_arg("issue", issue)
        .with_arg("observed", observed)
        .with_arg("limit", limit)
}

/// Test the final extension without reading or canonicalizing the path.
///
/// Accepts exactly `.fab`, or `.proba` when `include_proba` is true. Missing,
/// non-UTF-8, and differently cased extensions are rejected. This is a naming
/// predicate, not a check that the path exists or names a regular file.
#[must_use]
pub fn is_package_source_path(path: &Path, include_proba: bool) -> bool {
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("fab") => true,
        Some("proba") => include_proba,
        _ => false,
    }
}

/// Recognize the exact lowercase `.proba` extension without filesystem access.
///
/// Missing or non-UTF-8 extensions return false. Existence and file type are
/// left to the caller, just as for `is_package_source_path`.
#[must_use]
pub fn is_proba_source_path(path: &Path) -> bool {
    path.extension().and_then(|extension| extension.to_str()) == Some("proba")
}

#[cfg(test)]
#[path = "source_files_test.rs"]
mod source_files_test;

/// Read and parse one package source, retaining its text and reader context.
///
/// `manifest`, when present, must describe this file's package. It supplies
/// frontmatter compatibility checks and enables bodyless functions only when
/// `build.kind` is `lib`. This function neither discovers nor validates the
/// whole manifest, and does not apply directory-discovery size limits. Callers
/// must keep the peeled body within the lexer's `u32::MAX` byte span range; no
/// equivalent per-file length check is performed here. The path's extension and
/// canonical containment are not checked either; discovery and import-resolution
/// callers own those checks.
///
/// Reader selection first honors `config.locale_pack_explicit`, taking its pack
/// and bypassing frontmatter locale checks. Without that override, selection is
/// file frontmatter, then a configured pack, then `locale_loader(path, None)`.
/// Any pack-less success, including an explicit config with no pack, is resolved
/// to the driver's English default: `None` does not request bare Latin lexing.
/// A declared frontmatter locale must yield a pack from the loader; it may not
/// silently select the default. Manifest locale selection itself is the
/// caller/configuration loader's responsibility, not a lookup here.
///
/// Appends this file's diagnostics without clearing existing entries. Existing
/// errors do not prevent a successful return for this file. Lexer and parser
/// spans remain body-relative; newly produced diagnostic line numbers are
/// adjusted for frontmatter, leaving prior diagnostics untouched. This adjusts
/// only present line fields; diagnostic byte spans remain relative to `body`.
/// Warnings and locale advisories can accompany `Some`, so success does not imply
/// an empty diagnostic collection. Import binding, semantic analysis, and HIR
/// construction happen later; the returned syntax has not had package import
/// names filled in.
///
/// # Errors
///
/// Returns `None` after appending diagnostics for read/UTF-8 failures, rejected
/// frontmatter delimiters or BOMs, invalid frontmatter TOML, manifest conflicts,
/// unavailable or invalid reader packs, lexer errors, parser errors, or a
/// successful parse lacking a program. Failed parses
/// are not returned as recovered syntax. A locale-loader error is forwarded as
/// supplied, so the callback is responsible for its own diagnostic file context.
pub fn load_package_source(
    path: &Path,
    manifest: Option<&FaberManifest>,
    config: &Config,
    locale_loader: LocaleLoader,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<LoadedPackageSource> {
    #[cfg(test)]
    crate::read_observer::record(crate::read_observer::Kind::Body, path);
    let raw_source = match fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) => {
            diagnostics.push(Diagnostic::io_error(path, &error));
            return None;
        }
    };

    load_package_source_text(
        path,
        raw_source,
        manifest,
        config,
        locale_loader,
        diagnostics,
    )
}

/// Parse a source document already supplied by the caller.
///
/// # Errors
/// Parse and locale diagnostics are appended to `diagnostics` on failure.
pub fn load_package_source_text(
    path: &Path,
    raw_source: String,
    manifest: Option<&FaberManifest>,
    config: &Config,
    locale_loader: LocaleLoader,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<LoadedPackageSource> {
    let display_name = path.display().to_string();
    let peeled = match peel_raw_source(&display_name, &raw_source) {
        Ok(peeled) => peeled,
        Err(error) => {
            diagnostics.push(source_load_diagnostic(&display_name, &error));
            return None;
        }
    };
    // Package graph construction currently requires parsed source imports. Do not
    // parse an empty body and publish it as a successfully analyzed IR-only unit.
    // Test sections are not a substitute for an authored program either.
    if !peeled.has_program && !peeled.ir_sections().is_empty() {
        diagnostics.push(
            crate::package_diagnostic_error(
                "package discovery cannot yet analyze a source-less IR unit",
            )
            .with_file(display_name.clone())
            .with_arg("issue", "portable_hir_source_required"),
        );
        return None;
    }
    // Section warnings carry physical lines, so they go in before the body-relative adjustment range.
    diagnostics.extend(section_warning_diagnostics(&display_name, &peeled.warnings));
    let ir_sections = peeled
        .ir_sections()
        .into_iter()
        .map(SourceIrSectionRange::from)
        .collect();
    let radix_module::driver::PeeledSource {
        body,
        frontmatter,
        body_byte_offset,
        has_program,
        warnings,
        ..
    } = peeled;
    let body = body.to_owned();
    load_peeled_body(
        path,
        path,
        PeeledBody {
            raw_source,
            frontmatter,
            body,
            body_byte_offset,
            has_program,
            ir_sections,
            section_warnings: warnings,
        },
        manifest,
        config,
        locale_loader,
        diagnostics,
    )
}

/// Select an import-free standalone entry whose HIR contributes no package graph
/// declarations before parsing. Other graph shapes still require the syntax loader.
/// The ordinary public source loader never returns the placeholder syntax used here.
#[cfg(feature = "hir-fhir")]
pub(crate) fn load_portable_standalone(
    path: &Path,
    session: &radix_module::driver::Session,
    locale_loader: LocaleLoader,
) -> Result<
    Option<(
        LoadedPackageSource,
        Option<radix_module::driver::AnalyzedModule>,
    )>,
    Vec<Diagnostic>,
> {
    #[cfg(test)]
    crate::read_observer::record(crate::read_observer::Kind::Body, path);
    let Ok(raw_source) = fs::read_to_string(path) else {
        return Ok(None);
    };
    let name = path.display().to_string();
    let Ok(peeled) = peel_raw_source(&name, &raw_source) else {
        return Ok(None);
    };
    let ir_only = !peeled.has_program && !peeled.ir_sections().is_empty();
    if !ir_only
        && (peeled.frontmatter.is_some()
            || !radix_module::driver::can_select_standalone_dual(session, &name, &raw_source))
    {
        return Ok(None);
    }
    // Resolve reader and edition exactly as the package source loader does;
    // malformed metadata must fail before any artifact is admitted.
    let mut setup_diagnostics = Vec::new();
    let edition = match resolve_source_edition(
        path,
        &session.config,
        None,
        peeled.frontmatter.as_ref(),
        &mut setup_diagnostics,
    ) {
        Ok(edition) => edition,
        Err(()) => return Err(setup_diagnostics),
    };
    let resolved = match resolve_locale_pack(
        path,
        &session.config,
        locale_loader,
        peeled.frontmatter.as_ref(),
        &mut setup_diagnostics,
    ) {
        Ok(pack) => pack,
        Err(()) => return Err(setup_diagnostics),
    };
    let locale_declared = session.config.locale_pack_explicit
        || peeled
            .frontmatter
            .as_ref()
            .and_then(FileFrontmatter::locale_result)
            .is_some();
    let pack = match resolved {
        Some(pack) => pack,
        None => match radix_module::driver::default_code_pack(&session.config) {
            Ok(pack) => pack,
            Err(diagnostic) => return Err(vec![(*diagnostic).with_file(name.clone())]),
        },
    };
    // For dual documents the producer and package must use the same reader.
    if !ir_only {
        let reader = session
            .config
            .locale_pack
            .clone()
            .or_else(|| radix_module::driver::default_code_pack(&session.config).ok());
        if reader
            .as_ref()
            .is_none_or(|reader| reader.to_image() != pack.to_image())
        {
            return Ok(None);
        }
    }
    let preloaded = if ir_only {
        // Match the package's per-file qualification policy, including its
        // imported-initializer deferral, before deciding the graph is empty.
        let config = if locale_declared {
            session
                .config
                .clone()
                .with_resolved_locale_pack(pack.clone())
        } else {
            session.config.clone().with_locale_pack(pack.clone())
        }
        .with_explicit_edition(edition);
        #[cfg(feature = "mir-clif")]
        let config = config.with_defer_imported_praefixum();
        let numeric_policy = crate::qualify::package_numeric_specialize_policy(config.target);
        let config = config.with_cross_module_numeric_specialize_policy(numeric_policy);
        let loaded = radix_module::driver::analyze_source(
            &session.re_wrap(config),
            &name,
            &raw_source,
            radix_module::driver::AnalyzeRequest::default(),
        )?;
        if !radix_module::driver::portable_hir_has_standalone_graph(&loaded)
            && !radix_module::driver::portable_hir_has_carried_entry_graph(&loaded)
        {
            return Ok(None);
        }
        Some(loaded)
    } else {
        None
    };
    // Section warnings are not appended here. A selected portable file always
    // reaches the package list through its analyzed unit: an IR-only preload
    // carries them from `admit_loaded`, and a dual document's own analysis
    // reports them. Loader diagnostics are also discarded when loading succeeds,
    // so appending them here would only duplicate the analyzed unit's copy.
    let body = peeled.body.to_owned();
    let body_byte_offset = peeled.body_byte_offset;
    let ir_sections = peeled
        .ir_sections()
        .into_iter()
        .map(SourceIrSectionRange::from)
        .collect();
    let frontmatter = peeled.frontmatter;
    Ok(Some((
        LoadedPackageSource {
            raw_source,
            body,
            body_byte_offset,
            has_program: !ir_only,
            ir_sections,
            section_warnings: Vec::new(),
            frontmatter,
            locale_pack: Some(pack),
            locale_declared,
            edition,
            program: Program {
                statements: Vec::new(),
                shaped_operator_spans: Vec::new(),
                end_trivia: Vec::new(),
                span: radix_module::lexer::Span::new(0, 0),
                region: None,
            },
            interner: Interner::new(),
        },
        preloaded,
    )))
}

/// Load and parse the `+++ faber test` section of an already-read source file.
///
/// The test section is compiled only by `faber test`; this loader gives it the
/// same frontmatter, manifest, and reader-locale treatment as the program
/// section of the same file, so tests use the file's locale. Diagnostic line
/// numbers are shifted by the test section's byte offset, so a diagnostic
/// inside the tests points at the physical line of the original file while its
/// file label is the caller's (`path` names the synthesized test unit).
/// Byte spans remain body-relative, as for program loads.
///
/// # Errors
///
/// Appends diagnostics and returns `None` under the same conditions as
/// [`load_package_source`], evaluated against the test section's text.
pub fn load_package_test_section(
    path: &Path,
    locale_probe_path: &Path,
    raw_source: &str,
    manifest: Option<&FaberManifest>,
    config: &Config,
    locale_loader: LocaleLoader,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<LoadedPackageSource> {
    let display_name = path.display().to_string();
    let peeled = match peel_raw_source(&display_name, raw_source) {
        Ok(peeled) => peeled,
        Err(error) => {
            diagnostics.push(source_load_diagnostic(&display_name, &error));
            return None;
        }
    };
    let radix_module::driver::PeeledSource {
        test,
        frontmatter,
        warnings,
        ..
    } = peeled;
    // Section warnings carry physical lines, so they go in before any body-relative adjustment.
    diagnostics.extend(section_warning_diagnostics(&display_name, &warnings));
    let Some(test) = test else {
        return None;
    };
    load_peeled_body(
        path,
        locale_probe_path,
        PeeledBody {
            raw_source: raw_source.to_owned(),
            frontmatter,
            body: test.content.to_owned(),
            body_byte_offset: test.byte_offset,
            has_program: false,
            ir_sections: Vec::new(),
            section_warnings: warnings,
        },
        manifest,
        config,
        locale_loader,
        diagnostics,
    )
}

/// Append loader-synthesized statements to a parsed test section and re-parse.
///
/// The implicit self-import binds every public program name, so a name the test
/// section itself declares (a local helper sharing a module export's spelling)
/// is dropped from the synthesized list: the authored local wins, exactly as it
/// would for a sibling file that spelled the selective import around its own
/// helper. Returns the re-parsed unit, or `None` after appending diagnostics.
pub fn append_test_section_source(
    path: &Path,
    locale_probe_path: &Path,
    raw_source: &str,
    unit: &mut LoadedPackageSource,
    appended_source: Option<&str>,
    manifest: Option<&FaberManifest>,
    config: &Config,
    locale_loader: LocaleLoader,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<()> {
    let Some(appended) = appended_source.filter(|appended| !appended.is_empty()) else {
        return Some(());
    };
    let split = split_frontmatter(raw_source).ok()?;
    let test = split.test?;
    let mut body = unit.body.clone();
    if !body.ends_with('\n') {
        body.push('\n');
    }
    body.push('\n');
    body.push_str(appended);
    body.push('\n');
    let body_byte_offset = test.byte_offset;
    *unit = load_peeled_body(
        path,
        locale_probe_path,
        PeeledBody {
            raw_source: raw_source.to_owned(),
            frontmatter: unit.frontmatter.clone(),
            body,
            body_byte_offset,
            has_program: false,
            ir_sections: Vec::new(),
            section_warnings: unit.section_warnings.clone(),
        },
        manifest,
        config,
        locale_loader,
        diagnostics,
    )?;
    Some(())
}

/// Source text and section metadata passed through the shared body-loading path.
struct PeeledBody {
    raw_source: String,
    frontmatter: Option<FileFrontmatter>,
    body: String,
    body_byte_offset: u32,
    has_program: bool,
    ir_sections: Vec<SourceIrSectionRange>,
    section_warnings: Vec<SectionWarning>,
}

/// Shared body of the program and test-section loaders: validate, lex, parse.
///
/// `body` is the already-selected source text (program or test section) and
/// `body_byte_offset` its start in `raw_source`. Section warnings are the
/// caller's: the program loader emits them before this call.
fn load_peeled_body(
    path: &Path,
    locale_probe_path: &Path,
    peeled: PeeledBody,
    manifest: Option<&FaberManifest>,
    config: &Config,
    locale_loader: LocaleLoader,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<LoadedPackageSource> {
    let PeeledBody {
        raw_source,
        frontmatter,
        body,
        body_byte_offset,
        has_program,
        ir_sections,
        section_warnings,
    } = peeled;
    let display_name = path.display().to_string();
    if let Some(manifest) = manifest
        && let Some(diagnostic) =
            validate_frontmatter_against_manifest(path, frontmatter.as_ref(), manifest)
    {
        diagnostics.push(diagnostic);
        return None;
    }

    let edition =
        resolve_source_edition(path, config, manifest, frontmatter.as_ref(), diagnostics).ok()?;
    let locale_pack = resolve_locale_pack(
        locale_probe_path,
        config,
        locale_loader,
        frontmatter.as_ref(),
        diagnostics,
    )
    .ok()?;
    // A locale is declared by the caller (`--locale`), the manifest, or the
    // source frontmatter; the product default is not a declaration.
    let locale_declared = config.locale_pack_explicit
        || manifest.is_some_and(|manifest| manifest.locale.locale.is_some())
        || frontmatter
            .as_ref()
            .and_then(FileFrontmatter::locale_result)
            .is_some();
    // Keep earlier files' diagnostics untouched when translating body-relative
    // lines back to physical lines, including an inserted wrong-locale note.
    let source_diagnostic_start = diagnostics.len();
    // Retain the effective default pack so later analysis uses the same reader;
    // otherwise a pack-less parse and a defaulted analysis could disagree on spellings.
    let locale_pack = match locale_pack {
        Some(pack) => Some(pack),
        None => match radix_module::driver::default_code_pack(config) {
            Ok(pack) => Some(pack),
            Err(diagnostic) => {
                diagnostics.push((*diagnostic).with_file(display_name.clone()));
                return None;
            }
        },
    };
    // A wrong-locale read can hide behind lex and parse errors. Keep the probe lazy so
    // successful parses pay no alternate-reader cost; its note never retries this parse.
    let other_locale_note = || {
        if locale_declared {
            return None;
        }
        let baseline = locale_pack.as_ref()?;
        source_reads_as_other_locale(config, &display_name, &body, baseline)
    };
    let lex_result = radix_module::lexer::lex_with_options(
        &body,
        locale_pack
            .as_ref()
            .map(|pack| pack as &dyn radix_module::lexer::KeywordPack),
        radix_module::lexer::LexOptions { edition },
    );
    // Reader-locale suggestions follow the lex and parse diagnostics.
    let locale_candidates: Vec<Diagnostic> = lex_result
        .locale_suggestions
        .iter()
        .map(|suggestion| Diagnostic::from_locale_suggestion(&display_name, &body, suggestion))
        .collect();
    // Mixed-script advice survives failed lexing.
    diagnostics.extend(
        lex_result
            .mixed_script_advisories
            .iter()
            .map(|advisory| Diagnostic::from_mixed_script_advisory(&display_name, &body, advisory)),
    );
    diagnostics.extend(
        lex_result
            .advisories
            .iter()
            .map(|advisory| Diagnostic::from_lex_advisory(&display_name, &body, advisory)),
    );
    if !lex_result.success() {
        diagnostics.extend(
            lex_result
                .errors
                .iter()
                .map(|error| Diagnostic::from_lex_error(&display_name, &body, error)),
        );
        diagnostics.extend(locale_candidates);
        if let Some(note) = other_locale_note() {
            diagnostics.insert(source_diagnostic_start, note);
        }
        radix_module::driver::adjust_diagnostic_lines_for_body(
            &mut diagnostics[source_diagnostic_start..],
            &raw_source,
            body_byte_offset,
        );
        return None;
    }

    let parse = radix_module::parser::parse_with_options(
        lex_result,
        radix_module::parser::ParseOptions {
            allow_bodyless_functions: manifest.is_some_and(|manifest| manifest.build.kind == "lib"),
            edition,
        },
    );
    if !parse.success() {
        diagnostics.extend(
            parse
                .errors
                .iter()
                .map(|error| Diagnostic::from_parse_error(&display_name, &body, error)),
        );
    }
    diagnostics.extend(
        parse
            .syntax_deprecations
            .iter()
            .map(|dep| Diagnostic::from_syntax_deprecation(&display_name, &body, dep)),
    );
    diagnostics.extend(locale_candidates);
    if !parse.success() {
        if let Some(note) = other_locale_note() {
            diagnostics.insert(source_diagnostic_start, note);
        }
        radix_module::driver::adjust_diagnostic_lines_for_body(
            &mut diagnostics[source_diagnostic_start..],
            &raw_source,
            body_byte_offset,
        );
        return None;
    }

    radix_module::driver::adjust_diagnostic_lines_for_body(
        &mut diagnostics[source_diagnostic_start..],
        &raw_source,
        body_byte_offset,
    );

    let radix_module::parser::ParseResult {
        program, interner, ..
    } = parse;
    let Some(program) = program else {
        diagnostics.push(
            crate::package_diagnostic_error("successful package parse result missing program")
                .with_file(path.display().to_string()),
        );
        return None;
    };

    Some(LoadedPackageSource {
        raw_source,
        body,
        body_byte_offset,
        has_program,
        ir_sections,
        section_warnings,
        frontmatter,
        locale_pack,
        locale_declared,
        edition,
        program,
        interner,
    })
}

/// Resolve a package file's active Faber edition: CLI (`config.edition_explicit`) >
/// frontmatter `edition` > package manifest `[package] edition` > `config.edition`.
///
/// Declared frontmatter `edition` values are always validated even when `config.edition_explicit`
/// wins for selection, so malformed or unknown declared editions never pass silently.
pub(crate) fn resolve_source_edition(
    path: &Path,
    config: &Config,
    manifest: Option<&FaberManifest>,
    frontmatter: Option<&FileFrontmatter>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Result<radix_module::diagnostics::Edition, ()> {
    let declared = match frontmatter.and_then(FileFrontmatter::edition_result) {
        Some(Err(())) => {
            let accepted = radix_module::diagnostics::Edition::accepted_names();
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "frontmatter 'edition' key must be a string; use one of: {accepted}"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_edition_unsupported")
                .with_arg("edition", "<non-string>")
                .with_arg("accepted", accepted),
            );
            return Err(());
        }
        Some(Ok(raw)) => {
            let trimmed = raw.trim();
            let edition = radix_module::diagnostics::Edition::parse(trimmed).ok_or_else(|| {
                let accepted = radix_module::diagnostics::Edition::accepted_names();
                diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "frontmatter edition '{trimmed}' is not supported; use one of: {accepted}"
                    ))
                    .with_file(path.display().to_string())
                    .with_arg("issue", "package_edition_unsupported")
                    .with_arg("edition", trimmed.to_owned())
                    .with_arg("accepted", accepted),
                );
            })?;
            Some(edition)
        }
        None => None,
    };
    if config.edition_explicit {
        return Ok(config.edition);
    }
    if let Some(edition) = declared {
        return Ok(edition);
    }
    if let Some(manifest) = manifest {
        return crate::manifest::manifest_edition(&manifest.package.edition, path).map_err(
            |diag| {
                diagnostics.push(*diag);
            },
        );
    }
    Ok(config.edition)
}

/// Resolve declared/configured reader selection before applying the default.
///
/// The outer `Err` means a diagnostic was appended and loading must stop;
/// `Ok(None)` means no pack was supplied and the caller must load the default.
/// An explicit config selection bypasses frontmatter locale validation, even
/// when that explicit selection contains no pack. This selection step does not
/// perform the caller's default-pack lookup. Otherwise a frontmatter declaration
/// must load successfully, and loader diagnostics are preserved without relabeling.
pub(crate) fn resolve_locale_pack(
    path: &Path,
    config: &Config,
    locale_loader: LocaleLoader,
    frontmatter: Option<&FileFrontmatter>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Result<Option<radix_module::locale::LocalePack>, ()> {
    if config.locale_pack_explicit {
        return Ok(config.locale_pack.clone());
    }

    match frontmatter.and_then(FileFrontmatter::locale_result) {
        Some(Err(())) => {
            diagnostics.push(
                crate::package_diagnostic_error("frontmatter 'locale' key must be a string")
                    .with_file(path.display().to_string())
                    .with_arg("issue", "frontmatter_locale_type"),
            );
            Err(())
        }
        Some(Ok(locale)) => match locale_loader(path, Some(locale)) {
            Ok(Some(pack)) => Ok(Some(pack)),
            Ok(None) => {
                diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "reader locale '{locale}' was declared but no locale pack was supplied"
                    ))
                    .with_file(path.display().to_string())
                    .with_arg("issue", "locale_pack_missing"),
                );
                Err(())
            }
            Err(diagnostic) => {
                diagnostics.push(*diagnostic);
                Err(())
            }
        },
        None => match config.locale_pack.clone() {
            Some(pack) => Ok(Some(pack)),
            None => match locale_loader(path, None) {
                Ok(pack) => Ok(pack),
                Err(diagnostic) => {
                    diagnostics.push(*diagnostic);
                    Err(())
                }
            },
        },
    }
}
