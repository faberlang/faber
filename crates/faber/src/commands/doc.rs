//! Extract and render the syntax-derived exported API for `faber doc`.
//!
//! Package source loading owns frontmatter peeling, per-file reader selection, lexing, and parsing.
//! This module consumes parsed syntax, its matching interner, and the peeled body indexed by spans;
//! it does not require typechecked HIR or follow semantic imports. Syntax trivia is essential:
//! semantic file interfaces do not retain the comments and spans needed for this report. A
//! successful report proves that loading/parsing succeeded, not that names or types are valid.
//!
//! Only supported exported top-level declarations are included (`publica` or `interna`). Members
//! appear beneath their exported type unless private; interface methods, enum members, and union
//! variants are treated as public here. A doc is the nearest preceding comment block with no
//! separating blank line, anchored before annotations when present. Module docs attach only to the
//! region declaration; a file without one has no module doc. Keywords and annotations in signatures
//! come from the original body, while kind and visibility labels use fixed report spellings.
//!
//! File inputs borrow a discoverable manifest; directory/manifest inputs enumerate and sort package
//! sources. A `norma:<module>` input resolves through the product library resolver, so the embedded
//! Norma home serves modules when no checkout or override supplies them. Bare `norma` and
//! `norma:` list the resolved modules with their region doc or leading header summary. Loading errors reject the
//! entire result rather than print partial documentation;
//! warnings alone do not reject it and are not printed on success. Empty packages and files without
//! exports are valid. Output is text or schema-versioned JSON on stdout, diagnostics on stderr.
//! Sources and manifests are read, never rewritten; no compiler backend or external tool is run.
//! Extraction lives below in `document_program`; shared loading is in
//! `radix::program::source_files`, and visibility policy comes from semantic visibility helpers.

use radix::module::diagnostics::Diagnostic;
use radix::module::lexer::{Interner, Span};
use radix::module::semantic::passes::visibility_annotation::{
    VisibilityTier, member_visibility, statement_export_tier,
};
use radix::module::syntax::{
    Annotation, AnnotationView, ClassMemberKind, MemberVisibility, Program, Stmt, StmtKind, Trivia,
    deprecation_view_strict,
};
use radix::program::import_graph::library_resolve_diagnostic;
use radix::program::library::{LibraryResolveError, LibraryResolver};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Version of the `faber doc --json` envelope; bump on a key change, not for each source file.
pub(crate) const DOC_SCHEMA_VERSION: u32 = 2;

/// Select the source file or package to document and its output encoding.
///
/// The command reads paths, the Norma index, or `norma:<module>` specifiers; `-` is not stdin.
#[derive(Debug, Clone)]
pub struct DocCommand {
    /// File, package directory, `faber.toml` path, or `norma:<module>` specifier; relative paths
    /// use the current directory.
    pub input: PathBuf,
    /// Emit the versioned compact JSON document instead of the text API listing.
    pub json: bool,
    /// Explicit reader locale; `None` preserves frontmatter, manifest, and product defaults.
    pub locale: Option<String>,
    /// Compact vs expanded diagnostic presentation.
    pub diagnostic_mode: radix::services::DiagnosticMode,
    /// Explicit message locale, independent of reader locale.
    pub diagnostics_locale: Option<String>,
    /// Tri-state diagnostic policy (`--allow`, `--warn`, `--deny`, `--deny-warnings`,
    /// `--deny-deprecated`).
    pub diagnostic_policy: radix::module::driver::DiagnosticPolicy,
}

/// Syntax-derived API of one source file, including files with no exported items.
///
/// Items retain declaration order; this report does not prove semantic validity of their types.
#[derive(Debug, Serialize)]
pub(crate) struct DocFile {
    /// Caller-supplied display path; input loading uses package-relative paths for package
    /// listings.
    pub path: String,
    /// Reader locale ID retained with the loaded source, or `None` when no pack was recorded.
    /// The current successful package source loader always retains a pack.
    pub locale: Option<String>,
    /// Region declaration and attached docs, or `None` when the file declares no region.
    pub module: Option<DocModule>,
    /// Raw LaTeX explanation from the file's `+++ latex explain` section, if present; omitted in
    /// JSON when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain_latex: Option<String>,
    /// Supported non-private top-level declarations in source order; may be empty.
    pub items: Vec<DocItem>,
}

/// Structured deprecation metadata extracted from `@ faber deprecated`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct DocDeprecation {
    /// Version/release when the declaration was deprecated, if given.
    pub since: Option<String>,
    /// Human-readable deprecation explanation, if given.
    pub note: Option<String>,
    /// Replacement API spelling, if given.
    pub replace: Option<String>,
    /// Edition in which the declaration becomes a hard error, if given.
    pub retired: Option<String>,
}

/// The file's `regio` name and the comment block directly above it.
#[derive(Debug, Serialize)]
pub(crate) struct DocModule {
    /// Region name resolved with this file's interner.
    pub name: String,
    /// Immediately preceding comment block, or `None` when none attaches.
    pub doc: Option<String>,
    /// Structured `@ faber deprecated` metadata on the module `regio`, if any.
    pub deprecated: Option<DocDeprecation>,
}

/// One supported top-level declaration whose export tier is `publica` or `interna`.
///
/// Signatures preserve authored spellings, not resolved semantic types. Optional documentation
/// fields serialize as JSON `null` when absent; member and annotation arrays remain present.
#[derive(Debug, Serialize)]
pub(crate) struct DocItem {
    /// Fixed declaration category label, independent of the reader locale.
    pub kind: &'static str,
    /// Resolved declaration name; destructuring values instead use their collapsed statement text.
    pub name: String,
    /// `publica` or `interna`.
    pub visibility: &'static str,
    /// Collapsed annotation source text in authored order; empty when unannotated.
    pub annotations: Vec<String>,
    /// Source-derived signature with each line trimmed and joined by a space; interior spacing is
    /// retained. Braced function/type bodies are excluded, but value initializers and other
    /// whole-statement forms remain.
    pub signature: String,
    /// Attached comment block, or `None` when no block directly precedes the declaration.
    pub doc: Option<String>,
    /// First sentence of `doc`, or its first line if no sentence end is found; `None` without docs.
    pub summary: Option<String>,
    /// Structured `@ faber deprecated` metadata on the declaration, if any.
    pub deprecated: Option<DocDeprecation>,
    /// Included type members, or empty for non-types/no included members. Union shared fields
    /// precede variants; class members, interface methods, and enum members retain parser order.
    pub members: Vec<DocMember>,
}

/// One included member of an exported type, without semantic resolution or inherited members.
///
/// Class members and union shared fields use annotation visibility; interface methods, enum
/// members, and union variants are assigned `publica` by the extractor.
#[derive(Debug, Serialize)]
pub(crate) struct DocMember {
    /// Fixed member category such as `field`, `method`, `member`, or `variant`.
    pub kind: &'static str,
    /// Name resolved with the owning file's interner.
    pub name: String,
    /// `publica` or `interna`; private members are omitted from the report.
    pub visibility: &'static str,
    /// Collapsed annotation source text in authored order; empty when unannotated.
    pub annotations: Vec<String>,
    /// Collapsed source header, excluding annotations and method bodies where known.
    pub signature: String,
    /// Nearest attached comment block, or `None` when absent.
    pub doc: Option<String>,
    /// First sentence/line of `doc`, or `None` without attached docs.
    pub summary: Option<String>,
    /// Structured `@ faber deprecated` metadata on the member, if any.
    pub deprecated: Option<DocDeprecation>,
}

/// Versioned envelope; borrowed files avoid copying the entire extraction for serialization.
#[derive(Serialize)]
struct DocJson<'a> {
    /// Extraction schema revision, independent of any source language version.
    schema_version: u32,
    /// Files in report order, including files whose exported-item list is empty.
    files: &'a [DocFile],
}

/// Read the selected input and print one complete text or JSON API report to stdout.
///
/// Prints loading/parsing diagnostics and exits with their classified status on failure. JSON
/// serialization failure exits with `SOFTWARE`. Emits no partial report for loading errors; on
/// success, JSON includes one trailing newline and text preserves the extractor's file order.
/// Does not write source files or perform semantic analysis.
pub fn cmd_doc(command: &DocCommand) {
    let effective_policy = match faber_cli::package::resolve_diagnostic_policy(
        &command.diagnostic_policy,
        &command.input,
    ) {
        Ok(policy) => policy,
        Err(diagnostic) => {
            let diagnostic = *diagnostic;
            faber_cli::postprocess::print_diagnostics(
                std::slice::from_ref(&diagnostic),
                command.diagnostic_mode,
                None,
            );
            faber_cli::exit_status::exit_for_diagnostic(&diagnostic);
        }
    };
    let mut config =
        faber_cli::package::product_locale_base().with_diagnostic_policy(effective_policy);
    if let Some(locale) = command.locale.as_deref() {
        match faber_cli::package::load_locale_pack_for_input(&command.input, Some(locale)) {
            Ok(Some(pack)) => {
                config = config.with_resolved_locale_pack(pack);
            }
            Ok(None) => {}
            Err(diagnostic) => {
                let diagnostic = *diagnostic;
                faber_cli::postprocess::print_diagnostics(
                    std::slice::from_ref(&diagnostic),
                    command.diagnostic_mode,
                    None,
                );
                faber_cli::exit_status::exit_for_diagnostic(&diagnostic);
            }
        }
    }
    let diagnostics_locale_pack = match doc_diagnostics_locale_pack(
        &command.input,
        config.locale_pack.as_ref(),
        command.diagnostics_locale.as_deref(),
    ) {
        Ok(pack) => pack,
        Err(diagnostic) => {
            let diagnostic = *diagnostic;
            faber_cli::postprocess::print_diagnostics(
                std::slice::from_ref(&diagnostic),
                command.diagnostic_mode,
                None,
            );
            faber_cli::exit_status::exit_for_diagnostic(&diagnostic);
        }
    };
    if matches!(command.input.to_str(), Some("norma:math" | "faber:math")) {
        let notice = "norma:math is retired (E1873); use built-in float methods and π instead.";
        if command.json {
            println!("{}", serde_json::json!({ "retirement": notice }));
        } else {
            println!("{notice}");
        }
        return;
    }
    if is_norma_index(&command.input) {
        match norma_index(&config) {
            Ok(modules) => {
                if command.json {
                    match render_norma_index_json(&modules) {
                        Ok(json) => print!("{json}"),
                        Err(err) => {
                            eprintln!("error: failed to serialize doc JSON: {err}");
                            faber_cli::exit_status::exit_software();
                        }
                    }
                } else {
                    print!("{}", render_norma_index(&modules));
                }
            }
            Err(diagnostics) => {
                faber_cli::postprocess::print_diagnostics(
                    &diagnostics,
                    command.diagnostic_mode,
                    diagnostics_locale_pack.as_ref(),
                );
                faber_cli::exit_status::exit_for_diagnostics(&diagnostics);
            }
        }
        return;
    }
    let (files, diagnostics) = match document_input_with_config(&command.input, &config) {
        Ok(result) => result,
        Err(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(
                &diagnostics,
                command.diagnostic_mode,
                diagnostics_locale_pack.as_ref(),
            );
            // Coded diagnostics in compact mode suppress attached help; show the dynamic
            // module list independently of the selected diagnostic locale and mode.
            for diagnostic in &diagnostics {
                if diagnostic.diagnostic_id()
                    == Some(radix::module::diagnostics::DiagnosticId::UnknownLibraryModule)
                {
                    if let Some(builtin_hint) = unknown_norma_module_hint(&command.input) {
                        eprintln!("hint: {builtin_hint}");
                    }
                    if let Some(hint) = diagnostic
                        .args
                        .iter()
                        .find(|arg| arg.name == "available_modules")
                    {
                        eprintln!("hint: Available modules: {}", hint.value);
                    }
                }
            }
            faber_cli::exit_status::exit_for_diagnostics(&diagnostics);
        }
    };
    if !diagnostics.is_empty() {
        faber_cli::postprocess::print_diagnostics(
            &diagnostics,
            command.diagnostic_mode,
            diagnostics_locale_pack.as_ref(),
        );
    }
    if command.json {
        match render_json(&files) {
            Ok(json) => print!("{json}"),
            Err(err) => {
                eprintln!("error: failed to serialize doc JSON: {err}");
                faber_cli::exit_status::exit_software();
            }
        }
    } else {
        print!("{}", render_text(&files));
    }
}

/// Select the pack that renders `faber doc` diagnostic prose.
///
/// `reader_pack` is the explicit `--locale` pack, if one was selected. An explicit
/// `--diagnostics-locale` wins; otherwise that reader pack supplies prose; with neither flag
/// the product English pack is the default, independent of source frontmatter.
///
/// # Errors
///
/// Returns package discovery, manifest, or pack-load diagnostics for an explicit
/// diagnostics locale.
fn doc_diagnostics_locale_pack(
    input: &Path,
    reader_pack: Option<&radix::module::locale::LocalePack>,
    diagnostics_locale: Option<&str>,
) -> Result<Option<radix::module::locale::LocalePack>, Box<Diagnostic>> {
    if let Some(locale) = diagnostics_locale {
        return faber_cli::package::load_locale_pack_for_input(input, Some(locale));
    }
    if let Some(pack) = reader_pack {
        return Ok(Some(pack.clone()));
    }
    faber_cli::package::embedded_conversion_locale_pack("en").map(Some)
}

/// Suggest built-in docs or skills when a caller asks `faber doc norma:<name>` for a built-in
/// type or CLI concept that is not a Norma module.
pub(crate) fn unknown_norma_module_hint(input: &Path) -> Option<String> {
    let raw = input.to_str()?;
    let module = raw
        .strip_prefix("norma:")
        .or_else(|| raw.strip_prefix("faber:"))?
        .trim()
        .to_ascii_lowercase();
    match module.as_str() {
        "string" | "str" | "char" | "list" | "array" | "map" | "dict" | "set" | "range" => {
            Some(format!(
                "`{module}` is a built-in type, not a Norma module; run `faber explain {module}` or `faber skill read faber-collections`"
            ))
        }
        "collections" => Some(
            "collections (`list`, `map`, `set`, `string`) are built-in types; run `faber skill read faber-collections` or `faber explain list`"
                .to_owned(),
        ),
        "args" | "argv" | "cli" => Some(
            "CLI arguments are bound with `main args args { ... }` or `norma:process.argv()`; run `faber doc norma:process` or `faber skill read faber-packages`"
                .to_owned(),
        ),
        _ => None,
    }
}

/// Document one file, a package directory/manifest, or a `norma:<module>` library module.
///
/// A lone file uses an enclosing manifest when discoverable, but discovery failure alone does not
/// prevent documenting it. A `norma:<module>` input (including nested `/` segments) resolves to
/// its library source through the configured or embedded Norma home and is displayed under the
/// supplied specifier. Package listings use relative display paths and omit `.proba` sources.
/// The source loader selects each file's reader pack and whether bodyless declarations are allowed.
/// Files are loaded in sorted path order, not import/dependency order. Directory enumeration
/// delegates containment and size/count limits to `package_source_files`; a lone file bypasses
/// that enumeration. Initial file-mode discovery errors are ignored, but errors reading a retained
/// manifest or resolving a locale through the source loader still reject the request. No exports
/// is a successful empty item list, not an error.
///
/// # Errors
///
/// Returns diagnostics for a missing input, required package/manifest discovery, source loading,
/// locale resolution, lexing, or parsing. Files are loaded before the accumulated error check;
/// any error discards the entire report. Warnings alone are not returned on success.
#[allow(dead_code)]
pub(crate) fn document_input(input: &Path) -> Result<Vec<DocFile>, Vec<Diagnostic>> {
    document_input_with_config(input, &faber_cli::package::product_locale_base())
        .map(|(files, _)| files)
}

/// Resolve a `norma:<module>` input to its library source path and display spelling.
///
/// Only a missing path with the `norma:` prefix is treated as a module specifier; an existing
/// filesystem path keeps path precedence. `config.library_home` supplies the preferred home when
/// set, otherwise the product's configured or embedded home is used. The embedded Norma home is
/// always attached as the provider fallback, so an override without `norma/` still serves modules.
/// `None` means the input is not a Norma specifier; an error carries the library resolution
/// diagnostic rather than an I/O miss.
fn resolve_norma_input(
    input: &Path,
    config: &radix::module::driver::Config,
) -> Option<Result<(PathBuf, String), Vec<Diagnostic>>> {
    let specifier = input.to_str()?;
    let prefix = if specifier.starts_with("faber:") {
        "faber"
    } else if specifier.starts_with("norma:") {
        "norma"
    } else {
        return None;
    };
    let resolver = norma_resolver(config);
    Some(match resolver.resolve(specifier) {
        Ok(Some(module)) => Ok((module.interface_path, specifier.to_owned())),
        Ok(None) => Ok((input.to_path_buf(), specifier.to_owned())),
        Err(error) => {
            let hint = if let LibraryResolveError::ModuleUnknown { known_modules, .. } = &error {
                Some(
                    known_modules
                        .iter()
                        .filter(|name| valid_norma_module(name))
                        .map(|name| format!("{prefix}:{name}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                )
            } else {
                None
            };
            let mut diagnostic = library_resolve_diagnostic(input, error);
            if let Some(hint) = hint {
                diagnostic = diagnostic.with_arg("available_modules", hint);
            }
            Err(vec![diagnostic])
        }
    })
}

fn norma_resolver(config: &radix::module::driver::Config) -> LibraryResolver {
    faber_cli::library::configure_embedded_library_home_if_unset();
    let home = config
        .library_home
        .clone()
        .or_else(|| faber_cli::library::resolved_library_home().map(|home| home.path));
    LibraryResolver::with_optional_home(home)
        .with_norma_fallback_home(radix::program::norma_fallback_library_home_setting())
}

fn valid_norma_module(name: &str) -> bool {
    name != "math"
        && name.split('/').all(|segment| {
            !segment.is_empty()
                && segment
                    .bytes()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == b'_' || ch == b'-')
        })
}

fn is_norma_index(input: &Path) -> bool {
    matches!(
        input.to_str(),
        Some("norma" | "norma:" | "faber" | "faber:")
    )
}

#[derive(Debug, Serialize)]
struct NormaIndexEntry {
    name: String,
    summary: Option<String>,
}

fn norma_index(
    config: &radix::module::driver::Config,
) -> Result<Vec<NormaIndexEntry>, Vec<Diagnostic>> {
    let resolver = norma_resolver(config);
    // The resolver's missing-module result supplies the same complete module list it uses for
    // import diagnostics, honoring the selected provider and its manifest source root.
    let mut probe = "__faber_doc_index_probe__".to_owned();
    let names = loop {
        let specifier = format!("norma:{probe}");
        match resolver.resolve(&specifier) {
            Err(LibraryResolveError::ModuleUnknown { known_modules, .. }) => break known_modules,
            Ok(Some(_)) => probe.push('_'),
            Err(error) => return Err(vec![library_resolve_diagnostic(Path::new("norma"), error)]),
            Ok(None) => {
                return Err(vec![Diagnostic::io_error(
                    Path::new("norma"),
                    &std::io::Error::from(std::io::ErrorKind::NotFound),
                )]);
            }
        }
    };
    let mut entries = Vec::new();
    for name in names.into_iter().filter(|name| valid_norma_module(name)) {
        let specifier = format!("norma:{name}");
        let module = match resolver.resolve(&specifier) {
            Ok(Some(module)) => module,
            Err(error) => {
                return Err(vec![library_resolve_diagnostic(
                    Path::new(&specifier),
                    error,
                )]);
            }
            Ok(None) => continue,
        };
        let source =
            match radix_program::stdlib_bundle::embedded_norma_module(&module.interface_path) {
                Some(module) => module.source.clone(),
                None => std::fs::read_to_string(&module.interface_path)
                    .map_err(|err| vec![Diagnostic::io_error(&module.interface_path, &err)])?,
            };
        // The leading program comment is the module header when there is no region doc.
        let body = radix::module::driver::split_frontmatter(&source)
            .map(|split| split.body)
            .unwrap_or(&source);
        let header = body
            .lines()
            .map(str::trim)
            .skip_while(|line| line.is_empty())
            .next()
            .and_then(|line| line.strip_prefix('#'))
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned);
        let summary = document_input_with_config(&module.interface_path, config)
            .ok()
            .and_then(|(files, _)| files.into_iter().next())
            .and_then(|file| file.module)
            .and_then(|module| module.doc)
            .map(|doc| first_sentence(&doc))
            .or(header);
        entries.push(NormaIndexEntry {
            name: specifier,
            summary,
        });
    }
    Ok(entries)
}

fn render_norma_index_json(entries: &[NormaIndexEntry]) -> Result<String, serde_json::Error> {
    let mut json = serde_json::to_string(
        &serde_json::json!({"schema_version": DOC_SCHEMA_VERSION, "modules": entries}),
    )?;
    json.push('\n');
    Ok(json)
}

fn render_norma_index(entries: &[NormaIndexEntry]) -> String {
    let mut output = String::new();
    for entry in entries {
        output.push_str(&entry.name);
        if let Some(summary) = &entry.summary {
            output.push_str(" — ");
            output.push_str(summary);
        }
        output.push('\n');
    }
    output
}

pub(crate) fn document_input_with_config(
    input: &Path,
    config: &radix::module::driver::Config,
) -> Result<(Vec<DocFile>, Vec<Diagnostic>), Vec<Diagnostic>> {
    let (input, display_override) =
        if radix_program::stdlib_bundle::embedded_norma_module(input).is_some() {
            (input.to_path_buf(), None)
        } else if input.exists() {
            (faber_cli::package::absolutize_path(input), None)
        } else if let Some(resolved) = resolve_norma_input(input, config) {
            match resolved {
                Ok((path, display)) => (path, Some(display)),
                Err(diagnostics) => return Err(diagnostics),
            }
        } else {
            let input = faber_cli::package::absolutize_path(input);
            return Err(vec![Diagnostic::io_error(
                &input,
                &std::io::Error::from(std::io::ErrorKind::NotFound),
            )]);
        };
    let is_package = input.is_dir() || input.file_name().is_some_and(|name| name == "faber.toml");
    let embedded = radix_program::stdlib_bundle::embedded_norma_module(&input).is_some();
    let spec = if embedded {
        None
    } else {
        Some(faber_cli::package::discover_package(&input))
    };
    let (spec, paths) = if is_package {
        let Some(spec) = spec else {
            return Err(Vec::new());
        };
        let spec = spec.map_err(|diagnostic| vec![*diagnostic])?;
        let mut paths =
            radix::program::source_files::package_source_files(&spec.source_root, false)?;
        paths.sort();
        (Some(spec), paths)
    } else {
        // A lone file still borrows its package's manifest (locale default,
        // bodyless library functions) when one is discoverable.
        (spec.and_then(Result::ok), vec![input.clone()])
    };
    let (manifest, manifest_policy) = match spec.as_ref().filter(|spec| spec.manifest_backed) {
        Some(spec) => {
            let manifest_path = spec.package_root.join("faber.toml");
            let manifest = radix::program::manifest::read_manifest(&manifest_path)
                .map_err(|diagnostic| vec![*diagnostic])?;
            let manifest_policy = radix::program::manifest::validate_diagnostics_table(
                &manifest.diagnostics,
                &manifest_path,
            )
            .map_err(|diagnostic| vec![*diagnostic])?;
            (Some(manifest), Some(manifest_policy))
        }
        None => (None, None),
    };
    let effective_policy = match manifest_policy {
        Some(manifest_policy) => manifest_policy.with_overrides(&config.diagnostic_policy),
        None => config.diagnostic_policy.clone(),
    };
    let display_root = if is_package {
        spec.as_ref().map(|spec| spec.package_root.clone())
    } else {
        None
    };

    let mut diagnostics = Vec::new();
    let mut files = Vec::new();
    // Keep one diagnostic collection across files so a later parse error cannot publish a
    // misleading partial package API. Successful extractions are discarded if any file fails.
    for path in &paths {
        let loaded = if let Some(module) = radix_program::stdlib_bundle::embedded_norma_module(path)
        {
            let pack = faber_cli::package::embedded_conversion_locale_pack("en")
                .map_err(|diagnostic| vec![*diagnostic])?;
            let embedded_config = config.clone().with_resolved_locale_pack(pack);
            radix_program::source_files::load_package_source_text(
                path,
                module.source.clone(),
                None,
                &embedded_config,
                faber_cli::package::load_locale_pack_for_input,
                &mut diagnostics,
            )
        } else {
            radix::program::source_files::load_package_source(
                path,
                manifest.as_ref(),
                config,
                faber_cli::package::load_locale_pack_for_input,
                &mut diagnostics,
            )
        };
        let Some(loaded) = loaded else { continue };
        let display = display_override.clone().unwrap_or_else(|| {
            display_root
                .as_deref()
                .and_then(|root| path.strip_prefix(root).ok())
                .unwrap_or(path)
                .display()
                .to_string()
        });
        let locale = loaded
            .locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str());
        let mut doc_file = document_program(
            &display,
            locale,
            &loaded.program,
            &loaded.interner,
            &loaded.body,
        );
        doc_file.explain_latex = extract_explain_latex(&loaded.raw_source);
        files.push(doc_file);
    }
    radix::module::apply_diagnostic_policy(&mut diagnostics, &effective_policy);
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    Ok((files, diagnostics))
}

/// Extract supported exported declarations from one parsed file without I/O or semantic analysis.
///
/// `program`, `interner`, and peeled `body` must belong to the same parse: spans index that body,
/// not frontmatter-inclusive source, and symbols must resolve in that interner. `path` is a display
/// label; `locale == None` means no reader pack was recorded. Unusable text ranges become empty
/// signatures rather than errors; this function is not a substitute for parser diagnostics.
/// An empty `items` vector can mean no exports or only unsupported exported statement kinds.
///
/// # Panics
///
/// Symbol resolution can panic if the caller supplies an interner missing a referenced symbol.
pub(crate) fn document_program(
    path: &str,
    locale: Option<&str>,
    program: &Program,
    interner: &Interner,
    body: &str,
) -> DocFile {
    let module = program.region.as_ref().map(|region| DocModule {
        name: interner.resolve(region.name.name).to_owned(),
        doc: doc_block(
            &region.leading_trivia,
            first_annotation_start(&region.annotations),
            interner,
        ),
        deprecated: extract_doc_deprecation(&region.annotations, interner),
    });
    let items = program
        .statements
        .iter()
        .filter_map(|stmt| document_stmt(stmt, interner, body))
        .collect();
    DocFile {
        path: path.to_owned(),
        locale: locale.map(str::to_owned),
        module,
        explain_latex: None,
        items,
    }
}

/// Extract the trimmed `+++ latex explain` section from raw `.fab` source, if present.
fn extract_explain_latex(raw_source: &str) -> Option<String> {
    let split = radix::module::driver::split_frontmatter(raw_source).ok()?;
    let explain = split.explain_section()?;
    let trimmed = explain.content.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Filter by the shared export helper before inspecting declaration kinds.
/// Conflicting visibility annotations are not validated here; semantic analysis owns that check.
///
/// Unsupported statement kinds return `None` even if annotated. Function bodies use parser spans;
/// type headers use the first following brace as a textual approximation, not another parse.
fn document_stmt(stmt: &Stmt, interner: &Interner, body: &str) -> Option<DocItem> {
    use radix::module::lexer::KeywordId;
    let visibility = match statement_export_tier(stmt, interner)? {
        VisibilityTier::Public => KeywordId::Publica.canonical_key(),
        VisibilityTier::Internal => KeywordId::Interna.canonical_key(),
        VisibilityTier::Private => return None,
    };
    let src = Source(body);
    let anchor = first_annotation_start(&stmt.annotations);
    let doc = doc_block(&stmt.leading_trivia, anchor, interner);
    let mut members = Vec::new();
    let (kind, name, header_end) = match &stmt.kind {
        StmtKind::Func(func) => (
            "function",
            interner.resolve(func.name.name).to_owned(),
            func.body
                .as_ref()
                .map_or(stmt.span.end, |block| block.span.start),
        ),
        StmtKind::Class(class) => {
            members = class_members(class, src, interner);
            (
                KeywordId::Genus.canonical_key(),
                interner.resolve(class.name.name).to_owned(),
                src.brace_after(class.name.span.end, stmt.span.end),
            )
        }
        StmtKind::Interface(interface) => {
            members = interface
                .methods
                .iter()
                .map(|method| {
                    DocMember::new(
                        "method",
                        interner.resolve(method.name.name),
                        KeywordId::Publica.canonical_key(),
                        &method.annotations,
                        &method.leading_trivia,
                        method.span,
                        src,
                        interner,
                    )
                })
                .collect();
            (
                "contract",
                interner.resolve(interface.name.name).to_owned(),
                src.brace_after(interface.name.span.end, stmt.span.end),
            )
        }
        StmtKind::Enum(decl) => {
            members = decl
                .members
                .iter()
                .map(|member| {
                    DocMember::new(
                        "member",
                        interner.resolve(member.name.name),
                        KeywordId::Publica.canonical_key(),
                        &member.annotations,
                        &member.leading_trivia,
                        member.span,
                        src,
                        interner,
                    )
                })
                .collect();
            (
                "enum",
                interner.resolve(decl.name.name).to_owned(),
                src.brace_after(decl.name.span.end, stmt.span.end),
            )
        }
        StmtKind::Union(decl) => {
            let fields = decl.shared_fields.iter().filter_map(|field| {
                let visibility = match member_visibility(&field.annotations, interner) {
                    MemberVisibility::Public => KeywordId::Publica.canonical_key(),
                    MemberVisibility::Internal => KeywordId::Interna.canonical_key(),
                    MemberVisibility::Private => return None,
                };
                Some(DocMember::new(
                    "field",
                    interner.resolve(field.field.name.name),
                    visibility,
                    &field.annotations,
                    &field.leading_trivia,
                    field.span,
                    src,
                    interner,
                ))
            });
            let variants = decl.variants.iter().map(|variant| {
                DocMember::new(
                    "variant",
                    interner.resolve(variant.name.name),
                    KeywordId::Publica.canonical_key(),
                    &variant.annotations,
                    &variant.leading_trivia,
                    variant.span,
                    src,
                    interner,
                )
            });
            members = fields.chain(variants).collect();
            (
                "union",
                interner.resolve(decl.name.name).to_owned(),
                src.brace_after(decl.name.span.end, stmt.span.end),
            )
        }
        StmtKind::TypeAlias(alias) => (
            "alias",
            interner.resolve(alias.name.name).to_owned(),
            stmt.span.end,
        ),
        StmtKind::Schema(schema) => (
            "schema",
            interner.resolve(schema.name.name).to_owned(),
            stmt.span.end,
        ),
        StmtKind::Space(space) => (
            "space",
            interner.resolve(space.name.name).to_owned(),
            stmt.span.end,
        ),
        StmtKind::Var(var) => {
            let name = match &var.binding {
                radix::module::syntax::BindingPattern::Ident(ident) => {
                    interner.resolve(ident.name).to_owned()
                }
                _ => src.collapsed(stmt.span.start, stmt.span.end),
            };
            ("value", name, stmt.span.end)
        }
        _ => return None,
    };
    let summary = doc.as_deref().map(first_sentence);
    let deprecated = extract_doc_deprecation(&stmt.annotations, interner);
    Some(DocItem {
        kind,
        name,
        visibility,
        annotations: src.annotations(&stmt.annotations),
        signature: src.collapsed(stmt.span.start, header_end),
        doc,
        summary,
        deprecated,
        members,
    })
}

/// Preserve class member order and visibility while cutting method signatures before their bodies.
fn class_members(
    class: &radix::module::syntax::ClassDecl,
    src: Source<'_>,
    interner: &Interner,
) -> Vec<DocMember> {
    use radix::module::lexer::KeywordId;
    class
        .members
        .iter()
        .filter_map(|member| {
            let visibility = match member_visibility(&member.annotations, interner) {
                MemberVisibility::Public => KeywordId::Publica.canonical_key(),
                MemberVisibility::Internal => KeywordId::Interna.canonical_key(),
                MemberVisibility::Private => return None,
            };
            let (kind, name, end) = match &member.kind {
                ClassMemberKind::Field(field) => ("field", field.name.name, member.span.end),
                ClassMemberKind::ConstSize { name, .. } => ("field", name.name, member.span.end),
                ClassMemberKind::Method(method) => (
                    "method",
                    method.name.name,
                    method
                        .body
                        .as_ref()
                        .map_or(member.span.end, |block| block.span.start),
                ),
            };
            Some(DocMember::new(
                kind,
                interner.resolve(name),
                visibility,
                &member.annotations,
                &member.leading_trivia,
                Span::new(member.span.start, end),
                src,
                interner,
            ))
        })
        .collect()
}

impl DocMember {
    /// Build a member view from coherent spans/trivia, separating annotations from signature text.
    #[allow(clippy::too_many_arguments)]
    fn new(
        kind: &'static str,
        name: &str,
        visibility: &'static str,
        annotations: &[Annotation],
        leading_trivia: &[Trivia],
        span: Span,
        src: Source<'_>,
        interner: &Interner,
    ) -> Self {
        // A member span may open at its first annotation; the signature
        // starts after the last one.
        let start = annotations
            .iter()
            .map(|annotation| annotation.span.end)
            .max()
            .map_or(span.start, |end| end.max(span.start));
        let doc = doc_block(
            leading_trivia,
            first_annotation_start(annotations),
            interner,
        );
        Self {
            kind,
            name: name.to_owned(),
            visibility,
            annotations: src.annotations(annotations),
            signature: src.collapsed(start, span.end),
            summary: doc.as_deref().map(first_sentence),
            doc,
            deprecated: extract_doc_deprecation(annotations, interner),
        }
    }
}

/// Find the doc anchor preceding all annotations; `None` leaves trivia anchored at the owner.
fn first_annotation_start(annotations: &[Annotation]) -> Option<u32> {
    annotations
        .iter()
        .map(|annotation| annotation.span.start)
        .min()
}

/// Recover the nearest attached block, or `None` when a blank line separates comments from owner.
///
/// Leading trivia holds every comment and newline token before the owner,
/// including the newline that ends the previous line and the newlines that
/// end annotation lines. Walking backward from the owner, a comment line
/// joins the doc while at most one newline separates it from what follows; a
/// second consecutive newline is a blank line and ends the block. Newlines
/// at or after `anchor` (the first annotation) end annotation lines and are
/// ignored.
fn doc_block(trivia: &[Trivia], anchor: Option<u32>, interner: &Interner) -> Option<String> {
    let mut lines = Vec::new();
    let mut newlines = 0usize;
    for item in trivia.iter().rev() {
        match item {
            Trivia::Newline(newline) => {
                if anchor.is_some_and(|anchor| newline.span.start >= anchor) {
                    continue;
                }
                newlines += 1;
                if newlines > 1 {
                    break;
                }
            }
            Trivia::CommentLine(comment) => {
                let text = interner.resolve(comment.text);
                lines.push(text.strip_prefix(' ').unwrap_or(text).trim_end().to_owned());
                newlines = 0;
            }
        }
    }
    if lines.is_empty() {
        return None;
    }
    lines.reverse();
    Some(lines.join("\n"))
}

/// The first sentence of a doc: text through the first `.` that ends a
/// word, or the first line when no sentence end is present.
fn first_sentence(doc: &str) -> String {
    let flat = doc.split_whitespace().collect::<Vec<_>>().join(" ");
    let bytes = flat.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b'.' && bytes.get(index + 1).is_none_or(|next| *next == b' ') {
            return flat[..=index].to_owned();
        }
    }
    doc.lines().next().unwrap_or_default().trim().to_owned()
}

/// Borrow the peeled body whose byte offsets appear in the parsed declarations.
///
/// Out-of-bounds, reversed, or non-UTF-8-boundary ranges yield empty text, not a slicing panic.
#[derive(Clone, Copy)]
struct Source<'a>(&'a str);

impl<'a> Source<'a> {
    /// Treat an unusable range as absent source text, allowing extraction from partial syntax.
    fn slice(self, start: u32, end: u32) -> &'a str {
        self.0.get(start as usize..end as usize).unwrap_or_default()
    }

    /// Join trimmed, nonempty source lines with spaces, omitting whole `#` comment lines.
    /// Interior whitespace and inline comments are not lexed or normalized here.
    fn collapsed(self, start: u32, end: u32) -> String {
        self.slice(start, end)
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Retain authored annotation order and spelling without reinterpreting their semantics.
    fn annotations(self, annotations: &[Annotation]) -> Vec<String> {
        annotations
            .iter()
            .map(|annotation| self.collapsed(annotation.span.start, annotation.span.end))
            .collect()
    }

    /// Find the first literal `{` in the bounded source range, or return `fallback`.
    /// This is a textual header boundary; braces inside other syntax are not distinguished.
    fn brace_after(self, from: u32, fallback: u32) -> u32 {
        self.slice(from, fallback)
            .find('{')
            .map_or(fallback, |offset| {
                u32::try_from(offset).map_or(fallback, |offset| from.saturating_add(offset))
            })
    }
}

/// Render files in caller order, with member signatures/docs indented under their type.
///
/// Returns empty text for an empty slice. Each file still gets a heading when it has no exports;
/// absent docs contribute no lines. This renderer does not print or escape source text.
pub(crate) fn render_text(files: &[DocFile]) -> String {
    let mut out = String::new();
    for (index, file) in files.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(&format!("== {} ==\n", file.path));
        if let Some(module) = &file.module {
            out.push_str(&format!("\n{}\n", module.name));
            push_deprecation(&mut out, module.deprecated.as_ref(), "    ");
            push_doc(&mut out, module.doc.as_deref(), "    ");
        }
        if let Some(latex) = file.explain_latex.as_deref() {
            let rendered = crate::explain_render::render_latex(latex);
            if !rendered.is_empty() {
                out.push('\n');
                push_doc(&mut out, Some(&rendered), "    ");
            }
        }
        for item in &file.items {
            out.push('\n');
            for annotation in &item.annotations {
                out.push_str(annotation);
                out.push('\n');
            }
            out.push_str(&item.signature);
            out.push('\n');
            push_deprecation(&mut out, item.deprecated.as_ref(), "    ");
            push_doc(&mut out, item.doc.as_deref(), "    ");
            for member in &item.members {
                for annotation in &member.annotations {
                    out.push_str(&format!("  {annotation}\n"));
                }
                out.push_str(&format!("  {}\n", member.signature));
                push_deprecation(&mut out, member.deprecated.as_ref(), "      ");
                push_doc(&mut out, member.doc.as_deref(), "      ");
            }
        }
    }
    out
}

/// Extract structured [`DocDeprecation`] from `@ faber deprecated`, if present and valid.
fn extract_doc_deprecation(
    annotations: &[Annotation],
    interner: &Interner,
) -> Option<DocDeprecation> {
    annotations.iter().find_map(|annotation| {
        if let AnnotationView::Valid(view) = deprecation_view_strict(annotation) {
            Some(DocDeprecation {
                since: view.since.map(|sym| interner.resolve(sym).to_owned()),
                note: view.note.map(|sym| interner.resolve(sym).to_owned()),
                replace: view.replace.map(|sym| interner.resolve(sym).to_owned()),
                retired: view.retired.map(|sym| interner.resolve(sym).to_owned()),
            })
        } else {
            None
        }
    })
}

/// Render a human-readable deprecation banner when `deprecated` is present.
fn push_deprecation(out: &mut String, deprecated: Option<&DocDeprecation>, indent: &str) {
    let Some(dep) = deprecated else {
        return;
    };
    out.push_str(indent);
    out.push_str("[deprecated");
    if let Some(since) = &dep.since {
        out.push_str(" since ");
        out.push_str(since);
    }
    let mut details = Vec::new();
    if let Some(note) = &dep.note {
        details.push(note.clone());
    }
    if let Some(replace) = &dep.replace {
        details.push(format!("replace with {replace}"));
    }
    if let Some(retired) = &dep.retired {
        details.push(format!("retired in {retired}"));
    }
    if !details.is_empty() {
        out.push_str(": ");
        out.push_str(&details.join("; "));
    }
    out.push_str("]\n");
}

/// Indent nonempty documentation lines while preserving paragraph breaks without trailing spaces.
fn push_doc(out: &mut String, doc: Option<&str>, indent: &str) {
    for line in doc.into_iter().flat_map(str::lines) {
        if line.is_empty() {
            out.push('\n');
        } else {
            out.push_str(indent);
            out.push_str(line);
            out.push('\n');
        }
    }
}

/// Serialize a schema-versioned compact JSON envelope, terminated by one newline.
///
/// An empty file slice is represented as an empty `files` array, not omitted output.
///
/// # Errors
///
/// Propagates `serde_json` serialization failures without printing.
pub(crate) fn render_json(files: &[DocFile]) -> Result<String, serde_json::Error> {
    let mut json = serde_json::to_string(&DocJson {
        schema_version: DOC_SCHEMA_VERSION,
        files,
    })?;
    json.push('\n');
    Ok(json)
}

/// Render documentation text for `faber mcp serve` without touching stdout/stderr.
///
/// Supports `norma`, `norma:<module>`, and workspace-confined `.fab` paths.
///
/// # Errors
///
/// Returns rendered diagnostic text when discovery, parsing, or module lookup fails.
pub(super) fn render_doc_for_mcp(
    input: &Path,
    config: &radix::module::driver::Config,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
) -> Result<String, String> {
    if is_norma_index(input) {
        let modules = norma_index(config)
            .map_err(|diags| render_mcp_diagnostics(&diags, diagnostics_pack))?;
        return Ok(render_norma_index(&modules));
    }
    let (files, _) = document_input_with_config(input, config)
        .map_err(|diags| render_mcp_diagnostics(&diags, diagnostics_pack))?;
    Ok(render_text(&files))
}

fn render_mcp_diagnostics(
    diagnostics: &[Diagnostic],
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
) -> String {
    diagnostics
        .iter()
        .map(|diag| radix::module::diagnostics::render_message_with_pack(diag, diagnostics_pack))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
#[path = "doc_test.rs"]
mod doc_test;

#[cfg(test)]
#[path = "doc_diagnostics_locale_test.rs"]
mod doc_diagnostics_locale_test;
