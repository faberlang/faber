//! Single-file program discovery and the CLI-to-module compilation boundary.
//!
//! Path-based entries pair caller-supplied raw source with its filesystem origin, resolve reader
//! policy, and discover imports before entering [`crate::driver::compile`] or
//! [`crate::driver::analyze_source`]. Discovery produces visibility surfaces, portable
//! `FileInterface` snapshots, default import names, package identities, and carried provider
//! analyses. The returned session shares the caller's memo cells but can have a module-specific
//! reader pack. Keep these inputs together: binding-keyed tables must agree with the default-name
//! rewrite, and each analyzed provider's HIR, types, symbols, and resolver belong to that provider.
//!
//! CLI helpers own stdin/file selection and reject package mode; package graphs and artifact
//! assembly belong to `radix-program`, and the `faber` product owns output writing and tool launch.
//! In-memory compilation uses an empty import contract even for a path-shaped diagnostic name; only
//! the explicitly named preparation/analysis helpers test whether such a name is a real file. The
//! module driver owns authoritative source diagnostics, semantic analysis, target qualification,
//! and emission. Syntax-built interfaces here are discovery inputs, not proof of successful
//! analysis or a complete account of every export: unsupported snapshots can be omitted.
//!
//! Preparation rejects an unresolvable declared consumer locale, an unparseable readable import, or
//! an unresolved provider-qualified import. Unresolved relative/template edges and any unreadable
//! resolved target install no surface. Provider discovery/analysis refusals travel as failure
//! markers, not consumer diagnostics; analyzed providers also retain diagnostics for emission to
//! gate. A failed consumer pre-parse supplies an empty contract so the driver can diagnose the
//! source itself; successful preparation does not certify valid source.
//!
//! Discovery reads sources, package manifests, and locale data and mutates session-scoped memos.
//! Import-target entries use the consumer's reader-pack ID plus raw/canonical path aliases;
//! namespace parses use the supplied pack ID plus a lexically normalized path. Provider analyses
//! instead use the effective provider pack ID, raw/peeled source form, and canonical path when
//! available. None of these keys hashes source text or all configuration: keep source, pack
//! contents, and other cache-affecting policy stable within a run, or start a fresh session.
//! A parsed import target is published before recursive provider analysis to break cycles, then
//! enriched with semantic facts; an in-progress clone need not contain provider carriage.
//!
//! This module writes no artifacts and launches no external processes. See `export_surface` for
//! visibility policy, `default_import` for binding rewrites, and `crate::file_interface` for the
//! portable schema consumed by semantic resolution. The driver and `crate::codegen` own the
//! analyzed-module handoff to HIR emission or validated MIR lowering.

use super::export_surface::{import_binding, program_declaration_surface, program_export_surface};
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceAliasExport, InterfaceAnnotationContract,
    InterfaceAnnotationContractField, InterfaceBodyChannel, InterfaceCallable, InterfaceCallableParam,
    InterfaceConstValue, InterfaceDeviceContract, InterfaceDeviceRole, InterfaceDeviceVisibility, InterfaceEnumVariant,
    InterfaceGenericParam, InterfaceGenericParamDefault, InterfaceIndexSnapshot, InterfaceLibraryIdentity,
    InterfaceMethodExport, InterfaceNominalExport, InterfaceNominalKind, InterfaceNominalType, InterfaceParam,
    InterfaceStructExport, InterfaceStructField, InterfaceTensorEdgePolicyRequirement, InterfaceTypeParamConstraint,
    InterfaceTypeSnapshot,
};
use crate::hir::HirItemKind;
use crate::semantic::numeric_width::BitsWidth;
use crate::semantic::passes::visibility_annotation::{VisibilityTier, member_visibility};
use crate::semantic::{ContractFieldType, InstansPrecision, NumericWidth, Primitive, SemanticParamMode, Type};
use crate::syntax::{
    Annotation, AnnotationFieldKey, AnnotationKind, AstParamMode, ClassDecl, ClassMemberKind, Program, ShapeExpr, Stmt,
    StmtKind, TypeExpr, TypeExprKind,
};
use handroll::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// One successfully parsed import target, shared through a session's memo aliases.
///
/// The name surfaces come from the same AST/interner as the interface. Semantic enrichment is
/// separate: a parsed target may still carry a failed provider analysis. Entries are cloned on
/// lookup; provider handles share their analyzed arenas rather than copying them.
#[derive(Clone)]
pub(crate) struct CachedImportTarget {
    /// Importable top-level names with public/internal tiers; no module-private names.
    exports: BTreeMap<String, VisibilityTier>,
    /// All named top-level declarations, including module-private names for visibility diagnostics.
    declarations: BTreeMap<String, VisibilityTier>,
    /// Portable declaration metadata, later enriched with folded constants and static defaults.
    interface: FileInterface,
    /// Path the target resolved to when this entry was filled. Retained so
    /// consumers can recompute the package seam relative to the *current*
    /// consumer without a fresh filesystem resolution, which would fail once
    /// the target has been deleted and change the contract across calls.
    target_path: PathBuf,
    /// The target's declared `regio` name, used as a path-inferred import's default binding.
    /// `None` means no region name was declared; the import keeps its spelling-derived binding.
    region_name: Option<String>,
    /// Provider analysis result for emission, including a failure marker when analysis fails.
    /// `None` means the parse entry was published before recursive analysis finished. A cyclic
    /// lookup can observe that state and omit the corresponding carried edge; back-patching the
    /// cache does not retroactively update contracts already constructed from a clone.
    provider_unit: Option<crate::driver::CarriedProviderUnit>,
}

/// Memoized parse outcome, including failures that must not become empty namespaces.
///
/// Reusing a failure avoids another target read/parse. Import-site facts are still recorded by
/// each consumer walk; this cache does not globally deduplicate diagnostics across consumers.
#[derive(Clone)]
pub(crate) enum CachedImportTargetEntry {
    /// A syntax-built surface, possibly awaiting or carrying failed provider analysis.
    Parsed(Box<CachedImportTarget>),
    /// Resolved, readable target whose source peeling, lexing, or parsing failed.
    Unparsable(PathBuf),
}

/// Outcome of resolution and parse-memo lookup before attaching a consumer's import site.
///
/// Resolution failures distinguish provider-qualified specifiers from other forms. Read failures
/// after successful resolution use `Unresolved` for every form, including provider imports.
enum ImportTargetLookup {
    /// Parsed surface, without any guarantee that the provider passed semantic analysis.
    Parsed(Box<CachedImportTarget>),
    /// Readable target rejected by source peeling, lexing, or parsing.
    Unparsable(PathBuf),
    /// A provider-qualified specifier that named no library module.
    UnresolvedProvider(Box<crate::import_resolve::ImportResolveError>),
    /// Resolution failed for a non-provider form, or the resolved file could not be read.
    Unresolved,
}

/// Driver-run import-target memo keyed by caller reader-pack ID and filesystem path.
///
/// `None` is the no-supplied-pack key, not the selected default pack's ID. Raw and canonical path
/// aliases can address the same target. The cell lives in the driver's private `SessionMemos`.
pub(crate) type ImportTargetCache = FxHashMap<(Option<String>, PathBuf), CachedImportTargetEntry>;

/// Whether any exported function has device metadata, regardless of its body channel. Used to
/// select interfaces for the consumer's `PackageImportIdentities::device_interfaces` map; a missing
/// body must remain visible so the provider route can reject it instead of losing the role.
fn interface_bears_device(interface: &FileInterface) -> bool {
    interface
        .exports
        .values()
        .any(|export| matches!(&export.kind, FileExportKind::Function(callable) if callable.device.is_some()))
}

/// Borrowed reader selection; `None` delegates selection to the receiving entry's locale policy.
type ReaderPackRef<'a> = Option<&'a crate::locale::LocalePack>;

/// Read the first CLI input, ignoring later elements; absent input or `-` reads UTF-8 stdin.
///
/// Returns diagnostic identity plus raw source, using `<stdin>` for the stream. I/O or invalid
/// UTF-8 returns `IO001` with a source-specific issue instead of terminating the process.
#[allow(clippy::result_large_err)]
fn read_input_source(input: &[String]) -> Result<(String, String), crate::Diagnostic> {
    if input.is_empty() || input[0] == "-" {
        let mut source = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut source).map_err(|err| {
            crate::Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::StdinReadFailed,
                format!("failed to read stdin: {err}"),
            )
            .with_phase(crate::diagnostics::DiagnosticPhase::Io)
        })?;
        return Ok(("<stdin>".to_owned(), source));
    }
    let path = PathBuf::from(&input[0]);
    let source = std::fs::read_to_string(&path).map_err(|err| {
        crate::Diagnostic::io_error(&path, &err).with_bridged_id(crate::diagnostics::DiagnosticId::SourceReadFailed)
    })?;
    Ok((input[0].clone(), source))
}

/// Report a tool-policy refusal with no output, keeping the issue stable for diagnostic consumers.
fn package_reject(message: &str, id: crate::diagnostics::DiagnosticId) -> crate::CompileResult {
    crate::CompileResult {
        output: None,
        diagnostics: vec![
            crate::Diagnostic::from_id_bridged_with_message(id, message.to_owned())
                .with_phase(crate::diagnostics::DiagnosticPhase::Tool),
        ],
    }
}

/// Detect package input by an existing directory or the exact filename `faber.toml`.
///
/// Directory detection queries the filesystem; the filename test does not require an existing
/// manifest or valid TOML. Filesystem metadata failures simply make the directory test false.
#[must_use]
pub fn should_treat_as_package(path: &Path) -> bool {
    path.is_dir() || path.file_name().and_then(|name| name.to_str()) == Some("faber.toml")
}

/// Select package mode when explicitly forced or detected by [`should_treat_as_package`].
///
/// This only selects policy; it neither loads a package nor establishes that one is valid.
#[must_use]
pub fn resolve_package_mode(path: &Path, force_package: bool) -> bool {
    force_package || should_treat_as_package(path)
}

/// Compile the first CLI input as an application with default reader and module-name policy.
///
/// Empty `input` or a first element of `-` reads stdin; later elements are ignored. Other inputs
/// use the filesystem discovery route. This is the default-policy wrapper around
/// [`compile_cli_input_with_locale_pack`], including its diagnostic and package-refusal behavior.
#[must_use]
pub fn compile_cli_input(input: &[String], package: bool, target: crate::codegen::Target) -> crate::CompileResult {
    compile_cli_input_with_locale_pack(
        input,
        package,
        target,
        None,
        crate::codegen::OutputMode::Application,
        None,
        None,
    )
}

/// Compile the first CLI input with a fallback reader pack and selected output mode.
///
/// Empty `input` or a first element of `-` reads stdin and compiles with an empty import contract.
/// Otherwise the first element is a path: its source is read and its imports are discovered. Later
/// elements are ignored. `package` forces package policy; directories and paths named `faber.toml`
/// also select it. Package input is refused, with no output and a `TOOL002` diagnostic.
///
/// `code_pack: None` leaves reader selection to source frontmatter and the driver's default;
/// `Some` supplies a fallback that frontmatter may override. `module_name: None` keeps the driver
/// default. `locale_base`, when present, supplies only the locale root and loader, not its other
/// configuration; an absent root there deliberately overrides development-root discovery.
///
/// Returns generated output and diagnostics without writing files or launching tools. Source read
/// failures return `IO001`; preparation, analysis, and emission errors return diagnostics with no
/// output. A successful path-based `HirFaber` result preserves an authored program body rather than
/// the driver's generated text; source-less input keeps generated text. In-memory/stdin compilation
/// uses the driver's output unchanged.
#[must_use]
pub fn compile_cli_input_with_locale_pack(
    input: &[String],
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    locale_base: Option<&crate::driver::Config>,
) -> crate::CompileResult {
    compile_cli_input_with_locale_pack_inner(
        input,
        package,
        target,
        code_pack,
        output_mode,
        module_name,
        false,
        locale_base,
        None,
    )
}

/// [`compile_cli_input_with_locale_pack`] with a fixed host worker count baked
/// into the emitted host targets (`python`, `c`, `swift`, `go`, `ts`).
///
/// Input selection, locale policy, and diagnostic behavior otherwise match the
/// base helper. The count travels on the driver config; targets without a
/// worker policy ignore it. Package inputs are still refused with `TOOL002`.
#[must_use]
pub fn compile_cli_input_with_host_workers(
    input: &[String],
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    locale_base: Option<&crate::driver::Config>,
    host_worker_count: crate::driver::HostWorkerCount,
) -> crate::CompileResult {
    compile_cli_input_with_locale_pack_inner(
        input,
        package,
        target,
        code_pack,
        output_mode,
        module_name,
        false,
        locale_base,
        Some(host_worker_count),
    )
}

/// Compile CLI input with a reader pack that overrides source frontmatter (`--locale` policy).
///
/// Input selection, configuration, effects, and diagnostic behavior otherwise match
/// [`compile_cli_input_with_locale_pack`]. `Some(code_pack)` is installed as an exact selection;
/// `None` installs no explicit override and retains normal source/default locale selection.
#[must_use]
pub fn compile_cli_input_with_locale_pack_explicit(
    input: &[String],
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    locale_base: Option<&crate::driver::Config>,
) -> crate::CompileResult {
    compile_cli_input_with_locale_pack_inner(
        input,
        package,
        target,
        code_pack,
        output_mode,
        module_name,
        true,
        locale_base,
        None,
    )
}

/// Product callback mapping discovered library package roots to opaque target bindings.
///
/// Roots are deduplicated and ordered; an empty set is valid and an empty returned map means no
/// bindings. The callback may borrow product state for `'a`; it is called synchronously and is
/// not retained by the prepared session. Manifest reading and validation belong to the caller.
/// There is no error channel: a caller collecting load diagnostics must suppress any resulting
/// output itself if those diagnostics make the binding map incomplete.
pub type LibraryBindingsResolver<'a> = &'a dyn Fn(&BTreeSet<PathBuf>) -> crate::driver::TargetBindings;

/// Compile a file after asking the product for bindings owned by its directly imported libraries.
///
/// Uses the input and fallback-locale policy of [`compile_cli_input_with_locale_pack`]. Stdin and
/// package inputs delegate there without invoking `library_bindings`. For a file, successful
/// contract discovery invokes the callback once, even for an empty root set, and installs its map
/// as `Config::target_bindings` before consumer compilation. The callback's own effects and error
/// handling follow [`LibraryBindingsResolver`]; preparation can analyze providers before it runs.
///
/// Read failures return `IO001`; preparation or driver failures return diagnostics with no output.
/// This file route returns the driver's output directly, without the path helper's `HirFaber`
/// source-body replacement. The compiler itself writes no output files and launches no tools.
#[must_use]
pub fn compile_cli_input_with_library_bindings(
    input: &[String],
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    library_bindings: LibraryBindingsResolver<'_>,
    locale_base: Option<&crate::driver::Config>,
) -> crate::CompileResult {
    let Some(first) = input.first().filter(|first| first.as_str() != "-") else {
        return compile_cli_input_with_locale_pack(
            input,
            package,
            target,
            code_pack,
            output_mode,
            module_name,
            locale_base,
        );
    };
    let path = PathBuf::from(first);
    if resolve_package_mode(&path, package) {
        return compile_cli_input_with_locale_pack(
            input,
            package,
            target,
            code_pack,
            output_mode,
            module_name,
            locale_base,
        );
    }
    let source = match read_input_source(input) {
        Ok((_name, source)) => source,
        Err(diagnostic) => return crate::CompileResult { output: None, diagnostics: vec![diagnostic] },
    };
    let session = crate::driver::Session::new(config_for_target(
        target,
        code_pack,
        output_mode,
        module_name,
        false,
        locale_base,
        None,
    ));
    match prepare_program_module_with_bindings(&path, &source, &session, Some(library_bindings), true) {
        Ok(prepared) => crate::driver::compile(
            &prepared.session,
            &path.display().to_string(),
            &source,
            crate::driver::ModuleCompileRequest {
                contract: prepared.contract,
                package_identities: prepared.package_identities,
                provider_units: prepared.provider_units,
            },
        ),
        Err(diagnostic) => crate::CompileResult { output: None, diagnostics: vec![*diagnostic] },
    }
}

/// Keep stdin policy separate from path discovery while preserving the explicit-reader flag.
fn compile_cli_input_with_locale_pack_inner(
    input: &[String],
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    explicit: bool,
    locale_base: Option<&crate::driver::Config>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> crate::CompileResult {
    if input.is_empty() || input[0] == "-" {
        if package {
            return package_reject(
                "package compilation requires a path input",
                crate::diagnostics::DiagnosticId::PackageRequiresPathInput,
            );
        }

        let (name, source) = match read_input_source(input) {
            Ok(read) => read,
            Err(diagnostic) => return crate::CompileResult { output: None, diagnostics: vec![diagnostic] },
        };
        return compile_cli_source_with_locale_pack_inner(
            &name,
            &source,
            target,
            code_pack,
            output_mode,
            module_name,
            explicit,
            locale_base,
            host_worker_count,
        );
    }

    let path = PathBuf::from(&input[0]);
    compile_cli_path_with_locale_pack_inner(
        &path,
        resolve_package_mode(&path, package),
        target,
        code_pack,
        output_mode,
        module_name,
        explicit,
        locale_base,
        host_worker_count,
    )
}

/// Compile a file as an application with default reader and module-name policy.
///
/// Delegates to [`compile_cli_path_with_locale_pack`], including package refusal, source reading,
/// import discovery, and diagnostic handling. A path of `-` is an ordinary filename here.
#[must_use]
pub fn compile_cli_path(path: &Path, package: bool, target: crate::codegen::Target) -> crate::CompileResult {
    compile_cli_path_with_locale_pack(path, package, target, None, crate::codegen::OutputMode::Application, None)
}

/// Read and compile a file with import discovery and an optional fallback reader pack.
///
/// `package`, a directory path, or the filename `faber.toml` returns `TOOL002` without reading
/// source. Otherwise reads UTF-8 source and resolves imports relative to `path`; `-` does not mean
/// stdin. `code_pack: None` uses frontmatter/default reader policy; `Some` is a fallback, not an
/// explicit override. `output_mode` selects the driver route and `module_name: None` keeps its
/// default. Locale lookup uses development-default configuration, with no product loader supplied.
///
/// Read failures return `IO001`; discovery or driver failures return diagnostics and no output. On
/// successful `HirFaber` compilation with authored source the returned code is the original
/// frontmatter-stripped body, not a reformatted body. Source-less IR retains the driver's
/// generated output. Other targets retain driver output. No output file is written and no
/// external tool is launched.
#[must_use]
pub fn compile_cli_path_with_locale_pack(
    path: &Path,
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
) -> crate::CompileResult {
    compile_cli_path_with_locale_pack_inner(
        path,
        package,
        target,
        code_pack,
        output_mode,
        module_name,
        false,
        None,
        None,
    )
}

/// [`compile_cli_path_with_locale_pack`] with a fixed host worker count baked
/// into the emitted host targets (`python`, `c`, `swift`, `go`, `ts`).
///
/// Input, locale, and diagnostic behavior otherwise match the base helper; the
/// count travels on the driver config and targets without a worker policy
/// ignore it. Package inputs are still refused with `TOOL002`.
#[must_use]
pub fn compile_cli_path_with_host_workers(
    path: &Path,
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    host_worker_count: crate::driver::HostWorkerCount,
) -> crate::CompileResult {
    compile_cli_path_with_locale_pack_inner(
        path,
        package,
        target,
        code_pack,
        output_mode,
        module_name,
        false,
        None,
        Some(host_worker_count),
    )
}

/// Reject package policy before I/O, then prepare a real file for the module driver.
fn compile_cli_path_with_locale_pack_inner(
    path: &Path,
    package: bool,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    explicit: bool,
    locale_base: Option<&crate::driver::Config>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> crate::CompileResult {
    if package || should_treat_as_package(path) {
        return package_reject(
            "package compilation is owned by the `faber` tool; rerun with `faber build` or `faber emit`",
            crate::diagnostics::DiagnosticId::PackageCompilationOwnedByFaber,
        );
    }

    let source = match std::fs::read_to_string(path) {
        Ok(source) => source,
        Err(err) => {
            return crate::CompileResult {
                output: None,
                diagnostics: vec![
                    crate::Diagnostic::io_error(path, &err)
                        .with_bridged_id(crate::diagnostics::DiagnosticId::SourceReadFailed),
                ],
            };
        }
    };
    let name = path.display().to_string();
    let session = crate::driver::Session::new(config_for_target(
        target,
        code_pack,
        output_mode,
        module_name,
        explicit,
        locale_base,
        host_worker_count,
    ));
    let mut result = compile_prepared_program_path(&session, path, &source);

    // Preserve authored text only after the normal driver has accepted it. This shortcut must
    // not turn a failed analysis or an unavailable target into a successful source echo.
    if target == crate::codegen::Target::HirFaber
        && result.success()
        && let Some(body) = peeled_source_body(&name, &source)
    {
        result.output = Some(crate::Output::Faber(crate::FaberOutput { code: body }));
    }

    result
}

/// Compile raw in-memory source as an application with default reader/module-name policy.
///
/// Delegates to [`compile_cli_source_with_locale_pack`]. `name` labels diagnostics only, even if
/// it names an existing file; this entry does not discover an import contract from the filesystem.
#[must_use]
pub fn compile_cli_source(name: &str, source: &str, target: crate::codegen::Target) -> crate::CompileResult {
    compile_cli_source_with_locale_pack(name, source, target, None, crate::codegen::OutputMode::Application, None)
}

/// Compile raw source without filesystem-based import discovery.
///
/// `name` is diagnostic identity only. Frontmatter can override `code_pack`; `None` delegates to
/// frontmatter and then the driver's default reader pack. `output_mode` and `module_name` select
/// driver output policy, with `None` preserving the default module name. Locale data can be read
/// using development-default configuration, but no source file is read for `name`.
///
/// Uses an empty module import contract and returns the driver's generated output unchanged.
/// Source preparation, analysis, or emission errors produce diagnostics with no output; warnings
/// can accompany success. No output files are written or external tools launched.
#[must_use]
pub fn compile_cli_source_with_locale_pack(
    name: &str,
    source: &str,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
) -> crate::CompileResult {
    compile_cli_source_with_locale_pack_inner(
        name,
        source,
        target,
        code_pack,
        output_mode,
        module_name,
        false,
        None,
        None,
    )
}

/// Enter `Compiler::compile_str` without inferring imports from the diagnostic name.
fn compile_cli_source_with_locale_pack_inner(
    name: &str,
    source: &str,
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    explicit: bool,
    locale_base: Option<&crate::driver::Config>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> crate::CompileResult {
    compiler_for_target(
        target,
        code_pack,
        output_mode,
        module_name,
        explicit,
        locale_base,
        host_worker_count,
    )
    .compile_str(name, source)
}

/// Give the in-memory route the same target and reader configuration as the path route.
fn compiler_for_target(
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    explicit: bool,
    locale_base: Option<&crate::driver::Config>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> crate::Compiler {
    crate::Compiler::new(config_for_target(
        target,
        code_pack,
        output_mode,
        module_name,
        explicit,
        locale_base,
        host_worker_count,
    ))
}

/// Build fresh CLI policy, copying only locale lookup sources from an optional product base.
///
/// The pack is cloned into the configuration; only a supplied pack plus `explicit` installs an
/// override. Other base settings, such as warning policy and import templates, are not inherited.
fn config_for_target(
    target: crate::codegen::Target,
    code_pack: ReaderPackRef<'_>,
    output_mode: crate::codegen::OutputMode,
    module_name: Option<&str>,
    explicit: bool,
    locale_base: Option<&crate::driver::Config>,
    host_worker_count: Option<crate::driver::HostWorkerCount>,
) -> crate::driver::Config {
    let mut config = crate::driver::Config::default()
        .with_target(target)
        .with_output_mode(output_mode);
    // The caller's locale base is the pack source a product tool installs
    // (faber's embedded reader packs): its root and loader serve the source's
    // declared frontmatter locale, so an installed binary with no workspace
    // `locale/` tree resolves `+++ locale = "…" +++` instead of failing
    // `no_root` or silently reading English. A base root of `None` models
    // exactly that binary, so it wins over dev-root discovery here.
    if let Some(base) = locale_base {
        config.locale_root.clone_from(&base.locale_root);
        config
            .locale_pack_loader
            .clone_from(&base.locale_pack_loader);
        config.library_home.clone_from(&base.library_home);
        config.library_home_managed = base.library_home_managed;
        config
            .norma_fallback_home
            .clone_from(&base.norma_fallback_home);
        config.diagnostic_policy.clone_from(&base.diagnostic_policy);
        config.device_mode = base.device_mode;
        config.deny_kernel_tiers = base.deny_kernel_tiers;
        config.deterministic_kernels = base.deterministic_kernels;
    }
    let config = match module_name {
        Some(name) => config.with_module_name(Some(name.to_owned())),
        None => config,
    };
    // A fixed count bakes into the emitted host targets; the config default
    // stands whenever the caller passes none.
    let config = match host_worker_count {
        Some(count) => config.with_host_worker_count(count),
        None => config,
    };
    match code_pack {
        Some(pack) if explicit => config.with_resolved_locale_pack(pack.clone()),
        Some(pack) => config.with_locale_pack(pack.clone()),
        None => config,
    }
}

/// Discovery result before diagnostic gating and conversion to the driver's import contract.
///
/// Namespace maps use the effective consumer binding (or the path spelling for selective imports).
/// Transitive nominal dependencies can add file interfaces without adding namespace exports.
/// Empty collections mean no facts were discovered, not that the source passed analysis.
#[doc(hidden)]
#[derive(Debug, Default, PartialEq)]
pub struct ImportContract {
    /// Importable names per binding, with their visibility tier. `@ interna`
    /// names stay in this surface (tier preserved — the seam check decides
    /// cross-package importability); unmarked and `@ privata` declarations
    /// are absent.
    pub namespace_exports: BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    /// Per-binding seam from `import_resolve::same_package`; true permits package-internal names.
    pub namespace_seams: BTreeMap<String, bool>,
    /// All target top-level names including module-private, keyed by binding.
    pub namespace_declarations: BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    /// Portable declaration snapshots for direct imports and their nominal dependencies.
    /// Absence can mean unresolved input or an unsupported snapshot, not an empty valid module.
    pub file_interfaces: BTreeMap<String, FileInterface>,
    /// Deduplicated roots of directly resolved colon-form imports. These supply library-owned
    /// reader fragments and, when requested by the product, target-binding maps.
    pub library_package_roots: BTreeSet<PathBuf>,
    /// Provider results for direct edges, keyed by import spelling for emission, not resolution.
    /// Extract before consuming this value with `into_module_contract`, which discards carriage.
    pub provider_units: crate::driver::ProviderUnitView,
    /// Readable imports that failed source peeling, lexing, or parsing, in consumer source order.
    /// No surface is installed for the failed edge; preparation returns the first such fact as
    /// `IMP001` rather than allowing it to become an interfaceless namespace.
    pub import_site_failures: Vec<ImportSiteFailure>,
    /// Provider-qualified resolution failures in source order. Preparation reports the first as
    /// `PKG001`, after giving parse-failed imports priority; unreadable resolved files are absent.
    pub import_resolve_failures: Vec<ImportResolveFailure>,
    /// Import path spelling → target `regio` name for default-named imports
    /// whose target declares one. Every binding-keyed map above is keyed by
    /// the declared name; the driver rewrites its own parse to match.
    pub default_import_names: BTreeMap<String, String>,
    /// Resolved provider file paths keyed by both effective binding name and
    /// authored import path spelling (used by IDE cross-file navigation).
    pub resolved_import_paths: BTreeMap<String, PathBuf>,
}

/// One parse-failed import target, recorded at the consumer's import site.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportSiteFailure {
    /// Import binding the consumer declared (`import from … math`).
    pub binding: String,
    /// Import path spelling as written by the consumer.
    pub import_path: String,
    /// Resolved target path that failed to parse.
    pub target_path: PathBuf,
}

/// One provider-qualified import that failed during library-module resolution.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportResolveFailure {
    /// Effective consumer binding retained with the failed edge.
    pub binding: String,
    /// Full specifier as written at the import site.
    pub import_path: String,
    /// Provider segment extracted from the specifier.
    pub provider: String,
    /// Resolver's human-readable explanation, used in the diagnostic message.
    pub(crate) message: String,
    /// Stable resolver issue retained as the diagnostic's `cause_issue` argument.
    pub(crate) cause_issue: &'static str,
}

/// Render a parse-failed import as `IMP001` on the consumer's file, not the target's parse span.
///
/// Target parsing is a discovery probe that discards detailed diagnostics. The stable issue and
/// binding/path arguments preserve the actionable import site through the driver's diagnostic API.
fn import_site_parse_failure_diagnostic(consumer: &Path, failure: &ImportSiteFailure) -> crate::Diagnostic {
    crate::Diagnostic::from_id_bridged_with_message(
        crate::diagnostics::DiagnosticId::ImportedLibraryParseFailure,
        format!(
            "imported library `{}` from `{}` did not parse: {}",
            failure.binding,
            failure.import_path,
            failure.target_path.display()
        ),
    )
    .with_phase(crate::diagnostics::DiagnosticPhase::Parse)
    .with_arg("binding", failure.binding.as_str())
    .with_arg("import_path", failure.import_path.as_str())
    .with_file(consumer.display().to_string())
}

/// Render a provider resolution failure as `PKG001`, retaining its structured underlying issue.
fn import_resolve_failure_diagnostic(consumer: &Path, failure: &ImportResolveFailure) -> crate::Diagnostic {
    if failure.cause_issue == "import_resolve_norma_math_retired" {
        return norma_math_retired_diagnostic(consumer);
    }
    crate::Diagnostic::from_id_bridged_with_message(
        crate::diagnostics::DiagnosticId::UnknownLibraryModule,
        format!(
            "unknown library module `{}` for provider `{}`: {}",
            failure.import_path, failure.provider, failure.message
        ),
    )
    .with_phase(crate::diagnostics::DiagnosticPhase::Analysis)
    .with_file(consumer.display().to_string())
    .with_arg("specifier", failure.import_path.clone())
    .with_arg("provider", failure.provider.clone())
    .with_arg("cause_issue", failure.cause_issue)
}

/// Diagnose the retired Norma math module consistently in file and package imports.
#[must_use]
pub fn norma_math_retired_diagnostic(consumer: &Path) -> crate::Diagnostic {
    crate::Diagnostic::from_id_bridged_with_message(
        crate::diagnostics::DiagnosticId::NormaMathRetired,
        "`norma:math` has been retired; use built-in float methods such as `x.sin()` and the `π` literal",
    )
    .with_phase(crate::diagnostics::DiagnosticPhase::Analysis)
    .with_file(consumer.display().to_string())
}

impl ImportContract {
    /// Move only resolver-facing tables into the driver. Callers must gate failures and extract
    /// provider carriage first; library roots and discovery-only facts are discarded here.
    fn into_module_contract(self) -> crate::driver::ModuleImportContract {
        crate::driver::ModuleImportContract {
            namespace_exports: self.namespace_exports,
            file_interfaces: self.file_interfaces,
            namespace_seams: self.namespace_seams,
            namespace_declarations: self.namespace_declarations,
            default_import_names: self.default_import_names,
            // Bare-file discovery builds no test-section units; the package
            // loader is the only self_test_import supplier.
            self_test_import: None,
            is_test_section: false,
        }
    }
}

/// Discover a filesystem-backed module's imports, then analyze and emit its supplied source.
///
/// `source` is raw text, including any frontmatter; `path` anchors import/package lookup and
/// diagnostic identity. The root source is not read again or checked against the file on disk.
/// Use a session whose target, reader sources, and import policy match the requested compilation.
/// Discovery may read imported files/manifests and populate the session's shared memos.
///
/// On successful preparation, forwards the prepared session, contract, package identities, and
/// provider analyses to [`crate::driver::compile`]. Preparation failure returns one diagnostic and
/// no output; driver errors likewise refuse output. Success does not write artifacts or launch
/// tools. This entry does not apply the CLI path helper's package rejection or source-body echo.
#[must_use]
pub fn compile_prepared_program_path(
    session: &crate::driver::Session,
    path: &Path,
    source: &str,
) -> crate::CompileResult {
    match prepare_program_module(path, source, session) {
        Ok(prepared) => crate::driver::compile(
            &prepared.session,
            &path.display().to_string(),
            source,
            crate::driver::ModuleCompileRequest {
                contract: prepared.contract,
                package_identities: prepared.package_identities,
                provider_units: prepared.provider_units,
            },
        ),
        Err(diagnostic) => crate::CompileResult { output: None, diagnostics: vec![*diagnostic] },
    }
}

/// Coherent discovery inputs for analyzing or compiling one module with the driver.
///
/// Construct with [`prepare_program_module`] or [`prepare_program_module_for_name`] and pass the
/// fields with that same source and diagnostic origin. The carrier is not an analyzed module:
/// preparation can succeed with an empty contract after the consumer fails its discovery parse.
/// The fields are public, so callers assembling this type themselves must preserve their agreement.
pub struct PreparedProgramModule {
    /// Module-specific reader/binding configuration sharing the originating session's memo cells.
    /// Any selected reader pack is installed explicitly so driver lexing uses the discovered
    /// surface; if no pack was selected, the driver retains its normal reader-selection policy.
    pub session: crate::driver::Session,
    /// Binding-keyed visibility and portable type facts, including default import-name rewrites.
    pub contract: crate::driver::ModuleImportContract,
    /// Path-derived package-local identities for relative namespace imports. `None` means no
    /// nonempty import map was retained, or discovery could not derive identities; it is not an
    /// error flag.
    pub package_identities: Option<crate::driver::PackageImportIdentities>,
    /// Provider analysis results keyed by the consumer's import-path spelling, not binding name. An
    /// entry may be a failure marker; an empty view means no carried edges. Analysis helpers attach
    /// this view to their result, while compilation forwards it in
    /// [`crate::driver::ModuleCompileRequest`]. Recursive lookups can omit an edge still in
    /// progress.
    pub provider_units: crate::driver::ProviderUnitView,
    /// Deduplicated roots of directly resolved library packages (such as `native/norma`),
    /// used to merge target-locale `[[library_members]]` fragments during conversion/re-emission.
    pub library_package_roots: BTreeSet<PathBuf>,
}

/// Discover a module's import context using a filesystem origin and caller-supplied raw source.
///
/// `path` anchors relative imports, package lookup, and diagnostics; this function neither reads
/// the root source nor requires it to match a file on disk. `source` must include frontmatter if
/// its reader declaration is to participate. Authored source normally constructs an AST with its
/// interner, then discards both after producing portable interfaces and binding-keyed facts.
/// Source-less IR and provably import-free dual caches bypass source import discovery; the driver
/// still validates and admits them using the returned session.
///
/// Resolves the reader policy, discovers imports, merges library reader fragments, rewrites default
/// names for identity collection, and returns a rewrapped session sharing the caller's memos.
/// May read imported sources, manifests, and locale files and analyze providers. This program-layer
/// discovery must precede module analysis; the module driver does not call it implicitly.
///
/// A successful result is context, not proof of valid source: consumer peel/lex/parse failures
/// leave an empty import contract for the authoritative driver pass to diagnose. Provider semantic
/// failures are retained as carriage markers, not returned here.
///
/// # Errors
///
/// Returns `LOCALE003` for an invalid/unloadable declared consumer locale unless the session has an
/// explicit reader override, or `LOCALE001` when library reader fragments cannot merge. Returns
/// `IMP001` for the first readable import that fails its discovery parse, otherwise `PKG001` for
/// the first unresolved provider-qualified import. Unresolved relative/template edges and any
/// unreadable resolved targets install no surface. No code is emitted and no artifacts are written.
pub fn prepare_program_module(
    path: &Path,
    source: &str,
    session: &crate::driver::Session,
) -> Result<PreparedProgramModule, Box<crate::Diagnostic>> {
    prepare_program_module_with_bindings(path, source, session, None, true)
}

/// Prepare context and optionally replace target bindings with the product callback's map.
///
/// Provider analysis happens during discovery, before binding installation. Library reader
/// fragments are merged before import failures are gated; package identities are collected only
/// after default names have been rewritten to agree with the driver's binding-keyed contract.
fn prepare_program_module_with_bindings(
    path: &Path,
    source: &str,
    session: &crate::driver::Session,
    library_bindings: Option<LibraryBindingsResolver<'_>>,
    #[cfg_attr(not(feature = "hir-fhir"), allow(unused_variables))] allow_cache: bool,
) -> Result<PreparedProgramModule, Box<crate::Diagnostic>> {
    #[cfg(feature = "hir-fhir")]
    if let Ok(peeled) = crate::driver::peel_raw_source(&path.display().to_string(), source)
        && !peeled.has_program
        && !peeled.ir_sections().is_empty()
    {
        // A source-less document has no source imports to discover. The driver
        // validates its payload, reader policy and target admission; parsing the
        // empty body here would neither discover carried providers nor validate IR.
        // An IR-only unit still has the same declared-reader and product binding
        // policy as a source unit; only import discovery is unnecessary.
        let pack = if session.config.locale_pack_explicit {
            session.config.locale_pack.clone()
        } else {
            frontmatter_locale_pack_from_frontmatter(&session.config, peeled.frontmatter.as_ref())?
                .or_else(|| session.config.locale_pack.clone())
        };
        let mut config = session.config.clone();
        if let Some(pack) = pack {
            config = config.with_resolved_locale_pack(pack);
        }
        let roots = BTreeSet::new();
        if let Some(resolve) = library_bindings {
            config = config.with_target_bindings(resolve(&roots));
        } else {
            for (route, symbols) in load_library_annotation_bindings_for_config(&config, &roots, None) {
                config
                    .lint_annotation_bindings
                    .entry(route)
                    .or_default()
                    .extend(symbols);
            }
        }
        return Ok(PreparedProgramModule {
            session: session.re_wrap(config),
            contract: crate::driver::ModuleImportContract::default(),
            package_identities: None,
            provider_units: crate::driver::ProviderUnitView::default(),
            library_package_roots: BTreeSet::new(),
        });
    }
    #[cfg(feature = "hir-fhir")]
    if allow_cache
        && library_bindings.is_none()
        && let Some(prepared) = try_prepare_portable_dual(path, source, session)
    {
        return Ok(prepared);
    }
    let templates = session.config.import_path_templates.as_ref();
    let mut pack = if session.config.locale_pack_explicit {
        session.config.locale_pack.clone()
    } else {
        // A declared-but-unresolvable frontmatter locale fails closed here:
        // falling back to the session pack would install it as an explicit
        // override and the driver would never report the malformed
        // declaration — the source silently compiled as English.
        frontmatter_locale_pack_from_source(&session.config, &path.display().to_string(), source)?
            .or_else(|| session.config.locale_pack.clone())
    };
    let mut parsed = parse_program_for_namespace_exports_with_config(
        &path.display().to_string(),
        source,
        pack.as_ref(),
        &session.config,
    );
    let import = parsed
        .as_ref()
        .map_or_else(ImportContract::default, |(program, interner)| {
            import_contract_for_parsed_file(session, path, program, interner, pack.as_ref(), templates)
        });
    if let Some(pack) = pack.as_mut() {
        crate::locale::merge_library_locale_packs(pack, &import.library_package_roots).map_err(|err| {
            Box::new(
                crate::Diagnostic::from_id_bridged_with_message(
                    crate::diagnostics::DiagnosticId::LibraryLocalePackLoadFailed,
                    format!(
                        "failed to load library locale pack: {}",
                        crate::locale::format_locale_pack_load_error(&err)
                    ),
                )
                .with_phase(crate::diagnostics::DiagnosticPhase::Lex)
                .with_file(path.display().to_string()),
            )
        })?;
    }
    // A readable but malformed target must not become an interfaceless namespace. Prefer the
    // first parse failure over any provider resolution failure, even if it appears later in source.
    if let Some(failure) = import.import_site_failures.first() {
        return Err(Box::new(import_site_parse_failure_diagnostic(path, failure)));
    }
    if let Some(failure) = import.import_resolve_failures.first() {
        return Err(Box::new(import_resolve_failure_diagnostic(path, failure)));
    }
    let mut config = session.config.clone();
    if let Some(pack) = pack.as_ref() {
        config = config.with_resolved_locale_pack(pack.clone());
    }
    if let Some(resolve) = library_bindings {
        config = config.with_target_bindings(resolve(&import.library_package_roots));
    } else {
        for (route, symbols) in
            load_library_annotation_bindings_for_config(&config, &import.library_package_roots, None)
        {
            config
                .lint_annotation_bindings
                .entry(route)
                .or_default()
                .extend(symbols);
        }
    }
    // Package identities key by binding: rewrite default-named imports to
    // their targets' declared names first, as the driver will.
    if let Some((program, interner)) = parsed.as_mut() {
        super::default_import::apply_default_import_names(program, interner, &import.default_import_names);
    }
    let provider_units = import.provider_units.clone();
    let library_package_roots = import.library_package_roots.clone();
    Ok(PreparedProgramModule {
        // Per-module re-wrap of the caller's session: the prepared module's
        // session carries the resolved pack config but shares memo identity
        // with the driver run, so target parses performed during contract
        // discovery serve the analysis that follows.
        session: session.re_wrap(config),
        contract: import.into_module_contract(),
        package_identities: parsed.as_ref().and_then(|(program, interner)| {
            package_identity_facts_for_parsed_file(session, path, program, interner, pack.as_ref(), templates)
                .filter(|facts| !facts.imports.is_empty())
        }),
        provider_units,
        library_package_roots,
    })
}

/// Resolve direct imports declared in a dual document's cached HIR without
/// parsing the consumer body, returning a prepared module only when the
/// freshness stamp matches the current resolved interfaces.
#[cfg(feature = "hir-fhir")]
fn try_prepare_portable_dual(
    path: &Path,
    source: &str,
    session: &crate::driver::Session,
) -> Option<PreparedProgramModule> {
    let name = path.display().to_string();
    let peeled = crate::driver::peel_raw_source(&name, source).ok()?;
    let (stamp, unit) = crate::driver::decode_dual_header_for_preparation(session, &peeled)?;
    let templates = session.config.import_path_templates.as_ref();
    let resolved_pack = session.config.locale_pack.as_ref();
    let pack_key = resolved_pack.map(|pack| pack.metadata.id.clone());
    let mut contract = ImportContract::default();
    for item in &unit.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            return None;
        }
        let import_path = unit.interner.resolve(import.path);
        if !import_contract_path_allowed(import_path, templates) {
            return None;
        }
        let target = cached_import_target(session, path, import_path, pack_key.as_ref(), resolved_pack, templates);
        let ImportTargetLookup::Parsed(target) = target else {
            return None;
        };
        if import_path.contains(':') {
            return None;
        }
        let bindings: Vec<String> = if import.selective {
            vec![import_path.to_owned()]
        } else {
            if import.items.is_empty() {
                return None;
            }
            import
                .items
                .iter()
                .map(|item| {
                    unit.interner
                        .resolve(item.alias.unwrap_or(item.name))
                        .to_owned()
                })
                .collect()
        };
        let seam = crate::import_resolve::same_package(session, path, &target.target_path);
        for binding in bindings {
            contract
                .namespace_exports
                .insert(binding.clone(), target.exports.clone());
            contract
                .namespace_declarations
                .insert(binding.clone(), target.declarations.clone());
            contract
                .file_interfaces
                .insert(binding.clone(), target.interface.clone());
            contract.namespace_seams.insert(binding, seam);
        }
        if let Some(provider_unit) = target.provider_unit.clone() {
            contract.provider_units.insert(import_path, provider_unit);
        }
    }
    if unit
        .resolver
        .deprecated_io_console(&unit.interner)
        .is_some()
    {
        install_deprecated_console(session, path, resolved_pack, templates, &mut contract);
        if !contract.import_resolve_failures.is_empty() {
            return None;
        }
    }
    let provider_units = contract.provider_units.clone();
    let library_package_roots = contract.library_package_roots.clone();
    let module_contract = contract.into_module_contract();
    if !crate::driver::portable_hir_freshness_matches(&stamp, peeled.body, &unit.hir, &unit.interner, &module_contract)
    {
        return None;
    }
    Some(PreparedProgramModule {
        session: session.re_wrap(session.config.clone()),
        contract: module_contract,
        package_identities: None,
        provider_units,
        library_package_roots,
    })
}

/// Prepare filesystem context only when `name` identifies an existing file.
///
/// An existing file delegates to [`prepare_program_module`] with the supplied raw `source`; its
/// contents are not reread. Other names, directories, and metadata failures return a rewrapped
/// session with unchanged configuration and no package identities. The name test performs
/// filesystem I/O; unlike in-memory compilation, this entry deliberately makes a path-shaped
/// diagnostic name opt into discovery when the file exists. Authored-import discovery stays
/// file-backed, but the hidden deprecated-I/O console edge is installed for an in-memory name
/// too when the parsed source requires it and the provider resolves: deprecated output forms
/// lower through that compiler-only module, so without the edge the same source would format
/// from a real file yet fail analysis from memory.
///
/// # Errors
///
/// For an existing file, returns the locale/import preparation diagnostics documented by
/// [`prepare_program_module`]. Non-file names return no preparation error; source validity remains
/// the responsibility of the subsequent driver analysis.
pub fn prepare_program_module_for_name(
    name: &str,
    source: &str,
    session: &crate::driver::Session,
) -> Result<PreparedProgramModule, Box<crate::Diagnostic>> {
    let path = Path::new(name);
    if path.is_file() {
        prepare_program_module(path, source, session)
    } else {
        // Best-effort hidden-console install: any parse or resolution failure
        // keeps the empty contract below, leaving the source to the driver
        // exactly as before this edge existed.
        let mut contract = ImportContract::default();
        let pack = if session.config.locale_pack_explicit {
            session.config.locale_pack.clone()
        } else {
            frontmatter_locale_pack_from_source(&session.config, name, source)
                .ok()
                .flatten()
                .or_else(|| session.config.locale_pack.clone())
        };
        if let Some((program, interner)) =
            parse_program_for_namespace_exports_with_config(name, source, pack.as_ref(), &session.config)
            && crate::semantic::deprecated_io::required(&program, &interner).is_some()
        {
            install_deprecated_console(
                session,
                path,
                pack.as_ref(),
                session.config.import_path_templates.as_ref(),
                &mut contract,
            );
            if !contract.import_resolve_failures.is_empty() {
                contract = ImportContract::default();
            }
        }
        let provider_units = contract.provider_units.clone();
        let library_package_roots = contract.library_package_roots.clone();
        Ok(PreparedProgramModule {
            // Re-wrap, not a fresh run: in-memory names keep the driver's
            // memo identity even without a contract walk.
            session: session.re_wrap(session.config.clone()),
            contract: contract.into_module_contract(),
            package_identities: None,
            provider_units,
            library_package_roots,
        })
    }
}

/// Discover imports and analyze supplied raw source relative to a filesystem path, without
/// emission.
///
/// Uses [`prepare_program_module`] and then [`crate::driver::analyze_source`]. `path` is the origin
/// for discovery and diagnostics, not a request to reread the root file. The returned analyzed
/// module owns coherent HIR, type/symbol arenas, and driver side tables, with the discovered
/// provider view attached. This helper discards preparation's package identities rather than
/// attaching them to the analysis; callers needing those facts must arrange their own driver
/// integration.
///
/// May read imports/manifests/locale data and populate shared session memos. It emits no target
/// code, writes no artifacts, and launches no tools.
///
/// # Errors
///
/// Returns a one-element diagnostic vector on preparation failure, or the driver's analysis
/// diagnostics on source/semantic/admission failure. A failed provider can remain in carriage on
/// a successful consumer analysis; success is not a promise of eventual backend support. Inspect
/// retained diagnostics as well: the driver can append errors after its semantic success check.
pub fn analyze_prepared_program_path(
    session: &crate::driver::Session,
    path: &Path,
    source: &str,
) -> Result<crate::driver::AnalyzedModule, Vec<crate::Diagnostic>> {
    let prepared = prepare_program_module(path, source, session).map_err(|diagnostic| vec![*diagnostic])?;
    let PreparedProgramModule {
        session: analysis_session,
        contract,
        package_identities: _,
        provider_units,
        library_package_roots: _,
    } = prepared;
    let mut unit = crate::driver::analyze_source(
        &analysis_session,
        &path.display().to_string(),
        source,
        crate::driver::AnalyzeRequest { cli_program: None, contract },
    )?;
    // Carry the analyzed provider units on the analyzed output: backend
    // emission maps over the view instead of re-entering the front half from
    // disk. Preserve carried providers already loaded from an IR-only artifact.
    if !provider_units.is_empty() || unit.provider_units.is_empty() {
        unit.provider_units = provider_units;
    }
    Ok(unit)
}

/// Analyze authored source after discovering its actual imports, ignoring any cached HIR.
///
/// Reader selection, edition, import discovery and provider carriage match the ordinary
/// path; neither discovery nor the driver may select a dual cache. An IR-only input is
/// rejected because it has no authored program.
///
/// # Errors
/// Returns preparation or forced-source diagnostics; no output is emitted.
pub fn analyze_prepared_program_path_forced_source(
    session: &crate::driver::Session,
    path: &Path,
    source: &str,
) -> Result<crate::driver::AnalyzedModule, Vec<crate::Diagnostic>> {
    let prepared = prepare_program_module_with_bindings(path, source, session, None, false)
        .map_err(|diagnostic| vec![*diagnostic])?;
    let PreparedProgramModule {
        session: analysis_session,
        contract,
        package_identities: _,
        provider_units,
        library_package_roots: _,
    } = prepared;
    let mut unit = crate::driver::analyze_source_forced(
        &analysis_session,
        &path.display().to_string(),
        source,
        crate::driver::AnalyzeRequest { cli_program: None, contract },
    )?;
    unit.provider_units = provider_units;
    Ok(unit)
}

/// Analyze raw source, discovering imports only when its diagnostic name is an existing file.
///
/// Combines [`prepare_program_module_for_name`] with [`crate::driver::analyze_source`] and attaches
/// provider carriage to the analyzed result. Non-file names keep an empty contract even when
/// `source` contains imports. Existing-file names anchor discovery but do not reread root text.
/// Like [`analyze_prepared_program_path`], this drops preparation's package identity field.
///
/// Filesystem/locale reads and memo effects follow preparation; no target emission, artifact
/// writing, or external tool execution occurs.
///
/// # Errors
///
/// Returns preparation failure as a one-element diagnostic vector, otherwise the driver's analysis
/// diagnostics. Successful analysis can still carry failed provider results for emission to reject,
/// and retained driver diagnostics must be inspected as on [`analyze_prepared_program_path`].
pub fn analyze_prepared_program_name(
    session: &crate::driver::Session,
    name: &str,
    source: &str,
) -> Result<crate::driver::AnalyzedModule, Vec<crate::Diagnostic>> {
    let prepared = prepare_program_module_for_name(name, source, session).map_err(|diagnostic| vec![*diagnostic])?;
    let PreparedProgramModule {
        session: analysis_session,
        contract,
        package_identities: _,
        provider_units,
        library_package_roots: _,
    } = prepared;
    let mut unit = crate::driver::analyze_source(
        &analysis_session,
        name,
        source,
        crate::driver::AnalyzeRequest { cli_program: None, contract },
    )?;
    // Carry the analyzed provider units on the analyzed output, mirroring
    // `analyze_prepared_program_path`. Preserve carried providers already loaded
    // from an IR-only artifact.
    if !provider_units.is_empty() || unit.provider_units.is_empty() {
        unit.provider_units = provider_units;
    }
    Ok(unit)
}

/// Force authored-source analysis with the same name-based discovery policy as
/// [`analyze_prepared_program_name`]. Existing files discover imports; in-memory
/// names retain the caller's session and an empty import contract.
///
/// # Errors
/// Returns preparation or forced-source diagnostics, including for IR-only input.
pub fn analyze_prepared_program_name_forced_source(
    session: &crate::driver::Session,
    name: &str,
    source: &str,
) -> Result<crate::driver::AnalyzedModule, Vec<crate::Diagnostic>> {
    let path = Path::new(name);
    if path.is_file() {
        analyze_prepared_program_path_forced_source(session, path, source)
    } else {
        crate::driver::analyze_source_forced(session, name, source, crate::driver::AnalyzeRequest::default())
    }
}

/// Analyze `source` using the shared preparation path and return both the
/// analyzed unit and the resolved direct-import contract used for portable
/// HIR freshness stamps.
#[doc(hidden)]
pub fn analyze_prepared_program_with_contract(
    session: &crate::driver::Session,
    name: &str,
    source: &str,
    force_source: bool,
) -> Result<(crate::driver::AnalyzedModule, crate::driver::ModuleImportContract), Vec<crate::Diagnostic>> {
    let path = Path::new(name);
    if path.is_file() {
        let prepared = if force_source {
            prepare_program_module_with_bindings(path, source, session, None, false)
        } else {
            prepare_program_module(path, source, session)
        }
        .map_err(|diagnostic| vec![*diagnostic])?;
        let PreparedProgramModule {
            session: analysis_session,
            contract,
            package_identities: _,
            provider_units,
            library_package_roots: _,
        } = prepared;
        let contract_for_digest = contract.clone();
        let request = crate::driver::AnalyzeRequest { cli_program: None, contract };
        let display_name = path.display().to_string();
        let mut unit = if force_source {
            crate::driver::analyze_source_forced(&analysis_session, &display_name, source, request)?
        } else {
            crate::driver::analyze_source(&analysis_session, &display_name, source, request)?
        };
        if !provider_units.is_empty() || unit.provider_units.is_empty() {
            unit.provider_units = provider_units;
        }
        Ok((unit, contract_for_digest))
    } else {
        let contract = crate::driver::ModuleImportContract::default();
        let request = crate::driver::AnalyzeRequest { cli_program: None, contract: contract.clone() };
        let unit = if force_source {
            crate::driver::analyze_source_forced(session, name, source, request)?
        } else {
            crate::driver::analyze_source(session, name, source, request)?
        };
        Ok((unit, contract))
    }
}

/// Resolve, parse, snapshot, and analyze an import target through a shared session memo.
///
/// Callers must apply the appropriate path-policy guard before this helper. `pack_key` namespaces
/// the memo by the original consumer's reader selection. `code_pack` supplies this edge's fallback;
/// the transitive walk can change that fallback while retaining the original key. The target's
/// frontmatter/package locale can override it in turn. Reuse is keyed by ID, not pack contents.
///
/// Relative `./` imports first probe the joined spelling with a `.fab` extension, without I/O.
/// Other cache hits require resolution first. A miss also checks a canonical-path alias before
/// reading, and caches both parse success and parse failure under raw/canonical keys. Filesystem
/// and reader inputs are treated as stable within the run; the relative fast path can serve an
/// entry after deletion, but this is not a general filesystem snapshot.
///
/// A readable target rejected by source peeling, lexing, or parsing returns `Unparsable`, retaining
/// only the path so the caller can diagnose its own import site. Provider resolution failures
/// return their structured error; other resolution failures and all read failures are `Unresolved`.
/// Successful parsing publishes a provisional surface before provider analysis, then back-patches
/// semantic metadata and carriage. Recursive lookups can observe the provisional entry.
fn cached_import_target(
    session: &crate::driver::Session,
    from_file: &Path,
    import_path: &str,
    pack_key: Option<&String>,
    code_pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
) -> ImportTargetLookup {
    /// Preserve the memo's parsed/failure distinction; a missing entry must continue resolution.
    /// Owned clones keep any cache borrow from surviving into recursive discovery.
    fn serve(entry: Option<CachedImportTargetEntry>) -> Option<ImportTargetLookup> {
        entry.map(|entry| match entry {
            CachedImportTargetEntry::Parsed(target) => ImportTargetLookup::Parsed(target),
            CachedImportTargetEntry::Unparsable(target_path) => ImportTargetLookup::Unparsable(target_path),
        })
    }

    if import_path.starts_with("./") {
        // Fast path: derive the would-be resolved target without touching the
        // filesystem, so a session-cached target is served after deletion.
        let Some(parent) = from_file.parent() else {
            return ImportTargetLookup::Unresolved;
        };
        let candidate = parent.join(import_path);
        let probe_key = (pack_key.cloned(), lexical_normalized_path(&candidate.with_extension("fab")));
        if let Some(lookup) = serve(
            session
                .memos
                .import_targets
                .borrow()
                .get(&probe_key)
                .cloned(),
        ) {
            return lookup;
        }
    }
    let target_path = match resolve_namespace_import(session, from_file, import_path, templates) {
        Ok(target_path) => target_path,
        Err(error) => {
            return if provider_segments(import_path).is_some() {
                ImportTargetLookup::UnresolvedProvider(Box::new(error))
            } else {
                ImportTargetLookup::Unresolved
            };
        }
    };
    let raw_key = (pack_key.cloned(), lexical_normalized_path(&target_path));
    if let Some(lookup) = serve(session.memos.import_targets.borrow().get(&raw_key).cloned()) {
        return lookup;
    }
    let canonical_key = std::fs::canonicalize(&target_path)
        .ok()
        .map(|canonical| (pack_key.cloned(), canonical));
    if let Some(key) = &canonical_key
        && let Some(lookup) = serve(session.memos.import_targets.borrow().get(key).cloned())
    {
        return lookup;
    }
    let target_source = if let Some(overlay) = session.config.overlay_source_for(&target_path) {
        overlay.to_owned()
    } else if let Ok(disk_source) = std::fs::read_to_string(&target_path) {
        disk_source
    } else {
        return ImportTargetLookup::Unresolved;
    };
    let target_pack = import_target_locale_pack(session, &target_path, &target_source, code_pack);
    let Some(parsed_target) = namespace_parse_for_file(session, &target_path, &target_source, target_pack.as_ref())
    else {
        // Cache the failure under the same aliases as success. Later consumers must still name
        // their own import site, but need not reread the malformed target to establish the failure.
        {
            let mut cache = session.memos.import_targets.borrow_mut();
            let entry = CachedImportTargetEntry::Unparsable(target_path.clone());
            cache.insert(raw_key, entry.clone());
            if let Some(key) = canonical_key {
                cache.insert(key, entry);
            }
        }
        return ImportTargetLookup::Unparsable(target_path);
    };
    let target_program = &parsed_target.program;
    let target_interner = &parsed_target.interner;
    let exports = program_export_surface(target_program, target_interner);
    let declarations = program_declaration_surface(target_program, target_interner);
    let module_identity = import_target_identity(import_path, None);
    let package_origin = if module_identity.is_none() {
        package_origin_for_path(session, &target_path)
    } else {
        None
    };
    let effective_identity = module_identity
        .as_ref()
        .or_else(|| package_origin.as_ref().map(|(identity, _)| identity));
    let provider_relative_base = module_identity
        .as_ref()
        .map(|identity| relative_base_path_for_module(&target_path, identity));
    let relative_base_path = provider_relative_base.as_deref().or_else(|| {
        package_origin
            .as_ref()
            .map(|(_, parent_path)| parent_path.as_slice())
    });
    let mut interface = file_interface_for_program_with_origin(
        target_program,
        target_interner,
        effective_identity,
        relative_base_path,
        session.config.preserve_imported_param_access_markers,
        target_pack.as_ref(),
    );
    if interface.identity.is_none() {
        interface.source_alias_key = Some(
            canonical_key
                .as_ref()
                .map_or_else(|| raw_key.1.clone(), |(_, path)| path.clone()),
        );
    }
    let region_name = super::default_import::program_region_name(target_program, target_interner);
    let cached = CachedImportTarget {
        exports,
        declarations,
        interface,
        target_path: target_path.clone(),
        region_name,
        provider_unit: None,
    };
    {
        let mut cache = session.memos.import_targets.borrow_mut();
        let entry = CachedImportTargetEntry::Parsed(Box::new(cached.clone()));
        cache.insert(raw_key.clone(), entry.clone());
        if let Some(key) = canonical_key.clone() {
            cache.insert(key, entry);
        }
    }
    // Analyze the target under the contract codegen needs and carry the unit
    // on this memo entry: emission maps over carried units instead of
    // re-entering the front half from disk at every codegen call.
    // The parse entry above is inserted first because the analysis re-enters
    // contract discovery for the target's own imports — a provider import
    // cycle must hit the memo instead of recursing.
    let provider_unit = provider_unit_for_target(session, &target_path, &target_source);
    // The AST-built interface carries constant types only; folded values
    // come from the analyzed provider unit, so a consumer's `=` initializer
    // folds `module.NAME` from this run's source, never a stale one.
    let mut interface = cached.interface.clone();
    if let Some(unit) = provider_unit.lock_unit() {
        apply_tensor_edge_policy_requirements(&mut interface, &unit);
        apply_checked_space_exports(&mut interface, &unit, target_program, target_interner);
    }
    let const_values = provider_const_values(&provider_unit);
    apply_const_values(&mut interface, &const_values);
    // The AST-built class fields carry no initializer; the analyzed provider
    // unit supplies the static-field defaults a consumer's `module.Tab.Z`
    // read inlines.
    apply_static_field_defaults(&mut interface, &provider_unit);
    apply_field_walk_templates(&mut interface, &provider_unit);
    apply_air_callables(&mut interface, &provider_unit);
    // Attest source bodies only from the analyzed provider on this resolved edge.
    // Attach after enriching the interface: the evidence matches its exact callable rows.
    if let Some(unit) = provider_unit.lock_unit()
        && !unit.diagnostics.iter().any(crate::Diagnostic::is_error)
    {
        interface.device_source_bodies = crate::file_interface::DeviceSourceBodies::from_producer(
            &interface,
            &unit.hir,
            &unit.types,
            &unit.resolver,
            &unit.interner,
            &unit.kernel_eligibility,
        );
    }
    {
        let mut cache = session.memos.import_targets.borrow_mut();
        for key in std::iter::once(raw_key).chain(canonical_key) {
            if let Some(CachedImportTargetEntry::Parsed(entry)) = cache.get_mut(&key) {
                entry.provider_unit = Some(provider_unit.clone());
                entry.interface = interface.clone();
            }
        }
    }
    ImportTargetLookup::Parsed(Box::new(CachedImportTarget {
        provider_unit: Some(provider_unit),
        interface,
        ..cached
    }))
}

/// Add checked space contracts from the same provider analysis used for this import edge.
fn apply_checked_space_exports(
    interface: &mut FileInterface,
    unit: &crate::driver::ProviderUnit,
    program: &Program,
    interner: &crate::lexer::Interner,
) {
    use crate::file_interface::{InterfaceSpaceAxis, InterfaceSpaceExport, InterfaceSpaceMethod};
    use crate::semantic::file_interface::{
        snapshot_interface_generic_params_with_identity, snapshot_space_domain_with_identity,
    };
    if unit.diagnostics.iter().any(crate::Diagnostic::is_error) {
        return;
    }
    let allowed: BTreeSet<_> = program
        .statements
        .iter()
        .filter_map(|stmt| {
            let StmtKind::Space(space) = &stmt.kind else {
                return None;
            };
            (!crate::semantic::passes::visibility_annotation::has_private_visibility_annotation(stmt, interner))
                .then(|| interner.resolve(space.name.name).to_owned())
        })
        .collect();
    let family_spaces = super::interface_snapshot::family_surface_ids(&unit.hir);
    for item in &unit.hir.items {
        let HirItemKind::Space(space) = &item.kind else {
            continue;
        };
        if family_spaces.contains(&item.def_id)
            && unit.types.space_family(item.def_id).is_none()
            && unit.types.space_binder(item.def_id).is_none()
        {
            continue;
        }
        let name = unit.interner.resolve(space.name).to_owned();
        if !allowed.contains(&name) {
            continue;
        }
        let domain = unit.types.space_domain(item.def_id).and_then(|spec| {
            snapshot_space_domain_with_identity(
                spec,
                &unit.types,
                &unit.interner,
                &unit.resolver,
                interface.identity.as_ref(),
            )
            .ok()
        });
        let mapping = unit.types.space_mapping(item.def_id).and_then(|spec| {
            let snapshot = |reference| {
                crate::file_interface::snapshot_space_ref(
                    reference,
                    &unit.types,
                    &unit.interner,
                    Some(&unit.resolver),
                    interface.identity.as_ref(),
                )
            };
            Some(crate::file_interface::InterfaceSpaceMapping {
                type_param_names: spec
                    .type_param_names
                    .iter()
                    .map(|name| unit.interner.resolve(*name).to_owned())
                    .collect(),
                domain: snapshot(&spec.domain).ok()?,
                codomain: snapshot(&spec.codomain).ok()?,
                alias: spec.alias.as_ref().map(snapshot).transpose().ok()?,
            })
        });
        let relation = unit
            .types
            .space_relation(item.def_id)
            .and_then(|reference| {
                crate::file_interface::snapshot_space_ref(
                    reference,
                    &unit.types,
                    &unit.interner,
                    Some(&unit.resolver),
                    interface.identity.as_ref(),
                )
                .ok()
            });
        let family = unit.types.space_family(item.def_id).and_then(|spec| {
            crate::file_interface::snapshot_space_family_with_identity(
                spec,
                &unit.types,
                &unit.interner,
                &unit.resolver,
                interface.identity.as_ref(),
            )
            .ok()
        });
        let binder = unit.types.space_binder(item.def_id).and_then(|spec| {
            crate::file_interface::snapshot_space_binder_with_identity(
                spec,
                &unit.types,
                &unit.interner,
                &unit.resolver,
                interface.identity.as_ref(),
            )
            .ok()
        });
        if domain.is_none() && mapping.is_none() && relation.is_none() && family.is_none() && binder.is_none() {
            continue;
        }
        let descriptors = unit
            .resolver
            .generic_param_descriptors(item.def_id)
            .map(<[_]>::to_vec)
            .unwrap_or_else(|| crate::hir::HirTypeParam::descriptors(&space.type_params));
        let Ok(params) = snapshot_interface_generic_params_with_identity(
            &descriptors,
            &unit.types,
            &unit.interner,
            &unit.resolver,
            interface.identity.as_ref(),
        ) else {
            continue;
        };
        let axes = domain
            .iter()
            .flat_map(|domain| domain.axes.iter())
            .filter(|axis| {
                space
                    .axes
                    .iter()
                    .any(|a| unit.interner.resolve(a.name) == axis.name)
            })
            .map(|axis| InterfaceSpaceAxis { name: axis.name.clone(), ty: axis.ty.clone() })
            .collect();
        let methods = domain
            .iter()
            .flat_map(|domain| domain.methods.iter())
            .filter(|method| {
                space
                    .methods
                    .iter()
                    .any(|m| unit.interner.resolve(m.name) == method.name)
            })
            .map(|method| InterfaceSpaceMethod { name: method.name.clone(), ret: method.return_ty.clone() })
            .collect();
        let space_param_defs: Vec<radix_types::DefId> = space.type_params.iter().map(|param| param.def_id).collect();
        let value_params = space
            .value_params
            .iter()
            .filter_map(|param| {
                let ty = crate::file_interface::snapshot_interface_type_with_params(
                    param.ty,
                    &unit.types,
                    &unit.interner,
                    &unit.resolver,
                    interface.identity.as_ref(),
                    &space_param_defs,
                )
                .ok()?;
                let used = unit
                    .types
                    .space_family(item.def_id)
                    .and_then(|spec| {
                        spec.value_params
                            .iter()
                            .find(|vp| vp.def_id == param.def_id)
                    })
                    .is_some_and(|vp| vp.used);
                Some(crate::file_interface::InterfaceSpaceValueParam {
                    name: unit.interner.resolve(param.name).to_owned(),
                    ty,
                    used,
                })
            })
            .collect();
        interface.insert(FileExport {
            name: name.clone(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name,
                params,
                witness_kinds: space.witness_kinds.clone(),
                value_params,
                axes,
                methods,
                is_derived: space.derived.is_some(),
                mapping,
                relation,
                domain,
                family,
                binder,
            }),
        });
    }
}

/// Collect representable folded module constants by declaration name from provider-owned arenas.
///
/// A failed provider or an unsnapshotable expression contributes no value. Visibility is not
/// filtered here; `apply_const_values` updates only constants already present in the interface.
fn provider_const_values(provider: &crate::driver::CarriedProviderUnit) -> Vec<(String, InterfaceConstValue)> {
    let Some(unit) = provider.lock_unit() else {
        return Vec::new();
    };
    unit.hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Constant(konst) = &item.kind else {
                return None;
            };
            let value = crate::semantic::passes::statics::export_value(
                &konst.value,
                konst.ty.or(konst.value.ty),
                &unit.types,
                &unit.interner,
            )?;
            Some((unit.interner.resolve(konst.name).to_owned(), value))
        })
        .collect()
}

/// Enrich matching constant exports without creating exports or changing their declared types.
/// Values absent from the supplied list leave their existing slots unchanged.
fn apply_const_values(interface: &mut FileInterface, values: &[(String, InterfaceConstValue)]) {
    for (name, value) in values {
        if let Some(FileExport { kind: FileExportKind::Const(_, slot), .. }) = interface.exports.get_mut(name) {
            *slot = Some(value.clone());
        }
    }
}

/// Snapshot analyzed static-field initializers into matching syntax-built class fields.
///
/// Only static fields with an initializer are considered, using the provider's type/interner/
/// resolver context and the interface's identity. Snapshot failure clears that field's default to
/// `None`; a failed provider leaves the interface untouched. An AST-only field starts without a
/// portable default, so consumers must not invent a value when no snapshot is available.
fn apply_static_field_defaults(interface: &mut FileInterface, provider: &crate::driver::CarriedProviderUnit) {
    let Some(unit) = provider.lock_unit() else {
        return;
    };
    for item in &unit.hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let name = unit.interner.resolve(strukt.name).to_owned();
        let Some(FileExport { kind: FileExportKind::Struct(export), .. }) = interface.exports.get_mut(&name) else {
            continue;
        };
        for field in &strukt.fields {
            if !field.is_static() {
                continue;
            }
            let Some(init) = &field.init else {
                continue;
            };
            let field_name = unit.interner.resolve(field.name).to_owned();
            if let Some(interface_field) = export.fields.iter_mut().find(|f| f.name == field_name) {
                interface_field.default = crate::file_interface::InterfaceFieldDefault::snapshot(
                    init,
                    &unit.types,
                    &unit.interner,
                    &unit.resolver,
                    interface.identity.as_ref(),
                )
                .ok();
            }
        }
    }
}

/// Snapshot analyzed `field_walk_template` functions into the provider's file interface.
fn apply_field_walk_templates(interface: &mut FileInterface, provider: &crate::driver::CarriedProviderUnit) {
    let Some(unit) = provider.lock_unit() else {
        return;
    };
    for item in &unit.hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if !func.field_walk_template {
            continue;
        }
        let name = unit.interner.resolve(func.name).to_owned();
        if !interface.exports.contains_key(&name) {
            continue;
        }
        let template = crate::file_interface::InterfaceFieldWalkTemplate::snapshot(
            func,
            &item.annotations,
            &unit.types,
            &unit.interner,
            &unit.resolver,
            interface.identity.as_ref(),
        )
        .ok();
        interface.field_walk_templates.insert(name, template);
    }
}

/// Record exported functions assigned to `RadixLane::Air` from the analyzed provider unit.
fn apply_air_callables(interface: &mut FileInterface, provider: &crate::driver::CarriedProviderUnit) {
    let Some(unit) = provider.lock_unit() else {
        return;
    };
    for item in &unit.hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if !hir_annotations_mark_air_lane(&item.annotations, &unit.interner) {
            continue;
        }
        let name = unit.interner.resolve(func.name).to_owned();
        if interface.exports.contains_key(&name) {
            interface.air_callables.insert(name);
        }
    }
}

/// Whether lowered HIR annotations explicitly assign a function to the `"air"` radix lane.
fn hir_annotations_mark_air_lane(annotations: &[crate::hir::HirAnnotation], interner: &crate::lexer::Interner) -> bool {
    annotations.iter().any(|annotation| {
        interner.resolve(annotation.family) == "radix"
            && annotation.fields.iter().any(|field| {
                interner.resolve(field.name) == "lane"
                    && matches!(
                        &field.value,
                        crate::hir::HirAnnotationValue::String(sym)
                            | crate::hir::HirAnnotationValue::Symbol(sym)
                            if interner.resolve(*sym) == "air"
                    )
            })
    })
}

/// Whether statement annotations explicitly assign a function to the `"air"` radix lane.
fn func_annotations_mark_air_lane(annotations: &[Annotation], interner: &crate::lexer::Interner) -> bool {
    annotations.iter().any(|annotation| match &annotation.kind {
        AnnotationKind::RadixLane(lane) => interner.resolve(lane.lane) == "air",
        AnnotationKind::Braced(braced) => crate::syntax::braced_radix_lane_view(braced, interner)
            .is_some_and(|view| interner.resolve(view.lane) == "air"),
        AnnotationKind::Statement(stmt) => {
            crate::syntax::radix_lane_from_stmt(stmt, interner).is_some_and(|view| interner.resolve(view.lane) == "air")
        }
        _ => false,
    })
}

/// Read the first `@ shader_contract "<role>"` role string from a function's syntax annotations.
///
/// Unknown or malformed annotation shapes contribute nothing; semantic analysis owns rejection of
/// unknown role spellings on the defining unit.
fn shader_contract_role_from_annotations(
    annotations: &[Annotation],
    interner: &crate::lexer::Interner,
) -> Option<String> {
    annotations
        .iter()
        .find_map(|annotation| match &annotation.kind {
            AnnotationKind::Statement(stmt) if stmt.family == Some(crate::syntax::AnnotationFamily::ShaderContract) => {
                match stmt.args.first().map(|token| &token.kind) {
                    Some(crate::lexer::TokenKind::String(symbol)) => Some(interner.resolve(*symbol).to_owned()),
                    _ => None,
                }
            }
            _ => None,
        })
}

/// Enrich function exports with analyzed tensor edge-policy requirements, or remove unsafe exports.
///
/// The syntax surface must exist before recursive analysis, so the provider's semantic table is
/// consulted afterward. Aliases are peeled to require a callable-owned type parameter as the
/// portable policy witness; the element type must also snapshot with the provider's own resolver.
/// If any requirement is unrepresentable, remove the whole function export rather than advertise
/// it without an obligation. Functions absent from the requirement table are left unchanged.
fn apply_tensor_edge_policy_requirements(interface: &mut FileInterface, provider: &crate::driver::ProviderUnit) {
    let mut rejected_exports = Vec::new();
    for item in &provider.hir.items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let name = provider.interner.resolve(function.name).to_owned();
        let Some(requirements) = provider
            .tensor_edge_policies
            .function_requirements
            .get(&item.def_id)
        else {
            continue;
        };
        let Some(FileExport { kind: FileExportKind::Function(callable), .. }) = interface.exports.get_mut(&name) else {
            continue;
        };

        let portable = requirements
            .iter()
            .map(|requirement| {
                let mut policy_type = requirement.policy_type;
                while let Type::Alias(_, inner) = provider.types.get(policy_type) {
                    policy_type = *inner;
                }
                let Type::Param(policy_param) = provider.types.get(policy_type) else {
                    return None;
                };
                let policy_param = provider.interner.resolve(*policy_param).to_owned();
                if !callable
                    .type_params
                    .iter()
                    .any(|param| param.kind == crate::syntax::GenericParamKind::Type && param.name == policy_param)
                {
                    return None;
                }
                let element_type = crate::file_interface::snapshot_interface_type_with_resolver(
                    requirement.element_type,
                    &provider.types,
                    &provider.interner,
                    &provider.resolver,
                )
                .ok()?;
                Some(InterfaceTensorEdgePolicyRequirement { policy_param, element_type, rank: requirement.rank })
            })
            .collect::<Option<Vec<_>>>();
        if let Some(portable) = portable {
            callable.tensor_edge_policy_requirements = portable;
        } else {
            // A generic policy requirement without a portable type witness
            // must not cross the package boundary as an apparently ordinary
            // callable. The consumer then fails closed at import resolution.
            rejected_exports.push(name);
        }
    }
    for name in rejected_exports {
        interface.exports.remove(&name);
    }
}

/// Analyze a provider with emission policy and retain its arenas and nested import results.
///
/// `target_source` is caller-supplied raw text; `target_path` anchors diagnostics, imports, and
/// package reader selection without rereading the root source. Derives configuration from
/// `session`, allows bodyless functions, clears its explicit-reader flag, and uses any resolvable
/// package locale as a fallback. The provider's own frontmatter can therefore select its reader
/// surface rather than inheriting a consumer's explicit override. Other target and analysis policy
/// remains inherited. Imported sources, manifests, and locale data may be read through shared
/// session memos.
///
/// Returns [`crate::driver::CarriedProviderUnit::Unit`] on successful contract discovery and driver
/// analysis, retaining HIR, types, interner, resolver, tensor/shape facts, diagnostics, and nested
/// carriage together. Shared ownership permits consumers to reuse those arenas for emission. This
/// is a reduced emission carrier, not a complete analyzed-module/application view for arbitrary
/// MIR lowering. Retained diagnostics still require emission-time gating, including errors the
/// driver can append after semantic success.
///
/// The run-scoped memo distinguishes effective reader-pack ID, raw-versus-peeled source form, and
/// canonical path (lexically normalized spelling if canonicalization fails). Clones share analyzed
/// arenas; failures are memoized too. The key omits source contents and other analysis policy,
/// including target and import templates. Callers must keep those inputs compatible within a run
/// and start a fresh session when they change; re-wrapping a session does not invalidate results.
///
/// Discovery or analysis failure returns [`crate::driver::CarriedProviderUnit::Failed`] with a
/// summary message, not consumer diagnostics or a partial analyzed unit. Consumers must refuse
/// emission when they need that failed provider rather than retrying analysis from disk. No target
/// code is emitted, artifacts written, or external processes launched. The package-analysis route
/// uses this same entry to preserve the provider configuration contract.
#[must_use]
pub fn provider_unit_for_target(
    session: &crate::driver::Session,
    target_path: &Path,
    target_source: &str,
) -> crate::driver::CarriedProviderUnit {
    provider_unit_for_target_with_form(session, target_path, target_source, ProviderSourceForm::Raw)
}

/// Analyze an interface body already peeled from its raw source file.
///
/// `target_path` still anchors diagnostics, imports, and package-reader lookup, but `target_source`
/// must contain only the body. With no frontmatter left to select a reader, the provider's package
/// fallback or calling session supplies it. Source handling, effects, retained diagnostics, and
/// failure markers otherwise follow [`provider_unit_for_target`]. Diagnostic locations refer to
/// this supplied body; the removed frontmatter offset is not reconstructed.
///
/// Raw and peeled calls use disjoint memo entries even at the same path with the same reader pack.
/// The source-form tag does not alter the analysis pipeline; it prevents a peeled result from
/// being substituted for a raw-source result. Keep source contents and other cache-affecting policy
/// stable within the shared session as required by [`provider_unit_for_target`].
#[must_use]
pub fn provider_unit_for_peeled_target(
    session: &crate::driver::Session,
    target_path: &Path,
    target_source: &str,
) -> crate::driver::CarriedProviderUnit {
    provider_unit_for_target_with_form(session, target_path, target_source, ProviderSourceForm::Peeled)
}

/// Provenance discriminator in the provider-analysis memo, not a request to transform source.
///
/// Both forms enter the same preparation/analysis path. Separating them prevents package-loaded
/// interface bodies from reusing raw-file results whose reader selection and locations can differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ProviderSourceForm {
    /// Caller supplies the whole file, including any reader-declaring frontmatter.
    Raw,
    /// Caller already removed frontmatter; no original-prefix offset accompanies the body.
    Peeled,
}

/// Select the provider reader identity before memo lookup, then cache either analysis outcome.
///
/// Reader probing deliberately discards locale errors: on a miss, full preparation diagnoses an
/// invalid declaration and converts it to a failure marker. No source read validates a cache hit;
/// the caller supplies source and must preserve the run's snapshot. The provider memo is filled
/// only after analysis returns; recursive cycle breaking belongs to the provisional import-target
/// surface in `cached_import_target`, not an in-progress provider entry.
fn provider_unit_for_target_with_form(
    session: &crate::driver::Session,
    target_path: &Path,
    target_source: &str,
    source_form: ProviderSourceForm,
) -> crate::driver::CarriedProviderUnit {
    // Effective provider reader selection follows the same precedence as preparation: a valid
    // provider frontmatter declaration wins, otherwise the package/session fallback applies.
    let config = provider_analysis_config(session, target_path);
    let reader_pack = frontmatter_locale_pack_from_source(&config, &target_path.display().to_string(), target_source)
        .ok()
        .flatten()
        .or_else(|| config.locale_pack.clone())
        .or_else(|| crate::driver::default_code_pack(&config).ok());
    let pack_key = reader_pack.map(|pack| pack.metadata.id.clone());
    let path_key = std::fs::canonicalize(target_path).unwrap_or_else(|_| lexical_normalized_path(target_path));
    let key = (pack_key, source_form, path_key);
    if let Some(carried) = session.memos.provider_units.borrow().get(&key) {
        return carried.clone();
    }
    let carried = provider_unit_for_target_inner(session, target_path, target_source, config);
    session
        .memos
        .provider_units
        .borrow_mut()
        .insert(key, carried.clone());
    carried
}

/// Derive the base provider config shared by memo-key selection and actual analysis.
fn provider_analysis_config(session: &crate::driver::Session, target_path: &Path) -> crate::driver::Config {
    let mut config = session
        .config
        .clone()
        .with_bodyless_functions()
        .with_diagnostic_policy(crate::driver::DiagnosticPolicy::capped(crate::driver::CapLevel::Allow));
    // The provider's own reader surface wins over the importing session's
    // pack selection (chain steps 1–2 of `import_target_locale_pack`): the
    // session pack rides only as the non-explicit fallback, never as an
    // explicit override that would mask a declared provider locale.
    config.locale_pack_explicit = false;
    // A package locale is a fallback rather than an explicit choice: it prevents a provider
    // inheriting the consumer's reader surface while leaving provider frontmatter authoritative.
    if let Some(pack) = package_reader_locale_pack(session, target_path) {
        config = config.with_locale_pack(pack);
    }
    config
}

/// Normalize memo-key spellings by dropping `.` components and duplicate separators.
///
/// Keeps `..` and any root/prefix; does not make a path absolute or resolve symlinks. Different
/// spellings of one filesystem object can therefore still have different lexical keys. Only
/// successful filesystem canonicalization, where separately requested, unifies those aliases.
fn lexical_normalized_path(path: &Path) -> PathBuf {
    path.components()
        .filter(|component| !matches!(component, std::path::Component::CurDir))
        .collect()
}

/// Prepare and analyze one provider on a memo miss using the already-derived provider config.
///
/// Re-wraps the session to share discovery memos, then reduces the analyzed module to emission
/// facts without mixing provider-local arenas with the consumer's. Preparation and analysis
/// refusals become summary-only `Failed` markers; their structured diagnostic bundles are not
/// returned to the consumer. Package identity facts are discarded, while nested provider carriage
/// is retained. This path performs no emission and publishes no provider-memo entry itself.
fn provider_unit_for_target_inner(
    session: &crate::driver::Session,
    target_path: &Path,
    target_source: &str,
    config: crate::driver::Config,
) -> crate::driver::CarriedProviderUnit {
    use crate::driver::CarriedProviderUnit;

    // The config was derived before memo lookup so the same provider policy drives key selection
    // and preparation. Preparation still resolves library reader fragments after that probe.
    // Per-provider re-wrap: the provider's analysis session carries its own
    // contract config but shares the driver run's memo identity, so the
    // provider's contract walk reuses the run's parse-once cells.
    let provider_session = session.re_wrap(config);
    let name = target_path.display().to_string();
    let prepared = match prepare_program_module(target_path, target_source, &provider_session) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return CarriedProviderUnit::Failed {
                message: format!("contract discovery failed: {}", diagnostic.message),
            };
        }
    };
    let crate::program::PreparedProgramModule {
        session: analysis_session,
        contract,
        provider_units,
        package_identities: _,
        library_package_roots: _,
    } = prepared;
    let kernel_template_admissions = provider_kernel_template_admissions(&analysis_session, target_path, target_source);
    let mut unit = match crate::driver::analyze_source_with_kernel_template_admissions(
        &analysis_session,
        &name,
        target_source,
        crate::driver::AnalyzeRequest { cli_program: None, contract },
        &kernel_template_admissions,
    ) {
        Ok(unit) => unit,
        Err(diagnostics) => {
            return CarriedProviderUnit::Failed {
                message: format!(
                    "failed analysis: {}",
                    diagnostics
                        .iter()
                        .map(|diagnostic| diagnostic.message.as_str())
                        .collect::<Vec<_>>()
                        .join("; ")
                ),
            };
        }
    };
    // The provider's own nested imports ride its carried unit the same way
    // the consumer's ride its own — the emitter recurses through this view.
    unit.provider_units = provider_units;
    // Reduce the analyzed unit to the facts emission maps over. The arenas
    // move as-is; the shared handle keeps `AnalyzedModule` `Send` (the
    // `faber test` budget thread sends analyzed programs across a channel).
    let crate::driver::AnalyzedModule {
        hir,
        types,
        interner,
        resolver,
        tensor_edge_policies,
        radix_lanes,
        kernel_eligibility,
        shape_obligations,
        mut diagnostics,
        local_constant_facts,
        provider_units: nested,
        ..
    } = unit;
    // Cap provider-body warnings and soft deprecations (`CapLevel::Allow`) so internal
    // diagnostics in dependencies (`norma`, `gradus`, external deps) never spam or fail a
    // consumer build; hard errors already failed analysis above.
    let _provider_summary = crate::driver::cap_provider_diagnostics(&mut diagnostics);
    CarriedProviderUnit::Unit(std::sync::Arc::new(std::sync::Mutex::new(crate::driver::ProviderUnit {
        hir,
        types,
        interner,
        resolver,
        tensor_edge_policies,
        radix_lanes,
        kernel_eligibility,
        shape_obligations,
        diagnostics,
        nested,
        local_constant_facts,
    })))
}

/// Derive a provider's kernel-template admissions from its own export surface.
///
/// Mirrors the package-analysis route (`analyze.rs`) and the linked-library
/// route: a unit's own export surface is its kernel-template admission fact,
/// because an exported `@ publica` size-generic `@ kernel` template is
/// demand-instantiated by consumers from their own units. Without this, an
/// exported generic kernel API with no same-unit caller orphans (ADM001) at
/// provider carriage and every consumer import of it fails. A path outside a
/// manifest-backed package, or source that cannot yield a peeled and parsed
/// program, keeps the empty fail-closed admission; the authoritative analysis
/// follows this probe and discards no error of its own.
fn provider_kernel_template_admissions(
    session: &crate::driver::Session,
    target_path: &Path,
    target_source: &str,
) -> crate::driver::PackageKernelTemplateAdmissions {
    if crate::import_resolve::find_package_root_with_session(session, target_path).is_none() {
        return crate::driver::PackageKernelTemplateAdmissions::default();
    }
    let name = target_path.display().to_string();
    let code_pack = package_effective_reader_pack(target_path, target_source, &session.config);
    let Some((program, interner)) =
        parse_program_for_namespace_exports_with_config(&name, target_source, code_pack.as_ref(), &session.config)
    else {
        return crate::driver::PackageKernelTemplateAdmissions::default();
    };
    crate::driver::PackageKernelTemplateAdmissions::from_export_surface(&crate::program::program_export_surface(
        &program, &interner,
    ))
}

/// Test convenience entry using a fresh development-default session for one discovery walk.
///
/// Accepts caller-owned root source and optional reader/templates; returns facts, including import
/// failures, rather than applying the compile preparation gates. Each call has a new memo scope.
#[cfg(test)]
pub(crate) fn import_contract_for_file(
    path: &Path,
    source: &str,
    code_pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
) -> ImportContract {
    import_contract_for_file_with_config(path, source, code_pack, templates, &crate::driver::Config::default())
}

/// Build discovery facts with a fresh session retaining the caller's locale lookup sources.
///
/// This source/check entry does not gate recorded failures or merge library reader fragments.
/// `code_pack` is an already-selected reader override for this probe; absent one, frontmatter is
/// resolved through `config`'s root/loader. An invalid declaration is ignored by this probe so the
/// authoritative driver can report it. The caller supplies templates independently of `config`.
#[doc(hidden)]
pub fn import_contract_for_file_with_config(
    path: &Path,
    source: &str,
    code_pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
    config: &crate::driver::Config,
) -> ImportContract {
    // Session-less entry (check path, tests): one call is its own driver run,
    // so it mints a fresh session and its memo scope ends with the call. The
    // compile path threads the driver's own session through
    // `import_contract_for_parsed_file` instead.
    let session = crate::driver::Session::new(config.clone());
    import_contract_for_session(&session, path, source, code_pack, templates)
}

/// Parse the consumer for discovery, deferring its own parse/locale diagnostics to the driver.
///
/// A failed pre-parse has no import sites to inspect and returns an empty contract. A successful
/// one must carry its matching interner into the session-scoped target walk.
fn import_contract_for_session(
    session: &crate::driver::Session,
    path: &Path,
    source: &str,
    code_pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
) -> ImportContract {
    // Discovery must recognize the same reader spellings as the source's actual analysis or it
    // can miss imports entirely. This probe does not return locale diagnostics; full preparation
    // validates a declared locale, while direct check callers leave diagnosis to the driver.
    let resolved_pack = code_pack.map(ToOwned::to_owned).or_else(|| {
        frontmatter_locale_pack_from_source(&session.config, &path.display().to_string(), source)
            .ok()
            .flatten()
    });
    let Some((program, interner)) = parse_program_for_namespace_exports_with_config(
        &path.display().to_string(),
        source,
        resolved_pack.as_ref(),
        &session.config,
    ) else {
        // The consumer itself did not parse. The authoritative diagnostics
        // come from the real compile pass over this source (which lexes and
        // parses it again and reports there); there is no import AST here to
        // name an import site, and an extra unnamed fact would only duplicate
        // that report.
        return ImportContract::default();
    };
    import_contract_for_parsed_file(session, path, &program, &interner, resolved_pack.as_ref(), templates)
}

/// Discover import surfaces from a parsed consumer and its matching interner.
///
/// `path` anchors resolution; `resolved_pack` is the consumer's optional reader selection and the
/// fallback for its targets (`None` leaves the syntax probe to select its default). All target
/// lookups share `session`'s memo cells. Target-qualified imports and disallowed spellings are
/// skipped before resolution. Selective imports key their interface by path; namespace imports use
/// the effective binding, including a target's default region name.
///
/// Returns failures as facts instead of diagnostics and can install incomplete syntax snapshots.
/// Direct imports populate export/declaration/seam maps and provider carriage. A separate recursive
/// walk supplies additional nominal interfaces without making those producer-side bindings into
/// consumer imports; the consumer's own binding wins on collision. No semantic success is implied.
pub(crate) fn import_contract_for_parsed_file(
    session: &crate::driver::Session,
    path: &Path,
    program: &Program,
    interner: &crate::lexer::Interner,
    resolved_pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
) -> ImportContract {
    let mut contract = ImportContract::default();
    let pack_key = resolved_pack.map(|pack| pack.metadata.id.clone());
    let mut transitive_visited: BTreeSet<PathBuf> = BTreeSet::new();
    let mut transitive_interfaces: Vec<(String, FileInterface)> = Vec::new();
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        // A selective import introduces no namespace; key its interface by
        // the import path, as the package analysis does, so the resolve pass
        // finds its members (`importa ex "norma:order" fixum Orderable`).
        let binding = match &decl.kind {
            crate::syntax::ImportKind::Selective { .. } => Some(interner.resolve(decl.path).to_owned()),
            kind => import_binding(interner, kind),
        };
        let Some(mut binding) = binding else {
            continue;
        };
        let import_path = interner.resolve(decl.path);
        // Filter forbidden traversal/absolute spellings and unsupported forms before I/O;
        // the authoritative semantic pass still checks full provider/template syntax.
        if !import_contract_path_allowed(import_path, templates) {
            continue;
        }
        let target = cached_import_target(session, path, import_path, pack_key.as_ref(), resolved_pack, templates);
        // A default-named import binds the target's declared `regio`
        // name; the driver rewrites its parse through `default_import_names`.
        if let ImportTargetLookup::Parsed(target) = &target
            && super::default_import::import_takes_default_name(decl)
            && let Some(region) = &target.region_name
        {
            binding.clone_from(region);
            contract
                .default_import_names
                .insert(import_path.to_owned(), region.clone());
        }
        let target = match target {
            ImportTargetLookup::Parsed(target) => target,
            ImportTargetLookup::Unparsable(target_path) => {
                // Fail-closed propagation: record the named import-site fact
                // and leave the binding's surface uninstalled, so an
                // interfaceless namespace stops silently matching. The gate
                // fires only on parse failure with library content — never on
                // surfaceless-by-design namespaces.
                contract.import_site_failures.push(ImportSiteFailure {
                    binding: binding.clone(),
                    import_path: import_path.to_owned(),
                    target_path,
                });
                continue;
            }
            ImportTargetLookup::UnresolvedProvider(error) => {
                let provider =
                    provider_segments(import_path).map_or_else(String::new, |(provider, _)| provider.to_owned());
                contract.import_resolve_failures.push(ImportResolveFailure {
                    binding: binding.clone(),
                    import_path: import_path.to_owned(),
                    provider,
                    message: error.message.clone(),
                    cause_issue: error.issue,
                });
                continue;
            }
            ImportTargetLookup::Unresolved => continue,
        };
        contract
            .namespace_exports
            .insert(binding.clone(), target.exports);
        contract
            .namespace_declarations
            .insert(binding.clone(), target.declarations);
        contract
            .file_interfaces
            .insert(binding.clone(), target.interface.clone());
        // The seam is recomputed relative to the *current* consumer on the
        // retained target path, not through a fresh resolution: the second
        // call must serve the same contract even after the target is deleted.
        let target_path = &target.target_path;
        contract
            .resolved_import_paths
            .insert(binding.clone(), target_path.clone());
        contract
            .resolved_import_paths
            .insert(import_path.to_owned(), target_path.clone());
        contract
            .namespace_seams
            .insert(binding.clone(), crate::import_resolve::same_package(session, path, target_path));
        // Carry the analyzed unit for this edge: the walk has both the
        // import-path spelling and parsed target, so every installed file
        // interface binding gets its carried unit here. HIR emission maps over
        // this view instead of re-resolving providers from disk at emit time.
        if let Some(unit) = target.provider_unit.clone() {
            contract.provider_units.insert(import_path, unit);
        }
        if import_path.contains(':')
            && let Some(root) = crate::import_resolve::find_package_root_with_session(session, target_path)
        {
            contract.library_package_roots.insert(root);
        }
        // Seed the transitive same-package walk from every resolvable direct
        // import target: a module's public surface can name sibling nominals
        // through its own relative or package-form imports (`list<p.Punctum>`
        // in a `Catena` field, `capsule.Capsule` in an `admit_capsule`
        // signature), and a consumer that imports only the outer module cannot
        // remap those fields without the sibling's nominal registrations. Relative
        // targets seed with a derived identity only when their own edge
        // carries one; provider-form targets seed with the identity derived
        // from their provider spelling.
        if import_path.starts_with("./") || import_path.contains(':') {
            collect_transitive_same_package_interfaces(
                session,
                &target.target_path,
                target.interface.identity.as_ref(),
                pack_key.as_ref(),
                templates,
                &mut transitive_visited,
                &mut transitive_interfaces,
            );
        }
    }
    // FABER-2-SUNSET: demand comes from the actual AST, not an authored import.
    if crate::semantic::deprecated_io::required(program, interner).is_some() {
        install_deprecated_console(session, path, resolved_pack, templates, &mut contract);
    }
    // Transitive sibling interfaces install under their producer-side
    // bindings; a consumer's own binding for the same name always wins, and
    // the extra namespaces stay inert (the consumer's HIR has no import
    // binding for them, mirroring the transitive library-leaf install).
    for (binding, interface) in transitive_interfaces {
        contract.file_interfaces.entry(binding).or_insert(interface);
    }
    contract
}

/// Resolve and carry the actual console provider. Unlike ordinary authored
/// imports the hidden dependency cannot use a provisional syntax interface.
fn install_deprecated_console(
    session: &crate::driver::Session,
    path: &Path,
    pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
    contract: &mut ImportContract,
) {
    use super::interface_snapshot::{
        ExportIdentityContext, extract_file_interface_with_identity, validate_deprecated_console_interface,
    };
    use crate::semantic::deprecated_io::CONSOLE;
    let pack_key = pack.map(|pack| &pack.metadata.id);
    let mut failure = |message: String| {
        contract.import_resolve_failures.push(ImportResolveFailure {
            binding: CONSOLE.to_owned(),
            import_path: CONSOLE.to_owned(),
            provider: "norma".to_owned(),
            message,
            cause_issue: "deprecated_io_console_dependency",
        });
    };
    let target = match cached_import_target(session, path, CONSOLE, pack_key, pack, templates) {
        ImportTargetLookup::Parsed(target) => target,
        ImportTargetLookup::UnresolvedProvider(error) => return failure(error.message.clone()),
        _ => return failure("deprecated I/O requires the Norma console module".to_owned()),
    };
    let Some(provider) = target.provider_unit.as_ref() else {
        return failure("console dependency analysis is unfinished".to_owned());
    };
    let Some(guard) = provider.lock_unit() else {
        let crate::driver::CarriedProviderUnit::Failed { message } = provider else {
            return failure("console dependency analysis is unavailable".to_owned());
        };
        return failure(message.clone());
    };
    // The provider arenas belong to its analyzed unit, never to the consumer.
    let analysis = crate::driver::AnalyzedModule::from_carried_provider(
        &guard,
        radix_runtime_contract::display_tokens::DisplayTokens::latin(),
    );
    drop(guard);
    if let Some(reason) = incomplete_console_dependency(&analysis.hir, &analysis.interner, &analysis.provider_units) {
        return failure(reason);
    }
    let identity = target
        .interface
        .identity
        .as_ref()
        .map(|identity| ExportIdentityContext {
            provider: identity.provider.clone(),
            package: identity.package.clone(),
            module_path: identity.module_path.clone(),
        });
    let interface = match extract_file_interface_with_identity(
        &analysis,
        &target.exports.into_keys().collect::<Vec<_>>(),
        &target.target_path.display().to_string(),
        identity.as_ref(),
    ) {
        Ok(interface) => interface,
        Err(diagnostic) => return failure(diagnostic.message),
    };
    if let Err(reason) = validate_deprecated_console_interface(&interface) {
        return failure(reason.to_owned());
    }
    let mut dependencies = Vec::new();
    collect_transitive_same_package_interfaces(
        session,
        &target.target_path,
        target.interface.identity.as_ref(),
        pack_key,
        templates,
        &mut BTreeSet::new(),
        &mut dependencies,
    );
    for (binding, interface) in dependencies {
        contract
            .file_interfaces
            .entry(format!("{CONSOLE}/{binding}"))
            .or_insert(interface);
    }
    contract
        .file_interfaces
        .insert(CONSOLE.to_owned(), interface);
    contract.provider_units.insert(CONSOLE, provider.clone());
}

/// A parsed import can supply a provisional signature during discovery, even
/// when its body failed (for example on a backedge to the console). The hidden
/// import requires a completed closure, not just a typed root signature.
fn incomplete_console_dependency(
    hir: &crate::hir::HirModule,
    interner: &crate::lexer::Interner,
    providers: &crate::driver::ProviderUnitView,
) -> Option<String> {
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let path = interner.resolve(import.path);
        match providers.get(path) {
            None => return Some(format!("console dependency `{path}` analysis is unfinished")),
            Some(crate::driver::CarriedProviderUnit::Failed { message }) => {
                return Some(format!("console dependency `{path}` failed: {message}"));
            }
            Some(provider) => {
                let Some(unit) = provider.lock_unit() else {
                    return Some(format!("console dependency `{path}` analysis is unavailable"));
                };
                if let Some(failure) = incomplete_console_dependency(&unit.hir, &unit.interner, &unit.nested) {
                    return Some(failure);
                }
            }
        }
    }
    None
}

/// Collect nominal dependencies reachable through an imported module's own imports.
///
/// Reparses `from_file` under its reader policy, then follows relative, provider, and source-root
/// forms; template and target-qualified edges are skipped. Despite the helper's name, provider
/// edges are followed without a separate same-package seam test. Relative edges use the direct
/// contract path guard, while provider/source-root edges use only the traversal/absolute guard.
/// Unreadable/unparseable modules and unresolved child edges contribute nothing here.
///
/// `visited` is shared across direct-import roots and tracks resolved target paths, stopping cycles
/// and diamonds after their first visit. `out` is appended in depth-first discovery order with
/// producer-side bindings, not consumer aliases; the caller controls collision precedence.
/// `from_identity` supplies the importer's identity context. Re-key each interface with the same
/// spelling-based identity rule used by its exported signatures, so canonical nominal lookup sees
/// the same key on both sides. These extra interfaces register types, not new consumer namespaces.
fn collect_transitive_same_package_interfaces(
    session: &crate::driver::Session,
    from_file: &Path,
    from_identity: Option<&InterfaceLibraryIdentity>,
    pack_key: Option<&String>,
    templates: Option<&BTreeMap<String, String>>,
    visited: &mut BTreeSet<PathBuf>,
    out: &mut Vec<(String, FileInterface)>,
) {
    let source = if let Some(overlay) = session.config.overlay_source_for(from_file) {
        overlay.to_owned()
    } else if let Ok(disk_source) = std::fs::read_to_string(from_file) {
        disk_source
    } else {
        return;
    };
    let pack = import_target_locale_pack(session, from_file, &source, None);
    let Some(parsed) = namespace_parse_for_file(session, from_file, &source, pack.as_ref()) else {
        return;
    };
    let (program, interner) = (&parsed.program, &parsed.interner);
    let pack_ref = pack.as_ref();
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let import_path = interner.resolve(decl.path);
        let is_relative = import_path.starts_with("./");
        let is_provider_form = import_path
            .split_once(':')
            .is_some_and(|(provider, module)| !provider.is_empty() && !module.is_empty() && !module.contains(':'));
        let is_package_form = !is_relative && !is_provider_form && !import_path.starts_with('§');
        if !is_relative && !is_package_form && !is_provider_form {
            continue;
        }
        // Relative edges must match the consumer's own SEM006-validated
        // scheme set; provider and package-form edges belong to the imported
        // module's own AST, which the consumer's SEM006 pass never revalidates —
        // only the shared traversal/absolute guards apply there.
        let path_allowed = if is_relative {
            import_contract_path_allowed(import_path, templates)
        } else {
            import_path_shape_allowed(import_path)
        };
        if !path_allowed {
            continue;
        }
        let binding = match &decl.kind {
            crate::syntax::ImportKind::Selective { .. } => Some(import_path.to_owned()),
            kind => import_binding(interner, kind),
        };
        let Some(binding) = binding else {
            continue;
        };
        // An unparsable transitive target contributes no interface here; the
        // module that directly imports it reports the named import-site
        // failure through its own contract walk.
        let target = if is_package_form {
            // Package-form edges do not resolve through
            // `resolve_namespace_import`; resolve against the source root and
            // re-derive the parse/snapshot through the equivalent relative
            // spelling (same candidate, same memo keys). The re-derivation
            // anchors on a synthetic file whose parent is the source root —
            // only `.parent()` of the anchor is consulted. The edge identity
            // is re-keyed below from the importer's own identity either way.
            crate::import_resolve::resolve_source_root_import(session, from_file, import_path).and_then(
                |(base, _resolved)| {
                    let anchor = base.join("anchor.fab");
                    match cached_import_target(
                        session,
                        &anchor,
                        &format!("./{import_path}"),
                        pack_key,
                        pack_ref,
                        templates,
                    ) {
                        ImportTargetLookup::Parsed(target) => Some(target),
                        ImportTargetLookup::Unparsable(_)
                        | ImportTargetLookup::Unresolved
                        | ImportTargetLookup::UnresolvedProvider(_) => None,
                    }
                },
            )
        } else {
            match cached_import_target(session, from_file, import_path, pack_key, pack_ref, templates) {
                ImportTargetLookup::Parsed(target) => Some(target),
                ImportTargetLookup::Unparsable(_)
                | ImportTargetLookup::Unresolved
                | ImportTargetLookup::UnresolvedProvider(_) => None,
            }
        };
        let Some(target) = target else {
            continue;
        };
        if !visited.insert(target.target_path.clone()) {
            continue;
        }
        // A default-named import binds the producer's target's declared
        // `regio` name, exactly as the producer's analysis does.
        let binding = match &target.region_name {
            Some(region) if super::default_import::import_takes_default_name(decl) => region.clone(),
            _ => binding,
        };
        let mut interface = target.interface.clone();
        if interface.identity.is_none() || from_identity.is_some_and(|identity| identity.provider != "package") {
            let relative_from;
            let edge_from = if is_relative && let Some(identity) = from_identity {
                relative_from = InterfaceLibraryIdentity {
                    provider: identity.provider.clone(),
                    package: identity.package.clone(),
                    module_path: relative_base_path_for_module(from_file, identity),
                };
                Some(&relative_from)
            } else {
                from_identity
            };
            if let Some(identity) = import_target_identity(import_path, edge_from) {
                interface.identity = Some(identity);
            }
        }
        let child_identity = interface.identity.clone();
        out.push((binding, interface));
        collect_transitive_same_package_interfaces(
            session,
            &target.target_path,
            child_identity.as_ref(),
            pack_key,
            templates,
            visited,
            out,
        );
    }
}

/// Probe raw source frontmatter for a declared reader pack using the supplied configuration.
///
/// Resolution uses `config`'s language-pack root and product loader, so the
/// session that will parse the source is also the one that resolves its
/// declared locale.
///
/// Returns `Ok(None)` when no locale is declared or source peeling itself fails; the latter is
/// left to the driver's source-load diagnostic. A non-string, invalid, or unloadable declaration
/// returns `LOCALE003`. This probe does not itself enforce explicit-reader precedence: callers
/// decide whether to consult it, and some target-selection probes intentionally discard its error.
pub(crate) fn frontmatter_locale_pack_from_source(
    config: &crate::driver::Config,
    name: &str,
    source: &str,
) -> Result<Option<crate::locale::LocalePack>, Box<crate::Diagnostic>> {
    // A source whose frontmatter block itself does not peel has no locale to
    // resolve here; the real compile surfaces the source-load diagnostic.
    let Ok(peeled) = crate::driver::peel_raw_source(name, source) else {
        return Ok(None);
    };
    frontmatter_locale_pack_from_frontmatter(config, peeled.frontmatter.as_ref())
}

/// Resolve the frontmatter `locale` reader pack from already-peeled metadata.
///
/// Shared by tool surfaces holding a [`crate::driver::SourceFile`] whose `content` has no
/// frontmatter and by raw-source probes that peel first. `None` metadata or an absent key returns
/// `Ok(None)`; a present key must be a string and resolve through `config`'s root/loader. This
/// helper does not choose fallback packs or check the session's explicit-reader override: callers
/// must decide whether to consult the declaration at all.
///
/// # Errors
///
/// Returns `LOCALE003` for a non-string, invalid, or unloadable locale declaration, matching the
/// analysis driver's diagnostic identity. Resolution may read locale files or invoke the configured
/// loader; no diagnostic is emitted automatically.
#[doc(hidden)]
pub fn frontmatter_locale_pack_from_frontmatter(
    config: &crate::driver::Config,
    frontmatter: Option<&crate::driver::FileFrontmatter>,
) -> Result<Option<crate::locale::LocalePack>, Box<crate::Diagnostic>> {
    let Some(frontmatter) = frontmatter else {
        return Ok(None);
    };
    match frontmatter.locale_result() {
        None => Ok(None),
        Some(Err(())) => Err(Box::new(
            crate::Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::NotAString,
                "frontmatter 'locale' key must be a string",
            )
            .with_phase(crate::diagnostics::DiagnosticPhase::Lex),
        )),
        Some(Ok(locale_id)) => crate::driver::resolve_frontmatter_locale_pack(config, locale_id).map(Some),
    }
}

/// Resolve a CLI locale identifier through development-default locale configuration.
///
/// Trims surrounding whitespace; absent or blank input returns `Ok(None)`. Other identifiers are
/// loaded through the driver's frontmatter-locale resolver and returned as owned packs. This entry
/// has no product-supplied loader parameter; installed products must arrange their own lookup
/// policy when development defaults are insufficient. It can read locale files but never exits the
/// process.
///
/// # Errors
///
/// Returns `LOCALE003` for invalid identifiers, missing pack sources, load/parse failures, or a
/// pack resolving outside its configured root. A requested pack never silently becomes `None` on
/// error.
#[allow(clippy::result_large_err)]
pub fn explicit_locale_pack(locale: Option<&str>) -> Result<Option<crate::locale::LocalePack>, crate::Diagnostic> {
    let Some(locale) = locale.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let config = crate::driver::Config::default();
    match crate::driver::resolve_frontmatter_locale_pack(&config, locale) {
        Ok(pack) => Ok(Some(pack)),
        Err(diag) => Err(*diag),
    }
}

/// Select a target reader without imposing the consumer's explicit-reader choice on a provider.
///
/// Tries resolvable target frontmatter, then a resolvable package manifest locale, then clones
/// `reader_pack`. Errors at either lookup stage are discarded and permit fallback; this selection
/// alone does not validate a declared locale. `None` means no selection here, not Latin: the
/// discovery parser then asks `driver::default_code_pack` for its development-default English pack.
/// Later full provider preparation validates its own frontmatter declaration independently.
pub(crate) fn import_target_locale_pack(
    session: &crate::driver::Session,
    target_path: &Path,
    target_source: &str,
    reader_pack: ReaderPackRef<'_>,
) -> Option<crate::locale::LocalePack> {
    // Bundled Norma source is authored in English, independently of the
    // importing file's reader. Its manifest is part of the bundle.
    if target_path.starts_with(crate::driver::EMBEDDED_NORMA_ROOT) {
        return crate::driver::resolve_frontmatter_locale_pack(&session.config, "en").ok();
    }
    frontmatter_locale_pack_from_source(&session.config, &target_path.display().to_string(), target_source)
        .ok()
        .flatten()
        .or_else(|| package_reader_locale_pack(session, target_path))
        .or_else(|| reader_pack.cloned())
}

/// Load the containing package's manifest-selected reader pack through the session's root/loader.
///
/// Package-root discovery uses the session memo, but the manifest itself is read here. Selection
/// accepts the canonical `[locale] locale` key and legacy `[reader] locale` key. No package, an
/// unreadable/malformed manifest, no usable locale, or an unloadable pack all yield `None`,
/// allowing the caller's target-reader chain to continue rather than producing diagnostics at this
/// probe.
pub(crate) fn package_reader_locale_pack(
    session: &crate::driver::Session,
    path: &Path,
) -> Option<crate::locale::LocalePack> {
    let package_root = crate::import_resolve::find_package_root_with_session(session, path)?;
    let manifest_path = package_root.join("faber.toml");
    let manifest = std::fs::read_to_string(manifest_path).ok()?;
    let locale_id = reader_locale_from_manifest(&manifest)?;
    crate::driver::resolve_frontmatter_locale_pack(&session.config, &locale_id).ok()
}

/// Parse the `locale = "…"` value from a `faber.toml` manifest source.
///
/// Tries a string key in canonical `[locale]` before legacy `[reader]`. Malformed TOML, absent
/// string keys, or an empty selected string return `None`. The empty-string filter runs after key
/// selection, so an empty canonical string does not fall through to a legacy value. No whitespace
/// trimming or identifier validation is performed here.
#[must_use]
fn reader_locale_from_manifest(toml_source: &str) -> Option<String> {
    let manifest = toml::from_str::<toml::Value>(toml_source).ok()?;
    ["locale", "reader"]
        .iter()
        .find_map(|table| manifest.get(table)?.get("locale")?.as_str())
        .filter(|locale| !locale.is_empty())
        .map(str::to_owned)
}

/// Load advisory library annotation bindings for `config` across the three
/// target-binding regimes:
///
/// 1. Explicit target bindings (`config.has_explicit_target_bindings()`):
///    the caller's `target_bindings` are authoritative, so disk discovery is
///    skipped and absent routes never inherit another target's stage role.
/// 2. Explicit target (`backend_override` or `config.target_explicit`):
///    load only `[target.<active>].bindings`.
/// 3. Target-agnostic (neither explicit bindings nor explicit target):
///    union every declared library target's `[annotations]` per route so a
///    later non-stage binding never overwrites another target's stage role.
#[must_use]
pub fn load_library_annotation_bindings_for_config(
    config: &crate::driver::Config,
    library_roots: &BTreeSet<PathBuf>,
    backend_override: Option<crate::codegen::Target>,
) -> BTreeMap<String, BTreeSet<String>> {
    if config.has_explicit_target_bindings() || library_roots.is_empty() {
        return BTreeMap::new();
    }
    let active_target = backend_override
        .map(|target| target.to_string())
        .or_else(|| config.target_explicit.then(|| config.target.to_string()));
    load_library_annotation_bindings(library_roots, active_target.as_deref())
}

/// Read declared `[annotations]` route-to-spelling sets from imported libraries'
/// `[target.<name>].bindings` manifests for advisory lint classification.
///
/// When `active_target` is `Some(target_name)`, only `[target.<target_name>].bindings`
/// is consulted so bindings from inactive targets never overwrite or leak into the
/// active target's roles. When `active_target` is `None` (target-agnostic checking),
/// every declared `[target.<name>].bindings` table is read and its spellings are
/// unioned per route so no non-stage binding can overwrite another target's stage role.
///
/// Missing, unreadable, malformed, or escaping manifest/binding paths are skipped
/// rather than producing diagnostics: binding-manifest validation belongs to
/// `verify-library` and target emission, not advisory lint.
#[must_use]
pub fn load_library_annotation_bindings(
    library_roots: &BTreeSet<PathBuf>,
    active_target: Option<&str>,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut annotations = BTreeMap::new();
    for root in library_roots {
        collect_library_root_annotation_bindings(root, active_target, &mut annotations);
    }
    annotations
}

/// Extract `[annotations.<route>].symbol` rows from the selected target binding
/// file(s) declared by `root/faber.toml`.
fn collect_library_root_annotation_bindings(
    root: &Path,
    active_target: Option<&str>,
    out: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let Ok(manifest_source) = std::fs::read_to_string(root.join("faber.toml")) else {
        return;
    };
    let Ok(manifest) = toml::from_str::<toml::Value>(&manifest_source) else {
        return;
    };
    let Some(targets) = manifest.get("target").and_then(toml::Value::as_table) else {
        return;
    };
    let Ok(canonical_root) = root.canonicalize() else {
        return;
    };
    if let Some(target_name) = active_target {
        if let Some(target_cfg) = targets.get(target_name) {
            collect_target_cfg_annotation_bindings(root, &canonical_root, target_cfg, out);
        }
        return;
    }
    for target_cfg in targets.values() {
        collect_target_cfg_annotation_bindings(root, &canonical_root, target_cfg, out);
    }
}

/// Read one `[target.<name>]` table's contained `bindings` file and union its
/// `[annotations.<route>].symbol` entries into `out`.
fn collect_target_cfg_annotation_bindings(
    root: &Path,
    canonical_root: &Path,
    target_cfg: &toml::Value,
    out: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let Some(bindings_rel) = target_cfg.get("bindings").and_then(toml::Value::as_str) else {
        return;
    };
    let rel_path = Path::new(bindings_rel);
    if rel_path.is_absolute()
        || rel_path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return;
    }
    let Ok(binding_path) = root.join(rel_path).canonicalize() else {
        return;
    };
    if !binding_path.starts_with(canonical_root) {
        return;
    }
    let Ok(binding_source) = std::fs::read_to_string(&binding_path) else {
        return;
    };
    let Ok(binding_doc) = toml::from_str::<toml::Value>(&binding_source) else {
        return;
    };
    let Some(table) = binding_doc
        .get("annotations")
        .and_then(toml::Value::as_table)
    else {
        return;
    };
    for (route, entry) in table {
        if let Some(symbol) = entry.get("symbol").and_then(toml::Value::as_str) {
            out.entry(route.clone())
                .or_default()
                .insert(symbol.to_owned());
        }
    }
}

/// Derive a file's package/module identity and its resolvable relative namespace-import identities.
///
/// Reads UTF-8 source from `path` and selects its reader using `config`, including explicit-pack
/// precedence over frontmatter. Creates a fresh session for this walk, not a cache shared with any
/// caller session. May additionally read manifests, locale data, and imported sources while
/// recording device-bearing interfaces and provider analyses.
///
/// The product name comes from the containing package-root directory, or the file's parent when no
/// manifest root is found. Module segments are path-derived and sanitized. Only untargeted `./`
/// namespace imports contribute entries; provider/template and selective imports do not. This entry
/// passes no import templates. A successful result can have an empty import map, so library units
/// can still use their own product/module identity; unlike preparation, it does not filter that
/// out.
///
/// Returns `None` if the root source cannot be read/parsed or a usable directory identity cannot be
/// derived. Reader resolution diagnostics are discarded by this probe; failure leaves no selected
/// pack and the syntax probe can retry with its own default. Missing child imports are skipped, not
/// returned as errors. The result is identity metadata, not a certificate of semantic validity.
#[must_use]
pub fn package_identity_facts_for_path(
    path: &Path,
    config: &crate::driver::Config,
) -> Option<crate::driver::PackageImportIdentities> {
    // Session-less entry (exempla harness, tests): one call is its own driver
    // run, so it mints a fresh session for the memo scope. The compile path
    // threads the driver's own session through
    // `package_identity_facts_for_parsed_file` instead.
    let session = crate::driver::Session::new(config.clone());
    let source = config
        .overlay_source_for(path)
        .map(str::to_owned)
        .or_else(|| std::fs::read_to_string(path).ok())?;
    let code_pack = package_effective_reader_pack(path, &source, config);
    package_identity_facts_for_file(&session, path, &source, code_pack.as_ref(), None)
}

/// Ask the authoritative source-reader selector for a pack, discarding diagnostics for this probe.
/// `None` includes source peeling/selection failure as well as a successful no-pack selection.
fn package_effective_reader_pack(
    path: &Path,
    source: &str,
    config: &crate::driver::Config,
) -> Option<crate::locale::LocalePack> {
    let peeled = crate::driver::peel_raw_source(&path.display().to_string(), source).ok()?;
    let session = crate::driver::Session::new(config.clone());
    let mut diagnostics = Vec::new();
    crate::driver::resolve_peeled_lex_pack(&session, &peeled, &mut diagnostics)
        .ok()
        .flatten()
}

/// Normalize the origin and pre-parse supplied source before collecting local identity facts.
/// `code_pack` is already selected; templates affect child path admission/resolution, not parsing.
fn package_identity_facts_for_file(
    session: &crate::driver::Session,
    path: &Path,
    source: &str,
    code_pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
) -> Option<crate::driver::PackageImportIdentities> {
    let path = absolute_cli_path(path);
    let (program, interner) = parse_program_for_namespace_exports_with_config(
        &path.display().to_string(),
        source,
        code_pack,
        &session.config,
    )?;
    package_identity_facts_for_parsed_file(session, &path, &program, &interner, code_pack, templates)
}

/// Collect path-derived identities from a consumer AST and its matching interner.
///
/// Uses the manifest root or file-parent fallback and returns `Some` even without local imports.
/// Child resolution is best-effort. Device-bearing interfaces are served through the target memo,
/// but resolving the child path first means this walk does not have the cache's deletion fast path.
/// Callers needing target-declared default names must rewrite the AST before entering here.
fn package_identity_facts_for_parsed_file(
    session: &crate::driver::Session,
    path: &Path,
    program: &Program,
    interner: &crate::lexer::Interner,
    code_pack: ReaderPackRef<'_>,
    templates: Option<&BTreeMap<String, String>>,
) -> Option<crate::driver::PackageImportIdentities> {
    let path = absolute_cli_path(path);
    let package_root = match crate::import_resolve::find_package_root_with_session(session, &path) {
        Some(root) => root,
        None => path.parent()?.to_path_buf(),
    };
    let product = package_root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())?;
    let module_segments = module_segments_relative_to(&package_root, &path);
    let mut imports = BTreeMap::new();
    let mut device_interfaces = BTreeMap::new();
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let Some(binding) = import_binding(interner, &decl.kind) else {
            continue;
        };
        let import_path = interner.resolve(decl.path);
        if !import_path.starts_with("./") {
            continue;
        }
        if !import_contract_path_allowed(import_path, templates) {
            continue;
        }
        let Ok(target) = crate::import_resolve::resolve_namespace_import(session, &path, import_path, templates) else {
            continue;
        };
        // Record the target's device-bearing interface for this consumer so
        // the MIR provider route can carry role and body channel into the
        // consumer link. The record rides the unit's own
        // `PackageImportIdentities` — never a process-wide registry — so the
        // route sees the same interface the resolver installed and can only
        // ever serve this unit. Served through the import-target memo, so an
        // unparsable target records no route — its contract walk already
        // failed closed with the named import-site diagnostic.
        let pack_key = code_pack.map(|pack| pack.metadata.id.clone());
        if let ImportTargetLookup::Parsed(linked) =
            cached_import_target(session, &path, import_path, pack_key.as_ref(), code_pack, templates)
            && interface_bears_device(&linked.interface)
        {
            device_interfaces.insert(binding.clone(), linked.interface.clone());
        }
        imports.insert(binding.clone(), module_segments_relative_to(&package_root, &target));
    }
    Some(crate::driver::PackageImportIdentities {
        product,
        module_segments,
        imports,
        device_interfaces,
        method_targets: std::collections::HashMap::new(),
    })
}

/// Anchor a relative origin to the process CWD for package lookup, without canonicalizing it.
/// If the CWD cannot be read, retain the original spelling instead of inventing an origin.
fn absolute_cli_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    }
}

/// Derive module segments from a root-relative path; frontmatter `group` is not consulted here.
///
/// A file outside `root` uses its full path's normal components. Trailing `main.fab`/`mod.fab`
/// disappears, `.fab` is stripped, and `.proba` becomes `_proba`; each remaining segment is
/// sanitized. A root entry such as `main.fab` can therefore have an empty module path.
fn module_segments_relative_to(root: &Path, file: &Path) -> Vec<String> {
    let relative = file.strip_prefix(root).unwrap_or(file);
    let mut parts: Vec<String> = relative
        .components()
        .filter_map(|component| match component {
            std::path::Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    if let Some(last) = parts.last_mut() {
        if last == "main.fab" || last == "mod.fab" {
            parts.pop();
        } else if let Some(stripped) = last.strip_suffix(".fab") {
            *last = stripped.to_string();
        } else if let Some(stripped) = last.strip_suffix(".proba") {
            *last = format!("{stripped}_proba");
        }
    }
    parts
        .into_iter()
        .map(|segment| sanitize_module_segment(&segment))
        .collect()
}

/// Produce an ASCII module segment, replacing non-alphanumeric/non-underscore characters.
/// Leading/trailing underscores are trimmed; an empty result becomes `m`, and a leading digit
/// gains `m_`. This is lossy normalization, not a uniqueness check or a reserved-keyword escape.
fn sanitize_module_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len().max(1));
    for c in segment.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    let mut ident = if trimmed.is_empty() {
        "m".to_owned()
    } else {
        trimmed.to_owned()
    };
    if ident.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        ident = format!("m_{ident}");
    }
    ident
}

/// Spelling-derived identity and access policy for one syntax-built export interface.
///
/// Snapshotting has no target resolver/type arena yet. Local nominal declarations can use the
/// supplied module identity; qualified names use identities derived from this module's own import
/// bindings. Missing identity deliberately retains name-based remapping instead of fabricating a
/// canonical key. These are syntax facts, not proof that the referenced declarations resolve.
#[derive(Default, Clone)]
struct SnapshotContext {
    /// Canonical identity for locally declared nominals, or `None` for a name-only surface.
    module_identity: Option<InterfaceLibraryIdentity>,
    /// Producer-side namespace binding to target identity; selective/target-native imports omitted.
    bindings: BTreeMap<String, InterfaceLibraryIdentity>,
    /// Whether parameter type access modes become portable `Ref` wrappers.
    preserve_param_access_markers: bool,
    /// Enum member spellings by declared enum name, in source order.
    enum_members: BTreeMap<String, Vec<String>>,
    /// Listed (true), named (false), or unbounded (None), in declaration order.
    policy_domain_slots: BTreeMap<String, Vec<Option<bool>>>,
    /// Provider reader pack for canonicalizing scoped policy words at export.
    locale_pack: Option<crate::locale::LocalePack>,
}

impl SnapshotContext {
    /// Derive namespace identities without I/O, using the program's own interner and import names.
    /// Does not resolve files, validate import paths, or rewrite target-declared default names.
    fn for_program(
        program: &Program,
        interner: &crate::lexer::Interner,
        module_identity: Option<&InterfaceLibraryIdentity>,
        relative_base_path: Option<&[String]>,
        preserve_param_access_markers: bool,
        locale_pack: Option<&crate::locale::LocalePack>,
    ) -> Self {
        let mut ctx = SnapshotContext {
            module_identity: module_identity.cloned(),
            bindings: BTreeMap::new(),
            preserve_param_access_markers,
            enum_members: BTreeMap::new(),
            policy_domain_slots: BTreeMap::new(),
            locale_pack: locale_pack.cloned(),
        };
        for stmt in &program.statements {
            let nominal = match &stmt.kind {
                StmtKind::Class(d) => Some((&d.name, &d.type_params)),
                StmtKind::Union(d) => Some((&d.name, &d.type_params)),
                StmtKind::Interface(d) => Some((&d.name, &d.type_params)),
                StmtKind::TypeAlias(d) => Some((&d.name, &d.type_params)),
                _ => None,
            };
            if let Some((name, params)) = nominal {
                ctx.policy_domain_slots.insert(
                    interner.resolve(name.name).to_owned(),
                    params
                        .iter()
                        .map(|p| match p.domain {
                            Some(crate::syntax::TypeParamDomain::Members(_)) => Some(true),
                            Some(crate::syntax::TypeParamDomain::Named(_)) => Some(false),
                            None => None,
                        })
                        .collect(),
                );
            }
            if let StmtKind::Enum(decl) = &stmt.kind {
                ctx.enum_members.insert(
                    interner.resolve(decl.name.name).to_owned(),
                    decl.members
                        .iter()
                        .map(|member| interner.resolve(member.name.name).to_owned())
                        .collect(),
                );
            }
            let StmtKind::Import(decl) = &stmt.kind else {
                continue;
            };
            if decl.target.is_some() {
                continue;
            }
            let Some(binding) = import_binding(interner, &decl.kind) else {
                continue;
            };
            let import_path = interner.resolve(decl.path);
            let identity = if import_path.starts_with("./")
                && let Some(base) = relative_base_path
                && let Some(module_identity) = ctx.module_identity.as_ref()
            {
                let base_identity = InterfaceLibraryIdentity {
                    provider: module_identity.provider.clone(),
                    package: module_identity.package.clone(),
                    module_path: base.to_vec(),
                };
                import_target_identity(import_path, Some(&base_identity))
            } else {
                import_target_identity(import_path, ctx.module_identity.as_ref())
            };
            if let Some(identity) = identity {
                ctx.bindings.insert(binding, identity);
            }
        }
        ctx
    }
}

/// Derive a portable identity from import spelling and, for local edges, an enclosing identity.
///
/// Provider form creates a new identity with `package: None` and slash-separated module segments,
/// canonicalizing the built-in `faber` stdlib alias to `norma` so single-file and package analyses
/// agree on Norma nominal identities. Relative `./` form appends segments to `module_identity`;
/// bare source-root form replaces its module path while preserving provider/package. Those forms
/// need an enclosing identity, otherwise return `None`. Templates also return `None`. No
/// filesystem, extension normalization, or traversal validation occurs here; callers must admit
/// only spellings appropriate to their discovery route.
fn import_target_identity(
    import_path: &str,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> Option<InterfaceLibraryIdentity> {
    if let Some((provider, module)) = import_path.split_once(':')
        && !provider.is_empty()
        && !module.is_empty()
        && !module.contains(':')
    {
        let canonical_provider = if provider == "faber" { "norma" } else { provider };
        let module_path = module.split('/').map(str::to_owned).collect();
        return Some(InterfaceLibraryIdentity { provider: canonical_provider.to_owned(), package: None, module_path });
    }
    if let Some(relative) = import_path.strip_prefix("./") {
        // Relative sibling import: shares the exporting module's provider and
        // package, extending its module path by the relative segments.
        let identity = module_identity?;
        let mut module_path = identity.module_path.clone();
        module_path.extend(
            relative
                .split('/')
                .filter(|segment| !segment.is_empty() && *segment != ".")
                .map(str::to_owned),
        );
        return Some(InterfaceLibraryIdentity {
            provider: identity.provider.clone(),
            package: identity.package.clone(),
            module_path,
        });
    }
    // Package-form (source-root) import: bare spelling — no provider colon,
    // no `./` prefix, no `§` template. The target lives in the same package
    // as the importing module, so the identity shares the module's provider
    // and package, with the module path spelled from the source root. This
    // is the same canonical key the provider-form spelling of the same
    // target derives; leaving it None here makes package-form snapshots
    // fail closed at the consumer's canonical lookup (WARN014 export skip).
    if !import_path.starts_with('§') {
        let identity = module_identity?;
        let module_path: Vec<String> = import_path
            .split('/')
            .filter(|segment| !segment.is_empty() && *segment != ".")
            .map(str::to_owned)
            .collect();
        if module_path.is_empty() {
            return None;
        }
        return Some(InterfaceLibraryIdentity {
            provider: identity.provider.clone(),
            package: identity.package.clone(),
            module_path,
        });
    }
    None
}

/// Derive the directory-level module path used to resolve relative `./` imports
/// inside a module with `module_identity` located at `target_path`.
///
/// Directory entry modules (`mod.fab` / `main.fab`) keep all segments of `module_identity`;
/// file modules drop their trailing file segment, matching `module_segments_relative_to`.
fn relative_base_path_for_module(target_path: &Path, module_identity: &InterfaceLibraryIdentity) -> Vec<String> {
    let is_dir_entry = matches!(
        target_path.file_name().and_then(|name| name.to_str()),
        Some("main.fab" | "mod.fab")
    );
    if is_dir_entry {
        module_identity.module_path.clone()
    } else if module_identity.module_path.is_empty() {
        Vec::new()
    } else {
        module_identity.module_path[..module_identity.module_path.len() - 1].to_vec()
    }
}

/// Derive a package module identity and its parent-directory module path for a file inside a
/// `faber.toml`-rooted package so relative imports within a package project enum/union variants
/// consistently with `radix-program` package analysis.
///
/// Files outside any package return `None`, preserving the legacy identity-less relative-import
/// behavior.
fn package_origin_for_path(
    session: &crate::driver::Session,
    target_path: &Path,
) -> Option<(InterfaceLibraryIdentity, Vec<String>)> {
    let package_root = crate::import_resolve::find_package_root_with_session(session, target_path)?;
    let manifest_path = package_root.join("faber.toml");
    let package = std::fs::read_to_string(manifest_path)
        .ok()
        .and_then(|manifest| toml::from_str::<toml::Value>(&manifest).ok())
        .and_then(|parsed| {
            parsed
                .get("package")?
                .get("name")?
                .as_str()
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
        });
    let module_path = module_segments_relative_to(&package_root, target_path);
    let parent_path = target_path
        .parent()
        .map_or_else(Vec::new, |parent| module_segments_relative_to(&package_root, parent));
    Some((
        InterfaceLibraryIdentity { provider: "package".to_owned(), package, module_path },
        parent_path,
    ))
}

/// Build a syntax-level [`FileInterface`] preserving parameter type access markers.
#[doc(hidden)]
pub fn file_interface_for_program(
    program: &Program,
    interner: &crate::lexer::Interner,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterface {
    file_interface_for_program_with_access_markers(program, interner, module_identity, true, None)
}

/// Build a syntax-level [`FileInterface`] preserving parameter type access markers and
/// canonicalizing scoped policy words using `locale_pack`.
#[doc(hidden)]
pub fn file_interface_for_program_with_locale(
    program: &Program,
    interner: &crate::lexer::Interner,
    module_identity: Option<&InterfaceLibraryIdentity>,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> FileInterface {
    file_interface_for_program_with_access_markers(program, interner, module_identity, true, locale_pack)
}

/// Build portable declaration metadata from a program and its matching interner, without analysis.
///
/// Visibility gating is separate from this representation: unmarked/internal declarations remain
/// available as nominal dependencies, but explicitly private declarations are excluded. Unsupported
/// declarations or signatures are skipped individually. Class/union builders can also omit an
/// unsupported member while retaining its owner. Constants have types but no folded values yet;
/// static-field defaults and tensor policy requirements are added after provider analysis.
///
/// `module_identity: None` retains name-based nominal lookup and suppresses enum/union variant
/// projection. `preserve_param_access_markers` controls type-level parameter access wrappers only;
/// parameter passing modes are always recorded independently.
fn file_interface_for_program_with_access_markers(
    program: &Program,
    interner: &crate::lexer::Interner,
    module_identity: Option<&InterfaceLibraryIdentity>,
    preserve_param_access_markers: bool,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> FileInterface {
    file_interface_for_program_with_origin(
        program,
        interner,
        module_identity,
        None,
        preserve_param_access_markers,
        locale_pack,
    )
}

fn file_interface_for_program_with_origin(
    program: &Program,
    interner: &crate::lexer::Interner,
    module_identity: Option<&InterfaceLibraryIdentity>,
    relative_base_path: Option<&[String]>,
    preserve_param_access_markers: bool,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> FileInterface {
    let mut interface = FileInterface::new();
    if let Some(identity) = module_identity {
        interface = interface.with_identity(identity.clone());
    }
    let nominal_kinds = nominal_kinds_for_program(program, interner);
    let ctx = SnapshotContext::for_program(
        program,
        interner,
        module_identity,
        relative_base_path,
        preserve_param_access_markers,
        locale_pack,
    );
    for stmt in &program.statements {
        // The interface is wider than the importable-name surface: a public callable may refer
        // to an unmarked local nominal. Retain that nominal for remapping without making its name
        // importable; the separate export/declaration tiers enforce visibility. An explicit
        // private annotation still excludes the declaration from this snapshot.
        if crate::semantic::passes::visibility_annotation::has_private_visibility_annotation(stmt, interner) {
            continue;
        }
        // A missing portable form must not poison unrelated exports from the same module.
        let Some(export) = file_export_from_stmt(stmt, interner, &nominal_kinds, &ctx) else {
            continue;
        };
        if matches!(stmt.kind, StmtKind::Func(_)) {
            let gates = unavailable_gates_from_annotations(&stmt.annotations, interner);
            if !gates.is_empty() {
                interface.unavailable.insert(export.name.clone(), gates);
            }
            if func_annotations_mark_air_lane(&stmt.annotations, interner) {
                interface.air_callables.insert(export.name.clone());
            }
            if let Some(role) = shader_contract_role_from_annotations(&stmt.annotations, interner) {
                interface
                    .shader_contract_roles
                    .insert(export.name.clone(), role);
            }
        }
        if let Some(dep) = deprecation_from_annotations(&stmt.annotations, interner) {
            interface.deprecated.insert(export.name.clone(), dep);
        }
        if let StmtKind::Class(decl) = &stmt.kind {
            use crate::file_interface::{InterfaceAssocSizeSupply, InterfaceAssocSizeSupplyRow};
            let rows = decl
                .members
                .iter()
                .filter_map(|member| {
                    let ClassMemberKind::ConstSize { name, init: Some(init) } = &member.kind else {
                        return None;
                    };
                    let supply = match &init.kind {
                        crate::syntax::ExprKind::Literal(
                            crate::syntax::Literal::Int(value) | crate::syntax::Literal::IntText { value, .. },
                        ) => InterfaceAssocSizeSupply::Literal(*value),
                        crate::syntax::ExprKind::Ident(ident)
                            if decl.type_params.iter().any(|param| {
                                param.kind == crate::syntax::GenericParamKind::Size && param.name.name == ident.name
                            }) =>
                        {
                            InterfaceAssocSizeSupply::ParamRef(interner.resolve(ident.name).to_owned())
                        }
                        _ => return None,
                    };
                    Some(InterfaceAssocSizeSupplyRow { name: interner.resolve(name.name).to_owned(), supply })
                })
                .collect();
            interface
                .assoc_size_supplies
                .insert(export.name.clone(), rows);
        }
        if let StmtKind::Interface(decl) = &stmt.kind {
            interface.assoc_size_requirements.insert(
                export.name.clone(),
                decl.sizes
                    .iter()
                    .map(|size| interner.resolve(size.name.name).to_owned())
                    .collect(),
            );
        }
        collect_member_deprecations_from_stmt(stmt, &export.name, interner, &mut interface);
        interface.insert(export);
    }
    if let Some(region) = &program.region {
        interface.module_deprecation = deprecation_from_annotations(&region.annotations, interner);
    }
    interface
}

fn deprecation_from_annotations(
    annotations: &[Annotation],
    interner: &crate::lexer::Interner,
) -> Option<crate::file_interface::InterfaceDeprecation> {
    annotations.iter().find_map(|annotation| {
        if let crate::syntax::AnnotationView::Valid(view) = crate::syntax::deprecation_view_strict(annotation) {
            Some(crate::file_interface::InterfaceDeprecation {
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

fn collect_member_deprecations_from_stmt(
    stmt: &Stmt,
    owner_name: &str,
    interner: &crate::lexer::Interner,
    interface: &mut FileInterface,
) {
    match &stmt.kind {
        StmtKind::Class(class) => {
            for member in &class.members {
                let Some(dep) = deprecation_from_annotations(&member.annotations, interner) else {
                    continue;
                };
                let member_name = match &member.kind {
                    ClassMemberKind::Field(field) => interner.resolve(field.name.name),
                    ClassMemberKind::ConstSize { name, .. } => interner.resolve(name.name),
                    ClassMemberKind::Method(method) => interner.resolve(method.name.name),
                };
                interface
                    .deprecated_members
                    .insert((owner_name.to_owned(), member_name.to_owned()), dep);
            }
        }
        StmtKind::Interface(iface) => {
            for method in &iface.methods {
                if let Some(dep) = deprecation_from_annotations(&method.annotations, interner) {
                    interface
                        .deprecated_members
                        .insert((owner_name.to_owned(), interner.resolve(method.name.name).to_owned()), dep);
                }
            }
        }
        StmtKind::Enum(decl) => {
            for member in &decl.members {
                if let Some(dep) = deprecation_from_annotations(&member.annotations, interner) {
                    interface
                        .deprecated_members
                        .insert((owner_name.to_owned(), interner.resolve(member.name.name).to_owned()), dep);
                }
            }
        }
        StmtKind::Union(decl) => {
            for variant in &decl.variants {
                if let Some(dep) = deprecation_from_annotations(&variant.annotations, interner) {
                    interface
                        .deprecated_members
                        .insert((owner_name.to_owned(), interner.resolve(variant.name.name).to_owned()), dep);
                }
            }
        }
        _ => {}
    }
}

/// Project recognized `@ nondum` gates in source order from sugar or braced annotations.
/// Missing target/reason values stay `None`; unrelated or unrecognized annotations contribute
/// nothing, so an empty result means this probe found no portable unavailability gates.
fn unavailable_gates_from_annotations(
    annotations: &[Annotation],
    interner: &crate::lexer::Interner,
) -> Vec<crate::file_interface::InterfaceUnavailable> {
    annotations
        .iter()
        .filter_map(|annotation| {
            let view = match &annotation.kind {
                AnnotationKind::Statement(stmt) => crate::syntax::nondum_from_stmt(stmt, interner),
                AnnotationKind::Braced(braced) => crate::syntax::braced_nondum_view(braced, interner),
                _ => None,
            }?;
            Some(crate::file_interface::InterfaceUnavailable {
                target: view
                    .target
                    .map(|symbol| interner.resolve(symbol).to_owned()),
                reason: view.ratio.map(|symbol| interner.resolve(symbol).to_owned()),
            })
        })
        .collect()
}

/// Copy authored source for the path CLI's source-preserving output. A source-less
/// artifact retains the driver's generated output instead of echoing an empty body.
fn peeled_source_body(name: &str, source: &str) -> Option<String> {
    match crate::driver::peel_raw_source(name, source) {
        Ok(peeled) => peeled.has_program.then(|| peeled.body.to_owned()),
        Err(_) => Some(source.to_owned()),
    }
}

/// Index local nominal declaration categories before walking signatures, allowing forward names.
/// Includes declarations regardless of visibility; unknown names are handled as guesses later.
fn nominal_kinds_for_program(
    program: &Program,
    interner: &crate::lexer::Interner,
) -> BTreeMap<String, InterfaceNominalKind> {
    let mut kinds = BTreeMap::new();
    for stmt in &program.statements {
        match &stmt.kind {
            StmtKind::Class(decl) => {
                kinds.insert(interner.resolve(decl.name.name).to_owned(), InterfaceNominalKind::Struct);
            }
            StmtKind::Enum(decl) => {
                kinds.insert(interner.resolve(decl.name.name).to_owned(), InterfaceNominalKind::Enum);
            }
            StmtKind::Union(decl) => {
                kinds.insert(interner.resolve(decl.name.name).to_owned(), InterfaceNominalKind::Enum);
            }
            StmtKind::Interface(decl) => {
                kinds.insert(interner.resolve(decl.name.name).to_owned(), InterfaceNominalKind::Interface);
            }
            _ => {}
        }
    }
    kinds
}

/// Dispatch declaration snapshotting; `None` means no supported export representation for this
/// statement, including failure to represent any required part of a callable or alias signature.
fn file_export_from_stmt(
    stmt: &Stmt,
    interner: &crate::lexer::Interner,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<FileExport> {
    match &stmt.kind {
        StmtKind::Func(decl) => func_export_from_stmt(stmt, decl, interner, nominal_kinds, ctx),
        StmtKind::Class(decl) => Some(class_export_from_stmt(stmt, decl, interner, nominal_kinds, ctx)),
        StmtKind::Enum(decl) => Some(enum_export_from_stmt(decl, interner, ctx)),
        StmtKind::Union(decl) => Some(union_export_from_stmt(decl, interner, nominal_kinds, ctx)),
        StmtKind::Interface(decl) => Some(interface_export_from_stmt(stmt, decl, interner, nominal_kinds, ctx)),
        StmtKind::TypeAlias(decl) => type_alias_export_from_stmt(decl, interner, nominal_kinds, ctx),
        StmtKind::Var(var) => var_export_from_stmt(var, interner, nominal_kinds, ctx),
        _ => None,
    }
}

/// Snapshot a callable signature, keeping type parameters symbolic and recording passing modes.
///
/// Any unsupported parameter, result, error type, or generic default drops this export. An omitted
/// result becomes `vacuum`; no error type means no alternate exit. Defaults mark parameters
/// optional but their expressions are not copied. Device/body posture comes from syntax; tensor
/// requirements remain empty until analyzed-provider enrichment.
fn func_export_from_stmt(
    stmt: &Stmt,
    decl: &crate::syntax::FuncDecl,
    interner: &crate::lexer::Interner,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<FileExport> {
    let name = interner.resolve(decl.name.name).to_owned();
    let type_param_names: BTreeSet<&str> = decl
        .type_params
        .iter()
        .map(|tp| interner.resolve(tp.name.name))
        .collect();
    let callable_type_params =
        interface_callable_params(&decl.type_params, interner, &type_param_names, nominal_kinds, ctx)?;
    let mut params = Vec::new();
    for param in &decl.params {
        params.push(InterfaceParam {
            ty: interface_parameter_type_from_type_expr(&param.ty, interner, &type_param_names, nominal_kinds, ctx)?,
            mode: semantic_param_mode(param.mode),
            optional: param.sponte || param.default.is_some(),
            sponte: param.sponte,
            axis: param.mode == AstParamMode::Axis,
            has_default: param.default.is_some(),
        });
    }
    let ret = match &decl.ret {
        Some(ret) => interface_type_from_type_expr(ret, interner, &type_param_names, nominal_kinds, ctx)?,
        None => InterfaceTypeSnapshot::Primitive(Primitive::Void),
    };
    let err = match &decl.err {
        Some(err_ty) => Some(Box::new(interface_type_from_type_expr(
            err_ty,
            interner,
            &type_param_names,
            nominal_kinds,
            ctx,
        )?)),
        None => None,
    };
    let is_async =
        decl.posture.is_async() || annotations_include_callable_family(&stmt.annotations, interner, "futura");
    let is_generator =
        decl.posture.is_stream() || annotations_include_callable_family(&stmt.annotations, interner, "cursor");
    let device = device_contract_from_stmt(stmt, decl, interner);
    Some(FileExport {
        name,
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: None,
            type_params: callable_type_params,
            params,
            ret: Box::new(ret),
            err,
            is_async,
            is_generator,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device,
            is_capturing: false,
            is_pure: decl
                .modifiers
                .iter()
                .any(|m| matches!(m, crate::syntax::FuncModifier::Pure)),
            is_readonly: decl
                .modifiers
                .iter()
                .any(|m| matches!(m, crate::syntax::FuncModifier::Unchanged)),
            is_static: decl
                .modifiers
                .iter()
                .any(|m| matches!(m, crate::syntax::FuncModifier::Static)),
        }),
    })
}

/// Snapshot a class's generic names, fields, methods, implemented contracts, and annotation role.
///
/// Unsupported fields, methods, or implemented contracts are omitted individually, not fatal to
/// the class export. Class type parameters are in scope for fields and methods; method parameters
/// extend that set. A field is required only when neither optional nor initialized in source, but
/// its portable default starts as `None`. Only analyzed static defaults are patched later.
fn class_export_from_stmt(
    stmt: &Stmt,
    decl: &ClassDecl,
    interner: &crate::lexer::Interner,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> FileExport {
    let name = interner.resolve(decl.name.name).to_owned();
    let class_type_param_names: BTreeSet<&str> = decl
        .type_params
        .iter()
        .map(|param| interner.resolve(param.name.name))
        .collect();
    let fields = decl
        .members
        .iter()
        .filter_map(|member| {
            let ClassMemberKind::Field(field) = &member.kind else {
                return None;
            };
            Some(InterfaceStructField {
                name: interner.resolve(field.name.name).to_owned(),
                ty: interface_type_from_type_expr(&field.ty, interner, &class_type_param_names, nominal_kinds, ctx)?,
                optional: field.sponte,
                required: !field.sponte && field.init.is_none(),
                default: None,
                modifier: field.modifier,
                visibility: member_visibility(&member.annotations, interner),
            })
        })
        .collect::<Vec<_>>();
    let methods = decl
        .members
        .iter()
        .filter_map(|member| {
            let ClassMemberKind::Method(method) = &member.kind else {
                return None;
            };
            let mut type_param_names: BTreeSet<&str> = method
                .type_params
                .iter()
                .map(|tp| interner.resolve(tp.name.name))
                .collect();
            type_param_names.extend(class_type_param_names.iter().copied());
            let callable_type_params =
                interface_callable_params(&method.type_params, interner, &type_param_names, nominal_kinds, ctx)?;
            let mut params = Vec::new();
            for param in &method.params {
                params.push(InterfaceParam {
                    ty: interface_parameter_type_from_type_expr(
                        &param.ty,
                        interner,
                        &type_param_names,
                        nominal_kinds,
                        ctx,
                    )?,
                    mode: semantic_param_mode(param.mode),
                    optional: param.sponte || param.default.is_some(),
                    sponte: param.sponte,
                    axis: param.mode == AstParamMode::Axis,
                    has_default: param.default.is_some(),
                });
            }
            let ret = match &method.ret {
                Some(ret) => interface_type_from_type_expr(ret, interner, &type_param_names, nominal_kinds, ctx)?,
                None => InterfaceTypeSnapshot::Primitive(Primitive::Void),
            };
            let err = match &method.err {
                Some(err_ty) => Some(Box::new(interface_type_from_type_expr(
                    err_ty,
                    interner,
                    &type_param_names,
                    nominal_kinds,
                    ctx,
                )?)),
                None => None,
            };
            let is_async = method.posture.is_async()
                || annotations_include_callable_family(&member.annotations, interner, "futura");
            let is_generator = method.posture.is_stream()
                || annotations_include_callable_family(&member.annotations, interner, "cursor");
            Some(InterfaceMethodExport {
                name: interner.resolve(method.name.name).to_owned(),
                callable: InterfaceCallable {
                    mutates_receiver: None,
                    type_params: callable_type_params,
                    params,
                    ret: Box::new(ret),
                    err,
                    is_async,
                    is_generator,
                    tensor_edge_policy_requirements: Vec::new(),
                    eligibility: None,
                    device: None,
                    is_capturing: false,
                    is_pure: method
                        .modifiers
                        .iter()
                        .any(|m| matches!(m, crate::syntax::FuncModifier::Pure)),
                    is_readonly: method
                        .modifiers
                        .iter()
                        .any(|m| matches!(m, crate::syntax::FuncModifier::Unchanged)),
                    is_static: method
                        .modifiers
                        .iter()
                        .any(|m| matches!(m, crate::syntax::FuncModifier::Static)),
                },
                visibility: match member_visibility(&member.annotations, interner) {
                    crate::syntax::MemberVisibility::Public => member_visibility(&method.annotations, interner),
                    visibility => visibility,
                },
                unavailable: unavailable_gates_from_annotations(&member.annotations, interner),
            })
        })
        .collect::<Vec<_>>();
    let annotation_contract = annotation_contract_from_stmt(stmt, decl, interner);
    let class_type_params: BTreeSet<&str> = decl
        .type_params
        .iter()
        .map(|tp| interner.resolve(tp.name.name))
        .collect();
    // A contract with no portable form is dropped: the importer then refuses
    // the genus for that slot (fail closed) instead of guessing.
    let implements = decl
        .implements
        .iter()
        .filter_map(|contract| contract_ref_snapshot(contract, interner, &class_type_params, nominal_kinds, ctx))
        .collect();
    FileExport {
        name: name.clone(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: annotations_include_callable_family(&stmt.annotations, interner, "json"),
            implements,
            name,
            params: interface_generic_params(&decl.type_params, interner, ctx),
            fields,
            methods,
            annotation_contract,
        }),
    }
}

/// Snapshot one implemented contract as a nominal, optionally applied to type arguments.
/// An unsupported argument returns `None`; an unrecognized base name retains a guessed nominal
/// kind for later remapping rather than claiming semantic resolution has succeeded.
fn contract_ref_snapshot(
    contract: &radix_syntax::ContractRefExpr,
    interner: &crate::lexer::Interner,
    type_params: &BTreeSet<&str>,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<InterfaceTypeSnapshot> {
    let base = nominal_snapshot(
        interner.resolve(contract.name.name),
        nominal_kinds,
        ctx.module_identity.as_ref(),
    );
    if contract.args.is_empty() {
        return Some(base);
    }
    let args = contract
        .args
        .iter()
        .map(|arg| {
            interface_type_from_type_expr(arg, interner, type_params, nominal_kinds, ctx)
                .map(crate::file_interface::InterfaceAppliedArg::Type)
        })
        .collect::<Option<Vec<_>>>()?;
    Some(InterfaceTypeSnapshot::Applied(Box::new(base), args))
}

/// Snapshot an enum name and, only with a module identity, its payload-free member names.
/// No methods, generic parameters, or shared fields are projected for this AST declaration kind.
fn enum_export_from_stmt(
    decl: &crate::syntax::EnumDecl,
    interner: &crate::lexer::Interner,
    ctx: &SnapshotContext,
) -> FileExport {
    let name = interner.resolve(decl.name.name).to_owned();
    // `ordo` members are unit variants: project their names so
    // consumers can reference `module.MEMBER` values and match them.
    // Only identity-bearing snapshots project; the identity-less
    // relative-import surface keeps the legacy empty-variant
    // fail-closed behavior.
    let variants = if ctx.module_identity.is_some() {
        decl.members
            .iter()
            .map(|member| InterfaceEnumVariant {
                name: interner.resolve(member.name.name).to_owned(),
                fields: Vec::new(),
            })
            .collect()
    } else {
        Vec::new()
    };
    FileExport {
        name: name.clone(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            name,
            // Plain enum declarations have no generic parameters in this AST representation.
            params: Vec::new(),
            methods: Vec::new(),
            variants,
            shared_fields: Vec::new(),
            radix_contract: None,
        }),
    }
}

/// Snapshot a tagged union's generic names and identity-backed variants/shared fields.
///
/// Without a module identity both field/variant collections stay empty. Unsupported field types
/// are omitted independently; their containing variant and the union remain. Payload/shared fields
/// are required/public in this snapshot, with no defaults or methods carried.
fn union_export_from_stmt(
    decl: &crate::syntax::UnionDecl,
    interner: &crate::lexer::Interner,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> FileExport {
    let name = interner.resolve(decl.name.name).to_owned();
    // Variant names and payloads let consumers resolve imported union patterns. Projection is
    // limited to identity-bearing snapshots; the name-only route retains an empty variant surface
    // rather than claiming payload information without canonical nominal registration.
    let (variants, shared_fields) = if ctx.module_identity.is_some() {
        let type_param_names: BTreeSet<&str> = decl
            .type_params
            .iter()
            .map(|tp| interner.resolve(tp.name.name))
            .collect();
        let variants = decl
            .variants
            .iter()
            .map(|variant| {
                let fields = variant
                    .fields
                    .iter()
                    .filter_map(|field| {
                        Some(InterfaceStructField {
                            name: interner.resolve(field.name.name).to_owned(),
                            ty: interface_type_from_type_expr(
                                &field.ty,
                                interner,
                                &type_param_names,
                                nominal_kinds,
                                ctx,
                            )?,
                            optional: false,
                            required: true,
                            default: None,
                            modifier: None,
                            visibility: crate::syntax::MemberVisibility::Public,
                        })
                    })
                    .collect::<Vec<_>>();
                InterfaceEnumVariant { name: interner.resolve(variant.name.name).to_owned(), fields }
            })
            .collect::<Vec<_>>();
        let shared_fields = decl
            .shared_fields
            .iter()
            .filter_map(|shared| {
                Some(InterfaceStructField {
                    name: interner.resolve(shared.field.name.name).to_owned(),
                    ty: interface_type_from_type_expr(
                        &shared.field.ty,
                        interner,
                        &type_param_names,
                        nominal_kinds,
                        ctx,
                    )?,
                    optional: false,
                    required: true,
                    default: None,
                    modifier: None,
                    visibility: crate::syntax::MemberVisibility::Public,
                })
            })
            .collect::<Vec<_>>();
        (variants, shared_fields)
    } else {
        (Vec::new(), Vec::new())
    };
    FileExport {
        name: name.clone(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            name,
            params: interface_generic_params(&decl.type_params, interner, ctx),
            methods: Vec::new(),
            variants,
            shared_fields,
            radix_contract: None,
        }),
    }
}

/// Snapshot a contract's generic names, supported method signatures, and recognized radix role.
/// Unsupported methods are omitted; an absent or invalid role annotation leaves `radix_contract`
/// unset. Variant/shared-field collections are empty because this is a contract, not a tagged
/// union.
fn interface_export_from_stmt(
    stmt: &Stmt,
    decl: &crate::syntax::InterfaceDecl,
    interner: &crate::lexer::Interner,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> FileExport {
    let name = interner.resolve(decl.name.name).to_owned();
    // Method signatures ride the interface so importers can implement the
    // contract and call it through a bound; the contract's own parameters stay
    // symbolic.
    let type_param_names: BTreeSet<&str> = decl
        .type_params
        .iter()
        .map(|tp| interner.resolve(tp.name.name))
        .collect();
    let methods = decl
        .methods
        .iter()
        .filter_map(|method| interface_method_from_ast(method, interner, &type_param_names, nominal_kinds, ctx))
        .collect();
    let radix_contract = stmt.annotations.iter().find_map(|annotation| {
        crate::semantic::radix_contract::role_from_ast(annotation, interner)
            .and_then(Result::ok)
            .map(|role| role.as_str().to_owned())
    });
    FileExport {
        name: name.clone(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name,
            params: interface_generic_params(&decl.type_params, interner, ctx),
            methods,
            variants: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract,
        }),
    }
}

/// Snapshot an alias without expanding it; its generic names remain symbolic in the body.
/// An unsupported body returns `None` for this alias rather than discarding sibling exports.
fn type_alias_export_from_stmt(
    decl: &crate::syntax::TypeAliasDecl,
    interner: &crate::lexer::Interner,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<FileExport> {
    let name = interner.resolve(decl.name.name).to_owned();
    let params = interface_generic_params(&decl.type_params, interner, ctx);
    let type_param_names: BTreeSet<&str> = decl
        .type_params
        .iter()
        .map(|param| interner.resolve(param.name.name))
        .collect();
    Some(FileExport {
        name: name.clone(),
        kind: FileExportKind::TypeAlias(InterfaceAliasExport {
            name,
            params,
            body: interface_type_from_type_expr(&decl.ty, interner, &type_param_names, nominal_kinds, ctx)?,
        }),
    })
}

/// Admit only explicitly typed immutable identifier bindings as constant-shaped exports.
/// Destructuring, mutable/untyped bindings, and unsupported types return `None`. The value slot is
/// intentionally empty until an analyzed provider supplies a representable folded constant.
fn var_export_from_stmt(
    var: &crate::syntax::VarDecl,
    interner: &crate::lexer::Interner,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<FileExport> {
    // Typed `fixum` consts ride the interface as value exports
    // (`module.CONST`), mirroring the package path's const library
    // items. Untyped or mutable declarations are left out.
    if var.mutability != crate::syntax::AstMutability::Immutable {
        return None;
    }
    let crate::syntax::BindingPattern::Ident(ident) = &var.binding else {
        return None;
    };
    let name = interner.resolve(ident.name).to_owned();
    let no_params = BTreeSet::new();
    Some(FileExport {
        name,
        kind: FileExportKind::Const(
            interface_type_from_type_expr(var.ty.as_ref()?, interner, &no_params, nominal_kinds, ctx)?,
            None,
        ),
    })
}

/// Translate passing posture independently of type access wrappers; `Axis` uses owned passing
/// here and retains its special posture in `InterfaceParam::axis` at each call site.
fn semantic_param_mode(mode: AstParamMode) -> SemanticParamMode {
    match mode {
        AstParamMode::Owned | AstParamMode::Axis => SemanticParamMode::Owned,
        AstParamMode::Ref => SemanticParamMode::Ref,
        AstParamMode::Mut => SemanticParamMode::MutRef,
        AstParamMode::From => SemanticParamMode::Move,
    }
}

fn canonicalize_policy_member(word: &str, locale_pack: Option<&crate::locale::LocalePack>) -> String {
    let key = match locale_pack {
        Some(pack) => pack.keyword_latin_key(word).unwrap_or(""),
        None => match word {
            "asc" => crate::lexer::KeywordId::Ascendens.canonical_key(),
            "desc" => crate::lexer::KeywordId::Descendens.canonical_key(),
            _ => word,
        },
    };
    match crate::lexer::KeywordId::from_canonical_key(key) {
        Some(
            id @ (crate::lexer::KeywordId::Summa
            | crate::lexer::KeywordId::Factum
            | crate::lexer::KeywordId::Maxima
            | crate::lexer::KeywordId::Minima
            | crate::lexer::KeywordId::Ascendens
            | crate::lexer::KeywordId::Descendens
            | crate::lexer::KeywordId::Inferior
            | crate::lexer::KeywordId::Superior),
        ) => id.canonical_key().to_owned(),
        _ => word.to_owned(),
    }
}

/// Preserve declaration generic names, kinds, order, portable defaults, and scoped policy domains.
fn interface_generic_params(
    params: &[crate::syntax::TypeParam],
    interner: &crate::lexer::Interner,
    ctx: &SnapshotContext,
) -> Vec<InterfaceGenericParam> {
    params
        .iter()
        .map(|param| InterfaceGenericParam {
            name: interner.resolve(param.name.name).to_owned(),
            kind: param.kind,
            default: match &param.default {
                Some(crate::syntax::GenericParamDefault::Size { value, .. }) => {
                    Some(InterfaceGenericParamDefault::Magnitudo(*value))
                }
                Some(crate::syntax::GenericParamDefault::Policy(member, _)) => {
                    Some(InterfaceGenericParamDefault::Via(if param.domain.is_some() {
                        interner.resolve(member.name).to_owned()
                    } else {
                        canonicalize_policy_member(interner.resolve(member.name), ctx.locale_pack.as_ref())
                    }))
                }
                Some(crate::syntax::GenericParamDefault::Type(_)) | None => None,
            },
            domain: match &param.domain {
                Some(crate::syntax::TypeParamDomain::Members(members)) => Some(
                    members
                        .iter()
                        .map(|member| interner.resolve(member.name).to_owned())
                        .collect(),
                ),
                Some(crate::syntax::TypeParamDomain::Named(ident)) => {
                    ctx.enum_members.get(interner.resolve(ident.name)).cloned()
                }
                None => None,
            },
            domain_named: matches!(param.domain, Some(crate::syntax::TypeParamDomain::Named(_))),
        })
        .collect()
}

/// Snapshot ordered callable generic descriptors with symbolic type defaults and literal sizes.
///
/// Constraints are not represented by this syntax path and stay `Any`; absent defaults stay
/// `None`. If a domain or type default has no portable snapshot, returns `None` for the entire
/// descriptor list so the enclosing callable is skipped rather than advertised with a different
/// contract.
fn interface_callable_params(
    params: &[crate::syntax::TypeParam],
    interner: &crate::lexer::Interner,
    type_param_names: &BTreeSet<&str>,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<Vec<InterfaceCallableParam>> {
    params
        .iter()
        .map(|param| {
            // A bounded parameter rides with its resolved member spellings; an
            // unresolvable Named enum drops the callable rather than advertising
            // the parameter as unrestricted.
            let domain = match &param.domain {
                Some(crate::syntax::TypeParamDomain::Named(ident)) => {
                    Some(ctx.enum_members.get(interner.resolve(ident.name))?.clone())
                }
                Some(crate::syntax::TypeParamDomain::Members(members)) => Some(
                    members
                        .iter()
                        .map(|member| interner.resolve(member.name).to_owned())
                        .collect(),
                ),
                None => None,
            };
            Some(InterfaceCallableParam {
                name: interner.resolve(param.name.name).to_owned(),
                kind: param.kind,
                constraint: InterfaceTypeParamConstraint::Any,
                default: match &param.default {
                    Some(crate::syntax::GenericParamDefault::Type(expr)) => {
                        Some(InterfaceGenericParamDefault::Typus(Box::new(interface_type_from_type_expr(
                            expr,
                            interner,
                            type_param_names,
                            nominal_kinds,
                            ctx,
                        )?)))
                    }
                    Some(crate::syntax::GenericParamDefault::Size { value, .. }) => {
                        Some(InterfaceGenericParamDefault::Magnitudo(*value))
                    }
                    Some(crate::syntax::GenericParamDefault::Policy(member, _)) => {
                        Some(InterfaceGenericParamDefault::Via(if param.domain.is_some() {
                            interner.resolve(member.name).to_owned()
                        } else {
                            canonicalize_policy_member(interner.resolve(member.name), ctx.locale_pack.as_ref())
                        }))
                    }
                    None => None,
                },
                domain,
                domain_named: matches!(param.domain, Some(crate::syntax::TypeParamDomain::Named(_))),
            })
        })
        .collect()
}

/// Treat type/name generic arguments as type syntax for the portable type walker.
/// A bare name is ambiguous in the AST, so reuse normal type-parameter/primitive/nominal handling.
/// Size and range arguments have no type snapshot here and return `None`.
fn interface_type_from_generic_arg(
    arg: &radix_syntax::GenericArgExpr,
    interner: &crate::lexer::Interner,
    type_params: &BTreeSet<&str>,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<InterfaceTypeSnapshot> {
    match arg {
        radix_syntax::GenericArgExpr::Type(ty) => {
            interface_type_from_type_expr(ty, interner, type_params, nominal_kinds, ctx)
        }
        radix_syntax::GenericArgExpr::Name(name) => {
            let ty = TypeExpr {
                nullable: false,
                mode: None,
                kind: TypeExprKind::Named(name.clone(), Vec::new()),
                builtin_head: None,
                span: name.span,
                form: radix_syntax::TypeFormLevel::LONG,
                iuncta_label: None,
            };
            interface_type_from_type_expr(&ty, interner, type_params, nominal_kinds, ctx)
        }
        radix_syntax::GenericArgExpr::Size(_)
        | radix_syntax::GenericArgExpr::Range(_)
        | radix_syntax::GenericArgExpr::Policy { .. }
        | radix_syntax::GenericArgExpr::PolicyInfer { .. } => None,
    }
}

/// Recognize a name or an unapplied named type for numeric-width/instant-precision markers.
/// Compound types and explicit size/range arguments are not marker spellings.
fn generic_arg_bare_name(arg: &radix_syntax::GenericArgExpr) -> Option<radix_syntax::Ident> {
    match arg {
        radix_syntax::GenericArgExpr::Name(name) => Some(name.clone()),
        radix_syntax::GenericArgExpr::Type(ty) => match &ty.kind {
            TypeExprKind::Named(name, params) if params.is_empty() => Some(name.clone()),
            _ => None,
        },
        radix_syntax::GenericArgExpr::Size(_)
        | radix_syntax::GenericArgExpr::Range(_)
        | radix_syntax::GenericArgExpr::Policy { .. }
        | radix_syntax::GenericArgExpr::PolicyInfer { .. } => None,
    }
}

/// Add a parameter-only access wrapper when policy preserves an authored type mode.
/// The general walker handles the underlying type; no mode or disabled preservation leaves it
/// unchanged. The wrapper's mutability comes from the semantic access-marker mapping.
fn interface_parameter_type_from_type_expr(
    ty: &TypeExpr,
    interner: &crate::lexer::Interner,
    type_params: &BTreeSet<&str>,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<InterfaceTypeSnapshot> {
    let snapshot = interface_type_from_type_expr(ty, interner, type_params, nominal_kinds, ctx)?;
    let Some(mode) = ty.mode.filter(|_| ctx.preserve_param_access_markers) else {
        return Some(snapshot);
    };
    let mutability = crate::semantic::access_marker_from_type_mode(mode).mutability();
    Some(InterfaceTypeSnapshot::Ref(mutability, Box::new(snapshot)))
}

/// Snapshot applied generic arguments for a nominal base, preserving declaration order and
/// argument kinds. `base` names the applied head for scoped-policy slot lookup; range and
/// inferred-policy arguments have no portable form and reject the enclosing snapshot.
fn interface_applied_args_from_generic_args(
    params: &[radix_syntax::GenericArgExpr],
    base: &str,
    interner: &crate::lexer::Interner,
    type_params: &BTreeSet<&str>,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<Vec<crate::file_interface::InterfaceAppliedArg>> {
    let mut applied_args = Vec::with_capacity(params.len());
    for (index, param) in params.iter().enumerate() {
        let arg = match param {
            radix_syntax::GenericArgExpr::Type(_) | radix_syntax::GenericArgExpr::Name(_) => {
                crate::file_interface::InterfaceAppliedArg::Type(interface_type_from_generic_arg(
                    param,
                    interner,
                    type_params,
                    nominal_kinds,
                    ctx,
                )?)
            }
            radix_syntax::GenericArgExpr::Size(size) => {
                crate::file_interface::InterfaceAppliedArg::Size(interface_index_snapshot(size, interner)?)
            }
            radix_syntax::GenericArgExpr::Policy { name, .. } => {
                let spelling = interner.resolve(name.name);
                let policy = if type_params.contains(spelling) {
                    crate::file_interface::InterfacePolicyArg::Param(spelling.to_owned())
                } else {
                    let slot = ctx
                        .policy_domain_slots
                        .get(base)
                        .and_then(|slots| slots.get(index))
                        .copied()
                        .flatten();
                    let value = if slot.is_some() {
                        spelling.to_owned()
                    } else {
                        canonicalize_policy_member(spelling, ctx.locale_pack.as_ref())
                    };
                    crate::file_interface::InterfacePolicyArg::Policy(value)
                };
                crate::file_interface::InterfaceAppliedArg::Via(policy)
            }
            radix_syntax::GenericArgExpr::Range(_) | radix_syntax::GenericArgExpr::PolicyInfer { .. } => {
                return None;
            }
        };
        applied_args.push(arg);
    }
    Some(applied_args)
}

/// Translate the supported type-syntax subset into portable, arena-independent interface types.
///
/// Requires the AST's interner, its in-scope generic names, and local nominal categories. This is
/// not semantic type inference: bare generics stay `Param`, recognized canonical primitives and
/// containers get structural forms, and unknown bare names become nominal guesses. Qualified
/// nominals use the first path segment's import identity and the last segment's type name, with
/// applied arguments snapshotted like local applied nominals. Unknown applied types return `None` rather than a guessed
/// application. Type access modes are handled only by the parameter-specific wrapper above.
///
/// Two-member unions with `nihil` become `Option`; larger unions remain explicit. Callable and
/// aggregate children must all snapshot successfully. Unsupported syntax or child/index failures
/// return `None` for the caller to omit the enclosing signature/member; no diagnostic is emitted.
fn interface_type_from_type_expr(
    ty: &TypeExpr,
    interner: &crate::lexer::Interner,
    type_params: &BTreeSet<&str>,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<InterfaceTypeSnapshot> {
    match &ty.kind {
        TypeExprKind::Named(name, params) => {
            let base = interner.resolve(name.name);
            let head = if type_params.contains(base) || nominal_kinds.contains_key(base) {
                None
            } else {
                ty.builtin_head
                    .map(radix_types::BuiltinTypeHead::from_syntax)
            };
            if params.is_empty() {
                // Callable type parameters must be Param, not guessed nominals.
                if type_params.contains(base) {
                    return Some(InterfaceTypeSnapshot::Param(base.to_owned()));
                }
                if let Some(prim) = head.and_then(super::interface_snapshot::interface_primitive_from_head) {
                    return Some(InterfaceTypeSnapshot::Primitive(prim));
                }
                // Bare raw-bits and numeric width markers (`b8`..`b512`, `i8`..`i512`,
                // `u8`..`u512`, `d64`, `f16`, `bf16`, `f32`, `f64`, `inf`) are locale-neutral
                // types, never nominals. Delegate to `numeric_width` so this AST snapshot
                // table cannot drift behind semantic type lowering (e.g. dropping `i128`
                // exports with `NominalTypeUnsupported { kind: Struct }`).
                if let Some(bits) = BitsWidth::from_marker(base) {
                    return Some(InterfaceTypeSnapshot::Bits(bits));
                }
                if let Some((prim, width)) = crate::semantic::numeric_width::standalone_width_type(base) {
                    return Some(InterfaceTypeSnapshot::SizedNumeric(prim, width));
                }
                return Some(nominal_snapshot(base, nominal_kinds, ctx.module_identity.as_ref()));
            }
            if params.len() == 1
                && head == Some(radix_types::BuiltinTypeHead::Collection(radix_types::CollectionKind::List))
            {
                let elem = interface_type_from_generic_arg(&params[0], interner, type_params, nominal_kinds, ctx)?;
                return Some(InterfaceTypeSnapshot::Array(Box::new(elem)));
            }
            if params.len() == 2
                && (head == Some(radix_types::BuiltinTypeHead::Collection(radix_types::CollectionKind::Map))
                    || base == "dictum")
            {
                let key = interface_type_from_generic_arg(&params[0], interner, type_params, nominal_kinds, ctx)?;
                let val = interface_type_from_generic_arg(&params[1], interner, type_params, nominal_kinds, ctx)?;
                return Some(InterfaceTypeSnapshot::Map(Box::new(key), Box::new(val)));
            }
            if params.len() == 1
                && head == Some(radix_types::BuiltinTypeHead::Collection(radix_types::CollectionKind::Set))
            {
                let elem = interface_type_from_generic_arg(&params[0], interner, type_params, nominal_kinds, ctx)?;
                return Some(InterfaceTypeSnapshot::Set(Box::new(elem)));
            }
            if params.len() == 1 {
                // Applied form `numerus<u32>` / `int<u32>` / `fractus<f32>` /
                // `float<f32>` (bare width markers are handled above).
                if let Some(width_ident) = generic_arg_bare_name(&params[0]) {
                    let width_name = interner.resolve(width_ident.name);
                    let family = match head {
                        Some(radix_types::BuiltinTypeHead::Primitive(Primitive::Int)) => Some(Primitive::Int),
                        Some(radix_types::BuiltinTypeHead::Primitive(Primitive::Float)) => Some(Primitive::Float),
                        _ => None,
                    };
                    if let Some(prim) = family
                        && let Ok(width) = NumericWidth::from_marker(width_name, prim)
                    {
                        return Some(InterfaceTypeSnapshot::SizedNumeric(prim, width));
                    }
                }
            }
            if params.len() == 1
                && head == Some(radix_types::BuiltinTypeHead::Primitive(Primitive::Instant))
                && let Some(marker_ident) = generic_arg_bare_name(&params[0])
                && let Ok(precision) = InstansPrecision::from_marker(interner.resolve(marker_ident.name))
            {
                return Some(InterfaceTypeSnapshot::SizedInstans(precision));
            }
            // Tuple type `iuncta<A, B, …>`. Callables returning tuples (and
            // signatures containing them) otherwise fail the whole export, so
            // the convert-path snapshot must carry the element list.
            if head == Some(radix_types::BuiltinTypeHead::Tuple) && params.len() >= 2 {
                let elements = params
                    .iter()
                    .map(|element| interface_type_from_generic_arg(element, interner, type_params, nominal_kinds, ctx))
                    .collect::<Option<Vec<_>>>()?;
                return Some(InterfaceTypeSnapshot::Tuple(elements));
            }
            if nominal_kinds.contains_key(base) {
                let mut applied_args = Vec::with_capacity(params.len());
                for (index, param) in params.iter().enumerate() {
                    let arg = match param {
                        radix_syntax::GenericArgExpr::Type(_) | radix_syntax::GenericArgExpr::Name(_) => {
                            crate::file_interface::InterfaceAppliedArg::Type(interface_type_from_generic_arg(
                                param,
                                interner,
                                type_params,
                                nominal_kinds,
                                ctx,
                            )?)
                        }
                        radix_syntax::GenericArgExpr::Size(size) => {
                            crate::file_interface::InterfaceAppliedArg::Size(interface_index_snapshot(size, interner)?)
                        }
                        radix_syntax::GenericArgExpr::Policy { name, .. } => {
                            let spelling = interner.resolve(name.name);
                            let policy = if type_params.contains(spelling) {
                                crate::file_interface::InterfacePolicyArg::Param(spelling.to_owned())
                            } else {
                                let slot = ctx
                                    .policy_domain_slots
                                    .get(base)
                                    .and_then(|slots| slots.get(index))
                                    .copied()
                                    .flatten();
                                let value = if slot.is_some() {
                                    spelling.to_owned()
                                } else {
                                    canonicalize_policy_member(spelling, ctx.locale_pack.as_ref())
                                };
                                crate::file_interface::InterfacePolicyArg::Policy(value)
                            };
                            crate::file_interface::InterfaceAppliedArg::Via(policy)
                        }
                        radix_syntax::GenericArgExpr::Range(_) | radix_syntax::GenericArgExpr::PolicyInfer { .. } => {
                            return None;
                        }
                    };
                    applied_args.push(arg);
                }
                return Some(InterfaceTypeSnapshot::Applied(
                    Box::new(nominal_snapshot(base, nominal_kinds, ctx.module_identity.as_ref())),
                    applied_args,
                ));
            }
            // Unknown applied form — fail this export only.
            None
        }
        TypeExprKind::Func(func) => {
            // Function-type reference (`(A, B) → Ret`), e.g. a closure-valued
            // parameter. Keep the callable contract so the export installs.
            let mut params = Vec::new();
            for param in &func.params {
                params.push(InterfaceParam {
                    ty: interface_parameter_type_from_type_expr(param, interner, type_params, nominal_kinds, ctx)?,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                });
            }
            let ret = interface_type_from_type_expr(&func.ret, interner, type_params, nominal_kinds, ctx)?;
            let err = match &func.err {
                Some(err_ty) => Some(Box::new(interface_type_from_type_expr(
                    err_ty,
                    interner,
                    type_params,
                    nominal_kinds,
                    ctx,
                )?)),
                None => None,
            };
            Some(InterfaceTypeSnapshot::Func(InterfaceCallable {
                mutates_receiver: None,
                type_params: Vec::new(),
                params,
                ret: Box::new(ret),
                err,
                is_async: false,
                is_generator: false,
                tensor_edge_policy_requirements: Vec::new(),
                eligibility: None,
                device: None,
                is_capturing: func.is_capturing,
                is_pure: func.is_pure,
                is_readonly: func.is_readonly,
                is_static: func.is_static,
            }))
        }
        TypeExprKind::AsyncCursor(item, alternate) => {
            let item = interface_type_from_type_expr(item, interner, type_params, nominal_kinds, ctx)?;
            let alternate = match alternate {
                Some(alternate) => interface_type_from_type_expr(alternate, interner, type_params, nominal_kinds, ctx)?,
                None => InterfaceTypeSnapshot::Primitive(Primitive::Never),
            };
            Some(InterfaceTypeSnapshot::AsyncCursor(Box::new(item), Box::new(alternate)))
        }
        TypeExprKind::PromiseFailable(success, alternate) => {
            let success = interface_type_from_type_expr(success, interner, type_params, nominal_kinds, ctx)?;
            let alternate = interface_type_from_type_expr(alternate, interner, type_params, nominal_kinds, ctx)?;
            Some(InterfaceTypeSnapshot::PromissumFailable(Box::new(success), Box::new(alternate)))
        }
        TypeExprKind::Qualified(path, params) => {
            let name = path.last().map(|segment| interner.resolve(segment.name))?;
            // The leading path segment is the importing module's binding for
            // the sibling module (`visus.Visus`); resolve it to the sibling's
            // canonical identity so the consumer binds the nominal through
            // its own canonical key.
            let qualifier_identity = path
                .first()
                .map(|segment| interner.resolve(segment.name))
                .and_then(|binding| ctx.bindings.get(binding))
                .cloned();
            let base = nominal_snapshot_qualified(name, nominal_kinds, qualifier_identity);
            if params.is_empty() {
                return Some(base);
            }
            // Qualified applied nominals (`quant.Bundle<size Out>`) occur in
            // provider signatures whose home is a sibling module the consumer
            // never imports directly. Dropping the whole export here left the
            // consumer with a dynamic receiver (E1127) in format-mode
            // analysis while check/run, which snapshot from analyzed
            // providers, resolved the same signature.
            let args =
                interface_applied_args_from_generic_args(params, name, interner, type_params, nominal_kinds, ctx)?;
            Some(InterfaceTypeSnapshot::Applied(Box::new(base), args))
        }
        TypeExprKind::Union(members) if members.len() == 2 => {
            let left = interface_type_from_type_expr(&members[0], interner, type_params, nominal_kinds, ctx)?;
            let right = interface_type_from_type_expr(&members[1], interner, type_params, nominal_kinds, ctx)?;
            match (left, right) {
                (InterfaceTypeSnapshot::Primitive(Primitive::None), other)
                | (other, InterfaceTypeSnapshot::Primitive(Primitive::None)) => {
                    Some(InterfaceTypeSnapshot::Option(Box::new(other)))
                }
                (left, right) => Some(InterfaceTypeSnapshot::Union(vec![left, right])),
            }
        }
        TypeExprKind::Union(members) if members.len() > 2 => {
            let mut parts = Vec::new();
            for member in members {
                parts.push(interface_type_from_type_expr(
                    member,
                    interner,
                    type_params,
                    nominal_kinds,
                    ctx,
                )?);
            }
            Some(InterfaceTypeSnapshot::Union(parts))
        }
        TypeExprKind::Vector(element, figura) => {
            let width = match figura {
                ShapeExpr::Tuple(dims) if dims.len() == 1 => &dims[0],
                ShapeExpr::Tuple(_) => return None,
                other => other,
            };
            Some(InterfaceTypeSnapshot::Vector(
                Box::new(interface_type_from_type_expr(
                    element,
                    interner,
                    type_params,
                    nominal_kinds,
                    ctx,
                )?),
                interface_index_snapshot(width, interner)?,
            ))
        }
        TypeExprKind::Matrix(element, figura) => Some(InterfaceTypeSnapshot::Matrix(
            Box::new(interface_type_from_type_expr(
                element,
                interner,
                type_params,
                nominal_kinds,
                ctx,
            )?),
            interface_index_snapshot(figura, interner)?,
        )),
        TypeExprKind::Tensor(element, figura) => Some(InterfaceTypeSnapshot::Tensor(
            Box::new(interface_type_from_type_expr(
                element,
                interner,
                type_params,
                nominal_kinds,
                ctx,
            )?),
            interface_index_snapshot(figura, interner)?,
        )),
        TypeExprKind::Sparse(element, figura) => Some(InterfaceTypeSnapshot::Sparsa(
            Box::new(interface_type_from_type_expr(
                element,
                interner,
                type_params,
                nominal_kinds,
                ctx,
            )?),
            interface_index_snapshot(figura, interner)?,
        )),
        TypeExprKind::Atomic(element) => Some(InterfaceTypeSnapshot::Atomic(Box::new(interface_type_from_type_expr(
            element,
            interner,
            type_params,
            nominal_kinds,
            ctx,
        )?))),
        _ => None,
    }
}

/// Snapshot a type-level index expression (`vector` width / `matrix` shape).
///
/// Mirrors the analysis-side `snapshot_interface_index`: declared `size`
/// parameters remain symbolic, affine offsets and exact constant division
/// retain structured nodes, and `[R, C]` shapes remain tuples. Concrete
/// arithmetic is folded only after natural-range and exactness checks. `None` rejects inference
/// holes, negative/whole-shape lifts, zero or inexact literal division, and arithmetic overflow;
/// symbolic division remains structured for later semantic handling.
fn interface_index_snapshot(figura: &ShapeExpr, interner: &crate::lexer::Interner) -> Option<InterfaceIndexSnapshot> {
    match figura {
        ShapeExpr::Literal(value) => Some(InterfaceIndexSnapshot::Literal(*value)),
        ShapeExpr::Var(ident) => Some(InterfaceIndexSnapshot::Param(interner.resolve(ident.name).to_owned())),
        ShapeExpr::Proj { symbol, .. } => Some(InterfaceIndexSnapshot::Param(interner.resolve(*symbol).to_owned())),
        ShapeExpr::Add(_, _) | ShapeExpr::Subtract(_, _) => {
            let mut offset = 0i128;
            let base = interface_figura_affine_base(figura, &mut offset)?;
            let base = interface_index_snapshot(base, interner)?;
            match base {
                InterfaceIndexSnapshot::Literal(value) => {
                    let value = i128::from(value).checked_add(offset)?;
                    Some(InterfaceIndexSnapshot::Literal(u64::try_from(value).ok()?))
                }
                base if offset == 0 => Some(base),
                base => Some(InterfaceIndexSnapshot::Affine { base: Box::new(base), offset }),
            }
        }
        ShapeExpr::AddExpr(_, _) | ShapeExpr::SubtractExpr(_, _) => None,
        ShapeExpr::Divide(value, divisor) => {
            if *divisor == 0 {
                return None;
            }
            let numerator = interface_index_snapshot(value, interner)?;
            match numerator {
                InterfaceIndexSnapshot::Literal(value) if value % *divisor == 0 => {
                    Some(InterfaceIndexSnapshot::Literal(value / *divisor))
                }
                InterfaceIndexSnapshot::Literal(_) => None,
                numerator => Some(InterfaceIndexSnapshot::Divide { numerator: Box::new(numerator), divisor: *divisor }),
            }
        }
        ShapeExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| interface_index_snapshot(dim, interner))
            .collect::<Option<Vec<_>>>()
            .map(InterfaceIndexSnapshot::Tuple),
        ShapeExpr::Lift(lift) => match &**lift {
            // A spelled size lift snapshots like its payload: a literal
            // folds and a name stays symbolic (same as `Var`).
            radix_syntax::LiftExtent::Literal(value) => Some(InterfaceIndexSnapshot::Literal(*value)),
            radix_syntax::LiftExtent::Infer => None,
            radix_syntax::LiftExtent::Name(ident) => {
                Some(InterfaceIndexSnapshot::Param(interner.resolve(ident.name).to_owned()))
            }
            radix_syntax::LiftExtent::Proj { symbol, .. } => {
                Some(InterfaceIndexSnapshot::Param(interner.resolve(*symbol).to_owned()))
            }
            // Negative literals are rejected at resolve; whole-shape lifts
            // occur only in call type arguments, never in signatures.
            radix_syntax::LiftExtent::Negative { .. } | radix_syntax::LiftExtent::Shape(_) => None,
            radix_syntax::LiftExtent::Paren(inner) => interface_index_snapshot(inner, interner),
        },
        ShapeExpr::Range(range) => {
            let to_end = |bound: &crate::syntax::RangeBoundExpr| match bound {
                crate::syntax::RangeBoundExpr::Literal { value, .. } => Some(radix_types::RangeEnd::Value(*value)),
                crate::syntax::RangeBoundExpr::Unbounded { negative: true, .. } => Some(radix_types::RangeEnd::NegInf),
                crate::syntax::RangeBoundExpr::Unbounded { negative: false, .. } => Some(radix_types::RangeEnd::PosInf),
                crate::syntax::RangeBoundExpr::Name { .. }
                | crate::syntax::RangeBoundExpr::Affine { .. }
                | crate::syntax::RangeBoundExpr::Float { .. } => None,
            };
            let low = to_end(&range.lo)?;
            let high = to_end(&range.hi)?;
            let inclusive = matches!(range.kind, crate::syntax::RangeKind::Inclusive);
            let (min, max) = radix_types::resolve_ranged_list(low, high, inclusive).ok()?;
            Some(InterfaceIndexSnapshot::LengthRange { min, max, inclusive })
        }
        ShapeExpr::Infer => None,
    }
}

/// Peel nested additions/subtractions into a checked signed offset and return the residual base.
/// Mutates the caller's accumulator; overflow returns `None`, so callers must discard that partial
/// offset on failure. Natural-range validation happens after combining it with any literal base.
fn interface_figura_affine_base<'a>(figura: &'a ShapeExpr, offset: &mut i128) -> Option<&'a ShapeExpr> {
    match figura {
        ShapeExpr::Add(value, amount) => {
            *offset = offset.checked_add(i128::from(*amount))?;
            interface_figura_affine_base(value, offset)
        }
        ShapeExpr::Subtract(value, amount) => {
            *offset = offset.checked_sub(i128::from(*amount))?;
            interface_figura_affine_base(value, offset)
        }
        _ => Some(figura),
    }
}

/// Preserve a local nominal's exact category and optional module identity.
/// Unknown names use `Struct` with `kind_guessed: true` and no identity, allowing remapping to
/// distinguish an unverified syntax guess from an authoritative local declaration.
fn nominal_snapshot(
    name: &str,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> InterfaceTypeSnapshot {
    let is_local = nominal_kinds.contains_key(name);
    InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
        kind: nominal_kinds
            .get(name)
            .copied()
            .unwrap_or(InterfaceNominalKind::Struct),
        name: name.to_owned(),
        identity: if is_local { module_identity.cloned() } else { None },
        // Local names have an exact kind; names the module does not declare
        // locally fall back to a Struct guess (kind_guessed).
        kind_guessed: !is_local,
    })
}

/// Nominal snapshot for a module-qualified type reference: the nominal belongs
/// to the qualifier target's module, so the snapshot carries that module's
/// identity when the exporting module's import binding resolves (else the
/// legacy name-keyed path applies). The kind of a qualified name is a guess
/// unless it happens to match a locally-declared name.
fn nominal_snapshot_qualified(
    name: &str,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    qualifier_identity: Option<InterfaceLibraryIdentity>,
) -> InterfaceTypeSnapshot {
    InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
        kind: nominal_kinds
            .get(name)
            .copied()
            .unwrap_or(InterfaceNominalKind::Struct),
        name: name.to_owned(),
        identity: qualifier_identity,
        kind_guessed: !nominal_kinds.contains_key(name),
    })
}

/// Shared syntax-only parse and its owning symbol arena for namespace/interface discovery.
///
/// Both values come from one successful discovery parse; neither proves semantic validity. Cache
/// users borrow them together and must not rewrite bindings in the shared AST. Spans are relative
/// to the peeled body, and this cell carries no raw-source prefix offset or parse diagnostics.
pub(crate) struct NamespaceParseCell {
    /// Untyped syntax used for export surfaces and transitive-import scanning.
    pub(crate) program: Program,
    /// Owner of every symbol in `program`; symbols from another cell are not interchangeable.
    pub(crate) interner: crate::lexer::Interner,
}

/// Reuse a discovery parse, including a cached failure, within one session's memo scope.
///
/// `source` is caller-supplied raw text; no file is read at `path`. Callers select `code_pack`
/// before entering here, including any target frontmatter/package fallback policy. `None` asks the
/// parser probe to load English from development-default configuration, not the session's loader,
/// and remains a distinct memo key from a supplied English pack ID.
///
/// Import-target discovery and the transitive-interface walk share the same `Rc` for a successful
/// `(supplied pack ID, lexically normalized path)` key. There is no canonical-path alias here and
/// no source/configuration hash. A hit ignores the new `source` argument, so source, pack contents,
/// and default lookup policy must stay stable within the run. Returns and memoizes `None` on peel,
/// default-pack load, lex, or parse failure; a later call does not retry that key. Callers decide
/// whether failure becomes an import-site diagnostic or an omitted transitive interface; this
/// probe emits none.
pub(crate) fn namespace_parse_for_file(
    session: &crate::driver::Session,
    path: &Path,
    source: &str,
    code_pack: ReaderPackRef<'_>,
) -> Option<std::rc::Rc<NamespaceParseCell>> {
    let key = (code_pack.map(|pack| pack.metadata.id.clone()), lexical_normalized_path(path));
    if let Some(hit) = session.memos.namespace_parses.borrow().get(&key) {
        return hit.clone();
    }
    let parsed = parse_program_for_namespace_exports_with_config(
        &path.display().to_string(),
        source,
        code_pack,
        &session.config,
    )
    .map(|(program, interner)| std::rc::Rc::new(NamespaceParseCell { program, interner }));
    session
        .memos
        .namespace_parses
        .borrow_mut()
        .insert(key, parsed.clone());
    parsed
}

/// Peel and parse a raw source string solely for discovery, discarding detailed diagnostics.
///
/// `name` labels peeling errors, but does not trigger source I/O. Frontmatter is removed, not used
/// for reader selection here: the caller supplies a resolved pack. With no pack, this probe loads
/// the driver's English default through a fresh `Config::default()`, independently of any caller
/// session's locale root/loader. An already-peeled body with no frontmatter is also accepted.
///
/// Returns matching untyped AST/interner state only when lexing and parsing report success and a
/// program exists; an empty program is valid. Peel/default-pack/lex/parse failure returns `None`.
/// Recovered error-bearing trees are deliberately rejected rather than published as usable
/// import surfaces. No diagnostics or frontmatter offsets are carried to the caller; semantic
/// analysis and the driver's raw-file location adjustment remain separate.
#[cfg(test)]
fn parse_program_for_namespace_exports(
    name: &str,
    source: &str,
    code_pack: ReaderPackRef<'_>,
) -> Option<(Program, crate::lexer::Interner)> {
    parse_program_for_namespace_exports_with_config(name, source, code_pack, &crate::driver::Config::default())
}

#[cfg(test)]
thread_local! {
    pub(crate) static DISCOVERY_PARSE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn parse_program_for_namespace_exports_with_config(
    name: &str,
    source: &str,
    code_pack: ReaderPackRef<'_>,
    config: &crate::driver::Config,
) -> Option<(Program, crate::lexer::Interner)> {
    #[cfg(test)]
    DISCOVERY_PARSE_COUNT.with(|count| count.set(count.get() + 1));
    let peeled = crate::driver::peel_raw_source(name, source).ok()?;
    let lex_result = if let Some(pack) = code_pack {
        crate::lexer::lex_with_locale_pack(peeled.body, pack)
    } else {
        let pack = crate::driver::default_code_pack(config).ok()?;
        crate::lexer::lex_with_locale_pack(peeled.body, &pack)
    };
    if !lex_result.success() {
        return None;
    }

    let edition = crate::driver::resolve_peeled_edition_for_config(config, &peeled, name, &mut Vec::new()).ok()?;
    let parse_result = crate::parser::parse_with_options(
        lex_result,
        crate::parser::ParseOptions { allow_bodyless_functions: config.allow_bodyless_functions, edition },
    );
    if !parse_result.success() {
        return None;
    }

    let crate::parser::ParseResult { program, interner, .. } = parse_result;
    Some((program?, interner))
}

/// Import resolution is owned by `crate::import_resolve`; retain this path for program callers.
pub(crate) use crate::import_resolve::resolve_namespace_import;

/// Snapshot a bodyless contract method using the contract's in-scope generic names.
/// Unsupported signature types drop this method; absent result/error types become `vacuum`/`None`.
/// No method-specific generic descriptors, device contract, or unavailable gates are projected.
fn interface_method_from_ast(
    method: &crate::syntax::InterfaceMethod,
    interner: &crate::lexer::Interner,
    type_param_names: &BTreeSet<&str>,
    nominal_kinds: &BTreeMap<String, InterfaceNominalKind>,
    ctx: &SnapshotContext,
) -> Option<InterfaceMethodExport> {
    let mut params = Vec::new();
    for param in &method.params {
        params.push(InterfaceParam {
            ty: interface_parameter_type_from_type_expr(&param.ty, interner, type_param_names, nominal_kinds, ctx)?,
            mode: semantic_param_mode(param.mode),
            optional: param.sponte || param.default.is_some(),
            sponte: param.sponte,
            axis: param.mode == AstParamMode::Axis,
            has_default: param.default.is_some(),
        });
    }
    let ret = match &method.ret {
        Some(ret) => interface_type_from_type_expr(ret, interner, type_param_names, nominal_kinds, ctx)?,
        None => InterfaceTypeSnapshot::Primitive(Primitive::Void),
    };
    let err = match &method.err {
        Some(err_ty) => Some(Box::new(interface_type_from_type_expr(
            err_ty,
            interner,
            type_param_names,
            nominal_kinds,
            ctx,
        )?)),
        None => None,
    };
    Some(InterfaceMethodExport {
        name: interner.resolve(method.name.name).to_owned(),
        callable: InterfaceCallable {
            mutates_receiver: None,
            type_params: Vec::new(),
            params,
            ret: Box::new(ret),
            err,
            is_async: method.posture.is_async()
                || annotations_include_callable_family(&method.annotations, interner, "futura"),
            is_generator: method.posture.is_stream()
                || annotations_include_callable_family(&method.annotations, interner, "cursor"),
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: method
                .modifiers
                .iter()
                .any(|m| matches!(m, crate::syntax::FuncModifier::Pure)),
            is_readonly: method
                .modifiers
                .iter()
                .any(|m| matches!(m, crate::syntax::FuncModifier::Unchanged)),
            is_static: method
                .modifiers
                .iter()
                .any(|m| matches!(m, crate::syntax::FuncModifier::Static)),
        },
        visibility: crate::syntax::MemberVisibility::Public,
        unavailable: Vec::new(),
    })
}

/// Recognize dedicated posture annotations and canonical statement/braced family names.
/// The caller supplies the canonical family spelling; no reader-locale resolution occurs here.
fn annotations_include_callable_family(
    annotations: &[Annotation],
    interner: &crate::lexer::Interner,
    family: &str,
) -> bool {
    annotations.iter().any(|annotation| match &annotation.kind {
        AnnotationKind::Future => family == "futura",
        AnnotationKind::Cursor => family == "cursor",
        AnnotationKind::Kernel(_) => family == "nucleum",
        AnnotationKind::Statement(stmt) => interner.resolve(stmt.name.name) == family,
        AnnotationKind::Braced(braced) => interner.resolve(braced.name.name) == family,
        _ => false,
    })
}

/// Device contract for one exported function declaration.
///
/// The import link carries the device fact and the body channel together:
/// an `@ nucleum` (or the reader-locale `@ kernel` spelling) sets
/// the kernel role, the `@ publica` tier sets launch visibility, and a missing
/// declaration body is an explicit [`InterfaceBodyChannel::Missing`] — never
/// a silent signature-only export. No kernel annotation returns `None`.
fn device_contract_from_stmt(
    stmt: &Stmt,
    decl: &crate::syntax::FuncDecl,
    interner: &crate::lexer::Interner,
) -> Option<InterfaceDeviceContract> {
    let bears_entry = stmt
        .annotations
        .iter()
        .any(|annotation| matches!(annotation.kind, AnnotationKind::Kernel(_)));
    if !bears_entry {
        return None;
    }
    let role = InterfaceDeviceRole::Kernel;
    let visibility = if matches!(
        crate::semantic::passes::visibility_annotation::statement_export_tier(stmt, interner),
        Some(VisibilityTier::Public)
    ) {
        InterfaceDeviceVisibility::Public
    } else {
        InterfaceDeviceVisibility::Private
    };
    let body = if decl.body.is_some() {
        InterfaceBodyChannel::Source
    } else {
        InterfaceBodyChannel::Missing
    };
    Some(InterfaceDeviceContract { role, visibility, body })
}

/// Project an `annotatio`-marked class as a portable annotation target and supported field schema.
///
/// The first marker selects the target, defaulting to `functio` if its payload cannot be read.
/// Supported scalar fields become optional for `sponte`, a `nihil` union member, or any
/// initializer; unsupported fields are omitted. The syntax path leaves `qualified_identity: None`
/// for later semantic identity installation. A class without a marker returns `None`.
fn annotation_contract_from_stmt(
    stmt: &Stmt,
    decl: &ClassDecl,
    interner: &crate::lexer::Interner,
) -> Option<InterfaceAnnotationContract> {
    let marker = stmt
        .annotations
        .iter()
        .find(|annotation| is_annotatio(annotation, interner))?;
    let target = annotatio_target(marker, interner).unwrap_or_else(|| "functio".to_owned());
    let fields = decl
        .members
        .iter()
        .filter_map(|member| {
            let ClassMemberKind::Field(field) = &member.kind else {
                return None;
            };
            let (ty, optional_union) = contract_field_type_spelling(&field.ty, interner)?;
            Some(InterfaceAnnotationContractField {
                name: interner.resolve(field.name.name).to_owned(),
                ty,
                optional: field.sponte || optional_union || field.init.is_some(),
            })
        })
        .collect();
    Some(InterfaceAnnotationContract { target, fields, qualified_identity: None })
}

/// Recognize canonical `annotatio` in statement/braced syntax, without interpreting its payload.
fn is_annotatio(annotation: &Annotation, interner: &crate::lexer::Interner) -> bool {
    match &annotation.kind {
        AnnotationKind::Braced(braced) => interner.resolve(braced.name.name) == "annotatio",
        AnnotationKind::Statement(stmt) => interner.resolve(stmt.name.name) == "annotatio",
        _ => false,
    }
}

/// Read a braced `target` or use `functio` for empty markers and missing/unreadable braced values.
/// Nonempty statement arguments are not decoded and return `None` for the caller's default.
fn annotatio_target(annotation: &Annotation, interner: &crate::lexer::Interner) -> Option<String> {
    match &annotation.kind {
        AnnotationKind::Statement(stmt) if stmt.args.is_empty() => Some("functio".to_owned()),
        AnnotationKind::Braced(braced) if braced.fields.is_empty() => Some("functio".to_owned()),
        AnnotationKind::Braced(braced) => braced
            .fields
            .iter()
            .find(|field| {
                AnnotationFieldKey::from_symbol(field.name.name, interner) == Some(AnnotationFieldKey::Target)
            })
            .and_then(|field| radix_semantic::AnnotationAttachmentTarget::from_field_value(&field.value, interner))
            .map(|target| target.as_str().to_owned())
            .or_else(|| Some("functio".to_owned())),
        _ => None,
    }
}

/// Admit a known scalar contract-field spelling, optionally unioned with `nihil`.
/// Returns the scalar spelling and whether `nihil` occurred. A union must contain exactly one
/// recognized non-`nihil` member; compound types, multiple scalar members, and unknown names fail.
fn contract_field_type_spelling(ty: &TypeExpr, interner: &crate::lexer::Interner) -> Option<(String, bool)> {
    match &ty.kind {
        TypeExprKind::Named(name, params) if params.is_empty() => {
            let text = interner.resolve(name.name);
            ContractFieldType::from_type_name(text).map(|_ty| (text.to_owned(), false))
        }
        TypeExprKind::Union(members) => {
            let mut core = None;
            let mut saw_nihil = false;
            for member in members {
                match &member.kind {
                    TypeExprKind::Named(name, params) if params.is_empty() => {
                        let text = interner.resolve(name.name);
                        if text == "nihil" {
                            saw_nihil = true;
                        } else if ContractFieldType::from_type_name(text).is_some() {
                            if core.is_some() {
                                return None;
                            }
                            core = Some(text.to_owned());
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            core.map(|ty| (ty, saw_nihil))
        }
        _ => None,
    }
}

/// Reject slash-delimited parent traversal, Unix absolute paths, and drive-like `x:` prefixes.
///
/// Shared by direct and transitive discovery before resolver I/O. This is a spelling guard, not
/// filesystem containment or complete import validation; the resolver owns canonical containment
/// and semantic `validate_import_paths` owns diagnostics. Form admission is separate below.
fn import_path_shape_allowed(path: &str) -> bool {
    !(path == ".."
        || path.starts_with("../")
        || path.contains("/../")
        || path.ends_with("/..")
        || path.starts_with('/')
        || path.chars().nth(1) == Some(':'))
}

/// Split exactly one colon with nonempty provider/module parts, without validating either part.
/// Used to distinguish structured provider-resolution failures from silent non-provider misses.
fn provider_segments(path: &str) -> Option<(&str, &str)> {
    path.split_once(':')
        .filter(|(provider, module)| !provider.is_empty() && !module.is_empty() && !module.contains(':'))
}

/// Admit direct-discovery forms after the shared traversal/absolute guard.
/// Accepts `./`, one nonempty provider colon, or any `§` prefix when templates are configured.
/// This does not validate a template's name, holes, or contents, nor provider identifier syntax;
/// those remain resolver/semantic checks. Bare source-root forms are not direct-discovery inputs.
fn import_contract_path_allowed(path: &str, templates: Option<&BTreeMap<String, String>>) -> bool {
    if !import_path_shape_allowed(path) {
        return false;
    }
    if path.starts_with('§') {
        return templates.is_some();
    }
    if let Some((provider, module)) = path.split_once(':')
        && !provider.is_empty()
        && !module.is_empty()
        && !module.contains(':')
    {
        return true;
    }
    if path.starts_with("./") {
        return true;
    }
    false
}

#[cfg(test)]
#[path = "compile_test.rs"]
mod tests;
