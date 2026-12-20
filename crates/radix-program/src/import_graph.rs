//! Package import routing, local-cycle diagnostics, and mounted CLI composition.
//!
//! [`crate::analyze`] supplies a discovered [`PackageSpec`], parsed [`PackageFile`] values with
//! matching interners, and an explicit [`LibraryResolver`]. Routing produces an
//! [`ImportResolution`] without loading source bodies. Source parsing lives in
//! [`crate::source_files`], library expansion in [`crate::library`], and dependency ordering and
//! the final analyzed graph in `analyze`.
//!
//! Library lookup precedes local lookup; an interface belonging to this package re-enters the local
//! graph rather than being analyzed again as a library. Kernel-only and test-source imports are
//! refused. Relative/source-root candidates undergo canonical package/template-root containment;
//! direct template imports instead guard only their suffix against lexical traversal. Returned
//! local keys are lexically normalized, not canonical identities: callers must use the same path
//! spelling for loaded files and `spec.entry`, and keep filesystem layouts stable during loading.
//!
//! Cycle detection rebuilds only local edges without a library resolver; it is not validation of
//! the complete provider graph. CLI composition consumes already loaded local wildcard imports,
//! producing root dispatch metadata and per-module analysis metadata, not generated dispatch code.
//! Both operate on parsed syntax before module semantic analysis, with body-relative import spans.
//!
//! Filesystem existence, canonicalization, package-root, and library-manifest probes can occur;
//! this module writes no files, launches no processes, and neither renders nor reports diagnostics.
//! Routing distinguishes unhandled/missing candidates from hard failures; a library error never
//! falls back to local lookup. CLI diagnostics accumulate, but any error suppresses the whole plan.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::discovery::PackageSpec;
use crate::library::{LibraryResolveError, LibraryResolver, ResolvedLibraryModule};
use crate::{LibraryImportBinding, PackageFile};
use radix_module::contains_path_traversal;
use radix_module::diagnostics::Diagnostic;
use radix_module::lexer::{Interner, Span, TokenKind};
use radix_module::syntax::{AnnotationKind, ImportDecl, ImportKind, StmtKind};

use crate::paths::normalize_path;
use radix_module::diagnostics::DiagnosticConvert;

/// CLI metadata to install on the root and mounted modules during package analysis.
///
/// This is a composition plan over parsed sources, not emitted command-dispatch code. Package
/// analysis supplies each mounted program to its module's semantic analysis and installs the
/// composed root program on the analyzed entry. It does not merge the modules' symbol arenas.
/// `MountPlan::default()` represents no root CLI and no mounted programs.
#[derive(Default)]
pub struct MountPlan {
    /// Root CLI including mounted commands; `None` means no entry/root CLI was available.
    pub root_cli: Option<radix_module::cli::CliProgram>,
    /// Mounted CLI programs keyed by loaded module path, with root globals inherited.
    /// Command spans still refer to the mounted file; only command clones in `root_cli` receive
    /// module-path identities. Map iteration is path-ordered, not mount-ordered.
    /// Empty means no mounted program was retained. Repeated mounts of a path replace this entry,
    /// although their commands have each been appended to `root_cli`.
    pub module_cli: BTreeMap<PathBuf, radix_module::cli::CliProgram>,
}

/// Parsed logical command prefix and local wildcard alias, retaining the annotation's error span.
struct MountSpec {
    prefix: Vec<String>,
    alias: String,
    span: Span,
}

/// Compose the entry CLI with modules mounted through root `@ imperia` annotations.
///
/// `files` must contain successfully parsed programs and matching interners, with unique normalized
/// paths consistent with `spec`. Mounts refer only to loaded package-local wildcard aliases;
/// this function does not load new sources or consult a library resolver. Provider-qualified
/// self-imports therefore do not supply mount aliases, even if package loading routes them locally.
/// Root globals are copied into mounted programs, while root-facing command clones receive the
/// target module's identity. Any nonempty resulting command list selects subcommand mode.
///
/// If the entry is absent, or CLI analysis yields no root program and no error, returns an empty
/// plan without collecting mounts. Otherwise mount order follows the root statements/annotations
/// and command order follows the CLI analyzer. Modules with no commands contribute no program.
/// Local alias resolution performs filesystem probes; source text is only read from the supplied
/// records, which are not mutated. Non-error diagnostics are not retained in a successful plan.
///
/// # Errors
///
/// Returns accumulated CLI-analysis, malformed/misplaced mount, unresolved or non-wildcard alias,
/// unloaded module, command path/alias collision, and local/global binding diagnostics when any
/// has error severity. No partially composed plan is returned.
///
/// # Panics
///
/// Panics if a visited syntax symbol is out of range in its file's interner. Successfully parsed,
/// matching program/interner pairs are a caller precondition, not revalidated by this composition.
pub fn build_mount_plan(
    spec: &PackageSpec,
    files: &[PackageFile],
) -> Result<MountPlan, Vec<Diagnostic>> {
    let Some(entry_file) = files.iter().find(|file| file.path == spec.entry) else {
        return Ok(MountPlan::default());
    };

    let root_analysis = radix_module::cli::analyze(&entry_file.program, &entry_file.interner);
    let mut diagnostics = root_analysis
        .errors
        .iter()
        .map(|err| {
            Diagnostic::from_semantic_error(
                &entry_file.path.display().to_string(),
                &entry_file.source,
                err,
            )
        })
        .collect::<Vec<_>>();
    let Some(mut root_cli) = root_analysis.program else {
        if diagnostics.iter().any(Diagnostic::is_error) {
            return Err(diagnostics);
        }
        return Ok(MountPlan::default());
    };

    let imports = import_aliases(spec, entry_file);
    let mounts = collect_root_mounts(entry_file, &mut diagnostics);
    let files_by_path = files
        .iter()
        .map(|file| (file.path.clone(), file))
        .collect::<BTreeMap<_, _>>();
    let mut module_cli = BTreeMap::<PathBuf, radix_module::cli::CliProgram>::new();
    let mut command_origins = root_cli
        .commands
        .iter()
        .map(|command| (command.clone(), entry_file.path.clone()))
        .collect::<Vec<_>>();

    for mount in mounts {
        let Some(module_file) = resolve_mount_module(
            &mount,
            &imports,
            &files_by_path,
            &entry_file.path,
            &mut diagnostics,
        ) else {
            continue;
        };

        let module_analysis = radix_module::cli::analyze_mounted_module(
            &module_file.program,
            &module_file.interner,
            &mount.prefix,
        );
        diagnostics.extend(module_analysis.errors.iter().map(|err| {
            Diagnostic::from_semantic_error(
                &module_file.path.display().to_string(),
                &module_file.source,
                err,
            )
        }));
        let Some(mut mounted_cli) = module_analysis.program else {
            continue;
        };
        // Mounted command bodies are analyzed in their own module, but dispatch at the root
        // must see the same global bindings and know which module owns each command.
        mounted_cli
            .global_options
            .clone_from(&root_cli.global_options);
        mounted_cli
            .global_operands
            .clone_from(&root_cli.global_operands);
        diagnostics.extend(validate_mounted_global_collisions(
            &mounted_cli.commands,
            &root_cli,
            &module_file.path,
        ));

        // Keep the per-module plan in its own source/identity context. Only root dispatch needs
        // the module path to distinguish mounted commands from locally declared commands.
        for command in &mut mounted_cli.commands {
            let mut root_command = command.clone();
            root_command.module_path = Some(module_file.module_segments.clone());
            root_cli.commands.push(root_command.clone());
            command_origins.push((root_command, module_file.path.clone()));
        }
        module_cli.insert(module_file.path.clone(), mounted_cli);
    }

    diagnostics.extend(validate_mounted_command_collisions(&command_origins));
    if !root_cli.commands.is_empty() {
        root_cli.mode = radix_module::cli::CliMode::Subcommand;
    }
    if diagnostics.iter().any(Diagnostic::is_error) {
        Err(diagnostics)
    } else {
        Ok(MountPlan {
            root_cli: Some(root_cli),
            module_cli,
        })
    }
}

/// Find the loaded module behind a local module import binding, appending a diagnostic on
/// refusal. `None` prevents just this mount from contributing while other mounts are checked.
fn resolve_mount_module<'a>(
    mount: &MountSpec,
    imports: &ImportAliases,
    files_by_path: &'a BTreeMap<PathBuf, &'a PackageFile>,
    entry_path: &Path,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<&'a PackageFile> {
    if imports.aliased_bindings.contains(&mount.alias) {
        diagnostics.push(
            crate::package_diagnostic_error(format!(
                "@ imperia target '{}' must name a module import binding (sit nomen or inferred), not a value member under an explicit alias",
                mount.alias
            ))
            .with_file(entry_path.display().to_string())
            .with_arg("issue", "mount_requires_wildcard_alias")
            .with_arg("alias", mount.alias.clone())
            .with_span(mount.span),
        );
        return None;
    }

    let Some(module_path) = imports.module_aliases.get(&mount.alias) else {
        diagnostics.push(
            crate::package_diagnostic_error(format!(
                "@ imperia target '{}' does not name a package-local module import binding",
                mount.alias
            ))
            .with_file(entry_path.display().to_string())
            .with_arg("issue", "mount_unknown_wildcard_alias")
            .with_arg("alias", mount.alias.clone())
            .with_span(mount.span),
        );
        return None;
    };
    let Some(module_file) = files_by_path.get(module_path) else {
        diagnostics.push(
            crate::package_diagnostic_error(format!(
                "@ imperia target '{}' resolved to a module that was not loaded",
                mount.alias
            ))
            .with_file(entry_path.display().to_string())
            .with_span(mount.span),
        );
        return None;
    };
    Some(*module_file)
}

/// Local module bindings usable by mounts, plus explicit-alias value bindings retained to
/// diagnose the wrong import kind.
#[derive(Default, Debug)]
struct ImportAliases {
    module_aliases: BTreeMap<String, PathBuf>,
    aliased_bindings: BTreeSet<String>,
}

/// Index untargeted local imports with the same candidate resolver used for local graph edges.
/// Missing candidates and resolution errors are ignored here; package loading diagnoses them.
/// Repeated module bindings replace their previous target. A module binding (`sit nomen`, or the
/// inferred default) binds the module namespace exactly as a wildcard import does and may mount;
/// a named import under an explicit alias binds one exported value and may not. Selective member
/// imports create no namespace alias. This deliberately omits provider resolution, including
/// provider self-imports.
fn import_aliases(spec: &PackageSpec, file: &PackageFile) -> ImportAliases {
    let mut aliases = ImportAliases::default();
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let import_path = file.interner.resolve(decl.path);
        let Ok(Some(target)) = resolve_local_import(spec, &file.path, import_path) else {
            continue;
        };
        match &decl.kind {
            ImportKind::Wildcard { alias } => {
                aliases.module_aliases.insert(
                    file.interner.resolve(alias.name).to_owned(),
                    normalize_path(&target),
                );
            }
            ImportKind::Named { name, alias, .. } => {
                let visible = alias.as_ref().unwrap_or(name);
                let binding = file.interner.resolve(visible.name).to_owned();
                if alias.is_none() {
                    aliases
                        .module_aliases
                        .insert(binding, normalize_path(&target));
                } else {
                    aliases.aliased_bindings.insert(binding);
                }
            }
            // Selective members are value bindings, not namespace aliases usable for mounts.
            ImportKind::Selective { .. } => {}
        }
    }
    aliases
}

/// Collect mount annotations only on a root CLI entry, retaining other failures for one report.
fn collect_root_mounts(file: &PackageFile, diagnostics: &mut Vec<Diagnostic>) -> Vec<MountSpec> {
    let mut mounts = Vec::new();
    for stmt in &file.program.statements {
        let is_cli_entry = stmt
            .annotations
            .iter()
            .any(|annotation| match &annotation.kind {
                AnnotationKind::Cli(_) => true,
                AnnotationKind::Braced(braced) => {
                    radix_module::syntax::braced_cli_nomen(braced, &file.interner).is_some()
                }
                _ => false,
            });
        for annotation in &stmt.annotations {
            let AnnotationKind::Statement(annotation_stmt) = &annotation.kind else {
                continue;
            };
            if file.interner.resolve(annotation_stmt.name.name) != "imperia" {
                continue;
            }
            if !is_cli_entry {
                diagnostics.push(
                    crate::package_diagnostic_error(
                        "@ imperia module mounts must annotate the root @ cli entry point",
                    )
                    .with_file(file.path.display().to_string())
                    .with_span(annotation.span),
                );
                continue;
            }
            match parse_mount_annotation(file, annotation_stmt, annotation.span) {
                Some(mount) => mounts.push(mount),
                None => diagnostics.push(
                    crate::package_diagnostic_error(
                        "@ imperia must use '@ imperia \"path\" ex <wildcard_alias>'",
                    )
                    .with_file(file.path.display().to_string())
                    .with_span(annotation.span),
                ),
            }
        }
    }
    mounts
}

/// Accept the token shape `"prefix/path" ex alias`, without interpreting filesystem paths.
/// An empty prefix, leading/trailing slash, or doubled slash returns `None`; other segment strings
/// are retained as written. Both a keyword token and the identifier spelling `ex` are accepted.
fn parse_mount_annotation(
    file: &PackageFile,
    annotation: &radix_module::syntax::AnnotationStmt,
    span: Span,
) -> Option<MountSpec> {
    if annotation.args.len() != 3 {
        return None;
    }
    let TokenKind::String(path) = annotation.args[0].kind else {
        return None;
    };
    match annotation.args[1].kind {
        TokenKind::Ex => {}
        TokenKind::Ident(sym) if file.interner.resolve(sym) == "ex" => {}
        _ => return None,
    }
    let TokenKind::Ident(alias) = annotation.args[2].kind else {
        return None;
    };
    let raw_path = file.interner.resolve(path);
    let prefix = raw_path
        .split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    // Policy: mounted command prefixes are logical CLI paths, not filesystem
    // paths, so absolute paths and empty segments are rejected at annotation
    // parse time.
    if prefix.is_empty()
        || raw_path.starts_with('/')
        || raw_path.ends_with('/')
        || raw_path.contains("//")
    {
        return None;
    }
    Some(MountSpec {
        prefix,
        alias: file.interner.resolve(alias).to_owned(),
        span,
    })
}

/// Diagnose duplicate full command paths, duplicate aliases, and aliases matching any full path.
/// File/span locations belong to the command being checked, including cross-module collisions.
fn validate_mounted_command_collisions(
    commands: &[(radix_module::cli::CliCommand, PathBuf)],
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let mut paths = BTreeMap::<String, Span>::new();
    let mut aliases = BTreeMap::<String, Span>::new();

    // Index every full path before testing aliases: a later command must not evade a collision
    // merely because its path had not yet been visited when an earlier alias was checked.
    for (command, file) in commands {
        let path = command.path.join("/");
        if paths.insert(path.clone(), command.span).is_some() {
            diagnostics.push(
                crate::package_diagnostic_error(format!("duplicate command path '{path}'"))
                    .with_file(file.display().to_string())
                    .with_arg("issue", "duplicate_command_path")
                    .with_arg("path", path)
                    .with_span(command.span),
            );
        }
    }

    for (command, file) in commands {
        for alias in &command.aliases {
            if aliases.insert(alias.clone(), command.span).is_some() {
                diagnostics.push(
                    crate::package_diagnostic_error(format!("duplicate command alias '{alias}'"))
                        .with_file(file.display().to_string())
                        .with_arg("issue", "duplicate_command_alias")
                        .with_arg("alias", alias.clone())
                        .with_span(command.span),
                );
            }
            if paths.contains_key(alias) {
                diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "command alias '{alias}' collides with a command path"
                    ))
                    .with_file(file.display().to_string())
                    .with_span(command.span),
                );
            }
        }
    }

    diagnostics
}

/// Reject mounted option/operand binding names that shadow root global option/operand bindings.
/// This compares semantic binding strings, not option flag spellings or command path prefixes.
fn validate_mounted_global_collisions(
    commands: &[radix_module::cli::CliCommand],
    root_cli: &radix_module::cli::CliProgram,
    file: &Path,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let mut globals = BTreeSet::<&str>::new();
    for option in &root_cli.global_options {
        globals.insert(option.binding.as_str());
    }
    for operand in &root_cli.global_operands {
        globals.insert(operand.binding.as_str());
    }

    for command in commands {
        let label = command.path.join("/");
        for option in &command.options {
            if globals.contains(option.binding.as_str()) {
                diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "command '{label}' option '{}' collides with a global CLI binding",
                        option.binding
                    ))
                    .with_file(file.display().to_string())
                    .with_arg("issue", "local_option_global_collision")
                    .with_arg("label", label.clone())
                    .with_arg("binding", option.binding.clone())
                    .with_span(option.span),
                );
            }
        }
        for operand in &command.operands {
            if globals.contains(operand.binding.as_str()) {
                diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "command '{label}' operand '{}' collides with a global CLI binding",
                        operand.binding
                    ))
                    .with_file(file.display().to_string())
                    .with_arg("issue", "local_operand_global_collision")
                    .with_arg("label", label.clone())
                    .with_arg("binding", operand.binding.clone())
                    .with_span(operand.span),
                );
            }
        }
    }

    diagnostics
}

/// Report back edges in the resolvable local import graph over `files`.
///
/// Paths must be unique and use the same normalized spelling as resolved candidates; each program
/// must retain its matching interner. Untargeted top-level imports become edges only when local
/// resolution succeeds. Missing candidates, containment failures, and library/provider resolution
/// are not diagnosed here; loading and [`resolve_import`] own those checks. Provider-qualified
/// self-imports are not reconstructed as edges by this resolver-less walk. Edges to unloaded paths
/// are not traversed. Candidate resolution performs filesystem probes.
///
/// Roots follow `files` order and each adjacency list follows declaration order, so callers control
/// diagnostic order. An empty vector means no cycle was found in that restricted graph, not that
/// every package import is valid. Each reported active-stack back edge carries
/// `package_import_cycle` at its closing import span; this is not an enumeration of every possible
/// cycle. No loaded source or import binding is modified.
///
/// # Panics
///
/// Panics if a visited import-path symbol is out of range in its file's interner.
#[must_use]
pub fn detect_import_cycles(spec: &PackageSpec, files: &[PackageFile]) -> Vec<Diagnostic> {
    let mut graph = BTreeMap::<PathBuf, Vec<(PathBuf, Span)>>::new();
    for file in files {
        let mut edges = Vec::new();
        for stmt in &file.program.statements {
            let StmtKind::Import(decl) = &stmt.kind else {
                continue;
            };
            if decl.target.is_some() {
                continue;
            }
            let import_path = file.interner.resolve(decl.path);
            if let Ok(Some(target)) = resolve_local_import(spec, &file.path, import_path) {
                edges.push((normalize_path(&target), decl.span));
            }
        }
        graph.insert(file.path.clone(), edges);
    }

    let mut diagnostics = Vec::new();
    // The sets have different meanings: reusing a completed dependency is ordinary sharing,
    // whereas reaching an active ancestor closes a cycle and must retain that edge's span.
    let mut visiting = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut stack = Vec::<PathBuf>::new();
    for file in files {
        detect_import_cycles_from(
            &file.path,
            &graph,
            &mut visiting,
            &mut visited,
            &mut stack,
            &mut diagnostics,
        );
    }
    diagnostics
}

/// Routing result for one import specifier, before source loading or interface analysis.
///
/// This is not a backend-selection result. Callers enqueue `Local` paths and `Template` paths,
/// build library bindings for `Library`, and diagnose `Unsupported` rather than treating it as an
/// optional import. Template results retain the manifest alias and local path. Neither successful
/// local variant establishes that the source parses or has an admissible export surface.
#[derive(Debug)]
pub enum ImportResolution {
    /// Existing local candidate, lexically normalized; not necessarily a regular or canonical file.
    /// Provider-qualified self-imports also use this route to avoid duplicate library analysis.
    Local(PathBuf),
    /// A local candidate reached through a manifest template; preserve the alias for naming and
    /// other package consumers rather than erasing the import's stable namespace at resolution.
    Template { alias: String, path: PathBuf },
    /// Resolved external library source descriptor, not a compiled artifact or analyzed interface.
    Library(ResolvedLibraryModule),
    /// No candidate was handled, including missing files or invalid template suffixes.
    /// The caller must diagnose an unsupported import rather than silently skip it. This can also
    /// represent a filesystem-probe failure hidden by the candidate's boolean `exists` check.
    Unsupported,
    /// A forbidden import or resolution failure, already labeled with the importing file.
    /// Callers with parsed source should attach declaration source context before rendering.
    Error(Diagnostic),
}

/// Route a specifier through package restrictions, library lookup, then local candidate lookup.
///
/// `spec` and `from_file` must refer to the same discovered path context. Local forms are
/// `§name/rest` under declared templates, dot-prefixed paths relative to the importer, and bare
/// paths relative to the source root. A template result retains its alias alongside the resolved
/// path; ordinary local results carry only the path. An explicit extension selects only that
/// candidate; otherwise precedence is `name.fab`, `name/main.fab`, then `name/mod.fab`. A found
/// candidate is committed before containment: a rejected `name.fab` does not permit retrying
/// `name/main.fab`. Existence does not require a regular file. No source contents are loaded;
/// library resolution may inspect installed directories/manifests. Results are not memoized here.
///
/// Kernel-only imports and explicit/resolved `.proba` paths are refused before entering analysis.
/// Library lookup failures stop resolution rather than falling back to local files. A library
/// interface under this source root is local only if its nearest package root matches this package
/// or is absent. Relative/bare targets undergo canonical containment checks; template suffixes
/// undergo lexical traversal checks instead. A successful route is not a source-validity proof.
/// These path checks do not hold an open file handle or prevent changes between lookup and loading;
/// callers must not treat them as a sandbox against concurrent filesystem changes.
///
/// # Errors
///
/// Failures are carried by `ImportResolution::Error`: script-only kernel import, forbidden test
/// import, library resolver failure, or local canonicalization/containment failure. Absence of a
/// candidate yields `ImportResolution::Unsupported`, including ordinary missing local modules.
#[must_use]
pub fn resolve_import(
    spec: &PackageSpec,
    library_resolver: &LibraryResolver,
    from_file: &Path,
    import_path: &str,
) -> ImportResolution {
    if matches!(import_path, "norma:math" | "faber:math") {
        return ImportResolution::Error(
            radix_module::program::compile::norma_math_retired_diagnostic(from_file),
        );
    }

    if radix_module::kernel::is_kernel_glob_import_path(import_path) {
        return ImportResolution::Error(kernel_import_script_only_diagnostic(
            from_file,
            import_path,
        ));
    }

    // Explicit `.proba` in the specifier is never a legal import target.
    if crate::source_files::is_proba_source_path(Path::new(import_path)) {
        return ImportResolution::Error(proba_import_forbidden_diagnostic(from_file, import_path));
    }

    match library_resolver.resolve(import_path) {
        Ok(Some(module)) => {
            let interface = normalize_path(&module.interface_path);
            if crate::source_files::is_proba_source_path(&interface) {
                return ImportResolution::Error(proba_import_forbidden_diagnostic(
                    from_file,
                    import_path,
                ));
            }
            // A `provider:module` specifier that names a file in this package
            // is a self-import. Route it as Local so package analysis walks
            // the in-tree DAG once instead of re-entering
            // `analyze_cached_library_interface` for every sibling.
            if is_self_package_interface(spec, &interface) {
                return ImportResolution::Local(interface);
            }
            return ImportResolution::Library(module);
        }
        Ok(None) => {}
        Err(err) => return ImportResolution::Error(library_resolve_diagnostic(from_file, err)),
    }

    // A synthesized `::test` section's implicit self-import (`./<stem>`) addresses its companion
    // program file directly, even when that executable script carries no `.fab` extension.
    if let Some(program_path) = crate::test_sections::program_path_of_test_unit(from_file)
        && program_path.extension().is_none()
        && crate::test_sections::self_import_path(&program_path).as_deref() == Some(import_path)
        && program_path.is_file()
    {
        return ImportResolution::Local(normalize_path(&program_path));
    }

    match resolve_local_import(spec, from_file, import_path) {
        Ok(Some(target)) => {
            if crate::source_files::is_proba_source_path(&target) {
                return ImportResolution::Error(proba_import_forbidden_diagnostic(
                    from_file,
                    import_path,
                ));
            }
            if import_path.starts_with('§') {
                let alias = import_path
                    .get(2..)
                    .and_then(|rest| rest.split('/').next())
                    .unwrap_or_default()
                    .to_owned();
                ImportResolution::Template {
                    alias,
                    path: target,
                }
            } else {
                ImportResolution::Local(target)
            }
        }
        Ok(None) => ImportResolution::Unsupported,
        Err(diagnostic) => ImportResolution::Error(diagnostic),
    }
}

/// Recognize provider-qualified self-imports without absorbing a nested, independent package.
/// The nearest manifest is probed without a session memo; no manifest permits the prefix match.
fn is_self_package_interface(spec: &PackageSpec, interface: &Path) -> bool {
    let source_root = normalize_path(&spec.source_root);
    let interface = normalize_path(interface);
    if source_root.as_os_str().is_empty() || !interface.starts_with(&source_root) {
        return false;
    }
    // Prefix match is not package identity: a stdlib/library checkout nested
    // under the consumer directory has its own `faber.toml` and must stay a
    // library (Latin identity fallback), not a consumer-locale local unit.
    match radix_module::program::find_package_root(&interface) {
        Some(root) => normalize_path(&root) == normalize_path(&spec.package_root),
        None => true,
    }
}

/// Explain why reusable helpers must live in product modules rather than importable test sources.
fn proba_import_forbidden_diagnostic(from_file: &Path, import_path: &str) -> Diagnostic {
    crate::package_diagnostic_error(
        ".proba files are test sources and cannot be imported; move shared helpers to a .fab module",
    )
    .with_file(from_file.display().to_string())
    .with_arg("issue", "proba_import_forbidden")
    .with_arg("import", import_path.to_owned())
    .with_arg("remediation", "move_shared_helpers_to_fab_module")
}

/// Depth-first walk with separate active and completed sets, reporting edges into the active stack.
/// Only loaded graph keys recurse. Diagnostics retain the closing edge's span and source file;
/// a completed node is not revisited, so the walk reports back edges rather than all simple cycles.
fn detect_import_cycles_from(
    path: &PathBuf,
    graph: &BTreeMap<PathBuf, Vec<(PathBuf, Span)>>,
    visiting: &mut BTreeSet<PathBuf>,
    visited: &mut BTreeSet<PathBuf>,
    stack: &mut Vec<PathBuf>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if visited.contains(path) {
        return;
    }
    if !visiting.insert(path.clone()) {
        return;
    }
    stack.push(path.clone());

    for (next, span) in graph.get(path).into_iter().flatten() {
        if visiting.contains(next) {
            let cycle_start = stack.iter().position(|item| item == next).unwrap_or(0);
            let mut cycle = stack[cycle_start..]
                .iter()
                .map(|item| item.display().to_string())
                .collect::<Vec<_>>();
            cycle.push(next.display().to_string());
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "import cycle detected: {}",
                    cycle.join(" -> ")
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_import_cycle")
                .with_span(*span),
            );
            continue;
        }
        if graph.contains_key(next) {
            detect_import_cycles_from(next, graph, visiting, visited, stack, diagnostics);
        }
    }

    stack.pop();
    visiting.remove(path);
    visited.insert(path.clone());
}

/// Resolve local spellings only, returning `Ok(None)` for a missing/unhandled candidate.
/// Relative/bare candidates use canonical containment; templates delegate to their suffix guard.
fn resolve_local_import(
    spec: &PackageSpec,
    from_file: &Path,
    import_path: &str,
) -> Result<Option<PathBuf>, Diagnostic> {
    // Template form: §name/rest → templates[name]/rest
    if import_path.starts_with('§') {
        return Ok(resolve_template_import(spec, import_path));
    }

    if import_path.starts_with('.') {
        let parent = if from_file == spec.entry {
            spec.entry_import_dir
                .as_deref()
                .or_else(|| from_file.parent())
        } else {
            from_file.parent()
        };
        let Some(parent) = parent else {
            return Ok(None);
        };
        let Some(target) = resolve_module_candidates(&parent.join(import_path)) else {
            return Ok(None);
        };
        return contain_local_import(spec, from_file, import_path, target).map(Some);
    }

    if import_path.starts_with('@') || import_path.contains("://") {
        return Ok(None);
    }

    let Some(target) = resolve_module_candidates(&spec.source_root.join(import_path)) else {
        return Ok(None);
    };
    contain_local_import(spec, from_file, import_path, target).map(Some)
}

/// Contain a resolved relative/source-root import under the package's declared
/// surface.
///
/// Containment is decided on the canonicalized target, never on the spelling:
/// a legal in-package `../` import keeps resolving and a module reached through
/// a `§template` base keeps resolving its own siblings, while a `..` escape or
/// a symlink pointing outside every declared root is rejected before the
/// target is read. The canonical path is used only for the check; the returned key keeps the
/// candidate's normalized spelling so it still matches the loader's path-indexed tables.
fn contain_local_import(
    spec: &PackageSpec,
    from_file: &Path,
    import_path: &str,
    target: PathBuf,
) -> Result<PathBuf, Diagnostic> {
    let resolved = std::fs::canonicalize(&target).map_err(|error| {
        import_escape_diagnostic(
            from_file,
            import_path,
            &format!(
                "import target {} cannot be resolved: {error}",
                target.display()
            ),
        )
    })?;
    if declared_import_roots(spec)
        .iter()
        .any(|root| resolved.starts_with(root))
    {
        return Ok(target);
    }
    Err(import_escape_diagnostic(
        from_file,
        import_path,
        &format!("resolves outside the package root: {}", resolved.display()),
    ))
}

/// Canonical roots an import may resolve into: the package root plus every
/// manifest-declared `§template` base. Roots that cannot be canonicalized are omitted.
///
/// Template bases may deliberately lie outside the package root so modules reached through them
/// can import siblings. This root set checks relative/bare candidates, not direct template imports.
fn declared_import_roots(spec: &PackageSpec) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(root) = std::fs::canonicalize(&spec.package_root) {
        roots.push(root);
    }
    for template in spec.templates.values() {
        if let Ok(base) = std::fs::canonicalize(template) {
            roots.push(base);
        }
    }
    roots
}

/// Label containment/canonicalization failures at the importing file with the original specifier.
fn import_escape_diagnostic(from_file: &Path, import_path: &str, reason: &str) -> Diagnostic {
    crate::package_diagnostic_error(format!("import '{import_path}' {reason}"))
        .with_file(from_file.display().to_string())
        .with_arg("issue", "package_import_escape")
        .with_arg("import", import_path.to_owned())
}

/// Resolve `§name/rest` against declared template bases, returning `None` for unknown/malformed
/// forms, traversal in the suffix, or no candidate. The base is trusted as manifest input and may
/// be outside the package. Candidate existence is checked, but canonical containment is not.
fn resolve_template_import(spec: &PackageSpec, import_path: &str) -> Option<PathBuf> {
    // `§` is two UTF-8 bytes.
    let after = import_path.get(2..)?;
    if after.is_empty() || after.starts_with('/') {
        return None;
    }
    let (name, rest) = match after.find('/') {
        Some(idx) => (&after[..idx], &after[idx + 1..]),
        None => (after, ""),
    };
    if name.is_empty() {
        return None;
    }
    // The template base can intentionally escape the package root; only the source-authored
    // suffix is traversal-guarded, rather than rejecting the manifest's shared-source layout.
    if contains_path_traversal(rest) {
        return None;
    }
    let base = spec.templates.get(name)?;
    if rest.is_empty() {
        resolve_module_candidates(base)
    } else {
        resolve_module_candidates(&base.join(rest))
    }
}

/// Choose the first existing candidate, preserving explicit extensions and normalizing lexically.
/// `exists` follows symlinks but need not find a regular file; source loading owns read failures.
pub(crate) fn resolve_module_candidates(base: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if base.extension().is_some() {
        candidates.push(base.to_path_buf());
    } else {
        candidates.push(base.with_extension("fab"));
        candidates.push(base.join("main.fab"));
        candidates.push(base.join("mod.fab"));
    }
    // Resolution precedence must be settled before the caller's containment check. A forbidden
    // first candidate is an error, not permission to select a different module with the same name.
    candidates
        .into_iter()
        .find(|candidate| candidate.exists())
        .map(|candidate| normalize_path(&candidate))
}

/// Construct the driver's library binding key from a parsed import and resolved module.
///
/// `interner` must own the declaration's symbols. A wildcard uses its alias; a selective import
/// uses its path as an interface lookup key rather than creating a namespace. A named import uses
/// its visible name, but an explicitly aliased name is accepted only when the original name equals
/// the resolved module's final segment. Unaliased names are not checked against that segment here.
///
/// `None` means the module has no final segment or the aliased named form fails that check. The
/// result preserves visibility and the declaration's body-relative span, takes ownership of
/// `module`, and performs no I/O or source mutation. Default-name discovery and any region-name
/// rebinding belong to the loader; this helper preserves the supplied declaration's names.
///
/// # Panics
///
/// Panics if a symbol used to form or check the binding is out of range in `interner`.
#[must_use]
pub fn library_import_binding(
    interner: &Interner,
    decl: &ImportDecl,
    module: ResolvedLibraryModule,
) -> Option<LibraryImportBinding> {
    let module_name = module.module_name()?;
    match &decl.kind {
        ImportKind::Named { name, alias, .. } => {
            if alias.is_some() && interner.resolve(name.name) != module_name {
                return None;
            }
            let binding = alias.as_ref().unwrap_or(name);
            Some(LibraryImportBinding {
                binding: interner.resolve(binding.name).to_owned(),
                selective: false,
                visibility: decl.visibility,
                import_span: decl.span,
                module,
            })
        }
        ImportKind::Wildcard { alias } => Some(LibraryImportBinding {
            // Wildcard imports bind the module's full export surface under the
            // alias (driver/emit parity: `import_binding` + HIR lowering both
            // name the alias, not the module).
            binding: interner.resolve(alias.name).to_owned(),
            selective: false,
            visibility: decl.visibility,
            import_span: decl.span,
            module,
        }),
        // Selective imports bind no namespace. The path key installs the interface where
        // semantic resolution looks up the selected members.
        ImportKind::Selective { .. } => Some(LibraryImportBinding {
            binding: interner.resolve(decl.path).to_owned(),
            selective: true,
            visibility: decl.visibility,
            import_span: decl.span,
            module,
        }),
    }
}

/// Convert a library lookup failure into a file-labeled diagnostic with named resolution facts.
///
/// Consumes `err` without further filesystem lookup. Most cases use `PKG001`; a missing library
/// home deliberately uses an uncoded analysis diagnostic so its setup hint remains visible.
/// No source span is available here: callers with a declaration must attach source context using
/// the originating body and adjust physical lines for frontmatter when applicable. The file path
/// is only a label. Neither this function nor its diagnostic helpers verify that it exists.
#[must_use]
pub fn library_resolve_diagnostic(file: &Path, err: LibraryResolveError) -> Diagnostic {
    match err {
        LibraryResolveError::OldBuiltinNormaSpecifier {
            specifier: _,
            replacement,
        } => crate::package_diagnostic_error(format!(
            "built-in Norma imports use provider syntax; write \"{replacement}\""
        ))
        .with_file(file.display().to_string())
        .with_arg("issue", "old_builtin_norma_specifier")
        .with_arg("replacement", replacement),
        LibraryResolveError::ProviderSpecifierInvalid { specifier, reason } => crate::package_diagnostic_error(format!(
            "invalid library import specifier `{specifier}`: {reason}"
        ))
        .with_file(file.display().to_string())
        .with_arg("issue", "invalid_library_specifier")
        .with_arg("specifier", specifier)
        .with_arg("reason", reason),
        LibraryResolveError::ProviderUnknown {
            specifier,
            provider,
            library_home,
        } => {
            let message = if provider.starts_with('@') {
                format!(
                    "unknown library `{provider}` in import `{specifier}`; expected at {} (install with `faber library install {provider}`)",
                    library_home.join(&provider).display()
                )
            } else {
                format!(
                    "unknown library provider `{provider}` in import `{specifier}`; expected provider repo at {}",
                    library_home.join(&provider).display()
                )
            };
            crate::package_diagnostic_error(message)
                .with_file(file.display().to_string())
                .with_arg("issue", "unknown_library_provider")
                .with_arg("specifier", specifier)
                .with_arg("provider", provider)
                .with_arg("library_home", library_home.display().to_string())
        }
        LibraryResolveError::InstalledManifestInvalid {
            specifier,
            provider,
            manifest_path,
            reason,
            cause_issue,
        } => installed_manifest_invalid_diagnostic(
            file,
            &specifier,
            &provider,
            &manifest_path,
            &reason,
            cause_issue,
        ),
        LibraryResolveError::InstalledSourceRootMissing {
            specifier,
            provider,
            source_root,
        } => crate::package_diagnostic_error(format!(
            "installed library provider `{provider}` for import `{specifier}` is missing source root {}",
            source_root.display()
        ))
        .with_file(file.display().to_string())
        .with_arg("issue", "missing_installed_library_source_root")
        .with_arg("specifier", specifier)
        .with_arg("provider", provider)
        .with_arg("source_root", source_root.display().to_string()),
        LibraryResolveError::ModuleUnknown {
            specifier,
            package,
            expected_path,
            known_modules,
        } => unknown_module_diagnostic(
            file,
            &specifier,
            &package,
            &expected_path,
            &known_modules,
        ),
        // An issue-bearing package diagnostic without a matching locale row renders as a
        // compact header. No row exists for this issue, so leave it uncoded to keep the setup
        // hint visible even without a pack. Named arguments still identify the failure.
        LibraryResolveError::LibraryHomeMissing {
            specifier,
            hint,
            embedded_cache_error,
        } => {
            let mut diagnostic = Diagnostic::from_id_bridged_with_message(
                radix_module::diagnostics::DiagnosticId::MissingLibraryHome,
                format!("library import `{specifier}` needs a public library home; {hint}"),
            )
            .with_phase(radix_module::diagnostics::DiagnosticPhase::Analysis)
            .with_file(file.display().to_string())
            .with_arg("specifier", specifier);
            if let Some(cache_err) = embedded_cache_error {
                diagnostic = diagnostic
                    .with_arg("cache_dir", cache_err.cache_dir.display().to_string())
                    .with_arg("error", cache_err.error);
            }
            diagnostic
        }
        LibraryResolveError::LockedPackageMissing {
            specifier,
            provider,
            version,
        } => locked_package_missing_diagnostic(file, &specifier, &provider, version.as_deref()),
        LibraryResolveError::ProviderUndeclared {
            specifier,
            provider,
        } => crate::package_diagnostic_error(format!(
            "library import `{specifier}` uses undeclared provider `{provider}`; add it to faber.toml [dependencies] and install it"
        ))
        .with_file(file.display().to_string())
        .with_arg("issue", "undeclared_library_provider")
        .with_arg("specifier", specifier)
        .with_arg("provider", provider),
        LibraryResolveError::UnscopedManagedProvider {
            specifier,
            provider,
            module_path,
        } => crate::package_diagnostic_error(format!(
            "unscoped library import `{specifier}` cannot resolve from the managed library store; use `import from \"@<owner>/{provider}:{module_path}\"` or map `{provider} = \"@<owner>/{provider}\"` under `[dependencies]` in faber.toml"
        ))
        .with_file(file.display().to_string())
        .with_arg("issue", "unscoped_managed_library_provider")
        .with_arg("specifier", specifier)
        .with_arg("provider", provider)
        .with_arg("module_path", module_path),
    }
}

/// Include the expected file and known-module hints without retrying provider discovery.
fn unknown_module_diagnostic(
    file: &Path,
    specifier: &str,
    package: &str,
    expected_path: &Path,
    known_modules: &[String],
) -> Diagnostic {
    crate::package_diagnostic_error(format!(
        "unknown library module `{specifier}` for provider `{package}`; expected {}; known modules: {}",
        expected_path.display(),
        known_modules.join(", ")
    ))
    .with_file(file.display().to_string())
    .with_arg("issue", "unknown_library_module")
    .with_arg("specifier", specifier.to_owned())
    .with_arg("provider", package.to_owned())
    .with_arg("expected_path", expected_path.display().to_string())
    .with_arg("known_modules", known_modules.join(","))
}

/// Distinguish a declared-but-uninstalled dependency from an unknown provider.
/// An absent version omits the optional pin hint; it does not select a version here.
fn locked_package_missing_diagnostic(
    file: &Path,
    specifier: &str,
    provider: &str,
    version: Option<&str>,
) -> Diagnostic {
    let version_hint = version
        .map(|v| format!(" (`{provider} = \"{v}\"`)"))
        .unwrap_or_default();
    crate::package_diagnostic_error(format!(
        "library import `{specifier}` is declared in faber.toml{version_hint} but missing from faber.lock; install the package with the package manager"
    ))
    .with_file(file.display().to_string())
    .with_arg("issue", "missing_locked_package")
    .with_arg("specifier", specifier.to_owned())
    .with_arg("provider", provider.to_owned())
}

/// Preserve a nested manifest-validation issue when supplied, without replacing the outer issue.
fn installed_manifest_invalid_diagnostic(
    file: &Path,
    specifier: &str,
    provider: &str,
    manifest_path: &Path,
    reason: &str,
    cause_issue: Option<Box<str>>,
) -> Diagnostic {
    let diagnostic = crate::package_diagnostic_error(format!(
        "installed library provider `{provider}` for import `{specifier}` has an invalid manifest at {}: {reason}",
        manifest_path.display()
    ))
    .with_file(file.display().to_string())
    .with_arg("issue", "invalid_installed_library_manifest")
    .with_arg("specifier", specifier.to_owned())
    .with_arg("provider", provider.to_owned())
    .with_arg("manifest_path", manifest_path.display().to_string());
    match cause_issue {
        Some(cause) => diagnostic.with_arg("cause_issue", cause.into_string()),
        None => diagnostic,
    }
}

/// Report an inner library-interface import that its library resolver did not recognize.
///
/// The message suggests provider syntax using `norma:…`; this helper does not itself restrict
/// providers or retry resolution. `decl` supplies a body-relative span and `file` the label.
/// Returns a `PKG001` diagnostic without a more specific issue argument, without rendering it or
/// reading the file. The caller must ensure `decl` and the displayed specifier belong to `file`.
#[must_use]
pub fn inner_library_import_unresolved_diagnostic(
    file: &Path,
    decl: &ImportDecl,
    import_path: &str,
) -> Diagnostic {
    crate::package_diagnostic_error(format!(
        "library interface import `{import_path}` must resolve to a built-in library module (provider syntax `norma:…`)"
    ))
    .with_file(file.display().to_string())
    .with_span(decl.span)
}

/// Report that a resolved library import cannot form an accepted module binding.
///
/// Used when [`library_import_binding`] returns `None`; the message requests a module alias.
/// Carries `PKG001`, `file`, and the declaration's body-relative span, but no more specific issue
/// argument. No additional lookup or rendering occurs. The caller must supply a declaration and
/// displayed specifier belonging to the labeled file.
#[must_use]
pub fn library_import_kind_diagnostic(
    file: &Path,
    decl: &ImportDecl,
    import_path: &str,
) -> Diagnostic {
    crate::package_diagnostic_error(format!(
        "library import `{import_path}` must import its module name as a module alias"
    ))
    .with_file(file.display().to_string())
    .with_span(decl.span)
}

/// Reuse the module compiler's explanation for a kernel import forbidden in package mode.
fn kernel_import_script_only_diagnostic(file: &Path, import_path: &str) -> Diagnostic {
    crate::package_diagnostic_error(format!(
        "{} (`{import_path}`)",
        radix_module::kernel::kernel_script_mode_only_message()
    ))
    .with_file(file.display().to_string())
    .with_arg("issue", "kernel_import_script_mode_only")
    .with_arg("path", import_path.to_owned())
}

/// Describe an unhandled or missing candidate from `ImportResolution::Unsupported`.
///
/// Returns `PKG001` with issue `package_import_unsupported_path`, the import kind/path arguments,
/// and the declaration's body-relative span at `file`. The message describes the local-import
/// fallback, not the complete set of supported library imports. No lookup or rendering occurs.
#[must_use]
pub fn import_unsupported_diagnostic(
    file: &Path,
    decl: &ImportDecl,
    import_path: &str,
) -> Diagnostic {
    let kind = match &decl.kind {
        ImportKind::Named { .. } => "import",
        ImportKind::Wildcard { .. } => "wildcard import",
        ImportKind::Selective { .. } => "selective import",
    };
    crate::package_diagnostic_error(format!(
        "package compilation only supports local intra-package imports; unsupported {kind} path `{import_path}`"
    ))
    .with_file(file.display().to_string())
    .with_span(decl.span)
    .with_arg("issue", "package_import_unsupported_path")
    .with_arg("kind", kind)
    .with_arg("path", import_path)
}

#[cfg(test)]
#[path = "import_graph_test.rs"]
mod tests;

#[cfg(test)]
#[path = "library_home_missing_render_test.rs"]
mod library_home_missing_render_test;
