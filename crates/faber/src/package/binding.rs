//! Verification and loading of a library package's target bindings.
//!
//! `verify_library_bindings` reads `faber.toml` and the binding manifest, analyzes
//! the package with bodyless functions admitted, and matches opaque route keys
//! against exported callable and type declarations. Callable definition IDs,
//! spans, types, and interned names stay associated with their analyzed source
//! module; the Rust probe renderer must use that same module's analysis. Routes use
//! `provider:dir/module.Name`-style text with `/` between module segments and
//! `.` before the exported name; the actual provider comes from `[library]`,
//! falling back to the package name. Only exported top-level functions supply
//! callable contracts, not methods or synthesized backward companions.
//!
//! Verification requires a library build, an explicitly declared target, a
//! contained binding file, and an existing source root. Bodyless exported
//! callables require bindings; callables with Faber bodies need not have them.
//! WGSL verification checks routes and nonempty spellings only. For other
//! targets, nonempty function maps require the Rust probe route: rendering in
//! shape-only mode, or Cargo typechecking in full mode. Success is not proof of
//! target behavior at runtime or of target type/annotation spelling validity.
//!
//! Failures return diagnostics without printing or exiting. Loading only reads
//! maps and deliberately does not perform verification. Schema decoding lives
//! in `binding_manifest`; temporary files and Cargo execution live in
//! `binding_probe`; `library_link` consumes shape verification before emitting
//! Rust path-dependency crates for an application build. Package analysis uses
//! product locale/library seams and can materialize embedded support in the
//! runtime cache even when no Cargo probe is requested.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix::module::hir::HirItemKind;

use super::binding_manifest::{BindingManifest, read_binding_manifest};
use super::{faber_analysis_seams, read_manifest, validate_manifest};
use radix::program::analyze::AnalyzedProgram;
use radix::program::discovery::resolve_source_root;
use radix::program::file_interface::extract_callable_contracts;
use radix::program::manifest::validate_target_tables;
use radix::program::member_path::resolve_package_member;
#[cfg(feature = "hir-rust")]
use radix::program::rust_target::render_binding_probe;

#[cfg(feature = "hir-rust")]
use super::binding_probe::run_rust_binding_probe;

/// One exported callable and its source identity, used to anchor binding failures.
/// The source path selects the unit in the returned `AnalyzedProgram` that owns
/// `def_id`; the portable callable snapshot supplies diagnostic context only.
#[derive(Debug, Clone, PartialEq)]
struct BindingContract {
    /// Opaque provider/module/export route shared with the binding manifest.
    key: String,
    /// Owning source path, used to recover the corresponding analyzed unit.
    file: PathBuf,
    /// Source byte range used when a bodyless declaration lacks a binding.
    span: radix::module::lexer::Span,
    /// Portable signature snapshot used in probe context comments.
    callable: radix::module::file_interface::InterfaceCallable,
    /// A Faber implementation makes a manifest binding optional.
    has_body: bool,
    /// Definition identity local to the owning analyzed unit, not a package index.
    def_id: radix::module::hir::DefId,
}

/// Counts and the optional package-level shim from a successful verification.
///
/// Counts describe the source and manifest, not the number of compiled probes.
/// In particular, this result can also come from shape-only verification.
#[derive(Debug)]
pub struct BindingVerification {
    /// Number of exported top-level function contracts across the analyzed package, including
    /// those with Faber bodies; zero is valid when there are no such exports.
    pub declarations: usize,
    /// Number of function binding rows; zero is valid for a self-contained library.
    pub bindings: usize,
    /// Number of type binding rows, excluding annotation binding rows. Zero does not mean that
    /// the library declares no exported types; these rows need not cover every declaration.
    pub types: usize,
    /// Resolved package-level shim file, or `None` when `[shim]` is absent.
    /// The path retains the caller's package-root spelling rather than a canonicalized path.
    /// Per-stem `[shims]` entries are not resolved by this verifier.
    pub shim: Option<PathBuf>,
    /// Non-fatal diagnostics (such as warnings) produced while analyzing the library package.
    pub diagnostics: Vec<Diagnostic>,
}

/// How far to prove Rust function bindings after validating manifest routes.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum BindingProbeMode {
    /// Render ABI wrappers without asking rustc to resolve their target symbols.
    #[cfg(feature = "hir-rust")]
    ShapeOnly,
    /// Render wrappers and typecheck them in a temporary Cargo crate.
    Cargo,
}

/// Verify the library bindings declared for the exact manifest target key `target`.
///
/// `package_root` must contain `faber.toml` with `build.kind = "lib"` and the
/// requested build target. Reads and analyzes package source, validates binding
/// routes and the optional package shim, and returns manifest/source counts.
/// WGSL spellings remain opaque. Non-WGSL function bindings are proved with a
/// Rust Cargo check or a process-local cached success. The non-WGSL probe requires the literal
/// target key `rust` and the `hir-rust` feature, except that empty function maps skip it entirely.
/// Probing may write temporary/cache files, resolve dependencies, and run dependency build
/// scripts; no bound function is executed. Cache reuse assumes referenced sources and toolchain
/// state remain stable during the process, rather than rehashing them on every request. Type and
/// annotation routes both match exported structs/enums; annotation-marker metadata is not checked.
///
/// # Errors
///
/// Returns manifest, containment, source-analysis, missing/unknown binding, shim,
/// unsupported/unavailable probe, probe-rendering, or Cargo-probe diagnostics.
/// Earlier phase errors stop verification; shape checks may report several errors.
pub fn verify_library_bindings(
    package_root: &Path,
    target: &str,
) -> Result<BindingVerification, Vec<Diagnostic>> {
    verify_library_bindings_with_diagnostic_policy(
        package_root,
        target,
        &radix::module::driver::DiagnosticPolicy::default(),
    )
}

/// Verify library bindings while applying the caller's diagnostic policy to source analysis.
pub fn verify_library_bindings_with_diagnostic_policy(
    package_root: &Path,
    target: &str,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
) -> Result<BindingVerification, Vec<Diagnostic>> {
    verify_library_bindings_with_probe_mode(
        package_root,
        target,
        BindingProbeMode::Cargo,
        diagnostic_policy,
    )
}

/// Read the function, type, and annotation route-to-spelling maps the library at
/// `package_root` declares for `target`, without verifying them.
///
/// A library with no `[target.<target>]` table or no `bindings` setting yields
/// empty maps. A named but unreadable binding file is an error. Keys and values
/// are the manifest's opaque strings; the compiler names no library vocabulary.
/// Only target-table validation, binding-path
/// containment, and schema parsing run: no source analysis, shim validation,
/// symbol existence check, or Cargo invocation occurs. Empty spellings can be
/// loaded here even though verification would reject them. Unlike verification, this loader does
/// not require `build.kind = "lib"` or membership of `target` in the declared build targets. Shim
/// metadata and optional function contract notes are discarded when constructing the returned maps.
///
/// # Errors
///
/// Returns manifest read/parse, unknown target-table, member-path containment,
/// binding-file I/O, or binding-schema diagnostics. An absent target table is
/// not an error; `target` is looked up literally, without alias normalization.
pub fn load_target_bindings(
    package_root: &Path,
    target: &str,
) -> Result<radix::module::driver::TargetBindings, Vec<Diagnostic>> {
    let manifest_path = package_root.join(super::MANIFEST_FILE);
    let manifest = match read_manifest(&manifest_path) {
        Ok(manifest) => manifest,
        Err(diag) => return Err(vec![*diag]),
    };
    if let Err(diag) = validate_target_tables(&manifest.target, &manifest_path) {
        return Err(vec![*diag]);
    }
    let Some(bindings_path) = manifest
        .target
        .get(target)
        .and_then(|config| config.bindings.as_deref())
    else {
        return Ok(radix::module::driver::TargetBindings::default());
    };
    let binding_path = match resolve_package_member(package_root, bindings_path, &manifest_path) {
        Ok(path) => path,
        Err(diagnostic) => return Err(vec![diagnostic]),
    };
    let binding_manifest = read_binding_manifest(&binding_path)?;
    Ok(radix::module::driver::TargetBindings {
        functions: binding_manifest
            .functions
            .into_iter()
            .map(|(route, binding)| (route, binding.symbol))
            .collect(),
        types: binding_manifest
            .types
            .into_iter()
            .map(|(route, binding)| (route, binding.symbol))
            .collect(),
        annotations: binding_manifest
            .annotations
            .into_iter()
            .map(|(route, binding)| (route, binding.symbol))
            .collect(),
    })
}

/// Verify binding routes and render Rust ABI wrappers without invoking Cargo.
///
/// Performs the same package, source, and shim validation as
/// `verify_library_bindings`. The returned counts do not prove that Rust symbols
/// exist or that their types match: only wrapper representability is checked.
/// This is the preflight used before emitting linked library crates, whose
/// eventual Cargo build performs the Rust typecheck. Requires `hir-rust` to expose this API;
/// nonempty non-WGSL function maps still require the literal `rust` key. Type and annotation
/// spellings receive only route-membership and nonempty-string checks, not target syntax checks.
///
/// # Errors
///
/// Returns package/analysis, binding-route, shim, unsupported-target, or
/// wrapper-rendering diagnostics. WGSL remains a route-and-spelling check.
#[cfg(feature = "hir-rust")]
pub fn verify_library_binding_shapes(
    package_root: &Path,
    target: &str,
) -> Result<BindingVerification, Vec<Diagnostic>> {
    verify_library_bindings_with_probe_mode(
        package_root,
        target,
        BindingProbeMode::ShapeOnly,
        &radix::module::driver::DiagnosticPolicy::default(),
    )
}

/// Keep source/manifest validation identical for shape-only and full verification;
/// only the final Rust proof differs. No partial report escapes a failed phase.
fn verify_library_bindings_with_probe_mode(
    package_root: &Path,
    target: &str,
    probe_mode: BindingProbeMode,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
) -> Result<BindingVerification, Vec<Diagnostic>> {
    let manifest_path = package_root.join(super::MANIFEST_FILE);
    let manifest = match read_manifest(&manifest_path) {
        Ok(manifest) => manifest,
        Err(diag) => return Err(vec![*diag]),
    };
    if let Err(diag) = validate_manifest(&manifest, &manifest_path) {
        return Err(vec![*diag]);
    }
    if let Err(diag) = validate_target_tables(&manifest.target, &manifest_path) {
        return Err(vec![*diag]);
    }
    if manifest.build.kind != "lib" {
        return Err(vec![diagnostic(
            &manifest_path,
            "verify-library requires build.kind = \"lib\"",
            "binding_verify_requires_library",
        )]);
    }
    if !manifest.build.targets.iter().any(|item| item == target) {
        return Err(vec![diagnostic(
            &manifest_path,
            format!("library does not declare build target `{target}`"),
            "binding_target_not_declared",
        )]);
    }

    let Some(target_config) = manifest.target.get(target) else {
        return Err(vec![diagnostic(
            &manifest_path,
            format!("missing [target.{target}] binding configuration"),
            "binding_target_missing",
        )]);
    };
    let Some(bindings_path) = target_config.bindings.as_deref() else {
        return Err(vec![diagnostic(
            &manifest_path,
            format!("missing [target.{target}].bindings"),
            "binding_manifest_missing",
        )]);
    };

    let binding_path = match resolve_package_member(package_root, bindings_path, &manifest_path) {
        Ok(path) => path,
        Err(diagnostic) => return Err(vec![diagnostic]),
    };
    let binding_manifest = read_binding_manifest(&binding_path)?;
    // Discovery accepts `src` and the package root (`.`). Its resolver is
    // required here because the generic member resolver rejects a bare `.`.
    let source_root =
        match resolve_source_root(package_root, &manifest.paths.source, &manifest_path) {
            Ok(path) => path,
            Err(diagnostic) => return Err(vec![*diagnostic]),
        };
    if !source_root.is_dir() {
        return Err(vec![diagnostic(
            &manifest_path,
            format!(
                "package source directory is missing: {}",
                source_root.display()
            ),
            "binding_source_root_missing",
        )]);
    }
    let provider = manifest
        .library
        .as_ref()
        .map_or(manifest.package.name.as_str(), |library| {
            library.provider.as_str()
        });
    let (package, declarations, analysis_diagnostics) =
        collect_binding_contracts(provider, package_root, diagnostic_policy)?;
    let declared_types = collect_declared_types(provider, &package);
    // Finish all route and spelling checks before shim/probe work. Otherwise a probe could hide
    // independent manifest mistakes behind the first external-tool diagnostic.
    validate_bindings(
        &binding_path,
        &binding_manifest,
        &declarations,
        &declared_types,
    )?;
    let shim = validate_shim(package_root, &binding_path, &binding_manifest)?;
    // The Rust ABI probe proves Rust symbols; a WGSL manifest binds opaque
    // spellings, so shape validation above is the whole check for it.
    if !is_wgsl_target(target) {
        prove_rust_bindings(
            target,
            package_root,
            &binding_path,
            &target_config.dependencies,
            shim.as_deref(),
            &binding_manifest,
            &declarations,
            &package,
            probe_mode,
        )?;
    }

    Ok(BindingVerification {
        declarations: declarations.len(),
        bindings: binding_manifest.functions.len(),
        types: binding_manifest.types.len(),
        shim,
        diagnostics: analysis_diagnostics,
    })
}

/// Recognize WGSL through target spelling policy rather than a local string list.
fn is_wgsl_target(target: &str) -> bool {
    Target::from_spelling(target) == Some(Target::MirWgsl)
}

/// Collect exported struct and enum routes as `provider:module.Name` keys.
/// Module segments use `/`; the same set validates type and annotation rows.
/// This checks export/name identity, not whether a type is an annotation contract.
fn collect_declared_types(provider: &str, package: &AnalyzedProgram) -> BTreeSet<String> {
    let mut types = BTreeSet::new();
    for unit in package.nodes.values() {
        let module = unit.module_segments.join("/");
        for item in &unit.analysis.hir.items {
            let name = match &item.kind {
                HirItemKind::Struct(decl) => decl.name,
                HirItemKind::Enum(decl) => decl.name,
                _ => continue,
            };
            let name = unit.analysis.interner.resolve(name);
            if unit.export_names.iter().any(|export| export == name) {
                types.insert(format!("{provider}:{module}.{name}"));
            }
        }
    }
    types
}

/// Analyze once with bodyless declarations allowed, then extract exported
/// callable contracts using each unit's own interner and definition IDs.
/// Duplicate route keys and interface-extraction failures accumulate across units.
/// The returned analyzed package must outlive probe rendering: the portable signature snapshot
/// is diagnostic context, not a substitute for its coherent type/resolver side tables.
fn collect_binding_contracts(
    provider: &str,
    package_root: &Path,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
) -> Result<(AnalyzedProgram, Vec<BindingContract>, Vec<Diagnostic>), Vec<Diagnostic>> {
    // Absolutize before package discovery so a relative `.` never collapses to an empty path key.
    let package_root = super::absolutize_path(package_root);
    let effective_policy = super::resolve_diagnostic_policy(diagnostic_policy, &package_root)
        .map_err(|diag| vec![*diag])?;
    let package = radix::program::analyze::analyze_package(
        &super::product_locale_base()
            .with_bodyless_functions()
            .with_diagnostic_policy(effective_policy.clone()),
        &package_root,
        &faber_analysis_seams(),
    )?;
    let mut package_diagnostics = package.diagnostics.clone();
    radix::module::apply_diagnostic_policy(&mut package_diagnostics, &effective_policy);
    if package_diagnostics.iter().any(Diagnostic::is_error) {
        return Err(package_diagnostics);
    }
    let mut declarations = Vec::new();
    let mut keys = BTreeSet::new();
    let mut diagnostics = Vec::new();
    for unit in package.nodes.values() {
        let module = unit.module_segments.join("/");
        let contracts = match extract_callable_contracts(
            &unit.analysis,
            &unit.export_names,
            &unit.path.display().to_string(),
        ) {
            Ok(contracts) => contracts,
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                continue;
            }
        };
        for contract in contracts {
            let key = format!("{provider}:{module}.{}", contract.name);
            if !keys.insert(key.clone()) {
                diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "duplicate Faber binding contract `{key}`"
                    ))
                    .with_phase(DiagnosticPhase::Analysis)
                    .with_file(unit.path.display().to_string())
                    .with_span(contract.span)
                    .with_arg("issue", "binding_duplicate_contract")
                    .with_arg("binding", key),
                );
                continue;
            }
            declarations.push(BindingContract {
                key,
                file: unit.path.clone(),
                span: contract.span,
                callable: contract.callable,
                has_body: contract.has_body,
                def_id: contract.def_id,
            });
        }
    }
    if diagnostics.is_empty() {
        Ok((package, declarations, package_diagnostics))
    } else {
        Err(diagnostics)
    }
}

/// Reject unknown routes and whitespace-only symbols in all three maps.
/// Only bodyless callable declarations require a corresponding row; type and
/// annotation maps need not cover every exported type. All shape failures are
/// collected before returning, with source spans on missing callable bindings.
fn validate_bindings(
    path: &Path,
    manifest: &BindingManifest,
    declarations: &[BindingContract],
    declared_types: &BTreeSet<String>,
) -> Result<(), Vec<Diagnostic>> {
    let declaration_keys = declarations
        .iter()
        .map(|decl| decl.key.as_str())
        .collect::<BTreeSet<_>>();
    let binding_keys = manifest
        .functions
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();

    let mut diagnostics = Vec::new();
    for (key, binding) in &manifest.functions {
        if binding.symbol.trim().is_empty() {
            diagnostics.push(diagnostic(
                path,
                format!("binding `{key}` has an empty Rust symbol"),
                "binding_symbol_empty",
            ));
        }
        if !declaration_keys.contains(key.as_str()) {
            diagnostics.push(diagnostic(
                path,
                format!("binding `{key}` does not match a Faber declaration"),
                "binding_unknown_declaration",
            ));
        }
    }

    for (key, binding) in &manifest.types {
        if binding.symbol.trim().is_empty() {
            diagnostics.push(diagnostic(
                path,
                format!("type binding `{key}` has an empty target spelling"),
                "binding_symbol_empty",
            ));
        }
        if !declared_types.contains(key) {
            diagnostics.push(diagnostic(
                path,
                format!("type binding `{key}` does not match an exported Faber type"),
                "binding_unknown_type",
            ));
        }
    }

    for (key, binding) in &manifest.annotations {
        if binding.symbol.trim().is_empty() {
            diagnostics.push(diagnostic(
                path,
                format!("annotation binding `{key}` has an empty target spelling"),
                "binding_symbol_empty",
            ));
        }
        if !declared_types.contains(key) {
            diagnostics.push(diagnostic(
                path,
                format!(
                    "annotation binding `{key}` does not match an exported annotation contract"
                ),
                "binding_unknown_annotation",
            ));
        }
    }

    for declaration in declarations {
        if !declaration.has_body && !binding_keys.contains(declaration.key.as_str()) {
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "declaration `{}` has no Faber body and no binding",
                    declaration.key
                ))
                .with_phase(DiagnosticPhase::Analysis)
                .with_file(declaration.file.display().to_string())
                .with_span(declaration.span)
                .with_arg("issue", "binding_required_missing")
                .with_arg("binding", declaration.key.clone()),
            );
        }
    }

    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(diagnostics)
    }
}

/// Resolve only the package-level shim, if present, inside the package root.
/// `None` means no `[shim]` table, not a missing file; an empty path, escaping
/// path, or non-file is an error. The file is not parsed here.
fn validate_shim(
    package_root: &Path,
    binding_path: &Path,
    manifest: &BindingManifest,
) -> Result<Option<PathBuf>, Vec<Diagnostic>> {
    let Some(shim) = &manifest.shim else {
        return Ok(None);
    };
    if shim.path.trim().is_empty() {
        return Err(vec![diagnostic(
            binding_path,
            "binding shim.path must not be empty",
            "binding_shim_path_empty",
        )]);
    }
    let path = resolve_package_member(package_root, &shim.path, binding_path)
        .map_err(|diagnostic| vec![diagnostic])?;
    if !path.is_file() {
        return Err(vec![diagnostic(
            binding_path,
            format!("binding shim source is missing: {}", path.display()),
            "binding_shim_missing",
        )]);
    }
    Ok(Some(path))
}

/// Render exact callable wrappers from the owning analyzed units. Empty function
/// maps need no Rust proof; otherwise only the literal `rust` key is supported.
/// Rendering errors accumulate, and shape-only mode stops before Cargo execution. Route/unit
/// lookups are invariants established by route validation and contract collection; a broken
/// lookup is reported rather than silently omitting a requested probe.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "hir-rust")]
fn prove_rust_bindings(
    target: &str,
    package_root: &Path,
    binding_path: &Path,
    dependencies: &BTreeMap<String, String>,
    shim: Option<&Path>,
    manifest: &BindingManifest,
    declarations: &[BindingContract],
    package: &AnalyzedProgram,
    probe_mode: BindingProbeMode,
) -> Result<(), Vec<Diagnostic>> {
    if manifest.functions.is_empty() {
        return Ok(());
    }
    if target != "rust" {
        return Err(vec![
            crate::package_not_yet(format!(
                "binding contract probes are not supported for target `{target}`"
            ))
            .with_file(binding_path.display().to_string())
            .with_arg("issue", "binding_probe_target_unsupported"),
        ]);
    }

    let by_key = declarations
        .iter()
        .map(|declaration| (declaration.key.as_str(), declaration))
        .collect::<BTreeMap<_, _>>();
    let mut probes = Vec::new();
    let mut diagnostics = Vec::new();
    for (index, (key, binding)) in manifest.functions.iter().enumerate() {
        let Some(declaration) = by_key.get(key.as_str()).copied() else {
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "binding `{key}` has no matching analyzed declaration"
                ))
                .with_phase(DiagnosticPhase::Analysis)
                .with_file(binding_path.display().to_string())
                .with_arg("issue", "binding_probe_declaration_missing")
                .with_arg("binding", key.clone()),
            );
            continue;
        };
        let Some((_, unit)) = package.node_by_path(&declaration.file) else {
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "binding `{key}` has no owning analyzed source unit"
                ))
                .with_phase(DiagnosticPhase::Analysis)
                .with_file(declaration.file.display().to_string())
                .with_span(declaration.span)
                .with_arg("issue", "binding_probe_unit_missing")
                .with_arg("binding", key.clone()),
            );
            continue;
        };
        match render_binding_probe(
            &unit.analysis,
            declaration.def_id,
            &binding.symbol,
            &format!("__faber_binding_probe_{index}"),
        ) {
            Ok(probe) => probes.push(format!(
                "// binding: {key}\n// contract: {:?}\n{probe}",
                declaration.callable
            )),
            Err(error) => diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "binding `{key}` cannot be represented as a Rust ABI probe: {}",
                    error.message
                ))
                .with_phase(DiagnosticPhase::Codegen)
                .with_file(declaration.file.display().to_string())
                .with_span(declaration.span)
                .with_args(error.args)
                .with_arg("issue", "binding_probe_render_failed")
                .with_arg("binding", key.clone()),
            ),
        }
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    if probe_mode == BindingProbeMode::ShapeOnly {
        return Ok(());
    }

    run_rust_binding_probe(package_root, binding_path, dependencies, shim, &probes).map_err(
        |diagnostic| {
            vec![
                diagnostic.with_arg(
                    "bindings",
                    manifest
                        .functions
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(","),
                ),
            ]
        },
    )
}

/// Without Rust emission support, refuse nonempty function maps rather than
/// claiming a symbol proof. Empty maps still permit route-only verification.
#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "hir-rust"))]
fn prove_rust_bindings(
    target: &str,
    _package_root: &Path,
    binding_path: &Path,
    _dependencies: &BTreeMap<String, String>,
    _shim: Option<&Path>,
    manifest: &BindingManifest,
    _declarations: &[BindingContract],
    _package: &AnalyzedProgram,
    _probe_mode: BindingProbeMode,
) -> Result<(), Vec<Diagnostic>> {
    if manifest.functions.is_empty() {
        return Ok(());
    }
    Err(vec![diagnostic(
        binding_path,
        format!(
            "binding contract probes for target `{target}` are not available in this faber build; rebuild with feature `hir-rust`"
        ),
        "binding_probe_target_unavailable",
    )])
}

/// Attach a stable binding issue and manifest path to a product diagnostic.
fn diagnostic(path: &Path, message: impl Into<String>, issue: &'static str) -> Diagnostic {
    crate::package_diagnostic_error(message.into())
        .with_file(path.display().to_string())
        .with_arg("issue", issue)
}

#[cfg(test)]
#[path = "binding_test.rs"]
mod tests;
