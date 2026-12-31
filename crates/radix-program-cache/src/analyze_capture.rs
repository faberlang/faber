//! Single-pass analysis-observer wrappers capturing `#339` frontend-skip evidence, G1 linked
//! compile-time read manifests (`#345`), and `#346` template-dependency snapshots (`#602`).

use std::collections::BTreeMap;
use std::path::Path;

use radix_module::diagnostics::Diagnostic;
use radix_module::file_interface::FileInterface;

use super::{CapturedFrontendSkipPackage, capture_from_completed_program};
use crate::ir_cache::{
    ComptimeReadCapture, ComptimeReadManifest, LogicalModuleId, PackageInstanceId,
    PackageTemplateDeps, Sha256Hex, capture_comptime_reads_before_eval,
    capture_template_deps_from_analyzed_program,
};
use crate::library::LibraryInterfaceCache;
use radix_program::analyze::{
    AnalysisCacheObserver, AnalysisSeams, AnalyzedProgram, CompletedProgramContext, Config,
    PreEvalComptimeContext, SourceSelection, TestDiscoveryScope,
    analyze_package_spec_with_observer, apply_import_base_override, effective_package_config,
    package_root_for_input,
};

struct CacheCaptureObserver<'a> {
    root_package: &'a PackageInstanceId,
    capture_skip: bool,
    allow_template_deps: bool,
    capture_comptime: bool,
    pending_comptime: Option<ComptimeReadCapture>,
    captured_skip: Option<CapturedFrontendSkipPackage>,
    captured_comptime: BTreeMap<LogicalModuleId, ComptimeReadManifest>,
}

impl<'a> CacheCaptureObserver<'a> {
    fn new(
        root_package: &'a PackageInstanceId,
        capture_skip: bool,
        allow_template_deps: bool,
        capture_comptime: bool,
    ) -> Self {
        Self {
            root_package,
            capture_skip,
            allow_template_deps,
            capture_comptime,
            pending_comptime: None,
            captured_skip: None,
            captured_comptime: BTreeMap::new(),
        }
    }
}

impl AnalysisCacheObserver for CacheCaptureObserver<'_> {
    fn on_pre_eval_comptime(&mut self, ctx: PreEvalComptimeContext<'_>) {
        if !self.capture_comptime {
            return;
        }
        self.pending_comptime = Some(capture_comptime_reads_before_eval(
            self.root_package,
            ctx.package_root,
            ctx.imports,
            ctx.deferred_nodes,
            ctx.module_id,
            ctx.analysis,
            ctx.file_path,
            ctx.is_evaluated_shadow,
        ));
    }

    fn on_post_eval_comptime(&mut self, file_interface: &FileInterface) {
        if let Some(reads) = self.pending_comptime.take()
            && let Ok(manifest) = reads.finalize_after_eval(file_interface)
        {
            self.captured_comptime
                .insert(manifest.module.clone(), manifest);
        }
    }

    fn on_program_completed(
        &mut self,
        ctx: CompletedProgramContext<'_>,
        library_cache: &mut LibraryInterfaceCache,
    ) {
        if !self.capture_skip {
            return;
        }
        if let Ok(captured) = capture_from_completed_program(
            self.root_package,
            ctx.spec,
            ctx.package_name,
            ctx.files,
            ctx.files_by_path,
            ctx.export_surfaces_by_path,
            ctx.declaration_surfaces_by_path,
            ctx.imports,
            ctx.real_nodes,
            ctx.nodes,
            ctx.library_resolver,
            library_cache,
            self.allow_template_deps,
        ) {
            self.captured_skip = Some(captured);
        }
    }
}

/// Analyze a package as [`radix_program::analyze::analyze_package_retaining_library_cache`] while
/// recording per-module linked compile-time read closures and republished folded constant facts (G1, #345).
///
/// # Errors
///
/// Returns the exact same diagnostics as [`radix_program::analyze::analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_comptime_reads(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        BTreeMap<LogicalModuleId, ComptimeReadManifest>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut observer = CacheCaptureObserver::new(root_package, false, false, true);
    let (program, library_cache) = analyze_package_spec_with_observer(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some(&mut observer),
    )?;
    Ok((program, library_cache, observer.captured_comptime))
}

/// Analyze a package capturing both `#339` frontend-skip evidence (when eligible) and per-module
/// G1 linked compile-time read manifests (`#345`, `#601`) in a single analysis pass.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`radix_program::analyze::analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_skip_and_comptime_reads(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
        BTreeMap<LogicalModuleId, ComptimeReadManifest>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut observer = CacheCaptureObserver::new(root_package, true, false, true);
    let (program, library_cache) = analyze_package_spec_with_observer(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some(&mut observer),
    )?;
    Ok((
        program,
        library_cache,
        observer.captured_skip,
        observer.captured_comptime,
    ))
}

/// Analyze a package capturing `#339` frontend-skip evidence (admitting G2-tracked local
/// generics/defaults/field-walks when clean), per-module G1 linked compile-time read manifests
/// (`#345`, `#601`), and a `#346` [`PackageTemplateDeps`] snapshot (`#602`) in a single pass.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`radix_program::analyze::analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_skip_comptime_and_template_deps(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
    policy_digest: Option<Sha256Hex>,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
        BTreeMap<LogicalModuleId, ComptimeReadManifest>,
        Option<PackageTemplateDeps>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut observer = CacheCaptureObserver::new(root_package, true, true, true);
    let (program, library_cache) = analyze_package_spec_with_observer(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some(&mut observer),
    )?;
    let template_deps = if !program.diagnostics.iter().any(Diagnostic::is_error) {
        capture_template_deps_from_analyzed_program(root_package.clone(), &program, policy_digest)
            .ok()
    } else {
        None
    };
    let safe_for_skip = template_deps
        .as_ref()
        .is_some_and(|deps| !deps.has_conservative_miss());
    let captured_skip = if safe_for_skip {
        observer.captured_skip
    } else {
        None
    };
    Ok((
        program,
        library_cache,
        captured_skip,
        observer.captured_comptime,
        template_deps,
    ))
}

/// Analyze a package using `analyze_package_retaining_library_cache` while opportunistically
/// capturing `#339` frontend-skip evidence if the package is warning-free and strictly eligible.
///
/// Capture is fail-open: ineligible packages (kernels, `@ nucleum`, `comptime`, generics, field
/// defaults, CLI/test roots, warnings) simply yield `None` without affecting analysis results.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`radix_program::analyze::analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_frontend_skip(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut observer = CacheCaptureObserver::new(root_package, true, false, false);
    let (program, library_cache) = analyze_package_spec_with_observer(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some(&mut observer),
    )?;
    Ok((program, library_cache, observer.captured_skip))
}

/// Analyze a package capturing both `#339` frontend-skip evidence (admitting G2-tracked local
/// generics/defaults/field-walks when clean) and a complete `#346` [`PackageTemplateDeps`]
/// snapshot (`#602`).
///
/// Fails closed: if `PackageTemplateDeps` capture fails or records any conservative miss reason
/// (such as an unavailable template body, unresolved helper callee, indirect template reference, or
/// computed struct key), `frontend_skip` is cleared to `None` while the returned
/// `Option<PackageTemplateDeps>` still carries the miss snapshot so exact-hit lookups also take
/// the cold path cleanly.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`radix_program::analyze::analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_frontend_skip_and_template_deps(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
    policy_digest: Option<Sha256Hex>,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
        Option<PackageTemplateDeps>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut observer = CacheCaptureObserver::new(root_package, true, true, false);
    let (program, library_cache) = analyze_package_spec_with_observer(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some(&mut observer),
    )?;
    let template_deps = if !program.diagnostics.iter().any(Diagnostic::is_error) {
        capture_template_deps_from_analyzed_program(root_package.clone(), &program, policy_digest)
            .ok()
    } else {
        None
    };
    let safe_for_skip = template_deps
        .as_ref()
        .is_some_and(|deps| !deps.has_conservative_miss());
    let captured = if safe_for_skip {
        observer.captured_skip
    } else {
        None
    };
    Ok((program, library_cache, captured, template_deps))
}
