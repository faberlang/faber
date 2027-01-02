//! Coordinate package analysis, import linking, MIR lowering, and the final validation gate.
//!
//! Source routes obtain an `AnalyzedProgram` and its library cache from package analysis;
//! loaded routes supply that graph and an explicit local-import link table. Each node must
//! retain its matching HIR, types, interner, and semantic facts. This module orders qualification,
//! CLI planning, link discovery, kernel-call checks, specialization, HIR rewriting, and lowering.
//! `link` owns import resolution/rewrites; `lower` and `remap` own merging identities and arenas.
//!
//! Successful preparation lends a `LoweredMirUnit` and, for entry-based routes, a
//! `PreparedPackageMir` to a higher-ranked callback. References to preparation-owned data cannot
//! escape through its result. The MIR proof covers structural/type validation, not a consumer's
//! backend subset or host/device capabilities. Test linking instead uses explicit roots and a
//! named remapping anchor, returning original-source-to-MIR function identities without requiring
//! a package entry.
//!
//! Errors stop before the callback and return file-attributed diagnostics; callback errors on
//! prepared routes propagate unchanged. Source analysis and library resolution can read files,
//! qualification can evaluate compile-time expressions, and product policy enters through
//! `MirSeams`. This coordinator writes no artifacts or launches external tools itself. Consumers
//! in `routes` select execution or artifact output; `image` assembles in-memory MIR carriers.

use super::{
    AnalyzedProgram, BTreeMap, CliPackagePlan, CliPlanningMode, Config, DefId,
    DeviceManifestConfig, Diagnostic, HashMap, HirItemKind, LibraryInterfaceCache, LoweredMirUnit,
    MirSeams, ModuleId, PackageMirConsumer, PackageMirLinks, Path, PathBuf, PreparedPackageMir,
    TestFunctionIds, TestPackageScope, air_specialize, canonicalize_direct_definition_callees,
    collect_package_runtime_requirements, kernel_import_calls, local_namespace_call_targets,
    lower_package_units, mir_diag, mir_validation_diag, plan_cli_package,
    rewrite_unit_namespace_calls, validate_program,
};

/// Inputs shared by source and reconstructed-package preparation, kept together so their
/// linking, CLI, and cache policies travel through the same pipeline.
struct PackageMirPreparation<'a> {
    /// Effective analysis/lowering configuration; source interpretation resolves its target first.
    config: &'a Config,
    /// Runtime arguments used only when CLI planning parses concrete values.
    argumenta: &'a [String],
    /// Parse concrete arguments or construct check-only inputs.
    cli_mode: CliPlanningMode,
    /// Select whether external library bodies join the merged program or remain provider calls.
    consumer: PackageMirConsumer,
    /// Inspect CLI data before lowering; an inspector takes over runtime argv planning.
    cli_inspector: Option<
        &'a dyn Fn(&radix_module::driver::AnalyzedModule, &Path) -> Result<(), Vec<Diagnostic>>,
    >,
    /// Explicit caller-path/binding-to-target-path links for loaded packages; `None` uses source
    /// import resolution. `Some` with an empty table does not fall back to filesystem discovery.
    loaded_links: Option<&'a BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
    /// The cache the package analysis filled. Link and lowering reuse it when
    /// it analyzes libraries exactly as `library_cache_for_config(config)`
    /// would (same target, device mode, and locale-loader callback); otherwise they start fresh.
    /// `None` means no analysis cache is available, as on reconstructed-package routes.
    analysis_library_cache: Option<LibraryInterfaceCache>,
    /// Timings captured before and during MIR preparation.
    timing: super::MirPreparationTiming,
    /// Optional plain-host local sibling MIR cache context.
    host_mir_cache: Option<&'a crate::ir_cache::HostMirCacheContext<'a>>,
    /// Whether `qualify_program` has already been applied to `package` by the caller.
    already_qualified: bool,
    /// Whether to collect read-only compile-time space-optimization plan inspections.
    collect_space_opt: bool,
}

/// Convert elapsed wall time to nanoseconds for diagnostic reporting, saturating only at the
/// unrepresentable extreme rather than wrapping a receipt counter.
fn elapsed_nanoseconds(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Reuse analysis results only when `analyzes_like` accepts their target, device mode, and
/// locale-loader callback as equivalent to a freshly constructed cache. `None` or incompatible
/// policy selects the fresh cache; construction through the seam occurs even on reuse, so the
/// product supplies the comparison policy rather than this module guessing it.
fn library_cache_for_preparation(
    config: &Config,
    seams: &MirSeams,
    analysis_cache: Option<LibraryInterfaceCache>,
) -> LibraryInterfaceCache {
    let fresh = (seams.library_cache_for_config)(config);
    match analysis_cache {
        Some(cache) if cache.analyzes_like(&fresh) => cache,
        _ => fresh,
    }
}

/// Analyze and lower a source package for an external target's inspection callback.
///
/// `input` must be an absolute source-file, package-directory, or `faber.toml` path; discovery
/// and source analysis read the package from disk. `seams` supplies product resolution policy.
/// Analysis uses the caller's target without invoking the effective-execution-target callback.
/// Source-preserving targets are subsequently qualified as `MirStepper` to prepare literals for
/// lowering; this is lowering preparation, not backend admission. Local imports are linked, but
/// external library calls remain provider-backed rather than pulling library bodies into the
/// program. Concrete CLI planning receives an empty argument vector, so required operands can
/// reject a probe.
///
/// On success, `run` is called once with the merged, validated unit and its lowering metadata;
/// its result is returned as `Ok(R)`. The callback may return owned observations but cannot
/// retain borrows of the unit. This function does not execute the entry or enforce an external
/// backend's emission capabilities. Device manifest configuration is resolved before the callback
/// even though this wrapper exposes only the lowered carrier, not `PreparedPackageMir`.
///
/// # Errors
/// Returns analysis, qualification, CLI, linking, specialization, lowering, validation, or
/// device-configuration diagnostics without invoking `run`. If `R` itself is a `Result`, it stays
/// nested inside `Ok(R)`; a callback's `Err` is not a preparation failure.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode_and_consumer(
        config,
        input,
        &[],
        CliPlanningMode::Parsed,
        PackageMirConsumer::ExternalTarget,
        seams,
        |_, lowered| Ok(run(lowered)),
    )
}

/// Analyze and lower a source package for an external target's inspection callback while also
/// collecting deterministic, read-only compile-time space-optimization plan inspections across all
/// analyzed package modules.
///
/// # Errors
/// As [`with_lowered_package_mir`].
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_lowered_package_mir_and_space_opt<R>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(
        &LoweredMirUnit<'a>,
        &[radix_mir_lower::lower::space_opt_inspect::SpaceOptPlanInspection],
    ) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_for_consumer_and_space_opt(
        config,
        input,
        &[],
        CliPlanningMode::Parsed,
        PackageMirConsumer::ExternalTarget,
        seams,
        None,
        None,
        true,
        |_, lowered, space_opt| Ok(run(lowered, space_opt)),
    )
}

/// Analyze and lower a source package using the interpreted consumer's library-body linking.
///
/// Unlike `with_lowered_package_mir`, this resolves the effective execution target through
/// `seams` before analysis and links external library imports into the merged program. This
/// lets a callback inspect the interpreted library bodies and lowering sidecars used by package
/// execution, without executing the entry. It does not expose the separate prepared device policy.
/// `input` has the absolute-path discovery contract of `with_lowered_package_mir`. Concrete CLI
/// planning still receives no runtime arguments.
///
/// `run` is invoked once after validation and device-configuration resolution; `Ok(R)` contains
/// its unchanged result. Borrows of the lowered unit cannot escape; owned observations may.
/// Source/library reads and compile-time evaluation can occur before the callback.
///
/// # Errors
/// Returns target-resolution, analysis, execution-contract, preparation, or device-configuration
/// diagnostics. The callback is not invoked on any such failure; its own result is not flattened.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_interpreted_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_interpreted_lowered_package_mir_with_timing(config, input, &[], seams, |lowered, _| {
        run(lowered)
    })
}

/// [`with_interpreted_lowered_package_mir`] that lends package-analysis and MIR-preparation times.
///
/// `argumenta` are planned as concrete CLI values, so a required `@ operand` binds from them
/// exactly as it does on an interpreted run. An empty vector leaves required operands unbound.
pub fn with_interpreted_lowered_package_mir_with_timing<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, super::MirPreparationTiming) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_interpreted_lowered_package_mir_with_timing_and_retained(
        config,
        input,
        argumenta,
        seams,
        |lowered, timing, _| run(lowered, timing),
    )
}

/// [`with_interpreted_lowered_package_mir_with_timing`] that also lends the non-error diagnostics
/// retained by package analysis.
///
/// The diagnostics slice is `PreparedPackageMir::analysis_diagnostics`: warnings and advisories an
/// accepted compile should still render, empty when analysis retained none. A timed consumer that
/// renders them keeps the program's compiler diagnostics identical to the untimed route's.
///
/// # Errors
/// As [`with_interpreted_lowered_package_mir`].
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_interpreted_lowered_package_mir_with_timing_and_retained<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, super::MirPreparationTiming, &[Diagnostic]) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode_and_consumer(
        config,
        input,
        argumenta,
        CliPlanningMode::Parsed,
        PackageMirConsumer::Interpreted,
        seams,
        |prepared, lowered| {
            Ok(run(
                lowered,
                prepared.timing,
                &prepared.analysis_diagnostics,
            ))
        },
    )
}

/// [`with_interpreted_lowered_package_mir`] that also lends the entry's native `--help` text and
/// the non-error diagnostics retained by package analysis.
///
/// The text is the single-command root help a native process entry carries; see
/// `PreparedPackageMir::native_help`. It is `None` for any other entry. The diagnostics slice is
/// `PreparedPackageMir::analysis_diagnostics`: warnings and advisories an accepted compile should
/// still render, empty when analysis retained none. `argumenta` select the
/// concrete CLI values planned for a run, as in
/// [`with_interpreted_lowered_package_mir_with_timing`].
///
/// # Errors
/// As [`with_interpreted_lowered_package_mir`].
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_interpreted_lowered_package_mir_and_native_help<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, Option<&str>, &[Diagnostic]) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_interpreted_lowered_package_mir_and_native_help_with_host_mir_cache(
        config, input, argumenta, seams, None, run,
    )
}

/// Analyze and lower a source package with linked library bodies in native-process CLI mode,
/// lending validated MIR together with the entry's generated `--help` text (independent of the
/// `mir-clif` engine selector) and the non-error diagnostics retained by package analysis.
///
/// # Errors
/// Returns preparation or target diagnostics before `run`.
pub fn with_native_lowered_package_mir_and_help<R>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, Option<&str>, &[Diagnostic]) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_for_consumer(
        config,
        input,
        &[],
        CliPlanningMode::NativeProcess,
        PackageMirConsumer::Interpreted,
        seams,
        None,
        None,
        |prepared, lowered| {
            Ok(run(
                lowered,
                prepared.native_help.as_deref(),
                &prepared.analysis_diagnostics,
            ))
        },
    )
}

/// [`with_interpreted_lowered_package_mir_and_native_help`] with an optional plain-host local MIR
/// cache context so eligible local modules can mix cached schema-4 MIR with freshly lowered units.
///
/// Passing `None` matches [`with_interpreted_lowered_package_mir_and_native_help`] exactly.
///
/// # Errors
/// As [`with_interpreted_lowered_package_mir_and_native_help`].
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_interpreted_lowered_package_mir_and_native_help_with_host_mir_cache<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
    host_mir_cache: Option<&crate::ir_cache::HostMirCacheContext<'_>>,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, Option<&str>, &[Diagnostic]) -> R,
) -> Result<R, Vec<Diagnostic>> {
    #[cfg(feature = "mir-clif")]
    let cli_mode = match &config.clif_engine {
        radix_module::ClifEngine::Object => CliPlanningMode::NativeProcess,
        radix_module::ClifEngine::Jit(_) => CliPlanningMode::Parsed,
    };
    #[cfg(not(feature = "mir-clif"))]
    let cli_mode = CliPlanningMode::Parsed;
    with_prepared_package_mir_for_consumer(
        config,
        input,
        argumenta,
        cli_mode,
        PackageMirConsumer::Interpreted,
        seams,
        None,
        host_mir_cache,
        |prepared, lowered| {
            Ok(run(
                lowered,
                prepared.native_help.as_deref(),
                &prepared.analysis_diagnostics,
            ))
        },
    )
}

/// The help text `argumenta` ask of the entry's `@ cli` program, without planning or lowering.
///
/// Analyzes the package under the interpreted consumer's target policy, exactly as an interpreted
/// run does, then asks whether arguments request help or the declared root version before `--`,
/// outside option values. `Some(text)` is the text to print on stdout with a
/// line terminator before exiting zero, the same text the source targets print; `None` means the
/// run proceeds normally. Source and library reads can occur; nothing runs.
///
/// # Errors
/// Returns target-resolution or analysis diagnostics. A caller that only wants to know whether to
/// print help may treat them as no request: the normal run reports the same failures.
pub fn cli_help_request(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
) -> Result<Option<String>, Vec<Diagnostic>> {
    #[cfg(feature = "mir-clif")]
    crate::install_deferred_evaluator();
    let target = (seams.executed_lane_target)(config, input).map_err(|diag| vec![*diag])?;
    let config = config.clone().with_target(target);
    let (package, _) =
        crate::analyze::analyze_package_retaining_library_cache(&config, input, &seams.analysis)?;
    if package
        .diagnostics
        .iter()
        .any(radix_module::Diagnostic::is_error)
    {
        return Err(package.diagnostics);
    }
    Ok(super::cli_plan::cli_help_request(&package, argumenta))
}

/// Probe package lowering without requiring runtime CLI argument values.
///
/// Uses interpreted library linking and effective-target resolution, but asks CLI planning for
/// check-only argument records and skips the execution-contract gate used by ordinary runs.
/// The callback sees validated MIR and lowering metadata, not proof of runtime argument validity
/// or backend capability. `input` and `seams` have the source-package contract of
/// `with_interpreted_lowered_package_mir`; file reads and compile-time evaluation may occur.
///
/// On success `run` is called once and its result becomes `Ok(R)`; no unit borrows may escape.
/// A result returned by `run` is not flattened. No entry execution is performed here.
///
/// # Errors
/// Returns effective-target, analysis, qualification, check-only CLI planning, linking,
/// specialization, lowering, validation, or device-configuration diagnostics before `run`.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_check_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode_and_consumer(
        config,
        input,
        &[],
        CliPlanningMode::Check,
        PackageMirConsumer::Interpreted,
        seams,
        |_, lowered| Ok(run(lowered)),
    )
}

/// Lower an already-analyzed source package for a check-only consumer.
///
/// Takes ownership of the caller's analysis so a builder that must gate or
/// inspect the graph before lowering can run its admissions first and then
/// reuse this one analyzed graph instead of analyzing the input twice. The
/// package must carry the target policy the caller wants: unlike
/// [`with_check_lowered_package_mir`], the effective target is not re-resolved
/// through `seams`, so `config` must be the same configuration the analysis
/// used. Everything else matches that wrapper: check-only CLI planning with no
/// runtime arguments, interpreted linking (external library bodies join the
/// merged program), no explicit link table, and one callback invocation on the
/// merged, validated unit after device configuration resolves.
///
/// `run` is called once and its result becomes `Ok(R)`; no unit borrows may
/// escape. A result returned by `run` is not flattened.
///
/// # Errors
/// Returns existing package errors, qualification, check-only CLI planning,
/// linking, specialization, lowering, validation, or device-configuration
/// diagnostics before `run`.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_check_lowered_package_mir_from_graph<R>(
    config: &Config,
    package: AnalyzedProgram,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    // Device manifest policy resolves after MIR succeeds; the analyzed spec's
    // entry path is the only input identity this graph-only route has.
    let device_input = package.spec.entry.clone();
    prepare_package_mir(
        package,
        PackageMirPreparation {
            config,
            argumenta: &[],
            cli_mode: CliPlanningMode::Check,
            consumer: PackageMirConsumer::Interpreted,
            cli_inspector: None,
            loaded_links: None,
            analysis_library_cache: None,
            timing: super::MirPreparationTiming::default(),
            host_mir_cache: None,
            already_qualified: false,
            collect_space_opt: false,
        },
        seams,
        || (seams.device_config_for_input)(&device_input),
        |_, lowered| Ok(run(lowered)),
    )
}

/// Lower an already-analyzed and already-qualified source package for a check-only consumer.
///
/// The caller must have already checked `package.diagnostics` for errors and run
/// [`crate::qualify::qualify_program_with_report`] (or [`crate::qualify::qualify_program`])
/// using the exact qualification config implied by `config` (`MirStepper` when
/// `keeps_authored_form(config.target)` is true, otherwise `config`). Passing
/// `analysis_library_cache` avoids re-analyzing library interfaces during linking and lowering.
///
/// # Errors
/// Returns existing package errors, check-only CLI planning, linking, specialization, lowering,
/// validation, or device-configuration diagnostics before `run`.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_check_lowered_package_mir_qualified<R>(
    config: &Config,
    package: AnalyzedProgram,
    analysis_library_cache: Option<LibraryInterfaceCache>,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    let device_input = package.spec.entry.clone();
    prepare_package_mir(
        package,
        PackageMirPreparation {
            config,
            argumenta: &[],
            cli_mode: CliPlanningMode::Check,
            consumer: PackageMirConsumer::Interpreted,
            cli_inspector: None,
            loaded_links: None,
            analysis_library_cache,
            timing: super::MirPreparationTiming::default(),
            host_mir_cache: None,
            already_qualified: true,
            collect_space_opt: false,
        },
        seams,
        || (seams.device_config_for_input)(&device_input),
        |_, lowered| Ok(run(lowered)),
    )
}

/// Lower a source package through the interpreted route with an explicit plain-host local MIR
/// cache context.
#[cfg(test)]
pub(super) fn with_interpreted_lowered_package_mir_and_host_mir_cache<R>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    host_mir_cache: Option<&crate::ir_cache::HostMirCacheContext<'_>>,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    let target = (seams.executed_lane_target)(config, input).map_err(|diag| vec![*diag])?;
    let effective_config = config.clone().with_target(target);
    let (package, analysis_library_cache) =
        crate::analyze::analyze_package_retaining_library_cache(
            &effective_config,
            input,
            &seams.analysis,
        )?;
    prepare_package_mir(
        package,
        PackageMirPreparation {
            config: &effective_config,
            argumenta: &[],
            cli_mode: CliPlanningMode::Check,
            consumer: PackageMirConsumer::Interpreted,
            cli_inspector: None,
            loaded_links: None,
            analysis_library_cache: Some(analysis_library_cache),
            timing: super::MirPreparationTiming::default(),
            host_mir_cache,
            already_qualified: false,
            collect_space_opt: false,
        },
        seams,
        || (seams.device_config_for_input)(input),
        |_, lowered| Ok(run(lowered)),
    )
}

/// Link explicit test roots and lend validated MIR plus their source-identity lookup to `run`.
///
/// Takes ownership of an already-analyzed, target-qualified package with coherent per-node
/// arenas and import graph. `package.roots` must be nonempty; their recorded local import closure
/// and `scope.remap_anchor` are retained. The anchor must name an analyzed node and supplies the
/// merged identity/type space, not a required executable entry. External library bodies are
/// linked under interpreted policy, potentially reading library sources through the cache.
/// No package-source reanalysis, package target qualification, or CLI planning occurs here. The
/// execution-contract gate checks every supplied node before scope pruning, including nodes that
/// the roots will not retain. The caller's `config` must match the already-qualified analysis;
/// this route does not resolve an effective target or read device manifest configuration.
///
/// Every requested `(path, original DefId)` in `scope.functions` must name a function in the
/// retained graph and identify exactly one function after remapping and lowering. This is a caller
/// obligation: lookup does not revalidate path ownership when no source rewrite exists. An empty
/// request yields an empty lookup. `run` is called once on success, its result becomes `Ok(R)`
/// without flattening a nested result, and its borrows cannot escape. This wrapper does not invoke
/// a test function.
///
/// # Errors
/// Returns existing package errors, execution-contract mismatches, empty roots or a missing
/// anchor, linking/lowering/validation diagnostics, or missing/ambiguous requested function
/// identities. The callback is not invoked on failure.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_linked_test_package_mir<R>(
    package: AnalyzedProgram,
    scope: &TestPackageScope,
    config: &Config,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&radix_mir::ValidatedMir<'a>, &TestFunctionIds) -> R,
) -> Result<R, Vec<Diagnostic>> {
    with_linked_test_package_lowered_mir(package, scope, config, seams, |lowered, ids| {
        run(&lowered.validated, ids)
    })
}

/// Link test roots while exposing the complete lowered unit, including device metadata.
///
/// Uses the ownership, analyzed-input, root/anchor, identity-map, and callback contracts of
/// `with_linked_test_package_mir`. A device-session consumer needs this form because a bare
/// validated program does not carry all device-function metadata required for image assembly.
/// The callback receives both carriers from the same lowering run; neither borrow may escape.
/// It is invoked only after final validation and exact requested-function lookup. Library
/// resolution can read files; this function performs no runtime execution itself and does not
/// construct `PreparedPackageMir` or load device manifest policy.
///
/// # Errors
/// Returns the package, contract, scope, link, lowering, validation, and identity-map failures
/// described by `with_linked_test_package_mir`.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
pub fn with_linked_test_package_lowered_mir<R>(
    package: AnalyzedProgram,
    scope: &TestPackageScope,
    config: &Config,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, &TestFunctionIds) -> R,
) -> Result<R, Vec<Diagnostic>> {
    if package
        .diagnostics
        .iter()
        .any(radix_module::Diagnostic::is_error)
    {
        return Err(package.diagnostics);
    }

    crate::qualify::require_contract_execution_targets(
        &package,
        radix_module::codegen::Target::MirStepper,
    )?;

    let mut library_cache = (seams.library_cache_for_config)(config);
    link_package_lowered_functions(package, scope, config, &mut library_cache, run)
}

/// Link test roots using a caller-owned library cache rather than constructing one from seams.
///
/// The caller must supply error-free, target-qualified analysis and a cache configured for it:
/// unlike the public test wrappers, this entry does not gate existing diagnostics or annotated
/// execution contracts. Mutates the cache during interpreted library resolution. Root/anchor
/// and requested-function requirements match `with_linked_test_package_mir`; no CLI is planned.
///
/// # Errors
/// Returns scope, linking, specialization, lowering, validation, or identity-map diagnostics.
/// On success `run` observes validated MIR and the lookup; its result is wrapped in `Ok`.
pub(crate) fn link_package_functions<R>(
    package: AnalyzedProgram,
    scope: &TestPackageScope,
    config: &Config,
    library_cache: &mut LibraryInterfaceCache,
    run: impl for<'a> FnOnce(&radix_mir::ValidatedMir<'a>, &TestFunctionIds) -> R,
) -> Result<R, Vec<Diagnostic>> {
    link_package_lowered_functions(package, scope, config, library_cache, |lowered, ids| {
        run(&lowered.validated, ids)
    })
}

/// Shared test-link implementation retaining the whole lowering carrier for device consumers.
/// Scope pruning must precede link discovery so unrelated modules do not contribute imports.
/// The caller owns the earlier diagnostic/target gates; this helper checks the remapped result.
fn link_package_lowered_functions<R>(
    mut package: AnalyzedProgram,
    scope: &TestPackageScope,
    config: &Config,
    library_cache: &mut LibraryInterfaceCache,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, &TestFunctionIds) -> R,
) -> Result<R, Vec<Diagnostic>> {
    let library_resolver = package.library_resolver.clone();
    let anchor_id = apply_test_link_scope(&mut package, scope)?;
    // Analysis has already checked every body. Discard unselected test bodies before
    // link discovery and specialization, so they do not contribute compilation work.
    for unit in package.nodes.values_mut() {
        unit.analysis.hir.items.retain(|item| {
            !matches!(&item.kind, HirItemKind::Function(function) if function.test.is_some())
                || scope
                    .functions
                    .iter()
                    .any(|(path, id)| path == &unit.path && *id == item.def_id)
        });
    }
    let anchor_path = package
        .nodes
        .get(&anchor_id)
        .map(|node| node.path.clone())
        .ok_or_else(|| {
            vec![crate::package_diagnostic_error(
                "internal invariant: remap anchor is a program node",
            )]
        })?;
    let mut links = local_namespace_call_targets(
        &package,
        PackageMirConsumer::Interpreted,
        &library_resolver,
        library_cache,
        package.carried_links.as_ref(),
    )?;
    kernel_import_calls::check_kernel_import_calls(
        &package,
        &links,
        &library_resolver,
        library_cache,
    )?;
    air_specialize::plan_package_instances(
        &mut package,
        &mut links,
        config,
        &library_resolver,
        library_cache,
    )?;
    // Tests can request functions without any namespace call making them reachable. Reserve
    // identities before rewriting so those bodies remain distinguishable across source units.
    reserve_test_scope_sources(&package, &anchor_path, &mut links);
    for unit in package.nodes.values_mut() {
        rewrite_unit_namespace_calls(
            unit,
            &links.calls,
            &links.data_member_targets,
            &links.namespaces,
            &links.method_targets,
        )?;
    }
    air_specialize::rewrite_package_instance_calls(&mut package, &links.air_calls);
    air_specialize::prune_unused_numeric_host_templates(&mut package, &links);

    let cli_plan = CliPackagePlan::default();
    let mut lowered = lower_package_units(
        &mut package,
        &anchor_id,
        &links,
        &library_resolver,
        library_cache,
        &cli_plan,
        config.no_fuse,
        config.kernel_lowering,
        config.device_mode.infers_local_kernel_helpers(),
    )?;
    lowered = canonicalize_direct_definition_callees(lowered, &anchor_path)?;
    validate_program(lowered.validated.program(), lowered.validated.validation()).map_err(
        |errors| {
            errors
                .into_iter()
                .map(|error| mir_validation_diag(&anchor_path, error))
                .collect::<Vec<_>>()
        },
    )?;
    let function_ids = linked_test_function_ids(&lowered, &links, scope, &anchor_path)?;
    Ok(run(&lowered, &function_ids))
}

/// Prepare a source package with concrete CLI arguments and interpreted linking.
/// The callback borrows matching preparation metadata and validated lowering; its diagnostic
/// result propagates unchanged. Analysis, library, and manifest seams may read files.
///
/// # Errors
/// Returns target-resolution or preparation diagnostics before `run`, or `run`'s own errors.
pub(super) fn with_prepared_package_mir<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&PreparedPackageMir<'a>, &LoweredMirUnit<'a>) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode(
        config,
        input,
        argumenta,
        CliPlanningMode::Parsed,
        seams,
        run,
    )
}

/// Select concrete, runtime-image, or check-only CLI planning for an interpreted source package.
/// `argumenta` matters for concrete parsing; the other modes build records without parsing it.
/// Resolves the effective target before analysis and lends both result carriers only on success.
///
/// # Errors
/// Returns target-resolution, preparation, or callback diagnostics.
pub(super) fn with_prepared_package_mir_with_cli_mode<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    cli_mode: CliPlanningMode,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&PreparedPackageMir<'a>, &LoweredMirUnit<'a>) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode_and_consumer(
        config,
        input,
        argumenta,
        cli_mode,
        PackageMirConsumer::Interpreted,
        seams,
        run,
    )
}

/// Analyze source under the consumer's target policy, retaining its library cache for linking.
/// Interpreted consumers resolve a target through seams; external consumers preserve `config`.
/// The same effective config reaches analysis and preparation to keep ABI and cache policy aligned.
///
/// # Errors
/// Returns target-resolution, source-analysis, preparation, or callback diagnostics.
pub(super) fn with_prepared_package_mir_with_cli_mode_and_consumer<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    cli_mode: CliPlanningMode,
    consumer: PackageMirConsumer,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&PreparedPackageMir<'a>, &LoweredMirUnit<'a>) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_for_consumer(
        config, input, argumenta, cli_mode, consumer, seams, None, None, run,
    )
}

#[allow(clippy::too_many_arguments)]
fn with_prepared_package_mir_for_consumer<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    cli_mode: CliPlanningMode,
    consumer: PackageMirConsumer,
    seams: &MirSeams,
    cli_inspector: Option<
        &dyn Fn(&radix_module::driver::AnalyzedModule, &Path) -> Result<(), Vec<Diagnostic>>,
    >,
    host_mir_cache: Option<&crate::ir_cache::HostMirCacheContext<'_>>,
    run: impl for<'a> FnOnce(&PreparedPackageMir<'a>, &LoweredMirUnit<'a>) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_for_consumer_and_space_opt(
        config,
        input,
        argumenta,
        cli_mode,
        consumer,
        seams,
        cli_inspector,
        host_mir_cache,
        false,
        |prepared, lowered, _| run(prepared, lowered),
    )
}

#[allow(clippy::too_many_arguments)]
fn with_prepared_package_mir_for_consumer_and_space_opt<R>(
    config: &Config,
    input: &Path,
    argumenta: &[String],
    cli_mode: CliPlanningMode,
    consumer: PackageMirConsumer,
    seams: &MirSeams,
    cli_inspector: Option<
        &dyn Fn(&radix_module::driver::AnalyzedModule, &Path) -> Result<(), Vec<Diagnostic>>,
    >,
    host_mir_cache: Option<&crate::ir_cache::HostMirCacheContext<'_>>,
    collect_space_opt: bool,
    run: impl for<'a> FnOnce(
        &PreparedPackageMir<'a>,
        &LoweredMirUnit<'a>,
        &[radix_mir_lower::lower::space_opt_inspect::SpaceOptPlanInspection],
    ) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    // Resolve execution policy before analysis rather than retargeting only the lowered result:
    // target-dependent semantic facts and the eventual execution ABI must describe the same route.
    // External probes keep the caller's target and defer backend admission to emission.
    let effective_config;
    let config = match consumer {
        PackageMirConsumer::Interpreted => {
            let target = (seams.executed_lane_target)(config, input).map_err(|diag| vec![*diag])?;
            effective_config = config.clone().with_target(target);
            &effective_config
        }
        PackageMirConsumer::ExternalTarget => config,
    };
    let analysis_start = std::time::Instant::now();
    #[cfg(feature = "mir-clif")]
    crate::install_deferred_evaluator();
    let (package, analysis_library_cache) =
        crate::analyze::analyze_package_retaining_library_cache(config, input, &seams.analysis)?;
    let timing = super::MirPreparationTiming {
        package_analysis_ns: elapsed_nanoseconds(analysis_start.elapsed()),
        mir_lowering_ns: 0,
    };
    prepare_package_mir_with_space_opt(
        package,
        PackageMirPreparation {
            config,
            argumenta,
            cli_mode,
            consumer,
            cli_inspector,
            loaded_links: None,
            analysis_library_cache: Some(analysis_library_cache),
            timing,
            host_mir_cache,
            already_qualified: false,
            collect_space_opt,
        },
        seams,
        || (seams.device_config_for_input)(input),
        run,
    )
}

fn prepare_package_mir<R>(
    package: AnalyzedProgram,
    preparation: PackageMirPreparation<'_>,
    seams: &MirSeams,
    device_config: impl FnOnce() -> Result<DeviceManifestConfig, Vec<Diagnostic>>,
    run: impl for<'a> FnOnce(&PreparedPackageMir<'a>, &LoweredMirUnit<'a>) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    prepare_package_mir_with_space_opt(
        package,
        preparation,
        seams,
        device_config,
        |prepared, lowered, _| run(prepared, lowered),
    )
}

fn prepare_package_mir_with_space_opt<R>(
    mut package: AnalyzedProgram,
    preparation: PackageMirPreparation<'_>,
    seams: &MirSeams,
    device_config: impl FnOnce() -> Result<DeviceManifestConfig, Vec<Diagnostic>>,
    run: impl for<'a> FnOnce(
        &PreparedPackageMir<'a>,
        &LoweredMirUnit<'a>,
        &[radix_mir_lower::lower::space_opt_inspect::SpaceOptPlanInspection],
    ) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    let PackageMirPreparation {
        config,
        argumenta,
        cli_mode,
        consumer,
        cli_inspector,
        loaded_links,
        analysis_library_cache,
        mut timing,
        host_mir_cache,
        already_qualified,
        collect_space_opt,
    } = preparation;
    let mir_lowering_start = std::time::Instant::now();
    if package
        .diagnostics
        .iter()
        .any(radix_module::Diagnostic::is_error)
    {
        return Err(package.diagnostics);
    }
    if matches!(
        cli_mode,
        CliPlanningMode::Parsed | CliPlanningMode::NativeProcess
    ) && consumer == PackageMirConsumer::Interpreted
    {
        // The external-target route lends MIR to inspection probes. Actual
        // external artifact builders enforce their target at the owning emit
        // seam; inspection retains the caller's existing CLI-planning rules.
        crate::qualify::require_contract_execution_targets(
            &package,
            radix_module::codegen::Target::MirStepper,
        )?;
    }
    // The package may arrive in the neutral FHIR form: analyzed under the
    // implicit portable target of a manifest, or loaded from artifacts. MIR
    // lowering needs literals, so qualify it for a MIR target first (the
    // runner when the analysis target is the neutral one). A package analyzed
    // for a MIR target is unchanged by this.
    let qualify_config = if radix_module::driver::keeps_authored_form(config.target) {
        config
            .clone()
            .with_target(radix_module::codegen::Target::MirStepper)
    } else {
        config.clone()
    };
    if !already_qualified {
        #[cfg(feature = "mir-clif")]
        crate::install_deferred_evaluator();
        crate::qualify::qualify_program(&mut package, &qualify_config)?;
    }
    // Preparation is still on the success path here, so everything retained so far is non-error
    // diagnostics from analysis and qualification. Capture them for the consumer before lowering
    // borrows the package: warnings must survive an accepted compile, not be dropped.
    let analysis_diagnostics = package.diagnostics.clone();
    let cli_plan = if let Some(inspect) = cli_inspector {
        let entry = select_entry_node(&package)?;
        let node = &package.nodes[&entry];
        inspect(&node.analysis, &node.path)?;
        if node.analysis.cli_program.is_some() {
            // The emitter owns argv parsing; do not substitute build-time defaults.
            CliPackagePlan::default()
        } else {
            plan_cli_package(&mut package, argumenta, cli_mode)?
        }
    } else {
        plan_cli_package(&mut package, argumenta, cli_mode)?
    };
    let library_resolver = package.library_resolver.clone();
    let mut library_cache = library_cache_for_preparation(config, seams, analysis_library_cache);
    let links = prepare_unit_links(
        &mut package,
        &qualify_config,
        consumer,
        loaded_links,
        &library_resolver,
        &mut library_cache,
        false,
    )?;
    let entry_id = select_entry_node(&package)?;
    let entry_path = package
        .nodes
        .get(&entry_id)
        .map(|node| node.path.clone())
        .ok_or_else(|| {
            vec![crate::package_diagnostic_error(
                "internal invariant: entry id is a program node",
            )]
        })?;
    // Lowering removes sibling nodes while merging their arenas. Capture package source paths
    // and any requested compile-time space-optimization plan inspections first.
    let source_paths = package
        .nodes
        .values()
        .map(|unit| unit.path.clone())
        .collect();
    let space_opt_inspections = if collect_space_opt {
        let mut modules: Vec<_> = package.nodes.values().collect();
        modules.sort_by(|left, right| left.path.cmp(&right.path));
        let mut collected = Vec::new();
        for unit in modules {
            let mut unit_inspections =
                radix_mir_lower::lower::space_opt_inspect::collect_unit_space_opt_inspections_with_options(
                    unit.analysis.application_view(),
                    &radix_mir_lower::lower::space_opt_inspect::SpaceOptInspectOptions {
                        plan_config: radix_mir_lower::lower::space_opt_inspect::HostPlanConfig::default(),
                        kernel_lowering: config.kernel_lowering,
                        air_lanes_as_host: false,
                        imported_space_methods: std::sync::Arc::default(),
                    },
                );
            unit_inspections.sort_by(|left, right| {
                left.owner_function
                    .cmp(&right.owner_function)
                    .then(left.span.start.cmp(&right.span.start))
                    .then(left.span.end.cmp(&right.span.end))
                    .then(left.reduction_hir_id.0.cmp(&right.reduction_hir_id.0))
            });
            collected.extend(unit_inspections);
        }
        collected
    } else {
        Vec::new()
    };
    let super::lower::PackageUnitOutput::Merged(mut lowered) =
        super::lower::lower_package_units_with_host_mir_cache(
            &mut package,
            &entry_id,
            &links,
            &library_resolver,
            &mut library_cache,
            &cli_plan,
            config.no_fuse,
            config.kernel_lowering,
            config.device_mode.infers_local_kernel_helpers(),
            false,
            host_mir_cache,
            config.wasm32_answer_roots,
        )?
    else {
        return Err(vec![crate::package_diagnostic_error(
            "internal invariant: expected merged package MIR",
        )]);
    };
    // Specialization can leave definition-based call edges. Boundary-ABI consumers need direct
    // function edges where the target is unique; canonicalize before validating the final shape,
    // without guessing among multiple instantiations of the same source definition.
    lowered = canonicalize_direct_definition_callees(lowered, &entry_path)?;
    validate_program(lowered.validated.program(), lowered.validated.validation()).map_err(
        |errors| {
            errors
                .into_iter()
                .map(|error| mir_validation_diag(&entry_path, error))
                .collect::<Vec<_>>()
        },
    )?;
    let mir_lowering_ns = elapsed_nanoseconds(mir_lowering_start.elapsed());
    timing.mir_lowering_ns = mir_lowering_ns;
    let runtime_requirements = collect_package_runtime_requirements(&lowered, &cli_plan);
    let device_config = device_config()?;
    let prepared = PreparedPackageMir {
        analysis_diagnostics,
        timing,
        device_mode: config.device_mode,
        entry_path: entry_path.clone(),
        source_paths,
        runtime_requirements,
        cli_exit_code: cli_plan.exit_code,
        native_help: cli_plan.native_help.clone(),
        device_inputs: device_config.inputs,
        device_selection: device_config.selection,
        device_declared: device_config.declared,
        _marker: std::marker::PhantomData,
    };
    run(&prepared, &lowered, &space_opt_inspections)
}

/// Inspect the entry's analyzed CLI before lowering, leaving argv parsing to the consumer.
/// The entry interner remains the anchor of the merged MIR; sibling identities are remapped
/// into it during linking. An inspection error stops before lowering or publication.
#[allow(dead_code)] // Only the optional S-expression emitter calls this helper.
pub(crate) fn with_inspected_cli_package_mir<R>(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    inspect: &dyn Fn(&radix_module::driver::AnalyzedModule, &Path) -> Result<(), Vec<Diagnostic>>,
    run: impl for<'a> FnOnce(&PreparedPackageMir<'a>, &LoweredMirUnit<'a>) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    with_prepared_package_mir_for_consumer(
        config,
        input,
        &[],
        CliPlanningMode::Parsed,
        PackageMirConsumer::Interpreted,
        seams,
        Some(inspect),
        None,
        run,
    )
}

/// Prepare an analyzed package for an external MIR emitter without merging its arenas.
/// Use the neutral analysis graph (and its retained library cache) so other requested tiers
/// can be encoded independently before this function consumes the graph.
///
/// # Errors
/// Returns source, link, lowering, or encoding diagnostics; no partial package is returned.
pub fn prepare_external_mir_package(
    mut package: AnalyzedProgram,
    config: &Config,
    mut library_cache: LibraryInterfaceCache,
) -> Result<super::ExternalMirPackage, Vec<Diagnostic>> {
    use super::lower::{PackageUnitOutput, lower_package_units_with_mode};
    if package.diagnostics.iter().any(Diagnostic::is_error) {
        return Err(package.diagnostics);
    }
    let diagnostics_start = package.diagnostics.len();
    let config = config
        .clone()
        .with_target(radix_module::codegen::Target::MirStepper);
    #[cfg(feature = "mir-clif")]
    crate::install_deferred_evaluator();
    crate::qualify::qualify_program(&mut package, &config)?;
    let mut diagnostics = package.diagnostics.split_off(diagnostics_start);
    let result = (|| -> Result<_, Vec<Diagnostic>> {
        let entry = select_entry_node(&package)?;
        // External emitters own CLI parsing and target-specific refusals. Keep
        // descriptor placeholders rather than the interpreter's checked defaults.
        let cli_plan = CliPackagePlan::default();
        let resolver = package.library_resolver.clone();
        let links = prepare_unit_links(
            &mut package,
            &config,
            PackageMirConsumer::Interpreted,
            None,
            &resolver,
            &mut library_cache,
            true,
        )?;
        let PackageUnitOutput::Portable(portable) = lower_package_units_with_mode(
            &mut package,
            &entry,
            &links,
            &resolver,
            &mut library_cache,
            &cli_plan,
            config.no_fuse,
            radix_mir_lower::lower::CANONICAL_KERNEL_LOWERING,
            radix_mir_lower::lower::CANONICAL_INFER_KERNEL_HELPERS,
            true,
        )?
        else {
            return Err(vec![crate::package_diagnostic_error(
                "internal invariant: expected portable package MIR",
            )]);
        };
        Ok(portable)
    })();
    match result {
        Ok(mut portable) => {
            portable.diagnostics = diagnostics;
            Ok(portable)
        }
        Err(errors) => {
            diagnostics.extend(errors);
            Err(diagnostics)
        }
    }
}

fn prepare_unit_links(
    package: &mut AnalyzedProgram,
    config: &Config,
    consumer: PackageMirConsumer,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
    library_resolver: &crate::library::LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    portable: bool,
) -> Result<PackageMirLinks, Vec<Diagnostic>> {
    let effective_links = loaded_links.or(package.carried_links.as_ref());
    let mut links = local_namespace_call_targets(
        package,
        consumer,
        library_resolver,
        library_cache,
        effective_links,
    )?;
    kernel_import_calls::check_kernel_import_calls(
        package,
        &links,
        library_resolver,
        library_cache,
    )?;
    if portable {
        air_specialize::plan_portable_package_instances(
            package,
            &mut links,
            config,
            library_resolver,
            library_cache,
        )?;
    } else {
        air_specialize::plan_package_instances(
            package,
            &mut links,
            config,
            library_resolver,
            library_cache,
        )?;
    }
    for unit in package.nodes.values_mut() {
        rewrite_unit_namespace_calls(
            unit,
            &links.calls,
            &links.data_member_targets,
            &links.namespaces,
            &links.method_targets,
        )?;
    }
    air_specialize::rewrite_package_instance_calls(package, &links.air_calls);
    air_specialize::prune_unused_numeric_host_templates(package, &links);

    Ok(links)
}

/// CLI planning at the carried-graph entry point.
pub(crate) enum CarriedCli<'a> {
    Check,
    Parsed(&'a [String]),
    #[cfg(feature = "mir-clif")]
    NativeProcess,
}

/// Prepare reconstructed FHIR analysis using envelope-local import links and the selected CLI mode.
/// The caller supplies coherent analyzed nodes and caller-path/binding-to-target-path links.
/// Does not reanalyze source or resolve an effective execution target through seams; the shared
/// pipeline still qualifies neutral analysis, links, lowers, and validates before `run`.
///
/// Check-only planning does not consume arguments; native process planning binds them in the emitted
/// binary instead. Device configuration is empty because no source manifest is consulted.
/// Library-cache construction still uses `seams`; `Some(loaded_links)` selects explicit local
/// linking rather than filesystem import discovery, even when the table is empty. The caller must
/// supply all required edges and target nodes: the linker skips absent entries rather than
/// recovering them from disk or diagnosing table completeness at this boundary. Library-cache
/// work and qualification may still read files; this is not a general no-I/O route.
///
/// # Errors
/// Returns preparation or callback diagnostics; no callback runs after a preparation failure.
pub(crate) fn with_prepared_package_mir_from_loaded<R>(
    config: &Config,
    package: AnalyzedProgram,
    loaded_links: &BTreeMap<PathBuf, BTreeMap<String, PathBuf>>,
    cli: CarriedCli<'_>,
    seams: &MirSeams,
    run: impl for<'a> FnOnce(&PreparedPackageMir<'a>, &LoweredMirUnit<'a>) -> Result<R, Vec<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    // Envelope paths need not exist on disk. Without a source manifest there is no device
    // request to project, so do not synthesize device inputs or consult ambient package files.
    let (cli_mode, argumenta) = match cli {
        CarriedCli::Check => (CliPlanningMode::Check, &[][..]),
        CarriedCli::Parsed(arguments) => (CliPlanningMode::Parsed, arguments),
        #[cfg(feature = "mir-clif")]
        CarriedCli::NativeProcess => (CliPlanningMode::NativeProcess, &[][..]),
    };
    prepare_package_mir(
        package,
        PackageMirPreparation {
            config,
            argumenta,
            cli_mode,
            consumer: PackageMirConsumer::Interpreted,
            cli_inspector: None,
            loaded_links: Some(loaded_links),
            analysis_library_cache: None,
            timing: super::MirPreparationTiming::default(),
            host_mir_cache: None,
            already_qualified: false,
            collect_space_opt: false,
        },
        seams,
        || Ok(DeviceManifestConfig::default()),
        run,
    )
}

/// Retain the recorded local import closure of nonempty test roots plus the named anchor.
/// Resolves the anchor by path before pruning and returns its `ModuleId`. Adding an anchor does
/// not add its own import closure unless it is already reachable from the roots. An empty root
/// list or missing anchor returns diagnostics; no filesystem scan or entry inference repairs it.
/// Only `package.nodes` is pruned: the recorded import graph, roots, and entry selection are left
/// intact. Their coherence and the membership of requested functions are caller obligations.
fn apply_test_link_scope(
    package: &mut AnalyzedProgram,
    scope: &TestPackageScope,
) -> Result<ModuleId, Vec<Diagnostic>> {
    if package.roots.is_empty() {
        return Err(vec![
            crate::package_diagnostic_error(
                "package MIR test link requires at least one test root",
            )
            .with_file(package.spec.entry.display().to_string()),
        ]);
    }
    let Some((anchor_id, _)) = package.node_by_path(&scope.remap_anchor) else {
        return Err(vec![
            crate::package_diagnostic_error(
                "package MIR test link remap anchor is not an analyzed program node",
            )
            .with_file(scope.remap_anchor.display().to_string()),
        ]);
    };
    let anchor_id = anchor_id.clone();
    let mut included = package.imports.local_closure(package.roots.iter());
    included.insert(anchor_id.clone());
    package.nodes.retain(|id, _| included.contains(id));
    if !package.nodes.contains_key(&anchor_id) {
        return Err(vec![
            crate::package_diagnostic_error(
                "package MIR test link lost its named remapping anchor",
            )
            .with_file(scope.remap_anchor.display().to_string()),
        ]);
    }
    Ok(anchor_id)
}

/// Allocate missing synthetic source identities for non-anchor top-level functions and struct
/// methods, including bodies not referenced by namespace calls. Existing link identities win;
/// anchor definitions keep their original IDs. `links.next_synthetic` must remain collision-free
/// and have room for these additions; this helper adds no overflow diagnostic of its own.
fn reserve_test_scope_sources(
    package: &AnalyzedProgram,
    anchor_path: &Path,
    links: &mut PackageMirLinks,
) {
    for unit in package.nodes.values() {
        if unit.path == anchor_path {
            continue;
        }
        let mut definitions = Vec::new();
        for item in &unit.analysis.hir.items {
            match &item.kind {
                HirItemKind::Function(_) => definitions.push(item.def_id),
                HirItemKind::Struct(strukt) => {
                    definitions.extend(strukt.methods.iter().map(|method| method.def_id));
                }
                _ => {}
            }
        }
        for source in definitions {
            if links.sources.contains_key(&(unit.path.clone(), source)) {
                continue;
            }
            let synthetic = DefId(links.next_synthetic);
            links.next_synthetic += 1;
            links.sources.insert((unit.path.clone(), source), synthetic);
        }
    }
}

/// Translate requested original `(path, DefId)` identities through the linker's source map.
/// A missing rewrite means the original identity is retained (normally an anchor definition).
/// Require exactly one MIR function per request: generic instances cannot be selected by source
/// identity alone. Empty requests produce an empty map; the first missing/ambiguous request stops
/// lookup with a diagnostic attributed to the supplied anchor path. Duplicate identical requests
/// overwrite the same map entry. This helper checks source equality, not path membership: requests
/// must already have been restricted to the retained analyzed graph.
fn linked_test_function_ids(
    lowered: &LoweredMirUnit<'_>,
    links: &PackageMirLinks,
    scope: &TestPackageScope,
    diagnostic_path: &Path,
) -> Result<TestFunctionIds, Vec<Diagnostic>> {
    let mut ids = HashMap::new();
    for (path, original) in &scope.functions {
        let source = links
            .sources
            .get(&(path.clone(), *original))
            .copied()
            .unwrap_or(*original);
        let matches = lowered
            .validated
            .program()
            .functions
            .iter()
            .filter(|function| function.source == Some(source))
            .map(|function| function.id)
            .collect::<Vec<_>>();
        match matches.as_slice() {
            [function_id] => {
                ids.insert((path.clone(), *original), *function_id);
            }
            [] => {
                return Err(vec![mir_diag(
                    diagnostic_path,
                    format!(
                        "package MIR test function `{}` def#{} has no linked MIR function",
                        path.display(),
                        original.0
                    ),
                )]);
            }
            _ => {
                return Err(vec![mir_diag(
                    diagnostic_path,
                    format!(
                        "package MIR test function `{}` def#{} has multiple linked MIR functions",
                        path.display(),
                        original.0
                    ),
                )]);
            }
        }
    }
    Ok(ids)
}

/// Prefer `package.entry` when it names an existing node marked as entry; otherwise require
/// exactly one marked node. A valid explicit selection is authoritative, even if other nodes
/// are marked. Returns zero/multiple-entry diagnostics against the package's configured entry
/// path rather than inferring an entry from roots or from a node's HIR body.
///
/// # Errors
/// Returns diagnostics when no valid explicit selection exists and marked entries are not unique.
pub(super) fn select_entry_node(package: &AnalyzedProgram) -> Result<ModuleId, Vec<Diagnostic>> {
    match package.entry.clone() {
        Some(id) if package.nodes.get(&id).is_some_and(|node| node.is_entry) => Ok(id),
        Some(_) | None => {
            let entries = package
                .nodes
                .iter()
                .filter(|(_, node)| node.is_entry)
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>();
            match entries.as_slice() {
                [id] => Ok(id.clone()),
                [] => Err(vec![
                    crate::package_diagnostic_error(
                        "package MIR run requires exactly one entry unit",
                    )
                    .with_file(package.spec.entry.display().to_string()),
                ]),
                _ => Err(vec![
                    crate::package_diagnostic_error("package MIR run found multiple entry units")
                        .with_file(package.spec.entry.display().to_string()),
                ]),
            }
        }
    }
}
