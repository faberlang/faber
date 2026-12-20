//! Opt-in v1 IR cache exact-hit, summary-skip (F2), lazy-reload (F6), and diagnostic-replay
//! (G4) driver for package `faber check` (`#604`).
//!
//! Runs strictly without spawning, probing, or requiring any external emitter plugin:
//!
//! - **Isolated subtree:** Stores generations under `<package_root>/target/faber/ir/v1/check/`
//!   so `faber check` and `faber build`/`emit --target wasm` never clobber each other's head
//!   pointer.
//! - **Opt-in & bypass:** Active only when `FABER_IR_CACHE` is truthy (`1`/`true`/`yes`/`on`) and
//!   neither `--no-ir-cache` nor `FABER_IR_CACHE_BYPASS` is set. Default `faber check`,
//!   standalone files, stdin, `--no-package`, `--lower`, `--air`, `--verify-hir`, `--device`,
//!   `--permissive`, and `faber library check` remain completely untouched and uncached.
//! - **Fail-closed safety:** Any missing, ineligible, corrupt, drifted, or policy-mismatched cache
//!   state drops the reader pin immediately and falls back to normal full checking. Error-bearing
//!   runs (including `--deny-warnings` promotions) and warning-bearing runs without a complete
//!   `DiagnosticReplayRecord` are never published.
//! - **Fail-open publication:** Cache encoding, budget, or I/O failures never fail a valid check.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix::module::locale::LocalePack;
use radix::program::analyze::{
    AnalyzedProgram, CapturedFrontendSkipPackage, FrontendSkipAttempt, IncrementalPackageNode,
    IncrementalPackageProgram, ModuleId,
};
use radix::program::discovery::PackageSpec;
use radix::program::ir_cache::{
    BlobPublishOutcome, CacheControlMode, CacheOpOutcome, CommandMode, DiagnosticCapPolicy,
    DiagnosticReplayRecord, EffectivePolicyFingerprint, ExactHitVerdict, FrontendSkipBaseline,
    GenerationStore, HirInitMode, InputCaptureContext, LazyReloadContext, LogicalModuleId,
    ManagedCache, ModeAndLintPolicy, ObservedImport, POLICY_FINGERPRINT_SCHEMA_VERSION,
    PackageInputFingerprint, PackageInstanceId, PackageLinkKind, PackageLinkRecord,
    PackageRouteKind, PayloadDigest, PayloadEncoding, PersistedProviderBinding, PinnedGeneration,
    PreflightAdmissionFacts, ProducerIdentity, ProviderCarriageMode, ReaderPackFingerprint,
    Sha256Hex, SourcePolicyInputs, StoreFaultPolicy, TargetPolicyInputs, TierLoweringPolicy,
    TierPolicy, TierProfile, V2HeadRoute, ValidatedModuleDocument, ValidatedPackagePublishInput,
    WASM_TARGET_NAME, WholePackageBuildOutcome, WholePackageReuseRequest, evaluate_exact_hit,
    load_diagnostic_replay_record, load_validated_package_metadata,
    publish_validated_package_with_diagnostic_replay, read_reusable_module_blob,
};
use radix::services::CheckCommand;

use super::emitter_package::{
    LocalProviderSelection, PackageHirLayout, collect_observed_hir_imports,
    collect_observed_imports_from_contract, omitted_spellings_for_analyzed_node,
    prepare_package_module_hir_with_layout, relative_package_source, select_local_provider_edges,
};
use super::emitter_plugin::{Capabilities, Tier, bundle};
use super::ir_cache_driver::{
    DEFAULT_PACKAGE_VERSION, TransportReuseSession, build_reuse_request, cache_store_root,
    capture_diagnostic_replay_record, compiled_features, ensure_publish_budget,
    observed_imports_from_fingerprint, open_baseline_metadata_for_route, package_identity,
    pre_prepare_inputs_match, prescan_library_imports, replay_diagnostic_list_for_skipped_units,
    replay_diagnostic_list_from_pinned, resolve_norma_identity,
};
use super::phase_counts;
use faber_cli::package::{self, CheckTargetRefusalStep, KernelPolicy};

/// Resolve whether this `faber check` invocation should enter the opt-in IR cache seam.
///
/// Consumes the dispatch-resolved `cache_mode` and returns `None` when disabled or when the
/// invocation uses an excluded mode (single file, stdin, `--no-package`, `--lower`, `--air`,
/// `--verify-hir`, `--device`, `--permissive`).
pub(super) fn check_cache_mode(
    cache_mode: Option<CacheControlMode>,
    package_shaped: bool,
    args: &crate::cli::CheckArgs,
    stdin_input: bool,
) -> Option<CacheControlMode> {
    let mode = cache_mode?;
    if !package_shaped
        || args.routing.no_package
        || stdin_input
        || args.input.len() != 1
        || args.lower
        || args.air
        || args.verify_hir
        || args.device.is_some()
        || args.permissive
    {
        return None;
    }
    Some(mode)
}

/// Execute package `faber check` through the opt-in IR cache seam.
///
/// Returns `true` when this handler fully executed and rendered the check (including exiting on
/// fatal errors). Returns `false` if the input is ineligible (for example test-only manifestless
/// files or explicit standalone file inputs) so the caller falls through to standard uncached
/// `cmd_check_package_with_routing`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_cmd_check_package_cached(
    cache_mode: CacheControlMode,
    command: &CheckCommand,
    complexity_budget: Option<u32>,
    kernel_complexity_budget: Option<u32>,
    check_target: Option<Target>,
    refusal_step: Option<CheckTargetRefusalStep>,
    kernel: KernelPolicy,
) -> bool {
    let input_path = package::absolutize_path(Path::new(&command.input[0]));
    if package::manifestless_file_is_test_only(&input_path) {
        return false;
    }
    let Ok(spec) = package::discover_package(&input_path) else {
        return false;
    };
    if spec.explicit_file_input {
        return false;
    }

    let routing = package::resolve_check_routing(&input_path, false, check_target, false);
    let refusal_target = routing
        .refusal_target
        .filter(|target| target.as_str() != "ts");
    if let Some(target) = refusal_target
        && !package::target_gate::target_compiled_in(target)
    {
        package::target_gate::exit_target_not_in_this_build(target);
    }
    let (config, locale_pack) = package::resolve_check_config(
        command,
        &input_path,
        false,
        &routing,
        complexity_budget,
        kernel_complexity_budget,
        kernel,
    );

    phase_counts::begin_from_env("check", config.target.as_str());
    phase_counts::set_package_mode(true);
    phase_counts::set_ir_cache_enabled(true);

    if cache_mode == CacheControlMode::Bypass {
        phase_counts::record_ir_cache_miss("bypassed");
        let diagnostics = phase_counts::measure_preflight(|| {
            radix::program::analyze::check_package(
                &config,
                &input_path,
                &package::faber_analysis_seams(),
            )
        });
        let diagnostics = postprocess_check_diagnostics(diagnostics, &config);
        finish_check(
            &diagnostics,
            command,
            &input_path,
            locale_pack.as_ref(),
            refusal_target,
            refusal_step,
            kernel,
        );
        return true;
    }

    let store_root = cache_store_root(&spec.package_root);
    let head_route = V2HeadRoute::check();
    let caps = synthetic_check_capabilities();
    let reuse_request = build_check_reuse_request(&caps, &config);

    // 1. Pre-analysis exact hit (0 module analyses, 0 HIR blob reads).
    if let Some(hit_diagnostics) = try_exact_check_hit(
        &store_root,
        &head_route,
        &spec,
        &config,
        locale_pack.as_ref(),
        &reuse_request,
    ) {
        phase_counts::record_ir_cache_hit();
        finish_check(
            &hit_diagnostics,
            command,
            &input_path,
            locale_pack.as_ref(),
            refusal_target,
            refusal_step,
            kernel,
        );
        return true;
    }

    // 2. Summary-backed frontend skip (F2) + demand-driven lazy reload (F6).
    match try_frontend_skip_check(
        &store_root,
        &head_route,
        &spec,
        &input_path,
        &config,
        locale_pack.as_ref(),
        &caps,
    ) {
        CheckSkipOutcome::Hit(hit) => {
            let diagnostics = hit.diagnostics.clone();
            let verdict = package::render_check_diagnostics(
                &diagnostics,
                command,
                &input_path,
                locale_pack.as_ref(),
            );
            if verdict.fatal_errors == 0 && cache_mode.allows_write() {
                publish_check_incremental(
                    &store_root,
                    &head_route,
                    &hit,
                    &config,
                    &caps,
                    &reuse_request,
                );
            }
            drop(hit);
            complete_after_verdict(
                verdict,
                command,
                &input_path,
                locale_pack.as_ref(),
                refusal_target,
                refusal_step,
                kernel,
            );
            return true;
        }
        CheckSkipOutcome::Errors(raw_diagnostics) => {
            let diagnostics = postprocess_check_diagnostics(raw_diagnostics, &config);
            finish_check(
                &diagnostics,
                command,
                &input_path,
                locale_pack.as_ref(),
                refusal_target,
                refusal_step,
                kernel,
            );
            return true;
        }
        CheckSkipOutcome::Fallback => {}
    }

    // 3. Full cold analysis (with pre-prepare snapshot & fail-open publication).
    let pre_snapshot = snapshot_check_pre_prepare(&spec, &config, &caps);
    let package_id = package_identity(&spec).ok().map(|(id, _, _, _)| id);
    let analysis_result = phase_counts::measure_preflight(|| {
        if let Some(pkg_id) = package_id.as_ref() {
            radix::program::analyze::analyze_package_capturing_frontend_skip(
                &config,
                &input_path,
                &package::faber_analysis_seams(),
                pkg_id,
            )
        } else {
            radix::program::analyze::analyze_package_retaining_library_cache(
                &config,
                &input_path,
                &package::faber_analysis_seams(),
            )
            .map(|(program, cache)| (program, cache, None))
        }
    });

    match analysis_result {
        Ok((mut analyzed, _lib_cache, captured_skip)) => {
            analyzed.diagnostics = postprocess_check_diagnostics(analyzed.diagnostics, &config);
            let error_count = analyzed.diagnostics.iter().filter(|d| d.is_error()).count();
            let warning_count = analyzed
                .diagnostics
                .iter()
                .filter(|d| !d.is_error())
                .count();
            let verdict = package::render_check_diagnostics(
                &analyzed.diagnostics,
                command,
                &input_path,
                locale_pack.as_ref(),
            );
            if verdict.fatal_errors == 0 && error_count == 0 && cache_mode.allows_write() {
                let root = &analyzed.spec.package_root;
                let replay = if warning_count > 0 {
                    capture_diagnostic_replay_record(&analyzed, &config, |path| {
                        relative_package_source(root, path)
                    })
                } else {
                    None
                };
                if warning_count == 0 || replay.is_some() {
                    if let Err(_reason) = publish_check_cold(
                        &store_root,
                        &head_route,
                        &analyzed,
                        &config,
                        &caps,
                        &reuse_request,
                        pre_snapshot.as_ref(),
                        captured_skip,
                        replay,
                        error_count,
                        warning_count,
                    ) {
                        // Fail-open publication: cache errors never fail a valid check.
                    }
                }
            }
            complete_after_verdict(
                verdict,
                command,
                &input_path,
                locale_pack.as_ref(),
                refusal_target,
                refusal_step,
                kernel,
            );
        }
        Err(raw_diagnostics) => {
            let diagnostics = postprocess_check_diagnostics(raw_diagnostics, &config);
            finish_check(
                &diagnostics,
                command,
                &input_path,
                locale_pack.as_ref(),
                refusal_target,
                refusal_step,
                kernel,
            );
        }
    }
    true
}

/// Resolve whether package `faber run` should enter the opt-in IR cache preflight seam.
///
/// Consumes the dispatch-resolved `cache_mode` and returns `None` when disabled or when the
/// invocation is ineligible (`--no-package`, zip archive, external emitter target, cluster
/// placement, run stats, shuffle seed, test-only file, or standalone explicit file input).
#[cfg(feature = "run")]
pub(super) fn run_cache_mode(
    cache_mode: Option<CacheControlMode>,
    args: &crate::cli::RunArgs,
    input_path: &Path,
) -> Option<CacheControlMode> {
    let mode = cache_mode?;
    if args.routing.no_package
        || args.cluster.is_some()
        || args.requests_run_stats()
        || args.shuffle_seed.is_some()
        || matches!(
            args.target,
            Some(
                crate::cli::RunTarget::Go
                    | crate::cli::RunTarget::Swift
                    | crate::cli::RunTarget::Python
                    | crate::cli::RunTarget::Interpreter
            )
        )
        || input_path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|ext| ext == "zip")
        || package::manifestless_file_is_test_only(input_path)
    {
        return None;
    }
    let spec = package::discover_package(input_path).ok()?;
    if spec.explicit_file_input {
        return None;
    }
    Some(mode)
}

/// Run package diagnostic preflight for `faber run` through `<pkg>/target/faber/ir/v1/check/`
/// (exact hit, summary-skip + lazy reload, or cold analysis + fail-open publish).
///
/// Returns `None` when the input is ineligible (manifestless test-only file, explicit standalone
/// file, or discovery failure) so the caller falls back cleanly to uncached `check_package`.
#[cfg(feature = "run")]
pub(super) fn try_run_package_preflight_cached(
    cache_mode: CacheControlMode,
    input_path: &Path,
    config: &radix::Config,
    locale_pack: Option<&LocalePack>,
) -> Option<Vec<Diagnostic>> {
    if package::manifestless_file_is_test_only(input_path) {
        return None;
    }
    let spec = package::discover_package(input_path).ok()?;
    if spec.explicit_file_input {
        return None;
    }
    if cache_mode == CacheControlMode::Bypass {
        phase_counts::record_ir_cache_miss("bypassed");
        let diagnostics = phase_counts::measure_preflight(|| {
            radix::program::analyze::check_package(
                config,
                input_path,
                &package::faber_analysis_seams(),
            )
        });
        return Some(postprocess_check_diagnostics(diagnostics, config));
    }
    let store_root = cache_store_root(&spec.package_root);
    let head_route = V2HeadRoute::run();
    let caps = synthetic_check_capabilities();
    let reuse_request = build_check_reuse_request(&caps, config);

    if let Some(hit_diagnostics) = try_exact_check_hit(
        &store_root,
        &head_route,
        &spec,
        config,
        locale_pack,
        &reuse_request,
    ) {
        phase_counts::record_ir_cache_hit();
        return Some(hit_diagnostics);
    }

    match try_frontend_skip_check(
        &store_root,
        &head_route,
        &spec,
        input_path,
        config,
        locale_pack,
        &caps,
    ) {
        CheckSkipOutcome::Hit(hit) => {
            let diagnostics = hit.diagnostics.clone();
            let has_errors = diagnostics.iter().any(Diagnostic::is_error);
            if !has_errors && cache_mode.allows_write() {
                publish_check_incremental(
                    &store_root,
                    &head_route,
                    &hit,
                    config,
                    &caps,
                    &reuse_request,
                );
            }
            drop(hit);
            return Some(diagnostics);
        }
        CheckSkipOutcome::Errors(raw_diagnostics) => {
            return Some(postprocess_check_diagnostics(raw_diagnostics, config));
        }
        CheckSkipOutcome::Fallback => {}
    }

    let pre_snapshot = snapshot_check_pre_prepare(&spec, config, &caps);
    let package_id = package_identity(&spec).ok().map(|(id, _, _, _)| id);
    let analysis_result = phase_counts::measure_preflight(|| {
        if let Some(pkg_id) = package_id.as_ref() {
            radix::program::analyze::analyze_package_capturing_frontend_skip(
                config,
                input_path,
                &package::faber_analysis_seams(),
                pkg_id,
            )
        } else {
            radix::program::analyze::analyze_package_retaining_library_cache(
                config,
                input_path,
                &package::faber_analysis_seams(),
            )
            .map(|(program, cache)| (program, cache, None))
        }
    });

    match analysis_result {
        Ok((mut analyzed, _lib_cache, captured_skip)) => {
            analyzed.diagnostics = postprocess_check_diagnostics(analyzed.diagnostics, config);
            let error_count = analyzed.diagnostics.iter().filter(|d| d.is_error()).count();
            let warning_count = analyzed
                .diagnostics
                .iter()
                .filter(|d| !d.is_error())
                .count();
            if error_count == 0 && cache_mode.allows_write() {
                let root = &analyzed.spec.package_root;
                let replay = if warning_count > 0 {
                    capture_diagnostic_replay_record(&analyzed, config, |path| {
                        relative_package_source(root, path)
                    })
                } else {
                    None
                };
                if warning_count == 0 || replay.is_some() {
                    if let Err(_reason) = publish_check_cold(
                        &store_root,
                        &head_route,
                        &analyzed,
                        config,
                        &caps,
                        &reuse_request,
                        pre_snapshot.as_ref(),
                        captured_skip,
                        replay,
                        error_count,
                        warning_count,
                    ) {
                        // Fail-open publication: cache errors never fail a valid preflight.
                    }
                }
            }
            Some(analyzed.diagnostics)
        }
        Err(raw_diagnostics) => Some(postprocess_check_diagnostics(raw_diagnostics, config)),
    }
}

pub(super) fn postprocess_check_diagnostics(
    mut diagnostics: Vec<Diagnostic>,
    config: &radix::Config,
) -> Vec<Diagnostic> {
    diagnostics = radix::services::normalize_locale002_notes(diagnostics);
    diagnostics = faber_cli::postprocess::drop_declared_locale002_notes(diagnostics);
    radix::program::analyze::apply_remaining_diagnostic_policy(
        &mut diagnostics,
        &config.diagnostic_policy,
    );
    diagnostics
}

fn finish_check(
    diagnostics: &[Diagnostic],
    command: &CheckCommand,
    input_path: &Path,
    locale_pack: Option<&LocalePack>,
    refusal_target: Option<Target>,
    refusal_step: Option<CheckTargetRefusalStep>,
    kernel: KernelPolicy,
) {
    let verdict = package::render_check_diagnostics(diagnostics, command, input_path, locale_pack);
    complete_after_verdict(
        verdict,
        command,
        input_path,
        locale_pack,
        refusal_target,
        refusal_step,
        kernel,
    );
}

fn complete_after_verdict(
    verdict: package::CheckVerdict,
    command: &CheckCommand,
    input_path: &Path,
    locale_pack: Option<&LocalePack>,
    refusal_target: Option<Target>,
    refusal_step: Option<CheckTargetRefusalStep>,
    kernel: KernelPolicy,
) {
    if verdict.fatal_errors == 0 {
        let status = phase_counts::finish_if_active(0);
        if status != 0 {
            std::process::exit(status);
        }
        if let (Some(target), Some(step)) = (refusal_target, refusal_step) {
            step(target, command, input_path, locale_pack, kernel);
        }
        eprintln!("ok: {}", input_path.display());
    } else {
        let status = faber_cli::exit_status::status_for_compile_failure(&verdict.fatal_diagnostics);
        let status = phase_counts::finish_if_active(status);
        std::process::exit(status);
    }
}

pub(super) fn synthetic_check_capabilities() -> Capabilities {
    Capabilities {
        protocol_version: 1,
        target: WASM_TARGET_NAME.to_owned(),
        description: "synthetic check IR cache capabilities".to_owned(),
        output_extension: String::new(),
        library_output_extension: None,
        distinct_build_verb: false,
        supports_build: true,
        supports_emit_library: false,
        supports_package: true,
        supports_run: false,
        standalone_air: false,
        kir_target: None,
        input_tiers: vec![super::emitter_plugin::TierRequest::legacy(
            Tier::Hir,
            radix_hir_fhir::SCHEMA_VERSION,
        )],
        cache_section: None,
        mir_options: None,
        package_files_v1: true,
        package_compact_hir: false,
        package_bfab_versions: Vec::new(),
        package_omit_local_providers: true,
        package_module_digests: false,
        host_float_widen: false,
        supports_rational: true,
        test_emission: None,
    }
}

pub(super) fn build_check_reuse_request(
    caps: &Capabilities,
    config: &radix::Config,
) -> WholePackageReuseRequest {
    let mut request =
        build_reuse_request(true, WASM_TARGET_NAME, PackageRouteKind::Emit, true, caps);
    request
        .capabilities
        .extra_facts
        .insert("route_kind".to_owned(), "check".to_owned());
    request
        .capabilities
        .extra_facts
        .insert("check_target".to_owned(), config.target.as_str().to_owned());
    request.capabilities.extra_facts.insert(
        "target_explicit".to_owned(),
        config.target_explicit.to_string(),
    );
    request.capabilities.plugin_compatibility = Some("faber-check-ir-cache@v1".to_owned());
    request
}

pub(super) fn build_check_effective_policy(
    caps: &Capabilities,
    config: &radix::Config,
) -> Result<EffectivePolicyFingerprint, String> {
    let (locale_name, owned_default_pack);
    let reader_pack = match config.locale_pack.as_ref() {
        Some(pack) => {
            locale_name = pack.metadata.id.as_str();
            pack
        }
        None if config.locale_pack_explicit => {
            return Err("explicit pack-free reader locale is not cacheable".to_owned());
        }
        None => {
            locale_name = package::DEFAULT_CODE_LOCALE;
            owned_default_pack = package::embedded_conversion_locale_pack(locale_name)
                .map_err(|diag| format!("cannot load default locale pack: {}", diag.message))?;
            &owned_default_pack
        }
    };
    let reader = ReaderPackFingerprint::from_pack(
        locale_name,
        reader_pack,
        config.locale_pack_explicit,
        config.identity_library_member_surfaces,
    )
    .map_err(|err| err.to_string())?;

    let build_identity = option_env!("FABER_BUILD_COMMIT")
        .map(str::trim)
        .filter(|sha| !sha.is_empty())
        .map(|sha| format!("git:{sha}"));

    let mode = ModeAndLintPolicy {
        command_mode: CommandMode::Check,
        is_test_section: false,
        self_test_import: None,
        deny_warnings: false,
        deny_deprecated: false,
        rules: Vec::new(),
        cap: DiagnosticCapPolicy::None,
        complexity_budget: config.complexity_budget,
        kernel_complexity_budget: config.kernel_complexity_budget,
        header_comment_budget: config.header_comment_budget,
        lint_annotation_bindings: BTreeMap::new(),
    }
    .with_driver_diagnostic_policy(&config.diagnostic_policy);

    let mut extra_lowering_switches = BTreeMap::new();
    extra_lowering_switches.insert("route_kind".to_owned(), "check".to_owned());
    extra_lowering_switches.insert("check_target".to_owned(), config.target.as_str().to_owned());
    extra_lowering_switches.insert(
        "target_explicit".to_owned(),
        config.target_explicit.to_string(),
    );
    extra_lowering_switches.insert("package_compact_hir".to_owned(), "false".to_owned());

    let profile = TierProfile {
        schema_version: radix_hir_fhir::SCHEMA_VERSION,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        policy: TierPolicy::Hir {
            host_float_widen: caps.host_float_widen,
            init_mode: HirInitMode::Eager,
        },
    };
    let wire_shape_digest = Sha256Hex::of_bytes(
        format!(
            "hir-fhir-schema-v{}:shape={:016x}:check",
            radix_hir_fhir::SCHEMA_VERSION,
            radix_hir_fhir::wire_shape_hash(),
        )
        .as_bytes(),
    );
    let tier_lowering = TierLoweringPolicy {
        profile,
        wire_shape_digest,
        omit_mir_edge_guard: false,
        deny_kernel_tiers: config.deny_kernel_tiers,
        deterministic_kernels: config.deterministic_kernels,
        providers_none: config.providers_none,
        no_fuse: config.no_fuse,
        preserve_imported_param_access_markers: config.preserve_imported_param_access_markers,
        allow_bodyless_functions: config.allow_bodyless_functions,
        cross_module_numeric_specialize: format!("{:?}", config.cross_module_numeric_specialize),
        device_mode: format!("{:?}", config.device_mode),
        kernel_lowering: format!("{:?}", config.kernel_lowering),
        stream_chunk_bytes: config.stream_chunk_bytes.map(std::num::NonZeroU64::get),
        extra_lowering_switches,
    };

    let mut target_knobs = BTreeMap::new();
    target_knobs.insert("check_target".to_owned(), config.target.as_str().to_owned());
    target_knobs.insert(
        "target_explicit".to_owned(),
        config.target_explicit.to_string(),
    );
    let target_policy = TargetPolicyInputs {
        target_identity: WASM_TARGET_NAME.to_owned(),
        target_explicit: config.target_explicit,
        plugin_compatibility: Some("faber-check-ir-cache@v1".to_owned()),
        target_knobs,
        function_bindings: BTreeMap::new(),
        type_bindings: BTreeMap::new(),
        annotation_bindings: BTreeMap::new(),
        target_bindings_explicit: false,
    };

    Ok(EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: env!("CARGO_PKG_VERSION").to_owned(),
            build_identity,
            features: compiled_features(),
        },
        reader,
        source: SourcePolicyInputs {
            edition: config.edition.name().to_owned(),
            edition_explicit: config.edition_explicit,
            frontmatter: BTreeMap::new(),
        },
        mode,
        embedded_inputs: BTreeMap::new(),
        tier_lowering,
        target: target_policy,
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    })
}

fn lower_replayed_spans_to_body_coords(diagnostics: &mut [Diagnostic], package_root: &Path) {
    let mut offsets: BTreeMap<String, Option<u32>> = BTreeMap::new();
    for diag in diagnostics.iter_mut() {
        let Some(span) = diag.span else {
            continue;
        };
        let offset = *offsets.entry(diag.file.clone()).or_insert_with(|| {
            let path = Path::new(&diag.file);
            let full_path = if path.is_absolute() {
                path.to_path_buf()
            } else {
                package_root.join(path)
            };
            let source_text = std::fs::read_to_string(&full_path).ok()?;
            radix::module::driver::peel_raw_source(&diag.file, &source_text)
                .ok()
                .map(|peeled| peeled.body_byte_offset)
        });
        if let Some(body_offset) = offset
            && body_offset > 0
            && span.start >= body_offset
            && span.end >= body_offset
        {
            diag.span = Some(radix::module::diagnostics::Span::new(
                span.start - body_offset,
                span.end - body_offset,
            ));
        }
    }
}

fn try_exact_check_hit(
    store_root: &Path,
    head_route: &V2HeadRoute,
    spec: &PackageSpec,
    config: &radix::Config,
    locale_pack: Option<&LocalePack>,
    reuse_request: &WholePackageReuseRequest,
) -> Option<Vec<Diagnostic>> {
    let (package_id, _, _, _) = package_identity(spec).ok()?;
    let resolver = package::library_resolver_for_package(config, &spec.package_root).ok()?;
    let norma_identity = resolve_norma_identity(&resolver).ok()?;
    let caps = synthetic_check_capabilities();
    let live_policy = match build_check_effective_policy(&caps, config) {
        Ok(policy) => policy,
        Err(reason) => {
            phase_counts::record_ir_cache_miss(reason);
            return None;
        }
    };

    let store = GenerationStore::for_v2_route(store_root.to_path_buf(), head_route.clone());
    let managed = ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        faber_cli::package::ir_cache_control::resolve_storage_budget_from_env(),
        StoreFaultPolicy::FailOpen,
    );
    let pinned = match managed.open_pinned_generation_metadata() {
        Ok(CacheOpOutcome::Completed(Some(pinned))) => pinned,
        Ok(CacheOpOutcome::Completed(None)) => {
            phase_counts::record_ir_cache_miss("no cached generation");
            return None;
        }
        Ok(CacheOpOutcome::Degraded(reason)) => {
            phase_counts::record_ir_cache_miss(reason.to_string());
            return None;
        }
        Err(error) => {
            phase_counts::record_ir_cache_miss(error.to_string());
            return None;
        }
    };

    let metadata = match load_validated_package_metadata(&pinned) {
        Ok(metadata) => metadata,
        Err(reason) => {
            drop(pinned);
            phase_counts::record_ir_cache_miss(reason.to_string());
            return None;
        }
    };
    let observed_imports = observed_imports_from_fingerprint(
        &spec.package_root,
        &metadata.admission_record.input_fingerprint,
    );
    let capture_ctx = InputCaptureContext {
        package: &package_id,
        spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };

    match evaluate_exact_hit(
        reuse_request,
        &capture_ctx,
        &live_policy,
        &metadata.admission_record.exact_key,
        &metadata.admission_record.input_fingerprint,
        &metadata.generation_id,
    ) {
        ExactHitVerdict::EligibleForPayloadVerification { .. } => {}
        ExactHitVerdict::Miss(reasons) => {
            drop(pinned);
            let reason = reasons
                .first()
                .map_or_else(|| "exact hit mismatch".to_owned(), ToString::to_string);
            phase_counts::record_ir_cache_miss(reason);
            return None;
        }
    }

    let mut replayed = match replay_diagnostic_list_from_pinned(
        &pinned,
        &metadata.admission_record,
        &spec.package_root,
        config,
        locale_pack,
        true,
    ) {
        Ok(Some((diagnostics, _has_errors))) => diagnostics,
        Ok(None) => Vec::new(),
        Err(reason) => {
            drop(pinned);
            phase_counts::record_ir_cache_miss(reason);
            return None;
        }
    };
    lower_replayed_spans_to_body_coords(&mut replayed, &spec.package_root);
    drop(pinned);
    Some(replayed)
}

struct CheckSkipHit {
    pinned: PinnedGeneration,
    incremental: IncrementalPackageProgram,
    package_name: String,
    package_version: String,
    package_kind: Option<String>,
    config: radix::Config,
    policy_digest: Sha256Hex,
    diagnostics: Vec<Diagnostic>,
    updated_replay: Option<DiagnosticReplayRecord>,
}

enum CheckSkipOutcome {
    Hit(Box<CheckSkipHit>),
    Errors(Vec<Diagnostic>),
    Fallback,
}

fn try_frontend_skip_check(
    store_root: &Path,
    head_route: &V2HeadRoute,
    spec: &PackageSpec,
    input_path: &Path,
    config: &radix::Config,
    locale_pack: Option<&LocalePack>,
    caps: &Capabilities,
) -> CheckSkipOutcome {
    let Ok((package_id, package_name, package_kind, _edition)) = package_identity(spec) else {
        return CheckSkipOutcome::Fallback;
    };
    let Ok(resolver) = package::library_resolver_for_package(config, &spec.package_root) else {
        return CheckSkipOutcome::Fallback;
    };
    let Ok(norma_identity) = resolve_norma_identity(&resolver) else {
        return CheckSkipOutcome::Fallback;
    };
    let Ok(live_policy) = build_check_effective_policy(caps, config) else {
        return CheckSkipOutcome::Fallback;
    };
    let Ok(policy_digest) = live_policy.compute_digest() else {
        return CheckSkipOutcome::Fallback;
    };
    let Some(baseline_meta) = open_baseline_metadata_for_route(
        store_root,
        head_route.clone(),
        &package_id,
        PackageRouteKind::Emit,
        &policy_digest,
        caps.supports_rational,
        true,
    ) else {
        phase_counts::record_ir_cache_frontend_skip_fallback("no compatible baseline generation");
        return CheckSkipOutcome::Fallback;
    };
    let record = &baseline_meta.admission_record;
    let baseline_replay = match load_diagnostic_replay_record(&baseline_meta.pinned, record) {
        Ok(replay) => replay,
        Err(reason) => {
            drop(baseline_meta);
            phase_counts::record_ir_cache_frontend_skip_fallback(reason.to_string());
            return CheckSkipOutcome::Fallback;
        }
    };
    let baseline_replay_verified = baseline_replay.is_some();
    let baseline = match FrontendSkipBaseline::from_pinned_record_with_replay(
        &baseline_meta.pinned,
        &record.input_fingerprint,
        &policy_digest,
        PayloadEncoding::Text,
        radix_hir_fhir::SCHEMA_VERSION,
        radix_hir_fhir::wire_shape_hash(),
        caps.host_float_widen,
        caps.supports_rational,
        record.admission.warning_free,
        baseline_replay_verified,
        record.admission.hir_validated,
        record.admission.rational_checked,
        record.admission.rational_supported,
        &record.manifest_metadata.modules,
        record.frontend_skip_library_facts.as_ref(),
    ) {
        Ok(baseline) => baseline,
        Err(reason) => {
            drop(baseline_meta);
            phase_counts::record_ir_cache_frontend_skip_fallback(reason.to_string());
            return CheckSkipOutcome::Fallback;
        }
    };

    let lazy_reload_ctx = LazyReloadContext {
        pinned: &baseline_meta.pinned,
        admission_record: &baseline_meta.admission_record,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Emit,
    };
    let (attempt_res, observed) = radix::program::analyze::phase_counts::measure(|| {
        radix::program::analyze::analyze_package_with_frontend_skip_and_lazy_reload(
            config,
            input_path,
            &package::faber_analysis_seams(),
            &package_id,
            &baseline,
            norma_identity,
            Some(&lazy_reload_ctx),
        )
    });
    let attempt = match attempt_res {
        Ok(attempt) => attempt,
        Err(diagnostics) => {
            phase_counts::absorb_preflight(observed);
            drop(baseline_meta);
            return CheckSkipOutcome::Errors(diagnostics);
        }
    };
    let incremental = match attempt {
        FrontendSkipAttempt::Incremental(program) => {
            phase_counts::absorb_preflight(observed);
            *program
        }
        FrontendSkipAttempt::Fallback { reason } => {
            phase_counts::absorb_lazy_reload_metrics(observed);
            phase_counts::record_ir_cache_frontend_skip_fallback(reason.to_string());
            drop(baseline_meta);
            return CheckSkipOutcome::Fallback;
        }
    };

    let (mut replayed_diagnostics, updated_replay) = match replay_diagnostic_list_for_skipped_units(
        baseline_replay.as_ref(),
        &incremental,
        config,
        locale_pack,
    ) {
        Ok(pair) => pair,
        Err(reason) => {
            phase_counts::record_ir_cache_frontend_skip_fallback(reason);
            drop(baseline_meta);
            return CheckSkipOutcome::Fallback;
        }
    };
    lower_replayed_spans_to_body_coords(&mut replayed_diagnostics, &spec.package_root);

    let package_version = if spec.manifest_backed {
        package::read_manifest(&spec.package_root.join("faber.toml")).map_or_else(
            |_| DEFAULT_PACKAGE_VERSION.to_owned(),
            |m| m.package.version,
        )
    } else {
        DEFAULT_PACKAGE_VERSION.to_owned()
    };

    CheckSkipOutcome::Hit(Box::new(CheckSkipHit {
        pinned: baseline_meta.pinned,
        incremental,
        package_name,
        package_version,
        package_kind,
        config: config.clone(),
        policy_digest,
        diagnostics: replayed_diagnostics,
        updated_replay,
    }))
}

struct CheckPrePrepareSnapshot {
    pre_input: PackageInputFingerprint,
    initial_policy: EffectivePolicyFingerprint,
}

fn snapshot_check_pre_prepare(
    spec: &PackageSpec,
    config: &radix::Config,
    caps: &Capabilities,
) -> Option<CheckPrePrepareSnapshot> {
    let (package_id, _, _, _) = package_identity(spec).ok()?;
    let resolver = package::library_resolver_for_package(config, &spec.package_root).ok()?;
    let norma_identity = resolve_norma_identity(&resolver).ok()?;
    let initial_policy = build_check_effective_policy(caps, config).ok()?;
    let base_ctx = InputCaptureContext {
        package: &package_id,
        spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: norma_identity.clone(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &[],
    };
    let base_input = PackageInputFingerprint::capture(&base_ctx).ok()?;
    let pre_observed = prescan_library_imports(spec, &base_input, &resolver).ok()?;
    let pre_input = if pre_observed.is_empty() {
        base_input
    } else {
        let capture_ctx = InputCaptureContext {
            package: &package_id,
            spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity,
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &pre_observed,
        };
        PackageInputFingerprint::capture(&capture_ctx).ok()?
    };
    Some(CheckPrePrepareSnapshot {
        pre_input,
        initial_policy,
    })
}

pub(super) fn persisted_providers_for_bindings(
    bindings: &[radix::program::LibraryImportBinding],
) -> Vec<PersistedProviderBinding> {
    bindings
        .iter()
        .map(|binding| PersistedProviderBinding {
            binding: binding.binding.clone(),
            selective: binding.selective,
            provider: binding.module.package.clone(),
            module: binding.module.module_path.clone(),
            visibility: match binding.visibility {
                radix::module::syntax::Visibility::Private => "private".to_owned(),
                radix::module::syntax::Visibility::Public => "public".to_owned(),
            },
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn publish_check_cold(
    store_root: &Path,
    head_route: &V2HeadRoute,
    package: &AnalyzedProgram,
    config: &radix::Config,
    caps: &Capabilities,
    reuse_request: &WholePackageReuseRequest,
    pre_snapshot: Option<&CheckPrePrepareSnapshot>,
    mut captured_skip: Option<CapturedFrontendSkipPackage>,
    diagnostic_replay: Option<DiagnosticReplayRecord>,
    error_count: usize,
    warning_count: usize,
) -> Result<(), String> {
    let pre = pre_snapshot.ok_or_else(|| "missing pre-prepare snapshot".to_owned())?;
    if error_count > 0 || (warning_count > 0 && diagnostic_replay.is_none()) {
        return Err("ineligible check outcome".to_owned());
    }
    let root = &package.spec.package_root;
    let relative =
        |path: &Path| relative_package_source(root, path).map_err(|failure| failure.message);
    let (package_id, package_name, package_kind, _edition) = package_identity(&package.spec)?;
    let current_policy = build_check_effective_policy(caps, config)?;
    if current_policy != pre.initial_policy {
        return Err("policy drifted during check".to_owned());
    }
    let policy_digest = current_policy
        .compute_digest()
        .map_err(|err| err.to_string())?;
    let mut reuse_session = TransportReuseSession::new_with_baseline(
        None,
        policy_digest,
        PayloadEncoding::Text,
        radix_hir_fhir::SCHEMA_VERSION,
        caps.host_float_widen,
        caps.supports_rational,
    );
    let local_selection: LocalProviderSelection =
        select_local_provider_edges(package).map_err(|failure| failure.message)?;
    let warning_free = error_count == 0 && warning_count == 0;

    let replay_verified = error_count == 0 && (warning_free || diagnostic_replay.is_some());

    let mut validated_modules = Vec::with_capacity(package.nodes.len());
    let mut emitted_module_digests = BTreeMap::new();
    let mut local_links = Vec::new();
    let mut observed_imports = Vec::new();

    for (index, (id, node)) in package.nodes.iter().enumerate() {
        let source = relative(&node.path)?;
        let document = format!("module-{index}.fab");
        let mut local_edges_map = BTreeMap::new();
        let mut local_edges_ambiguous = false;
        for (binding, target) in package.imports.local_edges(id) {
            let target_node = package
                .nodes
                .get(target)
                .ok_or_else(|| "package import target is missing".to_owned())?;
            let target_source = relative(&target_node.path)?;
            local_links.push((source.clone(), binding.clone(), target_source.clone()));
            if let Some(prev) = local_edges_map.insert(binding.clone(), target_source.clone())
                && prev != target_source
            {
                local_edges_ambiguous = true;
            }
        }
        let persisted_providers = persisted_providers_for_bindings(&node.expanded_library_imports);
        let omitted_spellings: BTreeSet<String> = local_selection
            .omittable_spellings(&source)
            .map(|spellings| spellings.keys().cloned().collect())
            .unwrap_or_default();
        let transport_reuse = if replay_verified && !local_edges_ambiguous {
            reuse_session.compute_module_evidence(
                &source,
                &node.analysis,
                &omitted_spellings,
                local_edges_map,
                persisted_providers.clone(),
            )
        } else {
            None
        };
        let prepared = prepare_package_module_hir_with_layout(
            &source,
            &node.analysis,
            config,
            caps.host_float_widen,
            Some(&local_selection),
            PackageHirLayout::Pretty,
        )
        .map_err(|failure| failure.message)?;
        phase_counts::record_hir_artifact_validation();
        radix_hir_fhir::validate_hir_artifact(&prepared.artifact)
            .map_err(|error| format!("invalid HIR document: {error:?}"))?;
        let text = bundle(&[(Tier::Hir, prepared.text)]).map_err(|err| err.to_string())?;
        let bytes = text.into_bytes();
        let digest = PayloadDigest::compute(&bytes, PayloadEncoding::Text);
        emitted_module_digests.insert(source.clone(), digest);
        collect_observed_hir_imports(&node.path, &node.analysis, &mut observed_imports);
        let frontend_skip = captured_skip
            .as_mut()
            .and_then(|pkg| pkg.modules.remove(&source));
        validated_modules.push(ValidatedModuleDocument {
            source_path: source,
            segments: id.segments.clone(),
            document_name: document,
            bytes,
            encoding: PayloadEncoding::Text,
            profile: current_policy.tier_lowering.profile.clone(),
            providers: persisted_providers,
            transport_reuse,
            frontend_skip,
            comptime_reads: None,
        });
    }

    let entry = package
        .entry
        .as_ref()
        .and_then(|id| package.nodes.get(id))
        .map(|node| relative(&node.path))
        .transpose()?;
    let manifest_toml = if package.spec.manifest_backed {
        std::fs::read_to_string(root.join("faber.toml")).ok()
    } else {
        None
    };

    let resolver = package::library_resolver_for_package(config, root)
        .map_err(|diags| format!("library resolver failed ({} diag(s))", diags.len()))?;
    let norma_identity = resolve_norma_identity(&resolver)?;
    let capture_ctx = InputCaptureContext {
        package: &package_id,
        spec: &package.spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let initial_input =
        PackageInputFingerprint::capture(&capture_ctx).map_err(|err| err.to_string())?;
    if !pre_prepare_inputs_match(&pre.pre_input, &initial_input) {
        return Err("inputs drifted during check".to_owned());
    }

    publish_validated_check_generation(
        store_root,
        head_route,
        &package_id,
        &package_name,
        package_kind,
        manifest_toml,
        entry,
        validated_modules,
        local_links,
        emitted_module_digests,
        captured_skip.map(|pkg| pkg.library_facts),
        diagnostic_replay,
        reuse_request,
        &initial_input,
        &capture_ctx,
        &pre.initial_policy,
        &current_policy,
        warning_count,
    )
}

fn publish_check_incremental(
    store_root: &Path,
    head_route: &V2HeadRoute,
    hit: &CheckSkipHit,
    config: &radix::Config,
    caps: &Capabilities,
    reuse_request: &WholePackageReuseRequest,
) {
    if let Err(_reason) =
        publish_check_incremental_inner(store_root, head_route, hit, config, caps, reuse_request)
    {
        // Fail-open publication: cache errors never fail a valid check.
    }
}

fn publish_check_incremental_inner(
    store_root: &Path,
    head_route: &V2HeadRoute,
    hit: &CheckSkipHit,
    config: &radix::Config,
    caps: &Capabilities,
    reuse_request: &WholePackageReuseRequest,
) -> Result<(), String> {
    let incremental = &hit.incremental;
    let root = &incremental.spec.package_root;
    let relative =
        |path: &Path| relative_package_source(root, path).map_err(|failure| failure.message);
    let package_id = PackageInstanceId::new(
        hit.package_name.as_str(),
        hit.package_version.as_str(),
        "root",
    )
    .map_err(|err| err.to_string())?;
    let current_policy = build_check_effective_policy(caps, config)?;
    let mut reuse_session = TransportReuseSession::new_with_baseline(
        None,
        hit.policy_digest.clone(),
        PayloadEncoding::Text,
        radix_hir_fhir::SCHEMA_VERSION,
        caps.host_float_widen,
        caps.supports_rational,
    );

    let mut module_sources: BTreeMap<&ModuleId, String> = BTreeMap::new();
    for (id, node) in &incremental.nodes {
        let path = match node {
            IncrementalPackageNode::Analyzed(analyzed) => &analyzed.path,
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => &skipped.path,
        };
        module_sources.insert(id, relative(path)?);
    }
    let mut source_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for source in module_sources.values() {
        *source_counts.entry(source.as_str()).or_default() += 1;
    }

    let mut validated_modules = Vec::with_capacity(incremental.nodes.len());
    let mut emitted_module_digests = BTreeMap::new();
    let mut local_links = Vec::new();
    let mut observed_imports: Vec<ObservedImport> = Vec::new();

    for (index, (id, node)) in incremental.nodes.iter().enumerate() {
        let source = module_sources
            .get(id)
            .cloned()
            .ok_or_else(|| "package module source is missing".to_owned())?;
        let document = format!("module-{index}.fab");
        let mut local_edges_map = BTreeMap::new();
        let mut local_edges_ambiguous = false;
        for (binding, target_id) in incremental.imports.local_edges(id) {
            let target_source = module_sources
                .get(target_id)
                .ok_or_else(|| "package import target is missing".to_owned())?
                .clone();
            local_links.push((source.clone(), binding.clone(), target_source.clone()));
            if let Some(prev) = local_edges_map.insert(binding.clone(), target_source.clone())
                && prev != target_source
            {
                local_edges_ambiguous = true;
            }
        }
        let expanded_libs = match node {
            IncrementalPackageNode::Analyzed(analyzed) => &analyzed.expanded_library_imports,
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => &skipped.expanded_library_imports,
        };
        let persisted_providers = persisted_providers_for_bindings(expanded_libs);

        match node {
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => {
                let bytes = read_reusable_module_blob(&hit.pinned, &skipped.artifact, &source)
                    .map_err(|err| format!("cached blob invalid: {err}"))?;
                if bytes.len() as u64 != skipped.artifact.payload_digest.byte_len {
                    return Err(format!("cached blob byte length mismatch for `{source}`"));
                }
                if skipped.artifact.payload_digest.encoding != PayloadEncoding::Text {
                    return Err(format!("cached blob encoding mismatch for `{source}`"));
                }
                collect_observed_imports_from_contract(
                    &skipped.path,
                    &skipped.evidence.import_contract,
                    &mut observed_imports,
                );
                emitted_module_digests
                    .insert(source.clone(), skipped.artifact.payload_digest.clone());
                validated_modules.push(ValidatedModuleDocument {
                    source_path: source,
                    segments: id.segments.clone(),
                    document_name: document,
                    bytes,
                    encoding: PayloadEncoding::Text,
                    profile: current_policy.tier_lowering.profile.clone(),
                    providers: persisted_providers,
                    transport_reuse: Some(skipped.transport_reuse.clone()),
                    frontend_skip: Some(skipped.evidence.clone()),
                    comptime_reads: None,
                });
            }
            IncrementalPackageNode::Analyzed(analyzed) => {
                let omitted = omitted_spellings_for_analyzed_node(
                    &source,
                    id,
                    analyzed,
                    &incremental.imports,
                    &module_sources,
                    &source_counts,
                );
                let transport_reuse = if !local_edges_ambiguous {
                    reuse_session.compute_module_evidence(
                        &source,
                        &analyzed.analysis,
                        &omitted,
                        local_edges_map,
                        persisted_providers.clone(),
                    )
                } else {
                    None
                };
                let prepared =
                    radix::services::prepare_portable_hir_package_document_with_omitted_providers(
                        &source,
                        &analyzed.analysis,
                        &hit.config,
                        caps.host_float_widen,
                        &omitted,
                    )
                    .map_err(|diags| {
                        diags
                            .first()
                            .map_or_else(|| "HIR encode failed".to_owned(), |d| d.message.clone())
                    })?;
                phase_counts::record_hir_artifact_validation();
                radix_hir_fhir::validate_hir_artifact(&prepared.artifact)
                    .map_err(|error| format!("invalid HIR document: {error:?}"))?;
                let text = bundle(&[(Tier::Hir, prepared.text)]).map_err(|err| err.to_string())?;
                let bytes = text.into_bytes();
                let digest = PayloadDigest::compute(&bytes, PayloadEncoding::Text);
                emitted_module_digests.insert(source.clone(), digest);
                collect_observed_hir_imports(
                    &analyzed.path,
                    &analyzed.analysis,
                    &mut observed_imports,
                );
                validated_modules.push(ValidatedModuleDocument {
                    source_path: source,
                    segments: id.segments.clone(),
                    document_name: document,
                    bytes,
                    encoding: PayloadEncoding::Text,
                    profile: current_policy.tier_lowering.profile.clone(),
                    providers: persisted_providers,
                    transport_reuse,
                    frontend_skip: incremental.fresh_evidence.get(&analyzed.path).cloned(),
                    comptime_reads: None,
                });
            }
        }
    }

    let entry = incremental
        .entry
        .as_ref()
        .and_then(|id| module_sources.get(id))
        .cloned();
    let manifest_toml = if incremental.spec.manifest_backed {
        std::fs::read_to_string(root.join("faber.toml")).ok()
    } else {
        None
    };
    let warning_count = hit
        .updated_replay
        .as_ref()
        .map_or(0, |record| record.warning_count() + record.info_count());
    let resolver = package::library_resolver_for_package(&hit.config, root)
        .map_err(|diags| format!("library resolver failed ({} diag(s))", diags.len()))?;
    let norma_identity = resolve_norma_identity(&resolver)?;
    let capture_ctx = InputCaptureContext {
        package: &package_id,
        spec: &incremental.spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let initial_input =
        PackageInputFingerprint::capture(&capture_ctx).map_err(|err| err.to_string())?;

    publish_validated_check_generation(
        store_root,
        head_route,
        &package_id,
        &hit.package_name,
        hit.package_kind.clone(),
        manifest_toml,
        entry,
        validated_modules,
        local_links,
        emitted_module_digests,
        Some(incremental.library_facts.clone()),
        hit.updated_replay.clone(),
        reuse_request,
        &initial_input,
        &capture_ctx,
        &current_policy,
        &current_policy,
        warning_count,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn publish_validated_check_generation(
    store_root: &Path,
    head_route: &V2HeadRoute,
    package_id: &PackageInstanceId,
    package_name: &str,
    package_kind: Option<String>,
    manifest_toml: Option<String>,
    entry: Option<String>,
    validated_modules: Vec<ValidatedModuleDocument>,
    local_links: Vec<(String, String, String)>,
    emitted_module_digests: BTreeMap<String, PayloadDigest>,
    frontend_skip_library_facts: Option<radix::program::ir_cache::FrontendSkipLibraryFacts>,
    diagnostic_replay: Option<DiagnosticReplayRecord>,
    reuse_request: &WholePackageReuseRequest,
    initial_input: &PackageInputFingerprint,
    capture_ctx: &InputCaptureContext<'_>,
    initial_policy: &EffectivePolicyFingerprint,
    current_policy: &EffectivePolicyFingerprint,
    warning_count: usize,
) -> Result<(), String> {
    let mut links = Vec::with_capacity(local_links.len());
    for (from_source, binding, target_source) in &local_links {
        let from_module = LogicalModuleId::new(package_id.clone(), from_source.as_str())
            .map_err(|err| err.to_string())?;
        let target_module = LogicalModuleId::new(package_id.clone(), target_source.as_str())
            .map_err(|err| err.to_string())?;
        links.push(PackageLinkRecord {
            from_module,
            binding: binding.clone(),
            target_module,
            kind: PackageLinkKind::Local,
        });
    }
    let admission = PreflightAdmissionFacts {
        warning_free: warning_count == 0,
        error_count: 0,
        warning_count: warning_count as u64,
        hir_validated: true,
        rational_checked: false,
        rational_supported: true,
        target_admission_passed: true,
        output_collision_checked: true,
        emitted_module_digests,
    };
    let publish_input = ValidatedPackagePublishInput {
        package_name: package_name.to_owned(),
        package_kind,
        manifest_toml,
        entry,
        modules: validated_modules,
        links,
        admission,
        frontend_skip_library_facts,
    };
    let store = GenerationStore::for_v2_route(store_root.to_path_buf(), head_route.clone());
    let budget = faber_cli::package::ir_cache_control::resolve_storage_budget_from_env();
    ensure_publish_budget(
        &store,
        budget,
        0,
        publish_input.admission.emitted_module_digests.values(),
    )?;
    let outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };
    let result = publish_validated_package_with_diagnostic_replay(
        &store,
        reuse_request,
        initial_input,
        capture_ctx,
        initial_policy,
        current_policy,
        &outcome,
        &publish_input,
        diagnostic_replay.as_ref(),
    )
    .map_err(|err| err.to_string())?;
    phase_counts::record_ir_cache_published();
    let (adm_written, adm_deduped, adm_replaced) = match &result.admission_blob_outcome {
        BlobPublishOutcome::Published { .. } => (1u64, 0u64, 0u64),
        BlobPublishOutcome::AlreadyPresent { .. } => (0u64, 1u64, 0u64),
        BlobPublishOutcome::ReplacedCorrupt { .. } => (1u64, 0u64, 0u64),
    };
    let blobs_written = (result.module_blob_stats.published
        + result.module_blob_stats.replaced_corrupt) as u64
        + adm_written;
    let blobs_deduped = result.module_blob_stats.already_present as u64 + adm_deduped;
    let blobs_replaced_corrupt = result.module_blob_stats.replaced_corrupt as u64 + adm_replaced;
    phase_counts::record_ir_cache_blobs(blobs_written, blobs_deduped, blobs_replaced_corrupt);
    Ok(())
}
