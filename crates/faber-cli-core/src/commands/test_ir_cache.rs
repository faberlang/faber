//! Default-on IR cache preflight reuse driver for package `faber test` (`#605`).
//!
//! Keeps its own isolated head pointer under `<package_root>/target/faber/ir/v2/`
//! (`heads/test.json`) so test-mode fingerprints (`include_proba: true`) never collide with
//! `faber check` (`heads/check.json`) or `faber build`/`emit --target wasm`.
//!
//! Safety invariants:
//! - **Default-on & bypass:** Active by default on eligible package tests and disabled when
//!   `--no-ir-cache` is passed. Standalone files, `--no-package`, and manifestless directories
//!   remain untouched with zero cache store created.
//! - **Complete test-mode keying:** `PackageInputFingerprint` captures `include_proba: true`
//!   (all `.fab` and `.proba` files, manifest, lock, norma, imported libraries, negative lookups,
//!   and templates). `EffectivePolicyFingerprint` binds `CommandMode::Test`, `is_test_section`,
//!   normalized input path, ordered `proba_filter` include/exclude patterns, target, locale,
//!   edition, kernel policy, and diagnostic policy.
//! - **Fail-closed:** Any missing, corrupt, drifted, policy-mismatched, or error-bearing state
//!   drops the reader pin immediately and runs normal analysis. Packages containing synthesized
//!   `::test` section units skip publication cleanly (fail-open to normal execution).
//! - **Exact test semantics:** Test inventory, focus, `--list`, MIR lowering, runtime execution,
//!   stdout/stderr, and exit codes always come from the live `AnalyzedProgram`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use radix::module::diagnostics::Diagnostic;
use radix::program::analyze::AnalyzedProgram;
use radix::program::discovery::PackageSpec;
use radix::program::ir_cache::{
    CacheControlMode, CacheOpOutcome, CommandMode, EffectivePolicyFingerprint, ExactHitVerdict,
    GenerationStore, InputCaptureContext, ManagedCache, PackageInputFingerprint, PayloadDigest,
    PayloadEncoding, StoreFaultPolicy, V2HeadRoute, ValidatedModuleDocument,
    WholePackageReuseRequest, evaluate_exact_hit, load_validated_package_metadata,
};
use radix::program::test_source_filter::TestSourceFilter;

use super::check_ir_cache::{
    build_check_effective_policy, build_check_reuse_request, persisted_providers_for_bindings,
    postprocess_check_diagnostics, publish_validated_check_generation,
    synthetic_check_capabilities,
};
use super::emitter_package::{
    LocalProviderSelection, PackageHirLayout, collect_observed_hir_imports,
    prepare_package_module_hir_with_layout, relative_package_source, select_local_provider_edges,
};
use super::emitter_plugin::{Capabilities, Tier, bundle};
use super::ir_cache_driver::{
    TransportReuseSession, cache_store_root, capture_diagnostic_replay_record_for_diagnostics,
    observed_imports_from_fingerprint, package_identity, pre_prepare_inputs_match,
    prescan_library_imports, replay_diagnostic_list_from_pinned, resolve_norma_identity,
};
use super::phase_counts;
use faber_cli::package;

/// Resolve whether this `faber test` invocation should enter the IR cache preflight seam.
///
/// Consumes the dispatch-resolved `cache_mode` and returns `None` when disabled or when the
/// invocation is standalone (`--no-package`, manifestless directory, or explicit standalone file
/// input).
pub(super) fn test_cache_mode(
    cache_mode: Option<CacheControlMode>,
    args: &crate::cli::TestArgs,
    input_path: &Path,
) -> Option<CacheControlMode> {
    let mode = cache_mode?;
    if args.list || args.routing.no_package {
        return None;
    }
    if !args.routing.package
        && input_path.is_file()
        && input_path
            .file_name()
            .is_none_or(|name| name != "faber.toml")
    {
        return None;
    }
    let route = if args.routing.package {
        package::TestInputRoute::Package
    } else {
        package::test_input_route(input_path, false)
    };
    if route != package::TestInputRoute::Package {
        return None;
    }
    let spec = package::discover_package(input_path).ok()?;
    if spec.explicit_file_input {
        return None;
    }
    Some(mode)
}

/// Run package test analysis through the `<pkg>/target/faber/ir/v2/` preflight cache.
///
/// On a verified exact preflight hit, records `ir_cache.exact_hits += 1` with zero preflight
/// module analyses and invokes `analyze` under `phase_counts::measure_prepare` so live test
/// inventory, focus, lowering, and JIT execution remain identical to clean runs.
pub(super) fn run_test_package_preflight_cached(
    config: &radix::Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    analyze: &dyn Fn() -> Result<AnalyzedProgram, Vec<Diagnostic>>,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let input_path = package::absolutize_path(input);
    let Ok(spec) = package::discover_package(&input_path) else {
        return phase_counts::measure_preflight(analyze);
    };
    if spec.explicit_file_input {
        return phase_counts::measure_preflight(analyze);
    }

    let store_root = cache_store_root(&spec.package_root);
    let head_route = V2HeadRoute::test();
    let caps = synthetic_check_capabilities();
    let reuse_request = build_test_reuse_request(&caps, config, &spec, &input_path, proba_filter);

    if try_exact_test_hit(
        &store_root,
        &head_route,
        &spec,
        &input_path,
        config,
        proba_filter,
        &reuse_request,
    ) {
        phase_counts::record_ir_cache_hit();
        return phase_counts::measure_prepare(analyze);
    }

    let pre_snapshot = snapshot_test_pre_prepare(&spec, &input_path, config, proba_filter, &caps);
    let result = phase_counts::measure_preflight(analyze);
    if let Ok(ref analyzed) = result {
        let postprocessed = postprocess_check_diagnostics(analyzed.diagnostics.clone(), config);
        let error_count = postprocessed.iter().filter(|d| d.is_error()).count();
        let warning_count = postprocessed.iter().filter(|d| !d.is_error()).count();
        let has_virtual_test_section = analyzed.nodes.values().any(|node| {
            node.path
                .as_os_str()
                .to_str()
                .is_some_and(|text| text.ends_with("::test"))
        });
        if error_count == 0 && !has_virtual_test_section {
            let root = &analyzed.spec.package_root;
            let replay = if warning_count > 0 {
                capture_diagnostic_replay_record_for_diagnostics(
                    analyzed,
                    &postprocessed,
                    config,
                    |path| relative_package_source(root, path),
                )
            } else {
                None
            };
            if warning_count == 0 || replay.is_some() {
                if let Err(_reason) = publish_test_cold(
                    &store_root,
                    &head_route,
                    analyzed,
                    &input_path,
                    config,
                    proba_filter,
                    &caps,
                    &reuse_request,
                    pre_snapshot.as_ref(),
                    replay,
                    warning_count,
                ) {
                    // Fail-open publication: cache errors never fail a valid test run.
                }
            }
        }
    }
    result
}

fn normalized_input_key(spec: &PackageSpec, input_path: &Path) -> String {
    match input_path.strip_prefix(&spec.package_root) {
        Ok(rel) if rel.as_os_str().is_empty() => ".".to_owned(),
        Ok(rel) => rel
            .components()
            .filter_map(|comp| match comp {
                std::path::Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/"),
        Err(_) => input_path.display().to_string(),
    }
}

fn filter_key_json(patterns: &[String]) -> String {
    serde_json::to_string(patterns).unwrap_or_else(|_| "[]".to_owned())
}

fn build_test_reuse_request(
    caps: &Capabilities,
    config: &radix::Config,
    spec: &PackageSpec,
    input_path: &Path,
    proba_filter: Option<&TestSourceFilter>,
) -> WholePackageReuseRequest {
    let mut request = build_check_reuse_request(caps, config);
    request
        .capabilities
        .extra_facts
        .insert("route_kind".to_owned(), "test".to_owned());
    request
        .capabilities
        .extra_facts
        .insert("include_proba".to_owned(), "true".to_owned());
    request.capabilities.extra_facts.insert(
        "test_input".to_owned(),
        normalized_input_key(spec, input_path),
    );
    let include = proba_filter.map_or(&[][..], |f| f.include.as_slice());
    let exclude = proba_filter.map_or(&[][..], |f| f.exclude.as_slice());
    request
        .capabilities
        .extra_facts
        .insert("proba_include".to_owned(), filter_key_json(include));
    request
        .capabilities
        .extra_facts
        .insert("proba_exclude".to_owned(), filter_key_json(exclude));
    request.capabilities.plugin_compatibility = Some("faber-test-ir-cache@v1".to_owned());
    request
}

fn build_test_effective_policy(
    caps: &Capabilities,
    config: &radix::Config,
    spec: &PackageSpec,
    input_path: &Path,
    proba_filter: Option<&TestSourceFilter>,
) -> Result<EffectivePolicyFingerprint, String> {
    let mut policy = build_check_effective_policy(caps, config)?;
    policy.mode.command_mode = CommandMode::Test;
    policy.mode.is_test_section = true;
    let input_key = normalized_input_key(spec, input_path);
    let include_json = filter_key_json(proba_filter.map_or(&[][..], |f| f.include.as_slice()));
    let exclude_json = filter_key_json(proba_filter.map_or(&[][..], |f| f.exclude.as_slice()));
    policy
        .tier_lowering
        .extra_lowering_switches
        .insert("route_kind".to_owned(), "test".to_owned());
    policy
        .tier_lowering
        .extra_lowering_switches
        .insert("include_proba".to_owned(), "true".to_owned());
    policy
        .tier_lowering
        .extra_lowering_switches
        .insert("test_input".to_owned(), input_key.clone());
    policy
        .tier_lowering
        .extra_lowering_switches
        .insert("proba_include".to_owned(), include_json.clone());
    policy
        .tier_lowering
        .extra_lowering_switches
        .insert("proba_exclude".to_owned(), exclude_json.clone());
    policy.target.plugin_compatibility = Some("faber-test-ir-cache@v1".to_owned());
    policy
        .target
        .target_knobs
        .insert("test_input".to_owned(), input_key);
    policy
        .target
        .target_knobs
        .insert("proba_include".to_owned(), include_json);
    policy
        .target
        .target_knobs
        .insert("proba_exclude".to_owned(), exclude_json);
    Ok(policy)
}

fn try_exact_test_hit(
    store_root: &Path,
    head_route: &V2HeadRoute,
    spec: &PackageSpec,
    input_path: &Path,
    config: &radix::Config,
    proba_filter: Option<&TestSourceFilter>,
    reuse_request: &WholePackageReuseRequest,
) -> bool {
    let Ok((package_id, _, _, _)) = package_identity(spec) else {
        phase_counts::record_ir_cache_miss("package identity unavailable");
        return false;
    };
    let Ok(resolver) = package::library_resolver_for_package(config, &spec.package_root) else {
        phase_counts::record_ir_cache_miss("library resolver unavailable");
        return false;
    };
    let Ok(norma_identity) = resolve_norma_identity(&resolver) else {
        phase_counts::record_ir_cache_miss("norma identity unavailable");
        return false;
    };
    let caps = synthetic_check_capabilities();
    let live_policy =
        match build_test_effective_policy(&caps, config, spec, input_path, proba_filter) {
            Ok(policy) => policy,
            Err(reason) => {
                phase_counts::record_ir_cache_miss(reason);
                return false;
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
            return false;
        }
        Ok(CacheOpOutcome::Degraded(reason)) => {
            phase_counts::record_ir_cache_miss(reason.to_string());
            return false;
        }
        Err(error) => {
            phase_counts::record_ir_cache_miss(error.to_string());
            return false;
        }
    };
    let metadata = match load_validated_package_metadata(&pinned) {
        Ok(metadata) => metadata,
        Err(reason) => {
            drop(pinned);
            phase_counts::record_ir_cache_miss(reason.to_string());
            return false;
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
        include_proba: true,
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
            return false;
        }
    }

    if let Err(reason) = replay_diagnostic_list_from_pinned(
        &pinned,
        &metadata.admission_record,
        &spec.package_root,
        config,
        config.locale_pack.as_ref(),
        true,
    ) {
        drop(pinned);
        phase_counts::record_ir_cache_miss(reason);
        return false;
    }

    drop(pinned);
    true
}

struct TestPrePrepareSnapshot {
    pre_input: PackageInputFingerprint,
    initial_policy: EffectivePolicyFingerprint,
}

fn snapshot_test_pre_prepare(
    spec: &PackageSpec,
    input_path: &Path,
    config: &radix::Config,
    proba_filter: Option<&TestSourceFilter>,
    caps: &Capabilities,
) -> Option<TestPrePrepareSnapshot> {
    let (package_id, _, _, _) = package_identity(spec).ok()?;
    let resolver = package::library_resolver_for_package(config, &spec.package_root).ok()?;
    let norma_identity = resolve_norma_identity(&resolver).ok()?;
    let initial_policy =
        build_test_effective_policy(caps, config, spec, input_path, proba_filter).ok()?;
    let base_ctx = InputCaptureContext {
        package: &package_id,
        spec,
        library_resolver: &resolver,
        include_proba: true,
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
            include_proba: true,
            norma_identity,
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &pre_observed,
        };
        PackageInputFingerprint::capture(&capture_ctx).ok()?
    };
    Some(TestPrePrepareSnapshot {
        pre_input,
        initial_policy,
    })
}

#[allow(clippy::too_many_arguments)]
fn publish_test_cold(
    store_root: &Path,
    head_route: &V2HeadRoute,
    package: &AnalyzedProgram,
    input_path: &Path,
    config: &radix::Config,
    proba_filter: Option<&TestSourceFilter>,
    caps: &Capabilities,
    reuse_request: &WholePackageReuseRequest,
    pre_snapshot: Option<&TestPrePrepareSnapshot>,
    diagnostic_replay: Option<radix::program::ir_cache::DiagnosticReplayRecord>,
    warning_count: usize,
) -> Result<(), String> {
    let pre = pre_snapshot.ok_or_else(|| "missing pre-prepare snapshot".to_owned())?;
    if warning_count > 0 && diagnostic_replay.is_none() {
        return Err("ineligible warning-bearing test outcome".to_owned());
    }
    let root = &package.spec.package_root;
    let relative =
        |path: &Path| relative_package_source(root, path).map_err(|failure| failure.message);
    let (package_id, package_name, package_kind, _edition) = package_identity(&package.spec)?;
    let current_policy =
        build_test_effective_policy(caps, config, &package.spec, input_path, proba_filter)?;
    if current_policy != pre.initial_policy {
        return Err("policy drifted during test analysis".to_owned());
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
    let warning_free = warning_count == 0;
    let replay_verified = warning_free || diagnostic_replay.is_some();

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
        validated_modules.push(ValidatedModuleDocument {
            source_path: source,
            segments: id.segments.clone(),
            document_name: document,
            bytes,
            encoding: PayloadEncoding::Text,
            profile: current_policy.tier_lowering.profile.clone(),
            providers: persisted_providers,
            transport_reuse,
            frontend_skip: None,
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
        include_proba: true,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let initial_input =
        PackageInputFingerprint::capture(&capture_ctx).map_err(|err| err.to_string())?;
    if !pre_prepare_inputs_match(&pre.pre_input, &initial_input) {
        return Err("inputs drifted during test analysis".to_owned());
    }

    // Reuse the shared checked-generation publisher; `test` uses an isolated subtree and
    // `CommandMode::Test` policy digest so it never aliases `check` or `build`/`emit`.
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
        None,
        diagnostic_replay,
        reuse_request,
        &initial_input,
        &capture_ctx,
        &pre.initial_policy,
        &current_policy,
        warning_count,
    )
}
