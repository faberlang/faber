//! Package compilation to canonical KIR S-expressions, without executable artifacts.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix::module::Config;
use radix::module::diagnostics::{Diagnostic, DiagnosticId, Severity};
use radix::module::mir::LoweredMirUnit;
use radix::program::analyze::AnalyzedProgram;
use radix::program::ir_cache::{
    CacheControlMode, CommandMode, DiagnosticCapPolicy, EffectivePolicyFingerprint,
    GenerationStore, LogicalModuleId, ManagedCache, ModeAndLintPolicy,
    PACKAGE_KIR_CACHE_SCHEMA_VERSION, POLICY_FINGERPRINT_SCHEMA_VERSION, PackageKirAssociations,
    PackageKirCache, PackageKirCacheError, PackageKirCacheKeyInputs, PackageKirComputeOutcome,
    PackageKirKernelGraph, PackageKirOptions, PackageKirValidationMode, ProducerIdentity,
    ProviderCarriageMode, ReaderPackFingerprint, STORE_RELATIVE_ROOT, Sha256Hex,
    SourcePolicyInputs, StorageBudget, StoreFaultPolicy, TargetPolicyInputs, TierLoweringPolicy,
    TierPolicy, TierProfile, capture_device_demand_snapshot, is_supported_kir_profile,
    normalize_source_path, reader_pack_rows_digest,
};
use radix::program::library::LibraryInterfaceCache;
use radix_kir::Target;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
pub(super) use radix_kir_lower::kir_build::{
    group_options, resident_transpose_policy, shared_gemv_limit,
};

/// Environment variable that opts an invocation into the v1 local IR cache.
///
/// Accepted truthy values (trimmed, ASCII case-insensitive): `"1"`, `"true"`, `"yes"`, `"on"`.
const IR_CACHE_ENV_VAR: &str = "FABER_IR_CACHE";

/// Default Faber source edition used when a package has no `faber.toml` manifest.
const DEFAULT_PACKAGE_EDITION: &str = "balbus";

/// Cache request bundle derived from an analyzed and qualified package.
struct PackageKirCacheRequest {
    store_root: PathBuf,
    inputs: PackageKirCacheKeyInputs,
    policy: EffectivePolicyFingerprint,
}

/// Emit the canonical KIR S-expression document of every device kernel for the
/// selected target profile, in an IR-only `.fab` document.
///
/// `profile` is a built-in KIR target id (`cranelift`, `metal`, `metal4`,
/// `nvptx-sm80`, `amdgcn-gfx942`, `wgsl`); an unknown id is refused rather than
/// mapped. The front-end identity is the caller's, so the document carries the
/// selected profile's complete target descriptor, not the compiler's host target.
///
/// When `FABER_IR_CACHE=1` is set (and `FABER_IR_CACHE_BYPASS` is not truthy),
/// this function consults [`PackageKirCache`] under
/// `<package_root>/target/faber/ir/v1` after analyzing and qualifying the package
/// with G3 caller-driven device demand capture. Default runs without
/// `FABER_IR_CACHE=1` stay completely untouched.
///
/// # Errors
/// Source/package diagnostics, device-program construction diagnostics, or a
/// kernel the selected profile's lowering refuses. A refusal names the kernel
/// and the reason as `E_DEVICE_UNSUPPORTED`; no partial document is returned.
pub fn emit_documents(
    config: &Config,
    input: &Path,
    profile: &str,
) -> Result<String, Vec<Diagnostic>> {
    let cache_mode = active_cache_mode_from_env();
    emit_documents_with_cache_mode(config, input, profile, cache_mode).map(|(doc, _)| doc)
}

fn emit_documents_with_cache_mode(
    config: &Config,
    input: &Path,
    profile: &str,
    cache_mode: Option<CacheControlMode>,
) -> Result<(String, Option<PackageKirComputeOutcome>), Vec<Diagnostic>> {
    let Some(target) = kir_target_for_profile(profile) else {
        return Err(vec![
            Diagnostic::from_id_bridged_with_message(
                DiagnosticId::DeviceUnsupported,
                format!("no built-in KIR target profile `{profile}`"),
            )
            .with_arg("code", "E_DEVICE_UNSUPPORTED".to_owned())
            .with_arg(
                "detail",
                format!("no built-in KIR target profile `{profile}`"),
            ),
        ]);
    };
    let determinism = determinism(config);
    if !matches!(cache_mode, Some(CacheControlMode::Enabled)) {
        let doc = emit_documents_cold(config, input, &target, determinism)?;
        return Ok((doc, None));
    }

    let effective_target =
        super::executed_lane_analysis_target(config, input).map_err(|diag| vec![*diag])?;
    let effective_config = config.clone().with_target(effective_target);
    let qualify_config = if radix::module::driver::keeps_authored_form(effective_config.target) {
        effective_config
            .clone()
            .with_target(radix::module::codegen::Target::MirStepper)
    } else {
        effective_config.clone()
    };

    let (mut package, analysis_library_cache) =
        radix::program::analyze::analyze_package_retaining_library_cache(
            &effective_config,
            input,
            &super::faber_analysis_seams(),
        )?;
    if package.diagnostics.iter().any(Diagnostic::is_error) {
        return Err(package.diagnostics);
    }

    let (demand_report, qualify_result) =
        radix::program::qualify::qualify_program_with_report(&mut package, &qualify_config);
    if let Err(diagnostics) = qualify_result {
        return Err(diagnostics);
    }

    let has_warning = package
        .diagnostics
        .iter()
        .any(|diag| diag.is_error() || diag.severity == Severity::Warning);
    if has_warning {
        let doc = lower_and_emit_qualified(
            &effective_config,
            input,
            &target,
            determinism,
            package,
            Some(analysis_library_cache),
        )?;
        return Ok((doc, None));
    }

    let Some(request) = build_cache_request(
        config,
        &effective_config,
        &qualify_config,
        &package,
        &demand_report,
        profile,
        &target,
        determinism,
    ) else {
        let doc = lower_and_emit_qualified(
            &effective_config,
            input,
            &target,
            determinism,
            package,
            Some(analysis_library_cache),
        )?;
        return Ok((doc, None));
    };

    let store = GenerationStore::new(request.store_root);
    let managed = ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    let cache = PackageKirCache::new(managed);

    let mut pending_package = Some((package, analysis_library_cache));
    let mut compute_diagnostics: Option<Vec<Diagnostic>> = None;
    let outcome = cache.lookup_or_compute(
        &request.inputs,
        &request.policy,
        validate_kir_section,
        || {
            let Some((pkg, lib_cache)) = pending_package.take() else {
                return Err("qualified package already consumed".to_owned());
            };
            match lower_and_emit_qualified(
                &effective_config,
                input,
                &target,
                determinism,
                pkg,
                Some(lib_cache),
            ) {
                Ok(doc) => Ok(doc.into_bytes()),
                Err(diagnostics) => {
                    compute_diagnostics = Some(diagnostics);
                    Err("KIR document emission failed".to_owned())
                }
            }
        },
    );

    match outcome {
        Ok(outcome) => {
            let text = String::from_utf8(outcome.bytes().to_vec()).map_err(|err| {
                vec![document_refusal(
                    input,
                    "<package>",
                    &format!("cached KIR document is not valid UTF-8: {err}"),
                )]
            })?;
            Ok((text, Some(outcome)))
        }
        Err(err) => {
            if let Some(diagnostics) = compute_diagnostics {
                return Err(diagnostics);
            }
            if let Some((pkg, lib_cache)) = pending_package.take() {
                let doc = lower_and_emit_qualified(
                    &effective_config,
                    input,
                    &target,
                    determinism,
                    pkg,
                    Some(lib_cache),
                )?;
                return Ok((doc, None));
            }
            Err(vec![document_refusal(
                input,
                "<package>",
                &match err {
                    PackageKirCacheError::InvalidPayload { detail } => detail,
                    other => other.to_string(),
                },
            )])
        }
    }
}

/// Uncached cold path: analyze, qualify, lower, build kernels, and emit KIR.
fn emit_documents_cold(
    config: &Config,
    input: &Path,
    target: &Target,
    determinism: radix_kir::Determinism,
) -> Result<String, Vec<Diagnostic>> {
    // Emission has no runtime arguments and only prints device kernels.
    super::mir::with_check_lowered_package_mir(config, input, |lowered| {
        emit_from_lowered(lowered, input, target, determinism)
    })?
}

/// Lower an already-analyzed and already-qualified package, then emit KIR.
fn lower_and_emit_qualified(
    effective_config: &Config,
    input: &Path,
    target: &Target,
    determinism: radix_kir::Determinism,
    package: AnalyzedProgram,
    analysis_library_cache: Option<LibraryInterfaceCache>,
) -> Result<String, Vec<Diagnostic>> {
    super::mir::with_check_lowered_package_mir_qualified(
        effective_config,
        package,
        analysis_library_cache,
        |lowered| emit_from_lowered(lowered, input, target, determinism),
    )?
}

fn emit_from_lowered(
    lowered: &LoweredMirUnit<'_>,
    input: &Path,
    target: &Target,
    determinism: radix_kir::Determinism,
) -> Result<String, Vec<Diagnostic>> {
    let Some((device, _, _, emissions)) = build_kernels_with_options(
        lowered,
        group_options(shared_gemv_limit(target), resident_transpose_policy(target)),
    )
    .map_err(|mut diagnostics| {
        attach_input_file(&mut diagnostics, input);
        diagnostics
    })?
    else {
        return Err(vec![document_refusal(
            input,
            "<package>",
            "no device kernels",
        )]);
    };
    radix_kir_lower::profile::emit_document(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels,
        &emissions,
        target,
        determinism,
    )
    .map_err(|error| vec![document_refusal(input, &error.kernel, &error.reason)])
}

/// Validate a cached or freshly emitted `+++ sexp kir` section against the exact
/// built-in target descriptor and KIR wire schema (hardware-free validation only).
fn validate_kir_section(section: &str, expected_profile: &str) -> Result<(), String> {
    if !is_supported_kir_profile(expected_profile) {
        return Err(format!(
            "unsupported KIR target profile `{expected_profile}`"
        ));
    }
    let expected_target = kir_target_for_profile(expected_profile)
        .ok_or_else(|| format!("unknown built-in KIR target profile `{expected_profile}`"))?;
    let programs = radix_kir::program_codec::decode_programs(section)
        .map_err(|err| format!("KIR decode failed: {err}"))?;
    if programs.is_empty() {
        return Err("KIR collection is empty".to_owned());
    }
    for (_, target) in &programs {
        if target != &expected_target {
            return Err(format!(
                "KIR target mismatch: expected `{}`, found `{}`",
                expected_target.id, target.id
            ));
        }
    }
    Ok(())
}

/// Build the fail-closed [`PackageKirCacheRequest`] for a qualified package.
///
/// Returns `None` whenever any key dimension cannot be proven (for example,
/// unknown producer build identity, unsupported profile, missing source bytes,
/// unreadable provider interfaces, or unreadable manifest/locale metadata).
#[allow(clippy::too_many_arguments)]
fn build_cache_request(
    config: &Config,
    effective_config: &Config,
    qualify_config: &Config,
    package: &AnalyzedProgram,
    demand_report: &radix::program::qualify::QualificationDeviceReport,
    profile: &str,
    target: &Target,
    determinism: radix_kir::Determinism,
) -> Option<PackageKirCacheRequest> {
    if !is_supported_kir_profile(profile) {
        return None;
    }
    let build_identity = producer_build_identity()?;
    let kir_schema_version = radix_kir::program_codec::SCHEMA_VERSION;
    let kir_schema_u32 = u32::try_from(kir_schema_version).ok()?;

    let (edition, manifest_sha256) = read_package_edition_and_manifest_digest(package)?;
    let snapshot = capture_device_demand_snapshot(package, qualify_config, demand_report).ok()?;
    let module_source_digests = collect_module_source_digests(package, &snapshot.package)?;
    let imported_interface_digests = collect_imported_interface_digests(package)?;
    let associated_modules: BTreeSet<LogicalModuleId> =
        snapshot.module_summaries.keys().cloned().collect();
    let options = PackageKirOptions::from_config(qualify_config);
    let kernel_graph = PackageKirKernelGraph::from_demand_snapshot(
        snapshot.clone(),
        module_source_digests,
        imported_interface_digests,
    );
    let inputs = PackageKirCacheKeyInputs {
        cache_schema_version: PACKAGE_KIR_CACHE_SCHEMA_VERSION,
        kir_schema_version,
        package: snapshot.package,
        kir_profile: profile.to_owned(),
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        producer_build_identity: Some(build_identity.clone()),
        edition: edition.clone(),
        options: options.clone(),
        kernel_graph,
        associations: PackageKirAssociations::default_device(associated_modules),
        validation_mode: PackageKirValidationMode::HardwareFreeValidation,
    };

    let policy = build_effective_policy(
        config,
        effective_config,
        qualify_config,
        package,
        profile,
        target,
        determinism,
        kir_schema_u32,
        &options,
        build_identity,
        edition,
        manifest_sha256,
    )?;

    Some(PackageKirCacheRequest {
        store_root: package.spec.package_root.join(STORE_RELATIVE_ROOT),
        inputs,
        policy,
    })
}

fn read_package_edition_and_manifest_digest(
    package: &AnalyzedProgram,
) -> Option<(String, Option<Sha256Hex>)> {
    if !package.spec.manifest_backed {
        return Some((DEFAULT_PACKAGE_EDITION.to_owned(), None));
    }
    let manifest_path = package.spec.package_root.join("faber.toml");
    let raw = std::fs::read(&manifest_path).ok()?;
    let manifest = super::read_manifest(&manifest_path).ok()?;
    Some((manifest.package.edition, Some(Sha256Hex::of_bytes(&raw))))
}

fn collect_module_source_digests(
    package: &AnalyzedProgram,
    package_id: &radix::program::ir_cache::PackageInstanceId,
) -> Option<BTreeMap<LogicalModuleId, Sha256Hex>> {
    let mut digests = BTreeMap::new();
    for node in package.nodes.values() {
        let rel = node
            .path
            .strip_prefix(&package.spec.package_root)
            .unwrap_or(&node.path);
        let rel_norm = normalize_source_path(&rel.to_string_lossy().replace('\\', "/")).ok()?;
        let logical = LogicalModuleId::new(package_id.clone(), rel_norm).ok()?;
        let bytes = std::fs::read(&node.path).ok()?;
        digests.insert(logical, Sha256Hex::of_bytes(&bytes));
    }
    Some(digests)
}

fn collect_imported_interface_digests(
    package: &AnalyzedProgram,
) -> Option<BTreeMap<String, Sha256Hex>> {
    let mut digests = BTreeMap::new();
    for node in package.nodes.values() {
        for binding in &node.expanded_library_imports {
            let key = format!(
                "{}:{}:{}",
                binding.module.package,
                binding.module.import_provider,
                binding.module.module_path.join("/")
            );
            let bytes = std::fs::read(&binding.module.interface_path).ok()?;
            let mut hasher = handroll::Sha256::new();
            hasher.update(b"faber.ir-cache.package-kir.library-interface.v1\0");
            hash_len_prefixed(&mut hasher, &binding.module.package);
            hash_len_prefixed(&mut hasher, &binding.module.import_provider);
            hash_len_prefixed(&mut hasher, &binding.module.module_path.join("/"));
            hash_len_prefixed(
                &mut hasher,
                &binding.module.interface_path.to_string_lossy(),
            );
            hasher.update(&(bytes.len() as u64).to_be_bytes());
            hasher.update(&bytes);
            digests.insert(
                key,
                Sha256Hex::parse("imported_interface_digest", hasher.finalize_hex()).ok()?,
            );
        }
    }
    Some(digests)
}

fn collect_node_locale_digest(package: &AnalyzedProgram) -> Option<Sha256Hex> {
    let mut rows = BTreeMap::new();
    for node in package.nodes.values() {
        if let Some(pack) = node.locale_pack.as_ref() {
            let digest = reader_pack_rows_digest(pack).ok()?;
            let rel = node
                .path
                .strip_prefix(&package.spec.package_root)
                .unwrap_or(&node.path)
                .to_string_lossy()
                .replace('\\', "/");
            rows.insert(rel, (pack.metadata.id.clone(), digest));
        }
    }
    if rows.is_empty() {
        return None;
    }
    let mut hasher = handroll::Sha256::new();
    hasher.update(b"faber.ir-cache.package-kir.node-locales.v1\0");
    hasher.update(&(rows.len() as u64).to_be_bytes());
    for (rel, (id, digest)) in rows {
        hash_len_prefixed(&mut hasher, &rel);
        hash_len_prefixed(&mut hasher, &id);
        hash_len_prefixed(&mut hasher, digest.as_str());
    }
    Sha256Hex::parse("node_locales_digest", hasher.finalize_hex()).ok()
}

#[allow(clippy::too_many_arguments)]
fn build_effective_policy(
    config: &Config,
    effective_config: &Config,
    qualify_config: &Config,
    package: &AnalyzedProgram,
    profile: &str,
    target: &Target,
    determinism: radix_kir::Determinism,
    kir_schema_u32: u32,
    options: &PackageKirOptions,
    build_identity: String,
    edition: String,
    manifest_sha256: Option<Sha256Hex>,
) -> Option<EffectivePolicyFingerprint> {
    let (locale_name, fallback_pack);
    let active_pack = if let Some(pack) = config.locale_pack.as_ref() {
        locale_name = pack.metadata.id.clone();
        pack
    } else {
        locale_name = super::DEFAULT_CODE_LOCALE.to_owned();
        fallback_pack = super::embedded_conversion_locale_pack(&locale_name).ok()?;
        &fallback_pack
    };
    let reader = ReaderPackFingerprint::from_pack(
        locale_name,
        active_pack,
        config.locale_pack_explicit,
        effective_config.identity_library_member_surfaces,
    )
    .ok()?;

    let encoded_target = radix_kir::target_codec::encode_target(target).ok()?;
    let target_descriptor_digest = Sha256Hex::of_bytes(encoded_target.as_bytes());
    let wire_shape_digest = Sha256Hex::of_bytes(
        format!(
            "kir-schema-v{kir_schema_u32}:profile={profile}:target={}",
            target_descriptor_digest.as_str()
        )
        .as_bytes(),
    );

    let mut extra_lowering_switches = BTreeMap::new();
    extra_lowering_switches.insert(
        "keep_authored_constants".to_owned(),
        options.keep_authored_constants.to_string(),
    );
    extra_lowering_switches.insert("determinism".to_owned(), format!("{determinism:?}"));
    extra_lowering_switches.insert(
        "shared_gemv_limit".to_owned(),
        format!("{:?}", shared_gemv_limit(target)),
    );
    extra_lowering_switches.insert(
        "resident_transpose_policy".to_owned(),
        format!("{:?}", resident_transpose_policy(target)),
    );
    extra_lowering_switches.insert(
        "config_target".to_owned(),
        config.target.as_str().to_owned(),
    );
    extra_lowering_switches.insert(
        "effective_target".to_owned(),
        effective_config.target.as_str().to_owned(),
    );
    extra_lowering_switches.insert(
        "qualify_target".to_owned(),
        qualify_config.target.as_str().to_owned(),
    );
    if let Some(manifest_digest) = manifest_sha256 {
        extra_lowering_switches.insert(
            "manifest_sha256".to_owned(),
            manifest_digest.as_str().to_owned(),
        );
    }
    if let Some(node_locale_digest) = collect_node_locale_digest(package) {
        extra_lowering_switches.insert(
            "node_locales_sha256".to_owned(),
            node_locale_digest.as_str().to_owned(),
        );
    }

    let mode = ModeAndLintPolicy {
        command_mode: CommandMode::Emit,
        is_test_section: false,
        self_test_import: None,
        deny_warnings: false,
        deny_deprecated: false,
        rules: Vec::new(),
        cap: DiagnosticCapPolicy::None,
        complexity_budget: effective_config.complexity_budget,
        kernel_complexity_budget: effective_config.kernel_complexity_budget,
        header_comment_budget: effective_config.header_comment_budget,
        lint_annotation_bindings: BTreeMap::new(),
    }
    .with_driver_diagnostic_policy(&effective_config.diagnostic_policy);

    let tier_lowering = TierLoweringPolicy {
        profile: TierProfile {
            schema_version: kir_schema_u32,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Kir {
                kir_profile: profile.to_owned(),
            },
        },
        wire_shape_digest,
        omit_mir_edge_guard: false,
        deny_kernel_tiers: qualify_config.deny_kernel_tiers,
        deterministic_kernels: qualify_config.deterministic_kernels,
        providers_none: qualify_config.providers_none,
        no_fuse: qualify_config.no_fuse,
        preserve_imported_param_access_markers: qualify_config
            .preserve_imported_param_access_markers,
        allow_bodyless_functions: qualify_config.allow_bodyless_functions,
        cross_module_numeric_specialize: format!(
            "{:?}",
            qualify_config.cross_module_numeric_specialize
        ),
        device_mode: qualify_config.device_mode.as_str().to_owned(),
        kernel_lowering: format!("{:?}", qualify_config.kernel_lowering),
        stream_chunk_bytes: qualify_config
            .stream_chunk_bytes
            .map(std::num::NonZeroU64::get),
        extra_lowering_switches,
    };

    let mut target_knobs = BTreeMap::new();
    target_knobs.insert(
        "target_descriptor_sha256".to_owned(),
        target_descriptor_digest.as_str().to_owned(),
    );

    Some(EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: env!("CARGO_PKG_VERSION").to_owned(),
            build_identity: Some(build_identity),
            features: compiled_features(),
        },
        reader,
        source: SourcePolicyInputs {
            edition,
            edition_explicit: false,
            frontmatter: BTreeMap::new(),
        },
        mode,
        embedded_inputs: BTreeMap::new(),
        tier_lowering,
        target: TargetPolicyInputs {
            target_identity: format!("kir:{profile}"),
            target_explicit: true,
            plugin_compatibility: None,
            target_knobs,
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    })
}

fn compiled_features() -> BTreeSet<String> {
    let mut features = BTreeSet::new();
    for (enabled, name) in [
        (cfg!(feature = "hir-fhir"), "hir-fhir"),
        (cfg!(feature = "hir-faber"), "hir-faber"),
        (cfg!(feature = "mir-clif"), "mir-clif"),
        (cfg!(feature = "mir-fmir"), "mir-fmir"),
        (cfg!(feature = "mir-metal"), "mir-metal"),
        (cfg!(feature = "run"), "run"),
        (cfg!(feature = "device"), "device"),
        (cfg!(feature = "device-runtime"), "device-runtime"),
        (cfg!(feature = "kir"), "kir"),
        (cfg!(feature = "lir"), "lir"),
    ] {
        if enabled {
            features.insert(name.to_owned());
        }
    }
    features
}

fn producer_build_identity() -> Option<String> {
    option_env!("FABER_BUILD_COMMIT")
        .map(str::trim)
        .filter(|sha| !sha.is_empty())
        .map(|sha| format!("git:{sha}"))
}

fn resolve_cache_mode_from_values(
    opt_in: Option<&str>,
    bypass: Option<&str>,
) -> Option<CacheControlMode> {
    let opted_in = matches!(
        opt_in.map(|raw| raw.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    );
    if !opted_in {
        return None;
    }
    Some(CacheControlMode::from_env_value(bypass))
}

fn active_cache_mode_from_env() -> Option<CacheControlMode> {
    let opt_in = std::env::var(IR_CACHE_ENV_VAR).ok();
    let bypass = std::env::var(radix::program::ir_cache::IR_CACHE_BYPASS_ENV_VAR).ok();
    resolve_cache_mode_from_values(opt_in.as_deref(), bypass.as_deref())
}

fn hash_len_prefixed(hasher: &mut handroll::Sha256, value: &str) {
    hasher.update(&(value.len() as u64).to_be_bytes());
    hasher.update(value.as_bytes());
}

/// The built-in KIR target row with this id, or `None` for an unknown profile.
fn kir_target_for_profile(profile: &str) -> Option<Target> {
    Target::builtin(&radix_kir::target::TargetId::new(profile))
}

pub(super) fn determinism(config: &Config) -> radix_kir::Determinism {
    if config.deterministic_kernels {
        radix_kir::Determinism::Deterministic
    } else {
        radix_kir::Determinism::Bounded
    }
}

/// Build the document's device program under `options`.
pub(super) fn build_kernels_with_options(
    lowered: &LoweredMirUnit<'_>,
    options: DeviceProgramBuildOptions,
) -> Result<Option<radix_kir_lower::kir_build::program::BuiltDeviceProgram>, Vec<Diagnostic>> {
    radix_kir_lower::kir_build::program::device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        &lowered.device_function_metadata,
        &options,
        None,
    )
}

/// Stamp the entry input path onto diagnostics that carry no file location yet.
fn attach_input_file(diagnostics: &mut [Diagnostic], input: &Path) {
    let file = input.display().to_string();
    if file.is_empty() {
        return;
    }
    for diagnostic in diagnostics {
        if diagnostic.file.is_empty() {
            diagnostic.file.clone_from(&file);
        }
    }
}

/// A document emission refusal for one kernel, as the device-unsupported issue.
fn document_refusal(input: &Path, kernel: &str, reason: &str) -> Diagnostic {
    let message = format!("KIR document for `{kernel}`: {reason}");
    let diagnostic =
        Diagnostic::from_id_bridged_with_message(DiagnosticId::DeviceUnsupported, message.clone())
            .with_arg("code", "E_DEVICE_UNSUPPORTED".to_owned())
            .with_arg("kernel", kernel.to_owned())
            .with_arg("refusal", "kir_document".to_owned())
            .with_arg("reason", reason.to_owned())
            .with_arg("detail", message);
    if input.as_os_str().is_empty() {
        diagnostic
    } else {
        diagnostic.with_file(input.display().to_string())
    }
}

#[cfg(test)]
#[path = "kir_document_test.rs"]
mod kir_document_test;
