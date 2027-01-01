//! Content-addressed output reuse keyed by the complete ordered HIR pass pipeline (`#4864`).
//!
//! Isolates zero-pass caches (`pass_pipeline_fingerprint: None`) and base source/HIR
//! generations (`target/faber/ir/v2/generations/`) from every pass-transformed output,
//! storing verified transformed artifacts solely inside `target/faber/ir/v2/outputs/`.
//!
//! Fail-closed invariants:
//! - Pipeline key binding and lookup execute only AFTER full preflight (`plan_hir_pass_chain`),
//!   so an unavailable, broken, or contract-mismatched provider can never be hidden by a hit.
//! - Bypasses reads and writes whenever `--no-ir-cache` is active, stdin (`-`) is used,
//!   any stage has `!capabilities.is_cache_eligible()`, any provider/terminal identity cannot
//!   be hashed deterministically, or untracked relative/escaping imports are detected.
//! - External pass and terminal executables are bound by the SHA-256 of their file bytes;
//!   linked in-process providers and built-in `hir` bind the compiler executable digest,
//!   build identity, and `in-process://...` provider coordinate.
//! - Cold publication executes only after full pipeline and destination success, verifies zero
//!   mid-run input or executable drift, and never mutates base HIR generations or heads.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write as _};
use std::path::{Path, PathBuf};

use faber_cli::emitter_protocol::{
    Failure, HostHirIdentity, PassProviderIdentity, Tier, WireFamily,
};
use radix::program::discovery::PackageSpec;
use radix::program::ir_cache::{
    CommandMode, DiagnosticCapPolicy, InputCaptureContext, ModeAndLintPolicy,
    PackageInputFingerprint, PackageInstanceId, PackageRouteKind, ReaderPackFingerprint, Sha256Hex,
    V2Store,
};

use super::emit_hir;
use super::emitter_package;
use super::emitter_plugin;
use super::ir_cache_driver;
use super::ir_cache_output::{
    self, EmittedOutputKey, OutputFileInput, OutputTargetOptions, hash_len_prefixed_str,
};
use super::pass_plan::{PassPlan, PlannedTerminalTarget};
use super::phase_counts;

const PASS_PIPELINE_DOMAIN_V1: &[u8] = b"faber.ir-cache.hir-pass-pipeline.v1\0";
const PASS_INPUT_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.pass-input-key.v1\0";
const IN_PROCESS_PASS_DOMAIN_V1: &[u8] = b"faber.ir-cache.in-process-pass-provider.v1\0";
const BUILTIN_HIR_TERMINAL_DOMAIN_V1: &[u8] = b"faber.ir-cache.builtin-hir-terminal.v1\0";
const HASH_READ_BUFFER_LEN: usize = 64 * 1024;
const PRIMARY_OUTPUT_REL_PATH: &str = "output";

/// Ordered per-stage metadata bound into [`PassPipelineFingerprintSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PassStageFingerprintSpec {
    pub(super) stage_index: usize,
    pub(super) requested_name: String,
    pub(super) canonical_name: String,
    pub(super) in_process: bool,
    pub(super) provider_sha256: Sha256Hex,
    pub(super) protocol_version: u32,
    pub(super) supports_package: bool,
    pub(super) deterministic: bool,
    pub(super) cacheable: bool,
    pub(super) input_tier: Tier,
    pub(super) input_schema_version: u32,
    pub(super) input_shape_hash: u64,
    pub(super) output_tier: Tier,
    pub(super) output_schema_version: u32,
    pub(super) output_shape_hash: u64,
}

/// Terminal target identity and negotiated HIR contract bound into [`PassPipelineFingerprintSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TerminalTargetFingerprintSpec {
    BuiltinHir {
        compiler_sha256: Sha256Hex,
        protocol_version: u32,
        schema_version: u32,
        shape_hash: u64,
    },
    ExternalEmitter {
        canonical_target: String,
        in_process: bool,
        emitter_sha256: Sha256Hex,
        protocol_version: u32,
        negotiated_tier: Tier,
        negotiated_family: WireFamily,
        negotiated_version: u32,
        supports_package: bool,
        supports_emit_library: bool,
        host_float_widen: bool,
        supports_rational: bool,
        package_omit_local_providers: bool,
        package_compact_hir: bool,
        output_extension: String,
        library_output_extension: Option<String>,
    },
}

/// Pipeline-level emission options bound into [`PassPipelineFingerprintSpec`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PassPipelineOptionsSpec {
    pub(super) package_mode: bool,
    pub(super) emit_library: bool,
    pub(super) host_float_widen: bool,
    pub(super) edition: Option<String>,
}

/// Complete ordered HIR pass pipeline specification used to compute a length-delimited
/// fingerprint (`None` when `stages` is empty).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PassPipelineFingerprintSpec {
    pub(super) host: HostHirIdentity,
    pub(super) stages: Vec<PassStageFingerprintSpec>,
    pub(super) terminal: TerminalTargetFingerprintSpec,
    pub(super) options: PassPipelineOptionsSpec,
    pub(super) dependency_digests: BTreeMap<String, Sha256Hex>,
}

/// Verified pre-execution state retained across a cold pass-emit run for drift-checked
/// output publication.
pub(super) struct PassCachePublishPlan {
    store_root: PathBuf,
    output_key: EmittedOutputKey,
    pre_input: PackageInputFingerprint,
    spec: PackageSpec,
    package_id: PackageInstanceId,
    config: radix::module::Config,
    external_binary_hashes: Vec<(PathBuf, Sha256Hex)>,
}

/// Outcome of probing the D4 pipeline-keyed output cache before frontend analysis or passes.
pub(super) enum PassCacheLookupOutcome {
    /// Verified output materialized to destination and any warnings replayed cleanly.
    Hit,
    /// Cache missed or bypassed; `publish_plan` is `Some` when cold publication is eligible.
    Miss {
        publish_plan: Option<PassCachePublishPlan>,
    },
}

/// Whether every stage in `plan` advertises `deterministic && cacheable`.
#[must_use]
pub(super) fn is_plan_cache_eligible(plan: &PassPlan) -> bool {
    if plan.is_empty() {
        return false;
    }
    plan.stages().iter().all(|stage| {
        plan.provider(stage)
            .is_some_and(|provider| provider.capabilities.is_cache_eligible())
    })
}

/// Compute the ordered, length-delimited SHA-256 fingerprint for `spec`.
///
/// Returns `Ok(None)` when `spec.stages` is empty so zero-pass keys remain 100%
/// byte-identical to pre-pass output cache keys.
pub(super) fn compute_pass_pipeline_fingerprint(
    spec: &PassPipelineFingerprintSpec,
) -> Result<Option<Sha256Hex>, String> {
    if spec.stages.is_empty() {
        return Ok(None);
    }

    let mut hasher = handroll::Sha256::new();
    hasher.update(PASS_PIPELINE_DOMAIN_V1);
    hasher.update(&spec.host.protocol_version.to_be_bytes());
    hasher.update(&spec.host.schema_version.to_be_bytes());
    hash_len_prefixed_str(&mut hasher, &spec.host.shape_hash_decimal());

    hasher.update(&(spec.stages.len() as u64).to_be_bytes());
    for stage in &spec.stages {
        stage
            .provider_sha256
            .validate("pass_cache.stage.provider_sha256")
            .map_err(|err| err.to_string())?;
        hasher.update(&(stage.stage_index as u64).to_be_bytes());
        hash_len_prefixed_str(&mut hasher, &stage.requested_name);
        hash_len_prefixed_str(&mut hasher, &stage.canonical_name);
        hasher.update(&[u8::from(stage.in_process)]);
        hash_len_prefixed_str(&mut hasher, stage.provider_sha256.as_str());
        hasher.update(&stage.protocol_version.to_be_bytes());
        hasher.update(&[
            u8::from(stage.supports_package),
            u8::from(stage.deterministic),
            u8::from(stage.cacheable),
        ]);
        hash_len_prefixed_str(&mut hasher, stage.input_tier.spelling());
        hasher.update(&stage.input_schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, &stage.input_shape_hash.to_string());
        hash_len_prefixed_str(&mut hasher, stage.output_tier.spelling());
        hasher.update(&stage.output_schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, &stage.output_shape_hash.to_string());
    }

    match &spec.terminal {
        TerminalTargetFingerprintSpec::BuiltinHir {
            compiler_sha256,
            protocol_version,
            schema_version,
            shape_hash,
        } => {
            compiler_sha256
                .validate("pass_cache.terminal.compiler_sha256")
                .map_err(|err| err.to_string())?;
            hasher.update(&[0]);
            hash_len_prefixed_str(&mut hasher, compiler_sha256.as_str());
            hasher.update(&protocol_version.to_be_bytes());
            hasher.update(&schema_version.to_be_bytes());
            hash_len_prefixed_str(&mut hasher, &shape_hash.to_string());
        }
        TerminalTargetFingerprintSpec::ExternalEmitter {
            canonical_target,
            in_process,
            emitter_sha256,
            protocol_version,
            negotiated_tier,
            negotiated_family,
            negotiated_version,
            supports_package,
            supports_emit_library,
            host_float_widen,
            supports_rational,
            package_omit_local_providers,
            package_compact_hir,
            output_extension,
            library_output_extension,
        } => {
            emitter_sha256
                .validate("pass_cache.terminal.emitter_sha256")
                .map_err(|err| err.to_string())?;
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, canonical_target);
            hasher.update(&[u8::from(*in_process)]);
            hash_len_prefixed_str(&mut hasher, emitter_sha256.as_str());
            hasher.update(&protocol_version.to_be_bytes());
            hash_len_prefixed_str(&mut hasher, negotiated_tier.spelling());
            let family_tag = match negotiated_family {
                WireFamily::Legacy => 0u8,
                WireFamily::Canonical => 1u8,
            };
            hasher.update(&[family_tag]);
            hasher.update(&negotiated_version.to_be_bytes());
            hasher.update(&[
                u8::from(*supports_package),
                u8::from(*supports_emit_library),
                u8::from(*host_float_widen),
                u8::from(*supports_rational),
                u8::from(*package_omit_local_providers),
                u8::from(*package_compact_hir),
            ]);
            hash_len_prefixed_str(&mut hasher, output_extension);
            hash_optional_str(&mut hasher, library_output_extension.as_deref());
        }
    }

    hasher.update(&[
        u8::from(spec.options.package_mode),
        u8::from(spec.options.emit_library),
        u8::from(spec.options.host_float_widen),
    ]);
    hash_optional_str(&mut hasher, spec.options.edition.as_deref());

    hasher.update(&(spec.dependency_digests.len() as u64).to_be_bytes());
    for (dep_key, dep_digest) in &spec.dependency_digests {
        dep_digest
            .validate("pass_cache.dependency_digest")
            .map_err(|err| err.to_string())?;
        hash_len_prefixed_str(&mut hasher, dep_key);
        hash_len_prefixed_str(&mut hasher, dep_digest.as_str());
    }

    Sha256Hex::parse("pass_cache.pipeline_fingerprint", hasher.finalize_hex())
        .map(Some)
        .map_err(|err| err.to_string())
}

/// Probe the pipeline-keyed output cache after full preflight (`plan_hir_pass_chain`) and
/// before any frontend analysis or pass execution.
pub(super) fn try_hit_pass_output_cache(
    args: &crate::cli::EmitArgs,
    plan: &PassPlan,
    terminal: &PlannedTerminalTarget,
    host_float_widen: bool,
    allow_entryless: bool,
) -> Result<PassCacheLookupOutcome, Failure> {
    if args.no_ir_cache {
        phase_counts::record_ir_cache_miss("bypassed");
        return Ok(PassCacheLookupOutcome::Miss { publish_plan: None });
    }

    let input = args.input.first().map_or("-", String::as_str);
    if input == "-" {
        phase_counts::set_ir_cache_enabled(true);
        phase_counts::record_ir_cache_miss("stdin_bypassed");
        return Ok(PassCacheLookupOutcome::Miss { publish_plan: None });
    }

    if !is_plan_cache_eligible(plan) {
        phase_counts::set_ir_cache_enabled(true);
        phase_counts::record_ir_cache_miss("uncacheable_pass");
        return Ok(PassCacheLookupOutcome::Miss { publish_plan: None });
    }

    phase_counts::set_ir_cache_enabled(true);

    let publish_plan = match build_pass_cache_publish_plan(
        args,
        plan,
        terminal,
        host_float_widen,
        allow_entryless,
    ) {
        Ok(Some(publish_plan)) => publish_plan,
        Ok(None) => {
            phase_counts::record_ir_cache_miss("pass_cache_ineligible");
            return Ok(PassCacheLookupOutcome::Miss { publish_plan: None });
        }
        Err(PassCachePlanError::Collision(failure)) => return Err(failure),
        Err(PassCachePlanError::Ineligible(reason)) => {
            phase_counts::record_ir_cache_miss(reason);
            return Ok(PassCacheLookupOutcome::Miss { publish_plan: None });
        }
    };

    let v2_store = V2Store::new(&publish_plan.store_root);
    let lease = match v2_store.acquire_lifetime_shared() {
        Ok(Some(lease)) => lease,
        Ok(None) => {
            phase_counts::record_ir_cache_miss("output_store_absent");
            return Ok(PassCacheLookupOutcome::Miss {
                publish_plan: Some(publish_plan),
            });
        }
        Err(_) => {
            phase_counts::record_ir_cache_miss("output_lock_unavailable");
            return Ok(PassCacheLookupOutcome::Miss {
                publish_plan: Some(publish_plan),
            });
        }
    };

    let verified = match ir_cache_output::try_load_verified_output(
        &publish_plan.store_root,
        &publish_plan.output_key,
    ) {
        Ok(Some(verified)) => verified,
        Ok(None) => {
            drop(lease);
            phase_counts::record_ir_cache_miss("output_cache_miss");
            return Ok(PassCacheLookupOutcome::Miss {
                publish_plan: Some(publish_plan),
            });
        }
        Err(_) => {
            drop(lease);
            phase_counts::record_ir_cache_miss("output_cache_corrupt");
            return Ok(PassCacheLookupOutcome::Miss {
                publish_plan: Some(publish_plan),
            });
        }
    };

    if verified.bundle_stdout.is_some() || verified.files.len() != 1 {
        drop(lease);
        phase_counts::record_ir_cache_miss("output_cache_record_invalid");
        return Ok(PassCacheLookupOutcome::Miss {
            publish_plan: Some(publish_plan),
        });
    }

    ir_cache_output::materialize_emit_output(&verified, args.output.as_deref())?;
    if let Some(replay) = &verified.diagnostic_replay_stderr {
        let mut stderr = std::io::stderr();
        if let Err(err) = stderr.write_all(replay)
            && err.kind() != std::io::ErrorKind::BrokenPipe
        {
            drop(lease);
            return Err(Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot write cached diagnostics: {err}"),
            ));
        }
    }
    drop(lease);
    phase_counts::record_ir_cache_hit();
    Ok(PassCacheLookupOutcome::Hit)
}

/// Fail-open atomic publication of a successfully emitted pass-pipeline artifact.
///
/// Re-captures inputs and re-hashes every external executable first so any mid-run drift
/// aborts publication cleanly. Never modifies base HIR generations or heads.
pub(super) fn publish_pass_output(
    plan: &PassCachePublishPlan,
    output_bytes: &[u8],
    warning_replay_stderr: Option<&[u8]>,
) {
    let Some(replay_bytes) = warning_replay_stderr else {
        return;
    };
    let Ok(post_input) =
        capture_package_input_fingerprint(&plan.spec, &plan.package_id, &plan.config)
    else {
        return;
    };
    if post_input != plan.pre_input {
        return;
    }
    for (exe_path, expected_sha) in &plan.external_binary_hashes {
        let Ok(current_sha) =
            compute_external_executable_sha256(exe_path, "pass_cache.post_exe_sha256")
        else {
            return;
        };
        if &current_sha != expected_sha {
            return;
        }
    }

    let entry = OutputFileInput {
        rel_path: PRIMARY_OUTPUT_REL_PATH,
        bytes: output_bytes,
        unix_mode: None,
    };
    let replay_opt = (!replay_bytes.is_empty()).then_some(replay_bytes);
    drop(ir_cache_output::publish_emitted_output_with_warning_replay(
        &plan.store_root,
        &plan.output_key,
        &[entry],
        None,
        Some(PRIMARY_OUTPUT_REL_PATH),
        replay_opt,
    ));
}

enum PassCachePlanError {
    Collision(Failure),
    Ineligible(String),
}

fn build_pass_cache_publish_plan(
    args: &crate::cli::EmitArgs,
    plan: &PassPlan,
    terminal: &PlannedTerminalTarget,
    host_float_widen: bool,
    allow_entryless: bool,
) -> Result<Option<PassCachePublishPlan>, PassCachePlanError> {
    if args.cache
        || args.with_tests
        || args.experimental_bfab
        || args.asm
        || args.format
        || args.linter
        || args.out_dir.is_some()
        || args.hir_format.is_some()
    {
        return Ok(None);
    }

    let input = args
        .input
        .first()
        .ok_or_else(|| PassCachePlanError::Ineligible("missing_input".to_owned()))?;
    let abs_input = faber_cli::package::absolutize_path(Path::new(input));
    let spec = if !plan.package() && args.routing.no_package {
        radix::program::discovery::standalone_spec_for_file(&abs_input)
    } else {
        faber_cli::package::discover_package(&abs_input)
            .map_err(|_| PassCachePlanError::Ineligible("discovery_failed".to_owned()))?
    };

    let (package_id, _pkg_name, _pkg_kind, edition) = ir_cache_driver::package_identity(&spec)
        .map_err(|_| PassCachePlanError::Ineligible("package_identity_failed".to_owned()))?;

    let (config, diag_locale_pack) = if plan.package() {
        (
            emitter_package::package_analysis_config(
                &abs_input,
                args.library.library_home.as_deref(),
            ),
            None,
        )
    } else {
        let file_path = Some(abs_input.as_path());
        emit_hir::resolve_pass_input_config(args, file_path)
            .map_err(|_| PassCachePlanError::Ineligible("config_resolution_failed".to_owned()))?
    };

    let pre_input = capture_package_input_fingerprint(&spec, &package_id, &config)
        .map_err(PassCachePlanError::Ineligible)?;

    if has_untracked_imports_in_fingerprint(&spec, &pre_input) {
        return Err(PassCachePlanError::Ineligible(
            "untracked_imports".to_owned(),
        ));
    }

    if let Some(output_path) = args.output.as_deref() {
        check_output_collisions(&spec.package_root, &config, &pre_input, output_path)
            .map_err(PassCachePlanError::Collision)?;
    }

    let emit_library = match terminal {
        PlannedTerminalTarget::BuiltinHir => false,
        PlannedTerminalTarget::ExternalEmitter { capabilities, .. } => {
            args.emit_library && capabilities.supports_emit_library
        }
    };

    let dependency_digests = collect_dependency_digests(&pre_input);
    let (pipeline_spec, emitter_sha256, external_binary_hashes) =
        build_pipeline_fingerprint_spec_from_plan(
            plan,
            terminal,
            emit_library,
            host_float_widen,
            Some(edition.as_str()),
            dependency_digests,
        )
        .map_err(PassCachePlanError::Ineligible)?;

    let Some(pass_pipeline_fingerprint) = compute_pass_pipeline_fingerprint(&pipeline_spec)
        .map_err(PassCachePlanError::Ineligible)?
    else {
        return Ok(None);
    };

    let exact_key_digest = compute_pass_input_key_digest(
        &package_id,
        &pre_input,
        &edition,
        &config,
        args,
        diag_locale_pack.as_ref(),
        plan.package(),
        allow_entryless,
    )
    .map_err(PassCachePlanError::Ineligible)?;

    let (canonical_target, output_extension) = match terminal {
        PlannedTerminalTarget::BuiltinHir => ("hir".to_owned(), String::new()),
        PlannedTerminalTarget::ExternalEmitter {
            canonical_target,
            capabilities,
            ..
        } => (
            canonical_target.clone(),
            capabilities.output_extension.clone(),
        ),
    };

    let options = OutputTargetOptions {
        target: canonical_target,
        route: PackageRouteKind::Emit,
        verb: "emit".to_owned(),
        files_bundle: false,
        runnable: false,
        output_extension,
        emit_library,
        browser_glue: false,
        entry_file_name: None,
        experimental_bfab: false,
        with_tests: false,
        pass_pipeline_fingerprint: Some(pass_pipeline_fingerprint),
    };

    let output_key = EmittedOutputKey::compute(exact_key_digest, emitter_sha256, options)
        .map_err(PassCachePlanError::Ineligible)?;

    Ok(Some(PassCachePublishPlan {
        store_root: ir_cache_driver::cache_store_root(&spec.package_root),
        output_key,
        pre_input,
        spec,
        package_id,
        config,
        external_binary_hashes,
    }))
}

pub(super) fn build_pipeline_fingerprint_spec_from_plan(
    plan: &PassPlan,
    terminal: &PlannedTerminalTarget,
    emit_library: bool,
    host_float_widen: bool,
    edition: Option<&str>,
    dependency_digests: BTreeMap<String, Sha256Hex>,
) -> Result<
    (
        PassPipelineFingerprintSpec,
        Sha256Hex,
        Vec<(PathBuf, Sha256Hex)>,
    ),
    String,
> {
    let mut current_exe_sha256: Option<Sha256Hex> = None;
    let mut provider_digests: BTreeMap<usize, Sha256Hex> = BTreeMap::new();
    let mut external_binary_hashes: Vec<(PathBuf, Sha256Hex)> = Vec::new();
    let mut seen_external_paths: BTreeSet<PathBuf> = BTreeSet::new();

    let mut stages = Vec::with_capacity(plan.stages().len());
    for stage in plan.stages() {
        let provider = plan.provider(stage).ok_or_else(|| {
            format!(
                "missing provider index {} for stage `{}`",
                stage.provider_index, stage.requested_name
            )
        })?;
        let provider_sha256 = if let Some(cached) = provider_digests.get(&stage.provider_index) {
            cached.clone()
        } else {
            let digest = if provider.identity.in_process {
                let exe_sha = get_or_compute_current_exe_sha256(&mut current_exe_sha256)?;
                compute_in_process_pass_digest(&provider.identity, &exe_sha)?
            } else {
                let exe_sha = compute_external_executable_sha256(
                    &provider.identity.path,
                    "pass_cache.provider_sha256",
                )?;
                if seen_external_paths.insert(provider.identity.path.clone()) {
                    external_binary_hashes.push((provider.identity.path.clone(), exe_sha.clone()));
                }
                exe_sha
            };
            provider_digests.insert(stage.provider_index, digest.clone());
            digest
        };

        let caps = &provider.capabilities;
        stages.push(PassStageFingerprintSpec {
            stage_index: stage.stage_index,
            requested_name: stage.requested_name.clone(),
            canonical_name: provider.identity.name.clone(),
            in_process: provider.identity.in_process,
            provider_sha256,
            protocol_version: caps.protocol_version,
            supports_package: caps.supports_package,
            deterministic: caps.deterministic,
            cacheable: caps.cacheable,
            input_tier: caps.input.tier,
            input_schema_version: caps.input.schema_version,
            input_shape_hash: caps.input.shape_hash,
            output_tier: caps.output.tier,
            output_schema_version: caps.output.schema_version,
            output_shape_hash: caps.output.shape_hash,
        });
    }

    let host = plan.host();
    let (terminal_spec, emitter_sha256) = match terminal {
        PlannedTerminalTarget::BuiltinHir => {
            let exe_sha = get_or_compute_current_exe_sha256(&mut current_exe_sha256)?;
            let terminal_digest = compute_builtin_hir_terminal_digest(&exe_sha)?;
            (
                TerminalTargetFingerprintSpec::BuiltinHir {
                    compiler_sha256: terminal_digest.clone(),
                    protocol_version: host.protocol_version,
                    schema_version: host.schema_version,
                    shape_hash: host.shape_hash,
                },
                terminal_digest,
            )
        }
        PlannedTerminalTarget::ExternalEmitter {
            canonical_target,
            identity,
            capabilities,
            negotiated_hir,
        } => {
            let emitter_sha256 = ir_cache_output::compute_emitter_sha256(&identity.path)?;
            if !identity.in_process && seen_external_paths.insert(identity.path.clone()) {
                external_binary_hashes.push((identity.path.clone(), emitter_sha256.clone()));
            }
            (
                TerminalTargetFingerprintSpec::ExternalEmitter {
                    canonical_target: canonical_target.clone(),
                    in_process: identity.in_process,
                    emitter_sha256: emitter_sha256.clone(),
                    protocol_version: capabilities.protocol_version,
                    negotiated_tier: negotiated_hir.tier,
                    negotiated_family: negotiated_hir.family,
                    negotiated_version: negotiated_hir.version,
                    supports_package: capabilities.supports_package,
                    supports_emit_library: capabilities.supports_emit_library,
                    host_float_widen: capabilities.host_float_widen,
                    supports_rational: capabilities.supports_rational,
                    package_omit_local_providers: capabilities.package_omit_local_providers,
                    package_compact_hir: capabilities.package_compact_hir,
                    output_extension: capabilities.output_extension.clone(),
                    library_output_extension: capabilities.library_output_extension.clone(),
                },
                emitter_sha256,
            )
        }
    };

    let spec = PassPipelineFingerprintSpec {
        host,
        stages,
        terminal: terminal_spec,
        options: PassPipelineOptionsSpec {
            package_mode: plan.package(),
            emit_library,
            host_float_widen,
            edition: edition.map(str::to_owned),
        },
        dependency_digests,
    };
    Ok((spec, emitter_sha256, external_binary_hashes))
}

fn get_or_compute_current_exe_sha256(cache: &mut Option<Sha256Hex>) -> Result<Sha256Hex, String> {
    if let Some(digest) = cache {
        return Ok(digest.clone());
    }
    let exe_path = std::env::current_exe()
        .map_err(|err| format!("cannot resolve current compiler executable path: {err}"))?;
    let digest = compute_external_executable_sha256(&exe_path, "pass_cache.current_exe_sha256")?;
    *cache = Some(digest.clone());
    Ok(digest)
}

pub(super) fn compute_external_executable_sha256(
    exe_path: &Path,
    label: &'static str,
) -> Result<Sha256Hex, String> {
    let meta = fs::metadata(exe_path)
        .map_err(|err| format!("cannot stat executable `{}`: {err}", exe_path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "executable `{}` is not a regular file",
            exe_path.display()
        ));
    }
    let mut file = File::open(exe_path)
        .map_err(|err| format!("cannot open executable `{}`: {err}", exe_path.display()))?;
    let mut hasher = handroll::Sha256::new();
    let mut buf = [0u8; HASH_READ_BUFFER_LEN];
    loop {
        let read = file
            .read(&mut buf)
            .map_err(|err| format!("cannot read executable `{}`: {err}", exe_path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Sha256Hex::parse(label, hasher.finalize_hex()).map_err(|err| err.to_string())
}

pub(super) fn compute_in_process_pass_digest(
    identity: &PassProviderIdentity,
    current_exe_sha256: &Sha256Hex,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(IN_PROCESS_PASS_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher, current_exe_sha256.as_str());
    hash_optional_str(
        &mut hasher,
        ir_cache_driver::producer_build_identity().as_deref(),
    );
    hash_len_prefixed_str(&mut hasher, &identity.path.to_string_lossy());
    hash_len_prefixed_str(&mut hasher, &identity.name);
    Sha256Hex::parse(
        "pass_cache.in_process_provider_sha256",
        hasher.finalize_hex(),
    )
    .map_err(|err| err.to_string())
}

pub(super) fn compute_builtin_hir_terminal_digest(
    current_exe_sha256: &Sha256Hex,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(BUILTIN_HIR_TERMINAL_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher, current_exe_sha256.as_str());
    hash_optional_str(
        &mut hasher,
        ir_cache_driver::producer_build_identity().as_deref(),
    );
    Sha256Hex::parse("pass_cache.builtin_hir_sha256", hasher.finalize_hex())
        .map_err(|err| err.to_string())
}

fn capture_package_input_fingerprint(
    spec: &PackageSpec,
    package_id: &PackageInstanceId,
    config: &radix::module::Config,
) -> Result<PackageInputFingerprint, String> {
    let resolver = faber_cli::package::library_resolver_for_package(config, &spec.package_root)
        .map_err(|_| "library_resolver_failed".to_owned())?;
    let norma_identity = ir_cache_driver::resolve_norma_identity(&resolver)?;
    let base_ctx = InputCaptureContext {
        package: package_id,
        spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: norma_identity.clone(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &[],
    };
    let base_input = PackageInputFingerprint::capture(&base_ctx).map_err(|err| err.to_string())?;
    let pre_observed = ir_cache_driver::prescan_library_imports(spec, &base_input, &resolver)
        .map_err(|err| err.to_string())?;
    if pre_observed.is_empty() {
        return Ok(base_input);
    }
    let full_ctx = InputCaptureContext {
        package: package_id,
        spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &pre_observed,
    };
    PackageInputFingerprint::capture(&full_ctx).map_err(|err| err.to_string())
}

fn check_output_collisions(
    package_root: &Path,
    config: &radix::module::Config,
    fingerprint: &PackageInputFingerprint,
    output_path: &Path,
) -> Result<(), Failure> {
    for rel in fingerprint.source_files.keys() {
        emitter_plugin::check_build_collision(output_path, &package_root.join(rel))?;
    }
    if let Ok(resolver) = faber_cli::package::library_resolver_for_package(config, package_root) {
        for edge in &fingerprint.resolved_imports {
            if let radix::program::ir_cache::ImportTargetIdentity::Library {
                provider,
                interface_rel_path,
                ..
            } = &edge.target
                && let Some(library) = fingerprint.selected_libraries.get(provider)
            {
                if let Ok(Some(resolved)) = resolver.resolve(&edge.specifier) {
                    emitter_plugin::check_build_collision(output_path, &resolved.interface_path)?;
                } else if Path::new(&library.root_path).is_absolute() {
                    let interface_path = PathBuf::from(&library.root_path).join(interface_rel_path);
                    emitter_plugin::check_build_collision(output_path, &interface_path)?;
                }
            }
        }
    }
    Ok(())
}

fn collect_dependency_digests(
    fingerprint: &PackageInputFingerprint,
) -> BTreeMap<String, Sha256Hex> {
    let mut deps = BTreeMap::new();
    for edge in &fingerprint.resolved_imports {
        if let Some(digest) = &edge.target_content_digest {
            deps.insert(
                format!(
                    "import::{}::{}",
                    edge.from_module.source_path, edge.specifier
                ),
                digest.clone(),
            );
        }
    }
    for (provider, library) in &fingerprint.selected_libraries {
        for (rel, digest) in &library.source_files {
            deps.insert(format!("lib::{provider}::{rel}"), digest.clone());
        }
    }
    for (path, state) in &fingerprint.package_data_files {
        if let radix::program::ir_cache::FileStateDigest::Present { sha256 } = state {
            deps.insert(format!("data::{path}"), sha256.clone());
        }
    }
    for (mount_name, mount) in &fingerprint.templates {
        for (rel, sha256) in &mount.files {
            deps.insert(format!("template::{mount_name}::{rel}"), sha256.clone());
        }
    }
    deps
}

#[allow(clippy::too_many_arguments)]
fn compute_pass_input_key_digest(
    package_id: &PackageInstanceId,
    pre_input: &PackageInputFingerprint,
    edition: &str,
    config: &radix::module::Config,
    args: &crate::cli::EmitArgs,
    diag_locale_pack: Option<&radix::module::locale::LocalePack>,
    package_mode: bool,
    allow_entryless: bool,
) -> Result<Sha256Hex, String> {
    let code_pack_owned;
    let code_pack = match config.locale_pack.as_ref() {
        Some(pack) => pack,
        None => {
            code_pack_owned = faber_cli::package::embedded_conversion_locale_pack(
                faber_cli::package::DEFAULT_CODE_LOCALE,
            )
            .map_err(|diag| format!("cannot load default locale pack: {}", diag.message))?;
            &code_pack_owned
        }
    };
    let reader_name = args
        .source
        .locale
        .as_deref()
        .unwrap_or(faber_cli::package::DEFAULT_CODE_LOCALE);
    let reader_fp = ReaderPackFingerprint::from_pack(
        reader_name,
        code_pack,
        args.source.locale.is_some(),
        config.identity_library_member_surfaces,
    )
    .map_err(|err| err.to_string())?;

    let mode_policy = ModeAndLintPolicy {
        command_mode: CommandMode::Emit,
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
    let mode_json = serde_json::to_vec(&mode_policy)
        .map_err(|err| format!("cannot serialize mode policy: {err}"))?;

    let mut hasher = handroll::Sha256::new();
    hasher.update(PASS_INPUT_KEY_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher, &package_id.canonical_label());
    hash_len_prefixed_str(&mut hasher, pre_input.digest.as_str());
    hash_len_prefixed_str(&mut hasher, edition);
    hasher.update(&[
        u8::from(package_mode),
        u8::from(allow_entryless),
        u8::from(args.routing.no_package),
        u8::from(args.diagnostics.no_diagnostics),
    ]);
    hash_len_prefixed_str(&mut hasher, &reader_fp.locale_name);
    hash_len_prefixed_str(&mut hasher, reader_fp.rows_digest.as_str());
    hasher.update(&[
        u8::from(reader_fp.explicit_selection),
        u8::from(reader_fp.identity_library_member_surfaces),
    ]);

    hash_optional_str(&mut hasher, args.diagnostics.diagnostics_locale.as_deref());
    match diag_locale_pack {
        Some(pack) => {
            let name = args
                .diagnostics
                .diagnostics_locale
                .as_deref()
                .unwrap_or(faber_cli::package::DEFAULT_CODE_LOCALE);
            let fp = ReaderPackFingerprint::from_pack(
                name,
                pack,
                args.diagnostics.diagnostics_locale.is_some(),
                config.identity_library_member_surfaces,
            )
            .map_err(|err| err.to_string())?;
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, &fp.locale_name);
            hash_len_prefixed_str(&mut hasher, fp.rows_digest.as_str());
        }
        None => hasher.update(&[0]),
    }

    hasher.update(&(mode_json.len() as u64).to_be_bytes());
    hasher.update(&mode_json);
    hasher.update(&[
        u8::from(config.deny_kernel_tiers),
        u8::from(config.deterministic_kernels),
        u8::from(config.providers_none),
        u8::from(config.no_fuse),
        u8::from(config.preserve_imported_param_access_markers),
        u8::from(config.allow_bodyless_functions),
    ]);
    hash_len_prefixed_str(&mut hasher, &format!("{:?}", config.device_mode));
    hash_len_prefixed_str(&mut hasher, &format!("{:?}", config.kernel_lowering));
    hash_len_prefixed_str(
        &mut hasher,
        &format!("{:?}", config.cross_module_numeric_specialize),
    );
    match config.stream_chunk_bytes {
        Some(chunk) => {
            hasher.update(&[1]);
            hasher.update(&chunk.get().to_be_bytes());
        }
        None => hasher.update(&[0]),
    }

    hash_len_prefixed_str(&mut hasher, env!("CARGO_PKG_VERSION"));
    hash_optional_str(
        &mut hasher,
        ir_cache_driver::producer_build_identity().as_deref(),
    );
    let features = ir_cache_driver::compiled_features();
    hasher.update(&(features.len() as u64).to_be_bytes());
    for feature in &features {
        hash_len_prefixed_str(&mut hasher, feature);
    }

    Sha256Hex::parse("pass_cache.exact_key_digest", hasher.finalize_hex())
        .map_err(|err| err.to_string())
}

fn has_untracked_imports_in_fingerprint(
    spec: &PackageSpec,
    fingerprint: &PackageInputFingerprint,
) -> bool {
    let check_all_siblings = !spec.manifest_backed && spec.explicit_file_input;
    for rel in fingerprint.source_files.keys() {
        let path = spec.package_root.join(rel);
        let Ok(bytes) = fs::read(&path) else {
            return true;
        };
        let base_dir = path.parent().unwrap_or(spec.package_root.as_path());
        if has_untracked_local_import_candidate(&bytes, base_dir, check_all_siblings) {
            return true;
        }
    }
    for (name, mount) in &fingerprint.templates {
        if !mount.exists {
            continue;
        }
        let Some(root) = spec.templates.get(name) else {
            return true;
        };
        for rel in mount.files.keys() {
            let path = root.join(rel);
            let Ok(bytes) = fs::read(&path) else {
                return true;
            };
            let base_dir = path.parent().unwrap_or(root);
            if has_untracked_local_import_candidate(&bytes, base_dir, false) {
                return true;
            }
        }
    }
    false
}

fn has_untracked_local_import_candidate(
    bytes: &[u8],
    base_dir: &Path,
    check_all_siblings: bool,
) -> bool {
    let mut idx = 0;
    let mut at_line_start = true;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b == b'\n' {
            at_line_start = true;
            idx += 1;
            continue;
        }
        if at_line_start && (b == b' ' || b == b'\t' || b == b'\r') {
            idx += 1;
            continue;
        }
        if at_line_start && b == b'#' {
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        at_line_start = false;
        if b == b'"' {
            idx += 1;
            let start = idx;
            let mut has_escape = false;
            while idx < bytes.len() && bytes[idx] != b'"' {
                if bytes[idx] == b'\\' {
                    has_escape = true;
                    idx = idx.saturating_add(2).min(bytes.len());
                    continue;
                }
                idx += 1;
            }
            if !has_escape
                && idx < bytes.len()
                && let Ok(candidate) = std::str::from_utf8(&bytes[start..idx])
                && is_untracked_import_literal(candidate, base_dir, check_all_siblings)
            {
                return true;
            }
            if idx < bytes.len() {
                idx += 1;
            }
            continue;
        }
        idx += 1;
    }
    false
}

fn is_untracked_import_literal(candidate: &str, base_dir: &Path, check_all_siblings: bool) -> bool {
    if candidate.is_empty()
        || candidate.contains('\0')
        || candidate.contains('\n')
        || candidate.contains('\r')
    {
        return false;
    }
    if candidate.starts_with("../") || candidate.contains("/../") {
        return true;
    }
    if !check_all_siblings {
        return false;
    }
    if candidate.starts_with("./")
        || candidate.starts_with('§')
        || Path::new(candidate)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("fab"))
    {
        return true;
    }
    if candidate.contains(':') || candidate.starts_with('/') {
        return false;
    }
    let target = base_dir.join(candidate);
    target.with_extension("fab").is_file()
        || target.join("main.fab").is_file()
        || target.join("mod.fab").is_file()
}

fn hash_optional_str(hasher: &mut handroll::Sha256, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, text);
        }
        None => hasher.update(&[0]),
    }
}
