//! Pre-analysis L1 executable output cache for `faber build --target clif` (`#894`).
//!
//! Reuses the shared `target/faber/ir/v2/outputs/` store (Zstd-1 `FBRB` blobs, atomic
//! [`radix::program::ir_cache::V2BudgetReservation`], and independent inode materialization
//! preserving executable `unix_mode`, zero `sync_all()`, zero hardlinks) under protected route
//! `clif-build` (coexisting cleanly with `clif-mir` L2 MIR cache generations).
//!
//! Strict fail-closed invariants (`0` false hits):
//! - Binds complete `PackageInputFingerprint` (local `.fab` sources, `faber.toml`, lockfiles,
//!   package data files, templates, imported libraries, Norma identity, negative lookups),
//!   full policy/diagnostic/locale/lowering options, compiler version + `FABER_BUILD_COMMIT` +
//!   compiled features, host target triple & arch/OS, embedded `faber-host-clif` runtime archive
//!   SHA-256 digest, linker executable SHA-256 + flags + linker-affecting env vars, and
//!   executable basename (which macOS `cc` embeds into the Mach-O ad-hoc signature and UUID).
//! - Fails closed (skips L1) for `--no-ir-cache`, `--no-package`, stdin (`-`), manifestless
//!   single-file builds, missing `FABER_BUILD_COMMIT`, unavailable embedded runtime/linker,
//!   diagnostic/locale/manifest resolution errors, and any warning-bearing or error-bearing build
//!   (never publishing without a complete replay record).
//! - Warm hits acquire a read-only `LifetimeSharedLease`, verify every digest, materialize an
//!   independent executable inode preserving `unix_mode`, and perform **zero** cache mutations
//!   (safe on `chmod 0555`/`0444` stores).
//! - Cold publication checks for mid-build input drift before writing and is strictly fail-open.

use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use faber_cli::package::ClifBuildOutputSummary;
use radix::module::codegen::Target;
use radix::module::driver::DiagnosticPolicy;
use radix::program::discovery::PackageSpec;
use radix::program::ir_cache::{
    InputCaptureContext, ModeAndLintPolicy, PackageInputFingerprint, PackageRouteKind,
    ReaderPackFingerprint, Sha256Hex, V2Store,
};

use super::ir_cache_driver;
use super::ir_cache_output::{self, EmittedOutputKey, OutputFileInput, OutputTargetOptions};

const CLIF_TARGET_NAME: &str = "clif";
const CLIF_BUILD_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.clif-build-key.v1\0";
const CLIF_EMITTER_IDENTITY_DOMAIN_V1: &[u8] = b"faber.ir-cache.clif-emitter-identity.v1\0";

/// Request inputs describing one `faber build --target clif` invocation for L1 lookup/publish.
#[allow(clippy::struct_excessive_bools)] // WHY: each bool is an independent CLI flag affecting build output or diagnostics.
pub(super) struct ClifL1BuildRequest<'a> {
    pub(super) input: &'a str,
    pub(super) out_dir: &'a Path,
    pub(super) out_dir_explicit: bool,
    pub(super) package_flag: bool,
    pub(super) no_package: bool,
    pub(super) release: bool,
    pub(super) safe: bool,
    pub(super) deterministic: bool,
    pub(super) format: bool,
    pub(super) linter: bool,
    pub(super) threads: Option<u32>,
    pub(super) device_mode: radix::module::DeviceMode,
    pub(super) diagnostic_policy: &'a DiagnosticPolicy,
    pub(super) no_diagnostics: bool,
    pub(super) locale: Option<&'a str>,
    pub(super) diagnostics_locale: Option<&'a str>,
    pub(super) library_home: Option<&'a Path>,
    pub(super) linker: Option<&'a Path>,
}

/// Verified pre-build plan retained across a cold CLIF miss for drift-checked L1 publication.
pub(super) struct ClifL1Plan {
    store_root: PathBuf,
    output_key: EmittedOutputKey,
    dest_dir: PathBuf,
    dest_executable_path: PathBuf,
    exe_file_name: String,
    pre_input: PackageInputFingerprint,
    spec: PackageSpec,
    package_id: radix::program::ir_cache::PackageInstanceId,
    config: radix::module::Config,
}

/// Outcome of probing the L1 CLIF executable output cache before `cmd_build`.
pub(super) enum ClifL1LookupOutcome {
    /// Verified executable materialized at `executable_path` with zero compiler/linker work.
    Hit {
        executable_path: PathBuf,
        rendered_warnings: Option<Vec<u8>>,
    },
    /// Cache miss or fail-closed skip; `plan` is populated when eligible to publish post-build.
    Miss {
        plan: Option<ClifL1Plan>,
        reason: String,
    },
}

/// Attempt a zero-write, pre-analysis L1 executable cache hit for `faber build --target clif`.
pub(super) fn try_hit_clif_build_l1(req: &ClifL1BuildRequest<'_>) -> ClifL1LookupOutcome {
    let plan = match build_clif_l1_plan(req) {
        Ok(plan) => plan,
        Err(reason) => {
            return ClifL1LookupOutcome::Miss { plan: None, reason };
        }
    };

    if plan.dest_executable_path.is_dir() {
        return ClifL1LookupOutcome::Miss {
            plan: None,
            reason: "output_path_is_directory".to_owned(),
        };
    }

    let v2_store = V2Store::new(&plan.store_root);
    let lease = match v2_store.acquire_lifetime_shared() {
        Ok(Some(lease)) => lease,
        Ok(None) => {
            return ClifL1LookupOutcome::Miss {
                plan: Some(plan),
                reason: "clif_l1_store_absent".to_owned(),
            };
        }
        Err(_) => {
            return ClifL1LookupOutcome::Miss {
                plan: Some(plan),
                reason: "clif_l1_lock_unavailable".to_owned(),
            };
        }
    };

    let verified =
        match ir_cache_output::try_load_verified_output(&plan.store_root, &plan.output_key) {
            Ok(Some(verified)) => verified,
            Ok(None) => {
                drop(lease);
                return ClifL1LookupOutcome::Miss {
                    plan: Some(plan),
                    reason: "clif_l1_miss".to_owned(),
                };
            }
            Err(_) => {
                drop(lease);
                return ClifL1LookupOutcome::Miss {
                    plan: Some(plan),
                    reason: "clif_l1_corrupt".to_owned(),
                };
            }
        };

    if !is_valid_clif_verified_output(&verified, &plan.exe_file_name) {
        drop(lease);
        return ClifL1LookupOutcome::Miss {
            plan: Some(plan),
            reason: "clif_l1_record_invalid".to_owned(),
        };
    }

    let materialized = match ir_cache_output::materialize_build_output(
        &verified,
        &plan.dest_dir,
        CLIF_TARGET_NAME,
        plan.output_key.options.output_extension.as_str(),
    ) {
        Ok(path) => path,
        Err(_) => {
            drop(lease);
            return ClifL1LookupOutcome::Miss {
                plan: Some(plan),
                reason: "clif_l1_materialize_failed".to_owned(),
            };
        }
    };
    drop(lease);

    ClifL1LookupOutcome::Hit {
        executable_path: materialized,
        rendered_warnings: verified.diagnostic_replay_stderr,
    }
}

/// Fail-open publication of a freshly linked, error-free, drift-free CLIF binary.
///
/// Warning-bearing builds are published only when `summary.rendered_warnings` contains the
/// complete, replayable stderr output produced by the cold build.
pub(super) fn publish_clif_build_l1(plan: &ClifL1Plan, summary: &ClifBuildOutputSummary) {
    if !summary.is_package
        || summary.error_count > 0
        || summary.executable_path != plan.dest_executable_path
    {
        return;
    }
    if summary.has_diagnostics
        && (summary.warning_count == 0 || summary.rendered_warnings.is_none())
    {
        return;
    }

    // Re-capture live inputs to reject any mid-build source, manifest, library, or Norma drift.
    let Ok(post_input) = capture_clif_package_inputs(&plan.spec, &plan.package_id, &plan.config)
    else {
        return;
    };
    if post_input != plan.pre_input {
        return;
    }

    let Ok(exe_bytes) = std::fs::read(&summary.executable_path) else {
        return;
    };
    let unix_mode = read_executable_unix_mode(&summary.executable_path);
    let file_input = OutputFileInput {
        rel_path: &plan.exe_file_name,
        bytes: &exe_bytes,
        unix_mode,
    };
    drop(ir_cache_output::publish_emitted_output_with_warning_replay(
        &plan.store_root,
        &plan.output_key,
        &[file_input],
        None,
        Some(&plan.exe_file_name),
        summary.rendered_warnings.as_deref().map(str::as_bytes),
    ));
}

fn is_valid_clif_verified_output(
    verified: &ir_cache_output::VerifiedEmittedOutput,
    expected_exe_name: &str,
) -> bool {
    if verified.bundle_stdout.is_some() || verified.files.len() != 1 {
        return false;
    }
    let (meta, _bytes) = &verified.files[0];
    if meta.rel_path != expected_exe_name {
        return false;
    }
    #[cfg(unix)]
    {
        if !meta.unix_mode.is_some_and(|mode| mode & 0o111 != 0) {
            return false;
        }
    }
    true
}

#[cfg(unix)]
fn read_executable_unix_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path).ok()?.permissions().mode() & 0o7777;
    if mode & 0o111 == 0 {
        return None;
    }
    Some(mode)
}

#[cfg(not(unix))]
fn read_executable_unix_mode(_path: &Path) -> Option<u32> {
    None
}

fn build_clif_l1_plan(req: &ClifL1BuildRequest<'_>) -> Result<ClifL1Plan, String> {
    if req.no_package || req.input == "-" {
        return Err("clif_l1_ineligible_input".to_owned());
    }
    let Some(build_identity) = ir_cache_driver::producer_build_identity() else {
        return Err("clif_l1_unknown_build_identity".to_owned());
    };
    let raw_input_path = Path::new(req.input);
    let is_package = faber_cli::package::use_package_compiler_for_build(
        Target::MirClif,
        raw_input_path,
        req.package_flag,
    );
    if !is_package {
        return Err("clif_l1_single_file".to_owned());
    }

    let input_path = faber_cli::package::absolutize_path(raw_input_path);
    let spec = faber_cli::package::discover_package(&input_path)
        .map_err(|_| "clif_l1_discovery_failed".to_owned())?;
    if spec.explicit_file_input && !spec.manifest_backed {
        return Err("clif_l1_manifestless_file".to_owned());
    }

    let (package_id, _name, _kind, edition) = ir_cache_driver::package_identity(&spec)?;
    let (host_triple, runtime_sha256) = faber_cli::package::host_triple_and_runtime_digest()
        .map_err(|_| "clif_l1_runtime_unavailable".to_owned())?;
    let effective_linker = faber_cli::package::resolve_clif_linker(req.linker, &input_path);
    let linker_digest =
        faber_cli::package::linker_identity_digest(&host_triple, effective_linker.as_deref())
            .map_err(|_| "clif_l1_linker_unavailable".to_owned())?;

    let (link_dir, stem) = faber_cli::package::clif_link_destination(
        &input_path,
        req.out_dir,
        req.out_dir_explicit,
        true,
    )
    .map_err(|_| "clif_l1_destination_failed".to_owned())?;
    let exe_file_name = faber_cli::package::host_executable_file_name(&stem)
        .map_err(|_| "clif_l1_runtime_unavailable".to_owned())?;
    let dest_executable_path = link_dir.join(&exe_file_name);

    let (config, diag_locale_pack) = resolve_clif_effective_config(req, &input_path)?;
    let pre_input = capture_clif_package_inputs(&spec, &package_id, &config)?;
    let input_digest = pre_input.compute_digest();

    let resolved_locale = config
        .locale_pack
        .as_ref()
        .ok_or_else(|| "clif_l1_locale_missing".to_owned())?;
    let reader_name = req
        .locale
        .unwrap_or(faber_cli::package::DEFAULT_CODE_LOCALE);
    let reader_fingerprint = ReaderPackFingerprint::from_pack(
        reader_name,
        resolved_locale,
        req.locale.is_some(),
        config.identity_library_member_surfaces,
    )
    .map_err(|err| err.to_string())?;
    let diag_locale_digest = hash_optional_diag_locale(
        req.diagnostics_locale,
        diag_locale_pack.as_ref(),
        config.identity_library_member_surfaces,
    )?;

    let mode_policy = ModeAndLintPolicy {
        command_mode: radix::program::ir_cache::CommandMode::Build,
        is_test_section: false,
        self_test_import: None,
        deny_warnings: false,
        deny_deprecated: false,
        rules: Vec::new(),
        cap: radix::program::ir_cache::DiagnosticCapPolicy::None,
        complexity_budget: config.complexity_budget,
        kernel_complexity_budget: config.kernel_complexity_budget,
        header_comment_budget: config.header_comment_budget,
        lint_annotation_bindings: BTreeMap::new(),
    }
    .with_driver_diagnostic_policy(&config.diagnostic_policy);

    let exact_key_digest = compute_clif_build_key_digest(
        &package_id,
        &input_digest,
        &edition,
        &reader_fingerprint,
        &diag_locale_digest,
        &mode_policy,
        &config,
        req,
        &host_triple,
        &exe_file_name,
    )?;

    let emitter_sha256 = compute_clif_emitter_identity_digest(
        &build_identity,
        &host_triple,
        &runtime_sha256,
        &linker_digest,
    )?;

    let output_extension = if host_triple.contains("-windows-msvc") {
        ".exe".to_owned()
    } else {
        String::new()
    };
    let options = OutputTargetOptions {
        target: CLIF_TARGET_NAME.to_owned(),
        route: PackageRouteKind::Build,
        verb: "build".to_owned(),
        files_bundle: false,
        runnable: true,
        output_extension,
        emit_library: false,
        browser_glue: false,
        // Mach-O `cc` embeds the executable basename in the ad-hoc CodeSignature identifier
        // and `LC_UUID`, so byte-exact parity requires binding the executable filename.
        entry_file_name: Some(exe_file_name.clone()),
        experimental_bfab: false,
        with_tests: false,
    };

    let output_key = EmittedOutputKey::compute(exact_key_digest, emitter_sha256, options)?;
    let store_root = ir_cache_driver::cache_store_root(&spec.package_root);
    Ok(ClifL1Plan {
        store_root,
        output_key,
        dest_dir: link_dir,
        dest_executable_path,
        exe_file_name,
        pre_input,
        spec,
        package_id,
        config,
    })
}

fn resolve_clif_effective_config(
    req: &ClifL1BuildRequest<'_>,
    input_path: &Path,
) -> Result<
    (
        radix::module::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    String,
> {
    let diagnostic_policy =
        faber_cli::package::resolve_diagnostic_policy(req.diagnostic_policy, input_path)
            .map_err(|_| "clif_l1_diagnostic_policy_invalid".to_owned())?;
    let safe = faber_cli::package::resolve_safe_kernels(req.safe, input_path);
    let deterministic =
        faber_cli::package::resolve_deterministic_kernels(req.deterministic, input_path);
    let (mut config, diag_locale_pack) = faber_cli::package::config_with_locale(
        Target::MirClif,
        input_path,
        req.locale,
        req.diagnostics_locale,
    )
    .map_err(|_| "clif_l1_locale_invalid".to_owned())?;
    config = config
        .with_diagnostic_policy(diagnostic_policy)
        .with_device_mode(req.device_mode);
    if safe {
        config = config.with_safe_kernels();
    }
    if deterministic {
        config = config.with_deterministic_kernels();
    }
    if let Some(count) = req.threads {
        let nonzero =
            std::num::NonZeroU32::new(count).ok_or_else(|| "clif_l1_threads_invalid".to_owned())?;
        config =
            config.with_host_worker_count(radix::module::driver::HostWorkerCount::Fixed(nonzero));
    }
    if let Some(home) = req.library_home {
        config = config.with_library_home(faber_cli::package::absolutize_path(home));
    }
    let config = faber_cli::package::apply_manifest_check_budgets(config, input_path, None, None);
    Ok((config, diag_locale_pack))
}

fn capture_clif_package_inputs(
    spec: &PackageSpec,
    package_id: &radix::program::ir_cache::PackageInstanceId,
    config: &radix::module::Config,
) -> Result<PackageInputFingerprint, String> {
    let resolver = faber_cli::package::library_resolver_for_package(config, &spec.package_root)
        .map_err(|_| "clif_l1_library_resolver_failed".to_owned())?;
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

fn hash_optional_diag_locale(
    requested: Option<&str>,
    pack: Option<&radix::module::locale::LocalePack>,
    identity_library_member_surfaces: bool,
) -> Result<String, String> {
    let mut hasher = handroll::Sha256::new();
    match requested {
        Some(name) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, name);
        }
        None => hasher.update(&[0]),
    }
    match pack {
        Some(pack) => {
            let name = requested.unwrap_or(faber_cli::package::DEFAULT_CODE_LOCALE);
            let fp = ReaderPackFingerprint::from_pack(
                name,
                pack,
                requested.is_some(),
                identity_library_member_surfaces,
            )
            .map_err(|err| err.to_string())?;
            let digest = fp.rows_digest.as_str();
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, &fp.locale_name);
            hash_len_prefixed_str(&mut hasher, digest);
            hasher.update(&[
                u8::from(fp.explicit_selection),
                u8::from(fp.identity_library_member_surfaces),
            ]);
        }
        None => hasher.update(&[0]),
    }
    Ok(hasher.finalize_hex())
}

#[allow(clippy::too_many_arguments)]
fn compute_clif_build_key_digest(
    package_id: &radix::program::ir_cache::PackageInstanceId,
    input_digest: &Sha256Hex,
    edition: &str,
    reader_fingerprint: &ReaderPackFingerprint,
    diag_locale_digest: &str,
    mode_policy: &ModeAndLintPolicy,
    config: &radix::module::Config,
    req: &ClifL1BuildRequest<'_>,
    host_triple: &str,
    exe_file_name: &str,
) -> Result<Sha256Hex, String> {
    let mode_json = serde_json::to_vec(mode_policy)
        .map_err(|err| format!("cannot serialize CLIF mode policy: {err}"))?;

    let mut hasher = handroll::Sha256::new();
    hasher.update(CLIF_BUILD_KEY_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher, &package_id.canonical_label());
    hash_len_prefixed_str(&mut hasher, input_digest.as_str());
    hash_len_prefixed_str(&mut hasher, edition);
    hash_len_prefixed_str(&mut hasher, &reader_fingerprint.locale_name);
    hash_len_prefixed_str(&mut hasher, reader_fingerprint.rows_digest.as_str());
    hasher.update(&[
        u8::from(reader_fingerprint.explicit_selection),
        u8::from(reader_fingerprint.identity_library_member_surfaces),
    ]);
    hash_len_prefixed_str(&mut hasher, diag_locale_digest);
    hasher.update(&(mode_json.len() as u64).to_be_bytes());
    hasher.update(&mode_json);
    hash_len_prefixed_str(&mut hasher, host_triple);
    hash_len_prefixed_str(&mut hasher, exe_file_name);
    hasher.update(&[
        u8::from(req.release),
        u8::from(req.format),
        u8::from(req.linter),
        u8::from(req.no_diagnostics),
        u8::from(std::io::stderr().is_terminal()),
        u8::from(config.deny_kernel_tiers),
        u8::from(config.deterministic_kernels),
        u8::from(config.providers_none),
        u8::from(config.no_fuse),
        u8::from(config.preserve_imported_param_access_markers),
        u8::from(config.allow_bodyless_functions),
        u8::from(cfg!(debug_assertions)),
    ]);
    hash_len_prefixed_str(&mut hasher, &format!("{:?}", config.clif_engine));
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
    match req.threads {
        Some(count) => {
            hasher.update(&[1]);
            hasher.update(&u64::from(count).to_be_bytes());
        }
        None => hasher.update(&[0]),
    }
    let features = ir_cache_driver::compiled_features();
    hasher.update(&(features.len() as u64).to_be_bytes());
    for feature in &features {
        hash_len_prefixed_str(&mut hasher, feature);
    }

    Sha256Hex::parse("clif_l1.exact_key_digest", hasher.finalize_hex())
        .map_err(|err| err.to_string())
}

fn compute_clif_emitter_identity_digest(
    build_identity: &str,
    host_triple: &str,
    runtime_sha256: &str,
    linker_digest: &str,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(CLIF_EMITTER_IDENTITY_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher, env!("CARGO_PKG_VERSION"));
    hash_len_prefixed_str(&mut hasher, build_identity);
    hash_len_prefixed_str(&mut hasher, host_triple);
    hash_len_prefixed_str(&mut hasher, std::env::consts::ARCH);
    hash_len_prefixed_str(&mut hasher, std::env::consts::OS);
    hash_len_prefixed_str(&mut hasher, runtime_sha256);
    hash_len_prefixed_str(&mut hasher, linker_digest);
    Sha256Hex::parse("clif_l1.emitter_identity_digest", hasher.finalize_hex())
        .map_err(|err| err.to_string())
}

fn hash_len_prefixed_str(hasher: &mut handroll::Sha256, value: &str) {
    hasher.update(&(value.len() as u64).to_be_bytes());
    hasher.update(value.as_bytes());
}
