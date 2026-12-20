//! Schema-1 AIR document emission, `--cache` refresh, and `debug air` inspection.
//!
//! One `device` feature gate pair covers the whole AIR CLI surface so open-core
//! boundary accounting stays flat with the prior `debug air` gates.

use std::path::Path;

use faber_cli::exit_status;
use faber_cli::package::{self, KernelPolicy};
use radix::module::driver::DiagnosticPolicy;

#[cfg(feature = "device")]
mod imp {
    use std::collections::BTreeMap;

    use radix::program::ir_cache::{
        CacheControlMode, CommandMode, DiagnosticCapPolicy, EffectivePolicyFingerprint,
        GenerationStore, LogicalModuleId, ModeAndLintPolicy, POLICY_FINGERPRINT_SCHEMA_VERSION,
        PackageInstanceId, ProducerIdentity, ReaderPackFingerprint, STORE_V2_RELATIVE_ROOT,
        Sha256Hex, SourcePolicyInputs, StandaloneAirCacheError, StandaloneAirCacheOutcome,
        StandaloneAirCacheRequest, StandaloneAirDependencyEvidence, StandaloneAirMode,
        StandaloneAirRoute, StandaloneAirTransformProfile, StoreFaultPolicy, TargetPolicyInputs,
        TierLoweringPolicy, V2HeadRoute, emit_or_load_standalone_air, normalize_source_path,
    };

    use super::super::{ir_cache_driver, phase_counts};
    use super::*;

    const DEFAULT_PACKAGE_VERSION: &str = "0.1.0";
    const DEFAULT_PACKAGE_EDITION: &str = "balbus";

    /// Handle `faber emit --target air [--cache] <file.fab>`.
    pub(crate) fn cmd_emit_portable_air(
        args: &crate::cli::EmitArgs,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
        cache_mode: Option<CacheControlMode>,
    ) {
        if args.kir_target.is_some()
            || args.format
            || args.linter
            || args.reflection
            || args.threads.is_some()
            || args.routing.package
            || args.routing.no_package
            || args.diagnostics.diagnostics_locale.is_some()
            || args.input.len() != 1
        {
            eprintln!(
                "error: `emit --target air` accepts one source file or stdin and no package-routing, diagnostics-locale, KIR profile, postprocessing, reflection or threads options"
            );
            exit_status::exit_usage();
        }
        if args.cache {
            if args.output.is_some() {
                eprintln!(
                    "error: `emit --target air --cache` rewrites the input file in place and cannot be combined with `-o` / `--output`"
                );
                exit_status::exit_usage();
            }
            if args.input[0] == "-" {
                eprintln!(
                    "error: `emit --target air --cache` requires an authored file path, not stdin"
                );
                exit_status::exit_usage();
            }
            let path = Path::new(&args.input[0]);
            if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
                eprintln!(
                    "error: `emit --target air --cache` requires a single `.fab` source file, not a directory or manifest"
                );
                exit_status::exit_usage();
            }
            cmd_refresh_portable_air_cache(args, path, diagnostic_policy, kernel);
            return;
        }
        cmd_emit_portable_air_document(args, diagnostic_policy, kernel, cache_mode);
    }

    fn cmd_emit_portable_air_document(
        args: &crate::cli::EmitArgs,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
        cache_mode: Option<CacheControlMode>,
    ) {
        phase_counts::begin_from_env("emit", "air");
        super::super::configure_embedded_library_fallback_if_needed(true);
        let (name, source) = super::super::read_source(&args.input);
        let path = args
            .input
            .first()
            .filter(|s| s.as_str() != "-")
            .map(Path::new);
        let effective_policy = match path {
            Some(path) => package::resolve_diagnostic_policy(diagnostic_policy, path)
                .unwrap_or_else(|diagnostic| {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_with_diagnostic(&diagnostic);
                }),
            None => diagnostic_policy.clone(),
        };
        let mut config = package::product_locale_base()
            .with_target(radix::module::codegen::Target::MirStepper)
            .with_diagnostic_policy(effective_policy);
        if let Some(home) = args.library.library_home.as_deref() {
            config = config.with_library_home(package::absolutize_path(home));
        }
        let mut explicit_locale = None;
        if let Some(locale) = args.source.locale.as_deref() {
            match package::locale_pack_for_emit_with_diagnostic(&args.input, Some(locale)) {
                Ok(Some(pack)) => {
                    explicit_locale = Some((locale.to_owned(), pack.clone()));
                    config = config.with_resolved_locale_pack(pack);
                }
                Ok(None) => {}
                Err(diagnostic) => {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_with_diagnostic(&diagnostic);
                }
            }
        }
        let config = kernel.apply(config, path);
        let result = match (cache_mode, args.internal_standalone_air, path) {
            (Some(CacheControlMode::Enabled), true, Some(file_path)) => {
                phase_counts::set_ir_cache_enabled(true);
                let mode = if args.emit_library {
                    StandaloneAirMode::Library
                } else {
                    StandaloneAirMode::StrictModule
                };
                emit_standalone_air_cached(
                    &name,
                    &source,
                    file_path,
                    mode,
                    explicit_locale
                        .as_ref()
                        .map(|(locale, pack)| (locale.as_str(), pack)),
                    config,
                )
            }
            (Some(CacheControlMode::Bypass), true, Some(_)) => {
                phase_counts::set_ir_cache_enabled(true);
                phase_counts::record_ir_cache_miss("bypassed");
                emit_cold(&name, &source, args, config)
            }
            (Some(CacheControlMode::Enabled), false, _) => {
                phase_counts::set_ir_cache_enabled(true);
                phase_counts::record_ir_cache_miss("authored_exact");
                emit_cold(&name, &source, args, config)
            }
            (Some(CacheControlMode::Bypass), false, _) => {
                phase_counts::set_ir_cache_enabled(true);
                phase_counts::record_ir_cache_miss("bypassed");
                emit_cold(&name, &source, args, config)
            }
            (Some(_), true, None) => {
                phase_counts::set_ir_cache_enabled(true);
                phase_counts::record_ir_cache_miss("stdin");
                emit_cold(&name, &source, args, config)
            }
            (None, _, _) => emit_cold(&name, &source, args, config),
        };
        match result {
            Ok(text) => {
                if let Some(path) = &args.output {
                    faber_cli::postprocess::write_text_artifact(path, &text);
                } else {
                    use std::io::Write;
                    if let Err(error) = std::io::stdout().lock().write_all(text.as_bytes())
                        && error.kind() != std::io::ErrorKind::BrokenPipe
                    {
                        eprintln!("error: failed to write AIR document: {error}");
                        let status = phase_counts::finish_if_active(exit_status::CANT_CREATE);
                        std::process::exit(status);
                    }
                }
                let status = phase_counts::finish_if_active(0);
                if status != 0 {
                    std::process::exit(status);
                }
            }
            Err(messages) => {
                for message in messages {
                    eprintln!("{message}");
                }
                let status = phase_counts::finish_if_active(exit_status::DATA_ERROR);
                std::process::exit(status);
            }
        }
    }

    fn emit_cold(
        name: &str,
        source: &str,
        args: &crate::cli::EmitArgs,
        config: radix::module::driver::Config,
    ) -> Result<String, Vec<String>> {
        let emit = if args.internal_standalone_air && args.emit_library {
            radix::services::emit_standalone_air_library_document
        } else if args.internal_standalone_air {
            radix::services::emit_standalone_air_document
        } else {
            radix::services::emit_portable_air_document
        };
        emit(name, source, config).map(|output| output.text)
    }

    fn emit_standalone_air_cached(
        name: &str,
        source: &str,
        file_path: &Path,
        mode: StandaloneAirMode,
        explicit_locale: Option<(&str, &radix::module::locale::LocalePack)>,
        config: radix::module::driver::Config,
    ) -> Result<String, Vec<String>> {
        let abs_path = package::absolutize_path(file_path);
        let Some((store_root, module, edition)) = resolve_standalone_air_identity(&abs_path) else {
            phase_counts::record_ir_cache_miss("identity_unavailable");
            return emit_standalone_cold(name, source, mode, config);
        };
        let Some(policy) = build_standalone_air_policy(mode, &edition, explicit_locale, &config)
        else {
            phase_counts::record_ir_cache_miss("policy_unavailable");
            return emit_standalone_cold(name, source, mode, config);
        };
        let Some(dependency_evidence) = resolve_dependency_evidence(name, source, &config) else {
            phase_counts::record_ir_cache_miss("dependency_analysis_failed");
            return emit_standalone_cold(name, source, mode, config);
        };
        let transform_profile = StandaloneAirTransformProfile::for_config(
            mode,
            &config,
            radix::services::air_validation::SCHEMA,
        );
        let build_identity = producer_build_identity();
        let display_name = abs_path
            .file_stem()
            .and_then(std::ffi::OsStr::to_str)
            .map(str::to_owned);
        let store = GenerationStore::for_v2_route(store_root, V2HeadRoute::air());
        let request = StandaloneAirCacheRequest {
            route: StandaloneAirRoute::Standalone,
            module,
            display_name,
            source_name: name,
            raw_source: source,
            producer_version: env!("CARGO_PKG_VERSION"),
            producer_build_identity: build_identity.as_deref(),
            edition: &edition,
            transform_profile,
            dependency_evidence,
            policy_fingerprint: &policy,
            control_mode: CacheControlMode::Enabled,
            fault_policy: StoreFaultPolicy::FailOpen,
            config: config.clone(),
        };
        match emit_or_load_standalone_air(&store, &request) {
            Ok(result) => {
                match result.outcome {
                    StandaloneAirCacheOutcome::Hit { .. } => {
                        phase_counts::record_ir_cache_hit();
                    }
                    StandaloneAirCacheOutcome::MissAndPublished { reason, .. } => {
                        phase_counts::record_ir_cache_miss(format!("{reason:?}"));
                        phase_counts::record_ir_cache_published();
                    }
                    StandaloneAirCacheOutcome::ComputedUncached { reason, .. } => {
                        phase_counts::record_ir_cache_miss(format!("{reason:?}"));
                    }
                }
                Ok(result.text)
            }
            Err(StandaloneAirCacheError::EmitFailed { messages }) => Err(messages),
            Err(error) => {
                phase_counts::record_ir_cache_miss(format!("cache_error:{error}"));
                emit_standalone_cold(name, source, mode, config)
            }
        }
    }

    fn emit_standalone_cold(
        name: &str,
        source: &str,
        mode: StandaloneAirMode,
        config: radix::module::driver::Config,
    ) -> Result<String, Vec<String>> {
        let emitted = match mode {
            StandaloneAirMode::StrictModule => {
                radix::services::emit_standalone_air_document(name, source, config)
            }
            StandaloneAirMode::Library => {
                radix::services::emit_standalone_air_library_document(name, source, config)
            }
        }?;
        Ok(emitted.text)
    }

    fn producer_build_identity() -> Option<String> {
        option_env!("FABER_BUILD_COMMIT")
            .map(str::trim)
            .filter(|sha| !sha.is_empty())
            .map(|sha| format!("git:{sha}"))
    }

    fn resolve_standalone_air_identity(
        abs_path: &Path,
    ) -> Option<(std::path::PathBuf, LogicalModuleId, String)> {
        let spec = package::discover_package(abs_path).ok()?;
        let (package_id, edition) = if spec.manifest_backed {
            let manifest = package::read_manifest(&spec.package_root.join("faber.toml")).ok()?;
            let id = PackageInstanceId::new(
                manifest.package.name.as_str(),
                manifest.package.version.as_str(),
                "root",
            )
            .ok()?;
            (id, manifest.package.edition)
        } else {
            let name = spec
                .package_root
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .filter(|value| !value.is_empty())
                .unwrap_or("package");
            let id = PackageInstanceId::new(name, DEFAULT_PACKAGE_VERSION, "root").ok()?;
            (id, DEFAULT_PACKAGE_EDITION.to_owned())
        };
        let relative = relative_module_path(abs_path, &spec.package_root)?;
        let source_path = normalize_source_path(&relative).ok()?;
        let module = LogicalModuleId::new(package_id, source_path).ok()?;
        let store_root = spec.package_root.join(STORE_V2_RELATIVE_ROOT);
        Some((store_root, module, edition))
    }

    fn relative_module_path(abs_path: &Path, package_root: &Path) -> Option<String> {
        let rel = if let (Ok(canon_file), Ok(canon_root)) = (
            std::fs::canonicalize(abs_path),
            std::fs::canonicalize(package_root),
        ) {
            canon_file
                .strip_prefix(&canon_root)
                .ok()
                .map(Path::to_path_buf)
        } else {
            None
        }
        .or_else(|| {
            abs_path
                .strip_prefix(package_root)
                .ok()
                .map(Path::to_path_buf)
        })
        .or_else(|| abs_path.file_name().map(Path::new).map(Path::to_path_buf))?;
        Some(rel.to_string_lossy().replace('\\', "/"))
    }

    fn build_standalone_air_policy(
        mode: StandaloneAirMode,
        edition: &str,
        explicit_locale: Option<(&str, &radix::module::locale::LocalePack)>,
        config: &radix::module::driver::Config,
    ) -> Option<EffectivePolicyFingerprint> {
        let air_schema_version = radix::services::air_validation::SCHEMA;
        let profile = StandaloneAirTransformProfile::for_config(mode, config, air_schema_version);
        let tier_profile = profile.to_tier_profile().ok()?;
        let reader = match explicit_locale {
            Some((locale_name, pack)) => ReaderPackFingerprint::from_pack(
                locale_name,
                pack,
                true,
                config.identity_library_member_surfaces,
            )
            .ok()?,
            None => {
                let locale_name = package::DEFAULT_CODE_LOCALE;
                let pack = package::embedded_conversion_locale_pack(locale_name).ok()?;
                ReaderPackFingerprint::from_pack(
                    locale_name,
                    &pack,
                    false,
                    config.identity_library_member_surfaces,
                )
                .ok()?
            }
        };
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

        let mut extra_lowering_switches = BTreeMap::new();
        if let Some(home) = config.library_home.as_deref() {
            extra_lowering_switches.insert("library_home".to_owned(), home.display().to_string());
        }
        let wire_shape_digest = Sha256Hex::of_bytes(
            format!(
                "air-sexp-schema-v{air_schema_version}:profile={}",
                profile.digest().as_str()
            )
            .as_bytes(),
        );
        let tier_lowering = TierLoweringPolicy {
            profile: tier_profile,
            wire_shape_digest,
            omit_mir_edge_guard: false,
            deny_kernel_tiers: config.deny_kernel_tiers,
            deterministic_kernels: config.deterministic_kernels,
            providers_none: config.providers_none,
            no_fuse: config.no_fuse,
            preserve_imported_param_access_markers: config.preserve_imported_param_access_markers,
            allow_bodyless_functions: config.allow_bodyless_functions,
            cross_module_numeric_specialize: format!(
                "{:?}",
                config.cross_module_numeric_specialize
            ),
            device_mode: format!("{:?}", config.device_mode),
            kernel_lowering: format!("{:?}", config.kernel_lowering),
            stream_chunk_bytes: config.stream_chunk_bytes.map(std::num::NonZeroU64::get),
            extra_lowering_switches,
        };
        let target_policy = TargetPolicyInputs {
            target_identity: "air".to_owned(),
            target_explicit: true,
            plugin_compatibility: None,
            target_knobs: BTreeMap::new(),
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        };
        Some(EffectivePolicyFingerprint {
            schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
            producer: ProducerIdentity {
                compiler_version: env!("CARGO_PKG_VERSION").to_owned(),
                build_identity: producer_build_identity(),
                features: ir_cache_driver::compiled_features(),
            },
            reader,
            source: SourcePolicyInputs {
                edition: edition.to_owned(),
                edition_explicit: false,
                frontmatter: BTreeMap::new(),
            },
            mode: mode_policy,
            embedded_inputs: BTreeMap::new(),
            tier_lowering,
            target: target_policy,
            untracked_inputs_observed: false,
            untracked_inputs_detail: None,
        })
    }

    fn resolve_dependency_evidence(
        name: &str,
        source: &str,
        config: &radix::module::driver::Config,
    ) -> Option<StandaloneAirDependencyEvidence> {
        let mut session_config = config
            .clone()
            .with_target(radix::module::codegen::Target::MirStepper);
        session_config.keep_authored_constants = false;
        let session = radix::module::driver::Session::new(session_config);
        let prepared =
            radix::program::prepare_program_module_for_name(name, source, &session).ok()?;
        let contract = &prepared.contract;
        if contract.namespace_exports.is_empty()
            && contract.file_interfaces.is_empty()
            && contract.namespace_seams.is_empty()
            && contract.namespace_declarations.is_empty()
            && contract.default_import_names.is_empty()
        {
            return Some(StandaloneAirDependencyEvidence::Complete(BTreeMap::new()));
        }
        let analysis = radix::module::driver::analyze_source(
            &prepared.session,
            name,
            source,
            radix::module::driver::AnalyzeRequest {
                cli_program: None,
                contract: prepared.contract.clone(),
            },
        )
        .ok()?;
        let Some(digests) = radix::module::driver::portable_hir_imported_interface_digests(
            &analysis.hir,
            &analysis.interner,
            &prepared.contract,
        ) else {
            return Some(StandaloneAirDependencyEvidence::Unknown {
                reason: "analysis reported imports outside the portable contract".to_owned(),
            });
        };
        let mut map = BTreeMap::new();
        for (index, digest) in digests.into_iter().enumerate() {
            let Ok(parsed) = Sha256Hex::parse("standalone_air.dep", digest) else {
                return Some(StandaloneAirDependencyEvidence::Unknown {
                    reason: "imported interface digest failed SHA-256 validation".to_owned(),
                });
            };
            map.insert(format!("import:{index}"), parsed);
        }
        Some(StandaloneAirDependencyEvidence::Complete(map))
    }

    fn exit_with_diagnostic(diagnostic: &radix::module::diagnostics::Diagnostic) -> ! {
        let status = phase_counts::finish_if_active(exit_status::status_for_diagnostic(diagnostic));
        std::process::exit(status);
    }

    fn cmd_refresh_portable_air_cache(
        args: &crate::cli::EmitArgs,
        path: &Path,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) {
        super::super::configure_embedded_library_fallback_if_needed(true);
        let source = std::fs::read_to_string(path).unwrap_or_else(|error| {
            eprintln!("error: failed to read '{}': {error}", path.display());
            exit_status::exit_no_input();
        });
        let effective_policy = package::resolve_diagnostic_policy(diagnostic_policy, path)
            .unwrap_or_else(|diagnostic| {
                eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                exit_status::exit_for_diagnostic(&diagnostic);
            });
        let mut config = package::product_locale_base()
            .with_target(radix::module::codegen::Target::MirStepper)
            .with_diagnostic_policy(effective_policy);
        if let Some(home) = args.library.library_home.as_deref() {
            config = config.with_library_home(package::absolutize_path(home));
        }
        if let Some(locale) = args.source.locale.as_deref() {
            match package::locale_pack_for_emit_with_diagnostic(&args.input, Some(locale)) {
                Ok(Some(pack)) => config = config.with_resolved_locale_pack(pack),
                Ok(None) => {}
                Err(diagnostic) => {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_status::exit_for_diagnostic(&diagnostic);
                }
            }
        }
        let config = kernel.apply(config, Some(path));
        match radix::services::refresh_portable_air_cache(&config, path, &source) {
            Ok(output) => {
                if let Err(error) = std::fs::write(path, output.text.as_bytes()) {
                    eprintln!("error: failed to write '{}': {error}", path.display());
                    exit_status::exit_cant_create();
                }
            }
            Err(messages) => {
                for message in messages {
                    eprintln!("{message}");
                }
                exit_status::exit_data_error();
            }
        }
    }

    /// Analyze source and print lowered AIR primal graphs and synthesized backward companions
    /// without bridging to MIR or executing user code.
    pub(crate) fn cmd_inspect_air(input: &[String], library_home: Option<&Path>) {
        super::super::configure_embedded_library_fallback_if_needed(true);
        let (name, source) = super::super::read_source(input);
        let config = super::super::single_file_locale_config(input);
        let config = match library_home {
            Some(home) => config.with_library_home(package::absolutize_path(home)),
            None => config,
        };
        match radix::services::air_output_for_source_with_config(&name, &source, config) {
            Ok(output) => print!("{output}"),
            Err(messages) => {
                for message in messages {
                    eprintln!("{message}");
                }
                exit_status::exit_data_error();
            }
        }
    }
}

#[cfg(not(feature = "device"))]
mod imp {
    use super::*;

    pub(crate) fn cmd_emit_portable_air(
        _args: &crate::cli::EmitArgs,
        _diagnostic_policy: &DiagnosticPolicy,
        _kernel: KernelPolicy,
        _cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
    ) {
        eprintln!("error: `emit --target air` requires the `device` feature");
        exit_status::exit_unavailable();
    }

    pub(crate) fn cmd_inspect_air(_input: &[String], _library_home: Option<&Path>) {
        eprintln!("error: `debug air` requires the `device` feature");
        exit_status::exit_unavailable();
    }
}

pub(super) use imp::{cmd_emit_portable_air, cmd_inspect_air};
