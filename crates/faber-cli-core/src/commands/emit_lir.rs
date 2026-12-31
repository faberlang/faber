//! Schema-1 LIR document emission and stamped `--cache` refresh.
//!
//! One `lir` feature gate covers the route. The document target profile is
//! fixed inside the service; this command takes no host or target flag.

use faber_cli::exit_status;
use faber_cli::package::KernelPolicy;
use radix::module::driver::DiagnosticPolicy;

#[cfg(feature = "lir")]
mod imp {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};

    use faber_cli::package;
    use radix::program::ir_cache::{
        CacheControlMode, GenerationStore, HOST_LIR_CACHE_SCHEMA_VERSION,
        HOST_LIR_DEFAULT_LAYOUT_VERSION, HostLirAbiProfile, HostLirCache, HostLirCacheError,
        HostLirCacheKeyInputs, HostLirComputeOutcome, HostLirEndian, HostLirLoweringSettings,
        HostLirWireFamily, InputCaptureContext, LogicalModuleId, ManagedCache,
        PackageInputFingerprint, PayloadEncoding, ReaderPackFingerprint, Sha256Hex,
        StoreFaultPolicy,
    };

    use super::super::{ir_cache_driver, phase_counts};
    use super::*;

    /// Emission sub-route participating in the `HostLirCache` lowering settings so
    /// linked-package and stamped-portable outputs never share a cache key.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum HostLirRoute {
        Linked,
        Portable,
    }

    impl HostLirRoute {
        const fn as_str(self) -> &'static str {
            match self {
                Self::Linked => "linked",
                Self::Portable => "portable",
            }
        }
    }

    const DIAG_POLICY_DOMAIN_V1: &[u8] = b"faber.host-lir.diag-policy.v1\0";

    /// Handle `faber emit --target lir [--cache] <file.fab|package-dir|faber.toml>`.
    pub(crate) fn cmd_emit_portable_lir(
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
            || args.routing.no_package
            || args.diagnostics.diagnostics_locale.is_some()
            || args.input.len() != 1
        {
            eprintln!(
                "error: `emit --target lir` accepts one source file, package, or stdin and no no-package, diagnostics-locale, KIR profile, postprocessing, reflection or threads options"
            );
            exit_status::exit_usage();
        }
        if args.cache {
            if args.output.is_some() {
                eprintln!(
                    "error: `emit --target lir --cache` rewrites the input file in place and cannot be combined with `-o` / `--output`"
                );
                exit_status::exit_usage();
            }
            if args.input[0] == "-" {
                eprintln!(
                    "error: `emit --target lir --cache` requires an authored file path, not stdin"
                );
                exit_status::exit_usage();
            }
            let path = Path::new(&args.input[0]);
            if args.routing.package
                || path.is_dir()
                || path.file_name().is_some_and(|name| name == "faber.toml")
            {
                eprintln!(
                    "error: `emit --target lir --cache` requires a single `.fab` source file, not a directory or manifest"
                );
                exit_status::exit_usage();
            }
            cmd_refresh_portable_lir_cache(args, path, diagnostic_policy, kernel);
            return;
        }
        if args.routing.package && args.input[0] == "-" {
            eprintln!("error: `emit --target lir --package` requires a path, not stdin");
            exit_status::exit_usage();
        }
        cmd_emit_portable_lir_document(args, diagnostic_policy, kernel, cache_mode);
    }

    #[cfg(test)]
    pub(super) fn default_lir_target() -> radix::module::codegen::Target {
        radix::module::codegen::Target::MirClif
    }

    fn build_lir_config(
        args: &crate::cli::EmitArgs,
        path: Option<&Path>,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) -> radix::module::driver::Config {
        let effective_policy = match path {
            Some(path) => package::resolve_diagnostic_policy(diagnostic_policy, path)
                .unwrap_or_else(|diagnostic| {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_status::exit_for_diagnostic(&diagnostic);
                }),
            None => diagnostic_policy.clone(),
        };
        let mut config = package::product_locale_base()
            .with_target(radix::module::codegen::Target::MirClif)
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
        kernel.apply(config, path)
    }

    fn is_package_lir_input(args: &crate::cli::EmitArgs, path: Option<&Path>) -> bool {
        args.routing.package
            || path.is_some_and(|p| {
                p.is_dir() || p.file_name().is_some_and(|name| name == "faber.toml")
            })
    }

    fn cmd_emit_portable_lir_document(
        args: &crate::cli::EmitArgs,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
        cache_mode: Option<CacheControlMode>,
    ) {
        let path = args
            .input
            .first()
            .filter(|s| s.as_str() != "-")
            .map(Path::new);
        let is_package_input = is_package_lir_input(args, path);
        let canonical = args.internal_lir_canonical;
        let wire_family = if canonical {
            HostLirWireFamily::Canonical
        } else {
            HostLirWireFamily::Legacy
        };
        phase_counts::begin_from_env("emit", "lir");
        phase_counts::set_package_mode(is_package_input);
        exit_status::set_before_exit_hook(phase_counts::finish_if_active);
        if cache_mode == Some(CacheControlMode::Bypass) {
            phase_counts::set_ir_cache_enabled(true);
        }
        super::super::configure_embedded_library_fallback_if_needed(true);
        let config = build_lir_config(args, path, diagnostic_policy, kernel);
        let emitted = if let Some(file_path) = path {
            let (route, name_source) = if is_package_input {
                (HostLirRoute::Linked, None)
            } else {
                let (name, source) = super::super::read_source(&args.input);
                let route = if !canonical && has_stamped_lir_cache(&source) {
                    HostLirRoute::Portable
                } else {
                    HostLirRoute::Linked
                };
                (route, Some((name, source)))
            };
            let target = radix_lir::Target::clif_host();
            let compute_config = config.clone();
            let explicit_locale = args.source.locale.as_deref();
            emit_lir_with_host_cache_family(
                cache_mode,
                file_path,
                &config,
                route,
                wire_family,
                &target,
                explicit_locale,
                ir_cache_driver::producer_build_identity(),
                None,
                || match (route, name_source) {
                    (HostLirRoute::Linked, _) => emit_linked_lir_document(
                        file_path,
                        compute_config,
                        canonical,
                        explicit_locale,
                    ),
                    (HostLirRoute::Portable, Some((name, source))) => {
                        emit_portable_lir_with_diagnostics(
                            &name,
                            &source,
                            Some(file_path),
                            compute_config,
                            canonical,
                            explicit_locale,
                        )
                    }
                    (HostLirRoute::Portable, None) => emit_linked_lir_document(
                        file_path,
                        compute_config,
                        canonical,
                        explicit_locale,
                    ),
                },
            )
        } else {
            let (name, source) = super::super::read_source(&args.input);
            if cache_mode == Some(CacheControlMode::Bypass) {
                phase_counts::record_ir_cache_miss("bypassed");
            }
            let explicit_locale = args.source.locale.as_deref();
            emit_portable_lir_with_diagnostics(
                &name,
                &source,
                None,
                config,
                canonical,
                explicit_locale,
            )
        };
        match emitted {
            Ok(emitted) => {
                for warning in emitted.warnings {
                    eprintln!("{warning}");
                }
                let text = emitted.text;
                if let Some(path) = &args.output {
                    faber_cli::postprocess::write_text_artifact(path, &text);
                } else {
                    use std::io::Write;
                    if let Err(error) = std::io::stdout().lock().write_all(text.as_bytes())
                        && error.kind() != std::io::ErrorKind::BrokenPipe
                    {
                        eprintln!("error: failed to write LIR document: {error}");
                        exit_status::exit_cant_create();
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
                exit_status::exit_data_error();
            }
        }
    }

    fn has_stamped_lir_cache(source: &str) -> bool {
        radix::module::driver::split_frontmatter(source)
            .ok()
            .and_then(|split| split.lir_section().and_then(|sec| sec.digest))
            .is_some()
    }

    /// Emitted LIR document text together with any rendered soft diagnostics.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct EmittedLirDocument {
        pub(super) text: String,
        pub(super) warnings: Vec<String>,
    }

    fn frontmatter_locale_from_source(name: &str, source: &str) -> Option<String> {
        let peeled = radix::module::driver::peel_raw_source(name, source).ok()?;
        let locale = peeled.frontmatter.as_ref()?.locale()?.trim();
        (!locale.is_empty()).then(|| locale.to_owned())
    }

    fn resolve_lir_diagnostic_pack(
        name: &str,
        path: Option<&Path>,
        source: Option<&str>,
        config: &radix::module::driver::Config,
        explicit_locale: Option<&str>,
    ) -> Option<radix::module::locale::LocalePack> {
        if let Some(pack) = config.locale_pack.clone() {
            return Some(pack);
        }
        if let Some(locale) = explicit_locale {
            if let Some(path) = path
                && let Some(pack) = package::load_locale_pack_for_input(path, Some(locale))
                    .ok()
                    .flatten()
            {
                return Some(pack);
            }
            if let Ok(pack) = package::embedded_conversion_locale_pack(locale) {
                return Some(pack);
            }
        }
        if let Some(src) = source
            && let Some(locale) = frontmatter_locale_from_source(name, src)
        {
            if let Some(path) = path
                && let Some(pack) = package::load_locale_pack_for_input(path, Some(&locale))
                    .ok()
                    .flatten()
            {
                return Some(pack);
            }
            if let Ok(pack) = package::embedded_conversion_locale_pack(&locale) {
                return Some(pack);
            }
        }
        if let Some(path) = path {
            return package::load_locale_pack_for_input(path, explicit_locale)
                .ok()
                .flatten();
        }
        package::embedded_conversion_locale_pack(package::DEFAULT_CODE_LOCALE).ok()
    }

    fn render_lir_diagnostics(
        diagnostics: &[radix::module::diagnostics::Diagnostic],
        pack: Option<&radix::module::locale::LocalePack>,
    ) -> Vec<String> {
        diagnostics
            .iter()
            .map(|diagnostic| {
                pack.and_then(|pack| {
                    radix::module::diagnostics::render_plain_with_pack(diagnostic, pack).ok()
                })
                .unwrap_or_else(|| radix::module::diagnostics::render_plain(diagnostic))
            })
            .collect()
    }

    pub(super) fn emit_portable_lir_with_diagnostics(
        name: &str,
        source: &str,
        path: Option<&Path>,
        config: radix::module::driver::Config,
        canonical: bool,
        explicit_locale: Option<&str>,
    ) -> Result<EmittedLirDocument, Vec<String>> {
        let pack = resolve_lir_diagnostic_pack(name, path, Some(source), &config, explicit_locale);
        radix::services::emit_portable_lir_document_with_diagnostics(
            name, source, config, canonical,
        )
        .map(|output| EmittedLirDocument {
            text: output.text,
            warnings: render_lir_diagnostics(&output.diagnostics, pack.as_ref()),
        })
        .map_err(|error| match error {
            radix::services::PortableLirError::Diagnostics(diagnostics) => {
                render_lir_diagnostics(&diagnostics, pack.as_ref())
            }
            radix::services::PortableLirError::Messages(messages) => messages,
        })
    }

    pub(super) fn emit_linked_lir_document(
        path: &Path,
        config: radix::module::driver::Config,
        canonical: bool,
        explicit_locale: Option<&str>,
    ) -> Result<EmittedLirDocument, Vec<String>> {
        let abs_path = package::absolutize_path(path);
        let entry_path = if abs_path.is_dir()
            || abs_path
                .file_name()
                .is_some_and(|name| name == "faber.toml")
        {
            package::discover_package(&abs_path)
                .ok()
                .map(|spec| spec.entry)
        } else {
            Some(abs_path.clone())
        };
        let entry_name = entry_path
            .as_deref()
            .unwrap_or(abs_path.as_path())
            .display()
            .to_string();
        let entry_source = entry_path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok());
        let pack = resolve_lir_diagnostic_pack(
            &entry_name,
            Some(&abs_path),
            entry_source.as_deref(),
            &config,
            explicit_locale,
        );
        let mut retained_warnings: Vec<String> = Vec::new();
        match package::with_native_lowered_package_mir_and_help(
            &config,
            &abs_path,
            |lowered, native_help, diagnostics| {
                retained_warnings = render_lir_diagnostics(diagnostics, pack.as_ref());
                radix::services::lower_validated_mir_to_lir_document_with_options(
                    &lowered.validated,
                    canonical,
                    native_help,
                    true,
                )
            },
        ) {
            Ok(Ok(text)) => Ok(EmittedLirDocument {
                text,
                warnings: retained_warnings,
            }),
            Ok(Err(messages)) => Err(messages),
            Err(diagnostics) => Err(render_lir_diagnostics(&diagnostics, pack.as_ref())),
        }
    }

    /// Decode and structurally validate a standalone `+++ sexp lir` payload before reuse or commit.
    #[cfg(test)]
    pub(super) fn validate_lir_sexp_bytes(bytes: &[u8]) -> Result<(), String> {
        validate_lir_sexp_bytes_for_family(bytes, HostLirWireFamily::Legacy)
    }

    /// Decode and structurally validate a standalone `+++ sexp lir` payload, verifying that its
    /// envelope family (`schema 1` vs `format 1`) matches the cache key's `wire_family`.
    pub(super) fn validate_lir_sexp_bytes_for_family(
        bytes: &[u8],
        expected_family: HostLirWireFamily,
    ) -> Result<(), String> {
        let text = std::str::from_utf8(bytes).map_err(|err| format!("invalid UTF-8: {err}"))?;
        let payload = text
            .strip_prefix("+++ sexp lir\n")
            .ok_or_else(|| "missing standalone `+++ sexp lir` header".to_owned())?;
        let decoded =
            radix_lir::sexp::decode_with_header(payload).map_err(|err| err.to_string())?;
        let actual_family = match decoded.header.family {
            radix_lir::sexp::WireFamily::Legacy => HostLirWireFamily::Legacy,
            radix_lir::sexp::WireFamily::Canonical => HostLirWireFamily::Canonical,
        };
        if actual_family != expected_family {
            return Err(format!(
                "cached LIR wire family mismatch: expected {}, got {}",
                expected_family.as_str(),
                actual_family.as_str()
            ));
        }
        radix_lir::validate(&decoded.program).map_err(|errors| {
            errors
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        Ok(())
    }

    /// Construct a [`HostLirAbiProfile`] directly from a concrete `radix_lir::Target`.
    pub(super) fn host_lir_abi_profile_for_target(target: &radix_lir::Target) -> HostLirAbiProfile {
        let endian = match target.endian {
            radix_lir::Endian::Little => HostLirEndian::Little,
            radix_lir::Endian::Big => HostLirEndian::Big,
        };
        let features: BTreeSet<String> = target
            .features
            .iter()
            .map(|feature| feature.name().to_owned())
            .collect();
        HostLirAbiProfile {
            ptr_bytes: target.ptr_bytes,
            endian,
            stack_align: target.stack_align,
            red_zone_bytes: target.red_zone_bytes,
            simd_bytes: target.simd_bytes,
            max_fast_returns: target.max_fast_returns,
            call_conv: radix_lir::CallConv::FaberFast.name().to_owned(),
            layout_version: HOST_LIR_DEFAULT_LAYOUT_VERSION,
            features,
        }
    }

    fn canonical_device_mode_name(mode: radix::module::driver::DeviceMode) -> &'static str {
        match mode {
            radix::module::driver::DeviceMode::Explicit => "explicit",
            radix::module::driver::DeviceMode::Eligible => "eligible",
        }
    }

    fn canonical_kernel_lowering_name(
        lowering: radix::module::driver::KernelLowering,
    ) -> &'static str {
        match lowering {
            radix::module::driver::KernelLowering::Device => "device",
            radix::module::driver::KernelLowering::Host => "host",
        }
    }

    fn canonical_cross_module_specialize_name(
        policy: radix::module::driver::CrossModuleNumericSpecializePolicy,
    ) -> &'static str {
        match policy {
            radix::module::driver::CrossModuleNumericSpecializePolicy::RefuseAndPrune => {
                "refuse_and_prune"
            }
            radix::module::driver::CrossModuleNumericSpecializePolicy::RefuseAndKeepTemplates => {
                "refuse_and_keep_templates"
            }
            radix::module::driver::CrossModuleNumericSpecializePolicy::DeferToPackage => {
                "defer_to_package"
            }
        }
    }

    fn hash_len_prefixed(hasher: &mut handroll::Sha256, value: &str) {
        hasher.update(&(value.len() as u64).to_be_bytes());
        hasher.update(value.as_bytes());
    }

    fn canonical_diagnostic_policy_digest(policy: &DiagnosticPolicy) -> String {
        use radix::module::driver::{CapLevel, DiagnosticLevel};
        let mut hasher = handroll::Sha256::new();
        hasher.update(DIAG_POLICY_DOMAIN_V1);
        hasher.update(&[
            u8::from(policy.deny_warnings),
            u8::from(policy.deny_deprecated),
            match policy.cap {
                None => 0,
                Some(CapLevel::Allow) => 1,
                Some(CapLevel::Warn) => 2,
            },
        ]);
        hasher.update(&(policy.rules.len() as u64).to_be_bytes());
        for rule in &policy.rules {
            let selector = rule.selector.to_string();
            hash_len_prefixed(&mut hasher, &selector);
            let level = match rule.level {
                DiagnosticLevel::Allow => 1_u8,
                DiagnosticLevel::Warn => 2_u8,
                DiagnosticLevel::Deny => 3_u8,
            };
            hasher.update(&[level]);
        }
        hasher.finalize_hex()
    }

    fn host_lir_lowering_settings(
        config: &radix::module::driver::Config,
        route: HostLirRoute,
        explicit_locale: Option<&str>,
    ) -> HostLirLoweringSettings {
        let mut extra_switches = BTreeMap::new();
        extra_switches.insert("route".to_owned(), route.as_str().to_owned());
        extra_switches.insert("target".to_owned(), config.target.as_str().to_owned());
        extra_switches.insert(
            "device_mode".to_owned(),
            canonical_device_mode_name(config.device_mode).to_owned(),
        );
        extra_switches.insert(
            "kernel_lowering".to_owned(),
            canonical_kernel_lowering_name(config.kernel_lowering).to_owned(),
        );
        extra_switches.insert(
            "cross_module_numeric_specialize".to_owned(),
            canonical_cross_module_specialize_name(config.cross_module_numeric_specialize)
                .to_owned(),
        );
        extra_switches.insert(
            "deny_kernel_tiers".to_owned(),
            config.deny_kernel_tiers.to_string(),
        );
        extra_switches.insert(
            "deterministic_kernels".to_owned(),
            config.deterministic_kernels.to_string(),
        );
        extra_switches.insert(
            "providers_none".to_owned(),
            config.providers_none.to_string(),
        );
        extra_switches.insert("no_fuse".to_owned(), config.no_fuse.to_string());
        extra_switches.insert(
            "preserve_imported_param_access_markers".to_owned(),
            config.preserve_imported_param_access_markers.to_string(),
        );
        extra_switches.insert(
            "allow_bodyless_functions".to_owned(),
            config.allow_bodyless_functions.to_string(),
        );
        extra_switches.insert(
            "identity_library_member_surfaces".to_owned(),
            config.identity_library_member_surfaces.to_string(),
        );
        extra_switches.insert(
            "diagnostic_policy".to_owned(),
            canonical_diagnostic_policy_digest(&config.diagnostic_policy),
        );
        extra_switches.insert(
            "locale_pack_explicit".to_owned(),
            config.locale_pack_explicit.to_string(),
        );
        if let Some(locale) = explicit_locale {
            extra_switches.insert("explicit_locale".to_owned(), locale.to_owned());
        }
        if let Some(pack) = config.locale_pack.as_ref()
            && let Ok(fp) = ReaderPackFingerprint::from_pack(
                explicit_locale.unwrap_or(package::DEFAULT_CODE_LOCALE),
                pack,
                config.locale_pack_explicit,
                config.identity_library_member_surfaces,
            )
        {
            extra_switches.insert(
                "locale_pack_digest".to_owned(),
                fp.rows_digest.as_str().to_owned(),
            );
        }
        let features: Vec<String> = ir_cache_driver::compiled_features().into_iter().collect();
        extra_switches.insert("compiled_features".to_owned(), features.join(","));

        let profile = radix::services::PortableLirProfile::clif_host();
        HostLirLoweringSettings {
            // Share the native host lowering configuration across linked, portable, and cached routes.
            thread_arena: profile.thread_arena,
            inline_host_rt: profile.inline_host_rt,
            infer_kernel_helpers: config.device_mode.infers_local_kernel_helpers(),
            extra_switches,
        }
    }

    /// Detect quoted import candidates that are not covered by the captured `PackageInputFingerprint`.
    ///
    /// - For manifest-backed packages (`check_all_siblings == false`), `source_files` already
    ///   covers every file inside `source_root`, so only parent-escaping `../` paths fail closed.
    /// - For standalone files (`check_all_siblings == true`), only the entry file is in
    ///   `source_files`, so relative (`./`, `../`), template (`§`), `.fab`, or existing sibling
    ///   module candidates fail closed instead of risking a stale cache hit on sibling edits.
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

    fn is_untracked_import_literal(
        candidate: &str,
        base_dir: &Path,
        check_all_siblings: bool,
    ) -> bool {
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

    fn relative_module_path(package_root: &Path, abs_path: &Path) -> Option<String> {
        let rel = abs_path.strip_prefix(package_root).ok()?;
        let mut parts = Vec::new();
        for component in rel.components() {
            let std::path::Component::Normal(part) = component else {
                return None;
            };
            parts.push(part.to_str()?);
        }
        if parts.is_empty() {
            return None;
        }
        Some(parts.join("/"))
    }

    fn has_untracked_imports_in_fingerprint(
        spec: &radix::program::discovery::PackageSpec,
        fingerprint: &PackageInputFingerprint,
    ) -> bool {
        let check_all_siblings = !spec.manifest_backed;
        for rel in fingerprint.source_files.keys() {
            let path = spec.package_root.join(rel);
            let Ok(bytes) = std::fs::read(&path) else {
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
                let Ok(bytes) = std::fs::read(&path) else {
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

    fn imported_digests_from_fingerprint(
        fingerprint: &PackageInputFingerprint,
    ) -> BTreeMap<String, Sha256Hex> {
        let mut imported = BTreeMap::new();
        for edge in &fingerprint.resolved_imports {
            if let Some(digest) = &edge.target_content_digest {
                imported.insert(
                    format!("{}::{}", edge.from_module.source_path, edge.specifier),
                    digest.clone(),
                );
            }
        }
        for (provider, library) in &fingerprint.selected_libraries {
            for (rel, digest) in &library.source_files {
                imported.insert(format!("lib::{provider}::{rel}"), digest.clone());
            }
        }
        imported
    }

    #[cfg(test)]
    pub(super) fn capture_host_lir_key_context(
        file_path: &Path,
        config: &radix::module::driver::Config,
        route: HostLirRoute,
        target: &radix_lir::Target,
        explicit_locale: Option<&str>,
        producer_build_id: Option<String>,
    ) -> Option<(PathBuf, HostLirCacheKeyInputs)> {
        capture_host_lir_key_context_for_family(
            file_path,
            config,
            route,
            HostLirWireFamily::Legacy,
            target,
            explicit_locale,
            producer_build_id,
        )
    }

    pub(super) fn capture_host_lir_key_context_for_family(
        file_path: &Path,
        config: &radix::module::driver::Config,
        route: HostLirRoute,
        wire_family: HostLirWireFamily,
        target: &radix_lir::Target,
        explicit_locale: Option<&str>,
        producer_build_id: Option<String>,
    ) -> Option<(PathBuf, HostLirCacheKeyInputs)> {
        let build_id = producer_build_id?;
        if build_id.trim().is_empty() || build_id.trim().eq_ignore_ascii_case("unknown") {
            return None;
        }
        let abs_path = package::absolutize_path(file_path);
        let spec = package::discover_package(&abs_path).ok()?;
        let (package_id, _name, _kind, edition) = ir_cache_driver::package_identity(&spec).ok()?;
        let resolver = package::library_resolver_for_package(config, &spec.package_root).ok()?;
        let norma_identity = ir_cache_driver::resolve_norma_identity(&resolver).ok()?;

        let mut fp_spec = spec.clone();
        if spec.manifest_backed {
            fp_spec.explicit_file_input = false;
        }
        let base_ctx = InputCaptureContext {
            package: &package_id,
            spec: &fp_spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: norma_identity.clone(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &[],
        };
        let base_input = PackageInputFingerprint::capture(&base_ctx).ok()?;
        if has_untracked_imports_in_fingerprint(&fp_spec, &base_input) {
            return None;
        }
        let pre_observed =
            ir_cache_driver::prescan_library_imports(&fp_spec, &base_input, &resolver).ok()?;
        let fingerprint = if pre_observed.is_empty() {
            base_input
        } else {
            let capture_ctx = InputCaptureContext {
                package: &package_id,
                spec: &fp_spec,
                library_resolver: &resolver,
                include_proba: false,
                norma_identity,
                extra_package_files: &[],
                parsed_files: &[],
                observed_imports: &pre_observed,
            };
            PackageInputFingerprint::capture(&capture_ctx).ok()?
        };

        let entry_abs = if abs_path.is_dir()
            || abs_path
                .file_name()
                .is_some_and(|name| name == "faber.toml")
        {
            spec.entry.clone()
        } else {
            abs_path
        };
        let module_rel = relative_module_path(&spec.package_root, &entry_abs)?;
        if !fingerprint.source_files.contains_key(&module_rel) {
            return None;
        }
        let module = LogicalModuleId::new(package_id, module_rel).ok()?;
        let imported_interface_digests = imported_digests_from_fingerprint(&fingerprint);
        let package_transport = route == HostLirRoute::Linked && spec.manifest_backed;
        let lir_schema_version = match wire_family {
            HostLirWireFamily::Legacy => radix_lir::sexp::SCHEMA_VERSION,
            HostLirWireFamily::Canonical => u64::from(radix_lir::sexp::CANONICAL_FORMAT_VERSION),
        };
        let inputs = HostLirCacheKeyInputs {
            cache_schema_version: HOST_LIR_CACHE_SCHEMA_VERSION,
            wire_family,
            lir_schema_version,
            module,
            input_ir_digest: fingerprint.digest,
            imported_interface_digests,
            producer_version: env!("CARGO_PKG_VERSION").to_owned(),
            producer_build_identity: Some(build_id),
            edition,
            target_id: target.id.0.clone(),
            abi: host_lir_abi_profile_for_target(target),
            lowering: host_lir_lowering_settings(config, route, explicit_locale),
            package_transport,
        };
        Some((
            ir_cache_driver::cache_store_root(&spec.package_root),
            inputs,
        ))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal test-injectable cache wrapper mirrors CLI inputs"
    )]
    #[cfg(test)]
    pub(super) fn emit_lir_with_host_cache(
        cache_mode: Option<CacheControlMode>,
        file_path: &Path,
        config: &radix::module::driver::Config,
        route: HostLirRoute,
        target: &radix_lir::Target,
        explicit_locale: Option<&str>,
        producer_build_id: Option<String>,
        store_root_override: Option<&Path>,
        compute: impl FnOnce() -> Result<String, Vec<String>>,
    ) -> Result<String, Vec<String>> {
        emit_lir_with_host_cache_family(
            cache_mode,
            file_path,
            config,
            route,
            HostLirWireFamily::Legacy,
            target,
            explicit_locale,
            producer_build_id,
            store_root_override,
            || {
                compute().map(|text| EmittedLirDocument {
                    text,
                    warnings: Vec::new(),
                })
            },
        )
        .map(|emitted| emitted.text)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal test-injectable cache wrapper mirrors CLI inputs"
    )]
    pub(super) fn emit_lir_with_host_cache_family(
        cache_mode: Option<CacheControlMode>,
        file_path: &Path,
        config: &radix::module::driver::Config,
        route: HostLirRoute,
        wire_family: HostLirWireFamily,
        target: &radix_lir::Target,
        explicit_locale: Option<&str>,
        producer_build_id: Option<String>,
        store_root_override: Option<&Path>,
        compute: impl FnOnce() -> Result<EmittedLirDocument, Vec<String>>,
    ) -> Result<EmittedLirDocument, Vec<String>> {
        match cache_mode {
            None => return compute(),
            Some(CacheControlMode::Bypass) => {
                phase_counts::record_ir_cache_miss("bypassed");
                return compute();
            }
            Some(CacheControlMode::Enabled) => {}
        }

        phase_counts::set_ir_cache_enabled(true);
        let Some((default_store_root, key_inputs)) = capture_host_lir_key_context_for_family(
            file_path,
            config,
            route,
            wire_family,
            target,
            explicit_locale,
            producer_build_id.clone(),
        ) else {
            phase_counts::record_ir_cache_miss("host_lir_ineligible");
            return compute();
        };

        let store_root = store_root_override.unwrap_or(default_store_root.as_path());
        let budget = faber_cli::package::ir_cache_control::resolve_storage_budget_from_env();
        let cache = HostLirCache::new(ManagedCache::new(
            GenerationStore::for_v2_route(store_root, radix::program::ir_cache::V2HeadRoute::lir()),
            CacheControlMode::Enabled,
            budget,
            StoreFaultPolicy::FailOpen,
        ));

        let mut compute_slot = Some(compute);
        let mut uncached_warnings_output: Option<EmittedLirDocument> = None;
        let mut drifted_output: Option<EmittedLirDocument> = None;
        let mut compute_errors: Option<Vec<String>> = None;

        let outcome = cache.lookup_or_compute(
            &key_inputs,
            PayloadEncoding::Text,
            |bytes| validate_lir_sexp_bytes_for_family(bytes, wire_family),
            || {
                let Some(run_compute) = compute_slot.take() else {
                    return Err("compute_already_consumed".to_owned());
                };
                match run_compute() {
                    Ok(emitted) => {
                        if !emitted.warnings.is_empty() {
                            // Keep cached LIR payloads pure and never drop soft diagnostics on
                            // subsequent cache hits.
                            uncached_warnings_output = Some(emitted);
                            return Err("has_warnings".to_owned());
                        }
                        let unchanged = capture_host_lir_key_context_for_family(
                            file_path,
                            config,
                            route,
                            wire_family,
                            target,
                            explicit_locale,
                            producer_build_id.clone(),
                        )
                        .is_some_and(|(_, post)| post == key_inputs);
                        if unchanged {
                            Ok(emitted.text.into_bytes())
                        } else {
                            drifted_output = Some(emitted);
                            Err("input_drifted".to_owned())
                        }
                    }
                    Err(messages) => {
                        compute_errors = Some(messages);
                        Err("compute_failed".to_owned())
                    }
                }
            },
        );

        if let Some(emitted) = uncached_warnings_output {
            phase_counts::record_ir_cache_miss("has_warnings");
            return Ok(emitted);
        }
        if let Some(emitted) = drifted_output {
            phase_counts::record_ir_cache_miss("input_drifted");
            return Ok(emitted);
        }
        if let Some(messages) = compute_errors {
            return Err(messages);
        }

        match outcome {
            Ok(HostLirComputeOutcome::CacheHit(artifact)) => {
                match String::from_utf8(artifact.bytes) {
                    Ok(text) => {
                        phase_counts::record_ir_cache_hit();
                        Ok(EmittedLirDocument {
                            text,
                            warnings: Vec::new(),
                        })
                    }
                    Err(_) => {
                        phase_counts::record_ir_cache_miss("invalid_utf8_after_hit");
                        match compute_slot.take() {
                            Some(run_compute) => run_compute(),
                            None => Err(vec!["error: cached LIR payload was not UTF-8".to_owned()]),
                        }
                    }
                }
            }
            Ok(HostLirComputeOutcome::Recomputed {
                miss_reason, bytes, ..
            }) => {
                phase_counts::record_ir_cache_miss(miss_reason.to_string());
                String::from_utf8(bytes)
                    .map(|text| EmittedLirDocument {
                        text,
                        warnings: Vec::new(),
                    })
                    .map_err(|err| vec![format!("error: emitted LIR was not valid UTF-8: {err}")])
            }
            Err(HostLirCacheError::InvalidPayload { detail }) => {
                Err(vec![format!("error: {detail}")])
            }
            Err(error) => {
                phase_counts::record_ir_cache_miss(error.to_string());
                match compute_slot.take() {
                    Some(run_compute) => run_compute(),
                    None => Err(vec![format!("error: {error}")]),
                }
            }
        }
    }

    #[derive(Debug)]
    pub(super) struct CacheRefreshError {
        pub(super) status: i32,
        pub(super) messages: Vec<String>,
    }

    pub(super) fn refresh_portable_lir_cache_file(
        path: &Path,
        max_bytes: u64,
        build_config: impl FnOnce() -> radix::module::driver::Config,
    ) -> Result<(), CacheRefreshError> {
        let source = super::super::source::read_source_file_with_limit(path, max_bytes).map_err(
            |error| CacheRefreshError {
                status: error.status,
                messages: vec![format!("error: {}", error.message)],
            },
        )?;
        let config = build_config();
        let output = radix::services::refresh_portable_lir_cache(&config, path, &source).map_err(
            |messages| CacheRefreshError {
                status: exit_status::DATA_ERROR,
                messages,
            },
        )?;
        let refreshed_bytes = u64::try_from(output.text.len()).unwrap_or(u64::MAX);
        if refreshed_bytes > max_bytes {
            return Err(CacheRefreshError {
                status: exit_status::DATA_ERROR,
                messages: vec![format!(
                    "error: refreshing LIR cache for `{}` would produce {refreshed_bytes} bytes, exceeding the {max_bytes}-byte limit; file left unchanged",
                    path.display()
                )],
            });
        }
        if output.text != source
            && let Err(error) = std::fs::write(path, output.text.as_bytes())
        {
            return Err(CacheRefreshError {
                status: exit_status::CANT_CREATE,
                messages: vec![format!(
                    "error: failed to write '{}': {error}",
                    path.display()
                )],
            });
        }
        Ok(())
    }

    fn cmd_refresh_portable_lir_cache(
        args: &crate::cli::EmitArgs,
        path: &Path,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) {
        super::super::configure_embedded_library_fallback_if_needed(true);
        if let Err(error) = refresh_portable_lir_cache_file(
            path,
            radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES,
            || build_lir_config(args, Some(path), diagnostic_policy, kernel),
        ) {
            for message in error.messages {
                eprintln!("{message}");
            }
            std::process::exit(error.status);
        }
    }

    /// Prepare a validated in-memory [`radix_lir::Program`] directly in-process
    /// for sealed-IR emitters, avoiding both a child `faber emit --target lir`
    /// process and `+++ sexp lir` serialization/deserialization.
    pub(crate) fn prepare_sealed_lir_program(
        input: &str,
        stdin: Option<&[u8]>,
        library_home: Option<&Path>,
        explicit_locale: Option<&str>,
        canonical: bool,
        wasm32: bool,
    ) -> Result<radix_lir::Program, super::super::emitter_plugin::Failure> {
        if wasm32 && input == "-" && stdin.is_none() {
            return Err(super::super::emitter_plugin::Failure::new(
                exit_status::DATA_ERROR,
                "wasm32 LIR preparation requires captured stdin",
            ));
        }
        super::super::configure_embedded_library_fallback_if_needed(true);
        let default_policy = DiagnosticPolicy::default();
        let path = (input != "-" && stdin.is_none()).then(|| Path::new(input));
        let effective_policy = match path {
            Some(path) => {
                package::resolve_diagnostic_policy(&default_policy, path).map_err(|diagnostic| {
                    super::super::emitter_plugin::Failure::new(
                        exit_status::status_for_diagnostic(&diagnostic),
                        radix::module::diagnostics::render_plain(&diagnostic),
                    )
                })?
            }
            None => default_policy,
        };
        let mut config = package::product_locale_base()
            .with_target(radix::module::codegen::Target::MirClif)
            .with_diagnostic_policy(effective_policy);
        config.wasm32_answer_roots = wasm32;
        if let Some(home) = library_home {
            config = config.with_library_home(package::absolutize_path(home));
        }
        if let Some(locale) = explicit_locale {
            let input_vec = vec![input.to_owned()];
            match package::locale_pack_for_emit_with_diagnostic(&input_vec, Some(locale)) {
                Ok(Some(pack)) => config = config.with_resolved_locale_pack(pack),
                Ok(None) => {}
                Err(diagnostic) => {
                    return Err(super::super::emitter_plugin::Failure::new(
                        exit_status::status_for_diagnostic(&diagnostic),
                        radix::module::diagnostics::render_plain(&diagnostic),
                    ));
                }
            }
        }
        let config = KernelPolicy::default().apply(config, path);

        let result: Result<(radix_lir::Program, Vec<String>), Vec<String>> =
            if let Some(file_path) = path {
                let is_package_input = file_path.is_dir()
                    || file_path
                        .file_name()
                        .is_some_and(|name| name == "faber.toml");
                let use_portable_cache = if !wasm32 && !is_package_input && !canonical {
                    match std::fs::read_to_string(file_path) {
                        Ok(source) if has_stamped_lir_cache(&source) => Some(source),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(source) = use_portable_cache {
                    let pack = resolve_lir_diagnostic_pack(
                        input,
                        Some(file_path),
                        Some(&source),
                        &config,
                        explicit_locale,
                    );
                    radix::services::emit_portable_lir_program_with_diagnostics(
                        input, &source, config, canonical,
                    )
                    .map(|out| {
                        (
                            out.program,
                            render_lir_diagnostics(&out.diagnostics, pack.as_ref()),
                        )
                    })
                    .map_err(|error| match error {
                        radix::services::PortableLirError::Diagnostics(diagnostics) => {
                            render_lir_diagnostics(&diagnostics, pack.as_ref())
                        }
                        radix::services::PortableLirError::Messages(messages) => messages,
                    })
                } else {
                    let abs_path = package::absolutize_path(file_path);
                    let entry_path = if is_package_input {
                        package::discover_package(&abs_path)
                            .ok()
                            .map(|spec| spec.entry)
                    } else {
                        Some(abs_path.clone())
                    };
                    let entry_name = entry_path
                        .as_deref()
                        .unwrap_or(abs_path.as_path())
                        .display()
                        .to_string();
                    let entry_source = entry_path
                        .as_deref()
                        .and_then(|p| std::fs::read_to_string(p).ok());
                    let pack = resolve_lir_diagnostic_pack(
                        &entry_name,
                        Some(&abs_path),
                        entry_source.as_deref(),
                        &config,
                        explicit_locale,
                    );
                    let mut retained_warnings: Vec<String> = Vec::new();
                    match package::with_native_lowered_package_mir_and_help(
                        &config,
                        &abs_path,
                        |lowered, native_help, diagnostics| {
                            retained_warnings = render_lir_diagnostics(diagnostics, pack.as_ref());
                            if wasm32 {
                                radix::services::lower_wasm32_lir_program_with_options(
                                    &lowered.validated,
                                    native_help,
                                    true,
                                )
                            } else {
                                radix::services::lower_validated_mir_to_lir_program_with_options(
                                    &lowered.validated,
                                    native_help,
                                    true,
                                )
                            }
                        },
                    ) {
                        Ok(Ok(program)) => Ok((program, retained_warnings)),
                        Ok(Err(messages)) => Err(messages),
                        Err(diagnostics) => {
                            Err(render_lir_diagnostics(&diagnostics, pack.as_ref()))
                        }
                    }
                }
            } else {
                let bytes = stdin.unwrap_or_default();
                let source = std::str::from_utf8(bytes).map_err(|error| {
                    super::super::emitter_plugin::Failure::new(
                        exit_status::DATA_ERROR,
                        format!("stdin is not valid UTF-8: {error}"),
                    )
                })?;
                let pack = resolve_lir_diagnostic_pack(
                    "<stdin>",
                    None,
                    Some(source),
                    &config,
                    explicit_locale,
                );
                let emitted = if wasm32 {
                    radix::services::emit_wasm32_lir_program_with_diagnostics(
                        "<stdin>", source, config, canonical,
                    )
                } else {
                    radix::services::emit_portable_lir_program_with_diagnostics(
                        "<stdin>", source, config, canonical,
                    )
                };
                emitted
                    .map(|out| {
                        (
                            out.program,
                            render_lir_diagnostics(&out.diagnostics, pack.as_ref()),
                        )
                    })
                    .map_err(|error| match error {
                        radix::services::PortableLirError::Diagnostics(diagnostics) => {
                            render_lir_diagnostics(&diagnostics, pack.as_ref())
                        }
                        radix::services::PortableLirError::Messages(messages) => messages,
                    })
            };

        match result {
            Ok((program, warnings)) => {
                for warning in warnings {
                    eprintln!("{warning}");
                }
                Ok(program)
            }
            Err(messages) if wasm32 && !messages.is_empty() => {
                Err(super::super::emitter_plugin::Failure::new(
                    exit_status::DATA_ERROR,
                    messages.join("\n"),
                ))
            }
            Err(messages) => {
                for message in messages {
                    eprintln!("{message}");
                }
                Err(super::super::emitter_plugin::Failure::new(
                    exit_status::DATA_ERROR,
                    "preparing the LIR tier failed",
                ))
            }
        }
    }
}

#[cfg(not(feature = "lir"))]
mod imp {
    use super::*;

    pub(crate) fn cmd_emit_portable_lir(
        _args: &crate::cli::EmitArgs,
        _diagnostic_policy: &DiagnosticPolicy,
        _kernel: KernelPolicy,
        _cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
    ) {
        eprintln!("error: `emit --target lir` requires the `lir` feature");
        exit_status::exit_unavailable();
    }
}

pub(super) use imp::cmd_emit_portable_lir;
#[cfg(feature = "lir")]
pub(super) use imp::prepare_sealed_lir_program;

#[cfg(all(test, feature = "lir"))]
#[path = "emit_lir_test.rs"]
mod tests;
