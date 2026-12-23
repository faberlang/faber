//! Explicit out-of-place CLI handlers for `J2` dual export/strip (`#363`) and
//! `J3` standalone complete-carriage HIR export (`#364`).
//!
//! All three operations delegate core validation, integrity verification, signature refusal,
//! path-aliasing protection, and atomic file replacement to `radix::program::ir_cache`:
//!
//! - `faber ir export-dual` -> `export_dual_document_to_path`
//! - `faber ir strip-dual` -> `strip_dual_document_to_path`
//! - `faber ir export-standalone` -> `export_standalone_hir_to_path`
//!
//! Authored `.fab` source files and existing signed destinations are never modified or
//! overwritten. Default `SignedInputPolicy::Refuse` rejects signed inputs unless the operator
//! explicitly passes `--allow-unsigned-copy` (and signatures are never carried onto modified
//! bytes). The local IR cache is never mutated here.

#[cfg(not(feature = "hir-fhir"))]
use faber_cli::package;
#[cfg(not(feature = "hir-fhir"))]
use radix::module::codegen::Target;

use crate::cli::{IrArgs, IrCommand};

/// Dispatch `faber ir <subcommand>`.
pub(super) fn cmd_ir(args: &IrArgs) {
    match &args.command {
        IrCommand::ExportDual(sub) => cmd_export_dual(sub),
        IrCommand::StripDual(sub) => cmd_strip_dual(sub),
        IrCommand::ExportStandalone(sub) => cmd_export_standalone(sub),
    }
}

#[cfg(feature = "hir-fhir")]
fn cmd_export_dual(args: &crate::cli::IrExportDualArgs) {
    imp::cmd_export_dual(args);
}

#[cfg(not(feature = "hir-fhir"))]
fn cmd_export_dual(_args: &crate::cli::IrExportDualArgs) {
    package::target_gate::exit_target_not_in_this_build(Target::HirFhir);
}

#[cfg(feature = "hir-fhir")]
fn cmd_strip_dual(args: &crate::cli::IrStripDualArgs) {
    imp::cmd_strip_dual(args);
}

#[cfg(not(feature = "hir-fhir"))]
fn cmd_strip_dual(_args: &crate::cli::IrStripDualArgs) {
    package::target_gate::exit_target_not_in_this_build(Target::HirFhir);
}

#[cfg(feature = "hir-fhir")]
fn cmd_export_standalone(args: &crate::cli::IrExportStandaloneArgs) {
    imp::cmd_export_standalone(args);
}

#[cfg(not(feature = "hir-fhir"))]
fn cmd_export_standalone(_args: &crate::cli::IrExportStandaloneArgs) {
    package::target_gate::exit_target_not_in_this_build(Target::HirFhir);
}

#[cfg(feature = "hir-fhir")]
mod imp {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{self, File, OpenOptions};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use radix::diagnostics::Edition;
    use radix::module::codegen::Target;
    use radix::module::driver::{
        AnalyzeRequest, CarriedProviderUnit, ProviderUnitView, Session, SexpIrKind,
        analyze_source_forced, peel_raw_source,
    };
    use radix::module::hir::HirItemKind;
    use radix::module::hir::artifact::load_hir_sexp;
    use radix::module::hir::serialize::from_analyzed;
    use radix::module::semantic::deprecated_io::CONSOLE;
    use radix::program::ir_cache::{
        ArtifactTier, CachedHirCandidate, CachedHirPayload, DualExportOptions, HirInitMode,
        ImportedReferenceTable, LoadedPackageRecord, LogicalModuleId, OriginalBytesRetention,
        PackageLinkKind, ProjectionOutputMode, ProviderCarriageMode, ProviderExportMap,
        ReversalMetadata, SignedInputPolicy, StandaloneExportRequest, StandaloneExportRoute,
        StandaloneModuleSpec, StandaloneProviderTarget, TierPolicy, TierProfile,
        export_dual_document_to_path, export_standalone_hir_to_path, inspect_signature_trailer,
        load_validated_package, provider_unit_from_analyzed, strip_dual_document_to_path,
        validate_normalized_source_path,
    };
    use radix::program::library::LibraryResolver;
    use radix::program::paths::normalize_path;
    use radix::program::prepare_program_module;

    use crate::cli::{
        IrExportDualArgs, IrExportRoute, IrExportStandaloneArgs, IrExportTier, IrStripDualArgs,
    };
    use faber_cli::exit_status;
    use faber_cli::package;

    const MAX_TEMP_ATTEMPTS: u32 = 64;
    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn neutral_hir_profile() -> TierProfile {
        TierProfile {
            schema_version: radix_hir_fhir::SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::IncludeCarried,
            policy: TierPolicy::Hir {
                host_float_widen: false,
                init_mode: HirInitMode::Eager,
            },
        }
    }

    fn validate_single_source_file(path: &Path, command: &str) {
        if path.as_os_str() == "-" {
            eprintln!("error: `ir {command}` requires a file path, not stdin (`-`)");
            exit_status::exit_usage();
        }
        if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
            eprintln!(
                "error: `ir {command}` requires a single `.fab` file, not a directory or manifest"
            );
            exit_status::exit_usage();
        }
        if !path.is_file() {
            eprintln!(
                "error: `ir {command}` input `{}` does not exist or is not a regular file",
                path.display()
            );
            exit_status::exit_no_input();
        }
    }

    fn resolve_path_for_comparison(path: &Path) -> PathBuf {
        if let Ok(canonical) = fs::canonicalize(path) {
            return canonical;
        }
        if let Some(file_name) = path.file_name() {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            if let Ok(canonical_parent) = fs::canonicalize(parent) {
                return canonical_parent.join(file_name);
            }
        }
        if path.is_relative()
            && let Ok(cwd) = std::env::current_dir()
        {
            return cwd.join(path);
        }
        path.to_path_buf()
    }

    fn paths_alias(lhs: &Path, rhs: &Path) -> bool {
        if lhs == rhs {
            return true;
        }
        if resolve_path_for_comparison(lhs) == resolve_path_for_comparison(rhs) {
            return true;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let (Ok(lhs_meta), Ok(rhs_meta)) = (fs::metadata(lhs), fs::metadata(rhs))
                && lhs_meta.dev() == rhs_meta.dev()
                && lhs_meta.ino() == rhs_meta.ino()
            {
                return true;
            }
        }
        false
    }

    fn ensure_output_distinct(output: &Path, protected_inputs: &[PathBuf], label: &str) {
        if output.as_os_str().is_empty() {
            eprintln!("error: {label} path must not be empty");
            exit_status::exit_usage();
        }
        for input in protected_inputs {
            if paths_alias(output, input) {
                eprintln!(
                    "error: refused out-of-place write: {label} path `{}` resolves to protected input `{}`",
                    output.display(),
                    input.display()
                );
                exit_status::exit_data_error();
            }
        }
    }

    fn refuse_signed_destination(path: &Path, label: &str) {
        if !path.exists() {
            return;
        }
        let existing = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!(
                    "error: failed to inspect existing {label} path `{}`: {error}",
                    path.display()
                );
                exit_status::exit_data_error();
            }
        };
        let Ok(text) = std::str::from_utf8(&existing) else {
            eprintln!(
                "error: refused to overwrite non-UTF-8 existing {label} path `{}`",
                path.display()
            );
            exit_status::exit_data_error();
        };
        match inspect_signature_trailer(text) {
            Ok(Some(trailer)) => {
                eprintln!(
                    "error: refused to overwrite signed {label} destination `{}` ({} signature marker(s))",
                    path.display(),
                    trailer.markers.len()
                );
                exit_status::exit_data_error();
            }
            Ok(None) => {}
            Err(reason) => {
                eprintln!(
                    "error: refused to overwrite existing {label} destination `{}`: {reason}",
                    path.display()
                );
                exit_status::exit_data_error();
            }
        }
    }

    fn write_bytes_atomic(output_path: &Path, bytes: &[u8]) -> Result<(), String> {
        let parent_dir = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent_dir).map_err(|error| {
            format!(
                "failed to create parent directory `{}`: {error}",
                parent_dir.display()
            )
        })?;
        let file_name = output_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("reversal.json");
        let pid = std::process::id();

        let (tmp_path, mut tmp_file) = {
            let mut created = None;
            for _ in 0..MAX_TEMP_ATTEMPTS {
                let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
                let candidate = parent_dir.join(format!(".{file_name}.tmp-{pid}-{seq}"));
                match OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&candidate)
                {
                    Ok(file) => {
                        created = Some((candidate, file));
                        break;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(error) => {
                        return Err(format!(
                            "failed to create staging file `{}`: {error}",
                            candidate.display()
                        ));
                    }
                }
            }
            created.ok_or_else(|| {
                format!(
                    "exhausted temporary filename attempts for `{}`",
                    output_path.display()
                )
            })?
        };

        if let Err(error) = tmp_file.write_all(bytes).and_then(|()| tmp_file.sync_all()) {
            drop(tmp_file);
            drop(fs::remove_file(&tmp_path));
            return Err(format!(
                "failed to write staging file `{}`: {error}",
                tmp_path.display()
            ));
        }
        drop(tmp_file);

        if let Err(error) = fs::rename(&tmp_path, output_path) {
            drop(fs::remove_file(&tmp_path));
            return Err(format!(
                "failed to install `{}`: {error}",
                output_path.display()
            ));
        }
        if let Ok(dir_handle) = File::open(parent_dir) {
            drop(dir_handle.sync_all());
        }
        Ok(())
    }

    fn parse_edition_opt(raw: Option<&str>) -> Option<Edition> {
        let trimmed = raw?.trim();
        match Edition::parse(trimmed) {
            Some(edition) => Some(edition),
            None => {
                let accepted = Edition::accepted_names();
                eprintln!("error: unknown edition `{trimmed}` (expected one of: {accepted})");
                exit_status::exit_usage();
            }
        }
    }

    fn build_neutral_config(
        source_path: &Path,
        locale: Option<&str>,
        edition: Option<Edition>,
        library_home: Option<&Path>,
    ) -> radix::module::Config {
        let input_arg = source_path.to_string_lossy().into_owned();
        let code_pack = match package::locale_pack_for_emit_with_diagnostic(&[input_arg], locale) {
            Ok(pack) => pack,
            Err(diagnostic) => {
                eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                exit_status::exit_for_diagnostic(&diagnostic);
            }
        };
        let mut base = package::product_locale_base().with_target(Target::HirFhir);
        if let Some(edition) = edition {
            base = base.with_edition(edition);
        }
        if let Some(home) = library_home {
            base = base.with_library_home(package::absolutize_path(home));
        }
        match code_pack {
            Some(pack) if locale.is_some() => base.with_resolved_locale_pack(pack),
            Some(pack) => base.with_locale_pack(pack),
            None => base,
        }
    }

    fn classify_ir_payload(bytes: &[u8]) -> CachedHirPayload<'_> {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return CachedHirPayload::IrOnlyDocument(bytes);
        };
        if text.contains("+++ ") {
            CachedHirPayload::IrOnlyDocument(bytes)
        } else {
            CachedHirPayload::RawHirSexp(text)
        }
    }

    pub(super) fn cmd_export_dual(args: &IrExportDualArgs) {
        validate_single_source_file(&args.input, "export-dual");
        let mut protected = vec![args.input.clone()];
        if let Some(from_ir) = &args.from_ir {
            validate_single_source_file(from_ir, "export-dual --from-ir");
            protected.push(from_ir.clone());
        }
        ensure_output_distinct(&args.output, &protected, "output");
        refuse_signed_destination(&args.output, "output");
        if let Some(reversal_path) = &args.reversal {
            let mut reversal_protected = protected.clone();
            reversal_protected.push(args.output.clone());
            ensure_output_distinct(reversal_path, &reversal_protected, "reversal");
            refuse_signed_destination(reversal_path, "reversal");
        }

        let authored_bytes = match fs::read(&args.input) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!("error: failed to read `{}`: {error}", args.input.display());
                exit_status::exit_no_input();
            }
        };
        let source_text = match std::str::from_utf8(&authored_bytes) {
            Ok(text) => text,
            Err(error) => {
                eprintln!(
                    "error: input `{}` is not valid UTF-8 (valid prefix: {} bytes)",
                    args.input.display(),
                    error.valid_up_to()
                );
                exit_status::exit_data_error();
            }
        };
        let trailer = match inspect_signature_trailer(source_text) {
            Ok(trailer) => trailer,
            Err(reason) => {
                eprintln!("error: {reason}");
                exit_status::exit_data_error();
            }
        };
        if let Some(info) = &trailer
            && !args.allow_unsigned_copy
        {
            eprintln!(
                "error: refused signed input `{}` ({} signature marker(s), unsigned prefix {} bytes, sha256:{}); pass --allow-unsigned-copy to emit an unsigned out-of-place copy",
                args.input.display(),
                info.markers.len(),
                info.unsigned_prefix_range.len(),
                info.unsigned_prefix_sha256
            );
            exit_status::exit_data_error();
        }
        let unsigned_source = match &trailer {
            Some(info) => &source_text[..info.unsigned_prefix_range.end],
            None => source_text,
        };

        super::super::configure_embedded_library_fallback_if_needed(true);
        let edition = parse_edition_opt(args.edition.as_deref());
        let config = build_neutral_config(
            &args.input,
            args.source.locale.as_deref(),
            edition,
            args.library.library_home.as_deref(),
        );
        let base_session = Session::new(config);
        let prepared = match prepare_program_module(&args.input, unsigned_source, &base_session) {
            Ok(prepared) => prepared,
            Err(diagnostic) => {
                eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                exit_status::exit_for_diagnostic(&diagnostic);
            }
        };
        let analyze_request = AnalyzeRequest {
            contract: prepared.contract,
            ..AnalyzeRequest::default()
        };

        let supplied_ir_bytes = args.from_ir.as_ref().map(|path| match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!(
                    "error: failed to read `--from-ir` `{}`: {error}",
                    path.display()
                );
                exit_status::exit_no_input();
            }
        });
        let synthesized_sexp = if supplied_ir_bytes.is_none() {
            let source_name = args.input.to_string_lossy();
            let mut unit = match analyze_source_forced(
                &base_session,
                &source_name,
                unsigned_source,
                analyze_request.clone(),
            ) {
                Ok(unit) => unit,
                Err(diagnostics) => {
                    faber_cli::postprocess::print_diagnostics(
                        &diagnostics,
                        radix::services::DiagnosticMode::Diagnostics,
                        None,
                    );
                    exit_status::exit_for_compile_failure(&diagnostics);
                }
            };
            unit.provider_units = prepared.provider_units;
            if let Some(err) = unit.diagnostics.iter().find(|diag| diag.is_error()) {
                eprintln!("{}", radix::module::diagnostics::render_plain(err));
                exit_status::exit_for_compile_failure(&unit.diagnostics);
            }
            let mut artifact = from_analyzed(&unit, "", &source_name);
            artifact.analysis_stamp = 0;
            match radix_hir_fhir::encode_sexp(&artifact) {
                Ok(mut sexp) => {
                    if !sexp.ends_with('\n') {
                        sexp.push('\n');
                    }
                    Some(sexp)
                }
                Err(error) => {
                    eprintln!("error: failed to encode neutral HIR payload: {error}");
                    exit_status::exit_data_error();
                }
            }
        } else {
            None
        };

        let payload = if let Some(bytes) = supplied_ir_bytes.as_deref() {
            classify_ir_payload(bytes)
        } else if let Some(sexp) = synthesized_sexp.as_deref() {
            CachedHirPayload::RawHirSexp(sexp)
        } else {
            eprintln!("error: internal error preparing HIR payload");
            exit_status::exit_data_error();
        };

        let profile = neutral_hir_profile();
        let candidate = CachedHirCandidate {
            profile: &profile,
            payload,
            expected_payload_digest: None,
            recorded_freshness_stamp: None,
        };
        let options = DualExportOptions {
            retention: if args.full_original {
                OriginalBytesRetention::FullOriginal
            } else {
                OriginalBytesRetention::ReplacedAndBoundary
            },
            output_mode: ProjectionOutputMode::OutOfPlace,
            signed_input_policy: if args.allow_unsigned_copy {
                SignedInputPolicy::AllowUnsignedOutOfPlaceCopy
            } else {
                SignedInputPolicy::Refuse
            },
            allow_replace_existing: args.replace_existing,
            carry_existing_signature: false,
            ..DualExportOptions::out_of_place_default()
        };

        let exported = match export_dual_document_to_path(
            &args.input,
            &args.output,
            &base_session,
            &analyze_request,
            candidate,
            options,
        ) {
            Ok(exported) => exported,
            Err(refusal) => {
                eprintln!("error: {refusal}");
                exit_status::exit_data_error();
            }
        };

        if let Some(reversal_path) = &args.reversal {
            let encoded = match serde_json::to_vec_pretty(&exported.reversal) {
                Ok(mut bytes) => {
                    bytes.push(b'\n');
                    bytes
                }
                Err(error) => {
                    eprintln!("error: failed to serialize reversal metadata: {error}");
                    exit_status::exit_data_error();
                }
            };
            if let Err(error) = write_bytes_atomic(reversal_path, &encoded) {
                eprintln!("error: {error}");
                exit_status::exit_cant_create();
            }
        }
    }

    pub(super) fn cmd_strip_dual(args: &IrStripDualArgs) {
        validate_single_source_file(&args.input, "strip-dual");
        let mut protected = vec![args.input.clone()];
        if let Some(reversal_path) = &args.reversal {
            validate_single_source_file(reversal_path, "strip-dual --reversal");
            protected.push(reversal_path.clone());
        }
        ensure_output_distinct(&args.output, &protected, "output");
        refuse_signed_destination(&args.output, "output");

        let reversal: Option<ReversalMetadata> = args.reversal.as_ref().map(|path| {
            let raw = match fs::read(path) {
                Ok(bytes) => bytes,
                Err(error) => {
                    eprintln!(
                        "error: failed to read reversal metadata `{}`: {error}",
                        path.display()
                    );
                    exit_status::exit_no_input();
                }
            };
            match serde_json::from_slice::<ReversalMetadata>(&raw) {
                Ok(meta) => meta,
                Err(error) => {
                    eprintln!(
                        "error: invalid reversal metadata `{}`: {error}",
                        path.display()
                    );
                    exit_status::exit_data_error();
                }
            }
        });

        if let Err(refusal) =
            strip_dual_document_to_path(&args.input, &args.output, reversal.as_ref())
        {
            eprintln!("error: {refusal}");
            exit_status::exit_data_error();
        }
    }

    fn map_export_tier(tier: IrExportTier) -> ArtifactTier {
        match tier {
            IrExportTier::Hir => ArtifactTier::Hir,
            IrExportTier::Iface => ArtifactTier::Iface,
            IrExportTier::Air => ArtifactTier::Air,
            IrExportTier::Mir => ArtifactTier::Mir,
            IrExportTier::Kir => ArtifactTier::Kir,
            IrExportTier::Lir => ArtifactTier::Lir,
        }
    }

    fn map_export_route(route: IrExportRoute) -> StandaloneExportRoute {
        match route {
            IrExportRoute::PackageCacheHir => StandaloneExportRoute::PackageCacheHir,
            IrExportRoute::PackageCacheMir => StandaloneExportRoute::PackageCacheMir,
            IrExportRoute::PackageCacheAir => StandaloneExportRoute::PackageCacheAir,
            IrExportRoute::PackageCacheLir => StandaloneExportRoute::PackageCacheLir,
            IrExportRoute::PackageCacheKir => StandaloneExportRoute::PackageCacheKir,
            IrExportRoute::PackageCacheIface => StandaloneExportRoute::PackageCacheIface,
            IrExportRoute::ReducedPackageRename => StandaloneExportRoute::ReducedPackageRename,
        }
    }

    fn resolve_local_specifier(consumer_source_path: &str, specifier: &str) -> Option<String> {
        if !(specifier.starts_with("./") || specifier.starts_with("../")) {
            return None;
        }
        let parent = Path::new(consumer_source_path)
            .parent()
            .unwrap_or_else(|| Path::new(""));
        let joined = parent.join(specifier);
        let normalized = normalize_path(&joined);
        let mut rel = normalized.to_string_lossy().replace('\\', "/");
        if !rel.ends_with(".fab") {
            rel.push_str(".fab");
        }
        validate_normalized_source_path("standalone_export.local_target", &rel).ok()?;
        Some(rel)
    }

    fn collect_module_import_bindings(
        loaded: &LoadedPackageRecord,
        local_links_by_source: &BTreeMap<String, BTreeSet<String>>,
        source_path: &str,
        resolver: &LibraryResolver,
        session: &Session,
        external_providers: &mut ProviderUnitView,
    ) -> Result<BTreeMap<String, StandaloneProviderTarget>, String> {
        let Some(bytes) = loaded.module_bytes(source_path) else {
            return Err(format!("missing cached blob for module `{source_path}`"));
        };
        let text = std::str::from_utf8(bytes).map_err(|error| {
            format!("cached module `{source_path}` is not valid UTF-8: {error}")
        })?;
        let peeled = peel_raw_source(source_path, text)
            .map_err(|error| format!("failed to scan cached module `{source_path}`: {error}"))?;
        let Some(section) = peeled
            .ir_sections()
            .into_iter()
            .find(|sec| sec.kind == SexpIrKind::Hir)
        else {
            return Err(format!(
                "cached module `{source_path}` is missing a `+++ sexp hir` section"
            ));
        };
        let decoded = load_hir_sexp(section.content)
            .map_err(|error| format!("failed to decode cached HIR for `{source_path}`: {error}"))?;

        let mut bindings = BTreeMap::new();
        let known_links = local_links_by_source.get(source_path);
        let load_external = |specifier: &str, view: &mut ProviderUnitView| -> Result<(), String> {
            if view.get(specifier).is_some() {
                return Ok(());
            }
            let resolved = resolver
                .resolve(specifier)
                .map_err(|error| {
                    format!("failed to resolve external provider `{specifier}`: {error:?}")
                })?
                .ok_or_else(|| format!("external provider `{specifier}` could not be resolved"))?;
            let lib_source =
                match radix_program::stdlib_bundle::embedded_norma_module(&resolved.interface_path)
                {
                    Some(module) => module.source.clone(),
                    None => fs::read_to_string(&resolved.interface_path).map_err(|error| {
                        format!(
                            "failed to read external provider `{specifier}` at `{}`: {error}",
                            resolved.interface_path.display()
                        )
                    })?,
                };
            let prepared_lib =
                prepare_program_module(&resolved.interface_path, &lib_source, session).map_err(
                    |diagnostic| {
                        format!(
                            "failed to prepare external provider `{specifier}`: {}",
                            radix::module::diagnostics::render_plain(&diagnostic)
                        )
                    },
                )?;
            let lib_name = resolved.interface_path.to_string_lossy();
            let mut analyzed = analyze_source_forced(
                &prepared_lib.session,
                &lib_name,
                &lib_source,
                AnalyzeRequest {
                    contract: prepared_lib.contract,
                    ..AnalyzeRequest::default()
                },
            )
            .map_err(|diags| {
                format!(
                    "failed to analyze external provider `{specifier}` ({} diagnostic(s))",
                    diags.len()
                )
            })?;
            analyzed.provider_units = prepared_lib.provider_units;
            let provider = provider_unit_from_analyzed(&analyzed);
            view.insert(
                specifier,
                CarriedProviderUnit::Unit(Arc::new(Mutex::new(provider))),
            );
            Ok(())
        };

        if decoded
            .resolver
            .deprecated_io_console(&decoded.interner)
            .is_some()
        {
            load_external(CONSOLE, external_providers)?;
            bindings.insert(
                CONSOLE.to_owned(),
                StandaloneProviderTarget::External {
                    key: CONSOLE.to_owned(),
                },
            );
        }

        for item in &decoded.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let specifier = decoded.interner.resolve(import.path).to_owned();
            if let Some(local_target) = resolve_local_specifier(source_path, &specifier) {
                let is_known_link =
                    known_links.is_some_and(|targets| targets.contains(local_target.as_str()));
                let in_record = loaded
                    .admission_record
                    .manifest_metadata
                    .modules
                    .iter()
                    .any(|entry| entry.source == local_target);
                if !in_record && !is_known_link {
                    return Err(format!(
                        "module `{source_path}` imports `{specifier}` -> `{local_target}`, which is absent from the cached package"
                    ));
                }
                bindings.insert(
                    specifier,
                    StandaloneProviderTarget::Local {
                        source_path: local_target,
                    },
                );
            } else {
                load_external(&specifier, external_providers)?;
                bindings.insert(
                    specifier.clone(),
                    StandaloneProviderTarget::External { key: specifier },
                );
            }
        }
        Ok(bindings)
    }

    pub(super) fn cmd_export_standalone(args: &IrExportStandaloneArgs) {
        let route = map_export_route(args.route);
        let tier = map_export_tier(args.tier);
        let support = radix::program::ir_cache::standalone_export_support(route);
        if !support.supported {
            eprintln!(
                "error: unsupported standalone export route `{}`: {}",
                route.as_str(),
                support.detail
            );
            exit_status::exit_data_error();
        }
        if tier != ArtifactTier::Hir {
            eprintln!(
                "error: unsupported standalone export tier `{}`: standalone export from package cache state supports `hir` only",
                tier.as_str()
            );
            exit_status::exit_data_error();
        }

        super::super::configure_embedded_library_fallback_if_needed(true);
        let input_path = package::absolutize_path(&args.input);
        let spec = match package::discover_package(&input_path) {
            Ok(spec) => spec,
            Err(diagnostic) => {
                eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                exit_status::exit_for_diagnostic(&diagnostic);
            }
        };

        let mut protected_inputs = vec![spec.package_root.join("faber.toml"), spec.entry.clone()];
        ensure_output_distinct(&args.output, &protected_inputs, "output");
        refuse_signed_destination(&args.output, "output");

        let store_root = spec
            .package_root
            .join(radix::program::ir_cache::STORE_V2_RELATIVE_ROOT);
        let v2_store = radix::program::ir_cache::V2Store::new(&store_root);
        let candidate_routes = [
            radix::program::ir_cache::V2HeadRoute::wasm_build(),
            radix::program::ir_cache::V2HeadRoute::wasm_emit(),
        ];
        let mut last_miss: Option<radix::program::ir_cache::V2MissReason> = None;
        let mut opened_snapshot = None;
        for route in &candidate_routes {
            match v2_store.open_snapshot_for(route) {
                Ok(radix::program::ir_cache::V2OpenOutcome::Hit(snapshot)) => {
                    opened_snapshot = Some(snapshot);
                    break;
                }
                Ok(radix::program::ir_cache::V2OpenOutcome::Miss(reason)) => {
                    if !matches!(reason, radix::program::ir_cache::V2MissReason::NoHead) {
                        last_miss = Some(reason);
                    }
                }
                Err(error) => {
                    eprintln!(
                        "error: failed to open IR cache store `{}`: {error}",
                        store_root.display()
                    );
                    exit_status::exit_data_error();
                }
            }
        }
        let pinned = match opened_snapshot {
            Some(snapshot) => radix::program::ir_cache::PinnedGeneration::from_v2(snapshot),
            None => {
                let reason = last_miss.unwrap_or(radix::program::ir_cache::V2MissReason::NoHead);
                eprintln!(
                    "error: no usable IR cache generation in `{}`: {reason}",
                    store_root.display()
                );
                exit_status::exit_data_error();
            }
        };
        let loaded = match load_validated_package(&pinned) {
            Ok(loaded) => loaded,
            Err(reason) => {
                eprintln!("error: failed to verify cached package generation: {reason}");
                exit_status::exit_data_error();
            }
        };

        for entry in &loaded.admission_record.manifest_metadata.modules {
            protected_inputs.push(spec.package_root.join(&entry.source));
        }
        ensure_output_distinct(&args.output, &protected_inputs, "output");

        let root_source_path = match args.root.as_deref() {
            Some(root) => match validate_normalized_source_path("standalone_export.root", root) {
                Ok(()) => root.to_owned(),
                Err(error) => {
                    eprintln!("error: invalid `--root` path: {error}");
                    exit_status::exit_usage();
                }
            },
            None => match loaded.admission_record.manifest_metadata.entry.clone() {
                Some(entry) => entry,
                None => {
                    eprintln!(
                        "error: cached package has no default entry module; pass `--root <SOURCE_PATH>`"
                    );
                    exit_status::exit_usage();
                }
            },
        };

        let edition_owned = args
            .edition
            .clone()
            .unwrap_or_else(|| loaded.admission_record.policy.edition.clone());
        let edition_opt = if edition_owned.trim().is_empty() {
            None
        } else {
            Some(edition_owned.as_str())
        };
        let parsed_edition = parse_edition_opt(edition_opt);
        let config = build_neutral_config(
            &spec.entry,
            None,
            parsed_edition,
            args.library.library_home.as_deref(),
        );
        let resolver = match package::library_resolver_for_package(&config, &spec.package_root) {
            Ok(resolver) => resolver,
            Err(diagnostics) => {
                faber_cli::postprocess::print_diagnostics(
                    &diagnostics,
                    radix::services::DiagnosticMode::Diagnostics,
                    None,
                );
                exit_status::exit_for_compile_failure(&diagnostics);
            }
        };
        let session = Session::new(config);
        let admissions = radix::module::driver::PackageKernelTemplateAdmissions::default();
        let provider_exports = ProviderExportMap::new();
        let mut external_providers = ProviderUnitView::default();
        let analyze_req = AnalyzeRequest::default();

        let mut local_links_by_source: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for link in &pinned.manifest().links {
            if link.kind == PackageLinkKind::Local {
                local_links_by_source
                    .entry(link.from_module.source_path.clone())
                    .or_default()
                    .insert(link.target_module.source_path.clone());
            }
        }

        let package_id = &loaded.admission_record.exact_key.package;
        let mut tables: BTreeMap<String, ImportedReferenceTable> = BTreeMap::new();
        let mut bindings_by_source: BTreeMap<String, BTreeMap<String, StandaloneProviderTarget>> =
            BTreeMap::new();

        for entry in &loaded.admission_record.manifest_metadata.modules {
            let module_id = match LogicalModuleId::new(package_id.clone(), &entry.source) {
                Ok(id) => id,
                Err(error) => {
                    eprintln!(
                        "error: invalid cached module identity `{}`: {error}",
                        entry.source
                    );
                    exit_status::exit_data_error();
                }
            };
            let table = match ImportedReferenceTable::new(module_id, Vec::new()) {
                Ok(table) => table,
                Err(error) => {
                    eprintln!(
                        "error: failed to build relocation table for `{}`: {error}",
                        entry.source
                    );
                    exit_status::exit_data_error();
                }
            };
            let bindings = match collect_module_import_bindings(
                &loaded,
                &local_links_by_source,
                &entry.source,
                &resolver,
                &session,
                &mut external_providers,
            ) {
                Ok(bindings) => bindings,
                Err(error) => {
                    eprintln!("error: {error}");
                    exit_status::exit_data_error();
                }
            };
            tables.insert(entry.source.clone(), table);
            bindings_by_source.insert(entry.source.clone(), bindings);
        }

        let mut modules: BTreeMap<String, StandaloneModuleSpec<'_>> = BTreeMap::new();
        for entry in &loaded.admission_record.manifest_metadata.modules {
            if let (Some(table), Some(import_bindings)) = (
                tables.get(&entry.source),
                bindings_by_source.remove(&entry.source),
            ) {
                modules.insert(
                    entry.source.clone(),
                    StandaloneModuleSpec {
                        relocation_table: table,
                        request: &analyze_req,
                        source_text: None,
                        import_bindings,
                        expected_provider_digests: BTreeMap::new(),
                    },
                );
            }
        }

        let request = StandaloneExportRequest {
            route,
            tier,
            root_source_path: &root_source_path,
            session: &session,
            admissions: &admissions,
            expected_derivation_digest: &loaded.admission_record.exact_key.derivation_digest,
            expected_policy_digest: &loaded.admission_record.policy.digest,
            expected_target: &loaded.admission_record.exact_key.target,
            expected_route: loaded.admission_record.exact_key.route,
            edition: edition_opt,
            provider_exports: &provider_exports,
            external_providers: &external_providers,
            modules,
        };

        if let Err(error) = export_standalone_hir_to_path(&loaded, &request, &args.output) {
            eprintln!("error: {error}");
            exit_status::exit_data_error();
        }
    }
}
