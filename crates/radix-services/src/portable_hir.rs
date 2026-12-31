//! Shared portable HIR document emission, cache refresh, verification, and debug payload services.
//!
//! Both `faber` and `radix` delegate to this single service layer so portable
//! IR-only `.fab` documents, freshness stamps, in-place `--cache` updates,
//! read-only `--verify-hir` checks, and `faber debug hir` payloads share one
//! driver-owned contract without CLI-local hashing or source selection.

use std::collections::BTreeSet;
use std::path::Path;

use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticConvert, DiagnosticId, DiagnosticPhase};
use crate::driver::{
    AnalyzedModule, CarriedProviderUnit, Config, ModuleImportContract, ProviderUnitView, Session,
    body_after_hir_splice, peel_raw_source, portable_hir_freshness_stamp,
    portable_hir_imported_interface_digests, portable_hir_payload_digest, source_load_diagnostic,
    splice_hir_section, split_frontmatter,
};
use crate::program::compile::analyze_prepared_program_with_contract;

/// Canonical portable HIR text plus any non-error diagnostics for stderr.
#[derive(Debug, Clone)]
pub struct PortableHirOutput {
    /// Canonical UTF-8 text (full IR-only `.fab` document, spliced dual `.fab`,
    /// or bare canonical S-expression payload).
    pub text: String,
    /// Non-error diagnostics (such as warnings) retained from analysis.
    pub diagnostics: Vec<Diagnostic>,
}

/// Validated executable [`radix_hir_fhir::HirArtifact`] plus any non-error
/// diagnostics for stderr, prepared without S-expression serialization.
#[derive(Debug, Clone)]
pub struct PreparedPortableHirArtifact {
    /// Validated HIR artifact snapshot ready for in-process sealed-IR emitters.
    pub artifact: radix_hir_fhir::HirArtifact,
    /// Non-error diagnostics (such as warnings) retained from analysis.
    pub diagnostics: Vec<Diagnostic>,
}

/// Encoded package HIR `.fab` document paired with the [`radix_hir_fhir::HirArtifact`]
/// serialized into it.
#[derive(Debug, Clone)]
pub struct PreparedPortableHirPackageDocument {
    /// IR-only `.fab` document (`+++ toml` + `+++ sexp hir`).
    pub text: String,
    /// Snapshot serialized into `text`, reflecting provider omission,
    /// canonical `analysis_stamp` zeroing, and any requested post-decode
    /// host-float adaptation.
    pub artifact: radix_hir_fhir::HirArtifact,
}

/// Encoded package HIR `.fab` document paired with pre-widening transport-reuse wire digests
/// computed directly from the constructed [`radix_hir_fhir::HirArtifact`] without re-cloning.
#[derive(Debug, Clone)]
pub struct PreparedPortableHirPackageWithWireDigests {
    /// Encoded document and post-adaptation artifact.
    pub document: PreparedPortableHirPackageDocument,
    /// Pre-widening SHA-256 hex digest matching `hir::serialize::own_module_wire_digest`.
    pub own_unit_digest: String,
    /// Pre-widening SHA-256 hex digest matching `hir::serialize::provider_closure_wire_digest`.
    pub retained_provider_closure_digest: String,
}

/// Encoded experimental BFAB v1 package HIR container paired with the
/// [`radix_hir_fhir::HirArtifact`] serialized into it.
#[derive(Debug, Clone)]
pub struct PreparedPortableHirBfabDocument {
    /// Raw BFAB v1 binary container bytes containing a single `"hir"` section.
    pub bytes: Vec<u8>,
    /// Snapshot serialized into `bytes`, reflecting provider omission,
    /// canonical `analysis_stamp` zeroing, and any requested post-decode
    /// host-float adaptation.
    pub artifact: radix_hir_fhir::HirArtifact,
}

/// Deterministic failure reason from [`verify_portable_hir_cache`].
#[derive(Debug, Clone)]
pub enum PortableHirVerifyFailure {
    /// Input lacks an authored Faber program section.
    MissingSource(Vec<Diagnostic>),
    /// Input lacks a `+++ sexp hir` section or a `sha256:` freshness stamp.
    MissingCache(String),
    /// Stored marker stamp differs from the fresh driver stamp (source or imported interface changed).
    StaleStamp {
        /// Stored 64-hex digest from the file's `+++ sexp hir sha256:<hex>` marker.
        stored: String,
        /// Recomputed 64-hex freshness digest from fresh source analysis and imports.
        expected: String,
    },
    /// Stored marker stamp matched, but stored payload bytes differ from fresh canonical serialization.
    PayloadMismatch,
    /// Peeling, import preparation, forced source analysis, or canonical encoding failed.
    AnalysisFailed(Vec<Diagnostic>),
}

/// Whether canonical HIR serialization embeds transitive carried providers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProviderCarriageMode {
    /// Self-contained IR-only `.fab` artifact: embed all carried provider units
    /// so downstream consumers can compile and run without provider source on disk.
    IncludeCarried,
    /// Per-file dual cache (`--cache` / `--verify-hir` / authored `debug hir`):
    /// omit carried provider bodies because dual cache hits always supply fresh
    /// providers from the caller, and provider body-only edits must not drift
    /// cached payload bytes.
    OmitCarried,
}

/// Whitespace layout for serialized portable HIR S-expression payloads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SexpLayout {
    /// Canonical indented form used for standalone `.fab` documents, caches, and default packages.
    Pretty,
    /// Single-line compact form for package-only transport when explicitly requested.
    Compact,
}

/// Emit a canonical IR-only `.fab` document (`+++ toml` + `+++ sexp hir`) using
/// the normal driver source/cache selection path.
///
/// # Errors
///
/// Returns compiler diagnostics when peeling, preparation, analysis, carried
/// provider validation, or canonical S-expression encoding fails, or when
/// retained analysis diagnostics contain any error.
pub fn emit_portable_hir_document(
    config: &Config,
    name: &str,
    source: &str,
) -> Result<PortableHirOutput, Vec<Diagnostic>> {
    emit_portable_hir_document_with_host_float_widen(config, name, source, false)
}

/// Emit portable HIR, optionally running post-decode host-float adaptation
/// for legacy external emitters that advertise `host_float_widen = true`.
///
/// Canonical HIR encoding never mutates the analyzed unit with host-float
/// widening pre-encode; when `host_float_widen` is `true`, the encoded
/// canonical document is decoded and adapted post-decode.
///
/// # Errors
/// Returns the same analysis and encoding diagnostics as portable HIR emission.
pub fn emit_portable_hir_document_with_host_float_widen(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
) -> Result<PortableHirOutput, Vec<Diagnostic>> {
    let peeled = peel_raw_source(name, source)
        .map_err(|error| vec![source_load_diagnostic(name, &error)])?;
    let session = Session::new(config.clone().with_target(Target::HirFhir));
    let (unit, contract) = analyze_prepared_program_with_contract(&session, name, source, false)?;
    validate_analyzed_for_portable_hir(name, &unit)?;
    let content_hash = portable_hir_content_hash(&peeled, &unit, &contract);
    let edition = peeled
        .frontmatter
        .as_ref()
        .and_then(crate::driver::FileFrontmatter::edition);
    let canonical = encode_portable_hir_document(name, &unit, &content_hash, edition)?;
    let text = if host_float_widen {
        adapt_portable_hir_document_host_floats_with_roots(
            name,
            &canonical,
            config,
            &unit.graphics_stage_roots,
        )?
    } else {
        canonical
    };
    Ok(PortableHirOutput {
        text,
        diagnostics: unit.diagnostics,
    })
}

/// Prepare executable HIR for a standalone external emitter input.
///
/// Unlike low-level portable HIR emission, this evaluates compile-time
/// initializers uniformly before encoding canonical HIR. Host-float widening,
/// when requested by a legacy consumer, runs strictly post-decode after
/// canonical HIR encoding.
///
/// # Errors
/// Returns analysis, initializer evaluation, or encoding diagnostics.
pub fn emit_executable_hir_document(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
) -> Result<PortableHirOutput, Vec<Diagnostic>> {
    let (output, _) = emit_executable_hir_inner(config, name, source, host_float_widen, false)?;
    Ok(output)
}

/// Prepare executable HIR for a standalone input, returning `Ok(None)` when
/// deferred cross-module compile-time initializers require package linking.
///
/// # Errors
/// Returns analysis, initializer evaluation, or encoding diagnostics.
pub fn try_emit_executable_hir_document(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
) -> Result<Option<PortableHirOutput>, Vec<Diagnostic>> {
    let (output, deferred) =
        emit_executable_hir_inner(config, name, source, host_float_widen, true)?;
    Ok((!deferred).then_some(output))
}

/// Prepare executable Canonical HIR `format 1` for a standalone external emitter input.
///
/// Always emits target-neutral Canonical HIR `format 1` (`(hir (format 1) (requires ...) ...)`),
/// with uniform compile-time initializer evaluation and zero `wire_shape_hash` or legacy
/// host-float mutation.
///
/// # Errors
/// Returns analysis, initializer evaluation, or encoding diagnostics.
pub fn emit_executable_canonical_hir_document(
    config: &Config,
    name: &str,
    source: &str,
) -> Result<PortableHirOutput, Vec<Diagnostic>> {
    let (output, _) =
        emit_executable_hir_inner_with_format(config, name, source, false, false, true)?;
    Ok(output)
}

/// Canonical HIR `format 1` counterpart to [`try_emit_executable_hir_document`].
///
/// # Errors
/// Returns analysis, initializer evaluation, or encoding diagnostics.
pub fn try_emit_executable_canonical_hir_document(
    config: &Config,
    name: &str,
    source: &str,
) -> Result<Option<PortableHirOutput>, Vec<Diagnostic>> {
    let (output, deferred) =
        emit_executable_hir_inner_with_format(config, name, source, false, true, true)?;
    Ok((!deferred).then_some(output))
}

/// Prepare executable Format 2 HIR for a standalone source input.
///
/// Reuses the analyzed HIR artifact, zeros `analysis_stamp`, and encodes the
/// Format 2 `(hir (format 2 0) (requires (...)) ...)` document with the standard
/// payload digest wrapper. Unsupported shapes and deferred package initializers
/// return compiler diagnostics; there is no fallback to legacy or Format 1 text.
///
/// # Errors
/// Returns analysis, deferred-initializer, or Format 2 encoding diagnostics.
pub fn emit_executable_format2_hir_document(
    config: &Config,
    name: &str,
    source: &str,
) -> Result<PortableHirOutput, Vec<Diagnostic>> {
    let (output, deferred) = emit_executable_format2_hir_inner(config, name, source)?;
    if deferred {
        return Err(vec![format2_deferred_initializer_diagnostic(name)]);
    }
    Ok(output)
}

/// Format 2 counterpart to [`try_emit_executable_hir_document`].
///
/// Returns `Ok(None)` when deferred cross-module compile-time initializers
/// require package linking, which the Format 2 spike does not support.
///
/// # Errors
/// Returns analysis or Format 2 encoding diagnostics.
pub fn try_emit_executable_format2_hir_document(
    config: &Config,
    name: &str,
    source: &str,
) -> Result<Option<PortableHirOutput>, Vec<Diagnostic>> {
    let (output, deferred) = emit_executable_format2_hir_inner(config, name, source)?;
    Ok((!deferred).then_some(output))
}

fn emit_executable_format2_hir_inner(
    config: &Config,
    name: &str,
    source: &str,
) -> Result<(PortableHirOutput, bool), Vec<Diagnostic>> {
    let peeled = peel_raw_source(name, source)
        .map_err(|error| vec![source_load_diagnostic(name, &error)])?;
    let eval_config = config
        .clone()
        .with_target(Target::HirFhir)
        .with_defer_imported_praefixum();
    let session = Session::new(eval_config.clone());
    let (mut unit, contract) =
        analyze_prepared_program_with_contract(&session, name, source, false)?;
    validate_analyzed_for_portable_hir(name, &unit)?;
    crate::driver::evaluate_praefixum_for_importers(&mut unit, &eval_config, name, source)?;
    if unit_or_providers_have_pending_comptime(&unit) {
        return Ok((
            PortableHirOutput {
                text: String::new(),
                diagnostics: Vec::new(),
            },
            true,
        ));
    }
    let content_hash = portable_hir_content_hash(&peeled, &unit, &contract);
    let edition = peeled
        .frontmatter
        .as_ref()
        .and_then(crate::driver::FileFrontmatter::edition);
    let mut artifact =
        crate::hir::serialize::from_analyzed(&unit, &content_hash, &portable_relative_path(name));
    artifact.analysis_stamp = 0;
    let mut payload = radix_hir_fhir::encode_format2_sexp(&artifact).map_err(|error| {
        vec![
            Diagnostic::error(format!("failed to encode Format 2 HIR: {error}"))
                .with_phase(DiagnosticPhase::Tool)
                .with_file(name.to_owned()),
        ]
    })?;
    if !payload.ends_with('\n') {
        payload.push('\n');
    }
    let text = format_ir_only_document(edition, &payload);
    Ok((
        PortableHirOutput {
            text,
            diagnostics: unit.diagnostics,
        },
        false,
    ))
}

fn format2_deferred_initializer_diagnostic(name: &str) -> Diagnostic {
    Diagnostic::error(
        "Format 2 HIR supports only standalone source files; deferred package initializers require \
         package analysis and are not supported by `--hir-format 2`",
    )
    .with_phase(DiagnosticPhase::Tool)
    .with_file(name.to_owned())
}

/// Prepare executable HIR as an in-memory [`radix_hir_fhir::HirArtifact`]
/// without S-expression serialization, for in-process sealed-IR emitters.
///
/// # Errors
/// Returns analysis, initializer evaluation, validation, or adaptation diagnostics.
pub fn prepare_executable_hir_artifact(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
) -> Result<PreparedPortableHirArtifact, Vec<Diagnostic>> {
    let (prepared, _) =
        prepare_executable_hir_artifact_inner(config, name, source, host_float_widen, false)?;
    prepared.ok_or_else(|| {
        vec![crate::diagnostics::Diagnostic::error(
            "non-deferred preparation yielded no artifact",
        )]
    })
}

/// Sealed-IR counterpart to [`try_emit_executable_hir_document`].
///
/// Returns `Ok(None)` when deferred cross-module compile-time initializers
/// require package linking.
///
/// # Errors
/// Returns analysis, initializer evaluation, validation, or adaptation diagnostics.
pub fn try_prepare_executable_hir_artifact(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
) -> Result<Option<PreparedPortableHirArtifact>, Vec<Diagnostic>> {
    let (prepared, deferred) =
        prepare_executable_hir_artifact_inner(config, name, source, host_float_widen, true)?;
    if deferred {
        return Ok(None);
    }
    prepared.map(Some).ok_or_else(|| {
        vec![crate::diagnostics::Diagnostic::error(
            "non-deferred preparation yielded no artifact",
        )]
    })
}

fn reject_unsupported_views_for_config(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    omitted_providers: Option<&BTreeSet<String>>,
) -> Result<(), Vec<Diagnostic>> {
    if crate::driver::keeps_authored_form(config.target) {
        return Ok(());
    }
    let mut errors: Vec<Diagnostic> = unit
        .view_requirements()
        .refusal_errors(config.target)
        .iter()
        .map(|error| Diagnostic::from_semantic_error(name, "", error))
        .collect();
    fn collect_provider_view_errors(
        providers: &ProviderUnitView,
        target: Target,
        omitted: Option<&BTreeSet<String>>,
        errors: &mut Vec<Diagnostic>,
    ) {
        for (import_path, carried) in &providers.units {
            if omitted.is_some_and(|set| set.contains(import_path)) {
                continue;
            }
            if let Some(provider) = carried.lock_unit() {
                errors.extend(
                    provider
                        .view_requirements()
                        .refusal_errors(target)
                        .iter()
                        .map(|error| Diagnostic::from_semantic_error(import_path, "", error)),
                );
                collect_provider_view_errors(&provider.nested, target, None, errors);
            }
        }
    }
    collect_provider_view_errors(
        &unit.provider_units,
        config.target,
        omitted_providers,
        &mut errors,
    );
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Build and validate a [`radix_hir_fhir::HirArtifact`] for a package-analyzed
/// module without S-expression serialization.
///
/// # Errors
/// Returns diagnostics if the analyzed module, carried provider, validation, or
/// host-float adaptation fails.
pub fn prepare_portable_hir_package_artifact(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
) -> Result<radix_hir_fhir::HirArtifact, Vec<Diagnostic>> {
    prepare_portable_hir_package_artifact_inner(name, unit, config, host_float_widen, None, "")
}

/// Build and validate a [`radix_hir_fhir::HirArtifact`] for a package-analyzed
/// module with an explicit `source_identity.content_hash`, without S-expression
/// serialization.
///
/// # Errors
/// Returns diagnostics if the analyzed module, carried provider, validation, or
/// host-float adaptation fails.
pub fn prepare_portable_hir_package_artifact_with_content_hash(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    content_hash: &str,
) -> Result<radix_hir_fhir::HirArtifact, Vec<Diagnostic>> {
    prepare_portable_hir_package_artifact_inner(
        name,
        unit,
        config,
        host_float_widen,
        None,
        content_hash,
    )
}

/// Build and validate a [`radix_hir_fhir::HirArtifact`] for a package-analyzed
/// module without S-expression serialization, optionally omitting proved
/// top-level local provider entries.
///
/// # Errors
/// Returns diagnostics if the analyzed module, any retained carried provider,
/// validation, or host-float adaptation fails.
pub fn prepare_portable_hir_package_artifact_with_omitted_providers(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: Option<&BTreeSet<String>>,
) -> Result<radix_hir_fhir::HirArtifact, Vec<Diagnostic>> {
    prepare_portable_hir_package_artifact_inner(
        name,
        unit,
        config,
        host_float_widen,
        omitted_providers,
        "",
    )
}

fn prepare_portable_hir_package_artifact_inner(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: Option<&BTreeSet<String>>,
    content_hash: &str,
) -> Result<radix_hir_fhir::HirArtifact, Vec<Diagnostic>> {
    if unit.diagnostics.iter().any(Diagnostic::is_error) {
        return Err(unit.diagnostics.clone());
    }
    let filter = omitted_providers.filter(|omitted| !omitted.is_empty());
    reject_unsupported_views_for_config(name, unit, config, filter)?;
    check_provider_units_healthy_filtered(name, &unit.provider_units, filter)?;
    let relative_path = portable_relative_path(name);
    let mut artifact = match filter {
        Some(omitted) => crate::hir::serialize::from_analyzed_with_omitted_providers(
            unit,
            content_hash,
            &relative_path,
            omitted,
        ),
        None => crate::hir::serialize::from_analyzed(unit, content_hash, &relative_path),
    };
    artifact.analysis_stamp = 0;
    radix_hir_fhir::validate_hir_artifact(&artifact).map_err(|error| {
        vec![
            Diagnostic::error(format!(
                "failed to validate canonical portable HIR: {error}"
            ))
            .with_phase(DiagnosticPhase::Tool)
            .with_file(name.to_owned()),
        ]
    })?;
    if host_float_widen {
        artifact = adapt_validated_hir_host_floats_with_roots(
            artifact,
            config,
            &unit.graphics_stage_roots,
        )?;
    }
    Ok(artifact)
}

fn prepare_executable_hir_artifact_inner(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
    defer_imported: bool,
) -> Result<(Option<PreparedPortableHirArtifact>, bool), Vec<Diagnostic>> {
    let peeled = peel_raw_source(name, source)
        .map_err(|error| vec![source_load_diagnostic(name, &error)])?;
    let mut eval_config = config.clone().with_target(Target::HirFhir);
    if defer_imported {
        eval_config = eval_config.with_defer_imported_praefixum();
    }
    let session = Session::new(eval_config.clone());
    let (mut unit, contract) =
        analyze_prepared_program_with_contract(&session, name, source, false)?;
    validate_analyzed_for_portable_hir(name, &unit)?;
    crate::driver::evaluate_praefixum_for_importers(&mut unit, &eval_config, name, source)?;
    if defer_imported && unit_or_providers_have_pending_comptime(&unit) {
        return Ok((None, true));
    }
    let content_hash = portable_hir_content_hash(&peeled, &unit, &contract);
    let mut artifact =
        crate::hir::serialize::from_analyzed(&unit, &content_hash, &portable_relative_path(name));
    artifact.analysis_stamp = 0;
    radix_hir_fhir::validate_hir_artifact(&artifact).map_err(|error| {
        vec![
            Diagnostic::error(format!(
                "failed to validate canonical portable HIR: {error}"
            ))
            .with_phase(DiagnosticPhase::Tool)
            .with_file(name.to_owned()),
        ]
    })?;
    if host_float_widen {
        artifact = adapt_validated_hir_host_floats_with_roots(
            artifact,
            config,
            &unit.graphics_stage_roots,
        )?;
    }
    Ok((
        Some(PreparedPortableHirArtifact {
            artifact,
            diagnostics: unit.diagnostics,
        }),
        false,
    ))
}

fn emit_executable_hir_inner(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
    defer_imported: bool,
) -> Result<(PortableHirOutput, bool), Vec<Diagnostic>> {
    emit_executable_hir_inner_with_format(
        config,
        name,
        source,
        host_float_widen,
        defer_imported,
        false,
    )
}

fn emit_executable_hir_inner_with_format(
    config: &Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
    defer_imported: bool,
    canonical_v1: bool,
) -> Result<(PortableHirOutput, bool), Vec<Diagnostic>> {
    let peeled = peel_raw_source(name, source)
        .map_err(|error| vec![source_load_diagnostic(name, &error)])?;
    let mut eval_config = config.clone().with_target(Target::HirFhir);
    if defer_imported {
        eval_config = eval_config.with_defer_imported_praefixum();
    }
    let session = Session::new(eval_config.clone());
    let (mut unit, contract) =
        analyze_prepared_program_with_contract(&session, name, source, false)?;
    validate_analyzed_for_portable_hir(name, &unit)?;
    crate::driver::evaluate_praefixum_for_importers(&mut unit, &eval_config, name, source)?;
    if defer_imported && unit_or_providers_have_pending_comptime(&unit) {
        return Ok((
            PortableHirOutput {
                text: String::new(),
                diagnostics: Vec::new(),
            },
            true,
        ));
    }
    let content_hash = portable_hir_content_hash(&peeled, &unit, &contract);
    let edition = peeled
        .frontmatter
        .as_ref()
        .and_then(crate::driver::FileFrontmatter::edition);
    let text = if canonical_v1 {
        let mut artifact = crate::hir::serialize::from_analyzed(
            &unit,
            &content_hash,
            &portable_relative_path(name),
        );
        artifact.analysis_stamp = 0;
        let payload = encode_canonical_hir_artifact_payload(name, &artifact, SexpLayout::Pretty)?;
        format_ir_only_document(edition, &payload)
    } else {
        let canonical = encode_portable_hir_document(name, &unit, &content_hash, edition)?;
        if host_float_widen {
            adapt_portable_hir_document_host_floats_with_roots(
                name,
                &canonical,
                config,
                &unit.graphics_stage_roots,
            )?
        } else {
            canonical
        }
    };
    Ok((
        PortableHirOutput {
            text,
            diagnostics: unit.diagnostics,
        },
        false,
    ))
}

fn portable_hir_content_hash(
    peeled: &crate::driver::PeeledSource<'_>,
    unit: &AnalyzedModule,
    contract: &ModuleImportContract,
) -> String {
    if peeled.has_program {
        portable_hir_imported_interface_digests(&unit.hir, &unit.interner, contract).map_or_else(
            || portable_hir_freshness_stamp(peeled.body, &[]),
            |digests| portable_hir_freshness_stamp(peeled.body, &digests),
        )
    } else {
        String::new()
    }
}

fn unit_or_providers_have_pending_comptime(unit: &AnalyzedModule) -> bool {
    if crate::semantic::passes::comptime::evaluation_order(&unit.hir, &unit.types)
        .is_ok_and(|sites| !sites.is_empty())
    {
        return true;
    }
    provider_view_has_pending_comptime(&unit.provider_units, &mut BTreeSet::new())
}

fn provider_view_has_pending_comptime(
    view: &ProviderUnitView,
    visited: &mut BTreeSet<usize>,
) -> bool {
    for carried in view.units.values() {
        let CarriedProviderUnit::Unit(shared) = carried else {
            continue;
        };
        if !visited.insert(std::sync::Arc::as_ptr(shared) as usize) {
            continue;
        }
        let guard = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if crate::semantic::passes::comptime::evaluation_order(&guard.hir, &guard.types)
            .is_ok_and(|sites| !sites.is_empty())
            || provider_view_has_pending_comptime(&guard.nested, visited)
        {
            return true;
        }
    }
    false
}

/// Apply legacy host-float widening to a decoded canonical HIR artifact.
///
/// Validates `artifact` with [`radix_hir_fhir::validate_hir_artifact`],
/// reconstructs unit-local arenas, runs host-float literal folding,
/// device-helper specialization, and `f64` host widening (preserving kernel and
/// device-helper arithmetic), and re-serializes the adapted snapshot without
/// mutating canonical HIR bytes, caches, or caller-owned arenas.
///
/// # Errors
/// Returns diagnostics if validation or reconstruction of the artifact fails.
pub fn adapt_decoded_hir_host_floats(
    artifact: radix_hir_fhir::HirArtifact,
    config: &Config,
) -> Result<radix_hir_fhir::HirArtifact, Vec<Diagnostic>> {
    radix_hir_fhir::validate_hir_artifact(&artifact).map_err(|error| {
        vec![
            Diagnostic::error(format!(
                "failed to validate canonical HIR for host-float adaptation: {error}"
            ))
            .with_phase(DiagnosticPhase::Tool)
            .with_file(artifact.source_identity.relative_path.clone()),
        ]
    })?;
    adapt_validated_hir_host_floats_with_roots(artifact, config, &handroll::FxHashSet::default())
}

fn adapt_validated_hir_host_floats_with_roots(
    artifact: radix_hir_fhir::HirArtifact,
    config: &Config,
    graphics_stage_roots: &handroll::FxHashSet<crate::hir::DefId>,
) -> Result<radix_hir_fhir::HirArtifact, Vec<Diagnostic>> {
    let source_identity = artifact.source_identity.clone();
    let portable_policy = artifact.portable_policy.clone();
    let mut unit = crate::hir::artifact::reconstruct_unit(artifact).map_err(|error| {
        vec![
            Diagnostic::error(format!(
                "failed to reconstruct canonical HIR for host-float adaptation: {error}"
            ))
            .with_phase(DiagnosticPhase::Tool)
            .with_file(source_identity.relative_path.clone()),
        ]
    })?;
    unit.portable_policy = portable_policy;
    // Restore graphics/shader stage roots dropped by arena reconstruction so
    // stage bodies and cross-provider device demand remain narrow.
    unit.graphics_stage_roots.clone_from(graphics_stage_roots);
    crate::driver::widen_portable_host_floats(&mut unit, config);
    let mut adapted = crate::hir::serialize::from_analyzed(
        &unit,
        &source_identity.content_hash,
        &source_identity.relative_path,
    );
    adapted.analysis_stamp = 0;
    Ok(adapted)
}

/// Decode a canonical portable HIR `.fab` document, apply post-decode
/// host-float widening, and return the consumer-adapted `.fab` document.
///
/// Canonical HIR documents are never mutated in place; the returned document
/// carries a fresh payload digest for its adapted `+++ sexp hir` section and
/// preserves any frontmatter `edition`.
///
/// # Errors
/// Returns diagnostics if frontmatter parsing, canonical HIR decoding,
/// post-decode adaptation, or re-encoding fails.
pub fn adapt_portable_hir_document_host_floats(
    name: &str,
    document: &str,
    config: &Config,
) -> Result<String, Vec<Diagnostic>> {
    adapt_portable_hir_document_host_floats_with_roots(
        name,
        document,
        config,
        &handroll::FxHashSet::default(),
    )
}

fn adapt_portable_hir_document_host_floats_with_roots(
    name: &str,
    document: &str,
    config: &Config,
    graphics_stage_roots: &handroll::FxHashSet<crate::hir::DefId>,
) -> Result<String, Vec<Diagnostic>> {
    let split = split_frontmatter(document).map_err(|error| {
        vec![source_load_diagnostic(
            name,
            &crate::driver::SourceLoadError::Frontmatter(name.to_owned(), error),
        )]
    })?;
    let Some(hir_section) = split.hir_section() else {
        return Err(vec![
            Diagnostic::error("portable HIR document is missing `+++ sexp hir` section")
                .with_phase(DiagnosticPhase::Tool)
                .with_file(name.to_owned()),
        ]);
    };
    let artifact = radix_hir_fhir::decode_sexp(hir_section.content).map_err(|error| {
        vec![
            Diagnostic::error(format!("failed to decode canonical portable HIR: {error}"))
                .with_phase(DiagnosticPhase::Tool)
                .with_file(name.to_owned()),
        ]
    })?;
    let adapted =
        adapt_validated_hir_host_floats_with_roots(artifact, config, graphics_stage_roots)?;
    let payload = encode_hir_artifact_payload(name, &adapted, SexpLayout::Pretty)?;
    let edition = peel_raw_source(name, document).ok().and_then(|peeled| {
        peeled
            .frontmatter
            .and_then(|fm| fm.edition().map(str::to_owned))
    });
    Ok(format_ir_only_document(edition.as_deref(), &payload))
}

/// Encode an already analyzed unit as an IR-only `.fab` document with carried providers.
///
/// # Errors
/// Returns compiler diagnostics if canonical payload encoding fails.
pub fn encode_portable_hir_document(
    name: &str,
    unit: &AnalyzedModule,
    content_hash: &str,
    edition: Option<&str>,
) -> Result<String, Vec<Diagnostic>> {
    let payload = encode_canonical_payload(
        name,
        unit,
        content_hash,
        &portable_relative_path(name),
        ProviderCarriageMode::IncludeCarried,
        None,
        SexpLayout::Pretty,
    )?;
    Ok(format_ir_only_document(edition, &payload))
}

/// Encode a package-analyzed module with the negotiated portable host-float policy.
///
/// The unit and all of its arenas must come from the same package analysis. The
/// optional adaptation runs on a clone, leaving the package graph unchanged.
///
/// # Errors
/// Returns diagnostics if the analyzed module or a carried provider is invalid.
pub fn encode_portable_hir_package_document(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
) -> Result<String, Vec<Diagnostic>> {
    prepare_portable_hir_package_document(name, unit, config, host_float_widen)
        .map(|prepared| prepared.text)
}

/// Encode a package-analyzed module and return both the `.fab` document text
/// and the exact post-adaptation [`radix_hir_fhir::HirArtifact`] serialized
/// into it, allowing callers to validate and inspect the snapshot directly
/// without reparsing the encoded S-expression text.
///
/// # Errors
/// Returns diagnostics if the analyzed module or a carried provider is invalid.
pub fn prepare_portable_hir_package_document(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
) -> Result<PreparedPortableHirPackageDocument, Vec<Diagnostic>> {
    prepare_portable_hir_package_document_with_layout(
        name,
        unit,
        config,
        host_float_widen,
        SexpLayout::Pretty,
    )
}

/// Encode a package-analyzed module as a compact IR-only `.fab` document.
///
/// Identical to [`encode_portable_hir_package_document`] in admission checks,
/// host-float adaptation, header, schema, shape hash, and trailing newline
/// termination, except the S-expression payload omits pretty-print whitespace.
///
/// # Errors
/// Returns diagnostics if the analyzed module or a carried provider is invalid.
pub fn encode_portable_hir_package_document_compact(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
) -> Result<String, Vec<Diagnostic>> {
    prepare_portable_hir_package_document_compact(name, unit, config, host_float_widen)
        .map(|prepared| prepared.text)
}

/// Encode a package-analyzed module as a compact IR-only `.fab` document and
/// return both the document text and the exact post-adaptation
/// [`radix_hir_fhir::HirArtifact`] serialized into it.
///
/// # Errors
/// Returns diagnostics if the analyzed module or a carried provider is invalid.
pub fn prepare_portable_hir_package_document_compact(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
) -> Result<PreparedPortableHirPackageDocument, Vec<Diagnostic>> {
    prepare_portable_hir_package_document_with_layout(
        name,
        unit,
        config,
        host_float_widen,
        SexpLayout::Compact,
    )
}

fn prepare_portable_hir_package_document_with_layout(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    layout: SexpLayout,
) -> Result<PreparedPortableHirPackageDocument, Vec<Diagnostic>> {
    validate_analyzed_for_portable_hir(name, unit)?;
    reject_unsupported_views_for_config(name, unit, config, None)?;
    let relative_path = portable_relative_path(name);
    let mut artifact = crate::hir::serialize::from_analyzed(unit, "", &relative_path);
    artifact.analysis_stamp = 0;
    if host_float_widen {
        artifact = adapt_validated_hir_host_floats_with_roots(
            artifact,
            config,
            &unit.graphics_stage_roots,
        )?;
    }
    let payload = encode_hir_artifact_payload(name, &artifact, layout)?;
    Ok(PreparedPortableHirPackageDocument {
        text: format_ir_only_document(None, &payload),
        artifact,
    })
}

/// Encode a package-analyzed module while also computing pre-widening transport-reuse wire digests
/// from the single constructed [`radix_hir_fhir::HirArtifact`].
///
/// # Errors
/// Returns diagnostics if the analyzed module or a carried provider is invalid, or if wire digest
/// hashing fails.
pub fn prepare_portable_hir_package_document_with_wire_digests(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: Option<&BTreeSet<String>>,
    compact: bool,
) -> Result<PreparedPortableHirPackageWithWireDigests, Vec<Diagnostic>> {
    let layout = if compact {
        SexpLayout::Compact
    } else {
        SexpLayout::Pretty
    };
    if unit.diagnostics.iter().any(Diagnostic::is_error) {
        return Err(unit.diagnostics.clone());
    }
    check_provider_units_healthy_filtered(name, &unit.provider_units, omitted_providers)?;
    let relative_path = portable_relative_path(name);
    let mut artifact = match omitted_providers {
        Some(omitted) if !omitted.is_empty() => {
            crate::hir::serialize::from_analyzed_with_omitted_providers(
                unit,
                "",
                &relative_path,
                omitted,
            )
        }
        Some(_) | None => crate::hir::serialize::from_analyzed(unit, "", &relative_path),
    };
    artifact.analysis_stamp = 0;
    let own_unit_digest = crate::hir::serialize::own_module_wire_digest_from_artifact(
        &mut artifact,
    )
    .map_err(|detail| {
        vec![
            Diagnostic::error(detail)
                .with_phase(DiagnosticPhase::Tool)
                .with_file(name.to_owned()),
        ]
    })?;
    let retained_provider_closure_digest =
        crate::hir::serialize::provider_closure_wire_digest_from_wire(&mut artifact.provider_units)
            .map_err(|detail| {
                vec![
                    Diagnostic::error(detail)
                        .with_phase(DiagnosticPhase::Tool)
                        .with_file(name.to_owned()),
                ]
            })?;
    if host_float_widen {
        artifact = adapt_validated_hir_host_floats_with_roots(
            artifact,
            config,
            &unit.graphics_stage_roots,
        )?;
    }
    let payload = encode_hir_artifact_payload(name, &artifact, layout)?;
    Ok(PreparedPortableHirPackageWithWireDigests {
        document: PreparedPortableHirPackageDocument {
            text: format_ir_only_document(None, &payload),
            artifact,
        },
        own_unit_digest,
        retained_provider_closure_digest,
    })
}

/// Encode a package-analyzed module while omitting proved top-level local
/// provider entries before validation, host-float cloning, or wire snapshotting.
///
/// `omitted_providers` contains exact top-level `ProviderUnitView` keys (raw
/// `import_path` spellings) for local modules emitted as separate package
/// documents. It is never applied recursively into nested provider graphs and
/// never omits `CarriedProviderUnit::Failed` markers. The shared `unit` and
/// its provider arenas are never mutated.
///
/// # Errors
/// Returns diagnostics if the analyzed module or any retained provider is invalid.
pub fn encode_portable_hir_package_document_with_omitted_providers(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: &BTreeSet<String>,
) -> Result<String, Vec<Diagnostic>> {
    prepare_portable_hir_package_document_with_omitted_providers(
        name,
        unit,
        config,
        host_float_widen,
        omitted_providers,
    )
    .map(|prepared| prepared.text)
}

/// Encode a package-analyzed module while omitting proved top-level local
/// provider entries, returning both the `.fab` document text and the exact
/// post-adaptation [`radix_hir_fhir::HirArtifact`] serialized into it.
///
/// # Errors
/// Returns diagnostics if the analyzed module or any retained provider is invalid.
pub fn prepare_portable_hir_package_document_with_omitted_providers(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: &BTreeSet<String>,
) -> Result<PreparedPortableHirPackageDocument, Vec<Diagnostic>> {
    prepare_portable_hir_package_document_with_omitted_providers_and_layout(
        name,
        unit,
        config,
        host_float_widen,
        omitted_providers,
        SexpLayout::Pretty,
    )
}

/// Encode a package-analyzed module with omitted top-level local providers as a
/// compact IR-only `.fab` document.
///
/// Identical to [`encode_portable_hir_package_document_with_omitted_providers`]
/// in provider filtering, admission checks, host-float adaptation, header,
/// schema, shape hash, and trailing newline termination, except the
/// S-expression payload omits pretty-print whitespace.
///
/// # Errors
/// Returns diagnostics if the analyzed module or any retained provider is invalid.
pub fn encode_portable_hir_package_document_with_omitted_providers_compact(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: &BTreeSet<String>,
) -> Result<String, Vec<Diagnostic>> {
    prepare_portable_hir_package_document_with_omitted_providers_compact(
        name,
        unit,
        config,
        host_float_widen,
        omitted_providers,
    )
    .map(|prepared| prepared.text)
}

/// Encode a package-analyzed module with omitted top-level local providers as a
/// compact IR-only `.fab` document and return both the document text and the
/// exact post-adaptation [`radix_hir_fhir::HirArtifact`] serialized into it.
///
/// # Errors
/// Returns diagnostics if the analyzed module or any retained provider is invalid.
pub fn prepare_portable_hir_package_document_with_omitted_providers_compact(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: &BTreeSet<String>,
) -> Result<PreparedPortableHirPackageDocument, Vec<Diagnostic>> {
    prepare_portable_hir_package_document_with_omitted_providers_and_layout(
        name,
        unit,
        config,
        host_float_widen,
        omitted_providers,
        SexpLayout::Compact,
    )
}

fn prepare_portable_hir_package_document_with_omitted_providers_and_layout(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: &BTreeSet<String>,
    layout: SexpLayout,
) -> Result<PreparedPortableHirPackageDocument, Vec<Diagnostic>> {
    if unit.diagnostics.iter().any(Diagnostic::is_error) {
        return Err(unit.diagnostics.clone());
    }
    let filter = (!omitted_providers.is_empty()).then_some(omitted_providers);
    reject_unsupported_views_for_config(name, unit, config, filter)?;
    check_provider_units_healthy_filtered(name, &unit.provider_units, filter)?;
    let relative_path = portable_relative_path(name);
    let mut artifact = if filter.is_some() {
        crate::hir::serialize::from_analyzed_with_omitted_providers(
            unit,
            "",
            &relative_path,
            omitted_providers,
        )
    } else {
        crate::hir::serialize::from_analyzed(unit, "", &relative_path)
    };
    artifact.analysis_stamp = 0;
    if host_float_widen {
        artifact = adapt_validated_hir_host_floats_with_roots(
            artifact,
            config,
            &unit.graphics_stage_roots,
        )?;
    }
    let payload = encode_hir_artifact_payload(name, &artifact, layout)?;
    Ok(PreparedPortableHirPackageDocument {
        text: format_ir_only_document(None, &payload),
        artifact,
    })
}

/// Encode a package-analyzed module directly as an experimental BFAB v1 binary container,
/// bypassing intermediate S-expression text generation.
///
/// Mirrors the exact admission checks, optional top-level local provider omission,
/// canonical `analysis_stamp` zeroing, and optional post-decode host-float adaptation
/// of the text package document helpers. The shared `unit` and its provider arenas are
/// never mutated.
///
/// # Errors
/// Returns diagnostics if the analyzed module, any retained provider, or BFAB encoding fails.
pub fn prepare_portable_hir_package_bfab(
    name: &str,
    unit: &AnalyzedModule,
    config: &Config,
    host_float_widen: bool,
    omitted_providers: Option<&BTreeSet<String>>,
) -> Result<PreparedPortableHirBfabDocument, Vec<Diagnostic>> {
    let mut unit = unit.clone();
    if let Some(omitted) = omitted_providers
        && !omitted.is_empty()
    {
        unit.provider_units = retain_non_omitted_top_level_providers(&unit.provider_units, omitted);
    }
    validate_analyzed_for_portable_hir(name, &unit)?;
    reject_unsupported_views_for_config(name, &unit, config, omitted_providers)?;
    let relative_path = portable_relative_path(name);
    let mut artifact = match omitted_providers {
        Some(omitted) => crate::hir::serialize::from_analyzed_with_omitted_providers(
            &unit,
            "",
            &relative_path,
            omitted,
        ),
        None => crate::hir::serialize::from_analyzed(&unit, "", &relative_path),
    };
    artifact.analysis_stamp = 0;
    if host_float_widen {
        artifact = adapt_validated_hir_host_floats_with_roots(
            artifact,
            config,
            &unit.graphics_stage_roots,
        )?;
    }
    let bytes = radix_hir_fhir::encode_bfab(&artifact).map_err(|error| {
        vec![
            Diagnostic::error(format!(
                "failed to encode experimental BFAB portable HIR: {error}"
            ))
            .with_phase(DiagnosticPhase::Tool)
            .with_file(name.to_owned()),
        ]
    })?;
    Ok(PreparedPortableHirBfabDocument { bytes, artifact })
}

fn retain_non_omitted_top_level_providers(
    view: &ProviderUnitView,
    omitted_providers: &BTreeSet<String>,
) -> ProviderUnitView {
    let mut retained = ProviderUnitView::default();
    for (import_path, carried) in &view.units {
        if matches!(carried, CarriedProviderUnit::Unit(_))
            && omitted_providers.contains(import_path)
        {
            continue;
        }
        retained.insert(import_path, carried.clone());
    }
    retained
}

/// Produce the canonical S-expression HIR payload for source-mode `faber debug hir`.
///
/// Forces fresh source analysis when an authored program is present so the
/// printed payload is byte-identical to `--cache` and `--verify-hir`; loads
/// IR-only `.fab` inputs directly through the normal driver path.
///
/// # Errors
///
/// Returns compiler diagnostics on peeling, preparation, analysis, or encoding failure.
pub fn debug_portable_hir_payload(
    config: &Config,
    name: &str,
    source: &str,
) -> Result<PortableHirOutput, Vec<Diagnostic>> {
    let split = split_frontmatter(source).map_err(|error| {
        vec![source_load_diagnostic(
            name,
            &crate::driver::SourceLoadError::Frontmatter(name.to_owned(), error),
        )]
    })?;
    let effective_source = source_for_hir_cache(source, &split);
    let peeled = peel_raw_source(name, &effective_source)
        .map_err(|error| vec![source_load_diagnostic(name, &error)])?;
    let force_source = peeled.has_program && !peeled.body.trim().is_empty();
    let session = Session::new(config.clone().with_target(Target::HirFhir));
    let (unit, contract) =
        analyze_prepared_program_with_contract(&session, name, &effective_source, force_source)?;
    validate_analyzed_for_portable_hir(name, &unit)?;
    let relative_path = portable_relative_path(name);
    let content_hash = if peeled.has_program {
        portable_hir_imported_interface_digests(&unit.hir, &unit.interner, &contract).map_or_else(
            || portable_hir_freshness_stamp(peeled.body, &[]),
            |digests| portable_hir_freshness_stamp(peeled.body, &digests),
        )
    } else {
        String::new()
    };
    let carriage = if peeled.has_program {
        ProviderCarriageMode::OmitCarried
    } else {
        ProviderCarriageMode::IncludeCarried
    };
    let text = encode_canonical_payload(
        name,
        &unit,
        &content_hash,
        &relative_path,
        carriage,
        None,
        SexpLayout::Pretty,
    )?;
    Ok(PortableHirOutput {
        text,
        diagnostics: unit.diagnostics,
    })
}

/// Force fresh source analysis on an authored `.fab` document and splice or
/// append a freshness-stamped `+++ sexp hir sha256:<stamp>` section while
/// preserving every byte outside the HIR section.
///
/// # Errors
///
/// Returns diagnostics if the document lacks authored source, fails forced
/// source analysis (including retained error diagnostics), declares imports
/// incompatible with portable freshness stamps, or fails canonical encoding.
pub fn refresh_portable_hir_cache(
    config: &Config,
    path: &Path,
    source: &str,
) -> Result<PortableHirOutput, Vec<Diagnostic>> {
    let name = path.display().to_string();
    let split = split_frontmatter(source).map_err(|error| {
        vec![source_load_diagnostic(
            &name,
            &crate::driver::SourceLoadError::Frontmatter(name.clone(), error),
        )]
    })?;
    if !split.has_program || split.body.trim().is_empty() {
        return Err(vec![missing_authored_source_diagnostic(&name)]);
    }
    let effective_source = source_for_hir_cache(source, &split);
    let effective_body = body_after_hir_splice(source, &split);
    let session = Session::new(config.clone().with_target(Target::HirFhir));
    let (unit, contract) =
        analyze_prepared_program_with_contract(&session, &name, &effective_source, true)?;
    validate_analyzed_for_portable_hir(&name, &unit)?;
    let stamp = compute_required_freshness_stamp(&name, &effective_body, &unit, &contract)?;
    let relative_path = portable_relative_path(&name);
    let payload = encode_canonical_payload(
        &name,
        &unit,
        &stamp,
        &relative_path,
        ProviderCarriageMode::OmitCarried,
        None,
        SexpLayout::Pretty,
    )?;
    let text = splice_hir_section(source, &stamp, &payload).map_err(|error| {
        vec![source_load_diagnostic(
            &name,
            &crate::driver::SourceLoadError::Frontmatter(name.clone(), error),
        )]
    })?;
    Ok(PortableHirOutput {
        text,
        diagnostics: unit.diagnostics,
    })
}

/// Independently verify a dual `.fab` document's cached `+++ sexp hir` section
/// without modifying the file.
///
/// Bypasses the cache, forces fresh source analysis, recomputes the driver
/// freshness stamp, and compares the stored payload bytes byte-for-byte against
/// fresh canonical serialization.
///
/// # Errors
///
/// Returns a structured [`PortableHirVerifyFailure`] when authored source or
/// cached HIR is missing, forced analysis fails, the freshness stamp is stale,
/// or stored payload bytes differ from fresh canonical serialization.
pub fn verify_portable_hir_cache(
    config: &Config,
    path: &Path,
    source: &str,
) -> Result<Vec<Diagnostic>, PortableHirVerifyFailure> {
    let name = path.display().to_string();
    let split = split_frontmatter(source).map_err(|error| {
        PortableHirVerifyFailure::AnalysisFailed(vec![source_load_diagnostic(
            &name,
            &crate::driver::SourceLoadError::Frontmatter(name.clone(), error),
        )])
    })?;
    if !split.has_program || split.body.trim().is_empty() {
        return Err(PortableHirVerifyFailure::MissingSource(vec![
            missing_authored_source_diagnostic(&name),
        ]));
    }
    let Some(hir_section) = split.hir_section() else {
        return Err(PortableHirVerifyFailure::MissingCache(
            "missing `+++ sexp hir` cache section".to_owned(),
        ));
    };
    let Some(stored_stamp) = hir_section.digest else {
        return Err(PortableHirVerifyFailure::MissingCache(
            "`+++ sexp hir` section has no `sha256:` freshness stamp".to_owned(),
        ));
    };
    let session = Session::new(config.clone().with_target(Target::HirFhir));
    let (unit, contract) = analyze_prepared_program_with_contract(&session, &name, source, true)
        .map_err(PortableHirVerifyFailure::AnalysisFailed)?;
    validate_analyzed_for_portable_hir(&name, &unit)
        .map_err(PortableHirVerifyFailure::AnalysisFailed)?;
    let expected_stamp = compute_required_freshness_stamp(&name, split.body, &unit, &contract)
        .map_err(PortableHirVerifyFailure::AnalysisFailed)?;
    if stored_stamp != expected_stamp {
        return Err(PortableHirVerifyFailure::StaleStamp {
            stored: stored_stamp.to_owned(),
            expected: expected_stamp,
        });
    }
    let relative_path = portable_relative_path(&name);
    let expected_payload = encode_canonical_payload(
        &name,
        &unit,
        &expected_stamp,
        &relative_path,
        ProviderCarriageMode::OmitCarried,
        None,
        SexpLayout::Pretty,
    )
    .map_err(PortableHirVerifyFailure::AnalysisFailed)?;
    if hir_section.content.as_bytes() != expected_payload.as_bytes() {
        return Err(PortableHirVerifyFailure::PayloadMismatch);
    }
    Ok(unit.diagnostics)
}

fn source_for_hir_cache<'a>(
    source: &'a str,
    split: &crate::driver::SplitFrontmatter<'a>,
) -> std::borrow::Cow<'a, str> {
    if split.has_program
        && split.hir_section().is_none()
        && !source.ends_with('\n')
        && (split.body_byte_offset as usize).saturating_add(split.body.len()) == source.len()
    {
        let mut owned = String::with_capacity(source.len() + 1);
        owned.push_str(source);
        owned.push('\n');
        std::borrow::Cow::Owned(owned)
    } else {
        std::borrow::Cow::Borrowed(source)
    }
}

fn portable_relative_path(name: &str) -> String {
    if name == "-" || name == "<stdin>" {
        return "<stdin>".to_owned();
    }
    Path::new(name)
        .file_name()
        .and_then(|file| file.to_str())
        .unwrap_or(name)
        .to_owned()
}

fn missing_authored_source_diagnostic(name: &str) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        DiagnosticId::MissingFaberSection,
        "portable HIR cache operation requires an authored Faber program section",
    )
    .with_phase(DiagnosticPhase::Parse)
    .with_file(name.to_owned())
}

/// Check the producer's analysis admission separately from wire encoding.
///
/// # Errors
/// Returns analysis diagnostics for a failed root or carried provider.
pub fn validate_analyzed_for_portable_hir(
    name: &str,
    unit: &AnalyzedModule,
) -> Result<(), Vec<Diagnostic>> {
    if unit.diagnostics.iter().any(Diagnostic::is_error) {
        return Err(unit.diagnostics.clone());
    }
    check_provider_units_healthy_filtered(name, &unit.provider_units, None)
}

fn check_provider_units_healthy_filtered(
    name: &str,
    providers: &ProviderUnitView,
    omitted_top_level: Option<&BTreeSet<String>>,
) -> Result<(), Vec<Diagnostic>> {
    for (import_path, carried) in &providers.units {
        match carried {
            CarriedProviderUnit::Failed { message } => {
                return Err(vec![
                    Diagnostic::error(format!(
                        "carried provider `{import_path}` failed analysis: {message}"
                    ))
                    .with_phase(DiagnosticPhase::Typecheck)
                    .with_file(name.to_owned()),
                ]);
            }
            CarriedProviderUnit::Unit(_) => {
                if omitted_top_level.is_some_and(|omitted| omitted.contains(import_path)) {
                    continue;
                }
                if let Some(provider) = carried.lock_unit() {
                    if provider.diagnostics.iter().any(Diagnostic::is_error) {
                        return Err(provider.diagnostics.clone());
                    }
                    check_provider_units_healthy_filtered(import_path, &provider.nested, None)?;
                }
            }
        }
    }
    Ok(())
}

fn compute_required_freshness_stamp(
    name: &str,
    body: &str,
    unit: &AnalyzedModule,
    contract: &ModuleImportContract,
) -> Result<String, Vec<Diagnostic>> {
    let Some(digests) =
        portable_hir_imported_interface_digests(&unit.hir, &unit.interner, contract)
    else {
        return Err(vec![
            Diagnostic::error("cannot compute portable HIR freshness stamp for imports outside the portable contract")
                .with_phase(DiagnosticPhase::Tool)
                .with_file(name.to_owned())
                .with_arg("issue", "portable_hir_unproven_imports"),
        ]);
    };
    Ok(portable_hir_freshness_stamp(body, &digests))
}

fn encode_canonical_payload(
    name: &str,
    unit: &AnalyzedModule,
    content_hash: &str,
    relative_path: &str,
    carriage: ProviderCarriageMode,
    omitted_providers: Option<&BTreeSet<String>>,
    layout: SexpLayout,
) -> Result<String, Vec<Diagnostic>> {
    build_and_encode_canonical_payload(
        name,
        unit,
        content_hash,
        relative_path,
        carriage,
        omitted_providers,
        layout,
    )
    .map(|(payload, _)| payload)
}

fn build_and_encode_canonical_payload(
    name: &str,
    unit: &AnalyzedModule,
    content_hash: &str,
    relative_path: &str,
    carriage: ProviderCarriageMode,
    omitted_providers: Option<&BTreeSet<String>>,
    layout: SexpLayout,
) -> Result<(String, radix_hir_fhir::HirArtifact), Vec<Diagnostic>> {
    let mut artifact = match omitted_providers {
        Some(omitted) => crate::hir::serialize::from_analyzed_with_omitted_providers(
            unit,
            content_hash,
            relative_path,
            omitted,
        ),
        None => crate::hir::serialize::from_analyzed(unit, content_hash, relative_path),
    };
    // Live-process atomic counters are not content identity; zeroing keeps
    // canonical payloads byte-identical across processes and repeated refreshes.
    artifact.analysis_stamp = 0;
    if carriage == ProviderCarriageMode::OmitCarried {
        artifact.provider_units.clear();
    }
    let payload = encode_hir_artifact_payload(name, &artifact, layout)?;
    Ok((payload, artifact))
}

/// Encode a package-analyzed module as a target-neutral Canonical HIR `format 1` `.fab` document.
///
/// # Errors
/// Returns diagnostics if the analyzed module, any retained provider, or canonical encoding fails.
pub fn encode_canonical_hir_package_document(
    name: &str,
    unit: &AnalyzedModule,
    omitted_providers: Option<&BTreeSet<String>>,
    compact: bool,
) -> Result<String, Vec<Diagnostic>> {
    prepare_canonical_hir_package_document(name, unit, omitted_providers, compact)
        .map(|prepared| prepared.text)
}

/// Encode a package-analyzed module as Canonical HIR `format 1` text and return both the
/// `.fab` document and the serialized [`radix_hir_fhir::HirArtifact`].
///
/// # Errors
/// Returns diagnostics if the analyzed module, any retained provider, or canonical encoding fails.
pub fn prepare_canonical_hir_package_document(
    name: &str,
    unit: &AnalyzedModule,
    omitted_providers: Option<&BTreeSet<String>>,
    compact: bool,
) -> Result<PreparedPortableHirPackageDocument, Vec<Diagnostic>> {
    let mut unit = unit.clone();
    if let Some(omitted) = omitted_providers
        && !omitted.is_empty()
    {
        unit.provider_units = retain_non_omitted_top_level_providers(&unit.provider_units, omitted);
    }
    validate_analyzed_for_portable_hir(name, &unit)?;
    let relative_path = portable_relative_path(name);
    let mut artifact = match omitted_providers {
        Some(omitted) => crate::hir::serialize::from_analyzed_with_omitted_providers(
            &unit,
            "",
            &relative_path,
            omitted,
        ),
        None => crate::hir::serialize::from_analyzed(&unit, "", &relative_path),
    };
    artifact.analysis_stamp = 0;
    let layout = if compact {
        SexpLayout::Compact
    } else {
        SexpLayout::Pretty
    };
    let payload = encode_canonical_hir_artifact_payload(name, &artifact, layout)?;
    Ok(PreparedPortableHirPackageDocument {
        text: format_ir_only_document(None, &payload),
        artifact,
    })
}

/// Encode a package-analyzed module directly as a BFAB v1 container carrying Canonical HIR
/// `format 1` (`TOC[0].tier_schema_version = 1` with `SECTION_FLAG_ITEM_INDEX`).
///
/// # Errors
/// Returns diagnostics if the analyzed module, any retained provider, or BFAB encoding fails.
pub fn prepare_canonical_hir_package_bfab(
    name: &str,
    unit: &AnalyzedModule,
    omitted_providers: Option<&BTreeSet<String>>,
) -> Result<PreparedPortableHirBfabDocument, Vec<Diagnostic>> {
    let mut unit = unit.clone();
    if let Some(omitted) = omitted_providers
        && !omitted.is_empty()
    {
        unit.provider_units = retain_non_omitted_top_level_providers(&unit.provider_units, omitted);
    }
    validate_analyzed_for_portable_hir(name, &unit)?;
    let relative_path = portable_relative_path(name);
    let mut artifact = match omitted_providers {
        Some(omitted) => crate::hir::serialize::from_analyzed_with_omitted_providers(
            &unit,
            "",
            &relative_path,
            omitted,
        ),
        None => crate::hir::serialize::from_analyzed(&unit, "", &relative_path),
    };
    artifact.analysis_stamp = 0;
    let bytes = radix_hir_fhir::encode_canonical_bfab(&artifact).map_err(|error| {
        vec![
            Diagnostic::error(format!(
                "failed to encode canonical HIR format 1 BFAB: {error}"
            ))
            .with_phase(DiagnosticPhase::Tool)
            .with_file(name.to_owned()),
        ]
    })?;
    Ok(PreparedPortableHirBfabDocument { bytes, artifact })
}

fn encode_canonical_hir_artifact_payload(
    name: &str,
    artifact: &radix_hir_fhir::HirArtifact,
    layout: SexpLayout,
) -> Result<String, Vec<Diagnostic>> {
    let mut payload = match layout {
        SexpLayout::Pretty => radix_hir_fhir::encode_canonical_sexp(artifact),
        SexpLayout::Compact => radix_hir_fhir::encode_canonical_sexp_compact(artifact),
    }
    .map_err(|error| {
        vec![
            Diagnostic::error(format!("failed to encode canonical HIR format 1: {error}"))
                .with_phase(DiagnosticPhase::Tool)
                .with_file(name.to_owned()),
        ]
    })?;
    if !payload.ends_with('\n') {
        payload.push('\n');
    }
    Ok(payload)
}

fn encode_hir_artifact_payload(
    name: &str,
    artifact: &radix_hir_fhir::HirArtifact,
    layout: SexpLayout,
) -> Result<String, Vec<Diagnostic>> {
    let mut payload = match layout {
        SexpLayout::Pretty => radix_hir_fhir::encode_sexp(artifact),
        SexpLayout::Compact => radix_hir_fhir::encode_sexp_compact(artifact),
    }
    .map_err(|error| {
        vec![
            Diagnostic::error(format!("failed to encode canonical portable HIR: {error}"))
                .with_phase(DiagnosticPhase::Tool)
                .with_file(name.to_owned()),
        ]
    })?;
    if !payload.ends_with('\n') {
        payload.push('\n');
    }
    Ok(payload)
}

fn format_ir_only_document(edition: Option<&str>, payload: &str) -> String {
    let digest = portable_hir_payload_digest(payload);
    let mut out = String::with_capacity(payload.len() + 128);
    out.push_str("+++ toml\nlocale = \"en\"\n");
    if let Some(edition) = edition {
        let trimmed = edition.trim();
        if !trimmed.is_empty() {
            out.push_str("edition = ");
            out.push_str(&toml::Value::String(trimmed.to_owned()).to_string());
            out.push('\n');
        }
    }
    out.push_str("\n+++ sexp hir sha256:");
    out.push_str(&digest);
    out.push('\n');
    out.push_str(payload);
    out
}

#[cfg(test)]
#[path = "portable_hir_widen_test.rs"]
mod widen_tests;
