//! Standalone schema-1 LIR document emission and stamped `--cache` refresh.
//!
//! Analyzes source, lowers validated MIR through `radix-lir-lower`, validates
//! the program with `radix-lir`, and encodes `(lir (schema 1) ...)`. The
//! lowering target is the fixed `clif-host` profile, so the document does not
//! depend on the host the command runs on. Unsupported MIR is a classified
//! refusal: no partial document is returned.
//!
//! A dual document carrying a stamped `+++ sexp lir sha256:<hex>` section whose
//! freshness stamp matches the current authored body and direct imported-interface
//! digests — and whose payload decodes and validates for `clif-host` — is reused
//! without re-lowering MIR or LIR. Stale, unstamped, or invalid sections are
//! dropped and re-emitted on `--cache` and ignored in favor of fresh lowering on
//! `emit --target lir`.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use radix_lir::sexp::SCHEMA_VERSION;
use radix_lir::{CallConv, Endian, Target};
use radix_lir_lower::LowerConfig;

use crate::driver::{
    AnalyzedModule, Config, Session, SplitFrontmatter, body_after_lir_splice,
    portable_hir_imported_interface_digests, source_load_diagnostic, splice_lir_section,
    split_frontmatter,
};
use crate::inspect::{format_mir_frontend_diagnostics, source_file};

/// Counts how many times a fresh `+++ sexp lir sha256:<hex>` section was reused
/// without re-lowering MIR or LIR.
static LIR_SECTION_CACHE_HITS: AtomicUsize = AtomicUsize::new(0);

/// Return and reset the number of fresh `+++ sexp lir` cache hits observed in this process.
#[must_use]
pub fn take_lir_section_cache_hits() -> usize {
    LIR_SECTION_CACHE_HITS.swap(0, Ordering::Relaxed)
}

/// Canonical LIR document text plus retained analysis diagnostics.
#[derive(Debug, Clone)]
pub struct PortableLirOutput {
    /// Full dual document after splice, or a standalone `+++ sexp lir` document.
    pub text: String,
    /// Soft diagnostics retained from analysis. They do not fail emission.
    pub diagnostics: Vec<crate::diagnostics::Diagnostic>,
}

/// Validated in-memory [`radix_lir::Program`] plus retained analysis diagnostics,
/// prepared without S-expression serialization.
#[derive(Debug, Clone)]
pub struct PortableLirProgramOutput {
    /// Validated LIR program ready for in-process sealed-IR emitters.
    pub program: radix_lir::Program,
    /// Soft diagnostics retained from analysis. They do not fail emission.
    pub diagnostics: Vec<crate::diagnostics::Diagnostic>,
}

/// Default layout ABI contract version encoded into the host LIR freshness profile.
pub const PORTABLE_LIR_LAYOUT_VERSION: u32 = 1;

/// Explicit profile-specific host LIR key inputs bound into `+++ sexp lir sha256:<hex>`.
///
/// The current `clif-host` derivation stays intentionally profile-specific pending canonical IR
/// work: schema version, target identity, effective ABI/layout fields, capability feature set,
/// and lowering settings all participate in the freshness stamp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortableLirProfile {
    /// LIR S-expression wire schema version.
    pub schema_version: u64,
    /// Profile-specific target identifier (currently `"clif-host"`).
    pub target_id: String,
    /// Effective pointer width in bytes.
    pub ptr_bytes: u32,
    /// Effective target byte order.
    pub endian: Endian,
    /// Effective stack alignment in bytes.
    pub stack_align: u32,
    /// Effective ABI red-zone size in bytes.
    pub red_zone_bytes: u32,
    /// Effective native SIMD vector width in bytes.
    pub simd_bytes: u32,
    /// Maximum scalar register returns for the internal fast calling convention.
    pub max_fast_returns: usize,
    /// Primary internal calling convention wire name (matching `CallConv::FaberFast.name()`).
    pub call_conv: &'static str,
    /// Physical aggregate layout contract version.
    pub layout_version: u32,
    /// Sorted target capability feature names (matching `radix_lir::Feature::name`).
    pub features: Vec<&'static str>,
    /// Mirrors `radix_lir_lower::LowerConfig::thread_arena`.
    pub thread_arena: bool,
    /// Mirrors `radix_lir_lower::LowerConfig::inline_host_rt`.
    pub inline_host_rt: bool,
    /// Mirrors `crate::mir::MirLoweringOptions::infer_kernel_helpers`.
    pub infer_kernel_helpers: bool,
}

impl PortableLirProfile {
    /// Construct a profile from a concrete `radix_lir::Target` and lowering settings.
    #[must_use]
    pub fn for_target(
        target: &Target,
        lower_config: LowerConfig,
        infer_kernel_helpers: bool,
    ) -> Self {
        let mut features: Vec<&'static str> = target
            .features
            .iter()
            .map(|feature| feature.name())
            .collect();
        features.sort_unstable();
        Self {
            schema_version: SCHEMA_VERSION,
            target_id: target.id.0.clone(),
            ptr_bytes: target.ptr_bytes,
            endian: target.endian,
            stack_align: target.stack_align,
            red_zone_bytes: target.red_zone_bytes,
            simd_bytes: target.simd_bytes,
            max_fast_returns: target.max_fast_returns,
            call_conv: CallConv::FaberFast.name(),
            layout_version: PORTABLE_LIR_LAYOUT_VERSION,
            features,
            thread_arena: lower_config.thread_arena,
            inline_host_rt: lower_config.inline_host_rt,
            infer_kernel_helpers,
        }
    }

    /// Fixed default `clif-host` profile matching the service's native host lowering settings.
    #[must_use]
    pub fn clif_host() -> Self {
        Self::clif_host_with_options(
            LowerConfig::native_host(),
            crate::driver::DeviceMode::default().infers_local_kernel_helpers(),
        )
    }

    /// Fixed `clif-host` profile paired with explicit lowering settings.
    #[must_use]
    pub fn clif_host_with_options(lower_config: LowerConfig, infer_kernel_helpers: bool) -> Self {
        Self::for_target(&Target::clif_host(), lower_config, infer_kernel_helpers)
    }
}

/// Compute the freshness stamp for `+++ sexp lir sha256:<hex>` under the default `clif-host` profile.
///
/// Covers the LIR S-expression schema version, the fixed `clif-host` target
/// profile, effective ABI and layout fields, lowering settings, the verbatim
/// authored body bytes, and the sorted direct imported-interface digests. Every
/// variable-length input is length-prefixed so different input sequences cannot
/// collide by concatenation.
#[must_use]
pub fn portable_lir_freshness_stamp(body: &str, imported_interface_digests: &[String]) -> String {
    portable_lir_freshness_stamp_for_profile(
        &PortableLirProfile::clif_host(),
        body,
        imported_interface_digests,
    )
}

/// Compute the freshness stamp for `+++ sexp lir sha256:<hex>` under an explicit [`PortableLirProfile`].
#[must_use]
pub fn portable_lir_freshness_stamp_for_profile(
    profile: &PortableLirProfile,
    body: &str,
    imported_interface_digests: &[String],
) -> String {
    let mut digests = imported_interface_digests.to_vec();
    digests.sort_unstable();
    let mut features = profile.features.clone();
    features.sort_unstable();
    let endian_tag = match profile.endian {
        Endian::Little => 1_u8,
        Endian::Big => 2_u8,
    };
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"lir.profile.v1\0");
    bytes.extend_from_slice(&profile.schema_version.to_be_bytes());
    bytes.extend_from_slice(&(profile.target_id.len() as u64).to_be_bytes());
    bytes.extend_from_slice(profile.target_id.as_bytes());
    bytes.extend_from_slice(&profile.ptr_bytes.to_be_bytes());
    bytes.push(endian_tag);
    bytes.extend_from_slice(&profile.stack_align.to_be_bytes());
    bytes.extend_from_slice(&profile.red_zone_bytes.to_be_bytes());
    bytes.extend_from_slice(&profile.simd_bytes.to_be_bytes());
    bytes.extend_from_slice(&(profile.max_fast_returns as u64).to_be_bytes());
    bytes.extend_from_slice(&(profile.call_conv.len() as u64).to_be_bytes());
    bytes.extend_from_slice(profile.call_conv.as_bytes());
    bytes.extend_from_slice(&profile.layout_version.to_be_bytes());
    bytes.extend_from_slice(&(features.len() as u64).to_be_bytes());
    for feature in features {
        bytes.extend_from_slice(&(feature.len() as u64).to_be_bytes());
        bytes.extend_from_slice(feature.as_bytes());
    }
    bytes.push(u8::from(profile.thread_arena));
    bytes.push(u8::from(profile.inline_host_rt));
    bytes.push(u8::from(profile.infer_kernel_helpers));
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(body.as_bytes());
    bytes.extend_from_slice(&(digests.len() as u64).to_be_bytes());
    for digest in digests {
        bytes.extend_from_slice(&(digest.len() as u64).to_be_bytes());
        bytes.extend_from_slice(digest.as_bytes());
    }
    handroll::sha256_hex(&bytes)
}

#[cfg(test)]
fn portable_lir_freshness_stamp_for(
    schema_version: u64,
    target_id: &str,
    body: &str,
    imported_interface_digests: &[String],
) -> String {
    let mut profile = PortableLirProfile::clif_host();
    profile.schema_version = schema_version;
    profile.target_id = target_id.to_owned();
    portable_lir_freshness_stamp_for_profile(&profile, body, imported_interface_digests)
}

/// Analyzed module plus the freshness facts retained for portable LIR caching.
struct AnalyzedForLir {
    analysis: AnalyzedModule,
    infer_kernel_helpers: bool,
    imported_interface_digests: Option<Vec<String>>,
    diagnostics: Vec<crate::diagnostics::Diagnostic>,
}

/// Analyze `raw_source` and emit one standalone `+++ sexp lir` document.
///
/// When `raw_source` carries a fresh, valid `+++ sexp lir sha256:<hex>` section
/// whose stamp matches the authored body and direct imported-interface digests,
/// the cached payload is emitted directly without re-lowering MIR or LIR.
///
/// # Errors
///
/// Returns human-readable lines for preparation, analysis, MIR lowering,
/// unsupported MIR, LIR validation, or encode failures. A refusal returns no
/// document text.
pub fn emit_portable_lir_document(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<PortableLirOutput, Vec<String>> {
    emit_portable_lir_document_with_format(name, raw_source, config, false)
}

/// Failure from portable LIR emission, preserving structured frontend diagnostics
/// so callers can render them through their chosen diagnostic locale pack.
#[derive(Debug, Clone)]
pub enum PortableLirError {
    /// Structured preparation, analysis, or contract-gate diagnostics.
    Diagnostics(Vec<crate::diagnostics::Diagnostic>),
    /// Preformatted source, lowering, validation, or encoding error lines.
    Messages(Vec<String>),
}

impl PortableLirError {
    fn into_messages(self, name: &str, raw_source: &str) -> Vec<String> {
        match self {
            Self::Diagnostics(diagnostics) => {
                match source_file(name.to_owned(), raw_source.to_owned()) {
                    Ok(file) => format_mir_frontend_diagnostics(&file, diagnostics),
                    Err(_) => diagnostics
                        .into_iter()
                        .map(|diagnostic| crate::diagnostics::render_plain(&diagnostic))
                        .collect(),
                }
            }
            Self::Messages(messages) => messages,
        }
    }
}

/// Analyze `raw_source` and emit one standalone `+++ sexp lir` document in either
/// legacy `(schema 1)` (`canonical == false`) or canonical `(format 1) (requires (...))`
/// (`canonical == true`) form.
///
/// # Errors
///
/// Returns human-readable lines for preparation, analysis, MIR lowering,
/// unsupported MIR, LIR validation, or encode failures. A refusal returns no
/// document text.
pub fn emit_portable_lir_document_with_format(
    name: &str,
    raw_source: &str,
    config: Config,
    canonical: bool,
) -> Result<PortableLirOutput, Vec<String>> {
    emit_portable_lir_document_with_diagnostics(name, raw_source, config, canonical)
        .map_err(|error| error.into_messages(name, raw_source))
}

/// Analyze `raw_source` and emit one standalone `+++ sexp lir` document while
/// preserving structured frontend diagnostics on error so callers can render
/// them through a diagnostic locale pack.
///
/// # Errors
///
/// Returns [`PortableLirError::Diagnostics`] for preparation, analysis, or
/// `@contract` target-gate failures, and [`PortableLirError::Messages`] for
/// source, MIR/LIR lowering, validation, or encoding failures.
pub fn emit_portable_lir_document_with_diagnostics(
    name: &str,
    raw_source: &str,
    config: Config,
    canonical: bool,
) -> Result<PortableLirOutput, PortableLirError> {
    let analyzed = analyze_for_portable_lir(name, raw_source, config)?;
    let profile = PortableLirProfile::clif_host_with_options(
        LowerConfig::native_host(),
        analyzed.infer_kernel_helpers,
    );
    let expected_family = if canonical {
        radix_lir::sexp::WireFamily::Canonical
    } else {
        radix_lir::sexp::WireFamily::Legacy
    };
    if let Ok(split) = split_frontmatter(raw_source)
        && split.has_program
        && let Some(cached_payload) = try_reuse_fresh_lir_section(
            &split,
            &profile,
            analyzed.imported_interface_digests.as_deref(),
            expected_family,
        )
    {
        return Ok(PortableLirOutput {
            text: format_standalone_lir(cached_payload),
            diagnostics: analyzed.diagnostics,
        });
    }
    let payload = lower_and_encode_lir(&analyzed, canonical).map_err(PortableLirError::Messages)?;
    Ok(PortableLirOutput {
        text: format_standalone_lir(&payload),
        diagnostics: analyzed.diagnostics,
    })
}

/// Analyze `raw_source` and produce a validated in-memory [`radix_lir::Program`]
/// without S-expression encoding, reusing a fresh `+++ sexp lir` cache section
/// when present.
///
/// # Errors
///
/// Returns [`PortableLirError::Diagnostics`] for preparation, analysis, or
/// `@contract` target-gate failures, and [`PortableLirError::Messages`] for
/// source, MIR/LIR lowering, or validation failures.
pub fn emit_portable_lir_program_with_diagnostics(
    name: &str,
    raw_source: &str,
    config: Config,
    canonical: bool,
) -> Result<PortableLirProgramOutput, PortableLirError> {
    let analyzed = analyze_for_portable_lir(name, raw_source, config)?;
    let profile = PortableLirProfile::clif_host_with_options(
        LowerConfig::native_host(),
        analyzed.infer_kernel_helpers,
    );
    let expected_family = if canonical {
        radix_lir::sexp::WireFamily::Canonical
    } else {
        radix_lir::sexp::WireFamily::Legacy
    };
    if let Ok(split) = split_frontmatter(raw_source)
        && split.has_program
        && let Some(cached_program) = try_reuse_fresh_lir_program(
            &split,
            &profile,
            analyzed.imported_interface_digests.as_deref(),
            expected_family,
        )
    {
        return Ok(PortableLirProgramOutput {
            program: cached_program,
            diagnostics: analyzed.diagnostics,
        });
    }
    let program = lower_and_validate_lir(&analyzed).map_err(PortableLirError::Messages)?;
    Ok(PortableLirProgramOutput {
        program,
        diagnostics: analyzed.diagnostics,
    })
}

/// Analyze source and lower a fresh wasm32 LIR program without reusing portable LIR cache data.
///
/// # Errors
/// Returns diagnostics or lowering and validation errors as for portable LIR emission.
pub fn emit_wasm32_lir_program_with_diagnostics(
    name: &str,
    raw_source: &str,
    config: Config,
    _canonical: bool,
) -> Result<PortableLirProgramOutput, PortableLirError> {
    let analyzed = analyze_for_portable_lir(name, raw_source, config)?;
    let program = lower_analyzed_lir(&analyzed, true).map_err(PortableLirError::Messages)?;
    Ok(PortableLirProgramOutput {
        program,
        diagnostics: analyzed.diagnostics,
    })
}

/// Splice or append a stamped `+++ sexp lir sha256:<hex>` section into `source`.
///
/// A fresh, valid `+++ sexp lir sha256:<hex>` section is left byte-identical
/// without re-lowering. An absent, unstamped, stale, or invalid LIR section is
/// dropped and re-emitted with a fresh stamp.
///
/// # Errors
///
/// Returns human-readable lines when the file lacks authored source, analysis
/// fails, an import lies outside the portable contract, MIR/LIR lowering or
/// validation fails, or frontmatter splicing fails.
pub fn refresh_portable_lir_cache(
    config: &Config,
    path: &Path,
    source: &str,
) -> Result<PortableLirOutput, Vec<String>> {
    let name = path.display().to_string();
    let split = split_frontmatter(source).map_err(|error| {
        let diagnostic = source_load_diagnostic(
            &name,
            &crate::driver::SourceLoadError::Frontmatter(name.clone(), error),
        );
        vec![diagnostic.message]
    })?;
    if !split.has_program || split.body.trim().is_empty() {
        return Err(vec![format!(
            "error: `{name}` has no authored Faber source to refresh a LIR cache from"
        )]);
    }
    let analyzed = analyze_for_portable_lir(&name, source, config.clone())
        .map_err(|error| error.into_messages(&name, source))?;
    let Some(digests) = analyzed.imported_interface_digests.as_ref() else {
        return Err(vec![format!(
            "error: `{name}` cannot compute a portable LIR freshness stamp for imports outside the portable contract"
        )]);
    };
    let profile = PortableLirProfile::clif_host_with_options(
        LowerConfig::native_host(),
        analyzed.infer_kernel_helpers,
    );
    if try_reuse_fresh_lir_section(
        &split,
        &profile,
        Some(digests.as_slice()),
        radix_lir::sexp::WireFamily::Legacy,
    )
    .is_some()
    {
        return Ok(PortableLirOutput {
            text: source.to_owned(),
            diagnostics: analyzed.diagnostics,
        });
    }
    let effective_body = body_after_lir_splice(source, &split);
    let stamp = portable_lir_freshness_stamp_for_profile(&profile, &effective_body, digests);
    let payload = lower_and_encode_lir(&analyzed, false)?;
    let text = splice_lir_section(source, Some(&stamp), &payload).map_err(|error| {
        let diagnostic = source_load_diagnostic(
            &name,
            &crate::driver::SourceLoadError::Frontmatter(name.clone(), error),
        );
        vec![diagnostic.message]
    })?;
    Ok(PortableLirOutput {
        text,
        diagnostics: analyzed.diagnostics,
    })
}

fn attach_source_file(
    source_file: &crate::driver::SourceFile,
    diagnostics: Vec<crate::diagnostics::Diagnostic>,
) -> Vec<crate::diagnostics::Diagnostic> {
    diagnostics
        .into_iter()
        .map(|diagnostic| {
            if diagnostic.file.is_empty() {
                diagnostic.with_file(source_file.name.clone())
            } else {
                diagnostic
            }
        })
        .collect()
}

fn analyze_for_portable_lir(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<AnalyzedForLir, PortableLirError> {
    let source_file = source_file(name.to_owned(), raw_source.to_owned())
        .map_err(|error| PortableLirError::Messages(vec![error]))?;
    let target = match config.target {
        crate::codegen::Target::MirClif | crate::codegen::Target::MirStepper => config.target,
        _ => crate::codegen::Target::MirClif,
    };
    let session = Session::new(config.with_target(target));
    let prepared = match crate::program::prepare_program_module_for_name(
        &source_file.name,
        raw_source,
        &session,
    ) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return Err(PortableLirError::Diagnostics(attach_source_file(
                &source_file,
                vec![*diagnostic],
            )));
        }
    };
    let contract = prepared.contract.clone();
    let analysis = match crate::driver::analyze_source(
        &prepared.session,
        &source_file.name,
        raw_source,
        crate::driver::AnalyzeRequest {
            cli_program: None,
            contract,
        },
    ) {
        Ok(analysis) => analysis,
        Err(diagnostics) => {
            return Err(PortableLirError::Diagnostics(attach_source_file(
                &source_file,
                diagnostics,
            )));
        }
    };
    if let Err(diagnostic) = crate::driver::require_contract_execution_target(&analysis, target) {
        return Err(PortableLirError::Diagnostics(attach_source_file(
            &source_file,
            vec![*diagnostic],
        )));
    }
    let imported_interface_digests = portable_hir_imported_interface_digests(
        &analysis.hir,
        &analysis.interner,
        &prepared.contract,
    );
    let infer_kernel_helpers = prepared
        .session
        .config
        .device_mode
        .infers_local_kernel_helpers();
    // Soft diagnostics stay on the success value, the same channel portable AIR uses.
    let diagnostics = analysis.diagnostics.clone();
    Ok(AnalyzedForLir {
        analysis,
        infer_kernel_helpers,
        imported_interface_digests,
        diagnostics,
    })
}

fn try_reuse_fresh_lir_section<'a>(
    split: &'a SplitFrontmatter<'a>,
    profile: &PortableLirProfile,
    imported_interface_digests: Option<&[String]>,
    expected_family: radix_lir::sexp::WireFamily,
) -> Option<&'a str> {
    let section = split.lir_section()?;
    let stamp = section.digest?;
    let digests = imported_interface_digests?;
    if stamp != portable_lir_freshness_stamp_for_profile(profile, split.body, digests) {
        return None;
    }
    let decoded = radix_lir::sexp::decode_with_header(section.content).ok()?;
    if decoded.header.family != expected_family {
        return None;
    }
    radix_lir::validate(&decoded.program).ok()?;
    LIR_SECTION_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    Some(section.content)
}

fn try_reuse_fresh_lir_program(
    split: &SplitFrontmatter<'_>,
    profile: &PortableLirProfile,
    imported_interface_digests: Option<&[String]>,
    expected_family: radix_lir::sexp::WireFamily,
) -> Option<radix_lir::Program> {
    let section = split.lir_section()?;
    let stamp = section.digest?;
    let digests = imported_interface_digests?;
    if stamp != portable_lir_freshness_stamp_for_profile(profile, split.body, digests) {
        return None;
    }
    let decoded = radix_lir::sexp::decode_with_header(section.content).ok()?;
    if decoded.header.family != expected_family {
        return None;
    }
    radix_lir::validate(&decoded.program).ok()?;
    LIR_SECTION_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    Some(decoded.program)
}

/// Lower a validated MIR program to a validated in-memory [`radix_lir::Program`]
/// without S-expression encoding.
///
/// # Errors
///
/// Returns human-readable error lines when `radix-lir-lower` refuses an unsupported
/// MIR construct or when `radix-lir` validation fails.
pub fn lower_validated_mir_to_lir_program_with_options(
    validated: &crate::mir::ValidatedMir<'_>,
    cli_help: Option<&str>,
    prune_unreachable: bool,
) -> Result<radix_lir::Program, Vec<String>> {
    let options = radix_lir_lower::LowerOptions {
        config: LowerConfig::native_host(),
        cli_help,
        prune_unreachable,
    };
    let program = match radix_lir_lower::lower_program_with_options(validated, options) {
        Ok(program) => program,
        Err(error) => return Err(vec![format!("error: {error}")]),
    };
    if let Err(errors) = radix_lir::validate(&program) {
        return Err(errors
            .iter()
            .map(|error| format!("error: {error}"))
            .collect());
    }
    Ok(program)
}

/// Lower validated MIR using the wasm32-specific entry and metadata handling.
///
/// # Errors
/// Returns human-readable errors if lowering or LIR validation fails.
pub fn lower_wasm32_lir_program_with_options(
    validated: &crate::mir::ValidatedMir<'_>,
    cli_help: Option<&str>,
    prune_unreachable: bool,
) -> Result<radix_lir::Program, Vec<String>> {
    let options = radix_lir_lower::LowerOptions {
        config: LowerConfig::canonical(),
        cli_help,
        prune_unreachable,
    };
    let program = radix_lir_lower::lower_wasm32_program_with_options(validated, options)
        .map_err(|error| vec![format!("error: {error}")])?;
    if let Err(errors) = radix_lir::validate(&program) {
        return Err(errors
            .iter()
            .map(|error| format!("error: {error}"))
            .collect());
    }
    Ok(program)
}

/// Lower a validated MIR program (such as a Norma-linked package MIR image) to a
/// standalone schema-1 `+++ sexp lir` document.
///
/// # Errors
///
/// Returns human-readable error lines when `radix-lir-lower` refuses an unsupported
/// MIR construct or when `radix-lir` validation fails.
pub fn lower_validated_mir_to_lir_document(
    validated: &crate::mir::ValidatedMir<'_>,
) -> Result<String, Vec<String>> {
    lower_validated_mir_to_lir_document_with_format(validated, false)
}

/// Lower a validated MIR program to a standalone `+++ sexp lir` document in either
/// legacy `(schema 1)` (`canonical == false`) or canonical `(format 1) (requires (...))`
/// (`canonical == true`) form.
///
/// # Errors
///
/// Returns human-readable error lines when `radix-lir-lower` refuses an unsupported
/// MIR construct or when `radix-lir` validation fails.
pub fn lower_validated_mir_to_lir_document_with_format(
    validated: &crate::mir::ValidatedMir<'_>,
    canonical: bool,
) -> Result<String, Vec<String>> {
    lower_validated_mir_to_lir_document_with_options(validated, canonical, None, false)
}

/// Lower a validated MIR program to a standalone `+++ sexp lir` document with optional
/// native `--help` text and unreachable-function pruning.
///
/// # Errors
///
/// Returns human-readable error lines when `radix-lir-lower` refuses an unsupported
/// MIR construct or when `radix-lir` validation fails.
pub fn lower_validated_mir_to_lir_document_with_options(
    validated: &crate::mir::ValidatedMir<'_>,
    canonical: bool,
    cli_help: Option<&str>,
    prune_unreachable: bool,
) -> Result<String, Vec<String>> {
    let program =
        lower_validated_mir_to_lir_program_with_options(validated, cli_help, prune_unreachable)?;
    let encoded = if canonical {
        radix_lir::sexp::encode_canonical(&program)
    } else {
        radix_lir::sexp::encode(&program)
    };
    Ok(format_standalone_lir(&encoded.to_string_pretty()))
}

fn lower_and_validate_lir(analyzed: &AnalyzedForLir) -> Result<radix_lir::Program, Vec<String>> {
    lower_analyzed_lir(analyzed, false)
}

fn lower_analyzed_lir(
    analyzed: &AnalyzedForLir,
    wasm32: bool,
) -> Result<radix_lir::Program, Vec<String>> {
    let options = crate::mir::MirLoweringOptions {
        infer_kernel_helpers: analyzed.infer_kernel_helpers,
        reduction_labeled_coordinates: std::sync::Arc::new(
            analyzed
                .analysis
                .presentation
                .loops
                .labeled_coordinates
                .clone(),
        ),
        reduction_group_key_candidates: std::sync::Arc::new(
            analyzed
                .analysis
                .presentation
                .loops
                .group_key_candidates
                .clone(),
        ),
        ..crate::mir::MirLoweringOptions::default()
    };
    let lowered =
        match crate::mir::lower_analyzed_unit(analyzed.analysis.application_view(), options) {
            Ok(lowered) => lowered,
            Err(errors) => {
                return Err(errors
                    .into_iter()
                    .map(|err| format!("error: {}", err.message))
                    .collect());
            }
        };
    if wasm32 {
        lower_wasm32_lir_program_with_options(&lowered.validated, None, true)
    } else {
        lower_validated_mir_to_lir_program_with_options(&lowered.validated, None, true)
    }
}

fn lower_and_encode_lir(analyzed: &AnalyzedForLir, canonical: bool) -> Result<String, Vec<String>> {
    let program = lower_and_validate_lir(analyzed)?;
    let encoded = if canonical {
        radix_lir::sexp::encode_canonical(&program)
    } else {
        radix_lir::sexp::encode(&program)
    };
    Ok(encoded.to_string_pretty())
}

fn format_standalone_lir(payload: &str) -> String {
    let mut text = String::with_capacity(payload.len() + 16);
    text.push_str("+++ sexp lir\n");
    text.push_str(payload);
    if !payload.ends_with('\n') {
        text.push('\n');
    }
    text
}

#[cfg(test)]
#[path = "portable_lir_test.rs"]
mod tests;
