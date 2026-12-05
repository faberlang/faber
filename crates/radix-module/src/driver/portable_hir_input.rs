//! Source-independent integrity and admission for a source-less HIR section.
//!
//! An optional marker digest is SHA-256 of the exact UTF-8 payload bytes, including
//! whitespace and the final newline. It is an integrity check, not authentication
//! or a source-freshness stamp. Bare markers rely on codec and HIR validation.

use super::{
    AnalyzeRequest, AnalyzedModule, PackageKernelTemplateAdmissions, PeeledSource, Session, SexpIrKind,
    collect_lane_policy_diagnostics, nucleum_orphan_diagnostics, qualify_for_target, section_warning_diagnostics,
};
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticConvert, DiagnosticId, DiagnosticPhase};

/// Compute an IR-only marker digest over the exact UTF-8 payload bytes.
///
/// Include all payload whitespace and its final newline, but not the marker or
/// a separator before a later section. This checks integrity, not source
/// freshness or authenticity; dual-source caches use a different stamp.
#[must_use]
pub fn portable_hir_payload_digest(payload: &str) -> String {
    handroll::sha256_hex(payload.as_bytes())
}

/// Compute the dual-document freshness stamp from the authored body and current
/// direct imported interface digests. The caller must resolve every direct import;
/// an incomplete list cannot prove freshness. Body bytes are kept verbatim (in
/// particular, UTF-8 literals are never rewritten). Digests are sorted and each
/// input is length-prefixed so different input sequences cannot collide by
/// concatenation. This is freshness, not payload authentication.
#[must_use]
pub fn portable_hir_freshness_stamp(body: &str, imported_interface_digests: &[String]) -> String {
    let mut digests = imported_interface_digests.to_vec();
    digests.sort_unstable();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&radix_hir_fhir::SCHEMA_VERSION.to_be_bytes());
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(body.as_bytes());
    for digest in digests {
        bytes.extend_from_slice(&(digest.len() as u64).to_be_bytes());
        bytes.extend_from_slice(digest.as_bytes());
    }
    handroll::sha256_hex(&bytes)
}

fn invalid(name: &str, detail: impl std::fmt::Display) -> Vec<Diagnostic> {
    vec![
        Diagnostic::from_id_bridged_with_message(
            DiagnosticId::InvalidFrontmatter,
            format!("invalid portable HIR: {detail}"),
        )
        .with_phase(DiagnosticPhase::Parse)
        .with_file(name.to_owned())
        .with_arg("issue", "invalid_portable_hir"),
    ]
}

pub(super) fn load_ir_only(
    session: &Session,
    name: &str,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    if request.cli_program.is_some() {
        return Err(invalid(name, "a source-less unit cannot use a source CLI override"));
    }
    let section = peeled
        .ir
        .iter()
        .find(|section| section.kind == SexpIrKind::Hir)
        .ok_or_else(|| invalid(name, "missing HIR section"))?;
    if let Some(expected) = section.digest
        && portable_hir_payload_digest(section.content) != expected
    {
        return Err(invalid(name, "payload digest mismatch"));
    }
    let unit = crate::hir::artifact::load_fhir_sexp(section.content).map_err(|error| invalid(name, error))?;
    admit_loaded(session, name, peeled, request, admissions, unit)
}

/// Select a dual cache only for the currently provable import-free case. Any
/// imports require the caller's resolved current interfaces, which this entry
/// point cannot establish without a package graph. Invalid or old caches fall
/// back to source; target admission failures do not.
pub(super) fn try_load_dual(
    session: &Session,
    name: &str,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
) -> Option<Result<AnalyzedModule, Vec<Diagnostic>>> {
    if !admissions.exports.is_empty() {
        return None;
    }
    let unit = decode_import_free_dual(session, peeled, request)?;
    Some(admit_loaded(session, name, peeled, request, admissions, unit))
}

pub(super) fn decode_import_free_dual(
    session: &Session,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
) -> Option<AnalyzedModule> {
    if !peeled.has_program {
        return None;
    }
    let policy = neutral_policy(session, peeled, request)?;
    let section = peeled
        .ir
        .iter()
        .find(|section| section.kind == SexpIrKind::Hir)?;
    let stamp = section.digest?;
    if stamp != portable_hir_freshness_stamp(peeled.body, &[]) {
        return None;
    }
    let artifact = radix_hir_fhir::decode_sexp(section.content).ok()?;
    if artifact.portable_policy != policy {
        return None;
    }
    let unit = crate::hir::artifact::load_fhir_sexp(section.content).ok()?;
    if !unit.provider_units.is_empty()
        || unit
            .hir
            .items
            .iter()
            .any(|item| matches!(&item.kind, crate::hir::HirItemKind::Import(_)))
    {
        return None;
    }
    Some(unit)
}

// This predicate is applied both when recording producer provenance and when
// consuming it. The stamp alone says nothing about the producer's policy.
pub(super) fn neutral_policy(session: &Session, peeled: &PeeledSource<'_>, request: &AnalyzeRequest) -> Option<String> {
    if session.config.target != Target::HirFhir
        || peeled.body.contains(['"', '«'])
        || peeled.frontmatter.is_some()
        || session.config.diagnostic_policy != super::DiagnosticPolicy::default()
        || session.config.library_home.is_some()
        || session.config.locale_pack.is_some()
        || session.config.locale_pack_explicit
        || session.config.edition_explicit
        || session.config.edition != crate::diagnostics::Edition::DEFAULT
        || session.config.allow_bodyless_functions
        || session.config.identity_library_member_surfaces
        || session.config.import_path_templates.is_some()
        || session.config.complexity_budget.is_some()
        || session.config.kernel_complexity_budget.is_some()
        || session.config.deny_kernel_tiers
        || session.config.deterministic_kernels
        || session.config.providers_none
        || session.config.defer_imported_praefixum
        || !session.config.preserve_imported_param_access_markers
        || session.config.cross_module_numeric_specialize != super::CrossModuleNumericSpecializePolicy::default()
        || session.config.keep_authored_constants
        || session.config.device_mode != radix_types::DeviceMode::Explicit
        || session.config.has_explicit_target_bindings()
        || !session.config.lint_annotation_bindings.is_empty()
        || request.cli_program.is_some()
        || !request.contract.namespace_exports.is_empty()
        || !request.contract.file_interfaces.is_empty()
        || !request.contract.namespace_seams.is_empty()
        || !request.contract.namespace_declarations.is_empty()
        || !request.contract.default_import_names.is_empty()
        || request.contract.self_test_import.is_some()
    {
        return None;
    }
    // The actual merged reader rows, not merely a locale name or file path,
    // establish that producer and consumer lex and resolve the same vocabulary.
    reader_policy(&super::default_code_pack(&session.config).ok()?)
}

pub(super) fn reader_policy(reader: &crate::locale::LocalePack) -> Option<String> {
    let bytes = postcard::to_allocvec(&reader.to_image()).ok()?;
    Some(format!("neutral-v1:{}", handroll::sha256_hex(&bytes)))
}

fn admit_loaded(
    session: &Session,
    name: &str,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
    mut unit: AnalyzedModule,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    if request.cli_program.is_some() {
        return Err(invalid(name, "a source-less unit cannot use a source CLI override"));
    }
    // The current provider wire contains arenas but not all target-qualification
    // facts, and the single-module MIR path does not link carried providers.
    // Do not admit an imported unit until those paths can qualify and link it.
    if !unit.provider_units.is_empty()
        || unit
            .hir
            .items
            .iter()
            .any(|item| matches!(&item.kind, crate::hir::HirItemKind::Import(import) if import.target.is_none()))
    {
        return Err(vec![
            Diagnostic::from_id_bridged_with_message(
                DiagnosticId::CodegenUnsupportedNotYet,
                "source-less provider admission is not yet supported".to_owned(),
            )
            .with_phase(DiagnosticPhase::Parse)
            .with_file(name.to_owned())
            .with_arg("issue", "portable_hir_carried_provider_admission_not_yet"),
        ]);
    }
    let mut diagnostics = section_warning_diagnostics(name, &peeled.warnings);
    if super::resolve_peeled_edition(session, peeled, name, &mut diagnostics).is_err()
        || super::resolve_peeled_lex_pack(session, peeled, &mut diagnostics).is_err()
    {
        return Err(diagnostics);
    }
    let omit = collect_lane_policy_diagnostics(
        &unit.radix_lanes,
        Some(&unit.hir),
        session.config.target,
        name,
        &mut diagnostics,
        unit.cli_program.as_ref(),
    );
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    if let Err(errors) = qualify_for_target(&mut unit, &session.config, name, "") {
        diagnostics.extend(errors);
        if diagnostics.iter().any(Diagnostic::is_error) {
            return Err(diagnostics);
        }
    }
    if !omit.is_empty() {
        unit.hir.items.retain(|item| !omit.contains(&item.def_id));
    }
    if session.config.target == Target::HirRust
        && let Err(errors) = crate::semantic::qualify_rust_borrow(&unit.hir, &unit.resolver, &unit.types)
    {
        diagnostics.extend(
            errors
                .iter()
                .map(|error| Diagnostic::from_semantic_error(name, "", error)),
        );
    }
    diagnostics.extend(nucleum_orphan_diagnostics(&unit, name, "", admissions));
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    unit.diagnostics.extend(diagnostics);
    Ok(unit)
}
