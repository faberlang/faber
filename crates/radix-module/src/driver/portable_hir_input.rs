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
    let mut unit = crate::hir::artifact::load_fhir_sexp(section.content).map_err(|error| invalid(name, error))?;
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
