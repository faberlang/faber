//! Post-rewrite verification: re-lex, re-parse, target-edition semantic checks (for both
//! program body and `+++ faber test` in program context), and fixed-point convergence.

use radix_diagnostics::{Edition, MIGRATION_NORMALIZE_KERNEL_HEADS};

use crate::check_diagnostics_for_source_with_config;
use crate::diagnostics::{Diagnostic, DiagnosticConvert};
use crate::driver::{AnalyzeRequest, Session, analyze_source, split_frontmatter};
use crate::lexer::{KeywordPack, LexOptions, lex_with_options};
use crate::parser::{ParseOptions, parse_with_options};

use super::registry::MigrationEntry;
use super::splice::{build_test_section_context, collect_faber_sections};
use super::tier1::collect_tier1_edits;
use super::tier2::section_has_legacy_kernel_head;

pub(super) fn verify_migrated_document(
    session: &Session,
    name: &str,
    rewritten: &str,
    verify_edition: Edition,
    check_semantics_under_target: bool,
    text_entries: &[&'static MigrationEntry],
    hir_entries: &[&'static MigrationEntry],
) -> Result<(), String> {
    let split =
        split_frontmatter(rewritten).map_err(|err| format!("invalid frontmatter: {err}"))?;
    let sections = collect_faber_sections(rewritten)?;
    let lex_options = LexOptions {
        edition: verify_edition,
    };

    for section in &sections {
        let lex_result = lex_with_options(
            section.content,
            session
                .config
                .locale_pack
                .as_ref()
                .map(|pack| pack as &dyn KeywordPack),
            lex_options,
        );
        if !lex_result.errors.is_empty() {
            return Err(format!(
                "migrated source failed re-lexing under edition '{}' ({} error(s))",
                verify_edition.name(),
                lex_result.errors.len()
            ));
        }
        let parsed = parse_with_options(
            lex_result,
            ParseOptions {
                allow_bodyless_functions: false,
                edition: verify_edition,
            },
        );
        if !parsed.errors.is_empty() {
            let first = Diagnostic::from_parse_error(name, section.content, &parsed.errors[0]);
            return Err(format!(
                "migrated source failed re-parsing under edition '{}': {}",
                verify_edition.name(),
                first.message
            ));
        }

        if check_semantics_under_target {
            if section.is_program_body {
                verify_program_semantics(session, name, section.content, verify_edition)?;
            } else {
                verify_test_section_semantics(
                    session,
                    name,
                    split.body,
                    section.content,
                    verify_edition,
                )?;
            }
        }
    }

    // Confirm fixed point under the verified edition: no selected migration may emit further edits.
    if !text_entries.is_empty() {
        let verify_config = session.config.clone().with_explicit_edition(verify_edition);
        let verify_session = Session::new(verify_config);
        let (remaining, _) = collect_tier1_edits(&verify_session, name, rewritten, text_entries)?;
        if !remaining.is_empty() {
            return Err(format!(
                "migrated source failed fixed-point verification ({} edit(s) still pending)",
                remaining.len()
            ));
        }
    }
    if hir_entries
        .iter()
        .any(|entry| entry.id == MIGRATION_NORMALIZE_KERNEL_HEADS)
    {
        for section in &sections {
            if section_has_legacy_kernel_head(
                session.config.locale_pack.as_ref(),
                verify_edition,
                section.content,
            )? {
                return Err(
                    "migrated source failed fixed-point verification: legacy `@ kernel fn` head remains".to_owned(),
                );
            }
        }
    }

    Ok(())
}

fn verify_program_semantics(
    session: &Session,
    name: &str,
    body: &str,
    verify_edition: Edition,
) -> Result<(), String> {
    let verify_config = session.config.clone().with_explicit_edition(verify_edition);
    let checked = check_diagnostics_for_source_with_config(
        name,
        body,
        false,
        verify_config.locale_pack.as_ref(),
        verify_config.import_path_templates.as_ref(),
        &verify_config,
    );
    if let Some(err) = checked.diagnostics.iter().find(|diag| diag.is_error()) {
        return Err(format!(
            "migrated source does not check cleanly under edition '{}': {}",
            verify_edition.name(),
            err.message
        ));
    }
    Ok(())
}

fn verify_test_section_semantics(
    session: &Session,
    name: &str,
    program_body: &str,
    test_content: &str,
    verify_edition: Edition,
) -> Result<(), String> {
    let verify_config = session.config.clone().with_explicit_edition(verify_edition);
    let ctx = build_test_section_context(
        verify_config.locale_pack.as_ref(),
        verify_edition,
        program_body,
        test_content,
    );
    if ctx.contract.self_test_import.is_none() {
        return verify_program_semantics(session, name, test_content, verify_edition);
    }

    let verify_session = Session::new(verify_config);
    match analyze_source(
        &verify_session,
        name,
        &ctx.source_with_self_import,
        AnalyzeRequest {
            cli_program: None,
            contract: ctx.contract,
        },
    ) {
        Ok(analyzed) => {
            if let Some(err) = analyzed.diagnostics.iter().find(|diag| diag.is_error()) {
                return Err(format!(
                    "migrated test section does not check cleanly under edition '{}': {}",
                    verify_edition.name(),
                    err.message
                ));
            }
            Ok(())
        }
        Err(diagnostics) => {
            let reason = diagnostics.iter().find(|diag| diag.is_error()).map_or_else(
                || "semantic analysis failed".to_owned(),
                |diag| diag.message.clone(),
            );
            Err(format!(
                "migrated test section does not check cleanly under edition '{}': {reason}",
                verify_edition.name(),
            ))
        }
    }
}
