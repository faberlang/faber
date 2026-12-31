//! Tier-1 span-based `TextEdit` harvesting from analysis diagnostics and custom passes.

use radix_diagnostics::{FixApplicability, MIGRATION_DIAGNOSTIC_FIXES, MigrationId, TextEdit};

use crate::check_diagnostics_for_source_with_config;
use crate::diagnostics::{Diagnostic, DiagnosticConvert};
use crate::driver::Session;
use crate::lexer::{KeywordPack, LexOptions, lex_with_options};
use crate::parser::{ParseOptions, parse_with_options};

use super::registry::{MigrationEntry, MigrationSectionContext};
use super::splice::{FaberSection, collect_faber_sections, offset_edit};

pub(super) fn collect_tier1_edits(
    session: &Session,
    name: &str,
    source: &str,
    entries: &[&'static MigrationEntry],
) -> Result<(Vec<TextEdit>, Vec<MigrationId>), String> {
    let sections = collect_faber_sections(source)?;
    let mut all_edits = Vec::new();
    let mut triggered = Vec::new();

    for section in sections {
        let diagnostics = collect_section_diagnostics(session, name, section);
        for entry in entries {
            let before_len = all_edits.len();
            harvest_diagnostic_fixes(&diagnostics, section.byte_offset, entry, &mut all_edits);
            if let Some(custom_pass) = entry.custom_pass {
                let ctx = MigrationSectionContext {
                    source: section.content,
                    locale_pack: session.config.locale_pack.as_ref(),
                    edition: session.config.edition,
                };
                let pass_edits = custom_pass(&ctx)?;
                for edit in pass_edits {
                    all_edits.push(offset_edit(&edit, section.byte_offset));
                }
            }
            if all_edits.len() > before_len {
                triggered.push(entry.id);
            }
        }
    }

    Ok((all_edits, triggered))
}

fn collect_section_diagnostics(
    session: &Session,
    name: &str,
    section: FaberSection<'_>,
) -> Vec<Diagnostic> {
    if section.is_program_body {
        // Keep the section body offsets 0-based (frontmatter was already peeled).
        return check_diagnostics_for_source_with_config(
            name,
            section.content,
            false,
            session.config.locale_pack.as_ref(),
            session.config.import_path_templates.as_ref(),
            &session.config,
        )
        .diagnostics;
    }

    // For `+++ faber test` sections, run lex + parse directly so test blocks that reference
    // definitions in the sibling program body still receive all lexical and syntactic fix-its.
    let lex_options = LexOptions {
        edition: session.config.edition,
    };
    let lex_result = lex_with_options(
        section.content,
        session
            .config
            .locale_pack
            .as_ref()
            .map(|pack| pack as &dyn KeywordPack),
        lex_options,
    );
    let mut diagnostics = Vec::new();
    for advisory in &lex_result.advisories {
        diagnostics.push(Diagnostic::from_lex_advisory(
            name,
            section.content,
            advisory,
        ));
    }
    let parse_result = parse_with_options(
        lex_result,
        ParseOptions {
            allow_bodyless_functions: false,
            edition: session.config.edition,
        },
    );
    for err in &parse_result.errors {
        diagnostics.push(Diagnostic::from_parse_error(name, section.content, err));
    }
    for dep in &parse_result.syntax_deprecations {
        diagnostics.push(Diagnostic::from_syntax_deprecation(
            name,
            section.content,
            dep,
        ));
    }
    for spelling in &parse_result.deprecated_spellings {
        diagnostics.push(Diagnostic::from_deprecated_spelling(
            name,
            section.content,
            session.config.edition,
            spelling,
        ));
    }
    for &span in &parse_result.deprecated_radix_annotations {
        diagnostics.push(Diagnostic::from_deprecated_radix_annotation(
            name,
            section.content,
            session.config.edition,
            span,
        ));
    }
    diagnostics
}

fn harvest_diagnostic_fixes(
    diagnostics: &[Diagnostic],
    section_offset: usize,
    entry: &MigrationEntry,
    out: &mut Vec<TextEdit>,
) {
    let accept_all = entry.id == MIGRATION_DIAGNOSTIC_FIXES && entry.diagnostic_ids.is_empty();
    for diag in diagnostics {
        let matches_entry = if accept_all {
            true
        } else {
            diag.diagnostic_id
                .is_some_and(|id| entry.diagnostic_ids.contains(&id))
        };
        if !matches_entry {
            continue;
        }
        for fix in &diag.fixes {
            if fix.applicability != FixApplicability::MachineApplicable {
                continue;
            }
            for edit in &fix.edits {
                out.push(offset_edit(edit, section_offset));
            }
        }
    }
}
