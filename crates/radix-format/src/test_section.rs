//! Checked Faber re-emission for `+++ faber test` sections in sibling-program context.
//!
//! A `+++ faber test` section compiles as a sibling unit that implicitly self-imports
//! `@ public` top-level declarations from its own file's `+++ faber` program section (and may
//! access module-private members of those public classes through `self_test_import`). This module
//! builds that exact sibling-program [`ModuleImportContract`], runs the full
//! `reemit_faber_with_extra_contract` pipeline (analysis, HIR codegen, inline comment
//! preservation, meaning-preservation revalidation, and AST structure checks), strips the
//! synthesized self-import statement by AST span, and maps diagnostics back to physical file lines.

use std::collections::BTreeSet;

use radix_diagnostics::{Edition, Span};

use crate::codegen::Target;
use crate::driver::{
    AnalyzeRequest, ModuleImportContract, PackageKernelTemplateAdmissions, Session,
    adjust_diagnostic_lines_for_body, analyze_source_with_kernel_template_admissions,
    check_peeled_faber_version, peel_raw_source, resolve_peeled_edition, resolve_peeled_lex_pack,
    source_load_diagnostic,
};
use crate::lexer::{Interner, KeywordId, KeywordPack, LexOptions, lex_with_options};
use crate::locale::{KeywordSurface, LocalePack, latin_locale_pack};
use crate::parser::{ParseOptions, parse_with_options};
use crate::program::compile::{
    file_interface_for_program_with_locale, prepare_program_module_for_name,
};
use crate::program::export_surface::{program_declaration_surface, program_export_surface};
use crate::program::interface_snapshot::extract_file_interface_with_identity;
use crate::semantic::passes::visibility_annotation::VisibilityTier;
use crate::syntax::{ImportKind, Program, StmtKind};
use crate::{Diagnostic, FaberOutput};
use radix_module::file_interface::FileExportKind;

use super::compile::{
    FaberReemitResult, FaberReemitStage, ReemitGeneratorMode, StagedFaberReemitResult,
    reemit_faber_staged_inner,
};

/// Prefix for collision-free synthetic import specifiers linking a `+++ faber test` section
/// to its sibling program section during re-emission.
const SELF_TEST_SPECIFIER_PREFIX: &str = "./__faber_convert_self";

/// Prepared sibling-program context for analyzing and re-emitting a `+++ faber test` section.
struct TestSectionContext {
    /// Test section source with the synthesized selective self-import appended when the sibling
    /// program exposes public top-level names.
    source_with_self_import: String,
    /// Specifier of the synthesized trailing import statement, if one was appended.
    synthesized_self_import_specifier: Option<String>,
    /// Byte offset in `source_with_self_import` where the synthesized self-import line begins.
    synthesized_import_offset: Option<usize>,
    /// Sibling program import contract, installed whenever a non-empty program section exists.
    contract: Option<ModuleImportContract>,
}

/// Analyze and re-emit the `+++ faber test` section of `source` through `emit_pack` in its
/// sibling program context.
///
/// Returns `None` only when `source` peels cleanly and carries no `+++ faber test` section.
/// Returns `Some(FaberReemitResult)` whenever a `+++ faber test` section is present, or when
/// frontmatter peeling or reader/edition resolution fails.
///
/// The emitted test section goes through the same HIR re-emission, inline-comment preservation,
/// meaning-preservation revalidation, and AST-inventory checks as [`super::reemit_faber`].
/// Diagnostics from the test section have their line numbers shifted back to physical lines in
/// `source`, and non-error warnings anchored solely on the compiler-synthesized self-import line
/// are filtered out so unused sibling exports do not produce spurious warnings.
#[must_use]
pub fn reemit_faber_test_section(
    source_session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
) -> Option<FaberReemitResult> {
    reemit_faber_test_section_staged(source_session, emit_pack, name, source)
        .map(StagedFaberReemitResult::into_reemit_result)
}

/// Analyze and re-emit the `+++ faber test` section of `source` through `emit_pack` in its
/// sibling program context, returning exact stage completion flags and separated source vs.
/// post-source diagnostics.
///
/// Returns `None` only when `source` peels cleanly and carries no `+++ faber test` section.
/// Returns `Some(StagedFaberReemitResult)` whenever a `+++ faber test` section is present, or
/// when frontmatter peeling or reader/edition resolution fails.
#[must_use]
pub fn reemit_faber_test_section_staged(
    source_session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
) -> Option<StagedFaberReemitResult> {
    let peeled = match peel_raw_source(name, source) {
        Ok(peeled) => peeled,
        Err(error) => {
            return Some(StagedFaberReemitResult {
                stage: FaberReemitStage::Prepare,
                analysis_ran: false,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                output: None,
                failed_generated_body: None,
                source_diagnostics: vec![source_load_diagnostic(name, &error)],
                post_source_diagnostics: Vec::new(),
                reanalysis_diagnostics: Vec::new(),
            });
        }
    };
    let test = peeled.test?;

    let mut prep_diagnostics = Vec::new();
    if check_peeled_faber_version(source_session, &peeled, name, &mut prep_diagnostics).is_err() {
        return Some(StagedFaberReemitResult {
            stage: FaberReemitStage::Prepare,
            analysis_ran: false,
            generator_invoked: false,
            generator_substituted: false,
            reanalysis_ran: false,
            reanalysis_passed: false,
            output: None,
            failed_generated_body: None,
            source_diagnostics: prep_diagnostics,
            post_source_diagnostics: Vec::new(),
            reanalysis_diagnostics: Vec::new(),
        });
    }
    let Ok(source_pack) = resolve_peeled_lex_pack(source_session, &peeled, &mut prep_diagnostics)
    else {
        return Some(StagedFaberReemitResult {
            stage: FaberReemitStage::Prepare,
            analysis_ran: false,
            generator_invoked: false,
            generator_substituted: false,
            reanalysis_ran: false,
            reanalysis_passed: false,
            output: None,
            failed_generated_body: None,
            source_diagnostics: prep_diagnostics,
            post_source_diagnostics: Vec::new(),
            reanalysis_diagnostics: Vec::new(),
        });
    };
    let Ok(edition) = resolve_peeled_edition(source_session, &peeled, name, &mut prep_diagnostics)
    else {
        return Some(StagedFaberReemitResult {
            stage: FaberReemitStage::Prepare,
            analysis_ran: false,
            generator_invoked: false,
            generator_substituted: false,
            reanalysis_ran: false,
            reanalysis_passed: false,
            output: None,
            failed_generated_body: None,
            source_diagnostics: prep_diagnostics,
            post_source_diagnostics: Vec::new(),
            reanalysis_diagnostics: Vec::new(),
        });
    };

    // The peeled test section has no `+++ toml` header of its own, so propagate the resolved
    // source locale pack and edition explicitly onto the test-section session.
    let mut test_config = source_session.config.clone().with_explicit_edition(edition);
    if let Some(pack) = source_pack.as_ref() {
        test_config = test_config.with_resolved_locale_pack(pack.clone());
    }
    let test_session = source_session.re_wrap(test_config);

    let ctx = build_test_section_context(
        &test_session,
        name,
        source_pack.as_ref(),
        emit_pack,
        edition,
        if peeled.has_program { peeled.body } else { "" },
        test.content,
    );

    let mut result = reemit_faber_staged_inner(
        &test_session,
        emit_pack,
        name,
        &ctx.source_with_self_import,
        ctx.contract.as_ref(),
        true,
        &ReemitGeneratorMode::Normal,
    );

    // Drop non-error diagnostics (such as WARN002 unused_import) anchored on the compiler-owned
    // synthetic self-import line, while always preserving errors and authored test diagnostics.
    if let Some(synth_offset) = ctx.synthesized_import_offset {
        let keep = |diag: &Diagnostic| {
            diag.is_error()
                || diag
                    .span
                    .is_none_or(|span| (span.start as usize) < synth_offset)
        };
        result.source_diagnostics.retain(keep);
        result.post_source_diagnostics.retain(keep);
    }
    adjust_diagnostic_lines_for_body(&mut result.source_diagnostics, source, test.byte_offset);
    adjust_diagnostic_lines_for_body(
        &mut result.post_source_diagnostics,
        source,
        test.byte_offset,
    );

    if let Some(output) = result.output.take() {
        if let Some(specifier) = ctx.synthesized_self_import_specifier.as_deref() {
            match strip_synthesized_self_import(&output.code, specifier, Some(emit_pack), edition) {
                Ok(stripped) => {
                    result.output = Some(FaberOutput { code: stripped });
                }
                Err(reason) => {
                    result.stage = FaberReemitStage::Emit;
                    result.reanalysis_passed = false;
                    result
                        .post_source_diagnostics
                        .push(Diagnostic::codegen_error(&reason).with_file(name.to_owned()));
                }
            }
        } else {
            result.output = Some(output);
        }
    }

    Some(result)
}

/// Build the sibling-program [`ModuleImportContract`] and implicit selective self-import line
/// matching `radix-program`'s test-section visibility rules.
fn build_test_section_context(
    source_session: &Session,
    name: &str,
    source_pack: Option<&LocalePack>,
    emit_pack: &LocalePack,
    edition: Edition,
    program_body: &str,
    test_content: &str,
) -> TestSectionContext {
    if program_body.trim().is_empty() {
        return TestSectionContext {
            source_with_self_import: test_content.to_owned(),
            synthesized_self_import_specifier: None,
            synthesized_import_offset: None,
            contract: None,
        };
    }

    let lex_options = LexOptions { edition };
    let parse_options = ParseOptions {
        allow_bodyless_functions: false,
        edition,
    };
    let keyword_pack = source_pack.map(|pack| pack as &dyn KeywordPack);

    let lexed_program = lex_with_options(program_body, keyword_pack, lex_options);
    let parsed_program = parse_with_options(lexed_program, parse_options);
    let Some(program) = parsed_program.program else {
        return TestSectionContext {
            source_with_self_import: test_content.to_owned(),
            synthesized_self_import_specifier: None,
            synthesized_import_offset: None,
            contract: None,
        };
    };

    let mut interface = file_interface_for_program_with_locale(
        &program,
        &parsed_program.interner,
        None,
        source_pack,
    );
    let exports = program_export_surface(&program, &parsed_program.interner);
    let declarations = program_declaration_surface(&program, &parsed_program.interner);

    let lexed_test = lex_with_options(test_content, keyword_pack, lex_options);
    let parsed_test = parse_with_options(lexed_test, parse_options);
    let (test_declared, test_imported) = match parsed_test.program.as_ref() {
        Some(test_program) => (
            program_declaration_surface(test_program, &parsed_test.interner),
            import_bound_names(test_program, &parsed_test.interner),
        ),
        None => (std::collections::BTreeMap::new(), BTreeSet::new()),
    };

    let mut exported_names: Vec<String> = exports
        .iter()
        .filter(|(name, tier)| {
            **tier == VisibilityTier::Public
                && !test_declared.contains_key(*name)
                && !test_imported.contains(*name)
                && nameable_in_pack(name, source_pack)
                && nameable_in_pack(name, Some(emit_pack))
        })
        .map(|(name, _)| name.clone())
        .collect();
    exported_names.sort();

    // `file_interface_for_program_with_locale` is syntax-only and omits `FileExportKind::Space`.
    // When the sibling program declares any `space`, analyze it to merge checked space exports
    // so the synthesized self-import does not fail semantic analysis with E0578.
    if program
        .statements
        .iter()
        .any(|stmt| matches!(stmt.kind, StmtKind::Space(_)))
        && let Ok(prepared) = prepare_program_module_for_name(name, program_body, source_session)
    {
        let mut sibling_session = prepared.session;
        sibling_session.config.keep_authored_constants = true;
        sibling_session.config.target = Target::HirFaber;
        sibling_session.config = sibling_session.config.with_explicit_edition(edition);
        if let Some(pack) = source_pack {
            sibling_session.config = sibling_session
                .config
                .with_resolved_locale_pack(pack.clone());
        }
        let admissions = PackageKernelTemplateAdmissions::from_export_surface(&exports);
        if let Ok(analysis) = analyze_source_with_kernel_template_admissions(
            &sibling_session,
            name,
            program_body,
            AnalyzeRequest {
                cli_program: None,
                contract: prepared.contract,
            },
            &admissions,
        ) && let Ok(checked) =
            extract_file_interface_with_identity(&analysis, &exported_names, name, None)
        {
            for export in checked.exports.into_values() {
                if matches!(export.kind, FileExportKind::Space(_)) {
                    interface.insert(export);
                }
            }
        }
    }

    let specifier = fresh_self_test_specifier(test_content);
    let mut contract = ModuleImportContract::default();
    contract
        .file_interfaces
        .insert(specifier.clone(), interface);
    contract
        .namespace_exports
        .insert(specifier.clone(), exports);
    contract
        .namespace_declarations
        .insert(specifier.clone(), declarations);
    contract.namespace_seams.insert(specifier.clone(), true);
    contract.self_test_import = Some(specifier.clone());
    contract.is_test_section = true;

    let synthesized_import_line = self_import_line(&specifier, &exported_names, source_pack);
    let mut source_with_self_import = test_content.to_owned();
    let synthesized_import_offset = if let Some(line) = &synthesized_import_line {
        if !source_with_self_import.ends_with('\n') {
            source_with_self_import.push('\n');
        }
        let offset = source_with_self_import.len();
        source_with_self_import.push_str(line);
        source_with_self_import.push('\n');
        Some(offset)
    } else {
        None
    };

    TestSectionContext {
        source_with_self_import,
        synthesized_self_import_specifier: synthesized_import_line.map(|_| specifier),
        synthesized_import_offset,
        contract: Some(contract),
    }
}

/// Whether `name` can appear in an identifier slot under `pack` (not reserved as a keyword).
fn nameable_in_pack(name: &str, pack: Option<&LocalePack>) -> bool {
    match pack {
        Some(pack) => KeywordPack::keyword_latin_key(pack, name).is_none(),
        None => crate::lexer::keyword_token_kind(name).is_none(),
    }
}

/// Top-level names bound locally by authored import statements in a test section.
fn import_bound_names(program: &Program, interner: &Interner) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        match &decl.kind {
            ImportKind::Named { name, alias, .. } => {
                names.insert(
                    interner
                        .resolve(alias.as_ref().unwrap_or(name).name)
                        .to_owned(),
                );
            }
            ImportKind::Selective { members } => {
                for member in members {
                    names.insert(
                        interner
                            .resolve(member.alias.as_ref().unwrap_or(&member.name).name)
                            .to_owned(),
                    );
                }
            }
            ImportKind::Wildcard { .. } => {}
        }
    }
    names
}

fn fresh_self_test_specifier(test_content: &str) -> String {
    if !test_content.contains(SELF_TEST_SPECIFIER_PREFIX) {
        return SELF_TEST_SPECIFIER_PREFIX.to_owned();
    }
    let mut suffix = 1usize;
    loop {
        let candidate = format!("{SELF_TEST_SPECIFIER_PREFIX}_{suffix}");
        if !test_content.contains(&candidate) {
            return candidate;
        }
        suffix += 1;
    }
}

fn self_import_line(
    specifier: &str,
    exported: &[String],
    pack: Option<&LocalePack>,
) -> Option<String> {
    if exported.is_empty() {
        return None;
    }
    let latin_fallback;
    let effective_pack = match pack {
        Some(pack) => pack,
        None => {
            latin_fallback = latin_locale_pack();
            &latin_fallback
        }
    };
    let surface = KeywordSurface::locale(effective_pack);
    let import_kw = surface.contextual_keyword(KeywordId::Importa);
    let from_kw = surface.contextual_keyword(KeywordId::Ex);
    let let_kw = surface.contextual_keyword(KeywordId::Sit);
    Some(format!(
        "{import_kw} {from_kw} \"{specifier}\" {let_kw} {{ {} }}",
        exported.join(", ")
    ))
}

/// Strip only the synthesized self-import statement (by parsed AST span) from re-emitted
/// `+++ faber test` source, leaving authored comments and string literals intact.
fn strip_synthesized_self_import(
    emitted: &str,
    specifier: &str,
    pack: Option<&LocalePack>,
    edition: Edition,
) -> Result<String, String> {
    let lex_result = lex_with_options(
        emitted,
        pack.map(|p| p as &dyn KeywordPack),
        LexOptions { edition },
    );
    if !lex_result.errors.is_empty() {
        return Err(
            "re-emitted test section failed lexing while removing synthesized self-import"
                .to_owned(),
        );
    }
    let parsed = parse_with_options(
        lex_result,
        ParseOptions {
            allow_bodyless_functions: false,
            edition,
        },
    );
    let Some(program) = parsed.program else {
        return Err(
            "re-emitted test section failed parsing while removing synthesized self-import"
                .to_owned(),
        );
    };

    let mut target_span: Option<Span> = None;
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if parsed.interner.resolve(decl.path) == specifier {
            if target_span.is_some() {
                return Err(
                    "multiple synthesized self-import statements found in re-emitted test section"
                        .to_owned(),
                );
            }
            target_span = Some(stmt.span);
        }
    }
    let Some(span) = target_span else {
        return Err(
            "synthesized self-import statement missing from re-emitted test section".to_owned(),
        );
    };

    let mut start = span.start as usize;
    let mut end = span.end as usize;
    if start > end
        || end > emitted.len()
        || !emitted.is_char_boundary(start)
        || !emitted.is_char_boundary(end)
    {
        return Err("synthesized self-import statement span is out of bounds".to_owned());
    }

    // Consume leading indentation on the statement's own line if nothing precedes it on that line.
    let line_start = emitted[..start].rfind('\n').map_or(0, |idx| idx + 1);
    if emitted[line_start..start]
        .bytes()
        .all(|b| b == b' ' || b == b'\t')
    {
        start = line_start;
    }

    // Consume trailing horizontal whitespace and the statement's own line terminator.
    let rest = &emitted[end..];
    let trailing_ws = rest
        .bytes()
        .take_while(|b| *b == b' ' || *b == b'\t')
        .count();
    let after_ws = &rest[trailing_ws..];
    if after_ws.starts_with("\r\n") {
        end += trailing_ws + 2;
    } else if after_ws.starts_with('\n') {
        end += trailing_ws + 1;
    }

    // If the emitter placed a canonical blank separator line around the synthesized import,
    // remove that single compiler-added separator so authored spacing stays clean.
    let prefix = &emitted[..start];
    let suffix = &emitted[end..];
    let (prefix_end, suffix_start) =
        if start == 0 || prefix.ends_with("\n\n") || prefix.ends_with("\r\n\r\n") {
            if let Some(after_blank) = suffix.strip_prefix("\r\n") {
                (start, emitted.len() - after_blank.len())
            } else if let Some(after_blank) = suffix.strip_prefix('\n') {
                (start, emitted.len() - after_blank.len())
            } else if suffix.is_empty() && prefix.ends_with("\r\n\r\n") {
                (start - 2, end)
            } else if suffix.is_empty() && prefix.ends_with("\n\n") {
                (start - 1, end)
            } else {
                (start, end)
            }
        } else {
            (start, end)
        };

    let mut out = String::with_capacity(prefix_end + (emitted.len() - suffix_start));
    out.push_str(&emitted[..prefix_end]);
    out.push_str(&emitted[suffix_start..]);
    Ok(out)
}

#[cfg(test)]
#[path = "test_section_test.rs"]
mod tests;
