//! Tier-2 HIR-backed structural normalizers (`reemit_faber`) for both program and
//! `+++ faber test` sections.

use std::collections::BTreeSet;

use radix_diagnostics::{Edition, MIGRATION_NORMALIZE_KERNEL_HEADS, MigrationId};

use crate::driver::{Session, split_frontmatter};
use crate::lexer::{KeywordPack, LexOptions, lex_with_options};
use crate::locale::LocalePack;
use crate::parser::{ParseOptions, parse_with_options};
use crate::syntax::{AnnotationKind, ClassMemberKind, Stmt, StmtKind};

use super::registry::MigrationEntry;
#[cfg(feature = "hir-faber")]
use super::splice::{
    build_test_section_context, splice_section_slice, strip_synthesized_self_import,
};

pub(super) fn apply_tier2_normalizers(
    session: &Session,
    name: &str,
    source: &str,
    hir_entries: &[&'static MigrationEntry],
) -> Result<(String, Vec<MigrationId>), String> {
    let mut current = source.to_owned();
    let mut applied = BTreeSet::new();

    // 1. Program body section.
    {
        let split =
            split_frontmatter(&current).map_err(|err| format!("invalid frontmatter: {err}"))?;
        if !split.body.trim().is_empty() {
            let active = active_normalizers_for_section(
                session.config.locale_pack.as_ref(),
                session.config.edition,
                split.body,
                hir_entries,
            )?;
            if !active.is_empty() {
                let body_start = split.body_byte_offset as usize;
                let body_end = body_start + split.body.len();
                let emitted = reemit_section(session, name, &current, None, &active)?;
                current = splice_section_slice(&current, body_start, body_end, emitted);
                applied.extend(active);
            }
        }
    }

    // 2. `+++ faber test` section (re-emitted in sibling program context when present).
    {
        let split =
            split_frontmatter(&current).map_err(|err| format!("invalid frontmatter: {err}"))?;
        if let Some(test) = split.test
            && !test.content.trim().is_empty()
        {
            let active = active_normalizers_for_section(
                session.config.locale_pack.as_ref(),
                session.config.edition,
                test.content,
                hir_entries,
            )?;
            if !active.is_empty() {
                let test_start = test.byte_offset as usize;
                let test_end = test_start + test.content.len();
                let emitted =
                    reemit_test_section(session, name, split.body, test.content, &active)?;
                current = splice_section_slice(&current, test_start, test_end, emitted);
                applied.extend(active);
            }
        }
    }

    Ok((current, applied.into_iter().collect()))
}

fn active_normalizers_for_section(
    pack: Option<&LocalePack>,
    edition: Edition,
    section_source: &str,
    hir_entries: &[&'static MigrationEntry],
) -> Result<BTreeSet<MigrationId>, String> {
    let mut active = BTreeSet::new();
    for entry in hir_entries {
        if entry.id == MIGRATION_NORMALIZE_KERNEL_HEADS {
            if section_has_legacy_kernel_head(pack, edition, section_source)? {
                active.insert(entry.id);
            }
        } else {
            active.insert(entry.id);
        }
    }
    Ok(active)
}

#[cfg(feature = "hir-faber")]
fn reemit_section(
    session: &Session,
    name: &str,
    source: &str,
    extra_contract: Option<&crate::driver::ModuleImportContract>,
    active_normalizers: &BTreeSet<MigrationId>,
) -> Result<String, String> {
    let mut norm_config = session.config.clone();
    norm_config.normalize = active_normalizers.clone();
    let norm_session = Session::new(norm_config);
    let emit_pack = norm_session
        .config
        .locale_pack
        .clone()
        .ok_or_else(|| "Tier-2 HIR migration requires a resolved locale pack".to_owned())?;
    let result = radix_format::reemit_faber_with_extra_contract(
        &norm_session,
        &emit_pack,
        name,
        source,
        extra_contract,
    );
    let Some(output) = result.output else {
        let reason = result
            .diagnostics
            .iter()
            .find(|diag| diag.is_error())
            .map_or_else(
                || "HIR normalizer re-emission produced no output".to_owned(),
                |diag| diag.message.clone(),
            );
        return Err(format!("Tier-2 HIR migration refused: {reason}"));
    };
    Ok(output.code)
}

#[cfg(not(feature = "hir-faber"))]
fn reemit_section(
    _session: &Session,
    _name: &str,
    _source: &str,
    _extra_contract: Option<&crate::driver::ModuleImportContract>,
    _active_normalizers: &BTreeSet<MigrationId>,
) -> Result<String, String> {
    Err("Tier-2 HIR normalizer migrations require the `hir-faber` feature".to_owned())
}

#[cfg(feature = "hir-faber")]
fn reemit_test_section(
    session: &Session,
    name: &str,
    program_body: &str,
    test_content: &str,
    active_normalizers: &BTreeSet<MigrationId>,
) -> Result<String, String> {
    let ctx = build_test_section_context(
        session.config.locale_pack.as_ref(),
        session.config.edition,
        program_body,
        test_content,
    );
    let extra = ctx
        .contract
        .self_test_import
        .is_some()
        .then_some(&ctx.contract);
    let emitted = reemit_section(
        session,
        name,
        &ctx.source_with_self_import,
        extra,
        active_normalizers,
    )?;
    if let Some(specifier) = ctx.synthesized_self_import_specifier.as_deref() {
        strip_synthesized_self_import(
            &emitted,
            specifier,
            session.config.locale_pack.as_ref(),
            session.config.edition,
        )
    } else {
        Ok(emitted)
    }
}

#[cfg(not(feature = "hir-faber"))]
fn reemit_test_section(
    _session: &Session,
    _name: &str,
    _program_body: &str,
    _test_content: &str,
    _active_normalizers: &BTreeSet<MigrationId>,
) -> Result<String, String> {
    Err("Tier-2 HIR normalizer migrations require the `hir-faber` feature".to_owned())
}

#[cfg(not(feature = "hir-faber"))]
fn splice_section_slice(_source: &str, _start: usize, _end: usize, _replacement: String) -> String {
    String::new()
}

pub(super) fn section_has_legacy_kernel_head(
    pack: Option<&LocalePack>,
    edition: Edition,
    body: &str,
) -> Result<bool, String> {
    let lex_options = LexOptions { edition };
    let lex_result = lex_with_options(body, pack.map(|pack| pack as &dyn KeywordPack), lex_options);
    if !lex_result.errors.is_empty() {
        return Err(format!(
            "source failed lexing before HIR normalization ({} error(s))",
            lex_result.errors.len()
        ));
    }
    let parsed = parse_with_options(
        lex_result,
        ParseOptions {
            allow_bodyless_functions: false,
            edition,
        },
    );
    let Some(program) = parsed.program else {
        return Err("source failed parsing before HIR normalization".to_owned());
    };
    Ok(stmts_have_legacy_kernel_head(&program.statements))
}

fn stmts_have_legacy_kernel_head(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::Func(func) => {
                if !func.kernel_head
                    && stmt
                        .annotations
                        .iter()
                        .any(|ann| matches!(ann.kind, AnnotationKind::Kernel(_)))
                {
                    return true;
                }
            }
            StmtKind::Class(class) => {
                for member in &class.members {
                    if let ClassMemberKind::Method(method) = &member.kind
                        && !method.kernel_head
                        && member
                            .annotations
                            .iter()
                            .any(|ann| matches!(ann.kind, AnnotationKind::Kernel(_)))
                    {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}
