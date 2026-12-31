//! Multi-section `.fab` splitting, non-overlapping byte-span splicing, and sibling
//! `+++ faber test` self-import context construction.

use std::collections::BTreeMap;

use radix_diagnostics::{Edition, Span, TextEdit};

use crate::driver::{ModuleImportContract, split_frontmatter};
use crate::lexer::{KeywordId, KeywordPack, LexOptions, lex_with_options};
use crate::locale::{KeywordSurface, LocalePack};
use crate::parser::{ParseOptions, parse_with_options};
use crate::semantic::passes::visibility_annotation::VisibilityTier;
#[cfg(feature = "hir-faber")]
use crate::syntax::StmtKind;

/// Prefix for synthetic import specifiers binding a `+++ faber test` section to its sibling program body.
const SELF_TEST_SPECIFIER_PREFIX: &str = "./__faber_migrate_self";

/// One Faber code section inside a possibly multi-section `.fab` file.
#[derive(Debug, Clone, Copy)]
pub(super) struct FaberSection<'a> {
    /// Byte offset of `content` within the complete source document.
    pub(super) byte_offset: usize,
    /// Raw section source slice.
    pub(super) content: &'a str,
    /// Whether this slice is the main program body (`true`) vs `+++ faber test` (`false`).
    pub(super) is_program_body: bool,
}

/// Sibling program context prepared for analyzing or re-emitting a `+++ faber test` section.
pub(super) struct TestSectionContext {
    /// `test.content` with the synthesized selective self-import appended (when the sibling
    /// program exports public names), keeping original authored line numbers intact.
    pub(super) source_with_self_import: String,
    /// Specifier of the synthesized trailing import statement (stripped by AST span after Tier-2 re-emission).
    #[cfg(feature = "hir-faber")]
    pub(super) synthesized_self_import_specifier: Option<String>,
    /// Import contract exposing the sibling program body's `FileInterface` under the
    /// collision-free self-test specifier.
    pub(super) contract: ModuleImportContract,
}

/// Extract all non-empty Faber code sections (`body` and `+++ faber test`) with whole-file offsets.
pub(super) fn collect_faber_sections(source: &str) -> Result<Vec<FaberSection<'_>>, String> {
    let split = split_frontmatter(source).map_err(|err| format!("invalid frontmatter: {err}"))?;
    let mut sections = Vec::new();
    if !split.body.trim().is_empty() {
        sections.push(FaberSection {
            byte_offset: split.body_byte_offset as usize,
            content: split.body,
            is_program_body: true,
        });
    }
    if let Some(test) = split.test
        && !test.content.trim().is_empty()
    {
        sections.push(FaberSection {
            byte_offset: test.byte_offset as usize,
            content: test.content,
            is_program_body: false,
        });
    }
    Ok(sections)
}

/// Shift a section-local [`TextEdit`] by `section_offset` into whole-document byte coordinates.
pub(super) fn offset_edit(edit: &TextEdit, section_offset: usize) -> TextEdit {
    let offset = u32::try_from(section_offset).unwrap_or(u32::MAX);
    TextEdit {
        span: Span::new(
            edit.span.start.saturating_add(offset),
            edit.span.end.saturating_add(offset),
        ),
        replacement: edit.replacement.clone(),
    }
}

/// Splice non-overlapping byte-span [`TextEdit`]s into `source` in memory.
///
/// Exact duplicate `(span, replacement)` edits are deduplicated. Out-of-bounds spans, non-UTF-8
/// boundaries, or any two distinct overlapping edits fail closed with an error message.
///
/// # Errors
/// Returns an error string describing the invalid or overlapping edit range.
pub fn splice_text_edits(source: &str, edits: &[TextEdit]) -> Result<(String, usize), String> {
    if edits.is_empty() {
        return Ok((source.to_owned(), 0));
    }

    let mut ordered: Vec<&TextEdit> = edits.iter().collect();
    ordered.sort_by(|a, b| {
        a.span
            .start
            .cmp(&b.span.start)
            .then_with(|| a.span.end.cmp(&b.span.end))
            .then_with(|| a.replacement.cmp(&b.replacement))
    });

    let mut unique: Vec<&TextEdit> = Vec::with_capacity(ordered.len());
    for edit in ordered {
        let start = edit.span.start as usize;
        let end = edit.span.end as usize;
        if start > end || end > source.len() {
            return Err(format!(
                "migration edit span {start}..{end} is out of bounds for source length {}",
                source.len()
            ));
        }
        if !source.is_char_boundary(start) || !source.is_char_boundary(end) {
            return Err(format!(
                "migration edit span {start}..{end} does not lie on UTF-8 character boundaries"
            ));
        }
        if let Some(prev) = unique.last() {
            if prev.span == edit.span && prev.replacement == edit.replacement {
                continue;
            }
            let prev_start = prev.span.start as usize;
            let prev_end = prev.span.end as usize;
            if start < prev_end || (start == prev_start && end == prev_end) {
                return Err(format!(
                    "overlapping migration edits at {prev_start}..{prev_end} and {start}..{end}"
                ));
            }
        }
        unique.push(edit);
    }

    let mut output = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for edit in &unique {
        let start = edit.span.start as usize;
        let end = edit.span.end as usize;
        output.push_str(&source[cursor..start]);
        output.push_str(&edit.replacement);
        cursor = end;
    }
    output.push_str(&source[cursor..]);
    Ok((output, unique.len()))
}

/// Build the sibling-program [`ModuleImportContract`] and implicit selective self-import line
/// for analyzing or re-emitting a `+++ faber test` section in its program context.
pub(super) fn build_test_section_context(
    pack: Option<&LocalePack>,
    edition: Edition,
    program_body: &str,
    test_content: &str,
) -> TestSectionContext {
    if program_body.trim().is_empty() {
        return TestSectionContext {
            source_with_self_import: test_content.to_owned(),
            #[cfg(feature = "hir-faber")]
            synthesized_self_import_specifier: None,
            contract: ModuleImportContract::default(),
        };
    }

    let lex_result = lex_with_options(
        program_body,
        pack.map(|p| p as &dyn KeywordPack),
        LexOptions { edition },
    );
    let parsed = parse_with_options(
        lex_result,
        ParseOptions {
            allow_bodyless_functions: false,
            edition,
        },
    );
    let Some(program) = parsed.program else {
        return TestSectionContext {
            source_with_self_import: test_content.to_owned(),
            #[cfg(feature = "hir-faber")]
            synthesized_self_import_specifier: None,
            contract: ModuleImportContract::default(),
        };
    };

    let interface =
        crate::program::compile::file_interface_for_program(&program, &parsed.interner, None);
    let mut exported_names = Vec::new();
    let mut exports_map = BTreeMap::new();
    for (name, _) in &interface.exports {
        exported_names.push(name.clone());
        exports_map.insert(name.clone(), VisibilityTier::Public);
    }
    exported_names.sort();

    let specifier = fresh_self_test_specifier(test_content);
    let mut contract = ModuleImportContract::default();
    contract
        .file_interfaces
        .insert(specifier.clone(), interface);
    contract
        .namespace_exports
        .insert(specifier.clone(), exports_map.clone());
    contract
        .namespace_declarations
        .insert(specifier.clone(), exports_map);
    contract.namespace_seams.insert(specifier.clone(), true);
    contract.self_test_import = Some(specifier.clone());
    contract.is_test_section = true;

    let synthesized_import_line = self_import_line(&specifier, &exported_names, pack);
    let mut source_with_self_import = test_content.to_owned();
    if let Some(line) = &synthesized_import_line {
        if !source_with_self_import.ends_with('\n') {
            source_with_self_import.push('\n');
        }
        source_with_self_import.push_str(line);
        source_with_self_import.push('\n');
    }

    TestSectionContext {
        source_with_self_import,
        #[cfg(feature = "hir-faber")]
        synthesized_self_import_specifier: synthesized_import_line.map(|_| specifier),
        contract,
    }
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
            latin_fallback = crate::locale::latin_locale_pack();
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
/// `+++ faber test` source, leaving any authored comments or string literals untouched.
#[cfg(feature = "hir-faber")]
pub(super) fn strip_synthesized_self_import(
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

    // Consume trailing horizontal whitespace and at most one line terminator after the statement.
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

    let mut out = String::with_capacity(emitted.len().saturating_sub(end - start));
    out.push_str(&emitted[..start]);
    out.push_str(&emitted[end..]);
    Ok(out)
}

/// Replace `[start..end]` inside `source` while matching the original section's trailing newline.
#[cfg(any(feature = "hir-faber", test))]
pub(super) fn splice_section_slice(
    source: &str,
    start: usize,
    end: usize,
    mut replacement: String,
) -> String {
    let original = &source[start..end];
    if original.ends_with('\n') && !replacement.ends_with('\n') {
        replacement.push('\n');
    } else if !original.ends_with('\n') && replacement.ends_with('\n') {
        replacement.pop();
    }
    let mut rewritten = String::with_capacity(source.len());
    rewritten.push_str(&source[..start]);
    rewritten.push_str(&replacement);
    rewritten.push_str(&source[end..]);
    rewritten
}
