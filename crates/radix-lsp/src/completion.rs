//! Catalog completions (`textDocument/completion`) for `faber lsp`.
//!
//! Returns active single-codepoint operator glyphs from `radix-lexer` paired
//! with keyword spellings from the document's active reader locale pack.
//! Completions are emitted only when the cursor lies inside a `+++ faber`
//! program section; `+++ toml`, `+++ faber test`, `+++ sexp`, unknown sections,
//! section markers, and out-of-range positions return an empty completion list
//! without protocol errors or diagnostics.

use crate::position::LineIndex;
use crate::protocol::{CompletionItem, CompletionItemKind, CompletionList, Position};
use radix_module::driver::{Config, default_code_pack, peel_raw_source, split_frontmatter};
use radix_module::lexer::{
    KeywordOwner, KeywordPack, KeywordScope, OPERATOR_GLYPHS, keyword_specs,
};
use radix_module::locale::LocalePack;
use std::borrow::Cow;
use std::collections::BTreeSet;

/// Return a well-formed empty LSP completion list.
#[must_use]
pub fn empty_completion_list() -> CompletionList {
    CompletionList {
        is_incomplete: false,
        items: Vec::new(),
    }
}

/// Build operator-glyph and active-locale keyword completions at `position`.
#[must_use]
pub fn completions_for_document(
    name: &str,
    raw_source: &str,
    position: Position,
    compiler_config: &Config,
) -> CompletionList {
    let line_index = LineIndex::new(raw_source);
    let Some(raw_byte) = checked_byte_at_position(&line_index, position) else {
        return empty_completion_list();
    };
    let Ok(line_idx) = usize::try_from(position.line) else {
        return empty_completion_list();
    };
    if !is_inside_faber_program_section(raw_source, raw_byte, line_idx) {
        return empty_completion_list();
    }

    let declared_locale = extract_declared_locale(name, raw_source);
    let mut items = Vec::with_capacity(OPERATOR_GLYPHS.len() + keyword_specs().len());

    let mut glyphs = BTreeSet::new();
    for &glyph in OPERATOR_GLYPHS {
        if glyphs.insert(glyph) {
            items.push(CompletionItem {
                label: glyph.to_string(),
                kind: Some(CompletionItemKind::Operator),
            });
        }
    }

    let mut keywords = BTreeSet::new();
    match resolve_active_pack(declared_locale.as_deref(), compiler_config) {
        ActiveLocale::Latin => {
            for spec in keyword_specs() {
                if include_keyword_in_program_completion(spec.scope, spec.is_retired_declaration())
                    && keywords.insert(spec.text)
                {
                    items.push(CompletionItem {
                        label: spec.text.to_owned(),
                        kind: Some(CompletionItemKind::Keyword),
                    });
                }
            }
        }
        ActiveLocale::Pack(pack) => {
            for spec in keyword_specs() {
                if include_keyword_in_program_completion(spec.scope, spec.is_retired_declaration())
                    && let Some(spelling) = KeywordPack::keyword_spelling(pack.as_ref(), spec.text)
                    && keywords.insert(spelling)
                {
                    items.push(CompletionItem {
                        label: spelling.to_owned(),
                        kind: Some(CompletionItemKind::Keyword),
                    });
                }
            }
        }
        ActiveLocale::Unavailable => {}
    }

    CompletionList {
        is_incomplete: false,
        items,
    }
}

enum ActiveLocale<'a> {
    Latin,
    Pack(Cow<'a, LocalePack>),
    Unavailable,
}

fn include_keyword_in_program_completion(scope: KeywordScope, is_retired_decl: bool) -> bool {
    if is_retired_decl || matches!(scope, KeywordScope::TestOwned) {
        return false;
    }
    if let KeywordScope::Contextual(owners) = scope
        && (owners.contains(&KeywordOwner::RetiredMembership)
            || owners.contains(&KeywordOwner::RetiredTypeTest))
    {
        return false;
    }
    true
}

fn resolve_active_pack<'a>(
    declared_locale: Option<&str>,
    compiler_config: &'a Config,
) -> ActiveLocale<'a> {
    match declared_locale {
        Some("la") => ActiveLocale::Latin,
        Some(locale) => {
            if let Some(pack) = compiler_config.locale_pack.as_ref()
                && pack.metadata.id == locale
            {
                return ActiveLocale::Pack(Cow::Borrowed(pack));
            }
            if let Some(loader) = compiler_config.locale_pack_loader.as_ref()
                && let Ok(pack) = loader.load(locale)
            {
                return ActiveLocale::Pack(Cow::Owned(pack));
            }
            if locale == "en"
                && let Ok(pack) = default_code_pack(compiler_config)
            {
                return ActiveLocale::Pack(Cow::Owned(pack));
            }
            ActiveLocale::Unavailable
        }
        None => {
            if let Some(pack) = compiler_config.locale_pack.as_ref() {
                ActiveLocale::Pack(Cow::Borrowed(pack))
            } else if let Ok(pack) = default_code_pack(compiler_config) {
                ActiveLocale::Pack(Cow::Owned(pack))
            } else {
                ActiveLocale::Unavailable
            }
        }
    }
}

fn checked_byte_at_position(line_index: &LineIndex<'_>, position: Position) -> Option<usize> {
    let line_idx = usize::try_from(position.line).ok()?;
    let line_text = line_index.as_ide().line_text(line_idx)?;
    let line_utf16_len: usize = line_text.chars().map(char::len_utf16).sum();
    if usize::try_from(position.character).ok()? > line_utf16_len {
        return None;
    }
    line_index.byte_at_position(position)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Toml,
    Faber,
    Other,
}

fn is_inside_faber_program_section(raw_source: &str, raw_byte: usize, target_line: usize) -> bool {
    if let Ok(split) = split_frontmatter(raw_source) {
        if !split.has_program {
            return false;
        }
        let Ok(body_start) = usize::try_from(split.body_byte_offset) else {
            return false;
        };
        let body_end = body_start.saturating_add(split.body.len());
        return raw_byte >= body_start && raw_byte <= body_end;
    }

    // Fallback for mid-edit documents with empty `+++ faber` or incomplete markers.
    let mut current_kind = SectionKind::Faber;
    let mut in_bare_toml = false;
    let mut first_content_line = 0usize;
    let mut saw_marker = false;

    for (line_idx, raw_line) in raw_source.split('\n').enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line_idx == 0 && line.starts_with("#!") {
            if line_idx == target_line {
                return false;
            }
            first_content_line = 1;
            continue;
        }

        let trimmed = line.trim_end();
        if trimmed == "+++" {
            if !saw_marker && line_idx == first_content_line {
                current_kind = SectionKind::Toml;
                in_bare_toml = true;
            } else if in_bare_toml {
                current_kind = SectionKind::Faber;
                in_bare_toml = false;
            } else {
                current_kind = SectionKind::Faber;
            }
            saw_marker = true;
            if line_idx == target_line {
                return false;
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("+++ ") {
            let mut parts = rest.split_whitespace();
            current_kind = match (parts.next(), parts.next()) {
                (Some("toml"), _) => SectionKind::Toml,
                (Some("faber"), None) => SectionKind::Faber,
                _ => SectionKind::Other,
            };
            in_bare_toml = false;
            saw_marker = true;
            if line_idx == target_line {
                return false;
            }
            continue;
        }

        if line_idx == target_line {
            return current_kind == SectionKind::Faber;
        }
    }

    current_kind == SectionKind::Faber
}

fn extract_declared_locale(name: &str, raw_source: &str) -> Option<String> {
    if let Ok(peeled) = peel_raw_source(name, raw_source) {
        return peeled
            .frontmatter
            .as_ref()
            .and_then(|fm| fm.locale())
            .map(ToOwned::to_owned);
    }

    // Fallback when `+++ toml` or the body has mid-edit syntax errors.
    let mut in_toml = false;
    let mut in_bare_toml = false;
    let mut first_content_line = 0usize;
    let mut saw_marker = false;
    for (line_idx, raw_line) in raw_source.lines().enumerate() {
        let line = raw_line.trim();
        if line_idx == 0 && line.starts_with("#!") {
            first_content_line = 1;
            continue;
        }
        if line == "+++" {
            if !saw_marker && line_idx == first_content_line {
                in_toml = true;
                in_bare_toml = true;
                saw_marker = true;
                continue;
            }
            if in_bare_toml {
                break;
            }
            saw_marker = true;
            continue;
        }
        if line == "+++ toml" {
            in_toml = true;
            saw_marker = true;
            continue;
        }
        if line.starts_with("+++") {
            if in_toml {
                break;
            }
            saw_marker = true;
            continue;
        }
        if !in_toml || line.starts_with('#') {
            continue;
        }
        if let Some((key, value)) = line.split_once('=')
            && key.trim() == "locale"
        {
            let val = value.split('#').next().unwrap_or("").trim();
            if let Some(unquoted) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                return Some(unquoted.to_owned());
            }
        }
    }
    None
}
