//! Multi-locale, multi-section semantic syntax highlighting for Faber (`.fab`).
//!
//! Powered directly by the real compiler lexer (`radix-lexer`) plus resolved
//! semantic symbols from [`DocumentIndex`], eliminating any need for a separate
//! tree-sitter or static TextMate grammar:
//! - Layer 1 (always available, even mid-keystroke on broken code): scans `+++`
//!   section headers (`+++ toml`, `+++ faber`, `+++ faber test`, `+++ sexp ...`,
//!   etc.), highlights TOML frontmatter and S-expr sections, and lexes every
//!   Faber code/test section using the document's active reader locale pack.
//! - Layer 2 (semantic upgrade when HIR is available): classifies resolved
//!   classes, enums/unions, interfaces, variants, functions/kernels, methods,
//!   fields, parameters, locals, constants, type parameters, and imported module
//!   namespaces with `declaration` / `readonly` / `defaultLibrary` modifiers.

use std::collections::BTreeMap;

use crate::index::{DocumentIndex, SymbolKind, TokenSemanticKind};
use crate::source::{LineIndex, TextSpan, Utf16Cursor};
use radix_module::diagnostics::Edition;
use radix_module::driver::{Config, default_code_pack, peel_raw_source};
use radix_module::lexer::{
    KeywordPack, LexOptions, TokenKind, keyword_token_kind, lex_with_options, lookup_keyword_spec,
};
use radix_module::locale::LocalePack;
use radix_module::semantic::numeric_width::is_numeric_width_type_sugar;
use radix_module::semantic::types::{
    lookup_collection_type_spec, lookup_primitive_type_spec, lookup_tensor_family_type_spec,
};

/// Standard LSP 3.17 semantic token types advertised in `semanticTokensProvider.legend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SemanticTokenType {
    /// Language keywords in the document's active reader locale.
    Keyword = 0,
    /// Built-in types (`int`, `f32`, `string`, `tensor`, `list`, ...) and unresolved PascalCase types.
    Type = 1,
    /// User-defined classes (`class` / `genus`) and schemas.
    Class = 2,
    /// User-defined enums (`enum` / `ordo`) and tagged unions (`union` / `discretio`).
    Enum = 3,
    /// User-defined interfaces (`interface` / `pactum`).
    Interface = 4,
    /// Generic type and size parameters (`T`, `size R`).
    TypeParameter = 5,
    /// Enum and tagged-union variants.
    EnumMember = 6,
    /// Functions and kernels (`fn`, `kernel`).
    Function = 7,
    /// Class/interface methods and dot-called member functions.
    Method = 8,
    /// Class fields and TOML frontmatter keys.
    Property = 9,
    /// Function, method, and kernel parameters.
    Parameter = 10,
    /// Local bindings and constants (`readonly` modifier set on `const`).
    Variable = 11,
    /// Imported module namespaces (`math`, `storage`, `muon`, `kv`, ...).
    Namespace = 12,
    /// Annotations (`@ public`, `@ shared`, `@ conversion`, ...).
    Decorator = 13,
    /// String, ASCII, template, byte, and regex literals.
    String = 14,
    /// Numeric literals (`int`, `float`, hex, `∞`, `π`).
    Number = 15,
    /// `#` line comments, shebangs, and `;` S-expr comments.
    Comment = 16,
    /// Operators and Faber Unicode glyphs (`←`, `→`, `∷`, `↦`, `≡`, `⋅`, `+`, ...).
    Operator = 17,
    /// `+++` section headers (`+++ toml`, `+++ faber`, `+++ faber test`, `+++ sexp hir`, ...).
    Macro = 18,
}

impl SemanticTokenType {
    /// Ordered LSP 3.17 legend token-type names matching `Self as u32`.
    pub const LEGEND_NAMES: &'static [&'static str] = &[
        "keyword",
        "type",
        "class",
        "enum",
        "interface",
        "typeParameter",
        "enumMember",
        "function",
        "method",
        "property",
        "parameter",
        "variable",
        "namespace",
        "decorator",
        "string",
        "number",
        "comment",
        "operator",
        "macro",
    ];

    /// Zero-based legend index for LSP delta encoding.
    #[must_use]
    pub const fn index(self) -> u32 {
        self as u32
    }
}

/// Bitmask of standard LSP 3.17 semantic token modifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct SemanticTokenModifiers(u32);

impl SemanticTokenModifiers {
    /// Ordered LSP 3.17 legend modifier names matching bit positions `0..4`.
    pub const LEGEND_NAMES: &'static [&'static str] =
        &["declaration", "definition", "readonly", "defaultLibrary"];

    /// No modifiers set.
    pub const NONE: Self = Self(0);
    /// Symbol at its declaration site.
    pub const DECLARATION: Self = Self(1 << 0);
    /// Symbol at its defining site.
    pub const DEFINITION: Self = Self(1 << 1);
    /// Immutable constant binding (`const`).
    pub const READONLY: Self = Self(1 << 2);
    /// Built-in language/standard-library symbol or type.
    pub const DEFAULT_LIBRARY: Self = Self(1 << 3);

    /// Combine two modifier bitmasks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Raw modifier bitset for LSP delta encoding.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// One protocol-neutral semantic highlight span anchored to raw document UTF-8 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticToken {
    /// Non-empty, single-line half-open UTF-8 byte span in the raw document.
    pub span: TextSpan,
    /// Highlight category.
    pub token_type: SemanticTokenType,
    /// Modifier bitset.
    pub modifiers: SemanticTokenModifiers,
}

/// Compute sorted, non-overlapping, single-line semantic tokens for a raw `.fab` document.
///
/// Works on both valid and partially-typed/broken documents by layering the real
/// locale-aware Faber lexer with optional resolved symbols from [`DocumentIndex`].
#[must_use]
pub fn semantic_tokens_for_document(
    name: &str,
    raw_source: &str,
    index: Option<&DocumentIndex>,
    compiler_config: &Config,
) -> Vec<SemanticToken> {
    if raw_source.is_empty() {
        return Vec::new();
    }

    let (edition, declared_locale) = extract_header_metadata(name, raw_source, compiler_config);
    let owned_pack = resolve_owned_pack(declared_locale.as_deref(), compiler_config);
    let effective_pack: Option<&LocalePack> = if declared_locale.as_deref() == Some("la") {
        None
    } else {
        owned_pack.as_ref().or(compiler_config.locale_pack.as_ref())
    };
    let keyword_pack = effective_pack.map(|pack| pack as &dyn KeywordPack);
    let is_latin_surface = effective_pack.is_none();

    let mut semantic_map = BTreeMap::new();
    if let Some(index) = index {
        index.collect_semantic_token_map(&mut semantic_map);
    }

    let mut raw_tokens = Vec::new();
    let sections = scan_raw_sections(raw_source, &mut raw_tokens);
    for section in sections {
        let slice = &raw_source[section.start..section.end];
        match section.kind {
            SectionKind::Toml => emit_toml_tokens(slice, section.start, &mut raw_tokens),
            SectionKind::Faber => emit_faber_tokens(
                slice,
                section.start,
                keyword_pack,
                edition,
                is_latin_surface,
                &semantic_map,
                &mut raw_tokens,
            ),
            SectionKind::Sexp => emit_sexp_tokens(slice, section.start, &mut raw_tokens),
            SectionKind::Other => {}
        }
    }

    normalize_single_line_tokens(raw_source, raw_tokens)
}

/// Encode sorted single-line [`SemanticToken`]s into the standard LSP 3.17
/// relative 5-integer-per-token array (`[deltaLine, deltaStart, length, type, modifiers]`).
#[must_use]
pub fn encode_lsp_semantic_tokens(
    line_index: &LineIndex<'_>,
    tokens: &[SemanticToken],
) -> Vec<u32> {
    let mut data = Vec::with_capacity(tokens.len() * 5);
    let mut prev_line = 0u32;
    let mut prev_start = 0u32;

    let mut cursor = Utf16Cursor::new(line_index);
    for token in tokens {
        let start = cursor.position(token.span.start);
        let end = cursor.position(token.span.end);
        if start.line != end.line || end.character <= start.character {
            continue;
        }
        let delta_line = start.line.saturating_sub(prev_line);
        let delta_start = if delta_line == 0 {
            start.character.saturating_sub(prev_start)
        } else {
            start.character
        };
        let length = end.character - start.character;
        data.push(delta_line);
        data.push(delta_start);
        data.push(length);
        data.push(token.token_type.index());
        data.push(token.modifiers.bits());
        prev_line = start.line;
        prev_start = start.character;
    }

    data
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Toml,
    Faber,
    Sexp,
    Other,
}

#[derive(Debug, Clone, Copy)]
struct RawSection {
    kind: SectionKind,
    start: usize,
    end: usize,
}

fn scan_raw_sections(raw_source: &str, tokens: &mut Vec<SemanticToken>) -> Vec<RawSection> {
    let mut sections = Vec::new();
    let mut current_kind = SectionKind::Faber;
    let mut current_start = 0usize;
    let mut offset = 0usize;
    let mut is_first_line = true;

    for raw_line in raw_source.split_inclusive('\n') {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let next_offset = offset + raw_line.len();

        if is_first_line {
            is_first_line = false;
            if line.starts_with("#!") {
                tokens.push(SemanticToken {
                    span: TextSpan {
                        start: offset,
                        end: offset + line.len(),
                    },
                    token_type: SemanticTokenType::Comment,
                    modifiers: SemanticTokenModifiers::NONE,
                });
                current_start = next_offset;
                offset = next_offset;
                continue;
            }
        }

        if let Some(next_kind) = classify_section_header(line) {
            if offset > current_start {
                sections.push(RawSection {
                    kind: current_kind,
                    start: current_start,
                    end: offset,
                });
            }
            let trimmed_len = line.trim_end().len();
            if trimmed_len > 0 {
                tokens.push(SemanticToken {
                    span: TextSpan {
                        start: offset,
                        end: offset + trimmed_len,
                    },
                    token_type: SemanticTokenType::Macro,
                    modifiers: SemanticTokenModifiers::NONE,
                });
            }
            current_kind = next_kind;
            current_start = next_offset;
        }

        offset = next_offset;
    }

    if raw_source.len() > current_start {
        sections.push(RawSection {
            kind: current_kind,
            start: current_start,
            end: raw_source.len(),
        });
    }

    sections
}

fn classify_section_header(line: &str) -> Option<SectionKind> {
    let trimmed = line.trim_end();
    if trimmed == "+++" {
        return Some(SectionKind::Faber);
    }
    let rest = trimmed.strip_prefix("+++ ")?;
    let head = rest.split_whitespace().next().unwrap_or("");
    match head {
        "toml" => Some(SectionKind::Toml),
        "faber" => Some(SectionKind::Faber),
        "sexp" => Some(SectionKind::Sexp),
        _ => Some(SectionKind::Other),
    }
}

fn extract_header_metadata(
    name: &str,
    raw_source: &str,
    compiler_config: &Config,
) -> (Edition, Option<String>) {
    if let Ok(peeled) = peel_raw_source(name, raw_source) {
        let edition = peeled
            .frontmatter
            .as_ref()
            .and_then(|fm| fm.edition())
            .and_then(|raw| raw.parse::<Edition>().ok())
            .unwrap_or(compiler_config.edition);
        let locale = peeled
            .frontmatter
            .as_ref()
            .and_then(|fm| fm.locale())
            .map(ToOwned::to_owned);
        return (edition, locale);
    }

    // Fallback for documents with syntax errors inside `+++ toml` mid-edit:
    // scan for `locale = "..."` and `edition = "..."` before the next `+++`.
    let mut edition = compiler_config.edition;
    let mut locale = None;
    let mut in_toml = false;
    for raw_line in raw_source.lines() {
        let line = raw_line.trim();
        if line == "+++ toml" {
            in_toml = true;
            continue;
        }
        if line.starts_with("+++") {
            if in_toml {
                break;
            }
            continue;
        }
        if !in_toml || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.split('#').next().unwrap_or("").trim();
            if let Some(unquoted) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                if key == "locale" {
                    locale = Some(unquoted.to_owned());
                } else if key == "edition"
                    && let Ok(parsed) = unquoted.parse::<Edition>()
                {
                    edition = parsed;
                }
            }
        }
    }
    (edition, locale)
}

fn resolve_owned_pack(
    declared_locale: Option<&str>,
    compiler_config: &Config,
) -> Option<LocalePack> {
    match declared_locale {
        Some("la") => None,
        Some(locale) => {
            if compiler_config
                .locale_pack
                .as_ref()
                .is_some_and(|p| p.metadata.id == locale)
            {
                None
            } else {
                compiler_config
                    .locale_pack_loader
                    .as_ref()
                    .and_then(|loader| loader.load(locale).ok())
                    .or_else(|| {
                        (locale == "en")
                            .then(|| default_code_pack(compiler_config).ok())
                            .flatten()
                    })
            }
        }
        None => {
            if compiler_config.locale_pack.is_some() {
                None
            } else {
                default_code_pack(compiler_config).ok()
            }
        }
    }
}

fn emit_toml_tokens(slice: &str, base_offset: usize, out: &mut Vec<SemanticToken>) {
    let mut offset = 0usize;
    for raw_line in slice.split_inclusive('\n') {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let line_start = base_offset + offset;
        let trimmed_start = line.len() - line.trim_start().len();
        let trimmed = &line[trimmed_start..];

        if trimmed.starts_with('#') {
            out.push(SemanticToken {
                span: TextSpan {
                    start: line_start + trimmed_start,
                    end: line_start + line.len(),
                },
                token_type: SemanticTokenType::Comment,
                modifiers: SemanticTokenModifiers::NONE,
            });
        } else if trimmed.starts_with('[') && trimmed.trim_end().ends_with(']') {
            out.push(SemanticToken {
                span: TextSpan {
                    start: line_start + trimmed_start,
                    end: line_start + trimmed_start + trimmed.trim_end().len(),
                },
                token_type: SemanticTokenType::Namespace,
                modifiers: SemanticTokenModifiers::NONE,
            });
        } else if let Some(eq_idx) = line.find('=') {
            let key_part = line[..eq_idx].trim();
            if !key_part.is_empty()
                && let Some(key_rel) = line[..eq_idx].find(key_part)
            {
                out.push(SemanticToken {
                    span: TextSpan {
                        start: line_start + key_rel,
                        end: line_start + key_rel + key_part.len(),
                    },
                    token_type: SemanticTokenType::Property,
                    modifiers: SemanticTokenModifiers::NONE,
                });
            }
            out.push(SemanticToken {
                span: TextSpan {
                    start: line_start + eq_idx,
                    end: line_start + eq_idx + 1,
                },
                token_type: SemanticTokenType::Operator,
                modifiers: SemanticTokenModifiers::NONE,
            });
            emit_toml_value_tokens(&line[eq_idx + 1..], line_start + eq_idx + 1, out);
        }

        offset += raw_line.len();
    }
}

fn emit_toml_value_tokens(val: &str, base_offset: usize, out: &mut Vec<SemanticToken>) {
    let bytes = val.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || matches!(b, b',' | b'[' | b']' | b'{' | b'}') {
            i += 1;
            continue;
        }
        if b == b'#' {
            out.push(SemanticToken {
                span: TextSpan {
                    start: base_offset + i,
                    end: base_offset + bytes.len(),
                },
                token_type: SemanticTokenType::Comment,
                modifiers: SemanticTokenModifiers::NONE,
            });
            break;
        }
        if b == b'"' || b == b'\'' {
            let quote = b;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && quote == b'"' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(SemanticToken {
                span: TextSpan {
                    start: base_offset + start,
                    end: base_offset + i,
                },
                token_type: SemanticTokenType::String,
                modifiers: SemanticTokenModifiers::NONE,
            });
            continue;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b',' | b'[' | b']' | b'{' | b'}' | b'#')
        {
            i += 1;
        }
        let word = &val[start..i];
        let token_type = if matches!(word, "true" | "false") {
            Some(SemanticTokenType::Keyword)
        } else if word
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit() || c == '-')
        {
            Some(SemanticTokenType::Number)
        } else {
            None
        };
        if let Some(token_type) = token_type {
            out.push(SemanticToken {
                span: TextSpan {
                    start: base_offset + start,
                    end: base_offset + i,
                },
                token_type,
                modifiers: SemanticTokenModifiers::NONE,
            });
        }
    }
}

fn emit_sexp_tokens(slice: &str, base_offset: usize, out: &mut Vec<SemanticToken>) {
    let bytes = slice.as_bytes();
    let mut i = 0usize;
    let mut expect_head = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b';' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(SemanticToken {
                span: TextSpan {
                    start: base_offset + start,
                    end: base_offset + i,
                },
                token_type: SemanticTokenType::Comment,
                modifiers: SemanticTokenModifiers::NONE,
            });
            continue;
        }
        if b == b'(' {
            expect_head = true;
            i += 1;
            continue;
        }
        if b == b')' {
            expect_head = false;
            i += 1;
            continue;
        }
        if b == b'"' {
            expect_head = false;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(SemanticToken {
                span: TextSpan {
                    start: base_offset + start,
                    end: base_offset + i,
                },
                token_type: SemanticTokenType::String,
                modifiers: SemanticTokenModifiers::NONE,
            });
            continue;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'(' | b')' | b'"' | b';')
        {
            i += 1;
        }
        let atom = &slice[start..i];
        let token_type = if expect_head {
            Some(SemanticTokenType::Keyword)
        } else if matches!(atom, "#true" | "#false" | "#nil") {
            Some(SemanticTokenType::Keyword)
        } else if atom.chars().next().is_some_and(|c| {
            c.is_ascii_digit()
                || ((c == '-' || c == '+') && atom.len() > 1 && atom.as_bytes()[1].is_ascii_digit())
        }) {
            Some(SemanticTokenType::Number)
        } else {
            None
        };
        expect_head = false;
        if let Some(token_type) = token_type {
            out.push(SemanticToken {
                span: TextSpan {
                    start: base_offset + start,
                    end: base_offset + i,
                },
                token_type,
                modifiers: SemanticTokenModifiers::NONE,
            });
        }
    }
}

fn emit_faber_tokens(
    body: &str,
    base_offset: usize,
    keyword_pack: Option<&dyn KeywordPack>,
    edition: Edition,
    is_latin_surface: bool,
    semantic_map: &BTreeMap<(usize, usize), TokenSemanticKind>,
    out: &mut Vec<SemanticToken>,
) {
    let lexed = lex_with_options(body, keyword_pack, LexOptions { edition });
    let tokens = &lexed.tokens;

    for (idx, token) in tokens.iter().enumerate() {
        let start = token.span.start as usize;
        let end = token.span.end as usize;
        if start >= end || end > body.len() {
            continue;
        }
        let raw_span = TextSpan {
            start: base_offset + start,
            end: base_offset + end,
        };

        let classified = match &token.kind {
            TokenKind::LParen
            | TokenKind::RParen
            | TokenKind::LBrace
            | TokenKind::RBrace
            | TokenKind::LBracket
            | TokenKind::RBracket
            | TokenKind::Comma
            | TokenKind::Colon
            | TokenKind::Semicolon
            | TokenKind::Dot
            | TokenKind::Newline
            | TokenKind::Eof
            | TokenKind::Error => None,

            TokenKind::LineComment(_) | TokenKind::InlineLineComment(_) => {
                Some((SemanticTokenType::Comment, SemanticTokenModifiers::NONE))
            }

            TokenKind::String(_)
            | TokenKind::AsciiString(_)
            | TokenKind::BacktickString(_)
            | TokenKind::BytesString(_)
            | TokenKind::RegexString(_) => {
                Some((SemanticTokenType::String, SemanticTokenModifiers::NONE))
            }

            TokenKind::Integer(_)
            | TokenKind::BigInteger(_)
            | TokenKind::FloatText { .. }
            | TokenKind::Infinity
            | TokenKind::MathAtom(_) => {
                Some((SemanticTokenType::Number, SemanticTokenModifiers::NONE))
            }

            TokenKind::At => Some((SemanticTokenType::Decorator, SemanticTokenModifiers::NONE)),

            TokenKind::Underscore(_) => {
                Some((SemanticTokenType::Keyword, SemanticTokenModifiers::NONE))
            }

            TokenKind::Ident(sym) => {
                let ident_text = lexed.interner.resolve(*sym);
                classify_ident_token(
                    ident_text,
                    raw_span,
                    prev_non_trivia(tokens, idx),
                    next_non_trivia(tokens, idx),
                    &lexed,
                    is_latin_surface,
                    semantic_map,
                )
            }

            _ => {
                let text = &body[start..end];
                if text.chars().any(char::is_alphabetic) {
                    Some((SemanticTokenType::Keyword, SemanticTokenModifiers::NONE))
                } else {
                    Some((SemanticTokenType::Operator, SemanticTokenModifiers::NONE))
                }
            }
        };

        if let Some((token_type, modifiers)) = classified {
            out.push(SemanticToken {
                span: raw_span,
                token_type,
                modifiers,
            });
        }
    }
}

fn classify_ident_token(
    ident_text: &str,
    raw_span: TextSpan,
    prev_tok: Option<&TokenKind>,
    next_tok: Option<&TokenKind>,
    lexed: &radix_module::lexer::LexResult,
    is_latin_surface: bool,
    semantic_map: &BTreeMap<(usize, usize), TokenSemanticKind>,
) -> Option<(SemanticTokenType, SemanticTokenModifiers)> {
    // `@ public`, `@ shared`, `@ conversion` -> decorator name right after `@`.
    if matches!(prev_tok, Some(TokenKind::At)) {
        return Some((SemanticTokenType::Decorator, SemanticTokenModifiers::NONE));
    }

    // Layer 2: exact-span resolved semantic symbol from `DocumentIndex` wins over
    // contextual keywords so user variables/fields/params named e.g. `from`,
    // `value`, `size` highlight accurately as symbols rather than keywords.
    if let Some(&resolved) = semantic_map.get(&(raw_span.start, raw_span.end)) {
        return Some(match resolved {
            TokenSemanticKind::ExternalNamespace => {
                (SemanticTokenType::Namespace, SemanticTokenModifiers::NONE)
            }
            TokenSemanticKind::ExternalMember => {
                let kind = if matches!(next_tok, Some(TokenKind::LParen | TokenKind::LtAscii)) {
                    SemanticTokenType::Function
                } else if starts_with_uppercase(ident_text) {
                    SemanticTokenType::Class
                } else {
                    SemanticTokenType::Property
                };
                (kind, SemanticTokenModifiers::NONE)
            }
            TokenSemanticKind::Local {
                kind,
                is_declaration,
                is_parameter,
            } => {
                let mut mods = if is_declaration {
                    SemanticTokenModifiers::DECLARATION
                } else {
                    SemanticTokenModifiers::NONE
                };
                let token_type = match kind {
                    SymbolKind::Module => SemanticTokenType::Namespace,
                    SymbolKind::Class | SymbolKind::Struct => SemanticTokenType::Class,
                    SymbolKind::Enum => SemanticTokenType::Enum,
                    SymbolKind::Interface => SemanticTokenType::Interface,
                    SymbolKind::EnumMember => SemanticTokenType::EnumMember,
                    SymbolKind::Function => SemanticTokenType::Function,
                    SymbolKind::Method => SemanticTokenType::Method,
                    SymbolKind::Field => SemanticTokenType::Property,
                    SymbolKind::TypeParameter => SemanticTokenType::TypeParameter,
                    SymbolKind::Constant => {
                        mods = mods.union(SemanticTokenModifiers::READONLY);
                        SemanticTokenType::Variable
                    }
                    SymbolKind::Variable => {
                        if is_parameter {
                            SemanticTokenType::Parameter
                        } else {
                            SemanticTokenType::Variable
                        }
                    }
                };
                (token_type, mods)
            }
        });
    }

    // Layer 1: real locale-aware keywords and built-in types from the lexer side tables.
    if lexed.reader_keyword_latin_keys.contains_key(ident_text)
        || (is_latin_surface
            && (keyword_token_kind(ident_text).is_some()
                || lookup_keyword_spec(ident_text).is_some()))
    {
        return Some((SemanticTokenType::Keyword, SemanticTokenModifiers::NONE));
    }

    if lexed.reader_type_latin_keys.contains_key(ident_text)
        || is_numeric_width_type_sugar(ident_text)
        || (is_latin_surface && is_canonical_latin_builtin_type(ident_text))
    {
        return Some((
            SemanticTokenType::Type,
            SemanticTokenModifiers::DEFAULT_LIBRARY,
        ));
    }

    if lexed.reader_math_prefix_keys.contains_key(ident_text) {
        return Some((
            SemanticTokenType::Function,
            SemanticTokenModifiers::DEFAULT_LIBRARY,
        ));
    }

    // Graceful syntactic fallback for unresolved identifiers (e.g. broken code mid-edit
    // or built-in methods like `.length()`, `.sqrt()`, `.contains()`).
    if matches!(prev_tok, Some(TokenKind::Dot)) {
        let kind = if matches!(next_tok, Some(TokenKind::LParen | TokenKind::LtAscii)) {
            SemanticTokenType::Method
        } else {
            SemanticTokenType::Property
        };
        return Some((kind, SemanticTokenModifiers::NONE));
    }
    if matches!(next_tok, Some(TokenKind::LParen)) {
        return Some((SemanticTokenType::Function, SemanticTokenModifiers::NONE));
    }
    if starts_with_uppercase(ident_text) {
        return Some((SemanticTokenType::Type, SemanticTokenModifiers::NONE));
    }
    None
}

fn prev_non_trivia(tokens: &[radix_module::lexer::Token], idx: usize) -> Option<&TokenKind> {
    let mut i = idx;
    while i > 0 {
        i -= 1;
        let kind = &tokens[i].kind;
        if matches!(kind, TokenKind::Newline) {
            return None;
        }
        if !kind.is_trivia() {
            return Some(kind);
        }
    }
    None
}

fn next_non_trivia(tokens: &[radix_module::lexer::Token], idx: usize) -> Option<&TokenKind> {
    for tok in tokens.iter().skip(idx + 1) {
        if matches!(tok.kind, TokenKind::Newline | TokenKind::Eof) {
            return None;
        }
        if !tok.kind.is_trivia() {
            return Some(&tok.kind);
        }
    }
    None
}

fn starts_with_uppercase(s: &str) -> bool {
    s.chars().next().is_some_and(char::is_uppercase)
}

fn is_canonical_latin_builtin_type(ident: &str) -> bool {
    lookup_primitive_type_spec(ident).is_some()
        || lookup_collection_type_spec(ident).is_some()
        || lookup_tensor_family_type_spec(ident).is_some()
}

/// Split multi-line tokens at newline boundaries, sort by `(start, end)`, and
/// drop overlapping tokens so LSP encoding invariants always hold.
fn normalize_single_line_tokens(
    raw_source: &str,
    tokens: Vec<SemanticToken>,
) -> Vec<SemanticToken> {
    let mut split = Vec::with_capacity(tokens.len());
    for token in tokens {
        if token.span.start >= token.span.end || token.span.end > raw_source.len() {
            continue;
        }
        let slice = &raw_source[token.span.start..token.span.end];
        if !slice.contains('\n') {
            split.push(token);
            continue;
        }
        let mut cursor = token.span.start;
        for segment in slice.split_inclusive('\n') {
            let trimmed = segment.trim_end_matches(['\r', '\n']);
            if !trimmed.is_empty() {
                split.push(SemanticToken {
                    span: TextSpan {
                        start: cursor,
                        end: cursor + trimmed.len(),
                    },
                    token_type: token.token_type,
                    modifiers: token.modifiers,
                });
            }
            cursor += segment.len();
        }
    }

    split.sort_by_key(|t| (t.span.start, t.span.end));
    let mut deduped: Vec<SemanticToken> = Vec::with_capacity(split.len());
    for token in split {
        if let Some(last) = deduped.last()
            && token.span.start < last.span.end
        {
            continue;
        }
        deduped.push(token);
    }
    deduped
}
