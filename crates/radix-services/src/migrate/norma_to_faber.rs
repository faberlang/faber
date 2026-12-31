//! Opt-in, byte-preserving stdlib import spelling migration.
use radix_diagnostics::{Span, TextEdit};
use radix_lexer::{KeywordPack, LexOptions, TokenKind, lex_with_options};
use radix_parser::{ParseOptions, parse_with_options};
use radix_syntax::StmtKind;

use super::registry::MigrationSectionContext;

pub(super) fn rewrite(ctx: &MigrationSectionContext<'_>) -> Result<Vec<TextEdit>, String> {
    let lexed = lex_with_options(
        ctx.source,
        ctx.locale_pack.map(|p| p as &dyn KeywordPack),
        LexOptions {
            edition: ctx.edition,
        },
    );
    let tokens = lexed.tokens.clone();
    let parsed = parse_with_options(
        lexed,
        ParseOptions {
            allow_bodyless_functions: false,
            edition: ctx.edition,
        },
    );
    let mut edits = Vec::new();
    if let Some(program) = parsed.program {
        for stmt in program.statements {
            if let StmtKind::Import(import) = stmt.kind {
                if import.target.is_some()
                    || !parsed.interner.resolve(import.path).starts_with("norma:")
                {
                    continue;
                }
                for token in &tokens {
                    if token.span.start < import.span.start || token.span.end > import.span.end {
                        continue;
                    }
                    if let TokenKind::String(symbol) = token.kind {
                        if symbol != import.path {
                            continue;
                        }
                        let start = token.span.start as usize + 1;
                        if ctx.source.get(start..start + 6) == Some("norma:") {
                            edits.push(TextEdit {
                                span: Span::new(start as u32, (start + 6) as u32),
                                replacement: "faber:".to_owned(),
                            });
                            break;
                        }
                    }
                }
            }
        }
    }
    Ok(edits)
}
