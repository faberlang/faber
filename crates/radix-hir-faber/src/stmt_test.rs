use crate::trivia::{trim_boundary_newlines, write_leading_trivia};
use radix_codegen_shared::CodeWriter;
use radix_hir::HirTrivia;
use radix_lexer::{Interner, Span};

fn comment(interner: &mut Interner, text: &str) -> HirTrivia {
    HirTrivia::CommentLine {
        text: interner.intern(text),
        span: Span::default(),
    }
}

fn newline() -> HirTrivia {
    HirTrivia::Newline {
        span: Span::default(),
    }
}

#[test]
fn trim_boundary_newlines_keeps_internal_comment_paragraphs_and_drops_edges() {
    let mut interner = Interner::new();
    let trivia = vec![
        newline(),
        newline(),
        comment(&mut interner, " first"),
        newline(),
        newline(),
        newline(),
        comment(&mut interner, " second"),
        newline(),
        newline(),
    ];
    let trimmed = trim_boundary_newlines(&trivia, true, true);
    let mut writer = CodeWriter::new();
    write_leading_trivia(trimmed, &interner, &mut writer);
    assert_eq!(writer.finish(), "# first\n\n# second\n");
}

#[test]
fn trim_boundary_newlines_can_preserve_single_trailing_blank_at_file_start() {
    let mut interner = Interner::new();
    let trivia = vec![
        newline(),
        newline(),
        comment(&mut interner, " file header"),
        newline(),
        newline(),
        newline(),
    ];
    let trimmed = trim_boundary_newlines(&trivia, true, false);
    let mut writer = CodeWriter::new();
    write_leading_trivia(trimmed, &interner, &mut writer);
    assert_eq!(writer.finish(), "# file header\n\n");
}
