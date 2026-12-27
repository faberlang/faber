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

#[test]
fn unlabeled_and_targeted_jumps_emit_cleanly() {
    use crate::{FaberCodegen, KeywordSurface, TypeBindingKind};
    use radix_hir::{
        ControlTargetId, DefId, HirBlock, HirControlTarget, HirId, HirModule, HirPresentation,
        HirStatement, HirStatementKind,
    };
    use radix_lexer::{KeywordId, TokenKind};
    use radix_types::TypeTable;

    struct LatinSurface;
    impl KeywordSurface for LatinSurface {
        fn keyword(&self, kind: TokenKind) -> &str {
            match kind {
                TokenKind::Apud => "apud",
                _ => "kw",
            }
        }
        fn contextual_keyword(&self, id: KeywordId) -> &str {
            id.canonical_key()
        }
        fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
            "typus"
        }
    }

    struct EnglishSurface;
    impl KeywordSurface for EnglishSurface {
        fn keyword(&self, kind: TokenKind) -> &str {
            match kind {
                TokenKind::Apud => "at",
                _ => "kw",
            }
        }
        fn contextual_keyword(&self, id: KeywordId) -> &str {
            match id {
                KeywordId::Rumpe => "break",
                KeywordId::Perge => "continue",
                KeywordId::Ergo => "then",
                _ => id.canonical_key(),
            }
        }
        fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
            "type"
        }
    }

    let mut interner = Interner::new();
    let row = interner.intern("row");
    let col = interner.intern("col");
    let types = TypeTable::new();
    let presentation = HirPresentation::empty();

    let module = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                HirStatement {
                    id: HirId(1),
                    kind: HirStatementKind::Break(None),
                    span: Span::default(),
                },
                HirStatement {
                    id: HirId(2),
                    kind: HirStatementKind::Continue(None),
                    span: Span::default(),
                },
                HirStatement {
                    id: HirId(3),
                    kind: HirStatementKind::Break(Some(HirControlTarget {
                        coordinates: vec![(DefId(1), row)],
                        target_id: Some(ControlTargetId::Sequential(HirId(10), 0)),
                    })),
                    span: Span::default(),
                },
                HirStatement {
                    id: HirId(4),
                    kind: HirStatementKind::Continue(Some(HirControlTarget {
                        coordinates: vec![(DefId(1), row), (DefId(2), col)],
                        target_id: Some(ControlTargetId::Lane(HirId(11))),
                    })),
                    span: Span::default(),
                },
            ],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let la = FaberCodegen::new(&types, &interner)
        .generate(&module, &presentation, &LatinSurface)
        .expect("Latin jumps emit cleanly");
    assert!(la.code.contains("rumpe\n"), "{}", la.code);
    assert!(la.code.contains("perge\n"), "{}", la.code);
    assert!(la.code.contains("rumpe apud [row]\n"), "{}", la.code);
    assert!(la.code.contains("perge apud [row, col]\n"), "{}", la.code);

    let en = FaberCodegen::new(&types, &interner)
        .generate(&module, &presentation, &EnglishSurface)
        .expect("English jumps emit cleanly");
    assert!(en.code.contains("break\n"), "{}", en.code);
    assert!(en.code.contains("continue\n"), "{}", en.code);
    assert!(en.code.contains("break at [row]\n"), "{}", en.code);
    assert!(en.code.contains("continue at [row, col]\n"), "{}", en.code);
}
