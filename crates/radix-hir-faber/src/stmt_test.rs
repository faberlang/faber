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
fn unlabeled_and_targeted_jumps_emit_or_refuse() {
    use crate::{FaberCodegen, KeywordSurface, TypeBindingKind};
    use radix_hir::{
        ControlTargetId, DefId, HirBlock, HirControlTarget, HirId, HirModule, HirPresentation,
        HirStatement, HirStatementKind,
    };
    use radix_lexer::TokenKind;
    use radix_types::TypeTable;

    struct LatinSurface;
    impl KeywordSurface for LatinSurface {
        fn keyword(&self, _kind: TokenKind) -> &str {
            "kw"
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            id.canonical_key()
        }
        fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
            "typus"
        }
    }

    let mut interner = Interner::new();
    let row = interner.intern("row");
    let types = TypeTable::new();
    let presentation = HirPresentation::empty();
    let surface = LatinSurface;

    let unlabeled_module = HirModule {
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
            ],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let output = FaberCodegen::new(&types, &interner)
        .generate(&unlabeled_module, &presentation, &surface)
        .expect("unlabeled jumps emit cleanly");
    assert!(output.code.contains("rumpe"), "{}", output.code);
    assert!(output.code.contains("perge"), "{}", output.code);

    for targeted in [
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
                coordinates: vec![(DefId(1), row)],
                target_id: Some(ControlTargetId::Lane(HirId(11))),
            })),
            span: Span::default(),
        },
    ] {
        let targeted_module = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(vec![targeted], None, Span::default())),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let err = FaberCodegen::new(&types, &interner)
            .generate(&targeted_module, &presentation, &surface)
            .expect_err("targeted jump must refuse in radix-hir-faber");
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "targeted_control_target_unsupported_not_yet"),
            "unexpected error: {err:?}"
        );
    }
}
