//! Thread directives retain their literal mode word on localized surfaces.
//!
//! Neither mode word is translated through the keyword table: the parser
//! accepts the exact authored spelling in this directive slot.

use super::*;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLiteral};
use radix_lexer::{Interner, Span, TokenKind};
use radix_types::TypeTable;

/// A reader surface that localizes both head words, as a morphology pack
/// would: `filum` renders as its locale keyword and `lane` as a spelling the
/// parser would refuse in the directive slot.
struct LocalizedSurface;

impl KeywordSurface for LocalizedSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Itera => "cho",
            TokenKind::Sit => "giả_sử",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let key = id.canonical_key();
        match key {
            "filum" => "luồng",
            // The vi pack row for the word `lane`; the directive must never
            // pick it up.
            "lane" => "làn",
            other => other,
        }
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &str {
        "type"
    }
}

fn threaded_loop(interner: &mut Interner, mode: radix_hir::HirFilumMode) -> HirExpression {
    let binding_name = interner.intern("i");
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: Some(radix_hir::HirFilum { mode, domain: 1 }),
            binding: DefId(2),
            binding_name,
            binding_ty: None,
            iter: Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                ty: None,
                span: Span::default(),
            }),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    }
}

#[test]
fn a_localized_surface_still_emits_the_literal_lane_word() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let loop_expr = threaded_loop(&mut interner, radix_hir::HirFilumMode::Lane);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(
        &loop_expr,
        &FxHashMap::default(),
        &LocalizedSurface,
        &mut writer,
    );
    let emitted = writer.finish();
    assert!(emitted.contains("luồng lane"), "{emitted:?}");
    assert!(!emitted.contains("làn"), "{emitted:?}");
}

#[test]
fn a_localized_surface_emits_the_authored_group_word() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let loop_expr = threaded_loop(&mut interner, radix_hir::HirFilumMode::Group);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(
        &loop_expr,
        &FxHashMap::default(),
        &LocalizedSurface,
        &mut writer,
    );
    let emitted = writer.finish();
    assert!(emitted.contains("luồng group"), "{emitted:?}");
    assert!(!emitted.contains("luồng lane"), "{emitted:?}");
}

#[test]
fn reduction_thread_clause_emits_ordered_as_a_literal() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let codegen = FaberCodegen::new(&types, &interner);
    for (directive, expected) in [
        (
            Some(radix_hir::HirFilumDirective::Ordered),
            " luồng ordered",
        ),
        (Some(radix_hir::HirFilumDirective::Lane), " luồng lane"),
        (None, ""),
    ] {
        let mut writer = CodeWriter::new();
        codegen.write_reduction_thread_clause(directive, &LocalizedSurface, &mut writer);
        assert_eq!(writer.finish(), expected);
    }
}
