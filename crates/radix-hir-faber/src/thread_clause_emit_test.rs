//! The `thread lane` directive re-emits the literal `lane` word.
//!
//! The directive binds no name, so nothing authored survives in HIR to emit:
//! the re-emitter writes the localized `filum` keyword followed by the
//! literal `lane`. Taking the second word from the keyword table would
//! localize it (vi `làn`) and the parser, which claims the bare `lane` only
//! in this slot, would refuse the re-emitted source.

use super::*;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirIteraMode, HirLiteral,
};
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

fn threaded_loop(interner: &mut Interner) -> HirExpression {
    let binding_name = interner.intern("i");
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Itera {
            mode: HirIteraMode::Ab,
            coordinates: Vec::new(),
            filum: Some(1),
            binding: DefId(2),
            binding_name,
            binding_ty: None,
            iter: Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                ty: None,
                span: Span::default(),
            }),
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
    let loop_expr = threaded_loop(&mut interner);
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
