//! Source-surface recovery for authored zero-start loop-head range words.

use super::*;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirIteraMode, HirLiteral,
    HirRangeKind, HirReductionOp,
};
use radix_lexer::{Interner, Span, Symbol, TokenKind};
use radix_types::TypeTable;

struct EnglishSurface;

impl KeywordSurface for EnglishSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Itera => "for",
            TokenKind::Sit => "let",
            TokenKind::Varia => "mut",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, key: &'static str) -> &str {
        match key {
            "ante" => "exclusive",
            "usque" => "inclusive",
            "ab" => "range",
            "per" => "step",
            "sit" => "let",
            "varia" => "mut",
            other => other,
        }
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &str {
        "type"
    }
}

fn range(id: u32, inclusive: bool, name: DefId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Intervallum {
            start: Box::new(HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: None,
                span: Span::default(),
            }),
            end: Box::new(HirExpression {
                id: HirId(id + 2),
                kind: HirExpressionKind::Path(name),
                ty: None,
                span: Span::default(),
            }),
            step: None,
            kind: if inclusive {
                HirRangeKind::Inclusive
            } else {
                HirRangeKind::Exclusive
            },
        },
        ty: None,
        span: Span::default(),
    }
}

fn loop_expr(id: u32, source: HirExpression, name: Symbol) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Itera {
            mode: HirIteraMode::Ab,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(2),
            binding_name: name,
            binding_ty: None,
            iter: Box::new(source),
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    }
}

fn emit(inclusive: bool, implied: bool) -> String {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let i = interner.intern("i");
    let source = range(10, inclusive, DefId(1));
    let expr = loop_expr(20, source, i);
    let mut names = FxHashMap::default();
    names.insert(DefId(1), n);
    let mut codegen = FaberCodegen::new(&types, &interner);
    if implied {
        codegen.implied_range_starts.insert(HirId(10));
    }
    let mut writer = CodeWriter::new();
    codegen.write_expr(&expr, &names, &EnglishSurface, &mut writer);
    writer.finish()
}

#[test]
fn implied_range_reduction_keeps_its_word() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let k = interner.intern("k");
    let source = range(10, true, DefId(1));
    let expr = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source),
            coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((DefId(2), k)),
            body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
            identity: None,
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let mut names = FxHashMap::default();
    names.insert(DefId(1), n);
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen.implied_range_starts.insert(HirId(10));
    let mut writer = CodeWriter::new();
    codegen.write_expr(&expr, &names, &EnglishSurface, &mut writer);
    let sugar = writer.finish();
    assert!(sugar.contains("inclusive n let k {"), "{sugar:?}");
    assert!(!sugar.contains(" ex "), "{sugar:?}");
    assert!(!sugar.contains("range 0"), "{sugar:?}");
}

#[test]
fn bodyless_implied_range_reduction_keeps_its_word() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let source = range(10, false, DefId(1));
    let expr = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source),
            coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            body: None,
            identity: None,
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let names = FxHashMap::from_iter([(DefId(1), n)]);
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen.implied_range_starts.insert(HirId(10));
    let mut writer = CodeWriter::new();
    codegen.write_expr(&expr, &names, &EnglishSurface, &mut writer);
    let emitted = writer.finish();
    assert!(emitted.contains("exclusive n"), "{emitted:?}");
    assert!(!emitted.contains(" ex "), "{emitted:?}");
    assert!(!emitted.contains(" let "), "{emitted:?}");
}

#[test]
fn implied_range_loop_keeps_its_word_and_explicit_range_keeps_its_glyph() {
    let sugar = emit(false, true);
    assert!(sugar.starts_with("for exclusive n let i {"), "{sugar:?}");

    let long = emit(false, false);
    assert!(long.starts_with("for range 0 ‥ n let i {"), "{long:?}");
}
