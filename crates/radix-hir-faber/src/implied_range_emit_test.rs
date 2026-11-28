//! Source-surface recovery for authored zero-start loop-head range words.

use super::*;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirIteraMode, HirLiteral,
    HirRangeKind, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol, TokenKind};
use radix_types::TypeTable;

struct EnglishSurface;

impl KeywordSurface for EnglishSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Itera => "for",
            TokenKind::Apud => "at",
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
            "filum" => "thread",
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

fn threaded_loop_expr(
    id: u32,
    source: HirExpression,
    coordinates: Vec<(DefId, Symbol)>,
    binding_name: Symbol,
    lane_domain: u32,
    body: HirBlock,
) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Itera {
            mode: HirIteraMode::Ab,
            coordinates,
            filum: Some(lane_domain),
            binding: DefId(id + 1),
            binding_name,
            binding_ty: None,
            iter: Box::new(source),
            body,
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    }
}

fn nested_threaded_loops(
    inner_lane_domain: u32,
    interner: &mut Interner,
    with_coordinates: bool,
) -> HirExpression {
    let i = interner.intern("i");
    let j = interner.intern("j");
    let inner = threaded_loop_expr(
        30,
        range(40, false, DefId(1)),
        if with_coordinates {
            vec![(DefId(5), j)]
        } else {
            Vec::new()
        },
        j,
        inner_lane_domain,
        HirBlock::simple(Vec::new(), None, Span::default()),
    );
    let outer_body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(31),
            kind: HirStatementKind::Expr(inner),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let outer = threaded_loop_expr(
        20,
        range(10, false, DefId(1)),
        if with_coordinates {
            vec![(DefId(4), i)]
        } else {
            Vec::new()
        },
        i,
        3,
        outer_body,
    );
    outer
}

fn emit_nested_threaded_loops(inner_lane_domain: u32) -> String {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let expr = nested_threaded_loops(inner_lane_domain, &mut interner, false);
    let mut names = FxHashMap::default();
    names.insert(DefId(1), n);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(&expr, &names, &EnglishSurface, &mut writer);
    writer.finish()
}

#[test]
fn same_lane_range_nest_emits_one_comma_head() {
    let emitted = emit_nested_threaded_loops(3);
    assert!(
        emitted.starts_with("for range 0 ‥ n, range 0 ‥ n thread lane let i, j {"),
        "{emitted:?}"
    );
    assert_eq!(emitted.matches("for ").count(), 1, "{emitted:?}");
    assert_eq!(emitted.matches("thread ").count(), 1, "{emitted:?}");
}

#[test]
fn same_lane_coordinate_groups_emit_one_apud_list() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let expr = nested_threaded_loops(3, &mut interner, true);
    let names = FxHashMap::from_iter([(DefId(1), n)]);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(&expr, &names, &EnglishSurface, &mut writer);
    let emitted = writer.finish();

    assert!(
        emitted.starts_with("for range 0 ‥ n, range 0 ‥ n at [i, j] thread lane let i, j {"),
        "{emitted:?}"
    );
    assert_eq!(emitted.matches("for ").count(), 1, "{emitted:?}");
    assert_eq!(emitted.matches("thread ").count(), 1, "{emitted:?}");
}

#[test]
fn distinct_lane_ids_keep_hand_written_thread_loops_nested() {
    let emitted = emit_nested_threaded_loops(4);
    assert_eq!(emitted.matches("for ").count(), 2, "{emitted:?}");
    assert_eq!(emitted.matches("thread lane").count(), 2, "{emitted:?}");
    assert!(!emitted.contains(", range"), "{emitted:?}");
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
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: false,
            binding: Some((DefId(2), k)),
            filter: None,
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
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: false,
            binding: None,
            filter: None,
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

    let inclusive_sugar = emit(true, true);
    assert!(
        inclusive_sugar.starts_with("for inclusive n let i {"),
        "{inclusive_sugar:?}"
    );
    let inclusive_long = emit(true, false);
    assert!(
        inclusive_long.starts_with("for range 0 … n let i {"),
        "{inclusive_long:?}"
    );
}
