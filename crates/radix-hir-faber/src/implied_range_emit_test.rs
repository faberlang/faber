//! Source-surface recovery for authored zero-start loop-head range words.

use super::*;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLiteral, HirRangeKind,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol, TokenKind};
use radix_types::TypeTable;

struct EnglishSurface;

impl KeywordSurface for EnglishSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Itera => "for",
            TokenKind::Ex => "from",
            TokenKind::Apud => "at",
            TokenKind::Sit => "let",
            TokenKind::Varia => "mut",
            TokenKind::Si => "if",
            TokenKind::Vel => "coalesce",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let key = id.canonical_key();
        match key {
            "ante" => "exclusive",
            "descendens" => "desc",
            "usque" => "inclusive",
            "ab" => "range",
            "retro" => "reverse",
            "per" => "step",
            "sit" => "let",
            "varia" => "mut",
            "filum" => "thread",
            "donec" => "until",
            "dum" => "while",
            "cum" => "with",
            other => other,
        }
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &str {
        "type"
    }
}

fn range(id: u32, inclusive: bool, name: DefId, implied_start: bool) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Range {
            descending: false,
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
            step_fact: radix_hir::HirRangeStepFact::Absent,
            implied_start,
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
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(2),
            binding_name: name,
            binding_ty: None,
            iter: Box::new(source),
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

fn emit(inclusive: bool, implied: bool) -> String {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let i = interner.intern("i");
    let source = range(10, inclusive, DefId(1), implied);
    let expr = loop_expr(20, source, i);
    let mut names = FxHashMap::default();
    names.insert(DefId(1), n);
    let codegen = FaberCodegen::new(&types, &interner);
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
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates,
            filum: Some(radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                domain: lane_domain,
            }),
            binding: DefId(id + 1),
            binding_name,
            binding_ty: None,
            iter: Box::new(source),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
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
        range(40, false, DefId(1), false),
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
        range(10, false, DefId(1), false),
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
fn same_lane_rank2_first_clause_still_emits_one_comma_head() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let grid = interner.intern("grid");
    let cols = interner.intern("cols");
    let r = interner.intern("r");
    let c = interner.intern("c");
    let j = interner.intern("j");
    let cell = interner.intern("cell");
    let col = interner.intern("col");
    let inner = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::For {
            mode: radix_hir::HirForMode::From,
            coordinates: vec![(DefId(6), j)],
            filum: Some(radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                domain: 5,
            }),
            binding: DefId(7),
            binding_name: col,
            binding_ty: None,
            iter: Box::new(HirExpression {
                id: HirId(21),
                kind: HirExpressionKind::Path(DefId(2)),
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
    };
    let outer = HirExpression {
        id: HirId(22),
        kind: HirExpressionKind::For {
            mode: radix_hir::HirForMode::From,
            coordinates: vec![(DefId(3), r), (DefId(4), c)],
            filum: Some(radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                domain: 5,
            }),
            binding: DefId(5),
            binding_name: cell,
            binding_ty: None,
            iter: Box::new(HirExpression {
                id: HirId(23),
                kind: HirExpressionKind::Path(DefId(1)),
                ty: None,
                span: Span::default(),
            }),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(24),
                    kind: HirStatementKind::Expr(inner),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            ),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let names = FxHashMap::from_iter([(DefId(1), grid), (DefId(2), cols)]);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(&outer, &names, &EnglishSurface, &mut writer);
    let emitted = writer.finish();

    assert!(
        emitted.starts_with("for from grid, from cols at [r, c, j] thread lane let cell, col {"),
        "{emitted:?}"
    );
    assert_eq!(emitted.matches("for ").count(), 1, "{emitted:?}");
    assert_eq!(emitted.matches("thread ").count(), 1, "{emitted:?}");
}

#[test]
fn implied_range_reduction_keeps_its_word() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let k = interner.intern("k");
    let source = range(10, true, DefId(1), true);
    let expr = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((DefId(2), k)),
            filter: None,
            body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: None,
        span: Span::default(),
    };
    let mut names = FxHashMap::default();
    names.insert(DefId(1), n);
    let codegen = FaberCodegen::new(&types, &interner);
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
    let source = range(10, false, DefId(1), true);
    let expr = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: None,
        span: Span::default(),
    };
    let names = FxHashMap::from_iter([(DefId(1), n)]);
    let codegen = FaberCodegen::new(&types, &interner);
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

#[test]
fn explicit_zero_range_reduction_keeps_its_bounds() {
    for (inclusive, body) in [(false, false), (true, true)] {
        let types = TypeTable::new();
        let mut interner = Interner::new();
        let n = interner.intern("n");
        let k = interner.intern("k");
        let expr = HirExpression {
            id: HirId(30),
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(range(10, inclusive, DefId(1), false)),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: body.then_some((DefId(2), k)),
                filter: None,
                body: body.then(|| HirBlock::simple(Vec::new(), None, Span::default())),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            ty: None,
            span: Span::default(),
        };
        let names = FxHashMap::from_iter([(DefId(1), n)]);
        let codegen = FaberCodegen::new(&types, &interner);
        let mut writer = CodeWriter::new();
        codegen.write_expr(&expr, &names, &EnglishSurface, &mut writer);
        let emitted = writer.finish();
        let expected = if inclusive {
            "from 0 … n"
        } else {
            "from 0 ‥ n"
        };
        assert!(emitted.contains(expected), "{emitted:?}");
        assert!(!emitted.contains("exclusive n"), "{emitted:?}");
        assert!(!emitted.contains("inclusive n"), "{emitted:?}");
    }
}

#[test]
fn range_coord_witness_emits_at_clause_and_omits_synthesized_local() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let x = interner.intern("x");
    let i = interner.intern("i");
    let source = range(10, false, DefId(1), false);
    let synth_local = HirStatement {
        id: HirId(40),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(3),
            name: i,
            ty: None,
            init: Some(HirExpression {
                id: HirId(41),
                kind: HirExpressionKind::Path(DefId(2)),
                ty: None,
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(2),
            binding_name: x,
            binding_ty: None,
            iter: Box::new(source),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![synth_local], None, Span::default()),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let names = FxHashMap::from_iter([(DefId(1), n), (DefId(2), x), (DefId(3), i)]);
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen.presentation.loops.range_coordinates.insert(
        HirId(20),
        radix_hir::HirRangeCoordinate {
            expr: HirId(20),
            stmt_id: HirId(40),
            local: DefId(3),
            name: i,
        },
    );
    let mut writer = CodeWriter::new();
    codegen.write_expr(&expr, &names, &EnglishSurface, &mut writer);
    let emitted = writer.finish();
    assert!(
        emitted.starts_with("for range 0 ‥ n at [i] let x {"),
        "{emitted:?}"
    );
    assert!(
        !emitted.contains("←"),
        "synthesized coordinate local must not be emitted: {emitted:?}"
    );
}

#[test]
fn same_lane_range_coord_comma_head_emits_combined_at_and_omits_locals() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let m = interner.intern("m");
    let r = interner.intern("r");
    let c = interner.intern("c");
    let i = interner.intern("i");
    let j = interner.intern("j");
    let inner_local = HirStatement {
        id: HirId(50),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(5),
            name: j,
            ty: None,
            init: Some(HirExpression {
                id: HirId(51),
                kind: HirExpressionKind::Path(DefId(4)),
                ty: None,
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    };
    let inner = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: Some(radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                domain: 7,
            }),
            binding: DefId(4),
            binding_name: c,
            binding_ty: None,
            iter: Box::new(range(10, false, DefId(2), false)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![inner_local], None, Span::default()),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let outer_local = HirStatement {
        id: HirId(60),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(6),
            name: i,
            ty: None,
            init: Some(HirExpression {
                id: HirId(61),
                kind: HirExpressionKind::Path(DefId(3)),
                ty: None,
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    };
    let outer = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: Some(radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                domain: 7,
            }),
            binding: DefId(3),
            binding_name: r,
            binding_ty: None,
            iter: Box::new(range(70, false, DefId(1), false)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(
                vec![
                    outer_local,
                    HirStatement {
                        id: HirId(31),
                        kind: HirStatementKind::Expr(inner),
                        span: Span::default(),
                    },
                ],
                None,
                Span::default(),
            ),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let names = FxHashMap::from_iter([
        (DefId(1), n),
        (DefId(2), m),
        (DefId(3), r),
        (DefId(4), c),
        (DefId(5), j),
        (DefId(6), i),
    ]);
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen.presentation.loops.range_coordinates.insert(
        HirId(30),
        radix_hir::HirRangeCoordinate {
            expr: HirId(30),
            stmt_id: HirId(60),
            local: DefId(6),
            name: i,
        },
    );
    codegen.presentation.loops.range_coordinates.insert(
        HirId(20),
        radix_hir::HirRangeCoordinate {
            expr: HirId(20),
            stmt_id: HirId(50),
            local: DefId(5),
            name: j,
        },
    );
    let mut writer = CodeWriter::new();
    codegen.write_expr(&outer, &names, &EnglishSurface, &mut writer);
    let emitted = writer.finish();
    assert!(
        emitted.starts_with("for range 0 ‥ n, range 0 ‥ m at [i, j] thread lane let r, c {"),
        "{emitted:?}"
    );
    assert_eq!(emitted.matches("for ").count(), 1, "{emitted:?}");
    assert!(
        !emitted.contains("←"),
        "synthesized coordinate locals must not be emitted: {emitted:?}"
    );
}

#[test]
fn implied_range_groups_bounds_for_the_head_grammar() {
    use radix_hir::HirBinOp;
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let i = interner.intern("i");
    let names = FxHashMap::from_iter([(DefId(1), n)]);
    let binary = |op| HirExpression {
        id: HirId(60),
        kind: HirExpressionKind::Binary(
            op,
            Box::new(HirExpression {
                id: HirId(61),
                kind: HirExpressionKind::Path(DefId(1)),
                ty: None,
                span: Span::default(),
            }),
            Box::new(HirExpression {
                id: HirId(62),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: None,
                span: Span::default(),
            }),
        ),
        ty: None,
        span: Span::default(),
    };
    let with_bounds = |op| {
        let mut source = range(10, false, DefId(1), true);
        if let HirExpressionKind::Range { end, step, .. } = &mut source.kind {
            *end = Box::new(binary(op));
            *step = Some(Box::new(binary(op)));
        }
        source
    };
    let codegen = FaberCodegen::new(&types, &interner);
    let render = |expr: &HirExpression| {
        let mut writer = CodeWriter::new();
        codegen.write_expr(expr, &names, &EnglishSurface, &mut writer);
        writer.finish()
    };
    let loop_code = render(&loop_expr(20, with_bounds(HirBinOp::Shl), i));
    assert!(
        loop_code.contains("exclusive (n ⇐ 1) step (n ⇐ 1)"),
        "{loop_code}"
    );
    let source = with_bounds(HirBinOp::Add);
    let reduction = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: None,
        span: Span::default(),
    };
    let reduction_code = render(&reduction);
    assert!(
        reduction_code.contains("exclusive (n + 1) step (n + 1)"),
        "{reduction_code}"
    );
    let mut coalescing_reduction = reduction.clone();
    if let HirExpressionKind::Reduction { source, .. } = &mut coalescing_reduction.kind {
        *source = Box::new(with_bounds(HirBinOp::Coalesce));
    }
    let coalescing_code = render(&coalescing_reduction);
    assert!(
        coalescing_code.contains("exclusive (n ⁇ 1) step (n ⁇ 1)"),
        "{coalescing_code}"
    );
    let additive_loop = render(&loop_expr(21, with_bounds(HirBinOp::Add), i));
    assert!(
        additive_loop.contains("exclusive n + 1 step n + 1"),
        "{additive_loop}"
    );
}

#[test]
fn unbounded_loops_preserve_shorthand_and_explicit_start_forms() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let i = interner.intern("i");
    let names = FxHashMap::default();
    let codegen = FaberCodegen::new(&types, &interner);
    let render = |expr: &HirExpression| {
        let mut writer = CodeWriter::new();
        codegen.write_expr(expr, &names, &EnglishSurface, &mut writer);
        writer.finish()
    };
    let lit_int = |id: u32, value: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span: Span::default(),
    };

    let make_unbounded = |implied_start: bool, start: u64, descending: bool, step: Option<u64>| {
        let end = if descending {
            HirExpression {
                id: HirId(40),
                kind: HirExpressionKind::Unary(
                    radix_hir::HirUnOp::Neg,
                    Box::new(HirExpression {
                        id: HirId(41),
                        kind: HirExpressionKind::Literal(HirLiteral::Infinity),
                        ty: None,
                        span: Span::default(),
                    }),
                ),
                ty: None,
                span: Span::default(),
            }
        } else {
            HirExpression {
                id: HirId(40),
                kind: HirExpressionKind::Literal(HirLiteral::Infinity),
                ty: None,
                span: Span::default(),
            }
        };
        HirExpression {
            id: HirId(42),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(lit_int(43, start)),
                end: Box::new(end),
                step: step.map(|s| Box::new(lit_int(44, s))),
                step_fact: radix_hir::HirRangeStepFact::Unknown,
                implied_start,
                kind: HirRangeKind::Exclusive,
            },
            ty: None,
            span: Span::default(),
        }
    };

    let shorthand = render(&loop_expr(50, make_unbounded(true, 0, false, None), i));
    assert!(shorthand.contains("for ∞ let i {"), "{shorthand}");

    let stepped = render(&loop_expr(51, make_unbounded(true, 0, false, Some(2)), i));
    assert!(stepped.contains("for ∞ step 2 let i {"), "{stepped}");

    let explicit_up = render(&loop_expr(52, make_unbounded(false, 5, false, None), i));
    assert!(
        explicit_up.contains("for range 5 ‥ ∞ let i {"),
        "{explicit_up}"
    );

    let explicit_down = render(&loop_expr(53, make_unbounded(false, 10, true, Some(3)), i));
    assert!(
        explicit_down.contains("for range 10 ‥ -∞ step 3 let i {"),
        "{explicit_down}"
    );
}

#[test]
fn for_until_and_filter_guards_preserve_head_order() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let xs = interner.intern("xs");
    let ys = interner.intern("ys");
    let x = interner.intern("x");
    let y = interner.intern("y");
    let done = interner.intern("done");
    let ok = interner.intern("ok");

    let mut names = FxHashMap::default();
    names.insert(DefId(1), xs);
    names.insert(DefId(2), ys);
    names.insert(DefId(3), x);
    names.insert(DefId(4), y);
    names.insert(DefId(5), done);
    names.insert(DefId(6), ok);

    let path = |id: u32, def: DefId| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def),
        ty: None,
        span: Span::default(),
    };
    let codegen = FaberCodegen::new(&types, &interner);
    let render = |expr: &HirExpression| {
        let mut writer = CodeWriter::new();
        codegen.write_expr(expr, &names, &EnglishSurface, &mut writer);
        writer.finish()
    };

    let single = HirExpression {
        id: HirId(100),
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(3),
            binding_name: x,
            binding_ty: None,
            iter: Box::new(path(101, DefId(1))),
            guard_prelude_len: 0,
            guard: Some(radix_hir::HirLoopGuard {
                polarity: radix_hir::HirLoopGuardPolarity::Until,
                cond: Box::new(path(102, DefId(5))),
            }),
            filter: Some(Box::new(path(103, DefId(6)))),
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let rendered_single = render(&single);
    assert!(
        rendered_single.starts_with("for from xs let x until done if ok {"),
        "single-clause loop must preserve `until` before `if`: {rendered_single}"
    );

    let single_while = HirExpression {
        id: HirId(105),
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(3),
            binding_name: x,
            binding_ty: None,
            iter: Box::new(path(106, DefId(1))),
            guard_prelude_len: 0,
            guard: Some(radix_hir::HirLoopGuard {
                polarity: radix_hir::HirLoopGuardPolarity::While,
                cond: Box::new(path(107, DefId(5))),
            }),
            filter: Some(Box::new(path(108, DefId(6)))),
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let rendered_single_while = render(&single_while);
    assert!(
        rendered_single_while.starts_with("for from xs let x while done if ok {"),
        "single-clause loop must preserve `while` verbatim before `if`: {rendered_single_while}"
    );

    let lockstep = HirExpression {
        id: HirId(110),
        kind: HirExpressionKind::ForLockstep {
            sources: vec![path(111, DefId(1)), path(112, DefId(2))],
            coordinates: Vec::new(),
            bindings: vec![(DefId(3), x), (DefId(4), y)],
            guard_prelude_len: 0,
            guard: Some(radix_hir::HirLoopGuard {
                polarity: radix_hir::HirLoopGuardPolarity::Until,
                cond: Box::new(path(113, DefId(5))),
            }),
            filter: Some(Box::new(path(114, DefId(6)))),
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
            thread: None,
        },
        ty: None,
        span: Span::default(),
    };
    let rendered_lockstep = render(&lockstep);
    assert!(
        rendered_lockstep.starts_with("for from xs with ys let x with y until done if ok {"),
        "lockstep loop must preserve `until` before `if`: {rendered_lockstep}"
    );

    let lockstep_while = HirExpression {
        id: HirId(115),
        kind: HirExpressionKind::ForLockstep {
            sources: vec![path(116, DefId(1)), path(117, DefId(2))],
            coordinates: Vec::new(),
            bindings: vec![(DefId(3), x), (DefId(4), y)],
            guard_prelude_len: 0,
            guard: Some(radix_hir::HirLoopGuard {
                polarity: radix_hir::HirLoopGuardPolarity::While,
                cond: Box::new(path(118, DefId(5))),
            }),
            filter: Some(Box::new(path(119, DefId(6)))),
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
            thread: None,
        },
        ty: None,
        span: Span::default(),
    };
    let rendered_lockstep_while = render(&lockstep_while);
    assert!(
        rendered_lockstep_while.starts_with("for from xs with ys let x with y while done if ok {"),
        "lockstep loop must preserve `while` verbatim before `if`: {rendered_lockstep_while}"
    );
}

#[test]
fn mixed_lane_head_with_distinct_domains_stays_nested() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let mut outer = nested_threaded_loops(4, &mut interner, false);
    let HirExpressionKind::For { body, .. } = &mut outer.kind else {
        panic!("outer loop")
    };
    let HirStatementKind::Expr(inner) = &mut body.statements[0].kind else {
        panic!("nested loop")
    };
    let HirExpressionKind::For {
        iter,
        filum,
        binding,
        binding_name,
        body,
        ..
    } = &inner.kind
    else {
        panic!("inner loop")
    };
    inner.kind = HirExpressionKind::ForLockstep {
        sources: vec![(**iter).clone(), range(50, false, DefId(1), false)],
        coordinates: Vec::new(),
        bindings: vec![(*binding, *binding_name), (DefId(7), interner.intern("k"))],
        guard_prelude_len: 0,
        guard: None,
        filter: None,
        body: body.clone(),
        mutable: false,
        thread: *filum,
    };
    let names = FxHashMap::from_iter([(DefId(1), n)]);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(&outer, &names, &EnglishSurface, &mut writer);
    let emitted = writer.finish();
    assert_eq!(emitted.matches("thread lane").count(), 2, "{emitted}");
    assert_eq!(emitted.matches("for range").count(), 2, "{emitted}");
    assert!(!emitted.contains(", range"), "{emitted}");
}

#[test]
fn explicit_range_shift_bounds_roundtrip_through_pipeline() {
    struct Surface<'a>(radix_semantic::locale::KeywordSurface<'a>);
    impl KeywordSurface for Surface<'_> {
        fn keyword(&self, kind: TokenKind) -> &str {
            self.0.keyword(kind)
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            self.0.contextual_keyword(id)
        }
        fn type_surface(&self, kind: TypeBindingKind) -> &str {
            self.0.type_surface(kind)
        }
        fn intrinsic_surface(&self, key: &str) -> Option<String> {
            self.0.intrinsic_surface(key).map(str::to_owned)
        }
    }
    let source = "fn walk(signed a, signed b, signed s) { for range (a ⇐ 1) ‥ (b ⇐ 1) step (s ⇐ 1) let i { print i } for range (a ⇐ 1) ‥ (b ⇐ 1) with exclusive (b ⇐ 1) let i with j { print i, j } }\nmain { walk(1, 2, 1) }";
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let parse = |source: &str| {
        radix_parser::parse(radix_lexer::lex_with_locale_pack(
            source,
            config.locale_pack.as_ref().unwrap(),
        ))
    };
    let mut parsed = parse(source);
    assert!(parsed.success(), "{:?}", parsed.errors);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = Surface(radix_semantic::locale::KeywordSurface::locale(
        config.locale_pack.as_ref().unwrap(),
    ));
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(
        emitted.contains("range (a ⇐ 1) ‥ (b ⇐ 1) with exclusive (b ⇐ 1)"),
        "{emitted}"
    );
    assert!(
        emitted.contains("range (a ⇐ 1) ‥ (b ⇐ 1) step (s ⇐ 1)"),
        "{emitted}"
    );
    let mut reparsed = parse(&emitted);
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
    let reanalysis = radix_semantic::analyze(
        &reparsed.program.take().unwrap(),
        &config,
        &mut reparsed.interner,
    );
    assert!(
        reanalysis.success(),
        "{:?}\n{emitted}",
        reanalysis.diagnostics
    );
}

/// A dynamic collection/range head of either order checks and re-emits with
/// the authored implied bound, and the emitted source checks again.
#[test]
fn dynamic_mixed_lockstep_heads_roundtrip_through_the_pipeline() {
    for head in [
        "from xs with exclusive n",
        "exclusive n with xs",
        "from xs with exclusive n with inclusive m",
    ] {
        let binders = if head.matches(" with ").count() == 2 {
            "x with i with j"
        } else {
            "x with i"
        };
        let source = format!(
            "fn walk(list<signed> xs, signed n, signed m) {{ for {head} let {binders} {{ print x, i }} }}\nmain {{ walk([1, 2], 2, 1) }}"
        );
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .unwrap();
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let parse = |source: &str| {
            radix_parser::parse(radix_lexer::lex_with_locale_pack(
                source,
                config.locale_pack.as_ref().unwrap(),
            ))
        };
        let mut parsed = parse(&source);
        assert!(parsed.success(), "{:?}", parsed.errors);
        let analysis = radix_semantic::analyze(
            &parsed.program.take().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(analysis.success(), "{head}: {:?}", analysis.diagnostics);
        let surface = Surface(radix_semantic::locale::KeywordSurface::locale(
            config.locale_pack.as_ref().unwrap(),
        ));
        let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .unwrap()
            .code;
        assert!(
            emitted.contains(&format!("for {head} let {binders}")),
            "{head}: {emitted}"
        );
        let mut reparsed = parse(&emitted);
        assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
        let reanalysis = radix_semantic::analyze(
            &reparsed.program.take().unwrap(),
            &config,
            &mut reparsed.interner,
        );
        assert!(
            reanalysis.success(),
            "{head}: {:?}\n{emitted}",
            reanalysis.diagnostics
        );
    }
}

struct Surface<'a>(radix_semantic::locale::KeywordSurface<'a>);

impl KeywordSurface for Surface<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        self.0.keyword(kind)
    }
    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        self.0.contextual_keyword(id)
    }
    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        self.0.type_surface(kind)
    }
    fn intrinsic_surface(&self, key: &str) -> Option<String> {
        self.0.intrinsic_surface(key).map(str::to_owned)
    }
}

#[test]
fn implied_range_emit_countdown_in_both_locales() {
    struct Latin;
    impl KeywordSurface for Latin {
        fn keyword(&self, kind: TokenKind) -> &str {
            match kind {
                TokenKind::Itera => "itera",
                TokenKind::Sit => "sit",
                _ => "keyword",
            }
        }
        fn type_surface(&self, _: TypeBindingKind) -> &str {
            "signatus"
        }
    }
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("n");
    let i = interner.intern("i");
    let mut source = range(10, false, DefId(1), false);
    let HirExpressionKind::Range { descending, .. } = &mut source.kind else {
        unreachable!()
    };
    *descending = true;
    let loop_node = loop_expr(20, source, i);
    let names = FxHashMap::from_iter([(DefId(1), n)]);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut en = CodeWriter::new();
    codegen.write_expr(&loop_node, &names, &EnglishSurface, &mut en);
    let en = en.finish();
    assert!(en.contains("reverse 0 ‥ n"), "{en}");
    let mut la = CodeWriter::new();
    codegen.write_expr(&loop_node, &names, &Latin, &mut la);
    let la = la.finish();
    assert!(la.contains("retro 0 ‥ n"), "{la}");
}

#[test]
fn implied_range_emit_countdown_named_bound_roundtrips() {
    for (locale, source, head) in [
        (
            "en",
            "main { let signed reverse ← 5 for reverse 0 ‥ reverse let i { } let signed x ← (reduce via sum reverse 0 ‥ reverse) }",
            "reverse 0 ‥ reverse",
        ),
        (
            "la",
            "incipit { sit signatus retro ← 5 itera retro 0 ‥ retro sit i { } sit signatus x ← (reducta via summa retro 0 ‥ retro) }",
            "retro 0 ‥ retro",
        ),
    ] {
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let parse = |source: &str| {
            radix_parser::parse(radix_lexer::lex_with_locale_pack(
                source,
                config.locale_pack.as_ref().unwrap(),
            ))
        };
        let mut parsed = parse(source);
        assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
        let analysis = radix_semantic::analyze(
            &parsed.program.take().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(analysis.success(), "{locale}: {:?}", analysis.diagnostics);
        let surface = Surface(radix_semantic::locale::KeywordSurface::locale(
            config.locale_pack.as_ref().unwrap(),
        ));
        let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .unwrap()
            .code;
        assert_eq!(emitted.matches(head).count(), 2, "{locale}: {emitted}");
        let mut reparsed = parse(&emitted);
        assert!(
            reparsed.success(),
            "{locale}: {:?}\n{emitted}",
            reparsed.errors
        );
        let reanalysis = radix_semantic::analyze(
            &reparsed.program.take().unwrap(),
            &config,
            &mut reparsed.interner,
        );
        assert!(
            reanalysis.success(),
            "{locale}: {:?}\n{emitted}",
            reanalysis.diagnostics
        );
    }
}
