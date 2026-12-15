//! Faber re-emitter tests for carried-state reductions (`CarriedReduce`, `ReduceNext`, `ReduceStop`).

use super::*;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLiteral,
    HirRangeKind, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, TokenKind};
use radix_types::TypeTable;

struct EnglishSurface;

impl KeywordSurface for EnglishSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Via => "via",
            TokenKind::Ex => "from",
            TokenKind::De => "ref",
            TokenKind::Et => "and",
            TokenKind::Apud => "at",
            TokenKind::Ut => "as",
            TokenKind::Sit => "let",
            TokenKind::Varia => "mut",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let key = id.canonical_key();
        match key {
            "reducta" => "reduce",
            "omnia" => "all",
            "cum" => "with",
            "fer" => "carry",
            "siste" => "stop",
            "redde" => "return",
            "si" => "if",
            "ergo" => "then",
            "secus" => "else",
            "sit" => "let",
            "varia" => "mut",
            "ab" => "range",
            "ante" => "exclusive",
            "usque" => "inclusive",
            "per" => "step",
            other => other,
        }
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "type"
    }
}

struct LatinSurface;

impl KeywordSurface for LatinSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Via => "via",
            TokenKind::Ex => "ex",
            TokenKind::De => "de",
            TokenKind::Et => "et",
            TokenKind::Apud => "apud",
            TokenKind::Ut => "ut",
            TokenKind::Sit => "sit",
            TokenKind::Varia => "varia",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &'static str {
        id.canonical_key()
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "typus"
    }
}

fn path_expr(id: u32, def: DefId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def),
        ty: None,
        span: Span::default(),
    }
}

fn int_expr(id: u32, value: u64) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span: Span::default(),
    }
}

fn stop_then_next_body(cond_def: DefId, next_def: DefId) -> HirBlock {
    let stop_branch = HirBlock::simple(
        vec![HirStatement {
            id: HirId(101),
            kind: HirStatementKind::ReduceStop,
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let if_stop = HirStatement {
        id: HirId(102),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(103),
            kind: HirExpressionKind::If {
                cond: Box::new(HirExpression {
                    id: HirId(104),
                    kind: HirExpressionKind::Binary(
                        HirBinOp::Lt,
                        Box::new(path_expr(105, cond_def)),
                        Box::new(int_expr(106, 0)),
                    ),
                    ty: None,
                    span: Span::default(),
                }),
                then_block: stop_branch,
                then_catch: None,
                else_block: None,
            },
            ty: None,
            span: Span::default(),
        }),
        span: Span::default(),
    };
    let next_stmt = HirStatement {
        id: HirId(107),
        kind: HirStatementKind::ReduceNext(path_expr(108, next_def)),
        span: Span::default(),
    };
    HirBlock::simple(vec![if_stop, next_stmt], None, Span::default())
}

#[test]
fn lockstep_and_comma_nest_with_at_and_stop_emit_en_and_la() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let xs = interner.intern("xs");
    let ys = interner.intern("ys");
    let zs = interner.intern("zs");
    let i = interner.intern("i");
    let j = interner.intern("j");
    let ctx = interner.intern("ctx");
    let x = interner.intern("x");
    let hole = interner.intern("__itera_element_0");
    let z = interner.intern("z");

    let inner = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: vec![(DefId(6), j)],
            filum: None,
            binding: DefId(9),
            binding_name: z,
            binding_ty: None,
            iter: Box::new(path_expr(21, DefId(3))),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: stop_then_next_body(DefId(9), DefId(10)),
            mutable: false,
        },
        ty: None,
        span: Span::default(),
    };
    let outer = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::ForLockstep {
            sources: vec![path_expr(11, DefId(1)), path_expr(12, DefId(2))],
            coordinates: vec![(DefId(5), i)],
            bindings: vec![(DefId(7), x), (DefId(8), hole)],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(13),
                    kind: HirStatementKind::Expr(inner),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            ),
            mutable: false,
            thread: None,
        },
        ty: None,
        span: Span::default(),
    };
    let carried = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_expr(2, 0)),
            carry: (DefId(10), ctx),
            state_ty: None,
            levels: 2,
            nest: Box::new(outer),
        },
        ty: None,
        span: Span::default(),
    };

    let names = FxHashMap::from_iter([
        (DefId(1), xs),
        (DefId(2), ys),
        (DefId(3), zs),
        (DefId(5), i),
        (DefId(6), j),
        (DefId(7), x),
        (DefId(9), z),
        (DefId(10), ctx),
    ]);
    let codegen = FaberCodegen::new(&types, &interner);

    let mut en_writer = CodeWriter::new();
    codegen.write_expr(&carried, &names, &EnglishSurface, &mut en_writer);
    let en = en_writer.finish();
    assert_eq!(
        en,
        "reduce from xs with ys, from zs at [i, j] carry 0 as ctx let x with ?, z {\n    if z ≺ 0 {\n        stop\n    }\n    return ctx\n}"
    );

    let mut la_writer = CodeWriter::new();
    codegen.write_expr(&carried, &names, &LatinSurface, &mut la_writer);
    let la = la_writer.finish();
    assert_eq!(
        la,
        "reducta ex xs cum ys, ex zs apud [i, j] fer 0 ut ctx sit x cum ?, z {\n    si z ≺ 0 {\n        siste\n    }\n    redde ctx\n}"
    );
}

#[test]
fn name_hole_only_binders_are_omitted_and_implied_range_and_ref_preserve_forms() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let entries = interner.intern("entries");
    let acc = interner.intern("acc");
    let hole = interner.intern("__itera_element_0");
    let k = interner.intern("k");

    let implied_range = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_expr(31, 0)),
            end: Box::new(int_expr(32, 4)),
            step: Some(Box::new(int_expr(33, 2))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: None,
        span: Span::default(),
    };
    let implied_carried = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_expr(41, 0)),
            carry: (DefId(2), acc),
            state_ty: None,
            levels: 1,
            nest: Box::new(HirExpression {
                id: HirId(42),
                kind: HirExpressionKind::For {
                    mode: HirForMode::Range,
                    coordinates: Vec::new(),
                    filum: None,
                    binding: DefId(3),
                    binding_name: hole,
                    binding_ty: None,
                    iter: Box::new(implied_range),
                    guard_prelude_len: 0,
                    guard: None,
                    filter: None,
                    body: HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(43),
                            kind: HirStatementKind::ReduceNext(path_expr(44, DefId(2))),
                            span: Span::default(),
                        }],
                        None,
                        Span::default(),
                    ),
                    mutable: false,
                },
                ty: None,
                span: Span::default(),
            }),
        },
        ty: None,
        span: Span::default(),
    };

    let ref_carried = HirExpression {
        id: HirId(50),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_expr(51, 0)),
            carry: (DefId(2), acc),
            state_ty: None,
            levels: 1,
            nest: Box::new(HirExpression {
                id: HirId(52),
                kind: HirExpressionKind::For {
                    mode: HirForMode::Ref,
                    coordinates: Vec::new(),
                    filum: None,
                    binding: DefId(4),
                    binding_name: k,
                    binding_ty: None,
                    iter: Box::new(path_expr(53, DefId(1))),
                    guard_prelude_len: 0,
                    guard: None,
                    filter: None,
                    body: HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(54),
                            kind: HirStatementKind::ReduceNext(path_expr(55, DefId(2))),
                            span: Span::default(),
                        }],
                        None,
                        Span::default(),
                    ),
                    mutable: false,
                },
                ty: None,
                span: Span::default(),
            }),
        },
        ty: None,
        span: Span::default(),
    };

    let names = FxHashMap::from_iter([(DefId(1), entries), (DefId(2), acc), (DefId(4), k)]);
    let codegen = FaberCodegen::new(&types, &interner);

    let mut w1 = CodeWriter::new();
    codegen.write_expr(&implied_carried, &names, &EnglishSurface, &mut w1);
    assert_eq!(
        w1.finish(),
        "reduce exclusive 4 step 2 carry 0 as acc {\n    return acc\n}"
    );

    let mut w2 = CodeWriter::new();
    codegen.write_expr(&ref_carried, &names, &EnglishSurface, &mut w2);
    assert_eq!(
        w2.finish(),
        "reduce ref entries carry 0 as acc let k {\n    return acc\n}"
    );

    let mut w3 = CodeWriter::new();
    codegen.write_expr(&ref_carried, &names, &LatinSurface, &mut w3);
    assert_eq!(
        w3.finish(),
        "reducta de entries fer 0 ut acc sit k {\n    redde acc\n}"
    );
}

#[test]
fn leading_body_destructure_of_non_loop_subject_stays_in_body() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let xs = interner.intern("xs");
    let ctx = interner.intern("ctx");
    let hole = interner.intern("__itera_element_0");
    let a = interner.intern("a");
    let b = interner.intern("b");

    let destruct_stmt = HirStatement {
        id: HirId(201),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(20),
            name: a,
            ty: None,
            init: Some(path_expr(202, DefId(10))),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    };
    let carried = HirExpression {
        id: HirId(200),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_expr(203, 0)),
            carry: (DefId(10), ctx),
            state_ty: None,
            levels: 1,
            nest: Box::new(HirExpression {
                id: HirId(204),
                kind: HirExpressionKind::For {
                    mode: HirForMode::From,
                    coordinates: Vec::new(),
                    filum: None,
                    binding: DefId(3),
                    binding_name: hole,
                    binding_ty: None,
                    iter: Box::new(path_expr(205, DefId(1))),
                    guard_prelude_len: 0,
                    guard: None,
                    filter: None,
                    body: HirBlock::simple(
                        vec![
                            destruct_stmt,
                            HirStatement {
                                id: HirId(206),
                                kind: HirStatementKind::ReduceNext(path_expr(207, DefId(10))),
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
            }),
        },
        ty: None,
        span: Span::default(),
    };

    let names = FxHashMap::from_iter([
        (DefId(1), xs),
        (DefId(10), ctx),
        (DefId(20), a),
        (DefId(21), b),
    ]);
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen.presentation.bindings.destructures.insert(
        HirId(201),
        radix_hir::HirDestructureBinding {
            stmt_ids: vec![HirId(201)],
            hoisted: true,
            pattern: radix_hir::HirDestructurePattern::Array {
                elements: vec![Some(a), Some(b)],
                rest: None,
            },
            mutable: false,
            is_await: false,
        },
    );

    let mut writer = CodeWriter::new();
    codegen.write_expr(&carried, &names, &EnglishSurface, &mut writer);
    assert_eq!(
        writer.finish(),
        "reduce from xs carry 0 as ctx {\n    let [a, b] ← ctx\n    return ctx\n}"
    );
}

#[test]
fn lockstep_reduction_emits_localized_and_sources_and_binders() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let xs = interner.intern("xs");
    let ys = interner.intern("ys");
    let x = interner.intern("x");
    let y = interner.intern("y");

    let reduction = HirExpression {
        id: HirId(300),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(path_expr(301, DefId(1))),
            lockstep: vec![radix_hir::HirReductionLockstep {
                source: path_expr(302, DefId(2)),
                binding: (DefId(4), y),
                raw_binding: None,
            }],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((DefId(3), x)),
            filter: None,
            body: Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(HirExpression {
                    id: HirId(303),
                    kind: HirExpressionKind::Binary(
                        HirBinOp::Mul,
                        Box::new(path_expr(304, DefId(3))),
                        Box::new(path_expr(305, DefId(4))),
                    ),
                    ty: None,
                    span: Span::default(),
                })),
                Span::default(),
            )),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: None,
        span: Span::default(),
    };
    let names =
        FxHashMap::from_iter([(DefId(1), xs), (DefId(2), ys), (DefId(3), x), (DefId(4), y)]);
    let codegen = FaberCodegen::new(&types, &interner);

    let mut en_writer = CodeWriter::new();
    codegen.write_expr(&reduction, &names, &EnglishSurface, &mut en_writer);
    assert_eq!(en_writer.finish(), "∑ from xs with ys let x with y ∴ x * y");

    let mut la_writer = CodeWriter::new();
    codegen.write_expr(&reduction, &names, &LatinSurface, &mut la_writer);
    assert_eq!(la_writer.finish(), "∑ ex xs cum ys sit x cum y ∴ x * y");
}

#[test]
fn reduction_result_and_is_parenthesized_in_both_locales() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let flags = interner.intern("flags");
    let ready = interner.intern("ready");
    let reduction = HirExpression {
        id: HirId(400),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::All,
            source: Box::new(path_expr(401, DefId(1))),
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
    let expr = HirExpression {
        id: HirId(402),
        kind: HirExpressionKind::Binary(
            HirBinOp::And,
            Box::new(reduction),
            Box::new(path_expr(403, DefId(2))),
        ),
        ty: None,
        span: Span::default(),
    };
    let names = FxHashMap::from_iter([(DefId(1), flags), (DefId(2), ready)]);
    let codegen = FaberCodegen::new(&types, &interner);
    let mut en = CodeWriter::new();
    codegen.write_expr(&expr, &names, &EnglishSurface, &mut en);
    assert_eq!(en.finish(), "(reduce via all from flags) and ready");
    let mut la = CodeWriter::new();
    codegen.write_expr(&expr, &names, &LatinSurface, &mut la);
    assert_eq!(la.finish(), "(reducta via omnia ex flags) et ready");

    let plain = HirExpression {
        id: HirId(404),
        kind: HirExpressionKind::Binary(
            HirBinOp::And,
            Box::new(path_expr(405, DefId(1))),
            Box::new(path_expr(406, DefId(2))),
        ),
        ty: None,
        span: Span::default(),
    };
    let mut writer = CodeWriter::new();
    codegen.write_expr(&plain, &names, &EnglishSurface, &mut writer);
    assert_eq!(writer.finish(), "flags and ready");
}

#[test]
fn lockstep_reduction_roundtrips_with_locale_packs() {
    struct PackSurface<'a>(radix_semantic::locale::KeywordSurface<'a>);
    impl KeywordSurface for PackSurface<'_> {
        fn keyword(&self, kind: TokenKind) -> &str {
            self.0.keyword(kind)
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            self.0.contextual_keyword(id)
        }
        fn type_surface(&self, kind: TypeBindingKind) -> &str {
            self.0.type_surface(kind)
        }
    }
    for (locale, fixture, joined) in [
        (
            "en",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-roundtrip-en/reducta-lockstep-roundtrip-en.fab"
            ),
            "from a with b let x with y",
        ),
        (
            "la",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-roundtrip-la/reducta-lockstep-roundtrip-la.fab"
            ),
            "ex a cum b sit x cum y",
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut interner = parsed.interner;
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut interner);
        assert!(analysis.success(), "{locale}: {:?}", analysis.diagnostics);
        let pack = config.locale_pack.as_ref().unwrap();
        let surface = PackSurface(radix_semantic::locale::KeywordSurface::locale(pack));
        let output = FaberCodegen::new(&analysis.types, &interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .unwrap()
            .code;
        assert!(output.contains(joined), "{locale}: {output}");
        assert!(output.contains("5 … 1"), "{locale}: {output}");
        let mut reparsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&output, pack));
        assert!(
            reparsed.success(),
            "{locale}: {:?}\n{output}",
            reparsed.errors
        );
        let reanalysis = radix_semantic::analyze(
            reparsed.program.as_ref().unwrap(),
            &config,
            &mut reparsed.interner,
        );
        assert!(
            reanalysis.success(),
            "{locale}: {:?}",
            reanalysis.diagnostics
        );
    }
}

#[test]
fn lockstep_range_heads_roundtrip_with_locale_packs() {
    struct PackSurface<'a>(radix_semantic::locale::KeywordSurface<'a>);
    impl KeywordSurface for PackSurface<'_> {
        fn keyword(&self, kind: TokenKind) -> &str {
            self.0.keyword(kind)
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            self.0.contextual_keyword(id)
        }
        fn type_surface(&self, kind: TypeBindingKind) -> &str {
            self.0.type_surface(kind)
        }
    }
    for (locale, source, expected) in [
        (
            "en",
            "main { for exclusive -3 step 2 with inclusive -1 step 3 let i with j { print i, j } for inclusive 0 with 10 … 10 let i with j { print i, j } for range 3 ‥ 1 with exclusive 2 let i with j { print i, j } for exclusive 2 with 10 … 0 step 10 let i with j { print i, j } for exclusive 2 let outer { for exclusive 2 with 3 ‥ 1 let i with j { print outer, i, j } } }",
            [
                "for exclusive -3 step 2 with inclusive -1 step 3 let i with j",
                "for inclusive 0 with 10 … 10 let i with j",
                "for range 3 ‥ 1 with exclusive 2 let i with j",
                "for exclusive 2 with 10 … 0 step 10 let i with j",
                "for exclusive 2 with 3 ‥ 1 let i with j",
                "print outer, i, j",
            ],
        ),
        (
            "la",
            "incipit { itera ante -3 per 2 cum usque -1 per 3 sit i cum j { nota i, j } itera usque 0 cum 10 … 10 sit i cum j { nota i, j } itera ab 3 ‥ 1 cum ante 2 sit i cum j { nota i, j } itera ante 2 cum 10 … 0 per 10 sit i cum j { nota i, j } itera ante 2 sit outer { itera ante 2 cum 3 ‥ 1 sit i cum j { nota outer, i, j } } }",
            [
                "itera ante -3 per 2 cum usque -1 per 3 sit i cum j",
                "itera usque 0 cum 10 … 10 sit i cum j",
                "itera ab 3 ‥ 1 cum ante 2 sit i cum j",
                "itera ante 2 cum 10 … 0 per 10 sit i cum j",
                "itera ante 2 cum 3 ‥ 1 sit i cum j",
                "nota outer, i, j",
            ],
        ),
    ] {
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut interner = parsed.interner;
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut interner);
        assert!(analysis.success(), "{locale}: {:?}", analysis.diagnostics);
        let pack = config.locale_pack.as_ref().unwrap();
        let surface = PackSurface(radix_semantic::locale::KeywordSurface::locale(pack));
        let output = FaberCodegen::new(&analysis.types, &interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .unwrap()
            .code;
        for keyword in expected {
            assert!(output.contains(keyword), "{locale}: {output}");
        }
        let mut reparsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&output, pack));
        assert!(
            reparsed.success(),
            "{locale}: {:?}\n{output}",
            reparsed.errors
        );
        let mut interner = reparsed.interner;
        let checked =
            radix_semantic::analyze(&reparsed.program.take().unwrap(), &config, &mut interner);
        assert!(
            checked.success(),
            "{locale}: {:?}\n{output}",
            checked.diagnostics
        );
    }
}
