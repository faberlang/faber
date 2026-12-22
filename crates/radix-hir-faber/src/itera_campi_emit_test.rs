//! Re-emission of `IteraCampi` preserves all authored `match` arms even when
//! checked step bodies have been pruned to their matching field arm, while still
//! projecting resolved intrinsic method names from the checked steps.

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFieldStep, HirId, HirLiteral,
    HirMatchArm, HirPattern, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol, TokenKind};
use radix_types::{Primitive, TypeTable};

struct LaSurface;

impl KeywordSurface for LaSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Itera => "itera",
            TokenKind::Ex => "ex",
            TokenKind::Apud => "apud",
            TokenKind::Sit => "sit",
            TokenKind::Discerne => "discerne",
            TokenKind::Casu => "casu",
            TokenKind::Ut => "ut",
            _ => "kw",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &'static str {
        id.canonical_key()
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &'static str {
        match kind {
            TypeBindingKind::Primitive(Primitive::String) => "textus",
            TypeBindingKind::ParamSigned => "signatus",
            TypeBindingKind::Primitive(Primitive::Int) => "signatus",
            _ => "type",
        }
    }

    fn intrinsic_surface(&self, canonical_name: &str) -> Option<String> {
        match canonical_name {
            "appende" => Some("appende".to_owned()),
            _ => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_arm(
    id_base: u32,
    ty: radix_types::TypeId,
    binding_def: DefId,
    binding_name: Symbol,
    rows_def: DefId,
    rows_ty: Option<radix_types::TypeId>,
    append_sym: Symbol,
    rows_span: Span,
    call_span: Span,
    arg_expr: HirExpression,
) -> HirMatchArm {
    let receiver = HirExpression {
        id: HirId(id_base + 1),
        kind: HirExpressionKind::Path(rows_def),
        ty: rows_ty,
        span: rows_span,
    };
    let call = HirExpression {
        id: HirId(id_base + 2),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            append_sym,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: arg_expr,
                span: Span::default(),
            }],
            None,
        ),
        ty: None,
        span: call_span,
    };
    HirMatchArm {
        patterns: vec![HirPattern::TypeTest {
            ty,
            candidate: None,
            binding: Some((binding_def, binding_name)),
        }],
        body: HirExpression {
            id: HirId(id_base + 3),
            kind: HirExpressionKind::Block(HirBlock {
                discipline: Default::default(),
                statements: vec![HirStatement {
                    id: HirId(id_base + 4),
                    kind: HirStatementKind::Expr(call),
                    span: Span::default(),
                }],
                expr: None,
                end: None,
                span: Span::default(),
                breakable: None,
            }),
            ty: None,
            span: Span::default(),
        },
        span: Span::default(),
    }
}

#[test]
fn multi_arm_match_in_itera_campi_preserves_all_arms_when_step_body_is_pruned() {
    let mut types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let list_text_ty = types.array(text_ty);

    let mut interner = Interner::new();
    let display_sym = interner.intern("display");
    let field_sym = interner.intern("field");
    let item_sym = interner.intern("item");
    let rows_sym = interner.intern("rows");
    let s_sym = interner.intern("s");
    let n_sym = interner.intern("n");
    let title_sym = interner.intern("title");
    let rank_sym = interner.intern("rank");
    // Authored English spelling in `authored_body` vs canonical Latin in `steps`.
    let authored_append = interner.intern("append");
    let canonical_append = interner.intern("appende");

    let display_def = DefId(1);
    let field_def = DefId(2);
    let item_def = DefId(3);
    let rows_def = DefId(4);
    let s_def = DefId(5);
    let n_def = DefId(6);

    let rows_span_1 = Span::new(10, 14);
    let call_span_1 = Span::new(10, 25);
    let rows_span_2 = Span::new(30, 34);
    let call_span_2 = Span::new(30, 45);

    let untyped_arm_1 = make_arm(
        10,
        text_ty,
        s_def,
        s_sym,
        rows_def,
        None,
        authored_append,
        rows_span_1,
        call_span_1,
        HirExpression {
            id: HirId(19),
            kind: HirExpressionKind::Path(s_def),
            ty: None,
            span: Span::new(22, 23),
        },
    );
    let untyped_arm_2 = make_arm(
        20,
        int_ty,
        n_def,
        n_sym,
        rows_def,
        None,
        authored_append,
        rows_span_2,
        call_span_2,
        HirExpression {
            id: HirId(29),
            kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            ty: None,
            span: Span::new(38, 43),
        },
    );

    let authored_body = HirBlock {
        discipline: Default::default(),
        statements: vec![HirStatement {
            id: HirId(31),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(32),
                kind: HirExpressionKind::Match {
                    scrutinees: vec![HirExpression {
                        id: HirId(33),
                        kind: HirExpressionKind::Path(item_def),
                        ty: None,
                        span: Span::new(5, 9),
                    }],
                    arms: vec![untyped_arm_1, untyped_arm_2],
                    exhaustive: false,
                },
                ty: None,
                span: Span::new(1, 50),
            }),
            span: Span::new(1, 50),
        }],
        expr: None,
        end: None,
        span: Span::new(1, 50),
        breakable: None,
    };

    // Simulate prior work arm pruning: step 0 only retains the text arm, step 1 only
    // retains the int arm, and both have typed receivers + canonical method names.
    let step_0_arm = make_arm(
        110,
        text_ty,
        DefId(105),
        s_sym,
        rows_def,
        Some(list_text_ty),
        canonical_append,
        rows_span_1,
        call_span_1,
        HirExpression {
            id: HirId(119),
            kind: HirExpressionKind::Path(DefId(105)),
            ty: Some(text_ty),
            span: Span::new(22, 23),
        },
    );
    let step_1_arm = make_arm(
        210,
        int_ty,
        DefId(206),
        n_sym,
        rows_def,
        Some(list_text_ty),
        canonical_append,
        rows_span_2,
        call_span_2,
        HirExpression {
            id: HirId(219),
            kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            ty: Some(int_ty),
            span: Span::new(38, 43),
        },
    );

    let step_block = |id_base: u32, arm: HirMatchArm| -> Box<HirBlock> {
        Box::new(HirBlock {
            discipline: Default::default(),
            statements: vec![HirStatement {
                id: HirId(id_base + 1),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(id_base + 2),
                    kind: HirExpressionKind::Match {
                        scrutinees: vec![HirExpression {
                            id: HirId(id_base + 3),
                            kind: HirExpressionKind::Path(item_def),
                            ty: Some(text_ty),
                            span: Span::new(5, 9),
                        }],
                        arms: vec![arm],
                        exhaustive: false,
                    },
                    ty: None,
                    span: Span::new(1, 50),
                }),
                span: Span::new(1, 50),
            }],
            expr: None,
            end: None,
            span: Span::new(1, 50),
            breakable: None,
        })
    };

    let itera = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::ForFields {
            source: Box::new(HirExpression {
                id: HirId(41),
                kind: HirExpressionKind::Path(display_def),
                ty: None,
                span: Span::default(),
            }),
            name_binding: field_def,
            name_binding_name: field_sym,
            value_binding: item_def,
            value_binding_name: item_sym,
            guard: None,
            filter: None,
            authored_body: Box::new(authored_body),
            steps: vec![
                HirFieldStep {
                    name: title_sym,
                    body: step_block(300, step_0_arm),
                },
                HirFieldStep {
                    name: rank_sym,
                    body: step_block(400, step_1_arm),
                },
            ],
        },
        ty: None,
        span: Span::default(),
    };

    let mut names = FxHashMap::default();
    names.insert(display_def, display_sym);
    names.insert(field_def, field_sym);
    names.insert(item_def, item_sym);
    names.insert(rows_def, rows_sym);
    names.insert(s_def, s_sym);
    names.insert(n_def, n_sym);

    let codegen = FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(&itera, &names, &LaSurface, &mut writer);
    let emitted = writer.finish();

    assert!(
        emitted.contains("casu textus sit s"),
        "textus match arm was dropped:\n{emitted}"
    );
    assert!(
        emitted.contains("casu signatus sit n"),
        "signatus match arm was dropped:\n{emitted}"
    );
    assert_eq!(
        emitted.matches("rows.appende(").count(),
        2,
        "both arms must project canonical `appende`:\n{emitted}"
    );
}
