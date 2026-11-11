//! Emitter proofs for the `fac omnia` (en `do all`) surface marker.
//!
//! The marker remains in HIR both for re-emission and for deferred delivery of
//! recoverable kernel errors in handled runner/device blocks. These tests prove
//! HIR→Faber emission preserves the authored form so re-parsing does not drop it.

use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirBreakableKind, HirCape, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, KeywordPack, Span, Symbol, TokenKind};
use radix_syntax::StmtKind;
use radix_types::{DefId, TypeTable, USER_DEF_ID_BASE};

struct LatinSurface;

impl KeywordSurface for LatinSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Cape => "cape",
            _ => "kw",
        }
    }

    fn contextual_keyword(&self, key: &'static str) -> &'static str {
        key
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "type"
    }
}

/// English reader surface mirroring the `en` pack rows (`fac = "do"`,
/// `omnia = "all"`, `cape = "catch"`).
struct EnSurface;

impl KeywordSurface for EnSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Cape => "catch",
            _ => "kw",
        }
    }

    fn contextual_keyword(&self, key: &'static str) -> &'static str {
        match key {
            "fac" => "do",
            "omnia" => "all",
            "gregatim" => "batch",
            "machina" => "device",
            "idonea" => "eligible",
            "dum" => "while",
            "verum" => "true",
            key => key,
        }
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "type"
    }
}

/// Minimal `en` pack for re-parsing the emitted English form.
struct EnPack;

impl KeywordPack for EnPack {
    fn pack_id(&self) -> &'static str {
        "en-fac-omnia"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "do" => Some("fac"),
            "all" => Some("omnia"),
            "batch" => Some("gregatim"),
            "device" => Some("machina"),
            "eligible" => Some("idonea"),
            "while" => Some("dum"),
            "true" => Some("verum"),
            "catch" => Some("cape"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty: None,
        span: Span::new(0, 0),
    }
}

fn int_stmt(value: u64) -> HirStatement {
    HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Expr(expr(HirExpressionKind::Literal(HirLiteral::Int(value)))),
        span: Span::new(0, 0),
    }
}

fn fac_block(kind: HirBreakableKind, value: u64) -> HirBlock {
    let mut block = HirBlock::simple(vec![int_stmt(value)], None, Span::new(0, 0));
    block.breakable = Some(kind);
    block
}

struct Ctx {
    interner: Interner,
    names: FxHashMap<DefId, Symbol>,
}

impl Ctx {
    fn new() -> Self {
        Self {
            interner: Interner::new(),
            names: FxHashMap::default(),
        }
    }

    fn cape(&mut self, name: &str, value: u64) -> HirCape {
        HirCape {
            binding_def_id: DefId(USER_DEF_ID_BASE),
            binding_name: self.interner.intern(name),
            binding_ty: None,
            body: HirBlock::simple(vec![int_stmt(value)], None, Span::new(0, 0)),
            span: Span::new(0, 0),
        }
    }

    fn render(&self, expr: &HirExpression, surface: &impl KeywordSurface) -> String {
        let types = TypeTable::new();
        let codegen = crate::FaberCodegen::new(&types, &self.interner);
        let mut writer = CodeWriter::new();
        codegen.write_expr(expr, &self.names, surface, &mut writer);
        writer.finish()
    }
}

fn assert_fac_omnia(code: &str, english: bool, expect_catch: bool) {
    assert_fac_modifier(
        code,
        english,
        expect_catch,
        radix_syntax::FacModifier::Omnia,
    );
}

fn assert_fac_modifier(
    code: &str,
    english: bool,
    expect_catch: bool,
    modifier: radix_syntax::FacModifier,
) {
    let lexed = if english {
        radix_lexer::lex_with_locale_pack(code, &EnPack)
    } else {
        radix_lexer::lex(code)
    };
    let parsed = radix_parser::parse(lexed);
    assert!(
        parsed.success(),
        "emitted fac omnia form must re-parse, got:\n{code}\nerrors: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("program");
    assert_eq!(
        program.statements.len(),
        1,
        "emitted fac omnia form must re-parse as one statement, got:\n{code}"
    );
    let StmtKind::Fac(fac) = &program.statements[0].kind else {
        panic!("expected a fac statement, got:\n{code}");
    };
    assert_eq!(
        fac.modifier, modifier,
        "marker must survive re-parse, got:\n{code}"
    );
    assert_eq!(
        fac.catch.is_some(),
        expect_catch,
        "handler attachment must survive re-parse, got:\n{code}"
    );
}

#[test]
fn fac_omnia_block_emits_marker() {
    let ctx = Ctx::new();
    let code = ctx.render(
        &expr(HirExpressionKind::Block(fac_block(
            HirBreakableKind::FacOmnia,
            1,
        ))),
        &LatinSurface,
    );
    assert!(
        code.starts_with("fac omnia {"),
        "breakable FacOmnia block must emit its own keyword, got:\n{code}"
    );
    assert_fac_omnia(&code, false, false);
}

#[test]
fn batch_marker_round_trips_and_defers_faults_without_becoming_a_device_region() {
    let ctx = Ctx::new();
    let latin = ctx.render(
        &expr(HirExpressionKind::Block(fac_block(
            HirBreakableKind::FacBatch,
            1,
        ))),
        &LatinSurface,
    );
    assert!(latin.starts_with("fac gregatim {"), "{latin}");
    assert_fac_modifier(&latin, false, false, radix_syntax::FacModifier::Batch);

    let english = ctx.render(
        &expr(HirExpressionKind::Block(fac_block(
            HirBreakableKind::FacBatch,
            1,
        ))),
        &EnSurface,
    );
    assert!(english.starts_with("do batch {"), "{english}");
    assert_fac_modifier(&english, true, false, radix_syntax::FacModifier::Batch);

    assert!(HirBreakableKind::FacBatch.defers_faults());
    assert!(HirBreakableKind::FacBatchLoop.defers_faults());
    assert!(HirBreakableKind::FacOmnia.defers_faults());
    assert!(!HirBreakableKind::FacBatch.is_device_region());
    assert!(!HirBreakableKind::FacBatchLoop.is_device_region());
    assert!(!HirBreakableKind::FacBatchLoop.is_scope());
    assert_eq!(
        HirBreakableKind::FacBatch.fac_modifier_key(),
        Some("gregatim")
    );
}

#[test]
fn plain_fac_block_emits_no_marker() {
    let ctx = Ctx::new();
    let code = ctx.render(
        &expr(HirExpressionKind::Block(fac_block(
            HirBreakableKind::Fac,
            1,
        ))),
        &LatinSurface,
    );
    assert!(
        code.starts_with("fac {") && !code.contains("omnia"),
        "plain fac must not gain the marker, got:\n{code}"
    );
}

#[test]
fn fac_omnia_cape_emits_marker_before_handler() {
    // `fac omnia { 1 } cape err { 2 }` lowers to `Handled` over the
    // breakable block tail; the marker must precede the body brace.
    let mut ctx = Ctx::new();
    let catch = ctx.cape("err", 2);
    let handled = expr(HirExpressionKind::Handled {
        body: HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr(HirExpressionKind::Block(fac_block(
                HirBreakableKind::FacOmnia,
                1,
            ))))),
            Span::new(0, 0),
        ),
        catch: Box::new(catch),
    });
    let code = ctx.render(&handled, &LatinSurface);
    let omnia_at = code.find("fac omnia").expect("marker must be emitted");
    let cape_at = code.find("cape err").expect("handler must be emitted");
    assert!(
        omnia_at < cape_at,
        "marker belongs on the fac body, got:\n{code}"
    );
    assert_fac_omnia(&code, false, true);
}

#[test]
fn english_do_all_round_trips() {
    let mut ctx = Ctx::new();
    let catch = ctx.cape("err", 2);
    let handled = expr(HirExpressionKind::Handled {
        body: HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr(HirExpressionKind::Block(fac_block(
                HirBreakableKind::FacOmnia,
                1,
            ))))),
            Span::new(0, 0),
        ),
        catch: Box::new(catch),
    });
    let code = ctx.render(&handled, &EnSurface);
    assert!(
        code.starts_with("do all {"),
        "en surface renders `do all`, got:\n{code}"
    );
    assert!(
        code.contains("catch err"),
        "en surface renders the handler, got:\n{code}"
    );
    assert_fac_omnia(&code, true, true);
}

#[test]
fn fac_machina_block_emits_marker() {
    let ctx = Ctx::new();
    let code = ctx.render(
        &expr(HirExpressionKind::Block(fac_block(
            HirBreakableKind::FacMachina,
            1,
        ))),
        &LatinSurface,
    );
    assert!(
        code.starts_with("fac machina {"),
        "breakable FacMachina block must emit its own keyword, got:\n{code}"
    );
    assert_fac_modifier(&code, false, false, radix_syntax::FacModifier::Machina);
}

#[test]
fn english_do_device_round_trips() {
    let mut ctx = Ctx::new();
    let catch = ctx.cape("err", 2);
    let handled = expr(HirExpressionKind::Handled {
        body: HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr(HirExpressionKind::Block(fac_block(
                HirBreakableKind::FacMachina,
                1,
            ))))),
            Span::new(0, 0),
        ),
        catch: Box::new(catch),
    });
    let code = ctx.render(&handled, &EnSurface);
    assert!(
        code.starts_with("do device {"),
        "en surface renders `do device`, got:\n{code}"
    );
    assert_fac_modifier(&code, true, true, radix_syntax::FacModifier::Machina);
}

#[test]
fn eligible_block_and_handler_round_trip_in_both_locales() {
    for english in [false, true] {
        for with_catch in [false, true] {
            let mut ctx = Ctx::new();
            let block = expr(HirExpressionKind::Block(fac_block(
                HirBreakableKind::FacIdonea,
                1,
            )));
            let expression = if with_catch {
                let catch = ctx.cape("err", 2);
                expr(HirExpressionKind::Handled {
                    body: HirBlock::simple(Vec::new(), Some(Box::new(block)), Span::default()),
                    catch: Box::new(catch),
                })
            } else {
                block
            };
            let code = if english {
                ctx.render(&expression, &EnSurface)
            } else {
                ctx.render(&expression, &LatinSurface)
            };
            assert!(
                code.starts_with(if english {
                    "do eligible {"
                } else {
                    "fac idonea {"
                }),
                "{code}"
            );
            assert_fac_modifier(
                &code,
                english,
                with_catch,
                radix_syntax::FacModifier::Idonea,
            );
        }
    }
}

#[test]
fn eligible_loop_round_trips_body_marker_and_condition_in_both_locales() {
    for english in [false, true] {
        let ctx = Ctx::new();
        let condition = expr(HirExpressionKind::Literal(HirLiteral::Bool(true)));
        let stop = expr(HirExpressionKind::Si {
            cond: Box::new(expr(HirExpressionKind::Unary(
                radix_hir::HirUnOp::Not,
                Box::new(condition),
            ))),
            then_block: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(3),
                    kind: HirStatementKind::Rumpe,
                    span: Span::default(),
                }],
                None,
                Span::default(),
            ),
            then_catch: None,
            else_block: None,
        });
        let mut body = fac_block(HirBreakableKind::FacIdoneaLoop, 1);
        body.statements.push(HirStatement {
            id: HirId(4),
            kind: HirStatementKind::Expr(stop),
            span: Span::default(),
        });
        let expression = expr(HirExpressionKind::Loop(body));
        let code = if english {
            ctx.render(&expression, &EnSurface)
        } else {
            ctx.render(&expression, &LatinSurface)
        };
        assert_fac_modifier(&code, english, false, radix_syntax::FacModifier::Idonea);
        let parsed = radix_parser::parse(if english {
            radix_lexer::lex_with_locale_pack(&code, &EnPack)
        } else {
            radix_lexer::lex(&code)
        });
        let program = parsed.program.expect("program");
        let StmtKind::Fac(fac) = &program.statements[0].kind else {
            panic!("fac loop")
        };
        assert!(fac.while_.is_some(), "{code}");
    }
}
