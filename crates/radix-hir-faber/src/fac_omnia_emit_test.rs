//! Emitter proofs for the `fac omnia` (en `do all`) surface marker.
//!
//! The marker remains in HIR both for re-emission and for deferred delivery of
//! recoverable kernel errors in handled runner/device blocks. These tests prove
//! HIR→Faber emission preserves the authored form so re-parsing does not drop it.

use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirBreakableKind, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, KeywordPack, Span, Symbol, TokenKind};
use radix_syntax::StmtKind;
use radix_types::{DefId, TypeTable};

struct LatinSurface;

impl KeywordSurface for LatinSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Cape => "cape",
            _ => "kw",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &'static str {
        id.canonical_key()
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

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &'static str {
        let key = id.canonical_key();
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

/// Minimal `la` pack for re-parsing the emitted Latin form. `pack_id() == "la"`
/// selects registry-direct keyword claims, so no spellings need recording.
struct LaPack;

impl KeywordPack for LaPack {
    fn pack_id(&self) -> &'static str {
        "la"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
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

    fn render(&self, expr: &HirExpression, surface: &impl KeywordSurface) -> String {
        let types = TypeTable::new();
        let codegen = crate::FaberCodegen::new(&types, &self.interner);
        let mut writer = CodeWriter::new();
        codegen.write_expr(expr, &self.names, surface, &mut writer);
        writer.finish()
    }
}

fn assert_fac_modifier(
    code: &str,
    english: bool,
    expect_catch: bool,
    modifier: radix_syntax::DoModifier,
) {
    let lexed = if english {
        radix_lexer::lex_with_locale_pack(code, &EnPack)
    } else {
        radix_lexer::lex_with_locale_pack(code, &LaPack)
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
    let StmtKind::Do(fac) = &program.statements[0].kind else {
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
fn batch_marker_round_trips_and_defers_faults_without_becoming_a_device_region() {
    let ctx = Ctx::new();
    let latin = ctx.render(
        &expr(HirExpressionKind::Block(fac_block(
            HirBreakableKind::DoBatch,
            1,
        ))),
        &LatinSurface,
    );
    assert!(latin.starts_with("fac gregatim {"), "{latin}");
    assert_fac_modifier(&latin, false, false, radix_syntax::DoModifier::Batch);

    let english = ctx.render(
        &expr(HirExpressionKind::Block(fac_block(
            HirBreakableKind::DoBatch,
            1,
        ))),
        &EnSurface,
    );
    assert!(english.starts_with("do batch {"), "{english}");
    assert_fac_modifier(&english, true, false, radix_syntax::DoModifier::Batch);

    assert!(HirBreakableKind::DoBatch.defers_faults());
    assert!(HirBreakableKind::DoBatchLoop.defers_faults());
    assert!(HirBreakableKind::DoAll.defers_faults());
    assert!(!HirBreakableKind::DoBatch.is_device_region());
    assert!(!HirBreakableKind::DoBatchLoop.is_device_region());
    assert!(!HirBreakableKind::DoBatchLoop.is_scope());
    assert_eq!(
        HirBreakableKind::DoBatch.fac_modifier_key(),
        Some("gregatim")
    );
}

#[test]
fn fac_discipline_headers_emit_in_canonical_order() {
    let ctx = Ctx::new();
    let mut block = fac_block(HirBreakableKind::DoDevice, 1);
    block.discipline = radix_syntax::DoDiscipline {
        pure: true,
        readonly: true,
        r#static: true,
    };
    let code = ctx.render(
        &expr(HirExpressionKind::Block(block.clone())),
        &LatinSurface,
    );
    assert!(
        code.starts_with("fac machina purus immutata generis {"),
        "{code}"
    );

    // The handled form wraps the authored block in a synthetic tail block.
    let mut interner = Interner::new();
    let name = interner.intern("err");
    let ctx = Ctx {
        interner,
        names: FxHashMap::default(),
    };
    let handled = expr(HirExpressionKind::Handled {
        body: HirBlock::simple(
            vec![],
            Some(Box::new(expr(HirExpressionKind::Block(block)))),
            Span::new(0, 0),
        ),
        catch: Box::new(radix_hir::HirCatch {
            binding_def_id: DefId(42),
            binding_name: name,
            binding_ty: None,
            body: HirBlock::simple(vec![], None, Span::new(0, 0)),
            span: Span::new(0, 0),
        }),
    });
    let code = ctx.render(&handled, &LatinSurface);
    assert!(
        code.starts_with("fac machina purus immutata generis {"),
        "{code}"
    );
}

#[test]
fn fac_discipline_loop_header_keeps_flags_without_runtime_marker() {
    let ctx = Ctx::new();
    let cond = expr(HirExpressionKind::Literal(HirLiteral::Bool(true)));
    let test = expr(HirExpressionKind::If {
        cond: Box::new(expr(HirExpressionKind::Unary(
            radix_hir::HirUnOp::Not,
            Box::new(cond),
        ))),
        then_block: HirBlock::simple(
            vec![HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Break,
                span: Span::new(0, 0),
            }],
            None,
            Span::new(0, 0),
        ),
        then_catch: None,
        else_block: None,
    });
    let mut block = HirBlock::simple(
        vec![HirStatement {
            id: HirId(4),
            kind: HirStatementKind::Expr(test),
            span: Span::new(0, 0),
        }],
        None,
        Span::new(0, 0),
    );
    block.discipline.readonly = true;
    let code = ctx.render(&expr(HirExpressionKind::Loop(block.clone())), &LatinSurface);
    assert!(code.starts_with("fac immutata {"), "{code}");
    assert!(code.contains(" dum "), "{code}");

    block.breakable = Some(HirBreakableKind::DoBatchLoop);
    block.discipline.pure = true;
    let mut interner = Interner::new();
    let name = interner.intern("err");
    let ctx = Ctx {
        interner,
        names: FxHashMap::default(),
    };
    let handled = expr(HirExpressionKind::Handled {
        body: HirBlock::simple(
            vec![],
            Some(Box::new(expr(HirExpressionKind::Loop(block)))),
            Span::new(0, 0),
        ),
        catch: Box::new(radix_hir::HirCatch {
            binding_def_id: DefId(42),
            binding_name: name,
            binding_ty: None,
            body: HirBlock::simple(vec![], None, Span::new(0, 0)),
            span: Span::new(0, 0),
        }),
    });
    let code = ctx.render(&handled, &LatinSurface);
    assert!(code.starts_with("fac gregatim purus immutata {"), "{code}");
    assert!(code.contains(" dum "), "{code}");
}

#[test]
fn fac_discipline_source_roundtrip() {
    let source = "fac generis purus { fac immutata { tacet } }";
    let mut parsed = radix_parser::parse(radix_lexer::lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let analysis =
        radix_semantic::analyze(&program, &radix_semantic::PassConfig::base(), &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let output = crate::FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &LatinSurface,
        )
        .unwrap()
        .code;
    assert!(output.contains("fac purus generis {"), "{output}");
    assert!(output.contains("fac immutata {"), "{output}");
    let reparsed = radix_parser::parse(radix_lexer::lex(&output));
    assert!(reparsed.success(), "{:?}\n{output}", reparsed.errors);
}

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

#[test]
fn fac_discipline_reference_source_roundtrip() {
    for (locale, case, headers) in [
        (
            "la",
            include_str!("../../../corpus/reference/keyword/fac/fac-discipline-la.fab"),
            [
                "fac purus immutata generis",
                "fac machina purus generis",
                "fac purus",
                "fac immutata",
                "∴ fac purus",
            ],
        ),
        (
            "en",
            include_str!("../../../corpus/reference/keyword/fac/fac-discipline.fab"),
            [
                "do pure readonly static",
                "do device pure static",
                "do pure",
                "do readonly",
                "∴ do pure",
            ],
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let pack = config.locale_pack.as_ref().unwrap();
        let surface = PackSurface(radix_semantic::locale::KeywordSurface::locale(pack));
        let emit = |source: &str| {
            let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, pack));
            assert!(parsed.success(), "{locale}: {:?}\n{source}", parsed.errors);
            let mut interner = parsed.interner;
            let analysis =
                radix_semantic::analyze(&parsed.program.take().unwrap(), &config, &mut interner);
            assert!(
                analysis.success(),
                "{locale}: {:?}\n{source}",
                analysis.diagnostics
            );
            crate::FaberCodegen::new(&analysis.types, &interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code
        };
        let output = emit(source);
        for header in headers {
            assert!(output.contains(header), "missing {header}:\n{output}");
        }
        assert_eq!(output, emit(&output), "{locale} emission should be stable");
    }
}
