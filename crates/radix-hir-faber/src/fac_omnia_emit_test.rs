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
    modifier: radix_syntax::FacModifier,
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
