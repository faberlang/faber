//! Closure body emission must preserve lexical versus breakable scopes.
//!
//! Breakable bodies retain an inner `fac` inside the closure lexical body.

use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirBreakableKind, HirExpression, HirExpressionKind, HirId, HirLiteral, HirParam,
    HirParamMode,
};
use radix_lexer::{Interner, KeywordPack, Span, TokenKind};
use radix_syntax::{ClosureBody, ExprKind, StmtKind};
use radix_types::{CollectionKind, DefId, Primitive, TypeId, TypeTable, USER_DEF_ID_BASE};

struct LatinSurface;

impl KeywordSurface for LatinSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Functio => "functio",
            _ => panic!("unexpected keyword: {kind:?}"),
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &'static str {
        match kind {
            TypeBindingKind::Primitive(Primitive::None) => "nihil",
            TypeBindingKind::Collection(CollectionKind::List) => "lista",
            TypeBindingKind::ParamSigned => "signatus",
            _ => "signatus",
        }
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

fn block_body(breakable: Option<HirBreakableKind>) -> HirExpression {
    let mut block = HirBlock::simple(Vec::new(), None, Span::new(0, 0));
    block.breakable = breakable;
    expr(HirExpressionKind::Block(block))
}

fn render(arity: u32, body: HirExpression) -> String {
    let types = TypeTable::new();
    let parameter_types = (0..arity)
        .map(|_| types.primitive(Primitive::Int))
        .collect::<Vec<_>>();
    render_with_parameter_types(&types, parameter_types, body)
}

fn render_with_parameter_types(
    types: &TypeTable,
    parameter_types: Vec<TypeId>,
    body: HirExpression,
) -> String {
    let mut interner = Interner::new();
    let params = parameter_types
        .into_iter()
        .enumerate()
        .map(|(index, ty)| HirParam {
            def_id: DefId(
                USER_DEF_ID_BASE
                    + u32::try_from(index).expect("index is bounded by the u32 parameter arity"),
            ),
            name: interner.intern(&format!("p{index}")),
            ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::new(0, 0),
        })
        .collect();
    let closure = expr(HirExpressionKind::Closure(
        params,
        None,
        None,
        Box::new(body),
    ));
    let codegen = crate::FaberCodegen::new(types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(&closure, &FxHashMap::default(), &LatinSurface, &mut writer);
    writer.finish()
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

fn parsed_body(code: &str, arity: usize) -> ClosureBody {
    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(code, &LaPack));
    assert!(parsed.success(), "{code}\n{:?}", parsed.errors);
    let program = parsed.program.expect("program");
    assert_eq!(program.statements.len(), 1, "{code}");
    let StmtKind::Expr(expression) = program
        .statements
        .into_iter()
        .next()
        .expect("statement")
        .kind
    else {
        panic!("expected closure expression: {code}");
    };
    let ExprKind::Closure(closure) = expression.expr.kind else {
        panic!("expected closure: {code}");
    };
    assert_eq!(closure.params.len(), arity, "{code}");
    closure.body
}

#[test]
fn single_parameter_generic_compact_closure_is_parenthesized_for_roundtrip() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let four = types.intern_index(radix_types::IndexExpr::Literal(4));
    let list = types.bounded_array(int, four);
    let body = expr(HirExpressionKind::Literal(HirLiteral::Int(0)));

    let code = render_with_parameter_types(&types, vec![list], body);
    assert!(
        code.starts_with("functio (lista<signatus, [4]> p0) ∴ "),
        "{code}"
    );
    parsed_body(&code, 1);

    // Even a single bare identifier parameter is parenthesized.
    let code = render(1, expr(HirExpressionKind::Literal(HirLiteral::Int(0))));
    assert!(code.starts_with("functio (signatus p0) ∴ "), "{code}");
}

#[test]
fn fac_closure_blocks_keep_compact_form_and_marker() {
    for (kind, marker) in [
        (HirBreakableKind::Do, "fac {"),
        (HirBreakableKind::DoAll, "fac omnia {"),
        (HirBreakableKind::DoBatch, "fac gregatim {"),
        (HirBreakableKind::DoDevice, "fac machina {"),
        (HirBreakableKind::DoEligible, "fac idonea {"),
    ] {
        let code = render(0, block_body(Some(kind)));
        assert!(
            code.starts_with("functio () {") && code.contains(marker),
            "{code}"
        );
        let ClosureBody::Block(block) = parsed_body(&code, 0) else {
            panic!("expected lexical body: {code}");
        };
        let StmtKind::Do(fac) = &block.statements[0].kind else {
            panic!("expected inner fac: {code}");
        };
        let expected = match kind {
            HirBreakableKind::DoAll => radix_syntax::DoModifier::All,
            HirBreakableKind::DoBatch => radix_syntax::DoModifier::Batch,
            HirBreakableKind::DoDevice => radix_syntax::DoModifier::Device,
            HirBreakableKind::DoEligible => radix_syntax::DoModifier::Eligible,
            _ => radix_syntax::DoModifier::None,
        };
        assert_eq!(fac.modifier, expected, "{code}");
    }
}

#[test]
fn fac_closure_body_emits_discipline_header() {
    let mut block = HirBlock::simple(Vec::new(), None, Span::new(0, 0));
    block.breakable = Some(HirBreakableKind::Do);
    block.discipline.pure = true;
    let code = render(0, expr(HirExpressionKind::Block(block)));
    assert!(code.contains("fac purus {"), "{code}");
}
