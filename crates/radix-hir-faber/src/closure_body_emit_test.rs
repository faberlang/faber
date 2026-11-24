//! Closure body emission must preserve lexical versus breakable scopes.
//!
//! The compact closure grammar requires `fac` for block bodies. A plain HIR
//! block must instead use the still-live keyword form, without gaining a
//! break target. Expression and explicit `fac` bodies remain compact.

use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirBreakableKind, HirExpression, HirExpressionKind, HirId, HirParam, HirParamMode,
};
use radix_lexer::{Interner, KeywordPack, Span, TokenKind, lex_with_locale_pack};
use radix_syntax::{ClausuraBody, ExprKind, StmtKind};
use radix_types::{DefId, Primitive, TypeId, TypeTable, USER_DEF_ID_BASE};

struct LatinSurface;

impl KeywordSurface for LatinSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Clausura => "clausura",
            _ => panic!("unexpected keyword: {kind:?}"),
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &'static str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Nihil) => "nihil",
            _ => "numerus",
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
        .map(|_| types.primitive(Primitive::Numerus))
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
    let closure = expr(HirExpressionKind::Clausura(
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

fn parsed_body(code: &str, arity: usize) -> ClausuraBody {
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
    let ExprKind::Clausura(closure) = expression.expr.kind else {
        panic!("expected closure: {code}");
    };
    assert_eq!(closure.params.len(), arity, "{code}");
    closure.body
}

#[test]
fn fac_closure_blocks_keep_compact_form_and_marker() {
    for (kind, marker) in [
        (HirBreakableKind::Fac, "∴ fac {"),
        (HirBreakableKind::FacOmnia, "∴ fac omnia {"),
        (HirBreakableKind::FacBatch, "∴ fac gregatim {"),
        (HirBreakableKind::FacMachina, "∴ fac machina {"),
        (HirBreakableKind::FacIdonea, "∴ fac idonea {"),
    ] {
        let code = render(0, block_body(Some(kind)));
        assert!(code.starts_with("() ") && code.contains(marker), "{code}");
        let ClausuraBody::Fac(fac) = parsed_body(&code, 0) else {
            panic!("expected explicit fac body: {code}");
        };
        let expected = match kind {
            HirBreakableKind::FacOmnia => radix_syntax::FacModifier::Omnia,
            HirBreakableKind::FacBatch => radix_syntax::FacModifier::Batch,
            HirBreakableKind::FacMachina => radix_syntax::FacModifier::Machina,
            HirBreakableKind::FacIdonea => radix_syntax::FacModifier::Idonea,
            _ => radix_syntax::FacModifier::None,
        };
        assert_eq!(fac.modifier, expected, "{code}");
    }
}
