//! Parser coverage for `open 'route' [(opener)]` (`aperi`), non-collision with
//! ordinary `open(...)` identifiers/calls, statement-initial `call 'route' [(opener)]`,
//! and inline `call 'route' [(opener)] ⊥ fallback`.

use crate::parse;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, IfBody, StmtKind};

struct EnRoutePack;

impl KeywordPack for EnRoutePack {
    fn pack_id(&self) -> &'static str {
        "en-route-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "fn" => Some("functio"),
            "let" => Some("sit"),
            "return" => Some("redde"),
            "main" => Some("incipit"),
            "call" => Some("ad"),
            "open" => Some("aperi"),
            "pass" => Some("tacet"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "string" => Some("textus"),
            "void" => Some("vacuum"),
            "channel" => Some("sermo"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

#[test]
fn parses_open_route_without_stealing_ordinary_open_identifier_and_admits_statement_call() {
    let source = "fn open(string path) → string { return path }\n\
        main {\n\
            let string p ← open(\"/tmp\")\n\
            let channel ch ← open '@demo/db:open' (p)\n\
            call '@demo/hud:show' (p)\n\
            call '@demo/hud:show' (p) ⊥ pass\n\
        }";
    let parsed = parse(lex_with_locale_pack(source, &EnRoutePack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.expect("program");
    assert!(matches!(program.statements[0].kind, StmtKind::Func(_)));

    let StmtKind::Entry(entry) = &program.statements[1].kind else {
        panic!("expected main");
    };
    let IfBody::Block(block) = &entry.body else {
        panic!("expected block");
    };

    // `open("/tmp")` stays an ordinary function call.
    let StmtKind::Var(p_decl) = &block.statements[0].kind else {
        panic!("expected p decl");
    };
    assert!(matches!(
        p_decl.init.as_ref().expect("p init").kind,
        ExprKind::Call(_)
    ));

    // `open '@demo/db:open' (p)` parses as RouteExpr { is_open: true, .. }.
    let StmtKind::Var(ch_decl) = &block.statements[1].kind else {
        panic!("expected ch decl");
    };
    let ExprKind::Route(open_route) = &ch_decl.init.as_ref().expect("ch init").kind else {
        panic!("expected RouteExpr");
    };
    assert!(open_route.is_open);

    // Statement-initial `call '@demo/hud:show' (p)` parses as RouteExpr { is_open: false, .. }.
    let StmtKind::Expr(stmt_call) = &block.statements[2].kind else {
        panic!("expected expr stmt");
    };
    let ExprKind::Route(direct_call) = &stmt_call.expr.kind else {
        panic!("expected RouteExpr");
    };
    assert!(!direct_call.is_open);

    // `call '@demo/hud:show' (p) ⊥ pass` parses as CallDefault wrapping RouteExpr.
    let StmtKind::Expr(recovered_call) = &block.statements[3].kind else {
        panic!("expected recovered expr stmt");
    };
    let ExprKind::CallDefault(call_default) = &recovered_call.expr.kind else {
        panic!("expected CallDefault");
    };
    assert!(matches!(call_default.call.kind, ExprKind::Route(_)));
}
