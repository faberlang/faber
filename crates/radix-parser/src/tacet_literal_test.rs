//! Parser coverage for `pass` (`tacet`) as both the payload-free no-op statement
//! and the unit value literal of type `void` (`vacuum`).

use crate::parse;
use crate::test_support::parse_ok_la;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ClosureBody, ExprKind, IfBody, Literal, StmtKind};

struct EnPassPack;

impl KeywordPack for EnPassPack {
    fn pack_id(&self) -> &'static str {
        "en-pass-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "fn" => Some("functio"),
            "let" => Some("sit"),
            "main" => Some("incipit"),
            "pass" => Some("tacet"),
            "when" => Some("ubi"),
            "then" => Some("ergo"),
            "else" => Some("secus"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "void" => Some("vacuum"),
            "bool" => Some("bivalens"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn is_unit_keyword_literal(kind: &ExprKind) -> bool {
    matches!(
        kind,
        ExprKind::KeywordLiteral(lit) if matches!(lit.literal, Literal::Unit)
    )
}

#[test]
fn parses_tacet_in_latin_value_and_statement_positions() {
    let source = "functio act() → vacuum { tacet }\n\
        incipit {\n\
            tacet\n\
            sit vacuum v ← tacet\n\
            act() ⊥ tacet\n\
            ubi verum ergo act() secus tacet\n\
            sit _ f ← functio () → vacuum ∴ tacet\n\
        }";
    let parsed = parse_ok_la(source);
    let program = parsed.program.expect("program");
    let StmtKind::Entry(entry) = &program.statements[1].kind else {
        panic!("expected entry statement");
    };
    let IfBody::Block(block) = &entry.body else {
        panic!("expected entry block");
    };

    assert!(matches!(block.statements[0].kind, StmtKind::Pass(_)));

    let StmtKind::Var(binding) = &block.statements[1].kind else {
        panic!("expected variable declaration");
    };
    let init = binding.init.as_ref().expect("initializer");
    assert!(is_unit_keyword_literal(&init.kind), "{:?}", init.kind);

    let StmtKind::Expr(recovered) = &block.statements[2].kind else {
        panic!("expected expression statement");
    };
    let ExprKind::CallDefault(call_default) = &recovered.expr.kind else {
        panic!("expected CallDefault");
    };
    assert!(
        is_unit_keyword_literal(&call_default.default.kind),
        "{:?}",
        call_default.default.kind
    );

    let StmtKind::Expr(cond) = &block.statements[3].kind else {
        panic!("expected conditional expression statement");
    };
    let ExprKind::Ternary(ternary) = &cond.expr.kind else {
        panic!("expected ternary value conditional");
    };
    assert!(
        is_unit_keyword_literal(&ternary.else_.kind),
        "{:?}",
        ternary.else_.kind
    );

    let StmtKind::Var(closure_binding) = &block.statements[4].kind else {
        panic!("expected closure variable declaration");
    };
    let ExprKind::Closure(closure) = &closure_binding.init.as_ref().expect("closure init").kind
    else {
        panic!("expected closure expression");
    };
    let ClosureBody::Expr(body) = &closure.body else {
        panic!("expected expression closure body");
    };
    assert!(is_unit_keyword_literal(&body.kind), "{:?}", body.kind);
}

#[test]
fn parses_pass_in_english_recovery_and_binding_positions() {
    let source = "fn act() → void { pass }\n\
        main {\n\
            pass\n\
            let void v ← pass\n\
            act() ⊥ pass\n\
            when true then act() else pass\n\
        }";
    let parsed = parse(lex_with_locale_pack(source, &EnPassPack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.expect("program");
    let StmtKind::Entry(entry) = &program.statements[1].kind else {
        panic!("expected entry statement");
    };
    let IfBody::Block(block) = &entry.body else {
        panic!("expected entry block");
    };
    assert!(matches!(block.statements[0].kind, StmtKind::Pass(_)));
    let StmtKind::Var(binding) = &block.statements[1].kind else {
        panic!("expected variable declaration");
    };
    assert!(is_unit_keyword_literal(
        &binding.init.as_ref().expect("init").kind
    ));
}
