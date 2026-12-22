//! AST regressions for the `ubi c ergo a secus b` value conditional and the
//! call-shaped `ubi(...)` head it must not steal from.

use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_syntax::{ExprKind, IfBody, StmtKind, TernaryExpr};

/// Registry-direct Latin reader: every canonical word claims without a pack.
struct LatinPack;

impl KeywordPack for LatinPack {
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

fn parse_clean(source: &str) -> radix_parser::ParseResult {
    parse_clean_in(source, &LatinPack)
}

fn parse_clean_in(source: &str, pack: &dyn KeywordPack) -> radix_parser::ParseResult {
    let result = parse(lex_with_locale_pack(source, pack));
    assert!(result.errors.is_empty(), "{source:?}: {:?}", result.errors);
    result
}

fn statements(program: &radix_parser::ParseResult) -> &[radix_syntax::Stmt] {
    &program
        .program
        .as_ref()
        .expect("a parsed program")
        .statements
}

fn statement(program: &radix_parser::ParseResult, index: usize) -> &radix_syntax::Stmt {
    &statements(program)[index]
}

fn as_ternary(expr: &radix_syntax::Expr) -> &TernaryExpr {
    match &expr.kind {
        ExprKind::Ternary(ternary) => ternary,
        other => panic!("expected a value conditional, found {other:?}"),
    }
}

fn is_call_named(expr: &radix_syntax::Expr, name: &str, interner: &radix_lexer::Interner) -> bool {
    match &expr.kind {
        ExprKind::Call(call) => match &call.callee.kind {
            ExprKind::Ident(ident) => interner.resolve(ident.name) == name,
            _ => false,
        },
        _ => false,
    }
}

fn as_if(stmt: &radix_syntax::Stmt) -> &radix_syntax::IfStmt {
    match &stmt.kind {
        StmtKind::If(if_stmt) => if_stmt,
        other => panic!("expected an if statement, found {other:?}"),
    }
}

#[test]
fn call_shaped_ubi_head_keeps_its_compact_body() {
    // `si ubi(c) ergo scribe 1`: the head calls a binding named `ubi`.
    let program = parse_clean("si ubi(c) ergo scribe 1");
    assert!(is_call_named(
        &as_if(statement(&program, 0)).cond,
        "ubi",
        &program.interner
    ));
    assert!(matches!(
        as_if(statement(&program, 0)).then,
        IfBody::Then(_)
    ));
}

#[test]
fn call_shaped_ubi_head_keeps_a_prefix_conditional_in_its_printed_value() {
    // The printed value is a ternary; the head stays a call.
    for (source, name, pack) in [
        (
            "si ubi(verum) ergo scribe ubi c ergo 1 secus 2",
            "ubi",
            &LatinPack as &dyn KeywordPack,
        ),
        (
            "if when(true) then print when c then 1 else 2",
            "when",
            &EnglishPack,
        ),
    ] {
        let program = parse_clean_in(source, pack);
        let if_stmt = as_if(statement(&program, 0));
        assert!(is_call_named(&if_stmt.cond, name, &program.interner));
        let IfBody::Then(body) = &if_stmt.then else {
            panic!("the compact body belongs to the call head");
        };
        let StmtKind::Output(output) = &body.kind else {
            panic!("expected an output statement, found {:?}", body.kind);
        };
        as_ternary(&output.args[0]);
    }
}

#[test]
fn prefix_conditional_head_takes_the_braced_body() {
    for (source, pack) in [
        (
            "si ubi (c) ergo a secus b { tacet }",
            &LatinPack as &dyn KeywordPack,
        ),
        ("if when (c) then a else b { print 1 }", &EnglishPack),
    ] {
        let program = parse_clean_in(source, pack);
        let if_stmt = as_if(statement(&program, 0));
        let ternary = as_ternary(&if_stmt.cond);
        assert!(matches!(ternary.cond.kind, ExprKind::Paren(_)));
        assert!(matches!(if_stmt.then, IfBody::Block(_)));
        assert!(if_stmt.else_.is_none());
    }
}

#[test]
fn unparenthesized_prefix_head_takes_the_braced_body() {
    let program = parse_clean("si ubi c ergo a secus b { tacet }");
    let if_stmt = as_if(statement(&program, 0));
    as_ternary(&if_stmt.cond);
    assert!(matches!(if_stmt.then, IfBody::Block(_)));
}

#[test]
fn elif_heads_follow_the_same_rule() {
    for (call_source, prefix_source, name, pack) in [
        (
            "si a { tacet } sin ubi(c) ergo scribe 1",
            "si a { tacet } sin ubi (c) ergo x secus y { tacet }",
            "ubi",
            &LatinPack as &dyn KeywordPack,
        ),
        (
            "if a { print 0 } elif when(c) then print 1",
            "if a { print 0 } elif when (c) then x else y { print 1 }",
            "when",
            &EnglishPack,
        ),
    ] {
        let call_head = parse_clean_in(call_source, pack);
        let Some(radix_syntax::ElseClause::ElseIf { stmt, .. }) =
            as_if(statement(&call_head, 0)).else_.as_ref()
        else {
            panic!("expected an else-if tail");
        };
        assert!(is_call_named(&stmt.cond, name, &call_head.interner));
        assert!(matches!(stmt.then, IfBody::Then(_)));

        let ternary_head = parse_clean_in(prefix_source, pack);
        let Some(radix_syntax::ElseClause::ElseIf { stmt, .. }) =
            as_if(statement(&ternary_head, 0)).else_.as_ref()
        else {
            panic!("expected an else-if tail");
        };
        as_ternary(&stmt.cond);
        assert!(matches!(stmt.then, IfBody::Block(_)));
    }
}

#[test]
fn call_named_ubi_does_not_scan_into_the_next_statement() {
    for (source, name, pack) in [
        (
            "scribe ubi(x)\nsi c ergo scribe 1",
            "ubi",
            &LatinPack as &dyn KeywordPack,
        ),
        ("print when(x)\nif c then print 1", "when", &EnglishPack),
    ] {
        let program = parse_clean_in(source, pack);
        let [output, next] = statements(&program) else {
            panic!("two statements expected");
        };
        let StmtKind::Output(statement) = &output.kind else {
            panic!("expected an output statement, found {:?}", output.kind);
        };
        assert!(is_call_named(&statement.args[0], name, &program.interner));
        assert!(matches!(next.kind, StmtKind::If(_)));
    }
}

#[test]
fn prefix_conditional_fills_whole_expression_slots() {
    // Initializer: both arms admit arithmetic without grouping.
    let program = parse_clean("sit _ x ← ubi c ergo a + 1 secus b + 1");
    let StmtKind::Var(binding) = &statement(&program, 0).kind else {
        panic!(
            "expected a binding, found {:?}",
            statement(&program, 0).kind
        );
    };
    let ternary = as_ternary(binding.init.as_ref().unwrap());
    assert!(matches!(ternary.then.kind, ExprKind::Binary(_)));
    assert!(matches!(ternary.else_.kind, ExprKind::Binary(_)));

    // Argument and `elif` head.
    let program = parse_clean("f(ubi c ergo a secus b)");
    let StmtKind::Expr(expr_stmt) = &statement(&program, 0).kind else {
        panic!("expected an expression statement");
    };
    let ExprKind::Call(call) = &expr_stmt.expr.kind else {
        panic!("expected a call");
    };
    as_ternary(&call.args[0].value);

    let program = parse_clean("si a { tacet } sin ubi c ergo a secus b { tacet }");
    let Some(radix_syntax::ElseClause::ElseIf { stmt, .. }) =
        as_if(statement(&program, 0)).else_.as_ref()
    else {
        panic!("expected an else-if tail");
    };
    as_ternary(&stmt.cond);
}

#[test]
fn grouped_conditional_is_a_tighter_binary_operand() {
    for (source, left_is_conditional) in [
        ("a et (ubi c ergo 1 secus 2)", false),
        ("(ubi c ergo 1.0 secus 2.0) * k", true),
    ] {
        let program = parse_clean(source);
        let StmtKind::Expr(statement) = &statement(&program, 0).kind else {
            panic!("expected an expression statement");
        };
        let ExprKind::Binary(binary) = &statement.expr.kind else {
            panic!("expected a binary operand, found {:?}", statement.expr.kind);
        };
        let (left, right) = (binary.lhs.as_ref(), binary.rhs.as_ref());
        fn grouped(operand: &radix_syntax::Expr) -> &TernaryExpr {
            match &operand.kind {
                ExprKind::Paren(inner) => as_ternary(inner),
                other => panic!("expected a grouped conditional, found {other:?}"),
            }
        }
        if left_is_conditional {
            grouped(left);
            assert!(!matches!(right.kind, ExprKind::Ternary(_)));
        } else {
            grouped(right);
            assert!(!matches!(left.kind, ExprKind::Ternary(_)));
        }
    }
}

#[test]
fn nesting_is_refused_in_every_position_and_spelling() {
    for source in [
        "sit _ x ← ubi (ubi c ergo 1 secus 2) ergo a secus b",
        "sit _ x ← ubi c ergo f(g(ubi d ergo a secus b)) secus e",
        "sit _ x ← ubi (c ✓ 1 ✗ 2) ergo a secus b",
        "sit _ x ← ubi c ergo (d ✓ 1 ✗ 2) secus b",
        "sit _ x ← ubi c ergo a secus ubi d ergo e secus f",
        "sit _ x ← c ✓ (ubi d ergo e secus f) ✗ b",
        "sit _ x ← c ✓ a ✗ ubi d ergo e secus f",
    ] {
        let result = parse(lex_with_locale_pack(source, &LatinPack));
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.diagnostic_id == Some(DiagnosticId::ConditionalNested)),
            "{source:?}: expected conditional_nested, got {:?}",
            result.errors
        );
    }
}

#[test]
fn glyph_and_retired_spellings_keep_their_behaviour() {
    let program = parse_clean("sit _ x ← c ✓ a ✗ b");
    let StmtKind::Var(binding) = &statement(&program, 0).kind else {
        panic!("expected a binding");
    };
    as_ternary(binding.init.as_ref().unwrap());

    for (source, id) in [
        (
            "sit _ x ← c ? a : b",
            DiagnosticId::ConditionalQuestionColonRemoved,
        ),
        (
            "sit _ x ← c yields a else b",
            DiagnosticId::ConditionalSicRemoved,
        ),
    ] {
        let result = parse(lex_with_locale_pack(source, &LatinPack));
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.diagnostic_id == Some(id)),
            "{source:?}: expected {id:?}, got {:?}",
            result.errors
        );
    }
}

#[test]
fn prefix_conditional_without_else_is_reported() {
    let result = parse(lex_with_locale_pack("sit _ x ← ubi c ergo a", &LatinPack));
    assert!(!result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn call_head_probe_keeps_prefix_conditionals_in_arguments() {
    // The argument of the call still starts a conditional; the head stays a call.
    let program = parse_clean("si ubi(ubi c ergo a secus b) ergo scribe 1");
    let if_stmt = as_if(statement(&program, 0));
    let ExprKind::Call(call) = &if_stmt.cond.kind else {
        panic!("expected a call head, found {:?}", if_stmt.cond.kind);
    };
    assert!(is_call_named(&if_stmt.cond, "ubi", &program.interner));
    as_ternary(&call.args[0].value);
    assert!(matches!(if_stmt.then, IfBody::Then(_)));

    let program = parse_clean("si a { tacet } sin ubi(ubi c ergo a secus b) ergo scribe 1");
    let Some(radix_syntax::ElseClause::ElseIf { stmt, .. }) =
        as_if(statement(&program, 0)).else_.as_ref()
    else {
        panic!("expected an else-if tail");
    };
    assert!(is_call_named(&stmt.cond, "ubi", &program.interner));
    assert!(matches!(stmt.then, IfBody::Then(_)));

    // A `si` inside the probed body owns its own head probe; the outer bar is
    // put back around it and neither head turns into a conditional.
    let program = parse_clean("si ubi(c) ergo si ubi(d) ergo scribe 1");
    let outer = as_if(statement(&program, 0));
    assert!(is_call_named(&outer.cond, "ubi", &program.interner));
    let IfBody::Then(body) = &outer.then else {
        panic!("the compact body belongs to the outer call head");
    };
    let StmtKind::If(inner) = &body.kind else {
        panic!("expected a nested if statement, found {:?}", body.kind);
    };
    assert!(is_call_named(&inner.cond, "ubi", &program.interner));
}

#[test]
fn ungrouped_conditional_in_a_tighter_operand_asks_for_parentheses() {
    for source in [
        "sit _ x ← verum et ubi c ergo 1 secus 2",
        "sit _ x ← ¬ ubi c ergo 1 secus 2",
        "sit _ x ← k * ubi c ergo 1.0 secus 2.0",
        "scribe verum et ubi (c) ergo 1 secus 2",
        "si verum et ubi (c) ergo a secus b { tacet }",
    ] {
        let result = parse(lex_with_locale_pack(source, &LatinPack));
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.diagnostic_id == Some(DiagnosticId::ConditionalUngrouped)),
            "{source:?}: expected conditional_ungrouped, got {:?}",
            result.errors
        );
    }
}

#[test]
fn ordinary_ubi_name_or_call_stays_an_operand() {
    for (source, call_operand) in [
        ("scribe verum et ubi(x)", true),
        ("scribe verum et ubi", false),
        ("scribe non ubi(x)", true),
    ] {
        let program = parse_clean(source);
        let StmtKind::Output(output) = &statement(&program, 0).kind else {
            panic!(
                "expected an output statement, found {:?}",
                statement(&program, 0).kind
            );
        };
        let operand = match &output.args[0].kind {
            ExprKind::Unary(unary) => unary.operand.as_ref(),
            ExprKind::Binary(binary) => binary.rhs.as_ref(),
            _ => unreachable!(),
        };
        assert_eq!(
            is_call_named(operand, "ubi", &program.interner),
            call_operand,
            "{source}"
        );
    }

    // These compact heads have ordinary calls, not value conditionals.
    parse_clean("si ubi(c) ergo scribe 1");
    parse_clean("si a { tacet } sin ubi(c) ergo scribe 1");
}

fn long_addition(terms: usize) -> String {
    format!("c{}", " + 1".repeat(terms))
}

#[test]
fn discarded_ubi_probes_refund_their_fold_charges() {
    // The declined tier probe parsed the 300-fold argument; the kept parse needs
    // 500 of the 512 folds, so an unrefunded probe would report the expression long.
    parse_clean(&format!(
        "sit _ y ← ubi({}){}",
        long_addition(300),
        " + 1".repeat(200)
    ));

    // The declined call-shaped head probe parsed the 400-fold condition once; the
    // kept prefix head parses it a second time within the same budget.
    parse_clean(&format!(
        "si ubi({}) ergo a secus b {{ tacet }}",
        long_addition(400)
    ));
}

struct EnglishPack;

impl KeywordPack for EnglishPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        Some(match text {
            "if" => "si",
            "elif" => "sin",
            "then" => "ergo",
            "else" => "secus",
            "when" => "ubi",
            "and" => "et",
            "print" => "nota",
            "true" => "verum",
            _ => return None,
        })
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

#[test]
fn compact_english_body_delimiter_does_not_turn_a_tight_call_into_a_conditional() {
    let source = "if ready and when(x) then print when c then 1 else 2\nelse then print 3";
    let program = parse(lex_with_locale_pack(source, &EnglishPack));
    assert!(program.errors.is_empty(), "{:?}", program.errors);
    let branch = as_if(statement(&program, 0));
    let ExprKind::Binary(and) = &branch.cond.kind else {
        panic!("expected conjunction in the statement head");
    };
    assert!(is_call_named(&and.rhs, "when", &program.interner));
    let IfBody::Then(body) = &branch.then else {
        panic!("expected a compact body");
    };
    let StmtKind::Output(output) = &body.kind else {
        panic!("expected a print statement");
    };
    as_ternary(&output.args[0]);
    assert!(matches!(
        branch.else_,
        Some(radix_syntax::ElseClause::Stmt { .. })
    ));
}

#[test]
fn a_nested_statement_owns_its_else_in_a_call_headed_compact_body() {
    let source = "if when(x) then if c { print 1 } else { print 2 }";
    let program = parse(lex_with_locale_pack(source, &EnglishPack));
    assert!(program.errors.is_empty(), "{:?}", program.errors);
    let outer = as_if(statement(&program, 0));
    assert!(is_call_named(&outer.cond, "when", &program.interner));
    assert!(outer.else_.is_none());
    let IfBody::Then(body) = &outer.then else {
        panic!("expected a compact body");
    };
    assert!(matches!(
        as_if(body).else_,
        Some(radix_syntax::ElseClause::Block { .. })
    ));
}

#[test]
fn prefix_separator_does_not_turn_a_tight_call_into_a_nested_conditional() {
    let program = parse_clean("scribe ubi c et ubi(x) ergo 1 secus 2");
    let StmtKind::Output(output) = &statement(&program, 0).kind else {
        panic!("expected an output statement");
    };
    let ExprKind::Binary(and) = &as_ternary(&output.args[0]).cond.kind else {
        panic!("expected conjunction in the value condition");
    };
    assert!(is_call_named(&and.rhs, "ubi", &program.interner));
}

#[test]
fn prefix_conditionals_fill_both_transfer_operands() {
    let program = parse_clean("ubi c ergo a secus b ⇇ ubi d ergo e secus f");
    let StmtKind::Expr(statement) = &statement(&program, 0).kind else {
        panic!("expected an expression statement");
    };
    let ExprKind::CopyInto(transfer) = &statement.expr.kind else {
        panic!("expected a transfer");
    };
    as_ternary(&transfer.target);
    as_ternary(&transfer.value);
}

#[test]
fn rejected_call_head_does_not_keep_bindings_from_its_body() {
    // The compact call reading sees a binding named `nihil` but has no valid
    // tail. The prefix reading does not declare that binding. The bare spelling
    // in the next initializer must therefore still be diagnosed as retired.
    let source =
        "si ubi(c) ergo sit signatus nihil ← 1 secus stray { tacet }\nsit _ result ← nihil";
    let result = parse(lex_with_locale_pack(source, &LatinPack));
    let last = source.rfind("nihil").unwrap();
    assert!(
        result.errors.iter().any(|error| {
            error.span.start as usize == last
                && error.diagnostic_id == Some(DiagnosticId::RetiredNullValueSpelling)
        }),
        "{:?}",
        result.errors
    );
}

#[test]
fn complete_call_head_beats_the_prefix_even_with_several_tight_calls() {
    // `{}` can also be a JSON literal, but here the whole call-headed `if`
    // parses, so the brace pair belongs to the statement's else arm.
    let program = parse_clean_in(
        "if when(a) and when(b) and when(c) then action() else {}",
        &EnglishPack,
    );
    let branch = as_if(statement(&program, 0));
    let ExprKind::Binary(outer) = &branch.cond.kind else {
        panic!("expected conjunction in the statement head");
    };
    let ExprKind::Binary(inner) = &outer.lhs.kind else {
        panic!("expected a second conjunction");
    };
    for call in [&inner.lhs, &inner.rhs, &outer.rhs] {
        assert!(is_call_named(call, "when", &program.interner));
    }
    assert!(matches!(
        branch.else_,
        Some(radix_syntax::ElseClause::Block { .. })
    ));
}
