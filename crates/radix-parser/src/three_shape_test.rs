//! Compact bodies use ordinary return statements and retain their owners.
use crate::{parse, test_support::parse_program_la};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ElseClause, ExprKind, IfBody, StmtKind};

struct English;
impl KeywordPack for English {
    fn pack_id(&self) -> &'static str {
        "en-three-shape"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, word: &str) -> Option<&str> {
        match word {
            "fn" => Some("functio"),
            "kernel" => Some("nucleum"),
            "relaxed" => Some("laxus"),
            "class" => Some("genus"),
            "switch" => Some("elige"),
            "guard" => Some("custodi"),
            "errors" => Some("errata"),
            "pure" => Some("purus"),
            "if" => Some("si"),
            "else" => Some("secus"),
            "elif" => Some("sin"),
            "return" => Some("redde"),
            "false" => Some("falsum"),
            "true" => Some("verum"),
            "and" => Some("et"),
            "then" => Some("ergo"),
            "while" => Some("dum"),
            "for" => Some("itera"),
            "from" => Some("ex"),
            "reduce" => Some("reducta"),
            "sort" => Some("ordinata"),
            "via" => Some("via"),
            "sum" => Some("summa"),
            "asc" => Some("ascendens"),
            "carry" => Some("fer"),
            "as" => Some("ut"),
            "at" => Some("apud"),
            "thread" => Some("filum"),
            "let" => Some("sit"),
            "catch" => Some("cape"),
            "case" => Some("casu"),
            "default" => Some("ceterum"),
            "match" => Some("discerne"),
            "print" => Some("nota"),
            _ => None,
        }
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}

#[test]
fn three_shape_contextual_return_and_clause_ownership() {
    for (source, english) in [
        (
            "fn f(bool return, bool x) → bool { if x ∴ return else ∴ false }",
            true,
        ),
        (
            "functio f(bivalens redde, bivalens x) → bivalens { si x ∴ redde secus ∴ falsum }",
            false,
        ),
    ] {
        let parsed = if english {
            parse(lex_with_locale_pack(source, &English))
        } else {
            parse_program_la(source)
        };
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
        let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!("function")
        };
        let StmtKind::If(branch) = &f.body.as_ref().unwrap().statements[0].kind else {
            panic!("if")
        };
        let IfBody::Then(stmt) = &branch.then else {
            panic!("body")
        };
        let StmtKind::Return(ret) = &stmt.kind else {
            panic!("return")
        };
        let ExprKind::Ident(name) = &ret.value.as_ref().unwrap().kind else {
            panic!("expected identifier return value")
        };
        assert_eq!(
            parsed.interner.resolve(name.name),
            if english { "return" } else { "redde" }
        );
        assert!(matches!(branch.else_, Some(ElseClause::Stmt { .. })));
    }
}

#[test]
fn three_shape_expressions_and_declarations() {
    for source in [
        "functio f(bivalens redde, bivalens x) → bivalens { si x ∴ redde et x secus ∴ falsum }",
        "functio f(signatus x) → signatus ∴ x * 2",
        "functio f(signatus x) ergo nota x",
        "functio f() { itera ∞ dum verum ∴ obj.value }",
        "functio f() { si verum ∴ secus {} }",
        "functio f() { si verum ∴ f() sin falsum ∴ 2 secus ∴ 0 }",
        "functio f() { elige x { casu 1 ∴ 2 ceterum ∴ 0 } }",
        "functio f() { custodi { si verum ∴ 1 } }",
        "functio f() { itera ex xs sit x ∴ x }",
        "functio f() { sit _ g ← functio (signatus x) ∴ x + 1 }",
        "functio f() { discerne x { casu Ok sit v ∴ v ceterum ∴ 0 } }",
        "functio f() { si verum ∴ x cape e { nota e } secus ∴ 0 }",
    ] {
        let result = parse_program_la(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
}

#[test]
fn three_shape_payload_and_illegal_slot_diagnostics() {
    for source in [
        "functio f() { si verum ∴ nota \"yes\" }",
        "functio f() { si verum ∴ secus ∴ 0 }",
        "functio f() { si verum ∴ }",
        "functio f() ∴ nota x",
    ] {
        let result = parse_program_la(source);
        assert!(!result.success(), "{source}");
        assert!(
            !result
                .errors
                .iter()
                .any(|e| e.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ThereforeWrongContext)),
            "{source}: {:?}",
            result.errors
        );
    }
    let english = parse(lex_with_locale_pack(
        "fn f() { if true ∴ print x }",
        &English,
    ));
    assert!(
        english
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExpectedExpression)),
        "{:?}",
        english.errors
    );
    let result = parse_program_la("functio f() { ∴ 1 }");
    assert!(
        result.errors.iter().any(
            |e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ThereforeWrongContext)
        )
    );
}

#[test]
fn three_shape_loop_sort_ownership_and_bodyless() {
    let source = "functio f() { itera ex (ordinata via ascendens ex xs) sit x ∴ x }";
    let parsed = parse_program_la(source);
    assert!(parsed.success(), "{:?}", parsed.errors);
    let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let StmtKind::For(loop_) = &f.body.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    assert!(matches!(loop_.body, IfBody::Then(_)));
    for source in ["functio f()", "functio f() ∴ 1", "functio f() ergo redde"] {
        let parsed = crate::parse_with_options(
            radix_lexer::lex(source),
            crate::ParseOptions {
                allow_bodyless_functions: true,
                ..Default::default()
            },
        );
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
        let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        assert_eq!(f.body.is_some(), source != "functio f()");
    }
}

#[test]
fn three_shape_kernel_method_and_binary() {
    for source in [
        "nucleum f(signatus x) laxus → signatus ∴ x",
        "nucleum f(f32 x) errata e laxus → f32 ⇥ textus ∴ x",
        "@ nondum \"later\"\nfunctio f() → signatus ∴ 1",
        "genus C { functio f(signatus x) → signatus ∴ x }",
        "functio f(bivalens redde, bivalens x) → bivalens { si x ∴ redde et x secus ∴ falsum }",
    ] {
        let parsed = parse_program_la(source);
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
    }
    for (source, english) in [
        (
            "fn f(bool return, bool x) → bool { if x ∴ return and x else ∴ false }",
            true,
        ),
        (
            "functio f(bivalens redde, bivalens x) → bivalens { si x ∴ redde et x secus ∴ falsum }",
            false,
        ),
    ] {
        let parsed = if english {
            parse(lex_with_locale_pack(source, &English))
        } else {
            parse_program_la(source)
        };
        assert!(parsed.success(), "{:?}", parsed.errors);
        let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let StmtKind::If(branch) = &f.body.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let IfBody::Then(stmt) = &branch.then else {
            panic!()
        };
        let StmtKind::Return(ret) = &stmt.kind else {
            panic!()
        };
        assert!(matches!(
            ret.value.as_ref().unwrap().kind,
            ExprKind::Binary(_)
        ));
    }
}

#[test]
fn three_shape_english_clauses_and_void_return() {
    for source in [
        "fn f() { if true ∴ obj.value catch e { print e } else ∴ 0 }",
        "fn f() { if true ∴ return(false) elif false ∴ 1 else ∴ 0 }",
        "fn f() { switch x { case 1 ∴ 2 default ∴ 0 } }",
        "fn f() { guard { if true ∴ 1 } }",
        "fn f(signed x) pure → signed ⇥ string ∴ x",
        "kernel f(f32 x) errors e relaxed → f32 ⇥ string ∴ x",
        "fn f() { for ∞ while true ∴ g() }",
        "fn f() { for from xs let x ∴ x }",
        "fn f() { match x { case Ok let v ∴ v default ∴ 0 } }",
        "fn f() then return",
        "kernel f(signed x) relaxed → signed ∴ x",
        "class C { fn f(signed x) → signed ∴ x }",
        "fn f() { let _ x ← fn (signed v) ∴ v + 1 }",
    ] {
        let parsed = parse(lex_with_locale_pack(source, &English));
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
    }
    let parsed = parse(lex_with_locale_pack("fn f() then return", &English));
    let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    assert!(matches!(
        f.body.as_ref().unwrap().statements[0].kind,
        StmtKind::Return(radix_syntax::ReturnStmt { value: None })
    ));
}

#[test]
fn three_shape_catch_attachment_and_sort_loop_guard() {
    for (source, english) in [
        (
            "fn f() { if true ∴ 1 catch e { print e } else ∴ 0 catch e { print e } }",
            true,
        ),
        (
            "functio f() { si verum ∴ 1 cape e { nota e } secus ∴ 0 cape e { nota e } }",
            false,
        ),
    ] {
        let parsed = if english {
            parse(lex_with_locale_pack(source, &English))
        } else {
            parse_program_la(source)
        };
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
        let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let StmtKind::If(branch) = &f.body.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        assert!(branch.catch.is_some());
        assert!(matches!(
            branch.else_,
            Some(ElseClause::Stmt { catch: Some(_), .. })
        ));
    }
    let parsed =
        parse_program_la("functio f() { itera ex ordinata via ascendens ex xs sit x ∴ x }");
    assert!(
        parsed.errors.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopSourceSortReduceUnbound)),
        "{:?}",
        parsed.errors
    );
}

#[test]
fn three_shape_nested_reduction_enclosing_binders_and_clauses() {
    for source in [
        "sit _ r ← ordinata via ascendens ex reducta via summa ex xs sit v ∴ v sit x ∴ x",
        "sit _ r ← scan via summa ex reducta via summa ex xs sit v ∴ v apud [i] filum lane sit x ∴ x",
        "sit _ r ← reducta ex xs fer reducta via summa ex xs sit v ∴ v ut acc sit x ∴ acc + x",
        "sit _ r ← reducta via summa ex reducta via summa ex xs sit v ∴ v pro key filum lane sit x ∴ x",
    ] {
        let parsed = parse_program_la(source);
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
        let StmtKind::Var(var) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!("variable")
        };
        match &var.init.as_ref().unwrap().kind {
            ExprKind::Sort(sort) => {
                assert!(sort.body.is_some());
                assert!(matches!(sort.source.kind, ExprKind::Reduce(_)));
            }
            ExprKind::Scan(scan) => assert!(matches!(scan.source.kind, ExprKind::Reduce(_))),
            ExprKind::CarriedReduce(carry) => {
                assert!(matches!(carry.init.kind, ExprKind::Reduce(_)))
            }
            ExprKind::Reduce(reduce) => {
                assert!(reduce.body.is_some());
                assert!(reduce.group.is_some());
            }
            _ => panic!("outer binder"),
        }
    }
    for source in [
        "let _ r ← sort via asc from reduce via sum from xs let v ∴ v let x ∴ x",
        "let _ r ← reduce from xs carry reduce via sum from xs let v ∴ v as acc let x ∴ acc + x",
    ] {
        let parsed = parse(lex_with_locale_pack(source, &English));
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
    }
    let bad = parse_program_la("sit _ r ← reducta via summa ex xs sit v ∴ nota \"yes\"");
    assert!(!bad.success(), "statement payload must be rejected");
}
