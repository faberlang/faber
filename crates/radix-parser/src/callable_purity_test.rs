//! Parser tests for `liber` (`free`) and `purus` (`pure`) postfix modifiers
//! on `functio` (`fn`), closure literals, and function types.

use crate::{ParseErrorKind, ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex, lex_with_locale_pack};
use radix_syntax::{ClassMemberKind, ExprKind, FuncModifier, StmtKind, TypeExprKind};

struct EnPurityPack;

impl KeywordPack for EnPurityPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, text: &str) -> Option<TokenKind> {
        match text {
            "let" => Some(TokenKind::Sit),
            "fn" => Some(TokenKind::Functio),
            "type" => Some(TokenKind::Typus),
            "class" => Some(TokenKind::Genus),
            "interface" => Some(TokenKind::Implendum),
            "return" => Some(TokenKind::Redde),
            _ => None,
        }
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&'static str> {
        match text {
            "let" => Some("sit"),
            "fn" => Some("functio"),
            "class" => Some("genus"),
            "interface" => Some("implendum"),
            "type" => Some("typus"),
            "return" => Some("redde"),
            "free" => Some("liber"),
            "pure" => Some("purus"),
            "readonly" => Some("immutata"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnPurityPack))
}

fn parse_ok_en(source: &str) -> ParseResult {
    let result = parse_en(source);
    assert!(
        result.success(),
        "expected en parse success: {:?}",
        result.errors
    );
    result
}

fn parse_la(source: &str) -> ParseResult {
    parse(lex(source))
}

fn parse_ok_la(source: &str) -> ParseResult {
    let result = parse_la(source);
    assert!(
        result.success(),
        "expected la parse success: {:?}",
        result.errors
    );
    result
}

#[test]
fn parses_readonly_function_modifier_en_and_la() {
    for result in [
        parse_ok_en("fn inspect(int x) readonly → int { return x }"),
        parse_ok_la("functio inspice(numerus x) immutata → numerus { redde x }"),
    ] {
        let program = result.program.expect("program");
        let StmtKind::Func(func) = &program.statements[0].kind else {
            panic!("expected function declaration");
        };
        assert!(matches!(
            func.modifiers.as_slice(),
            [FuncModifier::Unchanged]
        ));
    }
}

#[test]
fn parses_readonly_method_modifiers_en_and_la() {
    for result in [
        parse_ok_en(
            "class Reader { fn read() readonly → int { return 1 } }\ninterface Readable { fn read() readonly → int }",
        ),
        parse_ok_la(
            "genus Lector { functio lege() immutata → numerus { redde 1 } }\nimplendum Lectum { functio lege() immutata → numerus }",
        ),
    ] {
        let program = result.program.expect("program");
        let StmtKind::Class(class) = &program.statements[0].kind else {
            panic!("expected class declaration");
        };
        let ClassMemberKind::Method(method) = &class.members[0].kind else {
            panic!("expected method");
        };
        assert!(matches!(
            method.modifiers.as_slice(),
            [FuncModifier::Unchanged]
        ));
        let StmtKind::Interface(interface) = &program.statements[1].kind else {
            panic!("expected interface declaration");
        };
        assert!(matches!(
            interface.methods[0].modifiers.as_slice(),
            [FuncModifier::Unchanged]
        ));
    }
}

#[test]
fn parses_free_and_pure_on_fn_en_and_la() {
    let en = parse_ok_en("fn magic(int x) free pure → int { return x + 1 }");
    let program = en.program.expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected fn decl");
    };
    assert!(
        func.modifiers
            .iter()
            .any(|m| matches!(m, FuncModifier::Free))
    );
    assert!(
        func.modifiers
            .iter()
            .any(|m| matches!(m, FuncModifier::Pure))
    );

    let la = parse_ok_la("functio magica(numerus x) liber purus → numerus { redde x + 1 }");
    let program = la.program.expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected functio decl");
    };
    assert!(
        func.modifiers
            .iter()
            .any(|m| matches!(m, FuncModifier::Free))
    );
    assert!(
        func.modifiers
            .iter()
            .any(|m| matches!(m, FuncModifier::Pure))
    );
}

#[test]
fn parses_free_and_pure_on_closures_en_and_la() {
    let en = parse_ok_en("let _ f ← (int x) free pure → int ∴ x + 1");
    let program = en.program.expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var decl");
    };
    let ExprKind::Closure(closure) = &var.init.as_ref().expect("init").kind else {
        panic!("expected closure");
    };
    assert!(closure.is_free);
    assert!(closure.is_pure);

    let la = parse_ok_la("sit _ f ← (numerus x) purus liber → numerus ∴ x + 1");
    let program = la.program.expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var decl");
    };
    let ExprKind::Closure(closure) = &var.init.as_ref().expect("init").kind else {
        panic!("expected closure");
    };
    assert!(closure.is_free);
    assert!(closure.is_pure);
}

#[test]
fn parses_free_and_pure_on_function_types_en_and_la() {
    let en = parse_ok_en("type F = (int) free pure → int");
    let program = en.program.expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func_ty) = &alias.ty.kind else {
        panic!("expected func type");
    };
    assert!(func_ty.is_free);
    assert!(func_ty.is_pure);

    let la = parse_ok_la("typus F = (numerus) liber purus → numerus ⇥ textus");
    let program = la.program.expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func_ty) = &alias.ty.kind else {
        panic!("expected func type");
    };
    assert!(func_ty.is_free);
    assert!(func_ty.is_pure);
    assert!(func_ty.err.is_some());
}

#[test]
fn rejects_duplicate_free_or_pure_on_closure_and_func_type() {
    let dup_closure = parse_en("let _ f ← (int x) pure pure → int ∴ x");
    assert!(
        dup_closure
            .errors
            .iter()
            .any(|e| e.kind == ParseErrorKind::ModifierDuplicate),
        "expected ModifierDuplicate, got {:?}",
        dup_closure.errors
    );

    let dup_ty = parse_la("typus F = (numerus) liber liber → numerus");
    assert!(
        dup_ty
            .errors
            .iter()
            .any(|e| e.kind == ParseErrorKind::ModifierDuplicate),
        "expected ModifierDuplicate, got {:?}",
        dup_ty.errors
    );
}

#[test]
fn free_and_pure_remain_usable_as_identifiers() {
    let _ = parse_ok_en("let int free ← 1\nlet int pure ← 2\nlet int sum ← free + pure");
    let _ = parse_ok_la(
        "sit numerus liber ← 1\nsit numerus purus ← 2\nsit numerus summa ← liber + purus",
    );
}

#[test]
fn parses_readonly_on_closures_and_function_types_en_and_la() {
    let en = parse_ok_en("let _ f ← (int x) readonly → int ∴ x");
    let program = en.program.expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var decl");
    };
    let ExprKind::Closure(closure) = &var.init.as_ref().expect("init").kind else {
        panic!("expected closure");
    };
    assert!(closure.is_readonly);
    assert!(!closure.is_free);
    assert!(!closure.is_pure);

    let la = parse_ok_la("typus F = (numerus) immutata liber → numerus");
    let program = la.program.expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func_ty) = &alias.ty.kind else {
        panic!("expected func type");
    };
    assert!(func_ty.is_readonly);
    assert!(func_ty.is_free);
    assert!(!func_ty.is_pure);
}

#[test]
fn rejects_duplicate_readonly_on_closure_and_func_type() {
    let dup_closure = parse_en("let _ f ← (int x) readonly readonly → int ∴ x");
    assert!(
        dup_closure
            .errors
            .iter()
            .any(|e| e.kind == ParseErrorKind::ModifierDuplicate),
        "expected ModifierDuplicate, got {:?}",
        dup_closure.errors
    );

    let dup_ty = parse_la("typus F = (numerus) immutata immutata → numerus");
    assert!(
        dup_ty
            .errors
            .iter()
            .any(|e| e.kind == ParseErrorKind::ModifierDuplicate),
        "expected ModifierDuplicate, got {:?}",
        dup_ty.errors
    );
}
