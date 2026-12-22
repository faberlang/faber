//! Parser tests for `captura` (`capture`), `purus` (`pure`), and `immutata` (`readonly`)
//! postfix modifiers on `functio` (`fn`), closure literals, and function types, plus
//! retirement diagnostics for `liber` (`free`).

use crate::{ParseErrorKind, ParseResult, parse};
use radix_diagnostics::DiagnosticId;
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
            "kernel" => Some(TokenKind::Nucleum),
            "lambda" => Some(TokenKind::Clausura),
            "if" => Some(TokenKind::Si),
            "else" => Some(TokenKind::Secus),
            "type" => Some(TokenKind::Typus),
            "class" => Some(TokenKind::Genus),
            "interface" => Some(TokenKind::Implendum),
            "return" => Some(TokenKind::Redde),
            "then" => Some(TokenKind::Ergo),
            "do" => Some(TokenKind::Fac),
            _ => None,
        }
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&'static str> {
        match text {
            "let" => Some("sit"),
            "fn" => Some("functio"),
            "kernel" => Some("nucleum"),
            "answer" => Some("responsum"),
            "lambda" => Some("clausura"),
            "if" => Some("si"),
            "else" => Some("secus"),
            "class" => Some("genus"),
            "interface" => Some("implendum"),
            "type" => Some("typus"),
            "return" => Some("redde"),
            "then" => Some("ergo"),
            "do" => Some("fac"),
            "all" => Some("omnia"),
            "batch" => Some("gregatim"),
            "device" => Some("machina"),
            "eligible" => Some("idonea"),
            "capture" => Some("captura"),
            "pure" => Some("purus"),
            "readonly" => Some("immutata"),
            "ref" => Some("de"),
            "static" => Some("generis"),
            "arena" => Some("arena"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        (key == "fac").then_some("do")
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
        parse_ok_en("fn inspect(signed x) readonly → signed { return x }"),
        parse_ok_la("functio inspice(signatus x) immutata → signatus { redde x }"),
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
            "class Reader { fn read() readonly → signed { return 1 } }\ninterface Readable { fn read() readonly → signed }",
        ),
        parse_ok_la(
            "genus Lector { functio lege() immutata → signatus { redde 1 } }\nimplendum Lectum { functio lege() immutata → signatus }",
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
fn parses_pure_on_fn_en_and_la() {
    let en = parse_ok_en("fn magic(signed x) pure → signed { return x + 1 }");
    let program = en.program.expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected fn decl");
    };
    assert!(
        func.modifiers
            .iter()
            .any(|m| matches!(m, FuncModifier::Pure))
    );

    let la = parse_ok_la("functio magica(signatus x) purus → signatus { redde x + 1 }");
    let program = la.program.expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected functio decl");
    };
    assert!(
        func.modifiers
            .iter()
            .any(|m| matches!(m, FuncModifier::Pure))
    );
}

#[test]
fn rejects_capture_on_fn_and_methods_en_and_la() {
    for result in [
        parse_en("fn magic(signed x) capture → signed { return x + 1 }"),
        parse_la("functio magica(signatus x) captura → signatus { redde x + 1 }"),
        parse_en("class C { fn m(signed x) capture → signed { return x } }"),
        parse_la("implendum I { functio m(signatus x) captura → signatus }"),
    ] {
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::CaptureOnFunctionDecl)),
            "expected CaptureOnFunctionDecl, got {:?}",
            result.errors
        );
    }
}

#[test]
fn rejects_retired_free_and_liber_in_all_modifier_slots() {
    for (result, expected_word) in [
        (
            parse_en("fn magic(signed x) free → signed { return x }"),
            "free",
        ),
        (
            parse_la("functio magica(signatus x) liber → signatus { redde x }"),
            "liber",
        ),
        (
            parse_en("let _ f ← fn (signed x) free → signed ∴ x + 1"),
            "free",
        ),
        (
            parse_la("sit _ f ← functio (signatus x) liber → signatus ∴ x + 1"),
            "liber",
        ),
        (parse_en("type F = (signed) free → signed"), "free"),
        (parse_la("typus F = (signatus) liber → signatus"), "liber"),
        (parse_en("type F = (signed) liber → signed"), "liber"),
        (parse_la("typus F = (signatus) free → signatus"), "free"),
    ] {
        let err = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ModifierLiberRetired))
            .unwrap_or_else(|| panic!("expected ModifierLiberRetired, got {:?}", result.errors));
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "word" && arg.value == expected_word),
            "expected word={expected_word}, got {:?}",
            err.args
        );
    }
}

#[test]
fn parses_capture_and_pure_on_closures_en_and_la() {
    let en = parse_ok_en("let _ f ← fn (signed x) capture pure → signed ∴ x + 1");
    let program = en.program.expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var decl");
    };
    let ExprKind::Closure(closure) = &var.init.as_ref().expect("init").kind else {
        panic!("expected closure");
    };
    assert!(closure.is_capturing);
    assert!(closure.is_pure);

    let la = parse_ok_la("sit _ f ← functio (signatus x) purus captura → signatus ∴ x + 1");
    let program = la.program.expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var decl");
    };
    let ExprKind::Closure(closure) = &var.init.as_ref().expect("init").kind else {
        panic!("expected closure");
    };
    assert!(closure.is_capturing);
    assert!(closure.is_pure);
}

#[test]
fn parses_capture_and_pure_on_function_types_en_and_la() {
    let en = parse_ok_en("type F = (signed) capture pure → signed");
    let program = en.program.expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func_ty) = &alias.ty.kind else {
        panic!("expected func type");
    };
    assert!(func_ty.is_capturing);
    assert!(func_ty.is_pure);

    let la = parse_ok_la("typus F = (signatus) captura purus → signatus ⇥ textus");
    let program = la.program.expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func_ty) = &alias.ty.kind else {
        panic!("expected func type");
    };
    assert!(func_ty.is_capturing);
    assert!(func_ty.is_pure);
    assert!(func_ty.err.is_some());
}

#[test]
fn rejects_duplicate_capture_or_pure_on_closure_and_func_type() {
    let dup_closure = parse_en("let _ f ← fn (signed x) pure pure → signed ∴ x");
    assert!(
        dup_closure
            .errors
            .iter()
            .any(|e| e.kind == ParseErrorKind::ModifierDuplicate),
        "expected ModifierDuplicate, got {:?}",
        dup_closure.errors
    );

    let dup_ty = parse_la("typus F = (signatus) captura captura → signatus");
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
fn capture_free_and_pure_remain_usable_as_identifiers() {
    let _ = parse_ok_en(
        "let signed capture ← 1\nlet signed free ← 2\nlet signed pure ← 3\nlet signed sum ← capture + free + pure",
    );
    let _ = parse_ok_la(
        "sit signatus captura ← 1\nsit signatus liber ← 2\nsit signatus purus ← 3\nsit signatus summa ← captura + liber + purus",
    );
}

#[test]
fn parses_readonly_on_closures_and_function_types_en_and_la() {
    let en = parse_ok_en("let _ f ← fn (signed x) readonly → signed ∴ x");
    let program = en.program.expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var decl");
    };
    let ExprKind::Closure(closure) = &var.init.as_ref().expect("init").kind else {
        panic!("expected closure");
    };
    assert!(closure.is_readonly);
    assert!(!closure.is_capturing);
    assert!(!closure.is_pure);

    let la = parse_ok_la("typus F = (signatus) immutata captura → signatus");
    let program = la.program.expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func_ty) = &alias.ty.kind else {
        panic!("expected func type");
    };
    assert!(func_ty.is_readonly);
    assert!(func_ty.is_capturing);
    assert!(!func_ty.is_pure);
}

#[test]
fn rejects_duplicate_readonly_on_closure_and_func_type() {
    let dup_closure = parse_en("let _ f ← fn (signed x) readonly readonly → signed ∴ x");
    assert!(
        dup_closure
            .errors
            .iter()
            .any(|e| e.kind == ParseErrorKind::ModifierDuplicate),
        "expected ModifierDuplicate, got {:?}",
        dup_closure.errors
    );

    let dup_ty = parse_la("typus F = (signatus) immutata immutata → signatus");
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
fn parses_static_on_functions_methods_closures_and_func_types_en_and_la() {
    for result in [
        parse_ok_en(
            "fn decode(signed x) pure static → signed { return x }\nclass Decoder { fn step(signed x) static → signed { return x } }\ninterface Stepper { fn step(signed x) pure static → signed }",
        ),
        parse_ok_la(
            "functio decoda(signatus x) purus generis → signatus { redde x }\ngenus Decodator { functio gradus(signatus x) generis → signatus { redde x } }\nimplendum Graduum { functio gradus(signatus x) purus generis → signatus }",
        ),
    ] {
        let program = result.program.expect("program");
        let StmtKind::Func(func) = &program.statements[0].kind else {
            panic!("expected fn decl");
        };
        assert!(matches!(
            func.modifiers.as_slice(),
            [FuncModifier::Pure, FuncModifier::Static]
        ));
        let StmtKind::Class(class) = &program.statements[1].kind else {
            panic!("expected class decl");
        };
        let ClassMemberKind::Method(method) = &class.members[0].kind else {
            panic!("expected method");
        };
        assert!(matches!(
            method.modifiers.as_slice(),
            [FuncModifier::Static]
        ));
        let StmtKind::Interface(interface) = &program.statements[2].kind else {
            panic!("expected interface decl");
        };
        assert!(matches!(
            interface.methods[0].modifiers.as_slice(),
            [FuncModifier::Pure, FuncModifier::Static]
        ));
    }

    for (closure_src, ty_src, is_en) in [
        (
            "let _ f ← fn (signed x) static pure → signed ∴ x + 1",
            "type F = (signed) readonly pure static → signed",
            true,
        ),
        (
            "sit _ f ← functio (signatus x) generis purus → signatus ∴ x + 1",
            "typus F = (signatus) immutata purus generis → signatus",
            false,
        ),
    ] {
        let closure_res = if is_en {
            parse_ok_en(closure_src)
        } else {
            parse_ok_la(closure_src)
        };
        let program = closure_res.program.expect("program");
        let StmtKind::Var(var) = &program.statements[0].kind else {
            panic!("expected var decl");
        };
        let ExprKind::Closure(closure) = &var.init.as_ref().expect("init").kind else {
            panic!("expected closure");
        };
        assert!(closure.is_static);
        assert!(closure.is_pure);
        assert!(!closure.is_capturing);

        let ty_res = if is_en {
            parse_ok_en(ty_src)
        } else {
            parse_ok_la(ty_src)
        };
        let program = ty_res.program.expect("program");
        let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
            panic!("expected type alias");
        };
        let TypeExprKind::Func(func_ty) = &alias.ty.kind else {
            panic!("expected func type");
        };
        assert!(func_ty.is_readonly);
        assert!(func_ty.is_pure);
        assert!(func_ty.is_static);
        assert!(!func_ty.is_capturing);
    }
}

#[test]
fn rejects_duplicate_static_on_fn_closure_and_func_type() {
    for result in [
        parse_en("fn f(signed x) static static → signed { return x }"),
        parse_la("functio f(signatus x) generis generis → signatus { redde x }"),
        parse_en("class C { fn m() static static → signed { return 1 } }"),
        parse_la("implendum I { functio m() generis generis → signatus }"),
        parse_en("let _ f ← fn (signed x) static static → signed ∴ x"),
        parse_la("typus F = (signatus) generis generis → signatus"),
    ] {
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.kind == ParseErrorKind::ModifierDuplicate),
            "expected ModifierDuplicate, got {:?}",
            result.errors
        );
    }
}

#[test]
fn static_remains_usable_as_identifier_in_en_and_la() {
    let _ = parse_ok_en("let signed static ← 4\nlet signed doubled ← static + static");
    let _ = parse_ok_la("sit signatus generis ← 4\nsit signatus duplex ← generis + generis");
}

#[test]
fn closure_anonymous_fn_three_shapes_and_signatures() {
    for source in [
        "let _ f ← fn () ∴ 1",
        "let _ f ← fn (signed x) → signed { return x }",
        "let _ f ← fn (signed x, signed y) then return x + y",
        "let _ f ← fn () ⇥ signed then return",
        "let _ f ← fn () → signed ⇥ signed ∴ 1",
        "let _ f ← fn (signed x) capture pure → signed ∴ x",
        "let _ f ← fn (signed x) readonly → signed then return x",
        "let _ f ← fn (signed x) static → signed { return x }",
        "let _ f ← fn () ∴ do(1)",
        "let _ f ← fn () ∴ fac(1)",
        "let _ f ← fn () ∴ { \"x\": 1 }",
    ] {
        parse_ok_en(source);
    }
    for source in [
        "sit _ f ← functio () ∴ 1",
        "sit _ f ← functio (signatus x) → signatus { redde x }",
        "sit _ f ← functio (signatus x, signatus y) ergo redde x + y",
        "sit _ f ← functio () ⇥ signatus ergo redde",
        "sit _ f ← functio () → signatus ⇥ signatus ∴ 1",
        "sit _ f ← functio (signatus x) captura purus → signatus ∴ x",
        "sit _ f ← functio (signatus x) immutata → signatus ergo redde x",
        "sit _ f ← functio (signatus x) generis → signatus { redde x }",
        "sit _ f ← functio () ∴ fac(1)",
        "sit _ f ← functio () ∴ do(1)",
        "sit _ f ← functio () ∴ { \"x\": 1 }",
    ] {
        parse_ok_la(source);
    }
}

#[test]
fn closure_anonymous_fn_rejects_statement_after_value_marker() {
    for source in [
        "let _ f ← fn () ∴ do { return 1 }",
        "let _ f ← fn () ∴ do pure { return 1 }",
        "let _ f ← fn () ∴ do { return 1 } while true",
        "let _ f ← fn () ∴ { return 1 }",
        "let _ f ← fn () ∴",
    ] {
        assert!(!parse_en(source).success(), "accepted {source}");
    }
    for source in [
        "sit _ f ← functio () ∴ fac { redde 1 }",
        "sit _ f ← functio () ∴ fac purus { redde 1 }",
        "sit _ f ← functio () ∴ fac { redde 1 } dum verum",
        "sit _ f ← functio () ∴ { redde 1 }",
        "sit _ f ← functio () ∴",
    ] {
        assert!(!parse_la(source).success(), "accepted {source}");
    }
}

#[test]
fn closure_anonymous_fn_wrapper_retirement_has_structured_diagnostic() {
    for (source, latin) in [
        ("let _ f ← fn () ∴ { return 1 }", false),
        ("sit _ f ← functio () ∴ { redde 1 }", true),
    ] {
        let result = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::ClosureBlockBody)),
            "{source}: {:?}",
            result.errors
        );
    }
    for modifier in [
        "",
        "pure ",
        "readonly ",
        "static ",
        "all ",
        "batch ",
        "device ",
        "eligible ",
    ] {
        let source = format!("let _ f ← fn () ∴ do {modifier}{{ return 1 }}");
        let result = parse_en(&source);
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ClosureDoWrapperRetired))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(crate::test_support::has_arg(error, "do", "do"), "{error:?}");
    }
    for modifier in [
        "",
        "purus ",
        "immutata ",
        "generis ",
        "omnia ",
        "gregatim ",
        "machina ",
        "idonea ",
    ] {
        let source = format!("sit _ f ← functio () ∴ fac {modifier}{{ redde 1 }}");
        let result = parse_la(&source);
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ClosureDoWrapperRetired))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            crate::test_support::has_arg(error, "do", "fac"),
            "{error:?}"
        );
    }
    for (source, latin, wrapper) in [
        ("let _ f ← fn () ∴ do { return 1 } while true", false, "do"),
        (
            "sit _ f ← functio () ∴ fac { redde 1 } dum verum",
            true,
            "fac",
        ),
    ] {
        let result = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::ClosureDoWrapperRetired))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert_eq!(error.span.start as usize, source.find(wrapper).unwrap());
    }
}

#[test]
fn closure_string_led_block_is_not_a_json_expression() {
    for (source, latin) in [
        ("let _ f ← fn () ∴ { \"x\" return 1 }", false),
        ("sit _ f ← functio () ∴ { \"x\" redde 1 }", true),
    ] {
        let result = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::ClosureBlockBody)),
            "{source}: {:?}",
            result.errors
        );
    }
    parse_ok_en("let _ f ← fn () ∴ { \"x\": 1 }");
    parse_ok_la("sit _ f ← functio () ∴ { \"x\": 1 }");
}

#[test]
fn closure_retired_heads_have_structured_diagnostic() {
    for (source, latin) in [
        ("let _ f ← lambda signed x: x", false),
        ("let _ f ← apply(() ∴ 1)", false),
        ("let _ f ← apply(0, x ∴ x)", false),
        ("let _ f ← apply(x, y ∴ x)", false),
        ("let _ f ← apply(signed x, signed y capture ∴ x)", false),
        ("let _ f ← apply((x, y) pure ∴ x)", false),
        ("sit _ f ← applica(() ∴ 1)", true),
        ("sit _ f ← applica(0, x ∴ x)", true),
        ("sit _ f ← applica(x, y ∴ x)", true),
        (
            "sit _ f ← applica(signatus x, signatus y captura ∴ x)",
            true,
        ),
        ("sit _ f ← applica((x, y) purus ∴ x)", true),
        ("let _ f ← () ∴ 1", false),
        ("fn make() { return () ∴ 1 }", false),
        ("fn make() { return x ∴ x }", false),
        ("fn make() { return x, y ∴ x }", false),
        ("let _ f ← signed x ∴ x", false),
        ("let _ f ← signed x, signed y capture → signed ∴ x", false),
        ("let _ f ← x ∴ x", false),
        ("let _ f ← x, y ∴ x", false),
        ("let _ f ← x, y pure → signed ∴ x", false),
        ("let _ f ← x pure → signed ∴ x", false),
        ("let _ f ← (x) ∴ x", false),
        ("let _ f ← (x, y) ∴ x", false),
        ("let _ f ← (signed x, signed y) pure → signed ∴ x", false),
        ("let _ f ← (signed x) capture readonly ⇥ signed ∴ x", false),
        ("sit _ f ← clausura signatus x: x", true),
        ("sit _ f ← () ∴ 1", true),
        ("functio facit() { redde () ∴ 1 }", true),
        ("functio facit() { redde x ∴ x }", true),
        ("functio facit() { redde x, y ∴ x }", true),
        ("sit _ f ← signatus x ∴ x", true),
        (
            "sit _ f ← signatus x, signatus y captura → signatus ∴ x",
            true,
        ),
        ("sit _ f ← x ∴ x", true),
        ("sit _ f ← x, y ∴ x", true),
        ("sit _ f ← x, y purus → signatus ∴ x", true),
        ("sit _ f ← x purus → signatus ∴ x", true),
        ("sit _ f ← (x) ∴ x", true),
        ("sit _ f ← (x, y) ∴ x", true),
        (
            "sit _ f ← (signatus x, signatus y) purus → signatus ∴ x",
            true,
        ),
        (
            "sit _ f ← (signatus x) captura immutata ⇥ signatus ∴ x",
            true,
        ),
    ] {
        let result = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::ClosureHeadRetired)),
            "{source}: {:?}",
            result.errors
        );
    }
    for (source, latin) in [
        ("let _ f ← (signed, signed) → signed ∴ 1", false),
        ("let _ f ← () → signed ∴ 1", false),
        ("sit _ f ← (signatus, signatus) → signatus ∴ 1", true),
        ("sit _ f ← () → signatus ∴ 1", true),
    ] {
        let result = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        assert!(
            !result.errors.is_empty(),
            "{source}: expected a syntax error"
        );
        assert!(
            !result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::ClosureHeadRetired)),
            "{source}: {:?}",
            result.errors
        );
    }
    for source in [
        "sit _ x ← (1 + 2)",
        "typus F = (signatus, signatus) → signatus",
        "functio f(signatus x) → signatus ∴ x",
        "functio f() { si value ∴ 1 secus ∴ 2 }",
    ] {
        let result = parse_la(source);
        assert!(
            !result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::ClosureHeadRetired)),
            "{source}: {:?}",
            result.errors
        );
    }
    parse_ok_en("fn f() { if apply(x, y) ∴ 1 else ∴ 0 }");
    parse_ok_la("functio f() { discerne x { casu Ok sit v ∴ v ceterum ∴ 0 } }");
    parse_ok_la("sit _ r ← reducta via summa ex xs sit v ∴ v");
    parse_ok_la("sit _ r ← applica(reducta via summa ex xs sit v ∴ v)");
    for source in [
        "let _ x ← (1 + 2)",
        "let _ x ← apply(x, y)",
        "fn f() { if apply(x, y) ∴ 1 else ∴ 2 }",
        "type F = (signed) → signed",
        "fn f(signed x) → signed ∴ x",
        "fn f() { if value ∴ 1 else ∴ 2 }",
        "fn f() { if (x, y) ∴ 1 else ∴ 2 }",
        "fn f() { if (x) ∴ 1 else ∴ 2 }",
        "fn f() { if x ← y ∴ 1 else ∴ 2 }",
        "let _ f ← (signed, signed) → signed ∴ 1",
        "let _ f ← () → signed ∴ 1",
    ] {
        let result = parse_en(source);
        assert!(
            !result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::ClosureHeadRetired)),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn arena_modifier_parses_on_functions_and_genus_methods_in_en_and_la() {
    for source in [
        "fn f(ref string s) arena → signed { return 0 }",
        "fn f() pure arena → signed { return 0 }",
        "fn f() arena pure → signed { return 0 }",
    ] {
        let parsed = parse_ok_en(source);
        let StmtKind::Func(func) = &parsed.program.as_ref().expect("program").statements[0].kind
        else {
            panic!("expected function declaration for {source}");
        };
        assert!(func.is_arena, "{source}");
    }

    let la = parse_ok_la("functio f(de textus s) arena → signatus { redde 0 }");
    let StmtKind::Func(func) = &la.program.as_ref().expect("program").statements[0].kind else {
        panic!("expected Latin function declaration");
    };
    assert!(func.is_arena);

    let en_class = parse_ok_en("class C { fn m() arena → signed { return 1 } }");
    let StmtKind::Class(class) = &en_class.program.as_ref().expect("program").statements[0].kind
    else {
        panic!("expected class declaration");
    };
    let ClassMemberKind::Method(method) = &class.members[0].kind else {
        panic!("expected method member");
    };
    assert!(method.is_arena);

    let la_class = parse_ok_la("genus C { functio m() purus arena → signatus { redde 1 } }");
    let StmtKind::Class(class) = &la_class.program.as_ref().expect("program").statements[0].kind
    else {
        panic!("expected Latin class declaration");
    };
    let ClassMemberKind::Method(method) = &class.members[0].kind else {
        panic!("expected Latin method member");
    };
    assert!(method.is_arena);

    // Identifiers named `arena` remain valid outside the function modifier slot.
    let _ = parse_ok_en("let signed arena ← 4");
    let _ = parse_ok_la("sit signatus arena ← 4");
}

#[test]
fn arena_modifier_rejects_duplicates_and_disallowed_surfaces_by_code() {
    let dup = parse_en("fn f() arena arena → signed { return 0 }");
    assert!(
        dup.errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::ModifierDuplicate)),
        "expected ModifierDuplicate, got {:?}",
        dup.errors
    );

    let cases: &[(&str, DiagnosticId, bool)] = &[
        (
            "interface I { fn m() arena → signed }",
            DiagnosticId::ArenaOnInterfaceMethod,
            true,
        ),
        (
            "implendum I { functio m() arena → signatus }",
            DiagnosticId::ArenaOnInterfaceMethod,
            false,
        ),
        (
            "kernel k(signed x) arena → signed { return x }",
            DiagnosticId::ArenaOnKernelDecl,
            true,
        ),
        (
            "nucleum k(signatus x) arena → signatus { redde x }",
            DiagnosticId::ArenaOnKernelDecl,
            false,
        ),
        (
            "@ kernel\nfn k(signed x) arena → signed { return x }",
            DiagnosticId::ArenaOnKernelDecl,
            true,
        ),
        (
            "class C { @ kernel\nfn k(signed x) arena → signed { return x } }",
            DiagnosticId::ArenaOnKernelDecl,
            true,
        ),
        (
            "answer 'app:ping' () arena → string { return \"ok\" }",
            DiagnosticId::ArenaOnAnswerDecl,
            true,
        ),
        (
            "responsum 'app:ping' () arena → textus { redde \"ok\" }",
            DiagnosticId::ArenaOnAnswerDecl,
            false,
        ),
        (
            "let _ f ← fn (signed x) arena → signed { return x }",
            DiagnosticId::ArenaOnClosure,
            true,
        ),
        (
            "sit _ f ← functio (signatus x) purus arena → signatus ∴ x",
            DiagnosticId::ArenaOnClosure,
            false,
        ),
        (
            "type F = (signed) arena → signed",
            DiagnosticId::ArenaOnFunctionType,
            true,
        ),
        (
            "typus F = (signatus) purus arena → signatus",
            DiagnosticId::ArenaOnFunctionType,
            false,
        ),
    ];

    for &(source, expected, is_en) in cases {
        let parsed = if is_en {
            parse_en(source)
        } else {
            parse_la(source)
        };
        assert!(
            parsed
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(expected)),
            "{source}: expected {expected:?}, got {:?}",
            parsed.errors
        );
    }
}
