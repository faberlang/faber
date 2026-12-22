//! Parser tests for the binding words: `let`/`sit` (typed run-time name),
//! `const`/`fixum` (compile-time only), `mut`/`varia` (writable name) and the
//! `ref`/`de` local.
//!
//! Contract: a run-time `const T x ← e` and the old English `var` spelling are
//! parsed whole and reported as PARSE010 `runtime_const_retired` and
//! `var_retired` (args `keyword` as written, `name`). A typed `let T x ← e`
//! and the inferred `let _ x ← e` both parse as an immutable local; the
//! type-omitted `let x ← e` (and `mut x`, `ref x`, `const x`) is PARSE010
//! `binding_type_slot_required` (args `keyword`, `name`). A `ref` local
//! is a writable-name cell read through the `ref` access view; a missing
//! initializer, a `copy`/`own` marker and a pattern each have a named issue.
//! Tests identify diagnostics by issue and args, never by message text.

use crate::test_support::{has_arg, parse_ok_la, parse_program_la};
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{
    AstMutability as Mutability, BinOp, BindingPattern, ExprKind, StmtKind, TypeMode,
};

/// English surface for the words these tests use.
struct EnBindingPack;

impl KeywordPack for EnBindingPack {
    fn pack_id(&self) -> &'static str {
        "en-binding-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "const" => Some("fixum"),
            "let" => Some("sit"),
            "mut" => Some("varia"),
            "ref" => Some("de"),
            "copy" => Some("copy"),
            "own" => Some("own"),
            "fn" => Some("functio"),
            "class" => Some("genus"),
            "and" => Some("et"),
            "or" => Some("aut"),
            "true" => Some("verum"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "signed").then_some("signatus")
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnBindingPack))
}

fn body(statement: &str) -> String {
    format!("fn f() → signed {{\n    {statement}\n    return 0\n}}")
}

/// The single error with this issue, asserted for `keyword` and `name`.
fn assert_issue(
    result: &ParseResult,
    id: radix_diagnostics::DiagnosticId,
    keyword: &str,
    name: Option<&str>,
) {
    let matching = result
        .errors
        .iter()
        .filter(|err| err.diagnostic_id == Some(id))
        .collect::<Vec<_>>();
    assert_eq!(
        matching.len(),
        1,
        "expected one {id:?}: {:?}",
        result.errors
    );
    assert!(has_arg(matching[0], "keyword", keyword), "{matching:?}");
    if let Some(name) = name {
        assert!(has_arg(matching[0], "name", name), "{matching:?}");
    }
}

fn first_local(result: &ParseResult) -> &radix_syntax::VarDecl {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected a function, got {:?}", program.statements[0].kind);
    };
    let block = func.body.as_ref().expect("body");
    match &block.statements[0].kind {
        StmtKind::Var(decl) => decl,
        other => panic!("expected a local declaration, got {other:?}"),
    }
}

#[test]
fn runtime_const_is_retired_in_latin() {
    let result = parse_program_la(&body("fixum signatus x ← 5"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::RuntimeConstRetired,
        "fixum",
        Some("x"),
    );
}

#[test]
fn runtime_const_is_retired_in_english_and_names_the_pack_spelling() {
    let result = parse_en(&body("const signed x ← 5"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::RuntimeConstRetired,
        "const",
        Some("x"),
    );
}

#[test]
fn deferred_runtime_const_is_retired_too() {
    let result = parse_en(&body("const signed x"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::RuntimeConstRetired,
        "const",
        Some("x"),
    );
}

#[test]
fn compile_time_const_still_parses() {
    let _ = parse_ok_la("fixum signatus LIMES = 4 * 1024");
    let result = parse_en(&body("const signed LIMIT = 10"));
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn typed_let_is_an_immutable_local_with_a_type() {
    let result = parse_en(&body("let signed x ← 5"));
    assert!(result.success(), "{:?}", result.errors);
    let decl = first_local(&result);
    assert_eq!(decl.mutability, Mutability::Immutable);
    assert!(decl.ty.is_some(), "a typed let carries its type");
}

#[test]
fn inferred_let_writes_the_underscore_slot() {
    let result = parse_en(&body("let _ x ← 5"));
    assert!(result.success(), "{:?}", result.errors);
    let decl = first_local(&result);
    assert_eq!(decl.mutability, Mutability::Immutable);
    assert!(matches!(
        decl.ty.as_ref().expect("inferred slot").kind,
        radix_syntax::TypeExprKind::Infer
    ));
}

#[test]
fn every_binding_word_infers_through_the_underscore_slot() {
    for statement in [
        "let _ x ← 5",
        "mut _ x ← 5",
        "ref _ x ← head",
        "const _ X = 5",
    ] {
        let result = parse_en(&body(statement));
        assert!(result.success(), "{statement}: {:?}", result.errors);
        assert!(
            matches!(
                first_local(&result).ty.as_ref().expect("slot").kind,
                radix_syntax::TypeExprKind::Infer
            ),
            "{statement}"
        );
    }
    for statement in [
        "sit _ x ← 5",
        "varia _ x ← 5",
        "de _ x ← head",
        "fixum _ X = 5",
    ] {
        let result = parse_program_la(&format!(
            "functio f() → signatus {{\n    {statement}\n    redde 0\n}}"
        ));
        assert!(result.success(), "{statement}: {:?}", result.errors);
    }
}

#[test]
fn a_declaration_without_a_type_slot_is_named() {
    for (statement, keyword, name) in [
        ("let x ← 5", "let", "x"),
        ("let x", "let", "x"),
        ("mut x ← 5", "mut", "x"),
        ("ref x ← head", "ref", "x"),
        ("const X = 5", "const", "X"),
        ("let x ↤ s", "let", "x"),
    ] {
        let result = parse_en(&body(statement));
        assert_issue(
            &result,
            radix_diagnostics::DiagnosticId::BindingTypeSlotRequired,
            keyword,
            Some(name),
        );
    }
    for (statement, keyword, name) in [
        ("sit x ← 5", "sit", "x"),
        ("sit x", "sit", "x"),
        ("varia x ← 5", "varia", "x"),
        ("de x ← head", "de", "x"),
        ("fixum X = 5", "fixum", "X"),
    ] {
        let result = parse_program_la(&format!(
            "functio f() → signatus {{\n    {statement}\n    redde 0\n}}"
        ));
        assert_issue(
            &result,
            radix_diagnostics::DiagnosticId::BindingTypeSlotRequired,
            keyword,
            Some(name),
        );
    }
}

#[test]
fn a_binder_takes_no_type_slot() {
    // Binders (iteration, `ex` extraction, match arms, sort and reduce
    // bodies) are bound to a thing that already carries the type: they write
    // no type slot and are never `binding_type_slot_required`.
    for source in [
        "itera ex xs sit x { tacet }",
        "itera ab 0‥3 varia i { tacet }",
        "ex punctum sit x, y",
        "sit [a, b] ← pair",
        "discerne x {\n    casu Circulus sit r cum Quadratum sit a, b { tacet }\n}",
        "sit lista<signatus> ys ← ordinata via ascendens ex xs sit p { redde [p] }",
        "sit _ n ← reducta via summa ex xs apud [i] sit s { redde s }",
    ] {
        let result = parse_program_la(&binder_body_la(source));
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
    let english = parse_en(&binder_body("for range 0‥3 let i { tacet }"));
    assert!(
        !english.errors.iter().any(|err| crate::test_support::has_id(
            err,
            radix_diagnostics::DiagnosticId::BindingTypeSlotRequired
        )),
        "{:?}",
        english.errors
    );
}

#[test]
fn typed_let_may_defer_its_initializer() {
    let result = parse_en(&body("let signed x"));
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn a_lone_mode_word_after_let_is_the_missing_slot_name() {
    let result = parse_en(&body("let copy ← 1"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::BindingTypeSlotRequired,
        "let",
        Some("copy"),
    );
    let result = parse_en(&body("let _ copy ← 1"));
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn old_var_spelling_is_retired_and_parsed_as_mut() {
    let result = parse_en(&body("var signed x ← 5"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::VarRetired,
        "var",
        Some("x"),
    );
    assert_eq!(first_local(&result).mutability, Mutability::Mutable);
}

#[test]
fn untyped_old_var_spelling_surfaces_var_retired_without_cascading() {
    for source in ["var x ← 5", "var x = 5", "var x: signed ← 5"] {
        let result = parse_en(&body(source));
        assert_eq!(
            result.errors.len(),
            1,
            "{source}: expected single VarRetired, got {:?}",
            result.errors
        );
        assert_issue(
            &result,
            radix_diagnostics::DiagnosticId::VarRetired,
            "var",
            Some("x"),
        );
        assert_eq!(first_local(&result).mutability, Mutability::Mutable);
    }
    // `var` remains a legal ordinary identifier when not opening a binding.
    let assign = parse_en(&body("mut signed var ← 1\n    var ← 2"));
    assert!(assign.success(), "{:?}", assign.errors);
    let cross_line = parse_en(&body(
        "let signed var ← 1\n    mut signed x ← 0\n    var\n    x ← 5",
    ));
    assert!(cross_line.success(), "{:?}", cross_line.errors);
}

#[test]
fn typed_retired_var_ascii_eq_recovers_both_bindings() {
    let source = body("var signed x = 1\n    var y ← 2");
    let result = parse_en(&source);
    let retired = result
        .errors
        .iter()
        .filter(|err| err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::VarRetired))
        .collect::<Vec<_>>();
    assert_eq!(retired.len(), 2, "{:?}", result.errors);
    assert_eq!(result.errors.len(), 2, "{:?}", result.errors);
    for (err, name) in retired.iter().zip(["x", "y"]) {
        assert!(has_arg(err, "keyword", "var"), "{err:?}");
        assert!(has_arg(err, "name", name), "{err:?}");
        assert_eq!(
            &source[err.span.start as usize..err.span.end as usize],
            "var",
            "{name}"
        );
    }
    assert!(retired[0].span.start < retired[1].span.start);
    assert!(
        !result.errors.iter().any(|err| {
            err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MutCompileTimeInitializer)
        }),
        "{:?}",
        result.errors
    );

    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected a function");
    };
    let block = func.body.as_ref().expect("body");
    let bindings = block
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            StmtKind::Var(decl) => Some(decl),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(bindings.len(), 2, "{:?}", block.statements);
    for (decl, name) in bindings.iter().zip(["x", "y"]) {
        let BindingPattern::Ident(ident) = &decl.binding else {
            panic!("expected a name, got {:?}", decl.binding);
        };
        assert_eq!(result.interner.resolve(ident.name), name);
        assert_eq!(decl.mutability, Mutability::Mutable);
        assert!(!decl.compile_time);
        assert!(decl.init.is_some());
    }
    assert!(bindings[0].ty.is_some());
}

#[test]
fn retired_var_does_not_consume_infix_boolean_statements() {
    for (source, op) in [
        ("let bool var ← true\n    var and true", BinOp::And),
        ("let bool var ← true\n    var or true", BinOp::Or),
    ] {
        let result = parse_en(&body(source));
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().expect("program");
        let StmtKind::Func(func) = &program.statements[0].kind else {
            panic!("expected a function");
        };
        let block = func.body.as_ref().expect("body");
        let StmtKind::Expr(expr) = &block.statements[1].kind else {
            panic!(
                "{source}: expected an expression statement, got {:?}",
                block.statements[1].kind
            );
        };
        let ExprKind::Binary(binary) = &expr.expr.kind else {
            panic!(
                "{source}: expected a binary expression, got {:?}",
                expr.expr.kind
            );
        };
        assert_eq!(binary.op, op, "{source}");
    }

    for source in ["var signed x ← 1", "var x ← 1"] {
        let result = parse_en(&body(source));
        assert_issue(
            &result,
            radix_diagnostics::DiagnosticId::VarRetired,
            "var",
            Some("x"),
        );
    }
}

#[test]
fn mut_is_the_writable_local() {
    let result = parse_en(&body("mut signed x ← 5"));
    assert!(result.success(), "{:?}", result.errors);
    assert_eq!(first_local(&result).mutability, Mutability::Mutable);
}

#[test]
fn ref_local_reads_through_a_place() {
    let result = parse_en(&body("ref signed cur ← head"));
    assert!(result.success(), "{:?}", result.errors);
    let decl = first_local(&result);
    assert_eq!(decl.mutability, Mutability::Mutable, "the name re-points");
    let ty = decl.ty.as_ref().expect("ref local type");
    assert_eq!(ty.mode, Some(TypeMode::Ref));
}

#[test]
fn a_lone_ref_stays_an_identifier() {
    let result = parse_en(&body("ref ← 1"));
    assert!(
        !result.errors.iter().any(|err| crate::test_support::has_id(
            err,
            radix_diagnostics::DiagnosticId::RefLocalRequiresInitializer
        )),
        "{:?}",
        result.errors
    );
}

#[test]
fn ref_local_without_an_initializer_is_named() {
    let result = parse_en(&body("ref signed cur"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::RefLocalRequiresInitializer,
        "ref",
        None,
    );
}

#[test]
fn ref_local_with_a_value_marker_is_named() {
    let result = parse_en(&body("ref signed cur ← copy head"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::RefLocalValueMarker,
        "ref",
        None,
    );
}

#[test]
fn ref_local_cannot_destructure() {
    let result = parse_en(&body("ref signed [a, b] ← head"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::RefLocalRequiresName,
        "ref",
        None,
    );
}

// BINDER POSITIONS
//
// Iteration binders, `ex` extraction, match-arm bindings, sort/reduce bodies
// and destructuring heads take `let`/`mut`. The retired `const` binder is
// `binder_fixum_retired`, and `ref` is `ref_binder_refused`; both parse whole
// as an immutable binder so recovery resumes after the head.

fn binder_body(statement: &str) -> String {
    body(&format!("{statement}\n    tacet"))
}

/// Latin body: `body` spells the English surface.
fn binder_body_la(statement: &str) -> String {
    format!("functio f() → signatus {{\n    {statement}\n    tacet\n    redde 0\n}}")
}

#[test]
fn let_and_mut_binders_parse_in_every_binder_position() {
    for source in [
        "itera ex xs sit x { tacet }",
        "itera ex xs varia x { tacet }",
        "itera ab 0‥3 sit i { tacet }",
        "ex punctum sit x, y",
        "ex punctum varia x, y",
        "sit [a, b] ← pair",
        "varia {a, b} ← pair",
        "sit lista<signatus> ys ← ordinata via ascendens ex xs sit p { redde [p] }",
        "sit signatus n ← reducta via summa ex xs apud [i] sit s { redde s }",
    ] {
        let result = parse_program_la(&binder_body_la(source));
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
}

#[test]
fn a_const_binder_is_retired_in_each_binder_position() {
    for source in [
        "itera ex xs fixum x { tacet }",
        "ex punctum fixum x, y",
        "fixum [a, b] ← pair",
        "fixum {a, b} ← pair",
        "sit lista<signatus> ys ← ordinata via ascendens ex xs fixum p { redde [p] }",
        "sit signatus n ← reducta via summa ex xs apud [i] fixum s { redde s }",
    ] {
        let result = parse_program_la(&binder_body_la(source));
        assert_issue(
            &result,
            radix_diagnostics::DiagnosticId::BinderConstRetired,
            "fixum",
            None,
        );
    }
}

#[test]
fn a_const_binder_in_a_match_arm_is_retired() {
    let source = "discerne x {\n    casu Punctum fixum a, b { tacet }\n}";
    let result = parse_program_la(&binder_body_la(source));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::BinderConstRetired,
        "fixum",
        None,
    );
}

#[test]
fn a_const_binder_is_retired_in_english() {
    let result = parse_en(&binder_body("const [a, b] ← pair"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::BinderConstRetired,
        "const",
        None,
    );
}

#[test]
fn a_ref_binder_is_refused() {
    for source in ["itera ex xs de x { tacet }", "ex punctum de x, y"] {
        let result = parse_program_la(&binder_body_la(source));
        assert_issue(
            &result,
            radix_diagnostics::DiagnosticId::RefBinderRefused,
            "de",
            None,
        );
    }
}

#[test]
fn a_let_binder_pattern_list_keeps_the_cum_separator_law() {
    let source = "discerne x {\n    casu Circulus sit r cum Quadratum sit a, b { tacet }\n}";
    let result = parse_program_la(&binder_body_la(source));
    assert!(result.success(), "{:?}", result.errors);
    let comma = "discerne x {\n    casu Circulus sit r, Quadratum sit a { tacet }\n}";
    let result = parse_program_la(&binder_body_la(comma));
    assert!(
        result.errors.iter().any(|err| crate::test_support::has_id(
            err,
            radix_diagnostics::DiagnosticId::MatchPatternCommaRetired
        )),
        "{:?}",
        result.errors
    );
}

// Genus field modifiers take the binding words: `let`/`sit` is the read-only
// field, `mut`/`varia` the writable one, `generis` stays per-type. The retired
// `const`/`fixum` field word is `PARSE010 field_fixum_retired` and `ref`/`de`
// is `PARSE010 ref_field_refused`; both are recorded and read as the read-only
// modifier so recovery resumes after the field.

fn field_modifiers(result: &ParseResult) -> Vec<Option<radix_syntax::FieldModifier>> {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Class(class) = &program.statements[0].kind else {
        panic!("expected class declaration");
    };
    class
        .members
        .iter()
        .filter_map(|member| match &member.kind {
            radix_syntax::ClassMemberKind::Field(field) => Some(field.modifier),
            radix_syntax::ClassMemberKind::ConstSize { .. } => None,
            radix_syntax::ClassMemberKind::Method(_) => None,
        })
        .collect()
}

#[test]
fn let_and_mut_field_modifiers_parse_in_english_and_latin() {
    use radix_syntax::FieldModifier::{Let, Mut};
    let english = parse_en("class P {\n    let signed x\n    mut signed y = 3\n}\n");
    assert!(english.success(), "{:?}", english.errors);
    assert_eq!(field_modifiers(&english), vec![Some(Let), Some(Mut)]);
    let latin = parse_program_la("genus P {\n    sit signatus x\n    varia signatus y = 3\n}\n");
    assert!(latin.success(), "{:?}", latin.errors);
    assert_eq!(field_modifiers(&latin), vec![Some(Let), Some(Mut)]);
}

#[test]
fn a_const_field_modifier_is_the_type_level_constant() {
    let english = parse_en("class P {\n    const signed X = 4\n}\n");
    assert!(english.success(), "{:?}", english.errors);
    assert_eq!(
        field_modifiers(&english),
        vec![Some(radix_syntax::FieldModifier::Const)]
    );
    let latin = parse_program_la("genus P {\n    fixum signatus X = 1\n    varia signatus y\n}\n");
    assert!(latin.success(), "{:?}", latin.errors);
}

#[test]
fn a_ref_field_modifier_is_refused() {
    let english = parse_en("class P {\n    ref signed x\n}\n");
    assert_issue(
        &english,
        radix_diagnostics::DiagnosticId::RefFieldRefused,
        "ref",
        None,
    );
    let latin = parse_program_la("genus P {\n    de signatus x\n}\n");
    assert_issue(
        &latin,
        radix_diagnostics::DiagnosticId::RefFieldRefused,
        "de",
        None,
    );
}

#[test]
fn a_retired_field_word_followed_by_a_modifier_is_a_repeat() {
    for source in [
        "genus P {\n    fixum varia signatus x\n}\n",
        "genus P {\n    sit fixum signatus x\n}\n",
        "genus P {\n    de varia signatus x\n}\n",
    ] {
        let result = parse_program_la(source);
        assert!(
            result.errors.iter().any(|err| crate::test_support::has_id(
                err,
                radix_diagnostics::DiagnosticId::FieldModifierRepeated
            )),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn en_let_mut_names_the_paired_introducers_and_keeps_the_writable_reading() {
    let result = parse_en(&body("let mut bool loud ← false"));
    assert_issue(
        &result,
        radix_diagnostics::DiagnosticId::CombinedBindingIntroducers,
        "let mut",
        None,
    );
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CombinedBindingIntroducers)
        })
        .unwrap();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "writable" && arg.value == "mut")
    );
    let local = first_local(&result);
    assert_eq!(local.mutability, Mutability::Mutable);
}
