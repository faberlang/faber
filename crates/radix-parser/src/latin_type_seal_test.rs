//! Locale sealing for type names: Latin is a locale pack like every other, so
//! a non-Latin source may not spell a type with its canonical Latin word.
//!
//! The pack here mimics the `en` surface (pack-authoritative, no Latin
//! fallback). The same words stay legal in a `la` (registry-direct) file, and
//! a user type that shares a Latin type word is an ordinary name.

use super::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

struct EnLikePack(&'static str);

impl KeywordPack for EnLikePack {
    fn pack_id(&self) -> &'static str {
        self.0
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "const" => Some("fixum"),
            "let" => Some("sit"),
            "fn" => Some("functio"),
            "implements" => Some("implet"),
            "genus" | "class" => Some("genus"),
            "is" => Some("est"),
            "match" => Some("discerne"),
            "case" => Some("casu"),
            "return" => Some("redde"),
            "mut" => Some("varia"),
            "print" => Some("nota"),
            "for" => Some("itera"),
            "from" => Some("ex"),
            "if" => Some("si"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "functio" => Some("fn"),
            "sit" => Some("let"),
            "varia" => Some("mut"),
            "redde" => Some("return"),
            "si" => Some("if"),
            "nota" => Some("print"),
            "itera" => Some("for"),
            "ex" => Some("from"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "int" => Some("numerus"),
            "list" => Some("lista"),
            "none" => Some("nihil"),
            "range" => Some("intervallum"),
            "sparse" => Some("sparsa"),
            _ => None,
        }
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        [
            ("numerus", "int"),
            ("lista", "list"),
            ("nihil", "none"),
            ("intervallum", "range"),
            ("sparsa", "sparse"),
        ]
        .into_iter()
        .map(|(latin, surface)| (latin.to_owned(), surface.to_owned()))
        .collect()
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnLikePack("en")))
}

fn wrong_locale_types(result: &ParseResult) -> Vec<String> {
    result
        .errors
        .iter()
        .filter(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleType)
        })
        .map(|error| {
            error
                .args
                .iter()
                .find(|arg| arg.name == "type")
                .map(|arg| arg.value.clone())
                .unwrap_or_default()
        })
        .collect()
}

fn wrong_locale_keywords(result: &ParseResult) -> Vec<(String, String)> {
    result
        .errors
        .iter()
        .filter(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword)
        })
        .map(|error| {
            let value = |name| {
                error
                    .args
                    .iter()
                    .find(|arg| arg.name == name)
                    .map(|arg| arg.value.clone())
                    .unwrap_or_default()
            };
            (value("keyword"), value("expected"))
        })
        .collect()
}

fn assert_sealed(source: &str, word: &str) {
    let result = parse_en(source);
    assert_eq!(
        wrong_locale_types(&result),
        vec![word.to_owned()],
        "en file `{source}` must reject Latin `{word}`: {:?}",
        result.errors
    );
}

fn assert_latin_accepts(source: &str) {
    let result = crate::test_support::parse_program_la(source);
    assert!(
        result.success(),
        "la file `{source}` must accept Latin type words: {:?}",
        result.errors
    );
}

#[test]
fn en_file_names_the_reader_spelling_for_latin_function_keyword() {
    let result = parse_en("functio f() → int { return 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("functio".to_owned(), "fn".to_owned())],
        "foreign function declaration should carry its en spelling: {:?}",
        result.errors
    );
}

#[test]
fn en_file_names_the_reader_spelling_for_latin_statement_keyword() {
    let result = parse_en("fn f() { sit int value ← 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("sit".to_owned(), "let".to_owned())],
        "foreign binding statement should carry its en spelling: {:?}",
        result.errors
    );
}

#[test]
fn en_file_names_other_latin_statement_keywords() {
    for (source, keyword, expected) in [
        ("fn f() { varia int value ← 1 }", "varia", "mut"),
        ("fn f() { redde 1 }", "redde", "return"),
        ("fn f() { si value {} }", "si", "if"),
        ("fn f() { itera from xs let x {} }", "itera", "for"),
        ("fn f() { nota 1 }", "nota", "print"),
    ] {
        let result = parse_en(source);
        assert_eq!(
            wrong_locale_keywords(&result),
            vec![(keyword.to_owned(), expected.to_owned())],
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn other_pack_ids_do_not_enable_english_keyword_hints() {
    // Even packs with the very same spellings as en remain pack-authoritative:
    // diagnostics must key off the reader ID, not a guessed language surface.
    for id in ["zh-Hans", "zh-Hant", "vi", "ar", "hi", "th-TH", "custom"] {
        for source in [
            "functio f() → int { return 1 }",
            "fn f() { sit int value ← 1 }",
            "fn f() { for ex xs let x {} }",
        ] {
            let result = parse(lex_with_locale_pack(source, &EnLikePack(id)));
            assert!(
                wrong_locale_keywords(&result).is_empty(),
                "reader {id} must keep its existing diagnostics for `{source}`: {:?}",
                result.errors
            );
        }
    }
}

#[test]
fn en_file_names_the_reader_spelling_for_latin_loop_mode_in_a_keyword_slot() {
    let result = parse_en("fn f() { for ex xs let x {} }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("ex".to_owned(), "from".to_owned())],
        "foreign loop mode should carry its en spelling: {:?}",
        result.errors
    );
}

#[test]
fn latin_keyword_looking_binding_remains_an_ordinary_identifier() {
    let result = parse_en("fn f() { let int functio ← 1\n print functio }");
    assert!(
        wrong_locale_keywords(&result).is_empty(),
        "a Latin-looking local name is not a keyword outside keyword position: {:?}",
        result.errors
    );
    assert!(
        result.success(),
        "ordinary identifier should parse: {:?}",
        result.errors
    );
}

#[test]
fn latin_keyword_looking_type_can_start_a_construction_statement() {
    let result = parse_en(
        "class nota { let int value }
fn f() { nota { value = 1 } }",
    );
    assert!(
        result.success(),
        "user type construction is not a foreign keyword: {:?}",
        result.errors
    );
}

#[test]
fn user_named_latin_keyword_call_is_not_a_wrong_locale_statement() {
    let result = parse_en("fn f() { functio() }");
    assert!(
        wrong_locale_keywords(&result).is_empty(),
        "a call-shaped identifier remains an expression: {:?}",
        result.errors
    );
}

#[test]
fn en_file_rejects_latin_primitive_type_name() {
    assert_sealed("const numerus x = 1", "numerus");
}

#[test]
fn en_file_rejects_latin_collection_type_name() {
    assert_sealed("fn f(lista<int> xs) { }", "lista");
}

#[test]
fn en_file_rejects_latin_null_type_in_union() {
    assert_sealed("fn f(int ∪ nihil v) { }", "nihil");
}

#[test]
fn en_file_rejects_latin_tuple_type() {
    assert_sealed("fn f(iuncta<int, int> p) { }", "iuncta");
}

#[test]
fn en_file_rejects_latin_intervallum_type() {
    let result = parse_en("fn f(intervallum<int> i) { }");
    assert_eq!(
        wrong_locale_types(&result),
        vec!["intervallum".to_owned()],
        "en file must reject Latin `intervallum`: {:?}",
        result.errors
    );
    assert_eq!(
        expected_of(&result).as_deref(),
        Some("range"),
        "`intervallum` must point at `range`"
    );
}

#[test]
fn en_file_rejects_latin_sparsa_type() {
    let result = parse_en("fn f(sparsa<f32, [2, 3]> s) { }");
    assert_eq!(
        wrong_locale_types(&result),
        vec!["sparsa".to_owned()],
        "en file must reject Latin `sparsa`: {:?}",
        result.errors
    );
    assert_eq!(
        expected_of(&result).as_deref(),
        Some("sparse"),
        "`sparsa` must point at `sparse`"
    );
}

#[test]
fn en_file_names_its_own_spelling_in_the_diagnostic() {
    let result = parse_en("const numerus x = 1");
    let expected = result
        .errors
        .iter()
        .flat_map(|error| error.args.iter())
        .find(|arg| arg.name == "expected")
        .map(|arg| arg.value.clone());
    assert_eq!(expected.as_deref(), Some("int"));
}

#[test]
fn en_file_accepts_its_own_type_spellings() {
    let result = parse_en("const int x = 1\nfn f(list<int> xs, int ∪ none v) { }");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn en_file_accepts_english_range_and_sparse_type_spellings() {
    let result = parse_en("fn f(range<int> r, sparse<f32, [2, 3]> s) { }");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn la_file_accepts_latin_type_words() {
    assert_latin_accepts("fixum numerus x = 1");
    assert_latin_accepts("functio f(lista<numerus> xs) { }");
    assert_latin_accepts("functio f(numerus ∪ nihil v) { }");
    assert_latin_accepts("functio f(iuncta<numerus, numerus> p) { }");
}

#[test]
fn user_type_named_like_a_latin_type_word_is_not_rejected() {
    let result = parse_en("genus copia { }\nfn f(copia c) { }");
    assert!(
        wrong_locale_types(&result).is_empty(),
        "declared type `copia` must stay an ordinary name: {:?}",
        result.errors
    );
}

fn expected_of(result: &ParseResult) -> Option<String> {
    result
        .errors
        .iter()
        .flat_map(|error| error.args.iter())
        .find(|arg| arg.name == "expected")
        .map(|arg| arg.value.clone())
}

#[test]
fn en_file_rejects_latin_null_type_in_union_est_and_casu_forms() {
    let forms = [
        "fn f(int ∪ nihil v) { }",
        "fn f(int ∪ none v) { return v is nihil }",
        "fn f(int ∪ none v) { match v { case nihil { } } }",
    ];
    for source in forms {
        let result = parse_en(source);
        assert_eq!(
            wrong_locale_types(&result),
            vec!["nihil".to_owned()],
            "en file `{source}` must reject Latin `nihil`: {:?}",
            result.errors
        );
        assert_eq!(
            expected_of(&result).as_deref(),
            Some("none"),
            "`{source}` must point at `none`"
        );
    }
}

#[test]
fn la_file_accepts_latin_null_type_in_union_est_and_casu_forms() {
    assert_latin_accepts("functio f(numerus ∪ nihil v) { }");
    assert_latin_accepts("functio f(numerus ∪ nihil v) { redde v est nihil }");
    assert_latin_accepts("functio f(numerus ∪ nihil v) { discerne v { casu nihil { } } }");
}

#[test]
fn en_file_keeps_latin_type_words_as_expression_names() {
    for word in ["ratio", "valor", "lista", "numerus"] {
        let source = format!(
            "mut int {word} ← 1\nprint {word}\n{word} ← 2\nconst int y = {word} + 1\nf({word})\nprint {word}\n\n{word} ← 3\nprint {word}"
        );
        let result = parse_en(&source);
        assert!(
            wrong_locale_types(&result).is_empty(),
            "en file `{source}` must read `{word}` as a name: {:?}",
            result.errors
        );
    }
}

#[test]
fn en_file_still_rejects_the_same_words_in_a_type_slot() {
    for word in ["valor", "lista", "numerus"] {
        let source = format!("mut int {word} ← 1\nprint {word}\n{word} ← 2\nconst {word} y = 1");
        let result = parse_en(&source);
        assert_eq!(
            wrong_locale_types(&result),
            vec![word.to_owned()],
            "en file `{source}` must reject `{word}` in a type slot: {:?}",
            result.errors
        );
    }
}

#[test]
fn en_file_rejects_latin_type_pattern_and_la_file_accepts_it() {
    assert_sealed("fn f(int v) { match v { case numerus { } } }", "numerus");
    assert_latin_accepts("functio f(numerus v) { discerne v { casu numerus { } } }");
}

#[test]
fn en_builtin_types_preserve_authored_identifiers_alongside_typed_head() {
    use radix_syntax::{GenericArgExpr, StmtKind, SyntaxBuiltinTypeHead, TypeExprKind};

    let result = parse_en("fn f(int a, list<int> xs, int ∪ none v) { }");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Func(func) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected func");
    };

    let TypeExprKind::Named(int_name, _) = &func.params[0].ty.kind else {
        panic!("expected named int");
    };
    assert_eq!(result.interner.resolve(int_name.name), "int");
    assert_eq!(
        func.params[0].ty.builtin_head,
        Some(SyntaxBuiltinTypeHead::Integer)
    );

    let TypeExprKind::Named(list_name, list_args) = &func.params[1].ty.kind else {
        panic!("expected named list");
    };
    assert_eq!(result.interner.resolve(list_name.name), "list");
    assert_eq!(
        func.params[1].ty.builtin_head,
        Some(SyntaxBuiltinTypeHead::List)
    );
    let GenericArgExpr::Type(elem_ty) = &list_args[0] else {
        panic!("expected list element type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem_ty.kind else {
        panic!("expected named int");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "int");
    assert_eq!(elem_ty.builtin_head, Some(SyntaxBuiltinTypeHead::Integer));

    let TypeExprKind::Union(members) = &func.params[2].ty.kind else {
        panic!("expected union");
    };
    let TypeExprKind::Named(none_name, _) = &members[1].kind else {
        panic!("expected named none");
    };
    assert_eq!(result.interner.resolve(none_name.name), "none");
    assert_eq!(members[1].builtin_head, Some(SyntaxBuiltinTypeHead::Null));
}

#[test]
fn function_generic_shadows_latin_type_only_in_its_scope() {
    let result = parse_en(
        "fn identity<numerus>(numerus x) → numerus { return x }\nfn other(numerus x) {}\n",
    );
    assert_eq!(wrong_locale_types(&result), vec!["numerus"]);
}

#[test]
fn generic_names_scope_bounds_and_defaults() {
    let result = parse_en("fn f<numerus implements Bound<numerus>, T = numerus>() {}\n");
    assert!(result.success(), "{:?}", result.errors);

    let result = parse_en("class Box<numerus implements Bound<numerus>, T = numerus> {}\n");
    assert!(result.success(), "{:?}", result.errors);

    let result = parse_en("fn f<numerus = numerus>() {}\nfn other(numerus x) {}\n");
    assert_eq!(wrong_locale_types(&result), vec!["numerus"]);
}

#[test]
fn generic_name_scope_is_restored_after_parse_error() {
    for source in [
        "fn broken<numerus = >() {}\nfn other(numerus x) {}\n",
        "class Broken<numerus = > {}\nfn other(numerus x) {}\n",
    ] {
        let result = parse_en(source);
        assert_eq!(
            wrong_locale_types(&result),
            vec!["numerus"],
            "{:?}",
            result.errors
        );
    }
}

#[test]
fn generic_scope_preserves_preexisting_type_names() {
    let result =
        parse_en("class numerus {}\nfn f<numerus = numerus>() {}\nfn other(numerus x) {}\n");
    assert!(result.success(), "{:?}", result.errors);
}
