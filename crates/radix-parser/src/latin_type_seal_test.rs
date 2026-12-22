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
            "ref" => Some("de"),
            "if" => Some("si"),
            "and" => Some("et"),
            "or" => Some("aut"),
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
            "de" => Some("ref"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "signed" => Some("signatus"),
            "list" => Some("lista"),
            "none" => Some("nihil"),
            "range" => Some("intervallum"),
            "sparse" => Some("sparsa"),
            _ => None,
        }
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        [
            ("signatus", "signed"),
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
    let result = parse_en("functio f() → signed { return 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("functio".to_owned(), "fn".to_owned())],
        "foreign function declaration should carry its en spelling: {:?}",
        result.errors
    );
}

#[test]
fn en_file_names_the_reader_spelling_for_latin_statement_keyword() {
    let result = parse_en("fn f() { sit signed value ← 1 }");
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
        ("fn f() { varia signed value ← 1 }", "varia", "mut"),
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
fn non_en_pack_ids_emit_symmetric_wrong_locale_keyword_hints() {
    // Keyword sealing hints key off the active pack's declared surfaces, not a hard-coded
    // English-only gate: every pack ID receives the active surface's expected spelling.
    for id in ["zh-Hans", "zh-Hant", "vi", "ar", "hi", "th-TH", "custom"] {
        for (source, keyword, expected) in [
            ("functio f() → signed { return 1 }", "functio", "fn"),
            ("fn f() { sit signed value ← 1 }", "sit", "let"),
            ("fn f() { for ex xs let x {} }", "ex", "from"),
        ] {
            let result = parse(lex_with_locale_pack(source, &EnLikePack(id)));
            assert_eq!(
                wrong_locale_keywords(&result),
                vec![(keyword.to_owned(), expected.to_owned())],
                "reader {id} should suggest active spelling for `{source}`: {:?}",
                result.errors
            );
        }
    }
}

struct ZhHansLikePack;

impl KeywordPack for ZhHansLikePack {
    fn pack_id(&self) -> &'static str {
        "zh-Hans"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "函数" => Some("functio"),
            "设" => Some("sit"),
            "可变" => Some("varia"),
            "常量" => Some("fixum"),
            "返回" => Some("redde"),
            "如果" => Some("si"),
            "遍历" => Some("itera"),
            "取自" => Some("ex"),
            "类" => Some("genus"),
            "元组" => Some("iuncta"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "functio" => Some("函数"),
            "sit" => Some("设"),
            "varia" => Some("可变"),
            "fixum" => Some("常量"),
            "redde" => Some("返回"),
            "si" => Some("如果"),
            "itera" => Some("遍历"),
            "ex" => Some("取自"),
            "genus" => Some("类"),
            "iuncta" => Some("元组"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "整数" => Some("signatus"),
            "文本" => Some("textus"),
            "列表" => Some("lista"),
            "无" => Some("nihil"),
            _ => None,
        }
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        [
            ("signatus", "整数"),
            ("textus", "文本"),
            ("lista", "列表"),
            ("nihil", "无"),
        ]
        .into_iter()
        .map(|(latin, surface)| (latin.to_owned(), surface.to_owned()))
        .collect()
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_zh_hans(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &ZhHansLikePack))
}

#[test]
fn symmetric_cross_locale_keyword_hints_cover_la_and_zh_hans() {
    // en -> zh-Hans (issue reproducer: `fn f() → 整数 { 返回 1 }`)
    let result = parse_zh_hans("fn f() → 整数 { 返回 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("fn".to_owned(), "函数".to_owned())],
        "{:?}",
        result.errors
    );

    // en -> zh-Hans statement and loop-mode keywords
    let result = parse_zh_hans("函数 f() { let 整数 x ← 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("let".to_owned(), "设".to_owned())],
        "{:?}",
        result.errors
    );
    let result = parse_zh_hans("函数 f() { 遍历 from xs 设 x {} }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("from".to_owned(), "取自".to_owned())],
        "{:?}",
        result.errors
    );

    // la -> zh-Hans
    let result = parse_zh_hans("functio f() → 整数 { 返回 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("functio".to_owned(), "函数".to_owned())],
        "{:?}",
        result.errors
    );

    // en -> la (including multi-key surface `mut` -> `varia` at statement head)
    for (source, keyword, expected) in [
        ("fn f() → signatus { redde 1 }", "fn", "functio"),
        ("functio f() { let signatus x ← 1 }", "let", "sit"),
        ("functio f() { mut signatus x ← 1 }", "mut", "varia"),
        ("functio f() { itera from xs sit x {} }", "from", "ex"),
    ] {
        let result = crate::test_support::parse_program_la(source);
        assert_eq!(
            wrong_locale_keywords(&result),
            vec![(keyword.to_owned(), expected.to_owned())],
            "{source}: {:?}",
            result.errors
        );
    }

    // zh-Hans -> la
    let result = crate::test_support::parse_program_la("函数 f() → signatus { redde 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("函数".to_owned(), "functio".to_owned())],
        "{:?}",
        result.errors
    );
}

#[test]
fn symmetric_cross_locale_type_sealing_covers_la_and_zh_hans() {
    // en -> la (issue reproducer: `sit string x ← "a"`)
    let result = crate::test_support::parse_program_la(r#"sit string x ← "a""#);
    assert_eq!(wrong_locale_types(&result), vec!["string".to_owned()]);
    assert_eq!(expected_of(&result).as_deref(), Some("textus"));

    // en -> la primitive & keyword-backed tuple type
    let result = crate::test_support::parse_program_la("functio f(signed x) {}");
    assert_eq!(wrong_locale_types(&result), vec!["signed".to_owned()]);
    assert_eq!(expected_of(&result).as_deref(), Some("signatus"));

    let result = crate::test_support::parse_program_la("functio f(tuple<signatus, signatus> p) {}");
    assert_eq!(wrong_locale_types(&result), vec!["tuple".to_owned()]);
    assert_eq!(expected_of(&result).as_deref(), Some("iuncta"));

    // zh-Hans -> la
    let result = crate::test_support::parse_program_la("sit 文本 x ← \"a\"");
    assert_eq!(wrong_locale_types(&result), vec!["文本".to_owned()]);
    assert_eq!(expected_of(&result).as_deref(), Some("textus"));

    // Retired translated integer surface: E1980 names the active signed surface.
    let result = crate::test_support::parse_program_la("sit 整数 x ← 1");
    assert_eq!(
        result
            .errors
            .iter()
            .filter_map(|e| e.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![radix_diagnostics::DiagnosticId::IntTypeSpellingRetired]
    );
    assert_eq!(
        result.errors[0]
            .args
            .iter()
            .find(|a| a.name == "spelling")
            .map(|a| a.value.as_str()),
        Some("整数")
    );

    // en -> zh-Hans
    let result = parse_zh_hans(r#"设 string x ← "a""#);
    assert_eq!(wrong_locale_types(&result), vec!["string".to_owned()]);
    assert_eq!(expected_of(&result).as_deref(), Some("文本"));

    // la -> zh-Hans
    let result = parse_zh_hans("设 signatus x ← 1");
    assert_eq!(wrong_locale_types(&result), vec!["signatus".to_owned()]);
    assert_eq!(expected_of(&result).as_deref(), Some("整数"));

    // zh-Hans -> en: the retired translated integer surface reports E1980 with
    // the active English signed surface in its fix.
    let result = parse_en("let 整数 x ← 1");
    assert_eq!(
        result
            .errors
            .iter()
            .filter_map(|e| e.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![radix_diagnostics::DiagnosticId::IntTypeSpellingRetired]
    );
    assert_eq!(
        result.errors[0]
            .args
            .iter()
            .find(|a| a.name == "spelling")
            .map(|a| a.value.as_str()),
        Some("整数")
    );
}

#[test]
fn foreign_tokens_remain_valid_identifiers_and_declared_types() {
    // Foreign English tokens stay valid as identifiers, calls, and declared types in `la`
    let result = crate::test_support::parse_program_la(
        "genus string {}\nfunctio fn() → string { sit signatus let ← 1\n redde string {} }\nfunctio g() { sit string x ← fn() }",
    );
    assert!(result.success(), "{:?}", result.errors);

    // Foreign English tokens stay valid as identifiers, calls, and declared types in `zh-Hans`
    let result = parse_zh_hans(
        "类 string {}\n函数 fn() → string { 设 整数 signed ← 1\n 返回 string {} }\n函数 g() { 设 string x ← fn() }",
    );
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn en_loop_source_keeps_for_loop_mode_for_an_unrelated_foreign_keyword() {
    let result = parse_en("main { for 返回 1 {} }");
    let ids: Vec<_> = result
        .errors
        .iter()
        .filter_map(|error| error.diagnostic_id)
        .collect();
    assert!(
        ids.contains(&radix_diagnostics::DiagnosticId::ForLoopMode),
        "E0181 must stay when 返回 cannot introduce a loop source: {:?}",
        result.errors
    );
    assert!(
        !ids.contains(&radix_diagnostics::DiagnosticId::WrongLocaleKeyword),
        "E0411 must not rewrite 返回 into return: {:?}",
        result.errors
    );
}

#[test]
fn en_loop_source_names_from_for_a_foreign_from_mode() {
    let result = parse_en("fn f() { for 取自 xs let x {} }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("取自".to_owned(), "from".to_owned())],
        "E0411 must name expected=from: {:?}",
        result.errors
    );
    assert!(
        result.errors.iter().any(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == "from")
        }),
        "{:?}",
        result.errors
    );
}

#[test]
fn en_loop_source_names_ref_for_a_foreign_ref_mode() {
    let result = parse_en("fn f() { for 借自 xs let x {} }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("借自".to_owned(), "ref".to_owned())],
        "foreign ref mode should map to ref: {:?}",
        result.errors
    );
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
    let result = parse_en("fn f() { let signed functio ← 1\n print functio }");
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
        "class nota { let signed value }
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
fn foreign_return_spelling_before_active_infix_is_an_expression() {
    for source in [
        "fn f() {\n    let bool 返回 ← true\n    返回 and true\n}",
        "fn f() {\n    let bool 返回 ← true\n    返回 or true\n}",
    ] {
        let result = parse_en(source);
        assert!(
            wrong_locale_keywords(&result).is_empty(),
            "active infix continues the expression `{source}`: {:?}",
            result.errors
        );
        assert!(
            result.success(),
            "binary expression statement should parse `{source}`: {:?}",
            result.errors
        );
    }

    let result = parse_en("fn f() { 返回 1 }");
    assert_eq!(
        wrong_locale_keywords(&result),
        vec![("返回".to_owned(), "return".to_owned())],
        "a value operand still seals the foreign return word: {:?}",
        result.errors
    );
    assert!(
        result.errors.iter().any(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword)
        }),
        "E0411 must remain for `返回 1`: {:?}",
        result.errors
    );
}

#[test]
fn en_file_rejects_latin_primitive_type_name() {
    assert_sealed("const signatus x = 1", "signatus");
}

#[test]
fn en_file_rejects_latin_collection_type_name() {
    assert_sealed("fn f(lista<signed> xs) { }", "lista");
}

#[test]
fn en_file_rejects_latin_null_type_in_union() {
    assert_sealed("fn f(signed ∪ nihil v) { }", "nihil");
}

#[test]
fn en_file_rejects_latin_tuple_type() {
    assert_sealed("fn f(iuncta<signed, signed> p) { }", "iuncta");
}

#[test]
fn en_file_rejects_latin_intervallum_type() {
    let result = parse_en("fn f(intervallum<signed> i) { }");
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
    let result = parse_en("const signatus x = 1");
    let expected = result
        .errors
        .iter()
        .flat_map(|error| error.args.iter())
        .find(|arg| arg.name == "expected")
        .map(|arg| arg.value.clone());
    assert_eq!(expected.as_deref(), Some("signed"));
}

#[test]
fn en_file_accepts_its_own_type_spellings() {
    let result = parse_en("const signed x = 1\nfn f(list<signed> xs, signed ∪ none v) { }");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn en_file_accepts_english_range_and_sparse_type_spellings() {
    let result = parse_en("fn f(range<signed> r, sparse<f32, [2, 3]> s) { }");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn la_file_accepts_latin_type_words() {
    assert_latin_accepts("fixum signatus x = 1");
    assert_latin_accepts("functio f(lista<signatus> xs) { }");
    assert_latin_accepts("functio f(signatus ∪ nihil v) { }");
    assert_latin_accepts("functio f(iuncta<signatus, signatus> p) { }");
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
        "fn f(signed ∪ nihil v) { }",
        "fn f(signed ∪ none v) { return v is nihil }",
        "fn f(signed ∪ none v) { match v { case nihil { } } }",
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
    assert_latin_accepts("functio f(signatus ∪ nihil v) { }");
    assert_latin_accepts("functio f(signatus ∪ nihil v) { redde v ⊨ nihil }");
    assert_latin_accepts("functio f(signatus ∪ nihil v) { discerne v { casu nihil { } } }");
}

#[test]
fn en_file_keeps_latin_type_words_as_expression_names() {
    for word in ["ratio", "valor", "lista", "signatus"] {
        let source = format!(
            "mut signed {word} ← 1\nprint {word}\n{word} ← 2\nconst signed y = {word} + 1\nf({word})\nprint {word}\n\n{word} ← 3\nprint {word}"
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
    for word in ["valor", "lista", "signatus"] {
        let source = format!("mut signed {word} ← 1\nprint {word}\n{word} ← 2\nconst {word} y = 1");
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
    assert_sealed(
        "fn f(signed v) { match v { case signatus { } } }",
        "signatus",
    );
    assert_latin_accepts("functio f(signatus v) { discerne v { casu signatus { } } }");
}

#[test]
fn en_builtin_types_preserve_authored_identifiers_alongside_typed_head() {
    use radix_syntax::{GenericArgExpr, StmtKind, SyntaxBuiltinTypeHead, TypeExprKind};

    let result = parse_en("fn f(signed a, list<signed> xs, signed ∪ none v) { }");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Func(func) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected func");
    };

    let TypeExprKind::Named(int_name, _) = &func.params[0].ty.kind else {
        panic!("expected named signed");
    };
    assert_eq!(result.interner.resolve(int_name.name), "signed");
    assert_eq!(
        func.params[0].ty.builtin_head,
        Some(SyntaxBuiltinTypeHead::Signed)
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
        panic!("expected named signed");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "signed");
    assert_eq!(elem_ty.builtin_head, Some(SyntaxBuiltinTypeHead::Signed));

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
        "fn identity<signatus>(signatus x) → signatus { return x }\nfn other(signatus x) {}\n",
    );
    assert_eq!(wrong_locale_types(&result), vec!["signatus"]);
}

#[test]
fn generic_names_scope_bounds_and_defaults() {
    let result = parse_en("fn f<signatus implements Bound<signatus>, T = signatus>() {}\n");
    assert!(result.success(), "{:?}", result.errors);

    let result = parse_en("class Box<signatus implements Bound<signatus>, T = signatus> {}\n");
    assert!(result.success(), "{:?}", result.errors);

    let result = parse_en("fn f<signatus = signatus>() {}\nfn other(signatus x) {}\n");
    assert_eq!(wrong_locale_types(&result), vec!["signatus"]);
}

#[test]
fn generic_name_scope_is_restored_after_parse_error() {
    for source in [
        "fn broken<signatus = >() {}\nfn other(signatus x) {}\n",
        "class Broken<signatus = > {}\nfn other(signatus x) {}\n",
    ] {
        let result = parse_en(source);
        assert_eq!(
            wrong_locale_types(&result),
            vec!["signatus"],
            "{:?}",
            result.errors
        );
    }
}

#[test]
fn generic_scope_preserves_preexisting_type_names() {
    let result =
        parse_en("class signatus {}\nfn f<signatus = signatus>() {}\nfn other(signatus x) {}\n");
    assert!(result.success(), "{:?}", result.errors);
}
