//! `signatus I` / `insignatus U` generic parameters record their marker family on both
//! surfaces, and the marker words stay ordinary names outside a marker position.

use crate::{ParseErrorKind, ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{
    AstMutability, BindingPattern, GenericParamDefault, GenericParamKind, NumericParamKind,
    StmtKind,
};

struct IntegerParamPack {
    english: bool,
}

impl KeywordPack for IntegerParamPack {
    fn pack_id(&self) -> &'static str {
        if self.english { "en" } else { "la" }
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        if !self.english {
            return None;
        }
        match text {
            "fn" => Some("functio"),
            "import" => Some("importa"),
            "from" => Some("ex"),
            "at" => Some("apud"),
            "kernel" => Some("nucleum"),
            "class" => Some("genus"),
            "mut" => Some("varia"),
            "public" => Some("publica"),
            "return" => Some("redde"),
            "size" => Some("magnitudo"),
            "const" => Some("fixum"),
            "interface" => Some("implendum"),
            "signed" => Some("signatus"),
            "unsigned" => Some("insignatus"),
            "bits" => Some("bits"),
            "word" => Some("verbum"),
            "page" => Some("pagina"),
            "let" => Some("sit"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match (self.english, text) {
            (true, "words") => Some("verba"),
            (true, "pages") => Some("paginae"),
            _ => None,
        }
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        if self.english {
            vec![
                ("verba".into(), "words".into()),
                ("paginae".into(), "pages".into()),
            ]
        } else {
            Vec::new()
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_with_surface(source: &str, english: bool) -> ParseResult {
    parse(lex_with_locale_pack(source, &IntegerParamPack { english }))
}

fn only_function(result: &ParseResult, index: usize) -> &radix_syntax::FuncDecl {
    let program = result.program.as_ref().expect("parsed program");
    let StmtKind::Func(function) = &program.statements[index].kind else {
        panic!("expected function declaration")
    };
    function
}

fn marker_kinds(function: &radix_syntax::FuncDecl) -> Vec<Option<NumericParamKind>> {
    function
        .type_params
        .iter()
        .map(|param| param.numeric_marker.map(|marker| marker.kind))
        .collect()
}

#[test]
fn interface_assoc_size_declarations_parse_in_english() {
    let result = parse_with_surface(
        "interface Shape { const size N fn draw() const size M }",
        true,
    );
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Interface(interface) = &result.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.sizes.len(), 2);
    assert_eq!(result.interner.resolve(interface.sizes[0].name.name), "N");
    assert_eq!(result.interner.resolve(interface.sizes[1].name.name), "M");
    assert_eq!(interface.methods.len(), 1);
}

#[test]
fn interface_assoc_size_initializer_is_refused_in_english() {
    let result = parse_with_surface("interface Shape { const size N = 3 }", true);
    assert!(
        result
            .errors
            .iter()
            .any(|error| crate::test_support::has_id(
                error,
                radix_diagnostics::DiagnosticId::InterfaceAssocSizeInitializer
            )),
        "{:?}",
        result.errors
    );
    assert_eq!(result.errors.len(), 1);
}

#[test]
fn latin_markers_record_signed_and_unsigned_families_on_function_and_kernel_heads() {
    let latin = parse_with_surface(
        "functio f<signatus I, insignatus U>(I x, U y) → I { redde x }\n\
         nucleum k<signatus I = i32, magnitudo N = 4>(I x) → I { redde x }",
        false,
    );
    assert!(latin.success(), "Latin parse errors: {:?}", latin.errors);
    assert_eq!(
        marker_kinds(only_function(&latin, 0)),
        vec![
            Some(NumericParamKind::Signed),
            Some(NumericParamKind::Unsigned)
        ]
    );
    let kernel = only_function(&latin, 1);
    assert!(kernel.kernel_head);
    assert_eq!(kernel.type_params[0].kind, GenericParamKind::Type);
    assert_eq!(
        kernel.type_params[0]
            .numeric_marker
            .map(|marker| marker.kind),
        Some(NumericParamKind::Signed)
    );
    assert!(matches!(
        kernel.type_params[0].default,
        Some(GenericParamDefault::Type(_))
    ));
    assert_eq!(kernel.type_params[1].kind, GenericParamKind::Size);
}

#[test]
fn import_before_generic_function_preserves_declaration() {
    let signature = "fn at<unsigned U>(list<signed> xs, U i) → signed { return xs[i] }";
    for prefix in ["", "import from \"norma:console\"\n"] {
        let result = parse_with_surface(&format!("{prefix}{signature}"), true);
        assert!(result.success(), "parse errors: {:?}", result.errors);
        let index = usize::from(!prefix.is_empty());
        assert_eq!(result.program.as_ref().unwrap().statements.len(), index + 1);
        if index == 1 {
            let StmtKind::Import(import) = &result.program.as_ref().unwrap().statements[0].kind
            else {
                panic!("expected import");
            };
            assert!(matches!(
                import.kind,
                radix_syntax::ImportKind::Named { inferred: true, .. }
            ));
        }
        let function = only_function(&result, index);
        assert_eq!(result.interner.resolve(function.name.name), "at");
        assert_eq!(
            marker_kinds(function),
            vec![Some(NumericParamKind::Unsigned)]
        );
    }
}

#[test]
fn import_before_nongeneric_function_preserves_declaration() {
    let result = parse_with_surface("import from \"norma:console\"\nfn at() {}", true);
    assert!(result.success(), "parse errors: {:?}", result.errors);
    assert_eq!(result.program.as_ref().unwrap().statements.len(), 2);
    assert_eq!(
        result.interner.resolve(only_function(&result, 1).name.name),
        "at"
    );
}

/// Assert the import a nonempty prefix wrote was bound by inference, not by swallowing the head
/// word of the declaration that follows it.
fn assert_inferred_import(result: &ParseResult, index: usize) {
    if index == 0 {
        return;
    }
    let StmtKind::Import(import) =
        &result.program.as_ref().expect("parsed program").statements[0].kind
    else {
        panic!("expected an import statement");
    };
    assert!(
        matches!(
            import.kind,
            radix_syntax::ImportKind::Named { inferred: true, .. }
        ),
        "the import must infer its binding, not take the declaration head: {:?}",
        import.kind
    );
}

#[test]
fn import_before_generic_kernel_preserves_declaration() {
    let signature = "kernel at<unsigned U>(list<signed> xs, U i) → signed { return xs[i] }";
    for prefix in ["", "import from \"norma:console\"\n"] {
        let result = parse_with_surface(&format!("{prefix}{signature}"), true);
        assert!(result.success(), "parse errors: {:?}", result.errors);
        let index = usize::from(!prefix.is_empty());
        assert_eq!(result.program.as_ref().unwrap().statements.len(), index + 1);
        assert_inferred_import(&result, index);
        let kernel = only_function(&result, index);
        assert!(kernel.kernel_head);
        assert_eq!(result.interner.resolve(kernel.name.name), "at");
        assert_eq!(marker_kinds(kernel), vec![Some(NumericParamKind::Unsigned)]);
    }
}

#[test]
fn import_before_keyword_named_class_preserves_declaration() {
    for prefix in ["", "import from \"norma:console\"\n"] {
        let result = parse_with_surface(&format!("{prefix}class at {{ }}"), true);
        assert!(result.success(), "parse errors: {:?}", result.errors);
        let index = usize::from(!prefix.is_empty());
        assert_eq!(result.program.as_ref().unwrap().statements.len(), index + 1);
        assert_inferred_import(&result, index);
        let stmt = &result.program.as_ref().unwrap().statements[index];
        let StmtKind::Class(class) = &stmt.kind else {
            panic!("expected a class declaration");
        };
        assert_eq!(result.interner.resolve(class.name.name), "at");
    }
}

#[test]
fn import_before_keyword_named_mut_preserves_declaration() {
    for prefix in ["", "import from \"norma:console\"\n"] {
        let result = parse_with_surface(&format!("{prefix}mut at value ← 3"), true);
        assert!(result.success(), "parse errors: {:?}", result.errors);
        let index = usize::from(!prefix.is_empty());
        assert_eq!(result.program.as_ref().unwrap().statements.len(), index + 1);
        assert_inferred_import(&result, index);
        let stmt = &result.program.as_ref().unwrap().statements[index];
        let StmtKind::Var(decl) = &stmt.kind else {
            panic!("expected a mutable declaration");
        };
        assert_eq!(decl.mutability, AstMutability::Mutable);
        let BindingPattern::Ident(name) = &decl.binding else {
            panic!("expected a named binding");
        };
        assert_eq!(result.interner.resolve(name.name), "value");
    }
}

#[test]
fn public_import_before_generic_kernel_preserves_declaration() {
    // Explicit visibility bypasses the continuation lookahead, so the head exclusion has to be
    // unconditional for this shape too.
    let result = parse_with_surface(
        "import from \"norma:console\" public\n\
         kernel at<unsigned U>(list<signed> xs, U i) → signed { return xs[i] }",
        true,
    );
    assert!(result.success(), "parse errors: {:?}", result.errors);
    let program = result.program.as_ref().expect("parsed program");
    assert_eq!(program.statements.len(), 2);
    let StmtKind::Import(import) = &program.statements[0].kind else {
        panic!("expected an import statement");
    };
    assert!(
        matches!(
            import.kind,
            radix_syntax::ImportKind::Named { inferred: true, .. }
        ),
        "the import must infer its binding, not take the kernel head: {:?}",
        import.kind
    );
    assert_eq!(
        result.interner.resolve(only_function(&result, 1).name.name),
        "at"
    );
}

#[test]
fn english_markers_record_signed_and_unsigned_families() {
    let english = parse_with_surface(
        "fn f<signed I = i64, unsigned U = u32>(I x, U y) → I { return x }",
        true,
    );
    assert!(
        english.success(),
        "English parse errors: {:?}",
        english.errors
    );
    let function = only_function(&english, 0);
    assert_eq!(
        marker_kinds(function),
        vec![
            Some(NumericParamKind::Signed),
            Some(NumericParamKind::Unsigned)
        ]
    );
    assert_eq!(
        english.interner.resolve(function.type_params[0].name.name),
        "I"
    );
}

#[test]
fn lone_marker_words_remain_ordinary_type_parameter_names() {
    let result = parse_with_surface("fn f<signed, unsigned>(signed x) → unsigned {}", true);
    assert!(result.success(), "parse errors: {:?}", result.errors);
    let function = only_function(&result, 0);
    assert_eq!(marker_kinds(function), vec![None, None]);
    assert_eq!(
        result.interner.resolve(function.type_params[0].name.name),
        "signed"
    );
    assert_eq!(
        result.interner.resolve(function.type_params[1].name.name),
        "unsigned"
    );
}

#[test]
fn integer_markers_do_not_accept_implet_bounds() {
    let result = parse_with_surface("functio f<signatus I implet Contract>() {}", false);
    assert!(result.errors.iter().any(|error| {
        error.kind == ParseErrorKind::Expected
            && error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ItemListMissingSeparator)
    }));
}

#[test]
fn integer_marker_after_size_parameter_uses_existing_ordering_error() {
    let result = parse_with_surface("functio f<magnitudo N, insignatus U>() {}", false);
    assert!(result.errors.iter().any(|error| {
        error.kind == ParseErrorKind::TypeParameterInvalid
            && error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::TypeParamAfterSize)
    }));
}

#[test]
fn bits_marker_records_the_bits_family_and_stays_a_name_alone() {
    let english = parse_with_surface("fn f<bits B = b32>(B x) → B { return x }", true);
    assert!(
        english.success(),
        "English parse errors: {:?}",
        english.errors
    );
    assert_eq!(
        marker_kinds(only_function(&english, 0)),
        vec![Some(NumericParamKind::Bits)]
    );
    let latin = parse_with_surface("functio f<bits B>(B x) → B { redde x }", false);
    assert!(latin.success(), "Latin parse errors: {:?}", latin.errors);
    assert_eq!(
        marker_kinds(only_function(&latin, 0)),
        vec![Some(NumericParamKind::Bits)]
    );
    let lone = parse_with_surface("fn f<bits>(bits x) → bits {}", true);
    assert!(lone.success(), "parse errors: {:?}", lone.errors);
    assert_eq!(marker_kinds(only_function(&lone, 0)), vec![None]);
}

#[test]
fn word_marker_records_the_word_family_and_stays_a_name_alone() {
    let english = parse_with_surface("fn f<word W = words[8]>(W x) → W { return x }", true);
    assert!(
        english.success(),
        "English parse errors: {:?}",
        english.errors
    );
    assert_eq!(
        marker_kinds(only_function(&english, 0)),
        vec![Some(NumericParamKind::Word)]
    );
    let latin = parse_with_surface("functio f<verbum W>(W x) → W { redde x }", false);
    assert!(latin.success(), "Latin parse errors: {:?}", latin.errors);
    assert_eq!(
        marker_kinds(only_function(&latin, 0)),
        vec![Some(NumericParamKind::Word)]
    );
    let lone = parse_with_surface(
        "fn f<word>(word x) → word { let i32 word ← 1\n return x }",
        true,
    );
    assert!(lone.success(), "parse errors: {:?}", lone.errors);
    assert_eq!(marker_kinds(only_function(&lone, 0)), vec![None]);
}

#[test]
fn page_marker_records_the_page_family_and_stays_a_name_alone() {
    let english = parse_with_surface(
        "fn f<page P = pages[1]>(P x) → words[32] { return x[0] }",
        true,
    );
    assert!(
        english.success(),
        "English parse errors: {:?}",
        english.errors
    );
    assert_eq!(
        marker_kinds(only_function(&english, 0)),
        vec![Some(NumericParamKind::Page)]
    );
    let latin = parse_with_surface("functio f<pagina P>(P x) → verba[32] { redde x[0] }", false);
    assert!(latin.success(), "Latin parse errors: {:?}", latin.errors);
    assert_eq!(
        marker_kinds(only_function(&latin, 0)),
        vec![Some(NumericParamKind::Page)]
    );
    let lone = parse_with_surface(
        "fn f<page>(page x) → page { let i32 page ← 1\n return x }",
        true,
    );
    assert!(lone.success(), "parse errors: {:?}", lone.errors);
    assert_eq!(marker_kinds(only_function(&lone, 0)), vec![None]);
}
