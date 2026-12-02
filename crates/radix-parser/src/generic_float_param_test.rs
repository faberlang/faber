//! Locale-aware float generic parameters retain their marker and existing list diagnostics.

use crate::{ParseError, ParseErrorKind, ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{GenericParamDefault, GenericParamKind, StmtKind};

struct FloatParamPack {
    english: bool,
}

impl FloatParamPack {
    fn float_spelling(&self) -> &'static str {
        if self.english { "float" } else { "fractus" }
    }
}

impl KeywordPack for FloatParamPack {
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
            "kernel" => Some("nucleum"),
            "return" => Some("redde"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == self.float_spelling()).then_some("fractus")
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        vec![("fractus".to_owned(), self.float_spelling().to_owned())]
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_with_surface(source: &str, english: bool) -> ParseResult {
    parse(lex_with_locale_pack(source, &FloatParamPack { english }))
}

fn only_function(result: &ParseResult, index: usize) -> &radix_syntax::FuncDecl {
    let program = result.program.as_ref().expect("parsed program");
    let StmtKind::Func(function) = &program.statements[index].kind else {
        panic!("expected function declaration")
    };
    function
}

fn issue_error<'a>(result: &'a ParseResult, id: radix_diagnostics::DiagnosticId) -> &'a ParseError {
    result
        .errors
        .iter()
        .find(|error| error.diagnostic_id == Some(id))
        .unwrap_or_else(|| panic!("expected {id:?}, got {:?}", result.errors))
}

#[test]
fn parses_latin_and_english_float_markers_on_function_and_kernel_heads() {
    let latin = parse_with_surface(
        "functio f<fractus F>(F x) → F { redde x }\nnucleum k<fractus G>(G x) → G { redde x }",
        false,
    );
    assert!(latin.success(), "Latin parse errors: {:?}", latin.errors);
    assert!(
        only_function(&latin, 0).type_params[0]
            .numeric_marker
            .is_some()
    );
    let kernel = only_function(&latin, 1);
    assert!(kernel.kernel_head);
    assert!(kernel.type_params[0].numeric_marker.is_some());

    let english = parse_with_surface(
        "fn f<float F = f32>(F x) → F { return x }\nkernel k<float G = f64>(G x) → G { return x }",
        true,
    );
    assert!(
        english.success(),
        "English parse errors: {:?}",
        english.errors
    );
    let function = only_function(&english, 0);
    assert!(!function.kernel_head);
    assert!(function.type_params[0].numeric_marker.is_some());
    assert!(matches!(
        function.type_params[0].default,
        Some(GenericParamDefault::Type(_))
    ));
    let kernel = only_function(&english, 1);
    assert!(kernel.kernel_head);
    assert!(kernel.type_params[0].numeric_marker.is_some());
    assert!(matches!(
        kernel.type_params[0].default,
        Some(GenericParamDefault::Type(_))
    ));
    assert_eq!(function.type_params[0].kind, GenericParamKind::Type);
}

#[test]
fn lone_float_type_spelling_remains_an_ordinary_type_parameter_name() {
    let result = parse_with_surface("fn f<float>() {}", true);
    assert!(result.success(), "parse errors: {:?}", result.errors);
    let param = &only_function(&result, 0).type_params[0];
    assert_eq!(param.kind, GenericParamKind::Type);
    assert_eq!(result.interner.resolve(param.name.name), "float");
    assert_eq!(param.numeric_marker, None);
}

#[test]
fn float_parameter_uses_existing_magnitudo_ordering_error() {
    let result = parse_with_surface("functio f<magnitudo N, fractus F>() {}", false);
    assert_eq!(
        issue_error(&result, radix_diagnostics::DiagnosticId::TypeParamAfterSize).kind,
        ParseErrorKind::TypeParameterInvalid
    );
}

#[test]
fn float_parameter_without_default_uses_existing_trailing_default_error() {
    let result = parse_with_surface("functio f<T = U, fractus F>() {}", false);
    let error = issue_error(
        &result,
        radix_diagnostics::DiagnosticId::GenericDefaultNotTrailing,
    );
    assert_eq!(error.kind, ParseErrorKind::TypeParameterInvalid);
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "parameter" && arg.value == "F")
    );
}

#[test]
fn float_parameter_does_not_accept_implet_bounds() {
    let result = parse_with_surface("functio f<fractus F implet Contract>() {}", false);
    let error = issue_error(
        &result,
        radix_diagnostics::DiagnosticId::ItemListMissingSeparator,
    );
    assert_eq!(error.kind, ParseErrorKind::Expected);
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "position" && arg.value == "generic_parameters")
    );
}
