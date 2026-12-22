//! Source-to-HIR-to-Faber emission preserves `<via V>` policy generic parameters and call arguments.

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_hir::{HirItemKind, HirTypeParamDomain};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_semantic::PassConfig;
use radix_syntax::{GenericParamKind, StmtKind};
use radix_types::Primitive;

struct PolicyParamLocale {
    english: bool,
}

impl KeywordPack for PolicyParamLocale {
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
            "return" => Some("redde"),
            "main" => Some("incipit"),
            "let" => Some("sit"),
            "via" => Some("via"),
            "enum" => Some("ordo"),
            "if" => Some("si"),
            "then" => Some("ergo"),
            "match" => Some("discerne"),
            "case" => Some("casu"),
            "default" => Some("ceterum"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        if self.english && text == "signed" {
            Some("signatus")
        } else {
            None
        }
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        vec![(
            "signatus".to_owned(),
            if self.english { "signed" } else { "signatus" }.to_owned(),
        )]
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

impl KeywordSurface for PolicyParamLocale {
    fn keyword(&self, kind: TokenKind) -> &str {
        match (self.english, kind) {
            (true, TokenKind::Functio) => "fn",
            (true, TokenKind::Redde) => "return",
            (true, TokenKind::Incipit) => "main",
            (true, TokenKind::Sit) => "let",
            (true, TokenKind::Ordo) => "enum",
            (true, TokenKind::Si) => "if",
            (true, TokenKind::Ergo) => "then",
            (true, TokenKind::Discerne) => "match",
            (true, TokenKind::Casu) => "case",
            (true, TokenKind::Ceterum) => "default",
            (false, TokenKind::Functio) => "functio",
            (false, TokenKind::Redde) => "redde",
            (false, TokenKind::Incipit) => "incipit",
            (false, TokenKind::Sit) => "sit",
            (false, TokenKind::Si) => "si",
            (false, TokenKind::Discerne) => "discerne",
            (false, TokenKind::Casu) => "casu",
            (false, TokenKind::Ceterum) => "ceterum",
            (_, TokenKind::Via) => "via",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let latin_key = id.canonical_key();
        if self.english {
            match latin_key {
                "functio" => "fn",
                "redde" => "return",
                "incipit" => "main",
                "sit" => "let",
                "si" => "if",
                "ergo" => "then",
                "discerne" => "match",
                "casu" => "case",
                "ceterum" => "default",
                "summa" => "sum",
                "maxima" => "max",
                "minima" => "min",
                "factum" => "product",
                _ => latin_key,
            }
        } else {
            latin_key
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Int) => {
                if self.english {
                    "signed"
                } else {
                    "signatus"
                }
            }
            _ => "type",
        }
    }
}

fn assert_roundtrip(
    source: &str,
    locale: PolicyParamLocale,
    expected_decl: &str,
    expected_call: &str,
) {
    let mut parsed = parse(lex_with_locale_pack(source, &locale));
    assert!(parsed.success(), "parse errors: {:?}", parsed.errors);
    let program = parsed.program.take().expect("parsed program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    if locale.english {
        config.locale_pack = Some(
            radix_semantic::locale::LocalePack::from_toml_path(
                radix_semantic::locale::workspace_locale_pack_path("en"),
            )
            .expect("load en pack"),
        );
    }
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(
        analysis.success(),
        "analysis diagnostics: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!("expected function item");
    };
    assert_eq!(function.type_params[0].kind, GenericParamKind::Policy);

    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, &locale)
        .expect("policy-generic source re-emits")
        .code;
    assert!(
        emitted.contains(expected_decl),
        "expected {expected_decl:?} in:\n{emitted}"
    );
    assert!(
        emitted.contains(expected_call),
        "expected {expected_call:?} in:\n{emitted}"
    );

    let reparsed = parse(lex_with_locale_pack(&emitted, &locale));
    assert!(
        reparsed.success(),
        "re-emitted source failed to parse: {:?}\n{emitted}",
        reparsed.errors
    );
    let reparsed_program = reparsed.program.as_ref().expect("reparsed program");
    let StmtKind::Func(func) = &reparsed_program.statements[0].kind else {
        panic!("expected reparsed function");
    };
    assert_eq!(func.type_params[0].kind, GenericParamKind::Policy);
}

#[test]
fn roundtrips_policy_generic_declaration_and_call_in_english() {
    assert_roundtrip(
        r"fn tag<via V>(signed x) → signed {
    return x
}

fn wrap<via W>(signed x) → signed {
    return tag<via W>(x)
}

main {
    let signed y ← wrap<via max>(7)
}",
        PolicyParamLocale { english: true },
        "fn tag<via V>",
        "wrap<via max>(7)",
    );
}

#[test]
fn roundtrips_policy_generic_declaration_and_call_in_latin() {
    assert_roundtrip(
        r"functio tag<via V>(signatus x) → signatus {
    redde x
}

functio wrap<via W>(signatus x) → signatus {
    redde tag<via W>(x)
}

incipit {
    sit signatus y ← wrap<via maxima>(7)
}",
        PolicyParamLocale { english: false },
        "functio tag<via V>",
        "wrap<via maxima>(7)",
    );
}

#[test]
fn roundtrips_anonymous_policy_domain_and_default() {
    assert_roundtrip(
        r"fn tag<via V ∈ [par, impar] = par>(signed x) → signed {
    return x
}

main {
    let signed y ← tag<via impar>(7)
}",
        PolicyParamLocale { english: true },
        "fn tag<via V ∈ [par, impar] = par>",
        "tag<via impar>(7)",
    );
}

#[test]
fn roundtrips_named_policy_domain() {
    let locale = PolicyParamLocale { english: true };
    let source = r"enum Strategy {
    first,
    second
}

fn tag<via V ∈ Strategy = first>(signed x) → signed {
    return x
}";
    let mut parsed = parse(lex_with_locale_pack(source, &locale));
    assert!(parsed.success(), "parse errors: {:?}", parsed.errors);
    let program = parsed.program.take().expect("parsed program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(
        radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .expect("load en pack"),
    );
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(
        analysis.success(),
        "analysis diagnostics: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .expect("function item");
    let HirTypeParamDomain::Named { members, .. } = function.type_params[0]
        .domain
        .as_ref()
        .expect("named domain")
    else {
        panic!("expected a named domain");
    };
    assert_eq!(
        members
            .iter()
            .map(|member| interner.resolve(*member).to_owned())
            .collect::<Vec<_>>(),
        vec!["first".to_owned(), "second".to_owned()]
    );

    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, &locale)
        .expect("named domain re-emits")
        .code;
    assert!(emitted.contains("∈ Strategy = first"), "{emitted}");
    let mut reparsed = parse(lex_with_locale_pack(&emitted, &locale));
    assert!(reparsed.success(), "reparse errors: {:?}", reparsed.errors);
    let program = reparsed.program.take().expect("reparsed program");
    let mut interner = reparsed.interner;
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(
        analysis.success(),
        "analysis diagnostics: {:?}",
        analysis.diagnostics
    );
    let reemitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().expect("reanalyzed HIR"),
            &analysis.presentation,
            &locale,
        )
        .expect("named domain re-emits again")
        .code;
    assert!(reemitted.contains("∈ Strategy = first"), "{reemitted}");
}

#[test]
fn roundtrips_policy_dispatch_and_predicates_en() {
    assert_roundtrip(
        r"fn pick<via L ∈ [interleaved, half] = interleaved>(signed x) → signed {
    let signed p ← L ≡ half ✓ x + 1 ✗ x + 2
    if L ≢ half {
        return p + 10
    }
    match L {
        case half {
            return p + 20
        }
        default {
            return p + 30
        }
    }
}",
        PolicyParamLocale { english: true },
        "L ≡ half",
        "match L {",
    );
}

#[test]
fn roundtrips_policy_dispatch_and_predicates_la() {
    assert_roundtrip(
        r"functio elige<via P ∈ [par, impar] = par>(signatus x) → signatus {
    sit signatus p ← P ≢ par ✓ x + 1 ✗ x + 2
    discerne P {
        casu par {
            redde p
        }
        casu _ {
            redde p + 1
        }
    }
}",
        PolicyParamLocale { english: false },
        "P ≢ par",
        "discerne P {",
    );
}
