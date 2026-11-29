//! English fault-family types and variant paths survive HIR re-emission.

use crate::{FaberCodegen, KeywordSurface};
use radix_lexer::{TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_semantic::PassConfig;

struct EnSurface<'a>(radix_semantic::locale::KeywordSurface<'a>);

impl KeywordSurface for EnSurface<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        self.0.keyword(kind)
    }

    fn contextual_keyword(&self, latin_key: &'static str) -> &str {
        self.0.contextual_keyword(latin_key)
    }

    fn preserve_template_application_sugar(&self) -> bool {
        self.0.preserve_template_application_sugar()
    }

    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        self.0.intrinsic_surface(canonical).map(str::to_owned)
    }

    fn type_surface(&self, kind: crate::TypeBindingKind) -> &str {
        self.0.type_surface(kind)
    }
}

#[test]
fn english_fault_family_corpus_reemits_and_reparses() {
    let fixture = include_str!(
        "../../../corpus/behavior/fault-prelude/conversion-fault-constructs-and-matches-en/main.fab"
    );
    let source = fixture
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("\n+++ text stdout")
        .expect("source section end")
        .0;
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .expect("load en pack");
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(
        parsed.success(),
        "fixture parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.take().expect("parsed program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(
        analysis.success(),
        "fixture analysis diagnostics: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
        config.locale_pack.as_ref().expect("en locale pack"),
    ));
    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, &surface)
        .expect("fault source re-emits")
        .code;
    assert!(emitted.contains("ConversionFault"), "{emitted}");
    assert!(!emitted.contains("ConversioFault"), "{emitted}");
    assert!(!emitted.contains("ArithmeticaFault"), "{emitted}");

    let reparsed = parse(lex_with_locale_pack(
        &emitted,
        config.locale_pack.as_ref().expect("en locale pack"),
    ));
    assert!(
        reparsed.success(),
        "re-emitted source failed to parse: {:?}\n{emitted}",
        reparsed.errors
    );
}
