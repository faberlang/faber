//! Intrinsic receiver projection during Faber HIR re-emission (`heap`, policy
//! floats, and float-constrained type parameters).

use crate::{FaberCodegen, KeywordSurface};
use radix_lexer::{TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_semantic::PassConfig;

struct PackSurface<'a>(radix_semantic::locale::KeywordSurface<'a>);

impl KeywordSurface for PackSurface<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        self.0.keyword(kind)
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        self.0.contextual_keyword(id)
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
fn heap_methods_project_to_locale_and_round_trip() {
    let source = concat!(
        "fn inspect(heap<signed> ∪ none opt) → signed ∪ none {\n",
        "    if opt ≢ null {\n",
        "        return opt.peek()\n",
        "    }\n",
        "    return null\n",
        "}\n",
        "fn exercise() → bool {\n",
        "    mut heap<signed> h ← empty\n",
        "    h.push(1)\n",
        "    let signed ∪ none top ← h.peek()\n",
        "    let signed ∪ none popped ← h.pop()\n",
        "    let signed n ← h.length()\n",
        "    let bool empty_now ← h.isempty()\n",
        "    mut heap<string> hs ← empty\n",
        "    hs.push(\"a\")\n",
        "    return empty_now and n ≡ 0 and top ≢ null and popped ≢ null and inspect(h) ≡ null and hs.length() ≡ 1\n",
        "}\n",
    );
    let english = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let latin = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("la"),
    )
    .unwrap();

    let mut parsed = parse(lex_with_locale_pack(source, &english));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = PassConfig::base();
    config.locale_pack = Some(english.clone());
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);

    let en_surface = PackSurface(radix_semantic::locale::KeywordSurface::locale(&english));
    let emitted_en = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &en_surface,
        )
        .unwrap()
        .code;
    assert!(emitted_en.contains("h.push(1)"), "{emitted_en}");
    assert!(emitted_en.contains("hs.push(\"a\")"), "{emitted_en}");
    assert!(emitted_en.contains("h.peek()"), "{emitted_en}");
    assert!(emitted_en.contains("h.pop()"), "{emitted_en}");
    assert!(emitted_en.contains("h.length()"), "{emitted_en}");
    assert!(emitted_en.contains("h.isempty()"), "{emitted_en}");
    assert!(emitted_en.contains("opt.peek()"), "{emitted_en}");
    assert!(!emitted_en.contains("inice"), "{emitted_en}");
    assert!(!emitted_en.contains("exime"), "{emitted_en}");
    assert!(!emitted_en.contains("inspice"), "{emitted_en}");

    let mut reparsed_en = parse(lex_with_locale_pack(&emitted_en, &english));
    assert!(
        reparsed_en.success(),
        "{:?}: {emitted_en}",
        reparsed_en.errors
    );
    let rechecked_en = radix_semantic::analyze(
        reparsed_en.program.as_ref().unwrap(),
        &config,
        &mut reparsed_en.interner,
    );
    assert!(
        rechecked_en.success(),
        "{:?}: {emitted_en}",
        rechecked_en.diagnostics
    );

    let la_surface = PackSurface(radix_semantic::locale::KeywordSurface::locale(&latin));
    let emitted_la = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &la_surface,
        )
        .unwrap()
        .code;
    assert!(emitted_la.contains("h.inice(1)"), "{emitted_la}");
    assert!(emitted_la.contains("h.inspice()"), "{emitted_la}");
    assert!(emitted_la.contains("h.exime()"), "{emitted_la}");
    assert!(emitted_la.contains("opt.inspice()"), "{emitted_la}");

    let mut reparsed_la = parse(lex_with_locale_pack(&emitted_la, &latin));
    assert!(
        reparsed_la.success(),
        "{:?}: {emitted_la}",
        reparsed_la.errors
    );
    config.locale_pack = Some(latin);
    let rechecked_la = radix_semantic::analyze(
        reparsed_la.program.as_ref().unwrap(),
        &config,
        &mut reparsed_la.interner,
    );
    assert!(
        rechecked_la.success(),
        "{:?}: {emitted_la}",
        rechecked_la.diagnostics
    );
}

#[test]
fn policy_float_and_float_param_rounding_methods_round_trip() {
    let source = concat!(
        "fn round_param<float F>(F x) → F {\n",
        "    return x.floor()\n",
        "}\n",
        "fn exercise() → f64 {\n",
        "    let trapping<f64> t ← 1.5\n",
        "    let f64 a ← t.floor()\n",
        "    let f64 raw ← 2.5\n",
        "    let f64 b ← round_param(raw)\n",
        "    return a + b\n",
        "}\n",
    );
    let english = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let mut parsed = parse(lex_with_locale_pack(source, &english));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = PassConfig::base();
    config.locale_pack = Some(english.clone());
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);

    let en_surface = PackSurface(radix_semantic::locale::KeywordSurface::locale(&english));
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &en_surface,
        )
        .unwrap()
        .code;
    assert!(!emitted.contains("__faber_glyph_round:"), "{emitted}");
    assert!(emitted.contains("t.floor()"), "{emitted}");
    assert!(emitted.contains("x.floor()"), "{emitted}");

    let mut reparsed = parse(lex_with_locale_pack(&emitted, &english));
    assert!(reparsed.success(), "{:?}: {emitted}", reparsed.errors);
    let rechecked = radix_semantic::analyze(
        reparsed.program.as_ref().unwrap(),
        &config,
        &mut reparsed.interner,
    );
    assert!(
        rechecked.success(),
        "{:?}: {emitted}",
        rechecked.diagnostics
    );
}
