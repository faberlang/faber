#![cfg(feature = "private-tests")]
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

#[test]
fn widened_closure_qualifiers_reemit_in_both_locales() {
    for (locale, source, capture, pure) in [
        (
            "la",
            "typus F = (signatus) captura → signatus\ntypus P = (signatus) purus → signatus\nincipit {\n sit F ∪ nihil a ← functio (signatus x) captura → signatus ∴ x + 1\n sit P ∪ textus b ← functio (signatus x) purus → signatus ∴ x + 2\n}",
            "captura",
            "purus",
        ),
        (
            "en",
            "type F = (signed) capture → signed\ntype P = (signed) pure → signed\nmain {\n let F ∪ none a ← fn (signed x) capture → signed ∴ x + 1\n let P ∪ string b ← fn (signed x) pure → signed ∴ x + 2\n}",
            "capture",
            "pure",
        ),
    ] {
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .expect("locale pack");
        let mut parsed = parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.take().expect("program");
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
            config.locale_pack.as_ref().unwrap(),
        ));
        let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .expect("emit")
            .code;
        assert!(emitted.contains(&format!("x) {capture} →")), "{emitted}");
        assert!(emitted.contains(&format!("x) {pure} →")), "{emitted}");
        let mut reparsed = parse(lex_with_locale_pack(
            &emitted,
            config.locale_pack.as_ref().unwrap(),
        ));
        assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
        let program = reparsed.program.take().expect("reemitted program");
        let reanalysis = radix_semantic::analyze(&program, &config, &mut reparsed.interner);
        assert!(
            reanalysis.success(),
            "{:?}\n{emitted}",
            reanalysis.diagnostics
        );
    }
}

#[test]
fn widened_closure_format_fixtures_reemit() {
    for (fixture, expected, locale, marker, count) in [
        (
            include_str!("../../../corpus/format/modifier-capture-pure.fab"),
            include_str!("../../../corpus/format/modifier-capture-pure.format.expected"),
            "en",
            "x) capture pure →",
            3,
        ),
        (
            include_str!("../../../corpus/format/modifier-captura.fab"),
            include_str!("../../../corpus/format/modifier-captura.format.expected"),
            "la",
            "x) captura →",
            3,
        ),
        (
            include_str!("../../../corpus/format/modifier-purus.fab"),
            include_str!("../../../corpus/format/modifier-purus.format.expected"),
            "la",
            "n) purus →",
            3,
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut parsed = parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
            config.locale_pack.as_ref().unwrap(),
        ));
        let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .unwrap()
            .code;
        assert_eq!(emitted.matches(marker).count(), count, "{emitted}");
        let expected_body = expected
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        assert_eq!(emitted.trim(), expected_body.trim());
        let mut reparsed = parse(lex_with_locale_pack(
            &emitted,
            config.locale_pack.as_ref().unwrap(),
        ));
        assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
        let program = reparsed.program.take().unwrap();
        let reanalysis = radix_semantic::analyze(&program, &config, &mut reparsed.interner);
        assert!(
            reanalysis.success(),
            "{:?}\n{emitted}",
            reanalysis.diagnostics
        );
    }
}

#[test]
fn elige_comma_corpus_reemits_and_reparses() {
    let fixture = include_str!("../../../corpus/format/elige-comma-arms.fab");
    let source = fixture.split_once("+++ faber\n").expect("faber section").1;
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .expect("load en pack");
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
        config.locale_pack.as_ref().unwrap(),
    ));
    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .expect("emit")
        .code;
    assert!(emitted.contains("case 1, 2, 3"), "{emitted}");
    assert_eq!(emitted.trim(), source.trim());
    let reparsed = parse(lex_with_locale_pack(
        &emitted,
        config.locale_pack.as_ref().unwrap(),
    ));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
}

#[test]
fn elige_comma_behavior_fixtures_analyze() {
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../corpus/behavior/match/switch-comma-values/main.fab"),
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/match/switch-comma-values-la/main.fab"),
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ text stdout")
            .next()
            .unwrap();
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut parsed = parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
        assert!(analysis.success(), "{locale}: {:?}", analysis.diagnostics);
    }
}

#[test]
fn array_marker_roundtrip() {
    let fixture = include_str!(
        "../../../corpus/behavior/bounded-acquisition/marked-named-spread-accept/main.fab"
    );
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
        config.locale_pack.as_ref().unwrap(),
    ));
    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(emitted.contains("[copy spread source]"), "{emitted}");
    let reparsed = parse(lex_with_locale_pack(
        &emitted,
        config.locale_pack.as_ref().unwrap(),
    ));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
}

#[test]
fn construction_equals_format_fixtures_canonicalize_and_reparse() {
    for (fixture, facts, binding) in [
        (
            include_str!("../../../corpus/format/keyword-ex-objectum.fab"),
            &[
                "nomen = \"Marcus\"",
                "aetas = 30",
                "urbs = \"Roma\"",
                "nomen = \"Julia\"",
                "epistula = \"julia@roma.com\"",
                "signatus = 100",
                "activus = true",
                "hospes = \"localis\"",
                "portus = 8080",
                "tutus = true",
                "signum = 1",
                "nomen = \"Gaius\"",
                "epistula = \"g@roma.com\"",
                "munus = \"admin\"",
                "datum = Relatus",
                "civis = Sodalis",
                "nomen = \"Claudia\"",
                "probatus = true",
                "modus = \"nigrum\"",
                "lingua = \"la\"",
            ][..],
            "let _ persona ←",
        ),
        (
            include_str!("../../../corpus/format/width-16/copy-with-changes-and-return.fab"),
            &["x = 1", "y = 2", "z = 3", "x = 0", "y = 0", "z = 0"][..],
            "let Point q ←",
        ),
        (
            include_str!("../../../corpus/format/width-12/lists-and-annotations.fab"),
            &["x = 1", "y = 2", "z = 3"][..],
            "let signed x ←",
        ),
        (
            "+++ faber\nmain {\n let cf32 z ← cf32 { re = 1.0, im = 2.0 }\n let cf32 w ← cf32 { re = 3.0 } from z\n}\n",
            &["re = 1.0", "im = 2.0", "re = 3.0"][..],
            "let cf32 w ←",
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let emit = |input: &str| {
            let mut parsed = parse(lex_with_locale_pack(
                input,
                config.locale_pack.as_ref().unwrap(),
            ));
            assert!(parsed.success(), "{:?}\n{input}", parsed.errors);
            let program = parsed.program.take().unwrap();
            let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
            assert!(analysis.success(), "{:?}\n{input}", analysis.diagnostics);
            let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
                config.locale_pack.as_ref().unwrap(),
            ));
            FaberCodegen::new(&analysis.types, &parsed.interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code
        };
        let emitted = emit(source);
        for fact in facts {
            assert!(source.contains(fact), "missing fixture fact {fact}");
            assert_eq!(
                source.matches(fact).count(),
                emitted.matches(fact).count(),
                "authored field equals separator not preserved: {fact}\n{emitted}"
            );
            assert!(
                !emitted.contains(&fact.replace(" = ", " ← ")),
                "field equals separator rewritten to arrow: {fact}\n{emitted}"
            );
        }
        assert!(
            source.contains(binding) && emitted.contains(binding),
            "{binding}\n{emitted}"
        );
        // Reparse the emitted text (emit asserts parse and analysis success)
        // and require a fixed point: preserved equals separators stay stable.
        assert_eq!(emit(&emitted), emitted);
    }
}

#[test]
fn construction_conversion_assign_remains_distinct() {
    let source = "class Box { mut signed a\n mut signed b }\nmain { let Box x ← Box { a = 10, b ↤ \"200\" ⊥ 0 } }";
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
        config.locale_pack.as_ref().unwrap(),
    ));
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(emitted.contains("b ↤ \"200\" ⊥ 0"), "{emitted}");
    assert!(emitted.contains("a = 10"), "{emitted}");
    let reparsed = parse(lex_with_locale_pack(
        &emitted,
        config.locale_pack.as_ref().unwrap(),
    ));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
}

#[test]
fn complex_call_retirement_and_tuple_ascription_roundtrip() {
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    for head in ["cf32", "cf64", "complex<f32>", "complex<float[1, 8, 23]>"] {
        let source = format!("main {{ let _ z ← {head}(1.0, 2.0) }}");
        let parsed = parse(lex_with_locale_pack(&source, &pack));
        assert_eq!(parsed.errors.len(), 1, "{source}: {:?}", parsed.errors);
        let error = &parsed.errors[0];
        assert_eq!(
            error.diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::ComplexCallConstructorRetired)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "form" && a.value == format!("{head}(re, im)"))
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "replacement"
                    && a.value == format!("{head} {{ re ← …, im ← … }}"))
        );
    }
    let source = "main { let cf32 z ← tuple<f32, f32> [1.0, 2.0] ∷ cf32 }";
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
        config.locale_pack.as_ref().unwrap(),
    ));
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(!emitted.contains("cf32("), "{emitted}");
    assert!(emitted.contains("∷ cf32"), "{emitted}");
    let reparsed = parse(lex_with_locale_pack(
        &emitted,
        config.locale_pack.as_ref().unwrap(),
    ));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
}

#[test]
fn complex_call_retirement_latin_parameterized_float() {
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("la"),
    )
    .unwrap();
    let source = "incipit { sit _ z ← complexus<fractus[1, 8, 23]>(1.0, 2.0) }";
    let parsed = parse(lex_with_locale_pack(source, &pack));
    assert_eq!(parsed.errors.len(), 1, "{:?}", parsed.errors);
    let error = &parsed.errors[0];
    assert_eq!(
        error.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ComplexCallConstructorRetired)
    );
    assert!(
        error.args.iter().any(|a| a.name == "replacement"
            && a.value == "complexus<fractus[1, 8, 23]> { re ← …, im ← … }"),
        "{:?}",
        error.args
    );
}

#[test]
fn awaited_destructuring_roundtrips_in_both_locales() {
    let la = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("la"),
    )
    .unwrap();
    let en = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let source = "functio par() fiet → lista<signatus> { redde [7, 8] }\nincipit fiet { sit [a, b] ← exspecta par()\n sit [?, ?] ← exspecta par()\n nota a + b }";
    let emit = |source: &str,
                from: &radix_semantic::locale::LocalePack,
                to: &radix_semantic::locale::LocalePack| {
        let mut parsed = parse(lex_with_locale_pack(source, from));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(from.clone());
        let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        FaberCodegen::new(&analysis.types, &parsed.interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &EnSurface(radix_semantic::locale::KeywordSurface::locale(to)),
            )
            .unwrap()
            .code
    };
    let latin = emit(source, &la, &la);
    assert!(latin.contains("[a, b] ← exspecta par()"), "{latin}");
    assert!(latin.contains("[?, ?] ← exspecta par()"), "{latin}");
    let english = emit(&latin, &la, &en);
    assert!(english.contains("[a, b] ← await par()"), "{english}");
    assert!(english.contains("[?, ?] ← await par()"), "{english}");
    let back = emit(&english, &en, &la);
    assert!(back.contains("[a, b] ← exspecta par()"), "{back}");
    let object = "genus Punctum { varia signatus x\n varia signatus y }\nfunctio fac() fiet → Punctum { redde Punctum { x = 1, y = 2 } }\nincipit fiet { sit {x, y} ← exspecta fac()\n nota x + y }";
    let object_en = emit(object, &la, &en);
    assert!(object_en.contains("{x, y} ← await fac()"), "{object_en}");
    let object_la = emit(&object_en, &en, &la);
    assert!(object_la.contains("{x, y} ← exspecta fac()"), "{object_la}");
}

#[test]
fn yield_await_roundtrips_in_both_locales() {
    let la = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("la"),
    )
    .unwrap();
    let en = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let emit = |source: &str,
                from: &radix_semantic::locale::LocalePack,
                to: &radix_semantic::locale::LocalePack| {
        let mut parsed = parse(lex_with_locale_pack(source, from));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(from.clone());
        let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        FaberCodegen::new(&analysis.types, &parsed.interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &EnSurface(radix_semantic::locale::KeywordSurface::locale(to)),
            )
            .unwrap()
            .code
    };
    let source = "functio valor() fiet → signatus { redde 9 }\nfunctio flumen() flumen → signatus {\n # before first\n cede exspecta valor()\n # before second\n cede exspecta valor() }";
    let latin = emit(source, &la, &la);
    assert!(latin.contains("# before first"), "{latin}");
    assert!(latin.contains("# before second"), "{latin}");
    assert_eq!(latin.matches("cede exspecta valor()").count(), 2, "{latin}");
    assert!(!latin.contains("__yield_await_"), "{latin}");
    let english = emit(&latin, &la, &en);
    assert_eq!(
        english.matches("yield await valor()").count(),
        2,
        "{english}"
    );
    let back = emit(&english, &en, &la);
    assert_eq!(back.matches("cede exspecta valor()").count(), 2, "{back}");
    let compound = "functio valor() fiet → signatus { redde 9 }\nfunctio flumen(bivalens b) flumen → signatus { cede exspecta (b ✓ valor() ✗ valor()) }\nfunctio aliud(bivalens b) fiet → signatus { redde exspecta (b ✓ valor() ✗ valor()) }";
    let regrouped = emit(compound, &la, &la);
    assert!(regrouped.contains("cede exspecta ("), "{regrouped}");
    assert!(regrouped.contains("redde exspecta ("), "{regrouped}");
    let _ = emit(&regrouped, &la, &en);
    let destructure = "functio par() fiet → lista<signatus> { redde [1, 2] }\nfunctio f(bivalens b) fiet → signatus { sit [a, c] ← exspecta (b ✓ par() ✗ par())\n redde a + c }";
    let regrouped = emit(destructure, &la, &la);
    assert!(regrouped.contains("← exspecta ("), "{regrouped}");
    let _ = emit(&regrouped, &la, &en);
    let discard = "functio p() fiet → signatus { redde 1 }\nfunctio f(bivalens b) fiet { exspecta (b ✓ p() ✗ p()) }";
    let regrouped = emit(discard, &la, &la);
    assert!(regrouped.contains("exspecta ("), "{regrouped}");
    let _ = emit(&regrouped, &la, &en);
    let binding = "functio valor() fiet → signatus { redde 9 }\nfunctio f(bivalens b) fiet → signatus { sit _ a ← exspecta (b ✓ valor() ✗ valor())\n sit signatus ? ← exspecta valor()\n sit signatus c ↢ valor()\n redde a + c }";
    let latin_binding = emit(binding, &la, &la);
    assert!(latin_binding.contains("a ← exspecta ("), "{latin_binding}");
    assert!(
        latin_binding.contains("? ← exspecta valor()"),
        "{latin_binding}"
    );
    assert!(latin_binding.contains("c ↢ valor()"), "{latin_binding}");
    let en_binding = emit(&latin_binding, &la, &en);
    assert!(en_binding.contains("a ← await ("), "{en_binding}");
    assert!(en_binding.contains("? ← await valor()"), "{en_binding}");
    assert!(en_binding.contains("c ↢ valor()"), "{en_binding}");
    let _ = emit(&en_binding, &en, &la);
    // An authored await binding followed by a yield is not this expansion.
    let separate = "functio valor() fiet → signatus { redde 9 }\nfunctio flumen() flumen → signatus { sit _ x ← exspecta valor()\n cede x }";
    let output = emit(separate, &la, &la);
    assert!(output.contains("cede x"), "{output}");
    assert!(!output.contains("cede exspecta valor()"), "{output}");
}

#[test]
fn three_shape_corpus_round_trips_in_both_locales() {
    for (locale, fixture) in [
        (
            "en",
            include_str!(
                "../../../corpus/reference/concept/three-shape-body/three-shape-body-en.fab"
            ),
        ),
        (
            "la",
            include_str!(
                "../../../corpus/reference/concept/three-shape-body/three-shape-body-la.fab"
            ),
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let emit = |source: &str| {
            let parsed = parse(lex_with_locale_pack(
                source,
                config.locale_pack.as_ref().unwrap(),
            ));
            assert!(parsed.success(), "{locale}: {:?}\n{source}", parsed.errors);
            let mut interner = parsed.interner;
            let analysis =
                radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut interner);
            assert!(
                analysis.success(),
                "{locale}: {:?}\n{source}",
                analysis.diagnostics
            );
            let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
                config.locale_pack.as_ref().unwrap(),
            ));
            FaberCodegen::new(&analysis.types, &interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code
        };
        let first = emit(source);
        let second = emit(&first);
        assert_eq!(first, second, "{locale}");
    }
}

#[test]
fn closure_block_format_fixtures_reemit() {
    for (fixture, expected) in [
        (
            include_str!("../../../corpus/format/reemit-closure-block-modifiers.fab"),
            include_str!("../../../corpus/format/reemit-closure-block-modifiers.format.expected"),
        ),
        (
            include_str!("../../../corpus/format/reemit-comment-and-blank-runs.fab"),
            include_str!("../../../corpus/format/reemit-comment-and-blank-runs.format.expected"),
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let expected = expected.split_once("+++ faber\n").unwrap().1;
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let mut input = source.to_owned();
        for _ in 0..2 {
            let mut parsed = parse(lex_with_locale_pack(
                &input,
                config.locale_pack.as_ref().unwrap(),
            ));
            assert!(parsed.success(), "{:?}", parsed.errors);
            let program = parsed.program.take().unwrap();
            let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
            assert!(analysis.success(), "{:?}", analysis.diagnostics);
            let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
                config.locale_pack.as_ref().unwrap(),
            ));
            input = FaberCodegen::new(&analysis.types, &parsed.interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code;
            assert_eq!(input.trim(), expected.trim());
        }
    }
}

#[test]
fn closure_anonymous_fn_runtime_fixture_analyzes() {
    let fixture = include_str!("../../../corpus/behavior/anonymous-fn/three-shapes/main.fab");
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
}

#[test]
fn closure_reference_fixtures_analyze() {
    for fixture in [
        include_str!(
            "../../../corpus/reference/concept/failable-in-closure/failable-in-closure.fab"
        ),
        include_str!("../../../corpus/reference/operator-group/therefore/do-block-no-arrow.fab"),
        include_str!("../../../corpus/reference/operator-group/therefore/capture-self.fab"),
        include_str!("../../../corpus/reference/keyword/clausura/error-channel.fab"),
        include_str!("../../../corpus/reference/keyword/clausura/shared-capture.fab"),
        include_str!("../../../corpus/reference/keyword/clausura/fac-block.fab"),
        include_str!("../../../corpus/reference/keyword/clausura/capture-mut-argument.fab"),
        include_str!("../../../corpus/reference/keyword/clausura/capture-field-write.fab"),
        include_str!("../../../corpus/reference/keyword/clausura/capture-mut-binder.fab"),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .unwrap();
        let mut parsed = parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
    }
}

#[test]
fn closure_retired_wrapper_fixtures_report_migration_id() {
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../corpus/behavior/anonymous-fn/retired-wrapper-en/main.fab"),
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/anonymous-fn/retired-wrapper-la/main.fab"),
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let result = parse(lex_with_locale_pack(source, &pack));
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ClosureDoWrapperRetired)),
            "{:?}",
            result.errors
        );
    }
}

#[test]
fn closure_then_shape_roundtrips_in_both_locales() {
    for (locale, source, expected) in [
        (
            "en",
            "fn apply((signed) → signed f, signed x) → signed { return f(x) }\nmain {\n print apply(fn (signed x) → signed then return x, 3)\n let () → signed a ← fn () → signed then\n # kept comment\n return 3\n let () → signed b ← fn () { return 4 }\n let () → signed c ← fn () ∴ 5\n let () → void d ← fn () then return\n let () → void e ← fn () then do { return }\n let _ f ← fn () pure → signed ⇥ signed then return 7\n let () → void g ← fn () then print 8\n let _ h ← fn () ⇥ signed then return\n}",
            "then return",
        ),
        (
            "la",
            "functio applica((signatus) → signatus f, signatus x) → signatus { redde f(x) }\nincipit {\n scribe applica(functio (signatus x) → signatus ergo redde x, 3)\n sit () → signatus a ← functio () → signatus ergo\n # kept comment\n redde 3\n sit () → signatus b ← functio () { redde 4 }\n sit () → signatus c ← functio () ∴ 5\n sit () → vacuum d ← functio () ergo redde\n sit () → vacuum e ← functio () ergo fac { redde }\n sit _ f ← functio () purus → signatus ⇥ signatus ergo redde 7\n sit () → vacuum g ← functio () ergo scribe 8\n sit _ h ← functio () ⇥ signatus ergo redde\n}",
            "ergo redde",
        ),
    ] {
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let mut input = source.to_owned();
        let mut first = String::new();
        for pass in 0..2 {
            let mut parsed = parse(lex_with_locale_pack(
                &input,
                config.locale_pack.as_ref().unwrap(),
            ));
            assert!(parsed.success(), "{:?}\n{input}", parsed.errors);
            let analysis = radix_semantic::analyze(
                parsed.program.as_ref().unwrap(),
                &config,
                &mut parsed.interner,
            );
            assert!(analysis.success(), "{:?}\n{input}", analysis.diagnostics);
            let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
                config.locale_pack.as_ref().unwrap(),
            ));
            let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code;
            assert!(emitted.contains(expected), "{emitted}");
            assert!(
                emitted.contains(if locale == "en" {
                    "then\n    # kept comment\n    return 3"
                } else {
                    "ergo\n    # kept comment\n    redde 3"
                }),
                "{emitted}"
            );
            assert!(
                emitted.contains(if locale == "en" {
                    "fn () {"
                } else {
                    "functio () {"
                }),
                "{emitted}"
            );
            assert!(emitted.contains("∴ 5"), "{emitted}");
            assert!(
                emitted.contains(if locale == "en" {
                    "then return x, 3)"
                } else {
                    "ergo redde x, 3)"
                }),
                "{emitted}"
            );
            assert!(
                emitted.contains(if locale == "en" {
                    "⇥ signed then return"
                } else {
                    "⇥ signatus ergo redde"
                }),
                "{emitted}"
            );
            assert!(
                emitted.contains(if locale == "en" {
                    "then print 8"
                } else {
                    "ergo nota 8"
                }),
                "{emitted}"
            );
            assert!(
                emitted.contains(if locale == "en" {
                    "pure → signed ⇥ signed then return 7"
                } else {
                    "purus → signatus ⇥ signatus ergo redde 7"
                }),
                "{emitted}"
            );
            assert!(
                emitted.contains(if locale == "en" {
                    "then do {"
                } else {
                    "ergo fac {"
                }),
                "{emitted}"
            );
            if pass == 0 {
                first = emitted.clone();
            } else {
                assert_eq!(first, emitted);
            }
            input = emitted;
        }
    }
}

#[test]
fn heap_directions_survive_authored_type_emission() {
    let source = include_str!("../../../corpus/behavior/heap/direction-reemit/main.fab")
        .split_once("+++ faber\n")
        .unwrap()
        .1;
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(
        config.locale_pack.as_ref().unwrap(),
    ));
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(emitted.contains("heap<signed, via desc>"), "{emitted}");
    assert!(
        emitted.contains("heap<signed, size 8, via desc>"),
        "{emitted}"
    );
    assert!(!emitted.contains("via asc"), "{emitted}");
    let mut reparsed = parse(lex_with_locale_pack(
        &emitted,
        config.locale_pack.as_ref().unwrap(),
    ));
    assert!(reparsed.success(), "{:?}: {emitted}", reparsed.errors);
    let program = reparsed.program.take().unwrap();
    let result = radix_semantic::analyze(&program, &config, &mut reparsed.interner);
    assert!(result.success(), "{:?}: {emitted}", result.diagnostics);
}

#[test]
fn descending_heap_emits_localized_via_and_round_trips() {
    let source = include_str!("../../../corpus/behavior/heap/direction-reemit/main.fab")
        .split_once("+++ faber\n")
        .unwrap()
        .1;
    let english = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let german = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("de"),
    )
    .unwrap();
    let mut parsed = parse(lex_with_locale_pack(source, &english));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = PassConfig::base();
    config.locale_pack = Some(english);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = EnSurface(radix_semantic::locale::KeywordSurface::locale(&german));
    let radix_hir::HirItemKind::Function(function) = &analysis.hir.as_ref().unwrap().items[0].kind
    else {
        panic!("function")
    };
    let canonical = FaberCodegen::new(&analysis.types, &parsed.interner).type_to_faber(
        function.params[3].ty,
        &Default::default(),
        &surface,
    );
    assert_eq!(canonical, "heap<ganzzahl, größe 8, über absteigend>");
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(emitted.contains("größe 8, über absteigend"), "{emitted}");
    assert!(!emitted.contains("via desc"), "{emitted}");
    let mut reparsed = parse(lex_with_locale_pack(&emitted, &german));
    assert!(reparsed.success(), "{:?}: {emitted}", reparsed.errors);
    config.locale_pack = Some(german);
    let result = radix_semantic::analyze(
        reparsed.program.as_ref().unwrap(),
        &config,
        &mut reparsed.interner,
    );
    assert!(result.success(), "{:?}: {emitted}", result.diagnostics);
}
