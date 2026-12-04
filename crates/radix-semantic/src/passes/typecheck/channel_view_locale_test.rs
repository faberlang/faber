//! Reader-locale handling of the directional channel (`sermo`) view methods.
//!
//! en spells the view constructors `send<T>()` / `recv<T>()` and the view
//! methods `get` / `finish` / `drain` / `cursor`; the Latin spellings are a
//! wrong-locale miss (`unknown_method`) under en, like any intrinsic method,
//! and stay the only spelling under la. `sink` is not a projected row and keeps one spelling everywhere.

use crate::locale::LocalePack;
use crate::test_support::{self, AnalyzedFixture};
use crate::{PassConfig, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn pack(id: &str) -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(id))
        .expect("installed pack should load")
}

fn analyze(id: &str, source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(pack(id));
    test_support::analyze_source_with_config(source, config)
}

fn unknown_method_count(result: &AnalyzedFixture) -> usize {
    result
        .diagnostics
        .iter()
        .filter(|error| {
            error.kind == SemanticErrorKind::MemberUndefined
                && error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownMethod)
        })
        .count()
}

fn has_id(result: &AnalyzedFixture, id: DiagnosticId) -> bool {
    result
        .diagnostics
        .iter()
        .any(|error| error.diagnostic_id == Some(id))
}

fn en_program(body: &str) -> String {
    format!("main {{\n    let channel s ← call 'runtime:echo' (\"salve\")\n{body}\n}}\n")
}

fn la_program(body: &str) -> String {
    format!("incipit {{\n    sit sermo s ← ad 'runtime:echo' (\"salve\")\n{body}\n}}\n")
}

#[test]
fn en_accepts_every_projected_channel_view_spelling() {
    let source = en_program(
        "    let send<string> m ← s.send<string>()\n\
         \x20   m.sink(\"ping\")\n\
         \x20   let status out ← m.finish()\n\
         \x20   let receive<string> t ← s.receive<string>()\n\
         \x20   for from t.iterator() let frame {\n    }\n\
         \x20   let status done ← t.finish()\n\
         \x20   let receive<string> t2 ← s.receive<string>()\n\
         \x20   let frame<string> ∪ none got ← t2.get()\n\
         \x20   let receive<string> t3 ← s.receive<string>()\n\
         \x20   let string drained ← t3.drain()",
    );
    let result = analyze("en", &source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn en_refuses_each_latin_channel_view_spelling() {
    // One Latin spelling per case: the view constructors on the conversation
    // and each projected method on its view.
    let cases = [
        "    let send<string> m ← s.meus<string>()",
        "    let receive<string> t ← s.tuus<string>()",
        "    let send<string> m ← s.send<string>()\n    let status x ← m.fini()",
        "    let receive<string> t ← s.receive<string>()\n    let status x ← t.fini()",
        "    let receive<string> t ← s.receive<string>()\n    let frame<string> ∪ none g ← t.accipe()",
        "    let receive<string> t ← s.receive<string>()\n    let string d ← t.exhauri()",
    ];
    for body in cases {
        let result = analyze("en", &en_program(body));
        assert!(
            unknown_method_count(&result) >= 1,
            "expected unknown_method for {body:?}, got {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn en_refuses_the_retired_english_channel_view_spellings() {
    let cases = [
        (
            "    let _ inbound ← s.recv<string>()",
            DiagnosticId::MethodCallTypeArgs,
        ),
        (
            "    let receive<string> t ← s.receive<string>()\n    let _ frames ← t.cursor()",
            DiagnosticId::UnknownMethod,
        ),
    ];
    for (body, id) in cases {
        let result = analyze("en", &en_program(body));
        assert!(
            has_id(&result, id),
            "expected {id:?} for {body:?}, got {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn la_keeps_the_latin_channel_view_spellings_and_refuses_the_en_ones() {
    let latin = la_program(
        "    sit meus<textus> m ← s.meus<textus>()\n\
         \x20   m.sink(\"ping\")\n\
         \x20   sit status out ← m.fini()\n\
         \x20   sit tuus<textus> t ← s.tuus<textus>()\n\
         \x20   sit scrinium<textus> ∪ nihil got ← t.accipe()\n\
         \x20   sit tuus<textus> t2 ← s.tuus<textus>()\n\
         \x20   sit textus drained ← t2.exhauri()",
    );
    let result = analyze("la", &latin);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    for body in [
        "    sit meus<textus> m ← s.send<textus>()",
        "    sit tuus<textus> t ← s.receive<textus>()",
    ] {
        let result = analyze("la", &la_program(body));
        assert!(
            !result.is_ok(),
            "la must refuse the en spelling in {body:?}"
        );
    }
}

#[test]
fn locale_resolution_distinguishes_projected_canonical_and_unknown_methods() {
    let projected = analyze(
        "en",
        &en_program("    let send<string> m ← s.send<string>()"),
    );
    assert!(projected.is_ok(), "{:?}", projected.diagnostics);

    for method in ["meus", "not_a_channel_method"] {
        let source = en_program(&format!("    let _ m ← s.{method}()"));
        let result = analyze("en", &source);
        assert!(
            has_id(&result, DiagnosticId::UnknownMethod),
            "{method}: {:?}",
            result.diagnostics
        );
    }
    let latin = analyze(
        "la",
        &la_program("    sit meus<textus> m ← s.meus<textus>()"),
    );
    assert!(latin.is_ok(), "{:?}", latin.diagnostics);
}
