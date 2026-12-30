//! Semantic typing, locale canonicalization, target gating, and borrow-region tests
//! for receiver-bound zero-copy text and ASCII byte views (`.bytes()` / `.octeti()`).

use crate::test_support::{AnalyzedFixture, analyze_source_la, analyze_source_with_config};
use crate::{PassConfig, SemanticResult};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze_en_on(target: Target, source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(target);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    analyze_en_on(Target::MirClif, source)
}

fn error_ids(result: &SemanticResult) -> Vec<(&'static str, Option<DiagnosticId>)> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| {
            (
                crate::catalog_semantic::semantic_spec(d.kind).code,
                d.diagnostic_id,
            )
        })
        .collect()
}

#[test]
fn text_bytes_view_accepts_unbounded_and_bounded_string_and_ascii_in_en() {
    let source = r#"
main {
    let string text ← "Aé"
    let ascii plain ← 'abc'
    let string<size 2> btext ← "Aé"
    let ascii<size 3> bplain ← 'abc'
    let ref list<b8> v1 ← text.bytes()
    let ref list<b8> v2 ← plain.bytes()
    let ref list<b8> v3 ← btext.bytes()
    let ref list<b8> v4 ← bplain.bytes()
    let u8 b ← v1[1] ↦ u8
    let signed total ← v1.length() + v2.length() + v3.length() + v4.length() + (b ↦ signed)
    if total ≡ 0 { }
}
"#;
    let found = error_ids(&analyze_en(source));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn text_bytes_view_accepts_latin_binding_and_reading() {
    let source = r#"
functio lege(de textus text) → de lista<b8> {
    redde text.octeti()
}

incipit {
    sit textus text ← "abc"
    sit ascii planum ← 'xy'
    de lista<b8> a ← lege(de text)
    de lista<b8> b ← planum.octeti()
    sit u8 x ← a[1] ↦ u8
    sit signatus n ← b.longitudo()
    sit signatus m ← (x ↦ signatus) + n
    si m ≡ 0 { }
}
"#;
    let analyzed = analyze_source_la(source);
    let found = error_ids(&analyzed);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn text_bytes_view_rejects_internal_canonical_spelling_in_en_and_la() {
    let en_src = r#"
main {
    let string text ← "abc"
    let ref list<b8> v ← text.prospectus_octetorum()
}
"#;
    assert!(
        error_ids(&analyze_en(en_src))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::UnknownMethod)),
        "{:?}",
        error_ids(&analyze_en(en_src))
    );

    let la_src = r#"
incipit {
    sit textus text ← "abc"
    de lista<b8> v ← text.prospectus_octetorum()
}
"#;
    let la_found = error_ids(&analyze_source_la(la_src));
    assert!(
        la_found
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::UnknownMethod)),
        "{la_found:?}"
    );
}

#[test]
fn text_bytes_view_gates_unsupported_targets_and_admits_clif_and_rust() {
    let source = r#"
main {
    let string text ← "abc"
    let ref list<b8> view ← text.bytes()
    let signed n ← view.length()
    if n ≡ 0 { }
}
"#;
    for supported in [
        Target::MirClif,
        Target::HirRust,
        Target::HirFhir,
        Target::HirFaber,
    ] {
        let found = error_ids(&analyze_en_on(supported, source));
        assert!(found.is_empty(), "{supported:?}: {found:?}");
    }
    for unsupported in [Target::MirWasm, Target::MirStepper] {
        let found = error_ids(&analyze_en_on(unsupported, source));
        assert!(
            found
                .iter()
                .any(|(_, id)| *id == Some(DiagnosticId::TextBytesViewTargetUnsupported)),
            "{unsupported:?}: {found:?}"
        );
    }
}

#[test]
fn text_bytes_view_rejects_source_write_replace_mut_borrow_and_own_while_live() {
    let write_element = r#"
main {
    mut string text ← "abc"
    let ref list<b8> view ← text.bytes()
    text[0] ← 'x'
    let signed n ← view.length()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(write_element))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::WriteWhileBorrowed)),
        "{:?}",
        error_ids(&analyze_en(write_element))
    );

    let replace = r#"
main {
    mut string text ← "abc"
    let ref list<b8> view ← text.bytes()
    text ← "xyz"
    let signed n ← view.length()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(replace))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::WriteWhileBorrowed)),
        "{:?}",
        error_ids(&analyze_en(replace))
    );

    let mut_borrow = r#"
fn touch(mut string s) {
    s ← "z"
}
main {
    mut string text ← "abc"
    let ref list<b8> view ← text.bytes()
    touch(mut text)
    let signed n ← view.length()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(mut_borrow))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::MutableBorrowConflict)),
        "{:?}",
        error_ids(&analyze_en(mut_borrow))
    );

    let own_transfer = r#"
fn consume(own string s) {
    if s.length() ≡ 0 { }
}
main {
    mut string text ← "abc"
    let ref list<b8> view ← text.bytes()
    consume(own text)
    let signed n ← view.length()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(own_transfer))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::CannotMoveWhileBorrowed)),
        "{:?}",
        error_ids(&analyze_en(own_transfer))
    );
}

#[test]
fn text_bytes_view_rejects_write_through_view_and_closure_capture() {
    let write_through = r#"
main {
    let string text ← "abc"
    ref list<b8> view ← text.bytes()
    view[0] ← 1 ↦ b8
}
"#;
    assert!(
        error_ids(&analyze_en(write_through))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::AssignThroughRef)),
        "{:?}",
        error_ids(&analyze_en(write_through))
    );

    let closure_capture = r#"
main {
    let string text ← "abc"
    let ref list<b8> view ← text.bytes()
    let _ f ← fn () → signed { return view.length() }
    let signed n ← f()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(closure_capture))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeClosure)),
        "{:?}",
        error_ids(&analyze_en(closure_capture))
    );
}

#[test]
fn text_bytes_view_allows_source_mutation_after_last_view_use() {
    let source = r#"
main {
    mut string text ← "abc"
    let ref list<b8> view ← text.bytes()
    let signed n ← view.length()
    text[0] ← 'x'
    if n + text.length() ≡ 0 { }
}
"#;
    let found = error_ids(&analyze_en(source));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn text_bytes_view_tracks_aliases_projections_and_caller_returned_borrows() {
    let alias_conflict = r#"
main {
    mut string text ← "abc"
    let ref string alias ← text
    let ref list<b8> view ← alias.bytes()
    text[0] ← 'x'
    let signed n ← view.length()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(alias_conflict))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::WriteWhileBorrowed)),
        "{:?}",
        error_ids(&analyze_en(alias_conflict))
    );

    let returned_keeps_borrowed = r#"
fn view(ref string text) → ref list<b8> {
    return text.bytes()
}
main {
    mut string text ← "abc"
    let ref list<b8> bytes ← view(ref text)
    text[0] ← 'x'
    let signed n ← bytes.length()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(returned_keeps_borrowed))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::WriteWhileBorrowed)),
        "{:?}",
        error_ids(&analyze_en(returned_keeps_borrowed))
    );

    let valid_returns = r#"
class Label {
    let string text

    fn view() → ref list<b8> {
        return self.text.bytes()
    }
}

fn direct(ref string text) → ref list<b8> {
    let ref list<b8> bytes ← text.bytes()
    return bytes
}

fn forward(ref string text) → ref list<b8> {
    return direct(ref text)
}

fn select(ref Label left, ref Label right, bool choose) → ref list<b8> {
    let ref list<b8> view ← choose ✓ left.text.bytes() ✗ right.text.bytes()
    return view
}

main {
    let Label a ← Label { text ← "α" }
    let Label b ← Label { text ← "é" }
    let ref list<b8> v1 ← a.view()
    let ref list<b8> v2 ← forward(ref a.text)
    let ref list<b8> v3 ← select(ref a, ref b, false)
    if v1.length() + v2.length() + v3.length() ≡ 0 { }
}
"#;
    let found = error_ids(&analyze_en(valid_returns));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn text_bytes_view_rejects_escaping_and_unknown_origin_returns_and_temp_stores() {
    let local_escape = r#"
fn make() → ref list<b8> {
    let string text ← "abc"
    return text.bytes()
}
main {}
"#;
    assert!(
        error_ids(&analyze_en(local_escape))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeReturn)),
        "{:?}",
        error_ids(&analyze_en(local_escape))
    );

    let owned_escape = r#"
fn make(own string text) → ref list<b8> {
    return text.bytes()
}
main {}
"#;
    assert!(
        error_ids(&analyze_en(owned_escape))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeReturn)),
        "{:?}",
        error_ids(&analyze_en(owned_escape))
    );

    let temp_escape = r#"
fn make() → ref list<b8> {
    return ("abc" ↦ string).bytes()
}
main {}
"#;
    assert!(
        error_ids(&analyze_en(temp_escape))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeReturn)),
        "{:?}",
        error_ids(&analyze_en(temp_escape))
    );

    let range_slice_escape = r#"
fn make(ref string text) → ref list<b8> {
    return text[0 ‥ 1].bytes()
}
main {}
"#;
    assert!(
        error_ids(&analyze_en(range_slice_escape))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeReturn)),
        "{:?}",
        error_ids(&analyze_en(range_slice_escape))
    );

    let mixed_branch_escape = r#"
fn make(ref string a, bool choose) → ref list<b8> {
    return choose ✓ a.bytes() ✗ ("x" ↦ string).bytes()
}
main {}
"#;
    assert!(
        error_ids(&analyze_en(mixed_branch_escape))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeReturn)),
        "{:?}",
        error_ids(&analyze_en(mixed_branch_escape))
    );

    let unknown_origin = r#"
fn opaque(ref string text) → ref list<b8> {
    return opaque(ref text)
}
fn forward(ref string text) → ref list<b8> {
    return opaque(ref text)
}
main {}
"#;
    assert!(
        error_ids(&analyze_en(unknown_origin))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeReturn)),
        "{:?}",
        error_ids(&analyze_en(unknown_origin))
    );

    let temp_store = r#"
main {
    ref list<b8> view ← ("é" ↦ string).bytes()
    let signed n ← view.length()
    if n ≡ 0 { }
}
"#;
    assert!(
        error_ids(&analyze_en(temp_store))
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::RefViewEscapeStore)),
        "{:?}",
        error_ids(&analyze_en(temp_store))
    );

    let immediate_temp_read = r#"
main {
    let u8 byte ← ("é" ↦ string).bytes()[1] ↦ u8
    if byte ≡ 0 { }
}
"#;
    let found = error_ids(&analyze_en(immediate_temp_read));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn text_bytes_view_latin_conflict_reports_write_while_borrowed() {
    let source = r#"
incipit {
    varia textus text ← "abc"
    de lista<b8> view ← text.octeti()
    text[0] ← 'x'
    sit signatus n ← view.longitudo()
    si n ≡ 0 { }
}
"#;
    let analyzed = analyze_source_la(source);
    let found = error_ids(&analyzed);
    assert!(
        found
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::WriteWhileBorrowed)),
        "{found:?}"
    );
}
