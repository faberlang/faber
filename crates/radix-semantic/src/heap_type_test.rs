#![cfg(feature = "private-tests")]
//! Heap surface acceptance and named failure evidence through the semantic pipeline.

use crate::{PassConfig, analyze, locale};
use radix_diagnostics::DiagnosticId;

fn body(case: &str) -> &str {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
}

fn analyze_heap_case(case: &str) -> crate::SemanticResult {
    let pack =
        locale::LocalePack::from_toml_path(locale::workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(body(case), &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    )
}

#[test]
fn heap_generic_alias_preserves_size_and_direction() {
    let analysis = analyze_heap_case(include_str!(
        "../../../corpus/behavior/heap/generic-alias/main.fab"
    ));
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
}

#[test]
fn heap_semantic_rejections_keep_structured_diagnostics() {
    for (case, diagnostic) in [
        (
            include_str!("../../../corpus/behavior/heap/rejects-unordered/main.fab"),
            DiagnosticId::HeapElementUnordered,
        ),
        (
            include_str!("../../../corpus/behavior/heap/rejects-alias-unordered/main.fab"),
            DiagnosticId::HeapElementUnordered,
        ),
        (
            include_str!("../../../corpus/behavior/heap/rejects-generic-unordered/main.fab"),
            DiagnosticId::HeapElementUnordered,
        ),
        (
            include_str!("../../../corpus/behavior/heap/rejects-sink-type/main.fab"),
            DiagnosticId::SinkIntoItemTypeMismatch,
        ),
        (
            include_str!("../../../corpus/behavior/heap/rejects-four-slots/main.fab"),
            DiagnosticId::HeapArity,
        ),
        (
            include_str!("../../../corpus/behavior/heap/rejects-negative-capacity/main.fab"),
            DiagnosticId::BoundedCapacityNotNatural,
        ),
        (
            include_str!("../../../corpus/behavior/heap/rejects-pushed-type/main.fab"),
            DiagnosticId::SemanticArgumentTypeMismatch,
        ),
        (
            include_str!("../../../corpus/behavior/heap/rejects-direction-mismatch/main.fab"),
            DiagnosticId::SemanticArgumentTypeMismatch,
        ),
    ] {
        let analysis = analyze_heap_case(case);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(diagnostic)),
            "{diagnostic:?}: {:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn heap_latin_surface_resolves_all_methods() {
    let case = include_str!("../../../corpus/behavior/heap/priority-la/main.fab");
    crate::test_support::assert_accepts_la(body(case));
}

#[test]
fn heap_equality_is_rejected_for_whole_heaps_and_heap_fields() {
    // No target carrier compares heaps, so a whole heap is never an equality
    // operand, whether spelled by the type word or through an alias.
    crate::test_support::assert_rejects_with_id_la(
        "functio eq(heap<signatus> a, heap<signatus> b) → bivalens { redde a ≡ b }",
        DiagnosticId::HeapEqualityUnsupported,
    );
    let alias = analyze_heap_case(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\ntype H = heap<signed>\n\nfn eq(H a, H b) → bool {\n    return a ≡ b\n}\n\n+++ text stdout\n",
    );
    assert!(
        alias
            .diagnostics
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::HeapEqualityUnsupported)),
        "{:?}",
        alias.diagnostics
    );
    // A heap field makes its nominal owner non-comparable, naming the field.
    let result = crate::test_support::analyze_source_la(
        "genus Capsa { varia heap<signatus> res }\nfunctio eq(Capsa a, Capsa b) → bivalens { redde a ≡ b }",
    );
    assert!(
        result.diagnostics.iter().any(|err| err.diagnostic_id
            == Some(DiagnosticId::EqualityFieldNotComparable)
            && err
                .args
                .iter()
                .any(|arg| arg.name == "field" && arg.value == "res")),
        "{:?}",
        result.diagnostics
    );
    // A bounded or descending heap field is refused the same way.
    crate::test_support::assert_rejects_with_id_la(
        "genus Capsa { varia heap<signatus, magnitudo 4, via descendens> res }\nfunctio eq(Capsa a, Capsa b) → bivalens { redde a ≡ b }",
        DiagnosticId::EqualityFieldNotComparable,
    );
}

#[test]
fn optional_heap_equality_is_rejected_but_null_checks_are_valid() {
    for (declaration, carrier) in [
        ("", "heap<signed> ∪ none"),
        ("type H = heap<signed> ∪ none", "H"),
        ("type Inner = heap<signed>\ntype H = Inner ∪ none", "H"),
        (
            "type Optional = heap<signed> ∪ none\ntype H = Optional",
            "H",
        ),
    ] {
        for op in ["≡", "≢"] {
            let source = format!(
                "+++ faber\n{declaration}\nfn eq({carrier} a, {carrier} b) → bool {{ return a {op} b }}\n"
            );
            let result = analyze_heap_case(&source);
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(DiagnosticId::HeapEqualityUnsupported)),
                "{declaration}, {op}: {:?}",
                result.diagnostics
            );
            for expression in [format!("a {op} null"), format!("null {op} a")] {
                let source = format!(
                    "+++ faber\n{declaration}\nfn check({carrier} a) → bool {{ return {expression} }}\n"
                );
                let result = analyze_heap_case(&source);
                assert!(result.success(), "{expression}: {:?}", result.diagnostics);
            }
        }
    }
}
