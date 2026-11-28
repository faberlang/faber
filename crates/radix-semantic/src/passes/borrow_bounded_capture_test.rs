//! SEM067 refuses closure captures of bounded-buffer places, including nested and projected uses.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config, issue};

const CAPTURE: &str = "bounded_buffer_capture";

fn analyze(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn capture_errors(source: &str) -> Vec<crate::SemanticError> {
    analyze(source)
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error() && issue(diagnostic) == Some(CAPTURE))
        .cloned()
        .collect()
}

fn assert_sem067(errors: &[crate::SemanticError]) {
    assert!(!errors.is_empty(), "expected SEM067 bounded_buffer_capture");
    for error in errors {
        assert_eq!(error.kind, SemanticErrorKind::BoundedBufferCapture);
        assert_eq!(issue(error), Some(CAPTURE));
        assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        let help = crate::catalog_semantic::semantic_help(error.kind, &error.args)
            .expect("SEM067 has parameter-passing help");
        for choice in ["`copy`", "`own`", "`ref`", "closure parameter"] {
            assert!(help.contains(choice), "missing {choice:?} in help: {help}");
        }
    }
}

#[test]
fn direct_bounded_buffer_capture_is_sem067() {
    let errors = capture_errors(
        "main {\n    let list<int, size 4> values ← [1]\n    let () → int read ← () → int ∴ values[0]\n    print read()\n}\n",
    );
    assert_sem067(&errors);
}

#[test]
fn nested_closure_capture_is_sem067() {
    let errors = capture_errors(
        "main {\n    let list<int, size 4> values ← [1]\n    let () → void outer ← () → void ∴ do {\n        let () → int inner ← () → int ∴ values[0]\n        print inner()\n    }\n    outer()\n}\n",
    );
    assert_sem067(&errors);
    assert_eq!(
        errors.len(),
        2,
        "both nested capture sites must be diagnosed"
    );
}

#[test]
fn bounded_projection_capture_is_sem067() {
    let errors = capture_errors(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let Holder holder ← Holder { values = [1] }\n    let () → int read ← () → int ∴ holder.values[0]\n    print read()\n}\n",
    );
    assert_sem067(&errors);
}

#[test]
fn closure_local_and_parameter_bounded_buffers_are_not_outer_captures() {
    let result = analyze(
        "main {\n    let list<int, size 4> outside ← [9]\n    let list<int, size 4> local_reader ← [1]\n    let () → int local ← () → int ∴ do {\n        let list<int, size 4> local_values ← [2]\n        return local_values[0]\n    }\n    let list<int, size 4> parameter_reader ← [3]\n    let (list<int, size 4>) → int param ← (list<int, size 4> values) → int ∴ values[0]\n    print local() + param(parameter_reader) + outside[0]\n}\n",
    );
    let captures = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error() && issue(diagnostic) == Some(CAPTURE))
        .collect::<Vec<_>>();
    assert!(
        captures.is_empty(),
        "unexpected capture diagnostic: {captures:?}"
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "the local and parameter control case must be well-typed: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error() && diagnostic.kind == SemanticErrorKind::BoundedBufferCapture
        }),
        "closure locals and parameters are not outer captures: {:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_named_path_bind_is_sem067() {
    let result = analyze(
        "main {\n    let list<int, size 4> a ← [1]\n    let list<int, size 4> b ← a\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    let help = crate::catalog_semantic::semantic_help(errors[0].kind, &errors[0].args).unwrap();
    for choice in ["`copy`", "`own`", "`ref`"] {
        assert!(help.contains(choice));
    }
    assert!(!help.contains("closure parameter"));
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_explicit_copy_and_fresh_bind_are_allowed() {
    let result = analyze(
        "main {\n    let list<int, size 4> a ← [1]\n    let list<int, size 4> b ← copy a\n    print b[0]\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_projected_bind_is_sem067() {
    let result = analyze(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let Holder h ← Holder { values = [1] }\n    let list<int, size 4> b ← h.values\n    print b[0]\n}\n",
    );
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
            .count(),
        1,
        "{:?}",
        result.diagnostics
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_own_ref_and_argument_borrows_are_allowed() {
    let result = analyze(
        "fn read(list<int, size 4> values) → int { return values[0] }\nmain {\n    let list<int, size 4> a ← [1]\n    let ref list<int, size 4> r ← a\n    print read(r)\n    let list<int, size 4> b ← own a\n    print b[0]\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_parameter_bind_is_refused() {
    let result = analyze(
        "fn f(list<int, size 4> a) → int {\n    let list<int, size 4> b ← a\n    return b[0]\n}\nmain { print f([1]) }\n",
    );
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
            .count(),
        1,
        "{:?}",
        result.diagnostics
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_named_assignment_requires_marker() {
    let result = analyze(
        "main {\n    let list<int, size 4> a ← [1]\n    mut list<int, size 4> b ← [2]\n    b ← a\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_projected_assignment_requires_marker_but_copy_and_fresh_do_not() {
    let result = analyze(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let Holder h ← Holder { values = [1] }\n    mut list<int, size 4> b ← [2]\n    b ← h.values\n    b ← copy h.values\n    b ← [3]\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_alias_and_optional_named_acquisitions_require_marker() {
    let result = analyze(
        "type Buffer = list<int, size 4>\nmain {\n    let Buffer a ← [1]\n    let Buffer b ← a\n    let Buffer ∪ none optional ← [2]\n    let Buffer ∪ none other ← optional\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    assert!(
        errors
            .iter()
            .all(|d| crate::semantic_spec(d.kind).code == "SEM067")
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        2,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_assignment_fresh_and_copy_are_accepted() {
    let result = analyze(
        "main {\n    let list<int, size 4> a ← [1]\n    mut list<int, size 4> b ← [2]\n    b ← copy a\n    b ← [3]\n    print b[0]\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_index_and_non_null_places_require_marker() {
    let result = analyze(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let list<list<int, size 4>> values ← [[1]]\n    let list<int, size 4> first ← values[0]\n    let Holder ∪ none maybe ← Holder { values = [2] }\n    let list<int, size 4> second ← maybe!.values\n    print first[0] + second[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    assert!(
        errors
            .iter()
            .all(|d| crate::semantic_spec(d.kind).code == "SEM067")
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        2,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn local_and_construction_acquisitions_have_one_diagnostic_each_in_both_borrow_modes() {
    let source = "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let list<int, size 4> a ← [1]\n    let list<int, size 4> b ← a\n    let Holder h ← Holder { values = a }\n    print b[0] + h.values[0]\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            2,
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
        for expected in ["explicit_value_needs_marker", "bounded_buffer_named_place"] {
            assert_eq!(
                errors.iter().filter(|d| issue(d) == Some(expected)).count(),
                1,
                "borrow_analysis={borrow_analysis}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn bounded_named_store_and_construction_field_are_refused() {
    let result = analyze(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let list<int, size 4> a ← [1]\n    mut Holder h ← Holder { values = a }\n    h.values ← a\n    print h.values[0]\n}\n",
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        2,
        "{:?}",
        result.diagnostics
    );
    for expected in ["bounded_buffer_named_place", "explicit_value_needs_marker"] {
        assert_eq!(
            result
                .diagnostics
                .iter()
                .filter(|d| issue(d) == Some(expected))
                .count(),
            1,
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_fresh_and_copy_store_and_construction_are_allowed() {
    let result = analyze(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let list<int, size 4> a ← [1]\n    mut Holder h ← Holder { values = [2] }\n    h.values ← copy a\n    print h.values[0]\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_projected_source_store_is_refused() {
    let result = analyze(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let Holder source ← Holder { values = [1] }\n    mut Holder dest ← Holder { values = [2] }\n    dest.values ← source.values\n    print dest.values[0]\n}\n",
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
    assert_eq!(
        issue(&result.diagnostics[0]),
        Some("explicit_value_needs_marker")
    );
    assert_eq!(
        crate::semantic_spec(result.diagnostics[0].kind).code,
        "SEM067"
    );
}

#[test]
fn bounded_container_read_methods_require_marker() {
    let result = analyze(
        "main {\n    let list<list<int, size 4>> values ← [[1]]\n    let list<int, size 4> ∪ none a ← values.get(0)\n    let list<int, size 4> ∪ none b ← values.first()\n    mut list<int, size 4> ∪ none c ← null\n    c ← values.last()\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 3, "{:?}", result.diagnostics);
    assert!(
        errors
            .iter()
            .all(|d| crate::semantic_spec(d.kind).code == "SEM067")
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        3,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_container_read_on_fresh_receiver_is_accepted() {
    let result = analyze(
        "fn make() → list<list<int, size 4>> { return [[1]] }\nmain {\n    let list<int, size 4> ∪ none a ← make().first()\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_map_read_requires_marker() {
    let result = analyze(
        "main {\n    let map<string, list<int, size 4>> values ← empty\n    let list<int, size 4> ∪ none found ← values.get(\"a\")\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_coalesced_named_read_requires_marker() {
    let result = analyze(
        "fn make() → list<int, size 4> { return [2] }\nmain {\n    let list<list<int, size 4>> values ← [[1]]\n    let list<int, size 4> a ← values.first() coalesce make()\n    let list<int, size 4> ∪ none missing ← null\n    let list<int, size 4> fallback ← [3]\n    let list<int, size 4> b ← missing coalesce fallback\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    assert!(
        errors
            .iter()
            .all(|d| crate::semantic_spec(d.kind).code == "SEM067")
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        2,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn scalar_container_reads_and_fresh_coalesce_are_accepted() {
    let result = analyze(
        "fn make() → list<int, size 4> { return [3] }\nmain {\n    let list<int> values ← [1]\n    let int a ← values.first() coalesce 2\n    let list<int, size 4> ∪ none missing ← null\n    let list<int, size 4> b ← copy missing coalesce make()\n    print a + b[0]\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_read_from_aliased_and_borrowed_containers_requires_marker() {
    let result = analyze(
        "type Buffers = list<list<int, size 4>>\nfn read(ref Buffers values) {\n    let list<int, size 4> ∪ none a ← values.first()\n}\nmain {\n    let Buffers values ← [[1]]\n    read(values)\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_container_read_with_copy_is_accepted() {
    let result = analyze(
        "main {\n    let list<list<int, size 4>> values ← [[1]]\n    let list<int, size 4> ∪ none a ← copy values.first()\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_container_read_in_latin_requires_marker() {
    let result = crate::test_support::analyze_source_la(
        "incipit {\n    sit lista<lista<numerus, magnitudo 4>> valores ← [[1]]\n    sit lista<numerus, magnitudo 4> ∪ nihil primum ← valores.primus()\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_predicate_read_requires_marker() {
    let result = crate::test_support::analyze_source_la(
        "functio test(lista<numerus, magnitudo 4> d) → bivalens { redde d.longitudo() ≻ 0 }\nincipit {\n    sit lista<lista<numerus, magnitudo 4>> valores ← [[1]]\n    sit lista<numerus, magnitudo 4> ∪ nihil primum ← valores.reperta(test)\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| issue(d) == Some("explicit_value_needs_marker"))
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn user_method_named_first_returns_fresh_value() {
    let result = analyze(
        "class Factory {\n    fn first() → list<int, size 4> { return [1] }\n}\nmain {\n    let Factory f ← Factory {}\n    let list<int, size 4> a ← f.first()\n    print a[0]\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_container_read_with_latin_copy_is_accepted() {
    let result = crate::test_support::analyze_source_la(
        "incipit {\n    sit lista<lista<numerus, magnitudo 4>> valores ← [[1]]\n    sit lista<numerus, magnitudo 4> ∪ nihil primum ← exemplum valores.primus()\n}\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bounded_returns_distinguish_parameters_projections_and_locals() {
    let result = analyze(
        "class Holder {\n    mut list<int, size 4> values\n}\nfn parameter(list<int, size 4> a) → list<int, size 4> { return a }\nfn field(Holder h) → list<int, size 4> { return h.values }\nfn local() → list<int, size 4> {\n    let list<int, size 4> a ← [1]\n    return a\n}\nmain { print local()[0] }\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    assert!(
        errors
            .iter()
            .all(|d| issue(d) == Some("bounded_buffer_named_place"))
    );
}

#[test]
fn bounded_closure_parameter_return_is_refused() {
    let result = analyze(
        "main {\n    let (list<int, size 4>) → list<int, size 4> f ← (list<int, size 4> a) → list<int, size 4> ∴ a\n    print f([1])[0]\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(issue(errors[0]), Some("bounded_buffer_named_place"));
}

#[test]
fn bounded_return_shadowed_parameter_is_a_local_move() {
    let result = analyze(
        "fn f(list<int, size 4> a) → list<int, size 4> {\n    let list<int, size 4> a ← [2]\n    return a\n}\nmain { print f([1])[0] }\n",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| issue(d) == Some("bounded_buffer_named_place")),
        "{:?}",
        result.diagnostics
    );
}
