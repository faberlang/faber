#![cfg(feature = "private-tests")]
//! SEM067 refuses closure captures of bounded-buffer places, including nested and projected uses.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

const CAPTURE: DiagnosticId = DiagnosticId::BoundedBufferCapture;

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
        .filter(|diagnostic| {
            diagnostic.is_error()
                && (diagnostic).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::BoundedBufferCapture)
        })
        .cloned()
        .collect()
}

fn assert_sem067(errors: &[crate::SemanticError]) {
    assert!(!errors.is_empty(), "expected SEM067 bounded_buffer_capture");
    for error in errors {
        assert_eq!(error.kind, SemanticErrorKind::BoundedBufferCapture);
        assert_eq!(
            (error).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::BoundedBufferCapture)
        );
        assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        let help = crate::catalog_semantic::semantic_help_for_id(
            error.diagnostic_id,
            error.kind,
            &error.args,
        )
        .expect("SEM067 has parameter-passing help");
        assert!(help.contains("closure parameter"), "{help}");
        for choice in ["`copy`", "`own`", "`ref`"] {
            assert!(
                !help.contains(choice),
                "misleading {choice:?} in help: {help}"
            );
        }
    }
}

#[test]
fn direct_bounded_buffer_capture_is_sem067() {
    let errors = capture_errors(
        "main {\n    let list<signed, size 4> values ← [1]\n    let () → signed read ← fn () → signed ∴ values[0]\n    print read()\n}\n",
    );
    assert_sem067(&errors);
}

#[test]
fn bounded_family_parameter_captures_are_refused() {
    for ty in [
        "list<signed, size 2 ‥ 4>",
        "string<size 4>",
        "ascii<size 4>",
        "queue<signed, size 4>",
        "stack<signed, size 4>",
    ] {
        let source = format!(
            "fn inspect({ty} value) {{\n    let () capture → void read ← fn () capture → void {{ print value }}\n    read()\n}}\nmain {{}}\n"
        );
        let result = analyze(&source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{ty}: {:?}", result.diagnostics);
        assert_eq!(errors[0].diagnostic_id, Some(CAPTURE), "{ty}");
    }
}

#[test]
fn nested_closure_capture_is_sem067() {
    let errors = capture_errors(
        "main {\n    let list<signed, size 4> values ← [1]\n    let () → void outer ← fn () → void {\n        let () → signed inner ← fn () → signed ∴ values[0]\n        print inner()\n    }\n    outer()\n}\n",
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
        "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let Holder holder ← Holder { values = [1] }\n    let () → signed read ← fn () → signed ∴ holder.values[0]\n    print read()\n}\n",
    );
    assert_sem067(&errors);
}

#[test]
fn closure_local_and_parameter_bounded_buffers_are_not_outer_captures() {
    let result = analyze(
        "main {\n    let list<signed, size 4> outside ← [9]\n    let list<signed, size 4> local_reader ← [1]\n    let () → signed local ← fn () → signed {\n        let list<signed, size 4> local_values ← [2]\n        return local_values[0]\n    }\n    let list<signed, size 4> parameter_reader ← [3]\n    let (list<signed, size 4>) → signed param ← fn (list<signed, size 4> values) → signed ∴ values[0]\n    print local() + param(parameter_reader) + outside[0]\n}\n",
    );
    let captures = result
        .diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.is_error()
                && (diagnostic).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::BoundedBufferCapture)
        })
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
        "main {\n    let list<signed, size 4> a ← [1]\n    let list<signed, size 4> b ← a\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    let help = crate::catalog_semantic::semantic_help_for_id(
        errors[0].diagnostic_id,
        errors[0].kind,
        &errors[0].args,
    )
    .unwrap();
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
        "main {\n    let list<signed, size 4> a ← [1]\n    let list<signed, size 4> b ← copy a\n    print b[0]\n}\n",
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
        "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let Holder h ← Holder { values = [1] }\n    let list<signed, size 4> b ← h.values\n    print b[0]\n}\n",
    );
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|d| (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker))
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
        "fn read(list<signed, size 4> values) → signed { return values[0] }\nmain {\n    let list<signed, size 4> a ← [1]\n    let ref list<signed, size 4> r ← a\n    print read(r)\n    let list<signed, size 4> b ← own a\n    print b[0]\n}\n",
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
        "fn f(list<signed, size 4> a) → signed {\n    let list<signed, size 4> b ← a\n    return b[0]\n}\nmain { print f([1]) }\n",
    );
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|d| (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker))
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
        "main {\n    let list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    b ← a\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
        "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let Holder h ← Holder { values = [1] }\n    mut list<signed, size 4> b ← [2]\n    b ← h.values\n    b ← copy h.values\n    b ← [3]\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_alias_and_optional_named_acquisitions_require_marker() {
    let result = analyze(
        "type Buffer = list<signed, size 4>\nmain {\n    let Buffer a ← [1]\n    let Buffer b ← a\n    let Buffer ∪ none optional ← [2]\n    let Buffer ∪ none other ← optional\n    print b[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
        "main {\n    let list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    b ← copy a\n    b ← [3]\n    print b[0]\n}\n",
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
        "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let list<list<signed, size 4>> values ← [[1]]\n    let list<signed, size 4> first ← values[0]\n    let Holder ∪ none maybe ← Holder { values = [2] }\n    let list<signed, size 4> second ← maybe!values\n    print first[0] + second[0]\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
    let source = "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let list<signed, size 4> a ← [1]\n    let list<signed, size 4> b ← a\n    let Holder h ← Holder { values = a }\n    print b[0] + h.values[0]\n}\n";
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
        for expected in [
            DiagnosticId::ExplicitValueNeedsMarker,
            DiagnosticId::BoundedBufferNamedPlace,
        ] {
            assert_eq!(
                errors
                    .iter()
                    .filter(|d| d.diagnostic_id == Some(expected))
                    .count(),
                1,
                "borrow_analysis={borrow_analysis}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn const_source_bounded_bind_is_sem067_without_sem065() {
    let source = "const list<signed, size 4> A = [1]\nmain {\n    let list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← a\n    mut list<signed, size 4> c ← A\n    print b[0] + c[0]\n}\n";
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
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
            );
            assert_eq!(error.kind, SemanticErrorKind::BoundedBufferCapture);
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        }
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|d| (d).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_named_store_and_construction_field_are_refused() {
    let result = analyze(
        "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let list<signed, size 4> a ← [1]\n    mut Holder h ← Holder { values = a }\n    h.values ← a\n    print h.values[0]\n}\n",
    );
    assert_eq!(
        result.diagnostics.iter().filter(|d| d.is_error()).count(),
        2,
        "{:?}",
        result.diagnostics
    );
    for expected in [
        DiagnosticId::BoundedBufferNamedPlace,
        DiagnosticId::ExplicitValueNeedsMarker,
    ] {
        assert_eq!(
            result
                .diagnostics
                .iter()
                .filter(|d| d.diagnostic_id == Some(expected))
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
        "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let list<signed, size 4> a ← [1]\n    mut Holder h ← Holder { values = [2] }\n    h.values ← copy a\n    print h.values[0]\n}\n",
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
        "class Holder {\n    mut list<signed, size 4> values\n}\nmain {\n    let Holder source ← Holder { values = [1] }\n    mut Holder dest ← Holder { values = [2] }\n    dest.values ← source.values\n    print dest.values[0]\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        (errors[0]).diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
    );
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_container_read_methods_require_marker() {
    let result = analyze(
        "main {\n    let list<list<signed, size 4>> values ← [[1]]\n    let list<signed, size 4> ∪ none a ← values.get(0)\n    let list<signed, size 4> ∪ none b ← values.first()\n    mut list<signed, size 4> ∪ none c ← null\n    c ← values.last()\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
        "fn make() → list<list<signed, size 4>> { return [[1]] }\nmain {\n    let list<signed, size 4> ∪ none a ← make().first()\n}\n",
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
fn bounded_window_reads_are_exempt() {
    // A bracket window (range index) over a bounded buffer is a new unbounded
    // value, not an acquisition from the named place: no marker is needed.
    let result = analyze(
        "main {\n    let list<signed, size 4> a ← [1]\n    let list<signed> b ← a[0 ‥ 2]\n    print b[0]\n}\n",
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
        "main {\n    let map<string, list<signed, size 4>> values ← empty\n    let list<signed, size 4> ∪ none found ← values.get(\"a\")\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
        "fn make() → list<signed, size 4> { return [2] }\nmain {\n    let list<list<signed, size 4>> values ← [[1]]\n    let list<signed, size 4> a ← values.first() coalesce make()\n    let list<signed, size 4> ∪ none missing ← null\n    let list<signed, size 4> fallback ← [3]\n    let list<signed, size 4> b ← missing coalesce fallback\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
fn none_only_coalesce_fresh_calls_are_accepted_in_bind_and_assignment() {
    let result = analyze(
        "fn make() → list<signed, size 4> { return [3] }\nmain {\n    let none missing ← null\n    let list<signed, size 4> a ← missing coalesce make()\n    mut list<signed, size 4> b ← [1]\n    b ← missing coalesce make()\n    print a[0] + b[0]\n}\n",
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
fn coalesce_named_fallback_and_optional_are_rejected_in_bind_and_assignment() {
    let result = analyze(
        "fn make() → list<signed, size 4> { return [3] }\nmain {\n    let none missing ← null\n    let list<signed, size 4> fallback ← [1]\n    let list<signed, size 4> ∪ none optional ← null\n    let list<signed, size 4> a ← missing coalesce fallback\n    let list<signed, size 4> b ← optional coalesce make()\n    mut list<signed, size 4> c ← [2]\n    c ← missing coalesce fallback\n    c ← optional coalesce make()\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 4, "{:?}", result.diagnostics);
    assert!(
        errors.iter().all(|d| (d).diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
            && crate::semantic_spec(d.kind).code == "SEM067"),
        "{errors:?}"
    );
    let mut names: Vec<_> = errors
        .iter()
        .map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "name")
                .unwrap()
                .value
                .as_str()
        })
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["fallback", "fallback", "optional", "optional"]);
}

#[test]
fn scalar_container_reads_and_fresh_coalesce_are_accepted() {
    let result = analyze(
        "fn make() → list<signed, size 4> { return [3] }\nmain {\n    let list<signed> values ← [1]\n    let signed a ← values.first() coalesce 2\n    let list<signed, size 4> ∪ none missing ← null\n    let list<signed, size 4> b ← copy missing coalesce make()\n    print a + b[0]\n}\n",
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
        "type Buffers = list<list<signed, size 4>>\nfn read(ref Buffers values) {\n    let list<signed, size 4> ∪ none a ← values.first()\n}\nmain {\n    let Buffers values ← [[1]]\n    read(values)\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
        "main {\n    let list<list<signed, size 4>> values ← [[1]]\n    let list<signed, size 4> ∪ none a ← copy values.first()\n}\n",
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
        "incipit {\n    sit lista<lista<signatus, magnitudo 4>> valores ← [[1]]\n    sit lista<signatus, magnitudo 4> ∪ nihil primum ← valores.primus()\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
        "functio test(lista<signatus, magnitudo 4> d) → bivalens { redde d.longitudo() ≻ 0 }\nincipit {\n    sit lista<lista<signatus, magnitudo 4>> valores ← [[1]]\n    sit lista<signatus, magnitudo 4> ∪ nihil primum ← valores.reperta(test)\n}\n",
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        })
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
        "class Factory {\n    fn first() → list<signed, size 4> { return [1] }\n}\nmain {\n    let Factory f ← Factory {}\n    let list<signed, size 4> a ← f.first()\n    print a[0]\n}\n",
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
        "incipit {\n    sit lista<lista<signatus, magnitudo 4>> valores ← [[1]]\n    sit lista<signatus, magnitudo 4> ∪ nihil primum ← exemplum valores.primus()\n}\n",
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
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(
            "class Holder {\n    mut list<signed, size 4> values\n}\nfn parameter(list<signed, size 4> a) → list<signed, size 4> { return a }\nfn field(Holder h) → list<signed, size 4> { return h.values }\nfn local() → list<signed, size 4> {\n    let list<signed, size 4> a ← [1]\n    return a\n}\nmain { print local()[0] }\n",
            config,
        );
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
        assert!(
            errors
                .iter()
                .all(|d| crate::semantic_spec(d.kind).code == "SEM067")
        );
        assert!(
            errors.iter().all(|d| (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace))
        );
    }
}

#[test]
fn bounded_closure_parameter_return_is_refused() {
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(
            "main {\n    let (list<signed, size 4>) → list<signed, size 4> f ← fn (list<signed, size 4> a) → list<signed, size 4> ∴ a\n    print f([1])[0]\n}\n",
            config,
        );
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
        );
    }
}

#[test]
fn bounded_return_shadowed_parameter_is_a_local_move() {
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(
            "fn f(list<signed, size 4> a) → list<signed, size 4> {\n    let list<signed, size 4> a ← [2]\n    return a\n}\nmain { print f([1])[0] }\n",
            config,
        );
        assert!(
            !result.diagnostics.iter().any(|d| (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_implicit_return_tails_and_branches_in_both_modes() {
    let source = "class Holder {\n    mut list<signed, size 4> values\n}\nfn parameter(list<signed, size 4> a) → list<signed, size 4> { return a }\nfn field(Holder h) → list<signed, size 4> { return h.values }\nfn branch(bool b, list<signed, size 4> a) → list<signed, size 4> { return b ✓ a ✗ a }\nmain {\n    let (list<signed, size 4>) → list<signed, size 4> f ← fn (list<signed, size 4> a) → list<signed, size 4> ∴ a\n    print f([1])[0]\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            5,
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        }
    }
}

#[test]
fn bounded_return_controls_in_both_modes() {
    let source = "fn read(list<signed, size 4> a) → signed { return a[0] }\nfn fresh() → list<signed, size 4> { return [1] }\nfn branch_fresh(list<signed, size 4> a) → list<signed, size 4> { return a[0] ≻ 0 ✓ [1] ✗ [2] }\nfn local() → list<signed, size 4> {\n    let list<signed, size 4> a ← [1]\n    return a\n}\nfn copied(list<signed, size 4> a) → list<signed, size 4> {\n    let list<signed, size 4> b ← copy a\n    return b\n}\nmain {\n    let list<signed, size 4> a ← fresh()\n    print read(a) + branch_fresh(a)[0] + local()[0] + copied(a)[0]\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        assert!(
            !result.diagnostics.iter().any(|d| d.is_error()),
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_inferred_closure_conditional_return_in_both_modes() {
    let source = "main {\n    let list<signed, size 4> a ← [2]\n    let _ f ← fn (list<signed, size 4> a) ∴ true ✓ a ✗ a\n    print f(a)[0]\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            2,
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        }
    }
}

#[test]
fn bounded_method_and_nested_conditional_returns_in_both_modes() {
    let source = "class Holder {\n    mut list<signed, size 4> values\n    fn get() → list<signed, size 4> { return self.values }\n}\nfn nested(bool b, list<signed, size 4> a, Holder h) → list<signed, size 4> {\n    return b ✓ a ✗ h.values\n}\nmain {}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            3,
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        }
    }
}

#[test]
fn bounded_hir_function_and_method_result_tails_in_both_modes() {
    use radix_hir::{HirItemKind, HirStatementKind};

    let mut fixture = analyze(
        "class Holder {\n    mut list<signed, size 4> values\n    fn get(list<signed, size 4> a) → list<signed, size 4> { return a }\n}\nfn f(list<signed, size 4> a) → list<signed, size 4> { return a }\nfn shadow(list<signed, size 4> a) → list<signed, size 4> {\n    let list<signed, size 4> a ← [2]\n    return a\n}\nmain {}\n",
    );
    let hir = fixture.result.hir.as_mut().expect("typed HIR");
    let mut changed = 0;
    for item in &mut hir.items {
        let func = match &mut item.kind {
            HirItemKind::Function(func) if func.params.len() == 1 => func,
            HirItemKind::Struct(class) if !class.methods.is_empty() => &mut class.methods[0].func,
            _ => continue,
        };
        let body = func.body.as_mut().unwrap();
        let statement = body.statements.pop().unwrap();
        let HirStatementKind::Return(Some(expr)) = statement.kind else {
            panic!("expected return")
        };
        body.expr = Some(Box::new(expr));
        changed += 1;
    }
    assert_eq!(changed, 3);
    let hir = fixture.result.hir.as_ref().unwrap();
    for borrow_analysis in [false, true] {
        let result = if borrow_analysis {
            super::borrow::analyze(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        } else {
            super::borrow::analyze_modes(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        };
        let diagnostics = result.unwrap_err();
        let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            2,
            "borrow_analysis={borrow_analysis}: {diagnostics:?}"
        );
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        }
    }
}

#[test]
fn bounded_hir_inferred_function_and_method_result_tails_in_both_modes() {
    use radix_hir::{HirItemKind, HirStatementKind};

    let source = "class Holder {\n    mut list<signed, size 4> values\n    fn get(list<signed, size 4> a) → list<signed, size 4> { return true ✓ a ✗ a }\n}\nfn f(list<signed, size 4> a) → list<signed, size 4> { return true ✓ a ✗ a }\nfn field(Holder h) → list<signed, size 4> { return h.values }\nfn shadow_param(list<signed, size 4> a) → list<signed, size 4> {\n    if true { let list<signed, size 4> a ← [3] }\n    return a\n}\nfn shadow(list<signed, size 4> a) → list<signed, size 4> {\n    let list<signed, size 4> a ← [2]\n    return a\n}\nmain {}\n";
    let mut fixture = analyze(source);
    let hir = fixture.result.hir.as_mut().expect("typed HIR");
    let mut changed = 0;
    for item in &mut hir.items {
        let func = match &mut item.kind {
            HirItemKind::Function(func) if func.params.len() == 1 => func,
            HirItemKind::Struct(class) if !class.methods.is_empty() => &mut class.methods[0].func,
            _ => continue,
        };
        func.ret_ty = None;
        let body = func.body.as_mut().unwrap();
        let statement = body.statements.pop().unwrap();
        let HirStatementKind::Return(Some(expr)) = statement.kind else {
            panic!("expected return")
        };
        body.expr = Some(Box::new(expr));
        changed += 1;
    }
    assert_eq!(changed, 5);
    let hir = fixture.result.hir.as_ref().unwrap();
    for borrow_analysis in [false, true] {
        let result = if borrow_analysis {
            super::borrow::analyze(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        } else {
            super::borrow::analyze_modes(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        };
        let diagnostics = result.unwrap_err();
        let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            6,
            "borrow_analysis={borrow_analysis}: {diagnostics:?}"
        );
        let parameter_return = source.find("return a\n}\nfn shadow(").unwrap() + "return ".len();
        let local_return = source.rfind("return a\n}").unwrap() + "return ".len();
        assert!(
            errors
                .iter()
                .any(|d| d.span.start as usize == parameter_return)
        );
        assert!(!errors.iter().any(|d| d.span.start as usize == local_return));
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        }
    }
}

#[test]
fn bounded_hir_nested_statement_tail_is_not_a_return() {
    use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

    let mut fixture = analyze(
        "fn f(list<signed, size 4> a) → list<signed, size 4> {\n    if true { print a[0] }\n    return a\n}\nmain {}\n",
    );
    let hir = fixture.result.hir.as_mut().expect("typed HIR");
    let func = hir
        .items
        .iter_mut()
        .find_map(|item| match &mut item.kind {
            HirItemKind::Function(func) if func.params.len() == 1 => Some(func),
            _ => None,
        })
        .unwrap();
    let body = func.body.as_mut().unwrap();
    let HirStatementKind::Return(Some(expr)) = body.statements.pop().unwrap().kind else {
        panic!("expected return")
    };
    let HirStatementKind::Expr(if_expr) = &mut body.statements[0].kind else {
        panic!("expected if")
    };
    let HirExpressionKind::If { then_block, .. } = &mut if_expr.kind else {
        panic!("expected conditional")
    };
    then_block.expr = Some(Box::new(expr));
    let hir = fixture.result.hir.as_ref().unwrap();
    for borrow_analysis in [false, true] {
        let result = if borrow_analysis {
            super::borrow::analyze(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        } else {
            super::borrow::analyze_modes(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        };
        let diagnostics = result.err().unwrap_or_default();
        assert!(
            !diagnostics.iter().any(|d| d.is_error()),
            "borrow_analysis={borrow_analysis}: {diagnostics:?}"
        );
    }
}

#[test]
fn bounded_nonnull_call_returns_are_fresh_in_both_modes() {
    let source = "class Holder {\n    mut list<signed, size 4> values\n}\nfn call((signed) → list<signed, size 4> f) → list<signed, size 4> { return f!(1) }\nfn field_of_call((signed) → Holder f) → list<signed, size 4> { return f!(1).values }\nfn index_of_call((signed) → list<list<signed, size 4>> f) → list<signed, size 4> { return f!(1)![0] }\nfn member(Holder h) → list<signed, size 4> { return h!values }\nfn indexed(list<list<signed, size 4>> xs) → list<signed, size 4> { return xs![0] }\nmain {\n    let _ closure ← fn ((signed) → list<signed, size 4> f) ∴ f!(1)\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            2,
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
        let mut names = Vec::new();
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
            names.push(
                error
                    .args
                    .iter()
                    .find(|arg| arg.name == "name")
                    .unwrap()
                    .value
                    .as_str(),
            );
        }
        names.sort_unstable();
        assert_eq!(names, ["h", "xs"]);
    }
    // Exercise the same places as actual result tails, not only explicit returns.
    use radix_hir::{HirItemKind, HirStatementKind};
    let mut fixture = analyze(source);
    let hir = fixture.result.hir.as_mut().expect("typed HIR");
    let mut changed = 0;
    for item in &mut hir.items {
        let HirItemKind::Function(func) = &mut item.kind else {
            continue;
        };
        if func.params.is_empty() {
            continue;
        }
        let body = func.body.as_mut().unwrap();
        let HirStatementKind::Return(Some(expr)) = body.statements.pop().unwrap().kind else {
            panic!("expected return")
        };
        body.expr = Some(Box::new(expr));
        changed += 1;
    }
    assert_eq!(changed, 5);
    let hir = fixture.result.hir.as_ref().unwrap();
    for borrow_analysis in [false, true] {
        let result = if borrow_analysis {
            super::borrow::analyze(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        } else {
            super::borrow::analyze_modes(
                hir,
                &fixture.result.resolver,
                &fixture.result.types,
                &fixture.interner,
            )
        };
        let diagnostics = result.unwrap_err();
        let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(
            errors.len(),
            2,
            "borrow_analysis={borrow_analysis}: {diagnostics:?}"
        );
        let mut names = Vec::new();
        for error in errors {
            assert_eq!(
                (error).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
            names.push(
                error
                    .args
                    .iter()
                    .find(|arg| arg.name == "name")
                    .unwrap()
                    .value
                    .as_str(),
            );
        }
        names.sort_unstable();
        assert_eq!(names, ["h", "xs"]);
    }
}

#[test]
fn bounded_branch_and_ascribed_named_acquisitions_require_marker() {
    let result = analyze(
        "main {\n    let list<signed, size 4> a ← [1]\n    let list<signed, size 4> b ← true ✓ [2] ✗ a\n    mut list<signed, size 4> c ← [3]\n    c ← a ∷ list<signed, size 4>\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    assert!(errors.iter().all(|d| (d).diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        && crate::semantic_spec(d.kind).code == "SEM067"));
}

#[test]
fn bounded_fresh_branches_are_accepted() {
    let result =
        analyze("main {\n    let list<signed, size 4> b ← true ✓ [1] ✗ [2]\n    print b[0]\n}\n");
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
fn bounded_marked_bindings_returned_in_both_modes() {
    let source = "fn copied(list<signed, size 4> a) → list<signed, size 4> {\n    let list<signed, size 4> b ← copy a\n    return b\n}\nfn moved() → list<signed, size 4> {\n    let list<signed, size 4> a ← [1]\n    let list<signed, size 4> b ← own a\n    return b\n}\nmain {}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        assert!(
            !result.diagnostics.iter().any(|d| d.is_error()),
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_marked_locals_in_return_branches_in_both_modes() {
    let source = "fn copied(list<signed, size 4> a) → list<signed, size 4> {\n    let list<signed, size 4> b ← copy a\n    return true ✓ b ✗ b\n}\nfn moved() → list<signed, size 4> {\n    let list<signed, size 4> a ← [1]\n    let list<signed, size 4> b ← own a\n    return false ✓ b ✗ b\n}\nmain {}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        assert!(
            !result.diagnostics.iter().any(|d| d.is_error()),
            "borrow_analysis={borrow_analysis}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_value_reference_exemplars_have_expected_semantics() {
    let cases = [
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/stack-parameter-capture-en.fab"
            ),
            false,
            Some(DiagnosticId::BoundedBufferCapture),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/stack-parameter-capture-la.fab"
            ),
            true,
            Some(DiagnosticId::BoundedBufferCapture),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/queue-parameter-capture-en.fab"
            ),
            false,
            Some(DiagnosticId::BoundedBufferCapture),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/queue-parameter-capture-la.fab"
            ),
            true,
            Some(DiagnosticId::BoundedBufferCapture),
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/bounded-value-acquisition/acquisition-en.fab"
            ),
            false,
            None,
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/bounded-value-acquisition/acquisition-la.fab"
            ),
            true,
            None,
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-named-place/named-place-en.fab"
            ),
            false,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-named-place/named-place-la.fab"
            ),
            true,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-container-read/container-read-en.fab"
            ),
            false,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-container-read/container-read-la.fab"
            ),
            true,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!("../../../../corpus/reference/reject/bounded-value-spread/spread-en.fab"),
            false,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!("../../../../corpus/reference/reject/bounded-value-spread/spread-la.fab"),
            true,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-spread/projected-spread-en.fab"
            ),
            false,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-spread/projected-spread-la.fab"
            ),
            true,
            Some(DiagnosticId::ExplicitValueNeedsMarker),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-field-return/field-return-en.fab"
            ),
            false,
            Some(DiagnosticId::BoundedBufferNamedPlace),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-field-return/field-return-la.fab"
            ),
            true,
            Some(DiagnosticId::BoundedBufferNamedPlace),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-parameter-return/parameter-return-en.fab"
            ),
            false,
            Some(DiagnosticId::BoundedBufferNamedPlace),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-parameter-return/parameter-return-la.fab"
            ),
            true,
            Some(DiagnosticId::BoundedBufferNamedPlace),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/bounded-buffer-closure-capture.fab"
            ),
            false,
            Some(CAPTURE),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/bounded-buffer-closure-capture-la.fab"
            ),
            true,
            Some(CAPTURE),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/parameter-capture-en.fab"
            ),
            false,
            Some(CAPTURE),
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-buffer-closure-capture/parameter-capture-la.fab"
            ),
            true,
            Some(CAPTURE),
        ),
    ];
    for (case, latin, expected) in cases {
        let source = case
            .split_once("+++ faber\n")
            .expect("source section")
            .1
            .split("\n+++ ")
            .next()
            .expect("source");
        for borrow_analysis in [false, true] {
            let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
            config.borrow_analysis = borrow_analysis;
            let result = if latin {
                crate::test_support::analyze_source_with_config_la(source, config)
            } else {
                config.locale_pack = Some(
                    crate::locale::LocalePack::from_toml_path(
                        crate::locale::workspace_locale_pack_path("en"),
                    )
                    .expect("load English locale pack"),
                );
                analyze_source_with_config(source, config)
            };
            let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
            match expected {
                None => assert!(
                    errors.is_empty(),
                    "borrow_analysis={borrow_analysis}: {errors:?}"
                ),
                Some(expected) => {
                    assert_eq!(
                        errors.len(),
                        1,
                        "borrow_analysis={borrow_analysis}: {errors:?}"
                    );
                    assert_eq!(errors[0].diagnostic_id, Some(expected));
                    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
                }
            }
        }
    }
}

#[test]
fn bounded_field_construction_behavior_cases_have_expected_semantics() {
    for (case, expected) in [
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/copy-field-store-independent/main.fab"
            ),
            None,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-field-construction-reject/main.fab"
            ),
            Some(DiagnosticId::BoundedBufferNamedPlace),
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let result = analyze(source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        match expected {
            None => assert!(errors.is_empty(), "{errors:?}"),
            Some(expected) => {
                assert_eq!(errors.len(), 1, "{errors:?}");
                assert_eq!(errors[0].diagnostic_id, Some(expected));
                assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
            }
        }
    }
}

#[test]
fn bounded_construction_fields_checked_after_typing_in_both_modes() {
    let source = "class Holder { mut list<signed, size 4> values }\nmain {\n    let list<signed, size 4> a ← [1]\n    let Holder h ← Holder { values = a }\n    let Holder fresh ← Holder { values = [2] }\n    print h.values[0] + fresh.values[0]\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
        );
        assert!(
            errors[0]
                .args
                .iter()
                .any(|arg| arg.name == "site" && arg.value == "field")
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    }
}

#[test]
fn bounded_owned_parameter_return_and_projection_in_both_modes() {
    let source = "class Holder { mut list<signed, size 4> values }\nfn moved(own list<signed, size 4> a) → list<signed, size 4> { return a }\nfn copied(copy list<signed, size 4> a) → list<signed, size 4> { return a }\nfn field(own Holder h) → list<signed, size 4> { return h.values }\nmain {}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
        );
        assert_eq!(
            errors[0].span.start as usize,
            source.find("h.values").unwrap()
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    }
}

#[test]
fn bounded_latin_record_from_fields_require_explicit_values() {
    let source = "incipit {\n    sit lista<signatus, magnitudo 4> a ← [1]\n    sit ratio<valores: lista<signatus, magnitudo 4>> r ← ratio<valores: lista<signatus, magnitudo 4>> { valores = [2] }\n    sit ratio<valores: lista<signatus, magnitudo 4>> q ← { valores = a } ex r\n    nota q.valores[0]\n}\n";
    let result = crate::test_support::analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        (errors[0]).diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
    );
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_variant_field_is_checked_in_both_modes() {
    let source = "union Box { Full { list<signed, size 4> values } }\nmain {\n    let list<signed, size 4> a ← [1]\n    let Box rejected ← variant Full { values = a } ∷ Box\n    let Box fresh ← variant Full { values = [2] } ∷ Box\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
        );
        assert!(
            errors[0]
                .args
                .iter()
                .any(|arg| arg.name == "site" && arg.value == "field")
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    }
}

#[test]
fn bounded_from_field_reference_cases_reject() {
    for (case, latin) in [
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-from-field/from-field-en.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/bounded-value-from-field/from-field-la.fab"
            ),
            true,
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let result = if latin {
            crate::test_support::analyze_source_la(source)
        } else {
            analyze(source)
        };
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace)
        );
        assert!(
            errors[0]
                .args
                .iter()
                .any(|arg| arg.name == "site" && arg.value == "field")
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    }
}

#[test]
fn bounded_owned_closure_returns_are_allowed_in_both_modes() {
    let source =
        "main {\n    let _ f ← fn (own list<signed, size 4> a) ∴ a\n    print f(own [1])[0]\n}\n";
    for borrow_analysis in [false, true] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.borrow_analysis = borrow_analysis;
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert!(errors.is_empty(), "{errors:?}");
    }
}

#[test]
fn bounded_expression_closure_return_compatibility() {
    for borrow_analysis in [false, true] {
        let config = || {
            let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
            config.borrow_analysis = borrow_analysis;
            config.locale_pack = Some(
                crate::locale::LocalePack::from_toml_path(
                    crate::locale::workspace_locale_pack_path("en"),
                )
                .unwrap(),
            );
            config
        };
        for marker in ["copy", "own"] {
            for annotation in ["", " → list<signed, size 4>"] {
                let source = format!(
                    "main {{ let _ f ← fn ({marker} list<signed, size 4> a){annotation} ∴ a }}"
                );
                let result = analyze_source_with_config(&source, config());
                let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
                assert!(errors.is_empty(), "{source}: {errors:?}");
            }
        }
        for (parameter, expression) in [
            ("list<signed, size 4> a", "a"),
            ("Holder h", "h.values"),
            ("list<list<signed, size 4>> xs", "xs[0]"),
        ] {
            for annotation in ["", " → list<signed, size 4>"] {
                let source = format!(
                    "class Holder {{ mut list<signed, size 4> values }}\nmain {{ let _ f ← fn ({parameter}){annotation} ∴ {expression} }}"
                );
                let result = analyze_source_with_config(&source, config());
                let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
                assert_eq!(errors.len(), 1, "{source}: {errors:?}");
                assert_eq!(
                    errors[0].diagnostic_id,
                    Some(DiagnosticId::BoundedBufferNamedPlace)
                );
                assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
            }
        }
        let source =
            "main { let _ f ← fn (ref list<signed, size 4> a) → list<signed, size 4> ∴ a }";
        let result = analyze_source_with_config(source, config());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::RefViewEscapeReturn)),
            "{:?}",
            result.diagnostics
        );
        let source = "main { let _ f ← fn (copy list<signed, size 4> a) → signed ∴ a }";
        let result = analyze_source_with_config(source, config());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ClosureReturnTypeMismatch)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_named_spread_elements_require_marker() {
    for output in ["let list<list<signed, size 4>> out", "let _ out"] {
        let source = format!(
            "main {{\n    let list<list<signed, size 4>> xs ← [[1]]\n    {output} ← [spread xs]\n    print out[0][0]\n}}\n"
        );
        let result = analyze(&source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{output}: {:?}", result.diagnostics);
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    }
}

#[test]
fn bounded_nested_spread_checks_each_named_operand_once() {
    for output in ["let list<list<signed, size 4>> out", "let _ out"] {
        let source = format!(
            "main {{\n    let list<list<signed, size 4>> xs ← [[1]]\n    let list<list<signed, size 4>> ys ← [[2]]\n    {output} ← [spread [spread xs, spread ys]]\n    print out[0][0]\n}}\n"
        );
        let result = analyze(&source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 2, "{output}: {:?}", result.diagnostics);
        for (error, operand) in errors.iter().zip(["xs", "ys"]) {
            assert_eq!(
                error.diagnostic_id,
                Some(DiagnosticId::ExplicitValueNeedsMarker)
            );
            assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
            let expected = source.find(&format!("spread {operand}")).unwrap() + "spread ".len();
            assert_eq!(error.span.start as usize, expected, "{operand}: {error:?}");
        }
    }
}

#[test]
fn bounded_spread_type_mismatch_keeps_named_refusal() {
    for operand in ["xs", "holder.values"] {
        let source = format!(
            "class Holder {{\n    mut list<list<signed, size 4>> values\n}}\nmain {{\n    let list<list<signed, size 4>> xs ← [[1]]\n    let Holder holder ← Holder {{ values = [[2]] }}\n    let list<list<signed, size 8>> out ← [spread {operand}]\n    print out[0][0]\n}}\n"
        );
        let result = analyze(&source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 3, "{operand}: {:?}", result.diagnostics);
        assert_eq!(
            errors[0].diagnostic_id,
            Some(DiagnosticId::ExplicitValueNeedsMarker)
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
        assert_eq!(
            errors[1].diagnostic_id,
            Some(DiagnosticId::IncompatibleTensorIndex)
        );
        assert_eq!(
            errors[2].diagnostic_id,
            Some(DiagnosticId::InitializerAnnotationMismatch)
        );
    }
}

#[test]
fn bounded_indexed_copy_behavior_fixture_is_well_typed() {
    let case = include_str!(
        "../../../../corpus/behavior/bounded-acquisition/copy-indexed-element-independent/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let result = analyze(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn bounded_spread_behavior_fixture_is_well_typed() {
    let case = include_str!(
        "../../../../corpus/behavior/bounded-acquisition/fresh-bounded-element-spreads/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let result = analyze(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn bounded_named_spread_of_inferred_element_requires_marker() {
    // The spread operand's element type is inferred from its literal, not
    // declared: the bounded element is still an explicit value acquired from
    // a named place, so the spread is refused exactly like the declared form.
    for output in ["let list<list<signed, size 1>> out", "let _ out"] {
        let source = format!(
            "main {{\n    let _ xs ← [[1]]\n    {output} ← [spread xs]\n    print out[0][0]\n}}\n"
        );
        let result = analyze(&source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{output}: {:?}", result.diagnostics);
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    }
}

#[test]
fn bounded_outer_marked_spread_requires_operand_marker() {
    for marker in ["copy", "own"] {
        for output in ["let list<list<signed, size 4>> out", "let _ out"] {
            let source = format!(
                "main {{\n    let list<list<signed, size 4>> xs ← [[1]]\n    {output} ← {marker} [spread xs]\n    print out[0][0]\n    print xs[0][0]\n}}\n"
            );
            for borrow_analysis in [false, true] {
                let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
                config.borrow_analysis = borrow_analysis;
                config.locale_pack = Some(
                    crate::locale::LocalePack::from_toml_path(
                        crate::locale::workspace_locale_pack_path("en"),
                    )
                    .unwrap(),
                );
                let result = analyze_source_with_config(&source, config);
                let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
                assert_eq!(
                    errors.len(),
                    1,
                    "{marker}, {output}, borrow_analysis={borrow_analysis}: {:?}",
                    result.diagnostics
                );
                assert_eq!(
                    (errors[0]).diagnostic_id,
                    Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
                );
                assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
            }
        }
    }
    let result = crate::test_support::analyze_source_la(
        "incipit {\n    sit lista<lista<signatus, magnitudo 4>> xs ← [[1]]\n    sit lista<lista<signatus, magnitudo 4>> exitus ← exemplum [sparge xs]\n    nota exitus[0][0]\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        (errors[0]).diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
    );
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_marked_spread_behavior_fixture_is_well_typed() {
    let case = include_str!(
        "../../../../corpus/behavior/bounded-acquisition/marked-spread-accept/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let result = analyze(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn bounded_spread_call_result_is_fresh() {
    for output in ["let list<list<signed, size 4>> out", "let _ out"] {
        let source = format!(
            "fn make() → list<list<signed, size 4>> {{ return [[1]] }}\nmain {{\n    {output} ← [spread make()]\n    print out[0][0]\n}}\n"
        );
        let result = analyze(&source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert!(errors.is_empty(), "{output}: {errors:?}");
    }
}

#[test]
fn bounded_spread_fresh_and_scalar_controls() {
    for spread in ["spread [[1]]", "spread scalars", "spread lists"] {
        let source = format!(
            "main {{\n    let list<list<signed, size 4>> xs ← [[1]]\n    let list<signed> scalars ← [1]\n    let list<list<signed>> lists ← [[1]]\n    let _ out ← [{spread}]\n    print out\n}}\n"
        );
        let result = analyze(&source);
        assert!(
            !result
                .diagnostics
                .iter()
                .any(crate::SemanticError::is_error),
            "{spread}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_projected_spread_elements_require_marker() {
    let result = analyze(
        "class Holder {\n    mut list<list<signed, size 4>> values\n}\nmain {\n    let Holder h ← Holder { values = [[1]] }\n    let _ out ← [spread h.values]\n    print out[0][0]\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        (errors[0]).diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
    );
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_index_element_store_requires_marker() {
    for rhs in ["a", "copy a", "[3]"] {
        let source = format!(
            "main {{\n    let list<signed, size 4> a ← [1]\n    mut list<list<signed, size 4>> values ← [[2]]\n    values[0] ← {rhs}\n    print values[0][0]\n}}\n"
        );
        let result = analyze(&source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        if rhs == "a" {
            assert_eq!(errors.len(), 1, "{rhs}: {:?}", result.diagnostics);
            assert_eq!(
                (errors[0]).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
            );
            assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
        } else {
            assert!(errors.is_empty(), "{rhs}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn aliased_none_coalesce_preserves_fresh_and_named_provenance() {
    let result = analyze(
        "type Missing = none\nfn make() → list<signed, size 4> { return [3] }\nmain {\n    let Missing missing ← null\n    let list<signed, size 4> fresh ← missing coalesce make()\n    let list<signed, size 4> fallback ← [1]\n    let list<signed, size 4> named ← missing coalesce fallback\n    mut list<signed, size 4> target ← [2]\n    target ← missing coalesce make()\n    target ← missing coalesce fallback\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    assert!(
        errors.iter().all(|d| (d).diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
            && crate::semantic_spec(d.kind).code == "SEM067"
            && d.args
                .iter()
                .any(|a| a.name == "name" && a.value == "fallback")),
        "{errors:?}"
    );
}

#[test]
fn none_only_branch_does_not_hide_named_or_fresh_provenance() {
    let result = analyze(
        "fn make() → list<signed, size 4> { return [3] }\nmain {\n    let none missing ← null\n    let list<signed, size 4> fallback ← [1]\n    let list<signed, size 4> ∪ none fresh ← true ✓ missing ✗ make()\n    let list<signed, size 4> ∪ none named ← true ✓ missing ✗ fallback\n    mut list<signed, size 4> ∪ none target ← null\n    target ← true ✓ missing ✗ make()\n    target ← true ✓ missing ✗ fallback\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    assert!(
        errors.iter().all(|d| (d).diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
            && crate::semantic_spec(d.kind).code == "SEM067"
            && d.args
                .iter()
                .any(|a| a.name == "name" && a.value == "fallback")),
        "{errors:?}"
    );
}

#[test]
fn optional_bounded_branch_still_requires_marker() {
    let result = analyze(
        "fn make() → list<signed, size 4> { return [3] }\nmain {\n    let list<signed, size 4> ∪ none optional ← null\n    let list<signed, size 4> ∪ none value ← true ✓ optional ✗ make()\n}\n",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        (errors[0]).diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
    );
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    assert!(
        errors[0]
            .args
            .iter()
            .any(|a| a.name == "name" && a.value == "optional")
    );
}

#[test]
fn bounded_collection_elements_and_tuple_positions_require_marker() {
    for source in [
        // A list literal element acquires a named bounded buffer.
        "main {\n    let list<signed, size 4> a ← [1]\n    let list<list<signed, size 4>> m ← [a]\n}\n",
        // An open element type still copies the named buffer into the literal.
        "main {\n    let list<signed, size 4> a ← [1]\n    let _ m ← [a]\n}\n",
        // A bounded outer literal acquires its elements the same way.
        "main {\n    let list<signed, size 4> a ← [1]\n    let list<list<signed, size 4>, size 2> m ← [a]\n}\n",
        // A tuple position is a construction slot like a field initializer.
        "main {\n    let list<signed, size 4> a ← [1]\n    let tuple<list<signed, size 4>, signed> t ← [a, 1]\n}\n",
        // A stated-type map entry value acquires the named buffer.
        "main {\n    let list<signed, size 4> a ← [1]\n    let map<string, list<signed, size 4>> m ← map<string, list<signed, size 4>> { \"k\" = a }\n}\n",
        // An optional bounded element is refused through the option.
        "main {\n    let list<signed, size 4> ∪ none opt ← null\n    let list<list<signed, size 4> ∪ none> m ← [opt]\n}\n",
        // An alias carrier is refused after resolution.
        "type B = list<signed, size 4>\nmain {\n    let B a ← [1]\n    let list<B> m ← [a]\n}\n",
    ] {
        let result = analyze(source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{source}: {:?}", errors);
        assert_eq!(
            (errors[0]).diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
        );
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
    }
}

#[test]
fn bounded_fresh_collection_elements_and_tuple_positions_are_accepted() {
    for source in [
        // Fresh nested literals need no marker.
        "main {\n    let list<list<signed, size 4>> m ← [[1], [2]]\n    print m[0][0]\n}\n",
        // A fresh call result is not a named place.
        "fn make() → list<signed, size 4> { return [1] }\nmain {\n    let list<list<signed, size 4>> m ← [make()]\n    print m[0][0]\n}\n",
        // A spread of a fresh call stays accepted, as does a scalar literal.
        "fn make() → list<list<signed, size 4>> { return [[1]] }\nmain {\n    let list<list<signed, size 4>> m ← [spread make()]\n    let list<signed> s ← [5, 6]\n    print m[0][0] + s[0]\n}\n",
        // Fresh tuple positions and map entry values need no marker.
        "fn make() → list<signed, size 4> { return [2] }\nmain {\n    let tuple<list<signed, size 4>, signed> t ← [[1], 1]\n    let map<string, list<signed, size 4>> m ← map<string, list<signed, size 4>> { \"k\" = make() }\n}\n",
    ] {
        let result = analyze(source);
        assert!(
            !result
                .diagnostics
                .iter()
                .any(crate::SemanticError::is_error),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn bounded_collection_element_acquisition_in_latin_requires_marker() {
    crate::test_support::assert_rejects_with_id_la(
        "functio g() → signatus {\n    sit lista<signatus, magnitudo 4> a ← [1]\n    sit lista<lista<signatus, magnitudo 4>> m ← [a]\n    redde m[0][0]\n}",
        radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker,
    );
    crate::test_support::assert_accepts_la(
        "functio g() → signatus {\n    sit lista<lista<signatus, magnitudo 4>> m ← [[1], [2]]\n    redde m[0][0]\n}",
    );
}
#[test]
fn bounded_acquisition_element_cases_have_expected_semantics() {
    for (case, latin, expected) in [
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-element-reject/main.fab"
            ),
            false,
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-element-la-reject/main.fab"
            ),
            true,
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-tuple-position-reject/main.fab"
            ),
            false,
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-tuple-position-la-reject/main.fab"
            ),
            true,
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-map-value-reject/main.fab"
            ),
            false,
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-map-value-la-reject/main.fab"
            ),
            true,
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/fresh-elements-accept/main.fab"
            ),
            false,
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/bounded-acquisition/named-element-la-accept/main.fab"
            ),
            true,
            false,
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .expect("source section")
            .1
            .split("\n+++ ")
            .next()
            .expect("source");
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                if latin { "la" } else { "en" },
            ))
            .expect("locale pack"),
        );
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        if expected {
            assert_eq!(errors.len(), 1, "latin={latin}: {errors:?}");
            assert_eq!(
                (errors[0]).diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)
            );
            assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
        } else {
            assert!(errors.is_empty(), "latin={latin}: {errors:?}");
        }
    }
}

#[test]
fn bounded_copy_array_operands_accept_and_keep_source_live() {
    for case in [
        include_str!(
            "../../../../corpus/behavior/bounded-acquisition/marked-named-spread-accept/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/bounded-acquisition/marked-named-element-accept/main.fab"
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        for borrow_analysis in [false, true] {
            let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
            config.borrow_analysis = borrow_analysis;
            config.locale_pack = Some(
                crate::locale::LocalePack::from_toml_path(
                    crate::locale::workspace_locale_pack_path("en"),
                )
                .unwrap(),
            );
            let result = analyze_source_with_config(source, config);
            let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
            assert!(errors.is_empty(), "borrow={borrow_analysis}: {errors:?}");
        }
    }
}

#[test]
fn bounded_projection_spread_fixture_refused() {
    let case = include_str!(
        "../../../../corpus/behavior/bounded-acquisition/named-projection-spread-reject/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let result = analyze(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(DiagnosticId::ExplicitValueNeedsMarker)
    );
    assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM067");
}

#[test]
fn bounded_latin_copy_spread_fixture_is_well_typed() {
    let case = include_str!(
        "../../../../corpus/behavior/bounded-acquisition/marked-named-spread-la-accept/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap(),
    );
    let result = analyze_source_with_config(source, config);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn bounded_copy_scalar_element_is_refused() {
    let case = include_str!(
        "../../../../corpus/behavior/bounded-acquisition/copy-scalar-element-reject/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let result = analyze(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(DiagnosticId::ScalarAccessMarker)
    );
}
