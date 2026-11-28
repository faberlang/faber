//! AC-5: `apud` coordinate iteration typechecking — tensor/matrix element
//! dispatch, arity-vs-rank rule, mode rule, and fail-closed decline shapes.
//!
//! Assertions are structured (`code` + `issue` + args), never rendered prose.

use crate::test_support::{self, AnalyzedFixture};

/// First error diagnostic carrying `issue`, if any.
fn find_error(result: &AnalyzedFixture, issue: &str) -> Option<crate::SemanticError> {
    result
        .diagnostics
        .iter()
        .find(|err| err.is_error() && err.issue() == Some(issue))
        .cloned()
}

/// Assert the diagnostic's catalog code and a named string arg value.
fn assert_code_and_arg(err: &crate::SemanticError, code: &str, name: &str, value: &str) {
    assert_eq!(
        crate::semantic_spec(err.kind).code,
        code,
        "diagnostic code for issue {:?}",
        err.issue()
    );
    assert_eq!(
        err.args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str()),
        Some(value),
        "diagnostic arg {name:?} for issue {:?}",
        err.issue()
    );
}

fn assert_rejects_arity(source: &str, expected: &str, actual: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected arity rejection, got: {:?}",
        result.diagnostics
    );
    let err = find_error(&result, "itera_apud_arity_mismatch").unwrap_or_else(|| {
        panic!(
            "missing itera_apud_arity_mismatch in {:?}",
            result.diagnostics
        )
    });
    assert_code_and_arg(&err, "SEM010", "expected", expected);
    assert_code_and_arg(&err, "SEM010", "actual", actual);
}

#[test]
fn rank2_indexed_single_coordinate_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(tensor<f32, [2, 3]> m) → vacuum {
    itera ex m apud [i] sit cell {
        tacet
    }
}",
        "2",
        "1",
    );
}

#[test]
fn rank2_tensor_without_indexed_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(tensor<f32, [2, 3]> m) → vacuum {
    itera ex m sit cell {
        tacet
    }
}",
        "2",
        "0",
    );
}

#[test]
fn rank2_indexed_three_coordinates_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(tensor<f32, [2, 3]> m) → vacuum {
    itera ex m apud [i, j, k] sit cell {
        tacet
    }
}",
        "2",
        "3",
    );
}

#[test]
fn matrix_indexed_wrong_arity_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(matrix<f32, [2, 3]> m) → vacuum {
    itera ex m apud [i] sit cell {
        tacet
    }
}",
        "2",
        "1",
    );
}

#[test]
fn matrix_without_indexed_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(matrix<f32, [2, 3]> m) → vacuum {
    itera ex m sit cell {
        tacet
    }
}",
        "2",
        "0",
    );
}

#[test]
fn indexed_on_from_rejects_with_mode_issue() {
    let result = test_support::analyze_source_la(
        r"
functio count() → vacuum {
    itera ab 0‥3 apud [i] sit x {
        tacet
    }
}",
    );
    assert!(
        !result.is_ok(),
        "expected mode rejection, got: {:?}",
        result.diagnostics
    );
    let err = find_error(&result, "itera_apud_requires_ex")
        .unwrap_or_else(|| panic!("missing itera_apud_requires_ex in {:?}", result.diagnostics));
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM010");
}

#[test]
fn indexed_on_reference_rejects_with_mode_issue() {
    let result = test_support::analyze_source_la(
        r"
functio indices(lista<numerus> xs) → vacuum {
    itera de xs apud [i] sit k {
        tacet
    }
}",
    );
    assert!(
        !result.is_ok(),
        "expected mode rejection, got: {:?}",
        result.diagnostics
    );
    let err = find_error(&result, "itera_apud_requires_ex")
        .unwrap_or_else(|| panic!("missing itera_apud_requires_ex in {:?}", result.diagnostics));
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM010");
}

#[test]
fn indexed_on_ragged_nested_list_rejects_with_rank1_arity() {
    // D3.1: a list is rank 1 — `xs[i]` takes one index — so two names are
    // an arity mismatch, never a ragged rank-2 walk.
    assert_rejects_arity(
        r"
functio ragged(lista<lista<numerus>> pairs) → vacuum {
    itera ex pairs apud [i, j] sit cell {
        tacet
    }
}",
        "1",
        "2",
    );
}

#[test]
fn indexed_on_tuple_key_map_with_one_name_rejects_arity() {
    assert_rejects_arity(
        r"
functio sales(tabula<iuncta<textus, numerus>, numerus> m) → vacuum {
    itera ex m apud [k] sit v {
        tacet
    }
}",
        "2",
        "1",
    );
}

fn assert_rejects_indexed(source: &str) {
    let result = test_support::analyze_source_la(source);
    let err = find_error(&result, "itera_apud_requires_indexed_iterable").unwrap_or_else(|| {
        panic!(
            "missing itera_apud_requires_indexed_iterable in {:?}",
            result.diagnostics
        )
    });
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM010");
}

#[test]
fn indexed_on_set_rejects_as_not_indexed() {
    assert_rejects_indexed(
        r"
functio members(copia<numerus> s) → vacuum {
    itera ex s apud [i] sit x {
        tacet
    }
}",
    );
}

#[test]
fn indexed_on_cursor_rejects_as_not_indexed() {
    assert_rejects_indexed(
        r"
functio stream(cursor<numerus> c) → vacuum {
    itera ex c apud [i] sit x {
        tacet
    }
}",
    );
}

#[test]
fn indexed_on_sparse_rejects_fail_closed() {
    assert_rejects_indexed(
        r"
functio sparse(sparsa<f32, [2, 3]> s) → vacuum {
    itera ex s apud [i, j] sit cell {
        tacet
    }
}",
    );
}

#[test]
fn kernel_apud_loop_interns_plain_coordinate_list_carriers() {
    // MIR lowering's shaped kernel walk addresses every coordinate as one
    // plain carrier (`i32`, or `numerus` when no typed body use exists) and
    // reads the lista row through `require_array` without interning, so the
    // kernel pass must leave those plain rows in the arena beside the
    // `trapping<i32, 0 ‥ E>` rows the per-dimension arms intern. The module
    // deliberately interns no `lista<i32>` of its own.
    let result = test_support::analyze_source_la(
        "@ nucleum
functio k(tensor<f32, [2, 8]> weights, varia tensor<f32, [2]> out) → vacuum {
    itera ex out apud [row] filum lane sit v {
        out[[row]] ← v + 1.0
    }
}
",
    );
    assert!(
        result.is_ok(),
        "kernel apud loop must typecheck, got: {:?}",
        result.diagnostics
    );
    let types = &result.result.types;
    let i32 = types
        .find_sized_numeric(
            radix_types::Primitive::Numerus,
            radix_types::NumericWidth::I32,
        )
        .expect("kernel coordinate carrier i32 is interned");
    assert!(
        types.find_array(i32).is_some(),
        "the plain lista<i32> row must exist for MIR lowering's coordinate list"
    );
    let numerus = types
        .find_equal(&radix_types::Type::Primitive(
            radix_types::Primitive::Numerus,
        ))
        .expect("plain numerus is interned");
    assert!(
        types.find_array(numerus).is_some(),
        "the plain lista<numerus> row must exist for an untyped coordinate body use"
    );
}
