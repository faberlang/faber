#![cfg(feature = "private-tests")]
//! The C tensor carrier admission boundary and generated family instantiations.

use crate::helpers::{Helper, Support};
use crate::test_support::{
    compile_c, rejected_construct, run_c_code, run_c_failure, run_c_failure_status,
};
use crate::ty::{IntWidth, TensorElem};
use radix_diagnostics::DiagnosticId;

/// Assert that a shaped operation is refused by the C emitter under one of the
/// shared lift or equality issue identities, and return its operator label.
///
/// The refusal is identified by its flat diagnostic code and named args: the
/// catalogued not-yet code with an `issue` naming the shared gate identity and
/// `target` naming the C leaf. The shared `rejected_shaped_lift` helper pins
/// the uncatalogued envelope code, which issue-carrying refusals no longer
/// render; this checks the same facts through the bridged identity.
fn rejected_shaped_lift_by_issue(name: &str, source: &str, expected_issue: &str) -> String {
    let result = compile_c(name, source);
    assert!(result.output.is_none(), "{name} must not emit a program");
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.code == Some("E1765")
                && diagnostic.args.iter().any(|arg| {
                    arg.name == "issue"
                        && arg.value == radix_codegen_shared::not_yet_issue(expected_issue)
                })
        })
        .unwrap_or_else(|| {
            panic!(
                "expected the {expected_issue} refusal, got {:?}",
                result.diagnostics
            )
        });
    assert_eq!(
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "target")
            .map(|arg| arg.value.as_str()),
        Some("c"),
    );
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == "op")
        .map_or_else(String::new, |arg| arg.value.clone())
}

#[test]
fn boolean_tensor_carrier_prints_and_flattens() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit lista<bivalens> values ← [verum, falsum]\n    sit tensor<bivalens, [2]> t ← values ↦ tensor<bivalens, [2]>\n    nota t\n    nota t.flatten()\n}\n";
    let code = crate::test_support::program("tensor_bool.fab", source);
    assert_eq!(run_c_code(&code), "[verum, falsum]\n[verum, falsum]\n");
}

#[test]
fn boolean_tensor_literal_stores_boolean_cells() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit tensor<bivalens, [2, 2]> t ← [[verum, falsum], [falsum, verum]] ↦ tensor<bivalens, [2, 2]>\n    nota t.flatten()\n}\n";
    let code = crate::test_support::program("tensor_bool_literal.fab", source);
    assert_eq!(run_c_code(&code), "[verum, falsum, falsum, verum]\n");
}

#[test]
fn boolean_tensor_mutation_and_fill() {
    let code = crate::test_support::program(
        "tensor_bool_mutation.fab",
        &crate::test_support::inline(
            "main {\n    let list<bool> values ← [true, false]\n    mut tensor<bool, [2]> t ← values ↦ tensor<bool, [2]>\n    t[[0]] ← false\n    print t.flatten()\n    let tensor<bool, [2]> filled ← t.fill(true)\n    print filled.flatten()\n    print t.flatten()\n}",
        ),
    );
    assert_eq!(
        run_c_code(&code),
        "[false, false]\n[true, true]\n[false, false]\n"
    );
}

#[test]
fn boolean_tensor_not_lifts_and_preserves_source() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit lista<bivalens> values ← [verum, falsum]\n    sit tensor<bivalens, [2]> t ← values ↦ tensor<bivalens, [2]>\n    sit tensor<bivalens, [2]> result ← ¬ t\n    nota result.flatten()\n    nota t.flatten()\n}\n";
    let code = crate::test_support::program("tensor_bool_not.fab", source);
    assert_eq!(run_c_code(&code), "[falsum, verum]\n[verum, falsum]\n");
}

#[test]
fn boolean_tensor_logic_lifts_both_operators() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit lista<bivalens> x ← [verum, verum, falsum, falsum]\n    sit lista<bivalens> y ← [verum, falsum, verum, falsum]\n    sit tensor<bivalens, [4]> a ← x ↦ tensor<bivalens, [4]>\n    sit tensor<bivalens, [4]> b ← y ↦ tensor<bivalens, [4]>\n    sit tensor<bivalens, [4]> c ← a et b\n    sit tensor<bivalens, [4]> d ← a aut b\n    sit tensor<bivalens, [4]> e ← a et falsum\n    sit tensor<bivalens, [4]> f ← verum aut b\n    nota c.flatten()\n    nota d.flatten()\n    nota e.flatten()\n    nota f.flatten()\n    nota a.flatten()\n}\n";
    let code = crate::test_support::program("tensor_bool_logic.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[verum, falsum, falsum, falsum]\n[verum, verum, verum, falsum]\n[falsum, falsum, falsum, falsum]\n[verum, verum, verum, verum]\n[verum, verum, falsum, falsum]\n"
    );
}

#[test]
fn boolean_tensor_logic_evaluates_scalar_even_when_cells_decide() {
    let source = r#"fn side() → bool {
    print 42
    return true
}
main {
    let list<bool> values ← [false, false]
    let tensor<bool, [2]> a ← values ↦ tensor<bool, [2]>
    let tensor<bool, [2]> b ← a and side()
    print b.flatten()
}"#;
    let code = crate::test_support::program(
        "tensor_bool_effect.fab",
        &crate::test_support::inline(source),
    );
    assert_eq!(run_c_code(&code), "42\n[false, false]\n");
}

#[test]
fn boolean_tensor_logic_evaluates_both_scalar_orders() {
    let source = r#"fn side(bool value) → bool {
    print 42
    return value
}
main {
    let list<bool> values ← [true, true]
    let tensor<bool, [2]> a ← values ↦ tensor<bool, [2]>
    let tensor<bool, [2]> b ← a or side(false)
    let tensor<bool, [2]> c ← side(false) and a
    print b.flatten()
    print c.flatten()
}"#;
    let code = crate::test_support::program(
        "tensor_bool_effect_orders.fab",
        &crate::test_support::inline(source),
    );
    assert_eq!(run_c_code(&code), "42\n42\n[true, true]\n[false, false]\n");
}

#[test]
fn boolean_tensor_whole_equality_compares_cells_and_negates() {
    for (spelling, expected, inverse) in [("≡", "falsum", "verum"), ("≢", "verum", "falsum")] {
        let source = format!(
            "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {{\n    sit lista<bivalens> a_data ← [verum, falsum]\n    sit lista<bivalens> b_data ← [verum, verum]\n    sit tensor<bivalens, [2]> a ← a_data ↦ tensor<bivalens, [2]>\n    sit tensor<bivalens, [2]> b ← b_data ↦ tensor<bivalens, [2]>\n    nota a {spelling} b\n    nota a {spelling} a\n}}\n"
        );
        let code = crate::test_support::program("tensor_bool_equality.fab", &source);
        assert_eq!(
            run_c_code(&code),
            format!("{expected}\n{inverse}\n"),
            "{spelling}"
        );
    }
}

/// Whole equality on boolean tensors follows the numeric rows: a run-time
/// shape mismatch folds to one verdict without an error, false for `≡` and
/// true for `≢`.
#[test]
fn boolean_tensor_whole_equality_differs_across_run_time_shapes() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nfunctio extent(numerus n) → numerus {\n    redde n\n}\nincipit {\n    sit numerus n ← extent(2)\n    sit numerus m ← extent(3)\n    sit lista<bivalens> short_data ← [verum, falsum]\n    sit lista<bivalens> long_data ← [verum, falsum, verum]\n    sit tensor<bivalens, [magnitudo n]> short ← short_data ↦ tensor<bivalens, [magnitudo n]>\n    sit tensor<bivalens, [magnitudo m]> long ← long_data ↦ tensor<bivalens, [magnitudo m]>\n    nota short ≡ long\n    nota short ≢ long\n}\n";
    let code = crate::test_support::program("tensor_bool_equality_shapes.fab", source);
    assert_eq!(run_c_code(&code), "falsum\nverum\n");
}

#[test]
fn boolean_tensor_whole_equality_evaluates_both_sides() {
    let source = r#"fn side(tensor<bool, [2]> t) → tensor<bool, [2]> {
    print 42
    return t
}
main {
    let list<bool> x ← [true, true]
    let tensor<bool, [2]> a ← x ↦ tensor<bool, [2]>
    print a ≡ side(a)
    print a ≢ side(a)
}"#;
    let code = crate::test_support::program(
        "tensor_bool_equality_effect.fab",
        &crate::test_support::inline(source),
    );
    assert_eq!(run_c_code(&code), "42\ntrue\n42\nfalse\n");
}

#[test]
fn boolean_tensor_select_lifts_scalar_and_tensor_branches() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit lista<bivalens> mask_data ← [verum, falsum]\n    sit tensor<bivalens, [2]> mask ← mask_data ↦ tensor<bivalens, [2]>\n    sit lista<bivalens> yes_data ← [falsum, verum]\n    sit tensor<bivalens, [2]> yes ← yes_data ↦ tensor<bivalens, [2]>\n    sit tensor<bivalens, [2]> r1 ← mask ✓ verum ✗ falsum\n    nota r1.flatten()\n    sit tensor<bivalens, [2]> r2 ← mask ✓ yes ✗ ¬ yes\n    nota r2.flatten()\n    sit tensor<bivalens, [2]> r3 ← mask ✓ yes ✗ verum\n    nota r3.flatten()\n}\n";
    let code = crate::test_support::program("tensor_bool_select.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[verum, falsum]\n[falsum, falsum]\n[falsum, verum]\n"
    );
}

#[test]
fn boolean_tensor_select_evaluates_both_branches() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nfunctio noisy(tensor<bivalens, [2]> m, textus tag) → tensor<bivalens, [2]> {\n    nota tag\n    redde m\n}\nincipit {\n    sit lista<bivalens> mix_data ← [verum, falsum]\n    sit tensor<bivalens, [2]> mix ← mix_data ↦ tensor<bivalens, [2]>\n    sit lista<bivalens> mask_data ← [verum, falsum]\n    sit tensor<bivalens, [2]> mask ← mask_data ↦ tensor<bivalens, [2]>\n    sit tensor<bivalens, [2]> r ← mask ✓ noisy(mix, \"then\") ✗ noisy(mix, \"else\")\n    nota r.flatten()\n}\n";
    let code = crate::test_support::program("tensor_bool_select_effect.fab", source);
    assert_eq!(run_c_code(&code), "then\nelse\n[verum, falsum]\n");
}

/// Whole equality stays refused outside the lifted numeric and boolean
/// element families: a nullable-element tensor comparison keeps the shared
/// equality refusal at the gate.
#[test]
fn nullable_tensor_whole_equality_keeps_the_shared_equality_refusal() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit lista<numerus ∪ nihil> a_data ← [7, nulla]\n    sit lista<numerus ∪ nihil> b_data ← [nulla, 3]\n    sit tensor<numerus ∪ nihil, [2]> a ← a_data ↦ tensor<numerus ∪ nihil, [2]>\n    sit tensor<numerus ∪ nihil, [2]> b ← b_data ↦ tensor<numerus ∪ nihil, [2]>\n    sit bivalens r ← a ≡ b\n}\n";
    assert_eq!(
        rejected_shaped_lift_by_issue(
            "tensor_opt_equality.fab",
            &source,
            radix_codegen_shared::tensor_lift_gate::EQUALITY_ISSUE,
        ),
        "≡"
    );
}

/// A boolean-mask select into a result outside the lifted element families
/// keeps the shared lift refusal at the gate.
#[test]
fn boolean_mask_select_to_a_nullable_result_keeps_the_shared_lift_refusal() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit lista<numerus ∪ nihil> left_data ← [7, nulla]\n    sit lista<numerus ∪ nihil> right_data ← [nulla, 3]\n    sit tensor<numerus ∪ nihil, [2]> left ← left_data ↦ tensor<numerus ∪ nihil, [2]>\n    sit tensor<numerus ∪ nihil, [2]> right ← right_data ↦ tensor<numerus ∪ nihil, [2]>\n    sit lista<bivalens> mask_data ← [verum, falsum]\n    sit tensor<bivalens, [2]> mask ← mask_data ↦ tensor<bivalens, [2]>\n    sit tensor<numerus ∪ nihil, [2]> r ← mask ✓ left ✗ right\n}\n";
    assert_eq!(
        rejected_shaped_lift_by_issue(
            "tensor_bool_select_opt.fab",
            &source,
            radix_codegen_shared::tensor_lift_gate::ISSUE,
        ),
        "✓ ✗"
    );
}

#[test]
fn planata_of_a_nested_literal_tensor_prints_the_row_major_list() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit tensor<f32, [2, 2]> t ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>\n    nota t.flatten()\n}\n";
    let code = crate::test_support::program("tensor_literal_planata.fab", source);
    assert!(
        code.contains("faber_list_f32_push(faber_a") && code.contains("faber_tensor_f32_flat_at("),
        "planata must build the f32 list family from the carrier data:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[1.0, 2.0, 3.0, 4.0]\n");
}

#[test]
fn a_nested_integer_literal_tensor_flattens_into_the_int64_list_family() {
    let code = crate::test_support::program(
        "tensor_literal_flatten_i64.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<int, [2, 2]> t ← [[1, 2], [3, 4]] ↦ tensor<int, [2, 2]>\n    print t.flatten()\n}",
        ),
    );
    assert!(
        code.contains("faber_list_i64_push(faber_a") && code.contains("faber_tensor_i64_flat_at("),
        "an integer literal tensor must flatten into the i64 list family:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[1, 2, 3, 4]\n");
}

#[test]
fn a_ragged_nested_array_literal_is_refused() {
    let result = crate::test_support::compile_c(
        "tensor_ragged_literal.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<f32, [2, 2]> t ← [[1.0, 2.0], [3.0]] ↦ tensor<f32, [2, 2]>\n    print t\n}",
        ),
    );
    assert!(result.output.is_none(), "a ragged literal must not emit");
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == Some("E1407")
                && diagnostic.diagnostic_id == Some(DiagnosticId::RectangularListLiteralRowLength)
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn a_runtime_nested_list_to_tensor_conversion_is_refused() {
    let result = crate::test_support::compile_c(
        "tensor_runtime_nested.fab",
        &crate::test_support::inline(
            "fn rows() → list<list<f32>> {\n    return [[1.0, 2.0], [3.0, 4.0]]\n}\nmain {\n    let tensor<f32, [2, 2]> t ← rows() ↦ tensor<f32, [2, 2]>\n    print t\n}",
        ),
    );
    assert!(
        result.output.is_none(),
        "a runtime nested list must not emit"
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == Some("E1383")
                && diagnostic.diagnostic_id == Some(DiagnosticId::ListToTensorNested)
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn nested_array_tensor_matrix_conversions_and_matrix_reads_run() {
    let code = crate::test_support::program(
        "tensor_matrix_routes.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<f32, [2, 2]> source ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>\n    let matrix<f32, [2, 2]> matrix_value ← source ↦ matrix<f32, [2, 2]>\n    let tensor<f32, [2, 2]> roundtrip ← matrix_value ↦ tensor<f32, [2, 2]>\n    print roundtrip\n    print matrix_value[[1, 0]]\n    print roundtrip[[0, 1]]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "[1.0, 2.0, 3.0, 4.0]\n3.0\n2.0\n");
}

#[test]
fn a_bounded_byte_list_decodes_to_a_tensor() {
    let code = crate::test_support::program(
        "bounded_byte_list_to_tensor.fab",
        &crate::test_support::inline(
            "main {\n    let list<b8, size 8> raw ← |00 00 80 3f 00 00 00 40| ↦ list<b8, size 8>\n    let tensor<f32, [2]> values ← raw ↦ tensor<f32, [2]> via le\n    print values[[0]], values[[1]]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "1.0 2.0\n");
}

#[test]
fn matrix_bracket_read_traps_on_a_computed_out_of_bounds_coordinate() {
    let stderr = run_c_failure(
        "main {\n    let matrix<f32, [2, 2]> value ← [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f32, [2, 2]>\n    let int row ← 5\n    print value[[row, 0]]\n}",
    );
    assert_eq!(stderr, "error: tensor get invalid index\n");
}

#[test]
fn byte_list_le_decode_and_one_byte_copy_run() {
    let code = crate::test_support::program(
        "byte_list_decode.fab",
        &crate::test_support::inline(
            "main {\n    let list<b8> raw ← [0, 0, 128, 63, 0, 0, 0, 64]\n    let tensor<f32, [2]> v ← raw ↦ tensor<f32, [2]> via le\n    print v[[0]]\n    print v[[1]]\n    let tensor<u8, [8]> b ← raw ↦ tensor<u8, [8]>\n    print b[[3]]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "1.0\n2.0\n63\n");
}

#[test]
fn byte_list_be_decode_and_recovery_branch_run() {
    let code = crate::test_support::program(
        "byte_list_decode_be.fab",
        &crate::test_support::inline(
            "main {\n    let list<b8> raw ← [63, 128, 0, 0]\n    let tensor<f32, [1]> v ← raw ↦ tensor<f32, [1]> via be\n    print v[[0]]\n    let list<b8> short ← [0, 0]\n    let tensor<f32, [2]> zero ← tf32[2] {}\n    let tensor<f32, [2]> w ← short ↦ tensor<f32, [2]> via le ⊥ zero\n    print w[[0]]\n    print w[[1]]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "1.0\n0.0\n0.0\n");
}

#[test]
fn byte_list_length_mismatch_inside_do_catch_prints_caught() {
    let code = crate::test_support::program(
        "byte_list_decode_catch.fab",
        &crate::test_support::inline(
            "main {\n    let list<b8> raw ← [0, 0, 128, 63]\n    do {\n        let tensor<f32, [2]> bad ← raw ↦ tensor<f32, [2]> via le\n        print bad[[0]]\n    }\n    catch err {\n        print \"caught\"\n    }\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "caught\n");
}

#[test]
fn an_uncaught_byte_list_length_mismatch_exits_as_a_conversion_failure() {
    let (status, stderr) = run_c_failure_status(
        "main {\n    let list<b8> raw ← [0, 0, 128, 63]\n    let tensor<f32, [2]> bad ← raw ↦ tensor<f32, [2]> via le\n    print bad[[0]]\n}",
    );
    assert_eq!(stderr, "error: list<b8> tensor length mismatch\n");
    assert_eq!(status, 65, "an uncaught conversion failure is EX_DATAERR");
}

#[test]
fn tensor_shape_returns_the_live_extent_list() {
    let code = crate::test_support::program(
        "tensor_shape.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<f32, [2, 3]> value ← tf32[2, 3] {}\n    print value.shape()[0]\n    print value.shape()[1]\n    print value.shape().length()\n    let list<int, size 2> dims ← value.shape()\n    print dims[1]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "2\n3\n2\n3\n");
}

#[test]
fn a_list_builds_a_runtime_extent_tensor_whose_shape_reads_live() {
    let code = crate::test_support::program(
        "tensor_runtime_shape_from_list.fab",
        &crate::test_support::inline(
            "fn runtime_extent(int value) → int {\n    return value\n}\nmain {\n    let list<f32> plana ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tf32[2, 3] fixed ← plana ↦ tensor<f32, [2, 3]>\n    let int n ← runtime_extent(3)\n    let tf32[2, size n] dynamic ← plana ↦ tensor<f32, [2, size n]>\n    print fixed.shape()[1]\n    print dynamic.shape()[1]\n    let list<int, size 2> dims ← fixed.shape()\n    print dims\n    print fixed.shape().length()\n    mut list<int> wide ← dynamic.shape() ↦ list<int>\n    wide.append(7)\n    print wide\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32_from"),
        "the list must feed the tensor constructor with the rendered shape:\n{code}"
    );
    assert_eq!(run_c_code(&code), "3\n3\n[2, 3]\n2\n[2, 3, 7]\n");
}

#[test]
fn a_runtime_extent_tensor_from_a_list_traps_on_a_length_mismatch() {
    let code = crate::test_support::program(
        "tensor_count_mismatch.fab",
        &crate::test_support::inline(
            "fn rows(int value) → int {\n    return value\n}\nfn five() → list<f32> {\n    return [1.0, 2.0, 3.0, 4.0, 5.0]\n}\nmain {\n    let list<f32> flat ← five()\n    let int n ← rows(3)\n    let tf32[2, size n] dynamic ← flat ↦ tensor<f32, [2, size n]>\n    print dynamic\n}",
        ),
    );
    let run = crate::test_support::run_c_output(&code);
    assert_eq!(run.status.code(), Some(70), "{run:?}");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("tensor conversion expected 6 elements, got 5"),
        "the constructor's count check must trap:\n{stderr}"
    );
}

#[test]
fn a_bounded_shape_list_widens_explicitly_and_grows_by_append() {
    let code = crate::test_support::program(
        "tensor_shape_widening.fab",
        &crate::test_support::inline(
            "fn rows(int value) → int {\n    return value\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let int n ← rows(3)\n    let tf32[2, size n] dynamic ← flat ↦ tensor<f32, [2, size n]>\n    mut list<int> wide ← dynamic.shape() ↦ list<int>\n    wide.append(7)\n    print wide\n}",
        ),
    );
    assert!(
        code.contains("faber_list_i64_copy(faber_a"),
        "the bounded shape list must widen through a fresh copy:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[2, 3, 7]\n");
}

#[test]
fn the_latin_explicit_shape_widening_emits_through_the_c_route() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit tf32[2, 3] grid ← vacua\n    sit lista<numerus> dims ← grid.shape() ↦ lista<numerus>\n    nota dims.longitudo()\n}\n";
    let code = crate::test_support::program("latine_shape_widening.fab", source);
    assert!(
        code.contains("faber_list_i64_copy(faber_a"),
        "the explicit widening must copy into growable storage:\n{code}"
    );
}

#[test]
fn a_size_generic_call_runs_when_its_argument_extents_agree() {
    let code = crate::test_support::program(
        "size_generic_agree.fab",
        &crate::test_support::inline(
            "fn first_sum<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 {\n    return a[[0]] + b[[0]]\n}\nmain {\n    let int n ← 3\n    let size N ← n\n    let tensor<f32, [size N]> a ← tf32[size N] {}\n    let tensor<f32, [size N]> b ← tf32[size N] {}\n    print first_sum(a, b)\n}",
        ),
    );
    assert!(
        code.contains("tensor runtime shape mismatch"),
        "the call must compare the argument extents:\n{code}"
    );
    assert_eq!(run_c_code(&code), "0.0\n");
}

#[test]
fn a_failable_size_generic_call_recovers_a_genus_error() {
    let source = r#"class Fault {
    let string why
}

fn first_sum<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 ⇥ Fault {
    if a.length() ≡ 0 {
        throw Fault { why = "empty" }
    }

    return a[[0]] + b[[0]]
}

fn outer(int n) → f32 ⇥ Fault {
    let size N ← n
    let tensor<f32, [size N]> a ← tf32[size N] {}
    let tensor<f32, [size N]> b ← tf32[size N] {}
    return first_sum(a, b)
}

main {
    do {
        print outer(3)
        print outer(0)
    }
    catch err {
        print err.why
    }
}"#;
    let code = crate::test_support::program(
        "failable_size_generic_genus_error.fab",
        &crate::test_support::inline(source),
    );
    assert!(
        code.contains("tensor runtime shape mismatch"),
        "the shape guard must remain on the failable call path:\n{code}"
    );
    assert_eq!(run_c_code(&code), "0.0\nempty\n");
}

#[test]
fn a_size_generic_call_fails_the_run_when_its_argument_extents_disagree() {
    let stderr = run_c_failure(
        "fn first_sum<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 {\n    return a[[0]] + b[[0]]\n}\nfn runtime_extent(int value) → int {\n    return value\n}\nmain {\n    let int n ← runtime_extent(2)\n    let int m ← runtime_extent(3)\n    let size N ← n\n    let size M ← m\n    let tensor<f32, [size N]> a ← tf32[size N] {}\n    let tensor<f32, [size M]> b ← tf32[size M] {}\n    print first_sum(a, b)\n}",
    );
    assert_eq!(
        stderr, "error: tensor runtime shape mismatch: 2 != 3\n",
        "the guard must report the differing extents"
    );
}

#[test]
fn a_size_generic_call_mismatch_reaches_the_catch_handler() {
    let code = crate::test_support::program(
        "size_generic_mismatch_catch.fab",
        &crate::test_support::inline(
            "fn same_rows<size N>(ref tf32[size N, 2] left, ref tf32[size N, 2] right) → int {\n    print \"entered\"\n    return left.length()\n}\nfn runtime_extent(int value) → int {\n    return value\n}\nmain {\n    let int n ← runtime_extent(2)\n    let int m ← runtime_extent(3)\n    let list<f32> flat_left ← [1.0, 2.0, 3.0, 4.0]\n    let list<f32> flat_right ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tf32[size n, 2] left ← flat_left ↦ tensor<f32, [size n, 2]>\n    let tf32[size m, 2] right ← flat_right ↦ tensor<f32, [size m, 2]>\n    do {\n        print same_rows(left, left)\n        print same_rows(left, right)\n    }\n    catch err {\n        print \"shape mismatch\"\n    }\n}",
        ),
    );
    assert_eq!(
        run_c_code(&code),
        "entered\n4\nshape mismatch\n",
        "the shape guard must reach the handler instead of trapping"
    );
}

#[test]
fn a_size_generic_mismatch_propagates_through_a_failable_caller() {
    let code = crate::test_support::program(
        "size_generic_mismatch_forwarded.fab",
        &crate::test_support::inline(
            "fn first_sum<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 {\n    return a[[0]] + b[[0]]\n}\nfn outer(int n, int m) → f32 ⇥ string {\n    let size N ← n\n    let size M ← m\n    let tensor<f32, [size N]> a ← tf32[size N] {}\n    let tensor<f32, [size M]> b ← tf32[size M] {}\n    return first_sum(a, b)\n}\nmain {\n    do {\n        print outer(2, 3)\n    }\n    catch err {\n        print err\n    }\n}",
        ),
    );
    assert_eq!(
        run_c_code(&code),
        "tensor runtime shape mismatch: 2 != 3\n",
        "a caller's channel must receive the message after the callee returns"
    );
}

#[test]
fn runtime_size_lift_constructs_empty_and_filled_tensors_with_a_guarded_extent() {
    let code = crate::test_support::program(
        "tensor_runtime_extent.fab",
        &crate::test_support::inline(
            "main {\n    let int n ← 3\n    let size N ← n\n    let tf32[size N] empty_value ← empty\n    let tf32[size N] made ← tf32[size N] {}\n    print empty_value.length()\n    print made.length()\n}",
        ),
    );
    assert!(
        code.contains("!= ((int64_t)(l_N))"),
        "crea must compare the supplied shape with the resolved runtime extent:\n{code}"
    );
    assert_eq!(run_c_code(&code), "3\n3\n");
}

#[test]
fn runtime_size_lift_rejects_negative_values_on_c() {
    let stderr = run_c_failure(
        "fn negative() → int {\n    return -3\n}\nmain {\n    let int n ← negative()\n    let size N ← n\n    print N\n}",
    );
    assert_eq!(stderr, "error: size lift must be non-negative: -3\n");
}

#[test]
fn tensor_family_instantiations_share_identical_integer_layouts() {
    let mut support = Support::default();
    support.need(Helper::Tensor(TensorElem::Sized(IntWidth::I32).family()));
    support.need(Helper::Tensor(TensorElem::Modular(IntWidth::I32).family()));
    assert_eq!(
        support
            .text(false)
            .matches("FABER_TENSOR(i32, int32_t)")
            .count(),
        1
    );
}

#[test]
fn a_rank_zero_tensor_prints_the_runners_empty_brackets() {
    let body =
        "main {\n    let tensor<f32, []> x ← empty\n    print x.shape().length()\n    print x\n}";
    assert_eq!(crate::test_support::run_c(body), "0\n[]\n");
}

#[test]
fn a_rank_zero_tensor_operand_still_runs_its_effects() {
    let body = "fn make() → tensor<f32, []> {\n    print \"made\"\n    return empty\n}\nmain {\n    print make()\n}";
    assert_eq!(crate::test_support::run_c(body), "made\n[]\n");
}

#[test]
fn tensor_fill_bound_form_is_fresh_and_statement_form_mutates_in_place() {
    let code = crate::test_support::program(
        "tensor_fill_postures.fab",
        &crate::test_support::inline(
            "main {\n    mut tf32[2] value ← empty\n    value[[0]] ← 1.0\n    value[[1]] ← 2.0\n    let tf32[2] filled ← value.fill(9.0)\n    print value.flatten()\n    print filled.flatten()\n    value.fill(7.0)\n    print value.flatten()\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32_filled_shape"),
        "a bound fill must allocate from the receiver's live shape:\n{code}"
    );
    assert!(
        code.contains("faber_tensor_f32_fill("),
        "a dropped fill result must mutate the receiver in place:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[1.0, 2.0]\n[9.0, 9.0]\n[7.0, 7.0]\n");
}

/// The same fill postures with the receiver behind a function boundary: a `mut`
/// tensor parameter is a pointer to the caller's handle, so the dropped
/// statement form writes storage the caller and its aliases still name, and the
/// bound form returns fresh storage while the caller's tensor keeps its values.
#[test]
fn tensor_fill_through_a_mut_parameter_writes_the_caller_and_bound_form_is_fresh() {
    let code = crate::test_support::program(
        "tensor_fill_mut_parameter.fab",
        &crate::test_support::inline(
            "fn clear(mut tf32[2] dst) → void {\n    dst.fill(7.0)\n}\nfn cleared(tf32[2] src) → tf32[2] {\n    return src.fill(9.0)\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    mut tf32[2] value ← flat ↦ tensor<f32, [2]>\n    mut tf32[2] alias ← value\n    clear(mut value)\n    print value.flatten()\n    print alias.flatten()\n    let tf32[2] fresh ← cleared(value)\n    print value.flatten()\n    print fresh.flatten()\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32 *p_dst)"),
        "the mut tensor parameter must be a pointer to the caller's handle:\n{code}"
    );
    assert!(
        code.contains("faber_tensor_f32_fill("),
        "a dropped fill result must mutate the receiver in place:\n{code}"
    );
    assert!(
        code.contains("faber_tensor_f32_filled_shape"),
        "a bound fill must allocate fresh storage from the receiver's shape:\n{code}"
    );
    assert_eq!(
        run_c_code(&code),
        "[7.0, 7.0]\n[7.0, 7.0]\n[7.0, 7.0]\n[9.0, 9.0]\n",
        "the caller and its alias see the statement fill; the bound fill is fresh:\n{code}"
    );
}

#[test]
fn tensor_fill_uses_the_matching_integer_carrier() {
    let code = crate::test_support::program(
        "tensor_fill_i8.fab",
        &crate::test_support::inline(
            "main {\n    mut ti8[2] value ← empty\n    value.fill(7)\n    print value.flatten()\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_i8_fill("),
        "sized-integer fill must use its own carrier family:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[7, 7]\n");
}

#[test]
fn tensor_rank_reads_the_carrier_stored_rank() {
    let body = "main {\n    let tensor<f32, []> value ← empty\n    print value.rank()\n}";
    assert_eq!(crate::test_support::run_c(body), "0\n");
    let body = "main {\n    let tensor<f32, [2, 3]> value ← empty\n    print value.rank()\n}";
    assert_eq!(crate::test_support::run_c(body), "2\n");
}

#[test]
fn tensor_rank_and_shape_read_across_carrier_families() {
    let body = "main {\n    let tensor<i64, [2, 3]> value ← empty\n    print value.rank()\n    print value.shape()\n}";
    assert_eq!(crate::test_support::run_c(body), "2\n[2, 3]\n");
    let body = "main {\n    let tensor<f64, [4]> value ← empty\n    print value.shape()\n    print value.rank()\n    let int r ← value.rank()\n    print r + 1\n}";
    assert_eq!(crate::test_support::run_c(body), "[4]\n1\n2\n");
    let body = "main {\n    let tensor<f32, []> value ← empty\n    print value.shape()\n}";
    assert_eq!(crate::test_support::run_c(body), "[]\n");
}

#[test]
fn tensor_rank_and_shape_read_a_borrowed_parameter_tensor() {
    let body = "fn axes(tensor<f32, [2, 3]> value) → int {\n    return value.rank()\n}\nmain {\n    let tensor<f32, [2, 3]> grid ← empty\n    print axes(grid)\n    print grid.shape()[0]\n}";
    assert_eq!(crate::test_support::run_c(body), "2\n2\n");
}

#[test]
fn tensor_rank_and_shape_read_the_sized_integer_carrier() {
    let body = "main {\n    let tensor<i8, [2, 3]> value ← empty\n    print value.rank()\n    print value.shape()\n}";
    assert_eq!(crate::test_support::run_c(body), "2\n[2, 3]\n");
}

#[test]
fn tensor_rank_and_shape_read_a_fresh_transposed_tensor() {
    let body = "main {\n    let tensor<f32, [2, 3]> value ← empty\n    print value.transpose().rank()\n    print value.transpose().shape()\n}";
    assert_eq!(crate::test_support::run_c(body), "2\n[3, 2]\n");
}

#[test]
fn tensor_methods_outside_the_carrier_subset_remain_named_refusals() {
    let issue = rejected_construct(
        "tensor_silu.corpus.fab",
        "main {\n    let tensor<f32, []> value ← empty\n    print value.silu()\n}",
    );
    assert!(
        issue.contains("tensor method outside the C carrier subset"),
        "{issue}"
    );
}

#[test]
fn rank_three_tensor_transpose_is_refused_before_emission() {
    let issue = rejected_construct(
        "tensor_rank_three_transpose.corpus.fab",
        "main {\n    let tensor<f32, [2, 3, 4]> value ← empty\n    print value.transpose()\n}",
    );
    assert!(
        issue.contains("tensor transpose outside the C rank-two subset"),
        "{issue}"
    );
}

#[test]
fn matrix_and_sparse_families_keep_their_own_rejection_names() {
    let issue = rejected_construct(
        "tensor_family.corpus.fab",
        "+++ toml\nlocale = \"la\"\n+++ faber\nfunctio f(sparsa<f32, [1, 1]> value) → numerus { redde 0 }\nincipit {}\n",
    );
    assert!(issue.contains("sparsa type"), "{issue}");
}

#[test]
fn unsupported_tensor_element_types_fail_closed_by_name() {
    let issue = rejected_construct(
        "tensor_element.corpus.fab",
        "fn take(tensor<string, []> value) → int {\n    return 0\n}\nmain {}",
    );
    assert!(
        issue.contains("tensor element type outside the C carrier family"),
        "{issue}"
    );
}

#[test]
fn integer_tensor_addition_uses_the_range_rule_per_cell() {
    let code = crate::test_support::program(
        "tensor_int_add.corpus.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<u8, [3]> a ← [200, 1, 100] ↦ tensor<u8, [3]>\n    let tensor<u16, [3]> r ← a + 50\n    print r.flatten()\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "[250, 51, 150]\n");
}

#[test]
fn integer_tensor_i16_narrowing_traps_on_element_store() {
    let stderr = run_c_failure(
        "main {\n    let tensor<i16, [2]> a ← [30000, 1] ↦ tensor<i16, [2]>\n    let tensor<i16, [2]> r ← a.maximum(40000)\n    print r.flatten()\n}",
    );
    assert!(stderr.contains("integer overflow"), "{stderr}");
}

#[test]
fn integer_tensor_rank_three_and_empty_scalar_lifts() {
    let source = include_str!(
        "../../../corpus/behavior/tensor-lift/integer-rank-three-and-empty-scalar-lifts/main.fab"
    );
    let code = crate::test_support::program("integer_rank_three.fab", source);
    assert_eq!(run_c_code(&code), "[9, 8, 7, 6, 5, 4, 3, 2]\n[]\n");
}

#[test]
fn integer_tensor_rank_two_scalar_lifts_preserve_order() {
    let source =
        include_str!("../../../corpus/behavior/tensor-lift/integer-rank-two-scalar-lifts/main.fab");
    let code = crate::test_support::program("integer_rank_two.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[1, 2, 3, 4]\n[8, 7, 6, 5]\n[4, 6, 8, 10]\n[10, 6, 5, 4]\n[0, 2, 0, 0]\n"
    );
}

#[test]
fn integer_tensor_scalar_orders_floor_negative_values() {
    let source =
        include_str!("../../../corpus/behavior/tensor-lift/integer-scalar-orders-floor/main.fab");
    let code = crate::test_support::program("integer_scalar_orders_floor.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[-6, 4]\n[-2, 1]\n[-3, 3]\n[1, 0]\n[-2, 1]\n"
    );
}

#[test]
fn integer_tensor_scalar_subtraction_preserves_operand_order() {
    let code = crate::test_support::program(
        "tensor_int_reverse_sub.corpus.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<u8, [2]> a ← [1, 2] ↦ tensor<u8, [2]>\n    let tensor<i16, [2]> r ← 10 - a\n    print r.flatten()\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "[9, 8]\n");
}

#[test]
fn integer_tensor_modular_scalar_division_and_remainder_use_wide_helpers() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind, HirStatementKind};
    use radix_module::codegen::Target;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    use radix_types::{NumericWidth, Type};

    // Mixed modular/integer operands are refused by the frontend, so test this
    // emitter boundary with synthetic operand and result type facts.
    let emit = |first: u8, word: u8, origin: &str| {
        let session = Session::new(
            Config::default()
                .with_target(Target::HirC)
                .with_dev_locale_root(),
        );
        let prints = if origin == "result" {
            ""
        } else {
            "    print d.flatten()\n    print r.flatten()\n"
        };
        let scalar = if origin == "nested" { "(w + 1)" } else { "w" };
        let body = format!(
            "main {{\n    let tensor<u8, [2]> a ← [{first}, 3] ↦ tensor<u8, [2]>\n    let u8 w ← {word}\n    let tensor<u8, [2]> d ← a / {scalar}\n    let tensor<u8, [2]> r ← {scalar} % a\n{prints}}}"
        );
        let mut analyzed = analyze_source(
            &session,
            "tensor_modular_scalar.fab",
            &crate::test_support::inline(&body),
            AnalyzeRequest::default(),
        )
        .expect("analysis");
        let modular = analyzed.types.intern(Type::ModularWord(NumericWidth::U8));
        let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
        for (index, scalar_on_left) in [(2, false), (3, true)] {
            let HirStatementKind::Local(local) = &mut statements[index].kind else {
                panic!("local")
            };
            let expr = local.init.as_mut().unwrap();
            if origin == "result" {
                let Type::Tensor(_, shape) = *analyzed.types.get(expr.ty.unwrap()) else {
                    panic!("tensor")
                };
                expr.ty = Some(analyzed.types.tensor_with_shape(modular, shape));
                local.ty = expr.ty;
            } else if origin == "scalar" || origin == "nested" {
                let HirExpressionKind::Binary(_, left, right) = &mut expr.kind else {
                    panic!("binary")
                };
                let scalar = if scalar_on_left { left } else { right };
                if origin == "nested" {
                    let HirExpressionKind::Binary(_, left, _) = &mut scalar.kind else {
                        panic!("nested scalar binary")
                    };
                    left.ty = Some(modular);
                } else {
                    scalar.ty = Some(modular);
                }
            }
        }
        crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
            .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
            .expect("C emission")
            .code
    };
    let ordinary = emit(2, 6, "ordinary");
    assert!(!ordinary.contains("faber_div_wide("), "{ordinary}");
    assert!(!ordinary.contains("faber_rem_wide("), "{ordinary}");
    for origin in ["scalar", "nested", "result"] {
        let code = emit(2, 6, origin);
        assert!(code.contains("faber_div_wide("), "{code}");
        assert!(code.contains("faber_rem_wide("), "{code}");
        let output = match origin {
            "result" => "",
            "nested" => "[0, 0]\n[1, 1]\n",
            _ => "[0, 0]\n[0, 0]\n",
        };
        assert_eq!(run_c_code(&code), output);
    }
    for (first, word) in [(2, 0), (0, 6)] {
        let run = crate::test_support::run_c_output(&emit(first, word, "scalar"));
        assert!(!run.status.success());
        assert_eq!(
            String::from_utf8_lossy(&run.stderr),
            "error: modular division failed\n"
        );
    }
}

#[test]
fn integer_tensor_negation_lifts_and_checks_the_element_store() {
    let code = crate::test_support::program(
        "tensor_i16_neg.corpus.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<i16, [2]> a ← [-2, 4] ↦ tensor<i16, [2]>\n    let tensor<i16, [2]> r ← -a\n    print r.flatten()\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "[2, -4]\n");

    let stderr = run_c_failure(
        "main {\n    let tensor<u8, [3]> a ← [200, 1, 100] ↦ tensor<u8, [3]>\n    let tensor<u8, [3]> r ← -a\n    print r.flatten()\n}",
    );
    assert!(stderr.contains("integer overflow"), "{stderr}");
}

#[test]
fn integer_tensor_chained_temporaries_are_released() {
    let code = crate::test_support::program(
        "tensor_integer_fresh.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<int, [2]> a ← [-2, 4] ↦ tensor<int, [2]>\n    let tensor<int, [2]> b ← [3, 5] ↦ tensor<int, [2]>\n    let list<int> x ← ((-a) + b).flatten()\n    let list<u8> y ← (a % 3).flatten()\n    let list<int> z ← (-(-a)).flatten()\n    let list<int> w ← (a + b).flatten()\n    print x\n    print y\n    print z\n    print w\n}",
        ),
    );
    assert_eq!(
        code.matches("if (1u) faber_tensor_i64_release(&").count(),
        2,
        "nested unary temporaries must be released:\n{code}"
    );
    assert_eq!(
        code.matches("if ((1u) != 0u) { faber_tensor_i64_release(&")
            .count(),
        3,
        "fresh integer receivers must be released:\n{code}"
    );
    assert!(
        code.contains("if ((1u) != 0u) { faber_tensor_u8_release(&"),
        "fresh remainder receiver must be released:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[5, 1]\n[1, 1]\n[-2, 4]\n[1, 9]\n");
}

#[test]
fn integer_tensor_extrema_lift_mixed_widths_under_the_range_rule() {
    let body = "main {\n    let list<u8> a_data ← [200, 100]\n    let tensor<u8, [2]> a ← a_data ↦ tensor<u8, [2]>\n    let list<u16> b_data ← [1000, 2]\n    let tensor<u16, [2]> b ← b_data ↦ tensor<u16, [2]>\n    let tensor<u16, [2]> m ← a.maximum(b)\n    print m.flatten()\n    let tensor<u16, [2]> n ← a.minimum(b)\n    print n.flatten()\n}";
    assert_eq!(crate::test_support::run_c(body), "[1000, 100]\n[200, 2]\n");
}

#[test]
fn integer_tensor_scalar_extrema_lift_per_element() {
    for (method, expected) in [("maximum", "[200, 100]\n"), ("minimum", "[3, 3]\n")] {
        let body = format!(
            "main {{\n    let tensor<u8, [2]> a ← [200, 100] ↦ tensor<u8, [2]>\n    let tensor<u8, [2]> m ← a.{method}(3)\n    print m.flatten()\n}}"
        );
        assert_eq!(crate::test_support::run_c(&body), expected);
    }
}

#[test]
fn integer_tensor_extrema_narrowing_traps_on_store() {
    for (method, scalar) in [("maximum", "300"), ("minimum", "-1")] {
        let body = format!(
            "main {{\n    let tensor<u8, [2]> a ← [1, 2] ↦ tensor<u8, [2]>\n    let tensor<u8, [2]> r ← a.{method}({scalar})\n    print r.flatten()\n}}"
        );
        let stderr = run_c_failure(&body);
        assert!(stderr.contains("integer overflow"), "{method}: {stderr}");
    }
}

#[test]
fn float_tensor_extrema_lift_tensor_and_scalar_peers() {
    let body = "main {\n    let tensor<f32, [2, 2]> a ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>\n    let tensor<f32, [2, 2]> b ← [[4.0, 3.0], [2.0, 1.0]] ↦ tensor<f32, [2, 2]>\n    let tensor<f32, [2, 2]> r1 ← a.maximum(b)\n    print r1.flatten()\n    let tensor<f32, [2, 2]> r2 ← a.minimum(b)\n    print r2.flatten()\n    let tensor<f32, [2, 2]> r3 ← a.maximum(2.5)\n    print r3.flatten()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "[4.0, 3.0, 3.0, 4.0]\n[1.0, 2.0, 2.0, 1.0]\n[2.5, 2.5, 3.0, 4.0]\n"
    );
}

#[test]
fn chained_extrema_temporaries_are_released() {
    let code = crate::test_support::program(
        "tensor_extrema_fresh.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<int, [2]> a ← [-2, 4] ↦ tensor<int, [2]>\n    let tensor<int, [2]> b ← [3, 5] ↦ tensor<int, [2]>\n    let list<int> x ← a.maximum(b).minimum(3).flatten()\n    print x\n}",
        ),
    );
    assert_eq!(
        code.matches("if (1u) faber_tensor_i64_release(&").count(),
        1,
        "a chained extrema temporary must be released:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[3, 3]\n");
}

#[test]
fn integer_tensor_comparisons_produce_boolean_tensor() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit tensor<numerus, [2]> a ← [2, 4] ↦ tensor<numerus, [2]>\n    sit tensor<numerus, [2]> b ← [3, 1] ↦ tensor<numerus, [2]>\n    sit tensor<bivalens, [2]> m ← a ≻ b\n    nota m.flatten()\n}\n";
    let code = crate::test_support::program("tensor_int_compare.corpus.fab", source);
    assert_eq!(run_c_code(&code), "[falsum, verum]\n");
}

#[test]
fn integer_tensor_comparisons_cover_operators_and_operand_orders() {
    for (spelling, expected) in [
        (
            "≺",
            ["[verum, falsum]", "[verum, falsum]", "[falsum, verum]"],
        ),
        (
            "≻",
            ["[falsum, verum]", "[falsum, verum]", "[verum, falsum]"],
        ),
        (
            "≼",
            ["[verum, falsum]", "[verum, falsum]", "[falsum, verum]"],
        ),
        (
            "≽",
            ["[falsum, verum]", "[falsum, verum]", "[verum, falsum]"],
        ),
        (
            "≅",
            ["[falsum, falsum]", "[falsum, falsum]", "[falsum, falsum]"],
        ),
        ("≇", ["[verum, verum]", "[verum, verum]", "[verum, verum]"]),
    ] {
        for ((left, right), expected) in [("a", "b"), ("a", "3"), ("3", "a")]
            .into_iter()
            .zip(expected)
        {
            let source = format!(
                "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {{\n    sit tensor<numerus, [2]> a ← [2, 4] ↦ tensor<numerus, [2]>\n    sit tensor<numerus, [2]> b ← [3, 1] ↦ tensor<numerus, [2]>\n    sit tensor<bivalens, [2]> m ← {left} {spelling} {right}\n    nota m.flatten()\n}}\n"
            );
            let code = crate::test_support::program("tensor_int_compare_matrix.fab", &source);
            assert_eq!(
                run_c_code(&code),
                format!("{expected}\n"),
                "{left} {spelling} {right}"
            );
        }
    }
}

#[test]
fn float_tensor_whole_equality_shapes_and_nan() {
    for (source, expected) in [
        (
            include_str!(
                "../../../corpus/behavior/tensor-lift/whole-equality-differs-across-run-time-shapes-without-an-error/main.fab"
            ),
            "falsum\nverum\nverum\n",
        ),
        (
            "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit f32 zero ← 0.0\n    sit f32 nan ← zero ÷ zero\n    sit tensor<f32, [2]> n ← [nan, 1.0] ↦ tensor<f32, [2]>\n    nota n ≡ n\n    nota n ≢ n\n}\n",
            "falsum\nverum\n",
        ),
    ] {
        let code = crate::test_support::program("tensor_float_equality.fab", source);
        assert_eq!(run_c_code(&code), expected);
    }
}

#[test]
fn float_tensor_whole_equality_transposed_view() {
    let body = "main {\n    let list<f32> x ← [1.0, 2.0, 3.0, 4.0]\n    let list<f32> y ← [1.0, 3.0, 2.0, 4.0]\n    let tensor<f32, [2, 2]> a ← x ↦ tensor<f32, [2, 2]>\n    let tensor<f32, [2, 2]> b ← y ↦ tensor<f32, [2, 2]>\n    print a.transpose() ≡ b\n    print a.transpose() ≡ a\n}";
    let code = crate::test_support::program(
        "tensor_view_equality.fab",
        &crate::test_support::inline(body),
    );
    assert_eq!(run_c_code(&code), "true\nfalse\n");
}

#[test]
fn integer_tensor_whole_equality() {
    for (spelling, expected) in [("≡", "falsum"), ("≢", "verum")] {
        let source = format!(
            "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {{\n    sit tensor<numerus, [2]> a ← [2, 4] ↦ tensor<numerus, [2]>\n    sit tensor<numerus, [2]> b ← [3, 1] ↦ tensor<numerus, [2]>\n    nota a {spelling} b\n    nota a {spelling} a\n}}\n"
        );
        let code = crate::test_support::program("tensor_int_equality.fab", &source);
        let inverse = if expected == "falsum" {
            "verum"
        } else {
            "falsum"
        };
        assert_eq!(run_c_code(&code), format!("{expected}\n{inverse}\n"));
    }
}

#[test]
fn tensor_element_lists_construct_read_store_and_survive_a_source_rebind() {
    let body = "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n    let list<f32> other ← [4.0, 3.0, 2.0, 1.0]\n    let list<f32> nines ← [9.0, 9.0, 9.0, 9.0]\n    mut tf32[2, 2] g ← flat ↦ tensor<f32, [2, 2]>\n    let tf32[2, 2] fresh ← other ↦ tensor<f32, [2, 2]>\n    mut list<tf32[2, 2]> xs ← [g, fresh]\n    print xs.length()\n    print xs[0][[0, 0]], xs[0][[1, 1]]\n    xs[1] ← g\n    print xs[1][[0, 0]], xs[1][[1, 1]]\n    xs ← [fresh]\n    print xs.length()\n    print xs[0][[0, 0]], xs[0][[1, 1]]\n    g ← nines ↦ tensor<f32, [2, 2]>\n    print xs[0][[0, 0]], xs[0][[1, 1]]\n    print g[[0, 0]], g[[1, 1]]\n}";
    let code = crate::test_support::program(
        "tensor_element_list.fab",
        &crate::test_support::inline(body),
    );
    assert!(
        code.contains("FABER_LIST_FAMILY(tensor_f32, faber_tensor_f32, ((faber_tensor_f32){0}))"),
        "the tensor list family stores the by-value handle:\n{code}"
    );
    assert!(
        code.contains("faber_tensor_f32_retain("),
        "an element store retains the tensor storage:\n{code}"
    );
    // The default `faber run` route prints the same lines for this source.
    assert_eq!(
        crate::test_support::run_c(body),
        "2\n1.0 4.0\n1.0 4.0\n1\n4.0 1.0\n4.0 1.0\n9.0 9.0\n"
    );
}

#[test]
fn tensor_element_lists_refuse_other_operations_by_name() {
    let list = "main {\n    let list<f32> flat ← [1.0, 2.0]\n    let tf32[1, 2] g ← flat ↦ tensor<f32, [1, 2]>\n    let list<tf32[1, 2]> xs ← [g]\n";
    let display = rejected_construct(
        "tensor_list_display.fab",
        &format!("{list}    print xs\n}}"),
    );
    assert!(
        display.contains("display of a list of tensors"),
        "{display}"
    );
    // A tensor member reaches the tensor lift guard before the list route.
    let membership = rejected_construct(
        "tensor_list_membership.fab",
        &format!("{list}    print g ∈ xs\n}}"),
    );
    assert!(
        membership.contains("tensor lift of a scalar outside the element family"),
        "{membership}"
    );
    let first = rejected_construct(
        "tensor_list_first.fab",
        &format!("{list}    print xs.first()\n}}"),
    );
    assert!(
        first.contains("list method outside tensor-element storage"),
        "{first}"
    );
    let window = rejected_construct(
        "tensor_list_window.fab",
        &format!("{list}    print xs[0‥1].length()\n}}"),
    );
    assert!(
        window.contains("list window on a list of tensors"),
        "{window}"
    );
    let spread = rejected_construct(
        "tensor_list_spread.fab",
        &format!("{list}    let list<tf32[1, 2]> ys ← [g, spread xs]\n    print ys.length()\n}}"),
    );
    assert!(
        spread.contains("spread construction of a list of tensors"),
        "{spread}"
    );
    let nested = rejected_construct(
        "tensor_list_nested.fab",
        &format!(
            "{list}    let list<list<tf32[1, 2]>> nested ← [xs]\n    print nested.length()\n}}"
        ),
    );
    assert!(nested.contains("list of lists of tensors"), "{nested}");
    // The runner's copy boundary duplicates every tensor in the list, so the
    // shallow list copy (which would alias) is refused rather than emitted.
    let copy = rejected_construct(
        "tensor_list_copy.fab",
        &format!("{list}    mut list<tf32[1, 2]> ys ← copy xs\n    print ys.length()\n}}"),
    );
    assert!(copy.contains("copy of a list of tensors"), "{copy}");
    let iteration = rejected_construct(
        "tensor_list_iteration.fab",
        &format!("{list}    for from xs let item {{\n        print item.length()\n    }}\n}}"),
    );
    assert!(
        iteration.contains("iteration over a list of tensors"),
        "{iteration}"
    );
    let sink = rejected_construct(
        "tensor_list_sink.fab",
        &format!("{list}    mut list<tf32[1, 2]> ys ← [g]\n    ys ⇇ g\n}}"),
    );
    assert!(sink.contains("sink into a list of tensors"), "{sink}");
}

#[test]
fn a_tensor_list_element_passed_to_a_function_aliases_its_storage() {
    let body = "fn corner(tf32[2, 2] t) → f32 {\n    return t[[1, 1]]\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n    let list<f32> other ← [4.0, 3.0, 2.0, 1.0]\n    mut tf32[2, 2] g ← flat ↦ tensor<f32, [2, 2]>\n    let tf32[2, 2] fresh ← other ↦ tensor<f32, [2, 2]>\n    let list<tf32[2, 2]> xs ← [g, fresh]\n    print corner(xs[0])\n    g[[1, 1]] ← 7.0\n    print corner(xs[0])\n    print g[[1, 1]]\n}";
    // The default `faber run` route prints the same lines for this source.
    assert_eq!(crate::test_support::run_c(body), "4.0\n7.0\n7.0\n");
}

#[test]
fn a_stored_tensor_list_element_keeps_the_storage_of_a_rebound_source() {
    let body = "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n    let list<f32> nines ← [9.0, 9.0, 9.0, 9.0]\n    mut tf32[2, 2] g ← flat ↦ tensor<f32, [2, 2]>\n    let tf32[2, 2] seed ← flat ↦ tensor<f32, [2, 2]>\n    mut list<tf32[2, 2]> xs ← [seed]\n    xs[0] ← g\n    g ← nines ↦ tensor<f32, [2, 2]>\n    print xs[0][[0, 0]], xs[0][[1, 1]]\n    print g[[0, 0]], g[[1, 1]]\n}";
    // The default `faber run` route prints the same lines for this source.
    assert_eq!(crate::test_support::run_c(body), "1.0 4.0\n9.0 9.0\n");
}

#[test]
fn a_literal_tensor_list_element_keeps_the_storage_of_a_rebound_source() {
    let body = "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n    let list<f32> nines ← [9.0, 9.0, 9.0, 9.0]\n    mut tf32[2, 2] g ← flat ↦ tensor<f32, [2, 2]>\n    mut list<tf32[2, 2]> xs ← [g]\n    g ← nines ↦ tensor<f32, [2, 2]>\n    print xs[0][[0, 0]], xs[0][[1, 1]]\n    print g[[0, 0]], g[[1, 1]]\n}";
    // The default `faber run` route prints the same lines for this source.
    assert_eq!(crate::test_support::run_c(body), "1.0 4.0\n9.0 9.0\n");
}

#[test]
fn a_copy_bind_is_written_without_touching_the_source_cells() {
    let code = crate::test_support::program(
        "tensor_copy_bind.fab",
        &crate::test_support::inline(
            "main {\n    mut tf32[2] original ← empty\n    original[[0]] ← 1.0\n    original[[1]] ← 2.0\n    mut tf32[2] copied ← copy original\n    copied[[0]] ← 9.0\n    print original[[0]]\n    print original[[1]]\n    print copied[[0]]\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32_copy("),
        "the copy bind must allocate fresh tensor storage:\n{code}"
    );
    assert_eq!(run_c_code(&code), "1.0\n2.0\n9.0\n");
}

#[test]
fn tensor_copy_gathers_logical_cells_and_handles_empty_shape() {
    // The runtime helper must keep using logical addressing when views are added.
    let runtime = include_str!("../../../runtime/c/faber_tensor.inc");
    let copy = runtime
        .split("faber_tensor_##NAME##_copy(")
        .nth(1)
        .unwrap()
        .split("faber_tensor_##NAME##_length(")
        .next()
        .unwrap();
    assert!(copy.contains("faber_tensor_##NAME##_cell("), "{copy}");
    let body = "main {
    let tf32[0] original ← empty
    let tf32[0] copied ← copy original
    print copied.flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "[]\n");
}

#[test]
fn tensor_matmul_reads_both_operands_as_logical_cells() {
    let runtime = include_str!("../../../runtime/c/faber_tensor.inc");
    let matmul = runtime
        .split("faber_tensor_##NAME##_matmul(")
        .nth(1)
        .unwrap()
        .split("#define FABER_TENSOR_SUM")
        .next()
        .unwrap();
    assert!(matmul.contains("_cell(left.storage"), "{matmul}");
    assert!(matmul.contains("right.storage, k * columns"), "{matmul}");
    let body = "main {
    let tf32[2, 2] a ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
    let tf32[2, 2] b ← [[5.0, 6.0], [7.0, 8.0]] ↦ tensor<f32, [2, 2]>
    let tf32[2, 2] c ← a ⋅ b
    print c.flatten()
}";
    assert_eq!(
        crate::test_support::run_c(body),
        "[19.0, 22.0, 43.0, 50.0]\n"
    );
}

#[test]
fn a_copy_argument_gives_the_callee_fresh_storage_it_may_write() {
    let code = crate::test_support::program(
        "tensor_copy_argument.fab",
        &crate::test_support::inline(
            "fn scribble(copy tf32[2] t) → f32 {\n    t[[0]] ← 7.5\n    return t[[1]]\n}\nmain {\n    mut tf32[2] g ← empty\n    g[[0]] ← 1.0\n    g[[1]] ← 2.0\n    print scribble(copy g)\n    print g[[0]]\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32_copy("),
        "a copy argument must duplicate the tensor before the callee aliases it:\n{code}"
    );
    assert_eq!(run_c_code(&code), "2.0\n1.0\n");
}

#[test]
fn tensor_flatten_prints_the_row_major_list_the_reference_route_prints() {
    let code = crate::test_support::program(
        "tensor_flatten.fab",
        &crate::test_support::inline(
            "main {\n    mut tf32[2, 3] m ← empty\n    m[[0, 0]] ← 1.0\n    m[[0, 1]] ← 2.0\n    m[[0, 2]] ← 3.0\n    m[[1, 0]] ← 4.0\n    m[[1, 1]] ← 5.0\n    m[[1, 2]] ← 6.0\n    print m.flatten()\n}",
        ),
    );
    assert!(
        code.contains("faber_list_f32_push(faber_a") && code.contains("faber_tensor_f32_flat_at("),
        "flatten must produce the f32 list family in carrier order:\n{code}"
    );
    // The output must equal the default route's `print m.flatten()`.
    assert_eq!(run_c_code(&code), "[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n");
}

#[test]
fn integer_tensor_flatten_uses_the_matching_int64_list_family() {
    let code = crate::test_support::program(
        "tensor_flatten_i64.fab",
        &crate::test_support::inline(
            "main {\n    mut ti64[2, 2] t ← empty\n    t[[0, 0]] ← 1\n    t[[0, 1]] ← 2\n    t[[1, 0]] ← 3\n    t[[1, 1]] ← 4\n    print t.flatten()\n}",
        ),
    );
    assert!(
        code.contains("faber_list_i64_push(faber_a") && code.contains("faber_tensor_i64_flat_at("),
        "an int tensor flattens into the i64 list family:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[1, 2, 3, 4]\n");
}

#[test]
fn a_vector_converts_to_a_rank_one_tensor_and_prints_the_lanes() {
    let code = crate::test_support::program(
        "vector_to_tensor.fab",
        &crate::test_support::inline(
            "main {\n    let vector<f32, size 3> w ← [1.0, 2.0, 3.0] ↦ vector<f32, size 3>\n    let tf32[3] t ← w ↦ tensor<f32, [3]>\n    print t\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32_from"),
        "the vector lanes must copy into the tensor constructor:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[1.0, 2.0, 3.0]\n");
}

#[test]
fn a_rank_one_tensor_converts_to_a_vector_and_reads_a_lane() {
    let code = crate::test_support::program(
        "tensor_to_vector.fab",
        &crate::test_support::inline(
            "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0]\n    let tf32[3] t ← flat ↦ tensor<f32, [3]>\n    let vector<f32, size 3> v ← t ↦ vector<f32, size 3>\n    print v[1]\n}",
        ),
    );
    assert!(code.contains("faber_tensor_f32_flat_at("), "{code}");
    assert_eq!(run_c_code(&code), "2.0\n");
}

#[test]
fn an_effectful_tensor_source_is_evaluated_once_when_converted_to_a_vector() {
    let code = crate::test_support::program(
        "effectful_tensor_to_vector.fab",
        &crate::test_support::inline(
            "fn mark(tensor<f32, [3]> value) → tensor<f32, [3]> {\n    print \"made\"\n    return value\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0, 3.0]\n    let tensor<f32, [3]> t ← flat ↦ tensor<f32, [3]>\n    let vector<f32, size 3> v ← mark(t) ↦ vector<f32, size 3>\n    print v[1]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "made\n2.0\n");
}

#[test]
fn a_tensor_converts_to_a_list_of_its_element_class() {
    let code = crate::test_support::program(
        "tensor_to_list.fab",
        &crate::test_support::inline(
            "main {\n    let list<int> xs ← [7, 8, 9]\n    let ti64[3] t ← xs ↦ tensor<int, [3]>\n    let list<int> ys ← t ↦ list<int>\n    print ys\n}",
        ),
    );
    assert!(
        code.contains("faber_list_i64_push"),
        "the conversion must build the i64 list family in carrier order:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[7, 8, 9]\n");
}

#[test]
fn a_tensor_element_change_copies_cell_by_cell_through_the_store_rule() {
    let code = crate::test_support::program(
        "tensor_element_change.fab",
        &crate::test_support::inline(
            "main {\n    let list<float> xs ← [1.0, 2.0]\n    let tf64[2] t ← xs ↦ tensor<float, [2]>\n    let tf32[2] half ← t ↦ tensor<f32, [2]>\n    print half\n    let list<int> ys ← [7, 8]\n    let ti64[2] n ← ys ↦ tensor<int, [2]>\n    let tf64[2] wide ← n ↦ tensor<float, [2]>\n    print wide\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32_filled_shape"),
        "the element change must allocate the destination family:\n{code}"
    );
    assert!(code.contains("faber_tensor_f64_flat_at("), "{code}");
    assert!(code.contains("faber_tensor_i64_flat_at("), "{code}");
    assert_eq!(run_c_code(&code), "[1.0, 2.0]\n[7.0, 8.0]\n");
}

#[test]
fn tensor_logical_reads_use_flat_accessors() {
    let code = crate::test_support::emitted(
        "main {\n    let tf32[2, 2] source ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>\n    let list<int> pos ← [1, 0]\n    print source.get(pos) ⊥ 0.0\n    let tf64[2, 2] converted ← source ↦ tensor<f64, [2, 2]>\n    print converted.flatten()\n    let matrix<f32, [2, 2]> matrix_value ← source ↦ matrix<f32, [2, 2]>\n    print matrix_value[[1, 1]]\n}",
    );
    assert!(
        code.matches("faber_tensor_f32_flat_at(").count() >= 6,
        "{code}"
    );
    assert_eq!(run_c_code(&code), "3.0\n[1.0, 2.0, 3.0, 4.0]\n4.0\n");
}

#[test]
fn tensor_element_conversions_that_may_overflow_remain_named_refusals() {
    let channel = rejected_construct(
        "tensor_narrowing_channel.fab",
        &crate::test_support::inline(
            "fn narrow(tensor<int, [2]> source) → tensor<i8, [2]> ⇥ string {\n    return source ↦ tensor<i8, [2]>\n}\nmain {}",
        ),
    );
    assert!(
        channel.contains("tensor-to-tensor element conversion that can fail"),
        "a fallible cell conversion must not emit trapping fit code: {channel}"
    );

    let recovery = rejected_construct(
        "tensor_narrowing_recovery.fab",
        &crate::test_support::inline(
            "fn narrow(tensor<int, [2]> source, tensor<i8, [2]> fallback) → tensor<i8, [2]> {\n    return source ↦ tensor<i8, [2]> ⊥ fallback\n}\nmain {}",
        ),
    );
    assert!(
        recovery.contains("tensor-to-tensor element conversion that can fail"),
        "a fallible cell conversion with a recovery must remain refused until recovery is lowered: {recovery}"
    );
}

#[test]
fn a_range_safe_tensor_integer_element_change_runs() {
    let output = crate::test_support::run_c(
        "main {\n    let list<i8> values ← [7, 8]\n    let tensor<i8, [2]> narrow ← values ↦ tensor<i8, [2]>\n    let tensor<i16, [2]> wide ← narrow ↦ tensor<i16, [2]>\n    print wide[[0]], wide[[1]]\n}",
    );
    assert_eq!(output, "7 8\n");
}

#[test]
fn a_runtime_list_materializes_into_a_matrix_with_a_length_check() {
    let code = crate::test_support::program(
        "list_to_matrix.fab",
        &crate::test_support::inline(
            "main {\n    let list<f32> xs ← [1.0, 2.0, 3.0, 4.0]\n    let matrix<f32, [2, 2]> m ← xs ↦ matrix<f32, [2, 2]>\n    print m[[1, 1]]\n}",
        ),
    );
    assert!(
        code.contains("->len != INT64_C(4)"),
        "the materialization must check the live length against the cell count:\n{code}"
    );
    assert_eq!(run_c_code(&code), "4.0\n");
}

#[test]
fn flatten_of_a_fresh_tensor_releases_it_after_copying_the_cells() {
    let code = crate::test_support::program(
        "tensor_flatten_fresh.fab",
        &crate::test_support::inline(
            "main {\n    mut tf32[2] m ← empty\n    m[[0]] ← 1.5\n    m[[1]] ← -2.5\n    let list<f32> flat ← (m + m).flatten()\n    print flat\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32_release(&"),
        "a fresh receiver must be released once its cells are in the list:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[3.0, -5.0]\n");
}

/// A `mut` tensor parameter is a pointer to the caller's handle, so a whole rebind
/// in the callee reaches the caller. `ref` and by-value tensor parameters are not.
#[test]
fn a_mut_tensor_parameter_takes_the_callers_handle_by_pointer() {
    let code = crate::test_support::program(
        "tensor_mut_parameter_pointer.fab",
        &crate::test_support::inline(
            "fn take(mut tf32[2] b) → void {\n    print b[[0]]\n}\nmain {\n    mut tf32[2] g ← empty\n    take(mut g)\n}",
        ),
    );
    assert!(
        code.contains("faber_tensor_f32 *p_b)"),
        "a mut tensor parameter is a pointer to the caller's handle:\n{code}"
    );
    let by_value = crate::test_support::program(
        "tensor_value_parameter.fab",
        &crate::test_support::inline(
            "fn take(tf32[2] b) → void {\n    print b[[0]]\n}\nmain {\n    mut tf32[2] g ← empty\n    take(g)\n}",
        ),
    );
    assert!(
        by_value.contains("faber_tensor_f32 p_b)"),
        "a by-value tensor parameter keeps the handle carrier:\n{by_value}"
    );
    let borrowed = crate::test_support::program(
        "tensor_ref_parameter.fab",
        &crate::test_support::inline(
            "fn take(ref tf32[2] b) → void {\n    print b[[0]]\n}\nmain {\n    mut tf32[2] g ← empty\n    take(ref g)\n}",
        ),
    );
    assert!(
        borrowed.contains("faber_tensor_f32 p_b)"),
        "a ref tensor reference keeps the handle carrier:\n{borrowed}"
    );
}

#[test]
fn a_whole_rebind_of_a_mut_tensor_parameter_reaches_the_caller() {
    let body = "fn twice(mut tf32[2] b) → void {\n    b ← b + b\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    mut tf32[2] g ← flat ↦ tensor<f32, [2]>\n    twice(mut g)\n    print g[[0]], g[[1]]\n}";
    assert_eq!(crate::test_support::run_c(body), "2.0 4.0\n");
}

#[test]
fn a_whole_rebind_of_a_mut_tensor_parameter_leaves_old_aliases_on_the_old_storage() {
    let body = "fn retag(mut tf32[2] b) → void {\n    b ← empty\n    b[[0]] ← 9.0\n    b[[1]] ← 9.0\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    mut tf32[2] g ← flat ↦ tensor<f32, [2]>\n    let tf32[2] alias ← g\n    retag(mut g)\n    print alias[[0]], alias[[1]]\n    print g[[0]], g[[1]]\n}";
    assert_eq!(crate::test_support::run_c(body), "1.0 2.0\n9.0 9.0\n");
}

#[test]
fn an_index_store_through_a_mut_tensor_parameter_reaches_the_caller() {
    let body = "fn bump(mut tf32[2] b) → void {\n    b[[0]] ← 5.0\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    mut tf32[2] g ← flat ↦ tensor<f32, [2]>\n    bump(mut g)\n    print g[[0]], g[[1]]\n}";
    assert_eq!(crate::test_support::run_c(body), "5.0 2.0\n");
}

#[test]
fn a_mut_tensor_parameter_forwarded_to_another_mut_parameter_keeps_its_pointer() {
    let body = "fn twice(mut tf32[2] b) → void {\n    b ← b + b\n}\nfn relay(mut tf32[2] b) → void {\n    twice(mut b)\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    mut tf32[2] g ← flat ↦ tensor<f32, [2]>\n    relay(mut g)\n    print g[[0]], g[[1]]\n}";
    assert_eq!(crate::test_support::run_c(body), "2.0 4.0\n");
}

#[test]
fn byte_decoded_genus_tensor_field_stores_write_back() {
    let body = "class Cell {\n    mut i16 n\n    let list<i8, size 4> values\n}\n\nfn bump(mut tensor<Cell, [2]> cs) → void {\n    for exclusive 2 let i {\n        cs[[i]].n ← 9 + i\n    }\n}\n\nmain {\n    let list<b8> raw ← [1, 0, 1, 2, 3, 4, 5, 0, 5, 6, 7, 8]\n    mut tensor<Cell, [2]> cells ← raw ↦ tensor<Cell, [2]> via le\n    print cells[[0]].n\n    bump(mut cells)\n    print cells[[0]].n\n    print cells[[1]].n\n    cells[[1]].n ↑\n    print cells[[1]].n\n    print cells[[1]].values[2]\n}";
    assert_eq!(crate::test_support::run_c(body), "1\n9\n10\n11\n7\n");
}

#[test]
fn a_genus_tensor_byte_length_mismatch_is_catchable() {
    let body = "class Cell {\n    mut i16 n\n    let list<i8, size 4> values\n}\nmain {\n    let list<b8> raw ← [1, 0, 1, 2, 3, 4, 5, 0, 5, 6, 7]\n    do {\n        let tensor<Cell, [2]> cells ← raw ↦ tensor<Cell, [2]> via le\n        print cells[[0]].n\n    } catch err {\n        print \"caught\"\n    }\n}";
    assert_eq!(crate::test_support::run_c(body), "caught\n");
}

#[test]
fn a_genus_tensor_decode_recovery_is_a_value_expression() {
    let body = "class Cell {\n    mut i16 n\n}\nfn fallback(tensor<Cell, [1]> value) → tensor<Cell, [1]> {\n    print \"fallback\"\n    return value\n}\nmain {\n    let list<b8> valid ← [1, 0]\n    let list<b8> backup_bytes ← [7, 0]\n    let tensor<Cell, [1]> backup ← backup_bytes ↦ tensor<Cell, [1]> via le\n    let tensor<Cell, [1]> preferred ← valid ↦ tensor<Cell, [1]> via le ⊥ fallback(backup)\n    print preferred[[0]].n\n    let list<b8> short ← [9]\n    let tensor<Cell, [1]> recovered ← short ↦ tensor<Cell, [1]> via le ⊥ fallback(backup)\n    print recovered[[0]].n\n}";
    assert_eq!(crate::test_support::run_c(body), "1\nfallback\n7\n");
}

#[test]
fn a_genus_tensor_with_non_fixed_fields_remains_refused() {
    let issue = rejected_construct(
        "genus_tensor_dynamic_field.fab",
        &crate::test_support::inline(
            "class Open {\n    let string label\n}\nmain {\n    let list<b8> raw ← [1]\n    let tensor<Open, [1]> cells ← raw ↦ tensor<Open, [1]> via le\n    print cells.length()\n}",
        ),
    );
    assert!(
        issue.contains("fixed-layout genus tensor field outside scalar storage"),
        "a pointer-valued field is not a wire field: {issue}"
    );
}

#[test]
fn modular_tensor_initializer_and_return_wrap_instead_of_trapping() {
    use radix_codegen_shared::Codegen;
    use radix_hir::HirStatementKind;
    use radix_module::codegen::Target;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    use radix_types::{NumericWidth, Type};

    let session = Session::new(
        Config::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let body = "main {\n    let tensor<u8, [2]> a ← [10, 20] ↦ tensor<u8, [2]>\n    let u8 w ← 250\n    let tensor<u8, [2]> shifted ← a + w\n}";
    let mut analyzed = analyze_source(
        &session,
        "tensor_modular_add.fab",
        &crate::test_support::inline(body),
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let modular = analyzed.types.intern(Type::ModularWord(NumericWidth::U8));
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let HirStatementKind::Local(local) = &mut statements[2].kind else {
        panic!("local")
    };
    let expr = local.init.as_mut().unwrap();
    let Type::Tensor(_, shape) = *analyzed.types.get(expr.ty.unwrap()) else {
        panic!("tensor")
    };
    let modular_tensor = analyzed.types.tensor_with_shape(modular, shape);
    expr.ty = Some(modular_tensor);
    if let radix_hir::HirExpressionKind::Conversion {
        source: inner,
        target,
        ..
    } = &mut expr.kind
    {
        inner.ty = Some(modular_tensor);
        *target = radix_hir::HirConversionTarget::Type(modular_tensor);
    }
    local.ty = Some(modular_tensor);

    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit")
        .code;
    assert!(code.contains("faber_add_wide("), "{code}");
    assert!(code.contains("faber_store_wrapping_u8("), "{code}");
    assert_eq!(run_c_code(&code), "");
}

#[test]
fn list_to_tensor_recovery_and_handler_do_not_trap() {
    let code = crate::test_support::emitted(
        "fn parse(list<f32> flat) → tensor<f32, [2, 2]> ⇥ string {\n    return flat ↦ tensor<f32, [2, 2]>\n}\nmain {\n    let list<f32> zeros4 ← [0.0, 0.0, 0.0, 0.0]\n    let list<f32> short ← [1.0, 2.0]\n    let tensor<f32, [2, 2]> zeros ← zeros4 ↦ tensor<f32, [2, 2]>\n    let tensor<f32, [2, 2]> recovered ← short ↦ tensor<f32, [2, 2]> ⊥ zeros\n    print recovered.flatten().length()\n    do {\n        let tensor<f32, [2, 2]> failed ← parse(short)\n        print failed.flatten().length()\n    }\n    catch err {\n        print \"caught\"\n    }\n}",
    );
    assert_eq!(run_c_code(&code), "4\ncaught\n");
}

#[test]
fn tensor_math_round_refuses_ambient_rounding_mode() {
    let result = crate::test_support::compile_c(
        "tensor_math_round_refusal.fab",
        &crate::test_support::inline(
            "main {\n    let tensor<f32, [2]> t ← [2.5, -0.5] ↦ tensor<f32, [2]>\n    let tensor<f32, [2]> r ← ⌊t⌉\n    print r.flatten()\n}",
        ),
    );
    assert!(
        result.output.is_none(),
        "shaped round must not emit nearbyint"
    );
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()),
        "expected shaped round refusal diagnostic, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn tensor_math_float_lifts_and_fresh_receiver() {
    let body = "main {\n    let tensor<f32, [2]> t ← [1.0, -1.0] ↦ tensor<f32, [2]>\n    print t.sqrt().flatten()\n    print t.abs().exp().flatten()\n    print t.cos().cos().flatten()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "[1.0, NaN]\n[2.7182817, 2.7182817]\n[0.85755324, 0.85755324]\n"
    );
}

#[test]
fn tensor_math_logarithms_and_tangent_leave_receiver_unchanged() {
    let body = "main {\n    let tensor<f32, [2]> t ← [1.0, 10.0] ↦ tensor<f32, [2]>\n    print t.ln().flatten()\n    print t.log10().flatten()\n    let tensor<f32, [2]> angle ← [0.0, 0.7853982] ↦ tensor<f32, [2]>\n    print angle.tan().flatten()\n    print t.flatten()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "[0.0, 2.3025851]\n[0.0, 1.0]\n[0.0, 1.0]\n[1.0, 10.0]\n"
    );
}

#[test]
fn tensor_math_binary64_and_release_flag() {
    let body = "main {\n    let tensor<f64, [2]> t ← [0.0, 1.0] ↦ tensor<f64, [2]>\n    print t.sin().flatten()\n    print t.abs().sqrt().flatten()\n}";
    let code = crate::test_support::program("tensor_math.fab", &crate::test_support::inline(body));
    assert!(
        code.contains("math_sqrt(faber_tensor_f64_math_fabs("),
        "{code}"
    );
    assert!(
        code.contains(", 0u), 1u)"),
        "fresh math receiver must be released: {code}"
    );
    assert_eq!(run_c_code(&code), "[0.0, 0.8414709848078965]\n[0.0, 1.0]\n");
}

#[test]
fn tensor_math_integer_abs_unsigned_result_and_minimum() {
    let body = "main {\n    let tensor<i32, [3]> t ← [-2147483648, 0, 5] ↦ tensor<i32, [3]>\n    print t.abs().flatten()\n    print t.abs().shape()\n    let tensor<u32, [2]> u ← [0, 4294967295] ↦ tensor<u32, [2]>\n    print u.abs().flatten()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "[2147483648, 0, 5]\n[3]\n[0, 4294967295]\n"
    );
}

#[test]
fn tensor_math_discarded_results_release_float_and_integer_carriers() {
    let body = "main {\n    let tensor<f64, [2]> t ← [0.0, 1.0] ↦ tensor<f64, [2]>\n    t.sin()\n    t.cos().sin()\n    let tensor<i32, [2]> i ← [-3, 5] ↦ tensor<i32, [2]>\n    i.abs()\n    print t.flatten()\n    print i.flatten()\n}";
    let code = crate::test_support::program(
        "tensor_math_discard.fab",
        &crate::test_support::inline(body),
    );
    assert_eq!(
        code.matches("faber_tensor_f64_release(&faber_discarded_math)")
            .count(),
        2,
        "{code}"
    );
    assert_eq!(
        code.matches("faber_tensor_u32_release(&faber_discarded_math)")
            .count(),
        1,
        "{code}"
    );
    assert!(
        code.contains("math_sin(faber_tensor_f64_math_cos(") && code.contains(", 0u), 1u)"),
        "{code}"
    );
    assert_eq!(run_c_code(&code), "[0.0, 1.0]\n[-3, 5]\n");
}

#[test]
fn tensor_math_reference_program_prints_its_corpus_stdout() {
    // The corpus/reference/method/tensor/math-functions.fab program, which is also
    // corpus/behavior/tensor/runner-runs-tensor-math-functions-fixture/main.fab, run
    // end to end on the C route: every lifted function, the i32 abs row, and shape.
    let source = r#"+++ toml
locale = "la"
+++ faber
incipit {
    sit lista<f32> squares ← [4.0, 9.0, 16.0, 1.0]
    sit tensor<f32, [2, 2]> grid ← squares ↦ tensor<f32, [2, 2]>
    nota grid.sqrt().flatten()
    sit lista<f32> signed ← [-1.0, 2.0, -3.0, 4.0]
    sit tensor<f32, [4]> mixed ← signed ↦ tensor<f32, [4]>
    nota mixed.abs().flatten()
    sit lista<f32> zeros ← [0.0, 0.0]
    sit tensor<f32, [2]> origin ← zeros ↦ tensor<f32, [2]>
    nota origin.exp().flatten()
    nota origin.sin().flatten()
    sit lista<f32> decades ← [100.0, 1000.0]
    sit tensor<f32, [2]> powers ← decades ↦ tensor<f32, [2]>
    nota powers.log10().flatten()
    sit lista<f32> units ← [1.0, 1.0]
    sit tensor<f32, [2]> ones ← units ↦ tensor<f32, [2]>
    nota ones.ln().flatten()
    nota origin.cos().flatten()
    sit lista<f32> edge ← [1.0, -1.0]
    sit tensor<f32, [2]> domain ← edge ↦ tensor<f32, [2]>
    nota domain.sqrt().flatten()
    sit lista<i32> counts ← [-3, 0, 5]
    sit tensor<i32, [3]> whole ← counts ↦ tensor<i32, [3]>
    nota whole.abs().flatten()
    nota whole.abs().shape()
}
"#;
    let code = crate::test_support::program("tensor_math_corpus.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[2.0, 3.0, 4.0, 1.0]\n[1.0, 2.0, 3.0, 4.0]\n[1.0, 1.0]\n[0.0, 0.0]\n[2.0, 3.0]\n[0.0, 0.0]\n[1.0, 1.0]\n[1.0, NaN]\n[3, 0, 5]\n[3]\n"
    );
}

#[test]
fn whole_tensor_float_sums_round_the_exact_f64_total_once() {
    // Naive binary32 accumulation loses the 1.0 between the two large cells;
    // the exact binary64 accumulator keeps it and rounds once at the store.
    let body = "main {\n    let tensor<f32, [3]> t ← [16777216.0, 1.0, -16777216.0] ↦ tensor<f32, [3]>\n    print t.sum()\n    let tensor<f64, [2]> u ← [1.5, 2.25] ↦ tensor<f64, [2]>\n    print u.sum()\n}";
    assert_eq!(crate::test_support::run_c(body), "1.0\n3.75\n");
}

#[test]
fn whole_tensor_integer_sums_accumulate_exactly_in_the_shared_window() {
    let body = "main {\n    let tensor<int, [2]> wide ← [4611686018427387903, 4611686018427387903] ↦ tensor<int, [2]>\n    print wide.sum()\n    let tensor<i8, [3]> narrow ← [100, 100, 56] ↦ tensor<i8, [3]>\n    print narrow.sum()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "9223372036854775806\n256\n"
    );
}

#[test]
fn whole_tensor_integer_sum_overflow_traps_at_the_store() {
    // The exact window holds the total during the fold, as the list sums do;
    // the destination's integer store applies the trapping policy.
    let stderr = run_c_failure(
        "main {\n    let tensor<int, [2]> t ← [9223372036854775807, 1] ↦ tensor<int, [2]>\n    let int total ← t.sum()\n    print total\n}",
    );
    assert!(stderr.contains("does not fit in `i64`"), "{stderr}");
}

#[test]
fn whole_tensor_mean_divides_binary64_cells_and_yields_nan_when_empty() {
    let body = "main {\n    let tensor<f32, [4]> t ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>\n    print t.mean()\n    let tensor<int, [4]> i ← [1, 2, 3, 4] ↦ tensor<int, [4]>\n    print i.mean()\n    let tensor<f32, [0]> none ← empty\n    print none.mean()\n}";
    assert_eq!(crate::test_support::run_c(body), "2.5\n2.5\nNaN\n");
}

#[test]
fn whole_tensor_integer_extrema_are_exact() {
    let body = "fn add(int n) → int { return n + 1 }\nfn peak(tensor<int, [2]> t) → int { return t.max() }\nmain {\n    let tensor<int, [2]> t ← [9007199254740992, 9007199254740993] ↦ tensor<int, [2]>\n    let int hi ← peak(t)\n    let int lo ← t.min()\n    print add(hi)\n    print lo\n    let tensor<u64, [2]> u ← [9007199254740992, 9007199254740993] ↦ tensor<u64, [2]>\n    let u64 uh ← u.max()\n    let u64 ul ← u.min()\n    print uh\n    print ul\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "9007199254740994\n9007199254740992\n9007199254740993\n9007199254740992\n"
    );
}

#[test]
fn whole_tensor_integer_extrema_widen_sized_cells_to_the_value_carrier() {
    // Widen the native helper return for direct printing and arithmetic under
    // strict format checking, including the exact u64 carrier.
    let body = "main {\n    let tensor<i8, [2]> t ← [-128, 7] ↦ tensor<i8, [2]>\n    let tensor<u8, [2]> b ← [200, 2] ↦ tensor<u8, [2]>\n    let tensor<u32, [2]> w ← [4000000000, 2] ↦ tensor<u32, [2]>\n    let list<u64> cells ← [9223372036854775808, 9223372036854775809]\n    let tensor<u64, [2]> q ← cells ↦ tensor<u64, [2]>\n    print t.max()\n    print t.min()\n    print b.max()\n    print b.min()\n    print w.max()\n    print w.min()\n    print q.max()\n    print q.min()\n    print t.max() + 1\n    print b.min() - 3\n}";
    let code = crate::test_support::emitted(body);
    assert!(code.contains("((int64_t)faber_tensor_i8_max("), "{code}");
    assert!(
        code.contains("((faber_i128)faber_tensor_u64_max("),
        "{code}"
    );
    let run = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(
        run.status.success(),
        "strict C build failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8(run.stdout).expect("stdout is UTF-8"),
        "7\n-128\n200\n2\n4000000000\n2\n9223372036854775809\n9223372036854775808\n8\n-1\n"
    );
}

#[test]
fn temporary_tensor_mean_retains_its_length() {
    let body = "main {\n    let tensor<f32, [2]> t ← [-2.0, 4.0] ↦ tensor<f32, [2]>\n    print t.abs().mean()\n}";
    assert_eq!(crate::test_support::run_c(body), "3.0\n");
}

#[test]
fn integer_tensor_norm_saturates_at_i64_max() {
    let body = "main {\n    let tensor<int, [1]> t ← [9223372036854775807] ↦ tensor<int, [1]>\n    print t.norm()\n}";
    assert_eq!(crate::test_support::run_c(body), "9223372036854775807\n");
}

#[test]
fn unsigned_tensor_norm_saturates_at_u64_max() {
    let body = "main {\n    let list<u64> xs ← [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807]\n    let tensor<u64, [4]> t ← xs ↦ tensor<u64, [4]>\n    print t.norm()\n}";
    assert_eq!(crate::test_support::run_c(body), "18446744073709551615\n");
}

#[test]
fn vector_length_evaluates_effectful_receiver_once() {
    let body = "fn make() → vector<f32, size 2> {\n    print \"made\"\n    return [3.0, 4.0] ↦ vector<f32, size 2>\n}\nmain {\n    print make().length()\n    print make().norm()\n}";
    assert_eq!(crate::test_support::run_c(body), "made\n2\nmade\n5.0\n");
}

#[test]
fn whole_tensor_norm_squares_into_binary64_and_rounds_to_the_element() {
    let body = "main {\n    let tensor<f32, [4]> t ← [3.0, 4.0, 0.0, 0.0] ↦ tensor<f32, [4]>\n    print t.norm()\n    let tensor<f64, [2, 3]> grid ← [[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]] ↦ tensor<f64, [2, 3]>\n    print grid.norm()\n    let tensor<int, [2]> i ← [3, 4] ↦ tensor<int, [2]>\n    print i.norm()\n}";
    assert_eq!(crate::test_support::run_c(body), "5.0\n5.0\n5\n");
}

#[test]
fn whole_tensor_float_sums_use_the_list_accumulator_and_empty_identity() {
    let body = "main {\n    let tensor<f32, [2]> single ← [16777216.0, 1.0] ↦ tensor<f32, [2]>\n    let tensor<f64, [3]> double ← [10000000000000000.0, 1.0, -10000000000000000.0] ↦ tensor<f64, [3]>\n    let tensor<f64, [0]> none ← empty\n    print single.sum()\n    print double.sum()\n    print none.sum()\n}";
    assert_eq!(crate::test_support::run_c(body), "16777217.0\n1.0\n0.0\n");
}

#[test]
fn vector_norm_and_length_read_the_fixed_lanes() {
    let body = "main {\n    let vf32[4] v ← [3.0, 4.0, 0.0, 0.0] ↦ vector<f32, size 4>\n    print v.length()\n    print v.norm()\n    let vector<int, size 2> i ← [3, 4] ↦ vector<int, size 2>\n    print i.norm()\n}";
    assert_eq!(crate::test_support::run_c(body), "4\n5.0\n5\n");
}

#[test]
fn vector_methods_outside_norm_and_length_keep_their_refusal() {
    // `normalize` is not part of the admitted vector subset; the checker's
    // arity gate handles a wrong-arity norm before the C leaf is reached.
    let issue = rejected_construct(
        "vector_normalize.fab",
        "main {\n    let vf32[2] v ← [3.0, 4.0] ↦ vector<f32, size 2>\n    print v.normalize()\n}",
    );
    assert!(
        issue.contains("vector method outside the C carrier subset"),
        "{issue}"
    );
}

#[test]
fn tensor_flatten_and_materialize_gather_logical_cells() {
    let body = "main {
    let tf32[2] value ← [2.0, 7.0] ↦ tf32[2]
    print value.materialize().flatten()
    print value.reshape([1, 2]).materialize().flatten()
}";
    let code = crate::test_support::emitted(body);
    assert!(code.contains("faber_tensor_f32_copy("), "{code}");
    assert!(code.contains("faber_tensor_f32_flat_at("), "{code}");
    assert_eq!(run_c_code(&code), "[2.0, 7.0]\n[2.0, 7.0]\n");
}

#[test]
fn tensor_materialize_copies_and_keeps_source_independent() {
    let body = "main {
    mut tf32[2] value ← empty
    value.fill(2.0)
    let tf32[2] copied ← value.materialize()
    value.fill(7.0)
    print copied.flatten()
    print value.flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "[2.0, 2.0]\n[7.0, 7.0]\n");
}

#[test]
fn tensor_materialize_temporary_and_dropped_result() {
    let body = "main {
    mut tf32[2] value ← empty
    value.fill(3.0)
    value.materialize()
    print value.materialize().materialize().flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "[3.0, 3.0]\n");
}

#[test]
fn whole_tensor_binderless_float_extrema() {
    let body = "fn peak_or<size N>(tensor<f32, [N]> xs) → f32 {\n    return reduce via max from xs coalesce (-7.0)\n}\nfn low_or<size N>(tensor<f32, [N]> xs) → f32 {\n    return reduce via min from xs coalesce 9.0\n}\nmain {\n    let tensor<f32, [3]> values ← [1.0, 4.0, -2.0] ↦ tensor<f32, [3]>\n    let tensor<f32, [0]> none ← empty\n    print peak_or(values)\n    print low_or(values)\n    print peak_or(none)\n    print low_or(none)\n}";
    assert_eq!(crate::test_support::run_c(body), "4.0\n-2.0\n-7.0\n9.0\n");
}

#[test]
fn tensor_arg_extrema_read_logical_cells() {
    let code = crate::test_support::emitted(
        "main {\n    let tensor<f32, [3]> xs ← [2.0, -4.0, 7.0] ↦ tensor<f32, [3]>\n    print reduce via argmax from xs\n    print reduce via argmin from xs\n}",
    );
    assert!(
        code.matches("faber_tensor_f32_flat_at(").count() >= 2,
        "{code}"
    );
    assert_eq!(run_c_code(&code), "2\n1\n");
}

#[test]
fn tensor_arg_extrema_accept_rank_one_body_and_coordinate() {
    let source = "main {\n let tensor<f32, [4]> xs ← [3.0, 1.0, 3.0, 2.0] ↦ tensor<f32, [4]>\n print reduce via argmax from xs at [i] let x { return 0.0 - x }\n print reduce via argmin from xs at [i] let x { return x + (i ↦ f32) }\n let tensor<f64, [3]> ys ← [NaN, 2.0, 2.0] ↦ tensor<f64, [3]>\n print reduce via argmax from ys at [i] let y { return y }\n let tensor<f64, [2]> nans ← [NaN, NaN] ↦ tensor<f64, [2]>\n print reduce via argmin from nans at [i] let y { return y }\n let tensor<f32, [0]> empty ← empty\n print reduce via argmax from empty at [i]\n}";
    let code = crate::test_support::program("arg-body.fab", &crate::test_support::inline(source));
    let output = crate::test_support::run_c_output_with(
        &code,
        &["-Wall", "-Werror", "-Wno-unused-const-variable"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"1\n1\n1\n0\nnone\n");
}

#[test]
fn tensor_arg_extrema_evaluate_source_once_and_each_term() {
    let source = "fn values() → tf32[3] { print 42\n return [3.0, 1.0, 2.0] ↦ tensor<f32, [3]> }\nmain { print reduce via argmax from values() at [i] let x { return x } }";
    assert_eq!(crate::test_support::run_c(source), "42\n0\n");
    let fault = "main { let tf32[3] xs ← [3.0, 1.0, 2.0] ↦ tensor<f32, [3]>\n print reduce via argmax from xs at [i] let x { return x + ((1 / (i - 2)) ↦ f32) } }";
    assert!(crate::test_support::run_c_failure(fault).contains("integer division failed"));
}

#[test]
fn tensor_arg_extrema_refuse_statement_bodies() {
    let source = "main { let tf32[2] xs ← [1.0, 2.0] ↦ tensor<f32, [2]>\n print reduce via argmax from xs at [i] let x { let f32 y ← x + 1.0\n return y } }";
    assert_eq!(
        crate::test_support::rejected(source),
        "tensor arg-extremum outside the flat C subset"
    );
    let filtered = "main { let tf32[2] xs ← [1.0, 2.0] ↦ tensor<f32, [2]>\n print reduce via argmax from xs let x if x ≻ 0.0 { return x } }";
    assert_eq!(
        crate::test_support::rejected(filtered),
        "filtered reduction"
    );
    let mutable = "main { let tf32[2] xs ← [1.0, 2.0] ↦ tensor<f32, [2]>\n print reduce via argmax from xs mut x { return x } }";
    assert_eq!(
        crate::test_support::rejected(mutable),
        "tensor arg-extremum outside the flat C subset"
    );
}

#[test]
fn tensor_arg_extrema_walk_only_the_logical_slice() {
    let source = "main {\n let tf32[4] xs ← [2.0, 100.0, 3.0, 200.0] ↦ tensor<f32, [4]>\n let tf32[2] view ← xs.slice(0, 4, 2)\n print reduce via argmax from view\n print reduce via argmin from view at [i] let x { return x + (i ↦ f32) }\n}";
    assert_eq!(crate::test_support::run_c(source), "1\n0\n");
}

#[test]
fn whole_tensor_binderless_f32_extrema_keep_scalar_format() {
    let body = "main {\n    let tensor<f32, [2]> values ← [0.1, 0.2] ↦ tensor<f32, [2]>\n    print reduce via max from values\n    print reduce via min from values\n    let tensor<f64, [2]> doubles ← [0.1, 0.2] ↦ tensor<f64, [2]>\n    print reduce via max from doubles\n}";
    assert_eq!(crate::test_support::run_c(body), "0.2\n0.1\n0.2\n");
}

#[test]
fn whole_tensor_binderless_extrema_nan_and_receiver_effects() {
    let body = "fn values() → tensor<f64, [3]> {\n    print 42\n    let f64 nan ← 0.0 / 0.0\n    return [nan, 3.0, -2.0] ↦ tensor<f64, [3]>\n}\nmain {\n    print reduce via max from values()\n    print reduce via min from values()\n}";
    assert_eq!(crate::test_support::run_c(body), "42\n3.0\n42\n-2.0\n");
}

#[test]
fn whole_tensor_binderless_extrema_with_coordinates() {
    let body = "main {\n    let tensor<f32, [3]> values ← [1.0, 4.0, 2.0] ↦ tensor<f32, [3]>\n    print reduce via max from values at [i]\n    print reduce via min from values at [i]\n}";
    assert_eq!(crate::test_support::run_c(body), "4.0\n1.0\n");
}

#[test]
fn whole_tensor_binderless_extrema_refuse_filters() {
    let body = "main {\n    let tensor<f32, [3]> values ← [1.0, 4.0, 2.0] ↦ tensor<f32, [3]>\n    print reduce via max from values at [i] let x if x ≻ 1.0 { return x } coalesce 0.0\n}";
    let issue = rejected_construct("filtered_extrema.fab", body);
    assert!(issue.contains("filtered reduction"), "{issue}");
}

#[test]
fn whole_tensor_binderless_integer_extrema_remain_named_refusals() {
    for method in ["max", "min"] {
        let body = format!(
            "main {{\n    let tensor<int, [2]> values ← [1, 2] ↦ tensor<int, [2]>\n    print reduce via {method} from values\n}}"
        );
        let issue = rejected_construct("integer_reduction.fab", &body);
        assert!(
            issue.contains("whole-tensor extrema outside the float element families"),
            "{issue}"
        );
    }
}

#[test]
fn whole_tensor_method_extrema_values_and_effects() {
    let body = "fn values() → tensor<f64, [3]> {\n    print 42\n    let f64 nan ← 0.0 / 0.0\n    return [nan, 3.0, -2.0] ↦ tensor<f64, [3]>\n}\nmain {\n    let tensor<f32, [2]> t ← [0.1, 0.2] ↦ tensor<f32, [2]>\n    print t.max()\n    print t.min()\n    print values().max()\n    print values().min()\n    let f64 nan ← 0.0 / 0.0\n    let tensor<f64, [2]> n ← [nan, nan] ↦ tensor<f64, [2]>\n    print n.max()\n    print n.min()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "0.2\n0.1\n42\n3.0\n42\n-2.0\nNaN\nNaN\n"
    );
}

#[test]
fn whole_tensor_method_extrema_skip_nan_in_every_position() {
    let body = "main {\n    let f32 nan ← 0.0 / 0.0\n    let tensor<f32, [3]> first ← [nan, 3.0, -2.0] ↦ tensor<f32, [3]>\n    let tensor<f32, [3]> middle ← [3.0, nan, -2.0] ↦ tensor<f32, [3]>\n    let tensor<f32, [3]> last ← [3.0, -2.0, nan] ↦ tensor<f32, [3]>\n    print first.max()\n    print first.min()\n    print middle.max()\n    print middle.min()\n    print last.max()\n    print last.min()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "3.0\n-2.0\n3.0\n-2.0\n3.0\n-2.0\n"
    );
}

#[test]
fn whole_tensor_method_extrema_empty_are_optional() {
    let body = "main {\n    let tensor<f32, [0]> f ← empty\n    let tensor<int, [0]> i ← empty\n    let tensor<u64, [0]> u ← empty\n    print f.max()\n    print f.min()\n    print i.max()\n    print i.min()\n    print u.max()\n    print u.min()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "none\nnone\nnone\nnone\nnone\nnone\n"
    );
}

#[test]
fn whole_tensor_method_extrema_dynamic_are_optional() {
    let body = "fn peak<size N>(tensor<int, [N]> xs) → int { return xs.max() coalesce -7 }\nfn low<size N>(tensor<int, [N]> xs) → int { return xs.min() coalesce 9 }\nmain {\n    let tensor<int, [2]> t ← [9007199254740992, 9007199254740993] ↦ tensor<int, [2]>\n    let tensor<int, [0]> e ← empty\n    print peak(t)\n    print low(t)\n    print peak(e)\n    print low(e)\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "9007199254740993\n9007199254740992\n-7\n9\n"
    );
}

#[test]
fn whole_tensor_sized_extrema_dynamic_keep_the_payload_type() {
    let body = "fn high<size N>(tensor<u64, [N]> xs) → u64 { return xs.max() coalesce 1 }\nfn low<size N>(tensor<u64, [N]> xs) → u64 { return xs.min() coalesce 2 }\nmain {\n    let list<u64> values ← [9223372036854775808, 9223372036854775809]\n    let tensor<u64, [2]> t ← values ↦ tensor<u64, [2]>\n    let tensor<u64, [0]> e ← empty\n    print high(t)\n    print low(t)\n    print high(e)\n    print low(e)\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "9223372036854775809\n9223372036854775808\n1\n2\n"
    );
}

#[test]
fn whole_tensor_float_extrema_dynamic_preserve_optional_f32() {
    let body = "fn peak<size N>(tensor<f32, [N]> xs) → f32 { return xs.max() coalesce -7.0 }\nfn low<size N>(tensor<f32, [N]> xs) → f32 { return xs.min() coalesce 9.0 }\nmain {\n    let tensor<f32, [2]> t ← [0.1, 0.2] ↦ tensor<f32, [2]>\n    let tensor<f32, [0]> e ← empty\n    print peak(t)\n    print low(t)\n    print peak(e)\n    print low(e)\n}";
    assert_eq!(crate::test_support::run_c(body), "0.2\n0.1\n-7.0\n9.0\n");
}

#[test]
fn whole_tensor_integer_extrema_preserve_temporary_effects_and_signed_cells() {
    let body = "fn make() → tensor<i8, [2]> {\n    print 42\n    return [-128, -1] ↦ tensor<i8, [2]>\n}\nfn peak<size N>(tensor<i8, [N]> xs) → i8 ∪ none { return xs.max() }\nfn low<size N>(tensor<i8, [N]> xs) → i8 ∪ none { return xs.min() }\nmain {\n    let tensor<i8, [0]> empty_value ← empty\n    print make().max()\n    print make().min()\n    print peak(make())\n    print low(make())\n    print peak(empty_value)\n    print low(empty_value)\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "42\n-1\n42\n-128\n42\n-1\n42\n-128\nnone\nnone\n"
    );
}

#[test]
fn whole_tensor_sized_optional_binding_checks_its_payload() {
    let body =
        "fn source() → int { return 128 }\nmain {\n    let i8 ∪ none x ← source()\n    print x\n}";
    let stderr = run_c_failure(body);
    assert!(stderr.contains("does not fit in `i8`"), "{stderr}");
}

#[test]
fn whole_tensor_modular_extrema_compare_stored_cells() {
    let body = "fn high<size N>(tensor<wrapping<u8>, [N]> xs) → wrapping<u8> ∪ none { return xs.max() }\nfn low<size N>(tensor<wrapping<u8>, [N]> xs) → wrapping<u8> ∪ none { return xs.min() }\nmain {\n    let list<wrapping<u8>> values ← [255, 2]\n    let tensor<wrapping<u8>, [2]> xs ← values ↦ tensor<wrapping<u8>, [2]>\n    let tensor<wrapping<u8>, [0]> e ← empty\n    print xs.max()\n    print xs.min()\n    print high(xs)\n    print low(xs)\n    print high(e)\n    print low(e)\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "255\n2\n255\n2\nnone\nnone\n"
    );
}

#[test]
fn whole_tensor_integer_extrema_read_only_logical_view_cells() {
    let body = "main {\n    let tensor<int, [4]> source ← [9007199254740992, 99, 9007199254740993, 100] ↦ tensor<int, [4]>\n    let tensor<int, [2]> view ← source.slice(0, 4, 2)\n    print view.max()\n    print view.min()\n}";
    assert_eq!(
        crate::test_support::run_c(body),
        "9007199254740993\n9007199254740992\n"
    );
}

#[test]
fn matrix_length_evaluates_receiver_once() {
    let body = "fn make() → matrix<f32, [2, 2]> {\n    print 42\n    return [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f32, [2, 2]>\n}\nmain {\n    print make().length()\n}";
    assert_eq!(crate::test_support::run_c(body), "42\n4\n");
}

#[test]
fn matrix_length_uses_both_dimensions() {
    let body = "main {\n    let matrix<f32, [2, 3]> m ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ matrix<f32, [2, 3]>\n    print m.length()\n}";
    assert_eq!(crate::test_support::run_c(body), "6\n");
}

#[test]
fn tensor_materialized_reshape_copies_and_checks_count() {
    let body = "main {
    mut tf32[2, 2] value ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
    let list<int> dims ← [4]
    let tf32[4] copied ← value.reshape(dims).materialize()
    value.fill(7.0)
    print copied.flatten()
    print copied.shape()
}";
    assert_eq!(
        crate::test_support::run_c(body),
        "[1.0, 2.0, 3.0, 4.0]\n[4]\n"
    );
    let body = "main {
    let tf32[2] value ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let list<int> dims ← [3]
    let tf32[3] copied ← value.reshape(dims).materialize()
    print copied.flatten()
}";
    assert!(run_c_failure(body).contains(radix_runtime_contract::tensor::ERR_FORMA_ELEMENT_COUNT));
}

#[test]
fn tensor_materialized_reshape_handles_empty_and_temporaries() {
    let body = "main {
    let tf32[2, 2] value ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
    let list<int> dims ← [4]
    value.transpose().reshape(dims).materialize()
    print value.transpose().reshape(dims).materialize().flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "[1.0, 3.0, 2.0, 4.0]\n");
    let body = "main {
    let tf32[0, 2] value ← empty
    let list<int> dims ← [0]
    let tf32[0] copied ← value.reshape(dims).materialize()
    print copied.flatten()
    print copied.shape()
}";
    assert_eq!(crate::test_support::run_c(body), "[]\n[0]\n");
}

#[test]
fn tensor_materialized_reshape_evaluates_source_once_and_checks_dropped_result() {
    let body = "fn make() → tf32[2] {
    print 42
    return [1.0, 2.0] ↦ tensor<f32, [2]>
}
main {
    let list<int> dims ← [2]
    let tf32[2] copy ← make().reshape(dims).materialize()
    print copy.flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "42\n[1.0, 2.0]\n");
    let body = "main {
    let tf32[2] value ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let list<int> dims ← [3]
    value.reshape(dims).materialize()
}";
    assert!(run_c_failure(body).contains(radix_runtime_contract::tensor::ERR_FORMA_ELEMENT_COUNT));
}

#[test]
fn integer_tensor_comparisons_lift_scalar_orders_and_mixed_widths() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit tensor<u8, [2]> a ← [1, 3] ↦ tensor<u8, [2]>\n    sit tensor<i16, [2]> b ← [2, 3] ↦ tensor<i16, [2]>\n    sit tensor<bivalens, [2]> c ← a ≺ b\n    sit tensor<bivalens, [2]> d ← 2 ≻ a\n    sit tensor<bivalens, [2]> e ← a ≅ b\n    sit tensor<bivalens, [2]> f ← a ≇ b\n    nota c.flatten()\n    nota d.flatten()\n    nota e.flatten()\n    nota f.flatten()\n}\n";
    let code = crate::test_support::program("tensor_int_compare.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[verum, falsum]\n[verum, falsum]\n[falsum, verum]\n[verum, falsum]\n"
    );
}

#[test]
fn float_tensor_comparisons_produce_boolean_tensor() {
    let source = include_str!(
        "../../../corpus/behavior/tensor-lift/comparisons-produce-a-boolean-tensor/main.fab"
    );
    let code = crate::test_support::program("tensor_float_compare.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[falsum, falsum, verum, verum]\n[verum, verum, falsum, falsum]\n[verum, verum, falsum, falsum]\n[falsum, falsum, verum, verum]\n[verum, verum, verum, verum]\n[falsum, falsum, falsum, falsum]\n[verum, verum, verum, verum]\n[falsum, verum, falsum, falsum]\n"
    );
}

#[test]
fn float_tensor_comparisons_nan_and_scalar_first() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    sit f32 zero ← 0.0\n    sit f32 nan ← zero ÷ zero\n    sit tensor<f32, [2]> n ← [nan, 1.0] ↦ tensor<f32, [2]>\n    sit tensor<bivalens, [2]> lt ← n ≺ n\n    sit tensor<bivalens, [2]> eq ← n ≅ n\n    sit tensor<bivalens, [2]> ne ← n ≇ n\n    sit tensor<bivalens, [2]> scalar ← 2.0 ≻ n\n    nota lt.flatten()\n    nota eq.flatten()\n    nota ne.flatten()\n    nota scalar.flatten()\n}\n";
    let code = crate::test_support::program("tensor_float_nan.fab", source);
    assert_eq!(
        run_c_code(&code),
        "[falsum, falsum]\n[falsum, verum]\n[verum, falsum]\n[falsum, verum]\n"
    );
}

#[test]
fn tensor_runtime_view_storage_shares_strided_cells_and_retains_owner() {
    let code = r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {
    int64_t shape[] = {4, 2}, values[] = {0, 1, 2, 3, 4, 5, 6, 7};
    int64_t view_shape[] = {2, 2};
    size_t strides[] = {4, 1};
    faber_tensor_i64 source = faber_tensor_i64_from(8, values, 2, shape);
    faber_tensor_i64 view = faber_tensor_i64_view_from(source, 2, view_shape, strides, 2);
    faber_tensor_i64 nested = faber_tensor_i64_view_from(view, 2, view_shape, strides, 2);
    int64_t at[] = {1, 0}, source_at[] = {1, 0}, source_tail[] = {3, 0};
    faber_tensor_i64_set(source, 2, source_at, 11);
    faber_tensor_i64_set(nested, 2, at, 42);
    printf("%" PRId64 " %" PRId64 "\n", faber_tensor_i64_flat_at(nested, 0),
        faber_tensor_i64_at(source, 2, source_tail));
    faber_tensor_i64_release(&source);
    faber_tensor_i64_release(&view);
    faber_tensor_i64 copy = faber_tensor_i64_copy(nested);
    printf("%" PRId64 " %" PRId64 " %" PRId64 "\n",
        faber_tensor_i64_flat_at(nested, 0), faber_tensor_i64_flat_at(nested, 2),
        faber_tensor_i64_flat_at(copy, 2));
    faber_tensor_i64_release(&nested);
    printf("%" PRId64 "\n", faber_tensor_i64_flat_at(copy, 3));
    faber_tensor_i64_release(&copy);
    return 0;
}
"#;
    assert_eq!(run_c_code(code), "11 42\n11 42 42\n7\n");
}

#[test]
fn tensor_runtime_view_rejects_out_of_bounds_and_overflowing_layouts() {
    for stride in ["2", "SIZE_MAX"] {
        let code = format!(
            r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {{
    int64_t shape[] = {{2}}, values[] = {{1, 2}};
    size_t strides[] = {{{stride}}};
    faber_tensor_i64 source = faber_tensor_i64_from(2, values, 1, shape);
    (void)faber_tensor_i64_view_from(source, 1, shape, strides, 1);
    return 0;
}}
"#
        );
        let output = crate::test_support::run_c_output(&code);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("tensor view invalid layout"));
    }
}

#[test]
fn tensor_runtime_empty_view_can_outlive_its_owner_handle() {
    let code = r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {
    int64_t shape[] = {0, 3};
    size_t strides[] = {3, 1};
    faber_tensor_i64 source = faber_tensor_i64_empty_shape(2, shape);
    faber_tensor_i64 view = faber_tensor_i64_view_from(source, 2, shape, strides, 0);
    faber_tensor_i64_release(&source);
    faber_tensor_i64 copy = faber_tensor_i64_copy(view);
    printf("%" PRId64 "\n", faber_tensor_i64_length(copy));
    faber_tensor_i64_release(&view);
    faber_tensor_i64_release(&copy);
    return 0;
}
"#;
    assert_eq!(run_c_code(code), "0\n");
}

#[test]
fn tensor_runtime_data_requires_contiguous_view_and_honors_offset() {
    for (stride, expected) in [(1, true), (2, false)] {
        let code = format!(
            r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {{
    int64_t shape[] = {{4}}, values[] = {{0, 1, 2, 3}}, subshape[] = {{2}};
    size_t strides[] = {{{stride}}};
    faber_tensor_i64 source = faber_tensor_i64_from(4, values, 1, shape);
    faber_tensor_i64 view = faber_tensor_i64_view_from(source, 1, subshape, strides, 1);
    printf("%" PRId64 "\n", faber_tensor_i64_data(view)[0]);
    faber_tensor_i64_release(&view);
    faber_tensor_i64_release(&source);
    return 0;
}}
"#
        );
        let output = crate::test_support::run_c_output(&code);
        assert_eq!(output.status.success(), expected);
        if expected {
            assert_eq!(output.stdout, b"1\n");
        } else {
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("tensor data requires contiguous storage")
            );
        }
    }
}

#[test]
fn tensor_runtime_slice_view_shares_strided_rows_and_empty_offset() {
    let code = r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {
    int64_t shape[] = {4, 2}, values[] = {0, 1, 2, 3, 4, 5, 6, 7};
    faber_tensor_i64 source = faber_tensor_i64_from(8, values, 2, shape);
    faber_tensor_i64 view = faber_tensor_i64_slice_view(source, 1, 4, 2);
    faber_tensor_i64 empty = faber_tensor_i64_slice_view(view, 2, 2, 1);
    int64_t index[] = {1, 0};
    faber_tensor_i64_set(view, 2, index, 42);
    printf("%" PRId64 " %" PRId64 " %" PRId64 "\n",
        faber_tensor_i64_flat_at(view, 0), faber_tensor_i64_flat_at(source, 6),
        faber_tensor_i64_length(empty));
    faber_tensor_i64_release(&source);
    faber_tensor_i64_release(&view);
    faber_tensor_i64_release(&empty);
    return 0;
}
"#;
    assert_eq!(run_c_code(code), "2 42 0\n");
}

#[test]
fn tensor_runtime_slice_view_rejects_zero_step_and_bad_bounds() {
    for (start, end, step, message) in [
        (0, 1, 0, "tensor slice step must be positive"),
        (0, 3, 1, "tensor slice invalid bounds"),
    ] {
        let code = format!(
            r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {{
    int64_t shape[] = {{2}}, values[] = {{1, 2}};
    faber_tensor_i64 source = faber_tensor_i64_from(2, values, 1, shape);
    (void)faber_tensor_i64_slice_view(source, {start}, {end}, {step});
    return 0;
}}
"#
        );
        let output = crate::test_support::run_c_output(&code);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(message));
    }
}

#[test]
fn tensor_runtime_reshape_view_preserves_aliases_and_strides() {
    let code = r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {
    int64_t shape[] = {4}, values[] = {0, 1, 2, 3}, two[] = {2}, matrix[] = {2, 1};
    faber_tensor_i64 source = faber_tensor_i64_from(4, values, 1, shape);
    faber_tensor_i64 slice = faber_tensor_i64_slice_view(source, 0, 4, 2);
    faber_tensor_i64 same = faber_tensor_i64_reshape_view(slice, 1, two);
    int64_t index[] = {1};
    faber_tensor_i64_set(same, 1, index, 9);
    faber_tensor_i64 contiguous = faber_tensor_i64_slice_view(source, 1, 3, 1);
    faber_tensor_i64 reshaped = faber_tensor_i64_reshape_view(contiguous, 2, matrix);
    faber_tensor_i64_release(&source);
    printf("%" PRId64 " %" PRId64 " %" PRId64 "\n", faber_tensor_i64_flat_at(same, 1),
        faber_tensor_i64_flat_at(reshaped, 0), faber_tensor_i64_flat_at(reshaped, 1));
    faber_tensor_i64_release(&same); faber_tensor_i64_release(&slice);
    faber_tensor_i64_release(&contiguous); faber_tensor_i64_release(&reshaped);
    return 0;
}
"#;
    assert_eq!(run_c_code(code), "9 1 9\n");
}

#[test]
fn tensor_runtime_reshape_view_rejects_noncontiguous_changed_shape() {
    let code = r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {
    int64_t shape[] = {4}, values[] = {0, 1, 2, 3}, target[] = {2, 1};
    faber_tensor_i64 source = faber_tensor_i64_from(4, values, 1, shape);
    faber_tensor_i64 slice = faber_tensor_i64_slice_view(source, 0, 4, 2);
    (void)faber_tensor_i64_reshape_view(slice, 2, target);
    return 0;
}
"#;
    let output = crate::test_support::run_c_output(code);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("tensor reshape requires a layout-preserving view")
    );
}

#[test]
fn tensor_reshape_view_aliases_in_both_directions() {
    let body = "main {
    mut tf32[2] value ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tf32[1, 2] view ← value.reshape([1, 2])
    value.fill(7.0)
    print view.materialize().flatten()
    view.fill(9.0)
    print value.flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "[7.0, 7.0]\n[9.0, 9.0]\n");
    let body = "main {
    let tf32[2] value ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tf32[3] view ← value.view<tensor<f32, [3]>>()
    print view.flatten()
}";
    // A constant-size type-directed view whose element count differs from the
    // receiver's is a static refusal: analysis rejects it with E1077 before any
    // C emission, so nothing executes and no runtime fault is reachable here.
    // Dynamic extents keep the runtime count check (see the materialized-reshape
    // tests above).
    let result = compile_c(
        "tensor_reshape_view_static_count.fab",
        &crate::test_support::inline(&body),
    );
    assert!(
        result.output.is_none(),
        "a static element-count mismatch must not emit a program"
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == Some("E1077")
                && diagnostic.diagnostic_id == Some(DiagnosticId::TensorFormataElementCountMismatch)
        }),
        "expected the E1077 element-count refusal, got {:?}",
        result.diagnostics
    );
}

#[test]
fn tensor_formata_reshape_view_aliases_source() {
    let body = "main {
    mut tf32[2] value ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tf32[1, 2] view ← value.view<tensor<f32, [1, 2]>>()
    value.fill(7.0)
    print view.materialize().flatten()
    view.fill(9.0)
    print value.flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "[7.0, 7.0]\n[9.0, 9.0]\n");
}

#[test]
fn tensor_slice_view_aliases_and_materializes() {
    let body = "main {
    mut tf32[4] value ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tf32[2] view ← value.slice(0, 4, 2)
    print view.materialize().flatten()
    value.fill(7.0)
    print view.flatten()
    view.fill(9.0)
    print value.flatten()
}";
    assert_eq!(
        crate::test_support::run_c(body),
        "[1.0, 3.0]\n[7.0, 7.0]\n[9.0, 7.0, 9.0, 7.0]\n"
    );
}

#[test]
fn tensor_slice_views_get_and_reshape_layout() {
    let body = "main {
    let tf32[4] value ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tf32[2] view ← value.slice(0, 4, 2)
    print view.get([1])
    print view.reshape([2]).materialize().flatten()
    let tf32[2] mapped ← view + 1.0
    print mapped.flatten()
    let tf64[2] converted ← view ↦ tensor<f64, [2]>
    print converted.flatten()
}";
    assert_eq!(
        crate::test_support::run_c(body),
        "3.0\n[1.0, 3.0]\n[2.0, 4.0]\n[1.0, 3.0]\n"
    );
    let body = "main {
    let tf32[4] value ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tf32[2] view ← value.slice(0, 4, 2)
    print view.reshape([1, 2]).materialize().flatten()
}";
    assert!(run_c_failure(body).contains("tensor reshape requires a layout-preserving view"));
}

#[test]
fn tensor_slice_view_traps_invalid_step() {
    for (step, message) in [
        (-1, "expected non-negative integer index"),
        (0, "tensor slice step must be positive"),
    ] {
        let body = format!(
            "main {{\n    let tf32[2] value ← [1.0, 2.0] ↦ tensor<f32, [2]>\n    let int step ← {step}\n    value.slice(0, 2, step)\n}}"
        );
        assert!(run_c_failure(&body).contains(message));
    }
}

#[test]
fn tensor_slice_invalid_step_precedes_catchable_bounds_fault() {
    let source = include_str!(
        "../../../corpus/behavior/tensor/tensor-slice-out-of-range-reaches-catch/main.fab"
    );
    for (step, message) in [
        (-1, "expected non-negative integer index"),
        (0, "tensor slice step must be positive"),
    ] {
        let source = source.replace("grid.sectio(0, 5)", &format!("grid.sectio(0, 5, {step})"));
        let code = crate::test_support::program("tensor_slice_step_fault.fab", &source);
        let output = crate::test_support::run_c_output(&code);
        assert!(
            !output.status.success(),
            "bounds fault was caught instead of trapping"
        );
        assert!(String::from_utf8_lossy(&output.stderr).contains(message));
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn tensor_slice_view_bounds_route_to_catch() {
    let source = include_str!(
        "../../../corpus/behavior/tensor/tensor-slice-out-of-range-reaches-catch/main.fab"
    );
    let code = crate::test_support::program("tensor_slice_fault.fab", source);
    assert_eq!(run_c_code(&code), "slice_out_of_range 0 5 2\n");
}

#[test]
fn tensor_shape_fixture_runs_on_c() {
    let source =
        include_str!("../../../corpus/behavior/tensor/runner-runs-tensor-shape-fixture/main.fab");
    let code = crate::test_support::program("tensor_shape_fixture.fab", source);
    assert_eq!(run_c_code(&code), "6\n[2, 3]\n6\n9.0\n3\n");
}

#[test]
fn tensor_slice_dropped_view_releases_owner_reference() {
    let body = "main {
    let tf32[2] value ← [1.0, 2.0] ↦ tensor<f32, [2]>
    value.slice(0, 1)
    value.reshape([1, 2])
    print value.flatten()
}";
    let code = crate::test_support::emitted(body);
    assert!(
        code.contains("faber_tensor_f32_release(&faber_discarded_math)"),
        "{code}"
    );
    assert_eq!(run_c_code(&code), "[1.0, 2.0]\n");
}

#[test]
fn tensor_slice_copy_into_reads_logical_cells() {
    let body = "main {
    let tf32[4] source ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tf32[2] view ← source.slice(0, 4, 2)
    mut tf32[2] target ← empty
    target ⇇ view
    print target.flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "[1.0, 3.0]\n");
}

#[test]
fn tensor_runtime_copy_into_snapshots_overlapping_views() {
    let code = r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
FABER_TENSOR_COPY(i64, int64_t)
int main(void) {
    int64_t shape[] = {4}, values[] = {1, 2, 3, 4};
    faber_tensor_i64 source = faber_tensor_i64_from(4, values, 1, shape);
    faber_tensor_i64 a = faber_tensor_i64_slice_view(source, 0, 3, 1);
    faber_tensor_i64 b = faber_tensor_i64_slice_view(source, 1, 4, 1);
    faber_tensor_i64_copy_into(b, a, 0);
    printf("%" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "\n",
        faber_tensor_i64_flat_at(source, 0), faber_tensor_i64_flat_at(source, 1),
        faber_tensor_i64_flat_at(source, 2), faber_tensor_i64_flat_at(source, 3));
    faber_tensor_i64_release(&a); faber_tensor_i64_release(&b);
    faber_tensor_i64_release(&source);
    return 0;
}
"#;
    assert_eq!(run_c_code(code), "1 1 2 3\n");
}

#[test]
fn tensor_lane_writes_still_commit() {
    let body = "@ public
kernel lanes(mut tensor<f32, [2]> out) → void {
    for from out at [i] thread lane let x { out[[i]] ← x + 1.0 }
}
main {
    mut tf32[2] out ← [1.0, 2.0] ↦ tensor<f32, [2]>
    lanes(mut out)
    print out.flatten()
}";
    let code = crate::test_support::emitted(body);
    assert!(code.contains("faber_tensor_f32_cell("), "{code}");
    assert_eq!(run_c_code(&code), "[2.0, 3.0]\n");
}

#[test]
fn tensor_slice_evaluates_receiver_and_arguments_in_order() {
    let body = "fn step() → int {
    print 1
    return 1
}
fn source() → tf32[2] {
    print 2
    return [1.0, 2.0] ↦ tensor<f32, [2]>
}
fn bound() → int {
    print 3
    return 0
}
main {
    print source().slice(bound(), 2, step()).materialize().flatten()
}";
    assert_eq!(crate::test_support::run_c(body), "2\n3\n1\n[1.0, 2.0]\n");
}

#[test]
fn tensor_slice_rank_zero_traps() {
    let code = r#"
#include "faber.h"
FABER_TENSOR(i64, int64_t)
int main(void) {
    faber_tensor_i64 source = faber_tensor_i64_empty();
    (void)faber_tensor_i64_slice_view(source, 0, 0, 1);
    return 0;
}
"#;
    let output = crate::test_support::run_c_output(code);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("tensor slice requires rank at least one")
    );
}

#[test]
fn creator_rejects_named_size_without_a_runtime_binding_route() {
    let source = crate::test_support::inline(
        "fn extent<size N>() → int {\n    return N\n}\nmain {\n    let int n ← 2\n    let size N ← n\n    print extent<size N>()\n}",
    );
    assert_eq!(
        rejected_construct("creator_named.fab", &source),
        "creator size arguments without C values"
    );
}

#[test]
fn creator_function_value_is_refused_without_a_size_abi() {
    let source = crate::test_support::inline(
        "fn extent<size N>() → int { return N }\nmain {\n    let () → int f ← extent\n    print f()\n}",
    );
    assert_eq!(
        rejected_construct("creator_value.fab", &source),
        "size creator used as a function value"
    );
}
