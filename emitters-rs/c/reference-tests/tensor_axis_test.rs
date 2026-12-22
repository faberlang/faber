#![cfg(feature = "private-tests")]
//! Grouped tensor axis reductions, tensor display, and flatten on the C target.
//!
//! Each emitter-generated loop nest reuses the scalar lowering: one `for` per
//! source axis over the carrier's run-time shape, every coordinate bound as an
//! integer local, and the fold settled through the cell's store rule. The
//! expected outputs are the MIR runner's oracle texts, so a C run proves the
//! same behavior the reference route prints.

use crate::test_support::run_c;

#[test]
fn f32_axis_sum_reduces_rows_and_columns() {
    let body = "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tf32[2, 3] grid ← flat ↦ tensor<f32, [2, 3]>\n    let tf32[2] rows ← grid.sum(axis 1)\n    print rows\n    let tf32[3] columns ← grid.sum(axis 0)\n    print columns\n}";
    assert_eq!(run_c(body), "[6.0, 15.0]\n[5.0, 7.0, 9.0]\n");
}

#[test]
fn i32_max_and_min_reduce_over_an_axis() {
    let body = "main {\n    let list<i32> flat ← [1, 2, 3, 4, 5, 6]\n    let ti32[2, 3] grid ← flat ↦ tensor<i32, [2, 3]>\n    let ti32[2] highs ← grid.max(axis 1)\n    let ti32[2] lows ← grid.min(axis 1)\n    print highs\n    print lows\n}";
    assert_eq!(run_c(body), "[3, 6]\n[1, 4]\n");
}

#[test]
fn float_max_and_min_reduce_over_an_axis() {
    // Only the integer extrema were exercised; a float extremum folds through
    // the runner's number-beats-NaN combine instead of the exact integer
    // compare, so both float widths are checked here.
    let body = "main {\n    let list<f32> flat ← [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]\n    let tf32[2, 3] grid ← flat ↦ tensor<f32, [2, 3]>\n    let tf32[2] row_highs ← grid.max(axis 1)\n    let tf32[2] row_lows ← grid.min(axis 1)\n    print row_highs\n    print row_lows\n    let list<f64> wide ← [-2.5, 7.5, 0.0, -8.25, 4.5, 1.0]\n    let tf64[2, 3] grid64 ← wide ↦ tensor<f64, [2, 3]>\n    let tf64[3] column_highs ← grid64.max(axis 0)\n    print column_highs\n}";
    assert_eq!(run_c(body), "[4.0, 9.0]\n[1.0, 1.0]\n[-2.5, 7.5, 1.0]\n");
}

#[test]
fn float_axis_extrema_let_a_number_beat_nan() {
    // The runner's extremum combine keeps a number over NaN, so a NaN cell
    // must not poison the bucket: max picks 3.0 and min picks 1.0.
    let body = "main {\n    let f32 zero ← 0.0\n    let f32 invalid ← zero / zero\n    let list<f32> mixed ← [invalid, 1.0, 3.0]\n    let tf32[1, 3] grid ← mixed ↦ tensor<f32, [1, 3]>\n    let tf32[1] high ← grid.max(axis 1)\n    let tf32[1] low ← grid.min(axis 1)\n    print high\n    print low\n}";
    assert_eq!(run_c(body), "[3.0]\n[1.0]\n");
}

#[test]
fn integer_axis_mean_prints_float_means_over_rows_and_columns() {
    let body = "main {\n    let list<i32> flat ← [1, 2, 3, 4, 5, 6]\n    let ti32[2, 3] grid ← flat ↦ tensor<i32, [2, 3]>\n    let tf64[2] rows ← grid.mean(axis 1)\n    print rows\n    let tf64[3] columns ← grid.mean(axis 0)\n    print columns\n}";
    assert_eq!(run_c(body), "[2.0, 5.0]\n[2.5, 3.5, 4.5]\n");
}

#[test]
fn runtime_shaped_parameters_use_each_callers_extents() {
    // The behavior row `a-runtime-shaped-sum-uses-each-callers-extents`: the
    // loop bounds come from the carrier's run-time shape, including the empty
    // `[0, 5]` caller whose buckets are all zero-element.
    let body = "fn print_row_sums(tensor<f32, [_, _]> values) → void {\n    print values.sum(axis 1)\n}\n\nfn print_row_means(tensor<f32, [_, _]> values) → void {\n    print values.mean(axis 1)\n}\n\nfn print_integer_row_means(tensor<i32, [_, _]> values) → void {\n    print values.mean(axis 1)\n}\n\nmain {\n    let list<f32> values ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tensor<f32, [2, 3]> first ← values ↦ tensor<f32, [2, 3]>\n    print_row_sums(first)\n    print_row_means(first)\n    let list<i32> integer_values ← [1, 2, 3, 4, 5, 6]\n    let tensor<i32, [2, 3]> integer_grid ← integer_values ↦ tensor<i32, [2, 3]>\n    print_integer_row_means(integer_grid)\n    let list<f32> none ← []\n    let tensor<f32, [0, 5]> empty ← none ↦ tensor<f32, [0, 5]>\n    print_row_sums(empty)\n    print_row_means(empty)\n}";
    assert_eq!(run_c(body), "[6.0, 15.0]\n[2.0, 5.0]\n[2.0, 5.0]\n[]\n[]\n");
}

#[test]
fn rank_one_integer_tensor_prints_and_flattens_to_the_same_list() {
    let body = "main {\n    let list<i32> flat ← [1, 2, 3]\n    let ti32[3] t ← flat ↦ tensor<i32, [3]>\n    print t\n    print t.flatten()\n    let list<f32> none ← []\n    let tf32[0, 5] empty ← none ↦ tensor<f32, [0, 5]>\n    print empty\n}";
    assert_eq!(run_c(body), "[1, 2, 3]\n[1, 2, 3]\n[]\n");
}

#[test]
fn a_sum_result_prints_the_flat_list_without_a_declared_intermediate() {
    let body = "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n    let tf32[2, 2] grid ← flat ↦ tensor<f32, [2, 2]>\n    print grid.sum(axis 1)\n}";
    assert_eq!(run_c(body), "[3.0, 7.0]\n");
}

#[test]
fn showing_a_run_time_shaped_tensor_flattens_the_live_cells() {
    let body = "fn show(tensor<f32, [_, _]> values) → void {\n    print values\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    let tensor<f32, [1, 2]> grid ← flat ↦ tensor<f32, [1, 2]>\n    show(grid)\n}";
    assert_eq!(run_c(body), "[1.0, 2.0]\n");
}

#[test]
fn rank_three_axis_reductions_print_the_flat_row_major_list() {
    let body = "main {\n    let list<f64> data ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0]\n    let tensor<f64, [2, 3, 4]> grid ← data ↦ tensor<f64, [2, 3, 4]>\n    print grid.sum(axis 0)\n    print grid.sum(axis 1)\n    print grid.sum(axis 2)\n    print grid.mean(axis 1)\n}";
    assert_eq!(
        run_c(body),
        "[14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0]\n[15.0, 18.0, 21.0, 24.0, 51.0, 54.0, 57.0, 60.0]\n[10.0, 26.0, 42.0, 58.0, 74.0, 90.0]\n[5.0, 6.0, 7.0, 8.0, 17.0, 18.0, 19.0, 20.0]\n"
    );
}

#[test]
fn integer_tensor_hadamard_and_scalar_times_use_elementwise_lowering() {
    assert_eq!(
        run_c(
            "main {\n    let tensor<int, [2]> a ← [2, 3] ↦ tensor<int, [2]>\n    let tensor<int, [2]> b ← [4, 5] ↦ tensor<int, [2]>\n    let tensor<int, [2]> c ← a ⊙ b\n    print c\n    let tensor<int, [2]> d ← a * 2\n    print d\n}"
        ),
        "[8, 15]\n[4, 6]\n"
    );
}

#[test]
fn grouped_extrema_evaluate_each_term_once() {
    let body = "fn grouped(tensor<f32, [2, 3]> grid) → tf32[2] {\n    return reduce via max from grid at [i, j] per [i] let value { return value * 2.0 } coalesce each 0.0\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tf32[2, 3] grid ← flat ↦ tensor<f32, [2, 3]>\n    print grouped(grid)\n}";
    let code = crate::test_support::emitted(body);
    assert_eq!(code.matches("(l_value * 2.0f)").count(), 1);
    assert_eq!(run_c(body), "[6.0, 12.0]\n");
}

#[test]
fn axis_and_whole_extrema_share_the_original_tensor() {
    let body = "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tf32[2, 3] grid ← flat ↦ tensor<f32, [2, 3]>\n    let tf32[2] highs ← grid.max(axis 1)\n    let tf32[2] lows ← grid.min(axis 1)\n    let f32 whole_high ← grid.max()\n    let f32 whole_low ← grid.min()\n    print highs[0]\n    print highs[1]\n    print lows[0]\n    print lows[1]\n    print whole_high\n    print whole_low\n}";
    assert_eq!(run_c(body), "3.0\n6.0\n1.0\n4.0\n6.0\n1.0\n");
}

#[test]
fn empty_reduced_axis_retains_zero_sum_buckets() {
    let body = "main {\n    let list<f32> none ← []\n    let tensor<f32, [2, 0]> empty ← none ↦ tensor<f32, [2, 0]>\n    print empty.sum(axis 1)\n}";
    assert_eq!(run_c(body), "[0.0, 0.0]\n");
}

#[test]
fn axis_residual_corpus_programs_execute_on_c() {
    for (name, source) in [
        (
            "parenthesized",
            include_str!(
                "../../../corpus/behavior/axis-residual/a-parenthesized-axis-expression-is-a-constant-axis/main.fab"
            ),
        ),
        (
            "runtime",
            include_str!(
                "../../../corpus/behavior/axis-residual/a-runtime-shaped-sum-uses-each-callers-extents/main.fab"
            ),
        ),
        (
            "mean_columns",
            include_str!(
                "../../../corpus/behavior/axis-residual/integer-axis-mean-over-columns-prints-float-means/main.fab"
            ),
        ),
        (
            "mean_rows",
            include_str!(
                "../../../corpus/behavior/axis-residual/integer-axis-mean-over-rows-prints-float-means/main.fab"
            ),
        ),
        (
            "integer_extrema",
            include_str!(
                "../../../corpus/behavior/axis-residual/integer-max-and-min-reduce-over-an-axis/main.fab"
            ),
        ),
        (
            "whole_extrema",
            include_str!(
                "../../../corpus/behavior/axis-residual/max-and-min-reduce-over-an-axis-and-whole/main.fab"
            ),
        ),
    ] {
        let (program, expected) = source
            .split_once("+++ text stdout\n")
            .expect("stdout oracle");
        let code = crate::test_support::program(name, program);
        assert_eq!(crate::test_support::run_c_code(&code), expected, "{name}");
    }
}

#[test]
fn axis_residual_corpus_diagnostics_are_preserved_on_c() {
    for (name, source, issue) in [
        (
            "negative",
            include_str!(
                "../../../corpus/behavior/axis-residual/a-negative-axis-is-out-of-range/main.fab"
            ),
            "axis_reduction_out_of_range",
        ),
        (
            "named",
            include_str!(
                "../../../corpus/behavior/axis-residual/named-const-axis-out-of-range-is-refused/main.fab"
            ),
            "axis_reduction_out_of_range",
        ),
        (
            "mutable",
            include_str!(
                "../../../corpus/behavior/axis-residual/mutable-named-axis-stays-not-constant/main.fab"
            ),
            "axis_reduction_not_constant",
        ),
    ] {
        let result = crate::test_support::compile_c(name, source);
        assert!(result.output.is_none(), "{name}");
        assert!(
            result.diagnostics.iter().any(|d| d.code == Some("SEM010")
                && d.args.iter().any(|a| a.name == "issue" && a.value == issue)),
            "{name}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn static_tensor_display_streams_boolean_and_empty_values() {
    let body = "fn show(tensor<bool, [_]> values) → void {\n    print values\n}\nfn show_sum(tensor<i32, [_, _]> values) → void {\n    print values.sum(axis 1)\n}\nmain {\n    let list<bool> flag_data ← [true, false]\n    let tensor<bool, [2]> flags ← flag_data ↦ tensor<bool, [2]>\n    show(flags)\n    let list<bool> no_flags ← []\n    let tensor<bool, [0]> blank ← no_flags ↦ tensor<bool, [0]>\n    show(blank)\n    let tensor<i32, [2, 2]> grid ← [[1, 2], [3, 4]] ↦ tensor<i32, [2, 2]>\n    show_sum(grid)\n}";
    assert_eq!(run_c(body), "[true, false]\n[]\n[3, 7]\n");
}

#[test]
fn static_tensor_display_keeps_rank_zero_and_argument_order() {
    let body = "fn make() → tensor<f32, []> {\n    print \"made\"\n    return empty\n}\nfn count() → int {\n    print \"counted\"\n    return 4\n}\nfn show(tensor<f32, []> value, int number) → void {\n    print value, number\n}\nmain {\n    show(make(), count())\n}";
    let code = crate::test_support::program(
        "static-tensor-display.fab",
        &crate::test_support::inline(body),
    );
    assert!(code.contains("faber_print_tensor"));
    let output = crate::test_support::run_c_output(&code);
    assert!(output.status.success());
    assert_eq!(output.stdout, b"made\ncounted\n[] 4\n");
}

#[test]
fn grouped_count_counts_matching_elements_and_empty_buckets() {
    let body = "fn counts(tf32[2, 3] values) → tensor<int, [2]> {\n    return reduce via count from values at [i, j] per [i] let value { return value ≻ 3.0 }\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tf32[2, 3] values ← flat ↦ tensor<f32, [2, 3]>\n    print counts(values)\n}";
    assert_eq!(run_c(body), "[0, 3]\n");
}

#[test]
fn grouped_count_empty_reduced_axis_keeps_zero_buckets() {
    let body = "fn counts(tf32[2, 0] values) → tensor<int, [2]> {\n    return reduce via count from values at [i, j] per [i] let value { return value ≻ 3.0 }\n}\nmain {\n    let list<f32> none ← []\n    let tf32[2, 0] empty ← none ↦ tensor<f32, [2, 0]>\n    print counts(empty)\n}";
    assert_eq!(run_c(body), "[0, 0]\n");
}

#[test]
fn grouped_scatter_checks_every_key_even_when_count_is_false() {
    for key in ["-1", "2"] {
        let body = format!(
            "fn counts(tf32[1] values, tensor<int, [1]> keys) → tensor<int, [2]> {{\n    return reduce via count from values at [i] per [keys[i]] let value {{ return value ≻ 10.0 }}\n}}\nmain {{\n    let list<f32> flat ← [1.0]\n    let tf32[1] values ← flat ↦ tensor<f32, [1]>\n    let list<int> indices ← [{key}]\n    let tensor<int, [1]> keys ← indices ↦ tensor<int, [1]>\n    print counts(values, keys)\n}}"
        );
        let error = crate::test_support::run_c_failure(&body);
        assert!(error.contains("tensor set invalid index"), "{error}");
    }
}

#[test]
fn grouped_count_honors_declared_bucket_shape() {
    let body = "fn counts(tf32[2, 3] values) → tensor<int, [3]> {\n    return reduce via count from values at [i, j] per [i] let value { return value ≻ 3.0 }\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n    let tf32[2, 3] values ← flat ↦ tensor<f32, [2, 3]>\n    print counts(values)\n}";
    assert_eq!(run_c(body), "[0, 3, 0]\n");
}

#[test]
fn grouped_coordinate_reduction_checks_declared_bucket_shape() {
    let body = "fn counts(tf32[2, 1] values) → tensor<int, [1]> {\n    return reduce via count from values at [i, j] per [i] let value { return value ≻ 10.0 }\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    let tf32[2, 1] values ← flat ↦ tensor<f32, [2, 1]>\n    print counts(values)\n}";
    let error = crate::test_support::run_c_failure(body);
    assert!(error.contains("tensor set invalid index"), "{error}");
}

#[test]
fn grouped_reference_invalid_keys_fail_per_axis() {
    for (name, source) in [
        (
            "two-key",
            include_str!(
                "../../../corpus/behavior/reduction/grouped-two-key-out-of-range-coordinate-never-aliases-a-bucket/main.fab"
            ),
        ),
        (
            "count",
            include_str!(
                "../../../corpus/behavior/reduction/grouped-reduction-out-of-range-key-uses-the-tensor-write-failure/main.fab"
            ),
        ),
    ] {
        let code = crate::test_support::program(name, source);
        let output = crate::test_support::run_c_output(&code);
        assert!(!output.status.success(), "{name}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("tensor set invalid index"),
            "{name}"
        );
    }
}

#[test]
fn grouped_count_boolean_source_without_body() {
    let body = "fn counts(tensor<bool, [4]> values, tensor<int, [4]> keys) → tensor<int, [3]> {\n    return reduce via count from values at [i] per [keys[i]]\n}\nmain {\n    let list<bool> flags ← [true, false, true, true]\n    let tensor<bool, [4]> values ← flags ↦ tensor<bool, [4]>\n    let list<int> indices ← [0, 1, 0, 1]\n    let tensor<int, [4]> keys ← indices ↦ tensor<int, [4]>\n    print counts(values, keys)\n}";
    assert_eq!(run_c(body), "[2, 1, 0]\n");
}

#[test]
fn grouped_extrema_with_indexed_keys_are_named_refusals() {
    let source = crate::test_support::inline(
        "fn grouped(tf32[2] values, tensor<int, [2]> keys) → tf32[2] {\n    return reduce via max from values at [i] per [keys[i]] let value { return value } coalesce each 0.0\n}\nmain {}",
    );
    assert_eq!(
        crate::test_support::rejected_construct("grouped-extremum", &source),
        "tensor axis extremum with non-coordinate keys"
    );
}
