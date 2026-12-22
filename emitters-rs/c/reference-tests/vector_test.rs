//! C emission coverage for by-value fixed-lane register carriers.

use crate::test_support::{rejected_construct, run_c, run_c_failure_status};

#[test]
fn vectors_convert_to_lists_bounded_lists_and_the_two_numeric_bridges() {
    let source = crate::test_support::inline(
        "main {\n    let vector<u32, [4]> words ← [1, 2, 3, 4] ↦ vector<u32, [4]>\n    let list<u32> items ← words ↦ list<u32>\n    let list<u32, [4]> bounded ← [5, 6, 7, 8]\n    let vector<u32, [4]> restored ← bounded ↦ vector<u32, [4]>\n    let vector<f32, [4]> floats ← words ↠ f32\n    let vector<f64, [4]> doubles ← floats ↠ f64\n}",
    );
    let result = crate::test_support::compile_c("vector_conversions.corpus.fab", &source);
    let Some(radix_module::Output::C(output)) = result.output else {
        panic!("expected C output, got {:?}", result.diagnostics);
    };
    let code = output.code;
    assert!(
        code.contains("faber_list_u32_of(faber_a, 4, (l_words).lanes)"),
        "{code}"
    );
    assert!(code.contains("memcpy(faber_v"), "{code}");
    assert!(code.contains("(float)"), "{code}");
    assert!(code.contains("(double)"), "{code}");
    assert!(code.contains("faber_vector_f32x4"), "{code}");
    assert!(code.contains("faber_vector_f64x4"), "{code}");
    let declaration = code
        .find("    const faber_vector_f64x4 l_doubles = ")
        .unwrap();
    let end = declaration + code[declaration..].find('\n').unwrap();
    let mut checked = code.clone();
    checked.insert_str(end, "\n    for (int i = 0; i < 4; ++i) { if (l_floats.lanes[i] != i + 1 || l_doubles.lanes[i] != i + 1 || l_restored.lanes[i] != i + 5 || l_items->items[i] != i + 1) return 1; }");
    assert_eq!(crate::test_support::run_c_code(&checked), "");
}

#[test]
fn literal_range_slices_copy_lanes_and_evaluate_the_base_once() {
    let source = r#"
fn make() → vector<f32, size 4> {
    print "base"
    return [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
}
main {
    let vf32[2] even ← make()[0 ‥ 4 step 2]
    let vf32[3] first ← make()[0 … 2]
    print even
    print first
}
"#;
    assert_eq!(run_c(source), "base\nbase\n[1.0, 3.0]\n[1.0, 2.0, 3.0]\n");
}

#[test]
fn printed_range_slice_registers_its_result_width() {
    let source = "main {\n    let vector<f32, size 4> values ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>\n    print values[0 ‥ 3]\n}";
    assert_eq!(run_c(source), "[1.0, 2.0, 3.0]\n");
}

#[test]
fn dynamic_lane_reads_and_writes_select_the_requested_lane() {
    let source = r#"
fn lane(vector<u32, size 4> value, int index) → u32 {
    return value[index]
}
main {
    let vector<u32, size 4> values ← [11, 22, 33, 44] ↦ vector<u32, size 4>
    print lane(values, 2)
    mut vector<u32, size 4> changed ← [1, 2, 3, 4] ↦ vector<u32, size 4>
    mut int index ← 1
    changed[index] ← 99
    print changed[index]
}
"#;
    assert_eq!(run_c(source), "33\n99\n");
}

#[test]
fn dynamic_lane_read_and_write_trap_with_the_program_logic_exit_class() {
    let read = r#"
fn lane(vector<u32, size 4> value, int index) → u32 {
    return value[index]
}
main {
    let vector<u32, size 4> values ← [1, 2, 3, 4] ↦ vector<u32, size 4>
    let int index ← 4
    print lane(values, index)
}
"#;
    let (status, stderr) = run_c_failure_status(read);
    assert_eq!(status, 70, "{stderr}");
    assert!(stderr.contains("array index out of bounds"), "{stderr}");

    let write = r#"
main {
    mut vector<u32, size 4> values ← [1, 2, 3, 4] ↦ vector<u32, size 4>
    mut int index ← -1
    values[index] ← 9
}
"#;
    let (status, stderr) = run_c_failure_status(write);
    assert_eq!(status, 70, "{stderr}");
    assert!(stderr.contains("array index out of bounds"), "{stderr}");
}

#[test]
fn folded_named_lane_inside_the_width_reads_and_writes() {
    let source = r#"
main {
    mut vector<u32, size 3> values ← [11, 22, 33] ↦ vector<u32, size 3>
    let int index ← 2
    print values[index]
    values[index] ← 99
    print values[index]
}
"#;
    assert_eq!(run_c(source), "33\n99\n");
}

#[test]
fn folded_named_lane_outside_the_width_traps_on_read() {
    for index in ["3", "-1", "300"] {
        let source = format!(
            "main {{\n    let vector<u32, size 3> values ← [1, 2, 3] ↦ vector<u32, size 3>\n    let int index ← {index}\n    print values[index]\n}}"
        );
        let (status, stderr) = run_c_failure_status(&source);
        assert_eq!(status, 70, "index {index}: {stderr}");
        assert!(
            stderr.contains("array index out of bounds"),
            "index {index}: {stderr}"
        );
    }
}

#[test]
fn folded_named_lane_outside_the_width_traps_on_write() {
    let source = r#"
main {
    mut vector<u32, size 3> values ← [1, 2, 3] ↦ vector<u32, size 3>
    let int index ← 4
    values[index] ← 9
}
"#;
    let (status, stderr) = run_c_failure_status(source);
    assert_eq!(status, 70, "{stderr}");
    assert!(stderr.contains("array index out of bounds"), "{stderr}");
}

#[test]
fn effectful_vector_lane_indexes_keep_the_named_ordering_refusal() {
    let read = r#"
fn next() → int {
    print "index"
    return 1
}
fn lane(vector<u32, size 4> value) → u32 {
    return value[next()]
}
main {}
"#;
    let construct = rejected_construct(
        "effectful_vector_read.corpus.fab",
        &crate::test_support::inline(read),
    );
    assert!(
        construct.contains("vector lane index with effects"),
        "{construct}"
    );

    let write = r#"
fn next() → int {
    print "index"
    return 1
}
fn store() {
    mut vector<u32, size 4> value ← [1, 2, 3, 4] ↦ vector<u32, size 4>
    value[next()] ← 9
}
main {}
"#;
    let construct = rejected_construct(
        "effectful_vector_write.corpus.fab",
        &crate::test_support::inline(write),
    );
    assert!(
        construct.contains("vector lane index with effects"),
        "{construct}"
    );
}

#[test]
fn unsupported_vector_products_keep_a_named_refusal() {
    let construct = rejected_construct(
        "vector_product.corpus.fab",
        &crate::test_support::inline(
            "main {\n    let vector<f32, size 3> a ← [1.0, 2.0, 3.0] ↦ vector<f32, size 3>\n    print a ⋅ a\n}",
        ),
    );
    assert!(construct.contains("tensor product operator"), "{construct}");
}

#[test]
fn shaped_vector_bridge_evaluates_call_once() {
    let source = r#"
fn make() → vector<u32, [4]> {
    return [1, 2, 3, 4] ↦ vector<u32, [4]>
}
main {
    let vector<f64, [4]> result ← (make() ↠ f32) ↠ f64
}
"#;
    let code =
        crate::test_support::program("bridge-once.fab", &crate::test_support::inline(source));
    let code = code.replace(
        "static faber_vector_u32x4 f_make(void) {",
        "static int calls;\nstatic faber_vector_u32x4 f_make(void) {\n    ++calls;",
    );
    let declaration = code
        .find("    const faber_vector_f64x4 l_result = ")
        .unwrap();
    let end = declaration + code[declaration..].find('\n').unwrap();
    let mut checked = code;
    checked.insert_str(end, "\n    if (calls != 1) return 1;\n    for (int i = 0; i < 4; ++i) if (l_result.lanes[i] != i + 1) return 1;");
    assert_eq!(crate::test_support::run_c_code(&checked), "");
}

#[test]
fn shaped_vector_bridge_refuses_other_forms_and_scalar_arrows() {
    for body in [
        "main {\n let vector<u32, [4]> v ← [1, 2, 3, 4] ↦ vector<u32, [4]>\n let vector<f32, [4]> r ← v ↠ f32 ⊥ 0.0\n}",
        "main {\n let vector<f64, [4]> v ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f64, [4]>\n let vector<f32, [4]> r ← v ↠ f32\n}",
    ] {
        assert_eq!(
            rejected_construct("unsupported-bridge.fab", &crate::test_support::inline(body)),
            "shaped_conversion_target_unsupported"
        );
    }
    let source = crate::test_support::inline(
        "main {\n let vector<u32, [4]> v ← [1, 2, 3, 4] ↦ vector<u32, [4]>\n let vector<f32, [4]> r ← v ↦ vector<f32, [4]>\n}",
    );
    let result = crate::test_support::compile_c("old-bridge.fab", &source);
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|d| d.code == Some("E1389")),
        "{:?}",
        result.diagnostics
    );
}
