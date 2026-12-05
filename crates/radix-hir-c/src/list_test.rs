//! List methods beyond length, append and index.

use crate::test_support::{emitted, rejected, run_c};

#[test]
fn list_arg_extrema_evaluate_an_effectful_receiver_once() {
    let source = "fn values() → list<f64> {\n    print \"receiver\"\n    return [2.0, 1.0]\n}\nmain {\n    print values().argmax() coalesce 0\n}";
    assert_eq!(run_c(source), "receiver\n0\n");
}

#[test]
fn effectful_receiver_runs_before_the_callback_factory_for_map_and_keyed_sort() {
    let code = emitted(
        "fn source() → list<int> {\n    print \"receiver\"\n    return [1, 2]\n}\nfn make_mapper() → (int) → int {\n    print \"callback\"\n    return int x → int ∴ x * 2\n}\nmain {\n    let list<int> mapped ← source().map(make_mapper())\n    source().sort(make_mapper())\n    print mapped\n}",
    );
    let main = code
        .split("int main(void)")
        .nth(1)
        .expect("emitted entry point");
    let receivers: Vec<_> = main
        .match_indices("f_source(")
        .map(|(index, _)| index)
        .collect();
    let callbacks: Vec<_> = main
        .match_indices("f_make_mapper(")
        .map(|(index, _)| index)
        .collect();
    assert_eq!(receivers.len(), 2, "{main}");
    assert_eq!(callbacks.len(), 2, "{main}");
    for (receiver, callback) in receivers.into_iter().zip(callbacks) {
        assert!(receiver < callback, "receiver must run first:\n{main}");
    }
}

#[test]
fn keyed_sort_rejects_a_selector_that_captures_an_enclosing_local() {
    assert_eq!(
        rejected(
            "class Person {\n    let int age\n}\nmain {\n    let int offset ← 5\n    let list<Person> people ← [Person { age = 30 }]\n    let list<Person> ordered ← sort via asc from people let p {\n        return p.age + offset\n    }\n}",
        ),
        "capturing closure"
    );
}

#[test]
fn removing_an_end_is_an_effect_so_siblings_keep_their_order() {
    let code = emitted(
        "main {\n    mut list<int> v ← [1] ∷ list<int>\n    print v.remove_last(), v.length()\n}",
    );
    // Both operands are bound in source order before the print.
    let remove = code.find("faber_list_i64_remove_last").expect("remove");
    let length = code.find("->len").expect("length");
    assert!(remove < length, "{code}");
}

#[test]
fn payload_enum_membership_uses_structural_enum_equality() {
    let code = emitted(
        "union Shape {\n    Circle { int radius },\n    Nothing\n}\nmain {\n    let Shape value ← variant Circle { radius = 3 } ∷ Shape\n    let list<Shape> shapes ← [variant Circle { radius = 3 } ∷ Shape]\n    if value ∈ shapes {\n        print \"in\"\n    }\n}",
    );
    assert!(code.contains("g_Shape_equal("), "{code}");
    assert!(code.contains("if (g_Shape_equal("), "{code}");
}

#[test]
fn effectful_and_modular_list_reads_stay_exact() {
    let effectful = emitted(
        "fn source() → list<int> {\n    print \"source\"\n    return [2, 3]\n}\nmain {\n    mut int i ← 0\n    let int total ← source()[i] + 1\n    print total\n}",
    );
    assert!(!effectful.contains("faber_add_o"), "{effectful}");
    assert!(effectful.contains("faber_add("), "{effectful}");

    let modular = emitted(
        "main {\n    let list<wrapping<u8>> xs ← [255]\n    let wrapping<u8> total ← xs[0] + 2\n    print total\n}",
    );
    assert!(!modular.contains("faber_add_o"), "{modular}");
    assert!(
        modular.contains("faber_store_wrapping_u8(faber_add_wide(faber_list_u8_at"),
        "{modular}"
    );
}

#[test]
fn a_bounded_queue_stays_refused_by_name() {
    assert_eq!(
        rejected("main {\n    mut queue<int, size 2> window ← empty\n    window.append(3)\n}",),
        "queue or stack type"
    );
}

#[test]
fn a_constant_append_initialization_loop_becomes_one_pre_sized_fill() {
    let code = emitted(
        "main {\n    let int limit ← 4\n    mut list<bool> composite ← []\n    for exclusive limit {\n        composite.append(false)\n    }\n    print composite.length()\n}",
    );
    assert!(
        code.contains("composite = faber_list_bool_new(faber_a, faber_c"),
        "{code}"
    );
    assert!(code.contains("memset("), "{code}");
    assert!(!code.contains("faber_list_bool_push"), "{code}");
    assert!(!code.contains("faber_range_advance_i64"), "{code}");
    assert_eq!(
        run_c(
            "main {\n    let int limit ← 4\n    mut list<bool> composite ← []\n    for exclusive limit {\n        composite.append(false)\n    }\n    print composite.length()\n    print composite[3]\n}"
        ),
        "4\nfalse\n"
    );
}

#[test]
fn a_nonzero_constant_append_initialization_loop_fills_with_a_tight_loop() {
    let output = run_c(
        "main {\n    let int limit ← 4\n    mut list<int> xs ← []\n    for exclusive limit {\n        xs.append(7)\n    }\n    print xs.length()\n    print xs[0]\n    print xs[3]\n}",
    );
    assert_eq!(output, "4\n7\n7\n");
    let code = emitted(
        "main {\n    let int limit ← 4\n    mut list<int> xs ← []\n    for exclusive limit {\n        xs.append(7)\n    }\n    print xs.length()\n}",
    );
    assert!(!code.contains("memset("), "{code}");
    assert!(!code.contains("faber_list_i64_push"), "{code}");
}

#[test]
fn a_negative_constant_append_bound_fills_nothing() {
    let output = run_c(
        "main {\n    let int limit ← -4\n    mut list<int> xs ← []\n    for exclusive limit {\n        xs.append(7)\n    }\n    print xs.length()\n}",
    );
    assert_eq!(output, "0\n");
}

#[test]
fn two_fresh_lists_fill_from_one_counted_loop() {
    let code = emitted(
        "main {\n    let int limit ← 3\n    mut list<int> ones ← []\n    mut list<bool> flags ← []\n    for exclusive limit {\n        ones.append(1)\n        flags.append(true)\n    }\n    print ones.length()\n}",
    );
    assert!(!code.contains("faber_list_i64_push"), "{code}");
    assert!(!code.contains("faber_list_bool_push"), "{code}");
    assert_eq!(
        run_c(
            "main {\n    let int limit ← 3\n    mut list<int> ones ← []\n    mut list<bool> flags ← []\n    for exclusive limit {\n        ones.append(1)\n        flags.append(true)\n    }\n    print ones.length(), flags.length(), flags[2]\n}"
        ),
        "3 3 true\n"
    );
}

#[test]
fn a_nonempty_target_keeps_the_append_loop() {
    let code = emitted(
        "main {\n    let int limit ← 3\n    mut list<int> xs ← [1]\n    for exclusive limit {\n        xs.append(2)\n    }\n    print xs.length()\n}",
    );
    assert!(code.contains("faber_list_i64_push"), "{code}");
    assert!(!code.contains("memset("), "{code}");
}

#[test]
fn an_aliased_target_keeps_the_append_loop() {
    // The alias must observe the appends, so replacing the target with a fresh
    // filled list would leave it empty. Only a fresh binding immediately before
    // the loop may be filled.
    let body = "main {\n    let int limit ← 3\n    mut list<int> xs ← []\n    let list<int> alias ← xs\n    for exclusive limit {\n        xs.append(2)\n    }\n    print xs.length(), alias.length()\n}";
    let code = emitted(body);
    assert!(code.contains("faber_list_i64_push"), "{code}");
    assert_eq!(run_c(body), "3 3\n");
}

#[test]
fn a_computed_append_value_keeps_the_append_loop() {
    let code = emitted(
        "main {\n    let int limit ← 3\n    let int value ← 2\n    mut list<int> xs ← []\n    for exclusive limit {\n        xs.append(value)\n    }\n    print xs.length()\n}",
    );
    assert!(code.contains("faber_list_i64_push"), "{code}");
}

#[test]
fn an_explicit_zero_based_range_fills_by_its_magnitude() {
    // An explicit walk keeps its direction: `for range 0 .. -3` visits three
    // members, so the pre-sized fill counts their magnitude.
    let output = run_c(
        "main {\n    let int limit ← -3\n    mut list<int> xs ← []\n    for range 0 ‥ limit let i {\n        xs.append(5)\n    }\n    print xs.length()\n}",
    );
    assert_eq!(output, "3\n");
}

#[test]
fn a_one_argument_extend_keeps_its_own_lowering() {
    // The typed catalog row, not the argument count, selects the fill: a
    // neighbouring one-argument list method still runs once per iteration.
    let body = "main {\n    let int limit ← 3\n    let list<int> source ← [1, 2]\n    mut list<int> xs ← []\n    for exclusive limit {\n        xs.extend(source)\n    }\n    print xs.length()\n}";
    let code = emitted(body);
    assert!(!code.contains("memset("), "{code}");
    assert!(code.contains("faber_list_i64_push_all("), "{code}");
    assert_eq!(run_c(body), "6\n");
}

#[test]
fn checked_byte_list_windows_run_and_report_faults() {
    let source = r#"
main {
    let list<b8> xs ← [1, 2, 3]
    print xs.take(2) ⊥ [9]
    print xs.drop(3) ⊥ [9]
    print xs.take_last(0) ⊥ [9]
    print xs.slice(1, 3) ⊥ [9]
    do { print xs.take(-1) } catch err { print err }
    do { print xs.drop(4) } catch err { print err }
    do { print xs.take_last(4) } catch err { print err }
    do { print xs.slice(2, 1) } catch err { print err }
}
"#;
    assert_eq!(
        run_c(source),
        "[0x01, 0x02]\n[]\n[]\n[0x02, 0x03]\ntake_out_of_range -1 3\ndrop_out_of_range 4 3\ntake_last_out_of_range 4 3\nslice_out_of_range 2 1 3\n"
    );
}
