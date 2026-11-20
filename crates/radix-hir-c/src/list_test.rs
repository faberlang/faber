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
