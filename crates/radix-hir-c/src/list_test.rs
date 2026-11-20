//! List methods beyond length, append and index.

use crate::test_support::{emitted, program, rejected, run_c};

#[test]
fn list_extend_appends_a_bounded_source_and_safely_duplicates_itself() {
    let source = "main {\n    mut list<int> values ← []\n    let list<int, size 2> part ← [1, 2]\n    values.extend(part)\n    values.extend([3, 4])\n    values.extend(values)\n    print values\n}";
    let code = emitted(source);
    assert!(code.contains("faber_list_i64_push_all(faber_a"), "{code}");
    assert_eq!(run_c(source), "[1, 2, 3, 4, 1, 2, 3, 4]\n");
}

#[test]
fn numeric_list_arg_extrema_keep_first_ties_and_skip_nan() {
    let source = "main {\n    let list<f64> values ← [nan, 3.0, 1.0, 3.0]\n    print values.argmax() coalesce 0\n    print values.argmin() coalesce 0\n    let list<f64> all_nan ← [nan, nan]\n    print all_nan.argmax() coalesce 0\n    print all_nan.argmin() coalesce 0\n    let list<f64> empty ← []\n    print empty.argmax() coalesce 7\n}";
    let code = emitted(source);
    assert!(code.contains("isnan(faber_best"), "{code}");
    assert!(code.contains("faber_candidate"), "{code}");
    assert_eq!(run_c(source), "1\n2\n0\n0\n7\n");
}

#[test]
fn list_arg_extrema_evaluate_an_effectful_receiver_once() {
    let source = "fn values() → list<f64> {\n    print \"receiver\"\n    return [2.0, 1.0]\n}\nmain {\n    print values().argmax() coalesce 0\n}";
    assert_eq!(run_c(source), "receiver\n0\n");
}

#[test]
fn decimal_list_literal_keeps_decimal_cells_and_display_helper() {
    let code = emitted("main {\n    let list<d64> values ← [0.1, 1.25, -2.0]\n    print values\n}");
    assert!(code.contains("faber_list_d64_of(faber_a"), "{code}");
    assert!(code.contains("faber_dec_store("), "{code}");
    assert!(code.contains("faber_list_d64_show(faber_a"), "{code}");
}

#[test]
fn a_saturating_word_run_fixture_emits_the_width_list_family() {
    let code = program(
        "saturating_word_list.fab",
        include_str!("../tests/fixtures/run/saturating_word_list.fab"),
    );
    assert!(code.contains("faber_list_u8_push(faber_a"), "{code}");
    assert!(code.contains("faber_store_saturating_u8"), "{code}");
    assert!(code.contains("faber_list_u8_set("), "{code}");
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
fn keyed_sort_caches_keys_and_preserves_ties_in_both_directions() {
    let code = emitted(
        "class Person {\n    mut string name\n    mut int age\n}\nmain {\n    let list<Person> people ← [Person { name = \"Livia\", age = 30 }, Person { name = \"Marcus\", age = 30 }, Person { name = \"Aulus\", age = 25 }]\n    let list<Person> young ← sort via asc from people let p {\n        return p.age\n    }\n    let list<Person> old ← sort via desc from people let p {\n        return p.age\n    }\n    for from young let p { print p.name }\n    for from old let p { print p.name }\n}",
    );
    assert!(code.contains("f_sort_key_0(faber_a, faber_t"), "{code}");
    assert!(code.contains("f_sort_key_1(faber_a, faber_t"), "{code}");
    // One stable merge-sort helper serves both directions; the direction is an argument.
    assert!(code.contains("faber_sort_order_i64("), "{code}");
    assert!(code.contains(", false)"), "{code}");
    assert!(code.contains(", true)"), "{code}");
    assert!(code.contains("faber_list_g_Person_new(faber_a"), "{code}");
}

#[test]
fn keyed_sort_admits_a_key_the_analysis_narrowed_to_a_sized_integer() {
    // `n % 20011` is known to fit `u16`, so the selector returns the sized type.
    let code = emitted(
        "class Rec {\n    let int id\n}\nmain {\n    let list<Rec> recs ← [Rec { id = 1 }]\n    let list<Rec> ordered ← sort via desc from recs let r {\n        return r.id * 7919 % 20011\n    }\n    print ordered[0].id\n}",
    );
    assert!(code.contains("faber_sort_order_i64("), "{code}");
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
fn keyed_in_place_sort_uses_cached_integer_keys() {
    let code = emitted(
        "class Person {\n    mut int age\n}\nmain {\n    mut list<Person> people ← [Person { age = 30 }, Person { age = 25 }]\n    people.sort(Person p ∴ p.age)\n}",
    );
    assert!(code.contains(".env, faber_t"), "{code}");
    assert!(code.contains("while (faber_t"), "{code}");
}

#[test]
fn keyed_text_sort_uses_utf8_ordering() {
    let code = emitted(
        "class Person {\n    mut string name\n}\nmain {\n    let list<Person> people ← [Person { name = \"Émilia\" }, Person { name = \"Aulus\" }]\n    let list<Person> ordered ← sort via asc from people let p {\n        return p.name\n    }\n    for from ordered let p { print p.name }\n}",
    );
    assert!(code.contains("faber_sort_order_text("), "{code}");
}

#[test]
fn optional_integer_elements_keep_their_presence_in_lists() {
    let code = emitted(
        "main {\n    let list<int ∪ none> xs ← [null, 3]\n    for from xs let x {\n        print x\n    }\n    print xs[1]\n}",
    );
    assert!(
        code.contains("faber_list_opt_i64_of(faber_a, 2, (faber_opt_i64[])"),
        "{code}"
    );
    assert!(code.contains("faber_opt_i64 l_x"), "{code}");
    assert!(code.contains("faber_list_opt_i64_at(l_xs"), "{code}");
    assert!(!code.contains("faber_list_opt_i64_show"), "{code}");
}

#[test]
fn an_optional_integer_element_can_be_appended_and_spread() {
    let code = emitted(
        "main {\n    mut list<int ∪ none> xs ← [null]\n    xs.append(3)\n    let list<int ∪ none> ys ← [spread xs]\n    for from ys let x {\n        print x\n    }\n}",
    );
    assert!(code.contains("faber_list_opt_i64_push(faber_a"), "{code}");
    assert!(
        code.contains("faber_list_opt_i64_push_all(faber_a"),
        "{code}"
    );
}

#[test]
fn an_end_read_is_an_optional() {
    let code = emitted(
        "main {\n    let list<int> xs ← [1, 2] ∷ list<int>\n    print xs.first(), xs.last()\n}",
    );
    assert!(code.contains("faber_list_i64_get("), "{code}");
    assert!(code.contains("faber_opt_i64"), "{code}");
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
fn copies_and_ordering_allocate_in_the_arena() {
    let code = emitted(
        "main {\n    let list<int> xs ← [3, 1] ∷ list<int>\n    print xs.sorted(), xs.invert(), xs.added(9)\n    print sort via desc from xs\n}",
    );
    for call in [
        "faber_list_i64_sorted(faber_a, l_xs)",
        "faber_list_i64_inverted(faber_a, l_xs)",
        "faber_list_i64_added(faber_a, l_xs, INT64_C(9))",
    ] {
        assert!(code.contains(call), "{call:?} missing in {code}");
    }
}

#[test]
fn float_lists_sum_as_float() {
    let code = emitted(
        "main {\n    let list<float> empty ← empty\n    print empty.sum()\n    let list<float> xs ← [1.5, 2.5]\n    let float total ← xs.sum()\n    print total\n}",
    );
    assert!(code.contains("faber_list_f64_sum(l_empty)"), "{code}");
    assert!(code.contains("faber_list_f64_sum(l_xs)"), "{code}");
}

#[test]
fn binary32_lists_sum_through_the_exact_float_accumulator() {
    let code = emitted("main {\n    let list<f32> xs ← [1.5, 2.5]\n    print xs.sum()\n}");
    assert!(code.contains("faber_list_f32_sum(l_xs)"), "{code}");
}

#[test]
fn integer_lists_sum_exactly() {
    let code = emitted("main {\n    let list<int> xs ← [1, 2] ∷ list<int>\n    print xs.sum()\n}");
    assert!(code.contains("faber_list_i64_sum(l_xs)"), "{code}");
}

#[test]
fn modular_word_lists_sum_exactly_before_the_store_policy_applies() {
    let code = emitted(
        "main {\n    let list<wrapping<u8>> ws ← [200, 100]\n    print ws.sum()\n    let wrapping<u8> wrapped ← ws.sum()\n    let list<saturating<u8>> ss ← [200, 100]\n    print ss.sum()\n    let saturating<u8> clamped ← ss.sum()\n}",
    );
    assert!(code.contains("faber_list_u8_sum(l_ws)"), "{code}");
    assert!(code.contains("faber_list_u8_sum(l_ss)"), "{code}");
    assert!(
        code.contains("faber_store_wrapping_u8(faber_list_u8_sum(l_ws)"),
        "{code}"
    );
    assert!(
        code.contains("faber_store_saturating_u8(faber_list_u8_sum(l_ss)"),
        "{code}"
    );
}

#[test]
fn in_place_sort_uses_the_sort_helper() {
    let code = emitted("main {\n    mut list<int> v ← [2, 1]\n    v.sort()\n    print v\n}");
    assert!(code.contains("faber_list_i64_sort(l_v)"), "{code}");
}

#[test]
fn a_spread_literal_pushes_each_element_in_order() {
    let code = emitted(
        "main {\n    let list<int> xs ← [2]\n    let list<int> ys ← [1, spread xs, 3]\n    print ys\n}",
    );
    assert!(
        code.contains("faber_list_i64_push_all(faber_a, faber_t0, l_xs)"),
        "{code}"
    );
    assert!(code.contains("faber_list_i64_new(faber_a, 0)"), "{code}");
}

#[test]
fn a_modular_list_uses_its_width_family() {
    let code = emitted(
        "main {\n    let list<wrapping<u32>> xs ← [1, 4294967295]\n    print xs\n    print xs.sorted()\n}",
    );
    assert!(code.contains("faber_list_u32_of(faber_a, 2"), "{code}");
    assert!(
        code.contains("faber_list_u32_show(faber_a, l_xs)"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_u32_sorted(faber_a, l_xs)"),
        "{code}"
    );
}

#[test]
fn a_modular_list_element_reduces_at_its_store() {
    // `300` is not a `u8`; the element store reduces it modulo 2^8.
    let code = emitted("main {\n    let list<wrapping<u8>> xs ← [300]\n    print xs\n}");
    assert!(code.contains("faber_store_wrapping_u8("), "{code}");
}

#[test]
fn a_u64_list_element_reads_back_exact() {
    let code = emitted(
        "main {\n    let list<wrapping<u64>> xs ← [18446744073709551615]\n    print xs.get(0) coalesce 0 ∷ wrapping<u64>\n}",
    );
    assert!(code.contains("faber_list_u64_get("), "{code}");
    assert!(code.contains("faber_opt_u64"), "{code}");
}

#[test]
fn a_saturating_word_list_clamps_each_construction_append_and_index_store() {
    let code = emitted(
        "main {\n    mut list<saturating<u8>> xs ← []\n    xs.append(300 ↦ saturating<u8>)\n    xs.append(10 ↦ saturating<u8>)\n    xs[0] ← xs[0] + xs[1] - 128\n    for from xs let x { print x }\n    print xs.length()\n    print xs.sum()\n}",
    );
    assert!(code.contains("faber_list_u8_new(faber_a, 0)"), "{code}");
    assert!(code.contains("faber_list_u8_push(faber_a"), "{code}");
    assert!(code.contains("faber_store_saturating_u8"), "{code}");
    assert!(code.contains("faber_list_u8_set("), "{code}");
    assert!(code.contains("faber_list_u8_at("), "{code}");
    assert!(code.contains("->len"), "{code}");
    assert!(code.contains("faber_list_u8_sum("), "{code}");
}

#[test]
fn a_saturating_word_list_literal_uses_the_unsigned_width_family() {
    let code = emitted(
        "main {\n    let list<saturating<u16>> xs ← [1 ↦ saturating<u16>, 65535 ↦ saturating<u16>]\n    for from xs let x { print x }\n}",
    );
    assert!(code.contains("faber_list_u16_of(faber_a, 2"), "{code}");
    assert!(code.contains("faber_list_u16 *const faber_t"), "{code}");
}

#[test]
fn membership_is_the_list_family_contains() {
    let code = emitted(
        "main {\n    let string c ← \"agens\"\n    if c ∈ [\"pendens\", \"agens\"] {\n        print \"in\"\n    }\n    if 21 ∉ [18, 21] {\n        print \"out\"\n    }\n}",
    );
    assert!(code.contains("faber_list_text_contains("), "{code}");
    assert!(code.contains("faber_list_i64_contains("), "{code}");
    assert!(code.contains("(!(faber_list_i64_contains("), "{code}");
}

#[test]
fn enum_membership_compares_values_in_the_genus_list_family() {
    let code = emitted(
        "enum Color {\n    red,\n    green\n}\nmain {\n    let Color color ← Color.green\n    if color ∈ [Color.red, Color.green] {\n        print \"in\"\n    }\n    if Color.red ∉ [Color.green] {\n        print \"out\"\n    }\n}",
    );
    assert!(
        code.contains("FABER_LIST_FAMILY(g_Color, faber_elem_g_Color, NULL)"),
        "{code}"
    );
    assert!(code.contains("for (faber_i"), "{code}");
    assert!(code.contains("->items[faber_i"), "{code}");
    assert!(code.contains(" == faber_t"), "{code}");
    assert!(code.contains("(!(__extension__ ({ bool faber_v"), "{code}");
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
fn find_returns_the_first_matching_element_as_an_optional() {
    let code = emitted(
        "main {\n    let list<int> xs ← [3, 12, 7, 15]\n    print xs.find(int x ∴ x ≻ 10)\n    print xs.find(int x ∴ x ≻ 100)\n}",
    );
    assert!(
        code.contains("faber_opt_i64 faber_ho_result = {0};"),
        "{code}"
    );
    assert!(code.contains("faber_ho_f.env, faber_ho_e)"), "{code}");
    assert!(
        code.contains("faber_ho_result = ((faber_opt_i64){true, faber_ho_e}); break;"),
        "{code}"
    );
}

#[test]
fn a_higher_order_method_is_an_inlined_loop_over_a_closure() {
    let code = emitted(
        "main {\n    let list<int> xs ← [1, 2, 3] ∷ list<int>\n    print xs.filter(int x ∴ x % 2 ≡ 0)\n}",
    );
    assert!(code.contains("f_closure_0"), "{code}");
    assert!(code.contains("faber_list_i64_new(faber_a, 0)"), "{code}");
    assert!(
        code.contains("faber_list_i64_push(faber_a, faber_ho_out"),
        "{code}"
    );
}

#[test]
fn find_accepts_a_union_typed_closure_parameter_and_returns_the_matching_optional() {
    let code = emitted(
        "main {\n    let list<int ∪ none> xs ← [null, 3]\n    print xs.find((int ∪ none x) → bool ∴ x ≢ null)\n}",
    );
    assert!(code.contains("faber_opt_i64 p_x"), "{code}");
    assert!(code.contains("faber_ho_f.env, faber_ho_e)"), "{code}");
    assert!(
        code.contains("faber_ho_result = faber_ho_e; break;"),
        "{code}"
    );
    assert!(code.contains("faber_ho_receiver = (l_xs)"), "{code}");
    assert!(code.contains("faber_ho_src = faber_ho_receiver"), "{code}");
}

#[test]
fn find_on_nonoptional_elements_wraps_the_match_in_noneable_result_storage() {
    let code =
        emitted("main {\n    let list<int> xs ← [1, 2]\n    print xs.find(int x ∴ x ≻ 1)\n}");
    assert!(
        code.contains("faber_opt_i64 faber_ho_result = {0};"),
        "{code}"
    );
    assert!(
        code.contains("faber_ho_result = ((faber_opt_i64){true, faber_ho_e}); break;"),
        "{code}"
    );
}

#[test]
fn reduce_carries_the_accumulator_and_cumulate_collects_the_runs() {
    let code = emitted(
        "main {\n    let list<int> xs ← [1, 2] ∷ list<int>\n    print xs.reduce((int acc, int x) ∴ acc + x, 0)\n    print xs.cumulate((int acc, int x) ∴ acc + x, 0)\n}",
    );
    assert!(
        code.contains("int64_t faber_ho_acc = INT64_C(0);"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_i64_push(faber_a, faber_ho_out, faber_ho_acc)"),
        "{code}"
    );
}

#[test]
fn constant_integer_list_reads_join_the_checked_narrow_arithmetic_path() {
    let code = emitted(
        "main {\n    let list<int> xs ← [2, 3]\n    let int total ← xs[0] + xs[1]\n    print total\n}",
    );
    assert!(
        code.contains("faber_add_o(faber_list_i64_at(l_xs, INT64_C(0))"),
        "{code}"
    );
    assert!(
        code.contains("faber_o ? faber_store_i64(faber_add(faber_list_i64_at(l_xs, INT64_C(0))"),
        "{code}"
    );

    let dynamic = emitted(
        "main {\n    let list<int> xs ← [2, 3]\n    mut int i ← 0\n    let int total ← xs[i] + xs[i + 1]\n    print total\n}",
    );
    assert!(
        !dynamic.contains("faber_add_o(faber_list_i64_at"),
        "{dynamic}"
    );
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
fn an_unbounded_queue_is_carried_by_the_list_family() {
    let code = emitted(
        "main {\n    mut queue<int> window ← empty\n    window.append(3)\n    window.append(4)\n    print window.remove_first() coalesce 0\n    print window.length()\n}",
    );
    assert!(code.contains("faber_list_i64_push("), "{code}");
    assert!(code.contains("faber_list_i64_remove_first("), "{code}");
}

#[test]
fn a_bounded_queue_stays_refused_by_name() {
    assert_eq!(
        rejected("main {\n    mut queue<int, size 2> window ← empty\n    window.append(3)\n}",),
        "queue or stack type"
    );
}
