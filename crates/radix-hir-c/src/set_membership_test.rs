//! Narrow inferred integer members reach C set membership at the set's carrier.
//!
//! The range rule types `x % 400009` as `u32`, but the set stores `int`
//! (`i64`). Typecheck retypes the member to the element slot, so the C emitter
//! builds one `faber_set_i64_has` call over an `int64_t` member instead of
//! refusing the narrowed member as an element of another class.

use crate::test_support::{emitted, run_c};

const NARROWED_MEMBER: &str = r#"fn pull() → int {
    return 987654
}
main {
    let set<int> seen ← [1, 2, 3]
    print pull() % 400009 ∈ seen
    print pull() % 400009 ∉ seen
}"#;

#[test]
fn narrowed_integer_member_calls_the_i64_set_helper() {
    let code = emitted(NARROWED_MEMBER);
    assert_eq!(
        code.matches("faber_set_i64_has(").count(),
        2,
        "both memberships must test through the i64 set helper:\n{code}"
    );
    assert!(
        code.contains("(!(faber_set_i64_has("),
        "the negated form is the complement of one contains call:\n{code}"
    );
    assert!(
        !code.contains("uint32_t"),
        "the member must not carry its narrowed u32 source carrier into the set call:\n{code}"
    );
}

#[test]
fn narrowed_integer_member_runs_and_answers_containment() {
    // 987654 % 400009 = 187636, which is not in {1, 2, 3}.
    assert_eq!(run_c(NARROWED_MEMBER), "false\ntrue\n");
}

const SET_RELATIONS: &str = r#"fn trace_set(string tag, list<int> items) → set<int> {
    print tag
    return items ↦ set<int>
}
main {
    let set<int> small ← [1, 2]
    let set<int> big ← [1, 2, 3]
    let set<int> same ← [2, 1]
    let set<int> none ← empty
    print small.subset(big), small.subseteq(big), big.supset(small), big.supseteq(small)
    print small.subset(same), small.subseteq(same), small.supset(same), small.supseteq(same)
    print none.subset(small), none.subseteq(small), none.subset(none), none.subseteq(none)
    print trace_set("L", [1, 2, 3]).supset(trace_set("R", [1, 2]))
}"#;

#[test]
fn set_inclusion_methods_emit_helpers_and_preserve_single_eval_order() {
    let code = emitted(SET_RELATIONS);
    assert!(
        code.contains("faber_set_i64_is_strict_subset("),
        "strict relations must call the strict set helper:\n{code}"
    );
    assert!(
        code.contains("faber_set_i64_is_subset("),
        "inclusive relations must call the inclusive set helper:\n{code}"
    );
    assert_eq!(
        run_c(SET_RELATIONS),
        "true true true true\nfalse true false true\ntrue true false true\nL\nR\ntrue\n"
    );
}

const RANGE_RELATIONS: &str = r#"fn trace_range(string tag, int lo, int hi) → range<int> {
    print tag
    return lo ‥ hi
}
main {
    let range<int> half_open ← 1 ‥ 5
    let range<int> closed ← 1 … 4
    let range<int> outer ← 0 ‥ 10
    let range<int> desc ← 5 ‥ 1
    let range<int> empty_a ← 0 ‥ 0
    let range<int> empty_b ← 7 ‥ 7
    print half_open ⊂ closed, half_open ⊆ closed, half_open ⊃ closed, half_open ⊇ closed
    print half_open ⊂ outer, half_open ⊆ outer, outer ⊃ half_open, outer ⊇ half_open
    print desc ⊆ (2 … 5), (2 … 5) ⊆ desc, desc ⊂ (2 … 5)
    print empty_a ⊂ empty_b, empty_a ⊆ empty_b, empty_a ⊂ closed, closed ⊆ empty_a
    print trace_range("L", 1, 5).subset(trace_range("R", 0, 10))
}"#;

#[test]
fn range_inclusion_emits_helpers_and_executes_exact_point_set_semantics() {
    let code = emitted(RANGE_RELATIONS);
    assert!(code.contains("faber_range_subset("), "{code}");
    assert!(code.contains("faber_range_subseteq("), "{code}");
    assert!(code.contains("faber_range_supset("), "{code}");
    assert!(code.contains("faber_range_supseteq("), "{code}");
    assert_eq!(
        run_c(RANGE_RELATIONS),
        "false true false true\ntrue true true true\ntrue true false\nfalse true true false\nL\nR\ntrue\n"
    );
}
