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
