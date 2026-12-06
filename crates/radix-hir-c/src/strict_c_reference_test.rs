//! Strict-host-compiler regressions for reference cases the C lane compiles.
//!
//! The nightly `edge-c` corpus route builds generated C with warnings fatal. These
//! cases were rejected there: the inf-literal parser emitted a spliced multi-line
//! statement expression, statement `if` bodies went out unbraced, `vector.length()`
//! printed an `int` through `PRId64`, a signed generic-parameter body compared its
//! narrow instance carrier against a wider constant (`-Wtype-limits`), and a list
//! window inside an arena-elided body referenced an undeclared `faber_a`.

use crate::test_support::{inline, program, run_c_output_with};

/// Strict flags the corpus C route uses, minus sanitizers and unused-variable noise.
const STRICT_FLAGS: &[&str] = &[
    "-pedantic",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wno-unused-variable",
];

#[test]
fn reference_cases_build_under_strict_c() {
    for (name, source) in [
        (
            "hex-u64.fab",
            include_str!("../../../corpus/reference/literal/numerus/hex-u64.fab"),
        ),
        (
            "inf-valor.fab",
            include_str!("../../../corpus/reference/operator-group/inf-valor/inf-valor.fab"),
        ),
        (
            "ranged-sugar-inf.fab",
            include_str!("../../../corpus/reference/operator-group/range/ranged-sugar-inf.fab"),
        ),
        (
            "integer-param-body.fab",
            include_str!("../../../corpus/reference/concept/signed-param/integer-param-body.fab"),
        ),
        (
            "rank-norm.fab",
            include_str!("../../../corpus/reference/type/tensor/rank-norm.fab"),
        ),
        (
            "lockstep-proven-length.fab",
            include_str!("../../../corpus/reference/keyword/itera/lockstep-proven-length.fab"),
        ),
    ] {
        let (_, body_and_oracle) = source
            .split_once("+++ faber\n")
            .expect("the corpus case has a Faber source section");
        let (body, oracle) = body_and_oracle
            .split_once("\n+++ text stdout\n")
            .expect("the corpus case declares its stdout");
        let code = program(name, &inline(body));

        // A backslash-newline splice hides a statement from gcc's indentation
        // analysis; the emitter keeps one-line statement expressions instead.
        assert!(!code.contains("\\\n"), "{name}: spliced line in {code}");
        // The parser's status check is braced, so nothing looks guarded by it.
        for line in code
            .lines()
            .filter(|line| line.contains("invalid inf literal"))
        {
            assert!(
                line.contains(") { faber_trap(\"invalid inf literal\"); }"),
                "{name}: unbraced literal check in {line}"
            );
        }
        // Every statement `if` is braced as well, so no body looks guarded by an
        // unbraced header (`-Wmisleading-indentation`) anywhere in the unit.
        for line in code.lines().filter(|line| line.contains("if (")) {
            assert!(line.contains('{'), "{name}: unbraced if header in {line}");
        }

        let run = run_c_output_with(&code, STRICT_FLAGS);
        assert!(
            run.status.success(),
            "{name} failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), oracle, "{name}");
    }
}

/// A vector's lane count is an `int64_t` `Value::Int`, not a narrow `int`, so the
/// `%` `PRId64` print specifier matches its argument.
#[test]
fn vector_length_prints_an_int64_argument() {
    let code = program(
        "vector-length.fab",
        &inline(
            "main {\n    let vf32[4] v ← [3.0, 4.0, 0.0, 0.0] ↦ vector<f32, [4]>\n    print v.length()\n}",
        ),
    );
    assert!(code.contains("; (int64_t)4; }))"), "{code}");
}

/// A signed generic-parameter body compares through the widened signed carrier,
/// never the instance's narrow C type: `small<signed I>` at `i8` spells an
/// `int64_t` operand against the `INT64_C` constant, so gcc's `-Wtype-limits`
/// finds no limited-range carrier to call always-true.
#[test]
fn a_signed_param_body_compares_through_the_wide_carrier() {
    let code = program(
        "signed-param-body.fab",
        &inline(
            "fn small<signed I>(I a) → bool {\n    return a ≼ 960\n}\nmain {\n    print small(1 ↦ i8)\n}",
        ),
    );
    assert!(code.contains("(((int64_t)p_a) <= INT64_C(960))"), "{code}");
}

/// A list window allocates a fresh list, so its function is not settled static and
/// keeps the arena parameter its slice helpers pass.
#[test]
fn a_list_window_keeps_the_arena_parameter() {
    let code = program(
        "list-window.fab",
        &inline(
            "fn pairs(list<i16> xs) → int {\n    let int n ← xs.length()\n    mut int total ← 0\n    for from xs[0 ‥ n - 1] with xs[1 ‥ n] let left with right {\n        total ← total + (left + right)\n    }\n    return total\n}\nmain {\n    print pairs([1, 4, 6])\n}",
        ),
    );
    assert!(code.contains("f_pairs(faber_arena *"), "{code}");
    assert!(code.contains("faber_list_i16_new(faber_a"), "{code}");
}

#[test]
fn range_head_reference_predicates_build_under_strict_c() {
    for (name, source) in [
        (
            "empty-predicate-identities-en.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/empty-predicate-identities.fab"
            ),
        ),
        (
            "range-head-sugar-en.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/range-head-sugar-en.fab"
            ),
        ),
        (
            "empty-predicate-identities-la.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-la/empty-predicate-identities.fab"
            ),
        ),
    ] {
        let (source, oracle) = source
            .split_once("\n+++ text stdout\n")
            .expect("the corpus case declares its stdout");
        let code = program(name, source);
        let run = run_c_output_with(&code, STRICT_FLAGS);
        assert!(
            run.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), oracle, "{name}");
    }
}

#[test]
fn range_predicate_terms_run_after_the_result_is_known() {
    for (op, comparison) in [("all", "≺"), ("any", "≻")] {
        let source = format!(
            "main {{ print reduce via {op} inclusive 2 let i {{ return 1 / (1 - i) {comparison} 0 }} }}"
        );
        let code = program("range-predicate-trap.fab", &inline(&source));
        let run = run_c_output_with(&code, STRICT_FLAGS);
        assert!(!run.status.success(), "{op} skipped the failing term");
        assert!(String::from_utf8_lossy(&run.stderr).contains("integer division failed"));
    }
}

#[test]
fn reference_policy_and_keyed_sort_build_under_strict_c() {
    for (name, source) in [
        (
            "bool-key.fab",
            include_str!("../../../corpus/reference/concept/sort-bool-key-en/bool-key.fab"),
        ),
        (
            "body-stable.fab",
            include_str!("../../../corpus/reference/concept/sort-body-stable/body-stable.fab"),
        ),
        (
            "optional-policy-store.fab",
            include_str!(
                "../../../corpus/reference/concept/store-policy/optional-policy-store.fab"
            ),
        ),
        (
            "inferred-slot-drops-policy.fab",
            include_str!(
                "../../../corpus/reference/concept/store-policy/inferred-slot-drops-policy.fab"
            ),
        ),
    ] {
        let (_, rest) = source.split_once("+++ faber\n").unwrap();
        let (_, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
        let code = program(name, source);
        let run = run_c_output_with(&code, STRICT_FLAGS);
        assert!(
            run.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), expected, "{name}");
    }
}
