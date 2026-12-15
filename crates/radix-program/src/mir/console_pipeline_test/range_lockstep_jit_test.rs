use super::return_shape_test::corpus_body;
use super::*;
#[test]
fn static_entry_intermediate_overflow_traps_in_jit() {
    const CASES: [&str; 3] = [
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-start-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-step-overflow/main.fab"
        ),
    ];
    for case in CASES {
        assert_eq!(trap_output(corpus_body(case), "en", "integer overflow"), "");
    }
}
#[test]
fn mismatched_ranges_trap_before_jit_body() {
    const CASES: [(&str, &str, &str); 6] = [
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-empty.fab"
            ),
            "en",
            "",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-empty-later.fab"
            ),
            "en",
            "",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-full-carrier.fab"
            ),
            "en",
            "",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-la/invalid-dynamic-lockstep-length.fab"
            ),
            "la",
            "",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-carried-aligned-length.fab"
            ),
            "en",
            "bound 9\nbound 2\n",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-length.fab"
            ),
            "en",
            "bound 10\nbound 0\nstep 3\nbound 3\nstep 1\nbound 0\nstep 2\n",
        ),
    ];
    for (case, locale, expected) in CASES {
        assert_eq!(
            trap_output(
                corpus_body(case),
                locale,
                "iteration sources must have equal length"
            ),
            expected
        );
    }
}
