#!/usr/bin/env bash
# Sourced helper: run a `cargo test <filter>` command and fail unless at least
# one test actually ran.
#
# `cargo test -p <crate> <name-filter>` exits 0 when the filter matches zero
# tests ("running 0 tests"), so a renamed test would turn its gate green
# without proving anything (defect audit design note). The guard requires a
# `test result: ok. N passed` line with N >= 1.
#
# Usage: run_tests_nonempty <command...>
# Prints the command's output, returns its exit status, and returns 1 with a
# message when the command passed but ran no test. The captured output stays in
# TEST_RAN_GUARD_OUTPUT for callers that assert more (for example an
# annotation line the test prints).

run_tests_nonempty() {
    local rc=0
    TEST_RAN_GUARD_OUTPUT="$("$@" 2>&1 | tee /dev/stderr)" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        return "$rc"
    fi
    if ! grep -Eq 'test result: ok\. [1-9][0-9]* passed' <<<"$TEST_RAN_GUARD_OUTPUT"; then
        echo "gate failed: '$*' passed but ran no tests (filter renamed or discovery broke)" >&2
        return 1
    fi
}
