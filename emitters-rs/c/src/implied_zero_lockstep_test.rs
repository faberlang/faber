//! Implied-zero lockstep heads on C, driven through the real pipeline.
//!
//! Range-led lockstep reductions settle on their identities over empty implied
//! member sets, a lockstep head beside a head of another literal extent is
//! refused before emission, aligned heads walk their pairs, and a bodyless
//! reduction validates a dynamic written step on an empty walk. Every case
//! reports through `assert` or the process status, so it runs without a
//! console contract.

use crate::test_support::{compile_c, inline, program, run_c_failure_status, run_c_output};

fn runs_cleanly(body: &str) {
    let run = run_c_output(&program("implied-zero-lockstep.fab", &inline(body)));
    assert!(
        run.status.success(),
        "generated C program failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Range-led lockstep reductions walk aligned implied member sets: a negative
/// bound on either axis holds nothing and the reduction settles on its
/// identity without evaluating the body, and an inclusive zero bound on both
/// axes holds the single pair `(0, 0)`. `first` takes a predicate here.
#[test]
fn implied_zero_lockstep_reductions_settle_on_their_identities_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   let int negative ← -2\n\
         \x20   assert (reduce via sum exclusive 3 with exclusive 3 let i with j { return i + j }) ≡ 6\n\
         \x20   assert (reduce via sum exclusive negative with exclusive 0 let i with j { return 1 / (i - j) }) ≡ 0\n\
         \x20   assert (reduce via sum exclusive 0 with exclusive negative let i with j { return 1 / (i - j) }) ≡ 0\n\
         \x20   assert (reduce via product inclusive -1 with inclusive negative let i with j { return 0 }) ≡ 1\n\
         \x20   assert (reduce via count exclusive negative with exclusive 0 let i with j { return true }) ≡ 0\n\
         \x20   assert (reduce via all exclusive negative with exclusive 0 let i with j { return 1 / i ≻ 0 })\n\
         \x20   assert (reduce via any inclusive negative with inclusive -3 let i with j { return true }) ≡ false\n\
         \x20   assert (reduce via first inclusive 0 with inclusive 0 let i with j { return i ≡ 0 }) ⊭ none\n\
         }",
    );
}

/// An explicit descending companion keeps its direction beside an ascending
/// implied head: the members pair by index as `(0, 3)`, `(1, 2)`, `(2, 1)`.
#[test]
fn lockstep_reductions_pair_an_implied_head_with_a_descending_companion_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   assert (reduce via sum exclusive 3 with 3 … 1 let i with j { return i * j }) ≡ 4\n\
         \x20   assert (reduce via sum exclusive 3 with 3 … 1 let i with j { return i * 10 + j }) ≡ 36\n\
         }",
    );
}

/// Lockstep heads must hold the same literal extent: an empty implied head
/// beside a head with members is refused before emission with `E0924`, in a
/// loop head and in a reduction head alike. Two empty heads, a dynamic stride
/// among them, walk nothing; aligned heads walk their pairs, and a stepped
/// implied head pairs by index with a stepped descending companion.
#[test]
fn empty_implied_lockstep_head_beside_a_member_head_is_refused() {
    for head in [
        "exclusive 0 with exclusive 2",
        "inclusive -1 with inclusive 6",
        "exclusive -3 with 0 ‥ -3",
        "exclusive 0 with inclusive 0",
    ] {
        let sources = [
            (
                "loop",
                format!("main {{ for {head} let i with j {{ let int x ← i + j }} }}"),
            ),
            (
                "reduction",
                format!(
                    "main {{ let int x ← (reduce via sum {head} let i with j {{ return i + j }}) }}"
                ),
            ),
        ];
        for (name, source) in sources {
            let result = compile_c(
                &format!("empty-lockstep-mismatch-{name}.fab"),
                &inline(&source),
            );
            assert!(result.output.is_none(), "{head}: {source}");
            assert!(
                result.diagnostics.iter().any(|d| d.code == Some("E0924")),
                "{head}: {source}: {:?}",
                result.diagnostics
            );
        }
    }
    runs_cleanly(
        "fn stride() → int { return 1 }\n\
         main {\n\
         \x20   for exclusive -1 step stride() with exclusive 0 let i with j { let int x ← 1 / (i - j) }\n\
         \x20   mut list<int> seen ← []\n\
         \x20   for exclusive 2 with inclusive 1 let i with j { seen.append(i * 10 + j) }\n\
         \x20   assert seen.length() ≡ 2\n\
         \x20   assert seen[0] ≡ 0\n\
         \x20   assert seen[1] ≡ 11\n\
         \x20   for exclusive 5 step 2 with 10 … 0 step 5 let i with j { seen.append(i * 10 + j) }\n\
         \x20   assert seen.length() ≡ 5\n\
         \x20   assert seen[2] ≡ 10\n\
         \x20   assert seen[3] ≡ 25\n\
         \x20   assert seen[4] ≡ 40\n\
         }",
    );
}

/// A bodyless reduction validates a dynamic written step at entry, before the
/// empty walk: a zero or negative stride traps even when the bound holds no
/// member.
#[test]
fn bodyless_empty_reductions_validate_a_dynamic_written_step() {
    for (head, bound, step) in [("exclusive", 0, 0), ("inclusive", -1, -2)] {
        let source = format!(
            "main {{\n    let int bound ← {bound}\n    let int stride ← {step}\n    let int x ← (reduce via sum {head} bound step stride)\n}}"
        );
        let (code, stderr) = run_c_failure_status(&source);
        assert_eq!(code, 70, "{head} {bound} step {step}: {stderr}");
        assert!(
            stderr.contains("range step must be positive"),
            "{head} {bound} step {step}: {stderr}"
        );
    }
}
