//! Mixed collection and range lockstep heads on the C walk.

use crate::test_support::emitted;

/// A dynamic implied or explicit range beside a list, in either order and with
/// a third source, validates its authored step, then compares lengths, before
/// the body; each source entry is evaluated exactly once in authored order.
#[test]
fn mixed_lockstep_checks_steps_then_lengths_before_the_body_in_either_order() {
    let prelude = "fn bound() → int { print 11\n return 2 }\nfn cap() → int { print 22\n return 3 }\nfn stride() → int { print 33\n return 1 }\nfn items() → list<int> { print 44\n return [7, 8] }\n";
    for (head, binders, entries) in [
        (
            "exclusive bound() step stride() with items()",
            "i with j",
            ["bound", "stride", "items"].as_slice(),
        ),
        (
            "from items() with exclusive bound() step stride()",
            "j with i",
            ["items", "bound", "stride"].as_slice(),
        ),
        (
            "exclusive bound() with items() with inclusive cap()",
            "i with j with k",
            ["bound", "items", "cap"].as_slice(),
        ),
        (
            "from items() with 0 ‥ bound() with exclusive cap() step stride()",
            "j with i with k",
            ["items", "bound", "cap", "stride"].as_slice(),
        ),
    ] {
        let source =
            format!("{prelude}main {{\n    for {head} let {binders} {{ print 424242 }}\n}}");
        let code = emitted(&source);
        let mismatch = code
            .find("iteration sources must have equal length")
            .expect("length guard");
        let body = code.find("424242").expect("body marker");
        assert!(
            mismatch < body,
            "{head}: length guard must precede the body\n{code}"
        );
        if head.contains("step") {
            let step = code
                .find("range step must be positive")
                .expect("authored step check");
            assert!(
                step < mismatch,
                "{head}: step check must precede the length guard\n{code}"
            );
        }
        // Entry effects: once each, in authored order, all before the guard.
        // A user function is declared, defined and called as `f_<name>(`.
        let mut previous = 0;
        for name in entries {
            let calls: Vec<usize> = code
                .match_indices(&format!("f_{name}("))
                .filter(|(at, _)| {
                    let rest = &code[*at..];
                    !rest.starts_with(&format!("f_{name}(void)"))
                        && !rest.starts_with(&format!("f_{name}(faber_arena"))
                })
                .map(|(at, _)| at)
                .collect();
            assert_eq!(calls.len(), 1, "{head}: `{name}` entry runs once\n{code}");
            assert!(
                calls[0] < mismatch,
                "{head}: `{name}` entry precedes the guard\n{code}"
            );
            assert!(
                calls[0] > previous,
                "{head}: `{name}` entry follows the earlier entry\n{code}"
            );
            previous = calls[0];
        }
    }
}

/// A statically unequal mixed head is refused with `E0924` and its exact
/// lengths, while equal-empty and equal-nonempty heads still compile and keep
/// the length guard ahead of the body.
#[test]
fn mixed_lockstep_static_lengths_refuse_or_compile() {
    let result = crate::test_support::compile_c(
        "mixed-lockstep.fab",
        "main {\n    for exclusive 3 with [10, 20] let i with j { print 424242 }\n}",
    );
    assert!(result.output.is_none());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|d| d.code == Some("E0924"))
        .unwrap_or_else(|| panic!("expected E0924, got {:?}", result.diagnostics));
    let arg = |wanted: &str| {
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == wanted)
            .map_or_else(|| panic!("missing {wanted}"), |arg| arg.value.as_str())
    };
    assert_eq!(arg("expected"), "3");
    assert_eq!(arg("actual"), "2");
    for head in [
        "exclusive 0 with exclusive -3",
        "inclusive 0 with [10]",
        "exclusive 4 step 2 with [10, 20]",
        "range 2 ‥ 0 with [10, 20]",
    ] {
        let code = emitted(&format!(
            "main {{\n    for {head} let i with j {{ print 424242 }}\n}}"
        ));
        let mismatch = code
            .find("iteration sources must have equal length")
            .expect("length guard");
        let body = code.find("424242").expect("body marker");
        assert!(mismatch < body, "{head}\n{code}");
    }
}
