//! C emission of authored name-hole and wildcard discard bindings.

use crate::test_support::{inline, program};

#[test]
fn positional_name_holes_preserve_and_discard_their_initializers() {
    let source = inline(
        "fn ignored(float ?) → float { return 1.0 }\n\
         main {\n\
             let float ? ← 7.0\n\
             let size ? ← 6\n\
             let _ closure ← float ? ∴ 2.0\n\
             let [?, middle, ?] ← [1, 2, 3]\n\
             mut int count ← 0\n\
             for from [4, 5] ? {\n\
                 count ← count + 1\n\
             }\n\
             print ignored(9.0), closure(1.0), middle, count\n\
         }",
    );
    let code = program("name-hole.fab", &source);
    assert!(
        code.contains("(void)"),
        "discarded values must be evaluated: {code}"
    );
    assert!(
        code.contains("f_ignored"),
        "the name-hole parameter must emit: {code}"
    );
}

#[test]
fn discarded_name_hole_call_keeps_its_effect() {
    let code = program(
        "discarded-call.fab",
        &inline(
            "fn value() → int { return 7 }\n\
             main {\n\
                 let int ? ← value()\n\
             }",
        ),
    );
    assert!(code.contains("(void)f_value();"), "{code}");
}
