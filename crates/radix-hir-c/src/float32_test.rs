//! `f32` (binary32, goal unit C7): the width rides the class, a `float` cell
//! rounds per operation, and the display, methods and list family are the f32
//! ones.

use crate::test_support::emitted;

#[test]
fn a_binary32_list_lift_uses_the_runner_promoted_display() {
    let code =
        emitted("main {\n    let list<f32> xs ← [0.1, 0.2]\n    print xs\n    print xs + xs\n}");
    assert!(
        code.contains("faber_list_f32_show(faber_a, l_xs)"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_f32_show_as_float(faber_a, faber_list_f32_add_lift_pair"),
        "{code}"
    );
}

