//! Issue #2600 / #2491: The 9 failable scalar arithmetic methods
//! (`divisa`/`divida`, `modulata`/`modula`, `potentia`, `sinistrata`/`sinistra`,
//! `dextrata`/`dextra`) require an error handler (`⇥ textus`, `fac ... cape`,
//! or `⊥`) on every supported numeric receiver type, while `addita`/`adde`,
//! `subtracta`/`subtrahe`, and `multiplicata`/`multiplica` remain infallible.

use crate::test_support;

const REQUIRES_HANDLER: &str = "failable_call_requires_handler";

#[test]
fn potentia_requires_handler_across_scalar_receivers_la() {
    for (ty, arg) in [
        ("numerus", "2"),
        ("i32", "2"),
        ("u8", "2"),
        ("modulus<u8>", "2"),
        ("modulus<u64>", "2"),
        ("saturatus<u8>", "2"),
        ("inf", "2"),
        ("fractus", "2.0"),
        ("f32", "2.0"),
    ] {
        test_support::assert_rejects_with_issue_la(
            &format!("functio f({ty} x) → {ty} {{ redde x.potentia({arg}) }}"),
            REQUIRES_HANDLER,
        );
    }
}

#[test]
fn div_mod_methods_require_handler_across_scalar_receivers_la() {
    for ty in ["numerus", "i32", "u8", "inf", "modulus<u8>"] {
        for method in ["divisa", "modulata"] {
            test_support::assert_rejects_with_issue_la(
                &format!("functio f({ty} x, {ty} y) → {ty} {{ redde x.{method}(y) }}"),
                REQUIRES_HANDLER,
            );
        }
        for method in ["divida", "modula"] {
            test_support::assert_rejects_with_issue_la(
                &format!("functio f(varia {ty} x, {ty} y) {{ x.{method}(y) }}"),
                REQUIRES_HANDLER,
            );
        }
    }
}

#[test]
fn shift_methods_require_handler_across_integer_and_modular_receivers_la() {
    for ty in ["numerus", "i32", "u8", "modulus<u8>", "modulus<u64>"] {
        for method in ["sinistrata", "dextrata"] {
            test_support::assert_rejects_with_issue_la(
                &format!("functio f({ty} x) → {ty} {{ redde x.{method}(1) }}"),
                REQUIRES_HANDLER,
            );
        }
        for method in ["sinistra", "dextra"] {
            test_support::assert_rejects_with_issue_la(
                &format!("functio f(varia {ty} x) {{ x.{method}(1) }}"),
                REQUIRES_HANDLER,
            );
        }
    }
}

#[test]
fn add_sub_mul_methods_remain_infallible_across_scalar_receivers_la() {
    for (ty, arg) in [
        ("numerus", "1"),
        ("i32", "1"),
        ("u8", "1"),
        ("inf", "1"),
        ("modulus<u8>", "1"),
        ("fractus", "1.0"),
    ] {
        for method in ["addita", "subtracta", "multiplicata"] {
            test_support::assert_accepts_la(&format!(
                "functio f({ty} x) → {ty} {{ redde x.{method}({arg}) }}"
            ));
        }
        for method in ["adde", "subtrahe", "multiplica"] {
            test_support::assert_accepts_la(&format!(
                "functio f(varia {ty} x) {{ x.{method}({arg}) }}"
            ));
        }
    }
}

#[test]
fn failable_scalar_arith_methods_accept_error_channel_or_default_la() {
    test_support::assert_accepts_la("functio p(inf x) → inf ⇥ textus { redde x.potentia(2) }");
    test_support::assert_accepts_la("functio p_def(inf x) → inf { redde x.potentia(2) ⊥ 0 }");
    test_support::assert_accepts_la(
        "functio s_def(modulus<u8> x) → modulus<u8> { redde x.sinistrata(8) ⊥ 0 }",
    );
    test_support::assert_accepts_la(
        "functio d_cap(modulus<u8> x) → modulus<u8> { fac { redde x.dextrata(8) } cape err { redde 0 } }",
    );
}
