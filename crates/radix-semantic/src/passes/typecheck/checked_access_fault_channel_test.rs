//! A failable checked access delivers through an enclosing built-in fault-family
//! channel: the row's failure family (`MapFault` for a keyed read, else
//! `IndexFault`) becomes the site's error type, so the raise selects the exact
//! payload-free variant. Any other sink keeps the `textus` channel.

use radix_diagnostics::{DiagnosticArg, DiagnosticId};

#[test]
fn enclosing_family_channel_accepts_the_checked_read() {
    let unit = crate::test_support::analyze_ok_la(
        "functio f(lista<signatus> xs) → signatus ⇥ IndexFault {\n    redde xs.apud(1)\n}\n",
    );
    assert!(unit.success());
    let _ = crate::test_support::analyze_ok_la(
        "functio g(tabula<textus, signatus> m) → signatus ⇥ MapFault {\n    redde m.apud(\"k\")\n}\n",
    );
    let _ = crate::test_support::analyze_ok_la(
        "functio h(textus s) → textus ⇥ IndexFault {\n    redde s.apud(0)\n}\n",
    );
    // Bare `ascii` is text, so its checked read rides the same family channel.
    let _ = crate::test_support::analyze_ok_la(
        "functio k(ascii s) → ascii[1] ⇥ IndexFault {\n    redde s.apud(0)\n}\n",
    );
}

#[test]
fn enclosing_text_channel_still_carries_the_checked_read() {
    let _ = crate::test_support::analyze_ok_la(
        "functio f(lista<signatus> xs) → signatus ⇥ textus {\n    redde xs.apud(1)\n}\n",
    );
}

#[test]
fn a_family_channel_of_the_other_family_refuses_the_checked_read() {
    crate::test_support::assert_rejects_with_id_and_args_la(
        "functio f(lista<signatus> xs) → signatus ⇥ MapFault {\n    redde xs.apud(1)\n}\n",
        DiagnosticId::FailableCallConversionAbsent,
        &[
            DiagnosticArg::new("source", "textus"),
            DiagnosticArg::new("destination", "MapFault"),
        ],
    );
}

#[test]
fn slice_row_in_index_fault_function_takes_the_family_channel() {
    let unit = crate::test_support::analyze_ok_la(
        "functio f(lista<signatus> xs) → lista<signatus> ⇥ IndexFault {
    redde xs.sectio(0, 1)
}
",
    );
    assert!(unit.success());
    // A bare `ascii` window rides the same family channel as `textus`.
    let _ = crate::test_support::analyze_ok_la(
        "functio f(ascii s) → textus ⇥ IndexFault {\n    redde s.sectio(0, 1)\n}\n",
    );
    crate::test_support::assert_rejects_with_id_and_args_la(
        "functio f(lista<signatus> xs) → lista<signatus> ⇥ MapFault {
    redde xs.sectio(0, 1)
}
",
        DiagnosticId::FailableCallConversionAbsent,
        &[
            DiagnosticArg::new("source", "textus"),
            DiagnosticArg::new("destination", "MapFault"),
        ],
    );
}
