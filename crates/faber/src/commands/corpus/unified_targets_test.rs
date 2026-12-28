use super::{RefusalClass, TargetPrep, decode_clif_child_status};

#[test]
fn child_setup_status_is_distinct_from_user_exit_and_preserves_refusals() {
    // The running marker means the process exit, including 125, belongs to the program.
    assert!(decode_clif_child_status(b"running").is_none());
    assert!(matches!(
        decode_clif_child_status(
            br#"{"kind":"failed","phase":"setup","diagnostics":"setup failed"}"#
        ),
        Some(TargetPrep::Failed { phase: "setup", .. })
    ));
    assert!(matches!(
        decode_clif_child_status(
            br#"{"kind":"refused","phase":"jit","class":"not-yet","diagnostics":"declined"}"#
        ),
        Some(TargetPrep::Refused {
            phase: "jit",
            class: RefusalClass::NotYet,
            ..
        })
    ));
}
