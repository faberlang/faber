//! Checked HIR to validated MIR: bottom has no success destination.

use super::failable_copy_test::{function_named, lower_case};
use super::*;

#[test]
fn never_call_preserves_error_edges_but_has_no_success_storage() {
    let case = lower_case(include_str!("../../../../corpus/behavior/never/two-channel-calls/main.fab"));
    let nested = function_named(&case, "nested");
    assert!(nested.blocks.iter().any(|block| {
        matches!(block.terminator.kind, MirTerminatorKind::Unreachable)
            && block
                .statements
                .iter()
                .any(|stmt| matches!(stmt.kind, MirStatementKind::Call { destination: None, .. }))
    }));
    for name in ["recover", "propagate", "ordinary"] {
        let function = function_named(&case, name);
        let calls = function
            .blocks
            .iter()
            .filter_map(|block| match &block.terminator.kind {
                MirTerminatorKind::TryCall { destination, ok_block, error_block, .. } => {
                    Some((destination, ok_block, error_block))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let [(destination, ok_block, error_block)] = calls.as_slice() else {
            panic!("{name} must contain one failable call, got {calls:?}");
        };
        assert!(destination.is_none(), "{name}");
        assert_ne!(ok_block, error_block, "{name}");
        let success = function
            .blocks
            .iter()
            .find(|block| block.id == **ok_block)
            .unwrap();
        assert!(success.statements.is_empty());
        assert!(matches!(success.terminator.kind, MirTerminatorKind::Unreachable));
        let error = function
            .blocks
            .iter()
            .find(|block| block.id == **error_block)
            .unwrap();
        if name == "recover" {
            assert!(matches!(error.terminator.kind, MirTerminatorKind::Goto(_)));
            assert!(
                function
                    .blocks
                    .iter()
                    .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_))))
            );
        } else {
            assert!(matches!(error.terminator.kind, MirTerminatorKind::ReturnError(_)));
        }
    }
}

#[test]
fn generic_never_channel_is_infallible_after_specialization() {
    let case = lower_case(
        "+++ faber\n\
         fn get<E>(list<E> items) → int ⇥ E { return 3 }\n\
         fn direct(list<never> items) → int { return get(items) }\n\
         fn explicit(list<never> items) → int { return get<never>(items) }\n\
         fn inhabited(list<string> items) → int ⇥ string { return get(items) }\n\
         fn generic_default<E>(list<E> items) → int { return get(items) ⊥ 2 }\n\
         fn empty_default(list<never> items) → int { return generic_default(items) }\n",
    );
    for name in ["direct", "explicit", "generic_default", "empty_default"] {
        let function = function_named(&case, name);
        assert!(function.error_ty.is_none(), "{name}");
        assert!(
            function.blocks.iter().any(|block| block
                .statements
                .iter()
                .any(|stmt| matches!(stmt.kind, MirStatementKind::Call { .. }))),
            "{name}"
        );
        assert!(
            function
                .blocks
                .iter()
                .all(|block| !matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. })),
            "{name}"
        );
    }
    let function = function_named(&case, "inhabited");
    assert!(function.error_ty.is_some());
    assert!(
        function
            .blocks
            .iter()
            .any(|block| matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. }))
    );
}
