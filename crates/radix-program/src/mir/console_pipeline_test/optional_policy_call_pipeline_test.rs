#![cfg(feature = "private-tests")]
//! An optional policy integer passed to a same-width optional integer parameter
//! (`saturating<u8> ∪ none` into `u8 ∪ none`) through semantic analysis, MIR
//! lowering, MIR validation and CLIF object emission.

use super::optional_tensor_shape_pipeline_test::case_body;
use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir::MirStatementKind;

/// The call acceptance ladder must see the whole nullable pair: the same-width
/// optional integer store rule lives in assignability, and a payload-only pair
/// (`saturating<u8>` against `u8`) is refused as a call argument mismatch.
#[test]
fn optional_policy_integer_call_argument_validates_and_emits() {
    let case = include_str!(
        "../../../../../corpus/reference/concept/store-policy/optional-policy-store.fab"
    );
    let source = case_body(case);
    with_lowered_case_mode_and_interner(&source, "en", false, false, |validated, interner| {
        let program = validated.program();
        let forward_opt = program
            .functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|name| interner.resolve(name) == "forward_opt")
            })
            .expect("forward_opt definition");
        let calls_forward_opt = program.functions.iter().any(|function| {
            function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::Call { callee, .. } if super::calls_function(callee, forward_opt)
                    )
                })
        });
        assert!(calls_forward_opt, "fixture must call forward_opt directly");
        let object =
            radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}
