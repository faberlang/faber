#![cfg(feature = "private-tests")]
//! Mutable optional parameters retain their access mode through source-to-MIR lowering.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir::MirParamMode;

#[test]
fn optional_mut_record_parameter_is_copy_out() {
    let source =
        include_str!("../../../../../corpus/behavior/optional/mut-record-writeback/main.fab");
    let source = super::optional_tensor_shape_pipeline_test::case_body(source);
    with_lowered_case_mode_and_interner(&source, "en", false, true, |validated, interner| {
        let function = validated
            .program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|name| interner.resolve(name) == "put"))
            .expect("put");
        assert_eq!(function.params[0].mode, MirParamMode::MutRef);
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits mutable optional call");
    });
}
