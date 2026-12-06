//! Shape checks on optional tensor parameters must read boxes without unwrapping.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;

#[test]
fn optional_tensor_shape_boundary_keeps_optional_boxes() {
    let case = include_str!("../../../../corpus/reference/type/tensor-runtime-shape/optional-tensor-boundary.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    with_lowered_case_mode_and_interner(source, "en", true, false, |validated, interner| {
        let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
            .expect("optional tensor shape checks emit on CLIF");
        let bridge = radix_mir_clif::abi::device::TENSOR_SHAPE_CHECK
            .name
            .as_bytes();
        assert!(
            object
                .bytes
                .windows(bridge.len())
                .any(|window| window == bridge),
            "fixture must emit shape checks"
        );
        let unwrap = radix_mir_clif::abi::OPT_BITS.name.as_bytes();
        assert!(
            !object
                .bytes
                .windows(unwrap.len())
                .any(|window| window == unwrap),
            "shape checks must not unwrap optional parameters"
        );
    });
}

#[test]
fn optional_tensor_shape_boundary_restores_ordinary_reads() {
    let case = include_str!("../../../../corpus/behavior/tensor/optional-shape-boundary/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    with_lowered_case_mode_and_interner(source, "en", true, false, |validated, interner| {
        let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
            .expect("optional tensor reads emit on CLIF");
        let unwrap = radix_mir_clif::abi::OPT_BITS.name.as_bytes();
        assert!(
            object
                .bytes
                .windows(unwrap.len())
                .any(|window| window == unwrap),
            "ordinary tensor reads still unwrap"
        );
    });
}
