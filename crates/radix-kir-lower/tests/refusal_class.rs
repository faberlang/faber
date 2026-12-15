//! Every lowering refusal carries its class: a construct the lowering can
//! never express is [`RefusalClass::Impossible`], work not done yet is
//! [`RefusalClass::NotYet`], and a broken lowering invariant is
//! [`RefusalClass::Internal`].

use radix_kir::{KernelTier, Target};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::RefusalClass;
use radix_kir_lower::recipes::lower_plan;
use radix_kir_lower::records::record_from_layout;
use radix_lexer::Symbol;
use radix_mir::{MirDeviceViewElement, MirScalarLayout, MirStructField, MirStructLayout};

/// A one-field record layout with the stated byte shape and carrier.
fn one_field_layout(
    offset: u32,
    size: u32,
    align: u32,
    element: MirDeviceViewElement,
) -> MirStructLayout {
    MirStructLayout {
        fields: vec![MirStructField {
            name: Symbol(0),
            offset,
            size,
            align,
            element,
            nested_layout: None,
            nested_def: None,
        }],
        size: offset + size,
        align,
    }
}

#[test]
fn a_record_field_kir_can_never_express_is_impossible() {
    // An i128 field: the layout is fine for the host, and
    // KIR's scalar set has no i128, so no KIR record can ever carry it.
    let layout = one_field_layout(
        0,
        16,
        16,
        MirDeviceViewElement::Scalar(MirScalarLayout::I128),
    );
    let error = record_from_layout("block", &layout, &["wide"]).unwrap_err();
    assert!(matches!(error, LowerError::RecordField { .. }));
    assert_eq!(error.class(), RefusalClass::Impossible);
}

#[test]
fn a_name_list_that_does_not_match_the_layout_is_internal() {
    // `record_from_layout` takes one name per layout field; the caller broke
    // the contract, so the refusal is not a feature gap.
    let layout = one_field_layout(0, 4, 4, MirDeviceViewElement::Scalar(MirScalarLayout::F32));
    let error = record_from_layout("r", &layout, &["x", "y"]).unwrap_err();
    assert!(matches!(error, LowerError::RecordField { .. }));
    assert_eq!(error.class(), RefusalClass::Internal);
}

#[test]
fn a_plan_nothing_lowered_yet_is_not_yet() {
    for target in Target::builtins() {
        let error = lower_plan(
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Default,
        )
        .expect_err("nothing is lowered yet");
        assert_eq!(
            error,
            LowerError::NotYet {
                recipe: "elementwise"
            }
        );
        assert_eq!(error.class(), RefusalClass::NotYet);
    }
}
