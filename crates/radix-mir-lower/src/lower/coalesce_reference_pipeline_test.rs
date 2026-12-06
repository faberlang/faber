//! Reference coalescing examples must reach validated MIR on the CLIF path.

use super::byte_slice_view_pipeline_test::{case_body, with_lowered_case};

#[test]
fn reference_coalesce_cases_reach_validated_mir() {
    for source in [
        include_str!("../../../../corpus/reference/keyword/sponte/call-defaults.fab"),
        include_str!("../../../../corpus/reference/operator-group/vel/vel.fab"),
        include_str!("../../../../corpus/behavior/optional/bare-and-defaulted-parameters/main.fab"),
    ] {
        with_lowered_case(case_body(source), "en", true, |_, _| {});
    }
}
