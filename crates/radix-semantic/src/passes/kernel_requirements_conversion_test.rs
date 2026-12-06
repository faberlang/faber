use super::*;

#[test]
fn explicit_integer_conversion_preserves_only_fitting_ranges() {
    let fixture = analyze_en(
        r"
@ kernel
fn fitting(tensor<f32, [256, 256]> src, mut tensor<f32, [256, 256]> dst) → void {
    for from dst at [r, j] thread lane let value {
        let trapping<i32, 0 ‥ 256> jj ← j ↦ i32
        dst[[r, j]] ← src[[r, jj / 8]] + value
    }
}
@ kernel
fn nonfitting(tensor<f32, [256]> src, mut tensor<f32, [256]> dst) → void {
    for from dst at [j] thread lane let value {
        let trapping<i32, 0 ‥ 256> index ← (j ↦ wrapping<i8>) ↦ i32
        dst[[j]] ← src[[index]] + value
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let fitting = target_row(&fixture, "fitting", Target::MirMetal);
    assert!(fitting.admitted, "{:?}", fitting.failures);
    assert!(fitting.trapping_stores.is_empty(), "{fitting:?}");
    let nonfitting = target_row(&fixture, "nonfitting", Target::MirMetal);
    assert!(!nonfitting.trapping_stores.is_empty(), "{nonfitting:?}");
}

#[test]
fn explicit_lane_conversion_keeps_address_arithmetic_in_range() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn scale(tensor<f32, [4096, 16]> partials, tensor<f32, [4096, 128]> scales, mut tensor<f32, [4096, 16]> out, trapping<i32, 1 … 4096> block_rows) → void {
    for from partials at [row, part] thread lane let value {
        let i32 sr ← (row ↦ i32) / block_rows
        out[[row, part]] ← value * scales[[sr, part]]
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for target in Target::DEVICE_TARGETS {
        let row = target_row(&fixture, "scale", target);
        assert!(
            !row.failures.iter().any(|f| matches!(
                f,
                KernelRequirementFailure::IntermediateOutOfRange { .. }
                    | KernelRequirementFailure::UnsupportedIntegerRange { .. }
            )),
            "{target:?}: {:?}",
            row.failures
        );
    }
}
