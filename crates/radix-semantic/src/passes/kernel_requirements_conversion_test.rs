#![cfg(feature = "private-tests")]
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

#[test]
fn guarded_split_k_division_has_portable_intermediates() {
    let case =
        include_str!("../../../../corpus/behavior/kernel-requirements/guarded-split-k/main.fab");
    let fixture = analyze_en(case.split_once("+++ faber\n").unwrap().1);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for target in Target::DEVICE_TARGETS {
        let row = target_row(&fixture, "repro", target);
        assert!(
            !row.failures.iter().any(|f| matches!(
                f,
                KernelRequirementFailure::IntermediateOutOfRange { .. }
                    | KernelRequirementFailure::UnsupportedIntegerRange { .. }
                    | KernelRequirementFailure::DivideByZeroPossible { .. }
            )),
            "{target:?}: {:?}",
            row.failures
        );
    }
}

#[test]
fn split_k_unproven_zero_and_overflow_remain_failures() {
    let source = r#"
@ public
kernel zero<size Out, size Groups, size KParts>(tensor<f32, [Out, Groups]> scales, mut tensor<f32, [Out, KParts]> partials) → void {
    assert Groups ∈ 1 … 65536 and KParts ∈ 1 … 256 panic "invalid geometry"
    for from partials at [row, part] thread lane let ? {
        let i32 n_groups ← Groups ↦ i32
        let i32 k_parts ← KParts ↦ i32
        let i32 g_start ← part ↦ i32
        let i32 n_steps ← (n_groups - 1 - g_start) / (k_parts - 1) + 1
        partials[[row, part]] ← scales[[row, n_steps]]
    }
}
@ public
kernel overflow<size Out, size Groups, size KParts>(tensor<f32, [Out, Groups]> scales, mut tensor<f32, [Out, KParts]> partials) → void {
    assert Groups ∈ 1 … 65536 and KParts ∈ 1 … 256 panic "invalid geometry"
    for from partials at [row, part] thread lane let ? {
        let i32 k_parts ← KParts ↦ i32
        if k_parts ≻ 0 {
            partials[[row, part]] ← scales[[row, (5000000000 / k_parts) + 1]]
        }
    }
}
main {}
"#;
    let fixture = analyze_en(source);
    for target in Target::DEVICE_TARGETS {
        let zero = target_row(&fixture, "zero", target);
        assert!(
            zero.failures
                .iter()
                .any(|f| matches!(f, KernelRequirementFailure::DivideByZeroPossible { .. })),
            "{target:?}: {:?}",
            zero.failures
        );
    }
    let overflow = target_row(&fixture, "overflow", Target::MirAmd);
    assert!(
        overflow.failures.iter().any(|f| matches!(
            f,
            KernelRequirementFailure::IntermediateOutOfRange { .. }
                | KernelRequirementFailure::UnsupportedIntegerRange { .. }
        )),
        "{:?}",
        overflow.failures
    );
    let zero_offset = source
        .find("(n_groups - 1 - g_start) / (k_parts - 1)")
        .unwrap();
    assert!(
        fixture.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::KernelExtentUnproven)
            && d.span.start as usize <= zero_offset
            && d.span.end as usize > zero_offset),
        "{:?}",
        fixture.diagnostics
    );
    let overflow_offset = source.find("5000000000").unwrap();
    assert!(
        fixture.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::KernelExtentUnproven)
            && d.span.start as usize <= overflow_offset
            && d.span.end as usize > overflow_offset),
        "{:?}",
        fixture.diagnostics
    );
}
