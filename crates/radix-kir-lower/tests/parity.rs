//! Exercise the recipe harness independently of future recipe migrations.
//! Actual recipe entrypoints still refuse: smoke programs are built by hand,
//! never described as having passed the unimplemented MIR lowering.
mod common;
use common::parity::{DeviceResult, Output, Tolerance, check, check_lowered};
use radix_kir::build::expr::{add, group_size_x, group_x, lt, mul, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::{Determinism, KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_oracle::{Buffer, Execution, Memory};

fn smoke(determinism: Determinism, ty: ScalarType) -> Program {
    let target = Target::cranelift();
    let mut k = KernelBuilder::new("parity");
    let input = k.buffer("input", ty, Access::Read);
    let out = k.buffer("out", ty, Access::Write);
    let n = k.extent(&out, 0);
    let i = k.bind(add(mul(group_x(), group_size_x()), thread_x()));
    k.if_then(lt(i.clone(), n), |k| {
        k.store(out.at(i.clone()), input.load(i));
    });
    let mut p = ProgramBuilder::new("parity", &target, KernelTier::Default);
    p.determinism(determinism);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(4), Size::extent("out", 0).div_ceil(Size::lit(4))),
    );
    p.build()
}
fn memory() -> Memory {
    Memory::new()
        .with_buffer("input", Buffer::from_f32(&[0.25, 0.5, 1.0, 2.0, 4.0]))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 5))
        .with_extent("out", 0, 5)
}
fn copied(inputs: &Memory) -> DeviceResult {
    let mut m = inputs.clone();
    m.buffers
        .insert("out".into(), inputs.buffer("input").unwrap().clone());
    DeviceResult {
        memory: m,
        execution: Execution {
            lanes: 8,
            fault: None,
        },
    }
}

#[test]
fn bounded_comparisons_use_the_f64_oracle_and_reject_an_outlier() {
    let p = smoke(Determinism::Bounded, ScalarType::F32);
    for tolerance in [
        Tolerance::Bits,
        Tolerance::Reduction {
            n: 5,
            sum_abs: 7.75,
        },
        Tolerance::RouteAgreement { sum_abs: 7.75 },
    ] {
        let output = [Output {
            name: "out",
            tolerance: &[tolerance],
        }];
        check(
            &p,
            &Target::cranelift(),
            &ClifPrinter,
            &memory(),
            &output,
            |printed, inputs| {
                assert!(printed.artifact.text().is_some());
                Ok(copied(inputs))
            },
        )
        .unwrap();
        let error = check(
            &p,
            &Target::cranelift(),
            &ClifPrinter,
            &memory(),
            &output,
            |_, inputs| {
                let mut result = copied(inputs);
                result.memory.buffers.insert(
                    "out".into(),
                    Buffer::from_f32(&[0.25, 0.5, 1.0, 2.0, 100.0]),
                );
                Ok(result)
            },
        )
        .unwrap_err();
        assert!(error.contains("oracle bound mismatch") || error.contains("bit mismatch"));
    }
}

#[test]
fn bounded_per_element_bits_tolerances_accept_identical_output() {
    let p = smoke(Determinism::Bounded, ScalarType::F32);
    let inputs = Memory::new()
        .with_buffer("input", Buffer::from_f32(&[0.25, 0.5]))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 2))
        .with_extent("out", 0, 2);
    let tolerances = [Tolerance::Bits, Tolerance::Bits];
    check(
        &p,
        &Target::cranelift(),
        &ClifPrinter,
        &inputs,
        &[Output {
            name: "out",
            tolerance: &tolerances,
        }],
        |_, inputs| {
            let mut result = copied(inputs);
            result.execution.lanes = 4;
            Ok(result)
        },
    )
    .unwrap();
}

fn check_bounded_pair(
    expected: [f32; 2],
    actual: [f32; 2],
    tolerance: &[Tolerance],
) -> Result<(), String> {
    let p = smoke(Determinism::Bounded, ScalarType::F32);
    let inputs = Memory::new()
        .with_buffer("input", Buffer::from_f32(&expected))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 2))
        .with_extent("out", 0, 2);
    check(
        &p,
        &Target::cranelift(),
        &ClifPrinter,
        &inputs,
        &[Output {
            name: "out",
            tolerance,
        }],
        |_, inputs| {
            let mut result = copied(inputs);
            result.execution.lanes = 4;
            result
                .memory
                .buffers
                .insert("out".into(), Buffer::from_f32(&actual));
            Ok(result)
        },
    )
}

#[test]
fn bounded_per_element_bits_reject_a_one_bit_difference_in_either_element() {
    let expected = [0.25_f32, 0.5];
    for index in 0..expected.len() {
        let mut actual = expected;
        actual[index] = f32::from_bits(expected[index].to_bits() + 1);
        let error =
            check_bounded_pair(expected, actual, &[Tolerance::Bits, Tolerance::Bits]).unwrap_err();
        assert_eq!(error, format!("bit mismatch: out[{index}]"));
    }
}

#[test]
fn bounded_mixed_tolerances_apply_bits_only_to_the_selected_element() {
    let expected = [0.25_f32, 0.5];
    for bound in [
        Tolerance::Reduction { n: 2, sum_abs: 1.0 },
        Tolerance::RouteAgreement { sum_abs: 1.0 },
    ] {
        for bits_index in 0..expected.len() {
            let bounded_index = 1 - bits_index;
            let mut tolerances = [bound; 2];
            tolerances[bits_index] = Tolerance::Bits;
            let mut actual = expected;
            actual[bounded_index] = f32::from_bits(expected[bounded_index].to_bits() + 1);
            check_bounded_pair(expected, actual, &tolerances).unwrap();

            actual[bits_index] = f32::from_bits(expected[bits_index].to_bits() + 1);
            let error = check_bounded_pair(expected, actual, &tolerances).unwrap_err();
            assert_eq!(error, format!("bit mismatch: out[{bits_index}]"));

            actual = expected;
            actual[bounded_index] = 100.0;
            let error = check_bounded_pair(expected, actual, &tolerances).unwrap_err();
            assert!(error.starts_with(&format!("oracle bound mismatch: out[{bounded_index}]")));
        }
    }
}

#[test]
fn bounded_per_element_bits_preserve_nan_payloads_and_signed_zero() {
    let expected = [f32::from_bits(0x7fc0_1234), -0.0];
    let tolerances = [Tolerance::Bits, Tolerance::Bits];
    check_bounded_pair(expected, expected, &tolerances).unwrap();
    for (actual, index) in [
        ([f32::from_bits(0x7fc0_1235), -0.0], 0),
        ([expected[0], 0.0], 1),
    ] {
        let error = check_bounded_pair(expected, actual, &tolerances).unwrap_err();
        assert_eq!(error, format!("bit mismatch: out[{index}]"));
    }
}

#[test]
fn exact_domains_and_deterministic_programs_cannot_opt_out_of_bits() {
    let p = smoke(Determinism::Deterministic, ScalarType::F32);
    let output = [Output {
        name: "out",
        tolerance: &[Tolerance::RouteAgreement { sum_abs: 1.0e20 }],
    }];
    let error = check(
        &p,
        &Target::cranelift(),
        &ClifPrinter,
        &memory(),
        &output,
        |_, inputs| {
            let mut result = copied(inputs);
            result.memory.buffers.insert(
                "out".into(),
                Buffer::from_f32(&[0.25, 0.5, 1.0, 2.0, f32::from_bits(4.0f32.to_bits() + 1)]),
            );
            Ok(result)
        },
    )
    .unwrap_err();
    assert!(error.contains("bit mismatch"));
    let p = smoke(Determinism::Bounded, ScalarType::U32);
    let m = Memory::new()
        .with_buffer("input", Buffer::from_u32(&[1, 2, 3, 4, 5]))
        .with_buffer("out", Buffer::zeroed(ScalarType::U32, 5))
        .with_extent("out", 0, 5);
    check(
        &p,
        &Target::cranelift(),
        &ClifPrinter,
        &m,
        &[Output {
            name: "out",
            tolerance: &[],
        }],
        |_, m| Ok(copied(m)),
    )
    .unwrap();
}

#[test]
fn unimplemented_lowering_is_not_counted_as_a_parity_pass() {
    let error = check_lowered(
        |t| {
            radix_kir_lower::recipes::lower_plan(
                &radix_kir_lower::CollectionKernelPlan::SingleLane,
                t,
                KernelTier::Default,
            )
        },
        &Target::cranelift(),
        &ClifPrinter,
        &memory(),
        &[],
        |_, _| panic!("must not execute after refusal"),
    )
    .unwrap_err();
    assert!(error.contains("lowering refused"));
}
