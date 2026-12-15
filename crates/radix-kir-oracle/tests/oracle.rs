//! Each construct the oracle supports, and each refusal by name.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "test data generation over small, known element counts"
)]

mod common;

use radix_kir::Program;
use radix_kir::build::expr::{self, div, rem, shl, shr};
use radix_kir::fold::FoldOp;
use radix_kir_oracle::{
    Execution, FaultKind, Memory, OracleError, Value, reduction_within_bound, route_agreement, run,
    run_reference, unsupported,
};

fn run_ok(program: &Program, memory: &mut Memory) -> Execution {
    run(program, memory).unwrap_or_else(|error| panic!("the oracle refused: {error}"))
}

fn u32s(memory: &Memory, name: &str) -> Vec<u32> {
    memory.buffer(name).expect("bound").u32s()
}

fn i32s(memory: &Memory, name: &str) -> Vec<i32> {
    memory.buffer(name).expect("bound").i32s()
}

#[test]
fn constants_block_matches_the_per_parameter_oracle_values() {
    let (program, mut block_memory) = common::oracle::constants_block(true);
    run_ok(&program, &mut block_memory);
    let (program, mut param_memory) = common::oracle::constants_block(false);
    run_ok(&program, &mut param_memory);
    assert_eq!(u32s(&block_memory, "out"), u32s(&param_memory, "out"));
    assert_eq!(u32s(&block_memory, "out"), vec![5, 11, 17, 23]);
}

// ---- ids, extents, scalars, guarded tails ------------------------------------

#[test]
fn a_guarded_tail_writes_exactly_n_elements_over_a_grid_that_does_not_divide_n() {
    let (program, mut memory) = common::oracle::guarded_tail();
    let data: Vec<f32> = (0..10).map(|v| v as f32 + 0.5).collect();
    let execution = run_ok(&program, &mut memory);
    assert_eq!(execution.lanes, 12);
    assert_eq!(execution.fault, None);
    assert_eq!(memory.buffer("out").unwrap().f32s(), data);
}

#[test]
fn thread_group_and_group_size_ids_on_all_axes() {
    let (program, mut memory) = common::oracle::thread_group_ids();
    let execution = run_ok(&program, &mut memory);
    assert_eq!(execution.lanes, 48);
    assert_eq!(
        u32s(&memory, "out"),
        (0..48).collect::<Vec<u32>>(),
        "every lane wrote its own linear index"
    );
}

#[test]
fn scalar_parameters_and_logical_extents_are_read_from_memory() {
    let (program, mut memory) = common::oracle::scalar_parameters_and_extents();
    run_ok(&program, &mut memory);
    assert_eq!(u32s(&memory, "out"), vec![7015]);
}

// ---- statements ---------------------------------------------------------------

#[test]
fn var_assign_for_if_and_return() {
    let (program, mut memory) = common::oracle::var_assign_if_return();
    run_ok(&program, &mut memory);
    assert_eq!(u32s(&memory, "out"), vec![18, 1, 0]);
}

#[test]
fn loop_and_break_with_an_uncounted_exit() {
    let (program, mut memory) = common::oracle::loop_break();
    run_ok(&program, &mut memory);
    assert_eq!(u32s(&memory, "out"), vec![128]);
}

#[test]
fn a_loop_that_never_ends_hits_the_step_limit() {
    let (program, mut memory) = common::oracle::loop_without_end();
    let error = radix_kir_oracle::run_with(
        &program,
        &mut memory,
        radix_kir_oracle::Config {
            step_limit: 1000,
            ..radix_kir_oracle::Config::default()
        },
    )
    .unwrap_err();
    assert_eq!(error, OracleError::StepLimit { limit: 1000 });
}

#[test]
fn a_for_step_of_zero_is_an_error() {
    let (program, mut memory) = common::oracle::for_step_zero();
    assert_eq!(run(&program, &mut memory), Err(OracleError::ZeroStep));
}

// ---- integer arithmetic -------------------------------------------------------

fn int_results(
    values: &[(i32, i32)],
    op: fn(radix_kir::Expr, radix_kir::Expr) -> radix_kir::Expr,
) -> Vec<i32> {
    let (program, mut memory) = common::oracle::int_binary(values, op);
    run_ok(&program, &mut memory);
    i32s(&memory, "out")
}

#[test]
fn integer_division_and_remainder_floor_with_the_divisors_sign() {
    // 7 / 2 = 3, -7 / 2 = -4, 7 / -2 = -4, -7 / -2 = 3
    assert_eq!(
        int_results(&[(7, 2), (-7, 2), (7, -2), (-7, -2)], div),
        vec![3, -4, -4, 3]
    );
    // 7 % 2 = 1, -7 % 2 = 1, 7 % -2 = -1, -7 % -2 = -1
    assert_eq!(
        int_results(&[(7, 2), (-7, 2), (7, -2), (-7, -2)], rem),
        vec![1, 1, -1, -1]
    );
}

#[test]
fn integer_arithmetic_is_exact_and_limits_apply_only_at_the_store() {
    // (a + b) / 2 with u8-range operands 200 and 100 is 150: the sum 300 is not reduced.
    let (program, mut memory) = common::oracle::integer_u8_exact_arithmetic();
    run_ok(&program, &mut memory);
    assert_eq!(memory.buffer("out").unwrap().bytes(), &[150, 44]);
}

#[test]
fn shifts_bit_operations_and_complement_on_numbers_are_exact() {
    let all = int_results(&[(3, 4)], shl);
    assert_eq!(all, vec![48]); // 3 << 4 = 3 * 16
    assert_eq!(
        int_results(&[(-48, 4), (-1, 100), (5, 100)], shr),
        vec![-3, -1, 0]
    ); // floor(x / 2^n)
    assert_eq!(
        int_results(&[(0b1100, 0b1010)], expr::bit_and),
        vec![0b1000]
    );
    assert_eq!(int_results(&[(0b1100, 0b1010)], expr::bit_or), vec![0b1110]);
    assert_eq!(
        int_results(&[(0b1100, 0b1010)], expr::bit_xor),
        vec![0b0110]
    );
    // ∼ x is -x - 1 on infinite two's complement.
    let (program, mut memory) = common::oracle::bit_not_and_neg();
    run_ok(&program, &mut memory);
    assert_eq!(i32s(&memory, "out"), vec![-251, -5]);
}

#[test]
fn a_zero_divisor_faults_the_lane() {
    let (program, mut memory) = common::oracle::integer_divide_by_zero();
    let execution = run_ok(&program, &mut memory);
    assert_eq!(
        execution.fault.as_ref().map(|f| (&f.kind, f.lane)),
        Some((&FaultKind::DivideByZero, 0))
    );
    assert_eq!(
        i32s(&memory, "out"),
        vec![1, 0, 0],
        "earlier stores stay, the faulting lane stops"
    );
}

// ---- floats -------------------------------------------------------------------

#[test]
fn float_arithmetic_is_host_ieee_and_nan_compares_false() {
    let (program, mut memory) = common::oracle::float_arithmetic_nan();
    run_ok(&program, &mut memory);
    let out = memory.buffer("out").unwrap().f32s();
    assert_eq!(out[0].to_bits(), (1.0f32 / 3.0).to_bits());
    assert_eq!(out[1], f32::INFINITY);
    assert_eq!(u32s(&memory, "flags"), vec![0, 1, 0, 0]);
}

#[test]
fn fma_is_fused_and_differs_from_a_separate_multiply_and_add() {
    let a = 1.0f32 + 2f32.powi(-12);
    let c = -(1.0f32 + 2f32.powi(-11));
    let (program, mut memory) = common::oracle::fma_rounding_case();
    run_ok(&program, &mut memory);
    let out = memory.buffer("out").unwrap().f32s();
    assert_eq!(out[0].to_bits(), a.mul_add(a, c).to_bits());
    assert_eq!(
        out[0],
        2f32.powi(-24),
        "one rounding keeps the low product bits"
    );
    assert_eq!(out[1], 0.0, "two roundings lose them");
}

#[test]
fn math_runs_on_the_host_std() {
    let (program, mut memory) = common::oracle::math_host_std();
    run_ok(&program, &mut memory);
    let got = memory.buffer("out").unwrap().f32s();
    let want = [
        2.5f32,
        -3.0,
        -2.0,
        -2.0,
        2f32.sqrt(),
        0.5,
        1f32.exp(),
        8.0,
        10f32.ln(),
        3.0,
        1f32.sin(),
        1f32.cos(),
        0.5f32.tanh(),
        1024.0,
    ];
    assert_eq!(got, want);
}

// ---- conversions and store policies -------------------------------------------

#[test]
fn stores_apply_the_destination_policy() {
    let (program, mut memory) = common::oracle::destination_policies_case();
    run_ok(&program, &mut memory);
    assert_eq!(memory.buffer("wrap").unwrap().bytes(), &[44, 255, 255]);
    assert_eq!(memory.buffer("sat").unwrap().bytes(), &[255, 0, 255]);
}

#[test]
fn a_trapping_store_that_does_not_fit_faults_the_lane_and_the_lowest_lane_wins() {
    let (program, mut memory) = common::oracle::trapping_store_lowest_lane_case();
    let execution = run_ok(&program, &mut memory);
    let fault = execution.fault.expect("a fault");
    assert_eq!(fault.lane, 3, "the lowest faulting lane");
    assert!(
        matches!(
            fault.kind,
            FaultKind::Trap(radix_kir::semantics::NumericError::OutOfRange { .. })
        ),
        "{fault:?}"
    );
    // Lanes that did not fault finished; faulting lanes stopped before their second store.
    assert_eq!(
        memory.buffer("out").unwrap().bytes(),
        &[0, 1, 2, 0, 0, 0, 7, 7, 7, 0, 0, 0]
    );
}

#[test]
fn a_plain_store_that_does_not_fit_is_an_error_not_a_fault() {
    let (program, mut memory) = common::oracle::plain_store_u8_overflow();
    assert!(matches!(
        run(&program, &mut memory),
        Err(OracleError::Numeric { .. })
    ));
}

#[test]
fn convert_follows_the_stated_policy_and_rounding() {
    let (program, mut memory) = common::oracle::conversion_policy_rounding();
    run_ok(&program, &mut memory);
    assert_eq!(i32s(&memory, "ints"), vec![-2, i32::MAX, 0]);
    assert_eq!(
        memory.buffer("floats").unwrap().f32s(),
        vec![16_777_220.0, 16_777_218.0, 1.0]
    );
}

#[test]
fn a_trapping_convert_faults_the_lane() {
    let (program, mut memory) = common::oracle::trapping_conversion_case();
    let execution = run_ok(&program, &mut memory);
    assert!(matches!(
        execution.fault.map(|f| f.kind),
        Some(FaultKind::Trap(_))
    ));
    assert_eq!(u32s(&memory, "out"), vec![0]);
}

#[test]
fn bf16_buffers_widen_exactly_on_load_and_round_to_nearest_even_on_store() {
    let (program, mut memory) = common::oracle::bf16_widen_round();
    run_ok(&program, &mut memory);
    assert_eq!(memory.buffer("wide").unwrap().f32s(), vec![1.0]);
    assert_eq!(memory.buffer("narrow").unwrap().bytes(), &[0x82, 0x3f]);
}

// ---- raw bits -----------------------------------------------------------------

#[test]
fn raw_bits_act_at_their_width() {
    let (program, mut memory) = common::oracle::raw_bits_width();
    run_ok(&program, &mut memory);
    assert_eq!(
        memory.buffer("out").unwrap().bytes(),
        &[0b1000_0010, 0, 1, 0b1111_1010, 0xf0]
    );
    assert_eq!(u32s(&memory, "flags"), vec![1]);
}

#[test]
fn raw_bits_have_no_arithmetic_and_a_negative_shift_is_an_error() {
    let (program, mut memory) = common::oracle::raw_bits_add();
    assert!(matches!(
        run(&program, &mut memory),
        Err(OracleError::TypeMismatch { .. })
    ));

    let (program, mut memory) = common::oracle::raw_bits_negative_shift();
    assert!(matches!(
        run(&program, &mut memory),
        Err(OracleError::Numeric { .. })
    ));
}

// ---- select, short-circuit, wide loads, bounds --------------------------------

#[test]
fn select_and_logical_operators_only_evaluate_what_they_need() {
    let (program, mut memory) = common::oracle::select_short_circuit();
    run_ok(&program, &mut memory);
    assert_eq!(u32s(&memory, "out"), vec![5, 2, 3]);
}

#[test]
fn wide_loads_and_stores_move_consecutive_elements() {
    let (program, mut memory) = common::oracle::wide_load_store();
    run_ok(&program, &mut memory);
    assert_eq!(
        memory.buffer("out").unwrap().f32s(),
        vec![6.0, 4.0, 5.0, 6.0, 7.0]
    );
}

#[test]
fn a_wide_bf16_load_widens_every_lane_to_exact_f32() {
    use radix_kir::build::expr::load_wide;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::types::AccessWidth;
    use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
    use radix_kir_oracle::Buffer;

    let mut k = KernelBuilder::new("bf16_wide");
    let input = k.buffer("input", ScalarType::Bf16, Access::Read);
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let wide = load_wide(
        input.at(expr::lit_u32(0)),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    );
    k.store_with(
        output.at(expr::lit_u32(0)),
        wide,
        AccessWidth::W4,
        radix_kir::ir::StorePolicy::Plain,
    );
    let target = Target::cranelift();
    let mut builder = ProgramBuilder::new("bf16_wide", &target, KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    let bytes = [0x3f80u16, 0xc020, 0x0001, 0x7f80]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let mut memory = Memory::new()
        .with_buffer("input", Buffer::from_bytes(ScalarType::Bf16, bytes))
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, 4));
    run_ok(&program, &mut memory);
    assert_eq!(
        memory.buffer("output").unwrap().f32s(),
        vec![1.0, -2.5, f32::from_bits(0x0001_0000), f32::INFINITY]
    );
}

#[test]
fn an_out_of_bounds_access_is_an_error_naming_the_buffer() {
    let (program, mut memory) = common::oracle::out_of_bounds_read();
    assert_eq!(
        run(&program, &mut memory),
        Err(OracleError::OutOfBounds {
            buffer: "in".into(),
            index: 2,
            len: 2
        })
    );
    // A negative index is out of bounds too.
    let (program, mut memory) = common::oracle::out_of_bounds_negative_index();
    assert!(matches!(
        run(&program, &mut memory),
        Err(OracleError::OutOfBounds { index: -1, .. })
    ));
}

#[test]
fn unbound_things_are_named() {
    let (program, mut memory) = common::oracle::missing_extent();
    assert_eq!(
        run(&program, &mut memory),
        Err(OracleError::MissingExtent {
            buffer: "a".into(),
            axis: 0
        })
    );
    let (program, mut memory) = common::oracle::missing_scalar();
    assert_eq!(
        run(&program, &mut memory),
        Err(OracleError::MissingScalar("s".into()))
    );
    let (program, mut memory) = common::oracle::unknown_buffer();
    assert_eq!(
        run(&program, &mut memory),
        Err(OracleError::UnknownBuffer("out".into()))
    );
}

// ---- explicit faults ----------------------------------------------------------

#[test]
fn a_fault_statement_records_the_lowest_faulting_lane_and_stops_that_lane() {
    let (program, mut memory) = common::oracle::fault_lowest_lane();
    let execution = run_ok(&program, &mut memory);
    let fault = execution.fault.expect("a fault");
    assert_eq!(fault.lane, 2);
    assert_eq!(
        fault.kind,
        FaultKind::Explicit {
            code: 9,
            detail: Some(Value::Int(2))
        }
    );
    assert_eq!(u32s(&memory, "out"), vec![1, 1, 1, 1, 2, 2, 0, 0]);
}

/// A stage that splits its lanes numbers a fault by the window's first lane plus the grid
/// position, so the lowest faulting lane over the partitions is the lane of the unsplit launch.
#[test]
fn a_fault_in_a_windowed_lane_stage_names_the_lane_of_the_whole_launch() {
    let (program, mut memory) = common::oracle::windowed_lane_fault(false);
    // The second half of eight lanes starts at lane 4: its lanes 5, 6 and 7 fault, the lowest is 5.
    let execution = run_ok(&program, &mut memory);
    let fault = execution.fault.expect("a fault");
    assert_eq!(
        fault.lane, 5,
        "the lane of the whole launch, not of the window"
    );
    assert_eq!(u32s(&memory, "out"), vec![0, 0, 0, 0, 1, 1, 1, 1]);
    // The first half has no faulting lane.
    let (program, mut memory) = common::oracle::windowed_lane_fault(true);
    assert_eq!(run_ok(&program, &mut memory).fault, None);
}

// ---- serial folds -------------------------------------------------------------

#[test]
fn a_serial_fold_follows_the_defined_order_bit_for_bit() {
    let data: Vec<f32> = (0..300)
        .map(|i| (i as f32 * 0.37).sin() * 1.0e3 + 0.1)
        .collect();
    let (program, mut memory) = common::oracle::serial_fold_defined_order();
    run_ok(&program, &mut memory);
    let got = memory.buffer("out").unwrap().f32s();
    let want_sum = radix_kir::fold::defined_fold(FoldOp::Sum, &data, 128).unwrap();
    assert_eq!(got[0].to_bits(), want_sum.to_bits());
    let factors: Vec<f32> = (0..5).map(|i| 1.0 + 0.01 * i as f32).collect();
    assert_eq!(
        got[1].to_bits(),
        radix_kir::fold::defined_fold(FoldOp::Product, &factors, 4)
            .unwrap()
            .to_bits()
    );
    let (max_at, max) =
        data.iter()
            .copied()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, x)| {
                if x > best.1 { (i, x) } else { best }
            });
    assert_eq!(got[2], max);
    assert_eq!(got[3], max_at as f32);
}

#[test]
fn the_defined_order_is_not_left_to_right() {
    // Left to right loses the 1.0 after 1e8; two partials keep it: {1e8, -1e8} and {1, 1}.
    let (program, mut memory) = common::oracle::defined_order_not_left_to_right();
    let data = [1.0e8f32, 1.0, -1.0e8, 1.0];
    run_ok(&program, &mut memory);
    assert_eq!(memory.buffer("out").unwrap().f32s(), vec![2.0]);
    assert_eq!(data.iter().fold(0.0f32, |acc, x| acc + x), 1.0);
}

// ---- atomics -----------------------------------------------------------------

#[test]
fn an_atomic_ticket_gives_every_lane_a_distinct_old_value_in_serial_order() {
    let (program, mut memory) = common::oracle::atomic_tickets();
    let execution = run_ok(&program, &mut memory);
    assert_eq!(execution.lanes, 8);
    assert_eq!(execution.fault, None);
    // Each lane's fetch-add returns the position its serial order gives it.
    assert_eq!(u32s(&memory, "tickets"), vec![8]);
    assert_eq!(u32s(&memory, "out"), (0..8).collect::<Vec<u32>>());
    // The compare-exchange: only the first lane's old value is the unlocked
    // zero, so it writes flag[0] and the rest write flag[1].
    assert_eq!(u32s(&memory, "lock"), vec![1]);
    assert_eq!(u32s(&memory, "flag"), vec![1, 1]);
    // The exchange: the old values are the cells the previous lanes left
    // (lane 0 and lane 1 both see the zeroed cell, so seq[7] is never written).
    assert_eq!(u32s(&memory, "guard"), vec![7]);
    assert_eq!(u32s(&memory, "seq"), vec![0, 1, 2, 3, 4, 5, 6, 0]);
}

#[test]
fn reference_atomic_adds_read_shadow_and_return_each_old_value() {
    let (program, mut reference) = common::oracle::reference_atomic_adds();
    let mut exact = reference.clone();
    assert_eq!(run_reference(&program, &mut reference).unwrap().fault, None);
    assert_eq!(reference.reference("acc").unwrap(), [4.0]);
    assert_eq!(reference.reference("old").unwrap(), [3.0, 3.5]);
    assert_eq!(reference.buffer("acc").unwrap().f32s(), [99.0]);
    assert_eq!(run_ok(&program, &mut exact).fault, None);
    assert_eq!(exact.buffer("acc").unwrap().f32s(), [4.0]);
    assert_eq!(exact.buffer("old").unwrap().f32s(), [3.0, 3.5]);
}

#[test]
fn reference_integer_atomics_still_use_backing_memory() {
    let (program, mut memory) = common::oracle::atomic_scalar_ops();
    assert_eq!(run_reference(&program, &mut memory).unwrap().fault, None);
    assert_eq!(i32s(&memory, "out"), vec![9, -3, 5, 12]);
    assert_eq!(i32s(&memory, "acc"), vec![4, 7, 5 & 10, 12 ^ 6]);
}

#[test]
fn an_atomic_read_modify_writes_and_returns_the_old_value() {
    let (program, mut memory) = common::oracle::atomic_scalar_ops();
    let execution = run_ok(&program, &mut memory);
    assert_eq!(execution.fault, None);
    assert_eq!(i32s(&memory, "out"), vec![9, -3, 5, 12]);
    assert_eq!(i32s(&memory, "acc"), vec![4, 7, 5 & 10, 12 ^ 6]);
}

#[test]
fn raw_bits_atomic_extrema_use_unsigned_order_and_return_old_values() {
    use radix_kir::build::expr::{lit_int, lit_u32};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::ir::{AtomicOp, MemoryOrder, Scope};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    use radix_kir_oracle::Buffer;

    for (ty, bytes) in [(S::B8, 1), (S::B16, 2), (S::B32, 4), (S::B64, 8)] {
        let high = 1u64 << (bytes * 8 - 1);
        let mut kernel = KernelBuilder::new("bits_extrema");
        let acc = kernel.buffer("acc", ty, Access::ReadWrite);
        let out = kernel.buffer("out", ty, Access::Write);
        for (index, op, value) in [
            (0, AtomicOp::Min, 1),
            (1, AtomicOp::Max, high),
            (2, AtomicOp::Min, high),
            (3, AtomicOp::Max, 1),
            (4, AtomicOp::Min, high),
        ] {
            let old = kernel.atomic_fetch(
                op,
                acc.at(lit_u32(index)),
                lit_int(ty, i128::from(value)),
                Scope::Device,
                MemoryOrder::Relaxed,
            );
            kernel.store(out.at(lit_u32(index)), old);
        }
        let mut builder =
            ProgramBuilder::new("bits_extrema", &Target::metal(), KernelTier::Default);
        builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let program = builder.build();
        radix_kir::validate::validate(&program, &Target::metal()).unwrap();
        let encode = |values: &[u64]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes()[..bytes].to_vec())
                .collect::<Vec<_>>()
        };
        let initial = encode(&[high, 1, 1, high, high]);
        let mut memory = Memory::new()
            .with_buffer("acc", Buffer::from_bytes(ty, initial.clone()))
            .with_buffer("out", Buffer::zeroed(ty, 5));
        let execution = run_ok(&program, &mut memory);
        assert_eq!(execution.fault, None);
        assert_eq!(memory.buffer("out").unwrap().bytes(), initial);
        assert_eq!(
            memory.buffer("acc").unwrap().bytes(),
            encode(&[1, high, 1, high, high])
        );
    }
}

// ---- refusals by name ---------------------------------------------------------

#[test]
fn every_unsupported_construct_is_refused_by_name_before_any_lane_runs() {
    let (program, mut memory) = common::oracle::unsupported_constructs();
    let refused = unsupported(&program);
    for name in ["fence", "subgroup lane"] {
        assert!(
            refused.iter().any(|r| r == name),
            "{name} is not refused: {refused:?}"
        );
    }
    for supported in [
        "subgroup broadcast",
        "subgroup shuffle",
        "barrier",
        "workgroup fold",
        "subgroup fold",
        "shared arrays",
        "dot",
        "hardware-ordered (target) fold",
        "atomics",
    ] {
        assert!(!refused.iter().any(|r| r == supported), "{refused:?}");
    }
    assert!(
        refused.iter().any(|r| r.starts_with("convert to bf16")),
        "{refused:?}"
    );
    match run(&program, &mut memory) {
        Err(OracleError::Unsupported { constructs }) => assert_eq!(constructs, refused),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(
        memory.buffer("out").unwrap().f32s(),
        vec![0.0],
        "nothing ran"
    );
}

#[test]
fn fragments_are_refused_even_among_supported_stages_ranges_and_memory() {
    let (program, _memory) = common::oracle::unsupported_fragments();
    let refused = unsupported(&program);
    // Range parameters and scratch are supported; only the fragments refuse.
    assert_eq!(refused, vec!["matrix fragments"]);
    for name in ["matrix fragments"] {
        assert!(
            refused.iter().any(|r| r == name),
            "{name} is not refused: {refused:?}"
        );
    }
}

#[test]
fn a_supported_program_has_an_empty_refusal_list() {
    let (program, _memory) = common::oracle::supported_program();
    assert_eq!(unsupported(&program).len(), 0);
}

// ---- reference mode (f64) -----------------------------------------------------

#[test]
fn reference_mode_evaluates_in_f64_and_keeps_float_cells_unrounded() {
    // The plain `a * b + c` of the fma test: two f32 roundings lose the low product bits,
    // the f64 reference keeps them.
    let (program, mut exact) = common::oracle::reference_fma_and_sqrt();
    let mut reference = exact.clone();

    run_ok(&program, &mut exact);
    assert_eq!(
        exact.buffer("out").unwrap().f32s()[0],
        0.0,
        "exact mode follows f32 operations"
    );
    assert_eq!(
        exact.reference("out"),
        None,
        "exact mode has no reference cells"
    );

    run_reference(&program, &mut reference).expect("reference run");
    let values = reference
        .reference("out")
        .expect("float buffers carry reference cells");
    assert_eq!(values[0], 2f64.powi(-24));
    assert_eq!(values[1], 2f64.sqrt(), "unrounded: not the f32 square root");
    assert_eq!(
        reference.buffer("out").unwrap().f32s(),
        vec![0.0, 0.0],
        "the byte buffer of a float cell is untouched"
    );
}

#[test]
fn reference_mode_reads_loads_widened_exactly_and_chains_through_its_own_cells() {
    let (program, mut memory) = common::oracle::reference_chain_loads();
    run_reference(&program, &mut memory).expect("reference run");
    let values = memory.reference("out").unwrap();
    assert_eq!(values[0], 1.0 / 3.0);
    assert_eq!(values[1], (1.0 / 3.0) * 3.0);
}

#[test]
fn reference_folds_are_exact_whatever_the_declared_order() {
    // 1e8 + 1 - 1e8 + 1 is 2 exactly; the f32 left-to-right sum is 1 and the defined two-partial
    // sum is 2 only by luck of the partition.
    let exact_sum = 2.0 + 0.25 - 0.25 + f64::from(1.0e-3f32);
    for partials in [1, 2, 4, 128] {
        let (program, mut memory) = common::oracle::reference_fold(partials);
        run_reference(&program, &mut memory).expect("reference run");
        let values = memory.reference("out").unwrap();
        assert_eq!(values[0], exact_sum, "{partials} partials");
        assert_eq!(values[1], 1.0e8);
        assert_eq!(values[2], 2.0, "the minimum is -1e8 at index 2");
    }
}

#[test]
fn the_exact_f64_sum_is_correctly_rounded_not_merely_compensated() {
    let values = [1.0e16f64, 1.0, -1.0e16, 1.0];
    let (program, mut memory) = common::oracle::exact_f64_sum();
    run_reference(&program, &mut memory).expect("reference run");
    assert_eq!(memory.reference("out").unwrap(), [2.0]);
    assert_eq!(values.iter().fold(0.0f64, |acc, x| acc + x), 1.0);
}

#[test]
fn reference_mode_leaves_integer_buffers_exact() {
    let (program, mut memory) = common::oracle::reference_integer_buffers();
    run_reference(&program, &mut memory).expect("reference run");
    assert_eq!(u32s(&memory, "out"), vec![42]);
    assert_eq!(memory.reference("out"), None);
}

#[test]
fn a_reference_run_still_refuses_what_the_oracle_refuses() {
    let (program, mut memory) = common::oracle::unsupported_constructs();
    assert!(matches!(
        run_reference(&program, &mut memory),
        Err(OracleError::Unsupported { .. })
    ));
}

#[test]
fn a_device_fence_is_a_noop_in_both_oracle_modes() {
    let (program, mut memory) = common::oracle::reference_fence();
    assert!(unsupported(&program).is_empty());
    run(&program, &mut memory).unwrap();
    assert_eq!(u32s(&memory, "out"), vec![42, 42]);
    let (program, mut memory) = common::oracle::reference_fence();
    run_reference(&program, &mut memory).unwrap();
    assert_eq!(u32s(&memory, "out"), vec![42, 42]);
}

#[test]
fn the_reduction_bound_is_sqrt_n_times_two_to_the_minus_24_times_sum_abs() {
    let (n, sum_abs) = (1024usize, 1.0e3);
    let bound = 32.0 * 2f64.powi(-24) * sum_abs;
    let reference = 100.0f64;
    let within =
        |error: f64| reduction_within_bound((reference + error) as f32, reference, n, sum_abs);
    assert!(reduction_within_bound(100.0, 100.0, n, sum_abs));
    assert!(within(bound * 0.5));
    assert!(!within(bound * 2.0), "twice the bound is refused");
    assert!(!within(-bound * 2.0));
    // The bound scales with sqrt(n): the same error passes for a longer reduction.
    assert!(!reduction_within_bound(
        (reference + bound * 2.0) as f32,
        reference,
        n,
        sum_abs
    ));
    assert!(reduction_within_bound(
        (reference + bound * 2.0) as f32,
        reference,
        4 * n,
        sum_abs
    ));
    // Non-finite results are within the bound only when they equal the reference.
    assert!(reduction_within_bound(
        f32::INFINITY,
        f64::INFINITY,
        n,
        sum_abs
    ));
    assert!(reduction_within_bound(f32::NAN, f64::NAN, n, sum_abs));
    assert!(!reduction_within_bound(f32::INFINITY, 1.0, n, sum_abs));
    assert!(!reduction_within_bound(1.0, f64::NAN, n, sum_abs));
}

#[test]
fn route_agreement_is_about_one_millionth_of_sum_abs() {
    assert!(route_agreement(1.0, 1.0, 10.0));
    assert!(route_agreement(1.0, 1.0 + 0.9e-6 * 10.0, 10.0));
    assert!(!route_agreement(1.0, 1.0 + 1.1e-6 * 10.0, 10.0));
    // Relative to the sum of magnitudes, not to the (possibly cancelling) result.
    assert!(route_agreement(0.0, 0.5e-6 * 1.0e6, 1.0e6));
    assert!(route_agreement(f64::INFINITY, f64::INFINITY, 1.0));
    assert!(!route_agreement(f64::INFINITY, 1.0, 1.0));
    assert!(route_agreement(f64::NAN, f64::NAN, 1.0));
}

#[test]
fn mul_hi_computes_exact_upper_64_bits_for_i64_and_u64() {
    let (program, mut memory) = common::oracle::mul_hi_i64_u64();
    run_ok(&program, &mut memory);
    let got_s: Vec<i64> = memory
        .buffer("out_s")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let got_u: Vec<u64> = memory
        .buffer("out_u")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(got_s, vec![-1, 1i64 << 62, -1]);
    assert_eq!(got_u, vec![u64::MAX - 1, 1]);
}

#[test]
fn integer_folds_compute_exact_sum_product_max_and_min() {
    let (program, mut memory) = common::oracle::integer_folds();
    run_ok(&program, &mut memory);
    let got: Vec<i64> = memory
        .buffer("out")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![7, 120, 5, -3]);
}

#[test]
fn decimal_arithmetic_locals_and_bad_flag_match_radix_kir_decimal() {
    let (program, mut memory) = common::oracle::decimal_arithmetic();
    run_ok(&program, &mut memory);
    let got: Vec<i64> = memory
        .buffer("out")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![750_000_000, 8]);
    assert_eq!(memory.buffer("flags").unwrap().bytes(), &[0, 1, 1]);
}

#[test]
fn legal_word_and_overflow_nodes_evaluate_through_semantics() {
    let (program, mut memory) = common::oracle::word_and_overflow_nodes();
    run_ok(&program, &mut memory);
    assert_eq!(u32s(&memory, "out"), vec![1]);
    assert_eq!(memory.buffer("flag").unwrap().bytes(), &[1]);
}

fn subgroup_program(value: radix_kir::ir::Expr, lanes: u64) -> (Program, Memory) {
    use radix_kir::build::expr::thread_x;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
    use radix_kir_oracle::Buffer;
    let mut k = KernelBuilder::new("exchange");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.store(out.at(thread_x()), value);
    let mut p = ProgramBuilder::new("exchange", &Target::metal(), KernelTier::Default);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(lanes), Size::lit(lanes)),
    );
    (
        p.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, lanes as usize)),
    )
}

#[test]
fn subgroup_exchange_runs_in_the_oracle_with_varying_sources_and_nested_broadcast() {
    use radix_kir::build::expr::*;
    let lane = thread_x();
    let value = subgroup_shuffle(lane.clone(), rem(lane.clone(), lit_u32(32)));
    let value = subgroup_broadcast(value, lit_u32(0));
    let (program, mut memory) = subgroup_program(value, 35);
    run_ok(&program, &mut memory);
    assert_eq!(
        u32s(&memory, "out"),
        (0..35)
            .map(|i| if i < 32 { 0 } else { 32 })
            .collect::<Vec<_>>()
    );
    let (program, mut memory) = subgroup_program(
        subgroup_shuffle(thread_x(), sub(lit_u32(2), rem(thread_x(), lit_u32(3)))),
        35,
    );
    run_ok(&program, &mut memory);
    assert_eq!(
        u32s(&memory, "out"),
        (0..35)
            .map(|i| (i / 32) * 32 + 2 - i % 3)
            .collect::<Vec<_>>()
    );
}

#[test]
fn subgroup_exchange_rejects_missing_and_negative_sources() {
    use radix_kir::build::expr::*;
    for source in [
        lit_u32(3),
        lit_int(radix_kir::ScalarType::I32, -1),
        lit_u32(32),
    ] {
        let (program, mut memory) = subgroup_program(subgroup_shuffle(thread_x(), source), 3);
        assert!(
            matches!(run(&program, &mut memory), Err(OracleError::TypeMismatch { context }) if context == "subgroup source outside subgroup")
        );
    }
}

#[test]
fn subgroup_exchange_skips_invalid_shuffle_in_both_short_circuit_operators() {
    use radix_kir::build::expr::*;
    let invalid = || eq(subgroup_shuffle(thread_x(), lit_u32(99)), lit_u32(0));
    for (predicate, expected) in [
        (and(lit_bool(false), invalid()), 2),
        (or(lit_bool(true), invalid()), 1),
    ] {
        let (program, mut memory) = subgroup_program(select(predicate, lit_u32(1), lit_u32(2)), 4);
        run_ok(&program, &mut memory);
        assert_eq!(u32s(&memory, "out"), vec![expected; 4]);
    }
}

#[test]
fn subgroup_butterfly_matches_defined_fold_bits_with_ragged_zero_partials() {
    use radix_kir::build::expr::*;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    use radix_kir_oracle::Buffer;
    let data: Vec<f32> = (0..27).map(|i| ((i as f32) * 0.71).sin() * 1.0e5).collect();
    let mut k = KernelBuilder::new("butterfly");
    let input = k.buffer("input", S::F32, Access::Read);
    let out = k.buffer("out", S::F32, Access::Write);
    let lane = thread_x();
    let init = select(
        lt(lane.clone(), lit_u32(27)),
        add(lit_f32(0.0), input.load(lane.clone())),
        lit_f32(0.0),
    );
    let mut value = k.bind(init);
    for mask in [16, 8, 4, 2, 1] {
        let peer = subgroup_shuffle(value.clone(), bit_xor(lane.clone(), lit_u32(mask)));
        value = k.bind(add(value, peer));
    }
    k.store(out.at(lane), value);
    let mut p = ProgramBuilder::new("butterfly", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    let mut memory = Memory::new()
        .with_buffer("input", Buffer::from_f32(&data))
        .with_buffer("out", Buffer::zeroed(S::F32, 32));
    run_ok(&p.build(), &mut memory);
    let got = memory.buffer("out").unwrap().f32s();
    let expected = radix_kir::fold::defined_fold(FoldOp::Sum, &data, 32).unwrap();
    assert_eq!(got[0].to_bits(), expected.to_bits());
}

#[test]
fn subgroup_exchange_refuses_divergence_and_resolves_collective_control() {
    use radix_kir::build::expr::*;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    use radix_kir_oracle::Buffer;
    // A divergent exchange: only lane 0 of each subgroup reaches the store,
    // so the shuffle's collective never assembles.
    let mut k = KernelBuilder::new("diverge");
    let out = k.buffer("out", S::U32, Access::Write);
    let exchange = || subgroup_shuffle(thread_x(), lit_u32(0));
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(out.at(thread_x()), exchange())
    });
    let mut p = ProgramBuilder::new("diverge", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(4)));
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 4));
    assert!(matches!(
        run(&p.build(), &mut memory),
        Err(OracleError::Unsupported { .. })
    ));

    // A collective condition resolves in the scheduler instead: every lane of
    // the subgroup waits at the same site and takes lane 0's value, then each
    // lane takes its own branch side.
    let mut k = KernelBuilder::new("resolved_condition");
    let out = k.buffer("out", S::U32, Access::Write);
    let exchange = || subgroup_shuffle(thread_x(), lit_u32(0));
    k.if_then(eq(exchange(), lit_u32(0)), |k| {
        k.store(out.at(thread_x()), lit_u32(1))
    });
    let mut p = ProgramBuilder::new("resolved", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(4)));
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 4));
    run_ok(&p.build(), &mut memory);
    assert_eq!(u32s(&memory, "out"), vec![1, 1, 1, 1]);
}

#[test]
fn subgroup_short_circuit_skips_faulting_loads() {
    use radix_kir::build::expr::*;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    use radix_kir_oracle::Buffer;
    let mut k = KernelBuilder::new("short_circuit");
    let input = k.buffer("input", S::U32, Access::Read);
    let out = k.buffer("out", S::U32, Access::Write);
    let bad = || {
        or(
            eq(input.load(lit_u32(99)), lit_u32(0)),
            eq(subgroup_shuffle(thread_x(), lit_u32(99)), lit_u32(0)),
        )
    };
    let a = and(lit_bool(false), bad());
    let b = or(lit_bool(true), bad());
    k.store(out.at(lit_u32(0)), select(a, lit_u32(1), lit_u32(2)));
    k.store(out.at(lit_u32(1)), select(b, lit_u32(3), lit_u32(4)));
    let mut p = ProgramBuilder::new("short_circuit", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let mut memory = Memory::new()
        .with_buffer("input", Buffer::from_u32(&[7]))
        .with_buffer("out", Buffer::zeroed(S::U32, 2));
    run_ok(&p.build(), &mut memory);
    assert_eq!(u32s(&memory, "out"), vec![2, 3]);
}

#[test]
fn subgroup_exchange_observes_previous_stores_before_loads() {
    use radix_kir::build::expr::*;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    use radix_kir_oracle::Buffer;
    let mut k = KernelBuilder::new("ordering");
    let scratch = k.buffer("scratch", S::U32, Access::ReadWrite);
    let out = k.buffer("out", S::U32, Access::Write);
    k.store(scratch.at(thread_x()), add(thread_x(), lit_u32(7)));
    k.store(
        out.at(thread_x()),
        subgroup_broadcast(scratch.load(thread_x()), lit_u32(0)),
    );
    let mut p = ProgramBuilder::new("ordering", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(35), Size::lit(35)));
    let mut memory = Memory::new()
        .with_buffer("scratch", Buffer::zeroed(S::U32, 35))
        .with_buffer("out", Buffer::zeroed(S::U32, 35));
    run_ok(&p.build(), &mut memory);
    assert_eq!(
        u32s(&memory, "out"),
        (0..35)
            .map(|i| if i < 32 { 7 } else { 39 })
            .collect::<Vec<_>>()
    );
}

#[test]
fn subgroup_exchange_in_fold_element_remains_unresolved() {
    use radix_kir::build::expr::*;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::fold::{FoldOrder, FoldScope};
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    let mut k = KernelBuilder::new("fold_exchange");
    k.fold(
        FoldOp::Sum,
        S::F32,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::lit(4),
        |_| subgroup_broadcast(lit_f32(1.0), lit_u32(0)),
    );
    let mut p = ProgramBuilder::new("fold_exchange", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(4)));
    assert!(matches!(
        run(&p.build(), &mut Memory::new()),
        Err(OracleError::Unsupported { .. })
    ));
}

#[test]
fn subgroup_independent_branches_exchange_without_other_subgroups() {
    use radix_kir::build::expr::*;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    use radix_kir_oracle::Buffer;
    let mut k = KernelBuilder::new("independent");
    let out = k.buffer("out", S::U32, Access::Write);
    k.if_else(
        lt(thread_x(), lit_u32(32)),
        |k| {
            k.store(
                out.at(thread_x()),
                subgroup_broadcast(thread_x(), lit_u32(0)),
            )
        },
        |k| k.store(out.at(thread_x()), subgroup_shuffle(thread_x(), lit_u32(0))),
    );
    let mut p = ProgramBuilder::new("independent", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(35), Size::lit(35)));
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 35));
    run_ok(&p.build(), &mut memory);
    assert_eq!(
        u32s(&memory, "out"),
        (0..35)
            .map(|i| if i < 32 { 0 } else { 32 })
            .collect::<Vec<_>>()
    );
}

#[test]
fn boolean_serial_folds_execute_and_keep_numeric_refusals() {
    use radix_kir::build::expr::*;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::fold::{FoldOrder, FoldScope};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
    use radix_kir_oracle::Buffer;

    let mut k = KernelBuilder::new("boolean_folds");
    let out = k.buffer("out", S::Bool, Access::Write);
    for (slot, op, count, threshold) in [
        (0, FoldOp::All, 0, 0),
        (1, FoldOp::Any, 0, 0),
        (2, FoldOp::All, 5, 5),
        (3, FoldOp::All, 5, 3),
        (4, FoldOp::Any, 5, 3),
        (5, FoldOp::Any, 5, 0),
    ] {
        let value = k.fold(
            op,
            S::Bool,
            FoldScope::Serial,
            FoldOrder::defined(8),
            Size::lit(count),
            |i| lt(i, lit_u32(threshold)),
        );
        k.store(out.at(lit_u32(slot)), value);
    }
    let mut p = ProgramBuilder::new("boolean_folds", &Target::metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(S::Bool, 6));
    run_ok(&p.build(), &mut memory);
    assert_eq!(memory.buffer("out").unwrap().bytes(), &[1, 0, 1, 0, 1, 0]);

    let mut k = KernelBuilder::new("invalid_boolean_fold");
    k.fold(
        FoldOp::All,
        S::U32,
        FoldScope::Serial,
        FoldOrder::defined(1),
        Size::lit(1),
        |_| lit_u32(1),
    );
    let mut p = ProgramBuilder::new(
        "invalid_boolean_fold",
        &Target::metal(),
        KernelTier::Default,
    );
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert!(!unsupported(&p.build()).is_empty());
}

// ---- decoded program documents -----------------------------------------------

/// A standalone decoded document is the only program the oracle sees. The
/// codec round-trip keeps the fixture's target descriptor and bytes, and the
/// decoded program writes the same output the construct tests expect.
#[test]
fn a_decoded_program_document_drives_the_oracle() {
    let (program, mut memory) = common::oracle::guarded_tail();
    let target = radix_kir::Target::metal();
    let text =
        radix_kir::program_codec::encode_program(&program, &target).expect("encode the fixture");
    let (decoded, decoded_target) = radix_kir::program_codec::decode_program(&text)
        .unwrap_or_else(|error| panic!("decode the fixture: {error}"));
    assert_eq!(decoded_target, target);
    let execution = run_ok(&decoded, &mut memory);
    assert_eq!(execution.lanes, 12);
    assert_eq!(execution.fault, None);
    let data: Vec<f32> = (0..10).map(|v| v as f32 + 0.5).collect();
    assert_eq!(
        memory.buffer("out").unwrap().f32s(),
        data,
        "the decoded document writes the guarded tail: {text}"
    );
}
