//! Cooperative constructs in exact and f64 modes, including isolation and refusals.
mod common;

use radix_kir::fold::{FoldScope, SlotOrder};
use radix_kir::scan::{ScanOp, ScanOrder, ScanTotal};
use radix_kir::{Program, ScalarType, Size};
use radix_kir_oracle::{Buffer, Config, Memory, Mode, OracleError, run_with, unsupported};

#[test]
fn a_routine_stage_is_refused_before_any_stage_runs() {
    let (p, mut m) = common::cooperative::routine_stage();
    let error =
        radix_kir_oracle::run(&p, &mut m).expect_err("the oracle executes kernel bodies only");
    match error {
        OracleError::RoutineStage { stage, routine } => {
            assert_eq!((stage, routine.as_str()), (1, "gemm_f32"))
        }
        other => panic!("expected RoutineStage, got {other:?}"),
    }
}

fn execute(p: &Program, mode: Mode, n: usize) -> Memory {
    assert_eq!(unsupported(p), Vec::<String>::new());
    let mut m = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, n));
    let result = run_with(
        p,
        &mut m,
        Config {
            mode,
            ..Config::default()
        },
    )
    .unwrap();
    assert!(result.fault.is_none());
    m
}
fn values(m: &Memory, mode: Mode) -> Vec<f64> {
    if mode == Mode::Reference {
        m.reference("out").unwrap().to_vec()
    } else {
        m.buffer("out")
            .unwrap()
            .f32s()
            .into_iter()
            .map(f64::from)
            .collect()
    }
}

#[test]
fn barriers_in_nested_counted_and_uncounted_loops_publish_shared_writes() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, _) = common::cooperative::nested_loop_barriers();
        let m = execute(&p, mode, 8);
        assert_eq!(
            values(&m, mode),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        );
    }
}

#[test]
fn cooperative_defined_folds_share_the_full_domain_and_keep_the_stated_order() {
    for mode in [Mode::Exact, Mode::Reference] {
        for scope in [FoldScope::Workgroup, FoldScope::Subgroup] {
            let (p, _) = common::cooperative::defined_fold_scope(scope);
            let m = execute(&p, mode, 4);
            assert_eq!(values(&m, mode), vec![2.0; 4]);
        }
    }
}

#[test]
fn stages_keep_unrounded_float_scratch_and_zero_scratch_initializes_each_run() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, _) = common::cooperative::scratch_rounding();
        for _ in 0..2 {
            let m = execute(&p, mode, 1);
            assert_eq!(
                values(&m, mode),
                vec![if mode == Mode::Exact { 0.0 } else { 1.0 }]
            );
        }
    }
}

#[test]
fn blocked_scans_cover_sum_product_inclusive_exclusive_and_carry_orders() {
    for mode in [Mode::Exact, Mode::Reference] {
        for op in [ScanOp::Sum, ScanOp::Product] {
            for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
                for carry in [SlotOrder::Ascending, SlotOrder::Halving] {
                    let p = match (op, total, carry) {
                        (ScanOp::Sum, ScanTotal::Inclusive, SlotOrder::Ascending) => {
                            common::cooperative::blocked_sum_inclusive_ascending().0
                        }
                        (ScanOp::Sum, ScanTotal::Inclusive, SlotOrder::Halving) => {
                            common::cooperative::blocked_sum_inclusive_halving().0
                        }
                        (ScanOp::Sum, ScanTotal::Exclusive, SlotOrder::Ascending) => {
                            common::cooperative::blocked_sum_exclusive_ascending().0
                        }
                        (ScanOp::Sum, ScanTotal::Exclusive, SlotOrder::Halving) => {
                            common::cooperative::blocked_sum_exclusive_halving().0
                        }
                        (ScanOp::Product, ScanTotal::Inclusive, SlotOrder::Ascending) => {
                            common::cooperative::blocked_product_inclusive_ascending().0
                        }
                        (ScanOp::Product, ScanTotal::Inclusive, SlotOrder::Halving) => {
                            common::cooperative::blocked_product_inclusive_halving().0
                        }
                        (ScanOp::Product, ScanTotal::Exclusive, SlotOrder::Ascending) => {
                            common::cooperative::blocked_product_exclusive_ascending().0
                        }
                        (ScanOp::Product, ScanTotal::Exclusive, SlotOrder::Halving) => {
                            common::cooperative::blocked_product_exclusive_halving().0
                        }
                        _ => unreachable!(),
                    };
                    let m = execute(&p, mode, 7);
                    let want = (0..7)
                        .map(|i| {
                            let n = i + i32::from(total == ScanTotal::Inclusive);
                            if op == ScanOp::Sum {
                                f64::from(n * 2)
                            } else {
                                2f64.powi(n)
                            }
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(values(&m, mode), want);
                }
            }
        }
    }
}

#[test]
fn divergent_barriers_and_uninitialized_memory_are_named_errors() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, _) = common::cooperative::divergent_barrier();
        let err = run_with(
            &p,
            &mut Memory::new(),
            Config {
                mode,
                ..Config::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("divergent workgroup collective"));
        let (p, _) = common::cooperative::uninitialized_private();
        let err = run_with(
            &p,
            &mut Memory::new(),
            Config {
                mode,
                ..Config::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("uninitialized private memory `a`"));
    }
}

#[test]
fn every_stage_is_refused_up_front_and_empty_counted_loops_have_a_budget() {
    let (p, _) = common::cooperative::unsupported_second_stage();
    assert_eq!(unsupported(&p), vec!["subgroup lane"]);
    let (p, _) = common::cooperative::empty_counted_loop();
    assert!(matches!(
        run_with(
            &p,
            &mut Memory::new(),
            Config {
                step_limit: 10,
                ..Config::default()
            }
        ),
        Err(OracleError::StepLimit { .. })
    ));
}

#[test]
fn blocked_scan_bits_differ_from_a_serial_scan_and_reference_retains_cancellation() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, mut m) = common::cooperative::blocked_scan_cancellation();
        run_with(
            &p,
            &mut m,
            Config {
                mode,
                ..Config::default()
            },
        )
        .unwrap();
        assert_eq!(
            values(&m, mode),
            if mode == Mode::Exact {
                vec![1.0e8, 1.0e8, 0.0, 0.0, 1.0]
            } else {
                vec![1.0e8, 100_000_001.0, 1.0, 2.0, 3.0]
            }
        );
    }
}

#[test]
fn integer_scans_stay_exact_in_reference_mode_and_allow_in_place_output() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, mut m) = common::cooperative::integer_scan_in_place();
        run_with(
            &p,
            &mut m,
            Config {
                mode,
                ..Config::default()
            },
        )
        .unwrap();
        assert_eq!(m.buffer("data").unwrap().i32s(), vec![0, 1, 3, 6, 10]);
    }
}

#[test]
fn an_early_return_or_fault_cannot_abandon_a_later_barrier() {
    for mode in [Mode::Exact, Mode::Reference] {
        for fault in [false, true] {
            let (p, _) = common::cooperative::early_exit_before_barrier(fault);
            let error = run_with(
                &p,
                &mut Memory::new(),
                Config {
                    mode,
                    ..Config::default()
                },
            )
            .unwrap_err();
            assert!(error.to_string().contains("divergent workgroup collective"));
        }
    }
}

#[test]
fn shared_and_private_arrays_reset_at_their_ownership_boundaries() {
    for mode in [Mode::Exact, Mode::Reference] {
        for private in [false, true] {
            let (p, _) = common::cooperative::uninitialized_shared_or_private(private);
            let err = run_with(
                &p,
                &mut Memory::new(),
                Config {
                    mode,
                    ..Config::default()
                },
            )
            .unwrap_err();
            assert!(err.to_string().contains("uninitialized"));
        }
    }
}

#[test]
fn a_scan_cannot_silently_choose_a_physical_lanes_domain() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, mut m) = common::cooperative::lane_dependent_scan();
        let error = run_with(
            &p,
            &mut m,
            Config {
                mode,
                ..Config::default()
            },
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("lane-dependent scan domain or output")
        );
    }
}

#[test]
fn counted_loop_break_is_lane_local_and_consumed_by_the_nearest_loop() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, _) = common::cooperative::counted_loop_break();
        let m = execute(&p, mode, 4);
        assert_eq!(values(&m, mode), vec![20.0, 22.0, 24.0, 26.0]);
    }
}

// ---- two-level scan carry order -------------------------------------------

fn integer_scan(op: ScanOp, total: ScanTotal, order: ScanOrder, values: &[i32]) -> Program {
    common::cooperative::integer_scan_case(op, total, order, values).0
}

fn float_scan(op: ScanOp, total: ScanTotal, order: ScanOrder, values: &[f32]) -> Program {
    common::cooperative::float_scan_case(op, total, order, values).0
}

fn run_ints(p: &Program, mode: Mode, values: &[i32]) -> Vec<i32> {
    let mut m = Memory::new()
        .with_buffer("data", Buffer::from_i32(values))
        .with_buffer("out", Buffer::zeroed(ScalarType::I32, values.len()));
    run_with(
        p,
        &mut m,
        Config {
            mode,
            ..Config::default()
        },
    )
    .unwrap();
    m.buffer("out").unwrap().i32s()
}

/// The sequential total of `values` under `op`, one store per element.
fn sequential(values: &[i32], op: ScanOp, total: ScanTotal) -> Vec<i32> {
    let mut out = Vec::new();
    let mut acc = i128::from(u8::from(op != ScanOp::Sum));
    for &value in values {
        if total == ScanTotal::Exclusive {
            out.push(i32::try_from(acc).expect("a test total that fits i32"));
        }
        acc = if op == ScanOp::Sum {
            acc + i128::from(value)
        } else {
            acc * i128::from(value)
        };
        if total == ScanTotal::Inclusive {
            out.push(i32::try_from(acc).expect("a test total that fits i32"));
        }
    }
    out
}

/// A two-level order folds block carries within groups and then the group
/// totals; on integers both levels are exact, so it must equal the blocked
/// order and the sequential total element for element.
#[test]
fn two_level_and_blocked_scans_agree_exactly_on_integer_sums_and_products() {
    let values: Vec<i32> = (1..=11).collect();
    for mode in [Mode::Exact, Mode::Reference] {
        for op in [ScanOp::Sum, ScanOp::Product] {
            for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
                for carry in [SlotOrder::Ascending, SlotOrder::Halving] {
                    let blocked = integer_scan(
                        op,
                        total,
                        ScanOrder::Blocked {
                            block: Size::lit(2),
                            carry_order: carry,
                        },
                        &values,
                    );
                    let two_level = integer_scan(
                        op,
                        total,
                        ScanOrder::TwoLevel {
                            block: Size::lit(2),
                            group: Size::lit(2),
                            carry_order: carry,
                        },
                        &values,
                    );
                    let want = sequential(&values, op, total);
                    assert_eq!(run_ints(&blocked, mode, &values), want);
                    assert_eq!(run_ints(&two_level, mode, &values), want);
                }
            }
        }
    }
}

/// The extremum has no identity: each group total, group carry and in-group
/// carry starts from its first element, and the result is still the sequential
/// prefix maximum.
#[test]
fn two_level_extremum_scans_keep_the_sequential_prefix() {
    let values: Vec<i32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
    for carry in [SlotOrder::Ascending, SlotOrder::Halving] {
        let two_level = integer_scan(
            ScanOp::Max,
            ScanTotal::Inclusive,
            ScanOrder::TwoLevel {
                block: Size::lit(2),
                group: Size::lit(2),
                carry_order: carry,
            },
            &values,
        );
        assert_eq!(
            run_ints(&two_level, Mode::Exact, &values),
            vec![3, 3, 4, 4, 5, 9, 9, 9]
        );
    }
}

/// The association decides the bits of a float scan: the blocked ascending
/// carry keeps `1e8 + 1 - 1e8 + 1` in the running total, while the two-level
/// halving carry finishes group 0 as `(1e8 - 1e8) + (1 + 1)`.
#[test]
fn two_level_float_carries_differ_from_the_blocked_order_by_association() {
    let values = [1.0e8, 1.0, -1.0e8, 1.0, 1.0, 1.0, 1.0, 1.0];
    let blocked = float_scan(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        ScanOrder::Blocked {
            block: Size::lit(1),
            carry_order: SlotOrder::Ascending,
        },
        &values,
    );
    let halving = float_scan(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        ScanOrder::TwoLevel {
            block: Size::lit(1),
            group: Size::lit(4),
            carry_order: SlotOrder::Halving,
        },
        &values,
    );
    assert_eq!(
        values_of(&blocked, &values),
        vec![1.0e8, 1.0e8, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );
    assert_eq!(
        values_of(&halving, &values),
        vec![1.0e8, 1.0e8, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

fn values_of(p: &Program, values: &[f32]) -> Vec<f32> {
    let mut m = Memory::new()
        .with_buffer("data", Buffer::from_f32(values))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, values.len()));
    run_with(p, &mut m, Config::default()).unwrap();
    m.buffer("out").unwrap().f32s()
}

#[test]
fn a_workgroup_broadcast_gives_every_lane_lane_zeros_value() {
    for mode in [Mode::Exact, Mode::Reference] {
        let (p, mut m) = common::cooperative::workgroup_broadcast();
        let result = run_with(
            &p,
            &mut m,
            Config {
                mode,
                ..Config::default()
            },
        )
        .unwrap();
        assert!(result.fault.is_none());
        assert_eq!(m.buffer("out").unwrap().u32s(), vec![7; 4], "{mode:?}");
    }
}

#[test]
fn workgroup_broadcast_evaluates_only_lane_zero() {
    use radix_kir::build::expr::{thread_x, workgroup_broadcast};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, Target};

    let mut k = KernelBuilder::new("broadcast_guarded_load");
    let input = k.buffer("input", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let value = k.bind(workgroup_broadcast(input.load(thread_x())));
    k.store(out.at(thread_x()), value);
    let target = Target::metal();
    let mut p = ProgramBuilder::new("broadcast_guarded_load", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    let mut memory = Memory::new()
        .with_buffer("input", Buffer::from_u32(&[23]))
        .with_buffer("out", Buffer::zeroed(ScalarType::U32, 4));
    let result = run_with(&p.build(), &mut memory, Config::default()).unwrap();
    assert!(result.fault.is_none());
    assert_eq!(memory.buffer("out").unwrap().u32s(), vec![23; 4]);
}
