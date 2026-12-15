//! The oracle at the edges of its exact arithmetic: no panic, a named error,
//! the defined result, or the ruled envelope trap.
mod common;

use radix_kir::fold::FoldOp;
use radix_kir::ir::ArithOp;
use radix_kir::semantics::NumericError;
use radix_kir::{Program, ScalarType};
use radix_kir_oracle::{
    Execution, FaultKind, Memory, OracleError, run, run_reference, unsupported,
};

fn trap_of(result: Result<Execution, OracleError>) -> FaultKind {
    result
        .unwrap_or_else(|e| panic!("aborted: {e}"))
        .fault
        .expect("a fault")
        .kind
}

fn i64s(memory: &Memory) -> Vec<i64> {
    memory
        .buffer("out")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn u64s(memory: &Memory) -> Vec<u64> {
    memory
        .buffer("out")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn does_not_fit(result: &Result<Execution, OracleError>) -> bool {
    matches!(
        result,
        Err(OracleError::Numeric {
            error: NumericError::OutOfRange { .. },
            ..
        })
    )
}

// ---- ruling 17: the integer envelope -------------------------------------------

/// `i64::MAX + 1` is `2^63`, inside the envelope: the sum is exact, so the
/// `i64` cell's trapping store is the only trap, at the store.
#[test]
fn one_past_i64_max_stays_exact_until_the_i64_cell_traps_it() {
    let (p, mut memory) = common::oracle::one_past_i64_max_case();
    let execution = run(&p, &mut memory).unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(
        execution.fault.map(|f| f.kind),
        Some(FaultKind::Trap(NumericError::OutOfRange {
            value: "9223372036854775808".into(),
            to: ScalarType::I64,
        }))
    );
    assert_eq!(i64s(&memory), vec![0]);
}

/// `(i64::MAX + 1) / 2` is `2^62`: the intermediate `2^63` stays inside the
/// envelope, so the division is exact and the cell holds the answer.
#[test]
fn a_sum_above_i64_max_is_exact_inside_the_envelope() {
    let (p, mut memory) = common::limits::sum_above_i64_max_divided_by_two();
    let result = run(&p, &mut memory);
    result.unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(i64s(&memory), vec![4_611_686_018_427_387_904]);
}

/// Both envelope edges are exact; one past either edge is an intermediate
/// outside the envelope, which faults the lane instead of wrapping.
#[test]
fn the_envelope_edges_are_exact_and_the_next_value_each_way_traps() {
    let (p, mut memory) = common::limits::envelope_minimum();
    let (result, memory) = (run(&p, &mut memory), memory);
    result.unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(i64s(&memory), vec![i64::MIN]);
    let (p, mut memory) = common::limits::envelope_maximum();
    let (result, memory) = (run(&p, &mut memory), memory);
    result.unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(u64s(&memory), vec![u64::MAX]);
    for (what, p, mut memory) in common::limits::outside_envelope_cases() {
        let result = run(&p, &mut memory);
        assert!(
            matches!(
                trap_of(result),
                FaultKind::Trap(NumericError::OutsideEnvelope { .. })
            ),
            "{what}"
        );
    }
}

#[test]
fn complementing_the_bottom_of_the_envelope_is_exact() {
    // `∼ x` is `-x - 1`: for -2^63 that is 2^63 - 1, inside the envelope, and
    // it does not fit a 32-bit cell: a named error, not an abort.
    let (p, mut memory) = common::limits::complement_envelope_minimum_to_i32();
    let result = run(&p, &mut memory);
    assert!(does_not_fit(&result), "{result:?}");
    // For 2^64 - 1 it is -2^64, one past the bottom: an envelope trap.
    let (p, mut memory) = common::limits::not_u64_max_i64();
    assert!(matches!(
        trap_of(run(&p, &mut memory)),
        FaultKind::Trap(NumericError::OutsideEnvelope { .. })
    ));
}

#[test]
fn the_absolute_value_at_the_envelope_edges_is_exact() {
    // |-2^63| is 2^63 and |2^64 - 1| is 2^64 - 1: both inside the envelope.
    let (p, mut memory) = common::limits::absolute_envelope_minimum();
    let result = run(&p, &mut memory);
    result.unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(u64s(&memory), vec![1u64 << 63]);
    let (p, mut memory) = common::limits::absolute_u64_maximum();
    let result = run(&p, &mut memory);
    result.unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(u64s(&memory), vec![u64::MAX]);
}

#[test]
fn shifting_left_is_exact_inside_the_envelope_and_traps_outside_it() {
    // Zero shifted by any count is zero.
    let (p, mut memory) = common::limits::zero_shift_to_i32();
    let zero = run(&p, &mut memory);
    assert!(zero.is_ok(), "{zero:?}");
    // -1 << 63 is -2^63: inside the envelope (and not a 32-bit cell).
    let (p, mut memory) = common::limits::shifted_signed_edge_to_i32();
    let edge = run(&p, &mut memory);
    assert!(does_not_fit(&edge), "{edge:?}");
    // 1 << 64 is 2^64 and 3 << 63 is 1.5 * 2^64: past the envelope.
    for (what, make) in [
        (
            "1 << 64",
            common::limits::overflowing_unsigned_shift as fn() -> (Program, Memory),
        ),
        ("3 << 63", common::limits::overflowing_shift_three),
    ] {
        let (p, mut memory) = make();
        assert!(
            matches!(
                trap_of(run(&p, &mut memory)),
                FaultKind::Trap(NumericError::OutsideEnvelope { .. })
            ),
            "{what}"
        );
    }
    // An ordinary shift keeps its value.
    let (p, mut memory) = common::limits::ordinary_shift_to_i32();
    run(&p, &mut memory).expect("runs");
    assert_eq!(memory.buffer("out").unwrap().i32s(), vec![80]);
}

#[test]
fn a_negative_shift_count_is_a_fault_of_the_lane() {
    for op in [ArithOp::Shl, ArithOp::Shr, ArithOp::WrapShl] {
        let (p, mut memory) = common::limits::negative_shift(op);
        let execution = run(&p, &mut memory).unwrap_or_else(|e| panic!("{op:?} aborted: {e}"));
        let fault = execution.fault.expect("a fault");
        assert_eq!(fault.lane, 0);
        assert_eq!(
            fault.kind,
            FaultKind::Trap(NumericError::NegativeShift { count: -1 })
        );
    }
}

#[test]
fn a_finished_lane_does_not_overflow_the_loop_index() {
    // Lane 0 starts at the top of the envelope, past its bound; lane 1
    // iterates. Stepping the finished lane must not abort the run.
    let (p, mut memory) = common::limits::finished_lane_loop();
    run(&p, &mut memory).unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(memory.buffer("out").unwrap().i32s(), vec![0, 7]);
}

#[test]
fn a_scan_does_not_borrow_a_variable_id_of_the_program() {
    // The program binds the highest variable id itself and reads it in the
    // scan's output index.
    let (p, mut memory) = common::limits::scan_highest_var_id();
    run(&p, &mut memory).unwrap_or_else(|e| panic!("aborted: {e}"));
    assert_eq!(
        memory.buffer("out").unwrap().f32s(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn a_cooperative_fold_over_lane_dependent_elements_is_refused() {
    let (p, mut memory) = common::limits::cooperative_fold(true);
    let result = run(&p, &mut memory);
    assert!(
        matches!(result, Err(OracleError::Fold { .. })),
        "{result:?}"
    );
}

#[test]
fn a_cooperative_fold_over_uniform_elements_still_runs() {
    let (p, mut memory) = common::limits::cooperative_fold(false);
    run(&p, &mut memory).expect("runs");
    assert_eq!(memory.buffer("out").unwrap().f32s(), vec![6.0; 4]);
}

// ---- H-06: the exact sum -------------------------------------------------------

fn reference_sum(values: &[f64]) -> f64 {
    let (p, mut memory) = common::limits::reference_sum(values);
    run_reference(&p, &mut memory).expect("runs");
    memory.reference("out").unwrap()[0]
}

#[test]
fn the_exact_sum_of_finite_values_that_overflow_is_infinity_not_nan() {
    assert_eq!(reference_sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
    assert_eq!(reference_sum(&[-f64::MAX, -f64::MAX]), f64::NEG_INFINITY);
}

#[test]
fn the_exact_sum_is_finite_when_the_overflow_is_only_in_the_middle() {
    // The exact sum is f64::MAX; a running sum passes through infinity.
    assert_eq!(reference_sum(&[f64::MAX, f64::MAX, -f64::MAX]), f64::MAX);
    assert_eq!(
        reference_sum(&[f64::MAX, 1.0, f64::MAX, -f64::MAX, -f64::MAX, 0.5]),
        1.5
    );
    // Ordinary sums keep their exact rounding.
    assert_eq!(reference_sum(&[1e100, 1.0, -1e100]), 1.0);
    assert_eq!(reference_sum(&[0.1; 10]), 1.0);
}

// ---- integer folds -----------------------------------------------------------

/// A serial fold of `op` over the `elem` cells of `values`, stored to a cell of
/// `output`.
fn int_fold(
    op: FoldOp,
    elem: ScalarType,
    output: ScalarType,
    values: &[u64],
) -> (Result<Execution, OracleError>, Memory) {
    let (p, mut memory) = common::limits::int_fold(op, elem, output, values);
    let result = run(&p, &mut memory);
    (result, memory)
}

#[test]
fn an_integer_fold_is_exact_up_to_the_top_of_the_envelope() {
    // 2^64 - 1 is the last value inside the envelope: reaching it is exact.
    let (result, memory) = int_fold(
        FoldOp::Sum,
        ScalarType::U64,
        ScalarType::U64,
        &[u64::MAX - 5, 3, 2],
    );
    assert!(result.unwrap().fault.is_none());
    assert_eq!(
        memory.buffer("out").unwrap().bytes(),
        u64::MAX.to_le_bytes()
    );
    let (result, memory) = int_fold(
        FoldOp::Product,
        ScalarType::U64,
        ScalarType::U64,
        &[1 << 32, 1 << 31, 1 << 0],
    );
    assert!(result.unwrap().fault.is_none());
    assert_eq!(
        memory.buffer("out").unwrap().bytes(),
        (1u64 << 63).to_le_bytes()
    );
    // The extrema of values past the top of `i64` order as unsigned numbers.
    let (result, memory) = int_fold(
        FoldOp::Max,
        ScalarType::U64,
        ScalarType::U64,
        &[1, u64::MAX, 1 << 63],
    );
    assert!(result.unwrap().fault.is_none());
    assert_eq!(
        memory.buffer("out").unwrap().bytes(),
        u64::MAX.to_le_bytes()
    );
    let (result, memory) = int_fold(
        FoldOp::Min,
        ScalarType::U64,
        ScalarType::U64,
        &[7, u64::MAX, 1 << 63],
    );
    assert!(result.unwrap().fault.is_none());
    assert_eq!(memory.buffer("out").unwrap().bytes(), 7u64.to_le_bytes());
}

#[test]
fn an_integer_fold_whose_running_total_leaves_the_envelope_faults() {
    // 2^64 - 1 + 1 is outside the envelope, whatever the cell it would land in.
    let (result, _) = int_fold(
        FoldOp::Sum,
        ScalarType::U64,
        ScalarType::U64,
        &[u64::MAX, 1],
    );
    assert!(matches!(
        trap_of(result),
        FaultKind::Trap(NumericError::OutsideEnvelope { .. })
    ));
    // So is a product past the top, even one past `i128`.
    let (result, _) = int_fold(
        FoldOp::Product,
        ScalarType::U64,
        ScalarType::U64,
        &[u64::MAX, u64::MAX, u64::MAX],
    );
    assert!(matches!(
        trap_of(result),
        FaultKind::Trap(NumericError::OutsideEnvelope { .. })
    ));
    // The bottom: -2^63 - 1.
    let (result, _) = int_fold(
        FoldOp::Sum,
        ScalarType::I64,
        ScalarType::I64,
        &[i64::MIN as u64, u64::MAX],
    );
    assert!(matches!(
        trap_of(result),
        FaultKind::Trap(NumericError::OutsideEnvelope { .. })
    ));
}

// ---- M-05: refused up front -----------------------------------------------------

#[test]
fn a_bf16_local_is_refused_before_anything_runs() {
    let (p, _) = common::limits::bf16_local();
    assert!(
        unsupported(&p).iter().any(|name| name.contains("bf16")),
        "{:?}",
        unsupported(&p)
    );
}

#[test]
fn an_integer_arg_extremum_runs_and_ties_go_to_the_first_index() {
    for (op, expected) in [(FoldOp::ArgMax, 1u32), (FoldOp::ArgMin, 0)] {
        let (p, mut memory) = common::limits::arg_extremum(op);
        assert_eq!(unsupported(&p), Vec::<String>::new());
        run(&p, &mut memory).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        assert_eq!(
            memory.buffer("out").unwrap().u32s(),
            vec![expected],
            "{op:?}"
        );
    }
}

// ---- the 32-bit index domain ------------------------------------------------------

#[test]
fn a_launch_outside_the_index_domain_is_refused_by_name() {
    let (p, mut memory) = common::limits::index_domain();
    let result = run(&p, &mut memory);
    assert!(
        matches!(result, Err(OracleError::IndexDomain(ref e)) if e.buffer == "in"),
        "{result:?}"
    );
}

// ---- packed loads and targets -------------------------------------------------------

#[test]
fn a_negative_packed_load_offset_is_out_of_bounds() {
    let (p, mut memory) = common::limits::negative_packed_load();
    let result = run(&p, &mut memory);
    assert!(
        matches!(result, Err(OracleError::OutOfBounds { index: -4, .. })),
        "{result:?}"
    );
}

#[test]
fn a_program_for_an_unknown_target_is_refused_by_name() {
    let (p, mut memory) = common::limits::unknown_target();
    let result = run(&p, &mut memory);
    match result {
        Err(OracleError::UnknownTarget(id)) => assert_eq!(id.0, "not-a-target"),
        other => panic!("{other:?}"),
    }
}
