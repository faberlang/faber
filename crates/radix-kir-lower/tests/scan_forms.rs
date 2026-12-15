//! The scan forms beyond the sums: extremum scans (floats with NaN and signed
//! zeros, integers), the count of a boolean source, and all and any. Built,
//! validated, printed, and run against the independent oracle, the oracle's
//! own `Scan` statement (the specification), a sequential reference written
//! here, and on a physical Metal device.
//!
//! The extremum is the reductions' own law: a number beats a NaN, the earlier
//! of two equal values stays (so `0.0` and `-0.0` keep the first), and a
//! prefix of NaNs is a NaN. A count is the sum of the flags; all and any are
//! the minimum and maximum of the flags.
#![allow(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "test arithmetic over small shapes; exact compares are intended"
)]
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, SlotOrder, defined_ordered};
use radix_kir::scan::{ScanOp, ScanOrder, ScanTotal};
use radix_kir::{
    Access, Determinism, KernelTier, Launch, Program, ScalarType, Size, Stmt, Target, validate,
};
use radix_kir_lower::LowerError;
use radix_kir_lower::scan::{BLOCK, GROUP_BLOCKS, ScanSpec, build};
use radix_kir_oracle::{Buffer, Memory, run};

fn spec(
    op: ScanOp,
    total: ScanTotal,
    (source, carrier, output): (ScalarType, ScalarType, ScalarType),
    reverse: bool,
) -> ScanSpec {
    ScanSpec {
        name: "scan".into(),
        op,
        total,
        order: ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        },
        reverse,
        group: None,
        carrier,
        term_conversion: None,
        term: None,
        value: radix_kir_lower::lane::ReduceValue::Number,
        source: ("b0".into(), source, 1),
        output: ("b1".into(), output),
        determinism: Determinism::Bounded,
    }
}

fn program(spec: &ScanSpec, target: &Target) -> Program {
    build(spec, target, KernelTier::Default).expect("builds")
}

/// Block boundaries, a short tail and a single element.
const SIZES: [usize; 6] = [1, 63, 64, 65, 200, 1_000];

// ---------------------------------------------------------------------------
// Floats
// ---------------------------------------------------------------------------

fn floats(values: &[f32]) -> Memory {
    Memory::new()
        .with_buffer("b0", Buffer::from_f32(values))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, values.len()))
        .with_extent("b0", 0, values.len() as u64)
}

/// The sequential extremum: a number beats a NaN, and a tie keeps the earlier.
fn float_reference(op: ScanOp, values: &[f32], reverse: bool) -> Vec<f32> {
    let order: Vec<usize> = if reverse {
        (0..values.len()).rev().collect()
    } else {
        (0..values.len()).collect()
    };
    let mut out = vec![0.0; values.len()];
    let mut acc: Option<f32> = None;
    for position in order {
        let next = values[position];
        acc = Some(match acc {
            None => next,
            Some(a) => {
                let beats = if op == ScanOp::Max {
                    next > a
                } else {
                    next < a
                };
                if !next.is_nan() && (a.is_nan() || beats) {
                    next
                } else {
                    a
                }
            }
        });
        out[position] = acc.unwrap();
    }
    out
}

fn same_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        let same = (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits();
        assert!(
            same,
            "{what} at {at}: got {g:?} ({:#x}), want {w:?}",
            g.to_bits()
        );
    }
}

fn pseudo(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // A few distinct values, so ties are common.
            f32::from((state >> 40) as u8 % 9) - 4.0
        })
        .collect()
}

/// The oracle's `Scan` statement with an explicit order: the specification of
/// a scan built for that order.
fn ordered_scan_statement(
    op: ScanOp,
    total: ScanTotal,
    count: usize,
    elem: ScalarType,
    order: ScanOrder,
) -> Program {
    let target = Target::metal();
    let mut program = ProgramBuilder::new("reference", &target, KernelTier::Default);
    let mut kernel = KernelBuilder::new("reference");
    let input = kernel.buffer("b0", elem, Access::Read);
    let output = kernel.buffer("b1", elem, Access::Write);
    kernel.scan(
        op,
        total,
        Size::lit(count as u64),
        Size::lit(BLOCK),
        SlotOrder::Ascending,
        |index| input.load(index),
        |index| output.at(index),
    );
    let mut kernel = kernel.finish();
    match kernel.body.last_mut() {
        Some(Stmt::Scan(scan)) => scan.order = order,
        _ => panic!("the scan is the kernel's last statement"),
    }
    program.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    program.build()
}

/// The oracle's `Scan` statement: the specification of the staged program.
fn scan_statement(op: ScanOp, count: usize, elem: ScalarType) -> Program {
    ordered_scan_statement(
        op,
        ScanTotal::Inclusive,
        count,
        elem,
        ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        },
    )
}

/// Inputs that put NaNs and signed zeros where the blocked order is easiest to
/// get wrong: at the start, on block boundaries, over a whole block, and
/// everywhere.
fn float_inputs(n: usize) -> Vec<(&'static str, Vec<f32>)> {
    let mut inputs = vec![("numbers", pseudo(3, n))];
    let mut nans = pseudo(5, n);
    for at in [0, 1, 63, 64, 65, 127, 128, n / 2, n.saturating_sub(1)] {
        if at < n {
            nans[at] = f32::NAN;
        }
    }
    inputs.push(("scattered NaNs", nans));
    // The first 70 elements (one whole block and part of the next) are NaN.
    let mut head = pseudo(7, n);
    for value in head.iter_mut().take(70) {
        *value = f32::NAN;
    }
    inputs.push(("a NaN head across a block", head));
    inputs.push(("all NaN", vec![f32::NAN; n]));
    // Ties between zeros of both signs: the earlier of two equal values stays.
    inputs.push((
        "zeros of both signs",
        (0..n)
            .map(|i| if (i / 3) % 2 == 0 { 0.0 } else { -0.0 })
            .collect(),
    ));
    inputs.push((
        "negative zero first",
        (0..n).map(|i| if i == 0 { -0.0 } else { 0.0 }).collect(),
    ));
    inputs.push((
        "positive zero first",
        (0..n).map(|i| if i == 0 { 0.0 } else { -0.0 }).collect(),
    ));
    inputs
}

/// Sizes off the block and group boundaries: the last element is in a short
/// block, and the last block is in a short group.
const OFF_BOUNDARY_SIZES: [usize; 6] = [65, 511, 513, 1_000, 4_097, 16_449];

#[test]
fn f32_sum_and_product_scans_give_the_oracle_bits_in_both_orders_off_the_boundaries() {
    let types = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    let orders = [
        ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        },
        ScanOrder::TwoLevel {
            block: Size::lit(BLOCK),
            group: Size::lit(GROUP_BLOCKS),
            carry_order: SlotOrder::Ascending,
        },
    ];
    for op in [ScanOp::Sum, ScanOp::Product] {
        for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
            for n in OFF_BOUNDARY_SIZES {
                let values: Vec<f32> = match op {
                    ScanOp::Product => (0..n).map(|i| 1.0 + (i % 7) as f32 * 0.001).collect(),
                    _ => (0..n).map(|i| ((i * 7) % 11) as f32 - 4.0).collect(),
                };
                for order in &orders {
                    let mut s = spec(op, total, types, false);
                    s.order = order.clone();
                    let mut staged = floats(&values);
                    run(&program(&s, &Target::metal()), &mut staged)
                        .unwrap_or_else(|e| panic!("{op:?} {total:?} n={n}: {e}"));
                    let mut specified = floats(&values);
                    run(
                        &ordered_scan_statement(op, total, n, ScalarType::F32, order.clone()),
                        &mut specified,
                    )
                    .unwrap();
                    same_bits(
                        &staged.buffer("b1").unwrap().f32s(),
                        &specified.buffer("b1").unwrap().f32s(),
                        &format!("{op:?} {total:?} n={n} {order:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn a_float_extremum_scan_follows_the_reduction_law_for_nan_and_signed_zeros() {
    let types = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    for op in [ScanOp::Max, ScanOp::Min] {
        for reverse in [false, true] {
            for n in SIZES {
                let p = program(
                    &spec(op, ScanTotal::Inclusive, types, reverse),
                    &Target::metal(),
                );
                for (what, values) in float_inputs(n) {
                    let mut m = floats(&values);
                    run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} {what} n={n}: {e}"));
                    same_bits(
                        &m.buffer("b1").unwrap().f32s(),
                        &float_reference(op, &values, reverse),
                        &format!("{op:?} reverse={reverse} {what} n={n}"),
                    );
                }
            }
        }
    }
}

#[test]
fn a_forward_float_extremum_scan_gives_the_bits_of_the_scan_statement() {
    let types = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    for op in [ScanOp::Max, ScanOp::Min] {
        for n in SIZES {
            let p = program(
                &spec(op, ScanTotal::Inclusive, types, false),
                &Target::metal(),
            );
            for (what, values) in float_inputs(n) {
                let mut staged = floats(&values);
                run(&p, &mut staged).unwrap();
                let mut specified = floats(&values);
                run(&scan_statement(op, n, ScalarType::F32), &mut specified)
                    .unwrap_or_else(|e| panic!("{op:?} {what} n={n}: {e}"));
                same_bits(
                    &staged.buffer("b1").unwrap().f32s(),
                    &specified.buffer("b1").unwrap().f32s(),
                    &format!("{op:?} {what} n={n}"),
                );
            }
        }
    }
}

#[test]
fn a_prefix_of_nans_stays_nan_until_a_number_arrives() {
    let types = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    let p = program(
        &spec(ScanOp::Max, ScanTotal::Inclusive, types, false),
        &Target::metal(),
    );
    let mut values = vec![f32::NAN; 130];
    values[100] = -3.0;
    values[110] = 2.0;
    let mut m = floats(&values);
    run(&p, &mut m).unwrap();
    let got = m.buffer("b1").unwrap().f32s();
    assert!(got[..100].iter().all(|v| v.is_nan()));
    assert!(got[100..110].iter().all(|v| *v == -3.0));
    assert!(got[110..].iter().all(|v| *v == 2.0));
}

/// A scan is a running reduction: the element that has seen the whole source
/// (the last of a forward scan, the first of a reverse one) carries the bits
/// of the reduction over that source, NaNs and signed zeros included.
#[test]
fn the_full_prefix_of_an_extremum_scan_is_the_reduction() {
    let types = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    for (op, fold) in [(ScanOp::Max, FoldOp::Max), (ScanOp::Min, FoldOp::Min)] {
        for reverse in [false, true] {
            for n in SIZES {
                let p = program(
                    &spec(op, ScanTotal::Inclusive, types, reverse),
                    &Target::metal(),
                );
                for (what, values) in float_inputs(n) {
                    let mut m = floats(&values);
                    run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} {what} n={n}: {e}"));
                    let got = m.buffer("b1").unwrap().f32s();
                    let whole = if reverse { got[0] } else { got[n - 1] };
                    // The reduction ranks ties by ascending coordinate, so a
                    // reverse scan's "earlier" element is the reversed source's.
                    let source: Vec<f32> = if reverse {
                        values.iter().rev().copied().collect()
                    } else {
                        values.clone()
                    };
                    let reduced = defined_ordered(fold, &source, 64)
                        .expect("ordered fold")
                        .value;
                    same_bits(
                        &[whole],
                        &[reduced],
                        &format!("{op:?} reverse={reverse} {what} n={n}"),
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Integers
// ---------------------------------------------------------------------------

fn ints(values: &[i32]) -> Memory {
    Memory::new()
        .with_buffer("b0", Buffer::from_i32(values))
        .with_buffer("b1", Buffer::zeroed(ScalarType::I32, values.len()))
        .with_extent("b0", 0, values.len() as u64)
}

#[test]
fn an_integer_extremum_scan_is_the_running_extremum() {
    let types = (ScalarType::I32, ScalarType::I32, ScalarType::I32);
    for op in [ScanOp::Max, ScanOp::Min] {
        for reverse in [false, true] {
            for n in SIZES {
                let values: Vec<i32> = pseudo(11, n)
                    .iter()
                    .map(|v| *v as i32 * 1_000_003)
                    .collect();
                let p = program(
                    &spec(op, ScanTotal::Inclusive, types, reverse),
                    &Target::metal(),
                );
                let mut m = ints(&values);
                run(&p, &mut m).unwrap();
                let order: Vec<usize> = if reverse {
                    (0..n).rev().collect()
                } else {
                    (0..n).collect()
                };
                let mut want = vec![0; n];
                let mut acc: Option<i32> = None;
                for position in order {
                    let next = values[position];
                    let value = acc.map_or(next, |a| {
                        if op == ScanOp::Max {
                            a.max(next)
                        } else {
                            a.min(next)
                        }
                    });
                    acc = Some(value);
                    want[position] = value;
                }
                assert_eq!(
                    m.buffer("b1").unwrap().i32s(),
                    want,
                    "{op:?} reverse={reverse} n={n}"
                );
            }
        }
    }
}

#[test]
fn an_unsigned_extremum_scan_keeps_values_above_i32_max() {
    let types = (ScalarType::U32, ScalarType::U32, ScalarType::U32);
    let values: Vec<u32> = (0..200u32)
        .map(|i| i.wrapping_mul(40_000_001) ^ 0x8000_0000)
        .collect();
    for op in [ScanOp::Max, ScanOp::Min] {
        let p = program(
            &spec(op, ScanTotal::Inclusive, types, false),
            &Target::metal(),
        );
        let mut m = Memory::new()
            .with_buffer("b0", Buffer::from_u32(&values))
            .with_buffer("b1", Buffer::zeroed(ScalarType::U32, values.len()))
            .with_extent("b0", 0, values.len() as u64);
        run(&p, &mut m).unwrap();
        let mut acc = values[0];
        let want: Vec<u32> = values
            .iter()
            .map(|v| {
                acc = if op == ScanOp::Max {
                    acc.max(*v)
                } else {
                    acc.min(*v)
                };
                acc
            })
            .collect();
        assert_eq!(m.buffer("b1").unwrap().u32s(), want, "{op:?}");
    }
}

// ---------------------------------------------------------------------------
// Count, all and any of a boolean source
// ---------------------------------------------------------------------------

fn flags(values: &[bool], output: ScalarType) -> Memory {
    Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                ScalarType::Bool,
                values.iter().map(|v| u8::from(*v)).collect(),
            ),
        )
        .with_buffer("b1", Buffer::zeroed(output, values.len()))
        .with_extent("b0", 0, values.len() as u64)
}

fn flag_pattern(seed: u64, n: usize, density: u64) -> Vec<bool> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) % 100 < density
        })
        .collect()
}

#[test]
fn a_count_scan_sums_the_flags_inclusive_and_exclusive() {
    for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
        for reverse in [false, true] {
            for n in SIZES {
                let values = flag_pattern(13, n, 40);
                let types = (ScalarType::Bool, ScalarType::I32, ScalarType::I32);
                let p = program(&spec(ScanOp::Sum, total, types, reverse), &Target::metal());
                let mut m = flags(&values, ScalarType::I32);
                run(&p, &mut m).unwrap_or_else(|e| panic!("{total:?} n={n}: {e}"));
                let order: Vec<usize> = if reverse {
                    (0..n).rev().collect()
                } else {
                    (0..n).collect()
                };
                let mut want = vec![0i32; n];
                let mut count = 0;
                for position in order {
                    if total == ScanTotal::Exclusive {
                        want[position] = count;
                    }
                    count += i32::from(values[position]);
                    if total == ScanTotal::Inclusive {
                        want[position] = count;
                    }
                }
                assert_eq!(
                    m.buffer("b1").unwrap().i32s(),
                    want,
                    "{total:?} reverse={reverse} n={n}"
                );
            }
        }
    }
}

#[test]
fn all_and_any_scans_are_the_running_conjunction_and_disjunction() {
    // `all` is a minimum and `any` a maximum of the flags, held as words.
    for (op, all) in [(ScanOp::Min, true), (ScanOp::Max, false)] {
        for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
            for reverse in [false, true] {
                for n in SIZES {
                    // Dense for `all` (it stays true a while), sparse for `any`.
                    let values = flag_pattern(17, n, if all { 99 } else { 2 });
                    let types = (ScalarType::Bool, ScalarType::U32, ScalarType::Bool);
                    let p = program(&spec(op, total, types, reverse), &Target::metal());
                    let mut m = flags(&values, ScalarType::Bool);
                    run(&p, &mut m).unwrap_or_else(|e| {
                        panic!("{op:?} {total:?} reverse={reverse} n={n}: {e}")
                    });
                    let order: Vec<usize> = if reverse {
                        (0..n).rev().collect()
                    } else {
                        (0..n).collect()
                    };
                    let mut acc = all;
                    let mut want = vec![false; n];
                    for position in order {
                        if total == ScanTotal::Exclusive {
                            want[position] = acc;
                        }
                        acc = if all {
                            acc && values[position]
                        } else {
                            acc || values[position]
                        };
                        if total == ScanTotal::Inclusive {
                            want[position] = acc;
                        }
                    }
                    let got: Vec<bool> = m
                        .buffer("b1")
                        .unwrap()
                        .bytes()
                        .iter()
                        .map(|b| *b != 0)
                        .collect();
                    assert_eq!(got, want, "{op:?} {total:?} reverse={reverse} n={n}");
                }
            }
        }
    }
}

#[test]
fn all_and_any_cross_the_parallel_carry_tile_boundary() {
    let n = 256 * BLOCK as usize + 65;
    for (op, all) in [(ScanOp::Min, true), (ScanOp::Max, false)] {
        for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
            for reverse in [false, true] {
                let mut values = vec![all; n];
                let flip = if reverse { n - 33 } else { 33 };
                values[flip] = !all;
                let types = (ScalarType::Bool, ScalarType::U32, ScalarType::Bool);
                let p = program(&spec(op, total, types, reverse), &Target::metal());
                let mut result = flags(&values, ScalarType::Bool);
                run(&p, &mut result).unwrap();
                let output = result.buffer("b1").unwrap().bytes();
                let mut acc = all;
                for i in 0..n {
                    let pos = if reverse { n - 1 - i } else { i };
                    let before = acc;
                    acc = if all {
                        acc && values[pos]
                    } else {
                        acc || values[pos]
                    };
                    assert_eq!(
                        output[pos] != 0,
                        if total == ScanTotal::Exclusive {
                            before
                        } else {
                            acc
                        },
                        "{op:?} {total:?} reverse={reverse} pos={pos}"
                    );
                }
            }
        }
    }
}

#[test]
fn count_scan_round_trips_widened_output_cells_in_both_directions() {
    for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
        for reverse in [false, true] {
            for n in SIZES {
                let values = flag_pattern(29, n, 37);
                let types = (ScalarType::Bool, ScalarType::I32, ScalarType::I64);
                let p = program(&spec(ScanOp::Sum, total, types, reverse), &Target::metal());
                let mut m = flags(&values, ScalarType::I64);
                run(&p, &mut m)
                    .unwrap_or_else(|e| panic!("{total:?} reverse={reverse} n={n}: {e}"));
                let order: Vec<usize> = if reverse {
                    (0..n).rev().collect()
                } else {
                    (0..n).collect()
                };
                let mut want = vec![0i64; n];
                let mut count = 0i64;
                for position in order {
                    if total == ScanTotal::Exclusive {
                        want[position] = count;
                    }
                    count += i64::from(values[position]);
                    if total == ScanTotal::Inclusive {
                        want[position] = count;
                    }
                }
                let got: Vec<i64> = m
                    .buffer("b1")
                    .unwrap()
                    .bytes()
                    .chunks_exact(8)
                    .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
                    .collect();
                assert_eq!(got, want, "{total:?} reverse={reverse} n={n}");
            }
        }
    }
}

#[test]
fn integer_sum_scans_match_scalar_reference_and_fault_on_overflow() {
    let types = (ScalarType::I32, ScalarType::I32, ScalarType::I32);
    for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
        for reverse in [false, true] {
            let p = program(&spec(ScanOp::Sum, total, types, reverse), &Target::metal());
            validate(&p, &Target::metal()).unwrap();
            for kind in 0..4 {
                let values: Vec<i32> = (0..1100)
                    .map(|i| match kind {
                        0 => 0,
                        1 => i32::from(i == 1024),
                        2 => 1,
                        _ => i % 2,
                    })
                    .collect();
                let mut memory = ints(&values);
                let execution = run(&p, &mut memory).unwrap();
                assert!(execution.fault.is_none(), "{:?}", execution.fault);
                let mut expected = vec![0; values.len()];
                let mut sum = 0;
                for i in 0..values.len() {
                    let index = if reverse { values.len() - 1 - i } else { i };
                    if total == ScanTotal::Exclusive {
                        expected[index] = sum;
                    }
                    sum += values[index];
                    if total == ScanTotal::Inclusive {
                        expected[index] = sum;
                    }
                }
                assert_eq!(memory.buffer("b1").unwrap().i32s(), expected);
            }
            for edge in [[i32::MAX, 1], [i32::MIN, -1]] {
                let values = if reverse {
                    vec![edge[1], edge[0]]
                } else {
                    edge.to_vec()
                };
                let execution = run(&p, &mut ints(&values)).unwrap();
                assert!(matches!(
                    execution.fault.unwrap().kind,
                    radix_kir_oracle::FaultKind::Explicit {
                        code: radix_kir::FAULT_FATAL_ARITHMETIC,
                        ..
                    }
                ));
            }
            let mut memory = ints(&[3, -2, -1]);
            assert!(run(&p, &mut memory).unwrap().fault.is_none());
            let expected = match (total, reverse) {
                (ScanTotal::Inclusive, false) => vec![3, 1, 0],
                (ScanTotal::Exclusive, false) => vec![0, 3, 1],
                (ScanTotal::Inclusive, true) => vec![0, -3, -1],
                (ScanTotal::Exclusive, true) => vec![-3, -1, 0],
            };
            assert_eq!(memory.buffer("b1").unwrap().i32s(), expected);
        }
    }
    for elem in [ScalarType::U32, ScalarType::U64, ScalarType::I64] {
        let p = program(
            &spec(ScanOp::Sum, ScanTotal::Inclusive, (elem, elem, elem), false),
            &Target::metal(),
        );
        validate(&p, &Target::metal()).unwrap();
    }
}

// ---------------------------------------------------------------------------
// Refusals, validation and printing
// ---------------------------------------------------------------------------

#[test]
fn forms_outside_the_scope_are_refused_by_name() {
    let refused = |s: ScanSpec| match build(&s, &Target::metal(), KernelTier::Default) {
        Err(LowerError::NotYet { recipe }) => recipe,
        other => panic!("{other:?}"),
    };
    // Integer product remains refused.
    let int = (ScalarType::I32, ScalarType::I32, ScalarType::I32);
    assert_eq!(
        refused(spec(ScanOp::Product, ScanTotal::Inclusive, int, false)),
        "an integer sum or product scan"
    );
    // An exclusive extremum of numbers has no value for its first element.
    let float = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    for types in [float, int] {
        assert_eq!(
            refused(spec(ScanOp::Max, ScanTotal::Exclusive, types, false)),
            "an exclusive extremum scan"
        );
    }
    // The flags of an exclusive all and any scan do (the identity).
    let flags = (ScalarType::Bool, ScalarType::U32, ScalarType::Bool);
    assert!(
        build(
            &spec(ScanOp::Min, ScanTotal::Exclusive, flags, false),
            &Target::metal(),
            KernelTier::Default,
        )
        .is_ok()
    );
    // A float sum of another width, a mixed extremum, a count into a float.
    for (op, types) in [
        (
            ScanOp::Sum,
            (ScalarType::F64, ScalarType::F64, ScalarType::F64),
        ),
        (
            ScanOp::Max,
            (ScalarType::F32, ScalarType::F32, ScalarType::I32),
        ),
        (
            ScanOp::Max,
            (ScalarType::I32, ScalarType::F32, ScalarType::F32),
        ),
    ] {
        assert_eq!(
            refused(spec(op, ScanTotal::Inclusive, types, false)),
            "a scan over elements other than f32",
            "{op:?} {types:?}"
        );
    }
    let count_into_float = (ScalarType::Bool, ScalarType::F32, ScalarType::F32);
    assert!(matches!(
        build(
            &spec(ScanOp::Sum, ScanTotal::Inclusive, count_into_float, false),
            &Target::metal(),
            KernelTier::Default
        ),
        Err(LowerError::NotYet { .. } | LowerError::Shape { .. })
    ));
}

fn forms() -> Vec<(
    &'static str,
    ScanOp,
    ScanTotal,
    (ScalarType, ScalarType, ScalarType),
)> {
    let float = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    let int = (ScalarType::I32, ScalarType::I32, ScalarType::I32);
    let uint = (ScalarType::U32, ScalarType::U32, ScalarType::U32);
    let count = (ScalarType::Bool, ScalarType::I32, ScalarType::I32);
    let flags = (ScalarType::Bool, ScalarType::U32, ScalarType::Bool);
    vec![
        ("f32 max", ScanOp::Max, ScanTotal::Inclusive, float),
        ("f32 min", ScanOp::Min, ScanTotal::Inclusive, float),
        ("i32 max", ScanOp::Max, ScanTotal::Inclusive, int),
        ("i32 min", ScanOp::Min, ScanTotal::Inclusive, int),
        ("u32 max", ScanOp::Max, ScanTotal::Inclusive, uint),
        ("count", ScanOp::Sum, ScanTotal::Inclusive, count),
        ("exclusive count", ScanOp::Sum, ScanTotal::Exclusive, count),
        ("all", ScanOp::Min, ScanTotal::Inclusive, flags),
        ("any", ScanOp::Max, ScanTotal::Exclusive, flags),
    ]
}

#[test]
fn every_form_validates_and_prints_on_metal() {
    for (what, op, total, types) in forms() {
        let target = Target::metal();
        let p = program(&spec(op, total, types, false), &target);
        validate(&p, &target).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        assert_eq!(p.stages.len(), 3, "{what}");
    }
}

#[test]
fn every_form_validates_on_nvptx_and_amdgcn() {
    for (what, op, total, types) in forms() {
        for target in [Target::nvptx_sm80(), Target::amdgcn_gfx942()] {
            let p = program(&spec(op, total, types, false), &target);
            validate(&p, &target).unwrap_or_else(|e| panic!("{what} on {}: {e:?}", target.id));
        }
    }
}
