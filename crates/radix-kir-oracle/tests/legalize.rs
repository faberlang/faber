mod common;

use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope, SlotOrder};
use radix_kir::ir::{
    ArithOp, AtomicOp, Constant, Expr, FAULT_FATAL_ARITHMETIC, MemoryOrder, Rounding, Scope, Stmt,
    StorePolicy, UnaryOp, WordOp,
};
use radix_kir::param::Access;
use radix_kir::scan::{ScanOp, ScanTotal};
use radix_kir::semantics::NumericError;
use radix_kir::types::AccessWidth;
use radix_kir::{
    KernelTier, Launch, LegalizeError, Program, ScalarType as S, Size, Target, ValidationError,
    check_legal, legalize,
};
use radix_kir_oracle::{
    Buffer, Execution, FaultKind, FaultReport, Memory, OracleError, Value, run, run_legalized,
};

fn program(value: Expr, to: S, policy: StorePolicy) -> Program {
    let target = Target::metal();
    let mut kernel = KernelBuilder::new("legalize_case");
    let out = kernel.buffer("out", to, Access::Write);
    kernel.store_with(out.at(Expr::u32(0)), value, AccessWidth::W1, policy);
    let mut p = ProgramBuilder::new("legalize_test", &target, KernelTier::Default);
    p.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}
fn program_with_check(mut kernel: KernelBuilder) -> Program {
    let target = Target::metal();
    let out = kernel.buffer("out", S::I64, Access::Write);
    kernel.store(
        out.at(Expr::u32(0)),
        arithmetic(
            ArithOp::Add,
            int(S::I64, i128::from(i64::MAX)),
            int(S::I64, 1),
        ),
    );
    let mut builder = ProgramBuilder::new("fresh_ids", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    builder.build()
}

fn binder_ids(program: &Program) -> Vec<radix_kir::VarId> {
    fn collect(block: &[Stmt], vars: &mut Vec<radix_kir::VarId>) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, .. } | Stmt::Var { var, .. } => vars.push(*var),
                Stmt::Atomic {
                    result: Some(var), ..
                } => vars.push(*var),
                Stmt::For { var, body, .. } => {
                    vars.push(*var);
                    collect(body, vars);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect(then_block, vars);
                    collect(else_block, vars);
                }
                Stmt::Loop { body } => collect(body, vars),
                Stmt::Fold(fold) => vars.extend([fold.domain.index, fold.result]),
                Stmt::Scan(scan) => vars.push(scan.domain.index),
                _ => {}
            }
        }
    }

    let mut vars = Vec::new();
    collect(&program.stages[0].kernel().unwrap().body, &mut vars);
    vars
}

fn assert_fresh_binders(source: &Program, legal: &Program) {
    let source_vars = binder_ids(source);
    let max_source = source_vars.iter().map(|var| var.0).max().unwrap();
    let vars = binder_ids(legal);
    let count = vars.len();
    let mut unique = vars.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), count, "a variable id was reused");

    let fresh = vars
        .iter()
        .filter(|var| !source_vars.contains(var))
        .collect::<Vec<_>>();
    assert!(!fresh.is_empty(), "overflow checks should bind operands");
    assert!(
        fresh.iter().all(|var| var.0 > max_source),
        "fresh ids must follow every source binder: {fresh:?}, source max {max_source}"
    );
}

#[test]
fn fresh_legalizer_vars_follow_atomic_fold_and_scan_binders() {
    let mut atomic = KernelBuilder::new("atomic_binder");
    let atom = atomic.buffer("atom", S::U32, Access::ReadWrite);
    atomic.if_then(Expr::Const(Constant::Bool(true)), |kernel| {
        kernel.atomic_fetch(
            AtomicOp::Add,
            atom.at(Expr::u32(0)),
            Expr::u32(1),
            Scope::Device,
            MemoryOrder::Relaxed,
        );
    });

    let mut fold = KernelBuilder::new("fold_binder");
    fold.bind(int(S::I64, 0));
    fold.fold(
        FoldOp::Sum,
        S::I64,
        FoldScope::Serial,
        FoldOrder::defined(1),
        Size::lit(1),
        |_| int(S::I64, 1),
    );

    let mut scan = KernelBuilder::new("scan_binder");
    let scan_out = scan.buffer("scan_out", S::I64, Access::Write);
    scan.scan(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        Size::lit(1),
        Size::lit(1),
        SlotOrder::Ascending,
        |_| int(S::I64, 1),
        |index| scan_out.at(index),
    );

    for program in [
        program_with_check(atomic),
        program_with_check(fold),
        program_with_check(scan),
    ] {
        let legal =
            legalize(&program, &Target::metal()).expect("legalize without binder collision");
        check_legal(legal.program()).expect("legal checker");
        assert_fresh_binders(&program, legal.program());
    }
}

fn int(ty: S, value: i128) -> Expr {
    Expr::Const(Constant::Int { ty, value })
}
fn float(ty: S, value: f64) -> Expr {
    Expr::Const(Constant::Float { ty, value })
}
fn arithmetic(op: ArithOp, a: Expr, b: Expr) -> Expr {
    Expr::arith(op, a, b)
}
// The raw oracle retains numeric diagnostics that a device fault record cannot
// carry. Compare the complete device-visible report: lane, class code and detail.
// In particular, never collapse an explicit fault's code or detail to a lane.
fn device_report(mut execution: Execution) -> Execution {
    if let Some(report) = &mut execution.fault {
        if matches!(report.kind, FaultKind::Trap(_) | FaultKind::DivideByZero) {
            report.kind = FaultKind::Explicit {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            };
        }
    }
    execution
}

const TABLE_CONFIG: radix_kir_oracle::Config = radix_kir_oracle::Config {
    step_limit: 1_000_000,
    mode: radix_kir_oracle::Mode::Exact,
};

fn outcome_parity(
    name: &str,
    p: &Program,
    mem: Memory,
) -> (
    Result<Execution, OracleError>,
    Result<Execution, OracleError>,
) {
    let target = Target::builtin(&p.target).expect("built-in fixture target");
    let legal = legalize(p, &target).unwrap_or_else(|error| panic!("{name}: {error:?}"));
    check_legal(legal.program()).unwrap_or_else(|error| panic!("{name}: {error:?}"));
    let mut raw = mem.clone();
    let mut lowered = mem;
    let a = radix_kir_oracle::run_with(p, &mut raw, TABLE_CONFIG);
    let b = radix_kir_oracle::run_legalized_with(p, &target, &mut lowered, TABLE_CONFIG);
    assert_eq!(
        raw.buffers, lowered.buffers,
        "{name}: all buffers, including inputs"
    );
    assert_eq!(
        a.clone().map(device_report),
        b.clone().map(device_report),
        "{name}"
    );
    (a, b)
}

fn assert_parity(p: &Program, mem: Memory) -> (Execution, Execution) {
    let (a, b) = outcome_parity("fixture", p, mem);
    let a = a.expect("raw run");
    let b = b.expect("legalized run");
    (a, b)
}
fn memory(ty: S) -> Memory {
    Memory::new().with_buffer("out", Buffer::zeroed(ty, 1))
}

fn assert_legalize_error_identity(actual: &LegalizeError, expected: &LegalizeError) {
    match (actual, expected) {
        (
            LegalizeError::InvalidLegalProgram(actual),
            LegalizeError::InvalidLegalProgram(expected),
        ) => {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                match (actual, expected) {
                    (
                        ValidationError::TypeChecking {
                            kernel: actual_kernel,
                            context: actual_context,
                            ..
                        },
                        ValidationError::TypeChecking {
                            kernel: expected_kernel,
                            context: expected_context,
                            ..
                        },
                    ) => {
                        assert_eq!(actual_kernel, expected_kernel);
                        assert_eq!(actual_context, expected_context);
                    }
                    (actual, expected) => assert_eq!(actual, expected),
                }
            }
        }
        (actual, expected) => assert_eq!(actual, expected),
    }
}

#[allow(dead_code)]
enum Expect {
    Parity,
    Refused(LegalizeError),
    Diverges {
        raw_output: Option<Vec<u8>>,
        raw_result: Result<Option<FaultReport>, OracleError>,
        legalized: Result<Option<FaultReport>, OracleError>,
    },
    RawUnsupported,
}

fn limits_cases() -> Vec<(&'static str, Program, Memory, Expect)> {
    let mut cases = vec![(
        "limits_one_past_i64_max",
        common::one_past_i64_max(),
        memory(S::I64),
        Expect::Parity,
    )];
    for (name, make) in [
        (
            "sum_above_i64_max_divided_by_two",
            common::limits::sum_above_i64_max_divided_by_two as fn() -> (Program, Memory),
        ),
        ("envelope_minimum", common::limits::envelope_minimum),
        ("envelope_maximum", common::limits::envelope_maximum),
        (
            "complement_envelope_minimum_to_i32",
            common::limits::complement_envelope_minimum_to_i32,
        ),
        (
            "absolute_envelope_minimum",
            common::limits::absolute_envelope_minimum,
        ),
        (
            "overflowing_unsigned_shift",
            common::limits::overflowing_unsigned_shift,
        ),
        (
            "shifted_signed_edge_to_i32",
            common::limits::shifted_signed_edge_to_i32,
        ),
        ("negative_shift_count", common::limits::negative_shift_count),
        (
            "i64_min_divided_by_negative_one",
            common::limits::i64_min_divided_by_negative_one,
        ),
    ] {
        let (program, memory) = make();
        let expected = match name {
            "sum_above_i64_max_divided_by_two" => Expect::Diverges {
                // The intermediate `i64::MAX + 1` is 2^63, beyond 64-bit signed arithmetic.
                raw_output: Some((1_u64 << 62).to_le_bytes().to_vec()),
                raw_result: Ok(None),
                legalized: Ok(Some(FaultReport {
                    lane: 0,
                    kind: FaultKind::Explicit {
                        code: FAULT_FATAL_ARITHMETIC,
                        detail: None,
                    },
                })),
            },
            "i64_min_divided_by_negative_one" => Expect::Diverges {
                // `i64::MIN / -1` forms 2^63, outside signed i64.
                raw_output: None,
                raw_result: Err(OracleError::Numeric {
                    context: "store into `out`".into(),
                    error: NumericError::OutOfRange {
                        value: "9223372036854775808".into(),
                        to: S::I64,
                    },
                }),
                legalized: Ok(Some(FaultReport {
                    lane: 0,
                    kind: FaultKind::Explicit {
                        code: FAULT_FATAL_ARITHMETIC,
                        detail: None,
                    },
                })),
            },
            "complement_envelope_minimum_to_i32"
            | "shifted_signed_edge_to_i32"
            | "negative_shift_count" => Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                from: S::I64,
                to: S::I32,
            }),
            "absolute_envelope_minimum" | "overflowing_unsigned_shift" => {
                // The shift's intermediate `2^64` is outside the 64-bit envelope.
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: if name == "absolute_envelope_minimum" {
                        S::I64
                    } else {
                        S::U64
                    },
                    to: if name == "absolute_envelope_minimum" {
                        S::U64
                    } else {
                        S::I64
                    },
                })
            }
            _ => Expect::Parity,
        };
        cases.push((name, program, memory, expected));
    }
    for (name, program, memory) in common::limits::outside_envelope_cases() {
        let expected = match name {
            "i64_min_minus_one" => Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                from: S::I64,
                to: S::U64,
            }),
            "not_u64_max_to_i64" => Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                from: S::U64,
                to: S::I64,
            }),
            _ => Expect::Parity,
        };
        cases.push((name, program, memory, expected));
    }
    let extra_fixtures: [(&str, fn() -> (Program, Memory)); 14] = [
        ("absolute_u64_maximum", common::limits::absolute_u64_maximum),
        (
            "absolute_u64_loaded_value",
            common::limits::absolute_u64_loaded_value,
        ),
        ("not_u64_max_i64", common::limits::not_u64_max_i64),
        ("zero_shift_to_i32", common::limits::zero_shift_to_i32),
        (
            "ordinary_shift_to_i32",
            common::limits::ordinary_shift_to_i32,
        ),
        (
            "overflowing_shift_three",
            common::limits::overflowing_shift_three,
        ),
        ("finished_lane_loop", common::limits::finished_lane_loop),
        ("scan_highest_var_id", common::limits::scan_highest_var_id),
        ("cooperative_fold_lane_dependent", || {
            common::limits::cooperative_fold(true)
        }),
        ("cooperative_fold_uniform", || {
            common::limits::cooperative_fold(false)
        }),
        ("bf16_local", common::limits::bf16_local),
        ("index_domain", common::limits::index_domain),
        ("negative_packed_load", common::limits::negative_packed_load),
        ("unknown_target", common::limits::unknown_target),
    ];
    for (name, make) in extra_fixtures {
        let (program, memory) = make();
        let expected = match name {
            "bf16_local" => Expect::Diverges {
                raw_output: None,
                raw_result: Err(OracleError::Unsupported {
                    constructs: vec!["bf16 local variables (bf16 is storage only)".into()],
                }),
                legalized: Err(OracleError::Legalize(LegalizeError::InvalidLegalProgram(
                    vec![ValidationError::TypeChecking {
                        kernel: "k".into(),
                        context: "local".into(),
                        reason: "bf16 is storage only: a local is f32".into(),
                    }],
                ))),
            },
            "unknown_target" => Expect::Diverges {
                raw_output: None,
                raw_result: Err(OracleError::UnknownTarget(radix_kir::TargetId::new(
                    "not-a-target",
                ))),
                legalized: Err(OracleError::Legalize(LegalizeError::TargetMismatch)),
            },
            "absolute_u64_maximum" | "absolute_u64_loaded_value" => Expect::Parity,
            "overflowing_shift_three" => Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                from: S::U64,
                to: S::I64,
            }),
            "not_u64_max_i64" | "not_u64_max_to_i64" => {
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: S::U64,
                    to: S::I64,
                })
            }
            _ => Expect::Parity,
        };
        cases.push((name, program, memory, expected));
    }
    for op in [ArithOp::Shl, ArithOp::Shr, ArithOp::WrapShl] {
        let (program, memory) = common::limits::negative_shift(op);
        let name = match op {
            ArithOp::Shl => "negative_shift_shl",
            ArithOp::Shr => "negative_shift_shr",
            _ => "negative_shift_wrap_shl",
        };
        cases.push((
            name,
            program,
            memory,
            if op == ArithOp::Shr {
                Expect::Parity
            } else {
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: S::I64,
                    to: S::I32,
                })
            },
        ));
    }
    for (name, op, elem, output, values) in [
        (
            "int_sum_top",
            FoldOp::Sum,
            S::U64,
            S::U64,
            vec![u64::MAX - 5, 3, 2],
        ),
        (
            "int_product_inside",
            FoldOp::Product,
            S::U64,
            S::U64,
            vec![1 << 32, 1 << 31, 1],
        ),
        (
            "int_max_unsigned",
            FoldOp::Max,
            S::U64,
            S::U64,
            vec![1, u64::MAX, 1 << 63],
        ),
        (
            "int_min_unsigned",
            FoldOp::Min,
            S::U64,
            S::U64,
            vec![7, u64::MAX, 1 << 63],
        ),
        (
            "int_sum_overflow",
            FoldOp::Sum,
            S::U64,
            S::U64,
            vec![u64::MAX, 1],
        ),
        (
            "int_product_overflow",
            FoldOp::Product,
            S::U64,
            S::U64,
            vec![u64::MAX, u64::MAX, u64::MAX],
        ),
        (
            "int_sum_underflow",
            FoldOp::Sum,
            S::I64,
            S::I64,
            vec![i64::MIN as u64, u64::MAX],
        ),
    ] {
        let (program, memory) = common::limits::int_fold(op, elem, output, &values);
        cases.push((name, program, memory, Expect::Parity));
    }
    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
        let (program, memory) = common::limits::arg_extremum(op);
        cases.push((
            if op == FoldOp::ArgMax {
                "argmax_first_tie"
            } else {
                "argmin_first_tie"
            },
            program,
            memory,
            Expect::Parity,
        ));
    }
    for values in [
        vec![f64::MAX, f64::MAX],
        vec![-f64::MAX, -f64::MAX],
        vec![f64::MAX, f64::MAX, -f64::MAX],
        vec![f64::MAX, 1.0, f64::MAX, -f64::MAX, -f64::MAX, 0.5],
        vec![1e100, 1.0, -1e100],
        vec![0.1; 10],
    ] {
        let (program, memory) = common::limits::reference_sum(&values);
        cases.push(("reference_sum_fixture", program, memory, Expect::Parity));
    }
    cases
}

fn cooperative_cases() -> Vec<(&'static str, Program, Memory, Expect)> {
    let mut cases = Vec::new();
    for (name, make) in [
        (
            "cooperative_routine_stage",
            common::cooperative::routine_stage as fn() -> (Program, Memory),
        ),
        (
            "cooperative_shared_barrier_publish",
            common::cooperative::shared_barrier_publish as fn() -> (Program, Memory),
        ),
        (
            "cooperative_defined_fold",
            common::cooperative::cooperative_defined_fold,
        ),
        (
            "blocked_scan_sum_inclusive_ascending",
            common::cooperative::blocked_sum_inclusive_ascending,
        ),
        (
            "blocked_scan_sum_inclusive_halving",
            common::cooperative::blocked_sum_inclusive_halving,
        ),
        (
            "blocked_scan_sum_exclusive_ascending",
            common::cooperative::blocked_sum_exclusive_ascending,
        ),
        (
            "blocked_scan_sum_exclusive_halving",
            common::cooperative::blocked_sum_exclusive_halving,
        ),
        (
            "blocked_scan_product_inclusive_ascending",
            common::cooperative::blocked_product_inclusive_ascending,
        ),
        (
            "blocked_scan_product_inclusive_halving",
            common::cooperative::blocked_product_inclusive_halving,
        ),
        (
            "blocked_scan_product_exclusive_ascending",
            common::cooperative::blocked_product_exclusive_ascending,
        ),
        (
            "blocked_scan_product_exclusive_halving",
            common::cooperative::blocked_product_exclusive_halving,
        ),
    ] {
        let (program, memory) = make();
        let expected = if name == "cooperative_routine_stage" {
            Expect::RawUnsupported
        } else {
            Expect::Parity
        };
        cases.push((name, program, memory, expected));
    }
    let extra_fixtures: [(&str, fn() -> (Program, Memory), Expect); 17] = [
        (
            "nested_loop_barriers",
            common::cooperative::nested_loop_barriers,
            Expect::Parity,
        ),
        (
            "defined_fold_workgroup",
            || common::cooperative::defined_fold_scope(FoldScope::Workgroup),
            Expect::Parity,
        ),
        (
            "defined_fold_subgroup",
            || common::cooperative::defined_fold_scope(FoldScope::Subgroup),
            Expect::Parity,
        ),
        (
            "scratch_rounding",
            common::cooperative::scratch_rounding,
            Expect::Parity,
        ),
        (
            "scratch_corpus",
            common::cooperative::scratch_corpus,
            Expect::Parity,
        ),
        (
            "divergent_barrier",
            common::cooperative::divergent_barrier,
            Expect::Parity,
        ),
        (
            "uninitialized_private",
            common::cooperative::uninitialized_private,
            Expect::Parity,
        ),
        (
            "unsupported_second_stage",
            common::cooperative::unsupported_second_stage,
            Expect::RawUnsupported,
        ),
        (
            "empty_counted_loop",
            common::cooperative::empty_counted_loop,
            Expect::Parity,
        ),
        (
            "blocked_scan_cancellation",
            common::cooperative::blocked_scan_cancellation,
            Expect::Parity,
        ),
        (
            "integer_scan_in_place",
            common::cooperative::integer_scan_in_place,
            Expect::Parity,
        ),
        (
            "early_return_before_barrier",
            || common::cooperative::early_exit_before_barrier(false),
            Expect::Parity,
        ),
        (
            "fault_before_barrier",
            || common::cooperative::early_exit_before_barrier(true),
            Expect::Parity,
        ),
        (
            "uninitialized_shared",
            || common::cooperative::uninitialized_shared_or_private(false),
            Expect::Parity,
        ),
        (
            "uninitialized_private_array",
            || common::cooperative::uninitialized_shared_or_private(true),
            Expect::Parity,
        ),
        (
            "lane_dependent_scan",
            common::cooperative::lane_dependent_scan,
            Expect::Parity,
        ),
        (
            "counted_loop_break",
            common::cooperative::counted_loop_break,
            Expect::Parity,
        ),
    ];
    for (name, make, expectation) in extra_fixtures {
        let (program, memory) = make();
        cases.push((name, program, memory, expectation));
    }
    let scan_values: Vec<i32> = (1..=11).collect();
    for op in [ScanOp::Sum, ScanOp::Product] {
        for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
            for carry in [SlotOrder::Ascending, SlotOrder::Halving] {
                for order in [
                    radix_kir::scan::ScanOrder::Blocked {
                        block: Size::lit(2),
                        carry_order: carry,
                    },
                    radix_kir::scan::ScanOrder::TwoLevel {
                        block: Size::lit(2),
                        group: Size::lit(2),
                        carry_order: carry,
                    },
                ] {
                    let (program, memory) =
                        common::cooperative::integer_scan_case(op, total, order, &scan_values);
                    cases.push(("two_level_integer_scan", program, memory, Expect::Parity));
                }
            }
        }
    }
    let extrema_values = [3, 1, 4, 1, 5, 9, 2, 6];
    for carry in [SlotOrder::Ascending, SlotOrder::Halving] {
        let order = radix_kir::scan::ScanOrder::TwoLevel {
            block: Size::lit(2),
            group: Size::lit(2),
            carry_order: carry,
        };
        let (program, memory) = common::cooperative::integer_scan_case(
            ScanOp::Max,
            ScanTotal::Inclusive,
            order,
            &extrema_values,
        );
        cases.push(("two_level_extremum_scan", program, memory, Expect::Parity));
    }
    let float_values = [1.0e8, 1.0, -1.0e8, 1.0, 1.0, 1.0, 1.0, 1.0];
    for order in [
        radix_kir::scan::ScanOrder::Blocked {
            block: Size::lit(1),
            carry_order: SlotOrder::Ascending,
        },
        radix_kir::scan::ScanOrder::TwoLevel {
            block: Size::lit(1),
            group: Size::lit(4),
            carry_order: SlotOrder::Halving,
        },
    ] {
        let (program, memory) = common::cooperative::float_scan_case(
            ScanOp::Sum,
            ScanTotal::Inclusive,
            order,
            &float_values,
        );
        cases.push(("two_level_float_scan", program, memory, Expect::Parity));
    }
    cases
}

fn oracle_cases() -> Vec<(&'static str, Program, Memory, Expect)> {
    let mut cases = vec![
        {
            let (program, memory) = common::oracle::destination_policies_case();
            ("destination_policies", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::one_past_i64_max_case();
            ("one_past_i64_max", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::trapping_store_lowest_lane_case();
            (
                "trapping_store_lowest_lane",
                program,
                memory,
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: S::U32,
                    to: S::U8,
                }),
            )
        },
        {
            let (program, memory) = common::oracle::trapping_conversion_case();
            (
                "trapping_conversion",
                program,
                memory,
                Expect::Refused(LegalizeError::TrappingConversion {
                    from: S::I32,
                    to: S::U8,
                }),
            )
        },
        {
            let (program, memory) = common::oracle::trapping_lane_inputs();
            ("trapping_lane_inputs", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::unsupported_constructs();
            (
                "unsupported_constructs",
                program,
                memory,
                Expect::Refused(LegalizeError::InvalidLegalProgram(vec![
                    ValidationError::TypeChecking {
                        kernel: "k".into(),
                        context: "dot".into(),
                        reason: String::new(),
                    },
                ])),
            )
        },
        {
            let (program, memory) = common::oracle::unsupported_fragments();
            (
                "unsupported_fragments",
                program,
                memory,
                Expect::RawUnsupported,
            )
        },
        {
            let (program, memory) = common::oracle::reference_fence();
            ("reference_fence", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::conversion_policy_rounding();
            (
                "conversion_policy_rounding",
                program,
                memory,
                Expect::Parity,
            )
        },
        {
            let (program, memory) = common::oracle::integer_divide_by_zero();
            (
                "integer_divide_by_zero",
                program,
                memory,
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: S::I64,
                    to: S::I32,
                }),
            )
        },
        {
            let (program, memory) = common::oracle::integer_u8_exact_arithmetic();
            (
                "integer_u8_exact_arithmetic",
                program,
                memory,
                Expect::Parity,
            )
        },
        {
            let (program, memory) = common::oracle::plain_store_u8_overflow();
            (
                "plain_store_u8_overflow",
                program,
                memory,
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: S::I32,
                    to: S::U8,
                }),
            )
        },
        {
            let (program, memory) = common::oracle::reference_chain_loads();
            ("reference_chain_loads", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::float_arithmetic_nan();
            ("float_arithmetic_nan", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::fma_rounding_case();
            ("fma_rounding_case", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::reference_fma_and_sqrt();
            ("reference_fma_and_sqrt", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::envelope_signed_division();
            // The i64::MIN / -1 intermediate is 2^63: outside signed i64 but inside ruling 17's envelope.
            (
                "envelope_signed_division",
                program,
                memory,
                Expect::Diverges {
                    raw_output: Some((1_u64 << 63).to_le_bytes().to_vec()),
                    raw_result: Ok(None),
                    legalized: Ok(Some(FaultReport {
                        lane: 0,
                        kind: FaultKind::Explicit {
                            code: 2_147_483_650,
                            detail: None,
                        },
                    })),
                },
            )
        },
        {
            let (program, memory) = common::oracle::float_conversion_corpus();
            ("float_conversion_corpus", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::serial_fold_corpus();
            ("serial_fold_corpus", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::oracle_arithmetic_corpus();
            ("oracle_arithmetic_corpus", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::oracle_control_corpus();
            ("oracle_control_corpus", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::supported_program();
            ("supported_program", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::guarded_tail();
            ("guarded_tail", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::thread_group_ids();
            (
                "thread_group_ids",
                program,
                memory,
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: S::I64,
                    to: S::U32,
                }),
            )
        },
        {
            let (program, memory) = common::oracle::scalar_parameters_and_extents();
            (
                "scalar_parameters_and_extents",
                program,
                memory,
                Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                    from: S::I64,
                    to: S::U32,
                }),
            )
        },
        {
            let (program, memory) = common::oracle::var_assign_if_return();
            ("var_assign_if_return", program, memory, Expect::Parity)
        },
        {
            let (program, memory) = common::oracle::loop_break();
            ("loop_break", program, memory, Expect::Parity)
        },
    ];
    for (name, block) in [("constants_block", true), ("constants_parameters", false)] {
        let (program, memory) = common::oracle::constants_block(block);
        cases.push((name, program, memory, Expect::Parity));
    }
    for (name, program, memory) in common::oracle::int_binary_cases() {
        let expected = if matches!(
            name,
            "int_shr" | "int_and" | "int_or" | "int_xor" | "int_shl" | "int_rem"
        ) {
            Expect::Parity
        } else {
            Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                from: S::I64,
                to: S::I32,
            })
        };
        cases.push((name, program, memory, expected));
    }
    for (name, program, memory) in common::oracle::reference_fold_cases() {
        cases.push((name, program, memory, Expect::Parity));
    }
    // This fixture is ill-typed (the raw oracle reports TypeMismatch), while
    // legalize's contract accepts already-validated programs only. Check the
    // validator variant and location, not its display-only reason.
    let (program, memory) = common::oracle::raw_bits_add();
    cases.push((
        "raw_bits_add",
        program,
        memory,
        Expect::Refused(LegalizeError::InvalidLegalProgram(vec![
            ValidationError::TypeChecking {
                kernel: "k".into(),
                context: "add".into(),
                reason: String::new(),
            },
        ])),
    ));
    for (name, make) in [
        (
            "loop_without_end",
            common::oracle::loop_without_end as fn() -> (Program, Memory),
        ),
        ("for_step_zero", common::oracle::for_step_zero),
        ("bit_not_and_neg", common::oracle::bit_not_and_neg),
        ("math_host_std", common::oracle::math_host_std),
        ("bf16_widen_round", common::oracle::bf16_widen_round),
        ("raw_bits_width", common::oracle::raw_bits_width),
        (
            "raw_bits_negative_shift",
            common::oracle::raw_bits_negative_shift,
        ),
        ("select_short_circuit", common::oracle::select_short_circuit),
        ("wide_load_store", common::oracle::wide_load_store),
        ("out_of_bounds_read", common::oracle::out_of_bounds_read),
        (
            "out_of_bounds_negative_index",
            common::oracle::out_of_bounds_negative_index,
        ),
        ("missing_extent", common::oracle::missing_extent),
        ("missing_scalar", common::oracle::missing_scalar),
        ("unknown_buffer", common::oracle::unknown_buffer),
        ("fault_lowest_lane", common::oracle::fault_lowest_lane),
        (
            "serial_fold_defined_order",
            common::oracle::serial_fold_defined_order,
        ),
        (
            "defined_order_not_left_to_right",
            common::oracle::defined_order_not_left_to_right,
        ),
        ("exact_f64_sum", common::oracle::exact_f64_sum),
        (
            "reference_integer_buffers",
            common::oracle::reference_integer_buffers,
        ),
        ("mul_hi_i64_u64", common::oracle::mul_hi_i64_u64),
        ("integer_folds", common::oracle::integer_folds),
        ("decimal_arithmetic", common::oracle::decimal_arithmetic),
        (
            "word_and_overflow_nodes",
            common::oracle::word_and_overflow_nodes,
        ),
    ] {
        let (program, memory) = make();
        let expected = match name {
            "reference_integer_buffers" => Expect::Refused(LegalizeError::PlainStoreMayOverflow {
                from: S::I64,
                to: S::U32,
            }),
            _ => Expect::Parity,
        };
        cases.push((name, program, memory, expected));
    }
    for (name, first_half) in [
        ("windowed_lane_fault_second", false),
        ("windowed_lane_fault_first", true),
    ] {
        let (program, memory) = common::oracle::windowed_lane_fault(first_half);
        cases.push((name, program, memory, Expect::Parity));
    }
    let scan_names = [
        "blocked_scan_sum_inclusive_ascending",
        "blocked_scan_sum_inclusive_halving",
        "blocked_scan_sum_exclusive_ascending",
        "blocked_scan_sum_exclusive_halving",
        "blocked_scan_product_inclusive_ascending",
        "blocked_scan_product_inclusive_halving",
        "blocked_scan_product_exclusive_ascending",
        "blocked_scan_product_exclusive_halving",
    ];
    cases.extend(
        scan_names
            .into_iter()
            .zip(common::oracle::blocked_scan_cases())
            .map(|(name, (program, memory))| (name, program, memory, Expect::Parity)),
    );
    cases.extend(limits_cases());
    cases.extend(cooperative_cases());
    cases
}

#[test]
fn oracle_fixture_table_matches_legalization_outcomes() {
    for (name, program, mut memory, expected) in oracle_cases() {
        match expected {
            Expect::Parity => {
                let (raw, lowered) = outcome_parity(name, &program, memory.clone());
                if name == "one_past_i64_max" {
                    let raw = raw.as_ref().expect("raw run");
                    let lowered = lowered.as_ref().expect("legalized run");
                    assert_eq!(
                        raw.fault,
                        Some(FaultReport {
                            lane: 0,
                            kind: FaultKind::Trap(NumericError::OutOfRange {
                                value: "9223372036854775808".into(),
                                to: S::I64,
                            }),
                        })
                    );
                    assert_eq!(lowered, &device_report(raw.clone()));
                }
                if name == "trapping_lane_inputs" {
                    let raw = raw.as_ref().expect("raw run");
                    let lowered = lowered.as_ref().expect("legalized run");
                    assert_eq!(
                        raw,
                        &Execution {
                            lanes: 6,
                            fault: Some(FaultReport {
                                lane: 3,
                                kind: FaultKind::Trap(NumericError::OutOfRange {
                                    value: "300".into(),
                                    to: S::U8,
                                }),
                            }),
                        }
                    );
                    assert_eq!(lowered, &device_report(raw.clone()));
                    let mut mem = memory;
                    let target = Target::builtin(&program.target).expect("built-in fixture target");
                    run_legalized(&program, &target, &mut mem).expect("run");
                    assert_eq!(mem.buffer("out").unwrap().bytes(), &[0, 1, 255, 0, 0, 0]);
                    assert_eq!(mem.buffer("finished").unwrap().bytes(), &[1, 1, 1, 0, 0, 0]);
                }
            }
            Expect::Refused(expected) => {
                let target = Target::builtin(&program.target).expect("built-in fixture target");
                match legalize(&program, &target) {
                    Err(actual) => {
                        assert_legalize_error_identity(&actual, &expected);
                    }
                    Ok(_) => panic!("{name}: expected legalization refusal"),
                }
                let before = memory.clone();
                match run_legalized(&program, &target, &mut memory) {
                    Err(OracleError::Legalize(actual)) => {
                        assert_legalize_error_identity(&actual, &expected);
                    }
                    actual => panic!("{name}: expected legalize error, got {actual:?}"),
                }
                assert_eq!(memory.buffers, before.buffers, "{name}: buffers");
                assert_eq!(memory.extents, before.extents, "{name}: extents");
                assert_eq!(memory.scalars, before.scalars, "{name}: scalars");
                assert_eq!(memory.records, before.records, "{name}: records");
                assert_eq!(memory.ranges, before.ranges, "{name}: ranges");
                assert_eq!(
                    memory.slab_origins, before.slab_origins,
                    "{name}: slab origins"
                );
                assert_eq!(
                    memory.constant_blocks, before.constant_blocks,
                    "{name}: constants"
                );
                assert_eq!(memory.references, before.references, "{name}: references");
            }
            Expect::Diverges {
                raw_output,
                raw_result: expected_raw,
                legalized: expected,
            } => {
                let target = Target::builtin(&program.target).unwrap_or_else(Target::metal);
                let mut raw_memory = memory.clone();
                let raw = run(&program, &mut raw_memory);
                let actual_raw = match raw {
                    Ok(execution) => {
                        if let Some(output) = raw_output {
                            assert_eq!(
                                raw_memory.buffer("out").expect("raw output").bytes(),
                                &output,
                                "{name}: raw intermediate result",
                            );
                        }
                        Ok(device_report(execution).fault)
                    }
                    Err(error) => Err(error),
                };
                assert_eq!(actual_raw, expected_raw, "{name}: raw envelope result");
                let actual = run_legalized(&program, &target, &mut memory)
                    .map(|execution| device_report(execution).fault);
                assert_eq!(actual, expected, "{name}");
            }
            Expect::RawUnsupported => {
                let raw = run(&program, &mut memory);
                assert!(
                    matches!(
                        raw,
                        Err(OracleError::Unsupported { .. } | OracleError::RoutineStage { .. })
                    ),
                    "{name}: {raw:?}"
                );
                let target = Target::builtin(&program.target).expect("built-in fixture target");
                let legalized = run_legalized(&program, &target, &mut memory);
                assert_eq!(legalized, raw, "{name}: refusal identity");
            }
        }
    }
}

#[test]
fn index_conversions_lower_arithmetic_to_carrier_words() {
    let target = Target::metal();
    let mut kernel = KernelBuilder::new("index_word");
    let out = kernel.buffer("out", S::U32, Access::Write);
    let index = Expr::Convert {
        value: Box::new(arithmetic(ArithOp::Add, int(S::U32, 1), int(S::U32, 2))),
        to: S::U32,
        policy: StorePolicy::Wrapping,
        rounding: Rounding::NearestEven,
    };
    kernel.store(out.at(index), Expr::u32(7));
    let mut builder = ProgramBuilder::new("index_word", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    let legal = legalize(&program, &target).expect("legalize index arithmetic");
    check_legal(legal.program()).expect("legal index form");
    assert!(
        radix_kir::dump::dump(legal.program()).contains("word.add<u32>"),
        "{}",
        radix_kir::dump::dump(legal.program())
    );
}

#[test]
fn checked_arithmetic_under_index_conversion_keeps_preambles_in_source_order() {
    let checked_remainder = |a, b| {
        arithmetic(
            ArithOp::Rem,
            arithmetic(ArithOp::Add, a, b),
            int(S::I64, 17),
        )
    };
    let value = Expr::Convert {
        value: Box::new(arithmetic(
            ArithOp::Add,
            checked_remainder(int(S::I64, i128::from(i64::MAX)), int(S::I64, 1)),
            checked_remainder(int(S::I64, i128::from(i64::MIN)), int(S::I64, -1)),
        )),
        to: S::U32,
        policy: StorePolicy::Wrapping,
        rounding: Rounding::NearestEven,
    };
    let checked_program = program(value, S::U32, StorePolicy::Plain);
    let target = Target::metal();
    let legal = legalize(&checked_program, &target).expect("checked index conversion legalizes");
    check_legal(legal.program()).expect("legal index form");

    let body = &legal.program().stages[0].kernel().expect("kernel").body;
    let mut bindings = std::collections::HashMap::new();
    let mut checked_operands = Vec::new();
    for stmt in body {
        match stmt {
            Stmt::Let {
                var,
                value: Expr::Const(Constant::Int { value, .. }),
            } => {
                bindings.insert(*var, *value);
            }
            Stmt::If {
                cond:
                    Expr::Overflows {
                        op: WordOp::Add,
                        carrier: S::I64,
                        a,
                        b,
                    },
                ..
            } => {
                let (Expr::Var(a), Expr::Var(b)) = (a.as_ref(), b.as_ref()) else {
                    panic!("checked operands are bound before their overflow test: {stmt:?}");
                };
                checked_operands.push((bindings[a], bindings[b]));
            }
            _ => {}
        }
    }
    assert_eq!(
        checked_operands,
        vec![(i128::from(i64::MAX), 1), (i128::from(i64::MIN), -1)],
        "both non-spine checks are retained in left-to-right order"
    );
    assert!(
        body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Store {
                value: Expr::Convert {
                    value,
                    to: S::U32,
                    policy: StorePolicy::Wrapping,
                    ..
                },
                ..
            } if matches!(value.as_ref(), Expr::Word { op: WordOp::Add, carrier: S::U32, .. })
        )),
        "the converted result keeps wrapping addition on the u32 carrier: {body:?}"
    );

    let overflowing = program(
        Expr::Convert {
            value: Box::new(arithmetic(
                ArithOp::Rem,
                arithmetic(
                    ArithOp::Add,
                    int(S::I64, i128::from(i64::MAX)),
                    int(S::I64, 1),
                ),
                int(S::I64, 17),
            )),
            to: S::U32,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        },
        S::U32,
        StorePolicy::Plain,
    );
    let legal = legalize(&overflowing, &target).expect("checked remainder legalizes");
    let body = &legal.program().stages[0].kernel().expect("kernel").body;
    assert!(
        body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Store {
                value: Expr::Convert {
                    value,
                    to: S::U32,
                    policy: StorePolicy::Wrapping,
                    ..
                },
                ..
            } if matches!(value.as_ref(), Expr::Arith(ArithOp::Rem, _, _))
        )),
        "the remainder remains the converted result: {body:?}"
    );
    let mut mem = memory(S::U32);
    let execution = run_legalized(&overflowing, &target, &mut mem).expect("execute legal form");
    assert_eq!(
        execution.fault,
        Some(FaultReport {
            lane: 0,
            kind: FaultKind::Explicit {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            },
        }),
        "the checked inner add still faults before the conversion"
    );
}

#[test]
fn carrier_rules_preserve_32_bit_non_arithmetic_and_widen_narrow_and_32_bit_adds() {
    let division = program(
        arithmetic(ArithOp::Div, int(S::U32, 9), int(S::U32, 2)),
        S::U32,
        StorePolicy::Plain,
    );
    let division_legal = legalize(&division, &Target::metal()).expect("same-type division");
    let division_dump = radix_kir::dump::dump(division_legal.program());
    assert!(!division_dump.contains("convert<i64>"), "{division_dump}");
    check_legal(division_legal.program()).expect("same type is a carrier");

    let addition = program(
        arithmetic(ArithOp::Add, int(S::I32, 9), int(S::I32, 2)),
        S::I64,
        StorePolicy::Plain,
    );
    let addition_legal = legalize(&addition, &Target::metal()).expect("i32 addition");
    let addition_dump = radix_kir::dump::dump(addition_legal.program());
    assert!(addition_dump.contains("convert<i64>"), "{addition_dump}");
    check_legal(addition_legal.program()).expect("widened addition");

    let narrow = program(
        arithmetic(ArithOp::Div, int(S::U16, 9), int(S::U16, 2)),
        S::I64,
        StorePolicy::Plain,
    );
    let narrow_legal = legalize(&narrow, &Target::metal()).expect("narrow division");
    let narrow_dump = radix_kir::dump::dump(narrow_legal.program());
    assert!(narrow_dump.contains("convert<i64>"), "{narrow_dump}");
    check_legal(narrow_legal.program()).expect("narrow operands widened");
}

#[test]
fn u32_product_uses_landing_sensitive_carrier_and_checks_nested_overflow() {
    let direct = program(
        arithmetic(ArithOp::Mul, int(S::U32, u32::MAX as i128), int(S::U32, 2)),
        S::U64,
        StorePolicy::Plain,
    );
    let direct_legal = legalize(&direct, &Target::metal()).expect("direct product");
    let direct_dump = radix_kir::dump::dump(direct_legal.program());
    assert!(direct_dump.contains("convert<u64>"), "{direct_dump}");
    assert!(!direct_dump.contains("overflows."), "{direct_dump}");
    let (raw_direct, legal_direct) = assert_parity(&direct, memory(S::U64));
    assert!(raw_direct.fault.is_none());
    assert_eq!(legal_direct, device_report(raw_direct));

    let nested = program(
        arithmetic(
            ArithOp::Add,
            arithmetic(
                ArithOp::Mul,
                int(S::U32, u32::MAX as i128),
                int(S::U32, u32::MAX as i128),
            ),
            int(S::I64, 0),
        ),
        S::I64,
        StorePolicy::Trapping,
    );
    let nested_legal = legalize(&nested, &Target::metal()).expect("nested product");
    let nested_dump = radix_kir::dump::dump(nested_legal.program());
    assert!(nested_dump.contains("overflows.mul<i64>"), "{nested_dump}");
    check_legal(nested_legal.program()).expect("legal checker");
    let (raw_nested, legal_nested) = assert_parity(&nested, memory(S::I64));
    assert!(raw_nested.fault.is_some());
    assert_eq!(legal_nested, device_report(raw_nested));
}

#[test]
fn saturating_stores_to_shared_private_and_scratch_arrays_are_lowered() {
    for space in ["shared", "private"] {
        let target = Target::metal();
        let mut kernel = KernelBuilder::new("local_store");
        let out = kernel.buffer("out", S::I8, Access::Write);
        let local = if space == "shared" {
            kernel.shared("local", S::I8, Size::lit(1))
        } else {
            kernel.private("local", S::I8, Size::lit(1))
        };
        kernel.store_with(
            local.at(Expr::u32(0)),
            int(S::I32, -200),
            AccessWidth::W1,
            StorePolicy::Saturating,
        );
        kernel.store(out.at(Expr::u32(0)), local.load(Expr::u32(0)));
        let mut builder = ProgramBuilder::new("local_store", &target, KernelTier::Default);
        builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        assert_parity(
            &builder.build(),
            Memory::new().with_buffer("out", Buffer::zeroed(S::I8, 1)),
        );
    }

    let target = Target::metal();
    let mut kernel = KernelBuilder::new("scratch_store");
    let out = kernel.buffer("out", S::I8, Access::Write);
    let mut builder = ProgramBuilder::new("scratch_store", &target, KernelTier::Default);
    let scratch = builder.scratch(
        "scratch",
        S::I8,
        Size::lit(1),
        radix_kir::program::ScratchInit::Zero,
    );
    kernel.store_with(
        scratch.at(Expr::u32(0)),
        int(S::I32, -200),
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    kernel.store(out.at(Expr::u32(0)), scratch.load(Expr::u32(0)));
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert_parity(
        &builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I8, 1)),
    );
}

#[test]
fn ring_shifts_division_and_u64_arithmetic_match_the_oracle() {
    // A ring add reduces at a 64-bit word: narrow operands widen and no check
    // is emitted.
    let wrap_add = program(
        arithmetic(
            ArithOp::WrapAdd,
            int(S::I32, i128::from(i32::MAX)),
            int(S::I32, 1),
        ),
        S::I64,
        StorePolicy::Plain,
    );
    let legal = legalize(&wrap_add, &Target::metal()).expect("ring add");
    check_legal(legal.program()).expect("ring carrier");
    let dump = radix_kir::dump::dump(legal.program());
    assert!(dump.contains("convert<i64>"), "{dump}");
    assert!(!dump.contains("overflows."), "{dump}");
    let (raw, lowered) = assert_parity(&wrap_add, memory(S::I64));
    assert!(raw.fault.is_none());
    assert_eq!(lowered, device_report(raw));

    // A u64 ring add reaching past 2^63 is a signed word, not a carrier
    // overflow, and the store reduces it to u64.
    let wrap_u64 = program(
        arithmetic(
            ArithOp::WrapAdd,
            int(S::U64, 1_i128 << 63),
            int(S::U64, 1_i128 << 62),
        ),
        S::U64,
        StorePolicy::Wrapping,
    );
    let legal = legalize(&wrap_u64, &Target::metal()).expect("u64 ring add");
    check_legal(legal.program()).expect("u64 ring carrier");
    let dump = radix_kir::dump::dump(legal.program());
    assert!(!dump.contains("overflows."), "{dump}");
    let (raw, lowered) = assert_parity(&wrap_u64, memory(S::U64));
    assert!(raw.fault.is_none());
    assert_eq!(lowered, device_report(raw));

    // An exact shift is checked rather than refused, and a shift that stays in
    // the carrier is not a fault.
    let shl_within = program(
        arithmetic(ArithOp::Shl, int(S::I32, 1), int(S::I32, 40)),
        S::I64,
        StorePolicy::Plain,
    );
    let legal = legalize(&shl_within, &Target::metal()).expect("exact shift");
    check_legal(legal.program()).expect("checked shift");
    let dump = radix_kir::dump::dump(legal.program());
    assert!(dump.contains("overflows.shl<i64>"), "{dump}");
    let (raw, lowered) = assert_parity(&shl_within, memory(S::I64));
    assert!(raw.fault.is_none());
    assert_eq!(lowered, device_report(raw));

    let shl_past = program(
        arithmetic(ArithOp::Shl, int(S::I64, 1), int(S::I64, 63)),
        S::I64,
        StorePolicy::Trapping,
    );
    let (raw, lowered) = assert_parity(&shl_past, memory(S::I64));
    assert!(raw.fault.is_some());
    assert_eq!(lowered, device_report(raw));

    let shl_u64 = program(
        arithmetic(ArithOp::Shl, int(S::U64, 1), int(S::U64, 64)),
        S::U64,
        StorePolicy::Trapping,
    );
    let (raw, lowered) = assert_parity(&shl_u64, memory(S::U64));
    assert!(raw.fault.is_some());
    assert_eq!(lowered, device_report(raw));

    // A shift count keeps its own type, so `u64 >> u32` legalizes.
    let shr_mixed = program(
        arithmetic(ArithOp::Shr, int(S::U64, 1_i128 << 40), int(S::U32, 40)),
        S::U64,
        StorePolicy::Plain,
    );
    let legal = legalize(&shr_mixed, &Target::metal()).expect("mixed shift");
    check_legal(legal.program()).expect("the count keeps its type");
    let (raw, lowered) = assert_parity(&shr_mixed, memory(S::U64));
    assert!(raw.fault.is_none());
    assert_eq!(lowered, device_report(raw));

    // A signed division is checked only where the quotient leaves the carrier.
    let div_i32 = program(
        arithmetic(
            ArithOp::Div,
            int(S::I32, i128::from(i32::MIN)),
            int(S::I32, -1),
        ),
        S::I64,
        StorePolicy::Plain,
    );
    let legal = legalize(&div_i32, &Target::metal()).expect("widened division");
    check_legal(legal.program()).expect("checked division");
    let dump = radix_kir::dump::dump(legal.program());
    assert!(!dump.contains("convert<i64>"), "{dump}");
    assert!(
        dump.contains("-2147483648i32") && dump.contains("-1i32"),
        "{dump}"
    );
    let (raw, lowered) = assert_parity(&div_i32, memory(S::I64));
    assert!(raw.fault.is_none());
    assert_eq!(lowered, device_report(raw));

    let div_i64 = program(
        arithmetic(
            ArithOp::Div,
            int(S::I64, i128::from(i64::MIN)),
            int(S::I64, -1),
        ),
        S::I64,
        StorePolicy::Trapping,
    );
    let (raw, lowered) = assert_parity(&div_i64, memory(S::I64));
    assert!(raw.fault.is_some());
    assert_eq!(lowered, device_report(raw));

    // A u64 + that leaves u64 is checked.
    let add_u64 = program(
        arithmetic(
            ArithOp::Add,
            int(S::U64, i128::from(u64::MAX)),
            int(S::U64, 1),
        ),
        S::U64,
        StorePolicy::Trapping,
    );
    let legal = legalize(&add_u64, &Target::metal()).expect("u64 add");
    check_legal(legal.program()).expect("u64 carrier");
    let dump = radix_kir::dump::dump(legal.program());
    assert!(dump.contains("overflows.add<u64>"), "{dump}");
    let (raw, lowered) = assert_parity(&add_u64, memory(S::U64));
    assert!(raw.fault.is_some());
    assert_eq!(lowered, device_report(raw));
}

#[test]
fn carrier_checks_stores_clamps_and_lazy_selects_are_legalized() {
    let max = i128::from(i64::MAX);
    let cases = [
        (
            program(
                arithmetic(ArithOp::Add, int(S::I64, max), int(S::I64, 1)),
                S::I64,
                StorePolicy::Trapping,
            ),
            S::I64,
            Value::Int(0),
            Some(NumericError::OutOfRange {
                value: "9223372036854775808".into(),
                to: S::I64,
            }),
        ),
        (
            program(
                arithmetic(ArithOp::Mul, int(S::U32, 65536), int(S::U32, 65536)),
                S::U64,
                StorePolicy::Plain,
            ),
            S::U64,
            Value::Int(4_294_967_296),
            None,
        ),
        (
            program(int(S::I64, 300), S::U8, StorePolicy::Trapping),
            S::U8,
            Value::Int(0),
            Some(NumericError::OutOfRange {
                value: "300".into(),
                to: S::U8,
            }),
        ),
        (
            program(int(S::I64, -200), S::I8, StorePolicy::Saturating),
            S::I8,
            Value::Int(-128),
            None,
        ),
        (
            program(float(S::F32, f64::INFINITY), S::F32, StorePolicy::Trapping),
            S::F32,
            Value::F32(0.0),
            Some(NumericError::NonFinite { to: S::F32 }),
        ),
    ];
    for (p, ty, value, error) in cases {
        let (raw, lowered) = assert_parity(&p, memory(ty));
        assert_eq!(
            raw.fault,
            error.clone().map(|error| FaultReport {
                lane: 0,
                kind: FaultKind::Trap(error),
            })
        );
        assert_eq!(
            lowered.fault,
            error.map(|_| FaultReport {
                lane: 0,
                kind: FaultKind::Explicit {
                    code: FAULT_FATAL_ARITHMETIC,
                    detail: None,
                },
            })
        );
        let mut mem = memory(ty);
        run_legalized(&p, &Target::metal(), &mut mem).expect("run");
        assert_eq!(mem.buffer("out").unwrap().read(0).unwrap(), value);
    }
}

#[test]
fn overflow_in_unselected_select_arm_does_not_fault() {
    let expr = Expr::Select {
        cond: Box::new(Expr::Const(Constant::Bool(false))),
        then: Box::new(arithmetic(
            ArithOp::Add,
            int(S::I64, i128::from(i64::MAX)),
            int(S::I64, 1),
        )),
        otherwise: Box::new(int(S::I64, 7)),
    };
    let p = program(expr, S::I64, StorePolicy::Plain);
    let legal = legalize(&p, &Target::metal()).expect("legalize");
    check_legal(legal.program()).expect("legal checker");
    assert_parity(&p, memory(S::I64));
    let mut mem = memory(S::I64);
    let run = run_legalized(&p, &Target::metal(), &mut mem).expect("run");
    assert!(run.fault.is_none());
    assert_eq!(
        mem.buffer("out").unwrap().read(0).unwrap(),
        radix_kir_oracle::Value::Int(7)
    );
}

#[test]
fn nonfinite_trapping_float_stores_match_complete_fault_reports() {
    for ty in [S::F32, S::Bf16] {
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let p = program(float(S::F32, value), ty, StorePolicy::Trapping);
            let (raw, lowered) = assert_parity(&p, memory(ty));
            assert_eq!(
                raw.fault,
                Some(FaultReport {
                    lane: 0,
                    kind: FaultKind::Trap(NumericError::NonFinite { to: ty }),
                })
            );
            assert_eq!(
                lowered.fault,
                Some(FaultReport {
                    lane: 0,
                    kind: FaultKind::Explicit {
                        code: FAULT_FATAL_ARITHMETIC,
                        detail: None,
                    },
                })
            );
        }
    }
}

#[test]
fn explicit_fault_reports_keep_the_lowest_lane_code_and_detail() {
    let mut kernel = KernelBuilder::new("explicit_report");
    kernel.if_then(
        Expr::compare(
            radix_kir::ir::CompareOp::Ge,
            Expr::ThreadId(radix_kir::ir::Axis::X),
            Expr::u32(3),
        ),
        |kernel| kernel.fault(17, Some(Expr::u32(42))),
    );
    let mut builder = ProgramBuilder::new("explicit", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(6), Size::lit(2)));
    let (raw, lowered) = assert_parity(&builder.build(), Memory::new());
    let expected = Execution {
        lanes: 12,
        fault: Some(FaultReport {
            lane: 3,
            kind: FaultKind::Explicit {
                code: 17,
                detail: Some(Value::Int(42)),
            },
        }),
    };
    assert_eq!(raw, expected);
    assert_eq!(lowered, expected);
}

#[test]
fn refusals_are_named_by_variant() {
    let plain = program(int(S::I64, 300), S::U8, StorePolicy::Plain);
    assert!(matches!(
        legalize(&plain, &Target::metal()),
        Err(radix_kir::LegalizeError::PlainStoreMayOverflow {
            from: S::I64,
            to: S::U8
        })
    ));

    let mixed = program(
        arithmetic(ArithOp::Add, int(S::U64, 1), int(S::I64, 2)),
        S::U64,
        StorePolicy::Plain,
    );
    assert!(
        matches!(legalize(&mixed,&Target::metal()),Err(radix_kir::LegalizeError::U64Mixed{operation, other: S::I64}) if operation=="add")
    );

    let trapped = Expr::Convert {
        value: Box::new(int(S::I64, 300)),
        to: S::U8,
        policy: StorePolicy::Trapping,
        rounding: Rounding::NearestEven,
    };
    let trapped = program(trapped, S::U8, StorePolicy::Plain);
    assert!(matches!(
        legalize(&trapped, &Target::metal()),
        Err(radix_kir::LegalizeError::TrappingConversion {
            from: S::I64,
            to: S::U8
        })
    ));
}

#[test]
fn legal_conversion_uses_explicit_plain_clamp() {
    let value = Expr::Convert {
        value: Box::new(int(S::I64, -200)),
        to: S::I8,
        policy: StorePolicy::Saturating,
        rounding: Rounding::NearestEven,
    };
    let mut kernel = KernelBuilder::new("convert");
    let out = kernel.buffer("out", S::I8, Access::Write);
    kernel.store(out.at(Expr::u32(0)), value);
    let target = Target::metal();
    let mut builder = ProgramBuilder::new("convert", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let p = builder.build();
    let legal = legalize(&p, &target).expect("legalize");
    check_legal(legal.program()).expect("legal checker");
    let mut mem = memory(S::I8);
    run_legalized(&p, &target, &mut mem).expect("run");
    let value = mem.buffer("out").unwrap().read(0).unwrap();
    assert_eq!(value, radix_kir_oracle::Value::Int(i128::from(i8::MIN)));
}

#[test]
fn dump_of_a_legalized_trapping_store_is_stable() {
    let p = program(int(S::I64, 300), S::U8, StorePolicy::Trapping);
    let legal = legalize(&p, &Target::metal()).expect("legalize");
    check_legal(legal.program()).expect("legal checker");
    let expected = "\
program legalize_test target=metal tier=default determinism=bounded
stage 0
  launch workgroup=[1, 1, 1] grid=[1, 1, 1]
  kernel legalize_case
    param buffer out: u8 write align=element
    body
      let v0 = 300i64
      if ((v0 < 0i64) || (v0 > 255i64)) {
        fault code=2147483650
      }
      store global:out[0u32] = v0 width=1 policy=plain align=element
";
    assert_eq!(radix_kir::dump::dump(legal.program()), expected);
}

#[test]
fn dump_of_a_legalized_lazy_select_keeps_checks_in_the_arm() {
    let p = program(
        Expr::Select {
            cond: Box::new(Expr::Const(Constant::Bool(false))),
            then: Box::new(arithmetic(
                ArithOp::Sub,
                int(S::I64, i128::from(i64::MIN)),
                int(S::I64, 1),
            )),
            otherwise: Box::new(int(S::I64, 7)),
        },
        S::I64,
        StorePolicy::Plain,
    );
    let legal = legalize(&p, &Target::metal()).expect("legalize");
    check_legal(legal.program()).expect("legal checker");
    let expected = "\
program legalize_test target=metal tier=default determinism=bounded
stage 0
  launch workgroup=[1, 1, 1] grid=[1, 1, 1]
  kernel legalize_case
    param buffer out: i64 write align=element
    body
      var v2: i64
      if false {
        let v0 = -9223372036854775808i64
        let v1 = 1i64
        if overflows.sub<i64>(v0, v1) {
          fault code=2147483650
        }
        v2 = (v0 - v1)
      }
      else {
        v2 = 7i64
      }
      store global:out[0u32] = v2 width=1 policy=plain align=element
";
    assert_eq!(radix_kir::dump::dump(legal.program()), expected);
}

#[test]
fn cooperative_shared_barrier_and_index_programs_have_differential_parity() {
    let target = Target::metal();
    let mut kernel = KernelBuilder::new("shared_barrier_corpus");
    let out = kernel.buffer("out", S::U32, Access::Write);
    let tile = kernel.shared("tile", S::U32, Size::lit(4));
    let lane = Expr::ThreadId(radix_kir::ir::Axis::X);
    kernel.store(tile.at(lane.clone()), lane.clone());
    kernel.barrier();
    kernel.store(
        out.at(lane.clone()),
        tile.load(arithmetic(ArithOp::Sub, Expr::u32(3), lane)),
    );
    let mut builder = ProgramBuilder::new("shared_barrier_corpus", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    assert_parity(
        &builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 4)),
    );
}

#[test]
fn logical_right_operand_overflow_checks_follow_short_circuit_evaluation() {
    for (op, left, evaluates_right) in [
        (ArithOp::And, false, false),
        (ArithOp::Or, true, false),
        (ArithOp::And, true, true),
        (ArithOp::Or, false, true),
    ] {
        let right = Expr::compare(
            radix_kir::ir::CompareOp::Ge,
            arithmetic(
                ArithOp::Sub,
                int(S::I64, i128::from(i64::MIN)),
                int(S::I64, 1),
            ),
            int(S::I64, 0),
        );
        let p = program(
            arithmetic(op, Expr::Const(Constant::Bool(left)), right),
            S::Bool,
            StorePolicy::Plain,
        );
        let (raw, lowered) = assert_parity(&p, memory(S::Bool));
        assert_eq!(
            raw.fault,
            evaluates_right.then(|| FaultReport {
                lane: 0,
                kind: FaultKind::Trap(NumericError::OutsideEnvelope {
                    value: "-9223372036854775809".into(),
                }),
            })
        );
        assert_eq!(lowered, device_report(raw));
        if !evaluates_right {
            let mut mem = memory(S::Bool);
            run_legalized(&p, &Target::metal(), &mut mem).expect("run");
            assert_eq!(
                mem.buffer("out").unwrap().read(0).unwrap(),
                Value::Bool(left)
            );
        }
    }
}

#[test]
fn ranged_store_policy_traps_clamps_and_legalizes_with_oracle_parity() {
    use radix_kir::ir::{RangeStorePolicy, Rounding};

    let ranged_trap = StorePolicy::Ranged {
        policy: RangeStorePolicy::Trapping,
        lo: 0,
        hi: 7,
    };
    let ranged_sat = StorePolicy::Ranged {
        policy: RangeStorePolicy::Saturating,
        lo: 0,
        hi: 7,
    };

    // Out-of-range trapping store: both raw and legalized oracle report a lane Fault.
    let trap_out = program(int(S::I64, 10), S::I32, ranged_trap);
    let (raw, lowered) = assert_parity(&trap_out, memory(S::I32));
    assert_eq!(
        raw.fault,
        Some(FaultReport {
            lane: 0,
            kind: FaultKind::Trap(NumericError::OutOfRange {
                value: "10".into(),
                to: S::I32,
            }),
        })
    );
    assert_eq!(lowered, device_report(raw));

    // In-range trapping store: succeeds with value 5.
    let trap_ok = program(int(S::I64, 5), S::I32, ranged_trap);
    let (raw, lowered) = assert_parity(&trap_ok, memory(S::I32));
    assert_eq!(raw.fault, None);
    assert_eq!(lowered, device_report(raw));
    let mut mem = memory(S::I32);
    run_legalized(&trap_ok, &Target::metal(), &mut mem).expect("run");
    assert_eq!(mem.buffer("out").unwrap().read(0).unwrap(), Value::Int(5));

    // Saturating store clamps to [lo, hi] = [0, 7].
    let sat_store = program(int(S::I64, 10), S::I32, ranged_sat);
    assert_parity(&sat_store, memory(S::I32));
    let mut mem = memory(S::I32);
    run_legalized(&sat_store, &Target::metal(), &mut mem).expect("run");
    assert_eq!(mem.buffer("out").unwrap().read(0).unwrap(), Value::Int(7));

    // Saturating convert even when from == to (i32 -> i32) still clamps to [0, 7].
    let sat_convert = program(
        Expr::Convert {
            value: Box::new(int(S::I32, 10)),
            to: S::I32,
            policy: ranged_sat,
            rounding: Rounding::NearestEven,
        },
        S::I32,
        StorePolicy::Plain,
    );
    assert_parity(&sat_convert, memory(S::I32));
    let mut mem = memory(S::I32);
    run_legalized(&sat_convert, &Target::metal(), &mut mem).expect("run");
    assert_eq!(mem.buffer("out").unwrap().read(0).unwrap(), Value::Int(7));

    // Trapping ranged convert is refused by legalize.
    let trap_convert = program(
        Expr::Convert {
            value: Box::new(int(S::I32, 10)),
            to: S::I32,
            policy: ranged_trap,
            rounding: Rounding::NearestEven,
        },
        S::I32,
        StorePolicy::Plain,
    );
    assert!(matches!(
        legalize(&trap_convert, &Target::metal()),
        Err(radix_kir::LegalizeError::TrappingConversion {
            from: S::I32,
            to: S::I32
        })
    ));
}

#[test]
fn signed_i32_division_preserves_operands_and_exact_nested_results() {
    for op in [ArithOp::Div, ArithOp::Rem] {
        for a in [i32::MIN, -7, 0, 7, i32::MAX] {
            for b in [-3, -1, 0, 1, 3] {
                let to = if op == ArithOp::Div { S::I64 } else { S::I32 };
                let p = program(
                    arithmetic(op, int(S::I32, a.into()), int(S::I32, b)),
                    to,
                    StorePolicy::Plain,
                );
                let legal = legalize(&p, &Target::metal()).expect("i32 division legalizes");
                check_legal(legal.program()).expect("i32 operands are legal");
                let (raw, lowered) = assert_parity(&p, memory(to));
                assert_eq!(device_report(lowered), device_report(raw), "{a} {op:?} {b}");
            }
        }
    }
    for op in [ArithOp::Div, ArithOp::Rem] {
        let p = program(
            arithmetic(op, int(S::I32, -7), int(S::I64, 3)),
            S::I64,
            StorePolicy::Plain,
        );
        let legal = legalize(&p, &Target::metal()).expect("mixed-width division");
        let dump = radix_kir::dump::dump(legal.program());
        assert!(dump.contains("convert<i64>"), "{dump}");
        let (raw, lowered) = assert_parity(&p, memory(S::I64));
        assert!(raw.fault.is_none());
        assert_eq!(lowered, device_report(raw));
    }
    let neg = Expr::Unary(UnaryOp::Neg, Box::new(int(S::I32, i32::MIN.into())));
    let neg_div = program(
        arithmetic(ArithOp::Div, neg, int(S::I32, 1)),
        S::I64,
        StorePolicy::Plain,
    );
    let (raw, lowered) = assert_parity(&neg_div, memory(S::I64));
    assert!(raw.fault.is_none());
    assert_eq!(lowered, device_report(raw));

    let mut kernel = KernelBuilder::new("nested_binding");
    let out = kernel.buffer("out", S::I64, Access::Write);
    let quotient = kernel.bind(arithmetic(
        ArithOp::Div,
        int(S::I32, i32::MIN.into()),
        int(S::I32, -1),
    ));
    kernel.store(
        out.at(Expr::u32(0)),
        arithmetic(ArithOp::Div, quotient, int(S::I32, 1)),
    );
    let mut builder = ProgramBuilder::new("nested_binding", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let p = builder.build();
    let (raw, lowered) = assert_parity(&p, memory(S::I64));
    assert!(raw.fault.is_none());
    assert_eq!(lowered, device_report(raw));

    for op in [ArithOp::Div, ArithOp::Rem, ArithOp::Add] {
        let inner = arithmetic(ArithOp::Div, int(S::I32, i32::MIN.into()), int(S::I32, -1));
        let p = program(
            arithmetic(op, inner, int(S::I32, 1)),
            S::I64,
            StorePolicy::Plain,
        );
        let legal = legalize(&p, &Target::metal()).expect("nested result legalizes");
        check_legal(legal.program()).expect("nested result is legal");
        let (raw, lowered) = assert_parity(&p, memory(S::I64));
        assert!(raw.fault.is_none());
        assert_eq!(lowered, device_report(raw), "nested {op:?}");
    }
}
