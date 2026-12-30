//! The constant folder, FMA contraction and constant hoisting over
//! hand-built bodies: every rewrite preserves the value the unfolded
//! program would compute, and the deterministic tier stays two-rounding.

use super::*;
use radix_kir::build::expr::{add, div, lit_int, mul, rem, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::program::Determinism;
use radix_kir::{Access, KernelTier, Launch, Target};
use std::collections::HashMap;

fn int_const_expr(ty: ScalarType, value: i128) -> Expr {
    Expr::Const(Constant::Int { ty, value })
}

fn float_const_expr(ty: ScalarType, value: f64) -> Expr {
    Expr::Const(Constant::Float { ty, value })
}

fn let_of(var: u32, value: Expr) -> Stmt {
    Stmt::Let {
        var: VarId(var),
        value,
    }
}

fn store_of(value: Expr) -> Stmt {
    Stmt::Store {
        target: radix_kir::Place::Buffer {
            param: "out".to_owned(),
            index: Box::new(thread_x()),
        },
        value,
        width: radix_kir::types::AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }
}

fn folded(expr: Expr) -> Expr {
    let mut expr = expr;
    fold_expr(&mut expr);
    expr
}

/// One straight-line block through the whole pass order, like a kernel body.
fn optimized(block: &mut Block, contract: bool) {
    for stmt in block.iter_mut() {
        map_stmt(stmt, &mut fold_node, Some(fold_size));
    }
    if contract {
        let counts = count_var_reads(block);
        contract_block(
            block,
            &counts,
            &HashMap::new(),
            &mut HashMap::new(),
            false,
            None,
        );
    }
    hoist_block_constants(block);
}

fn program(determinism: Determinism, body: Block) -> Program {
    let mut kernel = KernelBuilder::new("k");
    kernel.buffer("out", ScalarType::F32, Access::Write);
    for stmt in body {
        kernel.push(stmt);
    }
    let target = Target::nvptx_sm80();
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.determinism(determinism);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    builder.build()
}

// ---------------------------------------------------------------------------
// Constant folding
// ---------------------------------------------------------------------------

#[test]
fn literal_integer_arithmetic_folds_in_its_type() {
    // The GEMV tail start: `(K / 4) * 4` for a literal K.
    let start = mul(
        convert_expr(
            div(
                int_const_expr(ScalarType::U32, 512),
                int_const_expr(ScalarType::U32, 4),
            ),
            ScalarType::U64,
        ),
        int_const_expr(ScalarType::U64, 4),
    );
    assert_eq!(folded(start), int_const_expr(ScalarType::U64, 512));
}

fn convert_expr(value: Expr, to: ScalarType) -> Expr {
    Expr::Convert {
        value: Box::new(value),
        to,
        policy: StorePolicy::Plain,
        rounding: radix_kir::ir::Rounding::NearestEven,
    }
}

#[test]
fn floored_division_and_remainder_fold_by_the_language_law() {
    let floored = |expr| match folded(expr) {
        Expr::Const(Constant::Int { value, .. }) => value,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        floored(div(
            int_const_expr(ScalarType::I64, -7),
            int_const_expr(ScalarType::I64, 2)
        )),
        -4
    );
    assert_eq!(
        floored(div(
            int_const_expr(ScalarType::I64, 7),
            int_const_expr(ScalarType::I64, -2)
        )),
        -4
    );
    // The remainder takes the divisor's sign: `-7 % 2` is `1`, `7 % -2` is `-1`.
    assert_eq!(
        floored(rem(
            int_const_expr(ScalarType::I64, -7),
            int_const_expr(ScalarType::I64, 2)
        )),
        1
    );
    assert_eq!(
        floored(rem(
            int_const_expr(ScalarType::I64, 7),
            int_const_expr(ScalarType::I64, -2)
        )),
        -1
    );
}

#[test]
fn a_zero_divisor_and_an_out_of_type_result_stay_unfolded() {
    // A zero divisor keeps the run-time expression: the fold must not panic
    // and must not state a value the kernel would never compute.
    let by_zero = div(
        int_const_expr(ScalarType::I64, 512),
        int_const_expr(ScalarType::I64, 0),
    );
    assert_eq!(
        folded(by_zero),
        div(
            int_const_expr(ScalarType::I64, 512),
            int_const_expr(ScalarType::I64, 0)
        )
    );
    // `u64::MAX + 1` leaves the type: the store would be a fault site.
    let overflows_type = add(
        int_const_expr(ScalarType::U64, u64::MAX as i128),
        int_const_expr(ScalarType::U64, 1),
    );
    assert_eq!(
        folded(overflows_type),
        add(
            int_const_expr(ScalarType::U64, u64::MAX as i128),
            int_const_expr(ScalarType::U64, 1),
        )
    );
}

#[test]
fn float_expressions_stay_unfolded() {
    // A kernel rounds floats at its declared width per operation; folding
    // `2.0 * 3.0` in f64 would state a rounding the kernel never made.
    let product = mul(
        float_const_expr(ScalarType::F32, 2.0),
        float_const_expr(ScalarType::F32, 3.0),
    );
    assert_eq!(
        folded(product.clone()),
        mul(
            float_const_expr(ScalarType::F32, 2.0),
            float_const_expr(ScalarType::F32, 3.0),
        )
    );
    let _ = product;
}

#[test]
fn a_literal_comparison_and_select_fold_to_the_taken_arm() {
    let compare = Expr::Compare(
        CompareOp::Gt,
        Box::new(int_const_expr(ScalarType::U32, 512)),
        Box::new(int_const_expr(ScalarType::U32, 128)),
    );
    assert_eq!(folded(compare), Expr::Const(Constant::Bool(true)));
    let select = Expr::Select {
        cond: Box::new(Expr::Const(Constant::Bool(true))),
        then: Box::new(int_const_expr(ScalarType::U32, 7)),
        otherwise: Box::new(int_const_expr(ScalarType::U32, 9)),
    };
    assert_eq!(folded(select), int_const_expr(ScalarType::U32, 7));
}

#[test]
fn a_select_whose_dropped_arm_reads_memory_stays_a_select() {
    // Dropping the untaken arm would move its load's fault; the select stays.
    let load = Expr::Load {
        from: radix_kir::Place::Buffer {
            param: "out".to_owned(),
            index: Box::new(thread_x()),
        },
        width: radix_kir::types::AccessWidth::W1,
        align: radix_kir::AlignFact::Element,
    };
    let select = Expr::Select {
        cond: Box::new(Expr::Const(Constant::Bool(true))),
        then: Box::new(int_const_expr(ScalarType::U32, 7)),
        otherwise: Box::new(load),
    };
    assert!(matches!(folded(select), Expr::Select { .. }));
}

#[test]
fn a_constant_select_keeps_a_dynamic_signed_overflow_in_either_arm() {
    // Safe literals still fold, including an exact add that fits the type.
    let safe = Expr::Select {
        cond: Box::new(Expr::Const(Constant::Bool(false))),
        then: Box::new(add(
            int_const_expr(ScalarType::I64, 2),
            int_const_expr(ScalarType::I64, 3),
        )),
        otherwise: Box::new(int_const_expr(ScalarType::I64, 7)),
    };
    assert_eq!(folded(safe), int_const_expr(ScalarType::I64, 7));

    // Direct arm, and the same add nested under a bitwise op.
    for (flag, nested) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut kernel = KernelBuilder::new("k");
        kernel.buffer("out", ScalarType::I64, Access::Write);
        let x = kernel.scalar("x", ScalarType::I64);
        let mut overflow = add(x, int_const_expr(ScalarType::I64, 1));
        if nested {
            overflow = Expr::arith(
                ArithOp::BitAnd,
                overflow,
                int_const_expr(ScalarType::I64, 1),
            );
        }
        let seven = int_const_expr(ScalarType::I64, 7);
        let (then, otherwise) = if flag {
            (seven, overflow)
        } else {
            (overflow, seven)
        };
        kernel.push(store_i64(Expr::Select {
            cond: Box::new(Expr::Const(Constant::Bool(flag))),
            then: Box::new(then),
            otherwise: Box::new(otherwise),
        }));
        let mut program = program_of(kernel.finish());
        optimize(&mut program);
        let radix_kir::StageWork::Kernel(kernel) = &program.stages[0].work else {
            panic!("kernel stage");
        };
        let mut kept = false;
        radix_kir::for_each_expr_in_block(&kernel.body, &mut |expr| {
            if let Expr::Select {
                then, otherwise, ..
            } = expr
            {
                let arm = if flag { otherwise } else { then };
                kept |= holds_i64_add(arm);
            }
        });
        assert!(
            kept,
            "polarity {flag} nested {nested} dropped the overflow add"
        );
        let sites = kernel.signed_word_sites(&program.scratch);
        assert!(
            sites.values().any(|detail| *detail == "i64 add"),
            "typing lost the checked site: {sites:?}"
        );
    }
}

fn store_i64(value: Expr) -> Stmt {
    Stmt::Store {
        target: radix_kir::Place::Buffer {
            param: "out".to_owned(),
            index: Box::new(thread_x()),
        },
        value,
        width: radix_kir::types::AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }
}

fn holds_i64_add(expr: &Expr) -> bool {
    match expr {
        Expr::Arith(ArithOp::Add, a, b) => {
            let i64_const = |e: &Expr| {
                matches!(
                    e,
                    Expr::Const(Constant::Int {
                        ty: ScalarType::I64,
                        value: 1,
                    })
                )
            };
            let scalar = |e: &Expr| matches!(e, Expr::ScalarOf(name) if name == "x");
            (scalar(a) && i64_const(b)) || (scalar(b) && i64_const(a))
        }
        other => other.children().iter().any(|child| holds_i64_add(child)),
    }
}

fn program_of(kernel: radix_kir::Kernel) -> Program {
    let target = Target::nvptx_sm80();
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.determinism(Determinism::Bounded);
    builder.stage(kernel, Launch::linear(Size::lit(64), Size::lit(1)));
    builder.build()
}

#[test]
fn an_in_range_conversion_folds_and_an_out_of_range_one_stays() {
    assert_eq!(
        folded(convert_expr(
            int_const_expr(ScalarType::U32, 512),
            ScalarType::U64
        )),
        int_const_expr(ScalarType::U64, 512)
    );
    let narrowing = convert_expr(
        int_const_expr(ScalarType::U64, u64::MAX as i128),
        ScalarType::U32,
    );
    assert_eq!(
        folded(narrowing),
        convert_expr(
            int_const_expr(ScalarType::U64, u64::MAX as i128),
            ScalarType::U32
        )
    );
    let ranged = Expr::Convert {
        value: Box::new(int_const_expr(ScalarType::U32, 512)),
        to: ScalarType::U32,
        policy: StorePolicy::Ranged {
            policy: radix_kir::ir::RangeStorePolicy::Trapping,
            lo: 0,
            hi: 511,
        },
        rounding: radix_kir::ir::Rounding::NearestEven,
    };
    assert!(matches!(folded(ranged), Expr::Convert { .. }));
}

#[test]
fn size_expressions_fold_their_literal_subtrees() {
    // The GEMV fold domain: `ceil(round_down(512, 4) / 4)` is 128.
    let blocks = Size::DivCeil(
        Box::new(Size::RoundDown {
            value: Box::new(Size::lit(512)),
            multiple: Box::new(Size::lit(4)),
        }),
        Box::new(Size::lit(4)),
    );
    let mut size = blocks;
    fold_size(&mut size);
    assert_eq!(size, Size::lit(128));
    // An extent stays a size expression.
    let mut extent = Size::extent("x", 0).div_ceil(Size::lit(4));
    fold_size(&mut extent);
    assert_eq!(extent, Size::extent("x", 0).div_ceil(Size::lit(4)));
}

// ---------------------------------------------------------------------------
// FMA contraction
// ---------------------------------------------------------------------------

/// The audit's fused elementwise shape: `x * 2.0 + 1.0` lowered through the
/// single-assignment copy chain the lane body writes.
fn fused_shape_body() -> Block {
    vec![
        let_of(9, Expr::Var(VarId(5))),
        let_of(13, float_const_expr(ScalarType::F32, 2.0)),
        let_of(14, mul(Expr::Var(VarId(9)), Expr::Var(VarId(13)))),
        let_of(15, Expr::Var(VarId(14))),
        let_of(30, float_const_expr(ScalarType::F32, 1.0)),
        let_of(26, Expr::Var(VarId(15))),
        let_of(31, add(Expr::Var(VarId(26)), Expr::Var(VarId(30)))),
        store_of(Expr::Var(VarId(31))),
    ]
}

/// The same shape as the lane bodies write it: constants and renames held in
/// declared single-assignment locals (`var v17: f32; v17 = 2.0f32`).
fn assigned_shape_body() -> Block {
    vec![
        Stmt::Var {
            var: VarId(12),
            ty: radix_kir::types::Type::Scalar(ScalarType::F32),
        },
        Stmt::Var {
            var: VarId(17),
            ty: radix_kir::types::Type::Scalar(ScalarType::F32),
        },
        Stmt::Var {
            var: VarId(20),
            ty: radix_kir::types::Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: VarId(12),
            value: Expr::Var(VarId(11)),
        },
        Stmt::Assign {
            var: VarId(17),
            value: float_const_expr(ScalarType::F32, 2.0),
        },
        let_of(18, mul(Expr::Var(VarId(12)), Expr::Var(VarId(17)))),
        let_of(19, Expr::Var(VarId(18))),
        Stmt::Assign {
            var: VarId(20),
            value: float_const_expr(ScalarType::F32, 1.0),
        },
        let_of(21, add(Expr::Var(VarId(19)), Expr::Var(VarId(20)))),
        let_of(22, Expr::Var(VarId(21))),
        store_of(Expr::Var(VarId(22))),
    ]
}

#[test]
fn a_single_use_multiply_add_contracts_through_copy_chains() {
    let mut body = fused_shape_body();
    optimized(&mut body, true);
    let contracted = body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Let { value, .. } => Some(value),
            _ => None,
        })
        .any(|value| matches!(value, Expr::Fma(..)));
    assert!(contracted, "{body:?}");
    // The consumed bindings are gone: the chain fed nothing but the add.
    let vars: Vec<u32> = body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Let { var, .. } => Some(var.0),
            _ => None,
        })
        .collect();
    assert!(
        !vars.contains(&14) && !vars.contains(&15) && !vars.contains(&26),
        "{body:?}"
    );
}

#[test]
fn a_single_assignment_local_chain_contracts_too() {
    // The lane body's real form: the constant and the rename live in
    // declared locals written once and read once, and the multiply-add
    // contracts through them.
    let mut body = assigned_shape_body();
    optimized(&mut body, true);
    let mut saw_fma = false;
    for stmt in &body {
        if let Stmt::Let { value, .. } = stmt
            && let Expr::Fma(a, _, c) = value
        {
            saw_fma = true;
            assert!(matches!(a.as_ref(), Expr::Var(VarId(12))), "{body:?}");
            assert!(matches!(c.as_ref(), Expr::Var(VarId(20))), "{body:?}");
        }
    }
    assert!(saw_fma, "{body:?}");
    // The consumed renames are gone. The copy of the fused result itself
    // (`let v22 = v21`) stays: renaming non-constant bindings is copy
    // propagation and out of scope.
    let lets: Vec<u32> = body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Let { var, .. } => Some(var.0),
            _ => None,
        })
        .collect();
    assert!(!lets.contains(&18) && !lets.contains(&19), "{body:?}");
}

#[test]
fn a_multiply_assigned_local_never_resolves() {
    // An accumulator is written twice: no contraction may see through it,
    // and the single-read consume must not drop either write.
    let mut body = vec![
        Stmt::Var {
            var: VarId(6),
            ty: radix_kir::types::Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: VarId(6),
            value: mul(Expr::Var(VarId(9)), float_const_expr(ScalarType::F32, 2.0)),
        },
        let_of(
            31,
            add(Expr::Var(VarId(6)), float_const_expr(ScalarType::F32, 1.0)),
        ),
        store_of(Expr::Var(VarId(31))),
        Stmt::Assign {
            var: VarId(6),
            value: float_const_expr(ScalarType::F32, 0.0),
        },
        store_of(Expr::Var(VarId(6))),
    ];
    optimized(&mut body, true);
    assert!(
        body.iter().all(|stmt| match stmt {
            Stmt::Let { value, .. } => !matches!(value, Expr::Fma(..)),
            _ => true,
        }),
        "{body:?}"
    );
    assert_eq!(body.len(), 6, "{body:?}");
}

#[test]
fn a_deterministic_program_contracts_nothing() {
    let mut program = program(Determinism::Deterministic, fused_shape_body());
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    let contracted = kernel.body.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } => matches!(value, Expr::Fma(..)),
        _ => false,
    });
    assert!(!contracted, "{:?}", kernel.body);
}

#[test]
fn a_multiply_read_twice_contracts_nothing() {
    // v14 feeds both v15 and a second read: consuming it would drop a read.
    let mut body = vec![
        let_of(13, float_const_expr(ScalarType::F32, 2.0)),
        let_of(14, mul(Expr::Var(VarId(9)), Expr::Var(VarId(13)))),
        let_of(15, Expr::Var(VarId(14))),
        let_of(
            31,
            add(Expr::Var(VarId(15)), float_const_expr(ScalarType::F32, 1.0)),
        ),
        store_of(add(Expr::Var(VarId(14)), Expr::Var(VarId(31)))),
    ];
    optimized(&mut body, true);
    assert!(
        body.iter().all(|stmt| match stmt {
            Stmt::Let { value, .. } => !matches!(value, Expr::Fma(..)),
            _ => true,
        }),
        "{body:?}"
    );
}

#[test]
fn an_integer_multiply_add_contracts_nothing() {
    // The fusion is a float operation; an integer ring add stays exact.
    let mut body = vec![
        let_of(13, int_const_expr(ScalarType::I64, 2)),
        let_of(14, mul(Expr::Var(VarId(9)), Expr::Var(VarId(13)))),
        let_of(
            31,
            add(Expr::Var(VarId(14)), int_const_expr(ScalarType::I64, 1)),
        ),
        store_of(Expr::Var(VarId(31))),
    ];
    optimized(&mut body, true);
    assert!(
        body.iter().all(|stmt| match stmt {
            Stmt::Let { value, .. } => !matches!(value, Expr::Fma(..)),
            _ => true,
        }),
        "{body:?}"
    );
}

#[test]
fn a_reassigned_factor_keeps_the_captured_product() {
    // x = 2; m = x * 3; x = 5; y = m + 1 stores 7. Contracting to Fma(x, 3, 1)
    // after the second write would store 16.
    let mut body = vec![
        Stmt::Var {
            var: VarId(1),
            ty: radix_kir::types::Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: VarId(1),
            value: float_const_expr(ScalarType::F32, 2.0),
        },
        let_of(
            2,
            mul(Expr::Var(VarId(1)), float_const_expr(ScalarType::F32, 3.0)),
        ),
        Stmt::Assign {
            var: VarId(1),
            value: float_const_expr(ScalarType::F32, 5.0),
        },
        let_of(
            3,
            add(Expr::Var(VarId(2)), float_const_expr(ScalarType::F32, 1.0)),
        ),
        store_of(Expr::Var(VarId(3))),
    ];
    optimized(&mut body, true);
    assert_eq!(stored_f32(&body), 7.0, "{body:?}");
    assert!(
        body.iter().all(|stmt| match stmt {
            Stmt::Let { value, .. } => !matches!(value, Expr::Fma(..)),
            _ => true,
        }),
        "{body:?}"
    );
}

#[test]
fn an_immutable_factor_still_contracts() {
    let mut body = vec![
        let_of(1, float_const_expr(ScalarType::F32, 2.0)),
        let_of(
            2,
            mul(Expr::Var(VarId(1)), float_const_expr(ScalarType::F32, 3.0)),
        ),
        let_of(
            3,
            add(Expr::Var(VarId(2)), float_const_expr(ScalarType::F32, 1.0)),
        ),
        store_of(Expr::Var(VarId(3))),
    ];
    optimized(&mut body, true);
    assert!(
        body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                value: Expr::Fma(..),
                ..
            }
        )),
        "{body:?}"
    );
    assert_eq!(stored_f32(&body), 7.0, "{body:?}");
}

#[test]
fn a_cloned_load_is_not_moved_across_a_store() {
    let load = Expr::Load {
        from: radix_kir::Place::Buffer {
            param: "out".to_owned(),
            index: Box::new(thread_x()),
        },
        width: radix_kir::types::AccessWidth::W1,
        align: radix_kir::AlignFact::Element,
    };
    let mut body = vec![
        let_of(2, mul(load, float_const_expr(ScalarType::F32, 3.0))),
        store_of(float_const_expr(ScalarType::F32, 0.0)),
        let_of(
            3,
            add(Expr::Var(VarId(2)), float_const_expr(ScalarType::F32, 1.0)),
        ),
        store_of(Expr::Var(VarId(3))),
    ];
    optimized(&mut body, true);
    assert!(
        body.iter().all(|stmt| match stmt {
            Stmt::Let { value, .. } => !matches!(value, Expr::Fma(..)),
            _ => true,
        }),
        "{body:?}"
    );
    assert!(
        body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                value: Expr::Arith(ArithOp::Mul, ..),
                ..
            }
        )),
        "{body:?}"
    );
}

#[test]
fn a_product_bound_before_a_loop_keeps_its_captured_factor() {
    // x = 2; m = x * 3; loop { y = m + 1; store y; x = 5 }. The add runs on a
    // later iteration after the body wrote x, so Fma(x, 3, 1) would store 16
    // instead of the captured m + 1 = 7.
    let mut body = vec![
        Stmt::Var {
            var: VarId(1),
            ty: radix_kir::types::Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: VarId(1),
            value: float_const_expr(ScalarType::F32, 2.0),
        },
        let_of(
            2,
            mul(Expr::Var(VarId(1)), float_const_expr(ScalarType::F32, 3.0)),
        ),
        Stmt::Loop {
            body: vec![
                let_of(
                    3,
                    add(Expr::Var(VarId(2)), float_const_expr(ScalarType::F32, 1.0)),
                ),
                store_of(Expr::Var(VarId(3))),
                Stmt::Assign {
                    var: VarId(1),
                    value: float_const_expr(ScalarType::F32, 5.0),
                },
            ],
        },
    ];
    optimized(&mut body, true);
    assert!(!contains_fma(&body), "{body:?}");
    assert_eq!(stored_on_second_pass(&body), 7.0, "{body:?}");
}

#[test]
fn an_immutable_factor_before_a_loop_still_contracts() {
    // The loop body never writes the factor, so every iteration reads the
    // captured 2.0 and the product may fuse.
    let mut body = vec![
        let_of(1, float_const_expr(ScalarType::F32, 2.0)),
        let_of(
            2,
            mul(Expr::Var(VarId(1)), float_const_expr(ScalarType::F32, 3.0)),
        ),
        Stmt::Loop {
            body: vec![
                let_of(
                    3,
                    add(Expr::Var(VarId(2)), float_const_expr(ScalarType::F32, 1.0)),
                ),
                store_of(Expr::Var(VarId(3))),
            ],
        },
    ];
    optimized(&mut body, true);
    assert!(contains_fma(&body), "{body:?}");
    assert_eq!(stored_on_second_pass(&body), 7.0, "{body:?}");
}

/// Whether the block binds an `Fma`, looking inside its nested blocks.
fn contains_fma(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => matches!(value, Expr::Fma(..)),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => contains_fma(then_block) || contains_fma(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => contains_fma(body),
        _ => false,
    })
}

/// The value the block stores on the last pass, entering every loop twice so
/// a second iteration rereads what the body wrote on the first.
fn stored_on_second_pass(body: &[Stmt]) -> f64 {
    let mut env = HashMap::<u32, f64>::new();
    let mut stored = None;
    run_passes(body, &mut env, &mut stored);
    stored.expect("store")
}

fn run_passes(body: &[Stmt], env: &mut HashMap<u32, f64>, stored: &mut Option<f64>) {
    for stmt in body {
        match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                let value = eval_f32(value, env);
                env.insert(var.0, value);
            }
            Stmt::Store { value, .. } => *stored = Some(eval_f32(value, env)),
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                for _ in 0..2 {
                    run_passes(body, env, stored);
                }
            }
            _ => {}
        }
    }
}

/// The value the block stores, reading each `let` and `assign` in order.
fn stored_f32(body: &[Stmt]) -> f64 {
    let mut env = HashMap::<u32, f64>::new();
    let mut stored = None;
    for stmt in body {
        match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                env.insert(var.0, eval_f32(value, &env));
            }
            Stmt::Store { value, .. } => stored = Some(eval_f32(value, &env)),
            _ => {}
        }
    }
    stored.expect("store")
}

fn eval_f32(expr: &Expr, env: &HashMap<u32, f64>) -> f64 {
    match expr {
        Expr::Const(Constant::Float { value, .. }) => *value,
        Expr::Var(var) => env[&var.0],
        Expr::Arith(ArithOp::Mul, left, right) => eval_f32(left, env) * eval_f32(right, env),
        Expr::Arith(ArithOp::Add, left, right) => eval_f32(left, env) + eval_f32(right, env),
        Expr::Fma(factor, multiplier, addend) => {
            eval_f32(factor, env) * eval_f32(multiplier, env) + eval_f32(addend, env)
        }
        other => panic!("unhandled expr in stored_f32: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Constant hoisting
// ---------------------------------------------------------------------------

#[test]
fn repeated_constants_bind_once_per_block() {
    // The unrolled lane copies each wrote `= 2.0`; the second is a rename.
    let mut body = vec![
        let_of(1, float_const_expr(ScalarType::F32, 2.0)),
        let_of(2, float_const_expr(ScalarType::F32, 2.0)),
        store_of(mul(Expr::Var(VarId(1)), Expr::Var(VarId(2)))),
    ];
    optimized(&mut body, false);
    let lets: Vec<(u32, &Expr)> = body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Let { var, value } => Some((var.0, value)),
            _ => None,
        })
        .collect();
    assert_eq!(lets.len(), 1, "{body:?}");
    assert_eq!(lets[0].0, 1);
    // The store reads the canonical binding.
    let Stmt::Store { value, .. } = &body[1] else {
        panic!("{body:?}");
    };
    let Expr::Arith(_, a, b) = value else {
        panic!("{value:?}");
    };
    assert!(matches!(a.as_ref(), Expr::Var(VarId(1))));
    assert!(matches!(b.as_ref(), Expr::Var(VarId(1))));
}

#[test]
fn distinct_constants_stay_distinct() {
    let mut body = vec![
        let_of(1, float_const_expr(ScalarType::F32, 2.0)),
        let_of(2, float_const_expr(ScalarType::F32, 1.0)),
        store_of(add(Expr::Var(VarId(1)), Expr::Var(VarId(2)))),
    ];
    optimized(&mut body, false);
    assert_eq!(
        body.iter()
            .filter(|stmt| matches!(stmt, Stmt::Let { .. }))
            .count(),
        2,
        "{body:?}"
    );
}

#[test]
fn signed_zero_constants_are_distinct_keys() {
    let mut body = vec![
        let_of(1, float_const_expr(ScalarType::F32, 0.0)),
        let_of(2, float_const_expr(ScalarType::F32, -0.0)),
        store_of(add(Expr::Var(VarId(1)), Expr::Var(VarId(2)))),
    ];
    optimized(&mut body, false);
    assert_eq!(
        body.iter()
            .filter(|stmt| matches!(stmt, Stmt::Let { .. }))
            .count(),
        2,
        "{body:?}"
    );
}

#[test]
fn a_renamed_constant_reads_inside_nested_blocks() {
    let mut body = vec![
        let_of(1, float_const_expr(ScalarType::F32, 2.0)),
        let_of(2, float_const_expr(ScalarType::F32, 2.0)),
        Stmt::If {
            cond: Expr::Const(Constant::Bool(true)),
            then_block: vec![store_of(mul(Expr::Var(VarId(1)), Expr::Var(VarId(2))))],
            else_block: vec![],
        },
    ];
    optimized(&mut body, false);
    // v2 is dropped and the nested store reads v1.
    let mut reads_v2 = false;
    for stmt in &body {
        if let Stmt::If { then_block, .. } = stmt
            && let Stmt::Store { value, .. } = &then_block[0]
            && let Expr::Arith(_, a, b) = value
        {
            reads_v2 |= matches!(a.as_ref(), Expr::Var(VarId(2)))
                || matches!(b.as_ref(), Expr::Var(VarId(2)));
        }
    }
    assert!(!reads_v2, "{body:?}");
    assert_eq!(body.len(), 2, "{body:?}");
}

#[test]
fn sibling_arms_never_share_a_canonical_binding() {
    // Each arm binds its own constant: neither dominates the other.
    let arm = || {
        vec![
            let_of(2, float_const_expr(ScalarType::F32, 2.0)),
            store_of(Expr::Var(VarId(2))),
        ]
    };
    let mut body = vec![Stmt::If {
        cond: Expr::Const(Constant::Bool(true)),
        then_block: arm(),
        else_block: arm(),
    }];
    optimized(&mut body, false);
    let Stmt::If {
        then_block,
        else_block,
        ..
    } = &body[0]
    else {
        panic!("{body:?}");
    };
    assert_eq!(then_block.len(), 2, "{body:?}");
    assert_eq!(else_block.len(), 2, "{body:?}");
}

// ---------------------------------------------------------------------------
// Whole program
// ---------------------------------------------------------------------------

#[test]
fn a_program_folds_its_launch_and_contracts_under_bounded_determinism() {
    // The launch grid `ceil(1024 / 64)` folds to 16 workgroups.
    let mut grid = Size::lit(1024).div_ceil(Size::lit(64));
    fold_size(&mut grid);
    assert_eq!(grid, Size::lit(16));
    let mut program = program(
        Determinism::Bounded,
        vec![
            let_of(13, float_const_expr(ScalarType::F32, 2.0)),
            let_of(14, mul(Expr::Var(VarId(5)), Expr::Var(VarId(13)))),
            let_of(
                31,
                add(Expr::Var(VarId(14)), float_const_expr(ScalarType::F32, 1.0)),
            ),
            store_of(Expr::Var(VarId(31))),
        ],
    );
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    assert!(
        kernel.body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                value: Expr::Fma(..),
                ..
            }
        )),
        "{:?}",
        kernel.body
    );
}

#[test]
fn constants_through_the_builder_fold() {
    // `thread_x + (512 / 4)` stores with the folded sum: no run-time divide.
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    kernel.store(
        out.at(thread_x()),
        add(
            thread_x(),
            div(lit_int(ScalarType::U32, 512), lit_int(ScalarType::U32, 4)),
        ),
    );
    let target = Target::nvptx_sm80();
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let mut program = builder.build();
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    let stores_constant = kernel.body.iter().any(|stmt| match stmt {
        Stmt::Store { value, .. } => matches!(value, Expr::Arith(ArithOp::Add, _, right) if matches!(right.as_ref(), Expr::Const(Constant::Int { value: 128, .. }))),
        _ => false,
    });
    assert!(stores_constant, "{:?}", kernel.body);
}

#[test]
fn a_nested_scope_before_a_later_binding_keeps_its_own_constant() {
    // The loop binds and reads `v2` before `v1` exists: the hoist must not
    // rename the loop's reads to the later binding (use-before-def), and
    // the tail's duplicate still folds to `v1`.
    let mut body = vec![
        Stmt::Loop {
            body: vec![
                let_of(2, float_const_expr(ScalarType::F32, 2.0)),
                store_of(Expr::Var(VarId(2))),
            ],
        },
        let_of(1, float_const_expr(ScalarType::F32, 2.0)),
        let_of(3, float_const_expr(ScalarType::F32, 2.0)),
        store_of(Expr::Var(VarId(3))),
    ];
    optimized(&mut body, false);
    let Stmt::Loop { body: loop_body } = &body[0] else {
        panic!("{body:?}");
    };
    // The loop keeps its own binding and reads it.
    assert!(
        matches!(
            &loop_body[0],
            Stmt::Let {
                var: VarId(2),
                value: Expr::Const(_)
            }
        ),
        "{body:?}"
    );
    assert!(
        matches!(
            &loop_body[1],
            Stmt::Store {
                value: Expr::Var(VarId(2)),
                ..
            }
        ),
        "{body:?}"
    );
    // The tail binds `v1` canonically; `v3` was dropped and renamed to `v1`.
    assert!(
        matches!(
            &body[1],
            Stmt::Let {
                var: VarId(1),
                value: Expr::Const(_)
            }
        ),
        "{body:?}"
    );
    assert!(
        matches!(
            &body[2],
            Stmt::Store {
                value: Expr::Var(VarId(1)),
                ..
            }
        ),
        "{body:?}"
    );
    // `v3`'s duplicate binding is gone; the loop's is not.
    assert_eq!(body.len(), 3, "{body:?}");
}

#[test]
fn a_pack_lane_keeps_its_reads_bound_and_renamed() {
    // The tensor lane's shape: the multiply result feeds a contractible add
    // and a wide store's Pack lane, which also reads a duplicate of the
    // earlier `2.0`. The Pack-lane read is a second read of the multiply, so
    // no contraction may consume it into the add, and the hoist renames the
    // lane's duplicate read to the canonical binding.
    let mut body = vec![
        let_of(13, float_const_expr(ScalarType::F32, 2.0)),
        let_of(14, mul(Expr::Var(VarId(9)), Expr::Var(VarId(13)))),
        let_of(
            31,
            add(Expr::Var(VarId(14)), float_const_expr(ScalarType::F32, 1.0)),
        ),
        let_of(32, float_const_expr(ScalarType::F32, 2.0)),
        Stmt::Store {
            target: radix_kir::Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(thread_x()),
            },
            value: Expr::Pack {
                lanes: vec![Expr::Var(VarId(14)), Expr::Var(VarId(32))],
            },
            width: radix_kir::types::AccessWidth::W2,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ];
    optimized(&mut body, true);
    // Consuming the multiply would drop the Pack lane's read: the add stays
    // an add and the multiply stays bound.
    assert!(
        body.iter().all(|stmt| match stmt {
            Stmt::Let { value, .. } => !matches!(value, Expr::Fma(..)),
            _ => true,
        }),
        "{body:?}"
    );
    assert!(
        body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                var: VarId(14),
                value: Expr::Arith(ArithOp::Mul, ..)
            }
        )),
        "{body:?}"
    );
    // The duplicate `2.0` is dropped and the Pack lane reads the canonical
    // `v13` next to the multiply's own result.
    assert_eq!(body.len(), 4, "{body:?}");
    let Stmt::Store { value, .. } = &body[3] else {
        panic!("{body:?}");
    };
    let Expr::Pack { lanes } = value else {
        panic!("{value:?}");
    };
    assert!(matches!(lanes[0], Expr::Var(VarId(14))), "{body:?}");
    assert!(matches!(lanes[1], Expr::Var(VarId(13))), "{body:?}");
}

fn expr_has_fma(expr: &Expr) -> bool {
    matches!(expr, Expr::Fma(..)) || expr.children().into_iter().any(expr_has_fma)
}

fn block_has_fma(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::Store { value, .. } => {
            expr_has_fma(value)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => expr_has_fma(cond) || block_has_fma(then_block) || block_has_fma(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_has_fma(body),
        _ => false,
    })
}

fn select_i64_from_f32_program(inline_mul: bool) -> (Program, Target) {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let out = kernel.buffer("out", ScalarType::I64, Access::Write);
    let p_expr = Expr::Select {
        cond: Box::new(Expr::Compare(
            CompareOp::Lt,
            Box::new(x.load(thread_x())),
            Box::new(float_const_expr(ScalarType::F32, 0.0)),
        )),
        then: Box::new(int_const_expr(ScalarType::I64, 2)),
        otherwise: Box::new(int_const_expr(ScalarType::I64, 3)),
    };
    kernel.push(let_of(1, p_expr));
    if inline_mul {
        kernel.push(let_of(
            3,
            add(
                mul(Expr::Var(VarId(1)), int_const_expr(ScalarType::I64, 4)),
                int_const_expr(ScalarType::I64, 1),
            ),
        ));
    } else {
        kernel.push(let_of(
            2,
            mul(Expr::Var(VarId(1)), int_const_expr(ScalarType::I64, 4)),
        ));
        kernel.push(let_of(
            3,
            add(Expr::Var(VarId(2)), int_const_expr(ScalarType::I64, 1)),
        ));
    }
    kernel.store(out.at(thread_x()), Expr::Var(VarId(3)));
    let target = Target::nvptx_sm80();
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.determinism(Determinism::Bounded);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
    (builder.build(), target)
}

fn run_select_i64_oracle(program: &Program) -> Vec<i64> {
    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer("x", radix_kir_oracle::Buffer::from_f32(&[-1.0, 1.0]))
        .with_buffer("out", radix_kir_oracle::Buffer::zeroed(ScalarType::I64, 2));
    radix_kir_oracle::run(program, &mut memory).expect("oracle execution must succeed");
    memory
        .buffer("out")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn integer_select_with_float_predicate_let_chain_never_contracts_into_fma() {
    let (mut program, target) = select_i64_from_f32_program(false);
    radix_kir::validate(&program, &target).expect("input integer KIR must be valid");
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    assert!(
        !block_has_fma(&kernel.body),
        "integer Mul/Add must not contract into Fma: {:?}",
        kernel.body
    );
    assert!(
        kernel.body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                var: VarId(2),
                value: Expr::Arith(ArithOp::Mul, ..)
            }
        )),
        "integer Mul binding must stay intact: {:?}",
        kernel.body
    );
    assert!(
        kernel.body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                var: VarId(3),
                value: Expr::Arith(ArithOp::Add, ..)
            }
        )),
        "integer Add binding must stay intact: {:?}",
        kernel.body
    );
    radix_kir::validate(&program, &target).expect("optimized integer KIR must remain valid");
    assert_eq!(run_select_i64_oracle(&program), vec![9, 13]);
}

#[test]
fn integer_select_with_float_predicate_inline_mul_never_contracts_into_fma() {
    let (mut program, target) = select_i64_from_f32_program(true);
    radix_kir::validate(&program, &target).expect("input integer KIR must be valid");
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    assert!(
        !block_has_fma(&kernel.body),
        "inline integer Mul/Add must not contract into Fma: {:?}",
        kernel.body
    );
    assert!(
        kernel.body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                var: VarId(3),
                value: Expr::Arith(ArithOp::Add, left, _)
            } if matches!(left.as_ref(), Expr::Arith(ArithOp::Mul, ..))
        )),
        "inline integer Add(Mul(..), ..) must stay intact: {:?}",
        kernel.body
    );
    radix_kir::validate(&program, &target).expect("optimized integer KIR must remain valid");
    assert_eq!(run_select_i64_oracle(&program), vec![9, 13]);
}

#[test]
fn integer_from_float_convert_and_bitcast_never_contract_into_fma() {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let out_i = kernel.buffer("out_i", ScalarType::I32, Access::Write);
    let out_u = kernel.buffer("out_u", ScalarType::U32, Access::Write);
    // Float input converted to i32, then integer Mul/Add.
    kernel.push(let_of(1, convert_expr(x.load(thread_x()), ScalarType::I32)));
    kernel.push(let_of(
        2,
        mul(Expr::Var(VarId(1)), int_const_expr(ScalarType::I32, 4)),
    ));
    kernel.push(let_of(
        3,
        add(Expr::Var(VarId(2)), int_const_expr(ScalarType::I32, 1)),
    ));
    kernel.store(out_i.at(thread_x()), Expr::Var(VarId(3)));
    // Float input bitcast to u32, then inline integer Mul/Add.
    kernel.push(let_of(
        4,
        Expr::Bitcast {
            value: Box::new(x.load(thread_x())),
            to: ScalarType::U32,
        },
    ));
    kernel.push(let_of(
        5,
        add(
            mul(Expr::Var(VarId(4)), int_const_expr(ScalarType::U32, 3)),
            int_const_expr(ScalarType::U32, 1),
        ),
    ));
    kernel.store(out_u.at(thread_x()), Expr::Var(VarId(5)));
    let target = Target::nvptx_sm80();
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.determinism(Determinism::Bounded);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let mut program = builder.build();
    radix_kir::validate(&program, &target).expect("input KIR must be valid");
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    assert!(
        !block_has_fma(&kernel.body),
        "integer results derived from float operands must not contract: {:?}",
        kernel.body
    );
    radix_kir::validate(&program, &target).expect("optimized KIR must remain valid");
}

#[test]
fn valid_f32_program_still_contracts_and_validates() {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    kernel.push(let_of(1, x.load(thread_x())));
    kernel.push(let_of(
        2,
        mul(Expr::Var(VarId(1)), float_const_expr(ScalarType::F32, 2.0)),
    ));
    kernel.push(let_of(
        3,
        add(Expr::Var(VarId(2)), float_const_expr(ScalarType::F32, 1.0)),
    ));
    kernel.store(out.at(thread_x()), Expr::Var(VarId(3)));
    let target = Target::nvptx_sm80();
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.determinism(Determinism::Bounded);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let mut program = builder.build();
    radix_kir::validate(&program, &target).expect("input f32 KIR must be valid");
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    assert!(
        block_has_fma(&kernel.body),
        "valid f32 Mul/Add must still contract into Fma: {:?}",
        kernel.body
    );
    radix_kir::validate(&program, &target).expect("optimized f32 KIR must remain valid");
}

#[test]
fn widening_float_assign_does_not_contract_across_precisions() {
    let mut kernel = KernelBuilder::new("k");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let out = kernel.buffer("out", ScalarType::F64, Access::Write);
    kernel.push(Stmt::Var {
        var: VarId(1),
        ty: radix_kir::types::Type::Scalar(ScalarType::F64),
    });
    kernel.push(Stmt::Assign {
        var: VarId(1),
        value: mul(x.load(thread_x()), float_const_expr(ScalarType::F32, 2.0)),
    });
    kernel.push(let_of(
        2,
        add(Expr::Var(VarId(1)), float_const_expr(ScalarType::F64, 1.0)),
    ));
    kernel.store(out.at(thread_x()), Expr::Var(VarId(2)));
    let target = Target::nvptx_sm80();
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.determinism(Determinism::Bounded);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let mut program = builder.build();
    radix_kir::validate(&program, &target).expect("input widening KIR must be valid");
    optimize(&mut program);
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel stage");
    };
    assert!(
        !block_has_fma(&kernel.body),
        "widening f32 -> f64 assign must not build mixed-precision Fma: {:?}",
        kernel.body
    );
    radix_kir::validate(&program, &target).expect("optimized widening KIR must remain valid");
}

#[test]
fn deep_expression_folds_in_linear_time() {
    const DEPTH: i128 = 40;

    // 1. A depth-40 foldable arithmetic chain (`(((0 + 1) + 1) ... + 1)`):
    //    40 Add nodes + 41 leaf constants = 81 nodes. Under the old double
    //    recursion (`map_stmt` calling `fold_expr` which called `map_children`
    //    again), this triggered > 2^40 visits.
    let mut foldable = int_const_expr(ScalarType::I64, 0);
    for _ in 0..DEPTH {
        foldable = add(foldable, int_const_expr(ScalarType::I64, 1));
    }
    let mut foldable_stmt = let_of(1, foldable.clone());
    let mut foldable_visits = 0usize;
    map_stmt(
        &mut foldable_stmt,
        &mut |expr| {
            foldable_visits += 1;
            fold_node(expr);
        },
        Some(fold_size),
    );
    assert_eq!(foldable_visits, (2 * DEPTH + 1) as usize);
    assert_eq!(
        foldable_stmt,
        let_of(1, int_const_expr(ScalarType::I64, DEPTH))
    );

    // `fold_expr` itself must also visit each node once.
    let mut direct = foldable.clone();
    fold_expr(&mut direct);
    assert_eq!(direct, int_const_expr(ScalarType::I64, DEPTH));

    // End-to-end `optimize` over a program containing the deep chain.
    let mut prog = program(
        Determinism::Bounded,
        vec![let_of(1, foldable), store_of(Expr::Var(VarId(1)))],
    );
    optimize(&mut prog);
    let radix_kir::program::StageWork::Kernel(kernel) = &prog.stages[0].work else {
        panic!("kernel stage");
    };
    assert_eq!(
        kernel.body[0],
        let_of(1, int_const_expr(ScalarType::I64, DEPTH))
    );

    // 2. A depth-40 non-foldable spine mixed with foldable inner subtrees
    //    (`add(spine, add(1, 2))`): 40 outer Adds + 40 inner Adds + 80 inner
    //    leaves + 1 Convert + 1 ThreadId = 162 nodes total. Every node must be
    //    visited exactly once, and the inner `1 + 2` leaves must fold to `3`
    //    while the dynamic spine stays.
    let mut spine = convert_expr(thread_x(), ScalarType::I64);
    for _ in 0..DEPTH {
        let inner = add(
            int_const_expr(ScalarType::I64, 1),
            int_const_expr(ScalarType::I64, 2),
        );
        spine = add(spine, inner);
    }
    let mut expected = convert_expr(thread_x(), ScalarType::I64);
    for _ in 0..DEPTH {
        expected = add(expected, int_const_expr(ScalarType::I64, 3));
    }
    let mut spine_stmt = let_of(2, spine);
    let mut spine_visits = 0usize;
    map_stmt(
        &mut spine_stmt,
        &mut |expr| {
            spine_visits += 1;
            fold_node(expr);
        },
        Some(fold_size),
    );
    // 40 outer Adds + 40 inner Adds + 80 inner Int leaves + 1 Convert + 1 ThreadId = 162 nodes.
    assert_eq!(spine_visits, (4 * DEPTH + 2) as usize);
    assert_eq!(spine_stmt, let_of(2, expected));

    // 3. Nested constant `Select` with a fault-free dropped arm reduces to
    //    the already-folded kept arm in a single pass.
    let mut select_chain = int_const_expr(ScalarType::I64, 0);
    for _ in 0..DEPTH {
        select_chain = Expr::Select {
            cond: Box::new(Expr::Const(Constant::Bool(true))),
            then: Box::new(select_chain),
            otherwise: Box::new(Expr::Const(Constant::Int {
                ty: ScalarType::I64,
                value: 99,
            })),
        };
    }
    let mut select_stmt = let_of(3, select_chain);
    let mut select_visits = 0usize;
    map_stmt(
        &mut select_stmt,
        &mut |expr| {
            select_visits += 1;
            fold_node(expr);
        },
        Some(fold_size),
    );
    // 40 Selects + 40 cond Bools + 40 otherwise Ints + 1 leaf Int = 121 nodes.
    assert_eq!(select_visits, (3 * DEPTH + 1) as usize);
    assert_eq!(select_stmt, let_of(3, int_const_expr(ScalarType::I64, 0)));
}
