//! PTX emitter and structural linter tests for boolean `All`/`Any` reductions
//! and fused shaped-comparison kernels.

use crate::common::lint::lint;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{convert, eq, lit_u32, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::CompareOp;
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, Expr, KernelTier, Launch, ScalarType, Size, Target, validate};

fn nvptx() -> Target {
    Target::nvptx_sm80()
}

fn print_and_lint(program: &radix_kir::Program) -> String {
    let target = nvptx();
    validate(program, &target).expect("KIR validates for NVPTX");
    let printed = PtxPrinter::nvptx()
        .print(program, &target)
        .expect("PTX printer succeeds");
    assert!(
        printed.scratch.is_empty(),
        "boolean reduction must allocate zero scratch buffers"
    );
    let text = printed.artifact.text().expect("PTX is text").to_owned();
    lint(&text).unwrap_or_else(|e| panic!("PTX lint failed: {e}\n{text}"));
    text
}

fn compare_fold_program(
    op: FoldOp,
    cmp: CompareOp,
    elem: ScalarType,
    scalar_broadcast: Option<bool>,
    scope: FoldScope,
    order: FoldOrder,
    lanes: u64,
    count: u64,
) -> radix_kir::Program {
    let target = nvptx();
    let mut k = KernelBuilder::new("bool_cmp");
    let scalar_ty = if matches!(elem, ScalarType::F16 | ScalarType::Bf16) {
        ScalarType::F32
    } else {
        elem
    };
    let left_buf = if scalar_broadcast != Some(false) {
        Some(k.buffer("left", elem, Access::Read))
    } else {
        None
    };
    let left_scalar = if scalar_broadcast == Some(false) {
        let scalar = k.scalar("left", scalar_ty);
        Some(k.bind(scalar))
    } else {
        None
    };
    let right_buf = if scalar_broadcast != Some(true) {
        Some(k.buffer("right", elem, Access::Read))
    } else {
        None
    };
    let right_scalar = if scalar_broadcast == Some(true) {
        let scalar = k.scalar("right", scalar_ty);
        Some(k.bind(scalar))
    } else {
        None
    };
    let out = k.buffer("out", ScalarType::Bool, Access::Write);

    let verdict = k.fold(op, ScalarType::Bool, scope, order, Size::lit(count), |i| {
        let lhs = match (&left_buf, &left_scalar) {
            (Some(buf), None) => {
                let loaded = buf.load(i.clone());
                if matches!(elem, ScalarType::F16 | ScalarType::Bf16) {
                    convert(loaded, ScalarType::F32)
                } else {
                    loaded
                }
            }
            (None, Some(scalar)) => scalar.clone(),
            _ => unreachable!(),
        };
        let rhs = match (&right_buf, &right_scalar) {
            (Some(buf), None) => {
                let loaded = buf.load(i);
                if matches!(elem, ScalarType::F16 | ScalarType::Bf16) {
                    convert(loaded, ScalarType::F32)
                } else {
                    loaded
                }
            }
            (None, Some(scalar)) => scalar.clone(),
            _ => unreachable!(),
        };
        Expr::compare(cmp, lhs, rhs)
    });
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(out.at(lit_u32(0)), verdict);
    });

    let mut program = ProgramBuilder::new("bool_cmp", &target, KernelTier::Default);
    program.determinism(Determinism::Bounded);
    program.stage(k.finish(), Launch::linear(Size::lit(lanes), Size::lit(1)));
    program.build()
}

#[test]
fn subgroup_all_and_any_emit_warp_vote_without_shared_memory() {
    let all_ptx = print_and_lint(&compare_fold_program(
        FoldOp::All,
        CompareOp::Lt,
        ScalarType::F32,
        None,
        FoldScope::Subgroup,
        FoldOrder::Target,
        32,
        16,
    ));
    assert!(all_ptx.contains("vote.sync.all.pred "), "{all_ptx}");
    assert!(all_ptx.contains("and.pred "), "{all_ptx}");
    assert!(!all_ptx.contains(".shared "), "{all_ptx}");
    assert!(!all_ptx.contains("bar.sync"), "{all_ptx}");

    let any_ptx = print_and_lint(&compare_fold_program(
        FoldOp::Any,
        CompareOp::Gt,
        ScalarType::F32,
        None,
        FoldScope::Subgroup,
        FoldOrder::defined(32),
        32,
        16,
    ));
    assert!(any_ptx.contains("vote.sync.any.pred "), "{any_ptx}");
    assert!(any_ptx.contains("or.pred "), "{any_ptx}");
    assert!(!any_ptx.contains(".shared "), "{any_ptx}");
}

#[test]
fn workgroup_all_and_any_emit_cta_barrier_reduction_with_zero_shared_memory() {
    let all_ptx = print_and_lint(&compare_fold_program(
        FoldOp::All,
        CompareOp::Le,
        ScalarType::F32,
        Some(true),
        FoldScope::Workgroup,
        FoldOrder::Target,
        256,
        1024,
    ));
    assert!(all_ptx.contains("bar.red.and.pred "), "{all_ptx}");
    assert!(!all_ptx.contains(".shared "), "{all_ptx}");
    // Scalar broadcast is loaded once in the prologue from the inline
    // constants parameter, not inside the element loop.
    let loop_start = all_ptx.find("$L__BB1:").expect("loop head label");
    let prologue = &all_ptx[..loop_start];
    let loop_body = &all_ptx[loop_start..];
    assert!(
        prologue.contains("ld.param.f32 "),
        "scalar broadcast must load into a register in the prologue:\n{all_ptx}"
    );
    assert_eq!(
        loop_body.matches("ld.param.f32 ").count(),
        0,
        "loop body must reuse the scalar register from the prologue:\n{all_ptx}"
    );
    assert_eq!(
        loop_body.matches("ld.global.f32 ").count(),
        1,
        "loop body loads only the shaped buffer element:\n{all_ptx}"
    );
    // Only one global byte store (output[0]); no mask buffer written.
    assert_eq!(all_ptx.matches("st.global.u8 ").count(), 1, "{all_ptx}");

    let any_ptx = print_and_lint(&compare_fold_program(
        FoldOp::Any,
        CompareOp::Ge,
        ScalarType::F64,
        Some(false),
        FoldScope::Workgroup,
        FoldOrder::defined(256),
        256,
        512,
    ));
    assert!(any_ptx.contains("bar.red.or.pred "), "{any_ptx}");
    assert!(!any_ptx.contains(".shared "), "{any_ptx}");
}

#[test]
fn comparison_directions_and_ordered_nan_float_setp_lint_for_all_numeric_types() {
    let cmp_names = [
        (CompareOp::Lt, "lt"),
        (CompareOp::Le, "le"),
        (CompareOp::Gt, "gt"),
        (CompareOp::Ge, "ge"),
    ];
    let elem_suffixes = [
        (ScalarType::F32, "f32"),
        (ScalarType::F64, "f64"),
        (ScalarType::F16, "f32"),
        (ScalarType::Bf16, "f32"),
        (ScalarType::I8, "s32"),
        (ScalarType::I16, "s32"),
        (ScalarType::I32, "s32"),
        (ScalarType::I64, "s64"),
        (ScalarType::U8, "u32"),
        (ScalarType::U16, "u32"),
        (ScalarType::U32, "u32"),
        (ScalarType::U64, "u64"),
    ];
    for (cmp, op_name) in cmp_names {
        for (elem, ptx_suffix) in elem_suffixes {
            for broadcast in [None, Some(true), Some(false)] {
                let ptx = print_and_lint(&compare_fold_program(
                    FoldOp::All,
                    cmp,
                    elem,
                    broadcast,
                    FoldScope::Subgroup,
                    FoldOrder::Target,
                    32,
                    12,
                ));
                let expected = format!("setp.{op_name}.{ptx_suffix} ");
                assert!(
                    ptx.contains(&expected),
                    "expected `{expected}` for elem={elem:?} broadcast={broadcast:?}:\n{ptx}"
                );
                // Ordered float comparisons must never emit unordered variants (`ltu`/`leu`/`gtu`/`geu`),
                // ensuring IEEE NaN always yields false.
                if matches!(
                    elem,
                    ScalarType::F32 | ScalarType::F64 | ScalarType::F16 | ScalarType::Bf16
                ) {
                    let unordered = format!("setp.{op_name}u.{ptx_suffix} ");
                    assert!(
                        !ptx.contains(&unordered),
                        "must not emit unordered `{unordered}`:\n{ptx}"
                    );
                }
            }
        }
    }
}

#[test]
fn empty_reduction_initializes_true_identity_and_serial_bool_fold_lints() {
    let empty_ptx = print_and_lint(&compare_fold_program(
        FoldOp::All,
        CompareOp::Lt,
        ScalarType::F32,
        None,
        FoldScope::Subgroup,
        FoldOrder::Target,
        32,
        0,
    ));
    // Identity `true` is initialized via `setp.eq.u32 %p, %r_zero, 0;` before the bounds guard.
    assert!(empty_ptx.contains("setp.eq.u32 "), "{empty_ptx}");
    assert!(empty_ptx.contains("vote.sync.all.pred "), "{empty_ptx}");

    let serial_ptx = print_and_lint(&compare_fold_program(
        FoldOp::All,
        CompareOp::Gt,
        ScalarType::I64,
        Some(true),
        FoldScope::Serial,
        FoldOrder::Target,
        1,
        8,
    ));
    assert!(serial_ptx.contains("setp.gt.s64 "), "{serial_ptx}");
    assert!(!serial_ptx.contains("vote.sync"), "{serial_ptx}");
    assert!(!serial_ptx.contains("bar.red"), "{serial_ptx}");
}
