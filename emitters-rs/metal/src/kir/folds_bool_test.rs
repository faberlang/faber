//! Unit tests for boolean `All`/`Any` folds in the MSL KIR printer.

use super::MetalPrinter;
use radix_kir::build::expr::{convert, eq, lit_u32, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::CompareOp;
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, Expr, KernelTier, Launch, ScalarType, Size, Target, validate};

fn print_msl(program: &radix_kir::Program) -> String {
    let target = Target::metal();
    validate(program, &target).expect("KIR validates for Metal");
    let printed = MetalPrinter
        .print(program, &target)
        .expect("Metal printer succeeds");
    assert!(
        printed.scratch.is_empty(),
        "boolean reduction must allocate zero scratch buffers"
    );
    printed
        .artifact
        .text()
        .expect("MSL artifact is text")
        .to_owned()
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
    let target = Target::metal();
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
fn subgroup_all_and_any_use_simd_vote_without_threadgroup_memory() {
    let all_msl = print_msl(&compare_fold_program(
        FoldOp::All,
        CompareOp::Lt,
        ScalarType::F32,
        None,
        FoldScope::Subgroup,
        FoldOrder::Target,
        32,
        16,
    ));
    assert!(all_msl.contains("bool f0_v0 = true;"), "{all_msl}");
    assert!(all_msl.contains("simd_all(f0_v0)"), "{all_msl}");
    assert!(all_msl.contains("if (!f0_v0) { break; }"), "{all_msl}");
    assert!(!all_msl.contains("threadgroup bool"), "{all_msl}");
    assert!(!all_msl.contains("threadgroup_barrier"), "{all_msl}");

    let any_msl = print_msl(&compare_fold_program(
        FoldOp::Any,
        CompareOp::Gt,
        ScalarType::F32,
        None,
        FoldScope::Subgroup,
        FoldOrder::defined(32),
        32,
        16,
    ));
    assert!(any_msl.contains("bool f0_v0 = false;"), "{any_msl}");
    assert!(any_msl.contains("simd_any(f0_v0)"), "{any_msl}");
    assert!(any_msl.contains("if (f0_v0) { break; }"), "{any_msl}");
}

#[test]
fn workgroup_all_reduces_simdgroups_with_compact_threadgroup_bool_array() {
    let msl = print_msl(&compare_fold_program(
        FoldOp::All,
        CompareOp::Le,
        ScalarType::F32,
        Some(true),
        FoldScope::Workgroup,
        FoldOrder::Target,
        256,
        1024,
    ));
    // Broadcast scalar is hoisted into a register before the fold loop.
    assert!(msl.contains("const float v0 ="), "{msl}");
    assert!(
        msl.contains("threadgroup bool kir_fold_v_bool[8];"),
        "{msl}"
    );
    assert_eq!(msl.matches("simd_all(").count(), 2, "{msl}");
    assert!(msl.contains("kir_fold_v_bool[kir_tid.x / 32u]"), "{msl}");
    assert!(
        msl.contains("(kir_tid.x < 8u) ? kir_fold_v_bool[kir_tid.x] : true"),
        "{msl}"
    );
    // No intermediate mask buffer in parameters (only left + constants + out).
    assert_eq!(msl.matches("device bool*").count(), 1, "{msl}");
    assert!(!msl.contains("device const bool*"), "{msl}");
}

#[test]
fn all_comparison_directions_and_numeric_types_emit_expected_msl() {
    for (cmp, sym) in [
        (CompareOp::Lt, "<"),
        (CompareOp::Le, "<="),
        (CompareOp::Gt, ">"),
        (CompareOp::Ge, ">="),
    ] {
        for elem in [
            ScalarType::F32,
            ScalarType::F16,
            ScalarType::Bf16,
            ScalarType::I8,
            ScalarType::I16,
            ScalarType::I32,
            ScalarType::I64,
            ScalarType::U8,
            ScalarType::U16,
            ScalarType::U32,
            ScalarType::U64,
        ] {
            for broadcast in [None, Some(true), Some(false)] {
                let msl = print_msl(&compare_fold_program(
                    FoldOp::All,
                    cmp,
                    elem,
                    broadcast,
                    FoldScope::Subgroup,
                    FoldOrder::Target,
                    32,
                    12,
                ));
                assert!(
                    msl.contains(&format!(" {sym} ")),
                    "expected `{sym}` for elem={elem:?} broadcast={broadcast:?}:\n{msl}"
                );
                assert!(msl.contains("simd_all("), "{msl}");
            }
        }
    }
}

#[test]
fn empty_reduction_keeps_vacuous_true_identity_and_serial_bool_fold_prints() {
    let empty_msl = print_msl(&compare_fold_program(
        FoldOp::All,
        CompareOp::Lt,
        ScalarType::F32,
        None,
        FoldScope::Subgroup,
        FoldOrder::Target,
        32,
        0,
    ));
    assert!(empty_msl.contains("const uint f0_n = 0u;"), "{empty_msl}");
    assert!(empty_msl.contains("bool f0_v0 = true;"), "{empty_msl}");
    assert!(empty_msl.contains("simd_all(f0_v0)"), "{empty_msl}");

    let serial_msl = print_msl(&compare_fold_program(
        FoldOp::All,
        CompareOp::Ge,
        ScalarType::I32,
        Some(false),
        FoldScope::Serial,
        FoldOrder::Target,
        1,
        8,
    ));
    assert!(serial_msl.contains("bool f0_v0 = true;"), "{serial_msl}");
    assert!(serial_msl.contains("for (uint f0_i = 0u;"), "{serial_msl}");
    assert!(!serial_msl.contains("simd_all"), "{serial_msl}");
}
