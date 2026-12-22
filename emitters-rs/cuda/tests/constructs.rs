//! Each recipe prints the PTX constructs the lane plan names for it.

use crate::common::recipes::{self, Labelled, nvptx};
use faber_emit_cuda::PtxPrinter;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier};

fn text(case: &Labelled) -> String {
    PtxPrinter::nvptx()
        .print(&case.program, &nvptx())
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned()
}

/// The programs of `cases` whose text contains every needle.
fn count(cases: &[Labelled], needles: &[&str]) -> usize {
    cases
        .iter()
        .filter(|case| {
            let text = text(case);
            needles.iter().all(|needle| text.contains(needle))
        })
        .count()
}

#[test]
fn row_statistics_use_warp_folds_and_workgroup_folds() {
    let cases = recipes::row_statistics();
    // The narrow class: one warp per row, `shfl.sync` folds, no barrier.
    assert!(
        count(&cases, &["shfl.sync.down.b32", "shfl.sync.idx.b32"]) > 0,
        "no warp fold"
    );
    // The standard class: a workgroup fold through `.shared` and `bar.sync 0`.
    assert!(
        count(
            &cases,
            &[
                "bar.sync 0;",
                ".shared .align",
                "st.shared.f32",
                "ld.shared.f32"
            ]
        ) > 0,
        "no workgroup fold"
    );
    // A square root, correctly rounded, and an exact division.
    assert!(count(&cases, &["sqrt.rn.f32", "div.rn.f32"]) > 0);
}

#[test]
fn gemv_uses_dot_and_a_cross_lane_fold() {
    let cases = recipes::gemv();
    assert!(
        count(&cases, &["mul.rn.f32", "fma.rn.f32", "shfl.sync.down.b32"]) > 0,
        "no dot with a warp fold"
    );
}

#[test]
fn grid_reduce_uses_fences_and_an_atomic_ticket() {
    let cases = recipes::grid_reduces();
    assert!(
        count(
            &cases,
            &["fence.acq_rel.gpu;", "atom.relaxed.gpu.global.add.u32"]
        ) > 0,
        "no ticket"
    );
    // The two-stage combine reads partials through scratch pointers.
    assert!(count(&cases, &["st.global.f32"]) > 0);
}

#[test]
fn scans_loop_with_u64_positions() {
    let cases = recipes::scans();
    assert!(count(&cases, &["mad.lo.u64", "mul.lo.u64"]) > 0);
}

#[test]
fn the_default_tier_product_is_a_plain_fma_tile_and_relaxed_is_tf32() {
    let cases = recipes::products();
    let default: Vec<&Labelled> = cases
        .iter()
        .filter(|c| c.tier == KernelTier::Default)
        .collect();
    let relaxed: Vec<&Labelled> = cases
        .iter()
        .filter(|c| c.tier == KernelTier::Relaxed)
        .collect();
    assert!(!default.is_empty() && !relaxed.is_empty());
    for case in &default {
        let text = text(case);
        assert!(!text.contains("mma.sync"), "{}", case.label);
    }
    let tiles = relaxed
        .iter()
        .filter(|case| {
            let text = text(case);
            text.contains("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32")
                && text.contains("cvt.rna.tf32.f32")
        })
        .count();
    assert!(tiles > 0, "no tf32 tile at the relaxed tier");
    assert!(
        default
            .iter()
            .filter(|case| text(case).contains("fma.rn.f32"))
            .count()
            > 0
    );
}

#[test]
fn deterministic_programs_stay_deterministic_through_the_printer() {
    for case in recipes::all() {
        if case.program.determinism == Determinism::Deterministic {
            let text = text(&case);
            assert!(!text.contains("approx"), "{}", case.label);
        }
    }
}

#[test]
fn extremum_native_and_ordered_folds() {
    use radix_kir::build::expr::{eq, lit_u32, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, FoldOp, FoldOrder, FoldScope, Launch, ScalarType, Size};

    for op in [FoldOp::Max, FoldOp::Min, FoldOp::ArgMax, FoldOp::ArgMin] {
        for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                for scope in [FoldScope::Workgroup, FoldScope::Subgroup] {
                    let arg = matches!(op, FoldOp::ArgMax | FoldOp::ArgMin);
                    let ty = if arg {
                        ScalarType::U32
                    } else {
                        ScalarType::F32
                    };
                    let mut k = KernelBuilder::new("extremum");
                    let x = k.buffer("x", ScalarType::F32, Access::Read);
                    let out = k.buffer("out", ty, Access::Write);
                    let result = k.fold(
                        op,
                        ty,
                        scope,
                        FoldOrder::defined(128),
                        Size::lit(333),
                        |i| x.load(i),
                    );
                    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
                        k.store(out.at(lit_u32(0)), result)
                    });
                    let mut p = ProgramBuilder::new("extremum", &nvptx(), tier);
                    p.determinism(determinism);
                    p.stage(k.finish(), Launch::linear(Size::lit(128), Size::lit(1)));
                    let printed = PtxPrinter::nvptx()
                        .print(&p.build(), &nvptx())
                        .unwrap()
                        .artifact
                        .text()
                        .unwrap()
                        .to_owned();
                    let native = !arg && determinism == Determinism::Bounded;
                    if native {
                        let name = if op == FoldOp::Max { "max" } else { "min" };
                        let ftz = if tier == KernelTier::Default {
                            ""
                        } else {
                            ".ftz"
                        };
                        assert!(
                            printed.contains(&format!("{name}{ftz}.f32")),
                            "{op:?} {tier:?}"
                        );
                        assert!(printed.contains("0f7FC00000"));
                        assert!(!printed.contains("setp.nan.f32"));
                        assert!(!printed.contains("_fold_i_"));
                    } else {
                        assert!(printed.contains("setp.nan.f32"));
                        let twos = printed
                            .lines()
                            .filter(|line| {
                                line.trim_start().starts_with("mov.u32 ")
                                    && line.trim_end().ends_with(", 2;")
                            })
                            .count();
                        assert_eq!(twos, 1, "{op:?} {tier:?} {determinism:?}");
                        let lines: Vec<_> = printed.lines().map(str::trim).collect();
                        let two = lines
                            .iter()
                            .position(|line| line.starts_with("mov.u32 ") && line.ends_with(", 2;"))
                            .unwrap();
                        let zero = lines[two - 2]
                            .strip_prefix("mov.u32 ")
                            .unwrap()
                            .strip_suffix(", 0;")
                            .unwrap();
                        assert!(
                            lines[two - 1].starts_with("mov.u32 ")
                                && lines[two - 1].ends_with(", 1;")
                        );
                        assert!(
                            two < lines
                                .iter()
                                .position(|line| line.starts_with("setp.ge.u32 "))
                                .unwrap()
                        );
                        assert!(
                            !printed.contains(&format!("add.u32 {zero}, {zero},")),
                            "class zero must not be the mutable loop base"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn f64_extremum_keeps_the_ordered_fallback() {
    use radix_kir::build::expr::{eq, lit_u32, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, FoldOp, FoldOrder, FoldScope, Launch, ScalarType, Size};

    for op in [FoldOp::Max, FoldOp::Min] {
        for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                for scope in [FoldScope::Workgroup, FoldScope::Subgroup] {
                    let mut k = KernelBuilder::new("extremum_f64");
                    let x = k.buffer("x", ScalarType::F64, Access::Read);
                    let out = k.buffer("out", ScalarType::F64, Access::Write);
                    let result = k.fold(
                        op,
                        ScalarType::F64,
                        scope,
                        FoldOrder::defined(128),
                        Size::lit(333),
                        |i| x.load(i),
                    );
                    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
                        k.store(out.at(lit_u32(0)), result)
                    });
                    let mut p = ProgramBuilder::new("extremum_f64", &nvptx(), tier);
                    p.determinism(determinism);
                    p.stage(k.finish(), Launch::linear(Size::lit(128), Size::lit(1)));
                    let printed = PtxPrinter::nvptx()
                        .print(&p.build(), &nvptx())
                        .unwrap()
                        .artifact
                        .text()
                        .unwrap()
                        .to_owned();
                    assert!(printed.contains("setp.nan.f64"), "{op:?} {tier:?}");
                    assert!(!printed.contains("max.f64"));
                    assert!(!printed.contains("min.f64"));
                }
            }
        }
    }
}

/// The entry's exit: a body ending in `return` printed its own `ret;` and the
/// entry appends none, while a body that falls through still gets the one
/// `ret;` the entry needs.
#[test]
fn a_returning_body_prints_one_ret_and_an_open_body_still_exits() {
    use radix_kir::build::expr::thread_x;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, Launch, ScalarType, Size};

    let print = |kernel: KernelBuilder| {
        let mut p = ProgramBuilder::new("exit", &nvptx(), KernelTier::Default);
        p.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        PtxPrinter::nvptx()
            .print(&p.build(), &nvptx())
            .unwrap()
            .artifact
            .text()
            .unwrap()
            .to_owned()
    };

    let mut kernel = KernelBuilder::new("returns");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    kernel.store(y.at(thread_x()), thread_x());
    kernel.return_();
    let text = print(kernel);
    assert_eq!(text.matches("ret;").count(), 1, "{text}");

    let mut kernel = KernelBuilder::new("open");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    kernel.store(y.at(thread_x()), thread_x());
    let text = print(kernel);
    assert_eq!(text.matches("ret;").count(), 1, "{text}");
}
