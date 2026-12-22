//! Unit tests for the cross-lane trees and the element loops of folds.

use crate::PtxPrinter;
use radix_kir::build::expr::{add, lit_u32, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{FoldOp, FoldOrder, FoldScope, KernelTier, Launch, ScalarType, Size, Target};

/// A workgroup fold of `count` `f32` elements over `lanes` lanes with
/// `partials` partials, printing its result (`result` type) at `out[0]`.
fn workgroup_fold(op: FoldOp, result: ScalarType, lanes: u32, partials: u32, count: u32) -> String {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wg_fold");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let out = k.buffer("out", result, Access::Write);
    let folded = k.fold(
        op,
        result,
        FoldScope::Workgroup,
        FoldOrder::defined(partials),
        Size::lit(u64::from(count)),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), folded);
    let mut program = ProgramBuilder::new("folds", &target, KernelTier::Default);
    program.stage(
        k.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), Size::lit(1)),
    );
    PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("a workgroup fold prints")
        .artifact
        .text()
        .expect("PTX printer emits text")
        .to_owned()
}

/// The register `mov.u32 {reg}, {source};` binds (a special register, or a
/// size constant printed as `{value}`).
fn moved_into(text: &str, source: &str) -> String {
    let line = text
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("mov.u32 ") && line.ends_with(&format!(", {source};")))
        .unwrap_or_else(|| panic!("no `{source}` move:\n{text}"));
    line["mov.u32 ".len()..]
        .split(',')
        .next()
        .expect("a register")
        .to_owned()
}

#[test]
fn a_workgroup_fold_finishes_in_warp_shuffles_with_four_barriers() {
    let ptx = workgroup_fold(FoldOp::Sum, ScalarType::F32, 128, 256, 1024);
    assert_eq!(
        ptx.matches("bar.sync 0;").count(),
        4,
        "one store barrier, the step-64 barrier, the broadcast and the reuse barrier:\n{ptx}"
    );
    // Steps 16, 8, 4, 2 and 1 are register shuffles.
    assert_eq!(
        ptx.matches("shfl.sync.down.b32").count(),
        5,
        "one shuffle per remaining step:\n{ptx}"
    );
    // Warp 0 reads step 32 back once; nothing else crosses at lane 32.
    assert_eq!(
        ptx.matches("+128]").count(),
        1,
        "only the step-32 read is at 32 lanes:\n{ptx}"
    );
}

#[test]
fn an_arg_workgroup_fold_shuffles_its_index_too() {
    let ptx = workgroup_fold(FoldOp::ArgMax, ScalarType::U32, 128, 256, 1024);
    assert_eq!(
        ptx.matches("bar.sync 0;").count(),
        4,
        "the same four barriers as a plain fold:\n{ptx}"
    );
    assert_eq!(
        ptx.matches("shfl.sync.down.b32").count(),
        10,
        "value and coordinate shuffle at every step:\n{ptx}"
    );
    assert_eq!(
        ptx.matches("+128]").count(),
        2,
        "the step-32 read loads a value and a coordinate:\n{ptx}"
    );
    assert!(
        ptx.contains("st.shared.u32") && ptx.contains("ld.shared.u32"),
        "the coordinate goes through the indices array:\n{ptx}"
    );
}

#[test]
fn a_workgroup_as_narrow_as_a_warp_keeps_the_shared_tree() {
    let ptx = workgroup_fold(FoldOp::Sum, ScalarType::F32, 32, 32, 64);
    assert!(
        !ptx.contains("shfl.sync.down.b32"),
        "a 32-lane workgroup has no upper half to read:\n{ptx}"
    );
    // One store barrier, five shared steps and the reuse barrier.
    assert_eq!(
        ptx.matches("bar.sync 0;").count(),
        7,
        "the shared tree keeps its barriers:\n{ptx}"
    );
}

#[test]
fn the_element_loop_runs_full_blocks_then_one_checked_block() {
    let ptx = workgroup_fold(FoldOp::Sum, ScalarType::F32, 128, 256, 1500);
    let tid = moved_into(&ptx, "%tid.x");
    let count = moved_into(&ptx, "1500");
    // One lane add for the branchless block and one for the checked block,
    // not one per element.
    let lane_adds = ptx
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("add.u32 ") && line.ends_with(&format!(", {tid};")))
        .count();
    assert_eq!(lane_adds, 2, "the lane add is hoisted:\n{ptx}");
    // The two per-element bounds checks of the single checked block, and the
    // guard that skips it when nothing is left.
    let bounds = ptx
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("setp.lt.u32 ") && line.ends_with(&format!(", {count};")))
        .count();
    assert_eq!(bounds, 3, "only the tail is checked:\n{ptx}");
    assert!(
        ptx.contains("sub.u32") && ptx.contains("setp.ge.u32"),
        "the full blocks are bounded by `count - base >= P`:\n{ptx}"
    );
    // The full-blocks loop body carries no per-element bound check.
    let head = ptx
        .lines()
        .position(|line| line.trim().starts_with("sub.u32 "))
        .expect("the full-blocks loop");
    let body: Vec<&str> = ptx
        .lines()
        .skip(head)
        .take_while(|line| !line.trim().starts_with("bra "))
        .collect();
    assert!(
        body.iter().all(|line| !line.contains("setp.lt.u32")),
        "the full-blocks loop is branchless:\n{ptx}"
    );
}

/// A workgroup arg fold of `count` `elem`-typed integers: the elements are
/// the buffer's, and the result is the winning element's index (`u32`).
fn int_arg_workgroup_fold(
    op: FoldOp,
    elem: ScalarType,
    lanes: u32,
    partials: u32,
    count: u32,
) -> String {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wg_arg_fold");
    let input = k.buffer("input", elem, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let folded = k.fold(
        op,
        ScalarType::U32,
        FoldScope::Workgroup,
        FoldOrder::defined(partials),
        Size::lit(u64::from(count)),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), folded);
    let mut program = ProgramBuilder::new("folds", &target, KernelTier::Default);
    program.stage(
        k.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), Size::lit(1)),
    );
    PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("an integer arg fold prints")
        .artifact
        .text()
        .expect("PTX printer emits text")
        .to_owned()
}

/// An integer arg partial starts at the extreme an element beats: the low
/// bound for `ArgMax` and the high bound for `ArgMin`, signed and unsigned.
/// An identity at the wrong extreme leaves an unseen partial's index
/// (`u32::MAX`) unbeatable, so the fold would print the unseen index as its
/// result instead of an element's.
#[test]
fn an_integer_arg_partial_starts_where_an_element_beats_it() {
    for (op, elem, identity) in [
        (FoldOp::ArgMax, ScalarType::I64, "-9223372036854775808"),
        (FoldOp::ArgMin, ScalarType::I64, "9223372036854775807"),
        (FoldOp::ArgMax, ScalarType::U64, "0"),
        (FoldOp::ArgMin, ScalarType::U64, "18446744073709551615"),
    ] {
        let ptx = int_arg_workgroup_fold(op, elem, 128, 256, 1024);
        let suffix = if elem == ScalarType::I64 {
            "s64"
        } else {
            "u64"
        };
        // One identity move per partial; `per_lane` is 2 here.
        let inits = ptx
            .lines()
            .map(str::trim)
            .filter(|line| {
                line.starts_with(&format!("mov.{suffix} "))
                    && line.ends_with(&format!("{identity};"))
            })
            .count();
        assert_eq!(inits, 2, "{op:?} over {elem:?} partials:\n{ptx}");
        // The unseen index (`u32::MAX`) moves with it, one per partial.
        let unseen = ptx
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("mov.u32 ") && line.ends_with(", 4294967295;"))
            .count();
        assert_eq!(unseen, 2, "{op:?} over {elem:?} indices:\n{ptx}");
    }
}

/// The instructions that write `reg`: their first operand (the destination of
/// a PTX instruction), after any guard predicate. A register the prologue
/// binds once and the body only reads has exactly one write.
fn writes_of<'a>(text: &'a str, reg: &str) -> Vec<&'a str> {
    text.lines()
        .map(str::trim)
        .filter(|line| {
            let mut tokens = line.split_whitespace();
            let first = tokens.next().unwrap_or_default();
            if first.starts_with('@') {
                tokens.next();
            }
            tokens
                .next()
                .is_some_and(|operand| operand.trim_end_matches([',', ';']) == reg)
        })
        .collect()
}

/// An arg fold learns its element type by probing the element expression,
/// and the probe must leave the printer as it found it. The element here
/// reads a thread ID the kernel has not used yet: the probe binds it in the
/// prologue and caches its register, and the fold then reallocates that
/// register number for its own partials and lanes. A probe that kept its
/// prologue move and cache would have the fold overwrite the thread ID the
/// element reads, so the register the prologue binds is written exactly
/// once.
#[test]
fn an_arg_fold_element_probe_leaves_the_thread_id_intact() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wg_arg_probe");
    let input = k.buffer("input", ScalarType::I64, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let folded = k.fold(
        FoldOp::ArgMax,
        ScalarType::U32,
        FoldScope::Workgroup,
        FoldOrder::defined(256),
        Size::lit(1024),
        |i| input.load(add(i, thread_x())),
    );
    k.store(out.at(lit_u32(0)), folded);
    let mut program = ProgramBuilder::new("folds", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(128), Size::lit(1)));
    let ptx = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("an arg fold whose element reads the thread ID prints")
        .artifact
        .text()
        .expect("PTX printer emits text")
        .to_owned();
    let tid = moved_into(&ptx, "%tid.x");
    let writes = writes_of(&ptx, &tid);
    assert_eq!(
        writes.len(),
        1,
        "the thread ID register {tid} is written only by its prologue move:\n{ptx}"
    );
}

/// Check the lane-zero comparisons use declared predicate registers in their branches.
fn broadcast_predicates(ptx: &str) -> Vec<String> {
    let declared = ptx
        .lines()
        .map(str::trim)
        .find_map(|line| line.strip_prefix(".reg .pred %p<"))
        .and_then(|rest| rest.strip_suffix(">;"))
        .and_then(|count| count.parse::<u32>().ok())
        .expect("predicate register declaration");
    let predicates: Vec<String> = ptx
        .lines()
        .map(str::trim)
        .filter_map(|line| line.strip_prefix("setp.eq.u32 "))
        .filter(|line| line.ends_with(", 0;"))
        .map(|line| {
            let reg = line.split(',').next().expect("comparison destination");
            let index: u32 = reg
                .strip_prefix("%p")
                .and_then(|suffix| suffix.parse().ok())
                .unwrap_or_else(|| {
                    panic!("comparison destination is not a predicate: {line}\n{ptx}")
                });
            assert!(index < declared, "predicate {reg} is not declared:\n{ptx}");
            assert!(ptx.contains(&format!("@!{reg} bra ")), "{ptx}");
            reg.to_owned()
        })
        .collect();
    assert!(!predicates.is_empty(), "no lane-zero comparison:\n{ptx}");
    predicates
}

#[test]
fn a_workgroup_broadcast_publishes_lane_zero_through_shared_memory() {
    use radix_kir::ir::Expr;

    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wb");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let input = k.buffer("input", ScalarType::U32, Access::Read);
    let broadcast = k.bind(Expr::WorkgroupBroadcast {
        value: Box::new(input.load(thread_x())),
    });
    k.store(out.at(lit_u32(0)), broadcast);
    let mut program = ProgramBuilder::new("wb", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let ptx = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("a workgroup broadcast prints")
        .artifact
        .text()
        .expect("PTX printer emits text")
        .to_owned();
    assert!(
        ptx.contains(".shared .align 16 .b8 kir_wb_wb0[4];"),
        "{ptx}"
    );
    assert_eq!(broadcast_predicates(&ptx).len(), 1, "{ptx}");
    assert!(ptx.contains("@") && ptx.contains("st.shared.u32"), "{ptx}");
    assert!(ptx.contains("bar.sync 0;"), "{ptx}");
    assert!(ptx.contains("ld.shared.u32"), "{ptx}");
    assert!(ptx.contains("%tid.y") && ptx.contains("%tid.z"), "{ptx}");
    assert_eq!(ptx.matches("bar.sync 0;").count(), 2, "{ptx}");
    assert!(ptx.find("bra ").unwrap() < ptx.find("ld.global").unwrap());
}

#[test]
fn consecutive_workgroup_broadcasts_use_distinct_predicates() {
    use radix_kir::ir::{Axis, Expr};

    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wb_twice");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let first = k.bind(Expr::WorkgroupBroadcast {
        value: Box::new(input.load(thread_x())),
    });
    let second = k.bind(Expr::WorkgroupBroadcast {
        value: Box::new(input.load(Expr::ThreadId(Axis::Y))),
    });
    k.store(output.at(lit_u32(0)), first);
    k.store(output.at(lit_u32(1)), second);
    let mut program = ProgramBuilder::new("wb_twice", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let ptx = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("two workgroup broadcasts print")
        .artifact
        .text()
        .expect("PTX printer emits text")
        .to_owned();
    let predicates = broadcast_predicates(&ptx);
    assert_eq!(predicates.len(), 2, "{ptx}");
    assert_ne!(predicates[0], predicates[1], "{ptx}");
    assert_eq!(ptx.matches("st.shared.f32").count(), 2, "{ptx}");
    assert_eq!(ptx.matches("ld.shared.f32").count(), 2, "{ptx}");
}
