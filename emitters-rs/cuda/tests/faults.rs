//! Device faults: the fault record binding and its compare-and-swap write.

use crate::common::launch_args::ptx_entry_signatures;
use crate::common::lint::lint;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{ge, lit_i32, lit_u32, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::printer::{BindingSource, PrintError, Printer};
use radix_kir::{Access, FAULT_FATAL_BOUNDS, KernelTier, Launch, ScalarType, Size, Target};

/// A lane past `bound` faults with its index as the detail; the rest store.
fn bounded(launch: Launch) -> radix_kir::Program {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("bounded");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    kernel.if_then(ge(thread_x(), lit_u32(32)), |then| {
        then.fault(FAULT_FATAL_BOUNDS, Some(thread_x()));
    });
    kernel.store(y.at(thread_x()), thread_x());
    let mut program = ProgramBuilder::new("bounded", &target, KernelTier::Default);
    program.stage(kernel.finish(), launch);
    program.build()
}

#[test]
fn a_fault_binds_the_record_last_and_writes_it_by_compare_and_swap() {
    let program = bounded(Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program, &Target::nvptx_sm80())
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    let [stage] = printed.stages.as_slice() else {
        panic!("one stage");
    };
    let last = stage.bindings.last().expect("bindings");
    assert_eq!(last.source, BindingSource::FaultRecord);
    assert_eq!(
        stage
            .bindings
            .iter()
            .filter(|b| b.source == BindingSource::FaultRecord)
            .count(),
        1
    );
    // The record is one more 64-bit pointer parameter.
    let signature = &ptx_entry_signatures(text)[&stage.entry];
    assert_eq!(signature.param_sizes, vec![8; stage.bindings.len()]);
    // Ordinary cooperative kernels still report the global invocation lane.
    assert!(text.contains("mad.wide.u32"), "{text}");
    // Lane word at 8, code at 0, detail at 16; the lowest lane wins the word.
    let code = format!(", {FAULT_FATAL_BOUNDS};");
    for needle in [
        "ld.relaxed.gpu.global.u64",
        "atom.acquire.gpu.global.cas.b64",
        "+16], ",
        "setp.le.u64",
        "+8], ",
        "st.relaxed.gpu.global.u64",
        code.as_str(),
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

#[test]
fn the_record_words_are_written_under_the_lane_word_lock() {
    // The lane word is the lock: the winner sets its top bit, writes the code
    // and the detail, and only then releases it with its own lane, so the
    // record never mixes the words of two lanes.
    let program = bounded(Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program, &Target::nvptx_sm80())
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    let at = |needle: &str| {
        text.find(needle)
            .unwrap_or_else(|| panic!("{needle}\n{text}"))
    };
    let lock = at("atom.acquire.gpu.global.cas.b64");
    let detail = at("st.relaxed.gpu.global.u64");
    let unlock = at("st.release.gpu.global.u64");
    assert!(
        text.contains("or.b64") && text.contains("0x8000000000000000"),
        "{text}"
    );
    assert!(lock < detail && detail < unlock, "{text}");
    assert!(lock < at("st.relaxed.gpu.global.u32 [%"), "{text}");
    assert!(
        !text.contains("atom.relaxed.gpu.global.cas.b64"),
        "an unordered claim of the record\n{text}"
    );
}

#[test]
fn a_stage_that_cannot_fault_binds_no_record() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("plain");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    kernel.store(y.at(thread_x()), thread_x());
    let mut program = ProgramBuilder::new("plain", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap();
    assert!(
        !printed
            .artifact
            .text()
            .unwrap()
            .contains("atom.acquire.gpu.global.cas.b64")
    );
    assert!(
        printed.stages[0]
            .bindings
            .iter()
            .all(|b| b.source != BindingSource::FaultRecord)
    );
}

#[test]
fn a_fault_in_a_launch_with_a_y_extent_is_refused_by_name() {
    let mut launch = Launch::linear(Size::lit(64), Size::lit(1));
    launch.grid[1] = Size::lit(2);
    let error = PtxPrinter::nvptx()
        .print(&bounded(launch), &Target::nvptx_sm80())
        .unwrap_err();
    let PrintError::NotImplemented { feature, .. } = error else {
        panic!("expected NotImplemented, got {error}");
    };
    assert!(feature.contains("Y or Z extent"), "{feature}");
}

#[test]
fn a_faulting_launch_with_four_billion_lanes_lowers() {
    for grid_x in [(1 << 21) - 1, 1 << 21, 1 << 22] {
        let launch = Launch::linear(Size::lit(1024), Size::lit(grid_x));
        let printed = PtxPrinter::nvptx()
            .print(&bounded(launch), &Target::nvptx_sm80())
            .expect("large launch can report faults");
        let ptx = printed.artifact.text().unwrap();
        lint(ptx).unwrap_or_else(|error| panic!("{error}\n{ptx}"));
        assert!(ptx.contains("mad.wide.u32"), "{ptx}");
        assert!(ptx.contains("atom.acquire.gpu.global.cas.b64"), "{ptx}");
    }
}

#[test]
fn three_fault_sites_share_one_cold_cas_block() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("three_faults");
    for code in [101, 102, 103] {
        kernel.if_then(ge(thread_x(), lit_u32(code - 100)), |then| {
            then.fault(code, Some(thread_x()));
        });
    }
    let mut program = ProgramBuilder::new("three_faults", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap();
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert_eq!(
        text.matches("atom.acquire.gpu.global.cas.b64").count(),
        1,
        "{text}"
    );
    let moves: Vec<_> = text
        .lines()
        .filter(|line| {
            [101, 102, 103]
                .iter()
                .any(|code| line.contains(&format!(", {code};")))
        })
        .collect();
    assert_eq!(moves.len(), 3, "{text}");
    let code_reg = moves[0].split_whitespace().nth(1).unwrap();
    for code in [101, 102, 103] {
        assert!(
            text.contains(&format!("mov.u32 {code_reg} {code};")),
            "{text}"
        );
    }
    let branches: Vec<_> = text
        .lines()
        .filter_map(|line| line.trim().strip_prefix("bra "))
        .collect();
    let target = branches
        .iter()
        .find(|branch| branches.iter().filter(|b| *b == *branch).count() == 3)
        .expect("three sites share a branch target");
    let label = target.trim_end_matches(';');
    assert!(text.contains(&format!("ret;\n{label}:")), "{text}");
}

#[test]
fn shared_fault_block_accepts_missing_and_signed_detail() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("details");
    kernel.if_then(ge(thread_x(), lit_u32(1)), |then| then.fault(101, None));
    kernel.if_then(ge(thread_x(), lit_u32(2)), |then| {
        then.fault(102, Some(lit_i32(-7)))
    });
    let mut program = ProgramBuilder::new("details", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap();
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert!(text.contains("cvt.s64.s32"), "{text}");
    assert!(text.contains("mov.u64") && text.contains(", 0;"), "{text}");
    assert_eq!(
        text.matches("atom.acquire.gpu.global.cas.b64").count(),
        1,
        "{text}"
    );
}

#[test]
fn cooperative_outer_fault_uses_group_id_not_global_thread() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("outer_fault");
    kernel.fault(FAULT_FATAL_BOUNDS, None);
    let mut kernel = kernel.finish();
    kernel.domain = radix_kir::KernelDomain::CooperativeOuter;
    let mut program = ProgramBuilder::new("outer_fault", &target, KernelTier::Default);
    program.stage(kernel, Launch::linear(Size::lit(256), Size::lit(3)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("prints");
    let ptx = printed.artifact.text().unwrap();
    let group = ptx
        .lines()
        .find(|line| line.contains(", %ctaid.x;"))
        .expect("group register");
    let reg = group
        .trim()
        .strip_prefix("mov.u32 ")
        .unwrap()
        .split(',')
        .next()
        .unwrap();
    let lines: Vec<_> = ptx.lines().map(str::trim).collect();
    assert!(
        lines.windows(2).any(|pair| {
            let Some(dest) = pair[0]
                .strip_prefix("cvt.u64.u32 ")
                .and_then(|line| line.strip_suffix(&format!(", {reg};")))
            else {
                return false;
            };
            pair[1] == format!("add.u64 {dest}, {dest}, 1;")
        }),
        "fault lane must be group + 1:\n{ptx}"
    );
    assert!(!ptx.contains("mad.wide.u32"), "{ptx}");
}
