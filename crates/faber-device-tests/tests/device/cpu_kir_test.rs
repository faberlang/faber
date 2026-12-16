//! The CPU device's lane-write stripe plan: which printed stage carries a
//! proven per-lane write stripe, what it resolves to for one chunk, and the
//! exclusions that keep its trusted extents sound.

use super::write_stripes_of;
use radix_kir::build::expr::{add, lit_f32, lit_i32, lit_u32, mul, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{AtomicOp, MemoryOrder, Scope};
use radix_kir::param::{Access, ConstantSlot};
use radix_kir::printer::PrintedStage;
use radix_kir::{
    KernelDomain, KernelTier, Launch, Program, ScalarType, Size, StageSpan, Target, WriteTarget,
};
use radix_kir_clif::kir::compile_lane_stage;

fn program_of(kernel: radix_kir::Kernel, launch: Launch) -> Program {
    let target = Target::cranelift();
    let mut program = ProgramBuilder::new("t", &target, KernelTier::Default);
    program.stage(kernel, launch);
    program.build()
}

fn printed_stage(program: &Program) -> PrintedStage {
    compile_lane_stage(program, &Target::cranelift(), 0)
        .expect("the Cranelift printer compiles the test stage")
        .stage
}

fn empty_printed() -> PrintedStage {
    PrintedStage {
        entry: "stage".to_owned(),
        launch: Launch::linear(Size::lit(4), Size::lit(1)),
        bindings: Vec::new(),
    }
}

fn stripe_kernel(name: &str) -> radix_kir::Kernel {
    let mut kernel = KernelBuilder::new(name);
    kernel.lane_domain();
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    for offset in 0..4 {
        let index = add(mul(thread_x(), lit_u32(4)), lit_u32(offset));
        kernel.store(out.at(index), lit_f32(0.0));
    }
    kernel.finish()
}

fn one_stage(kernel: radix_kir::Kernel) -> Program {
    program_of(kernel, Launch::linear(Size::lit(4), Size::lit(1)))
}

#[test]
fn a_lane_store_stripe_resolves_to_the_chunks_element_range() {
    let program = one_stage(stripe_kernel("striped"));
    let printed = printed_stage(&program);
    let stripes = write_stripes_of(&program, 0, &printed).expect("a proven stripe plan");
    assert_eq!(stripes.targets(), &[(0, 4)]);
    let extents = stripes.resolve(3..7, |_| None);
    assert_eq!(extents.get(&0), Some(&vec![12..28]));
    let clipped = stripes.resolve(3..7, |_| Some(26));
    assert_eq!(clipped.get(&0), Some(&vec![12..26]));
}

#[test]
fn an_atomic_on_the_target_omits_it() {
    let mut kernel = KernelBuilder::new("atomic");
    kernel.lane_domain();
    let out = kernel.buffer("out", ScalarType::I32, Access::ReadWrite);
    for offset in 0..4 {
        let index = add(mul(thread_x(), lit_u32(4)), lit_u32(offset));
        kernel.store(out.at(index.clone()), lit_i32(1));
        kernel.atomic(
            AtomicOp::Add,
            out.at(index),
            lit_i32(1),
            Scope::Device,
            MemoryOrder::Relaxed,
        );
    }
    let program = one_stage(kernel.finish());
    let printed = printed_stage(&program);
    assert_eq!(write_stripes_of(&program, 0, &printed), None);
}

#[test]
fn a_write_target_loaded_by_its_body_keeps_whole_views() {
    let mut write_only = KernelBuilder::new("write_readwrite_stripe");
    write_only.lane_domain();
    let out = write_only.buffer("out", ScalarType::F32, Access::ReadWrite);
    for offset in 0..4 {
        let index = add(mul(thread_x(), lit_u32(4)), lit_u32(offset));
        write_only.store(out.at(index), lit_f32(0.0));
    }
    let write_only = one_stage(write_only.finish());
    let printed = printed_stage(&write_only);
    assert_eq!(
        write_stripes_of(&write_only, 0, &printed)
            .expect("a ReadWrite target with no reads remains stripeable")
            .targets(),
        &[(0, 4)]
    );

    let mut kernel = KernelBuilder::new("read_write_stripe");
    kernel.lane_domain();
    let out = kernel.buffer("out", ScalarType::F32, Access::ReadWrite);
    let neighbor = out.load(add(mul(thread_x(), lit_u32(4)), lit_u32(4)));
    for offset in 0..4 {
        let index = add(mul(thread_x(), lit_u32(4)), lit_u32(offset));
        kernel.store(out.at(index), neighbor.clone());
    }
    let program = one_stage(kernel.finish());
    let printed = printed_stage(&program);
    assert_eq!(write_stripes_of(&program, 0, &printed), None);
}

#[test]
fn a_window_a_slab_origin_or_a_constants_slot_keeps_whole_views() {
    let mut windowed = KernelBuilder::new("windowed");
    windowed.lane_domain();
    let out = windowed.buffer("out", ScalarType::F32, Access::Write);
    windowed.range("window");
    for offset in 0..4 {
        let index = add(mul(thread_x(), lit_u32(4)), lit_u32(offset));
        windowed.store(out.at(index), lit_f32(0.0));
    }
    let windowed = one_stage(windowed.finish());
    assert_eq!(write_stripes_of(&windowed, 0, &empty_printed()), None);

    let mut slab = KernelBuilder::new("slab");
    slab.lane_domain();
    let out = slab.buffer("out", ScalarType::F32, Access::Write);
    slab.slab_origin("out");
    for offset in 0..4 {
        let index = add(mul(thread_x(), lit_u32(4)), lit_u32(offset));
        slab.store(out.at(index), lit_f32(0.0));
    }
    let slab = one_stage(slab.finish());
    assert_eq!(write_stripes_of(&slab, 0, &empty_printed()), None);

    let mut constants = KernelBuilder::new("constants");
    constants.lane_domain();
    let out = constants.buffer("out", ScalarType::F32, Access::Write);
    constants.constants("cfg", vec![ConstantSlot::Window("window".to_owned())]);
    for offset in 0..4 {
        let index = add(mul(thread_x(), lit_u32(4)), lit_u32(offset));
        constants.store(out.at(index), lit_f32(0.0));
    }
    let constants = one_stage(constants.finish());
    assert_eq!(write_stripes_of(&constants, 0, &empty_printed()), None);
}

#[test]
fn a_cooperative_stage_or_a_split_lane_span_keeps_whole_views() {
    let mut cooperative = one_stage(stripe_kernel("cooperative"));
    let printed = printed_stage(&cooperative);
    assert!(
        write_stripes_of(&cooperative, 0, &printed).is_some(),
        "the same stage is striped while it is a lane launch"
    );
    cooperative.stages[0]
        .kernel_mut()
        .expect("the stage runs a kernel")
        .domain = KernelDomain::Cooperative;
    assert_eq!(write_stripes_of(&cooperative, 0, &printed), None);

    let target = Target::cranelift();
    let mut split = ProgramBuilder::new("t", &target, KernelTier::Default);
    split.stage(
        stripe_kernel("split"),
        Launch::linear(Size::lit(4), Size::lit(1)),
    );
    let mut split = split.build();
    let printed = printed_stage(&split);
    assert!(
        write_stripes_of(&split, 0, &printed).is_some(),
        "the same stage is striped while it is a linear launch"
    );
    split.stages[0].span = StageSpan::SplitLanes {
        range: "window".to_owned(),
        lanes: Size::lit(16),
        owned: vec![radix_kir::OwnedWrite {
            target: WriteTarget::Buffer("out".to_owned()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(16),
            total_bytes: Size::lit(64),
        }],
        reads: Vec::new(),
    };
    assert_eq!(write_stripes_of(&split, 0, &printed), None);
}

#[test]
fn a_store_that_is_not_a_lane_stripe_keeps_whole_views() {
    let mut kernel = KernelBuilder::new("plain");
    kernel.lane_domain();
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    kernel.store(out.at(lit_u32(0)), lit_f32(0.0));
    let program = one_stage(kernel.finish());
    assert_eq!(write_stripes_of(&program, 0, &empty_printed()), None);
}

/// One lane each of `3001` rows: a four-cell row tensor (stride four) and a scalar tensor (stride
/// one), both written whole-row per lane. `3001` is not a multiple of the two worker counts that
/// split it unevenly, so the last chunk is padded.
const KERNEL: &str = "stripe_write";

fn source() -> String {
    format!(
        r#"@ public
kernel {KERNEL}(tensor<f32, [3001]> src, mut tensor<f32, [3001, 4]> vec_out, mut tensor<f32, [3001]> scalar_out) → void {{
    for from src at [i] thread lane let v {{
        vec_out[[i, 0]] ← v
        vec_out[[i, 1]] ← v
        vec_out[[i, 2]] ← v
        vec_out[[i, 3]] ← v
        scalar_out[[i]] ← v
    }}
}}
"#
    )
}

fn package_of(source: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("create the fixture package");
    std::fs::create_dir(root.path().join("src")).expect("create src");
    std::fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"cpu-kir-lane-stripes\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write the manifest");
    std::fs::write(root.path().join("src/main.fab"), source).expect("write the source");
    root
}

/// The real CPU image the session builds for the fixture package carries the stripe plan: the
/// image is printed by `print_cpu_class`, which is the only place a `KirChunk` is built.
#[test]
fn a_real_cpu_image_prints_the_lane_kernel_with_both_stripe_targets() {
    use crate::package::mir::cpu_proba::open_case_dispatcher;
    use crate::package::mir::with_lowered_package_mir;
    use radix::module::driver::Config;

    let package = package_of(&source());
    with_lowered_package_mir(&Config::default(), package.path(), |lowered| {
        open_case_dispatcher(package.path(), lowered, None)
    })
    .expect("the fixture package lowers")
    .expect("the CPU image builds for the fixture package");

    let printed = super::PRINTED_STRIPES
        .lock()
        .expect("printed stripe registry");
    let striped = printed
        .iter()
        .find(|(_, strides)| strides.contains(&4) && strides.contains(&1))
        .unwrap_or_else(|| {
            panic!("the lane kernel's chunk carries both stripe targets: {printed:?}")
        });
    assert!(
        striped.1.contains(&4),
        "the vector row target: {:?}",
        striped.1
    );
}

#[test]
fn stripe_report_accumulates_only_proven_stripes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stripes.json");
    let mut report = std::collections::BTreeMap::new();
    super::write_stripe_report(&path, &mut report, "whole_view", None);
    let stripes = super::KirWriteStripes {
        targets: vec![(0, 4), (1, 1)],
    };
    super::write_stripe_report(&path, &mut report, "lane", Some(&stripes));
    super::write_stripe_report(&path, &mut report, "lane", Some(&stripes));
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(json, serde_json::json!({"lane": [1, 4]}));
}
