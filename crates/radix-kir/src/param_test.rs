//! `ExtentMap` keeps one entry per logical axis: a later mapping replaces an earlier one.

use super::*;
use crate::build::{KernelBuilder, ProgramBuilder};
use crate::program::Launch;
use crate::size::Size;
use crate::target::Target;
use crate::types::ScalarType;
use radix_syntax::KernelTier;

#[test]
fn constant_offset_uses_slot_order_in_the_kernel_block() {
    let mut builder = KernelBuilder::new("constants");
    builder.constants(
        "cfg",
        vec![
            ConstantSlot::Window("window".into()),
            ConstantSlot::SlabOrigin { buffer: "a".into() },
            ConstantSlot::SlabOrigin { buffer: "b".into() },
            ConstantSlot::SlabOrigin { buffer: "c".into() },
        ],
    );
    let kernel = builder.finish();
    assert_eq!(
        kernel.constant_offset(&ConstantSlot::Window("window".into())),
        Some(0)
    );
    assert_eq!(
        kernel.constant_offset(&ConstantSlot::SlabOrigin { buffer: "a".into() }),
        Some(8)
    );
    assert_eq!(
        kernel.constant_offset(&ConstantSlot::SlabOrigin { buffer: "c".into() }),
        Some(24)
    );
    assert_eq!(
        kernel.constant_offset(&ConstantSlot::Window("missing".into())),
        None
    );
}

#[test]
fn constant_slots_use_aligned_offsets() {
    let slots = [
        ConstantSlot::Window("lanes".into()),
        ConstantSlot::SlabOrigin { buffer: "a".into() },
        ConstantSlot::SlabOrigin { buffer: "b".into() },
    ];
    assert_eq!(constant_slot_offset(&slots, 0), Some(0));
    assert_eq!(constant_slot_offset(&slots, 1), Some(8));
    assert_eq!(constant_slot_offset(&slots, 2), Some(24));
    assert_eq!(constant_slot_offset(&slots, usize::MAX), None);
}

#[test]
fn extent_remapped_after_stage_replaces_auto_identity_without_duplicates() {
    let mut kb = KernelBuilder::new("k");
    let _x = kb.buffer("x", ScalarType::F32, Access::Read);
    let _n = kb.extent("x", 0);
    let kernel = kb.finish();

    let target = Target::metal();
    let mut pb = ProgramBuilder::new("p", &target, KernelTier::Default);
    pb.stage(kernel, Launch::linear(Size::lit(64), Size::lit(1)));
    pb.extent_remapped(("x", 0), ("y", 1));
    let program = pb.build();

    assert_eq!(program.extent_map.entries.len(), 1);
    let binding = program
        .extent_map
        .binding("x", 0)
        .expect("remapped extent must be present");
    assert_eq!(binding.physical, ("y".to_owned(), 1));
}
