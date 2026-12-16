//! A `do all` block over `⇥` kernels imported from another module of the
//! package delivers their faults at the block, not after every call.
//!
//! Lowering used to decide whether a unit delivers kernel faults from the
//! unit's own `⇥` kernels only. A `main` whose `⇥` kernels live in
//! `./kernels` therefore emitted no handled-block markers, the runner saw no
//! omnia block, and every call committed and waited: A2 on Metal synced the
//! host twice per step (stage1 and stage2), 218,371 times in a full run.

use crate::test_support::with_lowered_package_mir;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix_mir::{MirDeviceBlockOp, MirIntrinsic, MirStatementKind};
use std::path::Path;

#[test]
fn do_all_over_imported_failable_kernels_opens_an_omnia_block() {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/a2-flood-stencil");
    let config = Config::default().with_target(Target::MirClif);
    let omnia_blocks = with_lowered_package_mir(&config, &package, |lowered| {
        lowered
            .validated
            .program()
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(
                            call.intrinsic,
                            MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Enter { omnia: true, .. })
                        )
                )
            })
            .count()
    })
    .expect("the package lowers");
    // `main` has two `do all … catch err` blocks over `kernels.stage1` and
    // `kernels.stage2` (default mode and `loop` mode).
    assert_eq!(omnia_blocks, 2, "each `do all` block opens an omnia block");
}
