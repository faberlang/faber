//! The row-statistics softmax shape, written by hand, validated against
//! several targets, and dumped.

use crate::common;

use common::softmax;
use radix_kir::capability;
use radix_kir::dump::dump;
use radix_kir::fold::FoldScope;
use radix_kir::validate::{Check, ValidationError, validate};
use radix_kir::{NamedExtents, Target};

fn assert_checked_and_deferred(program: &radix_kir::Program, target: &Target) {
    let report = validate(program, target).expect("softmax validates");
    assert!(report.passed.contains(&Check::BarrierUniformity));
    assert!(
        report
            .deferred_to_launch
            .iter()
            .any(|deferred| deferred.contains("grid")),
        "{report:?}"
    );
}

#[test]
fn subgroup_softmax_validates_on_metal() {
    let metal = Target::metal();
    assert_checked_and_deferred(&softmax(&metal, FoldScope::Subgroup), &metal);
}

/// A subgroup fold reads every lane of its subgroup, so the workgroup must
/// hold whole subgroups: 32 lanes are one Metal SIMD group but half an
/// AMD wave.
#[test]
fn a_subgroup_fold_needs_whole_subgroups() {
    let amd = Target::amdgcn_gfx942();
    let errors = validate(&softmax(&amd, FoldScope::Subgroup), &amd)
        .expect_err("32 lanes are half a wave of 64");
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ValidationError::SubgroupLaunch {
                workgroup: Some(32),
                subgroup: 64,
                ..
            }
        )),
        "{errors:?}"
    );
    let nvptx = Target::nvptx_sm80();
    assert_checked_and_deferred(&softmax(&nvptx, FoldScope::Subgroup), &nvptx);
}

#[test]
fn subgroup_softmax_validates_on_wgsl_as_a_one_lane_subgroup() {
    let wgsl = Target::wgsl();
    assert_checked_and_deferred(&softmax(&wgsl, FoldScope::Subgroup), &wgsl);
}

#[test]
fn workgroup_softmax_validates_on_every_gpu_and_on_wgsl() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
    ] {
        assert_checked_and_deferred(&softmax(&target, FoldScope::Workgroup), &target);
    }
}

#[test]
fn workgroup_softmax_is_refused_on_cranelift_which_has_no_barriers_yet() {
    let cranelift = Target::cranelift();
    let program = softmax(&cranelift, FoldScope::Workgroup);
    let errors = validate(&program, &cranelift).expect_err("first Cranelift cut is barrier-free");
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::Unsupported { .. }))
    );
}

#[test]
fn softmax_capability_report_differs_between_targets() {
    // A subgroup fold is serial on the CPU and remains supported there.
    let program = softmax(&Target::metal(), FoldScope::Subgroup);
    let metal = capability::report(&program, &Target::metal());
    assert_eq!(
        metal.render(),
        "needs: subgroup-fold (max), subgroup-fold (sum)\nsupported on metal\n"
    );
    let cranelift = capability::report(&program, &Target::cranelift());
    assert_eq!(
        cranelift.render(),
        "needs: subgroup-fold (max), subgroup-fold (sum)\nsupported on cranelift\n"
    );

    // A workgroup fold needs barriers, which the CPU printer does not have.
    let program = softmax(&Target::metal(), FoldScope::Workgroup);
    let metal_workgroup = capability::report(&program, &Target::metal());
    assert!(
        metal_workgroup.is_supported(),
        "{}",
        metal_workgroup.render()
    );
    let cpu_workgroup = capability::report(&program, &Target::cranelift());
    assert!(
        cpu_workgroup
            .missing
            .iter()
            .any(|need| need.feature == radix_kir::capability::Feature::WorkgroupBarrier),
        "{}",
        cpu_workgroup.render()
    );
}

#[test]
fn softmax_launch_evaluates_against_bound_extents() {
    let metal = Target::metal();
    let program = softmax(&metal, FoldScope::Subgroup);
    let bound = NamedExtents::new().with("in", 0, 4096).with("in", 1, 512);
    assert_eq!(
        program.stages[0].launch.eval(&bound),
        Ok(([32, 1, 1], [4096, 1, 1]))
    );
}

#[test]
fn softmax_dump_is_stable_and_readable() {
    let metal = Target::metal();
    let first = dump(&softmax(&metal, FoldScope::Subgroup));
    let second = dump(&softmax(&metal, FoldScope::Subgroup));
    assert_eq!(first, second);
    let expected = "\
program row_softmax target=metal tier=default determinism=bounded
extent in.0 <- in.0
extent in.1 <- in.1
stage\x200
  launch workgroup=[32, 1, 1] grid=[in.0, 1, 1]
  kernel k
    param buffer in: f32 read align=element
    param buffer out: f32 write align=element
    param extent in.0
    param extent in.1
    body
      let v0 = group_id.x
      let v1 = extent(in.1)
      let v2 = (v0 * v1)
      fold v4: f32 = max scope=subgroup order=defined(partials=128, tree=halving, grid=none) over v3 in 0..in.1 of load(global:in[(v2 + v3)], width=1, align=element)
      fold v6: f32 = sum scope=subgroup order=defined(partials=128, tree=halving, grid=none) over v5 in 0..in.1 of exp((load(global:in[(v2 + v5)], width=1, align=element) - v4))
      for v7 in thread_id.x..v1 step 32 {
        store global:out[(v2 + v7)] = (exp((load(global:in[(v2 + v7)], width=1, align=element) - v4)) / v6) width=1 policy=plain align=element
      }
";
    assert_eq!(first, expected);
}
