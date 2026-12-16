//! Paired CPU device regression for the folds in generated backward companions.
//!
//! One package is planned and run three times: under the production policies,
//! with every pointwise candidate materialized, and with every resident right
//! transpose materialized. Only one fold differs between each pair of plans, so
//! a stage that disappears belongs to the fold under test and nothing else.
//! The same backward entries then run on the CPU device session under the
//! same three policies: every printed gradient must agree with the
//! forced-materialized control and with the in-source oracle.

use crate::package::with_lowered_package_mir;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix_kir_lower::device_program::{DeviceProgramBuildOptions, ResidentTransposePolicy};
use radix_kir_lower::pointwise_fusion::PointwiseFusionPolicy;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::image::fold_override::DeviceFoldPolicies;

/// What the CPU image plans with: a legal pointwise pair folds, either
/// right-transpose spelling folds into the product.
const PRODUCTION: DeviceFoldPolicies = DeviceFoldPolicies {
    pointwise: PointwiseFusionPolicy::Optimized,
    resident_transposes: ResidentTransposePolicy::Fold,
};
/// Only the pointwise fold is off: the producer keeps its own stage.
const POINTWISE_OFF: DeviceFoldPolicies = DeviceFoldPolicies {
    pointwise: PointwiseFusionPolicy::ForceMaterialized,
    resident_transposes: ResidentTransposePolicy::Fold,
};
/// Only the transpose fold is off: the view keeps its transpose stage.
const TRANSPOSE_OFF: DeviceFoldPolicies = DeviceFoldPolicies {
    pointwise: PointwiseFusionPolicy::Optimized,
    resident_transposes: ResidentTransposePolicy::Materialized,
};

const PASS_LINES: [&str; 6] = [
    "PASS: returned pointwise chain VJP",
    "PASS: shared pointwise producer VJP",
    "PASS: consumed-plus-returned pointwise producer VJP",
    "PASS: parameter right-transpose VJP",
    "PASS: computed right-transpose VJP",
    "PASS: shared left-transpose VJP",
];

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/companion-fold-pair")
}

/// The CPU image's build options under `folds`.
fn options(folds: DeviceFoldPolicies) -> DeviceProgramBuildOptions {
    DeviceProgramBuildOptions {
        shared_input_gemv: true,
        resident_transposes: folds.resident_transposes,
        pointwise_fusion: folds.pointwise,
        split_recipes: true,
        ..Default::default()
    }
}

/// Stages the dispatch plan declares per backward entry: one kernel unit per
/// stage. A decomposed entry names its stages `<entry>__<index>`; the entry
/// keeps its name when it is one stage.
fn stages(package: &Path, folds: DeviceFoldPolicies) -> BTreeMap<String, usize> {
    let config = Config::default().with_target(CodegenTarget::MirStepper);
    with_lowered_package_mir(&config, package, |lowered| {
        let (device, _, _, _) = super::program::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &options(folds),
            None,
        )
        .unwrap_or_else(|diagnostics| {
            panic!(
                "{:?} builds a device program under {folds:?}: {diagnostics:?}",
                package
            )
        })
        .unwrap_or_else(|| panic!("{:?} has no device kernels", package));
        let mut stages = BTreeMap::new();
        for unit in &device.kernels {
            let entry = unit
                .entry
                .rsplit_once("__")
                .filter(|(_, index)| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
                .map_or(unit.entry.as_str(), |(entry, _)| entry);
            *stages.entry(entry.to_owned()).or_insert(0) += 1;
        }
        stages
    })
    .unwrap_or_else(|diagnostics| panic!("{:?} lowers: {diagnostics:?}", package))
}

#[test]
fn companion_fold_pair_plans_remove_only_the_fold_under_test() {
    let package = package();
    let production = stages(&package, PRODUCTION);
    let pointwise_off = stages(&package, POINTWISE_OFF);
    let transpose_off = stages(&package, TRANSPOSE_OFF);
    for (entry, pointwise_stages, transpose_stages) in [
        // dX = G + G·Y: the single-use producer G·Y leaves its stage for the
        // add that is returned; no transpose is involved.
        ("chain_loss_backward", 1, 0),
        // dP = dQ + dQ is read by both dX = dP·Y and dY = dP·X: the shared
        // producer keeps its stage, and no other producer has one consumer.
        ("shared_chain_backward", 0, 0),
        // dP = dQ * Y is both consumed by dX = dR + dP and returned as dZ:
        // a consumed-plus-returned gradient intermediate keeps its stage.
        ("consumed_returned_chain_backward", 0, 0),
        // dX = G ⋅ Wᵀ folds the parameter source; dW = Xᵀ ⋅ G stays materialized.
        ("loss_backward", 0, 1),
        // dX = G ⋅ (W + W)ᵀ folds the computed source's transpose.
        ("computed_loss_backward", 0, 1),
        // Two left transposes and a returned transpose: nothing folds.
        ("shared_loss_backward", 0, 0),
    ] {
        let production = production
            .get(entry)
            .unwrap_or_else(|| panic!("{entry} is a planned entry: {production:?}"));
        let pointwise_off = pointwise_off
            .get(entry)
            .unwrap_or_else(|| panic!("{entry} is planned with pointwise off: {pointwise_off:?}"));
        let transpose_off = transpose_off
            .get(entry)
            .copied()
            .unwrap_or_else(|| panic!("{entry} is planned with transposes off: {transpose_off:?}"));
        assert_eq!(
            pointwise_off - production,
            pointwise_stages,
            "{entry}: stages the pointwise control keeps ({pointwise_off:?} vs {production:?})"
        );
        assert_eq!(
            transpose_off - production,
            transpose_stages,
            "{entry}: stages the transpose control keeps ({transpose_off:?} vs {production:?})"
        );
    }
    // The counterexamples keep their materialized stage under production too:
    // a non-square left transpose and a shared transposed weight never fold.
    for entry in ["loss_backward", "shared_loss_backward"] {
        assert!(
            production[entry] >= 2,
            "{entry} keeps its materialized left transpose: {production:?}"
        );
    }
}

#[cfg(all(feature = "device-runtime", feature = "mir-clif"))]
#[test]
fn companion_fold_pair_cpu_sessions_agree_with_the_control_and_oracle() {
    use crate::package::clif_device::test_support::{
        ClifFoldOverride, ClifTestTarget, request, run_package,
    };

    let package = package();
    let run = |fold_override: Option<ClifFoldOverride>| {
        let mut req = request(&package, ClifTestTarget::Cpu, &[]);
        req.fold_override = fold_override;
        let out = run_package(req);
        let takes = out
            .runtime_receipt
            .as_ref()
            .map_or(0, |r| r.fold_override_takes);
        let lines = out.into_stdout_or_err().unwrap_or_else(|err| {
            panic!("CPU device session under {fold_override:?} failed: {err}")
        });
        (lines, takes)
    };
    let (production, _) = run(None);
    let (pointwise_off, pointwise_takes) = run(Some(ClifFoldOverride::PointwiseOff));
    let (transpose_off, transpose_takes) = run(Some(ClifFoldOverride::TransposeOff));
    // The package control reached the images the two controls built.
    assert!(
        pointwise_takes >= 1 && transpose_takes >= 1,
        "the package fold override must reach the CPU image builds: pointwise={pointwise_takes}, transpose={transpose_takes}"
    );
    for (name, lines) in [
        ("production", &production),
        ("pointwise materialized", &pointwise_off),
        ("transpose materialized", &transpose_off),
    ] {
        assert_eq!(
            lines, &PASS_LINES,
            "{name}: every gradient matches the oracle"
        );
    }
}
