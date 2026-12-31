//! Inspection and KIR emission fold an ordinary resident right transpose the
//! same way the single-device image does. A non-square left transpose stays
//! its own recipe. WGSL keeps the permute-swap-only policy.

use radix_kir::Target;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, ResidentTransposePolicy, SharedInputGemvGridLimit,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;

use radix_kir_lower::kir_build::{group_options, resident_transpose_policy, shared_gemv_limit};

// Both kernels return a tensor product, so every kernel emits on the
// cranelift and metal profiles. The right product reads the parameter `w`
// through a single-use ordinary transpose; the left product's transpose is
// the nonfoldable control.
// The forward `loss` kernel is not `@ public`, so the device program holds
// only the generated backward entry the fixture exercises.
const SOURCE: &str = r#"
@ radix { lane = "air" }
@ radix backward "loss_backward"
kernel loss(tensor<f32, [2, 3]> x, tensor<f32, [3, 4]> w) → f32 {
    return (x ⋅ w).mean()
}

main {
    let tensor<f32, [2, 3]> x ← empty
    let tensor<f32, [3, 4]> w ← empty
    let _ gradients ← loss_backward(x, w, null, 1.0)
}
"#;

fn programs_in(dump: &str, target: &str) -> Vec<String> {
    let section = dump
        .split("\ntarget ")
        .find(|section| section.starts_with(target))
        .unwrap_or_else(|| panic!("the dump has no `{target}` section:\n{dump}"));
    section
        .lines()
        .filter_map(|line| line.strip_prefix("kernel "))
        .filter_map(|header| header.split_whitespace().next())
        .filter(|name| {
            name.strip_prefix('k').is_some_and(|rest| {
                !rest.is_empty()
                    && rest
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || byte == b'_')
            })
        })
        .map(str::to_owned)
        .collect()
}

/// Image options for one profile: the resident-transpose policy is the
/// image's selection, not the inspection helper.
fn image_options(target: &Target, fold: bool) -> DeviceProgramBuildOptions {
    DeviceProgramBuildOptions {
        shared_input_gemv: shared_gemv_limit(target).is_some(),
        shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(target),
        resident_transposes: if fold {
            ResidentTransposePolicy::Fold
        } else {
            ResidentTransposePolicy::PermuteSwapOnly
        },
        split_recipes: true,
        ..DeviceProgramBuildOptions::default()
    }
}

struct FixturePlans {
    entries: Vec<String>,
    all_entries: Vec<String>,
    /// `TiledMatMul` launches whose `right_transposed` flag is set.
    folded_products: usize,
    /// Transpose recipes on the fixture kernels, including a left transpose
    /// that cannot fold and, when the policy keeps it, the ordinary right one.
    transposes: usize,
}

fn fixture_plans(package: &std::path::Path, options: DeviceProgramBuildOptions) -> FixturePlans {
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(&config, package, |lowered| {
        let (device, _, _, _) = radix_kir_lower::kir_build::program::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &options,
            None,
        )
        .unwrap_or_else(|diagnostics| panic!("device program: {diagnostics:?}"))
        .expect("device kernels");
        let fixture = |function| {
            lowered
                .validated
                .function_by_id(function)
                .and_then(|function| function.name)
                .is_some_and(|name| lowered.interner.resolve(name) == "loss_backward")
        };
        let units: Vec<_> = device
            .kernels
            .iter()
            .filter(|unit| fixture(unit.function))
            .collect();
        let folded_products = units
            .iter()
            .filter(|unit| {
                matches!(
                    &unit.plan,
                    CollectionKernelPlan::TiledMatMul(plan) if plan.right_transposed
                )
            })
            .count();
        let transposes = units
            .iter()
            .filter(|unit| matches!(unit.plan, CollectionKernelPlan::Transpose(_)))
            .count();
        FixturePlans {
            entries: units.iter().map(|unit| unit.entry.clone()).collect(),
            all_entries: device
                .kernels
                .iter()
                .map(|unit| unit.entry.clone())
                .collect(),
            folded_products,
            transposes,
        }
    })
    .unwrap_or_else(|diagnostics| panic!("lower: {diagnostics:?}"))
}

fn emission_names(profile: &str, entry: &std::path::Path) -> Result<Vec<String>, String> {
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    match crate::package::kir_document::emit_documents(&config, entry, profile) {
        Ok(text) => {
            let body = text
                .strip_prefix("+++ toml\n\n+++ sexp kir\n")
                .and_then(|body| body.strip_suffix('\n'))
                .expect("IR-only .fab document");
            let programs = radix_kir::program_codec::decode_programs(body).expect("decode KIR");
            // One unit can expand to several classes; their program names
            // carry a class suffix (`.cpu`, `.cpu_row`) the unit entry does
            // not, so compare the stripped, deduplicated unit names.
            let mut names: Vec<String> = programs
                .into_iter()
                .map(|(program, _)| {
                    program
                        .name
                        .split('.')
                        .next()
                        .expect("nonempty program name")
                        .to_owned()
                })
                .collect();
            names.dedup();
            Ok(names)
        }
        Err(diagnostics) => Err(format!("{diagnostics:?}")),
    }
}

#[test]
fn inspect_and_emitted_kir_match_the_resident_transpose_image() {
    let root = tempfile::tempdir().expect("fixture");
    let entry = root.path().join("products.fab");
    std::fs::write(&entry, SOURCE).expect("write fixture");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let dump = format!(
        "\n{}",
        super::inspect(&config, &entry).expect("inspection builds")
    );

    for (profile, id) in [("cranelift", "cranelift"), ("metal", "metal")] {
        let target = Target::builtin(&radix_kir::target::TargetId::new(id)).expect(id);
        assert_eq!(
            resident_transpose_policy(&target),
            ResidentTransposePolicy::Fold
        );
        let image = fixture_plans(&entry, image_options(&target, true));
        let held = fixture_plans(
            &entry,
            group_options(
                shared_gemv_limit(&target),
                resident_transpose_policy(&target),
            ),
        );
        assert_eq!(
            held.all_entries, image.all_entries,
            "{profile}: inspection options diverge from the image"
        );
        assert_eq!(
            image.folded_products, 1,
            "{profile}: one product folds the right transpose"
        );
        assert_eq!(
            image.transposes, 1,
            "{profile}: the left transpose stays and the right transpose does not"
        );
        assert_eq!(programs_in(&dump, profile), image.all_entries);
        let names = emission_names(profile, &entry)
            .unwrap_or_else(|refusal| panic!("{profile}: emitted KIR refused: {refusal}"));
        assert_eq!(names, image.all_entries, "{profile}: emitted KIR");
    }

    let wgsl = Target::builtin(&radix_kir::target::TargetId::new("wgsl")).expect("wgsl");
    assert_eq!(
        resident_transpose_policy(&wgsl),
        ResidentTransposePolicy::PermuteSwapOnly
    );
    let wgsl_plans = fixture_plans(&entry, image_options(&wgsl, false));
    assert_eq!(wgsl_plans.folded_products, 0);
    assert_eq!(
        wgsl_plans.transposes, 2,
        "wgsl keeps the ordinary right transpose and the left transpose"
    );
    assert_eq!(programs_in(&dump, "wgsl"), wgsl_plans.all_entries);
    assert_ne!(
        wgsl_plans.entries.len(),
        fixture_plans(
            &entry,
            image_options(
                &Target::builtin(&radix_kir::target::TargetId::new("metal")).expect("metal"),
                true,
            )
        )
        .entries
        .len(),
        "a shared group would hide the policy difference"
    );
}
