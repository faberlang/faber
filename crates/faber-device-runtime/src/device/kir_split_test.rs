//! A product or row operation fused with other computation launches through KIR once the program
//! is built with `split_recipes`: the recipe's group is bare, the computation around it is its own
//! kernel, and the product and row recipes read the bare group.

use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;

/// The corpus package at `case`, built with `options`: every kernel unit of its device program
/// beside the recipe the KIR lowering gives it (`None` when it is not a product or a row
/// operation), `Err` with the form it refuses by name.
fn recipes_of(
    case: &str,
    options: &DeviceProgramBuildOptions,
) -> Vec<(String, Option<Result<(), String>>)> {
    let root = if case.starts_with("tests/fixtures/") {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(case)
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus")
            .join(case)
    };
    // A package case loads whole; a single-file case that reads a CLI operand runs here with
    // the operand bound to one.
    let dir = tempfile::tempdir().expect("a temporary directory");
    let entry = if root.join("faber.toml").is_file() {
        root
    } else {
        let source = std::fs::read_to_string(root.join("main.fab")).expect("the case reads");
        let source = source
            .replace("@ operand { type = int, binding = n }\n", "")
            .replace(
                "main args args {\n    let signed n ← args.n",
                "main {\n    let signed n ← 1",
            );
        let source = source
            .lines()
            .filter(|line| !line.starts_with("@ cli {"))
            .collect::<Vec<_>>()
            .join("\n");
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, source).expect("the case writes");
        entry
    };
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let built = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            options,
            None,
        )
        .map_err(|error| format!("{error:?}"))
        .and_then(|built| built.ok_or_else(|| "no device kernels".to_owned()));
        let (program, _, _, emissions) = match built {
            Ok(built) => built,
            Err(error) => return vec![("<program>".to_owned(), Some(Err(error)))],
        };
        program
            .kernels
            .iter()
            .zip(&emissions)
            .map(|(unit, emission)| {
                let verdict = |result: Result<(), LowerError>| {
                    Some(result.map_err(|error| error.to_string()))
                };
                let verdict = match &unit.plan {
                    CollectionKernelPlan::TiledMatMul(_) => verdict(
                        radix_kir_lower::product_recipe::product_operands(emission, &unit.plan)
                            .map(|_| ()),
                    ),
                    CollectionKernelPlan::RowSoftmax(_)
                    | CollectionKernelPlan::CausalMaskedSoftmax(_)
                    | CollectionKernelPlan::RmsNormalization(_)
                    | CollectionKernelPlan::LayerNormalization(_) => verdict(
                        radix_kir_lower::recipes::row_operands(emission, &unit.plan).map(|_| ()),
                    ),
                    _ => None,
                };
                (unit.entry.clone(), verdict)
            })
            .collect()
    })
    .expect("the package lowers")
}

/// The options a Metal image builds its program with.
fn metal() -> DeviceProgramBuildOptions {
    DeviceProgramBuildOptions {
        shared_input_gemv: true,
        resident_transposes: radix_kir_lower::device_program::ResidentTransposePolicy::Fold,
        split_recipes: false,
        pointwise_fusion: Default::default(),
        ..Default::default()
    }
}

fn split() -> DeviceProgramBuildOptions {
    DeviceProgramBuildOptions {
        split_recipes: true,
        ..metal()
    }
}

fn fused_forms(
    recipes: &[(String, Option<Result<(), String>>)],
) -> Vec<&(String, Option<Result<(), String>>)> {
    recipes
        .iter()
        .filter(|(_, verdict)| {
            matches!(verdict, Some(Err(form)) if form.contains("inside a larger kernel body") || form.contains("windowed outputs"))
        })
        .collect()
}

const CROSS_ENTROPY_AD_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ radix { lane = "air" }
@ radix backward "loss_backward"
@ public
kernel loss(tensor<f32, [256, 49152]> logits, tensor<f32, [256, 49152]> onehot) → f32 {
    return logits.cross_entropy(onehot)
}


main {
    mut tensor<f32, [256, 49152]> lg ← empty
    mut tensor<f32, [256, 49152]> oh ← empty
    let _ got_loss ← loss(lg, oh)
    let _ grads ← loss_backward(lg, oh, null, 2.5)
    let [g, ?] ← grads
    print g[[0, 0]]
}
"#;

#[test]
fn generated_cross_entropy_companion_splits_at_softmax_and_keeps_its_elementwise_tail() {
    let source = CROSS_ENTROPY_AD_SOURCE;
    assert!(source.contains("loss_backward(lg, oh, null, 2.5)"));
    let dir = tempfile::tempdir().expect("temporary directory");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("the non-unit-upstream case writes");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let companion = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "loss_backward")
            })
            .expect("the generated backward companion exists");
        let validation = lowered.validated.validation();
        let decomposition = radix_kir_lower::decompose_kernel_function_split(
            companion,
            validation,
            radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT,
            false,
            true,
        )
        .expect("the generated companion decomposes");
        let row = decomposition
            .subchains
            .iter()
            .position(|subchain| matches!(subchain.plan, CollectionKernelPlan::RowSoftmax(_)))
            .expect("the companion has a row-softmax stage");
        assert!(
            row + 1 < decomposition.subchains.len(),
            "the softmax keeps its elementwise tail"
        );
        assert!(
            !decomposition
                .subchains
                .iter()
                .any(|subchain| matches!(subchain.plan, CollectionKernelPlan::AxisReduction(_))),
            "the softmax-minus-targets gradient has no class reduction: {:?}",
            decomposition
                .subchains
                .iter()
                .map(|subchain| &subchain.plan)
                .collect::<Vec<_>>()
        );
        let tail = &decomposition.subchains[row + 1];
        assert_eq!(tail.plan, CollectionKernelPlan::Elementwise);
        assert!(
            tail.consumes.contains(&row),
            "the elementwise tail consumes the row softmax: {:?}",
            tail.consumes
        );
        let tail_function =
            decomposition.subchain_function(companion, row + 1, validation.types.as_table());
        assert!(
            tail_function
                .params
                .iter()
                .any(|param| param.local == radix_mir::MirLocalId(3)),
            "the upstream scalar remains a tail operand: {:?}",
            tail_function.params
        );
        assert_eq!(
            decomposition
                .return_tuple_fields(companion)
                .map(|fields| fields.len()),
            Some(2),
            "both generated gradients remain tuple outputs"
        );
        assert_eq!(tail.outputs.len(), 2, "both tuple fields remain exposed");

        let isolated = radix_mir::ValidatedMir::new(
            radix_mir::MirProgram {
                functions: vec![companion.clone()],
            },
            validation.clone(),
        )
        .expect("the generated companion validates on its own");
        let options = DeviceProgramBuildOptions {
            split_recipes: true,
            ..DeviceProgramBuildOptions::default()
        };
        let (program, _, _, _) = super::device_program_with_emissions(
            &isolated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &options,
            None,
        )
        .expect("device construction accepts the split companion")
        .expect("the companion emits device kernels");
        assert!(
            program
                .kernels
                .iter()
                .any(|unit| matches!(unit.plan, CollectionKernelPlan::RowSoftmax(_))),
            "device construction must carry the row plan: {:?}",
            program
                .kernels
                .iter()
                .map(|unit| &unit.plan)
                .collect::<Vec<_>>()
        );
        assert!(
            program
                .kernels
                .iter()
                .any(|unit| matches!(unit.plan, CollectionKernelPlan::Elementwise))
        );
        Ok::<(), String>(())
    })
    .expect("the generated companion package lowers")
    .expect("the softmax and tail are separate dependent stages");
}

#[test]
fn a_fused_matrix_product_is_bare_once_recipes_split() {
    let case = "product/kernel-fused-mean-extents";
    let fused = recipes_of(case, &metal());
    assert!(!fused_forms(&fused).is_empty(), "{fused:?}");
    let bare = recipes_of(case, &split());
    assert!(fused_forms(&bare).is_empty(), "{:?}", fused_forms(&bare));
    assert!(
        bare.iter()
            .any(|(_, verdict)| matches!(verdict, Some(Ok(())))),
        "{bare:?}"
    );
}

#[test]
fn a_fused_row_operation_is_bare_once_recipes_split() {
    let case = "tests/fixtures/kir-split/softmax-backward-ad";
    let fused = recipes_of(case, &metal());
    assert!(!fused_forms(&fused).is_empty(), "{fused:?}");
    let bare = recipes_of(case, &split());
    assert!(fused_forms(&bare).is_empty(), "{:?}", fused_forms(&bare));
}

/// The corpus cases whose products and row operations sat inside larger bodies and are bare once
/// recipes split. That includes a scalar broadcast tail (`fill(z, dy / n)`,
/// `device/air-lane-vjp`) and an elementwise group that stores into an explicit output
/// parameter (`product/tensor-fragment/tiny-linear-device*`).
#[test]
fn the_fused_corpus_cases_are_bare_once_recipes_split() {
    for case in [
        "device/air-lane-vjp",
        "device/device-function-range",
        "device/gt13-adjoint-numeric",
        "product/kernel-mixed-output-backward",
        "product/tensor-fragment/tiny-linear-device",
        "product/tensor-fragment/tiny-linear-device-relu",
        "product/tensor-fragment/tiny-linear-device-two-matmul",
        "tests/fixtures/kir-split/embedding-backward-ad",
        "tests/fixtures/kir-split/rope-backward-ad",
        "tests/fixtures/kir-split/rmsnorm-backward-ad",
        "tests/fixtures/kir-split/softmax-backward-ad",
    ] {
        let bare = recipes_of(case, &split());
        assert!(
            fused_forms(&bare).is_empty(),
            "{case}: {:?}",
            fused_forms(&bare)
        );
        assert!(
            bare.iter().all(|(entry, _)| entry != "<program>"),
            "{case}: the split program must build: {bare:?}"
        );
    }
}

#[test]
fn a_broadcast_tail_is_its_own_group_once_recipes_split() {
    // The scalar broadcast tail (`fill(z, dy / n)`) is an elementwise group with a scalar input:
    // fused, it keeps the backward products inside one body; split, it is a kernel of its own
    // and every product is bare.
    let case = "device/air-lane-vjp";
    let fused = recipes_of(case, &metal());
    assert!(!fused_forms(&fused).is_empty(), "{fused:?}");
    let bare = recipes_of(case, &split());
    assert!(fused_forms(&bare).is_empty(), "{:?}", fused_forms(&bare));
    assert!(bare.len() > fused.len(), "{bare:?}");
}

#[test]
fn an_elementwise_group_that_stores_into_an_output_parameter_is_split_from_its_product() {
    let case = "product/tensor-fragment/tiny-linear-device-relu";
    let fused = recipes_of(case, &metal());
    assert!(!fused_forms(&fused).is_empty(), "{fused:?}");
    let bare = recipes_of(case, &split());
    assert!(fused_forms(&bare).is_empty(), "{:?}", fused_forms(&bare));
    assert!(
        bare.iter()
            .any(|(_, verdict)| matches!(verdict, Some(Ok(())))),
        "{bare:?}"
    );
}
