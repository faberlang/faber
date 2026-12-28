#![cfg(feature = "private-tests")]
//! The Muon whole-tensor normalization keeps its Frobenius inverse norm on the device.
//!
//! Both per-unit steps hand the reduction buffer straight to the consuming `scale_2d` kernel,
//! which computes `1 / (sqrt(ss[0]) + eps)` from a device buffer load. The only tensor flattening
//! left in the fixture is the final host correctness oracle (`check_muon_2d`, `check_adamw_1d`),
//! which inspects completed results outside the per-unit loop.

use super::driver::with_prepared_package_mir_with_cli_mode_and_consumer;
use super::{CliPlanningMode, Config, PackageMirConsumer};
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_lower::kernel_decomposition::decompose_kernel_function;
use radix_kir_lower::lane::{LaneKernel, lower_tensor_kernel, param_name};
use radix_kir_oracle::{Buffer, Memory, Value, run};
use radix_mir::{MirCollectionOp, MirIntrinsic, MirPlaceBase, MirStatementKind};
use radix_types::MirMathFunction;
use std::fs;
use std::path::{Path, PathBuf};

const PACKAGE_TOML: &str = "[package]\nname = \"muon-expr\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n";

/// The checked-in Muon expression fixture, staged as a package so it lowers through the same
/// prepared-package entry an interpreted run uses.
fn stage_fixture(dir: &Path) -> PathBuf {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/monomorphization/muon-layer-expr.fab");
    let body = fs::read_to_string(source).expect("read the Muon expression fixture");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(dir.join("faber.toml"), PACKAGE_TOML).expect("write faber.toml");
    let entry = src.join("main.fab");
    fs::write(&entry, body).expect("write fixture entry");
    entry
}

fn name_of(lowered: &super::LoweredMirUnit<'_>, function: &radix_mir::MirFunction) -> String {
    function
        .name
        .map(|name| lowered.interner.resolve(name).to_owned())
        .unwrap_or_default()
}

fn collection_ops<'a>(
    function: &'a radix_mir::MirFunction,
) -> Vec<(usize, &'a MirCollectionOp, &'a radix_mir::MirRuntimeCall)> {
    function
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter().enumerate())
        .filter_map(|(index, statement)| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            let MirIntrinsic::Collection(op) = &call.intrinsic else {
                return None;
            };
            Some((index, op, call))
        })
        .collect()
}

#[test]
fn muon_steps_keep_normalization_on_device() {
    let dir = crate::test_support::test_temp_dir("muon-scalar-sqrt");
    let entry = stage_fixture(dir.as_ref());
    with_prepared_package_mir_with_cli_mode_and_consumer(
        &Config::default(),
        &entry,
        &["1".to_owned()],
        CliPlanningMode::Parsed,
        PackageMirConsumer::Interpreted,
        &crate::test_support::test_mir_seams(),
        |_, lowered| {
            let mut steps: Vec<String> = Vec::new();
            let mut scaling = 0;
            for function in &lowered.validated.program().functions {
                let name = name_of(lowered, function);
                let flatten: Vec<usize> = collection_ops(function)
                    .into_iter()
                    .filter(|(_, op, _)| **op == MirCollectionOp::TensorFlatten)
                    .map(|(index, _, _)| index)
                    .collect();
                if name.contains("muon_step_wide") || name.contains("muon_step_tall") {
                    steps.push(name.clone());
                    assert!(
                        flatten.is_empty(),
                        "{name} still reads the reduction buffer on the host: {flatten:?}"
                    );
                } else if name.contains("scale_2d") {
                    scaling += 1;
                    assert!(
                        flatten.is_empty(),
                        "{name} still flattens its inputs: {flatten:?}"
                    );
                    let sqrts: Vec<_> = collection_ops(function)
                        .into_iter()
                        .filter(|(_, op, _)| {
                            **op == MirCollectionOp::ScalarMath(MirMathFunction::Sqrt)
                        })
                        .collect();
                    assert_eq!(sqrts.len(), 1, "{name}: one scalar sqrt, got {sqrts:?}");
                    let receiver = &sqrts[0].2.args[0];
                    let radix_mir::MirOperand::Place(place) = receiver else {
                        panic!("{name}: scalar sqrt must load a device buffer, got {receiver:?}");
                    };
                    assert!(
                        matches!(place.base, MirPlaceBase::Local(local)
                            if function.params.iter().any(|param| param.local == local)),
                        "{name}: scalar sqrt receiver must be a kernel parameter buffer"
                    );
                    assert!(
                        place.projections.iter().any(|projection| matches!(
                            projection,
                            radix_mir::MirProjection::Index(_)
                        )),
                        "{name}: scalar sqrt must read one element of the reduction buffer"
                    );
                } else {
                    // Any other readback must be the final correctness oracle.
                    assert!(
                        flatten.is_empty()
                            || name.contains("check_muon_2d")
                            || name.contains("check_adamw_1d")
                            || name.contains("outside"),
                        "{name} flattens a tensor outside the correctness oracle: {flatten:?}"
                    );
                }
            }
            assert!(
                steps.contains(&"muon_step_wide".to_owned())
                    && steps.contains(&"muon_step_tall".to_owned()),
                "both Muon step forms must be instantiated: {steps:?}"
            );
            assert_eq!(scaling, 4, "one normalization kernel per Muon shape");
            Ok(())
        },
    )
    .expect("the Muon expression fixture lowers through the prepared-package entry");
}

#[test]
fn muon_scale_kernels_lower_and_run_with_device_normalization() {
    let dir = crate::test_support::test_temp_dir("muon-scalar-sqrt-run");
    let entry = stage_fixture(dir.as_ref());
    with_prepared_package_mir_with_cli_mode_and_consumer(
        &Config::default(),
        &entry,
        &["1".to_owned()],
        CliPlanningMode::Parsed,
        PackageMirConsumer::Interpreted,
        &crate::test_support::test_mir_seams(),
        |_, lowered| {
            let context = lowered.validated.validation();
            let target = Target::cranelift();
            let mut handled = 0;
            let mut counts: Vec<usize> = Vec::new();
            for function in &lowered.validated.program().functions {
                let name = name_of(lowered, function);
                if !name.contains("scale_2d") {
                    continue;
                }
                let decomposition = decompose_kernel_function(function, context)
                    .unwrap_or_else(|error| panic!("{name} must decompose: {error:?}"));
                assert_eq!(decomposition.subchains.len(), 1, "{name}: one elementwise kernel");
                let signature =
                    radix_mir::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                        function,
                        context,
                        &lowered.interner,
                    )
                    .unwrap_or_else(|error| panic!("{name} needs a kernel ABI: {error:?}"));
                let kernel = LaneKernel {
                    name: "scale_2d",
                    function,
                    signature: &signature,
                    context,
                    domain: Some(0),
                    rank: 1,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                };
                let program = lower_tensor_kernel(
                    &kernel,
                    &decomposition.subchains[0].plan,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{name} must lower: {error:?}"));
                radix_kir::validate(&program, &target)
                    .unwrap_or_else(|error| panic!("{name} KIR must validate: {error:?}"));
                let buffer = |local: u32| {
                    let resource = signature
                        .resources()
                        .find(|resource| resource.source_local == Some(radix_mir::MirLocalId(local)))
                        .unwrap_or_else(|| panic!("{name}: no storage buffer for local {local}"));
                    param_name(resource.binding)
                };
                let count = usize::try_from(signature.input.element_count).expect("element count fits");
                let (src, eps) = (buffer(0), buffer(3));
                let (ss, dst) = (buffer(1), buffer(2));
                // Non-unit norm and non-unit epsilon: 1 / (sqrt(25) + 1) = 1/6, so a kernel that
                // dropped the sqrt (1/26) or added epsilon inside it (1/sqrt(26)) differs.
                for (input, sum, epsilon, expected) in [
                    (2.0f32, 25.0f32, 1.0f32, 2.0f32 / 6.0f32),
                    (2.0, 0.0, 0.25, 8.0),
                    (0.0, 0.0, 0.25, 0.0),
                ] {
                    let mut memory = Memory::new()
                        .with_buffer(&src, Buffer::from_f32(&vec![input; count]))
                        .with_buffer(&ss, Buffer::from_f32(&[sum]))
                        .with_buffer(&dst, Buffer::zeroed(ScalarType::F32, count))
                        .with_scalar(&eps, Value::F32(epsilon));
                    run(&program, &mut memory)
                        .unwrap_or_else(|error| panic!("{name} must execute: {error:?}"));
                    for got in memory.buffer(&dst).unwrap().f32s() {
                        assert!(
                            (got - expected).abs() < 0.00001,
                            "{name}: {got} != {expected} for sum {sum} eps {epsilon}"
                        );
                    }
                }
                counts.push(count);
                handled += 1;
            }
            assert_eq!(handled, 4, "one normalization kernel per Muon shape");
            // 32x64 and 64x64 wide, 64x128 wide and 128x64 tall: the tall form is the 128x64 one.
            counts.sort_unstable();
            assert_eq!(
                counts,
                vec![2048, 4096, 8192, 8192],
                "wide and tall Muon shapes must all lower"
            );
            Ok(())
        },
    )
    .expect("the Muon expression fixture lowers and executes its normalization kernels");
}
