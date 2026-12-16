//! The three-`.sum()` corpus kernel constructs correctly versioned device
//! resources from production-lowered MIR:
//! `corpus/behavior/kernel-launch/three-sums-distinct-shapes` lowers one body
//! carrying `a.sum() + b.sum() + c.sum()` over inputs of three distinct
//! shapes (`[2, 3]`, `[5, 3]`, `[4, 2]`). The hand-built constructor proof
//! (`split_recipes_constructs_full_sums_over_distinct_input_shapes`) feeds
//! hand-built MIR straight to the constructor; this test drives the real
//! driver lowering (`with_interpreted_bound_package_mir`) and constructs with
//! the exact production option block the cpu-device route builds
//! (`lower_admitted`, `DeviceImageBackend::Cpu`), so a producer regression
//! between MIR lowering and resource recording fails here.

use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix_mir::MirKernelResourceAccess;
use radix_mir_values::BufferHost;
use std::path::{Path, PathBuf};

fn case() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/kernel-launch/three-sums-distinct-shapes")
}

#[test]
fn production_lowering_constructs_versioned_resources_for_three_full_sums() {
    use crate::package::mir::faber_mir_seams;

    let config = Config::default().with_target(Target::MirClif);
    let mut host = BufferHost::with_argumenta(vec![]);
    radix::program::mir::with_interpreted_bound_package_mir(
        &config,
        &case(),
        &mut host,
        &faber_mir_seams(),
        |lowered, _validated, _exit_code, _host| {
            // The production option block for `DeviceImageBackend::Cpu`
            // (`lower_admitted`): Cpu shares the input GEMV, keeps the
            // transpose as its own recipe, and splits row operations bare.
            let options = radix_kir_lower::device_program::DeviceProgramBuildOptions {
                shared_input_gemv: true,
                resident_transposes:
                    radix_kir_lower::device_program::ResidentTransposePolicy::PermuteSwapOnly,
                split_recipes: true,
                pointwise_fusion: Default::default(),
                ..Default::default()
            };
            let constructed = super::program::device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &options,
                None,
            )?;
            let Some((program, semantics, _step_ids, emissions)) = constructed else {
                panic!(
                    "the cpu-device route must construct a device program for the three-sums kernel"
                );
            };
            assert!(
                program.kernels.len() >= 2,
                "the three reductions must materialize separate kernels: {:#?}",
                program.kernels
            );

            // Every emissions-signature input binding that names a source
            // local maps to the matching kernel resource; the three reduction
            // inputs are version 1 with their declared shapes, over distinct
            // source locals. Production output count is not pinned: only the
            // structural facts are.
            let mut sources = Vec::new();
            for (emission, kernel) in emissions.iter().zip(&program.kernels) {
                for binding in std::iter::once(&emission.signature.input)
                    .chain(&emission.signature.extra_inputs)
                {
                    let Some(local) = binding.source_local else {
                        continue;
                    };
                    let Some(resource) = kernel.resources.iter().find(|resource| {
                        resource.binding.group == binding.group
                            && resource.binding.binding == binding.binding
                    }) else {
                        continue;
                    };
                    sources.push((
                        local,
                        resource.version.version,
                        resource.version.shape.clone(),
                    ));
                }
            }
            let mut reduction_locals = Vec::new();
            for shape in [vec![2_u64, 3], vec![5, 3], vec![4, 2]] {
                let hit = sources
                    .iter()
                    .find(|(_, _, found)| found.as_ref() == Some(&shape))
                    .unwrap_or_else(|| {
                        panic!("no version-1 source of shape {shape:?}: {sources:?}")
                    });
                assert_eq!(
                    hit.1, 1,
                    "shape {shape:?} must be version 1, not {}: {sources:?}",
                    hit.1
                );
                reduction_locals.push(hit.0);
            }
            assert_ne!(
                reduction_locals[0], reduction_locals[1],
                "the three reductions read distinct inputs: {sources:?}"
            );
            assert_ne!(
                reduction_locals[0], reduction_locals[2],
                "the three reductions read distinct inputs: {sources:?}"
            );
            assert_ne!(
                reduction_locals[1], reduction_locals[2],
                "the three reductions read distinct inputs: {sources:?}"
            );

            // Every write slot is version 1 over a pairwise-distinct buffer:
            // no reduction result aliases another.
            let writes = program
                .kernels
                .iter()
                .flat_map(|kernel| kernel.resources.iter())
                .filter(|resource| resource.access == MirKernelResourceAccess::Write)
                .collect::<Vec<_>>();
            assert!(
                !writes.is_empty(),
                "the reductions must write distinct buffers: {:#?}",
                program.kernels
            );
            for write in &writes {
                assert_eq!(
                    write.version.version, 1,
                    "every write slot is version 1: {:#?}",
                    writes
                );
            }
            for (index, first) in writes.iter().enumerate() {
                for second in writes.iter().skip(index + 1) {
                    assert_ne!(
                        first.buffer.id, second.buffer.id,
                        "written buffers are pairwise distinct: {:#?}",
                        writes
                    );
                }
            }

            program
                .validate_with_semantics(&semantics)
                .expect("production-lowered reduction resources pass the shared semantic gate");
            Ok(())
        },
    )
    .unwrap_or_else(|diagnostics| panic!("lowering failed: {diagnostics:?}"));
}
