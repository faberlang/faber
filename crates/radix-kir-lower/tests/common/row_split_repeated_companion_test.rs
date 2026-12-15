use super::*;
use radix_kir_lower::device_program::{ResidentTransposePolicy, SharedInputGemvGridLimit};
use radix_kir_lower::pointwise_fusion::PointwiseFusionPolicy;
use radix_mir::{
    MirKernelReflection, MirKernelResourceAccess as AccessMode, MirKernelResourceKind,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_module::driver::{
    AnalyzeRequest, Config, Session, analyze_source, apply_air_backward_bundle,
    prepare_air_backward_bundle,
};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

#[path = "main_without_prints.rs"]
mod main_without_prints;

#[test]
fn row_split_repeated_companion() {
    let source = main_without_prints::body(include_str!(
        "../../../../corpus/device/companion-repeated-reduction-vjp/src/main.fab"
    ));
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(
        Config::new()
            .with_resolved_locale_pack(pack)
            .with_target(radix_module::Target::MirClif),
    );
    let mut analysis =
        analyze_source(&session, "main.fab", &source, AnalyzeRequest::default()).unwrap();
    // Use the driver's reverse AD, fusion table and AIR replacements so main's calls
    // and the resident gradient slots refer to the same definitions as the kernels.
    let bundle = prepare_air_backward_bundle(&mut analysis)
        .unwrap_or_else(|e| panic!("{}", e.message))
        .unwrap();
    let lowered = lower_analyzed_unit(
        analysis.application_view(),
        MirLoweringOptions {
            air_forward_bodies: bundle.forward_bodies(),
            ..Default::default()
        },
    )
    .unwrap();
    let lowered = apply_air_backward_bundle(lowered, bundle, &analysis, false)
        .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(
        lowered
            .companions
            .iter()
            .filter(|c| c.device_resident)
            .count(),
        2
    );
    let validated = &lowered.validated;
    let metadata = &lowered.device_function_metadata;
    let target = Target::cranelift();
    let options = DeviceProgramBuildOptions {
        shared_input_gemv: true,
        shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&target),
        resident_transposes: ResidentTransposePolicy::Fold,
        pointwise_fusion: PointwiseFusionPolicy::Optimized,
        split_recipes: true,
    };
    let (program, _, emissions) = build_device_program_with_emissions(
        validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        metadata,
        &options,
        None,
    )
    .unwrap();
    assert_eq!(program.kernels.len(), emissions.len());
    let mut count = 0;
    let mut sequences = Vec::new();
    let calls: [(&str, &[&[f64]]); 4] = [
        ("pair_loss", &[&[38.]]),
        ("pair_loss_backward", &[&[0.5, 1., 1.5, 2.], &[5., 6.]]),
        ("shared_loss", &[&[40.5]]),
        (
            "shared_loss_backward",
            &[&[0.75, 1.25, 1.75, 2.25], &[5., 6.]],
        ),
    ];
    for (name, expected) in calls {
        let function = validated
            .program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name))
            .unwrap();
        let units: Vec<_> = program
            .kernels
            .iter()
            .zip(&emissions)
            .filter(|(unit, _)| unit.function == function.id)
            .collect();
        assert!(!units.is_empty(), "{name}");
        if name == "shared_loss" {
            // Dispatch needs each fresh output's own shape. The synthetic tuple
            // has none, and allocating by byte count in the oracle masks that.
            let (mixed, _) = units
                .iter()
                .find(|(_, emission)| !emission.signature.extra_outputs.is_empty())
                .expect("partial sum and b ⊙ b produced together");
            let outputs: BTreeMap<_, _> = mixed
                .resources
                .iter()
                .filter(|slot| slot.access == AccessMode::Write)
                .map(|slot| (slot.version.element_count, slot.version.shape.as_deref()))
                .collect();
            assert_eq!(
                outputs[&1],
                Some([].as_slice()),
                "{}: partial sum",
                mixed.entry
            );
            assert_eq!(
                outputs[&2],
                Some([2].as_slice()),
                "{}: squared b",
                mixed.entry
            );
        }
        count += units.len();
        let mut row = vec![None; function.params.len()];
        let mut locals = BTreeMap::new();
        for &(unit, emission) in &units {
            for (slot, local) in unit
                .resources
                .iter()
                .zip(reflected_locals(validated, unit, emission))
            {
                if let Some(local) = local {
                    if let Some(position) = function.params.iter().position(|p| p.local == local) {
                        row[position].get_or_insert(slot.buffer.id);
                    }
                    locals.entry(local).or_insert(slot.buffer.id);
                }
            }
        }
        // Only arguments seed the call. In particular the null residual is not
        // the cotangent, and a second buffer for a parameter is not seeded.
        let mut args = vec![Some(bytes(&[1., 2., 3., 4.])), Some(bytes(&[5., 6.]))];
        if expected.len() == 2 {
            args.extend([None, Some(bytes(&[1.]))]);
        }
        assert_eq!(row.len(), args.len(), "{name}: {row:?}");
        let device: BTreeMap<_, _> = row
            .iter()
            .zip(args)
            .filter_map(|(id, arg)| Some(((*id)?, arg?)))
            .collect();
        let mut available: std::collections::BTreeSet<_> = device.keys().copied().collect();
        for &(unit, emission) in &units {
            for slot in &unit.resources {
                let binding = slot.binding.binding;
                let local = emission
                    .signature
                    .resources()
                    .find(|r| r.binding == binding)
                    .unwrap()
                    .source_local;
                let id = slot.buffer.id;
                assert!(
                    slot.access == AccessMode::Write || available.contains(&id),
                    "{name} {} binding {binding} local {local:?}: no producer for {id:?}, parameter row {row:?}",
                    unit.entry
                );
            }
            available.extend(
                unit.resources
                    .iter()
                    .filter(|r| r.access != AccessMode::Read)
                    .map(|r| r.buffer.id),
            );
        }
        sequences.push((name, function, units, expected, locals, device));
    }
    assert_eq!(count, program.kernels.len());
    for (name, function, units, expected, locals, mut device) in sequences {
        for &(unit, emission) in &units {
            let stages = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                unit,
                emission,
                &target,
                Determinism::Bounded,
            )
            .unwrap_or_else(|e| panic!("{name} {}: {e:?}", unit.entry));
            assert!(!stages.is_empty());
            for stage in stages {
                validate(&stage, &target).unwrap();
                let bindings =
                    unit.resources
                        .iter()
                        .map(|slot| {
                            let data = device.get(&slot.buffer.id).cloned().unwrap_or_else(|| {
                                vec![0; slot.version.element_count as usize * 4]
                            });
                            (format!("b{}", slot.binding.binding), data)
                        })
                        .collect();
                let actual = run_clif(&stage, bindings);
                for slot in &unit.resources {
                    if slot.access != AccessMode::Read {
                        device.insert(
                            slot.buffer.id,
                            actual[&format!("b{}", slot.binding.binding)].clone(),
                        );
                    }
                }
            }
        }
        let results = if expected.len() == 1 {
            let (unit, emission) = units.last().unwrap();
            vec![bound_buffer(unit, emission.signature.output.binding)]
        } else {
            let split = radix_kir_lower::kernel_decomposition::decompose_kernel_function_split(
                function,
                validated.validation(),
                radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT,
                true,
                true,
            )
            .unwrap();
            split
                .return_tuple_fields(function)
                .unwrap()
                .iter()
                .map(|local| locals[local])
                .collect()
        };
        assert_eq!(results.len(), expected.len());
        for (id, want) in results.iter().zip(expected) {
            let got: Vec<_> = device[id]
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            close(&got, want, name);
        }
    }
}

fn reflected_locals(
    validated: &ValidatedMir<'_>,
    unit: &KernelUnit,
    emission: &KernelEmission,
) -> Vec<Option<MirLocalId>> {
    let base = validated.validation();
    let restored = emission
        .types
        .clone()
        .map(TypeTable::from_snapshot)
        .transpose()
        .unwrap();
    let scoped = restored.as_ref().map(|types| base.with_types(types));
    let reflection = MirKernelReflection::for_device_unit(
        unit.entry.clone(),
        &emission.function,
        &emission.signature,
        scoped.as_ref().unwrap_or(base),
        unit.launch.workgroup,
    )
    .unwrap();
    let mut storage: Vec<_> = reflection
        .resources
        .iter()
        .filter(|r| r.kind == MirKernelResourceKind::StorageBuffer)
        .collect();
    storage.sort_by_key(|r| r.binding);
    let signature: Vec<_> = emission
        .signature
        .resources_by_binding()
        .filter(|r| r.kind == MirKernelResourceKind::StorageBuffer)
        .collect();
    assert_eq!(storage.len(), signature.len());
    assert_eq!(storage.len(), unit.resources.len());
    for (i, resource) in storage.iter().enumerate() {
        assert_eq!(resource.access, unit.resources[i].access);
        assert_eq!(resource.binding, signature[i].binding);
        assert_eq!(resource.source_local, signature[i].source_local);
        assert_eq!(resource.binding, unit.resources[i].binding.binding);
    }
    storage.iter().map(|r| r.source_local).collect()
}
