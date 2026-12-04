//! In-memory MIR carrier and validation-metadata coverage.

use super::*;
use radix_mir::{MirClosureEnvironmentId, MirFunctionId, MirLocalId};
use radix_types::TypeId;

#[test]
fn validation_metadata_survives_apply_then_snapshot() {
    let (struct_def, enum_def, variant_def, other) = (DefId(1), DefId(2), DefId(3), DefId(4));
    let (field_a, field_b) = (Symbol(10), Symbol(11));
    let ty = MirType::semantic(TypeId(0));
    let environment = MirClosureEnvironment {
        id: MirClosureEnvironmentId(7),
        function: MirFunctionId(0),
        value_ty: ty,
        environment_local: MirLocalId(0),
        captures: Vec::new(),
    };
    let mut metadata = FmirValidationMetadata::default();
    metadata
        .struct_fields
        .insert(struct_def, HashMap::from([(field_a, ty)]));
    metadata
        .struct_field_order
        .insert(struct_def, vec![field_a, field_b]);
    metadata
        .variant_field_order
        .insert(variant_def, vec![field_b]);
    metadata
        .display_names
        .insert(struct_def, "Point".to_owned());
    metadata
        .struct_type_params
        .insert(struct_def, vec![field_a]);
    metadata
        .struct_contracts
        .insert(struct_def, HashSet::from([other]));
    metadata.enum_type_params.insert(enum_def, vec![field_b]);
    metadata
        .optional_struct_fields
        .insert(struct_def, HashSet::from([field_a]));
    metadata
        .nullable_struct_fields
        .insert(struct_def, HashSet::from([field_b]));
    metadata
        .mutable_struct_fields
        .insert(struct_def, HashSet::from([field_a]));
    metadata.opaque_structs.insert(other);
    metadata
        .json_struct_field_keys
        .insert(struct_def, HashMap::from([(field_a, "a-key".to_owned())]));
    metadata.variant_parents.insert(variant_def, enum_def);
    metadata.enum_variants.insert(enum_def, vec![variant_def]);
    metadata.variant_positions.insert(variant_def, 2);
    metadata
        .variant_fields
        .insert(variant_def, HashMap::from([(field_b, ty)]));
    metadata.closure_environments = vec![environment.clone()];
    metadata.ad_routes.insert("/x".to_owned(), struct_def);

    let types = radix_types::TypeTable::new();
    let mut context = radix_mir::MirValidationContext::new(&types);
    apply_validation_metadata(&mut context, &metadata);
    assert_eq!(
        context.display_names.get(&struct_def).map(String::as_str),
        Some("Point")
    );
    assert_eq!(context.variant_positions.get(&variant_def), Some(&2));

    let back = snapshot_validation_metadata(&context);
    assert_eq!(back.struct_fields, metadata.struct_fields);
    assert_eq!(back.struct_field_order, metadata.struct_field_order);
    assert_eq!(back.variant_field_order, metadata.variant_field_order);
    assert_eq!(back.display_names, metadata.display_names);
    assert_eq!(back.struct_type_params, metadata.struct_type_params);
    assert_eq!(back.struct_contracts, metadata.struct_contracts);
    assert_eq!(back.enum_type_params, metadata.enum_type_params);
    assert_eq!(back.optional_struct_fields, metadata.optional_struct_fields);
    assert_eq!(back.nullable_struct_fields, metadata.nullable_struct_fields);
    assert_eq!(back.mutable_struct_fields, metadata.mutable_struct_fields);
    assert_eq!(back.opaque_structs, metadata.opaque_structs);
    assert_eq!(back.json_struct_field_keys, metadata.json_struct_field_keys);
    assert_eq!(back.variant_parents, metadata.variant_parents);
    assert_eq!(back.enum_variants, metadata.enum_variants);
    assert_eq!(back.variant_positions, metadata.variant_positions);
    assert_eq!(back.variant_fields, metadata.variant_fields);
    assert_eq!(back.closure_environments, vec![environment]);
    assert_eq!(back.ad_routes, metadata.ad_routes);
}

#[test]
fn validation_metadata_preserves_canonical_language_definitions() {
    let types = radix_types::TypeTable::new();
    let mut source = radix_mir::MirValidationContext::new(&types);
    source.sermo_def = Some(DefId(20));
    source.meus_def = Some(DefId(21));
    source.tuus_def = Some(DefId(22));

    let metadata = snapshot_validation_metadata(&source);
    let mut reconstructed = radix_mir::MirValidationContext::new(&types);
    apply_validation_metadata(&mut reconstructed, &metadata);

    assert_eq!(reconstructed.sermo_def, source.sermo_def);
    assert_eq!(reconstructed.meus_def, source.meus_def);
    assert_eq!(reconstructed.tuus_def, source.tuus_def);
}

#[test]
fn source_fmir_profiles_preserve_scope_markers_and_variant_provenance() {
    use radix_mir::{MirEligibilityScopeOp, MirFunctionOrigin, MirIntrinsic, MirStatementKind};
    use radix_types::DeviceMode;
    let directory = crate::test_support::test_temp_dir("fmir-compilation-profile");
    let entry = directory.join("main.fab");
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++
fn calc(f32 value) → f32 { return value * 2.0 }
main {
    do eligible { print calc(3.0) }
}
"#,
    )
    .expect("write source");
    let seams = crate::test_support::test_mir_seams();
    for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
        let config = radix_module::driver::Config::default().with_device_mode(mode);
        crate::mir::driver::with_prepared_package_mir(
            &config,
            &entry,
            &[],
            &seams,
            |prepared, lowered| {
                let image = fmir_package_image_from_lowered(
                    prepared,
                    lowered,
                    entry.clone(),
                    FmirPackageImageFormat::Source,
                    &seams,
                )?;
                {
                    assert_eq!(image.device_mode, mode);
                    assert_eq!(
                        image.device_function_metadata,
                        retained_device_function_metadata(lowered)
                    );
                    assert_eq!(image.program, *lowered.validated.program());
                    let markers: Vec<_> = image
                        .program
                        .functions
                        .iter()
                        .flat_map(|function| &function.blocks)
                        .flat_map(|block| &block.statements)
                        .filter_map(|statement| match &statement.kind {
                            MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                                MirIntrinsic::EligibilityScope(op) => Some(op),
                                _ => None,
                            },
                            _ => None,
                        })
                        .collect();
                    assert_eq!(
                        markers,
                        vec![MirEligibilityScopeOp::Enter, MirEligibilityScopeOp::Exit]
                    );
                    let inferred: Vec<_> = image
                        .device_function_metadata
                        .iter()
                        .filter(|(_, row)| {
                            matches!(
                                row.origin,
                                MirFunctionOrigin::InferredKernelEntry
                                    | MirFunctionOrigin::InferredKernelHelper
                            )
                        })
                        .collect();
                    // Verified local ordinary helpers are admitted as device variants in every
                    // mode: explicit names the authored device functions, eligible additionally
                    // records the admission policy in the artifact identity. Both profiles
                    // therefore carry source-less inferred variants beside their sourced
                    // parents.
                    assert!(!inferred.is_empty());
                    for &(id, row) in &inferred {
                        let variant = image
                            .program
                            .functions
                            .iter()
                            .find(|function| function.id == *id)
                            .expect("variant");
                        let parent = image
                            .program
                            .functions
                            .iter()
                            .find(|function| function.id == row.identity.parent)
                            .expect("parent");
                        assert_ne!(variant.id, parent.id);
                        assert!(variant.source.is_none());
                        assert!(parent.source.is_some());
                    }
                }
                Ok(())
            },
        )
        .unwrap_or_else(|errors| panic!("{mode:?}: {errors:?}"));
    }
}

#[test]
fn source_fmir_prunes_composed_write_capable_helper_provenance() {
    use radix_mir::MirFunctionOrigin;
    use radix_mir::device::MirDeviceRole;
    let directory = crate::test_support::test_temp_dir("fmir-tensor-helper-provenance");
    let entry = directory.join("main.fab");
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++
fn tensor_copy(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let cell { out[i] ← cell * 2.0 }
}
@ kernel
@ public
fn device(tf32[4] a, mut tf32[4] out) → void { tensor_copy(a, mut out) }
main {}
"#,
    )
    .expect("write source");
    let seams = crate::test_support::test_mir_seams();
    let config =
        radix_module::driver::Config::default().with_device_mode(radix_types::DeviceMode::Eligible);
    crate::mir::driver::with_prepared_package_mir(
        &config,
        &entry,
        &[],
        &seams,
        |prepared, lowered| {
            assert!(
                lowered
                    .device_function_metadata
                    .values()
                    .any(|row| row.origin == MirFunctionOrigin::InferredKernelHelper
                        && row.role == MirDeviceRole::Kernel)
            );
            let image = fmir_package_image_from_lowered(
                prepared,
                lowered,
                entry.clone(),
                FmirPackageImageFormat::Source,
                &seams,
            )?;
            assert_eq!(
                image.device_function_metadata,
                retained_device_function_metadata(lowered)
            );
            assert_eq!(image.program, *lowered.validated.program());
            Ok(())
        },
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"));
}

#[test]
fn in_memory_carrier_assembles_device_section_and_source_hashes() {
    fn device(
        _: &PreparedPackageMir<'_>,
        _: &LoweredMirUnit<'_>,
        _: &std::path::Path,
    ) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
        Ok(Some(radix_mir_fmir::FmirDeviceSection {
            device_program: radix_mir_fmir::FmirDeviceProgramSection {
                v: 1,
                program: radix_mir_fmir::WireDeviceProgram::default(),
                kir: Vec::new(),
            },
            executor_plan: None,
            selection: radix_mir_fmir::FmirDeviceSelection::Metal,
            artifacts: radix_mir_fmir::FmirDeviceArtifactsSection::default(),
            declared_inputs: Vec::new(),
            distributed: None,
            session: None,
        }))
    }
    let directory = crate::test_support::test_temp_dir("in-memory-device-section");
    let entry = directory.join("main.fab");
    let source = "main {}\n";
    std::fs::write(&entry, source).expect("write source");
    let mut seams = crate::test_support::test_mir_seams();
    seams.device_section_builder = device;
    crate::mir::driver::with_prepared_package_mir(
        &radix_module::driver::Config::default(),
        &entry,
        &[],
        &seams,
        |prepared, lowered| {
            let image = fmir_package_image_from_lowered(
                prepared,
                lowered,
                entry.clone(),
                FmirPackageImageFormat::Source,
                &seams,
            )?;
            assert_eq!(
                image.device.as_ref().unwrap().selection,
                radix_mir_fmir::FmirDeviceSelection::Metal
            );
            assert_eq!(image.source_hashes, vec![fnv64_hex(source.as_bytes())]);
            assert_eq!(image.program, *lowered.validated.program());
            Ok(())
        },
    )
    .expect("assemble device payload from lowered package");
}
