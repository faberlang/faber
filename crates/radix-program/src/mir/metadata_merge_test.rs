use super::*;
use radix_mir::device::MirDeviceFunctionMetadata;
use radix_mir::{
    MirDeviceRole, MirFunctionOrigin, MirFunctionVisibility, MirKernelShaderStage,
    MirSyntheticFunctionIdentity,
};

fn synthetic_row(parent: u32, ordinal: u32) -> MirDeviceFunctionMetadata {
    MirDeviceFunctionMetadata {
        identity: MirSyntheticFunctionIdentity {
            parent: MirFunctionId(parent),
            ordinal,
        },
        role: MirDeviceRole::Kernel,
        shader_stage: MirKernelShaderStage::Compute,
        visibility: MirFunctionVisibility::Private,
        origin: MirFunctionOrigin::SyntheticKernelClosure,
        lane_domain_local: None,
        lane_domain_field: None,
        lane_region_mode: Default::default(),
        group_outer_axes: None,
        refused_backends: Default::default(),
        width_refusal: None,
        tier: radix_mir::device::KernelTier::Default,
        prelaunch: None,
    }
}

#[test]
fn metadata_rows_shift_keys_and_parents_with_the_program() {
    let mut incoming = MirDeviceFunctionMetadataMap::default();
    incoming.insert(MirFunctionId(1), synthetic_row(0, 2));
    let mut merged = MirDeviceFunctionMetadataMap::default();
    merge_shifted_device_function_metadata(&mut merged, &incoming, 10, Path::new("shift.fab"))
        .expect("shifted metadata merge");
    assert_eq!(merged.len(), 1);
    let row = merged.get(&MirFunctionId(11)).expect("shifted row key");
    assert_eq!(row.identity.parent, MirFunctionId(10));
    assert_eq!(row.identity.ordinal, 2);
    assert_eq!(row.origin, MirFunctionOrigin::SyntheticKernelClosure);
}

#[test]
fn zero_offset_metadata_merge_keeps_ids_verbatim() {
    let mut incoming = MirDeviceFunctionMetadataMap::default();
    incoming.insert(MirFunctionId(4), synthetic_row(3, 0));
    let mut merged = MirDeviceFunctionMetadataMap::default();
    merge_shifted_device_function_metadata(&mut merged, &incoming, 0, Path::new("same.fab"))
        .expect("verbatim metadata merge");
    assert!(merged.contains_key(&MirFunctionId(4)));
    assert_eq!(
        merged.get(&MirFunctionId(4)).expect("row").identity.parent,
        MirFunctionId(3)
    );
}

#[test]
fn overflowing_metadata_shift_fails_closed() {
    let mut incoming = MirDeviceFunctionMetadataMap::default();
    incoming.insert(MirFunctionId(u32::MAX), synthetic_row(0, 0));
    let mut merged = MirDeviceFunctionMetadataMap::default();
    let result =
        merge_shifted_device_function_metadata(&mut merged, &incoming, 1, Path::new("over.fab"));
    assert!(
        result.is_err(),
        "an unrepresentable shifted row never joins"
    );
    assert!(merged.is_empty(), "a failed merge inserts no partial rows");
}

#[test]
fn metadata_merge_axis_correspondence_rewrites_and_refuses_conflicts() {
    use radix_mir::MirTempId;
    use radix_mir_lower::lower::MirAxisPermutationTemplate;

    let site = MirAxisPermutationTemplate {
        source: DefId(7),
        destination: MirTempId(3),
        permutation: vec![1, 0],
    };
    let mut incoming = MirTensorEdgePolicyMetadata::default();
    incoming.generic_axis_permutations.push(site);
    rewrite_axis_permutation_sources(&mut incoming, &|id| {
        if id == DefId(7) { DefId(17) } else { id }
    });
    let mut merged = MirTensorEdgePolicyMetadata::default();
    merge_tensor_edge_policy_metadata(&mut merged, &incoming);
    merge_tensor_edge_policy_metadata(&mut merged, &incoming);
    assert_eq!(merged.generic_axis_permutations.len(), 1);
    assert_eq!(
        merged.axis_permutation(DefId(17), MirTempId(3)),
        Some(&[1, 0][..])
    );
    assert_eq!(merged.axis_permutation(DefId(7), MirTempId(3)), None);
    incoming.generic_axis_permutations[0].permutation = vec![0, 1];
    merge_tensor_edge_policy_metadata(&mut merged, &incoming);
    assert_eq!(merged.axis_permutation(DefId(17), MirTempId(3)), None);
}
