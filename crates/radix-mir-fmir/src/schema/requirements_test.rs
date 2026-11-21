use super::*;

#[test]
fn concrete_cuda_targets_are_admitted_without_relabeling() {
    let table = default_compatibility_table();
    for row in cuda_ptx_compatibility_rows() {
        let target = DeviceTargetId {
            id: row.target.to_owned(),
            required_features: vec![row.target.to_owned()],
        };
        validate_compiled_in_target_in(&FmirDeviceBackend::Cuda, &target, &table).unwrap();
        validate_target_features_in(&target, &table).unwrap();
        validate_artifact_combination(
            &FmirDeviceBackend::Cuda,
            &DeviceArtifactFormat::Ptx,
            MaterializationStage::CompilerInput,
            &target,
            &table,
        )
        .unwrap();
    }
    let unknown = DeviceTargetId {
        id: "sm_999".to_owned(),
        required_features: vec![],
    };
    assert!(matches!(
        validate_compiled_in_target_in(&FmirDeviceBackend::Cuda, &unknown, &table),
        Err(FmirImageError::TargetIdMismatch { .. })
    ));
}
