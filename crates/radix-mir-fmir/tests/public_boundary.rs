#![cfg(not(feature = "kir"))]

use radix_mir_fmir::schema::{WIRE_DEVICE_PROGRAM_VERSION, WireKirClasses, WireKirKernel};
use radix_mir_fmir::{
    FmirDeviceArtifactsSection, FmirDeviceProgramSection, FmirDeviceSection, FmirDeviceSelection,
    FmirImageError, WireDeviceProgram, admit_device_section_with_compat,
    default_compatibility_table,
};

fn section() -> FmirDeviceSection {
    FmirDeviceSection {
        device_program: FmirDeviceProgramSection {
            v: 22,
            program: WireDeviceProgram::default(),
            kir: vec![],
        },
        executor_plan: None,
        selection: FmirDeviceSelection::Auto,
        artifacts: FmirDeviceArtifactsSection::default(),
        declared_inputs: vec![],
        distributed: None,
        session: None,
    }
}

#[test]
fn public_wire_22_admits_and_newer_version_fails_closed() {
    let mut image = section();
    assert_eq!(WIRE_DEVICE_PROGRAM_VERSION, 22);
    admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap();
    image.device_program.v = 23;
    assert!(matches!(
        admit_device_section_with_compat(&image, &default_compatibility_table()),
        Err(FmirImageError::DeviceProgramVersionMismatch { .. })
    ));
}

#[test]
fn public_boundary_refuses_kir_records() {
    let mut image = section();
    image.device_program.kir.push(WireKirKernel {
        entry: "kernel".into(),
        function: 0,
        targets: vec![WireKirClasses {
            classes: vec![serde_json::json!({})],
        }],
    });
    let error =
        admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap_err();
    assert!(
        matches!(error, FmirImageError::WireProgramInvalid { detail } if detail == "KIR class admission is unavailable")
    );
}

#[test]
fn public_boundary_admits_empty_device_and_refuses_distributed_plan() {
    use radix_mir_fmir::schema::{
        FmirDistributedExecutionSection, WIRE_DISTRIBUTED_SECTION_VERSION, WireDeclaredPlacement,
        WireDistributedExecutionGraph, WireDistributedExecutionPlan, WireExecutionCommitBoundary,
    };
    let mut image = section();
    admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap();
    image.distributed = Some(FmirDistributedExecutionSection {
        v: WIRE_DISTRIBUTED_SECTION_VERSION,
        logical_plan: WireDistributedExecutionPlan {
            declared_placement: WireDeclaredPlacement::default(),
            partitions: vec![],
            graph: WireDistributedExecutionGraph {
                operations: vec![],
                commit_boundary: WireExecutionCommitBoundary::default(),
            },
            version: 1,
        },
        declared_placement: vec![],
        logical_distributed_plan_hash: format!("sha256:{}", "0".repeat(64)),
    });
    image.distributed.as_mut().unwrap().v = 0;
    let error =
        admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap_err();
    assert!(matches!(
        error,
        FmirImageError::DistributedSectionVersionMismatch { actual: 0, .. }
    ));
    image.distributed.as_mut().unwrap().v = WIRE_DISTRIBUTED_SECTION_VERSION;
    image
        .distributed
        .as_mut()
        .unwrap()
        .logical_distributed_plan_hash = "bad".into();
    let error =
        admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap_err();
    assert!(
        matches!(error, FmirImageError::DistributedSectionInvalid { detail } if detail.contains("hash without"))
    );
    image
        .distributed
        .as_mut()
        .unwrap()
        .logical_distributed_plan_hash = format!("sha256:{}", "0".repeat(64));
    let error =
        admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap_err();
    assert!(
        matches!(error, FmirImageError::DistributedSectionInvalid { detail } if detail == "distributed plan admission is unavailable")
    );
}

#[test]
fn public_boundary_host_images_round_trip_in_both_codecs() {
    use radix_mir_fmir::{
        FMIR_TARGET_NAME, FMIR_TEXT_TARGET_NAME, FmirBinaryImageFile, FmirTextImageFile,
        FmirTextProgramSection, FmirTextRuntimeSection, FmirTextSourcesSection,
        FmirTextToolchainSection, FmirTextTypesSection, PACKAGE_MIR_ARTIFACT_VERSION,
        decode_binary_image, decode_text_image, encode_binary_image, encode_text_image,
    };
    let toolchain = FmirTextToolchainSection {
        device_mode: radix_types::DeviceMode::Explicit,
        faber_cli_version: "test".into(),
    };
    let mut text = FmirTextImageFile {
        version: PACKAGE_MIR_ARTIFACT_VERSION,
        target: FMIR_TEXT_TARGET_NAME.into(),
        package_root: ".".into(),
        entry: "main.fab".into(),
        entry_function: "entry".into(),
        toolchain: toolchain.clone(),
        runtime: FmirTextRuntimeSection {
            requirement: vec![],
        },
        sources: FmirTextSourcesSection { source: vec![] },
        cli: None,
        exit_code: None,
        types: FmirTextTypesSection {
            table: radix_types::TypeTable::new().snapshot(),
        },
        interner: vec![],
        device_function_metadata: vec![],
        program: FmirTextProgramSection { json: "{}".into() },
        device: Some(section()),
    };
    let decoded = decode_text_image(&encode_text_image(&text).unwrap(), "test").unwrap();
    assert_eq!(decoded.entry_function, "entry");
    text.device
        .as_mut()
        .unwrap()
        .device_program
        .kir
        .push(WireKirKernel {
            entry: "kernel".into(),
            function: 0,
            targets: vec![],
        });
    let error = decode_text_image(&encode_text_image(&text).unwrap(), "test").unwrap_err();
    assert!(
        matches!(error, FmirImageError::WireProgramInvalid { detail } if detail == "KIR class admission is unavailable")
    );
    let mut binary = FmirBinaryImageFile {
        version: PACKAGE_MIR_ARTIFACT_VERSION,
        target: FMIR_TARGET_NAME.into(),
        package_root: text.package_root,
        entry: text.entry,
        entry_function: text.entry_function,
        toolchain,
        runtime: text.runtime,
        sources: text.sources,
        cli: None,
        exit_code: None,
        types: text.types,
        interner: vec![],
        device_function_metadata: vec![],
        program: radix_mir::MirProgram::new(),
        device: Some(section()),
    };
    let decoded = decode_binary_image(&encode_binary_image(&binary).unwrap(), "test").unwrap();
    assert_eq!(decoded.entry_function, "entry");
    binary
        .device
        .as_mut()
        .unwrap()
        .device_program
        .kir
        .push(WireKirKernel {
            entry: "kernel".into(),
            function: 0,
            targets: vec![],
        });
    let error = decode_binary_image(&encode_binary_image(&binary).unwrap(), "test").unwrap_err();
    assert!(
        matches!(error, FmirImageError::WireProgramInvalid { detail } if detail == "KIR class admission is unavailable")
    );
}

#[test]
fn public_boundary_keeps_scatter_fact_validation() {
    use radix_mir_fmir::schema::{
        WireCollectionKernelPlan, WireDispatchSize, WireKernelLaunchPlan, WireKernelUnit,
        WireScatterAddFacts, WireScatterExtent, WireWorkgroupCount, WireWorkgroupSize,
    };
    let mut image = section();
    image.device_program.program.kernels.push(WireKernelUnit {
        function: 0,
        entry: "scatter".into(),
        plan: WireCollectionKernelPlan::ScatterAdd(WireScatterAddFacts {
            id_count: WireScatterExtent::Literal(1),
            update_rows: WireScatterExtent::Literal(2),
            update_cols: WireScatterExtent::Literal(1),
            result_rows: WireScatterExtent::Literal(1),
            result_cols: WireScatterExtent::Literal(1),
            ids_layout: radix_mir::MirScalarLayout::U32,
            element_layout: radix_mir::MirScalarLayout::F32,
        }),
        resources: vec![],
        launch: WireKernelLaunchPlan {
            workgroup: WireWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: WireDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: WireWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    });
    let error =
        admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap_err();
    assert!(
        matches!(error, FmirImageError::WireProgramInvalid { detail } if detail.contains("scatter-add paired extents differ"))
    );
    let WireCollectionKernelPlan::ScatterAdd(facts) =
        &mut image.device_program.program.kernels[0].plan
    else {
        unreachable!()
    };
    facts.update_rows = WireScatterExtent::Literal(1);
    facts.result_rows = WireScatterExtent::Literal(0);
    let error =
        admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap_err();
    assert!(
        matches!(error, FmirImageError::WireProgramInvalid { detail } if detail.contains("scatter-add result extents must be positive"))
    );
}
