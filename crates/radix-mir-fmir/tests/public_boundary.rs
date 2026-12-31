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
            ids_layout: radix_mir_core::MirScalarLayout::U32,
            element_layout: radix_mir_core::MirScalarLayout::F32,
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
    facts.ids_layout = radix_mir_core::MirScalarLayout::I32;
    let error =
        admit_device_section_with_compat(&image, &default_compatibility_table()).unwrap_err();
    assert!(
        matches!(error, FmirImageError::WireProgramInvalid { detail } if detail.contains("scatter-add has unsupported element layouts"))
    );
}
