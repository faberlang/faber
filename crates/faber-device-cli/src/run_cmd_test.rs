use super::*;

#[test]
fn env_cluster_rejects_cpu_device_without_cluster_device_as_mismatch() {
    let diagnostic = validate_env_cluster_device(package::DeviceChoice::Cpu, None)
        .expect_err("`--device cpu --cluster env` must fail closed as a device mismatch");
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "E_CLUSTER_DEVICE_MISMATCH"),
        "expected E_CLUSTER_DEVICE_MISMATCH, got: {diagnostic:?}"
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == exit_status::DEVICE_ARG && arg.value == "cpu"),
        "expected device=cpu arg, got: {diagnostic:?}"
    );
    assert!(
        diagnostic.message.contains("`cuda/metal`"),
        "expected `cuda/metal` class in message, got: {}",
        diagnostic.message
    );
    assert_eq!(
        exit_status::status_for_run_diagnostic(&diagnostic),
        exit_status::USAGE
    );

    let explicit_cpu = validate_env_cluster_device(package::DeviceChoice::Cpu, Some(" CPU "))
        .expect_err("`--device cpu --cluster env --cluster-device cpu` must fail as mismatch");
    assert!(
        explicit_cpu
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "E_CLUSTER_DEVICE_MISMATCH"),
        "expected E_CLUSTER_DEVICE_MISMATCH, got: {explicit_cpu:?}"
    );
    assert!(
        explicit_cpu.message.contains("`cuda/metal`"),
        "expected `cuda/metal` class in message, got: {}",
        explicit_cpu.message
    );
}

#[test]
fn env_cluster_preserves_specific_backend_mismatch_and_allows_matching_gpu() {
    let cuda_diag = validate_env_cluster_device(package::DeviceChoice::Cpu, Some("cuda"))
        .expect_err("cpu against cuda cluster must fail");
    assert!(
        cuda_diag.message.contains("`cuda`"),
        "expected `cuda` class in message, got: {}",
        cuda_diag.message
    );
    let metal_diag = validate_env_cluster_device(package::DeviceChoice::Cpu, Some("metal"))
        .expect_err("cpu against metal cluster must fail");
    assert!(
        metal_diag.message.contains("`metal`"),
        "expected `metal` class in message, got: {}",
        metal_diag.message
    );
    assert!(
        validate_env_cluster_device(package::DeviceChoice::Cpu, Some("bogus")).is_ok(),
        "unknown `--cluster-device` must fall through to env validation"
    );
    assert!(validate_env_cluster_device(package::DeviceChoice::Cuda, None).is_ok());
    assert!(validate_env_cluster_device(package::DeviceChoice::Metal, Some("metal")).is_ok());
}
