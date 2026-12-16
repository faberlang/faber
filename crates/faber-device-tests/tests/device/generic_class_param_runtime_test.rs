//! End-to-end device coverage for the generic class kernel corpus case.

#[cfg(target_os = "macos")]
use super::lane_copy_hw_test::run_on_metal;
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection as RegistrySelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;

const CASE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/behavior/kernel-launch/a-size-generic-class-kernel-parameter-runs-two-sizes/main.fab"
));

const VECTOR_CASE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/behavior/kernel-launch/a-size-generic-class-vector-field-runs-two-sizes/main.fab"
));

fn package(case: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("create package");
    std::fs::create_dir(root.path().join("src")).unwrap();
    std::fs::write(root.path().join("faber.toml"),
        "[package]\nname = \"generic-class-param\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n").unwrap();
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    std::fs::write(root.path().join("src/main.fab"), source).unwrap();
    root
}

fn assert_output(lines: &[String], case: &str) {
    let values: Vec<f32> = lines
        .iter()
        .map(|line| line.trim().parse().unwrap())
        .collect();
    let expected: Vec<f32> = case
        .split_once("+++ text stdout\n")
        .unwrap()
        .1
        .lines()
        .map(|line| line.trim().parse().unwrap())
        .collect();
    assert_eq!(values, expected);
}

#[test]
fn generic_class_param_runtime_cpu() {
    for case in [CASE, VECTOR_CASE] {
        let package = package(case);
        let mut req = request(package.path(), ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(9);
        let stdout = run_package(req)
            .into_stdout_or_err()
            .unwrap_or_else(|failure| panic!("CPU device: {failure}"));
        assert_output(&stdout, case);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn generic_class_param_runtime_metal() {
    for case in [CASE, VECTOR_CASE] {
        let package = package(case);
        let Some((lines, stats)) = run_on_metal(package.path(), &[]) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        assert_output(&lines, case);
        assert!(
            stats.gpu_launch_count >= if case == CASE { 3 } else { 2 },
            "expected launches: {stats:?}"
        );
    }
}

#[test]
fn generic_class_param_runtime_fake_cuda() {
    for case in [CASE, VECTOR_CASE] {
        let package = package(case);
        // The fake driver validates PTX launch arguments but does not compute results.
        let run = run_package(request(package.path(), ClifTestTarget::FakeCuda, &[]));
        assert_eq!(
            run.exit_status, 0,
            "fake CUDA device failed: {}",
            run.stderr
        );
    }
}

#[test]
fn generic_class_param_runtime_cuda() {
    for case in [CASE, VECTOR_CASE] {
        let mut registry = system_device_registry();
        let available = DeviceSession::open(
            &mut registry,
            RegistrySelection::from_spelling("cuda").unwrap(),
            MemoryBudget::new(1 << 30),
        )
        .is_ok();
        assert!(
            available || std::env::var_os("FABER_REQUIRE_CUDA").is_none(),
            "FABER_REQUIRE_CUDA is set but no cuda device was enumerated"
        );
        if !available {
            eprintln!("no CUDA device: skipped");
            return;
        }
        let package = package(case);
        let stdout = run_package(request(package.path(), ClifTestTarget::Cuda, &[]))
            .into_stdout_or_err()
            .unwrap_or_else(|failure| panic!("CUDA device: {failure}"));
        assert_output(&stdout, case);
    }
}
