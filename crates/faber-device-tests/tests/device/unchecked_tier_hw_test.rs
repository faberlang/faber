//! Physical-device coverage for the `unsafe` kernel index-check opt-out.
//!
//! The fixture deliberately indexes one element past a four-element buffer.
//! Device output is unspecified, so the unsafe run is checked only for absence
//! of `E_DEVICE_KERNEL_FAULT`; the default-tier device run and CPU/reference
//! run must still reject it. This test compiles on every device-runtime host
//! and skips unavailable devices individually (except that `FABER_REQUIRE_CUDA`
//! makes a missing CUDA device fail).

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/unchecked-index")
}

fn have_device(device: &str) -> bool {
    let mut registry = system_device_registry();
    let opened = DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling(device).expect("device spelling"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok();
    if device == "cuda" {
        assert!(
            opened || std::env::var_os("FABER_REQUIRE_CUDA").is_none(),
            "FABER_REQUIRE_CUDA is set but no CUDA device was enumerated"
        );
    }
    opened
}

fn run(device: &str, safe: bool) -> Result<(), String> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        "cuda" => ClifTestTarget::Cuda,
        other => panic!("unexpected device spelling {other}"),
    };
    let mut req = request(&package(), target, &["4", "1"]);
    req.safe_kernels = safe;
    run_package(req).into_stdout_or_err().map(|_| ())
}

#[test]
fn unsafe_index_is_omitted_on_gpu_but_not_for_default_or_cpu() {
    for device in ["metal", "cuda"] {
        if !have_device(device) {
            eprintln!("no {device} device: skipped");
            continue;
        }
        run(device, false).unwrap_or_else(|error| {
            panic!("unsafe index kernel must not report a device fault on {device}: {error}")
        });
        let safe_error = run(device, true).expect_err("--safe restores the default bounds check");
        assert!(
            safe_error.contains("E_DEVICE_KERNEL_FAULT"),
            "default-tier device run must report its bounds fault: {safe_error}"
        );
    }
    assert!(
        run("cpu", false).is_err(),
        "CPU/reference keeps bounds checks"
    );
}
