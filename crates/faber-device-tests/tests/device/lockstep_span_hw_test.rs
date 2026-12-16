//! End-to-end lockstep lane results and Metal split dispatch.
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::Path;

#[test]
fn aligned_lanes_match_on_cpu_and_spanned_metal() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/device-programs/lockstep-spanned-lanes/main.fab");
    let mut cpu_req = request(&package, ClifTestTarget::Cpu, &[]);
    cpu_req.cpu_workers = Some(4);
    cpu_req.partitions = Some(4);
    let cpu = run_package(cpu_req);
    assert_eq!(cpu.exit_status, 0, "CPU execution failed: {}", cpu.stderr);
    assert!(
        cpu.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `cpu`")),
        "{:?}",
        cpu.receipt
    );
    #[cfg(target_os = "macos")]
    {
        let Some(info) = faber_device_runtime::radix_device_metal::system_devices()
            .into_iter()
            .next()
        else {
            eprintln!("no Metal device: skipped Metal routes");
            return;
        };
        if faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id)
            .is_err()
        {
            eprintln!("Metal device unavailable: skipped Metal routes");
            return;
        }
        for partitions in [1_u32, 4] {
            let mut metal_req = request(&package, ClifTestTarget::MetalSpan, &[]);
            metal_req.cpu_workers = Some(4);
            metal_req.partitions = Some(partitions);
            let run = run_package(metal_req);
            assert_eq!(
                run.exit_status, 0,
                "Metal/{partitions} failed: {}",
                run.stderr
            );
            assert!(
                run.receipt
                    .as_deref()
                    .is_some_and(|r| r.starts_with("device: selected backend `metal`")),
                "{:?}",
                run.receipt
            );
            let receipt = run
                .runtime_receipt
                .expect("Metal run should emit a runtime receipt");
            assert_eq!(receipt.cpu_launch_count, 0);
            assert!(receipt.gpu_launch_count >= 2);
            assert_eq!(receipt.kir_not_yet_count, 0, "{receipt:?}");
            assert_eq!(
                receipt
                    .kir_launches
                    .iter()
                    .map(|(_, _, _, calls)| *calls)
                    .sum::<u64>(),
                2
            );
            if partitions == 4 {
                let span = receipt.span.as_ref().expect("span counters");
                assert_eq!(span.partitions, 4, "{span:?}");
                assert_eq!(span.split_launches, 2, "{span:?}");
                assert_eq!(span.first_launches, 0, "{span:?}");
            }
        }
    }
}
