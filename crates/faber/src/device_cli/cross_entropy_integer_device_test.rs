//! Execute the integer cross-entropy corpus cases through the CPU device session.

use crate::device_cli::clif_device::device_test_hooks::{
    DeviceJitTestOutcome, run_clif_jit_on_device_explicit,
};
use crate::device_cli::system_registry::CpuDeviceShape;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix::program::mir::DeviceSelection;
use std::io::Write;
use std::num::NonZeroU32;
use std::path::Path;
use std::process::Command;

macro_rules! fixture {
    ($name:literal) => {
        include_str!(concat!(
            "../../../../corpus/behavior/cross-entropy-int/",
            $name,
            "/main.fab"
        ))
    };
}

/// Drive the same CPU device dispatcher as the CLIF JIT, including resource transfers,
/// scalar result collection, companion calls and the outward runtime diagnostic.
#[test]
fn integer_cross_entropy_corpus_executes_on_cpu() {
    const CHILD: &str = "FABER_INTEGER_CROSS_ENTROPY_CASE";
    const START: &str = "integer cross-entropy entry\n";
    const ZERO_WEIGHT: &str = "integer cross-entropy has zero total weight";
    let cases = [
        ("en-integer-ids", fixture!("en-integer-ids"), None),
        ("en-weighted-ids", fixture!("en-weighted-ids"), None),
        ("la-integer-ids", fixture!("la-integer-ids"), None),
        ("la-weighted-ids", fixture!("la-weighted-ids"), None),
        ("empty-batch", fixture!("empty-batch"), Some(ZERO_WEIGHT)),
        (
            "empty-batch-vjp",
            fixture!("empty-batch-vjp"),
            Some(ZERO_WEIGHT),
        ),
        (
            "zero-classes-active-id",
            fixture!("zero-classes-active-id"),
            Some("index out of range"),
        ),
        (
            "zero-classes-zero-weights",
            fixture!("zero-classes-zero-weights"),
            Some(ZERO_WEIGHT),
        ),
        (
            "zero-denominator",
            fixture!("zero-denominator"),
            Some(ZERO_WEIGHT),
        ),
        (
            "large-active-id",
            fixture!("large-active-id"),
            Some("index out of range"),
        ),
        (
            "negative-active-id",
            fixture!("negative-active-id"),
            Some("index out of range"),
        ),
        (
            "negative-weight",
            fixture!("negative-weight"),
            Some("checked arithmetic failed"),
        ),
        (
            "nonfinite-weight",
            fixture!("nonfinite-weight"),
            Some("checked arithmetic failed"),
        ),
        (
            "overflowing-weight-total",
            fixture!("overflowing-weight-total"),
            Some("checked arithmetic failed"),
        ),
    ];
    if let Ok(child) = std::env::var(CHILD) {
        let (name, _, _) = cases.into_iter().find(|row| row.0 == child).unwrap();
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let input = manifest_dir
            .join("../../corpus/behavior/cross-entropy-int")
            .join(name)
            .join("main.fab");
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_library_home(manifest_dir.join("../../native"));
        let shape = CpuDeviceShape {
            workers: Some(NonZeroU32::MIN),
            partitions: NonZeroU32::MIN,
        };
        print!("{START}");
        let _ = std::io::stdout().flush();
        match run_clif_jit_on_device_explicit(&config, &input, &[], DeviceSelection::Cpu, shape) {
            DeviceJitTestOutcome::Ran(never) => match never {},
            DeviceJitTestOutcome::KernelFree => panic!("{name}: unexpected KernelFree outcome"),
            DeviceJitTestOutcome::Diagnostics(diagnostics) => {
                panic!("{name}: {diagnostics:?}");
            }
        }
    }
    for (name, case, fault) in cases {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "integer_cross_entropy_corpus_executes_on_cpu",
                "--nocapture",
            ])
            .env(CHILD, name)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let (_, stdout) = stdout
            .split_once(START)
            .unwrap_or_else(|| panic!("{name} did not enter CLIF: {stderr}"));
        if let Some(fault) = fault {
            assert!(!output.status.success(), "{name} returned normally");
            assert!(
                stderr.contains("E_DEVICE_KERNEL_FAULT") && stderr.contains(fault),
                "{name}: {stderr}"
            );
            assert!(
                stdout.is_empty(),
                "{name} printed before faulting: {stdout}"
            );
        } else {
            assert!(output.status.success(), "{name}: {stderr}");
            assert_eq!(
                stdout.trim_end_matches('\n'),
                case.split_once("+++ text stdout\n")
                    .unwrap()
                    .1
                    .trim_end_matches('\n'),
                "{name}"
            );
        }
    }
}
