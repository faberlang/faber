//! Black-box source execution of runtime-shaped recipes against the sequential device oracle.
//!
//! Run with `cargo test -p faber --test runtime_rowops_source -- --nocapture` on
//! each GPU host. Hardware absence is a named skip, never an execution proof.
//! Explicit device selection fails closed rather than falling back to the oracle.

#![cfg(all(feature = "device-runtime", feature = "runner"))]

use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const SHAPES: [(usize, usize); 5] = [(3, 7), (2, 960), (2, 2560), (1, 49152), (5, 7)];
const METHODS: [&str; 3] = ["softmax", "norm_rms", "norm_layer"];
const SOURCE: &str = include_str!("fixtures/runtime_rowops.fab");
const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-4;

#[derive(Debug)]
struct Observation {
    method: &'static str,
    rows: usize,
    width: usize,
    elements: Vec<f64>,
}

fn run(source: &Path, device: &str, directory: &Path) -> String {
    let stdout_path = directory.join(format!("{device}.stdout"));
    let stderr_path = directory.join(format!("{device}.stderr"));
    // Files avoid pipe backpressure: this proof observes every output element,
    // not a checksum or a sample that could hide an incorrect row tail.
    let stats_path = directory.join(format!("{device}.json"));
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.args(["run", "--device", device]);
    if device != "reference" {
        command.arg("--stats-file").arg(&stats_path);
    }
    let mut child = command
        .arg(source)
        .args(["--", "7", "960", "2560", "49152"])
        .stdin(Stdio::null())
        .stdout(File::create(&stdout_path).expect("create stdout capture"))
        .stderr(File::create(&stderr_path).expect("create stderr capture"))
        .spawn()
        .expect("spawn faber run");
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll faber") {
            break status;
        }
        if started.elapsed() > Duration::from_secs(300) {
            child.kill().expect("stop timed-out faber");
            child.wait().expect("reap timed-out faber");
            panic!(
                "{device}: runtime row recipes exceeded 300 seconds:\n{}",
                fs::read_to_string(&stderr_path).expect("read stderr")
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(
        status.success(),
        "{device}: faber run failed ({status}):\n{}",
        fs::read_to_string(&stderr_path).expect("read stderr")
    );
    let stdout = fs::read_to_string(stdout_path).expect("read stdout");
    if device == "reference" {
        return stdout;
    }
    let stats: serde_json::Value =
        serde_json::from_slice(&fs::read(stats_path).expect("read device stats"))
            .expect("device stats JSON");
    // A matching stdout alone must not certify a run that did no device work.
    assert_eq!(
        stats["device"]["runtime"]["launch_count"].as_u64(),
        Some(u64::try_from(SHAPES.len() * METHODS.len()).expect("launch count fits u64")),
        "{device}: each method must launch at every shape"
    );
    let peak = stats["device"]["runtime"]["peak_allocated_bytes"]
        .as_u64()
        .expect("device peak allocation counter");
    assert!(peak > 0, "{device}: output requires device allocation");
    let (program, receipt) = stdout
        .rsplit_once("device: dispatched (measured)\n")
        .expect("device dispatch receipt follows program output");
    assert_eq!(receipt, format!("device: peak allocated {peak} bytes\n"));
    program.to_owned()
}

fn observations(stdout: &str) -> Vec<Observation> {
    let mut lines = stdout.lines();
    let mut result = Vec::new();
    for (rows, width) in SHAPES {
        for method in METHODS {
            assert_eq!(lines.next(), Some(method), "{method} {rows}x{width}");
            assert_eq!(
                lines
                    .next()
                    .map(|line| line.parse::<usize>().expect("integer row count")),
                Some(rows),
                "row count"
            );
            assert_eq!(
                lines
                    .next()
                    .map(|line| line.parse::<usize>().expect("integer row width")),
                Some(width),
                "row width"
            );
            let elements: Vec<f64> = (0..rows * width)
                .map(|index| {
                    let raw = lines.next().unwrap_or_else(|| {
                        panic!("{method} {rows}x{width}[{index}]: missing output")
                    });
                    let value: f64 = raw.parse().unwrap_or_else(|error| {
                        panic!("{method} {rows}x{width}[{index}]: invalid float {raw}: {error}")
                    });
                    assert!(
                        value.is_finite(),
                        "{method} {rows}x{width}[{index}]: {value}"
                    );
                    value
                })
                .collect();
            assert!(
                elements
                    .windows(2)
                    .any(|pair| pair[0].to_bits() != pair[1].to_bits()),
                "{method} {rows}x{width}: the nonuniform fixture must not produce constant output"
            );
            result.push(Observation {
                method,
                rows,
                width,
                elements,
            });
        }
    }
    assert_eq!(lines.next(), None, "unexpected trailing output");
    result
}

fn matches_reference(have: f64, want: f64) -> bool {
    have.is_finite() && want.is_finite() && (have - want).abs() <= ATOL + RTOL * want.abs()
}

#[cfg(any(all(target_os = "macos", feature = "mir-metal"), feature = "mir-llvm"))]
fn compare(device: &str) {
    let directory = TempDir::new("faber-runtime-rowops", device);
    let source = directory.join("main.fab");
    fs::write(&source, SOURCE).expect("write source fixture");
    let reference = observations(&run(&source, "reference", &directory));
    let actual = observations(&run(&source, device, &directory));
    assert_eq!(actual.len(), reference.len());
    for (got, expected) in actual.iter().zip(&reference) {
        assert_eq!(
            (got.method, got.rows, got.width),
            (expected.method, expected.rows, expected.width)
        );
        assert_eq!(got.elements.len(), expected.elements.len());
        for (index, (&have, &want)) in got.elements.iter().zip(&expected.elements).enumerate() {
            assert!(
                matches_reference(have, want),
                "{device} {} {}x{}[{}, {}]: got {have}, reference {want}, tolerance {}",
                got.method,
                got.rows,
                got.width,
                index / got.width,
                index % got.width,
                ATOL + RTOL * want.abs()
            );
        }
        eprintln!(
            "PASS {device} {} {}x{}: every element matches --device reference (atol={ATOL}, rtol={RTOL})",
            got.method, got.rows, got.width
        );
    }
}

#[test]
fn runtime_rowops_reference_source_covers_changing_shapes() {
    let directory = TempDir::new("faber-runtime-rowops", "reference");
    let source = directory.join("main.fab");
    fs::write(&source, SOURCE).expect("write source fixture");
    let reference = observations(&run(&source, "reference", &directory));
    assert_eq!(reference.len(), SHAPES.len() * METHODS.len());
    for observation in reference {
        assert_eq!(
            observation.elements.len(),
            observation.rows * observation.width
        );
        if observation.method == "softmax" {
            for row in observation.elements.chunks_exact(observation.width) {
                assert!(
                    matches_reference(row.iter().sum(), 1.0),
                    "reference softmax rows must sum to one"
                );
            }
        }
    }
}

#[test]
fn runtime_rowops_comparison_rejects_nonfinite_and_out_of_tolerance_values() {
    assert!(matches_reference(0.0, 0.0));
    assert!(matches_reference(2.0001, 2.0));
    assert!(matches_reference(-2.0001, -2.0));
    assert!(!matches_reference(0.00002, 0.0));
    assert!(!matches_reference(2.001, 2.0));
    assert!(!matches_reference(f64::NAN, 1.0));
    assert!(!matches_reference(1.0, f64::NAN));
    assert!(!matches_reference(f64::INFINITY, f64::INFINITY));
}

#[cfg(all(target_os = "macos", feature = "mir-metal"))]
#[test]
fn metal_runtime_rowops_source_matches_reference() {
    if radix_device_metal::system_devices().is_empty() {
        eprintln!("SKIP metal_runtime_rowops_source_matches_reference: no Metal device");
        return;
    }
    compare("metal");
}

#[cfg(feature = "mir-llvm")]
#[test]
fn cuda_runtime_rowops_source_matches_reference() {
    use radix_device_cuda::{CudaDriver, CudaErrorClass, SystemCudaDriver};

    match SystemCudaDriver::new().discover() {
        Ok(devices) if devices.is_empty() => {
            eprintln!("SKIP cuda_runtime_rowops_source_matches_reference: no CUDA device");
            return;
        }
        Err(error) if error.class == CudaErrorClass::Unavailable => {
            eprintln!(
                "SKIP cuda_runtime_rowops_source_matches_reference: CUDA unavailable ({error:?})"
            );
            return;
        }
        Err(error) => panic!("CUDA discovery failed: {error:?}"),
        Ok(_) => {}
    }
    compare("cuda");
}
