//! Black-box source execution of runtime-shaped recipes against the sequential device oracle.
//!
//! Run with `cargo test -p faber --test integration runtime_rowops_source:: -- --nocapture` on
//! each GPU host. Hardware absence is a named skip, never an execution proof.
//! Explicit device selection fails closed rather than falling back to the oracle.

#![cfg(all(feature = "device-runtime", feature = "run"))]

use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const SHAPES: [(usize, usize); 6] = [(3, 7), (2, 960), (2, 2560), (1, 49152), (5, 7), (3, 2049)];
const METHODS: [&str; 3] = ["softmax", "rms_norm", "layer_norm"];
const FORMS: [&str; 2] = ["return", "assign"];
const SOURCE: &str = include_str!("fixtures/runtime_rowops.fab");
const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-4;
const DEVICE_STATS_MARKER: &str = "device: dispatched (measured)";

#[derive(Debug)]
struct Observation {
    method: &'static str,
    form: &'static str,
    rows: usize,
    width: usize,
    elements: Vec<f64>,
}

fn write_package(directory: &Path) {
    fs::write(directory.join("main.fab"), SOURCE).expect("write source fixture");
    fs::write(
        directory.join("faber.toml"),
        r#"[package]
name = "runtime-rowops-source"
version = "0.1.0"
edition = "balbus"

[paths]
source = "."
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write package manifest");
}

fn run(package: &Path, device: &str, directory: &Path) -> String {
    let stdout_path = directory.join(format!("{device}.stdout"));
    let stderr_path = directory.join(format!("{device}.stderr"));
    // Files avoid pipe backpressure: this proof observes every output element,
    // not a checksum or a sample that could hide an incorrect row tail.
    let stats_path = directory.join(format!("{device}.json"));
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.args(["run", "--device", device]);
    // The sequential references (the CPU device and the interpreter) print only the program's
    // output; the GPU devices also write the receipt this proof checks.
    let reference_run = matches!(device, "interpreter" | "cpu");
    if !reference_run {
        command.arg("--stats-file").arg(&stats_path);
    }
    let mut child = command
        .arg(package)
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
    let stdout = fs::read_to_string(&stdout_path).expect("read stdout");
    let stderr = fs::read_to_string(&stderr_path).expect("read stderr");
    assert!(
        status.success(),
        "{device}: faber run failed ({status}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    if reference_run {
        return stdout;
    }

    let stats: serde_json::Value =
        serde_json::from_slice(&fs::read(stats_path).expect("read device stats"))
            .expect("device stats JSON");
    // A matching stdout alone must not certify a run that did no device work.
    assert_eq!(
        stats["device"]["runtime"]["gpu_launch_count"].as_u64(),
        Some(
            u64::try_from(SHAPES.len() * METHODS.len() * FORMS.len())
                .expect("launch count fits u64")
        ),
        "{device}: each method and form must launch at every shape"
    );
    let peak = stats["device"]["runtime"]["peak_allocated_bytes"]
        .as_u64()
        .expect("device peak allocation counter");
    assert!(peak > 0, "{device}: output requires device allocation");

    // The CLI's human receipts can be routed to either stream. Require the
    // marker and matching runtime counters exactly once, while removing them
    // from the program stream if a CLI version writes them there.
    let report = format!("{stdout}\n{stderr}");
    assert_eq!(
        report.matches(DEVICE_STATS_MARKER).count(),
        1,
        "{device}: missing/duplicate device receipt\n{report}"
    );
    let peak_note = format!("device: peak allocated {peak} bytes");
    assert_eq!(
        report.matches(&peak_note).count(),
        1,
        "{device}: missing/duplicate peak receipt\n{report}"
    );
    let runtime = &stats["device"]["runtime"];
    let launch_note = format!(
        "device: launches cpu={} gpu={} total={}",
        runtime["cpu_launch_count"]
            .as_u64()
            .expect("device CPU launch counter"),
        runtime["gpu_launch_count"]
            .as_u64()
            .expect("device GPU launch counter"),
        runtime["launch_count"]
            .as_u64()
            .expect("device launch counter")
    );
    assert_eq!(
        report.matches(&launch_note).count(),
        1,
        "{device}: missing/duplicate launch receipt\n{report}"
    );
    stdout
        .lines()
        .filter(|line| *line != DEVICE_STATS_MARKER && *line != peak_note && *line != launch_note)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

fn observations(stdout: &str) -> Vec<Observation> {
    let mut lines = stdout.lines();
    let mut result = Vec::new();
    for (rows, width) in SHAPES {
        for method in METHODS {
            for form in FORMS {
                assert_eq!(lines.next(), Some(method), "{method} {form} {rows}x{width}");
                assert_eq!(lines.next(), Some(form), "form");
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
                            panic!("{method} {form} {rows}x{width}[{index}]: missing output")
                        });
                        let value: f64 = raw.parse().unwrap_or_else(|error| {
                            panic!("{method} {form} {rows}x{width}[{index}]: invalid float {raw}: {error}")
                        });
                        assert!(
                            value.is_finite(),
                            "{method} {form} {rows}x{width}[{index}]: {value}"
                        );
                        value
                    })
                    .collect();
                assert!(
                    elements
                        .windows(2)
                        .any(|pair| pair[0].to_bits() != pair[1].to_bits()),
                    "{method} {form} {rows}x{width}: the nonuniform fixture must not produce constant output"
                );
                result.push(Observation {
                    method,
                    form,
                    rows,
                    width,
                    elements,
                });
            }
        }
    }
    assert_eq!(lines.next(), None, "unexpected trailing output");
    result
}

fn matches_reference(have: f64, want: f64) -> bool {
    have.is_finite() && want.is_finite() && (have - want).abs() <= ATOL + RTOL * want.abs()
}

#[cfg(any(
    all(target_os = "macos", feature = "mir-metal"),
    feature = "kir-amdgcn"
))]
fn compare(device: &str) {
    let directory = TempDir::new("faber-runtime-rowops", device);
    write_package(&directory);
    let reference = observations(&run(&directory, "cpu", &directory));
    let actual = observations(&run(&directory, device, &directory));
    assert_eq!(actual.len(), reference.len());
    let mut worst = std::collections::BTreeMap::<(&str, &str), f64>::new();
    for (got, expected) in actual.iter().zip(&reference) {
        assert_eq!(
            (got.method, got.form, got.rows, got.width),
            (
                expected.method,
                expected.form,
                expected.rows,
                expected.width
            )
        );
        assert_eq!(got.elements.len(), expected.elements.len());
        for (index, (&have, &want)) in got.elements.iter().zip(&expected.elements).enumerate() {
            assert!(
                matches_reference(have, want),
                "{device} {} {} {}x{}[{}, {}]: got {have}, reference {want}, tolerance {}",
                got.method,
                got.form,
                got.rows,
                got.width,
                index / got.width,
                index % got.width,
                ATOL + RTOL * want.abs()
            );
            // The absolute-tolerance floor keeps the relative-error report
            // meaningful for values close to zero.
            let relative = (have - want).abs() / want.abs().max(ATOL);
            worst
                .entry((got.method, got.form))
                .and_modify(|value| *value = value.max(relative))
                .or_insert(relative);
        }
    }
    for method in METHODS {
        for form in FORMS {
            eprintln!(
                "PASS {device} {method} {form}: worst relative error {:.9e} (denominator floor {ATOL})",
                worst[&(method, form)]
            );
        }
    }
}

#[cfg(feature = "interpreter")]
#[test]
fn runtime_rowops_reference_source_covers_changing_shapes() {
    let directory = TempDir::new("faber-runtime-rowops", "interpreter");
    write_package(&directory);
    let reference = observations(&run(&directory, "interpreter", &directory));
    assert_eq!(reference.len(), SHAPES.len() * METHODS.len() * FORMS.len());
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

#[cfg(feature = "kir-amdgcn")]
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
