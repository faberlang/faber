//! Black-box source execution of a rank-3 row softmax on a physical device.
//!
//! The leading axes are batches of last-axis rows, so the kernel exercises the
//! batched `RowSoftmax` plan in the `return` and `⇇` forms. The CPU device is
//! the default reference and the interpreter (with its own row-softmax
//! implementation) an independent one when that feature is built; the Metal
//! hardware test is gated like `runtime_rowops_source` and skips without a
//! device. Run with `cargo test -p faber --features interpreter --test
//! integration runtime_rowops_rank3_source:: -- --nocapture`.

#![cfg(all(feature = "device-runtime", feature = "run"))]

use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const SHAPES: [(usize, usize, usize); 3] = [(2, 3, 5), (3, 2, 129), (1, 4, 7)];
const FORMS: [&str; 2] = ["return", "assign"];
const SOURCE: &str = include_str!("fixtures/runtime_rowops_rank3.fab");
const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-4;

#[derive(Debug)]
struct Observation {
    form: &'static str,
    batch: usize,
    rows: usize,
    width: usize,
    elements: Vec<f64>,
}

fn write_package(directory: &Path) {
    fs::write(directory.join("main.fab"), SOURCE).expect("write source fixture");
    fs::write(
        directory.join("faber.toml"),
        r#"[package]
name = "runtime-rowops-rank3-source"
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
    let stats_path = directory.join(format!("{device}.json"));
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.args(["run", "--device", device]);
    let reference_run = matches!(device, "interpreter" | "cpu");
    if !reference_run {
        command.arg("--stats-file").arg(&stats_path);
    }
    let mut child = command
        .arg(package)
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
                "{device}: rank-3 row softmax exceeded 300 seconds:\n{}",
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
        Some(u64::try_from(SHAPES.len() * FORMS.len()).expect("launch count fits u64")),
        "{device}: both forms must launch at every shape"
    );
    stdout
        .lines()
        .filter(|line| !line.starts_with("device: "))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

fn observations(stdout: &str) -> Vec<Observation> {
    let mut lines = stdout.lines();
    let mut result = Vec::new();
    for (batch, rows, width) in SHAPES {
        for form in FORMS {
            assert_eq!(lines.next(), Some("softmax_batched"), "batched softmax");
            assert_eq!(lines.next(), Some(form), "form");
            for (label, want) in [("batch", batch), ("rows", rows), ("width", width)] {
                assert_eq!(
                    lines
                        .next()
                        .map(|line| line.parse::<usize>().expect("integer extent")),
                    Some(want),
                    "{label}"
                );
            }
            let elements: Vec<f64> = (0..batch * rows * width)
                .map(|index| {
                    let raw = lines.next().unwrap_or_else(|| {
                        panic!("{form} {batch}x{rows}x{width}[{index}]: missing output")
                    });
                    let value: f64 = raw.parse().unwrap_or_else(|error| {
                        panic!(
                            "{form} {batch}x{rows}x{width}[{index}]: invalid float {raw}: {error}"
                        )
                    });
                    assert!(
                        value.is_finite(),
                        "{form} {batch}x{rows}x{width}[{index}]: {value}"
                    );
                    value
                })
                .collect();
            // Every row must normalize to one, and the fixture's rows are not
            // shifts of one another, so a repeated row is a real defect.
            for (row_index, row) in elements.chunks_exact(width).enumerate() {
                assert!(
                    matches_reference(row.iter().sum::<f64>(), 1.0),
                    "{form} {batch}x{rows}x{width}: row {row_index} sums to {}",
                    row.iter().sum::<f64>()
                );
            }
            assert!(
                elements
                    .chunks_exact(width)
                    .collect::<Vec<_>>()
                    .windows(2)
                    .any(|pair| pair[0] != pair[1]),
                "{form} {batch}x{rows}x{width}: the fixture must not produce repeated rows"
            );
            result.push(Observation {
                form,
                batch,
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

#[cfg(all(target_os = "macos", feature = "mir-metal"))]
fn compare(device: &str, reference_device: &str) {
    if radix_device_metal::system_devices().is_empty() {
        eprintln!("SKIP {device}: no Metal device");
        return;
    }
    let directory = TempDir::new("faber-rank3-rowops", device);
    write_package(&directory);
    let reference = observations(&run(&directory, reference_device, &directory));
    let actual = observations(&run(&directory, device, &directory));
    assert_eq!(actual.len(), reference.len());
    for (got, expected) in actual.iter().zip(&reference) {
        assert_eq!(
            (got.form, got.batch, got.rows, got.width),
            (expected.form, expected.batch, expected.rows, expected.width)
        );
        for (index, (&have, &want)) in got.elements.iter().zip(&expected.elements).enumerate() {
            assert!(
                matches_reference(have, want),
                "{device} {} {}x{}x{}[{}, {}]: got {have}, {reference_device} {want}, tolerance {}",
                got.form,
                got.batch,
                got.rows,
                got.width,
                index / got.width,
                index % got.width,
                ATOL + RTOL * want.abs()
            );
        }
    }
}

#[cfg(all(target_os = "macos", feature = "mir-metal"))]
#[test]
fn metal_rank3_row_softmax_source_matches_the_cpu_device() {
    compare("metal", "cpu");
}

#[cfg(all(target_os = "macos", feature = "mir-metal", feature = "interpreter"))]
#[test]
fn metal_rank3_row_softmax_source_matches_the_interpreter() {
    compare("metal", "interpreter");
}

#[test]
fn rank3_row_softmax_comparison_rejects_out_of_tolerance_values() {
    assert!(matches_reference(0.0001, 0.0001));
    assert!(!matches_reference(0.0002, 0.0));
    assert!(!matches_reference(f64::NAN, 1.0));
    assert!(!matches_reference(1.0, f64::NAN));
}
