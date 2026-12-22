//! A rotate-half `RoPE` kernel whose position is a run-time value, on the CPU
//! device and on Metal.
//!
//! The kernel is the roped behavior case
//! `corpus/behavior/rope-runtime/rope-half-rotates-at-a-run-time-position-and-width`
//! as a device kernel: `rope_half(pos, x, mut o)` rotates the first half of each
//! row against its second half by the angle the position sets for the pair. The
//! position comes from the package's operand, so the launch binds it rather
//! than folding it into the body; the CPU test runs it at positions 1 and 3.
//! The CPU device runs the kernel through KIR; `Metal` must match the same hand
//! oracle and launch the kernel on the device (skips without a Metal device).

use super::lane_copy_hw_test::run_on_metal;
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::Path;

/// The half-split rotation of the roped behavior case, with the current token
/// position taken from the package's operand rather than a constant (Gradus
/// decode advances it every token); the row width is the case's literal four.
const SOURCE: &str = r#"@ kernel
@ public
fn rope_half(i32 pos, tensor<f32, [2, 4]> x, mut tensor<f32, [2, 4]> o) → void {
    for range 0 ‥ 2 let i {
        for range 0 ‥ 2 let j {
            let f32 freq ← (0.0 - (j ↦ f32) / 2.0).exp()
            let f32 ang ← (pos ↦ f32) * freq
            let f32 c ← ang.cos()
            let f32 s ← ang.sin()

            o[[i, j]] ← x[[i, j]] * c - x[[i, j + 2]] * s
            o[[i, j + 2]] ← x[[i, j]] * s + x[[i, j + 2]] * c
        }
    }
}

@ cli "rope-runtime"
@ operand signed pos
main args args {
    let signed pos ← args.pos
    mut tensor<f32, [2, 4]> x ← tf32[2, 4] {}
    for range 0 ‥ 2 let i {
        for range 0 ‥ 4 let j {
            x[[i, j]] ← 0.0
        }
    }
    x[[0, 0]] ← 1.0
    x[[1, 0]] ← 2.0
    mut tensor<f32, [2, 4]> y ← tf32[2, 4] {}
    rope_half(pos ↦ i32, x, mut y)
    for range 0 ‥ 2 let i {
        for range 0 ‥ 4 let j {
            print y[[i, j]]
        }
    }
}
"#;

fn package_of(source: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("create the fixture package");
    std::fs::create_dir(root.path().join("src")).expect("create src");
    std::fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"rope-runtime\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write the manifest");
    std::fs::write(root.path().join("src/main.fab"), source).expect("write the source");
    root
}

/// Run `package` on the CPU device with `args`: its output lines.
fn run_cpu(package: &Path, args: &[&str]) -> Vec<String> {
    let mut req = request(package, ClifTestTarget::Cpu, args);
    req.cpu_workers = Some(9);
    run_package(req)
        .into_stdout_or_err()
        .unwrap_or_else(|failure| panic!("the CPU device runs the kernel: {failure}"))
}

/// Every printed number of the run, in order.
fn printed_numbers(lines: &[String]) -> Vec<f64> {
    lines
        .iter()
        .flat_map(|line| line.trim().trim_matches(['[', ']']).split(','))
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| {
            part.parse::<f64>()
                .unwrap_or_else(|error| panic!("printed element {part:?}: {error}"))
        })
        .collect()
}

/// The hand oracle: rows `[1, 0, 0, 0]` and `[2, 0, 0, 0]` rotated half-split
/// by `angle = pos * exp(-(j % half) / half)`, with cells past `half` pairing
/// against the first half.
fn oracle(pos: f64, half: usize, width: usize) -> Vec<f64> {
    let data = [[1.0_f64, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]];
    let mut out = Vec::with_capacity(2 * width);
    for row in data {
        for j in 0..width {
            let angle = pos * (-((j % half) as f64) / (half as f64)).exp();
            let (cosine, sine) = (angle.cos(), angle.sin());
            out.push(if j < half {
                row[j] * cosine - row[j + half] * sine
            } else {
                row[j - half] * sine + row[j] * cosine
            });
        }
    }
    out
}

fn assert_matches_oracle(values: &[f64], pos: f64) {
    let want = oracle(pos, 2, 4);
    assert_eq!(values.len(), want.len(), "printed element count");
    for (index, (got, want)) in values.iter().zip(&want).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5 + 1e-4 * want.abs(),
            "element {index} at pos {pos}: {got} vs {want}"
        );
    }
}

/// The kernel runs on the CPU device through KIR at a position the launch
/// binds, and matches the oracle at two of them.
#[test]
fn runtime_rope_half_runs_on_the_cpu_device() {
    for pos in ["1", "3"] {
        let package = package_of(SOURCE);
        let lines = run_cpu(package.path(), &[pos]);
        let pos = pos.parse::<f64>().expect("a numeric position");
        assert_matches_oracle(&printed_numbers(&lines), pos);
    }
}

/// The same kernel on Metal matches the oracle at the run-time position, and the
/// run is a device kernel launch. Skips without a Metal device.
#[test]
fn runtime_rope_half_launches_on_metal() {
    let package = package_of(SOURCE);
    let Some((lines, stats)) = run_on_metal(package.path(), &["1"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_matches_oracle(&printed_numbers(&lines), 1.0);
    assert!(
        stats.gpu_launch_count >= 1,
        "the kernel must launch on the device, got {stats:?}"
    );
}
