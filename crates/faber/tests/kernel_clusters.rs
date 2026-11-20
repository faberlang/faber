//! Independent numerical oracle for the public coupled simulation fixture.

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn oracle(cells: usize, steps: usize) -> String {
    let mut field: Vec<i32> = (0..cells)
        .map(|i| {
            if i == 0 || i + 1 == cells {
                0
            } else {
                ((17 * i + 3) % 256) as i32
            }
        })
        .collect();
    let mut sums = Vec::new();
    for _ in 0..steps {
        let mut next = vec![0; cells];
        for i in 1..cells - 1 {
            next[i] = (field[i - 1] + 2 * field[i] + field[i + 1]) / 4;
        }
        sums.push(next.iter().map(|v| i64::from(*v)).sum::<i64>());
        field = next;
    }
    let mut output = String::from("sums\n");
    for sum in sums {
        output.push_str(&format!("{sum}\n"));
    }
    output.push_str("field\n");
    for cell in field {
        output.push_str(&format!("{cell}\n"));
    }
    output
}

fn run(device: &str, partitions: &str, cells: usize, steps: usize) -> String {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-cluster-diffusion");
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.arg("run").arg(package).args(["--device", device]);
    if device == "cpu" {
        command.args(["--threads", "18", "--partitions", partitions]);
    }
    let mut child = command
        .arg("--")
        .args([cells.to_string(), steps.to_string(), "0".to_owned()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start diffusion");
    let start = Instant::now();
    while child.try_wait().expect("poll diffusion").is_none() {
        if start.elapsed() > Duration::from_secs(60) {
            child.kill().expect("stop timed-out diffusion");
            child.wait().expect("reap diffusion");
            panic!("diffusion exceeded its 60-second bound");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().expect("read diffusion output");
    assert!(
        output.status.success(),
        "diffusion failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("UTF-8 output")
}

#[test]
fn scalar_oracle_matches_committed_fixture() {
    assert_eq!(
        oracle(1031, 24),
        radix::module::driver::stream_section_text(
            include_str!("../../../corpus/product/kernel-cluster-diffusion/src/main.fab"),
            radix::module::driver::SectionStream::Stdout
        )
        .expect("the entry carries a +++ stdout section")
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn diffusion_reference_matches_independent_integer_oracle() {
    for (cells, steps) in [(1031, 24), (5, 3)] {
        assert_eq!(run("interpreter", "1", cells, steps), oracle(cells, steps));
    }
}

#[test]
fn diffusion_shared_cpu_six_matches_independent_integer_oracle() {
    for (cells, steps) in [(1031, 24), (5, 3)] {
        assert_eq!(run("cpu", "6", cells, steps), oracle(cells, steps));
    }
}
