//! A lane kernel on the CPU device publishes every cell it writes, at every worker count.
//!
//! When a KIR stage proves a per-lane write stripe the device seeds and diffs only the element
//! ranges its chunk's lanes own, so a cell the plan misses is silently never published. This
//! package writes a four-cell row tensor (stride four) and a scalar tensor (stride one) from one
//! lane per row, at a row count that no worker count splits evenly.

#![cfg(all(feature = "device-runtime", feature = "run", feature = "mir-clif"))]

use std::fs;
use std::process::{Command, Stdio};

const ROWS: usize = 3001;

fn source() -> String {
    format!(
        r#"@ kernel
@ public
fn stripe_write(tensor<f32, [{ROWS}]> src, mut tensor<f32, [{ROWS}, 4]> vec_out, mut tensor<f32, [{ROWS}]> scalar_out) → void {{
    for from src at [i] thread lane let v {{
        vec_out[[i, 0]] ← v
        vec_out[[i, 1]] ← v
        vec_out[[i, 2]] ← v
        vec_out[[i, 3]] ← v
        scalar_out[[i]] ← v
    }}
}}

main {{
    mut tensor<f32, [{ROWS}]> src ← tf32[{ROWS}] {{}}
    for range 0 ‥ {ROWS} let i {{
        src[[i]] ← (i + 1) ↦ f32
    }}
    mut tensor<f32, [{ROWS}, 4]> vec_out ← tf32[{ROWS}, 4] {{}}
    mut tensor<f32, [{ROWS}]> scalar_out ← tf32[{ROWS}] {{}}
    stripe_write(src, mut vec_out, mut scalar_out)
    for range 0 ‥ {ROWS} let i {{
        for range 0 ‥ 4 let k {{
            print vec_out[[i, k]]
        }}
        print scalar_out[[i]]
    }}
}}
"#
    )
}

fn package(source: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("create package");
    fs::create_dir_all(root.path().join("src")).expect("create source directory");
    fs::write(root.path().join("src/main.fab"), source).expect("write source");
    fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"cpu-lane-stripe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    root
}

/// Each row's four cells, then the scalar cell of the row: every one is the row's own value.
fn expected() -> String {
    let mut text = String::new();
    for row in 0..ROWS {
        let value = format!("{}.0\n", row + 1);
        for _ in 0..4 {
            text.push_str(&value);
        }
        text.push_str(&value);
    }
    text
}

/// The same package at 1, 2, 7 and 8 workers prints the same bytes, and they are the values the
/// kernel's own body defines.
#[test]
fn a_lane_kernels_row_and_scalar_writes_survive_every_worker_count() {
    let directory = package(&source());
    let expected = expected();
    let mut first: Option<String> = None;
    for workers in ["1", "2", "7", "8"] {
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["run", "--device", "cpu", "--threads", workers])
            .arg(directory.path())
            .stdin(Stdio::null())
            .output()
            .expect("run faber");
        let stdout = String::from_utf8(output.stdout).expect("utf-8 stdout");
        let stderr = String::from_utf8(output.stderr).expect("utf-8 stderr");
        assert!(
            output.status.success(),
            "{workers} workers: cpu device run failed:\n{stderr}"
        );
        assert_eq!(stdout, expected, "{workers} workers");
        if let Some(first) = &first {
            assert_eq!(&stdout, first, "byte-identical stdout at {workers} workers");
        } else {
            first = Some(stdout);
        }
    }
}
