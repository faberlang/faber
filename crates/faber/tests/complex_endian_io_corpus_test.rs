//! Pin the complex casts-and-endian-io case against its corpus oracle.
#![cfg(all(feature = "run", feature = "mir-clif"))]

use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn complex_casts_and_endian_io_matches_its_corpus_oracle() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let case = root.join("corpus/behavior/complex/casts-and-endian-io/main.fab");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus"])
        .arg(case)
        .args(["--target", "clif-jit"])
        .stdin(Stdio::null())
        .output()
        .expect("run complex corpus case");
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
