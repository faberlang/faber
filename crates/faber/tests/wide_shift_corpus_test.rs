//! Wide shifts keep exact intermediates on the production JIT corpus route.
#![cfg(feature = "mir-clif")]

use std::path::PathBuf;
use std::process::Command;

fn check_case(suite: &str, case: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(suite);
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .arg(path)
        .args(["--target", "clif-jit", "--device", "cpu", "--case", case])
        .output()
        .expect("run corpus case");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{case}: {stdout}\n{stderr}");
    let record = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find(|record| record["type"] == "case")
        .unwrap_or_else(|| panic!("no case record for {case}: {stdout}\n{stderr}"));
    assert_eq!(record["status"], "pass", "{case}: {record}\n{stderr}");
}

#[test]
fn wide_shift_cases_pass_on_clif_jit_cpu() {
    for case in [
        "wide-shift/intermediates/main.fab",
        "wide-shift/negative-count/main.fab",
        "wide-shift/checked-store/main.fab",
        "wide-shift/lost-bits/main.fab",
    ] {
        check_case("behavior", case);
    }
    check_case("reference", "type/wide-int/wide-int.fab");
}
