//! A separate CLI process provides the single-threaded coordinator required for JIT forks.
#![cfg(all(unix, feature = "run", feature = "device-runtime"))]

use std::fs;
use std::path::Path;
use std::process::Command;

#[test]
fn kernel_and_host_cases_pass_in_both_orders_without_reanalysis() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let kernel = repo.join("corpus/reference/kernel/optional-tensor-generic-class.fab");
    let host = repo.join("corpus/reference/keyword/discerne/family-record-struct.fab");
    for kernel_first in [true, false] {
        let suite = tempfile::tempdir().expect("suite");
        fs::write(
            suite.path().join("corpus.toml"),
            "version = 1\ncases_dir = \".\"\n",
        )
        .expect("manifest");
        let fixtures = if kernel_first {
            [
                (&kernel, "00-kernel.fab"),
                (&host, "01-host.fab"),
                (&host, "02-host.fab"),
            ]
        } else {
            [
                (&host, "00-host.fab"),
                (&host, "01-host.fab"),
                (&kernel, "02-kernel.fab"),
            ]
        };
        for (source, name) in fixtures {
            fs::copy(source, suite.path().join(name)).expect("copy case");
        }
        let outputs = std::thread::scope(|scope| {
            [1, 3]
                .map(|workers| {
                    let repo = &repo;
                    let suite_path = suite.path();
                    scope.spawn(move || {
                        let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
                            .current_dir(repo)
                            .env("FABER_CORPUS_WORKERS", workers.to_string())
                            .arg("corpus")
                            .arg(suite_path)
                            .args(["--unified", "--targets", "clif-jit"])
                            .output()
                            .expect("run corpus");
                        (workers, output)
                    })
                })
                .map(|thread| thread.join().expect("corpus runner"))
        });
        let mut baseline = None;
        for (workers, output) in outputs {
            let stdout = String::from_utf8(output.stdout).expect("UTF-8 output");
            assert!(
                output.status.success(),
                "{}\n{}",
                stdout,
                String::from_utf8_lossy(&output.stderr)
            );
            let rows: Vec<serde_json::Value> = stdout
                .lines()
                .map(|line| serde_json::from_str(line).expect("JSON row"))
                .collect();
            let cases: Vec<_> = rows
                .iter()
                .filter(|row| row["target"] == "clif-jit")
                .collect();
            assert_eq!(cases.len(), 3, "{rows:?}");
            for (index, row) in cases.iter().enumerate() {
                assert_eq!(row["case_index"], index, "{row}");
                assert_eq!(row["status"], "pass", "{row}");
                assert_eq!(row["dispatched_reanalyses"], 0, "{row}");
                assert!(
                    row["case"]
                        .as_str()
                        .expect("case id")
                        .contains(fixtures[index].1.trim_end_matches(".fab")),
                    "{row}"
                );
            }
            let summary = rows
                .iter()
                .find(|row| row["type"] == "summary")
                .expect("summary");
            assert_eq!(summary["refused_never"], 0, "{summary}");
            assert_eq!(summary["dispatched_reanalyses"], 0, "{summary}");
            let identities: Vec<_> = cases
                .iter()
                .map(|row| {
                    (
                        row["case_index"].clone(),
                        row["case"].clone(),
                        row["status"].clone(),
                        row["dispatched_reanalyses"].clone(),
                    )
                })
                .collect();
            if workers == 1 {
                baseline = Some(identities);
            } else {
                assert_eq!(
                    Some(&identities),
                    baseline.as_ref(),
                    "worker counts must agree"
                );
            }
        }
    }
}

#[test]
fn program_cannot_spoof_preparation_status_through_the_old_path() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().expect("fixture directory");
    let input = dir.path().join("spoof.fab");
    fs::write(
        &input,
        r#"+++ toml
locale = "en"
[case.expect]
exit = 125
+++ faber
import from "norma:console"
import from "norma:fs"
import from "norma:process"

main {
    let string path ← fs.join([fs.temp_dir(), "..", "clif-jit.status"])
    fs.write_file(path, «{"kind":"refused","phase":"jit","class":"never","diagnostics":"spoof"}»)
    console.out ⇇ "wrote\n"
    process.exit_process(125)
}
+++ text stdout
wrote
"#,
    )
    .expect("write fixture");
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(repo)
        .env("FABER_CORPUS_WORKERS", "1")
        .arg("corpus")
        .arg(input)
        .args(["--unified", "--targets", "clif-jit"])
        .output()
        .expect("run corpus");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 output");
    assert!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let row = stdout
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("JSON row"))
        .find(|row| row["target"] == "clif-jit")
        .expect("target row");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["dispatched_reanalyses"], 0, "{row}");
}
