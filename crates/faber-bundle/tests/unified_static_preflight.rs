//! Real helper and bundled emitters: accepted builds must still execute the subsequent JIT.
#![cfg(all(feature = "all-emitters", unix))]

use std::path::{Path, PathBuf};
use std::process::Command;

fn llvm_config(arg: &str) -> Option<String> {
    let output = Command::new("llvm-config").arg(arg).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn rows(output: &std::process::Output) -> Vec<serde_json::Value> {
    assert!(
        output.status.success(),
        "corpus: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).expect("corpus row"))
        .collect()
}

fn row<'a>(rows: &'a [serde_json::Value], target: &str) -> &'a serde_json::Value {
    rows.iter()
        .find(|row| row["target"] == target)
        .unwrap_or_else(|| panic!("missing {target}: {rows:?}"))
}

#[test]
fn actual_checker_preserves_valid_c_go_and_subsequent_jit() {
    let (Some(bin), Some(include), Some(lib)) = (
        llvm_config("--bindir"),
        llvm_config("--includedir"),
        llvm_config("--libdir"),
    ) else {
        eprintln!("real preflight regression skipped: llvm-config is unavailable");
        return;
    };
    if Command::new("go").arg("version").output().is_err() {
        eprintln!("real preflight regression skipped: Go is unavailable");
        return;
    }
    let root = tempfile::tempdir().expect("test root");
    let helper = root.path().join("corpus-preflight");
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let built = Command::new("go")
        .args(["build", "-o"])
        .arg(&helper)
        .arg(".")
        .current_dir(repo.join("tools/corpus-preflight"))
        .env("CGO_ENABLED", "1")
        .env("CGO_CFLAGS", format!("-I{include}"))
        .env("CGO_LDFLAGS", format!("-L{lib} -Wl,-rpath,{lib} -lclang"))
        .env("GOWORK", "off")
        .output()
        .expect("build real helper");
    assert!(
        built.status.success(),
        "helper: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let clang = Path::new(&bin).join("clang");
    assert!(clang.is_file(), "matching clang is unavailable");
    let suite = root.path().join("suite");
    std::fs::create_dir_all(suite.join("cases")).expect("cases dir");
    std::fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = 'cases'\n",
    )
    .expect("suite");
    for name in ["01-first.fab", "02-jit.fab"] {
        std::fs::write(suite.join("cases").join(name), "+++ faber\nmain { }\n").expect("fixture");
    }
    let run = |helper: Option<&Path>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_faber-full"));
        command
            .arg("corpus")
            .arg(&suite)
            .args(["--unified", "--targets", "c,go,clif-jit"])
            .env("CC", &clang)
            .env("FABER_CACHE_DIR", root.path().join("cache"))
            .env("GOWORK", "off")
            .env_remove("FABER_C_RUNTIME_DIR")
            .env_remove("FABER_GO_RUNTIME_DIR");
        if let Some(helper) = helper {
            command
                .arg("--static-preflight")
                .arg("--static-preflight-helper")
                .arg(helper);
        }
        rows(&command.output().expect("run bundled corpus"))
    };
    let ordinary = run(None);
    let checked = run(Some(&helper));
    let missing = run(Some(&root.path().join("missing-helper")));
    for target in ["c", "go", "clif-jit"] {
        let a = row(&ordinary, target);
        let b = row(&checked, target);
        let c = row(&missing, target);
        assert_eq!(a["status"], "pass", "ordinary {target}: {ordinary:?}");
        assert_eq!(b["status"], a["status"], "checked {target}: {checked:?}");
        assert_eq!(c["status"], a["status"], "fallback {target}: {missing:?}");
        assert_eq!(b["dispatched_reanalyses"], 0, "{target}: {b}");
        if target != "clif-jit" {
            assert!(
                b["static_preflight"]
                    .as_str()
                    .unwrap_or("")
                    .starts_with("accepted:"),
                "real checker: {b}"
            );
            assert!(
                c["static_preflight"]
                    .as_str()
                    .unwrap_or("")
                    .starts_with("unavailable:"),
                "fallback: {c}"
            );
        }
    }
    let following = checked
        .iter()
        .find(|row| row["case_index"] == 1 && row["target"] == "clif-jit")
        .expect("subsequent JIT row");
    assert_eq!(following["status"], "pass", "{checked:?}");
    assert_eq!(following["dispatched_reanalyses"], 0);
}
