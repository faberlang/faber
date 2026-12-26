//! End-to-end coverage of the macOS native runtime framework dependencies.
#![cfg(all(
    target_os = "macos",
    feature = "run",
    feature = "prebuilt-clif-runtime"
))]

use std::fs;
use std::process::Command;

#[test]
fn macos_clif_build_links_norma_fs_and_console() {
    let temp = tempfile::tempdir().expect("scratch directory");
    let package = temp.path().join("repro");
    fs::create_dir_all(package.join("src")).expect("create package");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"repro\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    fs::write(
        package.join("src/main.fab"),
        "import from \"norma:fs\" let fs\nimport from \"norma:console\" let console\n\nmain {\n    let bool ok ← fs.exists(\"faber.toml\")\n    console.print(\"§\"(ok))\n}\n",
    )
    .expect("write source");

    let build = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(&package)
        .args(["build", "-o", "dist"])
        .output()
        .expect("spawn faber build");
    assert!(
        build.status.success(),
        "build failed: stdout={} stderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(package.join("dist/repro"))
        .current_dir(&package)
        .output()
        .expect("run built executable");
    assert!(
        run.status.success(),
        "executable failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.stdout, b"true\n");
}
