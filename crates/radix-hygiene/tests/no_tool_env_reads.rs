//! Ratchet at budget 0: no `FABER_*` / `RADIX_*` environment variable is read
//! outside the internal test harness.
//!
//! Operator ruling 2026-10-14: Faber has no environment variables internally.
//! Anything that changes the behavior of the compiler, the product CLI or a
//! program is a command-line flag or a `faber.toml` setting; the only
//! exception is the internal test harness. Variables that only locate things
//! (`HOME`, `PATH`, `XDG_CACHE_HOME`, `CUDA_HOME`, …) are not `FABER_*` /
//! `RADIX_*` names and are not counted.
//!
//! Scanned set — every non-test `src` tree of every workspace member, found
//! from the workspace manifests ([`radix_hygiene::workspace_members`]), not a
//! hand-maintained crate list. Harness paths
//! (`tests`, `test_support`, `*_test.rs`, `golden.rs`, `crates/corpus-matrix`)
//! are exempt through [`radix_hygiene::is_env_harness_path`]. The budget is 0:
//! the list of reads only ever shrinks, and a new read is a failure, not a
//! number to raise.

use radix_hygiene::{ScanConfig, collect_production_files, scan_tool_env_reads};
use std::path::{Path, PathBuf};

fn workspace() -> PathBuf {
    radix_hygiene::workspace_root().expect("locate the workspace for the ratchet")
}

/// The resolution must land on a live workspace: a binary reused from a
/// removed checkout resolves its baked-in manifest directory to a dead tree.
#[test]
fn workspace_root_points_at_a_live_workspace() {
    let root = workspace();
    assert!(
        root.join("crates/radix-hygiene/Cargo.toml").is_file(),
        "resolved workspace {} holds no radix-hygiene manifest",
        root.display()
    );
}

#[test]
fn workspace_resolves_from_the_running_checkout() {
    let root = workspace();
    let cwd = std::env::current_dir().unwrap();
    assert_eq!(root, cwd.parent().unwrap().parent().unwrap());
    assert!(root.join("Cargo.toml").is_file());
    let manifest = std::fs::read_to_string(root.join("Cargo.toml"))
        .expect("read the current workspace manifest");
    assert!(manifest.contains("[workspace]"));
    assert!(root.join("crates/radix-hygiene/Cargo.toml").is_file());
}

#[test]
fn workspace_uses_the_running_checkout_in_an_alternate_tree() {
    let root = std::env::temp_dir().join(format!("hygiene-workspace-{}", std::process::id()));
    let manifest_dir = root.join("crates/radix-hygiene");
    std::fs::create_dir_all(&manifest_dir).expect("create alternate worktree");
    std::fs::write(root.join("Cargo.toml"), "[workspace]\n").expect("write manifest");
    std::fs::write(
        manifest_dir.join("Cargo.toml"),
        "[package]\nname = \"radix-hygiene\"\n",
    )
    .unwrap();
    let expected = root.canonicalize().expect("resolve alternate workspace");
    assert_ne!(expected, workspace().canonicalize().unwrap());
    let result = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", "running_checkout_probe"])
        .env("HYGIENE_EXPECTED_WORKSPACE", &expected)
        .current_dir(&manifest_dir)
        .status()
        .expect("run probe");
    std::fs::remove_dir_all(&root).expect("remove alternate worktree");
    assert!(result.success());
}

#[test]
fn running_checkout_probe() {
    let root = workspace();
    if let Some(expected) = std::env::var_os("HYGIENE_EXPECTED_WORKSPACE") {
        assert_eq!(root.canonicalize().unwrap(), PathBuf::from(expected));
    }
    assert!(root.join("Cargo.toml").is_file());
}

/// The `src` directory of every workspace member.
fn member_source_roots(workspace: &Path) -> Vec<PathBuf> {
    radix_hygiene::workspace_members(workspace)
        .expect("read the workspace members from the manifests")
        .into_iter()
        .map(|member| member.dir.join("src"))
        .collect()
}

#[test]
fn scan_uses_the_current_checkout_after_relocation() {
    use std::fs;
    use std::process::Command;

    let root = std::env::temp_dir().join(format!("radix-env-scan-{}", std::process::id()));
    let member = root.join("crates/radix-hygiene");
    fs::create_dir_all(member.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/radix-hygiene\"]\n",
    )
    .unwrap();
    fs::write(
        member.join("Cargo.toml"),
        "[package]\nname = \"radix-hygiene\"\n",
    )
    .unwrap();
    let source = member.join("src/lib.rs");
    fs::write(&source, "pub fn clean() {}\n").unwrap();
    let run = || {
        Command::new(std::env::current_exe().unwrap())
            .current_dir(&member)
            .args([
                "--exact",
                "no_faber_or_radix_environment_reads_outside_the_test_harness",
            ])
            .output()
            .unwrap()
    };
    assert!(
        run().status.success(),
        "clean relocated checkout should pass"
    );
    fs::write(
        &source,
        "fn bad() { std::env::var(\"FABER_FORBIDDEN\"); }\n",
    )
    .unwrap();
    let output = run();
    fs::remove_dir_all(root).unwrap();
    assert!(
        !output.status.success(),
        "relocated checkout must be scanned"
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("FABER_FORBIDDEN"));
}

#[test]
fn workspace_is_the_current_checkout() {
    let root = workspace();
    assert!(root.join("Cargo.toml").is_file());
    assert_eq!(
        root.join("crates/radix-hygiene"),
        std::env::current_dir().unwrap()
    );
}

#[test]
fn workspace_uses_runtime_working_directory() {
    let fixture = workspace()
        .join("target")
        .join(format!("hygiene-relocation-{}", std::process::id()));
    let crate_dir = fixture.join("crates/radix-hygiene");
    std::fs::create_dir_all(&crate_dir).unwrap();
    std::fs::write(fixture.join("Cargo.toml"), "[workspace]\n").unwrap();
    std::fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"radix-hygiene\"\n",
    )
    .unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "workspace_is_the_current_checkout"])
        .current_dir(&crate_dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&fixture).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn no_faber_or_radix_environment_reads_outside_the_test_harness() {
    let workspace = workspace();
    let source_roots = member_source_roots(&workspace);
    assert!(
        !source_roots.is_empty(),
        "no workspace members found; the scan would pass vacuously"
    );
    let config = ScanConfig {
        source_roots,
        exclude_path_suffixes: Vec::new(),
        subtract_self_expect: true,
        check_companion_convention: false,
    };
    let files = collect_production_files(&config);
    assert!(
        !files.is_empty(),
        "no production sources collected; the scan would pass vacuously"
    );
    let reads = scan_tool_env_reads(&files);

    assert!(
        reads.is_empty(),
        "FABER_*/RADIX_* environment reads are banned outside the test harness \
         (use a command-line flag or a faber.toml key); found {}:\n{}",
        reads.len(),
        reads
            .iter()
            .map(|read| format!(
                "  {}:{} {}",
                read.path
                    .strip_prefix(&workspace)
                    .unwrap_or(&read.path)
                    .display(),
                read.line,
                read.name
            ))
            .collect::<Vec<_>>()
            .join("\n"),
    );
}

#[test]
fn cached_scan_uses_the_current_worktree() {
    let root = std::env::temp_dir().join(format!("radix-hygiene-worktree-{}", std::process::id()));
    let package = root.join("crates/radix-hygiene");
    let source = root.join("crates/example/src/lib.rs");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join("Cargo.toml"),
        "[package]\nname = \"radix-hygiene\"\n",
    )
    .unwrap();
    std::fs::create_dir_all(source.parent().unwrap()).unwrap();
    std::fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/example\"]\n",
    )
    .unwrap();
    std::fs::write(
        root.join("crates/example/Cargo.toml"),
        "[package]\nname = \"example\"\n",
    )
    .unwrap();
    std::fs::write(&source, "fn main() { std::env::var(\"FABER_CANARY\"); }\n").unwrap();
    let run_scan = || {
        std::process::Command::new(std::env::current_exe().unwrap())
            .current_dir(&package)
            .args([
                "--exact",
                "no_faber_or_radix_environment_reads_outside_the_test_harness",
                "--nocapture",
            ])
            .output()
            .unwrap()
    };
    let violation = run_scan();
    std::fs::write(&source, "fn main() {}\n").unwrap();
    let clean = run_scan();
    std::fs::remove_dir_all(root).unwrap();
    assert!(!violation.status.success());
    assert!(String::from_utf8_lossy(&violation.stderr).contains("FABER_CANARY"));
    assert!(
        clean.status.success(),
        "{}",
        String::from_utf8_lossy(&clean.stdout)
    );
}

#[test]
fn workspace_uses_the_current_test_checkout() {
    let cwd = std::env::current_dir().expect("current test directory");
    let expected = cwd
        .parent()
        .and_then(Path::parent)
        .expect("crate under crates");
    assert_eq!(workspace(), expected);
    assert!(workspace().join("Cargo.toml").is_file());
}

#[test]
fn workspace_ignores_runtime_manifest_dir() {
    const CHILD: &str = "HYGIENE_MANIFEST_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(workspace(), cwd.parent().unwrap().parent().unwrap());
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "workspace_ignores_runtime_manifest_dir"])
        .env(CHILD, "1")
        .env(
            "CARGO_MANIFEST_DIR",
            "/alternate-checkout/crates/radix-hygiene",
        )
        .status()
        .expect("run the test with a different runtime manifest directory");
    assert!(status.success());
}
