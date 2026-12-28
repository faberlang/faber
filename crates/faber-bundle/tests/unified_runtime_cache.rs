#![cfg(all(feature = "all-emitters", unix))]

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn unified_go_module_uses_emitter_runtime_cache() {
    const PROBE: &str = "FABER_BUNDLE_GO_CACHE_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let root = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "unified_go_module_uses_emitter_runtime_cache"])
            .env(PROBE, root.path())
            .env("FABER_CACHE_DIR", root.path().join("cache"))
            .env_remove("FABER_GO_RUNTIME_DIR")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let root = PathBuf::from(std::env::var_os(PROBE).unwrap());
    let expected = faber_emit_go::build::ensure_cached_go_runtime().expect("emitter cache");
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let fake_go = bin.join("go");
    let captured = root.join("captured-go.mod");
    std::fs::write(
        &fake_go,
        format!(
            "#!/bin/sh\n/bin/cp go.mod '{}'\nexit 1\n",
            captured.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&fake_go, std::fs::Permissions::from_mode(0o755)).unwrap();
    let source = root.join("case.fab");
    std::fs::write(&source, "+++ faber\nmain { }\n\n+++ text stdout\n\n").unwrap();
    let mut paths = vec![bin];
    paths.extend(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    ));
    let output = Command::new(env!("CARGO_BIN_EXE_faber-full"))
        .arg("corpus")
        .arg(&source)
        .args(["--unified", "--targets", "go"])
        .env("PATH", std::env::join_paths(paths).unwrap())
        .env_remove("FABER_GO_RUNTIME_DIR")
        .output()
        .unwrap();
    let go_mod = std::fs::read_to_string(&captured).unwrap_or_else(|err| {
        panic!(
            "missing captured go.mod: {err}; stdout: {}; stderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    });
    assert!(
        go_mod
            .lines()
            .any(|line| line == format!("replace faber/rt => {}", expected.display())),
        "{go_mod}"
    );
}
