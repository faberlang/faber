//! Unit tests for `faber init` environment plugin/library hints.

use std::path::{Path, PathBuf};

use super::init::init_environment_hints;

fn write_file(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, body).expect("write file");
}

#[cfg(unix)]
fn write_executable(dir: &Path, name: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    write_file(&path, "#!/bin/sh\nexit 0\n");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("mark executable");
    path
}

#[cfg(not(unix))]
fn write_executable(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    write_file(&path, "");
    path
}

#[test]
fn init_hints_when_plugins_and_norma_are_missing() {
    let root = tempfile::tempdir().expect("temp dir");
    let emitters = root.path().join("emitters");
    let devices = root.path().join("devices");
    std::fs::create_dir_all(&emitters).expect("emitters");
    std::fs::create_dir_all(&devices).expect("devices");

    let hints = init_environment_hints(Some(root.path()), &[emitters], &[devices]);

    assert_eq!(hints.len(), 2, "{hints:?}");
    assert!(hints[0].starts_with("hint:"), "{hints:?}");
    assert!(hints[0].contains("norma"), "{hints:?}");
    assert!(hints[1].starts_with("hint:"), "{hints:?}");
    assert!(hints[1].contains("faber doctor"), "{hints:?}");
    for hint in &hints {
        assert!(
            !hint.to_lowercase().contains("warning"),
            "init hints must not emit warning prefix: {hint}"
        );
    }
}

#[test]
fn init_hints_skip_norma_when_home_is_unknown() {
    let hints = init_environment_hints(None, &[], &[]);
    assert_eq!(hints.len(), 1, "{hints:?}");
    assert!(!hints[0].contains("norma"), "{hints:?}");
}

#[test]
fn init_hints_are_suppressed_when_norma_and_any_plugin_are_present() {
    let root = tempfile::tempdir().expect("temp dir");
    let libraries = root.path().join("libraries");
    let emitters = root.path().join("emitters");
    let devices = root.path().join("devices");
    write_file(&libraries.join("norma/cista.toml"), "manifest");
    write_file(&libraries.join("norma/src/.keep"), "");
    write_executable(&emitters, "faber-emit-rust");

    let hints_with_emitter =
        init_environment_hints(Some(&libraries), &[emitters], &[devices.clone()]);
    assert!(hints_with_emitter.is_empty(), "{hints_with_emitter:?}");

    if !cfg!(feature = "device-runtime") {
        write_executable(&devices, "faber-device-runtime");
        let hints_with_device = init_environment_hints(Some(&libraries), &[], &[devices]);
        assert!(hints_with_device.is_empty(), "{hints_with_device:?}");
    }
}
