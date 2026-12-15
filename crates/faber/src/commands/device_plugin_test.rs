//! Unit tests for external device/emitter plugin discovery.

use std::path::{Path, PathBuf};

use super::device_plugin::{
    device_plugin_dirs_from, discover_device_plugins_in, discover_emitter_plugins_in,
    emitter_plugin_dirs_from, find_device_plugin_in, find_emitter_plugin_in,
    find_exact_device_plugin_in, forward_device_plugin_in, missing_device_plugin_message,
};

fn write_file(dir: &Path, name: &str, body: &str) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create fixture dir");
    let path = dir.join(name);
    std::fs::write(&path, body).expect("write fixture file");
    path
}

#[cfg(unix)]
fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = write_file(dir, name, body);
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("mark fixture executable");
    path
}

#[cfg(not(unix))]
fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
    write_file(dir, name, body)
}

#[test]
fn device_plugin_dirs_follow_home_exe_dir_path_order() {
    let home = Path::new("/home/tester");
    let exe_dir = Path::new("/workspace/target/debug");
    let path_env =
        std::env::join_paths([Path::new("/usr/local/bin"), Path::new("/opt/bin")]).expect("path");

    let dirs = device_plugin_dirs_from(Some(home), Some(exe_dir), Some(path_env.as_os_str()));

    assert_eq!(
        dirs,
        vec![
            PathBuf::from("/home/tester/.faber/devices"),
            PathBuf::from("/workspace/target/debug"),
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/opt/bin"),
        ]
    );
}

#[test]
fn emitter_plugin_dirs_follow_home_then_path_order() {
    let home = Path::new("/home/tester");
    let path_env = std::env::join_paths([Path::new("/usr/local/bin")]).expect("path");

    let dirs = emitter_plugin_dirs_from(Some(home), Some(path_env.as_os_str()));

    assert_eq!(
        dirs,
        vec![
            PathBuf::from("/home/tester/.faber/emitters"),
            PathBuf::from("/usr/local/bin"),
        ]
    );
}

#[test]
fn device_plugin_search_precedence_prefers_home_then_exe_dir_then_path() {
    let root = tempfile::tempdir().expect("temp dir");
    let home = root.path().join("home");
    let home_devices = home.join(".faber/devices");
    let exe_dir = root.path().join("target/debug");
    let path_dir = root.path().join("path-bin");

    let path_bin = write_executable(&path_dir, "faber-device-runtime", "#!/bin/sh\nexit 0\n");
    let exe_bin = write_executable(&exe_dir, "faber-device-runtime", "#!/bin/sh\nexit 0\n");
    let home_bin = write_executable(&home_devices, "faber-device-runtime", "#!/bin/sh\nexit 0\n");

    let path_env = std::env::join_paths([&path_dir]).expect("join PATH");
    let all_dirs = device_plugin_dirs_from(Some(&home), Some(&exe_dir), Some(path_env.as_os_str()));
    assert_eq!(
        find_exact_device_plugin_in(&all_dirs, "runtime"),
        Some(home_bin)
    );

    let without_home = device_plugin_dirs_from(None, Some(&exe_dir), Some(path_env.as_os_str()));
    assert_eq!(
        find_exact_device_plugin_in(&without_home, "runtime"),
        Some(exe_bin)
    );

    let path_only = device_plugin_dirs_from(None, None, Some(path_env.as_os_str()));
    assert_eq!(
        find_exact_device_plugin_in(&path_only, "runtime"),
        Some(path_bin)
    );
}

#[cfg(unix)]
#[test]
fn non_executable_files_are_skipped_for_device_and_emitter_lookup() {
    let root = tempfile::tempdir().expect("temp dir");
    let devices_dir = root.path().join("devices");
    let emitters_dir = root.path().join("emitters");
    let fallback_dir = root.path().join("fallback");

    // Non-executable file in the higher-precedence directory must be ignored.
    let _non_exec_device = write_file(&devices_dir, "faber-device-runtime", "#!/bin/sh\nexit 0\n");
    let _non_exec_emitter = write_file(&emitters_dir, "faber-emit-rust", "#!/bin/sh\nexit 0\n");
    let exec_device =
        write_executable(&fallback_dir, "faber-device-runtime", "#!/bin/sh\nexit 0\n");
    let exec_emitter = write_executable(&fallback_dir, "faber-emit-rust", "#!/bin/sh\nexit 0\n");

    assert_eq!(
        find_exact_device_plugin_in(&[devices_dir.clone()], "runtime"),
        None
    );
    assert_eq!(
        find_emitter_plugin_in(&[emitters_dir.clone()], "rust"),
        None
    );
    assert_eq!(
        find_exact_device_plugin_in(&[devices_dir, fallback_dir.clone()], "runtime"),
        Some(exec_device)
    );
    assert_eq!(
        find_emitter_plugin_in(&[emitters_dir, fallback_dir], "rust"),
        Some(exec_emitter)
    );
}

#[test]
fn discover_helpers_list_installed_emitters_and_devices() {
    let root = tempfile::tempdir().expect("temp dir");
    let emitters_dir = root.path().join("emitters");
    let devices_dir = root.path().join("devices");

    let rust = write_executable(&emitters_dir, "faber-emit-rust", "#!/bin/sh\nexit 0\n");
    let swift = write_executable(&emitters_dir, "faber-emit-swift", "#!/bin/sh\nexit 0\n");
    let _other = write_executable(&emitters_dir, "unrelated-tool", "#!/bin/sh\nexit 0\n");

    let runtime = write_executable(&devices_dir, "faber-device-runtime", "#!/bin/sh\nexit 0\n");
    let metal = write_executable(&devices_dir, "faber-device-metal", "#!/bin/sh\nexit 0\n");

    assert_eq!(
        discover_emitter_plugins_in(&[emitters_dir]),
        vec![("rust".to_owned(), rust), ("swift".to_owned(), swift)]
    );
    assert_eq!(
        discover_device_plugins_in(&[devices_dir]),
        vec![("metal".to_owned(), metal), ("runtime".to_owned(), runtime)]
    );
}

#[test]
fn find_device_plugin_prefers_backend_then_falls_back_to_runtime() {
    let root = tempfile::tempdir().expect("temp dir");
    let devices_dir = root.path().join("devices");
    let runtime = write_executable(&devices_dir, "faber-device-runtime", "#!/bin/sh\nexit 0\n");

    assert_eq!(
        find_device_plugin_in(std::slice::from_ref(&devices_dir), Some("metal")),
        Some(runtime.clone())
    );
    assert_eq!(
        find_device_plugin_in(std::slice::from_ref(&devices_dir), None),
        Some(runtime)
    );

    let metal = write_executable(&devices_dir, "faber-device-metal", "#!/bin/sh\nexit 0\n");
    assert_eq!(
        find_device_plugin_in(&[devices_dir], Some("metal")),
        Some(metal)
    );
}

#[test]
fn missing_device_plugin_message_includes_install_command() {
    let generic = missing_device_plugin_message(None);
    assert!(generic.contains("faber library install @faberlang/faber-device-runtime"));
    let metal = missing_device_plugin_message(Some("metal"));
    assert!(metal.contains("faber-device-metal"));
    assert!(metal.contains("faber library install @faberlang/faber-device-runtime"));
}

#[cfg(unix)]
#[test]
fn forward_device_plugin_in_propagates_exit_code_and_missing_error() {
    let root = tempfile::tempdir().expect("temp dir");
    let empty_dir = root.path().join("empty");
    std::fs::create_dir_all(&empty_dir).expect("empty dir");
    let err = forward_device_plugin_in(&[empty_dir], Some("cuda"), &[])
        .expect_err("missing plugin must error");
    assert!(err.contains("faber library install @faberlang/faber-device-runtime"));

    let devices_dir = root.path().join("devices");
    write_executable(&devices_dir, "faber-device-cuda", "#!/bin/sh\nexit 42\n");
    let code =
        forward_device_plugin_in(&[devices_dir], Some("cuda"), &[]).expect("fake plugin executes");
    assert_eq!(code, 42);
}
