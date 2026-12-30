//! Tests for versioned toolchain emitter plugin discovery precedence.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::{discover_in, search_dirs_from};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "faber-emitter-protocol-{label}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(unix)]
fn write_executable(dir: &Path, name: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).expect("create dir");
    let path = dir.join(name);
    std::fs::write(&path, "#!/bin/sh\nexit 0\n").expect("write exe");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

#[test]
fn search_dirs_follow_versioned_toolchain_precedence() {
    let home = Path::new("/home/tester");
    let exe = Path::new("/home/tester/.faber/toolchains/1.38.0/bin/faber");
    let path_env =
        std::env::join_paths([Path::new("/usr/local/bin"), Path::new("/opt/bin")]).expect("path");

    let dirs = search_dirs_from(Some(home), Some(exe), None, Some(path_env.as_os_str()));

    assert_eq!(
        dirs,
        vec![
            PathBuf::from("/home/tester/.faber/development-links"),
            PathBuf::from("/home/tester/.faber/toolchains/1.38.0/emitters"),
            PathBuf::from("/home/tester/.faber/current/emitters"),
            PathBuf::from("/home/tester/.faber/emitters"),
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/opt/bin"),
        ]
    );
}

#[test]
fn search_dirs_include_toolchain_dir_env_ahead_of_exe_and_current() {
    let home = Path::new("/home/tester");
    let exe = Path::new(
        "/home/tester/.faber/store/packages/faber-device-runtime-1.38.0/faber-device-runtime",
    );
    let tc = Path::new("/home/tester/.faber/toolchains/edge-a1b2c3d4e5f6");

    let dirs = search_dirs_from(Some(home), Some(exe), Some(tc), None);

    assert_eq!(
        dirs[0],
        PathBuf::from("/home/tester/.faber/development-links")
    );
    assert_eq!(
        dirs[1],
        PathBuf::from("/home/tester/.faber/toolchains/edge-a1b2c3d4e5f6/emitters")
    );
    assert_eq!(
        dirs[3],
        PathBuf::from("/home/tester/.faber/current/emitters")
    );
    assert_eq!(dirs[4], PathBuf::from("/home/tester/.faber/emitters"));
}

#[cfg(unix)]
#[test]
fn canonicalized_symlink_exe_selects_its_own_toolchain_emitters() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new("canon-exe");
    let home = tmp.path();
    let faber_home = home.join(".faber");
    let tc_old = faber_home.join("toolchains/1.38.0");
    let tc_new = faber_home.join("toolchains/1.39.0");
    let old_bin = write_executable(&tc_old.join("bin"), "faber");
    let _new_bin = write_executable(&tc_new.join("bin"), "faber");
    let old_swift = write_executable(&tc_old.join("emitters"), "faber-emit-swift");
    let new_swift = write_executable(&tc_new.join("emitters"), "faber-emit-swift");
    let legacy_swift = write_executable(&faber_home.join("emitters"), "faber-emit-swift");

    // `current` points to 1.39.0, and `~/.faber/bin/faber` goes through `current`.
    symlink("toolchains/1.39.0", faber_home.join("current")).expect("current link");
    std::fs::create_dir_all(faber_home.join("bin")).expect("bin dir");
    let bin_faber = faber_home.join("bin/faber");
    symlink("../current/bin/faber", &bin_faber).expect("bin/faber link");
    let bin_old = faber_home.join("bin/faber-1.38.0");
    symlink("../toolchains/1.38.0/bin/faber", &bin_old).expect("bin/faber-1.38.0 link");

    // Invoking `faber` through `bin/faber` -> `current` selects 1.39.0's emitter.
    let active_dirs = search_dirs_from(Some(home), Some(&bin_faber), None, None);
    assert_eq!(
        discover_in("swift", &active_dirs).expect("discover 1.39.0"),
        std::fs::canonicalize(&new_swift).expect("canon new")
    );

    // Invoking `bin/faber-1.38.0` directly selects 1.38.0's emitter, NOT `current` or legacy.
    let old_dirs = search_dirs_from(Some(home), Some(&bin_old), None, None);
    assert_eq!(
        discover_in("swift", &old_dirs).expect("discover 1.38.0"),
        std::fs::canonicalize(&old_swift).expect("canon old")
    );
    assert_ne!(old_swift, legacy_swift);
    assert_eq!(
        std::fs::canonicalize(&old_bin).expect("canon old bin"),
        std::fs::canonicalize(&bin_old).expect("canon old link")
    );

    // A development link overrides every toolchain.
    let dev_swift = write_executable(&faber_home.join("development-links"), "faber-emit-swift");
    assert_eq!(
        discover_in("swift", &old_dirs).expect("dev link wins"),
        dev_swift
    );
}

#[cfg(unix)]
fn write_marker_executable(dir: &Path, name: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).expect("create dir");
    let path = dir.join(name);
    std::fs::write(
        &path,
        "#!/bin/sh\nprintf 'ran\\n' >> \"$FABER_TEST_MARKER\"\nexit 0\n",
    )
    .expect("write marker exe");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

#[cfg(unix)]
#[test]
fn registered_emitter_precedes_development_links_and_disk_plugins() {
    use faber_emitter_api::{EmitterError, EmitterPayload, EmitterRequest, InProcessEmitter};
    const CHILD: &str = "FABER_DISCOVERY_PRECEDENCE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(CHILD, "1")
            .env_remove("FABER_TOOLCHAIN_DIR")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    struct Fixture(&'static str);
    impl InProcessEmitter for Fixture {
        fn target(&self) -> &'static str {
            self.0
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            unreachable!()
        }
        fn execute(&self, _: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            unreachable!()
        }
    }
    static CUSTOM: Fixture = Fixture("discovery-precedence-fixture");
    static WASM: Fixture = Fixture("wasm");
    static WGSL: Fixture = Fixture("wgsl");
    static STABLEHLO: Fixture = Fixture("stablehlo");

    let tmp = TempDir::new("registered-precedence");
    let dev_dir = tmp.path().join(".faber/development-links");
    let disk_dir = tmp.path().join(".faber/emitters");
    let empty_path = tmp.path().join("empty-path");
    let marker = tmp.path().join("plugin-ran.marker");
    std::fs::create_dir_all(&empty_path).expect("empty path dir");

    for target in [
        "discovery-precedence-fixture",
        "wasm",
        "wat",
        "wgsl",
        "wgsl-text",
        "stablehlo",
        "xla",
    ] {
        let file = format!("faber-emit-{target}");
        write_marker_executable(&disk_dir, &file);
        write_marker_executable(&dev_dir, &file);
    }
    let ext_dev = write_marker_executable(&dev_dir, "faber-emit-external-dev-control");
    write_marker_executable(&disk_dir, "faber-emit-external-dev-control");
    let ext_disk = write_marker_executable(&disk_dir, "faber-emit-external-disk-control");

    // The child process isolates its environment and global registry from other tests.
    unsafe {
        std::env::set_var("HOME", tmp.path());
        std::env::set_var("PATH", &empty_path);
        std::env::set_var("FABER_TEST_MARKER", &marker);
    }
    for emitter in [&CUSTOM, &WASM, &WGSL, &STABLEHLO] {
        faber_emitter_api::register(emitter);
    }

    for (spelling, canonical) in [
        (
            "discovery-precedence-fixture",
            "discovery-precedence-fixture",
        ),
        ("wasm", "wasm"),
        ("wat", "wasm"),
        ("wgsl", "wgsl"),
        ("wgsl-text", "wgsl"),
        ("stablehlo", "stablehlo"),
        ("xla", "stablehlo"),
    ] {
        let resolved = super::discover(spelling).expect("registered target resolves");
        assert_eq!(resolved, super::in_process_path(canonical), "{spelling}");
        assert!(!resolved.exists(), "{spelling}");
    }
    assert_eq!(
        super::discover("external-dev-control").expect("external dev control"),
        ext_dev
    );
    assert_eq!(
        super::discover("external-disk-control").expect("external disk control"),
        ext_disk
    );

    let listed = super::discover_all_with(|_| false);
    for canonical in ["discovery-precedence-fixture", "wasm", "wgsl", "stablehlo"] {
        let matches: Vec<_> = listed
            .iter()
            .filter(|item| item.name == canonical)
            .collect();
        assert_eq!(matches.len(), 1, "{canonical} must appear once");
        assert_eq!(
            matches[0].path,
            super::in_process_path(canonical),
            "{canonical}"
        );
    }
    for alias in ["wat", "wgsl-text", "xla"] {
        assert!(
            listed.iter().all(|item| item.name != alias),
            "alias {alias} must de-dupe to canonical target"
        );
    }
    let dev_matches: Vec<_> = listed
        .iter()
        .filter(|item| item.name == "external-dev-control")
        .collect();
    assert_eq!(dev_matches.len(), 1);
    assert_eq!(dev_matches[0].path, ext_dev);
    let disk_matches: Vec<_> = listed
        .iter()
        .filter(|item| item.name == "external-disk-control")
        .collect();
    assert_eq!(disk_matches.len(), 1);
    assert_eq!(disk_matches[0].path, ext_disk);

    let filtered = super::discover_all_with(|name| name == "external-disk-control");
    assert!(
        filtered
            .iter()
            .all(|item| item.name != "external-disk-control")
    );
    assert_eq!(
        filtered
            .iter()
            .filter(|item| item.name == "discovery-precedence-fixture")
            .count(),
        1
    );

    assert!(
        !marker.exists(),
        "conflicting disk/dev-link binaries must not execute"
    );
}

#[test]
fn registered_runtime_assets_reach_build_directory() {
    use faber_emitter_api::{EmitterError, EmitterPayload, EmitterRequest, InProcessEmitter};
    struct Fixture;
    impl InProcessEmitter for Fixture {
        fn target(&self) -> &'static str {
            "runtime-assets-fixture"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            unreachable!()
        }
        fn execute(&self, _: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            unreachable!()
        }
        fn runtime_assets(&self) -> &'static [(&'static str, &'static str)] {
            &[
                ("browser.mjs", "browser"),
                ("core.mjs", "core"),
                ("host.mjs", "host"),
                ("tensor.mjs", "tensor"),
                ("vector.mjs", "vector"),
            ]
        }
    }
    faber_emitter_api::register(&Fixture);
    let dir = TempDir::new("runtime-assets-output");
    super::super::write_runtime_assets("runtime-assets-fixture", dir.path(), false).unwrap();
    for (name, contents) in Fixture.runtime_assets() {
        assert_eq!(
            std::fs::read_to_string(dir.path().join(name)).unwrap(),
            *contents
        );
    }
    std::fs::write(dir.path().join("browser.mjs"), "glue").unwrap();
    super::super::write_runtime_assets("runtime-assets-fixture", dir.path(), true).unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("browser.mjs")).unwrap(),
        "glue"
    );
}
