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

#[test]
fn pass_search_dirs_follow_versioned_toolchain_precedence() {
    let home = Path::new("/home/tester");
    let exe = Path::new("/home/tester/.faber/toolchains/1.38.0/bin/faber");
    let tc = Path::new("/home/tester/.faber/toolchains/edge-pass");
    let path_env =
        std::env::join_paths([Path::new("/usr/local/bin"), Path::new("/opt/bin")]).expect("path");

    let dirs =
        super::pass_search_dirs_from(Some(home), Some(exe), Some(tc), Some(path_env.as_os_str()));

    assert_eq!(
        dirs,
        vec![
            PathBuf::from("/home/tester/.faber/development-links"),
            PathBuf::from("/home/tester/.faber/toolchains/edge-pass/passes"),
            PathBuf::from("/home/tester/.faber/toolchains/1.38.0/passes"),
            PathBuf::from("/home/tester/.faber/current/passes"),
            PathBuf::from("/home/tester/.faber/passes"),
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/opt/bin"),
        ]
    );
}

#[test]
fn pass_discovery_rejects_invalid_and_path_like_names() {
    let tmp = TempDir::new("pass-invalid-names");
    let dir = tmp.path();
    let dirs = [dir.to_path_buf()];

    for invalid in [
        "", "../foo", "a/b", "a\\b", ".hidden", "foo.bar", "foo bar", "café",
    ] {
        let err = super::discover_pass_in(invalid, &dirs).expect_err("invalid pass name");
        assert!(err.contains("invalid pass name"), "{invalid}: {err}");
        let global_err = super::discover_pass(invalid).expect_err("invalid pass name");
        assert!(
            global_err.contains("invalid pass name"),
            "{invalid}: {global_err}"
        );
    }

    // Valid uppercase/digits/dashes/underscores are accepted by `valid_name`.
    #[cfg(unix)]
    {
        let upper = write_executable(dir, "faber-pass-My_Pass_2");
        write_executable(dir, "faber-pass-bad.name");
        write_executable(dir, "faber-pass-");
        assert_eq!(
            super::discover_pass_in("My_Pass_2", &dirs).expect("uppercase pass"),
            upper
        );
        let listed = super::discover_all_passes_in(&dirs);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "My_Pass_2");
        assert_eq!(listed[0].path, upper);
    }
}

#[cfg(unix)]
#[test]
fn pass_discovery_skips_nonexecutables_and_directories_and_does_not_execute() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("pass-nonexec");
    let high = tmp.path().join("high");
    let low = tmp.path().join("low");
    std::fs::create_dir_all(&high).expect("create high");
    std::fs::create_dir_all(&low).expect("create low");

    let nonexec = high.join("faber-pass-shadowed");
    std::fs::write(&nonexec, "#!/bin/sh\nexit 0\n").expect("write nonexec");
    std::fs::set_permissions(&nonexec, std::fs::Permissions::from_mode(0o644)).expect("chmod 644");

    let only_nonexec = high.join("faber-pass-only-nonexec");
    std::fs::write(&only_nonexec, "#!/bin/sh\nexit 0\n").expect("write only nonexec");
    std::fs::set_permissions(&only_nonexec, std::fs::Permissions::from_mode(0o644))
        .expect("chmod 644");

    let dir_named_like_pass = high.join("faber-pass-is-dir");
    std::fs::create_dir_all(&dir_named_like_pass).expect("create dir");
    std::fs::set_permissions(&dir_named_like_pass, std::fs::Permissions::from_mode(0o755))
        .expect("chmod 755 dir");

    let fallback = write_executable(&low, "faber-pass-shadowed");
    let dirs = [high, low];

    assert_eq!(
        super::discover_pass_in("shadowed", &dirs).expect("executable fallback wins"),
        fallback
    );
    assert!(super::discover_pass_in("only-nonexec", &dirs).is_err());
    assert!(super::discover_pass_in("is-dir", &dirs).is_err());

    let listed = super::discover_all_passes_in(&dirs);
    assert_eq!(
        listed,
        vec![super::Discovered {
            name: "shadowed".to_owned(),
            path: fallback,
        }]
    );
}

#[cfg(unix)]
#[test]
fn pass_discovery_uses_exact_names_no_aliases_and_no_emitter_fallback() {
    let tmp = TempDir::new("pass-exact-no-fallback");
    let dir = tmp.path();

    let wat = write_executable(dir, "faber-pass-wat");
    let wasm = write_executable(dir, "faber-pass-wasm");
    let ts_pass = write_executable(dir, "faber-pass-ts");
    let shared_pass = write_executable(dir, "faber-pass-shared");
    let shared_emit = write_executable(dir, "faber-emit-shared");
    let emit_only = write_executable(dir, "faber-emit-rust");
    let pass_only = write_executable(dir, "faber-pass-passonly");
    let dirs = [dir.to_path_buf()];

    assert_eq!(super::discover_pass_in("wat", &dirs).expect("wat"), wat);
    assert_eq!(super::discover_pass_in("wasm", &dirs).expect("wasm"), wasm);
    assert_eq!(super::discover_pass_in("ts", &dirs).expect("ts"), ts_pass);
    assert!(
        super::discover_pass_in("typescript", &dirs).is_err(),
        "pass discovery must not alias typescript -> ts"
    );
    assert!(
        super::discover_pass_in("wgsl-text", &dirs).is_err(),
        "pass discovery must not alias wgsl-text -> wgsl"
    );
    assert!(
        super::discover_pass_in("rust", &dirs).is_err(),
        "pass discovery must never fall back to faber-emit-rust"
    );
    assert_eq!(
        super::discover_pass_in("shared", &dirs).expect("shared pass"),
        shared_pass
    );
    assert_eq!(
        discover_in("shared", &dirs).expect("shared emitter"),
        shared_emit
    );
    assert_eq!(discover_in("rust", &dirs).expect("rust emitter"), emit_only);
    assert!(
        discover_in("passonly", &dirs).is_err(),
        "emitter discovery must never fall back to faber-pass-*"
    );

    let listed_passes = super::discover_all_passes_in(&dirs);
    let pass_names: Vec<&str> = listed_passes
        .iter()
        .map(|item| item.name.as_str())
        .collect();
    assert!(pass_names.contains(&"wat"));
    assert!(pass_names.contains(&"wasm"));
    assert!(pass_names.contains(&"ts"));
    assert!(pass_names.contains(&"shared"));
    assert!(pass_names.contains(&"passonly"));
    assert!(!pass_names.contains(&"rust"));
    for item in &listed_passes {
        assert_eq!(
            super::discover_pass_in(&item.name, &dirs).expect("listing agrees with select"),
            item.path
        );
    }

    let listed_emitters = super::discover_all_in_with(&dirs, |_| false);
    assert_eq!(
        listed_emitters
            .iter()
            .find(|item| item.name == "shared")
            .map(|item| &item.path),
        Some(&shared_emit)
    );
    assert!(listed_emitters.iter().all(|item| item.name != "passonly"));
    let _ = pass_only;
}

#[cfg(unix)]
#[test]
fn pass_discovery_full_precedence_shadowing_and_listing_agreement() {
    use faber_emitter_api::{
        EmitterError, EmitterPayload, EmitterRequest, InProcessEmitter, InProcessPass, PassOutput,
        PassRequest,
    };

    struct LinkedPass(&'static str);
    impl InProcessPass for LinkedPass {
        fn name(&self) -> &'static str {
            self.0
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            unreachable!()
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            unreachable!()
        }
    }

    struct SharedNameEmitter;
    impl InProcessEmitter for SharedNameEmitter {
        fn target(&self) -> &'static str {
            "shared-inproc"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            unreachable!()
        }
        fn execute(&self, _: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            unreachable!()
        }
    }

    static LINKED_SHADOW: LinkedPass = LinkedPass("linked-pass");
    static LINKED_SHARED: LinkedPass = LinkedPass("shared-inproc");
    static SHARED_EMITTER: SharedNameEmitter = SharedNameEmitter;

    const CHILD: &str = "FABER_PASS_DISCOVERY_PRECEDENCE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(CHILD, "1")
            .env_remove("FABER_TOOLCHAIN_DIR")
            .env_remove("FABER_BARE_PLUGIN_DIR")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let tmp = TempDir::new("pass-full-precedence");
    let home = tmp.path().join("home");
    let faber_home = home.join(".faber");
    let dev_dir = faber_home.join("development-links");
    let tc_dir = faber_home.join("toolchains/edge-tc");
    let tc_passes = tc_dir.join("passes");
    let cur_passes = faber_home.join("current/passes");
    let flat_passes = faber_home.join("passes");
    let path_dir = tmp.path().join("bin");
    let cwd_dir = tmp.path().join("project-local");
    let marker = tmp.path().join("pass-ran.marker");

    for dir in [
        &dev_dir,
        &tc_passes,
        &cur_passes,
        &flat_passes,
        &path_dir,
        &cwd_dir,
    ] {
        std::fs::create_dir_all(dir).expect("create dir");
    }

    // Populate cascading overrides from lowest to highest disk tier.
    // 1. linked-pass exists in all disk tiers, but in-process must win without executing any.
    for dir in [&dev_dir, &tc_passes, &cur_passes, &flat_passes, &path_dir] {
        write_marker_executable(dir, "faber-pass-linked-pass");
        write_marker_executable(dir, "faber-pass-shared-inproc");
    }
    // 2. dev-wins exists in dev_dir + all lower tiers.
    let dev_wins = write_marker_executable(&dev_dir, "faber-pass-dev-wins");
    for dir in [&tc_passes, &cur_passes, &flat_passes, &path_dir] {
        write_marker_executable(dir, "faber-pass-dev-wins");
    }
    // 3. tc-wins exists in tc_passes + current + flat + PATH.
    let tc_wins = write_marker_executable(&tc_passes, "faber-pass-tc-wins");
    for dir in [&cur_passes, &flat_passes, &path_dir] {
        write_marker_executable(dir, "faber-pass-tc-wins");
    }
    // 4. current-wins exists in current + flat + PATH.
    let cur_wins = write_marker_executable(&cur_passes, "faber-pass-current-wins");
    for dir in [&flat_passes, &path_dir] {
        write_marker_executable(dir, "faber-pass-current-wins");
    }
    // 5. flat-wins exists in flat + PATH.
    let flat_wins = write_marker_executable(&flat_passes, "faber-pass-flat-wins");
    write_marker_executable(&path_dir, "faber-pass-flat-wins");
    // 6. path-wins exists only in PATH.
    let path_wins = write_marker_executable(&path_dir, "faber-pass-path-wins");
    // 7. Project-local executable in CWD must never be discovered implicitly.
    write_marker_executable(&cwd_dir, "faber-pass-project-local");
    write_marker_executable(&cwd_dir.join("passes"), "faber-pass-project-local");

    std::env::set_current_dir(&cwd_dir).expect("chdir");
    unsafe {
        std::env::set_var("HOME", &home);
        std::env::set_var("FABER_TOOLCHAIN_DIR", &tc_dir);
        std::env::set_var("PATH", &path_dir);
        std::env::set_var("FABER_TEST_MARKER", &marker);
    }

    faber_emitter_api::register_pass(&LINKED_SHADOW);
    faber_emitter_api::register_pass(&LINKED_SHARED);
    faber_emitter_api::register(&SHARED_EMITTER);

    assert_eq!(
        super::discover_pass("linked-pass").expect("linked pass"),
        super::in_process_pass_path("linked-pass")
    );
    assert_eq!(
        super::discover_pass("shared-inproc").expect("shared pass"),
        super::in_process_pass_path("shared-inproc")
    );
    assert_eq!(
        super::discover("shared-inproc").expect("shared emitter"),
        super::in_process_path("shared-inproc")
    );
    assert!(super::in_process_pass(&super::in_process_pass_path("shared-inproc")).is_some());
    assert!(super::in_process_emitter(&super::in_process_pass_path("shared-inproc")).is_none());
    assert!(super::in_process_emitter(&super::in_process_path("shared-inproc")).is_some());
    assert!(super::in_process_pass(&super::in_process_path("shared-inproc")).is_none());

    assert_eq!(super::discover_pass("dev-wins").expect("dev"), dev_wins);
    assert_eq!(super::discover_pass("tc-wins").expect("tc"), tc_wins);
    assert_eq!(
        super::discover_pass("current-wins").expect("current"),
        cur_wins
    );
    assert_eq!(super::discover_pass("flat-wins").expect("flat"), flat_wins);
    assert_eq!(super::discover_pass("path-wins").expect("path"), path_wins);
    assert!(super::discover_pass("project-local").is_err());

    let listed = super::discover_all_passes();
    for (name, expected_path) in [
        ("linked-pass", super::in_process_pass_path("linked-pass")),
        (
            "shared-inproc",
            super::in_process_pass_path("shared-inproc"),
        ),
        ("dev-wins", dev_wins),
        ("tc-wins", tc_wins),
        ("current-wins", cur_wins),
        ("flat-wins", flat_wins),
        ("path-wins", path_wins),
    ] {
        let matches: Vec<_> = listed.iter().filter(|item| item.name == name).collect();
        assert_eq!(matches.len(), 1, "{name} must appear once: {listed:?}");
        assert_eq!(matches[0].path, expected_path, "{name}");
        assert_eq!(
            super::discover_pass(name).expect("discover_pass agrees"),
            matches[0].path
        );
    }
    assert!(listed.iter().all(|item| item.name != "project-local"));
    assert!(
        !marker.exists(),
        "discovery must only inspect the filesystem and never execute pass binaries"
    );
}

#[cfg(unix)]
#[test]
fn pass_discovery_preserves_bare_fixture_and_bootstrap_restriction_modes() {
    const MODE_ENV: &str = "FABER_PASS_MODE_CHILD";
    if let Some(mode) = std::env::var_os(MODE_ENV) {
        let tmp = TempDir::new("pass-modes");
        let home = tmp.path().join("home");
        let bare_dir = tmp.path().join("bare-fixtures");
        let passes_dir = home.join(".faber/passes");
        let emitters_dir = home.join(".faber/emitters");
        let empty_path = tmp.path().join("empty-path");
        std::fs::create_dir_all(&empty_path).expect("empty path");

        let dev_links = home.join(".faber/development-links");
        let bare_pass = write_executable(&bare_dir, "faber-pass-fixture");
        let dev_pass = write_executable(&dev_links, "faber-pass-fixture");
        let _disk_pass = write_executable(&passes_dir, "faber-pass-fixture");
        let disk_only_pass = write_executable(&passes_dir, "faber-pass-user");
        let bare_rust = write_executable(&bare_dir, "faber-emit-rust");
        write_executable(&emitters_dir, "faber-emit-rust");
        write_executable(&emitters_dir, "faber-emit-wasm");

        unsafe {
            std::env::set_var("HOME", &home);
            std::env::set_var("PATH", &empty_path);
            std::env::set_var("FABER_BARE_PLUGIN_DIR", &bare_dir);
        }

        if mode == "bare" {
            super::restrict_first_party_targets(&[]);
            // Bare mode picks up FABER_BARE_PLUGIN_DIR ahead of development-links and ~/.faber/passes.
            assert_eq!(
                super::discover_pass("fixture").expect("bare pass"),
                bare_pass
            );
            assert_eq!(
                super::discover_pass("user").expect("user pass in bare mode"),
                disk_only_pass
            );
            let listed = super::discover_all_passes();
            assert_eq!(
                listed
                    .iter()
                    .find(|item| item.name == "fixture")
                    .map(|i| &i.path),
                Some(&bare_pass)
            );
            assert_eq!(
                listed
                    .iter()
                    .find(|item| item.name == "user")
                    .map(|i| &i.path),
                Some(&disk_only_pass)
            );
            // Emitter bare restrictions stay unchanged.
            assert_eq!(super::discover("rust").expect("bare rust"), bare_rust);
            assert!(super::discover("wasm").is_err());
        } else if mode == "bootstrap" {
            super::restrict_first_party_targets(&["rust"]);
            // Bootstrap mode ignores FABER_BARE_PLUGIN_DIR; development-links wins ahead of ~/.faber/passes.
            assert_eq!(
                super::discover_pass("fixture")
                    .expect("development-links pass wins when bare dir ignored"),
                dev_pass
            );
            let listed = super::discover_all_passes();
            assert_eq!(
                listed
                    .iter()
                    .find(|item| item.name == "fixture")
                    .map(|i| &i.path),
                Some(&dev_pass)
            );
            assert!(super::discover("wasm").is_err());
        } else {
            panic!("unexpected mode");
        }
        return;
    }

    for mode in ["bare", "bootstrap"] {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(MODE_ENV, mode)
            .env_remove("FABER_TOOLCHAIN_DIR")
            .status()
            .unwrap();
        assert!(status.success(), "child mode {mode} failed");
    }
}

#[cfg(windows)]
#[test]
fn windows_pass_discovery_and_listing_accept_exe_suffix() {
    let tmp = TempDir::new("win-pass");
    let high = tmp.path().join("high");
    let low = tmp.path().join("low");
    std::fs::create_dir_all(&high).expect("create high");
    std::fs::create_dir_all(&low).expect("create low");

    let exe_path = high.join("faber-pass-winmock.exe");
    std::fs::write(&exe_path, b"mock").expect("write exe");
    std::fs::write(high.join("faber-pass-winmock"), b"unsuffixed").expect("write unsuffixed");
    std::fs::write(low.join("faber-pass-winmock.exe"), b"low").expect("write low exe");
    let low_only = low.join("faber-pass-lowonly.exe");
    std::fs::write(&low_only, b"lowonly").expect("write lowonly");

    let dirs = [high, low];
    assert_eq!(
        super::discover_pass_in("winmock", &dirs).expect("winmock"),
        exe_path
    );
    assert_eq!(
        super::discover_pass_in("lowonly", &dirs).expect("lowonly"),
        low_only
    );
    let listed = super::discover_all_passes_in(&dirs);
    assert!(
        listed
            .iter()
            .any(|plugin| plugin.name == "winmock" && plugin.path == exe_path)
    );
    assert!(
        listed
            .iter()
            .any(|plugin| plugin.name == "lowonly" && plugin.path == low_only)
    );
}
