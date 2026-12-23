use super::*;
use std::sync::OnceLock;

fn embedded_runtime_entries() -> &'static [(String, Vec<u8>)] {
    static ENTRIES: OnceLock<Vec<(String, Vec<u8>)>> = OnceLock::new();
    ENTRIES.get_or_init(|| {
        let mut out = Vec::new();
        for_each_embedded_runtime_entry(|relative, bytes| {
            out.push((relative.to_owned(), bytes.to_vec()));
            Ok(())
        })
        .expect("decode embedded runtime archive");
        out
    })
}

fn has(path: &str) -> bool {
    embedded_runtime_entries()
        .iter()
        .any(|(relative, _)| relative == path)
}

/// The in-tree Rust runtime manifest. `build.rs` embeds a runtime root only
/// when the tree has it (a checkout without the target runtimes has none).
fn in_tree_rust_runtime() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/rust/Cargo.toml")
}

#[test]
fn table_carries_runtime_and_host_abi_manifests() {
    assert_eq!(
        has("runtime/rust/Cargo.toml"),
        in_tree_rust_runtime().is_file()
    );
    assert!(has("crates/radix-abi/Cargo.toml"));
    assert!(
        embedded_runtime_entries()
            .iter()
            .all(|(relative, _)| !relative.contains("/target/")
                && !relative.contains("node_modules"))
    );
}

#[test]
fn embedded_root_materializes_once_and_matches_in_tree_sources() {
    let cache = tempfile::tempdir().expect("tempdir");
    // An explicit cache directory, not the process-wide env var: other tests
    // resolve the runtime concurrently and must not see this temp dir.
    let root = embedded_runtime_root_in(cache.path()).expect("embedded root");
    let in_tree = in_tree_rust_runtime();
    // Same readiness probe `runtime_sources::is_support_runtime_root` uses, inlined
    // because that module is gated on backend features and this test is not.
    assert_eq!(
        root.join("runtime/rust/Cargo.toml").is_file(),
        in_tree.is_file()
    );
    if in_tree.is_file() {
        assert_eq!(
            fs::read(root.join("runtime/rust/Cargo.toml")).expect("extracted"),
            fs::read(in_tree).expect("in-tree"),
        );
    }
    assert!(root.join("crates/radix-abi/Cargo.toml").is_file());

    assert!(
        !root.join("native/norma").exists(),
        "Norma must remain in memory"
    );

    let marker = root.join(COMPLETE_MARKER);
    let before = fs::metadata(&marker)
        .and_then(|m| m.modified())
        .expect("mtime");
    let again = embedded_runtime_root_in(cache.path()).expect("second call");
    assert_eq!(again, root);
    let after = fs::metadata(&marker)
        .and_then(|m| m.modified())
        .expect("mtime");
    assert_eq!(before, after, "second call must not rewrite the extraction");
}

/// A materialized runtime root is not the radix workspace, so an embedded
/// crate that inherits workspace keys (`lints.workspace = true`, `version.workspace`)
/// fails to load there: cargo cannot find the workspace root. That broke every
/// released native build (radix-abi). Only a crate that is its own
/// workspace root (`[workspace]`) may inherit.
#[test]
fn embedded_manifests_inherit_nothing_from_the_radix_workspace() {
    let offenders: Vec<&str> = embedded_runtime_entries()
        .iter()
        .filter(|(relative, _)| relative.ends_with("Cargo.toml"))
        .filter(|(_, bytes)| {
            let text = String::from_utf8_lossy(bytes);
            let own_root = text.lines().any(|line| line.trim() == "[workspace]");
            let inherits = text.lines().any(|line| {
                let line = line.split('#').next().unwrap_or("").replace(' ', "");
                line.contains("workspace=true") || line.contains(".workspace=true")
            });
            inherits && !own_root
        })
        .map(|(relative, _)| relative.as_str())
        .collect();
    assert!(
        offenders.is_empty(),
        "embedded manifests inherit from a workspace the materialized root lacks: {offenders:?}"
    );
}

#[test]
fn embedded_norma_bundle_contains_interfaces_sources_and_locales() {
    let bundle = stdlib_bundle();
    for name in ["console", "json", "fs"] {
        let module = bundle.modules.get(name).expect("embedded Norma module");
        assert!(!module.source.is_empty());
        assert!(module.decode_hir().is_some());
    }
    assert!(bundle.locales.contains_key("la"));
    assert!(
        embedded_runtime_entries()
            .iter()
            .all(|(path, _)| !path.starts_with("native/norma/"))
    );
}

#[test]
fn try_embedded_runtime_root_in_reports_unwritable_cache_dir_and_io_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    // A regular file at the parent path blocks `create_dir_all` on every platform
    // (including when tests run as root where `chmod 555` remains writable).
    let blocked_root = dir.path().join("blocked");
    fs::write(&blocked_root, b"not a directory").expect("write blocker file");
    let cache_dir = blocked_root.join(".cache").join("faber");

    let err = try_embedded_runtime_root_in(&cache_dir)
        .expect_err("uncreatable cache parent must return EmbeddedRuntimeError");
    assert_eq!(err.cache_dir, cache_dir);
    assert!(
        !err.source.to_string().is_empty(),
        "I/O error must be non-empty"
    );
}

#[cfg(unix)]
#[test]
fn try_embedded_runtime_root_in_reports_permission_denied_for_readonly_home() {
    use std::os::unix::fs::PermissionsExt;

    struct RestorePermissions(PathBuf);
    impl Drop for RestorePermissions {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let ro_home = dir.path().join("ro-home");
    fs::create_dir(&ro_home).expect("mkdir ro-home");
    fs::set_permissions(&ro_home, fs::Permissions::from_mode(0o555)).expect("chmod 555");
    let _restore = RestorePermissions(ro_home.clone());

    // Skip only when running with privileges that bypass 0555 directory permissions (e.g. root).
    if fs::create_dir(ro_home.join(".probe")).is_ok() {
        let _ = fs::remove_dir(ro_home.join(".probe"));
        return;
    }

    let cache_dir = ro_home.join(".cache").join("faber");
    let err = try_embedded_runtime_root_in(&cache_dir)
        .expect_err("read-only HOME must fail embedded extraction");
    assert_eq!(err.cache_dir, cache_dir);
    assert_eq!(err.source.kind(), io::ErrorKind::PermissionDenied);
}
