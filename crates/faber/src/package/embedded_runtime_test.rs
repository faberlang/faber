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

    // Norma travels with the binary: a relocated root (a temp cache, no
    // checkout) carries the locale packs and manifests the library resolver
    // reads, byte-identical to the build tree, plus `native/norma/src` modules
    // as the stamped copies `build.rs` precompiled for this build (the
    // tracked sources are never embedded or mutated).
    assert!(root.starts_with(cache.path()));
    for norma in ["faber.toml", "cista.toml", "locale/en/pack.toml"] {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../native/norma")
            .join(norma);
        assert_eq!(
            fs::read(root.join("native/norma").join(norma)).expect("extracted norma"),
            fs::read(source).expect("in-tree norma"),
            "native/norma/{norma}"
        );
    }
    let extracted_fs = fs::read(root.join("native/norma/src/fs.fab")).expect("extracted norma");
    assert_eq!(
        extracted_fs,
        fs::read(stamped_norma_src().join("fs.fab")).expect("stamped norma copy"),
        "native/norma/src/fs.fab must materialize from the build's stamped copy"
    );
    assert!(
        contains_marker(&extracted_fs, HIR_STAMP_MARKER),
        "materialized native/norma/src/fs.fab must carry a stamped +++ sexp hir section"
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

/// Marker a fresh `+++ sexp hir` section carries once the precompiler spliced
/// its freshness stamp into it; the tracked sources never have one.
const HIR_STAMP_MARKER: &[u8] = b"+++ sexp hir sha256:";
/// Marker a precompiler-appended `+++ sexp mir` section carries.
const MIR_STAMP_MARKER: &[u8] = b"+++ sexp mir sha256:";

/// Whether `bytes` contains `marker` as a byte window.
fn contains_marker(bytes: &[u8], marker: &[u8]) -> bool {
    bytes.windows(marker.len()).any(|window| window == marker)
}

/// The directory where `build.rs::precompile_embedded_norma` wrote the stamped
/// copies of `native/norma/src` for this exact compilation: `env!("OUT_DIR")` in
/// the lib test target is the same directory the build script ran with.
fn stamped_norma_src() -> PathBuf {
    Path::new(env!("OUT_DIR"))
        .join("norma-precompiled")
        .join("src")
}

/// Collect `native/norma/src`-relative table paths of every stamped `.fab` copy.
fn stamped_norma_relatives(dir: &Path, root: &Path, out: &mut Vec<String>) {
    for entry in fs::read_dir(dir).expect("read stamped norma src") {
        let path = entry.expect("read stamped norma entry").path();
        if path.is_dir() {
            stamped_norma_relatives(&path, root, out);
        } else if path.extension().is_some_and(|ext| ext == "fab") {
            let relative = path
                .strip_prefix(root)
                .expect("stamped copy under norma src")
                .to_string_lossy()
                .replace('\\', "/");
            out.push(format!("native/norma/src/{relative}"));
        }
    }
}

/// `build.rs` substitutes stamped OUT_DIR copies for the tracked
/// `native/norma/src/**/*.fab` sources when it builds `EMBEDDED_RUNTIME`: the
/// embedded `native/norma/src` set is exactly the build's precompiled set, each
/// entry is byte-identical to the copy the build wrote for this compilation,
/// and every entry carries the stamped `+++ sexp hir sha256:` marker the
/// tracked sources never have. Embedding the unstamped tracked bytes, or
/// dropping one stamped module from the table, fails here. Freshness is
/// pinned by the section markers and by equality with the build's own output,
/// never by a hardcoded digest that every Norma edit would break.
#[test]
fn embedded_norma_src_entries_are_the_builds_stamped_copies() {
    let stamped_root = stamped_norma_src();
    let mut stamped = Vec::new();
    stamped_norma_relatives(&stamped_root, &stamped_root, &mut stamped);
    stamped.sort();

    let mut embedded: Vec<String> = embedded_runtime_entries()
        .iter()
        .filter(|(relative, _)| {
            relative.starts_with("native/norma/src/") && relative.ends_with(".fab")
        })
        .map(|(relative, _)| relative.clone())
        .collect();
    embedded.sort();
    assert_eq!(
        embedded, stamped,
        "embedded native/norma/src set must be exactly the build's stamped set"
    );

    let mut mir_entries = 0usize;
    for relative in &embedded {
        let bytes = embedded_runtime_entries()
            .iter()
            .find(|(entry, _)| entry == relative)
            .map(|(_, bytes)| bytes.as_slice())
            .expect("embedded norma entry");
        let stamped_bytes = fs::read(
            stamped_root.join(
                relative
                    .strip_prefix("native/norma/src/")
                    .expect("norma src prefix"),
            ),
        )
        .expect("read stamped norma copy");
        assert_eq!(
            bytes,
            stamped_bytes.as_slice(),
            "{relative} must embed the build's stamped copy, not the tracked source"
        );
        assert!(
            contains_marker(bytes, HIR_STAMP_MARKER),
            "{relative} must carry a stamped +++ sexp hir section"
        );
        if contains_marker(bytes, MIR_STAMP_MARKER) {
            mir_entries += 1;
        }
    }
    assert!(
        mir_entries >= 1,
        "plain-host eligible norma modules must carry stamped +++ sexp mir sections"
    );

    // The console closure pins the materialized Norma by name: every one of
    // console/fault/sink/value exists with fresh hir, and per-module mir
    // presence derives from the build's own stamped copy — the plain-host
    // rule keeps console HIR-only today while fault/sink/value carry mir.
    for name in ["console.fab", "fault.fab", "sink.fab", "value.fab"] {
        let relative = format!("native/norma/src/{name}");
        let stamped_bytes = fs::read(stamped_root.join(name)).expect("read stamped norma copy");
        let bytes = embedded_runtime_entries()
            .iter()
            .find(|(entry, _)| entry == &relative)
            .map(|(_, bytes)| bytes.as_slice())
            .expect("embedded console-closure entry");
        assert!(
            contains_marker(bytes, HIR_STAMP_MARKER),
            "{relative} must carry a stamped +++ sexp hir section"
        );
        assert_eq!(
            contains_marker(bytes, MIR_STAMP_MARKER),
            contains_marker(&stamped_bytes, MIR_STAMP_MARKER),
            "{relative} +++ sexp mir presence must match the build's plain-host stamping"
        );
    }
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
