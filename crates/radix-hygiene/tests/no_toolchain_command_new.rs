//! Ratchet: the emit/lowering crates never spawn toolchains.
//!
//! cuda-ptx-build-flip D5 (OQ3 corrected default). Radix's emit/lowering
//! boundary is text-out: artifacts are emitted as source text and the product
//! build owns every toolchain invocation (`compile_nvvm_to_ptx` moved
//! product-side in D2+D3). A `Command::new` in the scanned set is either a
//! toolchain dependency leaking back onto the emit path or an accidental
//! regression.
//!
//! Scanned set — every non-test `src` file under workspace members named:
//!   - `radix-mir` / `radix-mir-*` — all MIR backends + runner
//!   - `radix-hir` / `radix-hir-*` — all HIR backends
//!   - `radix-codegen-shared`
//!
//! plus `crates/radix-module/src/codegen`.
//!
//! Allowlisted by policy (spawns are deliberate; entries only shrink):
//!   - `faber-leaf/src/process.rs` — the process leaf (`exec`/`captura`/shell)
//!     is a Faber language capability, not a toolchain dependency.
//!   - cfg(test) harness spawns — the scan's test-support convention excludes
//!     `test_support` files.
//!
//! Documented out of scope (non-emit spawn surfaces, deliberately unpinned):
//!   - `radix-module/src/llvm_host.rs` — toolchain discovery helper
//!     (llvm-config/llvm-as/clang), invoked from the faber GPU code compilers.
//!   - `crates/corpus-matrix` — corpus e2e harness (not an emit crate).
//!
//! `allowlisted_and_out_of_scope_surfaces_still_spawn` below asserts each
//! documented surface still contains its spawn so this documentation cannot
//! silently rot; the lists only shrink.

use radix_hygiene::{ScanConfig, collect_production_files, scan_command_new};
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_from(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join("crates/radix-hygiene/Cargo.toml").is_file())
        .map(Path::to_path_buf)
}

fn workspace() -> PathBuf {
    radix_hygiene::workspace_root().expect("locate the workspace for the ratchet")
}

#[test]
fn workspace_root_tracks_manifest_dir() {
    let root = workspace();
    assert!(root.join("Cargo.toml").is_file());
    let (roots, count) = scanned_roots(&root);
    assert!(count > 0);
    assert!(
        roots
            .iter()
            .any(|path| path == &root.join("crates/radix-hir/src"))
    );
}

#[test]
fn workspace_discovery_from_nested_directory() {
    let root = workspace();
    assert_eq!(
        workspace_from(&root.join("crates/radix-hygiene/tests")),
        Some(root)
    );
    assert_eq!(workspace_from(Path::new("/")), None);
}

#[test]
fn workspace_root_ignores_stale_manifest_dir() {
    let root = workspace();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "emit_crates_do_not_spawn_toolchains"])
        .current_dir(root.join("crates/radix-hygiene/tests"))
        .env(
            "CARGO_MANIFEST_DIR",
            root.join("stale/crates/radix-hygiene"),
        )
        .output()
        .expect("run the workspace scan test from the test directory");
    assert!(
        output.status.success(),
        "child test failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
}

#[test]
fn ratchet_resolves_with_stale_or_missing_runtime_manifest() {
    const CHILD: &str = "HYGIENE_RATCHET_ROOT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let root = workspace();
        let expected = std::env::current_dir()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        assert_eq!(root, expected);
        let (roots, count) = scanned_roots(&root);
        assert!(
            count > 0
                && roots
                    .iter()
                    .any(|p| p == &root.join("crates/radix-hir/src") && p.is_dir())
        );
        return;
    }
    let alternate =
        std::env::temp_dir().join(format!("hygiene-ratchet-alternate-{}", std::process::id()));
    let alternate_manifest = alternate.join("crates/radix-hygiene");
    fs::create_dir_all(&alternate_manifest).unwrap();
    fs::write(alternate.join("Cargo.toml"), "[workspace]\n").unwrap();
    fs::write(
        alternate_manifest.join("Cargo.toml"),
        "[package]\nname = \"radix-hygiene\"\n",
    )
    .unwrap();
    for mode in 0..3 {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "ratchet_resolves_with_stale_or_missing_runtime_manifest",
            ])
            .env(CHILD, "1");
        if mode == 0 {
            child.env(
                "CARGO_MANIFEST_DIR",
                "/nonexistent/radix/crates/radix-hygiene",
            );
        } else if mode == 1 {
            child.env_remove("CARGO_MANIFEST_DIR");
        } else {
            child.env("CARGO_MANIFEST_DIR", &alternate_manifest);
        }
        assert!(
            child
                .status()
                .expect("run ratchet root regression")
                .success()
        );
    }
    fs::remove_dir_all(alternate).unwrap();
}

/// Discover emit/lowering package roots from the workspace manifests' membership,
/// not a second hand-maintained crate list.
fn scanned_roots(workspace: &Path) -> (Vec<PathBuf>, usize) {
    let members = radix_hygiene::workspace_members(workspace)
        .expect("read the workspace members from the manifests");
    let mut roots: Vec<PathBuf> = members
        .iter()
        .filter(|member| {
            let name = member.name.as_str();
            name == "radix-mir"
                || name.starts_with("radix-mir-")
                || name == "radix-hir"
                || name.starts_with("radix-hir-")
                || name == "radix-codegen-shared"
        })
        .map(|member| member.dir.join("src"))
        .collect();
    roots.push(
        workspace
            .join("crates")
            .join("radix-module")
            .join("src")
            .join("codegen"),
    );
    (roots, members.len())
}

#[test]
fn workspace_uses_runtime_manifest_directory() {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = workspace();
    assert_eq!(root.join("crates/radix-hygiene"), manifest);
    assert!(root.join("Cargo.toml").is_file());
    let (roots, _) = scanned_roots(&root);
    assert!(
        roots
            .iter()
            .any(|path| path == &root.join("crates/radix-mir/src"))
    );
}

#[test]
fn workspace_root_is_the_current_checkout() {
    let root = workspace();
    assert_eq!(
        root,
        workspace_from(&std::env::current_dir().unwrap()).unwrap()
    );
    let manifest =
        fs::read_to_string(root.join("Cargo.toml")).expect("read the current workspace manifest");
    assert!(manifest.contains("[workspace]"));
    assert!(root.join("crates/radix-hygiene/Cargo.toml").is_file());
    let (roots, count) = scanned_roots(&root);
    assert!(count > 0);
    assert!(
        roots
            .iter()
            .any(|path| path == &root.join("crates/radix-hir/src"))
    );
    assert!(
        roots
            .iter()
            .any(|path| path.ends_with("crates/radix-mir/src") && path.is_dir())
    );
}

#[test]
fn emit_crates_do_not_spawn_toolchains() {
    let workspace = workspace();
    let (source_roots, workspace_member_count) = scanned_roots(&workspace);
    eprintln!(
        "workspace members: {workspace_member_count}; emit/lowering roots: {}",
        source_roots.len() - 1
    );
    let config = ScanConfig {
        source_roots,
        exclude_path_suffixes: vec![],
        subtract_self_expect: true,
        check_companion_convention: false,
    };
    let files = collect_production_files(&config);
    let spawns = scan_command_new(&files);

    assert!(
        spawns.is_empty(),
        "emit/lowering crates must not spawn toolchains; found {}:\n{}",
        spawns.len(),
        spawns
            .iter()
            .map(|spawn| format!(
                "  {}:{}",
                display_relative(&workspace, &spawn.path),
                spawn.line
            ))
            .collect::<Vec<_>>()
            .join("\n"),
    );
}

/// Every allowlisted / out-of-scope surface documented above must still
/// contain its `Command::new`; otherwise its entry is stale and should be
/// removed from this ratchet, not kept as decoration.
#[test]
fn allowlisted_and_out_of_scope_surfaces_still_spawn() {
    let workspace = workspace();
    let full_tree = workspace.join("crates/radix-hir-rust").is_dir();
    for rel in [
        "crates/faber-leaf/src/process.rs",
        "crates/radix-module/src/llvm_host.rs",
    ] {
        let path = workspace.join(rel);
        // The public export ships a subset of files and no private crates.
        // There an absent surface is policy, not a stale entry; in the full
        // tree every listed file must exist.
        if !full_tree && !path.exists() {
            continue;
        }
        let content = fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {rel}: {err}"));
        let scrubbed = radix_hygiene::scrub_rust_source(&content);
        assert!(
            scrubbed.contains("Command::new"),
            "{rel} is documented as an allowlisted/out-of-scope spawn surface \
             but no longer contains Command::new; remove its entry from this ratchet",
        );
    }
}

fn display_relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/")
}
