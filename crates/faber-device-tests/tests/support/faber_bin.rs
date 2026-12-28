use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// Locate (and, when invoked via `cargo test` or missing on disk, build once)
/// the workspace `faber` binary matching this test executable's target profile.
pub fn faber_bin() -> &'static Path {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        if let Some(explicit) = std::env::var_os("CARGO_BIN_EXE_faber-bare") {
            let path = PathBuf::from(explicit);
            if path.is_file() {
                return path;
            }
        }

        let current_exe = std::env::current_exe().expect("locate current test executable");
        let deps_dir = current_exe
            .parent()
            .expect("test executable lives under target/<profile>/deps");
        let profile_dir = deps_dir
            .parent()
            .expect("deps directory lives under target/<profile>");
        let bin_name = format!("faber-bare{}", std::env::consts::EXE_SUFFIX);
        let candidate = profile_dir.join(&bin_name);

        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("locate workspace root from CARGO_MANIFEST_DIR");
        let cargo =
            std::env::var_os("CARGO").map_or_else(|| PathBuf::from(env!("CARGO")), PathBuf::from);

        // Always invoke `cargo build` once per test-binary process for `faber` so end-to-end
        // CLI tests exercise the in-tree device runtime against a fresh binary.
        let mut build = Command::new(&cargo);
        build.current_dir(workspace_root).args([
            "build",
            "--locked",
            "-p",
            "faber",
            "--bin",
            "faber-bare",
        ]);
        #[cfg(feature = "kir-amdgcn")]
        build.args(["--features", "kir-amdgcn"]);
        if let Some(profile) = profile_dir.file_name().and_then(OsStr::to_str) {
            if profile == "release" {
                build.arg("--release");
            } else if profile != "debug" {
                build.args(["--profile", profile]);
            }
        }
        let default_target = workspace_root.join("target");
        let env_target_dir = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from);
        let is_target_dir = |dir: &Path| {
            dir == default_target
                || env_target_dir.as_deref() == Some(dir)
                || dir.join("CACHEDIR.TAG").is_file()
        };
        let (target_dir, triple) = match profile_dir.parent() {
            Some(parent) => {
                let parent_is_root = is_target_dir(parent);
                let grandparent_is_root = parent.parent().is_some_and(is_target_dir);
                if !parent_is_root && grandparent_is_root {
                    (parent.parent(), parent.file_name())
                } else {
                    (Some(parent), None)
                }
            }
            None => (None, None),
        };
        if let Some(dir) = target_dir
            && dir != default_target
        {
            build.arg("--target-dir").arg(dir);
        }
        if let Some(triple) = triple {
            build.arg("--target").arg(triple);
        }
        let status = build.stdin(Stdio::null()).status().unwrap_or_else(|error| {
            panic!(
                "invoke `{}` to build faber binary: {error}",
                cargo.display()
            )
        });
        assert!(
            status.success(),
            "building workspace `faber` binary failed with {status}"
        );
        assert!(
            candidate.is_file(),
            "expected built `faber` binary at {}",
            candidate.display()
        );
        candidate
    })
}
