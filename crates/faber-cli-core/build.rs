//! Embed release skills, build commit SHA, and display version for `faber-cli-core`.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "../faber-package/src/build_env.rs"]
#[allow(dead_code)]
mod build_env;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir
            .join("../faber-package/src/build_env.rs")
            .display()
    );
    embed_skills(&manifest_dir.join("../../skills/release"), &out_dir);
    let build_commit = emit_build_commit(&manifest_dir.join("../.."));
    emit_build_version(&manifest_dir.join("../.."), &build_commit);
}

fn write_if_changed(path: &Path, bytes: &[u8]) {
    if let Ok(existing) = fs::read(path)
        && existing == bytes
    {
        return;
    }
    fs::write(path, bytes).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
}

fn emit_build_commit(repo_root: &Path) -> String {
    println!("cargo:rerun-if-env-changed=FABER_BUILD_COMMIT");
    let from_env = env::var("FABER_BUILD_COMMIT")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    let commit = from_env.unwrap_or_else(|| resolve_git_commit(repo_root));
    println!("cargo:rustc-env=FABER_BUILD_COMMIT={commit}");
    commit
}

fn emit_build_version(repo_root: &Path, head_commit: &str) {
    println!("cargo:rerun-if-env-changed=FABER_BUILD_CHANNEL");
    let pkg_version = env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION");
    let channel_override = env::var("FABER_BUILD_CHANNEL").ok();

    let tag_ref = format!("refs/tags/faber/v{pkg_version}");
    watch_git_path(repo_root, &tag_ref);
    watch_git_path(repo_root, "packed-refs");
    let manifest_path = repo_root.join("release-manifest.yaml");
    if manifest_path.is_file() {
        println!("cargo:rerun-if-changed={}", manifest_path.display());
    }

    let head = (!head_commit.is_empty()).then_some(head_commit);
    let shipped_commit = if head.is_some() {
        resolve_git_rev(repo_root, &format!("{tag_ref}^{{commit}}")).or_else(|| {
            let manifest_text = fs::read_to_string(&manifest_path).ok()?;
            if !build_env::release_manifest_is_pinned_for_version(&manifest_text, &pkg_version) {
                return None;
            }
            resolve_git_path_last_commit(repo_root, "release-manifest.yaml")
        })
    } else {
        None
    };

    let display_version = build_env::resolve_display_version(
        &pkg_version,
        channel_override.as_deref(),
        head,
        shipped_commit.as_deref(),
    );
    println!("cargo:rustc-env=FABER_DISPLAY_VERSION={display_version}");
}

fn watch_git_path(repo_root: &Path, git_rel: &str) {
    if let Ok(out) = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--git-path", git_rel])
        .output()
        && out.status.success()
    {
        let raw = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !raw.is_empty() {
            let path = Path::new(&raw);
            let resolved = if path.is_absolute() {
                path.to_path_buf()
            } else {
                repo_root.join(path)
            };
            if resolved.exists() {
                println!("cargo:rerun-if-changed={}", resolved.display());
            }
        }
    }
}

fn resolve_git_rev(repo_root: &Path, rev: &str) -> Option<String> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--verify", "--quiet", rev])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!sha.is_empty()).then_some(sha)
}

fn resolve_git_path_last_commit(repo_root: &Path, rel_path: &str) -> Option<String> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["log", "-n", "1", "--format=%H", "--", rel_path])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!sha.is_empty()).then_some(sha)
}

fn resolve_git_commit(repo_root: &Path) -> String {
    watch_git_path(repo_root, "HEAD");
    if let Ok(sym_out) = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["symbolic-ref", "--quiet", "HEAD"])
        .output()
        && sym_out.status.success()
    {
        let sym = String::from_utf8_lossy(&sym_out.stdout).trim().to_owned();
        if !sym.is_empty() {
            watch_git_path(repo_root, &sym);
        }
    }

    resolve_git_rev(repo_root, "HEAD").unwrap_or_default()
}

fn collect_files(dir: &Path, files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!("read {}: {err}", dir.display());
    });
    for entry in entries {
        let path = entry
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if !matches!(name, "target" | "node_modules" | ".git") {
                collect_files(&path, files);
            }
        } else if path.is_file() {
            files.push(path);
        }
    }
}

fn embed_skills(root: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-changed={}", root.display());
    let root = root.canonicalize().expect("skills directory");
    let mut files = Vec::new();
    collect_files(&root, &mut files);
    files.sort();
    let mut generated = String::from("static EMBEDDED_SKILLS: &[(&str, &[u8], bool)] = &[\n");
    for file in files {
        let relative = file
            .strip_prefix(&root)
            .expect("skill path")
            .to_str()
            .expect("utf-8 skill path")
            .replace('\\', "/");
        #[cfg(unix)]
        let executable = {
            use std::os::unix::fs::PermissionsExt;
            fs::metadata(&file)
                .expect("skill metadata")
                .permissions()
                .mode()
                & 0o111
                != 0
        };
        #[cfg(not(unix))]
        let executable = false;
        writeln!(
            generated,
            "    ({relative:?}, include_bytes!({:?}), {executable}),",
            file.to_str().expect("utf-8 skill path")
        )
        .expect("write String");
    }
    generated.push_str("];\n");
    write_if_changed(&out_dir.join("skills_embedded.rs"), generated.as_bytes());
}
