//! Content-hashed runtime `.rlib` cache preparation backing [`super::check_rust`].
//!
//! Hashes `rustc -vV`, the full source trees of `runtime_crate_dir` (including sibling
//! `path = "..."` manifest dependencies) and optional `norma_crate_dir`, and sorted
//! feature flags. When staging Norma, mirrors `emitters-rs/rust`'s `stage_norma_crate`
//! so Norma and generated code always link the exact same `faber` runtime instance.

use super::check_rust_support::compact_diagnostics;
use super::{RuntimeCacheSpec, RuntimeLibs};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Deserialize)]
struct DiskCacheRecord {
    deps_dir: PathBuf,
    faber_rlib: Option<PathBuf>,
    #[serde(default)]
    norma_rlib: Option<PathBuf>,
    #[serde(default)]
    linked_paths: Vec<String>,
    #[serde(default)]
    linked_libs: Vec<String>,
}

impl DiskCacheRecord {
    fn into_libs(self, need_norma: bool) -> Option<RuntimeLibs> {
        let libs = RuntimeLibs {
            deps_dir: self.deps_dir,
            faber_rlib: self.faber_rlib?,
            norma_rlib: self.norma_rlib,
            linked_paths: self.linked_paths,
            linked_libs: self.linked_libs,
        };
        libs.is_valid(need_norma).then_some(libs)
    }
}

pub(in crate::commands::corpus::mesh) fn ensure_cached_runtime(
    spec: &RuntimeCacheSpec,
    version_sig: &str,
    need_norma: bool,
) -> Result<RuntimeLibs, String> {
    let key = runtime_cache_key(spec, version_sig)?;
    let slot = spec.cache_dir.join(format!("rustc-deps-{key}"));
    let ready = slot.join("ready.json");
    if let Some(libs) = read_ready_file(&ready, need_norma) {
        return Ok(libs);
    }
    fs::create_dir_all(&slot).map_err(|e| format!("create cache dir `{}`: {e}", slot.display()))?;
    let staging = tempfile::tempdir().map_err(|e| format!("create deps staging dir: {e}"))?;
    let src_dir = staging.path().join("src");
    fs::create_dir_all(&src_dir).map_err(|e| format!("create deps src dir: {e}"))?;
    fs::write(src_dir.join("lib.rs"), "pub fn _faber_deps_stub() {}\n")
        .map_err(|e| format!("write deps stub: {e}"))?;
    let staged_norma = spec
        .norma_crate_dir
        .as_ref()
        .map(|norma| stage_norma_crate(norma, staging.path(), &spec.runtime_crate_dir))
        .transpose()?;
    let manifest_path = staging.path().join("Cargo.toml");
    fs::write(
        &manifest_path,
        render_cache_cargo_toml(spec, staged_norma.as_deref()),
    )
    .map_err(|e| format!("write deps Cargo.toml: {e}"))?;
    let copied_lock = find_ancestor_cargo_lock(&spec.runtime_crate_dir)
        .is_some_and(|lock| fs::copy(&lock, staging.path().join("Cargo.lock")).is_ok());
    let target_dir = slot.join("target");
    let out = if copied_lock {
        let offline_out = run_cargo_cache_build(&manifest_path, &target_dir, true)?;
        if offline_out.status.success() {
            offline_out
        } else {
            run_cargo_cache_build(&manifest_path, &target_dir, false)?
        }
    } else {
        run_cargo_cache_build(&manifest_path, &target_dir, false)?
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "cargo runtime cache build failed: {}",
            compact_diagnostics(&stderr)
        ));
    }
    let libs = parse_cargo_artifacts(&out.stdout, &target_dir.join("debug").join("deps"))?;
    if !libs.is_valid(need_norma) {
        return Err("cargo build did not produce required `.rlib` artifacts".to_owned());
    }
    let tmp = slot.join(format!("ready.json.tmp.{}", std::process::id()));
    let json = serde_json::to_vec_pretty(&libs).map_err(|e| format!("encode ready.json: {e}"))?;
    fs::write(&tmp, json).map_err(|e| format!("write ready.json tmp: {e}"))?;
    fs::rename(&tmp, &ready).map_err(|e| format!("publish ready.json: {e}"))?;
    Ok(libs)
}

fn read_ready_file(ready: &Path, need_norma: bool) -> Option<RuntimeLibs> {
    fs::read(ready)
        .ok()
        .and_then(|b| serde_json::from_slice::<DiskCacheRecord>(&b).ok())
        .and_then(|r| r.into_libs(need_norma))
}

fn find_ancestor_cargo_lock(start: &Path) -> Option<PathBuf> {
    for dir in start.ancestors() {
        let candidate = dir.join("Cargo.lock");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn run_cargo_cache_build(
    manifest_path: &Path,
    target_dir: &Path,
    offline: bool,
) -> Result<std::process::Output, String> {
    let mut cmd = Command::new("cargo");
    cmd.arg("build");
    if offline {
        cmd.arg("--offline");
    }
    cmd.args(["--message-format=json", "--manifest-path"])
        .arg(manifest_path)
        .arg("--target-dir")
        .arg(target_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd.output()
        .map_err(|e| format!("invoke cargo for runtime cache: {e}"))
}

pub(super) fn runtime_cache_key(
    spec: &RuntimeCacheSpec,
    version_sig: &str,
) -> Result<String, String> {
    let mut h = handroll::sha256::Sha256::new();
    h.update(b"fch1-rust-runtime-v2\0");
    h.update(version_sig.as_bytes());
    h.update(b"\0");
    let mut feats: Vec<&str> = spec.features.iter().map(String::as_str).collect();
    if spec.norma_crate_dir.is_some() {
        for req in ["leaf", "regex"] {
            if !feats.contains(&req) {
                feats.push(req);
            }
        }
    }
    feats.sort_unstable();
    for feat in feats {
        h.update(feat.as_bytes());
        h.update(b"\0");
    }
    h.update(b"runtime\0");
    hash_tree_into(&mut h, &spec.runtime_crate_dir)?;
    if let Ok(manifest) = fs::read_to_string(spec.runtime_crate_dir.join("Cargo.toml")) {
        for line in manifest.lines() {
            if let Some(rest) = line.split("path = \"").nth(1)
                && let Some(rel) = rest.split('"').next()
            {
                let dep_dir = spec.runtime_crate_dir.join(rel);
                if dep_dir.is_dir() {
                    h.update(b"dep\0");
                    h.update(rel.as_bytes());
                    h.update(b"\0");
                    hash_tree_into(&mut h, &dep_dir)?;
                }
            }
        }
    }
    if let Some(norma) = &spec.norma_crate_dir {
        h.update(b"norma\0");
        hash_tree_into(&mut h, norma)?;
    }
    Ok(h.finalize_hex()[..24].to_owned())
}

fn hash_tree_into(hasher: &mut handroll::sha256::Sha256, root: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    collect_hashable_files(root, root, &mut files)?;
    files.sort();
    for (rel, full) in files {
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        let bytes = fs::read(&full).map_err(|e| format!("read `{}`: {e}", full.display()))?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update(b"\0");
    }
    Ok(())
}

fn collect_hashable_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read dir `{}`: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read entry in `{}`: {e}", dir.display()))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "target" || name_str.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let ft = entry
            .file_type()
            .map_err(|e| format!("inspect `{}`: {e}", path.display()))?;
        if ft.is_dir() {
            collect_hashable_files(root, &path, out)?;
        } else if ft.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

// WHY: Obtainable Norma trees either lack Cargo.toml (embedded src tree) or depend on
// `faber-rt-rust`; staging Norma rewrites the dep to the runtime crate's real `[package] name`
// at `runtime_crate_dir` so Norma and user code share one `faber` runtime instance.
fn read_package_name(crate_dir: &Path) -> String {
    let Ok(manifest) = fs::read_to_string(crate_dir.join("Cargo.toml")) else {
        return "faber".to_owned();
    };
    let mut in_package = false;
    for raw_line in manifest.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.starts_with('[') {
            in_package = line == "[package]";
            continue;
        }
        if !in_package {
            continue;
        }
        if let Some(rest) = line.strip_prefix("name")
            && let Some(rhs) = rest.trim_start().strip_prefix('=')
            && let Some(inner) = rhs.trim().strip_prefix('"')
            && let Some(name) = inner.split('"').next()
            && !name.is_empty()
        {
            return name.to_owned();
        }
    }
    "faber".to_owned()
}

fn stage_norma_crate(
    source: &Path,
    staging: &Path,
    runtime_crate_dir: &Path,
) -> Result<PathBuf, String> {
    let dir = staging.join("norma");
    fs::create_dir_all(dir.join("src")).map_err(|e| format!("stage Norma src dir: {e}"))?;
    fs::copy(source.join("src/lib.rs"), dir.join("src/lib.rs"))
        .map_err(|e| format!("copy Norma src/lib.rs: {e}"))?;
    let pkg_name = read_package_name(runtime_crate_dir);
    let manifest = format!(
        "[package]\nname = \"faber-gen-norma\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nfaber = {{ package = {}, path = {}, default-features = false, features = [\"leaf\", \"regex\"] }}\n",
        toml_string(&pkg_name),
        toml_string(&runtime_crate_dir.display().to_string()),
    );
    fs::write(dir.join("Cargo.toml"), manifest)
        .map_err(|e| format!("write Norma manifest: {e}"))?;
    Ok(dir)
}

pub(super) fn render_cache_cargo_toml(
    spec: &RuntimeCacheSpec,
    staged_norma: Option<&Path>,
) -> String {
    let mut feats: BTreeSet<&str> = spec.features.iter().map(String::as_str).collect();
    if staged_norma.is_some() {
        feats.insert("leaf");
        feats.insert("regex");
    }
    let feats_part = if feats.is_empty() {
        String::new()
    } else {
        let joined: Vec<String> = feats.into_iter().map(toml_string).collect();
        format!(", features = [{}]", joined.join(", "))
    };
    let pkg_name = read_package_name(&spec.runtime_crate_dir);
    let faber_dep = format!(
        "faber = {{ package = {}, path = {}, default-features = false{feats_part} }}\n",
        toml_string(&pkg_name),
        toml_string(&spec.runtime_crate_dir.display().to_string())
    );
    let norma_dep = staged_norma.map_or_else(String::new, |n| {
        format!(
            "faber-gen-norma = {{ path = {} }}\n",
            toml_string(&n.display().to_string())
        )
    });
    format!(
        "[package]\nname = \"fch1_deps_stub\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n[dependencies]\n{faber_dep}{norma_dep}"
    )
}

fn toml_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn parse_cargo_artifacts(stdout: &[u8], deps_dir: &Path) -> Result<RuntimeLibs, String> {
    let (mut faber_rlib, mut norma_rlib) = (None, None);
    let (mut linked_libs, mut linked_paths) = (Vec::new(), Vec::new());
    let (mut seen_libs, mut seen_paths) = (BTreeSet::new(), BTreeSet::new());
    for line in String::from_utf8_lossy(stdout).lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        match v.get("reason").and_then(serde_json::Value::as_str) {
            Some("compiler-artifact") => {
                let name = v
                    .get("target")
                    .and_then(|t| t.get("name"))
                    .and_then(serde_json::Value::as_str);
                let rlib = v
                    .get("filenames")
                    .and_then(serde_json::Value::as_array)
                    .and_then(|fs| {
                        fs.iter()
                            .filter_map(serde_json::Value::as_str)
                            .find(|p| p.ends_with(".rlib"))
                            .map(PathBuf::from)
                    });
                match (name, rlib) {
                    (Some("faber"), Some(p)) => faber_rlib = Some(p),
                    (Some("faber_gen_norma"), Some(p)) => norma_rlib = Some(p),
                    _ => {}
                }
            }
            Some("build-script-executed") => {
                for (k, out, seen) in [
                    ("linked_libs", &mut linked_libs, &mut seen_libs),
                    ("linked_paths", &mut linked_paths, &mut seen_paths),
                ] {
                    if let Some(arr) = v.get(k).and_then(serde_json::Value::as_array) {
                        for s in arr.iter().filter_map(serde_json::Value::as_str) {
                            if !s.is_empty() && seen.insert(s.to_owned()) {
                                out.push(s.to_owned());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let Some(faber_rlib) = faber_rlib else {
        return Err("cargo build produced no `faber` `.rlib`".to_owned());
    };
    Ok(RuntimeLibs {
        deps_dir: deps_dir.to_path_buf(),
        faber_rlib,
        norma_rlib,
        linked_paths,
        linked_libs,
    })
}
