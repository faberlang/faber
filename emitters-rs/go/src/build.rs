//! Build emitted Go in an isolated module with a content-hashed cached runtime.
//!
//! Storing `faber_rt` at a stable content-hashed directory allows Go's own
//! `GOCACHE` to reuse the compiled `faber/rt` package archive across builds
//! instead of recompiling all 44 runtime source files in every fresh tempdir.
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::{fs, process::Command};

pub fn build(code: &str) -> Result<Vec<u8>, String> {
    build_modules(code, &[])
}

fn go_runtime_cache_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("FABER_CACHE_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).join("go-runtime");
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("faber").join("go-runtime");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home)
            .join(".cache")
            .join("faber")
            .join("go-runtime");
    }
    std::env::temp_dir().join("faber-go-runtime")
}

fn go_runtime_digest() -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let feed = |bytes: &[u8], h1: &mut u64, h2: &mut u64| {
        for &b in bytes {
            *h1 ^= u64::from(b);
            *h1 = h1.wrapping_mul(0x0100_0000_01b3);
            *h2 = h2.wrapping_mul(0x0100_0000_01b3);
            *h2 ^= u64::from(b);
        }
        *h1 ^= 0xff;
        *h1 = h1.wrapping_mul(0x0100_0000_01b3);
        *h2 = h2.wrapping_mul(0x0100_0000_01b3);
        *h2 ^= 0xff;
    };
    feed(b"go-runtime-v1", &mut h1, &mut h2);
    for (name, contents) in crate::runtime_files::FILES {
        feed(name.as_bytes(), &mut h1, &mut h2);
        feed(contents.as_bytes(), &mut h1, &mut h2);
    }
    format!("{h1:016x}{h2:016x}")
}

/// Open a directory handle with the minimal access needed for `File::set_times`.
/// On Windows, `CreateFileW` needs `FILE_FLAG_BACKUP_SEMANTICS` for directories
/// and `SetFileInformationByHandle` needs `FILE_WRITE_ATTRIBUTES`.
fn open_dir_for_touch(path: &std::path::Path) -> std::io::Result<fs::File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        fs::OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
    }
    #[cfg(not(windows))]
    {
        fs::File::open(path)
    }
}

// Best-effort retention: refresh the active slot before considering old siblings.
fn prune_runtime_cache(root: &std::path::Path, active: &std::path::Path) {
    use std::time::{Duration, SystemTime};
    const MAX_AGE: Duration = Duration::from_secs(30 * 24 * 60 * 60);
    if let Ok(dir) = open_dir_for_touch(active) {
        let _ = dir.set_times(fs::FileTimes::new().set_modified(SystemTime::now()));
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.len() != 32
            || !name
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || entry.path() == active
        {
            continue;
        }
        if entry.file_type().is_ok_and(|t| t.is_dir())
            && entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > MAX_AGE)
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

pub fn ensure_cached_go_runtime() -> Result<PathBuf, String> {
    static CACHE: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
    let slot = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = slot.lock()
        && let Some(dir) = guard.as_ref()
        && dir.parent() == Some(go_runtime_cache_root().as_path())
        && dir.join("go.mod").is_file()
    {
        let root = go_runtime_cache_root();
        prune_runtime_cache(&root, &root.join(go_runtime_digest()));
        return Ok(dir.clone());
    }

    let root = go_runtime_cache_root();
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let digest = go_runtime_digest();
    let final_dir = root.join(&digest);
    if !final_dir.join("go.mod").is_file() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let stage_dir = root.join(format!(".stage-{digest}-{}-{n}", std::process::id()));
        fs::create_dir_all(&stage_dir).map_err(|e| e.to_string())?;
        for (name, contents) in crate::runtime_files::FILES {
            fs::write(stage_dir.join(name), contents).map_err(|e| e.to_string())?;
        }
        if fs::rename(&stage_dir, &final_dir).is_err() {
            drop(fs::remove_dir_all(&stage_dir));
            if !final_dir.join("go.mod").is_file() {
                return Err("could not publish complete Go runtime cache".to_owned());
            }
        }
    }
    prune_runtime_cache(&root, &final_dir);
    let resolved = fs::canonicalize(&final_dir).unwrap_or(final_dir);
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(resolved.clone());
    }
    Ok(resolved)
}

fn strip_windows_verbatim_prefix(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!("//{rest}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        raw.to_owned()
    }
}

fn format_go_mod_replace_path(path: &std::path::Path) -> String {
    let raw = strip_windows_verbatim_prefix(&path.to_string_lossy()).replace('\\', "/");
    let escaped = raw.replace('"', "\\\"");
    format!("\"{escaped}\"")
}

pub fn build_modules(entry_code: &str, modules: &[(String, String)]) -> Result<Vec<u8>, String> {
    let runtime = ensure_cached_go_runtime()?;
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    fs::write(dir.path().join("main.go"), entry_code).map_err(|e| e.to_string())?;
    for (name, code) in modules {
        fs::write(dir.path().join(name), code).map_err(|e| e.to_string())?;
    }
    let replace_target = format_go_mod_replace_path(&runtime);
    fs::write(
        dir.path().join("go.mod"),
        format!(
            "module faber/generated\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {replace_target}\n"
        ),
    )
    .map_err(|e| e.to_string())?;
    let output = Command::new("go")
        .args(["build", "-o", executable_filename(), "."])
        .current_dir(dir.path())
        .env("GOWORK", "off")
        .env("GOPROXY", "off")
        .env("GOTOOLCHAIN", "local")
        .output()
        .map_err(|e| format!("failed to start Go toolchain: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "Go build failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    fs::read(dir.path().join(executable_filename())).map_err(|e| e.to_string())
}

#[cfg(test)]
#[path = "build_test.rs"]
mod tests;

fn executable_filename() -> &'static str {
    if cfg!(windows) {
        "artifact.exe"
    } else {
        "artifact"
    }
}
