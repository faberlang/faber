//! Compile `locale/<id>/pack.toml` into validated postcard pack images, embed runtime
//! support sources, and (when `prebuilt-clif-runtime` is enabled) build and embed the
//! host `runtime/clif` static archive.

use flate2::Compression;
use flate2::write::GzEncoder;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

#[path = "src/build_env.rs"]
#[allow(dead_code)]
mod build_env;

fn main() {
    const BUILD_STACK_BYTES: usize = 16 * 1024 * 1024;
    let handle = std::thread::Builder::new()
        .name("faber-package-build".to_owned())
        .stack_size(BUILD_STACK_BYTES)
        .spawn(run_build)
        .expect("spawn faber-package build thread");
    if let Err(payload) = handle.join() {
        std::panic::resume_unwind(payload);
    }
}

fn run_build() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let locale_root = manifest_dir.join("../../locale");
    let registry_path = locale_root.join("registry.toml");
    println!("cargo:rerun-if-changed={}", registry_path.display());
    let registry_source = fs::read_to_string(&registry_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", registry_path.display()));
    let registry = radix_locale::load_locale_registry_from_str(&registry_source)
        .unwrap_or_else(|err| panic!("locale registry {}: {err}", registry_path.display()));
    let artifact_dir = out_dir.join("locale");
    fs::create_dir_all(&artifact_dir).unwrap_or_else(|err| {
        panic!("create {}: {err}", artifact_dir.display());
    });

    for entry in &registry.locales {
        compile_pack(&locale_root, &artifact_dir, &entry.id);
    }
    let locale_ids = registry.all_ids();
    emit_embedded_locale_table(&locale_ids, &out_dir);

    embed_runtime(&manifest_dir.join("../.."), &out_dir);
    embed_clif_runtime_archive(&manifest_dir.join("../.."), &out_dir);
    let _ = emit_build_commit(&manifest_dir.join("../.."));
}

fn emit_embedded_locale_table(locales: &[&str], out_dir: &Path) {
    let mut generated = String::from(
        "/// Exact, case-sensitive locale IDs accepted by the embedded loader, in registry display order.\n",
    );
    generated.push_str("pub const EMBEDDED_LOCALE_IDS: &[&str] = &[\n");
    for locale in locales {
        writeln!(generated, "    {locale:?},").expect("write to String");
    }
    generated.push_str("];\n\n");
    generated.push_str(
        "/// Borrow the selected locale's static pack image without decoding or caching it.\n",
    );
    generated.push_str("///\n");
    generated.push_str(
        "/// Matching is exact and case-sensitive. `None` means the ID is not embedded, including an\n",
    );
    generated.push_str(
        "/// empty string; aliases and fallback locale policy are deliberately not handled here.\n",
    );
    generated.push_str("pub(crate) fn pack_image_bytes(locale: &str) -> Option<&'static [u8]> {\n");
    generated.push_str("    match locale {\n");
    for locale in locales {
        let filename = format!("/locale/{locale}.pack.postcard");
        writeln!(
            generated,
            "        {locale:?} => Some(include_bytes!(concat!(env!(\"OUT_DIR\"), {filename:?}))),"
        )
        .expect("write to String");
    }
    generated.push_str("        _ => None,\n");
    generated.push_str("    }\n");
    generated.push_str("}\n");

    let target = out_dir.join("embedded_locale_table.rs");
    write_if_changed(&target, generated.as_bytes());
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn feed(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn feed_len_bytes(&mut self, bytes: &[u8]) {
        self.feed(&(bytes.len() as u64).to_le_bytes());
        self.feed(bytes);
    }

    fn feed_file_contents(&mut self, path: &Path) {
        self.feed_len_bytes(path.to_string_lossy().as_bytes());
        if let Ok(bytes) = fs::read(path) {
            self.feed_len_bytes(&bytes);
        } else {
            self.feed(&[0xff]);
        }
    }

    fn feed_build_script_identity(&mut self) {
        self.feed(b"build-script-v1");
        if let Ok(exe) = env::current_exe()
            && let Ok(meta) = fs::metadata(&exe)
        {
            self.feed(&meta.len().to_le_bytes());
            if let Ok(modified) = meta.modified()
                && let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH)
            {
                self.feed(&dur.as_nanos().to_le_bytes());
            }
        }
    }

    fn finish_hex(self) -> String {
        format!("{:016x}", self.0)
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) {
    if let Ok(existing) = fs::read(path)
        && existing == bytes
    {
        return;
    }
    fs::write(path, bytes).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
}

fn stamp_matches(stamp_path: &Path, expected: &str) -> bool {
    fs::read_to_string(stamp_path).is_ok_and(|stored| stored == expected)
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

fn ambient_env() -> build_env::AmbientEnv {
    fn lossy(key: &str) -> Option<String> {
        env::var_os(key).map(|value| value.to_string_lossy().into_owned())
    }
    build_env::AmbientEnv {
        encoded_rustflags: lossy("CARGO_ENCODED_RUSTFLAGS"),
        rustflags: lossy("RUSTFLAGS"),
        cflags: lossy("CFLAGS"),
        target_cflags: lossy("TARGET_CFLAGS"),
    }
}

fn embed_clif_runtime_archive(repo_root: &Path, out_dir: &Path) {
    let generated = out_dir.join("clif_runtime_prebuilt.rs");
    println!("cargo:rerun-if-env-changed=FABER_VERIFY_ONLY");
    let clif_stamp_path = out_dir.join(".clif-runtime.stamp");
    if env::var_os("FABER_VERIFY_ONLY").is_some()
        || env::var_os("CARGO_FEATURE_PREBUILT_CLIF_RUNTIME").is_none()
    {
        write_if_changed(
            &generated,
            b"pub(crate) static PREBUILT_CLIF_RUNTIME: Option<(&str, &[u8])> = None;\n",
        );
        write_if_changed(&clif_stamp_path, b"none");
        return;
    }
    let repo_root = repo_root.canonicalize().unwrap_or_else(|err| {
        panic!("repository root {}: {err}", repo_root.display());
    });
    let core_root = repo_root.join("runtime/rt-v1-core");
    println!("cargo:rerun-if-changed={}", core_root.display());
    let clif_root = repo_root.join("runtime/clif");
    println!("cargo:rerun-if-changed={}", clif_root.display());
    let leaf_root = repo_root.join("crates/faber-leaf");
    println!("cargo:rerun-if-changed={}", leaf_root.display());
    let leaf_routes_root = repo_root.join("crates/faber-leaf-routes");
    println!("cargo:rerun-if-changed={}", leaf_routes_root.display());
    let wire_root = repo_root.join("crates/faber-channel-wire");
    println!("cargo:rerun-if-changed={}", wire_root.display());
    let manifest = clif_root.join("Cargo.toml");
    println!("cargo:rerun-if-changed={}", manifest.display());
    let target = env::var("TARGET").expect("TARGET");
    let host = env::var("HOST").unwrap_or_default();
    let target_dir = out_dir.join("clif-runtime-target");
    let archive_name = if target.contains("-windows-msvc") {
        "faber_rt_clif.lib"
    } else {
        "libfaber_rt_clif.a"
    };
    let archive = target_dir.join(&target).join("release").join(archive_name);
    let embedded_archive = if target.contains("-windows-msvc") {
        out_dir.join("faber_rt_clif.sanitized.lib")
    } else {
        archive.clone()
    };
    let mut clif_hasher = Fnv1a64::new();
    clif_hasher.feed_build_script_identity();
    clif_hasher.feed_len_bytes(host.as_bytes());
    clif_hasher.feed_len_bytes(target.as_bytes());
    let ambient = ambient_env();
    for (k, v) in build_env::nested_runtime_env_for_host_and_target(&ambient, &host, &target) {
        clif_hasher.feed_len_bytes(k.as_bytes());
        clif_hasher.feed_len_bytes(v.as_bytes());
    }
    let mut clif_files = Vec::new();
    if clif_root.is_dir() {
        collect_runtime_files(&clif_root, &mut clif_files);
    }
    if core_root.is_dir() {
        collect_runtime_files(&core_root, &mut clif_files);
    }
    if leaf_root.is_dir() {
        collect_runtime_files(&leaf_root, &mut clif_files);
    }
    if leaf_routes_root.is_dir() {
        collect_runtime_files(&leaf_routes_root, &mut clif_files);
    }
    if wire_root.is_dir() {
        collect_runtime_files(&wire_root, &mut clif_files);
    }
    clif_files.sort();
    for file in &clif_files {
        clif_hasher.feed_file_contents(file);
    }
    let workspace_lock = repo_root.join("Cargo.lock");
    if workspace_lock.is_file() {
        clif_hasher.feed_file_contents(&workspace_lock);
    }
    let clif_stamp = clif_hasher.finish_hex();
    let generated_src = format!(
        "pub(crate) static PREBUILT_CLIF_RUNTIME: Option<(&str, &[u8])> = Some(({target:?}, include_bytes!({:?})));\n",
        embedded_archive.to_str().expect("utf-8 archive path")
    );
    if stamp_matches(&clif_stamp_path, &clif_stamp) && embedded_archive.is_file() {
        write_if_changed(&generated, generated_src.as_bytes());
        return;
    }
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = std::process::Command::new(cargo)
        .args(["build", "--release", "--locked", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir)
        .args(["--target", &target])
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .envs(build_env::nested_runtime_env_for_host_and_target(
            &ambient, &host, &target,
        ))
        .status()
        .unwrap_or_else(|err| panic!("run cargo for the clif runtime archive: {err}"));
    assert!(
        status.success(),
        "building the clif runtime archive for {target} failed"
    );
    assert!(
        archive.is_file(),
        "the clif runtime archive is missing at {}",
        archive.display()
    );
    if target.contains("-windows-msvc") {
        let mut bytes =
            fs::read(&archive).unwrap_or_else(|err| panic!("read {}: {err}", archive.display()));
        build_env::sanitize_coff_archive_paths(&mut bytes);
        fs::write(&embedded_archive, &bytes)
            .unwrap_or_else(|err| panic!("write {}: {err}", embedded_archive.display()));
    }
    write_if_changed(&generated, generated_src.as_bytes());
    write_if_changed(&clif_stamp_path, clif_stamp.as_bytes());
}

const RUNTIME_ROOTS: &[&str] = &[
    "runtime/rust",
    "crates/radix-abi",
    "crates/faber-channel-wire",
    "crates/faber-leaf-routes",
    "crates/faber-leaf",
];

const RUNTIME_FILES: &[&str] = &[];

fn embed_runtime(repo_root: &Path, out_dir: &Path) {
    let repo_root = repo_root.canonicalize().unwrap_or_else(|err| {
        panic!("repository root {}: {err}", repo_root.display());
    });
    let mut files = Vec::new();
    for root in RUNTIME_ROOTS {
        let dir = repo_root.join(root);
        if !dir.is_dir() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", dir.display());
        collect_runtime_files(&dir, &mut files);
    }
    for file in RUNTIME_FILES {
        let path = repo_root.join(file);
        println!("cargo:rerun-if-changed={}", path.display());
        assert!(path.is_file(), "embedded file {} missing", path.display());
        files.push(path);
    }
    files.sort();

    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            digest ^= u64::from(*byte);
            digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for file in &files {
        let relative = file
            .strip_prefix(&repo_root)
            .expect("runtime file under repository root")
            .to_str()
            .expect("utf-8 runtime path")
            .replace('\\', "/");
        entries.push((relative, file.clone()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (relative, file) in &entries {
        let bytes = fs::read(file).unwrap_or_else(|err| {
            panic!("read {}: {err}", file.display());
        });
        feed(relative.as_bytes());
        feed(&[0]);
        feed(&(bytes.len() as u64).to_le_bytes());
        feed(&bytes);
    }
    let digest_hex = format!("{digest:016x}");
    let mut archive_stamp_hasher = Fnv1a64::new();
    archive_stamp_hasher.feed_build_script_identity();
    archive_stamp_hasher.feed_len_bytes(digest_hex.as_bytes());
    let archive_stamp_hex = archive_stamp_hasher.finish_hex();
    let archive_path = out_dir.join("runtime_archive.bin.gz");
    let archive_stamp = out_dir.join(".runtime-archive.stamp");
    if !stamp_matches(&archive_stamp, &archive_stamp_hex) || !archive_path.is_file() {
        let tmp_archive = out_dir.join(".runtime_archive.bin.gz.tmp");
        let file = fs::File::create(&tmp_archive)
            .unwrap_or_else(|err| panic!("create {}: {err}", tmp_archive.display()));
        let mut gz = GzEncoder::new(std::io::BufWriter::new(file), Compression::new(3));
        let count = u32::try_from(entries.len()).expect("embedded runtime entry count fits u32");
        gz.write_all(&count.to_le_bytes())
            .expect("write embedded runtime entry count");
        for (relative, path) in &entries {
            let bytes = fs::read(path).unwrap_or_else(|err| {
                panic!("read {}: {err}", path.display());
            });
            let rel_bytes = relative.as_bytes();
            let rel_len = u32::try_from(rel_bytes.len()).expect("relative path fits u32");
            gz.write_all(&rel_len.to_le_bytes())
                .expect("write embedded runtime path len");
            gz.write_all(rel_bytes)
                .expect("write embedded runtime path");
            gz.write_all(&(bytes.len() as u64).to_le_bytes())
                .expect("write embedded runtime payload len");
            gz.write_all(&bytes)
                .expect("write embedded runtime payload");
        }
        gz.finish().expect("finish embedded runtime gzip");
        fs::rename(&tmp_archive, &archive_path).unwrap_or_else(|err| {
            panic!(
                "publish {} -> {}: {err}",
                tmp_archive.display(),
                archive_path.display()
            )
        });
        write_if_changed(&archive_stamp, archive_stamp_hex.as_bytes());
    }

    let generated = format!(
        "static EMBEDDED_RUNTIME_ARCHIVE_GZ: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/runtime_archive.bin.gz\"));\n\
         const EMBEDDED_RUNTIME_DIGEST: &str = \"{digest_hex}\";\n"
    );
    let target = out_dir.join("runtime_embedded.rs");
    write_if_changed(&target, generated.as_bytes());
}

fn collect_runtime_files(dir: &Path, files: &mut Vec<PathBuf>) {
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
                collect_runtime_files(&path, files);
            }
        } else if path.is_file() {
            files.push(path);
        }
    }
}

fn compile_pack(locale_root: &Path, artifact_dir: &Path, locale: &str) {
    let pack_dir = locale_root.join(locale);
    let src = pack_dir.join("pack.toml");
    println!("cargo:rerun-if-changed={}", pack_dir.display());
    let shard_dir = pack_dir.join("diagnostics");
    if shard_dir.is_dir() {
        println!("cargo:rerun-if-changed={}", shard_dir.display());
        for shard in diagnostic_shard_paths(&shard_dir) {
            println!("cargo:rerun-if-changed={}", shard.display());
        }
    }
    let dest = artifact_dir.join(format!("{locale}.pack.postcard"));
    let stamp_path = artifact_dir.join(format!(".{locale}.stamp"));
    let mut pack_hasher = Fnv1a64::new();
    pack_hasher.feed_build_script_identity();
    let mut pack_files = Vec::new();
    if pack_dir.is_dir() {
        collect_runtime_files(&pack_dir, &mut pack_files);
        pack_files.sort();
        for file in &pack_files {
            pack_hasher.feed_file_contents(file);
        }
    }
    let pack_stamp = pack_hasher.finish_hex();
    if stamp_matches(&stamp_path, &pack_stamp) && dest.is_file() {
        return;
    }
    let pack = radix_locale::LocalePack::from_toml_path(&src).unwrap_or_else(|err| {
        let details = radix_locale::format_locale_pack_load_error(&err);
        panic!("reader pack {} failed validation: {details}", src.display());
    });
    let bytes = postcard::to_allocvec(&pack.to_image()).unwrap_or_else(|err| {
        panic!("serialize pack image {locale}: {err}");
    });
    write_if_changed(&dest, &bytes);
    write_if_changed(&stamp_path, pack_stamp.as_bytes());
}

fn diagnostic_shard_paths(shard_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(shard_dir) else {
        return Vec::new();
    };
    let mut shards: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "toml"))
        .collect();
    shards.sort();
    shards
}
