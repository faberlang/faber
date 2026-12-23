//! Compile `locale/<id>/pack.toml` into validated postcard pack images.
//!
//! The eight language packs are the authoring source of truth. The build
//! parses and validates each pack with the same loader the driver uses and
//! embeds the compiled rows; the `faber` binary decodes the selected
//! locale's image and rebuilds its derived caches at runtime. A pack that
//! fails validation fails the build here, not at first runtime use.
//!
//! It embeds the `faber explain` reference: every corpus exemplum whose
//! frontmatter declares `explains = [...]`, plus `legacy-redirects.toml`.
//!
//! It embeds the runtime support sources (`runtime/*`, `crates/radix-abi`)
//! so an installed binary can materialize a path-dependency root, and the
//! Norma library (`native/norma` source, locale packs and manifests) so an
//! installed binary resolves `norma:*` without a checkout.
//!
//! With the `prebuilt-clif-runtime` feature
//! (release builds) it also builds the `clif` runtime
//! archive for the target triple and embeds it, so a release `faber`
//! links native programs without a Rust toolchain.

use flate2::Compression;
use flate2::write::GzEncoder;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

// The nested-build env contract is shared with the lib-side unit tests that
// pin it (`src/build_env.rs`, tested through the lib target).
#[path = "src/build_env.rs"]
mod build_env;
#[path = "build_support/corpus_embed.rs"]
mod corpus_embed;
#[path = "build_support/corpus_frontmatter.rs"]
mod corpus_frontmatter;
#[path = "src/corpus_index.rs"]
mod corpus_index;
#[path = "build_support/corpus_policy.rs"]
mod corpus_policy;

fn main() {
    // Windows defaults to a 1 MiB main-thread stack (vs 8 MiB on macOS/Linux),
    // which overflows while precompiling Norma in debug-mode build scripts.
    const BUILD_STACK_BYTES: usize = 16 * 1024 * 1024;
    let handle = std::thread::Builder::new()
        .name("faber-build".to_owned())
        .stack_size(BUILD_STACK_BYTES)
        .spawn(run_build)
        .expect("spawn faber build thread");
    if let Err(payload) = handle.join() {
        std::panic::resume_unwind(payload);
    }
}

fn run_build() {
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // Match Unix's generous main-thread stack on Windows MSVC so deep
        // recursive compiler passes in `faber.exe` do not hit the 1 MiB default.
        println!("cargo:rustc-link-arg-bin=faber=/STACK:16777216");
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let locale_root = manifest_dir.join("../../locale");
    let registry_path = locale_root.join("registry.toml");
    println!("cargo:rerun-if-changed={}", registry_path.display());
    let registry_source = fs::read_to_string(&registry_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", registry_path.display()));
    let registry = radix_semantic::locale::load_locale_registry_from_str(&registry_source)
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

    embed_skills(&manifest_dir.join("../../skills/release"), &out_dir);
    embed_reference(&manifest_dir.join("../../corpus/reference"), &out_dir);
    embed_grammar(
        &manifest_dir.join("../../grammar/sources/grammar.jsonl"),
        &out_dir,
    );
    corpus_embed::embed_corpus(&manifest_dir.join("../.."), &out_dir, &locale_ids);
    embed_runtime(&manifest_dir.join("../.."), &out_dir);
    embed_clif_runtime_archive(&manifest_dir.join("../.."), &out_dir);
    let build_commit = emit_build_commit(&manifest_dir.join("../.."));
    emit_build_version(&manifest_dir.join("../.."), &build_commit);
}

fn emit_embedded_locale_table(locales: &[&str], out_dir: &Path) {
    let mut generated = String::from(
        "/// Exact, case-sensitive locale IDs accepted by the embedded loader, in registry display order.\n",
    );
    generated.push_str("pub(crate) const EMBEDDED_LOCALE_IDS: &[&str] = &[\n");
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

/// Embed the source commit in `FABER_BUILD_COMMIT` for binaries run outside a git checkout.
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

/// Embed the user-facing display version (`<version>` or `<version>+edge`) in
/// `FABER_DISPLAY_VERSION`.
///
/// WHY: `Cargo.toml` stays on the last shipped release version while `main` advances, so edge
/// builds inspect the release tag (`faber/v<version>`) or pinned `release-manifest.yaml` (or an
/// explicit `FABER_BUILD_CHANNEL` override) to append `+edge` without breaking `CARGO_PKG_VERSION`
/// semver compatibility contracts.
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

/// Embed the target's runtime archive when requested by the feature.
/// Verification lanes use the existing no-archive path even with default features.
fn embed_clif_runtime_archive(repo_root: &Path, out_dir: &Path) {
    let generated = out_dir.join("clif_runtime_prebuilt.rs");
    // Cargo runs this script for checks too. Recreate the output when a warm
    // target directory switches between verification and packaging.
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
    let clif_root = repo_root.join("runtime/clif");
    println!("cargo:rerun-if-changed={}", clif_root.display());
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
        // Only the path-hygiene remaps cross the nested-build boundary, and
        // the ambient RUSTFLAGS are removed so nothing else crosses it.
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
        // MSVC `lib.exe` writes full absolute `.o` paths into COFF `//` longnames,
        // and `cl.exe` records `.obj` / source paths in `.debug$S` (`S_OBJNAME`,
        // `S_ENVBLOCK`, string table) and `.file` symbols even without `/Zi`.
        // Strip directory prefixes in-place so the embedded archive passes `scan-release-leakage`.
        let mut bytes =
            fs::read(&archive).unwrap_or_else(|err| panic!("read {}: {err}", archive.display()));
        build_env::sanitize_coff_archive_paths(&mut bytes);
        fs::write(&embedded_archive, &bytes)
            .unwrap_or_else(|err| panic!("write {}: {err}", embedded_archive.display()));
    }
    write_if_changed(&generated, generated_src.as_bytes());
    write_if_changed(&clif_stamp_path, clif_stamp.as_bytes());
}

/// Repository-relative roots whose files the binary carries. A root absent
/// from the tree (a checkout without the target runtimes) is not embedded.
const RUNTIME_ROOTS: &[&str] = &[
    "runtime/rust",
    "crates/radix-abi",
    "crates/faber-leaf",
    "native/norma/src",
    "native/norma/locale",
];

/// Repository-relative single files the binary carries (Norma manifests the
/// library resolver reads).
const RUNTIME_FILES: &[&str] = &["native/norma/faber.toml", "native/norma/cista.toml"];

/// Write `runtime_embedded.rs`: `EMBEDDED_RUNTIME` (sorted repo-relative path
/// and `include_bytes!` of the file) and `EMBEDDED_RUNTIME_DIGEST` (FNV-1a 64
/// over paths and bytes, so the extraction directory tracks the content).
fn embed_runtime(repo_root: &Path, out_dir: &Path) {
    let repo_root = repo_root.canonicalize().unwrap_or_else(|err| {
        panic!("repository root {}: {err}", repo_root.display());
    });
    let stamped_norma_src = precompile_embedded_norma(&repo_root, out_dir);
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
    // Substitute stamped OUT_DIR copies for tracked native/norma/src/**/*.fab so
    // materialized embedded Norma carries fresh sexp sections; tracked sources
    // in the checkout are never mutated.
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for file in &files {
        let relative = file
            .strip_prefix(&repo_root)
            .expect("runtime file under repository root")
            .to_str()
            .expect("utf-8 runtime path")
            .replace('\\', "/");
        if relative.starts_with("native/norma/src/") && relative.ends_with(".fab") {
            continue;
        }
        entries.push((relative, file.clone()));
    }
    let mut stamped_files = Vec::new();
    collect_runtime_files(&stamped_norma_src, &mut stamped_files);
    stamped_files.sort();
    for file in stamped_files {
        let rel = file
            .strip_prefix(&stamped_norma_src)
            .expect("stamped norma file");
        entries.push((
            format!(
                "native/norma/src/{}",
                rel.to_string_lossy().replace('\\', "/")
            ),
            file,
        ));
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

/// Precompile `native/norma/src/**/*.fab` into `OUT_DIR/norma-precompiled/src`
/// with fresh policy-neutral `+++ sexp hir` (and eligible `+++ sexp mir`)
/// sections. Returns the stamped src dir. Never writes tracked sources.
fn precompile_embedded_norma(repo_root: &Path, out_dir: &Path) -> PathBuf {
    let norma_root = repo_root.join("native/norma");
    for watched in [
        norma_root.join("faber.toml"),
        norma_root.join("cista.toml"),
        norma_root.join("src"),
        repo_root.join("native/norma/locale"),
    ] {
        println!("cargo:rerun-if-changed={}", watched.display());
    }
    let src_dir = norma_root.join("src");
    let mut watched_files = Vec::new();
    if src_dir.is_dir() {
        collect_runtime_files(&src_dir, &mut watched_files);
        watched_files.sort();
        for file in &watched_files {
            println!("cargo:rerun-if-changed={}", file.display());
        }
    }
    let en_pack_path = repo_root.join("locale/en/pack.toml");
    let mut norma_hasher = Fnv1a64::new();
    norma_hasher.feed_build_script_identity();
    norma_hasher.feed_file_contents(&en_pack_path);
    norma_hasher.feed_file_contents(&norma_root.join("faber.toml"));
    norma_hasher.feed_file_contents(&norma_root.join("cista.toml"));
    let mut norma_locale_files = Vec::new();
    let norma_locale_dir = norma_root.join("locale");
    if norma_locale_dir.is_dir() {
        collect_runtime_files(&norma_locale_dir, &mut norma_locale_files);
        norma_locale_files.sort();
        for file in &norma_locale_files {
            norma_hasher.feed_file_contents(file);
        }
    }
    for file in &watched_files {
        norma_hasher.feed_file_contents(file);
    }
    let norma_stamp = norma_hasher.finish_hex();
    let norma_stamp_path = out_dir.join(".norma-precompiled.stamp");
    let out_src = out_dir.join("norma-precompiled/src");
    if stamp_matches(&norma_stamp_path, &norma_stamp)
        && out_src.is_dir()
        && fs::read_dir(&out_src)
            .ok()
            .and_then(|mut it| it.next())
            .is_some()
    {
        return out_src;
    }

    let en_pack = radix_semantic::locale::LocalePack::from_toml_path(&en_pack_path)
        .unwrap_or_else(|err| panic!("load English pack {}: {err}", en_pack_path.display()));
    if out_src.exists() {
        fs::remove_dir_all(out_src.parent().expect("norma-precompiled dir"))
            .unwrap_or_else(|err| panic!("clear stamped norma dir: {err}"));
    }
    fs::create_dir_all(&out_src)
        .unwrap_or_else(|err| panic!("create {}: {err}", out_src.display()));
    let report = radix_program::norma_precompile::precompile_norma_sources(
        &repo_root.join("native"),
        &out_src,
        &en_pack,
    )
    .unwrap_or_else(|err| panic!("precompile embedded native/norma: {err}"));
    write_if_changed(&norma_stamp_path, norma_stamp.as_bytes());
    println!(
        "cargo:warning=norma precompiled: {} modules, {} with +++ sexp mir",
        report.modules, report.mir_modules
    );
    out_src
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

/// Write `reference_embedded.rs`: one `include_str!` per exemplum that
/// declares `explains`, sorted by corpus-relative path.
fn embed_reference(corpus: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-changed={}", corpus.display());
    let corpus = corpus.canonicalize().unwrap_or_else(|err| {
        panic!("corpus {}: {err}", corpus.display());
    });
    let mut files = Vec::new();
    collect_explaining_exempla(&corpus, &mut files);
    files.sort();

    let mut generated = String::from("static EMBEDDED_EXEMPLA: &[(&str, &str)] = &[\n");
    for file in &files {
        let relative = file
            .strip_prefix(&corpus)
            .expect("exemplum under corpus")
            .to_str()
            .expect("utf-8 corpus path")
            .replace('\\', "/");
        writeln!(
            generated,
            "    ({relative:?}, include_str!({:?})),",
            file.to_str().expect("utf-8 corpus path")
        )
        .expect("write to String");
    }
    generated.push_str("];\n");
    writeln!(
        generated,
        "static EMBEDDED_LEGACY_REDIRECTS: &str = include_str!({:?});",
        corpus
            .join("legacy-redirects.toml")
            .to_str()
            .expect("utf-8 corpus path")
    )
    .expect("write to String");

    let target = out_dir.join("reference_embedded.rs");
    write_if_changed(&target, generated.as_bytes());
}

/// Write `grammar_embedded.rs`: `EMBEDDED_GRAMMAR_JSONL` from `grammar/sources/grammar.jsonl`.
fn embed_grammar(grammar_jsonl: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-changed={}", grammar_jsonl.display());
    let canonical = grammar_jsonl.canonicalize().unwrap_or_else(|err| {
        panic!("grammar {}: {err}", grammar_jsonl.display());
    });
    let generated = format!(
        "static EMBEDDED_GRAMMAR_JSONL: &str = include_str!({:?});\n",
        canonical.to_str().expect("utf-8 grammar path")
    );
    let target = out_dir.join("grammar_embedded.rs");
    write_if_changed(&target, generated.as_bytes());
}

fn collect_explaining_exempla(dir: &Path, files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!("read {}: {err}", dir.display());
    });
    for entry in entries {
        let path = entry
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .path();
        if path.is_dir() {
            collect_explaining_exempla(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "fab") && declares_explains(&path) {
            files.push(path);
        }
    }
}

/// Whether the frontmatter block has an `explains` key. The block is the bare
/// `+++` pair or the `+++ toml` section; either ends at the next `+++` line.
fn declares_explains(path: &Path) -> bool {
    let text = fs::read_to_string(path).unwrap_or_else(|err| {
        panic!("read {}: {err}", path.display());
    });
    let mut lines = text.lines();
    if !matches!(lines.next(), Some("+++" | "+++ toml")) {
        return false;
    }
    lines
        .take_while(|line| !line.starts_with("+++"))
        .any(|line| line.starts_with("explains ="))
}

fn compile_pack(locale_root: &Path, artifact_dir: &Path, locale: &str) {
    let pack_dir = locale_root.join(locale);
    let src = pack_dir.join("pack.toml");
    // Watch the whole locale directory: pack validation also checks the
    // exemplar files referenced relative to the pack.
    println!("cargo:rerun-if-changed={}", pack_dir.display());
    // The merged diagnostic catalog depends on every shard, so name the shard
    // directory and each shard explicitly instead of relying on the scan above.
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
    let pack = radix_semantic::locale::LocalePack::from_toml_path(&src).unwrap_or_else(|err| {
        let details = radix_semantic::locale::format_locale_pack_load_error(&err);
        panic!("reader pack {} failed validation: {details}", src.display());
    });
    let bytes = postcard::to_allocvec(&pack.to_image()).unwrap_or_else(|err| {
        panic!("serialize pack image {locale}: {err}");
    });
    write_if_changed(&dest, &bytes);
    write_if_changed(&stamp_path, pack_stamp.as_bytes());
}

/// Sorted `*.toml` diagnostic shards in `shard_dir`, matching the loader's read set.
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

fn embed_skills(root: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-changed={}", root.display());
    let root = root.canonicalize().expect("skills directory");
    let mut files = Vec::new();
    collect_runtime_files(&root, &mut files);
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
