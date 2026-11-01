//! Compress `locale/<id>/pack.toml` into `OUT_DIR` gzip artifacts.
//!
//! The eight language packs are the authoring source of truth. The `faber`
//! binary embeds the compressed bytes and decompresses only the selected
//! locale at runtime.
//!
//! It embeds the `faber explain` reference: every corpus exemplum whose
//! frontmatter declares `explains = [...]`, plus `legacy-redirects.toml`.
//!
//! It embeds the runtime support sources (`runtime/*`, `crates/radix-abi`)
//! so an installed binary can materialize a path-dependency root, and the
//! Norma library (`lib/norma` source, locale packs and manifests) so an
//! installed binary resolves `norma:*` without a checkout.
//!
//! With the `prebuilt-llvm-runtime` and `prebuilt-clif-runtime` features
//! (release builds) it also builds the `llvm-host` and `clif` runtime
//! archives for the target triple and embeds them, so a release `faber`
//! links native programs without a Rust toolchain.

use flate2::Compression;
use flate2::write::GzEncoder;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const LOCALES: &[&str] = &["ar", "en", "hi", "la", "th-TH", "vi", "zh-Hans", "zh-Hant"];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let locale_root = manifest_dir.join("../../locale");
    let artifact_dir = out_dir.join("locale");
    fs::create_dir_all(&artifact_dir).unwrap_or_else(|err| {
        panic!("create {}: {err}", artifact_dir.display());
    });

    for locale in LOCALES {
        compress_pack(&locale_root, &artifact_dir, locale);
    }

    embed_reference(&manifest_dir.join("../../corpus"), &out_dir);
    embed_runtime(&manifest_dir.join("../.."), &out_dir);
    embed_llvm_runtime_archive(&manifest_dir.join("../.."), &out_dir);
    embed_clif_runtime_archive(&manifest_dir.join("../.."), &out_dir);
}

/// The `--remap-path-prefix=OLD=NEW` pairs of the outer build's rustflags,
/// or an empty vector when the outer build sets none.
///
/// Cargo does not hand `RUSTFLAGS` itself to build scripts; it exposes the
/// effective flags as `CARGO_ENCODED_RUSTFLAGS` (flags separated by `\u{1f}`).
/// Both the `--remap-path-prefix=X` and `--remap-path-prefix X` spellings are
/// recognized; every other flag stays with the outer build.
fn outer_remap_pairs() -> Vec<(String, String)> {
    let outer: Vec<String> = if let Some(encoded) = env::var_os("CARGO_ENCODED_RUSTFLAGS") {
        encoded
            .to_string_lossy()
            .split('\u{1f}')
            .filter(|flag| !flag.is_empty())
            .map(str::to_string)
            .collect()
    } else if let Some(rustflags) = env::var_os("RUSTFLAGS") {
        rustflags
            .to_string_lossy()
            .split_whitespace()
            .map(str::to_string)
            .collect()
    } else {
        Vec::new()
    };
    let mut remaps = Vec::new();
    let mut flags = outer.iter().peekable();
    while let Some(flag) = flags.next() {
        if let Some(value) = flag
            .strip_prefix("--remap-path-prefix=")
            .and_then(|value| value.split_once('='))
        {
            remaps.push((value.0.to_string(), value.1.to_string()));
        } else if flag == "--remap-path-prefix" {
            if let Some(value) = flags.peek().and_then(|next| next.split_once('=')) {
                remaps.push((value.0.to_string(), value.1.to_string()));
            }
        }
    }
    remaps
}

/// Environment for a nested runtime-archive build (the `runtime/llvm` and
/// `runtime/clif` static archives embedded by the `prebuilt-*-runtime`
/// features).
///
/// The outer build's rustc flags belong to the outer build, so this clears
/// `RUSTFLAGS` entirely — with one exception: the outer `--remap-path-prefix`
/// flags must reach the nested build too, because the built archive is
/// embedded byte-for-byte into the shipped binary and an unremapped checkout
/// or registry path inside it (a panic location, or a C crate's DWARF) would
/// leak into the release binary (`scripta/scan-release-leakage`). The remaps
/// are forwarded twice: as `RUSTFLAGS` for the nested rustc invocations, and
/// as `-fdebug-prefix-map`/`-ffile-prefix-map` C flags for the C and assembly
/// objects the runtime's C crates (for example `ring`'s pregenerated
/// assembly) compile through their build scripts. A workflow build that sets
/// no `RUSTFLAGS` gets exactly the old behavior.
fn nested_runtime_env() -> Vec<(String, String)> {
    let remaps = outer_remap_pairs();
    if remaps.is_empty() {
        return Vec::new();
    }
    let rustflags = remaps
        .iter()
        .map(|(old, new)| format!("--remap-path-prefix={old}={new}"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut cflags = String::new();
    for (old, new) in &remaps {
        if !cflags.is_empty() {
            cflags.push(' ');
        }
        cflags.push_str(&format!("-fdebug-prefix-map={old}={new}"));
        cflags.push(' ');
        cflags.push_str(&format!("-ffile-prefix-map={old}={new}"));
    }
    vec![
        ("RUSTFLAGS".to_string(), rustflags),
        ("CFLAGS".to_string(), cflags.clone()),
        ("TARGET_CFLAGS".to_string(), cflags),
    ]
}

/// Write `llvm_runtime_prebuilt.rs`: `PREBUILT_LLVM_RUNTIME`, the target triple
/// and bytes of the `runtime/llvm` static archive when the
/// `prebuilt-llvm-runtime` feature is on, else `None`. The archive is built
/// here, once per release build, with the same `cargo` that runs this script
/// (`--locked`, release, its own target directory under `OUT_DIR`).
fn embed_llvm_runtime_archive(repo_root: &Path, out_dir: &Path) {
    let generated = out_dir.join("llvm_runtime_prebuilt.rs");
    if env::var_os("CARGO_FEATURE_PREBUILT_LLVM_RUNTIME").is_none() {
        fs::write(
            &generated,
            "pub(crate) static PREBUILT_LLVM_RUNTIME: Option<(&str, &[u8])> = None;\n",
        )
        .unwrap_or_else(|err| panic!("write {}: {err}", generated.display()));
        return;
    }
    let repo_root = repo_root.canonicalize().unwrap_or_else(|err| {
        panic!("repository root {}: {err}", repo_root.display());
    });
    let target = env::var("TARGET").expect("TARGET");
    let manifest = repo_root.join("runtime/llvm/Cargo.toml");
    let target_dir = out_dir.join("llvm-runtime-target");
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = std::process::Command::new(cargo)
        .args(["build", "--release", "--locked", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir)
        .args(["--target", &target])
        // The outer build's flags and jobserver belong to the outer build —
        // except the path-hygiene remaps: the archive is embedded in the
        // shipped binary, so an unremapped checkout or registry path in a
        // runtime crate's panic location leaks into the release binary
        // (scan-release-leakage). `nested_runtime_env` forwards exactly the
        // `--remap-path-prefix` flags and clears everything else.
        .envs(nested_runtime_env())
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .status()
        .unwrap_or_else(|err| panic!("run cargo for the llvm-host runtime archive: {err}"));
    assert!(
        status.success(),
        "building the llvm-host runtime archive for {target} failed"
    );
    let archive = target_dir
        .join(&target)
        .join("release")
        .join("libfaber_host_llvm.a");
    assert!(
        archive.is_file(),
        "the llvm-host runtime archive is missing at {}",
        archive.display()
    );
    fs::write(
        &generated,
        format!(
            "pub(crate) static PREBUILT_LLVM_RUNTIME: Option<(&str, &[u8])> = Some(({target:?}, include_bytes!({:?})));\n",
            archive.to_str().expect("utf-8 archive path")
        ),
    )
    .unwrap_or_else(|err| panic!("write {}: {err}", generated.display()));
}

/// Write `clif_runtime_prebuilt.rs`: `PREBUILT_CLIF_RUNTIME`, the target triple
/// and bytes of the `runtime/clif` static archive when the
/// `prebuilt-clif-runtime` feature is on, else `None`. The archive is built
/// here, once per release build, with the same `cargo` that runs this script
/// (`--locked`, release, its own target directory under `OUT_DIR`), exactly
/// like the llvm-host archive above.
fn embed_clif_runtime_archive(repo_root: &Path, out_dir: &Path) {
    let generated = out_dir.join("clif_runtime_prebuilt.rs");
    if env::var_os("CARGO_FEATURE_PREBUILT_CLIF_RUNTIME").is_none() {
        fs::write(
            &generated,
            "pub(crate) static PREBUILT_CLIF_RUNTIME: Option<(&str, &[u8])> = None;\n",
        )
        .unwrap_or_else(|err| panic!("write {}: {err}", generated.display()));
        return;
    }
    let repo_root = repo_root.canonicalize().unwrap_or_else(|err| {
        panic!("repository root {}: {err}", repo_root.display());
    });
    let target = env::var("TARGET").expect("TARGET");
    let manifest = repo_root.join("runtime/clif/Cargo.toml");
    let target_dir = out_dir.join("clif-runtime-target");
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = std::process::Command::new(cargo)
        .args(["build", "--release", "--locked", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir)
        .args(["--target", &target])
        // Same env policy as the llvm-host archive above: only the remaps
        // cross the nested-build boundary.
        .envs(nested_runtime_env())
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .status()
        .unwrap_or_else(|err| panic!("run cargo for the clif runtime archive: {err}"));
    assert!(
        status.success(),
        "building the clif runtime archive for {target} failed"
    );
    let archive = target_dir
        .join(&target)
        .join("release")
        .join("libfaber_rt_clif.a");
    assert!(
        archive.is_file(),
        "the clif runtime archive is missing at {}",
        archive.display()
    );
    fs::write(
        &generated,
        format!(
            "pub(crate) static PREBUILT_CLIF_RUNTIME: Option<(&str, &[u8])> = Some(({target:?}, include_bytes!({:?})));\n",
            archive.to_str().expect("utf-8 archive path")
        ),
    )
    .unwrap_or_else(|err| panic!("write {}: {err}", generated.display()));
}

/// Repository-relative roots whose files the binary carries. A root absent
/// from the tree (a checkout without the target runtimes) is not embedded.
const RUNTIME_ROOTS: &[&str] = &[
    "runtime/rust",
    "runtime/go",
    "runtime/typescript",
    "runtime/swift",
    "runtime/llvm",
    "runtime/c",
    "crates/radix-abi",
    "crates/faber-leaf",
    "lib/norma/src",
    "lib/norma/locale",
];

/// Repository-relative single files the binary carries (Norma manifests the
/// library resolver reads).
const RUNTIME_FILES: &[&str] = &["lib/norma/faber.toml", "lib/norma/cista.toml"];

/// Write `runtime_embedded.rs`: `EMBEDDED_RUNTIME` (sorted repo-relative path
/// and `include_bytes!` of the file) and `EMBEDDED_RUNTIME_DIGEST` (FNV-1a 64
/// over paths and bytes, so the extraction directory tracks the content).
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
    let mut generated = String::from("static EMBEDDED_RUNTIME: &[(&str, &[u8])] = &[\n");
    for file in &files {
        let relative = file
            .strip_prefix(&repo_root)
            .expect("runtime file under repository root")
            .to_str()
            .expect("utf-8 runtime path")
            .replace('\\', "/");
        let bytes = fs::read(file).unwrap_or_else(|err| {
            panic!("read {}: {err}", file.display());
        });
        feed(relative.as_bytes());
        feed(&[0]);
        feed(&(bytes.len() as u64).to_le_bytes());
        feed(&bytes);
        writeln!(
            generated,
            "    ({relative:?}, include_bytes!({:?})),",
            file.to_str().expect("utf-8 runtime path")
        )
        .expect("write to String");
    }
    generated.push_str("];\n");
    writeln!(
        generated,
        "const EMBEDDED_RUNTIME_DIGEST: &str = \"{digest:016x}\";"
    )
    .expect("write to String");

    let target = out_dir.join("runtime_embedded.rs");
    fs::write(&target, generated).unwrap_or_else(|err| {
        panic!("write {}: {err}", target.display());
    });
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
            let ts_lock = path.extension().is_some_and(|ext| ext == "lock")
                && path
                    .components()
                    .any(|c| c.as_os_str() == std::ffi::OsStr::new("typescript"));
            if !ts_lock {
                files.push(path);
            }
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
    fs::write(&target, generated).unwrap_or_else(|err| {
        panic!("write {}: {err}", target.display());
    });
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

/// Whether the `+++` frontmatter block has an `explains` key.
fn declares_explains(path: &Path) -> bool {
    let text = fs::read_to_string(path).unwrap_or_else(|err| {
        panic!("read {}: {err}", path.display());
    });
    let mut lines = text.lines();
    if lines.next() != Some("+++") {
        return false;
    }
    lines
        .take_while(|line| *line != "+++")
        .any(|line| line.starts_with("explains ="))
}

fn compress_pack(locale_root: &Path, artifact_dir: &Path, locale: &str) {
    let src = locale_root.join(locale).join("pack.toml");
    println!("cargo:rerun-if-changed={}", src.display());
    let raw = fs::read(&src).unwrap_or_else(|err| {
        panic!("read reader pack {}: {err}", src.display());
    });
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(&raw).unwrap_or_else(|err| {
        panic!("gzip {locale}: {err}");
    });
    let gz = encoder.finish().unwrap_or_else(|err| {
        panic!("gzip finish {locale}: {err}");
    });
    let dest = artifact_dir.join(format!("{locale}.pack.toml.gz"));
    fs::write(&dest, gz).unwrap_or_else(|err| {
        panic!("write {}: {err}", dest.display());
    });
}
