//! Embeds the `faber` Rust runtime, so an installed plugin builds
//! runtime-backed programs without a source checkout.
//!
//! The table holds `runtime/rust` from this repository and `crates/faber-leaf`
//! and its `faber-channel-wire` dependency from the same checkout.
//! `src/embedded_runtime.rs` writes it out again at the same relative paths.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

#[path = "../../emitters-gen/norma_fingerprint.rs"]
mod norma_fingerprint;
#[path = "../../emitters-gen/stage1_build.rs"]
mod stage1_build;
#[path = "../../emitters-gen/validate_generated.rs"]
mod validate_generated;

const RUNTIME_MANIFEST: &str = "runtime/rust/Cargo.toml";
const EMBEDDED_LEAF_LINE: &str =
    r#"faber-leaf = { path = "../../crates/faber-leaf", optional = true }"#;

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=runtime/rust");
    println!("cargo:rerun-if-changed=runtime/rust-base");

    let mut entries = Vec::new();
    collect(
        &root.join("runtime/rust/src"),
        "runtime/rust/src",
        &mut entries,
    );
    collect(
        &root.join("runtime/rust-base/src"),
        "runtime/rust-base/src",
        &mut entries,
    );
    entries.push((
        "runtime/rust-base/Cargo.toml".to_owned(),
        root.join("runtime/rust-base/Cargo.toml"),
    ));
    let leaf = faber_leaf_dir(&root);
    println!(
        "cargo:rerun-if-changed={}",
        leaf.join("Cargo.toml").display()
    );
    println!("cargo:rerun-if-changed={}", leaf.join("src").display());
    collect(&leaf.join("src"), "crates/faber-leaf/src", &mut entries);
    entries.push((
        "crates/faber-leaf/Cargo.toml".to_owned(),
        leaf.join("Cargo.toml"),
    ));

    let leaf_routes = root.join("../../crates/faber-leaf-routes");
    println!(
        "cargo:rerun-if-changed={}",
        leaf_routes.join("Cargo.toml").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        leaf_routes.join("src").display()
    );
    collect(
        &leaf_routes.join("src"),
        "crates/faber-leaf-routes/src",
        &mut entries,
    );
    entries.push((
        "crates/faber-leaf-routes/Cargo.toml".to_owned(),
        leaf_routes.join("Cargo.toml"),
    ));

    let wire = root.join("../../crates/faber-channel-wire");
    println!(
        "cargo:rerun-if-changed={}",
        wire.join("Cargo.toml").display()
    );
    println!("cargo:rerun-if-changed={}", wire.join("src").display());
    collect(
        &wire.join("src"),
        "crates/faber-channel-wire/src",
        &mut entries,
    );
    entries.push((
        "crates/faber-channel-wire/Cargo.toml".to_owned(),
        wire.join("Cargo.toml"),
    ));

    let manifest = out_dir.join("runtime-Cargo.toml");
    write(&manifest, &path_dependency_manifest(&root));
    entries.push((RUNTIME_MANIFEST.to_owned(), manifest));
    entries.sort();

    // FNV-1a 64 over paths and bytes: the extraction directory follows the content.
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    let mut table = String::from("static EMBEDDED_RUNTIME: &[(&str, &[u8])] = &[\n");
    for (relative, file) in &entries {
        let bytes = fs::read(file).unwrap_or_else(|err| panic!("read {}: {err}", file.display()));
        let length = (bytes.len() as u64).to_le_bytes();
        for byte in relative.bytes().chain([0]).chain(length).chain(bytes) {
            digest = (digest ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let file = file.to_str().expect("utf-8 runtime path");
        writeln!(table, "    ({relative:?}, include_bytes!({file:?})),").expect("write to String");
    }
    table.push_str("];\n");
    writeln!(
        table,
        "const EMBEDDED_RUNTIME_DIGEST: &str = \"{digest:016x}\";"
    )
    .expect("write to String");
    write(&out_dir.join("runtime_embedded.rs"), &table);
    embed_norma(&root, &out_dir);
}

/// Embed the Stage-1 Norma library when building the product. A standalone
/// emitter can still be built before Stage 1 has generated the library.
fn embed_norma(root: &Path, out_dir: &Path) {
    let workspace = root.join("../..");
    let digest = norma_fingerprint::inputs(&workspace, true);
    println!("cargo:rustc-env=FABER_NORMA_INPUTS={digest}");
    println!("cargo:rerun-if-env-changed=FABER_GENERATED_EMITTERS_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    println!("cargo:rerun-if-changed=../../emitters-gen/validate_generated.rs");
    println!("cargo:rerun-if-changed=../../emitters-gen/stage1_build.rs");
    let explicit = env::var_os("FABER_GENERATED_EMITTERS_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let generated_dir = explicit.clone().unwrap_or_else(|| {
        env::var_os("CARGO_TARGET_DIR")
            .map_or_else(
                || root.join("../../target"),
                |dir| root.join("../..").join(dir),
            )
            .join("generated-emitters")
    });
    let source = generated_dir.join("norma.rs");
    if source.is_file() || explicit.is_some() {
        println!("cargo:rerun-if-changed={}", source.display());
    } else if generated_dir.is_dir() {
        println!("cargo:rerun-if-changed={}", generated_dir.display());
    } else {
        // Track just the generated directory, not the entire Cargo target tree.
        let _ = fs::create_dir_all(&generated_dir);
        println!("cargo:rerun-if-changed={}", generated_dir.display());
    }
    // Prefer a fresh Stage-1 emission through faber-thin (the
    // build-time generation path shared with faber-gen-norma);
    // fall back to the cache file only when no thin binary exists
    // (pre-generated locked-release reuse), and to no embedded
    // Norma for standalone emitter builds before Stage 1.
    let thin = stage1_build::find_thin(&workspace)
        .filter(|thin| stage1_build::thin_is_current(thin, &workspace));
    let stamped = match thin {
        Some(thin) => {
            let pkg_dir = workspace.join("native/norma");
            stage1_build::rerun_for_package(&pkg_dir, &thin);
            let raw = stage1_build::emit_library(&thin, &workspace, &pkg_dir, false);
            assert!(
                validate_generated::valid_norma_library(&raw),
                "invalid generated Norma source; regenerate with faber-thin"
            );
            let stamped = format!(
                "// faber-norma-v1 {digest} {}\n{raw}",
                handroll::sha256_hex(raw.as_bytes())
            );
            stage1_build::write_cached(&workspace, "norma", &stamped);
            stamped
        }
        None => {
            if !source.is_file() {
                assert!(
                    explicit.is_none(),
                    "missing generated Norma source {} and no faber-thin binary found",
                    source.display()
                );
                write(
                    &out_dir.join("norma_embedded.rs"),
                    "const EMBEDDED_NORMA: Option<&str> = None;\n",
                );
                return;
            }
            fs::read_to_string(&source)
                .unwrap_or_else(|err| panic!("read {}: {err}", source.display()))
        }
    };
    let raw = &stamped;
    let raw = match norma_fingerprint::verify(&raw, &digest) {
        Ok(payload) => payload,
        Err(reason) => {
            let message = format!(
                "stale Norma artifact {} ({reason}). Rebuild faber-thin and run scripta/generate-fab-emitters",
                source.display()
            );
            assert!(explicit.is_none(), "{message}");
            // A previous local build must not prevent Stage 1 from regenerating itself.
            println!("cargo:warning={message}");
            println!("cargo:rustc-env=FABER_STALE_NORMA=1");
            write(
                &out_dir.join("norma_embedded.rs"),
                "const EMBEDDED_NORMA: Option<&str> = None;\n",
            );
            return;
        }
    };
    assert!(
        validate_generated::valid_norma_library(raw),
        "invalid generated Norma source {}; regenerate with faber-thin",
        source.display()
    );
    let prepared: String = raw
        .lines()
        .filter(|line| !line.trim_start().starts_with("#![allow("))
        .flat_map(|line| [line, "\n"])
        .collect();
    write(&out_dir.join("norma.rs"), &prepared);
    write(
        &out_dir.join("norma_embedded.rs"),
        "const EMBEDDED_NORMA: Option<&str> = Some(include_str!(concat!(env!(\"OUT_DIR\"), \"/norma.rs\")));\n",
    );
}

/// The runtime's manifest with `name = "faber"`, standalone `[workspace]`, and
/// `faber-leaf` pointed at the embedded tree layout.
fn path_dependency_manifest(root: &Path) -> String {
    let runtime = fs::read_to_string(root.join(RUNTIME_MANIFEST))
        .unwrap_or_else(|err| panic!("read {RUNTIME_MANIFEST}: {err}"));
    let mut replaced_leaf = false;
    let mut replaced_name = false;
    let mut out = String::with_capacity(runtime.len() + 32);
    for line in runtime.lines() {
        if line == r#"name = "faber-rt-rust""# && !replaced_name {
            out.push_str("name = \"faber\"\n");
            replaced_name = true;
        } else if line.starts_with("faber-leaf = ") {
            out.push_str(EMBEDDED_LEAF_LINE);
            out.push('\n');
            replaced_leaf = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !out.contains("\n[workspace]\n") {
        out.push_str("\n[workspace]\n");
    }
    assert!(
        replaced_leaf,
        "{RUNTIME_MANIFEST} must declare a `faber-leaf = ...` dependency"
    );
    out
}

/// In-tree `crates/faber-leaf` relative to `emitters-rs/rust`.
fn faber_leaf_dir(root: &Path) -> PathBuf {
    let dir = root.join("../../crates/faber-leaf");
    fs::canonicalize(&dir).unwrap_or_else(|err| panic!("{}: {err}", dir.display()))
}

/// Every source file below `dir` except the test modules, which only a
/// `cfg(test)` build loads.
fn collect(dir: &Path, relative: &str, entries: &mut Vec<(String, PathBuf)>) {
    let listing = fs::read_dir(dir).unwrap_or_else(|err| panic!("read {}: {err}", dir.display()));
    for entry in listing {
        let entry = entry.expect("directory entry");
        let name = entry.file_name().into_string().expect("utf-8 file name");
        let (path, relative) = (entry.path(), format!("{relative}/{name}"));
        if path.is_dir() {
            collect(&path, &relative, entries);
        } else if name.ends_with(".rs") && !name.ends_with("_test.rs") {
            entries.push((relative, path));
        }
    }
}

fn write(path: &Path, text: &str) {
    fs::write(path, text).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
}
