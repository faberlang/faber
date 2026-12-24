#[path = "../../emitters-gen/shared_records.rs"]
mod shared_records;
use std::path::{Path, PathBuf};
use std::{env, fs};

#[path = "../../emitters-gen/norma_fingerprint.rs"]
mod norma_fingerprint;
#[path = "../../emitters-gen/validate_generated.rs"]
mod validate_generated;

fn main() {
    println!("cargo:rerun-if-env-changed=FABER_GENERATED_EMITTERS_DIR");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../emitters-gen/shared_records.rs");
    println!("cargo:rerun-if-changed=../../emitters-gen/validate_generated.rs");
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let explicit_dir = env::var_os("FABER_GENERATED_EMITTERS_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let source_path = explicit_dir.as_ref().map_or_else(
        || manifest_dir.join("../../target/generated-emitters/norma.rs"),
        |dir| dir.join("norma.rs"),
    );
    if source_path.is_file() || explicit_dir.is_some() {
        println!("cargo:rerun-if-changed={}", source_path.display());
    } else if let Some(parent) = source_path.parent() {
        if !parent.is_dir() {
            let _ = fs::create_dir_all(parent);
        }
        if parent.is_dir() {
            println!("cargo:rerun-if-changed={}", parent.display());
        }
    }
    let generated = if source_path.is_file() {
        let raw = fs::read_to_string(&source_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", source_path.display()));
        let digest = norma_fingerprint::inputs(&manifest_dir.join("../.."), true);
        let raw = norma_fingerprint::verify(&raw, &digest).unwrap_or_else(|reason| {
            panic!("stale Norma artifact {} ({reason}). Rebuild faber-stage1 and run scripta/generate-fab-emitters", source_path.display())
        });
        assert!(
            validate_generated::valid_norma_library(raw),
            "invalid generated Norma source {}; expected an exported module, no entry main and no external Norma reexports; regenerate with the current faber-stage1",
            source_path.display()
        );
        prepare_library(raw, &source_path)
    } else if explicit_dir.is_some() {
        panic!(
            "missing Stage-1 generated Norma source {}; run `./scripta/generate-fab-emitters` first",
            source_path.display()
        );
    } else {
        String::new()
    };
    let dest = out_dir.join("generated.rs");
    if fs::read_to_string(&dest).ok().as_deref() != Some(generated.as_str()) {
        fs::write(&dest, generated).expect("write generated.rs");
    }
}

fn prepare_library(raw: &str, path: &Path) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        if line.trim_start().starts_with("#![allow(") {
            continue;
        }
        assert!(
            line != "fn main() {",
            "generated Norma library {} unexpectedly contained `fn main() {{`; emit with `--library`",
            path.display()
        );
        out.push_str(line);
        out.push('\n');
    }
    shared_records::prepare(out, "norma")
}
