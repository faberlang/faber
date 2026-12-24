#[path = "../shared_records.rs"]
mod shared_records;
use std::path::{Path, PathBuf};
use std::{env, fs};

#[path = "../validate_generated.rs"]
mod validate_generated;

const TARGET: &str = "isa";

fn main() {
    println!("cargo:rustc-check-cfg=cfg(faber_generated_isa)");
    println!("cargo:rerun-if-env-changed=FABER_GENERATED_EMITTERS_DIR");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../shared_records.rs");
    println!("cargo:rerun-if-changed=../validate_generated.rs");

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let explicit_dir = env::var_os("FABER_GENERATED_EMITTERS_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let source_path = match &explicit_dir {
        Some(dir) => dir.join(format!("{TARGET}.rs")),
        None => manifest_dir
            .join("../../target/generated-emitters")
            .join(format!("{TARGET}.rs")),
    };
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
        println!("cargo:rustc-cfg=faber_generated_isa");
        let raw = fs::read_to_string(&source_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", source_path.display()));
        assert!(
            validate_generated::uses_external_norma(&raw),
            "generated emitter {} does not reference faber_gen_norma; rebuild faber-stage1 with external Norma support and regenerate the Stage-2 sources",
            source_path.display()
        );
        prepare_library(&raw, &source_path)
    } else if explicit_dir.is_some() {
        panic!(
            "missing Stage-1 generated emitter source {}; see emitters-gen/isa/README.md for generation instructions",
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
            "generated emitter library {} unexpectedly contained `fn main() {{`; emit with `--library`",
            path.display()
        );
        out.push_str(line);
        out.push('\n');
    }
    shared_records::prepare(out, TARGET)
}
