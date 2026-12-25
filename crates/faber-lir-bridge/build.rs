use std::path::PathBuf;
use std::{env, fs};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(faber_generated_norma)");
    println!("cargo:rerun-if-env-changed=FABER_GENERATED_EMITTERS_DIR");
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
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

    if source_path.is_file() {
        println!("cargo:rustc-cfg=faber_generated_norma");
    }
}
