use std::path::{Path, PathBuf};
use std::{env, fs};

const CRATE_NAME: &str = "radix-target";

fn main() {
    println!("cargo:rerun-if-env-changed=FABER_GENERATED_NATIVE_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let explicit_dir = env::var_os("FABER_GENERATED_NATIVE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let source_path = match &explicit_dir {
        Some(dir) => dir.join(format!("{CRATE_NAME}.rs")),
        None => match env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
            Some(target_dir) => PathBuf::from(target_dir)
                .join("generated-native")
                .join(format!("{CRATE_NAME}.rs")),
            None => manifest_dir
                .join("../../target/generated-native")
                .join(format!("{CRATE_NAME}.rs")),
        },
    };

    if source_path.is_file() {
        println!("cargo:rerun-if-changed={}", source_path.display());
    } else if explicit_dir.is_some() {
        println!("cargo:rerun-if-changed={}", source_path.display());
        if let Some(parent) = source_path.parent()
            && parent.is_dir()
        {
            println!("cargo:rerun-if-changed={}", parent.display());
        }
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
        prepare_library(&raw, &source_path)
    } else {
        missing_stage0_stub(&source_path)
    };

    let dest = out_dir.join("generated.rs");
    if fs::read_to_string(&dest).ok().as_deref() != Some(generated.as_str()) {
        fs::write(&dest, generated).expect("write generated.rs");
    }
}

fn prepare_library(raw: &str, path: &Path) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_header = true;
    let mut allow_paren_depth: usize = 0;

    for line in raw.lines() {
        let trimmed = line.trim_start();
        if allow_paren_depth > 0 {
            for ch in line.chars() {
                match ch {
                    '(' => allow_paren_depth += 1,
                    ')' => allow_paren_depth = allow_paren_depth.saturating_sub(1),
                    _ => {}
                }
            }
            continue;
        }
        if in_header {
            if trimmed.starts_with("#![allow(") {
                for ch in trimmed.chars() {
                    match ch {
                        '(' => allow_paren_depth += 1,
                        ')' => allow_paren_depth = allow_paren_depth.saturating_sub(1),
                        _ => {}
                    }
                }
                continue;
            }
            if !trimmed.is_empty() && !trimmed.starts_with("//") {
                in_header = false;
            }
        }
        assert!(
            line != "fn main() {",
            "generated native library {} unexpectedly contained `fn main() {{`; emit with `--library`",
            path.display()
        );
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn missing_stage0_stub(source_path: &Path) -> String {
    let message = format!(
        "missing Stage-0 generated source {}; run `./scripta/generate-native {CRATE_NAME}` first",
        source_path.display()
    );
    format!("compile_error!({message:?});\n")
}
