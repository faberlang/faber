#[path = "../shared_records.rs"]
mod shared_records;
use std::path::{Path, PathBuf};
use std::{env, fs};

#[path = "../validate_generated.rs"]
mod validate_generated;

const TARGET: &str = "wasm";

fn main() {
    println!("cargo:rustc-check-cfg=cfg(faber_generated_wasm)");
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
        let raw = fs::read_to_string(&source_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", source_path.display()));
        assert!(
            validate_generated::uses_external_norma(&raw),
            "generated emitter {} does not reference faber_gen_norma; rebuild faber-stage1 with external Norma support and regenerate the Stage-2 sources",
            source_path.display()
        );
        println!("cargo:rustc-cfg=faber_generated_wasm");
        prepare_library(&raw, &source_path)
    } else if explicit_dir.is_some() {
        panic!(
            "missing Stage-1 generated emitter source {}; run `./scripta/generate-fab-emitters {TARGET}` first",
            source_path.display()
        );
    } else {
        missing_stage1_stub()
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

fn missing_stage1_stub() -> String {
    format!(
        "pub struct EmitResult {{\n\
             pub ok: bool,\n\
             pub status: i64,\n\
             pub output: Vec<u8>,\n\
             pub refusal_json: String,\n\
         }}\n\
         \n\
         pub fn capabilities_json() -> String {{\n\
             String::new()\n\
         }}\n\
         \n\
         pub fn emit_document(_document: String) -> EmitResult {{\n\
             EmitResult {{\n\
                 ok: false,\n\
                 status: 69,\n\
                 output: Vec::new(),\n\
                 refusal_json: r#\"{{\"kind\":\"refusal\",\"category\":\"unavailable\",\"issue\":\"missing_stage1_emitter\",\"target\":\"{TARGET}\",\"shape\":\"build\",\"message\":\"{TARGET} emitter was built without Stage-1 generation; run `./scripta/generate-fab-emitters {TARGET}`\"}}\"#.to_string(),\n\
             }}\n\
         }}\n\
         \n\
         pub fn emit_document_with_cache(\n\
             _document: String,\n\
             _cache_dir: String,\n\
             _stage_dir: String,\n\
             _max_stage_bytes: i64,\n\
             _stats_file: String,\n\
             _temp_suffix: String,\n\
         ) -> EmitResult {{\n\
             emit_document(String::new())\n\
         }}\n\
         \n\
         pub fn emit_package_dir_with_cache(\n\
             _dir: String,\n\
             _cache_dir: String,\n\
             _stage_dir: String,\n\
             _max_stage_bytes: i64,\n\
             _stats_file: String,\n\
             _temp_suffix: String,\n\
         ) -> EmitResult {{\n\
             emit_document(String::new())\n\
         }}\n"
    )
}
