use std::path::PathBuf;
use std::{env, fs};

const TARGET: &str = "haskell";

fn main() {
    println!("cargo:rerun-if-env-changed=FABER_GENERATED_EMITTERS_DIR");
    println!("cargo:rerun-if-changed=build.rs");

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
    println!("cargo:rerun-if-changed={}", source_path.display());

    let generated = if source_path.is_file() {
        let raw = fs::read_to_string(&source_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", source_path.display()));
        transform_generated(&raw, &source_path)
    } else if explicit_dir.is_some() {
        panic!(
            "missing Stage-1 generated emitter source {}; run `./scripta/generate-fab-emitters {TARGET}` first",
            source_path.display()
        );
    } else {
        format!(
            "fn generated_main() {{\n    let _ = faber::stdout::ewrite_raw(\"error: {TARGET} emitter was built without Stage-1 generation; run `./scripta/generate-fab-emitters {TARGET}`\\n\");\n    faber::trap::fail(\"missing Stage-1 generated emitter\");\n}}\n"
        )
    };

    fs::write(out_dir.join("generated.rs"), generated).expect("write generated.rs");
}

fn transform_generated(raw: &str, path: &std::path::Path) -> String {
    let mut out = String::with_capacity(raw.len() + 32);
    let mut renamed_main = false;
    for line in raw.lines() {
        if line.trim_start().starts_with("#![allow(") {
            continue;
        }
        if line == "fn main() {" && !renamed_main {
            out.push_str("fn generated_main() {\n");
            renamed_main = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(
        renamed_main,
        "generated emitter {} did not contain top-level `fn main() {{`",
        path.display()
    );
    out
}
