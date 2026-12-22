//! Closures capturing a value whose type carries a run-time size lower through the package
//! MIR driver: the closure body binds the size its captured value's type names, so a capture
//! of `Weights<size D>` validates and a call needing `D` as a hidden size argument receives it.

use super::*;

const MAIN: &str = r#"class Weights<size D> {
    let tensor<f32, [D]> out_norm
}

class Model {
    let (signed) → string run
    let (signed) → signed count
}

fn use_weights<size D>(Weights<size D> w, signed k) → string {
    return "k=§"(k)
}

fn build(signed d) → Model {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    let Weights<size D> w ← Weights<size D> { out_norm = n }
    return Model {
        run = fn (signed k) → string ∴ use_weights(w, k),
        count = fn (signed ignored) → signed ∴ w.out_norm.length()
    }
}

main {
    let Model model ← build(3)
    print model.run(5)
    print model.count(0)
}
"#;

fn write_package(dir: &Path, main: &str) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "captured-runtime-size"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("main.fab"), main).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn closures_sharing_a_captured_runtime_size_class_value_link() {
    let dir = crate::test_support::test_temp_dir("captured-runtime-size");
    let entry = write_package(dir.as_ref(), MAIN);
    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    with_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            validate_program(lowered.validated.program(), lowered.validated.validation())
                .expect("the linked closures validate");
        },
    )
    .unwrap_or_else(|errors| panic!("package must lower, got {errors:?}"));
}
