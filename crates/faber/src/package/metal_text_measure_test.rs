use super::cmd::{compile_package_metal_text, metal_text_kir_library};
use super::mir::with_check_lowered_package_mir;
use super::{config_with_locale, test_support::test_temp_dir};
use radix::module::codegen::Target;
use std::path::{Path, PathBuf};

const COPY_PACKAGE: &str = r#"+++
locale = "en"
+++
@ kernel
@ public
fn copy(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← value
    }
}
main {
    mut tensor<f32, [4]> dst ← tf32[4] {}
    let tensor<f32, [4]> src ← tf32[4] {}
    do device {
        copy(src, mut dst)
    }
    catch err {
        print "failed"
    }
}
"#;

fn package_entry(root: &Path) -> PathBuf {
    std::fs::create_dir_all(root.join("src")).expect("create source directory");
    let entry = root.join("src/main.fab");
    std::fs::write(&entry, COPY_PACKAGE).expect("write package source");
    std::fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "metal-text-measure"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write package manifest");
    entry
}

#[test]
fn metal_text_library_retains_printed_text_and_refusals_separately() {
    let temp = test_temp_dir("metal-text-library");
    let entry = package_entry(temp.path());
    let (config, _) = config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let library = with_check_lowered_package_mir(&config, &entry, |lowered| {
        metal_text_kir_library(lowered, &entry)
    })
    .expect("lower package")
    .expect("print KIR library");

    assert!(library.text.contains("kernel void"), "{}", library.text);
    assert!(library.refused.is_empty(), "{:?}", library.refused);
    assert!(
        compile_package_metal_text(&config, &entry)
            .expect("command emitter should accept a fully printed library")
            .contains("kernel void")
    );
}

/// Partial KIR Metal measurement driver. Run with `MSL_MEASURE_PACKAGE=<package>` and
/// `--ignored --nocapture`; this observes emitted text and refusals without asserting counts.
#[test]
#[ignore = "driver: MSL_MEASURE_PACKAGE"]
fn metal_text_measure_package() {
    let package = std::env::var_os("MSL_MEASURE_PACKAGE").expect("MSL_MEASURE_PACKAGE");
    let package = PathBuf::from(package);
    let entry = if package.is_absolute() {
        package
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(package)
    };
    let (config, _) = config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let (library, names, entries) = with_check_lowered_package_mir(&config, &entry, |lowered| {
        let library = metal_text_kir_library(lowered, &entry)?;
        let name_of = |function: radix_mir::MirFunctionId| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|candidate| candidate.id == function)
                .and_then(|candidate| candidate.name)
                .map(|name| lowered.interner.resolve(name).to_owned())
                .unwrap_or_else(|| function.0.to_string())
        };
        let names = library
            .refused
            .iter()
            .map(|(function, _)| name_of(*function))
            .collect::<Vec<_>>();
        let entries = library
            .entries
            .iter()
            .map(|(function, entry)| (entry.clone(), name_of(*function)))
            .collect::<Vec<_>>();
        Ok::<_, Vec<radix::module::Diagnostic>>((library, names, entries))
    })
    .unwrap_or_else(|diagnostics| panic!("package lowering failed: {diagnostics:?}"))
    .unwrap_or_else(|diagnostics| panic!("KIR library construction failed: {diagnostics:?}"));

    for (entry, name) in entries {
        eprintln!("MSL entry mapping: {entry} => {name}");
    }
    print!("{}", library.text);
    if !library.text.ends_with('\n') {
        println!();
    }
    for ((_, reason), name) in library.refused.into_iter().zip(names) {
        println!("// refused: {name}: {reason}");
    }
}

#[test]
fn metal_text_deterministic_kernels_disables_fp_contraction() {
    let dir = test_temp_dir("metal_text_deterministic");
    let entry = package_entry(dir.path());
    let target = Target::from_spelling("metal-text").expect("metal-text target");
    let (bounded_config, _) =
        config_with_locale(target, &entry, None, None).expect("build metal-text config");
    let bounded =
        compile_package_metal_text(&bounded_config, &entry).expect("emit bounded metal-text");
    assert!(
        !bounded.contains("#pragma clang fp contract(off)"),
        "bounded metal-text should not emit contraction pragma:\n{bounded}"
    );

    let deterministic_config = bounded_config.with_deterministic_kernels();
    let deterministic = compile_package_metal_text(&deterministic_config, &entry)
        .expect("emit deterministic metal-text");
    assert!(
        deterministic.contains("#pragma clang fp contract(off)"),
        "deterministic metal-text must emit contraction pragma:\n{deterministic}"
    );
}

#[test]
fn metal_text_refusal_renders_its_detail() {
    let temp = test_temp_dir("metal-text-refusal-detail");
    let entry = package_entry(temp.path());
    std::fs::write(
        &entry,
        COPY_PACKAGE
            .replace("f32", "i32")
            .replace("dst[[i]] ← value", "dst[[i]] ← value ⇐ 1"),
    )
    .expect("write unsupported kernel");
    let (config, _) = config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let errors = compile_package_metal_text(&config, &entry)
        .expect_err("Metal must refuse an exact left shift");
    let diagnostic = errors
        .iter()
        .find(|d| d.effective_code() == Some("E0478"))
        .expect("device unsupported diagnostic");
    let pack = radix::module::locale::LocalePack::from_toml_path(
        radix::module::locale::workspace_locale_pack_path("en"),
    )
    .expect("English locale");
    let rendered = radix::module::diagnostics::render_plain_with_pack(diagnostic, &pack)
        .expect("render refusal");
    assert!(rendered.contains("cannot launch through KIR"), "{rendered}");
    assert!(!rendered.contains("missing placeholder"), "{rendered}");
}
