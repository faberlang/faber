use super::{compile_package_metal_text, metal_text_kir_library};
use crate::package::config_with_locale;
use crate::package::mir::with_check_lowered_package_mir;
fn test_temp_dir(name: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("faber-{name}-"))
        .tempdir()
        .expect("temp dir")
}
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
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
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
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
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
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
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

fn shared_gemv_package_source(outputs: usize) -> String {
    use std::fmt::Write as _;
    let mut src = String::from("+++\nlocale = \"en\"\n+++\n@ public\nkernel proj(\n");
    for i in 0..outputs {
        writeln!(&mut src, "    tensor<f32, [9, 7]> w{i},").unwrap();
    }
    writeln!(&mut src, "    tensor<f32, [7]> x,").unwrap();
    for i in 0..outputs {
        let comma = if i + 1 == outputs { "" } else { "," };
        writeln!(&mut src, "    mut tensor<f32, [9]> y{i}{comma}").unwrap();
    }
    writeln!(&mut src, ") → void {{").unwrap();
    for i in 0..outputs {
        writeln!(&mut src, "    y{i} ⇇ w{i} ⋅ x").unwrap();
    }
    writeln!(&mut src, "}}\n\nmain {{").unwrap();
    for i in 0..outputs {
        writeln!(&mut src, "    let tensor<f32, [9, 7]> w{i} ← empty").unwrap();
    }
    writeln!(&mut src, "    let tensor<f32, [7]> x ← empty").unwrap();
    for i in 0..outputs {
        writeln!(&mut src, "    mut tensor<f32, [9]> y{i} ← empty").unwrap();
    }
    write!(&mut src, "    proj(").unwrap();
    for i in 0..outputs {
        write!(&mut src, "w{i}, ").unwrap();
    }
    write!(&mut src, "x").unwrap();
    for i in 0..outputs {
        write!(&mut src, ", mut y{i}").unwrap();
    }
    writeln!(&mut src, ")\n}}").unwrap();
    src
}

fn assert_msl_slots_below_metal_limit(msl: &str, label: &str) -> u32 {
    let mut max_slot = None;
    let mut rest = msl;
    while let Some(pos) = rest.find("[[buffer(") {
        let after = &rest[pos + "[[buffer(".len()..];
        let end = after
            .find(")]]")
            .unwrap_or_else(|| panic!("{label}: unterminated [[buffer(...)]] in:\n{msl}"));
        let slot: u32 = after[..end]
            .parse()
            .unwrap_or_else(|e| panic!("{label}: invalid buffer slot `{}`: {e}", &after[..end]));
        assert!(
            slot < 31,
            "{label}: printed Metal buffer slot {slot} must be below 31:\n{msl}"
        );
        max_slot = Some(max_slot.map_or(slot, |prev: u32| prev.max(slot)));
        rest = &after[end + ")]]".len()..];
    }
    max_slot.unwrap_or_else(|| panic!("{label}: expected at least one [[buffer(...)]] in:\n{msl}"))
}

#[test]
fn shared_input_gemv_metal_text_binding_boundary() {
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
    let temp_14 = test_temp_dir("metal-text-shared-gemv-14");
    let entry_14 = package_entry(temp_14.path());
    std::fs::write(&entry_14, shared_gemv_package_source(14)).expect("write 14-output fixture");
    let (config_14, _) =
        config_with_locale(Target::MirMetal, &entry_14, None, None).expect("config 14");
    let lib_14 = with_check_lowered_package_mir(&config_14, &entry_14, |lowered| {
        metal_text_kir_library(lowered, &entry_14)
    })
    .expect("lower 14-output package")
    .expect("print 14-output Metal text library");
    assert!(
        lib_14.refused.is_empty(),
        "14-output refused: {:?}",
        lib_14.refused
    );
    assert_eq!(
        lib_14.entries.len(),
        1,
        "14 outputs must fuse into 1 entry: {:?}",
        lib_14.entries
    );
    assert_eq!(lib_14.reflection.kernels.len(), 1);
    let max_14 = assert_msl_slots_below_metal_limit(&lib_14.text, "metal-text 14-output");
    assert_eq!(
        max_14, 30,
        "14-output unaligned shared-input GEMV should end at slot 30 (29 data + k_stage + kir_fault)"
    );
    let emitted_14 = compile_package_metal_text(&config_14, &entry_14)
        .expect("compile_package_metal_text accepts 14 outputs");
    assert_msl_slots_below_metal_limit(&emitted_14, "compile_package_metal_text 14-output");

    let temp_15 = test_temp_dir("metal-text-shared-gemv-15");
    let entry_15 = package_entry(temp_15.path());
    std::fs::write(&entry_15, shared_gemv_package_source(15)).expect("write 15-output fixture");
    let (config_15, _) =
        config_with_locale(Target::MirMetal, &entry_15, None, None).expect("config 15");
    let lib_15 = with_check_lowered_package_mir(&config_15, &entry_15, |lowered| {
        metal_text_kir_library(lowered, &entry_15)
    })
    .expect("lower 15-output package")
    .expect("print 15-output Metal text library");
    assert!(
        lib_15.refused.is_empty(),
        "15-output refused: {:?}",
        lib_15.refused
    );
    assert_eq!(
        lib_15.entries.len(),
        15,
        "15 outputs must decompose into 15 emitted entries: {:?}",
        lib_15.entries
    );
    assert_eq!(
        lib_15.reflection.kernels.len(),
        15,
        "reflection must retain all 15 decomposed kernels"
    );
    let distinct_entries: std::collections::BTreeSet<&str> = lib_15
        .entries
        .iter()
        .map(|(_, entry)| entry.as_str())
        .collect();
    assert_eq!(distinct_entries.len(), 15);
    assert_eq!(
        lib_15.text.matches("kernel void").count(),
        15,
        "every decomposed output must emit a Metal kernel:\n{}",
        lib_15.text
    );
    assert_msl_slots_below_metal_limit(&lib_15.text, "metal-text 15-output");
    let emitted_15 = compile_package_metal_text(&config_15, &entry_15)
        .expect("compile_package_metal_text accepts 15 decomposed outputs");
    assert_msl_slots_below_metal_limit(&emitted_15, "compile_package_metal_text 15-output");
}
