//! Integration tests for `faber convert` (reader-locale source conversion).
//! Ported from the former reader-locale conversion surface; see
//! docs/operator/convert-command.md.

use super::super::format_test::{
    HOOK_SOURCE, assert_invalid_frontmatter_diagnostic, code_only, example_path, faber_binary,
    run_faber_capture, run_faber_format_stdout,
    run_faber_format_stdout_with_args as run_faber_convert_stdout_with_args,
};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_imported_mutable_output_from_latin_to_english() {
    let root = tempfile::tempdir().expect("create two-file package root");
    let package = root.path().join("convert-kernel-package");
    write_convert_kernel_package(&package);
    let binary = faber_binary();

    let check = Command::new(&binary)
        .args(["check", package.to_str().expect("utf8 package path")])
        .output()
        .expect("check two-file package");
    assert!(
        check.status.success(),
        "whole-package check must accept the fixture:\n{}",
        String::from_utf8_lossy(&check.stderr)
    );

    // Establish the Latin source surface, then exercise the reported direction
    // on the entry file while its mutable parameter contract comes from import.
    let to_latin = Command::new(&binary)
        .args(["convert", "--from", "en", "--to", "la", "--write"])
        .arg(&package)
        .output()
        .expect("convert package fixture to Latin");
    assert!(
        to_latin.status.success(),
        "fixture conversion to Latin must succeed:\n{}",
        String::from_utf8_lossy(&to_latin.stderr)
    );

    let main = package.join("src/main.fab");
    let conversion = Command::new(&binary)
        .args([
            "convert",
            "--from",
            "la",
            "--to",
            "en",
            "--stdout",
            "--no-diagnostics",
        ])
        .arg(&main)
        .output()
        .expect("convert Latin entry with imported mutable output");
    assert!(
        conversion.status.success(),
        "conversion must use the imported callee's mutable parameter mode:\n{}",
        String::from_utf8_lossy(&conversion.stderr)
    );
    let english = String::from_utf8(conversion.stdout).expect("English Faber output is UTF-8");
    assert!(
        english.contains("kernels.fill(mut output)"),
        "the call-marked mutable output must survive conversion:\n{english}"
    );

    fs::write(&main, english).expect("write converted entry for package recheck");
    let recheck = Command::new(&binary)
        .args(["check", package.to_str().expect("utf8 package path")])
        .output()
        .expect("check converted package");
    assert!(
        recheck.status.success(),
        "converted entry must revalidate as a package:\n{}",
        String::from_utf8_lossy(&recheck.stderr)
    );
}

/// Package-directory conversion must retain imported mutable parameter modes
/// while processing its source files, then produce a package that checks.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_preserves_batch_and_legacy_all_identity_between_english_and_latin() {
    let root = tempfile::tempdir().expect("create conversion fixture root");
    let english_path = root.path().join("fac-modifiers-en.fab");
    fs::write(
        &english_path,
        r#"+++
locale = "en"
+++
main {
    do batch { pass } catch err { pass }
    do all { pass } catch err { pass }
}
"#,
    )
    .expect("write English source");

    let latin = run_faber_convert_stdout_with_args(&[
        "convert",
        "--from",
        "en",
        "--to",
        "la",
        "--stdout",
        "--no-diagnostics",
        english_path.to_str().expect("UTF-8 fixture path"),
    ]);
    let latin_code = code_only(&latin);
    assert!(
        latin_code.contains("fac gregatim {"),
        "batch identity changed:\n{latin}"
    );
    assert!(
        latin_code.contains("fac omnia {"),
        "legacy identity changed:\n{latin}"
    );

    let latin_path = root.path().join("fac-modifiers-la.fab");
    fs::write(&latin_path, latin).expect("write converted Latin source");
    let english = run_faber_convert_stdout_with_args(&[
        "convert",
        "--from",
        "la",
        "--to",
        "en",
        "--stdout",
        "--no-diagnostics",
        latin_path.to_str().expect("UTF-8 fixture path"),
    ]);
    let english_code = code_only(&english);
    assert!(
        english_code.contains("do batch {"),
        "batch identity changed:\n{english}"
    );
    assert!(
        english_code.contains("do all {"),
        "legacy identity changed:\n{english}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_preserves_batch_and_legacy_all_identity_between_english_and_vietnamese() {
    let root = tempfile::tempdir().expect("create conversion fixture root");
    let english_path = root.path().join("fac-modifiers-en.fab");
    fs::write(
        &english_path,
        r#"+++
locale = "en"
+++
main {
    do batch { pass } catch err { pass }
    do all { pass } catch err { pass }
}
"#,
    )
    .expect("write English source");

    let vietnamese = run_faber_convert_stdout_with_args(&[
        "convert",
        "--from",
        "en",
        "--to",
        "vi",
        "--stdout",
        "--no-diagnostics",
        english_path.to_str().expect("UTF-8 fixture path"),
    ]);
    let vietnamese_code = code_only(&vietnamese);
    assert!(
        vietnamese_code.contains("làm theo_lô {"),
        "batch identity should use the Vietnamese spelling:\n{vietnamese}"
    );
    assert!(
        vietnamese_code.contains("làm tất_cả {"),
        "legacy all identity should use the Vietnamese spelling:\n{vietnamese}"
    );

    let vietnamese_path = root.path().join("fac-modifiers-vi.fab");
    fs::write(&vietnamese_path, vietnamese).expect("write converted Vietnamese source");
    let english = run_faber_convert_stdout_with_args(&[
        "convert",
        "--from",
        "vi",
        "--to",
        "en",
        "--stdout",
        "--no-diagnostics",
        vietnamese_path.to_str().expect("UTF-8 fixture path"),
    ]);
    let english_code = code_only(&english);
    assert!(
        english_code.contains("do batch {"),
        "batch identity changed on return conversion:\n{english}"
    );
    assert!(
        english_code.contains("do all {"),
        "legacy all identity changed on return conversion:\n{english}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_multi_file_kernel_package_then_check_converted_package() {
    let root = tempfile::tempdir().expect("create two-file package root");
    let package = root.path().join("convert-kernel-package");
    write_convert_kernel_package(&package);
    let binary = faber_binary();

    let conversion = Command::new(&binary)
        .args(["convert", "--to", "la", "--write"])
        .arg(&package)
        .output()
        .expect("convert whole package");
    assert!(
        conversion.status.success(),
        "whole-package conversion must succeed:\n{}",
        String::from_utf8_lossy(&conversion.stderr)
    );
    let converted_kernel =
        fs::read_to_string(package.join("src/kernels.fab")).expect("read converted kernel module");
    let converted_main =
        fs::read_to_string(package.join("src/main.fab")).expect("read converted package entry");
    assert!(
        converted_kernel.contains("functio fill"),
        "package conversion must rewrite the imported module:\n{converted_kernel}"
    );
    assert!(
        converted_main.contains("importa"),
        "package conversion must rewrite the entry module:\n{converted_main}"
    );
    let check = Command::new(&binary)
        .args(["check", package.to_str().expect("utf8 package path")])
        .output()
        .expect("check converted package");
    assert!(
        check.status.success(),
        "converted package must revalidate as a package:\n{}",
        String::from_utf8_lossy(&check.stderr)
    );
}

fn write_convert_kernel_package(package: &Path) {
    let source_dir = package.join("src");
    fs::create_dir_all(&source_dir).expect("create package source directory");
    fs::write(
        package.join("faber.toml"),
        r#"[package]
name = "convert-kernel-package"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write package manifest");
    fs::write(
        source_dir.join("kernels.fab"),
        r#"@ kernel
@ public
fn fill(mut tensor<f32, [4]> output) → void {
    output[0] ← 1.0
}
"#,
    )
    .expect("write kernel module");
    fs::write(
        source_dir.join("main.fab"),
        r#"import from "./kernels" kernels
main {
    mut tensor<f32, [4]> output ← tensor<f32, [4]> {}
    do device {
        kernels.fill(mut output)
    }
}
"#,
    )
    .expect("write entry module");
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_generic_class_revalidates_constructor_fields() {
    let converted = convert_corpus_fixture_to_latin("reference/concept/generic-class/class.fab");
    assert!(converted.contains("redde Pair<B, A> { a ← ego.b, b ← ego.a }"));
    assert!(converted.contains("redde Box<T> { v ← x }"));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_implet_orderable_revalidates_in_latin() {
    let converted =
        convert_corpus_fixture_to_latin("reference/keyword/implet/implet-orderable.fab");
    assert!(converted.contains("genus Person implet Orderable<Person>"));
    assert!(converted.contains("functio larger<T implet Orderable<T>>"));
    assert!(!converted.contains("def_4099"));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_acceptance_a2_flood_package_then_check_converted_package() {
    let (_root, package) = convert_corpus_package_to_latin("acceptance/a2-flood", &[]);
    let converted_main =
        fs::read_to_string(package.join("src/main.fab")).expect("read converted a2-flood entry");
    assert!(
        converted_main.contains("importa ex \"norma:fs\""),
        "a2-flood entry must be rewritten to Latin:\n{converted_main}"
    );
}

/// A simulation package with a second entry (`sweep.fab`) outside the main
/// entry's import closure still converts whole and re-checks, both as a
/// package and as that standalone entry.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_simulation_drone_mission_package_then_check_converted_package() {
    let (_root, package) =
        convert_corpus_package_to_latin("simulations/drone-mission", &["sweep.fab"]);
    let converted_main =
        fs::read_to_string(package.join("src/main.fab")).expect("read converted drone entry");
    assert!(
        converted_main.contains("importa ex \"./data\""),
        "drone entry must import its sibling with the Latin keyword:\n{converted_main}"
    );
    for entry in fs::read_dir(package.join("src")).expect("read converted drone source directory") {
        let entry = entry.expect("read converted drone source entry");
        if entry.path().extension().and_then(|ext| ext.to_str()) == Some("fab") {
            let source = fs::read_to_string(entry.path()).expect("read converted drone source");
            assert!(
                source.starts_with("+++\nlocale = \"la\"")
                    || source.starts_with("+++ toml\nlocale = \"la\""),
                "every converted drone file must declare the Latin locale: {}",
                entry.path().display()
            );
        }
    }
}

/// Copy a corpus package (manifest plus `src/*.fab`), prove it checks before
/// conversion, convert it whole, then prove the package (and every named
/// standalone entry) checks after conversion.
fn convert_corpus_package_to_latin(
    relative_dir: &str,
    extra_single_file_checks: &[&str],
) -> (tempfile::TempDir, std::path::PathBuf) {
    let root = tempfile::tempdir().expect("create corpus package root");
    let name = Path::new(relative_dir)
        .file_name()
        .expect("corpus package directory has a file name");
    let package = root.path().join(name);
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus")
        .join(relative_dir);
    fs::create_dir_all(package.join("src")).expect("create corpus package source directory");
    fs::copy(source.join("faber.toml"), package.join("faber.toml"))
        .expect("copy corpus package manifest");
    for entry in fs::read_dir(source.join("src")).expect("read corpus package source directory") {
        let entry = entry.expect("read corpus package source entry");
        if entry.path().extension().and_then(|ext| ext.to_str()) == Some("fab") {
            fs::copy(entry.path(), package.join("src").join(entry.file_name()))
                .expect("copy corpus package source file");
        }
    }
    let binary = faber_binary();

    let initial = Command::new(&binary)
        .args(["check", package.to_str().expect("utf8 package path")])
        .output()
        .expect("check copied corpus package");
    assert!(
        initial.status.success(),
        "copied {relative_dir} package must check before conversion:\n{}",
        String::from_utf8_lossy(&initial.stderr)
    );
    for file in extra_single_file_checks {
        let path = package.join("src").join(file);
        let check = Command::new(&binary)
            .args(["check", path.to_str().expect("utf8 source path")])
            .output()
            .expect("check copied standalone entry");
        assert!(
            check.status.success(),
            "copied {relative_dir}/src/{file} must check before conversion:\n{}",
            String::from_utf8_lossy(&check.stderr)
        );
    }

    let conversion = Command::new(&binary)
        .args(["convert", "--to", "la", "--write"])
        .arg(&package)
        .output()
        .expect("convert corpus package");
    assert!(
        conversion.status.success(),
        "{relative_dir} package conversion must succeed:\n{}",
        String::from_utf8_lossy(&conversion.stderr)
    );

    for file in extra_single_file_checks {
        let path = package.join("src").join(file);
        let check = Command::new(&binary)
            .args(["check", path.to_str().expect("utf8 source path")])
            .output()
            .expect("check converted standalone entry");
        assert!(
            check.status.success(),
            "converted {relative_dir}/src/{file} must check standalone:\n{}",
            String::from_utf8_lossy(&check.stderr)
        );
    }

    let check = Command::new(&binary)
        .args(["check", package.to_str().expect("utf8 package path")])
        .output()
        .expect("check converted corpus package");
    assert!(
        check.status.success(),
        "converted {relative_dir} package must revalidate as a package:\n{}",
        String::from_utf8_lossy(&check.stderr)
    );
    (root, package)
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_canonicalizes_type_range_spacing_in_latin() {
    let root = tempfile::tempdir().expect("create tight-range source");
    let source = root.path().join("ranges.fab");
    fs::write(
        &source,
        r#"+++
locale = "en"
+++
main {
    let trapping<i32, -2‥3> signed ← 2
    let list<signed, size 1…8> values ← [1, 2]
}
"#,
    )
    .expect("write source");
    let converted = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "la",
        "--stdout",
        source.to_str().expect("utf8 source path"),
    ]);
    assert!(
        converted.contains("exactus<i32, -2 ‥ 3>"),
        "converted policy range must pad its glyph:\n{converted}"
    );
    assert!(
        converted.contains("lista<signatus, magnitudo 1 … 8>"),
        "converted list range must pad its glyph:\n{converted}"
    );
}

#[test]
#[ignore = "toolchain test: converts a temp package with template imports; run with scripta/toolchain-tests"]
fn convert_uses_manifest_import_path_templates() {
    let dir = tempfile::tempdir().expect("temp template-import workspace");
    let shared = dir.path().join("shared");
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&shared).expect("create shared dir");
    fs::create_dir_all(&src).expect("create pkg src dir");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"template-import-test\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[paths.templates]\na2 = \"../shared\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    fs::write(
        shared.join("params.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nconst signed STEPS = 1\n",
    )
    .expect("write shared module");
    let path = src.join("main.fab");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"§a2/params\"\n\nmain {\n    print params.STEPS\n}\n";
    fs::write(&path, source).expect("write entry");
    let converted = super::super::format::convert_single_doc(
        &path,
        "la",
        None,
        source,
        radix::services::DiagnosticMode::Normal,
        false,
    )
    .expect("template-form import must convert");
    assert!(
        converted.contains("importa ex \"§a2/params\""),
        "template-form import must survive conversion:\n{converted}"
    );
    assert!(
        !converted.contains("import from \"§a2/params\""),
        "converted source must be Latin:\n{converted}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_interval_print_revalidates_stepped_value_in_latin() {
    let converted = convert_corpus_fixture_to_latin("reference/type/range/print.fab");
    assert!(converted.contains("intervallum<signatus, 3> stepped"));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_interval_stepped_value_revalidates_in_latin() {
    let converted = convert_corpus_fixture_to_latin("reference/type/intervallum/stepped-value.fab");
    assert!(converted.contains("intervallum<signatus, 2> evens"));
}

fn convert_corpus_fixture_to_latin(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus")
        .join(relative);
    let converted = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "la",
        "--stdout",
        path.to_str().expect("utf8 corpus path"),
    ]);
    let root = tempfile::tempdir().expect("create converted fixture directory");
    let converted_path = root.path().join("converted.fab");
    fs::write(&converted_path, &converted).expect("write converted fixture");
    let checked = Command::new(faber_binary())
        .args(["check", "--no-diagnostics"])
        .arg(&converted_path)
        .output()
        .expect("check converted Latin fixture");
    assert!(
        checked.status.success(),
        "converted {relative} must revalidate as Latin:\n{}\n{converted}",
        String::from_utf8_lossy(&checked.stderr)
    );
    converted
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_resolves_imports_in_corpus_fixture() {
    let fixture = example_path("reference/keyword/importa/default-minimal.fab");
    let mut child = Command::new(faber_binary())
        .args(["convert", "--to", "la", "--stdout"])
        .arg(&fixture)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber convert");
    let mut stdout = String::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut stdout)
        .expect("read stdout");
    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }
    assert!(
        child.wait().expect("wait").success(),
        "faber convert --to la failed on importing fixture: {stderr}"
    );
    assert!(
        !stderr.contains("error"),
        "imports must resolve without errors: {stderr}"
    );
    assert!(
        stdout.contains("importa ex \"norma:text\""),
        "import line should survive re-emit"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_thai_localizes_surface() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product/reader-locale/th-TH");
    let thai = root.join("src/main.fab");
    let latin = root.join("twins/main.la.fab");

    let thai_output = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "th-TH",
        "--stdout",
        thai.to_str().expect("utf8 thai path"),
    ]);

    // --to drives the emitter surface: the re-emit localizes
    // reader-locale keywords and types into Thai and no longer matches the
    // Latin twin (which explicitly reads and emits as `la`).
    assert_ne!(
        thai_output,
        run_faber_convert_stdout_with_args(&[
            "convert",
            "--from",
            "la",
            "--to",
            "la",
            "--stdout",
            latin.to_str().expect("utf8 latin path"),
        ]),
        "localized Thai emit must differ from the Latin twin"
    );

    assert!(thai_output.contains("ฟังก์ชัน ต้อนรับ(ข้อความ who) → ข้อความ"));
    assert!(thai_output.contains("กำหนด ข้อความ line ← \"ขอต้อนรับ, §!\"(who)"));
    assert!(thai_output.contains("คืน line"));
    assert!(thai_output.contains("ฟังก์ชัน สอบผ่าน(จํานวน mark) → ตรรกะ"));
    assert!(thai_output.contains("ถ้าไม่ก็ mark ≽ 40 ดังนั้น คืน จริง"));
    assert!(thai_output.contains("ฟังก์ชัน นับคะแนน(จาก รายการ<จํานวน> marks) → จํานวน"));
    assert!(thai_output.contains("แก้ไขได้ จํานวน total ← 0"));
    assert!(thai_output.contains("วน จาก marks กำหนด mark"));
    assert!(thai_output.contains("ถ้า mark ≺ 0 {"));
    assert!(thai_output.contains("ไปต่อ"));
    assert!(thai_output.contains("หยุด"));
    assert!(thai_output.contains("ฟังก์ชัน ลดลง(จํานวน start) → จํานวน"));
    assert!(thai_output.contains("ขณะ current ≻ 0"));
    assert!(thai_output.contains("เริ่ม {"));
    assert!(thai_output.contains("กำหนด จํานวน mark ← 77"));
    assert!(thai_output.contains("กำหนด รายการ<จํานวน> marks ← [-1, 95, 30, 55, 61]"));
    assert!(thai_output.contains("บันทึก สอบผ่าน(mark)"));
    assert!(thai_output.contains("บันทึก นับคะแนน(marks)"));
    // The Latin keyword surface must not survive localized re-emit, and the
    // template-application glyph `"…"(args)` must not expand to a named
    // `scriptum(...)` call. Comments are preserved trivia and may mention
    // Latin spellings, so the negative assertions run against code-only text.
    let thai_code = code_only(&thai_output);
    assert!(!thai_code.contains("scriptum"));
    assert!(!thai_code.contains("functio"));
    assert!(!thai_code.contains("fixum"));
    assert!(!thai_code.contains("textus"));
    assert!(!thai_code.contains("numerus"));
    assert!(!thai_code.contains("bivalens"));
    assert!(!thai_code.contains("lista<"));
    assert!(!thai_code.contains("itera"));
    assert!(!thai_code.contains("incipit"));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_la_emits_latin_surface() {
    let path = example_path("reference/keyword/incipit/salve-munde.fab");

    let locale_output = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "la",
        "--stdout",
        path.to_str().expect("utf8 path"),
    ]);

    assert!(locale_output.contains("incipit {"));
    assert!(locale_output.contains("nota \"Salve, Munde!\""));
}

/// `convert --stdin` must install the requested target pack. The old virtual
/// source branch silently fell back to Latin, making `--to en` a no-op.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_stdin_to_english_localizes_latin_source() {
    let source = super::super::format_test::VALID_BLOCK_SOURCE;
    let (stdout, stderr, success) = run_faber_convert_stdin("en", source);
    assert!(success, "faber convert --stdin must succeed: {stderr}");
    assert!(
        stdout.contains("fn gradus(signed x)"),
        "convert --stdin --to en must emit the English surface:\n{stdout}"
    );
    assert!(
        !code_only(&stdout).contains("functio"),
        "convert --stdin --to en must not silently preserve Latin:\n{stdout}"
    );
}

/// Untagged product input defaults to English even when the conversion target
/// is Latin. The source has no frontmatter, so `--to la` must not become the
/// source reader pack.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_untagged_english_stdin_to_latin_without_from() {
    let source =
        radix::module::driver::split_frontmatter(super::super::format_test::EN_TYPES_SOURCE)
            .expect("split English fixture")
            .body
            .to_owned();
    let session = super::super::format::format_session(Path::new("<stdin>"), None, &source)
        .expect("untagged stdin must resolve the product default");
    assert_eq!(
        session
            .config
            .locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str()),
        Some("en")
    );
    let (stdout, stderr, success) = run_faber_convert_stdin("la", &source);
    assert!(success, "untagged English stdin must read as en: {stderr}");
    assert!(
        stdout.contains("locale = \"la\""),
        "output must declare la: {stdout}"
    );
    assert!(
        stdout.contains("functio pack(signatus n"),
        "target output must use the Latin surface:\n{stdout}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_directory_resolves_each_source_locale_before_emitting_one_target() {
    let root = tempfile::tempdir().expect("create mixed-locale directory");
    let english = root.path().join("english.fab");
    let latin = root.path().join("latin.fab");
    let english_source =
        radix::module::driver::split_frontmatter(super::super::format_test::EN_TYPES_SOURCE)
            .expect("split English fixture")
            .body
            .to_owned();
    fs::write(&english, english_source).expect("write untagged English source");
    fs::write(&latin, super::super::format_test::VALID_BLOCK_SOURCE).expect("write Latin source");

    let output = Command::new(faber_binary())
        .args(["convert", "--to", "en", "--write"])
        .arg(root.path())
        .output()
        .expect("run mixed-locale directory conversion");
    assert!(
        output.status.success(),
        "mixed-locale directory conversion failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let english_output = fs::read_to_string(&english).expect("read English output");
    let latin_output = fs::read_to_string(&latin).expect("read Latin output");
    assert!(english_output.contains("locale = \"en\""));
    assert!(english_output.contains("fn pack(signed n"));
    assert!(latin_output.contains("locale = \"en\""));
    assert!(latin_output.contains("fn gradus(signed x)"));
}

/// Conversion rewrites the frontmatter locale with the emitted body so the
/// result can be formatted again under its own declared surface.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_rewrites_frontmatter_to_target_locale() {
    let fixture = std::env::temp_dir().join("faber-convert-frontmatter-locale.fab");
    let source = super::super::format_test::VALID_BLOCK_SOURCE;
    fs::write(&fixture, source).expect("write Latin fixture");
    let output = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "en",
        "--stdout",
        fixture.to_str().expect("utf8 path"),
    ]);
    let _ = fs::remove_file(&fixture);

    assert!(
        output.contains("locale = \"en\""),
        "converted frontmatter must declare the target locale:\n{output}"
    );
    assert!(
        output.contains("fn gradus(signed x)"),
        "converted body must use the target locale:\n{output}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_rewrites_locale_preserves_other_frontmatter_and_reparses() {
    let fixture = std::env::temp_dir().join("faber-convert-frontmatter-preservation.fab");
    let source = super::super::format_test::VALID_BLOCK_SOURCE.replace(
        "locale = \"la\"\n",
        "locale = \"la\"\nsectio = \"smoke\"\ngroup = \"demo.entry\"\n",
    );
    fs::write(&fixture, source).expect("write metadata fixture");
    let output = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "en",
        "--stdout",
        fixture.to_str().expect("utf8 fixture path"),
    ]);
    fs::write(&fixture, &output).expect("write converted metadata fixture");
    let reparsed = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    assert!(output.contains("locale = \"en\""));
    assert!(output.contains("sectio = \"smoke\""));
    assert!(output.contains("group = \"demo.entry\""));
    assert!(
        reparsed.contains("locale = \"en\"")
            && reparsed.contains("sectio = \"smoke\"")
            && reparsed.contains("group = \"demo.entry\""),
        "converted output must reparse with its target locale and retain metadata:\n{reparsed}"
    );
}

/// `--from` selects the source reader pack when frontmatter is stale.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_from_override_reads_mislabeled_english_source() {
    let fixture = std::env::temp_dir().join("faber-convert-from-override.fab");
    let source =
        super::super::format_test::EN_TYPES_SOURCE.replace("locale = \"en\"", "locale = \"la\"");
    fs::write(&fixture, source).expect("write mislabeled fixture");
    let output = Command::new(faber_binary())
        .args(["convert", "--from", "en", "--to", "la", "--stdout"])
        .arg(&fixture)
        .output()
        .expect("run faber convert --from en --to la");
    let _ = fs::remove_file(&fixture);

    assert!(
        output.status.success(),
        "--from must override stale frontmatter: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 converted source");
    assert!(stdout.contains("locale = \"la\""));
    assert!(
        stdout.contains("functio pack(signatus n"),
        "--from en must parse English and emit Latin:\n{stdout}"
    );
}

fn run_faber_convert_stdin(to: &str, source: &str) -> (String, String, bool) {
    let mut child = Command::new(faber_binary())
        .args(["convert", "--to", to, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber convert --stdin");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(source.as_bytes())
        .expect("write stdin source");
    let mut stdout = String::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut stdout)
        .expect("read stdout");
    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }
    let success = child.wait().expect("wait").success();
    (stdout, stderr, success)
}

const AUTHORED_TYPE_FORMS_SOURCE: &str = r#"+++
locale = "en"
+++
type Word = wrapping<u32>

fn forms() → signed {
    let signed scalar_long ← 1
    let u32 scalar_short ← 2
    let list<u32> list_long ← empty
    let list<u32> list_middle ← empty
    let lu32 list_short ← empty
    let tensor<float, [2, 3]> tensor_long ← empty
    let tf32[2, 3] tensor_short ← empty
    let Word alias_use ← 3
    let list<list<list<tensor<float, [2, 2]>>>> nested_long ← empty
    let list<list<list<tf32[2, 2]>>> nested_short ← empty
    return 0
}
"#;

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_preserves_authored_type_forms_en_to_la() {
    let fixture = std::env::temp_dir().join("faber-convert-authored-type-forms.fab");
    fs::write(&fixture, AUTHORED_TYPE_FORMS_SOURCE).expect("write authored-type fixture");
    let output = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "la",
        "--stdout",
        fixture.to_str().expect("utf8 fixture path"),
    ]);
    fs::write(&fixture, &output).expect("rewrite target-locale fixture");
    let second = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "la",
        "--stdout",
        fixture.to_str().expect("utf8 fixture path"),
    ]);
    let _ = fs::remove_file(&fixture);
    assert_eq!(
        second, output,
        "authored type conversion must be idempotent"
    );

    assert!(
        output.contains("sit signatus scalar_long"),
        "scalar L0 must stay long:\n{output}"
    );
    assert!(
        output.contains("sit u32 scalar_short"),
        "scalar L1 must stay short:\n{output}"
    );
    assert!(
        output.contains("sit lista<u32> list_long"),
        "list L0/L0 must stay long:\n{output}"
    );
    assert!(
        output.contains("sit lista<u32> list_middle"),
        "list L0/L1 must stay mixed:\n{output}"
    );
    assert!(
        output.contains("sit lu32 list_short"),
        "list L1/L1 must stay fused:\n{output}"
    );
    assert!(
        output.contains("sit tensor<fractus, [2, 3]> tensor_long"),
        "tensor L0 must stay long:\n{output}"
    );
    assert!(
        output.contains("sit tf32[2, 3] tensor_short"),
        "tensor L1 must stay fused:\n{output}"
    );
    assert!(
        output.contains("typus Word = modulus<u32>"),
        "alias body must stay authored:\n{output}"
    );
    assert!(
        output.contains("sit Word alias_use"),
        "alias use must not expand:\n{output}"
    );
    assert!(
        output.contains("sit lista<lista<lista<tensor<fractus, [2, 2]>>>> nested_long"),
        "nested long form must stay long:\n{output}"
    );
    assert!(
        output.contains("sit lista<lista<lista<tf32[2, 2]>>> nested_short"),
        "only the nested tensor node may stay fused:\n{output}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_preserves_three_way_list_forms_en_to_la() {
    let fixture = std::env::temp_dir().join("faber-convert-three-way-list-forms.fab");
    fs::write(
        &fixture,
        r#"+++
locale = "en"
+++
fn lists() → signed {
    let list<u32> long_form ← empty
    let list<u32> child_short ← empty
    let lu32 root_short ← empty
    return 0
}
"#,
    )
    .expect("write three-way list fixture");
    let output = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "la",
        "--stdout",
        fixture.to_str().expect("utf8 fixture path"),
    ]);
    let _ = fs::remove_file(&fixture);

    assert!(
        output.contains("lista<u32> long_form"),
        "long list form changed:\n{output}"
    );
    assert!(
        output.contains("lista<u32> child_short"),
        "child-short list form changed:\n{output}"
    );
    assert!(
        output.contains("lu32 root_short"),
        "root-short list form changed:\n{output}"
    );
}

/// design note: the formatter keeps the author's spelling of the default policy —
/// `trapping<u8>` (la `exactus<u8>`), bare `u8`, and the long `int<u8>` are
/// one type but three spellings, and each survives a locale round trip.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_preserves_trapping_policy_word_spelling() {
    let fixture = std::env::temp_dir().join("faber-convert-trapping-policy-word.fab");
    fs::write(
        &fixture,
        r#"+++
locale = "en"
+++
fn policy(trapping<u8> a) → trapping<i64> {
    let trapping<u8> spelled ← a
    let u8 bare ← a
    let u8 long_form ← a
    let list<trapping<u16>> inner ← empty
    return 0
}
"#,
    )
    .expect("write trapping fixture");
    let path = fixture.to_str().expect("utf8 fixture path");
    let latin = run_faber_convert_stdout_with_args(&["convert", "--to", "la", "--stdout", path]);
    assert!(
        latin.contains("functio policy(exactus<u8> a) → exactus<i64>"),
        "{latin}"
    );
    assert!(latin.contains("sit exactus<u8> spelled"), "{latin}");
    assert!(latin.contains("sit u8 bare"), "{latin}");
    assert!(latin.contains("sit u8 long_form"), "{latin}");
    assert!(latin.contains("sit lista<exactus<u16>> inner"), "{latin}");

    fs::write(&fixture, &latin).expect("rewrite latin fixture");
    let english = run_faber_convert_stdout_with_args(&["convert", "--to", "en", "--stdout", path]);
    let _ = fs::remove_file(&fixture);
    assert!(
        english.contains("fn policy(trapping<u8> a) → trapping<i64>"),
        "{english}"
    );
    assert!(english.contains("let trapping<u8> spelled"), "{english}");
    assert!(english.contains("let u8 bare"), "{english}");
    assert!(english.contains("let u8 long_form"), "{english}");
    assert!(
        english.contains("let list<trapping<u16>> inner"),
        "{english}"
    );
}

/// design note: a convert hint is a `via` clause, in every locale's own word.
const VIA_HINT_SOURCE: &str = r#"+++
locale = "en"
+++
main {
    let list<b8> raw ← |3c 00 00 00|
    let ascii[1] big ← 'A'
    let u16 a ← raw[0‥2] ↦ u16 via le
    let f16 b ← a ↦ b16 ↦ f16
    let signed c ← "ff" ↦ i32 via hex ⊥ 0
    let u32 d ← big ↦ u32 via code
    let string[1] e ← 65 ↦ string[1] via code ⊥ "?"
    let signed via ← c
    print via
}
"#;

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_keeps_hints_in_the_via_clause() {
    let fixture = std::env::temp_dir().join("faber-convert-via-hint-rewrite.fab");
    fs::write(&fixture, VIA_HINT_SOURCE).expect("write via fixture");
    let path = fixture.to_str().expect("utf8 fixture path");
    let formatted = run_faber_convert_stdout_with_args(&["format", "--stdout", path]);
    let latin = run_faber_convert_stdout_with_args(&["convert", "--to", "la", "--stdout", path]);
    let _ = fs::remove_file(&fixture);

    for (needle, what) in [
        ("↦ u16 via le", "the endian read keeps its clause"),
        ("(a ↦ b16) ↦ f16", "the pattern chain stays"),
        ("↦ i32 via hex ⊥ 0", "the clause binds before the default"),
        ("↦ u32 via code", "the code-point read"),
        (
            "↦ string[1] via code ⊥ \"?\"",
            "the code-point build keeps its clause",
        ),
    ] {
        assert!(formatted.contains(needle), "{what}:\n{formatted}");
    }
    assert!(
        !formatted.contains(", le>")
            && !formatted.contains(", hex>")
            && !formatted.contains("<code>"),
        "no hint stays a type argument:\n{formatted}"
    );
    assert!(
        formatted.contains("let signed via ← c") && formatted.contains("print via"),
        "`via` stays an ordinary name:\n{formatted}"
    );
    assert!(latin.contains("↦ u16 via le"), "{latin}");
    assert!(latin.contains("↦ textus[1] via code ⊥ \"?\""), "{latin}");
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_of_the_via_clause_is_a_fixpoint() {
    let fixture = std::env::temp_dir().join("faber-format-via-hint-fixpoint.fab");
    fs::write(&fixture, VIA_HINT_SOURCE).expect("write via fixture");
    let path = fixture.to_str().expect("utf8 fixture path");
    let once = run_faber_convert_stdout_with_args(&["format", "--stdout", path]);
    fs::write(&fixture, &once).expect("rewrite formatted fixture");
    let twice = run_faber_convert_stdout_with_args(&["format", "--stdout", path]);
    let _ = fs::remove_file(&fixture);
    assert_eq!(once, twice, "parse → emit → parse is a fixpoint");
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_spells_the_via_clause_in_each_pack_and_reads_it_back() {
    let fixture = std::env::temp_dir().join("faber-convert-via-hint-packs.fab");
    fs::write(&fixture, VIA_HINT_SOURCE).expect("write via fixture");
    let path = fixture.to_str().expect("utf8 fixture path");
    let latin = run_faber_convert_stdout_with_args(&["convert", "--to", "la", "--stdout", path]);
    for (locale, word) in [
        ("en", "via"),
        ("ar", "عبر"),
        ("hi", "द्वारा"),
        ("th-TH", "ผ่านทาง"),
        ("vi", "thông_qua"),
        ("zh-Hans", "经由"),
        ("zh-Hant", "經由"),
    ] {
        let localized =
            run_faber_convert_stdout_with_args(&["convert", "--to", locale, "--stdout", path]);
        assert!(
            localized.contains(&format!(" {word} le"))
                && localized.contains(&format!(" {word} hex")),
            "{locale} must spell the clause `{word}`:\n{localized}"
        );
        // Re-reading the localized source and converting back to Latin must
        // give the original Latin output: the clause word round-trips.
        fs::write(&fixture, &localized).expect("write localized fixture");
        let back = run_faber_convert_stdout_with_args(&["convert", "--to", "la", "--stdout", path]);
        assert_eq!(back, latin, "{locale} → la must round-trip the via clause");
    }
    let _ = fs::remove_file(&fixture);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_rejects_the_retired_type_argument_hint_pointing_at_the_clause() {
    // The wrapped numeric head is rejected whole (N7d), so its hint spelling
    // is the wrapper diagnostic; the `char` head keeps the hint diagnostic.
    for (source, issue) in [
        (
            "main {\n    let signed c ← \"ff\" ↦ signed<i32, hex> ⊥ 0\n}\n",
            "numeric_wrapper_retired",
        ),
        (
            "main {\n    let char e ← 65 ↦ char<code> ⊥ '?'\n}\n",
            "conversio_hint_type_argument",
        ),
    ] {
        let (stdout, stderr, success) = run_faber_convert_stdin("la", source);
        assert!(!success, "the retired spelling must not convert:\n{stdout}");
        assert!(
            stderr.contains(issue),
            "the rejection names the retired form:\n{stderr}"
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_preserves_template_application_sugar() {
    // Reader-locale packs re-render the same semantic program with different
    // keyword spellings while retaining glyph shapes. The `"…"(args)` template-
    // application postfix is a glyph shape: `--to en` localizes
    // `nota` → `print` but must keep `print "val § here"(n)` instead of
    // expanding into `print format("val § here", n)`.
    let fixture = std::env::temp_dir().join("faber-format-rl-template-sugar.fab");
    fs::write(
        &fixture,
        "+++\nlocale = \"la\"\n+++\nfunctio monstra(textus n) {\n  nota \"val § here\"(n)\n}\n",
    )
    .expect("write rl template-sugar fixture");

    let llm_output = run_faber_convert_stdout_with_args(&[
        "convert",
        "--to",
        "en",
        "--stdout",
        fixture.to_str().expect("utf8 path"),
    ]);
    let author_output = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    assert!(
        llm_output.contains("print \"val § here\"(n)"),
        "reader-locale must localize nota→print and keep the postfix sugar:\n{llm_output}"
    );
    assert!(
        !llm_output.contains("format("),
        "reader-locale must not expand template application into a named call:\n{llm_output}"
    );
    assert!(
        author_output.contains("nota \"val § here\"(n)"),
        "author surface must keep the sugar:\n{author_output}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_localizes() {
    // `convert --to <X>` selects the HIR-backed re-emit path with the
    // localized surface.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product/reader-locale/th-TH");
    let thai = root.join("src/main.fab");

    let output = Command::new(faber_binary())
        .args([
            "convert",
            "--to",
            "th-TH",
            "--stdout",
            thai.to_str().expect("utf8 thai path"),
        ])
        .output()
        .expect("run faber format");

    assert!(
        output.status.success(),
        "reader-locale formatting must succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert!(
        stdout.contains("ฟังก์ชัน"),
        "--to th-TH must emit the Thai surface: {stdout}"
    );
    assert!(
        !code_only(&stdout).contains("functio"),
        "--to th-TH must not emit the Latin keyword: {stdout}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_check_passes_on_braced_future_annotation_example() {
    let path = example_path("reference/annotation/futura/futura-braced.fab");
    let mut child = Command::new(faber_binary())
        .args([
            "convert",
            "--check",
            "--to",
            "en",
            path.to_str().expect("utf8 path"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber convert --check --to en");
    let status = child.wait().expect("wait");
    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }
    assert!(
        status.success(),
        "locale check must pass on braced futura exempla: {stderr}"
    );
}

/// CTR-11 closeout regression (conversio-fn-enrollment acceptance 7): a named
/// standalone `@ conversion` function survives a real English → Latin →
/// English `faber convert` round trip on a package — name, body, and
/// annotation identity retained, both emitted locales re-checked with the
/// same diagnostics set, and no synthetic `conversio_<dest>_ex_<src>` output.
/// This is the user-visible proof for the bug class that motivated the goal:
/// the old emitter dropped the union arm and emitted a synthetic function
/// that did not re-check. A conversion fn that silently drops in either
/// direction fails twice here — the marker/name/body assertions fail on the
/// emitted text, and the re-check loses the registry row so the `↦` and `⇥`
/// use-sites stop checking (`failable_call_conversion_absent`).
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_round_trip_retains_named_conversion_fn_en_la_en() {
    let root = tempfile::tempdir().expect("create round-trip fixture root");
    let package = root.path().join("ctr11roundtrip");
    let source_dir = package.join("src");
    fs::create_dir_all(&source_dir).expect("create package source dir");
    write_round_trip_manifest(&package, "en");
    fs::write(source_dir.join("main.fab"), ROUND_TRIP_EN_SOURCE).expect("write en source");

    let binary = faber_binary();

    // Canonicalize under the package's own en surface first, so every later
    // state is an emitter product and text/diagnostics compare exactly.
    run_convert_in_place(&binary, &source_dir, "en");
    let canonical_en = fs::read_to_string(source_dir.join("main.fab")).expect("read canonical en");
    assert!(
        canonical_en.contains("@ conversion\nfn from_source_error(SourceError err) → DestError {"),
        "canonical en emit must keep the named conversion fn with its marker:\n{canonical_en}"
    );
    assert!(
        canonical_en.contains("return variant Wrapped { payload ← detail }"),
        "canonical en emit must keep the conversion body:\n{canonical_en}"
    );
    assert!(
        canonical_en.contains("return err ↦ DestError"),
        "canonical en emit must keep the explicit-conversion use-site:\n{canonical_en}"
    );
    assert!(
        !canonical_en.contains("conversio_"),
        "no synthetic conversio_<dest>_ex_<src> name may appear:\n{canonical_en}"
    );
    let en_diagnostics = run_round_trip_check(&binary, &package);

    // English → Latin: the marker, name, body, and both registry consumers
    // must re-emit on the Latin surface and re-check with the same
    // diagnostics set.
    run_convert_in_place(&binary, &source_dir, "la");
    write_round_trip_manifest(&package, "la");
    let la_source = fs::read_to_string(source_dir.join("main.fab")).expect("read la source");
    assert!(
        la_source.contains("@ conversio\nfunctio from_source_error(SourceError err) → DestError {"),
        "la emit must keep the named conversion fn with its marker:\n{la_source}"
    );
    assert!(
        la_source.contains("redde finge Wrapped { payload ← detail }"),
        "la emit must keep the conversion body:\n{la_source}"
    );
    assert!(
        la_source.contains("functio propagate() → vacuum ⇥ DestError {"),
        "la emit must keep the failable-call propagation use-site:\n{la_source}"
    );
    assert!(
        la_source.contains("redde err ↦ DestError"),
        "la emit must keep the explicit-conversion use-site:\n{la_source}"
    );
    assert!(
        !la_source.contains("conversio_"),
        "no synthetic conversio_<dest>_ex_<src> name may appear:\n{la_source}"
    );
    assert!(
        !code_only(&la_source).contains("@ conversion"),
        "the en marker spelling must not survive the la emit:\n{la_source}"
    );
    let la_diagnostics = run_round_trip_check(&binary, &package);
    assert_eq!(
        en_diagnostics, la_diagnostics,
        "en and la outputs must carry the same diagnostics set"
    );

    // Latin → English: the round trip must land back on the canonical en
    // emit byte for byte — full name/body/annotation identity — and re-check
    // with the same diagnostics set.
    run_convert_in_place(&binary, &source_dir, "en");
    write_round_trip_manifest(&package, "en");
    let round_trip_en =
        fs::read_to_string(source_dir.join("main.fab")).expect("read round-trip en");
    assert_eq!(
        round_trip_en, canonical_en,
        "en → la → en must return the canonical en source exactly"
    );
    let round_trip_diagnostics = run_round_trip_check(&binary, &package);
    assert_eq!(
        en_diagnostics, round_trip_diagnostics,
        "the round-tripped en output must carry the same diagnostics set"
    );
}

/// EN fixture: one owned error-union pair, the named standalone conversion
/// fn enrolled for `SourceError → DestError`, and both registry consumers
/// (`↦` explicit conversion, `⇥` failable-call propagation) at use-sites.
const ROUND_TRIP_EN_SOURCE: &str = r#"+++
locale = "en"
+++

union SourceError {
    Malformed {
        string detail
    }
}

union DestError {
    Wrapped {
        string payload
    }
}

@ conversion
fn from_source_error(SourceError err) → DestError {
    match err {
        case SourceError.Malformed let detail { return variant Wrapped {payload = detail} }
        case _ { return variant Wrapped {payload = "unmatched"} }
    }
}

fn fail_source() → void ⇥ SourceError {
    throw variant Malformed {detail = "ctr11 round trip"}
}

fn propagate() → void ⇥ DestError {
    fail_source()
}

fn explicit_convert(SourceError err) → DestError {
    return err ↦ DestError
}

main {
}
"#;

fn write_round_trip_manifest(package: &std::path::Path, locale: &str) {
    fs::write(
        package.join("faber.toml"),
        format!(
            "[package]\nname = \"ctr11-roundtrip\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
             [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
             [locale]\nlocale = \"{locale}\"\n"
        ),
    )
    .expect("write round-trip manifest");
}

fn run_convert_in_place(binary: &std::path::Path, source_dir: &std::path::Path, to: &str) {
    let output = Command::new(binary)
        .args([
            "convert",
            source_dir.to_str().expect("utf8 source dir"),
            "--to",
            to,
            "--write",
        ])
        .output()
        .expect("run faber convert in place");
    assert!(
        output.status.success(),
        "faber convert --to {to} must succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Check the package and return its diagnostics header lines
/// (`warning[CODE:issue]: path:line`). Header lines only: the source-context
/// lines below each header restate the flagged line in the active locale's
/// spellings, so they differ between en and la by design; the codes, issues,
/// and locations are the semantic diagnostics set.
fn run_round_trip_check(binary: &std::path::Path, package: &std::path::Path) -> Vec<String> {
    let output = Command::new(binary)
        .args(["check", package.to_str().expect("utf8 package")])
        .output()
        .expect("run faber check");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "round-trip package must re-check cleanly:\n{stderr}"
    );
    assert!(
        stderr.contains("ok:"),
        "successful check must report the ok verdict:\n{stderr}"
    );
    stderr
        .lines()
        .filter(|line| line.starts_with("warning[") || line.starts_with("error["))
        .map(str::to_owned)
        .collect()
}

#[test]
fn extrema_glyph_convert() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("extrema.fab");
    let source = "+++\nlocale = \"en\"\n+++\nfn clamp(f32 x, f32 lo, f32 hi) → f32 { return x ⊔ lo ⊓ hi }\nfn grouped(f32 a, f32 b, f32 c) → f32 { return a ⊓ (b ⊔ c) * 2.0 }\n";
    let mut current = source.to_owned();
    for target in ["la", "en"] {
        let session = format_session(path, None, &current).expect("source session");
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        let result = reemit_faber(&session, &pack, "extrema.fab", &current);
        assert!(result.success(), "conversion: {:?}", result.diagnostics);
        let code = result.output.expect("converted output").code;
        current =
            converted_source_for_write(path, &current, &code, target).expect("write pipeline");
        assert!(current.contains("x ⊔ lo ⊓ hi"), "{current}");
        assert!(current.contains("a ⊓ (b ⊔ c) * 2.0"), "{current}");
        let body = split_frontmatter(&current).expect("split").body;
        assert_canonical_reparses_with(body, "extrema conversion", Some(&pack)).expect("reparse");
    }
}

/// Conversion retains suite hooks in the target locale rather than treating them as lost HIR.
#[test]
fn convert_preserves_suite_hooks() {
    let path = Path::new("hooks.fab");
    let session = super::super::format::format_session(path, None, HOOK_SOURCE)
        .expect("hook fixture must resolve a session");
    let emit_pack = faber_cli::package::embedded_conversion_locale_pack("la").expect("la pack");
    let result =
        radix::module::driver::reemit_faber(&session, &emit_pack, "hooks.fab", HOOK_SOURCE);
    assert!(
        result.success(),
        "hook conversion succeeds: {:?}",
        result.diagnostics
    );
    let converted = result.output.expect("converted hook source").code;
    for construct in [
        "probandum \"hooks\"",
        "praepara {",
        "proba \"sample\"",
        "adfirma verum",
    ] {
        assert!(
            converted.contains(construct),
            "missing {construct}:\n{converted}"
        );
    }
}

/// The CLI's report, stdout, and write routes all preserve the suite hook.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_preserves_suite_hooks_in_each_output_mode() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("hooks.fab");
    let path_arg = path.to_str().expect("utf8 path");
    fs::write(&path, HOOK_SOURCE).expect("write fixture");

    let report = run_faber_capture(&["convert", "--to", "la", path_arg], None);
    assert_eq!(
        report.status.code(),
        Some(1),
        "report mode measures conversion drift"
    );
    assert!(String::from_utf8_lossy(&report.stdout).contains("would convert"));
    assert!(report.stderr.is_empty());
    assert_eq!(
        fs::read_to_string(&path).expect("unchanged input"),
        HOOK_SOURCE
    );

    let stdout = run_faber_capture(&["convert", "--to", "la", "--stdout", path_arg], None);
    assert!(
        stdout.status.success(),
        "{}",
        String::from_utf8_lossy(&stdout.stderr)
    );
    let converted = String::from_utf8_lossy(&stdout.stdout);
    for construct in ["praepara {", "proba \"sample\"", "adfirma verum"] {
        assert!(
            converted.contains(construct),
            "missing {construct}:\n{converted}"
        );
    }
    assert_eq!(
        fs::read_to_string(&path).expect("unchanged input"),
        HOOK_SOURCE
    );

    let write = run_faber_capture(&["convert", "--to", "la", "--write", path_arg], None);
    assert!(
        write.status.success(),
        "{}",
        String::from_utf8_lossy(&write.stderr)
    );
    let written = fs::read_to_string(&path).expect("read converted file");
    for construct in ["praepara {", "proba \"sample\"", "adfirma verum"] {
        assert!(
            written.contains(construct),
            "missing {construct}:\n{written}"
        );
    }
    assert_ne!(written, HOOK_SOURCE);
}

/// Source whose reader locale is `la` (frontmatter), so `--to en` drifts.
const LATIN_DRIFT: &str = super::super::format_test::VALID_BLOCK_SOURCE;

fn run_convert(args: &[&str]) -> std::process::Output {
    let mut full = vec!["convert"];
    full.extend_from_slice(args);
    run_faber_capture(&full, None)
}

/// A file already in the `en` surface: the converter's own output.
fn already_converted(dir: &Path) -> (std::path::PathBuf, String) {
    let path = dir.join("done.fab");
    fs::write(&path, LATIN_DRIFT).expect("write fixture");
    let output = run_convert(&["--to", "en", "--stdout", path.to_str().expect("utf8 path")]);
    assert!(output.status.success(), "{output:?}");
    let converted = String::from_utf8(output.stdout).expect("utf8 stdout");
    fs::write(&path, &converted).expect("write converted fixture");
    (path, converted)
}

#[test]
fn cli_convert_default_mode_is_report_only() {
    use clap::Parser;
    let cli = crate::cli::Cli::try_parse_from(["faber", "convert", "--to", "en", "main.fab"])
        .expect("parse convert");
    let Some(crate::cli::Command::Convert(args)) = cli.command else {
        panic!("expected convert command");
    };
    assert!(!args.write && !args.check && !args.stdout);
}

#[test]
fn cli_convert_modes_conflict() {
    use clap::Parser;
    for pair in [
        ["--write", "--check"],
        ["--write", "--stdout"],
        ["--check", "--stdout"],
    ] {
        let result =
            crate::cli::Cli::try_parse_from(["faber", "convert", "--to", "en", pair[0], pair[1]]);
        assert!(result.is_err(), "{pair:?} must conflict");
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_default_writes_nothing_and_exits_1_on_drift() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("drift.fab");
    fs::write(&path, LATIN_DRIFT).expect("write fixture");
    let (_, _) = already_converted(dir.path());
    let root = dir.path().to_str().expect("utf8 path");

    for args in [
        vec!["--to", "en", root],
        vec!["--to", "en", "--check", root],
    ] {
        let output = run_convert(&args);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_eq!(output.status.code(), Some(1), "{args:?}: {stdout}");
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(lines.len(), 2, "{args:?}: {stdout}");
        assert!(lines[0].starts_with("would convert "), "{stdout}");
        assert!(lines[0].ends_with("drift.fab"), "{stdout}");
        assert!(
            lines[1].starts_with("1 of 2 files would be converted; rerun with --write to apply"),
            "{stdout}"
        );
    }
    assert_eq!(fs::read_to_string(&path).expect("read back"), LATIN_DRIFT);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_default_exits_0_when_nothing_would_change() {
    let dir = tempfile::tempdir().expect("create scratch");
    let (path, source) = already_converted(dir.path());
    let output = run_convert(&["--to", "en", path.to_str().expect("utf8 path")]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim_end(),
        "1 files already converted"
    );
    assert_eq!(fs::read_to_string(&path).expect("read back"), source);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_write_changes_only_files_that_drift() {
    let dir = tempfile::tempdir().expect("create scratch");
    let drift = dir.path().join("drift.fab");
    fs::write(&drift, LATIN_DRIFT).expect("write fixture");
    let (clean, clean_source) = already_converted(dir.path());
    let clean_mtime = fs::metadata(&clean)
        .and_then(|meta| meta.modified())
        .expect("clean mtime");

    let output = run_convert(&["--to", "en", "--write", dir.path().to_str().expect("utf8")]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(output.status.code(), Some(0), "{stdout}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "{stdout}");
    assert!(lines[0].starts_with("converted ") && lines[0].ends_with("drift.fab"));
    assert_eq!(lines[1], "converted 1 of 2 files");
    assert_ne!(fs::read_to_string(&drift).expect("read drift"), LATIN_DRIFT);
    assert_eq!(
        fs::read_to_string(&clean).expect("read clean"),
        clean_source
    );
    assert_eq!(
        fs::metadata(&clean)
            .and_then(|meta| meta.modified())
            .expect("clean mtime"),
        clean_mtime,
        "an unchanged file must not be touched"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_counts_refused_files_and_never_writes_them() {
    const INVALID_HEADER: &str = "+++ toml\nlocale = [\n\n+++ faber\nmain {}\n";

    let dir = tempfile::tempdir().expect("create scratch");
    let refused = dir.path().join("invalid-header.fab");
    fs::write(&refused, INVALID_HEADER).expect("write invalid header");
    assert_invalid_frontmatter_diagnostic(&refused, INVALID_HEADER);
    let drift = dir.path().join("drift.fab");
    fs::write(&drift, LATIN_DRIFT).expect("write fixture");
    let root = dir.path().to_str().expect("utf8 path");

    let report = run_convert(&["--to", "en", root]);
    let report_out = String::from_utf8_lossy(&report.stdout);
    assert_eq!(report.status.code(), Some(65), "{report_out}");
    assert!(
        !report.stderr.is_empty(),
        "refusal diagnostics reach stderr"
    );
    assert!(
        report_out
            .lines()
            .last()
            .is_some_and(|line| line.ends_with(", 1 refused (nothing written)")),
        "{report_out}"
    );
    assert_eq!(fs::read_to_string(&drift).expect("read drift"), LATIN_DRIFT);
    assert_eq!(
        fs::read_to_string(&refused).expect("read refused"),
        INVALID_HEADER
    );

    let write = run_convert(&["--to", "en", "--write", root]);
    let write_out = String::from_utf8_lossy(&write.stdout);
    assert_eq!(write.status.code(), Some(65), "{write_out}");
    assert!(!write.stderr.is_empty(), "refusal diagnostics reach stderr");
    assert_eq!(
        write_out.lines().last(),
        Some("converted 1 of 2 files, 1 refused (nothing written)")
    );
    assert_eq!(
        fs::read_to_string(&refused).expect("read refused"),
        INVALID_HEADER,
        "a refused file is never written"
    );
    assert_ne!(
        fs::read_to_string(&drift).expect("read converted drift"),
        LATIN_DRIFT,
        "the valid file is still converted"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_en_to_la_to_en_preserves_inline_comments() {
    let dir = tempfile::tempdir().expect("create inline-comment fixture root");
    let path = dir.path().join("inline-comment.fab");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nclass Box { # class opener\n    let signed count # class field\n}\nfn retained() → signed { # body opener\n    let signed answer ← 1 # let comment\n    return answer # return comment\n} # function end\n";
    fs::write(&path, source).expect("write inline-comment fixture");

    let latin_output = run_convert(&[
        "--from",
        "en",
        "--to",
        "la",
        "--stdout",
        path.to_str().expect("utf8 path"),
    ]);
    assert!(
        latin_output.status.success(),
        "en-to-la conversion failed: {}",
        String::from_utf8_lossy(&latin_output.stderr)
    );
    let latin = String::from_utf8(latin_output.stdout).expect("Latin output is UTF-8");
    for comment in [
        "# class opener",
        "# class field",
        "# body opener",
        "# let comment",
        "# return comment",
        "# function end",
    ] {
        assert!(
            latin.contains(comment),
            "Latin output lost {comment}:\n{latin}"
        );
    }
    fs::write(&path, &latin).expect("write Latin fixture");

    let english_output = run_convert(&[
        "--from",
        "la",
        "--to",
        "en",
        "--stdout",
        path.to_str().expect("utf8 path"),
    ]);
    assert!(
        english_output.status.success(),
        "la-to-en conversion failed: {}",
        String::from_utf8_lossy(&english_output.stderr)
    );
    let english = String::from_utf8(english_output.stdout).expect("English output is UTF-8");
    for comment in [
        "# class opener",
        "# class field",
        "# body opener",
        "# let comment",
        "# return comment",
        "# function end",
    ] {
        assert!(
            english.contains(comment),
            "English output lost {comment}:\n{english}"
        );
    }
}

/// A target reader pack with a partial library-member table still converts.
///
/// The `ar` pack lists only a few `norma` library members (`fs.digest_file`, the
/// `sink` methods, `crypto.digest`/`hmac`); every other `norma:fs` and
/// `norma:process` export is absent from its member table. The Faber emitter
/// writes canonical member names, so reemit reanalysis must install imported
/// interfaces at their canonical surface instead of skipping each row as
/// `WARN014` and reporting the emitted calls as unresolved (`CODEGEN006`).
///
/// The `hi` and `th-TH` reader packs carry the full member table and pin the
/// same complete-document property for their scripts; `la` is the control.
#[test]
fn convert_to_sparse_library_pack_emits_full_document() {
    for (example, goldens) in [
        (
            "reference/operator-group/transpose/glyph-transpose.fab",
            [
                ("ar", "format/convert-transpose-ar.expected"),
                ("hi", "format/convert-transpose-hi.expected"),
                ("th-TH", "format/convert-transpose-th-TH.expected"),
                ("la", "format/convert-transpose-la.expected"),
            ],
        ),
        (
            "reference/concept/async-fs-leget/async-solum-leget.fab",
            [
                ("ar", "format/convert-async-ar.expected"),
                ("hi", "format/convert-async-hi.expected"),
                ("th-TH", "format/convert-async-th-TH.expected"),
                ("la", "format/convert-async-la.expected"),
            ],
        ),
    ] {
        let path = example_path(example);
        let source = fs::read_to_string(&path).expect("read exemplar");
        for (to, golden) in goldens {
            let converted = super::super::format::convert_single_doc(
                &path,
                to,
                None,
                &source,
                radix::services::DiagnosticMode::Normal,
                false,
            )
            .unwrap_or_else(|status| panic!("{example} -> {to}: refused with status {status}"));
            let expected =
                fs::read_to_string(example_path(golden)).expect("read conversion golden");
            assert_eq!(
                converted, expected,
                "{example} -> {to}: complete converted document"
            );
        }
    }
    // Every emitted script keeps canonical library member names (the bound name
    // `charta` plus its `norma:fs` members), which is why reanalysis resolves the
    // interface at that surface in each locale.
    let path = example_path("reference/concept/async-fs-leget/async-solum-leget.fab");
    let source = fs::read_to_string(&path).expect("read exemplar");
    for to in ["ar", "hi", "th-TH", "la"] {
        let converted = super::super::format::convert_single_doc(
            &path,
            to,
            None,
            &source,
            radix::services::DiagnosticMode::Normal,
            false,
        )
        .unwrap_or_else(|status| panic!("async exemplar -> {to}: refused with status {status}"));
        assert!(
            converted.contains("charta.write_file") && converted.contains("charta.read_file_async"),
            "{to}: canonical library member names must survive conversion:\n{converted}"
        );
    }
}

/// Exercise the sparse Arabic pack, the full `hi`/`th-TH` packs and the Latin
/// control through the CLI. Each conversion must return the complete pinned
/// document without errors; the transpose source also has an unnecessary
/// mutable binding (WARN013).
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_to_sparse_ar_stdout_command_exit_status_and_streams() {
    for (example, goldens, expect_varia_warning) in [
        (
            "reference/operator-group/transpose/glyph-transpose.fab",
            [
                ("ar", "format/convert-transpose-ar.expected"),
                ("hi", "format/convert-transpose-hi.expected"),
                ("th-TH", "format/convert-transpose-th-TH.expected"),
                ("la", "format/convert-transpose-la.expected"),
            ],
            true,
        ),
        (
            "reference/concept/async-fs-leget/async-solum-leget.fab",
            [
                ("ar", "format/convert-async-ar.expected"),
                ("hi", "format/convert-async-hi.expected"),
                ("th-TH", "format/convert-async-th-TH.expected"),
                ("la", "format/convert-async-la.expected"),
            ],
            false,
        ),
    ] {
        let path = example_path(example);
        for (locale, golden) in goldens {
            let output = run_faber_capture(
                &[
                    "convert",
                    "--to",
                    locale,
                    "--stdout",
                    path.to_str().expect("utf8 path"),
                ],
                None,
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "{example}: --to {locale} --stdout must exit 0:\n{stderr}"
            );
            let stdout = String::from_utf8_lossy(&output.stdout);
            let expected =
                fs::read_to_string(example_path(golden)).expect("read conversion golden");
            assert_eq!(stdout, expected, "{example}: complete {locale} stdout");
            assert!(
                stderr.lines().all(|line| !line.starts_with("error[")),
                "{example}: {locale} warnings must not escalate to errors:\n{stderr}"
            );
            if expect_varia_warning {
                let warn_header = format!(
                    "warning[{}]",
                    radix::module::diagnostics::DiagnosticId::WarnUnnecessaryMut013.code()
                );
                assert!(
                    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess stderr contract pins the code.
                    stderr.contains(&warn_header),
                    "{example}: {locale} must report {warn_header} on stderr:\n{stderr}"
                );
            }
        }
    }
    // The async exemplar's canonical library member names survive the command
    // in every reader locale.
    let path = example_path("reference/concept/async-fs-leget/async-solum-leget.fab");
    for locale in ["ar", "hi", "th-TH", "la"] {
        let output = run_faber_capture(
            &[
                "convert",
                "--to",
                locale,
                "--stdout",
                path.to_str().expect("utf8 path"),
            ],
            None,
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("charta.write_file"),
            "canonical library member names must survive the {locale} conversion:\n{stdout}"
        );
    }
}

#[test]
fn convert_es_round_trips_between_en_es_and_la() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("roundtrip_es.fab");
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn classify(signed value) → bool {\n",
        "    if value ≻ 0 {\n",
        "        return true\n",
        "    } else {\n",
        "        return false\n",
        "    }\n",
        "}\n\n",
        "fn countdown(signed start) → signed {\n",
        "    mut signed current ← start\n",
        "    for ∞ while current ≻ 0 {\n",
        "        current ← current - 1\n",
        "    }\n",
        "    return current\n",
        "}\n\n",
        "main {\n",
        "    let bool ok ← classify(3)\n",
        "    let signed done ← countdown(2)\n",
        "    assert ok\n",
        "    assert done ≡ 0\n",
        "}\n",
    );

    let mut current = source.to_owned();
    let expected_tokens: &[(&str, &[&str], &[&str])] = &[
        (
            "es",
            &[
                "función classify(entero value) → booleano",
                "si value ≻ 0",
                "devolver verdadero",
                "sino",
                "devolver falso",
                "mutable entero current ← start",
                "iterar ∞ mientras current ≻ 0",
                "inicio {",
                "sea booleano ok ← classify(3)",
                "afirmar ok",
            ],
            &["fn ", "return ", "main {", "while "],
        ),
        (
            "la",
            &[
                "functio classify(signatus value) → bivalens",
                "redde verum",
                "secus",
                "redde falsum",
                "itera ∞ dum current ≻ 0",
                "incipit {",
                "adfirma ok",
            ],
            &["función ", "devolver ", "inicio {"],
        ),
        (
            "es",
            &[
                "función classify(entero value) → booleano",
                "devolver verdadero",
                "iterar ∞ mientras current ≻ 0",
                "inicio {",
                "afirmar ok",
            ],
            &["functio ", "redde ", "incipit {"],
        ),
        (
            "en",
            &[
                "fn classify(signed value) → bool",
                "return true",
                "else",
                "return false",
                "for ∞ while current ≻ 0",
                "main {",
                "assert ok",
            ],
            &["función ", "devolver ", "inicio {"],
        ),
    ];

    for (target, must_contain, must_not_contain) in expected_tokens {
        let session = format_session(path, None, &current).expect("source session");
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        let result = reemit_faber(&session, &pack, "roundtrip_es.fab", &current);
        assert!(
            result.success(),
            "conversion to {target} failed: {:?}",
            result.diagnostics
        );
        let code = result.output.expect("converted output").code;
        current =
            converted_source_for_write(path, &current, &code, target).expect("write pipeline");
        let body = split_frontmatter(&current).expect("split frontmatter").body;
        for needle in *must_contain {
            assert!(
                body.contains(needle),
                "expected {target} conversion to contain `{needle}`:\n{current}"
            );
        }
        for forbidden in *must_not_contain {
            assert!(
                !body.contains(forbidden),
                "expected {target} conversion not to leak `{forbidden}`:\n{current}"
            );
        }
        assert_canonical_reparses_with(body, "es conversion roundtrip", Some(&pack))
            .expect("converted output must reparse under target pack");
    }
}

#[test]
fn convert_pt_br_round_trips_between_en_pt_br_and_la() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("roundtrip_pt_br.fab");
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn classify(signed value) → bool {\n",
        "    if value ≻ 0 {\n",
        "        return true\n",
        "    } else {\n",
        "        return false\n",
        "    }\n",
        "}\n\n",
        "fn countdown(signed start) → signed {\n",
        "    mut signed current ← start\n",
        "    for ∞ while current ≻ 0 {\n",
        "        current ← current - 1\n",
        "    }\n",
        "    return current\n",
        "}\n\n",
        "main {\n",
        "    let bool ok ← classify(3)\n",
        "    let signed done ← countdown(2)\n",
        "    assert ok\n",
        "    assert done ≡ 0\n",
        "}\n",
    );

    let mut current = source.to_owned();
    let expected_tokens: &[(&str, &[&str], &[&str])] = &[
        (
            "pt-BR",
            &[
                "função classify(inteiro value) → booleano",
                "se value ≻ 0",
                "retorne verdadeiro",
                "senão",
                "retorne falso",
                "mutável inteiro current ← start",
                "para ∞ enquanto current ≻ 0",
                "principal {",
                "seja booleano ok ← classify(3)",
                "afirme ok",
            ],
            &["fn ", "return ", "main {", "while "],
        ),
        (
            "la",
            &[
                "functio classify(signatus value) → bivalens",
                "redde verum",
                "secus",
                "redde falsum",
                "itera ∞ dum current ≻ 0",
                "incipit {",
                "adfirma ok",
            ],
            &["função ", "retorne ", "principal {"],
        ),
        (
            "pt-BR",
            &[
                "função classify(inteiro value) → booleano",
                "retorne verdadeiro",
                "para ∞ enquanto current ≻ 0",
                "principal {",
                "afirme ok",
            ],
            &["functio ", "redde ", "incipit {"],
        ),
        (
            "en",
            &[
                "fn classify(signed value) → bool",
                "return true",
                "else",
                "return false",
                "for ∞ while current ≻ 0",
                "main {",
                "assert ok",
            ],
            &["função ", "retorne ", "principal {"],
        ),
    ];

    for (target, must_contain, must_not_contain) in expected_tokens {
        let session = format_session(path, None, &current).expect("source session");
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        let result = reemit_faber(&session, &pack, "roundtrip_pt_br.fab", &current);
        assert!(
            result.success(),
            "conversion to {target} failed: {:?}",
            result.diagnostics
        );
        let code = result.output.expect("converted output").code;
        current =
            converted_source_for_write(path, &current, &code, target).expect("write pipeline");
        let body = split_frontmatter(&current).expect("split frontmatter").body;
        for needle in *must_contain {
            assert!(
                body.contains(needle),
                "expected {target} conversion to contain `{needle}`:\n{current}"
            );
        }
        for forbidden in *must_not_contain {
            assert!(
                !body.contains(forbidden),
                "expected {target} conversion not to leak `{forbidden}`:\n{current}"
            );
        }
        assert_canonical_reparses_with(body, "pt-BR conversion roundtrip", Some(&pack))
            .expect("converted output must reparse under target pack");
    }
}

#[test]
fn convert_de_round_trips_between_en_de_and_la() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("roundtrip_de.fab");
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn classify(signed value) → bool {\n",
        "    if value ≻ 0 {\n",
        "        return true\n",
        "    } else {\n",
        "        return false\n",
        "    }\n",
        "}\n\n",
        "fn countdown(signed start) → signed {\n",
        "    mut signed current ← start\n",
        "    for ∞ while current ≻ 0 {\n",
        "        current ← current - 1\n",
        "    }\n",
        "    return current\n",
        "}\n\n",
        "main {\n",
        "    let bool ok ← classify(3)\n",
        "    let signed done ← countdown(2)\n",
        "    assert ok\n",
        "    assert done ≡ 0\n",
        "}\n",
    );

    let mut current = source.to_owned();
    let expected_tokens: &[(&str, &[&str], &[&str])] = &[
        (
            "de",
            &[
                "funktion classify(ganzzahl value) → boolesch",
                "wenn value ≻ 0",
                "rückgabe wahr",
                "sonst",
                "rückgabe falsch",
                "änderbar ganzzahl current ← start",
                "für ∞ solange current ≻ 0",
                "start {",
                "sei boolesch ok ← classify(3)",
                "prüfe ok",
            ],
            &["fn ", "return ", "main {", "while "],
        ),
        (
            "la",
            &[
                "functio classify(signatus value) → bivalens",
                "redde verum",
                "secus",
                "redde falsum",
                "itera ∞ dum current ≻ 0",
                "incipit {",
                "adfirma ok",
            ],
            &["funktion ", "rückgabe ", "start {"],
        ),
        (
            "de",
            &[
                "funktion classify(ganzzahl value) → boolesch",
                "rückgabe wahr",
                "für ∞ solange current ≻ 0",
                "start {",
                "prüfe ok",
            ],
            &["functio ", "redde ", "incipit {"],
        ),
        (
            "en",
            &[
                "fn classify(signed value) → bool",
                "return true",
                "else",
                "return false",
                "for ∞ while current ≻ 0",
                "main {",
                "assert ok",
            ],
            &["funktion ", "rückgabe ", "start {"],
        ),
    ];

    for (target, must_contain, must_not_contain) in expected_tokens {
        let session = format_session(path, None, &current).expect("source session");
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        let result = reemit_faber(&session, &pack, "roundtrip_de.fab", &current);
        assert!(
            result.success(),
            "conversion to {target} failed: {:?}",
            result.diagnostics
        );
        let code = result.output.expect("converted output").code;
        current =
            converted_source_for_write(path, &current, &code, target).expect("write pipeline");
        let body = split_frontmatter(&current).expect("split frontmatter").body;
        for needle in *must_contain {
            assert!(
                body.contains(needle),
                "expected {target} conversion to contain `{needle}`:\n{current}"
            );
        }
        for forbidden in *must_not_contain {
            assert!(
                !body.contains(forbidden),
                "expected {target} conversion not to leak `{forbidden}`:\n{current}"
            );
        }
        assert_canonical_reparses_with(body, "de conversion roundtrip", Some(&pack))
            .expect("converted output must reparse under target pack");
    }
}

#[test]
fn convert_fr_round_trips_between_en_fr_and_la() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("roundtrip_fr.fab");
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn classify(signed value) → bool {\n",
        "    if value ≻ 0 {\n",
        "        return true\n",
        "    } else {\n",
        "        return false\n",
        "    }\n",
        "}\n\n",
        "fn countdown(signed start) → signed {\n",
        "    mut signed current ← start\n",
        "    for ∞ while current ≻ 0 {\n",
        "        current ← current - 1\n",
        "    }\n",
        "    return current\n",
        "}\n\n",
        "main {\n",
        "    let bool ok ← classify(3)\n",
        "    let signed done ← countdown(2)\n",
        "    assert ok\n",
        "    assert done ≡ 0\n",
        "}\n",
    );

    let mut current = source.to_owned();
    let expected_tokens: &[(&str, &[&str], &[&str])] = &[
        (
            "fr",
            &[
                "fonction classify(entier value) → booléen",
                "si value ≻ 0",
                "retourner vrai",
                "sinon",
                "retourner faux",
                "mutable entier current ← start",
                "pour ∞ pendant current ≻ 0",
                "principal {",
                "soit booléen ok ← classify(3)",
                "affirmer ok",
            ],
            &["fn ", "return ", "main {", "while "],
        ),
        (
            "la",
            &[
                "functio classify(signatus value) → bivalens",
                "redde verum",
                "secus",
                "redde falsum",
                "itera ∞ dum current ≻ 0",
                "incipit {",
                "adfirma ok",
            ],
            &["fonction ", "retourner ", "principal {"],
        ),
        (
            "fr",
            &[
                "fonction classify(entier value) → booléen",
                "retourner vrai",
                "pour ∞ pendant current ≻ 0",
                "principal {",
                "affirmer ok",
            ],
            &["functio ", "redde ", "incipit {"],
        ),
        (
            "en",
            &[
                "fn classify(signed value) → bool",
                "return true",
                "else",
                "return false",
                "for ∞ while current ≻ 0",
                "main {",
                "assert ok",
            ],
            &["fonction ", "retourner ", "principal {"],
        ),
    ];

    for (target, must_contain, must_not_contain) in expected_tokens {
        let session = format_session(path, None, &current).expect("source session");
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        let result = reemit_faber(&session, &pack, "roundtrip_fr.fab", &current);
        assert!(
            result.success(),
            "conversion to {target} failed: {:?}",
            result.diagnostics
        );
        let code = result.output.expect("converted output").code;
        current =
            converted_source_for_write(path, &current, &code, target).expect("write pipeline");
        let body = split_frontmatter(&current).expect("split frontmatter").body;
        for needle in *must_contain {
            assert!(
                body.contains(needle),
                "expected {target} conversion to contain `{needle}`:\n{current}"
            );
        }
        for forbidden in *must_not_contain {
            assert!(
                !body.contains(forbidden),
                "expected {target} conversion not to leak `{forbidden}`:\n{current}"
            );
        }
        assert_canonical_reparses_with(body, "fr conversion roundtrip", Some(&pack))
            .expect("converted output must reparse under target pack");
    }
}

#[test]
fn convert_ru_round_trips_between_en_ru_and_la() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("roundtrip_ru.fab");
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn classify(signed value) → bool {\n",
        "    if value ≻ 0 {\n",
        "        return true\n",
        "    } else {\n",
        "        return false\n",
        "    }\n",
        "}\n\n",
        "fn countdown(signed start) → signed {\n",
        "    mut signed current ← start\n",
        "    for ∞ while current ≻ 0 {\n",
        "        current ← current - 1\n",
        "    }\n",
        "    return current\n",
        "}\n\n",
        "main {\n",
        "    let bool ok ← classify(3)\n",
        "    let signed done ← countdown(2)\n",
        "    assert ok\n",
        "    assert done ≡ 0\n",
        "}\n",
    );

    let mut current = source.to_owned();
    let expected_tokens: &[(&str, &[&str], &[&str])] = &[
        (
            "ru",
            &[
                "функция classify(целое value) → булево",
                "если value ≻ 0",
                "верни истина",
                "иначе",
                "верни ложь",
                "изменяемый целое current ← start",
                "для ∞ пока current ≻ 0",
                "начало {",
                "пусть булево ok ← classify(3)",
                "утверди ok",
            ],
            &["fn ", "return ", "main {", "while "],
        ),
        (
            "la",
            &[
                "functio classify(signatus value) → bivalens",
                "redde verum",
                "secus",
                "redde falsum",
                "itera ∞ dum current ≻ 0",
                "incipit {",
                "adfirma ok",
            ],
            &["функция ", "верни ", "начало {"],
        ),
        (
            "ru",
            &[
                "функция classify(целое value) → булево",
                "верни истина",
                "для ∞ пока current ≻ 0",
                "начало {",
                "утверди ok",
            ],
            &["functio ", "redde ", "incipit {"],
        ),
        (
            "en",
            &[
                "fn classify(signed value) → bool",
                "return true",
                "else",
                "return false",
                "for ∞ while current ≻ 0",
                "main {",
                "assert ok",
            ],
            &["функция ", "верни ", "начало {"],
        ),
    ];

    for (target, must_contain, must_not_contain) in expected_tokens {
        let session = format_session(path, None, &current).expect("source session");
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        let result = reemit_faber(&session, &pack, "roundtrip_ru.fab", &current);
        assert!(
            result.success(),
            "conversion to {target} failed: {:?}",
            result.diagnostics
        );
        let code = result.output.expect("converted output").code;
        current =
            converted_source_for_write(path, &current, &code, target).expect("write pipeline");
        let body = split_frontmatter(&current).expect("split frontmatter").body;
        for needle in *must_contain {
            assert!(
                body.contains(needle),
                "expected {target} conversion to contain `{needle}`:\n{current}"
            );
        }
        for forbidden in *must_not_contain {
            assert!(
                !body.contains(forbidden),
                "expected {target} conversion not to leak `{forbidden}`:\n{current}"
            );
        }
        assert_canonical_reparses_with(body, "ru conversion roundtrip", Some(&pack))
            .expect("converted output must reparse under target pack");
    }
}

#[test]
fn convert_he_round_trips_between_en_he_and_la() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("roundtrip_he.fab");
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn classify(signed value) → bool {\n",
        "    if value ≻ 0 {\n",
        "        return true\n",
        "    } else {\n",
        "        return false\n",
        "    }\n",
        "}\n\n",
        "fn countdown(signed start) → signed {\n",
        "    mut signed current ← start\n",
        "    for ∞ while current ≻ 0 {\n",
        "        current ← current - 1\n",
        "    }\n",
        "    return current\n",
        "}\n\n",
        "main {\n",
        "    let bool ok ← classify(3)\n",
        "    let signed done ← countdown(2)\n",
        "    assert ok\n",
        "    assert done ≡ 0\n",
        "}\n",
    );

    let mut current = source.to_owned();
    let expected_tokens: &[(&str, &[&str], &[&str])] = &[
        (
            "he",
            &[
                "פונקציה classify(שלם value) → בוליאני",
                "אם value ≻ 0",
                "החזר אמת",
                "אחרת",
                "החזר שקר",
                "משתנה שלם current ← start",
                "עבור ∞ בעוד current ≻ 0",
                "ראשי {",
                "יהי בוליאני ok ← classify(3)",
                "אשר ok",
            ],
            &["fn ", "return ", "main {", "while "],
        ),
        (
            "la",
            &[
                "functio classify(signatus value) → bivalens",
                "redde verum",
                "secus",
                "redde falsum",
                "itera ∞ dum current ≻ 0",
                "incipit {",
                "adfirma ok",
            ],
            &["פונקציה ", "החזר ", "ראשי {"],
        ),
        (
            "he",
            &[
                "פונקציה classify(שלם value) → בוליאני",
                "החזר אמת",
                "עבור ∞ בעוד current ≻ 0",
                "ראשי {",
                "אשר ok",
            ],
            &["functio ", "redde ", "incipit {"],
        ),
        (
            "en",
            &[
                "fn classify(signed value) → bool",
                "return true",
                "else",
                "return false",
                "for ∞ while current ≻ 0",
                "main {",
                "assert ok",
            ],
            &["פונקציה ", "החזר ", "ראשי {"],
        ),
    ];

    for (target, must_contain, must_not_contain) in expected_tokens {
        let session = format_session(path, None, &current).expect("source session");
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        let result = reemit_faber(&session, &pack, "roundtrip_he.fab", &current);
        assert!(
            result.success(),
            "conversion to {target} failed: {:?}",
            result.diagnostics
        );
        let code = result.output.expect("converted output").code;
        current =
            converted_source_for_write(path, &current, &code, target).expect("write pipeline");
        let body = split_frontmatter(&current).expect("split frontmatter").body;
        for needle in *must_contain {
            assert!(
                body.contains(needle),
                "expected {target} conversion to contain `{needle}`:\n{current}"
            );
        }
        for forbidden in *must_not_contain {
            assert!(
                !body.contains(forbidden),
                "expected {target} conversion not to leak `{forbidden}`:\n{current}"
            );
        }
        assert_canonical_reparses_with(body, "he conversion roundtrip", Some(&pack))
            .expect("converted output must reparse under target pack");
    }
}

#[test]
fn convert_reverse_range_round_trips_across_translated_locales() {
    use super::super::format::{converted_source_for_write, format_session};
    use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
    use radix::module::driver::{reemit_faber, split_frontmatter};

    let path = Path::new("roundtrip_reverse_range.fab");
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn sum_reverse() → signed {\n",
        "    mut signed total ← 0\n",
        "    for reverse 0 ‥ 5 let x {\n",
        "        total ← total + x\n",
        "    }\n",
        "    return total\n",
        "}\n\n",
        "main {\n",
        "    assert sum_reverse() ≡ 10\n",
        "}\n",
    );

    let en_pack = faber_cli::package::embedded_conversion_locale_pack("en").expect("en pack");
    let en_session = format_session(path, None, source).expect("en source session");
    let translated_ids = radix::module::locale::installed_locale_registry().translated_ids();
    assert!(
        !translated_ids.is_empty(),
        "expected at least one installed translated locale pack"
    );

    for target in translated_ids {
        let pack =
            faber_cli::package::embedded_conversion_locale_pack(target).expect("target pack");
        assert!(
            !pack.keyword_fallbacks().contains(&"retro"),
            "locale pack `{target}` is missing a `retro` keyword row"
        );
        let retro_surface = pack.contextual_keyword_surface("retro");

        let to_target = reemit_faber(&en_session, &pack, "roundtrip_reverse_range.fab", source);
        assert!(
            to_target.success(),
            "en -> {target} reverse-range conversion failed: {:?}",
            to_target.diagnostics
        );
        let target_code = to_target.output.expect("converted target output").code;
        let target_doc = converted_source_for_write(path, source, &target_code, target)
            .expect("target write pipeline");
        let target_body = split_frontmatter(&target_doc)
            .expect("split target frontmatter")
            .body;
        let expected_range = format!("{retro_surface} 0 ‥ 5");
        assert!(
            target_body.contains(&expected_range),
            "expected {target} conversion to contain `{expected_range}`:\n{target_doc}"
        );
        assert_canonical_reparses_with(
            target_body,
            &format!("{target} reverse-range conversion"),
            Some(&pack),
        )
        .unwrap_or_else(|err| panic!("{target} reverse-range output failed to reparse: {err}"));

        let target_session = format_session(path, None, &target_doc).expect("target session");
        let back_to_en = reemit_faber(
            &target_session,
            &en_pack,
            "roundtrip_reverse_range.fab",
            &target_doc,
        );
        assert!(
            back_to_en.success(),
            "{target} -> en reverse-range conversion failed: {:?}",
            back_to_en.diagnostics
        );
        let en_code = back_to_en.output.expect("round-tripped en output").code;
        let en_doc =
            converted_source_for_write(path, &target_doc, &en_code, "en").expect("en write");
        let en_body = split_frontmatter(&en_doc)
            .expect("split en frontmatter")
            .body;
        assert!(
            en_body.contains("for reverse 0 ‥ 5 let x"),
            "expected {target} -> en round-trip to preserve `for reverse 0 ‥ 5 let x`:\n{en_doc}"
        );
        assert_canonical_reparses_with(
            en_body,
            &format!("{target} -> en reverse-range round-trip"),
            Some(&en_pack),
        )
        .unwrap_or_else(|err| panic!("{target} -> en output failed to reparse: {err}"));
    }
}
