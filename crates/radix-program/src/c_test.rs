//! Package-to-C assembly tests: real interfaces, real units, whole-package
//! emission through [`build_package_c`] — the compiler-owned half the product
//! build test in `faber` links and runs.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use radix_module::codegen::Target;
use radix_module::driver::Config;

use crate::c::{CPackageOptions, build_package_c};

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("radix-package-c-{label}-{nonce}"));
    fs::create_dir_all(&path).expect("create temp dir");
    path
}

/// A two-file package: `src/util.fab` exports `double`, `src/main.fab`
/// imports it and calls it from the entry.
fn write_two_file_package(dir: &Path) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "c-two-file"
version = "1.0.0"
edition = "2026"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write manifest");
    fs::write(
        src.join("util.fab"),
        "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
    )
    .expect("write util");
    fs::write(
        src.join("main.fab"),
        "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
    )
    .expect("write main");
    src.join("main.fab")
}

fn build_two_file(dir: &Path) -> crate::c::CPackageBuild {
    let input = write_two_file_package(dir);
    let out = dir.join("target").join("c-units");
    let config = Config::default().with_target(Target::HirC);
    build_package_c(
        &config,
        &input,
        &CPackageOptions::new(out),
        &crate::test_support::test_analysis_seams(),
    )
    .expect("package C build")
}

#[test]
fn two_file_package_writes_one_entry_unit_and_one_library_unit() {
    let dir = temp_dir("two-file");
    let build = build_two_file(&dir);

    let mut names: Vec<&str> = build
        .units
        .iter()
        .map(|unit| {
            unit.path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("")
        })
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["main.c", "util.c"], "{:?}", build.units);
    assert!(build.entry_path.ends_with("main.c"));

    // The entry unit declares the export's symbol and calls it; it is the
    // only unit with a `main`.
    let entry = fs::read_to_string(
        build
            .units
            .iter()
            .find(|unit| unit.is_entry)
            .expect("entry unit")
            .path
            .clone(),
    )
    .expect("read entry unit");
    assert!(entry.contains("int64_t f_double(int64_t);"), "{entry}");
    assert!(entry.contains("f_double(INT64_C(21))"), "{entry}");
    assert_eq!(entry.matches("int main(").count(), 1, "{entry}");

    // The exporting unit defines with external linkage and emits no `main`.
    let library = fs::read_to_string(
        build
            .units
            .iter()
            .find(|unit| !unit.is_entry)
            .expect("library unit")
            .path
            .clone(),
    )
    .expect("read library unit");
    assert!(
        library.contains("\nint64_t f_double(int64_t p_n) {"),
        "external linkage, no `static`: {library}"
    );
    assert!(!library.contains("int main("), "{library}");
}

#[test]
fn a_renamed_module_does_not_leave_its_stale_unit_behind() {
    let dir = temp_dir("stale-unit");
    {
        let build = build_two_file(&dir);
        assert!(build.output_dir.join("util.c").is_file());
    }
    // Rename the sibling module and rebuild: the old `util.c` must not linger
    // on the unit set a later link would consume.
    fs::rename(dir.join("src/util.fab"), dir.join("src/adjutor.fab")).expect("rename module");
    fs::write(
        dir.join("src/main.fab"),
        "import from \"./adjutor\" adjutor as u\n\nmain {\n    print u.double(21)\n}\n",
    )
    .expect("rewrite main");
    let input = dir.join("src").join("main.fab");
    let config = Config::default().with_target(Target::HirC);
    let build = build_package_c(
        &config,
        &input,
        &CPackageOptions::new(dir.join("target").join("c-units")),
        &crate::test_support::test_analysis_seams(),
    )
    .expect("package C build after rename");
    assert!(!build.output_dir.join("util.c").exists());
    assert!(build.output_dir.join("adjutor.c").is_file());
}
