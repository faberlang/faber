//! Package-to-C assembly tests: real interfaces, real units, whole-package
//! emission through [`build_package_c`] — the compiler-owned half the product
//! build test in `faber` links and runs.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{Config, DiagnosticPolicy};

use crate::c::{CPackageOptions, build_package_c, build_package_c_from_graph};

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
edition = "balbus"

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

/// Write a package whose manifest entry is `src/main.fab` and whose units are
/// the given `(file name, source)` pairs under `src/`.
fn write_units(dir: &Path, units: &[(&str, &str)]) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    for (name, source) in units {
        let path = src.join(name);
        fs::create_dir_all(path.parent().expect("parent")).expect("create nested dir");
        fs::write(&path, source).expect("write unit");
    }
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "c-units"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write manifest");
    src.join("main.fab")
}

/// Build the C unit set for a package written by [`write_units`], under the
/// given config.
fn build_units(
    dir: &Path,
    config: &Config,
) -> Result<crate::c::CPackageBuild, Vec<radix_module::diagnostics::Diagnostic>> {
    let input = dir.join("src").join("main.fab");
    build_package_c(
        config,
        &input,
        &CPackageOptions::new(dir.join("target").join("c-units")),
        &crate::test_support::test_analysis_seams(),
    )
}

/// The diagnostic ID and issue arg of a package diagnostic, for refusal-identity assertions.
fn error_identity(
    diagnostics: &[radix_module::diagnostics::Diagnostic],
) -> (Option<DiagnosticId>, String) {
    diagnostics
        .iter()
        .find(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| {
            (
                diagnostic.diagnostic_id,
                diagnostic.issue().unwrap_or_default().to_owned(),
            )
        })
        .unwrap_or_default()
}

#[test]
fn package_c_preserves_discard_binding_initializers() {
    let dir = temp_dir("discard-binding");
    write_units(
        &dir,
        &[(
            "main.fab",
            "main {\n    let int ? ← 6 * 7\n    let int n ← 9\n    print n\n}\n",
        )],
    );
    let build =
        build_units(&dir, &Config::default().with_target(Target::HirC)).expect("package C build");
    let entry = fs::read_to_string(&build.entry_path).expect("read entry unit");
    assert!(
        entry.contains("(void)INT64_C(42);"),
        "discard initializer must be emitted:\n{entry}"
    );
    assert!(
        entry.contains("INT64_C(9)"),
        "neighboring local must remain:\n{entry}"
    );
}

#[test]
fn package_c_preserves_discard_binding_witness() {
    let dir = temp_dir("discard-binding");
    write_units(
        &dir,
        &[(
            "main.fab",
            "main {\n    let int ? ← 6 * 7\n    print 1\n}\n",
        )],
    );
    let build =
        build_units(&dir, &Config::default().with_target(Target::HirC)).expect("package C build");
    let entry = fs::read_to_string(build.entry_path).expect("read entry unit");
    assert!(
        entry.contains("(void)INT64_C(42);"),
        "discarded initializer: {entry}"
    );
    assert!(entry.contains("INT64_C(1)"), "following statement: {entry}");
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

/// A1: an importer's private function with the same source spelling as an
/// imported function must not replace it. The import keeps the agreed symbol
/// `f_double` (the exporter defines it); the private function takes a
/// distinct C name, so the import call runs the imported body.
#[test]
fn a_private_function_sharing_an_imported_name_cannot_replace_it() {
    let dir = temp_dir("a1-private-replaces-import");
    write_units(
        &dir,
        &[
            (
                "util.fab",
                "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nfn double(int n) → int {\n    return n * 3\n}\n\nmain {\n    print u.double(21)\n    print double(5)\n}\n",
            ),
        ],
    );
    let build =
        build_units(&dir, &Config::default().with_target(Target::HirC)).expect("package C build");
    let entry = fs::read_to_string(&build.entry_path).expect("read entry unit");
    assert!(
        entry.contains("int64_t f_double(int64_t);\n"),
        "the import's prototype keeps the agreed symbol: {entry}"
    );
    assert!(
        entry.contains("f_double(INT64_C(21))"),
        "the namespace call reaches the imported body: {entry}"
    );
    assert!(
        entry.contains("static int64_t f_double_1(int64_t p_n)"),
        "the private function takes a distinct C name: {entry}"
    );
    assert!(
        entry.contains("f_double_1(INT64_C(5))"),
        "the local call reaches the local body: {entry}"
    );
}

/// A2: a parameter that shadows the import alias keeps the namespace call's
/// resolution — the typechecker recovers the namespace from the Path's source
/// spelling (`path_namespace_name`), and the C assembly recovers it the same
/// way instead of typing the call as a method on the parameter.
#[test]
fn a_namespace_call_through_a_shadowed_parameter_stays_an_import() {
    let dir = temp_dir("a2-shadowed-parameter");
    write_units(
        &dir,
        &[
            (
                "util.fab",
                "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nfn scale(int u) → int {\n    return u.double(21)\n}\n\nmain {\n    print scale(0)\n}\n",
            ),
        ],
    );
    let build = build_units(&dir, &Config::default().with_target(Target::HirC))
        .expect("the shadowed-alias call is an import, not a refusal");
    let entry = fs::read_to_string(&build.entry_path).expect("read entry unit");
    assert!(
        entry.contains("f_double(INT64_C(21))"),
        "the call through the shadowed parameter names the export's symbol: {entry}"
    );
}

/// A3: the package-wide arena decision re-emits every unit, including one
/// that uses nothing from the runtime; the arena type lives in `faber.h`, so
/// the forced arena forces the include.
#[test]
fn a_package_wide_arena_forces_the_runtime_include_on_every_unit() {
    let dir = temp_dir("a3-arena-include");
    write_units(
        &dir,
        &[
            (
                "util.fab",
                "@ public\nfn greeting() → string {\n    return \"hello\" + \" world\"\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nmain {\n}\n",
            ),
        ],
    );
    let build =
        build_units(&dir, &Config::default().with_target(Target::HirC)).expect("package C build");
    let entry = fs::read_to_string(&build.entry_path).expect("read entry unit");
    assert!(
        entry.contains("faber_arena"),
        "the sibling's allocation threads the arena through the entry: {entry}"
    );
    assert!(
        entry.contains("#include \"faber.h\""),
        "a unit the arena alone reaches still includes the runtime header: {entry}"
    );
}

/// A4: two units whose module keys spell one C file name refuse by name —
/// the second write would silently replace the first unit's translation unit.
#[test]
fn two_units_spelling_one_c_file_name_refuse_by_name() {
    let dir = temp_dir("a4-unit-file-collision");
    write_units(
        &dir,
        &[
            (
                "a_b.fab",
                "@ public\nfn first() → int {\n    return 11\n}\n",
            ),
            (
                "a/b.fab",
                "@ public\nfn second() → int {\n    return 22\n}\n",
            ),
            (
                "main.fab",
                "import from \"./a_b\" flat\nimport from \"./a/b\" nested\n\nmain {\n    print flat.first()\n    print nested.second()\n}\n",
            ),
        ],
    );
    let diagnostics = build_units(&dir, &Config::default().with_target(Target::HirC))
        .expect_err("a unit file collision must refuse");
    assert_eq!(
        diagnostics.first().and_then(|d| d.issue()),
        Some("package_c_unit_file_collision"),
        "{diagnostics:#?}"
    );
}

#[test]
fn case_only_unit_file_collisions_refuse_portable_builds() {
    let dir = temp_dir("case-insensitive-unit-file-collision");
    write_units(
        &dir,
        &[
            (
                "a_b.fab",
                "@ public\nfn first() → int {\n    return 11\n}\n",
            ),
            (
                "a/B.fab",
                "@ public\nfn second() → int {\n    return 22\n}\n",
            ),
            (
                "main.fab",
                "import from \"./a_b\" flat\nimport from \"./a/B\" nested\n\nmain {\n    print flat.first()\n    print nested.second()\n}\n",
            ),
        ],
    );
    let diagnostics = build_units(&dir, &Config::default().with_target(Target::HirC))
        .expect_err("case-only generated file names must refuse before writing");
    assert_eq!(
        diagnostics.first().and_then(|d| d.issue()),
        Some("package_c_unit_file_collision"),
        "{diagnostics:#?}"
    );
}

/// A5: the C package lane answers the warn policy like every package lane —
/// a warning the policy denies refuses the build.
#[test]
fn the_c_package_lane_applies_the_warn_policy() {
    let dir = temp_dir("a5-warn-policy");
    write_units(
        &dir,
        &[
            (
                "util.fab",
                "@ public\nfn double(int n) → int {\n    return n * 2\n}\n\nfn unused_helper(int n) → int {\n    return n + 1\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
            ),
        ],
    );
    build_units(&dir, &Config::default().with_target(Target::HirC))
        .expect("a warning nobody denies builds");
    let diagnostics = build_units(
        &dir,
        &Config::default()
            .with_target(Target::HirC)
            .with_diagnostic_policy(DiagnosticPolicy::deny_warnings()),
    )
    .expect_err("a denied warning refuses the C package build");
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)
                && diagnostic.is_error()
        }),
        "the denied warning is promoted to an error: {diagnostics:#?}"
    );
}

/// A5: a warning nobody denies rides the successful build instead of
/// vanishing — the product prints what the analysis said.
#[test]
fn a_surviving_warning_rides_the_build() {
    let dir = temp_dir("a5-warning-carried");
    write_units(
        &dir,
        &[
            (
                "util.fab",
                "@ public\nfn double(int n) → int {\n    return n * 2\n}\n\nfn unused_helper(int n) → int {\n    return n + 1\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
            ),
        ],
    );
    let build =
        build_units(&dir, &Config::default().with_target(Target::HirC)).expect("package C build");
    assert!(
        build.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)
                && !diagnostic.is_error()
        }),
        "the surviving warning rides the build: {:#?}",
        build.diagnostics
    );
}

/// Two units exporting one C symbol refuse by name before any file is
/// written: the linker would see one symbol defined twice.
#[test]
fn two_units_exporting_one_c_symbol_refuse_by_name() {
    let dir = temp_dir("refusal-export-collision");
    write_units(
        &dir,
        &[
            (
                "one.fab",
                "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
            ),
            (
                "two.fab",
                "@ public\nfn double(int n) → int {\n    return n * 3\n}\n",
            ),
            (
                "main.fab",
                "import from \"./one\" one\nimport from \"./two\" two\n\nmain {\n    print one.double(1)\n    print two.double(2)\n}\n",
            ),
        ],
    );
    let diagnostics = build_units(&dir, &Config::default().with_target(Target::HirC))
        .expect_err("an export collision must refuse");
    assert_eq!(
        error_identity(&diagnostics),
        (
            Some(DiagnosticId::PackageBuildFailed),
            "package_c_export_collision".to_owned(),
        ),
        "{diagnostics:#?}"
    );
}

/// A library import names a module no unit of this package provides: the
/// interface's identity carries a provider and a module path, and package
/// emission links only its own units, so the export's home is missing.
#[test]
fn a_library_imported_export_refuses_its_missing_home_by_name() {
    let dir = temp_dir("refusal-export-home-missing");
    write_units(
        &dir,
        &[(
            "main.fab",
            "import from \"norma:math\" math\n\nmain {\n    print math.add(1.0, 2.0)\n}\n",
        )],
    );
    let diagnostics = build_units(
        &dir,
        &Config::default()
            .with_target(Target::HirC)
            .with_library_home(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib")),
    )
    .expect_err("a library import has no home unit in this package");
    assert_eq!(
        error_identity(&diagnostics),
        (
            Some(DiagnosticId::PackageBuildFailed),
            "package_c_export_home_missing".to_owned(),
        ),
        "{diagnostics:#?}"
    );
}

/// A unit set with no entry unit refuses by name: exactly one translation
/// unit may carry `main`.
#[test]
fn a_unit_set_without_an_entry_unit_refuses_by_name() {
    let dir = temp_dir("refusal-entry-missing");
    let input = write_units(
        &dir,
        &[
            (
                "util.fab",
                "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
            ),
        ],
    );
    let config = Config::default().with_target(Target::HirC);
    let mut package = crate::analyze::analyze_package(
        &config,
        &input,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("package analysis");
    for (_, node) in package.nodes.iter_mut() {
        node.is_entry = false;
    }
    let diagnostics = build_package_c_from_graph(
        &package,
        &CPackageOptions::new(dir.join("target").join("c-units")),
    )
    .expect_err("a unit set without an entry must refuse");
    assert_eq!(
        error_identity(&diagnostics),
        (
            Some(DiagnosticId::PackageBuildFailed),
            "package_c_entry_missing".to_owned(),
        ),
        "{diagnostics:#?}"
    );
}

/// Cross-module arena elision follows only the explicit `InterfaceCallable.is_static`
/// contract: an exported `static` function drops `faber_arena *` in both units, while
/// an unlabeled export keeps `faber_arena *` even when its own body does not allocate.
#[test]
fn exported_and_imported_static_functions_agree_on_elided_arena_abi() {
    let dir = temp_dir("static-arena-elision");
    write_units(
        &dir,
        &[
            (
                "util.fab",
                "class Pair {\n    let int a\n    let int b\n}\n\n@ public\nfn fast(int n) static → int {\n    let Pair p ← Pair { a ← n, b ← n }\n    return p.a + p.b\n}\n\n@ public\nfn unlabeled(int n) → int {\n    return n + 5\n}\n\n@ public\nfn tag(int n) → string {\n    return \"n=§\"(n)\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nmain {\n    print u.fast(10)\n    print u.unlabeled(10)\n    print u.tag(10)\n}\n",
            ),
        ],
    );
    let build =
        build_units(&dir, &Config::default().with_target(Target::HirC)).expect("package C build");
    let util_unit = build
        .units
        .iter()
        .find(|unit| !unit.is_entry)
        .expect("library unit");
    let util_c = fs::read_to_string(&util_unit.path).expect("read util unit");
    let entry_c = fs::read_to_string(&build.entry_path).expect("read entry unit");

    assert!(
        util_c.contains("int64_t f_fast(int64_t p_n) {"),
        "authored static export elides arena parameter even when constructing a class: {util_c}"
    );
    assert!(
        util_c.contains("static int64_t f_unlabeled_static(int64_t p_n) {"),
        "unlabeled static export emits an internal arena-elided body: {util_c}"
    );
    assert!(
        util_c.contains(
            "int64_t f_unlabeled(faber_arena *faber_a, int64_t p_n) {\n    (void)faber_a;\n    return f_unlabeled_static(p_n);\n}"
        ),
        "unlabeled export keeps arena parameter wrapper to match FileInterface: {util_c}"
    );
    assert!(
        entry_c.contains("int64_t f_fast(int64_t);"),
        "importer prototype for static export omits arena: {entry_c}"
    );
    assert!(
        entry_c.contains("f_fast(INT64_C(10))"),
        "importer call to static export omits faber_a: {entry_c}"
    );
    assert!(
        entry_c.contains("int64_t f_unlabeled(faber_arena *, int64_t);"),
        "importer prototype for unlabeled export keeps arena: {entry_c}"
    );
    assert!(
        entry_c.contains("f_unlabeled(faber_a, INT64_C(10))"),
        "importer call to unlabeled export passes faber_a: {entry_c}"
    );
}

#[test]
fn exported_and_imported_static_bounded_list_agrees_on_sret_abi_and_runs_sanitized() {
    let dir = temp_dir("static-sret-bounded-list");
    write_units(
        &dir,
        &[
            (
                "util.fab",
                "@ public\nfn make_quad(i32 x) static → list<i32, size 4> {\n    mut list<i32, size 4> xs ← [x, x + 1]\n    do { xs.append(x + 2) } catch err { print err }\n    let list<i32, size 4> dup ← copy xs\n    return dup\n}\n\n@ public\nfn tag(i32 n) → string {\n    return \"len=§\"(n)\n}\n",
            ),
            (
                "main.fab",
                "import from \"./util\" util as u\n\nfn count_static(i32 x) static → i32 {\n    let list<i32, size 4> xs ← u.make_quad(x)\n    print xs\n    return xs.length() ↦ i32 ⊥ 0\n}\n\nmain {\n    let list<i32, size 4> direct ← u.make_quad(10)\n    print direct\n    print u.tag(count_static(3))\n}\n",
            ),
        ],
    );
    let build =
        build_units(&dir, &Config::default().with_target(Target::HirC)).expect("package C build");
    let util_unit = build
        .units
        .iter()
        .find(|unit| !unit.is_entry)
        .expect("library unit");
    let util_c = fs::read_to_string(&util_unit.path).expect("read util unit");
    let entry_c = fs::read_to_string(&build.entry_path).expect("read entry unit");

    assert!(
        util_c.contains(
            "faber_list_i32 *f_make_quad(faber_sret_list_i32_4 *faber_sret, int32_t p_x) {"
        ),
        "exported static bounded-list fn uses caller-owned sret without arena: {util_c}"
    );
    assert!(!util_c.contains("faber_static_alloc"), "{util_c}");
    assert!(
        entry_c.contains("faber_list_i32 *f_make_quad(faber_sret_list_i32_4 *, int32_t);"),
        "importer prototype matches exporter sret ABI: {entry_c}"
    );

    let bin = dir.join("out_bin");
    let runtime_c = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compile = std::process::Command::new("cc")
        .arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Wno-unused-const-variable")
        .arg("-Wno-unused-variable")
        .arg("-Werror")
        .arg("-fsanitize=undefined,address")
        .arg("-I")
        .arg(&runtime_c)
        .arg(&util_unit.path)
        .arg(&build.entry_path)
        .arg("-lm")
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("invoke cc");
    assert!(
        compile.status.success(),
        "sanitized C link failed:\nstderr:\n{}\nutil.c:\n{util_c}\nentry.c:\n{entry_c}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = std::process::Command::new(&bin)
        .output()
        .expect("run linked C binary");
    assert!(
        run.status.success(),
        "sanitized C binary failed:\nstderr:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8(run.stdout).expect("utf-8 stdout"),
        "[10, 11, 12]\n[3, 4, 5]\nlen=3\n"
    );
}

#[test]
fn package_c_static_bounded_ref_returns_share_the_exported_pointer_abi() {
    let dir = tempfile::tempdir().expect("create package directory");
    write_units(
        dir.path(),
        &[
            (
                "util.fab",
                r#"
@ public
fn view(ref list<int, size 4> source) static → ref list<int, size 4> {
    return source
}
"#,
            ),
            (
                "main.fab",
                r#"
import from "./util" util as u

main {
    let list<int, size 4> source ← [9]
    ref list<int, size 4> view ← u.view(source)
    print view[0]
}
"#,
            ),
        ],
    );
    let build = build_units(dir.path(), &Config::default().with_target(Target::HirC))
        .expect("package C build");
    let entry = fs::read_to_string(&build.entry_path).expect("read entry unit");
    let util = fs::read_to_string(build.output_dir.join("util.c")).expect("read provider unit");
    assert!(
        entry.contains("faber_list_i64 *f_view(faber_list_i64 *);"),
        "{entry}"
    );
    assert!(entry.contains("l_view = f_view(l_source);"), "{entry}");
    assert!(
        util.contains("faber_list_i64 *f_view(faber_list_i64 *p_source) {\n    return p_source;"),
        "{util}"
    );
}
