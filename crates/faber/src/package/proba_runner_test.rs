//! JIT-backed proba runner tests (shipped `proba` leaf + package analysis).
//!
//! Proves `faber test` definition: each case runs on the Cranelift JIT, not through Cargo/Rust.

#![cfg(feature = "run")]

use super::test_support::{diagnostic_has_arg, diagnostic_has_id, test_temp_dir};
use super::{
    MANIFEST_LESS_TEST_MESSAGE, TestInputRoute, discover_package, library_resolver_from_config,
    test_input_route,
};
use radix::module::diagnostics::DiagnosticId;
use radix::module::driver::{Config, Session};
use radix::module::locale::LocalePack;
use radix::program::analyze::{
    AnalysisSeams, analyze_package as analyze_package_direct,
    analyze_package_for_tests as analyze_package_for_tests_direct,
};
use radix::program::discovery::PackageSpec;
use radix::program::library::LibraryResolver;

fn seams() -> AnalysisSeams {
    crate::package::faber_analysis_seams()
}

fn analyze_with_faber_seams(
    config: &Config,
    input: &Path,
) -> Result<radix::program::analyze::AnalyzedProgram, Vec<radix::module::diagnostics::Diagnostic>> {
    analyze_package_direct(config, input, &seams())
}

fn analyze_tests_with_faber_seams(
    config: &Config,
    input: &Path,
    filter: Option<&radix::program::test_source_filter::TestSourceFilter>,
) -> Result<radix::program::analyze::AnalyzedProgram, Vec<radix::module::diagnostics::Diagnostic>> {
    analyze_package_for_tests_direct(config, input, filter, &seams())
}

fn load_with_faber_seams(
    spec: &PackageSpec,
    resolver: &LibraryResolver,
    locale_pack: Option<&LocalePack>,
    include_proba: bool,
    filter: Option<&radix::program::test_source_filter::TestSourceFilter>,
) -> Result<Vec<radix::program::PackageFile>, Vec<radix::module::diagnostics::Diagnostic>> {
    let config = locale_pack
        .cloned()
        .map(|pack| Config::default().with_resolved_locale_pack(pack))
        .unwrap_or_default();
    radix::program::analyze::load_package_with_config(
        spec,
        resolver,
        &config,
        include_proba,
        filter,
        &seams(),
    )
}
use super::{CaseDeviceSession, JitCaseExecutor, run_test_case};
use proba::{CaseOutcome, CaseRunOptions, ProbaReport, TestCase, TestSelection, run_proba_cases};
use std::fs;
use std::path::{Path, PathBuf};

/// Run `cases` (all from one module) on the JIT against validated MIR whose functions are named
/// by `function_for`, one forked process per case.
fn run_cases_on_jit(
    validated: &radix::module::mir::ValidatedMir<'_>,
    unit_path: &Path,
    cases: &[TestCase],
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    function_for: impl Fn(&TestCase) -> Option<radix::module::mir::MirFunctionId>,
) -> ProbaReport {
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .expect("validated MIR carries its interner");
    let mut executor = JitCaseExecutor::new(function_for, |function| {
        run_test_case(validated, interner, function, &CaseDeviceSession::Absent)
    });
    run_proba_cases(
        unit_path,
        cases,
        &CaseRunOptions {
            selection,
            harness_filter,
            exact,
            include_ignored,
            default_timeout_secs,
        },
        &mut executor,
    )
}

/// Run a linked package's cases, resolving each through the linker's function map.
fn run_proba_on_validated_with_function_ids(
    validated: &radix::module::mir::ValidatedMir<'_>,
    module_path: &Path,
    cases: &[TestCase],
    function_ids: &radix::program::mir::TestFunctionIds,
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
) -> ProbaReport {
    run_cases_on_jit(
        validated,
        module_path,
        cases,
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        |case| {
            function_ids
                .get(&(module_path.to_path_buf(), case.def_id))
                .copied()
        },
    )
}

/// Lower an analyzed module and run its cases; single-module MIR keeps original source IDs.
fn run_proba_on_analyzed(
    unit: &mut radix::module::AnalyzedModule,
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
) -> Result<ProbaReport, String> {
    let cases = proba::inventory_cases(&unit.hir, &unit.interner);
    radix::module::mir::prepare_mir_lowering_interner(&mut unit.interner);
    let lowered = radix::module::mir::lower_analyzed_unit(
        unit.application_view(),
        radix::module::mir::MirLoweringOptions::default(),
    )
    .map_err(|errors| {
        errors
            .into_iter()
            .map(|error| error.message)
            .collect::<Vec<_>>()
            .join("; ")
    })?;
    let program = lowered.validated.program();
    Ok(run_cases_on_jit(
        &lowered.validated,
        Path::new(""),
        &cases,
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        |case| {
            program
                .functions
                .iter()
                .find(|function| function.source == Some(case.def_id))
                .map(|function| function.id)
        },
    ))
}

/// Analyze `source` under `session` and run its cases; analysis and lowering failures are `Err`.
fn run_proba_source(
    session: &Session,
    name: &str,
    source: &str,
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
) -> Result<ProbaReport, String> {
    let mut unit = radix::program::analyze_prepared_program_name(session, name, source).map_err(
        |diagnostics| {
            diagnostics
                .iter()
                .map(|diagnostic| {
                    format!(
                        "{:?} {:?} {:?}",
                        diagnostic.code,
                        diagnostic.issue(),
                        diagnostic.args
                    )
                })
                .collect::<Vec<_>>()
                .join("; ")
        },
    )?;
    let mut report = run_proba_on_analyzed(
        &mut unit,
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
    )?;
    for row in &mut report.results {
        row.unit_path = PathBuf::from(name);
    }
    Ok(report)
}

/// The product-default English code pack (en = authority). The loader-level
/// and runner-level tests below call `load_package_with_config` /
/// `run_proba_source` directly, so they must pass the same default pack the
/// `compile_package*`/`analyze_package` routes apply — not the pack-less
/// (registry-direct) lexing `None` / `Config::default()` would select.
fn english_pack() -> LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(path).expect("load English locale pack")
}

fn english_session() -> Session {
    Session::new(Config::default().with_locale_pack(english_pack()))
}

fn write_minimal_lib_package(dir: &Path) {
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "runner_proba_fixture"
version = "0.1.0"
edition = "balbus"

[library]
provider = "runner_proba_fixture"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/lib.fab"),
        r"fn identity(signed n) → signed {
    return n
}
",
    )
    .expect("lib.fab");
}

#[test]
fn runner_pass_fail_skip_on_inline_fixture() {
    let dir = test_temp_dir("runner-pfs");
    let path = dir.join("cases.fab");
    fs::write(
        &path,
        r#"
test "pass" {
    assert 1 ≡ 1
}
test "fail" {
    assert 1 ≡ 2
}
test "skip" skip "later" {
    assert 0 ≡ 1
}
"#,
    )
    .expect("write");
    let source = fs::read_to_string(&path).expect("read");
    let report = run_proba_source(
        &english_session(),
        path.to_str().unwrap(),
        &source,
        &TestSelection::default(),
        None,
        false,
        false,
        None,
    )
    .expect("run");
    assert_eq!(report.passed(), 1);
    assert_eq!(report.failed(), 1);
    assert_eq!(report.skipped(), 1);
    assert!(!report.success());
    let fail = report
        .results
        .iter()
        .find(|r| r.name == "fail")
        .expect("fail case");
    assert!(matches!(fail.outcome, CaseOutcome::Failed { .. }));
}

#[test]
fn analyze_package_for_tests_includes_test_files_but_build_excludes() {
    let dir = test_temp_dir("runner-include");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/math.proba"),
        r#"
test "math ok" {
    assert 2 ≡ 2
}
"#,
    )
    .expect("proba");

    let config = Config::default();
    let for_tests =
        analyze_tests_with_faber_seams(&config, dir.path(), None).expect("analyze tests");
    assert!(
        for_tests
            .nodes
            .values()
            .any(|u| u.path.extension().and_then(|e| e.to_str()) == Some("proba")),
        "test analysis must include .proba units"
    );

    let production = analyze_with_faber_seams(&config, dir.path()).expect("analyze production");
    assert!(
        production
            .nodes
            .values()
            .all(|u| u.path.extension().and_then(|e| e.to_str()) != Some("proba")),
        "production analysis must exclude .proba"
    );

    // load_package path (build) also omits .proba — pass the product-default
    // en pack explicitly (a `None` pack would select registry-direct lexing).
    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&config);
    let files =
        load_with_faber_seams(&spec, &resolver, Some(&english_pack()), false, None).expect("load");
    assert!(
        files
            .iter()
            .all(|f| f.path.extension().and_then(|e| e.to_str()) != Some("proba"))
    );
    let test_files = load_with_faber_seams(&spec, &resolver, Some(&english_pack()), true, None)
        .expect("load tests");
    assert!(
        test_files
            .iter()
            .any(|f| f.path.extension().and_then(|e| e.to_str()) == Some("proba"))
    );
}

#[test]
fn analyze_package_for_tests_named_test_file_does_not_load_sibling() {
    let dir = test_temp_dir("named-proba-filter");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/cache.proba"),
        r#"
test "cache" {
    assert 1 ≡ 1
}
"#,
    )
    .expect("cache.proba");
    fs::write(
        dir.join("src/decode.proba"),
        r#"
test "decode" {
    assert 1 ≡ 1
}
"#,
    )
    .expect("decode.proba");

    let package =
        analyze_tests_with_faber_seams(&Config::default(), &dir.join("src/cache.proba"), None)
            .expect("analyze named .proba");
    let proba_names: Vec<_> = package
        .nodes
        .values()
        .filter_map(|unit| {
            (unit.path.extension().and_then(|ext| ext.to_str()) == Some("proba"))
                .then(|| unit.path.file_name()?.to_str().map(str::to_owned))
                .flatten()
        })
        .collect();
    assert_eq!(
        proba_names,
        vec!["cache.proba".to_owned()],
        "named .proba must not pull sibling test sources: {proba_names:?}"
    );
}

#[test]
fn package_inline_test_file_runs_on_runner_after_analyze() {
    let dir = test_temp_dir("runner-pkg-inline");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/lib.fab"),
        r#"
fn identity(signed n) → signed {
    return n
}

test "identity holds" {
    assert identity(4) ≡ 4
}
"#,
    )
    .expect("lib with proba");

    let mut package =
        analyze_tests_with_faber_seams(&Config::default(), dir.path(), None).expect("analyze");
    assert!(
        package.diagnostics.iter().all(|d| !d.is_error()),
        "{:?}",
        package.diagnostics
    );

    let mut any = false;
    for unit in package.nodes.values_mut() {
        let report = run_proba_on_analyzed(
            &mut unit.analysis,
            &TestSelection::default(),
            None,
            false,
            false,
            None,
        )
        .expect("run unit");
        if !report.results.is_empty() {
            any = true;
            assert!(report.success(), "{report:?}");
            assert_eq!(report.passed(), 1);
        }
    }
    assert!(any, "expected at least one proba case in package");
}

#[test]
fn entryless_package_test_files_link_once_and_run_with_original_ids() {
    let dir = test_temp_dir("runner-linked-roots");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/lib.fab"),
        r"@ public
fn double(signed n) → signed {
    return n + n
}
",
    )
    .expect("lib.fab");
    fs::write(
        dir.join("src/first.proba"),
        r#"import from "./lib" lib

test "double" {
    assert lib.double(3) ≡ 6
}
"#,
    )
    .expect("first.proba");
    fs::write(
        dir.join("src/second.proba"),
        r#"test "literal" {
    assert 2 ≡ 2
}
"#,
    )
    .expect("second.proba");

    let package = analyze_tests_with_faber_seams(&Config::default(), dir.path(), None)
        .expect("analyze entryless package tests");
    let mut functions = Vec::new();
    let mut test_units = Vec::new();
    for unit in package.nodes.values() {
        let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
        if cases.is_empty() {
            continue;
        }
        functions.extend(cases.iter().map(|case| (unit.path.clone(), case.def_id)));
        test_units.push((unit.path.clone(), cases));
    }
    let scope = radix::program::mir::TestPackageScope::for_program(&package, functions);
    let report = crate::package::mir::with_linked_test_package_mir(
        package,
        &scope,
        &Config::default(),
        |validated, function_ids| {
            let mut report = proba::ProbaReport::default();
            for (path, cases) in &test_units {
                report.results.extend(
                    run_proba_on_validated_with_function_ids(
                        validated,
                        path,
                        cases,
                        function_ids,
                        &TestSelection::default(),
                        None,
                        false,
                        false,
                        None,
                    )
                    .results,
                );
            }
            report
        },
    )
    .expect("link entryless package test roots");
    assert_eq!(report.passed(), 2, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
}

#[test]
fn name_and_suite_selection_on_runner() {
    let source = r#"
probandum "suite_a" {
    proba "alpha" { adfirma 1 ≡ 1 }
}
probandum "suite_b" {
    proba "beta" { adfirma 1 ≡ 1 }
}
"#;
    let by_name = run_proba_source(
        &Session::new(Config::default().with_latin_locale()),
        "sel.fab",
        source,
        &TestSelection {
            name: Some("beta".to_owned()),
            suite: None,
            tag: None,
        },
        None,
        false,
        false,
        None,
    )
    .expect("run");
    assert_eq!(by_name.results.len(), 1);
    assert_eq!(by_name.results[0].name, "beta");

    let by_suite = run_proba_source(
        &Session::new(Config::default().with_latin_locale()),
        "sel.fab",
        source,
        &TestSelection {
            name: None,
            suite: Some("suite_a".to_owned()),
            tag: None,
        },
        None,
        false,
        false,
        None,
    )
    .expect("run");
    assert_eq!(by_suite.results.len(), 1);
    assert_eq!(by_suite.results[0].name, "alpha");
}

/// Mirrors [`write_minimal_lib_package`] and adds the Triga-shaped
/// `[reader] locale = "en"` manifest section so the rdx-s05-1 regressions also
/// prove manifest reader-locale selection on the package-test route.
fn write_reader_locale_lib_package(dir: &Path) {
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "runner_locale_fixture"
version = "0.1.0"
edition = "balbus"

[library]
provider = "runner_locale_fixture"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[reader]
locale = "en"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/lib.fab"),
        r"fn identity(signed n) → signed {
    return n
}
",
    )
    .expect("lib.fab");
}

/// Serializes the rdx-s05-1 chdir regressions: ambient CWD is process-global,
/// so parallel tests cannot each chdir to their own temp package.
static CWD_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

fn with_package_cwd(dir: &Path, f: impl FnOnce()) {
    let guard = CWD_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let original_cwd = std::env::current_dir().expect("current dir");
    std::env::set_current_dir(dir).expect("chdir");
    f();
    std::env::set_current_dir(original_cwd).expect("restore current dir");
    drop(guard);
}

/// rdx-s05-1 regression: `faber test .` from a package root must resolve the
/// manifest-backed package. A raw `.` is what `TestArgs` defaults to and what
/// `cmd_test` now routes through the faber absolutization seam before package
/// analysis; previously the lexical `normalize_path` collapsed `.` to an
/// empty path and discovery reported `cannot read '.'`. The English probe is
/// parsed only because the manifest `[reader] locale` selects the en pack.
#[test]
fn dot_input_from_package_root_analyzes_and_runs_colocated_test_files() {
    let dir = test_temp_dir("runner-dot-pkg");
    write_reader_locale_lib_package(dir.path());
    fs::write(
        dir.join("src/math.proba"),
        r#"
test "math ok" {
    assert 8 ≡ 8
}
"#,
    )
    .expect("math.proba");

    let mut dot_input = PathBuf::new();
    with_package_cwd(dir.path(), || {
        dot_input = crate::package::absolutize_path(Path::new("."));
    });

    assert!(
        dot_input.is_absolute(),
        "`.` must absolutize to the package root, got {}",
        dot_input.display()
    );
    let mut package = analyze_tests_with_faber_seams(&Config::default(), &dot_input, None)
        .expect("analyze `faber test .` package");
    assert!(
        package.spec.manifest_backed,
        "`.` must resolve the manifest-backed package"
    );
    assert!(
        package.diagnostics.iter().all(|d| !d.is_error()),
        "{:?}",
        package.diagnostics
    );

    let mut passed = 0;
    for unit in package.nodes.values_mut() {
        if proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner).is_empty() {
            continue;
        }
        let report = run_proba_on_analyzed(
            &mut unit.analysis,
            &TestSelection::default(),
            None,
            false,
            false,
            None,
        )
        .expect("run unit");
        passed += report.passed();
    }
    assert!(
        passed >= 1,
        "co-located proba cases must run from the package-root `.` input"
    );
}

/// rdx-s05-1 regression: `faber test triga` from a workspace parent and the
/// absolute package path must enter the same manifest-backed package. The two
/// spellings differ only before the shared faber absolutization seam.
#[test]
fn relative_and_absolute_package_paths_resolve_the_same_test_package() {
    let dir = test_temp_dir("runner-relabs-pkg");
    write_reader_locale_lib_package(dir.path());
    fs::write(
        dir.join("src/core.proba"),
        r#"
test "core ok" {
    assert 1 ≡ 1
}
"#,
    )
    .expect("core.proba");

    let package_name = dir
        .path()
        .file_name()
        .expect("temp package name")
        .to_owned();
    let parent = dir.path().parent().expect("temp parent").to_path_buf();

    let mut relative = PathBuf::new();
    let mut absolute = PathBuf::new();
    with_package_cwd(&parent, || {
        relative = crate::package::absolutize_path(Path::new(&package_name));
        absolute = crate::package::absolutize_path(dir.path());
    });

    assert!(
        super::test_support::paths_equivalent(&relative, &absolute),
        "both spellings must absolutize to the same directory: {} vs {}",
        relative.display(),
        absolute.display()
    );

    let pkg_relative = analyze_tests_with_faber_seams(&Config::default(), &relative, None)
        .expect("relative package path must analyze");
    let pkg_absolute = analyze_tests_with_faber_seams(&Config::default(), &absolute, None)
        .expect("absolute package path must analyze");
    for pkg in [&pkg_relative, &pkg_absolute] {
        assert!(pkg.spec.manifest_backed, "package must be manifest-backed");
    }
    assert!(
        super::test_support::paths_equivalent(
            &pkg_relative.spec.package_root,
            &pkg_absolute.spec.package_root,
        ),
        "relative and absolute inputs must land on the same package root"
    );
    let unit_names = |pkg: &radix::program::analyze::AnalyzedProgram| {
        let mut names = pkg
            .nodes
            .values()
            .map(|u| u.path.file_name().unwrap_or_default().to_os_string())
            .collect::<Vec<_>>();
        names.sort();
        names
    };
    assert_eq!(unit_names(&pkg_relative), unit_names(&pkg_absolute));
}

fn write_in_package_import_fixture(dir: &Path) -> PathBuf {
    write_minimal_lib_package(dir);
    fs::write(
        dir.join("src/mathesis.fab"),
        r"@ public
fn PI() → float {
    return 3.14159
}
",
    )
    .expect("mathesis.fab");
    let proba = dir.join("src/mathesis.proba");
    fs::write(
        &proba,
        r#"import from "./mathesis" mathesis

test "PI is positive" {
    assert mathesis.PI() ≻ 0.0
}
"#,
    )
    .expect("mathesis.proba");
    proba
}

fn linked_package_report(package: radix::program::analyze::AnalyzedProgram) -> proba::ProbaReport {
    let mut functions = Vec::new();
    let mut test_units = Vec::new();
    for unit in package.nodes.values() {
        let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
        if cases.is_empty() {
            continue;
        }
        functions.extend(cases.iter().map(|case| (unit.path.clone(), case.def_id)));
        test_units.push((unit.path.clone(), cases));
    }
    let scope = radix::program::mir::TestPackageScope::for_program(&package, functions);
    crate::package::mir::with_linked_test_package_mir(
        package,
        &scope,
        &Config::default(),
        |validated, function_ids| {
            let mut report = proba::ProbaReport::default();
            for (path, cases) in &test_units {
                report.results.extend(
                    run_proba_on_validated_with_function_ids(
                        validated,
                        path,
                        cases,
                        function_ids,
                        &TestSelection::default(),
                        None,
                        false,
                        false,
                        None,
                    )
                    .results,
                );
            }
            report
        },
    )
    .expect("link package test roots")
}

#[test]
fn test_route_sends_in_package_source_file_through_package_analysis() {
    let dir = test_temp_dir("route-pkg-file");
    let proba = write_in_package_import_fixture(dir.path());
    assert_eq!(
        test_input_route(&proba, false),
        TestInputRoute::Package,
        "a .proba under faber.toml must use package analysis"
    );
    assert_eq!(
        test_input_route(&dir.join("src/mathesis.fab"), false),
        TestInputRoute::Package,
        "a .fab under faber.toml must use package analysis"
    );
    assert_eq!(
        test_input_route(dir.path(), false),
        TestInputRoute::Package,
        "the package root itself stays on the package route"
    );
}

#[test]
fn test_route_no_package_keeps_bare_single_file_route() {
    let dir = test_temp_dir("route-no-pkg");
    let proba = write_in_package_import_fixture(dir.path());
    assert_eq!(
        test_input_route(&proba, true),
        TestInputRoute::SingleFile,
        "--no-package must preserve the bare single-file route"
    );
}

#[test]
fn test_route_standalone_file_uses_package_analysis_and_keeps_no_package_bare() {
    let dir = test_temp_dir("route-standalone-file");
    let proba = dir.join("alone.proba");
    fs::write(&proba, r#"test "ok" { assert 1 ≡ 1 }"#).expect("write");
    let fab = dir.join("alone.fab");
    fs::write(
        &fab,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn n() → signed { return 1 }\n\n+++ faber test\ntest \"ok\" { assert n() ≡ 1 }\n",
    )
    .expect("write");
    assert_eq!(
        test_input_route(&proba, false),
        TestInputRoute::Package,
        "a standalone .proba must resolve imports through package analysis"
    );
    assert_eq!(test_input_route(&fab, false), TestInputRoute::Package);
    assert_eq!(test_input_route(&proba, true), TestInputRoute::SingleFile);
    assert_eq!(test_input_route(&fab, true), TestInputRoute::SingleFile);
}

/// Write a two-hop local import chain beside a standalone entry: `helper.fab`
/// re-exports `inner.fab`'s value so a test proves transitive imports load.
fn write_standalone_import_chain(dir: &Path) {
    fs::write(
        dir.join("inner.fab"),
        "@ public\nfn seven() → signed {\n    return 7\n}\n",
    )
    .expect("inner.fab");
    fs::write(
        dir.join("helper.fab"),
        "import from \"./inner\" inner\n\n@ public\nfn seven() → signed {\n    return inner.seven()\n}\n",
    )
    .expect("helper.fab");
}

#[cfg(unix)]
fn write_unrelated_broken_symlink(dir: &Path) {
    fs::create_dir_all(dir.join("unrelated")).expect("unrelated dir");
    std::os::unix::fs::symlink(
        dir.join("unrelated/missing-target"),
        dir.join("unrelated/broken"),
    )
    .expect("broken symlink");
}

fn standalone_report(input: &Path) -> proba::ProbaReport {
    let package = crate::package::analyze_package_for_tests(&Config::default(), input, None)
        .unwrap_or_else(|diagnostics| {
            panic!(
                "standalone analysis failed for {}: {diagnostics:?}",
                input.display()
            )
        });
    assert!(
        package.diagnostics.iter().all(|d| !d.is_error()),
        "{:?}",
        package.diagnostics
    );
    linked_package_report(package)
}

#[cfg(unix)]
#[test]
fn standalone_test_source_ignores_unrelated_broken_symlink_and_runs_imported_tests() {
    let dir = test_temp_dir("standalone-proba-symlink");
    write_standalone_import_chain(dir.path());
    write_unrelated_broken_symlink(dir.path());
    let input = dir.path().join("hello.proba");
    fs::write(
        &input,
        r#"import from "./helper" helper

test "standalone proba imports transitively" {
    assert helper.seven() ≡ 7
}
"#,
    )
    .expect("hello.proba");

    let report = standalone_report(&input);
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
}

/// Restore a path's permissions when dropped so temporary-directory cleanup can proceed.
#[cfg(unix)]
struct RestorePermissions {
    path: PathBuf,
    permissions: fs::Permissions,
}

#[cfg(unix)]
impl Drop for RestorePermissions {
    fn drop(&mut self) {
        let _ = fs::set_permissions(&self.path, self.permissions.clone());
    }
}

/// Deny read on `path` only when the process actually loses access; otherwise return `None`.
#[cfg(unix)]
fn deny_read(path: &Path, is_directory: bool) -> Option<RestorePermissions> {
    use std::os::unix::fs::PermissionsExt;
    let original = fs::metadata(path).ok()?.permissions();
    let mut denied = original.clone();
    denied.set_mode(0o000);
    fs::set_permissions(path, denied).ok()?;
    let observed = if is_directory {
        fs::read_dir(path).is_err()
    } else {
        fs::read_to_string(path).is_err()
    };
    if !observed {
        let _ = fs::set_permissions(path, original);
        return None;
    }
    Some(RestorePermissions {
        path: path.to_path_buf(),
        permissions: original,
    })
}

#[cfg(unix)]
#[test]
fn standalone_test_reports_unreadable_imported_module() {
    let dir = test_temp_dir("standalone-unreadable-import");
    let secret = dir.path().join("secret.fab");
    fs::write(&secret, "@ public\nfn seven() → signed { return 7 }\n").expect("secret.fab");
    let Some(guard) = deny_read(&secret, false) else {
        eprintln!("skipping: this process can still read a 0o000 file");
        return;
    };
    let input = dir.path().join("hello.fab");
    fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
import from "./secret" secret

+++ faber test
test "unreadable import must error" {
    assert secret.seven() ≡ 7
}
"#,
    )
    .expect("hello.fab");

    let diagnostics =
        match crate::package::analyze_package_for_tests(&Config::default(), &input, None) {
            Ok(package) => package.diagnostics,
            Err(diagnostics) => diagnostics,
        };
    assert!(
        diagnostics.iter().any(|d| d.is_error()),
        "an unreadable imported module must be reported: {diagnostics:?}"
    );
    drop(guard);
}

#[test]
fn standalone_test_reports_missing_imported_module() {
    let dir = test_temp_dir("standalone-missing-import");
    let input = dir.path().join("hello.fab");
    fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
import from "./missing" missing

+++ faber test
test "missing import must error" {
    assert missing.seven() ≡ 7
}
"#,
    )
    .expect("hello.fab");

    let diagnostics =
        match crate::package::analyze_package_for_tests(&Config::default(), &input, None) {
            Ok(package) => package.diagnostics,
            Err(diagnostics) => diagnostics,
        };
    assert!(
        diagnostics.iter().any(|d| d.is_error()),
        "a missing imported module must be reported: {diagnostics:?}"
    );
}

/// Write a standalone `.fab` whose `+++ faber` section contains a lexer-level
/// malformed token so entry-side source errors surface before any test runs.
fn write_erroneous_faber_section(path: &Path) {
    fs::write(
        path,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn broken() → signed {\n    return $\n}\n\n+++ faber test\ntest \"never runs\" {\n    assert 1 ≡ 1\n}\n",
    )
    .expect("erroneous .fab");
}

fn standalone_diagnostics(input: &Path) -> Vec<radix::module::diagnostics::Diagnostic> {
    match crate::package::analyze_package_for_tests(&Config::default(), input, None) {
        Ok(package) => package.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

#[test]
fn standalone_test_reports_erroneous_entry_source() {
    let dir = test_temp_dir("standalone-erroneous-entry");
    let input = dir.path().join("broken.fab");
    write_erroneous_faber_section(&input);

    let diagnostics = standalone_diagnostics(&input);
    assert!(
        diagnostics.iter().any(|d| d.is_error()),
        "an erroneous standalone entry must be reported: {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|d| diagnostic_has_id(d, DiagnosticId::UnexpectedCharacter)
                && diagnostic_has_arg(d, "char", "'$'")),
        "the malformed token must be the reported error: {diagnostics:?}"
    );
}

#[test]
fn standalone_test_reports_erroneous_imported_module() {
    let dir = test_temp_dir("standalone-erroneous-import");
    write_erroneous_faber_section(&dir.path().join("broken.fab"));
    let input = dir.path().join("hello.proba");
    fs::write(
        &input,
        r#"import from "./broken" broken

test "never runs" {
    assert broken.one() ≡ 1
}
"#,
    )
    .expect("hello.proba");

    let diagnostics = standalone_diagnostics(&input);
    assert!(
        diagnostics.iter().any(|d| d.is_error()),
        "an erroneous imported module must be reported: {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|d| diagnostic_has_id(d, DiagnosticId::UnexpectedCharacter)
                && diagnostic_has_arg(d, "char", "'$'")),
        "the imported module's malformed token must be the reported error: {diagnostics:?}"
    );
}

#[test]
fn explicit_manifest_backed_fab_keeps_package_wide_test_discovery() {
    let dir = test_temp_dir("standalone-manifest-fab");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/math.proba"),
        "test \"sibling suite\" {\n    assert 2 ≡ 2\n}\n",
    )
    .expect("math.proba");
    let input = dir.join("src/main.fab");
    fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn value() → signed {
    return 1
}

+++ faber test
test "explicit manifest-backed entry" {
    assert value() ≡ 1
}
"#,
    )
    .expect("main.fab");

    let package = crate::package::analyze_package_for_tests(&Config::default(), &input, None)
        .expect("analyze explicit manifest-backed file");
    let mut names: Vec<_> = package
        .nodes
        .values()
        .filter_map(|unit| unit.path.file_name()?.to_str().map(str::to_owned))
        .collect();
    names.sort();
    assert!(
        names.iter().any(|name| name == "math.proba"),
        "manifest-backed explicit file must keep package-wide discovery: {names:?}"
    );
    assert!(
        names.iter().any(|name| name == "main.fab"),
        "explicit file must remain seeded: {names:?}"
    );
}

#[test]
fn test_route_manifest_less_directory_is_guiding_diagnostic() {
    let dir = test_temp_dir("route-no-toml");
    fs::write(dir.join("src.fab"), "fn n() → signed { return 1 }\n").expect("src");
    assert_eq!(
        test_input_route(dir.path(), false),
        TestInputRoute::ManifestLessDirectory
    );
    assert_eq!(
        MANIFEST_LESS_TEST_MESSAGE,
        "no faber.toml found; testing a library requires a package root"
    );
}

#[test]
fn single_test_file_under_package_root_analyzes_and_links_local_import() {
    let dir = test_temp_dir("route-file-link");
    let proba = write_in_package_import_fixture(dir.path());

    assert_eq!(test_input_route(&proba, false), TestInputRoute::Package);

    let package = analyze_tests_with_faber_seams(&Config::default(), &proba, None)
        .expect("analyze single .proba through package discovery");
    assert!(
        package.spec.manifest_backed,
        "file input must resolve the enclosing package"
    );
    assert!(
        package.diagnostics.iter().all(|d| !d.is_error()),
        "{:?}",
        package.diagnostics
    );

    let report = linked_package_report(package);
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
    for result in &report.results {
        let message = match &result.outcome {
            CaseOutcome::Failed { message } => message.as_str(),
            _ => continue,
        };
        assert!(
            !message.contains("provider package:"),
            "in-package import must not stay a provider identity: {message}"
        );
    }
}

#[test]
fn no_package_single_file_route_cannot_resolve_in_package_import() {
    let dir = test_temp_dir("route-bare-import");
    let proba = write_in_package_import_fixture(dir.path());
    assert_eq!(test_input_route(&proba, true), TestInputRoute::SingleFile);

    let source = fs::read_to_string(&proba).expect("read");
    let result = run_proba_source(
        &english_session(),
        proba.to_str().unwrap(),
        &source,
        &TestSelection::default(),
        None,
        false,
        false,
        None,
    );
    if let Ok(report) = result {
        assert!(
            !report.success(),
            "bare --no-package route must not resolve in-package imports: {report:?}"
        );
    } else {
        // Frontend/MIR error on the import is also the bare-route failure.
    }
}

/// One `@ kernel` function called from a `.proba` case, run through the linked package route:
/// on a CPU device session per case, or with no session at all.
fn run_kernel_test_package(cpu_session: bool) -> proba::ProbaReport {
    let dir = test_temp_dir("runner-kernel-proba");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/k.fab"),
        r"@ kernel
@ public
fn bump(f32 x) → f32 {
    return x + 1.0
}
",
    )
    .expect("k.fab");
    fs::write(
        dir.join("src/k.proba"),
        r#"import from "./k" k

test "cpu" {
    assert k.bump(1.0) ≡ (2.0 ∷ f32)
}
"#,
    )
    .expect("k.proba");

    let config = Config::default();
    let package =
        analyze_tests_with_faber_seams(&config, dir.path(), None).expect("analyze kernel package");
    let mut functions = Vec::new();
    let mut test_units = Vec::new();
    for unit in package.nodes.values() {
        let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
        if cases.is_empty() {
            continue;
        }
        functions.extend(cases.iter().map(|case| (unit.path.clone(), case.def_id)));
        test_units.push((unit.path.clone(), cases));
    }
    let scope = radix::program::mir::TestPackageScope::for_program(&package, functions);
    radix::program::mir::with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::package::mir::faber_mir_seams(),
        |lowered, function_ids| {
            let validated = &lowered.validated;
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("validated MIR carries its interner");
            assert!(!cpu_session, "CPU device sessions require device-runtime");
            let session = CaseDeviceSession::Absent;
            let mut report = proba::ProbaReport::default();
            for (path, cases) in &test_units {
                let mut executor = JitCaseExecutor::new(
                    |case| function_ids.get(&(path.clone(), case.def_id)).copied(),
                    |function| run_test_case(validated, interner, function, &session),
                );
                report.results.extend(
                    run_proba_cases(
                        path,
                        cases,
                        &CaseRunOptions {
                            selection: &TestSelection::default(),
                            harness_filter: None,
                            exact: false,
                            include_ignored: false,
                            default_timeout_secs: None,
                        },
                        &mut executor,
                    )
                    .results,
                );
            }
            report
        },
    )
    .expect("link kernel package test roots")
}

#[test]
fn test_case_calling_a_kernel_is_refused_without_a_device_session() {
    let report = run_kernel_test_package(false);
    assert_eq!(report.results.len(), 1, "{report:?}");
    assert!(
        matches!(report.results[0].outcome, CaseOutcome::Blocked { .. }),
        "a device-form kernel with no session is refused by name: {report:?}"
    );
    assert_eq!(report.passed(), 0, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
}

#[test]
fn named_fab_under_manifest_scopes_to_own_test_section_and_resolves_package_providers() {
    let dir = test_temp_dir("named-fab-single-scope");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/helper.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn seven() → signed { return 7 }
+++ faber test
test "helper test must not load" {
    assert 1 ≡ 2
}
"#,
    )
    .expect("helper.fab");
    fs::write(
        dir.join("src/target.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "minimal_proba_lib:helper" helper
@ public
fn value() → signed { return helper.seven() }
+++ faber test
test "target self-provider import" {
    assert value() ≡ 7
}
"#,
    )
    .expect("target.fab");
    fs::write(
        dir.join("src/broken_sibling.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber test\ntest \"broken\" { assert undefined_name ≡ 1 }\n",
    )
    .expect("broken_sibling.fab");

    let target = dir.join("src/target.fab");
    let spec = discover_package(&target).expect("discover");
    assert!(spec.manifest_backed);
    let package = radix::program::analyze::analyze_package_for_tests_with_scope(
        &Config::default(),
        &target,
        None,
        radix::program::analyze::TestDiscoveryScope::SingleFile,
        &crate::package::faber_analysis_seams(),
    )
    .expect("single-file scoped analysis resolves provider and ignores broken sibling");
    let node_names: Vec<_> = package
        .nodes
        .values()
        .filter_map(|u| u.path.file_name()?.to_str().map(str::to_owned))
        .collect();
    assert!(
        node_names.iter().any(|n| n == "target.fab::test"),
        "{node_names:?}"
    );
    assert!(
        !node_names.iter().any(|n| n == "helper.fab::test"),
        "{node_names:?}"
    );
    assert!(
        !node_names.iter().any(|n| n == "broken_sibling.fab::test"),
        "{node_names:?}"
    );
    let report = linked_package_report(package);
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
}
