use crate::device_cli::clif_device::{CaseDeviceSession, run_test_case};
use crate::package::{JitCaseExecutor, faber_analysis_seams};
use proba::{CaseRunOptions, ProbaReport, TestSelection, run_proba_cases};
use radix::module::driver::Config;
use radix::program::analyze::analyze_package_for_tests;
use std::fs;
use std::num::NonZeroU32;
use std::path::Path;

fn write_minimal_lib_package(root: &Path) {
    fs::create_dir_all(root.join("src")).expect("create src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"runner_proba_fixture\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"runner_proba_fixture\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"faber\"]\n",
    )
    .expect("write manifest");
}

#[test]
fn test_case_calling_a_kernel_runs_on_the_cpu_device_session() {
    let dir = tempfile::Builder::new()
        .prefix("faber-runner-kernel-proba-")
        .tempdir()
        .expect("temp dir");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.path().join("src/k.fab"),
        "@ kernel\n@ public\nfn bump(f32 x) → f32 {\n    return x + 1.0\n}\n",
    )
    .expect("k.fab");
    fs::write(
        dir.path().join("src/k.proba"),
        "import from \"./k\" k\n\ntest \"cpu\" {\n    assert k.bump(1.0) ≡ (2.0 ∷ f32)\n}\n",
    )
    .expect("k.proba");

    let config = Config::default();
    let package = analyze_package_for_tests(&config, dir.path(), None, &faber_analysis_seams())
        .expect("analyze kernel package");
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
    let report = super::with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        |lowered, function_ids| {
            let validated = &lowered.validated;
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("validated MIR carries its interner");
            let session = CaseDeviceSession::Cpu {
                input: dir.path(),
                lowered,
                workers: None,
                deterministic_kernels: false,
                providers_none: false,
                partitions: NonZeroU32::MIN,
            };
            let mut report = ProbaReport::default();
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
    .expect("link and run kernel test package");
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
    assert_eq!(report.blocked(), 0, "{report:?}");
}
