//! Exercise the Node build's package analysis and source plan without launching tooling.

#![cfg(feature = "hir-ts")]

use std::path::Path;

use faber_cli::package::{TsProjectFiles, plan_ts_project, use_package_compiler_for_build};
use radix_module::{codegen::Target, driver::Config};

fn plan_reference_case(case: &str) -> TsProjectFiles {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept")
        .join(case);
    let target = Target::HirTypeScript;
    assert!(
        use_package_compiler_for_build(target, &input, false),
        "{case} must use the package build route to carry providers"
    );
    plan_ts_project(&Config::default().with_target(target), &input)
        .unwrap_or_else(|diagnostics| panic!("{case}: {diagnostics:?}"))
}

fn entry_and_provider<'a>(
    plan: &'a TsProjectFiles,
    binding: &str,
    provider: &str,
) -> (&'a str, &'a str) {
    let entry = &plan
        .files
        .iter()
        .find(|file| file.path == plan.entry)
        .expect("entry source emitted")
        .code;
    let import = format!("import * as {binding} from \"./{provider}.js\";");
    assert!(
        entry.lines().any(|line| line == import),
        "missing {import}: {entry}"
    );
    let path = plan.entry.with_file_name(format!("{provider}.ts"));
    let module = &plan
        .files
        .iter()
        .find(|file| file.path == path)
        .unwrap_or_else(|| panic!("{import} has no matching source at {}", path.display()))
        .code;
    (entry, module)
}

#[test]
fn ts_project_fs_and_process_imports_resolve_for_both_read_postures() {
    for case in [
        "async-fs-leget/async-solum-leget.fab",
        "fs-lege-carpe-hauri/solum-lege-generic.fab",
    ] {
        let plan = plan_reference_case(case);
        entry_and_provider(&plan, "charta", "norma-fs");
        entry_and_provider(&plan, "process", "norma-process");
    }
}

#[test]
fn ts_project_math_call_uses_the_exported_provider_binding() {
    let plan = plan_reference_case("norma-python-import/python-norma-import.fab");
    let (entry, math) = entry_and_provider(&plan, "math", "norma-math");
    assert!(entry.contains("display.value(math.PI(),"), "{entry}");
    assert!(
        math.lines().any(|line| {
            line.strip_prefix("export { ")
                .and_then(|exports| exports.strip_suffix(" };"))
                .is_some_and(|exports| exports.split(", ").any(|name| name == "PI"))
        }),
        "provider does not export PI: {math}"
    );
}
