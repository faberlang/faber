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
fn deprecated_io_rewrite_ts_project_emits_the_analyzed_console_provider() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("main.fab");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"compat-console\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    ).unwrap();
    std::fs::write(
        &input,
        concat!(
            "main {\n",
            "    let string __faber_compat_console_0 ← \"local\"\n",
            "    let _ line ← read line\n",
            "    print __faber_compat_console_0, line\n",
            "    warn \"err\"\n",
            "}\n",
        ),
    )
    .unwrap();
    let config = Config::default().with_target(Target::HirTypeScript);
    let plan =
        plan_ts_project(&config, &input).unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
    let (entry, console) = entry_and_provider(&plan, "__faber_compat_console_1", "norma-console");
    for use_site in [
        "__faber_compat_console_1.read_line()",
        "__faber_compat_console_1.out.sink(",
        "__faber_compat_console_1.err.sink(",
        "if (!r.ok)",
        "throw __faberRaise(t, __faberAbortClass(t), false);",
    ] {
        assert!(entry.contains(use_site), "missing {use_site}: {entry}");
    }
    for declaration in [
        "function read_line(",
        "class ConsoleOut",
        "class ConsoleErr",
        "consolum:dic",
        "consolum:mone",
    ] {
        assert!(
            console.contains(declaration),
            "missing {declaration}: {console}"
        );
    }
    let fault = plan
        .files
        .iter()
        .find(|file| file.path.ends_with("norma-fault.ts"))
        .unwrap();
    assert!(console.contains("import * as fault from \"./norma-fault.js\";"));
    assert!(console.contains("fault.io_fault_from(p_raw)"));
    assert!(fault.code.contains("function io_fault_from("));
    assert!(console.contains("const out: ConsoleOut = Object.assign(new ConsoleOut()"));
    assert!(console.contains("const err: ConsoleErr = Object.assign(new ConsoleErr()"));
    // TS erases the nominal Sink conformance; both implementations expose a
    // result-valued method and keep the fault dependency of the real provider.
    assert_eq!(
        console
            .matches("sink(p_item: string): result.Result<void, fault.IoFault>")
            .count(),
        2
    );
}

#[test]
fn ts_project_json_call_uses_the_exported_provider_binding() {
    let plan = plan_reference_case("../type/json/json.fab");
    let (entry, json) = entry_and_provider(&plan, "json_", "norma-json");
    assert!(entry.contains("json.stringifyBigInt("), "{entry}");
    assert!(
        json.lines().any(|line| {
            line.strip_prefix("export { ")
                .and_then(|exports| exports.strip_suffix(" };"))
                .is_some_and(|exports| exports.split(", ").any(|name| name == "stringify"))
        }),
        "provider does not export stringify: {json}"
    );
}
