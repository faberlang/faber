//! Emission assembly tests (RP4, moved from faber's `compile_test.rs` Rust
//! cases). Each test drives the full package emission path through explicit
//! test seams — no ambient locale, manifest, or library-home reads.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(any(feature = "hir-rust", feature = "hir-go"))]
use radix_module::Output;
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;

use super::*;
use crate::test_support::test_analysis_seams;

#[cfg(feature = "hir-python")]
#[test]
fn package_result_python_modules_start_empty() {
    let result = compile_failure(vec![]);
    assert_eq!(result.python_modules, [] as [(String, String); 0]);
}

/// Minimal emission seams for the Rust emission tests: no product manifest
/// validation, no ambient library home, and a never-exercised Go emitter
/// (these tests only run the Rust path).
fn test_seams() -> EmissionSeams {
    EmissionSeams {
        analysis: test_analysis_seams(),
        #[cfg(feature = "mir-wasm")]
        mir: Some(crate::test_support::test_mir_seams()),
        #[cfg(feature = "hir-go")]
        emit_go: never_exercised_go_emission,
        #[cfg(feature = "hir-ts")]
        emit_ts: never_exercised_ts_emission,
        #[cfg(feature = "hir-swift")]
        emit_swift: never_exercised_swift_emission,
        #[cfg(feature = "hir-python")]
        emit_python: never_exercised_python_emission,
    }
}

/// Never-exercised Python emission: these tests only run the Rust path, and
/// the python dispatch probe only proves the seam is reached.
#[cfg(feature = "hir-python")]
fn never_exercised_python_emission(
    _package: &AnalyzedProgram,
    _input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageModuleEmission {
    PackageModuleEmission {
        compile_result: radix_module::CompileResult {
            output: Some(radix_module::Output::Python(radix_module::PythonOutput {
                code: String::new(),
            })),
            diagnostics: Vec::new(),
        },
        modules: Vec::new(),
    }
}

/// Python emission with one sibling module: proves the single-stream emit
/// path refuses a sibling collection by name without linking a real Python
/// assembly (the real assembly is faber-side and proven there).
#[cfg(feature = "hir-python")]
fn python_emission_with_one_sibling(
    _package: &AnalyzedProgram,
    _input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageModuleEmission {
    PackageModuleEmission {
        compile_result: radix_module::CompileResult {
            output: Some(radix_module::Output::Python(radix_module::PythonOutput {
                code: String::new(),
            })),
            diagnostics: Vec::new(),
        },
        modules: vec![("planum.py".to_owned(), String::new())],
    }
}

#[test]
fn package_emission_cannot_ignore_an_evm_contract_requirement() {
    let dir = crate::test_support::test_temp_dir("package-contract-environment");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ contract { target = "evm" }
class Arithmetic {
    @ public
    fn add(int a, int b) → int { return a + b }
}
main { print 7 }
"#,
    )
    .expect("write source");
    let result = compile_package(
        &Config::default().with_target(Target::HirRust),
        &entry,
        &test_seams(),
    );
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::ContractTargetMismatch)
        }),
        "{:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-go")]
fn never_exercised_go_emission(
    _package: &AnalyzedProgram,
    _input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult {
    unreachable!("go emission is a faber-side seam; radix-program tests only run the Rust path")
}

#[cfg(feature = "hir-ts")]
fn never_exercised_ts_emission(
    _package: &AnalyzedProgram,
    _input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> radix_module::CompileResult {
    unreachable!("ts emission is a faber-side seam; radix-program tests only run the Rust path")
}

#[cfg(feature = "hir-swift")]
fn never_exercised_swift_emission(
    _package: &AnalyzedProgram,
    _input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> radix_module::CompileResult {
    unreachable!("swift emission is a faber-side seam; radix-program tests only run the Rust path")
}

/// Dispatch-completing stand-ins for the plan-gate sweep: the Go and
/// TypeScript product emitters are faber-side seams, so the sweep replaces
/// them with trivial successes to prove those targets dispatch to assembly
/// (and never report the removed pending issue) without linking the product
/// codegen.
#[cfg(any(feature = "hir-go", feature = "hir-ts"))]
fn dispatch_probe_seams() -> EmissionSeams {
    #[cfg(feature = "hir-go")]
    fn stub_go_emission(
        _package: &AnalyzedProgram,
        _input: &Path,
        _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
    ) -> PackageCompileResult {
        PackageCompileResult {
            compile_result: radix_module::CompileResult {
                output: Some(Output::Go(radix_module::GoOutput {
                    code: String::new(),
                })),
                diagnostics: Vec::new(),
            },
            go_modules: Vec::new(),
            python_modules: Vec::new(),
        }
    }

    #[cfg(feature = "hir-ts")]
    fn stub_ts_emission(
        _package: &AnalyzedProgram,
        _input: &Path,
        _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
    ) -> radix_module::CompileResult {
        radix_module::CompileResult {
            output: Some(radix_module::Output::TypeScript(
                radix_module::TypeScriptOutput {
                    code: String::new(),
                },
            )),
            diagnostics: Vec::new(),
        }
    }

    #[cfg(feature = "hir-swift")]
    fn stub_swift_emission(
        _package: &AnalyzedProgram,
        _input: &Path,
        _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
    ) -> radix_module::CompileResult {
        radix_module::CompileResult {
            output: Some(radix_module::Output::Swift(radix_module::SwiftOutput {
                code: String::new(),
            })),
            diagnostics: Vec::new(),
        }
    }

    #[cfg(feature = "hir-python")]
    fn stub_python_emission(
        _package: &AnalyzedProgram,
        _input: &Path,
        _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
    ) -> PackageModuleEmission {
        PackageModuleEmission {
            compile_result: radix_module::CompileResult {
                output: Some(radix_module::Output::Python(radix_module::PythonOutput {
                    code: String::new(),
                })),
                diagnostics: Vec::new(),
            },
            modules: Vec::new(),
        }
    }

    EmissionSeams {
        analysis: test_analysis_seams(),
        #[cfg(feature = "mir-wasm")]
        mir: Some(crate::test_support::test_mir_seams()),
        #[cfg(feature = "hir-go")]
        emit_go: stub_go_emission,
        #[cfg(feature = "hir-ts")]
        emit_ts: stub_ts_emission,
        #[cfg(feature = "hir-swift")]
        emit_swift: stub_swift_emission,
        #[cfg(feature = "hir-python")]
        emit_python: stub_python_emission,
    }
}

/// Real Go emission seam for the single-stream merge test: one full Go file
/// per unit, the raw shape `radix-module` emits before product assembly wraps
/// (or drops) the sibling files.
#[cfg(feature = "hir-go")]
fn go_package_test_emission(
    package: &AnalyzedProgram,
    _input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult {
    let latin = radix_module::locale::latin_locale_pack();
    let surface = radix_module::locale::KeywordSurface::new(&latin);
    let mut entry_code = None;
    let mut go_modules = Vec::new();
    for unit in package.nodes.values() {
        if let Ok(Output::Go(go)) =
            radix_module::codegen::generate_from_analyzed(Target::HirGo, &unit.analysis, &surface)
        {
            if unit.is_entry {
                entry_code = Some(go.code);
            } else {
                go_modules.push((format!("{}.go", unit.module_segments.join("_")), go.code));
            }
        }
    }
    let output = entry_code.map(|code| Output::Go(radix_module::GoOutput { code }));
    PackageCompileResult {
        compile_result: radix_module::CompileResult {
            output,
            diagnostics: package.diagnostics.clone(),
        },
        go_modules,
        python_modules: Vec::new(),
    }
}

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("radix-program-emit-{label}-{nonce}"));
    fs::create_dir_all(&path).expect("create temp dir");
    path
}

#[cfg(feature = "hir-swift")]
#[test]
fn compile_package_swift_dispatches_or_reports_unavailable() {
    let dir = temp_dir("swift-dispatch");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"swift-dispatch\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");
    let mut seams = test_seams();
    seams.emit_swift = |_, _, _| radix_module::CompileResult {
        output: Some(radix_module::Output::Swift(radix_module::SwiftOutput {
            code: "swift seam reached".to_owned(),
        })),
        diagnostics: vec![],
    };
    let config = Config::default().with_target(Target::HirSwift);
    let result = compile_package(&config, &dir, &seams);
    assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
    assert!(
        matches!(result.output, Some(radix_module::Output::Swift(output)) if output.code == "swift seam reached")
    );

    let unavailable = EmissionSeams::with_analysis(test_analysis_seams());
    let result = compile_package(&config, &dir, &unavailable);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|d| {
        d.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
            && d.issue() == Some("package_target_unavailable")
    }));
}

#[cfg(not(feature = "hir-swift"))]
#[test]
fn compile_package_swift_without_feature_reports_unavailable() {
    let dir = temp_dir("swift-disabled");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"swift-disabled\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");
    let config = Config::default().with_target(Target::HirSwift);
    let result = compile_package(&config, &dir, &test_seams());
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|d| {
        d.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
            && d.issue() == Some("package_target_unavailable")
    }));
}

#[test]
fn compile_package_deny_warnings_suppresses_output_after_promotion() {
    let dir = temp_dir("package-deny-warnings");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "package-deny-warnings"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { let int unused ← 1 }\n").expect("write entry");

    let config = Config::default()
        .with_diagnostic_policy(radix_module::driver::DiagnosticPolicy::deny_warnings());
    let result = compile_package(&config, &dir, &test_seams());

    assert!(
        result.output.is_none(),
        "promoted package warnings must stop generated output"
    );
    assert!(
        result.diagnostics.iter().any(Diagnostic::is_error),
        "expected at least one promoted warning diagnostic"
    );
}

#[test]
fn compile_package_honors_manifest_diagnostics_and_cli_override() {
    let dir = temp_dir("package-manifest-diagnostics");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "package-manifest-diagnostics"

[paths]
source = "src"
entry = "main.fab"

[diagnostics]
W0010 = "deny"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { let int unused ← 1 }\n").expect("write entry");

    // Without CLI overrides, manifest `[diagnostics] W0010 = "deny"` promotes W0010 to error.
    let denied = compile_package(&Config::default(), &dir, &test_seams());
    assert!(
        denied.output.is_none(),
        "manifest deny rule must stop generated output: {:?}",
        denied.diagnostics
    );
    assert!(
        denied.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::WarnUnusedVariable001) && diag.is_error()
        }),
        "expected promoted W0010 from manifest [diagnostics]: {:?}",
        denied.diagnostics
    );

    // CLI `--allow W0010` overrides manifest `[diagnostics] W0010 = "deny"`.
    let allowed = compile_package(
        &Config::default().with_diagnostic_policy(
            radix_module::driver::DiagnosticPolicy::default().with_allow("W0010"),
        ),
        &dir,
        &test_seams(),
    );
    assert!(
        !allowed
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::WarnUnusedVariable001)),
        "CLI --allow W0010 must override manifest deny rule: {:?}",
        allowed.diagnostics
    );
    assert!(
        !allowed.diagnostics.iter().any(Diagnostic::is_error),
        "CLI override should leave no errors: {:?}",
        allowed.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_multi_unit_sibling_exports_resolve_via_package_index() {
    // FBR-P2-007: Rust sibling export resolution must use one package-wide
    // normalized path index (built once, current unit excluded by identity)
    // instead of rebuilding a candidate map per unit. A multi-unit package
    // with a cross-module call proves the sibling set is complete and
    // deterministic: the generated entry references the imported module.
    let dir = temp_dir("rust-sibling-index");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./lib" lib

main {
    print lib.answer()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("lib.fab"),
        r"
@ public
fn answer() → int {
    return 42
}
",
    )
    .expect("write lib");

    let result = compile_package(&Config::default(), &dir.join("main.fab"), &test_seams());
    assert!(
        result.success(),
        "expected Rust multi-unit compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(
        output.code.contains("pub mod lib"),
        "expected sibling module declaration in generated rust code"
    );
}

#[test]
fn compile_package_rust_targets_plan_go_and_python() {
    // Target-neutral planning parity: the Rust emission entry must reject
    // non-HIR package targets through the same plan gates the dispatcher
    // applies (unsupported targets are rejected; Go and TypeScript dispatch to
    // product seams, python assembles compiler-side, and haskell declines by
    // name through the plan gate, proven by its own test below).
    let dir = temp_dir("plan-gates");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "plan-gates"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");

    let unsupported = compile_package(
        &Config::default().with_target(Target::MirWgsl),
        &dir,
        &test_seams(),
    );
    assert!(
        unsupported
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::PackageTargetUnsupported)),
        "expected PackageTargetUnsupported, got {:?}",
        unsupported
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );

    #[cfg(feature = "hir-python")]
    {
        // The python target dispatches to the product assembly seam: a
        // single-unit package reaches Python output, and no target reports
        // the old assembly-pending issue anymore.
        let compiled = compile_package_result(
            &Config::default().with_target(Target::HirPython),
            &dir,
            &test_seams(),
        );
        assert!(
            compiled.compile_result.success(),
            "expected python package assembly to compile, got {:?}",
            compiled
                .compile_result
                .diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.issue()))
                .collect::<Vec<_>>()
        );
        assert!(matches!(
            compiled.compile_result.output,
            Some(radix_module::Output::Python(_))
        ));
        assert_eq!(compiled.python_modules, [] as [(String, String); 0]);
    }
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_package_build_emits_the_merged_program() {
    let dir = temp_dir("sexp-package-build");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "sexp-package-build"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/util.fab"),
        "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
    )
    .expect("write sibling");
    fs::write(
        dir.join("src/main.fab"),
        "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
    )
    .expect("write entry");

    let result = compile_package_sexp(
        &Config::default().with_target(Target::MirSexp),
        &dir,
        &crate::test_support::test_mir_seams(),
    );
    assert!(
        result.diagnostics.is_empty(),
        "expected a merged S-expression program, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| (
                diagnostic.diagnostic_id,
                diagnostic.issue(),
                &diagnostic.args
            ))
            .collect::<Vec<_>>()
    );
    let Some(radix_module::Output::Sexp(sexp)) = result.output else {
        panic!("expected an S-expression package output");
    };
    assert!(
        sexp.code.contains("double"),
        "the sibling definition must be in the merged program: {}",
        sexp.code
    );
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_package_build_withholds_output_when_a_sibling_cannot_link() {
    let dir = temp_dir("sexp-package-missing-sibling");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "sexp-package-missing-sibling"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/main.fab"),
        "import from \"./missing\" missing\n\nmain {\n    print missing.value()\n}\n",
    )
    .expect("write entry");

    let result = compile_package_sexp(
        &Config::default().with_target(Target::MirSexp),
        &dir,
        &crate::test_support::test_mir_seams(),
    );
    assert!(
        result.output.is_none(),
        "a failed package link must not leave a partial program"
    );
    assert!(
        !result.diagnostics.is_empty(),
        "a missing sibling must be reported"
    );
}

#[cfg(feature = "hir-haskell")]
#[test]
fn compile_package_haskell_declines_by_name() {
    // The haskell target declines a package by name: its codegen rejects
    // imports by name today
    // (`haskell_target_import_identity_missing`), so sibling units cannot
    // assemble. The plan-gate rejection names the target and that cause —
    // never the removed `package_target_assembly_pending`.
    let dir = temp_dir("haskell-declines");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "haskell-declines"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");

    let declined = compile_package(
        &Config::default().with_target(Target::HirHaskell),
        &dir,
        &test_seams(),
    );
    assert!(
        declined.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::PackageTargetUnsupported)
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "target" && arg.value == "haskell")
        }),
        "expected haskell to decline by name through the plan gate, got {:?}",
        declined
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue(), &diag.args))
            .collect::<Vec<_>>()
    );
}

// The sweep needs the dispatch-completing stand-ins above, which exist only
// where the Go / TypeScript seam fields do.
#[cfg(any(feature = "hir-go", feature = "hir-ts"))]
#[test]
fn no_target_reports_package_target_assembly_pending() {
    // The pending branch is gone: every non-Rust target either dispatches to
    // its assembly or declines through the plan gate.
    let dir = temp_dir("pending-gone");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "pending-gone"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");
    let targets = [
        Target::HirGo,
        Target::HirTypeScript,
        Target::HirHaskell,
        Target::HirC,
        Target::HirSwift,
        Target::MirSexp,
        Target::MirWgsl,
    ];
    for target in targets {
        let result = compile_package(
            &Config::default().with_target(target),
            &dir,
            &dispatch_probe_seams(),
        );
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|diag| diag.issue() == Some("package_target_assembly_pending")),
            "{target} must not report package_target_assembly_pending, got {:?}",
            result
                .diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.issue()))
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_bytes_body_extraction_emits_bytes_match() {
    // Inferentia HTTP body seam: the provider delivers a value containing bytes; `value ↦
    // bytes` must extract `Valor::Octeti` (not the generic FromValor list path).
    let dir = temp_dir("valor-octeti-extract");
    fs::write(
        dir.join("main.fab"),
        r"
main {
    let value body ← |09| ↦ value
    let list<b8> payload ← body ↦ list<b8>
    print payload.length()
}
",
    )
    .expect("write entry");

    let result = compile_package(&Config::default(), &dir.join("main.fab"), &test_seams());
    assert!(
        result.success(),
        "expected value ↦ bytes compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(
        output.code.contains("faber::Valor::Octeti(__bytes)")
            && output
                .code
                .contains("faber::Trap::Other(\"value to list<b8> conversion failed\")"),
        "expected value-to-bytes extraction, got:\n{}",
        output.code
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_package_deduplicates_imported_tensor_edge_policy_providers() {
    let dir = temp_dir("tensor-edge-policy-provider-dedup");
    fs::write(
        dir.join("main.fab"),
        r#"+++
locale = "en"
+++

import from "./consumer_a" consumer_a
import from "./consumer_b" consumer_b

main {
    let tf32[3] source ← [1.0, 2.0, 3.0] ↦ tf32[3]
    print consumer_a.resolve_a(source).flatten()
    print consumer_b.resolve_b(source).flatten()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("policy.fab"),
        r"
@ public
class ZeroGhost {
    @ public
    fn remap(vector<int, size 1> coord) → vector<int, size 1> {
        return [0] ↦ vector<int, size 1>
    }
}
",
    )
    .expect("write policy");
    for (module, function) in [("consumer_a", "resolve_a"), ("consumer_b", "resolve_b")] {
        fs::write(
            dir.join(format!("{module}.fab")),
            format!(
                r#"+++
locale = "en"
+++

import from "./policy" policy

@ public
fn {function}(tf32[3] source) → tf32[3] {{
    return source.shift([1]).edge<policy.ZeroGhost>().materialize()
}}
"#
            ),
        )
        .expect("write consumer module");
    }

    let result = compile_package(
        &Config::default().with_target(Target::HirRust),
        &dir.join("main.fab"),
        &test_seams(),
    );
    assert!(
        result.success(),
        "expected multi-module tensor edge policy compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };
    let provider_impl = "impl faber::TensorEdgePolicyProvider<f32, 1> for crate::policy::ZeroGhost";
    assert_eq!(
        output.code.matches(provider_impl).count(),
        1,
        "duplicate imported custom-policy uses must have one package impl:\n{}",
        output.code
    );
    assert!(output.code.contains("pub mod consumer_a"));
    assert!(output.code.contains("pub mod consumer_b"));
    assert!(output.code.contains("fn resolve_a"));
    assert!(output.code.contains("fn resolve_b"));
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "hir-go")]
#[test]
fn compile_package_go_single_stream_defines_imported_declarations() {
    // The single-stream emit path (`faber emit -t go <package>` and the
    // `faber corpus --target go` recipe that captures stdout into `main.go`)
    // receives one Go source. The entry names the imported interface and
    // genus, so the sibling module's declarations must be merged into that
    // source; dropping the sibling files leaves `go build` with undefined
    // names.
    let dir = temp_dir("go-contract-import");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./shapes"

fn render(shapes.Figurable f) → string {
    return f.draw()
}

main {
    let shapes.Circle c ← shapes.Circle { radius = 25 }
    print render(c)
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("shapes.fab"),
        r#"
module shapes

@ public
interface Figurable {
    fn draw() → string
}

@ public
class Circle implements Figurable {
    mut int radius = 10

    fn draw() → string {
        return "circle §"(self.radius)
    }
}
"#,
    )
    .expect("write shapes module");

    let seams = EmissionSeams {
        analysis: test_analysis_seams(),
        #[cfg(feature = "mir-wasm")]
        mir: Some(crate::test_support::test_mir_seams()),
        #[cfg(feature = "hir-go")]
        emit_go: go_package_test_emission,
        #[cfg(feature = "hir-ts")]
        emit_ts: never_exercised_ts_emission,
        #[cfg(feature = "hir-swift")]
        emit_swift: never_exercised_swift_emission,
        #[cfg(feature = "hir-python")]
        emit_python: never_exercised_python_emission,
    };
    let result = compile_package(
        &Config::default().with_target(Target::HirGo),
        &dir.join("main.fab"),
        &seams,
    );
    assert!(
        result.success(),
        "go package compile failed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(
        output.code.contains("type Figurable interface"),
        "single-stream Go output must define the imported interface:\n{}",
        output.code
    );
    assert!(
        output.code.contains("type Circle struct"),
        "single-stream Go output must define the imported genus:\n{}",
        output.code
    );
    assert!(
        output.code.contains("func (self *Circle) Draw() string"),
        "single-stream Go output must define the imported method:\n{}",
        output.code
    );
    assert!(
        !output.code.contains("/* unresolved_def */"),
        "no unresolved placeholder may reach emitted Go:\n{}",
        output.code
    );
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "hir-python")]
#[test]
fn compile_package_python_single_stream_refuses_sibling_modules() {
    // The single-stream emit path has no Python fold (every unit is its own
    // module namespace), so a collection with siblings is refused by name
    // instead of silently emitting only the entry. The envelope path keeps
    // the module set for the product writer. The collection comes from a
    // stub seam: the refusal is dispatch-side, and the real assembly is
    // faber-side (proven there).
    let dir = temp_dir("python-single-stream");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-single-stream"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/planum.fab"),
        r#"
module geometry

@ public
fn area(int width, int height) → int {
    return width * height
}
"#,
    )
    .expect("write sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./planum"

main {
    print geometry.area(3, 4)
}
"#,
    )
    .expect("write entry");

    let mut envelope_seams = test_seams();
    envelope_seams.emit_python = python_emission_with_one_sibling;
    let envelope = compile_package_result(
        &Config::default().with_target(Target::HirPython),
        &dir,
        &envelope_seams,
    );
    assert!(
        envelope.compile_result.success(),
        "the envelope path must keep the module set, got {:?}",
        envelope
            .compile_result
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    assert_eq!(envelope.python_modules.len(), 1);

    let mut single_stream_seams = test_seams();
    single_stream_seams.emit_python = python_emission_with_one_sibling;
    let single_stream = compile_package(
        &Config::default().with_target(Target::HirPython),
        &dir,
        &single_stream_seams,
    );
    assert!(single_stream.output.is_none());
    assert!(
        single_stream.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
                && diag.issue() == Some("package_python_single_stream_unsupported")
        }),
        "expected the named single-stream refusal, got {:?}",
        single_stream
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A package-shaped clif compile retains analysis warnings in the accepted
/// `CompileResult` (#9624): a lone entry importing `norma:console` routes
/// through the package-MIR emitter, and `faber run --target clif-jit` renders
/// these diagnostics on stderr after a clean exit. The corpus case
/// `behavior/deprecated-io/console-out-discarded` pins the rendered W0066.
#[cfg(feature = "mir-clif")]
#[test]
fn clif_package_compile_retains_discarded_pure_expression_warnings() {
    let dir = temp_dir("clif-package-discarded-warning");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out \"hi\"\n    console.out ⇇ \"sink\\n\"\n    console.print(\"print\")\n}\n",
    )
    .expect("write entry");
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lib");
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(library_home);
    let result = compile_package_clif_with_arguments(&config, &entry, &seams, &[]);

    assert!(
        result.output.is_some(),
        "accepted compile: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(Diagnostic::is_error),
        "warnings must stay non-error: {:?}",
        result.diagnostics
    );
    let discarded: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::DiscardedPureExpression))
        .collect();
    assert_eq!(
        discarded.len(),
        2,
        "the bare `console.out` and the bare `\"hi\"` statement must both warn: {:?}",
        result.diagnostics
    );

    // The forms W0066 recommends check clean, so an accepted compile without
    // discarded statements carries no retained diagnostics.
    let clean = dir.join("clean.fab");
    fs::write(
        &clean,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"sink\\n\"\n    console.print(\"print\")\n}\n",
    )
    .expect("write clean entry");
    let clean_result = compile_package_clif_with_arguments(&config, &clean, &seams, &[]);
    assert!(
        clean_result.output.is_some(),
        "accepted clean compile: {:?}",
        clean_result.diagnostics
    );
    assert!(
        clean_result.diagnostics.is_empty(),
        "no discarded statements means no retained diagnostics: {:?}",
        clean_result.diagnostics
    );
    let _ = fs::remove_dir_all(&dir);
}
