//! Package-level tests for cross-module float-generic (and numeric-generic) specialization.
//!
//! Covers request discovery, provider materialization, identity remapping, multi-hop
//! provider-to-provider chains, shared same-module + cross-module concrete widths, and
//! retention of `SEM011 numeric_param_cross_module_unspecialized` on unsupported targets.

use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::time::Duration;

use proba::{AttemptVerdict, CaseExecutor, TestCase};
use radix_module::Output;
use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::Config;
use radix_module::semantic::{NumericWidth, Primitive, Type};

use crate::analyze::analyze_package;
use crate::mir::with_interpreted_lowered_package_mir;
use crate::rust_target::compile_package_rust;
use crate::test_support::{test_analysis_seams, test_mir_seams, test_temp_dir};

/// One `faber test`-style JIT case: forks a child that builds the image through
/// [`faber_cli::package::run_test_case`] and runs it, so a refusal or trap fails instead of
/// terminating the test process.
fn run_cpu_jit_case<'mir>(
    package_dir: &Path,
    lowered: &'mir crate::mir::LoweredMirUnit<'mir>,
    function: radix_mir::MirFunctionId,
) -> proba::Attempt {
    let validated = &lowered.validated;
    let interner = &lowered.interner;
    let session = faber_cli::package::CaseDeviceSession::Cpu {
        input: package_dir,
        lowered,
        workers: None,
        deterministic_kernels: false,
        providers_none: false,
        partitions: NonZeroU32::MIN,
    };
    let mut executor = faber_cli::package::JitCaseExecutor::new(
        |_| Some(function),
        |entry| faber_cli::package::run_test_case(validated, interner, entry, &session),
    );
    let case = TestCase {
        def_id: radix_module::hir::DefId(0),
        name: "cross-module-numeric-kernel-cpu".to_owned(),
        suite_path: String::new(),
        span: radix_module::lexer::Span::default(),
        modifiers: Vec::new(),
    };
    executor.run_attempt(&case, Some(Duration::from_secs(120)))
}

fn rust_target() -> Target {
    Target::from_spelling("rust").expect("rust target spelling")
}

fn go_target() -> Target {
    Target::from_spelling("go").expect("go target spelling")
}

fn compile_rust_package_source(dir: &Path) -> String {
    let seams = test_analysis_seams();
    let config = Config::default().with_target(rust_target());
    let package = analyze_package(&config, dir, &seams).expect("rust package analysis succeeds");
    let resolver = package.library_resolver.clone();
    let result = compile_package_rust(package, &resolver, None, seams.locale_loader, None);
    assert!(
        result.compile_result.success(),
        "Rust package compile failed: {:?}",
        result
            .compile_result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.compile_result.output else {
        panic!("expected Rust output");
    };
    output.code
}

fn write_package(dir: &Path, name: &str, files: &[(&str, &str)]) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        format!(
            r#"[package]
name = "{name}"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#
        ),
    )
    .expect("write faber.toml");
    for (rel, body) in files {
        let path = src.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(&path, body).expect("write source file");
    }
    src.join("main.fab")
}

const MATH_MODULE: &str = r#"fn bump<float F>(F x) → F {
    return x + 0.5
}

@ public
fn scale<float F>(F x, F factor) → F {
    return x * factor
}

@ public
fn affine<float F>(F x, F factor) → F {
    return bump(scale(x, factor))
}
"#;

const MAIN_NAMESPACE_AND_SELECTIVE: &str = r#"import from "./math" math
import from "./math" const scale

main {
    let f32 a ← 1.5
    let f32 fa ← 2.0
    let f64 b ← 2.5
    let f64 fb ← 4.0
    print math.scale(a, fa)
    print math.scale(b, fb)
    print math.scale<f64>(1.5, 2.5)
    print math.affine(a, fa)
    print scale(a, fa)
    print scale(b, fb)
}
"#;

#[test]
fn package_mir_materializes_cross_module_float_generic_instances_and_remaps_identities() {
    let dir = test_temp_dir("cross-module-float-mir");
    let entry = write_package(
        dir.as_ref(),
        "cross-module-float-mir",
        &[
            ("math.fab", MATH_MODULE),
            ("main.fab", MAIN_NAMESPACE_AND_SELECTIVE),
        ],
    );

    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let types = lowered.validated.validation().types.as_table();
            let functions: Vec<(String, Vec<Type>, Type)> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|func| {
                    let name = lowered.interner.resolve(func.name?).to_owned();
                    let params = func
                        .params
                        .iter()
                        .map(|p| types.get(p.ty.semantic_id()).clone())
                        .collect();
                    let ret = types.get(func.return_ty.semantic_id()).clone();
                    Some((name, params, ret))
                })
                .collect();

            let f32_ty = Type::SizedNumeric(Primitive::Float, NumericWidth::F32);
            let f64_ty = Type::SizedNumeric(Primitive::Float, NumericWidth::F64);

            assert!(
                functions.iter().any(|(n, p, r)| {
                    n == "scale__f32" && p == &[f32_ty.clone(), f32_ty.clone()] && r == &f32_ty
                }),
                "expected concrete scale__f32 in merged MIR, got {functions:?}"
            );
            assert!(
                functions.iter().any(|(n, p, r)| {
                    n == "scale__f64" && p == &[f64_ty.clone(), f64_ty.clone()] && r == &f64_ty
                }),
                "expected concrete scale__f64 in merged MIR, got {functions:?}"
            );
            assert!(
                functions.iter().any(|(n, p, r)| {
                    n == "affine__f32" && p == &[f32_ty.clone(), f32_ty.clone()] && r == &f32_ty
                }),
                "expected concrete affine__f32 in merged MIR, got {functions:?}"
            );
            assert!(
                functions
                    .iter()
                    .any(|(n, p, r)| n == "bump__f32" && p == &[f32_ty.clone()] && r == &f32_ty),
                "expected nested private helper bump__f32 in merged MIR, got {functions:?}"
            );
            assert!(
                !functions
                    .iter()
                    .any(|(n, _, _)| n == "scale" || n == "affine" || n == "bump"),
                "unspecialized numeric templates must be pruned, got {functions:?}"
            );
        },
    )
    .expect("cross-module float-generic package MIR lowering succeeds");
}

#[test]
fn package_rust_materializes_cross_module_float_generic_instances_for_namespace_and_selective_imports()
 {
    let dir = test_temp_dir("cross-module-float-rust");
    write_package(
        dir.as_ref(),
        "cross-module-float-rust",
        &[
            ("math.fab", MATH_MODULE),
            ("main.fab", MAIN_NAMESPACE_AND_SELECTIVE),
        ],
    );

    let code = compile_rust_package_source(dir.as_ref());
    for expected in [
        "fn scale__f32(",
        "fn scale__f64(",
        "fn affine__f32(",
        "fn bump__f32(",
        "crate::math::scale__f32",
        "crate::math::scale__f64",
        "crate::math::affine__f32",
        "use crate::math::scale__f32;",
        "use crate::math::scale__f64;",
    ] {
        assert!(
            code.contains(expected),
            "expected `{expected}` in emitted Rust:\n{code}"
        );
    }
    assert!(
        !code.contains("fn scale<"),
        "generic float template must be removed from emitted Rust:\n{code}"
    );
    assert!(
        !code.contains("use crate::math::scale;"),
        "replaced selective template import must be pruned:\n{code}"
    );
}

#[test]
fn package_cross_module_chained_provider_to_provider_float_generic_specializes() {
    let dir = test_temp_dir("cross-module-float-chain");
    let entry = write_package(
        dir.as_ref(),
        "cross-module-float-chain",
        &[
            (
                "base.fab",
                r#"@ public
fn mul<float F>(F x, F y) → F {
    return x * y
}
"#,
            ),
            (
                "mid.fab",
                r#"import from "./base" base

@ public
fn twice<float F>(F x) → F {
    return base.mul(x, 2.0)
}
"#,
            ),
            (
                "main.fab",
                r#"import from "./mid" mid

main {
    let f32 a ← 3.5
    let f64 b ← 4.25
    print mid.twice(a)
    print mid.twice(b)
}
"#,
            ),
        ],
    );

    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let names: Vec<String> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|s| lowered.interner.resolve(s).to_owned()))
                .collect();
            for expected in ["twice__f32", "twice__f64", "mul__f32", "mul__f64"] {
                assert!(
                    names.iter().any(|n| n == expected),
                    "expected `{expected}` in chained MIR functions: {names:?}"
                );
            }
        },
    )
    .expect("chained cross-module float-generic MIR succeeds");

    let code = compile_rust_package_source(dir.as_ref());
    for expected in [
        "fn mul__f32(",
        "fn mul__f64(",
        "fn twice__f32(",
        "fn twice__f64(",
        "crate::base::mul__f32(",
        "crate::base::mul__f64(",
    ] {
        assert!(
            code.contains(expected),
            "expected `{expected}` in chained Rust:\n{code}"
        );
    }
}

#[test]
fn package_cross_module_same_width_shared_with_provider_local_call_has_no_duplicate() {
    let dir = test_temp_dir("cross-module-float-shared-width");
    let entry = write_package(
        dir.as_ref(),
        "cross-module-float-shared-width",
        &[
            (
                "math.fab",
                r#"@ public
fn scale<float F>(F x, F factor) → F {
    return x * factor
}

@ public
fn double_f32(f32 x) → f32 {
    return scale(x, 2.0)
}
"#,
            ),
            (
                "main.fab",
                r#"import from "./math" math

main {
    let f32 a ← 1.5
    let f64 b ← 2.5
    print math.double_f32(a)
    print math.scale(a, 4.0)
    print math.scale(b, 4.0)
}
"#,
            ),
        ],
    );

    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let count = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter(|f| {
                    f.name
                        .is_some_and(|s| lowered.interner.resolve(s) == "scale__f32")
                })
                .count();
            assert_eq!(
                count, 1,
                "scale__f32 must be materialized once, not duplicated"
            );
        },
    )
    .expect("shared-width MIR succeeds");

    let code = compile_rust_package_source(dir.as_ref());
    assert_eq!(
        code.matches("fn scale__f32(").count(),
        1,
        "scale__f32 must appear once in emitted Rust:\n{code}"
    );
}

#[test]
fn unsupported_package_target_still_refuses_cross_module_numeric_generic_with_code_issue_args() {
    let dir = test_temp_dir("cross-module-float-go-refused");
    write_package(
        dir.as_ref(),
        "cross-module-float-go-refused",
        &[
            ("math.fab", MATH_MODULE),
            (
                "main.fab",
                r#"import from "./math" math

main {
    let f32 a ← 1.5
    print math.scale(a, a)
}
"#,
            ),
        ],
    );

    let errors = analyze_package(
        &Config::default().with_target(go_target()),
        dir.as_ref(),
        &test_analysis_seams(),
    )
    .err()
    .expect("Go package analysis must refuse cross-module float-generic call");
    let refusal = errors
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::NumericParamCrossModuleUnspecialized))
        .expect("expected NumericParamCrossModuleUnspecialized diagnostic");
    assert_eq!(
        refusal.diagnostic_id,
        Some(DiagnosticId::NumericParamCrossModuleUnspecialized)
    );
    assert_eq!(
        refusal
            .args
            .iter()
            .find(|arg| arg.name == "callee")
            .map(|arg| arg.value.as_str()),
        Some("math.scale")
    );
}

#[test]
fn package_cross_module_does_not_alias_authored_function_sharing_mangled_name() {
    let dir = test_temp_dir("cross-module-float-mangled-collision");
    let entry = write_package(
        dir.as_ref(),
        "cross-module-float-mangled-collision",
        &[
            (
                "math.fab",
                r#"@ public
fn scale<float F>(F x, F factor) → F {
    return x * factor
}

@ public
fn scale__f32(f32 x, f32 factor) → f32 {
    return 999.0
}
"#,
            ),
            (
                "main.fab",
                r#"import from "./math" math

main {
    let f32 a ← 1.5
    let f32 fa ← 2.0
    print math.scale(a, fa)
    print math.scale__f32(a, fa)
}
"#,
            ),
        ],
    );

    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let names: Vec<String> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|s| lowered.interner.resolve(s).to_owned()))
                .collect();
            assert!(
                names.iter().any(|n| n == "scale__f32"),
                "authored scale__f32 must remain intact: {names:?}"
            );
            assert!(
                names.iter().any(|n| n == "scale__f32__1"),
                "specialized scale<f32> must disambiguate around authored scale__f32: {names:?}"
            );
        },
    )
    .expect("collision-free MIR lowering succeeds");

    let code = compile_rust_package_source(dir.as_ref());
    for expected in [
        "fn scale__f32(",
        "fn scale__f32__1(",
        "crate::math::scale__f32__1(",
        "crate::math::scale__f32(",
    ] {
        assert!(
            code.contains(expected),
            "expected `{expected}` in emitted Rust:\n{code}"
        );
    }
}

#[test]
fn package_cross_module_deep_provider_chain_over_sixteen_hops_reaches_fixpoint() {
    let dir = test_temp_dir("cross-module-float-deep-chain");
    let hop_count = 18usize;
    let mut files: Vec<(String, String)> = Vec::with_capacity(hop_count + 1);
    files.push((
        "m0.fab".to_owned(),
        r#"@ public
fn step<float F>(F x) → F {
    return x + 1.0
}
"#
        .to_owned(),
    ));
    for idx in 1..hop_count {
        let prev = idx - 1;
        files.push((
            format!("m{idx}.fab"),
            format!(
                r#"import from "./m{prev}" m{prev}

@ public
fn step<float F>(F x) → F {{
    return m{prev}.step(x)
}}
"#
            ),
        ));
    }
    let last = hop_count - 1;
    files.push((
        "main.fab".to_owned(),
        format!(
            r#"import from "./m{last}" m{last}

main {{
    let f32 a ← 1.0
    print m{last}.step(a)
}}
"#
        ),
    ));
    let file_refs: Vec<(&str, &str)> = files
        .iter()
        .map(|(name, body)| (name.as_str(), body.as_str()))
        .collect();
    let entry = write_package(dir.as_ref(), "cross-module-float-deep-chain", &file_refs);

    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let specialized_count = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter(|f| {
                    f.name
                        .is_some_and(|s| lowered.interner.resolve(s) == "step__f32")
                })
                .count();
            assert_eq!(
                specialized_count, hop_count,
                "every provider in the {hop_count}-hop chain must materialize step__f32"
            );
        },
    )
    .expect("18-hop cross-module float-generic MIR reaches fixpoint");

    let code = compile_rust_package_source(dir.as_ref());
    assert_eq!(
        code.matches("fn step__f32(").count(),
        hop_count,
        "every provider in the {hop_count}-hop chain must emit step__f32 in Rust:\n{code}"
    );
    assert!(
        !code.contains("fn step<"),
        "all generic templates must be pruned after fixpoint:\n{code}"
    );
}

#[test]
fn package_rust_specialization_round_limit_fails_closed_with_sem011() {
    let dir = test_temp_dir("cross-module-float-round-limit");
    write_package(
        dir.as_ref(),
        "cross-module-float-round-limit",
        &[
            (
                "base.fab",
                r#"@ public
fn mul<float F>(F x, F y) → F {
    return x * y
}
"#,
            ),
            (
                "mid.fab",
                r#"import from "./base" base

@ public
fn twice<float F>(F x) → F {
    return base.mul(x, 2.0)
}
"#,
            ),
            (
                "main.fab",
                r#"import from "./mid" mid

main {
    let f32 a ← 3.5
    print mid.twice(a)
}
"#,
            ),
        ],
    );

    let seams = test_analysis_seams();
    let config = Config::default().with_target(rust_target());
    let mut package =
        analyze_package(&config, dir.as_ref(), &seams).expect("rust package analysis succeeds");
    let nodes_by_path: std::collections::HashMap<PathBuf, crate::analyze::ModuleId> = package
        .nodes
        .iter()
        .map(|(id, unit)| (crate::paths::normalize_path(&unit.path), id.clone()))
        .collect();
    let resolver = package.library_resolver.clone();
    let mut library_cache = crate::library::LibraryInterfaceCache::with_config(&config);

    let errors = super::numeric_specialize::specialize_package_numeric_instances_with_limit(
        &mut package,
        &nodes_by_path,
        &resolver,
        &mut library_cache,
        None,
        1,
    )
    .expect_err("exhausted round limit on 2-hop chain must fail closed");

    let refusal = errors
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::NumericParamCrossModuleUnspecialized))
        .expect("expected NumericParamCrossModuleUnspecialized");
    assert_eq!(
        refusal.diagnostic_id,
        Some(DiagnosticId::NumericParamCrossModuleUnspecialized)
    );
    assert_eq!(
        refusal
            .args
            .iter()
            .find(|arg| arg.name == "callee")
            .map(|arg| arg.value.as_str()),
        Some("base.mul")
    );
}

fn write_library_consumer_workspace(
    dir: &Path,
    lib_name: &str,
    native_rust_bindings: bool,
    lib_source: &str,
    app_files: &[(&str, &str)],
) -> (PathBuf, PathBuf) {
    let libhome = dir.join("libhome");
    let lib_root = libhome.join(lib_name);
    fs::create_dir_all(lib_root.join("src")).expect("create library src");
    let target_section = if native_rust_bindings {
        fs::create_dir_all(lib_root.join("bindings")).expect("create bindings dir");
        fs::write(lib_root.join("bindings/rust.toml"), "").expect("write empty rust bindings");
        "\n[target.rust]\nbindings = \"bindings/rust.toml\"\n"
    } else {
        ""
    };
    fs::write(
        lib_root.join("faber.toml"),
        format!(
            r#"[package]
name = "{lib_name}"
version = "1.0.0"
edition = "balbus"

[library]
provider = "{lib_name}"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[locale]
locale = "en"
{target_section}"#
        ),
    )
    .expect("write library manifest");
    fs::write(lib_root.join("src/math.fab"), lib_source).expect("write library math.fab");

    let app_root = dir.join("app");
    fs::create_dir_all(app_root.join("src")).expect("create app src");
    fs::write(
        app_root.join("faber.toml"),
        format!(
            r#"[package]
name = "app"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[dependencies]
{lib_name} = "1.0.0"

[build]
kind = "bin"

[locale]
locale = "en"
"#
        ),
    )
    .expect("write app manifest");
    let lib_disp = lib_root.display();
    fs::write(
        app_root.join("faber.lock"),
        format!(
            r#"[[package]]
name = "{lib_name}"
version = "1.0.0"
source = "path:{lib_disp}"
package_root = "{lib_disp}"
kind = "source"
target_language = ""
target_triple = ""
target_manifest = ""
interface_root = "{lib_disp}/src"
artifact = ""
crate = ""
rustc = ""
"#
        ),
    )
    .expect("write app lockfile");
    for (rel, body) in app_files {
        fs::write(app_root.join("src").join(rel), body).expect("write app source");
    }
    (libhome, app_root)
}

#[test]
fn package_cross_module_inlined_library_float_generic_specializes_on_mir_and_rust() {
    let dir = test_temp_dir("cross-module-float-inlined-lib");
    let (libhome, app_root) = write_library_consumer_workspace(
        dir.as_ref(),
        "fmath",
        false,
        r#"@ public
fn scale<float F>(F x, F factor) → F {
    return x * factor
}
"#,
        &[
            (
                "helper.fab",
                r#"import from "fmath:math" const scale,

@ public
fn scale_f64(f64 x, f64 factor) → f64 {
    return scale(x, factor)
}
"#,
            ),
            (
                "main.fab",
                r#"import from "fmath:math" math
import from "./helper" helper

main {
    let f32 a ← 1.5
    let f32 fa ← 2.0
    let f64 b ← 2.5
    let f64 fb ← 4.0
    print math.scale(a, fa)
    print helper.scale_f64(b, fb)
}
"#,
            ),
        ],
    );

    let entry = app_root.join("src/main.fab");
    let mir_config = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(libhome.clone());
    with_interpreted_lowered_package_mir(&mir_config, &entry, &test_mir_seams(), |lowered| {
        let names: Vec<String> = lowered
            .validated
            .program()
            .functions
            .iter()
            .filter_map(|f| f.name.map(|s| lowered.interner.resolve(s).to_owned()))
            .collect();
        for expected in ["scale__f32", "scale__f64"] {
            assert!(
                names.iter().any(|n| n == expected),
                "expected `{expected}` from inlined library in merged MIR: {names:?}"
            );
        }
        assert!(
            !names.iter().any(|n| n == "scale"),
            "unspecialized library template must be pruned from merged MIR: {names:?}"
        );
    })
    .expect("inlined library cross-module float-generic MIR succeeds");

    let seams = test_analysis_seams();
    let rust_config = Config::default()
        .with_target(rust_target())
        .with_library_home(libhome);
    let package =
        analyze_package(&rust_config, &app_root, &seams).expect("inlined library analysis");
    let resolver = package.library_resolver.clone();
    let result = compile_package_rust(package, &resolver, None, seams.locale_loader, None);
    assert!(
        result.compile_result.success(),
        "inlined library Rust compile failed: {:?}",
        result
            .compile_result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.compile_result.output else {
        panic!("expected Rust output");
    };
    for expected in [
        "fn scale__f32(",
        "fn scale__f64(",
        "scale__f32(",
        "scale__f64(",
    ] {
        assert!(
            output.code.contains(expected),
            "expected `{expected}` in emitted Rust for inlined library:\n{}",
            output.code
        );
    }
    assert!(
        !output.code.contains("fn scale<"),
        "generic library template must be pruned from emitted Rust:\n{}",
        output.code
    );
}

#[test]
fn package_rust_crate_linked_library_float_generic_refused_with_sem011() {
    let dir = test_temp_dir("cross-module-float-linked-crate-refused");
    let (libhome, app_root) = write_library_consumer_workspace(
        dir.as_ref(),
        "nmath",
        true,
        r#"@ public
fn scale<float F>(F x, F factor) → F {
    return x * factor
}
"#,
        &[
            (
                "helper.fab",
                r#"import from "nmath:math" const scale,

@ public
fn scale_f64(f64 x, f64 factor) → f64 {
    return scale(x, factor)
}
"#,
            ),
            (
                "main.fab",
                r#"import from "nmath:math" math
import from "./helper" helper

main {
    let f32 a ← 1.5
    let f32 fa ← 2.0
    let f64 b ← 2.5
    let f64 fb ← 4.0
    print math.scale(a, fa)
    print helper.scale_f64(b, fb)
}
"#,
            ),
        ],
    );

    let seams = test_analysis_seams();
    let rust_config = Config::default()
        .with_target(rust_target())
        .with_library_home(libhome);
    let package =
        analyze_package(&rust_config, &app_root, &seams).expect("crate-linked package analysis");
    let resolver = package.library_resolver.clone();
    let result = compile_package_rust(package, &resolver, None, seams.locale_loader, None);
    assert!(
        !result.compile_result.success(),
        "Rust compile must refuse cross-module float-generic calls into crate-linked library"
    );

    let refusals: Vec<_> = result
        .compile_result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::NumericParamCrossModuleUnspecialized))
        .collect();
    assert_eq!(
        refusals.len(),
        2,
        "expected SEM011 numeric_param_cross_module_unspecialized for both namespace and selective calls, got {:?}",
        result
            .compile_result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    let callees: Vec<Option<&str>> = refusals
        .iter()
        .map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "callee")
                .map(|arg| arg.value.as_str())
        })
        .collect();
    assert!(
        callees.contains(&Some("math.scale")),
        "expected callee `math.scale`, got {callees:?}"
    );
    assert!(
        callees.contains(&Some("scale")),
        "expected callee `scale`, got {callees:?}"
    );
}

#[test]
fn package_cross_module_unsigned_and_bits_instances() {
    let dir = test_temp_dir("cross-module-unsigned-bits");
    let entry = write_package(
        dir.as_ref(),
        "cross-module-unsigned-bits",
        &[
            (
                "math.fab",
                r#"@ public
fn keep_u<unsigned U>(U x) → U { return x }
@ public
fn keep_b<bits B>(B x) → B { return x }
"#,
            ),
            (
                "main.fab",
                r#"import from "./math" math
main {
    let u32 x ← 7
    let b32 y ← x ↦ b32
    print math.keep_u(x)
    print math.keep_b(y) ↦ u32
}
"#,
            ),
        ],
    );
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let names: Vec<_> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|name| lowered.interner.resolve(name).to_owned()))
                .collect();
            assert!(names.iter().any(|name| name == "keep_u__u32"), "{names:?}");
            assert!(names.iter().any(|name| name == "keep_b__b32"), "{names:?}");
        },
    )
    .expect("numeric package MIR lowering succeeds");
    let code = compile_rust_package_source(dir.as_ref());
    assert!(code.contains("fn keep_u__u32("), "{code}");
    assert!(code.contains("fn keep_b__b32("), "{code}");
}

#[test]
fn package_cross_module_numeric_corpus_helper_lowers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/monomorphization/cross-module-numeric-helper");
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &dir.join("main.fab"),
        &test_mir_seams(),
        |lowered| {
            let names: Vec<_> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|name| lowered.interner.resolve(name).to_owned()))
                .collect();
            for prefix in [
                "affine__f32",
                "affine__bf16",
                "keep_u__u32",
                "keep_b__b32",
                "keep_u__u16",
                "keep_b__b16",
                "keep_i__i32",
            ] {
                assert!(
                    names.iter().any(|name| name.starts_with(prefix)),
                    "missing {prefix}: {names:?}"
                );
            }
        },
    )
    .expect("corpus package MIR lowering succeeds");
    let code = compile_rust_package_source(&dir);
    for name in [
        "affine__f32",
        "affine__bf16",
        "keep_u__u32",
        "keep_b__b32",
        "keep_u__u16",
        "keep_b__b16",
        "keep_i__i32",
    ] {
        assert!(code.contains(name), "missing {name} in Rust output");
    }
}

#[test]
fn package_cross_module_numeric_kernel_corpus_lowers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/monomorphization/cross-module-numeric-kernel-helper");
    let package_dir = dir.clone();
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &dir.join("main.fab"),
        &test_mir_seams(),
        |lowered| {
            let validated = &lowered.validated;
            let names: Vec<String> = validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|name| lowered.interner.resolve(name).to_owned()))
                .collect();
            for name in ["axpy", "uadd", "bit_mask"] {
                assert_eq!(
                    names.iter().filter(|candidate| *candidate == name).count(),
                    2,
                    "expected two concrete {name} instances, got {names:?}"
                );
            }

            // The CPU code-generation stages: run `main` through the same per-case JIT route
            // `faber run --target clif-jit --device cpu` takes, with a fresh CPU device session.
            // A bf16 tensor-element instantiation that KIR validation refuses, or a kernel the
            // CPU lowering declines, ends the child as a refusal and fails this assertion.
            // The entry is the runner's synthetic main: no name, no source, no parameters
            // (`radix_mir::names::MirNames::is_entry_function` minus the alias checks).
            let main_id = validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name.is_none()
                        && f.source.is_none()
                        && f.shader_stage.is_none()
                        && f.params.is_empty()
                })
                .map(|f| f.id)
                .expect("entry main lowers into the merged package MIR");
            let attempt = run_cpu_jit_case(&package_dir, lowered, main_id);
            assert!(
                matches!(attempt.verdict, AttemptVerdict::Completed),
                "CPU JIT run of the cross-module numeric kernel package did not complete: {:?}\nstdout: {:?}\nstderr: {:?}",
                attempt.verdict,
                attempt.stdout,
                attempt.stderr
            );
            assert!(
                attempt.stdout.contains(&"ok".to_owned()) && !attempt.stdout.contains(&"fail".to_owned()),
                "CPU JIT run printed the wrong verdict: {:?}",
                attempt.stdout
            );
        },
    )
    .expect("cross-module numeric kernel corpus lowering succeeds");
}

#[test]
fn norma_crypto_policy_specializes_across_mir_and_rust() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/norma/pure/crypto-hmac");
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &dir.join("src/main.fab"),
        &test_mir_seams(),
        |lowered| {
            let names: Vec<String> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|name| lowered.interner.resolve(name).to_owned()))
                .collect();
            for expected in [
                "hmac__sha256",
                "hmac__sha384",
                "hmac__sha512",
                "digest__sha256",
                "digest__sha384",
                "digest__sha512",
            ] {
                assert!(
                    names.iter().any(|name| name == expected),
                    "missing specialized {expected}: {names:?}"
                );
            }
        },
    )
    .expect("norma:crypto package MIR lowering succeeds");
    let code = compile_rust_package_source(&dir);
    for expected in [
        "hmac__sha256",
        "hmac__sha384",
        "hmac__sha512",
        "digest__sha256",
        "digest__sha384",
        "digest__sha512",
    ] {
        assert!(code.contains(expected), "missing {expected} in Rust output");
    }
}

#[test]
fn lockstep_corpus_cpu_jit_matches_stdout() {
    for (dir, file) in [
        ("reducta-lockstep-en", "reducta-lockstep-en.fab"),
        ("reducta-lockstep-la", "reducta-lockstep-la.fab"),
        (
            "reducta-lockstep-kernel-en",
            "reducta-lockstep-kernel-en.fab",
        ),
    ] {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference/concept")
            .join(dir);
        let entry = root.join(file);
        let source = fs::read_to_string(&entry).unwrap();
        let expected = source.split_once("+++ text stdout\n").unwrap().1.trim();
        with_interpreted_lowered_package_mir(
            &Config::default().with_target(Target::MirClif),
            &entry,
            &test_mir_seams(),
            |lowered| {
                let main = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| {
                        f.name.is_none()
                            && f.source.is_none()
                            && f.shader_stage.is_none()
                            && f.params.is_empty()
                    })
                    .expect("entry main");
                let attempt = run_cpu_jit_case(&root, lowered, main.id);
                assert!(
                    matches!(attempt.verdict, AttemptVerdict::Completed),
                    "{dir}: {:?}, stderr {:?}",
                    attempt.verdict,
                    attempt.stderr
                );
                assert_eq!(attempt.stdout.join("\n"), expected, "{dir}: stdout");
            },
        )
        .unwrap_or_else(|errors| panic!("{dir}: {errors:?}"));
    }
}

#[path = "elementary_math_reference_test.rs"]
mod elementary_math_reference_test;

#[test]
fn lockstep_kernel_captured_tensor_bounds_faults_on_cpu() {
    // The forked JIT case redirects OS descriptors; libtest's in-process capture
    // otherwise intercepts its diagnostic before that redirection can see it.
    const CHILD: &str = "FABER_LOCKSTEP_BOUNDS_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "rust_target::cross_module_numeric_specialize_test::lockstep_kernel_captured_tensor_bounds_faults_on_cpu", "--nocapture"])
            .env(CHILD, "1")
            .status()
            .expect("start uncaptured bounds test");
        assert!(status.success(), "uncaptured bounds test failed: {status}");
        return;
    }
    let fixture = include_str!(
        "../../../corpus/reference/concept/reducta-lockstep-kernel-en/reducta-lockstep-kernel-en.fab"
    );
    let source = fixture.replace("return x * y", "return x * b[[i + 4]]");
    assert_ne!(source, fixture);
    let dir = test_temp_dir("lockstep-captured-bounds");
    let entry = dir.join("main.fab");
    fs::write(&entry, source).unwrap();
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let main = lowered.validated.program().functions.iter().find(|f| {
                f.name.is_none() && f.source.is_none() && f.shader_stage.is_none() && f.params.is_empty()
            }).expect("entry main");
            let attempt = run_cpu_jit_case(&dir, lowered, main.id);
            assert!(matches!(&attempt.verdict, AttemptVerdict::Failed(message) if message.contains("E_DEVICE_KERNEL_FAULT") && message.contains("index out of range")), "bounds must fault: {attempt:?}");
            assert!(attempt.stdout.is_empty(), "fault must precede verdict: {attempt:?}");
        },
    ).unwrap_or_else(|errors| panic!("bounds case: {errors:?}"));
}

#[test]
fn lockstep_kernel_reference_cpu_jit() {
    let fixture = include_str!(
        "../../../corpus/reference/concept/reducta-lockstep-kernel-en/reducta-lockstep-kernel-en.fab"
    );
    let dir = test_temp_dir("lockstep-kernel-reference");
    let entry = dir.join("main.fab");
    fs::write(&entry, fixture).unwrap();
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let main = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name.is_none()
                        && f.source.is_none()
                        && f.shader_stage.is_none()
                        && f.params.is_empty()
                })
                .expect("entry main");
            for _ in 0..2 {
                let attempt = run_cpu_jit_case(&dir, lowered, main.id);
                assert!(
                    matches!(attempt.verdict, AttemptVerdict::Completed),
                    "{attempt:?}"
                );
                assert_eq!(attempt.stdout, ["lockstep kernel ok"]);
            }
        },
    )
    .unwrap_or_else(|errors| panic!("lockstep kernel: {errors:?}"));
}

const WIDTH_LOCALS_PROVIDER: &str = r#"@ public
fn span<signed I>(I x) → I {
    const I limit = I.MAX
    const I zero = limit - limit
    const I one = zero + 1
    return one
}
"#;

const WIDTH_LOCALS_FAULTY_PROVIDER: &str = r#"@ public
fn bad<signed I>(I x) → I {
    const I n = I.MAX + 1
    return n
}
"#;

fn width_locals_main(callee: &str) -> String {
    format!(
        r#"import from "./limits" limits

main {{
    print limits.{callee}<i32>(0)
}}
"#
    )
}

fn witness_fault(errors: &[radix_module::diagnostics::Diagnostic], callee: &str) {
    let error = errors
        .iter()
        .find(|d| {
            matches!(
                d.diagnostic_id,
                Some(DiagnosticId::ConstantArithmeticOverflow)
                    | Some(DiagnosticId::StoreConstantOutOfRange)
            )
        })
        .unwrap_or_else(|| panic!("{callee}: witness fault in {errors:?}"));
    assert!(
        error.file.ends_with("limits.fab"),
        "{callee}: the provider's initializer is named: {error:?}"
    );
    assert!(
        error.span.is_some(),
        "{callee}: the fault keeps its span: {error:?}"
    );
}

/// A package-requested instance is emitted with its witness-substituted member,
/// and an overflowing initializer refuses before emission or lowering.
#[test]
fn width_constant_package_requested_instance_emits_in_rust() {
    let dir = test_temp_dir("width-constant-requested-rust");
    write_package(
        dir.as_ref(),
        "width-constant-requested-rust",
        &[
            ("limits.fab", WIDTH_LOCALS_PROVIDER),
            ("main.fab", &width_locals_main("span")),
        ],
    );
    let code = compile_rust_package_source(dir.as_ref());
    assert!(
        code.contains("fn span__i32("),
        "instance in emitted Rust:\n{code}"
    );
    assert!(
        code.contains("2147483647"),
        "the member folded with the i32 witness:\n{code}"
    );
    assert!(
        !code.contains(".MAX"),
        "no symbolic member reaches Rust:\n{code}"
    );
}

#[test]
fn width_constant_package_requested_instance_refuses_witness_fault_before_rust_emission() {
    let dir = test_temp_dir("width-constant-requested-rust-fault");
    write_package(
        dir.as_ref(),
        "width-constant-requested-rust-fault",
        &[
            ("limits.fab", WIDTH_LOCALS_FAULTY_PROVIDER),
            ("main.fab", &width_locals_main("bad")),
        ],
    );
    let seams = test_analysis_seams();
    let config = Config::default().with_target(rust_target());
    // Analysis admits the deferred local quietly: the fault belongs to the instance.
    let package =
        analyze_package(&config, dir.as_ref(), &seams).expect("analysis defers the local");
    let resolver = package.library_resolver.clone();
    let result = compile_package_rust(package, &resolver, None, seams.locale_loader, None);
    assert!(
        result.compile_result.output.is_none(),
        "the overflowing instance must not be emitted"
    );
    witness_fault(&result.compile_result.diagnostics, "limits.bad");
}

#[test]
fn width_constant_package_requested_instance_refuses_witness_fault_before_mir() {
    let dir = test_temp_dir("width-constant-requested-mir-fault");
    let entry = write_package(
        dir.as_ref(),
        "width-constant-requested-mir-fault",
        &[
            ("limits.fab", WIDTH_LOCALS_FAULTY_PROVIDER),
            ("main.fab", &width_locals_main("bad")),
        ],
    );
    let errors = with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |_| (),
    )
    .err()
    .expect("the overflowing instance must not lower");
    witness_fault(&errors, "limits.bad");

    fs::write(entry.with_file_name("limits.fab"), WIDTH_LOCALS_PROVIDER).unwrap();
    fs::write(&entry, width_locals_main("span")).unwrap();
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |_| (),
    )
    .unwrap_or_else(|errors| panic!("valid numeric host instance did not lower: {errors:?}"));
}

#[test]
fn width_constant_package_requested_air_sibling_keeps_witness_diagnostic() {
    let dir = test_temp_dir("width-constant-air-sibling");
    let provider = "@ public\n@ radix lane \"air\"\nfn bad<signed I>(I x) → I {\n    const I z = I.MAX - I.MAX\n    const I n = I.MAX / z\n    return n\n}\n";
    let entry = write_package(
        dir.as_ref(),
        "width-constant-air-sibling",
        &[
            ("limits.fab", provider),
            ("main.fab", &width_locals_main("bad")),
        ],
    );
    let errors = with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |_| (),
    )
    .expect_err("the AIR instance must not be linked");
    let error = errors
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::ConstantDivisionByZero))
        .unwrap_or_else(|| panic!("{errors:?}"));
    let span = error.span.expect("provider initializer span");
    assert_eq!(
        &provider[span.start as usize..span.end as usize],
        "I.MAX / z"
    );
    assert!(error.file.ends_with("limits.fab"), "{error:?}");

    fs::write(
        entry.with_file_name("limits.fab"),
        provider.replace("I.MAX / z", "z + 1"),
    )
    .unwrap();
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            use radix_mir::{MirConstant, MirOperand, MirStatementKind, MirValueKind};
            let functions = &lowered.validated.program().functions;
            assert!(functions.iter().any(|function| function.blocks.iter().any(|block| {
                block.statements.iter().any(|stmt| matches!(&stmt.kind,
                    MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))))))
            })), "the requested AIR initializer must lower as a folded literal");
        },
    ).unwrap_or_else(|errors| panic!("valid AIR instance did not lower: {errors:?}"));
}

#[test]
fn width_constant_package_owner_module_and_imported_constants_feed_witness() {
    let dir = test_temp_dir("width-constant-owner-environment");
    let provider = r#"import from "./offsets" offsets
const int offset = 1
@ public
fn owner_values<signed I>(I x) → bool {
    const bool limits = I.MAX ≻ I.MIN
    const bool result = limits and (offset ≡ 1) and (offsets.STEPS ≡ 2)
    return result
}
"#;
    write_package(
        dir.as_ref(),
        "width-constant-owner-environment",
        &[
            ("offsets.fab", "@ public\nconst int STEPS = 2\n"),
            ("limits.fab", provider),
            (
                "main.fab",
                "import from \"./limits\" limits\nconst int offset = 4\nmain { assert limits.owner_values<i32>(0) }\n",
            ),
        ],
    );
    let output = compile_rust_package_source(dir.as_ref());
    assert!(output.contains("let l_result: bool = true"), "{output}");
}
