use super::*;

// ---------------------------------------------------------------------------
// Phase 1: BuildLayout path model tests (pure, no Cargo, sibling contract)
// ---------------------------------------------------------------------------

#[test]
fn build_layout_from_root_produces_sibling_debug_release_and_faber_dirs() {
    let layout = BuildLayout::from_package_root("/tmp/hello-world", "hello-world");

    assert_eq!(
        layout.package_root,
        Path::new("/tmp/hello-world").to_path_buf()
    );
    assert_eq!(
        layout.generated_crate_root,
        Path::new("/tmp/hello-world/target/faber").to_path_buf()
    );
    assert_eq!(
        layout.cargo_target_dir,
        Path::new("/tmp/hello-world/target").to_path_buf()
    );
    assert_eq!(
        layout.debug_binary,
        Path::new("/tmp/hello-world/target/debug/hello-world").to_path_buf()
    );
    assert_eq!(
        layout.release_binary,
        Path::new("/tmp/hello-world/target/release/hello-world").to_path_buf()
    );

    // Critical sibling contract: debug/release are peers of faber/, never under it
    let faber_target = layout.generated_crate_root.join("target");
    assert!(
        !layout.debug_binary.starts_with(&faber_target),
        "debug binary must not live under target/faber/target (would create nested target)"
    );
    assert!(
        !layout.release_binary.starts_with(&faber_target),
        "release binary must not live under target/faber/target"
    );
    assert_eq!(layout.binary_name(), "hello-world");
}

#[test]
fn sanitize_crate_name_handles_mixed_case_punctuation_and_digits() {
    assert_eq!(sanitize_crate_name("My Cool App!"), "my-cool-app");
    assert_eq!(sanitize_crate_name("Faber_Tool-2026"), "faber_tool-2026");
    assert_eq!(sanitize_crate_name("123pkg"), "p-123pkg");
    assert_eq!(sanitize_crate_name(""), "package");
    assert_eq!(sanitize_crate_name("___"), "package");
    assert_eq!(sanitize_crate_name("a/b\\c"), "a-b-c");
}

#[cfg(feature = "hir-rust")]
#[test]
fn discover_build_layout_supports_manifest_file_input() {
    let dir = test_temp_dir("layout-manifest-file");
    let manifest = dir.join("faber.toml");
    fs::write(
        &manifest,
        r#"
[package]
name = "Manifest-Pkg"
version = "0.2.0"
"#,
    )
    .expect("write manifest");

    let layout = discover_build_layout(&manifest).expect("discover from manifest file");
    assert_eq!(layout.binary_name(), "manifest-pkg");
    assert_eq!(layout.package_root, dir);
    assert!(layout.manifest_path.ends_with("faber.toml"));
    // still sibling even with odd casing in name
    assert!(
        layout
            .debug_binary
            .to_string_lossy()
            .ends_with("manifest-pkg")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn discover_build_layout_supports_directory_with_manifest() {
    let dir = test_temp_dir("layout-dir-manifest");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), "main {}").expect("entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "dir-pkg"
"#,
    )
    .expect("manifest");

    let layout = discover_build_layout(&dir).expect("discover from dir");
    assert_eq!(layout.binary_name(), "dir-pkg");
    assert_eq!(
        layout.generated_rust_entry,
        dir.join("target/faber/src/main.rs")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn direct_entry_file_under_manifest_uses_package_root_and_manifest_name() {
    let dir = test_temp_dir("layout-entry-parent-manifest");
    fs::create_dir_all(dir.join("src")).expect("src");
    let entry = dir.join("src/main.fab");
    fs::write(&entry, "main { print \"manifest root\" }").expect("entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "entry-parent"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");

    let spec = discover_package(&entry).expect("package discovery");
    assert_eq!(spec.source_root, dir.join("src"));
    assert_eq!(spec.entry, entry);

    let layout = discover_build_layout(&entry).expect("layout discovery");
    assert_eq!(layout.package_root, dir);
    assert_eq!(layout.binary_name(), "entry-parent");
    assert_eq!(
        layout.generated_rust_entry,
        layout.package_root.join("target/faber/src/main.rs")
    );
    assert!(
        !layout
            .generated_rust_entry
            .to_string_lossy()
            .contains("/src/target/faber/")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn direct_non_manifest_entry_under_manifest_keeps_explicit_entry() {
    let dir = test_temp_dir("layout-explicit-entry-parent-manifest");
    fs::create_dir_all(dir.join("src")).expect("src");
    let manifest_entry = dir.join("src/main.fab");
    let explicit_entry = dir.join("src/other.fab");
    fs::write(&manifest_entry, "main { print \"manifest entry\" }").expect("manifest entry");
    fs::write(&explicit_entry, "main { print \"explicit entry\" }").expect("explicit entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "entry-parent"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");

    let spec = discover_package(&explicit_entry).expect("package discovery");
    assert_eq!(spec.source_root, dir.join("src"));
    assert_eq!(spec.entry, explicit_entry);

    let output = compile_with_faber_seams(&Config::default(), &explicit_entry)
        .output
        .expect("compile explicit entry");
    let rust = match output {
        radix::module::Output::Rust(output) => output.code,
        _ => panic!("expected Rust output"),
    };
    assert!(
        rust.contains("explicit entry"),
        "compiled wrong entry:\n{rust}"
    );
    assert!(
        !rust.contains("manifest entry"),
        "compiled manifest entry instead:\n{rust}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn discover_build_layout_supports_entry_file_input_and_falls_back_to_dir_name() {
    let dir = test_temp_dir("layout-entry-no-manifest");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"x\" }").expect("entry");

    let layout = discover_build_layout(&entry).expect("discover from entry file");
    // falls back to directory name since no manifest
    let expected_name = dir.file_name().unwrap().to_string_lossy().to_string();
    assert_eq!(layout.binary_name(), sanitize_crate_name(&expected_name));
    assert!(layout.cargo_target_dir.ends_with("target"));
}

#[test]
fn build_layout_never_produces_faber_target_nested_path() {
    let layout = BuildLayout::from_package_root("/tmp/xyz", "xyz");
    let nested = layout.generated_crate_root.join("target");
    assert!(
        !layout.debug_binary.starts_with(&nested),
        "no target/faber/target path allowed"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn linked_library_emit_skips_entry_file_layouts_without_manifest() {
    let dir = test_temp_dir("linked-library-no-manifest");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"no manifest\" }").expect("entry");

    let deps = radix::program::artifact_plan::native_library_deps(&dir)
        .expect("entry-file layouts without manifest should not require native deps");
    assert!(deps.is_empty());

    let layout = discover_build_layout(&entry).expect("layout");
    let linked =
        super::library_link::emit_linked_library_crates(&layout.package_root, &layout, None)
            .expect("entry-file layouts without manifest should not require native deps");

    assert_eq!(linked, [] as [super::library_link::LinkedLibraryCrate; 0]);
}

// ---------------------------------------------------------------------------
// Phase 2: Generated crate writer tests (no Cargo invocation)
// ---------------------------------------------------------------------------

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn emit_generated_crate_writes_cargo_toml_and_main_rs_under_target_faber() {
    // The runtime is a path dependency on the named repository root.
    let pkg = test_temp_dir("emit-writer");
    let support_root = pkg.join("support-root");
    super::runtime_sources::set_path_override_for_test(Some(support_root.clone()));
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(pkg.join("src/main.fab"), r#"main { print "writer test" }"#).expect("entry");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "emit-test"
version = "0.3.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");

    let layout = discover_build_layout(&pkg).expect("layout");
    let compile_result = compile_with_faber_seams(&Config::default(), &pkg);
    assert!(compile_result.success(), "compile should succeed");
    let code = match &compile_result.output {
        Some(radix::module::Output::Rust(r)) => r.code.clone(),
        _ => panic!("expected rust output"),
    };

    let written = emit_generated_crate(
        &layout,
        &code,
        Some(&read_manifest(&layout.manifest_path).unwrap()),
    )
    .expect("emit");

    assert_eq!(written, layout.generated_crate_root);
    assert!(layout.generated_cargo_manifest.exists());
    assert!(layout.generated_rust_entry.exists());

    let cargo_toml = fs::read_to_string(&layout.generated_cargo_manifest).expect("read cargo");
    assert!(cargo_toml.contains("name = \"emit-test\""));
    assert!(cargo_toml.contains("edition = \"2021\""));
    assert!(cargo_toml.contains("0.3.0"));
    assert!(cargo_toml.contains("[dependencies]"));
    assert!(cargo_toml.contains("package = \"faber\""));
    assert!(cargo_toml.contains(&support_root.join("runtime/rust").display().to_string()));
    assert!(!cargo_toml.contains("git = "));
    assert!(!cargo_toml.contains("norma = { path = "));
    assert!(!cargo_toml.contains("tokio = { version = "));

    let main_rs = fs::read_to_string(&layout.generated_rust_entry).expect("read main");
    assert!(main_rs.contains("Generated by faber build"));
    assert!(main_rs.contains("writer test")); // from the source string

    // No nested target created by the writer
    assert!(!layout.generated_crate_root.join("target").exists());
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_runtime_plan_keeps_runtime_only_routes_hostless() {
    let pkg = test_temp_dir("runtime-plan-runtime-only");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "runtime-plan-runtime-only"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        r#"main { let string body ← call 'runtime:echo' ("ok") ↦ string print body }"#,
    )
    .expect("entry");

    let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");

    assert!(plan.non_runtime_routes.is_empty());
    assert!(plan.host.is_none());
    assert!(!plan.needs_tokio);
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_runtime_plan_inline_ad_leaf_needs_no_host() {
    // core-norma N2: solum:lege is the shared fs leaf. Inline ad without
    // [target.rust] host must plan; LeafDispatch answers at runtime.
    let pkg = test_temp_dir("runtime-plan-builtin-hostless");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "runtime-plan-builtin-hostless"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        r#"main { let string body ← call 'solum:lege' ("data.txt") ↦ string print body }"#,
    )
    .expect("entry");

    let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");

    assert_eq!(
        plan.non_runtime_routes.iter().cloned().collect::<Vec<_>>(),
        vec!["solum:lege".to_owned()]
    );
    assert!(plan.host.is_none());
    assert!(
        package_host_selection_diagnostic(&plan, &pkg.join("faber.toml")).is_none(),
        "solum:* is the shared fs leaf, not a host-required route"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_runtime_plan_served_route_needs_no_host() {
    // A3/U4: a route served by a Faber `@ ad` handler is tier 1, so it is
    // never host-required — the D8.1 test seam serves `solum:lege` itself.
    let pkg = test_temp_dir("runtime-plan-served-route");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "runtime-plan-served-route"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "@ answer 'solum:lege'\nfn lege(string via) → string {\n    return via\n}\n\nmain { let string body ← call 'solum:lege' (\"data.txt\") ↦ string print body }\n",
    )
    .expect("entry");

    let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");

    assert!(
        plan.non_runtime_routes.is_empty(),
        "served route must not be host-required: {:?}",
        plan.non_runtime_routes
    );
    assert!(package_host_selection_diagnostic(&plan, &pkg.join("faber.toml")).is_none());
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_runtime_plan_requires_host_for_host_only_routes() {
    // Host-only (not builtin) routes still require [target.rust] host.
    let pkg = test_temp_dir("runtime-plan-host-required");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "runtime-plan-host-required"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        r#"main { let string body ← call 'ignotum:route' ("x") ↦ string print body }"#,
    )
    .expect("entry");

    let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");

    assert_eq!(
        plan.non_runtime_routes.iter().cloned().collect::<Vec<_>>(),
        vec!["ignotum:route".to_owned()]
    );
    assert!(plan.host.is_none());
    let diagnostic = package_host_selection_diagnostic(&plan, &pkg.join("faber.toml"))
        .expect("missing host selection diagnostic");
    assert!(
        diagnostic_has_id(&diagnostic, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&diagnostic, "issue", "package_host_selection_required")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_runtime_plan_collects_library_ad_routes_without_host() {
    // Dual-backend honesty (S1-U3): norma-wrapped ad must appear in
    // non_runtime_routes. tempus:dormiet is the shared clock leaf, so a
    // hostless package using it plans without a host provider.
    let pkg = test_temp_dir("runtime-plan-library-tempus");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "runtime-plan-library-tempus"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        r#"
import from "norma:time" time

main {
  time.sleep(0)
}
"#,
    )
    .expect("entry");

    let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");

    assert!(
        plan.non_runtime_routes.contains("tempus:dormiet"),
        "library-expanded ad must be collected (got {:?})",
        plan.non_runtime_routes
    );
    assert!(plan.host.is_none());
    assert!(
        package_host_selection_diagnostic(&plan, &pkg.join("faber.toml")).is_none(),
        "tempus:* is the shared clock leaf, not a host-required route"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn package_runtime_plan_selects_faber_and_tokio_without_text_sniff() {
    // Phase 3: Cargo runtime deps must come from HIR/plan facts, never
    // `rust_code.contains("faber::")` / `contains("tokio::")`.
    let pkg = test_temp_dir("runtime-plan-no-text-sniff");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "runtime-plan-no-text-sniff"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        r#"main async { let string body ← call 'runtime:echo' ("ok") ↦ string print body }"#,
    )
    .expect("entry");

    let layout = discover_build_layout(&pkg).expect("layout");
    let package = analyze_with_faber_seams(&Config::default(), &pkg).expect("analyze");
    let artifact = radix::program::artifact_plan::plan_package(&package, Target::HirRust);
    assert!(
        artifact.has_runtime_dependency("rust:runtime:faber"),
        "artifact plan must list faber runtime"
    );
    assert!(
        artifact.has_runtime_dependency("rust:runtime:tokio"),
        "async entry must plan tokio runtime node"
    );

    let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");
    assert!(plan.needs_faber);
    assert!(plan.needs_tokio);

    let compile_result = compile_with_faber_seams(&Config::default(), &pkg);
    assert!(compile_result.success(), "compile should succeed");
    let code = match &compile_result.output {
        Some(radix::module::Output::Rust(r)) => r.code.clone(),
        _ => panic!("expected rust output"),
    };
    // Emit uses the plan, not a text scan of `code`.
    emit_generated_crate_with_runtime_plan(
        &layout,
        &code,
        Some(&read_manifest(&layout.manifest_path).unwrap()),
        &plan,
    )
    .expect("emit");
    let cargo_toml = fs::read_to_string(&layout.generated_cargo_manifest).expect("read cargo");
    assert!(cargo_toml.contains("faber = { package = \"faber\""));
    assert!(cargo_toml.contains("tokio = { version = "));
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn package_runtime_plan_drives_tokio_dependency_without_source_scan() {
    let pkg = test_temp_dir("runtime-plan-async-entry");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "runtime-plan-async-entry"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        r#"main async { let string body ← call 'runtime:echo' ("ok") ↦ string print body }"#,
    )
    .expect("entry");

    let layout = discover_build_layout(&pkg).expect("layout");
    let compile_result = compile_with_faber_seams(&Config::default(), &pkg);
    assert!(compile_result.success(), "compile should succeed");
    let code = match &compile_result.output {
        Some(radix::module::Output::Rust(r)) => r.code.clone(),
        _ => panic!("expected rust output"),
    };
    let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");
    assert!(plan.needs_tokio);

    emit_generated_crate_with_runtime_plan(
        &layout,
        &code,
        Some(&read_manifest(&layout.manifest_path).unwrap()),
        &plan,
    )
    .expect("emit");
    let cargo_toml = fs::read_to_string(&layout.generated_cargo_manifest).expect("read cargo");

    assert!(cargo_toml.contains("tokio = { version = "));
    assert!(!cargo_toml.contains("faber-host-macos-arm64"));
    assert!(!cargo_toml.contains("../radix/hosts/macos-arm64"));
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn emit_generated_crate_works_without_manifest_using_fallback_name() {
    let pkg = test_temp_dir("emit-no-manifest");
    let entry = pkg.join("main.fab");
    fs::write(&entry, "main {}").expect("entry");

    let layout = discover_build_layout(&entry).expect("layout");
    // Directly test the emit path with dummy code (no real compile needed for writer coverage)
    let dummy = "fn main(){}";
    let _ = emit_generated_crate(&layout, dummy, None).expect("emit fallback");

    let cargo = fs::read_to_string(&layout.generated_cargo_manifest).expect("cargo");
    assert!(cargo.contains(&format!("name = \"{}\"", layout.binary_name())));
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_host_routes_fail_closed_with_and_without_native_host() {
    // The native host route and its providers were dropped (single-repo-
    // development Q3): a package that uses a host-required route
    // (`ignotum:route`) must fail at plan time whether or not
    // `[target.rust] host = "native"` is set, while the manifest line
    // itself still parses. `solum:*` is the shared fs leaf and is not
    // host-required (core-norma N2).
    for (label, target_rust, expected_id, issue) in [
        (
            "package-host-route-hostless",
            "",
            DiagnosticId::PackageBuildFailed,
            "package_host_selection_required",
        ),
        (
            "package-host-route-native",
            "\n[target.rust]\nhost = \"native\"\n",
            DiagnosticId::PackageFeatureNotYet,
            "host_provider_unsupported",
        ),
    ] {
        let pkg = test_temp_dir(label);
        fs::create_dir_all(pkg.join("src")).expect("create src");
        fs::write(
            pkg.join("faber.toml"),
            format!(
                "[package]\nname = \"{label}\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n{target_rust}"
            ),
        )
        .expect("write manifest");
        fs::write(
            pkg.join("src/main.fab"),
            r#"main { let string body ← call 'ignotum:route' ("x") ↦ string print body }"#,
        )
        .expect("write entry");

        let plan = runtime_plan_with_faber_seams(&Config::default(), &pkg).expect("runtime plan");
        assert_eq!(
            plan.host.is_some(),
            !target_rust.is_empty(),
            "{label}: host policy must still parse"
        );
        let diagnostic = package_host_selection_diagnostic(&plan, &pkg.join("faber.toml"))
            .unwrap_or_else(|| panic!("{label}: host route must fail closed at plan time"));
        assert!(
            diagnostic_has_id(&diagnostic, expected_id)
                && diagnostic_has_arg(&diagnostic, "issue", issue),
            "{label}: expected {expected_id:?} ({issue}), got {diagnostic:?}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn generated_package_norma_json_facade_defers_runtime_codec() {
    let pkg = test_temp_dir("package-norma-json-formal-facade");
    let entry = pkg.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json" json

main {
    do {
        let json duplicate ← json.parse("{\"id\": 1, \"id\": 2}")
        print duplicate
    }
    catch err {
        print "duplicate rejected"
    }

    do {
        let json unicode ← json.parse("{\"music\": \"\\uD834\\uDD1E\"}")
        print json.stringify(unicode)
    }
    catch err {
        print err
    }
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "compile should succeed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("pub mod json"));
    assert!(output.code.contains("fn parse"));
    assert!(output.code.contains("fn stringify"));
    assert!(output.code.contains("crate::json::solve::parse"));
    assert!(output.code.contains("crate::json::serialize::stringify"));
    assert!(output.code.contains("pub mod solve"));
    assert!(output.code.contains("pub mod serialize"));
    assert!(output.code.contains("fn parse_value"));
    assert!(output.code.contains("fn encode"));
    assert!(
        !output
            .code
            .contains("deferred pending runtime codec dispatch")
    );
    assert!(!output.code.contains("faber::Json::parse"));
    assert!(!output.code.contains(".to_wire()"));
    assert!(
        !output
            .code
            .contains("non-BMP \\\\u escapes not yet supported")
    );
    assert!(!output.code.contains("out.pone"));
}

const WEB4_SPAN_SOURCE: &str = r"@ public
class Span {
    let int low
    let int high
    fn middle() → f64 { return (self.low + self.high) ÷ 2 }
}
";

fn web4_library_package(label: &str) -> TestDir {
    let pkg = test_temp_dir(label);
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        r#"[package]
name = "web4-lib"
version = "0.1.0"
edition = "balbus"

[library]
provider = "web4lib"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[locale]
locale = "en"
"#,
    )
    .expect("manifest");
    fs::write(pkg.join("src/span.fab"), WEB4_SPAN_SOURCE).expect("source");
    pkg
}

/// Emit `entry` through the production plan + snapshot path and return the layout.
#[cfg(feature = "hir-rust")]
fn web4_emit_crate(entry: &Path) -> (BuildLayout, super::RustRuntimePlan, String) {
    let plan = runtime_plan_with_faber_seams(&Config::default(), entry).expect("runtime plan");
    let code = compile_package_rust_code(entry);
    let layout = discover_build_layout(entry).expect("layout");
    let meta = layout
        .manifest_path
        .exists()
        .then(|| read_manifest(&layout.manifest_path).expect("manifest"));
    emit_generated_crate_with_runtime_plan(&layout, &code, meta.as_ref(), &plan).expect("emit");
    (layout, plan, code)
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn web4_lib_kind_package_emits_a_library_crate() {
    let pkg = web4_library_package("web4-lib-kind");
    let (layout, plan, code) = web4_emit_crate(&pkg);
    assert!(
        plan.is_library_crate(),
        "build.kind = \"lib\" plans a library crate"
    );
    let src = layout.generated_crate_root.join("src");
    assert!(src.join("lib.rs").is_file(), "library crate root is lib.rs");
    assert!(!src.join("main.rs").exists(), "no bin root for a library");
    assert!(!code.contains("fn main"), "a library crate carries no main");
    let lib_rs = fs::read_to_string(src.join("lib.rs")).expect("lib.rs");
    assert!(lib_rs.contains("pub struct Span"), "public item is exposed");
    // Exact-integer helpers live in the `faber` crate: the module calls them
    // and carries no copy.
    assert!(
        lib_rs.contains("faber::exact::add(") && !lib_rs.contains("fn __faber_int"),
        "module calls faber::exact"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn web4_manifestless_file_without_entry_point_emits_a_library_crate() {
    let pkg = test_temp_dir("web4-no-main");
    let file = pkg.join("span.fab");
    fs::write(&file, WEB4_SPAN_SOURCE).expect("source");
    let (layout, plan, _code) = web4_emit_crate(&file);
    assert!(
        plan.is_library_crate(),
        "a file with no entry point plans a library"
    );
    let src = layout.generated_crate_root.join("src");
    assert!(src.join("lib.rs").is_file());
    assert!(!src.join("main.rs").exists());
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn web4_file_with_entry_point_stays_a_binary_crate() {
    let pkg = test_temp_dir("web4-with-main");
    let file = pkg.join("hello.fab");
    fs::write(&file, "main {\n    print \"hi\"\n}\n").expect("source");
    let (layout, plan, _code) = web4_emit_crate(&file);
    assert!(!plan.is_library_crate());
    let src = layout.generated_crate_root.join("src");
    assert!(src.join("main.rs").is_file());
    assert!(!src.join("lib.rs").exists());
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "builds generated Rust; run with ignored integration checks"]
fn web4_lib_kind_package_cargo_builds_to_an_rlib() {
    let pkg = web4_library_package("web4-lib-cargo");
    let (layout, _plan, _code) = web4_emit_crate(&pkg);
    let artifact = super::invoke_cargo_build_library(&layout, false).expect("cargo build lib");
    assert!(artifact.is_file(), "missing {}", artifact.display());
    assert_eq!(
        artifact.file_name().and_then(|name| name.to_str()),
        Some("libweb4_lib.rlib")
    );
}
