use super::standard_targets::{
    RecipeProfile, default_recipe_in, default_recipe_in_profile, has_default,
    require_runtime_tool_in,
};
use std::fs;
use std::path::PathBuf;

#[test]
fn python_recipe_declares_its_interpreter_requirement_as_data() {
    let recipe = default_recipe_in("python", None, None)
        .expect("python default")
        .expect("python recipe");
    let requirement = recipe
        .interpreter_requirement
        .expect("python interpreter requirement");
    assert_eq!(requirement.program, "python3");
    assert_eq!(requirement.minimum_version, "3.9");
    assert_eq!(requirement.target_label, "faber python target");
    assert_eq!(recipe.run, ["python3", "{source}"]);
}

/// An embedded-cache stand-in carrying one runtime subtree (`runtime/<name>`).
fn embedded_with(runtime: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(dir.path().join("runtime").join(runtime)).expect("runtime tree");
    dir
}

#[test]
fn emitted_host_default_recipes_fix_the_worker_count_at_emit() {
    for target in ["python", "c", "go", "ts", "swift"] {
        let embedded = embedded_with(target);
        let recipe = default_recipe_in(target, None, Some(embedded.path()))
            .expect("no error")
            .unwrap_or_else(|| panic!("{target} default"));
        assert!(
            recipe.emit_threads,
            "{target} must sweep by emitting per worker count"
        );
    }
    let wasm_embedded = embedded_with("wasm");
    let wasm = default_recipe_in("wasm", None, Some(wasm_embedded.path()))
        .expect("no error")
        .expect("wasm default");
    assert!(
        !wasm.emit_threads,
        "a recipe whose artifact does not bake the count keeps the run argv flag"
    );
    let message = match default_recipe_in("wasm", None, None) {
        Err(message) => message,
        Ok(_) => panic!("wasm without its host runtime must refuse by name"),
    };
    assert!(
        message.contains("runtime/wasm"),
        "the refusal names the missing tree: {message}"
    );
}

#[test]
fn a_non_standard_target_has_no_default_recipe() {
    assert!(
        default_recipe_in("native", None, None)
            .expect("no error")
            .is_none()
    );
    assert!(!has_default("native"));
    assert!(has_default("go"));
}

#[test]
fn standard_mode_targets_carry_only_their_mode() {
    for (target, mode) in [("roundtrip", "roundtrip"), ("mir", "mir")] {
        let recipe = default_recipe_in(target, None, None)
            .expect("no error")
            .unwrap_or_else(|| panic!("{target} default"));
        assert_eq!(recipe.mode.as_deref(), Some(mode));
        assert!(recipe.runtime.is_none());
        assert!(recipe.build.is_empty() && recipe.run.is_empty());
    }
}

#[test]
fn wasm_default_recipe_assembles_then_runs_on_the_repository_node_host() {
    let embedded = embedded_with("wasm");
    let recipe = default_recipe_in("wasm", None, Some(embedded.path()))
        .expect("no error")
        .expect("wasm default");
    assert_eq!(recipe.runtime_tool.as_deref(), Some("node"));
    assert_eq!(recipe.emit.as_deref(), Some("wasm-text"));
    assert_eq!(recipe.build, ["wat2wasm", "{source}", "-o", "{artifact}"]);
    assert_eq!(recipe.run, ["node", "{runtime}/host.mjs", "{artifact}"]);
    assert!(
        recipe.mode.is_none(),
        "wasm cases must execute, not stop at build"
    );
}

#[test]
fn missing_wasm_runtime_refuses_by_the_runtime_name() {
    let empty_path = tempfile::tempdir().expect("empty PATH directory");
    let path = std::env::join_paths([empty_path.path()]).expect("PATH value");
    let error = require_runtime_tool_in("wasmtime", Some(&path))
        .expect_err("missing wasmtime must refuse before running cases");
    assert!(
        error.contains("wasmtime"),
        "diagnostic names runtime: {error}"
    );
    assert!(
        error.contains("not found on PATH"),
        "named refusal: {error}"
    );
}

#[test]
fn the_embedded_cache_serves_runtimes_the_checkout_cannot() {
    // A `go` default with no checkout resolves the runtime from the embedded
    // cache tree, absolute, with the emit/build/run shape of the full suite.
    let embedded = embedded_with("go");
    let recipe = default_recipe_in("go", None, Some(embedded.path()))
        .expect("no error")
        .expect("go default");
    assert_eq!(
        recipe.runtime.as_deref(),
        Some(embedded.path().join("runtime/go").as_path())
    );
    assert_eq!(recipe.emit.as_deref(), Some("go"));
    assert_eq!(recipe.build.first().map(String::as_str), Some("go"));
    assert!(recipe.files.contains_key(&PathBuf::from("go.mod")));
    assert!(recipe.run == ["{artifact}"]);

    // The Rust lanes carry only the runtime crate path.
    let embedded = embedded_with("rust");
    let recipe = default_recipe_in("rust", None, Some(embedded.path()))
        .expect("no error")
        .expect("rust default");
    assert_eq!(
        recipe.runtime.as_deref(),
        Some(embedded.path().join("runtime/rust").as_path())
    );
    assert!(recipe.emit.is_none() && recipe.build.is_empty());
}

#[test]
fn the_checkout_is_preferred_over_the_embedded_cache() {
    let checkout = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(checkout.path().join("runtime/go")).expect("checkout runtime");
    let embedded = embedded_with("go");
    let recipe = default_recipe_in("go", Some(checkout.path()), Some(embedded.path()))
        .expect("no error")
        .expect("go default");
    assert_eq!(
        recipe.runtime.as_deref(),
        Some(checkout.path().join("runtime/go").as_path())
    );
}

#[test]
fn clif_needs_the_checkout_and_says_so_without_one() {
    let embedded = embedded_with("clif");
    let Err(error) = default_recipe_in("clif", None, Some(embedded.path())) else {
        panic!("clif is not embedded away from a checkout");
    };
    assert!(error.contains("clif"), "names the target: {error}");
    assert!(
        error.contains("[targets.clif]"),
        "asks for a suite table: {error}"
    );

    // With a checkout the recipe pins both checkout-only assets absolutely.
    let checkout = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(checkout.path().join("runtime/clif")).expect("clif runtime");
    let recipe = default_recipe_in("clif", Some(checkout.path()), None)
        .expect("no error")
        .expect("clif default");
    assert_eq!(
        recipe.runtime.as_deref(),
        Some(checkout.path().join("runtime/clif").as_path())
    );
    let link = checkout
        .path()
        .join("scripta/clif-link")
        .display()
        .to_string();
    assert_eq!(
        recipe.build.first().map(String::as_str),
        Some(link.as_str())
    );
    assert!(recipe.prepare.contains(&"{runtime}/Cargo.toml".to_owned()));
}

#[test]
fn ts_recipe_compiles_the_esm_runtime_and_its_source_extensions() {
    let checkout = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(checkout.path().join("runtime/typescript")).expect("ts runtime");
    let recipe = default_recipe_in("ts", Some(checkout.path()), None)
        .expect("no error")
        .expect("ts default");
    let build = recipe.build.join(" ");
    assert!(
        build.contains("--module nodenext"),
        "the ESM runtime needs a module mode that admits `import.meta`: {build}"
    );
    assert!(
        build.contains("--allowImportingTsExtensions")
            && build.contains("--rewriteRelativeImportExtensions"),
        "the runtime's `.ts` imports need both extension flags: {build}"
    );
    assert!(
        recipe.build.last().map(String::as_str) == Some("{source}"),
        "the case source stays the compiled input: {build}"
    );
}

#[test]
fn release_profile_optimizes_rust_c_and_swift_default_recipes() {
    let rust_embedded = embedded_with("rust");
    let rust_debug = default_recipe_in_profile(
        "rust",
        None,
        Some(rust_embedded.path()),
        RecipeProfile::Correctness,
    )
    .expect("no error")
    .expect("rust correctness");
    assert!(!rust_debug.release);
    let rust_release = default_recipe_in_profile(
        "rust",
        None,
        Some(rust_embedded.path()),
        RecipeProfile::Release,
    )
    .expect("no error")
    .expect("rust release");
    assert!(rust_release.release);

    let c_embedded = embedded_with("c");
    let c_debug = default_recipe_in_profile(
        "c",
        None,
        Some(c_embedded.path()),
        RecipeProfile::Correctness,
    )
    .expect("no error")
    .expect("c correctness");
    assert!(
        c_debug
            .build
            .iter()
            .any(|arg| arg.starts_with("-fsanitize=")),
        "correctness C recipe keeps sanitizers: {:?}",
        c_debug.build
    );
    assert_eq!(c_debug.run.first().map(String::as_str), Some("env"));

    let c_release =
        default_recipe_in_profile("c", None, Some(c_embedded.path()), RecipeProfile::Release)
            .expect("no error")
            .expect("c release");
    assert!(c_release.release);
    assert!(
        c_release.build.iter().any(|arg| arg == "-O2"),
        "release C recipe passes -O2: {:?}",
        c_release.build
    );
    assert!(
        !c_release
            .build
            .iter()
            .any(|arg| arg.starts_with("-fsanitize=")),
        "release C recipe strips sanitizers: {:?}",
        c_release.build
    );
    assert_eq!(c_release.run, ["{artifact}"]);

    let swift_embedded = embedded_with("swift");
    let swift_release = default_recipe_in_profile(
        "swift",
        None,
        Some(swift_embedded.path()),
        RecipeProfile::Release,
    )
    .expect("no error")
    .expect("swift release");
    assert!(swift_release.release);
    assert!(swift_release.prepare.iter().any(|arg| arg == "-O"));
    assert!(swift_release.build.iter().any(|arg| arg == "-O"));
}
