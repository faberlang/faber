use super::standard_targets::{
    RecipeProfile, default_recipe_in, default_recipe_in_profile, has_default,
    require_runtime_tool_in,
};
use std::fs;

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
    for target in ["python"] {
        let embedded = embedded_with(target);
        let recipe = default_recipe_in(target, None, Some(embedded.path()))
            .expect("no error")
            .unwrap_or_else(|| panic!("{target} default"));
        assert!(
            recipe.emit_threads,
            "{target} must sweep by emitting per worker count"
        );
    }
    for (target, plugin) in [("swift", "faber-emit-swift")] {
        let message = match default_recipe_in(target, None, None) {
            Err(message) => message,
            Ok(_) => panic!("{target} default must refuse by name after the in-tree host retired"),
        };
        assert!(
            message.contains(plugin),
            "the refusal names the external plugin: {message}"
        );
    }
}

#[test]
fn a_non_standard_target_has_no_default_recipe() {
    assert!(
        default_recipe_in("native", None, None)
            .expect("no error")
            .is_none()
    );
    assert!(!has_default("native"));
    assert!(has_default("python"));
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
fn wasm_default_recipe_runs_linked_browser_glue() {
    let recipe = default_recipe_in("wasm", None, None).unwrap().unwrap();
    assert_eq!(recipe.emit.as_deref(), Some("wasm"));
    assert_eq!(recipe.extension.as_deref(), Some("wat"));
    assert_eq!(recipe.runtime_tool.as_deref(), Some("node"));
    assert_eq!(recipe.package_run.last().unwrap(), "{artifact}");
    assert!(
        recipe
            .package_run
            .iter()
            .any(|s| s.contains("instantiateFaber"))
    );
    assert!(
        recipe
            .package_run
            .iter()
            .any(|s| s.contains("seams: m.browserSeams()"))
    );
    assert!(recipe.run.iter().any(|s| s.contains("external host")));
    assert!(recipe.package_run.iter().any(|s| {
        s.contains("basename(process.argv[1]) !== 'browser.mjs'")
            && s.contains("non-browser wasm packages require an external host")
    }));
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
    fs::create_dir_all(checkout.path().join("runtime/rust")).expect("checkout runtime");
    let embedded = embedded_with("rust");
    let recipe = default_recipe_in("rust", Some(checkout.path()), Some(embedded.path()))
        .expect("no error")
        .expect("rust default");
    assert_eq!(
        recipe.runtime.as_deref(),
        Some(checkout.path().join("runtime/rust").as_path())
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
fn ts_default_recipe_refuses_in_tree_after_extraction() {
    let err = default_recipe_in("ts", None, None)
        .err()
        .expect("ts has no in-tree default after extraction");
    assert!(err.contains("faber-emit-ts"), "{err}");
}

#[test]
fn release_profile_optimizes_rust_default_recipes() {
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

    for (target, plugin) in [("c", "faber-emit-c"), ("swift", "faber-emit-swift")] {
        let err = default_recipe_in_profile(target, None, None, RecipeProfile::Correctness)
            .err()
            .unwrap_or_else(|| panic!("{target} has no in-tree default after extraction"));
        assert!(err.contains(plugin), "{err}");
    }
}

#[test]
fn go_default_is_a_plugin_product_recipe_without_runtime() {
    for profile in [RecipeProfile::Correctness, RecipeProfile::Release] {
        let recipe = default_recipe_in_profile("go", None, None, profile)
            .expect("go default")
            .expect("go recipe");
        assert_eq!(recipe.mode.as_deref(), Some("external"));
        assert_eq!(recipe.emit.as_deref(), Some("go"));
        assert_eq!(recipe.extension.as_deref(), Some("go"));
        assert!(recipe.product);
        assert_eq!(recipe.run, ["{artifact}"]);
        assert!(recipe.runtime.is_none() && recipe.build.is_empty());
        assert!(!recipe.release && !recipe.emit_threads);
    }
}
