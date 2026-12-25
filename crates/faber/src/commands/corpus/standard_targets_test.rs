use super::standard_targets::{
    OPT_IN_TARGETS, RecipeProfile, STANDARD_TARGETS, default_recipe_in, default_recipe_in_profile,
    default_recipe_in_profile_with_clif, has_default, has_opt_in, opt_in_recipe,
    require_runtime_tool_in, requires_external_emitter,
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
    for target in ["python", "ts"] {
        let embedded = embedded_with(target);
        let recipe = default_recipe_in(target, None, Some(embedded.path()))
            .expect("no error")
            .unwrap_or_else(|| panic!("{target} default"));
        assert!(
            recipe.emit_threads,
            "{target} must sweep by emitting per worker count"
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
fn wasm_default_recipe_uses_checkout_host_and_falls_back_to_browser_glue() {
    let checkout = tempfile::tempdir().expect("tempdir");
    let host = checkout
        .path()
        .join("emitters/wasm/runtime/host.mjs")
        .display()
        .to_string();
    let with_checkout = default_recipe_in("wasm", Some(checkout.path()), None)
        .unwrap()
        .unwrap();
    assert_eq!(with_checkout.mode.as_deref(), Some("external"));
    assert_eq!(with_checkout.emit.as_deref(), Some("wasm"));
    assert_eq!(with_checkout.extension.as_deref(), Some("wasm"));
    assert!(with_checkout.product);
    assert_eq!(with_checkout.runtime_tool.as_deref(), Some("node"));
    assert_eq!(with_checkout.run, ["node", host.as_str(), "{artifact}"]);
    assert_eq!(
        with_checkout.package_run,
        ["node", host.as_str(), "{artifact}"]
    );

    let without_checkout = default_recipe_in("wasm", None, None).unwrap().unwrap();
    assert_eq!(without_checkout.mode.as_deref(), Some("external"));
    assert_eq!(without_checkout.emit.as_deref(), Some("wasm"));
    assert_eq!(without_checkout.extension.as_deref(), Some("wasm"));
    assert!(without_checkout.product);
    assert_eq!(without_checkout.runtime_tool.as_deref(), Some("node"));
    assert_eq!(without_checkout.run, without_checkout.package_run);
    assert_eq!(
        &without_checkout.package_run[without_checkout.package_run.len() - 2..],
        ["--", "{artifact}"]
    );
    assert!(
        without_checkout
            .package_run
            .iter()
            .any(|s| s.contains("instantiateFaber"))
    );
    assert!(
        without_checkout
            .package_run
            .iter()
            .any(|s| s.contains("seams: m.browserSeams()"))
    );
    assert!(without_checkout.package_run.iter().any(|s| {
        s.contains("basename(process.argv[1]) !== 'browser.mjs'")
            && s.contains("emitters/wasm/runtime/host.mjs")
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
    // The workspace Rust lane (`canonical`, and `rust` under `corpus-rust`)
    // carries only the runtime crate path.
    let embedded = embedded_with("rust");
    let recipe = default_recipe_in("canonical", None, Some(embedded.path()))
        .expect("no error")
        .expect("canonical default");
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
    let recipe = default_recipe_in("canonical", Some(checkout.path()), Some(embedded.path()))
        .expect("no error")
        .expect("canonical default");
    assert_eq!(
        recipe.runtime.as_deref(),
        Some(checkout.path().join("runtime/rust").as_path())
    );
}

#[test]
fn clif_uses_checkout_or_embedded_runtime_and_refuses_when_neither_exists() {
    let embedded = embedded_with("clif");
    let Err(error) = default_recipe_in("clif", None, Some(embedded.path())) else {
        panic!("clif without checkout or prebuilt archive must refuse");
    };
    assert!(error.contains("clif"), "names the target: {error}");
    assert!(
        error.contains("[targets.clif]"),
        "asks for a suite table: {error}"
    );

    // Without a checkout, a binary carrying an embedded clif runtime archive
    // falls back to the product build (`faber build -t clif`).
    let prebuilt = default_recipe_in_profile_with_clif(
        "clif",
        None,
        Some(embedded.path()),
        RecipeProfile::Correctness,
        true,
    )
    .expect("no error")
    .expect("clif prebuilt product default");
    assert_eq!(prebuilt.mode.as_deref(), Some("external"));
    assert_eq!(prebuilt.emit.as_deref(), Some("clif"));
    assert_eq!(prebuilt.extension.as_deref(), Some("o"));
    assert!(prebuilt.product);
    assert_eq!(prebuilt.run, ["{artifact}"]);
    assert!(prebuilt.runtime.is_none() && prebuilt.prepare.is_empty() && prebuilt.build.is_empty());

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
fn ts_default_is_a_node_plugin_product_recipe() {
    let recipe = default_recipe_in("ts", None, None)
        .expect("ts default")
        .expect("ts recipe");
    assert_eq!(recipe.mode.as_deref(), Some("external"));
    assert_eq!(recipe.emit.as_deref(), Some("ts"));
    assert_eq!(recipe.extension.as_deref(), Some("ts"));
    assert!(recipe.product);
    assert!(recipe.emit_threads);
    assert_eq!(recipe.runtime_tool.as_deref(), Some("node"));
    assert_eq!(recipe.run, ["node", "{artifact}"]);
    assert_eq!(recipe.package_run, ["node", "{artifact}"]);
    assert!(recipe.runtime.is_none() && recipe.build.is_empty());
    assert!(requires_external_emitter("ts"));
}

#[test]
fn release_profile_optimizes_native_default_recipes() {
    let rust_embedded = embedded_with("rust");
    for target in ["canonical", "c", "swift"] {
        let debug = default_recipe_in_profile(
            target,
            None,
            Some(rust_embedded.path()),
            RecipeProfile::Correctness,
        )
        .expect("no error")
        .unwrap_or_else(|| panic!("{target} correctness"));
        assert!(!debug.release, "{target} correctness must not set release");
        let release = default_recipe_in_profile(
            target,
            None,
            Some(rust_embedded.path()),
            RecipeProfile::Release,
        )
        .expect("no error")
        .unwrap_or_else(|| panic!("{target} release"));
        assert!(release.release, "{target} release must set release");
    }

    #[cfg(not(feature = "corpus-rust"))]
    {
        for (target, ext) in [("rust", "rs"), ("c", "c"), ("swift", "swift")] {
            let recipe = default_recipe_in(target, None, None)
                .expect("no error")
                .unwrap_or_else(|| panic!("{target} default"));
            assert_eq!(recipe.mode.as_deref(), Some("external"));
            assert_eq!(recipe.emit.as_deref(), Some(target));
            assert_eq!(recipe.extension.as_deref(), Some(ext));
            assert!(recipe.product);
            assert_eq!(recipe.run, ["{artifact}"]);
            assert!(recipe.runtime.is_none() && recipe.build.is_empty());
            assert!(requires_external_emitter(target));
        }
    }
    assert!(!requires_external_emitter("clif"));
    assert!(!requires_external_emitter("mir"));
    assert!(!requires_external_emitter("roundtrip"));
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

#[test]
fn isa_default_is_a_plugin_product_recipe_without_runtime() {
    assert!(has_default("isa"));
    assert!(requires_external_emitter("isa"));
    for (profile, expect_release) in [
        (RecipeProfile::Correctness, false),
        (RecipeProfile::Release, true),
    ] {
        let recipe = default_recipe_in_profile("isa", None, None, profile)
            .expect("isa default")
            .expect("isa recipe");
        assert_eq!(recipe.mode.as_deref(), Some("external"));
        assert_eq!(recipe.emit.as_deref(), Some("isa"));
        assert_eq!(recipe.extension.as_deref(), Some("o"));
        assert!(recipe.product);
        assert_eq!(recipe.run, ["{artifact}"]);
        assert!(recipe.runtime.is_none() && recipe.build.is_empty());
        assert_eq!(recipe.release, expect_release);
    }
}

#[test]
fn llvm_opt_in_recipe_stays_out_of_default_targets() {
    assert!(!STANDARD_TARGETS.contains(&"llvm"));
    assert!(!has_default("llvm"));
    assert!(OPT_IN_TARGETS.contains(&"llvm"));
    assert!(has_opt_in("llvm"));
    assert!(requires_external_emitter("llvm"));
    assert!(!has_opt_in("isa"));
    assert!(opt_in_recipe("isa", RecipeProfile::Correctness).is_none());
    assert!(opt_in_recipe("native", RecipeProfile::Correctness).is_none());

    for (profile, expect_release) in [
        (RecipeProfile::Correctness, false),
        (RecipeProfile::Release, true),
    ] {
        assert!(
            default_recipe_in_profile("llvm", None, None, profile)
                .expect("no error")
                .is_none(),
            "llvm must not resolve through default_recipe"
        );
        let recipe = opt_in_recipe("llvm", profile).expect("llvm opt-in recipe");
        assert_eq!(recipe.mode.as_deref(), Some("external"));
        assert_eq!(recipe.emit.as_deref(), Some("llvm"));
        assert_eq!(recipe.extension.as_deref(), Some("o"));
        assert!(recipe.product);
        assert_eq!(recipe.run, ["{artifact}"]);
        assert!(recipe.runtime.is_none() && recipe.prepare.is_empty() && recipe.build.is_empty());
        assert_eq!(recipe.release, expect_release);
    }
}

#[test]
fn load_suite_accepts_explicit_opt_in_llvm_target() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(
        dir.path().join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\n",
    )
    .expect("write corpus.toml");
    fs::write(
        dir.path().join("smoke.fab"),
        "+++ faber\nincipit {\n  scribe(\"ok\")\n}\n+++ text stdout\nok\n",
    )
    .expect("write smoke.fab");

    let suite = match super::load_suite_with_profile(dir.path(), "llvm", RecipeProfile::Correctness)
    {
        Ok(suite) => suite,
        Err(error) => panic!(
            "explicit --target llvm must load without [targets.llvm]: {}",
            error.message
        ),
    };
    assert!(suite.from_default);
    let recipe = suite.recipe.expect("llvm recipe");
    assert_eq!(recipe.mode.as_deref(), Some("external"));
    assert_eq!(recipe.emit.as_deref(), Some("llvm"));
    assert_eq!(recipe.extension.as_deref(), Some("o"));
    assert!(recipe.product);
    assert!(!recipe.release);
    assert_eq!(recipe.run, ["{artifact}"]);

    let release_suite =
        match super::load_suite_with_profile(dir.path(), "llvm", RecipeProfile::Release) {
            Ok(suite) => suite,
            Err(error) => panic!(
                "explicit --target llvm --release must load: {}",
                error.message
            ),
        };
    assert!(release_suite.recipe.expect("llvm release recipe").release);
}
