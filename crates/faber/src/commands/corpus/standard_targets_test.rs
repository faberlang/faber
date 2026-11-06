use super::standard_targets::{default_recipe_in, has_default};
use std::fs;
use std::path::PathBuf;

#[test]
fn parses_and_compares_python_versions() {
    fn parse(version: &str) -> (u32, u32) {
        let mut parts = version.split('.').map(|part| part.parse::<u32>().unwrap());
        (parts.next().unwrap(), parts.next().unwrap())
    }
    let required = parse("3.9");
    assert!(parse("3.8") < required);
    assert_eq!(parse("3.9"), required);
    assert!(parse("3.14") > required);
}

#[test]
fn python_recipe_runs_one_interpreter_with_version_gate() {
    let recipe = default_recipe_in("python", None, None)
        .expect("python default")
        .expect("python recipe");
    assert_eq!(recipe.run[0], "python3");
    assert_eq!(recipe.run[1], "-c");
    assert!(recipe.run[2].contains("requires Python %d.%d or newer; found %d.%d"));
    assert!(recipe.run[2].contains("path=sys.argv[1]; sys.argv=sys.argv[1:]"));
}


/// An embedded-cache stand-in carrying one runtime subtree (`runtime/<name>`).
fn embedded_with(runtime: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(dir.path().join("runtime").join(runtime)).expect("runtime tree");
    dir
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
    for (target, mode) in [("roundtrip", "roundtrip"), ("mir", "mir"), ("gpu", "gpu")] {
        let recipe = default_recipe_in(target, None, None)
            .expect("no error")
            .unwrap_or_else(|| panic!("{target} default"));
        assert_eq!(recipe.mode.as_deref(), Some(mode));
        assert!(recipe.runtime.is_none());
        assert!(recipe.build.is_empty() && recipe.run.is_empty());
    }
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
