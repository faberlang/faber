//! Reference-suite discovery regressions: the loader's manifest-to-cases phase over the real
//! tracked `corpus/reference` suite.
//!
//! One untagged case under a `[domains]` table aborts the whole suite load for every target
//! with `CONFIG` (`<case>: case has no category`), before any case runs. `discover_suite` is
//! exactly that phase — it resolves no recipe and needs no toolchain — so completing it for a
//! target proves the walk that aborted the suite now reaches every case for that target.

use super::{discover_suite, load_suite, order_case_paths};
use std::path::{Path, PathBuf};

/// The repository root holding `corpus/`: this crate's manifest directory, two levels down.
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn benchmark_order_is_opt_in_and_reverses_the_sorted_paths() {
    let mut paths = [PathBuf::from("c"), PathBuf::from("a"), PathBuf::from("b")];
    order_case_paths(&mut paths, false);
    assert_eq!(
        paths,
        [PathBuf::from("a"), PathBuf::from("b"), PathBuf::from("c")]
    );
    order_case_paths(&mut paths, true);
    assert_eq!(
        paths,
        [PathBuf::from("c"), PathBuf::from("b"), PathBuf::from("a")]
    );
}

#[test]
fn reference_suite_discovery_completes_on_every_corpus_target() {
    let suite = repo_root().join("corpus/reference");
    for target in ["ts", "go", "rust", "python", "swift", "c"] {
        let discovered = discover_suite(&suite, target)
            .unwrap_or_else(|error| panic!("{target}: discovery failed: {error}"));
        assert!(
            !discovered.cases.is_empty(),
            "{target}: discovery found no cases"
        );
    }
}

#[test]
fn reference_typescript_recipe_loads_cases() {
    let suite = repo_root().join("corpus/reference");
    let loaded =
        load_suite(&suite, "ts").unwrap_or_else(|error| panic!("ts: suite load failed: {error}"));
    assert!(!loaded.cases.is_empty(), "ts: no cases loaded");
    let recipe = loaded.recipe.expect("ts recipe");
    assert!(recipe.product);
    assert_eq!(recipe.emit.as_deref(), Some("ts"));
    assert_eq!(recipe.extension.as_deref(), Some("ts"));
    assert_eq!(recipe.package_run, ["node", "{artifact}"]);
}

#[test]
fn reference_c_recipe_loads_cases() {
    let suite = repo_root().join("corpus/reference");
    let loaded = load_suite(&suite, "c").unwrap_or_else(|error| panic!("c suite load: {error}"));
    assert!(!loaded.cases.is_empty());
    let recipe = loaded.recipe.expect("c recipe");
    assert!(recipe.product);
    assert_eq!(recipe.emit.as_deref(), Some("c"));
    assert_eq!(recipe.extension.as_deref(), Some("c"));
    assert_eq!(recipe.run, ["{artifact}"]);
    assert!(!recipe.emit_threads);
}

#[test]
fn the_host_lane_coordinate_case_is_discovered_with_its_table_category() {
    let suite = repo_root().join("corpus/reference");
    let discovered = discover_suite(&suite, "clif-jit")
        .unwrap_or_else(|error| panic!("clif-jit: discovery failed: {error}"));
    assert!(
        discovered.domains.is_some(),
        "the reference suite declares a [domains] table"
    );
    let case = discovered
        .cases
        .iter()
        .find(|case| case.id == "concept/host-lane-launch/coordinate-value.fab")
        .expect("the host-lane coordinate case is discovered");
    assert_eq!(case.category.as_deref(), Some("loop"));
    assert_eq!(case.domain.as_deref(), Some("control"));
}
