//! Reference-suite discovery regressions: the loader's manifest-to-cases phase over the real
//! tracked `corpus/reference` suite.
//!
//! One untagged case under a `[domains]` table aborts the whole suite load for every target
//! with `CONFIG` (`<case>: case has no category`), before any case runs. `discover_suite` is
//! exactly that phase — it resolves no recipe and needs no toolchain — so completing it for a
//! target proves the walk that aborted the suite now reaches every case for that target.

use super::discover_suite;
use std::path::{Path, PathBuf};

/// The repository root holding `corpus/`: this crate's manifest directory, two levels down.
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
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
