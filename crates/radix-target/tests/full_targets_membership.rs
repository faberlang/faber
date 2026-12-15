//! Full-targets membership ratchet (defect-audit B6-T2 / design note).
//!
//! The four public consumer manifests' `full-targets` lists are hand-kept Cargo
//! state: rustc cannot see them, so their agreement with the [`Target`]
//! home is checked here, not trusted. A manifest list that drifts — a
//! renamed feature, a dropped entry, a copy-pasted extra — fails this
//! test with the drifted set in the message.
//!
//! The expected set derives from the home, per the unit law:
//! `Target::ALL.filter_map(required_feature)` (one entry per gated
//! variant, deduplicated) ∪ the infra feature every full build
//! needs (`device`). The home cannot drift from
//! this derivation: [`Target::ALL`] is pinned to the variant domain by
//! the crate's exhaustive-match anchor, and `required_feature` is
//! fail-closed (B6-T1).
//!
//! Named exceptions, each Cargo-irreducible and carried with its reason:
//!
//! - `mir-fmir` (every consumer): the packaged MIR lane's Cargo feature is
//!   still declared by the consumers even though it backs no `Target` row, so
//!   no derivation yields it. The audit's "1 feature forward" residual.
//! - `kir-amdgcn` (`faber` only): the product CLI's AMD KIR lane (the
//!   `radix-kir-llvm` AMDGCN/NVPTX printer). The `Target` home keeps the AMD
//!   row ungated (`MirAmd.required_feature()` is `None`: its emitter leaf is
//!   deleted and an AMD launch goes only through KIR), so no derivation
//!   yields the feature; it was created as a `faber` feature and joined the
//!   `faber` `full-targets` when the printer moved to `radix-kir-llvm`
//!   (e65ae6942c). [`FABER_ONLY_INFRA_FEATURES`] adds it to the `faber`
//!   expectation alone; it drifting into any other list still fails the
//!   ratchet.
//! - `lir` is the LIR serialization and lowering feature in the module, façade and product CLI.
//! - `run` (`faber` only): the product CLI's default run engine feature (CLIF and device host).
//!
//! `exempla` is the deliberate exception outside this check: its
//! `full-targets` is a different 14-entry universe (corpus/matrix lanes —
//! `roundtrip`, `gpu`; no `haskell`/`fhir`/`wgsl`/`amd`), recorded by the
//! audit as tooling's own subset, not a consumer of the uniform set.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use radix_target::Target;

/// The four public consumer manifests, relative to this crate.
const CONSUMERS: &[(&str, &str)] = &[
    ("radix", "../radix/Cargo.toml"),
    ("radix-module", "../radix-module/Cargo.toml"),
    ("radix-program", "../radix-program/Cargo.toml"),
    ("faber", "../faber/Cargo.toml"),
];

/// Infra features every full build needs; not derived from any `Target`.
const INFRA_FEATURES: &[&str] = &["device"];

/// Infra features only the `faber` product manifest carries (see module
/// docs); not derived from any `Target`.
const FABER_ONLY_INFRA_FEATURES: &[&str] = &["kir-amdgcn"];

/// Gated `Target` features that are deliberately absent from every
/// `full-targets` list (see module docs); a drift into a list fails the
/// ratchet like any other.
const DEFAULT_OFF_FEATURES: &[&str] = &[];

/// FMIR admission feature, carried by every consumer (see module docs).
const FMIR_ADMISSION: &str = "mir-fmir";

/// The `full-targets` set a consumer must declare, derived from the home.
fn expected_full_targets(consumer: &str) -> BTreeSet<&'static str> {
    let mut expected: BTreeSet<&'static str> = Target::ALL
        .iter()
        .filter_map(|target| target.required_feature())
        .filter(|feature| !DEFAULT_OFF_FEATURES.contains(feature))
        .collect();
    expected.extend(INFRA_FEATURES.iter().copied());
    expected.insert(FMIR_ADMISSION);
    if matches!(consumer, "radix" | "radix-module" | "faber") {
        expected.insert("lir");
    }
    if consumer == "faber" {
        expected.extend(FABER_ONLY_INFRA_FEATURES.iter().copied());
        // The product CLI's default run engine is `run` (CLIF and device host).
        expected.insert("run");
    }
    expected
}

/// Parse the `full-targets` array out of a manifest into its quoted
/// entries. Panics on a missing key or array — a manifest that drops or
/// renames the list fails the ratchet, which is the point. The key is
/// anchored to line start: `default = ["full-targets"]` precedes it in
/// every consumer manifest.
fn full_targets_entries<'a>(text: &'a str, manifest: &Path) -> Vec<&'a str> {
    let key = text.find("\nfull-targets").unwrap_or_else(|| {
        panic!(
            "no `full-targets` key in consumer manifest {}",
            manifest.display()
        )
    });
    let open = key
        + text[key..]
            .find('[')
            .unwrap_or_else(|| panic!("`full-targets` has no `[` in {}", manifest.display()));
    let close = open
        + text[open..]
            .find(']')
            .unwrap_or_else(|| panic!("`full-targets` has no `]` in {}", manifest.display()));
    // Entries are plain quoted strings; odd split segments are the
    // contents between quotes.
    text[open + 1..close]
        .split('"')
        .skip(1)
        .step_by(2)
        .collect()
}

#[test]
fn consumer_full_targets_lists_match_the_target_home() {
    let crates = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    assert!(!crates.join("../../private/radix-cli/Cargo.toml").exists());
    for (name, relative) in CONSUMERS {
        let manifest = crates.join(relative);
        let text = fs::read_to_string(&manifest)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", manifest.display()));
        let actual: BTreeSet<&str> = full_targets_entries(&text, &manifest).into_iter().collect();
        let expected = expected_full_targets(name);
        assert_eq!(
            actual,
            expected,
            "`{name}` full-targets drifted from the Target home; the \
             ratchet law and its named exceptions live in this file's \
             module docs ({})",
            manifest.display()
        );
    }
}
