use super::*;
use crate::read_observer::{Kind, Observer};
use radix_ir_cache::ir_cache::{
    BlobReadOutcome, CommitOutcome, DerivationKey, EntryMetadata, GenerationManifest, HirInitMode,
    InputCaptureContext, LogicalModuleId, ModuleArtifactRecord, NormaIdentity, PINS_DIR_NAME,
    PackageInputFingerprint, PackageInstanceId, PayloadEncoding, ProviderCarriageMode, Sha256Hex,
    TierPolicy, TierProfile, V2MissReason, V2OpenOutcome, V2Store,
};
use std::collections::{BTreeMap, BTreeSet};

struct ClosureFixture {
    _dir: tempfile::TempDir,
    root: PathBuf,
    source_root: PathBuf,
    entry: PathBuf,
    direct: PathBuf,
    transitive: PathBuf,
    archive: PathBuf,
    focus_proba: Option<PathBuf>,
    other_proba: Option<PathBuf>,
    extra_test: Option<PathBuf>,
}

impl ClosureFixture {
    fn new(
        manifest: Option<&str>,
        source_subdir: Option<&str>,
        entry_name: &str,
        with_tests: bool,
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        if let Some(manifest_text) = manifest {
            fs::write(root.join("faber.toml"), manifest_text).unwrap();
        }
        let source_root = match source_subdir {
            Some(subdir) => root.join(subdir),
            None => root.clone(),
        };
        fs::create_dir_all(&source_root).unwrap();

        let entry = source_root.join(entry_name);
        let direct = source_root.join("direct.fab");
        let transitive = source_root.join("transitive.fab");
        let archive = source_root.join("archive.fab");
        fs::write(&entry, "import from \"./direct\" direct\nmain {}\n").unwrap();
        fs::write(
            &direct,
            "import from \"./transitive\" transitive\n@ public\nfn value() → i32 { return 1 }\n",
        )
        .unwrap();
        fs::write(&transitive, "@ public\nfn value() → i32 { return 2 }\n").unwrap();
        fs::write(&archive, "fn broken( {\n").unwrap();

        let (focus_proba, other_proba, extra_test) = if with_tests {
            let focus = source_root.join("focus.proba");
            let other = source_root.join("other.proba");
            let extra = source_root.join("extra_test.fab");
            fs::write(
                &focus,
                "import from \"./direct\" direct\ntest \"focus\" {\n  assert direct.value() ≡ 1\n}\n",
            )
            .unwrap();
            fs::write(&other, "test \"other\" {\n  assert 1 ≡ 1\n}\n").unwrap();
            fs::write(
                &extra,
                "@ public\nfn one() → i32 { return 1 }\n\n+++ faber test\ndescribe \"extra\" {\n  test \"one\" { assert one() ≡ 1 }\n}\n",
            )
            .unwrap();
            (Some(focus), Some(other), Some(extra))
        } else {
            (None, None, None)
        };

        Self {
            _dir: dir,
            root,
            source_root,
            entry,
            direct,
            transitive,
            archive,
            focus_proba,
            other_proba,
            extra_test,
        }
    }

    fn entry_closure(&self) -> BTreeSet<PathBuf> {
        BTreeSet::from([
            self.entry.clone(),
            self.direct.clone(),
            self.transitive.clone(),
        ])
    }

    fn all_fab(&self) -> BTreeSet<PathBuf> {
        let mut set = self.entry_closure();
        set.insert(self.archive.clone());
        if let Some(extra) = &self.extra_test {
            set.insert(extra.clone());
        }
        set
    }

    fn all_sources(&self) -> BTreeSet<PathBuf> {
        let mut set = self.all_fab();
        if let Some(focus) = &self.focus_proba {
            set.insert(focus.clone());
        }
        if let Some(other) = &self.other_proba {
            set.insert(other.clone());
        }
        set
    }
}

#[derive(Debug, Eq, PartialEq)]
struct ObservedReads {
    records: Vec<(Kind, PathBuf)>,
    by_kind: BTreeMap<Kind, BTreeSet<PathBuf>>,
}

impl ObservedReads {
    fn from_records(records: Vec<(Kind, PathBuf)>) -> Self {
        let mut by_kind: BTreeMap<Kind, BTreeSet<PathBuf>> = BTreeMap::new();
        for (kind, path) in &records {
            by_kind.entry(*kind).or_default().insert(path.clone());
        }
        Self { records, by_kind }
    }

    fn paths(&self, kind: Kind) -> BTreeSet<PathBuf> {
        self.by_kind.get(&kind).cloned().unwrap_or_default()
    }
}

struct ObservationOutcome {
    loaded: Result<BTreeSet<PathBuf>, BTreeSet<PathBuf>>,
    reads: ObservedReads,
}

fn loaded_paths(files: &[PackageFile]) -> BTreeSet<PathBuf> {
    files.iter().map(|f| f.path.clone()).collect()
}

fn error_files(diagnostics: &[Diagnostic]) -> BTreeSet<PathBuf> {
    diagnostics
        .iter()
        .filter(|d| d.is_error() && !d.file.is_empty())
        .map(|d| PathBuf::from(&d.file))
        .collect()
}

fn observe_package(
    spec: &PackageSpec,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
) -> ObservationOutcome {
    observe_package_with_fingerprint(spec, include_proba, proba_filter).0
}

fn observe_package_with_fingerprint(
    spec: &PackageSpec,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
) -> (ObservationOutcome, PackageInputFingerprint) {
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let config = Config::default();
    let load = || {
        load_package_with_config(
            spec,
            &resolver,
            &config,
            include_proba,
            proba_filter,
            &test_seams(),
        )
    };

    let baseline = load();
    let baseline_summary = match &baseline {
        Ok(files) => Ok(loaded_paths(files)),
        Err(diags) => Err(error_files(diags)),
    };

    let observer = Observer::install();
    let observed = load();
    let observed_files = observed.as_ref().map(Vec::as_slice).unwrap_or(&[]);
    let package = PackageInstanceId::new("sample", "0.1.0", "root").unwrap();
    let ctx = InputCaptureContext {
        package: &package,
        spec,
        library_resolver: &resolver,
        include_proba,
        norma_identity: NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma"))
            .unwrap(),
        extra_package_files: &[],
        parsed_files: observed_files,
        observed_imports: &[],
    };
    let fingerprint = PackageInputFingerprint::capture(&ctx).expect("fingerprint");
    let reads = ObservedReads::from_records(observer.collect());

    let loaded = match observed {
        Ok(files) => Ok(loaded_paths(&files)),
        Err(diags) => Err(error_files(&diags)),
    };
    assert_eq!(
        baseline_summary, loaded,
        "observer must not change package load outcome"
    );

    (ObservationOutcome { loaded, reads }, fingerprint)
}

fn assert_reads(
    outcome: &ObservationOutcome,
    roots: &BTreeSet<PathBuf>,
    discovery: &BTreeSet<PathBuf>,
    body: &BTreeSet<PathBuf>,
    fingerprint: &BTreeSet<PathBuf>,
) {
    assert_eq!(&outcome.reads.paths(Kind::Root), roots, "Kind::Root");
    assert_eq!(
        &outcome.reads.paths(Kind::Discovery),
        discovery,
        "Kind::Discovery"
    );
    assert_eq!(&outcome.reads.paths(Kind::Body), body, "Kind::Body");
    assert_eq!(
        &outcome.reads.paths(Kind::Fingerprint),
        fingerprint,
        "Kind::Fingerprint"
    );
}

const MANIFEST_BINARY: &str = "[package]\nname = \"sample\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n";
const MANIFEST_ENTRYLESS_LIB: &str = "[package]\nname = \"sample\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"sample\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n";

#[test]
fn explicit_file_import_closure_observes_reads() {
    let fixture = ClosureFixture::new(None, None, "main.fab", false);
    let spec = discover_package(&fixture.entry).unwrap();
    assert!(spec.explicit_file_input);
    let outcome = observe_package(&spec, false, None);
    let closure = fixture.entry_closure();
    assert_eq!(outcome.loaded, Ok(closure.clone()));
    // Explicit-file fingerprinting hashes the entry plus resolved local imports,
    // without scanning the malformed sibling directory entry.
    assert_reads(
        &outcome,
        &BTreeSet::from([fixture.entry.clone()]),
        &BTreeSet::new(),
        &closure,
        &closure,
    );
    assert!(!outcome.reads.paths(Kind::Body).contains(&fixture.archive));
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let bad_spec = discover_package(&fixture.archive).unwrap();
    assert!(
        load_package_with_config(
            &bad_spec,
            &resolver,
            &Config::default(),
            false,
            None,
            &test_seams(),
        )
        .is_err()
    );
}

#[test]
fn binary_directory_selection_observes_reads() {
    let fixture = ClosureFixture::new(None, None, "main.fab", false);
    let spec = discover_package(&fixture.root).unwrap();
    assert!(!spec.manifest_backed);
    assert!(!spec.explicit_file_input);
    assert_eq!(spec.entry, fixture.entry);
    assert_eq!(spec.source_root, fixture.root);

    let outcome = observe_package(&spec, false, None);
    let closure = fixture.entry_closure();
    assert_eq!(outcome.loaded, Ok(closure.clone()));
    // Current behavior: directory fingerprinting hashes the malformed sibling
    // even though production loading only parses the entry import closure.
    assert_reads(
        &outcome,
        &BTreeSet::from([fixture.entry.clone()]),
        &BTreeSet::new(),
        &closure,
        &fixture.all_fab(),
    );
}

#[test]
fn manifest_backed_selection_observes_reads() {
    let fixture = ClosureFixture::new(Some(MANIFEST_BINARY), Some("src"), "main.fab", false);
    let spec = discover_package(&fixture.root).unwrap();
    assert!(spec.manifest_backed);
    assert!(!spec.explicit_file_input);
    assert_eq!(spec.entry, fixture.entry);
    assert_eq!(spec.source_root, fixture.source_root);

    let outcome = observe_package(&spec, false, None);
    let closure = fixture.entry_closure();
    assert_eq!(outcome.loaded, Ok(closure.clone()));
    assert_reads(
        &outcome,
        &BTreeSet::from([fixture.entry.clone()]),
        &BTreeSet::new(),
        &closure,
        &fixture.all_fab(),
    );
}

#[test]
fn entryless_library_selection_observes_reads() {
    let fixture = ClosureFixture::new(Some(MANIFEST_ENTRYLESS_LIB), Some("src"), "lib.fab", false);
    let spec = discover_package(&fixture.root).unwrap();
    assert!(spec.manifest_backed);
    assert!(!spec.explicit_file_input);
    assert_eq!(spec.entry, fixture.source_root);

    let outcome = observe_package(&spec, false, None);
    let all_fab = fixture.all_fab();
    // Current behavior: entryless directory selection seeds and parses every
    // .fab file under source_root, so the malformed archived sibling fails load.
    assert_eq!(
        outcome.loaded,
        Err(BTreeSet::from([fixture.archive.clone()]))
    );
    assert_reads(&outcome, &all_fab, &BTreeSet::new(), &all_fab, &all_fab);
}

#[test]
fn focused_test_entryless_library_observes_reads() {
    let fixture = ClosureFixture::new(Some(MANIFEST_ENTRYLESS_LIB), Some("src"), "lib.fab", true);
    let spec = discover_package(&fixture.root).unwrap();
    let focus = fixture.focus_proba.clone().unwrap();
    let filter = TestSourceFilter {
        include: vec!["focus.proba".to_owned()],
        exclude: Vec::new(),
    };

    let outcome = observe_package(&spec, true, Some(&filter));
    let expected_body = BTreeSet::from([
        focus.clone(),
        fixture.direct.clone(),
        fixture.transitive.clone(),
    ]);
    assert_eq!(outcome.loaded, Ok(expected_body.clone()));
    // Focused directory tests seed only the matching test root and follow its
    // imports, skipping unrelated modules and the malformed sibling on parse.
    assert_reads(
        &outcome,
        &BTreeSet::from([focus]),
        &BTreeSet::new(),
        &expected_body,
        &fixture.all_sources(),
    );
}

#[test]
fn unfiltered_test_entryless_library_observes_reads() {
    let fixture = ClosureFixture::new(Some(MANIFEST_ENTRYLESS_LIB), Some("src"), "lib.fab", true);
    let spec = discover_package(&fixture.root).unwrap();

    let outcome = observe_package(&spec, true, None);
    let all_sources = fixture.all_sources();
    assert_eq!(
        outcome.loaded,
        Err(BTreeSet::from([fixture.archive.clone()]))
    );
    assert_reads(
        &outcome,
        &all_sources,
        &BTreeSet::new(),
        &all_sources,
        &all_sources,
    );
}

#[test]
fn focused_test_manifest_backed_observes_reads() {
    let fixture = ClosureFixture::new(Some(MANIFEST_BINARY), Some("src"), "main.fab", true);
    let spec = discover_package(&fixture.root).unwrap();
    let focus = fixture.focus_proba.clone().unwrap();
    let filter = TestSourceFilter {
        include: vec!["focus.proba".to_owned()],
        exclude: Vec::new(),
    };

    let outcome = observe_package(&spec, true, Some(&filter));
    let mut expected_body = fixture.entry_closure();
    expected_body.insert(focus.clone());
    assert_eq!(outcome.loaded, Ok(expected_body.clone()));
    // Focused manifest-backed tests seed entry + matching .proba and skip
    // test-section discovery probes for filtered-out .fab siblings.
    assert_reads(
        &outcome,
        &BTreeSet::from([fixture.entry.clone(), focus]),
        &BTreeSet::new(),
        &expected_body,
        &fixture.all_sources(),
    );
}

#[test]
fn unfiltered_test_manifest_backed_observes_reads() {
    let fixture = ClosureFixture::new(Some(MANIFEST_BINARY), Some("src"), "main.fab", true);
    let spec = discover_package(&fixture.root).unwrap();
    let focus = fixture.focus_proba.clone().unwrap();
    let other = fixture.other_proba.clone().unwrap();
    let extra = fixture.extra_test.clone().unwrap();
    let extra_unit = crate::test_sections::test_section_unit_path(&extra);

    let outcome = observe_package(&spec, true, None);
    let expected_roots = BTreeSet::from([
        fixture.entry.clone(),
        focus.clone(),
        other.clone(),
        extra.clone(),
    ]);
    let expected_discovery = BTreeSet::from([
        fixture.direct.clone(),
        fixture.transitive.clone(),
        fixture.archive.clone(),
        extra.clone(),
    ]);
    let mut expected_body = fixture.entry_closure();
    expected_body.extend([focus, other, extra]);
    let mut expected_loaded = expected_body.clone();
    expected_loaded.insert(extra_unit);

    // Current behavior: unfiltered package-wide test discovery probes every
    // non-entry .fab file (including malformed archive.fab) via Discovery, yet
    // only parses entry imports, .proba files, and .fab files with test sections.
    assert_eq!(outcome.loaded, Ok(expected_loaded));
    assert_reads(
        &outcome,
        &expected_roots,
        &expected_discovery,
        &expected_body,
        &fixture.all_sources(),
    );
}

#[test]
fn cold_and_warm_v2_store_control_matches_selection_and_reads() {
    let fixture = ClosureFixture::new(Some(MANIFEST_BINARY), Some("src"), "main.fab", false);
    let spec = discover_package(&fixture.root).unwrap();
    let store = V2Store::for_package(&fixture.root);
    let package = PackageInstanceId::new("sample", "0.1.0", "root").unwrap();
    let closure = fixture.entry_closure();
    let expected_roots = BTreeSet::from([fixture.entry.clone()]);
    let expected_fingerprint = fixture.all_fab();

    // Cold run: v2 store does not exist yet and opening a snapshot misses with NoHead.
    assert!(!store.root().exists());
    assert!(matches!(
        store.open_snapshot().expect("cold snapshot open"),
        V2OpenOutcome::Miss(V2MissReason::NoHead)
    ));
    let (cold, cold_fp) = observe_package_with_fingerprint(&spec, false, None);
    assert_eq!(cold.loaded, Ok(closure.clone()));
    assert_reads(
        &cold,
        &expected_roots,
        &BTreeSet::new(),
        &closure,
        &expected_fingerprint,
    );
    assert!(!store.root().exists(), "cold read must not create v2 store");

    // Populate the v2 store with a generation keyed to the cold input fingerprint.
    let payload = b"(hir f01 control payload)".to_vec();
    let (payload_digest, _) = store
        .publish_blob_bytes(&payload, PayloadEncoding::Text)
        .expect("publish v2 blob");
    let profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    };
    let module = LogicalModuleId::new(package.clone(), "src/main.fab").expect("entry module");
    let artifact = ModuleArtifactRecord {
        module: module.clone(),
        display_name: Some("src/main.fab".to_owned()),
        tier: profile.tier(),
        profile,
        derivation_key: DerivationKey::parse(
            "derivation_key",
            Sha256Hex::of_bytes(b"f01-control-derivation").as_str(),
        )
        .expect("derivation key"),
        payload_digest,
        metadata_digest: None,
    };
    let manifest = GenerationManifest::build(
        package.clone(),
        EntryMetadata {
            entry_module: Some(module),
            edition: "balbus".to_owned(),
            package_kind: Some("bin".to_owned()),
        },
        cold_fp.digest.clone(),
        vec![artifact.clone()],
        Vec::new(),
    )
    .expect("build manifest");
    let committed = store
        .commit_generation(&manifest)
        .expect("commit generation");
    assert_eq!(committed.outcome, CommitOutcome::Committed);
    assert_eq!(committed.sequence, 1);
    assert!(!store.root().join(PINS_DIR_NAME).exists());

    // Warm run: snapshot hits the committed generation while observation runs under its lease.
    let snapshot = match store.open_snapshot().expect("warm snapshot open") {
        V2OpenOutcome::Hit(snapshot) => snapshot,
        V2OpenOutcome::Miss(reason) => panic!("expected warm hit, got miss: {reason}"),
    };
    assert_eq!(snapshot.generation_id(), &manifest.generation_id);
    assert_eq!(snapshot.sequence(), 1);
    assert_eq!(snapshot.manifest().package, package);
    assert_eq!(snapshot.manifest().derivation_inputs_digest, cold_fp.digest);
    assert_eq!(
        snapshot.read_artifact(&artifact).expect("read artifact"),
        BlobReadOutcome::Hit(payload)
    );

    let (warm, warm_fp) = observe_package_with_fingerprint(&spec, false, None);
    drop(snapshot);

    // Current root selection, load outcome, fingerprint digest, and read records match identically.
    assert_eq!(warm.loaded, cold.loaded);
    assert_eq!(warm_fp.digest, cold_fp.digest);
    assert_reads(
        &warm,
        &expected_roots,
        &BTreeSet::new(),
        &closure,
        &expected_fingerprint,
    );
    assert_eq!(warm.reads, cold.reads);
    assert!(!store.root().join(PINS_DIR_NAME).exists());
}

fn focused_filter(includes: &[&str]) -> TestSourceFilter {
    TestSourceFilter {
        include: includes
            .iter()
            .map(|include| (*include).to_owned())
            .collect(),
        exclude: Vec::new(),
    }
}

#[test]
fn focused_entryless_library_includes_imported_helper_and_colocated_test_section() {
    let fixture = ClosureFixture::new(Some(MANIFEST_ENTRYLESS_LIB), Some("src"), "lib.fab", true);
    let spec = discover_package(&fixture.root).unwrap();
    let focus = fixture.focus_proba.clone().unwrap();
    let extra = fixture.extra_test.clone().unwrap();
    let extra_unit = crate::test_sections::test_section_unit_path(&extra);
    let filter = focused_filter(&["focus.proba", "extra_test.fab"]);

    let outcome = observe_package(&spec, true, Some(&filter));
    let expected_body = BTreeSet::from([
        focus.clone(),
        fixture.direct.clone(),
        fixture.transitive.clone(),
        extra.clone(),
    ]);
    let mut expected_loaded = expected_body.clone();
    expected_loaded.insert(extra_unit);
    assert_eq!(outcome.loaded, Ok(expected_loaded));
    // Selected standalone + colocated roots are seeded; the focus import pulls
    // in direct/transitive, while the malformed archive gets no body read.
    assert_reads(
        &outcome,
        &BTreeSet::from([focus, extra]),
        &BTreeSet::new(),
        &expected_body,
        &fixture.all_sources(),
    );
    assert!(!outcome.reads.paths(Kind::Body).contains(&fixture.archive));
}

#[test]
fn focused_manifest_backed_includes_colocated_and_probes_only_the_selected_fab() {
    let fixture = ClosureFixture::new(Some(MANIFEST_BINARY), Some("src"), "main.fab", true);
    let spec = discover_package(&fixture.root).unwrap();
    let focus = fixture.focus_proba.clone().unwrap();
    let extra = fixture.extra_test.clone().unwrap();
    let extra_unit = crate::test_sections::test_section_unit_path(&extra);
    let filter = focused_filter(&["focus.proba", "extra_test.fab"]);

    let outcome = observe_package(&spec, true, Some(&filter));
    let mut expected_body = fixture.entry_closure();
    expected_body.extend([focus.clone(), extra.clone()]);
    let mut expected_loaded = expected_body.clone();
    expected_loaded.insert(extra_unit);
    assert_eq!(outcome.loaded, Ok(expected_loaded));
    // Non-directory seeding probes only the selected colocated .fab; the
    // excluded malformed archive is neither probed nor body-read/parsed.
    assert_reads(
        &outcome,
        &BTreeSet::from([fixture.entry.clone(), focus, extra.clone()]),
        &BTreeSet::from([extra]),
        &expected_body,
        &fixture.all_sources(),
    );
    assert!(
        !outcome
            .reads
            .paths(Kind::Discovery)
            .contains(&fixture.archive)
    );
    assert!(!outcome.reads.paths(Kind::Body).contains(&fixture.archive));
}

#[test]
fn focused_cache_off_and_on_skip_malformed_excluded_but_cache_on_hashes_all_sources() {
    let fixture = ClosureFixture::new(Some(MANIFEST_ENTRYLESS_LIB), Some("src"), "lib.fab", true);
    let spec = discover_package(&fixture.root).unwrap();
    let focus = fixture.focus_proba.clone().unwrap();
    let filter = focused_filter(&["focus.proba"]);
    let expected_body = BTreeSet::from([
        focus.clone(),
        fixture.direct.clone(),
        fixture.transitive.clone(),
    ]);

    // Cache-off: load only, so no fingerprint reads are recorded at all.
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let observer = Observer::install();
    let loaded = load_package_with_config(
        &spec,
        &resolver,
        &Config::default(),
        true,
        Some(&filter),
        &test_seams(),
    );
    let records = ObservedReads::from_records(observer.collect());
    let loaded_summary = match &loaded {
        Ok(files) => Ok(loaded_paths(files)),
        Err(diags) => Err(error_files(diags)),
    };
    assert_eq!(loaded_summary, Ok(expected_body.clone()));
    assert_eq!(records.paths(Kind::Fingerprint), BTreeSet::new());
    assert_eq!(records.paths(Kind::Body), expected_body);
    assert!(!records.paths(Kind::Body).contains(&fixture.archive));
    assert!(
        !records
            .paths(Kind::Body)
            .contains(&fixture.other_proba.clone().unwrap())
    );

    // Cache-on: the fingerprint hashes every package source (excluded
    // archive/other included) without parsing them, so the malformed excluded
    // archive still cannot fail the focused run.
    let (outcome, _fingerprint) = observe_package_with_fingerprint(&spec, true, Some(&filter));
    assert_eq!(outcome.loaded, Ok(expected_body.clone()));
    assert_reads(
        &outcome,
        &BTreeSet::from([focus]),
        &BTreeSet::new(),
        &expected_body,
        &fixture.all_sources(),
    );
}

#[test]
fn focused_selected_malformed_archive_errors_cache_off_and_on() {
    let fixture = ClosureFixture::new(Some(MANIFEST_ENTRYLESS_LIB), Some("src"), "lib.fab", true);
    let spec = discover_package(&fixture.root).unwrap();
    let filter = focused_filter(&["archive.fab"]);
    let expected_error = BTreeSet::from([fixture.archive.clone()]);

    // Cache-off: selecting the malformed archive makes its body parse fail.
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let observer = Observer::install();
    let loaded = load_package_with_config(
        &spec,
        &resolver,
        &Config::default(),
        true,
        Some(&filter),
        &test_seams(),
    );
    let records = ObservedReads::from_records(observer.collect());
    let loaded_summary = match &loaded {
        Ok(files) => Ok(loaded_paths(files)),
        Err(diags) => Err(error_files(diags)),
    };
    assert_eq!(loaded_summary, Err(expected_error.clone()));
    assert_eq!(records.paths(Kind::Body), expected_error);
    assert_eq!(records.paths(Kind::Fingerprint), BTreeSet::new());

    // Cache-on: the error still surfaces, while the fingerprint remains the
    // all-sources hash captured independently of parsing.
    let (outcome, _fingerprint) = observe_package_with_fingerprint(&spec, true, Some(&filter));
    assert_eq!(outcome.loaded, Err(expected_error.clone()));
    assert_reads(
        &outcome,
        &expected_error.clone(),
        &BTreeSet::new(),
        &expected_error,
        &fixture.all_sources(),
    );
}
