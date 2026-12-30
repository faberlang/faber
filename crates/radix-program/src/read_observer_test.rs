use super::*;
use crate::ir_cache::{
    InputCaptureContext, NormaIdentity, PackageInputFingerprint, PackageInstanceId, Sha256Hex,
};
use crate::read_observer::{Kind, Observer};
use std::collections::BTreeSet;

#[test]
fn explicit_file_import_closure_observes_reads() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let entry = root.join("main.fab");
    let direct = root.join("direct.fab");
    let transitive = root.join("transitive.fab");
    let archived = root.join("archive.fab");
    fs::write(&entry, "import from \"./direct\" direct\nmain {}\n").unwrap();
    fs::write(
        &direct,
        "import from \"./transitive\" transitive\n@ public\nfn value() → i32 { return 1 }\n",
    )
    .unwrap();
    fs::write(&transitive, "@ public\nfn value() → i32 { return 2 }\n").unwrap();
    fs::write(&archived, "fn broken( {\n").unwrap();
    let spec = discover_package(&entry).unwrap();
    assert!(spec.explicit_file_input);
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let config = Config::default();
    let load = || load_package_with_config(&spec, &resolver, &config, false, None, &test_seams());
    let baseline = load().expect("unobserved load");
    let observer = Observer::install();
    let files = load().expect("observed load");
    let package = PackageInstanceId::new("sample", "0.1.0", "root").unwrap();
    let ctx = InputCaptureContext {
        package: &package,
        spec: &spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma"))
            .unwrap(),
        extra_package_files: &[],
        parsed_files: &files,
        observed_imports: &[],
    };
    PackageInputFingerprint::capture(&ctx).expect("fingerprint");
    let records = observer.collect();
    let paths = |kind| {
        records
            .iter()
            .filter(|(k, _)| *k == kind)
            .map(|(_, p)| p.clone())
            .collect::<BTreeSet<_>>()
    };
    let expected = BTreeSet::from([entry.clone(), direct.clone(), transitive.clone()]);
    assert_eq!(
        baseline
            .iter()
            .map(|f| f.path.clone())
            .collect::<BTreeSet<_>>(),
        expected
    );
    assert_eq!(
        files
            .iter()
            .map(|f| f.path.clone())
            .collect::<BTreeSet<_>>(),
        expected
    );
    assert_eq!(paths(Kind::Root), BTreeSet::from([entry.clone()]));
    assert_eq!(paths(Kind::Body), expected);
    assert!(paths(Kind::Discovery).is_empty());
    assert!(paths(Kind::Fingerprint).contains(&entry));
    assert!(!paths(Kind::Body).contains(&archived));
    let bad_spec = discover_package(&archived).unwrap();
    assert!(
        load_package_with_config(&bad_spec, &resolver, &config, false, None, &test_seams())
            .is_err()
    );
}
