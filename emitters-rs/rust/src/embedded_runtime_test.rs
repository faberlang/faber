use super::*;

#[test]
fn extracts_a_whole_tree_once_and_reuses_it() {
    let cache = tempfile::tempdir().expect("tempdir");
    let runtime = runtime_crate_dir(cache.path()).expect("extract the runtime");
    let manifest = fs::read_to_string(runtime.join("Cargo.toml")).expect("runtime manifest");
    assert!(manifest.contains("name = \"faber\""));
    assert!(
        manifest.contains("faber-leaf = { path = \"../../crates/faber-leaf\", optional = true }")
    );
    assert!(runtime.join("../../crates/faber-leaf/src/lib.rs").is_file());

    let leaf = runtime.join("../../crates/faber-leaf");
    let leaf_manifest = fs::read_to_string(leaf.join("Cargo.toml")).unwrap();
    assert!(leaf_manifest.contains("../faber-channel-wire"));
    assert!(leaf.join("../faber-channel-wire/Cargo.toml").is_file());
    assert!(leaf.join("../faber-channel-wire/src/lib.rs").is_file());

    let marker = runtime.join("../..").join(COMPLETE_MARKER);
    let written = marker
        .metadata()
        .and_then(|meta| meta.modified())
        .expect("marker time");
    assert_eq!(runtime_crate_dir(cache.path()).expect("reuse"), runtime);
    let reused = marker
        .metadata()
        .and_then(|meta| meta.modified())
        .expect("marker time");
    assert_eq!(written, reused);
    assert_eq!(fs::read_dir(cache.path()).expect("cache").count(), 1);
}

#[test]
fn reports_a_cache_that_cannot_be_written() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("file");
    fs::write(&file, "").expect("write file");
    assert!(runtime_crate_dir(&file).is_err());
}
