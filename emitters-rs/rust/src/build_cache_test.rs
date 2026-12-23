use super::*;

#[test]
fn key_tracks_flags_and_runtime_trees() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = dir.path().join("runtime");
    let sibling = dir.path().join("sibling");
    fs::create_dir_all(&runtime).unwrap();
    fs::create_dir_all(&sibling).unwrap();
    fs::write(
        runtime.join("Cargo.toml"),
        "dep = { path = \"../sibling\" }\n",
    )
    .unwrap();
    fs::write(runtime.join("lib.rs"), "one").unwrap();
    fs::write(sibling.join("lib.rs"), "one").unwrap();
    let key = || compute_deps_cache_key(Some(&runtime), false, false, false).unwrap();
    let original = key();
    assert_eq!(original, key());
    for (leaf, regex, tokio) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        assert_ne!(
            original,
            compute_deps_cache_key(Some(&runtime), leaf, regex, tokio).unwrap()
        );
    }
    fs::write(runtime.join("lib.rs"), "two").unwrap();
    let changed_runtime = key();
    assert_ne!(original, changed_runtime);
    fs::write(sibling.join("lib.rs"), "two").unwrap();
    assert_ne!(changed_runtime, key());
}

#[test]
fn ready_file_and_memory_cache_validate_artifacts() {
    let dir = tempfile::tempdir().unwrap();
    let plan = BuildPlan {
        crate_name: "test".into(),
        version: "0.1.0".into(),
        kind: BuildKind::Library,
        needs_faber: true,
        needs_leaf: false,
        needs_regex: false,
        needs_tokio: true,
    };
    let key = compute_deps_cache_key(None, false, false, true).unwrap();
    let slot = dir.path().join(format!("rustc-deps-{key}"));
    let deps_dir = slot.join("deps");
    fs::create_dir_all(&deps_dir).unwrap();
    let faber = deps_dir.join("libfaber.rlib");
    let tokio = deps_dir.join("libtokio.rlib");
    let cached = CachedRustDeps {
        deps_dir: deps_dir.clone(),
        faber_rlib: Some(faber.clone()),
        tokio_rlib: Some(tokio.clone()),
        linked_libs: vec![],
        linked_paths: vec![],
    };
    assert!(!cached.is_valid(true, true));
    fs::write(&faber, "").unwrap();
    assert!(!cached.is_valid(true, true));
    fs::write(&tokio, "").unwrap();
    assert!(cached.is_valid(true, true));
    let ready = slot.join("ready.json");
    fs::write(&ready, serde_json::to_vec(&cached).unwrap()).unwrap();
    assert_eq!(
        ensure_cached_deps(None, &plan, dir.path())
            .unwrap()
            .deps_dir,
        deps_dir
    );
    fs::remove_file(ready).unwrap();
    assert_eq!(
        ensure_cached_deps(None, &plan, dir.path())
            .unwrap()
            .deps_dir,
        deps_dir
    );
    fs::remove_dir_all(&deps_dir).unwrap();
    assert!(!cached.is_valid(false, false));
}
