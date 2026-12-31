use super::*;

fn fixture(root: &Path) -> (PathBuf, PathBuf) {
    let runtime = root.join("runtime");
    let norma = root.join("norma-source");
    fs::create_dir_all(runtime.join("src")).unwrap();
    fs::create_dir_all(norma.join("src")).unwrap();
    fs::write(
        runtime.join("Cargo.toml"),
        "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[features]\nleaf = []\nregex = []\n",
    )
    .unwrap();
    fs::write(runtime.join("src/lib.rs"), "pub fn value() -> i32 { 42 }\n").unwrap();
    fs::write(
        norma.join("src/lib.rs"),
        "pub fn value() -> i32 { faber::value() }\n",
    )
    .unwrap();
    (runtime, norma)
}

#[test]
fn norma_source_and_runtime_invalidate_dependency_key() {
    let root = tempfile::tempdir().unwrap();
    let (runtime, norma) = fixture(root.path());
    let key = || compute_deps_cache_key(Some(&runtime), Some(&norma), true, false, false).unwrap();
    let original = key();
    assert_eq!(original, key());
    let without_norma = compute_deps_cache_key(Some(&runtime), None, true, false, false).unwrap();
    assert_ne!(original, without_norma);
    fs::write(norma.join("src/lib.rs"), "pub fn value() -> i32 { 7 }\n").unwrap();
    let changed_norma = key();
    assert_ne!(original, changed_norma);
    fs::write(runtime.join("src/lib.rs"), "pub fn value() -> i32 { 7 }\n").unwrap();
    assert_ne!(changed_norma, key());
}

#[test]
fn norma_cache_reuses_rlib_and_links_shared_runtime() {
    let root = tempfile::tempdir().unwrap();
    let (runtime, norma) = fixture(root.path());
    let target = root.path().join("cache");
    let plan = finalize_plan(
        "test_program",
        "0.1.0",
        BuildKind::Binary,
        false,
        false,
        false,
        "fn main() { assert_eq!(faber_gen_norma::value(), faber::value()); }",
    );
    assert!(plan.needs_norma && plan.needs_faber && plan.needs_leaf && plan.needs_regex);
    let (first, lease) = ensure_cached_deps(Some(&runtime), Some(&norma), &plan, &target).unwrap();
    let code = "fn main() { assert_eq!(faber_gen_norma::value(), faber::value()); }";
    assert!(
        !compile_with_cached_rustc(code, &plan, &first)
            .unwrap()
            .is_empty()
    );
    let (second, second_lease) =
        ensure_cached_deps(Some(&runtime), Some(&norma), &plan, &target).unwrap();
    assert_eq!(first.norma_rlib, second.norma_rlib);
    assert!(second.is_valid(&plan));
    drop(second_lease);
    drop(lease);
    fs::remove_file(second.norma_rlib.as_ref().unwrap()).unwrap();
    assert!(!second.is_valid(&plan));
}

#[test]
fn norma_without_user_regex_compiles_via_staged_regex_feature() {
    let root = tempfile::tempdir().unwrap();
    let (runtime, norma) = fixture(root.path());
    // Mirror the real runtime: the regex API exists only under `feature = "regex"`.
    fs::write(
        runtime.join("src/lib.rs"),
        "pub fn value() -> i32 { 42 }\n\
         #[cfg(feature = \"regex\")]\n\
         pub mod regex {\n\
         pub fn literal_or_trap(pattern: &'static str) -> &'static str { pattern }\n\
         }\n\
         #[cfg(feature = \"regex\")]\n\
         pub struct Regex;\n",
    )
    .unwrap();
    // Mirror generated Norma, which uses `faber::Regex` / `faber::regex::literal_or_trap`
    // for its regex literals even when the user program itself uses no regex.
    fs::write(
        norma.join("src/lib.rs"),
        "pub fn value() -> i32 { faber::value() }\n\
         pub fn pattern() -> &'static str { faber::regex::literal_or_trap(\"^a+$\") }\n\
         pub fn has_regex_type() -> bool { let _re = faber::Regex; true }\n",
    )
    .unwrap();
    let code = "fn main() { assert_eq!(faber_gen_norma::value(), faber::value()); \
        assert_eq!(faber_gen_norma::pattern(), \"^a+$\"); \
        assert!(faber_gen_norma::has_regex_type()); }";
    let plan = finalize_plan(
        "test_program",
        "0.1.0",
        BuildKind::Binary,
        false,
        false,
        false,
        code,
    );
    assert!(plan.needs_norma && plan.needs_leaf);
    assert!(
        plan.needs_regex,
        "Norma must force the regex feature when the user code uses none"
    );
    let staging = tempfile::tempdir().unwrap();
    let staged = stage_norma_crate(&norma, staging.path(), Some(&runtime)).unwrap();
    let manifest = fs::read_to_string(staged.join("Cargo.toml")).unwrap();
    assert!(
        manifest.contains("features = [\"leaf\", \"regex\"]"),
        "{manifest}"
    );
    let root_toml = render_cargo_toml(&plan, Some(&runtime), Some(&staged));
    assert!(root_toml.contains("\"regex\""), "{root_toml}");
    let target = root.path().join("cache-regex");
    let (deps, _lease) = ensure_cached_deps(Some(&runtime), Some(&norma), &plan, &target).unwrap();
    assert!(deps.norma_rlib.is_some());
    assert!(
        !compile_with_cached_rustc(code, &plan, &deps)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn cache_keys_validity_and_publish() {
    let root = tempfile::tempdir().unwrap();
    let (runtime, norma) = fixture(root.path());
    let sibling = root.path().join("sibling");
    fs::create_dir(&sibling).unwrap();
    fs::write(sibling.join("lib.rs"), "one").unwrap();
    fs::write(
        runtime.join("Cargo.toml"),
        "dep = { path = \"../sibling\" }\n",
    )
    .unwrap();
    let key = |version, leaf, regex, tokio| {
        compute_deps_cache_key_with_version(
            Some(&runtime),
            Some(&norma),
            version,
            leaf,
            regex,
            tokio,
        )
        .unwrap()
    };
    let base = key("rustc 1", false, false, false);
    assert_eq!(base, key("rustc 1", false, false, false));
    assert_eq!(base.len(), 24);
    for changed in [
        key("rustc 2", false, false, false),
        key("rustc 1", true, false, false),
        key("rustc 1", false, true, false),
        key("rustc 1", false, false, true),
    ] {
        assert_ne!(base, changed);
    }
    fs::write(sibling.join("lib.rs"), "two").unwrap();
    let changed = key("rustc 1", false, false, false);
    assert_ne!(base, changed);

    // Changing a byte inside a transitive sibling leaf subcrate beside `faber-leaf`
    // must also invalidate the cached dependency slot.
    let crates_dir = root.path().join("crates");
    let leaf_dir = crates_dir.join("faber-leaf");
    let net_dir = crates_dir.join("faber-leaf-net");
    fs::create_dir_all(&leaf_dir).unwrap();
    fs::create_dir_all(&net_dir).unwrap();
    fs::write(leaf_dir.join("lib.rs"), "leaf").unwrap();
    fs::write(net_dir.join("lib.rs"), "net-v1").unwrap();
    fs::write(
        runtime.join("Cargo.toml"),
        "faber-leaf = { path = \"../crates/faber-leaf\" }\n",
    )
    .unwrap();
    let leaf_before = key("rustc 1", true, false, false);
    fs::write(net_dir.join("lib.rs"), "net-v2").unwrap();
    let leaf_after = key("rustc 1", true, false, false);
    assert_ne!(leaf_before, leaf_after);

    fs::write(runtime.join("src/lib.rs"), "changed").unwrap();
    assert_ne!(changed, key("rustc 1", false, false, false));
    assert_eq!(
        compute_deps_cache_key(Some(&runtime), Some(&norma), false, false, false).unwrap(),
        key(rustc_version_signature().unwrap(), false, false, false)
    );

    let plan = BuildPlan {
        crate_name: "test".into(),
        version: "1".into(),
        kind: BuildKind::Binary,
        needs_faber: true,
        needs_norma: false,
        needs_leaf: false,
        needs_regex: false,
        needs_tokio: true,
    };
    let target = root.path().join("target-cache");
    fs::create_dir(&target).unwrap();
    let actual_key = compute_deps_cache_key(Some(&runtime), None, false, false, true).unwrap();
    let slot = target.join(format!("rustc-deps-{actual_key}"));
    let deps = CachedRustDeps {
        deps_dir: slot.join("deps"),
        faber_rlib: Some(slot.join("faber.rlib")),
        norma_rlib: None,
        tokio_rlib: Some(slot.join("tokio.rlib")),
        linked_libs: vec![],
        linked_paths: vec![],
    };
    assert!(!deps.is_valid(&plan));
    fs::create_dir_all(&deps.deps_dir).unwrap();
    assert!(!deps.is_valid(&plan));
    fs::write(deps.faber_rlib.as_ref().unwrap(), "").unwrap();
    assert!(!deps.is_valid(&plan));
    fs::write(deps.tokio_rlib.as_ref().unwrap(), "").unwrap();
    assert!(deps.is_valid(&plan));
    fs::write(slot.join("ready.json"), serde_json::to_vec(&deps).unwrap()).unwrap();
    let (hit, lease) = ensure_cached_deps(Some(&runtime), None, &plan, &target).unwrap();
    assert_eq!(hit.faber_rlib, deps.faber_rlib);
    fs::remove_file(slot.join("ready.json")).unwrap();
    let (hit, lease2) = ensure_cached_deps(Some(&runtime), None, &plan, &target).unwrap();
    assert_eq!(hit.tokio_rlib, deps.tokio_rlib);
    drop((lease, lease2));

    // Use a separate target so neither the memory cache nor ready.json can hit early.
    let racing = root.path().join("racing");
    fs::create_dir(&racing).unwrap();
    let race_slot = racing.join(format!("rustc-deps-{actual_key}"));
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(racing.join(format!("rustc-deps-{actual_key}.lock")))
        .unwrap();
    lock.lock().unwrap();
    std::thread::scope(|scope| {
        let waiter =
            scope.spawn(|| ensure_cached_deps(Some(&runtime), None, &plan, &racing).unwrap());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !race_slot.is_dir() {
            assert!(
                std::time::Instant::now() < deadline,
                "waiter did not reach cold path"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        fs::write(
            race_slot.join("ready.json"),
            serde_json::to_vec(&deps).unwrap(),
        )
        .unwrap();
        lock.unlock().unwrap();
        let (hit, _lease) = waiter.join().unwrap();
        assert_eq!(hit.faber_rlib, deps.faber_rlib);
    });
}
