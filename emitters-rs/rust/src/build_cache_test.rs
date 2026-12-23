use super::*;

fn fixture(root: &Path) -> (PathBuf, PathBuf) {
    let runtime = root.join("runtime");
    let norma = root.join("norma-source");
    fs::create_dir_all(runtime.join("src")).unwrap();
    fs::create_dir_all(norma.join("src")).unwrap();
    fs::write(
        runtime.join("Cargo.toml"),
        "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[features]\nleaf = []\n",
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
        "fn main() { assert_eq!(faber_gen_norma::value(), faber::value()); }",
    );
    assert!(plan.needs_norma && plan.needs_faber && plan.needs_leaf);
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
