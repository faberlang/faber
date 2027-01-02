use super::*;

#[test]
fn stale_cache_slots_are_pruned_without_removing_live_or_active_slots() {
    let root = tempfile::tempdir().unwrap();
    let old = root.path().join("rustc-deps-aaaaaaaaaaaaaaaaaaaaaaaa");
    let live = root.path().join("rustc-deps-bbbbbbbbbbbbbbbbbbbbbbbb");
    for dir in [&old] {
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("ready.json"), "ready").unwrap();
        let file = std::fs::File::open(dir).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(
            std::time::SystemTime::now() - std::time::Duration::from_secs(31 * 24 * 60 * 60),
        ))
        .unwrap();
    }
    // A shared lease prevents pruning while a different slot is in use.
    let active = cache_lease(root.path(), &old).unwrap();
    std::fs::create_dir(&live).unwrap();
    std::fs::write(live.join("ready.json"), "ready").unwrap();
    std::fs::File::open(&live)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(
            std::time::SystemTime::now() - std::time::Duration::from_secs(31 * 24 * 60 * 60),
        ))
        .unwrap();
    let concurrent = cache_lease(root.path(), &live).unwrap();
    assert!(old.is_dir());
    drop(concurrent);
    drop(active);
    // A subprocess being spawned by another test can briefly inherit a
    // file lock until exec closes its descriptor. Pruning is best effort.
    for _ in 0..100 {
        if !old.exists() {
            break;
        }
        let lease = cache_lease(root.path(), &live).unwrap();
        drop(lease);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let _lease = cache_lease(root.path(), &live).unwrap();
    assert!(!old.exists());
    assert!(live.join("ready.json").is_file());
}

fn write_fake_runtime(root: &Path) {
    fs::create_dir_all(root).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
}

#[test]
fn sanitizes_crate_names_and_avoids_faber_collision() {
    assert_eq!(sanitize_crate_name("my-app", true), "my_app");
    assert_eq!(sanitize_crate_name("123pkg", true), "faber_123pkg");
    assert_eq!(sanitize_crate_name("faber", true), "faber_artifact");
    assert_eq!(sanitize_crate_name("faber", false), "faber");
    assert_eq!(sanitize_crate_name("---", false), "faber_artifact");
}

#[test]
fn parses_manifest_metadata() {
    let meta = parse_manifest_build_meta(Some(
        "[package]\nname = \"sample-lib\"\nversion = \"1.2.3\"\n\n[build]\nkind = \"lib\"\n",
    ));
    assert_eq!(meta.package_name.as_deref(), Some("sample-lib"));
    assert_eq!(meta.package_version.as_deref(), Some("1.2.3"));
    assert_eq!(meta.build_kind.as_deref(), Some("lib"));
}

#[test]
fn resolves_runtime_from_explicit_env_direct_or_repo_root() {
    let dir = tempfile::tempdir().unwrap();
    let direct = dir.path().join("direct");
    write_fake_runtime(&direct);
    let found = resolve_faber_runtime_from(Some(direct.as_os_str()), None, dir.path()).unwrap();
    assert_eq!(found, fs::canonicalize(&direct).unwrap());

    let repo = dir.path().join("repo");
    write_fake_runtime(&repo.join("runtime/rust"));
    let found = resolve_faber_runtime_from(Some(repo.as_os_str()), None, dir.path()).unwrap();
    assert_eq!(found, fs::canonicalize(repo.join("runtime/rust")).unwrap());

    let missing = dir.path().join("nonexistent");
    let err = resolve_faber_runtime_from(Some(missing.as_os_str()), None, dir.path())
        .expect_err("explicit invalid FABER_RUNTIME_PATH must fail closed");
    assert!(matches!(err, BuildError::RuntimeNotFound(_)));
}

#[test]
fn resolves_runtime_from_home_devkit_or_the_carried_one() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let cache = dir.path().join("cache");

    // A runtime that some other Faber version left in the cache is not used.
    let stale = cache.join("faber-runtime-abc123");
    write_fake_runtime(&stale.join("runtime/rust"));
    fs::write(stale.join(".faber-runtime-complete"), "abc123").unwrap();
    let found = resolve_faber_runtime_from(None, Some(&home), &cache).unwrap();
    assert_eq!(
        found,
        fs::canonicalize(runtime_crate_dir(&cache).unwrap()).unwrap()
    );

    // ~/.faber/runtime/rust takes precedence over the carried one.
    let devkit = home.join(".faber/runtime/rust");
    write_fake_runtime(&devkit);
    let found = resolve_faber_runtime_from(None, Some(&home), &cache).unwrap();
    assert_eq!(found, fs::canonicalize(&devkit).unwrap());
}

#[test]
fn renders_cargo_toml_for_binary_and_library_plans() {
    let runtime = Path::new("/tmp/faber-runtime/runtime/rust");
    let bin_plan = BuildPlan {
        crate_name: "demo".to_owned(),
        version: "1.0.0".to_owned(),
        kind: BuildKind::Binary,
        needs_faber: true,
        needs_norma: false,
        needs_leaf: true,
        needs_regex: true,
        needs_tokio: true,
    };
    let toml = render_cargo_toml(&bin_plan, Some(runtime), None);
    assert!(toml.contains("name = \"demo\""));
    assert!(toml.contains("default-features = false, features = [\"leaf\", \"regex\", \"tokio\"]"));
    assert!(toml.contains("tokio = { version = \"1\""));
    assert!(!toml.contains("[lib]"));

    let lib_plan = BuildPlan {
        crate_name: "kit".to_owned(),
        version: "0.1.0".to_owned(),
        kind: BuildKind::Library,
        needs_faber: true,
        needs_norma: false,
        needs_leaf: false,
        needs_regex: false,
        needs_tokio: false,
    };
    let lib_toml = render_cargo_toml(&lib_plan, Some(runtime), None);
    assert!(lib_toml.contains("[lib]\nname = \"kit\"\ncrate-type = [\"rlib\"]"));
    assert!(lib_toml.contains("default-features = false }"));
}

#[test]
fn standalone_rustc_builds_runtime_free_binary_and_rlib() {
    let bin_plan = BuildPlan {
        crate_name: "hello_bin".to_owned(),
        version: "0.1.0".to_owned(),
        kind: BuildKind::Binary,
        needs_faber: false,
        needs_norma: false,
        needs_leaf: false,
        needs_regex: false,
        needs_tokio: false,
    };
    let bytes = compile_standalone_rustc("fn main() { println!(\"ok\"); }\n", &bin_plan)
        .expect("compile binary");
    assert!(!bytes.is_empty());

    let lib_plan = BuildPlan {
        crate_name: "hello_lib".to_owned(),
        version: "0.1.0".to_owned(),
        kind: BuildKind::Library,
        needs_faber: false,
        needs_norma: false,
        needs_leaf: false,
        needs_regex: false,
        needs_tokio: false,
    };
    let rlib = compile_standalone_rustc("pub fn value() -> i64 { 42 }\n", &lib_plan)
        .expect("compile rlib");
    assert!(
        rlib.starts_with(b"!<arch>\n"),
        "expected Unix ar archive header for .rlib"
    );
}
