use super::*;
use std::sync::{Mutex, MutexGuard};

#[test]
fn builtin_norma_path_rejects_overrides() {
    let temp = tempfile::tempdir().expect("temporary library homes");
    let embedded = temp.path().join("embedded");
    let console = embedded.join("norma/src/console.fab");
    let override_console = temp.path().join("override/norma/src/console.fab");
    for path in [&console, &override_console] {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "source").unwrap();
    }
    assert!(is_builtin_norma_path(&console, Some(&embedded)));
    assert!(!is_builtin_norma_path(&override_console, Some(&embedded)));
    assert!(!is_builtin_norma_path(&console, None));
    assert!(is_builtin_norma_path(
        Path::new("<faber-embedded-stdlib>/norma/src/console.fab"),
        None
    ));
}

#[test]
fn uses_builtin_norma_rejects_provider_overrides() {
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();
    install_stdlib_bundle();

    let temp = tempfile::tempdir().expect("temporary workspace");
    let empty_home = temp.path().join("empty-home");
    let override_home = temp.path().join("override-home");
    let override_console = override_home.join("norma/src/console.fab");
    std::fs::create_dir_all(&empty_home).expect("create empty home");
    std::fs::create_dir_all(override_console.parent().expect("override Norma src"))
        .expect("create override Norma src");
    std::fs::write(&override_console, "override\n").expect("write override console.fab");

    let write_pkg = |name: &str, paths_extra: &str, manifest_extra: &str| -> PathBuf {
        let pkg = temp.path().join(name);
        let entry = pkg.join("src/main.fab");
        std::fs::create_dir_all(entry.parent().expect("package src")).expect("create package src");
        std::fs::write(&entry, "main {\n}\n").expect("write main.fab");
        std::fs::write(
            pkg.join("faber.toml"),
            format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n{paths_extra}{manifest_extra}"
            ),
        )
        .expect("write faber.toml");
        let discovered = crate::package::discover_package(&pkg);
        assert!(
            discovered.is_ok(),
            "test package `{name}` must pass discovery and manifest validation: {:?}",
            discovered.err()
        );
        pkg
    };

    let plain_pkg = write_pkg("plain", "", "");
    let norma_dep_pkg = write_pkg("norma-dep", "", "[dependencies]\nnorma = \"1.0.0\"\n");
    let faber_dep_pkg = write_pkg("faber-dep", "", "[dependencies]\nfaber = \"1.0.0\"\n");
    let manifest_home_pkg = write_pkg("manifest-home", "library_home = \"vendor-libs\"\n", "");
    let single_file = temp.path().join("standalone.fab");
    std::fs::write(&single_file, "main {\n}\n").expect("write standalone.fab");
    assert!(
        crate::package::discover_package(&single_file).is_ok(),
        "standalone file must pass discovery"
    );

    // Baseline: no override resolves from the bundled Norma distribution.
    assert!(uses_builtin_norma(Some(&empty_home), &plain_pkg));
    assert!(uses_builtin_norma(Some(&empty_home), &single_file));
    radix::program::set_configured_library_home(Some(empty_home.clone()));
    assert!(uses_builtin_norma(None, &plain_pkg));

    // (a) Library home containing a `norma/` checkout overrides bundled Norma.
    assert!(!uses_builtin_norma(Some(&override_home), &plain_pkg));
    assert!(!uses_builtin_norma(Some(&override_home), &single_file));
    radix::program::set_configured_library_home(Some(override_home));
    assert!(!uses_builtin_norma(None, &plain_pkg));

    // (b) Manifest `[dependencies]` naming `norma` or `faber` keeps inline emission.
    radix::program::set_configured_library_home(Some(empty_home.clone()));
    assert!(!uses_builtin_norma(Some(&empty_home), &norma_dep_pkg));
    assert!(!uses_builtin_norma(Some(&empty_home), &faber_dep_pkg));
    assert!(!uses_builtin_norma(None, &norma_dep_pkg));
    assert!(!uses_builtin_norma(None, &faber_dep_pkg));

    // (c) Manifest `[paths] library_home` keeps inline emission.
    assert!(!uses_builtin_norma(Some(&empty_home), &manifest_home_pkg));
    assert!(!uses_builtin_norma(None, &manifest_home_pkg));
}

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn env_guard() -> MutexGuard<'static, ()> {
    ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct ConfiguredHomeReset;

impl ConfiguredHomeReset {
    fn clear() -> Self {
        radix::program::set_configured_library_home(None);
        radix::program::set_norma_fallback_library_home(None);
        Self
    }
}

impl Drop for ConfiguredHomeReset {
    fn drop(&mut self) {
        radix::program::set_configured_library_home(None);
        radix::program::set_norma_fallback_library_home(None);
    }
}

/// Restore the process working directory when the test ends, including on a
/// failed assertion.
struct RestoreCwd(PathBuf);

impl RestoreCwd {
    fn enter(dir: &Path) -> Self {
        let previous = std::env::current_dir().expect("current dir");
        std::env::set_current_dir(dir).expect("set current dir");
        Self(previous)
    }
}

impl Drop for RestoreCwd {
    fn drop(&mut self) {
        std::env::set_current_dir(&self.0).expect("restore current dir");
    }
}

#[test]
fn embedded_library_home_holds_norma_when_home_unset() {
    let _guard = env_guard();
    let home = default_library_home();
    assert!(home.is_some());
    assert_eq!(home.unwrap(), PathBuf::from("<faber-embedded-stdlib>"));
    assert!(stdlib_bundle().modules.contains_key("fs"));
}

#[test]
fn configured_home_falls_back_to_embedded_norma_and_shadows_it_when_present() {
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();

    let configured_home = tempfile::tempdir().expect("configured home");
    radix::program::set_configured_library_home(Some(configured_home.path().to_path_buf()));
    let embedded_home = embedded_library_home().expect("embedded Norma home");
    let resolver = default_library_resolver();

    for specifier in ["norma:fs", "norma:fault"] {
        let module = resolver
            .resolve(specifier)
            .expect("resolve embedded Norma")
            .expect("provider import");
        assert_eq!(
            module.interface_path,
            embedded_home.join(format!(
                "norma/src/{}.fab",
                specifier.trim_start_matches("norma:")
            ))
        );
    }

    let local_fs = configured_home.path().join("norma/src/fs.fab");
    std::fs::create_dir_all(local_fs.parent().expect("Norma source parent"))
        .expect("create local Norma source root");
    std::fs::write(&local_fs, "local Norma override\n").expect("write local Norma override");

    let resolver = default_library_resolver();
    let module = resolver
        .resolve("norma:fs")
        .expect("resolve configured Norma")
        .expect("provider import");
    assert_eq!(module.interface_path, local_fs);

    let error = resolver
        .resolve("norma:fault")
        .expect_err("an existing configured Norma checkout shadows embedded modules");
    assert!(matches!(
        error,
        radix::program::library::LibraryResolveError::ModuleUnknown { .. }
    ));
}

#[test]
fn unset_home_records_embedded_provenance() {
    let _guard = env_guard();
    let resolved = resolved_library_home().expect("embedded home");
    assert_eq!(resolved.source, LibraryHomeSource::Embedded);
    assert!(stdlib_bundle().modules.contains_key("fs"));
}

#[test]
fn emit_gate_installs_an_embedded_home_that_serves_norma_text() {
    // The relocated-binary refusal: with no in-tree `native/norma/` and no configured
    // home, the single-file emit lanes refused `norma:*` imports with PKG001
    // `unknown_library_module`. The dispatch gate must install the embedded
    // home as the configured setting, and that home must hold the refused
    // module surface.
    let _guard = env_guard();
    let embedded = resolved_library_home().expect("embedded home");
    assert_eq!(embedded.source, LibraryHomeSource::Embedded);

    let _configured = ConfiguredHomeReset::clear();
    configure_embedded_library_home_if_unset();

    let installed = radix::program::configured_library_home_setting()
        .expect("the emit gate installs the embedded home");
    assert_eq!(installed, embedded.path);
    assert_eq!(
        radix::program::norma_fallback_library_home_setting(),
        Some(embedded.path.clone()),
        "the gate configures embedded Norma as the secondary home"
    );
    assert!(stdlib_bundle().modules.contains_key("text"));
}

#[test]
fn configured_home_keeps_precedence_and_installs_embedded_norma_fallback() {
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();
    let configured_home = tempfile::tempdir().expect("configured home");
    let configured_path = configured_home.path().to_path_buf();
    radix::program::set_configured_library_home(Some(configured_path.clone()));

    configure_embedded_library_home_if_unset();

    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(configured_path),
        "the existing configured primary home remains unchanged"
    );
    assert_eq!(
        radix::program::norma_fallback_library_home_setting(),
        embedded_library_home(),
        "embedded Norma is installed as the secondary home"
    );
}

#[test]
fn configure_library_home_flag_wins_over_manifest() {
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();

    let root = tempfile::tempdir().expect("temp");
    let package = root.path().join("pkg");
    std::fs::create_dir_all(&package).expect("package dir");
    std::fs::write(
        package.join("faber.toml"),
        "[paths]\nlibrary_home = \"manifest-home\"\n",
    )
    .expect("manifest");
    let flag = root.path().join("flag-home");

    configure_library_home(Some(flag.as_path()), Some(package.as_path()));

    let resolved = resolved_library_home().expect("configured home");
    assert_eq!(resolved.path, flag);
    assert_eq!(resolved.source, LibraryHomeSource::Configured);
    assert_eq!(LibraryHomeSource::Configured.as_key(), "configured");
}

#[test]
fn configure_library_home_makes_a_relative_flag_absolute() {
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();

    configure_library_home(Some(Path::new("../relative-home")), None);

    let resolved = resolved_library_home().expect("configured home");
    assert!(resolved.path.is_absolute(), "{:?}", resolved.path);
    assert_eq!(
        resolved.path,
        std::env::current_dir()
            .expect("current directory")
            .join("../relative-home")
    );
}

#[test]
fn configure_library_home_reads_manifest_paths_key() {
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();

    let root = tempfile::tempdir().expect("temp");
    let package = root.path().join("pkg");
    std::fs::create_dir_all(package.join("src")).expect("package src");
    std::fs::write(
        package.join("faber.toml"),
        "[paths]\nlibrary_home = \"vendor/libs\"\n",
    )
    .expect("manifest");
    let probe = package.join("src/main.fab");

    configure_library_home(None, Some(probe.as_path()));

    let resolved = resolved_library_home().expect("manifest home");
    assert_eq!(resolved.path, package.join("vendor/libs"));
    assert_eq!(resolved.source, LibraryHomeSource::Configured);
}

#[test]
fn manifest_walk_from_a_relative_probe_reaches_the_manifest_above_cwd() {
    // From a package subdirectory, `faber format .` probes a relative path;
    // the ancestors of a relative start stop at the empty path, so the walk
    // never reached a manifest above the working directory. The probe must
    // be absolutized before walking.
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();

    let root = tempfile::tempdir().expect("temp");
    let package = root.path().join("pkg");
    std::fs::create_dir_all(package.join("src")).expect("package src");
    std::fs::write(
        package.join("faber.toml"),
        "[paths]\nlibrary_home = \"vendor/libs\"\n",
    )
    .expect("manifest");
    std::fs::write(package.join("src/main.fab"), "main {\n}\n").expect("source");

    // The walk absolutizes the probe through `current_dir()`, and getcwd
    // resolves a symlinked temp-root prefix (macOS `/var/folders/...` is
    // `/private/var/folders/...`), so the expected home is spelled from the
    // canonical temp root, not tempfile's spelling.
    let home = std::fs::canonicalize(root.path())
        .expect("canonical temp root")
        .join("pkg")
        .join("vendor/libs");

    let _cwd = RestoreCwd::enter(&package.join("src"));
    configure_library_home(None, Some(Path::new("main.fab")));

    let resolved = resolved_library_home().expect("manifest home");
    assert_eq!(
        resolved.path, home,
        "file probe must reach the manifest above the working directory"
    );
    drop(_cwd);

    // The directory form of the same probe (`faber format .`).
    let _cwd = RestoreCwd::enter(&package.join("src"));
    configure_library_home(None, Some(Path::new(".")));

    let resolved = resolved_library_home().expect("manifest home");
    assert_eq!(
        resolved.path, home,
        "directory probe must reach the manifest above the working directory"
    );
}

#[test]
fn reconfigure_library_home_for_input_resolves_each_input_independently() {
    // Several format inputs may sit under different manifests; each file
    // must resolve its own `[paths] library_home`, and a file whose manifest
    // selects none must not keep an earlier file's home.
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();

    let root = tempfile::tempdir().expect("temp");
    let with_home = root.path().join("with-home");
    std::fs::create_dir_all(with_home.join("src")).expect("package src");
    std::fs::write(
        with_home.join("faber.toml"),
        "[paths]\nlibrary_home = \"home-a\"\n",
    )
    .expect("manifest");
    let home_file = with_home.join("src/main.fab");
    std::fs::write(&home_file, "main {\n}\n").expect("source");
    let without_home = root.path().join("without-home");
    std::fs::create_dir_all(without_home.join("src")).expect("package src");
    let plain_file = without_home.join("src/main.fab");
    std::fs::write(&plain_file, "main {\n}\n").expect("source");

    reconfigure_library_home_for_input(&home_file, false);
    let resolved = resolved_library_home().expect("first package home");
    assert_eq!(resolved.path, with_home.join("home-a"));

    let second_package = root.path().join("second-package");
    std::fs::create_dir_all(second_package.join("src")).expect("second package src");
    std::fs::write(
        second_package.join("faber.toml"),
        "[paths]\nlibrary_home = \"home-b\"\n",
    )
    .expect("second manifest");
    let second_file = second_package.join("src/main.fab");
    std::fs::write(&second_file, "main {\n}\n").expect("second source");
    reconfigure_library_home_for_input(&second_file, true);
    let resolved = resolved_library_home().expect("second package home");
    assert_eq!(resolved.path, second_package.join("home-b"));

    reconfigure_library_home_for_input(&plain_file, false);
    assert!(
        radix::program::configured_library_home_setting().is_none(),
        "a later input without a manifest home must not keep the earlier home"
    );
    assert!(
        radix::program::norma_fallback_library_home_setting().is_none(),
        "a later input without an embedded fallback must clear it"
    );

    // With the embedded fallback (format is a gated command) the same file
    // resolves the embedded Norma home, the setting a single-input run gets.
    reconfigure_library_home_for_input(&plain_file, true);
    let embedded = PathBuf::from("<faber-embedded-stdlib>");
    let installed = radix::program::configured_library_home_setting().expect("embedded home");
    assert_eq!(installed, embedded);
    assert_eq!(
        radix::program::norma_fallback_library_home_setting(),
        Some(embedded.clone()),
        "each input installs the Norma-only secondary home"
    );
    assert!(stdlib_bundle().modules.contains_key("fs"));
}

#[test]
fn reconfigure_library_home_for_input_with_override_prefers_flag_over_manifest() {
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();

    let root = tempfile::tempdir().expect("temp");
    let package = root.path().join("pkg");
    std::fs::create_dir_all(package.join("src")).expect("package src");
    std::fs::write(
        package.join("faber.toml"),
        "[paths]\nlibrary_home = \"manifest-home\"\n",
    )
    .expect("manifest");
    let source = package.join("src/main.fab");
    std::fs::write(&source, "main {\n}\n").expect("source");
    let flag_home = root.path().join("flag-home");

    reconfigure_library_home_for_input_with_override(Some(&flag_home), &source, true);
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(flag_home),
        "explicit --library-home must win over per-file manifest [paths] library_home"
    );
    assert_eq!(
        radix::program::norma_fallback_library_home_setting(),
        embedded_library_home(),
        "embedded Norma fallback stays installed alongside the flag override"
    );
}

#[test]
fn specifier_identity_is_not_manifest_derived() {
    assert_eq!(specifier_identity("norma"), SpecifierIdentity::Builtin);
    assert_eq!(specifier_identity("triga"), SpecifierIdentity::Package);
    assert_eq!(specifier_identity("gradus"), SpecifierIdentity::Package);
    assert_eq!(specifier_identity("tela"), SpecifierIdentity::Package);
    assert_eq!(specifier_identity("pagina"), SpecifierIdentity::Package);
    assert_eq!(
        specifier_identity("anything-else"),
        SpecifierIdentity::Package
    );
}

#[test]
fn availability_uses_file_presence_and_does_not_need_cista_parse() {
    let root = tempfile::tempdir().expect("temp");
    let faber_pkg = root.path().join("triga");
    std::fs::create_dir_all(faber_pkg.join("src")).expect("triga src");
    std::fs::write(
        faber_pkg.join("faber.toml"),
        "[package]\nname = \"triga\"\n",
    )
    .expect("triga manifest");
    assert_eq!(
        library_availability(&faber_pkg),
        LibraryAvailability::FaberPackage
    );

    let cista = root.path().join("norma");
    std::fs::create_dir_all(cista.join("src")).expect("norma src");
    std::fs::write(cista.join("cista.toml"), "this is not toml {{{").expect("garbage cista");
    assert_eq!(
        library_availability(&cista),
        LibraryAvailability::CistaSourcePackage
    );

    assert_eq!(
        library_availability(&root.path().join("missing")),
        LibraryAvailability::NotFound
    );
    assert_eq!(LibraryAvailability::FaberPackage.as_key(), "faber-package");
    assert_eq!(
        LibraryAvailability::CistaSourcePackage.as_key(),
        "cista-source-package"
    );
    assert_eq!(SpecifierIdentity::Builtin.as_key(), "builtin");
    assert!(KNOWN_LIBRARIES.contains(&"norma"));
    assert_eq!(
        library_root_rule(&faber_pkg),
        Some(LibraryRootRule::FaberToml)
    );
    assert_eq!(
        library_root_rule(&cista),
        Some(LibraryRootRule::SrcFallback)
    );
    assert_eq!(LibraryRootRule::SrcFallback.as_key(), "src-fallback");
}

#[test]
fn user_home_dir_prefers_nonempty_home_and_falls_back_to_userprofile() {
    use std::ffi::OsStr;

    assert_eq!(
        user_home_dir_from(
            Some(OsStr::new("/home/alice")),
            Some(OsStr::new(r"C:\Users\alice"))
        ),
        Some(PathBuf::from("/home/alice"))
    );
    assert_eq!(
        user_home_dir_from(Some(OsStr::new("")), Some(OsStr::new(r"C:\Users\alice"))),
        Some(PathBuf::from(r"C:\Users\alice"))
    );
    assert_eq!(
        user_home_dir_from(None, Some(OsStr::new(r"C:\Users\alice"))),
        Some(PathBuf::from(r"C:\Users\alice"))
    );
    assert_eq!(user_home_dir_from(None, Some(OsStr::new(""))), None);
    assert_eq!(user_home_dir_from(None, None), None);
}

#[cfg(unix)]
#[test]
fn managed_library_home_prefers_running_toolchain_then_current_then_legacy() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path();
    let faber_home = home.join(".faber");
    let tc_38 = faber_home.join("toolchains/1.38.0");
    let tc_39 = faber_home.join("toolchains/1.39.0");
    let tc_38_bin = tc_38.join("bin/faber");
    let tc_39_bin = tc_39.join("bin/faber");
    std::fs::create_dir_all(tc_38.join("bin")).expect("38 bin");
    std::fs::create_dir_all(tc_38.join("libraries")).expect("38 libs");
    std::fs::create_dir_all(tc_39.join("bin")).expect("39 bin");
    std::fs::create_dir_all(tc_39.join("libraries")).expect("39 libs");
    std::fs::create_dir_all(faber_home.join("libraries")).expect("legacy libs");
    std::fs::write(&tc_38_bin, b"").expect("38 exe");
    std::fs::write(&tc_39_bin, b"").expect("39 exe");
    std::os::unix::fs::symlink("toolchains/1.39.0", faber_home.join("current"))
        .expect("current link");

    // Running 1.38.0 binary uses 1.38.0's own libraries dir even though `current` is 1.39.0.
    assert_eq!(
        managed_library_home_from(Some(home), Some(&tc_38_bin)),
        Some(std::fs::canonicalize(tc_38.join("libraries")).expect("canon 38 libs"))
    );

    // Local cargo dev binary outside any toolchain uses `current/libraries`.
    let dev_bin = tmp.path().join("workspace/target/debug/faber");
    assert_eq!(
        managed_library_home_from(Some(home), Some(&dev_bin)),
        Some(faber_home.join("current/libraries"))
    );

    // Removing `current` falls back to legacy `.faber/libraries`.
    std::fs::remove_file(faber_home.join("current")).expect("rm current");
    assert_eq!(
        managed_library_home_from(Some(home), Some(&dev_bin)),
        Some(faber_home.join("libraries"))
    );
}

// The host default is one-shot process state, so exercise both registered and unregistered
// cases in fresh test processes instead of resetting it or racing other tests.
#[test]
fn host_library_home_process_isolation() {
    for mode in ["registered", "unregistered"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "library::tests::host_library_home_child",
                "--nocapture",
            ])
            .env("FABER_HOST_LIBRARY_TEST_MODE", mode)
            .output()
            .expect("start isolated host-home test");
        assert!(
            output.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn host_library_home_child() {
    let Some(mode) = std::env::var_os("FABER_HOST_LIBRARY_TEST_MODE") else {
        return;
    };
    let _guard = env_guard();
    let _configured = ConfiguredHomeReset::clear();
    let temp = tempfile::tempdir().unwrap();
    let host = temp.path().join("host");
    let first = temp.path().join("first");
    let second = temp.path().join("second");
    let nested = first.join("nested");
    let plain = temp.path().join("plain");
    let flag = temp.path().join("flag");
    for dir in [&host, &first, &second, &nested, &plain, &flag] {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(temp.path().join("faber.toml"), "[package]\nname = 'root'\n").unwrap();
    std::fs::write(
        first.join("faber.toml"),
        "[paths]\nlibrary_home = 'libs-a'\n",
    )
    .unwrap();
    std::fs::write(
        second.join("faber.toml"),
        "[paths]\nlibrary_home = 'libs-b'\n",
    )
    .unwrap();
    // A nearer manifest with no home must stop the upward walk.
    std::fs::write(nested.join("faber.toml"), "[package]\nname = 'nested'\n").unwrap();

    if mode == "unregistered" {
        configure_library_home(None, Some(&plain));
        assert_eq!(radix::program::configured_library_home_setting(), None);
        reconfigure_library_home_for_input(&plain.join("main.fab"), false);
        assert_eq!(radix::program::configured_library_home_setting(), None);
        return;
    }

    assert!(set_host_library_home(temp.path().join("missing")).is_err());
    let file = temp.path().join("file");
    std::fs::write(&file, "not a directory").unwrap();
    assert!(set_host_library_home(file).is_err());
    {
        let _cwd = RestoreCwd::enter(temp.path());
        set_host_library_home(PathBuf::from("host")).unwrap();
    }
    assert!(set_host_library_home(flag.clone()).is_err());

    // `set_host_library_home` resolves relative paths against `current_dir()`, and `getcwd`
    // resolves symlinked temp-root prefixes (macOS `/var` -> `/private/var`), whereas
    // `tempfile`'s path preserves the original spelling.
    let expected_host = std::fs::canonicalize(&host).expect("canonical host path");

    // The host is visible even before command setup, including to package resolvers.
    assert_eq!(
        configured_or_managed_library_home(),
        Some(expected_host.clone())
    );
    let resolver = default_library_resolver();
    assert_eq!(
        resolver
            .resolve("norma:fs")
            .unwrap()
            .unwrap()
            .interface_path,
        embedded_library_home().unwrap().join("norma/src/fs.fab")
    );

    configure_library_home(None, Some(&first));
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(first.join("libs-a"))
    );
    // An already-configured home is preserved while embedded Norma fallback is installed.
    radix::program::set_norma_fallback_library_home(None);
    configure_embedded_library_home_if_unset();
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(first.join("libs-a"))
    );
    assert_eq!(
        radix::program::norma_fallback_library_home_setting(),
        embedded_library_home()
    );
    configure_library_home(None, Some(&plain));
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(expected_host.clone())
    );
    // Clear both settings so the host-install branch runs directly.
    radix::program::set_configured_library_home(None);
    radix::program::set_norma_fallback_library_home(None);
    configure_embedded_library_home_if_unset();
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(expected_host.clone())
    );
    assert!(!radix::program::configured_library_home_is_managed());
    assert_eq!(
        radix::program::norma_fallback_library_home_setting(),
        embedded_library_home()
    );

    for (dir, expected) in [
        (&first, first.join("libs-a")),
        (&second, second.join("libs-b")),
        (&nested, expected_host.clone()),
        (&plain, expected_host.clone()),
    ] {
        reconfigure_library_home_for_input(&dir.join("main.fab"), true);
        assert_eq!(
            radix::program::configured_library_home_setting(),
            Some(expected)
        );
    }
    reconfigure_library_home_for_input(&plain.join("main.fab"), false);
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(expected_host)
    );
    reconfigure_library_home_for_input_with_override(Some(&flag), &first.join("main.fab"), true);
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(flag.clone())
    );
    configure_library_home(Some(&flag), Some(&second));
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(flag)
    );
}
