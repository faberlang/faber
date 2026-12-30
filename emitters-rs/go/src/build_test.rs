use super::*;

#[test]
fn cached_go_runtime_reuses_stable_dir_and_builds() {
    const PROBE: &str = "FABER_CACHE_TEST_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let cache = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "build::tests::cached_go_runtime_reuses_stable_dir_and_builds",
                "--nocapture",
            ])
            .env(PROBE, "1")
            .env("FABER_CACHE_DIR", cache.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let handles: Vec<_> = (0..8)
        .map(|_| std::thread::spawn(ensure_cached_go_runtime))
        .collect();
    let paths: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().expect("cache thread").expect("cache runtime"))
        .collect();
    let first = paths[0].clone();
    assert!(paths.iter().all(|path| path == &first));
    for (name, contents) in crate::runtime_files::FILES {
        assert_eq!(fs::read_to_string(first.join(name)).unwrap(), *contents);
    }
    let second = ensure_cached_go_runtime().expect("warm Go runtime cache");
    assert_eq!(first, second);
    assert!(first.join("go.mod").is_file());
    if Command::new("go").arg("version").output().is_err() {
        return;
    }
    let bytes =
        build("package main\nimport \"faber/rt\"\nfunc main() { _ = rt.DisplayVerum(true) }\n")
            .expect("build minimal Go program against cached faber/rt");
    assert!(!bytes.is_empty());
}

#[test]
fn format_go_mod_replace_path_strips_windows_verbatim_prefixes() {
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new("/tmp/faber-cache/go-runtime/abc")),
        "\"/tmp/faber-cache/go-runtime/abc\""
    );
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new(r"C:\cache\go-runtime\abc")),
        "\"C:/cache/go-runtime/abc\""
    );
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new(r"\\?\C:\cache\go-runtime\abc")),
        "\"C:/cache/go-runtime/abc\""
    );
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new(
            r"\\?\UNC\server\share\cache\go-runtime\abc"
        )),
        "\"//server/share/cache/go-runtime/abc\""
    );
}

#[test]
fn prune_runtime_cache_removes_only_old_digest_slots() {
    use std::time::{Duration, SystemTime};
    let root = tempfile::tempdir().unwrap();
    let active = root.path().join("a".repeat(32));
    let old = root.path().join("b".repeat(32));
    let recent = root.path().join("c".repeat(32));
    let stage = root.path().join(".stage-test");
    let other = root.path().join("other");
    for path in [&active, &old, &recent, &stage, &other] {
        fs::create_dir(path).unwrap();
        open_dir_for_touch(path)
            .unwrap()
            .set_times(
                fs::FileTimes::new()
                    .set_modified(SystemTime::now() - Duration::from_secs(60 * 24 * 60 * 60)),
            )
            .unwrap();
    }
    open_dir_for_touch(&recent)
        .unwrap()
        .set_times(fs::FileTimes::new().set_modified(SystemTime::now()))
        .unwrap();
    prune_runtime_cache(root.path(), &active);
    assert!(!old.exists());
    for path in [&active, &recent, &stage, &other] {
        assert!(path.exists());
    }
    assert!(
        fs::metadata(&active)
            .unwrap()
            .modified()
            .unwrap()
            .elapsed()
            .unwrap_or(Duration::ZERO)
            < Duration::from_secs(30 * 24 * 60 * 60)
    );
}

#[test]
fn executable_filename_matches_platform() {
    #[cfg(windows)]
    assert_eq!(executable_filename(), "artifact.exe");
    #[cfg(not(windows))]
    assert_eq!(executable_filename(), "artifact");
}
