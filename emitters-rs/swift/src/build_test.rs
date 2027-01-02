use super::*;
use std::fs;

#[test]
fn stale_cache_slots_are_pruned_without_removing_live_or_active_slots() {
    let root = tempfile::tempdir().unwrap();
    let old = root.path().join("aaaaaaaaaaaaaaaaaaaaaaaa");
    let live = root.path().join("bbbbbbbbbbbbbbbbbbbbbbbb");
    for dir in [&old] {
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join(".ready"), "ready").unwrap();
        let file = std::fs::File::open(dir).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(
            std::time::SystemTime::now() - std::time::Duration::from_secs(31 * 24 * 60 * 60),
        ))
        .unwrap();
    }
    // A shared lease prevents pruning while a different slot is in use.
    let active = cache_lease(root.path(), &old).unwrap();
    std::fs::create_dir(&live).unwrap();
    std::fs::write(live.join(".ready"), "ready").unwrap();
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
    let _lease = cache_lease(root.path(), &live).unwrap();
    assert!(!old.exists());
    assert!(live.join(".ready").is_file());
}

#[test]
fn runtime_cache_requires_all_artifacts() {
    let root = tempfile::tempdir().unwrap();
    let names = [".ready", "libFaberRuntime.a", "FaberRuntime.swiftmodule"];
    assert!(!runtime_cache_ready(root.path()));
    for name in names {
        fs::write(root.path().join(name), "").unwrap();
    }
    assert!(runtime_cache_ready(root.path()));
    for name in names {
        fs::remove_file(root.path().join(name)).unwrap();
        assert!(!runtime_cache_ready(root.path()));
        fs::write(root.path().join(name), "").unwrap();
    }
}

#[test]
fn executable_filename_matches_platform() {
    #[cfg(windows)]
    assert_eq!(executable_filename(), "program.exe");
    #[cfg(not(windows))]
    assert_eq!(executable_filename(), "program");
}
