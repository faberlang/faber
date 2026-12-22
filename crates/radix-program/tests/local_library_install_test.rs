use faber_cli::package::local_install::{install, list, remove, update};
use std::path::Path;

#[cfg(unix)]
fn package(dir: &Path, provider: &str, version: &str) {
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(dir.join("faber.toml"), format!(
        "[package]\nname = \"demo\"\nversion = \"{version}\"\n[library]\nprovider = \"{provider}\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n"
    )).unwrap();
    std::fs::write(
        dir.join("src/hello.fab"),
        format!(
            "@ public\nfn hello() → signed {{\n  return {}\n}}\n",
            version.split('.').next().unwrap()
        ),
    )
    .unwrap();
}

#[cfg(unix)]
#[test]
fn snapshot_lifecycle_and_failed_update_preserves_active_library() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("source");
    package(&source, "demo", "1.0.0");
    install(&home, &source).unwrap();
    let active = home.join("libraries/demo/src/hello.fab");
    assert_eq!(
        std::fs::read_to_string(&active).unwrap(),
        "@ public\nfn hello() → signed {\n  return 1\n}\n"
    );
    let resolver = radix_program::library::LibraryResolver::new(home.join("libraries"));
    let module = resolver.resolve("demo:hello").unwrap().unwrap();
    assert_eq!(
        std::fs::read_to_string(module.interface_path).unwrap(),
        "@ public\nfn hello() → signed {\n  return 1\n}\n"
    );
    assert_eq!(list(&home).unwrap()[0].version, "1.0.0");
    let receipt = |home: &Path| -> toml::Value {
        let link = std::fs::read_link(home.join("libraries/demo")).unwrap();
        toml::from_str(
            &std::fs::read_to_string(link.parent().unwrap().join("receipt.toml")).unwrap(),
        )
        .unwrap()
    };
    let before = receipt(&home);
    assert_eq!(before["sha256"].as_str().unwrap().len(), 64);
    assert_eq!(before["provider"].as_str().unwrap(), "demo");
    package(&source, "demo", "2.0.0");
    assert_eq!(
        std::fs::read_to_string(&active).unwrap(),
        "@ public\nfn hello() → signed {\n  return 1\n}\n"
    );
    update(&home, "demo").unwrap();
    assert_eq!(
        std::fs::read_to_string(&active).unwrap(),
        "@ public\nfn hello() → signed {\n  return 2\n}\n"
    );
    assert_ne!(receipt(&home)["sha256"], before["sha256"]);
    std::fs::write(source.join("src/hello.fab"), "not valid faber {{{").unwrap();
    assert!(update(&home, "demo").is_err());
    assert_eq!(
        std::fs::read_to_string(&active).unwrap(),
        "@ public\nfn hello() → signed {\n  return 2\n}\n"
    );
    std::fs::write(
        source.join("src/hello.fab"),
        "@ public\nfn hello() → signed {\n  return missing_name\n}\n",
    )
    .unwrap();
    assert!(update(&home, "demo").is_err());
    assert_eq!(
        std::fs::read_to_string(&active).unwrap(),
        "@ public\nfn hello() → signed {\n  return 2\n}\n"
    );
    package(&source, "demo", "2.0.0");
    std::os::unix::fs::symlink(temp.path(), source.join("escape")).unwrap();
    assert!(update(&home, "demo").is_err());
    assert_eq!(
        std::fs::read_to_string(&active).unwrap(),
        "@ public\nfn hello() → signed {\n  return 2\n}\n"
    );
    std::fs::remove_file(source.join("escape")).unwrap();
    package(&source, "other", "3.0.0");
    assert!(update(&home, "demo").is_err());
    assert_eq!(
        std::fs::read_to_string(&active).unwrap(),
        "@ public\nfn hello() → signed {\n  return 2\n}\n"
    );
    assert_eq!(list(&home).unwrap()[0].version, "2.0.0");
    remove(&home, "demo").unwrap();
    assert!(!active.exists());
    assert!(list(&home).unwrap().is_empty());
    assert!(source.exists());
}

#[cfg(unix)]
#[test]
fn snapshots_refuse_reserved_collisions_symlinks_and_executable_roles() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("source");
    package(&source, "norma", "1.0.0");
    assert!(install(&home, &source).is_err());
    package(&source, "demo", "1.0.0");
    symlink(temp.path(), source.join("escape")).unwrap();
    assert!(install(&home, &source).is_err());
    assert!(!home.join("libraries/demo").exists());
    std::fs::remove_file(source.join("escape")).unwrap();
    let manifest = source.join("faber.toml");
    let text = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(
        &manifest,
        format!("{text}\n[emitter]\ntarget = \"demo\"\nentry = \"main.fab\"\n"),
    )
    .unwrap();
    assert!(install(&home, &source).is_err());
    std::fs::write(&manifest, text).unwrap();
    std::fs::create_dir_all(home.join("libraries")).unwrap();
    std::fs::write(home.join("libraries/demo"), "unmanaged").unwrap();
    assert!(install(&home, &source).is_err());
    assert!(remove(&home, "demo").is_err());
    assert_eq!(
        std::fs::read_to_string(home.join("libraries/demo")).unwrap(),
        "unmanaged"
    );
}

#[cfg(unix)]
#[test]
fn oversize_and_recursive_package_are_rejected_without_activation() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("source");
    package(&source, "demo", "1.0.0");
    let large = std::fs::File::create(source.join("large")).unwrap();
    large.set_len(128 * 1024 * 1024 + 1).unwrap();
    assert!(install(&home, &source).is_err());
    assert!(!home.join("libraries/demo").exists());
    std::fs::remove_file(source.join("large")).unwrap();
    assert!(install(&source.join("nested-home"), &source).is_err());
    assert!(!source.join("nested-home/libraries/demo").exists());
}

#[cfg(unix)]
#[test]
fn package_names_and_foreign_active_links_are_not_overwritten() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let first = temp.path().join("first");
    let second = temp.path().join("second");
    package(&first, "demo", "1.0.0");
    package(&second, "other", "1.0.0");
    install(&home, &first).unwrap();
    assert!(install(&home, &second).is_err());
    let active = home.join("libraries/demo");
    std::fs::remove_file(&active).unwrap();
    symlink(&second, &active).unwrap();
    assert!(update(&home, "demo").is_err());
    assert!(remove(&home, "demo").is_err());
    assert_eq!(std::fs::read_link(active).unwrap(), second);
}

#[cfg(unix)]
#[test]
fn concurrent_updates_keep_an_active_snapshot() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("source");
    package(&source, "demo", "1.0.0");
    install(&home, &source).unwrap();
    package(&source, "demo", "2.0.0");
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
    let threads: Vec<_> = (0..2)
        .map(|_| {
            let home = home.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                update(&home, "demo")
            })
        })
        .collect();
    barrier.wait();
    for thread in threads {
        thread.join().unwrap().unwrap();
    }
    assert!(
        std::fs::read_to_string(home.join("libraries/demo/src/hello.fab"))
            .unwrap()
            .contains("return 2")
    );
    assert_eq!(list(&home).unwrap().len(), 1);
}

#[cfg(unix)]
#[test]
fn update_waits_for_the_shared_mutation_lock() {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    const LOCK_EX: i32 = 2;
    const LOCK_UN: i32 = 8;
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("source");
    package(&source, "demo", "1.0.0");
    install(&home, &source).unwrap();
    let lock = std::fs::File::open(home.join(".library-lock")).unwrap();
    assert_eq!(unsafe { flock(lock.as_raw_fd(), LOCK_EX) }, 0);
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        done_tx.send(update(&home, "demo")).unwrap();
    });
    started_rx.recv().unwrap();
    let early = done_rx.recv_timeout(std::time::Duration::from_millis(500));
    assert_eq!(unsafe { flock(lock.as_raw_fd(), LOCK_UN) }, 0);
    assert!(matches!(
        early,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    ));
    done_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .unwrap()
        .unwrap();
    worker.join().unwrap();
}

#[cfg(unix)]
#[test]
fn declared_workspace_member_lifecycle_and_path_safety() {
    use faber_cli::package::local_install::workspace_member;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("workspace");
    let member = root.join("nested/demo");
    package(&member, "demo", "1.0.0");
    std::fs::write(
        root.join("faber.toml"),
        "[workspace]\nmembers = [\"nested/demo\", \"escape\"]\n",
    )
    .unwrap();
    let home = temp.path().join("home");
    let selected = workspace_member(&root, "nested/demo").unwrap();
    assert_eq!(selected, member.canonicalize().unwrap());
    faber_cli::package::local_install::install_workspace(&home, &root, "nested/demo").unwrap();
    assert_eq!(list(&home).unwrap()[0].version, "1.0.0");
    let active = std::fs::read_link(home.join("libraries/demo")).unwrap();
    let receipt: toml::Value = toml::from_str(
        &std::fs::read_to_string(active.parent().unwrap().join("receipt.toml")).unwrap(),
    )
    .unwrap();
    assert_eq!(receipt["workspace"]["member"].as_str(), Some("nested/demo"));
    package(&member, "demo", "2.0.0");
    update(&home, "demo").unwrap();
    assert_eq!(list(&home).unwrap()[0].version, "2.0.0");
    std::fs::write(root.join("faber.toml"), "[workspace]\nmembers = []\n").unwrap();
    assert!(update(&home, "demo").is_err());
    assert_eq!(list(&home).unwrap()[0].version, "2.0.0");
    std::fs::write(
        root.join("faber.toml"),
        "[workspace]\nmembers = [\"nested/demo\", \"escape\"]\n",
    )
    .unwrap();
    remove(&home, "demo").unwrap();
    assert!(workspace_member(&root, "nested").is_err());
    assert!(workspace_member(&root, "../workspace/nested/demo").is_err());
    assert!(workspace_member(&root, "/etc").is_err());
    std::os::unix::fs::symlink(temp.path(), root.join("escape")).unwrap();
    assert!(workspace_member(&root, "escape").is_err());
    std::fs::remove_file(root.join("faber.toml")).unwrap();
    let other_manifest = temp.path().join("other.toml");
    std::fs::write(
        &other_manifest,
        "[workspace]\nmembers = [\"nested/demo\"]\n",
    )
    .unwrap();
    std::os::unix::fs::symlink(other_manifest, root.join("faber.toml")).unwrap();
    assert!(workspace_member(&root, "nested/demo").is_err());
}
