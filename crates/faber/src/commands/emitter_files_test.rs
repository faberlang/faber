use super::*;

#[test]
fn package_files_preserve_unrelated_and_reject_invalid_rebuilds() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let build = |bytes: &[u8]| publish(root, "demo", "txt", bytes);
    let first = br#"{"entry":"start.txt","files":[{"path":"start.txt","text":"ok"},{"path":"sub/a.txt","text":"old"}]}"#;
    fs::write(root.join("keep.txt"), "untouched").unwrap();
    build(first).unwrap();
    build(first).unwrap();
    for name in [
        "../x.txt",
        "/x.txt",
        "C:/x.txt",
        "x//a.txt",
        "START.txt",
        "bad.fab",
        "keep.txt",
    ] {
        let bad = String::from_utf8(first.to_vec())
            .unwrap()
            .replace("sub/a.txt", name)
            .replace("ok", "bad");
        assert!(build(bad.as_bytes()).is_err());
        assert_eq!(fs::read_to_string(root.join("start.txt")).unwrap(), "ok");
        assert_eq!(fs::read_to_string(root.join("sub/a.txt")).unwrap(), "old");
    }
    build(br#"{"entry":"start.txt","files":[{"path":"start.txt","text":"new"}]}"#).unwrap();
    assert!(!root.join("sub/a.txt").exists());
    assert_eq!(
        fs::read_to_string(root.join("keep.txt")).unwrap(),
        "untouched"
    );
}

#[cfg(unix)]
#[test]
fn package_files_refuse_symlinked_parents_and_stale_links() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let destination = other.path().join("target.txt");
    fs::write(&destination, "keep").unwrap();
    symlink(other.path(), root.path().join("dir")).unwrap();
    let build = |bytes: &[u8]| publish(root.path(), "demo", "txt", bytes);
    assert!(
        build(br#"{"entry":"dir/main.txt","files":[{"path":"dir/main.txt","text":"bad"}]}"#)
            .is_err()
    );
    assert!(!other.path().join("main.txt").exists());
    symlink(&destination, root.path().join("old.txt")).unwrap();
    fs::write(
        root.path().join(".faber-demo-modules.json"),
        r#"{"files":["old.txt"]}"#,
    )
    .unwrap();
    assert!(build(br#"{"entry":"main.txt","files":[{"path":"main.txt","text":"new"}]}"#).is_err());
    assert!(!root.path().join("main.txt").exists());
    assert_eq!(fs::read_to_string(destination).unwrap(), "keep");
}

#[test]
fn package_files_require_an_entry_and_exact_paths() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("unused");
    for wire in [
        r#"{"entry":"main.txt","files":[]}"#,
        r#"{"entry":"Main.txt","files":[{"path":"main.txt","text":"ok"}]}"#,
        r#"{"entry":"main.txt","files":[{"path":"main.txt","text":"ok"},{"path":"main.txt","text":"other"}]}"#,
    ] {
        assert!(publish(&root, "demo", "txt", wire.as_bytes()).is_err());
        assert!(!root.exists());
    }
}
