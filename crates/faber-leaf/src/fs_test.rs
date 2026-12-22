use super::{Arg, Reply, is_route, serve};
use crate::FsErrorKind;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TestTempDir(PathBuf);

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_path(label: &str) -> (TestTempDir, PathBuf) {
    // The PID separates concurrent test binaries; the counter separates tests
    // in one binary. create_dir also safely skips any stale path from PID reuse.
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temp_root = std::env::temp_dir();
    let dir = loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = temp_root.join(format!("faber-leaf-fs-{label}-{}-{n}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => break path,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => panic!("create test temp directory {}: {error}", path.display()),
        }
    };
    let path = dir.join(label);
    (TestTempDir(dir), path)
}

fn serve_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("fs route")
        .unwrap_or_else(|err| panic!("{route} failed: {err}"))
}

#[test]
fn unknown_route_is_not_this_leaf() {
    assert!(!is_route("consolum:dic"));
    assert!(serve("consolum:dic", &[]).is_none());
}

#[test]
fn write_then_read_text_round_trips() {
    let (_temp, path) = temp_path("roundtrip");
    let path_text = path.to_string_lossy().into_owned();
    assert!(matches!(
        serve_ok(
            "solum:scribe",
            &[
                Arg::Str(path_text.clone()),
                Arg::Str("roundtrip-ok".to_owned()),
            ],
        ),
        Reply::Unit
    ));
    assert_eq!(
        serve_ok("solum:lege", &[Arg::Str(path_text)]),
        Reply::Str("roundtrip-ok".to_owned())
    );
    let _ = fs::remove_file(path);
}

#[test]
fn read_lines_splits_on_newlines() {
    let (_temp, path) = temp_path("lines");
    let path_text = path.to_string_lossy().into_owned();
    fs::write(&path, "one\ntwo\nthree\n").expect("write");
    assert_eq!(
        serve_ok("solum:carpe", &[Arg::Str(path_text)]),
        Reply::Strs(vec!["one".to_owned(), "two".to_owned(), "three".to_owned()])
    );
    let _ = fs::remove_file(path);
}

#[test]
fn find_reports_an_absolute_offset_or_minus_one() {
    let (_temp, path) = temp_path("find");
    let path_text = path.to_string_lossy().into_owned();
    fs::write(&path, "alpha beta gamma").expect("write");
    let find = |pattern: &str, offset: i64| {
        serve_ok(
            "solum:inveni",
            &[
                Arg::Str(path_text.clone()),
                Arg::Str(pattern.to_owned()),
                Arg::Int(offset),
                Arg::Int(64),
            ],
        )
    };
    assert_eq!(find("beta", 0), Reply::Int(6));
    assert_eq!(find("gamma", 6), Reply::Int(11), "offset is absolute");
    assert_eq!(
        find("alpha", 1),
        Reply::Int(-1),
        "a match before the range start is not found"
    );
    assert_eq!(
        find("", 4),
        Reply::Int(4),
        "an empty pattern matches at the range start"
    );
    let _ = fs::remove_file(path);
}

#[test]
fn missing_file_is_not_found() {
    let error = serve(
        "solum:lege",
        &[Arg::Str("/no/such/faber-leaf-file".to_owned())],
    )
    .expect("fs route")
    .expect_err("missing file");
    assert_eq!(error.kind(), FsErrorKind::NotFound);
}

#[test]
fn digest_file_streams_large_file() {
    const FILE_BYTES: usize = 64 * 1024 * 1024 + 1;
    static WRITE_BLOCK: [u8; 64 * 1024] = [0; 64 * 1024];
    let (_temp, path) = temp_path("digest-large");
    let mut file = fs::File::create(&path).expect("create digest fixture");
    let mut remaining = FILE_BYTES;
    while remaining > 0 {
        let count = remaining.min(WRITE_BLOCK.len());
        file.write_all(&WRITE_BLOCK[..count])
            .expect("write digest fixture block");
        remaining -= count;
    }
    drop(file);

    assert_eq!(
        serve_ok(
            "solum:digere",
            &[Arg::Str(path.to_string_lossy().into_owned())],
        ),
        Reply::Str("91990977345985aaf03af1358f4f989d7eaf985b58529efb72f613c588f6599a".to_owned())
    );
}

#[test]
fn digest_file_missing_path_retains_io_fault_facts() {
    let (_temp, path) = temp_path("digest-missing");
    let path_text = path.to_string_lossy().into_owned();
    let error = serve("solum:digere", &[Arg::Str(path_text.clone())])
        .expect("fs route")
        .expect_err("missing file");
    assert_eq!(error.kind(), FsErrorKind::NotFound);
    assert_eq!(error.path(), path_text);
}

#[test]
fn temp_dir_is_non_empty() {
    match serve_ok("solum:temporarium", &[]) {
        Reply::Str(path) => assert_ne!(path, ""),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn temp_dir_is_canonical_without_trailing_separator() {
    let Reply::Str(path) = serve_ok("solum:temporarium", &[]) else {
        panic!("expected string reply");
    };
    assert!(
        path == "/" || !path.ends_with('/'),
        "trailing slash: {path}"
    );
    if let Ok(canonical) = fs::canonicalize(std::env::temp_dir()) {
        assert_eq!(path, canonical.to_string_lossy());
    }
}

#[test]
fn status_reports_byte_length() {
    let (_temp, path) = temp_path("status");
    let path_text = path.to_string_lossy().into_owned();
    fs::write(&path, "stat").expect("write");
    let Reply::Map(fields) = serve_ok("solum:status", &[Arg::Str(path_text.clone())]) else {
        panic!("expected status map");
    };
    assert!(fields.contains(&("byte_length".to_owned(), Reply::Int(4))));
    assert!(fields.contains(&("is_directory".to_owned(), Reply::Bool(false))));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let expected = i64::from(
            fs::symlink_metadata(&path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o7777,
        );
        assert!(fields.contains(&("mode".to_owned(), Reply::Int(expected))));
        assert_eq!(
            serve_ok("solum:modus", &[Arg::Str(path_text)]),
            Reply::Int(expected)
        );
    }
    #[cfg(not(unix))]
    {
        assert!(fields.contains(&("mode".to_owned(), Reply::Int(0))));
        let error = serve("solum:modus", &[Arg::Str(path_text)])
            .expect("fs route")
            .expect_err("unix-only mode");
        assert_eq!(error.kind(), FsErrorKind::InvalidArgument);
    }
    let _ = fs::remove_file(path);
}

#[test]
fn extension_includes_the_dot() {
    assert_eq!(
        serve_ok("solum:suffixum", &[Arg::Str("a/b.fab".to_owned())]),
        Reply::Str(".fab".to_owned())
    );
}

#[test]
fn route_list_matches_serve() {
    for route in super::ROUTES {
        assert!(is_route(route), "{route} not recognized");
        assert!(serve(route, &[]).is_some(), "{route} not served");
    }
    assert!(!is_route("solum:nope"));
    assert!(serve("solum:nope", &[]).is_none());
}

#[test]
fn conde_replaces_text_and_bytes_completely() {
    let (_temp, dir) = temp_path("conde");
    fs::create_dir_all(&dir).expect("create dir");
    let path = dir.join("target.bin");
    let path_text = path.to_string_lossy().into_owned();
    assert!(matches!(
        serve_ok(
            "solum:funde",
            &[Arg::Str(path_text.clone()), Arg::Bytes(b"old".to_vec())],
        ),
        Reply::Unit
    ));
    assert_eq!(fs::read(&path).expect("read"), b"old".as_slice());
    assert!(matches!(
        serve_ok(
            "solum:conde",
            &[
                Arg::Str(path_text.clone()),
                Arg::Str("new-complete".to_owned()),
            ],
        ),
        Reply::Unit
    ));
    assert_eq!(
        fs::read(&path).expect("read"),
        b"new-complete".as_slice(),
        "text replace must not leave old bytes"
    );
    assert!(matches!(
        serve_ok(
            "solum:conde",
            &[Arg::Str(path_text), Arg::Bytes(vec![0x00, 0xff, 0x10]),],
        ),
        Reply::Unit
    ));
    assert_eq!(
        fs::read(&path).expect("read"),
        vec![0x00, 0xff, 0x10],
        "bytes replace must be exact, non-UTF-8 included"
    );
    let names: Vec<_> = fs::read_dir(&dir)
        .expect("read dir")
        .map(|entry| entry.expect("entry").file_name())
        .collect();
    assert_eq!(
        names,
        vec![std::ffi::OsString::from("target.bin")],
        "no conde temporary may survive"
    );
    let _ = fs::remove_dir_all(dir);
}

#[cfg(unix)]
#[test]
fn conde_failure_leaves_old_file_intact() {
    use std::os::unix::fs::PermissionsExt;
    let (_temp, dir) = temp_path("conde-failure");
    fs::create_dir_all(&dir).expect("create dir");
    let target = dir.join("target.bin");
    fs::write(&target, b"old-complete").expect("write old");
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o500)).expect("read-only dir");

    let error = serve(
        "solum:conde",
        &[
            Arg::Str(target.to_string_lossy().into_owned()),
            Arg::Str("new".to_owned()),
        ],
    )
    .expect("fs route")
    .expect_err("a read-only directory must refuse the temporary");
    assert_eq!(error.kind(), FsErrorKind::Permission);

    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("restore dir");
    assert_eq!(
        fs::read(&target).expect("read target"),
        b"old-complete".as_slice(),
        "the failed replace must leave the old complete file"
    );
    let names: Vec<_> = fs::read_dir(&dir)
        .expect("read dir")
        .map(|entry| entry.expect("entry").file_name())
        .collect();
    assert_eq!(
        names,
        vec![std::ffi::OsString::from("target.bin")],
        "the failed replace must not leave a temporary behind"
    );
    let _ = fs::remove_dir_all(dir);
}

#[cfg(unix)]
#[test]
fn conde_fails_before_replacing_when_the_directory_cannot_be_read() {
    use std::os::unix::fs::PermissionsExt;
    let (_temp, dir) = temp_path("conde-unreadable-dir");
    fs::create_dir_all(&dir).expect("create dir");
    let target = dir.join("target.bin");
    fs::write(&target, b"old-complete").expect("write old");
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o300)).expect("write-only dir");
    if fs::read_dir(&dir).is_ok() {
        // Root ignores the permission bits, so the condition cannot be staged.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("restore dir");
        let _ = fs::remove_dir_all(dir);
        return;
    }

    let error = serve(
        "solum:conde",
        &[
            Arg::Str(target.to_string_lossy().into_owned()),
            Arg::Str("new".to_owned()),
        ],
    )
    .expect("fs route")
    .expect_err("a directory that cannot be read cannot be flushed");
    assert_eq!(error.kind(), FsErrorKind::Permission);

    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("restore dir");
    assert_eq!(
        fs::read(&target).expect("read target"),
        b"old-complete".as_slice(),
        "the refusal must arrive before the target is replaced"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn conde_directory_target_errors_and_leaves_no_temporary() {
    let (_temp, dir) = temp_path("conde-directory");
    fs::create_dir_all(&dir).expect("create dir");
    let sibling = dir.join("sibling.bin");
    fs::write(&sibling, b"sibling").expect("write sibling");
    let target_dir = dir.join("target-dir");
    fs::create_dir(&target_dir).expect("create target dir");

    serve(
        "solum:conde",
        &[
            Arg::Str(target_dir.to_string_lossy().into_owned()),
            Arg::Bytes(vec![1, 2, 3]),
        ],
    )
    .expect("fs route")
    .expect_err("a file cannot replace a directory");

    let mut names: Vec<_> = fs::read_dir(&dir)
        .expect("read dir")
        .map(|entry| entry.expect("entry").file_name())
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec![
            std::ffi::OsString::from("sibling.bin"),
            std::ffi::OsString::from("target-dir"),
        ],
        "only the pre-existing entries may remain, and no .faber-conde temporary"
    );
    assert!(target_dir.is_dir(), "the directory target was not modified");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn touch_updates_mtime_and_does_not_truncate() {
    let (_temp, path) = temp_path("touch");
    let path_text = path.to_string_lossy().into_owned();
    fs::write(&path, "content").expect("write");
    let file = fs::File::options().write(true).open(&path).expect("open");
    file.set_modified(std::time::SystemTime::UNIX_EPOCH)
        .expect("set old mtime");
    drop(file);
    let mut perms = fs::metadata(&path).expect("metadata").permissions();
    perms.set_readonly(true);
    fs::set_permissions(&path, perms).expect("readonly");

    assert!(matches!(
        serve_ok("solum:tange", &[Arg::Str(path_text.clone())]),
        Reply::Unit
    ));

    let modified = fs::metadata(&path)
        .expect("metadata")
        .modified()
        .expect("mtime");
    assert!(
        modified > std::time::SystemTime::UNIX_EPOCH,
        "touch must advance mtime"
    );
    assert_eq!(fs::read_to_string(&path).expect("read"), "content");
    let mut perms = fs::metadata(&path).expect("metadata").permissions();
    perms.set_readonly(false);
    let _ = fs::set_permissions(&path, perms);
    let _ = fs::remove_file(path);
}

#[test]
fn touch_creates_missing_file() {
    let (_temp, path) = temp_path("touch-create");
    let path_text = path.to_string_lossy().into_owned();
    assert!(matches!(
        serve_ok("solum:tange", &[Arg::Str(path_text)]),
        Reply::Unit
    ));
    assert_eq!(fs::read(&path).expect("read"), Vec::<u8>::new());
    let _ = fs::remove_file(path);
}

#[cfg(unix)]
#[test]
fn mode_follows_symlink() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let (_target_temp, target) = temp_path("mode-target");
    let (_link_temp, link) = temp_path("mode-link");
    fs::write(&target, "").expect("write");
    fs::set_permissions(&target, fs::Permissions::from_mode(0o640)).expect("perm");
    symlink(&target, &link).expect("symlink");
    let link_text = link.to_string_lossy().into_owned();
    let Reply::Int(mode) = serve_ok("solum:modus", &[Arg::Str(link_text)]) else {
        panic!("expected signed mode");
    };
    assert_eq!(mode, 0o640, "mode must follow the symlink");
    let _ = fs::remove_file(&link);
    let _ = fs::remove_file(&target);
}

#[test]
fn resolve_missing_path_falls_back_to_cwd() {
    let relative = "faber-leaf-resolve-missing";
    let Reply::Str(resolved) = serve_ok("solum:absolve", &[Arg::Str(relative.to_owned())]) else {
        panic!("expected string");
    };
    let cwd = std::env::current_dir().expect("cwd");
    assert_eq!(PathBuf::from(&resolved), cwd.join(relative));
    assert!(Path::new(&resolved).is_absolute());

    #[cfg(windows)]
    let absolute = r"C:\no\such\faber-leaf\resolve";
    #[cfg(not(windows))]
    let absolute = "/no/such/faber-leaf/resolve";
    assert_eq!(
        serve_ok("solum:absolve", &[Arg::Str(absolute.to_owned())]),
        Reply::Str(absolute.to_owned()),
        "an absolute path is returned as-is"
    );
}

#[cfg(unix)]
#[test]
fn advisory_lock_contention_shared_and_release() {
    let _guard = crate::test_support::handle_table_guard();
    let (_dir, path) = temp_path("lock");
    let path = path.to_string_lossy().into_owned();
    let args = |shared, timeout| [Arg::Str(path.clone()), Arg::Bool(shared), Arg::Int(timeout)];
    let Reply::Int(first) = serve_ok("seratura:acquire", &args(false, 0)) else {
        panic!()
    };
    let error = serve("seratura:acquire", &args(false, 20))
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind(), FsErrorKind::TimedOut);
    assert_eq!(error.path(), path);
    serve_ok("seratura:release", &[Arg::Int(first)]);
    let Reply::Int(a) = serve_ok("seratura:acquire", &args(true, 0)) else {
        panic!()
    };
    let Reply::Int(b) = serve_ok("seratura:acquire", &args(true, 0)) else {
        panic!()
    };
    assert_eq!(
        serve("seratura:acquire", &args(false, 0))
            .unwrap()
            .unwrap_err()
            .kind(),
        FsErrorKind::TimedOut
    );
    serve_ok("seratura:release", &[Arg::Int(a)]);
    serve_ok("seratura:release", &[Arg::Int(b)]);
    let Reply::Int(c) = serve_ok("seratura:acquire", &args(false, 0)) else {
        panic!()
    };
    serve_ok("seratura:release", &[Arg::Int(c)]);
    assert_eq!(
        serve("seratura:release", &[Arg::Int(c)])
            .unwrap()
            .unwrap_err()
            .kind(),
        FsErrorKind::Closed
    );
}

#[cfg(unix)]
fn probe_os_lock_free(path: &Path) -> bool {
    use std::os::fd::AsRawFd;
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open lock probe file");
    // SAFETY: `file` owns a live descriptor for the duration of the flock probe.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        // SAFETY: `file` holds the lock we just acquired.
        let _ = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
        true
    } else {
        assert_eq!(
            std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::WouldBlock
        );
        false
    }
}

#[cfg(unix)]
#[test]
fn advisory_lock_serializes_concurrent_writers() {
    let _guard = crate::test_support::handle_table_guard();
    let (_dir, lock_path) = temp_path("lock-writers");
    let data_path = lock_path.with_extension("data");
    let lock_text = lock_path.to_string_lossy().into_owned();
    let data_text = data_path.to_string_lossy().into_owned();
    let (tx, rx) = std::sync::mpsc::channel();

    let writer_lock = lock_text.clone();
    let writer_data = data_text.clone();
    let first = std::thread::spawn(move || {
        let Reply::Int(handle) = serve_ok(
            "seratura:acquire",
            &[Arg::Str(writer_lock), Arg::Bool(false), Arg::Int(0)],
        ) else {
            panic!()
        };
        tx.send(()).expect("signal lock held");
        std::thread::sleep(std::time::Duration::from_millis(40));
        serve_ok(
            "solum:conde",
            &[Arg::Str(writer_data), Arg::Str("writer-1\n".to_owned())],
        );
        serve_ok("seratura:release", &[Arg::Int(handle)]);
    });

    rx.recv().expect("writer 1 acquired lock");
    let Reply::Int(second) = serve_ok(
        "seratura:acquire",
        &[Arg::Str(lock_text), Arg::Bool(false), Arg::Int(2_000)],
    ) else {
        panic!()
    };
    let existing = fs::read_to_string(&data_path).expect("read writer 1 output");
    assert_eq!(existing, "writer-1\n");
    serve_ok(
        "solum:conde",
        &[
            Arg::Str(data_text),
            Arg::Str(format!("{existing}writer-2\n")),
        ],
    );
    serve_ok("seratura:release", &[Arg::Int(second)]);
    first.join().expect("writer 1 joined");
    assert_eq!(
        fs::read_to_string(&data_path).expect("read serialized output"),
        "writer-1\nwriter-2\n"
    );
}

#[cfg(unix)]
#[test]
fn advisory_lock_releases_on_scope_exit_and_on_error() {
    struct ScopedLock(i64);
    impl Drop for ScopedLock {
        fn drop(&mut self) {
            let _ = serve("seratura:release", &[Arg::Int(self.0)]);
        }
    }

    let _guard = crate::test_support::handle_table_guard();
    let (_dir, lock_path) = temp_path("lock-scope");
    let lock_text = lock_path.to_string_lossy().into_owned();
    let missing_text = lock_path
        .with_file_name("missing-file.txt")
        .to_string_lossy()
        .into_owned();

    // 1. Normal scope exit releases the OS flock immediately.
    {
        let Reply::Int(id) = serve_ok(
            "seratura:acquire",
            &[Arg::Str(lock_text.clone()), Arg::Bool(false), Arg::Int(0)],
        ) else {
            panic!()
        };
        let _scoped = ScopedLock(id);
        assert!(
            !probe_os_lock_free(&lock_path),
            "lock must be held in scope"
        );
        assert_eq!(
            serve(
                "seratura:acquire",
                &[Arg::Str(lock_text.clone()), Arg::Bool(false), Arg::Int(0)],
            )
            .unwrap()
            .unwrap_err()
            .kind(),
            FsErrorKind::TimedOut
        );
    }
    assert!(
        probe_os_lock_free(&lock_path),
        "lock must be released after normal scope exit"
    );

    // 2. Error return inside a locked scope releases the OS flock and preserves the error.
    let err = (|| -> Result<(), crate::FsError> {
        let Reply::Int(id) = serve(
            "seratura:acquire",
            &[Arg::Str(lock_text.clone()), Arg::Bool(false), Arg::Int(0)],
        )
        .unwrap()?
        else {
            panic!()
        };
        let _scoped = ScopedLock(id);
        assert!(
            !probe_os_lock_free(&lock_path),
            "lock must be held before error"
        );
        let _ = serve("solum:lege", &[Arg::Str(missing_text.clone())]).unwrap()?;
        Ok(())
    })()
    .unwrap_err();
    assert_eq!(err.kind(), FsErrorKind::NotFound);
    assert_eq!(err.path(), missing_text);
    assert!(
        probe_os_lock_free(&lock_path),
        "lock must be released on error exit"
    );

    // 3. Execution-boundary reset (e.g. unhandled fault teardown) releases all held locks.
    let Reply::Int(leaked_id) = serve_ok(
        "seratura:acquire",
        &[Arg::Str(lock_text.clone()), Arg::Bool(false), Arg::Int(0)],
    ) else {
        panic!()
    };
    assert!(!probe_os_lock_free(&lock_path));
    crate::reset_execution_state();
    assert!(
        probe_os_lock_free(&lock_path),
        "execution reset must release held locks"
    );
    assert_eq!(
        serve("seratura:release", &[Arg::Int(leaked_id)])
            .unwrap()
            .unwrap_err()
            .kind(),
        FsErrorKind::Closed
    );

    // 4. Failed acquisition error paths return structured errors without holding a lock.
    let bad_parent = lock_path
        .with_file_name("no-such-dir")
        .join("writer.lock")
        .to_string_lossy()
        .into_owned();
    let missing_err = serve(
        "seratura:acquire",
        &[Arg::Str(bad_parent.clone()), Arg::Bool(false), Arg::Int(0)],
    )
    .unwrap()
    .unwrap_err();
    assert_eq!(missing_err.kind(), FsErrorKind::NotFound);
    assert_eq!(missing_err.path(), bad_parent);

    let invalid_timeout = serve(
        "seratura:acquire",
        &[Arg::Str(lock_text), Arg::Bool(false), Arg::Int(-1)],
    )
    .unwrap()
    .unwrap_err();
    assert_eq!(invalid_timeout.kind(), FsErrorKind::InvalidArgument);
}

#[test]
fn append_bytes_chunks_and_errors() {
    let (_temp, path) = temp_path("append-bytes");
    let name = path.to_string_lossy().into_owned();
    let append =
        |path: &str, data: Arg| serve("solum:apponet", &[Arg::Str(path.to_owned()), data]).unwrap();
    append(&name, Arg::Bytes(vec![0x48, 0x44])).unwrap();
    append(&name, Arg::Bytes(vec![0, 0xff, 0xc0])).unwrap();
    append(&name, Arg::Strs(vec![])).unwrap();
    append(&name, Arg::Bytes(vec![0x80, 1])).unwrap();
    assert_eq!(
        fs::read(&path).unwrap(),
        [0x48, 0x44, 0, 0xff, 0xc0, 0x80, 1]
    );
    assert!(append(&name, Arg::Int(123)).is_err());
    let fresh = path.with_extension("empty");
    append(&fresh.to_string_lossy(), Arg::Bytes(vec![])).unwrap();
    assert_eq!(fs::metadata(fresh).unwrap().len(), 0);
    assert!(append(&path.join("missing").to_string_lossy(), Arg::Bytes(vec![1])).is_err());
    assert!(
        append(
            &path.parent().unwrap().to_string_lossy(),
            Arg::Bytes(vec![1])
        )
        .is_err()
    );
}

#[test]
fn append_bytes_handles_short_writes() {
    struct ShortWriter {
        bytes: Vec<u8>,
        stop: bool,
    }
    impl Write for ShortWriter {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            if self.stop {
                return Ok(0);
            }
            let n = data.len().min(2);
            self.bytes.extend_from_slice(&data[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut writer = ShortWriter {
        bytes: vec![],
        stop: false,
    };
    super::append_chunk(&mut writer, &[0, 255, 1, 2, 3]).unwrap();
    assert_eq!(writer.bytes, [0, 255, 1, 2, 3]);
    writer.stop = true;
    assert_eq!(
        super::append_chunk(&mut writer, &[1]).unwrap_err().kind(),
        std::io::ErrorKind::WriteZero
    );
}

#[test]
fn reader_releases_handles_at_close_and_eof() {
    let (_temp, path) = temp_path("reader");
    fs::write(&path, b"ABC").unwrap();
    let open = || match serve_ok(
        "file_reader:open",
        &[Arg::Str(path.to_string_lossy().into_owned())],
    ) {
        Reply::Int(id) => id,
        other => panic!("unexpected {other:?}"),
    };
    let read = |id, size| serve("file_reader:next", &[Arg::Int(id), Arg::Int(size)]).unwrap();
    let close = |id| serve_ok("file_reader:close", &[Arg::Int(id)]);
    let id = open();
    assert_eq!(
        read(id, 0).unwrap_err().kind(),
        FsErrorKind::InvalidArgument
    );
    assert_eq!(read(id, 2).unwrap(), Reply::Bytes(b"AB".to_vec()));
    assert_eq!(read(id, 2).unwrap(), Reply::Bytes(b"C".to_vec()));
    assert_eq!(read(id, 2).unwrap(), Reply::Bytes(vec![]));
    assert_eq!(read(id, 2).unwrap_err().kind(), FsErrorKind::Closed);
    assert_eq!(close(id), Reply::Unit);
    let id = open();
    assert_eq!(close(id), Reply::Unit);
    assert_eq!(close(id), Reply::Unit);
    assert_eq!(read(id, 2).unwrap_err().kind(), FsErrorKind::Closed);
    fs::write(&path, b"").unwrap();
    let id = open();
    assert_eq!(read(id, i64::MAX).unwrap(), Reply::Bytes(vec![]));
    assert_eq!(read(id, 1).unwrap_err().kind(), FsErrorKind::Closed);
}

#[cfg(unix)]
#[test]
fn confined_documents_refuse_escapes_and_symlinks() {
    use std::os::unix::fs::symlink;
    let (temp, root) = temp_path("confined");
    fs::create_dir(&root).unwrap();
    fs::create_dir(root.join("sub")).unwrap();
    fs::write(root.join("sub/ok"), b"test").unwrap();
    fs::write(temp.0.join("outside"), b"secret").unwrap();
    symlink(&temp.0, root.join("escape")).unwrap();
    symlink(temp.0.join("outside"), root.join("link")).unwrap();
    let root_link = temp.0.join("root-link");
    symlink(&root, &root_link).unwrap();
    for linked_root in [
        root_link.to_string_lossy().into_owned(),
        format!("{}/", root_link.display()),
        format!("{}/./", root_link.display()),
    ] {
        let result = serve(
            "package_fs:read",
            &[
                Arg::Str(linked_root),
                Arg::Str("sub/ok".into()),
                Arg::Int(10),
            ],
        )
        .unwrap();
        assert!(result.is_err(), "followed a symlink as transport root");
    }
    for suffix in ["/", "/./"] {
        let result = serve(
            "package_fs:read",
            &[
                Arg::Str(format!("{}{suffix}", root.display())),
                Arg::Str("sub/ok".into()),
                Arg::Int(4),
            ],
        )
        .unwrap();
        assert_eq!(result.unwrap(), Reply::Bytes(b"test".to_vec()));
    }
    let read = |path: &str, max| {
        serve(
            "package_fs:read",
            &[
                Arg::Str(root.to_string_lossy().into_owned()),
                Arg::Str(path.into()),
                Arg::Int(max),
            ],
        )
        .unwrap()
    };
    assert_eq!(read("sub/ok", 4).unwrap(), Reply::Bytes(b"test".to_vec()));
    for path in [
        "../outside",
        "/etc/passwd",
        "sub/../link",
        "escape/outside",
        "link",
        "sub//ok",
    ] {
        assert!(read(path, 100).is_err(), "accepted {path}");
    }
    assert!(read("sub/ok", 3).is_err());
    assert!(read("missing", 10).is_err());
}

#[test]
fn package_fs_sha256_matches_ranges_and_bounds() {
    use crate::sha256::Sha256;

    let payload = b"header-body-section-payload";
    let mut single = Sha256::new();
    single.update(&payload[6..19]);
    let single_digest = single.finalize();

    let mut two = Sha256::new();
    two.update(&payload[0..6]);
    two.update(&payload[12..27]);
    let two_digest = two.finalize();

    let mut buf = payload.to_vec();
    let d1_pos = buf.len();
    buf.extend_from_slice(&single_digest);
    let d2_pos = buf.len();
    buf.extend_from_slice(&two_digest);

    let call = |s1: i64, l1: i64, s2: i64, l2: i64, dp: i64| {
        serve(
            "package_fs:sha256_matches",
            &[
                Arg::Bytes(buf.clone()),
                Arg::Int(s1),
                Arg::Int(l1),
                Arg::Int(s2),
                Arg::Int(l2),
                Arg::Int(dp),
            ],
        )
        .unwrap()
    };

    assert_eq!(call(6, 13, 0, 0, d1_pos as i64).unwrap(), Reply::Bool(true));
    assert_eq!(
        call(0, 6, 12, 15, d2_pos as i64).unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        call(6, 13, 0, 0, d2_pos as i64).unwrap(),
        Reply::Bool(false)
    );
    assert_eq!(call(0, 0, 0, 0, d1_pos as i64).unwrap(), Reply::Bool(false));
    assert!(call(-1, 1, 0, 0, d1_pos as i64).is_err());
    assert!(call(0, buf.len() as i64 + 1, 0, 0, d1_pos as i64).is_err());
    assert!(call(0, 1, 0, 0, buf.len() as i64 - 31).is_err());
}

#[test]
fn create_temp_dir_explicit_empty_parent_unique_and_errors() {
    let (_temp, root) = temp_path("create-temp-dir");
    fs::create_dir(&root).expect("create root");
    let root_str = root.to_string_lossy().into_owned();

    // Explicit parent creates distinct directories with the prefix.
    let Reply::Str(dir_a) = serve_ok(
        "solum:crea_temporarium",
        &[Arg::Str(root_str.clone()), Arg::Str("job".to_owned())],
    ) else {
        panic!("expected string");
    };
    let Reply::Str(dir_b) = serve_ok(
        "solum:crea_temporarium",
        &[Arg::Str(root_str.clone()), Arg::Str("job".to_owned())],
    ) else {
        panic!("expected string");
    };
    assert_ne!(dir_a, dir_b);
    assert!(Path::new(&dir_a).is_dir());
    assert!(Path::new(&dir_b).is_dir());
    assert_eq!(Path::new(&dir_a).parent(), Some(root.as_path()));
    assert!(
        Path::new(&dir_a)
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("job-"))
    );

    // Empty parent defaults to std::env::temp_dir().
    let Reply::Str(dir_default) = serve_ok(
        "solum:crea_temporarium",
        &[
            Arg::Str(String::new()),
            Arg::Str("faber-leaf-tmp".to_owned()),
        ],
    ) else {
        panic!("expected string");
    };
    assert!(Path::new(&dir_default).is_dir());
    let _ = fs::remove_dir(&dir_default);

    // Invalid prefix containing separators, NUL, or '..' is rejected.
    for bad_prefix in ["a/b", r"a\b", "a\0b", "..", "foo..bar"] {
        let err = serve(
            "solum:crea_temporarium",
            &[Arg::Str(root_str.clone()), Arg::Str(bad_prefix.to_owned())],
        )
        .expect("route")
        .expect_err("bad prefix must fail");
        assert_eq!(err.kind(), FsErrorKind::InvalidArgument, "{bad_prefix}");
    }

    // Missing parent fails with NotFound.
    let missing_parent = root.join("does-not-exist").to_string_lossy().into_owned();
    let err = serve(
        "solum:crea_temporarium",
        &[Arg::Str(missing_parent), Arg::Str("job".to_owned())],
    )
    .expect("route")
    .expect_err("missing parent must fail");
    assert_eq!(err.kind(), FsErrorKind::NotFound);
}
