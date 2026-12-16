#![cfg(unix)]

use super::prepare_worker_files;
use std::fs;
use std::os::unix::fs::symlink;

#[test]
fn worker_files_do_not_follow_symlinks_in_predictable_legacy_directory() {
    let targets = tempfile::tempdir().expect("create protected targets");
    let config_target = targets.path().join("protected-config");
    let log_target = targets.path().join("protected-log");
    fs::write(&config_target, b"keep config").expect("write protected config");
    fs::write(&log_target, b"keep log").expect("write protected log");

    let mut worker = u64::MAX;
    let legacy = loop {
        let candidate =
            std::env::temp_dir().join(format!("faber-cluster-{}-{worker}", std::process::id()));
        match fs::create_dir(&candidate) {
            Ok(()) => break candidate,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                worker = worker.checked_sub(1).expect("available worker id");
            }
            Err(error) => panic!("create legacy test directory: {error}"),
        }
    };
    symlink(&config_target, legacy.join("worker.json")).expect("link legacy config");
    symlink(&log_target, legacy.join("worker.log")).expect("link legacy log");

    let (directory, path, log) =
        prepare_worker_files(worker, b"worker configuration").expect("prepare worker files");
    drop(log);
    assert_ne!(path.parent(), Some(legacy.as_path()));
    assert_eq!(
        fs::read(&path).expect("read worker config"),
        b"worker configuration"
    );
    assert_eq!(
        fs::read(&config_target).expect("read protected config"),
        b"keep config"
    );
    assert_eq!(
        fs::read(&log_target).expect("read protected log"),
        b"keep log"
    );

    drop(directory);
    fs::remove_dir_all(legacy).expect("remove legacy test directory");
}
