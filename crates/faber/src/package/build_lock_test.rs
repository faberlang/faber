use super::*;
use std::sync::mpsc;
use std::time::Duration;

#[test]
fn package_build_lock_serializes_artifact_writers() {
    let root = std::env::temp_dir().join(format!("faber-build-lock-test-{}", std::process::id()));
    let layout = BuildLayout::from_package_root(&root, "lock-pkg");
    let guard = lock_generated_crate_build(&layout).expect("first lock");
    let (started_tx, started_rx) = mpsc::channel();
    let (acquired_tx, acquired_rx) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        started_tx.send(()).expect("signal start");
        let _guard = lock_generated_crate_build(&layout).expect("second lock");
        acquired_tx.send(()).expect("signal acquisition");
    });
    started_rx.recv().expect("writer started");
    assert!(
        acquired_rx
            .recv_timeout(Duration::from_millis(100))
            .is_err()
    );
    drop(guard);
    acquired_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("writer acquires released lock");
    thread.join().expect("writer thread");
    std::fs::remove_dir_all(root).expect("remove test directory");
}
