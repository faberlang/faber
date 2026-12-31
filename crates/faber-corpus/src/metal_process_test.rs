use super::*;

#[test]
fn worker_file_limit_bounds_oversized_capture() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture");
    let file = std::fs::File::create(&path).unwrap();
    let mut command = Command::new("/bin/dd");
    command
        .args(["if=/dev/zero", "bs=1048576", "count=2"])
        .stdout(Stdio::from(file))
        .stderr(Stdio::null());
    limit_capture(&mut command);
    assert!(!command.status().unwrap().success());
    assert!(std::fs::metadata(path).unwrap().len() <= CAPTURE_LIMIT);
}
