use super::*;

#[test]
fn cached_c_runtime_reuses_headers_and_pch_across_builds() {
    const PROBE: &str = "FABER_CACHE_TEST_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let cache = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "build::tests::cached_c_runtime_reuses_headers_and_pch_across_builds",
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
    let Ok(compiler) = find_compiler() else {
        return;
    };
    let first = ensure_cached_c_runtime(&compiler).expect("cold C runtime cache");
    assert!(first.include_dir.join("faber.h").is_file());
    let second = ensure_cached_c_runtime(&compiler).expect("warm C runtime cache");
    assert_eq!(first.include_dir, second.include_dir);
    assert_eq!(first.pch_header, second.pch_header);
    if let Some(pch_header) = &second.pch_header {
        assert!(
            pch_header.with_extension("h.pch").is_file()
                || pch_header.with_extension("h.gch").is_file(),
            "expected precompiled header artifact next to {}",
            pch_header.display()
        );
    }
    let built =
        compile_single_c_unit("#include \"faber.h\"\nint main(void) { return 0; }\n".to_owned())
            .expect("compile minimal faber.h program");
    assert!(!built.bytes.is_empty());
}

#[test]
fn stale_c_pch_is_invalidated_and_compilation_recovers() {
    const PROBE: &str = "FABER_STALE_C_PCH_PROBE";
    if std::env::var_os(PROBE).is_some() {
        let Ok(compiler) = find_compiler() else {
            return;
        };
        let cached = ensure_cached_c_runtime(&compiler).expect("cold C runtime cache");
        let Some(pch_header) = cached.pch_header else {
            return;
        };
        let pch_path = if pch_header.with_extension("h.pch").is_file() {
            pch_header.with_extension("h.pch")
        } else {
            pch_header.with_extension("h.gch")
        };
        let ready_marker = cached
            .include_dir
            .parent()
            .expect("cache slot dir")
            .join(".pch-ready");
        assert!(ready_marker.is_file(), "expected ready marker before fault");
        fs::write(&pch_path, b"not a valid precompiled header\0")
            .expect("corrupt cached PCH artifact");

        // Real C errors must still fail closed even when the PCH is corrupt.
        let err = compile_single_c_unit(
            "#include \"faber.h\"\nint main(void) { return missing_ident; }\n".to_owned(),
        )
        .expect_err("syntax error must fail closed");
        assert!(matches!(err, BuildError::CompileFailed(_)), "{err:?}");

        // Valid C compilation must recover by retrying without the stale PCH
        // and invalidating both the corrupt artifact and ready marker.
        let built = compile_single_c_unit(
            "#include \"faber.h\"\nint main(void) { return 0; }\n".to_owned(),
        )
        .expect("compile should recover from corrupt PCH");
        assert!(!built.bytes.is_empty());
        assert!(
            !pch_path.is_file(),
            "stale PCH {} should be removed after recovery",
            pch_path.display()
        );
        assert!(
            !ready_marker.is_file(),
            "ready marker {} should be removed after recovery",
            ready_marker.display()
        );

        let rebuilt = ensure_cached_c_runtime(&compiler).expect("rebuild C runtime cache");
        assert_eq!(rebuilt.include_dir, cached.include_dir);
        return;
    }

    let cache_dir = tempfile::tempdir().expect("temp FABER_CACHE_DIR");
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "build::tests::stale_c_pch_is_invalidated_and_compilation_recovers",
            "--nocapture",
        ])
        .env(PROBE, "1")
        .env("FABER_CACHE_DIR", cache_dir.path())
        .output()
        .expect("spawn stale PCH recovery probe");
    assert!(
        output.status.success(),
        "probe failed ({}): stdout={} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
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
    assert_eq!(executable_filename(), "program.exe");
    #[cfg(not(windows))]
    assert_eq!(executable_filename(), "program");
}

#[test]
fn corpus_cache_uses_supplied_runner_and_reuses_published_pch() {
    const PROBE: &str = "FABER_C_CORPUS_CACHE_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let cache = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "build::tests::corpus_cache_uses_supplied_runner_and_reuses_published_pch",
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
    let calls = std::cell::Cell::new(0);
    let mut run = |cmd: &mut Command| {
        calls.set(calls.get() + 1);
        let args: Vec<_> = cmd.get_args().collect();
        if args.iter().any(|arg| *arg == "--version") {
            return Some((true, b"clang test".to_vec(), Vec::new()));
        }
        let output = args.windows(2).find(|pair| pair[0] == "-o").unwrap()[1];
        fs::write(output, b"fake PCH").unwrap();
        Some((true, Vec::new(), Vec::new()))
    };
    let compiler = Path::new("corpus-test-compiler");
    let first = corpus_cached_runtime(compiler, &mut run).unwrap();
    assert!(first.1.is_some());
    assert_eq!(calls.get(), 2);
    let second = corpus_cached_runtime(compiler, &mut run).unwrap();
    assert_eq!(first, second);
    assert_eq!(calls.get(), 2);
}
