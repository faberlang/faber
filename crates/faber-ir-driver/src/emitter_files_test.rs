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

#[test]
fn dotted_stems_and_allowlisted_manifests_publish_cleanly() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let options = PublishOptions {
        allowed_manifests: &["Cargo.toml", "Package.swift"],
        allow_entryless: false,
    };
    let wire = br#"{"entry":"src/math.ts","files":[
        {"path":"src/math.ts","text":"export const add = (a, b) => a + b;"},
        {"path":"src/math.test.ts","text":"test math"},
        {"path":"tests/integration.test.ts","text":"test integration"},
        {"path":"tests/pkg.spec.ts","text":"spec"},
        {"path":"Cargo.toml","text":"[package]\nname = \"demo\"\n"}
    ]}"#;
    let entry = publish_bundle(root, "ts", "ts", options, wire).unwrap();
    assert_eq!(entry, Some(root.join("src/math.ts")));
    assert_eq!(
        fs::read_to_string(root.join("src/math.test.ts")).unwrap(),
        "test math"
    );
    assert_eq!(
        fs::read_to_string(root.join("tests/integration.test.ts")).unwrap(),
        "test integration"
    );
    assert_eq!(
        fs::read_to_string(root.join("tests/pkg.spec.ts")).unwrap(),
        "spec"
    );
    assert_eq!(
        fs::read_to_string(root.join("Cargo.toml")).unwrap(),
        "[package]\nname = \"demo\"\n"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let entry_mode = fs::metadata(root.join("src/math.ts"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(entry_mode & 0o777, 0o700);
        for rel in [
            "src/math.test.ts",
            "tests/integration.test.ts",
            "tests/pkg.spec.ts",
            "Cargo.toml",
        ] {
            let mode = fs::metadata(root.join(rel)).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0, "{rel} should not be executable");
        }
    }

    let mjs_root = temp.path().join("mjs");
    let mjs = br#"{"entry":"pkg.test.mjs","files":[{"path":"pkg.test.mjs","text":"mjs test"}]}"#;
    let mjs_entry = publish(&mjs_root, "js", "mjs", mjs).unwrap();
    assert_eq!(mjs_entry, mjs_root.join("pkg.test.mjs"));
}

#[test]
fn rejects_disallowed_extensions_traversal_dots_and_invalid_allowlists() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("unused");
    let options = PublishOptions {
        allowed_manifests: &["Cargo.toml"],
        allow_entryless: false,
    };
    for bad_path in [
        "src/math.test.rs",
        "tests/extra.toml",
        "cargo.toml",
        "src/Cargo.toml",
        "../x.ts",
        "src/../x.ts",
        "./x.ts",
        ".math.ts",
        "src/.math.test.ts",
        "math..ts",
        "src/math..test.ts",
        "src/math.test..ts",
        "..ts",
        "...ts",
        ".ts",
        "src/.ts",
        "dir.v1/math.ts",
        "src\\math.test.ts",
        "src/math test.ts",
        ".faber-ts-modules.json",
    ] {
        let wire = serde_json::json!({
            "entry": "src/math.ts",
            "files": [
                { "path": "src/math.ts", "text": "ok" },
                { "path": bad_path, "text": "bad" }
            ]
        })
        .to_string();
        assert!(
            publish_bundle(&root, "ts", "ts", options, wire.as_bytes()).is_err(),
            "expected rejection for {bad_path}"
        );
        assert!(!root.exists());
    }

    let valid_wire = br#"{"entry":"src/math.ts","files":[{"path":"src/math.ts","text":"ok"}]}"#;
    for bad_allowlist in [
        &["../Cargo.toml"][..],
        &["/Cargo.toml"][..],
        &[".faber-ts-modules.json"][..],
        &["Cargo.fab"][..],
        &["Cargo.FAB"][..],
        &["Cargo..toml"][..],
        &["dir\\Cargo.toml"][..],
        &["Cargo.toml", "cargo.toml"][..],
    ] {
        let bad_options = PublishOptions {
            allowed_manifests: bad_allowlist,
            allow_entryless: false,
        };
        assert!(
            publish_bundle(&root, "ts", "ts", bad_options, valid_wire).is_err(),
            "expected rejection for allowlist {bad_allowlist:?}"
        );
        assert!(!root.exists());
    }
}

#[test]
fn rejects_overwrite_of_unrelated_manifest_and_test_files() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::write(root.join("Cargo.toml"), "hand-authored").unwrap();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(root.join("tests/existing.test.ts"), "keep me").unwrap();

    let options = PublishOptions {
        allowed_manifests: &["Cargo.toml"],
        allow_entryless: false,
    };
    for extra in ["Cargo.toml", "tests/existing.test.ts"] {
        let wire = serde_json::json!({
            "entry": "src/math.ts",
            "files": [
                { "path": "src/math.ts", "text": "ok" },
                { "path": extra, "text": "overwrite" }
            ]
        })
        .to_string();
        assert!(publish_bundle(root, "ts", "ts", options, wire.as_bytes()).is_err());
        assert!(!root.join("src/math.ts").exists());
    }
    assert_eq!(
        fs::read_to_string(root.join("Cargo.toml")).unwrap(),
        "hand-authored"
    );
    assert_eq!(
        fs::read_to_string(root.join("tests/existing.test.ts")).unwrap(),
        "keep me"
    );
}

#[test]
fn removes_stale_companion_tests_and_manifest_on_subsequent_publish() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::write(root.join("README.toml"), "unrelated").unwrap();
    let options = PublishOptions {
        allowed_manifests: &["Cargo.toml"],
        allow_entryless: false,
    };
    let with_tests = br#"{"entry":"src/math.ts","files":[
        {"path":"src/math.ts","text":"v1"},
        {"path":"src/math.test.ts","text":"t1"},
        {"path":"tests/integration.test.ts","text":"t2"},
        {"path":"Cargo.toml","text":"m1"}
    ]}"#;
    let without_tests = br#"{"entry":"src/math.ts","files":[
        {"path":"src/math.ts","text":"v2"}
    ]}"#;

    publish_bundle(root, "ts", "ts", options, with_tests).unwrap();
    assert!(root.join("src/math.test.ts").is_file());
    assert!(root.join("tests/integration.test.ts").is_file());
    assert!(root.join("Cargo.toml").is_file());

    publish_bundle(root, "ts", "ts", options, without_tests).unwrap();
    assert_eq!(fs::read_to_string(root.join("src/math.ts")).unwrap(), "v2");
    assert!(!root.join("src/math.test.ts").exists());
    assert!(!root.join("tests/integration.test.ts").exists());
    assert!(!root.join("Cargo.toml").exists());
    assert_eq!(
        fs::read_to_string(root.join("README.toml")).unwrap(),
        "unrelated"
    );

    publish_bundle(root, "ts", "ts", options, with_tests).unwrap();
    assert_eq!(
        fs::read_to_string(root.join("src/math.test.ts")).unwrap(),
        "t1"
    );
    assert_eq!(fs::read_to_string(root.join("Cargo.toml")).unwrap(), "m1");
}

#[test]
fn midway_publish_failure_rolls_back_all_prior_files() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let options = PublishOptions {
        allowed_manifests: &["Cargo.toml", "pkg"],
        allow_entryless: false,
    };
    let initial = br#"{"entry":"src/math.ts","files":[
        {"path":"src/math.ts","text":"v1"},
        {"path":"tests/math.test.ts","text":"t1"},
        {"path":"Cargo.toml","text":"m1"}
    ]}"#;
    publish_bundle(root, "ts", "ts", options, initial).unwrap();
    let prior_index = fs::read_to_string(root.join(".faber-ts-modules.json")).unwrap();

    // `pkg` publishes first as a regular file, then `pkg/a.ts` fails midway
    // when creating its parent directory, forcing rollback of displaced files.
    let failing = br#"{"entry":"src/math.ts","files":[
        {"path":"src/math.ts","text":"v2"},
        {"path":"pkg","text":"conflict"},
        {"path":"pkg/a.ts","text":"boom"}
    ]}"#;
    assert!(publish_bundle(root, "ts", "ts", options, failing).is_err());

    assert_eq!(fs::read_to_string(root.join("src/math.ts")).unwrap(), "v1");
    assert_eq!(
        fs::read_to_string(root.join("tests/math.test.ts")).unwrap(),
        "t1"
    );
    assert_eq!(fs::read_to_string(root.join("Cargo.toml")).unwrap(), "m1");
    assert_eq!(
        fs::read_to_string(root.join(".faber-ts-modules.json")).unwrap(),
        prior_index
    );
    assert!(!root.join("pkg").exists());
    assert!(!root.join("pkg/a.ts").exists());
}

#[test]
fn entryless_bundle_publishes_without_executable_permissions() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let omitted_entry = br#"{"files":[
        {"path":"src/lib.ts","text":"export const x = 1;"},
        {"path":"src/lib.test.ts","text":"test x"},
        {"path":"Cargo.toml","text":"manifest"}
    ]}"#;
    let null_entry = br#"{"entry":null,"files":[
        {"path":"tests/only.test.ts","text":"only test"}
    ]}"#;
    let empty_files = br#"{"entry":null,"files":[]}"#;
    let manifest_entry = br#"{"entry":"Cargo.toml","files":[
        {"path":"Cargo.toml","text":"manifest"}
    ]}"#;

    assert!(publish(root, "ts", "ts", omitted_entry).is_err());
    assert!(publish(root, "ts", "ts", null_entry).is_err());

    let options = PublishOptions {
        allowed_manifests: &["Cargo.toml"],
        allow_entryless: true,
    };
    assert!(publish_bundle(root, "ts", "ts", options, empty_files).is_err());
    assert!(publish_bundle(root, "ts", "ts", options, manifest_entry).is_err());

    assert_eq!(
        publish_bundle(root, "ts", "ts", options, omitted_entry).unwrap(),
        None
    );
    assert_eq!(
        fs::read_to_string(root.join("src/lib.ts")).unwrap(),
        "export const x = 1;"
    );
    assert_eq!(
        fs::read_to_string(root.join("src/lib.test.ts")).unwrap(),
        "test x"
    );
    assert_eq!(
        fs::read_to_string(root.join("Cargo.toml")).unwrap(),
        "manifest"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for rel in ["src/lib.ts", "src/lib.test.ts", "Cargo.toml"] {
            let mode = fs::metadata(root.join(rel)).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0, "{rel} should not be executable");
        }
    }

    assert_eq!(
        publish_bundle(root, "ts", "ts", options, null_entry).unwrap(),
        None
    );
    assert!(!root.join("src/lib.ts").exists());
    assert!(!root.join("src/lib.test.ts").exists());
    assert!(!root.join("Cargo.toml").exists());
    assert_eq!(
        fs::read_to_string(root.join("tests/only.test.ts")).unwrap(),
        "only test"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(root.join("tests/only.test.ts"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o111, 0, "only.test.ts should not be executable");
    }
}
