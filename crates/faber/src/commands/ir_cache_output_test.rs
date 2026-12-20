//! Tests for the content-addressed L1 emitted-output cache (`#606`).

use std::path::{Path, PathBuf};

use radix::program::ir_cache::{PackageRouteKind, PayloadDigest, PayloadEncoding, Sha256Hex};

use super::ir_cache_output::{
    EmittedOutputKey, EmittedOutputRecord, OUTPUT_INDEX_DIR_NAME, OutputFileInput,
    OutputTargetOptions, compute_emitter_sha256, materialize_build_output, outputs_store_root,
    publish_emitted_output, try_load_verified_output,
};
use super::{emitter_plugin, ir_cache_driver, phase_counts};
use radix::program::ir_cache::CacheControlMode;

fn base_options() -> OutputTargetOptions {
    OutputTargetOptions {
        target: "wasm".to_owned(),
        route: PackageRouteKind::Build,
        verb: "build".to_owned(),
        files_bundle: false,
        runnable: false,
        output_extension: "wasm".to_owned(),
        emit_library: false,
        browser_glue: false,
        entry_file_name: Some("sample.wasm".to_owned()),
        experimental_bfab: false,
        with_tests: false,
    }
}

fn sample_key() -> EmittedOutputKey {
    EmittedOutputKey::compute(
        Sha256Hex::of_bytes(b"exact-package-key-1"),
        Sha256Hex::of_bytes(b"emitter-binary-1"),
        base_options(),
    )
    .unwrap()
}

#[test]
fn output_key_binds_exact_key_emitter_sha_and_all_target_options() {
    let base = sample_key();
    assert_eq!(base.digest, sample_key().digest);
    base.verify_integrity().unwrap();

    let diff_exact = EmittedOutputKey::compute(
        Sha256Hex::of_bytes(b"exact-package-key-2"),
        base.emitter_sha256.clone(),
        base_options(),
    )
    .unwrap();
    assert_ne!(base.digest, diff_exact.digest);

    let diff_emitter = EmittedOutputKey::compute(
        base.exact_key_digest.clone(),
        Sha256Hex::of_bytes(b"emitter-binary-2"),
        base_options(),
    )
    .unwrap();
    assert_ne!(base.digest, diff_emitter.digest);

    let variants = [
        OutputTargetOptions {
            target: "other".to_owned(),
            ..base_options()
        },
        OutputTargetOptions {
            route: PackageRouteKind::Emit,
            ..base_options()
        },
        OutputTargetOptions {
            verb: "emit".to_owned(),
            ..base_options()
        },
        OutputTargetOptions {
            files_bundle: true,
            ..base_options()
        },
        OutputTargetOptions {
            runnable: true,
            ..base_options()
        },
        OutputTargetOptions {
            output_extension: "bin".to_owned(),
            ..base_options()
        },
        OutputTargetOptions {
            emit_library: true,
            ..base_options()
        },
        OutputTargetOptions {
            browser_glue: true,
            ..base_options()
        },
        OutputTargetOptions {
            entry_file_name: Some("renamed.wasm".to_owned()),
            ..base_options()
        },
        OutputTargetOptions {
            entry_file_name: None,
            ..base_options()
        },
        OutputTargetOptions {
            experimental_bfab: true,
            ..base_options()
        },
        OutputTargetOptions {
            with_tests: true,
            ..base_options()
        },
    ];
    for options in variants {
        let variant = EmittedOutputKey::compute(
            base.exact_key_digest.clone(),
            base.emitter_sha256.clone(),
            options,
        )
        .unwrap();
        assert_ne!(base.digest, variant.digest);
    }
}

#[test]
fn round_trip_single_wasm_and_companion_browser_bundle_materializes_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let cache_root = dir.path().join("target/faber/ir/v2");
    let mut opts = base_options();
    opts.browser_glue = true;
    let key = EmittedOutputKey::compute(
        Sha256Hex::of_bytes(b"exact-pkg"),
        Sha256Hex::of_bytes(b"emitter-bin"),
        opts,
    )
    .unwrap();
    let wasm_bytes = b"\0asm\x01\x00\x00\x00hello-wasm";
    let glue_bytes = b"export async function instantiate() {}\n";
    let unix_mode = if cfg!(unix) { Some(0o700) } else { None };
    let inputs = [
        OutputFileInput {
            rel_path: "sample.wasm",
            bytes: wasm_bytes,
            unix_mode,
        },
        OutputFileInput {
            rel_path: "browser.mjs",
            bytes: glue_bytes,
            unix_mode: None,
        },
    ];

    let record = publish_emitted_output(&cache_root, &key, &inputs, None, Some("browser.mjs"))
        .expect("publish emitted output");
    assert_eq!(record.files.len(), 2);
    assert!(outputs_store_root(&cache_root).join("blobs").is_dir());

    let loaded = try_load_verified_output(&cache_root, &key)
        .expect("load result")
        .expect("cache hit");
    assert_eq!(loaded.record, record);

    let out_dir = dir.path().join("out");
    let primary = materialize_build_output(&loaded, &out_dir, "wasm", "wasm")
        .expect("materialize build output");
    assert_eq!(primary, out_dir.join("browser.mjs"));
    assert_eq!(
        std::fs::read(out_dir.join("sample.wasm")).unwrap(),
        wasm_bytes
    );
    assert_eq!(
        std::fs::read(out_dir.join("browser.mjs")).unwrap(),
        glue_bytes
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(out_dir.join("sample.wasm"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700);
    }
}

#[test]
fn round_trip_build_files_bundle_materializes_via_emitter_files() {
    let dir = tempfile::tempdir().unwrap();
    let cache_root = dir.path().join("target/faber/ir/v2");
    let mut opts = base_options();
    opts.verb = "build-files".to_owned();
    opts.files_bundle = true;
    opts.output_extension = "js".to_owned();
    opts.entry_file_name = Some("main.js".to_owned());
    let key = EmittedOutputKey::compute(
        Sha256Hex::of_bytes(b"exact-pkg-bundle"),
        Sha256Hex::of_bytes(b"emitter-bundle"),
        opts,
    )
    .unwrap();
    let bundle_json = serde_json::json!({
        "entry": "main.js",
        "files": [
            { "path": "main.js", "text": "import './helper.js';\n" },
            { "path": "helper.js", "text": "export const answer = 42;\n" }
        ]
    })
    .to_string();

    publish_emitted_output(&cache_root, &key, &[], Some(bundle_json.as_bytes()), None)
        .expect("publish bundle");
    let loaded = try_load_verified_output(&cache_root, &key)
        .expect("load bundle")
        .expect("bundle hit");

    let out_dir = dir.path().join("bundle-out");
    let primary =
        materialize_build_output(&loaded, &out_dir, "js", "js").expect("materialize bundle");
    assert_eq!(primary, out_dir.join("main.js"));
    assert_eq!(
        std::fs::read_to_string(out_dir.join("main.js")).unwrap(),
        "import './helper.js';\n"
    );
    assert_eq!(
        std::fs::read_to_string(out_dir.join("helper.js")).unwrap(),
        "export const answer = 42;\n"
    );
    assert!(out_dir.join(".faber-js-modules.json").is_file());
}

#[test]
fn missing_or_corrupt_output_blob_fails_closed_and_republish_heals() {
    let dir = tempfile::tempdir().unwrap();
    let cache_root = dir.path().join("target/faber/ir/v2");
    let key = sample_key();
    let wasm_bytes = b"\0asm\x01\x00\x00\x00valid";
    let record = publish_emitted_output(
        &cache_root,
        &key,
        &[OutputFileInput {
            rel_path: "sample.wasm",
            bytes: wasm_bytes,
            unix_mode: None,
        }],
        None,
        Some("sample.wasm"),
    )
    .expect("publish");

    let blob_store = radix::program::ir_cache::BlobStore::new_v2(outputs_store_root(&cache_root));
    let wasm_blob_path = blob_store
        .blob_path(&record.files[0].digest.sha256)
        .unwrap();

    // Corrupt artifact blob in place.
    std::fs::write(&wasm_blob_path, b"\0asm\x01\x00\x00\x00EVIL!").unwrap();
    assert!(try_load_verified_output(&cache_root, &key).is_err());

    // Republish heals the corrupt blob cleanly.
    publish_emitted_output(
        &cache_root,
        &key,
        &[OutputFileInput {
            rel_path: "sample.wasm",
            bytes: wasm_bytes,
            unix_mode: None,
        }],
        None,
        Some("sample.wasm"),
    )
    .expect("republish heals corrupt blob");
    assert!(
        try_load_verified_output(&cache_root, &key)
            .unwrap()
            .is_some()
    );

    // Deleting the artifact blob fails closed.
    let displaced = dir.path().join("displaced.blob");
    std::fs::rename(&wasm_blob_path, &displaced).unwrap();
    assert!(try_load_verified_output(&cache_root, &key).is_err());

    // Restore artifact blob, then corrupt record blob.
    std::fs::rename(&displaced, &wasm_blob_path).unwrap();
    let index_path = outputs_store_root(&cache_root)
        .join(OUTPUT_INDEX_DIR_NAME)
        .join(format!("{}.json", key.digest.as_str()));
    let index_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
    let rec_sha = Sha256Hex::parse(
        "test.record_sha",
        index_json["record_blob_digest"]["sha256"]
            .as_str()
            .unwrap()
            .to_owned(),
    )
    .unwrap();
    let rec_blob_path = blob_store.blob_path(&rec_sha).unwrap();
    std::fs::write(&rec_blob_path, b"{corrupt").unwrap();
    assert!(try_load_verified_output(&cache_root, &key).is_err());

    // Corrupt index JSON itself.
    std::fs::write(&index_path, b"not-json").unwrap();
    assert!(try_load_verified_output(&cache_root, &key).is_err());
}

#[test]
fn invalid_record_paths_digests_and_keys_fail_closed() {
    let key = sample_key();
    let digest = PayloadDigest::compute(b"abc", PayloadEncoding::Bfab);
    for bad in [
        "",
        "../escape.wasm",
        "/abs.wasm",
        "dir\\file.wasm",
        "c:file.wasm",
        "a/./b.wasm",
        "a//b.wasm",
        "a/b/",
    ] {
        let res = EmittedOutputRecord::build(
            key.clone(),
            vec![super::ir_cache_output::EmittedOutputFile {
                rel_path: bad.to_owned(),
                digest: digest.clone(),
                unix_mode: None,
            }],
            None,
            None,
        );
        assert!(res.is_err(), "expected rejection for path `{bad}`");
    }

    // Duplicate case-insensitive paths are rejected.
    let dup = EmittedOutputRecord::build(
        key.clone(),
        vec![
            super::ir_cache_output::EmittedOutputFile {
                rel_path: "App.wasm".to_owned(),
                digest: digest.clone(),
                unix_mode: None,
            },
            super::ir_cache_output::EmittedOutputFile {
                rel_path: "app.wasm".to_owned(),
                digest: digest.clone(),
                unix_mode: None,
            },
        ],
        None,
        None,
    );
    assert!(dup.is_err());

    // Tampered record_digest or mismatched key fails verification.
    let mut rec = EmittedOutputRecord::build(
        key.clone(),
        vec![super::ir_cache_output::EmittedOutputFile {
            rel_path: "sample.wasm".to_owned(),
            digest,
            unix_mode: None,
        }],
        None,
        Some("sample.wasm".to_owned()),
    )
    .unwrap();
    let other_key = EmittedOutputKey::compute(
        Sha256Hex::of_bytes(b"other-exact-key"),
        key.emitter_sha256.clone(),
        base_options(),
    )
    .unwrap();
    assert!(rec.verify_integrity(&other_key).is_err());
    rec.record_digest = Sha256Hex::of_bytes(b"tampered");
    assert!(rec.verify_integrity(&key).is_err());
}

#[cfg(unix)]
#[test]
fn symlinked_index_file_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let cache_root = dir.path().join("target/faber/ir/v2");
    let key = sample_key();
    publish_emitted_output(
        &cache_root,
        &key,
        &[OutputFileInput {
            rel_path: "sample.wasm",
            bytes: b"\0asm\x01\x00\x00\x00ok",
            unix_mode: None,
        }],
        None,
        Some("sample.wasm"),
    )
    .unwrap();

    let index_path = outputs_store_root(&cache_root)
        .join(OUTPUT_INDEX_DIR_NAME)
        .join(format!("{}.json", key.digest.as_str()));
    let outside = dir.path().join("outside.json");
    std::fs::copy(&index_path, &outside).unwrap();
    let link_tmp = dir.path().join("link.tmp");
    std::os::unix::fs::symlink(&outside, &link_tmp).unwrap();
    std::fs::rename(&link_tmp, &index_path).unwrap();

    assert!(try_load_verified_output(&cache_root, &key).is_err());
}

#[cfg(unix)]
#[test]
fn emitter_sha256_tracks_file_content_and_symlink_target() {
    let dir = tempfile::tempdir().unwrap();
    let bin_a = dir.path().join("bin-a");
    let bin_b = dir.path().join("bin-b");
    std::fs::write(&bin_a, b"#!/bin/sh\n# v1\n").unwrap();
    std::fs::write(&bin_b, b"#!/bin/sh\n# v2\n").unwrap();

    let link = dir.path().join("faber-emit-wasm");
    std::os::unix::fs::symlink(&bin_a, &link).unwrap();
    let sha_a = compute_emitter_sha256(&link).unwrap();
    assert_eq!(sha_a, compute_emitter_sha256(&bin_a).unwrap());

    let link_tmp = dir.path().join("faber-emit-wasm.next");
    std::os::unix::fs::symlink(&bin_b, &link_tmp).unwrap();
    std::fs::rename(&link_tmp, &link).unwrap();
    let sha_b = compute_emitter_sha256(&link).unwrap();
    assert_eq!(sha_b, compute_emitter_sha256(&bin_b).unwrap());
    assert_ne!(sha_a, sha_b);
}

#[cfg(unix)]
fn write_mock_wasm_emitter(bin_dir: &Path, launch_log: &Path, payload_tag: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let exe = bin_dir.join("faber-emit-wasm");
    let schema = radix_hir_fhir::SCHEMA_VERSION;
    let script = format!(
        r#"#!/bin/sh
if [ "$1" = "capabilities" ]; then
  printf '{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":true,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{schema}}}]}}'
  exit 0
fi
printf '%s %s\n' "$1" "{payload_tag}" >> "{log}"
printf '\0asm\x01\x00\x00\x00{payload_tag}:%s' "$1"
"#,
        log = launch_log.display()
    );
    let next = bin_dir.join("faber-emit-wasm.tmp");
    std::fs::write(&next, script).unwrap();
    std::fs::set_permissions(&next, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::rename(&next, &exe).unwrap();
    exe
}

#[cfg(unix)]
fn read_launch_lines(log: &Path) -> Vec<String> {
    match std::fs::read_to_string(log) {
        Ok(text) => text.lines().map(str::to_owned).collect(),
        Err(_) => Vec::new(),
    }
}

#[cfg(unix)]
fn find_blob_files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return found;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(find_blob_files(&path));
        } else if path.extension().and_then(|e| e.to_str()) == Some("blob") {
            found.push(path);
        }
    }
    found.sort();
    found
}

#[cfg(unix)]
struct EnvRestore {
    prev_path: Option<std::ffi::OsString>,
    prev_home: Option<std::ffi::OsString>,
    prev_cache: Option<std::ffi::OsString>,
    prev_bypass: Option<std::ffi::OsString>,
}

#[cfg(unix)]
impl Drop for EnvRestore {
    fn drop(&mut self) {
        match self.prev_path.take() {
            Some(v) => unsafe { std::env::set_var("PATH", v) },
            None => unsafe { std::env::remove_var("PATH") },
        }
        match self.prev_home.take() {
            Some(v) => unsafe { std::env::set_var("HOME", v) },
            None => unsafe { std::env::remove_var("HOME") },
        }
        match self.prev_cache.take() {
            Some(v) => unsafe { std::env::set_var(ir_cache_driver::IR_CACHE_ENV_VAR, v) },
            None => unsafe { std::env::remove_var(ir_cache_driver::IR_CACHE_ENV_VAR) },
        }
        match self.prev_bypass.take() {
            Some(v) => unsafe {
                std::env::set_var(radix::program::ir_cache::IR_CACHE_BYPASS_ENV_VAR, v)
            },
            None => unsafe {
                std::env::remove_var(radix::program::ir_cache::IR_CACHE_BYPASS_ENV_VAR)
            },
        }
    }
}

#[cfg(unix)]
#[test]
fn end_to_end_warm_hit_spawns_zero_emitters_and_invalidates_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let bin_dir = dir.path().join("bin");
    let home_dir = dir.path().join("home");
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&bin_dir).unwrap();
    std::fs::create_dir_all(&home_dir).unwrap();
    std::fs::create_dir_all(&src).unwrap();

    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"cached_wasm\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(src.join("main.fab"), "+++\nlocale = \"en\"\n+++\nmain {}\n").unwrap();

    let launch_log = dir.path().join("launches.log");
    write_mock_wasm_emitter(&bin_dir, &launch_log, "v1");

    let _restore = EnvRestore {
        prev_path: std::env::var_os("PATH"),
        prev_home: std::env::var_os("HOME"),
        prev_cache: std::env::var_os(ir_cache_driver::IR_CACHE_ENV_VAR),
        prev_bypass: std::env::var_os(radix::program::ir_cache::IR_CACHE_BYPASS_ENV_VAR),
    };
    let mut dirs = vec![bin_dir.clone()];
    if let Some(prev) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&prev));
    }
    unsafe {
        std::env::set_var("HOME", &home_dir);
        std::env::set_var("PATH", std::env::join_paths(dirs).unwrap());
        std::env::remove_var(ir_cache_driver::IR_CACHE_ENV_VAR);
        std::env::remove_var(radix::program::ir_cache::IR_CACHE_BYPASS_ENV_VAR);
    }

    let pkg_str = pkg.to_str().unwrap();
    let store_root = ir_cache_driver::cache_store_root(&pkg);

    // Default (FABER_IR_CACHE unset): must not create cache store.
    let out0 = dir.path().join("out0");
    let (res0, _) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build("wasm", pkg_str, &out0, true, None, false, None)
    });
    let wasm0 = std::fs::read(res0.expect("default build")).unwrap();
    assert!(!store_root.exists());
    assert_eq!(read_launch_lines(&launch_log).len(), 1);

    // Enable opt-in cache.
    unsafe { std::env::set_var(ir_cache_driver::IR_CACHE_ENV_VAR, "1") };

    // Run 1: cold cache miss -> analyzes, launches emitter once, publishes IR + output cache.
    let out1 = dir.path().join("out1");
    let (res1, rep1) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out1,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    let wasm1 = std::fs::read(res1.expect("cold cached build")).unwrap();
    assert_eq!(wasm1, wasm0);
    assert_eq!(rep1.plugin.launches, 1);
    assert_eq!(read_launch_lines(&launch_log).len(), 2);
    assert!(
        outputs_store_root(&store_root)
            .join(OUTPUT_INDEX_DIR_NAME)
            .is_dir()
    );

    // Run 2: warm no-op to a fresh out-dir -> 0 emitter spawns, 0 analyses, 0 transport staging.
    let out2 = dir.path().join("out2");
    let (res2, rep2) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out2,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    let wasm2 = std::fs::read(res2.expect("warm cached build")).unwrap();
    assert_eq!(wasm2, wasm1);
    assert_eq!(rep2.plugin.launches, 0);
    assert_eq!(rep2.preflight.analyses, 0);
    assert_eq!(rep2.prepare.analyses, 0);
    assert_eq!(rep2.transport.document_writes, 0);
    assert_eq!(rep2.transport.manifest_writes, 0);
    assert_eq!(rep2.ir_cache.exact_hits, 1);
    assert_eq!(read_launch_lines(&launch_log).len(), 2);

    // Run 3: --no-ir-cache bypasses cache completely even with FABER_IR_CACHE=1.
    let out3 = dir.path().join("out3");
    let (res3, rep3) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out3,
            true,
            None,
            false,
            Some(CacheControlMode::Bypass),
        )
    });
    assert_eq!(
        std::fs::read(res3.expect("--no-ir-cache build")).unwrap(),
        wasm1
    );
    assert_eq!(rep3.plugin.launches, 1);
    assert_eq!(rep3.ir_cache.exact_hits, 0);
    assert_eq!(rep3.ir_cache.last_miss_reason.as_deref(), Some("bypassed"));
    assert_eq!(read_launch_lines(&launch_log).len(), 3);

    // Run 4: corrupt an output blob -> fails closed, launches emitter, heals cache.
    let output_blobs = find_blob_files(&outputs_store_root(&store_root).join("blobs"));
    assert!(!output_blobs.is_empty());
    let target_blob = output_blobs
        .iter()
        .find(|p| {
            let Ok(raw) = std::fs::read(p) else {
                return false;
            };
            let len = raw.len() as u64;
            let mut cursor = std::io::Cursor::new(raw);
            radix::program::ir_cache::decode_v2_to_vec(
                &mut cursor,
                len,
                radix::program::ir_cache::BlobEnvelopeLimits::default(),
                None,
            )
            .is_ok_and(|(_, payload)| payload.starts_with(b"\0asm"))
        })
        .expect("wasm blob")
        .clone();
    std::fs::write(&target_blob, b"\0asmCORRUPT").unwrap();

    let out4 = dir.path().join("out4");
    let (res4, rep4) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out4,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    assert_eq!(
        std::fs::read(res4.expect("corrupt-blob recovery")).unwrap(),
        wasm1
    );
    assert_eq!(rep4.plugin.launches, 1);
    assert_eq!(read_launch_lines(&launch_log).len(), 4);

    // Run 5: recovered cache hits again with 0 emitter launches.
    let out5 = dir.path().join("out5");
    let (res5, rep5) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out5,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    assert_eq!(
        std::fs::read(res5.expect("post-recovery warm hit")).unwrap(),
        wasm1
    );
    assert_eq!(rep5.plugin.launches, 0);
    assert_eq!(read_launch_lines(&launch_log).len(), 4);

    // Run 6: delete the wasm output blob -> fails closed, launches emitter, repopulates cache.
    let displaced = dir.path().join("deleted.blob");
    std::fs::rename(&target_blob, &displaced).unwrap();
    let out6 = dir.path().join("out6");
    let (res6, rep6) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out6,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    assert_eq!(
        std::fs::read(res6.expect("missing-blob recovery")).unwrap(),
        wasm1
    );
    assert_eq!(rep6.plugin.launches, 1);
    assert_eq!(read_launch_lines(&launch_log).len(), 5);

    // Run 7: emitter binary SHA changes -> invalidates output cache, spawns v2, writes v2 bytes.
    write_mock_wasm_emitter(&bin_dir, &launch_log, "v2");
    let out7 = dir.path().join("out7");
    let (res7, rep7) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out7,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    let wasm_v2 = std::fs::read(res7.expect("emitter binary changed build")).unwrap();
    assert_ne!(wasm_v2, wasm1);
    assert!(wasm_v2.starts_with(b"\0asm\x01\x00\x00\x00v2:"));
    assert_eq!(rep7.plugin.launches, 1);
    assert_eq!(read_launch_lines(&launch_log).len(), 6);

    // Run 8: warm repeat with v2 emitter hits with 0 launches and returns v2 bytes.
    let out8 = dir.path().join("out8");
    let (res8, rep8) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out8,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    assert_eq!(std::fs::read(res8.expect("v2 warm hit")).unwrap(), wasm_v2);
    assert_eq!(rep8.plugin.launches, 0);
    assert_eq!(read_launch_lines(&launch_log).len(), 6);

    // Run 9: route flag change (emit vs build) misses L1 output cache and launches emitter.
    let emit_out = dir.path().join("emitted.wasm");
    let (res9, rep9) = phase_counts::capture("emit", "wasm", || {
        emitter_plugin::emit(
            "wasm",
            pkg_str,
            None,
            Some(&emit_out),
            None,
            true,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    assert!(res9.is_ok());
    assert_eq!(rep9.plugin.launches, 1);
    assert_eq!(read_launch_lines(&launch_log).len(), 7);

    // Run 10: input source file change invalidates both IR and output cache.
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n  let int x ← 1\n}\n",
    )
    .unwrap();
    let out10 = dir.path().join("out10");
    let (res10, rep10) = phase_counts::capture("build", "wasm", || {
        emitter_plugin::external_build(
            "wasm",
            pkg_str,
            &out10,
            true,
            None,
            false,
            Some(CacheControlMode::Enabled),
        )
    });
    assert!(res10.is_ok());
    assert_eq!(rep10.plugin.launches, 1);
    assert_eq!(rep10.preflight.analyses, 1);
    assert_eq!(read_launch_lines(&launch_log).len(), 8);
}

fn strip_line_comments(source: &str) -> String {
    source
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                ""
            } else {
                line.split("//").next().unwrap_or(line)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn output_cache_source_has_no_sync_or_hardlink_calls() {
    let code = strip_line_comments(include_str!("ir_cache_output.rs"));
    let wasm_frag_code = strip_line_comments(include_str!("ir_cache_wasm_fragments.rs"));
    assert!(
        !code.contains("sync_all("),
        "ir_cache_output.rs must not call sync_all() on disposable L1 cache paths"
    );
    assert!(
        !code.contains("sync_data("),
        "ir_cache_output.rs must not call sync_data() on disposable L1 cache paths"
    );
    assert!(
        !code.contains("sync_dir_best_effort("),
        "ir_cache_output.rs must not call sync_dir_best_effort() on disposable L1 cache paths"
    );
    assert!(
        !code.contains("hard_link("),
        "ir_cache_output.rs must never hardlink cache blobs to mutable user outputs"
    );
    assert!(
        !wasm_frag_code.contains("sync_all("),
        "ir_cache_wasm_fragments.rs must not call sync_all() on disposable L3 fragment writes"
    );
    assert!(
        !wasm_frag_code.contains("sync_data("),
        "ir_cache_wasm_fragments.rs must not call sync_data() on disposable L3 fragment writes"
    );
    assert!(
        !wasm_frag_code.contains("sync_dir_best_effort("),
        "ir_cache_wasm_fragments.rs must not call sync_dir_best_effort() on disposable L3 fragment writes"
    );
}

#[test]
fn output_cache_crash_states_and_reordered_persistence_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let cache_root = dir.path().join("ir-v2");
    let key = sample_key();
    let payload = b"\0asm\x01\x00\x00\x00crash-state-test-bytes";
    let record = publish_emitted_output(
        &cache_root,
        &key,
        &[OutputFileInput {
            rel_path: "sample.wasm",
            bytes: payload,
            unix_mode: None,
        }],
        None,
        Some("sample.wasm"),
    )
    .expect("publish output");

    let outputs_root = outputs_store_root(&cache_root);
    let index_path = outputs_root
        .join(OUTPUT_INDEX_DIR_NAME)
        .join(format!("{}.json", key.digest.as_str()));
    let blob_store = radix::program::ir_cache::BlobStore::new_v2(&outputs_root);
    let artifact_blob_path = blob_store
        .blob_path(&record.files[0].digest.sha256)
        .expect("artifact blob path");

    let orig_index = std::fs::read(&index_path).expect("read index");
    let orig_blob = std::fs::read(&artifact_blob_path).expect("read artifact blob");
    let ptr: serde_json::Value = serde_json::from_slice(&orig_index).expect("parse index json");
    let record_sha = ptr["record_blob_digest"]["sha256"]
        .as_str()
        .expect("record sha256");
    let record_blob_path = blob_store
        .blob_path(&Sha256Hex::parse("test.record_blob", record_sha).expect("parse record sha"))
        .expect("record blob path");
    let orig_record = std::fs::read(&record_blob_path).expect("read record blob");

    // 1. Zero-byte and truncated index pointer.
    for broken in [&b""[..], &orig_index[..orig_index.len() / 2]] {
        std::fs::write(&index_path, broken).expect("corrupt index");
        assert!(
            try_load_verified_output(&cache_root, &key).is_err(),
            "corrupt index must fail closed"
        );
    }
    std::fs::write(&index_path, &orig_index).expect("restore index");

    // 2. Reordered persistence: index present, record blob missing / zero-byte / truncated.
    std::fs::remove_file(&record_blob_path).expect("remove record blob");
    assert!(
        try_load_verified_output(&cache_root, &key).is_err(),
        "missing record blob must fail closed"
    );
    for broken in [&b""[..], &orig_record[..orig_record.len() / 2]] {
        std::fs::write(&record_blob_path, broken).expect("corrupt record blob");
        assert!(
            try_load_verified_output(&cache_root, &key).is_err(),
            "corrupt record blob must fail closed"
        );
    }
    std::fs::write(&record_blob_path, &orig_record).expect("restore record blob");

    // 3. Reordered persistence: index + record present, artifact blob missing / zero-byte / truncated.
    std::fs::remove_file(&artifact_blob_path).expect("remove artifact blob");
    assert!(
        try_load_verified_output(&cache_root, &key).is_err(),
        "missing artifact blob must fail closed"
    );
    for broken in [&b""[..], &orig_blob[..orig_blob.len() / 2]] {
        std::fs::write(&artifact_blob_path, broken).expect("corrupt artifact blob");
        assert!(
            try_load_verified_output(&cache_root, &key).is_err(),
            "corrupt artifact blob must fail closed"
        );
    }
    std::fs::write(&artifact_blob_path, &orig_blob).expect("restore artifact blob");

    // Restored state hits cleanly.
    assert!(
        try_load_verified_output(&cache_root, &key)
            .expect("restored load")
            .is_some()
    );
}

#[cfg(unix)]
#[test]
fn materialized_output_mutation_and_chmod_leave_cached_blob_intact() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let dir = tempfile::tempdir().unwrap();
    let cache_root = dir.path().join("ir-v2");
    let key = sample_key();
    let payload = b"\0asm\x01\x00\x00\x00cow-independence-payload-0123456789";
    let record = publish_emitted_output(
        &cache_root,
        &key,
        &[OutputFileInput {
            rel_path: "sample.wasm",
            bytes: payload,
            unix_mode: Some(0o644),
        }],
        None,
        Some("sample.wasm"),
    )
    .expect("publish output");

    let blob_store = radix::program::ir_cache::BlobStore::new_v2(outputs_store_root(&cache_root));
    let blob_path = blob_store
        .blob_path(&record.files[0].digest.sha256)
        .expect("blob path");
    let blob_meta_before = std::fs::metadata(&blob_path).expect("blob metadata before");
    let blob_bytes_before = std::fs::read(&blob_path).expect("blob bytes before");

    let out_dir1 = dir.path().join("out1");
    let loaded1 = try_load_verified_output(&cache_root, &key)
        .expect("load 1")
        .expect("hit 1");
    let materialized1 =
        materialize_build_output(&loaded1, &out_dir1, "wasm", "wasm").expect("materialize 1");
    let out_meta1 = std::fs::metadata(&materialized1).expect("out1 metadata");
    assert_ne!(
        (out_meta1.dev(), out_meta1.ino()),
        (blob_meta_before.dev(), blob_meta_before.ino()),
        "materialized output must never share an inode (hardlink) with the cached blob"
    );
    assert_eq!(std::fs::read(&materialized1).expect("read out1"), payload);

    // Mutate bytes and chmod the materialized output file.
    std::fs::write(&materialized1, b"MUTATED-BY-USER-ZZZZ").expect("mutate out1");
    std::fs::set_permissions(&materialized1, std::fs::Permissions::from_mode(0o755))
        .expect("chmod out1");

    // Cached blob inode, permissions, and bytes must remain completely untouched.
    let blob_meta_after = std::fs::metadata(&blob_path).expect("blob metadata after");
    assert_eq!(blob_meta_after.ino(), blob_meta_before.ino());
    assert_eq!(
        blob_meta_after.permissions().mode() & 0o777,
        blob_meta_before.permissions().mode() & 0o777
    );
    assert_eq!(
        std::fs::read(&blob_path).expect("read blob after"),
        blob_bytes_before
    );

    // Subsequent cache hit and materialization yields clean unmutated bytes.
    let out_dir2 = dir.path().join("out2");
    let loaded2 = try_load_verified_output(&cache_root, &key)
        .expect("load 2")
        .expect("hit 2");
    let materialized2 =
        materialize_build_output(&loaded2, &out_dir2, "wasm", "wasm").expect("materialize 2");
    assert_eq!(std::fs::read(&materialized2).expect("read out2"), payload);
    assert_eq!(
        std::fs::metadata(&materialized2)
            .expect("out2 metadata")
            .permissions()
            .mode()
            & 0o777,
        0o644
    );
}

#[test]
fn output_cache_staging_failure_leaves_no_partial_index() {
    let dir = tempfile::tempdir().unwrap();
    let cache_root = dir.path().join("ir-v2");
    let key1 = sample_key();
    publish_emitted_output(
        &cache_root,
        &key1,
        &[OutputFileInput {
            rel_path: "sample.wasm",
            bytes: b"\0asm\x01\x00\x00\x00baseline",
            unix_mode: None,
        }],
        None,
        Some("sample.wasm"),
    )
    .expect("publish key1");

    let outputs_root = outputs_store_root(&cache_root);
    let tmp_dir = outputs_root.join(super::ir_cache_output::OUTPUT_TMP_DIR_NAME);
    let tmp_backup = outputs_root.join("tmp-backup-q4");
    let index_dir = outputs_root.join(OUTPUT_INDEX_DIR_NAME);

    // Block staging deterministically with a regular file (fails even when running as root).
    std::fs::rename(&tmp_dir, &tmp_backup).unwrap();
    std::fs::write(&tmp_dir, b"not-a-directory").unwrap();

    let key2 = EmittedOutputKey::compute(
        Sha256Hex::of_bytes(b"exact-package-key-ro-fail"),
        Sha256Hex::of_bytes(b"emitter-binary-ro-fail"),
        base_options(),
    )
    .unwrap();
    let res2 = publish_emitted_output(
        &cache_root,
        &key2,
        &[OutputFileInput {
            rel_path: "sample.wasm",
            bytes: b"\0asm\x01\x00\x00\x00should-fail",
            unix_mode: None,
        }],
        None,
        Some("sample.wasm"),
    );

    std::fs::remove_file(&tmp_dir).unwrap();
    std::fs::rename(&tmp_backup, &tmp_dir).unwrap();

    assert!(
        res2.is_err(),
        "publish must fail when staging dir is blocked"
    );
    let key2_index = index_dir.join(format!("{}.json", key2.digest.as_str()));
    assert!(!key2_index.exists());
    assert!(
        try_load_verified_output(&cache_root, &key1)
            .expect("load key1")
            .is_some()
    );
}
