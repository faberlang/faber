use super::*;
use handroll::sha256_hex;

use std::collections::HashMap;

struct MemoryTransport {
    routes: HashMap<String, Result<Vec<u8>, FetchError>>,
    requests: Vec<String>,
}

impl MemoryTransport {
    fn new() -> Self {
        Self {
            routes: HashMap::new(),
            requests: Vec::new(),
        }
    }

    fn insert_bytes(&mut self, url: impl Into<String>, bytes: impl Into<Vec<u8>>) {
        self.routes.insert(url.into(), Ok(bytes.into()));
    }

    fn insert_json(&mut self, url: impl Into<String>, value: &serde_json::Value) {
        let bytes = serde_json::to_vec(value).expect("serialize JSON fixture");
        self.insert_bytes(url, bytes);
    }

    fn insert_not_found(&mut self, url: impl Into<String>) {
        let url = url.into();
        self.routes
            .insert(url.clone(), Err(FetchError::NotFound(format!("404 {url}"))));
    }
}

impl RegistryTransport for MemoryTransport {
    fn fetch_bytes(&mut self, url: &str) -> Result<Vec<u8>, FetchError> {
        self.requests.push(url.to_owned());
        match self.routes.get(url) {
            Some(result) => result.clone(),
            None => Err(FetchError::NotFound(format!("unregistered route: {url}"))),
        }
    }
}

struct FailingTransport;

impl RegistryTransport for FailingTransport {
    fn fetch_bytes(&mut self, url: &str) -> Result<Vec<u8>, FetchError> {
        Err(FetchError::Failed(format!("offline: {url}")))
    }
}

fn build_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut compressed = Vec::new();
    {
        let encoder =
            flate2::write::GzEncoder::new(&mut compressed, flate2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        for (name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder
                .append_data(&mut header, name, *data)
                .expect("append tar entry");
        }
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gzip");
    }
    compressed
}

fn build_tar_gz_with_symlink(link_path: &str, target: &str) -> Vec<u8> {
    let mut compressed = Vec::new();
    {
        let encoder =
            flate2::write::GzEncoder::new(&mut compressed, flate2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        header.set_cksum();
        builder
            .append_link(&mut header, link_path, target)
            .expect("append symlink");
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gzip");
    }
    compressed
}

fn emitter_script(target: &str, hir_schema: u32, version_marker: &str) -> Vec<u8> {
    format!(
        "#!/bin/sh\n# {version_marker}\nprintf '{{\"protocol_version\":1,\"target\":\"{target}\",\"output_extension\":\"rs\",\"input_tiers\":[{{\"tier\":\"hir\",\"schema_version\":{hir_schema}}}]}}'\n"
    )
    .into_bytes()
}

fn test_compat(version: &str, hir: u32) -> FaberCompatibility {
    FaberCompatibility::new(Version::parse(version).expect("semver"), hir, 2, 4, Some(1))
}

#[allow(clippy::too_many_arguments)]
fn register_emitter_release(
    transport: &mut MemoryTransport,
    download_base: &str,
    owner: &str,
    package: &str,
    target: &str,
    version: &str,
    tag: &str,
    faber_req: &str,
    hir_schema: u32,
    triple: &str,
    script: &[u8],
) -> (serde_json::Value, String, String) {
    let archive_name = format!("{package}-v{version}-{triple}.tar.gz");
    let sha_name = format!("{archive_name}.sha256");
    let id_name = format!("{package}-v{version}-{triple}.identity.json");

    let archive = build_tar_gz(&[(&format!("bin/{package}"), script)]);
    let archive_sha = sha256_hex(&archive);
    let binary_sha = sha256_hex(script);

    let identity = serde_json::json!({
        "schemaVersion": 1,
        "package": format!("@{owner}/{package}"),
        "component": package,
        "version": version,
        "role": "emitter",
        "target": target,
        "faber": faber_req,
        "protocol_version": 1,
        "schema_versions": { "hir": hir_schema },
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "target_triple": triple,
        "archive": archive_name,
        "archiveSha256": archive_sha,
        "binarySha256": binary_sha,
    });

    transport.insert_bytes(format!("{download_base}/{tag}/{archive_name}"), archive);
    transport.insert_bytes(
        format!("{download_base}/{tag}/{sha_name}"),
        format!("{archive_sha}  {archive_name}\n").into_bytes(),
    );
    transport.insert_json(format!("{download_base}/{tag}/{id_name}"), &identity);

    let catalog_entry = serde_json::json!({
        "version": version,
        "tag": tag,
        "faber": faber_req,
        "protocol_version": 1,
        "schema_versions": { "hir": hir_schema },
        "assets": {
            triple: {
                "archive": archive_name,
                "sha256": sha_name,
                "identity": id_name,
            }
        }
    });
    (catalog_entry, archive_sha, binary_sha)
}

#[test]
fn scoped_spec_parses_valid_and_rejects_malformed() {
    let unpinned = ScopedSpec::parse("@faberlang/faber-emit-rust").expect("valid unpinned");
    assert_eq!(unpinned.owner, "faberlang");
    assert_eq!(unpinned.package, "faber-emit-rust");
    assert_eq!(unpinned.version, None);
    assert_eq!(unpinned.canonical_name(), "@faberlang/faber-emit-rust");
    assert_eq!(
        unpinned.catalog_url(None),
        "https://github.com/faberlang/releases/releases/download/catalog/faber-emit-rust.json"
    );

    let pinned = ScopedSpec::parse("@acme/faber-emit-zig@1.2.3").expect("valid pinned");
    assert_eq!(pinned.owner, "acme");
    assert_eq!(pinned.package, "faber-emit-zig");
    assert_eq!(pinned.version, Some(Version::new(1, 2, 3)));

    for bad in [
        "faberlang/faber-emit-rust",
        "@faberlang",
        "@faberlang/",
        "@/pkg",
        "@a/b/c",
        "@../pkg",
        "@owner/..",
        "@owner/pkg@",
        "@owner/pkg@not-semver",
        "@owner/pkg@1.0.0@2.0.0",
        "@owner/pkg@v1.0.0",
    ] {
        assert!(
            ScopedSpec::parse(bad).is_err(),
            "expected `{bad}` to be rejected"
        );
    }
}

#[test]
fn compatibility_filtering_picks_highest_matching_and_explains_rejections() {
    let catalog: Catalog = serde_json::from_value(serde_json::json!({
        "schemaVersion": 1,
        "package": "@faberlang/faber-emit-rust",
        "component": "faber-emit-rust",
        "role": "emitter",
        "target": "rust",
        "releases": [
            {
                "version": "1.0.0",
                "tag": "faber-emit-rust-v1.0.0",
                "faber": ">=1.34.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 157 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "a.tar.gz", "sha256": "a.tar.gz.sha256", "identity": "a.identity.json"
                    }
                }
            },
            {
                "version": "1.1.0",
                "tag": "faber-emit-rust-v1.1.0",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 158 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "b.tar.gz", "sha256": "b.tar.gz.sha256", "identity": "b.identity.json"
                    }
                }
            },
            {
                "version": "1.2.0",
                "tag": "faber-emit-rust-v1.2.0",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 158 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "c.tar.gz", "sha256": "c.tar.gz.sha256", "identity": "c.identity.json"
                    }
                }
            },
            {
                "version": "1.3.0-rc.1",
                "tag": "faber-emit-rust-v1.3.0-rc.1",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 158 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "rc.tar.gz", "sha256": "rc.tar.gz.sha256", "identity": "rc.identity.json"
                    }
                }
            },
            {
                "version": "2.0.0",
                "tag": "faber-emit-rust-v2.0.0",
                "faber": ">=1.35.0, <3.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 158 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "d.tar.gz", "sha256": "d.tar.gz.sha256", "identity": "d.identity.json"
                    }
                }
            }
        ]
    }))
    .expect("catalog");

    let compat = test_compat("1.35.0", 158);
    let (selected, triple, _) =
        select_compatible_release(&catalog, None, &compat, Some("aarch64-apple-darwin"))
            .expect("select 1.2.0");
    assert_eq!(selected.version, "1.2.0");
    assert_eq!(triple, "aarch64-apple-darwin");

    // Explicit incompatible version fails closed with clear reasons.
    let err = select_compatible_release(
        &catalog,
        Some(&Version::new(1, 0, 0)),
        &compat,
        Some("aarch64-apple-darwin"),
    )
    .expect_err("hir schema mismatch must fail closed");
    assert!(err.contains("hir schema 157 != active 158"), "{err}");
    assert!(err.contains("faber 1.35.0"), "{err}");

    // Major-version mismatch fails closed even when faber semver range includes 1.35.0.
    let err = select_compatible_release(
        &catalog,
        Some(&Version::new(2, 0, 0)),
        &compat,
        Some("aarch64-apple-darwin"),
    )
    .expect_err("major version mismatch must fail closed");
    assert!(err.contains("major version mismatch"), "{err}");

    // Missing host triple reports incompatibility cleanly.
    let err = select_compatible_release(&catalog, None, &compat, Some("x86_64-unknown-linux-gnu"))
        .expect_err("missing host triple must fail");
    assert!(err.contains("x86_64-unknown-linux-gnu"), "{err}");
}

#[cfg(unix)]
#[test]
fn catalog_emitter_install_update_rollback_and_remove_without_github_api() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let triple = "aarch64-apple-darwin";
    let download_base = "https://github.com/faberlang/releases/releases/download";
    let mut transport = MemoryTransport::new();

    let script_v1 = emitter_script("rust", 158, "v1.0.0");
    let (entry_v1, _, _) = register_emitter_release(
        &mut transport,
        download_base,
        "faberlang",
        "faber-emit-rust",
        "rust",
        "1.0.0",
        "faber-emit-rust-v1.0.0",
        ">=1.35.0, <2.0.0",
        158,
        triple,
        &script_v1,
    );
    let catalog_url =
        "https://github.com/faberlang/releases/releases/download/catalog/faber-emit-rust.json";
    transport.insert_json(
        catalog_url,
        &serde_json::json!({
            "schemaVersion": 1,
            "package": "@faberlang/faber-emit-rust",
            "component": "faber-emit-rust",
            "role": "emitter",
            "target": "rust",
            "releases": [entry_v1]
        }),
    );

    let compat = test_compat("1.35.0", 158);
    let spec = ScopedSpec::parse("@faberlang/faber-emit-rust").expect("spec");
    let options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: None,
    };
    let verify = |bin: &Path, target: &str| verify_emitter_capabilities(bin, target, &compat);

    let outcome = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
        .expect("install v1.0.0");
    let ScopedInstallOutcome::Installed(summary) = outcome else {
        panic!("expected Installed outcome");
    };
    assert_eq!(summary.version, "1.0.0");
    assert!(!summary.reused_local);
    // Zero GitHub API requests were made!
    assert!(
        transport
            .requests
            .iter()
            .all(|url| !url.starts_with("https://api.github.com/")),
        "catalog install must not hit GitHub API: {:?}",
        transport.requests
    );

    let active_link = home.join("emitters/faber-emit-rust");
    let versioned_v1 = home.join("emitters/faber-emit-rust-1.0.0");
    assert!(versioned_v1.is_file());
    assert_eq!(
        fs::read_link(&active_link).expect("read active symlink"),
        PathBuf::from("faber-emit-rust-1.0.0")
    );

    // Publish 1.1.0 and run update_scoped.
    let script_v11 = emitter_script("rust", 158, "v1.1.0");
    let (entry_v11, _, _) = register_emitter_release(
        &mut transport,
        download_base,
        "faberlang",
        "faber-emit-rust",
        "rust",
        "1.1.0",
        "faber-emit-rust-v1.1.0",
        ">=1.35.0, <2.0.0",
        158,
        triple,
        &script_v11,
    );
    transport.insert_json(
        catalog_url,
        &serde_json::json!({
            "schemaVersion": 1,
            "package": "@faberlang/faber-emit-rust",
            "component": "faber-emit-rust",
            "role": "emitter",
            "target": "rust",
            "releases": [entry_v1, entry_v11]
        }),
    );

    let updated = update_scoped(
        &home,
        "@faberlang/faber-emit-rust",
        &compat,
        &options,
        &mut transport,
        &verify,
    )
    .expect("update to 1.1.0");
    assert_eq!(updated.version, "1.1.0");
    assert_eq!(updated.previous_version.as_deref(), Some("1.0.0"));
    assert_eq!(
        fs::read_link(&active_link).expect("read updated symlink"),
        PathBuf::from("faber-emit-rust-1.1.0")
    );
    assert!(versioned_v1.is_file(), "old version retained on disk");
    assert!(home.join("emitters/faber-emit-rust-1.1.0").is_file());

    // Pin back to 1.0.0: reuses verified local binary without downloading archive again.
    let prior_requests = transport.requests.len();
    let pin_spec = ScopedSpec::parse("@faberlang/faber-emit-rust@1.0.0").expect("pin");
    let rolled = install_scoped(&home, &pin_spec, &compat, &options, &mut transport, &verify)
        .expect("switch back to 1.0.0");
    let ScopedInstallOutcome::Installed(rolled) = rolled else {
        panic!("expected Installed");
    };
    assert!(rolled.reused_local);
    assert_eq!(
        fs::read_link(&active_link).expect("read rolled-back symlink"),
        PathBuf::from("faber-emit-rust-1.0.0")
    );
    // Only catalog was fetched; no archive download occurred.
    assert_eq!(transport.requests.len(), prior_requests + 1);

    // Listing and selector matching work with scoped name, package name, and target.
    assert_eq!(list_installed(&home).expect("list").len(), 1);
    assert_eq!(
        find_matching_receipts(&home, "rust").expect("match").len(),
        1
    );
    assert_eq!(
        find_matching_receipts(&home, "faber-emit-rust")
            .expect("match")
            .len(),
        1
    );

    // Removal cleans active symlink, all versioned binaries, and receipt.
    remove_scoped(&home, "@faberlang/faber-emit-rust").expect("remove");
    assert!(!active_link.exists());
    assert!(!versioned_v1.exists());
    assert!(!home.join("emitters/faber-emit-rust-1.1.0").exists());
    assert!(list_installed(&home).expect("list empty").is_empty());
}

#[cfg(unix)]
#[test]
fn checksum_identity_symlink_and_capabilities_failures_leave_no_partial_install() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let triple = "aarch64-apple-darwin";
    let download_base = "https://github.com/faberlang/releases/releases/download";
    let catalog_url =
        "https://github.com/faberlang/releases/releases/download/catalog/faber-emit-rust.json";
    let compat = test_compat("1.35.0", 158);
    let spec = ScopedSpec::parse("@faberlang/faber-emit-rust").expect("spec");
    let options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: None,
    };
    let verify = |bin: &Path, target: &str| verify_emitter_capabilities(bin, target, &compat);

    // 1. Corrupted .sha256 fails before staging.
    {
        let mut transport = MemoryTransport::new();
        let script = emitter_script("rust", 158, "ok");
        let (entry, _, _) = register_emitter_release(
            &mut transport,
            download_base,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            "faber-emit-rust-v1.0.0",
            ">=1.35.0, <2.0.0",
            158,
            triple,
            &script,
        );
        transport.insert_bytes(
            format!("{download_base}/faber-emit-rust-v1.0.0/faber-emit-rust-v1.0.0-{triple}.tar.gz.sha256"),
            format!("{}  bad.tar.gz\n", "0".repeat(64)).into_bytes(),
        );
        transport.insert_json(
            catalog_url,
            &serde_json::json!({
                "schemaVersion": 1, "package": "@faberlang/faber-emit-rust",
                "component": "faber-emit-rust", "role": "emitter", "target": "rust",
                "releases": [entry]
            }),
        );
        let err = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
            .expect_err("corrupt sha256 must fail");
        assert!(err.contains("checksum mismatch"), "{err}");
        assert!(!home.join("emitters/faber-emit-rust").exists());
    }

    // 2. Binary SHA-256 mismatch against identity fails before executing capabilities.
    {
        let mut transport = MemoryTransport::new();
        let script = emitter_script("rust", 158, "ok");
        let (entry, archive_sha, _) = register_emitter_release(
            &mut transport,
            download_base,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            "faber-emit-rust-v1.0.0",
            ">=1.35.0, <2.0.0",
            158,
            triple,
            &script,
        );
        transport.insert_json(
            format!("{download_base}/faber-emit-rust-v1.0.0/faber-emit-rust-v1.0.0-{triple}.identity.json"),
            &serde_json::json!({
                "schemaVersion": 1, "package": "@faberlang/faber-emit-rust",
                "component": "faber-emit-rust", "version": "1.0.0", "role": "emitter", "target": "rust",
                "faber": ">=1.35.0, <2.0.0", "protocol_version": 1, "schema_versions": { "hir": 158 },
                "commit": "abc", "target_triple": triple,
                "archive": format!("faber-emit-rust-v1.0.0-{triple}.tar.gz"),
                "archiveSha256": archive_sha,
                "binarySha256": "f".repeat(64),
            }),
        );
        transport.insert_json(
            catalog_url,
            &serde_json::json!({
                "schemaVersion": 1, "package": "@faberlang/faber-emit-rust",
                "component": "faber-emit-rust", "role": "emitter", "target": "rust",
                "releases": [entry]
            }),
        );
        let err = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
            .expect_err("binarySha256 mismatch must fail");
        assert!(err.contains("binary SHA-256 mismatch"), "{err}");
        assert!(!home.join("emitters/faber-emit-rust-1.0.0").exists());
    }

    // 3. Symlink in tar archive at bin/<component> is rejected.
    {
        let archive = build_tar_gz_with_symlink("bin/faber-emit-rust", "/bin/sh");
        let dest = dir.path().join("out-bin");
        let err = extract_archive_binary(&archive, "faber-emit-rust", &dest)
            .expect_err("symlink tar entry must be rejected");
        assert!(err.contains("not a regular file"), "{err}");
        assert!(!dest.exists());
    }

    // 4. Capabilities schema mismatch (binary lies about schema) fails before activation.
    {
        let mut transport = MemoryTransport::new();
        let bad_script = emitter_script("rust", 999, "wrong-schema");
        let (entry, _, _) = register_emitter_release(
            &mut transport,
            download_base,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            "faber-emit-rust-v1.0.0",
            ">=1.35.0, <2.0.0",
            158,
            triple,
            &bad_script,
        );
        transport.insert_json(
            catalog_url,
            &serde_json::json!({
                "schemaVersion": 1, "package": "@faberlang/faber-emit-rust",
                "component": "faber-emit-rust", "role": "emitter", "target": "rust",
                "releases": [entry]
            }),
        );
        let err = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
            .expect_err("capabilities mismatch must fail");
        assert!(err.contains("capabilities verification failed"), "{err}");
        assert!(!home.join("emitters/faber-emit-rust").exists());
        assert!(!home.join("emitters/faber-emit-rust-1.0.0").exists());
    }
}

#[cfg(unix)]
#[test]
fn dev_link_and_unmanaged_file_are_never_overwritten() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let triple = "aarch64-apple-darwin";
    let download_base = "https://github.com/faberlang/releases/releases/download";
    let catalog_url =
        "https://github.com/faberlang/releases/releases/download/catalog/faber-emit-rust.json";

    // Create an active development link.
    fs::create_dir_all(home.join("development-links")).expect("dev dir");
    fs::create_dir_all(home.join("emitters")).expect("emitters dir");
    let local_bin = dir.path().join("dev-rust");
    fs::write(&local_bin, b"dev-binary").expect("dev bin");
    let record = home.join("development-links/faber-emit-rust");
    let active = home.join("emitters/faber-emit-rust");
    std::os::unix::fs::symlink(&local_bin, &record).expect("record symlink");
    std::os::unix::fs::symlink(&record, &active).expect("active symlink");

    let mut transport = MemoryTransport::new();
    let script = emitter_script("rust", 158, "v1.0.0");
    let (entry, _, _) = register_emitter_release(
        &mut transport,
        download_base,
        "faberlang",
        "faber-emit-rust",
        "rust",
        "1.0.0",
        "faber-emit-rust-v1.0.0",
        ">=1.35.0, <2.0.0",
        158,
        triple,
        &script,
    );
    transport.insert_json(
        catalog_url,
        &serde_json::json!({
            "schemaVersion": 1, "package": "@faberlang/faber-emit-rust",
            "component": "faber-emit-rust", "role": "emitter", "target": "rust",
            "releases": [entry]
        }),
    );

    let compat = test_compat("1.35.0", 158);
    let spec = ScopedSpec::parse("@faberlang/faber-emit-rust").expect("spec");
    let options = InstallOptions {
        force: true,
        host_triple: Some(triple),
        base_url: None,
    };
    let verify = |bin: &Path, target: &str| verify_emitter_capabilities(bin, target, &compat);

    let err = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
        .expect_err("dev link must block install even with --force");
    assert!(err.contains("development link is active"), "{err}");
    assert!(
        err.contains("faber library remove faber-emit-rust"),
        "{err}"
    );
    assert_eq!(fs::read_link(&active).expect("dev link intact"), record);
}

#[cfg(unix)]
#[test]
fn third_party_repo_releases_fallback_and_pure_source_fallback() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let triple = "aarch64-apple-darwin";
    let compat = test_compat("1.35.0", 158);
    let options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: None,
    };
    let verify = |bin: &Path, target: &str| verify_emitter_capabilities(bin, target, &compat);

    // 1. Third-party `@acme/faber-emit-zig` has no `acme/releases` catalog (404),
    //    but publishes `.identity.json` assets on `acme/faber-emit-zig` GitHub Releases.
    {
        let mut transport = MemoryTransport::new();
        transport.insert_not_found(
            "https://github.com/acme/releases/releases/download/catalog/faber-emit-zig.json",
        );
        let download_base = "https://github.com/acme/faber-emit-zig/releases/download";
        let script = emitter_script("zig", 158, "zig-1.0.0");
        let _ = register_emitter_release(
            &mut transport,
            download_base,
            "acme",
            "faber-emit-zig",
            "zig",
            "1.0.0",
            "v1.0.0",
            ">=1.35.0, <2.0.0",
            158,
            triple,
            &script,
        );
        transport.insert_json(
            "https://api.github.com/repos/acme/faber-emit-zig/releases?per_page=100&page=1",
            &serde_json::json!([
                {
                    "tag_name": "v1.0.0",
                    "draft": false,
                    "prerelease": false,
                    "assets": [
                        { "name": format!("faber-emit-zig-v1.0.0-{triple}.tar.gz") },
                        { "name": format!("faber-emit-zig-v1.0.0-{triple}.tar.gz.sha256") },
                        { "name": format!("faber-emit-zig-v1.0.0-{triple}.identity.json") }
                    ]
                }
            ]),
        );

        let spec = ScopedSpec::parse("@acme/faber-emit-zig").expect("spec");
        let outcome = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
            .expect("third-party fallback install");
        let ScopedInstallOutcome::Installed(summary) = outcome else {
            panic!("expected Installed from repo releases fallback");
        };
        assert_eq!(summary.version, "1.0.0");
        assert_eq!(
            fs::read_link(home.join("emitters/faber-emit-zig")).expect("symlink"),
            PathBuf::from("faber-emit-zig-1.0.0")
        );
        let receipts = list_installed(&home).expect("list");
        assert_eq!(receipts[0].origin, ReleaseOrigin::GithubReleases);
        assert_eq!(receipts[0].release_repo, "acme/faber-emit-zig");
    }

    // 2. Pure-source repo (catalog 404 + releases with no `.identity.json` assets) falls back to source.
    {
        let mut transport = MemoryTransport::new();
        transport.insert_not_found(
            "https://github.com/community/releases/releases/download/catalog/utils.json",
        );
        transport.insert_json(
            "https://api.github.com/repos/community/utils/releases?per_page=100&page=1",
            &serde_json::json!([]),
        );
        let spec = ScopedSpec::parse("@community/utils").expect("spec");
        let outcome = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
            .expect("fallback to source");
        let ScopedInstallOutcome::FallbackToSource(gh) = outcome else {
            panic!("expected FallbackToSource");
        };
        assert_eq!(gh.owner, "community");
        assert_eq!(gh.repo, "utils");
    }
}

#[cfg(unix)]
#[test]
fn versioned_library_install_uses_any_asset_and_relative_symlink() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let download_base = "https://github.com/faberlang/releases/releases/download";
    let catalog_url = "https://github.com/faberlang/releases/releases/download/catalog/gradus.json";

    let manifest = b"[package]\nname = \"gradus\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"gradus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n";
    let lib_src = b"pub fn one() -> int {\n    return 1\n}\n";
    let archive = build_tar_gz(&[
        ("gradus-v1.0.0/faber.toml", manifest),
        ("gradus-v1.0.0/src/math.fab", lib_src),
    ]);
    let archive_sha = sha256_hex(&archive);
    let archive_name = "gradus-v1.0.0-any.tar.gz";
    let sha_name = "gradus-v1.0.0-any.tar.gz.sha256";
    let id_name = "gradus-v1.0.0-any.identity.json";

    let mut transport = MemoryTransport::new();
    transport.insert_bytes(
        format!("{download_base}/gradus-v1.0.0/{archive_name}"),
        archive,
    );
    transport.insert_bytes(
        format!("{download_base}/gradus-v1.0.0/{sha_name}"),
        format!("{archive_sha}  {archive_name}\n").into_bytes(),
    );
    transport.insert_json(
        format!("{download_base}/gradus-v1.0.0/{id_name}"),
        &serde_json::json!({
            "schemaVersion": 1,
            "package": "@faberlang/gradus",
            "component": "gradus",
            "version": "1.0.0",
            "role": "library",
            "provider": "gradus",
            "faber": ">=1.35.0, <2.0.0",
            "commit": "deadbeef",
            "target_triple": "any",
            "archive": archive_name,
            "archiveSha256": archive_sha,
        }),
    );
    transport.insert_json(
        catalog_url,
        &serde_json::json!({
            "schemaVersion": 1,
            "package": "@faberlang/gradus",
            "component": "gradus",
            "role": "library",
            "provider": "gradus",
            "releases": [{
                "version": "1.0.0",
                "tag": "gradus-v1.0.0",
                "faber": ">=1.35.0, <2.0.0",
                "assets": {
                    "any": {
                        "archive": archive_name,
                        "sha256": sha_name,
                        "identity": id_name,
                    }
                }
            }]
        }),
    );

    let compat = test_compat("1.35.0", 158);
    let spec = ScopedSpec::parse("@faberlang/gradus").expect("spec");
    let options = InstallOptions {
        force: false,
        host_triple: None,
        base_url: None,
    };
    let verify = |_: &Path, _: &str| Ok(());
    let outcome = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
        .expect("install library");
    let ScopedInstallOutcome::Installed(summary) = outcome else {
        panic!("expected Installed library");
    };
    assert_eq!(summary.role, PackageRole::Library);
    assert_eq!(summary.version, "1.0.0");
    assert_eq!(
        summary.active_path,
        home.join("libraries/@faberlang/gradus")
    );
    assert_eq!(
        summary.versioned_path,
        home.join("libraries/@faberlang/gradus-1.0.0")
    );
    assert_eq!(
        fs::read_link(home.join("libraries/@faberlang/gradus")).expect("library symlink"),
        PathBuf::from("gradus-1.0.0")
    );
    assert!(
        home.join("libraries/@faberlang/gradus/faber.toml")
            .is_file()
    );
    assert!(
        home.join("libraries/@faberlang/gradus/src/math.fab")
            .is_file()
    );

    remove_scoped(&home, "@faberlang/gradus").expect("remove library");
    assert!(!home.join("libraries/@faberlang/gradus").exists());
    assert!(!home.join("libraries/@faberlang/gradus-1.0.0").exists());
    assert!(!home.join("libraries/@faberlang").exists());
}

#[cfg(unix)]
#[test]
fn sync_for_faber_updates_online_rolls_back_offline_and_skips_dev_links() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let mirror = dir.path().join("mirror");
    let triple = "aarch64-apple-darwin";

    // Populate a local mirror directory to also exercise LiveTransport with `base_url`.
    let write_mirror_release = |version: &str, hir: u32| {
        let tag = format!("faber-emit-rust-v{version}");
        let tag_dir = mirror.join(&tag);
        fs::create_dir_all(&tag_dir).expect("tag dir");
        let script = emitter_script("rust", hir, version);
        let archive = build_tar_gz(&[("bin/faber-emit-rust", &script)]);
        let archive_sha = sha256_hex(&archive);
        let binary_sha = sha256_hex(&script);
        let archive_name = format!("faber-emit-rust-v{version}-{triple}.tar.gz");
        let sha_name = format!("{archive_name}.sha256");
        let id_name = format!("faber-emit-rust-v{version}-{triple}.identity.json");
        fs::write(tag_dir.join(&archive_name), &archive).expect("write archive");
        fs::write(
            tag_dir.join(&sha_name),
            format!("{archive_sha}  {archive_name}\n"),
        )
        .expect("sha");
        fs::write(
            tag_dir.join(&id_name),
            serde_json::to_vec(&serde_json::json!({
                "schemaVersion": 1,
                "package": "@faberlang/faber-emit-rust",
                "component": "faber-emit-rust",
                "version": version,
                "role": "emitter",
                "target": "rust",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": hir },
                "commit": "abcdef0123",
                "target_triple": triple,
                "archive": archive_name,
                "archiveSha256": archive_sha,
                "binarySha256": binary_sha,
            }))
            .expect("id json"),
        )
        .expect("write id");
        serde_json::json!({
            "version": version,
            "tag": tag,
            "faber": ">=1.35.0, <2.0.0",
            "protocol_version": 1,
            "schema_versions": { "hir": hir },
            "assets": {
                triple: {
                    "archive": archive_name,
                    "sha256": sha_name,
                    "identity": id_name,
                }
            }
        })
    };

    let r1 = write_mirror_release("1.0.0", 158);
    let r2 = write_mirror_release("1.1.0", 159);
    fs::create_dir_all(mirror.join("catalog")).expect("catalog dir");
    fs::write(
        mirror.join("catalog/faber-emit-rust.json"),
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 1,
            "package": "@faberlang/faber-emit-rust",
            "component": "faber-emit-rust",
            "role": "emitter",
            "target": "rust",
            "releases": [r1, r2]
        }))
        .expect("catalog json"),
    )
    .expect("write catalog");

    let mirror_str = mirror.to_str().expect("mirror str");
    let options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: Some(mirror_str),
    };
    let mut live = LiveTransport::new();

    // 1. Install v1.0.0 for faber 1.35.0 (hir=158) via local mirror.
    let compat_35 = test_compat("1.35.0", 158);
    let spec = ScopedSpec::parse("@faberlang/faber-emit-rust").expect("spec");
    install_scoped(&home, &spec, &compat_35, &options, &mut live, &|b, t| {
        verify_emitter_capabilities(b, t, &compat_35)
    })
    .expect("install 1.0.0 from mirror");
    assert_eq!(
        fs::read_link(home.join("emitters/faber-emit-rust")).expect("link 1.0.0"),
        PathBuf::from("faber-emit-rust-1.0.0")
    );

    // 2. Sync for faber 1.36.0 (hir=159): automatically upgrades to 1.1.0!
    let compat_36 = test_compat("1.36.0", 159);
    let reports =
        sync_installed_packages_for_faber(&home, &compat_36, &options, &mut live, &|b, t| {
            verify_emitter_capabilities(b, t, &compat_36)
        })
        .expect("sync to 1.36.0");
    assert_eq!(
        reports,
        vec![PackageSyncReport {
            package: "@faberlang/faber-emit-rust".to_owned(),
            status: PackageSyncStatus::Updated {
                from: "1.0.0".to_owned(),
                to: "1.1.0".to_owned(),
            },
        }]
    );
    assert_eq!(
        fs::read_link(home.join("emitters/faber-emit-rust")).expect("link 1.1.0"),
        PathBuf::from("faber-emit-rust-1.1.0")
    );

    // 3. Offline rollback back to faber 1.35.0 (hir=158): switches symlink back locally!
    let mut offline = FailingTransport;
    let rollback_reports =
        sync_installed_packages_for_faber(&home, &compat_35, &options, &mut offline, &|b, t| {
            verify_emitter_capabilities(b, t, &compat_35)
        })
        .expect("offline rollback sync");
    assert_eq!(
        rollback_reports,
        vec![PackageSyncReport {
            package: "@faberlang/faber-emit-rust".to_owned(),
            status: PackageSyncStatus::SwitchedLocal {
                from: "1.1.0".to_owned(),
                to: "1.0.0".to_owned(),
            },
        }]
    );
    assert_eq!(
        fs::read_link(home.join("emitters/faber-emit-rust")).expect("link rolled back"),
        PathBuf::from("faber-emit-rust-1.0.0")
    );

    // A staged compiler with an in-process emitter needs no registry or binary probe.
    let built_in = compat_36
        .clone()
        .with_in_process_emitters(["rust".to_owned()]);
    let mut no_fetch = MemoryTransport::new();
    let reports =
        sync_installed_packages_for_faber(&home, &built_in, &options, &mut no_fetch, &|_, _| {
            panic!("must not probe")
        })
        .expect("offline built-in sync");
    assert!(no_fetch.requests.is_empty());
    assert_eq!(
        reports,
        vec![PackageSyncReport {
            package: "@faberlang/faber-emit-rust".to_owned(),
            status: PackageSyncStatus::BuiltIn {
                target: "rust".to_owned()
            },
        }]
    );

    // 4. Adding a development link causes sync to skip that target cleanly.
    fs::create_dir_all(home.join("development-links")).expect("dev dir");
    let dev_bin = dir.path().join("dev-rust");
    fs::write(&dev_bin, b"dev").expect("dev bin");
    std::os::unix::fs::symlink(&dev_bin, home.join("development-links/faber-emit-rust"))
        .expect("dev link");
    let skipped_reports =
        sync_installed_packages_for_faber(&home, &built_in, &options, &mut live, &|b, t| {
            verify_emitter_capabilities(b, t, &built_in)
        })
        .expect("sync with dev link");
    assert_eq!(
        skipped_reports,
        vec![PackageSyncReport {
            package: "@faberlang/faber-emit-rust".to_owned(),
            status: PackageSyncStatus::SkippedDevLink {
                target: "rust".to_owned(),
            },
        }]
    );
}

#[test]
fn version_only_compatibility_degrades_gracefully_for_unprobed_binaries() {
    let compat = FaberCompatibility::version_only(Version::new(1, 35, 0));
    assert!(compat.summary().contains("schemas=unprobed"));
    assert!(compat.check_schema("hir", 150).is_ok());
    assert!(compat.check_schema("mir", 1).is_ok());
    assert!(compat.check_schema("kir", 1).is_ok());
    assert!(compat.check_schema("lir", 1).is_ok());
    assert!(compat.check_schema("unknown", 1).is_err());

    let with_lir = FaberCompatibility::new(Version::new(1, 36, 0), 150, 2, 4, Some(1))
        .with_lir_schema(Some(1));
    assert!(with_lir.check_schema("lir", 1).is_ok());
    let mismatch = with_lir.check_schema("lir", 9).unwrap_err();
    assert!(
        mismatch.contains("lir") && mismatch.contains("1"),
        "{mismatch}"
    );

    let without_lir = FaberCompatibility::new(Version::new(1, 36, 0), 150, 2, 4, Some(1));
    let unavailable = without_lir.check_schema("lir", 1).unwrap_err();
    assert!(unavailable.contains("unavailable"), "{unavailable}");

    let schemas = BTreeMap::from([("hir".to_owned(), 150)]);
    assert!(
        check_release_compatibility(
            PackageRole::Emitter,
            &Version::new(1, 0, 0),
            ">=1.34.0, <1.36.0",
            Some(1),
            &schemas,
            &compat,
        )
        .is_ok()
    );
    // Still enforces faber semver range, major alignment, and protocol version.
    assert!(
        check_release_compatibility(
            PackageRole::Emitter,
            &Version::new(1, 1, 0),
            ">=1.36.0, <2.0.0",
            Some(1),
            &schemas,
            &compat,
        )
        .is_err()
    );
    assert!(
        check_release_compatibility(
            PackageRole::Emitter,
            &Version::new(2, 0, 0),
            ">=1.34.0, <3.0.0",
            Some(1),
            &schemas,
            &compat,
        )
        .is_err()
    );
    assert!(
        check_release_compatibility(
            PackageRole::Emitter,
            &Version::new(1, 0, 0),
            ">=1.34.0, <1.36.0",
            Some(2),
            &schemas,
            &compat,
        )
        .is_err()
    );
}

#[cfg(unix)]
#[test]
fn scoped_libraries_with_same_package_name_coexist_under_owner_dirs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let compat = test_compat("1.35.0", 158);
    let options = InstallOptions {
        force: false,
        host_triple: None,
        base_url: None,
    };
    let verify = |_: &Path, _: &str| Ok(());
    let mut transport = MemoryTransport::new();

    for (owner, value) in [("foo", 11), ("bar", 29)] {
        let math_src = format!("@ public\nfn value() → signed {{ return {value} }}\n");
        let archive = build_tar_gz(&[
            (
                "util-1.0.0/faber.toml",
                b"[package]\nname = \"util\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"util\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
            ),
            ("util-1.0.0/src/math.fab", math_src.as_bytes()),
        ]);
        let archive_sha = sha256_hex(&archive);
        let archive_name = "util-1.0.0-any.tar.gz";
        let sha_name = "util-1.0.0-any.tar.gz.sha256";
        let id_name = "util-1.0.0-any.identity.json";
        let download_base = format!("https://github.com/{owner}/releases/releases/download");
        let catalog_url = format!("{download_base}/catalog/util.json");
        transport.insert_bytes(
            format!("{download_base}/util-v1.0.0/{archive_name}"),
            archive,
        );
        transport.insert_bytes(
            format!("{download_base}/util-v1.0.0/{sha_name}"),
            format!("{archive_sha}  {archive_name}\n").into_bytes(),
        );
        transport.insert_json(
            format!("{download_base}/util-v1.0.0/{id_name}"),
            &serde_json::json!({
                "schemaVersion": 1,
                "package": format!("@{owner}/util"),
                "component": "util",
                "version": "1.0.0",
                "role": "library",
                "provider": "util",
                "faber": ">=1.35.0, <2.0.0",
                "commit": "deadbeef",
                "target_triple": "any",
                "archive": archive_name,
                "archiveSha256": archive_sha,
            }),
        );
        transport.insert_json(
            catalog_url,
            &serde_json::json!({
                "schemaVersion": 1,
                "package": format!("@{owner}/util"),
                "component": "util",
                "role": "library",
                "provider": "util",
                "releases": [{
                    "version": "1.0.0",
                    "tag": "util-v1.0.0",
                    "faber": ">=1.35.0, <2.0.0",
                    "assets": {
                        "any": {
                            "archive": archive_name,
                            "sha256": sha_name,
                            "identity": id_name,
                        }
                    }
                }]
            }),
        );

        let spec = ScopedSpec::parse(&format!("@{owner}/util")).expect("spec");
        let outcome = install_scoped(&home, &spec, &compat, &options, &mut transport, &verify)
            .expect("install");
        assert!(matches!(outcome, ScopedInstallOutcome::Installed(_)));
    }

    assert_eq!(
        fs::read_link(home.join("libraries/@foo/util")).expect("foo link"),
        PathBuf::from("util-1.0.0")
    );
    assert_eq!(
        fs::read_link(home.join("libraries/@bar/util")).expect("bar link"),
        PathBuf::from("util-1.0.0")
    );
    assert!(
        fs::read_to_string(home.join("libraries/@foo/util/src/math.fab"))
            .expect("foo math")
            .contains("11")
    );
    assert!(
        fs::read_to_string(home.join("libraries/@bar/util/src/math.fab"))
            .expect("bar math")
            .contains("29")
    );
}

#[test]
fn select_compatible_release_skips_newer_incompatible_hir_schema() {
    let catalog: Catalog = serde_json::from_value(serde_json::json!({
        "schemaVersion": 1,
        "package": "@faberlang/faber-emit-rust",
        "component": "faber-emit-rust",
        "role": "emitter",
        "target": "rust",
        "releases": [
            {
                "version": "1.0.0",
                "tag": "faber-emit-rust-v1.0.0",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 158 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "a.tar.gz", "sha256": "a.tar.gz.sha256", "identity": "a.identity.json"
                    }
                }
            },
            {
                "version": "1.1.0",
                "tag": "faber-emit-rust-v1.1.0",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 161 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "b.tar.gz", "sha256": "b.tar.gz.sha256", "identity": "b.identity.json"
                    }
                }
            },
            {
                "version": "1.2.0",
                "tag": "faber-emit-rust-v1.2.0",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 161 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "c.tar.gz", "sha256": "c.tar.gz.sha256", "identity": "c.identity.json"
                    }
                }
            },
            {
                "version": "1.3.0",
                "tag": "faber-emit-rust-v1.3.0",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 162 },
                "assets": {
                    "aarch64-apple-darwin": {
                        "archive": "d.tar.gz", "sha256": "d.tar.gz.sha256", "identity": "d.identity.json"
                    }
                }
            }
        ]
    }))
    .expect("catalog");

    let compat = test_compat("1.35.0", 161);
    let (selected, triple, _) =
        select_compatible_release(&catalog, None, &compat, Some("aarch64-apple-darwin"))
            .expect("must skip 1.3.0 (hir 162) and 1.0.0 (hir 158) and pick 1.2.0 (hir 161)");
    assert_eq!(selected.version, "1.2.0");
    assert_eq!(selected.tag, "faber-emit-rust-v1.2.0");
    assert_eq!(triple, "aarch64-apple-darwin");

    // When only HIR 158 exists against active HIR 161, selection fails closed with schema detail.
    let mut outdated_only = catalog;
    outdated_only
        .releases
        .retain(|entry| entry.version == "1.0.0");
    let err =
        select_compatible_release(&outdated_only, None, &compat, Some("aarch64-apple-darwin"))
            .expect_err("only HIR 158 release must fail closed against HIR 161");
    assert!(err.contains("hir schema 158 != active 161"), "{err}");
}

#[test]
fn air_catalog_and_mock_capabilities_fail_closed() {
    let version = Version::new(1, 36, 0);
    let known =
        FaberCompatibility::new(version.clone(), 150, 2, 4, None).with_air(Some(7), Some(true));
    let unknown = FaberCompatibility::new(version.clone(), 150, 2, 4, None);
    let disabled = known.clone().with_air(Some(7), Some(false));
    for compat in [
        &unknown,
        &disabled,
        &FaberCompatibility::version_only(version),
    ] {
        assert!(compat.check_schema("air", 7).is_err());
    }
    assert!(unknown.summary().contains("air=unconfirmed"));
    assert!(disabled.summary().contains("air=unavailable"));
    assert!(known.summary().contains("air=7"));
    assert!(known.check_schema("air", 7).is_ok());
    assert!(known.check_schema("air", 6).is_err());
    assert!(known.check_schema("mir", 2).is_ok());
    assert!(known.check_schema("mir", 4).is_ok());
    let current = FaberCompatibility::current().unwrap().schemas.unwrap();
    assert_eq!(
        current.air_available,
        Some(radix::services::air_validation::AVAILABLE)
    );
    assert_eq!(
        current.air,
        radix::services::air_validation::AVAILABLE
            .then_some(radix::services::air_validation::SCHEMA)
    );
    let catalog: Catalog = serde_json::from_value(serde_json::json!({
        "schemaVersion": 1, "package": "@faberlang/faber-emit-stablehlo",
        "component": "faber-emit-stablehlo", "role": "emitter", "target": "stablehlo",
        "releases": [
            {"version":"1.0.0", "tag":"v1.0.0", "faber":">=1.0.0, <2.0.0", "protocol_version":1,
             "schema_versions":{"air":7,"mir":4}, "assets":{"test-triple":{"archive":"a.tar.gz","sha256":"a.sha256","identity":"a.json"}}},
            {"version":"1.1.0", "tag":"v1.1.0", "faber":">=1.0.0, <2.0.0", "protocol_version":1,
             "schema_versions":{"air":6,"mir":4}, "assets":{"test-triple":{"archive":"b.tar.gz","sha256":"b.sha256","identity":"b.json"}}}
        ]
    })).unwrap();
    let mut mixed_bad = catalog.clone();
    mixed_bad.releases[0]
        .schema_versions
        .insert("mir".to_owned(), 9);
    assert!(select_compatible_release(&mixed_bad, None, &known, Some("test-triple")).is_err());
    let selected = select_compatible_release(&catalog, None, &known, Some("test-triple")).unwrap();
    assert_eq!(selected.0.version, "1.0.0");
    assert!(select_compatible_release(&catalog, None, &unknown, Some("test-triple")).is_err());
    assert!(select_compatible_release(&catalog, None, &disabled, Some("test-triple")).is_err());
    assert!(
        check_release_compatibility(
            PackageRole::Emitter,
            &Version::new(1, 0, 0),
            ">=1.0.0, <2.0.0",
            Some(1),
            &BTreeMap::new(),
            &known
        )
        .is_err()
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("faber-emit-stablehlo");
        for (tiers, versions, valid) in [
            (r#"["air"]"#, r#"{"air":7}"#, true),
            (r#"["air"]"#, r#"{"air":6}"#, false),
            (r#"["air"]"#, r#"{}"#, false),
            (
                r#"[{"tier":"air","schema_version":7}]"#,
                r#"{"air":6}"#,
                false,
            ),
            (r#"["air","mir"]"#, r#"{"air":7,"mir":4}"#, true),
            (r#"["air","mir"]"#, r#"{"air":7,"mir":9}"#, false),
            (r#"["air"]"#, r#"{"air":7,"mir":4}"#, false),
            (r#"["air","air"]"#, r#"{"air":7}"#, false),
        ] {
            let json = format!(
                r#"{{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","standalone_air":true,"input_tiers":{tiers},"schema_versions":{versions}}}"#
            );
            fs::write(&binary, format!("#!/bin/sh\nprintf '%s' '{json}'\n")).unwrap();
            fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(
                verify_emitter_capabilities(&binary, "stablehlo", &known).is_ok(),
                valid,
                "{json}"
            );
            assert!(verify_emitter_capabilities(&binary, "stablehlo", &unknown).is_err());
        }
    }
}

#[cfg(unix)]
#[test]
fn air_managed_install_and_offline_sync_refuse_stale_reader() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let triple = "aarch64-apple-darwin";
    let base = "https://github.com/faberlang/releases/releases/download";
    let catalog_url = format!("{base}/catalog/faber-emit-stablehlo.json");
    let mut transport = MemoryTransport::new();
    let script = |schema| {
        format!("#!/bin/sh\nprintf '%s' '{{\"protocol_version\":1,\"target\":\"stablehlo\",\"output_extension\":\"mlir\",\"standalone_air\":true,\"input_tiers\":[\"air\"],\"schema_versions\":{{\"air\":{schema}}}}}'\n").into_bytes()
    };
    let mut releases = Vec::new();
    for (version, air) in [("1.0.0", 7), ("1.1.0", 8)] {
        let tag = format!("faber-emit-stablehlo-v{version}");
        let bytes = script(air);
        let (mut entry, archive_sha, binary_sha) = register_emitter_release(
            &mut transport,
            base,
            "faberlang",
            "faber-emit-stablehlo",
            "stablehlo",
            version,
            &tag,
            ">=1.0.0, <2.0.0",
            150,
            triple,
            &bytes,
        );
        entry["schema_versions"] = serde_json::json!({"air": air});
        let archive = format!("faber-emit-stablehlo-v{version}-{triple}.tar.gz");
        transport.insert_json(format!("{base}/{tag}/faber-emit-stablehlo-v{version}-{triple}.identity.json"), &serde_json::json!({
            "schemaVersion":1,"package":"@faberlang/faber-emit-stablehlo", "component":"faber-emit-stablehlo", "version":version,
            "role":"emitter", "target":"stablehlo", "faber":">=1.0.0, <2.0.0", "protocol_version":1,
            "schema_versions":{"air":air}, "commit":"abc", "target_triple":triple, "archive":archive,
            "archiveSha256":archive_sha, "binarySha256":binary_sha
        }));
        releases.push(entry);
    }
    transport.insert_json(catalog_url, &serde_json::json!({"schemaVersion":1,"package":"@faberlang/faber-emit-stablehlo","component":"faber-emit-stablehlo","role":"emitter","target":"stablehlo","releases":releases}));
    // An identity that disagrees with a matching catalog must fail before activation.
    let bad_home = dir.path().join("bad-home");
    let bad_tag = "faber-emit-stablehlo-v1.0.0";
    let identity_url =
        format!("{base}/{bad_tag}/faber-emit-stablehlo-v1.0.0-{triple}.identity.json");
    let original = transport
        .routes
        .get(&identity_url)
        .unwrap()
        .clone()
        .unwrap();
    let mut identity: serde_json::Value = serde_json::from_slice(&original).unwrap();
    identity["schema_versions"]["air"] = serde_json::json!(6);
    transport.insert_json(&identity_url, &identity);
    let old_compat = test_compat("1.36.0", 150).with_air(Some(7), Some(true));
    let bad_spec = ScopedSpec::parse("@faberlang/faber-emit-stablehlo").unwrap();
    let bad_options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: None,
    };
    let err = install_scoped(
        &bad_home,
        &bad_spec,
        &old_compat,
        &bad_options,
        &mut transport,
        &|b, t| verify_emitter_capabilities(b, t, &old_compat),
    )
    .unwrap_err();
    assert!(
        err.contains("identity receipt") && err.contains("air schema"),
        "{err}"
    );
    assert!(!bad_home.join("emitters/faber-emit-stablehlo").exists());
    transport.insert_bytes(identity_url, original);
    let old = test_compat("1.36.0", 150).with_air(Some(7), Some(true));
    let new = test_compat("1.36.0", 150).with_air(Some(8), Some(true));
    let spec = ScopedSpec::parse("@faberlang/faber-emit-stablehlo").unwrap();
    let options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: None,
    };
    install_scoped(&home, &spec, &old, &options, &mut transport, &|b, t| {
        verify_emitter_capabilities(b, t, &old)
    })
    .unwrap();
    let active = home.join("emitters/faber-emit-stablehlo");
    assert_eq!(
        fs::read_link(&active).unwrap(),
        PathBuf::from("faber-emit-stablehlo-1.0.0")
    );
    sync_installed_packages_for_faber(&home, &new, &options, &mut transport, &|b, t| {
        verify_emitter_capabilities(b, t, &new)
    })
    .unwrap();
    assert_eq!(
        fs::read_link(&active).unwrap(),
        PathBuf::from("faber-emit-stablehlo-1.1.0")
    );
    let mut offline = FailingTransport;
    sync_installed_packages_for_faber(&home, &old, &options, &mut offline, &|b, t| {
        verify_emitter_capabilities(b, t, &old)
    })
    .unwrap();
    assert_eq!(
        fs::read_link(&active).unwrap(),
        PathBuf::from("faber-emit-stablehlo-1.0.0")
    );
    let unknown = test_compat("1.36.0", 150);
    let reports =
        sync_installed_packages_for_faber(&home, &unknown, &options, &mut offline, &|b, t| {
            verify_emitter_capabilities(b, t, &unknown)
        })
        .unwrap();
    assert!(!matches!(
        reports[0].status,
        PackageSyncStatus::UpToDate { .. } | PackageSyncStatus::SwitchedLocal { .. }
    ));
}

#[cfg(unix)]
#[test]
fn device_runtime_install_sync_offline_switch_and_remove() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let triple = "aarch64-apple-darwin";
    let base = "https://github.com/faberlang/releases/releases/download";
    let catalog_url = format!("{base}/catalog/faber-device-runtime.json");
    let mut transport = MemoryTransport::new();

    let mut releases = Vec::new();
    for (version, faber_req, marker) in [
        ("1.38.0", ">=1.38.0, <1.39.0", "device-1.38.0"),
        ("1.39.0", ">=1.39.0, <1.40.0", "device-1.39.0"),
    ] {
        let tag = format!("faber-device-runtime-v{version}");
        let archive_name = format!("faber-device-runtime-v{version}-{triple}.tar.gz");
        let sha_name = format!("{archive_name}.sha256");
        let id_name = format!("faber-device-runtime-v{version}-{triple}.identity.json");
        let bin_bytes = format!("#!/bin/sh\n# {marker}\nexit 0\n").into_bytes();
        let archive_bytes = build_tar_gz(&[("bin/faber-device-runtime", &bin_bytes)]);
        let archive_sha = sha256_hex(&archive_bytes);
        let binary_sha = sha256_hex(&bin_bytes);

        transport.insert_bytes(format!("{base}/{tag}/{archive_name}"), archive_bytes);
        transport.insert_bytes(
            format!("{base}/{tag}/{sha_name}"),
            format!("{archive_sha}  {archive_name}\n").into_bytes(),
        );
        transport.insert_json(
            format!("{base}/{tag}/{id_name}"),
            &serde_json::json!({
                "schemaVersion": 1,
                "package": "@faberlang/faber-device-runtime",
                "component": "faber-device-runtime",
                "version": version,
                "role": "device",
                "target": "runtime",
                "faber": faber_req,
                "commit": "abc123",
                "target_triple": triple,
                "archive": archive_name,
                "archiveSha256": archive_sha,
                "binarySha256": binary_sha,
            }),
        );
        releases.push(serde_json::json!({
            "version": version,
            "tag": tag,
            "faber": faber_req,
            "assets": {
                triple: {
                    "archive": archive_name,
                    "sha256": sha_name,
                    "identity": id_name,
                }
            }
        }));
    }
    transport.insert_json(
        catalog_url,
        &serde_json::json!({
            "schemaVersion": 1,
            "package": "@faberlang/faber-device-runtime",
            "component": "faber-device-runtime",
            "role": "device",
            "target": "runtime",
            "releases": releases,
        }),
    );

    let spec = ScopedSpec::parse("@faberlang/faber-device-runtime").unwrap();
    let options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: None,
    };
    let compat_38 = test_compat("1.38.0", 167);
    let compat_39 = test_compat("1.39.0", 167);

    let outcome = install_scoped(
        &home,
        &spec,
        &compat_38,
        &options,
        &mut transport,
        &|_, _| {
            panic!("device role should not invoke emitter capabilities verifier");
        },
    )
    .unwrap();
    let ScopedInstallOutcome::Installed(summary) = outcome else {
        panic!("expected Installed outcome");
    };
    assert_eq!(summary.role, PackageRole::Device);
    assert_eq!(summary.version, "1.38.0");
    let active = home.join("devices/faber-device-runtime");
    assert_eq!(
        fs::read_link(&active).unwrap(),
        PathBuf::from("faber-device-runtime-1.38.0")
    );

    // Upgrade via sync to 1.39.0.
    let reports =
        sync_installed_packages_for_faber(&home, &compat_39, &options, &mut transport, &|_, _| {
            Ok(())
        })
        .unwrap();
    assert_eq!(reports.len(), 1);
    assert!(matches!(
        &reports[0].status,
        PackageSyncStatus::Updated { from, to } if from == "1.38.0" && to == "1.39.0"
    ));
    assert_eq!(
        fs::read_link(&active).unwrap(),
        PathBuf::from("faber-device-runtime-1.39.0")
    );

    // Offline downgrade back to 1.38.0 using locally cached version.
    let mut offline = FailingTransport;
    let reports = sync_installed_packages_for_faber(
        &home,
        &compat_38,
        &options,
        &mut offline,
        &|_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(reports.len(), 1);
    assert!(matches!(
        &reports[0].status,
        PackageSyncStatus::SwitchedLocal { from, to } if from == "1.39.0" && to == "1.38.0"
    ));
    assert_eq!(
        fs::read_link(&active).unwrap(),
        PathBuf::from("faber-device-runtime-1.38.0")
    );

    // Selector matching and clean removal.
    let found = find_matching_receipts(&home, "faber-device-runtime").unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].role, PackageRole::Device);
    remove_scoped(&home, "@faberlang/faber-device-runtime").unwrap();
    assert!(!active.exists());
    assert!(!home.join("devices/faber-device-runtime-1.38.0").exists());
    assert!(!home.join("devices/faber-device-runtime-1.39.0").exists());
}

fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default();
        for (path, bytes) in entries {
            writer.start_file(*path, opts).unwrap();
            writer.write_all(bytes).unwrap();
        }
        writer.finish().unwrap();
    }
    cursor.into_inner()
}

#[test]
fn zip_emitter_and_library_extraction_match_tar_safety_rules() {
    let dir = tempfile::tempdir().unwrap();
    let payload = b"fake-wasm-emitter-binary";
    let bin_name = format!("bin/faber-emit-wasm{EXE_SUFFIX}");
    let emitter_zip = build_zip(&[(&bin_name, payload)]);
    let dest = dir.path().join(format!("faber-emit-wasm{EXE_SUFFIX}"));
    let sha = extract_archive_binary(&emitter_zip, "faber-emit-wasm", &dest).unwrap();
    assert_eq!(sha, sha256_hex(payload));
    assert_eq!(fs::read(&dest).unwrap(), payload);

    let lib_zip = build_zip(&[
        (
            "windows-0.1.0/faber.toml",
            b"[package]\nname = \"windows\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"windows\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n",
        ),
        ("windows-0.1.0/src/os.fab", b"+++ toml\nlocale = \"en\"\n+++ faber\n"),
    ]);
    let lib_stage = dir.path().join("lib-stage");
    fs::create_dir_all(&lib_stage).unwrap();
    let root = extract_library_archive(&lib_zip, &lib_stage).unwrap();
    assert!(root.join("faber.toml").is_file());
    assert!(root.join("src/os.fab").is_file());

    let bad_zip = build_zip(&[("../escape.txt", b"nope")]);
    let bad_stage = dir.path().join("bad-stage");
    fs::create_dir_all(&bad_stage).unwrap();
    let err = extract_library_archive(&bad_zip, &bad_stage).unwrap_err();
    assert!(err.contains("unsafe path"), "unexpected err: {err}");
}

#[test]
fn scoped_emitter_install_update_and_remove_work_cross_platform() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("faber-home");
    let compat = test_compat("1.39.0", 167);
    let triple = "x86_64-pc-windows-msvc";
    let options = InstallOptions {
        force: false,
        host_triple: Some(triple),
        base_url: None,
    };
    let verify = |_: &Path, _: &str| Ok(());
    let mut transport = MemoryTransport::new();

    for (ver, body) in [
        ("1.39.0", b"wasm-v1" as &[u8]),
        ("1.39.1", b"wasm-v2" as &[u8]),
    ] {
        let bin_entry = format!("bin/faber-emit-wasm{EXE_SUFFIX}");
        let archive = build_zip(&[(&bin_entry, body)]);
        let archive_sha = sha256_hex(&archive);
        let binary_sha = sha256_hex(body);
        let archive_name = format!("faber-emit-wasm-v{ver}-{triple}.zip");
        let sha_name = format!("{archive_name}.sha256");
        let id_name = format!("faber-emit-wasm-v{ver}-{triple}.identity.json");
        let base = "https://github.com/faberlang/releases/releases/download";
        let tag = format!("faber-emit-wasm-v{ver}");
        transport.insert_bytes(format!("{base}/{tag}/{archive_name}"), archive);
        transport.insert_bytes(
            format!("{base}/{tag}/{sha_name}"),
            format!("{archive_sha}  {archive_name}\n").into_bytes(),
        );
        transport.insert_json(
            format!("{base}/{tag}/{id_name}"),
            &serde_json::json!({
                "schemaVersion": 1,
                "package": "@faberlang/faber-emit-wasm",
                "component": "faber-emit-wasm",
                "version": ver,
                "role": "emitter",
                "target": "wasm",
                "faber": ">=1.38.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": { "hir": 167 },
                "commit": "deadbeef",
                "target_triple": triple,
                "archive": archive_name,
                "archiveSha256": archive_sha,
                "binarySha256": binary_sha,
            }),
        );
    }

    let base = "https://github.com/faberlang/releases/releases/download";
    transport.insert_json(
        format!("{base}/catalog/faber-emit-wasm.json"),
        &serde_json::json!({
            "schemaVersion": 1,
            "package": "@faberlang/faber-emit-wasm",
            "component": "faber-emit-wasm",
            "role": "emitter",
            "target": "wasm",
            "releases": [
                {
                    "version": "1.39.0",
                    "tag": "faber-emit-wasm-v1.39.0",
                    "faber": ">=1.38.0, <2.0.0",
                    "protocol_version": 1,
                    "schema_versions": { "hir": 167 },
                    "assets": {
                        "x86_64-pc-windows-msvc": {
                            "archive": "faber-emit-wasm-v1.39.0-x86_64-pc-windows-msvc.zip",
                            "sha256": "faber-emit-wasm-v1.39.0-x86_64-pc-windows-msvc.zip.sha256",
                            "identity": "faber-emit-wasm-v1.39.0-x86_64-pc-windows-msvc.identity.json",
                        }
                    }
                },
                {
                    "version": "1.39.1",
                    "tag": "faber-emit-wasm-v1.39.1",
                    "faber": ">=1.38.0, <2.0.0",
                    "protocol_version": 1,
                    "schema_versions": { "hir": 167 },
                    "assets": {
                        "x86_64-pc-windows-msvc": {
                            "archive": "faber-emit-wasm-v1.39.1-x86_64-pc-windows-msvc.zip",
                            "sha256": "faber-emit-wasm-v1.39.1-x86_64-pc-windows-msvc.zip.sha256",
                            "identity": "faber-emit-wasm-v1.39.1-x86_64-pc-windows-msvc.identity.json",
                        }
                    }
                }
            ]
        }),
    );

    let pinned = ScopedSpec::parse("@faberlang/faber-emit-wasm@1.39.0").unwrap();
    let outcome =
        install_scoped(&home, &pinned, &compat, &options, &mut transport, &verify).unwrap();
    assert!(matches!(outcome, ScopedInstallOutcome::Installed(ref s) if s.version == "1.39.0"));
    let active = home.join("emitters").join(emitter_active_name("wasm"));
    assert_eq!(fs::read(&active).unwrap(), b"wasm-v1");
    assert_eq!(
        read_active_target(&active),
        Some(PathBuf::from(emitter_versioned_name("wasm", "1.39.0")))
    );

    let updated = update_scoped(
        &home,
        "@faberlang/faber-emit-wasm",
        &compat,
        &options,
        &mut transport,
        &verify,
    )
    .unwrap();
    assert_eq!(updated.version, "1.39.1");
    assert_eq!(fs::read(&active).unwrap(), b"wasm-v2");
    assert_eq!(
        read_active_target(&active),
        Some(PathBuf::from(emitter_versioned_name("wasm", "1.39.1")))
    );

    remove_scoped(&home, "@faberlang/faber-emit-wasm").unwrap();
    assert!(!active.exists());
    assert!(
        !home
            .join("emitters")
            .join(emitter_versioned_name("wasm", "1.39.0"))
            .exists()
    );
    assert!(
        !home
            .join("emitters")
            .join(emitter_versioned_name("wasm", "1.39.1"))
            .exists()
    );
}

#[cfg(unix)]
#[test]
fn toolchain_remove_prunes_other_receipts_after_store_gc() {
    use crate::package::toolchain;

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let tc = home.join("toolchains/test");
    let record = |version: &str| InstalledVersionRecord {
        version: version.to_owned(),
        tag: version.to_owned(),
        faber: "*".to_owned(),
        protocol_version: None,
        schema_versions: Default::default(),
        commit: None,
        target_triple: "any".to_owned(),
        archive_sha256: String::new(),
        binary_sha256: None,
    };
    let receipt = |name: &str, versions: &[&str]| ReleaseReceipt {
        schema_version: 1,
        package: format!("@owner/{name}"),
        owner: "owner".to_owned(),
        name: name.to_owned(),
        component: name.to_owned(),
        role: PackageRole::Library,
        target: None,
        provider: Some(name.to_owned()),
        active_version: versions[0].to_owned(),
        origin: ReleaseOrigin::Catalog,
        release_repo: "owner/releases".to_owned(),
        tag: versions[0].to_owned(),
        faber: "*".to_owned(),
        protocol_version: None,
        schema_versions: Default::default(),
        installed_versions: versions.iter().map(|v| record(v)).collect(),
        installed_at: 0,
    };
    for (name, version) in [
        ("removed", "1.0.0"),
        ("survivor", "1.0.0"),
        ("survivor", "2.0.0"),
        ("survivor", "3.0.0"),
    ] {
        fs::create_dir_all(toolchain::store_library_dir(home, "owner", name, version)).unwrap();
    }
    fs::create_dir_all(home.join("libraries/@owner/survivor-3.0.0")).unwrap();
    for name in ["removed", "survivor"] {
        toolchain::link_library_in_toolchain(home, &tc, "owner", name, "1.0.0").unwrap();
    }
    write_receipt(home, &receipt("removed", &["1.0.0"])).unwrap();
    write_receipt(home, &receipt("survivor", &["1.0.0", "2.0.0", "3.0.0"])).unwrap();

    remove_scoped_in_toolchain(home, &tc, "@owner/removed").unwrap();

    assert!(!toolchain::store_library_dir(home, "owner", "survivor", "2.0.0").exists());
    assert!(toolchain::store_library_dir(home, "owner", "survivor", "1.0.0").exists());
    assert!(read_receipt(home, "owner", "removed").unwrap().is_none());
    let survivor = read_receipt(home, "owner", "survivor").unwrap().unwrap();
    assert_eq!(
        survivor
            .installed_versions
            .iter()
            .map(|v| v.version.as_str())
            .collect::<Vec<_>>(),
        ["1.0.0", "3.0.0"]
    );
}

#[test]
fn format_fetch_error_distinguishes_truncated_body_from_pre_head_failure() {
    let url = "http://example.test/asset.tar.gz";
    let truncated = faber_leaf_core::LeafError::from_io(
        faber_leaf_net::http::TRUNCATED_BODY_ROUTE,
        "",
        &std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "connection closed after 10 of 1000 bytes",
        ),
    );
    let refused = faber_leaf_core::LeafError::from_io(
        "http:request",
        "127.0.0.1:8766",
        &std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "connection refused"),
    );
    let head_eof = faber_leaf_core::LeafError::closed("http:request", "peer closed");

    let truncated_msg = format_fetch_error(url, &truncated);
    assert!(
        truncated_msg.starts_with(&format!("download interrupted from {url}: ")),
        "{truncated_msg}"
    );
    assert!(
        !truncated_msg.starts_with("cannot reach"),
        "{truncated_msg}"
    );
    assert!(
        truncated_msg.contains("connection closed after 10 of 1000 bytes"),
        "{truncated_msg}"
    );

    assert_eq!(
        format_fetch_error(url, &refused),
        format!("cannot reach {url}: {refused}")
    );
    assert_eq!(
        format_fetch_error(url, &head_eof),
        format!("cannot reach {url}: {head_eof}")
    );
}

#[cfg(unix)]
#[test]
fn managed_any_target_library_install_aliases_self_imports_and_offline_locked_rebuild() {
    use radix::module::driver::Config;
    use radix::program::library::{LibraryHomeKind, LibraryResolver};

    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let mirror = dir.path().join("mirror");
    let tag = "sample-v1.0.0";
    let tag_dir = mirror.join(tag);
    fs::create_dir_all(&tag_dir).expect("tag dir");
    fs::create_dir_all(mirror.join("catalog")).expect("catalog dir");

    let lib_manifest = b"[package]\nname = \"sample\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"sample\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n\n[locale]\nlocale = \"en\"\n";
    let types_src = b"+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nclass Pair {\n    let signed left\n    let signed right\n}\n\n@ public\nfn make_pair(signed a, signed b) \xe2\x86\x92 Pair {\n    return Pair { left \xe2\x86\x90 a, right \xe2\x86\x90 b }\n}\n";
    let helper_src = b"+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn offset(signed v) \xe2\x86\x92 signed {\n    return v + 1\n}\n";
    let leaf_src = b"+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"sample:types\" let types\n\n@ public\nfn pair_sum(types.Pair p) \xe2\x86\x92 signed {\n    return p.left + p.right\n}\n";
    let entry_src = b"+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\" let helper\nimport from \"sample:types\" let types\nimport from \"sample:sub/leaf\" let sub_leaf\n\n@ public\nfn compute(signed a, signed b) \xe2\x86\x92 signed {\n    let types.Pair p \xe2\x86\x90 types.make_pair(a, b)\n    return helper.offset(sub_leaf.pair_sum(p))\n}\n";

    let archive = build_tar_gz(&[
        ("sample-v1.0.0/faber.toml", lib_manifest),
        ("sample-v1.0.0/src/types.fab", types_src),
        ("sample-v1.0.0/src/sub/helper.fab", helper_src),
        ("sample-v1.0.0/src/sub/leaf.fab", leaf_src),
        ("sample-v1.0.0/src/sub/entry.fab", entry_src),
    ]);
    let archive_sha = sha256_hex(&archive);
    let archive_name = "sample-v1.0.0-any.tar.gz";
    let sha_name = "sample-v1.0.0-any.tar.gz.sha256";
    let id_name = "sample-v1.0.0-any.identity.json";

    fs::write(tag_dir.join(archive_name), &archive).expect("write archive");
    fs::write(
        tag_dir.join(sha_name),
        format!("{archive_sha}  {archive_name}\n"),
    )
    .expect("write sha256");
    fs::write(
        tag_dir.join(id_name),
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 1,
            "package": "@acme/sample",
            "component": "sample",
            "version": "1.0.0",
            "role": "library",
            "provider": "sample",
            "faber": ">=1.35.0, <2.0.0",
            "commit": "0123456789abcdef0123456789abcdef01234567",
            "target_triple": "any",
            "archive": archive_name,
            "archiveSha256": archive_sha,
        }))
        .expect("serialize identity"),
    )
    .expect("write identity");
    fs::write(
        mirror.join("catalog/sample.json"),
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 1,
            "package": "@acme/sample",
            "component": "sample",
            "role": "library",
            "provider": "sample",
            "releases": [{
                "version": "1.0.0",
                "tag": tag,
                "faber": ">=1.35.0, <2.0.0",
                "assets": {
                    "any": {
                        "archive": archive_name,
                        "sha256": sha_name,
                        "identity": id_name,
                    }
                }
            }]
        }))
        .expect("serialize catalog"),
    )
    .expect("write catalog");

    let compat = test_compat("1.35.0", 158);
    let spec = ScopedSpec::parse("@acme/sample@1.0.0").expect("spec");
    let options = InstallOptions {
        force: false,
        host_triple: Some("aarch64-apple-darwin"),
        base_url: Some(mirror.to_str().expect("mirror str")),
    };
    let mut live = LiveTransport::new();
    let outcome = install_scoped(&home, &spec, &compat, &options, &mut live, &|_, _| Ok(()))
        .expect("install any-target library");
    let ScopedInstallOutcome::Installed(summary) = outcome else {
        panic!("expected Installed library outcome");
    };
    assert_eq!(summary.role, PackageRole::Library);
    assert_eq!(summary.version, "1.0.0");
    assert_eq!(summary.active_path, home.join("libraries/@acme/sample"));
    assert_eq!(
        summary.versioned_path,
        home.join("libraries/@acme/sample-1.0.0")
    );
    assert_eq!(
        fs::read_link(&summary.active_path).expect("read library symlink"),
        PathBuf::from("sample-1.0.0")
    );

    let receipt = read_receipt(&home, "acme", "sample")
        .expect("read receipt")
        .expect("receipt present");
    assert_eq!(receipt.role, PackageRole::Library);
    assert_eq!(receipt.provider.as_deref(), Some("sample"));
    assert_eq!(receipt.installed_versions.len(), 1);
    assert_eq!(receipt.installed_versions[0].target_triple, "any");
    assert_eq!(receipt.installed_versions[0].archive_sha256, archive_sha);

    // Build a consumer using both aliased (`sample:*`) and scoped (`@acme/sample:*`) imports
    // with no `--library-home` configured in faber.toml.
    let consumer = dir.path().join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("mkdir consumer");
    fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n\n[dependencies]\nsample = \"@acme/sample\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\ntarget = \"clif\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write consumer manifest");
    fs::write(
        consumer.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"sample:sub/entry\" let entry\nimport from \"@acme/sample:types\" let types\n\nmain {\n    let types.Pair p ← types.make_pair(10, 11)\n    print entry.compute(p.left, p.right)\n}\n",
    )
    .expect("write consumer main");

    // 1. Resolve, analyze, and lower against the managed home layout directly (no faber.lock yet).
    let managed_libs = home.join("libraries");
    let managed_resolver = LibraryResolver::new(&managed_libs)
        .with_home_kind(LibraryHomeKind::Managed)
        .with_dependency_aliases(BTreeMap::from([(
            "sample".to_owned(),
            "@acme/sample".to_owned(),
        )]));
    let direct = managed_resolver
        .resolve("@acme/sample:sub/entry")
        .expect("direct scoped resolve")
        .expect("module");
    let aliased = managed_resolver
        .resolve("sample:sub/entry")
        .expect("aliased scoped resolve")
        .expect("module");
    assert_eq!(direct.package, "@acme/sample");
    assert_eq!(aliased.package, "@acme/sample");
    assert_eq!(direct.interface_path, aliased.interface_path);
    let nested_self = managed_resolver
        .resolve_from_library(&direct, "sample:sub/leaf")
        .expect("nested self-import")
        .expect("module");
    assert_eq!(nested_self.package, "@acme/sample");
    assert_eq!(nested_self.module_path, vec!["sub", "leaf"]);

    let config = Config::default().with_target(radix::module::codegen::Target::MirClif);
    thread_local! {
        static TEST_MANAGED_RESOLVER: std::cell::RefCell<Option<LibraryResolver>> =
            const { std::cell::RefCell::new(None) };
    }
    fn test_managed_resolver(
        _config: &Config,
        _package_root: &Path,
    ) -> Result<LibraryResolver, Vec<radix::module::diagnostics::Diagnostic>> {
        Ok(TEST_MANAGED_RESOLVER
            .with(|slot| slot.borrow().clone().expect("managed resolver installed")))
    }
    TEST_MANAGED_RESOLVER.with(|slot| *slot.borrow_mut() = Some(managed_resolver));
    let managed_seams = radix::program::analyze::AnalysisSeams {
        locale_loader: crate::package::load_locale_pack_for_input,
        manifest_validator: crate::package::validate_product_manifest_for_spec,
        resolver_for_package: test_managed_resolver,
    };
    let (pkg, cache) = radix::program::analyze::analyze_package_retaining_library_cache(
        &config,
        &consumer,
        &managed_seams,
    )
    .unwrap_or_else(|diags| panic!("managed analysis failed: {diags:#?}"));
    TEST_MANAGED_RESOLVER.with(|slot| *slot.borrow_mut() = None);
    radix::program::mir::prepare_external_mir_package(pkg, &config, cache)
        .unwrap_or_else(|diags| panic!("managed MIR lowering failed: {diags:#?}"));

    // 2. Write faber.lock pointing at the installed managed package and delete the mirror.
    fs::remove_dir_all(&mirror).expect("remove mirror for offline check");
    let pkg_root = summary.versioned_path.display();
    let iface_root_path = summary.versioned_path.join("src");
    let iface_root = iface_root_path.display();
    fs::write(
        consumer.join("faber.lock"),
        format!(
            "[[package]]\nname = \"@acme/sample\"\nversion = \"1.0.0\"\nsource = \"release\"\npackage_root = \"{pkg_root}\"\nkind = \"lib\"\ntarget_language = \"faber\"\ntarget_triple = \"any\"\ntarget_manifest = \"\"\ninterface_root = \"{iface_root}\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
        ),
    )
    .expect("write faber.lock");

    // Offline sync must report UpToDate without touching the transport.
    let mut offline = FailingTransport;
    let reports =
        sync_installed_packages_for_faber(&home, &compat, &options, &mut offline, &|_, _| Ok(()))
            .expect("offline sync");
    assert_eq!(
        reports,
        vec![PackageSyncReport {
            package: "@acme/sample".to_owned(),
            status: PackageSyncStatus::UpToDate {
                version: "1.0.0".to_owned(),
            },
        }]
    );

    // Locked offline rebuild with NO library_home and NO network access.
    assert!(config.library_home.is_none());
    let locked_resolver = crate::package::library_resolver_for_package(&config, &consumer)
        .unwrap_or_else(|diags| panic!("locked resolver failed: {diags:#?}"));
    let locked_entry = locked_resolver
        .resolve("sample:sub/entry")
        .expect("locked aliased resolve")
        .expect("module");
    assert_eq!(locked_entry.package, "@acme/sample");
    assert_eq!(
        locked_entry.interface_path,
        summary.versioned_path.join("src/sub/entry.fab")
    );
    let (locked_pkg, locked_cache) =
        radix::program::analyze::analyze_package_retaining_library_cache(
            &config,
            &consumer,
            &crate::package::faber_analysis_seams(),
        )
        .unwrap_or_else(|diags| panic!("offline locked analysis failed: {diags:#?}"));
    radix::program::mir::prepare_external_mir_package(locked_pkg, &config, locked_cache)
        .unwrap_or_else(|diags| panic!("offline locked MIR lowering failed: {diags:#?}"));
}

#[cfg(unix)]
#[test]
fn identity_missing_or_mismatched_target_triple_reports_file_and_expected_target() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("faber-home");
    let compat = test_compat("1.35.0", 158);
    let spec = ScopedSpec::parse("@acme/sample@1.0.0").expect("spec");
    let options = InstallOptions {
        force: false,
        host_triple: Some("aarch64-apple-darwin"),
        base_url: None,
    };

    let archive = build_tar_gz(&[
        (
            "sample-v1.0.0/faber.toml",
            b"[package]\nname = \"sample\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"sample\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n",
        ),
        (
            "sample-v1.0.0/src/math.fab",
            b"+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn one() \xe2\x86\x92 signed { return 1 }\n",
        ),
    ]);
    let archive_sha = sha256_hex(&archive);
    let archive_name = "sample-v1.0.0-any.tar.gz";
    let sha_name = "sample-v1.0.0-any.tar.gz.sha256";
    let id_name = "sample-v1.0.0-any.identity.json";
    let catalog_base = "https://github.com/acme/releases/releases/download";
    let catalog_url = format!("{catalog_base}/catalog/sample.json");

    let catalog_json = serde_json::json!({
        "schemaVersion": 1,
        "package": "@acme/sample",
        "component": "sample",
        "role": "library",
        "provider": "sample",
        "releases": [{
            "version": "1.0.0",
            "tag": "sample-v1.0.0",
            "faber": ">=1.35.0, <2.0.0",
            "assets": {
                "any": {
                    "archive": archive_name,
                    "sha256": sha_name,
                    "identity": id_name,
                }
            }
        }]
    });

    // 1. Catalog install: missing target_triple names identity URL and expected `any`.
    {
        let mut transport = MemoryTransport::new();
        transport.insert_json(&catalog_url, &catalog_json);
        transport.insert_json(
            format!("{catalog_base}/sample-v1.0.0/{id_name}"),
            &serde_json::json!({
                "schemaVersion": 1,
                "package": "@acme/sample",
                "component": "sample",
                "version": "1.0.0",
                "role": "library",
                "provider": "sample",
                "faber": ">=1.35.0, <2.0.0",
                "commit": "deadbeef",
                "archive": archive_name,
                "archiveSha256": archive_sha,
            }),
        );
        let err = install_scoped(&home, &spec, &compat, &options, &mut transport, &|_, _| {
            Ok(())
        })
        .expect_err("missing target_triple must fail");
        assert!(err.contains(id_name), "{err}");
        assert!(err.contains("missing field `target_triple`"), "{err}");
        assert!(err.contains("`any`"), "{err}");
    }

    // 2. Catalog install: mismatched target_triple names identity file, actual, and expected `any`.
    {
        let mut transport = MemoryTransport::new();
        transport.insert_json(&catalog_url, &catalog_json);
        transport.insert_json(
            format!("{catalog_base}/sample-v1.0.0/{id_name}"),
            &serde_json::json!({
                "schemaVersion": 1,
                "package": "@acme/sample",
                "component": "sample",
                "version": "1.0.0",
                "role": "library",
                "provider": "sample",
                "faber": ">=1.35.0, <2.0.0",
                "commit": "deadbeef",
                "target_triple": "aarch64-apple-darwin",
                "archive": archive_name,
                "archiveSha256": archive_sha,
            }),
        );
        let err = install_scoped(&home, &spec, &compat, &options, &mut transport, &|_, _| {
            Ok(())
        })
        .expect_err("mismatched target_triple must fail");
        assert!(err.contains(id_name), "{err}");
        assert!(err.contains("aarch64-apple-darwin"), "{err}");
        assert!(err.contains("`any`"), "{err}");
    }

    // 3. GitHub Releases fallback: missing and mismatched target_triple name file and expected `any`.
    let repo_download_base = "https://github.com/acme/sample/releases/download";
    let releases_json = serde_json::json!([{
        "tag_name": "v1.0.0",
        "draft": false,
        "prerelease": false,
        "assets": [
            { "name": archive_name },
            { "name": sha_name },
            { "name": id_name }
        ]
    }]);
    for (extra_field, expected_fragment) in [
        (None, "missing field `target_triple`"),
        (Some("x86_64-unknown-linux-gnu"), "x86_64-unknown-linux-gnu"),
    ] {
        let mut transport = MemoryTransport::new();
        transport.insert_not_found(&catalog_url);
        transport.insert_json(
            "https://api.github.com/repos/acme/sample/releases?per_page=100&page=1",
            &releases_json,
        );
        let mut identity = serde_json::json!({
            "schemaVersion": 1,
            "package": "@acme/sample",
            "component": "sample",
            "version": "1.0.0",
            "role": "library",
            "provider": "sample",
            "faber": ">=1.35.0, <2.0.0",
            "commit": "deadbeef",
            "archive": archive_name,
            "archiveSha256": archive_sha,
        });
        if let Some(triple) = extra_field {
            identity["target_triple"] = serde_json::json!(triple);
        }
        transport.insert_json(format!("{repo_download_base}/v1.0.0/{id_name}"), &identity);
        let err = install_scoped(&home, &spec, &compat, &options, &mut transport, &|_, _| {
            Ok(())
        })
        .expect_err("invalid repo-release identity must fail");
        assert!(err.contains(id_name), "{err}");
        assert!(err.contains(expected_fragment), "{err}");
        assert!(err.contains("`any`"), "{err}");
    }
}
