//! Tests for the Rust updater: release selection, checksum verification, the
//! versioned install layout, and uninstall. Network paths are exercised through
//! the pure release parser and a local fixture mirror.

use super::update::*;
use faber_cli::package::release_registry::{
    FaberCompatibility, FetchError, LiveTransport, PackageSyncReport, PackageSyncStatus,
    RegistryTransport, ScopedSpec,
};
use handroll::sha256_hex;
use semver::Version;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn release_json(tag: &str, prerelease: bool, draft: bool) -> ReleaseJson {
    serde_json::from_value(serde_json::json!({
        "tag_name": tag,
        "prerelease": prerelease,
        "draft": draft,
        "html_url": format!("https://example.invalid/{tag}"),
    }))
    .expect("release fixture")
}

#[test]
fn release_selection_ignores_other_components_and_prereleases() {
    let releases = vec![
        release_json("radix-v0.81.0", false, false),
        release_json("faber-v1.9.0", false, false),
        release_json("faber-v1.14.0", false, false),
        release_json("faber-v1.15.0-canary.1", true, false),
        release_json("faber-v1.16.0-rc.1", false, false),
        release_json("faber-v1.20.0", false, true),
        release_json("faber-v2.0.0", true, false),
        release_json("cista-v0.9.0", false, false),
    ];

    let mut best = None;
    for release in &releases {
        consider_release(&mut best, release);
    }
    let best = best.expect("one stable faber release");
    assert_eq!(best.version, Version::parse("1.14.0").expect("semver"));
    assert_eq!(best.tag, "faber-v1.14.0");
    assert_eq!(best.url, "https://example.invalid/faber-v1.14.0");
}

#[test]
fn semver_order_is_numeric() {
    let older = Version::parse("1.9.0").expect("semver");
    let newer = Version::parse("1.14.0").expect("semver");
    assert!(older < newer, "1.9.0 must sort before 1.14.0");
}

fn write_release(mirror: &Path, version: &str, entries: &[(&str, &[u8])], corrupt_checksum: bool) {
    let dir = mirror.join(format!("faber-v{version}"));
    fs::create_dir_all(&dir).expect("mirror dir");
    let archive_name = format!("faber-v{version}-aarch64-apple-darwin.tar.gz");
    let archive_path = dir.join(&archive_name);

    let file = fs::File::create(&archive_path).expect("archive file");
    let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    let mut builder = tar::Builder::new(encoder);
    for (name, data) in entries {
        let mut header = tar::Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, name, *data)
            .expect("archive entry");
    }
    let encoder = builder.into_inner().expect("finish tar");
    encoder.finish().expect("finish gzip");

    let digest = sha256_hex(&fs::read(&archive_path).expect("read archive"));
    let digest = if corrupt_checksum {
        "0".repeat(64)
    } else {
        digest
    };
    let checksum_path = dir.join(format!("{archive_name}.sha256"));
    fs::write(checksum_path, format!("{digest}  {archive_name}\n")).expect("checksum");
}

#[test]
fn install_layout_places_a_versioned_binary_and_symlink() {
    let temp = tempfile::tempdir().expect("tmp");
    let mirror = temp.path().join("mirror");
    let bin_dir = temp.path().join("prefix").join("bin");
    write_release(&mirror, "1.0.0", &[("bin/faber", b"fake faber")], false);

    install_release(
        mirror.to_str().expect("mirror path"),
        &Version::parse("1.0.0").expect("semver"),
        "aarch64-apple-darwin",
        &bin_dir,
    )
    .expect("install");
    let versioned = bin_dir.join("faber-1.0.0");
    assert_eq!(
        fs::read(&versioned).expect("versioned binary"),
        b"fake faber"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&versioned)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o755);
    }

    point_symlink(&bin_dir, &Version::parse("1.0.0").expect("semver")).expect("symlink");
    assert_eq!(
        fs::read_link(bin_dir.join("faber")).expect("link"),
        PathBuf::from("faber-1.0.0")
    );
    assert_eq!(active_version(&bin_dir).as_deref(), Some("faber-1.0.0"));
    assert_eq!(
        installed_versions(&bin_dir),
        vec![Version::parse("1.0.0").expect("semver")]
    );
}

#[test]
fn checksum_mismatch_leaves_no_binary() {
    let temp = tempfile::tempdir().expect("tmp");
    let mirror = temp.path().join("mirror");
    let bin_dir = temp.path().join("prefix").join("bin");
    write_release(&mirror, "1.0.0", &[("bin/faber", b"tampered")], true);

    let error = install_release(
        mirror.to_str().expect("mirror path"),
        &Version::parse("1.0.0").expect("semver"),
        "aarch64-apple-darwin",
        &bin_dir,
    )
    .expect_err("checksum mismatch must fail");
    assert!(error.contains("checksum mismatch"), "{error}");
    assert!(!bin_dir.join("faber-1.0.0").exists());
    assert!(!bin_dir.join(".faber-1.0.0.tmp").exists());
}

#[test]
fn archive_without_bin_faber_is_rejected() {
    let temp = tempfile::tempdir().expect("tmp");
    let mirror = temp.path().join("mirror");
    let bin_dir = temp.path().join("prefix").join("bin");
    write_release(&mirror, "1.0.0", &[("README", b"not a binary")], false);

    let error = install_release(
        mirror.to_str().expect("mirror path"),
        &Version::parse("1.0.0").expect("semver"),
        "aarch64-apple-darwin",
        &bin_dir,
    )
    .expect_err("missing bin/faber must fail");
    assert!(error.contains("does not contain bin/faber"), "{error}");
    assert!(!bin_dir.join("faber-1.0.0").exists());
}

#[test]
fn resolve_bin_dir_requires_a_managed_install() {
    let temp = tempfile::tempdir().expect("tmp");
    let exe = temp.path().join("faber");
    fs::write(&exe, b"cargo-installed").expect("exe");
    let error = resolve_bin_dir(None, Some(&exe)).expect_err("unmanaged binary must be refused");
    assert!(error.contains("no managed faber install"), "{error}");
    assert!(error.contains("--prefix"), "{error}");
}

#[cfg(unix)]
#[test]
fn resolve_bin_dir_accepts_a_versioned_install() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path();
    fs::write(bin_dir.join("faber-1.0.0"), b"binary").expect("versioned");
    std::os::unix::fs::symlink("faber-1.0.0", bin_dir.join("faber")).expect("link");

    let resolved = resolve_bin_dir(None, Some(&bin_dir.join("faber-1.0.0"))).expect("managed");
    assert_eq!(resolved, bin_dir);
    let resolved = resolve_bin_dir(None, Some(&bin_dir.join("faber"))).expect("managed link");
    assert_eq!(resolved, bin_dir);
}

#[test]
fn resolve_bin_dir_accepts_an_explicit_prefix() {
    let temp = tempfile::tempdir().expect("tmp");
    let resolved = resolve_bin_dir(Some(temp.path()), None).expect("explicit prefix");
    assert_eq!(resolved, temp.path().join("bin"));
}

#[cfg(unix)]
#[test]
fn uninstall_one_version_keeps_the_other() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join("faber-1.0.0"), b"old").expect("1.0.0");
    fs::write(bin_dir.join("faber-1.1.0"), b"new").expect("1.1.0");
    std::os::unix::fs::symlink("faber-1.1.0", bin_dir.join("faber")).expect("link");

    run_uninstall(&UninstallArgs {
        version: Some("1.1.0".to_owned()),
        edge: false,
        danger_zone: false,
        all: false,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall one");

    assert!(bin_dir.join("faber-1.0.0").is_file());
    assert!(!bin_dir.join("faber-1.1.0").exists());
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
}

#[cfg(unix)]
#[test]
fn uninstall_all_removes_a_dangling_link_without_installed_versions() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    std::os::unix::fs::symlink("faber-1.0.0", bin_dir.join("faber")).expect("dangling link");

    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        danger_zone: false,
        all: true,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall all");

    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
}

#[cfg(unix)]
#[test]
fn uninstall_all_removes_every_version_and_link() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join("faber-1.0.0"), b"old").expect("1.0.0");
    fs::write(bin_dir.join("faber-1.1.0"), b"new").expect("1.1.0");
    std::os::unix::fs::symlink("faber-1.1.0", bin_dir.join("faber")).expect("link");

    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        danger_zone: false,
        all: true,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall all");

    assert_eq!(installed_versions(&bin_dir), [] as [Version; 0]);
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
}

#[cfg(unix)]
#[test]
fn point_symlink_creates_fsh_link_and_uninstall_all_removes_it() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join("faber-1.2.0"), b"binary").expect("1.2.0");

    point_symlink(&bin_dir, &Version::new(1, 2, 0)).expect("point symlink");
    assert_eq!(
        fs::read_link(bin_dir.join("faber")).expect("faber link"),
        std::path::Path::new("faber-1.2.0")
    );
    assert_eq!(
        fs::read_link(bin_dir.join("fsh")).expect("fsh link"),
        std::path::Path::new("faber")
    );

    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        danger_zone: false,
        all: true,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall all");
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
    assert!(fs::symlink_metadata(bin_dir.join("fsh")).is_err());
}

#[cfg(unix)]
#[test]
fn ensure_fsh_symlink_preserves_unrelated_regular_file() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join("fsh"), b"custom tool").expect("regular file");

    point_symlink(&bin_dir, &Version::new(1, 2, 0)).expect("point symlink");
    assert_eq!(
        fs::read(bin_dir.join("fsh")).expect("regular file intact"),
        b"custom tool"
    );
}

fn rolling_release_json(channel: RollingChannel, draft: bool, assets: &[&str]) -> EdgeReleaseJson {
    let asset_rows: Vec<_> = assets
        .iter()
        .map(|name| serde_json::json!({ "name": name }))
        .collect();
    let tag = channel.release_tag();
    serde_json::from_value(serde_json::json!({
        "tag_name": tag,
        "draft": draft,
        "html_url": format!("https://example.invalid/releases/tag/{tag}"),
        "assets": asset_rows,
    }))
    .expect("rolling release fixture")
}

fn edge_release_json(draft: bool, assets: &[&str]) -> EdgeReleaseJson {
    rolling_release_json(RollingChannel::Edge, draft, assets)
}

fn write_rolling_mirror(
    channel: RollingChannel,
    mirror: &Path,
    version: &str,
    triple: &str,
    binary: &[u8],
    commit: &str,
) -> EdgeRelease {
    let tag = channel.release_tag();
    let dir = mirror.join(tag);
    fs::create_dir_all(&dir).expect("rolling mirror dir");
    let archive_name = format!("faber-v{version}-{triple}.tar.gz");
    let checksum_name = format!("{archive_name}.sha256");
    let archive_path = dir.join(&archive_name);

    let file = fs::File::create(&archive_path).expect("rolling archive file");
    let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    let mut builder = tar::Builder::new(encoder);
    let mut header = tar::Header::new_gnu();
    header.set_size(binary.len() as u64);
    header.set_mode(0o755);
    header.set_cksum();
    builder
        .append_data(&mut header, "bin/faber", binary)
        .expect("rolling archive entry");
    let encoder = builder.into_inner().expect("finish rolling tar");
    encoder.finish().expect("finish rolling gzip");

    let archive_sha256 = sha256_hex(&fs::read(&archive_path).expect("read rolling archive"));
    let binary_sha256 = sha256_hex(binary);
    fs::write(
        dir.join(&checksum_name),
        format!("{archive_sha256}  {archive_name}\n"),
    )
    .expect("rolling checksum");

    EdgeRelease {
        channel,
        version: Version::parse(version).expect("semver"),
        tag: tag.to_owned(),
        url: format!("https://example.invalid/releases/tag/{tag}"),
        archive_name,
        checksum_name,
        commit: commit.to_owned(),
        built_at: Some("2026-12-02T04:02:44Z".to_owned()),
        archive_sha256,
        binary_sha256,
        schema_versions: BTreeMap::new(),
        protocol_version: None,
    }
}

fn write_edge_mirror(
    mirror: &Path,
    version: &str,
    triple: &str,
    binary: &[u8],
    commit: &str,
) -> EdgeRelease {
    write_rolling_mirror(
        RollingChannel::Edge,
        mirror,
        version,
        triple,
        binary,
        commit,
    )
}

#[test]
fn edge_asset_selection_picks_matching_triple_and_highest_version() {
    let release = edge_release_json(
        false,
        &[
            "edge-aarch64-apple-darwin.json",
            "edge-x86_64-unknown-linux-gnu.json",
            "faber-v1.27.0-aarch64-apple-darwin.tar.gz",
            "faber-v1.27.0-aarch64-apple-darwin.tar.gz.sha256",
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz",
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz.sha256",
            "faber-v1.28.0-aarch64-apple-darwin.identity.json",
            "faber-v1.27.0-x86_64-unknown-linux-gnu.tar.gz",
            "faber-v1.27.0-x86_64-unknown-linux-gnu.tar.gz.sha256",
            "faber-v1.27.0-x86_64-unknown-linux-gnu.identity.json",
        ],
    );

    let mac = select_edge_assets(&release, "aarch64-apple-darwin").expect("mac edge");
    assert_eq!(mac.version, Version::new(1, 28, 0));
    assert_eq!(
        mac.archive_name,
        "faber-v1.28.0-aarch64-apple-darwin.tar.gz"
    );
    assert_eq!(
        mac.checksum_name,
        "faber-v1.28.0-aarch64-apple-darwin.tar.gz.sha256"
    );
    assert_eq!(
        mac.identity_name,
        "faber-v1.28.0-aarch64-apple-darwin.identity.json"
    );
    assert_eq!(
        mac.metadata_name.as_deref(),
        Some("edge-aarch64-apple-darwin.json")
    );

    let linux = select_edge_assets(&release, "x86_64-unknown-linux-gnu").expect("linux edge");
    assert_eq!(linux.version, Version::new(1, 27, 0));
    assert_eq!(
        linux.identity_name,
        "faber-v1.27.0-x86_64-unknown-linux-gnu.identity.json"
    );
    assert_eq!(
        linux.metadata_name.as_deref(),
        Some("edge-x86_64-unknown-linux-gnu.json")
    );
}

#[test]
fn edge_asset_selection_refuses_draft_missing_triple_checksum_or_identity() {
    let draft = edge_release_json(
        true,
        &[
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz",
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz.sha256",
            "faber-v1.28.0-aarch64-apple-darwin.identity.json",
        ],
    );
    assert!(
        select_edge_assets(&draft, "aarch64-apple-darwin")
            .expect_err("draft must fail")
            .contains("draft")
    );

    let missing_triple = edge_release_json(
        false,
        &[
            "faber-v1.28.0-x86_64-unknown-linux-gnu.tar.gz",
            "faber-v1.28.0-x86_64-unknown-linux-gnu.tar.gz.sha256",
            "faber-v1.28.0-x86_64-unknown-linux-gnu.identity.json",
        ],
    );
    assert!(
        select_edge_assets(&missing_triple, "aarch64-apple-darwin")
            .expect_err("missing triple must fail")
            .contains("no edge archive")
    );

    let missing_checksum = edge_release_json(
        false,
        &[
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz",
            "faber-v1.28.0-aarch64-apple-darwin.identity.json",
        ],
    );
    assert!(
        select_edge_assets(&missing_checksum, "aarch64-apple-darwin")
            .expect_err("missing checksum must fail")
            .contains("missing checksum")
    );

    let missing_identity = edge_release_json(
        false,
        &[
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz",
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz.sha256",
        ],
    );
    assert!(
        select_edge_assets(&missing_identity, "aarch64-apple-darwin")
            .expect_err("missing identity must fail")
            .contains("missing identity")
    );
}

#[test]
fn build_edge_release_validates_provenance_and_rotation_mismatches() {
    let release = edge_release_json(
        false,
        &[
            "edge-aarch64-apple-darwin.json",
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz",
            "faber-v1.28.0-aarch64-apple-darwin.tar.gz.sha256",
            "faber-v1.28.0-aarch64-apple-darwin.identity.json",
        ],
    );
    let selection = select_edge_assets(&release, "aarch64-apple-darwin").expect("selection");
    let commit = "d4ea34699348cc5e398cb3963507622eac34cbbb";
    let archive_digest = "a".repeat(64);
    let binary_digest = "B".repeat(64);

    let ok = build_edge_release(
        selection.clone(),
        Some(EdgeMetadataJson {
            sha: commit.to_owned(),
            built_at: "2026-12-02T04:02:44Z".to_owned(),
        }),
        IdentityJson {
            archive: "faber-v1.28.0-aarch64-apple-darwin.tar.gz".to_owned(),
            archive_sha256: archive_digest.clone(),
            binary_sha256: binary_digest.clone(),
            source_commit: commit.to_owned(),
            schema_versions: BTreeMap::new(),
            protocol_version: None,
        },
    )
    .expect("matching provenance");
    assert_eq!(ok.commit, commit);
    assert_eq!(ok.built_at.as_deref(), Some("2026-12-02T04:02:44Z"));
    assert_eq!(ok.archive_sha256, archive_digest);
    assert_eq!(ok.binary_sha256, "b".repeat(64));

    let rotated_commit = build_edge_release(
        selection.clone(),
        Some(EdgeMetadataJson {
            sha: "1111111111111111111111111111111111111111".to_owned(),
            built_at: String::new(),
        }),
        IdentityJson {
            archive: "faber-v1.28.0-aarch64-apple-darwin.tar.gz".to_owned(),
            archive_sha256: archive_digest.clone(),
            binary_sha256: binary_digest.clone(),
            source_commit: commit.to_owned(),
            schema_versions: BTreeMap::new(),
            protocol_version: None,
        },
    )
    .expect_err("disagreeing commits must fail");
    assert!(rotated_commit.contains("rotated"), "{rotated_commit}");

    let rotated_archive = build_edge_release(
        selection.clone(),
        None,
        IdentityJson {
            archive: "faber-v1.27.0-aarch64-apple-darwin.tar.gz".to_owned(),
            archive_sha256: archive_digest.clone(),
            binary_sha256: binary_digest.clone(),
            source_commit: commit.to_owned(),
            schema_versions: BTreeMap::new(),
            protocol_version: None,
        },
    )
    .expect_err("disagreeing archive name must fail");
    assert!(rotated_archive.contains("rotated"), "{rotated_archive}");

    let missing_archive_digest = build_edge_release(
        selection.clone(),
        None,
        IdentityJson {
            archive: "faber-v1.28.0-aarch64-apple-darwin.tar.gz".to_owned(),
            archive_sha256: String::new(),
            binary_sha256: binary_digest.clone(),
            source_commit: commit.to_owned(),
            schema_versions: BTreeMap::new(),
            protocol_version: None,
        },
    )
    .expect_err("missing archiveSha256 must fail");
    assert!(
        missing_archive_digest.contains("archiveSha256"),
        "{missing_archive_digest}"
    );

    let missing_binary_digest = build_edge_release(
        selection.clone(),
        None,
        IdentityJson {
            archive: "faber-v1.28.0-aarch64-apple-darwin.tar.gz".to_owned(),
            archive_sha256: archive_digest.clone(),
            binary_sha256: String::new(),
            source_commit: commit.to_owned(),
            schema_versions: BTreeMap::new(),
            protocol_version: None,
        },
    )
    .expect_err("missing binarySha256 must fail");
    assert!(
        missing_binary_digest.contains("binarySha256"),
        "{missing_binary_digest}"
    );

    let missing_commit = build_edge_release(
        selection,
        None,
        IdentityJson {
            archive: "faber-v1.28.0-aarch64-apple-darwin.tar.gz".to_owned(),
            archive_sha256: archive_digest,
            binary_sha256: binary_digest,
            source_commit: String::new(),
            schema_versions: BTreeMap::new(),
            protocol_version: None,
        },
    )
    .expect_err("missing sourceCommit must fail");
    assert!(missing_commit.contains("sourceCommit"), "{missing_commit}");
}

#[test]
fn edge_update_status_compares_embedded_commit_against_remote() {
    let sha_a = "d4ea34699348cc5e398cb3963507622eac34cbbb";
    let sha_b = "7f3819d00773a1135ea09df7cc7193fbfb3975a8";

    assert_eq!(
        edge_update_status(Some(sha_a), sha_a).expect("matching"),
        EdgeCheckStatus::UpToDate
    );
    assert_eq!(
        edge_update_status(Some(sha_b), sha_a).expect("different"),
        EdgeCheckStatus::UpdateAvailable
    );
    assert_eq!(
        edge_update_status(None, sha_a).expect("unknown local"),
        EdgeCheckStatus::UpdateAvailable
    );
    assert!(edge_update_status(Some(sha_a), "").is_err());
}

#[test]
fn edge_binary_file_name_and_parser_validate_twelve_char_lowercase_hex() {
    let sha = "A1B2C3D4E5F600112233445566778899aabbccddeeff00112233445566778899";
    let name = edge_binary_file_name(sha);
    assert_eq!(name, "faber-edge-a1b2c3d4e5f6");
    assert_eq!(parse_edge_cached_hash(&name), Some("a1b2c3d4e5f6"));
    assert_eq!(
        InstalledTarget::from_file_name(&name),
        Some(InstalledTarget::RollingBuild(
            RollingChannel::Edge,
            "a1b2c3d4e5f6".to_owned()
        ))
    );

    assert_eq!(parse_edge_cached_hash("faber-edge"), None);
    assert_eq!(parse_edge_cached_hash("faber-edge-a1b2c3d4e5f"), None);
    assert_eq!(parse_edge_cached_hash("faber-edge-a1b2c3d4e5f60"), None);
    assert_eq!(parse_edge_cached_hash("faber-edge-A1B2C3D4E5F6"), None);
    assert_eq!(parse_edge_cached_hash("faber-edge-nothex123456"), None);
    assert_eq!(parse_edge_cached_hash("faber-1.37.0"), None);
}

#[cfg(unix)]
#[test]
fn install_edge_release_caches_hashed_binaries_and_updates_symlink() {
    let temp = tempfile::tempdir().expect("tmp");
    let mirror = temp.path().join("mirror");
    let bin_dir = temp.path().join("prefix").join("bin");
    let mirror_str = mirror.to_str().expect("mirror path");

    let edge_v1 = write_edge_mirror(
        &mirror,
        "1.28.0",
        "aarch64-apple-darwin",
        b"edge binary one",
        "1111111111111111111111111111111111111111",
    );
    let v1_name = edge_binary_file_name(&edge_v1.binary_sha256);
    let v1_hash = parse_edge_cached_hash(&v1_name)
        .expect("v1 hash")
        .to_owned();

    let first = install_edge_release(mirror_str, &edge_v1, &bin_dir).expect("first edge install");
    assert_eq!(first, EdgeInstallOutcome::Installed);
    let edge_link = bin_dir.join(EDGE_BINARY_NAME);
    assert_eq!(
        fs::read_link(&edge_link).expect("edge symlink"),
        PathBuf::from(&v1_name)
    );
    assert_eq!(
        fs::read(bin_dir.join(&v1_name)).expect("cached v1 binary"),
        b"edge binary one"
    );
    assert_eq!(
        fs::read(&edge_link).expect("edge binary via symlink"),
        b"edge binary one"
    );

    // Delete the mirror archive to prove an up-to-date symlinked binary skips re-downloading.
    fs::remove_file(mirror.join("faber-edge").join(&edge_v1.archive_name)).expect("remove archive");
    let second = install_edge_release(mirror_str, &edge_v1, &bin_dir).expect("skip unchanged");
    assert_eq!(second, EdgeInstallOutcome::AlreadyUpToDate);

    // Publish a newer edge build and confirm it keeps v1 cached and repoints faber-edge to v2.
    let edge_v2 = write_edge_mirror(
        &mirror,
        "1.28.0",
        "aarch64-apple-darwin",
        b"edge binary two",
        "2222222222222222222222222222222222222222",
    );
    let v2_name = edge_binary_file_name(&edge_v2.binary_sha256);
    let v2_hash = parse_edge_cached_hash(&v2_name)
        .expect("v2 hash")
        .to_owned();
    assert_ne!(v1_name, v2_name);

    let third = install_edge_release(mirror_str, &edge_v2, &bin_dir).expect("install v2 edge");
    assert_eq!(third, EdgeInstallOutcome::Installed);
    assert_eq!(
        fs::read_link(&edge_link).expect("edge symlink updated"),
        PathBuf::from(&v2_name)
    );
    assert_eq!(
        fs::read(&edge_link).expect("updated edge binary"),
        b"edge binary two"
    );
    assert_eq!(
        fs::read(bin_dir.join(&v1_name)).expect("previous edge binary preserved"),
        b"edge binary one"
    );

    // Simulate a user flipping the faber-edge symlink back to v1 for local rollback.
    point_edge_symlink(&bin_dir, &v1_name).expect("rollback edge symlink");
    assert_eq!(
        fs::read(&edge_link).expect("rolled back edge binary"),
        b"edge binary one"
    );

    // Re-running update --edge when v2 is already cached reuses v2 locally without re-downloading.
    fs::remove_file(mirror.join("faber-edge").join(&edge_v2.archive_name))
        .expect("remove v2 archive");
    let switched = install_edge_release(mirror_str, &edge_v2, &bin_dir).expect("switch to cached");
    assert_eq!(switched, EdgeInstallOutcome::SwitchedLocal);
    assert_eq!(
        fs::read_link(&edge_link).expect("edge symlink back to v2"),
        PathBuf::from(&v2_name)
    );

    point_symlink_name(&bin_dir, EDGE_BINARY_NAME).expect("point edge link");
    assert_eq!(active_version(&bin_dir).as_deref(), Some(EDGE_BINARY_NAME));
    assert_eq!(
        active_edge_target(&bin_dir).as_deref(),
        Some(v2_name.as_str())
    );
    assert_eq!(
        fs::read_link(bin_dir.join("fsh")).expect("fsh link"),
        PathBuf::from("faber")
    );

    fs::write(bin_dir.join("faber-1.28.0"), b"stable").expect("stable binary");
    let mut expected_hashes = vec![v1_hash, v2_hash];
    expected_hashes.sort();
    assert_eq!(
        installed_targets(&bin_dir),
        vec![
            InstalledTarget::Rolling(RollingChannel::Edge),
            InstalledTarget::RollingBuild(RollingChannel::Edge, expected_hashes[0].clone()),
            InstalledTarget::RollingBuild(RollingChannel::Edge, expected_hashes[1].clone()),
            InstalledTarget::Release(Version::new(1, 28, 0)),
        ]
    );
    assert_eq!(
        format_versions_lines(&bin_dir),
        vec![
            format!("* edge -> {v2_name}"),
            format!("  {v1_name}"),
            "  1.28.0".to_owned(),
        ]
    );

    // After rolling back faber-edge to v1, faber versions reflects the flipped target.
    point_edge_symlink(&bin_dir, &v1_name).expect("flip back to v1");
    assert_eq!(
        format_versions_lines(&bin_dir),
        vec![
            format!("* edge -> {v1_name}"),
            format!("  {v2_name}"),
            "  1.28.0".to_owned(),
        ]
    );
}

#[cfg(unix)]
#[test]
fn install_edge_release_migrates_legacy_regular_edge_file() {
    let temp = tempfile::tempdir().expect("tmp");
    let mirror = temp.path().join("mirror");
    let bin_dir = temp.path().join("prefix").join("bin");
    let mirror_str = mirror.to_str().expect("mirror path");
    fs::create_dir_all(&bin_dir).expect("bin dir");

    // Case 1: Legacy regular file differs from new remote edge -> preserved under its own hash.
    let legacy_bytes = b"legacy edge binary";
    let legacy_name = edge_binary_file_name(&sha256_hex(legacy_bytes));
    let edge_link = bin_dir.join(EDGE_BINARY_NAME);
    fs::write(&edge_link, legacy_bytes).expect("legacy edge file");

    let edge_new = write_edge_mirror(
        &mirror,
        "1.29.0",
        "aarch64-apple-darwin",
        b"new edge binary",
        "4444444444444444444444444444444444444444",
    );
    let new_name = edge_binary_file_name(&edge_new.binary_sha256);
    let outcome = install_edge_release(mirror_str, &edge_new, &bin_dir).expect("migrate + install");
    assert_eq!(outcome, EdgeInstallOutcome::Installed);
    assert_eq!(
        fs::read_link(&edge_link).expect("edge link after migration"),
        PathBuf::from(&new_name)
    );
    assert_eq!(
        fs::read(bin_dir.join(&legacy_name)).expect("legacy edge preserved"),
        legacy_bytes
    );
    assert_eq!(
        fs::read(bin_dir.join(&new_name)).expect("new edge installed"),
        b"new edge binary"
    );

    // Case 2: Legacy regular file already matches remote -> migrated without downloading.
    let bin_dir_same = temp.path().join("prefix-same").join("bin");
    fs::create_dir_all(&bin_dir_same).expect("bin dir same");
    fs::write(bin_dir_same.join(EDGE_BINARY_NAME), b"new edge binary").expect("same legacy");
    fs::remove_file(mirror.join("faber-edge").join(&edge_new.archive_name))
        .expect("remove archive to prove offline migration");
    let migrated =
        install_edge_release(mirror_str, &edge_new, &bin_dir_same).expect("offline migration");
    assert_eq!(migrated, EdgeInstallOutcome::AlreadyUpToDate);
    assert_eq!(
        fs::read_link(bin_dir_same.join(EDGE_BINARY_NAME)).expect("migrated symlink"),
        PathBuf::from(&new_name)
    );
    assert_eq!(
        fs::read(bin_dir_same.join(&new_name)).expect("migrated cached binary"),
        b"new edge binary"
    );
}

#[cfg(unix)]
#[test]
fn versions_formatting_handles_legacy_edge_and_direct_cached_link() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join("faber-1.28.0"), b"stable").expect("stable");

    // Legacy regular file faber-edge renders as plain `edge`.
    fs::write(bin_dir.join(EDGE_BINARY_NAME), b"legacy").expect("legacy edge");
    std::os::unix::fs::symlink(EDGE_BINARY_NAME, bin_dir.join("faber")).expect("faber link");
    assert_eq!(
        format_versions_lines(&bin_dir),
        vec!["* edge".to_owned(), "  1.28.0".to_owned()]
    );

    // Symlinked faber-edge with faber pointing directly to an older cached build.
    fs::remove_file(bin_dir.join(EDGE_BINARY_NAME)).expect("remove legacy");
    let cached_a = "faber-edge-aaaaaaaaaaaa";
    let cached_b = "faber-edge-bbbbbbbbbbbb";
    fs::write(bin_dir.join(cached_a), b"a").expect("a");
    fs::write(bin_dir.join(cached_b), b"b").expect("b");
    std::os::unix::fs::symlink(cached_b, bin_dir.join(EDGE_BINARY_NAME)).expect("edge link");
    point_symlink_name(&bin_dir, cached_a).expect("point faber directly at cached_a");
    assert_eq!(
        format_versions_lines(&bin_dir),
        vec![
            format!("  edge -> {cached_b}"),
            format!("* {cached_a}"),
            "  1.28.0".to_owned(),
        ]
    );
}

#[test]
fn install_edge_release_rejects_rotation_and_binary_digest_mismatch() {
    let temp = tempfile::tempdir().expect("tmp");
    let mirror = temp.path().join("mirror");
    let bin_dir = temp.path().join("prefix").join("bin");
    let mirror_str = mirror.to_str().expect("mirror path");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join(EDGE_BINARY_NAME), b"previous edge").expect("previous edge");

    let mut rotated = write_edge_mirror(
        &mirror,
        "1.28.0",
        "aarch64-apple-darwin",
        b"new edge",
        "3333333333333333333333333333333333333333",
    );
    rotated.archive_sha256 = "0".repeat(64);
    let err = install_edge_release(mirror_str, &rotated, &bin_dir)
        .expect_err("archive rotation must fail");
    assert!(err.contains("rotated"), "{err}");
    assert_eq!(
        fs::read(bin_dir.join(EDGE_BINARY_NAME)).expect("previous preserved"),
        b"previous edge"
    );

    let mut bad_binary = write_edge_mirror(
        &mirror,
        "1.28.0",
        "aarch64-apple-darwin",
        b"new edge",
        "3333333333333333333333333333333333333333",
    );
    bad_binary.binary_sha256 = "f".repeat(64);
    let err = install_edge_release(mirror_str, &bad_binary, &bin_dir)
        .expect_err("binary digest mismatch must fail");
    assert!(err.contains("binary digest mismatch"), "{err}");
    assert_eq!(
        fs::read(bin_dir.join(EDGE_BINARY_NAME)).expect("previous preserved"),
        b"previous edge"
    );
    let bad_cached_name = edge_binary_file_name(&bad_binary.binary_sha256);
    assert!(!bin_dir.join(format!(".{bad_cached_name}.tmp")).exists());
    assert!(!bin_dir.join(&bad_cached_name).exists());
}

#[cfg(unix)]
#[test]
fn uninstall_supports_edge_flag_active_edge_and_all() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join("faber-1.28.0"), b"stable").expect("stable");
    fs::write(bin_dir.join("faber-edge-custom"), b"user file").expect("unrelated file");
    let cached_a = "faber-edge-aaaaaaaaaaaa";
    let cached_b = "faber-edge-bbbbbbbbbbbb";
    fs::write(bin_dir.join(cached_a), b"edge a").expect("edge a");
    fs::write(bin_dir.join(cached_b), b"edge b").expect("edge b");
    std::os::unix::fs::symlink(cached_b, bin_dir.join(EDGE_BINARY_NAME)).expect("edge link");
    std::os::unix::fs::symlink(EDGE_BINARY_NAME, bin_dir.join("faber")).expect("link");

    // Default uninstall with active edge removes faber-edge, all cached edge builds, and faber.
    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        danger_zone: false,
        all: false,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall active edge");
    assert!(fs::symlink_metadata(bin_dir.join(EDGE_BINARY_NAME)).is_err());
    assert!(!bin_dir.join(cached_a).exists());
    assert!(!bin_dir.join(cached_b).exists());
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
    assert!(bin_dir.join("faber-1.28.0").is_file());
    assert!(bin_dir.join("faber-edge-custom").is_file());

    // Explicit --edge removes faber-edge and cached edge builds while keeping active stable link.
    fs::write(bin_dir.join(cached_a), b"edge a again").expect("edge a again");
    fs::write(bin_dir.join(cached_b), b"edge b again").expect("edge b again");
    std::os::unix::fs::symlink(cached_b, bin_dir.join(EDGE_BINARY_NAME)).expect("edge link again");
    std::os::unix::fs::symlink("faber-1.28.0", bin_dir.join("faber")).expect("stable link");
    run_uninstall(&UninstallArgs {
        version: None,
        edge: true,
        danger_zone: false,
        all: false,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall --edge");
    assert!(fs::symlink_metadata(bin_dir.join(EDGE_BINARY_NAME)).is_err());
    assert!(!bin_dir.join(cached_a).exists());
    assert!(!bin_dir.join(cached_b).exists());
    assert_eq!(active_version(&bin_dir).as_deref(), Some("faber-1.28.0"));
    assert!(bin_dir.join("faber-edge-custom").is_file());

    // --all removes cached edge builds, a dangling faber-edge symlink, semver binaries, and links.
    fs::write(bin_dir.join(cached_a), b"edge a third").expect("edge a third");
    std::os::unix::fs::symlink(cached_b, bin_dir.join(EDGE_BINARY_NAME)).expect("dangling edge");
    std::os::unix::fs::symlink("faber", bin_dir.join("fsh")).expect("fsh link");
    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        danger_zone: false,
        all: true,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall --all");
    assert_eq!(installed_targets(&bin_dir), Vec::<InstalledTarget>::new());
    assert!(fs::symlink_metadata(bin_dir.join(EDGE_BINARY_NAME)).is_err());
    assert!(!bin_dir.join(cached_a).exists());
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
    assert!(fs::symlink_metadata(bin_dir.join("fsh")).is_err());
    assert!(bin_dir.join("faber-edge-custom").is_file());
}

#[test]
fn cli_parses_update_and_uninstall_edge_flags_and_rejects_conflicts() {
    use crate::cli::{Cli, Command};
    use clap::Parser;

    let parsed = Cli::try_parse_from(["faber", "update", "--edge"]).expect("update --edge");
    assert!(matches!(
        parsed.command,
        Some(Command::Update(UpdateArgs {
            check: false,
            edge: true,
            danger_zone: false,
            version: None,
            ..
        }))
    ));

    let parsed =
        Cli::try_parse_from(["faber", "update", "--danger-zone"]).expect("update --danger-zone");
    assert!(matches!(
        parsed.command,
        Some(Command::Update(UpdateArgs {
            check: false,
            edge: false,
            danger_zone: true,
            version: None,
            ..
        }))
    ));

    let parsed = Cli::try_parse_from(["faber", "update", "--edge", "--check"])
        .expect("update --edge --check");
    assert!(matches!(
        parsed.command,
        Some(Command::Update(UpdateArgs {
            check: true,
            edge: true,
            danger_zone: false,
            version: None,
            ..
        }))
    ));

    let parsed = Cli::try_parse_from(["faber", "update", "--danger-zone", "--check"])
        .expect("update --danger-zone --check");
    assert!(matches!(
        parsed.command,
        Some(Command::Update(UpdateArgs {
            check: true,
            edge: false,
            danger_zone: true,
            version: None,
            ..
        }))
    ));

    assert!(
        Cli::try_parse_from(["faber", "update", "--edge", "--version", "1.28.0"]).is_err(),
        "--edge must conflict with --version"
    );
    assert!(
        Cli::try_parse_from(["faber", "update", "--danger-zone", "--version", "1.28.0"]).is_err(),
        "--danger-zone must conflict with --version"
    );
    assert!(
        Cli::try_parse_from(["faber", "update", "--edge", "--danger-zone"]).is_err(),
        "--edge must conflict with --danger-zone"
    );

    let parsed = Cli::try_parse_from(["faber", "uninstall", "--edge"]).expect("uninstall --edge");
    assert!(matches!(
        parsed.command,
        Some(Command::Uninstall(UninstallArgs {
            version: None,
            edge: true,
            danger_zone: false,
            all: false,
            ..
        }))
    ));
    let parsed = Cli::try_parse_from(["faber", "uninstall", "--danger-zone"])
        .expect("uninstall --danger-zone");
    assert!(matches!(
        parsed.command,
        Some(Command::Uninstall(UninstallArgs {
            version: None,
            edge: false,
            danger_zone: true,
            all: false,
            ..
        }))
    ));
    assert!(
        Cli::try_parse_from(["faber", "uninstall", "--edge", "--all"]).is_err(),
        "uninstall --edge must conflict with --all"
    );
    assert!(
        Cli::try_parse_from(["faber", "uninstall", "--danger-zone", "--all"]).is_err(),
        "uninstall --danger-zone must conflict with --all"
    );
    assert!(
        Cli::try_parse_from(["faber", "uninstall", "--edge", "--version", "1.28.0"]).is_err(),
        "uninstall --edge must conflict with --version"
    );
    assert!(
        Cli::try_parse_from(["faber", "uninstall", "--danger-zone", "--version", "1.28.0"])
            .is_err(),
        "uninstall --danger-zone must conflict with --version"
    );
    assert!(
        Cli::try_parse_from(["faber", "uninstall", "--edge", "--danger-zone"]).is_err(),
        "uninstall --edge must conflict with --danger-zone"
    );
}

#[test]
fn danger_zone_asset_selection_and_rotation_errors_reference_danger_zone() {
    let release = rolling_release_json(
        RollingChannel::DangerZone,
        false,
        &[
            "danger-zone-aarch64-apple-darwin.json",
            "faber-v1.39.0-aarch64-apple-darwin.tar.gz",
            "faber-v1.39.0-aarch64-apple-darwin.tar.gz.sha256",
            "faber-v1.39.0-aarch64-apple-darwin.identity.json",
        ],
    );
    let selection =
        select_rolling_assets(RollingChannel::DangerZone, &release, "aarch64-apple-darwin")
            .expect("danger-zone selection");
    assert_eq!(selection.channel, RollingChannel::DangerZone);
    assert_eq!(selection.tag, "faber-danger-zone");
    assert_eq!(
        selection.metadata_name.as_deref(),
        Some("danger-zone-aarch64-apple-darwin.json")
    );

    let sha_a = "a".repeat(40);
    let sha_b = "b".repeat(40);
    let metadata = EdgeMetadataJson {
        sha: sha_a,
        built_at: "2026-12-16T12:00:00Z".to_owned(),
    };
    let identity = IdentityJson {
        archive: selection.archive_name.clone(),
        archive_sha256: "1".repeat(64),
        binary_sha256: "2".repeat(64),
        source_commit: sha_b,
        schema_versions: BTreeMap::new(),
        protocol_version: None,
    };
    let err = build_edge_release(selection, Some(metadata), identity)
        .expect_err("danger-zone rotation must fail");
    assert!(err.contains("faber-danger-zone"), "{err}");
    assert!(err.contains("retry faber update --danger-zone"), "{err}");
}

#[cfg(unix)]
#[test]
fn danger_zone_install_versions_and_uninstall_coexist_with_edge() {
    let temp = tempfile::tempdir().expect("tmp");
    let mirror = temp.path().join("mirror");
    let prefix = temp.path().join("prefix");
    let bin_dir = prefix.join("bin");
    let mirror_str = mirror.to_str().expect("mirror path");

    let edge = write_rolling_mirror(
        RollingChannel::Edge,
        &mirror,
        "1.39.0",
        "aarch64-apple-darwin",
        b"verified edge binary",
        "1111111111111111111111111111111111111111",
    );
    let danger = write_rolling_mirror(
        RollingChannel::DangerZone,
        &mirror,
        "1.39.0",
        "aarch64-apple-darwin",
        b"raw hourly danger-zone binary",
        "2222222222222222222222222222222222222222",
    );

    let edge_tc =
        faber_cli::package::toolchain::ToolchainId::from_rolling_sha("edge", &edge.binary_sha256)
            .expect("edge tc id");
    let danger_tc = faber_cli::package::toolchain::ToolchainId::from_rolling_sha(
        "danger-zone",
        &danger.binary_sha256,
    )
    .expect("danger-zone tc id");
    assert!(danger_tc.dir_name().starts_with("danger-zone-"));

    let edge_args = UpdateArgs {
        check: false,
        edge: true,
        danger_zone: false,
        version: None,
        base_url: Some(mirror_str.to_owned()),
        prefix: Some(prefix.clone()),
        with_emitters: None,
        no_emitters: true,
    };
    let mut transport = LiveTransport::new();
    run_update_edge_with(
        &edge_args,
        &edge,
        Some("aarch64-apple-darwin"),
        &mut transport,
    )
    .expect("update --edge");

    let danger_args = UpdateArgs {
        check: false,
        edge: false,
        danger_zone: true,
        version: None,
        base_url: Some(mirror_str.to_owned()),
        prefix: Some(prefix.clone()),
        with_emitters: None,
        no_emitters: true,
    };
    run_update_edge_with(
        &danger_args,
        &danger,
        Some("aarch64-apple-darwin"),
        &mut transport,
    )
    .expect("update --danger-zone");
    assert_eq!(
        fs::read_link(prefix.join("current")).expect("current danger-zone link"),
        PathBuf::from(format!("toolchains/{}", danger_tc.dir_name()))
    );
    assert_eq!(
        fs::read_link(bin_dir.join("faber")).expect("faber link"),
        PathBuf::from("../current/bin/faber") // radix-self-contained: allow(relative symlink inside installed PREFIX)
    );
    assert_eq!(
        fs::read_link(bin_dir.join(DANGER_ZONE_BINARY_NAME)).expect("danger-zone target link"),
        PathBuf::from(format!("../toolchains/{}/bin/faber", danger_tc.dir_name())) // radix-self-contained: allow(relative symlink inside installed PREFIX)
    );
    assert_eq!(
        fs::read_link(bin_dir.join(EDGE_BINARY_NAME)).expect("edge target link"),
        PathBuf::from(format!("../toolchains/{}/bin/faber", edge_tc.dir_name())) // radix-self-contained: allow(relative symlink inside installed PREFIX)
    );
    fs::write(bin_dir.join("faber-1.38.0"), b"stable").expect("stable");

    assert_eq!(
        format_versions_lines(&bin_dir),
        vec![
            format!("  edge -> {}", edge_tc.dir_name()),
            format!("* danger-zone -> {}", danger_tc.dir_name()),
            "  1.38.0".to_owned(),
        ]
    );

    // Explicit --danger-zone removes only danger-zone slot, toolchain dir, and active `current`
    // link, leaving edge and stable untouched.
    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        danger_zone: true,
        all: false,
        prefix: Some(prefix.clone()),
    })
    .expect("uninstall --danger-zone");
    assert!(fs::symlink_metadata(bin_dir.join(DANGER_ZONE_BINARY_NAME)).is_err());
    assert!(
        !prefix
            .join("toolchains")
            .join(danger_tc.dir_name())
            .exists()
    );
    assert!(fs::symlink_metadata(prefix.join("current")).is_err());
    assert!(bin_dir.join(EDGE_BINARY_NAME).is_file());
    assert!(prefix.join("toolchains").join(edge_tc.dir_name()).is_dir());
    assert!(bin_dir.join("faber-1.38.0").is_file());

    // --all removes both edge and a dangling danger-zone symlink along with semver releases.
    std::os::unix::fs::symlink(
        format!("../toolchains/{}/bin/faber", danger_tc.dir_name()), // radix-self-contained: allow(relative symlink inside installed PREFIX)
        bin_dir.join(DANGER_ZONE_BINARY_NAME),
    )
    .expect("dangling danger-zone");
    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        danger_zone: false,
        all: true,
        prefix: Some(prefix.clone()),
    })
    .expect("uninstall --all");
    assert!(faber_cli::package::toolchain::installed_toolchains(&prefix).is_empty());
    assert_eq!(installed_targets(&bin_dir), Vec::<InstalledTarget>::new());
    assert!(fs::symlink_metadata(bin_dir.join(DANGER_ZONE_BINARY_NAME)).is_err());
    assert!(fs::symlink_metadata(bin_dir.join(EDGE_BINARY_NAME)).is_err());
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
}

#[test]
fn cli_parses_with_emitters_and_no_emitters_and_rejects_conflicts() {
    use crate::cli::{Cli, Command};
    use clap::Parser;

    let parsed = Cli::try_parse_from(["faber", "update", "--with-emitters", "rust,ts"])
        .expect("update --with-emitters");
    assert!(matches!(
        parsed.command,
        Some(Command::Update(UpdateArgs {
            with_emitters: Some(ref raw),
            no_emitters: false,
            ..
        })) if raw == "rust,ts"
    ));

    let parsed =
        Cli::try_parse_from(["faber", "update", "--no-emitters"]).expect("update --no-emitters");
    assert!(matches!(
        parsed.command,
        Some(Command::Update(UpdateArgs {
            with_emitters: None,
            no_emitters: true,
            ..
        }))
    ));

    assert!(
        Cli::try_parse_from([
            "faber",
            "update",
            "--with-emitters",
            "rust",
            "--no-emitters"
        ])
        .is_err(),
        "--with-emitters must conflict with --no-emitters"
    );
    assert!(
        Cli::try_parse_from(["faber", "update", "--with-emitters", "rust", "--check"]).is_err(),
        "--with-emitters must conflict with --check"
    );
}

#[test]
fn parse_with_emitters_normalizes_short_scoped_all_and_rejects_invalid() {
    assert_eq!(parse_with_emitters("all").expect("all"), WithEmitters::All);
    assert_eq!(
        parse_with_emitters("rust, faber-emit-ts, @acme/faber-emit-zig, rust").expect("mixed list"),
        WithEmitters::List(vec![
            ScopedSpec::parse("@faberlang/faber-emit-rust").expect("rust"),
            ScopedSpec::parse("@faberlang/faber-emit-ts").expect("ts"),
            ScopedSpec::parse("@acme/faber-emit-zig").expect("zig"),
        ])
    );

    for bad in ["", "   ", "rust,", ",rust", "all,rust", "../evil", "@bad"] {
        assert!(
            parse_with_emitters(bad).is_err(),
            "expected `{bad}` to be rejected"
        );
    }
}

#[cfg(unix)]
mod phase3_sync_tests {
    use super::*;
    use faber_cli::package::release_registry::InstallOptions;
    use std::collections::BTreeSet;

    const TEST_TRIPLE: &str = "aarch64-apple-darwin";

    struct CountingTransport {
        inner: LiveTransport,
        fetches: Vec<String>,
    }

    impl CountingTransport {
        fn new() -> Self {
            Self {
                inner: LiveTransport::new(),
                fetches: Vec::new(),
            }
        }
    }

    impl RegistryTransport for CountingTransport {
        fn fetch_bytes(&mut self, url: &str) -> Result<Vec<u8>, FetchError> {
            self.fetches.push(url.to_owned());
            self.inner.fetch_bytes(url)
        }
    }

    struct OfflineTransport {
        fetches: Vec<String>,
    }

    impl OfflineTransport {
        fn new() -> Self {
            Self {
                fetches: Vec::new(),
            }
        }
    }

    impl RegistryTransport for OfflineTransport {
        fn fetch_bytes(&mut self, url: &str) -> Result<Vec<u8>, FetchError> {
            self.fetches.push(url.to_owned());
            Err(FetchError::Failed(format!("offline: {url}")))
        }
    }

    fn fake_faber_script(version: &str, hir_schema: u32) -> Vec<u8> {
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"targets\" ] && [ \"$2\" = \"--json\" ]; then\n  printf '{{\"schema_version\":1,\"faber_version\":\"{version}\",\"protocol_version\":1,\"schema_versions\":{{\"hir\":{hir_schema},\"mir\":2,\"package_mir\":4,\"kir\":1}},\"targets\":[]}}\\n'\n  exit 0\nfi\nexit 1\n"
        )
        .into_bytes()
    }

    fn legacy_pre_136_faber_script() -> Vec<u8> {
        b"#!/bin/sh\n# Simulates pre-1.36 faber binary without `targets --json`\nexit 2\n".to_vec()
    }

    fn fake_emitter_script(target: &str, hir_schema: u32, version_marker: &str) -> Vec<u8> {
        format!(
            "#!/bin/sh\n# {version_marker}\nprintf '{{\"protocol_version\":1,\"target\":\"{target}\",\"output_extension\":\"{target}\",\"input_tiers\":[{{\"tier\":\"hir\",\"schema_version\":{hir_schema}}}]}}'\n"
        )
        .into_bytes()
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

    fn write_faber_mirror_release(mirror: &Path, version: &str, binary: &[u8]) {
        write_release(mirror, version, &[("bin/faber", binary)], false);
    }

    #[allow(clippy::too_many_arguments)]
    fn write_emitter_mirror_release(
        mirror: &Path,
        owner: &str,
        package: &str,
        target: &str,
        version: &str,
        faber_req: &str,
        hir_schema: u32,
    ) -> serde_json::Value {
        let tag = format!("{package}-v{version}");
        let tag_dir = mirror.join(&tag);
        fs::create_dir_all(&tag_dir).expect("tag dir");
        let script = fake_emitter_script(target, hir_schema, version);
        let archive = build_tar_gz(&[(&format!("bin/{package}"), &script)]);
        let archive_sha = sha256_hex(&archive);
        let binary_sha = sha256_hex(&script);
        let archive_name = format!("{package}-v{version}-{TEST_TRIPLE}.tar.gz");
        let sha_name = format!("{archive_name}.sha256");
        let id_name = format!("{package}-v{version}-{TEST_TRIPLE}.identity.json");
        fs::write(tag_dir.join(&archive_name), &archive).expect("archive");
        fs::write(
            tag_dir.join(&sha_name),
            format!("{archive_sha}  {archive_name}\n"),
        )
        .expect("sha");
        fs::write(
            tag_dir.join(&id_name),
            serde_json::to_vec(&serde_json::json!({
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
                "target_triple": TEST_TRIPLE,
                "archive": archive_name,
                "archiveSha256": archive_sha,
                "binarySha256": binary_sha,
            }))
            .expect("identity json"),
        )
        .expect("write identity");
        serde_json::json!({
            "version": version,
            "tag": tag,
            "faber": faber_req,
            "protocol_version": 1,
            "schema_versions": { "hir": hir_schema },
            "assets": {
                TEST_TRIPLE: {
                    "archive": archive_name,
                    "sha256": sha_name,
                    "identity": id_name,
                }
            }
        })
    }

    fn write_emitter_catalog(
        mirror: &Path,
        owner: &str,
        package: &str,
        target: &str,
        releases: Vec<serde_json::Value>,
    ) {
        fs::create_dir_all(mirror.join("catalog")).expect("catalog dir");
        fs::write(
            mirror.join("catalog").join(format!("{package}.json")),
            serde_json::to_vec(&serde_json::json!({
                "schemaVersion": 1,
                "package": format!("@{owner}/{package}"),
                "component": package,
                "role": "emitter",
                "target": target,
                "releases": releases,
            }))
            .expect("catalog json"),
        )
        .expect("write catalog");
    }

    fn update_args(
        version: &str,
        mirror: &Path,
        prefix: &Path,
        with_emitters: Option<&str>,
        no_emitters: bool,
    ) -> UpdateArgs {
        UpdateArgs {
            check: false,
            edge: false,
            danger_zone: false,
            version: Some(version.to_owned()),
            base_url: Some(mirror.to_str().expect("mirror str").to_owned()),
            prefix: Some(prefix.to_path_buf()),
            with_emitters: with_emitters.map(str::to_owned),
            no_emitters,
        }
    }

    #[test]
    fn default_update_syncs_installed_emitter_across_schema_bump_and_downgrades_offline() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        write_faber_mirror_release(&mirror, "1.36.0", &fake_faber_script("1.36.0", 158));

        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        let rust_v2 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.1.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1, rust_v2],
        );

        // 1. Install faber 1.35.0 with `--with-emitters rust` -> installs faber-emit-rust 1.0.0.
        let mut transport = CountingTransport::new();
        let initial = run_update_with(
            &update_args("1.35.0", &mirror, &prefix, Some("rust"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("initial install")
        .expect("sync outcome");
        assert!(initial.warnings.is_empty(), "{:?}", initial.warnings);
        assert_eq!(
            initial.compat,
            FaberCompatibility::new(Version::new(1, 35, 0), 157, 2, 4, Some(1))
        );
        assert_eq!(
            initial.reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-rust".to_owned(),
                status: PackageSyncStatus::Installed {
                    version: "1.0.0".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(prefix.join("current")).expect("current 1.35.0"),
            PathBuf::from("toolchains/1.35.0")
        );
        assert_eq!(
            fs::read_link(prefix.join("bin/faber")).expect("bin/faber"),
            PathBuf::from("../current/bin/faber") // radix-self-contained: allow(relative symlink inside installed PREFIX)
        );
        assert_eq!(
            fs::read_link(prefix.join("toolchains/1.35.0/emitters/faber-emit-rust"))
                .expect("rust link"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );

        // 2. Default `faber update --version 1.36.0` (schema 157 -> 158) upgrades emitter to 1.1.0
        //    in `toolchains/1.36.0` while leaving `toolchains/1.35.0` intact on 1.0.0.
        let mut upgrade_transport = CountingTransport::new();
        let upgraded = run_update_with(
            &update_args("1.36.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut upgrade_transport,
        )
        .expect("upgrade to 1.36.0")
        .expect("sync outcome");
        assert!(upgraded.warnings.is_empty(), "{:?}", upgraded.warnings);
        assert_eq!(
            upgraded.compat,
            FaberCompatibility::new(Version::new(1, 36, 0), 158, 2, 4, Some(1))
        );
        assert_eq!(
            upgraded.reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-rust".to_owned(),
                status: PackageSyncStatus::Updated {
                    from: "1.0.0".to_owned(),
                    to: "1.1.0".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(prefix.join("current")).expect("current 1.36.0"),
            PathBuf::from("toolchains/1.36.0")
        );
        assert_eq!(
            fs::read_link(prefix.join("toolchains/1.36.0/emitters/faber-emit-rust"))
                .expect("rust link 1.1.0"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.1.0")
            )
        );
        assert_eq!(
            fs::read_link(prefix.join("toolchains/1.35.0/emitters/faber-emit-rust"))
                .expect("1.35.0 emitter stays isolated on 1.0.0"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );

        // 3. Downgrading back to 1.35.0 flips `current` back to 1.35.0 offline with ZERO fetches.
        let mut offline = OfflineTransport::new();
        let downgraded = run_update_with(
            &update_args("1.35.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut offline,
        )
        .expect("downgrade to 1.35.0")
        .expect("sync outcome");
        assert!(downgraded.warnings.is_empty(), "{:?}", downgraded.warnings);
        assert!(
            offline.fetches.is_empty(),
            "offline downgrade must make zero emitter fetches, got: {:?}",
            offline.fetches
        );
        assert_eq!(
            downgraded.reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-rust".to_owned(),
                status: PackageSyncStatus::SwitchedLocal {
                    from: "1.1.0".to_owned(),
                    to: "1.0.0".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(prefix.join("current")).expect("current back to 1.35.0"),
            PathBuf::from("toolchains/1.35.0")
        );
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-rust"))
                .expect("rust link 1.0.0"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );

        // 4. Uninstalling 1.36.0 removes its toolchain and prunes unreferenced rust 1.1.0 from store
        //    while keeping rust 1.0.0 referenced by 1.35.0.
        run_uninstall(&UninstallArgs {
            version: Some("1.36.0".to_owned()),
            edge: false,
            danger_zone: false,
            all: false,
            prefix: Some(prefix.clone()),
        })
        .expect("uninstall 1.36.0");
        assert!(!prefix.join("toolchains/1.36.0").exists());
        assert!(
            !faber_cli::package::toolchain::store_emitter_dir(&prefix, "rust", "1.1.0").exists(),
            "unreferenced rust 1.1.0 must be pruned from store"
        );
        assert!(
            faber_cli::package::toolchain::store_emitter_binary(&prefix, "rust", "1.0.0").is_file(),
            "rust 1.0.0 referenced by 1.35.0 must stay in store"
        );
    }

    #[test]
    fn no_emitters_skips_package_sync_completely() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        write_faber_mirror_release(&mirror, "1.36.0", &fake_faber_script("1.36.0", 158));
        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        let rust_v2 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.1.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1, rust_v2],
        );

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args("1.35.0", &mirror, &prefix, Some("rust"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("initial install");

        let mut offline = OfflineTransport::new();
        let outcome = run_update_with(
            &update_args("1.36.0", &mirror, &prefix, None, true),
            Some(TEST_TRIPLE),
            &mut offline,
        )
        .expect("upgrade with --no-emitters");
        assert!(outcome.is_none(), "--no-emitters must skip sync");
        assert!(offline.fetches.is_empty());
        assert_eq!(
            fs::read_link(prefix.join("current")).expect("current 1.36.0"),
            PathBuf::from("toolchains/1.36.0")
        );
        assert!(
            !prefix
                .join("toolchains/1.36.0/emitters/faber-emit-rust")
                .exists(),
            "--no-emitters must not populate emitters in 1.36.0"
        );
        assert_eq!(
            fs::read_link(prefix.join("toolchains/1.35.0/emitters/faber-emit-rust"))
                .expect("1.35.0 rust untouched"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );
    }

    #[test]
    fn staged_builtin_emitter_is_reported_without_registry_fetches() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let binary = temp.path().join("faber");
        fs::write(&binary, "#!/bin/sh\nprintf '%s' '{\"schema_versions\":{\"hir\":169,\"mir\":2},\"in_process_emitters\":[\"wasm\"]}'\n").unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        let compat = probe_binary_compatibility(&binary, &Version::new(1, 43, 0)).unwrap();
        assert!(compat.in_process_emitters.contains("wasm"));
        let home = temp.path().join("home");
        fs::create_dir_all(&home).unwrap();
        let options = InstallOptions {
            force: false,
            host_triple: Some(TEST_TRIPLE),
            base_url: None,
        };
        let mut transport = OfflineTransport::new();
        let mut reports = Vec::new();
        let mut warnings = Vec::new();
        install_requested_emitters(
            &home,
            &home,
            &compat,
            &options,
            &parse_with_emitters("wasm").unwrap(),
            &BTreeSet::new(),
            &mut transport,
            &|_, _| panic!("must not probe"),
            &mut reports,
            &mut warnings,
        );
        assert!(transport.fetches.is_empty());
        assert!(warnings.is_empty());
        assert_eq!(
            reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-wasm".into(),
                status: PackageSyncStatus::BuiltIn {
                    target: "wasm".into()
                }
            }]
        );
        fs::write(&binary, fake_faber_script("1.36.0", 158)).unwrap();
        assert!(
            probe_binary_compatibility(&binary, &Version::new(1, 36, 0))
                .unwrap()
                .in_process_emitters
                .is_empty()
        );
    }

    #[test]
    fn with_emitters_all_and_explicit_installs_uninstalled_emitters() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.36.0", &fake_faber_script("1.36.0", 158));
        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        let ts_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-ts",
            "ts",
            "1.0.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1],
        );
        write_emitter_catalog(&mirror, "faberlang", "faber-emit-ts", "ts", vec![ts_v1]);

        let mut transport = CountingTransport::new();
        let outcome = run_update_with(
            &update_args("1.36.0", &mirror, &prefix, Some("all"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("update --with-emitters all")
        .expect("sync outcome");
        assert!(outcome.warnings.is_empty(), "{:?}", outcome.warnings);
        assert_eq!(
            outcome.reports,
            vec![
                PackageSyncReport {
                    package: "@faberlang/faber-emit-rust".to_owned(),
                    status: PackageSyncStatus::Installed {
                        version: "1.0.0".to_owned(),
                    },
                },
                PackageSyncReport {
                    package: "@faberlang/faber-emit-ts".to_owned(),
                    status: PackageSyncStatus::Installed {
                        version: "1.0.0".to_owned(),
                    },
                },
            ]
        );
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-rust")).expect("rust link"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-ts")).expect("ts link"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("ts", "1.0.0")
            )
        );
    }

    #[test]
    fn third_party_emitter_syncs_alongside_first_party_packages() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        write_faber_mirror_release(&mirror, "1.36.0", &fake_faber_script("1.36.0", 158));

        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        let rust_v2 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.1.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1, rust_v2],
        );

        let zig_v1 = write_emitter_mirror_release(
            &mirror,
            "acme",
            "faber-emit-zig",
            "zig",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        let zig_v2 = write_emitter_mirror_release(
            &mirror,
            "acme",
            "faber-emit-zig",
            "zig",
            "1.2.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "acme",
            "faber-emit-zig",
            "zig",
            vec![zig_v1, zig_v2],
        );

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args(
                "1.35.0",
                &mirror,
                &prefix,
                Some("rust,@acme/faber-emit-zig"),
                false,
            ),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("install first- and third-party emitters");

        let upgraded = run_update_with(
            &update_args("1.36.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("upgrade both")
        .expect("sync outcome");
        assert!(upgraded.warnings.is_empty(), "{:?}", upgraded.warnings);
        assert_eq!(
            upgraded.reports,
            vec![
                PackageSyncReport {
                    package: "@acme/faber-emit-zig".to_owned(),
                    status: PackageSyncStatus::Updated {
                        from: "1.0.0".to_owned(),
                        to: "1.2.0".to_owned(),
                    },
                },
                PackageSyncReport {
                    package: "@faberlang/faber-emit-rust".to_owned(),
                    status: PackageSyncStatus::Updated {
                        from: "1.0.0".to_owned(),
                        to: "1.1.0".to_owned(),
                    },
                },
            ]
        );
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-zig")).expect("zig link"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("zig", "1.2.0")
            )
        );
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-rust")).expect("rust link"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.1.0")
            )
        );
    }

    #[test]
    fn missing_compatible_release_warns_non_fatally_and_keeps_update_successful() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        write_faber_mirror_release(&mirror, "1.37.0", &fake_faber_script("1.37.0", 160));

        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1],
        );

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args("1.35.0", &mirror, &prefix, Some("rust"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("initial install");

        let upgraded = run_update_with(
            &update_args("1.37.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("faber update must still succeed when emitter release is pending")
        .expect("sync outcome");
        assert_eq!(
            fs::read_link(prefix.join("current")).expect("faber upgraded"),
            PathBuf::from("toolchains/1.37.0")
        );
        // Prior toolchain emitter symlink stays intact.
        assert_eq!(
            fs::read_link(prefix.join("toolchains/1.35.0/emitters/faber-emit-rust"))
                .expect("prior rust preserved"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );
        assert_eq!(upgraded.reports.len(), 1);
        assert!(matches!(
            &upgraded.reports[0],
            PackageSyncReport {
                package,
                status: PackageSyncStatus::Failed { .. },
            } if package == "@faberlang/faber-emit-rust"
        ));
        assert_eq!(upgraded.warnings.len(), 1);
        assert!(
            upgraded.warnings[0].contains("@faberlang/faber-emit-rust")
                && upgraded.warnings[0].contains("faber 1.37.0")
                && upgraded.warnings[0].contains("faber library update @faberlang/faber-emit-rust"),
            "unexpected warning: {}",
            upgraded.warnings[0]
        );
    }

    #[test]
    fn active_dev_link_is_skipped_without_clobbering() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        write_faber_mirror_release(&mirror, "1.36.0", &fake_faber_script("1.36.0", 158));

        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        let rust_v2 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.1.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1, rust_v2],
        );

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args("1.35.0", &mirror, &prefix, Some("rust"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("initial install");

        // Register a managed `--link` development plugin under `development-links/`.
        let dev_links = prefix.join("development-links");
        fs::create_dir_all(&dev_links).expect("dev links dir");
        let dev_source = temp.path().join("dev-faber-emit-rust");
        fs::write(&dev_source, b"#!/bin/sh\necho dev\n").expect("dev binary");
        let dev_record = dev_links.join("faber-emit-rust");
        std::os::unix::fs::symlink(&dev_source, &dev_record).expect("dev record link");

        let upgraded = run_update_with(
            &update_args("1.36.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("upgrade with dev link")
        .expect("sync outcome");
        assert!(upgraded.warnings.is_empty(), "{:?}", upgraded.warnings);
        assert_eq!(
            upgraded.reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-rust".to_owned(),
                status: PackageSyncStatus::SkippedDevLink {
                    target: "rust".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(&dev_record).expect("dev link intact"),
            dev_source
        );
    }

    #[test]
    fn downgrading_to_legacy_pre_136_binary_degrades_gracefully_without_failing() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.34.0", &legacy_pre_136_faber_script());
        write_faber_mirror_release(&mirror, "1.36.0", &fake_faber_script("1.36.0", 158));

        let rust_legacy = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.34.0, <1.36.0",
            156,
        );
        let rust_modern = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.1.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_legacy, rust_modern],
        );

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args("1.36.0", &mirror, &prefix, Some("rust"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("install 1.36.0 + rust 1.1.0");
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-rust")).expect("rust 1.1.0"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.1.0")
            )
        );

        // Downgrading to legacy 1.34.0 (which exits 2 on `targets --json`) must degrade to
        // version-only matching and install the 1.34.0-compatible emitter cleanly.
        let downgraded = run_update_with(
            &update_args("1.34.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("legacy downgrade must succeed")
        .expect("sync outcome");
        assert!(downgraded.warnings.is_empty(), "{:?}", downgraded.warnings);
        assert!(downgraded.compat.schemas.is_none());
        assert_eq!(downgraded.compat.version, Version::new(1, 34, 0));
        assert_eq!(
            downgraded.reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-rust".to_owned(),
                status: PackageSyncStatus::Updated {
                    from: "1.1.0".to_owned(),
                    to: "1.0.0".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-rust")).expect("rust 1.0.0"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );
    }

    #[test]
    fn edge_update_syncs_installed_emitters_using_probed_edge_schemas() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        let edge_script = fake_faber_script("1.36.0", 158);
        let edge = write_edge_mirror(
            &mirror,
            "1.36.0",
            TEST_TRIPLE,
            &edge_script,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        );

        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        let rust_v2 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.1.0",
            ">=1.36.0, <2.0.0",
            158,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1, rust_v2],
        );

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args("1.35.0", &mirror, &prefix, Some("rust"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("initial stable install");

        let edge_args = UpdateArgs {
            check: false,
            edge: true,
            danger_zone: false,
            version: None,
            base_url: Some(mirror.to_str().expect("mirror str").to_owned()),
            prefix: Some(prefix.clone()),
            with_emitters: None,
            no_emitters: false,
        };
        let outcome = run_update_edge_with(&edge_args, &edge, Some(TEST_TRIPLE), &mut transport)
            .expect("edge update")
            .expect("sync outcome");
        assert!(outcome.warnings.is_empty(), "{:?}", outcome.warnings);
        assert_eq!(
            outcome.reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-rust".to_owned(),
                status: PackageSyncStatus::Updated {
                    from: "1.0.0".to_owned(),
                    to: "1.1.0".to_owned(),
                },
            }]
        );
        let edge_tc = faber_cli::package::toolchain::ToolchainId::from_rolling_sha(
            "edge",
            &edge.binary_sha256,
        )
        .expect("edge tc id");
        assert_eq!(
            fs::read_link(prefix.join("current")).expect("current edge link"),
            PathBuf::from(format!("toolchains/{}", edge_tc.dir_name()))
        );
        assert_eq!(
            fs::read_link(prefix.join("bin/faber")).expect("faber link"),
            PathBuf::from("../current/bin/faber") // radix-self-contained: allow(relative symlink inside installed PREFIX)
        );
        assert_eq!(
            fs::read_link(prefix.join("bin/faber-edge")).expect("edge target link"),
            PathBuf::from(format!("../toolchains/{}/bin/faber", edge_tc.dir_name())) // radix-self-contained: allow(relative symlink inside installed PREFIX)
        );
        assert_eq!(
            fs::read_link(prefix.join("current/emitters/faber-emit-rust"))
                .expect("rust updated for edge"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.1.0")
            )
        );
    }

    #[test]
    fn default_update_syncs_installed_version_aware_library_and_downgrades_offline() {
        use faber_cli::package::release_registry::{InstallOptions, install_scoped};

        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        write_faber_mirror_release(&mirror, "1.36.0", &fake_faber_script("1.36.0", 158));

        let write_library_release = |version: &str, faber_req: &str| {
            let tag = format!("gradus-v{version}");
            let tag_dir = mirror.join(&tag);
            fs::create_dir_all(&tag_dir).expect("tag dir");
            let manifest = format!(
                "[package]\nname = \"gradus\"\nversion = \"{version}\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n\n[library]\nprovider = \"gradus\"\n"
            );
            let archive = build_tar_gz(&[
                ("gradus/faber.toml", manifest.as_bytes()),
                (
                    "gradus/src/math.fab",
                    b"pub fn id(x: i32) -> i32 { return x }\n",
                ),
            ]);
            let archive_sha = sha256_hex(&archive);
            let archive_name = format!("gradus-v{version}-any.tar.gz");
            let sha_name = format!("{archive_name}.sha256");
            let id_name = format!("gradus-v{version}-any.identity.json");
            fs::write(tag_dir.join(&archive_name), &archive).expect("archive");
            fs::write(
                tag_dir.join(&sha_name),
                format!("{archive_sha}  {archive_name}\n"),
            )
            .expect("sha");
            fs::write(
                tag_dir.join(&id_name),
                serde_json::to_vec(&serde_json::json!({
                    "schemaVersion": 1,
                    "package": "@faberlang/gradus",
                    "component": "gradus",
                    "version": version,
                    "role": "library",
                    "provider": "gradus",
                    "faber": faber_req,
                    "commit": "0123456789abcdef0123456789abcdef01234567",
                    "target_triple": "any",
                    "archive": archive_name,
                    "archiveSha256": archive_sha,
                }))
                .expect("id json"),
            )
            .expect("write id");
            serde_json::json!({
                "version": version,
                "tag": tag,
                "faber": faber_req,
                "assets": {
                    "any": {
                        "archive": archive_name,
                        "sha256": sha_name,
                        "identity": id_name,
                    }
                }
            })
        };

        let gradus_v1 = write_library_release("1.0.0", ">=1.35.0, <1.36.0");
        let gradus_v2 = write_library_release("1.1.0", ">=1.36.0, <2.0.0");
        fs::create_dir_all(mirror.join("catalog")).expect("catalog dir");
        fs::write(
            mirror.join("catalog/gradus.json"),
            serde_json::to_vec(&serde_json::json!({
                "schemaVersion": 1,
                "package": "@faberlang/gradus",
                "component": "gradus",
                "role": "library",
                "provider": "gradus",
                "releases": [gradus_v1, gradus_v2],
            }))
            .expect("catalog json"),
        )
        .expect("write catalog");

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args("1.35.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("install faber 1.35.0");

        let compat_35 = FaberCompatibility::new(Version::new(1, 35, 0), 157, 2, 4, Some(1));
        let spec = ScopedSpec::parse("@faberlang/gradus").expect("spec");
        let opts = InstallOptions {
            force: false,
            host_triple: Some(TEST_TRIPLE),
            base_url: Some(mirror.to_str().expect("mirror str")),
        };
        install_scoped(
            &prefix,
            &spec,
            &compat_35,
            &opts,
            &mut transport,
            &|_, _| Ok(()),
        )
        .expect("install gradus 1.0.0");
        assert_eq!(
            fs::read_link(prefix.join("libraries/@faberlang/gradus")).expect("gradus 1.0.0 link"),
            PathBuf::from("gradus-1.0.0")
        );

        let upgraded = run_update_with(
            &update_args("1.36.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("upgrade faber 1.36.0")
        .expect("sync outcome");
        assert!(upgraded.warnings.is_empty(), "{:?}", upgraded.warnings);
        assert_eq!(
            upgraded.reports,
            vec![PackageSyncReport {
                package: "@faberlang/gradus".to_owned(),
                status: PackageSyncStatus::Updated {
                    from: "1.0.0".to_owned(),
                    to: "1.1.0".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(prefix.join("current/libraries/@faberlang/gradus"))
                .expect("gradus 1.1.0 link"),
            PathBuf::from(
                faber_cli::package::toolchain::library_store_relative_target(
                    "faberlang",
                    "gradus",
                    "1.1.0"
                )
            )
        );

        let mut offline = OfflineTransport::new();
        let downgraded = run_update_with(
            &update_args("1.35.0", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut offline,
        )
        .expect("offline downgrade faber 1.35.0")
        .expect("sync outcome");
        assert!(downgraded.warnings.is_empty(), "{:?}", downgraded.warnings);
        assert!(offline.fetches.is_empty(), "{:?}", offline.fetches);
        assert_eq!(
            downgraded.reports,
            vec![PackageSyncReport {
                package: "@faberlang/gradus".to_owned(),
                status: PackageSyncStatus::SwitchedLocal {
                    from: "1.1.0".to_owned(),
                    to: "1.0.0".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(prefix.join("current/libraries/@faberlang/gradus"))
                .expect("gradus rolled back"),
            PathBuf::from(
                faber_cli::package::toolchain::library_store_relative_target(
                    "faberlang",
                    "gradus",
                    "1.0.0"
                )
            )
        );
    }

    #[test]
    fn patch_bump_reuses_compatible_store_emitter_offline_and_versions_lists_toolchains() {
        let temp = tempfile::tempdir().expect("tmp");
        let mirror = temp.path().join("mirror");
        let prefix = temp.path().join("prefix");

        write_faber_mirror_release(&mirror, "1.35.0", &fake_faber_script("1.35.0", 157));
        write_faber_mirror_release(&mirror, "1.35.1", &fake_faber_script("1.35.1", 157));
        let rust_v1 = write_emitter_mirror_release(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            "1.0.0",
            ">=1.35.0, <2.0.0",
            157,
        );
        write_emitter_catalog(
            &mirror,
            "faberlang",
            "faber-emit-rust",
            "rust",
            vec![rust_v1],
        );

        let mut transport = CountingTransport::new();
        run_update_with(
            &update_args("1.35.0", &mirror, &prefix, Some("rust"), false),
            Some(TEST_TRIPLE),
            &mut transport,
        )
        .expect("install 1.35.0");

        // Patch bump 1.35.0 -> 1.35.1 shares HIR=157: reuses store/packages/faber-emit-rust-1.0.0
        // with ZERO emitter network fetches!
        let mut offline = OfflineTransport::new();
        let patch = run_update_with(
            &update_args("1.35.1", &mirror, &prefix, None, false),
            Some(TEST_TRIPLE),
            &mut offline,
        )
        .expect("patch bump 1.35.1")
        .expect("sync outcome");
        assert!(patch.warnings.is_empty(), "{:?}", patch.warnings);
        assert!(offline.fetches.is_empty(), "{:?}", offline.fetches);
        assert_eq!(
            patch.reports,
            vec![PackageSyncReport {
                package: "@faberlang/faber-emit-rust".to_owned(),
                status: PackageSyncStatus::UpToDate {
                    version: "1.0.0".to_owned(),
                },
            }]
        );
        assert_eq!(
            fs::read_link(prefix.join("toolchains/1.35.1/emitters/faber-emit-rust"))
                .expect("1.35.1 rust link"),
            PathBuf::from(
                faber_cli::package::toolchain::emitter_store_relative_target("rust", "1.0.0")
            )
        );

        // `faber versions` shows both toolchains newest-first with `*` on active 1.35.1.
        assert_eq!(
            format_versions_lines(&prefix.join("bin")),
            vec!["* 1.35.1".to_owned(), "  1.35.0".to_owned()]
        );

        // `resolve_bin_dir` recognizes running directly from `toolchains/1.35.0/bin/faber`.
        let tc_exe = prefix.join("toolchains/1.35.0/bin/faber");
        assert_eq!(
            resolve_bin_dir(None, Some(&tc_exe)).expect("resolve toolchain exe"),
            fs::canonicalize(&prefix).expect("canon prefix").join("bin")
        );
    }
}

#[cfg(unix)]
#[test]
fn air_probe_distinguishes_available_disabled_and_unknown() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("faber");
    let version = Version::new(1, 36, 0);
    for (fields, expected) in [
        (r#", "air": 7, "air_available": true"#, true),
        (r#", "air": 7, "air_available": false"#, false),
        ("", false),
        (r#", "air": 7"#, false),
        (r#", "air_available": true"#, false),
        (r#", "air": 7, "air_available": "true"#, false),
        (r#", "air": "bad", "air_available": true"#, false),
    ] {
        let json = format!(r#"{{"schema_versions": {{"hir": 150, "mir": 2{fields}}}}}"#);
        fs::write(&binary, format!("#!/bin/sh\nprintf '%s' '{json}'\n")).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        let compat = resolve_target_compatibility(&binary, &version, None, &version, false);
        assert_eq!(compat.check_schema("air", 7).is_ok(), expected, "{fields}");
        assert!(compat.check_schema("air", 8).is_err());
        let schema = compat.schemas.unwrap();
        if fields.contains("false") {
            assert_eq!(schema.air_available, Some(false));
        } else if fields.is_empty() {
            assert_eq!(schema.air_available, None);
            assert_eq!(schema.air, None);
        }
    }
    fs::write(&binary, "#!/bin/sh\nexit 1\n").unwrap();
    let map = BTreeMap::from([
        ("hir".to_owned(), 150),
        ("mir".to_owned(), 2),
        ("air".to_owned(), 7),
    ]);
    let compat =
        resolve_target_compatibility(&binary, &version, Some((&map, Some(1))), &version, false);
    assert!(compat.check_schema("air", 7).is_err());
    let current = resolve_target_compatibility(&binary, &version, None, &version, false);
    assert_eq!(
        current.schemas.unwrap().air_available,
        Some(radix::services::air_validation::AVAILABLE)
    );
    let edge = resolve_target_compatibility(&binary, &version, None, &version, true);
    assert!(edge.check_schema("air", 7).is_err());
    let compat =
        resolve_target_compatibility(&binary, &version, None, &Version::new(1, 35, 0), false);
    assert!(compat.check_schema("air", 7).is_err());
}

#[test]
fn active_status_lines_match_two_space_column_twelve_alignment() {
    let release = format_active_release_line("faber-1.38.0", false);
    let release_same = format_active_release_line("faber-1.38.0", true);
    let rolling = format_active_rolling_line("faber-edge", "faber-edge-ef77850abee1", false);
    let rolling_same = format_active_rolling_line("faber-edge", "faber-edge-ef77850abee1", true);

    assert_eq!(release, "  active:   faber-1.38.0");
    assert_eq!(release_same, "  active:   faber-1.38.0 (already active)");
    assert_eq!(rolling, "  active:   faber-edge -> faber-edge-ef77850abee1");
    assert_eq!(
        rolling_same,
        "  active:   faber-edge -> faber-edge-ef77850abee1 (already active)"
    );

    // Every update status row indents two spaces and starts its value at column 12.
    let progress = super::update_progress::format_progress_line(
        1024,
        Some(1024),
        std::time::Duration::from_secs(1),
        true,
        0,
    );
    for (line, value_start) in [
        (release.as_str(), "faber-1.38.0"),
        (rolling.as_str(), "faber-edge"),
        (progress.as_str(), "["),
    ] {
        assert!(line.starts_with("  "), "missing two-space indent: {line:?}");
        assert_eq!(
            line.find(value_start),
            Some(12),
            "value must start at column 12: {line:?}"
        );
    }
}

#[test]
fn extract_bin_accepts_windows_exe_in_tar_gz_and_zip() {
    use std::io::Write;

    let payload = b"MZ-fake-windows-faber-binary";

    // .tar.gz containing bin/faber.exe
    let mut gz_bytes = Vec::new();
    {
        let encoder = flate2::write::GzEncoder::new(&mut gz_bytes, flate2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        let mut header = tar::Header::new_gnu();
        header.set_size(payload.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, "bin/faber.exe", &payload[..])
            .expect("append bin/faber.exe");
        builder
            .into_inner()
            .expect("finish tar")
            .finish()
            .expect("finish gz");
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let tar_dest = dir.path().join("from-tar.exe");
    extract_bin(&gz_bytes, &tar_dest).expect("extract tar.gz bin/faber.exe");
    assert_eq!(fs::read(&tar_dest).expect("read extracted tar"), payload);

    // .zip containing bin/faber.exe
    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut writer = zip::ZipWriter::new(&mut zip_buf);
        writer
            .start_file("bin/faber.exe", zip::write::SimpleFileOptions::default())
            .expect("start zip entry");
        writer.write_all(payload).expect("write zip entry");
        writer.finish().expect("finish zip");
    }
    let zip_dest = dir.path().join("from-zip.exe");
    extract_bin(zip_buf.get_ref(), &zip_dest).expect("extract zip bin/faber.exe");
    assert_eq!(fs::read(&zip_dest).expect("read extracted zip"), payload);
}

#[test]
fn active_marker_supports_windows_managed_installs_without_symlinks() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bin = dir.path().join("bin");
    fs::create_dir_all(&bin).expect("create bin");
    fs::write(bin.join("faber.exe"), b"exe").expect("write faber.exe");
    fs::write(bin.join("faber-1.39.0.exe"), b"exe").expect("write versioned release exe");
    fs::write(bin.join("faber-edge-abcdef123456.exe"), b"exe")
        .expect("write versioned rolling exe");
    fs::write(bin.join(".faber-active"), "faber-1.39.0.exe\n").expect("write active marker");
    fs::write(
        bin.join(".faber-edge-active"),
        "faber-edge-abcdef123456.exe\n",
    )
    .expect("write edge marker");

    assert_eq!(active_version(&bin), Some("faber-1.39.0.exe".to_owned()));
    assert_eq!(
        active_rolling_target(&bin, RollingChannel::Edge),
        Some("faber-edge-abcdef123456.exe".to_owned())
    );
    assert_eq!(installed_versions(&bin), vec![Version::new(1, 39, 0)]);
    assert_eq!(
        installed_rolling_builds(&bin, RollingChannel::Edge),
        vec!["abcdef123456".to_owned()]
    );
    assert_eq!(
        InstalledTarget::from_file_name("faber-1.39.0.exe"),
        Some(InstalledTarget::Release(Version::new(1, 39, 0)))
    );
    assert_eq!(
        InstalledTarget::from_file_name("faber-edge-abcdef123456.exe"),
        Some(InstalledTarget::RollingBuild(
            RollingChannel::Edge,
            "abcdef123456".to_owned()
        ))
    );
    assert_eq!(
        resolve_bin_dir(None, Some(&bin.join("faber.exe"))).expect("resolve managed windows dir"),
        bin
    );
}
