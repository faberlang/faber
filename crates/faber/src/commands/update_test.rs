//! Tests for the Rust updater: release selection, checksum verification, the
//! versioned install layout, and uninstall. Network paths are exercised through
//! the pure release parser and a local fixture mirror.

use super::update::*;
use handroll::sha256_hex;
use semver::Version;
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

fn edge_release_json(draft: bool, assets: &[&str]) -> EdgeReleaseJson {
    let asset_rows: Vec<_> = assets
        .iter()
        .map(|name| serde_json::json!({ "name": name }))
        .collect();
    serde_json::from_value(serde_json::json!({
        "tag_name": "faber-edge",
        "draft": draft,
        "html_url": "https://example.invalid/releases/tag/faber-edge",
        "assets": asset_rows,
    }))
    .expect("edge release fixture")
}

fn write_edge_mirror(
    mirror: &Path,
    version: &str,
    triple: &str,
    binary: &[u8],
    commit: &str,
) -> EdgeRelease {
    let dir = mirror.join("faber-edge");
    fs::create_dir_all(&dir).expect("edge mirror dir");
    let archive_name = format!("faber-v{version}-{triple}.tar.gz");
    let checksum_name = format!("{archive_name}.sha256");
    let archive_path = dir.join(&archive_name);

    let file = fs::File::create(&archive_path).expect("edge archive file");
    let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    let mut builder = tar::Builder::new(encoder);
    let mut header = tar::Header::new_gnu();
    header.set_size(binary.len() as u64);
    header.set_mode(0o755);
    header.set_cksum();
    builder
        .append_data(&mut header, "bin/faber", binary)
        .expect("edge archive entry");
    let encoder = builder.into_inner().expect("finish edge tar");
    encoder.finish().expect("finish edge gzip");

    let archive_sha256 = sha256_hex(&fs::read(&archive_path).expect("read edge archive"));
    let binary_sha256 = sha256_hex(binary);
    fs::write(
        dir.join(&checksum_name),
        format!("{archive_sha256}  {archive_name}\n"),
    )
    .expect("edge checksum");

    EdgeRelease {
        version: Version::parse(version).expect("semver"),
        tag: "faber-edge".to_owned(),
        url: "https://example.invalid/releases/tag/faber-edge".to_owned(),
        archive_name,
        checksum_name,
        commit: commit.to_owned(),
        built_at: Some("2026-12-02T04:02:44Z".to_owned()),
        archive_sha256,
        binary_sha256,
    }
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
fn install_edge_release_stages_skips_unchanged_and_replaces_in_place() {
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
    let first = install_edge_release(mirror_str, &edge_v1, &bin_dir).expect("first edge install");
    assert_eq!(first, EdgeInstallOutcome::Installed);
    let edge_bin = bin_dir.join(EDGE_BINARY_NAME);
    assert_eq!(
        fs::read(&edge_bin).expect("edge binary"),
        b"edge binary one"
    );

    // Delete the mirror archive to prove an up-to-date binary skips re-downloading.
    fs::remove_file(mirror.join("faber-edge").join(&edge_v1.archive_name)).expect("remove archive");
    let second = install_edge_release(mirror_str, &edge_v1, &bin_dir).expect("skip unchanged");
    assert_eq!(second, EdgeInstallOutcome::AlreadyUpToDate);

    // Publish a newer edge build and confirm it atomically replaces faber-edge.
    let edge_v2 = write_edge_mirror(
        &mirror,
        "1.28.0",
        "aarch64-apple-darwin",
        b"edge binary two",
        "2222222222222222222222222222222222222222",
    );
    let third = install_edge_release(mirror_str, &edge_v2, &bin_dir).expect("replace edge");
    assert_eq!(third, EdgeInstallOutcome::Installed);
    assert_eq!(
        fs::read(&edge_bin).expect("updated edge binary"),
        b"edge binary two"
    );

    #[cfg(unix)]
    {
        point_symlink_name(&bin_dir, EDGE_BINARY_NAME).expect("point edge link");
        assert_eq!(active_version(&bin_dir).as_deref(), Some(EDGE_BINARY_NAME));
        assert_eq!(
            fs::read_link(bin_dir.join("fsh")).expect("fsh link"),
            PathBuf::from("faber")
        );
    }

    fs::write(bin_dir.join("faber-1.28.0"), b"stable").expect("stable binary");
    assert_eq!(
        installed_targets(&bin_dir),
        vec![
            InstalledTarget::Edge,
            InstalledTarget::Release(Version::new(1, 28, 0)),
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
    assert!(!bin_dir.join(".faber-edge.tmp").exists());
}

#[cfg(unix)]
#[test]
fn uninstall_supports_edge_flag_active_edge_and_all() {
    let temp = tempfile::tempdir().expect("tmp");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::write(bin_dir.join("faber-1.28.0"), b"stable").expect("stable");
    fs::write(bin_dir.join(EDGE_BINARY_NAME), b"edge").expect("edge");
    std::os::unix::fs::symlink(EDGE_BINARY_NAME, bin_dir.join("faber")).expect("link");

    // Default uninstall with active edge removes faber-edge and unlinks faber.
    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        all: false,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall active edge");
    assert!(!bin_dir.join(EDGE_BINARY_NAME).exists());
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
    assert!(bin_dir.join("faber-1.28.0").is_file());

    // Explicit --edge removes faber-edge while keeping active stable link untouched.
    fs::write(bin_dir.join(EDGE_BINARY_NAME), b"edge").expect("edge again");
    std::os::unix::fs::symlink("faber-1.28.0", bin_dir.join("faber")).expect("stable link");
    run_uninstall(&UninstallArgs {
        version: None,
        edge: true,
        all: false,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall --edge");
    assert!(!bin_dir.join(EDGE_BINARY_NAME).exists());
    assert_eq!(active_version(&bin_dir).as_deref(), Some("faber-1.28.0"));

    // --all removes both edge and semver binaries plus symlinks.
    fs::write(bin_dir.join(EDGE_BINARY_NAME), b"edge").expect("edge third time");
    std::os::unix::fs::symlink("faber", bin_dir.join("fsh")).expect("fsh link");
    run_uninstall(&UninstallArgs {
        version: None,
        edge: false,
        all: true,
        prefix: Some(temp.path().to_path_buf()),
    })
    .expect("uninstall --all");
    assert_eq!(installed_targets(&bin_dir), Vec::<InstalledTarget>::new());
    assert!(fs::symlink_metadata(bin_dir.join("faber")).is_err());
    assert!(fs::symlink_metadata(bin_dir.join("fsh")).is_err());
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
            version: None,
            ..
        }))
    ));

    assert!(
        Cli::try_parse_from(["faber", "update", "--edge", "--version", "1.28.0"]).is_err(),
        "--edge must conflict with --version"
    );

    let parsed = Cli::try_parse_from(["faber", "uninstall", "--edge"]).expect("uninstall --edge");
    assert!(matches!(
        parsed.command,
        Some(Command::Uninstall(UninstallArgs {
            version: None,
            edge: true,
            all: false,
            ..
        }))
    ));
    assert!(
        Cli::try_parse_from(["faber", "uninstall", "--edge", "--all"]).is_err(),
        "uninstall --edge must conflict with --all"
    );
    assert!(
        Cli::try_parse_from(["faber", "uninstall", "--edge", "--version", "1.28.0"]).is_err(),
        "uninstall --edge must conflict with --version"
    );
}
