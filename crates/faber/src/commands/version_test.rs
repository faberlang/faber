//! Unit tests for runtime channel detection, version formatting, and origin verification.

use clap::Parser;

use crate::cli::Cli;
use crate::commands::version::{
    OriginVerificationRefs, RuntimeChannel, VerificationOutcome, channel_from_exe_name,
    channel_from_exe_path, classify_verification, format_runtime_version,
    parse_channel_manifest_sha, parse_git_ref_target,
};

#[test]
fn exe_name_detects_rolling_channels_and_leaves_stable_plain() {
    assert_eq!(
        channel_from_exe_name("faber-danger-zone"),
        Some(RuntimeChannel::DangerZone)
    );
    assert_eq!(
        channel_from_exe_name("faber-danger-zone-123456789abc"),
        Some(RuntimeChannel::DangerZone)
    );
    assert_eq!(
        channel_from_exe_name("faber-danger-zone-123456789abc.exe"),
        Some(RuntimeChannel::DangerZone)
    );
    assert_eq!(
        channel_from_exe_name("faber-edge"),
        Some(RuntimeChannel::Edge)
    );
    assert_eq!(
        channel_from_exe_name("faber-edge-a1b2c3d4e5f6"),
        Some(RuntimeChannel::Edge)
    );
    assert_eq!(channel_from_exe_name("faber"), None);
    assert_eq!(channel_from_exe_name("faber-1.39.0"), None);
    assert_eq!(channel_from_exe_name("fsh"), None);
}

#[cfg(unix)]
#[test]
fn exe_path_follows_symlinks_to_detect_rolling_channel() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = dir.path().join("faber-edge-a1b2c3d4e5f6");
    std::fs::write(&target, b"").expect("write target");
    let link = dir.path().join("faber");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");
    assert_eq!(channel_from_exe_path(&link), Some(RuntimeChannel::Edge));
}

#[cfg(unix)]
#[test]
fn exe_path_detects_rolling_channel_from_versioned_toolchain_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let edge_bin = dir.path().join("toolchains/edge-a1b2c3d4e5f6/bin/faber");
    std::fs::create_dir_all(edge_bin.parent().expect("parent")).expect("mkdir");
    std::fs::write(&edge_bin, b"").expect("write edge");
    assert_eq!(channel_from_exe_path(&edge_bin), Some(RuntimeChannel::Edge));

    let dz_bin = dir
        .path()
        .join("toolchains/danger-zone-0123456789ab/bin/faber");
    std::fs::create_dir_all(dz_bin.parent().expect("parent")).expect("mkdir");
    std::fs::write(&dz_bin, b"").expect("write dz");
    assert_eq!(
        channel_from_exe_path(&dz_bin),
        Some(RuntimeChannel::DangerZone)
    );

    let rel_bin = dir.path().join("toolchains/1.39.0/bin/faber");
    std::fs::create_dir_all(rel_bin.parent().expect("parent")).expect("mkdir");
    std::fs::write(&rel_bin, b"").expect("write release");
    assert_eq!(channel_from_exe_path(&rel_bin), None);
}

#[test]
fn format_runtime_version_appends_channel_and_strips_build_metadata() {
    assert_eq!(format_runtime_version("1.39.0", None), "1.39.0");
    assert_eq!(
        format_runtime_version("1.39.0", Some(RuntimeChannel::Edge)),
        "1.39.0-edge"
    );
    assert_eq!(
        format_runtime_version("1.39.0", Some(RuntimeChannel::DangerZone)),
        "1.39.0-danger-zone"
    );
    assert_eq!(
        format_runtime_version("1.39.0+edge", Some(RuntimeChannel::Edge)),
        "1.39.0-edge"
    );
    assert_eq!(
        format_runtime_version("1.39.0-edge", Some(RuntimeChannel::Edge)),
        "1.39.0-edge"
    );
}

#[test]
fn classify_verification_matches_release_edge_danger_zone_and_unverified() {
    let refs = OriginVerificationRefs {
        release_tag: "faber/v1.39.0".to_owned(),
        release_tag_commit: Some("aaaa1111".to_owned()),
        edge_commit: Some("bbbb2222".to_owned()),
        danger_zone_commit: Some("cccc3333".to_owned()),
    };

    let released = classify_verification(Some("AAAA1111"), &refs);
    assert_eq!(
        released,
        VerificationOutcome::Released {
            tag: "faber/v1.39.0".to_owned(),
            commit: "AAAA1111".to_owned(),
        }
    );
    assert_eq!(released.exit_code(), 0);
    assert!(released.status_line().contains("released faber/v1.39.0"));

    let edge = classify_verification(Some("bbbb2222"), &refs);
    assert_eq!(edge.exit_code(), 0);
    assert!(edge.status_line().contains("rolling edge"));
    assert!(edge.status_line().contains("not yet released"));

    let danger = classify_verification(Some("cccc3333"), &refs);
    assert_eq!(danger.exit_code(), 0);
    assert!(danger.status_line().contains("rolling danger-zone"));

    let unverified = classify_verification(Some("dddd4444"), &refs);
    assert_eq!(unverified.exit_code(), 1);
    assert!(unverified.status_line().contains("unverified:"));

    let missing = classify_verification(None, &refs);
    assert_eq!(missing, VerificationOutcome::MissingCommit);
    assert_eq!(missing.exit_code(), 1);
}

#[test]
fn parses_lightweight_and_annotated_git_refs_and_channel_manifests() {
    let commit_ref =
        br#"{"object":{"type":"commit","sha":"abcdef123456","url":"https://example/c"}}"#;
    assert_eq!(
        parse_git_ref_target(commit_ref).expect("commit ref"),
        (Some("abcdef123456".to_owned()), None)
    );

    let tag_ref =
        br#"{"object":{"type":"tag","sha":"999999","url":"https://example/tags/999999"}}"#;
    assert_eq!(
        parse_git_ref_target(tag_ref).expect("tag ref"),
        (None, Some("https://example/tags/999999".to_owned()))
    );

    let manifest = br#"{"sha":"1122334455","commit_epoch":1700000000}"#;
    assert_eq!(
        parse_channel_manifest_sha(manifest).expect("manifest"),
        Some("1122334455".to_owned())
    );
}

#[test]
fn cli_accepts_version_with_optional_verify_and_rejects_bare_verify() {
    let plain = Cli::try_parse_from(["faber", "--version"]).expect("--version");
    assert!(plain.version);
    assert!(!plain.verify);

    let verified =
        Cli::try_parse_from(["faber", "--version", "--verify"]).expect("--version --verify");
    assert!(verified.version);
    assert!(verified.verify);

    let short = Cli::try_parse_from(["faber", "-V", "--verify"]).expect("-V --verify");
    assert!(short.version);
    assert!(short.verify);

    assert!(
        Cli::try_parse_from(["faber", "--verify"]).is_err(),
        "--verify must require --version"
    );
}
