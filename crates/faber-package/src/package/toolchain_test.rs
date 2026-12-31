//! Unit tests for versioned toolchain directory layout, atomic activation, and store GC.

use std::fs;
use std::path::{Path, PathBuf};

use semver::Version;

use super::*;

#[cfg(unix)]
fn write_exec(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, body).expect("write file");
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod");
}

#[cfg(not(unix))]
fn write_exec(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, body).expect("write file");
}

#[test]
fn toolchain_id_roundtrips_release_edge_and_danger_zone() {
    let rel = ToolchainId::parse("1.38.0").expect("release");
    assert_eq!(rel, ToolchainId::Release(Version::new(1, 38, 0)));
    assert_eq!(rel.dir_name(), "1.38.0");
    assert_eq!(rel.rolling_parts(), None);

    let edge = ToolchainId::parse("edge-a1b2c3d4e5f6").expect("edge");
    assert_eq!(edge, ToolchainId::Edge("a1b2c3d4e5f6".to_owned()));
    assert_eq!(edge.dir_name(), "edge-a1b2c3d4e5f6");
    assert_eq!(edge.rolling_parts(), Some(("edge", "a1b2c3d4e5f6")));

    let dz = ToolchainId::parse("danger-zone-0123456789ab").expect("danger-zone");
    assert_eq!(dz, ToolchainId::DangerZone("0123456789ab".to_owned()));
    assert_eq!(dz.dir_name(), "danger-zone-0123456789ab");
    assert_eq!(dz.rolling_parts(), Some(("danger-zone", "0123456789ab")));

    assert_eq!(ToolchainId::parse("edge-short"), None);
    assert_eq!(ToolchainId::parse("edge-A1B2C3D4E5F6"), None);
    assert_eq!(ToolchainId::parse("not-a-toolchain"), None);
}

#[cfg(unix)]
#[test]
fn activate_toolchain_flips_current_and_preserves_bin_entrypoints() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let prefix = tmp.path();

    let id_38 = ToolchainId::Release(Version::new(1, 38, 0));
    let id_edge = ToolchainId::Edge("a1b2c3d4e5f6".to_owned());
    let tc_38 = toolchain_dir(prefix, &id_38);
    let tc_edge = toolchain_dir(prefix, &id_edge);
    write_exec(&toolchain_faber_path(&tc_38), "#!/bin/sh\necho 1.38.0\n");
    ensure_toolchain_fsh(&tc_38).expect("fsh 1.38.0");
    write_exec(&toolchain_faber_path(&tc_edge), "#!/bin/sh\necho edge\n");
    ensure_toolchain_fsh(&tc_edge).expect("fsh edge");

    activate_toolchain(prefix, &id_38).expect("activate 1.38.0");
    assert_eq!(active_toolchain_id(prefix), Some(id_38.clone()));
    assert_eq!(
        fs::read_link(current_link_path(prefix)).expect("current link"),
        PathBuf::from("toolchains/1.38.0")
    );
    assert_eq!(
        fs::read_link(prefix.join("bin/faber")).expect("bin/faber"),
        PathBuf::from("faber-full")
    );
    assert_eq!(
        fs::read_link(prefix.join("bin/faber-full")).expect("bin/faber-full"),
        PathBuf::from("../current/bin/faber") // radix-self-contained: allow(relative symlink inside installed PREFIX)
    );
    assert_eq!(
        fs::read_link(prefix.join("bin/fsh")).expect("bin/fsh"),
        PathBuf::from("../current/bin/fsh") // radix-self-contained: allow(relative symlink inside installed PREFIX)
    );
    assert_eq!(
        managed_prefix_from_exe(&prefix.join("bin/faber")),
        Some(fs::canonicalize(prefix).expect("canon prefix"))
    );
    assert_eq!(
        toolchain_id_from_exe(&prefix.join("bin/faber")),
        Some(id_38.clone())
    );

    // Activate rolling edge toolchain: flips `current` atomically and creates `bin/faber-edge`.
    activate_toolchain(prefix, &id_edge).expect("activate edge");
    assert_eq!(active_toolchain_id(prefix), Some(id_edge.clone()));
    assert_eq!(
        active_rolling_toolchain_hash(prefix, "edge").as_deref(),
        Some("a1b2c3d4e5f6")
    );
    assert_eq!(
        toolchain_id_from_exe(&prefix.join("bin/faber-edge")),
        Some(id_edge.clone())
    );
    assert_eq!(installed_toolchains(prefix), vec![id_edge, id_38]);
}

#[cfg(unix)]
#[test]
fn activation_preserves_variant_selection_and_refuses_unrelated_full() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let prefix = tmp.path();
    let id = ToolchainId::Release(Version::new(1, 38, 0));
    write_exec(&toolchain_faber_path(&toolchain_dir(prefix, &id)), "full");
    fs::create_dir_all(prefix.join("bin")).expect("bin");
    std::os::unix::fs::symlink("faber-thin", prefix.join("bin/faber")).expect("selection");
    fs::write(prefix.join("bin/faber-full"), "unrelated").expect("unrelated");
    assert!(activate_toolchain(prefix, &id).is_err());
    assert!(fs::symlink_metadata(current_link_path(prefix)).is_err());
    assert_eq!(
        fs::read(prefix.join("bin/faber-full")).expect("file"),
        b"unrelated"
    );
    fs::remove_file(prefix.join("bin/faber-full")).expect("remove fixture");
    activate_toolchain(prefix, &id).expect("activate");
    assert_eq!(
        fs::read_link(prefix.join("bin/faber")).expect("selection"),
        PathBuf::from("faber-thin")
    );
    assert_eq!(
        fs::read(prefix.join("bin/faber-full")).expect("full"),
        b"full"
    );
}

#[cfg(unix)]
#[test]
fn store_links_and_garbage_collection_preserve_shared_packages() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let prefix = tmp.path();

    let id_38 = ToolchainId::Release(Version::new(1, 38, 0));
    let id_39 = ToolchainId::Release(Version::new(1, 39, 0));
    let tc_38 = toolchain_dir(prefix, &id_38);
    let tc_39 = toolchain_dir(prefix, &id_39);
    write_exec(&toolchain_faber_path(&tc_38), "#!/bin/sh\n");
    write_exec(&toolchain_faber_path(&tc_39), "#!/bin/sh\n");

    // Populate store with shared metal 1.38.0, old swift 1.38.1 (only in 1.38.0),
    // new swift 1.39.0 (only in 1.39.0), device 1.38.0 (shared), and gradus 0.5.0 (only in 1.38.0).
    write_exec(&store_emitter_binary(prefix, "metal", "1.38.0"), "metal");
    write_exec(&store_emitter_binary(prefix, "swift", "1.38.1"), "swift38");
    write_exec(&store_emitter_binary(prefix, "swift", "1.39.0"), "swift39");
    write_exec(&store_device_binary(prefix, "runtime", "1.38.0"), "dev");
    let gradus = store_library_dir(prefix, "faberlang", "gradus", "0.5.0");
    fs::create_dir_all(&gradus).expect("gradus dir");
    fs::write(gradus.join("faber.toml"), "[package]\nname='gradus'\n").expect("manifest");

    let link_metal_38 =
        link_emitter_in_toolchain(prefix, &tc_38, "metal", "1.38.0").expect("link metal 38");
    let link_swift_38 =
        link_emitter_in_toolchain(prefix, &tc_38, "swift", "1.38.1").expect("link swift 38");
    let _link_dev_38 =
        link_device_in_toolchain(prefix, &tc_38, "runtime", "1.38.0").expect("link dev 38");
    let link_lib_38 = link_library_in_toolchain(prefix, &tc_38, "faberlang", "gradus", "0.5.0")
        .expect("link lib 38");

    let _link_metal_39 =
        link_emitter_in_toolchain(prefix, &tc_39, "metal", "1.38.0").expect("link metal 39");
    let _link_swift_39 =
        link_emitter_in_toolchain(prefix, &tc_39, "swift", "1.39.0").expect("link swift 39");
    let _link_dev_39 =
        link_device_in_toolchain(prefix, &tc_39, "runtime", "1.38.0").expect("link dev 39");

    assert!(link_metal_38.is_file());
    assert!(link_swift_38.is_file());
    assert!(link_lib_38.join("faber.toml").is_file());
    assert!(is_managed_store_target(
        &fs::read_link(&link_swift_38).expect("read link"),
        "faber-emit-swift-"
    ));

    // Nothing unreferenced yet.
    let pruned = prune_unreferenced_store_packages(prefix).expect("gc before uninstall");
    assert!(pruned.is_empty(), "{pruned:?}");

    // Remove 1.38.0 toolchain -> swift 1.38.1 and @faberlang/gradus-0.5.0 are pruned,
    // while shared metal 1.38.0, device 1.38.0, and swift 1.39.0 stay intact.
    fs::remove_dir_all(&tc_38).expect("remove 1.38.0");
    let pruned = prune_unreferenced_store_packages(prefix).expect("gc after uninstall");
    assert_eq!(
        pruned,
        vec![
            "@faberlang/gradus-0.5.0".to_owned(),
            "faber-emit-swift-1.38.1".to_owned(),
        ]
    );
    assert!(store_emitter_binary(prefix, "metal", "1.38.0").is_file());
    assert!(store_emitter_binary(prefix, "swift", "1.39.0").is_file());
    assert!(store_device_binary(prefix, "runtime", "1.38.0").is_file());
    assert!(!store_emitter_dir(prefix, "swift", "1.38.1").exists());
    assert!(!store_library_dir(prefix, "faberlang", "gradus", "0.5.0").exists());
}
