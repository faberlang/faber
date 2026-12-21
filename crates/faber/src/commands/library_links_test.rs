use super::*;

#[cfg(unix)]
fn plugin(dir: &Path, name: &str, target: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(format!("faber-emit-{name}.fab"));
    let caps = format!(
        r#"{{"protocol_version":1,"target":"{target}","output_extension":"x","input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    std::fs::write(&path, format!("#!/bin/sh\nprintf '%s' '{caps}'\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[cfg(unix)]
#[test]
fn local_link_lifecycle_refuses_collisions_and_bad_capabilities() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let source = plugin(dir.path(), "odin", "odin");
    install_link(&home, &source).unwrap();
    let active = home.join("emitters/faber-emit-odin");
    assert_eq!(
        std::fs::canonicalize(&active).unwrap(),
        source.canonicalize().unwrap()
    );
    assert_eq!(
        records(&home).unwrap(),
        vec![(
            "odin".to_string(),
            "faber-emit-".to_string(),
            source.canonicalize().unwrap()
        )]
    );
    assert!(install_link(&home, &source).is_err());
    assert_eq!(
        std::fs::canonicalize(&active).unwrap(),
        source.canonicalize().unwrap()
    );
    let bad = plugin(dir.path(), "basic", "wrong");
    assert!(install_link(&home, &bad).is_err());
    assert!(!home.join("emitters/faber-emit-basic").exists());
    remove_link(&home, "odin").unwrap();
    assert!(records(&home).unwrap().is_empty());
    assert!(!active.exists());
}

#[cfg(unix)]
#[test]
fn reserved_targets_and_unmanaged_files_are_never_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let reserved = plugin(dir.path(), "clif", "clif");
    assert!(install_link(&home, &reserved).is_err());
    let source = plugin(dir.path(), "odin", "odin");
    std::fs::create_dir_all(home.join("emitters")).unwrap();
    let active = home.join("emitters/faber-emit-odin");
    std::fs::write(&active, "unmanaged").unwrap();
    assert!(install_link(&home, &source).is_err());
    assert_eq!(std::fs::read_to_string(active).unwrap(), "unmanaged");
    assert!(records(&home).unwrap().is_empty());
    assert!(remove_link(&home, "../odin").is_err());
}

#[cfg(unix)]
#[test]
fn lifter_link_is_discoverable_and_removed_without_touching_source() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let source = dir.path().join("faber-lift-wenyan.fab");
    std::fs::write(&source, "#!/bin/sh\nprintf '+++ faber\\n'\n").unwrap();
    std::fs::set_permissions(&source, std::fs::Permissions::from_mode(0o755)).unwrap();
    install_link(&home, &source).unwrap();
    let active = home.join("lifters/faber-lift-wenyan");
    assert_eq!(
        std::fs::canonicalize(&active).unwrap(),
        source.canonicalize().unwrap()
    );
    remove_link(&home, "wenyan").unwrap();
    assert!(!active.exists());
    assert!(source.exists());
}

#[cfg(unix)]
#[test]
fn paired_links_require_disambiguation_for_removal() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    install_link(&home, &plugin(dir.path(), "wenyan", "wenyan")).unwrap();
    let lifter = dir.path().join("faber-lift-wenyan.fab");
    std::fs::write(&lifter, "#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&lifter, std::fs::Permissions::from_mode(0o755)).unwrap();
    install_link(&home, &lifter).unwrap();
    assert!(remove_link(&home, "wenyan").is_err());
    remove_link(&home, "faber-lift-wenyan").unwrap();
    assert!(home.join("emitters/faber-emit-wenyan").exists());
    remove_link(&home, "wenyan").unwrap();
}

#[cfg(unix)]
#[test]
fn existing_destination_is_checked_before_running_plugin() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let source = dir.path().join("faber-emit-odin.fab");
    let marker = dir.path().join("executed");
    std::fs::write(
        &source,
        format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
    )
    .unwrap();
    std::fs::set_permissions(&source, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::create_dir_all(home.join("emitters")).unwrap();
    std::fs::write(home.join("emitters/faber-emit-odin"), "unmanaged").unwrap();
    assert!(install_link(&home, &source).is_err());
    assert!(!marker.exists());
}

#[test]
fn listing_names_each_role_with_its_target_or_language() {
    let package = faber_cli::package::local_install::Listed {
        key: "wenyan".into(),
        name: "wenyan".into(),
        version: "1.0.0".into(),
        source: PathBuf::from("github:faberlang/wenyan@HEAD#b"),
        roles: vec!["library".into(), "emitter".into(), "lifter".into()],
        leaves: vec!["fs".into()],
        installed_at: 0,
        path: PathBuf::from("/home/.faber/libraries/wenyan"),
        emitter: Some("odin".into()),
        lifter: Some("wenyan".into()),
    };
    assert_eq!(super::roles(&package), "library,emitter:odin,lifter:wenyan");
    let mut executable = package.clone();
    executable.roles = vec!["emitter".into()];
    executable.lifter = None;
    assert_eq!(super::roles(&executable), "emitter:odin");
    let mut library = package;
    library.roles = vec!["library".into()];
    assert_eq!(super::roles(&library), "library");
}

#[test]
fn release_role_formats_emitter_and_library_identities() {
    let emitter = release_registry::ReleaseReceipt {
        schema_version: 1,
        package: "@faberlang/faber-emit-rust".into(),
        owner: "faberlang".into(),
        name: "faber-emit-rust".into(),
        component: "faber-emit-rust".into(),
        role: release_registry::PackageRole::Emitter,
        target: Some("rust".into()),
        provider: None,
        active_version: "1.0.0".into(),
        origin: release_registry::ReleaseOrigin::Catalog,
        release_repo: "faberlang/releases".into(),
        tag: "faber-emit-rust-v1.0.0".into(),
        faber: ">=1.35.0, <2.0.0".into(),
        protocol_version: Some(1),
        schema_versions: std::collections::BTreeMap::new(),
        installed_versions: Vec::new(),
        installed_at: 0,
    };
    assert_eq!(super::release_role(&emitter), "emitter:rust");

    let library = release_registry::ReleaseReceipt {
        role: release_registry::PackageRole::Library,
        target: None,
        provider: Some("gradus".into()),
        ..emitter
    };
    assert_eq!(super::release_role(&library), "library:gradus");
}

#[cfg(unix)]
#[test]
fn managed_emitter_verifier_checks_air_preparation() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("faber-emit-stablehlo");
    let schema = radix::services::air_validation::SCHEMA;
    let caps = format!(
        r#"{{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","standalone_air":true,"input_tiers":["air"],"schema_versions":{{"air":{schema}}}}}"#
    );
    std::fs::write(&path, format!("#!/bin/sh\nprintf '%s' '{caps}'\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(
        verify_emitter_plugin(&path, "stablehlo").is_ok(),
        radix::services::air_validation::AVAILABLE
    );
}

#[cfg(unix)]
#[test]
fn versioned_toolchain_dev_link_registers_in_development_links_without_touching_legacy_emitters() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(home.join("toolchains/1.39.0/bin")).unwrap();
    std::os::unix::fs::symlink("toolchains/1.39.0", home.join("current")).unwrap();
    let source = plugin(dir.path(), "odin", "odin");

    install_link(&home, &source).unwrap();
    assert!(home.join("development-links/faber-emit-odin").is_symlink());
    assert!(!home.join("emitters/faber-emit-odin").exists());

    remove_link(&home, "odin").unwrap();
    assert!(!home.join("development-links/faber-emit-odin").exists());
}
